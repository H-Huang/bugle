use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use shared_types::VoiceDatasetStats;
use uuid::Uuid;

const SAMPLE_RATE_16K: u32 = 16_000;
const MIN_CLIP_SAMPLES: usize = 8_000; // 500ms
const MAX_CLIP_SAMPLES: usize = 480_000; // 30s
const TRIM_FRAME_SAMPLES: usize = 480; // 30ms at 16 kHz (matches voice-lora trim_silence)
const TRIM_PAD_SAMPLES: usize = 5_600; // 350ms onset/offset padding so soft consonants survive
const MAX_LEARNED_VOCAB_ENTRIES: usize = 200;
const MAX_LEARNED_ALIASES: usize = 100;
const MAX_CORRECTION_EXAMPLES: usize = 20;
pub const VOICE_ENROLLMENT_APP_CATEGORY: &str = "voice_enrollment";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VoiceLabelQuality {
    PseudoLargeModel,
    SilverLlmPolish,
    GoldUserEdit,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VoiceSyncStatus {
    LocalOnly,
    Queued,
    Uploaded,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceClipRecord {
    pub id: String,
    pub timestamp: DateTime<Utc>,
    pub audio_path: String,
    pub duration_ms: u64,
    pub sample_rate: u32,
    pub speaker_id: String,
    pub language: String,
    pub streaming_model: Option<String>,
    pub final_model: String,
    pub beam_size: u8,
    pub raw_streaming_text: Option<String>,
    pub raw_final_text: String,
    pub polished_text: Option<String>,
    pub user_corrected_text: Option<String>,
    pub label_quality: VoiceLabelQuality,
    pub avg_token_prob: Option<f32>,
    pub min_token_prob: Option<f32>,
    pub initial_prompt_used: Option<String>,
    pub app_category: String,
    pub sync_status: VoiceSyncStatus,
    /// Set when the user flagged this utterance or heavily backspaced it without supplying a
    /// corrected transcript, preventing an unverified mishear from polluting clean pseudo-label
    /// replay. Cleared automatically if the clip is later upgraded to `GoldUserEdit`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub excluded_from_pseudo: bool,
    /// Explicit user decision (e.g. from the Voice Training Data Inspector) to exclude this clip
    /// from local model training regardless of label tier, without permanently deleting the WAV.
    #[serde(default, skip_serializing_if = "is_false")]
    pub excluded_from_training: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclusion_reason: Option<String>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Debug, Clone)]
pub struct NewVoiceClipInput {
    pub pcm_16k: Vec<f32>,
    pub speaker_id: String,
    pub language: String,
    pub streaming_model: Option<String>,
    pub final_model: String,
    pub beam_size: u8,
    pub raw_streaming_text: Option<String>,
    pub raw_final_text: String,
    pub polished_text: Option<String>,
    pub avg_token_prob: Option<f32>,
    pub min_token_prob: Option<f32>,
    pub initial_prompt_used: Option<String>,
    pub app_category: String,
    pub max_storage_mb: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LearnedVocabEntry {
    pub term: String,
    pub count: u32,
    pub last_seen: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceCorrectionExample {
    pub heard: String,
    pub intended: String,
    pub timestamp: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LearnedAliasEntry {
    pub heard: String,
    pub intended: String,
    pub count: u32,
    pub last_seen: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct LearnedVoiceProfile {
    #[serde(default)]
    vocab: Vec<LearnedVocabEntry>,
    #[serde(default)]
    corrections: Vec<VoiceCorrectionExample>,
    #[serde(default)]
    aliases: Vec<LearnedAliasEntry>,
}

/// Manages the local personal voice profile (`learned-vocab.json`) and optional ML-ready
/// voice dataset (`manifest.jsonl` + `clips/YYYY-MM/<uuid>.wav`) with `0600` permissions
/// and bounded rolling storage.
pub struct VoiceDatasetStore {
    root_dir: PathBuf,
    io_lock: Mutex<()>,
    profile_cache: Mutex<LearnedVoiceProfile>,
    /// Running estimate of total clip bytes on disk (`u64::MAX` = uninitialized) so
    /// `prune_to_budget_locked` skips O(N) manifest reads + `stat()` loops while under budget.
    cached_clip_bytes: AtomicU64,
}

/// Reads a `.wav` file as standard base64 after verifying its canonical path lives strictly
/// inside one of `allowed_roots` (prevents arbitrary local file disclosure via IPC).
pub fn read_wav_file_base64_within_roots(
    path: &Path,
    allowed_roots: &[PathBuf],
) -> Result<String> {
    use base64::Engine as _;

    let ext_ok = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if !ext_ok {
        anyhow::bail!("Only .wav audio clips may be read");
    }
    let canonical_target = path
        .canonicalize()
        .with_context(|| format!("audio clip not found: {}", path.display()))?;
    let inside_allowed = allowed_roots.iter().any(|root| {
        root.canonicalize()
            .ok()
            .is_some_and(|cr| canonical_target.starts_with(&cr))
    });
    if !inside_allowed {
        anyhow::bail!("Refused to read audio file outside local Bugle dataset roots");
    }
    let meta = fs::metadata(&canonical_target)?;
    // Cap at 16 MB (~8.5 min of 16 kHz mono WAV) to prevent unbounded memory use.
    if meta.len() > 16 * 1024 * 1024 {
        anyhow::bail!("Audio clip exceeds 16 MB playback limit");
    }
    let bytes = fs::read(&canonical_target)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
}

impl Default for VoiceDatasetStore {
    fn default() -> Self {
        Self::new(default_voice_dataset_dir())
    }
}

pub fn default_voice_dataset_dir() -> PathBuf {
    dirs::data_local_dir()
        .or_else(dirs::data_dir)
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("voice-dataset")
}

fn write_bytes_atomic_private(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create dir {}", parent.display()))?;
    }
    let tmp_path = path.with_file_name(format!(
        ".{}.tmp-{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file"),
        Uuid::new_v4()
    ));

    let res: Result<()> = (|| {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts
            .open(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        #[cfg(windows)]
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&tmp_path, path)
            .with_context(|| format!("failed to rename {} -> {}", tmp_path.display(), path.display()))?;
        Ok(())
    })();

    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

/// Trims dead leading and trailing silence from a 16 kHz mono clip while preserving
/// natural onset/offset padding (350 ms) and ignoring isolated single-frame clicks
/// (<= 30 ms) sitting out in dead air.
///
/// Mirrors `voice_lora.dataset.trim_silence` so persisted WAVs stay compact, replay
/// snappily in the Voice Dataset Inspector, and don't retain multi-second auto-submit
/// silence tails. Returns the original slice untouched when energy is near-zero or
/// trimming would shrink below `MIN_CLIP_SAMPLES`.
pub fn trim_clip_outer_silence(pcm_16k: &[f32]) -> &[f32] {
    let n_frames = pcm_16k.len() / TRIM_FRAME_SAMPLES;
    if n_frames == 0 {
        return pcm_16k;
    }

    let mut frame_rms = Vec::with_capacity(n_frames);
    let mut peak_rms = 0.0_f32;
    for idx in 0..n_frames {
        let start = idx * TRIM_FRAME_SAMPLES;
        let frame = &pcm_16k[start..start + TRIM_FRAME_SAMPLES];
        let mean_sq = frame.iter().map(|s| s * s).sum::<f32>() / (TRIM_FRAME_SAMPLES as f32);
        let rms = mean_sq.sqrt();
        if rms > peak_rms {
            peak_rms = rms;
        }
        frame_rms.push(rms);
    }

    if peak_rms < 1e-5 {
        return pcm_16k;
    }

    let threshold = (peak_rms * 0.08).max(0.002);
    let is_active = |i: usize| frame_rms[i] >= threshold;

    // Require a sustained speech run (>= 3 consecutive 30 ms frames = 90 ms) so an isolated
    // <= 30 ms key/mouse click during a trailing auto-submit pause — even if it straddles
    // a 30 ms frame boundary and activates 2 adjacent frames — doesn't anchor the slice end
    // and preserve seconds of dead air. Fall back to any single active frame for very short bursts.
    let is_sustained = |i: usize| {
        if !is_active(i) {
            return false;
        }
        let run_left = i >= 2 && is_active(i - 2) && is_active(i - 1);
        let run_mid = i >= 1 && i + 1 < n_frames && is_active(i - 1) && is_active(i + 1);
        let run_right = i + 2 < n_frames && is_active(i + 1) && is_active(i + 2);
        run_left || run_mid || run_right
    };

    let first_frame = (0..n_frames)
        .find(|&i| is_sustained(i))
        .or_else(|| (0..n_frames).find(|&i| is_active(i)));
    let last_frame = (0..n_frames)
        .rev()
        .find(|&i| is_sustained(i))
        .or_else(|| (0..n_frames).rev().find(|&i| is_active(i)));

    let (Some(first), Some(last)) = (first_frame, last_frame) else {
        return pcm_16k;
    };

    let start = (first * TRIM_FRAME_SAMPLES).saturating_sub(TRIM_PAD_SAMPLES);
    let end = ((last + 1) * TRIM_FRAME_SAMPLES + TRIM_PAD_SAMPLES).min(pcm_16k.len());
    let sliced = &pcm_16k[start..end];
    if sliced.len() < MIN_CLIP_SAMPLES {
        return pcm_16k;
    }
    sliced
}

fn append_line_private(path: &Path, line: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create dir {}", parent.display()))?;
    }
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts
        .open(path)
        .with_context(|| format!("failed to open manifest {}", path.display()))?;
    writeln!(f, "{line}")?;
    f.flush()?;
    Ok(())
}

fn write_wav_16khz_mono_private(path: &Path, pcm_16k: &[f32]) -> Result<u64> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create clip dir {}", parent.display()))?;
    }
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts
        .open(path)
        .with_context(|| format!("failed to create clip WAV {}", path.display()))?;
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE_16K,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(std::io::BufWriter::new(file), spec)
        .context("failed to initialize WAV writer")?;
    for &sample in pcm_16k {
        let clamped = sample.clamp(-1.0, 1.0);
        let s16 = (clamped * i16::MAX as f32).round() as i16;
        writer.write_sample(s16)?;
    }
    writer.finalize().context("failed to finalize WAV clip")?;
    let len = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Ok(len)
}

fn vocab_rank_score(entry: &LearnedVocabEntry, now: DateTime<Utc>) -> f64 {
    let age_days = (now - entry.last_seen).num_hours().max(0) as f64 / 24.0;
    // Gentle 30-day half-life decay so active project jargon stays near the top.
    let recency = 0.5_f64.powf(age_days / 30.0);
    (entry.count as f64) * recency
}

fn alias_rank_score(entry: &LearnedAliasEntry, now: DateTime<Utc>) -> f64 {
    let age_days = (now - entry.last_seen).num_hours().max(0) as f64 / 24.0;
    let recency = 0.5_f64.powf(age_days / 30.0);
    (entry.count as f64) * recency
}

fn upsert_learned_aliases(
    aliases: &mut Vec<LearnedAliasEntry>,
    pairs: Vec<(String, String)>,
    now: DateTime<Utc>,
) {
    for (heard, intended) in pairs {
        if let Some(existing) = aliases
            .iter_mut()
            .find(|a| a.heard.eq_ignore_ascii_case(&heard))
        {
            existing.intended = intended;
            existing.count = existing.count.saturating_add(1);
            existing.last_seen = now;
        } else {
            aliases.push(LearnedAliasEntry {
                heard,
                intended,
                count: 1,
                last_seen: now,
            });
        }
    }
    if aliases.len() > MAX_LEARNED_ALIASES {
        aliases.sort_by(|a, b| {
            alias_rank_score(b, now)
                .partial_cmp(&alias_rank_score(a, now))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        aliases.truncate(MAX_LEARNED_ALIASES);
    }
}

impl VoiceDatasetStore {
    pub fn new(root_dir: PathBuf) -> Self {
        let profile_path = root_dir.join("learned-vocab.json");
        let mut loaded = fs::read_to_string(&profile_path)
            .ok()
            .and_then(|s| serde_json::from_str::<LearnedVoiceProfile>(&s).ok())
            .unwrap_or_default();
        // Backfill deterministic learned aliases from legacy correction history so edits already
        // stored in `learned-vocab.json` immediately heal future dictations without re-flagging.
        if loaded.aliases.is_empty() && !loaded.corrections.is_empty() {
            let mut backfilled = Vec::new();
            for corr in &loaded.corrections {
                let pairs =
                    dictation_core::extract_safe_correction_aliases(&corr.heard, &corr.intended);
                upsert_learned_aliases(&mut backfilled, pairs, corr.timestamp);
            }
            loaded.aliases = backfilled;
        }
        Self {
            root_dir,
            io_lock: Mutex::new(()),
            profile_cache: Mutex::new(loaded),
            cached_clip_bytes: AtomicU64::new(u64::MAX),
        }
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    fn manifest_path(&self) -> PathBuf {
        self.root_dir.join("manifest.jsonl")
    }

    fn profile_path(&self) -> PathBuf {
        self.root_dir.join("learned-vocab.json")
    }

    fn clips_dir(&self) -> PathBuf {
        self.root_dir.join("clips")
    }

    fn persist_profile_locked(&self, profile: &LearnedVoiceProfile) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(profile)?;
        write_bytes_atomic_private(&self.profile_path(), &bytes)
    }

    fn read_manifest_locked(&self) -> Vec<VoiceClipRecord> {
        let path = self.manifest_path();
        let Ok(file) = fs::File::open(&path) else {
            return Vec::new();
        };
        let mut reader = BufReader::new(file);
        let mut out = Vec::new();
        let mut buf = Vec::new();
        loop {
            buf.clear();
            match reader.read_until(b'\n', &mut buf) {
                Ok(0) => break,
                Ok(_) => {
                    let Ok(line) = std::str::from_utf8(&buf) else {
                        continue;
                    };
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(rec) = serde_json::from_str::<VoiceClipRecord>(trimmed) {
                        out.push(rec);
                    }
                }
                Err(_) => break,
            }
        }
        out
    }

    fn write_manifest_locked(&self, records: &[VoiceClipRecord]) -> Result<()> {
        let mut buf = String::new();
        for rec in records {
            if let Ok(line) = serde_json::to_string(rec) {
                buf.push_str(&line);
                buf.push('\n');
            }
        }
        write_bytes_atomic_private(&self.manifest_path(), buf.as_bytes())
    }

    /// Minimum observation count before an auto-learned term is injected into Whisper's
    /// `initial_prompt`. Explicit user Fix corrections start at count `3` so they promote
    /// immediately, while one-off passively heard words (`count == 1..2`) do not trigger a
    /// non-empty `initial_prompt` on every subsequent pass (which ~2x slows down `large-v3-turbo`
    /// and shifts its decoder prior on unrelated words).
    const MIN_PROMPT_LEARNED_COUNT: u32 = 3;

    /// Returns the top frequency/recency-ranked learned terms for Whisper `initial_prompt`.
    pub fn top_learned_terms(&self, limit: usize) -> Vec<String> {
        if limit == 0 {
            return Vec::new();
        }
        let now = Utc::now();
        let profile = self.profile_cache.lock();
        let mut ranked: Vec<(&LearnedVocabEntry, f64)> = profile
            .vocab
            .iter()
            .filter(|e| {
                e.count >= Self::MIN_PROMPT_LEARNED_COUNT
                    && !crate::voice_prompt::is_noise_learned_term(&e.term)
            })
            .map(|e| (e, vocab_rank_score(e, now)))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.term.cmp(&b.0.term))
        });
        ranked
            .into_iter()
            .take(limit)
            .map(|(e, _)| e.term.clone())
            .collect()
    }

    /// Returns ranked auto-learned entries for [`dictation_core::DictationTextPipeline`],
    /// attaching safe user-corrected `(heard -> intended)` aliases as `"Term = alias1 | alias2"`
    /// so explicit corrections self-heal deterministically on subsequent dictations with zero
    /// Whisper prompt or LLM latency.
    pub fn top_learned_pipeline_entries(&self, limit: usize) -> Vec<String> {
        if limit == 0 {
            return Vec::new();
        }
        let now = Utc::now();
        let profile = self.profile_cache.lock();

        let mut ranked_aliases: Vec<(&LearnedAliasEntry, f64)> = profile
            .aliases
            .iter()
            .filter(|a| dictation_core::is_safe_learned_alias(&a.heard, &a.intended))
            .map(|a| (a, alias_rank_score(a, now)))
            .collect();
        ranked_aliases.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.heard.cmp(&b.0.heard))
        });

        let mut aliases_by_intended: std::collections::HashMap<String, (String, Vec<String>)> =
            std::collections::HashMap::new();
        let mut alias_intended_order: Vec<String> = Vec::new();
        for (alias, _) in ranked_aliases {
            let key = alias.intended.to_ascii_lowercase();
            let entry = aliases_by_intended.entry(key.clone()).or_insert_with(|| {
                alias_intended_order.push(key);
                (alias.intended.clone(), Vec::new())
            });
            if !entry
                .1
                .iter()
                .any(|h| h.eq_ignore_ascii_case(&alias.heard))
            {
                entry.1.push(alias.heard.clone());
            }
        }

        let mut ranked_vocab: Vec<(&LearnedVocabEntry, f64)> = profile
            .vocab
            .iter()
            .filter(|e| {
                e.count >= Self::MIN_PROMPT_LEARNED_COUNT
                    && !crate::voice_prompt::is_noise_learned_term(&e.term)
            })
            .map(|e| (e, vocab_rank_score(e, now)))
            .collect();
        ranked_vocab.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.term.cmp(&b.0.term))
        });

        let mut out: Vec<String> = Vec::with_capacity(limit);
        let mut emitted: std::collections::HashSet<String> = std::collections::HashSet::new();

        // 1. Emit alias-bearing terms first so explicit user corrections never get evicted by
        //    older bare vocabulary entries.
        for key in alias_intended_order {
            if out.len() >= limit {
                break;
            }
            if let Some((intended, heard_list)) = aliases_by_intended.get(&key) {
                emitted.insert(key);
                out.push(format!("{intended} = {}", heard_list.join(" | ")));
            }
        }

        // 2. Fill remaining slots with top bare auto-learned terms.
        for (entry, _) in ranked_vocab {
            if out.len() >= limit {
                break;
            }
            let key = entry.term.to_ascii_lowercase();
            if emitted.insert(key) {
                out.push(entry.term.clone());
            }
        }

        out
    }

    /// Returns the most recent `(heard, intended)` correction pairs for few-shot LLM accent polish.
    pub fn recent_correction_examples(&self, limit: usize) -> Vec<VoiceCorrectionExample> {
        if limit == 0 {
            return Vec::new();
        }
        let profile = self.profile_cache.lock();
        profile
            .corrections
            .iter()
            .rev()
            .take(limit)
            .cloned()
            .collect()
    }

    /// Bumps counts for rare/technical/proper terms observed in a high-confidence transcript.
    pub fn record_learned_terms(&self, terms: &[String], weight: u32) -> Result<()> {
        if terms.is_empty() || weight == 0 {
            return Ok(());
        }
        let _io = self.io_lock.lock();
        let now = Utc::now();
        let mut profile = self.profile_cache.lock();
        let mut changed = false;

        for raw in terms {
            let trimmed = raw.trim();
            if trimmed.len() < 2 || trimmed.len() > 40 {
                continue;
            }
            if let Some(existing) = profile
                .vocab
                .iter_mut()
                .find(|e| e.term.eq_ignore_ascii_case(trimmed))
            {
                existing.count = existing.count.saturating_add(weight);
                existing.last_seen = now;
                // Prefer mixed/uppercase casing when seen later (e.g. "tauri" -> "Tauri").
                if trimmed.chars().any(|c| c.is_ascii_uppercase())
                    && !existing.term.chars().any(|c| c.is_ascii_uppercase())
                {
                    existing.term = trimmed.to_string();
                }
                changed = true;
            } else {
                profile.vocab.push(LearnedVocabEntry {
                    term: trimmed.to_string(),
                    count: weight,
                    last_seen: now,
                });
                changed = true;
            }
        }

        if profile.vocab.len() > MAX_LEARNED_VOCAB_ENTRIES {
            profile.vocab.sort_by(|a, b| {
                vocab_rank_score(b, now)
                    .partial_cmp(&vocab_rank_score(a, now))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            profile.vocab.truncate(MAX_LEARNED_VOCAB_ENTRIES);
        }

        if changed {
            self.persist_profile_locked(&profile)?;
        }
        Ok(())
    }

    /// Removes misheard or user-flagged terms from `learned-vocab.json` so a Whisper hallucination
    /// (e.g. `"ParcTree"`) cannot persist or pollute future personalization.
    pub fn remove_learned_terms(&self, terms: &[String]) -> Result<usize> {
        if terms.is_empty() {
            return Ok(0);
        }
        let needles: Vec<String> = terms
            .iter()
            .map(|t| t.trim().to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect();
        if needles.is_empty() {
            return Ok(0);
        }
        let _io = self.io_lock.lock();
        let mut profile = self.profile_cache.lock();
        let before = profile.vocab.len();
        profile
            .vocab
            .retain(|e| !needles.iter().any(|n| e.term.eq_ignore_ascii_case(n)));
        let removed = before.saturating_sub(profile.vocab.len());
        let aliases_before = profile.aliases.len();
        profile.aliases.retain(|a| {
            !needles
                .iter()
                .any(|n| a.intended.eq_ignore_ascii_case(n))
        });
        if removed > 0 || profile.aliases.len() < aliases_before {
            self.persist_profile_locked(&profile)?;
        }
        Ok(removed)
    }

    /// Records a user's inline Fix edit into both the few-shot correction memory and learned vocabulary,
    /// and upgrades the matching WAV clip in `manifest.jsonl` to `gold_user_edit` if present.
    pub fn record_user_correction(
        &self,
        clip_id: Option<&str>,
        raw_text: &str,
        corrected_text: &str,
        new_terms: &[String],
    ) -> Result<bool> {
        let heard = raw_text.trim();
        let intended = corrected_text.trim();
        if intended.is_empty() {
            return Ok(false);
        }

        let _io = self.io_lock.lock();
        let now = Utc::now();

        // 1. Update learned-vocab.json (few-shot correction examples + boosted vocabulary terms).
        {
            let mut profile = self.profile_cache.lock();
            if !heard.is_empty() && !heard.eq_ignore_ascii_case(intended) {
                let (window_heard, window_intended) =
                    dictation_core::extract_focused_correction_window(heard, intended, 160);
                profile.corrections.retain(|c| {
                    !c.heard.eq_ignore_ascii_case(&window_heard)
                        && !c.heard.eq_ignore_ascii_case(heard)
                });
                profile.corrections.push(VoiceCorrectionExample {
                    heard: window_heard,
                    intended: window_intended,
                    timestamp: now,
                });
                if profile.corrections.len() > MAX_CORRECTION_EXAMPLES {
                    let drop_n = profile.corrections.len() - MAX_CORRECTION_EXAMPLES;
                    profile.corrections.drain(0..drop_n);
                }
                // Extract safe deterministic `(heard -> intended)` aliases so explicit user
                // corrections immediately self-heal future dictations without LLM latency.
                let safe_aliases =
                    dictation_core::extract_safe_correction_aliases(heard, intended);
                upsert_learned_aliases(&mut profile.aliases, safe_aliases, now);
                // Purge any misheard terms that the user replaced (e.g. `"ParcTree"` -> `"worktree"`
                // or a prior missing-space typo `"commitand"` -> `"commit and"`) from vocabulary,
                // deterministic aliases, and older few-shot correction examples.
                let removed_misheard =
                    crate::voice_prompt::extract_removed_misheard_terms(heard, intended);
                if !removed_misheard.is_empty() {
                    profile.vocab.retain(|e| {
                        !removed_misheard
                            .iter()
                            .any(|r| e.term.eq_ignore_ascii_case(r))
                    });
                    profile.aliases.retain(|a| {
                        !removed_misheard
                            .iter()
                            .any(|r| a.intended.eq_ignore_ascii_case(r))
                    });
                    profile.corrections.retain(|c| {
                        !removed_misheard.iter().any(|r| {
                            c.intended
                                .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '-' && ch != '_')
                                .any(|tok| tok.eq_ignore_ascii_case(r))
                        })
                    });
                }
            }

            for raw in new_terms {
                let trimmed = raw.trim();
                if trimmed.len() < 2 || trimmed.len() > 40 {
                    continue;
                }
                if let Some(existing) = profile
                    .vocab
                    .iter_mut()
                    .find(|e| e.term.eq_ignore_ascii_case(trimmed))
                {
                    existing.count = existing.count.saturating_add(3);
                    existing.last_seen = now;
                    existing.term = trimmed.to_string();
                } else {
                    profile.vocab.push(LearnedVocabEntry {
                        term: trimmed.to_string(),
                        count: 3,
                        last_seen: now,
                    });
                }
            }

            if profile.vocab.len() > MAX_LEARNED_VOCAB_ENTRIES {
                profile.vocab.sort_by(|a, b| {
                    vocab_rank_score(b, now)
                        .partial_cmp(&vocab_rank_score(a, now))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                profile.vocab.truncate(MAX_LEARNED_VOCAB_ENTRIES);
            }
            self.persist_profile_locked(&profile)?;
        }

        // 2. If this dictation has a saved audio clip in manifest.jsonl, mark it as gold_user_edit.
        let mut updated_clip = false;
        if let Some(cid) = clip_id.map(str::trim).filter(|s| !s.is_empty()) {
            let mut records = self.read_manifest_locked();
            if let Some(rec) = records.iter_mut().find(|r| r.id == cid) {
                rec.user_corrected_text = Some(intended.to_string());
                rec.label_quality = VoiceLabelQuality::GoldUserEdit;
                rec.excluded_from_pseudo = false;
                rec.exclusion_reason = None;
                updated_clip = true;
            }
            if updated_clip {
                self.write_manifest_locked(&records)?;
            }
        }

        Ok(updated_clip)
    }

    /// Marks an unedited pseudo/silver clip as excluded from clean replay training (e.g. after
    /// an explicit user flag or `auto_heavy_backspace` friction event) so silent mishears never
    /// poison Stage 2 replay. Existing `GoldUserEdit` clips are never excluded.
    pub fn mark_pseudo_clip_excluded(
        &self,
        clip_id: Option<&str>,
        matching_text: Option<&str>,
        reason: &str,
    ) -> Result<bool> {
        let target_id = clip_id.map(str::trim).filter(|s| !s.is_empty());
        let target_text = matching_text.map(str::trim).filter(|s| !s.is_empty());
        if target_id.is_none() && target_text.is_none() {
            return Ok(false);
        }

        let _io = self.io_lock.lock();
        let mut records = self.read_manifest_locked();
        if records.is_empty() {
            return Ok(false);
        }

        let now = Utc::now();
        let matched_idx = if let Some(cid) = target_id {
            records.iter().rposition(|r| r.id == cid)
        } else {
            None
        }
        .or_else(|| {
            let needle = target_text?;
            records.iter().rposition(|r| {
                r.label_quality != VoiceLabelQuality::GoldUserEdit
                    && (now - r.timestamp).num_minutes().abs() <= 10
                    && (r.raw_final_text.trim().eq_ignore_ascii_case(needle)
                        || r.polished_text
                            .as_deref()
                            .map(str::trim)
                            .is_some_and(|p| p.eq_ignore_ascii_case(needle)))
            })
        });

        let Some(idx) = matched_idx else {
            return Ok(false);
        };
        let rec = &mut records[idx];
        if rec.label_quality == VoiceLabelQuality::GoldUserEdit {
            return Ok(false);
        }
        if rec.excluded_from_pseudo && rec.exclusion_reason.as_deref() == Some(reason) {
            return Ok(false);
        }
        rec.excluded_from_pseudo = true;
        rec.exclusion_reason = Some(reason.to_string());
        self.write_manifest_locked(&records)?;
        Ok(true)
    }

    /// Lists all saved voice dataset clip records, newest first.
    pub fn list_clips(&self) -> Vec<VoiceClipRecord> {
        let _io = self.io_lock.lock();
        let mut records = self.read_manifest_locked();
        records.sort_by_key(|a| std::cmp::Reverse(a.timestamp));
        records
    }

    /// Updates a clip's corrected transcript and/or explicit `excluded_from_training` status
    /// from the Voice Training Data Inspector. Editing the transcript upgrades the clip to
    /// `GoldUserEdit` and clears stale `excluded_from_pseudo` flags.
    pub fn update_clip_review(
        &self,
        clip_id: &str,
        user_corrected_text: Option<String>,
        excluded_from_training: Option<bool>,
        exclusion_reason: Option<String>,
    ) -> Result<Option<VoiceClipRecord>> {
        let cid = clip_id.trim();
        if cid.is_empty() {
            return Ok(None);
        }
        let _io = self.io_lock.lock();
        let mut records = self.read_manifest_locked();
        let Some(rec) = records.iter_mut().find(|r| r.id == cid) else {
            return Ok(None);
        };

        if let Some(text) = user_corrected_text {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                rec.user_corrected_text = Some(trimmed.to_string());
                rec.label_quality = VoiceLabelQuality::GoldUserEdit;
                rec.excluded_from_pseudo = false;
                if excluded_from_training != Some(true) {
                    rec.exclusion_reason = None;
                }
            }
        }

        if let Some(excl) = excluded_from_training {
            rec.excluded_from_training = excl;
            if excl {
                rec.exclusion_reason = exclusion_reason
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .or_else(|| Some("user_excluded".to_string()));
            } else {
                rec.excluded_from_pseudo = false;
                rec.exclusion_reason = None;
            }
        }

        let updated = rec.clone();
        self.write_manifest_locked(&records)?;
        Ok(Some(updated))
    }

    /// Deletes a clip from `manifest.jsonl` and removes its WAV file on disk.
    pub fn delete_clip(&self, clip_id: &str) -> Result<bool> {
        let cid = clip_id.trim();
        if cid.is_empty() {
            return Ok(false);
        }
        let _io = self.io_lock.lock();
        let mut records = self.read_manifest_locked();
        let Some(idx) = records.iter().position(|r| r.id == cid) else {
            return Ok(false);
        };
        let removed = records.remove(idx);
        let audio_path = Path::new(&removed.audio_path);
        let full_path = if audio_path.is_absolute() {
            audio_path.to_path_buf()
        } else {
            self.root_dir.join(audio_path)
        };
        if full_path.is_file() {
            let _ = fs::remove_file(&full_path);
        }
        self.cached_clip_bytes.store(u64::MAX, Ordering::Relaxed);
        self.write_manifest_locked(&records)?;
        Ok(true)
    }

    /// Saves a single 16 kHz mono WAV clip + appends its metadata record to `manifest.jsonl`,
    /// enforcing the rolling `max_storage_mb` budget. Trims dead leading/trailing silence (with
    /// generous 350 ms onset/offset padding and isolated key-click rejection) before persisting.
    /// Returns `Ok(Some(clip_id))` when saved.
    pub fn save_clip(&self, input: NewVoiceClipInput) -> Result<Option<String>> {
        if input.pcm_16k.len() < MIN_CLIP_SAMPLES {
            return Ok(None);
        }
        let pcm_to_save = trim_clip_outer_silence(&input.pcm_16k);
        if pcm_to_save.len() < MIN_CLIP_SAMPLES || pcm_to_save.len() > MAX_CLIP_SAMPLES {
            return Ok(None);
        }
        let raw_final = input.raw_final_text.trim();
        if raw_final.is_empty() {
            return Ok(None);
        }

        let _io = self.io_lock.lock();
        let now = Utc::now();
        let id = Uuid::new_v4().to_string();
        let month_dir = now.format("%Y-%m").to_string();
        let rel_path = format!("clips/{month_dir}/{id}.wav");
        let full_path = self.root_dir.join(&rel_path);

        let written_bytes = write_wav_16khz_mono_private(&full_path, pcm_to_save)?;

        let duration_ms = ((pcm_to_save.len() as u64) * 1000) / (SAMPLE_RATE_16K as u64);
        let label_quality = if input
            .polished_text
            .as_deref()
            .map(str::trim)
            .is_some_and(|p| !p.is_empty() && p != raw_final)
        {
            VoiceLabelQuality::SilverLlmPolish
        } else {
            VoiceLabelQuality::PseudoLargeModel
        };

        let record = VoiceClipRecord {
            id: id.clone(),
            timestamp: now,
            audio_path: rel_path,
            duration_ms,
            sample_rate: SAMPLE_RATE_16K,
            speaker_id: input.speaker_id,
            language: input.language,
            streaming_model: input.streaming_model,
            final_model: input.final_model,
            beam_size: input.beam_size,
            raw_streaming_text: input
                .raw_streaming_text
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            raw_final_text: raw_final.to_string(),
            polished_text: input
                .polished_text
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            user_corrected_text: None,
            label_quality,
            avg_token_prob: input.avg_token_prob,
            min_token_prob: input.min_token_prob,
            initial_prompt_used: input.initial_prompt_used,
            app_category: input.app_category,
            sync_status: VoiceSyncStatus::LocalOnly,
            excluded_from_pseudo: false,
            excluded_from_training: false,
            exclusion_reason: None,
        };

        let line = match serde_json::to_string(&record) {
            Ok(l) => l,
            Err(err) => {
                let _ = fs::remove_file(&full_path);
                return Err(err.into());
            }
        };
        if let Err(err) = append_line_private(&self.manifest_path(), &line) {
            let _ = fs::remove_file(&full_path);
            return Err(err);
        }

        let max_bytes = (input.max_storage_mb.max(10) as u64) * 1024 * 1024;
        self.add_cached_bytes(written_bytes);
        self.prune_to_budget_locked(max_bytes)?;

        Ok(Some(id))
    }

    /// Saves a prompted voice-enrollment clip as a gold ground-truth 16 kHz mono WAV +
    /// `GoldUserEdit` record in `manifest.jsonl` (`0600` perms) so enrollment audio is immediately
    /// usable for future local Whisper LoRA fine-tuning and speaker-model re-embedding.
    pub fn save_gold_enrollment_clip(
        &self,
        pcm_16k: &[f32],
        reference_text: &str,
        language: &str,
        backend_id: &str,
        max_storage_mb: u32,
    ) -> Result<Option<String>> {
        if pcm_16k.len() < MIN_CLIP_SAMPLES {
            return Ok(None);
        }
        let pcm_to_save = trim_clip_outer_silence(pcm_16k);
        if pcm_to_save.len() < MIN_CLIP_SAMPLES || pcm_to_save.len() > MAX_CLIP_SAMPLES {
            return Ok(None);
        }
        let ref_text = reference_text.trim();
        if ref_text.is_empty() {
            return Ok(None);
        }

        let _io = self.io_lock.lock();
        let now = Utc::now();
        let id = Uuid::new_v4().to_string();
        let month_dir = now.format("%Y-%m").to_string();
        let rel_path = format!("clips/{month_dir}/{id}.wav");
        let full_path = self.root_dir.join(&rel_path);

        let written_bytes = write_wav_16khz_mono_private(&full_path, pcm_to_save)?;

        let duration_ms = ((pcm_to_save.len() as u64) * 1000) / (SAMPLE_RATE_16K as u64);
        let lang = if language.trim().is_empty() {
            "en".to_string()
        } else {
            language.trim().to_string()
        };

        let record = VoiceClipRecord {
            id: id.clone(),
            timestamp: now,
            audio_path: rel_path,
            duration_ms,
            sample_rate: SAMPLE_RATE_16K,
            speaker_id: "owner_me".to_string(),
            language: lang,
            streaming_model: None,
            final_model: format!("voice_enrollment:{backend_id}"),
            beam_size: 0,
            raw_streaming_text: None,
            raw_final_text: ref_text.to_string(),
            polished_text: None,
            user_corrected_text: Some(ref_text.to_string()),
            label_quality: VoiceLabelQuality::GoldUserEdit,
            avg_token_prob: Some(1.0),
            min_token_prob: Some(1.0),
            initial_prompt_used: None,
            app_category: VOICE_ENROLLMENT_APP_CATEGORY.to_string(),
            sync_status: VoiceSyncStatus::LocalOnly,
            excluded_from_pseudo: false,
            excluded_from_training: false,
            exclusion_reason: None,
        };

        let line = match serde_json::to_string(&record) {
            Ok(l) => l,
            Err(err) => {
                let _ = fs::remove_file(&full_path);
                return Err(err.into());
            }
        };
        if let Err(err) = append_line_private(&self.manifest_path(), &line) {
            let _ = fs::remove_file(&full_path);
            return Err(err);
        }

        let max_bytes = (max_storage_mb.max(10) as u64) * 1024 * 1024;
        self.add_cached_bytes(written_bytes);
        self.prune_to_budget_locked(max_bytes)?;

        Ok(Some(id))
    }

    /// Counts how many gold voice-enrollment clips are currently archived in `manifest.jsonl`.
    pub fn count_enrollment_clips(&self) -> usize {
        let _io = self.io_lock.lock();
        self.read_manifest_locked()
            .into_iter()
            .filter(|r| r.app_category == VOICE_ENROLLMENT_APP_CATEGORY)
            .count()
    }

    /// Lists archived voice-enrollment clips whose WAV files still exist on disk
    /// in chronological order (Sample #1, #2, ...) so the UI can play back any enrolled sample.
    pub fn list_enrollment_clips(&self) -> Vec<shared_types::OwnerVoiceEnrollmentClip> {
        let _io = self.io_lock.lock();
        self.read_manifest_locked()
            .into_iter()
            .filter(|r| {
                r.app_category == VOICE_ENROLLMENT_APP_CATEGORY
                    && self.root_dir.join(&r.audio_path).is_file()
            })
            .map(|r| shared_types::OwnerVoiceEnrollmentClip {
                id: r.id,
                prompt_text: r.user_corrected_text.unwrap_or(r.raw_final_text),
                duration_secs: r.duration_ms as f64 / 1000.0,
                created_at: r.timestamp.to_rfc3339(),
            })
            .collect()
    }

    /// Deletes a single archived voice-enrollment clip by manifest ID (strictly restricted to
    /// `VOICE_ENROLLMENT_APP_CATEGORY` so general dictation clips cannot be deleted through the
    /// Voice Lock sample-removal endpoint). Returns `Ok(true)` if removed, `Ok(false)` if absent.
    pub fn delete_enrollment_clip(&self, clip_id: &str) -> Result<bool> {
        let cid = clip_id.trim();
        if cid.is_empty() {
            return Ok(false);
        }
        let _io = self.io_lock.lock();
        let mut records = self.read_manifest_locked();
        let Some(idx) = records
            .iter()
            .position(|r| r.app_category == VOICE_ENROLLMENT_APP_CATEGORY && r.id == cid)
        else {
            return Ok(false);
        };
        let removed = records.remove(idx);
        self.write_manifest_locked(&records)?;
        self.cached_clip_bytes.store(u64::MAX, Ordering::Relaxed);
        if let Some(full_path) = self.safe_clip_path(&removed.audio_path) {
            if full_path.is_file() {
                let _ = fs::remove_file(&full_path);
            }
        }
        Ok(true)
    }

    /// Deletes all archived `VOICE_ENROLLMENT_APP_CATEGORY` clips and their WAV files while
    /// leaving non-enrollment dictation dataset clips completely untouched.
    pub fn delete_all_enrollment_clips(&self) -> Result<usize> {
        let _io = self.io_lock.lock();
        let records = self.read_manifest_locked();
        let mut kept = Vec::with_capacity(records.len());
        let mut removed_paths = Vec::new();
        for rec in records {
            if rec.app_category == VOICE_ENROLLMENT_APP_CATEGORY {
                removed_paths.push(rec.audio_path);
            } else {
                kept.push(rec);
            }
        }
        if removed_paths.is_empty() {
            return Ok(0);
        }
        self.write_manifest_locked(&kept)?;
        self.cached_clip_bytes.store(u64::MAX, Ordering::Relaxed);
        for rel_path in &removed_paths {
            if let Some(full_path) = self.safe_clip_path(rel_path) {
                if full_path.is_file() {
                    let _ = fs::remove_file(&full_path);
                }
            }
        }
        Ok(removed_paths.len())
    }

    /// Atomically replaces an existing archived voice-enrollment clip in place (preserving its
    /// chronological slot in `manifest.jsonl`). Writes the new WAV before updating the manifest
    /// and only deletes the old WAV after the manifest update succeeds, so a write failure never
    /// loses the original clip. Returns the new clip ID.
    pub fn replace_gold_enrollment_clip(
        &self,
        old_clip_id: &str,
        pcm_16k: &[f32],
        reference_text: &str,
        language: &str,
        backend_id: &str,
        max_storage_mb: u32,
    ) -> Result<String> {
        let target_id = old_clip_id.trim();
        if target_id.is_empty() {
            anyhow::bail!("old_clip_id must not be empty");
        }
        if pcm_16k.len() < MIN_CLIP_SAMPLES {
            anyhow::bail!("Replacement enrollment clip is too short");
        }
        let pcm_to_save = trim_clip_outer_silence(pcm_16k);
        if pcm_to_save.len() < MIN_CLIP_SAMPLES || pcm_to_save.len() > MAX_CLIP_SAMPLES {
            anyhow::bail!("Replacement enrollment clip length is out of bounds");
        }

        let _io = self.io_lock.lock();
        let mut records = self.read_manifest_locked();
        let Some(idx) = records
            .iter()
            .position(|r| r.app_category == VOICE_ENROLLMENT_APP_CATEGORY && r.id == target_id)
        else {
            anyhow::bail!("Enrollment clip not found");
        };

        let existing_prompt = records[idx]
            .user_corrected_text
            .clone()
            .unwrap_or_else(|| records[idx].raw_final_text.clone());
        let ref_text = if reference_text.trim().is_empty() {
            existing_prompt
        } else {
            reference_text.trim().to_string()
        };
        if ref_text.is_empty() {
            anyhow::bail!("Enrollment clip prompt text must not be empty");
        }

        let now = Utc::now();
        let new_id = Uuid::new_v4().to_string();
        let month_dir = now.format("%Y-%m").to_string();
        let new_rel_path = format!("clips/{month_dir}/{new_id}.wav");
        let new_full_path = self.root_dir.join(&new_rel_path);

        write_wav_16khz_mono_private(&new_full_path, pcm_to_save)?;

        let duration_ms = ((pcm_to_save.len() as u64) * 1000) / (SAMPLE_RATE_16K as u64);
        let lang = if language.trim().is_empty() {
            "en".to_string()
        } else {
            language.trim().to_string()
        };

        let new_record = VoiceClipRecord {
            id: new_id.clone(),
            timestamp: now,
            audio_path: new_rel_path,
            duration_ms,
            sample_rate: SAMPLE_RATE_16K,
            speaker_id: "owner_me".to_string(),
            language: lang,
            streaming_model: None,
            final_model: format!("voice_enrollment:{backend_id}"),
            beam_size: 0,
            raw_streaming_text: None,
            raw_final_text: ref_text.clone(),
            polished_text: None,
            user_corrected_text: Some(ref_text),
            label_quality: VoiceLabelQuality::GoldUserEdit,
            avg_token_prob: Some(1.0),
            min_token_prob: Some(1.0),
            initial_prompt_used: None,
            app_category: VOICE_ENROLLMENT_APP_CATEGORY.to_string(),
            sync_status: VoiceSyncStatus::LocalOnly,
            excluded_from_pseudo: false,
            excluded_from_training: false,
            exclusion_reason: None,
        };

        let old_audio_path = records[idx].audio_path.clone();
        records[idx] = new_record;
        if let Err(err) = self.write_manifest_locked(&records) {
            let _ = fs::remove_file(&new_full_path);
            return Err(err);
        }

        if let Some(old_full_path) = self.safe_clip_path(&old_audio_path) {
            if old_full_path.is_file() {
                let _ = fs::remove_file(&old_full_path);
            }
        }
        self.cached_clip_bytes.store(u64::MAX, Ordering::Relaxed);
        let max_bytes = (max_storage_mb.max(10) as u64) * 1024 * 1024;
        self.prune_to_budget_locked(max_bytes)?;

        Ok(new_id)
    }

    fn resolve_enrollment_clip_path_locked(&self, clip_id: &str) -> Result<PathBuf> {
        let target_id = clip_id.trim();
        if target_id.is_empty() {
            anyhow::bail!("clip_id must not be empty");
        }
        let rec = self
            .read_manifest_locked()
            .into_iter()
            .find(|r| r.app_category == VOICE_ENROLLMENT_APP_CATEGORY && r.id == target_id)
            .ok_or_else(|| anyhow::anyhow!("Enrollment clip not found"))?;
        let full_path = self.root_dir.join(&rec.audio_path);
        let canonical_root = self
            .root_dir
            .canonicalize()
            .unwrap_or_else(|_| self.root_dir.clone());
        let canonical_clip = full_path
            .canonicalize()
            .map_err(|e| anyhow::anyhow!("Enrollment audio file missing: {e}"))?;
        if !canonical_clip.starts_with(&canonical_root) {
            anyhow::bail!("Enrollment clip path escapes dataset root");
        }
        Ok(canonical_clip)
    }

    /// Reads an archived enrollment clip WAV by manifest ID and decodes it to mono `f32` PCM
    /// (in `[-1.0, 1.0]`) for speaker-centroid re-embedding after sample removal or replacement.
    pub fn read_enrollment_clip_pcm_16khz(&self, clip_id: &str) -> Result<Vec<f32>> {
        let canonical_clip = {
            let _io = self.io_lock.lock();
            self.resolve_enrollment_clip_path_locked(clip_id)?
        };
        let mut reader = hound::WavReader::open(&canonical_clip)
            .with_context(|| format!("failed to open enrollment WAV {}", canonical_clip.display()))?;
        let spec = reader.spec();
        let channels = (spec.channels as usize).max(1);
        let interleaved: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Float => reader
                .samples::<f32>()
                .collect::<std::result::Result<Vec<_>, _>>()
                .context("failed to read float WAV samples")?,
            hound::SampleFormat::Int => {
                let scale = match spec.bits_per_sample {
                    0..=8 => 128.0_f32,
                    9..=16 => 32768.0_f32,
                    17..=24 => 8_388_608.0_f32,
                    _ => 2_147_483_648.0_f32,
                };
                reader
                    .samples::<i32>()
                    .map(|res| res.map(|s| (s as f32 / scale).clamp(-1.0, 1.0)))
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .context("failed to read int WAV samples")?
            }
        };
        if channels == 1 {
            return Ok(interleaved);
        }
        let mut mono = Vec::with_capacity(interleaved.len() / channels);
        for frame in interleaved.chunks_exact(channels) {
            let sum: f32 = frame.iter().copied().sum();
            mono.push(sum / channels as f32);
        }
        Ok(mono)
    }

    /// Reads an archived enrollment clip WAV by manifest ID and returns it as base64.
    /// Looks up the exact manifest entry to prevent arbitrary path access.
    pub fn read_enrollment_clip_wav_base64(&self, clip_id: &str) -> Result<String> {
        use base64::Engine as _;
        let canonical_clip = {
            let _io = self.io_lock.lock();
            self.resolve_enrollment_clip_path_locked(clip_id)?
        };
        let bytes = std::fs::read(&canonical_clip)?;
        Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
    }

    fn add_cached_bytes(&self, added: u64) {
        let cur = self.cached_clip_bytes.load(Ordering::Relaxed);
        if cur != u64::MAX {
            let next = cur.saturating_add(added);
            // Keep sentinel `u64::MAX` reserved for "uninitialized".
            self.cached_clip_bytes
                .store(next.min(u64::MAX - 1), Ordering::Relaxed);
        }
    }

    fn safe_clip_path(&self, rel_path: &str) -> Option<PathBuf> {
        let p = Path::new(rel_path);
        if p.as_os_str().is_empty() || p.is_absolute() {
            return None;
        }
        for comp in p.components() {
            if !matches!(comp, std::path::Component::Normal(_)) {
                return None;
            }
        }
        Some(self.root_dir.join(p))
    }

    fn prune_to_budget_locked(&self, max_bytes: u64) -> Result<()> {
        let cached = self.cached_clip_bytes.load(Ordering::Relaxed);
        if cached != u64::MAX && cached <= max_bytes {
            return Ok(());
        }

        let records = self.read_manifest_locked();
        if records.is_empty() {
            self.cached_clip_bytes.store(0, Ordering::Relaxed);
            return Ok(());
        }

        let mut total_bytes: u64 = 0;
        let mut sizes: Vec<u64> = Vec::with_capacity(records.len());
        for rec in &records {
            let sz = self
                .safe_clip_path(&rec.audio_path)
                .and_then(|p| fs::metadata(p).ok())
                .map(|m| m.len())
                .unwrap_or(0);
            total_bytes = total_bytes.saturating_add(sz);
            sizes.push(sz);
        }

        if total_bytes <= max_bytes {
            self.cached_clip_bytes
                .store(total_bytes.min(u64::MAX - 1), Ordering::Relaxed);
            return Ok(());
        }

        // Eviction priority: lower priority number gets pruned FIRST.
        // 0 = high-confidence pseudo_large_model (least informative)
        // 1 = low-confidence pseudo_large_model (useful hard examples)
        // 2 = silver_llm_polish
        // 3 = gold_user_edit (preserve longest!)
        let mut indices: Vec<usize> = (0..records.len()).collect();
        indices.sort_by_key(|&i| {
            let r = &records[i];
            let tier: u8 = match r.label_quality {
                VoiceLabelQuality::PseudoLargeModel => {
                    if r.avg_token_prob.is_some_and(|p| p < 0.70) {
                        1
                    } else {
                        0
                    }
                }
                VoiceLabelQuality::SilverLlmPolish => 2,
                VoiceLabelQuality::GoldUserEdit => 3,
            };
            (tier, r.timestamp)
        });

        let mut removed = vec![false; records.len()];
        let mut to_delete: Vec<PathBuf> = Vec::new();
        for idx in indices {
            if total_bytes <= max_bytes {
                break;
            }
            if let Some(clip_path) = self.safe_clip_path(&records[idx].audio_path) {
                to_delete.push(clip_path);
            }
            total_bytes = total_bytes.saturating_sub(sizes[idx]);
            removed[idx] = true;
        }

        let kept: Vec<VoiceClipRecord> = records
            .into_iter()
            .enumerate()
            .filter_map(|(i, r)| if removed[i] { None } else { Some(r) })
            .collect();
        // Rewrite manifest atomically BEFORE deleting evicted WAVs so a crash or I/O error
        // never leaves dangling manifest entries pointing to deleted audio files.
        self.write_manifest_locked(&kept)?;
        for clip_path in to_delete {
            let _ = fs::remove_file(&clip_path);
        }
        self.cached_clip_bytes
            .store(total_bytes.min(u64::MAX - 1), Ordering::Relaxed);
        Ok(())
    }

    pub fn stats(&self) -> VoiceDatasetStats {
        let _io = self.io_lock.lock();
        let records = self.read_manifest_locked();
        let mut total_bytes: u64 = 0;
        let mut total_duration_ms: u64 = 0;
        let mut gold_count: usize = 0;
        for rec in &records {
            total_duration_ms = total_duration_ms.saturating_add(rec.duration_ms);
            if rec.label_quality == VoiceLabelQuality::GoldUserEdit {
                gold_count += 1;
            }
            if let Ok(meta) = fs::metadata(self.root_dir.join(&rec.audio_path)) {
                total_bytes = total_bytes.saturating_add(meta.len());
            }
        }
        if let Ok(meta) = fs::metadata(self.manifest_path()) {
            total_bytes = total_bytes.saturating_add(meta.len());
        }
        let profile = self.profile_cache.lock();
        VoiceDatasetStats {
            clip_count: records.len(),
            gold_count,
            total_duration_secs: total_duration_ms as f64 / 1000.0,
            total_bytes,
            dataset_dir: self.root_dir.to_string_lossy().into_owned(),
            learned_vocab_count: profile.vocab.len(),
            correction_example_count: profile.corrections.len(),
        }
    }

    /// Deletes all saved audio clips and `manifest.jsonl` (preserves learned vocabulary).
    pub fn clear_dataset(&self) -> Result<()> {
        let _io = self.io_lock.lock();
        let clips = self.clips_dir();
        if clips.exists() {
            fs::remove_dir_all(&clips)
                .with_context(|| format!("failed to delete clips dir {}", clips.display()))?;
        }
        let manifest = self.manifest_path();
        if manifest.exists() {
            fs::remove_file(&manifest)
                .with_context(|| format!("failed to delete manifest {}", manifest.display()))?;
        }
        self.cached_clip_bytes.store(0, Ordering::Relaxed);
        Ok(())
    }

    /// Clears auto-learned vocabulary and few-shot correction examples.
    pub fn clear_learned_profile(&self) -> Result<()> {
        let _io = self.io_lock.lock();
        let mut profile = self.profile_cache.lock();
        *profile = LearnedVoiceProfile::default();
        let path = self.profile_path();
        if path.exists() {
            fs::remove_file(&path)
                .with_context(|| format!("failed to delete learned profile {}", path.display()))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store() -> (PathBuf, VoiceDatasetStore) {
        let dir = std::env::temp_dir().join(format!("hud-voice-dataset-test-{}", Uuid::new_v4()));
        let store = VoiceDatasetStore::new(dir.clone());
        (dir, store)
    }

    #[test]
    fn saves_wav_manifest_and_upgrades_to_gold_on_correction() {
        let (dir, store) = temp_store();
        let pcm = vec![0.1f32; 16_000]; // 1.0s

        let clip_id = store
            .save_clip(NewVoiceClipInput {
                pcm_16k: pcm,
                speaker_id: "speaker-1".to_string(),
                language: "en".to_string(),
                streaming_model: Some("base.en".to_string()),
                final_model: "large-v3-turbo-q5_0".to_string(),
                beam_size: 3,
                raw_streaming_text: Some("cube cuddle".to_string()),
                raw_final_text: "update cube cuddle".to_string(),
                polished_text: None,
                avg_token_prob: Some(0.55),
                min_token_prob: Some(0.22),
                initial_prompt_used: Some("Context terms: Tauri.".to_string()),
                app_category: "code".to_string(),
                max_storage_mb: 500,
            })
            .unwrap()
            .expect("clip should be saved");

        let stats = store.stats();
        assert_eq!(stats.clip_count, 1);
        assert_eq!(stats.gold_count, 0);
        assert!(stats.total_bytes > 32_000);

        let updated = store
            .record_user_correction(
                Some(&clip_id),
                "update cube cuddle",
                "update kubectl",
                &["kubectl".to_string()],
            )
            .unwrap();
        assert!(updated);

        let stats2 = store.stats();
        assert_eq!(stats2.gold_count, 1);
        assert_eq!(stats2.learned_vocab_count, 1);
        assert_eq!(stats2.correction_example_count, 1);
        assert_eq!(store.top_learned_terms(5), vec!["kubectl".to_string()]);
        assert_eq!(store.recent_correction_examples(5)[0].intended, "update kubectl");

        store.clear_dataset().unwrap();
        assert_eq!(store.stats().clip_count, 0);
        // Learned vocabulary survives clear_dataset until explicitly cleared.
        assert_eq!(store.stats().learned_vocab_count, 1);
        store.clear_learned_profile().unwrap();
        assert_eq!(store.stats().learned_vocab_count, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn skips_too_short_clips_and_prunes_pseudo_before_gold() {
        let (dir, store) = temp_store();
        // Too short (< 500ms) -> skipped
        let short = store
            .save_clip(NewVoiceClipInput {
                pcm_16k: vec![0.1f32; 2_000],
                speaker_id: "s".to_string(),
                language: "en".to_string(),
                streaming_model: None,
                final_model: "base.en".to_string(),
                beam_size: 1,
                raw_streaming_text: None,
                raw_final_text: "hi".to_string(),
                polished_text: None,
                avg_token_prob: Some(0.9),
                min_token_prob: Some(0.9),
                initial_prompt_used: None,
                app_category: "other".to_string(),
                max_storage_mb: 500,
            })
            .unwrap();
        assert!(short.is_none());

        // Save 1 gold clip + 1 pseudo clip, then prune to tiny budget forcing 1 eviction.
        let gold_id = store
            .save_clip(NewVoiceClipInput {
                pcm_16k: vec![0.1f32; 16_000],
                speaker_id: "s".to_string(),
                language: "en".to_string(),
                streaming_model: None,
                final_model: "large-v3-turbo-q5_0".to_string(),
                beam_size: 3,
                raw_streaming_text: None,
                raw_final_text: "cash layer".to_string(),
                polished_text: None,
                avg_token_prob: Some(0.92),
                min_token_prob: Some(0.85),
                initial_prompt_used: None,
                app_category: "code".to_string(),
                max_storage_mb: 500,
            })
            .unwrap()
            .unwrap();
        store
            .record_user_correction(Some(&gold_id), "cash layer", "cache layer", &[])
            .unwrap();

        let _pseudo_id = store
            .save_clip(NewVoiceClipInput {
                pcm_16k: vec![0.1f32; 16_000],
                speaker_id: "s".to_string(),
                language: "en".to_string(),
                streaming_model: None,
                final_model: "large-v3-turbo-q5_0".to_string(),
                beam_size: 3,
                raw_streaming_text: None,
                raw_final_text: "ordinary sentence".to_string(),
                polished_text: None,
                avg_token_prob: Some(0.95),
                min_token_prob: Some(0.90),
                initial_prompt_used: None,
                app_category: "chat".to_string(),
                max_storage_mb: 500,
            })
            .unwrap()
            .unwrap();

        // Force budget to ~40 KB (fits 1 WAV ~32KB, not 2 ~64KB) -> pseudo evicted, gold kept!
        {
            let _io = store.io_lock.lock();
            store.prune_to_budget_locked(40_000).unwrap();
        }
        let stats = store.stats();
        assert_eq!(stats.clip_count, 1);
        assert_eq!(stats.gold_count, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn one_off_passive_terms_do_not_pollute_whisper_initial_prompt() {
        let (dir, store) = temp_store();
        // Seen once or twice passively -> stored in profile, but NOT injected into initial_prompt.
        store.record_learned_terms(&["X16".to_string(), "Signify".to_string()], 1).unwrap();
        store.record_learned_terms(&["Signify".to_string()], 1).unwrap();
        assert!(store.top_learned_terms(8).is_empty());

        // Reaching 3 sightings promotes recurring vocabulary.
        store.record_learned_terms(&["Signify".to_string()], 1).unwrap();
        assert_eq!(store.top_learned_terms(8), vec!["Signify".to_string()]);

        // Explicit user Fix corrections start at count 3 and promote immediately.
        store
            .record_user_correction(None, "cube cuddle", "kubectl", &["kubectl".to_string()])
            .unwrap();
        let top = store.top_learned_terms(8);
        assert!(top.iter().any(|t| t == "kubectl"));
        assert!(top.iter().any(|t| t == "Signify"));
        assert!(!top.iter().any(|t| t == "X16"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_gold_enrollment_clip_persists_wav_and_gold_manifest_entry() {
        let (dir, store) = temp_store();
        assert_eq!(store.count_enrollment_clips(), 0);

        let clip_id = store
            .save_gold_enrollment_clip(
                &vec![0.12f32; 24_000],
                "Deploy the quantized Whisper service and verify latency metrics.",
                "en",
                "coreml-campplus-v1",
                500,
            )
            .unwrap()
            .expect("enrollment clip should be saved");

        assert!(!clip_id.is_empty());
        assert_eq!(store.count_enrollment_clips(), 1);

        let stats = store.stats();
        assert_eq!(stats.clip_count, 1);
        assert_eq!(stats.gold_count, 1);
        assert!((stats.total_duration_secs - 1.5).abs() < 0.05);

        let records = store.read_manifest_locked();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].label_quality, VoiceLabelQuality::GoldUserEdit);
        assert_eq!(records[0].app_category, VOICE_ENROLLMENT_APP_CATEGORY);
        assert_eq!(records[0].speaker_id, "owner_me");
        assert_eq!(
            records[0].user_corrected_text.as_deref(),
            Some("Deploy the quantized Whisper service and verify latency metrics.")
        );
        assert!(dir.join(&records[0].audio_path).exists());

        let listed = store.list_enrollment_clips();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, clip_id);
        assert_eq!(
            listed[0].prompt_text,
            "Deploy the quantized Whisper service and verify latency metrics."
        );
        assert!((listed[0].duration_secs - 1.5).abs() < 0.05);

        let wav_b64 = store
            .read_enrollment_clip_wav_base64(&clip_id)
            .expect("enrollment clip WAV should be readable");
        use base64::Engine as _;
        let wav_bytes = base64::engine::general_purpose::STANDARD
            .decode(wav_b64)
            .expect("valid base64");
        assert_eq!(&wav_bytes[0..4], b"RIFF");
        assert_eq!(&wav_bytes[8..12], b"WAVE");
        assert!(store.read_enrollment_clip_wav_base64("../escape").is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_manifest_skips_corrupt_non_utf8_line_without_truncating_following_records() {
        let (dir, store) = temp_store();
        let rec1 = store
            .save_gold_enrollment_clip(&vec![0.1f32; 24_000], "First valid clip.", "en", "m", 500)
            .unwrap()
            .unwrap();
        let rec2 = store
            .save_gold_enrollment_clip(&vec![0.1f32; 24_000], "Second valid clip.", "en", "m", 500)
            .unwrap()
            .unwrap();
        let orig = fs::read(store.manifest_path()).unwrap();
        let mut lines = orig.split(|&b| b == b'\n').filter(|l| !l.is_empty());
        let line1 = lines.next().unwrap();
        let line2 = lines.next().unwrap();

        let mut corrupted = Vec::new();
        corrupted.extend_from_slice(line1);
        corrupted.push(b'\n');
        corrupted.extend_from_slice(&[0xff, 0xfe, b'{', 0x80, b'\n']);
        corrupted.extend_from_slice(line2);
        corrupted.push(b'\n');
        fs::write(store.manifest_path(), corrupted).unwrap();

        let loaded = store.read_manifest_locked();
        assert_eq!(loaded.len(), 2, "must not truncate records after invalid UTF-8 line");
        assert_eq!(loaded[0].id, rec1);
        assert_eq!(loaded[1].id, rec2);

        assert_eq!(store.count_enrollment_clips(), 2);
        let enrolled = store.list_enrollment_clips();
        assert_eq!(enrolled.len(), 2);
        assert_eq!(enrolled[0].id, rec1);
        assert_eq!(enrolled[1].id, rec2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn top_learned_terms_filters_common_noise_and_correction_purges_misheard_term() {
        let (dir, store) = temp_store();
        store
            .record_learned_terms(
                &[
                    "data".to_string(),
                    "works".to_string(),
                    "c-o-l-i".to_string(),
                    "ParcTree".to_string(),
                    "Orca".to_string(),
                ],
                3,
            )
            .unwrap();
        let top = store.top_learned_terms(8);
        assert!(top.iter().any(|t| t == "Orca"));
        assert!(top.iter().any(|t| t == "ParcTree"));
        assert!(!top.iter().any(|t| matches!(t.as_str(), "data" | "works" | "c-o-l-i")));

        store
            .record_user_correction(
                None,
                "commit changes in the ParcTree",
                "commit changes in the worktree",
                &["worktree".to_string()],
            )
            .unwrap();
        let top_after = store.top_learned_terms(8);
        assert!(!top_after.iter().any(|t| t == "ParcTree"));
        assert!(top_after.iter().any(|t| t == "Orca"));

        let removed = store.remove_learned_terms(&["Orca".to_string()]).unwrap();
        assert_eq!(removed, 1);
        assert!(!store.top_learned_terms(8).iter().any(|t| t == "Orca"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn safe_clip_path_rejects_traversal_and_absolute_paths() {
        let (dir, store) = temp_store();
        assert!(store.safe_clip_path("clips/2026-04/abc.wav").is_some());
        assert!(store.safe_clip_path("../outside.wav").is_none());
        assert!(store.safe_clip_path("clips/../../outside.wav").is_none());
        assert!(store.safe_clip_path("/etc/passwd").is_none());
        assert!(store.safe_clip_path("").is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn user_correction_persists_safe_learned_aliases_and_backfills_legacy_corrections() {
        let (dir, store) = temp_store();
        store
            .record_user_correction(
                None,
                "I think the auto-necks should be pretty conservative and I just read it",
                "I think the auto-next should be pretty conservative and I just ran it",
                &["auto-next".to_string(), "ran".to_string()],
            )
            .unwrap();

        let entries = store.top_learned_pipeline_entries(16);
        assert!(
            entries.iter().any(|e| e == "auto-next = auto-necks"),
            "expected safe alias entry for auto-next, got {entries:?}"
        );
        assert!(
            !entries.iter().any(|e| e.contains("read")),
            "ordinary English edit read->ran must not become an alias: {entries:?}"
        );

        let pipe = dictation_core::DictationTextPipeline::with_context_vocabulary(
            true,
            &[],
            &entries,
            &[],
        );
        assert_eq!(
            pipe.apply("Check auto-necks and auto necks after I read it."),
            "Check auto-next and auto-next after I read it."
        );

        // Verify legacy `learned-vocab.json` (without `aliases` field) backfills on load.
        let legacy_json = serde_json::json!({
            "vocab": [{ "term": "auto-next", "count": 3, "lastSeen": "2026-12-28T19:37:20Z" }],
            "corrections": [
                {
                    "heard": "I think the auto-necks should be pretty conservative",
                    "intended": "I think the auto-next should be pretty conservative",
                    "timestamp": "2026-12-28T19:37:20Z"
                },
                {
                    "heard": "Run a job in Goodlam.",
                    "intended": "Run a job in GitLab.",
                    "timestamp": "2026-12-28T17:59:09Z"
                },
                {
                    "heard": "I just read it.",
                    "intended": "I just ran it.",
                    "timestamp": "2026-12-28T05:56:24Z"
                }
            ]
        });
        fs::write(
            dir.join("learned-vocab.json"),
            serde_json::to_vec_pretty(&legacy_json).unwrap(),
        )
        .unwrap();
        let reloaded = VoiceDatasetStore::new(dir.clone());
        let backfilled = reloaded.top_learned_pipeline_entries(16);
        assert!(backfilled.iter().any(|e| e == "auto-next = auto-necks"));
        assert!(backfilled.iter().any(|e| e == "GitLab = Goodlam"));
        assert!(!backfilled.iter().any(|e| e.contains("read")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mark_pseudo_clip_excluded_guards_gold_and_clears_on_correction() {
        let dir = std::env::temp_dir().join(format!(
            "bugle-voice-dataset-exclude-{}",
            Uuid::new_v4()
        ));
        let store = VoiceDatasetStore::new(dir.clone());
        let pcm = vec![0.05f32; 16_000];

        let clip_a = store
            .save_clip(NewVoiceClipInput {
                pcm_16k: pcm.clone(),
                speaker_id: "owner".to_string(),
                language: "en".to_string(),
                streaming_model: None,
                final_model: "parakeet-tdt-0.6b-v2".to_string(),
                beam_size: 1,
                raw_streaming_text: None,
                raw_final_text: "Check things don't work.".to_string(),
                polished_text: None,
                avg_token_prob: Some(0.95),
                min_token_prob: Some(0.60),
                initial_prompt_used: None,
                app_category: "coding".to_string(),
                max_storage_mb: 250,
            })
            .unwrap()
            .expect("clip_a saved");

        let clip_b = store
            .save_clip(NewVoiceClipInput {
                pcm_16k: pcm,
                speaker_id: "owner".to_string(),
                language: "en".to_string(),
                streaming_model: None,
                final_model: "parakeet-tdt-0.6b-v2".to_string(),
                beam_size: 1,
                raw_streaming_text: None,
                raw_final_text: "Deploy the service now.".to_string(),
                polished_text: None,
                avg_token_prob: Some(0.98),
                min_token_prob: Some(0.82),
                initial_prompt_used: None,
                app_category: "coding".to_string(),
                max_storage_mb: 250,
            })
            .unwrap()
            .expect("clip_b saved");

        // Text-matched exclusion from heavy backspace marks clip_a without touching clip_b.
        assert!(store
            .mark_pseudo_clip_excluded(None, Some("check things don't work."), "auto_heavy_backspace")
            .unwrap());
        let recs = store.read_manifest_locked();
        let rec_a = recs.iter().find(|r| r.id == clip_a).unwrap();
        let rec_b = recs.iter().find(|r| r.id == clip_b).unwrap();
        assert!(rec_a.excluded_from_pseudo);
        assert_eq!(
            rec_a.exclusion_reason.as_deref(),
            Some("auto_heavy_backspace")
        );
        assert!(!rec_b.excluded_from_pseudo);

        // User supplies a gold correction for clip_a: exclusion clears and gold clips cannot be excluded.
        assert!(store
            .record_user_correction(
                Some(&clip_a),
                "Check things don't work.",
                "Check things still work.",
                &[],
            )
            .unwrap());
        assert!(!store
            .mark_pseudo_clip_excluded(Some(&clip_a), None, "user_flag")
            .unwrap());
        let recs_after = store.read_manifest_locked();
        let rec_a_after = recs_after.iter().find(|r| r.id == clip_a).unwrap();
        assert_eq!(rec_a_after.label_quality, VoiceLabelQuality::GoldUserEdit);
        assert!(!rec_a_after.excluded_from_pseudo);
        assert!(rec_a_after.exclusion_reason.is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn correcting_away_a_stale_term_purges_prior_few_shot_corrections_too() {
        let (dir, store) = temp_store();
        store
            .record_user_correction(
                None,
                "Let's come in and push the current changes.",
                "Let's commitand push the current changes.",
                &[],
            )
            .unwrap();
        // Missing-space typo must not produce a deterministic alias.
        assert!(
            !store
                .top_learned_pipeline_entries(16)
                .iter()
                .any(|e| e.to_ascii_lowercase().contains("commitand"))
        );

        // Explicitly correcting `"commitand"` -> `"commit and"` must also scrub any earlier
        // few-shot correction whose `intended` contained `"commitand"`.
        store
            .record_user_correction(
                None,
                "Also commitand push these changes.",
                "Also commit and push these changes.",
                &[],
            )
            .unwrap();
        let profile = store.profile_cache.lock();
        assert!(
            !profile
                .corrections
                .iter()
                .any(|c| c.intended.to_ascii_lowercase().contains("commitand")),
            "stale correction containing removed term must be purged from few-shot memory"
        );
        drop(profile);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn list_update_review_and_delete_clip_roundtrip() {
        let (dir, store) = temp_store();
        let pcm = vec![0.1_f32; 24_000];
        let id = store
            .save_clip(NewVoiceClipInput {
                pcm_16k: pcm,
                speaker_id: "local-user".to_string(),
                language: "en".to_string(),
                streaming_model: None,
                final_model: "parakeet-tdt-0.6b-v2".to_string(),
                beam_size: 1,
                raw_streaming_text: None,
                raw_final_text: "Lets commitand push.".to_string(),
                polished_text: None,
                avg_token_prob: Some(0.95),
                min_token_prob: Some(0.8),
                initial_prompt_used: None,
                app_category: "code".to_string(),
                max_storage_mb: 100,
            })
            .unwrap()
            .expect("saved clip id");

        let listed = store.list_clips();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, id);
        assert!(!listed[0].excluded_from_training);

        let edited = store
            .update_clip_review(
                &id,
                Some("Let's commit and push.".to_string()),
                Some(true),
                Some("truncated".to_string()),
            )
            .unwrap()
            .expect("updated clip");
        assert_eq!(edited.label_quality, VoiceLabelQuality::GoldUserEdit);
        assert_eq!(
            edited.user_corrected_text.as_deref(),
            Some("Let's commit and push.")
        );
        assert!(edited.excluded_from_training);
        assert_eq!(edited.exclusion_reason.as_deref(), Some("truncated"));

        let restored = store
            .update_clip_review(&id, None, Some(false), None)
            .unwrap()
            .expect("restored clip");
        assert!(!restored.excluded_from_training);
        assert!(restored.exclusion_reason.is_none());

        assert!(store.delete_clip(&id).unwrap());
        assert!(store.list_clips().is_empty());
        assert!(!store.delete_clip(&id).unwrap());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn trims_outer_silence_and_ignores_isolated_trailing_key_click() {
        // 1.5s dead silence + 2.0s speech + 4.0s trailing silence with a single 20ms key click at +3.0s
        let mut pcm = vec![0.0_f32; 16_000 * 7 + 8_000]; // 7.5s total
        for (i, sample) in pcm
            .iter_mut()
            .enumerate()
            .take(16_000 * 3 + 8_000)
            .skip(16_000 + 8_000)
        {
            *sample = ((i as f32) * 0.08).sin() * 0.18;
        }
        // Isolated 20ms click (320 samples < 2 frames) near the end of trailing silence
        let click_start = 16_000 * 6 + 8_000;
        for s in &mut pcm[click_start..click_start + 320] {
            *s = 0.22;
        }

        let trimmed = trim_clip_outer_silence(&pcm);
        let trimmed_secs = (trimmed.len() as f32) / 16_000.0;
        // Expected: ~2.0s speech + 0.35s leading pad + 0.35s trailing pad ≈ 2.7s (NOT 7.5s!)
        assert!(
            (2.5..=2.95).contains(&trimmed_secs),
            "expected ~2.7s trimmed clip, got {trimmed_secs:.2}s"
        );

        // Internal pause between two spoken phrases must be preserved intact.
        let mut two_clauses = vec![0.0_f32; 16_000 * 6];
        for (i, sample) in two_clauses
            .iter_mut()
            .enumerate()
            .take(16_000 * 2)
            .skip(16_000)
        {
            *sample = ((i as f32) * 0.07).sin() * 0.15;
        }
        for (i, sample) in two_clauses
            .iter_mut()
            .enumerate()
            .take(16_000 * 4 + 8_000)
            .skip(16_000 * 3 + 8_000)
        {
            *sample = ((i as f32) * 0.07).sin() * 0.15;
        }
        let trimmed_two = trim_clip_outer_silence(&two_clauses);
        let two_secs = (trimmed_two.len() as f32) / 16_000.0;
        // Speech spans 1.0s..4.5s (3.5s) + 0.7s pads ≈ 4.2s
        assert!(
            (4.0..=4.45).contains(&two_secs),
            "internal pause should be preserved (~4.2s), got {two_secs:.2}s"
        );

        // Guard: pure silence stays untouched (never panics or empties).
        let silent = vec![0.0_f32; 16_000];
        assert_eq!(trim_clip_outer_silence(&silent).len(), 16_000);

        // End-to-end save_clip stores trimmed duration in manifest.jsonl.
        let (dir, store) = temp_store();
        let saved_id = store
            .save_clip(NewVoiceClipInput {
                pcm_16k: pcm,
                speaker_id: "local-user".to_string(),
                language: "en".to_string(),
                streaming_model: None,
                final_model: "parakeet-tdt-0.6b-v2".to_string(),
                beam_size: 1,
                raw_streaming_text: None,
                raw_final_text: "Trim the trailing silence automatically.".to_string(),
                polished_text: None,
                avg_token_prob: Some(0.95),
                min_token_prob: Some(0.88),
                initial_prompt_used: None,
                app_category: "code".to_string(),
                max_storage_mb: 100,
            })
            .unwrap()
            .expect("trimmed clip should save");
        let rec = store
            .list_clips()
            .into_iter()
            .find(|c| c.id == saved_id)
            .expect("saved record");
        assert!(
            rec.duration_ms >= 2500 && rec.duration_ms <= 3000,
            "persisted clip duration should reflect trimmed audio (~2700ms), got {}ms",
            rec.duration_ms
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn enrollment_clip_replace_delete_read_and_clear_invariants() {
        let (dir, store) = temp_store();
        let make_tone = |freq_step: f32, secs: usize| -> Vec<f32> {
            (0..16_000 * secs)
                .map(|i| ((i as f32) * freq_step).sin() * 0.25)
                .collect()
        };

        // Save one non-enrollment dictation clip to verify enrollment delete/clear never touches it.
        let non_enroll_id = store
            .save_clip(NewVoiceClipInput {
                pcm_16k: make_tone(0.05, 2),
                speaker_id: "local-user".to_string(),
                language: "en".to_string(),
                streaming_model: None,
                final_model: "parakeet-tdt-0.6b-v2".to_string(),
                beam_size: 1,
                raw_streaming_text: None,
                raw_final_text: "Regular dictation clip".to_string(),
                polished_text: None,
                avg_token_prob: Some(0.95),
                min_token_prob: Some(0.9),
                initial_prompt_used: None,
                app_category: "code".to_string(),
                max_storage_mb: 100,
            })
            .unwrap()
            .expect("dictation clip saved");

        let id1 = store
            .save_gold_enrollment_clip(&make_tone(0.06, 2), "Prompt one.", "en", "acoustic-v1", 100)
            .unwrap()
            .expect("enroll 1");
        let id2 = store
            .save_gold_enrollment_clip(&make_tone(0.07, 2), "Prompt two.", "en", "acoustic-v1", 100)
            .unwrap()
            .expect("enroll 2");
        let id3 = store
            .save_gold_enrollment_clip(&make_tone(0.08, 2), "Prompt three.", "en", "acoustic-v1", 100)
            .unwrap()
            .expect("enroll 3");

        // Negative guard: delete_enrollment_clip must refuse to delete a non-enrollment clip.
        assert!(!store.delete_enrollment_clip(&non_enroll_id).unwrap());

        // Replace middle sample in place: slot order stays [id1, id2_new, id3] and old WAV is removed.
        let old_rec2 = store
            .list_clips()
            .into_iter()
            .find(|c| c.id == id2)
            .expect("old rec 2");
        let old_wav2 = dir.join(&old_rec2.audio_path);
        assert!(old_wav2.is_file());

        let id2_new = store
            .replace_gold_enrollment_clip(
                &id2,
                &make_tone(0.09, 3),
                "Prompt two.",
                "en",
                "acoustic-v1",
                100,
            )
            .unwrap();
        assert_ne!(id2_new, id2);
        assert!(!old_wav2.exists(), "old WAV should be removed after replace");

        let clips = store.list_enrollment_clips();
        assert_eq!(
            clips.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(),
            vec![id1.as_str(), id2_new.as_str(), id3.as_str()],
            "replacement must preserve chronological slot order"
        );
        assert!(clips[1].duration_secs >= 2.8);

        // Decoded PCM round-trip matches saved length and non-zero energy.
        let decoded = store.read_enrollment_clip_pcm_16khz(&id2_new).unwrap();
        assert!(decoded.len() >= 16_000 * 2);
        let peak = decoded.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        assert!(peak > 0.2, "decoded PCM peak should match tone, got {peak}");

        // Negative guard: replacing a non-existent or non-enrollment clip fails cleanly.
        assert!(store
            .replace_gold_enrollment_clip(&non_enroll_id, &make_tone(0.09, 2), "X", "en", "acoustic-v1", 100)
            .is_err());

        // Delete one enrollment clip.
        assert!(store.delete_enrollment_clip(&id1).unwrap());
        assert!(!store.delete_enrollment_clip(&id1).unwrap());
        assert_eq!(store.list_enrollment_clips().len(), 2);

        // Delete all remaining enrollment clips without touching non-enrollment clips.
        assert_eq!(store.delete_all_enrollment_clips().unwrap(), 2);
        assert!(store.list_enrollment_clips().is_empty());
        assert_eq!(store.list_clips().len(), 1);
        assert_eq!(store.list_clips()[0].id, non_enroll_id);

        let _ = fs::remove_dir_all(&dir);
    }
}
