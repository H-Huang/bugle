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
const MAX_LEARNED_VOCAB_ENTRIES: usize = 200;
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

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct LearnedVoiceProfile {
    #[serde(default)]
    vocab: Vec<LearnedVocabEntry>,
    #[serde(default)]
    corrections: Vec<VoiceCorrectionExample>,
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
    let age_hours = (now - entry.last_seen).num_hours().max(0) as f64;
    // Gentle 30-day (720-hour) half-life decay so active project jargon stays near the top.
    // `exp2(-age_hours / 720.0)` equals `0.5_f64.powf((age_hours / 24.0) / 30.0)` while avoiding
    // generic `powf(base, exp)`.
    let recency = (-age_hours * (1.0 / 720.0)).exp2();
    (entry.count as f64) * recency
}

impl VoiceDatasetStore {
    pub fn new(root_dir: PathBuf) -> Self {
        let profile_path = root_dir.join("learned-vocab.json");
        let loaded = fs::read_to_string(&profile_path)
            .ok()
            .and_then(|s| serde_json::from_str::<LearnedVoiceProfile>(&s).ok())
            .unwrap_or_default();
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
            .filter(|e| e.count >= Self::MIN_PROMPT_LEARNED_COUNT)
            .map(|e| (e, vocab_rank_score(e, now)))
            .collect();
        let cmp = |a: &(&LearnedVocabEntry, f64), b: &(&LearnedVocabEntry, f64)| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.term.cmp(&b.0.term))
        };

        // Select a small top prefix first so `is_noise_learned_term` (which lowercases each term)
        // only runs on top candidates instead of every vocab entry.
        let mut out = Vec::with_capacity(limit.min(ranked.len()));
        let mut cursor = 0usize;
        let mut batch = (limit.saturating_mul(2)).max(16);
        while out.len() < limit && cursor < ranked.len() {
            let tail = &mut ranked[cursor..];
            let take_n = batch.min(tail.len());
            if take_n < tail.len() {
                tail.select_nth_unstable_by(take_n - 1, cmp);
            }
            let head = &mut tail[..take_n];
            head.sort_by(cmp);
            for &(entry, _) in head.iter() {
                if !crate::voice_prompt::is_noise_learned_term(&entry.term) {
                    out.push(entry.term.clone());
                    if out.len() == limit {
                        break;
                    }
                }
            }
            cursor += take_n;
            batch = batch.saturating_mul(2);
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
            let mut scored: Vec<(LearnedVocabEntry, f64)> = std::mem::take(&mut profile.vocab)
                .into_iter()
                .map(|e| {
                    let s = vocab_rank_score(&e, now);
                    (e, s)
                })
                .collect();
            let cmp = |a: &(LearnedVocabEntry, f64), b: &(LearnedVocabEntry, f64)| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            };
            scored.select_nth_unstable_by(MAX_LEARNED_VOCAB_ENTRIES - 1, cmp);
            scored.truncate(MAX_LEARNED_VOCAB_ENTRIES);
            scored.sort_by(cmp);
            profile.vocab = scored.into_iter().map(|(e, _)| e).collect();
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
        if removed > 0 {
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
                profile
                    .corrections
                    .retain(|c| !c.heard.eq_ignore_ascii_case(heard));
                profile.corrections.push(VoiceCorrectionExample {
                    heard: heard.chars().take(160).collect(),
                    intended: intended.chars().take(160).collect(),
                    timestamp: now,
                });
                if profile.corrections.len() > MAX_CORRECTION_EXAMPLES {
                    let drop_n = profile.corrections.len() - MAX_CORRECTION_EXAMPLES;
                    profile.corrections.drain(0..drop_n);
                }
                // Purge any misheard terms that the user replaced (e.g. "ParcTree" -> "worktree").
                let removed_misheard =
                    crate::voice_prompt::extract_removed_misheard_terms(heard, intended);
                if !removed_misheard.is_empty() {
                    profile.vocab.retain(|e| {
                        !removed_misheard
                            .iter()
                            .any(|r| e.term.eq_ignore_ascii_case(r))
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
                updated_clip = true;
            }
            if updated_clip {
                self.write_manifest_locked(&records)?;
            }
        }

        Ok(updated_clip)
    }

    /// Saves a single 16 kHz mono WAV clip + appends its metadata record to `manifest.jsonl`,
    /// enforcing the rolling `max_storage_mb` budget. Returns `Ok(Some(clip_id))` when saved.
    pub fn save_clip(&self, input: NewVoiceClipInput) -> Result<Option<String>> {
        if input.pcm_16k.len() < MIN_CLIP_SAMPLES || input.pcm_16k.len() > MAX_CLIP_SAMPLES {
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

        let written_bytes = write_wav_16khz_mono_private(&full_path, &input.pcm_16k)?;

        let duration_ms = ((input.pcm_16k.len() as u64) * 1000) / (SAMPLE_RATE_16K as u64);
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
        if pcm_16k.len() < MIN_CLIP_SAMPLES || pcm_16k.len() > MAX_CLIP_SAMPLES {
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

        let written_bytes = write_wav_16khz_mono_private(&full_path, pcm_16k)?;

        let duration_ms = ((pcm_16k.len() as u64) * 1000) / (SAMPLE_RATE_16K as u64);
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

    fn read_enrollment_manifest_locked(&self) -> Vec<VoiceClipRecord> {
        let path = self.manifest_path();
        let Ok(file) = fs::File::open(&path) else {
            return Vec::new();
        };
        let mut reader = BufReader::with_capacity(64 * 1024, file);
        let mut out = Vec::new();
        let mut buf = Vec::with_capacity(512);
        loop {
            buf.clear();
            match reader.read_until(b'\n', &mut buf) {
                Ok(0) => break,
                Ok(_) => {
                    let Ok(line) = std::str::from_utf8(&buf) else {
                        continue;
                    };
                    // Fast SIMD-backed substring prefilter: skip deserializing 99%+ of
                    // non-enrollment clips, then verify exact `app_category` via JSON parsing
                    // so transcripts mentioning `"voice_enrollment"` never false-match.
                    if !line.contains(VOICE_ENROLLMENT_APP_CATEGORY) {
                        continue;
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(rec) = serde_json::from_str::<VoiceClipRecord>(trimmed) {
                        if rec.app_category == VOICE_ENROLLMENT_APP_CATEGORY {
                            out.push(rec);
                        }
                    }
                }
                Err(_) => break,
            }
        }
        out
    }

    /// Counts how many gold voice-enrollment clips are currently archived in `manifest.jsonl`.
    pub fn count_enrollment_clips(&self) -> usize {
        let _io = self.io_lock.lock();
        self.read_enrollment_manifest_locked().len()
    }

    /// Lists archived voice-enrollment clips whose WAV files still exist on disk
    /// in chronological order (Sample #1, #2, ...) so the UI can play back any enrolled sample.
    pub fn list_enrollment_clips(&self) -> Vec<shared_types::OwnerVoiceEnrollmentClip> {
        let _io = self.io_lock.lock();
        self.read_enrollment_manifest_locked()
            .into_iter()
            .filter(|r| self.root_dir.join(&r.audio_path).is_file())
            .map(|r| shared_types::OwnerVoiceEnrollmentClip {
                id: r.id,
                prompt_text: r.user_corrected_text.unwrap_or(r.raw_final_text),
                duration_secs: r.duration_ms as f64 / 1000.0,
                created_at: r.timestamp.to_rfc3339(),
            })
            .collect()
    }

    /// Reads an archived enrollment clip WAV by manifest ID and returns it as base64.
    /// Looks up the exact manifest entry to prevent arbitrary path access.
    pub fn read_enrollment_clip_wav_base64(&self, clip_id: &str) -> Result<String> {
        use base64::Engine as _;
        let target_id = clip_id.trim();
        if target_id.is_empty() {
            anyhow::bail!("clip_id must not be empty");
        }
        let _io = self.io_lock.lock();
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

        // Enrollment-specific fast path must ALSO skip invalid UTF-8 lines without truncating.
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
}
