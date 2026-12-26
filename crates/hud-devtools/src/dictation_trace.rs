use crate::live_dictation::{
    detect_dropped_words, LiveDictationEngine, LivePassPlan, RolloverEvent,
};
use chrono::{DateTime, Utc};
use perception::encode_pcm_16khz_to_wav;
use serde::Serialize;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAX_DICTATION_TRACE_BYTES: u64 = 4 * 1024 * 1024; // 4 MB cap with single .jsonl.1 rotation
const MAX_PASSES_PER_RECORD: usize = 240;
const MAX_RECENT_REPRO_PASSES: usize = 80;
const MAX_TURN_EVALS_PER_RECORD: usize = 32;
/// Maximum raw 16kHz audio captured in a user-flagged drop repro bundle (30 seconds so
/// typing a comment in the Flag composer never pushes the flagged utterance out of the WAV).
pub const MAX_REPRO_PCM_SAMPLES: usize = 16_000 * 30;

pub fn dictation_trace_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("computer-hud")
        .join("dictation-traces.jsonl")
}

pub fn dictation_repros_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("computer-hud")
        .join("dictation-repros")
}

pub fn tail_repro_pcm(pcm: &[f32]) -> Vec<f32> {
    let start = pcm.len().saturating_sub(MAX_REPRO_PCM_SAMPLES);
    pcm[start..].to_vec()
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DictationPassTrace {
    pub ts_ms: u64,
    pub samples: usize,
    pub win_start: usize,
    pub model: String,
    pub infer_ms: f64,
    pub raw: String,
    pub merged: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub desired: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backspaces: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub insert: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strategy: Option<String>,
    pub typed_ok: bool,
    pub typed_len: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RolloverTrace {
    pub kind: String,
    pub sample_count: usize,
    pub prev_window_start: usize,
    pub new_window_start: usize,
    pub typed_words: usize,
    pub preserved_held_back_words: usize,
}

impl From<&RolloverEvent> for RolloverTrace {
    fn from(ev: &RolloverEvent) -> Self {
        Self {
            kind: ev.kind.as_str().to_string(),
            sample_count: ev.sample_count,
            prev_window_start: ev.prev_window_start,
            new_window_start: ev.new_window_start,
            typed_words: ev.typed_words,
            preserved_held_back_words: ev.preserved_held_back_words,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TurnEvalTrace {
    pub ts_ms: u64,
    pub candidate_tail: String,
    pub decision: String,
    pub combined_score: f32,
    pub syntactic_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acoustic_eou: Option<f32>,
    pub context_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suppressed_reason: Option<String>,
    pub silence_ms: u64,
    pub due_hold_retry: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub countdown_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DictationTraceRecord {
    pub timestamp: String,
    pub session_id: String,
    pub reason: String,
    pub app_name: String,
    pub dual_model: bool,
    pub duration_ms: u64,
    pub pass_count: usize,
    pub skipped_idle_passes: usize,
    pub locked_anchor_fallbacks: usize,
    pub typed_text: String,
    pub last_transcript: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display_text: Option<String>,
    pub dropped_words: Vec<String>,
    pub anomalies: Vec<String>,
    pub rollovers: Vec<RolloverTrace>,
    pub passes: Vec<DictationPassTrace>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub turn_evals: Vec<TurnEvalTrace>,
}

/// Captures per-pass live dictation telemetry and flushes bounded JSONL diagnostic records
/// on session stop, context switch, and window rollover (so always-on sessions are tracked
/// even when the user never stops dictation).
#[derive(Debug, Clone)]
pub struct DictationTraceRecorder {
    session_id: String,
    started_at: DateTime<Utc>,
    started_instant: Instant,
    app_name: String,
    dual_model: bool,
    passes: Vec<DictationPassTrace>,
    recent_passes: VecDeque<DictationPassTrace>,
    turn_evals: Vec<TurnEvalTrace>,
    total_passes_in_segment: usize,
    failed_injections: usize,
    flushed_rollovers: usize,
    flushed_anchor_fallbacks: usize,
}

impl DictationTraceRecorder {
    pub fn new(session_id: impl Into<String>, app_name: impl Into<String>, dual_model: bool) -> Self {
        Self {
            session_id: session_id.into(),
            started_at: Utc::now(),
            started_instant: Instant::now(),
            app_name: app_name.into(),
            dual_model,
            passes: Vec::new(),
            recent_passes: VecDeque::new(),
            turn_evals: Vec::new(),
            total_passes_in_segment: 0,
            failed_injections: 0,
            flushed_rollovers: 0,
            flushed_anchor_fallbacks: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_pass(
        &mut self,
        sample_count: usize,
        window_start_sample: usize,
        model: &str,
        infer_ms: f64,
        raw: &str,
        plan: &LivePassPlan,
        typed_ok: bool,
        typed_len: usize,
    ) {
        self.total_passes_in_segment += 1;
        if plan.delta.is_some() && !typed_ok {
            self.failed_injections += 1;
        }
        if self.passes.len() >= MAX_PASSES_PER_RECORD {
            self.passes.remove(0);
        }
        let pass = DictationPassTrace {
            ts_ms: self.started_instant.elapsed().as_millis() as u64,
            samples: sample_count,
            win_start: window_start_sample,
            model: model.to_string(),
            infer_ms: (infer_ms * 10.0).round() / 10.0,
            raw: raw.trim().to_string(),
            merged: plan.merged_transcript.clone(),
            desired: plan.desired.clone(),
            backspaces: plan.delta.as_ref().map(|(bs, _)| *bs),
            insert: plan.delta.as_ref().map(|(_, ins)| ins.clone()),
            strategy: plan.strategy.map(|s| s.as_str().to_string()),
            typed_ok,
            typed_len,
        };
        if self.recent_passes.len() >= MAX_RECENT_REPRO_PASSES {
            self.recent_passes.pop_front();
        }
        self.recent_passes.push_back(pass.clone());
        self.passes.push(pass);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_turn_eval(
        &mut self,
        candidate: &str,
        eval: &dictation_core::TurnEvaluation,
        silence_ms: u64,
        due_hold_retry: bool,
        countdown_ms: Option<u64>,
    ) {
        if self.turn_evals.len() >= MAX_TURN_EVALS_PER_RECORD {
            self.turn_evals.remove(0);
        }
        let trimmed = candidate.trim();
        let tail_chars: Vec<char> = trimmed.chars().collect();
        let candidate_tail = if tail_chars.len() > 80 {
            format!(
                "…{}",
                tail_chars[tail_chars.len() - 80..].iter().collect::<String>()
            )
        } else {
            trimmed.to_string()
        };
        let decision = match eval.decision {
            dictation_core::TurnDecision::Hold => "hold".to_string(),
            dictation_core::TurnDecision::WaitMs(ms) => format!("wait:{ms}ms"),
        };
        let round3 = |v: f32| (v * 1000.0).round() / 1000.0;
        self.turn_evals.push(TurnEvalTrace {
            ts_ms: self.started_instant.elapsed().as_millis() as u64,
            candidate_tail,
            decision,
            combined_score: round3(eval.combined_score),
            syntactic_score: round3(eval.syntactic_score),
            acoustic_eou: eval.acoustic_eou.map(round3),
            context_score: round3(eval.context_score),
            suppressed_reason: eval.suppressed_reason.map(str::to_string),
            silence_ms,
            due_hold_retry,
            countdown_ms,
        });
    }

    pub fn has_new_rollover(&self, engine: &LiveDictationEngine) -> bool {
        engine.rollover_events.len() > self.flushed_rollovers
    }

    /// Computes active anomalies for the current segment without mutating recorder state,
    /// used to display live warning badges on the HUD card while streaming.
    pub fn live_anomalies(&self, engine: &LiveDictationEngine) -> Vec<String> {
        let mut anomalies = Vec::new();
        let new_anchor_fallbacks = engine
            .locked_anchor_fallbacks
            .saturating_sub(self.flushed_anchor_fallbacks);
        if new_anchor_fallbacks > 0 {
            anomalies.push(format!("locked_anchor_fallbacks:{new_anchor_fallbacks}"));
        }
        let preserved_total: usize = engine
            .rollover_events
            .iter()
            .skip(self.flushed_rollovers)
            .map(|r| r.preserved_held_back_words)
            .sum();
        if preserved_total > 0 {
            anomalies.push(format!("preserved_held_back_words:{preserved_total}"));
        }
        if self.failed_injections > 0 {
            anomalies.push(format!("failed_injections:{}", self.failed_injections));
        }
        anomalies
    }

    /// Non-mutating snapshot of the current trace segment (for user-flagged repros mid-stream).
    pub fn snapshot_record(
        &self,
        reason: &str,
        engine: &LiveDictationEngine,
        final_text: Option<&str>,
        display_text: Option<&str>,
    ) -> DictationTraceRecord {
        let rollovers: Vec<RolloverTrace> = engine
            .rollover_events
            .iter()
            .skip(self.flushed_rollovers)
            .map(RolloverTrace::from)
            .collect();
        let new_anchor_fallbacks = engine
            .locked_anchor_fallbacks
            .saturating_sub(self.flushed_anchor_fallbacks);
        let dropped_words = if let Some(ft) = final_text {
            let typed = engine.typed_text.trim();
            if !typed.is_empty() && !ft.trim().is_empty() {
                detect_dropped_words(ft, typed)
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let mut anomalies = Vec::new();
        if !dropped_words.is_empty() {
            anomalies.push(format!("dropped_words:{}", dropped_words.join(",")));
        }
        anomalies.extend(self.live_anomalies(engine));

        let passes = if self.passes.is_empty() {
            self.recent_passes.iter().cloned().collect()
        } else {
            self.passes.clone()
        };

        DictationTraceRecord {
            timestamp: Utc::now().to_rfc3339(),
            session_id: self.session_id.clone(),
            reason: reason.to_string(),
            app_name: self.app_name.clone(),
            dual_model: self.dual_model,
            duration_ms: self.started_instant.elapsed().as_millis() as u64,
            pass_count: self.total_passes_in_segment.max(passes.len()),
            skipped_idle_passes: engine.skipped_idle_passes,
            locked_anchor_fallbacks: new_anchor_fallbacks,
            typed_text: engine.typed_text.clone(),
            last_transcript: engine.last_transcript.clone(),
            final_text: final_text.map(str::to_string),
            display_text: display_text.map(str::to_string),
            dropped_words,
            anomalies,
            rollovers,
            passes,
            turn_evals: self.turn_evals.clone(),
        }
    }

    pub fn build_record(
        &mut self,
        reason: &str,
        engine: &LiveDictationEngine,
        final_text: Option<&str>,
        display_text: Option<&str>,
    ) -> Option<DictationTraceRecord> {
        let new_rollovers: Vec<RolloverTrace> = engine
            .rollover_events
            .iter()
            .skip(self.flushed_rollovers)
            .map(RolloverTrace::from)
            .collect();
        let has_content = self.total_passes_in_segment > 0
            || !engine.typed_text.trim().is_empty()
            || !engine.last_transcript.trim().is_empty()
            || final_text.is_some_and(|t| !t.trim().is_empty())
            || !new_rollovers.is_empty();
        if !has_content {
            return None;
        }

        let new_anchor_fallbacks = engine
            .locked_anchor_fallbacks
            .saturating_sub(self.flushed_anchor_fallbacks);

        let dropped_words = if let Some(ft) = final_text {
            let typed = engine.typed_text.trim();
            if !typed.is_empty() && !ft.trim().is_empty() {
                detect_dropped_words(ft, typed)
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let mut anomalies = Vec::new();
        if !dropped_words.is_empty() {
            anomalies.push(format!("dropped_words:{}", dropped_words.join(",")));
        }
        if new_anchor_fallbacks > 0 {
            anomalies.push(format!("locked_anchor_fallbacks:{new_anchor_fallbacks}"));
        }
        let preserved_total: usize = new_rollovers
            .iter()
            .map(|r| r.preserved_held_back_words)
            .sum();
        if preserved_total > 0 {
            anomalies.push(format!("preserved_held_back_words:{preserved_total}"));
        }
        if self.failed_injections > 0 {
            anomalies.push(format!("failed_injections:{}", self.failed_injections));
        }

        let record = DictationTraceRecord {
            timestamp: Utc::now().to_rfc3339(),
            session_id: self.session_id.clone(),
            reason: reason.to_string(),
            app_name: self.app_name.clone(),
            dual_model: self.dual_model,
            duration_ms: self.started_instant.elapsed().as_millis() as u64,
            pass_count: self.total_passes_in_segment,
            skipped_idle_passes: engine.skipped_idle_passes,
            locked_anchor_fallbacks: new_anchor_fallbacks,
            typed_text: engine.typed_text.clone(),
            last_transcript: engine.last_transcript.clone(),
            final_text: final_text.map(str::to_string),
            display_text: display_text.map(str::to_string),
            dropped_words,
            anomalies,
            rollovers: new_rollovers,
            passes: std::mem::take(&mut self.passes),
            turn_evals: std::mem::take(&mut self.turn_evals),
        };

        self.total_passes_in_segment = 0;
        self.failed_injections = 0;
        self.flushed_rollovers = engine.rollover_events.len();
        self.flushed_anchor_fallbacks = engine.locked_anchor_fallbacks;
        Some(record)
    }

    /// Flushes the current segment to `dictation-traces.jsonl` and logs a warning on anomalies.
    pub fn flush_to_disk(
        &mut self,
        reason: &str,
        engine: &LiveDictationEngine,
        final_text: Option<&str>,
        display_text: Option<&str>,
    ) -> Option<DictationTraceRecord> {
        let record = self.build_record(reason, engine, final_text, display_text)?;
        if !record.anomalies.is_empty() {
            tracing::warn!(
                session_id = %record.session_id,
                reason = %record.reason,
                app = %record.app_name,
                anomalies = ?record.anomalies,
                "live dictation trace anomaly detected"
            );
        }
        let path = dictation_trace_path();
        let _ = append_trace_record(&path, &record, MAX_DICTATION_TRACE_BYTES);
        Some(record)
    }

    /// Flushes any spoken segment before switching apps/tabs/worktrees and starts fresh telemetry.
    pub fn switch_context(
        &mut self,
        next_app_name: impl Into<String>,
        engine: &LiveDictationEngine,
    ) -> Option<DictationTraceRecord> {
        let flushed = self.flush_to_disk("context_switch", engine, None, None);
        self.started_at = Utc::now();
        self.started_instant = Instant::now();
        self.app_name = next_app_name.into();
        flushed
    }

    /// Flushes the current episode and resets all per-episode trace buffers (`session_id`,
    /// `passes`, `recent_passes`, timers) so subsequent dictation & flags start completely fresh.
    pub fn start_new_episode(
        &mut self,
        reason: &str,
        next_session_id: impl Into<String>,
        next_app_name: impl Into<String>,
        engine: &LiveDictationEngine,
    ) -> Option<DictationTraceRecord> {
        let flushed = self.flush_to_disk(reason, engine, None, None);
        self.session_id = next_session_id.into();
        self.started_at = Utc::now();
        self.started_instant = Instant::now();
        self.app_name = next_app_name.into();
        self.passes.clear();
        self.recent_passes.clear();
        self.turn_evals.clear();
        self.total_passes_in_segment = 0;
        self.failed_injections = 0;
        self.flushed_rollovers = engine.rollover_events.len();
        self.flushed_anchor_fallbacks = engine.locked_anchor_fallbacks;
        flushed
    }

    pub fn started_at(&self) -> DateTime<Utc> {
        self.started_at
    }
}

pub fn append_trace_record(
    path: &Path,
    record: &DictationTraceRecord,
    max_bytes: u64,
) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if let Ok(md) = std::fs::metadata(path) {
        if md.len() >= max_bytes {
            let rotated = path.with_extension("jsonl.1");
            let _ = std::fs::rename(path, rotated);
        }
    }
    let mut line = serde_json::to_string(record)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    line.push('\n');

    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    file.write_all(line.as_bytes())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptReplacement {
    pub from: String,
    pub to: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptEditDiff {
    pub original_text: String,
    pub edited_text: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub replacements: Vec<TranscriptReplacement>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub inserted_phrases: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub deleted_phrases: Vec<String>,
}

/// Computes a structured word-level diff between the original dictated transcript and the user's
/// edited transcript so offline personalization / debugging gets exact `(from -> to)` replacements,
/// dropped-word insertions, and hallucination deletions.
pub fn compute_transcript_edit_diff(
    original: &str,
    edited: &str,
) -> Option<TranscriptEditDiff> {
    let orig_trimmed = original.trim();
    let edit_trimmed = edited.trim();
    if edit_trimmed.is_empty() || orig_trimmed == edit_trimmed {
        return None;
    }

    let a: Vec<&str> = orig_trimmed.split_whitespace().collect();
    let b: Vec<&str> = edit_trimmed.split_whitespace().collect();
    let n = a.len();
    let m = b.len();

    // Guard against huge inputs (dictation cards are short, typically <200 words).
    if n.saturating_mul(m) > 250_000 {
        return Some(TranscriptEditDiff {
            original_text: orig_trimmed.to_string(),
            edited_text: edit_trimmed.to_string(),
            replacements: vec![TranscriptReplacement {
                from: orig_trimmed.to_string(),
                to: edit_trimmed.to_string(),
            }],
            inserted_phrases: Vec::new(),
            deleted_phrases: Vec::new(),
        });
    }

    // Standard LCS table on exact tokens (so casing/punctuation fixes are captured too).
    let mut dp = vec![vec![0u32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if a[i] == b[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }

    let mut replacements = Vec::new();
    let mut inserted_phrases = Vec::new();
    let mut deleted_phrases = Vec::new();
    let mut del_buf: Vec<&str> = Vec::new();
    let mut ins_buf: Vec<&str> = Vec::new();

    let flush_hunk = |del: &mut Vec<&str>,
                      ins: &mut Vec<&str>,
                      reps: &mut Vec<TranscriptReplacement>,
                      ins_list: &mut Vec<String>,
                      del_list: &mut Vec<String>| {
        match (del.is_empty(), ins.is_empty()) {
            (true, true) => {}
            (false, false) => {
                reps.push(TranscriptReplacement {
                    from: del.join(" "),
                    to: ins.join(" "),
                });
            }
            (true, false) => {
                ins_list.push(ins.join(" "));
            }
            (false, true) => {
                del_list.push(del.join(" "));
            }
        }
        del.clear();
        ins.clear();
    };

    let (mut i, mut j) = (0usize, 0usize);
    while i < n && j < m {
        if a[i] == b[j] {
            flush_hunk(
                &mut del_buf,
                &mut ins_buf,
                &mut replacements,
                &mut inserted_phrases,
                &mut deleted_phrases,
            );
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            del_buf.push(a[i]);
            i += 1;
        } else {
            ins_buf.push(b[j]);
            j += 1;
        }
    }
    while i < n {
        del_buf.push(a[i]);
        i += 1;
    }
    while j < m {
        ins_buf.push(b[j]);
        j += 1;
    }
    flush_hunk(
        &mut del_buf,
        &mut ins_buf,
        &mut replacements,
        &mut inserted_phrases,
        &mut deleted_phrases,
    );

    Some(TranscriptEditDiff {
        original_text: orig_trimmed.to_string(),
        edited_text: edit_trimmed.to_string(),
        replacements,
        inserted_phrases,
        deleted_phrases,
    })
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DictationReproSummary {
    pub json_path: String,
    pub wav_path: Option<String>,
    pub audio_seconds: f32,
    pub pass_count: usize,
    pub repros_dir: String,
    pub edited: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct DictationReproBundle<'a> {
    timestamp: String,
    card_id: &'a str,
    card_text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    corrected_text: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    edit_diff: Option<&'a TranscriptEditDiff>,
    expected_note: Option<&'a str>,
    wav_path: Option<&'a str>,
    audio_seconds: f32,
    trace: Option<&'a DictationTraceRecord>,
}

/// Persists a user-flagged dictation issue / edit repro bundle (`.wav` + `.json`) into `repros_dir`
/// so real-world dictation misses and user edits (with structured diff) can be used for offline
/// debugging and personalization.
#[allow(clippy::too_many_arguments)]
pub fn save_drop_repro_bundle(
    repros_dir: &Path,
    card_id: &str,
    card_text: &str,
    corrected_text: Option<&str>,
    edit_diff: Option<&TranscriptEditDiff>,
    expected_note: Option<&str>,
    trace: Option<&DictationTraceRecord>,
    pcm_16k: Option<&[f32]>,
) -> std::io::Result<DictationReproSummary> {
    std::fs::create_dir_all(repros_dir)?;
    let now = Utc::now();
    let ts_slug = now.format("%Y%m%d-%H%M%S-%3f").to_string();
    let id_slug: String = card_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(12)
        .collect();
    let stem = if id_slug.is_empty() {
        format!("drop-{ts_slug}")
    } else {
        format!("drop-{ts_slug}-{id_slug}")
    };

    let (wav_path_str, audio_seconds) = if let Some(pcm) = pcm_16k.filter(|p| !p.is_empty()) {
        let clamped = tail_repro_pcm(pcm);
        let secs = (clamped.len() as f32 / 16_000.0 * 10.0).round() / 10.0;
        let wav_bytes =
            encode_pcm_16khz_to_wav(&clamped).map_err(|e| std::io::Error::other(e.to_string()))?;
        let wav_path = repros_dir.join(format!("{stem}.wav"));
        write_private_file(&wav_path, &wav_bytes)?;
        (Some(wav_path.to_string_lossy().to_string()), secs)
    } else {
        (None, 0.0)
    };

    let cleaned_note = expected_note.map(str::trim).filter(|s| !s.is_empty());
    let cleaned_corrected = corrected_text.map(str::trim).filter(|s| !s.is_empty());
    let bundle = DictationReproBundle {
        timestamp: now.to_rfc3339(),
        card_id,
        card_text,
        corrected_text: cleaned_corrected,
        edit_diff,
        expected_note: cleaned_note,
        wav_path: wav_path_str.as_deref(),
        audio_seconds,
        trace,
    };
    let json_bytes = serde_json::to_vec_pretty(&bundle)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let json_path = repros_dir.join(format!("{stem}.json"));
    write_private_file(&json_path, &json_bytes)?;

    Ok(DictationReproSummary {
        json_path: json_path.to_string_lossy().to_string(),
        wav_path: wav_path_str,
        audio_seconds,
        pass_count: trace.map(|t| t.passes.len()).unwrap_or(0),
        repros_dir: repros_dir.to_string_lossy().to_string(),
        edited: edit_diff.is_some(),
    })
}

/// Up to 60s @ 16 kHz mono for Record-mode mishear repro bundles (covers full recent speaker turn).
pub const MAX_RECORD_REPRO_PCM_SAMPLES: usize = 16_000 * 60;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordReproTranscriptLine {
    pub id: String,
    pub timestamp: String,
    pub speaker: String,
    pub text: String,
}

pub struct RecordReproInput<'a> {
    pub trigger: &'a str,
    pub app_name: &'a str,
    pub model: &'a str,
    pub streaming_model: Option<&'a str>,
    pub dual_model: bool,
    pub mic_active: bool,
    pub vad_threshold: f32,
    pub excerpt: Option<&'a str>,
    pub expected_note: Option<&'a str>,
    pub transcripts: &'a [RecordReproTranscriptLine],
    pub system_pcm_16k: Option<&'a [f32]>,
    pub mic_pcm_16k: Option<&'a [f32]>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct RecordReproBundle<'a> {
    kind: &'static str,
    timestamp: String,
    trigger: &'a str,
    app_name: &'a str,
    model: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    streaming_model: Option<&'a str>,
    dual_model: bool,
    mic_active: bool,
    vad_threshold: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    excerpt: Option<&'a str>,
    expected_note: Option<&'a str>,
    /// Primary WAV path (`systemWavPath` if present, otherwise `micWavPath`) for uniform replay tooling.
    wav_path: Option<&'a str>,
    audio_seconds: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_wav_path: Option<&'a str>,
    system_audio_seconds: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    mic_wav_path: Option<&'a str>,
    mic_audio_seconds: f32,
    transcripts: &'a [RecordReproTranscriptLine],
}

fn clamp_record_pcm(pcm: &[f32]) -> &[f32] {
    if pcm.len() > MAX_RECORD_REPRO_PCM_SAMPLES {
        &pcm[pcm.len() - MAX_RECORD_REPRO_PCM_SAMPLES..]
    } else {
        pcm
    }
}

/// Persists a user-flagged Record-mode mishear bundle (`drop-<ts>-record.json` + `-system.wav`
/// and/or `-mic.wav`) directly into `repros_dir` so the `drop-*.json` watcher wakes immediately.
pub fn save_record_repro_bundle(
    repros_dir: &Path,
    input: RecordReproInput<'_>,
) -> std::io::Result<DictationReproSummary> {
    std::fs::create_dir_all(repros_dir)?;
    let now = Utc::now();
    let ts_slug = now.format("%Y%m%d-%H%M%S-%3f").to_string();
    let stem = format!("drop-{ts_slug}-record");

    let (sys_wav_str, sys_secs) = if let Some(pcm) = input.system_pcm_16k.filter(|p| !p.is_empty())
    {
        let clamped = clamp_record_pcm(pcm);
        let secs = (clamped.len() as f32 / 16_000.0 * 10.0).round() / 10.0;
        let wav_bytes =
            encode_pcm_16khz_to_wav(clamped).map_err(|e| std::io::Error::other(e.to_string()))?;
        let wav_path = repros_dir.join(format!("{stem}-system.wav"));
        write_private_file(&wav_path, &wav_bytes)?;
        (Some(wav_path.to_string_lossy().to_string()), secs)
    } else {
        (None, 0.0)
    };

    let (mic_wav_str, mic_secs) = if let Some(pcm) = input.mic_pcm_16k.filter(|p| !p.is_empty()) {
        let clamped = clamp_record_pcm(pcm);
        let secs = (clamped.len() as f32 / 16_000.0 * 10.0).round() / 10.0;
        let wav_bytes =
            encode_pcm_16khz_to_wav(clamped).map_err(|e| std::io::Error::other(e.to_string()))?;
        let wav_path = repros_dir.join(format!("{stem}-mic.wav"));
        write_private_file(&wav_path, &wav_bytes)?;
        (Some(wav_path.to_string_lossy().to_string()), secs)
    } else {
        (None, 0.0)
    };

    let primary_wav = sys_wav_str.as_deref().or(mic_wav_str.as_deref());
    let primary_secs = if sys_wav_str.is_some() {
        sys_secs
    } else {
        mic_secs
    };
    let cleaned_note = input.expected_note.map(str::trim).filter(|s| !s.is_empty());
    let cleaned_excerpt = input.excerpt.map(str::trim).filter(|s| !s.is_empty());

    let bundle = RecordReproBundle {
        kind: "record",
        timestamp: now.to_rfc3339(),
        trigger: input.trigger,
        app_name: input.app_name,
        model: input.model,
        streaming_model: input.streaming_model,
        dual_model: input.dual_model,
        mic_active: input.mic_active,
        vad_threshold: input.vad_threshold,
        excerpt: cleaned_excerpt,
        expected_note: cleaned_note,
        wav_path: primary_wav,
        audio_seconds: primary_secs,
        system_wav_path: sys_wav_str.as_deref(),
        system_audio_seconds: sys_secs,
        mic_wav_path: mic_wav_str.as_deref(),
        mic_audio_seconds: mic_secs,
        transcripts: input.transcripts,
    };
    let json_bytes = serde_json::to_vec_pretty(&bundle)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let json_path = repros_dir.join(format!("{stem}.json"));
    write_private_file(&json_path, &json_bytes)?;

    Ok(DictationReproSummary {
        json_path: json_path.to_string_lossy().to_string(),
        wav_path: primary_wav.map(str::to_string),
        audio_seconds: primary_secs,
        pass_count: input.transcripts.len(),
        repros_dir: repros_dir.to_string_lossy().to_string(),
        edited: false,
    })
}

fn write_private_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("repro.json");
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp-{}", uuid::Uuid::new_v4()));
    let write_res: std::io::Result<()> = (|| {
        let mut opts = std::fs::OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live_dictation::{DiffStrategy, RolloverKind};

    #[test]
    fn trace_recorder_detects_dropped_words_and_rotates_jsonl() {
        let mut engine = LiveDictationEngine::new(true);
        engine.typed_text = "I just tried to say and it did not work".to_string();
        engine.last_transcript = "I just tried to say capture and it did not work".to_string();
        engine.locked_anchor_fallbacks = 2;
        engine.rollover_events.push(RolloverEvent {
            kind: RolloverKind::PauseBoundary,
            sample_count: 160_000,
            prev_window_start: 0,
            new_window_start: 160_000,
            typed_words: 9,
            preserved_held_back_words: 1,
        });

        let mut rec = DictationTraceRecorder::new("sess-1", "Orca", true);
        let plan = LivePassPlan {
            merged_transcript: engine.last_transcript.clone(),
            desired: Some(engine.typed_text.clone()),
            delta: Some((0, " work".to_string())),
            strategy: Some(DiffStrategy::LockedPrefixAnchorAppend),
        };
        rec.record_pass(160_000, 0, "small.en-q5_1", 180.24, "work", &plan, true, 39);

        let record = rec
            .build_record(
                "stop",
                &engine,
                Some("I just tried to say capture and it did not work."),
                Some("I just tried to say capture and it did not work."),
            )
            .expect("should produce trace record");

        assert_eq!(record.dropped_words, vec!["capture".to_string()]);
        assert!(record.anomalies.iter().any(|a| a == "dropped_words:capture"));
        assert!(record
            .anomalies
            .iter()
            .any(|a| a == "locked_anchor_fallbacks:2"));
        assert!(record
            .anomalies
            .iter()
            .any(|a| a == "preserved_held_back_words:1"));
        assert_eq!(record.passes.len(), 1);
        assert_eq!(record.rollovers.len(), 1);

        let tmp = std::env::temp_dir().join(format!(
            "computer-hud-trace-test-{}.jsonl",
            std::process::id()
        ));
        let rotated = tmp.with_extension("jsonl.1");
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(&rotated);

        // Tiny max_bytes forces rotation on second write.
        append_trace_record(&tmp, &record, 100).expect("first write");
        append_trace_record(&tmp, &record, 100).expect("second write rotates");
        assert!(tmp.exists());
        assert!(rotated.exists());

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(&rotated);
    }

    #[test]
    fn save_drop_repro_bundle_writes_clamped_wav_and_json() {
        let dir = std::env::temp_dir().join(format!(
            "computer-hud-repro-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        // 35s synthetic PCM should be clamped to 30s (MAX_REPRO_PCM_SAMPLES).
        let pcm = vec![0.1f32; 16_000 * 35];
        let diff = compute_transcript_edit_diff(
            "I just tried to say and it did not",
            "I just tried to say capture and it did not",
        )
        .expect("diff present");
        let summary = save_drop_repro_bundle(
            &dir,
            "card-abc-123",
            "I just tried to say and it did not",
            Some("I just tried to say capture and it did not"),
            Some(&diff),
            Some("dropped the word capture"),
            None,
            Some(&pcm),
        )
        .expect("save repro bundle");

        assert!(summary.edited);
        assert!((summary.audio_seconds - 30.0).abs() < 0.05);
        let wav_path = PathBuf::from(summary.wav_path.expect("wav path"));
        let json_path = PathBuf::from(&summary.json_path);
        assert!(wav_path.exists());
        assert!(json_path.exists());
        let wav_bytes = std::fs::read(&wav_path).expect("read wav");
        assert_eq!(&wav_bytes[..4], b"RIFF");
        let json_text = std::fs::read_to_string(&json_path).expect("read json");
        assert!(json_text.contains("I just tried to say capture and it did not"));
        assert!(json_text.contains("\"insertedPhrases\""));
        assert!(json_text.contains("dropped the word capture"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compute_transcript_edit_diff_captures_replacements_insertions_and_deletions() {
        assert!(compute_transcript_edit_diff("hello world", "hello world").is_none());
        assert!(compute_transcript_edit_diff("hello world", "   ").is_none());

        let rep = compute_transcript_edit_diff(
            "restart call lima and check inter gravity",
            "restart Colima and check Antigravity",
        )
        .expect("replacement diff");
        assert_eq!(
            rep.replacements,
            vec![
                TranscriptReplacement {
                    from: "call lima".to_string(),
                    to: "Colima".to_string(),
                },
                TranscriptReplacement {
                    from: "inter gravity".to_string(),
                    to: "Antigravity".to_string(),
                },
            ]
        );
        assert!(rep.inserted_phrases.is_empty());
        assert!(rep.deleted_phrases.is_empty());

        let mixed = compute_transcript_edit_diff(
            "Mm check the build failed",
            "check the production build failed",
        )
        .expect("mixed diff");
        assert_eq!(mixed.deleted_phrases, vec!["Mm".to_string()]);
        assert_eq!(mixed.inserted_phrases, vec!["production".to_string()]);
        assert!(mixed.replacements.is_empty());
    }

    #[test]
    fn start_new_episode_isolates_trace_passes_and_session_id_after_flag() {
        let mut engine = LiveDictationEngine::new(false);
        engine.typed_text = "first episode text".to_string();
        engine.last_transcript = "first episode text".to_string();
        engine.locked_anchor_fallbacks = 1;

        let mut rec = DictationTraceRecorder::new("card-episode-1", "Orca", false);
        let plan1 = LivePassPlan {
            merged_transcript: "first episode text".to_string(),
            desired: Some("first episode text".to_string()),
            delta: Some((0, "first episode text".to_string())),
            strategy: Some(DiffStrategy::ExactTail),
        };
        rec.record_pass(
            32_000,
            0,
            "small.en-q5_1",
            120.0,
            "first episode text",
            &plan1,
            false,
            18,
        );

        let _ = rec.start_new_episode("flag_split", "card-episode-2", "Orca", &engine);
        engine.reset_for_context_switch(32_000);

        // Immediately after splitting, episode 2 has a clean session_id and zero leftover passes/anomalies.
        let snap_empty = rec.snapshot_record("user_flagged", &engine, None, None);
        assert_eq!(snap_empty.session_id, "card-episode-2");
        assert!(snap_empty.passes.is_empty());
        assert!(snap_empty.anomalies.is_empty());
        assert_eq!(snap_empty.typed_text, "");

        // Subsequent passes in episode 2 are recorded independently.
        engine.typed_text = "second episode".to_string();
        engine.last_transcript = "second episode".to_string();
        let plan2 = LivePassPlan {
            merged_transcript: "second episode".to_string(),
            desired: Some("second episode".to_string()),
            delta: Some((0, "second episode".to_string())),
            strategy: Some(DiffStrategy::ExactTail),
        };
        rec.record_pass(
            64_000,
            32_000,
            "small.en-q5_1",
            95.0,
            "second episode",
            &plan2,
            true,
            14,
        );
        let snap2 = rec.snapshot_record("user_flagged", &engine, None, None);
        assert_eq!(snap2.session_id, "card-episode-2");
        assert_eq!(snap2.passes.len(), 1);
        assert_eq!(snap2.passes[0].raw, "second episode");
        assert!(snap2.anomalies.is_empty());
    }

    #[test]
    fn save_record_repro_bundle_writes_system_and_mic_wavs_and_transcripts() {
        let dir = std::env::temp_dir().join(format!(
            "hud-record-repro-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let sys_pcm = vec![0.15f32; 16_000 * 3];
        let mic_pcm = vec![0.08f32; 16_000 * 2];
        let lines = vec![RecordReproTranscriptLine {
            id: "seg-1".into(),
            timestamp: "2026-12-25T09:50:00Z".into(),
            speaker: "system".into(),
            text: "They talked about Colima setup".into(),
        }];

        let summary = save_record_repro_bundle(
            &dir,
            RecordReproInput {
                trigger: "record_ui",
                app_name: "Zoom",
                model: "large-v3-turbo",
                streaming_model: Some("small.en-q5_1"),
                dual_model: true,
                mic_active: true,
                vad_threshold: 0.025,
                excerpt: Some("Colima setup"),
                expected_note: Some("they said kubernetes setup"),
                transcripts: &lines,
                system_pcm_16k: Some(&sys_pcm),
                mic_pcm_16k: Some(&mic_pcm),
            },
        )
        .expect("save record repro");

        let json_path = std::path::PathBuf::from(&summary.json_path);
        assert!(json_path.exists());
        assert!(
            json_path
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.starts_with("drop-") && n.ends_with("-record.json")),
            "bundle filename must match drop-*.json watcher glob: {json_path:?}"
        );
        assert_eq!(summary.audio_seconds, 3.0);
        assert_eq!(summary.pass_count, 1);

        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
        assert_eq!(parsed["kind"], "record");
        assert_eq!(parsed["expectedNote"], "they said kubernetes setup");
        assert_eq!(parsed["excerpt"], "Colima setup");
        assert_eq!(parsed["systemAudioSeconds"], 3.0);
        assert_eq!(parsed["micAudioSeconds"], 2.0);
        assert!(std::path::Path::new(parsed["systemWavPath"].as_str().unwrap()).exists());
        assert!(std::path::Path::new(parsed["micWavPath"].as_str().unwrap()).exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_turn_eval_captures_smart_turn_telemetry_and_clears_across_episodes() {
        let mut rec = DictationTraceRecorder::new("ep-1", "Orca", true);
        let mut engine = LiveDictationEngine::new(true);
        engine.typed_text = "See what the flow looks like.".to_string();
        engine.last_transcript = engine.typed_text.clone();

        let eval = dictation_core::TurnEvaluation {
            decision: dictation_core::TurnDecision::WaitMs(900),
            combined_score: 0.8642,
            syntactic_score: 0.9,
            acoustic_eou: Some(0.9123),
            context_score: 0.6,
            suppressed_reason: None,
        };
        rec.record_turn_eval(&engine.typed_text, &eval, 420, false, Some(1080));

        let snap = rec.snapshot_record("auto_submit", &engine, None, None);
        assert_eq!(snap.turn_evals.len(), 1);
        assert_eq!(snap.turn_evals[0].decision, "wait:900ms");
        assert_eq!(snap.turn_evals[0].acoustic_eou, Some(0.912));
        assert_eq!(snap.turn_evals[0].countdown_ms, Some(1080));
        assert_eq!(snap.turn_evals[0].suppressed_reason, None);

        let flushed = rec
            .build_record("auto_submit", &engine, None, None)
            .expect("record");
        assert_eq!(flushed.turn_evals.len(), 1);

        let _ = rec.start_new_episode("auto_submit", "ep-2", "Orca", &engine);
        let snap2 = rec.snapshot_record("stop", &engine, None, None);
        assert!(snap2.turn_evals.is_empty());
    }
}
