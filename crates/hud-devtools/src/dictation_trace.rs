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
const MAX_SLOW_PASS_LOG_BYTES: u64 = 1024 * 1024; // 1 MB cap with single .jsonl.1 rotation
const MAX_PASSES_PER_RECORD: usize = 240;
const MAX_RECENT_REPRO_PASSES: usize = 80;
const MAX_TURN_EVALS_PER_RECORD: usize = 32;
/// Latency threshold (milliseconds) above which a live dictation pass or active inter-pass gap
/// is flagged as a slow-pass anomaly and logged with its per-stage breakdown.
pub const SLOW_DICTATION_PASS_THRESHOLD_MS: f64 = 1_000.0;
/// Maximum raw 16kHz audio captured in a user-flagged drop repro bundle (30 seconds so
/// typing a comment in the Flag composer never pushes the flagged utterance out of the WAV).
pub const MAX_REPRO_PCM_SAMPLES: usize = 16_000 * 30;

fn round_ms_1(ms: f64) -> f64 {
    if ms.is_finite() && ms > 0.0 {
        (ms * 10.0).round() / 10.0
    } else {
        0.0
    }
}

pub fn dictation_trace_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("dictation-traces.jsonl")
}

pub fn slow_dictation_passes_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("slow-dictation-passes.jsonl")
}

pub fn dictation_repros_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("dictation-repros")
}

pub fn tail_repro_pcm(pcm: &[f32]) -> Vec<f32> {
    let start = pcm.len().saturating_sub(MAX_REPRO_PCM_SAMPLES);
    pcm[start..].to_vec()
}

/// Per-stage latency breakdown (milliseconds) for a single live dictation pipeline pass.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PassStageTimings {
    /// Pass kind (`"streaming"`, `"pause_polish"`, `"final"`, `"uncommitted"`, `"polish_aborted"`).
    pub kind: String,
    /// Active inter-pass gap since the previous pass finished while speech remained continuous
    /// (`0.0` on the first pass of an utterance or immediately after idle silence).
    pub active_gap_ms: f64,
    /// Audio ring snapshot + DSP (`snapshot_pcm_16khz_window_if_ready`).
    pub snapshot_dsp_ms: f64,
    /// Dictation loop Silero VAD + window framing (`detect_live_engine_recent_speech` + `slice_window_from`).
    #[serde(default)]
    pub slice_vad_ms: f64,
    /// Smart Turn ONNX evaluation wall time when run synchronously (`0.0` when off-path or skipped).
    #[serde(default)]
    pub turn_eval_ms: f64,
    /// Post-polish resumed-speech verification duration (`0.0` on non-polish passes).
    #[serde(default)]
    pub post_polish_check_ms: f64,
    /// Owner Voice Lock ANE verification duration (`0.0` when skipped/cached).
    pub voice_lock_ms: f64,
    /// Tokio `spawn_blocking` queue wait before the Whisper worker began executing.
    pub queue_ms: f64,
    /// `load_or_get_engine` duration (cold Metal model load / post-eviction reload).
    pub model_load_ms: f64,
    /// Eager CPU Silero VAD duration inside Whisper (`0.0` when `skip_eager_vad = true`).
    pub vad_ms: f64,
    /// `engine.state.lock()` contention wait against concurrent call/polish/prewarm passes.
    pub lock_wait_ms: f64,
    /// `run_whisper_pass_locked` duration (Metal GPU encode+decode + post-filters).
    pub decode_ms: f64,
    /// OS keystroke injection (`replace_tail_in_focused_app`) duration.
    pub inject_ms: f64,
    /// End-to-end pass wall time from loop tick start through post-inject commit.
    pub total_pass_ms: f64,
    /// Classified dominant bottleneck when `total_pass_ms >= 1000ms` or `active_gap_ms >= 1000ms`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bottleneck: Option<String>,
}

impl PassStageTimings {
    pub fn is_slow(&self) -> bool {
        self.total_pass_ms >= SLOW_DICTATION_PASS_THRESHOLD_MS
            || self.active_gap_ms >= SLOW_DICTATION_PASS_THRESHOLD_MS
    }

    pub fn effective_delay_ms(&self) -> f64 {
        self.total_pass_ms.max(self.active_gap_ms)
    }

    /// Identifies the single stage contributing the largest share of latency on this pass.
    pub fn classify_bottleneck(&self) -> &'static str {
        if self.active_gap_ms >= SLOW_DICTATION_PASS_THRESHOLD_MS
            && self.active_gap_ms > self.total_pass_ms
        {
            return "inter_pass_gap";
        }
        let accounted = self.snapshot_dsp_ms
            + self.slice_vad_ms
            + self.turn_eval_ms
            + self.post_polish_check_ms
            + self.voice_lock_ms
            + self.queue_ms
            + self.model_load_ms
            + self.vad_ms
            + self.lock_wait_ms
            + self.decode_ms
            + self.inject_ms;
        let other_overhead = (self.total_pass_ms - accounted).max(0.0);
        let candidates = [
            ("whisper_decode", self.decode_ms),
            ("model_load", self.model_load_ms),
            ("whisper_lock_wait", self.lock_wait_ms),
            ("spawn_blocking_queue", self.queue_ms),
            ("silero_vad", self.vad_ms),
            ("slice_silero_vad", self.slice_vad_ms),
            ("smart_turn_eval", self.turn_eval_ms),
            ("post_polish_check", self.post_polish_check_ms),
            ("audio_snapshot_dsp", self.snapshot_dsp_ms),
            ("voice_lock_ane", self.voice_lock_ms),
            ("os_keystroke_inject", self.inject_ms),
            ("other_overhead", other_overhead),
        ];
        candidates
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(name, ms)| if ms > 0.0 { name } else { "other_overhead" })
            .unwrap_or("other_overhead")
    }

    /// Rounds all stage timings to 0.1 ms and populates `bottleneck` when the pass is slow (`>= 1s`).
    pub fn finalized(mut self) -> Self {
        self.active_gap_ms = round_ms_1(self.active_gap_ms);
        self.snapshot_dsp_ms = round_ms_1(self.snapshot_dsp_ms);
        self.slice_vad_ms = round_ms_1(self.slice_vad_ms);
        self.turn_eval_ms = round_ms_1(self.turn_eval_ms);
        self.post_polish_check_ms = round_ms_1(self.post_polish_check_ms);
        self.voice_lock_ms = round_ms_1(self.voice_lock_ms);
        self.queue_ms = round_ms_1(self.queue_ms);
        self.model_load_ms = round_ms_1(self.model_load_ms);
        self.vad_ms = round_ms_1(self.vad_ms);
        self.lock_wait_ms = round_ms_1(self.lock_wait_ms);
        self.decode_ms = round_ms_1(self.decode_ms);
        self.inject_ms = round_ms_1(self.inject_ms);
        self.total_pass_ms = round_ms_1(self.total_pass_ms);
        self.bottleneck = if self.is_slow() {
            Some(self.classify_bottleneck().to_string())
        } else {
            None
        };
        self
    }
}

/// Utterance-level latency rollup persisted on every `DictationTraceRecord`.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DictationLatencySummary {
    pub max_pass_ms: f64,
    pub p95_pass_ms: f64,
    pub slow_pass_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slow_bottleneck: Option<String>,
    pub max_decode_ms: f64,
    pub max_snapshot_dsp_ms: f64,
    pub max_slice_vad_ms: f64,
    pub max_vad_ms: f64,
    pub max_model_load_ms: f64,
    pub max_lock_wait_ms: f64,
    pub max_queue_ms: f64,
    pub max_inject_ms: f64,
    pub max_active_gap_ms: f64,
}

/// Dedicated compact JSONL record written to `slow-dictation-passes.jsonl` whenever any pass
/// exceeds `SLOW_DICTATION_PASS_THRESHOLD_MS` (`>= 1000 ms`).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SlowDictationPassEvent {
    pub timestamp: String,
    pub session_id: String,
    pub app_name: String,
    pub model: String,
    pub audio_slice_secs: f64,
    pub infer_ms: f64,
    pub stages: PassStageTimings,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stages: Option<PassStageTimings>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency_summary: Option<DictationLatencySummary>,
    pub rollovers: Vec<RolloverTrace>,
    pub passes: Vec<DictationPassTrace>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub turn_evals: Vec<TurnEvalTrace>,
}

impl DictationTraceRecord {
    /// Returns a copy of this trace record with secrets, tokens, and PII redacted from every
    /// transcript field before persisting to disk.
    pub fn redacted(&self) -> Self {
        use shared_types::redact::redact_secrets_and_pii as scrub;
        let mut copy = self.clone();
        copy.typed_text = scrub(&copy.typed_text);
        copy.last_transcript = scrub(&copy.last_transcript);
        copy.final_text = copy.final_text.as_deref().map(scrub);
        copy.display_text = copy.display_text.as_deref().map(scrub);
        for p in &mut copy.passes {
            p.raw = scrub(&p.raw);
            p.merged = scrub(&p.merged);
            p.desired = p.desired.as_deref().map(scrub);
            p.insert = p.insert.as_deref().map(scrub);
        }
        for te in &mut copy.turn_evals {
            te.candidate_tail = scrub(&te.candidate_tail);
        }
        copy
    }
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
    slow_passes_in_segment: usize,
    max_slow_pass_ms: f64,
    worst_slow_bottleneck: Option<String>,
    flushed_rollovers: usize,
    flushed_anchor_fallbacks: usize,
    trace_path_override: Option<PathBuf>,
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
            slow_passes_in_segment: 0,
            max_slow_pass_ms: 0.0,
            worst_slow_bottleneck: None,
            flushed_rollovers: 0,
            flushed_anchor_fallbacks: 0,
            trace_path_override: None,
        }
    }

    /// Overrides the JSONL trace file destination (primarily for isolated tests/benchmarks).
    pub fn with_trace_path(mut self, path: PathBuf) -> Self {
        self.trace_path_override = Some(path);
        self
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
        let _ = self.record_pass_with_stages(
            sample_count,
            window_start_sample,
            model,
            infer_ms,
            raw,
            plan,
            typed_ok,
            typed_len,
            None,
        );
    }

    /// Records a live dictation pass along with optional per-stage latency timings.
    /// Returns `Some(SlowDictationPassEvent)` whenever the pass or its active inter-pass gap
    /// exceeds `SLOW_DICTATION_PASS_THRESHOLD_MS` (`>= 1000 ms`) so callers can persist it
    /// to `slow-dictation-passes.jsonl` outside the recorder lock.
    #[allow(clippy::too_many_arguments)]
    pub fn record_pass_with_stages(
        &mut self,
        sample_count: usize,
        window_start_sample: usize,
        model: &str,
        infer_ms: f64,
        raw: &str,
        plan: &LivePassPlan,
        typed_ok: bool,
        typed_len: usize,
        stages: Option<PassStageTimings>,
    ) -> Option<SlowDictationPassEvent> {
        self.total_passes_in_segment += 1;
        if plan.delta.is_some() && !typed_ok {
            self.failed_injections += 1;
        }
        if self.passes.len() >= MAX_PASSES_PER_RECORD {
            self.passes.remove(0);
        }
        let rounded_infer = round_ms_1(infer_ms);
        let finalized_stages = stages.map(PassStageTimings::finalized);
        let slow_event = self.maybe_register_slow_pass(
            sample_count,
            window_start_sample,
            model,
            rounded_infer,
            finalized_stages.as_ref(),
            None,
        );
        let pass = DictationPassTrace {
            ts_ms: self.started_instant.elapsed().as_millis() as u64,
            samples: sample_count,
            win_start: window_start_sample,
            model: model.to_string(),
            infer_ms: rounded_infer,
            raw: raw.trim().to_string(),
            merged: plan.merged_transcript.clone(),
            desired: plan.desired.clone(),
            backspaces: plan.delta.as_ref().map(|(bs, _)| *bs),
            insert: plan.delta.as_ref().map(|(_, ins)| ins.clone()),
            strategy: plan.strategy.map(|s| s.as_str().to_string()),
            typed_ok,
            typed_len,
            stages: finalized_stages,
        };
        if self.recent_passes.len() >= MAX_RECENT_REPRO_PASSES {
            self.recent_passes.pop_front();
        }
        self.recent_passes.push_back(pass.clone());
        self.passes.push(pass);
        slow_event
    }

    /// Records a slow (`>= 1000 ms`) pass that did not commit a `LivePassPlan` (for example:
    /// empty transcript, `active_user_input` skip, aborted pause-polish, or Whisper error) so
    /// stalls never vanish silently between committed passes. No-op when under 1000 ms.
    #[allow(clippy::too_many_arguments)]
    pub fn record_uncommitted_slow_pass(
        &mut self,
        sample_count: usize,
        window_start_sample: usize,
        model: &str,
        infer_ms: f64,
        raw: &str,
        typed_len: usize,
        stages: PassStageTimings,
        note: &str,
    ) -> Option<SlowDictationPassEvent> {
        let finalized = stages.finalized();
        let rounded_infer = round_ms_1(infer_ms);
        if !finalized.is_slow() && rounded_infer < SLOW_DICTATION_PASS_THRESHOLD_MS {
            return None;
        }
        let slow_event = self.maybe_register_slow_pass(
            sample_count,
            window_start_sample,
            model,
            rounded_infer,
            Some(&finalized),
            Some(note.to_string()),
        );
        if self.passes.len() >= MAX_PASSES_PER_RECORD {
            self.passes.remove(0);
        }
        let pass = DictationPassTrace {
            ts_ms: self.started_instant.elapsed().as_millis() as u64,
            samples: sample_count,
            win_start: window_start_sample,
            model: model.to_string(),
            infer_ms: rounded_infer,
            raw: raw.trim().to_string(),
            merged: String::new(),
            desired: None,
            backspaces: None,
            insert: None,
            strategy: Some(note.to_string()),
            typed_ok: false,
            typed_len,
            stages: Some(finalized),
        };
        if self.recent_passes.len() >= MAX_RECENT_REPRO_PASSES {
            self.recent_passes.pop_front();
        }
        self.recent_passes.push_back(pass.clone());
        self.passes.push(pass);
        slow_event
    }

    fn maybe_register_slow_pass(
        &mut self,
        sample_count: usize,
        window_start_sample: usize,
        model: &str,
        rounded_infer_ms: f64,
        stages: Option<&PassStageTimings>,
        note: Option<String>,
    ) -> Option<SlowDictationPassEvent> {
        let is_slow = stages
            .map(PassStageTimings::is_slow)
            .unwrap_or(false)
            || rounded_infer_ms >= SLOW_DICTATION_PASS_THRESHOLD_MS;
        if !is_slow {
            return None;
        }
        let delay_ms = stages
            .map(PassStageTimings::effective_delay_ms)
            .unwrap_or(rounded_infer_ms)
            .max(rounded_infer_ms);
        let bottleneck = stages
            .and_then(|s| s.bottleneck.clone())
            .or_else(|| stages.map(|s| s.classify_bottleneck().to_string()))
            .unwrap_or_else(|| "whisper_decode".to_string());

        self.slow_passes_in_segment += 1;
        if delay_ms >= self.max_slow_pass_ms {
            self.max_slow_pass_ms = delay_ms;
            self.worst_slow_bottleneck = Some(bottleneck.clone());
        }

        let slice_secs =
            ((sample_count.saturating_sub(window_start_sample) as f64 / 16_000.0) * 100.0).round()
                / 100.0;
        let event_stages = stages.cloned().unwrap_or_else(|| {
            PassStageTimings {
                kind: "streaming".to_string(),
                decode_ms: rounded_infer_ms,
                total_pass_ms: rounded_infer_ms,
                bottleneck: Some(bottleneck),
                ..Default::default()
            }
            .finalized()
        });
        Some(SlowDictationPassEvent {
            timestamp: Utc::now().to_rfc3339(),
            session_id: self.session_id.clone(),
            app_name: self.app_name.clone(),
            model: model.to_string(),
            audio_slice_secs: slice_secs,
            infer_ms: rounded_infer_ms,
            stages: event_stages,
            note,
        })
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
        if self.slow_passes_in_segment > 0 {
            let bottleneck = self
                .worst_slow_bottleneck
                .as_deref()
                .unwrap_or("whisper_decode");
            anomalies.push(format!(
                "slow_passes:{}:max={:.0}ms:{bottleneck}",
                self.slow_passes_in_segment, self.max_slow_pass_ms
            ));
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
        let latency_summary = compute_latency_summary(&passes);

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
            latency_summary,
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
        if self.slow_passes_in_segment > 0 {
            let bottleneck = self
                .worst_slow_bottleneck
                .as_deref()
                .unwrap_or("whisper_decode");
            anomalies.push(format!(
                "slow_passes:{}:max={:.0}ms:{bottleneck}",
                self.slow_passes_in_segment, self.max_slow_pass_ms
            ));
        }

        let passes = std::mem::take(&mut self.passes);
        let latency_summary = compute_latency_summary(&passes);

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
            latency_summary,
            rollovers: new_rollovers,
            passes,
            turn_evals: std::mem::take(&mut self.turn_evals),
        };

        self.total_passes_in_segment = 0;
        self.failed_injections = 0;
        self.slow_passes_in_segment = 0;
        self.max_slow_pass_ms = 0.0;
        self.worst_slow_bottleneck = None;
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
        if cfg!(test) && self.trace_path_override.is_none() {
            return Some(record);
        }
        let path = self
            .trace_path_override
            .clone()
            .unwrap_or_else(dictation_trace_path);
        let scrubbed = record.redacted();
        let _ = append_trace_record(&path, &scrubbed, MAX_DICTATION_TRACE_BYTES);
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

    /// Resets per-episode trace buffers (`session_id`, `passes`, `recent_passes`, timers) without
    /// writing any trace record to disk (used when privacy pause / Secure Input is active).
    pub fn reset_episode_without_flush(
        &mut self,
        next_session_id: impl Into<String>,
        next_app_name: impl Into<String>,
        engine: &LiveDictationEngine,
    ) {
        self.session_id = next_session_id.into();
        self.started_at = Utc::now();
        self.started_instant = Instant::now();
        self.app_name = next_app_name.into();
        self.passes.clear();
        self.recent_passes.clear();
        self.turn_evals.clear();
        self.total_passes_in_segment = 0;
        self.failed_injections = 0;
        self.slow_passes_in_segment = 0;
        self.max_slow_pass_ms = 0.0;
        self.worst_slow_bottleneck = None;
        self.flushed_rollovers = engine.rollover_events.len();
        self.flushed_anchor_fallbacks = engine.locked_anchor_fallbacks;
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
        self.reset_episode_without_flush(next_session_id, next_app_name, engine);
        flushed
    }

    pub fn started_at(&self) -> DateTime<Utc> {
        self.started_at
    }
}

/// Computes an utterance-level latency summary (`max_pass_ms`, `p95_pass_ms`, `slow_pass_count`,
/// dominant bottleneck, and per-stage maxima) across recorded passes.
pub fn compute_latency_summary(passes: &[DictationPassTrace]) -> Option<DictationLatencySummary> {
    if passes.is_empty() {
        return None;
    }
    let mut delays: Vec<f64> = Vec::with_capacity(passes.len());
    let mut slow_pass_count = 0usize;
    let mut worst_slow_ms = 0.0f64;
    let mut slow_bottleneck: Option<String> = None;
    let mut max_decode_ms = 0.0f64;
    let mut max_snapshot_dsp_ms = 0.0f64;
    let mut max_slice_vad_ms = 0.0f64;
    let mut max_vad_ms = 0.0f64;
    let mut max_model_load_ms = 0.0f64;
    let mut max_lock_wait_ms = 0.0f64;
    let mut max_queue_ms = 0.0f64;
    let mut max_inject_ms = 0.0f64;
    let mut max_active_gap_ms = 0.0f64;

    for pass in passes {
        let delay = pass
            .stages
            .as_ref()
            .map(PassStageTimings::effective_delay_ms)
            .unwrap_or(pass.infer_ms)
            .max(pass.infer_ms);
        delays.push(delay);
        if let Some(st) = pass.stages.as_ref() {
            max_decode_ms = max_decode_ms.max(st.decode_ms);
            max_snapshot_dsp_ms = max_snapshot_dsp_ms.max(st.snapshot_dsp_ms);
            max_slice_vad_ms = max_slice_vad_ms.max(st.slice_vad_ms);
            max_vad_ms = max_vad_ms.max(st.vad_ms);
            max_model_load_ms = max_model_load_ms.max(st.model_load_ms);
            max_lock_wait_ms = max_lock_wait_ms.max(st.lock_wait_ms);
            max_queue_ms = max_queue_ms.max(st.queue_ms);
            max_inject_ms = max_inject_ms.max(st.inject_ms);
            max_active_gap_ms = max_active_gap_ms.max(st.active_gap_ms);
            if st.is_slow() || pass.infer_ms >= SLOW_DICTATION_PASS_THRESHOLD_MS {
                slow_pass_count += 1;
                if delay >= worst_slow_ms {
                    worst_slow_ms = delay;
                    slow_bottleneck = st
                        .bottleneck
                        .clone()
                        .or_else(|| Some(st.classify_bottleneck().to_string()));
                }
            }
        } else {
            max_decode_ms = max_decode_ms.max(pass.infer_ms);
            if pass.infer_ms >= SLOW_DICTATION_PASS_THRESHOLD_MS {
                slow_pass_count += 1;
                if delay >= worst_slow_ms {
                    worst_slow_ms = delay;
                    slow_bottleneck = Some("whisper_decode".to_string());
                }
            }
        }
    }

    delays.sort_by(|a, b| a.total_cmp(b));
    let max_pass_ms = round_ms_1(*delays.last().unwrap_or(&0.0));
    let p95_idx = ((delays.len() as f64) * 0.95).ceil().max(1.0) as usize - 1;
    let p95_pass_ms = round_ms_1(delays[p95_idx.min(delays.len() - 1)]);

    Some(DictationLatencySummary {
        max_pass_ms,
        p95_pass_ms,
        slow_pass_count,
        slow_bottleneck,
        max_decode_ms: round_ms_1(max_decode_ms),
        max_snapshot_dsp_ms: round_ms_1(max_snapshot_dsp_ms),
        max_slice_vad_ms: round_ms_1(max_slice_vad_ms),
        max_vad_ms: round_ms_1(max_vad_ms),
        max_model_load_ms: round_ms_1(max_model_load_ms),
        max_lock_wait_ms: round_ms_1(max_lock_wait_ms),
        max_queue_ms: round_ms_1(max_queue_ms),
        max_inject_ms: round_ms_1(max_inject_ms),
        max_active_gap_ms: round_ms_1(max_active_gap_ms),
    })
}

fn append_jsonl_line<T: Serialize>(path: &Path, value: &T, max_bytes: u64) -> std::io::Result<()> {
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
    let mut line = serde_json::to_string(value)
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

pub fn append_trace_record(
    path: &Path,
    record: &DictationTraceRecord,
    max_bytes: u64,
) -> std::io::Result<()> {
    append_jsonl_line(path, record, max_bytes)
}

/// Appends a single slow (`>= 1s`) dictation pass event to a bounded JSONL file
/// (default `slow_dictation_passes_path()`, 1 MB cap with `.jsonl.1` rotation).
pub fn append_slow_pass_event(
    path: &Path,
    event: &SlowDictationPassEvent,
    max_bytes: u64,
) -> std::io::Result<()> {
    append_jsonl_line(path, event, max_bytes)
}

/// Convenience helper that emits a structured `tracing::warn!` and appends the event to
/// `slow_dictation_passes_path()`. Safe to call from a blocking background task.
pub fn emit_and_persist_slow_pass_event(event: &SlowDictationPassEvent) {
    let st = &event.stages;
    tracing::warn!(
        session_id = %event.session_id,
        app = %event.app_name,
        model = %event.model,
        kind = %st.kind,
        audio_slice_secs = event.audio_slice_secs,
        total_pass_ms = st.total_pass_ms,
        active_gap_ms = st.active_gap_ms,
        bottleneck = st.bottleneck.as_deref().unwrap_or("unknown"),
        snapshot_dsp_ms = st.snapshot_dsp_ms,
        slice_vad_ms = st.slice_vad_ms,
        turn_eval_ms = st.turn_eval_ms,
        post_polish_check_ms = st.post_polish_check_ms,
        voice_lock_ms = st.voice_lock_ms,
        queue_ms = st.queue_ms,
        model_load_ms = st.model_load_ms,
        vad_ms = st.vad_ms,
        lock_wait_ms = st.lock_wait_ms,
        decode_ms = st.decode_ms,
        inject_ms = st.inject_ms,
        note = event.note.as_deref().unwrap_or(""),
        "slow dictation pipeline pass (>1s)"
    );
    let path = slow_dictation_passes_path();
    let _ = append_slow_pass_event(&path, event, MAX_SLOW_PASS_LOG_BYTES);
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

impl TranscriptEditDiff {
    pub fn redacted(&self) -> Self {
        use shared_types::redact::redact_secrets_and_pii as scrub;
        Self {
            original_text: scrub(&self.original_text),
            edited_text: scrub(&self.edited_text),
            replacements: self
                .replacements
                .iter()
                .map(|r| TranscriptReplacement {
                    from: scrub(&r.from),
                    to: scrub(&r.to),
                })
                .collect(),
            inserted_phrases: self.inserted_phrases.iter().map(|s| scrub(s)).collect(),
            deleted_phrases: self.deleted_phrases.iter().map(|s| scrub(s)).collect(),
        }
    }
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub feedback_tags: Vec<String>,
}

/// Normalizes user feedback tags (e.g. `"Too fast"` / `"too-fast"` -> `"too_fast"`),
/// deduplicates in insertion order, and caps length/count so repro bundles stay clean.
pub fn sanitize_feedback_tags(tags: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for raw in tags {
        if out.len() >= 8 {
            break;
        }
        let mut normalized = String::new();
        let mut prev_underscore = false;
        for ch in raw.trim().chars() {
            if normalized.len() >= 40 {
                break;
            }
            if ch.is_ascii_alphanumeric() {
                normalized.push(ch.to_ascii_lowercase());
                prev_underscore = false;
            } else if (ch == '_' || ch == '-' || ch.is_whitespace())
                && !normalized.is_empty()
                && !prev_underscore
            {
                normalized.push('_');
                prev_underscore = true;
            }
        }
        while normalized.ends_with('_') {
            normalized.pop();
        }
        if !normalized.is_empty() && !out.contains(&normalized) {
            out.push(normalized);
        }
    }
    out
}

/// Returns `true` when the submission is purely positive thumbs-up feedback (`["good"]`)
/// with no transcript edit and no free-text issue note.
pub fn is_positive_feedback(
    tags: &[String],
    corrected_text: Option<&str>,
    expected_note: Option<&str>,
) -> bool {
    let has_edit = corrected_text.map(str::trim).is_some_and(|s| !s.is_empty());
    let has_note = expected_note.map(str::trim).is_some_and(|s| !s.is_empty());
    !has_edit && !has_note && tags.len() == 1 && tags[0] == "good"
}

/// Combines structured feedback tags and an optional free-text note into a single searchable
/// summary line for `dev-recorder` flags and work events.
pub fn format_feedback_note(tags: &[String], note: Option<&str>) -> Option<String> {
    let clean_note = note.map(str::trim).filter(|s| !s.is_empty());
    if tags.is_empty() {
        return clean_note.map(str::to_string);
    }
    let tag_prefix = format!("[{}]", tags.join(", "));
    match clean_note {
        Some(n) => Some(format!("{tag_prefix} {n}")),
        None => Some(tag_prefix),
    }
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    feedback_tags: &'a Vec<String>,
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
    feedback_tags: &[String],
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
    let cleaned_note = expected_note.map(str::trim).filter(|s| !s.is_empty());
    let cleaned_corrected = corrected_text.map(str::trim).filter(|s| !s.is_empty());
    let cleaned_tags = sanitize_feedback_tags(feedback_tags);
    let prefix = if is_positive_feedback(&cleaned_tags, cleaned_corrected, cleaned_note) {
        "good"
    } else {
        "drop"
    };
    let stem = if id_slug.is_empty() {
        format!("{prefix}-{ts_slug}")
    } else {
        format!("{prefix}-{ts_slug}-{id_slug}")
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

    let scrubbed_card_text = shared_types::redact::redact_secrets_and_pii(card_text);
    let scrubbed_corrected = cleaned_corrected.map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_note = cleaned_note.map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_diff = edit_diff.map(TranscriptEditDiff::redacted);
    let scrubbed_trace = trace.map(DictationTraceRecord::redacted);

    let bundle = DictationReproBundle {
        timestamp: now.to_rfc3339(),
        card_id,
        card_text: &scrubbed_card_text,
        corrected_text: scrubbed_corrected.as_deref(),
        edit_diff: scrubbed_diff.as_ref(),
        feedback_tags: &cleaned_tags,
        expected_note: scrubbed_note.as_deref(),
        wav_path: wav_path_str.as_deref(),
        audio_seconds,
        trace: scrubbed_trace.as_ref(),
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
        feedback_tags: cleaned_tags,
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
    let scrubbed_note = cleaned_note.map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_excerpt = cleaned_excerpt.map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_transcripts: Vec<RecordReproTranscriptLine> = input
        .transcripts
        .iter()
        .map(|line| RecordReproTranscriptLine {
            id: line.id.clone(),
            timestamp: line.timestamp.clone(),
            speaker: line.speaker.clone(),
            text: shared_types::redact::redact_secrets_and_pii(&line.text),
        })
        .collect();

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
        excerpt: scrubbed_excerpt.as_deref(),
        expected_note: scrubbed_note.as_deref(),
        wav_path: primary_wav,
        audio_seconds: primary_secs,
        system_wav_path: sys_wav_str.as_deref(),
        system_audio_seconds: sys_secs,
        mic_wav_path: mic_wav_str.as_deref(),
        mic_audio_seconds: mic_secs,
        transcripts: &scrubbed_transcripts,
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
        feedback_tags: Vec::new(),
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
            &["Too fast".to_string(), "wrong_words".to_string(), "too-fast".to_string()],
            Some("dropped the word capture"),
            None,
            Some(&pcm),
        )
        .expect("save repro bundle");

        assert!(summary.edited);
        assert_eq!(summary.feedback_tags, vec!["too_fast", "wrong_words"]);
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
        assert!(json_text.contains("\"feedbackTags\""));
        assert!(json_text.contains("\"too_fast\""));
        assert!(json_text.contains("dropped the word capture"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sanitize_feedback_tags_and_format_note_behave_cleanly() {
        let tags = sanitize_feedback_tags(&[
            " Too Fast ".to_string(),
            "too-fast".to_string(),
            "Didn't Submit".to_string(),
            "   ".to_string(),
            "wrong_words".to_string(),
        ]);
        assert_eq!(tags, vec!["too_fast", "didnt_submit", "wrong_words"]);
        assert_eq!(
            format_feedback_note(&tags, Some("cut me off")),
            Some("[too_fast, didnt_submit, wrong_words] cut me off".to_string())
        );
        assert_eq!(
            format_feedback_note(&tags, None),
            Some("[too_fast, didnt_submit, wrong_words]".to_string())
        );
        assert_eq!(format_feedback_note(&[], Some("  only note ")), Some("only note".to_string()));
        assert_eq!(format_feedback_note(&[], Some("   ")), None);

        // Positive thumbs-up bundles use `good-*.json` prefix so issue watchers (`drop-*.json`)
        // never false-fire on positive examples.
        assert!(is_positive_feedback(&["good".to_string()], None, None));
        assert!(!is_positive_feedback(&["good".to_string()], None, Some("actually too slow")));
        assert!(!is_positive_feedback(&["too_fast".to_string()], None, None));

        let dir = std::env::temp_dir().join(format!(
            "computer-hud-good-repro-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let good = save_drop_repro_bundle(
            &dir,
            "card-good-1",
            "Ship it now.",
            None,
            None,
            &["good".to_string()],
            None,
            None,
            None,
        )
        .expect("save positive bundle");
        let file_name = Path::new(&good.json_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");
        assert!(
            file_name.starts_with("good-"),
            "positive feedback bundle must use good-* prefix, got {file_name}"
        );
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

    #[test]
    fn pass_stage_timings_classifies_every_bottleneck_and_threshold() {
        let fast = PassStageTimings {
            kind: "streaming".into(),
            decode_ms: 140.0,
            total_pass_ms: 165.0,
            ..Default::default()
        }
        .finalized();
        assert!(!fast.is_slow());
        assert_eq!(fast.bottleneck, None);

        let decode_slow = PassStageTimings {
            kind: "streaming".into(),
            snapshot_dsp_ms: 5.0,
            decode_ms: 1240.0,
            inject_ms: 12.0,
            total_pass_ms: 1260.0,
            ..Default::default()
        }
        .finalized();
        assert!(decode_slow.is_slow());
        assert_eq!(decode_slow.bottleneck.as_deref(), Some("whisper_decode"));

        let load_slow = PassStageTimings {
            kind: "pause_polish".into(),
            model_load_ms: 1680.0,
            decode_ms: 210.0,
            total_pass_ms: 1900.0,
            ..Default::default()
        }
        .finalized();
        assert_eq!(load_slow.bottleneck.as_deref(), Some("model_load"));

        let lock_slow = PassStageTimings {
            kind: "streaming".into(),
            lock_wait_ms: 1150.0,
            decode_ms: 120.0,
            total_pass_ms: 1280.0,
            ..Default::default()
        }
        .finalized();
        assert_eq!(lock_slow.bottleneck.as_deref(), Some("whisper_lock_wait"));

        let inject_slow = PassStageTimings {
            kind: "streaming".into(),
            decode_ms: 110.0,
            inject_ms: 1050.0,
            total_pass_ms: 1170.0,
            ..Default::default()
        }
        .finalized();
        assert_eq!(inject_slow.bottleneck.as_deref(), Some("os_keystroke_inject"));

        let gap_slow = PassStageTimings {
            kind: "streaming".into(),
            active_gap_ms: 1450.0,
            decode_ms: 140.0,
            total_pass_ms: 160.0,
            ..Default::default()
        }
        .finalized();
        assert!(gap_slow.is_slow());
        assert_eq!(gap_slow.bottleneck.as_deref(), Some("inter_pass_gap"));

        let slice_vad_slow = PassStageTimings {
            kind: "streaming".into(),
            snapshot_dsp_ms: 12.0,
            slice_vad_ms: 720.0,
            decode_ms: 350.0,
            total_pass_ms: 1090.0,
            ..Default::default()
        }
        .finalized();
        assert_eq!(
            slice_vad_slow.bottleneck.as_deref(),
            Some("slice_silero_vad")
        );

        let post_polish_slow = PassStageTimings {
            kind: "pause_polish".into(),
            decode_ms: 420.0,
            post_polish_check_ms: 820.0,
            total_pass_ms: 1250.0,
            ..Default::default()
        }
        .finalized();
        assert_eq!(
            post_polish_slow.bottleneck.as_deref(),
            Some("post_polish_check")
        );

        let turn_slow = PassStageTimings {
            kind: "streaming".into(),
            turn_eval_ms: 680.0,
            decode_ms: 350.0,
            total_pass_ms: 1050.0,
            ..Default::default()
        }
        .finalized();
        assert_eq!(turn_slow.bottleneck.as_deref(), Some("smart_turn_eval"));
    }

    #[test]
    fn trace_recorder_flags_slow_passes_in_anomalies_summary_and_jsonl() {
        let mut rec = DictationTraceRecorder::new("lat-1", "Orca", true);
        let engine = LiveDictationEngine::new(true);
        let plan = LivePassPlan {
            merged_transcript: "check latency".into(),
            desired: Some("check latency".into()),
            delta: Some((0, "check latency".into())),
            strategy: None,
        };

        // Normal fast pass -> no slow event, no anomaly.
        let ev_fast = rec.record_pass_with_stages(
            16_000,
            0,
            "small.en-q5_1",
            120.0,
            "check",
            &plan,
            true,
            5,
            Some(PassStageTimings {
                kind: "streaming".into(),
                snapshot_dsp_ms: 4.0,
                decode_ms: 118.0,
                inject_ms: 8.0,
                total_pass_ms: 132.0,
                ..Default::default()
            }),
        );
        assert!(ev_fast.is_none());
        assert!(rec.live_anomalies(&engine).is_empty());

        // Slow pass >= 1000ms -> returns SlowDictationPassEvent & surfaces anomaly.
        let ev_slow = rec
            .record_pass_with_stages(
                48_000,
                0,
                "small.en-q5_1",
                1380.0,
                "check latency",
                &plan,
                true,
                13,
                Some(PassStageTimings {
                    kind: "streaming".into(),
                    snapshot_dsp_ms: 18.0,
                    slice_vad_ms: 45.0,
                    vad_ms: 32.0,
                    lock_wait_ms: 1120.0,
                    decode_ms: 260.0,
                    inject_ms: 10.0,
                    total_pass_ms: 1485.0,
                    ..Default::default()
                }),
            )
            .expect("slow pass event");
        assert_eq!(
            ev_slow.stages.bottleneck.as_deref(),
            Some("whisper_lock_wait")
        );
        assert_eq!(ev_slow.audio_slice_secs, 3.0);

        // Uncommitted slow pass (e.g. aborted pause-polish) is also captured; fast one is ignored.
        assert!(rec
            .record_uncommitted_slow_pass(
                64_000,
                0,
                "large-v3-turbo-q8_0",
                220.0,
                "",
                13,
                PassStageTimings {
                    kind: "polish_aborted".into(),
                    decode_ms: 210.0,
                    total_pass_ms: 230.0,
                    ..Default::default()
                },
                "aborted"
            )
            .is_none());
        let ev_uncommitted = rec
            .record_uncommitted_slow_pass(
                64_000,
                0,
                "large-v3-turbo-q8_0",
                1510.0,
                "",
                13,
                PassStageTimings {
                    kind: "polish_aborted".into(),
                    model_load_ms: 1200.0,
                    decode_ms: 310.0,
                    total_pass_ms: 1525.0,
                    ..Default::default()
                },
                "aborted"
            )
            .expect("uncommitted slow pass event");
        assert_eq!(ev_uncommitted.stages.bottleneck.as_deref(), Some("model_load"));

        let anomalies = rec.live_anomalies(&engine);
        assert_eq!(
            anomalies,
            vec!["slow_passes:2:max=1525ms:model_load".to_string()]
        );

        let record = rec.build_record("stop", &engine, None, None).expect("record");
        let summary = record.latency_summary.expect("latency summary");
        assert_eq!(summary.slow_pass_count, 2);
        assert_eq!(summary.max_pass_ms, 1525.0);
        assert_eq!(summary.slow_bottleneck.as_deref(), Some("model_load"));
        assert_eq!(summary.max_lock_wait_ms, 1120.0);
        assert_eq!(summary.max_model_load_ms, 1200.0);
        assert_eq!(summary.max_snapshot_dsp_ms, 18.0);
        assert_eq!(summary.max_slice_vad_ms, 45.0);
        assert_eq!(summary.max_vad_ms, 32.0);

        // Explicit trace_path_override flushes cleanly to an isolated temp path.
        let iso_path = std::env::temp_dir().join(format!(
            "hud-trace-iso-test-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&iso_path);
        let mut iso_rec =
            DictationTraceRecorder::new("iso-1", "Orca", true).with_trace_path(iso_path.clone());
        iso_rec.record_pass(16_000, 0, "small.en-q5_1", 110.0, "hello", &plan, true, 5);
        assert!(iso_rec.flush_to_disk("stop", &engine, None, None).is_some());
        assert!(iso_path.exists());
        let _ = std::fs::remove_file(&iso_path);

        // Slow pass JSONL helper writes valid JSON.
        let path = std::env::temp_dir().join(format!(
            "hud-slow-pass-test-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        append_slow_pass_event(&path, &ev_slow, 1024 * 1024).expect("append slow pass");
        let parsed: serde_json::Value =
            serde_json::from_str(std::fs::read_to_string(&path).unwrap().trim()).unwrap();
        assert_eq!(parsed["stages"]["bottleneck"], "whisper_lock_wait");
        assert_eq!(parsed["stages"]["lockWaitMs"], 1120.0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn repro_bundles_redact_secrets_and_pii_before_writing_json() {
        let dir = std::env::temp_dir().join(format!("hud-repro-redact-{}", uuid::Uuid::new_v4()));
        let secret_key = "sk-proj-1234567890abcdefghijklmnop";
        let secret_pw = "my multi word passphrase";
        let secret_jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";

        let card_text = format!("Use key {secret_key} and PASSWORD=\"{secret_pw}\"");
        let corrected = format!("Use token {secret_jwt} instead of {secret_key}");
        let diff = compute_transcript_edit_diff(&card_text, &corrected);

        let mut engine = LiveDictationEngine::new(false);
        engine.typed_text = card_text.clone();
        engine.last_transcript = corrected.clone();
        let mut rec = DictationTraceRecorder::new("sess-redact", "Cursor", false);
        let plan = LivePassPlan {
            merged_transcript: card_text.clone(),
            desired: Some(card_text.clone()),
            delta: Some((0, card_text.clone())),
            strategy: None,
        };
        rec.record_pass(16_000, 0, "small.en", 95.0, &card_text, &plan, true, 5);
        let trace = rec.snapshot_record("flag", &engine, Some(&corrected), Some(&card_text));

        let drop_summary = save_drop_repro_bundle(
            &dir,
            "card-sec-1",
            &card_text,
            Some(&corrected),
            diff.as_ref(),
            &["mishear".to_string()],
            Some(&format!("Header \"Authorization\": \"Bearer {secret_jwt}\"")),
            Some(&trace),
            None,
        )
        .expect("save drop repro bundle");

        let drop_json = std::fs::read_to_string(&drop_summary.json_path).expect("read drop json");
        assert!(!drop_json.contains(secret_key), "drop bundle leaked api key: {drop_json}");
        assert!(!drop_json.contains(secret_pw), "drop bundle leaked password: {drop_json}");
        assert!(!drop_json.contains(secret_jwt), "drop bundle leaked jwt: {drop_json}");
        assert!(drop_json.contains("[REDACTED_API_KEY]"));

        let lines = vec![RecordReproTranscriptLine {
            id: "seg-1".into(),
            timestamp: "2026-12-27T00:00:00Z".into(),
            speaker: "You".into(),
            text: format!("My api_key: \"{secret_key}\" and jwt {secret_jwt}"),
        }];
        let rec_summary = save_record_repro_bundle(
            &dir,
            RecordReproInput {
                trigger: "flag",
                app_name: "Zoom",
                model: "small.en",
                streaming_model: None,
                dual_model: false,
                mic_active: true,
                vad_threshold: 0.015,
                excerpt: Some(&format!("PASSWORD=\"{secret_pw}\"")),
                expected_note: Some(&format!("should not contain {secret_key}")),
                transcripts: &lines,
                system_pcm_16k: None,
                mic_pcm_16k: None,
            },
        )
        .expect("save record repro bundle");

        let rec_json = std::fs::read_to_string(&rec_summary.json_path).expect("read record json");
        assert!(!rec_json.contains(secret_key), "record bundle leaked api key: {rec_json}");
        assert!(!rec_json.contains(secret_pw), "record bundle leaked password: {rec_json}");
        assert!(!rec_json.contains(secret_jwt), "record bundle leaked jwt: {rec_json}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
