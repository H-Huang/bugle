//! Pure-Rust, zero-Tauri dictation pacing, speech-gating, Whisper pass policy, and preview
//! polling helpers shared by `computer-hud-desktop`.
//!
//! Living in `desktop-core` keeps these unit tests running in ~1 s inside `target-core`
//! without recompiling or linking the 30k-line `computer-hud-desktop` crate or Tauri/Whisper.

use dictation_core::LiveDictationEngine;
use shared_types::ActiveWindowInfo;

/// Maximum PCM tail retained in dictation repro / flight-recorder / voice-dataset captures (30 s @ 16 kHz).
pub const MAX_REPRO_PCM_SAMPLES: usize = 16_000 * 30;

/// Minimum new 16 kHz audio delta (120 ms = ~8.3 Hz cap) between consecutive mid-utterance
/// live streaming Whisper passes so fast ~65 ms passes don't saturate Metal GPU at 15 Hz or
/// starve WindowServer keystroke injection. Speech onset, rollovers, and slower (>= 120 ms)
/// passes always fire immediately with 0 ms added latency.
pub const MIN_LIVE_STREAMING_PASS_DELTA_SAMPLES: usize = 1_920;

/// Adaptive pacing delta for mid-utterance streaming passes:
/// - Keeps speech onset & rollovers at 0 ms extra delay.
/// - On active windows < 3 s with changing text: stays at 120 ms (`1_920` samples).
/// - On longer active windows (>= 3 s: 180 ms, >= 8 s: 240 ms) where autoregressive decoding
///   re-decodes 15–50+ tokens per pass, or immediately after consecutive zero-diff passes
///   (+80 ms, capped at 280 ms), waits slightly longer so the next GPU pass receives a fresh
///   syllable instead of burning a full Metal decode for zero new text.
pub fn adaptive_live_streaming_pass_delta_samples(
    window_samples: usize,
    consecutive_no_change_passes: u8,
) -> usize {
    let base = if window_samples >= 128_000 {
        3_840 // >= 8.0s active window -> 240ms
    } else if window_samples >= 48_000 {
        2_880 // >= 3.0s active window -> 180ms
    } else {
        MIN_LIVE_STREAMING_PASS_DELTA_SAMPLES // < 3.0s -> 120ms
    };
    let no_change_bonus = if consecutive_no_change_passes > 0 {
        1_280 // +80ms after a zero-diff pass
    } else {
        0
    };
    (base + no_change_bonus).min(4_480) // hard cap at 280ms
}

/// Default 40 ms (`640` samples @ 16 kHz) snapshot polling granularity used when idle, at speech
/// onset, after rollovers, or while time-sensitive auto-submit/keyword/turn-eval timers are active.
pub const BASE_LIVE_SNAPSHOT_POLL_DELTA_SAMPLES: usize = 640;

/// Chooses the `min_delta` passed to `snapshot_pcm_16khz_window_if_ready` on each live dictation
/// tick so mid-utterance pacing avoids 3–6× wasted full-window PCM clones, gate+AGC passes, and
/// Silero VAD scans while preserving 40 ms wake-up whenever idle, at onset/rollover, or whenever
/// any auto-submit / keyword / Smart Turn / HUD-focus timer is active.
#[allow(clippy::too_many_arguments)]
pub fn live_snapshot_poll_delta_samples(
    hud_was_focused: bool,
    actively_streaming: bool,
    has_pending_timers: bool,
    window_start_sample: usize,
    last_transcribed_samples: usize,
    last_sample_count: usize,
    consecutive_no_change_passes: u8,
) -> usize {
    if hud_was_focused
        || !actively_streaming
        || has_pending_timers
        || last_transcribed_samples <= window_start_sample
        || last_sample_count < last_transcribed_samples
    {
        return BASE_LIVE_SNAPSHOT_POLL_DELTA_SAMPLES;
    }
    let window_samples = last_sample_count.saturating_sub(window_start_sample);
    let required_delta = adaptive_live_streaming_pass_delta_samples(
        window_samples,
        consecutive_no_change_passes,
    );
    let target_sample = last_transcribed_samples.saturating_add(required_delta);
    let remaining = target_sample.saturating_sub(last_sample_count);
    remaining.max(BASE_LIVE_SNAPSHOT_POLL_DELTA_SAMPLES)
}

/// Trims an owned live-dictation PCM buffer in place to `[start..end]`, avoiding a 640 KB+
/// full-window clone before moving PCM into Whisper inference.
pub fn trim_pcm_vec_in_place(mut pcm: Vec<f32>, start: usize, end: usize) -> Vec<f32> {
    let clamped_end = end.min(pcm.len());
    let clamped_start = start.min(clamped_end);
    pcm.truncate(clamped_end);
    if clamped_start > 0 {
        pcm.drain(0..clamped_start);
    }
    pcm
}

pub fn should_pace_live_streaming_pass(
    window_rolled: bool,
    window_start_sample: usize,
    last_transcribed_samples: usize,
    sample_count: usize,
    consecutive_no_change_passes: u8,
) -> bool {
    if window_rolled || last_transcribed_samples <= window_start_sample {
        return false;
    }
    let window_samples = sample_count.saturating_sub(window_start_sample);
    let required_delta = adaptive_live_streaming_pass_delta_samples(
        window_samples,
        consecutive_no_change_passes,
    );
    sample_count.saturating_sub(last_transcribed_samples) < required_delta
}

/// Canonical local-Whisper pass kinds across every dictation surface (Live External/Ask,
/// Pause-Polish, Standalone Ask Listener, Anchor Pill, Prompt Bar, and Final Stop).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictationWhisperPassKind {
    /// Real-time streaming preview pass (uses `streaming_model` when dual-model is active,
    /// `streaming_mode = true`, and suppresses glossary `initial_prompt` for quantized streaming
    /// models where it doubles latency).
    StreamingPreview { speech_preverified: bool },
    /// Mid-utterance pause-polish pass on the primary model with greedy `beam = 1` so it stays
    /// fast and 30 ms-abortable if speech, focus, or manual input resumes.
    PausePolish,
    /// Final stop reconciliation pass on the primary model (`streaming_mode = false`, full beam
    /// search + full `initial_prompt`).
    FinalStop { speech_preverified: bool },
}

/// Pure-Rust Whisper pass policy specification independent of `perception::WhisperTranscribeOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DictationWhisperPassPolicySpec {
    pub use_streaming_model: bool,
    pub streaming_mode: bool,
    pub beam_size_override: Option<u8>,
    pub skip_eager_vad: bool,
    pub use_initial_prompt: bool,
    pub extend_priority_grace: bool,
}

pub fn dictation_whisper_pass_policy_spec(
    kind: DictationWhisperPassKind,
    dual_model_active: bool,
) -> DictationWhisperPassPolicySpec {
    match kind {
        DictationWhisperPassKind::StreamingPreview { speech_preverified } => {
            DictationWhisperPassPolicySpec {
                use_streaming_model: true,
                streaming_mode: true,
                beam_size_override: None,
                skip_eager_vad: speech_preverified,
                // Do NOT pass glossary `initial_prompt` ("Context terms: ...") to quantized
                // streaming models (`small.en-q5_1`, greedy beam=1): it doubles latency and
                // degrades common phrases. Reserve `initial_prompt` for primary-model
                // single-model streaming, pause-polish, and final stop passes.
                use_initial_prompt: !dual_model_active,
                extend_priority_grace: true,
            }
        }
        DictationWhisperPassKind::PausePolish => DictationWhisperPassPolicySpec {
            use_streaming_model: false,
            streaming_mode: false,
            beam_size_override: Some(1),
            skip_eager_vad: true,
            use_initial_prompt: true,
            extend_priority_grace: true,
        },
        DictationWhisperPassKind::FinalStop { speech_preverified } => {
            DictationWhisperPassPolicySpec {
                use_streaming_model: false,
                streaming_mode: false,
                beam_size_override: None,
                skip_eager_vad: speech_preverified,
                use_initial_prompt: true,
                extend_priority_grace: false,
            }
        }
    }
}

/// Shared raw-RMS speech gate derived from `settings.stt.vad_threshold` across Live Dictation
/// (External + Ask), Standalone Ask Listener, Anchor Pill, and Prompt Bar speech detectors.
pub fn dictation_speech_gate(vad_threshold: f32) -> f32 {
    let safe_vad = if vad_threshold.is_finite() {
        vad_threshold
    } else {
        0.025
    };
    (safe_vad * 0.6).clamp(0.008, 0.04)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecentSpeechFastPath {
    Speech,
    Silence,
    NeedsSilero {
        scan_len: usize,
        target_offset: usize,
    },
}

pub fn classify_recent_speech_fast_path(
    engine: &LiveDictationEngine,
    pcm_slice: &[f32],
    recent_len: usize,
    vad_threshold: f32,
) -> RecentSpeechFastPath {
    let clamped_recent = recent_len.min(pcm_slice.len());
    let recent_chunk = &pcm_slice[pcm_slice.len().saturating_sub(clamped_recent)..];
    if recent_chunk.is_empty() {
        return RecentSpeechFastPath::Silence;
    }
    if engine.uses_silero_vad() {
        // When Silero VAD is active, never short-circuit to `Speech` on raw RMS alone — loud
        // exhales, sighs, desk taps, and mouse clicks cross `speech_gate` but are rejected by
        // Silero. Scan at least 96 ms (3 x 512-sample Silero frames) at the tail so `min_frames=2`
        // can fire on 40 ms poll ticks, plus up to 256 ms of leading context strictly for LSTM
        // warmup so earlier speech never leaks into a quiet recent tick.
        if !engine.meets_silero_prefloor(recent_chunk) {
            return RecentSpeechFastPath::Silence;
        }
        const SILERO_MIN_RECENT_TAIL_SAMPLES: usize = 1_536;
        let target_len = clamped_recent
            .max(SILERO_MIN_RECENT_TAIL_SAMPLES)
            .min(pcm_slice.len());
        let scan_len = target_len.saturating_add(4_096).min(pcm_slice.len());
        let target_offset = scan_len.saturating_sub(target_len);
        return RecentSpeechFastPath::NeedsSilero {
            scan_len,
            target_offset,
        };
    }
    let speech_gate = dictation_speech_gate(vad_threshold);
    if dictation_core::compute_rms(recent_chunk) >= speech_gate {
        return RecentSpeechFastPath::Speech;
    }
    RecentSpeechFastPath::Silence
}

/// Returns `true` when `latest` still matches the target dictation context (key and PID),
/// treating missing (`None`) keys or PIDs as wildcards so incomplete OS metadata never causes
/// false mismatches.
pub fn window_matches_live_context(
    latest: Option<&ActiveWindowInfo>,
    target_context_key: Option<&str>,
    target_pid: Option<u32>,
) -> bool {
    latest.is_none_or(|w| {
        let key_ok = w.context_key.is_none()
            || target_context_key.is_none()
            || w.context_key.as_deref() == target_context_key;
        let pid_ok = w.pid.is_none() || target_pid.is_none() || w.pid == target_pid;
        key_ok && pid_ok
    })
}

/// Shared streaming-preview polling constants used by Standalone Ask Listener, Anchor Pill,
/// and Prompt Bar live dictation loops.
pub const PREVIEW_WINDOW_SAMPLES: usize = 16_000 * 30;
pub const PREVIEW_MIN_NEW_SAMPLES: usize = 4_800; // 0.3s
pub const PREVIEW_MIN_POLL_DELTA_SAMPLES: usize = 2_400; // 150ms

pub struct StreamingPreviewPoll {
    pub saw_speech: bool,
    pub whisper_pcm: Option<Vec<f32>>,
}

/// Snapshot parameters computed by [`StreamingPreviewPoller::snapshot_request`] for the audio ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingPreviewSnapshotRequest {
    pub req_start: usize,
    pub min_total: usize,
    pub req_last: usize,
    pub min_poll_delta: usize,
    pub max_snap_samples: usize,
}

/// Shared audio-window polling and speech-gating state machine for Anchor Pill and Prompt Bar
/// live streaming previews.
pub struct StreamingPreviewPoller {
    start_sample_offset: usize,
    last_seen_samples: usize,
    last_speech_samples: usize,
    last_whisper_speech_samples: usize,
}

impl StreamingPreviewPoller {
    pub fn new(start_sample_offset: usize) -> Self {
        Self {
            start_sample_offset,
            last_seen_samples: start_sample_offset,
            last_speech_samples: start_sample_offset,
            last_whisper_speech_samples: start_sample_offset,
        }
    }

    pub fn snapshot_request(&self) -> StreamingPreviewSnapshotRequest {
        StreamingPreviewSnapshotRequest {
            req_start: self
                .last_seen_samples
                .saturating_sub(PREVIEW_WINDOW_SAMPLES)
                .max(self.start_sample_offset),
            min_total: self
                .start_sample_offset
                .saturating_add(PREVIEW_MIN_NEW_SAMPLES),
            req_last: self.last_seen_samples,
            min_poll_delta: PREVIEW_MIN_POLL_DELTA_SAMPLES,
            max_snap_samples: PREVIEW_WINDOW_SAMPLES + 16_000 * 4,
        }
    }

    /// Pure state transition for a newly snapped PCM window (unit-testable without OS audio).
    pub fn process_snapshot_with<F>(
        &mut self,
        sample_count: usize,
        pcm_slice: &[f32],
        force_pass: bool,
        detect_speech: F,
    ) -> StreamingPreviewPoll
    where
        F: FnOnce(&[f32], usize) -> bool,
    {
        let delta_samples = sample_count.saturating_sub(self.last_seen_samples);
        self.last_seen_samples = sample_count;

        let recent_len = delta_samples.clamp(1_600, pcm_slice.len().max(1));
        let saw_speech = detect_speech(pcm_slice, recent_len);
        if saw_speech {
            self.last_speech_samples = sample_count;
        }
        if force_pass && sample_count > self.start_sample_offset {
            self.last_speech_samples = self.last_speech_samples.max(sample_count);
        }

        let whisper_pcm = if self.last_speech_samples > self.last_whisper_speech_samples {
            let whisper_start = pcm_slice.len().saturating_sub(PREVIEW_WINDOW_SAMPLES);
            self.last_whisper_speech_samples = self.last_speech_samples;
            Some(pcm_slice[whisper_start..].to_vec())
        } else {
            None
        };

        StreamingPreviewPoll {
            saw_speech,
            whisper_pcm,
        }
    }
}

/// Returns `true` when real human keyboard/mouse input occurred after our own synthetic
/// `CGEventPost(kCGHIDEventTap, ...)` injection settled.
///
/// WindowServer updates `HIDSystemState` asynchronously 80–220 ms after `replace_tail_in_focused_app`
/// returns under GPU/UI load, so we require `elapsed > 0.30s` and `idle + 0.25s < elapsed`.
pub fn user_interacted_after_injection(
    elapsed_since_inject_secs: f64,
    idle_secs: Option<f64>,
) -> bool {
    if elapsed_since_inject_secs <= 0.30 {
        return false;
    }
    idle_secs.is_some_and(|idle| idle + 0.25 < elapsed_since_inject_secs)
}

/// Computes effective human keyboard/mouse idle seconds for Smart Turn context scoring,
/// discounting OS HID idle-clock resets caused by Bugle's own synthetic `CGEventPost`
/// keystroke injection.
///
/// When Bugle recently injected dictation text and no real human input occurred after that
/// injection settled (`!user_interacted_after_injection`), macOS's `kCGEventKeyDown` idle timer
/// only reflects Bugle's own typing — so we floor the idle signal at `2.0s` (hands-free). If
/// real human typing/clicking occurred after injection (or no injection occurred), returns raw
/// `os_idle_secs`.
pub fn effective_human_idle_secs(
    elapsed_since_inject_secs: Option<f64>,
    os_idle_secs: Option<f64>,
) -> f32 {
    let raw = os_idle_secs.unwrap_or(2.0) as f32;
    match elapsed_since_inject_secs {
        Some(elapsed) if !user_interacted_after_injection(elapsed, os_idle_secs) => raw.max(2.0),
        _ => raw,
    }
}

/// Returns `true` only while the user is *actively* typing/clicking during or right around the
/// just-completed Whisper pass. Once the user pauses (>= 400 ms idle and before this pass started),
/// live streaming locks the pre-edit prefix and resumes 0-backspace appending instead of freezing.
pub fn is_active_user_input_during_pass(
    user_interacted: bool,
    idle_secs: Option<f64>,
    pass_elapsed_secs: f64,
) -> bool {
    user_interacted
        && idle_secs.is_some_and(|idle| idle < 0.40 || idle < pass_elapsed_secs + 0.05)
}

/// Maximum 16 kHz buffered audio (1.5 s, including pre-roll) to wait when Owner Voice Lock
/// returns `None` (typically because Silero VAD stripped leading pre-roll silence and fewer than
/// `OWNER_VERIFY_MIN_SAMPLES` (0.5 s) of voiced speech have accumulated so far).
pub const OWNER_VERIFY_UNVERIFIED_WAIT_MAX_SAMPLES: usize = 24_000;

/// Action to take when Owner Voice Lock is active (`check_owner_vp == true`) but
/// `verify_owner_pcm` returned `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnverifiedVoiceLockAction {
    /// Wait for more voiced speech to accumulate in the ring so CAM++ can score before waking
    /// or running Whisper (pre-roll is preserved, so zero opening syllables are lost).
    WaitForMoreSpeech,
    /// Reject unverifiable mic audio while system audio is actively speaking (prevents faint
    /// remote-speaker or YouTube acoustic bleed from bypassing Voice Lock).
    RejectSystemAudioBleed,
    /// Allow fallback after waiting >= 1.5 s in a quiet room so an unexpected embedder error
    /// never blocks the user from dictating.
    AllowFallback,
}

/// Decides how standby wake and pre-Whisper live Voice Lock should handle `verify_owner_pcm`
/// returning `None` when an enrolled owner voiceprint is active.
pub fn evaluate_unverified_voice_lock_action(
    buffered_samples: usize,
    system_audio_speaking: bool,
) -> UnverifiedVoiceLockAction {
    if buffered_samples < OWNER_VERIFY_UNVERIFIED_WAIT_MAX_SAMPLES {
        UnverifiedVoiceLockAction::WaitForMoreSpeech
    } else if system_audio_speaking {
        UnverifiedVoiceLockAction::RejectSystemAudioBleed
    } else {
        UnverifiedVoiceLockAction::AllowFallback
    }
}

/// Returns `true` when a live Voice Lock rejection on a short (`< 2.0s`) still-speaking window
/// should be deferred without touching Whisper or resetting `window_start_sample`.
///
/// Hard-rejects immediately once `>= 2.0s` of audio has accumulated, `>= 300ms` of post-speech
/// silence has elapsed, or an active YouTube/call rival matches (`>= 0.42`).
pub fn should_defer_live_voice_lock_reject(
    pcm_window_len: usize,
    sample_count: usize,
    last_speech_sample: usize,
    rival_similarity: Option<f32>,
) -> bool {
    let strong_rival = rival_similarity.is_some_and(|r| r >= 0.42);
    let speech_ended = sample_count >= last_speech_sample.saturating_add(4_800);
    !strong_rival && !speech_ended && pcm_window_len < 16_000 * 2
}

/// Minimum new 16 kHz audio samples between periodic mid-session Owner Voice Lock checks (~2.0 s).
pub const MID_SESSION_VOICE_LOCK_INTERVAL_SAMPLES: usize = 32_000;

/// Minimum trailing window length (1.5 s at 16 kHz) required before running a mid-session
/// Owner Voice Lock probe so CAM++ always has clean multi-syllable speech context.
pub const MID_SESSION_VOICE_LOCK_MIN_WINDOW_SAMPLES: usize = 24_000;

/// Minimum Silero-confirmed voiced samples (1.0 s at 16 kHz) required inside a mid-session
/// Voice Lock probe before CAM++ scores it. Prevents mid-sentence thinking pauses (where a 3 s
/// tail holds 1.7 s of silence + a brief soft resume onset) from producing noisy low-similarity
/// embeddings that falsely abort an active owner session.
pub const MID_SESSION_VOICE_LOCK_MIN_VOICED_SAMPLES: usize = 16_000;

/// Margin below the owner threshold that triggers an immediate mid-session Voice Lock reject
/// on tiny unestablished openers (`<= 2` typed words, e.g. `"Huh?"`).
pub const MID_SESSION_VOICE_LOCK_HARD_REJECT_MARGIN: f32 = 0.10;

/// Hysteresis margin applied to mid-session Owner Voice Lock once the owner has already
/// authenticated and dictated an established multi-word utterance (`typed_words > 2`).
/// Keeps entry gating strict (`threshold`, default 0.38) while preventing normal mid-sentence
/// prosody/distance drift (`0.26–0.37` with no active media rival) from freezing Whisper or
/// aborting an active owner prompt mid-sentence.
pub const MID_SESSION_ESTABLISHED_HYSTERESIS_MARGIN: f32 = 0.12;

/// Modest entry-threshold hysteresis margin applied to short follow-up utterances spoken within
/// [`RECENT_OWNER_CONTINUITY_WINDOW_SECS`] of a full-threshold owner verification when no system
/// audio playback is active (e.g. a quiet 2–3 word continuation immediately after an utterance).
/// Because only full-threshold (`>= threshold`) verifications refresh the continuity timestamp,
/// this window cannot be bootstrapped or drifted by a non-owner voice.
pub const RECENT_OWNER_HYSTERESIS_MARGIN: f32 = 0.08;

/// Duration (seconds) after a full-threshold owner verification during which short quiet
/// follow-ups in a quiet room receive [`RECENT_OWNER_HYSTERESIS_MARGIN`] entry hysteresis.
pub const RECENT_OWNER_CONTINUITY_WINDOW_SECS: f64 = 20.0;

/// Computes the effective mid-session Owner Voice Lock threshold with state-machine hysteresis.
///
/// - Tiny unestablished openers (`typed_words <= 2`, e.g. `"Huh?"`) keep the full strict
///   `threshold` so accidental room-chatter wakes are rejected and auto-cleared immediately.
/// - Established multi-word owner utterances (`typed_words > 2`) apply
///   [`MID_SESSION_ESTABLISHED_HYSTERESIS_MARGIN`] (clamped `>= 0.20`) so soft trailing words
///   never freeze transcription or kill an active prompt, while strong media rivals (`>= 0.42`)
///   and genuine non-owner voices (`< threshold - 0.12`) are still rejected cleanly.
pub fn mid_session_voice_lock_threshold(threshold: f32, typed_words: usize) -> f32 {
    let clamped = if threshold.is_finite() {
        threshold.clamp(0.20, 0.85)
    } else {
        0.38
    };
    if typed_words > 2 {
        (clamped - MID_SESSION_ESTABLISHED_HYSTERESIS_MARGIN).max(0.20)
    } else {
        clamped
    }
}

/// Computes the effective entry Owner Voice Lock threshold (standby wake and pre-Whisper live
/// check), applying bounded continuity hysteresis for short quiet follow-ups spoken within
/// [`RECENT_OWNER_CONTINUITY_WINDOW_SECS`] of a full-threshold owner verification in a quiet room.
pub fn effective_entry_voice_lock_threshold(
    threshold: f32,
    secs_since_owner_verified: Option<f64>,
    system_audio_active: bool,
) -> f32 {
    let clamped = if threshold.is_finite() {
        threshold.clamp(0.20, 0.85)
    } else {
        0.38
    };
    if !system_audio_active
        && secs_since_owner_verified
            .is_some_and(|s| s.is_finite() && (0.0..=RECENT_OWNER_CONTINUITY_WINDOW_SECS).contains(&s))
    {
        (clamped - RECENT_OWNER_HYSTERESIS_MARGIN).max(0.24)
    } else {
        clamped
    }
}

/// Computes the trailing sample window length for a mid-session Owner Voice Lock probe.
///
/// - On the initial probe (`consecutive_rejects == 0`), uses up to `max_probe_samples` (3.0 s)
///   for clean CAM++ speaker statistics.
/// - On a confirmation probe (`consecutive_rejects >= 1`), caps the probe to the newly elapsed
///   samples since `last_checked_sample` (floored at `MID_SESSION_VOICE_LOCK_MIN_WINDOW_SAMPLES`),
///   preventing a 3.0 s probe from overlapping 1.0 s of the same soft audio that failed probe 1.
pub fn mid_session_voice_lock_probe_len(
    pcm_window_len: usize,
    sample_count: usize,
    last_checked_sample: usize,
    consecutive_rejects: u8,
    max_probe_samples: usize,
) -> usize {
    if consecutive_rejects == 0 {
        pcm_window_len.min(max_probe_samples)
    } else {
        let fresh = sample_count
            .saturating_sub(last_checked_sample)
            .max(MID_SESSION_VOICE_LOCK_MIN_WINDOW_SAMPLES)
            .min(max_probe_samples);
        pcm_window_len.min(fresh)
    }
}

/// Margin below the owner threshold required for a *single* Owner Voice Lock rejection (with no
/// active media rival) to arm the 18 s `room_conversation_cooldown` blackout. Borderline single
/// misses (e.g. `0.27–0.37` at `threshold = 0.38` from soft/off-axis owner speech) still drop or
/// skip the rejected probe, but only a decisive non-owner voice (`< threshold - 0.14`) or two
/// consecutive rejected probes pause Always-On for a room conversation.
pub const ROOM_COOLDOWN_DECISIVE_MARGIN: f32 = 0.14;

/// Decides whether an Owner Voice Lock rejection should arm the 18-second
/// `room_conversation_cooldown` Always-On pause.
///
/// - Never triggers during system-audio playback or when a strong remote/media rival (`>= 0.42`)
///   matched (speaker bleed, not a live room conversation).
/// - Requires decisive non-owner evidence: either `consecutive_rejects >= 2` or
///   `similarity < (threshold - ROOM_COOLDOWN_DECISIVE_MARGIN).max(0.0)`, preventing a single
///   borderline owner miss (`0.26–0.37`, `rival=None`) from deafening Always-On for 18 seconds.
pub fn should_trigger_room_conversation_cooldown(
    similarity: f32,
    threshold: f32,
    rival_similarity: Option<f32>,
    system_audio_speaking: bool,
    consecutive_rejects: u8,
) -> bool {
    let strong_media_rival = rival_similarity.is_some_and(|r| r >= 0.42);
    if system_audio_speaking || strong_media_rival {
        return false;
    }
    let decisive_non_owner =
        similarity < (threshold - ROOM_COOLDOWN_DECISIVE_MARGIN).max(0.0);
    decisive_non_owner || consecutive_rejects >= 2
}

/// Decides whether an active Always-On (`auto_armed`) dictation session that has already typed
/// text should run a lightweight (~1.7 ms ANE) mid-session Owner Voice Lock check on the trailing
/// audio window. Prevents a 1-word accidental opener ("Huh?") from leaving the mic open for 30 s
/// of non-owner side conversation.
pub fn should_run_mid_session_voice_lock(
    enforce_owner_lock: bool,
    auto_armed: bool,
    has_typed_text: bool,
    sample_count: usize,
    last_checked_sample: usize,
    pcm_window_len: usize,
) -> bool {
    enforce_owner_lock
        && auto_armed
        && has_typed_text
        && pcm_window_len >= MID_SESSION_VOICE_LOCK_MIN_WINDOW_SAMPLES
        && sample_count.saturating_sub(last_checked_sample)
            >= MID_SESSION_VOICE_LOCK_INTERVAL_SAMPLES
}

/// Decides whether a failed mid-session Owner Voice Lock probe should immediately end the
/// auto-armed session (vs. waiting for a second consecutive confirmation so a single cough,
/// whisper, or post-pause soft resume by the real owner never cuts off their prompt).
///
/// - A strong remote/media rival (`>= 0.42`) or two consecutive rejected probes always
///   hard-reject immediately.
/// - Once the owner has an established multi-word utterance (`typed_words > 2`), a single
///   low-similarity probe without a rival never aborts the session on its own; it waits for a
///   second confirmation probe (~2 s later).
/// - Tiny 1–2 word accidental openers (`typed_words <= 2`, e.g. `"Huh?"`) still allow
///   single-probe `clearly_non_owner` rejection so room chatter is cleared immediately.
pub fn should_hard_reject_mid_session_voice_lock(
    similarity: f32,
    threshold: f32,
    rival_similarity: Option<f32>,
    consecutive_rejects: u8,
    typed_words: usize,
) -> bool {
    let strong_rival = rival_similarity.is_some_and(|r| r >= 0.42);
    let clearly_non_owner = typed_words <= 2
        && similarity < (threshold - MID_SESSION_VOICE_LOCK_HARD_REJECT_MARGIN).max(0.0);
    strong_rival || clearly_non_owner || consecutive_rejects >= 2
}

/// Returns `true` when already-injected text is only a tiny 1–2 word accidental opener (e.g.
/// "Huh?", "Oh yeah") that is safe to auto-backspace when mid-session Voice Lock rejects
/// subsequent non-owner room speech. Longer owner-dictated text is preserved untouched.
pub fn should_auto_clear_short_accidental_prefix_on_voice_lock(typed_text: &str) -> bool {
    let words = typed_text.split_whitespace().count();
    words > 0 && words <= 2
}

/// Returns whether a post-pass trailing spoken submit keyword may fire immediately without
/// waiting for the pending quiet-tail confirmation (`arm_pending_*_keyword`).
///
/// Immediate firing is only safe when EITHER:
/// - `was_pause_polish` is `true` (streaming already parked after >= 800 ms of verified silence), OR
/// - BOTH the trailing 250 ms RMS is below `speech_gate` AND incremental Silero VAD confirms at
///   least `quiet_tail_samples` of silence have elapsed since `last_speech_sample`.
///
/// Requiring Silero VAD silence prevents soft-spoken / far-field continuous speech (where 250 ms
/// RMS briefly dips below `0.015` while Silero VAD is still active) from bypassing the pending
/// keyword confirmation gate and firing Enter mid-sentence.
pub fn is_post_pass_keyword_tail_quiet(
    was_pause_polish: bool,
    tail_rms: Option<f32>,
    speech_gate: f32,
    sample_count: usize,
    last_speech_sample: usize,
    quiet_tail_samples: usize,
) -> bool {
    if was_pause_polish {
        return true;
    }
    let rms_quiet = tail_rms.is_some_and(|rms| rms.is_finite() && rms < speech_gate);
    let vad_quiet = sample_count.saturating_sub(last_speech_sample) >= quiet_tail_samples;
    rms_quiet && vad_quiet
}

/// Chooses the sample start for capturing an utterance's repro / flight-recorder / voice-dataset
/// WAV. Uses `episode_start_sample` (clamped to the last `max_samples`) rather than the rolling
/// `engine_window_start_sample`, so a mid-utterance rollover right before auto-submit never
/// truncates the saved WAV down to 1–2 s of trailing post-rollover silence.
pub fn repro_window_start_sample(
    episode_start_sample: usize,
    engine_window_start_sample: usize,
    sample_count: usize,
    max_samples: usize,
) -> usize {
    let start = episode_start_sample.min(engine_window_start_sample);
    start.max(sample_count.saturating_sub(max_samples))
}

pub fn slice_live_utterance_pcm(
    base_sample: usize,
    pcm_slice: &[f32],
    window_start_sample: usize,
) -> Vec<f32> {
    let rel_start = window_start_sample
        .saturating_sub(base_sample)
        .min(pcm_slice.len());
    let mut slice = &pcm_slice[rel_start..];
    if slice.len() > MAX_REPRO_PCM_SAMPLES {
        slice = &slice[slice.len() - MAX_REPRO_PCM_SAMPLES..];
    }
    slice.to_vec()
}

/// Computes the peak RMS across fixed-length frames (e.g. 100 ms = 1,600 samples at 16 kHz)
/// so leading VAD pre-roll silence or inter-word pauses never dilute real speech energy below
/// the transcription gate.
pub fn peak_frame_rms(pcm: &[f32], frame_len: usize) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let chunk_size = frame_len.max(1);
    if pcm.len() <= chunk_size {
        return dictation_core::compute_rms(pcm);
    }
    pcm.chunks(chunk_size)
        .map(dictation_core::compute_rms)
        .fold(0.0f32, f32::max)
}

pub fn detect_recent_dictation_speech_with_vad<F>(
    pcm_slice: &[f32],
    recent_len: usize,
    vad_threshold: f32,
    mut silero_check: Option<F>,
) -> bool
where
    F: FnMut(&[f32]) -> bool,
{
    if pcm_slice.is_empty() || recent_len == 0 {
        return false;
    }
    let speech_gate = dictation_speech_gate(vad_threshold);
    let tail_len = recent_len.min(pcm_slice.len());
    let tail = &pcm_slice[pcm_slice.len() - tail_len..];
    let raw_peak = peak_frame_rms(tail, 1_600);

    // 1. Standard / hot mic path: raw audio already exceeds `speech_gate`.
    if raw_peak >= speech_gate {
        if let Some(ref mut check) = silero_check {
            let scan_len = tail_len.max(5_120).min(pcm_slice.len());
            let scan = &pcm_slice[pcm_slice.len() - scan_len..];
            return check(scan);
        }
        return true;
    }

    // 2. Low-gain USB/XLR mic or soft post-DSP speech path (~0.0025–0.015 RMS):
    //    Check SNR relative to the trailing 1 s ambient floor WITHOUT re-running
    //    `process_mic_pcm` (live `pcm_slice` is already post-DSP, so re-running DSP would
    //    double-gate and amplify quiet background noise by up to another +20 dB).
    if pcm_slice.len() < 3_200 || raw_peak < 0.0025 {
        return false;
    }
    let ctx_start = pcm_slice.len().saturating_sub(16_000);
    let ctx = &pcm_slice[ctx_start..];
    let mut frame_rms: [f32; 50] = [0.0; 50];
    let mut n_frames = 0usize;
    for chunk in ctx.chunks(320) {
        if n_frames < frame_rms.len() {
            frame_rms[n_frames] = dictation_core::compute_rms(chunk);
            n_frames += 1;
        }
    }
    if n_frames < 5 {
        return false;
    }
    let frames = &mut frame_rms[..n_frames];
    let p20_idx = n_frames / 5;
    let (_, floor, _) = frames.select_nth_unstable_by(p20_idx, |a, b| a.total_cmp(b));
    let snr_gate = (*floor * 3.5).max(0.0025);
    if raw_peak < snr_gate {
        return false;
    }
    if let Some(ref mut check) = silero_check {
        let scan_len = tail_len.max(5_120).min(pcm_slice.len());
        let scan = &pcm_slice[pcm_slice.len() - scan_len..];
        return check(scan);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(len: usize, freq_hz: f32, amp: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (2.0 * std::f32::consts::PI * freq_hz * i as f32 / 16_000.0).sin() * amp)
            .collect()
    }

    #[test]
    fn unified_recent_speech_detector_supports_quiet_usb_mics_and_rejects_steady_room_hum() {
        // 1. Quiet USB/XLR mic: 0.75s ambient floor (~0.0004 RMS) + 0.25s close speech (~0.005 RMS,
        //    which sits well below the raw 0.015 `speech_gate` at default 0.025 VAD).
        let mut quiet_mic = sine_wave(12_000, 300.0, 0.0005);
        quiet_mic.extend(sine_wave(4_000, 420.0, 0.007));
        assert!(detect_recent_dictation_speech_with_vad(
            &quiet_mic,
            4_000,
            0.025,
            Some(|_: &[f32]| true)
        ));

        // 2. Pure quiet room floor (~0.0004 RMS) never wakes or invokes Silero.
        let pure_floor = sine_wave(16_000, 300.0, 0.0005);
        let mut vad_called = false;
        assert!(!detect_recent_dictation_speech_with_vad(
            &pure_floor,
            4_000,
            0.025,
            Some(|_: &[f32]| {
                vad_called = true;
                true
            })
        ));
        assert!(!vad_called, "pure room floor should fail DSP gate before Silero");

        // 3. Noisy-room steady hum (0.022 RMS > 0.015 raw gate) rejected when Silero sees non-speech.
        let room_hum = sine_wave(16_000, 180.0, 0.032);
        assert!(!detect_recent_dictation_speech_with_vad(
            &room_hum,
            4_000,
            0.025,
            Some(|_: &[f32]| false)
        ));

        // 4. Fallback without Silero model still detects standard close-mic speech cleanly.
        assert!(detect_recent_dictation_speech_with_vad::<fn(&[f32]) -> bool>(
            &room_hum, 4_000, 0.025, None
        ));
    }

    #[test]
    fn live_streaming_pass_pacing_caps_fast_mid_utterance_bursts_without_delaying_onset_or_rollover()
    {
        // Speech onset (never transcribed yet): fire immediately with 0ms pacing delay,
        // even if a previous window had zero-diff passes.
        assert!(!should_pace_live_streaming_pass(false, 0, 0, 8_000, 3));
        // Fresh pause-boundary rollover (last_transcribed <= new window_start): fire immediately.
        assert!(!should_pace_live_streaming_pass(false, 24_000, 20_000, 28_000, 2));
        // Continuous rollover on this tick: fire immediately.
        assert!(!should_pace_live_streaming_pass(true, 160_000, 256_000, 256_640, 4));
        // Short window (< 3s) with active changes: 120ms base delta.
        assert_eq!(
            adaptive_live_streaming_pass_delta_samples(32_000, 0),
            MIN_LIVE_STREAMING_PASS_DELTA_SAMPLES
        );
        assert!(should_pace_live_streaming_pass(
            false,
            0,
            32_000,
            32_000 + MIN_LIVE_STREAMING_PASS_DELTA_SAMPLES - 1,
            0,
        ));
        assert!(!should_pace_live_streaming_pass(
            false,
            0,
            32_000,
            32_000 + MIN_LIVE_STREAMING_PASS_DELTA_SAMPLES,
            0,
        ));
        // After a zero-diff pass on a short window: +80ms (200ms total = 3_200 samples).
        assert_eq!(adaptive_live_streaming_pass_delta_samples(32_000, 1), 3_200);
        assert!(should_pace_live_streaming_pass(false, 0, 32_000, 32_000 + 3_199, 1));
        assert!(!should_pace_live_streaming_pass(false, 0, 32_000, 32_000 + 3_200, 1));
        // Long window (>= 3s -> 180ms = 2_880; >= 8s -> 240ms = 3_840; zero-diff capped at 280ms = 4_480).
        assert_eq!(adaptive_live_streaming_pass_delta_samples(64_000, 0), 2_880);
        assert_eq!(adaptive_live_streaming_pass_delta_samples(64_000, 1), 4_160);
        assert_eq!(adaptive_live_streaming_pass_delta_samples(144_000, 0), 3_840);
        assert_eq!(adaptive_live_streaming_pass_delta_samples(144_000, 2), 4_480);
    }

    #[test]
    fn live_snapshot_poll_delta_skips_wasted_paced_ticks_while_keeping_40ms_wakeup_for_idle_and_timers()
    {
        // Idle, HUD-focused, fresh window, or active countdown/keyword/turn-eval timers:
        // always keep fast 40ms (`640`-sample) polling.
        assert_eq!(
            live_snapshot_poll_delta_samples(false, false, false, 0, 64_000, 64_000, 0),
            BASE_LIVE_SNAPSHOT_POLL_DELTA_SAMPLES
        );
        assert_eq!(
            live_snapshot_poll_delta_samples(true, true, false, 0, 64_000, 64_000, 0),
            BASE_LIVE_SNAPSHOT_POLL_DELTA_SAMPLES
        );
        assert_eq!(
            live_snapshot_poll_delta_samples(false, true, true, 0, 64_000, 64_000, 0),
            BASE_LIVE_SNAPSHOT_POLL_DELTA_SAMPLES
        );
        assert_eq!(
            live_snapshot_poll_delta_samples(false, true, false, 64_000, 64_000, 64_000, 0),
            BASE_LIVE_SNAPSHOT_POLL_DELTA_SAMPLES
        );

        // Actively mid-utterance on a 4s window right after a pass (`last_sample_count == last_transcribed`):
        // skip intermediate 40ms snapshots until the full 180ms (`2_880`) pacing delta arrives.
        assert_eq!(
            live_snapshot_poll_delta_samples(false, true, false, 0, 64_000, 64_000, 0),
            2_880
        );
        // After a zero-diff pass on a 4s window: wait full 260ms (`4_160`) before snapshotting.
        assert_eq!(
            live_snapshot_poll_delta_samples(false, true, false, 0, 64_000, 64_000, 1),
            4_160
        );
        // If `last_sample_count` already advanced past the pacing target, floor back to 40ms (`640`).
        assert_eq!(
            live_snapshot_poll_delta_samples(false, true, false, 0, 64_000, 67_000, 0),
            BASE_LIVE_SNAPSHOT_POLL_DELTA_SAMPLES
        );

        // In-place PCM trimming matches exact subslice without reallocating.
        let src: Vec<f32> = (0..10).map(|i| i as f32).collect();
        let ptr_before = src.as_ptr();
        let full = trim_pcm_vec_in_place(src, 0, 10);
        assert_eq!(full.as_ptr(), ptr_before);
        assert_eq!(full, (0..10).map(|i| i as f32).collect::<Vec<_>>());

        let trimmed = trim_pcm_vec_in_place((0..10).map(|i| i as f32).collect(), 3, 7);
        assert_eq!(trimmed, vec![3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn user_input_guard_absorbs_hid_settle_lag_and_never_deadlocks_streaming() {
        // Repro #2 (mid-sentence freeze): WindowServer HID updates for our own synthetic
        // CGEventPost keystrokes can lag 80–220ms under GPU/UI load -> must NOT look like
        // human input inside the 0.30s settle window or within the 0.25s settle margin.
        assert!(!user_interacted_after_injection(0.18, Some(0.05)));
        assert!(!user_interacted_after_injection(0.30, Some(0.02)));
        assert!(!user_interacted_after_injection(0.50, Some(0.30)));

        // Real user keypress/click after injection settled -> detected as user interaction AND
        // active input while the user is still typing/clicking.
        assert!(user_interacted_after_injection(1.20, Some(0.10)));
        assert!(is_active_user_input_during_pass(true, Some(0.10), 0.15));
        // Input that arrived *during* a 0.60s Whisper pass (idle=0.50s < 0.65s) also defers that pass.
        assert!(is_active_user_input_during_pass(true, Some(0.50), 0.60));

        // Once the user pauses (>= 0.40s idle AND before the current pass started), `user_interacted`
        // remains true (locking the pre-edit prefix against backspaces) while `active_user_input`
        // clears so live streaming resumes instead of permanently deadlocking!
        assert!(user_interacted_after_injection(2.00, Some(0.90)));
        assert!(!is_active_user_input_during_pass(true, Some(0.90), 0.15));

        // Synthetic keystroke injection resets macOS `HIDSystemState`, so without real human
        // input after injection, `effective_human_idle_secs` floors at 2.0s instead of poisoning
        // Smart Turn's `context_score` (flag-20261229-163429).
        assert_eq!(effective_human_idle_secs(Some(0.45), Some(0.45)), 2.0);
        assert_eq!(effective_human_idle_secs(Some(0.70), Some(0.68)), 2.0);
        assert_eq!(effective_human_idle_secs(Some(5.00), Some(5.00)), 5.0);
        // Real human typing/clicking after injection still surfaces raw low idle time.
        assert!((effective_human_idle_secs(Some(0.80), Some(0.05)) - 0.05).abs() < 1e-5);
        // Without synthetic injection (e.g. Ask HUD), raw OS idle time is preserved verbatim.
        assert!((effective_human_idle_secs(None, Some(0.30)) - 0.30).abs() < 1e-5);
    }

    #[test]
    fn live_voice_lock_defers_short_opening_window_without_chopping_sentence_and_rejects_rivals() {
        // Repro #3 ("So, they need to have each"): short (< 2.0s) still-speaking opening window
        // contaminated by a soft start or inhale/breath, with no strong YouTube/call rival ->
        // must defer WITHOUT calling `reset_for_context_switch` and slicing off the opening words.
        assert!(should_defer_live_voice_lock_reject(17_728, 27_114, 26_000, None));
        assert!(should_defer_live_voice_lock_reject(
            24_000,
            40_000,
            36_000,
            Some(0.28)
        ));

        // Once >= 2.0s (32,000 samples) of audio has accumulated -> hard-reject non-owner.
        assert!(!should_defer_live_voice_lock_reject(
            32_000,
            40_000,
            39_000,
            None
        ));

        // Once >= 300ms (4,800 samples) of post-speech silence elapsed -> hard-reject non-owner.
        assert!(!should_defer_live_voice_lock_reject(
            16_000,
            30_800,
            26_000,
            None
        ));

        // Active YouTube/call rival (>= 0.42) rejects immediately even on a short opening window.
        assert!(!should_defer_live_voice_lock_reject(
            12_000,
            20_000,
            19_500,
            Some(0.42)
        ));
    }

    #[test]
    fn mid_session_voice_lock_gates_periodic_checks_and_protects_owner_speech() {
        // Requires enforce_owner_lock + auto_armed + typed text + >=1.5s window + >=2.0s elapsed.
        assert!(!should_run_mid_session_voice_lock(
            true,
            false,
            true,
            80_000,
            0,
            40_000
        ));
        assert!(!should_run_mid_session_voice_lock(
            true,
            true,
            false,
            80_000,
            0,
            40_000
        ));
        assert!(!should_run_mid_session_voice_lock(
            true,
            true,
            true,
            48_000,
            32_000,
            40_000
        ));
        assert!(!should_run_mid_session_voice_lock(
            true,
            true,
            true,
            80_000,
            0,
            20_000
        ));
        assert!(should_run_mid_session_voice_lock(
            true,
            true,
            true,
            64_000,
            32_000,
            32_000
        ));

        // Single borderline miss on a tiny opener (<=2 words) waits for a 2nd consecutive miss;
        // clearly non-owner (< threshold - 0.10) on a tiny opener or any strong rival rejects now.
        assert!(!should_hard_reject_mid_session_voice_lock(
            0.40,
            0.45,
            None,
            1,
            2
        ));
        assert!(should_hard_reject_mid_session_voice_lock(
            0.40,
            0.45,
            None,
            2,
            2
        ));
        assert!(should_hard_reject_mid_session_voice_lock(
            0.29,
            0.45,
            None,
            1,
            1
        ));
        assert!(should_hard_reject_mid_session_voice_lock(
            0.42,
            0.45,
            Some(0.45),
            1,
            33
        ));

        // Established multi-word owner utterance (>2 words, e.g. 33 words paused mid-sentence):
        // a single low-similarity probe with no rival must NOT cut off the session or trigger
        // room cooldown; it waits for a 2nd consecutive confirmation probe (~2s later).
        assert!(!should_hard_reject_mid_session_voice_lock(
            0.268,
            0.38,
            None,
            1,
            33
        ));
        assert!(should_hard_reject_mid_session_voice_lock(
            0.268,
            0.38,
            None,
            2,
            33
        ));

        // Auto-clear only tiny 1–2 word accidental openers; never erase real owner prompts.
        assert!(should_auto_clear_short_accidental_prefix_on_voice_lock("Huh?"));
        assert!(should_auto_clear_short_accidental_prefix_on_voice_lock("Oh yeah"));
        assert!(!should_auto_clear_short_accidental_prefix_on_voice_lock(""));
        assert!(!should_auto_clear_short_accidental_prefix_on_voice_lock(
            "Please refactor the auth module"
        ));

        // Mid-session hysteresis: tiny openers (<=2 words) keep the strict entry threshold (0.38),
        // while established multi-word prompts (>2 words, e.g. 16 words in flag-20261229-153631
        // scoring 0.320 or 33 words scoring 0.268) stay in session down to 0.26 instead of
        // freezing Whisper or aborting mid-sentence.
        assert!((mid_session_voice_lock_threshold(0.38, 1) - 0.38).abs() < 1e-6);
        assert!((mid_session_voice_lock_threshold(0.38, 2) - 0.38).abs() < 1e-6);
        assert!((mid_session_voice_lock_threshold(0.38, 3) - 0.26).abs() < 1e-6);
        assert!((mid_session_voice_lock_threshold(0.38, 16) - 0.26).abs() < 1e-6);
        assert!((mid_session_voice_lock_threshold(0.25, 10) - 0.20).abs() < 1e-6);
        assert!((mid_session_voice_lock_threshold(f32::NAN, 10) - 0.26).abs() < 1e-6);

        // Confirmation probe (rejects >= 1) isolates the newly elapsed 2.0 s audio instead of
        // overlapping 1.0 s of the 3.0 s window that failed probe 1.
        assert_eq!(
            mid_session_voice_lock_probe_len(80_000, 96_000, 64_000, 0, 48_000),
            48_000
        );
        assert_eq!(
            mid_session_voice_lock_probe_len(80_000, 96_000, 64_000, 1, 48_000),
            32_000
        );
        assert_eq!(
            mid_session_voice_lock_probe_len(20_000, 96_000, 64_000, 1, 48_000),
            20_000
        );
    }

    #[test]
    fn entry_voice_lock_continuity_hysteresis_protects_quiet_followups_and_guards_cold_or_media() {
        // Cold room wake (no recent full-threshold verification) stays at strict 0.38.
        assert!((effective_entry_voice_lock_threshold(0.38, None, false) - 0.38).abs() < 1e-6);
        // Expired continuity window (> 20 s) returns to strict 0.38.
        assert!(
            (effective_entry_voice_lock_threshold(0.38, Some(25.0), false) - 0.38).abs() < 1e-6
        );
        // Quiet follow-up within 20 s of full-threshold verification relaxes 0.38 -> 0.30
        // (catches quiet 3-word follow-ups like 0.304 / 0.313 while still rejecting non-owners).
        assert!(
            (effective_entry_voice_lock_threshold(0.38, Some(8.0), false) - 0.30).abs() < 1e-6
        );
        // Active system audio / YouTube / call disables continuity relaxation completely.
        assert!((effective_entry_voice_lock_threshold(0.38, Some(3.0), true) - 0.38).abs() < 1e-6);
        // Non-finite or negative elapsed times never relax the threshold.
        assert!(
            (effective_entry_voice_lock_threshold(0.38, Some(f64::NAN), false) - 0.38).abs() < 1e-6
        );
        assert!(
            (effective_entry_voice_lock_threshold(0.38, Some(-1.0), false) - 0.38).abs() < 1e-6
        );
    }

    #[test]
    fn post_pass_keyword_tail_quiet_requires_vad_silence_for_soft_continuous_speech() {
        let gate = 0.015;
        let quiet_samples = 4_000;

        // Soft-spoken continuous speech (e.g. "not slow submit" at rms=0.0123 < 0.015 while
        // Silero VAD still detects active speech near sample_count) MUST NOT bypass pending
        // keyword confirmation.
        assert!(!is_post_pass_keyword_tail_quiet(
            false,
            Some(0.0123),
            gate,
            115_000,
            114_400,
            quiet_samples,
        ));

        // Active loud tail with stale last_speech_sample also stays armed, not immediate.
        assert!(!is_post_pass_keyword_tail_quiet(
            false,
            Some(0.025),
            gate,
            115_000,
            100_000,
            quiet_samples,
        ));

        // Missing or NaN tail RMS stays armed unless pause-polish already confirmed >=800 ms idle.
        assert!(!is_post_pass_keyword_tail_quiet(
            false,
            None,
            gate,
            115_000,
            100_000,
            quiet_samples,
        ));
        assert!(!is_post_pass_keyword_tail_quiet(
            false,
            Some(f32::NAN),
            gate,
            115_000,
            100_000,
            quiet_samples,
        ));

        // Genuine quiet tail: both RMS < gate AND >= 250 ms elapsed since last_speech_sample.
        assert!(is_post_pass_keyword_tail_quiet(
            false,
            Some(0.004),
            gate,
            115_000,
            111_000,
            quiet_samples,
        ));

        // Pause-polish passes already proved >= 800 ms of silence before running.
        assert!(is_post_pass_keyword_tail_quiet(
            true,
            None,
            gate,
            115_000,
            115_000,
            quiet_samples,
        ));
    }

    #[test]
    fn room_conversation_cooldown_requires_decisive_non_owner_or_repeat_reject_never_borderline_owner()
    {
        // Single borderline miss (0.268–0.321 at threshold 0.38, rival=None) must NOT deafen
        // Always-On for 18 seconds.
        assert!(!should_trigger_room_conversation_cooldown(
            0.268,
            0.38,
            None,
            false,
            1
        ));
        assert!(!should_trigger_room_conversation_cooldown(
            0.321,
            0.38,
            None,
            false,
            1
        ));
        // Second consecutive borderline miss confirms a real room speaker -> arms cooldown.
        assert!(should_trigger_room_conversation_cooldown(
            0.310,
            0.38,
            None,
            false,
            2
        ));
        // Clearly non-owner voice (< 0.38 - 0.14 = 0.24) arms cooldown on first decisive reject.
        assert!(should_trigger_room_conversation_cooldown(
            0.18,
            0.38,
            None,
            false,
            1
        ));
        // System audio playback or strong media rival (>= 0.42) never arms room cooldown.
        assert!(!should_trigger_room_conversation_cooldown(
            0.10,
            0.38,
            None,
            true,
            2
        ));
        assert!(!should_trigger_room_conversation_cooldown(
            0.10,
            0.38,
            Some(0.45),
            false,
            2
        ));
    }

    #[test]
    fn repro_window_start_preserves_pre_rollover_speech_and_caps_to_max_samples() {
        let max_30s = MAX_REPRO_PCM_SAMPLES;
        // Repro #4 (post-rollover silent repro/recorder WAV): a 23.3s utterance rolled over at
        // 22.0s (`engine_window_start_sample = 352_000`) right before Smart Auto-Submit fired at
        // 23.3s (`sample_count = 372_800`, 1.3s of trailing silence). Repro capture must start at
        // `episode_start_sample = 0` so the full 23.3s of speech is preserved.
        assert_eq!(repro_window_start_sample(0, 352_000, 372_800, max_30s), 0);

        // Multi-episode session (second utterance started at 400_000, rolled over at 640_000,
        // sealed at 660_000): starts at episode 2 (`400_000`), not episode 1 (`0`) or rollover tail.
        assert_eq!(
            repro_window_start_sample(400_000, 640_000, 660_000, max_30s),
            400_000
        );

        // Very long monologue (45s = 720_000 samples since episode start): caps cleanly to the
        // last 30s (`720_000 - 480_000 = 240_000`).
        assert_eq!(
            repro_window_start_sample(0, 680_000, 720_000, max_30s),
            240_000
        );

        // Confirm `slice_live_utterance_pcm` returns the full pre-rollover slice when given the
        // episode target start instead of the post-rollover tail.
        let full_pcm: Vec<f32> = (0..372_800).map(|i| i as f32).collect();
        let target = repro_window_start_sample(0, 352_000, 372_800, max_30s);
        let captured = slice_live_utterance_pcm(0, &full_pcm, target);
        assert_eq!(captured.len(), 372_800);
        assert_eq!(captured[0], 0.0);
    }

    #[test]
    fn slice_live_utterance_pcm_trims_prefix_and_caps_to_30s_tail() {
        let pcm: Vec<f32> = (0..10).map(|i| i as f32).collect();
        assert_eq!(
            slice_live_utterance_pcm(100, &pcm, 104),
            vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        );
        assert_eq!(slice_live_utterance_pcm(100, &pcm, 80), pcm);
        assert!(slice_live_utterance_pcm(100, &pcm, 200).is_empty());

        let long_len = MAX_REPRO_PCM_SAMPLES + 123;
        let long_pcm: Vec<f32> = (0..long_len).map(|i| i as f32).collect();
        let trimmed = slice_live_utterance_pcm(0, &long_pcm, 0);
        assert_eq!(trimmed.len(), MAX_REPRO_PCM_SAMPLES);
        assert_eq!(trimmed[0], 123.0);
        assert_eq!(*trimmed.last().unwrap(), (long_len - 1) as f32);
    }

    #[test]
    fn peak_frame_rms_preserves_short_speech_after_vad_preroll_silence() {
        // 0.7 s silent VAD pre-roll (11,200 samples) + 0.3 s quiet speech (4,800 samples at 0.020 RMS).
        let mut pcm = vec![0.0f32; 11_200];
        pcm.extend(std::iter::repeat_n(0.020f32, 4_800));
        let speech_gate = dictation_speech_gate(0.025); // 0.015

        // Whole-slice RMS is diluted below `speech_gate` by the leading silent pre-roll.
        assert!(dictation_core::compute_rms(&pcm) < speech_gate);
        // Peak 100 ms frame RMS cleanly detects the speech burst.
        assert!(peak_frame_rms(&pcm, 1_600) >= speech_gate);
        assert_eq!(peak_frame_rms(&[], 1_600), 0.0);
    }

    #[test]
    fn whisper_pass_policy_spec_unifies_dual_and_single_model_streaming_polish_and_final_rules() {
        // Dual-model streaming omits `initial_prompt` (prevents 2x latency on small.en-q5_1)
        // and honors `speech_preverified` for eager VAD skipping.
        assert_eq!(
            dictation_whisper_pass_policy_spec(
                DictationWhisperPassKind::StreamingPreview {
                    speech_preverified: true,
                },
                true,
            ),
            DictationWhisperPassPolicySpec {
                use_streaming_model: true,
                streaming_mode: true,
                beam_size_override: None,
                skip_eager_vad: true,
                use_initial_prompt: false,
                extend_priority_grace: true,
            }
        );
        assert!(!dictation_whisper_pass_policy_spec(
            DictationWhisperPassKind::StreamingPreview {
                speech_preverified: false,
            },
            true,
        )
        .skip_eager_vad);

        // Single-model streaming retains `initial_prompt`.
        assert!(dictation_whisper_pass_policy_spec(
            DictationWhisperPassKind::StreamingPreview {
                speech_preverified: true,
            },
            false,
        )
        .use_initial_prompt);

        // Pause-polish runs primary model with greedy beam=1, skip_eager_vad=true, and full prompt.
        assert_eq!(
            dictation_whisper_pass_policy_spec(DictationWhisperPassKind::PausePolish, true),
            DictationWhisperPassPolicySpec {
                use_streaming_model: false,
                streaming_mode: false,
                beam_size_override: Some(1),
                skip_eager_vad: true,
                use_initial_prompt: true,
                extend_priority_grace: true,
            }
        );

        // Final stop runs full primary-model beam search + prompt without extending priority grace.
        assert_eq!(
            dictation_whisper_pass_policy_spec(
                DictationWhisperPassKind::FinalStop {
                    speech_preverified: true,
                },
                true,
            ),
            DictationWhisperPassPolicySpec {
                use_streaming_model: false,
                streaming_mode: false,
                beam_size_override: None,
                skip_eager_vad: true,
                use_initial_prompt: true,
                extend_priority_grace: false,
            }
        );
        assert!(!dictation_whisper_pass_policy_spec(
            DictationWhisperPassKind::FinalStop {
                speech_preverified: false,
            },
            true,
        )
        .skip_eager_vad);
    }

    #[test]
    fn window_matches_live_context_handles_exact_mismatch_and_missing_metadata() {
        let win = ActiveWindowInfo {
            app_name: "Orca".to_string(),
            pid: Some(42),
            context_key: Some("orca:pane:1".to_string()),
            ..Default::default()
        };

        assert!(window_matches_live_context(
            Some(&win),
            Some("orca:pane:1"),
            Some(42)
        ));
        assert!(!window_matches_live_context(
            Some(&win),
            Some("orca:pane:2"),
            Some(42)
        ));
        assert!(!window_matches_live_context(
            Some(&win),
            Some("orca:pane:1"),
            Some(99)
        ));
        // Missing window, target key, or PID acts as a wildcard so transient OS metadata gaps
        // never drop valid dictation edits.
        assert!(window_matches_live_context(None, Some("orca:pane:1"), Some(42)));
        assert!(window_matches_live_context(Some(&win), None, Some(42)));
        assert!(window_matches_live_context(
            Some(&win),
            Some("orca:pane:1"),
            None
        ));
    }

    #[test]
    fn streaming_preview_poller_gates_silence_handles_seed_force_and_caps_window() {
        let mut poller = StreamingPreviewPoller::new(10_000);
        let short_pcm = vec![0.01f32; 4_800];

        // 1. Quiet snapshot without force_pass does not trigger Whisper.
        let p1 = poller.process_snapshot_with(14_800, &short_pcm, false, |_, _| false);
        assert!(!p1.saw_speech);
        assert!(p1.whisper_pcm.is_none());

        // 2. Auto-armed seed force_pass triggers Whisper once even if recent tail is quiet.
        let p2 = poller.process_snapshot_with(17_200, &short_pcm, true, |_, _| false);
        assert!(!p2.saw_speech);
        assert_eq!(p2.whisper_pcm.as_ref().map(|v| v.len()), Some(4_800));

        // 3. Subsequent quiet snapshot does not re-trigger Whisper.
        let p3 = poller.process_snapshot_with(19_600, &short_pcm, false, |_, _| false);
        assert!(!p3.saw_speech);
        assert!(p3.whisper_pcm.is_none());

        // 4. Oversized speech window (> 30s) caps cleanly to the trailing `PREVIEW_WINDOW_SAMPLES`.
        let oversized_len = PREVIEW_WINDOW_SAMPLES + 1_234;
        let oversized: Vec<f32> = (0..oversized_len).map(|i| i as f32).collect();
        let p4 = poller.process_snapshot_with(
            10_000 + oversized_len,
            &oversized,
            false,
            |_, recent_len| {
                assert!(recent_len >= 1_600);
                true
            },
        );
        assert!(p4.saw_speech);
        let sliced = p4.whisper_pcm.expect("speech should schedule Whisper pass");
        assert_eq!(sliced.len(), PREVIEW_WINDOW_SAMPLES);
        assert_eq!(sliced[0], 1_234.0);
        assert_eq!(*sliced.last().unwrap(), (oversized_len - 1) as f32);
    }

    #[test]
    fn recent_speech_classifier_consults_silero_for_loud_transients_and_scopes_tail_offset() {
        fn mock_avail() -> bool {
            true
        }
        fn mock_bounds(
            _s: &[f32],
            _m: usize,
            _f: usize,
        ) -> Option<Option<(usize, usize)>> {
            Some(None)
        }
        fn mock_speech(_s: &[f32], _f: usize) -> Option<bool> {
            Some(false)
        }

        let engine_silero = LiveDictationEngine::new(true)
            .with_silero_vad(true)
            .with_vad_backend(dictation_core::VadBackend {
                is_available: mock_avail,
                speech_sample_bounds_from: mock_bounds,
                has_human_speech: mock_speech,
            });

        // 600 ms buffer ending in a loud 40 ms non-speech exhale/bump (rms = 0.05 >> speech_gate).
        let mut pcm = vec![0.0f32; 8_960];
        pcm.extend(std::iter::repeat_n(0.05f32, 640));

        // With Silero enabled, loud transient MUST route to `NeedsSilero` (never raw-RMS `Speech`)
        // with a >= 96 ms (1536-sample) target tail and 256 ms (4096-sample) leading warmup.
        assert_eq!(
            classify_recent_speech_fast_path(&engine_silero, &pcm, 640, 0.015),
            RecentSpeechFastPath::NeedsSilero {
                scan_len: 1_536 + 4_096,
                target_offset: 4_096,
            }
        );

        // Dead silence stays on the 0 ms inline fast path.
        let silent = vec![0.0001f32; 8_000];
        assert_eq!(
            classify_recent_speech_fast_path(&engine_silero, &silent, 640, 0.015),
            RecentSpeechFastPath::Silence
        );

        // Energy-only fallback (no Silero) still classifies loud speech inline.
        let engine_energy = LiveDictationEngine::new(true).with_silero_vad(false);
        assert_eq!(
            classify_recent_speech_fast_path(&engine_energy, &pcm, 640, 0.015),
            RecentSpeechFastPath::Speech
        );
    }

    #[test]
    fn dictation_speech_gate_guards_non_finite_threshold() {
        let from_nan = dictation_speech_gate(f32::NAN);
        assert!(from_nan.is_finite() && (0.008..=0.04).contains(&from_nan));
        let from_neg_inf = dictation_speech_gate(f32::NEG_INFINITY);
        assert!(from_neg_inf.is_finite() && (0.008..=0.04).contains(&from_neg_inf));
    }

    #[test]
    fn unverified_voice_lock_waits_past_preroll_and_blocks_system_audio_bleed() {
        // 0.6s total buffer (e.g. 0.35s pre-roll + 0.25s voiced onset): must keep waiting for
        // Silero to accumulate >= 0.5s of voiced speech instead of bypassing CAM++.
        assert_eq!(
            evaluate_unverified_voice_lock_action(9_600, false),
            UnverifiedVoiceLockAction::WaitForMoreSpeech
        );
        assert_eq!(
            evaluate_unverified_voice_lock_action(9_600, true),
            UnverifiedVoiceLockAction::WaitForMoreSpeech
        );
        assert_eq!(
            evaluate_unverified_voice_lock_action(
                OWNER_VERIFY_UNVERIFIED_WAIT_MAX_SAMPLES - 1,
                true
            ),
            UnverifiedVoiceLockAction::WaitForMoreSpeech
        );

        // Once >= 1.5s buffered and still unverifiable:
        // - Reject if system audio is actively speaking (faint speaker bleed).
        assert_eq!(
            evaluate_unverified_voice_lock_action(
                OWNER_VERIFY_UNVERIFIED_WAIT_MAX_SAMPLES,
                true
            ),
            UnverifiedVoiceLockAction::RejectSystemAudioBleed
        );
        // - Fall back to allowing dictation in a quiet room so an embedder hiccup never stalls.
        assert_eq!(
            evaluate_unverified_voice_lock_action(
                OWNER_VERIFY_UNVERIFIED_WAIT_MAX_SAMPLES,
                false
            ),
            UnverifiedVoiceLockAction::AllowFallback
        );
    }
}
