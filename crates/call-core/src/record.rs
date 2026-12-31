use std::collections::VecDeque;

use dictation_core::dsp::{compute_rms, sanitize_sample};
#[cfg(test)]
use dictation_core::dsp::sanitize_pcm_in_place;

/// Energy-based VAD transition emitted by [`RecordVadStateMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordVadEvent {
    None,
    SpeechStart,
    SpeechEnd,
}

/// Stateful hysteresis VAD used by [`RecordAudioChunker`].
#[derive(Debug, Clone)]
pub struct RecordVadStateMachine {
    pub threshold: f32,
    pub speech_frames_to_start: usize,
    pub silence_frames_to_end: usize,
    speaking: bool,
    speech_count: usize,
    silence_count: usize,
}

impl RecordVadStateMachine {
    pub fn new(threshold: f32, speech_frames_to_start: usize, silence_frames_to_end: usize) -> Self {
        Self {
            threshold: threshold.max(0.0005),
            speech_frames_to_start: speech_frames_to_start.max(1),
            silence_frames_to_end: silence_frames_to_end.max(1),
            speaking: false,
            speech_count: 0,
            silence_count: 0,
        }
    }

    pub fn reset(&mut self) {
        self.speaking = false;
        self.speech_count = 0;
        self.silence_count = 0;
    }

    pub fn is_speaking(&self) -> bool {
        self.speaking
    }

    pub fn update(&mut self, rms: f32) -> RecordVadEvent {
        let rms = if rms.is_finite() && rms >= 0.0 { rms } else { 0.0 };
        if rms >= self.threshold {
            self.silence_count = 0;
            self.speech_count = self.speech_count.saturating_add(1);
            if !self.speaking && self.speech_count >= self.speech_frames_to_start {
                self.speaking = true;
                return RecordVadEvent::SpeechStart;
            }
        } else {
            self.speech_count = 0;
            if self.speaking {
                self.silence_count = self.silence_count.saturating_add(1);
                if self.silence_count >= self.silence_frames_to_end {
                    self.speaking = false;
                    self.silence_count = 0;
                    return RecordVadEvent::SpeechEnd;
                }
            }
        }
        RecordVadEvent::None
    }
}

/// Pause-seeking continuous audio chunker for Record Mode (system audio & call mic).
///
/// Key hardening guarantees over the legacy 4-second fixed slicer:
/// - Defaults to longer Whisper-optimal rolling windows (e.g. 10s) because interim captions
///   already stream every ~200ms.
/// - When hitting `max_chunk_secs`, scans the trailing lookback window (up to 1.5s) in 50ms
///   frames for the quietest micro-pause and splits there instead of chopping mid-syllable.
/// - Retains trailing overlap + all post-split samples in `speech_buf` so zero samples are lost.
/// - Sanitizes `NaN`/`Inf`/out-of-range PCM before buffering and RMS calculation.
#[derive(Debug, Clone)]
pub struct RecordAudioChunker {
    vad: RecordVadStateMachine,
    capturing: bool,
    speech_buf: Vec<f32>,
    preroll: VecDeque<f32>,
    voiced_samples: usize,
    /// Trailing contiguous unvoiced sample count at the end of `speech_buf` while capturing,
    /// so `SpeechEnd` can carry clean post-utterance silence (never voiced audio from utterance #1)
    /// into `preroll` for immediate follow-up speech.
    trailing_silence_samples: usize,
    max_chunk_secs: usize,
    preroll_ms: usize,
    overlap_ms: usize,
    min_speech_ms: usize,
    pause_seek_ms: usize,
}

impl RecordAudioChunker {
    /// Creates a hardened Record Mode chunker with sensible defaults:
    /// 0.70s preroll, 0.85s rolling overlap, 0.30s min utterance, and 1.5s pause-seek window.
    pub fn new(threshold: f32, max_chunk_secs: usize) -> Self {
        Self::with_timing(threshold, max_chunk_secs, 2, 11, 700, 850, 300, 1500)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_timing(
        threshold: f32,
        max_chunk_secs: usize,
        speech_frames_to_start: usize,
        silence_frames_to_end: usize,
        preroll_ms: usize,
        overlap_ms: usize,
        min_speech_ms: usize,
        pause_seek_ms: usize,
    ) -> Self {
        Self {
            vad: RecordVadStateMachine::new(
                threshold,
                speech_frames_to_start,
                silence_frames_to_end,
            ),
            capturing: false,
            speech_buf: Vec::new(),
            preroll: VecDeque::new(),
            voiced_samples: 0,
            trailing_silence_samples: 0,
            max_chunk_secs: max_chunk_secs.max(3),
            preroll_ms,
            overlap_ms,
            min_speech_ms,
            pause_seek_ms,
        }
    }

    pub fn threshold(&self) -> f32 {
        self.vad.threshold
    }

    pub fn set_threshold(&mut self, threshold: f32) {
        self.vad.threshold = threshold.max(0.0005);
    }

    pub fn is_capturing(&self) -> bool {
        self.capturing
    }

    pub fn active_samples(&self) -> usize {
        if self.capturing {
            self.speech_buf.len()
        } else {
            0
        }
    }

    pub fn snapshot_speech(&self) -> Vec<f32> {
        if self.capturing {
            self.speech_buf.clone()
        } else {
            Vec::new()
        }
    }

    pub fn append_tail_if_capturing(&mut self, tail: &[f32]) {
        if !self.capturing || tail.is_empty() {
            return;
        }
        self.speech_buf.reserve(tail.len());
        self.speech_buf.extend(tail.iter().copied().map(sanitize_sample));
    }

    pub fn reset(&mut self) {
        self.vad.reset();
        self.capturing = false;
        self.speech_buf.clear();
        self.preroll.clear();
        self.voiced_samples = 0;
        self.trailing_silence_samples = 0;
    }

    /// Push a newly arrived PCM slice and its RMS; returns a complete speech segment if flushed.
    /// Non-finite samples are automatically sanitized to `0.0` and clamped to `[-1.0, 1.0]`.
    pub fn push(
        &mut self,
        chunk: &[f32],
        rms: f32,
        sample_rate: u32,
        channels: u16,
    ) -> Option<Vec<f32>> {
        if chunk.is_empty() {
            return None;
        }
        let ch = channels.max(1) as usize;
        let sr = sample_rate.max(8_000) as usize;
        let samples_per_sec = sr * ch;
        let preroll_cap = (((samples_per_sec * self.preroll_ms) / 1000) / ch) * ch;
        let overlap_samples = (((samples_per_sec * self.overlap_ms) / 1000) / ch) * ch;
        let max_speech_samples = samples_per_sec * self.max_chunk_secs;
        let min_speech_samples = (samples_per_sec * self.min_speech_ms) / 1000;
        let effective_rms = if rms.is_finite() {
            rms
        } else {
            // Recompute safely if caller passed NaN RMS from unsanitized audio.
            let mut sum_sq = 0.0f64;
            for &s in chunk {
                let c = sanitize_sample(s) as f64;
                sum_sq += c * c;
            }
            (sum_sq / chunk.len() as f64).sqrt() as f32
        };

        let min_voiced_samples = (samples_per_sec * (self.min_speech_ms / 2).max(150)) / 1000;
        let is_voiced = effective_rms >= self.vad.threshold;

        match self.vad.update(effective_rms) {
            RecordVadEvent::SpeechStart => {
                self.capturing = true;
                self.speech_buf.clear();
                let (head, tail) = self.preroll.as_slices();
                self.speech_buf.reserve(head.len() + tail.len() + chunk.len());
                self.speech_buf.extend_from_slice(head);
                self.speech_buf.extend_from_slice(tail);
                self.preroll.clear();
                self.speech_buf
                    .extend(chunk.iter().copied().map(sanitize_sample));
                // SpeechStart fires after `speech_frames_to_start` voiced frames (usually 2).
                self.voiced_samples = chunk.len().saturating_mul(self.vad.speech_frames_to_start);
                self.trailing_silence_samples = 0;
                None
            }
            RecordVadEvent::SpeechEnd => {
                self.speech_buf
                    .extend(chunk.iter().copied().map(sanitize_sample));
                if is_voiced {
                    self.voiced_samples = self.voiced_samples.saturating_add(chunk.len());
                    self.trailing_silence_samples = 0;
                } else {
                    self.trailing_silence_samples =
                        self.trailing_silence_samples.saturating_add(chunk.len());
                }
                self.capturing = false;
                self.preroll.clear();
                let voiced = self.voiced_samples;
                self.voiced_samples = 0;
                let trailing_silence = self.trailing_silence_samples;
                self.trailing_silence_samples = 0;
                let raw = std::mem::take(&mut self.speech_buf);
                // Seed `preroll` strictly with the trailing unvoiced silence frames that ended
                // this epoch (never any voiced speech or stale pre-utterance audio from epoch N)
                // so speech resuming immediately after `SpeechEnd` keeps clean leading silence.
                let keep_silence = ((trailing_silence.min(preroll_cap).min(raw.len())) / ch) * ch;
                if keep_silence > 0 {
                    self.preroll
                        .extend(&raw[raw.len() - keep_silence..]);
                }
                if raw.len() >= min_speech_samples && voiced >= min_voiced_samples {
                    Some(raw)
                } else {
                    None
                }
            }
            RecordVadEvent::None => {
                if self.capturing {
                    self.speech_buf
                        .extend(chunk.iter().copied().map(sanitize_sample));
                    if is_voiced {
                        self.voiced_samples = self.voiced_samples.saturating_add(chunk.len());
                        self.trailing_silence_samples = 0;
                    } else {
                        self.trailing_silence_samples =
                            self.trailing_silence_samples.saturating_add(chunk.len());
                    }
                    if self.speech_buf.len() >= max_speech_samples {
                        let (emitted, post_split_voiced) = self.split_at_quietest_pause(
                            sr,
                            ch,
                            max_speech_samples,
                            overlap_samples,
                        );
                        // Count ONLY unemitted post-split voiced samples (not the already-emitted
                        // overlap tail) so speech ending right at the split boundary cannot emit
                        // a duplicate overlap-only chunk on `SpeechEnd`.
                        self.voiced_samples = post_split_voiced;
                        self.trailing_silence_samples =
                            self.trailing_silence_samples.min(self.speech_buf.len());
                        return Some(emitted);
                    }
                } else {
                    self.preroll
                        .extend(chunk.iter().copied().map(sanitize_sample));
                    while self.preroll.len() > preroll_cap {
                        self.preroll.pop_front();
                    }
                }
                None
            }
        }
    }

    /// Splits `self.speech_buf` at the quietest 50ms micro-pause within the trailing lookback
    /// window so rolling flushes avoid cutting mid-word, while guaranteeing forward progress and
    /// zero dropped samples. Returns `(emitted_chunk, post_split_voiced_samples)`.
    fn split_at_quietest_pause(
        &mut self,
        sr: usize,
        ch: usize,
        max_speech_samples: usize,
        overlap_samples: usize,
    ) -> (Vec<f32>, usize) {
        let raw = std::mem::take(&mut self.speech_buf);
        let len = raw.len();
        let frame_win = ((sr * ch * 50) / 1000).max(ch); // 50ms RMS probe window
        let raw_seek = (sr * ch * self.pause_seek_ms) / 1000;
        // Cap lookback so carried samples (`len - carry_start`) always stay strictly below
        // `max_speech_samples`, guaranteeing forward progress even for short 3s configs.
        let max_safe_seek = max_speech_samples
            .saturating_sub(overlap_samples)
            .saturating_sub(frame_win * 2)
            .min(max_speech_samples / 3);
        let seek_window = raw_seek.min(max_safe_seek);

        let mut split_end = len;
        if seek_window >= frame_win * 2 && len > seek_window {
            let search_start = ((len - seek_window) / ch) * ch;
            let tail_rms = compute_rms(&raw[search_start..]);
            let mut best_rms = f32::MAX;
            let mut best_end = len;

            let mut pos = search_start;
            while pos + frame_win <= len {
                let win_rms = compute_rms(&raw[pos..pos + frame_win]);
                if win_rms < best_rms {
                    best_rms = win_rms;
                    best_end = pos + frame_win;
                }
                pos += frame_win;
            }

            // Only pull the split earlier if we actually found a meaningfully quieter valley
            // (< 70% of trailing RMS or below VAD threshold). For completely flat continuous
            // speech/tone, split cleanly at `len` to avoid shortening chunks unnecessarily.
            if best_end < len
                && (best_rms < self.vad.threshold || best_rms <= tail_rms * 0.70)
            {
                split_end = (best_end / ch) * ch;
            }
        }

        let carry_start = (split_end.saturating_sub(overlap_samples) / ch) * ch;
        if carry_start < len {
            self.speech_buf.extend_from_slice(&raw[carry_start..]);
        }
        // Count voiced samples strictly in the unemitted post-split tail `raw[split_end..len]`.
        let mut post_split_voiced = 0usize;
        if split_end < len {
            let mut pos = split_end;
            while pos < len {
                let end = (pos + frame_win).min(len);
                if compute_rms(&raw[pos..end]) >= self.vad.threshold {
                    post_split_voiced = post_split_voiced.saturating_add(end - pos);
                }
                pos = end;
            }
        }
        let emitted = if split_end == len {
            raw
        } else {
            raw[..split_end].to_vec()
        };
        (emitted, post_split_voiced)
    }

    /// Flushes any in-progress speech on explicit stop or unexpected stream disconnect.
    pub fn drain_remaining(&mut self, sample_rate: u32, channels: u16) -> Option<Vec<f32>> {
        let samples_per_sec = sample_rate.max(8_000) as usize * channels.max(1) as usize;
        let min_samples = (samples_per_sec * self.min_speech_ms.max(300)) / 1000;
        let min_voiced = (samples_per_sec * (self.min_speech_ms / 2).max(150)) / 1000;
        let voiced = self.voiced_samples;
        let raw = std::mem::take(&mut self.speech_buf);
        self.reset();
        if raw.len() >= min_samples && voiced >= min_voiced {
            Some(raw)
        } else {
            None
        }
    }
}

/// Normalizes text into lowercase alphanumeric words for robust echo & noise matching.
pub fn normalize_record_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '\u{2019}')
        .map(|w| {
            w.replace('\u{2019}', "'")
                .trim_matches('\'')
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// Dynamic acoustic ducking for Record Mode mic VAD: when laptop/monitor speakers are playing
/// remote call audio (`sys_rms`), gently raises the mic VAD onset threshold proportionally to
/// `base_threshold` so faint speaker bleed near the noise floor doesn't trigger false `You` turns,
/// while keeping low-gain mics (`0.001–0.004` speech RMS) fully responsive during overlapping speech.
pub fn effective_mic_vad_threshold(base_threshold: f32, sys_rms: f32) -> f32 {
    let base = if base_threshold.is_finite() {
        base_threshold
    } else {
        0.025
    }
    // Preserve low-gain mic adaptive standby thresholds (down to 0.0005, matching
    // `RecordVadStateMachine`) instead of clamping them back up to 0.0020 when quiet.
    .clamp(0.0005, 0.25);
    let sys = if sys_rms.is_finite() && sys_rms > 0.0 {
        sys_rms
    } else {
        0.0
    };
    if sys <= 0.012 {
        return base;
    }
    // Scale proportionally to `base` rather than adding a full-scale absolute offset:
    // acoustic bleed scales with the mic's own gain, and an absolute `+0.40 * sys` immediately
    // slammed low-gain mics (`base ~ 0.002`) into a 2.5x ceiling above the user's normal voice.
    let sys_excess = ((sys - 0.012) / 0.15).clamp(0.0, 1.0);
    let ducked = base * (1.0 + 0.45 * sys_excess);
    let cap = (base * 1.45).min(0.12).max(base);
    ducked.min(cap)
}

/// Cross-channel speaker-to-mic acoustic echo suppressor for Record Mode.
///
/// When the user records a call over speakers (no headphones) with `You` (mic) enabled, remote
/// speech captured as `System` (`Them`) leaks into the microphone 30–150ms later and would
/// otherwise appear twice (once as `Them`, once as `You`).
#[derive(Debug, Clone)]
pub struct EchoDeduplicator {
    window_ms: u64,
    max_entries: usize,
    recent_system: VecDeque<(u64, Vec<String>)>,
}

impl Default for EchoDeduplicator {
    fn default() -> Self {
        Self::new(3_000, 16)
    }
}

impl EchoDeduplicator {
    pub fn new(window_ms: u64, max_entries: usize) -> Self {
        Self {
            window_ms: window_ms.max(500),
            max_entries: max_entries.max(4),
            recent_system: VecDeque::with_capacity(max_entries.max(4)),
        }
    }

    pub fn clear(&mut self) {
        self.recent_system.clear();
    }

    fn prune(&mut self, now_ms: u64) {
        while let Some(&(ts, _)) = self.recent_system.front() {
            if now_ms.saturating_sub(ts) > self.window_ms {
                self.recent_system.pop_front();
            } else {
                break;
            }
        }
    }

    /// Record a finalized `System` (`Them`) transcript line with a monotonic millisecond timestamp.
    pub fn record_system_utterance(&mut self, text: &str, now_ms: u64) {
        self.prune(now_ms);
        let tokens = normalize_record_tokens(text);
        if tokens.is_empty() {
            return;
        }
        if self.recent_system.len() >= self.max_entries {
            self.recent_system.pop_front();
        }
        self.recent_system.push_back((now_ms, tokens));
    }

    /// Returns `true` if `mic_text` looks like acoustic speaker bleed of recent `System` audio.
    ///
    /// Preserves genuine fast user interruptions/backchannels whose words don't match recent
    /// remote speech, and preserves standalone short user replies (`"Yes"`, `"Okay"`) unless
    /// speakers were actively playing the exact same word within 1.8s.
    pub fn is_mic_echo(&mut self, mic_text: &str, now_ms: u64, sys_audio_was_active: bool) -> bool {
        self.prune(now_ms);
        if self.recent_system.is_empty() {
            return false;
        }
        let mic_tokens = normalize_record_tokens(mic_text);
        if mic_tokens.is_empty() {
            return false;
        }

        if mic_tokens.len() == 1 {
            if !sys_audio_was_active {
                return false;
            }
            let needle = &mic_tokens[0];
            // Only suppress a 1-word mic token when a recent remote utterance was itself short
            // (<=3 words) or ended/started on that exact word — never drop a user's genuine
            // "Yes" / "Right" reply just because that word appeared mid-sentence in remote speech.
            return self.recent_system.iter().any(|(ts, sys_tokens)| {
                now_ms.saturating_sub(*ts) <= 1_800
                    && ((sys_tokens.len() <= 3 && sys_tokens.iter().any(|t| t == needle))
                        || sys_tokens.first() == Some(needle)
                        || sys_tokens.last() == Some(needle))
            });
        }

        // Build combined multiset-ordered window of recent system tokens so echoes spanning a
        // system chunk boundary are still caught accurately.
        let mut combined: Vec<&str> = Vec::new();
        for (_, sys_tokens) in &self.recent_system {
            combined.extend(sys_tokens.iter().map(String::as_str));
        }

        let containment = token_multiset_containment(&mic_tokens, &combined);
        let threshold = match mic_tokens.len() {
            2..=3 => {
                if sys_audio_was_active {
                    0.66
                } else {
                    0.75
                }
            }
            _ => {
                if sys_audio_was_active {
                    0.65
                } else {
                    0.72
                }
            }
        };
        containment >= threshold
    }
}

fn token_multiset_containment(mic_tokens: &[String], sys_tokens: &[&str]) -> f32 {
    if mic_tokens.is_empty() || sys_tokens.is_empty() {
        return 0.0;
    }
    let mut used = vec![false; sys_tokens.len()];
    let mut matched = 0usize;
    for m in mic_tokens {
        for (idx, &s) in sys_tokens.iter().enumerate() {
            if !used[idx] && s == m.as_str() {
                used[idx] = true;
                matched += 1;
                break;
            }
        }
    }
    matched as f32 / mic_tokens.len() as f32
}

/// Decision returned by [`StreamRecoveryPolicy::on_unexpected_drop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryAction {
    RetryAfter {
        delay_ms: u64,
        attempt: u32,
        max_attempts: u32,
    },
    Exhausted {
        attempts: u32,
    },
}

/// Bounded exponential-backoff reconnect policy for native audio capture streams
/// (ScreenCaptureKit, WASAPI, PipeWire, CoreAudio/cpal mic).
#[derive(Debug, Clone)]
pub struct StreamRecoveryPolicy {
    max_attempts: u32,
    base_backoff_ms: u64,
    max_backoff_ms: u64,
    stable_reset_ms: u64,
    attempts: u32,
    recovered_at_ms: Option<u64>,
}

impl Default for StreamRecoveryPolicy {
    fn default() -> Self {
        Self::new(5, 500, 8_000, 30_000)
    }
}

impl StreamRecoveryPolicy {
    pub fn new(
        max_attempts: u32,
        base_backoff_ms: u64,
        max_backoff_ms: u64,
        stable_reset_ms: u64,
    ) -> Self {
        Self {
            max_attempts: max_attempts.max(1),
            base_backoff_ms: base_backoff_ms.max(50),
            max_backoff_ms: max_backoff_ms.max(base_backoff_ms.max(50)),
            stable_reset_ms: stable_reset_ms.max(1_000),
            attempts: 0,
            recovered_at_ms: None,
        }
    }

    pub fn attempts(&self) -> u32 {
        self.attempts
    }

    pub fn max_attempts(&self) -> u32 {
        self.max_attempts
    }

    pub fn reset(&mut self) {
        self.attempts = 0;
        self.recovered_at_ms = None;
    }

    pub fn on_unexpected_drop(&mut self, _now_ms: u64) -> RecoveryAction {
        self.recovered_at_ms = None;
        if self.attempts >= self.max_attempts {
            return RecoveryAction::Exhausted {
                attempts: self.attempts,
            };
        }
        let exp = self.attempts.min(16);
        let delay = self
            .base_backoff_ms
            .saturating_mul(1u64 << exp)
            .min(self.max_backoff_ms);
        self.attempts += 1;
        RecoveryAction::RetryAfter {
            delay_ms: delay,
            attempt: self.attempts,
            max_attempts: self.max_attempts,
        }
    }

    pub fn on_recovered(&mut self, now_ms: u64) {
        self.recovered_at_ms = Some(now_ms);
    }

    /// Resets the retry budget once a recovered stream has stayed healthy for `stable_reset_ms`.
    pub fn on_healthy_tick(&mut self, now_ms: u64) {
        if self.attempts > 0 {
            if let Some(rec_at) = self.recovered_at_ms {
                if now_ms.saturating_sub(rec_at) >= self.stable_reset_ms {
                    self.attempts = 0;
                    self.recovered_at_ms = None;
                }
            }
        }
    }
}

/// Lifecycle state of a Record Mode session, supporting clean drain-on-stop without leaking
/// late transcripts into Input/Ask mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallSessionState {
    Idle,
    Active(u64),
    Draining(u64),
}

/// How an STT consumer should handle a finalized segment tagged with `seg_session_id`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentDisposition {
    Accept { allow_auto_copilot: bool },
    Drop,
}

#[derive(Debug, Clone)]
pub struct CallSessionTracker {
    next_id: u64,
    state: CallSessionState,
}

impl Default for CallSessionTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl CallSessionTracker {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            state: CallSessionState::Idle,
        }
    }

    pub fn state(&self) -> CallSessionState {
        self.state
    }

    pub fn is_active(&self) -> bool {
        matches!(self.state, CallSessionState::Active(_))
    }

    pub fn active_or_draining_id(&self) -> Option<u64> {
        match self.state {
            CallSessionState::Active(id) | CallSessionState::Draining(id) => Some(id),
            CallSessionState::Idle => None,
        }
    }

    pub fn begin_session(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1).max(1);
        self.state = CallSessionState::Active(id);
        id
    }

    /// Transitions `Active(id) -> Draining(id)` so the final audio drained on stop can finish
    /// transcribing into the Record transcript without triggering late auto-copilot answers.
    pub fn begin_drain(&mut self) -> Option<u64> {
        match self.state {
            CallSessionState::Active(id) => {
                self.state = CallSessionState::Draining(id);
                Some(id)
            }
            CallSessionState::Draining(id) => Some(id),
            CallSessionState::Idle => None,
        }
    }

    /// Completes draining for `session_id`; no-op if a newer session has already started.
    pub fn finish_drain(&mut self, session_id: u64) {
        if self.state == CallSessionState::Draining(session_id) {
            self.state = CallSessionState::Idle;
        }
    }

    /// Decides whether a finalized Record segment should be accepted (and whether auto-copilot
    /// is allowed) or dropped.
    pub fn evaluate_segment(&self, seg_session_id: u64) -> SegmentDisposition {
        match self.state {
            CallSessionState::Active(id) if id == seg_session_id => SegmentDisposition::Accept {
                allow_auto_copilot: true,
            },
            CallSessionState::Draining(id) if id == seg_session_id => SegmentDisposition::Accept {
                allow_auto_copilot: false,
            },
            _ => SegmentDisposition::Drop,
        }
    }

    /// Returns true if a mic VAD segment captured under `captured_session` belongs to Record Mode
    /// (meaning it must NEVER fall through to Input/Ask focused-app typing or LLM routing).
    pub fn is_record_owned_mic_segment(captured_session: Option<u64>) -> bool {
        captured_session.is_some()
    }
}

/// Unified noise & Whisper hallucination filter for both interim captions and finalized Record
/// Mode segments (system audio & call mic).
pub fn is_record_stt_noise(text: &str) -> bool {
    dictation_core::hallucination::is_stt_noise_with_profile(
        text,
        dictation_core::hallucination::SttNoiseProfile::CallRecord,
    )
}

/// Monotonic prefix-locking stabilizer for streaming Record Mode interim captions.
///
/// Fast Whisper passes over a growing 0..10s speech buffer can wobble on mid-syllable cuts,
/// briefly collapsing a multi-line caption down to a couple of words or rewriting earlier words.
/// Within a single speech `epoch`, this stabilizer:
/// 1. Promotes words that agree across two consecutive passes into an immutable `confirmed`
///    prefix (leaving the last 1–2 trailing words free to refine as the final syllable lands).
/// 2. Rejects sudden Whisper collapse glitches (dropping >=40% of already-shown words mid-epoch)
///    and holds the previous stable caption instead of shrinking lines and bouncing the viewport.
/// 3. Anchors new tail words against `confirmed` so confirmed words never flicker or duplicate.
#[derive(Debug, Clone, Default)]
pub struct CallInterimStabilizer {
    epoch: Option<u64>,
    confirmed: Vec<String>,
    last_raw: Vec<String>,
    last_emitted: String,
    last_emitted_word_count: usize,
}

impl CallInterimStabilizer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.epoch = None;
        self.confirmed.clear();
        self.last_raw.clear();
        self.last_emitted.clear();
        self.last_emitted_word_count = 0;
    }

    fn norm_word(w: &str) -> String {
        w.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect()
    }

    fn words_match(a: &str, b: &str) -> bool {
        let na = Self::norm_word(a);
        let nb = Self::norm_word(b);
        !na.is_empty() && na == nb
    }

    /// Stabilizes a raw interim caption for `epoch`.
    /// Returns `Some(display_text)` only when the stabilized text changed and should be emitted.
    pub fn update(&mut self, epoch: u64, candidate_text: &str) -> Option<String> {
        let cand_words: Vec<String> = candidate_text
            .split_whitespace()
            .map(str::to_string)
            .collect();
        if cand_words.is_empty() {
            return None;
        }

        if self.epoch != Some(epoch) {
            self.epoch = Some(epoch);
            self.confirmed.clear();
            self.last_raw = cand_words.clone();
            self.last_emitted_word_count = cand_words.len();
            let out = cand_words.join(" ");
            self.last_emitted = out.clone();
            return Some(out);
        }

        let prev_word_count = self.last_emitted_word_count;
        // Anti-collapse guard: ignore mid-syllable Whisper glitches that abruptly wipe out >=40%
        // of an already-established caption within the same speech epoch.
        if prev_word_count >= 4 && cand_words.len() * 10 < prev_word_count * 6 {
            return None;
        }

        // Promote words that agreed across two consecutive passes into `confirmed`
        // while keeping the live tail (last 1–2 words) free to refine.
        let lcp = self
            .last_raw
            .iter()
            .zip(cand_words.iter())
            .take_while(|(a, b)| Self::words_match(a, b))
            .count();
        let lock_len = if lcp >= 4 {
            lcp - 2
        } else if lcp >= 2 {
            lcp - 1
        } else {
            0
        };
        if lock_len > self.confirmed.len() {
            let prefix_consistent = self.confirmed.is_empty()
                || (cand_words.len() >= self.confirmed.len()
                    && self
                        .confirmed
                        .iter()
                        .zip(cand_words.iter())
                        .all(|(a, b)| Self::words_match(a, b)));
            if prefix_consistent {
                // Append only newly promoted words so already-confirmed words never mutate casing/punct.
                self.confirmed
                    .extend_from_slice(&cand_words[self.confirmed.len()..lock_len]);
            }
        }

        // Construct output preserving `self.confirmed` verbatim at the front.
        let out_words: Vec<String> = if self.confirmed.is_empty() {
            cand_words.clone()
        } else if cand_words.len() >= self.confirmed.len()
            && self
                .confirmed
                .iter()
                .zip(cand_words.iter())
                .all(|(a, b)| Self::words_match(a, b))
        {
            let mut merged = self.confirmed.clone();
            merged.extend_from_slice(&cand_words[self.confirmed.len()..]);
            merged
        } else {
            // Try tail-anchoring on the last 2 (or 1) confirmed words within +-4 words of
            // `confirmed.len()` so overlap/punctuation wobble never rewrites confirmed text
            // or duplicates words.
            let anchor_len = self.confirmed.len().min(2);
            let anchor = &self.confirmed[self.confirmed.len() - anchor_len..];
            let target_end = self.confirmed.len();
            let min_end = target_end.saturating_sub(4).max(anchor_len);
            let max_end = (target_end + 4).min(cand_words.len());
            let mut best_end: Option<usize> = None;
            let mut best_dist = usize::MAX;
            for end in min_end..=max_end {
                let start = end - anchor_len;
                let matches = anchor
                    .iter()
                    .zip(&cand_words[start..end])
                    .all(|(a, b)| Self::words_match(a, b));
                if matches {
                    let dist = end.abs_diff(target_end);
                    if dist < best_dist {
                        best_dist = dist;
                        best_end = Some(end);
                    }
                }
            }
            if let Some(anchor_end) = best_end {
                let mut merged = self.confirmed.clone();
                merged.extend_from_slice(&cand_words[anchor_end..]);
                merged
            } else if cand_words.len() > self.confirmed.len() {
                let mut merged = self.confirmed.clone();
                merged.extend_from_slice(&cand_words[self.confirmed.len()..]);
                merged
            } else {
                // Unaligned shorter candidate — keep existing stable caption.
                return None;
            }
        };

        // Soft anti-shrink guard: avoid dropping 3+ already-displayed words mid-utterance,
        // which would collapse a wrapped line and bounce the transcript viewport downward.
        if out_words.len() + 2 < prev_word_count {
            return None;
        }

        self.last_raw = cand_words;
        let out = out_words.join(" ");
        if out == self.last_emitted {
            return None;
        }
        self.last_emitted_word_count = out_words.len();
        self.last_emitted = out.clone();
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_tone_or_speech(samples: usize, amp: f32) -> Vec<f32> {
        // 300 Hz sine wave at 16 kHz (RMS ~= amp / sqrt(2))
        (0..samples)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                amp * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
            })
            .collect()
    }

    #[test]
    fn sanitize_pcm_zeroes_nan_inf_and_clamps_extremes() {
        let mut pcm = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.5, -3.2, 0.25];
        sanitize_pcm_in_place(&mut pcm);
        assert_eq!(pcm, vec![0.0, 0.0, 0.0, 1.0, -1.0, 0.25]);
    }

    #[test]
    fn chunker_handles_nan_and_inf_without_poisoning_vad_or_output() {
        let mut chunker = RecordAudioChunker::new(0.01, 4);
        let nan_chunk = vec![f32::NAN; 640];
        assert!(chunker.push(&nan_chunk, f32::NAN, 16_000, 1).is_none());
        assert!(!chunker.is_capturing());

        // Now feed valid speech with a few Inf spikes mixed in
        let mut speech = synth_tone_or_speech(640, 0.15);
        speech[10] = f32::INFINITY;
        speech[20] = f32::NEG_INFINITY;
        for _ in 0..10 {
            let _ = chunker.push(&speech, f32::NAN, 16_000, 1);
        }
        assert!(chunker.is_capturing());
        let drained = chunker
            .drain_remaining(16_000, 1)
            .expect("should drain valid speech");
        assert!(drained.iter().all(|s| s.is_finite() && *s >= -1.0 && *s <= 1.0));
    }

    #[test]
    fn chunker_splits_on_embedded_micro_pause_instead_of_mid_word() {
        // 10s rolling cap, 16kHz mono. Feed 9.2s loud speech -> 150ms quiet micro-pause -> 0.8s loud speech.
        // Total = 10.15s. Split MUST land at the micro-pause (~9.2-9.35s), NOT at 10.15s!
        let mut chunker = RecordAudioChunker::new(0.01, 10);
        let sr = 16_000usize;
        let step = 800usize; // 50ms chunks

        // 0..9.2s loud speech (184 frames of 50ms)
        let loud = synth_tone_or_speech(step, 0.25);
        let loud_rms = compute_rms(&loud);
        let quiet = vec![0.001f32; step]; // quiet micro-pause (3 frames = 150ms, shorter than 11-frame SpeechEnd)
        let quiet_rms = compute_rms(&quiet);

        let mut emitted = None;
        for i in 0..210 {
            let (buf, rms) = if (184..187).contains(&i) {
                (&quiet, quiet_rms)
            } else {
                (&loud, loud_rms)
            };
            if let Some(seg) = chunker.push(buf, rms, sr as u32, 1) {
                emitted = Some(seg);
                break;
            }
        }
        let seg = emitted.expect("should emit rolling chunk at ~10s");
        // Verify split happened near the micro-pause (around 9.2s–9.4s), strictly shorter than 10.0s!
        let seg_secs = seg.len() as f32 / sr as f32;
        assert!(
            (8.9..=9.6).contains(&seg_secs),
            "expected pause-seeking split near 9.2-9.35s micro-pause, got {seg_secs:.3}s"
        );
        // Verify post-pause speech + 0.85s overlap were retained in speech_buf (zero lost samples!)
        let expected_post_pause_plus_overlap = (sr * 850) / 1000 + (sr * 500) / 1000;
        assert!(
            chunker.active_samples() >= expected_post_pause_plus_overlap,
            "expected overlap + post-pause tail retained, got {} samples",
            chunker.active_samples()
        );
    }

    #[test]
    fn chunker_60s_continuous_speech_has_zero_dropped_samples_and_bounded_chunks() {
        let mut chunker = RecordAudioChunker::new(0.01, 10);
        let sr = 16_000u32;
        let step = 640usize; // 40ms
        let frame = synth_tone_or_speech(step, 0.20);
        let rms = compute_rms(&frame);

        let mut chunks = Vec::new();
        // 60s = 1500 frames of 40ms
        for _ in 0..1500 {
            if let Some(seg) = chunker.push(&frame, rms, sr, 1) {
                chunks.push(seg);
            }
        }
        if let Some(tail) = chunker.drain_remaining(sr, 1) {
            chunks.push(tail);
        }
        assert!(
            chunks.len() >= 6 && chunks.len() <= 8,
            "expected ~6-7 rolling chunks across 60s, got {}",
            chunks.len()
        );
        for c in &chunks {
            assert!(
                c.len() <= (sr as usize) * 10 + step,
                "chunk exceeded max length: {}",
                c.len()
            );
        }
        // Drain again is idempotent
        assert!(chunker.drain_remaining(sr, 1).is_none());
    }

    #[test]
    fn chunker_rejects_short_clicks_and_preserves_rapid_staccato_utterances() {
        let mut chunker = RecordAudioChunker::new(0.02, 10);
        let sr = 16_000u32;
        let click = vec![0.15f32; 640]; // 40ms
        let silence = vec![0.0f32; 640];

        // 2-frame (80ms) click + silence -> below 300ms minimum -> rejected
        let mut emitted = Vec::new();
        for _ in 0..2 {
            if let Some(s) = chunker.push(&click, 0.15, sr, 1) {
                emitted.push(s);
            }
        }
        for _ in 0..12 {
            if let Some(s) = chunker.push(&silence, 0.0, sr, 1) {
                emitted.push(s);
            }
        }
        assert!(emitted.is_empty(), "short click should be rejected");

        // 3 rapid staccato 400ms words separated by 500ms pauses -> all 3 emitted cleanly
        let word = synth_tone_or_speech(640, 0.2);
        let word_rms = compute_rms(&word);
        for _ in 0..3 {
            for _ in 0..10 {
                if let Some(s) = chunker.push(&word, word_rms, sr, 1) {
                    emitted.push(s);
                }
            }
            for _ in 0..13 {
                if let Some(s) = chunker.push(&silence, 0.0, sr, 1) {
                    emitted.push(s);
                }
            }
        }
        assert_eq!(emitted.len(), 3, "all 3 staccato utterances must flush");
    }

    #[test]
    fn echo_deduplicator_suppresses_speaker_bleed_but_keeps_real_interruptions() {
        let mut dedup = EchoDeduplicator::default();
        dedup.record_system_utterance(
            "We migrated the Postgres cluster to us-east last Tuesday.",
            10_000,
        );

        // 1. Exact echo 120ms later -> suppressed
        assert!(dedup.is_mic_echo(
            "We migrated the Postgres cluster to us-east last Tuesday.",
            10_120,
            true
        ));

        // 2. Partial/slightly-noisy acoustic echo 900ms later -> suppressed
        assert!(dedup.is_mic_echo("migrated the postgres cluster to us east", 10_900, true));

        // 3. Genuine fast user interruption during remote speech -> PRESERVED!
        assert!(!dedup.is_mic_echo(
            "Wait, what happened to replication latency?",
            10_400,
            true
        ));

        // 4. Genuine short user reply ("Yes") when remote didn't say "Yes" -> PRESERVED!
        assert!(!dedup.is_mic_echo("Yes", 10_500, true));

        // 5. Same words spoken by user AFTER 3s window expires (e.g. quoting them) -> PRESERVED!
        assert!(!dedup.is_mic_echo(
            "We migrated the Postgres cluster to us-east",
            13_500,
            false
        ));
    }

    #[test]
    fn echo_deduplicator_catches_echo_spanning_two_system_chunks() {
        let mut dedup = EchoDeduplicator::default();
        dedup.record_system_utterance("Can you walk me through", 20_000);
        dedup.record_system_utterance("the caching architecture you built?", 21_200);

        assert!(dedup.is_mic_echo(
            "walk me through the caching architecture you built",
            21_500,
            true
        ));
    }

    #[test]
    fn dynamic_mic_vad_ducking_scales_gently_and_stays_bounded() {
        let base = 0.025;
        assert_eq!(effective_mic_vad_threshold(base, 0.005), base);
        let mid = effective_mic_vad_threshold(base, 0.06);
        assert!(mid > base && mid < 0.06, "got {mid}");
        let loud = effective_mic_vad_threshold(base, 0.90);
        assert!(loud <= (base * 2.5).min(0.12) + 1e-6);
    }

    #[test]
    fn stream_recovery_policy_backs_off_exhausts_and_resets_after_stable_run() {
        let mut pol = StreamRecoveryPolicy::new(4, 500, 3_000, 30_000);

        assert_eq!(
            pol.on_unexpected_drop(1_000),
            RecoveryAction::RetryAfter {
                delay_ms: 500,
                attempt: 1,
                max_attempts: 4
            }
        );
        assert_eq!(
            pol.on_unexpected_drop(2_000),
            RecoveryAction::RetryAfter {
                delay_ms: 1_000,
                attempt: 2,
                max_attempts: 4
            }
        );
        assert_eq!(
            pol.on_unexpected_drop(4_000),
            RecoveryAction::RetryAfter {
                delay_ms: 2_000,
                attempt: 3,
                max_attempts: 4
            }
        );
        // Capped at max_backoff_ms (3_000)
        assert_eq!(
            pol.on_unexpected_drop(7_000),
            RecoveryAction::RetryAfter {
                delay_ms: 3_000,
                attempt: 4,
                max_attempts: 4
            }
        );
        // Exhausted on 5th consecutive drop
        assert_eq!(
            pol.on_unexpected_drop(11_000),
            RecoveryAction::Exhausted { attempts: 4 }
        );

        // Simulate recovery + 30s healthy run -> fresh retry budget
        pol.on_recovered(12_000);
        pol.on_healthy_tick(30_000);
        assert_eq!(pol.attempts(), 4);
        pol.on_healthy_tick(42_000);
        assert_eq!(pol.attempts(), 0);
        assert_eq!(
            pol.on_unexpected_drop(45_000),
            RecoveryAction::RetryAfter {
                delay_ms: 500,
                attempt: 1,
                max_attempts: 4
            }
        );
    }

    #[test]
    fn call_session_tracker_drains_final_sentence_without_auto_copilot_or_mode_leak() {
        let mut tracker = CallSessionTracker::new();
        assert_eq!(tracker.state(), CallSessionState::Idle);
        assert_eq!(tracker.evaluate_segment(1), SegmentDisposition::Drop);

        let s1 = tracker.begin_session();
        assert_eq!(
            tracker.evaluate_segment(s1),
            SegmentDisposition::Accept {
                allow_auto_copilot: true
            }
        );

        // User stops Record Mode -> transitions to Draining(s1)
        assert_eq!(tracker.begin_drain(), Some(s1));
        assert_eq!(
            tracker.evaluate_segment(s1),
            SegmentDisposition::Accept {
                allow_auto_copilot: false
            }
        );
        assert!(CallSessionTracker::is_record_owned_mic_segment(Some(s1)));
        assert!(!CallSessionTracker::is_record_owned_mic_segment(None));

        // If user quickly restarts Record Mode (s2) before s1 finishes draining, stale s1 drops
        // and finish_drain(s1) does NOT clobber Active(s2).
        let s2 = tracker.begin_session();
        assert_ne!(s1, s2);
        assert_eq!(tracker.evaluate_segment(s1), SegmentDisposition::Drop);
        tracker.finish_drain(s1);
        assert_eq!(tracker.state(), CallSessionState::Active(s2));

        // Clean drain of s2 -> Idle
        tracker.begin_drain();
        tracker.finish_drain(s2);
        assert_eq!(tracker.state(), CallSessionState::Idle);
        assert_eq!(tracker.evaluate_segment(s2), SegmentDisposition::Drop);
    }

    #[test]
    fn unified_record_noise_filter_blocks_hallucinations_and_keeps_short_real_replies() {
        for noise in [
            "",
            "   ",
            ".",
            "♪",
            "♪ ♪",
            "[BLANK_AUDIO]",
            "(silence)",
            "[Music]",
            "Thank you.",
            "Thanks for watching.",
            "you",
            "um",
        ] {
            assert!(is_record_stt_noise(noise), "expected noise: {noise:?}");
        }

        for speech in ["Yes", "No", "Ok", "Let's deploy it.", "♪ Hey there everyone listening"] {
            assert!(!is_record_stt_noise(speech), "expected speech: {speech:?}");
        }
    }

    #[test]
    fn call_interim_stabilizer_locks_prefix_blocks_collapse_and_resets_per_epoch() {
        let mut stab = CallInterimStabilizer::new();

        // Pass 1..3: growing caption promotes agreed prefix into confirmed words
        assert_eq!(
            stab.update(10, "So local"),
            Some("So local".to_string())
        );
        assert_eq!(
            stab.update(10, "So local SPMD types are"),
            Some("So local SPMD types are".to_string())
        );
        assert_eq!(
            stab.update(10, "So local SPMD types are like trying to analyze"),
            Some("So local SPMD types are like trying to analyze".to_string())
        );

        // Pass 4: sudden mid-syllable Whisper collapse (9 words -> 2 words) is ignored!
        assert_eq!(stab.update(10, "trying to"), None);

        // Pass 5: earlier confirmed word mutates ("So local" -> "And local") while new tail grows
        // -> tail-anchor keeps confirmed prefix locked and appends new words without flickering!
        let next = stab
            .update(
                10,
                "And local SPMD types are like trying to analyze a property",
            )
            .expect("should emit forward growth");
        assert!(
            next.starts_with("So local SPMD"),
            "confirmed prefix must stay locked, got: {next}"
        );
        assert!(
            next.ends_with("analyze a property"),
            "new tail must append cleanly, got: {next}"
        );

        // Identical pass emits None (no redundant UI re-render)
        assert_eq!(
            stab.update(
                10,
                "And local SPMD types are like trying to analyze a property",
            ),
            None
        );

        // New speech epoch starts fresh cleanly
        assert_eq!(
            stab.update(11, "Next sentence"),
            Some("Next sentence".to_string())
        );

        // Explicit reset clears state
        stab.reset();
        assert_eq!(
            stab.update(11, "Fresh after reset"),
            Some("Fresh after reset".to_string())
        );
    }

    #[test]
    fn effective_mic_vad_threshold_guards_nan_and_inf() {
        let from_nan = effective_mic_vad_threshold(f32::NAN, 0.05);
        assert!(from_nan.is_finite() && (0.0005..=0.25).contains(&from_nan));
        let from_inf = effective_mic_vad_threshold(f32::INFINITY, f32::NAN);
        assert!(from_inf.is_finite() && (0.0005..=0.25).contains(&from_inf));
    }

    #[test]
    fn effective_mic_vad_threshold_preserves_low_gain_adaptive_floor_while_ducking_speaker_bleed() {
        // Low-gain USB/condenser adaptive threshold (0.0010) must NOT be clamped up to 0.0020
        // when no system audio is playing — otherwise soft 1.0–1.9 mV opening syllables drop.
        assert!((effective_mic_vad_threshold(0.0010, 0.0) - 0.0010).abs() < 1e-6);
        assert!((effective_mic_vad_threshold(0.0006, 0.010) - 0.0006).abs() < 1e-6);
        // Ultra-tiny/zero inputs stay safely floored at 0.0005.
        assert!((effective_mic_vad_threshold(0.0001, 0.0) - 0.0005).abs() < 1e-6);
        // Active speaker playback (> 0.012) scales proportionally to `base` and stays capped at
        // 1.45x so low-gain user speech (~0.0034 RMS over a 0.0020 adaptive floor) still triggers
        // reliably during overlapping remote speech instead of slamming into a 2.5x wall.
        let low_gain_mid = effective_mic_vad_threshold(0.0020, 0.05);
        assert!(
            low_gain_mid > 0.0020 && low_gain_mid < 0.0026,
            "expected gentle proportional ducking for low-gain mic, got {low_gain_mid}"
        );
        let low_gain_loud = effective_mic_vad_threshold(0.0020, 0.20);
        assert!(
            (low_gain_loud - 0.0029).abs() < 1e-5 && low_gain_loud < 0.0034,
            "loud remote speech must remain below typical low-gain user speech (0.0034), got {low_gain_loud}"
        );
    }

    #[test]
    fn chunker_preserves_trailing_silence_preroll_across_speech_end_without_leaking_prior_speech() {
        let mut chunker = RecordAudioChunker::with_timing(0.02, 4, 2, 11, 750, 750, 300, 1500);
        let sr = 16_000u32;
        let stale_marker = vec![0.11f32; 640];
        let utt1_loud = vec![0.50f32; 640];
        let quiet = vec![0.001f32; 640]; // 40ms frames
        let utt2_loud = vec![0.25f32; 640];

        // Seed pre-utterance #1 preroll with stale marker, then capture utterance #1.
        for _ in 0..4 {
            assert!(chunker.push(&stale_marker, 0.005, sr, 1).is_none());
        }
        for _ in 0..6 {
            assert!(chunker.push(&utt1_loud, 0.50, sr, 1).is_none());
        }
        assert!(chunker.is_capturing());

        // End utterance #1 with 11 silent 40ms frames (440ms of clean ambient silence).
        let mut emitted = None;
        for _ in 0..15 {
            if let Some(seg) = chunker.push(&quiet, 0.001, sr, 1) {
                emitted = Some(seg);
                break;
            }
        }
        assert!(emitted.is_some());
        assert!(!chunker.is_capturing());

        // Immediately start utterance #2 on the very next 40ms frame:
        // must carry the 440ms (11 * 640 = 7,040 samples) of clean trailing silence as leading
        // preroll, and must NEVER leak stale_marker (0.11) or utt1_loud (0.50).
        assert!(chunker.push(&utt2_loud, 0.25, sr, 1).is_none());
        assert!(chunker.push(&utt2_loud, 0.25, sr, 1).is_none());
        assert!(chunker.is_capturing());
        let snap = chunker.snapshot_speech();
        assert_eq!(
            snap.len(),
            11 * 640 + 2 * 640,
            "utterance #2 should keep 440ms trailing silence preroll + 80ms onset"
        );
        assert!(
            snap[..11 * 640].iter().all(|&s| (s - 0.001).abs() < 1e-6),
            "leading preroll must be clean post-utterance silence"
        );
        assert!(
            snap[11 * 640..].iter().all(|&s| (s - 0.25).abs() < 1e-6),
            "voiced onset must follow cleanly after silence preroll"
        );
        assert!(snap.iter().all(|&s| (s - 0.11).abs() > 0.05 && (s - 0.50).abs() > 0.1));
    }

    #[test]
    fn chunker_does_not_emit_duplicate_overlap_chunk_when_speech_stops_at_split() {
        let mut chunker = RecordAudioChunker::new(0.01, 4);
        let sr = 16_000u32;
        let step = 800usize; // 50ms
        let loud = synth_tone_or_speech(step, 0.25);
        let loud_rms = compute_rms(&loud);
        let silent = vec![0.0f32; step];

        // Speak continuously until the first rolling split fires cleanly at end of buffer.
        let mut split_emitted = false;
        for _ in 0..100 {
            if chunker.push(&loud, loud_rms, sr, 1).is_some() {
                split_emitted = true;
                break;
            }
        }
        assert!(split_emitted, "rolling split should fire at 4s cap");

        // Immediately stop speaking (feed pure silence through SpeechEnd).
        // Because zero new post-split voiced samples arrived, NO duplicate overlap-only chunk may fire.
        for _ in 0..30 {
            assert!(
                chunker.push(&silent, 0.0, sr, 1).is_none(),
                "pure post-split silence must not emit a duplicate overlap-only chunk"
            );
        }
    }
}
