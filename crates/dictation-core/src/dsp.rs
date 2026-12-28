/// Replaces `NaN`/`±Inf` with `0.0` and clamps finite PCM samples to `[-1.0, 1.0]`.
#[inline]
pub fn sanitize_sample(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Sanitizes an entire PCM slice in place (no NaNs/Infs, clamped to `[-1.0, 1.0]`).
pub fn sanitize_pcm_in_place(pcm: &mut [f32]) {
    for s in pcm.iter_mut() {
        *s = sanitize_sample(*s);
    }
}

/// Stateful 1st-order high-pass filter (~100 Hz cutoff at 16 kHz) that removes DC offset,
/// laptop fan hum, AC rumble, and desk thumps while leaving human speech (300–4000 Hz) intact.
#[derive(Debug, Default, Clone, Copy)]
pub struct HighPass16k {
    prev_x: f32,
    prev_y: f32,
    initialized: bool,
}

impl HighPass16k {
    const ALPHA: f32 = 0.962;

    pub fn reset(&mut self) {
        self.prev_x = 0.0;
        self.prev_y = 0.0;
        self.initialized = false;
    }

    pub fn process_in_place(&mut self, pcm: &mut [f32]) {
        if pcm.is_empty() {
            return;
        }
        if !self.initialized {
            let first = if pcm[0].is_finite() { pcm[0] } else { 0.0 };
            self.prev_x = first;
            self.prev_y = 0.0;
            self.initialized = true;
        }
        let mut prev_x = if self.prev_x.is_finite() {
            self.prev_x
        } else {
            0.0
        };
        let mut prev_y = if self.prev_y.is_finite() {
            self.prev_y
        } else {
            0.0
        };
        for s in pcm.iter_mut() {
            let x = if s.is_finite() { *s } else { 0.0 };
            let y = Self::ALPHA * (prev_y + x - prev_x);
            let y = if y.is_finite() { y } else { 0.0 };
            prev_x = x;
            prev_y = y;
            *s = y;
        }
        self.prev_x = prev_x;
        self.prev_y = prev_y;
    }
}

#[inline]
pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = if s.is_finite() { s as f64 } else { 0.0 };
            v * v
        })
        .sum();
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    if rms.is_finite() {
        rms.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Streaming per-microphone noise-floor and speech-level tracker.
///
/// Tracks the active microphone's ambient room floor and close-mic speech loudness across
/// consecutive snapshots so short all-speech windows never misestimate the noise floor and
/// AGC gain stays smooth across 40 ms live polls. Call [`MicLevelTracker::reset`] whenever
/// the input device changes or a microphone stream reopens.
#[derive(Debug, Default, Clone)]
pub struct MicLevelTracker {
    noise_floor_rms: Option<f32>,
    speech_rms: Option<f32>,
    standby_high_streak: u8,
    floor_high_streak: u8,
}

impl MicLevelTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.noise_floor_rms = None;
        self.speech_rms = None;
        self.standby_high_streak = 0;
        self.floor_high_streak = 0;
    }

    pub fn noise_floor_rms(&self) -> Option<f32> {
        self.noise_floor_rms
    }

    pub fn speech_rms(&self) -> Option<f32> {
        self.speech_rms
    }

    /// Observes a single 40 ms standby audio frame RMS (post-HPF) to track the active
    /// microphone's ambient room noise floor without letting speech spikes pull it upward.
    pub fn observe_standby_frame(&mut self, frame_rms: f32) -> f32 {
        let clamped = if frame_rms.is_finite() {
            frame_rms.clamp(0.00005, 0.2)
        } else {
            return self.noise_floor_rms.unwrap_or(0.001);
        };
        match self.noise_floor_rms {
            None => {
                self.noise_floor_rms = Some(clamped);
                self.standby_high_streak = 0;
                clamped
            }
            Some(prev) => {
                // Fast downward adaptation when the room gets quieter; very slow upward drift
                // for mild ambient hum changes. Ignore transient >2.2x speech spikes, but if the
                // elevated floor persists for >=25 consecutive idle frames (~1.0s, e.g. AC/fan
                // turns on or mic unmutes from digital silence), recover upward smoothly instead
                // of ratcheting permanently at the old floor.
                let next = if clamped < prev {
                    self.standby_high_streak = 0;
                    prev + 0.30 * (clamped - prev)
                } else if clamped <= prev * 2.2 {
                    self.standby_high_streak = 0;
                    prev + 0.02 * (clamped - prev)
                } else {
                    self.standby_high_streak = self.standby_high_streak.saturating_add(1);
                    if self.standby_high_streak >= 25 {
                        prev + 0.05 * (clamped - prev)
                    } else {
                        prev
                    }
                };
                self.noise_floor_rms = Some(next);
                next
            }
        }
    }

    /// Computes an effective standby VAD wake threshold adapted to the active microphone's
    /// observed ambient room noise floor.
    ///
    /// Low-gain USB/XLR mics (e.g. Fifine at ~0.0011 room floor and ~0.0058–0.017 speech RMS)
    /// never reach a fixed `0.025` raw threshold; adapting relative to the room floor wakes
    /// hands-free Always-On dictation on the first syllable while keeping room noise below the
    /// gate and respecting strict (`> 0.035`) noisy-room slider settings.
    pub fn adaptive_vad_threshold(&self, base_threshold: f32) -> f32 {
        let base_in = if base_threshold.is_finite() {
            base_threshold
        } else {
            0.025
        };
        let base = base_in.clamp(0.002, 0.25);
        if base > 0.035 {
            return base;
        }
        let Some(floor) = self.noise_floor_rms else {
            return base;
        };
        let snr_mult = (2.4 + ((base - 0.010).max(0.0) / 0.025) * 1.2).clamp(2.4, 3.8);
        (floor * snr_mult).clamp(0.0010, base)
    }

    fn observe_floor(&mut self, measured_floor: f32) -> f32 {
        let clamped = if measured_floor.is_finite() {
            measured_floor.clamp(0.00003, 0.2)
        } else {
            return self.noise_floor_rms.unwrap_or(0.001);
        };
        match self.noise_floor_rms {
            None => {
                self.noise_floor_rms = Some(clamped);
                self.floor_high_streak = 0;
                clamped
            }
            Some(prev) => {
                // Fast downward adaptation when the room gets quieter; very slow upward drift
                // so speech-heavy windows never pull the noise floor estimate up into speech.
                // Because `observe_floor` only receives closed (non-speech) frame medians,
                // >=2 consecutive observations above 2.5x indicate a genuine room-floor shift
                // (e.g. mic unmuted from digital 0 or fan started) and recover upward gently.
                let next = if clamped < prev {
                    self.floor_high_streak = 0;
                    prev + 0.25 * (clamped - prev)
                } else if clamped <= prev * 2.5 {
                    self.floor_high_streak = 0;
                    prev + 0.04 * (clamped - prev)
                } else {
                    self.floor_high_streak = self.floor_high_streak.saturating_add(1);
                    if self.floor_high_streak >= 2 {
                        prev + 0.12 * (clamped - prev)
                    } else {
                        prev
                    }
                };
                self.noise_floor_rms = Some(next);
                next
            }
        }
    }

    fn observe_speech(&mut self, measured_speech_rms: f32) -> f32 {
        let clamped = if measured_speech_rms.is_finite() {
            measured_speech_rms.clamp(0.0005, 0.5)
        } else {
            return self.speech_rms.unwrap_or(0.03);
        };
        match self.speech_rms {
            None => {
                self.speech_rms = Some(clamped);
                clamped
            }
            Some(prev) => {
                let next = prev * 0.65 + clamped * 0.35;
                self.speech_rms = Some(next);
                next
            }
        }
    }
}

#[inline]
fn frame_rms_and_peak(samples: &[f32]) -> (f32, f32) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in samples {
        let v = if s.is_finite() { s } else { 0.0 };
        let a = v.abs();
        if a > peak {
            peak = a;
        }
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    let rms = if rms.is_finite() {
        rms.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (rms, peak)
}

#[inline]
fn soft_limit_sample(x: f32) -> f32 {
    const KNEE: f32 = 0.85;
    let abs = x.abs();
    if abs <= KNEE {
        x
    } else {
        let excess = (abs - KNEE) / (1.0 - KNEE);
        x.signum() * (KNEE + (1.0 - KNEE) * excess.tanh())
    }
}

const DSP_FRAME_SAMPLES: usize = 320; // 20ms @ 16kHz

/// Pre-filtered snapshot produced by [`StreamingHpfWindowCache`] so the audio capture actor only
/// pays O(delta) HPF + frame-RMS work while the caller's blocking worker finishes the fused
/// noise-gate + speech-AGC pass off the capture thread.
#[derive(Debug, Clone)]
pub struct CachedHpfSnapshot {
    pub hpf_pcm: Vec<f32>,
    pub frame_rms: Vec<f32>,
    pub frame_peak: Vec<f32>,
}

/// Incremental per-window high-pass filter and 20 ms frame-statistics cache for live dictation.
///
/// Keyed by monotonic `window_start`, it runs [`HighPass16k`] and per-20ms-frame RMS/peak ONLY
/// on newly appended delta samples (~40–240 ms) instead of re-filtering the entire 4–16 s active
/// window on every live poll. Produces output mathematically equivalent to calling
/// [`process_mic_pcm_with_tracker`] from scratch on the same window.
#[derive(Debug, Default, Clone)]
pub struct StreamingHpfWindowCache {
    window_start: Option<usize>,
    hpf: HighPass16k,
    hpf_pcm: Vec<f32>,
    full_frame_rms: Vec<f32>,
    full_frame_peak: Vec<f32>,
}

impl StreamingHpfWindowCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.window_start = None;
        self.hpf.reset();
        self.hpf_pcm.clear();
        self.full_frame_rms.clear();
        self.full_frame_peak.clear();
    }

    pub fn window_start(&self) -> Option<usize> {
        self.window_start
    }

    pub fn len(&self) -> usize {
        self.hpf_pcm.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hpf_pcm.is_empty()
    }

    /// Updates the cache incrementally for `(window_start, raw_slice)` and returns a cloned
    /// [`CachedHpfSnapshot`] ready for [`finish_process_mic_pcm_from_hpf`].
    ///
    /// If `window_start` matches the cached window and `raw_slice.len() >= self.len()`, ONLY the
    /// newly appended tail `raw_slice[self.len()..]` is high-pass filtered and measured.
    pub fn prepare_snapshot(
        &mut self,
        window_start: usize,
        raw_slice: &[f32],
    ) -> CachedHpfSnapshot {
        let same_window =
            self.window_start == Some(window_start) && raw_slice.len() >= self.hpf_pcm.len();
        if !same_window {
            self.window_start = Some(window_start);
            self.hpf.reset();
            self.hpf_pcm.clear();
            self.full_frame_rms.clear();
            self.full_frame_peak.clear();
        }

        let prev_len = self.hpf_pcm.len();
        if raw_slice.len() > prev_len {
            self.hpf_pcm.extend_from_slice(&raw_slice[prev_len..]);
            self.hpf.process_in_place(&mut self.hpf_pcm[prev_len..]);
            let full_frames = self.hpf_pcm.len() / DSP_FRAME_SAMPLES;
            while self.full_frame_rms.len() < full_frames {
                let idx = self.full_frame_rms.len();
                let start = idx * DSP_FRAME_SAMPLES;
                let (rms, peak) =
                    frame_rms_and_peak(&self.hpf_pcm[start..start + DSP_FRAME_SAMPLES]);
                self.full_frame_rms.push(rms);
                self.full_frame_peak.push(peak);
            }
        }

        let mut frame_rms = self.full_frame_rms.clone();
        let mut frame_peak = self.full_frame_peak.clone();
        let full_samples = self.full_frame_rms.len() * DSP_FRAME_SAMPLES;
        if full_samples < self.hpf_pcm.len() {
            let (rms, peak) = frame_rms_and_peak(&self.hpf_pcm[full_samples..]);
            frame_rms.push(rms);
            frame_peak.push(peak);
        }

        CachedHpfSnapshot {
            hpf_pcm: self.hpf_pcm.clone(),
            frame_rms,
            frame_peak,
        }
    }
}

/// Conditions 16 kHz mono microphone PCM before Whisper / live dictation:
/// 1. 100 Hz high-pass filter removes DC offset, laptop fan hum, AC rumble, and desk thumps.
/// 2. Continuous SNR-relative 20 ms soft noise gate with 240 ms pre-roll & 320 ms post-roll
///    hangover keeps close-mic consonant attacks and soft word endings intact while ducking
///    room noise, isolated clicks, and distant background chatter.
/// 3. Continuous RMS-targeted speech AGC with hard silence-floor (`<= 0.00045` RMS) and peak
///    headroom (`<= 0.45`) bounds normalizes both low-gain USB/XLR mics and hotter built-in mics
///    to a consistent Whisper-ready level without amplifying pure background noise.
pub fn process_mic_pcm(pcm: &mut [f32], vad_threshold: f32) {
    process_mic_pcm_with_tracker(pcm, vad_threshold, None);
}

/// Same as [`process_mic_pcm`], optionally carrying a persistent [`MicLevelTracker`] across
/// streaming audio snapshots for smoother AGC and accurate noise-floor estimation on short
/// all-speech chunks.
pub fn process_mic_pcm_with_tracker(
    pcm: &mut [f32],
    vad_threshold: f32,
    tracker: Option<&mut MicLevelTracker>,
) {
    if pcm.is_empty() {
        return;
    }

    // 1. Strip sub-100 Hz rumble and DC offset, fused with per-20ms frame RMS & peak computation
    //    so we only traverse the full audio buffer once instead of multiple times.
    let num_frames = pcm.len().div_ceil(DSP_FRAME_SAMPLES);
    let mut frame_rms = Vec::with_capacity(num_frames);
    let mut frame_peak = Vec::with_capacity(num_frames);
    let mut hpf = HighPass16k::default();
    for chunk in pcm.chunks_mut(DSP_FRAME_SAMPLES) {
        hpf.process_in_place(chunk);
        let (rms, peak) = frame_rms_and_peak(chunk);
        frame_rms.push(rms);
        frame_peak.push(peak);
    }

    finish_process_mic_pcm_from_hpf(pcm, &frame_rms, &frame_peak, vad_threshold, tracker);
}

/// Finishes mic PCM conditioning (steps 2 & 3: SNR-relative soft noise gate + speech AGC with
/// soft-knee limiter) from already high-pass-filtered PCM and per-20ms-frame RMS/peak vectors.
///
/// Fuses the noise-gate multiply and speech-AGC boost into a single pass over `pcm`, using
/// branchless steady-frame scaling on the >99% of frames outside 10 ms gate ramps.
pub fn finish_process_mic_pcm_from_hpf(
    pcm: &mut [f32],
    frame_rms: &[f32],
    frame_peak: &[f32],
    vad_threshold: f32,
    mut tracker: Option<&mut MicLevelTracker>,
) {
    if pcm.is_empty() {
        return;
    }
    let vad_threshold = if vad_threshold.is_finite() {
        vad_threshold
    } else {
        0.025
    };

    // 2. Soft 20ms-frame noise gate with 240ms pre-roll & 320ms post-roll hangover.
    //    560ms combined bridge keeps natural inter-word pauses (e.g. 450ms between words)
    //    100% intact so Whisper never hears unnatural digital cuts mid-sentence, while
    //    attenuating pure background noise and multi-second idle pauses cleanly.
    const FRAME_SAMPLES: usize = DSP_FRAME_SAMPLES; // 20ms @ 16kHz
    const PRE_HANGOVER_FRAMES: usize = 12; // 240ms pre-roll preserves consonant attacks
    const POST_HANGOVER_FRAMES: usize = 16; // 320ms post-roll preserves trailing words & inter-word cadence
    const CLOSED_GAIN_NO_SPEECH: f32 = 0.10; // ~-20 dB when entire clip is background noise
    const CLOSED_GAIN_IDLE_PAUSE: f32 = 0.18; // ~-15 dB gentle ducking on long pauses between utterances
    const RAMP_SAMPLES: f32 = 160.0; // 10ms smooth gain transition to prevent clicks
    const MIN_SNR_GATE_RMS: f32 = 0.0008; // ~-62 dBFS floor so ultra-quiet mics stay open on soft tails

    let base_gate_rms = (vad_threshold.clamp(0.005, 0.4) * 0.42).clamp(0.004, 0.080);
    let num_frames = pcm.len().div_ceil(FRAME_SAMPLES);
    debug_assert_eq!(frame_rms.len(), num_frames);
    debug_assert_eq!(frame_peak.len(), num_frames);

    // Estimate ambient room floor (20th percentile of clip frames, stabilized by the streaming
    // tracker when available so short all-speech snapshots reuse the known room floor).
    let clip_floor = if num_frames >= 10 {
        let mut sorted = frame_rms.to_vec();
        let p20_idx = num_frames / 5;
        let (_, nth, _) = sorted.select_nth_unstable_by(p20_idx, |a, b| a.total_cmp(b));
        Some(*nth)
    } else {
        None
    };
    let tracked_floor = tracker.as_deref().and_then(|t| t.noise_floor_rms);
    let gate_floor = match (clip_floor, tracked_floor) {
        (Some(cf), Some(tf)) => {
            if cf > tf * 2.5 {
                Some(tf)
            } else {
                Some(cf.min(tf))
            }
        }
        (Some(cf), None) => Some(cf),
        (None, Some(tf)) => Some(tf),
        (None, None) => None,
    };

    // Continuous SNR-relative gate threshold:
    // - In quiet/normal sensitivity (`vad_threshold <= 0.035`), map `vad_threshold` smoothly to
    //   an SNR multiplier (2.8x at 0.015 -> 3.5x at 0.025 -> 4.2x at 0.035) above the room noise
    //   floor, capped at `base_gate_rms`. Clean low-gain mics (Fifine, SM7B, headset) stay open
    //   down to -62 dBFS while steady room hum or distant noise stays below `floor * snr_mult`.
    // - In strict noisy-room mode (`vad_threshold > 0.035`), enforce full `base_gate_rms` so
    //   louder background chatter stays rejected.
    let gate_rms = if vad_threshold <= 0.035 {
        if let Some(floor) = gate_floor {
            let snr_mult = (2.8 + ((vad_threshold - 0.015).max(0.0) / 0.020) * 1.4).clamp(2.8, 4.2);
            let snr_gate = (floor * snr_mult).max(MIN_SNR_GATE_RMS);
            base_gate_rms.min(snr_gate)
        } else {
            base_gate_rms
        }
    } else {
        base_gate_rms
    };

    // Require >= 2 consecutive 20ms frames (40ms) above `gate_rms` (or 1 strong frame >= 2.2x)
    // so isolated 20ms keyboard clicks / mouse clicks don't open the gate.
    // Track `open_until` watermark so consecutive active frames only write newly opened slots.
    let mut open = vec![false; num_frames];
    let mut any_open = false;
    let mut run = 0usize;
    let mut open_until = 0usize;
    for (i, &rms) in frame_rms.iter().enumerate() {
        if rms >= gate_rms {
            run += 1;
            if run >= 2 || rms >= gate_rms * 2.2 {
                any_open = true;
                let run_start = i.saturating_sub(if run == 2 { 1 } else { 0 });
                let start = run_start.saturating_sub(PRE_HANGOVER_FRAMES).max(open_until);
                let end = (i + POST_HANGOVER_FRAMES + 1).min(num_frames);
                if start < end {
                    open[start..end].fill(true);
                }
                if end > open_until {
                    open_until = end;
                }
            }
        } else {
            run = 0;
        }
    }

    let closed_gain = if any_open {
        CLOSED_GAIN_IDLE_PAUSE
    } else {
        CLOSED_GAIN_NO_SPEECH
    };
    let step = (1.0 - closed_gain) / RAMP_SAMPLES;

    // Collect open/closed frame stats in O(num_frames) BEFORE mutating PCM so gate + AGC fuse
    // into a single pass over the audio buffer. Because `RAMP_SAMPLES = 160` <= `FRAME_SAMPLES = 320`,
    // every gain ramp finishes within the first half of a transition frame, so `gain == target`
    // across all samples of every non-transition frame.
    let mut open_peak = 0.0f32;
    let mut open_max_rms = 0.0f32;
    let mut speech_frame_rms_vals: Vec<f32> =
        Vec::with_capacity(if any_open { num_frames } else { 0 });
    let mut open_frame_peaks: Vec<f32> =
        Vec::with_capacity(if any_open { num_frames } else { 0 });
    let mut closed_frame_rms_vals: Vec<f32> = Vec::with_capacity(num_frames);
    for idx in 0..num_frames {
        let rms = frame_rms[idx];
        if open[idx] {
            if rms > open_max_rms {
                open_max_rms = rms;
            }
            if rms >= gate_rms {
                speech_frame_rms_vals.push(rms);
            }
            let is_opening_ramp = idx > 0 && !open[idx - 1];
            let effective_frame_peak = if !is_opening_ramp {
                frame_peak[idx]
            } else {
                // Exact ramp-attenuated peak on the rare closed->open transition frame.
                let start = idx * FRAME_SAMPLES;
                let end = (start + FRAME_SAMPLES).min(pcm.len());
                let mut g = closed_gain;
                let mut ramp_peak = 0.0f32;
                for &s in &pcm[start..end] {
                    g = (g + step).min(1.0);
                    let a = (s * g).abs();
                    if a > ramp_peak {
                        ramp_peak = a;
                    }
                }
                ramp_peak
            };
            if effective_frame_peak > open_peak {
                open_peak = effective_frame_peak;
            }
            open_frame_peaks.push(effective_frame_peak);
        } else {
            closed_frame_rms_vals.push(rms);
        }
    }

    // Measure the true room noise floor from closed frames (never from open speech frames) and
    // feed it into the streaming tracker when present.
    let observed_closed_floor = if !closed_frame_rms_vals.is_empty() {
        let mid_idx = closed_frame_rms_vals.len() / 2;
        let (_, median, _) =
            closed_frame_rms_vals.select_nth_unstable_by(mid_idx, |a, b| a.total_cmp(b));
        Some(*median)
    } else {
        None
    };
    let agc_noise_floor = match (observed_closed_floor, tracker.as_deref_mut()) {
        (Some(cf), Some(t)) => Some(t.observe_floor(cf)),
        (Some(cf), None) => Some(cf),
        (None, Some(t)) => t.noise_floor_rms,
        (None, None) => None,
    };

    // 3. Continuous RMS-targeted speech AGC:
    //    Lift close-mic speech smoothly toward -24 dBFS (0.065 RMS) up to +20 dB (10.0x) while
    //    strictly guaranteeing:
    //    - gated silence never exceeds 0.00045 RMS (-67 dBFS),
    //    - open speech peaks stay within 0.45 (-7 dBFS) headroom + soft knee limiter,
    //    - pure background noise clips (`!any_open`) are never boosted.
    const TARGET_SPEECH_RMS: f32 = 0.065;
    const MAX_TARGET_PEAK: f32 = 0.45;
    const MAX_SILENCE_RMS: f32 = 0.00045;
    const MAX_AGC_GAIN: f32 = 10.0; // +20 dB max gain for clean low-gain USB/XLR mics
    const FALLBACK_NO_FLOOR_MAX_GAIN: f32 = 2.4;

    let (boost, apply_soft_limit) = if any_open
        && open_peak >= 0.001
        && open_max_rms >= gate_rms
        && !speech_frame_rms_vals.is_empty()
    {
        let p75_idx =
            ((speech_frame_rms_vals.len() * 3) / 4).min(speech_frame_rms_vals.len() - 1);
        let (_, nth, _) =
            speech_frame_rms_vals.select_nth_unstable_by(p75_idx, |a, b| a.total_cmp(b));
        let clip_speech_rms = *nth;
        let effective_speech_rms = match tracker {
            Some(t) => t.observe_speech(clip_speech_rms),
            None => clip_speech_rms,
        };

        let target_gain = TARGET_SPEECH_RMS / effective_speech_rms.max(0.0005);
        // Use the 96th-percentile open-frame peak (excluding at least the single loudest 20 ms
        // frame once >= 10 open frames exist) so an isolated click, mic bump, or plosive rides the
        // per-sample soft-knee limiter instead of crushing AGC speech gain across the whole window,
        // while sustained loud speech still respects `MAX_TARGET_PEAK` headroom.
        let agc_ref_peak = if open_frame_peaks.len() >= 10 {
            let idx = ((open_frame_peaks.len() * 96) / 100).min(open_frame_peaks.len() - 2);
            let (_, nth, _) =
                open_frame_peaks.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
            (*nth).max(0.001)
        } else {
            open_peak.max(0.001)
        };
        let peak_cap = MAX_TARGET_PEAK / agc_ref_peak;
        let noise_cap = match agc_noise_floor {
            Some(floor) => MAX_SILENCE_RMS / (floor.max(0.00003) * closed_gain),
            None => FALLBACK_NO_FLOOR_MAX_GAIN,
        };
        let b = target_gain
            .min(peak_cap)
            .min(noise_cap)
            .clamp(1.0, MAX_AGC_GAIN);
        if b > 1.001 || open_peak > 0.85 {
            (b, true)
        } else {
            (1.0, false)
        }
    } else {
        (1.0, false)
    };

    // Single fused gate + AGC + soft-limiter pass over `pcm`.
    for (idx, chunk) in pcm.chunks_mut(FRAME_SAMPLES).enumerate() {
        let is_open = open[idx];
        let target = if is_open { 1.0 } else { closed_gain };
        let is_ramp = idx > 0 && open[idx] != open[idx - 1];
        if !is_ramp {
            let eff_gain = target * boost;
            if apply_soft_limit && frame_peak[idx] * eff_gain > 0.85 {
                for s in chunk.iter_mut() {
                    *s = soft_limit_sample(*s * eff_gain);
                }
            } else if (eff_gain - 1.0).abs() > 1e-7 {
                for s in chunk.iter_mut() {
                    *s *= eff_gain;
                }
            }
        } else {
            let mut g = if open[idx - 1] { 1.0 } else { closed_gain };
            if apply_soft_limit {
                for s in chunk.iter_mut() {
                    if g < target {
                        g = (g + step).min(target);
                    } else if g > target {
                        g = (g - step).max(target);
                    }
                    *s = soft_limit_sample(*s * g * boost);
                }
            } else {
                for s in chunk.iter_mut() {
                    if g < target {
                        g = (g + step).min(target);
                    } else if g > target {
                        g = (g - step).max(target);
                    }
                    *s *= g;
                }
            }
        }
    }
}

/// Removes overlapping leading words in `next` that already appeared at the tail of `prev`
/// due to rolling audio-chunk overlap (case- and punctuation-insensitive).
pub fn dedup_overlap_prefix(prev: &str, next: &str) -> String {
    const MAX_OVERLAP_WORDS: usize = 8;
    let normalize_word = |w: &str| -> String {
        w.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(|c| c.to_lowercase())
            .collect()
    };

    // Only the last MAX_OVERLAP_WORDS non-empty words of `prev` can participate in overlap.
    let mut prev_tail_words: Vec<String> = prev
        .split_whitespace()
        .rev()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .take(MAX_OVERLAP_WORDS)
        .collect();
    prev_tail_words.reverse();

    let next_raw: Vec<&str> = next.split_whitespace().collect();
    // Only the first MAX_OVERLAP_WORDS non-empty tokens of `next` can participate in overlap.
    // Skip punctuation-only tokens (e.g. "...", "—", "-") while preserving raw token indices
    // so leading punctuation does not defeat overlap deduplication.
    let next_non_empty: Vec<(usize, String)> = next_raw
        .iter()
        .enumerate()
        .filter_map(|(idx, &w)| {
            let norm = normalize_word(w);
            if norm.is_empty() {
                None
            } else {
                Some((idx, norm))
            }
        })
        .take(MAX_OVERLAP_WORDS)
        .collect();

    if prev_tail_words.is_empty() || next_non_empty.is_empty() {
        return next.trim().to_string();
    }

    let max_k = prev_tail_words.len().min(next_non_empty.len());
    let mut best_k = 0usize;
    for k in (1..=max_k).rev() {
        let prev_tail = &prev_tail_words[prev_tail_words.len() - k..];
        if prev_tail
            .iter()
            .zip(next_non_empty[..k].iter())
            .all(|(a, (_, b))| a == b)
        {
            best_k = k;
            break;
        }
    }

    if best_k > 0 {
        let drop_through = next_non_empty[best_k - 1].0 + 1;
        next_raw[drop_through..].join(" ").trim().to_string()
    } else {
        next.trim().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedups_overlapping_words_across_chunks() {
        assert_eq!(
            dedup_overlap_prefix(
                "we should scale the database horizontally",
                "database horizontally using read replicas"
            ),
            "using read replicas"
        );
        assert_eq!(
            dedup_overlap_prefix("Hello, how are you?", "Are you ready to start?"),
            "ready to start?"
        );
        assert_eq!(
            dedup_overlap_prefix("completely different", "next sentence here"),
            "next sentence here"
        );
        // Leading punctuation-only tokens ("...", "—") must not defeat overlap deduplication.
        assert_eq!(
            dedup_overlap_prefix(
                "we should scale the database horizontally",
                "... database horizontally — using read replicas"
            ),
            "— using read replicas"
        );
    }

    #[test]
    fn process_mic_pcm_attenuates_background_noise_instead_of_boosting_4x() {
        let mut noise: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 500.0 * i as f32 / 16_000.0).sin() * 0.012)
            .collect();
        let before_rms = compute_rms(&noise);
        process_mic_pcm(&mut noise, 0.025);
        let after_rms = compute_rms(&noise);
        assert!(
            after_rms < before_rms * 0.20,
            "background noise must be attenuated (~-18 dB), not boosted: before={before_rms:.4} after={after_rms:.4}"
        );
    }

    #[test]
    fn process_mic_pcm_strips_low_frequency_fan_and_ac_hum() {
        let mut hum: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 35.0 * i as f32 / 16_000.0).sin() * 0.032)
            .collect();
        let before_rms = compute_rms(&hum);
        process_mic_pcm(&mut hum, 0.025);
        let after_rms = compute_rms(&hum);
        assert!(
            after_rms < before_rms * 0.20,
            "35 Hz fan/AC hum should be filtered and gated: before={before_rms:.4} after={after_rms:.4}"
        );
    }

    #[test]
    fn process_mic_pcm_preserves_close_mic_speech_and_hangover_while_gating_quiet_pauses() {
        let mut pcm = Vec::with_capacity(48_000);
        for i in 0..48_000 {
            let t = i as f32 / 16_000.0;
            let amp = if (16_000..32_000).contains(&i) {
                0.20
            } else {
                0.009
            };
            pcm.push((2.0 * std::f32::consts::PI * 440.0 * t).sin() * amp);
        }
        process_mic_pcm(&mut pcm, 0.025);

        let leading_noise_rms = compute_rms(&pcm[..8_000]);
        let speech_rms = compute_rms(&pcm[17_000..31_000]);
        let trailing_noise_rms = compute_rms(&pcm[40_000..]);

        assert!(
            speech_rms > 0.11,
            "close-mic speech should pass intact: speech_rms={speech_rms:.4}"
        );
        assert!(
            leading_noise_rms < 0.002 && trailing_noise_rms < 0.002,
            "quiet pauses should be gated down: lead={leading_noise_rms:.4} trail={trailing_noise_rms:.4}"
        );
    }

    #[test]
    fn process_mic_pcm_respects_stricter_noisy_room_threshold() {
        let base: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 500.0 * i as f32 / 16_000.0).sin() * 0.028)
            .collect();
        let mut quiet_cfg = base.clone();
        process_mic_pcm(&mut quiet_cfg, 0.015);
        let mut noisy_cfg = base;
        process_mic_pcm(&mut noisy_cfg, 0.055);

        assert!(
            compute_rms(&quiet_cfg) > 0.02,
            "quiet-room threshold should pass soft signal"
        );
        assert!(
            compute_rms(&noisy_cfg) < 0.004,
            "noisy-room threshold should reject louder background chatter: rms={:.4}",
            compute_rms(&noisy_cfg)
        );
    }

    #[test]
    fn process_mic_pcm_passes_relaxed_speech_in_quiet_room_without_choking() {
        let mut pcm = Vec::with_capacity(48_000);
        for i in 0..48_000 {
            let t = i as f32 / 16_000.0;
            let amp = if (16_000..32_000).contains(&i) {
                0.011
            } else {
                0.001
            };
            pcm.push((2.0 * std::f32::consts::PI * 350.0 * t).sin() * amp);
        }
        process_mic_pcm(&mut pcm, 0.025);

        let silence_rms = compute_rms(&pcm[..8_000]);
        let speech_rms = compute_rms(&pcm[17_000..31_000]);
        assert!(
            speech_rms > 0.012,
            "relaxed close-mic speech in a quiet room must open the gate and lift cleanly: speech_rms={speech_rms:.4}"
        );
        assert!(
            silence_rms < 0.0005,
            "quiet-room silence pauses must stay attenuated: silence_rms={silence_rms:.4}"
        );
    }

    #[test]
    fn process_mic_pcm_preserves_soft_trailing_words_on_ultra_quiet_low_gain_mic() {
        // Reproduces drop-20261225-233045-948-454e1bd3-738 ("Dictation sometimes cuts off."):
        // ultra-quiet room (~0.00007 RMS floor), opening words around ~0.006 RMS, followed after
        // a 400ms natural pause by softer trailing words (~0.0028 RMS) that previously fell below
        // the hardcoded `base_gate_rms * 0.52 = 0.00546` floor and got crushed by 0.18x.
        let mut pcm = Vec::with_capacity(80_000);
        for i in 0..80_000 {
            let t = i as f32 / 16_000.0;
            let amp = if (16_000..32_000).contains(&i) {
                0.0085 // ~0.0060 RMS opening phrase ("Dictation sometimes")
            } else if (40_000..56_000).contains(&i) {
                0.0040 // ~0.0028 RMS soft trailing words ("cuts off")
            } else {
                0.0001 // ~0.00007 RMS ultra-quiet room floor
            };
            pcm.push((2.0 * std::f32::consts::PI * 350.0 * t).sin() * amp);
        }
        process_mic_pcm(&mut pcm, 0.025);

        let silence_rms = compute_rms(&pcm[..8_000]);
        let opening_rms = compute_rms(&pcm[17_000..31_000]);
        let trailing_rms = compute_rms(&pcm[41_000..55_000]);
        assert!(
            opening_rms > 0.015,
            "opening speech should lift cleanly: opening_rms={opening_rms:.4}"
        );
        assert!(
            trailing_rms > 0.007,
            "soft trailing words must stay open and boosted instead of gated to ~0.0005: trailing_rms={trailing_rms:.4}"
        );
        assert!(
            silence_rms < 0.0002,
            "ultra-quiet room silence must stay near-zero: silence_rms={silence_rms:.5}"
        );
    }

    #[test]
    fn continuous_agc_normalizes_low_gain_and_hot_mics_to_consistent_speech_level() {
        // Low-gain clean USB mic (Fifine/SM7B-like): speech ~0.003 RMS, floor ~0.00007 RMS.
        let mut low_gain = Vec::with_capacity(48_000);
        // Hotter built-in mic: speech ~0.05 RMS, floor ~0.0005 RMS.
        let mut hot_mic = Vec::with_capacity(48_000);
        for i in 0..48_000 {
            let t = i as f32 / 16_000.0;
            let s = (2.0 * std::f32::consts::PI * 380.0 * t).sin();
            let in_speech = (16_000..32_000).contains(&i);
            low_gain.push(s * if in_speech { 0.0042 } else { 0.0001 });
            hot_mic.push(s * if in_speech { 0.070 } else { 0.0007 });
        }
        process_mic_pcm(&mut low_gain, 0.025);
        process_mic_pcm(&mut hot_mic, 0.025);

        let low_speech = compute_rms(&low_gain[17_000..31_000]);
        let low_silence = compute_rms(&low_gain[..8_000]);
        let hot_speech = compute_rms(&hot_mic[17_000..31_000]);
        let hot_silence = compute_rms(&hot_mic[..8_000]);

        assert!(
            low_speech > 0.025 && hot_speech > 0.04,
            "both mics should normalize to healthy speech levels: low={low_speech:.4} hot={hot_speech:.4}"
        );
        assert!(
            low_silence < 0.00045 && hot_silence < 0.00045,
            "AGC must strictly bound silence floor on both mics: low={low_silence:.5} hot={hot_silence:.5}"
        );
    }

    #[test]
    fn mic_level_tracker_carries_floor_across_all_speech_chunks_and_resets_on_switch() {
        let mut tracker = MicLevelTracker::new();

        // Snapshot 1: establish an ultra-quiet room floor (~0.00007) with speech (~0.003).
        let mut snap1 = Vec::with_capacity(32_000);
        for i in 0..32_000 {
            let t = i as f32 / 16_000.0;
            let amp = if i < 16_000 { 0.0001 } else { 0.0045 };
            snap1.push((2.0 * std::f32::consts::PI * 360.0 * t).sin() * amp);
        }
        process_mic_pcm_with_tracker(&mut snap1, 0.025, Some(&mut tracker));
        let floor1 = tracker.noise_floor_rms().expect("floor tracked");
        assert!(floor1 < 0.0002, "expected ultra-quiet tracked floor: {floor1:.6}");

        // Snapshot 2: short 100%-speech chunk (no silence frames at all!) at soft ~0.0025 RMS.
        // Without tracker, 20th-percentile floor equals speech; with tracker, it reuses `floor1`
        // so soft speech opens the gate and lifts cleanly.
        let mut snap2: Vec<f32> = (0..12_800)
            .map(|i| (2.0 * std::f32::consts::PI * 360.0 * i as f32 / 16_000.0).sin() * 0.0035)
            .collect();
        process_mic_pcm_with_tracker(&mut snap2, 0.025, Some(&mut tracker));
        let snap2_rms = compute_rms(&snap2[1_600..11_200]);
        assert!(
            snap2_rms > 0.015,
            "all-speech soft chunk should reuse tracked room floor and lift cleanly: rms={snap2_rms:.4}"
        );
        // All-speech chunk must NOT pollute the tracked noise floor upward.
        assert!(
            tracker.noise_floor_rms().unwrap() < 0.0002,
            "all-speech chunk must not pull noise floor up: {:?}",
            tracker.noise_floor_rms()
        );

        // Device switch clears tracker state completely.
        tracker.reset();
        assert!(tracker.noise_floor_rms().is_none());
        assert!(tracker.speech_rms().is_none());
    }

    #[test]
    fn compute_rms_and_high_pass_sanitize_non_finite_samples() {
        assert_eq!(compute_rms(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]), 0.0);
        let rms = compute_rms(&[0.5, f32::NAN, -0.5, f32::INFINITY]);
        assert!(rms.is_finite() && rms > 0.3 && rms < 0.4, "rms={rms}");

        let mut hpf = HighPass16k::default();
        let mut buf = vec![f32::NAN, 0.25, f32::INFINITY, -0.25, 0.1, -0.1];
        hpf.process_in_place(&mut buf);
        assert!(buf.iter().all(|s| s.is_finite()), "hpf output had non-finite: {buf:?}");
    }

    #[test]
    fn standby_adaptive_vad_wakes_quiet_usb_mics_while_ignoring_room_floor() {
        let mut tracker = MicLevelTracker::new();
        // Before observing any standby frames, falls back to base threshold.
        assert!((tracker.adaptive_vad_threshold(0.025) - 0.025).abs() < 1e-6);

        // Simulate a quiet USB mic (e.g. Fifine): 20 frames of ~0.0011 room noise.
        for _ in 0..20 {
            tracker.observe_standby_frame(0.0011);
        }
        let thresh = tracker.adaptive_vad_threshold(0.025);
        assert!(
            thresh > 0.0025 && thresh < 0.0045,
            "quiet USB mic adaptive threshold should sit above 0.0011 room noise and well below 0.0058 speech: {thresh:.5}"
        );

        // Sudden speech spikes (0.008–0.017) must NOT drag the tracked room floor upward.
        for _ in 0..10 {
            tracker.observe_standby_frame(0.012);
        }
        assert!(
            tracker.noise_floor_rms().unwrap() < 0.0013,
            "speech spikes must not pollute standby room floor: {:?}",
            tracker.noise_floor_rms()
        );

        // Dead / hardware-muted mic (~0.00005) stays safely floored at 0.0010.
        tracker.reset();
        for _ in 0..10 {
            tracker.observe_standby_frame(0.00005);
        }
        assert!((tracker.adaptive_vad_threshold(0.025) - 0.0010).abs() < 1e-6);

        // Ultra-quiet mic (~0.00015 room floor, e.g. clean condenser/USB mic) adapts down to
        // 0.0010 (~6.7x room floor) so soft 0.0015 opening syllables still trigger standby wake.
        tracker.reset();
        for _ in 0..10 {
            tracker.observe_standby_frame(0.00015);
        }
        assert!((tracker.adaptive_vad_threshold(0.025) - 0.0010).abs() < 1e-6);

        // Strict noisy-room slider (> 0.035) enforces full configured threshold.
        assert!((tracker.adaptive_vad_threshold(0.05) - 0.05).abs() < 1e-6);
    }

    #[test]
    fn single_transient_spike_does_not_crush_agc_speech_gain_while_sustained_loud_speech_stays_capped()
    {
        // 3.5s quiet close-mic speech (~0.004 RMS) with 1.5s quiet room floor (~0.0001 RMS, >20%
        // of clip so p20 estimates the room floor) and one isolated 20ms click/plosive spike (0.30
        // amplitude, ~12x louder than speech).
        // Previously `peak_cap = 0.45 / 0.30 = 1.5x` crushed the whole window to ~0.006 RMS;
        // percentile peak capping must lift speech cleanly while soft-limiting the isolated spike.
        let mut quiet_with_spike = Vec::with_capacity(80_000);
        for i in 0..80_000 {
            let t = i as f32 / 16_000.0;
            let s = (2.0 * std::f32::consts::PI * 360.0 * t).sin();
            let amp = if i < 24_000 {
                0.00015
            } else if (40_000..40_320).contains(&i) {
                0.30 // single 20ms transient spike
            } else {
                0.006 // ~0.0042 RMS speech
            };
            quiet_with_spike.push(s * amp);
        }
        process_mic_pcm(&mut quiet_with_spike, 0.025);

        let silence_rms = compute_rms(&quiet_with_spike[..8_000]);
        let speech_rms = compute_rms(&quiet_with_spike[48_000..76_000]);
        let max_sample = quiet_with_spike
            .iter()
            .fold(0.0f32, |acc, &x| acc.max(x.abs()));
        assert!(
            speech_rms > 0.025,
            "isolated 20ms spike must not crush speech AGC gain: speech_rms={speech_rms:.4}"
        );
        assert!(
            max_sample <= 1.0 && max_sample.is_finite(),
            "soft limiter must keep transient spike safely within [-1, 1]: max={max_sample:.4}"
        );
        assert!(
            silence_rms < 0.00045,
            "room silence must remain strictly bounded: silence_rms={silence_rms:.5}"
        );

        // Negative guard: sustained loud speech (~0.32 peak / ~0.23 RMS across the whole speech
        // segment) must still be peak-capped and NOT over-boosted into heavy soft-limiting.
        let mut sustained_loud = Vec::with_capacity(64_000);
        for i in 0..64_000 {
            let t = i as f32 / 16_000.0;
            let s = (2.0 * std::f32::consts::PI * 360.0 * t).sin();
            let amp = if i < 16_000 { 0.0003 } else { 0.32 };
            sustained_loud.push(s * amp);
        }
        process_mic_pcm(&mut sustained_loud, 0.025);
        let loud_peak = sustained_loud[20_000..60_000]
            .iter()
            .fold(0.0f32, |acc, &x| acc.max(x.abs()));
        assert!(
            loud_peak <= 0.50,
            "sustained loud speech must stay capped near MAX_TARGET_PEAK headroom: loud_peak={loud_peak:.4}"
        );
    }

    #[test]
    fn mic_level_tracker_recovers_upward_after_mute_or_fan_startup() {
        let mut tracker = MicLevelTracker::new();
        // Hardware mute drives floor down to minimum clamp (~0.00005).
        for _ in 0..20 {
            tracker.observe_standby_frame(0.0);
        }
        assert!(tracker.noise_floor_rms().unwrap() <= 0.00006);

        // Sustained ambient room noise (0.0012, >20x higher) after unmuting or fan startup
        // must recover upward instead of permanently freezing near zero.
        for _ in 0..60 {
            tracker.observe_standby_frame(0.0012);
        }
        let recovered = tracker.noise_floor_rms().unwrap();
        assert!(
            recovered > 0.0008,
            "standby noise floor should recover upward after sustained ambient shift, got {recovered:.6}"
        );

        // Closed-frame floor observations also recover upward after >=2 consecutive higher readings.
        let mut tracker2 = MicLevelTracker::new();
        tracker2.observe_floor(0.00003);
        for _ in 0..20 {
            tracker2.observe_floor(0.0012);
        }
        assert!(
            tracker2.noise_floor_rms().unwrap() > 0.0008,
            "observe_floor should recover upward after sustained shift, got {:?}",
            tracker2.noise_floor_rms()
        );
    }

    #[test]
    fn process_mic_pcm_handles_nan_vad_threshold_gracefully() {
        let mut tracker = MicLevelTracker::new();
        assert!((tracker.adaptive_vad_threshold(f32::NAN) - 0.025).abs() < 1e-6);

        let mut speech: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin() * 0.04)
            .collect();
        process_mic_pcm_with_tracker(&mut speech, f32::NAN, Some(&mut tracker));
        let rms = compute_rms(&speech);
        assert!(
            rms.is_finite() && rms > 0.02,
            "NaN vad_threshold must fall back to default 0.025 instead of gating speech out: rms={rms}"
        );
    }

    #[test]
    fn streaming_hpf_cache_matches_full_process_mic_pcm_across_unaligned_chunks_and_rollovers() {
        // Construct a 4.5s mixed clip: 0.8s room hum -> 1.4s speech -> 0.9s pause -> 1.4s louder speech (with peak > 0.85).
        let total = 72_123usize; // intentionally non-aligned to 320-sample frames
        let mut raw = Vec::with_capacity(total);
        for i in 0..total {
            let t = i as f32 / 16_000.0;
            let hum = (2.0 * std::f32::consts::PI * 60.0 * t).sin() * 0.002 + 0.0015;
            let voice = if (0.8..2.2).contains(&t) {
                (2.0 * std::f32::consts::PI * 340.0 * t).sin() * 0.025
            } else if (3.1..4.5).contains(&t) {
                let amp = if (3.6..3.7).contains(&t) { 0.92 } else { 0.09 };
                (2.0 * std::f32::consts::PI * 420.0 * t).sin() * amp
            } else {
                0.0
            };
            raw.push((hum + voice).clamp(-1.0, 1.0));
        }

        let mut cache = StreamingHpfWindowCache::new();
        let mut tracker_inc = MicLevelTracker::new();
        tracker_inc.observe_standby_frame(0.0012);

        // Grow window in irregular, non-320-aligned increments (simulating 40ms..300ms live polls).
        for &end in &[1_111usize, 5_003, 14_777, 25_600, 38_919, 55_123, total] {
            let mut snap = cache.prepare_snapshot(0, &raw[..end]);
            let mut t_cached = tracker_inc.clone();
            finish_process_mic_pcm_from_hpf(
                &mut snap.hpf_pcm,
                &snap.frame_rms,
                &snap.frame_peak,
                0.025,
                Some(&mut t_cached),
            );

            let mut reference = raw[..end].to_vec();
            let mut t_ref = tracker_inc.clone();
            process_mic_pcm_with_tracker(&mut reference, 0.025, Some(&mut t_ref));

            assert_eq!(snap.hpf_pcm.len(), reference.len());
            let max_diff = snap
                .hpf_pcm
                .iter()
                .zip(reference.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "incremental HPF cache diverged at len={end}: max_diff={max_diff:.8}"
            );
            assert_eq!(t_cached.noise_floor_rms(), t_ref.noise_floor_rms());
            assert_eq!(t_cached.speech_rms(), t_ref.speech_rms());
        }

        // Window rollover to a new `window_start` must reset cleanly and still match fresh processing.
        let rollover_start = 24_123usize;
        let mut snap2 = cache.prepare_snapshot(rollover_start, &raw[rollover_start..]);
        finish_process_mic_pcm_from_hpf(
            &mut snap2.hpf_pcm,
            &snap2.frame_rms,
            &snap2.frame_peak,
            0.025,
            None,
        );
        let mut ref2 = raw[rollover_start..].to_vec();
        process_mic_pcm_with_tracker(&mut ref2, 0.025, None);
        let max_diff2 = snap2
            .hpf_pcm
            .iter()
            .zip(ref2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff2 < 1e-5,
            "rollover snapshot diverged: max_diff={max_diff2:.8}"
        );
    }
}
