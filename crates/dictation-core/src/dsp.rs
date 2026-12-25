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

/// Conditions 16 kHz mono microphone PCM before Whisper / live dictation:
/// 1. 100 Hz high-pass filter removes DC offset, laptop fan hum, AC rumble, and desk thumps.
/// 2. Soft 20ms-frame noise gate (scaled by `vad_threshold`) with 40ms sustained-speech onset
///    and pre/post hangover attenuates room noise, isolated clicks, and distant background
///    voices without clipping close-mic consonant attacks or word endings.
/// 3. Speech-only bounded gain boost (<= 2.4x) gently lifts soft close-mic speakers ONLY when
///    open speech frames exist — never amplifying pure background noise.
pub fn process_mic_pcm(pcm: &mut [f32], vad_threshold: f32) {
    if pcm.is_empty() {
        return;
    }

    // 1. Strip sub-100 Hz rumble and DC offset.
    let mut hpf = HighPass16k::default();
    hpf.process_in_place(pcm);

    // 2. Soft 20ms-frame noise gate with 240ms pre-roll & 320ms post-roll hangover.
    //    560ms combined bridge keeps natural inter-word pauses (e.g. 450ms between words)
    //    100% intact so Whisper never hears unnatural digital cuts mid-sentence, while
    //    attenuating pure background noise and multi-second idle pauses cleanly.
    const FRAME_SAMPLES: usize = 320; // 20ms @ 16kHz
    const PRE_HANGOVER_FRAMES: usize = 12; // 240ms pre-roll preserves consonant attacks
    const POST_HANGOVER_FRAMES: usize = 16; // 320ms post-roll preserves trailing words & inter-word cadence
    const CLOSED_GAIN_NO_SPEECH: f32 = 0.10; // ~-20 dB when entire clip is background noise
    const CLOSED_GAIN_IDLE_PAUSE: f32 = 0.18; // ~-15 dB gentle ducking on long pauses between utterances
    const RAMP_SAMPLES: f32 = 160.0; // 10ms smooth gain transition to prevent clicks

    let base_gate_rms = (vad_threshold.clamp(0.005, 0.4) * 0.42).clamp(0.004, 0.080);
    let num_frames = pcm.len().div_ceil(FRAME_SAMPLES);
    let mut frame_rms = vec![0.0f32; num_frames];
    for (idx, chunk) in pcm.chunks(FRAME_SAMPLES).enumerate() {
        frame_rms[idx] = compute_rms(chunk);
    }

    // Adaptive quiet-room noise floor: in a genuinely quiet room (20th-percentile floor < 0.0025
    // RMS) with normal/quiet sensitivity (`vad_threshold <= 0.035`), relax the gate down to
    // `max(floor * 3.5, base_gate_rms * 0.52)` so relaxed close-mic speech (0.006–0.010 RMS) opens
    // the gate cleanly instead of being choked by 10x, while steady hum, room noise, or distant
    // chatter clips (higher 20th-percentile floor) keep the full `base_gate_rms` threshold.
    let gate_rms = if num_frames >= 10 && vad_threshold <= 0.035 {
        let mut sorted = frame_rms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let floor = sorted[num_frames / 5];
        if floor < 0.0025 {
            let adaptive = (floor * 3.5).max(base_gate_rms * 0.52);
            base_gate_rms.min(adaptive)
        } else {
            base_gate_rms
        }
    } else {
        base_gate_rms
    };

    // Require >= 2 consecutive 20ms frames (40ms) above `gate_rms` (or 1 strong frame >= 2.2x)
    // so isolated 20ms keyboard clicks / mouse clicks don't open the gate.
    let mut open = vec![false; num_frames];
    let mut any_open = false;
    let mut run = 0usize;
    for (i, &rms) in frame_rms.iter().enumerate() {
        if rms >= gate_rms {
            run += 1;
            if run >= 2 || rms >= gate_rms * 2.2 {
                any_open = true;
                let run_start = i.saturating_sub(if run == 2 { 1 } else { 0 });
                let start = run_start.saturating_sub(PRE_HANGOVER_FRAMES);
                let end = (i + POST_HANGOVER_FRAMES + 1).min(num_frames);
                for flag in &mut open[start..end] {
                    *flag = true;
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
    let mut gain = if open.first().copied().unwrap_or(false) {
        1.0f32
    } else {
        closed_gain
    };
    let mut open_peak = 0.0f32;
    let mut open_max_rms = 0.0f32;
    for (idx, chunk) in pcm.chunks_mut(FRAME_SAMPLES).enumerate() {
        let target = if open[idx] { 1.0 } else { closed_gain };
        if open[idx] && frame_rms[idx] > open_max_rms {
            open_max_rms = frame_rms[idx];
        }
        for s in chunk.iter_mut() {
            if gain < target {
                gain = (gain + step).min(target);
            } else if gain > target {
                gain = (gain - step).max(target);
            }
            *s *= gain;
            if open[idx] {
                let a = s.abs();
                if a > open_peak {
                    open_peak = a;
                }
            }
        }
    }

    // 3. Speech-only bounded gain boost: gently lift soft close-mic speech (<= 2.4x)
    //    without ever amplifying pure background noise.
    if any_open && (0.008..0.16).contains(&open_peak) && open_max_rms >= gate_rms {
        let boost = (0.32 / open_peak).min(2.4);
        for s in pcm.iter_mut() {
            *s = (*s * boost).clamp(-1.0, 1.0);
        }
    }
}

/// Removes overlapping leading words in `next` that already appeared at the tail of `prev`
/// due to rolling audio-chunk overlap (case- and punctuation-insensitive).
pub fn dedup_overlap_prefix(prev: &str, next: &str) -> String {
    let normalize_word = |w: &str| -> String {
        w.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(|c| c.to_lowercase())
            .collect()
    };

    let prev_words: Vec<String> = prev
        .split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .collect();
    let next_raw: Vec<&str> = next.split_whitespace().collect();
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
        .collect();

    if prev_words.is_empty() || next_non_empty.is_empty() {
        return next.trim().to_string();
    }

    let max_k = prev_words.len().min(next_non_empty.len()).min(8);
    let mut best_k = 0usize;
    for k in (1..=max_k).rev() {
        let prev_tail = &prev_words[prev_words.len() - k..];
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
    fn compute_rms_and_high_pass_sanitize_non_finite_samples() {
        assert_eq!(compute_rms(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]), 0.0);
        let rms = compute_rms(&[0.5, f32::NAN, -0.5, f32::INFINITY]);
        assert!(rms.is_finite() && rms > 0.3 && rms < 0.4, "rms={rms}");

        let mut hpf = HighPass16k::default();
        let mut buf = vec![f32::NAN, 0.25, f32::INFINITY, -0.25, 0.1, -0.1];
        hpf.process_in_place(&mut buf);
        assert!(buf.iter().all(|s| s.is_finite()), "hpf output had non-finite: {buf:?}");
    }
}
