use std::f32::consts::PI;
use std::sync::OnceLock;

use crate::dsp::dedup_overlap_prefix;
use crate::record::is_record_stt_noise;

/// Pluggable speaker-embedding backend (e.g. macOS CoreML ANE neural embedder or pure-Rust
/// acoustic voiceprint fallback).
pub trait SpeakerEmbedder: Send + Sync {
    /// Human-readable backend identifier (used to keep saved voiceprints dimension/space-compatible).
    fn backend_id(&self) -> &'static str;
    /// Output embedding vector length.
    fn dimension(&self) -> usize;
    /// Default cosine-similarity threshold above which two segments are treated as the same speaker.
    fn default_threshold(&self) -> f32;
    /// Computes an L2-normalized speaker embedding from 16 kHz mono f32 PCM.
    /// Returns `None` if the audio has too little voiced speech to characterize a speaker reliably.
    fn embed(&self, pcm_16k: &[f32]) -> Option<Vec<f32>>;
}

/// Computes cosine similarity between two equal-length vectors (`0.0` on mismatch, non-finite, or zero norm).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return 0.0;
        }
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if !denom.is_finite() || denom <= 1e-12 {
        0.0
    } else {
        let ratio = dot / denom;
        if ratio.is_finite() {
            ratio.clamp(-1.0, 1.0) as f32
        } else {
            0.0
        }
    }
}

/// Normalizes a vector in place to unit L2 norm; returns `false` if the vector is near-zero.
pub fn l2_normalize(vec: &mut [f32]) -> bool {
    let norm_sq: f64 = vec
        .iter()
        .map(|&v| {
            let f = if v.is_finite() { v as f64 } else { 0.0 };
            f * f
        })
        .sum();
    let norm = norm_sq.sqrt();
    if norm <= 1e-12 {
        for v in vec.iter_mut() {
            *v = 0.0;
        }
        return false;
    }
    let inv = (1.0 / norm) as f32;
    for v in vec.iter_mut() {
        *v = if v.is_finite() { *v * inv } else { 0.0 };
    }
    true
}

/// Zero-dependency pure-Rust acoustic voiceprint embedder (20-D L2-normalized vector).
///
/// Extracts speaker-discriminative vocal tract + pitch features from voiced 16 kHz mono speech:
/// - Fundamental frequency (F0 via autocorrelation in 75–380 Hz): mean & std (separates vocal pitch)
/// - 12 cepstral coefficients (log-Mel 16-band filterbank -> DCT-II, excluding C0 gain so volume
///   changes do not affect speaker identity!)
/// - Spectral centroid, spectral rolloff (85%), spectral tilt (low vs high band ratio),
///   zero-crossing rate, and pitch voicing strength.
///
/// Runs in <0.5ms per 10s chunk with zero external dependencies and serves both as the cross-platform
/// fallback and as the baseline when no CoreML neural speaker model is cached yet.
#[derive(Debug, Clone, Default)]
pub struct AcousticVoiceprintEmbedder;

pub const ACOUSTIC_EMBEDDING_DIM: usize = 20;
const ACOUSTIC_BACKEND_ID: &str = "acoustic-v2";
const SAMPLE_RATE: f32 = 16_000.0;
const FRAME_LEN: usize = 400; // 25ms @ 16kHz
const FFT_SIZE: usize = 512; // zero-padded radix-2 FFT (31.25 Hz bin spacing)
const FFT_BINS: usize = FFT_SIZE / 2 + 1;
const HOP_LEN: usize = 160; // 10ms @ 16kHz
const NUM_MEL_BANDS: usize = 16;
const NUM_MFCC: usize = 12; // C1..=C12 (skip C0 energy for gain invariance)

impl SpeakerEmbedder for AcousticVoiceprintEmbedder {
    fn backend_id(&self) -> &'static str {
        ACOUSTIC_BACKEND_ID
    }

    fn dimension(&self) -> usize {
        ACOUSTIC_EMBEDDING_DIM
    }

    fn default_threshold(&self) -> f32 {
        0.62
    }

    fn embed(&self, pcm_16k: &[f32]) -> Option<Vec<f32>> {
        // Need at least ~0.25s of audio to estimate speaker characteristics reliably.
        if pcm_16k.len() < 4_000 {
            return None;
        }

        // Precompute Hamming window + 16 overlapping triangular Mel filterbank weights over 257 FFT bins.
        let window: Vec<f32> = (0..FRAME_LEN)
            .map(|n| 0.54 - 0.46 * (2.0 * PI * n as f32 / (FRAME_LEN - 1) as f32).cos())
            .collect();

        let mel_low = hz_to_mel(150.0);
        let mel_high = hz_to_mel(7_400.0);
        // NUM_MEL_BANDS + 2 boundary points (left edge, center, right edge of each triangle)
        let mel_edges_hz: Vec<f32> = (0..NUM_MEL_BANDS + 2)
            .map(|b| {
                let frac = b as f32 / (NUM_MEL_BANDS + 1) as f32;
                mel_to_hz(mel_low + frac * (mel_high - mel_low))
            })
            .collect();
        let mel_centers_hz: Vec<f32> = mel_edges_hz[1..=NUM_MEL_BANDS].to_vec();
        let bin_hz = SAMPLE_RATE / FFT_SIZE as f32;
        let mel_filters: Vec<Vec<(usize, f32)>> = (0..NUM_MEL_BANDS)
            .map(|b| {
                let left = mel_edges_hz[b];
                let center = mel_edges_hz[b + 1];
                let right = mel_edges_hz[b + 2];
                let mut taps = Vec::new();
                let mut weight_sum = 0.0f32;
                for bin in 1..FFT_BINS {
                    let f = bin as f32 * bin_hz;
                    let w = if f > left && f <= center {
                        (f - left) / (center - left).max(1e-3)
                    } else if f > center && f < right {
                        (right - f) / (right - center).max(1e-3)
                    } else {
                        0.0
                    };
                    if w > 0.0 {
                        taps.push((bin, w));
                        weight_sum += w;
                    }
                }
                // Area-normalize each triangle so wider upper Mel bands don't skew spectral tilt.
                if weight_sum > 0.0 {
                    for (_, w) in &mut taps {
                        *w /= weight_sum;
                    }
                }
                taps
            })
            .collect();

        // Compute adaptive frame RMS gate so silence/pauses inside a 10s chunk don't dilute the voiceprint.
        let mut frame_energies: Vec<f32> = Vec::new();
        let mut pos = 0usize;
        while pos + FRAME_LEN <= pcm_16k.len() {
            let mut sum_sq = 0.0f32;
            for &s in &pcm_16k[pos..pos + FRAME_LEN] {
                let c = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
                sum_sq += c * c;
            }
            frame_energies.push((sum_sq / FRAME_LEN as f32).sqrt());
            pos += HOP_LEN;
        }
        if frame_energies.is_empty() {
            return None;
        }
        let max_rms = frame_energies
            .iter()
            .copied()
            .fold(0.0f32, f32::max);
        if max_rms < 0.004 {
            return None;
        }
        let active_gate = (max_rms * 0.22).max(0.004);

        let mut mfcc_sum = [0.0f64; NUM_MFCC];
        let mut pitch_vals: Vec<f32> = Vec::new();
        let mut voicing_sum = 0.0f64;
        let mut centroid_sum = 0.0f64;
        let mut rolloff_sum = 0.0f64;
        let mut tilt_sum = 0.0f64;
        let mut zcr_sum = 0.0f64;
        let mut voiced_frames = 0usize;

        let mut fft_re = [0.0f32; FFT_SIZE];
        let mut fft_im = [0.0f32; FFT_SIZE];
        let mut power_spec = [0.0f32; FFT_BINS];
        let mut mel_energies = [0.0f32; NUM_MEL_BANDS];
        let mut log_mel = [0.0f32; NUM_MEL_BANDS];

        // Stride by 2 frames (20ms) on long clips (>3s) so 10s clips stay <0.5ms.
        let frame_stride = if pcm_16k.len() > 48_000 { 2 } else { 1 };

        for (frame_idx, &frms) in frame_energies.iter().enumerate().step_by(frame_stride) {
            if frms < active_gate {
                continue;
            }
            let start = frame_idx * HOP_LEN;
            let slice = &pcm_16k[start..start + FRAME_LEN];

            // Pre-emphasis (0.97) + Hamming window + unit-RMS normalization for volume invariance.
            let inv_rms = 1.0 / frms.max(1e-5);
            let mut prev = 0.0f32;
            let mut zcr_count = 0usize;
            for i in 0..FRAME_LEN {
                let cur = if slice[i].is_finite() {
                    slice[i].clamp(-1.0, 1.0) * inv_rms
                } else {
                    0.0
                };
                if i > 0 && ((cur >= 0.0) != (prev >= 0.0)) {
                    zcr_count += 1;
                }
                fft_re[i] = (cur - 0.97 * prev) * window[i];
                fft_im[i] = 0.0;
                prev = cur;
            }
            for i in FRAME_LEN..FFT_SIZE {
                fft_re[i] = 0.0;
                fft_im[i] = 0.0;
            }

            // 512-point radix-2 FFT -> power spectrum over 257 bins.
            fft_radix2_in_place(&mut fft_re, &mut fft_im);
            for k in 0..FFT_BINS {
                power_spec[k] = fft_re[k] * fft_re[k] + fft_im[k] * fft_im[k];
            }

            // 16-band overlapping triangular Mel filterbank (integrates across multiple harmonics,
            // making the vocal-tract envelope invariant to small pitch intonation shifts).
            let mut total_power = 0.0f32;
            let mut weighted_freq = 0.0f32;
            for b in 0..NUM_MEL_BANDS {
                let mut band_power = 0.0f32;
                for &(bin, w) in &mel_filters[b] {
                    band_power += power_spec[bin] * w;
                }
                let power = band_power.max(1e-10);
                mel_energies[b] = power;
                log_mel[b] = power.ln();
                total_power += power;
                weighted_freq += power * mel_centers_hz[b];
            }

            // DCT-II of log-Mel -> C1..=C12 (skip C0 gain).
            for (k_idx, slot) in mfcc_sum.iter_mut().enumerate() {
                let k = (k_idx + 1) as f32;
                let mut acc = 0.0f32;
                for (m, &lm) in log_mel.iter().enumerate() {
                    acc += lm * (PI * k * (m as f32 + 0.5) / NUM_MEL_BANDS as f32).cos();
                }
                *slot += acc as f64;
            }

            // Spectral centroid (normalized 0..1)
            let centroid = (weighted_freq / total_power.max(1e-9)) / 7_000.0;
            centroid_sum += centroid as f64;

            // Spectral rolloff (85% cumulative energy band index / 16)
            let target = total_power * 0.85;
            let mut cum = 0.0f32;
            let mut rolloff_band = NUM_MEL_BANDS - 1;
            for (b, &p) in mel_energies.iter().enumerate() {
                cum += p;
                if cum >= target {
                    rolloff_band = b;
                    break;
                }
            }
            rolloff_sum += (rolloff_band as f64) / (NUM_MEL_BANDS as f64);

            // Spectral tilt (low 4 bands vs high 6 bands in log domain)
            let low_mean: f32 = log_mel[..4].iter().sum::<f32>() * 0.25;
            let high_mean: f32 = log_mel[10..].iter().sum::<f32>() / 6.0;
            tilt_sum += ((low_mean - high_mean) / 10.0) as f64;

            zcr_sum += (zcr_count as f64) / (FRAME_LEN as f64);

            // Autocorrelation pitch (F0) on raw (non-pre-emphasized) normalized frame: 75..380 Hz
            // => lag 42..213 samples @ 16kHz.
            let (f0_opt, voicing) = estimate_frame_pitch(slice);
            voicing_sum += voicing as f64;
            if let Some(f0) = f0_opt {
                pitch_vals.push(f0);
            }

            voiced_frames += 1;
        }

        if voiced_frames < 5 {
            return None;
        }

        let inv_frames = 1.0 / (voiced_frames as f64);
        let mut feat = vec![0.0f32; ACOUSTIC_EMBEDDING_DIM];

        // 0..12: Mean-centered & liftered cepstral mean. Subtracting the typical human-speech
        // glottal slope prior on C1 prevents all voices from collapsing into a narrow positive cone.
        const MFCC_SPEECH_PRIOR: [f32; NUM_MFCC] = [
            0.80, -0.10, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        for i in 0..NUM_MFCC {
            let lifter = 1.0 / (1.0 + 0.15 * i as f32);
            feat[i] = (((mfcc_sum[i] * inv_frames) / 10.0) as f32 - MFCC_SPEECH_PRIOR[i]) * lifter;
        }

        // 12..14: Robust median log-pitch & IQR (strongly separates speakers by fundamental frequency)
        let (pitch_med_norm, pitch_iqr_norm) = if !pitch_vals.is_empty() {
            let mut log_pitches: Vec<f32> = pitch_vals.iter().map(|&f| (f / 155.0).ln()).collect();
            log_pitches.sort_by(|a, b| a.total_cmp(b));
            let n = log_pitches.len();
            let med = log_pitches[n / 2];
            let q25 = log_pitches[n / 4];
            let q75 = log_pitches[(n * 3) / 4];
            (med * 3.0, ((q75 - q25) - 0.12) * 2.0)
        } else {
            (0.0, 0.0)
        };
        feat[12] = pitch_med_norm;
        feat[13] = pitch_iqr_norm;

        // 14..20: Mean-centered spectral shape & voicing descriptors (centered around human speech
        // averages so distinct speakers span opposite directions instead of all pointing positive).
        feat[14] = ((centroid_sum * inv_frames) as f32 - 0.24) * 3.5;
        feat[15] = ((rolloff_sum * inv_frames) as f32 - 0.45) * 2.5;
        feat[16] = ((tilt_sum * inv_frames) as f32 - 0.35) * 2.0;
        feat[17] = ((zcr_sum * inv_frames) as f32 - 0.14) * 3.5;
        feat[18] = ((voicing_sum * inv_frames) as f32 - 0.65) * 1.5;
        feat[19] = ((pitch_vals.len() as f32 / voiced_frames as f32) - 0.65) * 1.2;

        if l2_normalize(&mut feat) {
            Some(feat)
        } else {
            None
        }
    }
}

/// Number of Mel bins expected by standard 3D-Speaker / CAM++ / WeSpeaker neural embedders.
pub const KALDI_FBANK_BINS: usize = 80;

/// Estimates active voiced speech duration (seconds) in a 16 kHz mono PCM clip by counting
/// 10 ms hop frames above the clip's dynamic silence floor. Prevents leading/trailing VAD
/// silence padding (e.g. 0.65s hangover) from inflating a short spoken phrase's duration.
pub fn estimate_active_speech_secs(pcm_16k: &[f32]) -> f32 {
    if pcm_16k.len() < FRAME_LEN {
        return 0.0;
    }
    let mut frame_rms = Vec::with_capacity((pcm_16k.len() - FRAME_LEN) / HOP_LEN + 1);
    let mut max_rms = 0.0f32;
    let mut pos = 0usize;
    while pos + FRAME_LEN <= pcm_16k.len() {
        let mut sum_sq = 0.0f32;
        for &s in &pcm_16k[pos..pos + FRAME_LEN] {
            let c = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            sum_sq += c * c;
        }
        let r = (sum_sq / FRAME_LEN as f32).sqrt();
        if r > max_rms {
            max_rms = r;
        }
        frame_rms.push(r);
        pos += HOP_LEN;
    }
    if max_rms < 0.003 {
        return 0.0;
    }
    let gate = (max_rms * 0.10).max(0.002);
    let active = frame_rms.into_iter().filter(|&r| r >= gate).count();
    active as f32 * (HOP_LEN as f32 / SAMPLE_RATE)
}

/// Computes Kaldi-compatible 80-dim log-Mel filterbanks (`[T, 80]` row-major) from 16 kHz mono PCM
/// for neural speaker models (CAM++, WeSpeaker, ECAPA-TDNN).
///
/// Exact preprocessing matches `torchaudio.compliance.kaldi.fbank(..., num_mel_bins=80,
/// sample_frequency=16000, frame_length=25, frame_shift=10, window_type="povey",
/// preemphasis_coefficient=0.97, remove_dc_offset=True, low_freq=20.0, high_freq=8000.0)`
/// followed by per-utterance cepstral mean normalization (CMN).
///
/// - Filters out silent frames so pauses do not dilute global stats pooling.
/// - When `target_frames > 0`: tiles shorter voiced utterances cyclically to preserve exact frame
///   mean/std statistics (instead of zero-padding), and center-crops longer utterances.
pub fn compute_kaldi_fbank_80(pcm_16k: &[f32], target_frames: usize) -> Option<Vec<f32>> {
    if pcm_16k.len() < FRAME_LEN + HOP_LEN * 8 {
        return None;
    }

    // 1. Scan frames for peak RMS so we keep voiced/active speech and drop dead silence.
    let mut active_starts: Vec<usize> = Vec::new();
    let mut frame_rms: Vec<(usize, f32)> = Vec::new();
    let mut max_rms = 0.0f32;
    let mut pos = 0usize;
    while pos + FRAME_LEN <= pcm_16k.len() {
        let mut sum_sq = 0.0f32;
        for &s in &pcm_16k[pos..pos + FRAME_LEN] {
            let c = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            sum_sq += c * c;
        }
        let r = (sum_sq / FRAME_LEN as f32).sqrt();
        if r > max_rms {
            max_rms = r;
        }
        frame_rms.push((pos, r));
        pos += HOP_LEN;
    }
    if max_rms < 0.003 || frame_rms.is_empty() {
        return None;
    }
    let gate = (max_rms * 0.10).max(0.002);
    for (start, r) in frame_rms {
        if r >= gate {
            active_starts.push(start);
        }
    }
    // Require at least 55 active voiced frames (~0.55s of real speech) so single-syllable
    // interjections ("Oh.", "Uh.") do not get tiled 30x into noisy speaker embeddings.
    if active_starts.len() < 55 {
        return None;
    }

    // Center-crop active frame list BEFORE running FFTs so long utterances (6-15s+) never
    // waste 2x-5x FFT work on frames that will be discarded, and CMN matches the exact window.
    let active_slice: &[usize] = if target_frames > 0 && active_starts.len() > target_frames {
        let offset = (active_starts.len() - target_frames) / 2;
        &active_starts[offset..offset + target_frames]
    } else {
        &active_starts
    };

    // 2-3. Cached Povey window (hann^0.85), contiguous Kaldi 80-band triangular Mel filterbank
    //      (20..8000 Hz), and 256-point complex + real-unpack twiddle tables for 512-pt real FFT.
    const HALF_FFT: usize = FFT_SIZE / 2; // 256
    struct KaldiFbankTables {
        window: [f32; FRAME_LEN],
        filters: Vec<(usize, Vec<f32>)>,
        bit_rev: [u16; HALF_FFT],
        stage_twiddles: Vec<(Vec<f32>, Vec<f32>)>,
        unpack_re: [f32; HALF_FFT],
        unpack_im: [f32; HALF_FFT],
    }
    static TABLES: OnceLock<KaldiFbankTables> = OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        let mut window = [0.0f32; FRAME_LEN];
        for (n, slot) in window.iter_mut().enumerate() {
            let hann = 0.5 - 0.5 * (2.0 * PI * n as f32 / (FRAME_LEN - 1) as f32).cos();
            *slot = hann.max(0.0).powf(0.85);
        }

        // Kaldi Mel formula: 1127 * ln(1 + f / 700).
        let kaldi_mel = |hz: f32| -> f32 { 1127.0 * (1.0 + hz / 700.0).ln() };
        let mel_low = kaldi_mel(20.0);
        let mel_high = kaldi_mel(SAMPLE_RATE * 0.5);
        let mel_delta = (mel_high - mel_low) / (KALDI_FBANK_BINS as f32 + 1.0);
        let bin_hz = SAMPLE_RATE / (FFT_SIZE as f32);

        let filters: Vec<(usize, Vec<f32>)> = (0..KALDI_FBANK_BINS)
            .map(|b| {
                let left_mel = mel_low + (b as f32) * mel_delta;
                let center_mel = mel_low + ((b + 1) as f32) * mel_delta;
                let right_mel = mel_low + ((b + 2) as f32) * mel_delta;
                let mut start_bin = None;
                let mut weights = Vec::new();
                for bin in 0..FFT_BINS {
                    let m = kaldi_mel(bin as f32 * bin_hz);
                    let up = (m - left_mel) / (center_mel - left_mel);
                    let down = (right_mel - m) / (right_mel - center_mel);
                    let w = up.min(down);
                    if w > 0.0 {
                        if start_bin.is_none() {
                            start_bin = Some(bin);
                        }
                        weights.push(w);
                    }
                }
                (start_bin.unwrap_or(0), weights)
            })
            .collect();

        // Bit-reversal table for HALF_FFT = 256.
        let mut bit_rev = [0u16; HALF_FFT];
        let bits = HALF_FFT.trailing_zeros();
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = (i.reverse_bits() >> (usize::BITS - bits)) as u16;
        }

        // Precomputed twiddle tables per butterfly stage of 256-point FFT.
        let mut stage_twiddles = Vec::new();
        let mut len = 2usize;
        while len <= HALF_FFT {
            let half = len >> 1;
            let mut wr = Vec::with_capacity(half);
            let mut wi = Vec::with_capacity(half);
            let base = -2.0 * PI / (len as f32);
            for k in 0..half {
                let angle = base * (k as f32);
                wr.push(angle.cos());
                wi.push(angle.sin());
            }
            stage_twiddles.push((wr, wi));
            len <<= 1;
        }

        // Real-to-complex 512-pt unpack twiddles: exp(-2*pi*i*k / 512) for k=0..256.
        let mut unpack_re = [0.0f32; HALF_FFT];
        let mut unpack_im = [0.0f32; HALF_FFT];
        for k in 0..HALF_FFT {
            let angle = -2.0 * PI * (k as f32) / (FFT_SIZE as f32);
            unpack_re[k] = angle.cos();
            unpack_im[k] = angle.sin();
        }

        KaldiFbankTables {
            window,
            filters,
            bit_rev,
            stage_twiddles,
            unpack_re,
            unpack_im,
        }
    });
    let window = &tables.window;
    let filters = &tables.filters;

    // 4. Extract log-Mel energies for each active frame (scale utterance to nominal 0.15 RMS so
    //    quiet recordings match VoxCeleb/3D-Speaker training levels and never hit the log floor).
    let gain_scale = 0.15 / max_rms.max(1e-5);
    let num_frames = active_slice.len();
    let mut raw_feats = vec![0.0f32; num_frames * KALDI_FBANK_BINS];
    let mut bin_means = [0.0f64; KALDI_FBANK_BINS];
    let mut framed = [0.0f32; FFT_SIZE];
    let mut fft_re = [0.0f32; HALF_FFT];
    let mut fft_im = [0.0f32; HALF_FFT];
    let mut power_spec = [0.0f32; FFT_BINS];

    for (t, &start) in active_slice.iter().enumerate() {
        let slice = &pcm_16k[start..start + FRAME_LEN];
        // Remove DC offset (Kaldi remove_dc_offset=True)
        let mut dc = 0.0f32;
        for &s in slice {
            dc += if s.is_finite() {
                s.clamp(-1.0, 1.0) * gain_scale
            } else {
                0.0
            };
        }
        dc /= FRAME_LEN as f32;

        // Pre-emphasis (0.97) + Povey window
        let mut prev = 0.0f32;
        for i in 0..FRAME_LEN {
            let cur = (if slice[i].is_finite() {
                slice[i].clamp(-1.0, 1.0) * gain_scale
            } else {
                0.0
            }) - dc;
            let pre = if i == 0 { cur - 0.97 * cur } else { cur - 0.97 * prev };
            framed[i] = pre * window[i];
            prev = cur;
        }
        framed[FRAME_LEN..FFT_SIZE].fill(0.0);

        // Pack 512 real samples into 256 complex samples with bit-reversal in a single pass.
        for (i, &rev) in tables.bit_rev.iter().enumerate() {
            let r = rev as usize;
            fft_re[r] = framed[2 * i];
            fft_im[r] = framed[2 * i + 1];
        }

        // 256-point iterative radix-2 complex FFT using precomputed twiddles.
        let mut len = 2usize;
        for (wr, wi) in &tables.stage_twiddles {
            let half = len >> 1;
            let mut blk = 0usize;
            while blk < HALF_FFT {
                for k in 0..half {
                    let i0 = blk + k;
                    let i1 = i0 + half;
                    let w_re = wr[k];
                    let w_im = wi[k];
                    let t_re = w_re * fft_re[i1] - w_im * fft_im[i1];
                    let t_im = w_re * fft_im[i1] + w_im * fft_re[i1];
                    let u_re = fft_re[i0];
                    let u_im = fft_im[i0];
                    fft_re[i0] = u_re + t_re;
                    fft_im[i0] = u_im + t_im;
                    fft_re[i1] = u_re - t_re;
                    fft_im[i1] = u_im - t_im;
                }
                blk += len;
            }
            len <<= 1;
        }

        // Unpack 256-pt complex spectrum into 257-bin real power spectrum.
        let dc_re = fft_re[0] + fft_im[0];
        let nyq_re = fft_re[0] - fft_im[0];
        power_spec[0] = dc_re * dc_re;
        power_spec[HALF_FFT] = nyq_re * nyq_re;
        for k in 1..HALF_FFT {
            let nk = HALF_FFT - k;
            let zr_k = fft_re[k];
            let zi_k = fft_im[k];
            let zr_nk = fft_re[nk];
            let zi_nk = fft_im[nk];
            let even_re = 0.5 * (zr_k + zr_nk);
            let even_im = 0.5 * (zi_k - zi_nk);
            let odd_re = 0.5 * (zi_k + zi_nk);
            let odd_im = 0.5 * (zr_nk - zr_k);
            let w_re = tables.unpack_re[k];
            let w_im = tables.unpack_im[k];
            let x_re = even_re + w_re * odd_re - w_im * odd_im;
            let x_im = even_im + w_re * odd_im + w_im * odd_re;
            power_spec[k] = x_re * x_re + x_im * x_im;
        }

        let row = &mut raw_feats[t * KALDI_FBANK_BINS..(t + 1) * KALDI_FBANK_BINS];
        for (b, (start_bin, weights)) in filters.iter().enumerate() {
            let spec_slice = &power_spec[*start_bin..*start_bin + weights.len()];
            let mut e = 0.0f32;
            for (&p, &w) in spec_slice.iter().zip(weights.iter()) {
                e += p * w;
            }
            let log_e = e.max(f32::EPSILON).ln();
            row[b] = log_e;
            bin_means[b] += log_e as f64;
        }
    }

    // 5. Per-utterance mean subtraction (CMN) — makes log-Mel features strictly gain-invariant.
    let inv_t = 1.0 / (num_frames as f64);
    for mean in &mut bin_means {
        *mean *= inv_t;
    }
    for t in 0..num_frames {
        let row = &mut raw_feats[t * KALDI_FBANK_BINS..(t + 1) * KALDI_FBANK_BINS];
        for b in 0..KALDI_FBANK_BINS {
            row[b] -= bin_means[b] as f32;
        }
    }

    if target_frames == 0 || num_frames == target_frames {
        return Some(raw_feats);
    }

    // 6. Fit fixed-length CoreML input (`[1, target_frames, 80]`):
    //    Longer utterances were already center-cropped before FFT; shorter utterances are
    //    reflect/mirror-tiled (0..T-1, T-2..1, ...) so global mean/std stats pooling stays
    //    accurate without sharp spectral step discontinuities for dilated TDNN layers.
    let mut out = vec![0.0f32; target_frames * KALDI_FBANK_BINS];
    if num_frames == 1 {
        for t in 0..target_frames {
            let src = &raw_feats[0..KALDI_FBANK_BINS];
            let dst = &mut out[t * KALDI_FBANK_BINS..(t + 1) * KALDI_FBANK_BINS];
            dst.copy_from_slice(src);
        }
    } else {
        let period = 2 * (num_frames - 1);
        for t in 0..target_frames {
            let phase = t % period;
            let src_t = if phase < num_frames {
                phase
            } else {
                period - phase
            };
            let src = &raw_feats[src_t * KALDI_FBANK_BINS..(src_t + 1) * KALDI_FBANK_BINS];
            let dst = &mut out[t * KALDI_FBANK_BINS..(t + 1) * KALDI_FBANK_BINS];
            dst.copy_from_slice(src);
        }
    }
    Some(out)
}

/// In-place iterative Cooley-Tukey radix-2 FFT (power-of-two length).
fn fft_radix2_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Butterfly stages
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * PI / (len as f32);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut start = 0usize;
        while start < n {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let t_re = w_re * re[start + k + half] - w_im * im[start + k + half];
                let t_im = w_re * im[start + k + half] + w_im * re[start + k + half];
                re[start + k] = u_re + t_re;
                im[start + k] = u_im + t_im;
                re[start + k + half] = u_re - t_re;
                im[start + k + half] = u_im - t_im;
                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
            start += len;
        }
        len <<= 1;
    }
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

/// Normalized autocorrelation pitch estimator for 16 kHz frames in 75–380 Hz (lags 42..=213).
fn estimate_frame_pitch(frame: &[f32]) -> (Option<f32>, f32) {
    let n = frame.len();
    let min_lag = 42usize; // ~380 Hz
    let max_lag = 213usize.min(n / 2); // ~75 Hz
    if max_lag <= min_lag {
        return (None, 0.0);
    }

    let mut energy = 0.0f32;
    for &s in frame {
        let c = if s.is_finite() { s } else { 0.0 };
        energy += c * c;
    }
    if energy <= 1e-8 {
        return (None, 0.0);
    }

    let mut corrs = [0.0f32; 220];
    let mut global_max = 0.0f32;
    let mut global_lag = 0usize;
    for lag in min_lag..=max_lag {
        let mut dot = 0.0f32;
        let mut e1 = 0.0f32;
        let mut e2 = 0.0f32;
        let limit = n - lag;
        for i in 0..limit {
            let a = if frame[i].is_finite() { frame[i] } else { 0.0 };
            let b = if frame[i + lag].is_finite() {
                frame[i + lag]
            } else {
                0.0
            };
            dot += a * b;
            e1 += a * a;
            e2 += b * b;
        }
        let denom = (e1 * e2).sqrt();
        let corr = if denom > 1e-8 { dot / denom } else { 0.0 };
        corrs[lag] = corr;
        if corr > global_max {
            global_max = corr;
            global_lag = lag;
        }
    }

    if global_max < 0.35 || global_lag == 0 {
        return (None, global_max.max(0.0));
    }

    // Octave-error prevention (YIN / McLeod style): select the shortest lag (highest fundamental
    // frequency) that reaches a local peak >= 90% of the global autocorrelation maximum, rather
    // than accidentally jumping to 2*T or 3*T subharmonics.
    let peak_floor = (global_max * 0.90).max(0.35);
    let mut chosen_lag = global_lag;
    for lag in (min_lag + 1)..max_lag {
        let c = corrs[lag];
        if c >= peak_floor && c >= corrs[lag - 1] && c >= corrs[lag + 1] {
            chosen_lag = lag;
            break;
        }
    }

    (Some(SAMPLE_RATE / chosen_lag as f32), global_max)
}

/// Reserved canonical ID & display name for the primary device owner's voiceprint
/// ("Own-Voice Print" / Voice Lock). Excluded automatically from remote call speaker recall.
pub const OWNER_VOICEPRINT_ID: &str = "__owner_me__";
pub const OWNER_VOICEPRINT_NAME: &str = "Me";
/// Default cosine-similarity threshold for `coreml-campplus-v1` owner verification
/// (generous below same-speaker 0.66–0.91 while cleanly above different-speaker 0.26–0.35).
pub const DEFAULT_OWNER_VOICE_LOCK_THRESHOLD: f32 = 0.38;
/// Minimum 16 kHz mono samples (0.50 s) required before running neural owner verification.
pub const OWNER_VERIFY_MIN_SAMPLES: usize = 8_000;

/// Merges a newly captured L2-normalized embedding into an optional existing voiceprint centroid.
///
/// Uses a bounded weighted average (weight capped at 12 samples so later samples can still refine
/// the voiceprint gently) and re-normalizes to unit L2 norm. Returns `None` if `new_emb` is empty,
/// non-finite, or near-zero.
pub fn merge_voiceprint_centroid(
    existing: Option<(&[f32], u32)>,
    new_emb: &[f32],
) -> Option<(Vec<f32>, u32)> {
    if new_emb.is_empty() || !new_emb.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut norm_new = new_emb.to_vec();
    if !l2_normalize(&mut norm_new) {
        return None;
    }

    if let Some((old_emb, old_count)) = existing {
        if old_count > 0
            && old_emb.len() == norm_new.len()
            && old_emb.iter().all(|v| v.is_finite())
        {
            let mut merged = old_emb.to_vec();
            if l2_normalize(&mut merged) {
                let weight = (old_count.min(12)) as f32;
                for (c, &e) in merged.iter_mut().zip(norm_new.iter()) {
                    *c = (*c * weight + e) / (weight + 1.0);
                }
                if l2_normalize(&mut merged) {
                    return Some((merged, old_count.saturating_add(1)));
                }
            }
        }
    }

    Some((norm_new, 1))
}

/// Decision produced by `verify_owner_embedding` for a live mic utterance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OwnerVerifyOutcome {
    Accept {
        similarity: f32,
        rival_similarity: Option<f32>,
    },
    Reject {
        similarity: f32,
        rival_similarity: Option<f32>,
    },
}

impl OwnerVerifyOutcome {
    pub fn is_accepted(&self) -> bool {
        matches!(self, Self::Accept { .. })
    }

    pub fn similarity(&self) -> f32 {
        match *self {
            Self::Accept { similarity, .. } | Self::Reject { similarity, .. } => similarity,
        }
    }

    pub fn rival_similarity(&self) -> Option<f32> {
        match *self {
            Self::Accept {
                rival_similarity, ..
            }
            | Self::Reject {
                rival_similarity, ..
            } => rival_similarity,
        }
    }
}

/// Verifies whether a mic embedding belongs to the enrolled device owner rather than background
/// TV/YouTube playback or another person in the room.
///
/// - Rejects when `cosine_similarity(owner_emb, candidate_emb) < threshold`.
/// - When `active_remote_embeddings` are supplied (e.g., active YouTube/call speakers tracked by
///   `CallDiarizer`), also rejects if a remote speaker matches strongly (`>= 0.42`) AND beats the
///   owner by a clear margin (`rival_similarity > similarity + 0.08`).
pub fn verify_owner_embedding(
    owner_emb: &[f32],
    candidate_emb: &[f32],
    threshold: f32,
    active_remote_embeddings: &[&[f32]],
) -> OwnerVerifyOutcome {
    let clamped_threshold = if threshold.is_finite() {
        threshold.clamp(0.20, 0.85)
    } else {
        DEFAULT_OWNER_VOICE_LOCK_THRESHOLD
    };
    let similarity = cosine_similarity(owner_emb, candidate_emb);
    let rival_similarity = active_remote_embeddings
        .iter()
        .filter(|r| r.len() == candidate_emb.len() && !r.is_empty())
        .map(|r| cosine_similarity(candidate_emb, r))
        .fold(None::<f32>, |acc, s| {
            Some(acc.map_or(s, |prev| prev.max(s)))
        });

    if similarity < clamped_threshold {
        return OwnerVerifyOutcome::Reject {
            similarity,
            rival_similarity,
        };
    }

    if let Some(rival) = rival_similarity {
        if rival >= 0.42 && rival > similarity + 0.08 {
            return OwnerVerifyOutcome::Reject {
                similarity,
                rival_similarity: Some(rival),
            };
        }
    }

    OwnerVerifyOutcome::Accept {
        similarity,
        rival_similarity,
    }
}

/// Persistent named speaker voiceprint (just a compact float vector, ~80–768 bytes, no raw audio).
#[derive(Debug, Clone, PartialEq)]
pub struct SavedVoiceprint {
    pub id: String,
    pub name: String,
    pub backend_id: String,
    pub embedding: Vec<f32>,
    pub sample_count: u32,
}

/// Live speaker cluster tracked during a Record Mode session.
#[derive(Debug, Clone)]
pub struct SpeakerCluster {
    pub id: String,
    pub label: String,
    pub color_idx: u8,
    pub backend_id: String,
    pub centroid: Vec<f32>,
    pub sample_count: u32,
    pub speech_secs: f32,
    pub saved_profile_id: Option<String>,
    /// Optional media/video/meeting scope (e.g. `"youtube:abc123"`) so switching Chrome tabs to a
    /// different video automatically isolates speakers instead of merging into the previous video.
    pub source_scope: Option<String>,
    last_assigned_seq: u64,
}

/// Result of assigning a remote utterance to a speaker cluster.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerAssignment {
    pub speaker_id: String,
    pub label: String,
    pub color_idx: u8,
    pub similarity: f32,
    pub is_new: bool,
}

/// Per-speaker talk-time summary for live analytics.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerTalkStat {
    pub speaker_id: String,
    pub label: String,
    pub color_idx: u8,
    pub speech_secs: f32,
    pub ratio: f32,
}

/// Deterministic, collision-free voiceprint ID scoped to `(backend_id, normalized_name)`.
/// Works for both ASCII and non-ASCII names (e.g. CJK, Cyrillic, accented Latin).
fn stable_voiceprint_id(backend_id: &str, normalized_name_lower: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in backend_id.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash ^= 0xff;
    hash = hash.wrapping_mul(0x100000001b3);
    for &b in normalized_name_lower.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let slug: String = normalized_name_lower
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        format!("vp-{hash:016x}")
    } else {
        let short_slug: String = trimmed.chars().take(24).collect();
        format!("vp-{short_slug}-{:08x}", (hash & 0xffff_ffff) as u32)
    }
}

/// Online cosine-similarity speaker diarizer with cross-call voiceprint recall,
/// click-to-rename, and live cluster merging.
#[derive(Debug, Clone)]
pub struct SpeakerClusterer {
    backend_id: String,
    threshold: f32,
    max_speakers: usize,
    next_speaker_num: u32,
    clusters: Vec<SpeakerCluster>,
    saved_profiles: Vec<SavedVoiceprint>,
    user_speech_secs: f32,
    active_source_scope: Option<String>,
    assign_seq: u64,
}

impl SpeakerClusterer {
    pub fn new(backend_id: impl Into<String>, threshold: f32, max_speakers: usize) -> Self {
        Self {
            backend_id: backend_id.into(),
            threshold: threshold.clamp(0.30, 0.99),
            max_speakers: max_speakers.clamp(2, 16),
            next_speaker_num: 1,
            clusters: Vec::new(),
            saved_profiles: Vec::new(),
            user_speech_secs: 0.0,
            active_source_scope: None,
            assign_seq: 1,
        }
    }

    pub fn backend_id(&self) -> &str {
        &self.backend_id
    }

    pub fn active_source_scope(&self) -> Option<&str> {
        self.active_source_scope.as_deref()
    }

    /// Updates the active media/video/meeting source scope. Returns `true` if the scope changed.
    /// When the scope changes (e.g., switching Chrome tabs from Video A to Video B), subsequent
    /// [`Self::assign`] calls only match clusters created within the new scope, automatically
    /// starting a fresh speaker for the new video while still recognizing Video A's speakers if
    /// the user switches back to Tab A.
    pub fn set_source_scope(&mut self, scope: Option<String>) -> bool {
        let normalized = scope.and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });
        if self.active_source_scope == normalized {
            return false;
        }
        self.active_source_scope = normalized;
        true
    }

    /// Returns the most recently assigned speaker belonging to the active source scope (if any).
    /// Returns `None` immediately after switching to a new video/tab so short unembeddable chunks
    /// never inherit the previous video's speaker.
    pub fn last_speaker_in_active_scope(&self) -> Option<(String, String, Option<u8>)> {
        self.clusters
            .iter()
            .filter(|c| c.source_scope == self.active_source_scope)
            .max_by_key(|c| c.last_assigned_seq)
            .map(|c| (c.id.clone(), c.label.clone(), Some(c.color_idx)))
    }

    pub fn clusters(&self) -> &[SpeakerCluster] {
        &self.clusters
    }

    pub fn saved_voiceprint_by_id(&self, id: &str) -> Option<SavedVoiceprint> {
        self.saved_profiles.iter().find(|p| p.id == id).cloned()
    }

    /// Loads saved cross-call voiceprints (filtered to the active embedding backend, finite vectors,
    /// and excluding the reserved device-owner voiceprint so remote speakers are never mislabeled "Me").
    pub fn load_saved_voiceprints(&mut self, profiles: Vec<SavedVoiceprint>) {
        self.saved_profiles = profiles
            .into_iter()
            .filter(|p| {
                p.id != OWNER_VOICEPRINT_ID
                    && p.backend_id == self.backend_id
                    && !p.embedding.is_empty()
                    && p.embedding.iter().all(|v| v.is_finite())
            })
            .collect();
    }

    /// Clears active session clusters while keeping saved cross-call voiceprints loaded.
    pub fn reset_session(&mut self) {
        self.clusters.clear();
        self.next_speaker_num = 1;
        self.user_speech_secs = 0.0;
        self.assign_seq = 1;
    }

    pub fn record_user_speech_secs(&mut self, secs: f32) {
        if secs.is_finite() && secs > 0.0 {
            self.user_speech_secs += secs;
        }
    }

    /// Assigns an L2-normalized embedding from a remote (`System`) utterance to an existing
    /// speaker cluster, a recognized saved voiceprint, or a newly created `Speaker N` cluster.
    pub fn assign(&mut self, embedding: &[f32], duration_secs: f32) -> SpeakerAssignment {
        let mut norm_emb = embedding.to_vec();
        l2_normalize(&mut norm_emb);
        let dur = if duration_secs.is_finite() && duration_secs > 0.0 {
            duration_secs
        } else {
            0.0
        };

        // 1. Check active session clusters within the active source scope first.
        let mut best_cluster: Option<(usize, f32)> = None;
        let mut same_scope_count = 0usize;
        for (idx, cluster) in self.clusters.iter().enumerate() {
            if cluster.source_scope != self.active_source_scope {
                continue;
            }
            same_scope_count += 1;
            let sim = cosine_similarity(&norm_emb, &cluster.centroid);
            if best_cluster.map(|(_, b)| sim > b).unwrap_or(true) {
                best_cluster = Some((idx, sim));
            }
        }

        if let Some((idx, sim)) = best_cluster {
            // Short utterances (<1.8s of active speech, e.g. interjections or clipped Whisper
            // clauses) naturally exhibit ~0.10-0.15 higher embedding variance on neural speaker
            // encoders (CAM++ / ECAPA-TDNN). Require a wider margin before spawning a brand-new
            // speaker from a short turn, while only updating the cluster centroid when similarity
            // clears the full threshold so noisy snippets never drift the voiceprint.
            // Also protect cold-start clusters seeded by a single short phrase (<2.0s) so an intro
            // like "Hey guys!" does not immediately spawn a duplicate speaker on the next sentence.
            let is_weak_seed = self.clusters[idx].sample_count == 1
                && self.clusters[idx].speech_secs < 2.0
                && dur >= 2.0;
            let effective_threshold = if dur > 0.0 && dur < 1.8 {
                (self.threshold - 0.10).max(0.28)
            } else if is_weak_seed {
                (self.threshold - 0.08).max(0.28)
            } else {
                self.threshold
            };
            if sim >= effective_threshold || same_scope_count >= self.max_speakers {
                let seq = self.assign_seq;
                self.assign_seq = self.assign_seq.saturating_add(1);
                let cluster = &mut self.clusters[idx];
                // Only blend into the cluster centroid when the match actually meets full threshold
                // (or when a strong longer utterance upgrades a single short cold-start seed AND
                // still clears the relaxed weak-seed threshold — never on max_speakers overflow).
                if sim >= self.threshold || (is_weak_seed && sim >= effective_threshold) {
                    // Weighted running average capped at weight 12 so the centroid stays adaptable.
                    let weight = if is_weak_seed {
                        0.4
                    } else {
                        (cluster.sample_count.min(12)) as f32
                    };
                    for (c, &e) in cluster.centroid.iter_mut().zip(norm_emb.iter()) {
                        *c = (*c * weight + e) / (weight + 1.0);
                    }
                    l2_normalize(&mut cluster.centroid);
                    cluster.sample_count = cluster.sample_count.saturating_add(1);
                }
                cluster.speech_secs += dur;
                cluster.last_assigned_seq = seq;
                return SpeakerAssignment {
                    speaker_id: cluster.id.clone(),
                    label: cluster.label.clone(),
                    color_idx: cluster.color_idx,
                    similarity: sim,
                    is_new: false,
                };
            }
        }

        // 2. Check saved cross-call voiceprints (skip profiles already instantiated in this scope).
        let mut best_saved: Option<(usize, f32)> = None;
        for (idx, prof) in self.saved_profiles.iter().enumerate() {
            if self.clusters.iter().any(|c| {
                c.source_scope == self.active_source_scope
                    && c.saved_profile_id.as_deref() == Some(prof.id.as_str())
            }) {
                continue;
            }
            let sim = cosine_similarity(&norm_emb, &prof.embedding);
            if best_saved.map(|(_, b)| sim > b).unwrap_or(true) {
                best_saved = Some((idx, sim));
            }
        }

        let num = self.next_speaker_num;
        self.next_speaker_num = self.next_speaker_num.saturating_add(1);
        let color_idx = ((num.saturating_sub(1)) % 6) as u8;
        let id = format!("spk-{num}");
        let seq = self.assign_seq;
        self.assign_seq = self.assign_seq.saturating_add(1);

        if let Some((p_idx, sim)) = best_saved {
            if sim >= self.threshold {
                let prof = &self.saved_profiles[p_idx];
                let mut centroid = prof.embedding.clone();
                // Blend saved centroid gently with today's mic/call conditions (0.8 / 0.2).
                for (c, &e) in centroid.iter_mut().zip(norm_emb.iter()) {
                    *c = *c * 0.8 + e * 0.2;
                }
                l2_normalize(&mut centroid);
                let label = prof.name.clone();
                let saved_id = prof.id.clone();
                self.clusters.push(SpeakerCluster {
                    id: id.clone(),
                    label: label.clone(),
                    color_idx,
                    backend_id: self.backend_id.clone(),
                    centroid,
                    sample_count: 1,
                    speech_secs: dur,
                    saved_profile_id: Some(saved_id),
                    source_scope: self.active_source_scope.clone(),
                    last_assigned_seq: seq,
                });
                return SpeakerAssignment {
                    speaker_id: id,
                    label,
                    color_idx,
                    similarity: sim,
                    is_new: true,
                };
            }
        }

        // 3. Spawn a fresh anonymous speaker cluster ("Speaker 1", "Speaker 2", ...).
        let label = format!("Speaker {num}");
        self.clusters.push(SpeakerCluster {
            id: id.clone(),
            label: label.clone(),
            color_idx,
            backend_id: self.backend_id.clone(),
            centroid: norm_emb,
            sample_count: 1,
            speech_secs: dur,
            saved_profile_id: None,
            source_scope: self.active_source_scope.clone(),
            last_assigned_seq: seq,
        });
        SpeakerAssignment {
            speaker_id: id,
            label,
            color_idx,
            similarity: best_cluster.map(|(_, s)| s).unwrap_or(0.0),
            is_new: true,
        }
    }

    /// Renames a speaker cluster in place and returns a [`SavedVoiceprint`] so the host can
    /// persist it for automatic recognition in future calls.
    pub fn rename_speaker(&mut self, speaker_id: &str, new_label: &str) -> Option<SavedVoiceprint> {
        let clean = new_label.trim();
        if clean.is_empty() {
            return None;
        }
        let cluster_idx = self.clusters.iter().position(|c| c.id == speaker_id)?;
        let backend_id = self.clusters[cluster_idx].backend_id.clone();
        let clean_lower = clean.to_lowercase();

        // Only reuse an existing profile ID when it belongs to the same person (same backend + name).
        // Never reuse a previous speaker's `saved_profile_id` when correcting a false auto-match
        // (e.g., renaming a misidentified "Sarah" cluster to "Emily" must NOT overwrite Sarah's profile).
        let profile_id = self
            .saved_profiles
            .iter()
            .find(|p| p.backend_id == backend_id && p.name.to_lowercase() == clean_lower)
            .map(|p| p.id.clone())
            .unwrap_or_else(|| stable_voiceprint_id(&backend_id, &clean_lower));

        let cluster = &mut self.clusters[cluster_idx];
        cluster.label = clean.to_string();
        cluster.saved_profile_id = Some(profile_id.clone());
        let vp = SavedVoiceprint {
            id: profile_id,
            name: clean.to_string(),
            backend_id,
            embedding: cluster.centroid.clone(),
            sample_count: cluster.sample_count,
        };
        // Update in-memory saved_profiles cache (dedup by id or same-backend name).
        self.saved_profiles.retain(|p| {
            !(p.backend_id == vp.backend_id
                && (p.id == vp.id || p.name.to_lowercase() == clean_lower))
        });
        self.saved_profiles.push(vp.clone());
        Some(vp)
    }

    /// Merges `source_id` into `target_id` (weighted centroid merge + talk-time sum), returning the
    /// surviving target label & updated voiceprint if persisted.
    pub fn merge_speakers(
        &mut self,
        source_id: &str,
        target_id: &str,
    ) -> Option<(String, Option<SavedVoiceprint>)> {
        if source_id == target_id {
            return None;
        }
        let src_pos = self.clusters.iter().position(|c| c.id == source_id)?;
        let tgt_exists = self.clusters.iter().any(|c| c.id == target_id);
        if !tgt_exists {
            return None;
        }
        let src = self.clusters.remove(src_pos);
        let tgt = self.clusters.iter_mut().find(|c| c.id == target_id)?;

        let w_tgt = tgt.sample_count.max(1) as f32;
        let w_src = src.sample_count.max(1) as f32;
        let denom = w_tgt + w_src;
        if tgt.centroid.len() == src.centroid.len() {
            for (t, &s) in tgt.centroid.iter_mut().zip(src.centroid.iter()) {
                *t = (*t * w_tgt + s * w_src) / denom;
            }
            l2_normalize(&mut tgt.centroid);
        }
        tgt.sample_count = tgt.sample_count.saturating_add(src.sample_count);
        tgt.speech_secs += src.speech_secs;

        let updated_vp = tgt.saved_profile_id.as_ref().map(|pid| SavedVoiceprint {
            id: pid.clone(),
            name: tgt.label.clone(),
            backend_id: tgt.backend_id.clone(),
            embedding: tgt.centroid.clone(),
            sample_count: tgt.sample_count,
        });
        let label = tgt.label.clone();
        if let Some(ref vp) = updated_vp {
            if let Some(existing) = self.saved_profiles.iter_mut().find(|p| p.id == vp.id) {
                *existing = vp.clone();
            }
        }
        Some((label, updated_vp))
    }

    /// Returns per-speaker talk-time breakdown (including `You` when mic speech has been recorded).
    pub fn talk_stats(&self) -> Vec<SpeakerTalkStat> {
        let total: f32 = self.user_speech_secs
            + self.clusters.iter().map(|c| c.speech_secs).sum::<f32>();
        let mut out = Vec::new();
        if self.user_speech_secs > 0.0 {
            out.push(SpeakerTalkStat {
                speaker_id: "you".to_string(),
                label: "You".to_string(),
                color_idx: 255,
                speech_secs: self.user_speech_secs,
                ratio: if total > 0.0 {
                    self.user_speech_secs / total
                } else {
                    0.0
                },
            });
        }
        for c in &self.clusters {
            out.push(SpeakerTalkStat {
                speaker_id: c.id.clone(),
                label: c.label.clone(),
                color_idx: c.color_idx,
                speech_secs: c.speech_secs,
                ratio: if total > 0.0 {
                    c.speech_secs / total
                } else {
                    0.0
                },
            });
        }
        out
    }
}

/// Timestamped STT text segment within a finalized 16 kHz PCM chunk (milliseconds from chunk start).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimedTextSegment {
    pub start_ms: u32,
    pub end_ms: u32,
    pub text: String,
}

/// Final speaker-attributed turn produced by [`diarize_timed_turns`].
#[derive(Debug, Clone, PartialEq)]
pub struct DiarizedTurn {
    pub text: String,
    pub speaker_id: Option<String>,
    pub speaker_label: Option<String>,
    pub speaker_color: Option<u8>,
    pub similarity: f32,
    pub is_new: bool,
    pub dur_secs: f32,
}

/// Splits a multi-segment STT chunk by speaker identity and coalesces consecutive
/// segments belonging to the same speaker into clean transcript bubbles.
#[allow(clippy::too_many_arguments)]
pub fn diarize_timed_turns(
    embedder: &dyn SpeakerEmbedder,
    diarizer: &mut SpeakerClusterer,
    pcm_16k: &[f32],
    timed_segments: &[TimedTextSegment],
    fallback_text: &str,
    prev_line: &str,
    full_chunk_emb: Option<&[f32]>,
    fallback_last_speaker: Option<(String, String, Option<u8>)>,
) -> Vec<DiarizedTurn> {
    let single_turn = |text: String,
                       emb_opt: Option<Vec<f32>>,
                       dur_secs: f32,
                       diarizer: &mut SpeakerClusterer,
                       fallback_last: &Option<(String, String, Option<u8>)>|
     -> DiarizedTurn {
        if let Some(emb) = emb_opt {
            let a = diarizer.assign(&emb, dur_secs);
            DiarizedTurn {
                text,
                speaker_id: Some(a.speaker_id),
                speaker_label: Some(a.label),
                speaker_color: Some(a.color_idx),
                similarity: a.similarity,
                is_new: a.is_new,
                dur_secs,
            }
        } else if let Some((id, label, color)) = fallback_last.clone() {
            DiarizedTurn {
                text,
                speaker_id: Some(id),
                speaker_label: Some(label),
                speaker_color: color,
                similarity: 0.0,
                is_new: false,
                dur_secs,
            }
        } else {
            DiarizedTurn {
                text,
                speaker_id: None,
                speaker_label: None,
                speaker_color: None,
                similarity: 0.0,
                is_new: false,
                dur_secs,
            }
        }
    };

    if timed_segments.len() >= 2 {
        let mut cleaned_segs: Vec<(u32, u32, String)> = Vec::with_capacity(timed_segments.len());
        let mut deduped_first = false;
        for seg in timed_segments {
            let raw = seg.text.trim();
            if is_record_stt_noise(raw) {
                continue;
            }
            let text = if !deduped_first {
                deduped_first = true;
                dedup_overlap_prefix(prev_line, raw)
            } else {
                raw.to_string()
            };
            if is_record_stt_noise(&text) {
                continue;
            }
            cleaned_segs.push((seg.start_ms, seg.end_ms, text));
        }

        if cleaned_segs.len() >= 2 {
            type AssignedTurnSpeaker = (String, String, u8, f32, bool);
            let mut raw_turns: Vec<(String, f32, Option<AssignedTurnSpeaker>)> =
                Vec::with_capacity(cleaned_segs.len());
            for (start_ms, end_ms, text) in cleaned_segs {
                let start_idx = ((start_ms as usize).saturating_mul(16)).min(pcm_16k.len());
                let end_idx = ((end_ms as usize).saturating_mul(16)).min(pcm_16k.len());
                let slice = if end_idx > start_idx {
                    &pcm_16k[start_idx..end_idx]
                } else {
                    &[]
                };
                let dur_secs = estimate_active_speech_secs(slice).max(0.1);
                // Only run independent per-turn embedding when the segment has >=0.75s of audio;
                // shorter micro-clauses inherit the adjacent speaker so brief interjections never
                // create spurious speaker clusters.
                let assigned = if slice.len() >= 12_000 {
                    embedder.embed(slice).map(|emb| {
                        let a = diarizer.assign(&emb, dur_secs);
                        (a.speaker_id, a.label, a.color_idx, a.similarity, a.is_new)
                    })
                } else {
                    None
                };
                raw_turns.push((text, dur_secs, assigned));
            }

            // Fill any short segment whose slice lacked enough voiced frames to embed:
            // inherit from the nearest preceding assigned turn, else nearest following turn,
            // else fall back to full-chunk embedding / last remote speaker.
            let any_assigned = raw_turns.iter().any(|(_, _, a)| a.is_some());
            if !any_assigned {
                let full_dur = estimate_active_speech_secs(pcm_16k).max(0.1);
                let emb = full_chunk_emb
                    .map(|e| e.to_vec())
                    .or_else(|| embedder.embed(pcm_16k));
                let joined = raw_turns
                    .into_iter()
                    .map(|(t, _, _)| t)
                    .collect::<Vec<_>>()
                    .join(" ");
                return vec![single_turn(
                    joined,
                    emb,
                    full_dur,
                    diarizer,
                    &fallback_last_speaker,
                )];
            }

            // Forward-fill missing assignments.
            let mut last_seen: Option<(String, String, u8)> = None;
            for (_, _, assigned) in &mut raw_turns {
                if let Some((id, label, color, _, _)) = assigned.as_ref() {
                    last_seen = Some((id.clone(), label.clone(), *color));
                } else if let Some((id, label, color)) = last_seen.clone() {
                    *assigned = Some((id, label, color, 0.0, false));
                }
            }
            // Backward-fill any leading unassigned segments.
            let mut next_seen: Option<(String, String, u8)> = None;
            for (_, _, assigned) in raw_turns.iter_mut().rev() {
                if let Some((id, label, color, _, _)) = assigned.as_ref() {
                    next_seen = Some((id.clone(), label.clone(), *color));
                } else if let Some((id, label, color)) = next_seen.clone() {
                    *assigned = Some((id, label, color, 0.0, false));
                }
            }

            // Coalesce consecutive turns belonging to the same speaker into one bubble.
            let mut merged: Vec<DiarizedTurn> = Vec::with_capacity(raw_turns.len());
            for (text, dur_secs, assigned) in raw_turns {
                let (sid, slabel, scolor, sim, is_new) = match assigned {
                    Some((id, label, color, sim, is_new)) => {
                        (Some(id), Some(label), Some(color), sim, is_new)
                    }
                    None => (None, None, None, 0.0, false),
                };
                if let Some(prev) = merged.last_mut() {
                    if prev.speaker_id == sid && sid.is_some() {
                        prev.text.push(' ');
                        prev.text.push_str(&text);
                        prev.dur_secs += dur_secs;
                        if sim > prev.similarity {
                            prev.similarity = sim;
                        }
                        prev.is_new = prev.is_new || is_new;
                        continue;
                    }
                }
                merged.push(DiarizedTurn {
                    text,
                    speaker_id: sid,
                    speaker_label: slabel,
                    speaker_color: scolor,
                    similarity: sim,
                    is_new,
                    dur_secs,
                });
            }
            return merged;
        }
    }

    let raw_cleaned = fallback_text.trim();
    if is_record_stt_noise(raw_cleaned) {
        return Vec::new();
    }
    let cleaned = dedup_overlap_prefix(prev_line, raw_cleaned);
    if is_record_stt_noise(&cleaned) {
        return Vec::new();
    }
    let dur_secs = estimate_active_speech_secs(pcm_16k).max(0.1);
    let emb = full_chunk_emb
        .map(|e| e.to_vec())
        .or_else(|| embedder.embed(pcm_16k));
    vec![single_turn(
        cleaned,
        emb,
        dur_secs,
        diarizer,
        &fallback_last_speaker,
    )]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthesizes a voiced harmonic speaker signal with distinct fundamental frequency (`f0_hz`)
    /// and vocal-tract formant emphasis (`formant_hz`) at 16 kHz.
    fn synth_voice(f0_hz: f32, formant_hz: f32, secs: f32, amp: f32) -> Vec<f32> {
        let n = (secs * 16_000.0) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                // Modulate slightly so frames look like natural syllables
                let env = 0.65 + 0.35 * (2.0 * PI * 3.5 * t).sin();
                let mut s = 0.0f32;
                for h in 1..=14 {
                    let freq = f0_hz * h as f32;
                    if freq >= 7_200.0 {
                        break;
                    }
                    // Resonant formant peak around `formant_hz`
                    let dist = (freq - formant_hz) / 450.0;
                    let gain = (1.0 / (1.0 + dist * dist)) + 0.15 / (h as f32);
                    s += gain * (2.0 * PI * freq * t).sin();
                }
                (amp * env * s * 0.25).clamp(-1.0, 1.0)
            })
            .collect()
    }

    #[test]
    fn acoustic_embedder_separates_two_distinct_voices_invariant_to_volume() {
        let embedder = AcousticVoiceprintEmbedder;

        let spk_a_loud = synth_voice(115.0, 700.0, 2.0, 0.70);
        let spk_a_quiet = synth_voice(118.0, 720.0, 2.0, 0.18);
        let spk_b_norm = synth_voice(235.0, 1850.0, 2.0, 0.45);
        let spk_b_quiet = synth_voice(240.0, 1800.0, 2.0, 0.15);

        let ea1 = embedder.embed(&spk_a_loud).expect("emb a1");
        let ea2 = embedder.embed(&spk_a_quiet).expect("emb a2");
        let eb1 = embedder.embed(&spk_b_norm).expect("emb b1");
        let eb2 = embedder.embed(&spk_b_quiet).expect("emb b2");

        let sim_aa = cosine_similarity(&ea1, &ea2);
        let sim_bb = cosine_similarity(&eb1, &eb2);
        let sim_ab = cosine_similarity(&ea1, &eb1);

        assert!(
            sim_aa > 0.90,
            "same speaker A at different volumes should match closely, got {sim_aa:.3}"
        );
        assert!(
            sim_bb > 0.90,
            "same speaker B at different volumes should match closely, got {sim_bb:.3}"
        );
        assert!(
            sim_ab < 0.80,
            "distinct speakers A vs B should have lower similarity, got {sim_ab:.3}"
        );

        let mut clusterer = SpeakerClusterer::new(
            embedder.backend_id(),
            embedder.default_threshold(),
            8,
        );
        let r1 = clusterer.assign(&ea1, 2.0);
        let r2 = clusterer.assign(&eb1, 2.0);
        let r3 = clusterer.assign(&ea2, 2.0);
        let r4 = clusterer.assign(&eb2, 2.0);

        assert_eq!(r1.label, "Speaker 1");
        assert_eq!(r2.label, "Speaker 2");
        assert_eq!(r3.speaker_id, r1.speaker_id);
        assert_eq!(r4.speaker_id, r2.speaker_id);
        assert_eq!(clusterer.clusters().len(), 2);
    }

    #[test]
    fn neural_192d_clusterer_supports_cross_call_recall_rename_and_merge() {
        let make_basis = |axis: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; 192];
            v[axis] = 1.0;
            v[(axis + 1) % 192] = 0.2;
            l2_normalize(&mut v);
            v
        };

        let sarah_emb = make_basis(10);
        let alex_emb = make_basis(60);
        let alex_variant = {
            let mut v = make_basis(60);
            v[62] = 0.35; // slight acoustic shift -> initially separate cluster if strict
            l2_normalize(&mut v);
            v
        };

        // Call #1: assign, rename Speaker 1 -> Sarah, save voiceprint
        let mut call1 = SpeakerClusterer::new("coreml-wespeaker-v1", 0.65, 6);
        let a1 = call1.assign(&sarah_emb, 4.0);
        let a2 = call1.assign(&alex_emb, 3.0);
        assert_eq!(a1.label, "Speaker 1");
        assert_eq!(a2.label, "Speaker 2");

        let saved_sarah = call1
            .rename_speaker(&a1.speaker_id, "Sarah")
            .expect("rename returns saved voiceprint");
        assert_eq!(saved_sarah.name, "Sarah");

        // Call #2: brand-new session pre-loaded with Sarah's saved voiceprint auto-recognizes her!
        let mut call2 = SpeakerClusterer::new("coreml-wespeaker-v1", 0.65, 6);
        call2.load_saved_voiceprints(vec![saved_sarah]);
        let mut sarah_call2_emb = sarah_emb.clone();
        sarah_call2_emb[12] = 0.15;
        l2_normalize(&mut sarah_call2_emb);

        let rec = call2.assign(&sarah_call2_emb, 5.0);
        assert_eq!(rec.label, "Sarah");
        assert!(rec.is_new);

        // Merge test: suppose a noisy speaker spawns a second cluster and user merges it
        let mut merge_clusterer = SpeakerClusterer::new("coreml-wespeaker-v1", 0.96, 6);
        let s1 = merge_clusterer.assign(&alex_emb, 3.0);
        let s2 = merge_clusterer.assign(&alex_variant, 2.0);
        assert_ne!(s1.speaker_id, s2.speaker_id);
        merge_clusterer.rename_speaker(&s1.speaker_id, "Alex");
        let (merged_label, _) = merge_clusterer
            .merge_speakers(&s2.speaker_id, &s1.speaker_id)
            .expect("merge succeeds");
        assert_eq!(merged_label, "Alex");
        assert_eq!(merge_clusterer.clusters().len(), 1);
        assert!((merge_clusterer.clusters()[0].speech_secs - 5.0).abs() < 1e-4);
    }

    #[test]
    fn clusterer_caps_max_speakers_and_computes_talk_stats() {
        let mut clusterer = SpeakerClusterer::new("coreml-v1", 0.80, 2);
        let mut v0 = vec![0.0f32; 32];
        v0[0] = 1.0;
        let mut v1 = vec![0.0f32; 32];
        v1[10] = 1.0;
        let mut v_overflow = vec![0.0f32; 32];
        v_overflow[20] = 1.0;

        clusterer.assign(&v0, 2.0);
        clusterer.assign(&v1, 2.0);
        let before_c0 = clusterer.clusters()[0].centroid.clone();
        let before_c1 = clusterer.clusters()[1].centroid.clone();
        clusterer.assign(&v_overflow, 2.0);

        assert_eq!(clusterer.clusters().len(), 2, "must not exceed max_speakers=2");
        // Overflow assignment below threshold must NOT poison existing centroids or inflate sample_count.
        assert_eq!(clusterer.clusters()[0].centroid, before_c0);
        assert_eq!(clusterer.clusters()[1].centroid, before_c1);
        assert_eq!(clusterer.clusters()[0].sample_count, 1);
        assert_eq!(clusterer.clusters()[1].sample_count, 1);

        clusterer.record_user_speech_secs(4.0);
        let stats = clusterer.talk_stats();
        assert_eq!(stats.len(), 3);
        let ratio_sum: f32 = stats.iter().map(|s| s.ratio).sum();
        assert!((ratio_sum - 1.0).abs() < 1e-4);
        assert_eq!(stats[0].label, "You");
        assert!((stats[0].ratio - 0.4).abs() < 1e-4);
    }

    #[test]
    fn rename_speaker_handles_non_ascii_and_does_not_clobber_false_match_profile() {
        let mut e1 = vec![0.0f32; 16];
        e1[0] = 1.0;
        let mut e2 = vec![0.0f32; 16];
        e2[4] = 1.0;

        let mut clusterer = SpeakerClusterer::new("coreml-v1", 0.70, 6);
        let a1 = clusterer.assign(&e1, 2.0);
        let a2 = clusterer.assign(&e2, 2.0);

        let vp_zh1 = clusterer.rename_speaker(&a1.speaker_id, "张伟").unwrap();
        let vp_zh2 = clusterer.rename_speaker(&a2.speaker_id, "李娜").unwrap();
        assert_ne!(
            vp_zh1.id, vp_zh2.id,
            "distinct non-ASCII speaker names must not collide on voiceprint id"
        );

        // False auto-match correction: renaming an auto-matched "Sarah" cluster to "Emily"
        // must keep Sarah's saved voiceprint intact under Sarah's ID.
        let mut call2 = SpeakerClusterer::new("coreml-v1", 0.70, 6);
        let sarah_vp = SavedVoiceprint {
            id: "vp-sarah-12345678".into(),
            name: "Sarah".into(),
            backend_id: "coreml-v1".into(),
            embedding: e1.clone(),
            sample_count: 5,
        };
        call2.load_saved_voiceprints(vec![sarah_vp.clone()]);
        let matched = call2.assign(&e1, 2.0);
        assert_eq!(matched.label, "Sarah");
        let emily_vp = call2.rename_speaker(&matched.speaker_id, "Emily").unwrap();
        assert_ne!(emily_vp.id, sarah_vp.id);
        assert_eq!(
            call2
                .saved_voiceprint_by_id(&sarah_vp.id)
                .map(|p| p.name),
            Some("Sarah".to_string())
        );
        assert_eq!(
            call2
                .saved_voiceprint_by_id(&emily_vp.id)
                .map(|p| p.name),
            Some("Emily".to_string())
        );
    }

    #[test]
    fn cosine_similarity_and_saved_profiles_reject_nan_and_inf() {
        assert_eq!(cosine_similarity(&[f32::NAN, 1.0], &[1.0, 1.0]), 0.0);
        assert_eq!(cosine_similarity(&[f32::INFINITY, 1.0], &[1.0, 1.0]), 0.0);

        let mut clusterer = SpeakerClusterer::new("coreml-v1", 0.70, 6);
        let mut valid_emb = vec![0.0f32; 8];
        valid_emb[2] = 1.0;
        clusterer.load_saved_voiceprints(vec![
            SavedVoiceprint {
                id: "bad-nan".into(),
                name: "Poison".into(),
                backend_id: "coreml-v1".into(),
                embedding: vec![f32::NAN; 8],
                sample_count: 1,
            },
            SavedVoiceprint {
                id: "good-alex".into(),
                name: "Alex".into(),
                backend_id: "coreml-v1".into(),
                embedding: valid_emb.clone(),
                sample_count: 3,
            },
        ]);
        let assigned = clusterer.assign(&valid_emb, 2.0);
        assert_eq!(assigned.label, "Alex");
    }

    #[test]
    fn acoustic_embedder_rejects_silence_and_tiny_clips() {
        let embedder = AcousticVoiceprintEmbedder;
        assert!(embedder.embed(&vec![0.0f32; 16_000]).is_none());
        assert!(embedder.embed(&vec![0.2f32; 1_000]).is_none());
    }

    #[test]
    fn kaldi_fbank_80_is_gain_invariant_zero_mean_and_tiles_to_target_frames() {
        let loud = synth_voice(130.0, 900.0, 1.5, 0.40);
        let quiet = synth_voice(130.0, 900.0, 1.5, 0.08);

        let fb_loud = compute_kaldi_fbank_80(&loud, 500).expect("fbank loud");
        let fb_quiet = compute_kaldi_fbank_80(&quiet, 500).expect("fbank quiet");
        assert_eq!(fb_loud.len(), 500 * KALDI_FBANK_BINS);
        assert_eq!(fb_quiet.len(), 500 * KALDI_FBANK_BINS);

        // Gain invariance via per-utterance CMN: 5x amplitude difference yields nearly identical fbank.
        let max_diff = fb_loud
            .iter()
            .zip(fb_quiet.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-2,
            "Kaldi fbank CMN should be volume-invariant, max_diff={max_diff}"
        );

        // Uncropped fbank should have ~0 mean per Mel bin.
        let fb_var = compute_kaldi_fbank_80(&loud, 0).expect("fbank var");
        let frames = fb_var.len() / KALDI_FBANK_BINS;
        assert!(frames >= 100);
        for b in 0..KALDI_FBANK_BINS {
            let mean: f32 = (0..frames)
                .map(|t| fb_var[t * KALDI_FBANK_BINS + b])
                .sum::<f32>()
                / frames as f32;
            assert!(mean.abs() < 1e-4, "bin {b} mean should be ~0, got {mean}");
        }
    }

    #[test]
    fn short_noisy_turn_does_not_spawn_spurious_speaker_or_drift_centroid() {
        let mut clusterer = SpeakerClusterer::new("coreml-campplus-v1", 0.45, 8);
        let spk1 = vec![1.0, 0.0, 0.0];
        let a1 = clusterer.assign(&spk1, 3.0);
        assert_eq!(a1.speaker_id, "spk-1");

        // Short 0.8s interjection from same speaker with noisy similarity ~0.39 (below 0.45,
        // above short-turn floor 0.35): must stay on spk-1 without spawning spk-2 or drifting centroid.
        let mut noisy_same = vec![0.39, 0.92, 0.0];
        l2_normalize(&mut noisy_same);
        let a_short = clusterer.assign(&noisy_same, 0.8);
        assert_eq!(a_short.speaker_id, "spk-1");
        assert!(!a_short.is_new);
        assert_eq!(clusterer.clusters().len(), 1);
        assert_eq!(
            clusterer.clusters()[0].sample_count,
            1,
            "sub-threshold short turn should not pollute centroid"
        );

        // Short 0.9s turn from a genuinely different speaker (sim ~0.0, well below 0.35) MUST split.
        let clearly_diff = vec![0.0, 0.0, 1.0];
        let a_diff = clusterer.assign(&clearly_diff, 0.9);
        assert_eq!(a_diff.speaker_id, "spk-2");
        assert!(a_diff.is_new);
    }

    #[test]
    fn max_speakers_overflow_does_not_poison_weak_cold_start_centroid() {
        let mut clusterer = SpeakerClusterer::new("coreml-campplus-v1", 0.50, 2);
        // Seed spk-1 and spk-2 with short (<2.0s) phrases so is_weak_seed is true for >=2.0s turns.
        let a1 = clusterer.assign(&[1.0, 0.0, 0.0], 1.0);
        let a2 = clusterer.assign(&[0.0, 1.0, 0.0], 1.0);
        assert_eq!(a1.speaker_id, "spk-1");
        assert_eq!(a2.speaker_id, "spk-2");
        assert_eq!(clusterer.clusters()[0].sample_count, 1);
        assert_eq!(clusterer.clusters()[1].sample_count, 1);

        // Unrelated 3rd speaker (sim = 0.0) forced into an existing cluster due to max_speakers=2.
        let a3 = clusterer.assign(&[0.0, 0.0, 1.0], 3.0);
        assert!(!a3.is_new);
        assert_eq!(clusterer.clusters().len(), 2);
        assert_eq!(
            clusterer.clusters()[0].sample_count,
            1,
            "overflow assignment with sim < effective_threshold must not poison weak seed centroid"
        );
        assert_eq!(clusterer.clusters()[1].sample_count, 1);
        assert!((clusterer.clusters()[0].centroid[0] - 1.0).abs() < 1e-6);
        assert!((clusterer.clusters()[1].centroid[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn merge_voiceprint_centroid_accumulates_and_normalizes() {
        let (c1, n1) = merge_voiceprint_centroid(None, &[3.0, 4.0, 0.0]).unwrap();
        assert_eq!(n1, 1);
        assert!((c1[0] - 0.6).abs() < 1e-5);
        assert!((c1[1] - 0.8).abs() < 1e-5);

        let (c2, n2) = merge_voiceprint_centroid(Some((&c1, n1)), &[0.0, 1.0, 0.0]).unwrap();
        assert_eq!(n2, 2);
        let norm: f32 = c2.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        assert!(cosine_similarity(&c2, &c1) > 0.9);

        // Non-finite or empty vectors are rejected safely.
        assert!(merge_voiceprint_centroid(Some((&c2, n2)), &[]).is_none());
        assert!(merge_voiceprint_centroid(Some((&c2, n2)), &[f32::NAN, 1.0, 0.0]).is_none());
    }

    #[test]
    fn verify_owner_embedding_accepts_owner_and_rejects_other_or_rival_bleed() {
        let owner = [1.0f32, 0.0, 0.0];
        let owner_noisy = [0.75f32, 0.66, 0.0];
        let other = [0.20f32, 0.98, 0.0];

        let ok = verify_owner_embedding(&owner, &owner_noisy, 0.38, &[]);
        assert!(ok.is_accepted(), "expected owner accept, got {ok:?}");
        assert!(ok.similarity() > 0.70);

        let rej = verify_owner_embedding(&owner, &other, 0.38, &[]);
        assert!(!rej.is_accepted(), "expected non-owner reject, got {rej:?}");

        // Borderline bleed from an active YouTube/remote speaker: candidate has ~0.45 similarity
        // to owner (above 0.38) but ~0.95 similarity to the active YouTube speaker -> reject!
        let rival = [0.30f32, 0.954, 0.0];
        let bleed = [0.45f32, 0.893, 0.0];
        let rej_rival = verify_owner_embedding(&owner, &bleed, 0.38, &[&rival]);
        assert!(
            !rej_rival.is_accepted(),
            "active YouTube/remote speaker bleed should be rejected: {rej_rival:?}"
        );
        assert!(rej_rival.rival_similarity().unwrap_or(0.0) > 0.90);

        // Owner speaking while YouTube plays in background: candidate matches owner strongly (~0.98)
        // and rival weakly -> accept!
        let owner_over_yt = [0.98f32, 0.20, 0.0];
        let ok_over_yt = verify_owner_embedding(&owner, &owner_over_yt, 0.38, &[&rival]);
        assert!(
            ok_over_yt.is_accepted(),
            "owner speaking while YouTube plays must still be accepted: {ok_over_yt:?}"
        );
    }

    #[test]
    fn speaker_clusterer_excludes_owner_voiceprint_from_remote_recall() {
        let mut clusterer = SpeakerClusterer::new("coreml-campplus-v1", 0.44, 8);
        clusterer.load_saved_voiceprints(vec![
            SavedVoiceprint {
                id: OWNER_VOICEPRINT_ID.into(),
                name: OWNER_VOICEPRINT_NAME.into(),
                backend_id: "coreml-campplus-v1".into(),
                embedding: vec![1.0, 0.0, 0.0],
                sample_count: 3,
            },
            SavedVoiceprint {
                id: "spk-sarah".into(),
                name: "Sarah".into(),
                backend_id: "coreml-campplus-v1".into(),
                embedding: vec![0.0, 1.0, 0.0],
                sample_count: 3,
            },
        ]);

        // Remote audio matching owner's embedding should NOT be recalled as "Me".
        let a_remote = clusterer.assign(&[1.0, 0.0, 0.0], 2.5);
        assert_ne!(a_remote.label, OWNER_VOICEPRINT_NAME);
        assert_eq!(a_remote.label, "Speaker 1");

        // Remote audio matching Sarah still recalls "Sarah".
        let a_sarah = clusterer.assign(&[0.0, 1.0, 0.0], 2.5);
        assert_eq!(a_sarah.label, "Sarah");
    }

    #[test]
    fn switching_media_source_scope_spawns_new_speaker_and_recalls_previous_tab_on_return() {
        let mut clusterer = SpeakerClusterer::new("coreml-campplus-v1", 0.44, 2);

        // Video A starts -> Speaker 1
        assert!(clusterer.set_source_scope(Some("youtube:vid-a".into())));
        let a1 = clusterer.assign(&[1.0, 0.0, 0.0], 3.0);
        assert_eq!(a1.speaker_id, "spk-1");
        assert_eq!(a1.label, "Speaker 1");
        assert_eq!(
            clusterer.last_speaker_in_active_scope().map(|(id, _, _)| id),
            Some("spk-1".to_string())
        );

        // Second speaker in Video A fills max_speakers (2) for Video A
        let a2 = clusterer.assign(&[0.0, 1.0, 0.0], 3.0);
        assert_eq!(a2.speaker_id, "spk-2");

        // Switch Chrome tab to Video B -> even an acoustically identical voice spawns a new speaker,
        // max_speakers from Video A does NOT force-merge Video B into Video A, and fallback is None.
        assert!(clusterer.set_source_scope(Some("youtube:vid-b".into())));
        assert!(clusterer.last_speaker_in_active_scope().is_none());
        let b1 = clusterer.assign(&[1.0, 0.0, 0.0], 3.0);
        assert_eq!(b1.speaker_id, "spk-3");
        assert_eq!(b1.label, "Speaker 3");
        assert!(b1.is_new);

        // Second turn in Video B stays on spk-3
        let b2 = clusterer.assign(&[0.98, 0.1, 0.0], 2.5);
        assert_eq!(b2.speaker_id, "spk-3");
        assert!(!b2.is_new);

        // Switching back to Video A recalls spk-1 without creating a duplicate speaker
        assert!(clusterer.set_source_scope(Some("youtube:vid-a".into())));
        let a_back = clusterer.assign(&[1.0, 0.0, 0.0], 2.5);
        assert_eq!(a_back.speaker_id, "spk-1");
        assert!(!a_back.is_new);
    }
}
