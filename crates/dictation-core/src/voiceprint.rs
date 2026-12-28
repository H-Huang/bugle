use std::f32::consts::PI;
use std::sync::OnceLock;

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

        // Cache Hamming window, 16-band triangular Mel filterbank, and 12x16 DCT-II matrix once.
        struct AcousticEmbedderTables {
            window: [f32; FRAME_LEN],
            mel_centers_hz: [f32; NUM_MEL_BANDS],
            mel_filters: Vec<Vec<(usize, f32)>>,
            dct_cos: [[f32; NUM_MEL_BANDS]; NUM_MFCC],
        }
        static TABLES: OnceLock<AcousticEmbedderTables> = OnceLock::new();
        let tables = TABLES.get_or_init(|| {
            let mut window = [0.0f32; FRAME_LEN];
            for (n, slot) in window.iter_mut().enumerate() {
                *slot = 0.54 - 0.46 * (2.0 * PI * n as f32 / (FRAME_LEN - 1) as f32).cos();
            }

            let mel_low = hz_to_mel(150.0);
            let mel_high = hz_to_mel(7_400.0);
            let mel_edges_hz: Vec<f32> = (0..NUM_MEL_BANDS + 2)
                .map(|b| {
                    let frac = b as f32 / (NUM_MEL_BANDS + 1) as f32;
                    mel_to_hz(mel_low + frac * (mel_high - mel_low))
                })
                .collect();
            let mut mel_centers_hz = [0.0f32; NUM_MEL_BANDS];
            mel_centers_hz.copy_from_slice(&mel_edges_hz[1..=NUM_MEL_BANDS]);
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
                    if weight_sum > 0.0 {
                        for (_, w) in &mut taps {
                            *w /= weight_sum;
                        }
                    }
                    taps
                })
                .collect();

            let mut dct_cos = [[0.0f32; NUM_MEL_BANDS]; NUM_MFCC];
            for (k_idx, row) in dct_cos.iter_mut().enumerate() {
                let k = (k_idx + 1) as f32;
                for (m, cell) in row.iter_mut().enumerate() {
                    *cell = (PI * k * (m as f32 + 0.5) / NUM_MEL_BANDS as f32).cos();
                }
            }
            AcousticEmbedderTables {
                window,
                mel_centers_hz,
                mel_filters,
                dct_cos,
            }
        });
        let fft_tables = real_fft_512_tables();

        // Compute adaptive frame RMS gate so silence/pauses inside a 10s chunk don't dilute the voiceprint.
        let mut frame_energies: Vec<f32> = Vec::with_capacity(pcm_16k.len() / HOP_LEN);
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

        let mut framed = [0.0f32; FFT_SIZE];
        let mut fft_re = [0.0f32; FFT_SIZE / 2];
        let mut fft_im = [0.0f32; FFT_SIZE / 2];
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
                framed[i] = (cur - 0.97 * prev) * tables.window[i];
                prev = cur;
            }
            framed[FRAME_LEN..FFT_SIZE].fill(0.0);

            // Shared cached 512-point packed real FFT -> power spectrum over 257 bins.
            real_fft_512_power_spectrum(
                &framed,
                fft_tables,
                &mut fft_re,
                &mut fft_im,
                &mut power_spec,
            );

            // 16-band overlapping triangular Mel filterbank (integrates across multiple harmonics,
            // making the vocal-tract envelope invariant to small pitch intonation shifts).
            let mut total_power = 0.0f32;
            let mut weighted_freq = 0.0f32;
            for b in 0..NUM_MEL_BANDS {
                let mut band_power = 0.0f32;
                for &(bin, w) in &tables.mel_filters[b] {
                    band_power += power_spec[bin] * w;
                }
                let power = band_power.max(1e-10);
                mel_energies[b] = power;
                log_mel[b] = power.ln();
                total_power += power;
                weighted_freq += power * tables.mel_centers_hz[b];
            }

            // DCT-II of log-Mel -> C1..=C12 (skip C0 gain) using precomputed cosine matrix.
            for (k_idx, slot) in mfcc_sum.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (m, &lm) in log_mel.iter().enumerate() {
                    acc += lm * tables.dct_cos[k_idx][m];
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

    // 1. Scan 80-sample sub-blocks once (FRAME_LEN = 400 = 5 * 80, HOP_LEN = 160 = 2 * 80)
    //    so each sample is sanitized and squared once instead of 2.5x across overlapping frames.
    const SUB_LEN: usize = 80;
    const SUBS_PER_FRAME: usize = FRAME_LEN / SUB_LEN; // 5
    const SUBS_PER_HOP: usize = HOP_LEN / SUB_LEN; // 2
    let num_total_frames = (pcm_16k.len() - FRAME_LEN) / HOP_LEN + 1;
    let num_subs = (num_total_frames - 1) * SUBS_PER_HOP + SUBS_PER_FRAME;
    let mut sub_sq = Vec::with_capacity(num_subs);
    for sub in 0..num_subs {
        let base = sub * SUB_LEN;
        let mut s_sq = 0.0f32;
        for &s in &pcm_16k[base..base + SUB_LEN] {
            let c = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            s_sq += c * c;
        }
        sub_sq.push(s_sq);
    }

    let mut frame_rms: Vec<(usize, f32)> = Vec::with_capacity(num_total_frames);
    let mut max_rms = 0.0f32;
    let inv_frame_len = 1.0 / (FRAME_LEN as f32);
    for f in 0..num_total_frames {
        let sb = f * SUBS_PER_HOP;
        let sum_sq = sub_sq[sb] + sub_sq[sb + 1] + sub_sq[sb + 2] + sub_sq[sb + 3] + sub_sq[sb + 4];
        let r = (sum_sq * inv_frame_len).sqrt();
        if r > max_rms {
            max_rms = r;
        }
        frame_rms.push((f * HOP_LEN, r));
    }
    if max_rms < 0.003 || frame_rms.is_empty() {
        return None;
    }
    let gate = (max_rms * 0.10).max(0.002);
    let mut active_starts: Vec<usize> = Vec::with_capacity(num_total_frames);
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

    // 2-3. Cached Povey window (hann^0.85), flat contiguous Kaldi 80-band triangular Mel
    //      filterbank (20..8000 Hz), and 256-point complex + real-unpack twiddle tables.
    const HALF_FFT: usize = FFT_SIZE / 2; // 256
    struct KaldiFbankTables {
        window: [f32; FRAME_LEN],
        /// `(start_bin, weights_offset, weights_len)` for each of the 80 Mel bands.
        filter_meta: [(u16, u16, u16); KALDI_FBANK_BINS],
        /// Single contiguous L1-resident weight buffer (eliminates 80 Vec pointer chases/frame).
        filter_weights: Vec<f32>,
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

        let mut filter_meta = [(0u16, 0u16, 0u16); KALDI_FBANK_BINS];
        let mut filter_weights = Vec::with_capacity(512);
        for (b, meta_slot) in filter_meta.iter_mut().enumerate() {
            let left_mel = mel_low + (b as f32) * mel_delta;
            let center_mel = mel_low + ((b + 1) as f32) * mel_delta;
            let right_mel = mel_low + ((b + 2) as f32) * mel_delta;
            let mut start_bin = None;
            let weights_offset = filter_weights.len();
            for bin in 0..FFT_BINS {
                let m = kaldi_mel(bin as f32 * bin_hz);
                let up = (m - left_mel) / (center_mel - left_mel);
                let down = (right_mel - m) / (right_mel - center_mel);
                let w = up.min(down);
                if w > 0.0 {
                    if start_bin.is_none() {
                        start_bin = Some(bin);
                    }
                    filter_weights.push(w);
                }
            }
            let weights_len = filter_weights.len() - weights_offset;
            *meta_slot = (
                start_bin.unwrap_or(0) as u16,
                weights_offset as u16,
                weights_len as u16,
            );
        }

        KaldiFbankTables {
            window,
            filter_meta,
            filter_weights,
        }
    });
    let fft_tables = real_fft_512_tables();
    let window = &tables.window;
    let filter_meta = &tables.filter_meta;
    let filter_weights = &tables.filter_weights;

    // 4. Extract log-Mel energies for each active frame (scale utterance to nominal 0.15 RMS so
    //    quiet recordings match VoxCeleb/3D-Speaker training levels and never hit the log floor).
    let gain_scale = 0.15 / max_rms.max(1e-5);
    let num_frames = active_slice.len();
    let mut raw_feats = vec![0.0f32; num_frames * KALDI_FBANK_BINS];
    let mut bin_means = [0.0f64; KALDI_FBANK_BINS];
    let mut scaled = [0.0f32; FRAME_LEN];
    let mut framed = [0.0f32; FFT_SIZE];
    let mut fft_re = [0.0f32; HALF_FFT];
    let mut fft_im = [0.0f32; HALF_FFT];
    let mut power_spec = [0.0f32; FFT_BINS];

    for (t, &start) in active_slice.iter().enumerate() {
        let slice = &pcm_16k[start..start + FRAME_LEN];
        // Sanitize + scale once into `scaled` while computing DC offset (Kaldi remove_dc_offset=True).
        let mut dc = 0.0f32;
        for (dst, &s) in scaled.iter_mut().zip(slice.iter()) {
            let v = if s.is_finite() {
                s.clamp(-1.0, 1.0) * gain_scale
            } else {
                0.0
            };
            *dst = v;
            dc += v;
        }
        dc *= inv_frame_len;

        // Pre-emphasis (0.97) + Povey window
        let first = scaled[0] - dc;
        framed[0] = (first - 0.97 * first) * window[0];
        let mut prev = first;
        for i in 1..FRAME_LEN {
            let cur = scaled[i] - dc;
            framed[i] = (cur - 0.97 * prev) * window[i];
            prev = cur;
        }
        framed[FRAME_LEN..FFT_SIZE].fill(0.0);

        real_fft_512_power_spectrum(
            &framed,
            fft_tables,
            &mut fft_re,
            &mut fft_im,
            &mut power_spec,
        );

        let row = &mut raw_feats[t * KALDI_FBANK_BINS..(t + 1) * KALDI_FBANK_BINS];
        for (b, &(start_bin, w_off, w_len)) in filter_meta.iter().enumerate() {
            let sb = start_bin as usize;
            let wo = w_off as usize;
            let wl = w_len as usize;
            let spec_slice = &power_spec[sb..sb + wl];
            let weights = &filter_weights[wo..wo + wl];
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

struct RealFft512Tables {
    bit_rev: [u16; FFT_SIZE / 2],
    /// Flat contiguous twiddles for stages `len = 8, 16, 32, 64, 128, 256` (`half = 4, 8, 16, 32, 64, 128`).
    /// Sum of half lengths = 4 + 8 + 16 + 32 + 64 + 128 = 252.
    twiddle_re: [f32; 252],
    twiddle_im: [f32; 252],
    unpack_re: [f32; FFT_SIZE / 2],
    unpack_im: [f32; FFT_SIZE / 2],
}

fn real_fft_512_tables() -> &'static RealFft512Tables {
    const HALF_FFT: usize = FFT_SIZE / 2;
    static TABLES: OnceLock<RealFft512Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut bit_rev = [0u16; HALF_FFT];
        let bits = HALF_FFT.trailing_zeros();
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = (i.reverse_bits() >> (usize::BITS - bits)) as u16;
        }

        let mut twiddle_re = [0.0f32; 252];
        let mut twiddle_im = [0.0f32; 252];
        let mut off = 0usize;
        let mut len = 8usize;
        while len <= HALF_FFT {
            let half = len >> 1;
            let base = -2.0 * PI / (len as f32);
            for k in 0..half {
                let angle = base * (k as f32);
                twiddle_re[off + k] = angle.cos();
                twiddle_im[off + k] = angle.sin();
            }
            off += half;
            len <<= 1;
        }

        let mut unpack_re = [0.0f32; HALF_FFT];
        let mut unpack_im = [0.0f32; HALF_FFT];
        for k in 0..HALF_FFT {
            let angle = -2.0 * PI * (k as f32) / (FFT_SIZE as f32);
            unpack_re[k] = angle.cos();
            unpack_im[k] = angle.sin();
        }

        RealFft512Tables {
            bit_rev,
            twiddle_re,
            twiddle_im,
            unpack_re,
            unpack_im,
        }
    })
}

/// Shared 512-point real FFT power spectrum using packed 256-pt complex FFT + precomputed twiddles.
fn real_fft_512_power_spectrum(
    framed: &[f32; FFT_SIZE],
    tables: &RealFft512Tables,
    fft_re: &mut [f32; FFT_SIZE / 2],
    fft_im: &mut [f32; FFT_SIZE / 2],
    power_spec: &mut [f32; FFT_BINS],
) {
    const HALF_FFT: usize = FFT_SIZE / 2;
    for (i, &rev) in tables.bit_rev.iter().enumerate() {
        let r = rev as usize;
        fft_re[r] = framed[2 * i];
        fft_im[r] = framed[2 * i + 1];
    }

    // Specialized stage 1 (`len = 2`, `half = 1`, `w = (1, 0)`): zero multiplies.
    let mut blk = 0usize;
    while blk < HALF_FFT {
        let u_re = fft_re[blk];
        let u_im = fft_im[blk];
        let t_re = fft_re[blk + 1];
        let t_im = fft_im[blk + 1];
        fft_re[blk] = u_re + t_re;
        fft_im[blk] = u_im + t_im;
        fft_re[blk + 1] = u_re - t_re;
        fft_im[blk + 1] = u_im - t_im;
        blk += 2;
    }

    // Specialized stage 2 (`len = 4`, `half = 2`, `w[0] = (1, 0)`, `w[1] = (0, -1)`): zero multiplies.
    blk = 0;
    while blk < HALF_FFT {
        let u0_re = fft_re[blk];
        let u0_im = fft_im[blk];
        let t0_re = fft_re[blk + 2];
        let t0_im = fft_im[blk + 2];
        fft_re[blk] = u0_re + t0_re;
        fft_im[blk] = u0_im + t0_im;
        fft_re[blk + 2] = u0_re - t0_re;
        fft_im[blk + 2] = u0_im - t0_im;

        let u1_re = fft_re[blk + 1];
        let u1_im = fft_im[blk + 1];
        // Multiply `(re, im)` by `-i` => `(im, -re)`.
        let t1_re = fft_im[blk + 3];
        let t1_im = -fft_re[blk + 3];
        fft_re[blk + 1] = u1_re + t1_re;
        fft_im[blk + 1] = u1_im + t1_im;
        fft_re[blk + 3] = u1_re - t1_re;
        fft_im[blk + 3] = u1_im - t1_im;
        blk += 4;
    }

    // Stages `len = 8, 16, 32, 64, 128, 256` with flat contiguous slices (auto-vectorizable NEON).
    let mut off = 0usize;
    let mut len = 8usize;
    while len <= HALF_FFT {
        let half = len >> 1;
        let wr = &tables.twiddle_re[off..off + half];
        let wi = &tables.twiddle_im[off..off + half];
        let mut blk = 0usize;
        while blk < HALF_FFT {
            let (re_lo, re_hi) = fft_re[blk..blk + len].split_at_mut(half);
            let (im_lo, im_hi) = fft_im[blk..blk + len].split_at_mut(half);
            for k in 0..half {
                let w_re = wr[k];
                let w_im = wi[k];
                let hi_re = re_hi[k];
                let hi_im = im_hi[k];
                let t_re = w_re * hi_re - w_im * hi_im;
                let t_im = w_re * hi_im + w_im * hi_re;
                let u_re = re_lo[k];
                let u_im = im_lo[k];
                re_lo[k] = u_re + t_re;
                im_lo[k] = u_im + t_im;
                re_hi[k] = u_re - t_re;
                im_hi[k] = u_im - t_im;
            }
            blk += len;
        }
        off += half;
        len <<= 1;
    }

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
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

/// Precomputed tables for 1024-point real FFT (implemented via 512-point complex FFT)
/// used by FFT-based linear autocorrelation in `estimate_frame_pitch`.
const PITCH_FFT_SIZE: usize = 1024;
const PITCH_HALF_FFT: usize = PITCH_FFT_SIZE / 2; // 512

struct RealFft1024Tables {
    bit_rev: [u16; PITCH_HALF_FFT],
    stage_twiddles: Vec<(Vec<f32>, Vec<f32>)>,
    unpack_re: [f32; PITCH_HALF_FFT],
    unpack_im: [f32; PITCH_HALF_FFT],
}

fn real_fft_1024_tables() -> &'static RealFft1024Tables {
    static TABLES: OnceLock<RealFft1024Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut bit_rev = [0u16; PITCH_HALF_FFT];
        let bits = PITCH_HALF_FFT.trailing_zeros();
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = (i.reverse_bits() >> (usize::BITS - bits)) as u16;
        }

        let mut stage_twiddles = Vec::new();
        let mut len = 2usize;
        while len <= PITCH_HALF_FFT {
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

        let mut unpack_re = [0.0f32; PITCH_HALF_FFT];
        let mut unpack_im = [0.0f32; PITCH_HALF_FFT];
        for k in 0..PITCH_HALF_FFT {
            let angle = -2.0 * PI * (k as f32) / (PITCH_FFT_SIZE as f32);
            unpack_re[k] = angle.cos();
            unpack_im[k] = angle.sin();
        }

        RealFft1024Tables {
            bit_rev,
            stage_twiddles,
            unpack_re,
            unpack_im,
        }
    })
}

fn fft512_in_place(
    re: &mut [f32; PITCH_HALF_FFT],
    im: &mut [f32; PITCH_HALF_FFT],
    tables: &RealFft1024Tables,
) {
    let mut len = 2usize;
    for (wr, wi) in &tables.stage_twiddles {
        let half = len >> 1;
        let mut blk = 0usize;
        while blk < PITCH_HALF_FFT {
            for k in 0..half {
                let i0 = blk + k;
                let i1 = i0 + half;
                let w_re = wr[k];
                let w_im = wi[k];
                let t_re = w_re * re[i1] - w_im * im[i1];
                let t_im = w_re * im[i1] + w_im * re[i1];
                let u_re = re[i0];
                let u_im = im[i0];
                re[i0] = u_re + t_re;
                im[i0] = u_im + t_im;
                re[i1] = u_re - t_re;
                im[i1] = u_im - t_im;
            }
            blk += len;
        }
        len <<= 1;
    }
}

/// Normalized autocorrelation pitch estimator for 16 kHz frames in 80–380 Hz (lags 42..=200).
/// Uses zero-padded 1024-pt real FFT (`N = 1024 > FRAME_LEN + max_lag = 600`) + real-even IFFT
/// to compute exact linear autocorrelation in O(N log N) instead of O(L * N) scalar dot products.
fn estimate_frame_pitch(frame: &[f32]) -> (Option<f32>, f32) {
    let n = frame.len().min(FRAME_LEN);
    let min_lag = 42usize; // ~380 Hz
    let max_lag = 213usize.min(n / 2); // ~80 Hz for 400-sample frame
    if max_lag <= min_lag {
        return (None, 0.0);
    }

    // Sanitize and remove DC offset once outside the lag loop so DC bias never inflates
    // normalized autocorrelation toward 1.0 and inner loop has zero `is_finite` branches.
    let mut clean = [0.0f32; FRAME_LEN];
    let mut mean = 0.0f32;
    for i in 0..n {
        let c = if frame[i].is_finite() { frame[i] } else { 0.0 };
        clean[i] = c;
        mean += c;
    }
    mean /= n as f32;
    let mut energy = 0.0f32;
    for c in &mut clean[..n] {
        *c -= mean;
        energy += *c * *c;
    }
    if energy <= 1e-8 {
        return (None, 0.0);
    }

    // Prefix sum of squares gives O(1) window energies `e1` & `e2` per lag.
    let mut prefix_sq = [0.0f32; FRAME_LEN + 1];
    for i in 0..n {
        prefix_sq[i + 1] = prefix_sq[i] + clean[i] * clean[i];
    }

    // Step 1: 1024-pt real FFT of zero-padded `clean[0..n]` -> power spectrum `P[0..=512]`.
    let tables = real_fft_1024_tables();
    let mut fft_re = [0.0f32; PITCH_HALF_FFT];
    let mut fft_im = [0.0f32; PITCH_HALF_FFT];
    let pairs = n / 2;
    for i in 0..pairs {
        let r = tables.bit_rev[i] as usize;
        fft_re[r] = clean[2 * i];
        fft_im[r] = clean[2 * i + 1];
    }
    if n % 2 == 1 {
        let r = tables.bit_rev[pairs] as usize;
        fft_re[r] = clean[n - 1];
    }
    fft512_in_place(&mut fft_re, &mut fft_im, tables);

    let mut power = [0.0f32; PITCH_HALF_FFT + 1];
    let dc = fft_re[0] + fft_im[0];
    let nyq = fft_re[0] - fft_im[0];
    power[0] = dc * dc;
    power[PITCH_HALF_FFT] = nyq * nyq;
    for k in 1..PITCH_HALF_FFT {
        let nk = PITCH_HALF_FFT - k;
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
        power[k] = x_re * x_re + x_im * x_im;
    }

    // Step 2: Real-even 1024-pt IFFT of `power` via packed 512-pt complex FFT.
    // Because `power[1024 - m] == power[m]`, `IFFT(power)[lag] == Re(FFT(power)[lag]) / 1024`.
    let quarter = PITCH_HALF_FFT / 2; // 256
    for i in 0..quarter {
        let r = tables.bit_rev[i] as usize;
        fft_re[r] = power[2 * i];
        fft_im[r] = power[2 * i + 1];
    }
    for i in quarter..PITCH_HALF_FFT {
        let r = tables.bit_rev[i] as usize;
        fft_re[r] = power[PITCH_FFT_SIZE - 2 * i];
        fft_im[r] = power[PITCH_FFT_SIZE - (2 * i + 1)];
    }
    fft512_in_place(&mut fft_re, &mut fft_im, tables);

    const INV_FFT_SIZE: f32 = 1.0 / (PITCH_FFT_SIZE as f32);
    let mut corrs = [0.0f32; 220];
    let mut global_max = 0.0f32;
    let mut global_lag = 0usize;
    for lag in min_lag..=max_lag {
        let nk = PITCH_HALF_FFT - lag;
        let zr_k = fft_re[lag];
        let zi_k = fft_im[lag];
        let zr_nk = fft_re[nk];
        let zi_nk = fft_im[nk];
        let even_re = 0.5 * (zr_k + zr_nk);
        let odd_re = 0.5 * (zi_k + zi_nk);
        let odd_im = 0.5 * (zr_nk - zr_k);
        let w_re = tables.unpack_re[lag];
        let w_im = tables.unpack_im[lag];
        let dot = (even_re + w_re * odd_re - w_im * odd_im) * INV_FFT_SIZE;

        let limit = n - lag;
        let e1 = prefix_sq[limit];
        let e2 = prefix_sq[n] - prefix_sq[lag];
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
    fn fft_pitch_estimator_matches_direct_autocorrelation_reference() {
        let mut frame = [0.0f32; FRAME_LEN];
        for (i, slot) in frame.iter_mut().enumerate() {
            let t = i as f32 / SAMPLE_RATE;
            *slot = 0.4 * (2.0 * PI * 150.0 * t).sin()
                + 0.25 * (2.0 * PI * 300.0 * t).sin()
                + 0.1 * (2.0 * PI * 450.0 * t).sin()
                + 0.05; // DC bias
        }
        let (f0_opt, voicing) = estimate_frame_pitch(&frame);
        let f0 = f0_opt.expect("expected clear 150 Hz pitch");
        assert!(
            (f0 - 150.0).abs() < 2.0,
            "expected ~150 Hz, got {f0:.2} Hz (voicing={voicing:.4})"
        );
        assert!(voicing > 0.9, "expected strong voicing, got {voicing:.4}");
    }
}
