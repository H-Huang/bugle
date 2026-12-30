//! Pure-Rust NeMo 128-bin Slaney Log-Mel Preprocessor for NVIDIA Parakeet TDT.
//!
//! Lives in `dictation-core` (compiled with `opt-level = 2` even in `dev` builds) so both
//! development (`pnpm dev`) and release builds extract 1–30 s mel spectrograms in ~1–6 ms.
//!
//! Reproduces NeMo's `AudioToMelSpectrogramPreprocessor` / `onnx-asr`'s `NemoPreprocessorNumpy`:
//! - 16 kHz mono PCM, `preemph = 0.97` (`y[0] = x[0]`, `y[t] = x[t] - 0.97 * x[t-1]`)
//! - Center zero-padding by `n_fft / 2 = 256` samples
//! - `n_fft = 512`, `win_length = 400` (centered symmetric Hann window), `hop_length = 160`
//! - 128 Slaney-normalized triangular mel bands (`0..8000 Hz`)
//! - `ln(energy + 2^-24)` log compression
//! - Per-mel-bin sample mean/std normalization (`N - 1` Bessel variance + `1e-5` eps) over
//!   `0..valid_frames`, with trailing masked frame(s) zeroed.
//!
//! Uses a 2-frame-at-once 512-point radix-2 complex FFT (`z[n] = a[n] + j*b[n]`) with Hermitian
//! symmetry unpacking and a flat cache-friendly CSR mel filterbank (~2x faster than single-frame FFT).

use std::f64::consts::PI;
use std::sync::OnceLock;

pub const NEMO_SAMPLE_RATE: usize = 16_000;
pub const NEMO_N_FFT: usize = 512;
pub const NEMO_N_FREQS: usize = NEMO_N_FFT / 2 + 1; // 257
pub const NEMO_WIN_LENGTH: usize = 400;
pub const NEMO_WIN_PAD: usize = (NEMO_N_FFT - NEMO_WIN_LENGTH) / 2; // 56
pub const NEMO_HOP_LENGTH: usize = 160;
pub const NEMO_N_MELS: usize = 128;
pub const NEMO_PREEMPH: f32 = 0.97;
pub const NEMO_LOG_ZERO_GUARD: f32 = 1.0 / 16_777_216.0; // 2^-24
pub const NEMO_SUBSAMPLING_FACTOR: usize = 8;
pub const NEMO_FRAME_MS: u32 =
    (NEMO_HOP_LENGTH * NEMO_SUBSAMPLING_FACTOR * 1000 / NEMO_SAMPLE_RATE) as u32; // 80 ms

struct NemoMelTables {
    /// Active 400-sample symmetric Hann window (`window[0..400]` maps to FFT slots `56..456`).
    window_400: [f32; NEMO_WIN_LENGTH],
    /// Flat CSR representation of the 128 x 257 Slaney mel filterbank for L1-cache-hot dot products.
    mel_start_bin: [usize; NEMO_N_MELS],
    mel_weight_offsets: [usize; NEMO_N_MELS + 1],
    mel_weights: Vec<f32>,
    /// Precomputed bit-reversal indices for the 400 active window positions (`56..456`).
    active_bit_rev: [usize; NEMO_WIN_LENGTH],
    /// Precomputed bit-reversal indices for all 512 FFT bins (used in unit tests).
    #[cfg(test)]
    bit_rev: [usize; NEMO_N_FFT],
    /// Precomputed 512-point radix-2 FFT twiddles.
    twiddle_re: [f32; NEMO_N_FFT / 2],
    twiddle_im: [f32; NEMO_N_FFT / 2],
}

static NEMO_MEL_TABLES: OnceLock<NemoMelTables> = OnceLock::new();

fn hz_to_mel_slaney(f: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4_f64.ln() / 27.0;
    if f >= MIN_LOG_HZ {
        MIN_LOG_MEL + (f / MIN_LOG_HZ).ln() / logstep
    } else {
        f / F_SP
    }
}

fn mel_to_hz_slaney(m: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4_f64.ln() / 27.0;
    if m >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (m - MIN_LOG_MEL)).exp()
    } else {
        F_SP * m
    }
}

fn nemo_mel_tables() -> &'static NemoMelTables {
    NEMO_MEL_TABLES.get_or_init(|| {
        // 1. Symmetric np.hanning(400)
        let mut window_400 = [0.0f32; NEMO_WIN_LENGTH];
        for (i, slot) in window_400.iter_mut().enumerate() {
            let w = 0.5 - 0.5 * (2.0 * PI * (i as f64) / ((NEMO_WIN_LENGTH - 1) as f64)).cos();
            *slot = w as f32;
        }

        // 2. Slaney mel filterbank (128 bins, 0..8000 Hz, n_fft=512) in flat CSR layout.
        let mut fft_freqs = [0.0f64; NEMO_N_FREQS];
        for (k, f) in fft_freqs.iter_mut().enumerate() {
            *f = (k as f64) * (NEMO_SAMPLE_RATE as f64 / 2.0) / ((NEMO_N_FREQS - 1) as f64);
        }
        let m_min = hz_to_mel_slaney(0.0);
        let m_max = hz_to_mel_slaney(NEMO_SAMPLE_RATE as f64 / 2.0);
        let mut hz = [0.0f64; NEMO_N_MELS + 2];
        for (i, h) in hz.iter_mut().enumerate() {
            let m = m_min + (m_max - m_min) * (i as f64) / ((NEMO_N_MELS + 1) as f64);
            *h = mel_to_hz_slaney(m);
        }

        let mut mel_start_bin = [0usize; NEMO_N_MELS];
        let mut mel_weight_offsets = [0usize; NEMO_N_MELS + 1];
        let mut mel_weights = Vec::with_capacity(512);
        for m in 0..NEMO_N_MELS {
            mel_weight_offsets[m] = mel_weights.len();
            let f_left = hz[m];
            let f_center = hz[m + 1];
            let f_right = hz[m + 2];
            let enorm = 2.0 / (f_right - f_left);
            let mut start = NEMO_N_FREQS;
            let mut end = 0usize;
            let mut dense = [0.0f32; NEMO_N_FREQS];
            for (k, &f) in fft_freqs.iter().enumerate() {
                let lower = (f - f_left) / (f_center - f_left);
                let upper = (f_right - f) / (f_right - f_center);
                let val = lower.min(upper).max(0.0) * enorm;
                if val > 0.0 {
                    if start == NEMO_N_FREQS {
                        start = k;
                    }
                    end = k + 1;
                    dense[k] = val as f32;
                }
            }
            if start < end {
                mel_start_bin[m] = start;
                mel_weights.extend_from_slice(&dense[start..end]);
            }
        }
        mel_weight_offsets[NEMO_N_MELS] = mel_weights.len();

        // 3. 512-point radix-2 FFT bit-reversal + twiddles.
        let mut bit_rev = [0usize; NEMO_N_FFT];
        let bits = NEMO_N_FFT.trailing_zeros();
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS - bits);
        }
        let mut active_bit_rev = [0usize; NEMO_WIN_LENGTH];
        for (i, slot) in active_bit_rev.iter_mut().enumerate() {
            *slot = bit_rev[NEMO_WIN_PAD + i];
        }
        let mut twiddle_re = [0.0f32; NEMO_N_FFT / 2];
        let mut twiddle_im = [0.0f32; NEMO_N_FFT / 2];
        for k in 0..(NEMO_N_FFT / 2) {
            let angle = -2.0 * PI * (k as f64) / (NEMO_N_FFT as f64);
            twiddle_re[k] = angle.cos() as f32;
            twiddle_im[k] = angle.sin() as f32;
        }

        NemoMelTables {
            window_400,
            mel_start_bin,
            mel_weight_offsets,
            mel_weights,
            active_bit_rev,
            #[cfg(test)]
            bit_rev,
            twiddle_re,
            twiddle_im,
        }
    })
}

#[inline]
fn fft512_in_place(re: &mut [f32; NEMO_N_FFT], im: &mut [f32; NEMO_N_FFT], tables: &NemoMelTables) {
    let mut len = 2usize;
    while len <= NEMO_N_FFT {
        let half = len / 2;
        let step = NEMO_N_FFT / len;
        let mut start = 0usize;
        while start < NEMO_N_FFT {
            for j in 0..half {
                let tw_idx = j * step;
                let wr = tables.twiddle_re[tw_idx];
                let wi = tables.twiddle_im[tw_idx];
                let i0 = start + j;
                let i1 = i0 + half;
                let tr = wr * re[i1] - wi * im[i1];
                let ti = wr * im[i1] + wi * re[i1];
                let ur = re[i0];
                let ui = im[i0];
                re[i0] = ur + tr;
                im[i0] = ui + ti;
                re[i1] = ur - tr;
                im[i1] = ui - ti;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// Computes the 257-bin power spectra for TWO real 400-sample windowed frames simultaneously
/// using ONE 512-point complex FFT (`z[n] = a[n] + j*b[n]`) and Hermitian symmetry unpacking.
fn fft512_power_spectrum_pair(
    slice_a: &[f32],
    slice_b: &[f32],
    tables: &NemoMelTables,
    re: &mut [f32; NEMO_N_FFT],
    im: &mut [f32; NEMO_N_FFT],
    power_a: &mut [f32; NEMO_N_FREQS],
    power_b: &mut [f32; NEMO_N_FREQS],
) {
    re.fill(0.0);
    im.fill(0.0);
    let win = &tables.window_400;
    let rev = &tables.active_bit_rev;
    for i in 0..NEMO_WIN_LENGTH {
        let w = win[i];
        let r = rev[i];
        re[r] = slice_a[i] * w;
        im[r] = slice_b[i] * w;
    }

    fft512_in_place(re, im, tables);

    // Unpack real spectra A[0..=256] and B[0..=256] from Z[0..512].
    power_a[0] = re[0] * re[0];
    power_b[0] = im[0] * im[0];
    let nyq = NEMO_N_FFT / 2; // 256
    power_a[nyq] = re[nyq] * re[nyq];
    power_b[nyq] = im[nyq] * im[nyq];
    for k in 1..nyq {
        let nk = NEMO_N_FFT - k;
        let zr_k = re[k];
        let zi_k = im[k];
        let zr_nk = re[nk];
        let zi_nk = im[nk];
        let ar = 0.5 * (zr_k + zr_nk);
        let ai = 0.5 * (zi_k - zi_nk);
        let br = 0.5 * (zi_k + zi_nk);
        let bi = 0.5 * (zr_nk - zr_k);
        power_a[k] = ar * ar + ai * ai;
        power_b[k] = br * br + bi * bi;
    }
}

/// Computes the 257-bin power spectrum of a single real 400-sample windowed frame.
fn fft512_power_spectrum_single(
    slice_a: &[f32],
    tables: &NemoMelTables,
    re: &mut [f32; NEMO_N_FFT],
    im: &mut [f32; NEMO_N_FFT],
    power_out: &mut [f32; NEMO_N_FREQS],
) {
    re.fill(0.0);
    im.fill(0.0);
    let win = &tables.window_400;
    let rev = &tables.active_bit_rev;
    for i in 0..NEMO_WIN_LENGTH {
        re[rev[i]] = slice_a[i] * win[i];
    }

    fft512_in_place(re, im, tables);

    for k in 0..NEMO_N_FREQS {
        power_out[k] = re[k] * re[k] + im[k] * im[k];
    }
}

/// Extracts NeMo 128-bin normalized log-mel spectrogram features in `[1, 128, n_frames]` layout
/// along with `(n_frames, valid_feature_len)` matching `onnx-asr`'s `NemoPreprocessorNumpy`.
pub fn extract_nemo_128_mel_features(pcm_16k: &[f32]) -> (Vec<f32>, usize, usize) {
    let tables = nemo_mel_tables();
    let n_samples = pcm_16k.len();
    let valid_frames = n_samples / NEMO_HOP_LENGTH;
    if valid_frames == 0 {
        return (Vec::new(), 0, 0);
    }

    let pad = NEMO_N_FFT / 2; // 256
    let mut padded = vec![0.0f32; n_samples + 2 * pad];
    // Pre-emphasis: y[0] = x[0], y[t] = x[t] - 0.97 * x[t-1]
    padded[pad] = pcm_16k[0];
    for i in 1..n_samples {
        padded[pad + i] = pcm_16k[i] - NEMO_PREEMPH * pcm_16k[i - 1];
    }

    let n_frames = (padded.len() - NEMO_N_FFT) / NEMO_HOP_LENGTH + 1;
    let vf = valid_frames.min(n_frames);
    // Output layout is [1, NEMO_N_MELS, n_frames] (mel-major).
    let mut features = vec![0.0f32; NEMO_N_MELS * n_frames];

    let mut fft_re = [0.0f32; NEMO_N_FFT];
    let mut fft_im = [0.0f32; NEMO_N_FFT];
    let mut power_a = [0.0f32; NEMO_N_FREQS];
    let mut power_b = [0.0f32; NEMO_N_FREQS];

    // Process 2 frames per complex FFT and apply CSR mel filterbank while weights stay L1-hot.
    let mut t = 0usize;
    while t + 1 < vf {
        let base_a = t * NEMO_HOP_LENGTH + NEMO_WIN_PAD;
        let base_b = (t + 1) * NEMO_HOP_LENGTH + NEMO_WIN_PAD;
        fft512_power_spectrum_pair(
            &padded[base_a..base_a + NEMO_WIN_LENGTH],
            &padded[base_b..base_b + NEMO_WIN_LENGTH],
            tables,
            &mut fft_re,
            &mut fft_im,
            &mut power_a,
            &mut power_b,
        );

        for m in 0..NEMO_N_MELS {
            let start = tables.mel_start_bin[m];
            let w_start = tables.mel_weight_offsets[m];
            let w_end = tables.mel_weight_offsets[m + 1];
            let weights = &tables.mel_weights[w_start..w_end];
            let mut ea = 0.0f32;
            let mut eb = 0.0f32;
            for (j, &w) in weights.iter().enumerate() {
                ea += power_a[start + j] * w;
                eb += power_b[start + j] * w;
            }
            let row_base = m * n_frames;
            features[row_base + t] = (ea + NEMO_LOG_ZERO_GUARD).ln();
            features[row_base + t + 1] = (eb + NEMO_LOG_ZERO_GUARD).ln();
        }
        t += 2;
    }

    if t < vf {
        let base_a = t * NEMO_HOP_LENGTH + NEMO_WIN_PAD;
        fft512_power_spectrum_single(
            &padded[base_a..base_a + NEMO_WIN_LENGTH],
            tables,
            &mut fft_re,
            &mut fft_im,
            &mut power_a,
        );
        for m in 0..NEMO_N_MELS {
            let start = tables.mel_start_bin[m];
            let w_start = tables.mel_weight_offsets[m];
            let w_end = tables.mel_weight_offsets[m + 1];
            let weights = &tables.mel_weights[w_start..w_end];
            let mut ea = 0.0f32;
            for (j, &w) in weights.iter().enumerate() {
                ea += power_a[start + j] * w;
            }
            features[m * n_frames + t] = (ea + NEMO_LOG_ZERO_GUARD).ln();
        }
    }

    // Per-mel-bin normalization over 0..valid_frames using sample variance (N - 1),
    // leaving trailing masked frame(s) at 0.0 to match NeMo / onnx-asr exactly.
    if vf > 1 {
        let inv_n = 1.0f32 / (vf as f32);
        let inv_nm1 = 1.0f32 / ((vf - 1) as f32);
        for m in 0..NEMO_N_MELS {
            let row = &mut features[m * n_frames..m * n_frames + n_frames];
            let sum: f32 = row[..vf].iter().copied().sum();
            let mean = sum * inv_n;
            let var_sum: f32 = row[..vf]
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum();
            let std = (var_sum * inv_nm1).sqrt() + 1e-5;
            let inv_std = 1.0 / std;
            for v in &mut row[..vf] {
                *v = (*v - mean) * inv_std;
            }
            for v in &mut row[vf..] {
                *v = 0.0;
            }
        }
    } else {
        features.fill(0.0);
    }

    (features, n_frames, valid_frames)
}

/// Cache-blocked transpose of a `[hidden_dim, enc_time_dim]` row-major encoder output tensor
/// into `[encoded_len, hidden_dim]` contiguous per-frame slices inside `dst` (reusing `dst`'s
/// allocation across streaming passes).
///
/// Lives in `dictation-core` so dev/test builds compile it at `opt-level = 2`.
pub fn transpose_encoder_frames_into(
    enc_data: &[f32],
    hidden_dim: usize,
    enc_time_dim: usize,
    encoded_len: usize,
    dst: &mut Vec<f32>,
) {
    let total = encoded_len.saturating_mul(hidden_dim);
    dst.resize(total, 0.0);
    if total == 0 || enc_time_dim == 0 || encoded_len > enc_time_dim {
        return;
    }
    if enc_data.len() < hidden_dim.saturating_mul(enc_time_dim) {
        return;
    }
    const TILE: usize = 16;
    let mut h0 = 0usize;
    while h0 < hidden_dim {
        let h_end = (h0 + TILE).min(hidden_dim);
        let mut t0 = 0usize;
        while t0 < encoded_len {
            let t_end = (t0 + TILE).min(encoded_len);
            for h in h0..h_end {
                let src_row = &enc_data[h * enc_time_dim + t0..h * enc_time_dim + t_end];
                for (dt, &val) in src_row.iter().enumerate() {
                    dst[(t0 + dt) * hidden_dim + h] = val;
                }
            }
            t0 = t_end;
        }
        h0 = h_end;
    }
}

/// Returns `(best_index, best_value)` for a slice of logits (compiled at `opt-level = 2` in dev).
#[inline]
pub fn argmax_f32(logits: &[f32]) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_i = i;
            best_v = v;
        }
    }
    (best_i, best_v)
}

/// Computes `softmax(z')[target_idx]` where `z'[target_idx] = logits[target_idx] + target_boost`
/// and `z'[i] = logits[i]` for `i != target_idx` (compiled at `opt-level = 2` in dev).
pub fn softmax_prob_at_with_boost(logits: &[f32], target_idx: usize, target_boost: f32) -> f32 {
    if logits.is_empty() || target_idx >= logits.len() {
        return 0.0;
    }
    let target_v = logits[target_idx] + target_boost;
    let mut max_v = target_v;
    for (i, &v) in logits.iter().enumerate() {
        if i != target_idx && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return 0.0;
    }
    let mut sum_exp = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        let eff = if i == target_idx { target_v } else { v };
        sum_exp += ((eff - max_v) as f64).exp();
    }
    if sum_exp <= 0.0 {
        return 0.0;
    }
    (((target_v - max_v) as f64).exp() / sum_exp) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft512_pure_cosine_bin_matches_exact_energy() {
        let tables = nemo_mel_tables();
        let bin = 32usize;
        let mut re = [0.0f32; NEMO_N_FFT];
        let mut im = [0.0f32; NEMO_N_FFT];
        for n in 0..NEMO_N_FFT {
            let s = (2.0 * PI * (bin as f64) * (n as f64) / (NEMO_N_FFT as f64)).cos() as f32;
            re[tables.bit_rev[n]] = s;
        }
        fft512_in_place(&mut re, &mut im, tables);
        let power_bin = re[bin] * re[bin] + im[bin] * im[bin];
        let expected = ((NEMO_N_FFT / 2) as f32).powi(2);
        assert!((power_bin - expected).abs() < 1.0, "got {power_bin}");
        let power_adj = re[bin + 1] * re[bin + 1] + im[bin + 1] * im[bin + 1];
        assert!(power_adj < 1e-3);
    }

    #[test]
    fn fft512_pair_matches_single_frame_exactly() {
        let tables = nemo_mel_tables();
        let frame_a: Vec<f32> = (0..NEMO_WIN_LENGTH)
            .map(|i| {
                0.4 * (2.0 * std::f32::consts::PI * 310.0 * i as f32 / 16_000.0).sin()
                    + 0.2 * (2.0 * std::f32::consts::PI * 1950.0 * i as f32 / 16_000.0).cos()
            })
            .collect();
        let frame_b: Vec<f32> = (0..NEMO_WIN_LENGTH)
            .map(|i| {
                0.3 * (2.0 * std::f32::consts::PI * 720.0 * i as f32 / 16_000.0).cos()
                    - 0.25 * (2.0 * std::f32::consts::PI * 3400.0 * i as f32 / 16_000.0).sin()
            })
            .collect();

        let mut re = [0.0f32; NEMO_N_FFT];
        let mut im = [0.0f32; NEMO_N_FFT];
        let mut single_a = [0.0f32; NEMO_N_FREQS];
        let mut single_b = [0.0f32; NEMO_N_FREQS];
        fft512_power_spectrum_single(&frame_a, tables, &mut re, &mut im, &mut single_a);
        fft512_power_spectrum_single(&frame_b, tables, &mut re, &mut im, &mut single_b);

        let mut pair_a = [0.0f32; NEMO_N_FREQS];
        let mut pair_b = [0.0f32; NEMO_N_FREQS];
        fft512_power_spectrum_pair(
            &frame_a,
            &frame_b,
            tables,
            &mut re,
            &mut im,
            &mut pair_a,
            &mut pair_b,
        );

        let mut max_diff = 0.0f32;
        for k in 0..NEMO_N_FREQS {
            max_diff = max_diff.max((single_a[k] - pair_a[k]).abs());
            max_diff = max_diff.max((single_b[k] - pair_b[k]).abs());
        }
        assert!(max_diff < 1e-3, "pair vs single FFT max_diff={max_diff}");
    }

    #[test]
    fn nemo_mel_features_shape_and_normalization_invariants() {
        // Test both even (100) and odd (101) valid_frames.
        for &(samples, expected_vf, expected_nf) in &[(16_000usize, 100usize, 101usize), (16_160, 101, 102)] {
            let pcm: Vec<f32> = (0..samples)
                .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16_000.0).sin())
                .collect();
            let (feats, n_frames, valid_frames) = extract_nemo_128_mel_features(&pcm);
            assert_eq!(valid_frames, expected_vf);
            assert_eq!(n_frames, expected_nf);
            assert_eq!(feats.len(), NEMO_N_MELS * n_frames);
            // Trailing masked frame must be exactly zero.
            for m in 0..NEMO_N_MELS {
                assert_eq!(feats[m * n_frames + valid_frames], 0.0);
            }
            // Active rows must be finite and near zero-mean over 0..valid_frames.
            for m in 0..NEMO_N_MELS {
                let row = &feats[m * n_frames..m * n_frames + valid_frames];
                assert!(row.iter().all(|v| v.is_finite()));
                let mean: f32 = row.iter().copied().sum::<f32>() / valid_frames as f32;
                assert!(mean.abs() < 1e-3, "mel {m} mean={mean}");
            }
        }
    }

    #[test]
    fn nemo_mel_handles_short_and_empty_inputs_cleanly() {
        assert_eq!(extract_nemo_128_mel_features(&[]), (Vec::new(), 0, 0));
        assert_eq!(extract_nemo_128_mel_features(&[0.1; 159]), (Vec::new(), 0, 0));
        let (feats, nf, vf) = extract_nemo_128_mel_features(&[0.1; 160]);
        assert_eq!(vf, 1);
        assert_eq!(nf, 2);
        assert!(feats.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn transpose_argmax_and_softmax_kernels_match_reference_math() {
        // Test non-tile-aligned dimensions (37 x 21, taking encoded_len=19) to cover edge tiles.
        let hidden_dim = 37usize;
        let enc_time_dim = 21usize;
        let encoded_len = 19usize;
        let mut src = vec![0.0f32; hidden_dim * enc_time_dim];
        for h in 0..hidden_dim {
            for t in 0..enc_time_dim {
                src[h * enc_time_dim + t] = (h as f32) * 100.0 + (t as f32);
            }
        }
        let mut dst = Vec::new();
        transpose_encoder_frames_into(&src, hidden_dim, enc_time_dim, encoded_len, &mut dst);
        assert_eq!(dst.len(), encoded_len * hidden_dim);
        for t in 0..encoded_len {
            for h in 0..hidden_dim {
                assert_eq!(dst[t * hidden_dim + h], (h as f32) * 100.0 + (t as f32));
            }
        }

        // Argmax handles negative, positive, and empty slices.
        assert_eq!(argmax_f32(&[-4.0, -1.5, -9.0]), (1, -1.5));
        assert_eq!(argmax_f32(&[]), (0, f32::NEG_INFINITY));

        // Softmax with and without boost sums to ~1 and shifts posterior monotonically.
        let logits = [1.0f32, 2.0, 0.5];
        let p_sum: f32 = (0..logits.len())
            .map(|i| softmax_prob_at_with_boost(&logits, i, 0.0))
            .sum();
        assert!((p_sum - 1.0).abs() < 1e-5);
        let p0_base = softmax_prob_at_with_boost(&logits, 0, 0.0);
        let p0_boost = softmax_prob_at_with_boost(&logits, 0, 3.0);
        assert!(p0_boost > p0_base && p0_boost > 0.8);
        assert_eq!(softmax_prob_at_with_boost(&[], 0, 0.0), 0.0);
        assert_eq!(softmax_prob_at_with_boost(&logits, 9, 0.0), 0.0);
    }
}
