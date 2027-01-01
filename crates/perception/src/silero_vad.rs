use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use whisper_rs::{WhisperVadContext, WhisperVadContextParams};

use crate::whisper::{finalize_sha256_hex, verify_sha256_digest, whisper_models_dir};

/// Silero VAD processes 16 kHz mono audio in 512-sample (32 ms) frames.
pub const SILERO_VAD_FRAME_SAMPLES: usize = 512;

/// Default frame-level speech probability threshold (0.0..=1.0).
/// Calibrated so soft close-mic speech passes while mechanical keyboards, mouse clicks,
/// and room hum stay well below threshold.
pub const DEFAULT_SILERO_SPEECH_THRESHOLD: f32 = 0.35;

/// Official ggml-org Silero VAD GGML model (885 KB), pinned to immutable HF commit + SHA-256.
pub const SILERO_VAD_FILENAME: &str = "ggml-silero-v6.2.0.bin";
const SILERO_VAD_LEGACY_FILENAME: &str = "ggml-silero-v5.1.2.bin";
const SILERO_VAD_SOURCES: &[(&str, &str)] = &[
    (
        "https://huggingface.co/ggml-org/whisper-vad/resolve/9ffd54a1e1ee413ddf265af9913beaf518d1639b/ggml-silero-v6.2.0.bin",
        "2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987",
    ),
    (
        "https://huggingface.co/ggml-org/whisper-vad/resolve/9ffd54a1e1ee413ddf265af9913beaf518d1639b/ggml-silero-v5.1.2.bin",
        "29940d98d42b91fbd05ce489f3ecf7c72f0a42f027e4875919a28fb4c04ea2cf",
    ),
];
const MIN_SILERO_VAD_BYTES: u64 = 400_000;

struct CachedVad {
    model_path: PathBuf,
    ctx: WhisperVadContext,
}

static VAD_CACHE: OnceLock<Mutex<Option<CachedVad>>> = OnceLock::new();
static VAD_DOWNLOAD_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
static VAD_LOADED: AtomicBool = AtomicBool::new(false);
static VAD_SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);

fn vad_cache() -> &'static Mutex<Option<CachedVad>> {
    VAD_CACHE.get_or_init(|| Mutex::new(None))
}

fn vad_download_lock() -> &'static tokio::sync::Mutex<()> {
    VAD_DOWNLOAD_LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

/// Per-clip Silero VAD speech probability profile (one probability per 512-sample / 32ms frame).
#[derive(Debug, Clone)]
pub struct SileroVadAnalysis {
    pub probs: Vec<f32>,
    pub max_prob: f32,
    pub inference_ms: f64,
}

impl SileroVadAnalysis {
    /// Returns `(total_speech_frames, max_consecutive_speech_frames)` for frames with
    /// `prob >= threshold` across the entire clip.
    pub fn frame_stats(&self, threshold: f32) -> (usize, usize) {
        let mut total = 0usize;
        let mut run = 0usize;
        let mut max_run = 0usize;
        for &p in &self.probs {
            if p >= threshold {
                total += 1;
                run += 1;
                if run > max_run {
                    max_run = run;
                }
            } else {
                run = 0;
            }
        }
        (total, max_run)
    }

    /// Returns true if the clip contains at least `min_consecutive_frames` consecutive 32ms frames
    /// at or above `threshold` (e.g. `min_consecutive_frames = 2` => >= 64ms of human speech).
    pub fn has_speech(&self, threshold: f32, min_consecutive_frames: usize) -> bool {
        let min_run = min_consecutive_frames.max(1);
        let (_, max_run) = self.frame_stats(threshold);
        max_run >= min_run
    }

    /// Returns `(max_prob, speech_frames, max_consecutive_speech_frames)` inside the sample range
    /// `[start_sample, end_sample)` with a 1-frame (32ms) pad on each side so timestamp rounding
    /// never clips short words.
    pub fn segment_stats(
        &self,
        start_sample: usize,
        end_sample: usize,
        threshold: f32,
    ) -> (f32, usize, usize) {
        if self.probs.is_empty() || start_sample >= end_sample {
            return (0.0, 0, 0);
        }
        let start_frame = (start_sample / SILERO_VAD_FRAME_SAMPLES).saturating_sub(1);
        let end_frame = ((end_sample.saturating_add(SILERO_VAD_FRAME_SAMPLES - 1))
            / SILERO_VAD_FRAME_SAMPLES)
            .saturating_add(1)
            .min(self.probs.len());
        if start_frame >= end_frame {
            return (0.0, 0, 0);
        }

        let mut max_p = 0.0f32;
        let mut total = 0usize;
        let mut run = 0usize;
        let mut max_run = 0usize;
        for &p in &self.probs[start_frame..end_frame] {
            if p > max_p {
                max_p = p;
            }
            if p >= threshold {
                total += 1;
                run += 1;
                if run > max_run {
                    max_run = run;
                }
            } else {
                run = 0;
            }
        }
        (max_p, total, max_run)
    }

    /// Returns true if the sample range `[start_sample, end_sample)` contains human speech.
    pub fn segment_has_speech(
        &self,
        start_sample: usize,
        end_sample: usize,
        threshold: f32,
        min_consecutive_frames: usize,
    ) -> bool {
        let min_run = min_consecutive_frames.max(1);
        let (_, _, max_run) = self.segment_stats(start_sample, end_sample, threshold);
        max_run >= min_run
    }

    /// Returns the `(first_speech_sample, last_speech_sample)` bounds of sustained speech frames
    /// (`>= min_consecutive_frames` at or above `threshold`).
    pub fn speech_sample_bounds(
        &self,
        threshold: f32,
        min_consecutive_frames: usize,
    ) -> Option<(usize, usize)> {
        self.speech_sample_bounds_from(0, threshold, min_consecutive_frames)
    }

    /// Extracts only Silero-confirmed sustained human speech frames (`>= 2` consecutive frames at
    /// or above `threshold`, padded by 1 frame / 32ms on each side) from `pcm_16k`.
    ///
    /// Strips inhales, sighs, desk bumps, keyboard clicks, and dead silence so downstream
    /// speaker-verification embeddings (`CamPlusPlus`) only see clean voiced speech.
    pub fn extract_speech_pcm(&self, pcm_16k: &[f32], threshold: f32) -> Vec<f32> {
        if self.probs.is_empty() || pcm_16k.is_empty() {
            return Vec::new();
        }
        let n_frames = self.probs.len();
        let mut keep = vec![false; n_frames];
        let mut run_start: Option<usize> = None;
        let mut run_len = 0usize;

        for (i, &p) in self.probs.iter().enumerate() {
            if p >= threshold {
                if run_start.is_none() {
                    run_start = Some(i);
                }
                run_len += 1;
            } else {
                if let Some(start) = run_start.take() {
                    if run_len >= 2 {
                        let pad_start = start.saturating_sub(1);
                        let pad_end = (start + run_len + 1).min(n_frames);
                        for slot in &mut keep[pad_start..pad_end] {
                            *slot = true;
                        }
                    }
                }
                run_len = 0;
            }
        }
        if let Some(start) = run_start {
            if run_len >= 2 {
                let pad_start = start.saturating_sub(1);
                let pad_end = (start + run_len + 1).min(n_frames);
                for slot in &mut keep[pad_start..pad_end] {
                    *slot = true;
                }
            }
        }

        let mut out = Vec::with_capacity(pcm_16k.len());
        for (i, &is_speech) in keep.iter().enumerate() {
            if !is_speech {
                continue;
            }
            let s = i * SILERO_VAD_FRAME_SAMPLES;
            if s >= pcm_16k.len() {
                break;
            }
            let e = ((i + 1) * SILERO_VAD_FRAME_SAMPLES).min(pcm_16k.len());
            out.extend_from_slice(&pcm_16k[s..e]);
        }
        out
    }

    /// Returns `(first_speech_sample, last_speech_sample)` for sustained speech frames starting at
    /// or after `min_sample` (letting callers prepend ~256ms of leading context purely to warm up
    /// Silero's LSTM without attributing earlier speech to the new audio tail).
    pub fn speech_sample_bounds_from(
        &self,
        min_sample: usize,
        threshold: f32,
        min_consecutive_frames: usize,
    ) -> Option<(usize, usize)> {
        let min_run = min_consecutive_frames.max(1);
        let start_frame = min_sample / SILERO_VAD_FRAME_SAMPLES;
        if start_frame >= self.probs.len() {
            return None;
        }
        let mut first: Option<usize> = None;
        let mut last: Option<usize> = None;
        let mut run_start: Option<usize> = None;
        let mut run_len = 0usize;

        for (i, &p) in self.probs.iter().enumerate().skip(start_frame) {
            if p >= threshold {
                if run_start.is_none() {
                    run_start = Some(i);
                }
                run_len += 1;
                if run_len >= min_run {
                    if first.is_none() {
                        first = run_start.map(|s| s * SILERO_VAD_FRAME_SAMPLES);
                    }
                    last = Some((i + 1) * SILERO_VAD_FRAME_SAMPLES);
                }
            } else {
                run_start = None;
                run_len = 0;
            }
        }
        match (first, last) {
            (Some(a), Some(b)) => Some((a, b)),
            _ => None,
        }
    }
}

fn has_ggml_magic(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    if f.read_exact(&mut magic).is_err() {
        return false;
    }
    matches!(&magic, b"lmgg" | b"ggml" | b"ggmf" | b"ggjt" | b"GGUF")
}

fn is_valid_vad_file(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() >= MIN_SILERO_VAD_BYTES)
        .unwrap_or(false)
        && has_ggml_magic(path)
}

/// Returns the cached Silero VAD model path if a valid GGML VAD model is already on disk.
pub fn find_cached_silero_vad_model() -> Option<PathBuf> {
    let dir = whisper_models_dir();
    for name in [SILERO_VAD_FILENAME, SILERO_VAD_LEGACY_FILENAME] {
        let candidate = dir.join(name);
        if is_valid_vad_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Returns true if a Silero VAD GGML model is already loaded in memory or cached on disk.
/// Uses an in-memory atomic fast path once loaded (and a 5s TTL negative-probe cache when
/// missing) so 40ms live polling performs zero disk I/O in both states.
pub fn is_silero_vad_available() -> bool {
    use std::sync::atomic::AtomicU64;
    use std::time::{SystemTime, UNIX_EPOCH};

    const NEGATIVE_PROBE_TTL_MS: u64 = 5_000;
    static LAST_NEGATIVE_PROBE_MS: AtomicU64 = AtomicU64::new(0);

    if VAD_SHUTTING_DOWN.load(Ordering::Relaxed) {
        return false;
    }
    if VAD_LOADED.load(Ordering::Acquire) {
        return true;
    }
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let last_neg = LAST_NEGATIVE_PROBE_MS.load(Ordering::Relaxed);
    if last_neg != 0 && now_ms.saturating_sub(last_neg) < NEGATIVE_PROBE_TTL_MS {
        return false;
    }
    if find_cached_silero_vad_model().is_some() {
        LAST_NEGATIVE_PROBE_MS.store(0, Ordering::Relaxed);
        true
    } else {
        LAST_NEGATIVE_PROBE_MS.store(now_ms.max(1), Ordering::Relaxed);
        false
    }
}

/// Downloads the official ~885 KB Silero VAD GGML model into the local Whisper models cache if
/// missing, and pre-loads the persistent CPU `WhisperVadContext`. Safe to call repeatedly.
pub async fn ensure_silero_vad_model() -> Result<PathBuf> {
    if let Some(existing) = find_cached_silero_vad_model() {
        let warm_path = existing.clone();
        let _ = tokio::task::spawn_blocking(move || ensure_vad_context_loaded(&warm_path)).await;
        return Ok(existing);
    }

    let _guard = vad_download_lock().lock().await;
    if let Some(existing) = find_cached_silero_vad_model() {
        return Ok(existing);
    }

    let dir = whisper_models_dir();
    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("failed to create VAD models dir {}", dir.display()))?;

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(20))
        .build()
        .context("failed to build HTTP client for Silero VAD download")?;

    let mut last_err = anyhow!("no Silero VAD download URLs configured");
    for &(url, expected_sha256) in SILERO_VAD_SOURCES {
        let filename = url.rsplit('/').next().unwrap_or(SILERO_VAD_FILENAME);
        let final_path = dir.join(filename);
        let part_path = dir.join(format!("{filename}.part"));

        tracing::info!(%url, "downloading Silero VAD GGML model (~885 KB)");
        let res: Result<PathBuf> = async {
            let resp = tokio::time::timeout(Duration::from_secs(20), client.get(url).send())
                .await
                .map_err(|_| anyhow!("timed out connecting to {url}"))?
                .with_context(|| format!("failed to download Silero VAD from {url}"))?;
            if !resp.status().is_success() {
                return Err(anyhow!("HTTP {} downloading {url}", resp.status()));
            }
            let mut file = tokio::fs::File::create(&part_path)
                .await
                .with_context(|| format!("failed to create {}", part_path.display()))?;
            let mut stream = resp.bytes_stream();
            let mut bytes = 0u64;
            let mut hasher = Sha256::new();
            while let Some(chunk) =
                tokio::time::timeout(Duration::from_secs(20), stream.next())
                    .await
                    .map_err(|_| anyhow!("Silero VAD download stalled"))?
            {
                let chunk = chunk.context("error streaming Silero VAD bytes")?;
                hasher.update(&chunk);
                file.write_all(&chunk).await?;
                bytes += chunk.len() as u64;
            }
            file.flush().await?;
            drop(file);
            if bytes < MIN_SILERO_VAD_BYTES || !has_ggml_magic(&part_path) {
                let _ = tokio::fs::remove_file(&part_path).await;
                return Err(anyhow!(
                    "downloaded Silero VAD file invalid ({bytes} bytes)"
                ));
            }
            let actual_sha256 = finalize_sha256_hex(hasher);
            if let Err(err) = verify_sha256_digest(&actual_sha256, expected_sha256, filename) {
                let _ = tokio::fs::remove_file(&part_path).await;
                return Err(err);
            }
            tokio::fs::rename(&part_path, &final_path).await?;
            Ok(final_path)
        }
        .await;

        match res {
            Ok(path) => {
                // Verify whisper.cpp can actually load this GGML VAD version on CPU.
                let verify_path = path.clone();
                let loaded = tokio::task::spawn_blocking(move || {
                    ensure_vad_context_loaded(&verify_path)
                })
                .await
                .unwrap_or(false);
                if loaded {
                    tracing::info!(path = %path.display(), "Silero VAD GGML model ready");
                    return Ok(path);
                }
                tracing::warn!(
                    path = %path.display(),
                    "downloaded Silero VAD model failed to load in whisper.cpp; trying fallback"
                );
                let _ = tokio::fs::remove_file(&path).await;
                last_err = anyhow!("downloaded Silero VAD model failed to load");
            }
            Err(err) => {
                let _ = tokio::fs::remove_file(&part_path).await;
                last_err = err;
            }
        }
    }

    Err(last_err)
}

/// Always run Silero VAD on 1 CPU thread: Silero is a tiny 1.8 MB sequential LSTM over 512-sample
/// (32 ms) frames, so 2+ GGML threads pay hundreds of cross-thread barrier syncs per clip and can
/// stall for 500–1,900 ms under CPU load (builds/Electron/agents).
pub(crate) const SILERO_VAD_CPU_THREADS: i32 = 1;

fn ensure_vad_context_loaded(path: &Path) -> bool {
    if VAD_SHUTTING_DOWN.load(Ordering::Relaxed) {
        return false;
    }
    let mut guard = vad_cache().lock();
    if let Some(ref cached) = *guard {
        if cached.model_path == path {
            return true;
        }
    }
    let Some(path_str) = path.to_str() else {
        return false;
    };
    crate::whisper::ensure_whisper_logging_initialized();
    let mut params = WhisperVadContextParams::new();
    // Always keep Silero VAD on 1 CPU thread: zero Metal GPU contention and zero GGML barrier stalls.
    params.set_use_gpu(false);
    params.set_n_threads(SILERO_VAD_CPU_THREADS);
    match WhisperVadContext::new(path_str, params) {
        Ok(ctx) => {
            *guard = Some(CachedVad {
                model_path: path.to_path_buf(),
                ctx,
            });
            VAD_LOADED.store(true, Ordering::Release);
            true
        }
        Err(err) => {
            tracing::warn!(path = %path.display(), error = %err, "failed to initialize Silero VAD context");
            false
        }
    }
}

/// Runs Silero VAD on 16 kHz mono PCM using the persistent CPU context.
/// Returns `None` if no Silero VAD model is cached on disk (so callers can gracefully fall back).
pub fn analyze_speech(pcm_16k: &[f32]) -> Option<SileroVadAnalysis> {
    if pcm_16k.is_empty() || VAD_SHUTTING_DOWN.load(Ordering::Relaxed) {
        return None;
    }
    let _qos = crate::qos::InteractiveQosGuard::enter();
    let t0 = Instant::now();
    let mut guard = vad_cache().lock();
    // Fast path: reuse already-loaded in-memory CPU context with zero filesystem syscalls.
    if guard.is_none() {
        let path = find_cached_silero_vad_model()?;
        let path_str = path.to_str()?;
        crate::whisper::ensure_whisper_logging_initialized();
        let mut params = WhisperVadContextParams::new();
        params.set_use_gpu(false);
        params.set_n_threads(SILERO_VAD_CPU_THREADS);
        match WhisperVadContext::new(path_str, params) {
            Ok(ctx) => {
                *guard = Some(CachedVad {
                    model_path: path,
                    ctx,
                });
                VAD_LOADED.store(true, Ordering::Release);
            }
            Err(err) => {
                tracing::warn!(error = %err, "failed to load Silero VAD context");
                return None;
            }
        }
    }

    let cached = guard.as_mut()?;
    if cached.ctx.detect_speech(pcm_16k).is_err() {
        return None;
    }
    let probs = cached.ctx.probabilities().to_vec();
    let max_prob = probs.iter().copied().fold(0.0f32, f32::max);
    let inference_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Some(SileroVadAnalysis {
        probs,
        max_prob,
        inference_ms,
    })
}

/// Convenience helper: returns `Some(true)` if Silero VAD detects sustained human speech
/// (`>= min_consecutive_frames` consecutive 32ms frames at or above `threshold`), `Some(false)`
/// if it detects only non-speech (silence, keyboard clicks, fans), or `None` if the VAD model
/// isn't downloaded yet.
pub fn has_human_speech(
    pcm_16k: &[f32],
    threshold: f32,
    min_consecutive_frames: usize,
) -> Option<bool> {
    let analysis = analyze_speech(pcm_16k)?;
    Some(analysis.has_speech(threshold, min_consecutive_frames))
}

/// Extracts only Silero-confirmed sustained human speech PCM frames (`>= 2` consecutive frames at
/// or above `threshold`, padded by ±1 frame) — returning `None` if Silero VAD isn't loaded yet.
pub fn extract_human_speech_pcm(pcm_16k: &[f32], threshold: f32) -> Option<Vec<f32>> {
    let analysis = analyze_speech(pcm_16k)?;
    Some(analysis.extract_speech_pcm(pcm_16k, threshold))
}

/// Releases the cached CPU Silero VAD context cleanly before process exit.
pub fn clear_silero_vad_cache() {
    VAD_SHUTTING_DOWN.store(true, Ordering::SeqCst);
    VAD_LOADED.store(false, Ordering::Release);
    if let Some(cache) = VAD_CACHE.get() {
        let _ = cache.lock().take();
    }
}

/// Time-bounded Silero VAD cache teardown for app exit (never blocks main thread past `deadline`).
pub fn clear_silero_vad_cache_bounded(deadline: std::time::Instant) {
    VAD_SHUTTING_DOWN.store(true, Ordering::SeqCst);
    VAD_LOADED.store(false, Ordering::Release);
    if let Some(cache) = VAD_CACHE.get() {
        loop {
            if let Some(mut guard) = cache.try_lock() {
                let _ = guard.take();
                return;
            }
            if std::time::Instant::now() >= deadline {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analysis_frame_stats_and_segment_bounds_handle_speech_and_clicks() {
        // 10 frames (320ms): isolated 1-frame click at index 1, real speech burst at 4..7
        let analysis = SileroVadAnalysis {
            probs: vec![0.02, 0.55, 0.03, 0.10, 0.62, 0.88, 0.74, 0.05, 0.01, 0.01],
            max_prob: 0.88,
            inference_ms: 0.4,
        };

        assert_eq!(analysis.frame_stats(0.35), (4, 3));
        assert!(analysis.has_speech(0.35, 2));
        assert!(!analysis.has_speech(0.35, 4));

        // Segment covering only the isolated click (frames 0..3) has max_run = 1 (< 2)
        assert!(!analysis.segment_has_speech(0, 2 * SILERO_VAD_FRAME_SAMPLES, 0.35, 2));
        // Segment covering the speech burst (frames 4..7) passes cleanly
        assert!(analysis.segment_has_speech(
            4 * SILERO_VAD_FRAME_SAMPLES,
            7 * SILERO_VAD_FRAME_SAMPLES,
            0.35,
            2
        ));
        assert_eq!(
            analysis.speech_sample_bounds(0.35, 2),
            Some((4 * SILERO_VAD_FRAME_SAMPLES, 7 * SILERO_VAD_FRAME_SAMPLES))
        );
        // Leading warmup context frames (4..7) are ignored when scanning from frame 7 onward.
        assert_eq!(
            analysis.speech_sample_bounds_from(7 * SILERO_VAD_FRAME_SAMPLES, 0.35, 2),
            None
        );
        assert_eq!(
            analysis.speech_sample_bounds_from(5 * SILERO_VAD_FRAME_SAMPLES, 0.35, 2),
            Some((5 * SILERO_VAD_FRAME_SAMPLES, 7 * SILERO_VAD_FRAME_SAMPLES))
        );

        // extract_speech_pcm strips isolated clicks/breath (frames 0..2) and trailing silence (8..10),
        // keeping only the sustained speech burst (4..7) with ±1 frame padding (3..8 => 5 frames).
        let pcm: Vec<f32> = (0..(10 * SILERO_VAD_FRAME_SAMPLES))
            .map(|i| (i / SILERO_VAD_FRAME_SAMPLES) as f32)
            .collect();
        let extracted = analysis.extract_speech_pcm(&pcm, 0.35);
        assert_eq!(extracted.len(), 5 * SILERO_VAD_FRAME_SAMPLES);
        assert_eq!(extracted[0], 3.0);
        assert_eq!(*extracted.last().unwrap(), 7.0);
    }

    #[test]
    fn silero_vad_uses_single_cpu_thread_to_avoid_ggml_barrier_stalls() {
        assert_eq!(SILERO_VAD_CPU_THREADS, 1);
    }

    #[test]
    fn extract_speech_pcm_strips_leading_breath_and_isolated_clicks() {
        // Repro #3 profile: ~1.0s audible pre-speech inhale/breath (31 frames, vad=0.027),
        // an isolated 1-frame keyboard click (vad=0.80), then 4 frames of sustained voiced speech
        // (vad=0.98) followed by trailing silence.
        let mut probs = vec![0.027; 31];
        probs.push(0.80); // frame 31: isolated 32ms click (must be dropped)
        probs.extend([0.02, 0.01, 0.02]); // frames 32..35: gap
        probs.extend([0.98, 0.99, 1.0, 0.96]); // frames 35..39: real voiced speech
        probs.extend([0.01; 8]); // frames 39..47: trailing silence
        let total_frames = probs.len();
        let pcm: Vec<f32> = (0..total_frames * SILERO_VAD_FRAME_SAMPLES)
            .map(|i| (i / SILERO_VAD_FRAME_SAMPLES) as f32)
            .collect();
        let analysis = SileroVadAnalysis {
            probs,
            max_prob: 1.0,
            inference_ms: 1.0,
        };

        let extracted = analysis.extract_speech_pcm(&pcm, DEFAULT_SILERO_SPEECH_THRESHOLD);
        // Keeps only sustained run frames 35..39 padded by ±1 frame -> frames 34..40 (6 frames).
        assert_eq!(extracted.len(), 6 * SILERO_VAD_FRAME_SAMPLES);
        assert_eq!(extracted[0], 34.0);
        assert_eq!(*extracted.last().unwrap(), 39.0);
        // Neither the 1s leading breath (0..31) nor the isolated click (31) leaked into the clip.
        assert!(extracted.iter().all(|v| (34.0..=39.0).contains(v)));

        // Pure breath / silence with zero sustained speech runs returns empty PCM so speaker
        // verification returns `None` instead of false-rejecting on breath noise.
        let pure_breath = SileroVadAnalysis {
            probs: vec![0.027; 32],
            max_prob: 0.027,
            inference_ms: 1.0,
        };
        assert!(pure_breath
            .extract_speech_pcm(
                &pcm[..32 * SILERO_VAD_FRAME_SAMPLES],
                DEFAULT_SILERO_SPEECH_THRESHOLD
            )
            .is_empty());
    }
}
