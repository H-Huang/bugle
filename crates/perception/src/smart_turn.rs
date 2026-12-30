//! On-device semantic + prosodic End-of-Turn predictor powered by Smart Turn
//! (~8.7 MB local ONNX model, ~10–15 ms on CPU).
//!
//! Takes up to the trailing 8 seconds of 16 kHz mono speech PCM, extracts the exact
//! `[1, 80, 800]` log-mel spectrogram via `dictation_core::extract_smart_turn_mel_features`,
//! and returns `p_eou ∈ [0.0, 1.0]` representing the probability that the speaker has
//! finished their turn (falling back to `None` cleanly if the model is not yet cached).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use dictation_core::{extract_smart_turn_mel_features, SMART_TURN_N_FRAMES, SMART_TURN_N_MELS};
use futures_util::StreamExt;
use ort::environment::Environment;
use ort::ep::CPU;
use ort::session::{builder::GraphOptimizationLevel, RunOptions, Session};
use ort::value::TensorRef;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use crate::whisper::{finalize_sha256_hex, verify_sha256_digest, whisper_models_dir};

/// Cached Smart Turn ONNX model filename, pinned to immutable HF commit + SHA-256.
pub const SMART_TURN_FILENAME: &str = "smart-turn-v3.2-cpu.onnx";
const SMART_TURN_SOURCES: &[(&str, &str)] = &[(
    "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx",
    "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f",
)];
const MIN_SMART_TURN_BYTES: u64 = 4_000_000;

struct CachedSmartTurn {
    model_path: PathBuf,
    _env: Environment,
    session: Session,
    run_options: RunOptions,
}

static SMART_TURN_CACHE: OnceLock<Mutex<Option<CachedSmartTurn>>> = OnceLock::new();
static SMART_TURN_DOWNLOAD_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
static SMART_TURN_LOADED: AtomicBool = AtomicBool::new(false);
static SMART_TURN_SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);

fn smart_turn_cache() -> &'static Mutex<Option<CachedSmartTurn>> {
    SMART_TURN_CACHE.get_or_init(|| Mutex::new(None))
}

fn smart_turn_download_lock() -> &'static tokio::sync::Mutex<()> {
    SMART_TURN_DOWNLOAD_LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

fn is_valid_onnx_file(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() >= MIN_SMART_TURN_BYTES)
        .unwrap_or(false)
}

/// Returns the cached Smart Turn ONNX path if already downloaded and valid on disk.
pub fn find_cached_smart_turn_model() -> Option<PathBuf> {
    let candidate = whisper_models_dir().join(SMART_TURN_FILENAME);
    if is_valid_onnx_file(&candidate) {
        Some(candidate)
    } else {
        None
    }
}

/// Returns true if Smart Turn is loaded in memory or cached on disk.
/// Uses a lock-free atomic fast path once loaded (and a 5s TTL negative-probe cache when
/// missing) so live dictation loops perform zero disk I/O in both states.
pub fn is_smart_turn_available() -> bool {
    use std::sync::atomic::AtomicU64;
    use std::time::{SystemTime, UNIX_EPOCH};

    const NEGATIVE_PROBE_TTL_MS: u64 = 5_000;
    static LAST_NEGATIVE_PROBE_MS: AtomicU64 = AtomicU64::new(0);

    if SMART_TURN_SHUTTING_DOWN.load(Ordering::Relaxed) {
        return false;
    }
    if SMART_TURN_LOADED.load(Ordering::Acquire) {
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
    if find_cached_smart_turn_model().is_some() {
        LAST_NEGATIVE_PROBE_MS.store(0, Ordering::Relaxed);
        true
    } else {
        LAST_NEGATIVE_PROBE_MS.store(now_ms.max(1), Ordering::Relaxed);
        false
    }
}

/// Downloads the ~8.7 MB Smart Turn CPU ONNX model into the local models cache
/// if missing, and pre-loads the ONNX Runtime CPU session. Safe to call repeatedly.
pub async fn ensure_smart_turn_model() -> Result<PathBuf> {
    if let Some(existing) = find_cached_smart_turn_model() {
        let warm_path = existing.clone();
        let _ = tokio::task::spawn_blocking(move || ensure_session_loaded(&warm_path)).await;
        return Ok(existing);
    }

    let _guard = smart_turn_download_lock().lock().await;
    if let Some(existing) = find_cached_smart_turn_model() {
        return Ok(existing);
    }

    let dir = whisper_models_dir();
    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("failed to create Smart Turn models dir {}", dir.display()))?;

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(30))
        .build()
        .context("failed to build HTTP client for Smart Turn download")?;

    let mut last_err = anyhow!("no Smart Turn download URLs configured");
    for &(url, expected_sha256) in SMART_TURN_SOURCES {
        let final_path = dir.join(SMART_TURN_FILENAME);
        let part_path = dir.join(format!("{SMART_TURN_FILENAME}.part"));

        tracing::info!(%url, "downloading Smart Turn ONNX model (~8.7 MB)");
        let res: Result<PathBuf> = async {
            let resp = tokio::time::timeout(Duration::from_secs(25), client.get(url).send())
                .await
                .map_err(|_| anyhow!("timed out connecting to {url}"))?
                .with_context(|| format!("failed to download Smart Turn from {url}"))?;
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
                tokio::time::timeout(Duration::from_secs(30), stream.next())
                    .await
                    .map_err(|_| anyhow!("Smart Turn download stalled"))?
            {
                let chunk = chunk.context("error streaming Smart Turn bytes")?;
                hasher.update(&chunk);
                file.write_all(&chunk).await?;
                bytes += chunk.len() as u64;
            }
            file.flush().await?;
            drop(file);
            if bytes < MIN_SMART_TURN_BYTES {
                let _ = tokio::fs::remove_file(&part_path).await;
                return Err(anyhow!(
                    "downloaded Smart Turn file too small ({bytes} bytes)"
                ));
            }
            let actual_sha256 = finalize_sha256_hex(hasher);
            if let Err(err) =
                verify_sha256_digest(&actual_sha256, expected_sha256, SMART_TURN_FILENAME)
            {
                let _ = tokio::fs::remove_file(&part_path).await;
                return Err(err);
            }
            tokio::fs::rename(&part_path, &final_path).await?;
            Ok(final_path)
        }
        .await;

        match res {
            Ok(path) => {
                let verify_path = path.clone();
                let loaded = tokio::task::spawn_blocking(move || ensure_session_loaded(&verify_path))
                    .await
                    .unwrap_or(false);
                if loaded {
                    tracing::info!(path = %path.display(), "Smart Turn ONNX model ready");
                    return Ok(path);
                }
                tracing::warn!(
                    path = %path.display(),
                    "downloaded Smart Turn ONNX failed to load; removing corrupt cache"
                );
                let _ = tokio::fs::remove_file(&path).await;
                last_err = anyhow!("downloaded Smart Turn ONNX failed to load");
            }
            Err(err) => {
                let _ = tokio::fs::remove_file(&part_path).await;
                last_err = err;
            }
        }
    }

    Err(last_err)
}

fn ensure_session_loaded(path: &Path) -> bool {
    if SMART_TURN_SHUTTING_DOWN.load(Ordering::Relaxed) {
        return false;
    }
    let mut guard = smart_turn_cache().lock();
    if let Some(ref cached) = *guard {
        if cached.model_path == path {
            return true;
        }
    }
    let env = match crate::shared_ort_environment() {
        Ok(env) => env,
        Err(err) => {
            tracing::warn!(?err, "failed to initialize ONNX Runtime environment");
            return false;
        }
    };
    let builder = match Session::builder(&env) {
        Ok(b) => b,
        Err(err) => {
            tracing::warn!(?err, "failed to create ONNX SessionBuilder");
            return false;
        }
    };
    // Scale intra-op threads to half the logical core count clamped to [2, 6] (e.g. 4 on 8-core
    // Apple Silicon, 6 on 12-16 core Max) — cuts Smart Turn latency from ~29 ms to ~12 ms (~2.5x
    // faster) with identical end-of-turn probabilities. Enable CPU arena shrinkage per run so the
    // ~27 MB activation scratch arena is reclaimed between turns (~14 MB idle footprint).
    let intra_threads = std::thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(2, 6))
        .unwrap_or(4);

    let _qos = crate::qos::InteractiveQosGuard::enter();
    let session_res: Result<(Session, RunOptions), String> = (|| {
        let mut b = builder
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| e.to_string())?
            .with_intra_threads(intra_threads)
            .map_err(|e| e.to_string())?
            .with_inter_threads(1)
            .map_err(|e| e.to_string())?
            .with_parallel_execution(false)
            .map_err(|e| e.to_string())?
            .with_memory_pattern(true)
            .map_err(|e| e.to_string())?
            .with_execution_providers([CPU::default().with_arena_allocator(true).build()])
            .map_err(|e| e.to_string())?
            .with_intra_op_spinning(false)
            .map_err(|e| e.to_string())?
            .with_inter_op_spinning(false)
            .map_err(|e| e.to_string())?
            .with_flush_to_zero()
            .map_err(|e| e.to_string())?
            .with_approximate_gelu()
            .map_err(|e| e.to_string())?;
        let session = b.commit_from_file(path).map_err(|e| e.to_string())?;
        let mut run_options = RunOptions::new().map_err(|e| e.to_string())?;
        run_options
            .set("memory.enable_memory_arena_shrinkage", "cpu:0")
            .map_err(|e| e.to_string())?;
        Ok((session, run_options))
    })();

    match session_res {
        Ok((session, run_options)) => {
            *guard = Some(CachedSmartTurn {
                model_path: path.to_path_buf(),
                _env: env,
                session,
                run_options,
            });
            SMART_TURN_LOADED.store(true, Ordering::Release);
            true
        }
        Err(err) => {
            tracing::warn!(path = %path.display(), ?err, "failed to load Smart Turn ONNX session");
            false
        }
    }
}

/// Drops the cached ONNX Runtime session on clean app exit.
pub fn clear_smart_turn_cache() {
    SMART_TURN_SHUTTING_DOWN.store(true, Ordering::SeqCst);
    SMART_TURN_LOADED.store(false, Ordering::SeqCst);
    if let Some(cell) = SMART_TURN_CACHE.get() {
        if let Some(mut guard) = cell.try_lock() {
            *guard = None;
        }
    }
}

/// Runs Smart Turn CPU inference on up to the last 8 seconds of 16 kHz mono audio
/// and returns the end-of-turn completion probability `p_eou ∈ [0.0, 1.0]`.
///
/// Returns `None` cleanly if the model is not cached on disk yet or if audio is empty.
/// Note: the ONNX model outputs an already-sigmoid probability (do NOT apply sigmoid again).
pub fn predict_smart_turn_eou(pcm_16k: &[f32]) -> Option<f32> {
    if SMART_TURN_SHUTTING_DOWN.load(Ordering::Relaxed) || pcm_16k.len() < 1600 {
        return None;
    }
    let _qos = crate::qos::InteractiveQosGuard::enter();

    if !SMART_TURN_LOADED.load(Ordering::Acquire) {
        let path = find_cached_smart_turn_model()?;
        if !ensure_session_loaded(&path) {
            return None;
        }
    }

    let t0 = Instant::now();
    let mel = extract_smart_turn_mel_features(pcm_16k);
    let tensor = TensorRef::from_array_view((
        [1usize, SMART_TURN_N_MELS, SMART_TURN_N_FRAMES],
        mel.as_slice(),
    ))
    .ok()?;

    let mut guard = smart_turn_cache().lock();
    let cached = guard.as_mut()?;
    let outputs = match cached
        .session
        .run_with_options(ort::inputs!["input_features" => tensor], &cached.run_options)
    {
        Ok(o) => o,
        Err(err) => {
            tracing::warn!(?err, "Smart Turn ONNX inference failed");
            return None;
        }
    };

    let (_, data) = outputs[0].try_extract_tensor::<f32>().ok()?;
    let raw = data.first().copied()?;
    if !raw.is_finite() {
        return None;
    }
    let prob = raw.clamp(0.0, 1.0);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    tracing::debug!(
        p_eou = format!("{prob:.3}"),
        audio_secs = format!("{:.2}", pcm_16k.len() as f64 / 16_000.0),
        elapsed_ms = format!("{elapsed_ms:.1}"),
        "Smart Turn inference completed"
    );
    Some(prob)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_or_tiny_audio_returns_none_gracefully() {
        assert_eq!(predict_smart_turn_eou(&[]), None);
        assert_eq!(predict_smart_turn_eou(&[0.0; 800]), None);
    }

    #[tokio::test]
    #[ignore = "downloads ~8.7 MB Smart Turn ONNX model from Hugging Face and runs CPU inference"]
    async fn smart_turn_downloads_and_infers_finite_probability() {
        let path = ensure_smart_turn_model()
            .await
            .expect("should download Smart Turn ONNX");
        assert!(path.exists());
        // 2 seconds of gentle synthetic tone + 0.5s trailing silence
        let mut pcm = Vec::with_capacity(40_000);
        for i in 0..32_000 {
            let t = i as f32 / 16_000.0;
            pcm.push(0.15 * (2.0 * std::f32::consts::PI * 220.0 * t).sin());
        }
        pcm.resize(40_000, 0.0);
        let t0 = Instant::now();
        let prob = predict_smart_turn_eou(&pcm).expect("inference should return probability");
        let ms = t0.elapsed().as_millis();
        println!("Smart Turn p_eou={prob:.4} in {ms} ms");
        assert!((0.0..=1.0).contains(&prob));
    }
}
