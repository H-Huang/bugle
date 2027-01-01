//! On-device NVIDIA Parakeet TDT 0.6B v2 (English, CC-BY-4.0) speech-to-text engine
//! powered by ONNX Runtime (`ort`) on CPU.
//!
//! Runs the INT8 FastConformer-TDT encoder (`encoder-model.int8.onnx`) and LSTM prediction/joint
//! network (`decoder_joint-model.int8.onnx`) with tuned CPU thread counts (`intra_op = 2..=6`
//! matching P-core count, `inter_op = 1`), disabled dynamic-shape memory-pattern caching, and
//! per-run CPU arena shrinkage — achieving ~35–70x real-time (~40–240 ms for 1–16 s live windows)
//! with ~530–560 MB steady-state RAM while leaving 100% of Apple Metal GPU free for local LLM
//! inference and UI rendering.
//!
//! Audio preprocessing reproduces NeMo's `AudioToMelSpectrogramPreprocessor` (128 Slaney mel
//! bins, 16 kHz, `n_fft=512`, `win_length=400`, `hop_length=160`, `preemph=0.97`, per-feature
//! mean/std normalization) via `dictation_core::extract_nemo_128_mel_features` (compiled with
//! `opt-level = 2` even in dev builds, using a 2-frame-at-once 512-pt complex FFT).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use dictation_core::{
    argmax_f32, extract_nemo_128_mel_features, softmax_prob_at_with_boost,
    transpose_encoder_frames_into, BpeTokenizer, ContextBiasConfig, ContextBiasTrie,
    NEMO_FRAME_MS, NEMO_N_MELS,
};
use futures_util::StreamExt;
use ort::environment::Environment;
use ort::ep::CPU;
use ort::session::{builder::GraphOptimizationLevel, RunOptions, Session};
use ort::value::TensorRef;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use shared_types::WhisperModelInfo;
use tokio::io::AsyncWriteExt;

use crate::whisper::{
    finalize_sha256_hex, verify_sha256_digest, whisper_models_dir, DownloadProgress,
    WhisperStageTimings, WhisperTimedSegment, WhisperTranscriptionResult,
};

/// Canonical catalog model ID for NVIDIA Parakeet TDT 0.6B v2 (English, INT8 ONNX).
pub const PARAKEET_TDT_V2_MODEL_ID: &str = "parakeet-tdt-0.6b-v2";
pub const PARAKEET_TDT_V2_LABEL: &str =
    "Parakeet TDT 0.6B v2 (English) — Recommended (~616 MB)";
pub const PARAKEET_TDT_V2_DIRNAME: &str = "parakeet-tdt-0.6b-v2-int8";
pub const PARAKEET_TDT_V2_SIZE_MB: u64 = 616;
/// Optional Stage 2 personalized `decoder_joint` overlay produced by `voice-lora parakeet train`.
/// Stored alongside stock `decoder_joint-model.int8.onnx` so rollback is instant and lossless.
pub const PARAKEET_PERSONAL_DECODER_FILENAME: &str = "decoder_joint-personal.int8.onnx";

const HF_REPO_BASE: &str =
    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45";
const HF_CACHE_REPO_DIR: &str = "models--istupakov--parakeet-tdt-0.6b-v2-onnx";

#[derive(Debug, Clone, Copy)]
struct ParakeetAssetSpec {
    filename: &'static str,
    size_bytes: u64,
    sha256: &'static str,
}

const PARAKEET_ASSETS: &[ParakeetAssetSpec] = &[
    ParakeetAssetSpec {
        filename: "encoder-model.int8.onnx",
        size_bytes: 636_386_400,
        sha256: "4aa078000b297e76b2620d1d07becfb1fd612971845fd3e27fcca35e9114d89d",
    },
    ParakeetAssetSpec {
        filename: "decoder_joint-model.int8.onnx",
        size_bytes: 9_716_793,
        sha256: "097d6c656ab40d266b8030c369a4d836934cb7f3aaea7b8827a37784a1b6ee19",
    },
    ParakeetAssetSpec {
        filename: "vocab.txt",
        size_bytes: 9_384,
        sha256: "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d",
    },
];

const DECODER_LAYERS: usize = 2;
const DECODER_HIDDEN_SIZE: usize = 640;
const MAX_TOKENS_PER_STEP: usize = 10;

/// Returns `true` if `model_id` refers to a Parakeet TDT ONNX model.
pub fn is_parakeet_model_id(model_id: &str) -> bool {
    let trimmed = model_id.trim();
    trimmed.eq_ignore_ascii_case(PARAKEET_TDT_V2_MODEL_ID)
        || trimmed.eq_ignore_ascii_case(PARAKEET_TDT_V2_DIRNAME)
        || trimmed.eq_ignore_ascii_case("parakeet")
        || trimmed.eq_ignore_ascii_case("parakeet-v2")
}

/// Directory storing the local Parakeet TDT v2 INT8 ONNX model files.
pub fn parakeet_model_dir() -> PathBuf {
    whisper_models_dir().join(PARAKEET_TDT_V2_DIRNAME)
}

fn is_valid_asset(dir: &Path, spec: &ParakeetAssetSpec) -> bool {
    let path = dir.join(spec.filename);
    std::fs::metadata(&path)
        .map(|m| m.is_file() && m.len() == spec.size_bytes)
        .unwrap_or(false)
}

/// Returns `true` when all Parakeet TDT v2 INT8 assets exist with expected byte sizes on disk.
pub fn is_parakeet_downloaded() -> bool {
    let dir = parakeet_model_dir();
    PARAKEET_ASSETS.iter().all(|a| is_valid_asset(&dir, a))
}

/// Catalog entry surfaced in Settings -> Voice alongside built-in Whisper models.
pub fn parakeet_model_info() -> WhisperModelInfo {
    let dir = parakeet_model_dir();
    WhisperModelInfo {
        id: PARAKEET_TDT_V2_MODEL_ID.to_string(),
        label: PARAKEET_TDT_V2_LABEL.to_string(),
        filename: PARAKEET_TDT_V2_DIRNAME.to_string(),
        size_mb: PARAKEET_TDT_V2_SIZE_MB,
        multilingual: false,
        recommended: true,
        downloaded: is_parakeet_downloaded(),
        path: dir.to_string_lossy().into_owned(),
    }
}

struct ParakeetVocab {
    tokens: Vec<String>,
    blank_idx: usize,
}

impl ParakeetVocab {
    fn load(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read Parakeet vocab at {}", path.display()))?;
        Self::parse(&content)
    }

    fn parse(content: &str) -> Result<Self> {
        let mut pairs: Vec<(usize, String)> = Vec::new();
        for line in content.lines() {
            let trimmed = line.trim_end_matches('\r');
            if trimmed.is_empty() {
                continue;
            }
            let Some((tok, id_str)) = trimmed.rsplit_once(' ') else {
                continue;
            };
            let id: usize = id_str
                .parse()
                .with_context(|| format!("invalid Parakeet vocab token id: {id_str}"))?;
            pairs.push((id, tok.replace('\u{2581}', " ")));
        }
        if pairs.is_empty() {
            return Err(anyhow!("Parakeet vocab.txt is empty"));
        }
        let max_id = pairs.iter().map(|(id, _)| *id).max().unwrap_or(0);
        let mut tokens = vec![String::new(); max_id + 1];
        let mut blank_idx = None;
        for (id, tok) in pairs {
            if tok == "<blk>" {
                blank_idx = Some(id);
            }
            tokens[id] = tok;
        }
        let blank_idx = blank_idx.ok_or_else(|| anyhow!("Parakeet vocab.txt missing <blk> token"))?;
        Ok(Self { tokens, blank_idx })
    }

    fn vocab_size(&self) -> usize {
        self.tokens.len()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DecoderFileFingerprint {
    path: PathBuf,
    len: u64,
    modified: Option<std::time::SystemTime>,
}

struct CachedParakeetEngine {
    model_dir: PathBuf,
    /// Fingerprint of the active decoder candidate (`decoder_joint-personal.int8.onnx` if present
    /// and non-empty, else stock `decoder_joint-model.int8.onnx`) observed when this engine was
    /// loaded. Tracking the candidate fingerprint enables automatic hot-reload whenever a Stage 2
    /// overlay is promoted, updated, or reverted on disk without thrashing on a corrupt overlay.
    decoder_fingerprint: DecoderFileFingerprint,
    _env: Environment,
    state: Mutex<ParakeetSessions>,
    last_used_ms: AtomicU64,
}

/// Minimum peak encoder frame count (~10s @ 10 ms/frame) before a post-rollover / new-utterance
/// drop triggers CPU arena shrinkage. Keeps hot growing streaming passes reusing warm slabs.
const ARENA_SHRINK_PEAK_THRESHOLD_FRAMES: usize = 1_000;
/// Single-pass frame count (~16s @ 10 ms/frame) at or above which transient large slabs are
/// shrunk immediately after the pass (e.g. long one-shot or full-window final passes).
const ARENA_SHRINK_LARGE_PASS_FRAMES: usize = 1_600;

/// Decides whether the encoder should run with `memory.enable_memory_arena_shrinkage = "cpu:0"`.
///
/// Shrinking on *every* 250 ms streaming pass forces ORT to tear down and re-fault tens of MB of
/// FastConformer activation slabs 4×/sec mid-utterance. Instead, reuse warm arena slabs across
/// growing streaming passes and shrink only after a rollover/new-utterance drop from a >=10s peak
/// or after a >=16s large pass.
fn should_shrink_parakeet_arena(n_frames: usize, peak_encoder_frames: usize) -> bool {
    n_frames >= ARENA_SHRINK_LARGE_PASS_FRAMES
        || (peak_encoder_frames >= ARENA_SHRINK_PEAK_THRESHOLD_FRAMES
            && n_frames.saturating_mul(2) <= peak_encoder_frames)
}

struct ParakeetSessions {
    encoder: Session,
    encoder_run_options_hot: RunOptions,
    encoder_run_options_shrink: RunOptions,
    peak_encoder_frames: usize,
    encoder_frames_buf: Vec<f32>,
    decoder_joint: Session,
    vocab: ParakeetVocab,
    tokenizer: BpeTokenizer,
    /// Cached compiled shallow-fusion context-bias trie keyed by the normalized hotword list,
    /// avoiding any per-pass BPE encoding or Aho-Corasick rebuild across live streaming passes.
    cached_bias: Option<(Vec<String>, Arc<ContextBiasTrie>)>,
}

static PARAKEET_CACHE: OnceLock<Mutex<Option<Arc<CachedParakeetEngine>>>> = OnceLock::new();
static PARAKEET_LOAD_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
static PARAKEET_DOWNLOAD_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
static PARAKEET_SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);
static PARAKEET_PROCESS_START: OnceLock<Instant> = OnceLock::new();

fn parakeet_cache() -> &'static Mutex<Option<Arc<CachedParakeetEngine>>> {
    PARAKEET_CACHE.get_or_init(|| Mutex::new(None))
}

fn parakeet_load_lock() -> &'static Mutex<()> {
    PARAKEET_LOAD_LOCK.get_or_init(|| Mutex::new(()))
}

fn parakeet_download_lock() -> &'static tokio::sync::Mutex<()> {
    PARAKEET_DOWNLOAD_LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

fn monotonic_ms() -> u64 {
    let start = PARAKEET_PROCESS_START.get_or_init(Instant::now);
    start.elapsed().as_millis() as u64
}

/// Returns the path where Stage 2 personalized `decoder_joint` ONNX overlays live.
pub fn parakeet_personal_decoder_path() -> PathBuf {
    parakeet_model_dir().join(PARAKEET_PERSONAL_DECODER_FILENAME)
}

/// Returns `true` when a non-empty personalized `decoder_joint-personal.int8.onnx` exists on disk.
pub fn has_personal_parakeet_decoder() -> bool {
    let p = parakeet_personal_decoder_path();
    std::fs::metadata(&p).map(|m| m.is_file() && m.len() > 0).unwrap_or(false)
}

/// Evicts the cached Parakeet ONNX sessions without poisoning process shutdown so the next
/// transcription reloads fresh weights (e.g. immediately after promoting or reverting a Stage 2
/// `decoder_joint-personal.int8.onnx` overlay).
pub fn reload_parakeet_engine() -> bool {
    if PARAKEET_SHUTTING_DOWN.load(Ordering::Relaxed) {
        return false;
    }
    let _load_guard = parakeet_load_lock().lock();
    let evicted = PARAKEET_CACHE.get().and_then(|c| c.lock().take());
    if let Some(engine) = evicted {
        let _in_flight = engine.state.lock();
        drop(_in_flight);
        drop(engine);
        true
    } else {
        false
    }
}

/// Deletes any installed `decoder_joint-personal.int8.onnx` overlay and reloads stock Parakeet
/// on the next transcription.
pub fn clear_parakeet_personal_decoder() -> Result<bool> {
    let p = parakeet_personal_decoder_path();
    let removed = if p.is_file() {
        std::fs::remove_file(&p)
            .with_context(|| format!("failed removing personal Parakeet decoder {}", p.display()))?;
        true
    } else {
        false
    };
    reload_parakeet_engine();
    Ok(removed)
}

/// Picks `decoder_joint-personal.int8.onnx` when present & non-empty, otherwise stock
/// `decoder_joint-model.int8.onnx`.
fn resolve_active_decoder_path(model_dir: &Path) -> (PathBuf, bool) {
    let personal = model_dir.join(PARAKEET_PERSONAL_DECODER_FILENAME);
    if std::fs::metadata(&personal)
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false)
    {
        (personal, true)
    } else {
        (model_dir.join("decoder_joint-model.int8.onnx"), false)
    }
}

/// Captures `(resolved_path, byte_len, mtime)` of the active decoder candidate on disk so
/// `load_or_get_parakeet_engine` can hot-reload automatically when an overlay is promoted,
/// replaced, or reverted while Bugle is running.
fn active_decoder_fingerprint(model_dir: &Path) -> DecoderFileFingerprint {
    let (path, _) = resolve_active_decoder_path(model_dir);
    let (len, modified) = std::fs::metadata(&path)
        .map(|m| (m.len(), m.modified().ok()))
        .unwrap_or((0, None));
    DecoderFileFingerprint {
        path,
        len,
        modified,
    }
}

fn build_parakeet_decoder_session(
    env: &Environment,
    decoder_path: &Path,
    dec_intra_threads: usize,
) -> Result<Session> {
    Session::builder(env)
        .map_err(|e| anyhow!("failed creating Parakeet decoder SessionBuilder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("failed setting decoder opt level: {e}"))?
        .with_intra_threads(dec_intra_threads)
        .map_err(|e| anyhow!("failed setting decoder intra threads: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| anyhow!("failed setting decoder inter threads: {e}"))?
        .with_parallel_execution(false)
        .map_err(|e| anyhow!("failed setting decoder sequential execution: {e}"))?
        .with_memory_pattern(true)
        .map_err(|e| anyhow!("failed configuring decoder memory pattern: {e}"))?
        .with_execution_providers([CPU::default().with_arena_allocator(true).build()])
        .map_err(|e| anyhow!("failed configuring decoder CPU EP: {e}"))?
        .with_intra_op_spinning(false)
        .map_err(|e| anyhow!("failed configuring decoder intra-op spinning: {e}"))?
        .with_inter_op_spinning(false)
        .map_err(|e| anyhow!("failed configuring decoder inter-op spinning: {e}"))?
        .with_flush_to_zero()
        .map_err(|e| anyhow!("failed enabling decoder flush-to-zero: {e}"))?
        .commit_from_file(decoder_path)
        .map_err(|e| anyhow!("failed loading Parakeet decoder {}: {e}", decoder_path.display()))
}

/// Returns `true` when the Parakeet ONNX sessions are already hot in memory.
pub fn is_parakeet_cached() -> bool {
    PARAKEET_CACHE
        .get()
        .and_then(|c| c.try_lock())
        .map(|g| g.is_some())
        .unwrap_or(false)
}

/// Returns `Some("parakeet-tdt-0.6b-v2")` when loaded in memory (non-blocking).
pub fn loaded_parakeet_model() -> Option<String> {
    if is_parakeet_cached() {
        Some(PARAKEET_TDT_V2_MODEL_ID.to_string())
    } else {
        None
    }
}

/// Evicts the cached Parakeet ONNX sessions if idle for at least `idle_after` without interrupting
/// any in-flight transcription.
pub fn evict_idle_parakeet_engine(idle_after: Duration, keep_fast_streaming: bool) -> usize {
    if PARAKEET_SHUTTING_DOWN.load(Ordering::Relaxed) || keep_fast_streaming {
        return 0;
    }
    let Some(cell) = PARAKEET_CACHE.get() else {
        return 0;
    };
    let now_ms = monotonic_ms();
    let idle_ms = idle_after.as_millis() as u64;
    let evicted = {
        let mut guard = cell.lock();
        if let Some(ref engine) = *guard {
            let age_ms = now_ms.saturating_sub(engine.last_used_ms.load(Ordering::Relaxed));
            let idle_ready = age_ms >= idle_ms
                && Arc::strong_count(engine) == 1
                && engine.state.try_lock().is_some();
            if idle_ready {
                guard.take()
            } else {
                None
            }
        } else {
            None
        }
    };
    if let Some(engine) = evicted {
        tracing::info!(
            idle_secs = idle_after.as_secs(),
            "parakeet: evicted idle ONNX engine to reclaim RAM"
        );
        drop(engine);
        1
    } else {
        0
    }
}

/// Cleanly drops cached Parakeet ONNX sessions on app shutdown.
pub fn clear_parakeet_cache() {
    PARAKEET_SHUTTING_DOWN.store(true, Ordering::SeqCst);
    let _load_guard = parakeet_load_lock().lock();
    let evicted = PARAKEET_CACHE.get().and_then(|c| c.lock().take());
    if let Some(engine) = evicted {
        {
            let _in_flight = engine.state.lock();
        }
        drop(engine);
    }
}

/// Time-bounded Parakeet cache teardown for app exit (never blocks main thread past `deadline`).
pub fn clear_parakeet_cache_bounded(deadline: std::time::Instant) {
    PARAKEET_SHUTTING_DOWN.store(true, Ordering::SeqCst);
    let load_guard = loop {
        if let Some(guard) = parakeet_load_lock().try_lock() {
            break guard;
        }
        if std::time::Instant::now() >= deadline {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    };
    let evicted = PARAKEET_CACHE
        .get()
        .and_then(|c| c.try_lock().and_then(|mut g| g.take()));
    drop(load_guard);
    if let Some(engine) = evicted {
        loop {
            if engine.state.try_lock().is_some() {
                drop(engine);
                return;
            }
            if std::time::Instant::now() >= deadline {
                // Intentionally skip dropping while an in-flight inference holds `state`;
                // the OS reclaims all process memory immediately on exit.
                std::mem::forget(engine);
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
}

/// Deletes the cached Parakeet ONNX model directory from disk after evicting active sessions.
pub fn delete_parakeet_model() -> Result<()> {
    let _dl_guard = parakeet_download_lock()
        .try_lock()
        .map_err(|_| anyhow!("Cannot delete Parakeet model while a download is in progress"))?;
    let _load_guard = parakeet_load_lock().lock();

    let evicted = PARAKEET_CACHE.get().and_then(|c| c.lock().take());
    if let Some(engine) = evicted {
        {
            let _in_flight = engine.state.lock();
        }
        drop(engine);
    }

    let dir = parakeet_model_dir();
    if dir.exists() {
        std::fs::remove_dir_all(&dir)
            .with_context(|| format!("failed to delete Parakeet model dir {}", dir.display()))?;
    }
    Ok(())
}

/// Attempts to reuse an already-downloaded HuggingFace Hub blob on disk if its byte size and
/// SHA-256 digest match the pinned asset spec exactly.
fn try_reuse_local_hf_blob(spec: &ParakeetAssetSpec, dest: &Path) -> bool {
    let Some(home) = dirs::home_dir() else {
        return false;
    };
    let blob_path = home
        .join(".cache")
        .join("huggingface")
        .join("hub")
        .join(HF_CACHE_REPO_DIR)
        .join("blobs")
        .join(spec.sha256);
    let resolved_path = std::fs::canonicalize(&blob_path).unwrap_or(blob_path);
    let Ok(meta) = std::fs::metadata(&resolved_path) else {
        return false;
    };
    if !meta.is_file() || meta.len() != spec.size_bytes {
        return false;
    }
    let Ok(mut src) = std::fs::File::open(&resolved_path) else {
        return false;
    };
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        match std::io::Read::read(&mut src, &mut buf) {
            Ok(0) => break,
            Ok(n) => hasher.update(&buf[..n]),
            Err(_) => return false,
        }
    }
    let actual = finalize_sha256_hex(hasher);
    if !actual.eq_ignore_ascii_case(spec.sha256) {
        return false;
    }
    // Remove any pre-existing file or dangling symlink before linking/copying.
    let _ = std::fs::remove_file(dest);
    // Prefer zero-copy hardlink on the same volume (against the canonicalized blob target, never
    // a relative symlink), falling back to a regular copy.
    if std::fs::hard_link(&resolved_path, dest).is_ok() {
        return true;
    }
    std::fs::copy(&resolved_path, dest).is_ok()
}

/// Downloads all missing Parakeet TDT v2 INT8 ONNX assets with SHA-256 verification and unified
/// progress reporting.
pub async fn download_parakeet_model<F>(mut on_progress: F) -> Result<WhisperModelInfo>
where
    F: FnMut(DownloadProgress) + Send,
{
    let _guard = parakeet_download_lock().lock().await;
    let dir = parakeet_model_dir();
    let total_bytes: u64 = PARAKEET_ASSETS.iter().map(|a| a.size_bytes).sum();

    if is_parakeet_downloaded() {
        on_progress(DownloadProgress {
            model_id: PARAKEET_TDT_V2_MODEL_ID.to_string(),
            downloaded_bytes: total_bytes,
            total_bytes: Some(total_bytes),
            done: true,
        });
        return Ok(parakeet_model_info());
    }

    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("failed to create Parakeet model dir {}", dir.display()))?;

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(60))
        .build()
        .context("failed to build HTTP client for Parakeet download")?;

    let mut completed_bytes: u64 = 0;

    for spec in PARAKEET_ASSETS {
        let final_path = dir.join(spec.filename);
        if is_valid_asset(&dir, spec) {
            completed_bytes += spec.size_bytes;
            on_progress(DownloadProgress {
                model_id: PARAKEET_TDT_V2_MODEL_ID.to_string(),
                downloaded_bytes: completed_bytes,
                total_bytes: Some(total_bytes),
                done: false,
            });
            continue;
        }

        // Fast verified local reuse if the user already has the exact HuggingFace blob cached.
        let reuse_path = final_path.clone();
        let spec_copy = *spec;
        let reused = tokio::task::spawn_blocking(move || try_reuse_local_hf_blob(&spec_copy, &reuse_path))
            .await
            .unwrap_or(false);
        if reused && is_valid_asset(&dir, spec) {
            tracing::info!(file = spec.filename, "parakeet: reused verified local HF blob");
            completed_bytes += spec.size_bytes;
            on_progress(DownloadProgress {
                model_id: PARAKEET_TDT_V2_MODEL_ID.to_string(),
                downloaded_bytes: completed_bytes,
                total_bytes: Some(total_bytes),
                done: false,
            });
            continue;
        }

        let part_path = dir.join(format!("{}.part", spec.filename));
        let url = format!("{HF_REPO_BASE}/{}", spec.filename);
        tracing::info!(%url, size_bytes = spec.size_bytes, "downloading Parakeet TDT asset");

        let resp = tokio::time::timeout(Duration::from_secs(30), client.get(&url).send())
            .await
            .map_err(|_| anyhow!("timed out connecting to {url}"))?
            .with_context(|| format!("failed downloading Parakeet asset from {url}"))?;
        if !resp.status().is_success() {
            return Err(anyhow!("HTTP {} downloading {url}", resp.status()));
        }

        let mut file = tokio::fs::File::create(&part_path)
            .await
            .with_context(|| format!("failed creating {}", part_path.display()))?;
        let mut stream = resp.bytes_stream();
        let mut hasher = Sha256::new();
        let mut asset_bytes: u64 = 0;
        let mut last_emit = Instant::now();

        while let Some(chunk_res) = tokio::time::timeout(Duration::from_secs(45), stream.next())
            .await
            .map_err(|_| anyhow!("Parakeet download stalled for {}", spec.filename))?
        {
            let chunk = chunk_res.with_context(|| format!("error streaming {}", spec.filename))?;
            hasher.update(&chunk);
            file.write_all(&chunk).await?;
            asset_bytes += chunk.len() as u64;
            if last_emit.elapsed() >= Duration::from_millis(120) {
                on_progress(DownloadProgress {
                    model_id: PARAKEET_TDT_V2_MODEL_ID.to_string(),
                    downloaded_bytes: completed_bytes + asset_bytes,
                    total_bytes: Some(total_bytes),
                    done: false,
                });
                last_emit = Instant::now();
            }
        }
        file.flush().await?;
        drop(file);

        let actual_sha = finalize_sha256_hex(hasher);
        if let Err(err) = verify_sha256_digest(&actual_sha, spec.sha256, spec.filename) {
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err(err);
        }
        tokio::fs::rename(&part_path, &final_path).await?;
        completed_bytes += asset_bytes;
        on_progress(DownloadProgress {
            model_id: PARAKEET_TDT_V2_MODEL_ID.to_string(),
            downloaded_bytes: completed_bytes,
            total_bytes: Some(total_bytes),
            done: false,
        });
    }

    on_progress(DownloadProgress {
        model_id: PARAKEET_TDT_V2_MODEL_ID.to_string(),
        downloaded_bytes: total_bytes,
        total_bytes: Some(total_bytes),
        done: true,
    });
    Ok(parakeet_model_info())
}

fn load_or_get_parakeet_engine() -> Result<Arc<CachedParakeetEngine>> {
    if PARAKEET_SHUTTING_DOWN.load(Ordering::Relaxed) {
        return Err(anyhow!("Parakeet engine is shutting down"));
    }
    let dir = parakeet_model_dir();
    let current_fp = active_decoder_fingerprint(&dir);
    if let Some(existing) = parakeet_cache().lock().as_ref() {
        if existing.model_dir == dir && existing.decoder_fingerprint == current_fp {
            existing.last_used_ms.store(monotonic_ms(), Ordering::Relaxed);
            return Ok(Arc::clone(existing));
        }
    }

    let _load_guard = parakeet_load_lock().lock();
    if PARAKEET_SHUTTING_DOWN.load(Ordering::Relaxed) {
        return Err(anyhow!("Parakeet engine is shutting down"));
    }
    let current_fp = active_decoder_fingerprint(&dir);
    if let Some(existing) = parakeet_cache().lock().as_ref() {
        if existing.model_dir == dir && existing.decoder_fingerprint == current_fp {
            existing.last_used_ms.store(monotonic_ms(), Ordering::Relaxed);
            return Ok(Arc::clone(existing));
        }
    }

    // Elevate to USER_INTERACTIVE *before* building ORT sessions so the intra-op worker
    // threadpool inherits P-core interactive QoS on macOS instead of `QOS_CLASS_DEFAULT`
    // (which gets demoted to E-cores behind background `rustc`/Cargo builds).
    let _qos = crate::qos::InteractiveQosGuard::enter();

    let t0 = Instant::now();
    let encoder_path = dir.join("encoder-model.int8.onnx");
    let stock_decoder_path = dir.join("decoder_joint-model.int8.onnx");
    let (candidate_decoder_path, candidate_is_personal) = resolve_active_decoder_path(&dir);
    let vocab_path = dir.join("vocab.txt");

    let vocab = ParakeetVocab::load(&vocab_path)?;

    let env = crate::shared_ort_environment()?;

    // Scale encoder intra-op threads to half the logical core count clamped to [2, 6]:
    // stays strictly on P-cores on Apple Silicon (4 on 8-core M1/M2/M3, 6 on 12-16 core Max),
    // avoiding E-core stragglers while keeping 0% Metal GPU contention.
    let enc_intra_threads = std::thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(2, 6))
        .unwrap_or(4);
    let dec_intra_threads = 2usize;

    // Disable memory-pattern caching on the dynamic-length FastConformer encoder so ORT does not
    // retain separate activation layouts for every distinct utterance length, and enable CPU arena
    // shrinkage per run so transient 16-30s activation slabs are returned immediately after each pass.
    let encoder = Session::builder(&env)
        .map_err(|e| anyhow!("failed creating Parakeet encoder SessionBuilder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("failed setting encoder opt level: {e}"))?
        .with_intra_threads(enc_intra_threads)
        .map_err(|e| anyhow!("failed setting encoder intra threads: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| anyhow!("failed setting encoder inter threads: {e}"))?
        .with_parallel_execution(false)
        .map_err(|e| anyhow!("failed setting encoder sequential execution: {e}"))?
        .with_memory_pattern(false)
        .map_err(|e| anyhow!("failed disabling encoder memory pattern: {e}"))?
        .with_execution_providers([CPU::default().with_arena_allocator(true).build()])
        .map_err(|e| anyhow!("failed configuring encoder CPU EP: {e}"))?
        .with_intra_op_spinning(false)
        .map_err(|e| anyhow!("failed configuring encoder intra-op spinning: {e}"))?
        .with_inter_op_spinning(false)
        .map_err(|e| anyhow!("failed configuring encoder inter-op spinning: {e}"))?
        .with_flush_to_zero()
        .map_err(|e| anyhow!("failed enabling encoder flush-to-zero: {e}"))?
        .with_approximate_gelu()
        .map_err(|e| anyhow!("failed enabling encoder fast GELU: {e}"))?
        .commit_from_file(&encoder_path)
        .map_err(|e| anyhow!("failed loading Parakeet encoder {}: {e}", encoder_path.display()))?;

    let encoder_run_options_hot = RunOptions::new()
        .map_err(|e| anyhow!("failed creating Parakeet encoder hot RunOptions: {e}"))?;
    let mut encoder_run_options_shrink = RunOptions::new()
        .map_err(|e| anyhow!("failed creating Parakeet encoder shrink RunOptions: {e}"))?;
    encoder_run_options_shrink
        .set("memory.enable_memory_arena_shrinkage", "cpu:0")
        .map_err(|e| anyhow!("failed enabling Parakeet CPU arena shrinkage: {e}"))?;

    let (decoder_joint, using_personal_decoder) = if candidate_is_personal {
        match build_parakeet_decoder_session(&env, &candidate_decoder_path, dec_intra_threads) {
            Ok(sess) => (sess, true),
            Err(err) => {
                tracing::warn!(
                    personal_path = %candidate_decoder_path.display(),
                    error = %err,
                    "parakeet: failed loading personal decoder overlay; falling back to stock decoder"
                );
                (
                    build_parakeet_decoder_session(&env, &stock_decoder_path, dec_intra_threads)?,
                    false,
                )
            }
        }
    } else {
        (
            build_parakeet_decoder_session(&env, &stock_decoder_path, dec_intra_threads)?,
            false,
        )
    };

    let tokenizer = BpeTokenizer::new(vocab.tokens.clone(), vocab.blank_idx);
    let engine = Arc::new(CachedParakeetEngine {
        model_dir: dir,
        decoder_fingerprint: current_fp,
        _env: env,
        state: Mutex::new(ParakeetSessions {
            encoder,
            encoder_run_options_hot,
            encoder_run_options_shrink,
            peak_encoder_frames: 0,
            encoder_frames_buf: Vec::new(),
            decoder_joint,
            vocab,
            tokenizer,
            cached_bias: None,
        }),
        last_used_ms: AtomicU64::new(monotonic_ms()),
    });
    *parakeet_cache().lock() = Some(Arc::clone(&engine));
    tracing::info!(
        load_ms = format!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
        enc_intra_threads,
        dec_intra_threads,
        using_personal_decoder,
        "parakeet: loaded TDT 0.6B v2 INT8 ONNX sessions on CPU"
    );
    Ok(engine)
}

/// Pre-warms the Parakeet ONNX sessions if already downloaded on disk.
pub fn prewarm_parakeet_model() -> Result<()> {
    if !is_parakeet_downloaded() || is_parakeet_cached() {
        return Ok(());
    }
    let engine = load_or_get_parakeet_engine()?;
    let warmup_pcm = vec![0.0f32; 8_000]; // 0.5s silence warmup
    let _ = run_parakeet_inference_inner(&engine, &warmup_pcm, &[], None);
    Ok(())
}

// ============================================================================
// TDT Greedy Decoding & Timed Segment Reconstruction
// ============================================================================

#[derive(Debug, Clone)]
struct EmittedToken {
    id: usize,
    start_frame: usize,
    end_frame: usize,
    prob: f32,
}

fn softmax_prob_at(logits: &[f32], target_idx: usize) -> f32 {
    softmax_prob_at_with_boost(logits, target_idx, 0.0)
}

fn build_text_and_segments(
    emitted: &[EmittedToken],
    vocab: &ParakeetVocab,
) -> (String, Vec<WhisperTimedSegment>, Option<f32>, Option<f32>) {
    if emitted.is_empty() {
        return (String::new(), Vec::new(), None, None);
    }

    let mut full = String::new();
    let mut segments: Vec<WhisperTimedSegment> = Vec::new();
    let mut cur_text = String::new();
    let mut cur_start_ms: Option<u32> = None;
    let mut cur_end_ms: u32 = 0;

    let mut prob_sum = 0.0f64;
    let mut prob_min = 1.0f32;

    for tok in emitted {
        let piece = vocab.tokens.get(tok.id).map(String::as_str).unwrap_or("");
        full.push_str(piece);
        prob_sum += tok.prob as f64;
        if tok.prob < prob_min {
            prob_min = tok.prob;
        }

        let start_ms = (tok.start_frame as u32).saturating_mul(NEMO_FRAME_MS);
        let end_ms = (tok.end_frame.max(tok.start_frame + 1) as u32).saturating_mul(NEMO_FRAME_MS);
        if cur_start_ms.is_none() {
            cur_start_ms = Some(start_ms);
        }
        cur_text.push_str(piece);
        cur_end_ms = end_ms;

        let trimmed_piece = piece.trim_end();
        let ends_sentence = trimmed_piece.ends_with('.')
            || trimmed_piece.ends_with('?')
            || trimmed_piece.ends_with('!');
        if ends_sentence {
            let seg_text = cur_text.trim().to_string();
            if !seg_text.is_empty() {
                segments.push(WhisperTimedSegment {
                    start_ms: cur_start_ms.unwrap_or(start_ms),
                    end_ms: cur_end_ms,
                    text: seg_text,
                });
            }
            cur_text.clear();
            cur_start_ms = None;
        }
    }

    let rem = cur_text.trim().to_string();
    if !rem.is_empty() {
        segments.push(WhisperTimedSegment {
            start_ms: cur_start_ms.unwrap_or(0),
            end_ms: cur_end_ms,
            text: rem,
        });
    }

    let text = full.trim().to_string();
    let avg_prob = (prob_sum / emitted.len() as f64) as f32;
    (text, segments, Some(avg_prob), Some(prob_min))
}

struct ParakeetRunOutput {
    text: String,
    segments: Vec<WhisperTimedSegment>,
    avg_prob: Option<f32>,
    min_prob: Option<f32>,
    lock_wait_ms: f64,
    decode_ms: f64,
}

fn run_parakeet_inference_inner(
    engine: &CachedParakeetEngine,
    pcm_16k: &[f32],
    hotwords: &[String],
    abort_flag: Option<&AtomicBool>,
) -> Result<ParakeetRunOutput> {
    let _qos = crate::qos::InteractiveQosGuard::enter();

    let (mel, n_frames, valid_frames) = extract_nemo_128_mel_features(pcm_16k);
    if valid_frames == 0 || n_frames == 0 {
        return Ok(ParakeetRunOutput {
            text: String::new(),
            segments: Vec::new(),
            avg_prob: None,
            min_prob: None,
            lock_wait_ms: 0.0,
            decode_ms: 0.0,
        });
    }

    if abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
        return Ok(ParakeetRunOutput {
            text: String::new(),
            segments: Vec::new(),
            avg_prob: None,
            min_prob: None,
            lock_wait_ms: 0.0,
            decode_ms: 0.0,
        });
    }

    let lock_t0 = Instant::now();
    let mut sessions = engine.state.lock();
    let lock_wait_ms = lock_t0.elapsed().as_secs_f64() * 1000.0;
    let decode_t0 = Instant::now();

    // 1. Run FastConformer encoder with zero-copy views & per-run CPU arena shrinkage:
    //    audio_signal [1, 128, n_frames], length [1]
    let valid_len_arr = [valid_frames as i64];
    let audio_tensor = TensorRef::from_array_view(([1usize, NEMO_N_MELS, n_frames], mel.as_slice()))
        .map_err(|e| anyhow!("failed building Parakeet audio tensor: {e}"))?;
    let len_tensor = TensorRef::from_array_view(([1usize], valid_len_arr.as_slice()))
        .map_err(|e| anyhow!("failed building Parakeet length tensor: {e}"))?;

    let sessions_ref = &mut *sessions;
    let shrink_arena = should_shrink_parakeet_arena(n_frames, sessions_ref.peak_encoder_frames);
    let enc_run_opts = if shrink_arena {
        sessions_ref.peak_encoder_frames = n_frames;
        &sessions_ref.encoder_run_options_shrink
    } else {
        sessions_ref.peak_encoder_frames = sessions_ref.peak_encoder_frames.max(n_frames);
        &sessions_ref.encoder_run_options_hot
    };
    let enc_outputs = sessions_ref
        .encoder
        .run_with_options(
            ort::inputs![
                "audio_signal" => audio_tensor,
                "length" => len_tensor,
            ],
            enc_run_opts,
        )
        .map_err(|e| anyhow!("Parakeet encoder inference failed: {e}"))?;

    let (enc_shape, enc_data) = enc_outputs["outputs"]
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow!("failed extracting Parakeet encoder outputs: {e}"))?;
    let (_, enc_len_data) = enc_outputs["encoded_lengths"]
        .try_extract_tensor::<i64>()
        .map_err(|e| anyhow!("failed extracting Parakeet encoded_lengths: {e}"))?;

    if enc_shape.len() != 3 || enc_shape[0] < 1 {
        return Err(anyhow!("unexpected Parakeet encoder output shape: {:?}", enc_shape));
    }
    let hidden_dim = enc_shape[1] as usize; // 1024
    let enc_time_dim = enc_shape[2] as usize;
    let encoded_len = (enc_len_data.first().copied().unwrap_or(0).max(0) as usize).min(enc_time_dim);

    // Cache-blocked `-O2` transpose into a reused buffer (zero heap reallocations across passes).
    transpose_encoder_frames_into(
        enc_data,
        hidden_dim,
        enc_time_dim,
        encoded_len,
        &mut sessions_ref.encoder_frames_buf,
    );
    drop(enc_outputs);

    // Resolve cached shallow-fusion context-bias trie (0 ms on cache hit or empty hotwords).
    let bias_trie: Option<Arc<ContextBiasTrie>> = if hotwords.is_empty() {
        None
    } else {
        let cache_hit = sessions_ref
            .cached_bias
            .as_ref()
            .filter(|(cached_terms, _)| cached_terms.as_slice() == hotwords)
            .map(|(_, trie)| Arc::clone(trie));
        if let Some(trie) = cache_hit {
            Some(trie)
        } else {
            let compiled = Arc::new(ContextBiasTrie::build(
                &sessions_ref.tokenizer,
                hotwords,
                ContextBiasConfig::default(),
            ));
            let active = if compiled.is_empty() {
                None
            } else {
                Some(Arc::clone(&compiled))
            };
            sessions_ref.cached_bias = Some((hotwords.to_vec(), compiled));
            active
        }
    };

    // 2. Greedy TDT decoding loop (zero heap allocations per step via TensorRef views)
    let vocab_size = sessions_ref.vocab.vocab_size();
    let blank_idx = sessions_ref.vocab.blank_idx;
    let state_len = DECODER_LAYERS * DECODER_HIDDEN_SIZE;
    let mut state_1 = vec![0.0f32; state_len];
    let mut state_2 = vec![0.0f32; state_len];
    let mut emitted: Vec<EmittedToken> = Vec::with_capacity(encoded_len / 2);
    let mut last_token_arr = [blank_idx as i32];
    let target_len_arr = [1i32];
    let mut bias_state = 0usize;

    let mut t = 0usize;
    let mut emitted_on_frame = 0usize;
    while t < encoded_len {
        if abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            engine.last_used_ms.store(monotonic_ms(), Ordering::Relaxed);
            return Ok(ParakeetRunOutput {
                text: String::new(),
                segments: Vec::new(),
                avg_prob: None,
                min_prob: None,
                lock_wait_ms,
                decode_ms: decode_t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let frame_slice =
            &sessions_ref.encoder_frames_buf[t * hidden_dim..(t + 1) * hidden_dim];
        let enc_frame_tensor =
            TensorRef::from_array_view(([1usize, hidden_dim, 1usize], frame_slice))
                .map_err(|e| anyhow!("failed building decoder encoder_outputs tensor: {e}"))?;
        let targets_tensor =
            TensorRef::from_array_view(([1usize, 1usize], last_token_arr.as_slice()))
                .map_err(|e| anyhow!("failed building decoder targets tensor: {e}"))?;
        let target_len_tensor =
            TensorRef::from_array_view(([1usize], target_len_arr.as_slice()))
                .map_err(|e| anyhow!("failed building decoder target_length tensor: {e}"))?;
        let s1_tensor = TensorRef::from_array_view((
            [DECODER_LAYERS, 1usize, DECODER_HIDDEN_SIZE],
            state_1.as_slice(),
        ))
        .map_err(|e| anyhow!("failed building input_states_1 tensor: {e}"))?;
        let s2_tensor = TensorRef::from_array_view((
            [DECODER_LAYERS, 1usize, DECODER_HIDDEN_SIZE],
            state_2.as_slice(),
        ))
        .map_err(|e| anyhow!("failed building input_states_2 tensor: {e}"))?;

        let dec_outputs = sessions_ref
            .decoder_joint
            .run(ort::inputs![
                "encoder_outputs" => enc_frame_tensor,
                "targets" => targets_tensor,
                "target_length" => target_len_tensor,
                "input_states_1" => s1_tensor,
                "input_states_2" => s2_tensor,
            ])
            .map_err(|e| anyhow!("Parakeet decoder_joint inference failed: {e}"))?;

        let (_, out_logits) = dec_outputs["outputs"]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("failed extracting Parakeet decoder outputs: {e}"))?;
        if out_logits.len() < vocab_size {
            return Err(anyhow!(
                "Parakeet decoder output len {} < vocab_size {}",
                out_logits.len(),
                vocab_size
            ));
        }

        let token_logits = &out_logits[..vocab_size];
        let duration_logits = &out_logits[vocab_size..];

        let (raw_token_idx, raw_token_logit) = argmax_f32(token_logits);

        let (token_idx, applied_boost) = if let Some(ref trie) = bias_trie {
            let prev_state = bias_state;
            let (selected, next_state) =
                trie.select_token(token_logits, raw_token_idx, raw_token_logit, bias_state);
            let boost = if selected != raw_token_idx {
                trie.boost_for(prev_state, selected)
            } else {
                0.0
            };
            bias_state = next_state;
            (selected, boost)
        } else {
            (raw_token_idx, 0.0)
        };

        let step = if duration_logits.is_empty() {
            0usize
        } else {
            argmax_f32(duration_logits).0
        };

        if token_idx != blank_idx {
            let (_, next_s1) = dec_outputs["output_states_1"]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("failed extracting output_states_1: {e}"))?;
            let (_, next_s2) = dec_outputs["output_states_2"]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("failed extracting output_states_2: {e}"))?;
            if next_s1.len() == state_len && next_s2.len() == state_len {
                state_1.copy_from_slice(next_s1);
                state_2.copy_from_slice(next_s2);
            }
            let prob = if applied_boost > 0.0 {
                softmax_prob_at_with_boost(token_logits, token_idx, applied_boost)
            } else {
                softmax_prob_at(token_logits, token_idx)
            };
            last_token_arr[0] = token_idx as i32;
            emitted.push(EmittedToken {
                id: token_idx,
                start_frame: t,
                end_frame: t + step.max(1),
                prob,
            });
            emitted_on_frame += 1;
        }

        if step > 0 {
            t += step;
            emitted_on_frame = 0;
        } else if token_idx == blank_idx || emitted_on_frame >= MAX_TOKENS_PER_STEP {
            t += 1;
            emitted_on_frame = 0;
        }
    }

    let (text, segments, avg_prob, min_prob) =
        build_text_and_segments(&emitted, &sessions_ref.vocab);
    let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
    engine.last_used_ms.store(monotonic_ms(), Ordering::Relaxed);

    Ok(ParakeetRunOutput {
        text,
        segments,
        avg_prob,
        min_prob,
        lock_wait_ms,
        decode_ms,
    })
}

/// Async direct-PCM transcription entrypoint matching `transcribe_embedded_whisper_pcm_configured`
/// so Parakeet TDT drops cleanly into every dictation, Ask, Anchor Pill, and Call Transcription path.
pub async fn transcribe_parakeet_pcm<F>(
    pcm_16k: Vec<f32>,
    abort_flag: Option<Arc<AtomicBool>>,
    on_download_progress: F,
) -> Result<WhisperTranscriptionResult>
where
    F: FnMut(DownloadProgress) + Send,
{
    transcribe_parakeet_pcm_with_hotwords(pcm_16k, Vec::new(), abort_flag, on_download_progress)
        .await
}

/// Async direct-PCM Parakeet TDT transcription with optional decoder-level phrase/hotword
/// shallow-fusion biasing (`hotwords` should be pre-filtered canonical terms from
/// `dictation_core::extract_context_bias_terms`).
pub async fn transcribe_parakeet_pcm_with_hotwords<F>(
    pcm_16k: Vec<f32>,
    hotwords: Vec<String>,
    abort_flag: Option<Arc<AtomicBool>>,
    on_download_progress: F,
) -> Result<WhisperTranscriptionResult>
where
    F: FnMut(DownloadProgress) + Send,
{
    let call_started_at = Instant::now();
    let model_id = PARAKEET_TDT_V2_MODEL_ID.to_string();

    if pcm_16k.is_empty()
        || abort_flag
            .as_deref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    {
        return Ok(WhisperTranscriptionResult {
            text: String::new(),
            segments: Vec::new(),
            inference_ms: 0.0,
            timings: WhisperStageTimings::default(),
            model_id,
            avg_token_prob: None,
            min_token_prob: None,
        });
    }

    // Fast silence skip identical to Whisper's digital silence floor.
    let (mut peak, mut sum_sq) = (0.0f32, 0.0f64);
    for &s in &pcm_16k {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += (s as f64) * (s as f64);
    }
    let rms = (sum_sq / pcm_16k.len() as f64).sqrt() as f32;
    if peak < 0.012 && rms < 0.004 {
        return Ok(WhisperTranscriptionResult {
            text: String::new(),
            segments: Vec::new(),
            inference_ms: 0.0,
            timings: WhisperStageTimings::default(),
            model_id,
            avg_token_prob: None,
            min_token_prob: None,
        });
    }

    if !is_parakeet_cached() && !is_parakeet_downloaded() {
        download_parakeet_model(on_download_progress).await?;
    }

    let enqueued_at = Instant::now();
    let out = tokio::task::spawn_blocking(move || -> Result<(ParakeetRunOutput, f64, f64)> {
        let queue_ms = enqueued_at.elapsed().as_secs_f64() * 1000.0;
        let load_t0 = Instant::now();
        let engine = load_or_get_parakeet_engine()?;
        let model_load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;
        let res = run_parakeet_inference_inner(
            &engine,
            &pcm_16k,
            &hotwords,
            abort_flag.as_deref(),
        )?;
        Ok((res, queue_ms, model_load_ms))
    })
    .await
    .map_err(|e| anyhow!("Parakeet transcription task panicked: {e}"))??;

    let (res, queue_ms, model_load_ms) = out;
    let total_ms = call_started_at.elapsed().as_secs_f64() * 1000.0;

    let timings = WhisperStageTimings {
        queue_ms: (queue_ms * 10.0).round() / 10.0,
        model_load_ms: (model_load_ms * 10.0).round() / 10.0,
        vad_ms: 0.0,
        lock_wait_ms: (res.lock_wait_ms * 10.0).round() / 10.0,
        decode_ms: (res.decode_ms * 10.0).round() / 10.0,
        total_ms: (total_ms * 10.0).round() / 10.0,
    };

    Ok(WhisperTranscriptionResult {
        text: res.text,
        segments: res.segments,
        inference_ms: res.decode_ms,
        timings,
        model_id,
        avg_token_prob: res.avg_prob,
        min_token_prob: res.min_prob,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_ort_environment_survives_multiple_callers_and_drops() {
        let env1 = crate::shared_ort_environment().expect("first shared_ort_environment");
        let env2 = crate::shared_ort_environment().expect("second shared_ort_environment");
        drop(env1);
        drop(env2);
        // Must still succeed even after all caller handles are dropped (simulates idle eviction).
        let _env3 =
            crate::shared_ort_environment().expect("shared_ort_environment after dropping handles");
    }

    #[test]
    fn recognizes_parakeet_model_ids_and_rejects_whisper_ids() {
        assert!(is_parakeet_model_id("parakeet-tdt-0.6b-v2"));
        assert!(is_parakeet_model_id("Parakeet-TDT-0.6B-v2"));
        assert!(is_parakeet_model_id("parakeet"));
        assert!(!is_parakeet_model_id("large-v3-turbo-q8_0"));
        assert!(!is_parakeet_model_id("small.en-q5_1"));
    }

    #[test]
    fn nemo_mel_features_shape_and_normalization_invariants() {
        // 1.0s of 440 Hz tone -> 16000 samples -> valid_frames = 100, n_frames = 101
        let pcm: Vec<f32> = (0..16_000)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16_000.0).sin())
            .collect();
        let (feats, n_frames, valid_frames) = extract_nemo_128_mel_features(&pcm);
        assert_eq!(valid_frames, 100);
        assert_eq!(n_frames, 101);
        assert_eq!(feats.len(), NEMO_N_MELS * n_frames);
        // Last masked frame must be exactly zero across all mel bins.
        for m in 0..NEMO_N_MELS {
            assert_eq!(feats[m * n_frames + valid_frames], 0.0);
        }
        // Each active mel row must be finite and near zero-mean over 0..valid_frames.
        for m in 0..NEMO_N_MELS {
            let row = &feats[m * n_frames..m * n_frames + valid_frames];
            assert!(row.iter().all(|v| v.is_finite()));
            let mean: f32 = row.iter().copied().sum::<f32>() / valid_frames as f32;
            assert!(mean.abs() < 1e-3, "mel {m} mean={mean}");
        }
    }

    #[test]
    fn vocab_parse_and_sentence_segment_reconstruction() {
        let sample = "<unk> 0\n\u{2581}Hello 1\n\u{2581}world 2\n. 3\n\u{2581}How 4\n\u{2581}are 5\n\u{2581}you 6\n? 7\n<blk> 8\n";
        let vocab = ParakeetVocab::parse(sample).unwrap();
        assert_eq!(vocab.blank_idx, 8);
        assert_eq!(vocab.vocab_size(), 9);

        let emitted = vec![
            EmittedToken { id: 1, start_frame: 1, end_frame: 2, prob: 0.9 },
            EmittedToken { id: 2, start_frame: 3, end_frame: 4, prob: 0.8 },
            EmittedToken { id: 3, start_frame: 4, end_frame: 5, prob: 0.95 },
            EmittedToken { id: 4, start_frame: 8, end_frame: 9, prob: 0.85 },
            EmittedToken { id: 5, start_frame: 10, end_frame: 11, prob: 0.9 },
            EmittedToken { id: 6, start_frame: 12, end_frame: 13, prob: 0.92 },
            EmittedToken { id: 7, start_frame: 13, end_frame: 14, prob: 0.99 },
        ];
        let (text, segs, avg_p, min_p) = build_text_and_segments(&emitted, &vocab);
        assert_eq!(text, "Hello world. How are you?");
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].text, "Hello world.");
        assert_eq!(segs[0].start_ms, 80);
        assert_eq!(segs[0].end_ms, 400);
        assert_eq!(segs[1].text, "How are you?");
        assert_eq!(segs[1].start_ms, 640);
        assert_eq!(segs[1].end_ms, 1120);
        assert!((min_p.unwrap() - 0.8).abs() < 1e-5);
        assert!(avg_p.unwrap() > 0.85);
    }

    #[test]
    fn softmax_prob_with_shallow_fusion_boost_reflects_fused_posterior() {
        // Mirrors real Parakeet TDT logit scale: raw winner "P" = 50.40, runner-up "C" = 46.05,
        // shallow-fusion boost on "C" = +4.85 (fused "C" = 50.90 > 50.40).
        let logits = [40.0f32, 50.40, 46.05, 42.56];
        let raw_p = softmax_prob_at(&logits, 2);
        let fused_p = softmax_prob_at_with_boost(&logits, 2, 4.85);
        assert!(raw_p < 0.02, "raw posterior should be tiny ({raw_p})");
        assert!(
            fused_p > 0.55 && fused_p < 0.70,
            "fused posterior should reflect winning shallow-fusion margin ({fused_p})"
        );
        // Zero boost must match raw softmax_prob_at exactly.
        assert!((softmax_prob_at_with_boost(&logits, 1, 0.0) - softmax_prob_at(&logits, 1)).abs() < 1e-6);
    }

    #[test]
    fn resolve_active_decoder_prefers_non_empty_personal_overlay_and_ignores_empty() {
        let dir = std::env::temp_dir().join(format!(
            "bugle-parakeet-overlay-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let stock = dir.join("decoder_joint-model.int8.onnx");
        let personal = dir.join(PARAKEET_PERSONAL_DECODER_FILENAME);
        std::fs::write(&stock, b"stock-onnx").unwrap();

        // No overlay -> stock
        let (path, is_personal) = resolve_active_decoder_path(&dir);
        assert_eq!(path, stock);
        assert!(!is_personal);

        // Empty (0-byte) overlay -> still stock (guard against interrupted writes)
        std::fs::write(&personal, b"").unwrap();
        let (path, is_personal) = resolve_active_decoder_path(&dir);
        assert_eq!(path, stock);
        assert!(!is_personal);

        // Non-empty overlay -> personal
        std::fs::write(&personal, b"personal-onnx").unwrap();
        let (path, is_personal) = resolve_active_decoder_path(&dir);
        assert_eq!(path, personal);
        assert!(is_personal);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn active_decoder_fingerprint_detects_promote_update_and_revert_for_hot_reload() {
        let dir = std::env::temp_dir().join(format!(
            "bugle-parakeet-fp-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let stock = dir.join("decoder_joint-model.int8.onnx");
        let personal = dir.join(PARAKEET_PERSONAL_DECODER_FILENAME);
        std::fs::write(&stock, b"stock-onnx").unwrap();

        let fp_stock = active_decoder_fingerprint(&dir);
        assert_eq!(fp_stock.path, stock);
        assert_eq!(fp_stock.len, 10);

        // Promoting a personal overlay changes the fingerprint (triggers hot-reload).
        std::fs::write(&personal, b"personal-v1").unwrap();
        let fp_v1 = active_decoder_fingerprint(&dir);
        assert_eq!(fp_v1.path, personal);
        assert_ne!(fp_v1, fp_stock);

        // Replacing the personal overlay with a newer/different build changes the fingerprint.
        std::fs::write(&personal, b"personal-v2-longer").unwrap();
        let fp_v2 = active_decoder_fingerprint(&dir);
        assert_eq!(fp_v2.path, personal);
        assert_ne!(fp_v2, fp_v1);

        // Reverting (removing the overlay) restores the stock fingerprint (triggers hot-reload).
        std::fs::remove_file(&personal).unwrap();
        let fp_reverted = active_decoder_fingerprint(&dir);
        assert_eq!(fp_reverted, fp_stock);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parakeet_arena_shrinkage_reuses_warm_slabs_during_streaming_and_shrinks_after_rollover() {
        // Growing live streaming passes (2s -> 6s -> 12s -> 15s) keep arena warm (no shrink).
        assert!(!should_shrink_parakeet_arena(200, 0));
        assert!(!should_shrink_parakeet_arena(600, 200));
        assert!(!should_shrink_parakeet_arena(1_200, 600));
        assert!(!should_shrink_parakeet_arena(1_500, 1_200));
        // Slight shrink from a moderate peak stays warm.
        assert!(!should_shrink_parakeet_arena(800, 1_200));
        // Rollover / new utterance drop (<= half of >=10s peak) triggers arena shrink.
        assert!(should_shrink_parakeet_arena(400, 1_200));
        assert!(should_shrink_parakeet_arena(500, 1_000));
        // Short utterance after short peak does not churn arena.
        assert!(!should_shrink_parakeet_arena(200, 700));
        // Huge >=16s one-shot pass always shrinks immediately afterward.
        assert!(should_shrink_parakeet_arena(1_600, 1_200));
        assert!(should_shrink_parakeet_arena(2_400, 0));
    }
}
