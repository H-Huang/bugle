use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use dictation_core::hallucination::{
    active_speech_frame_stats, dedup_whisper_repetitions_for_confidence, extract_prompt_term_set,
    is_hallucinated_blank, is_known_silence_outro_hallucination, is_prompt_echo_hallucination,
    is_repetition_hallucination, is_short_noise_filler_hallucination,
    sanitize_timed_segments_for_repetitions_with_confidence as sanitize_timed_segments_generic_with_conf,
    should_drop_decode_loop_segment_with_speech_confirmation,
    should_drop_low_confidence_hallucination, should_drop_standalone_outro_segment,
    strip_trailing_hallucinated_outro, text_compression_ratio,
};
use futures_util::StreamExt;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use shared_types::{SttConfig, WhisperModelInfo};
use tokio::io::AsyncWriteExt;
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
    WhisperSysContext, WhisperSysState, WhisperTokenData,
};

/// Default built-in local speech-to-text model (single-model NVIDIA Parakeet TDT 0.6B v2).
pub const DEFAULT_WHISPER_MODEL_ID: &str = crate::parakeet::PARAKEET_TDT_V2_MODEL_ID;
/// Default GGML Whisper model used when the user explicitly selects the Whisper engine.
pub const DEFAULT_GGML_WHISPER_MODEL_ID: &str = "large-v3-turbo-q8_0";

/// Immutable Hugging Face commit for `ggerganov/whisper.cpp` (never floats on `/resolve/main/`).
const HF_MODEL_BASE_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1";

pub(crate) fn finalize_sha256_hex(hasher: Sha256) -> String {
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn verify_sha256_digest(actual: &str, expected: &str, label: &str) -> Result<()> {
    if actual.eq_ignore_ascii_case(expected) {
        Ok(())
    } else {
        Err(anyhow!(
            "SHA-256 integrity mismatch for {label}: expected {expected}, got {actual}"
        ))
    }
}

struct ModelCatalogEntry {
    id: &'static str,
    label: &'static str,
    filename: &'static str,
    sha256: &'static str,
    size_mb: u64,
    multilingual: bool,
    recommended: bool,
}

const MODEL_CATALOG: &[ModelCatalogEntry] = &[
    ModelCatalogEntry {
        id: "tiny.en-q5_1",
        label: "Tiny Compact (English) — Ultra-Light (~31 MB)",
        filename: "ggml-tiny.en-q5_1.bin",
        sha256: "c77c5766f1cef09b6b7d47f21b546cbddd4157886b3b5d6d4f709e91e66c7c2b",
        size_mb: 31,
        multilingual: false,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "tiny.en",
        label: "Tiny Standard (English) — Fastest",
        filename: "ggml-tiny.en.bin",
        sha256: "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f",
        size_mb: 75,
        multilingual: false,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "base.en-q5_1",
        label: "Base Compact (English) — Fast & Light (~57 MB)",
        filename: "ggml-base.en-q5_1.bin",
        sha256: "4baf70dd0d7c4247ba2b81fafd9c01005ac77c2f9ef064e00dcf195d0e2fdd2f",
        size_mb: 57,
        multilingual: false,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "base.en",
        label: "Base Standard (English)",
        filename: "ggml-base.en.bin",
        sha256: "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002",
        size_mb: 142,
        multilingual: false,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "small.en-q5_1",
        label: "Small Compact (English) — Recommended Live (~181 MB)",
        filename: "ggml-small.en-q5_1.bin",
        sha256: "bfdff4894dcb76bbf647d56263ea2a96645423f1669176f4844a1bf8e478ad30",
        size_mb: 181,
        multilingual: false,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "small.en",
        label: "Small Standard (English) — Higher Accuracy",
        filename: "ggml-small.en.bin",
        sha256: "c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d",
        size_mb: 466,
        multilingual: false,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "base-q5_1",
        label: "Base Compact (Multilingual) (~57 MB)",
        filename: "ggml-base-q5_1.bin",
        sha256: "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898",
        size_mb: 57,
        multilingual: true,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "base",
        label: "Base Standard (Multilingual)",
        filename: "ggml-base.bin",
        sha256: "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
        size_mb: 142,
        multilingual: true,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "small-q5_1",
        label: "Small Compact (Multilingual) — Fast & Accurate (~181 MB)",
        filename: "ggml-small-q5_1.bin",
        sha256: "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
        size_mb: 181,
        multilingual: true,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "small",
        label: "Small Standard (Multilingual)",
        filename: "ggml-small.bin",
        sha256: "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
        size_mb: 466,
        multilingual: true,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "large-v3-turbo-q5_0",
        label: "Turbo Compact (Multilingual) — Fast High Accuracy (~547 MB)",
        filename: "ggml-large-v3-turbo-q5_0.bin",
        sha256: "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
        size_mb: 547,
        multilingual: true,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "large-v3-turbo-q8_0",
        label: "Turbo High Accuracy (Multilingual) — Recommended Whisper (~834 MB)",
        filename: "ggml-large-v3-turbo-q8_0.bin",
        sha256: "317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1",
        size_mb: 834,
        multilingual: true,
        recommended: true,
    },
    ModelCatalogEntry {
        id: "large-v3-turbo",
        label: "Turbo Full Precision (Multilingual) (~1.5 GB)",
        filename: "ggml-large-v3-turbo.bin",
        sha256: "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
        size_mb: 1549,
        multilingual: true,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "large-v3-q5_0",
        label: "Max Quality (Multilingual) — Slower (~1.0 GB)",
        filename: "ggml-large-v3-q5_0.bin",
        sha256: "d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1",
        size_mb: 1031,
        multilingual: true,
        recommended: false,
    },
];

#[derive(Debug, Clone)]
pub struct DownloadProgress {
    pub model_id: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub done: bool,
}

pub use call_core::TimedTextSegment as WhisperTimedSegment;

/// Threshold above which a Whisper transcription call emits a structured slow-pass warning
/// with per-stage timing breakdown (`queue_ms`, `model_load_ms`, `vad_ms`, `lock_wait_ms`,
/// `decode_ms`, `total_ms`).
pub const SLOW_WHISPER_PASS_THRESHOLD_MS: f64 = 1_000.0;

fn round_ms_1(ms: f64) -> f64 {
    (ms * 10.0).round() / 10.0
}

/// Per-stage latency breakdown (milliseconds) for a single embedded Whisper transcription call.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WhisperStageTimings {
    /// Time waiting in `tokio::task::spawn_blocking` before the worker thread began executing.
    pub queue_ms: f64,
    /// Time inside `load_or_get_engine` (near-zero when cached; hundreds/thousands of ms on cold load).
    pub model_load_ms: f64,
    /// Time inside eager CPU Silero VAD (`analyze_speech`) prior to locking Whisper state.
    pub vad_ms: f64,
    /// Time waiting on `engine.state.lock()` (contention with concurrent call/polish/prewarm passes).
    pub lock_wait_ms: f64,
    /// Time inside `run_whisper_pass_locked` (Metal GPU encode+decode + segment post-filters).
    pub decode_ms: f64,
    /// End-to-end wall time of `transcribe_embedded_whisper_pcm_configured`.
    pub total_ms: f64,
}

impl WhisperStageTimings {
    /// Classifies the single largest contributor inside this Whisper call.
    pub fn dominant_stage(&self) -> &'static str {
        let candidates = [
            ("whisper_decode", self.decode_ms),
            ("model_load", self.model_load_ms),
            ("whisper_lock_wait", self.lock_wait_ms),
            ("spawn_blocking_queue", self.queue_ms),
            ("silero_vad", self.vad_ms),
        ];
        candidates
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(name, ms)| if ms > 0.0 { name } else { "whisper_other" })
            .unwrap_or("whisper_other")
    }
}

#[derive(Debug, Clone)]
pub struct WhisperTranscriptionResult {
    pub text: String,
    pub segments: Vec<WhisperTimedSegment>,
    pub inference_ms: f64,
    pub timings: WhisperStageTimings,
    pub model_id: String,
    pub avg_token_prob: Option<f32>,
    pub min_token_prob: Option<f32>,
}

struct WhisperPassOutput {
    text: String,
    segments: Vec<WhisperTimedSegment>,
    avg_prob: Option<f32>,
    min_prob: Option<f32>,
    lazy_vad_ms: f64,
}

struct WhisperInferenceOutput {
    text: String,
    segments: Vec<WhisperTimedSegment>,
    elapsed_ms: f64,
    vad_ms: f64,
    lock_wait_ms: f64,
    decode_ms: f64,
    avg_prob: Option<f32>,
    min_prob: Option<f32>,
}

static MONOTONIC_ORIGIN: OnceLock<Instant> = OnceLock::new();

fn monotonic_ms() -> u64 {
    MONOTONIC_ORIGIN
        .get_or_init(Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// Models at or below this on-disk size (tiny/base/small-q5) are cheap enough (~31–181 MB) to
/// keep hot in Metal while voice dictation is armed, whereas larger polish models
/// (`large-v3-turbo*`, `small` FP16) are evicted when idle to reclaim 0.6–2 GB of RAM.
const FAST_STREAMING_MAX_BYTES: u64 = 250 * 1024 * 1024;

struct CachedWhisperEngine {
    model_path: PathBuf,
    model_size_bytes: u64,
    last_used_ms: AtomicU64,
    /// Precomputed token IDs (`0..eot_id`) to suppress on multilingual models whenever the user
    /// explicitly locks `stt.language` to English (`en*`). Prevents multilingual Whisper models
    /// (such as `large-v3-turbo`) from slipping into Polish/Cyrillic/CJK/Hangul on quiet clips.
    english_suppressed_tokens: Vec<i32>,
    // Drop `state` before `ctx` because whisper_state references the underlying whisper_context.
    state: Mutex<WhisperState>,
    ctx: WhisperContext,
}

impl CachedWhisperEngine {
    fn touch(&self) {
        self.last_used_ms.store(monotonic_ms(), Ordering::Relaxed);
    }
}

/// Keep up to 2 models hot simultaneously (e.g. `base.en-q5_1` for ~25-50ms live streaming +
/// `large-v3-turbo-q5_0` for high-accuracy finalization) with independent `WhisperState` locks.
const MAX_CACHED_ENGINES: usize = 2;

static CONTEXT_CACHE: OnceLock<Mutex<Vec<Arc<CachedWhisperEngine>>>> = OnceLock::new();
static LOAD_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);
static DOWNLOAD_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
static LOGGING_INIT: OnceLock<()> = OnceLock::new();

fn context_cache() -> &'static Mutex<Vec<Arc<CachedWhisperEngine>>> {
    CONTEXT_CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn load_lock() -> &'static Mutex<()> {
    LOAD_LOCK.get_or_init(|| Mutex::new(()))
}

/// Release all cached Whisper Metal/GGML contexts and states before process exit.
/// Rust `static` items do not run `Drop` at shutdown, which otherwise leaves ggml-metal
/// residency sets alive when C++ static destructors run `ggml_metal_device_free`.
pub fn clear_whisper_cache() {
    SHUTTING_DOWN.store(true, Ordering::SeqCst);
    crate::silero_vad::clear_silero_vad_cache();
    crate::smart_turn::clear_smart_turn_cache();
    crate::parakeet::clear_parakeet_cache();
    // Wait for any in-flight model load to finish so it cannot repopulate the cache after clear.
    let _load_guard = load_lock().lock();
    if let Some(cache) = CONTEXT_CACHE.get() {
        let engines: Vec<Arc<CachedWhisperEngine>> = {
            let mut guard = cache.lock();
            std::mem::take(&mut *guard)
        };
        // Wait for any in-flight Metal/GGML inference holding `state` to finish before
        // dropping engines and allowing C++ static destructors to free ggml-metal devices.
        for engine in &engines {
            let _guard = engine.state.lock();
        }
        drop(engines);
    }
}

/// Time-bounded Whisper/VAD/Parakeet cache teardown for app exit (safe on the UI/AppKit main thread).
///
/// Sets all shutdown flags immediately and frees idle Metal/ONNX engines within `max_wait`, but
/// never blocks Quit indefinitely if a background `spawn_blocking` model load or inference holds
/// a mutex at exit time.
pub fn clear_whisper_cache_bounded(max_wait: std::time::Duration) {
    let deadline = std::time::Instant::now() + max_wait;
    SHUTTING_DOWN.store(true, Ordering::SeqCst);
    crate::silero_vad::clear_silero_vad_cache_bounded(deadline);
    crate::smart_turn::clear_smart_turn_cache();
    crate::parakeet::clear_parakeet_cache_bounded(deadline);

    let load_guard = loop {
        if let Some(guard) = load_lock().try_lock() {
            break guard;
        }
        if std::time::Instant::now() >= deadline {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    };

    if let Some(cache) = CONTEXT_CACHE.get() {
        let engines: Vec<Arc<CachedWhisperEngine>> = match cache.try_lock() {
            Some(mut guard) => std::mem::take(&mut *guard),
            None => Vec::new(),
        };
        drop(load_guard);
        for engine in engines {
            let acquired = loop {
                if let Some(_guard) = engine.state.try_lock() {
                    break true;
                }
                if std::time::Instant::now() >= deadline {
                    break false;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            };
            if acquired {
                drop(engine);
            } else {
                std::mem::forget(engine);
            }
        }
    }
}

/// Returns the filenames/IDs of Whisper models currently loaded in Metal/GGML RAM
/// (non-blocking `try_lock` so UI telemetry never stalls active dictation).
pub fn loaded_whisper_models() -> Vec<String> {
    let mut loaded: Vec<String> = CONTEXT_CACHE
        .get()
        .and_then(|cache| cache.try_lock())
        .map(|guard| {
            guard
                .iter()
                .map(|engine| {
                    engine
                        .model_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(|s| s.trim_start_matches("ggml-").trim_end_matches(".bin").to_string())
                        .unwrap_or_else(|| engine.model_path.to_string_lossy().to_string())
                })
                .collect()
        })
        .unwrap_or_default();
    if let Some(parakeet) = crate::parakeet::loaded_parakeet_model() {
        loaded.push(parakeet);
    }
    loaded
}

/// Evicts cached Whisper Metal/GGML engines that have been idle for at least `idle_after`
/// without ever blocking or interrupting an in-flight transcription.
///
/// When `keep_fast_streaming` is `true` (e.g. while live dictation or always-on voice is armed),
/// compact streaming models (`<= 250 MB` on disk such as `base.en-q5_1` / `small.en-q5_1`) remain
/// hot for zero-lag onset while heavy polish models (`large-v3-turbo*`) are released to reclaim
/// Metal/unified RAM.
pub fn evict_idle_whisper_engines(idle_after: Duration, keep_fast_streaming: bool) -> usize {
    if SHUTTING_DOWN.load(Ordering::Relaxed) {
        return 0;
    }
    let mut total_evicted = crate::parakeet::evict_idle_parakeet_engine(idle_after, keep_fast_streaming);
    let Some(cache) = CONTEXT_CACHE.get() else {
        return total_evicted;
    };
    let now_ms = monotonic_ms();
    let idle_ms = idle_after.as_millis() as u64;
    let evicted: Vec<Arc<CachedWhisperEngine>> = {
        let mut guard = cache.lock();
        let mut kept = Vec::with_capacity(guard.len());
        let mut removed = Vec::new();
        for engine in guard.drain(..) {
            let size_evictable =
                !keep_fast_streaming || engine.model_size_bytes > FAST_STREAMING_MAX_BYTES;
            let age_ms = now_ms.saturating_sub(engine.last_used_ms.load(Ordering::Relaxed));
            let idle_ready = age_ms >= idle_ms
                && Arc::strong_count(&engine) == 1
                && engine.state.try_lock().is_some();
            if size_evictable && idle_ready {
                removed.push(engine);
            } else {
                kept.push(engine);
            }
        }
        *guard = kept;
        removed
    };
    let count = evicted.len();
    if count > 0 {
        tracing::info!(
            evicted = count,
            keep_fast_streaming,
            idle_secs = idle_after.as_secs(),
            "whisper: evicted idle Metal model(s) to reclaim RAM"
        );
    }
    // Drop evicted Metal/GGML engines outside `context_cache()` lock.
    drop(evicted);
    total_evicted += count;
    total_evicted
}

/// Immediately releases any cached local STT engine (GGML Whisper or Parakeet ONNX) that is no
/// longer selected as either the primary or streaming model in `config`, without interrupting
/// in-flight inference or marking the runtime as shutting down.
pub fn evict_unselected_stt_engines(config: &SttConfig) -> usize {
    if SHUTTING_DOWN.load(Ordering::Relaxed) {
        return 0;
    }
    let (primary_path, primary_id) = resolve_whisper_model_path_only(config);
    let (streaming_path, streaming_id) = resolve_streaming_whisper_model_path_only(config);
    let keep_parakeet = config.provider == shared_types::SttProviderKind::LocalWhisper
        && (crate::parakeet::is_parakeet_model_id(&primary_id)
            || crate::parakeet::is_parakeet_model_id(&streaming_id));

    let mut total_evicted = 0;
    if !keep_parakeet {
        total_evicted += crate::parakeet::evict_idle_parakeet_engine(Duration::ZERO, false);
    }

    let Some(cache) = CONTEXT_CACHE.get() else {
        return total_evicted;
    };
    let evicted: Vec<Arc<CachedWhisperEngine>> = {
        let mut guard = cache.lock();
        let mut kept = Vec::with_capacity(guard.len());
        let mut removed = Vec::new();
        for engine in guard.drain(..) {
            let is_selected = config.provider == shared_types::SttProviderKind::LocalWhisper
                && (engine.model_path == primary_path || engine.model_path == streaming_path);
            let can_evict = !is_selected
                && Arc::strong_count(&engine) == 1
                && engine.state.try_lock().is_some();
            if can_evict {
                removed.push(engine);
            } else {
                kept.push(engine);
            }
        }
        *guard = kept;
        removed
    };
    let count = evicted.len();
    if count > 0 {
        tracing::info!(
            evicted = count,
            primary = %primary_id,
            streaming = %streaming_id,
            "stt: evicted unselected Whisper engine(s) after model switch"
        );
    }
    drop(evicted);
    total_evicted + count
}

fn is_engine_cached(model_path: &std::path::Path) -> bool {
    CONTEXT_CACHE
        .get()
        .map(|cache| cache.lock().iter().any(|e| e.model_path == model_path))
        .unwrap_or(false)
}

fn download_lock() -> &'static tokio::sync::Mutex<()> {
    DOWNLOAD_LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

pub fn whisper_models_dir() -> PathBuf {
    if let Ok(override_dir) = std::env::var("BUGLE_MODELS_DIR") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("models")
}

/// Normalize model names like "ggml-base.en", "ggml-base.en.bin", "on-device", or "" into a catalog ID.
pub fn normalize_model_id(raw: &str) -> &'static str {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("ggml-")
        .unwrap_or(trimmed)
        .strip_suffix(".bin")
        .unwrap_or_else(|| trimmed.strip_prefix("ggml-").unwrap_or(trimmed));

    if crate::parakeet::is_parakeet_model_id(stripped) {
        return crate::parakeet::PARAKEET_TDT_V2_MODEL_ID;
    }

    if let Some(entry) = MODEL_CATALOG
        .iter()
        .find(|e| e.id.eq_ignore_ascii_case(stripped) || e.filename.eq_ignore_ascii_case(trimmed))
    {
        return entry.id;
    }

    DEFAULT_WHISPER_MODEL_ID
}

fn find_catalog_entry(model_id: &str) -> &'static ModelCatalogEntry {
    let normalized = normalize_model_id(model_id);
    MODEL_CATALOG
        .iter()
        .find(|e| e.id == normalized)
        .or_else(|| {
            MODEL_CATALOG
                .iter()
                .find(|e| e.id == DEFAULT_GGML_WHISPER_MODEL_ID)
        })
        .unwrap_or(&MODEL_CATALOG[0])
}

fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() {
            return home.join(rest);
        }
    }
    PathBuf::from(path)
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

fn is_valid_model_file(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 1_000_000)
        .unwrap_or(false)
        && has_ggml_magic(path)
}

fn is_valid_catalog_model_file(path: &Path, expected_size_mb: u64) -> bool {
    let min_bytes = expected_size_mb.saturating_mul(700_000).max(1_000_000);
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() >= min_bytes)
        .unwrap_or(false)
        && has_ggml_magic(path)
}

pub fn list_whisper_models() -> Vec<WhisperModelInfo> {
    let dir = whisper_models_dir();
    let mut models: Vec<WhisperModelInfo> = MODEL_CATALOG
        .iter()
        .map(|entry| {
            let path = dir.join(entry.filename);
            WhisperModelInfo {
                id: entry.id.to_string(),
                label: entry.label.to_string(),
                filename: entry.filename.to_string(),
                size_mb: entry.size_mb,
                multilingual: entry.multilingual,
                recommended: entry.recommended,
                downloaded: is_valid_catalog_model_file(&path, entry.size_mb),
                path: path.to_string_lossy().into_owned(),
            }
        })
        .collect();
    models.push(crate::parakeet::parakeet_model_info());
    models
}

pub fn delete_whisper_model(model_id: &str) -> Result<Vec<WhisperModelInfo>> {
    if crate::parakeet::is_parakeet_model_id(model_id) {
        crate::parakeet::delete_parakeet_model()?;
        return Ok(list_whisper_models());
    }
    // Prevent racing against an in-flight download that may be writing/renaming the same model.
    let _dl_guard = download_lock()
        .try_lock()
        .map_err(|_| anyhow!("Cannot delete a Whisper model while a download is in progress"))?;
    // Serialize against load_or_get_engine so a concurrent load cannot re-insert the evicted path.
    let _load_guard = load_lock().lock();

    let entry = find_catalog_entry(model_id);
    let path = whisper_models_dir().join(entry.filename);

    // Evict cached WhisperContext first so the model file isn't held open (critical on Windows),
    // and drop evicted engines AFTER releasing the global cache mutex.
    let evicted: Vec<Arc<CachedWhisperEngine>> = {
        let mut cache = context_cache().lock();
        let mut removed = Vec::new();
        let mut idx = 0;
        while idx < cache.len() {
            if cache[idx].model_path == path {
                removed.push(cache.remove(idx));
            } else {
                idx += 1;
            }
        }
        removed
    };
    // Synchronize on each evicted engine's state mutex before dropping so any in-flight
    // transcription holding an Arc clone finishes cleanly before we delete the file on disk.
    for engine in &evicted {
        let _in_flight = engine.state.lock();
    }
    drop(evicted);

    if path.exists() {
        std::fs::remove_file(&path)
            .with_context(|| format!("failed to delete model at {}", path.display()))?;
    }
    let part_path = path.with_extension("bin.part");
    if part_path.exists() {
        let _ = std::fs::remove_file(&part_path);
    }

    Ok(list_whisper_models())
}

/// Resolve the primary (high-accuracy) model path for the given STT config,
/// returning `(path, needs_download, model_id)`.
pub fn resolve_whisper_model_target(config: &SttConfig) -> (PathBuf, bool, String) {
    if let Some(custom) = config
        .whisper_model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let path = expand_tilde(custom);
        return (path, false, config.model.clone());
    }

    let normalized = normalize_model_id(&config.model);
    if crate::parakeet::is_parakeet_model_id(normalized) {
        return (
            crate::parakeet::parakeet_model_dir(),
            !crate::parakeet::is_parakeet_downloaded(),
            crate::parakeet::PARAKEET_TDT_V2_MODEL_ID.to_string(),
        );
    }

    let entry = find_catalog_entry(normalized);
    let path = whisper_models_dir().join(entry.filename);
    let needs_download = !is_valid_catalog_model_file(&path, entry.size_mb);
    (path, needs_download, entry.id.to_string())
}

fn is_english_language(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return true;
    }
    let base = trimmed.split(['-', '_']).next().unwrap_or(trimmed);
    base.eq_ignore_ascii_case("en")
}

/// An already-downloaded built-in local STT model that can serve speech immediately while a
/// newly configured or auto-upgraded default model downloads in the background (or while offline).
#[derive(Debug, Clone, PartialEq, Eq)]
enum DownloadedFallbackModel {
    Parakeet,
    Whisper { path: PathBuf, model_id: String },
}

fn select_downloaded_fallback_model<F>(
    models_dir: &Path,
    exclude_model_id: &str,
    streaming: bool,
    language: &str,
    parakeet_ready: bool,
    is_entry_downloaded: F,
) -> Option<DownloadedFallbackModel>
where
    F: Fn(&ModelCatalogEntry) -> bool,
{
    let requires_multilingual = !is_english_language(language);

    if !requires_multilingual
        && !crate::parakeet::is_parakeet_model_id(exclude_model_id)
        && parakeet_ready
    {
        return Some(DownloadedFallbackModel::Parakeet);
    }

    const STREAMING_PREFERENCE: &[&str] = &[
        "small.en-q5_1",
        "small-q5_1",
        "base.en-q5_1",
        "base-q5_1",
        "small.en",
        "small",
        "base.en",
        "base",
        "large-v3-turbo-q5_0",
        "large-v3-turbo-q8_0",
    ];
    const PRIMARY_PREFERENCE: &[&str] = &[
        "large-v3-turbo-q8_0",
        "large-v3-turbo-q5_0",
        "large-v3-turbo",
        "large-v3-q5_0",
        "small.en",
        "small",
        "small.en-q5_1",
        "small-q5_1",
    ];
    let preference = if streaming {
        STREAMING_PREFERENCE
    } else {
        PRIMARY_PREFERENCE
    };

    let mut best: Option<(&ModelCatalogEntry, usize)> = None;
    for entry in MODEL_CATALOG {
        if entry.id.eq_ignore_ascii_case(exclude_model_id) {
            continue;
        }
        if requires_multilingual && !entry.multilingual {
            continue;
        }
        if !is_entry_downloaded(entry) {
            continue;
        }
        let rank = preference
            .iter()
            .position(|&id| id == entry.id)
            .unwrap_or(preference.len());
        let is_better = match best {
            None => true,
            Some((prev, prev_rank)) => {
                rank < prev_rank
                    || (rank == prev_rank
                        && if streaming {
                            entry.size_mb < prev.size_mb
                        } else {
                            entry.size_mb > prev.size_mb
                        })
            }
        };
        if is_better {
            best = Some((entry, rank));
        }
    }

    best.map(|(entry, _)| DownloadedFallbackModel::Whisper {
        path: models_dir.join(entry.filename),
        model_id: entry.id.to_string(),
    })
}

fn find_downloaded_fallback_model(
    exclude_model_id: &str,
    streaming: bool,
    language: &str,
) -> Option<DownloadedFallbackModel> {
    let dir = whisper_models_dir();
    let parakeet_ready = crate::parakeet::is_parakeet_downloaded();
    select_downloaded_fallback_model(
        &dir,
        exclude_model_id,
        streaming,
        language,
        parakeet_ready,
        |entry| is_valid_catalog_model_file(&dir.join(entry.filename), entry.size_mb),
    )
}

fn is_fast_streaming_model_id(id: &str) -> bool {
    matches!(
        id,
        "tiny.en"
            | "tiny.en-q5_1"
            | "base.en"
            | "base.en-q5_1"
            | "base"
            | "base-q5_1"
            | "small.en-q5_1"
            | "small-q5_1"
            | crate::parakeet::PARAKEET_TDT_V2_MODEL_ID
    )
}

/// Resolve the fast live-streaming model path for Dual-Model mode,
/// returning `(path, needs_download, model_id)`.
///
/// - `streaming_model = None | Some("auto")`: automatically pairs heavier primary models
///   (`large-v3-turbo-q8_0`, `large-v3-turbo`, `small.en`, `small`, or custom paths) with
///   `small.en-q5_1` (English) or `small-q5_1` (multilingual) for fast, accurate live passes.
/// - `streaming_model = Some("same" | "primary")`: disables Dual-Model and reuses the primary model.
/// - `streaming_model = Some("<catalog-id>")`: uses that specific fast model for live passes.
pub fn resolve_streaming_whisper_model_target(config: &SttConfig) -> (PathBuf, bool, String) {
    let primary = resolve_whisper_model_target(config);

    if let Some(raw) = config
        .streaming_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if raw.eq_ignore_ascii_case("same") || raw.eq_ignore_ascii_case("primary") {
            return primary;
        }
        if !raw.eq_ignore_ascii_case("auto") {
            if crate::parakeet::is_parakeet_model_id(raw) {
                return (
                    crate::parakeet::parakeet_model_dir(),
                    !crate::parakeet::is_parakeet_downloaded(),
                    crate::parakeet::PARAKEET_TDT_V2_MODEL_ID.to_string(),
                );
            }
            let entry = find_catalog_entry(raw);
            let path = whisper_models_dir().join(entry.filename);
            let needs_download = !is_valid_catalog_model_file(&path, entry.size_mb);
            return (path, needs_download, entry.id.to_string());
        }
    }

    let has_custom_primary = config
        .whisper_model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_some();
    if !has_custom_primary && is_fast_streaming_model_id(&primary.2) {
        return primary;
    }

    let auto_id = if is_english_language(&config.language) {
        "small.en-q5_1"
    } else {
        "small-q5_1"
    };
    let entry = find_catalog_entry(auto_id);
    let path = whisper_models_dir().join(entry.filename);
    let needs_download = !is_valid_catalog_model_file(&path, entry.size_mb);
    (path, needs_download, entry.id.to_string())
}

fn resolve_whisper_model_path_only(config: &SttConfig) -> (PathBuf, String) {
    if let Some(custom) = config
        .whisper_model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return (expand_tilde(custom), config.model.clone());
    }
    let normalized = normalize_model_id(&config.model);
    if crate::parakeet::is_parakeet_model_id(normalized) {
        return (
            crate::parakeet::parakeet_model_dir(),
            crate::parakeet::PARAKEET_TDT_V2_MODEL_ID.to_string(),
        );
    }
    let entry = find_catalog_entry(normalized);
    (whisper_models_dir().join(entry.filename), entry.id.to_string())
}

fn resolve_streaming_whisper_model_path_only(config: &SttConfig) -> (PathBuf, String) {
    let primary = resolve_whisper_model_path_only(config);

    if let Some(raw) = config
        .streaming_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if raw.eq_ignore_ascii_case("same") || raw.eq_ignore_ascii_case("primary") {
            return primary;
        }
        if !raw.eq_ignore_ascii_case("auto") {
            if crate::parakeet::is_parakeet_model_id(raw) {
                return (
                    crate::parakeet::parakeet_model_dir(),
                    crate::parakeet::PARAKEET_TDT_V2_MODEL_ID.to_string(),
                );
            }
            let entry = find_catalog_entry(raw);
            return (
                whisper_models_dir().join(entry.filename),
                entry.id.to_string(),
            );
        }
    }

    let has_custom_primary = config
        .whisper_model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_some();
    if !has_custom_primary && is_fast_streaming_model_id(&primary.1) {
        return primary;
    }

    let auto_id = if is_english_language(&config.language) {
        "small.en-q5_1"
    } else {
        "small-q5_1"
    };
    let entry = find_catalog_entry(auto_id);
    (
        whisper_models_dir().join(entry.filename),
        entry.id.to_string(),
    )
}

/// Returns `true` when Dual-Model mode is active (distinct streaming and primary models).
/// Pure path comparison with zero disk I/O so hot polling loops can call it freely.
pub fn is_dual_model_active(config: &SttConfig) -> bool {
    let (primary_path, _) = resolve_whisper_model_path_only(config);
    let (streaming_path, _) = resolve_streaming_whisper_model_path_only(config);
    primary_path != streaming_path
}

/// Returns `true` when the configured primary (high-accuracy) Whisper model is already resident
/// in the in-memory Metal/GGML cache (`CONTEXT_CACHE`), with zero disk I/O.
/// Used by mid-utterance pause-polish to avoid triggering a multi-second cold disk/Metal reload
/// while the user is actively dictating after an idle eviction.
pub fn is_primary_whisper_model_cached(config: &SttConfig) -> bool {
    let (primary_path, model_id) = resolve_whisper_model_path_only(config);
    if crate::parakeet::is_parakeet_model_id(&model_id) {
        return crate::parakeet::is_parakeet_cached();
    }
    is_engine_cached(&primary_path)
}

/// Duration-scaled `max_tokens` cap for live streaming passes (`10 tokens/s + 24`, clamped to
/// `48..=224`). Provides >2.2x headroom over rapid human speech (~4.5 tokens/s) while bounding
/// worst-case Whisper decode loops on short/noisy windows so a single pass never stalls for 3–6s.
pub fn streaming_max_tokens_for_samples(sample_count: usize) -> i32 {
    let secs = (sample_count as f32) / 16_000.0;
    ((secs * 10.0).ceil() as i32 + 24).clamp(48, 224)
}

/// Fine-grained execution options for `transcribe_embedded_whisper_pcm_configured`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WhisperTranscribeOptions {
    /// Use the fast live-streaming model (Dual-Model mode) instead of the primary model.
    pub use_streaming_model: bool,
    /// Enable streaming decoding mode (greedy beam=1 + duration-scaled `max_tokens` cap).
    pub streaming_mode: bool,
    /// Optional explicit beam-size override for non-streaming passes (e.g. `Some(1)` for fast
    /// mid-utterance pause-polish while preserving `config.final_pass_beam_size` on final stop).
    pub beam_size_override: Option<u8>,
    /// Skip the eager full-window Silero VAD CPU scan before Whisper when the caller
    /// (`LiveDictationEngine`) has already run incremental Silero VAD and trimmed silence.
    /// Per-segment energy + lazy Silero fallback + confidence/outro filters remain active.
    pub skip_eager_vad: bool,
}

/// Download a curated Whisper GGML model from Hugging Face if it isn't already cached on disk.
pub async fn download_whisper_model<F>(model_id: &str, mut on_progress: F) -> Result<WhisperModelInfo>
where
    F: FnMut(DownloadProgress) + Send,
{
    if crate::parakeet::is_parakeet_model_id(model_id) {
        return crate::parakeet::download_parakeet_model(on_progress).await;
    }
    let entry = find_catalog_entry(model_id);
    let dir = whisper_models_dir();
    let final_path = dir.join(entry.filename);

    // Emit an immediate status tick before awaiting the lock so callers (e.g. a voice
    // transcription arriving while startup pre-download is in flight) show progress right away.
    if !is_valid_catalog_model_file(&final_path, entry.size_mb) {
        on_progress(DownloadProgress {
            model_id: entry.id.to_string(),
            downloaded_bytes: 0,
            total_bytes: None,
            done: false,
        });
    }

    // Serialize concurrent downloads so two callers don't write to the same .part file.
    let _guard = download_lock().lock().await;

    if is_valid_catalog_model_file(&final_path, entry.size_mb) {
        let len = std::fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
        on_progress(DownloadProgress {
            model_id: entry.id.to_string(),
            downloaded_bytes: len,
            total_bytes: Some(len),
            done: true,
        });
        return Ok(WhisperModelInfo {
            id: entry.id.to_string(),
            label: entry.label.to_string(),
            filename: entry.filename.to_string(),
            size_mb: entry.size_mb,
            multilingual: entry.multilingual,
            recommended: entry.recommended,
            downloaded: true,
            path: final_path.to_string_lossy().into_owned(),
        });
    }

    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("failed to create Whisper models dir {}", dir.display()))?;

    let url = format!("{HF_MODEL_BASE_URL}/{}", entry.filename);
    tracing::info!(model = entry.id, %url, "downloading local Whisper GGML model");

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(30))
        .build()
        .context("failed to build HTTP client for Whisper model download")?;

    let resp = tokio::time::timeout(Duration::from_secs(30), client.get(&url).send())
        .await
        .map_err(|_| anyhow!("timed out connecting to Whisper model host {url}"))?
        .with_context(|| format!("failed to download Whisper model from {url}"))?;

    if !resp.status().is_success() {
        return Err(anyhow!(
            "Whisper model download failed with HTTP {} from {url}",
            resp.status()
        ));
    }

    let total_bytes = resp.content_length();
    let part_path = dir.join(format!("{}.part", entry.filename));

    on_progress(DownloadProgress {
        model_id: entry.id.to_string(),
        downloaded_bytes: 0,
        total_bytes,
        done: false,
    });

    let min_expected_bytes = entry.size_mb.saturating_mul(700_000).max(1_000_000);
    let write_res: Result<u64> = async {
        let mut file = tokio::fs::File::create(&part_path)
            .await
            .with_context(|| format!("failed to create {}", part_path.display()))?;

        let mut stream = resp.bytes_stream();
        let mut downloaded: u64 = 0;
        let mut hasher = Sha256::new();
        let mut last_emit = Instant::now();

        loop {
            let next_chunk = tokio::time::timeout(Duration::from_secs(35), stream.next())
                .await
                .map_err(|_| anyhow!("Whisper model download stalled for >35s"))?;
            let Some(chunk) = next_chunk else {
                break;
            };
            let chunk = chunk.context("error while streaming Whisper model bytes")?;
            hasher.update(&chunk);
            file.write_all(&chunk).await?;
            downloaded += chunk.len() as u64;

            if last_emit.elapsed() >= Duration::from_millis(150) {
                last_emit = Instant::now();
                on_progress(DownloadProgress {
                    model_id: entry.id.to_string(),
                    downloaded_bytes: downloaded,
                    total_bytes,
                    done: false,
                });
            }
        }

        file.flush().await?;
        file.sync_all().await?;
        drop(file);

        if let Some(expected) = total_bytes {
            if downloaded != expected {
                return Err(anyhow!(
                    "incomplete Whisper model download ({downloaded}/{expected} bytes)"
                ));
            }
        }

        if downloaded < min_expected_bytes {
            return Err(anyhow!(
                "downloaded Whisper model is unexpectedly small ({downloaded} bytes, expected >= {min_expected_bytes})"
            ));
        }

        let actual_sha256 = finalize_sha256_hex(hasher);
        verify_sha256_digest(&actual_sha256, entry.sha256, entry.filename)?;

        if !has_ggml_magic(&part_path) {
            return Err(anyhow!(
                "downloaded Whisper model failed GGML header validation"
            ));
        }

        // Replace existing file atomically (on Unix rename overwrites atomically; on Windows remove first).
        #[cfg(windows)]
        if final_path.exists() {
            let _ = tokio::fs::remove_file(&final_path).await;
        }
        tokio::fs::rename(&part_path, &final_path)
            .await
            .with_context(|| format!("failed to finalize model at {}", final_path.display()))?;

        Ok(downloaded)
    }
    .await;

    let downloaded = match write_res {
        Ok(n) => n,
        Err(err) => {
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err(err);
        }
    };

    on_progress(DownloadProgress {
        model_id: entry.id.to_string(),
        downloaded_bytes: downloaded,
        total_bytes: total_bytes.or(Some(downloaded)),
        done: true,
    });

    tracing::info!(
        model = entry.id,
        bytes = downloaded,
        path = %final_path.display(),
        "Whisper model download complete"
    );

    Ok(WhisperModelInfo {
        id: entry.id.to_string(),
        label: entry.label.to_string(),
        filename: entry.filename.to_string(),
        size_mb: entry.size_mb,
        multilingual: entry.multilingual,
        recommended: entry.recommended,
        downloaded: true,
        path: final_path.to_string_lossy().into_owned(),
    })
}

pub(crate) fn ensure_whisper_logging_initialized() {
    LOGGING_INIT.get_or_init(|| {
        whisper_rs::install_logging_hooks();
    });
}

fn load_or_get_engine(model_path: &Path) -> Result<Arc<CachedWhisperEngine>> {
    if SHUTTING_DOWN.load(Ordering::SeqCst) {
        return Err(anyhow!("Whisper engine is shutting down"));
    }

    ensure_whisper_logging_initialized();

    {
        let mut cache = context_cache().lock();
        if let Some(pos) = cache.iter().position(|e| e.model_path == model_path) {
            let engine = cache.remove(pos);
            engine.touch();
            cache.push(engine.clone());
            return Ok(engine);
        }
    }

    // Serialize cold model loads so concurrent startup preload + first dictation
    // never load two duplicate 500MB+ Metal contexts into GPU memory simultaneously.
    let _load_guard = load_lock().lock();
    if SHUTTING_DOWN.load(Ordering::SeqCst) {
        return Err(anyhow!("Whisper engine is shutting down"));
    }
    {
        let mut cache = context_cache().lock();
        if let Some(pos) = cache.iter().position(|e| e.model_path == model_path) {
            let engine = cache.remove(pos);
            engine.touch();
            cache.push(engine.clone());
            return Ok(engine);
        }
    }

    if !is_valid_model_file(model_path) {
        return Err(anyhow!(
            "Whisper model file not found or invalid: {}",
            model_path.display()
        ));
    }

    #[cfg_attr(
        not(any(
            target_os = "macos",
            feature = "cuda",
            feature = "vulkan",
            feature = "hipblas"
        )),
        allow(unused_mut)
    )]
    let mut params = WhisperContextParameters::default();
    #[cfg(any(
        target_os = "macos",
        feature = "cuda",
        feature = "vulkan",
        feature = "hipblas"
    ))]
    {
        params.use_gpu(true);
        params.flash_attn(true);
    }
    let ctx = WhisperContext::new_with_params(model_path, params)
        .map_err(|e| anyhow!("failed to initialize Whisper model {}: {e}", model_path.display()))?;
    let state = ctx
        .create_state()
        .map_err(|e| anyhow!("failed to allocate persistent Whisper state: {e}"))?;
    let model_size_bytes = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
    let english_suppressed_tokens = build_english_suppressed_tokens(&ctx);
    let engine = Arc::new(CachedWhisperEngine {
        model_path: model_path.to_path_buf(),
        model_size_bytes,
        last_used_ms: AtomicU64::new(monotonic_ms()),
        english_suppressed_tokens,
        state: Mutex::new(state),
        ctx,
    });

    if SHUTTING_DOWN.load(Ordering::SeqCst) {
        return Err(anyhow!("Whisper engine is shutting down"));
    }

    let evicted: Vec<Arc<CachedWhisperEngine>> = {
        let mut cache = context_cache().lock();
        if let Some(pos) = cache.iter().position(|e| e.model_path == model_path) {
            return Ok(cache[pos].clone());
        }
        let mut removed = Vec::new();
        while cache.len() >= MAX_CACHED_ENGINES {
            removed.push(cache.remove(0));
        }
        cache.push(engine.clone());
        removed
    };
    // Drop evicted Metal/GGML engines outside context_cache() lock.
    drop(evicted);
    Ok(engine)
}

#[repr(C)]
struct LogitsRepetitionGuard {
    eot_id: i32,
    n_vocab: usize,
    suppressed_tokens: *const i32,
    suppressed_len: usize,
}

/// Returns `true` if a Whisper BPE token's raw UTF-8 bytes are compatible with English speech
/// transcription (ASCII, Latin-1 Supplement loanword accents/symbols like `café`/`£`, and General
/// Punctuation/Currency like `’`/`—`/`…`/`€`). Rejects Polish/Central-European (`U+0100..`),
/// Greek, Cyrillic, Arabic, Hebrew, Indic, Thai, CJK, and Hangul tokens (including partial UTF-8
/// lead-byte fragments that could assemble those scripts byte-by-byte).
fn is_english_allowed_token_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if let Ok(s) = std::str::from_utf8(bytes) {
        return s.chars().all(|c| {
            c.is_ascii()
                || ('\u{00A0}'..='\u{00FF}').contains(&c)
                || ('\u{2000}'..='\u{20CF}').contains(&c)
        });
    }
    // Partial UTF-8 byte-level BPE fragment: allow ASCII, UTF-8 continuation bytes (`0x80..=0xBF`),
    // and only the lead bytes (`0xC2`, `0xC3`, `0xE2`) used by Latin-1 Supplement & General
    // Punctuation/Currency. Block all other lead bytes (`0xC4..=0xE1`, `0xE3..=0xFF`).
    bytes.iter().all(|&b| {
        b < 0x80 || (0x80..=0xBF).contains(&b) || matches!(b, 0xC2 | 0xC3 | 0xE2)
    })
}

fn build_english_suppressed_tokens(ctx: &WhisperContext) -> Vec<i32> {
    if !ctx.is_multilingual() {
        return Vec::new();
    }
    let eot_id = ctx.token_eot();
    let n_vocab = ctx.n_vocab().max(0);
    let upper = eot_id.min(n_vocab).max(0);
    let mut suppressed = Vec::new();
    for id in 0..upper {
        if let Ok(bytes) = ctx.token_to_bytes(id) {
            if !is_english_allowed_token_bytes(bytes) {
                suppressed.push(id);
            }
        }
    }
    suppressed
}

/// Identifies text token IDs that would extend an active consecutive repetition loop at the tail
/// of Whisper's decoded token stream (`period` 1..=8):
/// - `period` 1..=2 (`" no" * 7` or `[" no", ","] * 7`): suppresses copy #8 so deliberate human
///   tests up to 6-7 repeats still surface while greedy/beam 100-token decode loops are broken
///   immediately inside `whisper.cpp` instead of stalling for 1.5–3.0s until `max_tokens`.
/// - `period` 3 (e.g. `[" Thank", " you", "."] * 4`): suppresses copy #5.
/// - `period` 4..=8 (longer phrase loops): suppresses copy #4.
fn find_looping_next_tokens(text_tokens: &[i32]) -> ([i32; 8], usize) {
    let mut suppressed = [0i32; 8];
    let mut count = 0usize;
    let len = text_tokens.len();
    for period in 1..=8usize {
        let min_repeats = match period {
            1 | 2 => 7usize,
            3 => 4usize,
            _ => 3usize,
        };
        if len < period * min_repeats {
            continue;
        }
        let pat = &text_tokens[len - period..len];
        let mut is_loop = true;
        for k in 1..min_repeats {
            let start = len - (k + 1) * period;
            if &text_tokens[start..start + period] != pat {
                is_loop = false;
                break;
            }
        }
        if is_loop {
            let next_tok = pat[0];
            if !suppressed[..count].contains(&next_tok) && count < suppressed.len() {
                suppressed[count] = next_tok;
                count += 1;
            }
        }
    }
    (suppressed, count)
}

/// Per-token `whisper.cpp` logits filter that:
/// 1. Enforces the cached English-script mask on multilingual models when language is locked to
///    English (preventing silent slips into Polish/Cyrillic/CJK/Hangul on quiet or short clips).
/// 2. Prevents autoregressive decode loops from burning 100–224 tokens (1.5–3.0s GPU stall) in
///    greedy streaming or beam search.
///
/// Never suppresses special/EOT/timestamp tokens (`id >= eot_id`), so decoding always terminates.
unsafe extern "C" fn filter_whisper_loop_logits(
    _ctx: *mut WhisperSysContext,
    _state: *mut WhisperSysState,
    tokens: *const WhisperTokenData,
    n_tokens: std::os::raw::c_int,
    logits: *mut f32,
    user_data: *mut std::ffi::c_void,
) {
    if logits.is_null() || user_data.is_null() {
        return;
    }
    let guard = &*(user_data as *const LogitsRepetitionGuard);
    if guard.eot_id <= 0 || guard.n_vocab == 0 {
        return;
    }
    if !guard.suppressed_tokens.is_null() && guard.suppressed_len > 0 {
        let suppressed = std::slice::from_raw_parts(guard.suppressed_tokens, guard.suppressed_len);
        for &tok_id in suppressed {
            if tok_id >= 0 && (tok_id as usize) < guard.n_vocab {
                *logits.add(tok_id as usize) = f32::NEG_INFINITY;
            }
        }
    }
    if tokens.is_null() || n_tokens <= 0 {
        return;
    }
    let slice = std::slice::from_raw_parts(tokens, n_tokens as usize);
    let mut tail_buf = [0i32; 32];
    let mut write_idx = tail_buf.len();
    for td in slice.iter().rev() {
        if td.id >= 0 && td.id < guard.eot_id {
            write_idx -= 1;
            tail_buf[write_idx] = td.id;
            if write_idx == 0 {
                break;
            }
        }
    }
    let text_tokens = &tail_buf[write_idx..];
    if text_tokens.len() < 7 {
        return;
    }
    let (suppressed, count) = find_looping_next_tokens(text_tokens);
    for &tok_id in &suppressed[..count] {
        if tok_id >= 0 && (tok_id as usize) < guard.n_vocab {
            *logits.add(tok_id as usize) = f32::NEG_INFINITY;
        }
    }
}

unsafe extern "C" fn abort_on_atomic_bool(user_data: *mut std::ffi::c_void) -> bool {
    if SHUTTING_DOWN.load(Ordering::Relaxed) {
        return true;
    }
    if user_data.is_null() {
        return false;
    }
    let flag = &*(user_data as *const AtomicBool);
    flag.load(Ordering::Relaxed)
}

fn decode_wav_to_f32_mono_16k(wav_bytes: &[u8]) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::new(Cursor::new(wav_bytes))
        .context("failed to read WAV header for Whisper transcription")?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;

    let raw_samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            if !matches!(spec.bits_per_sample, 8 | 16 | 24 | 32) {
                return Err(anyhow!(
                    "unsupported integer WAV bit depth: {}",
                    spec.bits_per_sample
                ));
            }
            let max_val = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| (v as f32 / max_val).clamp(-1.0, 1.0)))
                .collect::<std::result::Result<Vec<_>, _>>()
                .context("failed to decode integer WAV samples")?
        }
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.map(|v| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }))
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("failed to decode float WAV samples")?,
    };

    if raw_samples.is_empty() {
        return Err(anyhow!("empty audio buffer"));
    }

    let mono: Vec<f32> = if channels == 1 {
        raw_samples
    } else {
        raw_samples
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
            .collect()
    };

    if spec.sample_rate == 16_000 || spec.sample_rate == 0 {
        return Ok(mono);
    }

    let ratio = spec.sample_rate as f64 / 16_000.0;
    let out_len = ((mono.len() as f64) / ratio).max(1.0) as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = src_pos.floor() as usize;
        let frac = (src_pos - idx as f64) as f32;
        let s0 = mono.get(idx).copied().unwrap_or(0.0);
        let s1 = mono.get(idx + 1).copied().unwrap_or(s0);
        resampled.push(s0 + (s1 - s0) * frac);
    }
    Ok(resampled)
}

fn normalize_whisper_language(raw: &str, is_multilingual: bool) -> Option<String> {
    if !is_multilingual {
        return Some("en".to_string());
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return None;
    }
    // Whisper expects ISO-639-1 codes like "en", "zh", "es" rather than "en-US".
    let base = trimmed
        .split(['-', '_'])
        .next()
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    if base.is_empty() || base == "auto" {
        None
    } else {
        Some(base)
    }
}

fn count_active_speech_frames(slice: &[f32]) -> usize {
    active_speech_frame_stats(slice).0
}

/// Pre-loads the configured Whisper model(s) (both primary and fast streaming model in Dual-Model
/// mode) and persistent Metal/CPU states if already on disk, running a tiny silent warmup pass so
/// Metal shader pipelines are already compiled before the very first dictation/call chunk.
/// Pre-warms ONLY the fast streaming Whisper model (e.g. `base.en-q5_1` / `small.en-q5_1`) so
/// Pass 1 of live dictation has zero cold-start lag without blocking on the larger primary model.
pub fn prewarm_streaming_whisper_model(config: &SttConfig) -> Result<()> {
    let (stream_path, stream_needs_dl, stream_id) = resolve_streaming_whisper_model_target(config);
    if crate::parakeet::is_parakeet_model_id(&stream_id) {
        return crate::parakeet::prewarm_parakeet_model();
    }
    let warmup_pcm = vec![0.0f32; 4_000]; // 0.25s silence to warm Metal compute pipelines
    if !stream_needs_dl && !is_engine_cached(&stream_path) && is_valid_model_file(&stream_path) {
        let engine = load_or_get_engine(&stream_path)?;
        let _ = run_whisper_inference_inner(
            &engine,
            &warmup_pcm,
            &config.language,
            None,
            true,
            1,
            None,
            None,
            0.0,
        );
    }
    Ok(())
}

/// Pre-warms the primary (high-accuracy polish / finalization) Whisper model if it differs from
/// an already-cached streaming model.
pub fn prewarm_primary_whisper_model(config: &SttConfig) -> Result<()> {
    let (primary_path, primary_needs_dl, primary_id) = resolve_whisper_model_target(config);
    if crate::parakeet::is_parakeet_model_id(&primary_id) {
        return crate::parakeet::prewarm_parakeet_model();
    }
    let warmup_pcm = vec![0.0f32; 4_000]; // 0.25s silence to warm Metal compute pipelines
    if !primary_needs_dl && !is_engine_cached(&primary_path) && is_valid_model_file(&primary_path) {
        let engine = load_or_get_engine(&primary_path)?;
        let _ = run_whisper_inference_inner(
            &engine,
            &warmup_pcm,
            &config.language,
            None,
            true,
            1,
            None,
            None,
            0.0,
        );
    }
    Ok(())
}

/// Pre-warms streaming FIRST (fast onset for live dictation), then primary (polish / finalization).
pub fn prewarm_whisper_model(config: &SttConfig) -> Result<()> {
    prewarm_streaming_whisper_model(config)?;
    prewarm_primary_whisper_model(config)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_whisper_pass_locked(
    engine: &CachedWhisperEngine,
    state: &mut WhisperState,
    pcm: &[f32],
    lang_cfg: &str,
    prompt_owned: Option<&str>,
    streaming_mode: bool,
    beam_size: u8,
    abort_flag: Option<&AtomicBool>,
    vad_analysis: Option<&crate::silero_vad::SileroVadAnalysis>,
) -> Result<WhisperPassOutput> {
    let effective_beam = if streaming_mode {
        1
    } else {
        beam_size.clamp(1, 5)
    };
    let strategy = if effective_beam > 1 {
        SamplingStrategy::BeamSearch {
            beam_size: effective_beam as i32,
            patience: -1.0,
        }
    } else {
        SamplingStrategy::Greedy { best_of: 1 }
    };
    let mut params = FullParams::new(strategy);
    #[cfg(target_os = "macos")]
    let max_threads = 4usize;
    #[cfg(not(target_os = "macos"))]
    let max_threads = 8usize;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, max_threads))
        .unwrap_or(4) as i32;
    params.set_n_threads(n_threads);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    params.set_temperature(0.0);
    // Keep BOTH streaming and final passes strictly deterministic (`temperature_inc = 0.0`) with
    // Whisper's default `logprob_thold = -1.0`:
    // - Prevents 5x random-temperature retries (which took 3.5s+ and randomly sampled "I'm sorry"
    //   when the user repeated words like "test, test, test").
    // - Preserves Whisper's built-in `is_no_speech` silence rejection
    //   (`no_speech_prob > 0.60 && avg_logprobs < -1.0`), which `logprob_thold = -100.0` disabled!
    params.set_temperature_inc(0.0);
    params.set_no_speech_thold(0.60);
    params.set_suppress_blank(true);
    params.set_suppress_nst(true);
    params.set_translate(false);

    // Keep timestamped multi-segment decoding enabled (`no_timestamps = false`) and native full
    // 1500-frame / 30s `audio_ctx`: shrinking `audio_ctx` corrupts positional embeddings on short
    // mic clips, and `no_timestamps(true)` causes whisper.cpp to skip speech after natural pauses.

    if streaming_mode {
        // Duration-scaled token cap prevents multi-second runaway decode loops on short/mid clips
        // while keeping >2.2x headroom over fast speech so words are never sliced mid-token.
        // Do NOT force `single_segment(true)` or `no_timestamps(true)`.
        params.set_max_tokens(streaming_max_tokens_for_samples(pcm.len()));
    }

    // ALWAYS set `no_context(true)` because `CachedWhisperEngine` reuses the same `WhisperState`
    // across every streaming pass and dictation call. In whisper.cpp, `no_context = true` clears
    // stale `state->prompt_past0/1` from prior `state.full()` passes FIRST, and THEN still
    // tokenizes `initial_prompt` into `prompt_past1` for the current pass. Setting
    // `no_context(false)` with a reused `WhisperState` leaks prior partial transcripts into every
    // subsequent 250ms pass, causing Whisper to skip already-seen speech or hallucinate!
    params.set_no_context(true);
    if let Some(prompt) = prompt_owned {
        params.set_initial_prompt(prompt);
    }

    let lang = normalize_whisper_language(lang_cfg, engine.ctx.is_multilingual());
    params.set_language(lang.as_deref());
    let enforce_english_script =
        lang.as_deref() == Some("en") && !engine.english_suppressed_tokens.is_empty();

    // Always install abort callback (for immediate shutdown/cancel) and live logits guard
    // (English-script mask when locked to English + 1..=8-token autoregressive loop breaker).
    // Safety: `abort_flag` (if Some) and `logits_guard` stay alive on the stack for the entire
    // synchronous `state.full` call, and `engine.english_suppressed_tokens` is borrowed for the
    // full lifetime of `engine`.
    let logits_guard = LogitsRepetitionGuard {
        eot_id: engine.ctx.token_eot(),
        n_vocab: engine.ctx.n_vocab().max(0) as usize,
        suppressed_tokens: if enforce_english_script {
            engine.english_suppressed_tokens.as_ptr()
        } else {
            std::ptr::null()
        },
        suppressed_len: if enforce_english_script {
            engine.english_suppressed_tokens.len()
        } else {
            0
        },
    };
    unsafe {
        params.set_abort_callback(Some(abort_on_atomic_bool));
        params.set_abort_callback_user_data(
            abort_flag
                .map(|f| f as *const AtomicBool as *mut std::ffi::c_void)
                .unwrap_or(std::ptr::null_mut()),
        );
        params.set_filter_logits_callback(Some(filter_whisper_loop_logits));
        params.set_filter_logits_callback_user_data(
            &logits_guard as *const LogitsRepetitionGuard as *mut std::ffi::c_void,
        );
    }

    let was_aborted = || {
        SHUTTING_DOWN.load(Ordering::Relaxed)
            || abort_flag
                .map(|f| f.load(Ordering::Relaxed))
                .unwrap_or(false)
    };

    if let Err(err) = state.full(params, pcm) {
        if was_aborted() {
            return Ok(WhisperPassOutput {
                text: String::new(),
                segments: Vec::new(),
                avg_prob: None,
                min_prob: None,
                lazy_vad_ms: 0.0,
            });
        }
        return Err(anyhow!("Whisper transcription failed: {err}"));
    }

    if was_aborted() {
        return Ok(WhisperPassOutput {
            text: String::new(),
            segments: Vec::new(),
            avg_prob: None,
            min_prob: None,
            lazy_vad_ms: 0.0,
        });
    }

    let slice_peak_rms = |slice: &[f32]| -> (f32, f32) {
        if slice.is_empty() {
            return (0.0, 0.0);
        }
        let mut peak = 0.0f32;
        let mut sum_sq = 0.0f64;
        for &s in slice {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
            sum_sq += (s as f64) * (s as f64);
        }
        (peak, (sum_sq / slice.len() as f64).sqrt() as f32)
    };
    // Compute full-clip peak/RMS lazily only when an outro phrase actually matches.
    let mut clip_stats: Option<(f32, f32)> = None;

    let prompt_terms = extract_prompt_term_set(prompt_owned);
    let pcm_dur_ms = ((pcm.len() as u64).saturating_mul(1000) / 16_000) as u32;
    let mut parts = Vec::new();
    let mut timed_segments = Vec::new();
    let eot_id = engine.ctx.token_eot();
    let mut token_prob_sum = 0.0f64;
    let mut token_prob_count = 0usize;
    let mut min_token_prob = f32::INFINITY;
    let mut lazy_vad_ms = 0.0f64;
    let mut all_high_conf_clean_speech = true;
    for segment in state.as_iter() {
        let no_speech_prob = segment.no_speech_probability();
        if no_speech_prob >= 0.72 {
            continue;
        }
        let Ok(text) = segment.to_str_lossy() else {
            continue;
        };
        let raw_cleaned = text.trim();
        let t0 = segment.start_timestamp();
        let t1 = segment.end_timestamp();
        let seg_start_ms = if t0 >= 0 {
            (t0 as u64).saturating_mul(10).min(pcm_dur_ms as u64) as u32
        } else {
            0
        };
        let seg_end_ms = if t0 >= 0 && t1 > t0 {
            (t1 as u64).saturating_mul(10).min(pcm_dur_ms as u64) as u32
        } else {
            pcm_dur_ms
        }
        .max(seg_start_ms);
        let seg_dur_ms = seg_end_ms.saturating_sub(seg_start_ms).max(1);

        // Compute per-segment non-special token probabilities upfront so repetition dedup and
        // decode-loop guards can distinguish intentional high-confidence user tests ("hello,
        // hello... no, no, no...") from low-confidence Whisper hallucinations over silence/bleed.
        let n_tokens = segment.n_tokens();
        let mut seg_prob_sum = 0.0f64;
        let mut seg_prob_count = 0usize;
        let mut seg_min_prob = f32::INFINITY;
        for tok_idx in 0..n_tokens {
            if let Some(tok) = segment.get_token(tok_idx) {
                let data = tok.token_data();
                if data.id >= eot_id {
                    continue;
                }
                let p = tok.token_probability();
                if p.is_finite() && (0.0..=1.0).contains(&p) {
                    seg_prob_sum += p as f64;
                    seg_prob_count += 1;
                    if p < seg_min_prob {
                        seg_min_prob = p;
                    }
                }
            }
        }
        let seg_avg_prob = if seg_prob_count > 0 {
            Some((seg_prob_sum / seg_prob_count as f64) as f32)
        } else {
            None
        };
        let seg_tokens_per_sec = if seg_dur_ms >= 500 {
            seg_prob_count as f32 / (seg_dur_ms as f32 / 1000.0)
        } else {
            0.0
        };
        let starts_past_audio =
            t0 >= 0 && t1 > t0 && (t0 as usize).saturating_mul(160) >= pcm.len();

        // Evaluate the segment's actual PCM speech evidence once upfront so we can:
        // 1. Immediately drop silent hallucinated segments with zero sustained human speech.
        // 2. Require strong acoustic speech confirmation (not phantom past-PCM / weak-bleed
        //    windows) before relaxing repetition guards for deliberate high-confidence tests.
        // 3. Reuse the exact same VAD/energy stats for short-noise-filler filtering below.
        let mut acoustic_speech_confirmed = false;
        let mut vad_filler_stats: Option<(f32, usize)> = None;
        let mut energy_filler_stats: Option<(usize, f32)> = None;
        if t0 >= 0 && t1 > t0 {
            let start_sample = (t0 as usize).saturating_mul(160);
            let end_sample = (t1 as usize).saturating_mul(160).min(pcm.len());
            if start_sample < end_sample && (end_sample - start_sample) >= 1_600 {
                if let Some(vad) = vad_analysis {
                    let (seg_max_p, seg_vad_frames, seg_vad_run) = vad.segment_stats(
                        start_sample,
                        end_sample,
                        crate::silero_vad::DEFAULT_SILERO_SPEECH_THRESHOLD,
                    );
                    if seg_vad_run < 2 {
                        continue;
                    }
                    acoustic_speech_confirmed =
                        !starts_past_audio && seg_max_p >= 0.70 && seg_vad_run >= 4;
                    vad_filler_stats = Some((seg_max_p, seg_vad_frames));
                } else {
                    let seg_slice = &pcm[start_sample..end_sample];
                    let (seg_frames, seg_max_run) = active_speech_frame_stats(seg_slice);
                    if seg_max_run < 2 {
                        // Lazy Silero fallback ONLY when energy frames fail (e.g. ultra-quiet USB
                        // mics) so fast streaming passes skip 20-65ms full-clip CPU VAD while
                        // still preserving quiet speech and dropping silent hallucinations.
                        let lazy_vad_t0 = Instant::now();
                        let lazy_silero_speech = crate::silero_vad::has_human_speech(
                            seg_slice,
                            crate::silero_vad::DEFAULT_SILERO_SPEECH_THRESHOLD,
                            2,
                        );
                        lazy_vad_ms += lazy_vad_t0.elapsed().as_secs_f64() * 1000.0;
                        if lazy_silero_speech != Some(true) {
                            continue;
                        }
                    }
                    let (_, seg_rms) = slice_peak_rms(seg_slice);
                    acoustic_speech_confirmed =
                        !starts_past_audio && seg_max_run >= 4 && seg_rms >= 0.015;
                    energy_filler_stats = Some((seg_frames, seg_rms));
                }
            }
        }

        let high_conf_clean_speech = acoustic_speech_confirmed
            && no_speech_prob < 0.15
            && seg_avg_prob.is_some_and(|p| p >= 0.85)
            && seg_tokens_per_sec < 16.0;

        let cleaned_cow: std::borrow::Cow<'_, str> = if is_repetition_hallucination(raw_cleaned) {
            // Preserve any non-repetitive prefix inside the segment while still routing it
            // through ALL downstream blank, VAD, outro, confidence, and prompt-echo filters.
            std::borrow::Cow::Owned(dedup_whisper_repetitions_for_confidence(
                raw_cleaned,
                high_conf_clean_speech,
            ))
        } else {
            std::borrow::Cow::Borrowed(raw_cleaned)
        };
        let cleaned = cleaned_cow.as_ref();

        if cleaned.is_empty() || is_hallucinated_blank(cleaned) {
            continue;
        }

        // Drop phantom segments timestamped entirely past the actual PCM end (inside Whisper's 30s
        // zero-padding) whenever they look like silence/outro hallucinations.
        if starts_past_audio
            && (no_speech_prob >= 0.25 || is_known_silence_outro_hallucination(cleaned))
        {
            continue;
        }

        if let Some((seg_max_p, seg_vad_frames)) = vad_filler_stats {
            if is_short_noise_filler_hallucination(cleaned)
                && (no_speech_prob >= 0.30 || seg_vad_frames < 3 || seg_max_p < 0.55)
            {
                continue;
            }
        } else if let Some((seg_frames, seg_rms)) = energy_filler_stats {
            if is_short_noise_filler_hallucination(cleaned)
                && (no_speech_prob >= 0.30 || seg_frames < 4 || seg_rms < 0.014)
            {
                continue;
            }
        }

        // Only pay for full outro-segment checks when the text matches an outro pattern.
        if is_known_silence_outro_hallucination(cleaned) {
            let (clip_peak, clip_rms) = *clip_stats.get_or_insert_with(|| slice_peak_rms(pcm));
            let (extends_past_audio, seg_peak, seg_rms, seg_speech_frames) = if t0 >= 0 && t1 > t0 {
                let start_sample = (t0 as usize).saturating_mul(160);
                let end_sample_raw = (t1 as usize).saturating_mul(160);
                let end_sample = end_sample_raw.min(pcm.len());
                let extends_past = end_sample_raw > pcm.len().saturating_add(320);
                if start_sample >= pcm.len() {
                    (true, 0.0, 0.0, 0)
                } else if end_sample > start_sample {
                    let seg_slice = &pcm[start_sample..end_sample];
                    let (p, r) = slice_peak_rms(seg_slice);
                    let frames = count_active_speech_frames(seg_slice);
                    (extends_past, p, r, frames)
                } else {
                    (extends_past, clip_peak, clip_rms, count_active_speech_frames(pcm))
                }
            } else {
                (false, clip_peak, clip_rms, count_active_speech_frames(pcm))
            };

            if should_drop_standalone_outro_segment(
                cleaned,
                no_speech_prob,
                seg_peak,
                seg_rms,
                seg_speech_frames,
                clip_rms,
                extends_past_audio,
            ) {
                continue;
            }
        }

        // Check tail silence lazily (~350ms window) only when stripping a trailing outro clause.
        let tail_is_silent = if t0 >= 0 && t1 > t0 {
            let start_sample = (t0 as usize).saturating_mul(160);
            let end_sample_raw = (t1 as usize).saturating_mul(160);
            let end_sample = end_sample_raw.min(pcm.len());
            let extends_past = end_sample_raw > pcm.len().saturating_add(320);
            if start_sample >= pcm.len() || extends_past {
                true
            } else if end_sample > start_sample {
                if let Some(vad) = vad_analysis {
                    let tail_start = end_sample.saturating_sub(5_600).max(start_sample);
                    !vad.segment_has_speech(
                        tail_start,
                        end_sample,
                        crate::silero_vad::DEFAULT_SILERO_SPEECH_THRESHOLD,
                        2,
                    )
                } else {
                    let seg_slice = &pcm[start_sample..end_sample];
                    let tail_start = seg_slice.len().saturating_sub(5_600);
                    count_active_speech_frames(&seg_slice[tail_start..]) < 2
                }
            } else {
                false
            }
        } else if let Some(vad) = vad_analysis {
            let tail_start = pcm.len().saturating_sub(5_600);
            !vad.segment_has_speech(
                tail_start,
                pcm.len(),
                crate::silero_vad::DEFAULT_SILERO_SPEECH_THRESHOLD,
                2,
            )
        } else {
            let tail_start = pcm.len().saturating_sub(5_600);
            count_active_speech_frames(&pcm[tail_start..]) < 2
        };

        let cleaned_owned = strip_trailing_hallucinated_outro(cleaned, tail_is_silent);
        if cleaned_owned.is_empty() || is_hallucinated_blank(&cleaned_owned) {
            continue;
        }
        if let Some(avg_p) = seg_avg_prob {
            if should_drop_low_confidence_hallucination(avg_p, seg_prob_count, no_speech_prob) {
                tracing::debug!(
                    seg_avg_prob = avg_p,
                    seg_token_count = seg_prob_count,
                    no_speech_prob,
                    text = %cleaned_owned,
                    "dropped low-confidence Whisper hallucination segment"
                );
                continue;
            }
        }
        if should_drop_decode_loop_segment_with_speech_confirmation(
            &cleaned_owned,
            seg_prob_count,
            seg_dur_ms,
            no_speech_prob,
            seg_avg_prob,
            acoustic_speech_confirmed,
        ) {
            tracing::debug!(
                compression_ratio = format_args!("{:.2}", text_compression_ratio(&cleaned_owned)),
                seg_token_count = seg_prob_count,
                seg_dur_ms,
                seg_avg_prob = ?seg_avg_prob,
                no_speech_prob,
                text = %cleaned_owned,
                "dropped high-compression / decode-loop Whisper hallucination segment"
            );
            continue;
        }
        if is_prompt_echo_hallucination(&cleaned_owned, &prompt_terms, no_speech_prob, seg_avg_prob)
        {
            tracing::debug!(
                seg_avg_prob = ?seg_avg_prob,
                no_speech_prob,
                text = %cleaned_owned,
                "dropped initial_prompt echo hallucination segment"
            );
            continue;
        }
        all_high_conf_clean_speech &= high_conf_clean_speech;
        token_prob_sum += seg_prob_sum;
        token_prob_count += seg_prob_count;
        if seg_min_prob < min_token_prob {
            min_token_prob = seg_min_prob;
        }
        timed_segments.push(WhisperTimedSegment {
            start_ms: seg_start_ms,
            end_ms: seg_end_ms,
            text: cleaned_owned.clone(),
        });
        parts.push(cleaned_owned);
    }

    let joined = parts.join(" ");
    let clip_high_conf = !parts.is_empty() && all_high_conf_clean_speech;
    let deduped = dedup_whisper_repetitions_for_confidence(&joined, clip_high_conf);
    timed_segments = sanitize_timed_segments_generic_with_conf(
        timed_segments,
        &joined,
        &deduped,
        clip_high_conf,
        |s| &mut s.text,
    );

    let avg_prob = if token_prob_count > 0 && !deduped.is_empty() {
        Some((token_prob_sum / token_prob_count as f64) as f32)
    } else {
        None
    };
    let min_prob = if token_prob_count > 0 && !deduped.is_empty() && min_token_prob.is_finite() {
        Some(min_token_prob)
    } else {
        None
    };

    Ok(WhisperPassOutput {
        text: deduped,
        segments: timed_segments,
        avg_prob,
        min_prob,
        lazy_vad_ms,
    })
}

#[cfg(test)]
fn sanitize_timed_segments_for_repetitions(
    segments: Vec<WhisperTimedSegment>,
    joined: &str,
    deduped: &str,
) -> Vec<WhisperTimedSegment> {
    sanitize_timed_segments_generic_with_conf(segments, joined, deduped, false, |s| &mut s.text)
}

/// Runs neural Silero VAD on CPU before loading or locking Whisper Metal GPU.
/// Returns `(has_speech, vad_analysis, vad_ms)`.
fn check_silero_vad_speech(pcm: &[f32]) -> (bool, Option<crate::silero_vad::SileroVadAnalysis>, f64) {
    let vad_t0 = Instant::now();
    let vad_analysis = crate::silero_vad::analyze_speech(pcm);
    let vad_ms = vad_t0.elapsed().as_secs_f64() * 1000.0;
    if let Some(ref vad) = vad_analysis {
        if !vad.has_speech(crate::silero_vad::DEFAULT_SILERO_SPEECH_THRESHOLD, 2) {
            tracing::debug!(
                max_vad_prob = vad.max_prob,
                vad_ms = format_args!("{:.1}", vad.inference_ms),
                samples = pcm.len(),
                "Silero VAD skipped non-speech audio before Whisper"
            );
            return (false, vad_analysis, vad_ms);
        }
    }
    (true, vad_analysis, vad_ms)
}

#[allow(clippy::too_many_arguments)]
fn run_whisper_inference_inner(
    engine: &CachedWhisperEngine,
    pcm: &[f32],
    lang_cfg: &str,
    prompt_owned: Option<&str>,
    streaming_mode: bool,
    beam_size: u8,
    abort_flag: Option<&AtomicBool>,
    precomputed_vad: Option<&crate::silero_vad::SileroVadAnalysis>,
    pre_vad_ms: f64,
) -> Result<WhisperInferenceOutput> {
    let t0 = Instant::now();
    let _qos = crate::qos::InteractiveQosGuard::enter();
    if SHUTTING_DOWN.load(Ordering::SeqCst)
        || abort_flag
            .map(|f| f.load(Ordering::Relaxed))
            .unwrap_or(false)
    {
        return Ok(WhisperInferenceOutput {
            text: String::new(),
            segments: Vec::new(),
            elapsed_ms: 0.0,
            vad_ms: pre_vad_ms,
            lock_wait_ms: 0.0,
            decode_ms: 0.0,
            avg_prob: None,
            min_prob: None,
        });
    }

    let vad_ms = pre_vad_ms;
    let vad_analysis = precomputed_vad;

    let lock_t0 = Instant::now();
    let mut state = engine.state.lock();
    let lock_wait_ms = lock_t0.elapsed().as_secs_f64() * 1000.0;
    engine.touch();
    if SHUTTING_DOWN.load(Ordering::SeqCst)
        || abort_flag
            .map(|f| f.load(Ordering::Relaxed))
            .unwrap_or(false)
    {
        return Ok(WhisperInferenceOutput {
            text: String::new(),
            segments: Vec::new(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            vad_ms,
            lock_wait_ms,
            decode_ms: 0.0,
            avg_prob: None,
            min_prob: None,
        });
    }

    let decode_t0 = Instant::now();
    let final_pass = run_whisper_pass_locked(
        engine,
        &mut state,
        pcm,
        lang_cfg,
        prompt_owned,
        streaming_mode,
        beam_size,
        abort_flag,
        vad_analysis,
    )?;
    let pass_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
    let total_vad_ms = vad_ms + final_pass.lazy_vad_ms;
    let decode_ms = (pass_ms - final_pass.lazy_vad_ms).max(0.0);
    engine.touch();

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(WhisperInferenceOutput {
        text: final_pass.text,
        segments: final_pass.segments,
        elapsed_ms,
        vad_ms: total_vad_ms,
        lock_wait_ms,
        decode_ms,
        avg_prob: final_pass.avg_prob,
        min_prob: final_pass.min_prob,
    })
}

/// Full-featured low-latency direct-PCM transcription with explicit `WhisperTranscribeOptions`
/// (allowing pre-VAD'd live streaming passes to skip redundant full-window Silero CPU rescans and
/// mid-utterance pause-polish to override beam size without changing explicit stop finalization).
pub async fn transcribe_embedded_whisper_pcm_configured<F>(
    config: &SttConfig,
    pcm_16k: Vec<f32>,
    initial_prompt: Option<&str>,
    options: WhisperTranscribeOptions,
    abort_flag: Option<Arc<AtomicBool>>,
    on_download_progress: F,
) -> Result<WhisperTranscriptionResult>
where
    F: FnMut(DownloadProgress) + Send,
{
    let call_started_at = Instant::now();
    let audio_secs = pcm_16k.len() as f64 / 16_000.0;
    let use_streaming_model = options.use_streaming_model;
    let streaming_mode = options.streaming_mode;
    // Resolve target path purely in memory (zero filesystem syscalls on hot streaming paths).
    let (model_path, model_id) = if use_streaming_model {
        resolve_streaming_whisper_model_path_only(config)
    } else {
        resolve_whisper_model_path_only(config)
    };

    // Fast-path skip on empty audio or canceled pass before touching disk or model locks.
    if pcm_16k.is_empty()
        || abort_flag
            .as_deref()
            .map(|f| f.load(Ordering::Relaxed))
            .unwrap_or(false)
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

    let prefer_streaming_fallback = use_streaming_model || streaming_mode;
    let mut model_id = model_id;

    let model_path = if crate::parakeet::is_parakeet_model_id(&model_id) {
        if crate::parakeet::is_parakeet_cached() || crate::parakeet::is_parakeet_downloaded() {
            let hotwords = dictation_core::extract_context_bias_terms(
                initial_prompt,
                &config.custom_vocabulary,
                dictation_core::DEFAULT_MAX_BIAS_TERMS,
            );
            return crate::parakeet::transcribe_parakeet_pcm_with_hotwords(
                pcm_16k,
                hotwords,
                abort_flag,
                on_download_progress,
            )
            .await;
        }
        // Parakeet isn't on disk yet (e.g. silent background upgrade in flight or offline).
        // If another compatible local model is already cached on disk, serve speech immediately
        // instead of stalling dictation on a 616 MB download or failing offline.
        if let Some(DownloadedFallbackModel::Whisper {
            path: fallback_path,
            model_id: fallback_id,
        }) = find_downloaded_fallback_model(
            &model_id,
            prefer_streaming_fallback,
            &config.language,
        ) {
            tracing::info!(
                target_model = %model_id,
                fallback_model = %fallback_id,
                "target STT model not yet downloaded; serving immediately via cached fallback model"
            );
            model_id = fallback_id;
            fallback_path
        } else {
            let hotwords = dictation_core::extract_context_bias_terms(
                initial_prompt,
                &config.custom_vocabulary,
                dictation_core::DEFAULT_MAX_BIAS_TERMS,
            );
            return crate::parakeet::transcribe_parakeet_pcm_with_hotwords(
                pcm_16k,
                hotwords,
                abort_flag,
                on_download_progress,
            )
            .await;
        }
    } else if is_engine_cached(&model_path) {
        // Fast path: when the Metal/GGML engine is already hot in CONTEXT_CACHE, skip all
        // blocking filesystem validation syscalls on the async Tokio runtime.
        model_path
    } else {
        let (resolved_path, needs_download, resolved_id) = if use_streaming_model {
            resolve_streaming_whisper_model_target(config)
        } else {
            resolve_whisper_model_target(config)
        };
        if needs_download {
            match find_downloaded_fallback_model(
                &resolved_id,
                prefer_streaming_fallback,
                &config.language,
            ) {
                Some(DownloadedFallbackModel::Parakeet) => {
                    tracing::info!(
                        target_model = %resolved_id,
                        fallback_model = crate::parakeet::PARAKEET_TDT_V2_MODEL_ID,
                        "target Whisper model not yet downloaded; serving immediately via cached Parakeet model"
                    );
                    let hotwords = dictation_core::extract_context_bias_terms(
                        initial_prompt,
                        &config.custom_vocabulary,
                        dictation_core::DEFAULT_MAX_BIAS_TERMS,
                    );
                    return crate::parakeet::transcribe_parakeet_pcm_with_hotwords(
                        pcm_16k,
                        hotwords,
                        abort_flag,
                        on_download_progress,
                    )
                    .await;
                }
                Some(DownloadedFallbackModel::Whisper {
                    path: fallback_path,
                    model_id: fallback_id,
                }) => {
                    tracing::info!(
                        target_model = %resolved_id,
                        fallback_model = %fallback_id,
                        "target Whisper model not yet downloaded; serving immediately via cached fallback model"
                    );
                    model_id = fallback_id;
                    fallback_path
                }
                None => {
                    download_whisper_model(&resolved_id, on_download_progress).await?;
                    resolved_path
                }
            }
        } else if !is_valid_model_file(&resolved_path) {
            return Err(anyhow!(
                "Custom Whisper model not found at {}. Clear the custom path in Settings -> Voice to auto-download a built-in model.",
                resolved_path.display()
            ));
        } else {
            resolved_path
        }
    };

    let lang_cfg = config.language.clone();
    let beam_size = if streaming_mode {
        1
    } else {
        options
            .beam_size_override
            .unwrap_or(config.final_pass_beam_size)
            .clamp(1, 5)
    };
    let use_eager_vad = !options.skip_eager_vad;
    let prompt_owned = initial_prompt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let chars: Vec<char> = s.chars().collect();
            if chars.len() > 200 {
                chars[chars.len() - 200..].iter().collect::<String>()
            } else {
                s.to_string()
            }
        });

    // Fast-path skip when the entire buffer is pure digital silence / electronics noise floor
    // (peak < -38 dBFS AND rms < -48 dBFS — >10x quieter than whispered MacBook mic speech).
    // Prevents Whisper from burning ~800ms on GPU only to hallucinate "Thank you." on opening silence.
    let (mut peak, mut sum_sq) = (0.0f32, 0.0f64);
    for &s in &pcm_16k {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += (s as f64) * (s as f64);
    }
    let rms = if pcm_16k.is_empty() {
        0.0
    } else {
        (sum_sq / pcm_16k.len() as f64).sqrt() as f32
    };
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

    let enqueued_at = Instant::now();
    let abort_flag_for_log = abort_flag.clone();
    let (out, queue_ms, model_load_ms) = tokio::task::spawn_blocking(move || {
        let _qos = crate::qos::InteractiveQosGuard::enter();
        let queue_ms = enqueued_at.elapsed().as_secs_f64() * 1000.0;
        if SHUTTING_DOWN.load(Ordering::SeqCst)
            || abort_flag
                .as_deref()
                .map(|f| f.load(Ordering::Relaxed))
                .unwrap_or(false)
        {
            return Ok::<_, anyhow::Error>((
                WhisperInferenceOutput {
                    text: String::new(),
                    segments: Vec::new(),
                    elapsed_ms: 0.0,
                    vad_ms: 0.0,
                    lock_wait_ms: 0.0,
                    decode_ms: 0.0,
                    avg_prob: None,
                    min_prob: None,
                },
                queue_ms,
                0.0,
            ));
        }
        // Run Silero VAD BEFORE acquiring/cloning an `Arc<CachedWhisperEngine>` so non-speech
        // skips model load & avoids holding an engine handle across CPU VAD work.
        let (pre_vad, pre_vad_ms) = if use_eager_vad {
            let (has_speech, vad, vad_ms) = check_silero_vad_speech(&pcm_16k);
            if !has_speech {
                return Ok::<_, anyhow::Error>((
                    WhisperInferenceOutput {
                        text: String::new(),
                        segments: Vec::new(),
                        elapsed_ms: vad_ms,
                        vad_ms,
                        lock_wait_ms: 0.0,
                        decode_ms: 0.0,
                        avg_prob: None,
                        min_prob: None,
                    },
                    queue_ms,
                    0.0,
                ));
            }
            (vad, vad_ms)
        } else {
            (None, 0.0)
        };
        let load_t0 = Instant::now();
        let engine = load_or_get_engine(&model_path)?;
        let model_load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;
        let out = run_whisper_inference_inner(
            &engine,
            &pcm_16k,
            &lang_cfg,
            prompt_owned.as_deref(),
            streaming_mode,
            beam_size,
            abort_flag.as_deref(),
            pre_vad.as_ref(),
            pre_vad_ms,
        )?;
        Ok::<_, anyhow::Error>((out, queue_ms, model_load_ms))
    })
    .await
    .map_err(|e| anyhow!("Whisper transcription task panicked: {e}"))??;

    let total_ms = call_started_at.elapsed().as_secs_f64() * 1000.0;
    let timings = WhisperStageTimings {
        queue_ms: round_ms_1(queue_ms),
        model_load_ms: round_ms_1(model_load_ms),
        vad_ms: round_ms_1(out.vad_ms),
        lock_wait_ms: round_ms_1(out.lock_wait_ms),
        decode_ms: round_ms_1(out.decode_ms),
        total_ms: round_ms_1(total_ms),
    };
    if timings.total_ms >= SLOW_WHISPER_PASS_THRESHOLD_MS {
        let aborted = abort_flag_for_log
            .as_deref()
            .is_some_and(|f| f.load(Ordering::Relaxed));
        tracing::warn!(
            model = %model_id,
            streaming_mode,
            beam_size,
            skip_eager_vad = options.skip_eager_vad,
            audio_secs = format_args!("{audio_secs:.2}"),
            total_ms = timings.total_ms,
            dominant_stage = timings.dominant_stage(),
            queue_ms = timings.queue_ms,
            model_load_ms = timings.model_load_ms,
            vad_ms = timings.vad_ms,
            lock_wait_ms = timings.lock_wait_ms,
            decode_ms = timings.decode_ms,
            aborted,
            "slow Whisper transcription pass (>1s)"
        );
    }

    Ok(WhisperTranscriptionResult {
        text: out.text,
        segments: out.segments,
        inference_ms: out.elapsed_ms,
        timings,
        model_id,
        avg_token_prob: out.avg_prob,
        min_token_prob: out.min_prob,
    })
}

/// Full-featured low-latency direct-PCM transcription returning transcript, latency, model ID,
/// and per-token confidence statistics (`avg_token_prob`, `min_token_prob`).
pub async fn transcribe_embedded_whisper_pcm_detailed<F>(
    config: &SttConfig,
    pcm_16k: Vec<f32>,
    initial_prompt: Option<&str>,
    use_streaming_model: bool,
    streaming_mode: bool,
    abort_flag: Option<Arc<AtomicBool>>,
    on_download_progress: F,
) -> Result<WhisperTranscriptionResult>
where
    F: FnMut(DownloadProgress) + Send,
{
    transcribe_embedded_whisper_pcm_configured(
        config,
        pcm_16k,
        initial_prompt,
        WhisperTranscribeOptions {
            use_streaming_model,
            streaming_mode,
            beam_size_override: None,
            skip_eager_vad: false,
        },
        abort_flag,
        on_download_progress,
    )
    .await
}

/// Full-featured low-latency direct-PCM transcription supporting Dual-Model selection,
/// rolling `initial_prompt` context, streaming flags, and instant mid-pass cancellation via `abort_flag`.
/// Returns `(transcript, inference_ms, model_id_used)`.
pub async fn transcribe_embedded_whisper_pcm_with_options<F>(
    config: &SttConfig,
    pcm_16k: Vec<f32>,
    initial_prompt: Option<&str>,
    use_streaming_model: bool,
    streaming_mode: bool,
    abort_flag: Option<Arc<AtomicBool>>,
    on_download_progress: F,
) -> Result<(String, f64, String)>
where
    F: FnMut(DownloadProgress) + Send,
{
    let res = transcribe_embedded_whisper_pcm_detailed(
        config,
        pcm_16k,
        initial_prompt,
        use_streaming_model,
        streaming_mode,
        abort_flag,
        on_download_progress,
    )
    .await?;
    Ok((res.text, res.inference_ms, res.model_id))
}

/// Transcribe 16kHz PCM WAV audio with optional rolling `initial_prompt` context so
/// consecutive call chunks preserve technical terms, names, and sentence continuity.
pub async fn transcribe_embedded_whisper_with_prompt<F>(
    config: &SttConfig,
    wav_bytes: &[u8],
    initial_prompt: Option<&str>,
    on_download_progress: F,
) -> Result<String>
where
    F: FnMut(DownloadProgress) + Send,
{
    let (model_path_only, model_id_only) = resolve_whisper_model_path_only(config);
    if crate::parakeet::is_parakeet_model_id(&model_id_only) {
        let wav_owned = wav_bytes.to_vec();
        let pcm = tokio::task::spawn_blocking(move || decode_wav_to_f32_mono_16k(&wav_owned))
            .await
            .map_err(|e| anyhow!("Parakeet WAV decode task panicked: {e}"))??;
        let hotwords = dictation_core::extract_context_bias_terms(
            initial_prompt,
            &config.custom_vocabulary,
            dictation_core::DEFAULT_MAX_BIAS_TERMS,
        );
        let res = crate::parakeet::transcribe_parakeet_pcm_with_hotwords(
            pcm,
            hotwords,
            None,
            on_download_progress,
        )
        .await?;
        return Ok(res.text);
    }
    let model_path = if is_engine_cached(&model_path_only) {
        model_path_only
    } else {
        let (resolved_path, needs_download, resolved_id) = resolve_whisper_model_target(config);
        if needs_download {
            download_whisper_model(&resolved_id, on_download_progress).await?;
        } else if !is_valid_model_file(&resolved_path) {
            return Err(anyhow!(
                "Custom Whisper model not found at {}. Clear the custom path in Settings -> Voice to auto-download a built-in model.",
                resolved_path.display()
            ));
        }
        resolved_path
    };

    let wav_owned = wav_bytes.to_vec();
    let lang_cfg = config.language.clone();
    let beam_size = config.final_pass_beam_size.clamp(1, 5);
    let prompt_owned = initial_prompt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            // Keep only the last ~200 chars so Whisper stays well within its prompt token budget.
            let chars: Vec<char> = s.chars().collect();
            if chars.len() > 200 {
                chars[chars.len() - 200..].iter().collect::<String>()
            } else {
                s.to_string()
            }
        });

    tokio::task::spawn_blocking(move || {
        let pcm = decode_wav_to_f32_mono_16k(&wav_owned)?;
        if pcm.is_empty() {
            return Ok(String::new());
        }
        let (mut peak, mut sum_sq) = (0.0f32, 0.0f64);
        for &s in &pcm {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
            sum_sq += (s as f64) * (s as f64);
        }
        let rms = (sum_sq / pcm.len() as f64).sqrt() as f32;
        if peak < 0.012 && rms < 0.004 {
            return Ok(String::new());
        }
        let (has_speech, pre_vad, pre_vad_ms) = check_silero_vad_speech(&pcm);
        if !has_speech {
            return Ok(String::new());
        }
        let engine = load_or_get_engine(&model_path)?;
        let out = run_whisper_inference_inner(
            &engine,
            &pcm,
            &lang_cfg,
            prompt_owned.as_deref(),
            false,
            beam_size,
            None,
            pre_vad.as_ref(),
            pre_vad_ms,
        )?;
        Ok(out.text)
    })
    .await
    .map_err(|e| anyhow!("Whisper transcription task panicked: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use dictation_core::hallucination::{
        dedup_whisper_repetitions, should_drop_decode_loop_segment,
    };

    #[test]
    fn find_looping_next_tokens_breaks_runaway_cycles_without_hurting_short_repeats() {
        // 6 consecutive identical tokens (e.g. "hello" x6): untouched.
        let (sup, n) = find_looping_next_tokens(&[10, 20, 42, 42, 42, 42, 42, 42]);
        assert_eq!(n, 0, "6 repeats must not be suppressed: {:?}", &sup[..n]);

        // 7 consecutive identical tokens: suppress copy #8.
        let (sup, n) = find_looping_next_tokens(&[10, 20, 42, 42, 42, 42, 42, 42, 42]);
        assert_eq!(&sup[..n], &[42]);

        // Period-2 comma loop ([" no", ","] x7): suppresses " no" so decoder moves on cleanly.
        let mut period2 = vec![10, 20];
        for _ in 0..7 {
            period2.push(99);
            period2.push(11);
        }
        let (sup, n) = find_looping_next_tokens(&period2);
        assert_eq!(&sup[..n], &[99]);

        // Period-3 loop ([" Thank", " you", "."] x4): suppresses " Thank".
        let mut period3 = vec![5];
        for _ in 0..4 {
            period3.extend_from_slice(&[100, 101, 102]);
        }
        let (sup, n) = find_looping_next_tokens(&period3);
        assert_eq!(&sup[..n], &[100]);

        // Period-4 phrase loop x3: suppresses phrase start token.
        let mut period4 = vec![1, 2];
        for _ in 0..3 {
            period4.extend_from_slice(&[200, 201, 202, 203]);
        }
        let (sup, n) = find_looping_next_tokens(&period4);
        assert_eq!(&sup[..n], &[200]);

        // Normal speech with 2x repeated phrase ("I don't know I don't know"): untouched.
        let (_, n) = find_looping_next_tokens(&[1, 2, 3, 4, 1, 2, 3, 4]);
        assert_eq!(n, 0);
    }

    #[test]
    fn detects_repetition_hallucinations() {
        assert!(is_hallucinated_blank("Tustustustustustustustustustustu"));
        assert!(is_hallucinated_blank(
            "Brrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrr"
        ));
        assert!(is_hallucinated_blank("Shhhhhhhhhhhhhhhh"));
        assert!(is_hallucinated_blank("Bahahahahahahaha"));
        assert!(is_hallucinated_blank(
            "toss, toss, toss, toss, toss, toss, toss, toss"
        ));
        assert!(is_hallucinated_blank(
            "ahead and make a little bit of a little bit of a little bit of a little bit of"
        ));
        assert!(is_hallucinated_blank("BLEH BLEH BLEH"));
        assert_eq!(dedup_whisper_repetitions("BLEH BLEH BLEH"), "");
        assert_eq!(dedup_whisper_repetitions("Check this BLEH BLEH BLEH"), "Check this");
        assert!(is_hallucinated_blank("mmm mmm mmm"));
        assert!(is_short_noise_filler_hallucination("Oh Ugh."));
        assert!(is_short_noise_filler_hallucination("Ugh."));
        assert!(is_short_noise_filler_hallucination("Mmm."));
        assert!(!is_hallucinated_blank("test test one two three"));
        assert!(!is_hallucinated_blank("NO NO NO"));
        assert!(!is_hallucinated_blank("GO GO GO"));
        assert!(!is_hallucinated_blank("1000000"));
        assert!(!is_hallucinated_blank("bookkeeper"));
        assert!(!is_hallucinated_blank("Brrr"));
    }

    #[test]
    fn compression_ratio_and_token_rate_guard_catches_arbitrary_decode_loops() {
        // Normal English prose stays well below 2.4 compression ratio.
        let normal = "Can you check why the staging deploy timed out after we added voice lock?";
        assert!(text_compression_ratio(normal) < 1.8);
        assert!(!should_drop_decode_loop_segment(
            normal,
            16,
            3_200,
            0.05,
            Some(0.88)
        ));

        // Arbitrary novel gibberish loops (never listed in any wordlist!) are rejected by entropy.
        assert!(should_drop_decode_loop_segment(
            "zork zork zork zork zork zork zork zork zork",
            18,
            2_000,
            0.10,
            Some(0.80)
        ));
        assert!(should_drop_decode_loop_segment(
            "Brrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrr",
            25,
            1_500,
            0.10,
            Some(0.80)
        ));
        assert!(should_drop_decode_loop_segment(
            "glip glop glip glop glip glop glip glop glip glop",
            20,
            2_000,
            0.10,
            Some(0.80)
        ));

        // Physically impossible token-rate burst with shaky confidence is rejected.
        assert!(should_drop_decode_loop_segment(
            "one two three four five six",
            36,
            1_000,
            0.10,
            Some(0.58)
        ));
        // Short natural test phrase (< 24 bytes) is never dropped by compression ratio.
        assert!(!should_drop_decode_loop_segment(
            "Test. Test. Test.",
            6,
            1_500,
            0.05,
            Some(0.90)
        ));
    }

    #[test]
    fn resolves_dual_model_streaming_targets() {
        let mut cfg = SttConfig {
            model: "large-v3-turbo-q8_0".to_string(),
            language: "en-US".to_string(),
            streaming_model: None,
            ..SttConfig::default()
        };
        assert_eq!(resolve_streaming_whisper_model_target(&cfg).2, "small.en-q5_1");
        assert!(is_dual_model_active(&cfg));

        cfg.language = "auto".to_string();
        assert_eq!(resolve_streaming_whisper_model_target(&cfg).2, "small-q5_1");

        cfg.streaming_model = Some("same".to_string());
        assert_eq!(
            resolve_streaming_whisper_model_target(&cfg).2,
            "large-v3-turbo-q8_0"
        );
        assert!(!is_dual_model_active(&cfg));

        cfg.streaming_model = Some("tiny.en-q5_1".to_string());
        assert_eq!(resolve_streaming_whisper_model_target(&cfg).2, "tiny.en-q5_1");
        assert!(is_dual_model_active(&cfg));

        cfg.model = "small.en-q5_1".to_string();
        cfg.streaming_model = None;
        assert_eq!(resolve_streaming_whisper_model_target(&cfg).2, "small.en-q5_1");
        assert!(!is_dual_model_active(&cfg));

        // Legacy FP16 `base.en` still works seamlessly as a fast streaming model.
        cfg.model = "base.en".to_string();
        assert_eq!(resolve_streaming_whisper_model_target(&cfg).2, "base.en");
        assert!(!is_dual_model_active(&cfg));
    }

    #[test]
    fn normalizes_legacy_model_names() {
        assert_eq!(normalize_model_id("base.en"), "base.en");
        assert_eq!(normalize_model_id("base.en-q5_1"), "base.en-q5_1");
        assert_eq!(normalize_model_id("ggml-base.en-q5_1.bin"), "base.en-q5_1");
        assert_eq!(normalize_model_id("ggml-base.en"), "base.en");
        assert_eq!(normalize_model_id("ggml-tiny.en.bin"), "tiny.en");
        assert_eq!(normalize_model_id("ggml-tiny.en-q5_1.bin"), "tiny.en-q5_1");
        assert_eq!(normalize_model_id("small-q5_1"), "small-q5_1");
        assert_eq!(normalize_model_id("on-device"), DEFAULT_WHISPER_MODEL_ID);
        assert_eq!(normalize_model_id(""), DEFAULT_WHISPER_MODEL_ID);
    }

    #[test]
    fn normalizes_language_codes() {
        assert_eq!(normalize_whisper_language("en-US", true), Some("en".into()));
        assert_eq!(normalize_whisper_language("auto", true), None);
        assert_eq!(normalize_whisper_language("", true), None);
        assert_eq!(normalize_whisper_language("fr", false), Some("en".into()));
    }

    #[test]
    fn english_script_token_guard_blocks_foreign_scripts_and_preserves_english_tokens() {
        // Allowed: ASCII, common English loanword accents (Latin-1), smart punctuation/currency,
        // and valid byte-level BPE continuation/lead fragments for those ranges.
        for ok in [
            b" test".as_slice(),
            b"caf\xC3\xA9".as_slice(), // café
            "résumé".as_bytes(),
            "it’s — fine… €10 £5".as_bytes(),
            b"\xC3".as_slice(),     // Latin-1 lead byte
            b"\xE2\x80".as_slice(), // General punctuation prefix
            b"\x99".as_slice(),     // UTF-8 continuation byte
        ] {
            assert!(
                is_english_allowed_token_bytes(ok),
                "expected allowed token: {ok:?}"
            );
        }

        // Blocked: Polish (e.g. "Cześć"), Cyrillic, CJK, Korean, Japanese, Arabic, and raw
        // foreign UTF-8 lead-byte BPE fragments.
        for blocked in [
            "Cześć".as_bytes(),
            "ść".as_bytes(),
            "ł".as_bytes(),
            "Спасибо".as_bytes(),
            "谢谢".as_bytes(),
            "안녕".as_bytes(),
            "ありがとう".as_bytes(),
            "مرحبا".as_bytes(),
            b"\xC5".as_slice(), // Polish/Latin-Extended-A lead byte
            b"\xD0".as_slice(), // Cyrillic lead byte
            b"\xE4".as_slice(), // CJK lead byte
        ] {
            assert!(
                !is_english_allowed_token_bytes(blocked),
                "expected blocked token: {blocked:?}"
            );
        }

        // Verify the C logits callback enforces `suppressed_tokens` even at token 0 (`n_tokens == 0`).
        let mut logits = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let suppressed = [1i32, 3];
        let guard = LogitsRepetitionGuard {
            eot_id: 4,
            n_vocab: logits.len(),
            suppressed_tokens: suppressed.as_ptr(),
            suppressed_len: suppressed.len(),
        };
        unsafe {
            filter_whisper_loop_logits(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                logits.as_mut_ptr(),
                &guard as *const LogitsRepetitionGuard as *mut std::ffi::c_void,
            );
        }
        assert_eq!(logits[0], 1.0);
        assert!(logits[1].is_infinite() && logits[1].is_sign_negative());
        assert_eq!(logits[2], 3.0);
        assert!(logits[3].is_infinite() && logits[3].is_sign_negative());
        assert_eq!(logits[4], 5.0);
    }

    #[test]
    fn filters_bracketed_blank_audio() {
        assert!(is_hallucinated_blank("[BLANK_AUDIO]"));
        assert!(is_hallucinated_blank(" (silence) "));
        assert!(!is_hallucinated_blank("you"));
        assert!(!is_hallucinated_blank("Hello world"));
    }

    #[test]
    fn deduplicates_cross_segment_whisper_repetition_loops() {
        // Runaway single-word burst (>= 8x): preserves valid prefix + "?"
        assert_eq!(
            dedup_whisper_repetitions(
                "Can we display the application window in our computer HUD? HUD HUD HUD HUD HUD HUD HUD"
            ),
            "Can we display the application window in our computer HUD?"
        );

        // Exact 9-word & 17-word clause loops from competing speaker screenshot
        assert_eq!(
            dedup_whisper_repetitions(
                "I want to put the board in the room I want to put the board in the room"
            ),
            "I want to put the board in the room"
        );
        assert_eq!(
            dedup_whisper_repetitions(
                "If you put the board in the room, then you'll have to put the board in the room If you put the board in the room, then you'll have to put the board in the room"
            ),
            "If you put the board in the room, then you'll have to put the board in the room"
        );

        // Pure hallucination loops collapse to empty string
        assert_eq!(
            dedup_whisper_repetitions("Tustustustustustustustustustustu"),
            ""
        );
        assert_eq!(
            dedup_whisper_repetitions(
                "toss, toss, toss, toss, toss, toss, toss, toss, toss, toss, toss, toss"
            ),
            ""
        );

        // Natural speech with 2-7x repetitions ("Test test test...") stays untouched
        assert_eq!(
            dedup_whisper_repetitions("Test. Test. Test."),
            "Test. Test. Test."
        );
        assert_eq!(
            dedup_whisper_repetitions("Test test test test test test"),
            "Test test test test test test"
        );
        assert_eq!(
            dedup_whisper_repetitions("test test one two three"),
            "test test one two three"
        );
        assert_eq!(
            dedup_whisper_repetitions("I think that that works well"),
            "I think that that works well"
        );
    }

    #[test]
    fn filters_silence_and_merged_outro_hallucinations_while_preserving_real_speech() {
        // Standalone "Thank you." on a single mouse/keyboard click spike (high peak, 1 frame, low no_speech_prob)
        assert!(should_drop_standalone_outro_segment(
            "Thank you.",
            0.10,
            0.055,
            0.005,
            1,
            0.005,
            false
        ));
        // Standalone "Thank you." stamped over quiet trailing room noise after loud speech (>12dB quieter)
        assert!(should_drop_standalone_outro_segment(
            "Thank you.",
            0.22,
            0.028,
            0.013,
            4,
            0.060,
            false
        ));
        // Genuine spoken "Thank you." with sustained voiced frames and normal energy is preserved
        assert!(!should_drop_standalone_outro_segment(
            "Thank you.",
            0.04,
            0.140,
            0.042,
            14,
            0.042,
            false
        ));

        // Merged trailing YouTube outro inside a single Whisper segment (exact user bug log)
        assert_eq!(
            strip_trailing_hallucinated_outro("Test, test, test, test, Thanks for watching!", false),
            "Test, test, test, test"
        );
        // Merged trailing "Thank you." on a silent trailing tail (exact user bug log)
        assert_eq!(
            strip_trailing_hallucinated_outro(
                "The proof trace, when I click trace, is very slow. How can we optimize this? Thank you.",
                true
            ),
            "The proof trace, when I click trace, is very slow. How can we optimize this?"
        );
        // Genuine spoken "How can we optimize this? Thank you." (active speech in tail) is preserved
        assert_eq!(
            strip_trailing_hallucinated_outro("How can we optimize this? Thank you.", false),
            "How can we optimize this? Thank you."
        );
    }

    #[tokio::test]
    #[ignore = "requires local Whisper models on disk and HUD_BENCH_WAV env var"]
    async fn verifies_dual_model_latency_and_abort() {
        let wav_path = std::env::var("HUD_BENCH_WAV").expect("set HUD_BENCH_WAV");
        let wav_bytes = std::fs::read(&wav_path).expect("read wav");
        let pcm_full = decode_wav_to_f32_mono_16k(&wav_bytes).expect("decode wav");
        let pcm_short = pcm_full[..pcm_full.len().min(24_000)].to_vec();

        let cfg = SttConfig {
            model: "large-v3-turbo-q5_0".to_string(),
            language: "en-US".to_string(),
            streaming_model: None, // Auto Dual-Model -> base.en live + large-v3-turbo final
            ..SttConfig::default()
        };

        assert!(is_dual_model_active(&cfg));
        prewarm_whisper_model(&cfg).expect("prewarm both models");

        // Warmup streaming pass
        let _ = transcribe_embedded_whisper_pcm_with_options(
            &cfg,
            pcm_short.clone(),
            None,
            true,
            true,
            None,
            |_| {},
        )
        .await
        .expect("warmup stream");

        // Streaming pass on 1.5s partial
        let (t1, ms1, m1) = transcribe_embedded_whisper_pcm_with_options(
            &cfg,
            pcm_short,
            None,
            true,
            true,
            None,
            |_| {},
        )
        .await
        .expect("short stream");
        println!("[Dual-Model STREAM 1.5s] model={m1} {ms1:.1}ms | \"{t1}\"");
        assert_eq!(m1, "base.en");

        // Streaming pass on 3.75s full
        let (t2, ms2, m2) = transcribe_embedded_whisper_pcm_with_options(
            &cfg,
            pcm_full.clone(),
            None,
            true,
            true,
            None,
            |_| {},
        )
        .await
        .expect("full stream");
        println!("[Dual-Model STREAM 3.75s] model={m2} {ms2:.1}ms | \"{t2}\"");
        assert_eq!(m2, "base.en");

        // Finalized pass on 3.75s full (primary high-accuracy model)
        let (tf, msf, mf) = transcribe_embedded_whisper_pcm_with_options(
            &cfg,
            pcm_full.clone(),
            None,
            false,
            false,
            None,
            |_| {},
        )
        .await
        .expect("final pass");
        println!("[Dual-Model FINAL  3.75s] model={mf} {msf:.1}ms | \"{tf}\"");
        assert_eq!(mf, "large-v3-turbo-q5_0");

        // Follow-up streaming pass (must still be hot in cache — zero reload!)
        let (t3, ms3, m3) = transcribe_embedded_whisper_pcm_with_options(
            &cfg,
            pcm_full.clone(),
            None,
            true,
            true,
            None,
            |_| {},
        )
        .await
        .expect("post-final stream");
        println!("[Dual-Model STREAM-AFTER-FINAL 3.75s] model={m3} {ms3:.1}ms | \"{t3}\"");
        assert_eq!(m3, "base.en");
        assert!(ms3 < 150.0, "expected hot cached base.en pass, got {ms3:.1}ms");

        // Pre-aborted pass returns empty cleanly
        let abort = Arc::new(AtomicBool::new(true));
        let (ta, msa, _) = transcribe_embedded_whisper_pcm_with_options(
            &cfg,
            pcm_full,
            None,
            true,
            true,
            Some(abort),
            |_| {},
        )
        .await
        .expect("aborted pass");
        println!("[Dual-Model ABORTED] {msa:.2}ms | \"{ta}\"");
        assert!(ta.is_empty());

        clear_whisper_cache();
    }

    #[test]
    #[ignore = "profiles Whisper Metal encode/decode/mel timings on local cached models"]
    fn profile_whisper_m4_max_latency() {
        let fixtures = dirs::cache_dir()
            .unwrap()
            .join(shared_types::brand::APP_SLUG)
            .join("test-fixtures");
        let wav_path = fixtures.join("librispeech_0.wav");
        let wav_bytes = std::fs::read(&wav_path).expect("read librispeech_0.wav");
        let pcm_6s = decode_wav_to_f32_mono_16k(&wav_bytes).expect("decode wav");
        let pcm_2s = pcm_6s[..32_000.min(pcm_6s.len())].to_vec();

        let models = [
            ("large-v3-turbo", "ggml-large-v3-turbo.bin"),
            ("small.en", "ggml-small.en.bin"),
            ("small.en-q5_1", "ggml-small.en-q5_1.bin"),
            ("base.en", "ggml-base.en.bin"),
        ];

        for (name, file) in models {
            let path = whisper_models_dir().join(file);
            if !path.exists() {
                continue;
            }
            for flash_attn in [true, false] {
                let mut cparams = WhisperContextParameters::default();
                cparams.use_gpu(true);
                cparams.flash_attn(flash_attn);
                let ctx = WhisperContext::new_with_params(&path, cparams).expect("load model");
                let mut state = ctx.create_state().expect("create state");

                // Warmup
                let mut wp = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
                wp.set_n_threads(8);
                wp.set_language(Some("en"));
                wp.set_temperature(0.0);
                wp.set_temperature_inc(0.0);
                wp.set_no_context(true);
                wp.set_print_special(false);
                wp.set_print_progress(false);
                wp.set_print_realtime(false);
                wp.set_print_timestamps(false);
                let _ = state.full(wp, &pcm_2s);

                for (label, clip) in [("2s", &pcm_2s), ("6s", &pcm_6s)] {
                    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
                    params.set_n_threads(8);
                    params.set_language(Some("en"));
                    params.set_temperature(0.0);
                    params.set_temperature_inc(0.0);
                    params.set_no_context(true);
                    params.set_max_tokens(256);
                    params.set_print_special(false);
                    params.set_print_progress(false);
                    params.set_print_realtime(false);
                    params.set_print_timestamps(false);
                    let t0 = Instant::now();
                    state.full(params, clip).expect("full");
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let text: String = state
                        .as_iter()
                        .filter_map(|s| s.to_str_lossy().ok().map(|v| v.trim().to_string()))
                        .collect::<Vec<_>>()
                        .join(" ");
                    println!(
                        "[PROFILE] model={name:20} flash_attn={flash_attn:<5} clip={label} | {ms:6.1}ms | {text:?}"
                    );
                }
                ctx.print_timings();
            }
        }
    }

    #[test]
    #[ignore = "benchmarks Whisper Metal decode under idle vs 16-core CPU contention across n_threads & macOS QoS"]
    fn profile_whisper_cpu_contention_threads_and_qos() {
        let wav_path = dirs::cache_dir()
            .unwrap()
            .join(shared_types::brand::APP_SLUG)
            .join("test-fixtures/librispeech_0.wav");
        let wav_bytes = std::fs::read(&wav_path).expect("read librispeech_0.wav");
        let pcm_full = decode_wav_to_f32_mono_16k(&wav_bytes).expect("decode wav");
        let pcm_11s = pcm_full
            .iter()
            .copied()
            .cycle()
            .take(176_000)
            .collect::<Vec<_>>();
        let pcm_7s = pcm_full
            .iter()
            .copied()
            .cycle()
            .take(112_000)
            .collect::<Vec<_>>();

        let models = [
            ("small.en-q5_1", "ggml-small.en-q5_1.bin", &pcm_11s),
            ("large-v3-turbo-q8_0", "ggml-large-v3-turbo-q8_0.bin", &pcm_7s),
        ];

        for (name, file, clip) in models {
            let path = whisper_models_dir().join(file);
            if !path.exists() {
                continue;
            }
            let mut cparams = WhisperContextParameters::default();
            cparams.use_gpu(true);
            cparams.flash_attn(true);
            let ctx = WhisperContext::new_with_params(&path, cparams).expect("load model");
            let mut state = ctx.create_state().expect("create state");

            // Warmup
            let mut wp = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
            wp.set_n_threads(4);
            wp.set_language(Some("en"));
            wp.set_temperature(0.0);
            wp.set_temperature_inc(0.0);
            wp.set_no_context(true);
            wp.set_print_special(false);
            wp.set_print_progress(false);
            wp.set_print_realtime(false);
            wp.set_print_timestamps(false);
            let _ = state.full(wp, &clip[..32_000.min(clip.len())]);

            for load_mode in ["idle", "cpu_load_16"] {
                let stop = Arc::new(AtomicBool::new(false));
                let mut hogs = Vec::new();
                if load_mode == "cpu_load_16" {
                    for _ in 0..16 {
                        let s = stop.clone();
                        hogs.push(std::thread::spawn(move || {
                            let mut acc: u64 = 1;
                            while !s.load(Ordering::Relaxed) {
                                acc = acc.wrapping_mul(6364136223846793005).wrapping_add(1);
                                std::hint::black_box(acc);
                            }
                        }));
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }

                for (use_qos, n_threads) in [
                    (false, 4),
                    (true, 4),
                    (true, 2),
                    (true, 1),
                    (false, 1),
                ] {
                    let _qos_guard = if use_qos {
                        Some(crate::qos::InteractiveQosGuard::enter())
                    } else {
                        None
                    };
                    let mut times = Vec::new();
                    for _ in 0..3 {
                        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
                        params.set_n_threads(n_threads);
                        params.set_language(Some("en"));
                        params.set_temperature(0.0);
                        params.set_temperature_inc(0.0);
                        params.set_no_context(true);
                        params.set_print_special(false);
                        params.set_print_progress(false);
                        params.set_print_realtime(false);
                        params.set_print_timestamps(false);
                        let t0 = Instant::now();
                        state.full(params, clip).expect("full");
                        times.push(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    times.sort_by(|a, b| a.total_cmp(b));
                    println!(
                        "[CONTENTION] model={name:20} load={load_mode:11} qos={use_qos:<5} n_threads={n_threads} | med={:6.1}ms all={:?}",
                        times[1],
                        times.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>()
                    );
                }

                stop.store(true, Ordering::Relaxed);
                for h in hogs {
                    let _ = h.join();
                }
            }
        }
    }

    #[test]
    fn filters_music_symbols_and_low_confidence_prompt_hallucinations() {
        assert!(is_hallucinated_blank("♪"));
        assert!(is_hallucinated_blank("♫ ♪"));
        assert!(is_hallucinated_blank("..."));
        assert!(!is_hallucinated_blank("ok"));

        // Prompt-primed hallucination over keyboard/click noise (avg_prob=0.20..0.28)
        assert!(should_drop_low_confidence_hallucination(0.203, 7, 0.25));
        assert!(should_drop_low_confidence_hallucination(0.280, 9, 0.10));
        // Uncertain short guess when no_speech_prob is elevated
        assert!(should_drop_low_confidence_hallucination(0.391, 1, 0.52));

        // Real speech (including quiet/accented speech) must pass cleanly
        assert!(!should_drop_low_confidence_hallucination(0.852, 16, 0.05));
        assert!(!should_drop_low_confidence_hallucination(0.550, 4, 0.20));
        assert!(!should_drop_low_confidence_hallucination(0.420, 1, 0.15));
    }

    #[test]
    fn sanitize_timed_segments_collapses_cross_segment_repetition_loops() {
        let segs = vec![
            WhisperTimedSegment {
                start_ms: 0,
                end_ms: 1000,
                text: "We should ship on Friday.".into(),
            },
            WhisperTimedSegment {
                start_ms: 1000,
                end_ms: 2000,
                text: "Thanks for watching.".into(),
            },
            WhisperTimedSegment {
                start_ms: 2000,
                end_ms: 3000,
                text: "Thanks for watching.".into(),
            },
            WhisperTimedSegment {
                start_ms: 3000,
                end_ms: 4000,
                text: "Thanks for watching.".into(),
            },
        ];
        let joined = segs.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ");
        let deduped = dedup_whisper_repetitions(&joined);
        let cleaned = sanitize_timed_segments_for_repetitions(segs, &joined, &deduped);
        assert!(
            cleaned.len() <= 2,
            "duplicate repeated segments must not leak through, got {cleaned:?}"
        );
    }

    #[test]
    fn streaming_max_tokens_scales_with_audio_duration_and_clamps() {
        assert_eq!(streaming_max_tokens_for_samples(0), 48);
        assert_eq!(streaming_max_tokens_for_samples(16_000), 48);
        assert_eq!(streaming_max_tokens_for_samples(16_000 * 4), 64);
        assert_eq!(streaming_max_tokens_for_samples(16_000 * 10), 124);
        assert_eq!(streaming_max_tokens_for_samples(16_000 * 16), 184);
        assert_eq!(streaming_max_tokens_for_samples(16_000 * 30), 224);
    }

    #[test]
    fn is_primary_whisper_model_cached_returns_false_when_not_loaded() {
        let cfg = SttConfig {
            model: "nonexistent-test-model-id".to_string(),
            ..Default::default()
        };
        assert!(!is_primary_whisper_model_cached(&cfg));
    }

    #[test]
    fn whisper_stage_timings_classifies_dominant_stage() {
        let decode_heavy = WhisperStageTimings {
            queue_ms: 1.2,
            model_load_ms: 0.1,
            vad_ms: 0.0,
            lock_wait_ms: 4.0,
            decode_ms: 1420.5,
            total_ms: 1426.0,
        };
        assert_eq!(decode_heavy.dominant_stage(), "whisper_decode");

        let cold_load = WhisperStageTimings {
            queue_ms: 2.0,
            model_load_ms: 1850.0,
            vad_ms: 12.0,
            lock_wait_ms: 0.1,
            decode_ms: 190.0,
            total_ms: 2054.1,
        };
        assert_eq!(cold_load.dominant_stage(), "model_load");

        let contended = WhisperStageTimings {
            queue_ms: 1.0,
            model_load_ms: 0.1,
            vad_ms: 5.0,
            lock_wait_ms: 1120.0,
            decode_ms: 140.0,
            total_ms: 1266.1,
        };
        assert_eq!(contended.dominant_stage(), "whisper_lock_wait");

        let queued = WhisperStageTimings {
            queue_ms: 1050.0,
            model_load_ms: 0.1,
            vad_ms: 0.0,
            lock_wait_ms: 0.1,
            decode_ms: 110.0,
            total_ms: 1160.2,
        };
        assert_eq!(queued.dominant_stage(), "spawn_blocking_queue");

        let zero = WhisperStageTimings::default();
        assert_eq!(zero.dominant_stage(), "whisper_other");
    }

    #[test]
    fn whisper_catalog_pins_immutable_commit_and_valid_sha256_digests() {
        assert!(!HF_MODEL_BASE_URL.contains("/resolve/main"));
        for entry in MODEL_CATALOG {
            assert_eq!(
                entry.sha256.len(),
                64,
                "invalid sha256 length for {}",
                entry.id
            );
            assert!(
                entry.sha256.chars().all(|c| c.is_ascii_hexdigit()),
                "non-hex sha256 for {}",
                entry.id
            );
        }

        let mut h = Sha256::new();
        h.update(b"hello-model");
        let digest = finalize_sha256_hex(h);
        assert!(verify_sha256_digest(&digest, &digest, "test.bin").is_ok());
        assert!(verify_sha256_digest(&digest, &"0".repeat(64), "test.bin").is_err());
    }

    #[test]
    fn parakeet_model_routing_and_single_vs_dual_model_invariants() {
        use crate::parakeet::PARAKEET_TDT_V2_MODEL_ID;

        assert_eq!(DEFAULT_WHISPER_MODEL_ID, PARAKEET_TDT_V2_MODEL_ID);
        assert_eq!(
            normalize_model_id("parakeet-tdt-0.6b-v2"),
            PARAKEET_TDT_V2_MODEL_ID
        );
        assert_eq!(normalize_model_id("parakeet"), PARAKEET_TDT_V2_MODEL_ID);
        assert_eq!(normalize_model_id(""), PARAKEET_TDT_V2_MODEL_ID);
        assert_eq!(normalize_model_id("on-device"), PARAKEET_TDT_V2_MODEL_ID);
        assert!(is_fast_streaming_model_id(PARAKEET_TDT_V2_MODEL_ID));

        let listed = list_whisper_models();
        let pk_info = listed
            .iter()
            .find(|m| m.id == PARAKEET_TDT_V2_MODEL_ID)
            .expect("list_whisper_models must expose Parakeet TDT v2");
        assert!(pk_info.recommended);

        // Fresh default SttConfig must use single-model Parakeet with zero Whisper downloads.
        let mut cfg = SttConfig::default();
        assert_eq!(cfg.model, PARAKEET_TDT_V2_MODEL_ID);
        assert!(
            !is_dual_model_active(&cfg),
            "Default Parakeet config must be single-model (no secondary Whisper download)"
        );
        let (primary_path, _, primary_id) = resolve_whisper_model_target(&cfg);
        let (stream_path, _, stream_id) = resolve_streaming_whisper_model_target(&cfg);
        assert_eq!(primary_id, PARAKEET_TDT_V2_MODEL_ID);
        assert_eq!(stream_id, PARAKEET_TDT_V2_MODEL_ID);
        assert_eq!(primary_path, stream_path);

        // Legacy empty / "on-device" model IDs also resolve cleanly to single-model Parakeet.
        cfg.model = "on-device".to_string();
        assert!(!is_dual_model_active(&cfg));
        assert_eq!(resolve_whisper_model_target(&cfg).2, PARAKEET_TDT_V2_MODEL_ID);

        cfg.model = PARAKEET_TDT_V2_MODEL_ID.to_string();
        cfg.streaming_model = Some("same".to_string());
        assert!(!is_dual_model_active(&cfg));

        // Explicit dual-model opt-in (Whisper live + Parakeet final) must remain supported.
        cfg.streaming_model = Some("small.en-q5_1".to_string());
        assert!(is_dual_model_active(&cfg));
        let (_, _, dual_stream_id) = resolve_streaming_whisper_model_target(&cfg);
        assert_eq!(dual_stream_id, "small.en-q5_1");
    }

    #[test]
    fn seamless_downloaded_fallback_serves_cached_model_while_upgrading_or_offline() {
        use crate::parakeet::PARAKEET_TDT_V2_MODEL_ID;
        let dir = Path::new("/tmp/test-models");

        // Cold first-run (nothing downloaded): returns None so dictation downloads the target model.
        assert_eq!(
            select_downloaded_fallback_model(
                dir,
                PARAKEET_TDT_V2_MODEL_ID,
                true,
                "en",
                false,
                |_| false
            ),
            None
        );

        // Existing English user upgrading from old Dual-Model Whisper default to Parakeet:
        // streaming passes use cached `small.en-q5_1`, final passes use cached `large-v3-turbo-q8_0`.
        let old_default_downloaded =
            |entry: &ModelCatalogEntry| matches!(entry.id, "small.en-q5_1" | "large-v3-turbo-q8_0");
        assert_eq!(
            select_downloaded_fallback_model(
                dir,
                PARAKEET_TDT_V2_MODEL_ID,
                true,
                "en",
                false,
                old_default_downloaded
            ),
            Some(DownloadedFallbackModel::Whisper {
                path: dir.join("ggml-small.en-q5_1.bin"),
                model_id: "small.en-q5_1".to_string(),
            })
        );
        assert_eq!(
            select_downloaded_fallback_model(
                dir,
                PARAKEET_TDT_V2_MODEL_ID,
                false,
                "en",
                false,
                old_default_downloaded
            ),
            Some(DownloadedFallbackModel::Whisper {
                path: dir.join("ggml-large-v3-turbo-q8_0.bin"),
                model_id: "large-v3-turbo-q8_0".to_string(),
            })
        );

        // Switching from Parakeet -> an uncached Whisper model on English reuses cached Parakeet.
        assert_eq!(
            select_downloaded_fallback_model(
                dir,
                "large-v3-turbo-q8_0",
                true,
                "en",
                true,
                |_| false
            ),
            Some(DownloadedFallbackModel::Parakeet)
        );

        // Negative guard: non-English languages NEVER fall back to English-only Parakeet or `.en` models.
        assert_eq!(
            select_downloaded_fallback_model(
                dir,
                "large-v3-turbo-q8_0",
                true,
                "es",
                true,
                |entry| entry.id == "small.en-q5_1"
            ),
            None
        );
        assert_eq!(
            select_downloaded_fallback_model(
                dir,
                "large-v3-turbo-q8_0",
                true,
                "es",
                true,
                |entry| matches!(entry.id, "small.en-q5_1" | "small-q5_1")
            ),
            Some(DownloadedFallbackModel::Whisper {
                path: dir.join("ggml-small-q5_1.bin"),
                model_id: "small-q5_1".to_string(),
            })
        );
    }
}
