use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use parking_lot::Mutex;
use shared_types::{SttConfig, WhisperModelInfo};
use tokio::io::AsyncWriteExt;
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

pub const DEFAULT_WHISPER_MODEL_ID: &str = "large-v3-turbo-q8_0";

const HF_MODEL_BASE_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";

struct ModelCatalogEntry {
    id: &'static str,
    label: &'static str,
    filename: &'static str,
    size_mb: u64,
    multilingual: bool,
    recommended: bool,
}

const MODEL_CATALOG: &[ModelCatalogEntry] = &[
    ModelCatalogEntry {
        id: "tiny.en-q5_1",
        label: "Tiny Q5 (English) — Ultra-Light (~31 MB)",
        filename: "ggml-tiny.en-q5_1.bin",
        size_mb: 31,
        multilingual: false,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "tiny.en",
        label: "Tiny FP16 (English) — Fastest",
        filename: "ggml-tiny.en.bin",
        size_mb: 75,
        multilingual: false,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "base.en-q5_1",
        label: "Base Q5 (English) — Fast & Compact (~57 MB)",
        filename: "ggml-base.en-q5_1.bin",
        size_mb: 57,
        multilingual: false,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "base.en",
        label: "Base FP16 (English)",
        filename: "ggml-base.en.bin",
        size_mb: 142,
        multilingual: false,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "small.en-q5_1",
        label: "Small Q5 (English) — Recommended Live Streaming (~181 MB)",
        filename: "ggml-small.en-q5_1.bin",
        size_mb: 181,
        multilingual: false,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "small.en",
        label: "Small FP16 (English) — Higher Accuracy",
        filename: "ggml-small.en.bin",
        size_mb: 466,
        multilingual: false,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "base-q5_1",
        label: "Base Q5 (Multilingual) — Compact (~57 MB)",
        filename: "ggml-base-q5_1.bin",
        size_mb: 57,
        multilingual: true,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "base",
        label: "Base FP16 (Multilingual)",
        filename: "ggml-base.bin",
        size_mb: 142,
        multilingual: true,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "small-q5_1",
        label: "Small Q5 (Multilingual) — Fast + Accurate (~181 MB)",
        filename: "ggml-small-q5_1.bin",
        size_mb: 181,
        multilingual: true,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "small",
        label: "Small FP16 (Multilingual)",
        filename: "ggml-small.bin",
        size_mb: 466,
        multilingual: true,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "large-v3-turbo-q5_0",
        label: "Large v3 Turbo Q5 (Multilingual) — Compact Polish (~547 MB)",
        filename: "ggml-large-v3-turbo-q5_0.bin",
        size_mb: 547,
        multilingual: true,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "large-v3-turbo-q8_0",
        label: "Large v3 Turbo Q8 (Multilingual) — Recommended Polish (~834 MB)",
        filename: "ggml-large-v3-turbo-q8_0.bin",
        size_mb: 834,
        multilingual: true,
        recommended: true,
    },
    ModelCatalogEntry {
        id: "large-v3-turbo",
        label: "Large v3 Turbo FP16 (Multilingual) — Full Precision (~1.5 GB)",
        filename: "ggml-large-v3-turbo.bin",
        size_mb: 1549,
        multilingual: true,
        recommended: false,
    },
    ModelCatalogEntry {
        id: "large-v3-q5_0",
        label: "Large v3 Full Q5 (Multilingual) — Max Quality (Slower)",
        filename: "ggml-large-v3-q5_0.bin",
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

pub use dictation_core::TimedTextSegment as WhisperTimedSegment;

#[derive(Debug, Clone)]
pub struct WhisperTranscriptionResult {
    pub text: String,
    pub segments: Vec<WhisperTimedSegment>,
    pub inference_ms: f64,
    pub model_id: String,
    pub avg_token_prob: Option<f32>,
    pub min_token_prob: Option<f32>,
}

struct WhisperPassOutput {
    text: String,
    segments: Vec<WhisperTimedSegment>,
    avg_prob: Option<f32>,
    min_prob: Option<f32>,
}

struct WhisperInferenceOutput {
    text: String,
    segments: Vec<WhisperTimedSegment>,
    elapsed_ms: f64,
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
    let Some(cache) = CONTEXT_CACHE.get() else {
        return 0;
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
    count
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
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("computer-hud")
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
        .or_else(|| MODEL_CATALOG.iter().find(|e| e.id == DEFAULT_WHISPER_MODEL_ID))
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
    MODEL_CATALOG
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
        .collect()
}

pub fn delete_whisper_model(model_id: &str) -> Result<Vec<WhisperModelInfo>> {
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

    let entry = find_catalog_entry(&config.model);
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
    let entry = find_catalog_entry(&config.model);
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

/// Download a curated Whisper GGML model from Hugging Face if it isn't already cached on disk.
pub async fn download_whisper_model<F>(model_id: &str, mut on_progress: F) -> Result<WhisperModelInfo>
where
    F: FnMut(DownloadProgress) + Send,
{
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
        let mut last_emit = Instant::now();

        loop {
            let next_chunk = tokio::time::timeout(Duration::from_secs(35), stream.next())
                .await
                .map_err(|_| anyhow!("Whisper model download stalled for >35s"))?;
            let Some(chunk) = next_chunk else {
                break;
            };
            let chunk = chunk.context("error while streaming Whisper model bytes")?;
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
    let engine = Arc::new(CachedWhisperEngine {
        model_path: model_path.to_path_buf(),
        model_size_bytes,
        last_used_ms: AtomicU64::new(monotonic_ms()),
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

fn is_gibberish_syllable_token(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    // 1. Runaway single-letter hallucination loop (e.g. "Brrrrrrrrrrrr...", "Shhhhhhh...",
    //    "Mmmmmm..."). Only alphabetic characters so numeric literals like "1000000" or
    //    punctuation/ASCII dividers ("------", "______") are never dropped.
    let mut prev_alpha: Option<char> = None;
    let mut alpha_run = 0usize;
    for ch in lower.chars() {
        if ch.is_alphabetic() {
            if prev_alpha == Some(ch) {
                alpha_run += 1;
                if alpha_run >= 6 {
                    return true;
                }
            } else {
                prev_alpha = Some(ch);
                alpha_run = 1;
            }
        } else {
            prev_alpha = None;
            alpha_run = 0;
        }
    }

    // 2. Long single-token repeating 2..=4-byte syllable loop (e.g. "Tustustustustu...",
    //    "Bahahahahahaha..."), allowing a short non-repeating onset prefix (0..=4 bytes).
    let bytes = lower.as_bytes();
    if bytes.len() >= 14 {
        for offset in 0..=4.min(bytes.len()) {
            let tail = &bytes[offset..];
            for pat_len in 2..=4 {
                if tail.len() >= pat_len * 5 {
                    let pat = &tail[..pat_len];
                    if !pat.iter().any(|b| b.is_ascii_alphabetic()) {
                        continue;
                    }
                    let repeats = tail
                        .chunks(pat_len)
                        .take_while(|chunk| *chunk == pat)
                        .count();
                    if repeats >= 5 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn normalize_rep_word(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase()
}

/// Pure non-speech vocalization / sound-effect tokens frequently hallucinated by quantized
/// Whisper models over speaker bleed, sighs, coughs, or room noise.
fn is_non_speech_vocalization_token(norm: &str) -> bool {
    matches!(
        norm,
        "bleh"
            | "ugh"
            | "uh"
            | "uhh"
            | "um"
            | "umm"
            | "hm"
            | "hmm"
            | "huh"
            | "mm"
            | "mmm"
            | "mm-hmm"
            | "mhm"
            | "ah"
            | "ahh"
            | "eh"
            | "oh"
            | "ohh"
            | "shh"
            | "shhh"
            | "pff"
            | "tsk"
            | "grr"
            | "brr"
            | "brrr"
            | "beep"
            | "boop"
            | "bark"
    )
}

fn is_repetition_hallucination(text: &str) -> bool {
    // 1. Single ultra-long garbled token with repeating 2..=4-char syllable (e.g. "Tustustustustustu...")
    for word in text.split_whitespace() {
        if is_gibberish_syllable_token(word) {
            return true;
        }
    }
    let words: Vec<String> = text
        .split_whitespace()
        .map(normalize_rep_word)
        .filter(|w| !w.is_empty())
        .collect();
    // 2. Repeated non-speech vocalization / sound-effect burst (e.g. "BLEH BLEH BLEH",
    //    "MMM MMM MMM", "BEEP BEEP BEEP") — 3+ consecutive identical non-speech tokens.
    if words.len() >= 3 {
        let mut run = 1usize;
        for pair in words.windows(2) {
            if pair[0] == pair[1] && is_non_speech_vocalization_token(&pair[0]) {
                run += 1;
                if run >= 3 {
                    return true;
                }
            } else {
                run = 1;
            }
        }
    }
    // 3. Same word repeated 8+ times in a row (e.g. runaway Whisper hallucination burst).
    //    Keep threshold >= 8 so intentional human repetitions during testing ("test" x6-7)
    //    are never truncated or discarded as blank audio.
    if words.len() >= 8 {
        let mut run = 1usize;
        for pair in words.windows(2) {
            if pair[0] == pair[1] {
                run += 1;
                if run >= 8 {
                    return true;
                }
            } else {
                run = 1;
            }
        }
    }
    // 3. Multi-word phrase (2..=6 words) repeated 3+ times consecutively
    //    (e.g. "a little bit of a little bit of a little bit of").
    for gram in 2..=6 {
        if words.len() < gram * 3 {
            continue;
        }
        let max_start = words.len() - gram * 3;
        for start in 0..=max_start {
            let pat = &words[start..start + gram];
            if pat.iter().all(|w| w == &pat[0]) {
                // Single-word repetition is governed by step 2 above.
                continue;
            }
            let mut repeats = 1usize;
            let mut pos = start + gram;
            while pos + gram <= words.len() && &words[pos..pos + gram] == pat {
                repeats += 1;
                if repeats >= 3 {
                    return true;
                }
                pos += gram;
            }
        }
    }
    false
}

/// Cleans cross-segment Whisper repetition loops while preserving any valid spoken prefix:
/// - Strips gibberish single-token syllable loops (e.g. "Tustustustustu...").
/// - Collapses single words repeated 5+ times consecutively (e.g. "HUD? HUD HUD HUD HUD HUD" -> "HUD?"),
///   leaving natural 2-4x repetitions like "Test. Test. Test." completely untouched.
///   If the entire transcript was a single-word hallucination burst (6+ repeats with nothing else),
///   returns an empty string so blank/noise loops are dropped completely.
/// - Collapses consecutive repeated multi-word clauses:
///   - 2..=3 words repeated 3+ times in a row -> single copy.
///   - 4..=24 words repeated 2+ times in a row -> single copy (catches long competing-speaker loops).
fn dedup_whisper_repetitions(text: &str) -> String {
    let raw_tokens: Vec<&str> = text
        .split_whitespace()
        .filter(|tok| !is_gibberish_syllable_token(tok))
        .collect();
    if raw_tokens.is_empty() {
        return String::new();
    }

    // If the entire transcript is an extreme runaway single repeated word (12+ times), drop as pure hallucination.
    let all_norm: Vec<String> = raw_tokens
        .iter()
        .map(|w| normalize_rep_word(w))
        .filter(|w| !w.is_empty())
        .collect();
    if all_norm.len() >= 12 && all_norm.iter().all(|w| w == &all_norm[0]) {
        return String::new();
    }

    // Pass 1: Collapse consecutive identical words repeated >= 8 times (keep first token's punctuation/casing).
    let mut tokens: Vec<&str> = Vec::with_capacity(raw_tokens.len());
    let mut i = 0usize;
    while i < raw_tokens.len() {
        let norm = normalize_rep_word(raw_tokens[i]);
        if norm.is_empty() {
            tokens.push(raw_tokens[i]);
            i += 1;
            continue;
        }
        let mut run_end = i + 1;
        while run_end < raw_tokens.len() && normalize_rep_word(raw_tokens[run_end]) == norm {
            run_end += 1;
        }
        let run_len = run_end - i;
        if run_len >= 3 && is_non_speech_vocalization_token(&norm) {
            // Strip repeated non-speech vocalization bursts completely (e.g. "BLEH BLEH BLEH"),
            // preserving any valid spoken prefix in the same segment.
        } else if run_len >= 8 {
            // Keep only the first occurrence (preserves e.g. "HUD?" in an 8+ word runaway burst).
            tokens.push(raw_tokens[i]);
        } else {
            tokens.extend_from_slice(&raw_tokens[i..run_end]);
        }
        i = run_end;
    }

    // Pass 2: Collapse consecutive repeated multi-word clauses (longest-first, iterating until stable).
    loop {
        let norms: Vec<String> = tokens.iter().map(|t| normalize_rep_word(t)).collect();
        let n = tokens.len();
        let mut removed_range: Option<(usize, usize)> = None;

        'outer: for gram in (2..=24.min(n / 2)).rev() {
            let min_repeats = if gram >= 4 { 2 } else { 3 };
            if n < gram * min_repeats {
                continue;
            }
            for start in 0..=n - gram * min_repeats {
                let pat = &norms[start..start + gram];
                if pat.iter().all(|w| w.is_empty()) || pat.iter().all(|w| w == &pat[0]) {
                    // Single-word repetition is governed by Pass 1 above.
                    continue;
                }
                let mut repeats = 1usize;
                let mut pos = start + gram;
                while pos + gram <= n && &norms[pos..pos + gram] == pat {
                    repeats += 1;
                    pos += gram;
                }
                if repeats >= min_repeats {
                    // Keep the first occurrence [start..start+gram], drop the duplicate tail [start+gram..pos].
                    removed_range = Some((start + gram, pos));
                    break 'outer;
                }
            }
        }

        if let Some((drop_start, drop_end)) = removed_range {
            tokens.drain(drop_start..drop_end);
        } else {
            break;
        }
    }

    tokens.join(" ").trim().to_string()
}

fn is_unambiguous_youtube_outro_hallucination(segment: &str) -> bool {
    let norm = segment
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | '"' | '\'' | ' ' | '…'))
        .to_ascii_lowercase();
    matches!(
        norm.as_str(),
        "thanks for watching"
            | "thank you for watching"
            | "thanks for listening"
            | "thank you for listening"
            | "please subscribe"
            | "like and subscribe"
            | "subtitles by the amara.org community"
    )
}

fn is_known_silence_outro_hallucination(segment: &str) -> bool {
    if is_unambiguous_youtube_outro_hallucination(segment) {
        return true;
    }
    let norm = segment
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | '"' | '\'' | ' ' | '…'))
        .to_ascii_lowercase();
    matches!(
        norm.as_str(),
        "thank you" | "thank you very much" | "thanks" | "bye" | "bye-bye" | "goodbye" | "you"
    )
}

fn is_short_noise_filler_hallucination(segment: &str) -> bool {
    let norm = segment
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | '"' | '\'' | ' ' | '…'))
        .to_ascii_lowercase();
    if norm == "i'm sorry" {
        return true;
    }
    let tokens: Vec<String> = norm
        .split_whitespace()
        .map(normalize_rep_word)
        .filter(|w| !w.is_empty())
        .collect();
    !tokens.is_empty()
        && tokens.len() <= 3
        && tokens.iter().all(|t| is_non_speech_vocalization_token(t))
}

/// Counts `(total_active_frames, max_consecutive_active_frames)` across 20ms (320-sample) frames
/// above room/keyclick noise floor.
/// A single mouse/keyboard click spikes `peak` for 1 frame (<20ms), whereas real spoken words
/// span >= 2–3+ consecutive frames (>= 40–60ms) and multi-syllable words like "Thank you" span
/// 10–25+ active frames (200–500ms).
fn active_speech_frame_stats(slice: &[f32]) -> (usize, usize) {
    const FRAME_LEN: usize = 320;
    let mut active = 0usize;
    let mut run = 0usize;
    let mut max_run = 0usize;
    let mut offset = 0usize;
    while offset < slice.len() {
        let end = (offset + FRAME_LEN).min(slice.len());
        let frame = &slice[offset..end];
        let mut peak = 0.0f32;
        let mut sum_sq = 0.0f64;
        for &s in frame {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
            sum_sq += (s as f64) * (s as f64);
        }
        let rms = (sum_sq / frame.len() as f64).sqrt() as f32;
        if peak >= 0.020 && rms >= 0.006 {
            active += 1;
            run += 1;
            if run > max_run {
                max_run = run;
            }
        } else {
            run = 0;
        }
        offset = end;
    }
    (active, max_run)
}

fn count_active_speech_frames(slice: &[f32]) -> usize {
    active_speech_frame_stats(slice).0
}

/// Strips a hallucinated trailing outro clause appended inside a single merged Whisper segment:
/// - Always strips unambiguous YouTube outros after punctuation (e.g. `", Thanks for watching!"`).
/// - Strips trailing `"Thank you."` / `"Thank you very much."` after sentence-ending punctuation
///   (`.` / `?` / `!` / `…`) ONLY when `tail_is_silent` confirms the final ~350ms of the segment
///   has no active speech (preserving genuine spoken "Thank you.").
fn strip_trailing_hallucinated_outro(cleaned: &str, tail_is_silent: bool) -> String {
    let trimmed = cleaned.trim();
    let mut split_idx: Option<(usize, char)> = None;
    for (idx, ch) in trimmed.char_indices().rev() {
        if matches!(ch, '.' | '?' | '!' | '…' | ',') {
            let after = trimmed[idx + ch.len_utf8()..].trim();
            if !after.is_empty() {
                split_idx = Some((idx, ch));
                break;
            }
        }
    }
    let Some((idx, delim)) = split_idx else {
        return trimmed.to_string();
    };
    let tail = trimmed[idx + delim.len_utf8()..].trim();
    let strip = if is_unambiguous_youtube_outro_hallucination(tail) {
        true
    } else if tail_is_silent && matches!(delim, '.' | '?' | '!' | '…') {
        let tail_norm = tail
            .trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | '"' | '\'' | ' ' | '…'))
            .to_ascii_lowercase();
        matches!(
            tail_norm.as_str(),
            "thank you" | "thank you very much" | "thanks" | "bye" | "bye-bye" | "goodbye"
        )
    } else {
        false
    };
    if !strip {
        return trimmed.to_string();
    }
    let kept = if delim == ',' {
        trimmed[..idx].trim_end()
    } else {
        trimmed[..idx + delim.len_utf8()].trim_end()
    };
    kept.to_string()
}

fn should_drop_standalone_outro_segment(
    cleaned: &str,
    no_speech_prob: f32,
    seg_peak: f32,
    seg_rms: f32,
    seg_speech_frames: usize,
    clip_rms: f32,
    extends_past_audio: bool,
) -> bool {
    if is_unambiguous_youtube_outro_hallucination(cleaned)
        && (no_speech_prob >= 0.15
            || seg_rms < 0.015
            || seg_peak < 0.030
            || seg_speech_frames < 4
            || extends_past_audio)
    {
        return true;
    }
    if is_known_silence_outro_hallucination(cleaned)
        && (no_speech_prob >= 0.35
            || seg_speech_frames < 3
            || seg_rms < 0.012
            || (extends_past_audio && (no_speech_prob >= 0.15 || seg_rms < clip_rms * 0.50))
            || (clip_rms >= 0.020 && seg_rms < clip_rms * 0.25))
    {
        return true;
    }
    false
}

fn is_hallucinated_blank(segment: &str) -> bool {
    let trimmed = segment.trim();
    if trimmed.is_empty()
        || !trimmed.chars().any(|c| c.is_alphanumeric())
        || is_repetition_hallucination(trimmed)
    {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "[blank_audio]"
            | "(blank audio)"
            | "[silence]"
            | "(silence)"
            | "[inaudible]"
            | "(inaudible)"
            | "[no speech]"
            | "(no speech)"
            | "[music]"
            | "(music)"
    )
}

/// Drops Whisper segments whose mean token confidence is so low that they represent prompt-primed
/// hallucinations over non-speech (e.g. keyboard typing, mouse clicks, room noise).
/// Because deterministic streaming uses `temperature_inc = 0.0`, whisper.cpp does not trigger its
/// `logprob_thold = -1.0` fallback and will otherwise emit fluent ghost sentences with
/// `avg_token_prob` around 0.15–0.30 (real speech — even quiet or accented — scores 0.55–0.98).
fn extract_prompt_term_set(prompt: Option<&str>) -> std::collections::HashSet<String> {
    let mut set = std::collections::HashSet::new();
    let Some(raw) = prompt else {
        return set;
    };
    for tok in raw.split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ':' | '.' | '(' | ')'))
    {
        let norm = tok
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
            .to_ascii_lowercase();
        if norm.len() >= 2 && norm != "context" && norm != "terms" {
            set.insert(norm);
        }
    }
    set
}

/// Drops short segments that merely echo terms verbatim from `initial_prompt` (e.g.
/// `"C-O-L-I, Signify, c-o-l-i."` over keyboard clicks or silence).
fn is_prompt_echo_hallucination(
    cleaned: &str,
    prompt_terms: &std::collections::HashSet<String>,
    no_speech_prob: f32,
    seg_avg_prob: Option<f32>,
) -> bool {
    if prompt_terms.is_empty() {
        return false;
    }
    let words: Vec<String> = cleaned
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ':'))
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
                .to_ascii_lowercase()
        })
        .filter(|w| w.len() >= 2)
        .collect();
    if words.is_empty() || words.len() > 8 {
        return false;
    }
    let matched = words.iter().filter(|w| prompt_terms.contains(*w)).count();
    let mostly_prompt = matched >= 2 && matched * 10 >= words.len() * 6;
    mostly_prompt && (no_speech_prob >= 0.20 || seg_avg_prob.unwrap_or(0.0) < 0.80)
}

fn should_drop_low_confidence_hallucination(
    seg_avg_prob: f32,
    seg_token_count: usize,
    no_speech_prob: f32,
) -> bool {
    if seg_token_count >= 2 && seg_avg_prob < 0.34 {
        return true;
    }
    if seg_token_count >= 1 && no_speech_prob >= 0.45 && seg_avg_prob < 0.48 {
        return true;
    }
    false
}

/// Computes an LZ77 byte-level compression ratio (`raw_bytes / compressed_bytes`) in <10 µs
/// with zero external dependencies, mirroring OpenAI Whisper's `compression_ratio_threshold = 2.4`.
/// Normal English prose scores ~1.0–1.6; runaway character/syllable/phrase loops score >= 2.4.
fn text_compression_ratio(text: &str) -> f32 {
    let bytes = text.trim().as_bytes();
    if bytes.is_empty() {
        return 1.0;
    }
    let mut compressed_len = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let win_start = i.saturating_sub(255);
        let mut best_len = 0usize;
        for cand in win_start..i {
            let mut len = 0usize;
            while i + len < bytes.len() && len < 64 && bytes[cand + len] == bytes[i + len] {
                len += 1;
            }
            if len > best_len {
                best_len = len;
            }
        }
        if best_len >= 3 {
            // 2-byte (distance, length) backreference token.
            compressed_len += 2;
            i += best_len;
        } else {
            compressed_len += 1;
            i += 1;
        }
    }
    bytes.len() as f32 / compressed_len.max(1) as f32
}

/// Information-theoretic Whisper hallucination / decode-loop guard:
/// Because deterministic streaming uses `temperature_inc = 0.0`, whisper.cpp skips its built-in
/// `entropy_thold` (`compression_ratio > 2.4`) fallback. Checking byte compression ratio and
/// physically impossible token-per-second bursts catches arbitrary repetition/gibberish loops
/// mathematically without needing per-word blacklists.
fn should_drop_decode_loop_segment(
    text: &str,
    seg_token_count: usize,
    seg_dur_ms: u32,
    no_speech_prob: f32,
    seg_avg_prob: Option<f32>,
) -> bool {
    let trimmed = text.trim();
    if trimmed.len() >= 24 {
        let ratio = text_compression_ratio(trimmed);
        if ratio >= 2.4 {
            return true;
        }
        if ratio >= 2.1 && (no_speech_prob >= 0.35 || seg_avg_prob.unwrap_or(1.0) < 0.55) {
            return true;
        }
    }
    if seg_token_count >= 20 && seg_dur_ms >= 500 {
        let dur_secs = seg_dur_ms as f32 / 1000.0;
        let tokens_per_sec = seg_token_count as f32 / dur_secs;
        if tokens_per_sec >= 28.0 && seg_avg_prob.unwrap_or(0.0) < 0.72 {
            return true;
        }
    }
    false
}

/// Pre-loads the configured Whisper model(s) (both primary and fast streaming model in Dual-Model
/// mode) and persistent Metal/CPU states if already on disk, running a tiny silent warmup pass so
/// Metal shader pipelines are already compiled before the very first dictation/call chunk.
/// Pre-warms ONLY the fast streaming Whisper model (e.g. `base.en-q5_1` / `small.en-q5_1`) so
/// Pass 1 of live dictation has zero cold-start lag without blocking on the larger primary model.
pub fn prewarm_streaming_whisper_model(config: &SttConfig) -> Result<()> {
    let warmup_pcm = vec![0.0f32; 4_000]; // 0.25s silence to warm Metal compute pipelines
    let (stream_path, stream_needs_dl, _) = resolve_streaming_whisper_model_target(config);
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
            false,
        );
    }
    Ok(())
}

/// Pre-warms the primary (high-accuracy polish / finalization) Whisper model if it differs from
/// an already-cached streaming model.
pub fn prewarm_primary_whisper_model(config: &SttConfig) -> Result<()> {
    let warmup_pcm = vec![0.0f32; 4_000]; // 0.25s silence to warm Metal compute pipelines
    let (primary_path, primary_needs_dl, _) = resolve_whisper_model_target(config);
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
            false,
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
        // Generous token cap prevents runaway infinite loops without ever slicing words mid-token
        // (e.g. "tast" / "t") on short clips.
        // Do NOT force `single_segment(true)` or `no_timestamps(true)`.
        params.set_max_tokens(256);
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

    // Always install abort callback so app shutdown (SHUTTING_DOWN) aborts active Metal passes
    // immediately even when the caller did not pass an explicit abort_flag.
    // Safety: `flag` (if Some) stays alive on the stack for the entire synchronous `state.full` call.
    unsafe {
        params.set_abort_callback(Some(abort_on_atomic_bool));
        params.set_abort_callback_user_data(
            abort_flag
                .map(|f| f as *const AtomicBool as *mut std::ffi::c_void)
                .unwrap_or(std::ptr::null_mut()),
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

        let cleaned_cow: std::borrow::Cow<'_, str> = if is_repetition_hallucination(raw_cleaned) {
            // Preserve any non-repetitive prefix inside the segment while still routing it
            // through ALL downstream blank, VAD, outro, confidence, and prompt-echo filters.
            std::borrow::Cow::Owned(dedup_whisper_repetitions(raw_cleaned))
        } else {
            std::borrow::Cow::Borrowed(raw_cleaned)
        };
        let cleaned = cleaned_cow.as_ref();

        if cleaned.is_empty() || is_hallucinated_blank(cleaned) {
            continue;
        }

        let starts_past_audio =
            t0 >= 0 && t1 > t0 && (t0 as usize).saturating_mul(160) >= pcm.len();
        // Drop phantom segments timestamped entirely past the actual PCM end (inside Whisper's 30s
        // zero-padding) whenever they look like silence/outro hallucinations.
        if starts_past_audio
            && (no_speech_prob >= 0.25 || is_known_silence_outro_hallucination(cleaned))
        {
            continue;
        }

        // Drop any hallucinated segment whose actual PCM window contains zero sustained human
        // speech. When Silero VAD is available, use its neural speech probabilities (mic-gain and
        // keyboard-click invariant); otherwise fall back to energy-frame heuristics.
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
                    if is_short_noise_filler_hallucination(cleaned)
                        && (no_speech_prob >= 0.30 || seg_vad_frames < 3 || seg_max_p < 0.55)
                    {
                        continue;
                    }
                } else {
                    let seg_slice = &pcm[start_sample..end_sample];
                    let (seg_frames, seg_max_run) = active_speech_frame_stats(seg_slice);
                    if seg_max_run < 2 {
                        continue;
                    }
                    if is_short_noise_filler_hallucination(cleaned) {
                        let (_, seg_rms) = slice_peak_rms(seg_slice);
                        if no_speech_prob >= 0.30 || seg_frames < 4 || seg_rms < 0.014 {
                            continue;
                        }
                    }
                }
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
        // Compute per-segment non-special token probabilities first so we can drop prompt-primed
        // low-confidence hallucinations over non-speech (keyboard/clicks/room noise) before keeping.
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
        let seg_dur_ms = seg_end_ms.saturating_sub(seg_start_ms).max(1);
        if should_drop_decode_loop_segment(
            &cleaned_owned,
            seg_prob_count,
            seg_dur_ms,
            no_speech_prob,
            seg_avg_prob,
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
    let deduped = dedup_whisper_repetitions(&joined);
    timed_segments = sanitize_timed_segments_for_repetitions(timed_segments, &joined, &deduped);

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
    })
}

fn normalize_segment_key(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn sanitize_timed_segments_for_repetitions(
    segments: Vec<WhisperTimedSegment>,
    joined: &str,
    deduped: &str,
) -> Vec<WhisperTimedSegment> {
    if deduped.is_empty() {
        return Vec::new();
    }
    let mut cleaned: Vec<WhisperTimedSegment> = Vec::with_capacity(segments.len());
    let mut prev_norm = String::new();
    for mut seg in segments {
        seg.text = dedup_whisper_repetitions(&seg.text);
        if seg.text.trim().is_empty() {
            continue;
        }
        let norm = normalize_segment_key(&seg.text);
        if !norm.is_empty() && norm == prev_norm {
            continue;
        }
        prev_norm = norm;
        cleaned.push(seg);
    }
    let cleaned_words: usize = cleaned
        .iter()
        .map(|s| s.text.split_whitespace().count())
        .sum();
    let deduped_words = deduped.split_whitespace().count();
    let joined_words = joined.split_whitespace().count();
    if deduped_words < joined_words && cleaned_words > deduped_words {
        // Cross-segment repetition loop was stripped from `deduped`; clear `timed_segments`
        // so downstream diarization falls back to the cleanly deduplicated `res.text`.
        return Vec::new();
    }
    cleaned
}

fn run_whisper_inference(
    engine: &CachedWhisperEngine,
    pcm: &[f32],
    lang_cfg: &str,
    prompt_owned: Option<&str>,
    streaming_mode: bool,
    beam_size: u8,
    abort_flag: Option<&AtomicBool>,
) -> Result<WhisperInferenceOutput> {
    run_whisper_inference_inner(
        engine,
        pcm,
        lang_cfg,
        prompt_owned,
        streaming_mode,
        beam_size,
        abort_flag,
        true,
    )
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
    use_vad: bool,
) -> Result<WhisperInferenceOutput> {
    let t0 = Instant::now();
    if SHUTTING_DOWN.load(Ordering::SeqCst)
        || abort_flag
            .map(|f| f.load(Ordering::Relaxed))
            .unwrap_or(false)
    {
        return Ok(WhisperInferenceOutput {
            text: String::new(),
            segments: Vec::new(),
            elapsed_ms: 0.0,
            avg_prob: None,
            min_prob: None,
        });
    }

    // Run neural Silero VAD on CPU BEFORE locking/invoking Whisper Metal GPU.
    // When Silero detects zero sustained human speech (e.g. pure keyboard typing, mouse clicks,
    // fan hum, silence), skip Whisper completely in ~1ms with zero GPU work and zero hallucinations.
    let vad_analysis = if use_vad {
        crate::silero_vad::analyze_speech(pcm)
    } else {
        None
    };
    if let Some(ref vad) = vad_analysis {
        if !vad.has_speech(crate::silero_vad::DEFAULT_SILERO_SPEECH_THRESHOLD, 2) {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            tracing::debug!(
                max_vad_prob = vad.max_prob,
                vad_ms = format_args!("{:.1}", vad.inference_ms),
                samples = pcm.len(),
                "Silero VAD skipped non-speech audio before Whisper"
            );
            return Ok(WhisperInferenceOutput {
                text: String::new(),
                segments: Vec::new(),
                elapsed_ms,
                avg_prob: None,
                min_prob: None,
            });
        }
    }

    let mut state = engine.state.lock();
    engine.touch();
    if SHUTTING_DOWN.load(Ordering::SeqCst)
        || abort_flag
            .map(|f| f.load(Ordering::Relaxed))
            .unwrap_or(false)
    {
        return Ok(WhisperInferenceOutput {
            text: String::new(),
            segments: Vec::new(),
            elapsed_ms: 0.0,
            avg_prob: None,
            min_prob: None,
        });
    }

    let final_pass = run_whisper_pass_locked(
        engine,
        &mut state,
        pcm,
        lang_cfg,
        prompt_owned,
        streaming_mode,
        beam_size,
        abort_flag,
        vad_analysis.as_ref(),
    )?;
    engine.touch();

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(WhisperInferenceOutput {
        text: final_pass.text,
        segments: final_pass.segments,
        elapsed_ms,
        avg_prob: final_pass.avg_prob,
        min_prob: final_pass.min_prob,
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
    // Resolve target path purely in memory (zero filesystem syscalls on hot streaming paths).
    let (model_path, model_id) = if use_streaming_model {
        resolve_streaming_whisper_model_path_only(config)
    } else {
        resolve_whisper_model_path_only(config)
    };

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
            model_id,
            avg_token_prob: None,
            min_token_prob: None,
        });
    }

    // Fast path: when the Metal/GGML engine is already hot in CONTEXT_CACHE, skip all
    // blocking filesystem validation syscalls on the async Tokio runtime.
    let model_path = if is_engine_cached(&model_path) {
        model_path
    } else {
        let (resolved_path, needs_download, resolved_id) = if use_streaming_model {
            resolve_streaming_whisper_model_target(config)
        } else {
            resolve_whisper_model_target(config)
        };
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

    let lang_cfg = config.language.clone();
    let beam_size = if streaming_mode {
        1
    } else {
        config.final_pass_beam_size.clamp(1, 5)
    };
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
            model_id,
            avg_token_prob: None,
            min_token_prob: None,
        });
    }

    let out = tokio::task::spawn_blocking(move || {
        let engine = load_or_get_engine(&model_path)?;
        run_whisper_inference(
            &engine,
            &pcm_16k,
            &lang_cfg,
            prompt_owned.as_deref(),
            streaming_mode,
            beam_size,
            abort_flag.as_deref(),
        )
    })
    .await
    .map_err(|e| anyhow!("Whisper transcription task panicked: {e}"))??;

    Ok(WhisperTranscriptionResult {
        text: out.text,
        segments: out.segments,
        inference_ms: out.elapsed_ms,
        model_id,
        avg_token_prob: out.avg_prob,
        min_token_prob: out.min_prob,
    })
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

/// Low-latency direct-PCM transcription for live streaming dictation.
/// Skips WAV encode/decode, reuses the persistent Metal WhisperState, and returns `(transcript, inference_ms)`.
pub async fn transcribe_embedded_whisper_pcm<F>(
    config: &SttConfig,
    pcm_16k: Vec<f32>,
    streaming_mode: bool,
    on_download_progress: F,
) -> Result<(String, f64)>
where
    F: FnMut(DownloadProgress) + Send,
{
    let (text, ms, _) = transcribe_embedded_whisper_pcm_with_options(
        config,
        pcm_16k,
        None,
        streaming_mode,
        streaming_mode,
        None,
        on_download_progress,
    )
    .await?;
    Ok((text, ms))
}

/// Low-latency direct-PCM transcription with optional rolling `initial_prompt` context.
/// Used by Call Mode for both real-time streaming interim captions and zero-WAV finalized chunks.
pub async fn transcribe_embedded_whisper_pcm_with_prompt<F>(
    config: &SttConfig,
    pcm_16k: Vec<f32>,
    initial_prompt: Option<&str>,
    streaming_mode: bool,
    on_download_progress: F,
) -> Result<(String, f64)>
where
    F: FnMut(DownloadProgress) + Send,
{
    let (text, ms, _) = transcribe_embedded_whisper_pcm_with_options(
        config,
        pcm_16k,
        initial_prompt,
        streaming_mode,
        streaming_mode,
        None,
        on_download_progress,
    )
    .await?;
    Ok((text, ms))
}

/// Transcribe 16kHz PCM WAV audio using the embedded in-process whisper.cpp engine.
/// Automatically downloads the configured curated model if not present on disk.
pub async fn transcribe_embedded_whisper<F>(
    config: &SttConfig,
    wav_bytes: &[u8],
    on_download_progress: F,
) -> Result<String>
where
    F: FnMut(DownloadProgress) + Send,
{
    transcribe_embedded_whisper_with_prompt(config, wav_bytes, None, on_download_progress).await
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
    let (model_path_only, _) = resolve_whisper_model_path_only(config);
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
        let engine = load_or_get_engine(&model_path)?;
        let out = run_whisper_inference(
            &engine,
            &pcm,
            &lang_cfg,
            prompt_owned.as_deref(),
            false,
            beam_size,
            None,
        )?;
        Ok(out.text)
    })
    .await
    .map_err(|e| anyhow!("Whisper transcription task panicked: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;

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
            .join("computer-hud")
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
            let path = dirs::cache_dir()
                .unwrap()
                .join("computer-hud")
                .join("models")
                .join(file);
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
}
