use crate::dictation_trace::{DictationTraceRecord, TranscriptEditDiff};
use chrono::{DateTime, Utc};
use parking_lot::Mutex;
use perception::{compute_rms, encode_pcm_16khz_to_wav, process_mic_pcm};
use serde::Serialize;
use shared_types::{ActiveWindowInfo, AppSettings, DevFlagSummary, DevRecorderConfig, DevRecorderStats};
use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime};
use tracing::field::{Field, Visit};
use tracing::{Event, Subscriber};
use tracing_subscriber::layer::Context;
use tracing_subscriber::Layer;

const MAX_LOG_RING_LINES: usize = 300;
const MAX_TIMELINE_DAYS: u64 = 14;
/// Default flag capture length: last 60 seconds of 16 kHz mono audio.
pub const DEFAULT_FLAG_AUDIO_SECONDS: u32 = 60;
/// Hard ceiling for a single flag audio snapshot (5 minutes = full RAM ring).
pub const MAX_FLAG_AUDIO_SECONDS: u32 = 300;
/// Default rolling audio snippet length for automatic friction signal bundles (`signals/`).
pub const DEFAULT_SIGNAL_AUDIO_SECONDS: u32 = 15;
/// Retention window (days) for rolling automatic friction signal bundles under `signals/`.
pub const SIGNAL_RETENTION_DAYS: u64 = 7;
/// Disk cap (MB) for rolling automatic friction signal bundles under `signals/`.
pub const MAX_SIGNAL_STORAGE_MB: u64 = 100;

static LOG_RING: OnceLock<Mutex<VecDeque<String>>> = OnceLock::new();
static GIT_HEAD_CACHE: OnceLock<Option<String>> = OnceLock::new();
static PRUNE_STATE: OnceLock<Mutex<HashMap<PathBuf, PruneTracker>>> = OnceLock::new();

struct PruneTracker {
    last_clip_prune: Instant,
    last_timeline_prune: Instant,
    bytes_written_since_prune: u64,
}

fn should_run_clip_prune(base_dir: &Path, added_bytes: u64, cfg: &DevRecorderConfig) -> (bool, bool) {
    let max_bytes = u64::from(cfg.max_clip_storage_mb.clamp(20, 2048)) * 1024 * 1024;
    let byte_trigger = (max_bytes / 10).max(2 * 1024 * 1024);
    let now = Instant::now();
    let map = PRUNE_STATE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock();
    match guard.get_mut(base_dir) {
        None => {
            guard.insert(
                base_dir.to_path_buf(),
                PruneTracker {
                    last_clip_prune: now,
                    last_timeline_prune: now,
                    bytes_written_since_prune: 0,
                },
            );
            (true, true)
        }
        Some(tracker) => {
            tracker.bytes_written_since_prune =
                tracker.bytes_written_since_prune.saturating_add(added_bytes);
            let run_clips = now.duration_since(tracker.last_clip_prune) >= Duration::from_secs(60)
                || tracker.bytes_written_since_prune >= byte_trigger;
            let run_timelines =
                now.duration_since(tracker.last_timeline_prune) >= Duration::from_secs(3600);
            if run_clips {
                tracker.last_clip_prune = now;
                tracker.bytes_written_since_prune = 0;
            }
            if run_timelines {
                tracker.last_timeline_prune = now;
            }
            (run_clips, run_timelines)
        }
    }
}

fn log_ring() -> &'static Mutex<VecDeque<String>> {
    LOG_RING.get_or_init(|| Mutex::new(VecDeque::with_capacity(MAX_LOG_RING_LINES)))
}

/// Lightweight `tracing_subscriber::Layer` that keeps the most recent 300 backend log lines
/// in RAM so every Dev Flight Recorder flag bundle automatically captures `logs.txt`.
pub struct LogRingLayer;

struct RingFieldVisitor {
    message: String,
    fields: Vec<String>,
}

impl RingFieldVisitor {
    fn new() -> Self {
        Self {
            message: String::new(),
            fields: Vec::new(),
        }
    }
}

impl Visit for RingFieldVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            let _ = write!(&mut self.message, "{value:?}");
        } else {
            self.fields.push(format!("{}={value:?}", field.name()));
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message.push_str(value);
        } else {
            self.fields.push(format!("{}={value:?}", field.name()));
        }
    }
}

impl<S: Subscriber> Layer<S> for LogRingLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let meta = event.metadata();
        let mut visitor = RingFieldVisitor::new();
        event.record(&mut visitor);

        let ts = Utc::now().format("%H:%M:%S%.3f");
        let mut line = format!("{ts} {:<5} {}", meta.level(), meta.target());
        if !visitor.message.is_empty() {
            let _ = write!(&mut line, ": {}", visitor.message);
        }
        if !visitor.fields.is_empty() {
            let _ = write!(&mut line, " | {}", visitor.fields.join(" "));
        }
        line = shared_types::redact::redact_secrets_and_pii(&line);
        if line.len() > 600 {
            let mut end = 600;
            while !line.is_char_boundary(end) {
                end -= 1;
            }
            line.truncate(end);
            line.push('…');
        }

        let mut guard = log_ring().lock();
        if guard.len() >= MAX_LOG_RING_LINES {
            guard.pop_front();
        }
        guard.push_back(line);
    }
}

pub fn snapshot_recent_logs() -> String {
    let guard = log_ring().lock();
    let mut out = String::with_capacity(guard.len() * 96);
    for line in guard.iter() {
        out.push_str(line);
        out.push('\n');
    }
    out
}

pub fn env_dev_recorder_override() -> Option<bool> {
    let raw = std::env::var("COMPUTER_HUD_DEV_RECORDER").ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

pub fn is_env_dev_recorder_enabled() -> bool {
    env_dev_recorder_override().is_some()
}

pub fn effective_dev_recorder_enabled(cfg: &DevRecorderConfig) -> bool {
    env_dev_recorder_override().unwrap_or(cfg.enabled)
}

pub fn dev_recorder_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("dev-recorder")
}

pub fn timeline_path_for(base_dir: &Path, now: DateTime<Utc>) -> PathBuf {
    base_dir.join(format!("{}.jsonl", now.format("%Y-%m-%d")))
}

fn current_git_head() -> Option<String> {
    GIT_HEAD_CACHE
        .get_or_init(|| {
            let output = std::process::Command::new("git")
                .args(["rev-parse", "--short", "HEAD"])
                .output()
                .ok()?;
            if !output.status.success() {
                return None;
            }
            let sha = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if sha.is_empty() {
                None
            } else {
                Some(sha)
            }
        })
        .clone()
}

fn write_private_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    file.write_all(bytes)
}

fn append_jsonl_line<T: Serialize>(path: &Path, record: &T) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut line = serde_json::to_string(record)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    line.push('\n');

    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    file.write_all(line.as_bytes())
}

fn short_id() -> String {
    let raw = uuid::Uuid::new_v4().simple().to_string();
    raw[..6].to_string()
}

type WrittenDualWavs = (
    Option<PathBuf>,
    Option<PathBuf>,
    f32,
    Option<f32>,
    Option<f32>,
);

fn write_raw_and_processed_wavs(
    dir: &Path,
    raw_pcm: Option<&[f32]>,
    fallback_processed_pcm: Option<&[f32]>,
    vad_threshold: f32,
) -> std::io::Result<WrittenDualWavs> {
    if let Some(raw) = raw_pcm.filter(|p| !p.is_empty()) {
        let audio_secs = (raw.len() as f32 / 16_000.0 * 10.0).round() / 10.0;
        let raw_rms = compute_rms(raw);
        let raw_bytes = encode_pcm_16khz_to_wav(raw).map_err(std::io::Error::other)?;
        let raw_path = dir.join("raw.wav");
        write_private_file(&raw_path, &raw_bytes)?;

        let mut processed = raw.to_vec();
        process_mic_pcm(&mut processed, vad_threshold);
        let proc_rms = compute_rms(&processed);
        let proc_bytes = encode_pcm_16khz_to_wav(&processed).map_err(std::io::Error::other)?;
        let proc_path = dir.join("processed.wav");
        write_private_file(&proc_path, &proc_bytes)?;

        return Ok((
            Some(raw_path),
            Some(proc_path),
            audio_secs,
            Some(raw_rms),
            Some(proc_rms),
        ));
    }

    if let Some(proc_pcm) = fallback_processed_pcm.filter(|p| !p.is_empty()) {
        let audio_secs = (proc_pcm.len() as f32 / 16_000.0 * 10.0).round() / 10.0;
        let proc_rms = compute_rms(proc_pcm);
        let proc_bytes = encode_pcm_16khz_to_wav(proc_pcm).map_err(std::io::Error::other)?;
        let proc_path = dir.join("processed.wav");
        write_private_file(&proc_path, &proc_bytes)?;
        return Ok((None, Some(proc_path), audio_secs, None, Some(proc_rms)));
    }

    Ok((None, None, 0.0, None, None))
}

/// Generates a unique timestamped ID for a baseline `dev_utterances` row and clip directory.
pub fn generate_dev_utterance_id() -> String {
    let now = Utc::now();
    format!("{}-{}", now.format("%Y%m%d-%H%M%S-%3f"), short_id())
}

/// Returns the cached short git HEAD SHA for the workspace, if available.
pub fn current_git_head_cached() -> Option<String> {
    current_git_head()
}

#[derive(Debug, Clone)]
pub struct DevUtteranceInput<'a> {
    pub id_override: Option<&'a str>,
    pub source: &'a str,
    pub app_name: &'a str,
    pub context_label: Option<&'a str>,
    pub raw_transcript: &'a str,
    pub typed_text: Option<&'a str>,
    pub final_text: &'a str,
    pub model: &'a str,
    pub vad_threshold: f32,
    pub dropped_words: &'a [String],
    pub anomalies: &'a [String],
    pub raw_pcm_16k: Option<&'a [f32]>,
    pub processed_pcm_16k: Option<&'a [f32]>,
}

#[derive(Debug, Clone)]
pub struct DevUtteranceSummary {
    pub id: String,
    pub ts_ms: i64,
    pub clip_dir: Option<String>,
    pub audio_secs: f32,
    pub raw_rms: Option<f32>,
    pub processed_rms: Option<f32>,
    pub git_head: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct DevTimelineUtterance<'a> {
    ts: String,
    kind: &'static str,
    id: &'a str,
    source: &'a str,
    app: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    context: Option<&'a str>,
    model: &'a str,
    raw_transcript: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    typed_text: Option<&'a str>,
    final_text: &'a str,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    dropped_words: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    anomalies: Vec<String>,
    vad_threshold: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    raw_rms: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    processed_rms: Option<f32>,
    audio_secs: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    clip_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    git_head: Option<String>,
}

/// Persists an unflagged utterance into the rolling FIFO `clips/` pool and appends a searchable
/// line to `dev-recorder/YYYY-MM-DD.jsonl`. Automatically prunes oldest FIFO clips without ever
/// touching `flags/`.
pub fn record_dev_utterance(
    base_dir: &Path,
    cfg: &DevRecorderConfig,
    input: DevUtteranceInput<'_>,
) -> std::io::Result<DevUtteranceSummary> {
    std::fs::create_dir_all(base_dir)?;
    let now = Utc::now();
    let id = input
        .id_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{}-{}", now.format("%Y%m%d-%H%M%S-%3f"), short_id()));
    let git_head = current_git_head();

    let clip_dir_path = base_dir.join("clips").join(&id);
    let has_audio = input.raw_pcm_16k.is_some_and(|p| !p.is_empty())
        || input.processed_pcm_16k.is_some_and(|p| !p.is_empty());

    let (raw_wav, proc_wav, audio_secs, raw_rms, proc_rms) = if has_audio {
        std::fs::create_dir_all(&clip_dir_path)?;
        write_raw_and_processed_wavs(
            &clip_dir_path,
            input.raw_pcm_16k,
            input.processed_pcm_16k,
            input.vad_threshold,
        )?
    } else {
        (None, None, 0.0, None, None)
    };

    let rel_clip_dir = if raw_wav.is_some() || proc_wav.is_some() {
        Some(format!("clips/{id}"))
    } else {
        None
    };

    let scrubbed_raw = shared_types::redact::redact_secrets_and_pii(input.raw_transcript);
    let scrubbed_typed = input
        .typed_text
        .map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_final = shared_types::redact::redact_secrets_and_pii(input.final_text);

    let timeline_entry = DevTimelineUtterance {
        ts: now.to_rfc3339(),
        kind: "utterance",
        id: &id,
        source: input.source,
        app: input.app_name,
        context: input.context_label,
        model: input.model,
        raw_transcript: &scrubbed_raw,
        typed_text: scrubbed_typed.as_deref(),
        final_text: &scrubbed_final,
        dropped_words: input.dropped_words.to_vec(),
        anomalies: input.anomalies.to_vec(),
        vad_threshold: input.vad_threshold,
        raw_rms,
        processed_rms: proc_rms,
        audio_secs,
        clip_dir: rel_clip_dir.clone(),
        git_head: git_head.clone(),
    };

    let mut written_clip_bytes = 0u64;
    if let Some(ref p) = raw_wav {
        if let Ok(md) = std::fs::metadata(p) {
            written_clip_bytes = written_clip_bytes.saturating_add(md.len());
        }
    }
    if let Some(ref p) = proc_wav {
        if let Ok(md) = std::fs::metadata(p) {
            written_clip_bytes = written_clip_bytes.saturating_add(md.len());
        }
    }

    if has_audio {
        let meta_bytes = serde_json::to_vec_pretty(&timeline_entry)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        written_clip_bytes = written_clip_bytes.saturating_add(meta_bytes.len() as u64);
        let _ = write_private_file(&clip_dir_path.join("meta.json"), &meta_bytes);
    }

    let timeline_path = timeline_path_for(base_dir, now);
    append_jsonl_line(&timeline_path, &timeline_entry)?;

    let (run_clips, run_timelines) = should_run_clip_prune(base_dir, written_clip_bytes, cfg);
    if run_clips {
        let _ = prune_fifo_clips(base_dir, cfg);
    }
    if run_timelines {
        let _ = prune_old_timelines(base_dir);
    }
    Ok(DevUtteranceSummary {
        id,
        ts_ms: now.timestamp_millis(),
        clip_dir: rel_clip_dir,
        audio_secs,
        raw_rms,
        processed_rms: proc_rms,
        git_head,
    })
}

#[derive(Debug, Clone)]
pub struct DevSignalInput<'a> {
    pub trigger: &'a str,
    pub utterance_id: Option<&'a str>,
    pub source: Option<&'a str>,
    pub note: Option<&'a str>,
    pub window: Option<&'a ActiveWindowInfo>,
    pub settings: &'a AppSettings,
    pub trace: Option<&'a DictationTraceRecord>,
    pub raw_pcm_16k: Option<&'a [f32]>,
    pub fallback_processed_pcm_16k: Option<&'a [f32]>,
    pub typed_text: &'a str,
    pub delay_ms: u64,
    pub backspaces: u32,
    pub word_deletes: u32,
    pub undos: u32,
}

#[derive(Debug, Clone)]
pub struct DevSignalSummary {
    pub id: String,
    pub ts_ms: i64,
    pub signal_dir: String,
    pub rel_signal_dir: String,
    pub manifest_path: String,
    pub audio_seconds: f32,
    pub raw_rms: Option<f32>,
    pub processed_rms: Option<f32>,
    pub git_head: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct DevSignalManifest<'a> {
    id: &'a str,
    timestamp: String,
    trigger: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    utterance_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    git_head: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    app_name: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    context_label: Option<&'a str>,
    typed_text: &'a str,
    delay_ms: u64,
    backspaces: u32,
    word_deletes: u32,
    undos: u32,
    vad_threshold: f32,
    stt_model: &'a str,
    audio_seconds: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    raw_rms: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    processed_rms: Option<f32>,
    files: DevFlagFiles,
}

/// Saves a Tier-2 rolling automatic friction signal bundle under
/// `dev-recorder/signals/<timestamp>-<id>/` without touching permanent `flags/` or explicit
/// flag timeline entries. Enforces a 7-day / 100 MB rolling FIFO cap on `signals/`.
pub fn save_dev_signal_bundle(
    base_dir: &Path,
    input: DevSignalInput<'_>,
) -> std::io::Result<DevSignalSummary> {
    std::fs::create_dir_all(base_dir)?;
    let now = Utc::now();
    let id = format!("sig-{}-{}", now.format("%Y%m%d-%H%M%S-%3f"), short_id());
    let signal_dir = base_dir.join("signals").join(&id);
    std::fs::create_dir_all(&signal_dir)?;

    let (raw_wav_path, processed_wav_path, audio_seconds, raw_rms, processed_rms) =
        write_raw_and_processed_wavs(
            &signal_dir,
            input.raw_pcm_16k,
            input.fallback_processed_pcm_16k,
            input.settings.stt.vad_threshold,
        )?;

    let trace_json_path = if let Some(trace) = input.trace {
        let p = signal_dir.join("trace.json");
        let scrubbed_trace = trace.redacted();
        let bytes = serde_json::to_vec_pretty(&scrubbed_trace)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        write_private_file(&p, &bytes)?;
        Some(p)
    } else {
        None
    };

    let logs_path = signal_dir.join("logs.txt");
    let logs = shared_types::redact::redact_secrets_and_pii(&snapshot_recent_logs());
    write_private_file(&logs_path, logs.as_bytes())?;

    let git_head = current_git_head();
    let app_name = input
        .window
        .map(|w| w.app_name.as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| input.trace.map(|t| t.app_name.as_str()));
    let context_label = input
        .window
        .and_then(|w| w.context_label.as_deref())
        .filter(|s| !s.is_empty());
    let cleaned_note = input
        .note
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_typed = shared_types::redact::redact_secrets_and_pii(input.typed_text.trim());

    let manifest = DevSignalManifest {
        id: &id,
        timestamp: now.to_rfc3339(),
        trigger: input.trigger,
        utterance_id: input.utterance_id,
        source: input.source,
        note: cleaned_note.as_deref(),
        git_head: git_head.clone(),
        app_name,
        context_label,
        typed_text: &scrubbed_typed,
        delay_ms: input.delay_ms,
        backspaces: input.backspaces,
        word_deletes: input.word_deletes,
        undos: input.undos,
        vad_threshold: input.settings.stt.vad_threshold,
        stt_model: &input.settings.stt.model,
        audio_seconds,
        raw_rms,
        processed_rms,
        files: DevFlagFiles {
            raw_wav: raw_wav_path.as_ref().map(|p| p.to_string_lossy().to_string()),
            processed_wav: processed_wav_path
                .as_ref()
                .map(|p| p.to_string_lossy().to_string()),
            voice_note_wav: None,
            trace_json: trace_json_path
                .as_ref()
                .map(|p| p.to_string_lossy().to_string()),
            logs_txt: logs_path.to_string_lossy().to_string(),
        },
    };

    let manifest_path = signal_dir.join("manifest.json");
    let manifest_tmp = signal_dir.join("manifest.json.tmp");
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    write_private_file(&manifest_tmp, &manifest_bytes)?;
    std::fs::rename(&manifest_tmp, &manifest_path)?;

    let _ = prune_fifo_signals_with_cap(
        base_dir,
        Duration::from_secs(SIGNAL_RETENTION_DAYS * 86_400),
        MAX_SIGNAL_STORAGE_MB * 1024 * 1024,
    );

    Ok(DevSignalSummary {
        rel_signal_dir: format!("signals/{id}"),
        id,
        ts_ms: now.timestamp_millis(),
        signal_dir: signal_dir.to_string_lossy().to_string(),
        manifest_path: manifest_path.to_string_lossy().to_string(),
        audio_seconds,
        raw_rms,
        processed_rms,
        git_head,
    })
}

/// Prunes rolling automatic friction signal bundles in `dev-recorder/signals/` by age and disk
/// cap (FIFO). Never modifies `dev-recorder/flags/` or `dev-recorder/clips/`.
pub fn prune_fifo_signals_with_cap(
    base_dir: &Path,
    retention: Duration,
    max_bytes: u64,
) -> std::io::Result<()> {
    let signals_dir = base_dir.join("signals");
    if !signals_dir.exists() {
        return Ok(());
    }
    let now = SystemTime::now();
    let mut entries: Vec<(SystemTime, PathBuf, u64)> = Vec::new();
    for entry in std::fs::read_dir(&signals_dir)?.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let modified = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        let size = dir_size_bytes(&path);
        entries.push((modified, path, size));
    }
    entries.sort_by_key(|(mtime, _, _)| *mtime);

    let mut kept: Vec<(PathBuf, u64)> = Vec::with_capacity(entries.len());
    let mut total_bytes = 0u64;
    for (mtime, path, size) in entries {
        let expired = now
            .duration_since(mtime)
            .map(|age| age > retention)
            .unwrap_or(false);
        if expired {
            let _ = std::fs::remove_dir_all(&path);
        } else {
            total_bytes = total_bytes.saturating_add(size);
            kept.push((path, size));
        }
    }
    for (path, size) in kept {
        if total_bytes <= max_bytes {
            break;
        }
        let _ = std::fs::remove_dir_all(&path);
        total_bytes = total_bytes.saturating_sub(size);
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct DevFlagInput<'a> {
    pub trigger: &'a str,
    pub note: Option<&'a str>,
    pub window: Option<&'a ActiveWindowInfo>,
    pub settings: &'a AppSettings,
    pub trace: Option<&'a DictationTraceRecord>,
    pub raw_pcm_16k: Option<&'a [f32]>,
    pub fallback_processed_pcm_16k: Option<&'a [f32]>,
    /// Optional spoken bug explanation recorded separately from the frozen repro audio.
    pub voice_note_pcm_16k: Option<&'a [f32]>,
    /// Optional backend log snapshot captured at trigger time (before voice-note transcription).
    pub logs_override: Option<&'a str>,
    pub card_id: Option<&'a str>,
    pub card_text: Option<&'a str>,
    pub corrected_text: Option<&'a str>,
    pub edit_diff: Option<&'a TranscriptEditDiff>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct DevFlagManifest<'a> {
    id: &'a str,
    timestamp: String,
    status: &'static str,
    trigger: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    git_head: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    app_name: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    window_title: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    context_label: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    card_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    card_text: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    corrected_text: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    edit_diff: Option<&'a TranscriptEditDiff>,
    vad_threshold: f32,
    stt_model: &'a str,
    stt_streaming_model: Option<&'a str>,
    audio_seconds: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    raw_rms: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    processed_rms: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    typed_text: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    dropped_words: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    anomalies: Vec<String>,
    files: DevFlagFiles,
    settings_summary: serde_json::Value,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct DevFlagFiles {
    raw_wav: Option<String>,
    processed_wav: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    voice_note_wav: Option<String>,
    trace_json: Option<String>,
    logs_txt: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct DevTimelineFlag<'a> {
    ts: String,
    kind: &'static str,
    id: &'a str,
    trigger: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    app: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    context: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    typed_text: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    corrected_text: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    edit_diff: Option<&'a TranscriptEditDiff>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    dropped_words: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    anomalies: Vec<String>,
    audio_secs: f32,
    flag_dir: String,
}

/// Saves a permanent (never auto-pruned) Dev Flight Recorder flag bundle under
/// `dev-recorder/flags/<timestamp>-<id>/` and appends a `"kind": "flag"` line to today's JSONL.
pub fn save_dev_flag_bundle(
    base_dir: &Path,
    input: DevFlagInput<'_>,
) -> std::io::Result<DevFlagSummary> {
    std::fs::create_dir_all(base_dir)?;
    let now = Utc::now();
    let id = format!("flag-{}-{}", now.format("%Y%m%d-%H%M%S-%3f"), short_id());
    let flag_dir = base_dir.join("flags").join(&id);
    std::fs::create_dir_all(&flag_dir)?;

    let (raw_wav_path, processed_wav_path, audio_seconds, raw_rms, processed_rms) =
        write_raw_and_processed_wavs(
            &flag_dir,
            input.raw_pcm_16k,
            input.fallback_processed_pcm_16k,
            input.settings.stt.vad_threshold,
        )?;

    let voice_note_wav_path = if let Some(vn_pcm) = input.voice_note_pcm_16k.filter(|p| !p.is_empty())
    {
        let vn_bytes = encode_pcm_16khz_to_wav(vn_pcm).map_err(std::io::Error::other)?;
        let vn_path = flag_dir.join("voice_note.wav");
        write_private_file(&vn_path, &vn_bytes)?;
        Some(vn_path)
    } else {
        None
    };

    let trace_json_path = if let Some(trace) = input.trace {
        let p = flag_dir.join("trace.json");
        let scrubbed_trace = trace.redacted();
        let bytes = serde_json::to_vec_pretty(&scrubbed_trace)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        write_private_file(&p, &bytes)?;
        Some(p)
    } else {
        None
    };

    let logs_path = flag_dir.join("logs.txt");
    let logs = shared_types::redact::redact_secrets_and_pii(
        &input
            .logs_override
            .map(str::to_string)
            .unwrap_or_else(snapshot_recent_logs),
    );
    write_private_file(&logs_path, logs.as_bytes())?;

    let cleaned_note = input
        .note
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(shared_types::redact::redact_secrets_and_pii);
    let app_name = input
        .window
        .map(|w| w.app_name.as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| input.trace.map(|t| t.app_name.as_str()));
    let window_title = input
        .window
        .map(|w| w.window_title.as_str())
        .filter(|s| !s.is_empty())
        .map(shared_types::redact::redact_secrets_and_pii);
    let context_label = input
        .window
        .and_then(|w| w.context_label.as_deref())
        .filter(|s| !s.is_empty());
    let scrubbed_card_text = input
        .card_text
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_corrected_text = input
        .corrected_text
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_typed_text = input
        .trace
        .map(|t| t.typed_text.as_str())
        .filter(|s| !s.is_empty())
        .map(shared_types::redact::redact_secrets_and_pii);

    let settings_summary = serde_json::json!({
        "sttProvider": input.settings.stt.provider,
        "sttModel": input.settings.stt.model,
        "streamingModel": input.settings.stt.streaming_model,
        "language": input.settings.stt.language,
        "inputDevice": input.settings.stt.input_device,
        "enableVad": input.settings.stt.enable_vad,
        "vadThreshold": input.settings.stt.vad_threshold,
        "finalPassBeamSize": input.settings.stt.final_pass_beam_size,
        "smartPolish": input.settings.stt.smart_polish,
        "activeTargetKind": input.settings.active_target.kind,
        "watchingEnabled": input.settings.watching_enabled,
        "devRecorder": input.settings.dev_recorder,
    });

    let manifest = DevFlagManifest {
        id: &id,
        timestamp: now.to_rfc3339(),
        status: "open",
        trigger: input.trigger,
        note: cleaned_note.as_deref(),
        git_head: current_git_head(),
        app_name,
        window_title: window_title.as_deref(),
        context_label,
        card_id: input.card_id,
        card_text: scrubbed_card_text.as_deref(),
        corrected_text: scrubbed_corrected_text.as_deref(),
        edit_diff: input.edit_diff,
        vad_threshold: input.settings.stt.vad_threshold,
        stt_model: &input.settings.stt.model,
        stt_streaming_model: input.settings.stt.streaming_model.as_deref(),
        audio_seconds,
        raw_rms,
        processed_rms,
        typed_text: scrubbed_typed_text.as_deref(),
        dropped_words: input
            .trace
            .map(|t| t.dropped_words.clone())
            .unwrap_or_default(),
        anomalies: input.trace.map(|t| t.anomalies.clone()).unwrap_or_default(),
        files: DevFlagFiles {
            raw_wav: raw_wav_path.as_ref().map(|p| p.to_string_lossy().to_string()),
            processed_wav: processed_wav_path
                .as_ref()
                .map(|p| p.to_string_lossy().to_string()),
            voice_note_wav: voice_note_wav_path
                .as_ref()
                .map(|p| p.to_string_lossy().to_string()),
            trace_json: trace_json_path
                .as_ref()
                .map(|p| p.to_string_lossy().to_string()),
            logs_txt: logs_path.to_string_lossy().to_string(),
        },
        settings_summary,
    };

    // Write manifest.json atomically last so external watchers (e.g. watch-repros) always
    // observe all sibling WAV/trace/log artifacts fully written on disk.
    let manifest_path = flag_dir.join("manifest.json");
    let manifest_tmp = flag_dir.join("manifest.json.tmp");
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    write_private_file(&manifest_tmp, &manifest_bytes)?;
    std::fs::rename(&manifest_tmp, &manifest_path)?;

    let timeline_path = timeline_path_for(base_dir, now);
    let timeline_flag = DevTimelineFlag {
        ts: now.to_rfc3339(),
        kind: "flag",
        id: &id,
        trigger: input.trigger,
        note: cleaned_note.as_deref(),
        app: app_name,
        context: context_label,
        typed_text: manifest.typed_text,
        corrected_text: manifest.corrected_text,
        edit_diff: manifest.edit_diff,
        dropped_words: manifest.dropped_words,
        anomalies: manifest.anomalies,
        audio_secs: audio_seconds,
        flag_dir: format!("flags/{id}"),
    };
    append_jsonl_line(&timeline_path, &timeline_flag)?;

    Ok(DevFlagSummary {
        id,
        flag_dir: flag_dir.to_string_lossy().to_string(),
        manifest_path: manifest_path.to_string_lossy().to_string(),
        raw_wav_path: raw_wav_path.map(|p| p.to_string_lossy().to_string()),
        processed_wav_path: processed_wav_path.map(|p| p.to_string_lossy().to_string()),
        voice_note_wav_path: voice_note_wav_path.map(|p| p.to_string_lossy().to_string()),
        note: cleaned_note,
        audio_seconds,
        timeline_path: timeline_path.to_string_lossy().to_string(),
    })
}

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if let Ok(md) = entry.metadata() {
            if md.is_file() {
                total = total.saturating_add(md.len());
            } else if md.is_dir() {
                total = total.saturating_add(dir_size_bytes(&p));
            }
        }
    }
    total
}

/// Prunes unflagged clips in `dev-recorder/clips/` by retention window and total disk cap (FIFO).
/// Never modifies `dev-recorder/flags/`.
pub fn prune_fifo_clips(base_dir: &Path, cfg: &DevRecorderConfig) -> std::io::Result<()> {
    let clips_dir = base_dir.join("clips");
    if !clips_dir.exists() {
        return Ok(());
    }
    let retention = Duration::from_secs(u64::from(cfg.clip_retention_mins.clamp(5, 1440)) * 60);
    let max_bytes = u64::from(cfg.max_clip_storage_mb.clamp(20, 2048)) * 1024 * 1024;
    let now = SystemTime::now();

    let mut entries: Vec<(SystemTime, PathBuf, u64)> = Vec::new();
    for entry in std::fs::read_dir(&clips_dir)?.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let modified = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        let size = dir_size_bytes(&path);
        entries.push((modified, path, size));
    }

    // Oldest first for deterministic FIFO eviction.
    entries.sort_by_key(|(mtime, _, _)| *mtime);

    let mut kept: Vec<(PathBuf, u64)> = Vec::with_capacity(entries.len());
    let mut total_bytes: u64 = 0;

    for (mtime, path, size) in entries {
        let expired = now
            .duration_since(mtime)
            .map(|age| age > retention)
            .unwrap_or(false);
        if expired {
            let _ = std::fs::remove_dir_all(&path);
        } else {
            total_bytes = total_bytes.saturating_add(size);
            kept.push((path, size));
        }
    }

    for (path, size) in kept {
        if total_bytes <= max_bytes {
            break;
        }
        let _ = std::fs::remove_dir_all(&path);
        total_bytes = total_bytes.saturating_sub(size);
    }

    Ok(())
}

fn prune_old_timelines(base_dir: &Path) -> std::io::Result<()> {
    let cutoff = Duration::from_secs(MAX_TIMELINE_DAYS * 86_400);
    let now = SystemTime::now();
    for entry in std::fs::read_dir(base_dir)?.flatten() {
        let path = entry.path();
        if !path.is_file() || path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
            continue;
        }
        if let Ok(mtime) = entry.metadata().and_then(|m| m.modified()) {
            if now.duration_since(mtime).map(|age| age > cutoff).unwrap_or(false) {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    Ok(())
}

pub fn clear_fifo_clips(base_dir: &Path) -> std::io::Result<()> {
    let clips_dir = base_dir.join("clips");
    if clips_dir.exists() {
        for entry in std::fs::read_dir(&clips_dir)?.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let _ = std::fs::remove_dir_all(&p);
            } else {
                let _ = std::fs::remove_file(&p);
            }
        }
    }
    Ok(())
}

/// Clears rolling FIFO clips AND daily `*.jsonl` utterance timelines while preserving
/// explicitly pinned `flags/` investigation bundles.
pub fn clear_fifo_clips_and_timelines(base_dir: &Path) -> std::io::Result<()> {
    clear_fifo_clips(base_dir)?;
    if base_dir.exists() {
        for entry in std::fs::read_dir(base_dir)?.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                let _ = std::fs::remove_file(&p);
            }
        }
    }
    Ok(())
}

pub fn compute_dev_recorder_stats(
    base_dir: &Path,
    cfg: &DevRecorderConfig,
    ring_active: bool,
    ring_seconds: f32,
    privacy_paused: bool,
) -> DevRecorderStats {
    let clips_dir = base_dir.join("clips");
    let flags_dir = base_dir.join("flags");

    let mut clip_count = 0usize;
    let mut total_clip_bytes = 0u64;
    if let Ok(entries) = std::fs::read_dir(&clips_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                clip_count += 1;
                total_clip_bytes = total_clip_bytes.saturating_add(dir_size_bytes(&p));
            }
        }
    }

    let mut flag_count = 0usize;
    if let Ok(entries) = std::fs::read_dir(&flags_dir) {
        for entry in entries.flatten() {
            if entry.path().is_dir() {
                flag_count += 1;
            }
        }
    }

    DevRecorderStats {
        enabled: effective_dev_recorder_enabled(cfg),
        env_override: is_env_dev_recorder_enabled(),
        ring_active,
        ring_seconds: (ring_seconds * 10.0).round() / 10.0,
        privacy_paused,
        clip_count,
        flag_count,
        total_clip_bytes,
        recorder_dir: base_dir.to_string_lossy().to_string(),
        today_timeline_path: timeline_path_for(base_dir, Utc::now())
            .to_string_lossy()
            .to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_speech(secs: f32) -> Vec<f32> {
        let len = (16_000.0 * secs) as usize;
        (0..len)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                (2.0 * std::f32::consts::PI * 300.0 * t).sin() * 0.08
            })
            .collect()
    }

    #[test]
    fn record_utterance_and_flag_write_dual_wavs_searchable_jsonl_and_preserve_flags_on_clear() {
        let tmp = std::env::temp_dir().join(format!("hud-dev-rec-test-{}", uuid::Uuid::new_v4()));
        let cfg = DevRecorderConfig {
            enabled: true,
            clip_retention_mins: 30,
            max_clip_storage_mb: 120,
            ..DevRecorderConfig::default()
        };
        let pcm = synthetic_speech(1.0);
        let dropped = vec!["colima".to_string()];

        record_dev_utterance(
            &tmp,
            &cfg,
            DevUtteranceInput {
                id_override: None,
                source: "live_dictation",
                app_name: "Orca",
                context_label: Some("computer-hud / main"),
                raw_transcript: "restart call lima",
                typed_text: Some("restart call lima"),
                final_text: "restart call lima",
                model: "base.en",
                vad_threshold: 0.025,
                dropped_words: &dropped,
                anomalies: &[],
                raw_pcm_16k: Some(&pcm),
                processed_pcm_16k: None,
            },
        )
        .expect("record utterance");

        let settings = AppSettings::default();
        let win = ActiveWindowInfo {
            app_name: "Orca".to_string(),
            window_title: "computer-hud".to_string(),
            context_label: Some("computer-hud / main".to_string()),
            ..Default::default()
        };
        let voice_note_pcm: Vec<f32> = (0..8_000)
            .map(|i| (i as f32 * 0.03).sin() * 0.08)
            .collect();
        let summary = save_dev_flag_bundle(
            &tmp,
            DevFlagInput {
                trigger: "hotkey",
                note: Some("dropped Colima"),
                window: Some(&win),
                settings: &settings,
                trace: None,
                raw_pcm_16k: Some(&pcm),
                fallback_processed_pcm_16k: None,
                voice_note_pcm_16k: Some(&voice_note_pcm),
                logs_override: Some("frozen trigger-time log line\n"),
                card_id: None,
                card_text: None,
                corrected_text: None,
                edit_diff: None,
            },
        )
        .expect("save flag bundle");

        assert!(Path::new(&summary.manifest_path).exists());
        assert!(!Path::new(&summary.flag_dir).join("manifest.json.tmp").exists());
        assert!(Path::new(summary.raw_wav_path.as_deref().unwrap()).exists());
        assert!(Path::new(summary.processed_wav_path.as_deref().unwrap()).exists());
        assert!(Path::new(summary.voice_note_wav_path.as_deref().unwrap()).exists());
        assert_eq!(summary.note.as_deref(), Some("dropped Colima"));
        let saved_logs = std::fs::read_to_string(Path::new(&summary.flag_dir).join("logs.txt"))
            .expect("read logs.txt");
        assert!(saved_logs.contains("frozen trigger-time log line"));

        let timeline = std::fs::read_to_string(&summary.timeline_path).expect("read jsonl");
        assert!(timeline.contains("\"kind\":\"utterance\""));
        assert!(timeline.contains("restart call lima"));
        assert!(timeline.contains("\"kind\":\"flag\""));
        assert!(timeline.contains("dropped Colima"));

        let stats_before = compute_dev_recorder_stats(&tmp, &cfg, true, 12.34, false);
        assert_eq!(stats_before.clip_count, 1);
        assert_eq!(stats_before.flag_count, 1);
        assert!(stats_before.total_clip_bytes > 0);

        clear_fifo_clips(&tmp).expect("clear fifo clips");
        let stats_after = compute_dev_recorder_stats(&tmp, &cfg, true, 12.34, false);
        assert_eq!(stats_after.clip_count, 0);
        assert_eq!(stats_after.flag_count, 1, "flags must never be cleared with clips");
        assert!(Path::new(&summary.timeline_path).exists());

        clear_fifo_clips_and_timelines(&tmp).expect("clear clips and timelines");
        assert!(
            !Path::new(&summary.timeline_path).exists(),
            "daily jsonl timelines must be deleted on clear_fifo_clips_and_timelines"
        );
        let stats_after_full = compute_dev_recorder_stats(&tmp, &cfg, true, 12.34, false);
        assert_eq!(stats_after_full.flag_count, 1, "pinned flags stay intact");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn save_dev_signal_bundle_uses_rolling_signals_pool_and_never_pollutes_flags() {
        let tmp = std::env::temp_dir().join(format!("hud-dev-sig-test-{}", uuid::Uuid::new_v4()));
        let settings = AppSettings::default();
        let win = ActiveWindowInfo {
            app_name: "Antigravity".to_string(),
            window_title: "computer-hud".to_string(),
            context_label: Some("computer-hud / main".to_string()),
            ..Default::default()
        };
        let pcm = synthetic_speech(0.5);

        // Save 1 explicit manual flag first so we can prove signals never touch flags/.
        let manual_flag = save_dev_flag_bundle(
            &tmp,
            DevFlagInput {
                trigger: "hotkey",
                note: Some("explicit user bug"),
                window: Some(&win),
                settings: &settings,
                trace: None,
                raw_pcm_16k: Some(&pcm),
                fallback_processed_pcm_16k: None,
                voice_note_pcm_16k: None,
                logs_override: None,
                card_id: None,
                card_text: None,
                corrected_text: None,
                edit_diff: None,
            },
        )
        .expect("save manual flag");

        let sig1 = save_dev_signal_bundle(
            &tmp,
            DevSignalInput {
                trigger: "auto_missed_submit",
                utterance_id: Some("utt-1"),
                source: Some("always_on_idle_standby"),
                note: Some("manual Return after standby"),
                window: Some(&win),
                settings: &settings,
                trace: None,
                raw_pcm_16k: Some(&pcm),
                fallback_processed_pcm_16k: None,
                typed_text: "what files are in this repo",
                delay_ms: 2_400,
                backspaces: 0,
                word_deletes: 0,
                undos: 0,
            },
        )
        .expect("save sig1");
        assert!(sig1.rel_signal_dir.starts_with("signals/sig-"));
        assert!(Path::new(&sig1.manifest_path).exists());

        // Ensure sig1 did NOT create a second entry in flags/.
        let flag_entries: Vec<_> = std::fs::read_dir(tmp.join("flags"))
            .expect("read flags dir")
            .flatten()
            .collect();
        assert_eq!(flag_entries.len(), 1, "signals must never write into flags/");

        // Sleep briefly so mtime ordering is distinct, then save sig2 and prune to a tiny byte cap.
        std::thread::sleep(Duration::from_millis(20));
        let sig2 = save_dev_signal_bundle(
            &tmp,
            DevSignalInput {
                trigger: "auto_heavy_backspace",
                utterance_id: Some("utt-2"),
                source: Some("live_dictation"),
                note: Some("6 backspaces"),
                window: Some(&win),
                settings: &settings,
                trace: None,
                raw_pcm_16k: Some(&pcm),
                fallback_processed_pcm_16k: None,
                typed_text: "wrong words here",
                delay_ms: 1_200,
                backspaces: 6,
                word_deletes: 0,
                undos: 0,
            },
        )
        .expect("save sig2");

        let sig2_size = dir_size_bytes(Path::new(&sig2.signal_dir));
        prune_fifo_signals_with_cap(&tmp, Duration::from_secs(3600), sig2_size + 512)
            .expect("prune signals fifo");
        assert!(
            !Path::new(&sig1.signal_dir).exists(),
            "oldest signal should be evicted under disk cap"
        );
        assert!(
            Path::new(&sig2.signal_dir).exists(),
            "newest signal should remain within disk cap"
        );
        assert!(
            Path::new(&manual_flag.flag_dir).exists(),
            "manual flag bundle must remain untouched by signal pruning"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
