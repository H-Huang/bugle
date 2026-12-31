//! Dedicated Voice Training Data Inspector window and Tauri IPC commands.
//!
//! Opens a full-size native Tauri window (`?view=voice-inspector`) so users can
//! audit, play back, edit, exclude, or delete local voice training samples
//! without exposing private WAV recordings over a localhost HTTP server.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use desktop_core::personal_lora;
use perception::voice_dataset::{
    read_wav_file_base64_within_roots, VoiceClipRecord, VoiceDatasetStore, VoiceLabelQuality,
};
use serde::{Deserialize, Serialize};
use tauri::{Emitter, Manager, State, WebviewUrl, WebviewWindowBuilder};

use crate::AppState;

pub const DATA_EXPLORER_WINDOW_LABEL: &str = "data-explorer";
const AUDIT_CACHE_FILENAME: &str = "audit-cache.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceInspectorHygiene {
    pub status: String,
    #[serde(default)]
    pub reasons: Vec<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(alias = "raw_duration_secs", default)]
    pub raw_duration_secs: f64,
    #[serde(alias = "trimmed_duration_secs", default)]
    pub trimmed_duration_secs: f64,
    #[serde(alias = "speech_rms", default)]
    pub speech_rms: f64,
    #[serde(alias = "peak_rms", default)]
    pub peak_rms: f64,
    #[serde(alias = "word_count", default)]
    pub word_count: usize,
    #[serde(alias = "words_per_sec", default)]
    pub words_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceInspectorClip {
    pub clip_id: String,
    pub source: String,
    pub audio_path: String,
    pub quality: String,
    /// One of `"clean" | "needs_review" | "quarantined" | "duplicate" | "excluded" | "unaudited"`.
    pub status: String,
    pub duplicate_of: Option<String>,
    pub timestamp: Option<String>,
    pub app_category: Option<String>,
    pub duration_secs: f64,
    pub raw_text: Option<String>,
    pub reference_text: String,
    pub base_hypothesis: Option<String>,
    pub wer: Option<f64>,
    pub cer: Option<f64>,
    pub excluded_from_training: bool,
    pub excluded_from_pseudo: bool,
    pub exclusion_reason: Option<String>,
    pub reasons: Vec<String>,
    pub warnings: Vec<String>,
    pub hygiene: Option<VoiceInspectorHygiene>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct VoiceInspectorCounts {
    pub total: usize,
    pub ready: usize,
    pub gold: usize,
    pub needs_review: usize,
    pub quarantined: usize,
    pub excluded: usize,
    pub duplicates: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceInspectorState {
    pub audited_at: Option<String>,
    pub audit_model: Option<String>,
    pub trainer_available: bool,
    pub include_dev_recorder: bool,
    pub counts: VoiceInspectorCounts,
    pub clips: Vec<VoiceInspectorClip>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CachedAuditEntry {
    clip_id: String,
    audio_path: String,
    source: String,
    quality: String,
    status: String,
    duplicate_of: Option<String>,
    reference_text: String,
    base_hypothesis: Option<String>,
    wer: Option<f64>,
    cer: Option<f64>,
    hygiene: Option<VoiceInspectorHygiene>,
    #[serde(default)]
    reasons: Vec<String>,
    #[serde(default)]
    warnings: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CachedAuditReport {
    audited_at: Option<String>,
    model: Option<String>,
    #[serde(default)]
    samples: Vec<CachedAuditEntry>,
}

fn quality_str(q: &VoiceLabelQuality) -> &'static str {
    match q {
        VoiceLabelQuality::GoldUserEdit => "gold_user_edit",
        VoiceLabelQuality::SilverLlmPolish => "silver_llm_polish",
        VoiceLabelQuality::PseudoLargeModel => "pseudo_large_model",
    }
}

fn audit_cache_path(voice_dataset_root: &Path) -> PathBuf {
    voice_dataset_root.join(AUDIT_CACHE_FILENAME)
}

fn allowed_dataset_roots(voice_dataset_root: &Path, dev_recorder_root: &Path) -> Vec<PathBuf> {
    vec![
        voice_dataset_root.to_path_buf(),
        dev_recorder_root.to_path_buf(),
    ]
}

fn validate_inside_root(path: &Path, root: &Path) -> Result<PathBuf, String> {
    let canonical_root = root
        .canonicalize()
        .map_err(|e| format!("Dataset root unavailable ({}): {e}", root.display()))?;
    let canonical_target = path
        .canonicalize()
        .map_err(|e| format!("File not found ({}): {e}", path.display()))?;
    if !canonical_target.starts_with(&canonical_root) {
        return Err("Refused to access file outside local Bugle dataset root".to_string());
    }
    Ok(canonical_target)
}

fn read_cached_audit(voice_dataset_root: &Path) -> Option<CachedAuditReport> {
    let path = audit_cache_path(voice_dataset_root);
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str::<CachedAuditReport>(&text).ok()
}

fn resolve_voice_clip_abs_path(voice_dataset_root: &Path, rel_or_abs: &str) -> PathBuf {
    let p = Path::new(rel_or_abs);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        voice_dataset_root.join(p)
    }
}

fn dev_recorder_sidecar_path(audio_path: &Path, source: &str) -> Option<PathBuf> {
    let parent = audio_path.parent()?;
    match source {
        "dev_recorder_flag" => Some(parent.join("manifest.json")),
        "dev_recorder_clip" => Some(parent.join("meta.json")),
        _ => None,
    }
}

#[derive(Debug, Default)]
struct DevRecorderSidecarState {
    text: Option<String>,
    has_user_correction: bool,
    excluded: bool,
    reason: Option<String>,
    timestamp: Option<String>,
}

fn parse_sidecar_timestamp(val: &serde_json::Value) -> Option<String> {
    let field = val
        .get("timestamp")
        .or_else(|| val.get("ts"))
        .or_else(|| val.get("createdAt"))
        .or_else(|| val.get("created_at"))?;
    if let Some(s) = field.as_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return None;
        }
        return chrono::DateTime::parse_from_rfc3339(trimmed)
            .ok()
            .map(|dt| dt.with_timezone(&chrono::Utc).to_rfc3339())
            .or_else(|| Some(trimmed.to_string()));
    }
    if let Some(ms) = field.as_i64() {
        return chrono::DateTime::<chrono::Utc>::from_timestamp_millis(ms)
            .map(|dt| dt.to_rfc3339());
    }
    None
}

fn file_mtime_rfc3339(path: &Path) -> Option<String> {
    let modified = fs::metadata(path).ok()?.modified().ok()?;
    Some(chrono::DateTime::<chrono::Utc>::from(modified).to_rfc3339())
}

fn read_dev_recorder_sidecar_state(
    audio_path: &Path,
    source: &str,
) -> Option<DevRecorderSidecarState> {
    let sidecar = dev_recorder_sidecar_path(audio_path, source)?;
    let raw = fs::read_to_string(sidecar).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let explicit_correction = val
        .get("correctedText")
        .or_else(|| val.get("userCorrectedText"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let has_user_correction = explicit_correction.is_some();
    let text = explicit_correction.or_else(|| {
        val.get("finalText")
            .or_else(|| val.get("typedText"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    });
    let excluded = val
        .get("excludedFromTraining")
        .or_else(|| val.get("excluded_from_training"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let reason = val
        .get("exclusionReason")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let timestamp = parse_sidecar_timestamp(&val);
    Some(DevRecorderSidecarState {
        text,
        has_user_correction,
        excluded,
        reason,
        timestamp,
    })
}

fn effective_record_text(rec: &VoiceClipRecord) -> String {
    rec.user_corrected_text
        .as_deref()
        .or(rec.polished_text.as_deref())
        .unwrap_or(&rec.raw_final_text)
        .trim()
        .to_string()
}

fn status_sort_rank(status: &str) -> u8 {
    match status {
        "needs_review" => 0,
        "quarantined" => 1,
        "unaudited" => 2,
        "clean" => 3,
        "excluded" => 4,
        "duplicate" => 5,
        _ => 6,
    }
}

pub fn build_inspector_state_from_roots(
    dataset: &VoiceDatasetStore,
    dev_recorder_root: &Path,
    include_dev_recorder: bool,
    trainer_available: bool,
) -> VoiceInspectorState {
    let voice_root = dataset.root_dir().to_path_buf();
    let cached = read_cached_audit(&voice_root);

    let mut audit_by_id: HashMap<String, CachedAuditEntry> = HashMap::new();
    let mut dev_audit_entries: Vec<CachedAuditEntry> = Vec::new();
    if let Some(ref rep) = cached {
        for entry in &rep.samples {
            if entry.source == "voice_dataset" {
                audit_by_id.insert(entry.clip_id.clone(), entry.clone());
            } else if include_dev_recorder
                && matches!(
                    entry.source.as_str(),
                    "dev_recorder_clip" | "dev_recorder_flag"
                )
            {
                dev_audit_entries.push(entry.clone());
            }
        }
    }

    let mut clips: Vec<VoiceInspectorClip> = Vec::new();

    for rec in dataset.list_clips() {
        let abs_audio = resolve_voice_clip_abs_path(&voice_root, &rec.audio_path);
        if !abs_audio.is_file() {
            continue;
        }
        let ref_text = effective_record_text(&rec);
        let q_str = quality_str(&rec.label_quality).to_string();
        let audit_opt = audit_by_id.remove(&rec.id);

        let is_excluded = rec.excluded_from_training
            || (rec.excluded_from_pseudo && rec.label_quality != VoiceLabelQuality::GoldUserEdit);

        let (base_status, duplicate_of, base_hypothesis, wer, cer, reasons, warnings, hygiene) =
            if let Some(ae) = audit_opt {
                (
                    ae.status,
                    ae.duplicate_of,
                    ae.base_hypothesis,
                    ae.wer,
                    ae.cer,
                    ae.reasons,
                    ae.warnings,
                    ae.hygiene,
                )
            } else {
                (
                    "unaudited".to_string(),
                    None,
                    None,
                    None,
                    None,
                    Vec::new(),
                    Vec::new(),
                    None,
                )
            };

        let status = if is_excluded {
            "excluded".to_string()
        } else {
            base_status
        };

        clips.push(VoiceInspectorClip {
            clip_id: rec.id.clone(),
            source: "voice_dataset".to_string(),
            audio_path: abs_audio.to_string_lossy().to_string(),
            quality: q_str,
            status,
            duplicate_of,
            timestamp: Some(rec.timestamp.to_rfc3339()),
            app_category: Some(rec.app_category.clone()),
            duration_secs: (rec.duration_ms as f64) / 1000.0,
            raw_text: Some(rec.raw_final_text.clone()),
            reference_text: ref_text,
            base_hypothesis,
            wer,
            cer,
            excluded_from_training: rec.excluded_from_training,
            excluded_from_pseudo: rec.excluded_from_pseudo,
            exclusion_reason: rec.exclusion_reason.clone(),
            reasons,
            warnings,
            hygiene,
        });
    }

    if include_dev_recorder {
        for ae in dev_audit_entries {
            let abs_audio = PathBuf::from(&ae.audio_path);
            if validate_inside_root(&abs_audio, dev_recorder_root).is_err() {
                continue;
            }
            let sidecar = read_dev_recorder_sidecar_state(&abs_audio, &ae.source)
                .unwrap_or_default();
            let reference_text = sidecar.text.unwrap_or_else(|| ae.reference_text.clone());
            let quality = if sidecar.has_user_correction {
                "gold_user_edit".to_string()
            } else {
                ae.quality
            };
            let duration_secs = ae
                .hygiene
                .as_ref()
                .map(|h| h.raw_duration_secs)
                .unwrap_or(0.0);
            let status = if sidecar.excluded {
                "excluded".to_string()
            } else {
                ae.status.clone()
            };
            let timestamp = sidecar
                .timestamp
                .or_else(|| file_mtime_rfc3339(&abs_audio));
            clips.push(VoiceInspectorClip {
                clip_id: ae.clip_id,
                source: ae.source,
                audio_path: abs_audio.to_string_lossy().to_string(),
                quality,
                status,
                duplicate_of: ae.duplicate_of,
                timestamp,
                app_category: None,
                duration_secs,
                raw_text: None,
                reference_text,
                base_hypothesis: ae.base_hypothesis,
                wer: ae.wer,
                cer: ae.cer,
                excluded_from_training: sidecar.excluded,
                excluded_from_pseudo: false,
                exclusion_reason: sidecar.reason,
                reasons: ae.reasons,
                warnings: ae.warnings,
                hygiene: ae.hygiene,
            });
        }
    }

    clips.sort_by(|a, b| {
        status_sort_rank(&a.status)
            .cmp(&status_sort_rank(&b.status))
            .then_with(|| b.timestamp.cmp(&a.timestamp))
            .then_with(|| a.clip_id.cmp(&b.clip_id))
    });

    let mut counts = VoiceInspectorCounts {
        total: clips.len(),
        ..Default::default()
    };
    for c in &clips {
        match c.status.as_str() {
            "clean" | "unaudited" => {
                counts.ready += 1;
                if c.quality == "gold_user_edit" {
                    counts.gold += 1;
                }
            }
            "needs_review" => {
                counts.ready += 1;
                counts.needs_review += 1;
                if c.quality == "gold_user_edit" {
                    counts.gold += 1;
                }
            }
            "quarantined" => counts.quarantined += 1,
            "excluded" => counts.excluded += 1,
            "duplicate" => counts.duplicates += 1,
            _ => {}
        }
    }

    VoiceInspectorState {
        audited_at: cached.as_ref().and_then(|c| c.audited_at.clone()),
        audit_model: cached.as_ref().and_then(|c| c.model.clone()),
        trainer_available,
        include_dev_recorder,
        counts,
        clips,
    }
}

fn update_dev_recorder_sidecar(
    audio_path: &Path,
    source: &str,
    dev_recorder_root: &Path,
    corrected_text: Option<String>,
    excluded_from_training: Option<bool>,
    exclusion_reason: Option<String>,
) -> Result<(), String> {
    let canonical_audio = validate_inside_root(audio_path, dev_recorder_root)?;
    let sidecar = dev_recorder_sidecar_path(&canonical_audio, source)
        .ok_or_else(|| format!("Unsupported dev-recorder source: {source}"))?;
    let canonical_sidecar = validate_inside_root(&sidecar, dev_recorder_root)?;
    let raw = fs::read_to_string(&canonical_sidecar)
        .map_err(|e| format!("Failed to read sidecar metadata: {e}"))?;
    let mut val: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| format!("Failed to parse sidecar metadata: {e}"))?;
    let Some(obj) = val.as_object_mut() else {
        return Err("Sidecar metadata is not a JSON object".to_string());
    };
    if let Some(text) = corrected_text {
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            obj.insert(
                "correctedText".to_string(),
                serde_json::Value::String(trimmed.to_string()),
            );
        }
    }
    if let Some(excl) = excluded_from_training {
        if excl {
            obj.insert(
                "excludedFromTraining".to_string(),
                serde_json::Value::Bool(true),
            );
            let reason = exclusion_reason
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "user_excluded".to_string());
            obj.insert(
                "exclusionReason".to_string(),
                serde_json::Value::String(reason),
            );
        } else {
            obj.remove("excludedFromTraining");
            obj.remove("excluded_from_training");
            obj.remove("exclusionReason");
        }
    }
    let serialized = serde_json::to_string_pretty(&val)
        .map_err(|e| format!("Failed to serialize sidecar metadata: {e}"))?;
    fs::write(&canonical_sidecar, format!("{serialized}\n"))
        .map_err(|e| format!("Failed to save sidecar metadata: {e}"))?;
    Ok(())
}

fn delete_dev_recorder_bundle(
    audio_path: &Path,
    dev_recorder_root: &Path,
) -> Result<bool, String> {
    let canonical_audio = validate_inside_root(audio_path, dev_recorder_root)?;
    let bundle_dir = canonical_audio
        .parent()
        .ok_or_else(|| "Invalid dev-recorder audio path".to_string())?;
    let canonical_root = dev_recorder_root
        .canonicalize()
        .map_err(|e| format!("Dev recorder root unavailable: {e}"))?;
    if !bundle_dir.starts_with(&canonical_root) || bundle_dir == canonical_root {
        return Err("Refused to delete directory outside dev-recorder bundle".to_string());
    }
    // Ensure we only delete an individual clip/flag leaf folder (under `clips/` or `flags/`).
    let parent_name = bundle_dir
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if !matches!(parent_name, "clips" | "flags") {
        return Err("Refused to delete non-bundle dev-recorder path".to_string());
    }
    fs::remove_dir_all(bundle_dir)
        .map_err(|e| format!("Failed to delete dev-recorder bundle: {e}"))?;
    Ok(true)
}

fn normalize_explorer_section(section: Option<String>) -> &'static str {
    match section.as_deref().map(str::trim).unwrap_or("overview") {
        "voice" | "voiceDataset" | "voice_dataset" | "dictationRepros" | "personalLora" => "voice",
        "timeline" | "activity" | "activityLog" | "dictationTraces" => "timeline",
        "database" | "db" | "dashcam" | "transcriptSessions" | "devRecorder" => "database",
        "episodes" | "work_episodes" => "episodes",
        _ => "overview",
    }
}

#[tauri::command]
pub async fn open_local_data_explorer(
    app: tauri::AppHandle,
    section: Option<String>,
) -> Result<(), String> {
    let target_section = normalize_explorer_section(section);
    if let Some(existing) = app.get_webview_window(DATA_EXPLORER_WINDOW_LABEL) {
        let _ = existing.unminimize();
        let _ = existing.show();
        let _ = existing.set_focus();
        let _ = app.emit_to(
            DATA_EXPLORER_WINDOW_LABEL,
            "data-explorer-section",
            target_section,
        );
        return Ok(());
    }

    let url = format!("index.html?view=data-explorer&section={target_section}");
    WebviewWindowBuilder::new(
        &app,
        DATA_EXPLORER_WINDOW_LABEL,
        WebviewUrl::App(url.into()),
    )
    .title("Bugle — Local Personal Data")
    .inner_size(1180.0, 780.0)
    .min_inner_size(880.0, 580.0)
    .resizable(true)
    .decorations(true)
    .center()
    .build()
    .map_err(|e| format!("Failed to open Local Personal Data window: {e}"))?;

    Ok(())
}

#[tauri::command]
pub async fn open_voice_dataset_inspector(app: tauri::AppHandle) -> Result<(), String> {
    open_local_data_explorer(app, Some("voice".to_string())).await
}

#[tauri::command]
pub async fn get_voice_dataset_inspector_state(
    state: State<'_, AppState>,
    include_dev_recorder: Option<bool>,
) -> Result<VoiceInspectorState, String> {
    let dataset = state.inner().voice_dataset.clone();
    let default_dev_rec = {
        let s = state.inner().settings.read();
        s.dev_recorder.enabled
    };
    let inc_dev = include_dev_recorder.unwrap_or(default_dev_rec);
    let dev_rec_root = crate::dashcam::dev_recorder::dev_recorder_dir();

    tokio::task::spawn_blocking(move || {
        let trainer_available = personal_lora::discover_trainer_command().is_some();
        build_inspector_state_from_roots(&dataset, &dev_rec_root, inc_dev, trainer_available)
    })
    .await
    .map_err(|e| format!("Voice dataset inspector worker error: {e}"))
}

#[tauri::command]
pub async fn run_voice_dataset_audit(
    state: State<'_, AppState>,
    include_dev_recorder: Option<bool>,
) -> Result<VoiceInspectorState, String> {
    let dataset = state.inner().voice_dataset.clone();
    let default_dev_rec = {
        let s = state.inner().settings.read();
        s.dev_recorder.enabled
    };
    let inc_dev = include_dev_recorder.unwrap_or(default_dev_rec);
    let dev_rec_root = crate::dashcam::dev_recorder::dev_recorder_dir();
    let cache_path = audit_cache_path(dataset.root_dir());

    tokio::task::spawn_blocking(move || -> Result<VoiceInspectorState, String> {
        let trainer = personal_lora::discover_trainer_command().ok_or_else(|| {
            "Standalone trainer (`tools/voice-lora` + `uv` or `voice-lora` on PATH) was not found."
                .to_string()
        })?;
        let mut args = vec![
            "parakeet".to_string(),
            "audit".to_string(),
            "--json".to_string(),
            "--output-json".to_string(),
            cache_path.to_string_lossy().to_string(),
        ];
        if inc_dev {
            args.push("--include-dev-recorder".to_string());
        }
        let output = trainer
            .build_command(&args)
            .output()
            .map_err(|e| format!("Failed to run voice dataset audit: {e}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let tail: String = stderr
                .lines()
                .rev()
                .take(8)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("\n");
            return Err(format!(
                "Voice dataset audit failed (exit {:?}): {}",
                output.status.code(),
                tail
            ));
        }

        Ok(build_inspector_state_from_roots(
            &dataset,
            &dev_rec_root,
            inc_dev,
            true,
        ))
    })
    .await
    .map_err(|e| format!("Voice dataset audit worker error: {e}"))?
}

#[tauri::command]
pub async fn read_voice_inspector_wav(
    state: State<'_, AppState>,
    audio_path: String,
) -> Result<String, String> {
    let voice_root = state.inner().voice_dataset.root_dir().to_path_buf();
    let dev_rec_root = crate::dashcam::dev_recorder::dev_recorder_dir();
    let target = PathBuf::from(audio_path);

    tokio::task::spawn_blocking(move || {
        let roots = allowed_dataset_roots(&voice_root, &dev_rec_root);
        read_wav_file_base64_within_roots(&target, &roots)
            .map_err(|e| format!("Failed to read clip audio: {e}"))
    })
    .await
    .map_err(|e| format!("Audio reader worker error: {e}"))?
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn update_voice_inspector_clip(
    state: State<'_, AppState>,
    clip_id: String,
    source: String,
    audio_path: String,
    corrected_text: Option<String>,
    excluded_from_training: Option<bool>,
    exclusion_reason: Option<String>,
    include_dev_recorder: Option<bool>,
) -> Result<VoiceInspectorState, String> {
    let dataset = state.inner().voice_dataset.clone();
    let default_dev_rec = {
        let s = state.inner().settings.read();
        s.dev_recorder.enabled
    };
    let inc_dev = include_dev_recorder.unwrap_or(default_dev_rec);
    let dev_rec_root = crate::dashcam::dev_recorder::dev_recorder_dir();

    tokio::task::spawn_blocking(move || -> Result<VoiceInspectorState, String> {
        if source == "voice_dataset" {
            let updated = dataset
                .update_clip_review(
                    &clip_id,
                    corrected_text,
                    excluded_from_training,
                    exclusion_reason,
                )
                .map_err(|e| format!("Failed to update voice clip: {e}"))?;
            if updated.is_none() {
                return Err(format!("Voice clip not found: {clip_id}"));
            }
        } else {
            update_dev_recorder_sidecar(
                Path::new(&audio_path),
                &source,
                &dev_rec_root,
                corrected_text,
                excluded_from_training,
                exclusion_reason,
            )?;
        }

        let trainer_available = personal_lora::discover_trainer_command().is_some();
        Ok(build_inspector_state_from_roots(
            &dataset,
            &dev_rec_root,
            inc_dev,
            trainer_available,
        ))
    })
    .await
    .map_err(|e| format!("Clip update worker error: {e}"))?
}

#[tauri::command]
pub async fn delete_voice_inspector_clip(
    state: State<'_, AppState>,
    clip_id: String,
    source: String,
    audio_path: String,
    include_dev_recorder: Option<bool>,
) -> Result<VoiceInspectorState, String> {
    let dataset = state.inner().voice_dataset.clone();
    let default_dev_rec = {
        let s = state.inner().settings.read();
        s.dev_recorder.enabled
    };
    let inc_dev = include_dev_recorder.unwrap_or(default_dev_rec);
    let dev_rec_root = crate::dashcam::dev_recorder::dev_recorder_dir();

    tokio::task::spawn_blocking(move || -> Result<VoiceInspectorState, String> {
        if source == "voice_dataset" {
            dataset
                .delete_clip(&clip_id)
                .map_err(|e| format!("Failed to delete voice clip: {e}"))?;
        } else {
            delete_dev_recorder_bundle(Path::new(&audio_path), &dev_rec_root)?;
        }

        let trainer_available = personal_lora::discover_trainer_command().is_some();
        Ok(build_inspector_state_from_roots(
            &dataset,
            &dev_rec_root,
            inc_dev,
            trainer_available,
        ))
    })
    .await
    .map_err(|e| format!("Clip delete worker error: {e}"))?
}

#[tauri::command]
pub async fn bulk_exclude_quarantined_clips(
    state: State<'_, AppState>,
    include_dev_recorder: Option<bool>,
) -> Result<VoiceInspectorState, String> {
    let dataset = state.inner().voice_dataset.clone();
    let default_dev_rec = {
        let s = state.inner().settings.read();
        s.dev_recorder.enabled
    };
    let inc_dev = include_dev_recorder.unwrap_or(default_dev_rec);
    let dev_rec_root = crate::dashcam::dev_recorder::dev_recorder_dir();

    tokio::task::spawn_blocking(move || -> Result<VoiceInspectorState, String> {
        let trainer_available = personal_lora::discover_trainer_command().is_some();
        let current =
            build_inspector_state_from_roots(&dataset, &dev_rec_root, inc_dev, trainer_available);
        for clip in &current.clips {
            if clip.status != "quarantined" {
                continue;
            }
            let reason = if clip.reasons.is_empty() {
                "audit_quarantined".to_string()
            } else {
                clip.reasons.join(",")
            };
            if clip.source == "voice_dataset" {
                let _ = dataset.update_clip_review(&clip.clip_id, None, Some(true), Some(reason));
            } else {
                let _ = update_dev_recorder_sidecar(
                    Path::new(&clip.audio_path),
                    &clip.source,
                    &dev_rec_root,
                    None,
                    Some(true),
                    Some(reason),
                );
            }
        }
        Ok(build_inspector_state_from_roots(
            &dataset,
            &dev_rec_root,
            inc_dev,
            trainer_available,
        ))
    })
    .await
    .map_err(|e| format!("Bulk exclude worker error: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use perception::voice_dataset::NewVoiceClipInput;
    use uuid::Uuid;

    fn temp_roots() -> (PathBuf, VoiceDatasetStore, PathBuf) {
        let base = std::env::temp_dir().join(format!("bugle-vi-test-{}", Uuid::new_v4()));
        let voice_dir = base.join("voice-dataset");
        let dev_dir = base.join("dev-recorder");
        fs::create_dir_all(&voice_dir).unwrap();
        fs::create_dir_all(&dev_dir).unwrap();
        (base, VoiceDatasetStore::new(voice_dir), dev_dir)
    }

    #[test]
    fn merges_live_clips_with_audit_cache_and_honors_exclusions() {
        let (base, store, dev_dir) = temp_roots();
        let id = store
            .save_clip(NewVoiceClipInput {
                pcm_16k: vec![0.1_f32; 32_000],
                speaker_id: "local-user".to_string(),
                language: "en".to_string(),
                streaming_model: None,
                final_model: "parakeet-tdt-0.6b-v2".to_string(),
                beam_size: 1,
                raw_streaming_text: None,
                raw_final_text: "Lets commitand push.".to_string(),
                polished_text: None,
                avg_token_prob: Some(0.95),
                min_token_prob: Some(0.8),
                initial_prompt_used: None,
                app_category: "code".to_string(),
                max_storage_mb: 100,
            })
            .unwrap()
            .unwrap();

        let clip_abs = resolve_voice_clip_abs_path(
            store.root_dir(),
            &store.list_clips()[0].audio_path,
        );
        let cache_json = serde_json::json!({
            "auditedAt": "2026-12-29T22:00:00Z",
            "model": "parakeet-tdt-0.6b-v2",
            "samples": [{
                "clipId": id,
                "audioPath": clip_abs.to_string_lossy(),
                "source": "voice_dataset",
                "quality": "pseudo_large_model",
                "status": "needs_review",
                "duplicateOf": null,
                "referenceText": "Lets commitand push.",
                "baseHypothesis": "Let's commit and push.",
                "wer": 0.25,
                "cer": 0.08,
                "reasons": [],
                "warnings": ["whitespace_typo_suspect"]
            }]
        });
        fs::write(
            audit_cache_path(store.root_dir()),
            serde_json::to_string_pretty(&cache_json).unwrap(),
        )
        .unwrap();

        let st = build_inspector_state_from_roots(&store, &dev_dir, false, true);
        assert_eq!(st.counts.total, 1);
        assert_eq!(st.counts.needs_review, 1);
        assert_eq!(st.clips[0].status, "needs_review");
        assert_eq!(
            st.clips[0].base_hypothesis.as_deref(),
            Some("Let's commit and push.")
        );

        // Excluding flips effective status to "excluded" immediately without re-running audit.
        store
            .update_clip_review(&id, None, Some(true), Some("bad_clip".to_string()))
            .unwrap();
        let st2 = build_inspector_state_from_roots(&store, &dev_dir, false, true);
        assert_eq!(st2.counts.excluded, 1);
        assert_eq!(st2.counts.needs_review, 0);
        assert_eq!(st2.clips[0].status, "excluded");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn sidecar_update_and_path_containment_block_escape_attempts() {
        let (base, _store, dev_dir) = temp_roots();
        let outside_file = base.join("outside.wav");
        fs::write(&outside_file, b"not-a-wav").unwrap();
        assert!(validate_inside_root(&outside_file, &dev_dir).is_err());

        let flag_dir = dev_dir.join("flags").join("flag-1");
        fs::create_dir_all(&flag_dir).unwrap();
        let wav = flag_dir.join("processed.wav");
        let manifest = flag_dir.join("manifest.json");
        fs::write(&wav, b"RIFF").unwrap();
        fs::write(
            &manifest,
            r#"{"id":"flag-1","timestamp":"2026-12-30T18:15:00Z","correctedText":"Old text","note":"keep me"}"#,
        )
        .unwrap();

        update_dev_recorder_sidecar(
            &wav,
            "dev_recorder_flag",
            &dev_dir,
            Some("New clean text".to_string()),
            Some(true),
            Some("truncated".to_string()),
        )
        .unwrap();

        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&manifest).unwrap()).unwrap();
        assert_eq!(parsed["correctedText"], "New clean text");
        assert_eq!(parsed["excludedFromTraining"], true);
        assert_eq!(parsed["note"], "keep me");

        let sidecar = read_dev_recorder_sidecar_state(&wav, "dev_recorder_flag").unwrap();
        assert_eq!(sidecar.text.as_deref(), Some("New clean text"));
        assert!(sidecar.has_user_correction);
        assert!(sidecar.excluded);
        assert_eq!(sidecar.reason.as_deref(), Some("truncated"));
        assert_eq!(
            sidecar.timestamp.as_deref(),
            Some("2026-12-30T18:15:00+00:00")
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn dev_recorder_clips_populate_timestamp_from_sidecar_or_mtime_fallback() {
        let (base, store, dev_dir) = temp_roots();
        let clip_dir = dev_dir.join("clips").join("clip-with-ts");
        let fallback_dir = dev_dir.join("flags").join("flag-no-ts");
        fs::create_dir_all(&clip_dir).unwrap();
        fs::create_dir_all(&fallback_dir).unwrap();

        let clip_wav = clip_dir.join("processed.wav");
        let flag_wav = fallback_dir.join("processed.wav");
        fs::write(&clip_wav, b"RIFF").unwrap();
        fs::write(&flag_wav, b"RIFF").unwrap();
        fs::write(
            clip_dir.join("meta.json"),
            r#"{"ts":"2026-12-28T14:22:10Z","finalText":"Check clip timestamp."}"#,
        )
        .unwrap();
        fs::write(
            fallback_dir.join("manifest.json"),
            r#"{"id":"flag-no-ts","typedText":"Fallback mtime timestamp."}"#,
        )
        .unwrap();

        let cache_json = serde_json::json!({
            "auditedAt": "2026-12-31T10:00:00Z",
            "model": "parakeet-tdt-0.6b-v2",
            "samples": [
                {
                    "clipId": "clip-with-ts",
                    "audioPath": clip_wav.to_string_lossy(),
                    "source": "dev_recorder_clip",
                    "quality": "pseudo_large_model",
                    "status": "clean",
                    "duplicateOf": null,
                    "referenceText": "Check clip timestamp.",
                    "baseHypothesis": "Check clip timestamp.",
                    "wer": 0.0,
                    "cer": 0.0,
                    "reasons": [],
                    "warnings": []
                },
                {
                    "clipId": "flag-no-ts",
                    "audioPath": flag_wav.to_string_lossy(),
                    "source": "dev_recorder_flag",
                    "quality": "gold_user_edit",
                    "status": "clean",
                    "duplicateOf": null,
                    "referenceText": "Fallback mtime timestamp.",
                    "baseHypothesis": "Fallback mtime timestamp.",
                    "wer": 0.0,
                    "cer": 0.0,
                    "reasons": [],
                    "warnings": []
                }
            ]
        });
        fs::write(
            audit_cache_path(store.root_dir()),
            serde_json::to_string_pretty(&cache_json).unwrap(),
        )
        .unwrap();

        let st = build_inspector_state_from_roots(&store, &dev_dir, true, true);
        let by_id: HashMap<&str, &VoiceInspectorClip> = st
            .clips
            .iter()
            .map(|c| (c.clip_id.as_str(), c))
            .collect();
        assert_eq!(
            by_id["clip-with-ts"].timestamp.as_deref(),
            Some("2026-12-28T14:22:10+00:00")
        );
        assert!(
            by_id["flag-no-ts"]
                .timestamp
                .as_deref()
                .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                .is_some(),
            "expected valid RFC3339 mtime fallback when sidecar lacks timestamp"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn normalize_explorer_section_maps_stores_and_defaults() {
        assert_eq!(normalize_explorer_section(None), "overview");
        assert_eq!(
            normalize_explorer_section(Some("voiceDataset".to_string())),
            "voice"
        );
        assert_eq!(
            normalize_explorer_section(Some("dictationRepros".to_string())),
            "voice"
        );
        assert_eq!(
            normalize_explorer_section(Some("personalLora".to_string())),
            "voice"
        );
        assert_eq!(
            normalize_explorer_section(Some("dashcam".to_string())),
            "database"
        );
        assert_eq!(
            normalize_explorer_section(Some("devRecorder".to_string())),
            "database"
        );
        assert_eq!(
            normalize_explorer_section(Some("activityLog".to_string())),
            "timeline"
        );
        assert_eq!(
            normalize_explorer_section(Some("work_episodes".to_string())),
            "episodes"
        );
        assert_eq!(
            normalize_explorer_section(Some("userProfile".to_string())),
            "overview"
        );
    }
}
