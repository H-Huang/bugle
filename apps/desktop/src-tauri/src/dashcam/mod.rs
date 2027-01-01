pub use hud_devtools::dev_recorder;

use crate::{save_latest_settings, AppState};
use context_engine::{
    default_clips_dir, export_pinned_session_clip, export_retroactive_clip, is_ignored_audio_app,
    ExportClipOptions,
};
use shared_types::{DashcamStatus, HudEvent, SavedDashcamClip};
use std::path::Path;
use std::sync::atomic::Ordering;
use tauri::State;

pub fn current_dashcam_status(state: &AppState) -> DashcamStatus {
    let cfg = state.settings.read().dashcam.clone();
    let sys_active = state.sys_audio.is_active();
    state.store.dashcam_status(&cfg, sys_active)
}

pub fn emit_dashcam_status(state: &AppState) -> DashcamStatus {
    let status = current_dashcam_status(state);
    let _ = state
        .events_tx
        .send(HudEvent::DashcamStatusChanged(status.clone()));
    status
}

/// Async version of `emit_dashcam_status` that offloads SQLite/filesystem inspection to
/// Tokio's blocking pool so async Tauri commands & background tasks never stall worker threads.
pub async fn emit_dashcam_status_async(state: &AppState) -> DashcamStatus {
    let st = state.clone();
    match tokio::task::spawn_blocking(move || emit_dashcam_status(&st)).await {
        Ok(status) => status,
        Err(_) => current_dashcam_status(state),
    }
}

pub fn should_skip_audio_for_config(
    cfg: &shared_types::DashcamSettings,
    pinned_session_active: bool,
    focused_app: Option<&str>,
) -> bool {
    if cfg.paused {
        return true;
    }
    if pinned_session_active {
        return false;
    }
    if let Some(app_name) = focused_app {
        if is_ignored_audio_app(app_name, &cfg.ignored_audio_apps) {
            return true;
        }
    }
    false
}

/// Returns true when automatic system-audio transcription should stay idle
/// (Dashcam paused, or foreground app is in `ignored_audio_apps` like Spotify/Apple Music
/// while no explicit pinned session is recording).
pub fn should_skip_system_audio_transcription(state: &AppState) -> bool {
    if state.call_paused.load(Ordering::Relaxed)
        || state.focused_window_redaction.read().is_some()
        || perception::is_secure_event_input_enabled()
    {
        return true;
    }
    let s = state.settings.read();
    if s.dashcam.paused {
        return true;
    }
    if state.store.active_pinned_session().is_some() {
        return false;
    }
    let fw = state.focused_window.read();
    should_skip_audio_for_config(
        &s.dashcam,
        false,
        fw.as_ref().map(|w| w.app_name.as_str()),
    )
}

/// Periodic background pruner keeping the SQLite FTS5 Dashcam ring buffer and
/// rolling keyframe directory strictly within configured retention hours and disk MB cap.
pub fn spawn_dashcam_pruner(state: AppState) {
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_secs(5)).await;
        loop {
            let (retention_hours, text_retention_days, max_disk_mb) = {
                let s = state.settings.read();
                (
                    s.dashcam.retention_hours,
                    s.dashcam.text_retention_days,
                    s.dashcam.max_disk_mb,
                )
            };
            let store = state.store.clone();
            let report = tokio::task::spawn_blocking(move || {
                let rep = store.prune_tiered(retention_hours, text_retention_days, max_disk_mb);
                let pruned_sessions = store.prune_transcript_sessions(
                    context_engine::DEFAULT_TRANSCRIPT_SESSIONS_RETENTION_DAYS,
                    context_engine::DEFAULT_TRANSCRIPT_SESSIONS_MAX_COUNT,
                    context_engine::DEFAULT_TRANSCRIPT_SESSIONS_MAX_BYTES,
                );
                (rep, pruned_sessions)
            })
            .await;
            if let Ok((rep, pruned_sessions)) = report {
                if pruned_sessions > 0 {
                    tracing::debug!(
                        pruned_sessions,
                        "pruned archived transcript sessions within retention cap"
                    );
                }
                if rep.deleted_snapshots > 0
                    || rep.deleted_transcripts > 0
                    || rep.deleted_frame_files > 0
                {
                    tracing::debug!(
                        deleted_snapshots = rep.deleted_snapshots,
                        deleted_transcripts = rep.deleted_transcripts,
                        deleted_frames = rep.deleted_frame_files,
                        freed_kb = rep.freed_bytes / 1024,
                        "dashcam ring buffer pruned"
                    );
                    let _ = emit_dashcam_status_async(&state).await;
                }
            }
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
        }
    });
}

#[tauri::command]
pub async fn get_dashcam_status(state: State<'_, AppState>) -> Result<DashcamStatus, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || current_dashcam_status(&st))
        .await
        .map_err(|e| format!("dashcam status worker error: {e}"))
}

#[tauri::command]
pub async fn set_dashcam_paused(
    state: State<'_, AppState>,
    paused: bool,
) -> Result<DashcamStatus, String> {
    let settings_snapshot = {
        let mut s = state.settings.write();
        s.dashcam.paused = paused;
        s.clone()
    };
    let settings_lock = state.settings.clone();
    let _ = tokio::task::spawn_blocking(move || save_latest_settings(&settings_lock)).await;
    let _ = state
        .events_tx
        .send(HudEvent::SettingsUpdated(Box::new(settings_snapshot.clone())));
    state.watcher_notify.notify_one();

    // Pause / resume automatic system audio capture cleanly without ever forcing mic on.
    if paused {
        if state.call_mode_active.load(Ordering::SeqCst) {
            let _ = crate::set_call_mode_internal(state.inner(), false).await;
        }
        crate::stop_dashcam_background_audio_internal(state.inner()).await;
    } else if settings_snapshot.dashcam.allows_auto_system_audio() {
        let _ = crate::ensure_dashcam_system_audio(state.inner()).await;
    }

    Ok(emit_dashcam_status_async(state.inner()).await)
}

#[tauri::command]
pub async fn save_dashcam_clip(
    state: State<'_, AppState>,
    last_minutes: u64,
    title: Option<String>,
    flagged_excerpts: Option<Vec<String>>,
) -> Result<SavedDashcamClip, String> {
    let base_dir = {
        let s = state.settings.read();
        default_clips_dir(s.dashcam.clips_dir.as_deref())
    };
    let store = state.store.clone();
    let flagged = flagged_excerpts.unwrap_or_default();
    let clip = tokio::task::spawn_blocking(move || {
        export_retroactive_clip(
            &store,
            last_minutes,
            ExportClipOptions {
                title,
                kind: "retroactive".to_string(),
                base_dir,
                flagged_excerpts: flagged,
            },
        )
    })
    .await
    .map_err(|e| format!("clip export task error: {e}"))?
    .map_err(|e| format!("clip export failed: {e}"))?;

    let _ = state
        .events_tx
        .send(HudEvent::DashcamClipSaved(clip.clone()));
    let _ = emit_dashcam_status_async(state.inner()).await;
    Ok(clip)
}

#[tauri::command]
pub async fn start_dashcam_session(
    state: State<'_, AppState>,
    title: Option<String>,
) -> Result<DashcamStatus, String> {
    // Ensure Dashcam isn't paused when user starts an explicit pinned session.
    let unpaused_snap = {
        let mut s = state.settings.write();
        if s.dashcam.paused {
            s.dashcam.paused = false;
            Some(s.clone())
        } else {
            None
        }
    };
    if let Some(snap) = unpaused_snap {
        let settings_lock = state.settings.clone();
        let _ = tokio::task::spawn_blocking(move || save_latest_settings(&settings_lock)).await;
        let _ = state.events_tx.send(HudEvent::SettingsUpdated(Box::new(snap)));
        state.watcher_notify.notify_one();
    }
    state.store.start_pinned_session(title);
    let _ = crate::ensure_dashcam_system_audio(state.inner()).await;
    Ok(emit_dashcam_status_async(state.inner()).await)
}

#[tauri::command]
pub async fn stop_dashcam_session(
    state: State<'_, AppState>,
    flagged_excerpts: Option<Vec<String>>,
) -> Result<Option<SavedDashcamClip>, String> {
    let Some((session_id, title, started_at)) = state.store.stop_pinned_session() else {
        let _ = emit_dashcam_status_async(state.inner()).await;
        return Ok(None);
    };
    let base_dir = {
        let s = state.settings.read();
        default_clips_dir(s.dashcam.clips_dir.as_deref())
    };
    let store = state.store.clone();
    let flagged = flagged_excerpts.unwrap_or_default();
    let export_res = tokio::task::spawn_blocking(move || {
        let res = export_pinned_session_clip(
            &store,
            &session_id,
            &title,
            started_at,
            ExportClipOptions {
                title: Some(title.clone()),
                kind: "session".to_string(),
                base_dir,
                flagged_excerpts: flagged,
            },
        );
        // Always unpin once `stop_pinned_session` has ended the active session so rows can never
        // be permanently orphaned from `clear_all_unpinned` / `prune` if clip export fails.
        store.unpin_session(&session_id);
        res
    })
    .await
    .map_err(|e| format!("session export task error: {e}"))?;

    let clip = match export_res {
        Ok(clip) => clip,
        Err(e) => {
            let _ = emit_dashcam_status_async(state.inner()).await;
            return Err(format!("session export failed: {e}"));
        }
    };

    let _ = state
        .events_tx
        .send(HudEvent::DashcamClipSaved(clip.clone()));
    let _ = emit_dashcam_status_async(state.inner()).await;
    Ok(Some(clip))
}

#[tauri::command]
pub async fn open_dashcam_clip(
    state: State<'_, AppState>,
    path: String,
    reveal_in_folder: Option<bool>,
) -> Result<(), String> {
    let base_dir = {
        let s = state.settings.read();
        default_clips_dir(s.dashcam.clips_dir.as_deref())
    };
    let reveal = reveal_in_folder.unwrap_or(false);
    tokio::task::spawn_blocking(move || {
        let canonical_base = base_dir
            .canonicalize()
            .map_err(|e| format!("clips directory not found: {e}"))?;
        let target = Path::new(&path)
            .canonicalize()
            .map_err(|e| format!("clip path not found: {e}"))?;
        if !target.starts_with(&canonical_base) {
            return Err(format!(
                "refusing to open path outside {} clips directory",
                shared_types::brand::APP_NAME
            ));
        }
        crate::open_or_reveal_path_blocking(&target, reveal)
    })
    .await
    .map_err(|e| format!("open clip join error: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use shared_types::{AppSettings, DashcamSettings};

    #[test]
    fn skip_audio_respects_pause_ignored_apps_and_pinned_session() {
        let mut cfg = DashcamSettings::default();
        assert!(should_skip_audio_for_config(&cfg, false, Some("Spotify")));
        assert!(should_skip_audio_for_config(&cfg, false, Some("Music")));
        assert!(!should_skip_audio_for_config(&cfg, false, Some("zoom.us")));
        assert!(!should_skip_audio_for_config(&cfg, false, None));

        // Pinned session overrides ignored audio app gating so explicit recordings never drop speech.
        assert!(!should_skip_audio_for_config(&cfg, true, Some("Spotify")));

        // Privacy pause kill-switch always wins, even if a pinned session flag was set.
        cfg.paused = true;
        assert!(should_skip_audio_for_config(&cfg, true, Some("zoom.us")));
    }

    #[test]
    fn legacy_settings_json_without_dashcam_deserializes_with_defaults() {
        let mut legacy = serde_json::to_value(AppSettings::default()).expect("serialize defaults");
        legacy
            .as_object_mut()
            .expect("json object")
            .remove("dashcam");
        let parsed: AppSettings = serde_json::from_value(legacy).expect("legacy settings parse");
        assert!(parsed.dashcam.enabled);
        assert!(!parsed.dashcam.paused);
        assert!(!parsed.dashcam.auto_system_audio);
        assert!(!parsed.dashcam.recording_consent_acknowledged);
        assert!(!parsed.dashcam.allows_auto_system_audio());
        assert_eq!(parsed.dashcam.retention_hours, 8);
        assert_eq!(parsed.dashcam.text_retention_days, 14);
        assert_eq!(parsed.dashcam.max_disk_mb, 2048);
        assert!(parsed
            .dashcam
            .ignored_audio_apps
            .iter()
            .any(|a| a.eq_ignore_ascii_case("Spotify")));
    }
}
