//! Tauri IPC command handlers.

use std::time::{Duration, Instant};

use crate::*;

#[tauri::command]
pub(crate) async fn list_whisper_models() -> Vec<WhisperModelInfo> {
    tokio::task::spawn_blocking(perception_list_whisper_models)
        .await
        .unwrap_or_default()
}

#[tauri::command]
pub(crate) async fn list_audio_input_devices() -> Vec<AudioInputDeviceInfo> {
    tokio::task::spawn_blocking(perception_list_input_devices)
        .await
        .unwrap_or_default()
}

#[tauri::command]
pub(crate) async fn download_whisper_model(
    state: State<'_, AppState>,
    model_id: String,
) -> Result<WhisperModelInfo, String> {
    let events_tx = state.events_tx.clone();
    let tx_err = state.events_tx.clone();
    let model_for_err = model_id.clone();

    match perception_download_whisper_model(&model_id, move |p| {
        emit_whisper_download_progress(&events_tx, p, false);
    })
    .await
    {
        Ok(info) => Ok(info),
        Err(err) => {
            let _ = tx_err.send(HudEvent::WhisperDownloadProgress {
                model_id: model_for_err,
                downloaded_bytes: 0,
                total_bytes: None,
                done: true,
                error: Some(err.to_string()),
            });
            Err(err.to_string())
        }
    }
}

#[tauri::command]
pub(crate) async fn delete_whisper_model(model_id: String) -> Result<Vec<WhisperModelInfo>, String> {
    tokio::task::spawn_blocking(move || perception_delete_whisper_model(&model_id))
        .await
        .map_err(|e| format!("worker error: {e}"))?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) async fn get_bootstrap_state(state: State<'_, AppState>) -> Result<BootstrapState, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        let settings = st.settings.read().clone();
        let sys_audio = DefaultSystemAudioCapturer;
        let mut recent_transcripts = st.store.recent_transcripts(200);
        recent_transcripts.reverse();
        let active_session_detail = st.store.active_transcript_session();
        let active_transcript_session = active_session_detail.as_ref().map(|d| d.summary.clone());
        let active_resume_markers_ms = active_session_detail
            .as_ref()
            .map(|d| d.resume_markers_ms.clone())
            .unwrap_or_default();
        let cached_window = st.focused_window.read().clone();
        let cached_redaction = if cached_window.is_some() {
            st.focused_window_redaction.read().clone()
        } else {
            None
        };
        let focused_window_raw = cached_window.or_else(|| {
            let need_url = crate::privacy_needs_browser_metadata(&settings.privacy);
            let w = inspect_focused_window_for_privacy(need_url);
            if w.app_name.trim().is_empty() && w.window_title.trim().is_empty() {
                None
            } else {
                Some(w)
            }
        });
        let (focused_window, redaction_reason) = match focused_window_raw {
            Some(w) => {
                let (scrubbed, reason) = scrub_window_if_redacted(w, &settings.privacy);
                (Some(scrubbed), reason.or(cached_redaction))
            }
            None => (None, None),
        };
        let hardware_tier = build_hardware_tier_report_for_settings(&settings);
        BootstrapState {
            mcp_endpoint: format!("http://127.0.0.1:{}/mcp", settings.mcp_port),
            mcp_token_path: st.mcp_token_path.to_string_lossy().into_owned(),
            settings,
            permissions: check_permissions(),
            secret_status: st.secrets.status(),
            cards: st.cards.read().clone(),
            latest_snapshot: st.store.latest_snapshot(),
            focused_window,
            focused_window_redacted: redaction_reason.is_some(),
            focused_window_redaction_reason: redaction_reason,
            recent_transcripts,
            active_transcript_session,
            active_resume_markers_ms,
            call_active: st.call_mode_active.load(Ordering::Relaxed),
            call_mic_active: st.call_mic_active.load(Ordering::Relaxed),
            call_auto_answer: st.call_auto_answer.load(Ordering::Relaxed),
            system_audio_backend: sys_audio.backend_name().to_string(),
            system_audio_supported: sys_audio.is_supported(),
            dashcam_status: crate::dashcam::current_dashcam_status(&st),
            tool_route: crate::tools::compute_tool_route_state(&st),
            always_on_voice: crate::always_on_voice::compute_always_on_voice_status(&st, None),
            attention_queue: crate::attention::current_snapshot(&st),
            hardware_tier,
        }
    })
    .await
    .map_err(|e| format!("bootstrap worker error: {e}"))
}

#[tauri::command]
pub(crate) async fn set_call_mode(state: State<'_, AppState>, enabled: bool) -> Result<bool, String> {
    set_call_mode_internal(state.inner(), enabled).await
}

#[tauri::command]
pub(crate) async fn toggle_call_mic(state: State<'_, AppState>) -> Result<bool, String> {
    toggle_call_mic_internal(state.inner()).await
}

#[tauri::command]
pub(crate) fn set_call_auto_answer(state: State<'_, AppState>, enabled: bool) -> bool {
    state.call_auto_answer.store(enabled, Ordering::Relaxed);
    emit_call_state(&state, state.sys_audio.current_level(), None);
    enabled
}

#[tauri::command]
pub(crate) fn ask_call_copilot(
    state: State<'_, AppState>,
    mode: String,
    flagged_excerpts: Option<Vec<String>>,
) {
    state.call_words_since_ai.store(0, Ordering::Relaxed);
    *state.last_call_ai_at.lock() = Some(Utc::now());
    spawn_call_copilot_assist(
        state.inner().clone(),
        mode,
        flagged_excerpts.unwrap_or_default(),
    );
}

#[tauri::command]
pub(crate) fn inspect_call_transcript(
    state: State<'_, AppState>,
    segment_id: String,
    excerpt: String,
    speaker: String,
    lens: String,
    custom_question: Option<String>,
) -> String {
    spawn_call_transcript_inspect(
        state.inner().clone(),
        segment_id,
        excerpt,
        speaker,
        lens,
        custom_question,
    )
}

#[tauri::command]
pub(crate) fn cancel_call_inspect(state: State<'_, AppState>) {
    state.cancel_call_inspect_internal();
}

use hud_devtools::transcript_export::{
    context_from_snapshot, saved_transcripts_dir, validate_saved_transcript_filename,
    write_saved_transcript_to_dir, SaveTranscriptContextInput, SaveTranscriptFlagInput,
    SaveTranscriptSectionInput, SavedTranscriptSummary,
};

#[tauri::command]
pub(crate) async fn capture_recording_context_snapshot(
    state: State<'_, AppState>,
) -> Result<Option<SaveTranscriptContextInput>, String> {
    let st = state.inner().clone();
    let captured = tokio::task::spawn_blocking(move || collect_now(&st, true))
        .await
        .map_err(|e| format!("context snapshot worker error: {e}"))?;
    match captured {
        Ok((snapshot, _, _)) => Ok(context_from_snapshot(&snapshot)),
        Err(err) => {
            tracing::debug!(%err, "live recording context capture failed; trying latest cached snapshot");
            Ok(state
                .store
                .latest_snapshot()
                .as_ref()
                .and_then(context_from_snapshot))
        }
    }
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn save_call_transcript(
    state: State<'_, AppState>,
    title: Option<String>,
    context: Option<String>,
    sections: Vec<SaveTranscriptSectionInput>,
    flagged_excerpts: Option<Vec<SaveTranscriptFlagInput>>,
    page_contexts: Option<Vec<SaveTranscriptContextInput>>,
    include_page_context: Option<bool>,
    duration_secs: Option<u64>,
    existing_file_name: Option<String>,
) -> Result<SavedTranscriptSummary, String> {
    let resolved_sections = if !sections.is_empty() {
        sections
    } else {
        let mut recent = state.store.recent_transcripts(400);
        recent.reverse();
        recent
            .into_iter()
            .filter(|seg| !seg.text.trim().is_empty())
            .map(|seg| SaveTranscriptSectionInput {
                speaker_label: seg.speaker_label.unwrap_or_else(|| match seg.speaker {
                    TranscriptSpeaker::System => "Them".to_string(),
                    TranscriptSpeaker::User => "You".to_string(),
                }),
                timestamp: Some(seg.timestamp.to_rfc3339()),
                text: seg.text,
            })
            .collect()
    };

    let want_page_context = include_page_context.unwrap_or(true);
    let mut resolved_contexts = page_contexts.unwrap_or_default();
    if want_page_context && resolved_contexts.is_empty() {
        let st = state.inner().clone();
        let fresh = tokio::task::spawn_blocking(move || collect_now(&st, true))
            .await
            .ok()
            .and_then(|res| res.ok())
            .and_then(|(snap, _, _)| context_from_snapshot(&snap));
        if let Some(ctx) = fresh.or_else(|| {
            state
                .store
                .latest_snapshot()
                .as_ref()
                .and_then(context_from_snapshot)
        }) {
            resolved_contexts.push(ctx);
        }
    }

    let resolved_context = context
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty())
        .or_else(|| {
            let win = state.focused_window.read().clone()?;
            let app = win.app_name.trim();
            let wt = win.window_title.trim();
            match (app.is_empty(), wt.is_empty()) {
                (false, false) => Some(format!("{app} — {wt}")),
                (false, true) => Some(app.to_string()),
                (true, false) => Some(wt.to_string()),
                (true, true) => None,
            }
        });

    let active_session = state.store.active_transcript_session();
    let effective_existing_file = existing_file_name.or_else(|| {
        active_session
            .as_ref()
            .and_then(|d| d.summary.markdown_file_name.clone())
    });

    let dir = saved_transcripts_dir();
    let flags = flagged_excerpts.unwrap_or_default();
    let flags_for_session: Vec<shared_types::TranscriptSessionFlag> = flags
        .iter()
        .map(|f| shared_types::TranscriptSessionFlag {
            speaker_label: f.speaker_label.clone(),
            text: f.text.clone(),
            is_phrase: f.is_phrase,
            timestamp_ms: None,
        })
        .collect();
    let contexts_for_session: Vec<shared_types::TranscriptSessionPageContext> = resolved_contexts
        .iter()
        .map(|c| shared_types::TranscriptSessionPageContext {
            app_name: c.app_name.clone(),
            window_title: c.window_title.clone(),
            url: c.url.clone(),
            captured_at: c.captured_at.clone(),
            text: c.text.clone(),
        })
        .collect();
    let title_for_session = title.clone();
    let summary = tokio::task::spawn_blocking(move || {
        write_saved_transcript_to_dir(
            &dir,
            title.as_deref(),
            resolved_context.as_deref(),
            &resolved_sections,
            &flags,
            &resolved_contexts,
            duration_secs,
            effective_existing_file.as_deref(),
            chrono::Local::now(),
        )
    })
    .await
    .map_err(|e| format!("save transcript worker error: {e}"))??;
    if let Some(active) = active_session {
        let sid = active.summary.id.clone();
        state.store.update_transcript_session_markdown_meta(
            &sid,
            &summary.file_name,
            &summary.path,
        );
        if let Some(updated) = state.store.sync_transcript_session_extras(
            &sid,
            flags_for_session,
            contexts_for_session,
            title_for_session.as_deref(),
        ) {
            let _ = state.events_tx.send(HudEvent::TranscriptSessionChanged {
                kind: shared_types::TranscriptSessionChangeKind::Updated,
                active_session: Some(Box::new(updated.summary)),
                sealed_session: None,
                live_segments: None,
                resume_markers_ms: Some(updated.resume_markers_ms),
            });
        }
    }
    tracing::info!(
        file = %summary.file_name,
        sections = summary.section_count,
        flags = summary.flag_count,
        page_contexts = summary.page_context_count,
        "saved recording transcript"
    );
    Ok(summary)
}

#[tauri::command]
pub(crate) async fn open_saved_transcript(
    file_name: Option<String>,
    reveal: Option<bool>,
) -> Result<(), String> {
    let reveal_in_folder = reveal.unwrap_or(false);
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let dir = saved_transcripts_dir();
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create transcripts folder: {e}"))?;

        let target = if let Some(name) = file_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let valid = validate_saved_transcript_filename(name)?;
            let candidate = dir.join(valid);
            if candidate.exists() {
                candidate
            } else {
                dir.clone()
            }
        } else {
            dir.clone()
        };
        open_or_reveal_path_blocking(&target, reveal_in_folder && target != dir)
    })
    .await
    .map_err(|e| format!("open transcript worker error: {e}"))?
}

#[tauri::command]
pub(crate) async fn list_transcript_sessions(
    state: State<'_, AppState>,
    limit: Option<usize>,
    query: Option<String>,
) -> Result<Vec<shared_types::TranscriptSessionSummary>, String> {
    let store = state.store.clone();
    let lim = limit.unwrap_or(100);
    tokio::task::spawn_blocking(move || store.list_transcript_sessions(lim, query.as_deref()))
        .await
        .map_err(|e| format!("list transcript sessions worker error: {e}"))
}

#[tauri::command]
pub(crate) async fn get_transcript_session(
    state: State<'_, AppState>,
    session_id: String,
) -> Result<Option<shared_types::TranscriptSessionDetail>, String> {
    let store = state.store.clone();
    tokio::task::spawn_blocking(move || store.get_transcript_session(&session_id))
        .await
        .map_err(|e| format!("get transcript session worker error: {e}"))
}

#[tauri::command]
pub(crate) async fn rename_transcript_session(
    state: State<'_, AppState>,
    session_id: String,
    title: String,
) -> Result<shared_types::TranscriptSessionSummary, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        let summary = st.store.rename_transcript_session(&session_id, &title)?;
        let active_summary = if summary.is_active {
            Some(Box::new(summary.clone()))
        } else {
            st.store
                .active_transcript_session()
                .map(|d| Box::new(d.summary))
        };
        let _ = st.events_tx.send(HudEvent::TranscriptSessionChanged {
            kind: shared_types::TranscriptSessionChangeKind::Renamed,
            active_session: active_summary,
            sealed_session: if summary.is_active {
                None
            } else {
                Some(Box::new(summary.clone()))
            },
            live_segments: None,
            resume_markers_ms: None,
        });
        Ok(summary)
    })
    .await
    .map_err(|e| format!("rename transcript session worker error: {e}"))?
}

#[tauri::command]
pub(crate) async fn delete_transcript_session(
    state: State<'_, AppState>,
    session_id: String,
) -> Result<bool, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        let was_active = st
            .store
            .get_transcript_session(&session_id)
            .map(|d| d.summary.is_active)
            .unwrap_or(false);
        let _ = st.store.delete_transcript_session(&session_id)?;
        if was_active {
            st.store.clear_transcripts();
        }
        let active_summary = st
            .store
            .active_transcript_session()
            .map(|d| Box::new(d.summary));
        let _ = st.events_tx.send(HudEvent::TranscriptSessionChanged {
            kind: shared_types::TranscriptSessionChangeKind::Deleted,
            active_session: active_summary,
            sealed_session: None,
            live_segments: if was_active { Some(Vec::new()) } else { None },
            resume_markers_ms: if was_active { Some(Vec::new()) } else { None },
        });
        Ok(true)
    })
    .await
    .map_err(|e| format!("delete transcript session worker error: {e}"))?
}

#[tauri::command]
pub(crate) async fn merge_transcript_sessions(
    state: State<'_, AppState>,
    older_session_id: String,
    newer_session_id: String,
) -> Result<shared_types::TranscriptSessionDetail, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        let (merged, _removed_md) = st
            .store
            .merge_transcript_sessions(&older_session_id, &newer_session_id)?;
        let _ = st.events_tx.send(HudEvent::TranscriptSessionChanged {
            kind: shared_types::TranscriptSessionChangeKind::Merged,
            active_session: if merged.summary.is_active {
                Some(Box::new(merged.summary.clone()))
            } else {
                st.store
                    .active_transcript_session()
                    .map(|d| Box::new(d.summary))
            },
            sealed_session: if merged.summary.is_active {
                None
            } else {
                Some(Box::new(merged.summary.clone()))
            },
            live_segments: if merged.summary.is_active {
                Some(merged.segments.clone())
            } else {
                None
            },
            resume_markers_ms: if merged.summary.is_active {
                Some(merged.resume_markers_ms.clone())
            } else {
                None
            },
        });
        Ok(merged)
    })
    .await
    .map_err(|e| format!("merge transcript sessions worker error: {e}"))?
}

#[tauri::command]
pub(crate) async fn export_transcript_session_markdown(
    state: State<'_, AppState>,
    session_id: String,
) -> Result<SavedTranscriptSummary, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        let detail = st
            .store
            .get_transcript_session(&session_id)
            .ok_or_else(|| "Transcript session not found".to_string())?;
        let saved =
            crate::transcript_sessions::export_session_markdown_blocking(&st.store, &detail)?;
        let updated_summary = st.store.get_transcript_session(&session_id).map(|d| d.summary);
        let active_summary = st
            .store
            .active_transcript_session()
            .map(|d| Box::new(d.summary));
        let _ = st.events_tx.send(HudEvent::TranscriptSessionChanged {
            kind: shared_types::TranscriptSessionChangeKind::Updated,
            active_session: active_summary,
            sealed_session: updated_summary
                .filter(|s| !s.is_active)
                .map(Box::new),
            live_segments: None,
            resume_markers_ms: None,
        });
        Ok(saved)
    })
    .await
    .map_err(|e| format!("export transcript session worker error: {e}"))?
}

#[tauri::command]
pub(crate) async fn start_new_transcript_session(
    state: State<'_, AppState>,
) -> Result<Option<shared_types::TranscriptSessionSummary>, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        st.cancel_call_inspect_internal();
        let archived = crate::transcript_sessions::seal_active_session_and_sync(
            &st,
            shared_types::TranscriptSessionCutoffReason::Manual,
            true,
        );
        st.call_echo_dedup.lock().clear();
        st.call_diarizer.lock().reset_session();
        st.call_speaker_labeler.lock().reset();
        st.meeting_speaker_timeline.lock().clear();
        st.call_words_since_ai.store(0, Ordering::Relaxed);
        *st.last_call_ai_at.lock() = None;
        let inspect_ids: Vec<String> = st
            .cards
            .read()
            .iter()
            .filter(|c| c.source.starts_with("call-inspect:"))
            .map(|c| c.id.clone())
            .collect();
        for id in inspect_ids {
            st.dismiss_card(&id);
        }
        emit_call_interim(&st, TranscriptSpeaker::System, String::new(), None);
        emit_call_interim(&st, TranscriptSpeaker::User, String::new(), None);
        Ok(archived)
    })
    .await
    .map_err(|e| format!("start new transcript session worker error: {e}"))?
}

#[tauri::command]
pub(crate) async fn pick_local_path(
    kind: String,
    prompt: Option<String>,
) -> Result<Option<String>, String> {
    let pick_dir = kind.eq_ignore_ascii_case("directory") || kind.eq_ignore_ascii_case("folder");
    let prompt_text = prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(if pick_dir {
            "Choose folder"
        } else {
            "Choose file"
        })
        .to_string();

    tokio::task::spawn_blocking(move || -> Result<Option<String>, String> {
        #[cfg(target_os = "macos")]
        {
            let script = if pick_dir {
                "on run argv\nreturn POSIX path of (choose folder with prompt (item 1 of argv))\nend run"
            } else {
                "on run argv\nreturn POSIX path of (choose file with prompt (item 1 of argv))\nend run"
            };
            let output = std::process::Command::new("osascript")
                .arg("-e")
                .arg(script)
                .arg("--")
                .arg(&prompt_text)
                .output()
                .map_err(|e| format!("failed to launch native picker: {e}"))?;
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                // User cancelled (-128) is not an error.
                if stderr.contains("-128") || stderr.to_lowercase().contains("cancel") {
                    return Ok(None);
                }
                return Err(format!("picker failed: {}", stderr.trim()));
            }
            let chosen = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if chosen.is_empty() {
                Ok(None)
            } else {
                let trimmed = chosen.trim_end_matches('/').to_string();
                Ok(Some(if trimmed.is_empty() { chosen } else { trimmed }))
            }
        }
        #[cfg(target_os = "windows")]
        {
            let _ = &prompt_text;
            let ps = if pick_dir {
                "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.FolderBrowserDialog; if ($d.ShowDialog() -eq 'OK') { Write-Output $d.SelectedPath }"
            } else {
                "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; if ($d.ShowDialog() -eq 'OK') { Write-Output $d.FileName }"
            };
            let output = std::process::Command::new("powershell")
                .args(["-NoProfile", "-Command", ps])
                .output()
                .map_err(|e| format!("failed to launch native picker: {e}"))?;
            let chosen = String::from_utf8_lossy(&output.stdout).trim().to_string();
            Ok(if chosen.is_empty() { None } else { Some(chosen) })
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            let mut cmd = std::process::Command::new("zenity");
            cmd.arg("--file-selection").arg("--title").arg(&prompt_text);
            if pick_dir {
                cmd.arg("--directory");
            }
            let output = cmd
                .output()
                .map_err(|e| format!("failed to launch file picker: {e}"))?;
            if !output.status.success() {
                return Ok(None);
            }
            let chosen = String::from_utf8_lossy(&output.stdout).trim().to_string();
            Ok(if chosen.is_empty() { None } else { Some(chosen) })
        }
    })
    .await
    .map_err(|e| format!("picker worker error: {e}"))?
}

fn expand_tilde_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("~/") {
        dirs::home_dir()
            .map(|h| h.join(rest))
            .unwrap_or_else(|| PathBuf::from(trimmed))
    } else {
        PathBuf::from(trimmed)
    }
}

pub(crate) fn allowed_reveal_roots(settings: &AppSettings) -> Vec<PathBuf> {
    let mut allowed = vec![desktop_core::my_data::hud_data_root_dir()];
    if let Some(local_data) = dirs::data_local_dir() {
        let local_hud = local_data.join(shared_types::brand::APP_SLUG);
        if !allowed.contains(&local_hud) {
            allowed.push(local_hud);
        }
    }
    if let Some(cache) = dirs::cache_dir() {
        let cache_hud = cache.join(shared_types::brand::APP_SLUG);
        if !allowed.contains(&cache_hud) {
            allowed.push(cache_hud);
        }
    }
    if let Some(home) = dirs::home_dir() {
        let dot_cache = home.join(".cache").join(shared_types::brand::APP_SLUG);
        if !allowed.contains(&dot_cache) {
            allowed.push(dot_cache);
        }
    }
    if let Some(docs) = dirs::document_dir() {
        let docs_hud = docs.join(shared_types::brand::CLIPS_FOLDER_NAME);
        if !allowed.contains(&docs_hud) {
            allowed.push(docs_hud);
        }
    }
    // Include currently configured user paths (clips directory, Whisper model/binary files).
    // `validate_path_inside_hud_roots` matches exact file paths as well as directory prefixes,
    // so allowing a configured binary file never exposes sibling executables in `/opt/homebrew/bin`.
    for configured in [
        settings.dashcam.clips_dir.as_deref(),
        settings.stt.whisper_model_path.as_deref(),
        settings.stt.whisper_bin_path.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        let trimmed = configured.trim();
        if !trimmed.is_empty() {
            let expanded = expand_tilde_path(trimmed);
            if !allowed.contains(&expanded) {
                allowed.push(expanded);
            }
        }
    }
    allowed
}

#[tauri::command]
pub(crate) async fn reveal_local_path(
    state: State<'_, AppState>,
    path: String,
) -> Result<(), String> {
    let trimmed = path.trim().to_string();
    if trimmed.is_empty() {
        return Err("path is empty".into());
    }
    let allowed = allowed_reveal_roots(&state.settings.read());
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let expanded = expand_tilde_path(&trimmed);
        let validated = desktop_core::my_data::validate_path_inside_hud_roots(
            &expanded.to_string_lossy(),
            &allowed,
        )?;
        let target = if validated.exists() {
            validated
        } else if let Some(parent) = validated.parent().filter(|p| p.exists()) {
            parent.to_path_buf()
        } else {
            return Err(format!("path does not exist: {}", validated.display()));
        };
        open_or_reveal_path_blocking(&target, true)
    })
    .await
    .map_err(|e| format!("reveal path worker error: {e}"))?
}

#[tauri::command]
pub(crate) fn clear_transcripts(state: State<'_, AppState>) {
    state.cancel_call_inspect_internal();
    let preserved = state.store.clear_active_transcript_session_on_discard();
    state.store.clear_transcripts();
    state.call_echo_dedup.lock().clear();
    state.call_diarizer.lock().reset_session();
    state.call_speaker_labeler.lock().reset();
    state.meeting_speaker_timeline.lock().clear();
    state.call_words_since_ai.store(0, Ordering::Relaxed);
    *state.last_call_ai_at.lock() = None;
    let inspect_ids: Vec<String> = state
        .cards
        .read()
        .iter()
        .filter(|c| c.source.starts_with("call-inspect:"))
        .map(|c| c.id.clone())
        .collect();
    for id in inspect_ids {
        state.dismiss_card(&id);
    }
    emit_call_interim(&state, TranscriptSpeaker::System, String::new(), None);
    emit_call_interim(&state, TranscriptSpeaker::User, String::new(), None);
    let _ = state.events_tx.send(HudEvent::TranscriptSessionChanged {
        kind: shared_types::TranscriptSessionChangeKind::Sealed,
        active_session: None,
        sealed_session: preserved.map(|d| Box::new(d.summary)),
        live_segments: Some(Vec::new()),
        resume_markers_ms: Some(Vec::new()),
    });
}

#[tauri::command]
pub(crate) fn rename_call_speaker(
    state: State<'_, AppState>,
    speaker_id: String,
    label: String,
) -> Result<String, String> {
    let clean = label.trim().to_string();
    if clean.is_empty() {
        return Err("Speaker name cannot be empty".to_string());
    }
    let clean: String = clean.chars().take(64).collect();
    {
        let mut diarizer = state.call_diarizer.lock();
        state.call_speaker_labeler.lock().mark_locked(&speaker_id);
        // Session-only rename: updates the active meeting/transcript without persisting a
        // cross-session remote voiceprint.
        let _ = diarizer.rename_speaker_session_only(&speaker_id, &clean);
        state.store.rename_transcript_speaker(&speaker_id, &clean);
        let _ = state.events_tx.send(HudEvent::SpeakerRenamed {
            speaker_id,
            label: clean.clone(),
        });
    }
    Ok(clean)
}

#[tauri::command]
pub(crate) fn merge_call_speakers(
    state: State<'_, AppState>,
    source_id: String,
    target_id: String,
) -> Result<String, String> {
    if source_id == target_id {
        return Err("Cannot merge a speaker into itself".to_string());
    }
    let target_label = {
        let mut diarizer = state.call_diarizer.lock();
        let Some((label, _)) = diarizer.merge_speakers(&source_id, &target_id) else {
            return Err("Could not find both speakers to merge".to_string());
        };
        state
            .call_speaker_labeler
            .lock()
            .on_speaker_merged(&source_id, &target_id);
        let color = diarizer
            .clusters()
            .iter()
            .find(|c| c.id == target_id)
            .map(|c| c.color_idx);
        state
            .store
            .merge_transcript_speakers(&source_id, &target_id, &label, color);
        let _ = state.events_tx.send(HudEvent::SpeakersMerged {
            source_id,
            target_id,
            target_label: label.clone(),
            target_color: color,
        });
        label
    };
    Ok(target_label)
}

#[tauri::command]
pub(crate) async fn update_settings(
    app: AppHandle,
    state: State<'_, AppState>,
    mut settings: AppSettings,
) -> Result<AppSettings, String> {
    let call_active_now = state.call_mode_active.load(Ordering::Relaxed);
    settings.last_hud_mode = Some(if call_active_now {
        "call".to_string()
    } else if settings.active_target.kind == AgentTargetKind::DirectVlm {
        "ask".to_string()
    } else {
        "input".to_string()
    });
    let settings_lock = state.settings.clone();
    let (prev, settings) = tokio::task::spawn_blocking(move || -> Result<(AppSettings, AppSettings)> {
        let _io_guard = SETTINGS_IO_LOCK.get_or_init(|| Mutex::new(())).lock();
        let prev = settings_lock.read().clone();
        if settings.stt.data_collection.speaker_id.trim().is_empty() {
            settings.stt.data_collection.speaker_id = if prev
                .stt
                .data_collection
                .speaker_id
                .trim()
                .is_empty()
            {
                uuid::Uuid::new_v4().to_string()
            } else {
                prev.stt.data_collection.speaker_id.clone()
            };
        }
        *settings_lock.write() = settings.clone();
        if let Err(err) = save_settings_unlocked(&settings) {
            *settings_lock.write() = prev;
            return Err(err);
        }
        Ok((prev, settings))
    })
    .await
    .map_err(|e| format!("settings worker error: {e}"))?
    .map_err(|e| e.to_string())?;

    if prev.speak_agent_replies && !settings.speak_agent_replies {
        state.stop_tts_playback();
    }

    if prev.stt.input_device != settings.stt.input_device {
        let _ = state
            .audio
            .set_input_device(settings.stt.input_device.clone());
    }

    let onboarding_just_finished = !prev.onboarding_completed && settings.onboarding_completed;
    let resume_deferred_mic = onboarding_just_finished
        && state.mic_startup_deferred.swap(false, Ordering::SeqCst);
    let vad_changed = prev.stt.enable_vad != settings.stt.enable_vad
        || prev.stt.always_on_voice_type != settings.stt.always_on_voice_type
        || (prev.stt.vad_threshold - settings.stt.vad_threshold).abs() > 1e-6
        || resume_deferred_mic;
    if vad_changed {
        // Re-unmute automatically when the user explicitly toggles Always-On back ON in Settings.
        if !prev.stt.always_on_voice_type && settings.stt.always_on_voice_type {
            state.always_on_voice_muted.store(false, Ordering::SeqCst);
        }
        let _mode_guard = state.mode_lock.lock().await;
        let effective_vad = crate::always_on_voice::should_keep_mic_vad_open(
            settings.stt.enable_vad,
            settings.stt.always_on_voice_type,
            state.always_on_voice_muted.load(Ordering::Relaxed),
            state.call_mic_active.load(Ordering::Relaxed),
        );
        let audio = state.audio.clone();
        let threshold = settings.stt.vad_threshold;
        match tokio::task::spawn_blocking(move || audio.configure_vad(effective_vad, threshold))
            .await
        {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                tracing::warn!(%err, "failed to reconfigure mic VAD after saving settings; continuing runtime sync");
            }
            Err(err) => {
                tracing::warn!(%err, "audio VAD reconfigure worker failed after saving settings; continuing runtime sync");
            }
        }
    }
    if prev.stt.always_on_voice_type != settings.stt.always_on_voice_type
        || prev.stt.always_on_voice_scope != settings.stt.always_on_voice_scope
        || prev.stt.provider != settings.stt.provider
        || resume_deferred_mic
    {
        crate::always_on_voice::emit_always_on_voice_status(state.inner());
    }

    let prev_dev_rec = effective_dev_recorder_enabled(&prev.dev_recorder);
    let next_dev_rec = effective_dev_recorder_enabled(&settings.dev_recorder);
    if prev_dev_rec != next_dev_rec || (resume_deferred_mic && next_dev_rec) {
        let _mode_guard = state.mode_lock.lock().await;
        let audio = state.audio.clone();
        match tokio::task::spawn_blocking(move || audio.configure_dev_ring(next_dev_rec)).await {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                tracing::warn!(%err, "failed to reconfigure dev-recorder audio ring after saving settings; continuing runtime sync");
            }
            Err(err) => {
                tracing::warn!(%err, "dev-recorder audio ring worker failed after saving settings; continuing runtime sync");
            }
        }
    }

    if prev.hotkeys != settings.hotkeys {
        let _ = app.global_shortcut().unregister_all();
        *state.armed_ask_send_shortcut.lock() = None;
        *state.armed_cancel_auto_send_shortcut.lock() = None;
        register_all_hotkeys(&app, state.inner().clone());
        if is_voice_send_shortcut_needed(state.inner()) {
            set_ask_send_hotkey_armed(state.inner(), true);
        }
    }

    if let Some(win) = app.get_webview_window("main") {
        apply_window_platform_flags(&app, &win, &settings);
    }
    if prev.anchor_pill != settings.anchor_pill
        || prev.exclude_from_capture != settings.exclude_from_capture
    {
        crate::anchor_pill::sync_after_settings_change(state.inner(), &app);
    }

    if prev.mcp_enabled != settings.mcp_enabled
        || prev.mcp_port != settings.mcp_port
        || prev.dashcam.clips_dir != settings.dashcam.clips_dir
    {
        sync_local_mcp_server(state.inner());
    }

    if prev.watching_enabled != settings.watching_enabled
        || prev.watch_interval_ms != settings.watch_interval_ms
        || prev.dashcam != settings.dashcam
    {
        state.watcher_notify.notify_one();
    }
    if prev.dashcam != settings.dashcam {
        if !settings.dashcam.allows_auto_system_audio() {
            if (!settings.dashcam.enabled || settings.dashcam.paused)
                && state.call_mode_active.load(Ordering::SeqCst)
                && state.store.active_pinned_session().is_none()
            {
                let _ = set_call_mode_internal(state.inner(), false).await;
            }
            stop_dashcam_background_audio_internal(state.inner()).await;
        } else {
            let _ = ensure_dashcam_system_audio(state.inner()).await;
        }
        let _ = crate::dashcam::emit_dashcam_status_async(state.inner()).await;
    }

    let fresh_settings = state.settings.read().clone();
    let _ = state.events_tx.send(HudEvent::WatcherStateChanged {
        watching: fresh_settings.watching_enabled,
        click_through: fresh_settings.click_through,
        paused_for_privacy: false,
    });
    let _ = state
        .events_tx
        .send(HudEvent::SettingsUpdated(Box::new(fresh_settings.clone())));
    if prev.attention_auto_next_mode != fresh_settings.attention_auto_next_mode
        || prev.attention_auto_next_disabled_apps
            != fresh_settings.attention_auto_next_disabled_apps
    {
        crate::attention::emit_attention_snapshot(state.inner());
    }

    if prev.local_chatbot_enabled && !fresh_settings.local_chatbot_enabled {
        crate::anchor_pill::stop_embedded_llm_preload(state.inner());
        if let Some(prev_task) = state.pending_ask_prewarm_task.lock().take() {
            prev_task.abort();
        }
        *state.pending_ask_prewarm.lock() = None;
        let _ = tokio::task::spawn_blocking(embedded_llm::clear_embedded_llm_cache).await;
    } else if !prev.local_chatbot_enabled && fresh_settings.local_chatbot_enabled {
        state.anchor_pill.lock().local_probe_cache = None;
        crate::anchor_pill::spawn_embedded_llm_preload(state.inner().clone(), false);
    }

    let stt_model_changed = prev.stt.provider != fresh_settings.stt.provider
        || prev.stt.model != fresh_settings.stt.model
        || prev.stt.streaming_model != fresh_settings.stt.streaming_model
        || prev.stt.whisper_model_path != fresh_settings.stt.whisper_model_path
        || prev.stt.language != fresh_settings.stt.language;
    if stt_model_changed {
        let evict_cfg = fresh_settings.stt.clone();
        let _ = tokio::task::spawn_blocking(move || evict_unselected_stt_engines(&evict_cfg)).await;
        spawn_whisper_preload(state.inner().clone(), false);
    }

    Ok(fresh_settings)
}

type ProviderModelsCacheKey = (String, String, bool);
type ProviderModelsCacheEntry = (Instant, Vec<String>);

fn provider_models_cache(
) -> &'static parking_lot::Mutex<std::collections::HashMap<ProviderModelsCacheKey, ProviderModelsCacheEntry>>
{
    static CACHE: std::sync::OnceLock<
        parking_lot::Mutex<std::collections::HashMap<ProviderModelsCacheKey, ProviderModelsCacheEntry>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| parking_lot::Mutex::new(std::collections::HashMap::new()))
}

const PROVIDER_MODELS_CACHE_TTL: Duration = Duration::from_secs(300);

#[tauri::command]
pub(crate) async fn set_secret_key(
    state: State<'_, AppState>,
    provider: String,
    key: String,
) -> Result<SecretKeyStatus, String> {
    let secrets = state.secrets.clone();
    let res = tokio::task::spawn_blocking(move || {
        secrets.set_key(&provider, &key)?;
        Ok::<_, anyhow::Error>(secrets.status())
    })
    .await
    .map_err(|e| format!("secret worker error: {e}"))?
    .map_err(|e| e.to_string())?;
    provider_models_cache().lock().clear();
    Ok(res)
}

#[tauri::command]
pub(crate) async fn list_provider_models(
    state: State<'_, AppState>,
    provider: shared_types::ProviderKind,
    base_url: Option<String>,
    force_refresh: Option<bool>,
) -> Result<Vec<String>, String> {
    let normalized_base = base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('/').to_string());
    let api_key = state.secrets.get_for_provider(&provider);
    let has_key = api_key
        .as_deref()
        .map(str::trim)
        .is_some_and(|k| !k.is_empty());
    let cache_key = (
        format!("{provider:?}"),
        normalized_base.clone().unwrap_or_default(),
        has_key,
    );

    if !force_refresh.unwrap_or(false) {
        let cache = provider_models_cache().lock();
        if let Some((ts, models)) = cache.get(&cache_key) {
            if ts.elapsed() < PROVIDER_MODELS_CACHE_TTL {
                return Ok(models.clone());
            }
        }
    }

    let models = agent_bus::list_provider_models(
        &provider,
        normalized_base.as_deref(),
        api_key.as_deref(),
    )
    .await
    .map_err(|e| e.to_string())?;

    {
        let mut cache = provider_models_cache().lock();
        if cache.len() >= 32 {
            cache.clear();
        }
        cache.insert(cache_key, (Instant::now(), models.clone()));
    }

    Ok(models)
}

fn maybe_resume_deferred_mic_streams(state: &AppState, perms: &PermissionStatus) {
    if !perms.microphone || !state.mic_startup_deferred.load(Ordering::Relaxed) {
        return;
    }
    if !state.mic_startup_deferred.swap(false, Ordering::SeqCst) {
        return;
    }
    let state_bg = state.clone();
    tauri::async_runtime::spawn(async move {
        let _mode_guard = state_bg.mode_lock.lock().await;
        let (enable_vad, always_on, threshold, enable_dev_ring) = {
            let s = state_bg.settings.read();
            (
                s.stt.enable_vad,
                s.stt.always_on_voice_type,
                s.stt.vad_threshold,
                effective_dev_recorder_enabled(&s.dev_recorder),
            )
        };
        let effective_vad = crate::always_on_voice::should_keep_mic_vad_open(
            enable_vad,
            always_on,
            state_bg.always_on_voice_muted.load(Ordering::Relaxed),
            state_bg.call_mic_active.load(Ordering::Relaxed),
        );
        let audio = state_bg.audio.clone();
        let _ = tokio::task::spawn_blocking(move || {
            let _ = audio.configure_vad(effective_vad, threshold);
            if enable_dev_ring {
                let _ = audio.configure_dev_ring(true);
            }
        })
        .await;
        crate::always_on_voice::emit_always_on_voice_status(&state_bg);
    });
}

#[tauri::command]
pub(crate) fn get_permissions(state: State<'_, AppState>) -> PermissionStatus {
    let perms = check_permissions();
    maybe_resume_deferred_mic_streams(state.inner(), &perms);
    perms
}

#[tauri::command]
pub(crate) fn request_os_permission(state: State<'_, AppState>, kind: String) -> PermissionStatus {
    let perms = request_permission(&kind);
    maybe_resume_deferred_mic_streams(state.inner(), &perms);
    perms
}

#[tauri::command]
pub(crate) fn restart_app(app: AppHandle, state: State<'_, AppState>) {
    shutdown_cleanup(state.inner());
    app.restart();
}

#[tauri::command]
pub(crate) fn get_voice_dataset_stats(state: State<'_, AppState>) -> VoiceDatasetStats {
    state.voice_dataset.stats()
}

pub(crate) fn current_personal_lora_status(state: &AppState) -> personal_lora::PersonalLoraStatus {
    let stats = state.voice_dataset.stats();
    let (model, active_model_path) = {
        let stt = &state.settings.read().stt;
        (stt.model.clone(), stt.whisper_model_path.clone())
    };
    let is_parakeet = perception::is_parakeet_model_id(&model);
    let parakeet_personal_path = perception::parakeet::parakeet_personal_decoder_path();
    let parakeet_has_personal = perception::parakeet::has_personal_parakeet_decoder();
    state.personal_lora.snapshot_status_for_backend(
        &stats,
        active_model_path.as_deref(),
        is_parakeet,
        Some(&parakeet_personal_path),
        parakeet_has_personal,
    )
}

fn run_personal_lora_child_streaming(
    mut child: std::process::Child,
    pid: u32,
    st_bg: &AppState,
    app_bg: &AppHandle,
) -> std::io::Result<(String, String, bool)> {
    use std::io::{BufRead, Read};

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let stdout_handle = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(mut out) = stdout_pipe {
            let _ = out.read_to_string(&mut buf);
        }
        buf
    });

    let mut stderr_buf = String::new();
    if let Some(err) = stderr_pipe {
        let reader = std::io::BufReader::new(err);
        for line_res in reader.lines() {
            let Ok(line) = line_res else { break };
            if let Some((pct, phase, msg)) = personal_lora::parse_progress_jsonl_line(&line) {
                st_bg.personal_lora.update_progress(pid, pct, phase, msg);
                let updated = current_personal_lora_status(st_bg);
                let _ = app_bg.emit("personal-lora-status", &updated);
            } else {
                stderr_buf.push_str(&line);
                stderr_buf.push('\n');
            }
        }
    }

    let status = child.wait()?;
    let stdout_buf = stdout_handle.join().unwrap_or_default();
    Ok((stdout_buf, stderr_buf, status.success()))
}

#[tauri::command]
pub(crate) async fn get_personal_lora_status(
    state: State<'_, AppState>,
) -> Result<personal_lora::PersonalLoraStatus, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || current_personal_lora_status(&st))
        .await
        .map_err(|e| format!("personal lora status worker error: {e}"))
}

#[tauri::command]
pub(crate) async fn start_personal_lora_training(
    app: AppHandle,
    state: State<'_, AppState>,
    include_dev_recorder: Option<bool>,
    allow_battery: Option<bool>,
    force: Option<bool>,
) -> Result<personal_lora::PersonalLoraStatus, String> {
    let launch_guard = state
        .personal_lora
        .try_begin_launch()
        .ok_or_else(|| "A personal voice model job is already running.".to_string())?;

    let (is_parakeet, dev_recorder_on) = {
        let settings = state.settings.read();
        (
            perception::is_parakeet_model_id(&settings.stt.model),
            cfg!(debug_assertions) || settings.dev_recorder.enabled,
        )
    };
    let work_dir = personal_lora::default_work_dir();

    let args = if is_parakeet {
        let run_dir = work_dir.join("parakeet-run");
        let mut a = vec![
            "parakeet".to_string(),
            "train".to_string(),
            "--output-dir".to_string(),
            run_dir.to_string_lossy().to_string(),
            "--work-dir".to_string(),
            work_dir.to_string_lossy().to_string(),
            "--promote".to_string(),
            "--progress-jsonl".to_string(),
        ];
        if include_dev_recorder.unwrap_or(dev_recorder_on) {
            a.push("--include-dev-recorder".to_string());
        }
        if force.unwrap_or(false) {
            a.push("--force".to_string());
        }
        a
    } else {
        let mut a = vec![
            "background".to_string(),
            "run".to_string(),
            "--min-idle-secs".to_string(),
            "0".to_string(),
            "--min-quiet-hud-secs".to_string(),
            "0".to_string(),
        ];
        if include_dev_recorder.unwrap_or(false) {
            a.push("--include-dev-recorder".to_string());
        }
        if allow_battery.unwrap_or(true) {
            a.push("--allow-battery".to_string());
        }
        if force.unwrap_or(false) {
            a.push("--force".to_string());
        }
        a
    };

    let child = tokio::task::spawn_blocking(move || -> Result<std::process::Child, String> {
        let trainer = personal_lora::discover_trainer_command().ok_or_else(|| {
            "Standalone trainer (`tools/voice-lora` + `uv` or `voice-lora` on PATH) was not found."
                .to_string()
        })?;
        trainer
            .build_command(&args)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to start personal voice model trainer: {e}"))
    })
    .await
    .map_err(|e| format!("trainer launch worker error: {e}"))??;
    let pid = child.id();
    launch_guard.commit_pid_with_job(
        pid,
        "train",
        if is_parakeet {
            "Starting Parakeet personal voice model update…"
        } else {
            "Starting Whisper personal voice model training…"
        },
    );

    let st_status = state.inner().clone();
    let initial_status =
        tokio::task::spawn_blocking(move || current_personal_lora_status(&st_status))
            .await
            .map_err(|e| format!("trainer status worker error: {e}"))?;
    let _ = app.emit("personal-lora-status", &initial_status);

    let st_bg = state.inner().clone();
    let app_bg = app.clone();
    tauri::async_runtime::spawn(async move {
        let st_stream = st_bg.clone();
        let app_stream = app_bg.clone();
        let outcome = tokio::task::spawn_blocking(move || {
            run_personal_lora_child_streaming(child, pid, &st_stream, &app_stream)
        })
        .await;
        match outcome {
            Ok(Ok((stdout, stderr, exit_ok))) => {
                if is_parakeet {
                    let (status, msg, promoted) =
                        personal_lora::parse_parakeet_train_output(&stdout, &stderr, exit_ok);
                    if promoted {
                        let _ = tokio::task::spawn_blocking(|| {
                            perception::parakeet::reload_parakeet_engine();
                        })
                        .await;
                    }
                    st_bg.personal_lora.finish_run(pid, status, Some(msg));
                } else {
                    let (status, msg) =
                        personal_lora::parse_background_run_output(&stdout, &stderr, exit_ok);
                    st_bg.personal_lora.finish_run(pid, status, Some(msg));
                }
            }
            Ok(Err(e)) => {
                st_bg.personal_lora.finish_run(
                    pid,
                    "failed".to_string(),
                    Some(format!("Trainer wait error: {e}")),
                );
            }
            Err(e) => {
                st_bg.personal_lora.finish_run(
                    pid,
                    "failed".to_string(),
                    Some(format!("Trainer task error: {e}")),
                );
            }
        }
        let st_done = st_bg.clone();
        if let Ok(updated) =
            tokio::task::spawn_blocking(move || current_personal_lora_status(&st_done)).await
        {
            let _ = app_bg.emit("personal-lora-status", &updated);
        }
    });

    Ok(initial_status)
}

#[tauri::command]
pub(crate) async fn run_personal_lora_eval(
    app: AppHandle,
    state: State<'_, AppState>,
    include_dev_recorder: Option<bool>,
) -> Result<personal_lora::PersonalLoraStatus, String> {
    let launch_guard = state
        .personal_lora
        .try_begin_launch()
        .ok_or_else(|| "A personal voice model job is already running.".to_string())?;

    let dev_recorder_on = {
        let settings = state.settings.read();
        cfg!(debug_assertions) || settings.dev_recorder.enabled
    };
    let work_dir = personal_lora::default_work_dir();
    let eval_json = work_dir.join("parakeet-eval.json");
    let cache_dir = work_dir.join("parakeet-run").join("encoder_cache");

    let mut args = vec![
        "parakeet".to_string(),
        "eval".to_string(),
        "--output-json".to_string(),
        eval_json.to_string_lossy().to_string(),
        "--cache-dir".to_string(),
        cache_dir.to_string_lossy().to_string(),
        "--progress-jsonl".to_string(),
    ];
    if include_dev_recorder.unwrap_or(dev_recorder_on) {
        args.push("--include-dev-recorder".to_string());
    }

    let child = tokio::task::spawn_blocking(move || -> Result<std::process::Child, String> {
        let trainer = personal_lora::discover_trainer_command().ok_or_else(|| {
            "Standalone trainer (`tools/voice-lora` + `uv` or `voice-lora` on PATH) was not found."
                .to_string()
        })?;
        trainer
            .build_command(&args)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to start voice accuracy benchmark: {e}"))
    })
    .await
    .map_err(|e| format!("eval launch worker error: {e}"))??;
    let pid = child.id();
    launch_guard.commit_pid_with_job(pid, "eval", "Running 3-bucket voice accuracy benchmark…");

    let st_status = state.inner().clone();
    let initial_status =
        tokio::task::spawn_blocking(move || current_personal_lora_status(&st_status))
            .await
            .map_err(|e| format!("eval status worker error: {e}"))?;
    let _ = app.emit("personal-lora-status", &initial_status);

    let st_bg = state.inner().clone();
    let app_bg = app.clone();
    tauri::async_runtime::spawn(async move {
        let st_stream = st_bg.clone();
        let app_stream = app_bg.clone();
        let outcome = tokio::task::spawn_blocking(move || {
            run_personal_lora_child_streaming(child, pid, &st_stream, &app_stream)
        })
        .await;
        match outcome {
            Ok(Ok((stdout, stderr, exit_ok))) => {
                let (status, msg) =
                    personal_lora::parse_parakeet_eval_output(&stdout, &stderr, exit_ok);
                st_bg.personal_lora.finish_run(pid, status, Some(msg));
            }
            Ok(Err(e)) => {
                st_bg.personal_lora.finish_run(
                    pid,
                    "failed".to_string(),
                    Some(format!("Eval wait error: {e}")),
                );
            }
            Err(e) => {
                st_bg.personal_lora.finish_run(
                    pid,
                    "failed".to_string(),
                    Some(format!("Eval task error: {e}")),
                );
            }
        }
        let st_done = st_bg.clone();
        if let Ok(updated) =
            tokio::task::spawn_blocking(move || current_personal_lora_status(&st_done)).await
        {
            let _ = app_bg.emit("personal-lora-status", &updated);
        }
    });

    Ok(initial_status)
}

#[tauri::command]
pub(crate) async fn revert_personal_parakeet_model(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<personal_lora::PersonalLoraStatus, String> {
    let st = state.inner().clone();
    let updated = tokio::task::spawn_blocking(move || -> Result<personal_lora::PersonalLoraStatus, String> {
        perception::parakeet::clear_parakeet_personal_decoder()
            .map_err(|e| format!("Failed to revert personal Parakeet model: {e}"))?;
        Ok(current_personal_lora_status(&st))
    })
    .await
    .map_err(|e| format!("revert parakeet worker error: {e}"))??;
    let _ = app.emit("personal-lora-status", &updated);
    Ok(updated)
}

#[tauri::command]
pub(crate) async fn cancel_personal_lora_training(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<personal_lora::PersonalLoraStatus, String> {
    let st = state.inner().clone();
    let updated = tokio::task::spawn_blocking(move || {
        st.personal_lora.cancel_active();
        current_personal_lora_status(&st)
    })
    .await
    .map_err(|e| format!("cancel trainer worker error: {e}"))?;
    let _ = app.emit("personal-lora-status", &updated);
    Ok(updated)
}

#[tauri::command]
pub(crate) async fn set_personal_lora_schedule(
    app: AppHandle,
    state: State<'_, AppState>,
    enabled: bool,
    include_dev_recorder: Option<bool>,
) -> Result<personal_lora::PersonalLoraStatus, String> {
    let inc_dev = include_dev_recorder.unwrap_or(false);
    let st = state.inner().clone();
    let updated = tokio::task::spawn_blocking(move || -> Result<personal_lora::PersonalLoraStatus, String> {
        personal_lora::run_schedule_command(enabled, inc_dev)?;
        Ok(current_personal_lora_status(&st))
    })
    .await
    .map_err(|e| format!("schedule worker error: {e}"))??;
    let _ = app.emit("personal-lora-status", &updated);
    Ok(updated)
}

#[tauri::command]
pub(crate) async fn open_voice_dataset_folder(state: State<'_, AppState>) -> Result<(), String> {
    let dir = state.voice_dataset.root_dir().to_path_buf();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        std::fs::create_dir_all(&dir).map_err(|e| format!("failed to create dataset dir: {e}"))?;
        open_or_reveal_path_blocking(&dir, false)
    })
    .await
    .map_err(|e| format!("open dataset worker error: {e}"))?
}

#[tauri::command]
pub(crate) async fn clear_voice_dataset(state: State<'_, AppState>) -> Result<VoiceDatasetStats, String> {
    let ds = state.voice_dataset.clone();
    tokio::task::spawn_blocking(move || {
        ds.clear_dataset()?;
        Ok::<VoiceDatasetStats, anyhow::Error>(ds.stats())
    })
    .await
    .map_err(|e| format!("dataset worker error: {e}"))?
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) async fn clear_learned_vocabulary(state: State<'_, AppState>) -> Result<VoiceDatasetStats, String> {
    let ds = state.voice_dataset.clone();
    tokio::task::spawn_blocking(move || {
        ds.clear_learned_profile()?;
        Ok::<VoiceDatasetStats, anyhow::Error>(ds.stats())
    })
    .await
    .map_err(|e| format!("dataset worker error: {e}"))?
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) async fn flag_dictation_drop(
    state: State<'_, AppState>,
    card_id: String,
    expected_note: Option<String>,
    corrected_text: Option<String>,
    feedback_tags: Option<Vec<String>>,
) -> Result<DictationReproSummary, String> {
    let (card_text, original_raw_text, clip_id) = {
        let guard = state.cards.read();
        guard
            .iter()
            .find(|c| c.id == card_id)
            .map(|c| {
                let raw = c
                    .metadata
                    .get("rawTranscript")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| c.markdown.clone());
                let clip = c
                    .metadata
                    .get("clipId")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                (c.markdown.clone(), raw, clip)
            })
            .unwrap_or_default()
    };

    let cleaned_corrected = corrected_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let edit_diff = cleaned_corrected
        .as_deref()
        .and_then(|edited| compute_transcript_edit_diff(&original_raw_text, edited));
    let effective_corrected = edit_diff.as_ref().map(|d| d.edited_text.clone());

    // 1. If this card is the actively streaming live dictation session, snapshot the live mic
    //    ring buffer (from this episode's start, up to 30s) and current pass-by-pass trace
    //    without interrupting microphone capture.
    let live_match = {
        let guard = state.live_dictation.lock();
        guard.as_ref().and_then(|sess| {
            if sess.card_id.lock().as_str() == card_id.as_str() {
                let engine = sess.engine_snapshot.lock().clone();
                let trace = sess
                    .trace_recorder
                    .lock()
                    .snapshot_record("user_flagged", &engine, None, None);
                Some((trace, engine.context_start_sample))
            } else {
                None
            }
        })
    };

    let was_live_card = live_match.is_some();
    let (trace_opt, pcm_opt) = if let Some((live_trace, episode_start_sample)) = live_match {
        let audio = state.audio.clone();
        let pcm = tokio::task::spawn_blocking(move || {
            // Prefer slicing from this episode's start (with 0.5s pre-roll) so back-to-back flags
            // after an episode split capture only the newly flagged episode's audio.
            let from_episode = if episode_start_sample > 0 {
                let req_start = episode_start_sample.saturating_sub(8_000);
                audio
                    .snapshot_pcm_16khz_window_if_ready(req_start, 0, 0, 0, usize::MAX)
                    .ok()
                    .and_then(|(_, buf)| buf)
                    .filter(|p| !p.is_empty())
                    .map(|p| tail_repro_pcm(&p))
            } else {
                None
            };
            from_episode.or_else(|| {
                audio
                    .snapshot_pcm_16khz_tail(dictation_trace::MAX_REPRO_PCM_SAMPLES)
                    .map(|p| tail_repro_pcm(&p))
                    .ok()
            })
        })
        .await
        .unwrap_or(None);
        if let Some(ref pcm_buf) = pcm {
            // Cache this episode's trace + PCM so the sealed card can still be re-flagged later
            // (e.g. to add/update a note) after the live loop advances to the next episode.
            let mut cache = state.recent_dictation_repros.lock();
            cache.retain(|r| r.card_id != card_id);
            cache.push(RecentDictationRepro {
                card_id: card_id.clone(),
                pcm_16k: pcm_buf.clone(),
                trace: live_trace.clone(),
            });
            if cache.len() > 5 {
                cache.remove(0);
            }
        }
        (Some(live_trace), pcm)
    } else {
        // 2. Otherwise check the recent completed/context-switched dictation repro cache.
        let cached = state
            .recent_dictation_repros
            .lock()
            .iter()
            .rev()
            .find(|r| r.card_id == card_id)
            .map(|r| (r.trace.clone(), r.pcm_16k.clone()));
        match cached {
            Some((trace, pcm)) => (Some(trace), Some(pcm)),
            None => (None, None),
        }
    };

    let card_id_bg = card_id.clone();
    let note_bg = expected_note.clone();
    let tags_bg = sanitize_feedback_tags(feedback_tags.as_deref().unwrap_or(&[]));
    let cleaned_tags = tags_bg.clone();
    let positive_only = is_positive_feedback(
        &cleaned_tags,
        effective_corrected.as_deref(),
        expected_note.as_deref(),
    );
    let card_text_bg = original_raw_text.clone();
    let corrected_bg = effective_corrected.clone();
    let diff_bg = edit_diff.clone();
    let clip_id_bg = clip_id.clone();
    let voice_ds_bg = state.voice_dataset.clone();
    let trace_for_dev = trace_opt.clone();
    let pcm_for_dev = pcm_opt.clone();
    let settings_for_dev = state.settings.read().clone();
    let window_for_dev = state.focused_window.read().clone();
    let audio_for_dev = state.audio.clone();
    let store_for_dev = state.store.clone();
    let summary = tokio::task::spawn_blocking(move || {
        let dir = dictation_repros_dir();
        let repro = save_drop_repro_bundle(
            &dir,
            &card_id_bg,
            &card_text_bg,
            corrected_bg.as_deref(),
            diff_bg.as_ref(),
            &tags_bg,
            note_bg.as_deref(),
            trace_opt.as_ref(),
            pcm_opt.as_deref(),
        )?;
        // Also mirror into `dev-recorder/flags/` + today's searchable JSONL so agents and
        // offline personalization see audio, raw transcript, edited transcript, structured diff, tags, and note.
        let dev_note = format_feedback_note(&tags_bg, note_bg.as_deref());
        let raw_samples = (DEFAULT_FLAG_AUDIO_SECONDS as usize) * 16_000;
        let raw_ring_pcm = audio_for_dev
            .snapshot_dev_ring_tail(raw_samples)
            .ok()
            .filter(|p| !p.is_empty());
        let trigger_name = if positive_only {
            "card_feedback_good"
        } else {
            "card_flag"
        };
        let row_status = if positive_only { "positive" } else { "open" };
        if let Ok(flag_summary) = save_dev_flag_bundle(
            &dev_recorder_dir(),
            DevFlagInput {
                trigger: trigger_name,
                note: dev_note.as_deref(),
                window: window_for_dev.as_ref(),
                settings: &settings_for_dev,
                trace: trace_for_dev.as_ref(),
                raw_pcm_16k: raw_ring_pcm.as_deref(),
                fallback_processed_pcm_16k: pcm_for_dev.as_deref(),
                voice_note_pcm_16k: None,
                logs_override: None,
                card_id: Some(&card_id_bg),
                card_text: Some(&card_text_bg),
                corrected_text: corrected_bg.as_deref(),
                edit_diff: diff_bg.as_ref(),
            },
        ) {
            let _ = store_for_dev.record_dev_flag_row(&DevFlagRow {
                id: flag_summary.id.clone(),
                ts_ms: Utc::now().timestamp_millis(),
                trigger: trigger_name.to_string(),
                app_name: window_for_dev.as_ref().map(|w| w.app_name.clone()),
                context_label: window_for_dev
                    .as_ref()
                    .and_then(|w| w.context_label.clone()),
                card_id: Some(card_id_bg.clone()),
                typed_text: Some(card_text_bg.clone()),
                corrected_text: corrected_bg.clone(),
                note: dev_note.clone(),
                stt_model: settings_for_dev.stt.model.clone(),
                vad_threshold: settings_for_dev.stt.vad_threshold,
                raw_rms: None,
                processed_rms: None,
                audio_secs: flag_summary.audio_seconds,
                flag_dir: flag_summary.flag_dir,
                git_head: current_git_head_cached(),
                status: row_status.to_string(),
            });
            let _ = store_for_dev.record_work_event(&context_engine::WorkEventInput {
                ts_ms: Utc::now().timestamp_millis(),
                kind: "flag".to_string(),
                source: trigger_name.to_string(),
                app_name: window_for_dev
                    .as_ref()
                    .map(|w| w.app_name.clone())
                    .unwrap_or_else(|| shared_types::brand::APP_NAME.to_string()),
                window_title: window_for_dev.as_ref().map(|w| w.window_title.clone()),
                context_label: window_for_dev
                    .as_ref()
                    .and_then(|w| w.context_label.clone()),
                url: window_for_dev.as_ref().and_then(|w| w.url.clone()),
                workspace_project: window_for_dev
                    .as_ref()
                    .and_then(context_engine::extract_workspace_project),
                trigger_action: Some(trigger_name.to_string()),
                summary: dev_note.clone().unwrap_or_else(|| card_text_bg.clone()),
                ref_table: Some("dev_flags".to_string()),
                ref_id: Some(flag_summary.id),
                metadata: json!({
                    "cardId": card_id_bg,
                    "correctedText": corrected_bg,
                    "feedbackTags": tags_bg,
                    "sentiment": if positive_only { "up" } else { "down" },
                }),
            });
        }
        // When the user edited the transcript inside the unified Flag flow, also record the
        // `(raw -> corrected)` pair in the local voice dataset for offline personalization.
        if let Some(ref edited) = corrected_bg {
            let new_terms = extract_correction_new_terms(&card_text_bg, edited);
            if let Err(err) = voice_ds_bg.record_user_correction(
                clip_id_bg.as_deref(),
                &card_text_bg,
                edited,
                &new_terms,
            ) {
                tracing::warn!(error = %err, "failed to record flagged edit in voice dataset");
            }
        } else {
            if !positive_only {
                let _ = voice_ds_bg.mark_pseudo_clip_excluded(
                    clip_id_bg.as_deref(),
                    Some(&card_text_bg),
                    "card_flag",
                );
            }
            if let Some(ref note) = note_bg {
                // Even when the user only typed a flag note (e.g. "instead of ParcTree it should be
                // worktree"), purge any rare/CamelCase term from the flagged card that the note calls out.
                let note_lower = note.to_ascii_lowercase();
                let flagged_terms: Vec<String> = extract_rare_spoken_terms(&card_text_bg)
                    .into_iter()
                    .filter(|term| note_lower.contains(&term.to_ascii_lowercase()))
                    .collect();
                if !flagged_terms.is_empty() {
                    if let Err(err) = voice_ds_bg.remove_learned_terms(&flagged_terms) {
                        tracing::warn!(error = %err, "failed to purge flagged misheard terms from learned vocab");
                    }
                }
            }
        }
        Ok::<_, std::io::Error>(repro)
    })
    .await
    .map_err(|e| format!("repro save worker error: {e}"))?
    .map_err(|e| format!("failed to save drop repro: {e}"))?;

    let cleaned_note = expected_note
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let updated_card = {
        let mut guard = state.cards.write();
        if let Some(card) = guard.iter_mut().find(|c| c.id == card_id) {
            if !card.metadata.is_object() {
                card.metadata = json!({});
            }
            if let Some(obj) = card.metadata.as_object_mut() {
                obj.insert(
                    "dictationFlaggedPath".to_string(),
                    json!(summary.json_path),
                );
                obj.insert(
                    "dictationFlaggedAudioSecs".to_string(),
                    json!(summary.audio_seconds),
                );
                if let Some(note) = cleaned_note {
                    obj.insert("dictationFlaggedNote".to_string(), json!(note));
                } else {
                    obj.remove("dictationFlaggedNote");
                }
                if !cleaned_tags.is_empty() {
                    obj.insert("dictationFlaggedTags".to_string(), json!(cleaned_tags));
                } else {
                    obj.remove("dictationFlaggedTags");
                }
                obj.insert(
                    "dictationFeedbackSentiment".to_string(),
                    json!(if positive_only { "up" } else { "down" }),
                );
                if let Some(ref edited) = effective_corrected {
                    card.markdown = edited.clone();
                    obj.insert("corrected".to_string(), json!(true));
                    obj.entry("rawTranscript".to_string())
                        .or_insert_with(|| json!(card_text));
                }
            }
            card.updated_at = Utc::now();
            Some(card.clone())
        } else {
            None
        }
    };
    if let Some(card) = updated_card {
        let _ = state
            .events_tx
            .send(HudEvent::CardUpserted(Box::new(card)));
    }

    // Seal this flagged episode and immediately start a fresh live dictation episode so the user
    // can keep dictating in a clean card and report again without stopping the mic (positive
    // thumbs-up does not interrupt an active episode).
    if was_live_card && !positive_only {
        if let Some(sess) = state.live_dictation.lock().as_ref() {
            if sess.card_id.lock().as_str() == card_id.as_str() {
                sess.split_episode_requested.store(true, Ordering::SeqCst);
            }
        }
    }

    tracing::warn!(
        card_id = %card_id,
        json_path = %summary.json_path,
        wav_path = ?summary.wav_path,
        audio_seconds = summary.audio_seconds,
        feedback_tags = ?cleaned_tags,
        expected_note = ?cleaned_note,
        "user flagged dictation drop repro"
    );

    Ok(summary)
}

#[tauri::command]
pub(crate) async fn open_dictation_repros_folder() -> Result<(), String> {
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let dir = dictation_repros_dir();
        std::fs::create_dir_all(&dir).map_err(|e| format!("failed to create repros dir: {e}"))?;
        open_or_reveal_path_blocking(&dir, false)
    })
    .await
    .map_err(|e| format!("open repros worker error: {e}"))?
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_dev_utterance_recording(
    state: AppState,
    source: &'static str,
    app_name: String,
    context_label: Option<String>,
    raw_transcript: String,
    typed_text: Option<String>,
    final_text: String,
    model: String,
    vad_threshold: f32,
    dropped_words: Vec<String>,
    anomalies: Vec<String>,
    processed_pcm_16k: Option<Vec<f32>>,
) {
    spawn_dev_utterance_recording_with_meta(
        state,
        source,
        app_name,
        context_label,
        raw_transcript,
        typed_text,
        final_text,
        model,
        vad_threshold,
        dropped_words,
        anomalies,
        processed_pcm_16k,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_dev_utterance_recording_with_meta(
    state: AppState,
    source: &'static str,
    app_name: String,
    context_label: Option<String>,
    raw_transcript: String,
    typed_text: Option<String>,
    final_text: String,
    model: String,
    vad_threshold: f32,
    dropped_words: Vec<String>,
    anomalies: Vec<String>,
    processed_pcm_16k: Option<Vec<f32>>,
    submit_meta: Option<DevSubmitDecisionMeta>,
) {
    let cfg = state.settings.read().dev_recorder.clone();
    if !effective_dev_recorder_enabled(&cfg) || state.audio.is_dev_ring_privacy_paused() {
        return;
    }

    let utterance_id = generate_dev_utterance_id();

    // Track completed external dictation utterances for automatic post-dictation friction
    // detection (heavy Backspace/Undo bursts and manual Return after missed Smart Turn submits).
    if let Some(typed) = typed_text
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
    {
        if matches!(
            source,
            "always_on_idle_standby"
                | "live_dictation"
                | "live_dictation_switch"
                | "live_dictation_auto_submit"
                | "live_dictation_submit"
                | "push_to_talk"
        ) {
            let focused = state.focused_window.read().clone();
            let stt_cfg = state.settings.read().stt.clone();
            let auto_submit_expected = focused.as_ref().is_some_and(|win| {
                stt_cfg.dictation_auto_submit_enabled
                    && stt_cfg.dictation_auto_submit_mode
                        == shared_types::DictationAutoSubmitMode::Timed
                    && crate::adapters_ext::resolve_dictation_submit_for_window(
                        &state, win, &stt_cfg,
                    )
                    .policy
                        == dictation_core::DictationSubmitPolicy::AutoSubmit
            });
            let target_pid = focused.as_ref().and_then(|w| w.pid);
            let now_ms = state.monotonic_ms();
            let key = state
                .live_dictation
                .lock()
                .as_ref()
                .map(|s| s.card_id.lock().clone())
                .unwrap_or_else(|| format!("{source}-{now_ms}"));
            state
                .dictation_friction
                .lock()
                .record_finished_utterance(
                    hud_devtools::friction_detector::TrackedDictationUtterance {
                        key,
                        utterance_id: Some(utterance_id.clone()),
                        source: source.to_string(),
                        app_name: app_name.clone(),
                        target_pid,
                        typed_text: typed.to_string(),
                        auto_submit_expected,
                        ended_at_ms: now_ms,
                    },
                );
        }
    }

    let processed_pcm_16k = processed_pcm_16k.filter(|p| !p.is_empty());
    let audio = state.audio.clone();
    let store = state.store.clone();
    let wanted_raw_samples = processed_pcm_16k
        .as_ref()
        .map(|p| p.len().clamp(16_000, 16_000 * 60))
        .unwrap_or(16_000 * 15);
    tauri::async_runtime::spawn_blocking(move || {
        static LAST_DEV_DB_PRUNE_EPOCH_SECS: AtomicU64 = AtomicU64::new(0);
        let raw_pcm = audio
            .snapshot_dev_ring_tail(wanted_raw_samples)
            .ok()
            .filter(|p| !p.is_empty());
        match record_dev_utterance(
            &dev_recorder_dir(),
            &cfg,
            DevUtteranceInput {
                id_override: Some(&utterance_id),
                source,
                app_name: &app_name,
                context_label: context_label.as_deref(),
                raw_transcript: &raw_transcript,
                typed_text: typed_text.as_deref(),
                final_text: &final_text,
                model: &model,
                vad_threshold,
                dropped_words: &dropped_words,
                anomalies: &anomalies,
                raw_pcm_16k: raw_pcm.as_deref(),
                processed_pcm_16k: processed_pcm_16k.as_deref(),
                submit_meta,
            },
        ) {
            Ok(recorded) => {
                if let Err(err) = store.record_dev_utterance_row(&DevUtteranceRow {
                    id: recorded.id,
                    ts_ms: recorded.ts_ms,
                    source: source.to_string(),
                    app_name,
                    context_label,
                    model,
                    raw_transcript,
                    typed_text,
                    final_text,
                    vad_threshold,
                    raw_rms: recorded.raw_rms,
                    processed_rms: recorded.processed_rms,
                    audio_secs: recorded.audio_secs,
                    dropped_words,
                    anomalies,
                    clip_dir: recorded.clip_dir,
                    git_head: recorded.git_head,
                }) {
                    tracing::warn!(%err, "failed to record dev_utterances row in memory.db");
                }
                let now_secs = Utc::now().timestamp().max(0) as u64;
                let prev = LAST_DEV_DB_PRUNE_EPOCH_SECS.load(Ordering::Relaxed);
                if now_secs.saturating_sub(prev) >= 3_600
                    && LAST_DEV_DB_PRUNE_EPOCH_SECS
                        .compare_exchange(prev, now_secs, Ordering::Relaxed, Ordering::Relaxed)
                        .is_ok()
                {
                    let _ = store.prune_dev_telemetry_older_than(
                        DEFAULT_DEV_TELEMETRY_RETENTION_DAYS,
                    );
                }
            }
            Err(err) => {
                tracing::warn!(%err, "failed to record Dev Flight Recorder utterance");
            }
        }
    });
}

/// Silently records a Tier-2 automatic post-dictation friction signal (`auto_heavy_backspace` /
/// `auto_missed_submit`) into the unified `memory.db` (`dev_friction_signals` table) and a
/// bounded rolling audio/log bundle under `dev-recorder/signals/` (7 days / 100 MB FIFO).
///
/// Intentionally keeps permanent `dev-recorder/flags/` strictly for explicit user bug reports and
/// never emits `HudEvent::DevFlagSaved` popup toasts.
pub(crate) fn spawn_auto_friction_signal(
    state: AppState,
    flag: hud_devtools::friction_detector::AutoFrictionFlag,
) {
    // Always exclude heavily-backspaced utterances from clean Stage 2 pseudo-label replay
    // (even when Dev Flight Recorder is disabled) so silent mishears never poison local LoRA.
    if flag.trigger == "auto_heavy_backspace" && !flag.typed_text.trim().is_empty() {
        let voice_ds = state.voice_dataset.clone();
        let typed = flag.typed_text.clone();
        tauri::async_runtime::spawn(async move {
            let _ = tokio::task::spawn_blocking(move || {
                voice_ds.mark_pseudo_clip_excluded(None, Some(&typed), "auto_heavy_backspace")
            })
            .await;
        });
    }

    let cfg = state.settings.read().dev_recorder.clone();
    if !effective_dev_recorder_enabled(&cfg) || state.audio.is_dev_ring_privacy_paused() {
        return;
    }

    tauri::async_runtime::spawn(async move {
        let max_samples = (DEFAULT_SIGNAL_AUDIO_SECONDS as usize) * 16_000;
        let audio = state.audio.clone();
        let raw_pcm = tokio::task::spawn_blocking(move || {
            audio
                .snapshot_dev_ring_tail(max_samples)
                .ok()
                .filter(|p| !p.is_empty())
        })
        .await
        .unwrap_or(None);

        let live_trace = {
            let guard = state.live_dictation.lock();
            guard.as_ref().map(|sess| {
                let engine = sess.engine_snapshot.lock().clone();
                let trace = sess
                    .trace_recorder
                    .lock()
                    .snapshot_record(flag.trigger, &engine, None, None);
                trace
            })
        };

        let (trace_opt, fallback_proc_pcm) = if let Some(trace) = live_trace {
            (Some(trace), None)
        } else {
            let target_typed = flag.typed_text.trim();
            let recent = state
                .recent_dictation_repros
                .lock()
                .last()
                .filter(|r| !target_typed.is_empty() && r.trace.typed_text.trim() == target_typed)
                .cloned();
            match recent {
                Some(r) => (Some(r.trace), Some(r.pcm_16k)),
                None => (None, None),
            }
        };

        let settings = state.settings.read().clone();
        let window = state.focused_window.read().clone();
        let store = state.store.clone();
        let trigger = flag.trigger;
        let utterance_id = flag.utterance_id.clone();
        let source = flag.source.clone();
        let note = flag.note.clone();
        let typed_text = flag.typed_text.clone();
        let app_name = flag.app_name.clone();
        let delay_ms = flag.delay_ms;
        let backspaces = flag.backspaces;
        let word_deletes = flag.word_deletes;
        let undos = flag.undos;

        let result = tokio::task::spawn_blocking(move || {
            let summary = save_dev_signal_bundle(
                &dev_recorder_dir(),
                DevSignalInput {
                    trigger,
                    utterance_id: utterance_id.as_deref(),
                    source: Some(&source),
                    note: Some(&note),
                    window: window.as_ref(),
                    settings: &settings,
                    trace: trace_opt.as_ref(),
                    raw_pcm_16k: raw_pcm.as_deref(),
                    fallback_processed_pcm_16k: fallback_proc_pcm.as_deref(),
                    typed_text: &typed_text,
                    delay_ms,
                    backspaces,
                    word_deletes,
                    undos,
                },
            )?;
            let context_label = window.as_ref().and_then(|w| w.context_label.clone());
            let row_app = if !app_name.trim().is_empty() {
                app_name
            } else {
                window
                    .as_ref()
                    .map(|w| w.app_name.clone())
                    .unwrap_or_default()
            };
            if let Err(err) = store.record_dev_friction_signal_row(&DevFrictionSignalRow {
                id: summary.id.clone(),
                ts_ms: summary.ts_ms,
                trigger: trigger.to_string(),
                utterance_id: utterance_id.clone(),
                app_name: row_app.clone(),
                context_label: context_label.clone(),
                source: Some(source.clone()),
                typed_chars: typed_text.trim().chars().count() as u32,
                typed_text: typed_text.clone(),
                delay_ms,
                backspaces,
                word_deletes,
                undos,
                stt_model: settings.stt.model.clone(),
                vad_threshold: settings.stt.vad_threshold,
                raw_rms: summary.raw_rms,
                processed_rms: summary.processed_rms,
                audio_secs: summary.audio_seconds,
                signal_dir: Some(summary.rel_signal_dir.clone()),
                note: Some(note.clone()),
                git_head: summary.git_head.clone(),
                status: "open".to_string(),
            }) {
                tracing::warn!(%err, trigger, "failed to record dev_friction_signals row in memory.db");
            }
            let _ = store.record_work_event(&context_engine::WorkEventInput {
                ts_ms: summary.ts_ms,
                kind: "friction".to_string(),
                source: trigger.to_string(),
                app_name: row_app,
                window_title: window.as_ref().map(|w| w.window_title.clone()),
                context_label,
                url: window.as_ref().and_then(|w| w.url.clone()),
                workspace_project: window
                    .as_ref()
                    .and_then(context_engine::extract_workspace_project),
                trigger_action: Some(trigger.to_string()),
                summary: note,
                ref_table: Some("dev_friction_signals".to_string()),
                ref_id: Some(summary.id.clone()),
                metadata: json!({
                    "utteranceId": utterance_id,
                    "delayMs": delay_ms,
                    "backspaces": backspaces,
                    "wordDeletes": word_deletes,
                    "undos": undos,
                    "typedText": typed_text,
                }),
            });
            Ok::<_, std::io::Error>(summary)
        })
        .await;

        match result {
            Ok(Ok(summary)) => {
                tracing::info!(
                    signal_id = %summary.id,
                    signal_dir = %summary.rel_signal_dir,
                    trigger,
                    app = %flag.app_name,
                    delay_ms,
                    backspaces,
                    word_deletes,
                    undos,
                    "recorded post-dictation friction signal"
                );
            }
            Ok(Err(err)) => {
                tracing::warn!(%err, trigger, "failed to save automatic friction signal bundle");
            }
            Err(err) => {
                tracing::warn!(%err, trigger, "automatic friction signal task panicked");
            }
        }
    });
}

pub(crate) async fn flag_dev_issue_internal(
    state: AppState,
    trigger: &'static str,
    note: Option<String>,
    seconds: Option<u32>,
) -> Result<DevFlagSummary, String> {
    let secs = seconds
        .unwrap_or(DEFAULT_FLAG_AUDIO_SECONDS)
        .clamp(5, MAX_FLAG_AUDIO_SECONDS);
    let max_samples = (secs as usize) * 16_000;
    let privacy_paused = state.audio.is_dev_ring_privacy_paused()
        || state.focused_window_redaction.read().is_some()
        || perception::is_secure_event_input_enabled();

    // Immediately freeze raw pre-DSP audio from the 5-min RAM ring before anything overwrites it
    // (skipped whenever Privacy Guard or Secure Event Input is active).
    let audio = state.audio.clone();
    let raw_pcm = if privacy_paused {
        None
    } else {
        tokio::task::spawn_blocking(move || {
            audio
                .snapshot_dev_ring_tail(max_samples)
                .ok()
                .filter(|p| !p.is_empty())
        })
        .await
        .unwrap_or(None)
    };

    // Attach active live dictation trace if running, otherwise most recent cached dictation trace.
    let live_trace = if privacy_paused {
        None
    } else {
        let guard = state.live_dictation.lock();
        guard.as_ref().map(|sess| {
            let engine = sess.engine_snapshot.lock().clone();
            let card_id = sess.card_id.lock().clone();
            let trace = sess
                .trace_recorder
                .lock()
                .snapshot_record("dev_flag", &engine, None, None);
            (Some(card_id), trace)
        })
    };

    let (card_id_opt, trace_opt, fallback_proc_pcm) = if privacy_paused {
        (None, None, None)
    } else if let Some((cid, trace)) = live_trace {
        (cid, Some(trace), None)
    } else {
        let recent = state.recent_dictation_repros.lock().last().cloned();
        match recent {
            Some(r) => (Some(r.card_id), Some(r.trace), Some(r.pcm_16k)),
            None => (None, None, None),
        }
    };

    let settings = state.settings.read().clone();
    let window = state.focused_window.read().clone();
    let note_bg = note.clone();
    let store_bg = state.store.clone();
    let voice_ds_bg = state.voice_dataset.clone();
    let clip_id_for_flag = card_id_opt.as_deref().and_then(|cid| {
        state
            .cards
            .read()
            .iter()
            .find(|c| c.id == cid)
            .and_then(|c| c.metadata.get("clipId").and_then(|v| v.as_str()))
            .map(str::to_string)
    });

    let summary = tokio::task::spawn_blocking(move || {
        let summary = save_dev_flag_bundle(
            &dev_recorder_dir(),
            DevFlagInput {
                trigger,
                note: note_bg.as_deref(),
                window: window.as_ref(),
                settings: &settings,
                trace: trace_opt.as_ref(),
                raw_pcm_16k: raw_pcm.as_deref(),
                fallback_processed_pcm_16k: fallback_proc_pcm.as_deref(),
                voice_note_pcm_16k: None,
                logs_override: None,
                card_id: card_id_opt.as_deref(),
                card_text: None,
                corrected_text: None,
                edit_diff: None,
            },
        )?;
        let flag_ts_ms = Utc::now().timestamp_millis();
        let flag_app = window
            .as_ref()
            .map(|w| w.app_name.clone())
            .or_else(|| trace_opt.as_ref().map(|t| t.app_name.clone()));
        let flag_ctx = window.as_ref().and_then(|w| w.context_label.clone());
        let flag_typed = trace_opt
            .as_ref()
            .map(|t| t.typed_text.clone())
            .filter(|s| !s.trim().is_empty());
        let _ = voice_ds_bg.mark_pseudo_clip_excluded(
            clip_id_for_flag.as_deref(),
            flag_typed.as_deref(),
            "user_flag",
        );
        let _ = store_bg.record_dev_flag_row(&DevFlagRow {
            id: summary.id.clone(),
            ts_ms: flag_ts_ms,
            trigger: trigger.to_string(),
            app_name: flag_app.clone(),
            context_label: flag_ctx.clone(),
            card_id: card_id_opt,
            typed_text: flag_typed.clone(),
            corrected_text: None,
            note: note_bg.clone(),
            stt_model: settings.stt.model.clone(),
            vad_threshold: settings.stt.vad_threshold,
            raw_rms: None,
            processed_rms: None,
            audio_secs: summary.audio_seconds,
            flag_dir: summary.flag_dir.clone(),
            git_head: current_git_head_cached(),
            status: "open".to_string(),
        });
        let _ = store_bg.record_work_event(&context_engine::WorkEventInput {
            ts_ms: flag_ts_ms,
            kind: "flag".to_string(),
            source: trigger.to_string(),
            app_name: flag_app.unwrap_or_else(|| shared_types::brand::APP_NAME.to_string()),
            window_title: window.as_ref().map(|w| w.window_title.clone()),
            context_label: flag_ctx,
            url: window.as_ref().and_then(|w| w.url.clone()),
            workspace_project: window
                .as_ref()
                .and_then(context_engine::extract_workspace_project),
            trigger_action: Some(trigger.to_string()),
            summary: note_bg
                .or(flag_typed)
                .unwrap_or_else(|| format!("Manual flag ({trigger})")),
            ref_table: Some("dev_flags".to_string()),
            ref_id: Some(summary.id.clone()),
            metadata: json!({ "flagDir": summary.flag_dir }),
        });
        Ok::<_, std::io::Error>(summary)
    })
    .await
    .map_err(|e| format!("dev flag worker error: {e}"))?
    .map_err(|e| format!("failed to save Dev Flight Recorder flag: {e}"))?;

    tracing::warn!(
        flag_id = %summary.id,
        flag_dir = %summary.flag_dir,
        audio_seconds = summary.audio_seconds,
        trigger,
        note = ?note,
        "saved Dev Flight Recorder flag bundle"
    );
    let _ = state.events_tx.send(HudEvent::DevFlagSaved(summary.clone()));
    if state.call_mode_active.load(Ordering::Relaxed) {
        if let Err(err) = save_record_mishear_repro_internal(
            state.clone(),
            trigger,
            note.clone(),
            None,
            seconds,
        )
        .await
        {
            tracing::warn!(%err, "failed to mirror Record-mode hotkey flag into dictation-repros");
        }
    }
    Ok(summary)
}

pub(crate) async fn save_record_mishear_repro_internal(
    state: AppState,
    trigger: &'static str,
    expected_note: Option<String>,
    excerpt: Option<String>,
    seconds: Option<u32>,
) -> Result<DictationReproSummary, String> {
    let clamped_secs = seconds.unwrap_or(60).clamp(10, 60) as usize;
    let max_samples = clamped_secs * 16_000;
    let sys_audio = state.sys_audio.clone();
    let mic_audio = state.audio.clone();
    let (sys_pcm, mic_pcm) = tokio::task::spawn_blocking(move || {
        let sys = sys_audio
            .snapshot_recent_pcm_16khz(max_samples)
            .ok()
            .filter(|p| !p.is_empty());
        let mic = mic_audio
            .snapshot_dev_ring_tail(max_samples)
            .ok()
            .filter(|p| !p.is_empty());
        (sys, mic)
    })
    .await
    .map_err(|e| format!("record repro snapshot worker error: {e}"))?;

    let mut recent = state.store.recent_transcripts(24);
    recent.reverse(); // chronological: oldest -> newest
    let transcripts: Vec<RecordReproTranscriptLine> = recent
        .into_iter()
        .map(|seg| RecordReproTranscriptLine {
            id: seg.id.to_string(),
            timestamp: seg.timestamp.to_rfc3339(),
            speaker: match seg.speaker {
                TranscriptSpeaker::System => "system".to_string(),
                TranscriptSpeaker::User => "user".to_string(),
            },
            text: seg.text,
        })
        .collect();

    let settings = state.settings.read().clone();
    let app_name = state
        .focused_window
        .read()
        .as_ref()
        .map(|w| w.app_name.clone())
        .unwrap_or_default();
    let mic_active = state.call_mic_active.load(Ordering::Relaxed);
    let streaming_model = settings
        .stt
        .streaming_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let dual_model = streaming_model.is_some();

    let note_bg = expected_note.clone();
    let summary = tokio::task::spawn_blocking(move || {
        save_record_repro_bundle(
            &dictation_repros_dir(),
            RecordReproInput {
                trigger,
                app_name: &app_name,
                model: &settings.stt.model,
                streaming_model: streaming_model.as_deref(),
                dual_model,
                mic_active,
                vad_threshold: settings.stt.vad_threshold,
                excerpt: excerpt.as_deref(),
                expected_note: note_bg.as_deref(),
                transcripts: &transcripts,
                system_pcm_16k: sys_pcm.as_deref(),
                mic_pcm_16k: mic_pcm.as_deref(),
            },
        )
    })
    .await
    .map_err(|e| format!("record repro write worker error: {e}"))?
    .map_err(|e| format!("failed to save Record mishear repro bundle: {e}"))?;

    tracing::warn!(
        json_path = %summary.json_path,
        wav_path = ?summary.wav_path,
        audio_seconds = summary.audio_seconds,
        transcripts = summary.pass_count,
        trigger,
        expected_note = ?expected_note,
        "saved Record-mode mishear repro bundle"
    );
    Ok(summary)
}

#[tauri::command]
pub(crate) async fn flag_record_mishear(
    state: State<'_, AppState>,
    expected_note: Option<String>,
    excerpt: Option<String>,
    seconds: Option<u32>,
) -> Result<DictationReproSummary, String> {
    save_record_mishear_repro_internal(
        state.inner().clone(),
        "record_ui",
        expected_note,
        excerpt,
        seconds,
    )
    .await
}

#[tauri::command]
pub(crate) async fn flag_record_word_correction(
    state: State<'_, AppState>,
    segment_ids: Vec<String>,
    speaker: String,
    excerpt: String,
    full_segment_text: Option<String>,
    corrected_excerpt: Option<String>,
    source_context: Option<String>,
) -> Result<RecordWordCorrectionResult, String> {
    let clean_excerpt = excerpt.trim().to_string();
    if clean_excerpt.is_empty() {
        return Err("Highlighted word or phrase cannot be empty.".to_string());
    }
    let clean_correction = corrected_excerpt
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let speaker_is_user = speaker.eq_ignore_ascii_case("user");
    let speaker_id = if speaker_is_user {
        let configured = state
            .settings
            .read()
            .stt
            .data_collection
            .speaker_id
            .trim()
            .to_string();
        if configured.is_empty() {
            "user".to_string()
        } else {
            configured
        }
    } else {
        "system_audio".to_string()
    };

    let matched = resolve_record_segment_audio(
        &state.recent_record_segment_audio,
        &segment_ids,
        &clean_excerpt,
    );
    let (pcm_16k, matched_text) = match matched {
        Some((pcm, txt)) => (pcm, Some(txt)),
        None => {
            // Segment aged out of the 40-segment ring; fall back to recent 12s audio tail.
            let sys_audio = state.sys_audio.clone();
            let mic_audio = state.audio.clone();
            let tail = tokio::task::spawn_blocking(move || {
                let max_samples = 12 * 16_000;
                if speaker_is_user {
                    mic_audio.snapshot_dev_ring_tail(max_samples).unwrap_or_default()
                } else {
                    sys_audio
                        .snapshot_recent_pcm_16khz(max_samples)
                        .unwrap_or_default()
                }
            })
            .await
            .unwrap_or_default();
            (tail, None)
        }
    };

    let raw_text = matched_text
        .or_else(|| {
            full_segment_text
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .unwrap_or_else(|| clean_excerpt.clone());

    let corrected_segment_text = clean_correction
        .as_deref()
        .map(|corr| replace_excerpt_in_text(&raw_text, &clean_excerpt, corr));
    let learned_terms = clean_correction
        .as_deref()
        .map(|corr| extract_correction_terms(&clean_excerpt, corr))
        .unwrap_or_default();

    let audio_seconds = pcm_16k.len() as f64 / 16_000.0;
    let stt_cfg = state.settings.read().stt.clone();
    let streaming_model = stt_cfg
        .streaming_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let app_category = {
        let prefix = if clean_correction.is_some() {
            "record_correction"
        } else {
            "record_flag"
        };
        match source_context
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(ctx) => format!("{prefix}:{}", ctx.chars().take(60).collect::<String>()),
            None => prefix.to_string(),
        }
    };

    let ds = state.voice_dataset.clone();
    let speaker_id_bg = speaker_id.clone();
    let raw_text_bg = raw_text.clone();
    let clean_excerpt_bg = clean_excerpt.clone();
    let corrected_seg_bg = corrected_segment_text.clone();
    let learned_terms_bg = learned_terms.clone();
    let (clip_id, dataset_stats) = tokio::task::spawn_blocking(move || -> Result<(Option<String>, VoiceDatasetStats), String> {
        let clip_id = if pcm_16k.len() >= 8_000 {
            ds.save_clip(NewVoiceClipInput {
                pcm_16k,
                speaker_id: speaker_id_bg,
                language: stt_cfg.language,
                streaming_model,
                final_model: stt_cfg.model,
                beam_size: stt_cfg.final_pass_beam_size,
                // Preserve the exact highlighted/flagged word for quick review & future training filters.
                raw_streaming_text: Some(clean_excerpt_bg),
                raw_final_text: raw_text_bg.clone(),
                polished_text: None,
                avg_token_prob: None,
                min_token_prob: None,
                initial_prompt_used: None,
                app_category,
                max_storage_mb: stt_cfg.data_collection.max_storage_mb.max(250),
            })
            .map_err(|e| format!("failed to save record clip: {e}"))?
        } else {
            None
        };

        if let Some(corrected_full) = corrected_seg_bg.as_deref() {
            ds.record_user_correction(
                clip_id.as_deref(),
                &raw_text_bg,
                corrected_full,
                &learned_terms_bg,
            )
            .map_err(|e| format!("failed to record word correction: {e}"))?;
        }
        Ok((clip_id, ds.stats()))
    })
    .await
    .map_err(|e| format!("record word correction worker error: {e}"))??;

    Ok(RecordWordCorrectionResult {
        clip_id,
        audio_seconds,
        corrected: clean_correction.is_some(),
        learned_terms,
        corrected_segment_text,
        speaker_id,
        dataset_stats,
    })
}

#[tauri::command]
pub(crate) async fn flag_dev_issue(
    state: State<'_, AppState>,
    note: Option<String>,
    seconds: Option<u32>,
) -> Result<DevFlagSummary, String> {
    flag_dev_issue_internal(state.inner().clone(), "ui", note, seconds).await
}

#[tauri::command]
pub(crate) async fn toggle_voice_flag(
    state: State<'_, AppState>,
    excerpt: Option<String>,
    seconds: Option<u32>,
) -> Result<bool, String> {
    crate::voice_flag::toggle_voice_flag_capture(state.inner().clone(), "ui_voice", excerpt, seconds)
        .await
}

#[tauri::command]
pub(crate) fn finish_voice_flag(
    state: State<'_, AppState>,
    note_override: Option<String>,
) -> Result<bool, String> {
    Ok(crate::voice_flag::finish_active_voice_flag(
        state.inner(),
        note_override,
    ))
}

#[tauri::command]
pub(crate) fn cancel_voice_flag(state: State<'_, AppState>) -> Result<bool, String> {
    Ok(crate::voice_flag::cancel_active_voice_flag(state.inner()))
}

#[tauri::command]
pub(crate) async fn get_dev_recorder_stats(state: State<'_, AppState>) -> Result<DevRecorderStats, String> {
    let cfg = state.settings.read().dev_recorder.clone();
    let ring_active = state.audio.is_dev_ring_enabled();
    let ring_seconds = state.audio.dev_ring_seconds();
    let privacy_paused = state.audio.is_dev_ring_privacy_paused();
    tokio::task::spawn_blocking(move || {
        compute_dev_recorder_stats(
            &dev_recorder_dir(),
            &cfg,
            ring_active,
            ring_seconds,
            privacy_paused,
        )
    })
    .await
    .map_err(|e| format!("dev recorder stats worker error: {e}"))
}

#[tauri::command]
pub(crate) async fn open_dev_recorder_folder() -> Result<(), String> {
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let dir = dev_recorder_dir();
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create dev-recorder dir: {e}"))?;
        open_or_reveal_path_blocking(&dir, false)
    })
    .await
    .map_err(|e| format!("open dev-recorder worker error: {e}"))?
}

#[tauri::command]
pub(crate) async fn clear_dev_recorder_clips(state: State<'_, AppState>) -> Result<DevRecorderStats, String> {
    let cfg = state.settings.read().dev_recorder.clone();
    let ring_active = state.audio.is_dev_ring_enabled();
    let ring_seconds = state.audio.dev_ring_seconds();
    let privacy_paused = state.audio.is_dev_ring_privacy_paused();
    tokio::task::spawn_blocking(move || {
        let dir = dev_recorder_dir();
        clear_fifo_clips(&dir)?;
        Ok::<_, std::io::Error>(compute_dev_recorder_stats(
            &dir,
            &cfg,
            ring_active,
            ring_seconds,
            privacy_paused,
        ))
    })
    .await
    .map_err(|e| format!("dev recorder clear worker error: {e}"))?
    .map_err(|e| format!("failed to clear dev-recorder clips: {e}"))
}

#[tauri::command]
pub(crate) async fn discover_sessions(state: State<'_, AppState>) -> Result<Vec<DiscoveredSession>, String> {
    let registry = state.adapter_registry.clone();
    Ok(discover_live_sessions_with_registry(&registry).await)
}

#[tauri::command]
pub(crate) fn toggle_stealth(app: AppHandle, state: State<'_, AppState>) -> Result<bool, String> {
    let settings = {
        let mut s = state.settings.write();
        s.exclude_from_capture = !s.exclude_from_capture;
        s.clone()
    };
    spawn_save_settings(state.settings.clone());
    if let Some(win) = app.get_webview_window("main") {
        apply_window_platform_flags(&app, &win, &settings);
    }
    let _ = state
        .events_tx
        .send(HudEvent::SettingsUpdated(Box::new(settings.clone())));
    Ok(settings.exclude_from_capture)
}

#[tauri::command]
pub(crate) async fn set_main_window_resizable(
    app: AppHandle,
    resizable: bool,
    min_width: Option<f64>,
    min_height: Option<f64>,
) -> Result<(), String> {
    if let Some(win) = app.get_webview_window("main") {
        if let (Some(w), Some(h)) = (min_width, min_height) {
            if w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0 {
                win.set_min_size(Some(tauri::LogicalSize::new(w, h)))
                    .map_err(|e| format!("failed to set main window min size ({w}x{h}): {e}"))?;
            }
        }
        win.set_resizable(resizable)
            .map_err(|e| format!("failed to set main window resizable={resizable}: {e}"))?;
    }
    Ok(())
}

#[tauri::command]
pub(crate) async fn verify_stealth(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<StealthVerification, String> {
    let enabled = state.settings.read().exclude_from_capture;
    let tray_hidden = if let Some(tray) = app.tray_by_id(MAIN_TRAY_ID) {
        if enabled {
            // Re-assert tray invisibility in case OS recreated status item.
            let _ = tray.set_visible(false);
        }
        enabled
    } else {
        true
    };

    let raw_handle_addr: usize = if let Some(win) = app.get_webview_window("main") {
        #[cfg(target_os = "macos")]
        {
            win.ns_window().map(|p| p as usize).unwrap_or(0)
        }
        #[cfg(target_os = "windows")]
        {
            win.hwnd().map(|h| h.0 as usize).unwrap_or(0)
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            let _ = win;
            0
        }
    } else {
        0
    };

    // Brief settle so WindowServer commits a just-toggled sharingType/tray state before readback.
    tokio::time::sleep(std::time::Duration::from_millis(60)).await;

    tokio::task::spawn_blocking(move || unsafe {
        verify_hud_stealth(raw_handle_addr, enabled, tray_hidden)
    })
    .await
    .map_err(|e| format!("stealth verification worker error: {e}"))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct FastPreviewFrame {
    pub(crate) window: shared_types::ActiveWindowInfo,
    pub(crate) thumb_base64: Option<String>,
    pub(crate) width: Option<u32>,
    pub(crate) height: Option<u32>,
    pub(crate) redacted: bool,
    pub(crate) redaction_reason: Option<String>,
}

#[tauri::command]
pub(crate) async fn capture_fast_preview_frame(
    state: State<'_, AppState>,
) -> Result<FastPreviewFrame, String> {
    let privacy = state.settings.read().privacy.clone();
    let cached_win = state.focused_window.read().clone();
    let cached_redaction = state.focused_window_redaction.read().clone();
    let latest_snap_redacted = state
        .store
        .latest_snapshot()
        .is_some_and(|s| s.redacted);
    let own_pid = std::process::id();
    tokio::task::spawn_blocking(move || {
        // Fast metadata + cached URL privacy check — skips expensive 240-node AX text dump.
        let need_url = !privacy.blocked_url_patterns.is_empty() || privacy.pause_on_incognito;
        let win_info = inspect_focused_window_for_privacy(need_url);
        if perception::is_secure_event_input_enabled() {
            let mut scrubbed = win_info;
            crate::scrub_sensitive_window_fields(&mut scrubbed);
            return Ok(FastPreviewFrame {
                window: scrubbed,
                thumb_base64: None,
                width: None,
                height: None,
                redacted: true,
                redaction_reason: Some(
                    "Secure Event Input active (password or protected input)".to_string(),
                ),
            });
        }
        if win_info.pid != Some(own_pid) {
            let (scrubbed, live_reason) = scrub_window_if_redacted(win_info.clone(), &privacy);
            if let Some(reason) = live_reason {
                return Ok(FastPreviewFrame {
                    window: scrubbed,
                    thumb_base64: None,
                    width: None,
                    height: None,
                    redacted: true,
                    redaction_reason: Some(reason),
                });
            }
        }
        let used_cached = win_info.pid == Some(own_pid) || win_info.app_name.trim().is_empty();
        let effective_win = if used_cached {
            cached_win.unwrap_or(win_info)
        } else {
            win_info
        };
        if used_cached {
            if let Some(reason) = cached_redaction.or_else(|| {
                latest_snap_redacted.then(|| "Focused background window is redacted".to_string())
            }) {
                let mut scrubbed = effective_win;
                crate::scrub_sensitive_window_fields(&mut scrubbed);
                return Ok(FastPreviewFrame {
                    window: scrubbed,
                    thumb_base64: None,
                    width: None,
                    height: None,
                    redacted: true,
                    redaction_reason: Some(reason),
                });
            }
        }
        let (scrubbed, redaction_reason) = scrub_window_if_redacted(effective_win, &privacy);
        if let Some(reason) = redaction_reason {
            return Ok(FastPreviewFrame {
                window: scrubbed,
                thumb_base64: None,
                width: None,
                height: None,
                redacted: true,
                redaction_reason: Some(reason),
            });
        }
        let excluded = context_engine::find_excluded_visible_windows(Some(&scrubbed), &privacy);
        let (thumb, w, h) = perception::capture_fast_preview_excluding(Some(&scrubbed), &excluded)
            .map_err(|e| e.to_string())?;
        Ok(FastPreviewFrame {
            window: scrubbed,
            thumb_base64: Some(thumb),
            width: Some(w),
            height: Some(h),
            redacted: false,
            redaction_reason: None,
        })
    })
    .await
    .map_err(|e| format!("preview worker error: {e}"))?
}

#[tauri::command]
pub(crate) async fn capture_preview_now(state: State<'_, AppState>) -> Result<ContextSnapshot, String> {
    let st = state.inner().clone();
    let (snapshot, _, _) = tokio::task::spawn_blocking(move || collect_now(&st, true))
        .await
        .map_err(|e| format!("preview worker error: {e}"))?
        .map_err(|e| format!("screen capture failed: {e}"))?;
    Ok(snapshot)
}

#[tauri::command]
pub(crate) fn capture_and_ask(
    state: State<'_, AppState>,
    prompt: Option<String>,
    flagged_excerpts: Option<Vec<String>>,
    context_override: Option<ContextOverride>,
) {
    spawn_route_prompt_with_capture(
        state.inner().clone(),
        prompt,
        None,
        None,
        None,
        "manual".to_string(),
        None,
        flagged_excerpts.unwrap_or_default(),
        context_override,
    );
}

#[tauri::command]
pub(crate) fn get_recent_windows(state: State<'_, AppState>) -> Vec<RecentWindowEntry> {
    state.recent_windows.lock().list()
}

#[tauri::command]
pub(crate) async fn copy_agent_brief(
    state: State<'_, AppState>,
    prompt: Option<String>,
    flagged_excerpts: Option<Vec<String>>,
    context_override: Option<ContextOverride>,
) -> Result<AgentBriefSummary, String> {
    let st = state.inner().clone();
    let text = prompt.unwrap_or_default();
    let flags = flagged_excerpts.unwrap_or_default();
    let decision = resolve_local_context_decision(
        &st,
        &text,
        flags.len(),
        "clipboard",
        context_override,
    )
    .await;
    let latest = st.store.latest_snapshot();
    let (brief, screenshot_path, _) = assemble_routed_agent_brief(
        &st,
        &text,
        &flags,
        "clipboard",
        &decision,
        true,
        latest.as_ref(),
    )
    .await;
    copy_text_to_clipboard(&brief)
        .await
        .map_err(|e| format!("Failed to copy agent brief: {e}"))?;
    Ok(AgentBriefSummary {
        brief,
        decision,
        screenshot_path,
    })
}

#[tauri::command]
pub(crate) async fn start_voice_recording(state: State<'_, AppState>) -> Result<(), String> {
    if state.voice_flag.lock().is_some()
        || state.owner_enroll_capture_active.load(Ordering::SeqCst)
    {
        return Ok(());
    }
    if state.audio.is_recording() {
        return Ok(());
    }
    if state
        .ptt_start_in_flight
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Ok(());
    }
    let _start_guard = AtomicBoolResetGuard(state.ptt_start_in_flight.clone());
    state.stop_tts_playback();
    crate::anchor_pill::cancel_inflight_ambient_llm(state.inner());
    state.ptt_release_pending.store(false, Ordering::SeqCst);
    let my_gen = state.voice_session_gen.fetch_add(1, Ordering::SeqCst) + 1;

    let audio = state.audio.clone();
    let (start_res, target_win) = tokio::task::spawn_blocking(move || {
        let mut win = inspect_focused_window_basic();
        win.focused_element_editable = win.pid.and_then(inspect_focused_element_editable);
        let res = audio.start();
        (res, win)
    })
    .await
    .map_err(|e| format!("audio worker error: {e}"))?;

    if let Err(err) = start_res {
        let msg = format!("Mic unavailable: {err}");
        let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
            state: VoiceState::Error,
            level: 0.0,
            message: Some(msg.clone()),
        });
        return Err(msg);
    }
    if state.voice_session_gen.load(Ordering::SeqCst) != my_gen
        || state.voice_flag.lock().is_some()
        || state.owner_enroll_capture_active.load(Ordering::SeqCst)
    {
        state.ptt_release_pending.store(false, Ordering::SeqCst);
        if state.voice_flag.lock().is_none()
            && !state.owner_enroll_capture_active.load(Ordering::SeqCst)
        {
            let audio = state.audio.clone();
            let _ = tokio::task::spawn_blocking(move || {
                let _ = audio.stop_and_take_pcm_16khz();
            })
            .await;
        }
        return Ok(());
    }
    if state.ptt_release_pending.load(Ordering::SeqCst) {
        let _ = finish_ptt_start_and_check_release(state.inner(), _start_guard);
        return Ok(());
    }
    {
        let mut overrides = state.tool_overrides.write();
        if overrides.dictate == Some(false) {
            overrides.dictate = None;
        }
    }
    state.ptt_toggle_active.store(true, Ordering::Relaxed);
    *state.ptt_pressed_at.lock() = None;
    if is_prompt_bar_dictation_target_active(state.inner()) {
        start_prompt_bar_dictation(state.inner(), my_gen, 0, true, false);
        let _ = finish_ptt_start_and_check_release(state.inner(), _start_guard);
        return Ok(());
    }
    let (target_win, force_ask_hud) = resolve_voice_start_target(
        target_win,
        state.focused_window.read().clone(),
        std::process::id(),
        state.call_mode_active.load(Ordering::Relaxed),
    );
    let privacy_blocked =
        check_target_window_privacy_blocked(state.inner(), Some(&target_win)).is_some();
    let ask_app_label = target_win.app_name.trim().to_string();
    let live = if force_ask_hud || privacy_blocked {
        false
    } else {
        maybe_start_live_dictation(state.inner(), Some(target_win.clone()), true, false)
    };
    if !live {
        maybe_start_ask_keyword_listener(state.inner(), my_gen, Some(target_win));
    }
    if state.ptt_release_pending.load(Ordering::SeqCst) {
        let _ = finish_ptt_start_and_check_release(state.inner(), _start_guard);
        return Ok(());
    }
    let (stt_cfg, hotkeys) = {
        let s = state.settings.read();
        (s.stt.clone(), s.hotkeys.clone())
    };
    let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
        state: VoiceState::Listening,
        level: 0.0,
        message: Some(if live {
            "Live dictating — tap ⌥Space or click mic to stop".to_string()
        } else {
            format_ask_listening_message(&stt_cfg, &hotkeys, &ask_app_label, true, true)
        }),
    });
    let _ = finish_ptt_start_and_check_release(state.inner(), _start_guard);
    Ok(())
}

#[tauri::command]
pub(crate) fn stop_voice_and_submit(state: State<'_, AppState>) {
    state.ptt_toggle_active.store(false, Ordering::Relaxed);
    *state.ptt_pressed_at.lock() = None;
    request_ptt_stop_or_defer(state.inner());
}

#[tauri::command]
pub(crate) fn set_prompt_bar_focused(state: State<'_, AppState>, focused: bool) {
    state.prompt_bar_focused.store(focused, Ordering::Relaxed);
    if focused {
        state.hud_focused.store(true, Ordering::Relaxed);
        crate::always_on_voice::release_auto_armed_live_dictation_for_prompt_bar(state.inner());
        crate::prompt_routing::spawn_speculative_ask_prewarm(state.inner());
    }
    let _ = crate::always_on_voice::emit_always_on_voice_status(state.inner());
}

#[tauri::command]
pub(crate) fn cancel_prompt_bar_dictation(state: State<'_, AppState>) {
    crate::cancel_prompt_bar_dictation(state.inner(), true);
}

#[tauri::command]
pub(crate) fn send_active_ask_voice(state: State<'_, AppState>) -> bool {
    trigger_send_active_voice(state.inner())
}

#[tauri::command]
pub(crate) fn cancel_active_auto_send(state: State<'_, AppState>) -> bool {
    trigger_cancel_active_auto_send(state.inner())
}

#[tauri::command]
pub(crate) fn get_smart_turn_status() -> serde_json::Value {
    json!({
        "available": is_smart_turn_available(),
        "filename": perception::SMART_TURN_FILENAME,
    })
}

#[tauri::command]
pub(crate) fn cancel_active_stream(state: State<'_, AppState>) {
    if let Some(handle) = state.active_stream_task.lock().take() {
        handle.abort();
    }
    state.stop_tts_playback();
    state.finish_streaming_feed_cards();
}

#[tauri::command]
pub(crate) fn stop_tts_speech(state: State<'_, AppState>) {
    state.stop_tts_playback();
}

#[tauri::command]
pub(crate) fn speak_card_reply(
    state: State<'_, AppState>,
    card_id: String,
    text: String,
) -> bool {
    state.stop_tts_playback();
    let tts_cfg = state.tts_speak_config();
    let spoken = perception::speak_tts_markdown_reply_with_config(&text, &tts_cfg);
    if spoken > 0 {
        state.notify_tts_started(Some(card_id));
        true
    } else {
        false
    }
}

#[tauri::command]
pub(crate) fn dismiss_card(state: State<'_, AppState>, card_id: String) -> bool {
    if state
        .tts_active_card_id
        .lock()
        .as_deref()
        == Some(card_id.as_str())
    {
        state.stop_tts_playback();
    }
    state.dismiss_card(&card_id)
}

#[tauri::command]
pub(crate) fn clear_cards(state: State<'_, AppState>, scope: Option<String>) {
    // Preserve cached/open `call-inspect:*` Deep-Dive Reader cards; optionally scope clearing
    // to only Record conversation cards ("call") or only non-Record activity/ask cards ("activity").
    let scope_str = scope.as_deref().unwrap_or("all");
    let ids: Vec<String> = state
        .cards
        .read()
        .iter()
        .filter(|c| {
            if c.source.starts_with("call-inspect:") {
                return false;
            }
            match scope_str {
                "call" => is_record_conversation_card(c),
                "activity" => !is_record_conversation_card(c),
                _ => true,
            }
        })
        .map(|c| c.id.clone())
        .collect();
    for id in ids {
        state.dismiss_card(&id);
    }
    if scope_str == "all" || scope_str == "activity" {
        save_activity_log_ui_cutoff(Utc::now());
    }
}

#[tauri::command]
pub(crate) async fn trigger_card_action(
    state: State<'_, AppState>,
    card_id: String,
    action_id: String,
) -> Result<String, String> {
    let found = {
        let guard = state.cards.read();
        guard.iter().find(|c| c.id == card_id).cloned()
    };
    let Some(card) = found else {
        return Err("card not found".to_string());
    };
    let Some(action) = card.actions.iter().find(|a| a.id == action_id).cloned() else {
        return Err("action not found".to_string());
    };

    let _ = state.events_tx.send(HudEvent::CardActionClicked {
        card_id: card_id.clone(),
        action_id: action_id.clone(),
        action_kind: action.kind.clone(),
        payload: action.payload.clone(),
    });

    match action.kind {
        HudActionKind::Dismiss => {
            state.dismiss_card(&card_id);
            Ok("Dismissed".to_string())
        }
        HudActionKind::SendToAgent => {
            let prompt = action
                .payload
                .clone()
                .unwrap_or_else(|| format!("Follow up on this HUD card ({}):\n\n{}", card.title, card.markdown));
            let target_cfg = state.settings.read().active_target.clone();
            if target_cfg.kind == AgentTargetKind::DirectVlm {
                return Err(
                    "Select a Focused Input or Live Agent Target (Orca / tmux / Terminal) in the top bar first."
                        .to_string(),
                );
            }
            if matches!(
                target_cfg.kind,
                AgentTargetKind::FocusedAppPaste | AgentTargetKind::FocusedAppAiDraft
            ) {
                let live_win = tokio::task::spawn_blocking(inspect_focused_window_basic)
                    .await
                    .unwrap_or_default();
                let cached_focused = state.focused_window.read().clone();
                let recent_windows: Vec<_> = state
                    .recent_windows
                    .lock()
                    .list()
                    .into_iter()
                    .map(|e| e.window)
                    .collect();
                let Some(target_win) = resolve_external_target_window(
                    live_win,
                    cached_focused,
                    &recent_windows,
                    std::process::id(),
                ) else {
                    return Err(
                        "No external target window found — click into the app you want to paste into first."
                            .to_string(),
                    );
                };
                if let Some(reason) =
                    check_target_window_privacy_blocked(state.inner(), Some(&target_win))
                {
                    return Err(format!("Blocked for privacy: {reason}"));
                }
                let auto_submit_apps = state.settings.read().stt.dictation_auto_submit_apps.clone();
                let press_enter = target_cfg.kind == AgentTargetKind::FocusedAppAiDraft
                    && target_cfg.auto_submit
                    && dictation_core::resolve_dictation_submit_policy(
                        &target_win.app_name,
                        &target_win.window_title,
                        target_win.url.as_deref(),
                        &auto_submit_apps,
                        true,
                        false,
                    )
                    .policy
                        == dictation_core::DictationSubmitPolicy::AutoSubmit;
                let paste_text = action.payload.as_deref().unwrap_or(&card.markdown);
                let pasted =
                    copy_and_paste_into_focused_app(paste_text, target_win.pid, press_enter)
                        .await
                        .map_err(|e| e.to_string())?;
                return Ok(if pasted {
                    "Pasted into focused app".to_string()
                } else {
                    "Copied to clipboard (press ⌘V)".to_string()
                });
            }
            let snap = state.store.latest_snapshot();
            let formatted = format_agent_prompt(
                &prompt,
                snap.as_ref(),
                Some(state.store.latest_json_path().as_path()),
                target_cfg.include_screenshot_path,
            );
            let _send_guard = state.enter_outbound_send();
            dispatch_to_adapter(&target_cfg, &formatted)
                .await
                .map_err(|e| e.to_string())
        }
        HudActionKind::RunWebhook => {
            let url = action
                .payload
                .ok_or_else(|| "missing webhook URL on action".to_string())?;
            let sanitized_snapshot = if card.source.starts_with("tool:") {
                None
            } else {
                state.store.latest_snapshot().map(|mut snap| {
                    snap.screenshot_thumb_base64 = None;
                    snap
                })
            };
            let status = fire_webhook(
                &url,
                json!({
                    "event": "hud.action_clicked",
                    "card": card,
                    "snapshot": sanitized_snapshot,
                }),
            )
            .await
            .map_err(|e| e.to_string())?;
            Ok(format!("Webhook returned HTTP {status}"))
        }
        HudActionKind::Copy | HudActionKind::ReplyByVoice => Ok("Handled in UI".to_string()),
    }
}

#[tauri::command]
pub(crate) async fn copy_to_clipboard(text: String) -> Result<(), String> {
    copy_text_to_clipboard(&text)
        .await
        .map_err(|e| format!("Failed to copy to clipboard: {e}"))
}

#[tauri::command]
pub(crate) fn rotate_mcp_token(state: State<'_, AppState>) -> Result<String, String> {
    let (new_token, path) =
        agent_bus::rotate_mcp_token().map_err(|e| format!("Failed to rotate MCP token: {e}"))?;
    *state.mcp_token.write() = new_token;
    tracing::info!(path = %path.display(), "rotated local MCP bearer token");
    Ok(path.to_string_lossy().into_owned())
}

#[tauri::command]
pub(crate) fn get_mcp_config_snippet(state: State<'_, AppState>) -> String {
    let port = state.settings.read().mcp_port;
    let (bin_path, _) = mcp_installer::resolve_mcp_binary_path();

    serde_json::to_string_pretty(&json!({
        "mcpServers": {
            (shared_types::brand::MCP_SERVER_NAME): {
                "command": bin_path,
                "env": {
                    "BUGLE_PORT": port.to_string()
                }
            }
        }
    }))
    .unwrap_or_default()
}

#[tauri::command]
pub(crate) async fn get_mcp_clients_status(
    state: State<'_, AppState>,
) -> Result<Vec<mcp_installer::McpClientStatus>, String> {
    let port = state.settings.read().mcp_port;
    tokio::task::spawn_blocking(move || mcp_installer::inspect_mcp_clients(port))
        .await
        .map_err(|e| format!("MCP status worker error: {e}"))
}

#[tauri::command]
pub(crate) fn get_mcp_usage_stats(state: State<'_, AppState>) -> agent_bus::McpUsageStats {
    state.mcp_usage.read().clone()
}

#[tauri::command]
pub(crate) async fn get_mcp_usage_analytics(
    state: State<'_, AppState>,
    days: Option<u32>,
) -> Result<context_engine::McpToolUsageAnalyticsSummary, String> {
    let clamped_days = days.unwrap_or(30).clamp(1, 365);
    let store = state.store.clone();
    let registered = agent_bus::mcp_registered_tool_names();
    tokio::task::spawn_blocking(move || {
        store.query_mcp_tool_usage_analytics(clamped_days, &registered)
    })
    .await
    .map_err(|e| format!("MCP analytics worker error: {e}"))?
    .map_err(|e| format!("Failed to query MCP analytics: {e}"))
}

#[tauri::command]
pub(crate) fn get_pipeline_perf_stats(
    state: State<'_, AppState>,
) -> agent_bus::PipelinePerfReport {
    agent_bus::PipelinePerfReport {
        context_pipeline: context_engine::global_pipeline_perf().snapshot(),
        mcp: state.mcp_usage.read().clone(),
    }
}

#[tauri::command]
pub(crate) fn reset_pipeline_perf_stats() {
    context_engine::global_pipeline_perf().reset();
}

#[tauri::command]
pub(crate) async fn install_mcp_client(
    state: State<'_, AppState>,
    client_id: String,
    include_rule: Option<bool>,
) -> Result<mcp_installer::McpInstallResult, String> {
    let (port, was_disabled) = {
        let mut s = state.settings.write();
        let was_off = !s.mcp_enabled;
        if was_off {
            s.mcp_enabled = true;
        }
        (s.mcp_port, was_off)
    };
    if was_disabled {
        sync_local_mcp_server(state.inner());
        spawn_save_settings(state.settings.clone());
        let updated = state.settings.read().clone();
        let _ = state
            .events_tx
            .send(HudEvent::SettingsUpdated(Box::new(updated)));
    }

    let with_rule = include_rule.unwrap_or(false);
    tokio::task::spawn_blocking(move || {
        mcp_installer::install_mcp_for_client(&client_id, port, with_rule)
    })
    .await
    .map_err(|e| format!("MCP installer worker error: {e}"))?
}

#[tauri::command]
pub(crate) async fn uninstall_mcp_client(
    state: State<'_, AppState>,
    client_id: String,
) -> Result<mcp_installer::McpInstallResult, String> {
    let port = state.settings.read().mcp_port;
    tokio::task::spawn_blocking(move || mcp_installer::uninstall_mcp_for_client(&client_id, port))
        .await
        .map_err(|e| format!("MCP uninstall worker error: {e}"))?
}

#[tauri::command]
pub(crate) async fn set_mcp_rule_enabled(
    state: State<'_, AppState>,
    client_id: String,
    enabled: bool,
) -> Result<mcp_installer::McpInstallResult, String> {
    let port = state.settings.read().mcp_port;
    tokio::task::spawn_blocking(move || {
        mcp_installer::set_mcp_rule_for_client(&client_id, port, enabled)
    })
    .await
    .map_err(|e| format!("MCP rule worker error: {e}"))?
}

fn round_one_decimal(v: f32) -> f32 {
    if !v.is_finite() || v < 0.0 {
        return 0.0;
    }
    (v * 10.0).round() / 10.0
}

pub(crate) fn parse_ps_resource_output(stdout: &str) -> std::collections::HashMap<u32, (f32, u64)> {
    let mut out = std::collections::HashMap::new();
    for line in stdout.lines() {
        let mut parts = line.split_whitespace();
        let Some(pid_raw) = parts.next() else {
            continue;
        };
        let Some(cpu_raw) = parts.next() else {
            continue;
        };
        let Some(rss_raw) = parts.next() else {
            continue;
        };
        let Ok(pid) = pid_raw.parse::<u32>() else {
            continue;
        };
        let cpu = cpu_raw
            .replace(',', ".")
            .parse::<f32>()
            .unwrap_or(0.0);
        let rss_kb = rss_raw.parse::<u64>().unwrap_or(0);
        out.insert(pid, (round_one_decimal(cpu), rss_kb.saturating_mul(1024)));
    }
    out
}

#[cfg(unix)]
fn sample_process_resources(pids: &[u32]) -> std::collections::HashMap<u32, (f32, u64)> {
    if pids.is_empty() {
        return std::collections::HashMap::new();
    }
    let pids_csv = pids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let Ok(output) = std::process::Command::new("ps")
        .env("LC_ALL", "C")
        .args(["-o", "pid=,%cpu=,rss=", "-p", &pids_csv])
        .output()
    else {
        return std::collections::HashMap::new();
    };
    if !output.status.success() {
        return std::collections::HashMap::new();
    }
    parse_ps_resource_output(&String::from_utf8_lossy(&output.stdout))
}

#[cfg(not(unix))]
fn sample_process_resources(_pids: &[u32]) -> std::collections::HashMap<u32, (f32, u64)> {
    std::collections::HashMap::new()
}

fn collect_app_resource_usage_sync(
    store: &context_engine::ContextStore,
) -> shared_types::AppResourceUsage {
    let main_pid = std::process::id();
    let llm_status = embedded_llm::embedded_llm_worker_status();
    let mut pids = vec![main_pid];
    if let Some(worker_pid) = llm_status.pid {
        if worker_pid != main_pid {
            pids.push(worker_pid);
        }
    }
    let samples = sample_process_resources(&pids);
    let (main_cpu_percent, main_rss_bytes) = samples.get(&main_pid).copied().unwrap_or((0.0, 0));

    let (llm_worker_running, llm_worker_pid, llm_loaded_model, llm_cpu_percent, llm_rss_bytes, llm_idle_secs) =
        if let Some(worker_pid) = llm_status.pid {
            let live_sample = samples.get(&worker_pid).copied();
            #[cfg(unix)]
            let alive = live_sample.is_some();
            #[cfg(not(unix))]
            let alive = llm_status.running;

            if alive {
                let (cpu, rss) = live_sample.unwrap_or((0.0, 0));
                (
                    true,
                    Some(worker_pid),
                    llm_status.loaded_model_id,
                    cpu,
                    rss,
                    llm_status.idle_secs,
                )
            } else {
                (false, None, None, 0.0, 0, None)
            }
        } else {
            (false, None, None, 0.0, 0, None)
        };

    let loaded_whisper_models = perception::loaded_whisper_models();
    let (hot_moment_count, hot_moment_bytes) = store.hot_moment_stats();
    let total_cpu_percent = round_one_decimal(main_cpu_percent + llm_cpu_percent);
    let total_rss_bytes = main_rss_bytes.saturating_add(llm_rss_bytes);

    shared_types::AppResourceUsage {
        main_pid,
        main_cpu_percent,
        main_rss_bytes,
        llm_worker_running,
        llm_worker_pid,
        llm_loaded_model,
        llm_cpu_percent,
        llm_rss_bytes,
        llm_idle_secs,
        loaded_whisper_models,
        hot_moment_count,
        hot_moment_bytes,
        total_cpu_percent,
        total_rss_bytes,
    }
}

pub(crate) fn build_hardware_tier_report_for_settings(
    settings: &AppSettings,
) -> shared_types::HardwareTierReport {
    let mut report = hardware_tier::cached_hardware_tier();
    let setting_warnings = hardware_tier::evaluate_settings_warnings(settings, &report);
    report.warnings.extend(setting_warnings);
    report
}

#[tauri::command]
pub(crate) async fn get_hardware_tier(
    state: State<'_, AppState>,
) -> Result<shared_types::HardwareTierReport, String> {
    let settings = state.settings.read().clone();
    tokio::task::spawn_blocking(move || build_hardware_tier_report_for_settings(&settings))
        .await
        .map_err(|e| format!("hardware tier worker error: {e}"))
}

#[tauri::command]
pub(crate) async fn apply_hardware_tier_defaults(
    state: State<'_, AppState>,
    app: AppHandle,
) -> Result<AppSettings, String> {
    let report = hardware_tier::cached_hardware_tier();
    let mut next = state.settings.read().clone();
    hardware_tier::apply_recommended_defaults(&mut next, &report);
    update_settings(app, state, next).await
}

#[tauri::command]
pub(crate) async fn get_app_resource_usage(
    state: State<'_, AppState>,
) -> Result<shared_types::AppResourceUsage, String> {
    let store = state.store.clone();
    tokio::task::spawn_blocking(move || collect_app_resource_usage_sync(&store))
        .await
        .map_err(|e| format!("resource telemetry worker error: {e}"))
}

#[tauri::command]
pub(crate) async fn unload_local_ai_worker(
    state: State<'_, AppState>,
) -> Result<shared_types::AppResourceUsage, String> {
    crate::anchor_pill::stop_embedded_llm_preload(state.inner());
    if let Some(prev_task) = state.pending_ask_prewarm_task.lock().take() {
        prev_task.abort();
    }
    *state.pending_ask_prewarm.lock() = None;
    let store = state.store.clone();
    tokio::task::spawn_blocking(move || {
        embedded_llm::clear_embedded_llm_cache();
        collect_app_resource_usage_sync(&store)
    })
    .await
    .map_err(|e| format!("unload local AI worker error: {e}"))
}

#[tauri::command]
pub(crate) fn set_attention_flow_mode(
    state: State<'_, AppState>,
    enabled: bool,
    app_scope: Option<String>,
) -> shared_types::AttentionQueueSnapshot {
    crate::attention::set_flow_auto_advance_impl(state.inner(), enabled, app_scope)
}

#[tauri::command]
pub(crate) async fn watch_current_orca_thread(
    state: State<'_, AppState>,
) -> Result<shared_types::AttentionQueueSnapshot, String> {
    crate::attention::watch_current_orca_thread_impl(state.inner()).await
}

#[tauri::command]
pub(crate) async fn focus_attention_item(
    state: State<'_, AppState>,
    id: String,
) -> Result<bool, String> {
    crate::attention::focus_attention_item_impl(state.inner(), &id).await
}

#[tauri::command]
pub(crate) async fn focus_next_attention_item(
    state: State<'_, AppState>,
) -> Result<Option<shared_types::AttentionItem>, String> {
    crate::attention::focus_next_attention_item_impl(state.inner()).await
}

#[tauri::command]
pub(crate) fn snooze_attention_item(
    state: State<'_, AppState>,
    id: String,
    duration_secs: Option<u64>,
) -> bool {
    crate::attention::snooze_item(state.inner(), &id, duration_secs.unwrap_or(15 * 60))
}

#[tauri::command]
pub(crate) fn dismiss_attention_item(state: State<'_, AppState>, id: String) -> bool {
    crate::attention::dismiss_item(state.inner(), &id)
}

#[tauri::command]
pub(crate) async fn return_focus_to_previous_app(
    state: State<'_, AppState>,
) -> Result<bool, String> {
    Ok(crate::background::return_focus_to_previous_app_impl(state.inner()).await)
}

#[tauri::command]
pub(crate) async fn get_work_brief(
    state: State<'_, AppState>,
) -> Result<Option<context_engine::CachedWorkBrief>, String> {
    let store = state.store.clone();
    let aliases = state.settings.read().work_context.project_aliases.clone();
    tokio::task::spawn_blocking(move || -> anyhow::Result<Option<context_engine::CachedWorkBrief>> {
        if let Some(cached) = store.load_cached_work_brief()? {
            return Ok(Some(cached));
        }
        let now_ms = chrono::Utc::now().timestamp_millis();
        let data = store.build_work_brief_data(&aliases, None, now_ms)?;
        let Some(md) = context_engine::render_deterministic_work_brief(&data, now_ms, 2200) else {
            return Ok(None);
        };
        Ok(Some(context_engine::CachedWorkBrief {
            generated_at_ms: now_ms,
            source_max_episode_ms: data.source_max_episode_ms,
            brief_markdown: md,
            alias_fingerprint: context_engine::alias_fingerprint(&aliases),
            is_llm_compiled: false,
        }))
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) async fn refresh_work_brief(
    state: State<'_, AppState>,
) -> Result<Option<context_engine::CachedWorkBrief>, String> {
    crate::work_context::refresh_work_brief(state.inner(), true)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) async fn list_thread_catchup_cards(
    state: State<'_, AppState>,
    limit: Option<usize>,
) -> Result<Vec<context_engine::ThreadCatchupCard>, String> {
    let store = state.store.clone();
    let cap = limit.unwrap_or(20).clamp(1, 100);
    tokio::task::spawn_blocking(move || store.list_thread_catchup_cards(cap))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) async fn revert_thread_auto_rename(
    state: State<'_, AppState>,
    thread_key: String,
) -> Result<Option<context_engine::ThreadCatchupCard>, String> {
    crate::work_context::revert_thread_auto_rename(state.inner(), &thread_key).await
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct FrontendCrashReportResult {
    pub id: String,
    pub signature: String,
    pub bundle_dir: String,
    pub issue_markdown: String,
}

#[tauri::command]
pub(crate) async fn report_frontend_crash(
    state: State<'_, AppState>,
    kind: String,
    message: String,
    stack: Option<String>,
    component_stack: Option<String>,
    location: Option<String>,
) -> Result<FrontendCrashReportResult, String> {
    let store = state.store.clone();
    tokio::task::spawn_blocking(move || -> Result<FrontendCrashReportResult, String> {
        let manifest = hud_devtools::crash_recorder::record_frontend_crash_bundle(
            hud_devtools::crash_recorder::FrontendCrashInput {
                kind,
                message,
                stack,
                component_stack,
                location,
                app_version: env!("CARGO_PKG_VERSION").to_string(),
            },
        )
        .map_err(|e| format!("failed to write frontend crash bundle: {e}"))?;

        let _ = store.insert_dev_crash(&context_engine::DevCrashRow {
            id: manifest.id.clone(),
            ts_ms: manifest.ts_ms,
            kind: manifest.kind.clone(),
            signature: manifest.signature.clone(),
            message: manifest.message.clone(),
            location: manifest.location.clone(),
            thread: manifest.thread.clone(),
            app_version: manifest.app_version.clone(),
            git_head: manifest.git_head.clone(),
            os: manifest.os.clone(),
            session_id: manifest.session_id.clone(),
            bundle_dir: manifest.bundle_dir.clone(),
            os_crash_path: manifest.os_crash_path.clone(),
            status: "open".to_string(),
        });

        let issue_markdown = std::fs::read_to_string(
            std::path::Path::new(&manifest.bundle_dir).join("github-issue.md"),
        )
        .unwrap_or_default();

        tracing::error!(
            crash_id = %manifest.id,
            signature = %manifest.signature,
            bundle_dir = %manifest.bundle_dir,
            "captured frontend crash in local Crash Flight Recorder"
        );

        Ok(FrontendCrashReportResult {
            id: manifest.id,
            signature: manifest.signature,
            bundle_dir: manifest.bundle_dir,
            issue_markdown,
        })
    })
    .await
    .map_err(|e| format!("frontend crash worker error: {e}"))?
}

#[cfg(test)]
mod resource_usage_tests {
    use super::*;

    #[test]
    fn parse_ps_resource_output_handles_multiple_pids_and_locales() {
        let sample = " 12345  14.7  456789\n  67890   0,0  1048576\n\ninvalid line\n";
        let map = parse_ps_resource_output(sample);
        assert_eq!(map.len(), 2);
        assert_eq!(map.get(&12345), Some(&(14.7, 456789 * 1024)));
        assert_eq!(map.get(&67890), Some(&(0.0, 1048576 * 1024)));
    }
}
