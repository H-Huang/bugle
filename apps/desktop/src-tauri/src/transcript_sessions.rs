use crate::AppState;
use chrono::{DateTime, Local, TimeZone, Utc};
use context_engine::{ContextStore, TranscriptSessionContext};
use desktop_core::text_helpers::{extract_media_source_scope, MediaSourceScope};
use hud_devtools::transcript_export::{
    saved_transcripts_dir, write_saved_transcript_to_dir, SaveTranscriptContextInput,
    SaveTranscriptFlagInput, SaveTranscriptSectionInput, SavedTranscriptSummary,
};
use shared_types::{
    ActiveWindowInfo, ComputerActivitySnapshot, HudEvent, TranscriptSegment,
    TranscriptSessionChangeKind, TranscriptSessionCutoffReason, TranscriptSessionDetail,
    TranscriptSessionSourceKind, TranscriptSessionSummary,
};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const MEETING_ENDED_SEAL_DELAY: Duration = Duration::from_secs(75);
const MEETING_ENDED_MIN_SPEECH_IDLE_MS: i64 = 60_000;

/// Tracks meeting-end transitions inside `spawn_computer_activity_watcher`.
#[derive(Default)]
pub(crate) struct SessionLifecycleTracker {
    was_meeting_active: bool,
    meeting_inactive_since: Option<Instant>,
}

/// Builds a `TranscriptSessionContext` from Bugle's current media scope & focused window
/// (respecting privacy redaction so redacted windows never leak into titles/URLs).
pub(crate) fn build_session_context(state: &AppState) -> TranscriptSessionContext {
    let media_scope = state.active_media_scope.read().clone();
    let redacted = state.focused_window_redaction.read().is_some();
    let focused = if redacted {
        None
    } else {
        state.focused_window.read().clone()
    };

    let context_label = focused.as_ref().and_then(|win| {
        let app = win.app_name.trim();
        let wt = win.window_title.trim();
        match (app.is_empty(), wt.is_empty()) {
            (false, false) => Some(format!("{app} — {wt}")),
            (false, true) => Some(app.to_string()),
            (true, false) => Some(wt.to_string()),
            (true, true) => None,
        }
    });

    // Only attach the focused URL if the focused window itself resolves to the active media scope,
    // so alt-tabbing to GitHub while watching YouTube never attaches GitHub's URL to the video.
    let source_url = focused.as_ref().and_then(|win| {
        let win_scope = extract_media_source_scope(win)?;
        if media_scope
            .as_ref()
            .map(|m| m.key == win_scope.key)
            .unwrap_or(true)
        {
            win.url
                .as_deref()
                .map(str::trim)
                .filter(|u| !u.is_empty())
                .map(str::to_string)
        } else {
            None
        }
    });

    TranscriptSessionContext {
        source_key: media_scope.as_ref().map(|m| m.key.clone()),
        source_label: media_scope.as_ref().and_then(|m| m.label.clone()),
        source_url,
        context_label,
    }
}

/// Converts a session's chronological segments into readable grouped Markdown sections.
fn build_markdown_sections(segments: &[TranscriptSegment]) -> Vec<SaveTranscriptSectionInput> {
    let mut out: Vec<SaveTranscriptSectionInput> = Vec::new();
    let mut last_speaker_key: Option<String> = None;
    let mut last_ts_ms: i64 = 0;

    for seg in segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        let speaker_label = seg.display_speaker().trim().to_string();
        let speaker_label = if speaker_label.is_empty() {
            "Speaker".to_string()
        } else {
            speaker_label
        };
        let spk_key = seg
            .speaker_id
            .as_deref()
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| speaker_label.to_ascii_lowercase());
        let ts_ms = seg.timestamp.timestamp_millis();

        let can_merge = last_speaker_key.as_deref() == Some(spk_key.as_str())
            && (ts_ms - last_ts_ms).abs() <= 90_000
            && out
                .last()
                .map(|prev| prev.text.len() + text.len() < 1_200)
                .unwrap_or(false);

        if can_merge {
            if let Some(prev) = out.last_mut() {
                if !prev.text.is_empty() {
                    prev.text.push(' ');
                }
                prev.text.push_str(text);
            }
        } else {
            out.push(SaveTranscriptSectionInput {
                speaker_label,
                timestamp: Some(seg.timestamp.to_rfc3339()),
                text: text.to_string(),
            });
            last_speaker_key = Some(spk_key);
        }
        last_ts_ms = ts_ms;
    }

    out
}

/// Explicit on-demand Markdown export for a saved transcript session into
/// `~/Documents/Bugle/Transcripts/`. Auto-saved history stays strictly in Bugle's app data
/// (`memory.db`) until the user explicitly requests a `.md` export.
pub(crate) fn export_session_markdown_blocking(
    store: &ContextStore,
    detail: &TranscriptSessionDetail,
) -> Result<SavedTranscriptSummary, String> {
    if detail.segments.is_empty()
        && detail.flagged_excerpts.is_empty()
        && detail.page_contexts.is_empty()
    {
        return Err("Session has no transcript content to export".to_string());
    }
    let sections = build_markdown_sections(&detail.segments);
    let flags: Vec<SaveTranscriptFlagInput> = detail
        .flagged_excerpts
        .iter()
        .map(|f| SaveTranscriptFlagInput {
            speaker_label: f.speaker_label.clone(),
            text: f.text.clone(),
            is_phrase: f.is_phrase,
        })
        .collect();
    let mut page_contexts: Vec<SaveTranscriptContextInput> = detail
        .page_contexts
        .iter()
        .map(|c| SaveTranscriptContextInput {
            app_name: c.app_name.clone(),
            window_title: c.window_title.clone(),
            url: c.url.clone(),
            captured_at: c.captured_at.clone(),
            text: c.text.clone(),
        })
        .collect();
    if page_contexts.is_empty() {
        if let Some(url) = detail
            .summary
            .source_url
            .as_deref()
            .filter(|u| !u.is_empty())
        {
            page_contexts.push(SaveTranscriptContextInput {
                app_name: String::new(),
                window_title: detail.summary.title.clone(),
                url: Some(url.to_string()),
                captured_at: None,
                text: String::new(),
            });
        }
    }

    let saved_at: DateTime<Local> = Utc
        .timestamp_millis_opt(detail.summary.started_at_ms)
        .single()
        .unwrap_or_else(Utc::now)
        .with_timezone(&Local);

    let dir = saved_transcripts_dir();
    let saved = write_saved_transcript_to_dir(
        &dir,
        Some(&detail.summary.title),
        detail.summary.context_label.as_deref(),
        &sections,
        &flags,
        &page_contexts,
        (detail.summary.duration_secs > 0).then_some(detail.summary.duration_secs),
        detail.summary.markdown_file_name.as_deref(),
        saved_at,
    )?;
    store.update_transcript_session_markdown_meta(
        &detail.summary.id,
        &saved.file_name,
        &saved.path,
    );
    Ok(saved)
}

/// Central ingestion entry point for all finalized Record Mode / live transcript segments.
///
/// Persists strictly inside Bugle's app data (`memory.db`), handling:
/// - Smart cutoff detection (new video / new meeting / silence gap)
/// - Source-aware auto-resume (paused video within 24h, dropped meeting within 15m/5m)
/// - Rewind sentence deduplication right after resuming
/// - Syncing the live ring buffer & broadcasting `VoiceTranscribed` / `TranscriptSessionChanged`
pub(crate) fn record_live_transcript_segment(state: &AppState, seg: TranscriptSegment) {
    let ctx = build_session_context(state);
    let outcome = state
        .store
        .ingest_transcript_session_segment(seg.clone(), &ctx);

    let Some(outcome) = outcome else {
        state.store.push_transcript(seg.clone());
        let _ = state.events_tx.send(HudEvent::VoiceTranscribed(seg));
        return;
    };

    if outcome.deduplicated_rewind {
        if let Some(live_segments) = outcome.replaced_live_segments {
            let _ = state.events_tx.send(HudEvent::TranscriptSessionChanged {
                kind: outcome.change,
                active_session: Some(Box::new(outcome.active_session)),
                sealed_session: outcome.sealed_session.map(|s| Box::new(s.summary)),
                live_segments: Some(live_segments),
                resume_markers_ms: Some(outcome.resume_markers_ms),
            });
        }
        return;
    }

    if let Some(live_segments) = outcome.replaced_live_segments {
        state.store.push_transcript(seg.clone());
        let _ = state.events_tx.send(HudEvent::TranscriptSessionChanged {
            kind: outcome.change,
            active_session: Some(Box::new(outcome.active_session)),
            sealed_session: outcome.sealed_session.map(|s| Box::new(s.summary)),
            live_segments: Some(live_segments),
            resume_markers_ms: Some(outcome.resume_markers_ms),
        });
        return;
    }

    state.store.push_transcript(seg.clone());
    let _ = state.events_tx.send(HudEvent::VoiceTranscribed(seg));

    if outcome.change == TranscriptSessionChangeKind::Resumed
        || outcome.active_session.segment_count == 1
    {
        let _ = state.events_tx.send(HudEvent::TranscriptSessionChanged {
            kind: outcome.change,
            active_session: Some(Box::new(outcome.active_session)),
            sealed_session: None,
            live_segments: None,
            resume_markers_ms: Some(outcome.resume_markers_ms),
        });
    }
}

/// Seals the currently active transcript session (if non-empty) inside `memory.db`,
/// optionally clears the live stream, and notifies the frontend.
pub(crate) fn seal_active_session_and_sync(
    state: &AppState,
    reason: TranscriptSessionCutoffReason,
    clear_live: bool,
) -> Option<TranscriptSessionSummary> {
    let sealed = state.store.seal_active_transcript_session(reason);
    if clear_live {
        state.store.clear_transcripts();
    }
    let Some(detail) = sealed else {
        if clear_live {
            let _ = state.events_tx.send(HudEvent::TranscriptSessionChanged {
                kind: TranscriptSessionChangeKind::Sealed,
                active_session: None,
                sealed_session: None,
                live_segments: Some(Vec::new()),
                resume_markers_ms: Some(Vec::new()),
            });
        }
        return None;
    };

    let summary = detail.summary.clone();
    let _ = state.events_tx.send(HudEvent::TranscriptSessionChanged {
        kind: TranscriptSessionChangeKind::Sealed,
        active_session: None,
        sealed_session: Some(Box::new(summary.clone())),
        live_segments: if clear_live { Some(Vec::new()) } else { None },
        resume_markers_ms: if clear_live { Some(Vec::new()) } else { None },
    });
    Some(summary)
}

fn normalized_scope_label(label: Option<&str>) -> Option<String> {
    let s = label?.trim();
    if s.is_empty() {
        return None;
    }
    Some(
        s.split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase(),
    )
}

/// Selects a background media/meeting scope from visible windows.
///
/// When OS per-app audio output telemetry reports at least one actively playing app, restricts
/// attribution strictly to windows belonging to an audio-playing app — preventing silent idle
/// windows (e.g. a background `Zoom Workplace` launcher or paused YouTube tab) from hijacking an
/// active call or recording session. Falls back to visible-window scanning only when no active
/// audio-output app telemetry is available.
pub(crate) fn select_background_media_scope(
    snap: &ComputerActivitySnapshot,
) -> Option<MediaSourceScope> {
    let has_active_audio_output = snap.active_audio_apps.iter().any(|a| a.is_running_output);
    let passes: &[bool] = if has_active_audio_output {
        &[true]
    } else {
        &[false]
    };

    for &pass_audio_only in passes {
        for win in &snap.visible_windows {
            if win.window_title.trim().is_empty() {
                continue;
            }
            let is_audio_app = snap.active_audio_apps.iter().any(|a| {
                a.is_running_output
                    && (win.pid == Some(a.pid) || a.app_name.eq_ignore_ascii_case(&win.app_name))
            });
            if pass_audio_only && !is_audio_app {
                continue;
            }
            let fake_win = ActiveWindowInfo {
                app_name: win.app_name.clone(),
                bundle_id: win.bundle_id.clone(),
                window_title: win.window_title.clone(),
                pid: win.pid,
                ..ActiveWindowInfo::default()
            };
            if let Some(scope) = extract_media_source_scope(&fake_win) {
                return Some(scope);
            }
        }
    }

    None
}

/// Checks visible audio-playing windows when the focused window isn't a media app (e.g. you're
/// coding in VS Code while YouTube autoplays to the next video on another display).
/// Preserves URL-backed `youtube:<vid>` keys whenever the video title hasn't changed.
pub(crate) fn maybe_detect_background_media_scope(
    state: &AppState,
    snap: &ComputerActivitySnapshot,
) {
    if !state.call_mode_active.load(Ordering::Relaxed) && !state.sys_audio.is_active() {
        return;
    }

    if let Some(focused) = state.focused_window.read().as_ref() {
        if extract_media_source_scope(focused).is_some() {
            return;
        }
    }

    let Some(next_scope) = select_background_media_scope(snap) else {
        return;
    };

    let scope_changed = {
        let mut active = state.active_media_scope.write();
        if let Some(cur) = active.as_ref() {
            if cur.key == next_scope.key {
                false
            } else {
                let cur_lbl = normalized_scope_label(cur.label.as_deref());
                let next_lbl = normalized_scope_label(next_scope.label.as_deref());
                if cur_lbl.is_some() && cur_lbl == next_lbl {
                    false
                } else {
                    *active = Some(next_scope.clone());
                    true
                }
            }
        } else {
            *active = Some(next_scope.clone());
            true
        }
    };

    if scope_changed {
        state
            .call_diarizer
            .lock()
            .set_source_scope(Some(next_scope.key.clone()));
        tracing::info!(
            media_scope = %next_scope.key,
            media_label = next_scope.label.as_deref().unwrap_or(""),
            "Detected background video/media change from visible window"
        );
    }
}

/// Runs periodically from `spawn_computer_activity_watcher`:
/// 1. Background autoplay media-scope detection
/// 2. Meeting-ended lifecycle sealing (active -> inactive for >= 75s)
pub(crate) fn tick_session_lifecycle(
    state: &AppState,
    snap: &ComputerActivitySnapshot,
    meeting_active: bool,
    tracker: &mut SessionLifecycleTracker,
) {
    maybe_detect_background_media_scope(state, snap);

    let now = Instant::now();
    if meeting_active {
        tracker.was_meeting_active = true;
        tracker.meeting_inactive_since = None;
    } else if tracker.was_meeting_active {
        if tracker.meeting_inactive_since.is_none() {
            tracker.meeting_inactive_since = Some(now);
        }
        if let Some(since) = tracker.meeting_inactive_since {
            if now.duration_since(since) >= MEETING_ENDED_SEAL_DELAY {
                tracker.was_meeting_active = false;
                tracker.meeting_inactive_since = None;
                {
                    let mut scope = state.active_media_scope.write();
                    if scope
                        .as_ref()
                        .is_some_and(|s| s.key.starts_with("meeting:"))
                    {
                        *scope = None;
                    }
                }
                if let Some(active) = state.store.active_transcript_session() {
                    let idle_ms = (Utc::now().timestamp_millis() - active.summary.ended_at_ms).max(0);
                    if active.summary.source_kind == TranscriptSessionSourceKind::Meeting
                        && idle_ms >= MEETING_ENDED_MIN_SPEECH_IDLE_MS
                    {
                        let state_clone = state.clone();
                        tauri::async_runtime::spawn_blocking(move || {
                            let _ = seal_active_session_and_sync(
                                &state_clone,
                                TranscriptSessionCutoffReason::MeetingEnded,
                                false,
                            );
                        });
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shared_types::{ActiveAudioApp, VisibleWindowSummary};

    #[test]
    fn select_background_media_scope_never_lets_idle_zoom_hijack_active_browser_audio() {
        // Case 1: Idle Zoom Workplace is visible while Chrome is playing unrecognized audio.
        // Because OS audio telemetry knows Chrome is playing output, idle Zoom MUST NOT hijack.
        let snap_unrecognized = ComputerActivitySnapshot {
            visible_windows: vec![
                VisibleWindowSummary {
                    app_name: "zoom.us".into(),
                    bundle_id: Some("us.zoom.xos".into()),
                    window_title: "Zoom Workplace".into(),
                    pid: Some(100),
                },
                VisibleWindowSummary {
                    app_name: "Google Chrome".into(),
                    bundle_id: Some("com.google.Chrome".into()),
                    window_title: "Podcast Player - Google Chrome".into(),
                    pid: Some(200),
                },
            ],
            active_audio_apps: vec![ActiveAudioApp {
                pid: 200,
                app_name: "Google Chrome".into(),
                bundle_id: Some("com.google.Chrome".into()),
                is_running_input: false,
                is_running_output: true,
            }],
            ..Default::default()
        };
        assert!(
            select_background_media_scope(&snap_unrecognized).is_none(),
            "silent idle Zoom window must not hijack when Chrome is the active audio app"
        );

        // Case 2: Idle Zoom Workplace sits ahead of an active Chrome Messenger call.
        // Scope MUST resolve to the Messenger call (not Zoom).
        let snap_messenger = ComputerActivitySnapshot {
            visible_windows: vec![
                VisibleWindowSummary {
                    app_name: "zoom.us".into(),
                    bundle_id: Some("us.zoom.xos".into()),
                    window_title: "Zoom Workplace".into(),
                    pid: Some(100),
                },
                VisibleWindowSummary {
                    app_name: "Google Chrome".into(),
                    bundle_id: Some("com.google.Chrome".into()),
                    window_title: "Messenger call - Google Chrome - Alex".into(),
                    pid: Some(200),
                },
            ],
            active_audio_apps: vec![ActiveAudioApp {
                pid: 200,
                app_name: "Google Chrome".into(),
                bundle_id: Some("com.google.Chrome".into()),
                is_running_input: false,
                is_running_output: true,
            }],
            ..Default::default()
        };
        let scope = select_background_media_scope(&snap_messenger)
            .expect("audio-playing Messenger call should be selected");
        assert_eq!(scope.key, "meeting:messenger:messenger-call");
        assert_eq!(scope.label.as_deref(), Some("Messenger call"));
    }
}
