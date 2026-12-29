//! Screen capture, clipboard/paste helpers, context routing, and prompt dispatch.

use crate::*;

pub(crate) fn collect_now(
    state: &AppState,
    force_capture: bool,
) -> Result<(ContextSnapshot, Option<CapturedFrame>, bool)> {
    collect_now_with_options(
        state,
        force_capture,
        None,
        if force_capture { 2048 } else { 1440 },
        if force_capture { 90 } else { 76 },
    )
}

pub(crate) fn collect_now_with_options(
    state: &AppState,
    force_capture: bool,
    enable_ocr_override: Option<bool>,
    max_dimension: u32,
    jpeg_quality: u8,
) -> Result<(ContextSnapshot, Option<CapturedFrame>, bool)> {
    let trigger = if force_capture {
        context_engine::CaptureTrigger::manual()
    } else {
        context_engine::CaptureTrigger::poll()
    };
    collect_now_with_trigger(
        state,
        force_capture,
        enable_ocr_override,
        max_dimension,
        jpeg_quality,
        &trigger,
    )
}

pub(crate) fn collect_now_with_trigger(
    state: &AppState,
    force_capture: bool,
    enable_ocr_override: Option<bool>,
    max_dimension: u32,
    jpeg_quality: u8,
    trigger: &context_engine::CaptureTrigger,
) -> Result<(ContextSnapshot, Option<CapturedFrame>, bool)> {
    let (privacy, settings_enable_ocr) = {
        let s = state.settings.read();
        (s.privacy.clone(), s.enable_ocr)
    };
    let enable_ocr = enable_ocr_override.unwrap_or(settings_enable_ocr) && settings_enable_ocr;
    let inspector = DefaultWindowInspector;
    let capturer = DefaultScreenCapturer {
        max_dimension,
        jpeg_quality,
        snapshot_dir: state.store.frames_dir().to_path_buf(),
        // Bounded disk eviction is managed by ContextStore::prune_tiered() so pinned sessions survive.
        max_saved_files: usize::MAX,
    };
    let ocr = DefaultOcrEngine;
    let detector = ChangeDetector::default();
    let res = context_engine::collect_context_snapshot_with_trigger(
        &inspector,
        &capturer,
        &ocr,
        &privacy,
        &state.store,
        &detector,
        enable_ocr,
        force_capture,
        trigger,
    )?;
    if res.perf_tick.total_ms >= context_engine::SLOW_TICK_THRESHOLD_MS {
        tracing::warn!(
            force_capture,
            outcome = %res.perf_tick.outcome,
            app = %res.perf_tick.app_name,
            total_ms = res.perf_tick.total_ms,
            inspect_ms = res.perf_tick.inspect_ms,
            exclude_windows_ms = res.perf_tick.exclude_windows_ms,
            capture_ms = res.perf_tick.capture_ms,
            ocr_ms = res.perf_tick.ocr_ms,
            redact_ms = res.perf_tick.redact_ms,
            store_ms = res.perf_tick.store_ms,
            "Slow context capture tick"
        );
    }
    if res.changed {
        let _ = state
            .events_tx
            .send(HudEvent::ContextChanged(Box::new(res.snapshot.clone())));
        // Throttle periodic SQLite aggregate status scans to at most once every 5s during
        // background capture ticks (always emit immediately on explicit force captures).
        static LAST_DASHCAM_STATUS_EMIT_MS: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let prev_ms = LAST_DASHCAM_STATUS_EMIT_MS.load(std::sync::atomic::Ordering::Relaxed);
        if force_capture || now_ms.saturating_sub(prev_ms) >= 5_000 {
            LAST_DASHCAM_STATUS_EMIT_MS.store(now_ms, std::sync::atomic::Ordering::Relaxed);
            let _ = crate::dashcam::emit_dashcam_status(state);
        }
    }
    Ok((res.snapshot, res.frame, res.changed))
}

pub(crate) async fn copy_text_to_clipboard(text: &str) -> Result<()> {
    copy_text_to_clipboard_inner(text, false).await
}

async fn copy_text_to_clipboard_inner(text: &str, transient: bool) -> Result<()> {
    {
        let owned = text.to_string();
        let copied_native = tokio::task::spawn_blocking(move || {
            if transient {
                perception::copy_text_to_clipboard_transient_native(&owned)
            } else {
                perception::copy_text_to_clipboard_native(&owned)
            }
        })
        .await
        .unwrap_or(false);
        if copied_native {
            return Ok(());
        }
    }

    use std::process::Stdio;
    use tokio::io::AsyncWriteExt;

    #[cfg(target_os = "macos")]
    let mut cmd = tokio::process::Command::new("pbcopy");

    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = tokio::process::Command::new("clip");
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        c
    };

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let mut cmd = {
        let use_wayland = std::env::var_os("WAYLAND_DISPLAY")
            .map(|v| !v.is_empty())
            .unwrap_or(false);
        if use_wayland {
            tokio::process::Command::new("wl-copy")
        } else {
            let mut c = tokio::process::Command::new("xclip");
            c.args(["-selection", "clipboard"]);
            c
        }
    };

    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;

    let payload = text.as_bytes();
    let status = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(payload).await?;
            stdin.shutdown().await?;
        }
        child.wait().await
    })
    .await
    .map_err(|_| anyhow::anyhow!("clipboard helper timed out"))??;

    if !status.success() {
        return Err(anyhow::anyhow!("clipboard helper exited with {status}"));
    }
    Ok(())
}

pub(crate) async fn copy_and_paste_into_focused_app(
    text: &str,
    target_pid: Option<u32>,
    press_enter: bool,
) -> Result<bool> {
    copy_text_to_clipboard_inner(text, true).await?;
    let pasted = tokio::task::spawn_blocking(move || {
        paste_into_focused_app(target_pid, press_enter)
    })
    .await
    .unwrap_or(false);
    Ok(pasted)
}

pub(crate) fn spawn_route_prompt(
    state: AppState,
    user_prompt: Option<String>,
    preset_override: Option<String>,
    target_override: Option<AgentTargetKind>,
    card_title_override: Option<String>,
    source_label: String,
) {
    spawn_route_prompt_with_capture(
        state,
        user_prompt,
        preset_override,
        target_override,
        card_title_override,
        source_label,
        None,
        Vec::new(),
        None,
    );
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AgentBriefSummary {
    pub(crate) brief: String,
    pub(crate) decision: ContextDecision,
    pub(crate) screenshot_path: Option<String>,
}

pub(crate) fn agent_target_dedup_key(target: &AgentTargetConfig) -> String {
    match target.kind {
        AgentTargetKind::OrcaTerminal => format!(
            "orca:{}",
            target.orca_terminal_handle.as_deref().unwrap_or("default")
        ),
        AgentTargetKind::TmuxPane => {
            format!("tmux:{}", target.tmux_target.as_deref().unwrap_or("default"))
        }
        AgentTargetKind::ActiveTerminal => format!(
            "term:{}",
            target.terminal_app_name.as_deref().unwrap_or("default")
        ),
        AgentTargetKind::ManagedAntigravity => format!(
            "agy:{}",
            target.antigravity_project_id.as_deref().unwrap_or("default")
        ),
        _ => "clipboard".to_string(),
    }
}

pub(crate) fn build_context_route_input(
    state: &AppState,
    prompt: &str,
    flagged_count: usize,
    target_key: &str,
    user_override: Option<ContextOverride>,
) -> ContextRouteInput {
    let now_ms = state.app_boot_instant.elapsed().as_millis() as u64;
    let settings = state.settings.read().clone();
    let route = crate::tools::compute_tool_route_state(state);
    let hud_mode = if route.dictate_ready
        && settings.active_target.kind == AgentTargetKind::FocusedAppPaste
    {
        "input".to_string()
    } else if route.scenario == context_engine::HudScenario::Meeting {
        "call".to_string()
    } else {
        "ask".to_string()
    };
    let focused_window = state.focused_window.read().clone();
    let recent_windows = state.recent_windows.lock().list();
    let recent_transcripts = state.store.recent_transcripts(3);
    let has_transcripts = !recent_transcripts.is_empty();
    let transcript_tail = recent_transcripts
        .first()
        .map(|t| t.text.clone());
    let last_sent = state.sent_context_tracker.lock().get(target_key).cloned();
    let latest_snap = state.store.latest_snapshot();
    let screen_changed_since_last_send = match (last_sent.as_ref(), latest_snap.as_ref()) {
        (Some(prev), Some(snap)) => {
            let cur_key = window_context_key(&snap.window);
            if cur_key != prev.window_key {
                true
            } else {
                match (prev.image_hash, snap.image_hash) {
                    (Some(a), Some(b)) => (a ^ b).count_ones() >= 5,
                    _ => true,
                }
            }
        }
        _ => true,
    };

    let open_agent_sessions = settings
        .active_target
        .orca_terminal_label
        .clone()
        .into_iter()
        .collect();

    ContextRouteInput {
        prompt: prompt.to_string(),
        hud_mode,
        focused_window,
        recent_windows,
        now_ms,
        flagged_count,
        has_transcripts,
        transcript_tail,
        open_agent_sessions,
        last_sent,
        screen_changed_since_last_send,
        user_override,
    }
}

pub(crate) async fn resolve_local_context_decision(
    state: &AppState,
    prompt: &str,
    flagged_count: usize,
    target_key: &str,
    user_override: Option<ContextOverride>,
) -> ContextDecision {
    let input = build_context_route_input(state, prompt, flagged_count, target_key, user_override);
    let local = route_context_local(&input);
    if !local.ambiguous {
        return local;
    }
    let watcher = state.settings.read().watcher_model.clone();
    if watcher.provider == shared_types::ProviderKind::Ollama {
        return refine_decision_with_ollama(
            watcher.base_url.as_deref(),
            &watcher.model,
            &input,
            &local,
            350,
        )
        .await;
    }
    local
}

pub(crate) async fn assemble_routed_agent_brief(
    state: &AppState,
    prompt: &str,
    flagged_excerpts: &[String],
    target_key: &str,
    decision: &ContextDecision,
    include_screenshot_setting: bool,
    fallback_snapshot: Option<&ContextSnapshot>,
) -> (String, Option<String>, Option<shared_types::ActiveWindowInfo>) {
    let privacy = state.settings.read().privacy.clone();
    let cached_redacted = state.focused_window_redaction.read().is_some();
    let cached_focused_pid = state.focused_window.read().as_ref().and_then(|w| w.pid);

    let mut chosen_win: Option<shared_types::ActiveWindowInfo> = match &decision.window {
        ContextWindowChoice::None => None,
        ContextWindowChoice::Hud => Some(shared_types::ActiveWindowInfo {
            app_name: shared_types::brand::APP_NAME.to_string(),
            window_title: if state.settings.read().active_target.kind == AgentTargetKind::FocusedAppPaste {
                "Input Mode".to_string()
            } else if state.call_mode_active.load(Ordering::Relaxed)
                && crate::tools::compute_tool_route_state(state).scenario
                    == context_engine::HudScenario::Meeting
            {
                "Record Mode".to_string()
            } else {
                "Ask Mode".to_string()
            },
            pid: Some(std::process::id()),
            ..Default::default()
        }),
        ContextWindowChoice::Focused => state
            .focused_window
            .read()
            .clone()
            .or_else(|| fallback_snapshot.map(|s| s.window.clone())),
        ContextWindowChoice::Recent { window_id } => state
            .recent_windows
            .lock()
            .find_by_id(window_id)
            .map(|e| e.window.clone())
            .or_else(|| state.focused_window.read().clone()),
    };

    let mut target_redacted = match &decision.window {
        ContextWindowChoice::None | ContextWindowChoice::Hud => false,
        ContextWindowChoice::Focused => {
            cached_redacted
                || fallback_snapshot.is_some_and(|s| s.redacted)
                || chosen_win
                    .as_ref()
                    .is_some_and(|w| context_engine::PrivacyGuard::check(w, &privacy).is_some())
        }
        ContextWindowChoice::Recent { .. } => chosen_win.as_ref().is_some_and(|w| {
            context_engine::PrivacyGuard::check(w, &privacy).is_some()
                || (cached_redacted && w.pid.is_some() && w.pid == cached_focused_pid)
        }),
    };
    let scrub_chosen_win = |win: &mut Option<shared_types::ActiveWindowInfo>| {
        if let Some(ref mut w) = win {
            w.window_title.clear();
            w.url = None;
            w.context_label = None;
            w.context_key = None;
            w.focused_element_role = None;
            w.focused_element_label = None;
            w.active_child_process = None;
        }
    };
    if target_redacted {
        scrub_chosen_win(&mut chosen_win);
    }

    let want_screenshot = decision.attach_screenshot && include_screenshot_setting && !target_redacted;
    let mut screenshot_path: Option<String> = None;
    let mut captured_hash: Option<u64> = None;

    enum BriefCaptureOutcome {
        Captured(perception::CapturedFrame),
        PrivacyBlocked,
        Failed,
    }

    if want_screenshot {
        if let Some(target_win) = chosen_win.clone() {
            let is_hud = matches!(decision.window, ContextWindowChoice::Hud);
            let is_recent = matches!(decision.window, ContextWindowChoice::Recent { .. });
            let privacy_for_cap = privacy.clone();
            let cap_outcome = tokio::task::spawn_blocking(move || {
                if !is_hud && !is_recent {
                    if perception::is_secure_event_input_enabled() {
                        return BriefCaptureOutcome::PrivacyBlocked;
                    }
                    let need_url = privacy_needs_browser_metadata(&privacy_for_cap);
                    let live_win = inspect_focused_window_for_privacy(need_url);
                    if context_engine::PrivacyGuard::check(&live_win, &privacy_for_cap).is_some() {
                        return BriefCaptureOutcome::PrivacyBlocked;
                    }
                }
                let capturer = DefaultScreenCapturer::default();
                let pid = target_win.pid;
                let app = Some(target_win.app_name.as_str());
                let title = Some(target_win.window_title.as_str());
                let mut blocked_by_guard = false;
                let guarded_res = capturer.capture_target_window_guarded(
                    pid,
                    app,
                    title,
                    |live_app, live_title| {
                        if is_hud {
                            return true;
                        }
                        let mut live_meta = target_win.clone();
                        if !live_app.trim().is_empty() {
                            live_meta.app_name = live_app.to_string();
                        }
                        live_meta.window_title = live_title.to_string();
                        if context_engine::PrivacyGuard::check(&live_meta, &privacy_for_cap)
                            .is_some()
                        {
                            blocked_by_guard = true;
                            return false;
                        }
                        // For background recent browser windows, we cannot query live tab URL or
                        // private-browsing flag; if URL blocking or pause-on-incognito is enabled
                        // and the window title drifted, fail closed.
                        if is_recent
                            && crate::settings_io::privacy_needs_browser_metadata(&privacy_for_cap)
                            && !target_win.window_title.trim().is_empty()
                            && live_title.trim() != target_win.window_title.trim()
                        {
                            blocked_by_guard = true;
                            return false;
                        }
                        true
                    },
                );
                if blocked_by_guard {
                    return BriefCaptureOutcome::PrivacyBlocked;
                }
                match guarded_res {
                    Ok(Some(frame)) => BriefCaptureOutcome::Captured(frame),
                    Ok(None) => BriefCaptureOutcome::PrivacyBlocked,
                    Err(_) => {
                        if is_hud || is_recent {
                            BriefCaptureOutcome::Failed
                        } else {
                            let excluded = context_engine::find_excluded_visible_windows(
                                Some(&target_win),
                                &privacy_for_cap,
                            );
                            match perception::ScreenCapturer::capture_active_with_exclusions(
                                &capturer,
                                Some(&target_win),
                                &excluded,
                            ) {
                                Ok(frame) => BriefCaptureOutcome::Captured(frame),
                                Err(_) => BriefCaptureOutcome::Failed,
                            }
                        }
                    }
                }
            })
            .await
            .unwrap_or(BriefCaptureOutcome::Failed);

            match cap_outcome {
                BriefCaptureOutcome::Captured(frame) => {
                    screenshot_path = frame.saved_path;
                    captured_hash = Some(frame.image_hash);
                }
                BriefCaptureOutcome::PrivacyBlocked => {
                    target_redacted = true;
                    scrub_chosen_win(&mut chosen_win);
                }
                BriefCaptureOutcome::Failed => {}
            }
        }
        if !target_redacted
            && screenshot_path.is_none()
            && !fallback_snapshot.is_some_and(|s| s.redacted)
        {
            screenshot_path = fallback_snapshot.and_then(|s| s.screenshot_path.clone());
            captured_hash = captured_hash.or_else(|| fallback_snapshot.and_then(|s| s.image_hash));
        }
    }

    let transcript_block = match decision.transcript {
        TranscriptAttachment::None | TranscriptAttachment::Flagged => None,
        TranscriptAttachment::Recent => {
            let mut segs = state.store.recent_transcripts(16);
            segs.reverse();
            let txt = format_transcript_for_prompt(&segs, 3_500);
            (!txt.is_empty()).then_some(txt)
        }
        TranscriptAttachment::Full => {
            let mut segs = state.store.recent_transcripts(120);
            segs.reverse();
            let txt = format_transcript_for_prompt(&segs, 16_000);
            (!txt.is_empty()).then_some(txt)
        }
    };

    let flags_slice: &[String] = match decision.transcript {
        TranscriptAttachment::Flagged | TranscriptAttachment::Full | TranscriptAttachment::Recent
            if !flagged_excerpts.is_empty() =>
        {
            flagged_excerpts
        }
        _ => &[],
    };

    let json_path = state.store.latest_json_path();
    let brief = format_agent_brief(
        prompt,
        &AgentBriefOptions {
            app_name: chosen_win.as_ref().map(|w| w.app_name.as_str()),
            window_title: chosen_win.as_ref().map(|w| w.window_title.as_str()),
            url: chosen_win.as_ref().and_then(|w| w.url.as_deref()),
            context_label: chosen_win.as_ref().and_then(|w| w.context_label.as_deref()),
            screenshot_path: screenshot_path.as_deref(),
            context_json_path: decision.attach_context_json.then_some(json_path.as_path()),
            flagged_excerpts: flags_slice,
            transcript_block: transcript_block.as_deref(),
            include_page_header: decision.attach_page_header,
        },
    );

    if let Some(win) = chosen_win.as_ref() {
        let win_key = if matches!(decision.window, ContextWindowChoice::Hud) {
            shared_types::brand::SELF_WINDOW_KEY.to_string()
        } else {
            window_context_key(win)
        };
        let now_ms = state.app_boot_instant.elapsed().as_millis() as u64;
        state.sent_context_tracker.lock().record(
            target_key,
            SentContextRecord {
                window_key: win_key,
                sent_at_ms: now_ms,
                image_hash: captured_hash,
                had_screenshot: screenshot_path.is_some(),
            },
        );
    }

    (brief, screenshot_path, chosen_win)
}

pub(crate) fn format_auto_context_subtitle_badge(
    decision: &ContextDecision,
    screenshot_path: Option<&str>,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(label) = decision.window_label.as_deref() {
        parts.push(label.to_string());
    }
    if screenshot_path.is_some() {
        parts.push("Snap".to_string());
    }
    if decision.transcript == TranscriptAttachment::Flagged {
        parts.push("Flagged".to_string());
    } else if matches!(
        decision.transcript,
        TranscriptAttachment::Recent | TranscriptAttachment::Full
    ) {
        parts.push("Transcript".to_string());
    }
    if parts.is_empty() {
        "Context".to_string()
    } else {
        parts.join(" · ")
    }
}

pub(crate) fn is_manual_context_already_attached_for_session(
    manual_session_gen: u64,
    session_gen: Option<u64>,
) -> bool {
    session_gen.is_some_and(|g| g != 0 && manual_session_gen == g)
}

/// Evaluates our 100% local progressive context router for Input mode (`⌥1` live dictation / paste).
/// Returns `Some((trailer, decision, screenshot_path))` ONLY when:
/// 1. `settings.input_context_mode` allows this focused app (`CodingApps` = IDEs/terminals/AI web apps, `Always` = any app, `Off` = disabled), AND
/// 2. Context was not already manually attached (`⌥S`) for this exact voice session, AND
/// 3. The dictated text actually warrants context (HUD self-reference, recent window match, visual/UI cues, or explicit transcript reference).
pub(crate) async fn maybe_build_input_context_trailer(
    state: &AppState,
    target_win: &shared_types::ActiveWindowInfo,
    dictated_text: &str,
    session_gen: Option<u64>,
) -> Option<(String, ContextDecision, Option<String>)> {
    let mode = state.settings.read().input_context_mode;
    match mode {
        InputContextMode::Off => return None,
        InputContextMode::CodingApps => {
            if !is_coding_agent_input_window(target_win) {
                return None;
            }
        }
        InputContextMode::Always => {}
    }

    let trimmed = dictated_text.trim();
    if trimmed.is_empty() {
        return None;
    }

    if is_manual_context_already_attached_for_session(
        state.manual_context_session_gen.load(Ordering::SeqCst),
        session_gen,
    ) {
        return None;
    }

    let dedup_key = format!("input:{}", window_context_key(target_win));
    let mut decision =
        resolve_local_context_decision(state, trimmed, 0, &dedup_key, None).await;

    let wants_anything = decision.attach_page_header
        || decision.attach_screenshot
        || decision.transcript != TranscriptAttachment::None;
    if !wants_anything {
        return None;
    }

    // Keep inline Input trailers crisp and low-noise: omit the `Details: .../latest.json` pointer
    // so the pasted prompt carries only App/URL/Screenshot (plus optional transcript excerpts).
    decision.attach_context_json = false;

    let (trailer_raw, screenshot_path, _) = assemble_routed_agent_brief(
        state,
        "",
        &[],
        &dedup_key,
        &decision,
        true,
        None,
    )
    .await;

    let trailer = trailer_raw.trim().to_string();
    if trailer.is_empty() {
        return None;
    }

    Some((trailer, decision, screenshot_path))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_route_prompt_with_capture(
    state: AppState,
    user_prompt: Option<String>,
    preset_override: Option<String>,
    target_override: Option<AgentTargetKind>,
    card_title_override: Option<String>,
    source_label: String,
    prefetched_capture: Option<(ContextSnapshot, Option<CapturedFrame>)>,
    flagged_excerpts: Vec<String>,
    context_override: Option<ContextOverride>,
) {
    // Abort any previous in-flight streaming request cleanly and clear any stale streaming card.
    // Hold `task_slot.lock()` across take+abort+spawn+store so concurrent callers cannot leak a task.
    let task_slot = state.active_stream_task.clone();
    let mut slot_guard = task_slot.lock();
    if let Some(prev) = slot_guard.take() {
        prev.abort();
    }
    state.stop_tts_playback();
    state.finish_streaming_feed_cards();

    let handle = tauri::async_runtime::spawn(async move {
        let settings = state.settings.read().clone();
        let in_call = state.call_mode_active.load(Ordering::Relaxed);
        let has_call_transcript = !state.store.recent_transcripts(1).is_empty()
            || !flagged_excerpts.is_empty();
        let is_voice_dictation = source_label == "voice";
        let explicit_prompt = user_prompt
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let mut target_cfg: AgentTargetConfig = settings.active_target.clone();
        if let Some(override_kind) = target_override {
            target_cfg.kind = override_kind;
        } else if is_voice_dictation
            && matches!(
                target_cfg.kind,
                AgentTargetKind::DirectVlm | AgentTargetKind::FocusedAppPaste
            )
        {
            // Per-app voice routing: Type directly into coding/selected apps, or Ask HUD with
            // automatic screenshot + URL + OCR page context when browsing (e.g. Chrome).
            target_cfg.kind = if should_voice_dictate_to_focused_app(&state) {
                AgentTargetKind::FocusedAppPaste
            } else {
                AgentTargetKind::DirectVlm
            };
        } else if !is_voice_dictation
            && matches!(
                target_cfg.kind,
                AgentTargetKind::FocusedAppPaste | AgentTargetKind::FocusedAppAiDraft
            )
        {
            // Typed HUD PromptBar questions / Ask Screen hotkey always answer inside the HUD
            // rather than pasting the user's own question into the focused app.
            target_cfg.kind = AgentTargetKind::DirectVlm;
        }

        let is_record_qa = should_use_record_qa_prompt(
            &target_cfg.kind,
            in_call,
            has_call_transcript,
            preset_override.as_deref(),
            explicit_prompt.is_some(),
        );
        let effective_preset = preset_override
            .as_deref()
            .or(if is_record_qa { Some("call-copilot") } else { None });
        let (preset_name, preset_system_prompt, default_prompt) =
            resolve_preset(&settings, effective_preset);
        let system_prompt = if is_record_qa {
            "You are a sharp, accurate assistant analyzing a live audio recording transcript (and optional visible screen context) inside a floating desktop HUD. Answer the user's question directly and concisely using the recording transcript. Pay special attention to any [Flagged Moments / Phrases by User] when relevant. Reference speakers (Them / You) or exact quotes when helpful. Format in clean, scannable markdown and never fabricate details not present in the transcript or screen.".to_string()
        } else {
            preset_system_prompt
        };
        let prompt_text = explicit_prompt.clone().unwrap_or(default_prompt);

        let resolved_preset_id = effective_preset.unwrap_or(&settings.active_preset_id);
        let card_title = card_title_override.unwrap_or_else(|| match target_cfg.kind {
            AgentTargetKind::DirectVlm if is_record_qa => {
                format!("Record · Q&A ({})", settings.primary_model.model)
            }
            AgentTargetKind::DirectVlm => {
                if resolved_preset_id == "general"
                    || (preset_override.is_none() && resolved_preset_id == "debugger")
                    || preset_name == "HUD Assistant"
                {
                    format!("Ask HUD · {}", settings.primary_model.model)
                } else {
                    format!("{preset_name} · {}", settings.primary_model.model)
                }
            }
            AgentTargetKind::FocusedAppPaste => "Dictated to App".to_string(),
            AgentTargetKind::FocusedAppAiDraft => {
                format!("AI Draft → Input · {}", settings.primary_model.model)
            }
            AgentTargetKind::OrcaTerminal => "Sent to Live Orca Agent".to_string(),
            AgentTargetKind::TmuxPane => "Sent to tmux Agent".to_string(),
            AgentTargetKind::ActiveTerminal => "Sent to Terminal Agent".to_string(),
            AgentTargetKind::ManagedAntigravity => "Managed Antigravity Agent".to_string(),
        });

        // Conservative automatic unified Ask/Act router:
        // - Explicit slash commands ("/click ...", "/find ...", "/scroll ...") always route to Act.
        // - Explicit imperative verbs ("click Submit", "scroll down") probe the screen and fall
        //   back to normal Ask if no confident target exists.
        // - Bare 2-4 word control labels ("toggle sidebar") route ONLY on a verbatim live AX
        //   match against an enabled clickable control (risky/ambiguous controls show a 1-click
        //   Preview card instead of auto-clicking).
        if target_cfg.kind == AgentTargetKind::DirectVlm && preset_override.is_none() {
            if let Some(raw_cmd) = explicit_prompt.as_deref() {
                if crate::fast_action::try_auto_route_fast_action(&state, raw_cmd).await {
                    return;
                }
            }
        }

        // Fast-path: pure speech-to-text / direct text paste into the focused app.
        // Skips screenshot capture, Vision OCR, AX text extraction, and LLM calls completely.
        if target_cfg.kind == AgentTargetKind::FocusedAppPaste {
            let Some(raw_text) = explicit_prompt else {
                state.upsert_card(HudCard::new(
                    card_title,
                    None,
                    "Hold **⌥Space** and speak (or type text below) to paste into your focused input.".to_string(),
                    source_label,
                    HudCardStatus::Info,
                ));
                return;
            };
            let payload = format_focused_paste_payload(&raw_text);
            let card = state.upsert_card(HudCard::new(
                card_title,
                None,
                String::new(),
                source_label,
                HudCardStatus::Streaming,
            ));
            let card_id = card.id.clone();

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
            let raw_target_win = resolve_external_target_window(
                live_win.clone(),
                cached_focused,
                &recent_windows,
                std::process::id(),
            )
            .unwrap_or(live_win);
            let privacy_block =
                check_target_window_privacy_blocked(&state, Some(&raw_target_win));
            let (target_win, _) = scrub_window_if_redacted(raw_target_win, &settings.privacy);
            state.set_card_metadata(
                &card_id,
                build_card_context_metadata(
                    &target_win,
                    Some(&target_cfg),
                    Some(&settings.primary_model.model),
                    None,
                ),
            );
            if let Some(reason) = privacy_block {
                state.finish_card_with_details(
                    &card_id,
                    HudCardStatus::Info,
                    Some(format!(
                        "Paste blocked while a protected window is active: {reason}"
                    )),
                    Some("Paused for privacy".to_string()),
                    None,
                    false,
                );
                return;
            }
            let app_name = if target_win.app_name.trim().is_empty() {
                "focused app".to_string()
            } else {
                target_win.app_name.clone()
            };

            let mut final_payload = payload.clone();
            let mut pasted_subtitle = format!("Pasted into {app_name}");
            let cur_session_gen = state.voice_session_gen.load(Ordering::SeqCst);
            if let Some((trailer, decision, screenshot_path)) =
                maybe_build_input_context_trailer(&state, &target_win, &payload, Some(cur_session_gen))
                    .await
            {
                if trailer.contains('\n') {
                    final_payload = format!("{payload}\n\n{trailer}");
                } else {
                    final_payload = format!("{payload} {trailer}");
                }
                let badge = format_auto_context_subtitle_badge(
                    &decision,
                    screenshot_path.as_deref(),
                );
                pasted_subtitle = format!("Pasted into {app_name} · +{badge}");
            }

            // Paste clean text into the input box without auto-pressing Enter so the user
            // can review, keep dictating, or submit when ready.
            match copy_and_paste_into_focused_app(&final_payload, target_win.pid, false).await {
                Ok(true) => {
                    state.finish_card_with_details(
                        &card_id,
                        HudCardStatus::Done,
                        Some(final_payload),
                        Some(pasted_subtitle),
                        None,
                        false,
                    );
                }
                Ok(false) => {
                    state.finish_card_with_details(
                        &card_id,
                        HudCardStatus::Info,
                        Some(final_payload),
                        Some(format!(
                            "Copied to clipboard — press {PASTE_SHORTCUT_LABEL} in {app_name} ({AUTO_PASTE_FALLBACK_HINT})"
                        )),
                        None,
                        false,
                    );
                }
                Err(err) => {
                    state.finish_card(
                        &card_id,
                        HudCardStatus::Error,
                        Some(format!("**Paste Error:** {err}")),
                    );
                }
            }
            return;
        }

        let card_source = if in_call && !source_label.starts_with("call:") {
            format!("call:{source_label}")
        } else {
            source_label
        };
        let card = state.upsert_card(HudCard::new(
            card_title,
            Some(prompt_text.clone()),
            String::new(),
            card_source,
            HudCardStatus::Streaming,
        ));
        let card_id = card.id.clone();

        let is_coding_agent_target = matches!(
            target_cfg.kind,
            AgentTargetKind::OrcaTerminal
                | AgentTargetKind::TmuxPane
                | AgentTargetKind::ActiveTerminal
                | AgentTargetKind::ManagedAntigravity
        );

        // Fast progressive path for coding agents: run our 100% local context router first so
        // self-contained prompts skip display capture + OCR completely, and visual/HUD/recent-window
        // prompts capture ONLY the exact target window and send a slim ~50-token pointer-first brief.
        if is_coding_agent_target {
            let dedup_key = agent_target_dedup_key(&target_cfg);
            let decision = resolve_local_context_decision(
                &state,
                &prompt_text,
                flagged_excerpts.len(),
                &dedup_key,
                context_override,
            )
            .await;

            let fallback_snap = prefetched_capture.map(|(s, _)| s);
            let (formatted, screenshot_path, chosen_win) = assemble_routed_agent_brief(
                &state,
                &prompt_text,
                &flagged_excerpts,
                &dedup_key,
                &decision,
                target_cfg.include_screenshot_path,
                fallback_snap.as_ref(),
            )
            .await;

            if let Some(win) = chosen_win.as_ref() {
                state.set_card_metadata(
                    &card_id,
                    build_card_context_metadata(
                        win,
                        Some(&target_cfg),
                        Some(&settings.primary_model.model),
                        if in_call { Some("call") } else { None },
                    ),
                );
            }

            match dispatch_to_adapter(&target_cfg, &formatted).await {
                Ok(summary) => {
                    if target_cfg.kind == AgentTargetKind::ManagedAntigravity {
                        state.finish_card(&card_id, HudCardStatus::Done, Some(summary));
                    } else {
                        let ctx_note = decision
                            .window_label
                            .as_deref()
                            .map(|lbl| {
                                if screenshot_path.is_some() {
                                    format!("**Context:** {lbl} + window screenshot")
                                } else {
                                    format!("**Context:** {lbl} (header only)")
                                }
                            })
                            .unwrap_or_else(|| "**Context:** text only".to_string());
                        let md = format!(
                            "{summary}\n\n> **Prompt:** {prompt_text}\n\n{ctx_note} · *{}*",
                            decision.reason
                        );
                        state.finish_card(&card_id, HudCardStatus::Done, Some(md));
                    }
                }
                Err(err) => state.finish_card(
                    &card_id,
                    HudCardStatus::Error,
                    Some(format!("**Session Bridge Error:** {err}")),
                ),
            }
            return;
        }

        // Reuse prefetched capture from the watcher loop (or a matching speculative local Ask
        // prewarm snapshot) when available to avoid redundant screenshot + AX + Vision OCR and
        // guarantee a byte-exact GPU prefix cache hit; otherwise capture fresh now.
        let use_local_embedded_early = if target_cfg.kind == AgentTargetKind::DirectVlm {
            let api_key = state
                .secrets
                .get_for_provider(&settings.primary_model.provider);
            should_use_embedded_local_for_settings(&settings, api_key.as_deref())
        } else {
            false
        };
        let effective_prefetched = if prefetched_capture.is_some() {
            prefetched_capture
        } else if use_local_embedded_early && !in_call {
            let cur_win = state.focused_window.read().clone();
            let mut guard = state.pending_ask_prewarm.lock();
            if let Some(snap) =
                select_reusable_ask_prewarm(guard.as_ref(), cur_win.as_ref(), std::time::Instant::now())
            {
                Some((snap, None))
            } else {
                // Window switched or snapshot expired: discard stale prewarm entry.
                *guard = None;
                None
            }
        } else {
            None
        };
        let cap_res = if let Some((snap, frame)) = effective_prefetched {
            Ok(Ok((snap, frame, true)))
        } else {
            let state_for_cap = state.clone();
            tokio::task::spawn_blocking(move || collect_now(&state_for_cap, true)).await
        };

        let (snapshot, frame) = match cap_res {
            Ok(Ok((mut snap, mut frame, _))) => {
                if snap.redacted && !in_call {
                    state.finish_card(
                        &card_id,
                        HudCardStatus::Info,
                        Some(format!(
                            "Capture paused by Privacy Guard: {}",
                            snap.redaction_reason
                                .unwrap_or_else(|| "blocked window".to_string())
                        )),
                    );
                    return;
                }
                if snap.redacted && in_call {
                    // In Call Mode, still answer from the live call transcript while omitting redacted screen data.
                    snap.combined_text.clear();
                    frame = None;
                }
                (snap, frame)
            }
            Ok(Err(err)) => {
                state.finish_card(
                    &card_id,
                    HudCardStatus::Error,
                    Some(format!("Screen capture failed: {err}")),
                );
                return;
            }
            Err(err) => {
                state.finish_card(
                    &card_id,
                    HudCardStatus::Error,
                    Some(format!("Capture worker error: {err}")),
                );
                return;
            }
        };

        let mut enriched_win = snapshot.window.clone();
        if enriched_win.context_key.is_none() || enriched_win.context_label.is_none() {
            if let Some(cached) = state.focused_window.read().clone() {
                if cached.pid == enriched_win.pid && cached.app_name == enriched_win.app_name {
                    if enriched_win.context_label.is_none() {
                        enriched_win.context_label = cached.context_label;
                    }
                    if enriched_win.context_key.is_none() {
                        enriched_win.context_key = cached.context_key;
                    }
                }
            }
            if enriched_win.context_key.is_none() {
                enriched_win.context_key = Some(window_context_key(&enriched_win));
            }
            if enriched_win.context_label.is_none() {
                let lbl = window_display_label(&enriched_win);
                if !lbl.trim().is_empty() && lbl.trim() != enriched_win.app_name.trim() {
                    enriched_win.context_label = Some(lbl);
                }
            }
        }

        state.set_card_metadata(
            &card_id,
            build_card_context_metadata(
                &enriched_win,
                Some(&target_cfg),
                Some(&settings.primary_model.model),
                if in_call { Some("call") } else { None },
            ),
        );

        match target_cfg.kind {
            AgentTargetKind::DirectVlm => {
                let api_key = state
                    .secrets
                    .get_for_provider(&settings.primary_model.provider);
                let wants_local_embedded = should_use_embedded_local_fallback(
                    &settings.primary_model.provider,
                    api_key.as_deref(),
                );
                if wants_local_embedded && !settings.local_chatbot_enabled {
                    state.finish_card(
                        &card_id,
                        HudCardStatus::Info,
                        Some(LOCAL_CHATBOT_DISABLED_MESSAGE.to_string()),
                    );
                    return;
                }
                let use_local_embedded = wants_local_embedded && settings.local_chatbot_enabled;

                // Run local Dashcam memory retrieval (work episodes, Tier-1 RAM UI moments,
                // SQLite FTS5 & timeline) and (only for vision-capable models) screenshot
                // base64 encoding concurrently on blocking threads so Tokio async workers
                // stay unblocked. Text-only local embedded models skip base64 encoding
                // entirely and omit the "screenshot attached" system prompt claim.
                let store_for_fts = state.store.clone();
                let prompt_for_fts = prompt_text.clone();
                let fts_fut = tokio::task::spawn_blocking(move || {
                    retrieve_dashcam_context(&store_for_fts, &prompt_for_fts, 2800)
                });
                let img_fut = async move {
                    if !use_local_embedded {
                        if let Some(f) = frame {
                            return tokio::task::spawn_blocking(move || {
                                (Some(f.to_base64()), f.mime_type)
                            })
                            .await
                            .unwrap_or_else(|_| (None, "image/jpeg".to_string()));
                        }
                    }
                    (None, "image/jpeg".to_string())
                };
                let (fts_res, (image_base64, image_mime)) = tokio::join!(fts_fut, img_fut);

                let mut context_blocks = String::new();
                let mut local_observed_screen_prefix = String::new();
                let mut has_dashcam_memory = false;
                let mut retrieved_intent: Option<context_engine::MemoryQueryIntent> = None;
                let mut dashcam_block: Option<String> = None;
                if let Ok(retrieved) = fts_res {
                    retrieved_intent = retrieved.intent;
                    if let Some(mem_block) = retrieved.formatted_block {
                        has_dashcam_memory = true;
                        dashcam_block = Some(shared_types::redact::wrap_untrusted_context(
                            "dashcam_memory",
                            &mem_block,
                        ));
                    }
                }
                let is_activity_recap_with_memory = has_dashcam_memory
                    && retrieved_intent == Some(context_engine::MemoryQueryIntent::ActivityRecap);

                if use_local_embedded && !is_activity_recap_with_memory {
                    // For local embedded inference, place the query-independent `[Observed Screen Context]`
                    // FIRST (explicitly bounded to `LOCAL_OBSERVED_SCREEN_MAX_CHARS` so Dashcam memory
                    // and the user's question are never truncated) so speculative background prefill
                    // achieves a 100% token-exact GPU prefix hit on submit.
                    local_observed_screen_prefix =
                        format_local_observed_screen_prefix(&snapshot.combined_text);
                    if let Some(wrapped_mem) = dashcam_block {
                        context_blocks.push_str("\n\n");
                        context_blocks.push_str(&wrapped_mem);
                    }
                } else {
                    // Cloud / ActivityRecap ordering: place Dashcam Memory before screen context.
                    if let Some(wrapped_mem) = dashcam_block {
                        context_blocks.push_str("\n\n");
                        context_blocks.push_str(&wrapped_mem);
                    }
                    if is_activity_recap_with_memory {
                        // For broad work recaps, pass only the active window header instead of dumping
                        // thousands of chars of whatever single editor/chat pane happens to be open right now
                        // (which otherwise causes small local models to confuse another agent's visible reply
                        // with the user's recent work).
                        let active_header = if snapshot.window.window_title.trim().is_empty() {
                            snapshot.window.app_name.clone()
                        } else {
                            format!(
                                "{} — {}",
                                snapshot.window.app_name, snapshot.window.window_title
                            )
                        };
                        if !active_header.trim().is_empty() {
                            context_blocks.push_str("\n\n[Currently Focused Window]\n");
                            context_blocks.push_str(&shared_types::redact::wrap_untrusted_context(
                                "observed_screen",
                                &active_header,
                            ));
                        }
                    } else if !snapshot.combined_text.trim().is_empty() {
                        context_blocks.push_str("\n\n[Observed Screen Context]\n");
                        context_blocks.push_str(&shared_types::redact::wrap_untrusted_context(
                            "observed_screen",
                            &snapshot.combined_text,
                        ));
                    }
                }
                if in_call {
                    if let Some(flagged_block) = format_flagged_excerpts(&flagged_excerpts) {
                        context_blocks.push_str("\n\n[Flagged Moments / Phrases by User]\n");
                        context_blocks.push_str(&shared_types::redact::wrap_untrusted_context(
                            "flagged_moments",
                            &flagged_block,
                        ));
                    }
                    let mut call_transcripts = state.store.recent_transcripts(120);
                    call_transcripts.reverse(); // chronological: oldest -> newest
                    let formatted = format_transcript_for_prompt(&call_transcripts, 16_000);
                    if !formatted.is_empty() {
                        context_blocks
                            .push_str("\n\n[Recording Transcript (oldest → newest)]\n");
                        context_blocks.push_str(&shared_types::redact::wrap_untrusted_context(
                            "recording_transcript",
                            &formatted,
                        ));
                    }
                } else if !snapshot.recent_transcripts.is_empty() && !is_activity_recap_with_memory {
                    // Only attach truly recent transcripts (last 5 minutes) with explicit timestamps
                    // and unambiguous speaker attribution so stale background system/video audio is
                    // never misattributed as something the user just dictated.
                    let fresh_cutoff = Utc::now() - chrono::Duration::minutes(5);
                    let mut transcript_lines: Vec<String> = snapshot
                        .recent_transcripts
                        .iter()
                        .filter(|t| t.timestamp >= fresh_cutoff && !t.text.trim().is_empty())
                        .take(5)
                        .map(|t| {
                            let ts = t
                                .timestamp
                                .with_timezone(&chrono::Local)
                                .format("%H:%M:%S");
                            let who = match t.speaker {
                                TranscriptSpeaker::User => "User (microphone)".to_string(),
                                TranscriptSpeaker::System => {
                                    let lbl = t.display_speaker();
                                    format!("Computer audio ({lbl}, not spoken by user)")
                                }
                            };
                            format!("- [{ts}] {who}: {}", t.text.trim())
                        })
                        .collect();
                    transcript_lines.reverse(); // chronological: oldest -> newest
                    if !transcript_lines.is_empty() {
                        context_blocks.push_str(
                            "\n\n[Recent Audio Context — last 5 min (oldest → newest)]\n",
                        );
                        context_blocks.push_str(&shared_types::redact::wrap_untrusted_context(
                            "recent_voice",
                            &transcript_lines.join("\n"),
                        ));
                    }
                }
                let hud_guide = hud_self_help_context_for_prompt(
                    &prompt_text,
                    &settings,
                    &snapshot.window.app_name,
                );
                if use_local_embedded {
                    if let Some(ref guide) = hud_guide {
                        // Keep query-dependent HUD self-help out of the local system prompt so
                        // speculative background prefill stays 100% prefix-aligned.
                        context_blocks.push_str("\n\n");
                        context_blocks.push_str(guide);
                    }
                }
                let combined_user = if use_local_embedded {
                    assemble_local_static_first_user(
                        &local_observed_screen_prefix,
                        &context_blocks,
                        &prompt_text,
                    )
                } else {
                    format!("{prompt_text}{context_blocks}")
                };
                let in_active_meeting =
                    context_engine::detect_active_meeting_from_activity(&state.computer_activity.read())
                        .is_some();
                let should_speak = settings.speak_agent_replies && !in_call && !in_active_meeting;
                let tts_cfg = if should_speak {
                    state.tts_speak_config()
                } else {
                    perception::TtsSpeakConfig::default()
                };

                let effective_system_prompt = if use_local_embedded {
                    build_local_ask_effective_system_prompt(&system_prompt, should_speak)
                } else {
                    let mut sys = if image_base64.is_some() {
                        format!(
                            "{system_prompt}\n\n{}\n\nA live screenshot of the user's currently focused screen is attached directly to this message along with extracted screen text (OCR/AX/URL). Use the attached screenshot and screen text directly to answer what is visible on screen — never claim you cannot see the screen or current page.",
                            shared_types::redact::UNTRUSTED_CONTEXT_SYSTEM_GUARD
                        )
                    } else {
                        format!(
                            "{system_prompt}\n\n{}",
                            shared_types::redact::UNTRUSTED_CONTEXT_SYSTEM_GUARD
                        )
                    };
                    if has_dashcam_memory {
                        sys.push_str(DASHCAM_MEMORY_SYSTEM_NOTE);
                    }
                    if should_speak {
                        sys.push_str(SPOKEN_REPLY_SYSTEM_NOTE);
                    }
                    if let Some(guide) = hud_guide {
                        sys.push_str("\n\n");
                        sys.push_str(&guide);
                    }
                    sys
                };
                let msg = VisionMessage {
                    system_prompt: effective_system_prompt,
                    user_text: combined_user,
                    image_base64,
                    image_mime,
                };

                let state_delta = state.clone();
                let cid_delta = card_id.clone();
                let tts_chunker = Arc::new(Mutex::new(perception::SpeechStreamChunker::new()));
                let tts_chunker_delta = tts_chunker.clone();
                let tts_started = Arc::new(AtomicBool::new(false));
                let tts_started_delta = tts_started.clone();
                let tts_cfg_delta = tts_cfg.clone();

                let stream_res = if use_local_embedded {
                    let preferred_model =
                        if settings.primary_model.provider == shared_types::ProviderKind::Embedded {
                            settings.primary_model.model.as_str()
                        } else {
                            settings.anchor_pill.local_model.model.as_str()
                        };
                    match ensure_embedded_local_model_ready(&state, preferred_model, &card_id).await
                    {
                        Ok(local_model_id) => {
                            state.set_card_subtitle(
                                &card_id,
                                format!("Built-in Local AI · {local_model_id}"),
                            );
                            let (local_sys, local_user) = build_embedded_local_prompt(
                                &msg.system_prompt,
                                &msg.user_text,
                                16_000,
                            );
                            let local_temp = settings.primary_model.temperature.clamp(0.0, 1.0);
                            let local_max_tokens =
                                settings.primary_model.max_tokens.clamp(128, 1536);
                            let cancel_flag = Arc::new(AtomicBool::new(false));
                            let _cancel_guard = CancelFlagOnDrop(cancel_flag.clone());
                            let think_filter =
                                Arc::new(Mutex::new(crate::anchor_pill::ThinkStreamFilter::new()));
                            let filter_delta = think_filter.clone();
                            let res = embedded_llm::stream_embedded_completion(
                                &local_model_id,
                                &local_sys,
                                &local_user,
                                local_temp,
                                local_max_tokens,
                                cancel_flag,
                                move |delta| {
                                    let visible = filter_delta.lock().push(delta);
                                    if !visible.is_empty() {
                                        state_delta.append_card_delta(&cid_delta, &visible);
                                        if should_speak {
                                            let chunks =
                                                tts_chunker_delta.lock().push_delta(&visible);
                                            for chunk in chunks {
                                                if perception::speak_tts_chunk_with_config(
                                                    &chunk,
                                                    &tts_cfg_delta,
                                                ) && !tts_started_delta
                                                    .swap(true, Ordering::SeqCst)
                                                {
                                                    state_delta.notify_tts_started(Some(
                                                        cid_delta.clone(),
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                },
                            )
                            .await;
                            let tail = think_filter.lock().finish();
                            if !tail.is_empty() {
                                state.append_card_delta(&card_id, &tail);
                                if should_speak {
                                    let chunks = tts_chunker.lock().push_delta(&tail);
                                    for chunk in chunks {
                                        if perception::speak_tts_chunk_with_config(&chunk, &tts_cfg)
                                            && !tts_started.swap(true, Ordering::SeqCst)
                                        {
                                            state.notify_tts_started(Some(card_id.clone()));
                                        }
                                    }
                                }
                            }
                            res.map(|_| ())
                        }
                        Err(err) => {
                            let msg = format!(
                                "Couldn't load the built-in local AI model ({err}).\n\n**You can also:**\n1. **Use a coding agent:** Click the **Target pill** in the top-left and pick a live **Orca** session.\n2. **Add a cloud API key:** Open **Settings → Models** and add an OpenAI, Anthropic, or Gemini key (or switch to **Ollama**)."
                            );
                            state.finish_card(&card_id, HudCardStatus::Info, Some(msg));
                            return;
                        }
                    }
                } else {
                    stream_completion(
                        &settings.primary_model,
                        api_key.as_deref(),
                        &msg,
                        move |delta| {
                            state_delta.append_card_delta(&cid_delta, delta);
                            if should_speak {
                                let chunks = tts_chunker_delta.lock().push_delta(delta);
                                for chunk in chunks {
                                    if perception::speak_tts_chunk_with_config(
                                        &chunk,
                                        &tts_cfg_delta,
                                    ) && !tts_started_delta.swap(true, Ordering::SeqCst)
                                    {
                                        state_delta.notify_tts_started(Some(cid_delta.clone()));
                                    }
                                }
                            }
                        },
                    )
                    .await
                    .map(|_| ())
                };

                match stream_res {
                    Ok(()) => {
                        if should_speak {
                            let tail_chunks = tts_chunker.lock().finish();
                            for chunk in tail_chunks {
                                if perception::speak_tts_chunk_with_config(&chunk, &tts_cfg)
                                    && !tts_started.swap(true, Ordering::SeqCst)
                                {
                                    state.notify_tts_started(Some(card_id.clone()));
                                }
                            }
                        }
                        state.finish_card(&card_id, HudCardStatus::Done, None);
                    }
                    Err(err) => {
                        if should_speak && !tts_started.load(Ordering::SeqCst) {
                            state.stop_tts_playback();
                        }
                        state.finish_card(
                            &card_id,
                            HudCardStatus::Error,
                            Some(format!("**Model Error:** {err}")),
                        );
                    }
                }
            }
            AgentTargetKind::FocusedAppPaste => {
                unreachable!("FocusedAppPaste is handled before screen capture")
            }
            AgentTargetKind::FocusedAppAiDraft => {
                let api_key = state
                    .secrets
                    .get_for_provider(&settings.primary_model.provider);
                let wants_local_embedded = should_use_embedded_local_fallback(
                    &settings.primary_model.provider,
                    api_key.as_deref(),
                );
                if wants_local_embedded && !settings.local_chatbot_enabled {
                    state.finish_card(
                        &card_id,
                        HudCardStatus::Info,
                        Some(LOCAL_CHATBOT_DISABLED_MESSAGE.to_string()),
                    );
                    return;
                }
                let use_local_embedded = wants_local_embedded && settings.local_chatbot_enabled;

                let mut context_blocks = String::new();
                if !snapshot.combined_text.trim().is_empty() {
                    context_blocks.push_str("\n\n[Observed Screen Context]\n");
                    context_blocks.push_str(&shared_types::redact::wrap_untrusted_context(
                        "observed_screen",
                        &snapshot.combined_text,
                    ));
                }
                let combined_user = if use_local_embedded {
                    assemble_local_context_first_user(&prompt_text, &context_blocks)
                } else {
                    format!("{prompt_text}{context_blocks}")
                };

                let draft_system = format!(
                    "You are a coding and writing copilot drafting text to be pasted directly into the user's currently focused input field (IDE, PR review, chat, or browser). Return ONLY the exact text, code, or reply to paste — no preamble, no meta-commentary, and no wrapper explanations unless the user asked for them.\n\n{}",
                    shared_types::redact::UNTRUSTED_CONTEXT_SYSTEM_GUARD
                );
                let (image_base64, image_mime) = if !use_local_embedded {
                    if let Some(f) = frame {
                        tokio::task::spawn_blocking(move || (Some(f.to_base64()), f.mime_type))
                            .await
                            .unwrap_or_else(|_| (None, "image/jpeg".to_string()))
                    } else {
                        (None, "image/jpeg".to_string())
                    }
                } else {
                    (None, "image/jpeg".to_string())
                };
                let msg = VisionMessage {
                    system_prompt: draft_system,
                    user_text: combined_user,
                    image_base64,
                    image_mime,
                };

                let state_delta = state.clone();
                let cid_delta = card_id.clone();
                let draft_buf = Arc::new(Mutex::new(String::new()));
                let draft_collector = draft_buf.clone();

                let draft_res = if use_local_embedded {
                    let preferred_model =
                        if settings.primary_model.provider == shared_types::ProviderKind::Embedded {
                            settings.primary_model.model.as_str()
                        } else {
                            settings.anchor_pill.local_model.model.as_str()
                        };
                    match ensure_embedded_local_model_ready(&state, preferred_model, &card_id).await
                    {
                        Ok(local_model_id) => {
                            state.set_card_subtitle(
                                &card_id,
                                format!("Built-in Local AI · {local_model_id}"),
                            );
                            let (local_sys, local_user) = build_embedded_local_prompt(
                                &msg.system_prompt,
                                &msg.user_text,
                                16_000,
                            );
                            let local_temp = settings.primary_model.temperature.clamp(0.0, 1.0);
                            let local_max_tokens =
                                settings.primary_model.max_tokens.clamp(128, 1536);
                            let cancel_flag = Arc::new(AtomicBool::new(false));
                            let _cancel_guard = CancelFlagOnDrop(cancel_flag.clone());
                            let think_filter =
                                Arc::new(Mutex::new(crate::anchor_pill::ThinkStreamFilter::new()));
                            let filter_delta = think_filter.clone();
                            let res = embedded_llm::stream_embedded_completion(
                                &local_model_id,
                                &local_sys,
                                &local_user,
                                local_temp,
                                local_max_tokens,
                                cancel_flag,
                                move |delta| {
                                    let visible = filter_delta.lock().push(delta);
                                    if !visible.is_empty() {
                                        draft_collector.lock().push_str(&visible);
                                        state_delta.append_card_delta(&cid_delta, &visible);
                                    }
                                },
                            )
                            .await;
                            let tail = think_filter.lock().finish();
                            if !tail.is_empty() {
                                draft_buf.lock().push_str(&tail);
                                state.append_card_delta(&card_id, &tail);
                            }
                            res.map(|_| ())
                        }
                        Err(err) => {
                            state.finish_card(
                                &card_id,
                                HudCardStatus::Info,
                                Some(format!(
                                    "Couldn't load the built-in local AI model ({err}). Add a key in **Settings → Models**, or switch target to **Focused Input (Voice + Screen)** for zero-API-key pasting."
                                )),
                            );
                            return;
                        }
                    }
                } else {
                    stream_completion(
                        &settings.primary_model,
                        api_key.as_deref(),
                        &msg,
                        move |delta| {
                            draft_collector.lock().push_str(delta);
                            state_delta.append_card_delta(&cid_delta, delta);
                        },
                    )
                    .await
                    .map(|_| ())
                };

                match draft_res {
                    Ok(()) => {
                        let final_draft = draft_buf.lock().trim().to_string();
                        let app_name = if snapshot.window.app_name.trim().is_empty() {
                            "focused app".to_string()
                        } else {
                            snapshot.window.app_name.clone()
                        };
                        let footer = if final_draft.is_empty() {
                            String::new()
                        } else {
                            // Only auto-press Enter for AI drafts when the focused app is an
                            // allowlisted AI prompt surface; in shells, mail, Slack, or editors,
                            // paste safely without auto-submitting untrusted/drafted text.
                            let safe_auto_submit = target_cfg.auto_submit
                                && dictation_core::resolve_dictation_submit_policy(
                                    &snapshot.window.app_name,
                                    &snapshot.window.window_title,
                                    snapshot.window.url.as_deref(),
                                    &settings.stt.dictation_auto_submit_apps,
                                    true,
                                    false,
                                )
                                .policy
                                    == dictation_core::DictationSubmitPolicy::AutoSubmit;
                            match copy_and_paste_into_focused_app(
                                &final_draft,
                                snapshot.window.pid,
                                safe_auto_submit,
                            )
                            .await
                            {
                                Ok(true) => format!("\n\n---\n*Pasted into **{app_name}**.*"),
                                Ok(false) => format!(
                                    "\n\n---\n*Copied to clipboard — press **{PASTE_SHORTCUT_LABEL}** in **{app_name}** ({AUTO_PASTE_FALLBACK_HINT}).*"
                                ),
                                Err(err) => format!("\n\n---\n*Paste warning: {err}*"),
                            }
                        };
                        if !footer.is_empty() {
                            state.append_card_delta(&card_id, &footer);
                        }
                        state.finish_card(&card_id, HudCardStatus::Done, None);
                    }
                    Err(err) => state.finish_card(
                        &card_id,
                        HudCardStatus::Error,
                        Some(format!("**Model Error:** {err}")),
                    ),
                }
            }
            AgentTargetKind::OrcaTerminal
            | AgentTargetKind::TmuxPane
            | AgentTargetKind::ActiveTerminal
            | AgentTargetKind::ManagedAntigravity => {
                unreachable!("coding agent targets are routed via local progressive brief above")
            }
        }
    });

    *slot_guard = Some(handle);
}

/// Ensures an explicit `Attach Context` (`⌥S`) action always resolves to a concrete decision:
/// - When `has_override` is true, honor the user's explicit selection directly.
/// - When auto-routing returns nothing (e.g. plain speech like "Test, test, test." or typed text):
///   - In coding/agent apps, fall back to the active WorkspaceSubject (or focused window) with
///     page header + screenshot path.
///   - In non-coding apps (Slack, Chrome, Mail, Notes), return `None` to signal PNG screenshot
///     paste fallback since chat/browser apps cannot read local `/Users/.../snap.png` file paths.
pub(crate) fn finalize_explicit_paste_decision(
    mut decision: ContextDecision,
    target_win: &shared_types::ActiveWindowInfo,
    recent_windows: &[RecentWindowEntry],
    now_ms: u64,
    has_override: bool,
    has_recent_hint: bool,
    include_transcript: bool,
) -> Option<ContextDecision> {
    if include_transcript && decision.transcript == TranscriptAttachment::None {
        decision.transcript = TranscriptAttachment::Recent;
    }

    if has_override {
        if !matches!(decision.window, ContextWindowChoice::None) {
            decision.attach_page_header = true;
        }
        decision.attach_context_json = false;
        let wants_anything = decision.attach_page_header
            || decision.attach_screenshot
            || decision.transcript != TranscriptAttachment::None;
        return wants_anything.then_some(decision);
    }

    if !is_coding_agent_input_window(target_win) {
        return None;
    }

    let wants_anything = decision.attach_page_header
        || decision.attach_screenshot
        || decision.transcript != TranscriptAttachment::None;
    let should_prefer_subject = !wants_anything
        || (!has_recent_hint && matches!(decision.window, ContextWindowChoice::Focused));
    if should_prefer_subject {
        if let Some(subject) = resolve_workspace_subject(Some(target_win), recent_windows, now_ms) {
            decision.window = subject.window;
            decision.window_label = Some(subject.label);
            decision.reason = format!("Explicit attach · {}", subject.reason);
        } else if !wants_anything {
            decision.window = ContextWindowChoice::Focused;
            decision.window_label = Some(window_display_label(target_win));
            decision.reason = "Explicit attach · current window".to_string();
        }
        decision.attach_page_header = true;
        decision.attach_screenshot = true;
    }

    decision.attach_context_json = false;
    Some(decision)
}

pub(crate) fn spawn_paste_context(
    state: AppState,
    source_label: String,
    context_override: Option<ContextOverride>,
    include_transcript: bool,
    raw_screenshot_only: bool,
) {
    if raw_screenshot_only {
        spawn_paste_screenshot(state, source_label);
        return;
    }

    // Record the active voice session generation so if the user pressed Attach Context (`⌥S`)
    // during or while finalizing a dictation, its stop handler won't append a duplicate trailer —
    // without blocking any subsequent new dictation session with an arbitrary timer.
    let cur_gen = state.voice_session_gen.load(Ordering::SeqCst);
    if cur_gen != 0 {
        state
            .manual_context_session_gen
            .store(cur_gen, Ordering::SeqCst);
    }
    if let Some(sess) = state.live_dictation.lock().as_ref() {
        sess.user_touched_after_inject
            .store(true, Ordering::Relaxed);
    }

    tauri::async_runtime::spawn(async move {
        // Defer inserting the Context Activity Log card until after capture/assembly so
        // capturing Computer HUD itself never includes a transient "Context · Thinking..." card.
        let card_source = format!("context:{source_label}");
        let upsert_result_card = |state: &AppState,
                                  status: HudCardStatus,
                                  subtitle: Option<String>,
                                  markdown: String,
                                  meta: Option<serde_json::Value>| {
            let mut card = HudCard::new("Context", subtitle, markdown, card_source.clone(), status);
            if let Some(m) = meta {
                card.metadata = m;
            }
            state.upsert_card(card);
        };

        let privacy = state.settings.read().privacy.clone();
        let cached_focused = state.focused_window.read().clone();
        let cached_redaction = state.focused_window_redaction.read().clone();
        let latest_snap_redacted = state
            .store
            .latest_snapshot()
            .is_some_and(|s| s.redacted);
        let own_pid = std::process::id();

        let privacy_for_win = privacy.clone();
        let win_res = tokio::task::spawn_blocking(move || {
            if perception::is_secure_event_input_enabled() {
                return Err(Box::new((
                    shared_types::ActiveWindowInfo::default(),
                    "Secure Event Input active (password or protected field)".to_string(),
                )));
            }
            let live_win = inspect_focused_window_for_privacy(true);
            if live_win.pid != Some(own_pid) {
                if let Some(reason) =
                    context_engine::PrivacyGuard::check(&live_win, &privacy_for_win)
                {
                    return Err(Box::new((live_win, reason)));
                }
            }
            let used_cached =
                live_win.pid == Some(own_pid) || live_win.app_name.trim().is_empty();
            let target_win = if used_cached {
                cached_focused.unwrap_or(live_win)
            } else {
                live_win
            };
            if used_cached {
                if let Some(reason) = cached_redaction.or_else(|| {
                    latest_snap_redacted
                        .then(|| "Focused background window is redacted".to_string())
                }) {
                    return Err(Box::new((target_win, reason)));
                }
            }
            if let Some(reason) =
                context_engine::PrivacyGuard::check(&target_win, &privacy_for_win)
            {
                return Err(Box::new((target_win, reason)));
            }
            Ok(target_win)
        })
        .await;

        let target_win = match win_res {
            Ok(Ok(win)) => win,
            Ok(Err(blocked)) => {
                let (mut blocked_win, reason) = *blocked;
                crate::scrub_sensitive_window_fields(&mut blocked_win);
                let meta = build_card_context_metadata(
                    &blocked_win,
                    Some(&state.settings.read().active_target),
                    None,
                    None,
                );
                upsert_result_card(
                    &state,
                    HudCardStatus::Info,
                    Some("Paused for privacy".to_string()),
                    format!("Context attach skipped for privacy: {reason}"),
                    Some(meta),
                );
                return;
            }
            Err(err) => {
                upsert_result_card(
                    &state,
                    HudCardStatus::Error,
                    None,
                    format!("**Context Attach Error:** {err}"),
                    None,
                );
                return;
            }
        };

        let has_override = context_override.is_some();
        let recent_hint = if has_override {
            String::new()
        } else {
            let cards_snapshot = state.cards.read().clone();
            recent_dictation_hint_from_cards(&cards_snapshot, Utc::now())
        };
        let has_recent_hint = !recent_hint.is_empty();
        let dedup_key = format!("input:{}", window_context_key(&target_win));
        let raw_decision = resolve_local_context_decision(
            &state,
            &recent_hint,
            0,
            &dedup_key,
            context_override,
        )
        .await;

        let recent_windows = state.recent_windows.lock().list();
        let now_ms = state.app_boot_instant.elapsed().as_millis() as u64;
        let Some(decision) = finalize_explicit_paste_decision(
            raw_decision,
            &target_win,
            &recent_windows,
            now_ms,
            has_override,
            has_recent_hint,
            include_transcript,
        ) else {
            // Non-coding app with no explicit text override: paste raw PNG screenshot instead
            // of local file paths the target app cannot read.
            let target_win_for_cap = target_win.clone();
            let privacy_recheck = state.settings.read().privacy.clone();
            let cached_redaction_recheck = state.focused_window_redaction.read().clone();
            let cap_res = tokio::task::spawn_blocking(move || {
                // Re-check PrivacyGuard immediately before full-display PNG capture in case the
                // user switched to a blocked app/URL while `resolve_local_context_decision` ran.
                if perception::is_secure_event_input_enabled() {
                    return Ok::<_, anyhow::Error>(Err(
                        "Secure Event Input active (password or protected input)".to_string(),
                    ));
                }
                let need_url = !privacy_recheck.blocked_url_patterns.is_empty()
                    || privacy_recheck.pause_on_incognito;
                let live_win = inspect_focused_window_for_privacy(need_url);
                if live_win.pid != Some(own_pid) {
                    if let Some(reason) =
                        context_engine::PrivacyGuard::check(&live_win, &privacy_recheck)
                    {
                        return Ok::<_, anyhow::Error>(Err(reason));
                    }
                } else if let Some(reason) = cached_redaction_recheck {
                    return Ok(Err(reason));
                }
                let excluded = context_engine::find_excluded_visible_windows(
                    Some(&target_win_for_cap),
                    &privacy_recheck,
                );
                let (png_bytes, width, height, saved_path) =
                    perception::capture_screen_png_excluding(
                        Some(&target_win_for_cap),
                        1920,
                        &excluded,
                    )?;
                if !copy_png_to_clipboard(&png_bytes) {
                    return Err(anyhow::anyhow!(
                        "failed to copy screenshot PNG to OS clipboard"
                    ));
                }
                let pasted = paste_into_focused_app(target_win_for_cap.pid, false);
                Ok(Ok((width, height, saved_path, pasted)))
            })
            .await;

            match cap_res {
                Ok(Ok(Err(reason))) => {
                    let mut blocked_win = target_win.clone();
                    crate::scrub_sensitive_window_fields(&mut blocked_win);
                    let meta = build_card_context_metadata(
                        &blocked_win,
                        Some(&state.settings.read().active_target),
                        None,
                        None,
                    );
                    upsert_result_card(
                        &state,
                        HudCardStatus::Info,
                        Some("Paused for privacy".to_string()),
                        format!("Context attach skipped for privacy: {reason}"),
                        Some(meta),
                    );
                    return;
                }
                Ok(Ok(Ok((width, height, saved_path, pasted)))) => {
                    let app_name = if target_win.app_name.trim().is_empty() {
                        "focused app".to_string()
                    } else {
                        target_win.app_name.clone()
                    };
                    let (status, subtitle) = if pasted {
                        (
                            HudCardStatus::Done,
                            format!("Pasted screenshot PNG into {app_name} ({width}×{height})"),
                        )
                    } else {
                        (
                            HudCardStatus::Info,
                            format!(
                                "Copied screenshot ({width}×{height}) — press {PASTE_SHORTCUT_LABEL} in {app_name} to paste"
                            ),
                        )
                    };
                    let body = saved_path
                        .map(|p| format!("Attached `{width}×{height}` PNG (`{p}`)."))
                        .unwrap_or_else(|| format!("Attached `{width}×{height}` PNG screenshot."));
                    let meta = build_card_context_metadata(
                        &target_win,
                        Some(&state.settings.read().active_target),
                        None,
                        None,
                    );
                    upsert_result_card(&state, status, Some(subtitle), body, Some(meta));
                }
                Ok(Err(err)) => {
                    upsert_result_card(
                        &state,
                        HudCardStatus::Error,
                        None,
                        format!("**Context Screenshot Error:** {err}"),
                        None,
                    );
                }
                Err(err) => {
                    upsert_result_card(
                        &state,
                        HudCardStatus::Error,
                        None,
                        format!("**Context Worker Error:** {err}"),
                        None,
                    );
                }
            }
            return;
        };

        let latest_snap = state.store.latest_snapshot();
        let (trailer_raw, screenshot_path, _) = assemble_routed_agent_brief(
            &state,
            "",
            &[],
            &dedup_key,
            &decision,
            decision.attach_screenshot,
            latest_snap.as_ref(),
        )
        .await;
        let trailer = trailer_raw.trim().to_string();
        if trailer.is_empty() {
            upsert_result_card(
                &state,
                HudCardStatus::Info,
                None,
                "No context selected to attach.".to_string(),
                None,
            );
            return;
        }

        let target_pid = target_win.pid;
        let injected = if !trailer.contains('\n') {
            let inline_suffix = format!(" {trailer}");
            let suffix_for_type = inline_suffix.clone();
            let typed = tokio::task::spawn_blocking(move || {
                replace_tail_in_focused_app(target_pid, 0, &suffix_for_type)
            })
            .await
            .unwrap_or(false);
            if typed {
                true
            } else {
                copy_and_paste_into_focused_app(&inline_suffix, target_pid, false)
                    .await
                    .unwrap_or(false)
            }
        } else {
            let multi_suffix = format!("\n\n{trailer}");
            copy_and_paste_into_focused_app(&multi_suffix, target_pid, false)
                .await
                .unwrap_or(false)
        };

        let app_name = if target_win.app_name.trim().is_empty() {
            "focused app".to_string()
        } else {
            target_win.app_name.clone()
        };
        let badge = format_auto_context_subtitle_badge(&decision, screenshot_path.as_deref());
        let (status, subtitle) = if injected {
            (
                HudCardStatus::Done,
                format!("Attached into {app_name} · +{badge}"),
            )
        } else {
            let _ = copy_text_to_clipboard(&trailer).await;
            (
                HudCardStatus::Info,
                format!("Copied context ({badge}) — press {PASTE_SHORTCUT_LABEL} in {app_name} to paste"),
            )
        };
        let mut meta = build_card_context_metadata(
            &target_win,
            Some(&state.settings.read().active_target),
            None,
            None,
        );
        if let Some(obj) = meta.as_object_mut() {
            obj.insert("autoContextBadge".to_string(), serde_json::json!(badge));
            if let Some(path) = screenshot_path {
                obj.insert("autoContextScreenshot".to_string(), serde_json::json!(path));
            }
        }
        upsert_result_card(&state, status, Some(subtitle), trailer, Some(meta));
    });
}

pub(crate) fn spawn_paste_screenshot(state: AppState, source_label: String) {
    tauri::async_runtime::spawn(async move {
        let card = state.upsert_card(HudCard::new(
            "Screenshot",
            Some("Capturing current page...".to_string()),
            String::new(),
            format!("screenshot:{source_label}"),
            HudCardStatus::Streaming,
        ));
        let card_id = card.id.clone();
        let privacy = state.settings.read().privacy.clone();
        let cached_focused = state.focused_window.read().clone();
        let cached_redaction = state.focused_window_redaction.read().clone();
        let latest_snap_redacted = state
            .store
            .latest_snapshot()
            .is_some_and(|s| s.redacted);
        let own_pid = std::process::id();

        let cap_res = tokio::task::spawn_blocking(move || {
            let need_url =
                !privacy.blocked_url_patterns.is_empty() || privacy.pause_on_incognito;
            let live_win = inspect_focused_window_for_privacy(need_url);
            if perception::is_secure_event_input_enabled() {
                return Ok::<_, anyhow::Error>(Err((
                    live_win,
                    "Secure Event Input active (password or protected input)".to_string(),
                )));
            }
            if live_win.pid != Some(own_pid) {
                if let Some(reason) = context_engine::PrivacyGuard::check(&live_win, &privacy) {
                    return Ok::<_, anyhow::Error>(Err((live_win, reason)));
                }
            }
            let used_cached =
                live_win.pid == Some(own_pid) || live_win.app_name.trim().is_empty();
            let target_win = if used_cached {
                cached_focused.unwrap_or(live_win)
            } else {
                live_win
            };
            if used_cached {
                if let Some(reason) = cached_redaction.or_else(|| {
                    latest_snap_redacted.then(|| "Focused background window is redacted".to_string())
                }) {
                    return Ok::<_, anyhow::Error>(Err((target_win, reason)));
                }
            }
            if let Some(reason) = context_engine::PrivacyGuard::check(&target_win, &privacy) {
                return Ok::<_, anyhow::Error>(Err((target_win, reason)));
            }
            let excluded =
                context_engine::find_excluded_visible_windows(Some(&target_win), &privacy);
            let (png_bytes, width, height, saved_path) =
                perception::capture_screen_png_excluding(Some(&target_win), 1920, &excluded)?;
            let copied = copy_png_to_clipboard(&png_bytes);
            if !copied {
                return Err(anyhow::anyhow!(
                    "failed to copy screenshot PNG to OS clipboard"
                ));
            }
            let pasted = paste_into_focused_app(target_win.pid, false);
            Ok(Ok((target_win, width, height, saved_path, pasted)))
        })
        .await;

        match cap_res {
            Ok(Ok(Err((mut target_win, reason)))) => {
                crate::scrub_sensitive_window_fields(&mut target_win);
                let meta = build_card_context_metadata(
                    &target_win,
                    Some(&state.settings.read().active_target),
                    None,
                    None,
                );
                state.finish_card_with_details(
                    &card_id,
                    HudCardStatus::Info,
                    Some(format!("Screenshot skipped for privacy: {reason}")),
                    Some("Paused for privacy".to_string()),
                    Some(meta),
                    false,
                );
            }
            Ok(Ok(Ok((target_win, width, height, saved_path, pasted)))) => {
                let app_name = if target_win.app_name.trim().is_empty() {
                    "focused app".to_string()
                } else {
                    target_win.app_name.clone()
                };
                let (status, subtitle) = if pasted {
                    (
                        HudCardStatus::Done,
                        format!("Pasted screenshot into {app_name} ({width}×{height})"),
                    )
                } else {
                    (
                        HudCardStatus::Info,
                        format!(
                            "Copied screenshot ({width}×{height}) — press {PASTE_SHORTCUT_LABEL} in {app_name} to paste"
                        ),
                    )
                };
                let body = saved_path
                    .map(|p| format!("Attached `{width}×{height}` PNG (`{p}`)."))
                    .unwrap_or_else(|| format!("Attached `{width}×{height}` PNG screenshot."));
                let screenshot_meta = build_card_context_metadata(
                    &target_win,
                    Some(&state.settings.read().active_target),
                    None,
                    None,
                );
                state.finish_card_with_details(
                    &card_id,
                    status,
                    Some(body),
                    Some(subtitle),
                    Some(screenshot_meta),
                    false,
                );
            }
            Ok(Err(err)) => {
                state.finish_card(
                    &card_id,
                    HudCardStatus::Error,
                    Some(format!("**Screenshot Error:** {err}")),
                );
            }
            Err(err) => {
                state.finish_card(
                    &card_id,
                    HudCardStatus::Error,
                    Some(format!("**Screenshot Worker Error:** {err}")),
                );
            }
        }
    });
}

struct CancelFlagOnDrop(Arc<AtomicBool>);

impl Drop for CancelFlagOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

const LOCAL_CHATBOT_DISABLED_MESSAGE: &str = "Built-in Local AI Assistant is paused to save memory.\n\nResume it anytime in **Settings → Models & Keys**, or configure a cloud API key or Ollama provider to use Ask HUD.";

/// Returns `true` when direct Ask HUD / AI-draft requests should route to the built-in
/// on-device `embedded-llm` engine: either the user explicitly selected `ProviderKind::Embedded`,
/// or a cloud provider (`OpenAi` / `Anthropic` / `Gemini`) has no API key configured yet.
pub(crate) fn should_use_embedded_local_fallback(
    provider: &shared_types::ProviderKind,
    api_key: Option<&str>,
) -> bool {
    match provider {
        shared_types::ProviderKind::Embedded => true,
        shared_types::ProviderKind::OpenAi
        | shared_types::ProviderKind::Anthropic
        | shared_types::ProviderKind::Gemini => api_key.map(str::trim).unwrap_or("").is_empty(),
        shared_types::ProviderKind::Ollama | shared_types::ProviderKind::OpenAiCompatible => false,
    }
}

/// Returns `true` when the built-in local AI assistant is enabled AND this provider/key
/// combination routes to the on-device `embedded-llm` worker.
pub(crate) fn should_use_embedded_local_for_settings(
    settings: &shared_types::AppSettings,
    api_key: Option<&str>,
) -> bool {
    settings.local_chatbot_enabled
        && should_use_embedded_local_fallback(&settings.primary_model.provider, api_key)
}

const LOCAL_OBSERVED_SCREEN_MAX_CHARS: usize = 10_000;
const ASK_PREWARM_DEBOUNCE: std::time::Duration = std::time::Duration::from_secs(4);
const ASK_PREWARM_MAX_AGE: std::time::Duration = std::time::Duration::from_secs(20);
const ASK_PREWARM_REUSE_SNAPSHOT_MAX_AGE_SECS: i64 = 5;

const DASHCAM_MEMORY_SYSTEM_NOTE: &str = "\n\nLocal Dashcam Memory (`[Relevant Dashcam Memory]` containing recent Work Episodes, fleeting UI Moments, screen timeline, and transcripts) is attached directly to this message. Use it directly when answering questions about what the user has been working on recently or what happened earlier. Never claim the user dictated text that came from Computer audio or from another app/agent's screen output.";

const SPOKEN_REPLY_SYSTEM_NOTE: &str = "\n\nSpoken-reply mode is active: the user is listening aloud so they can understand without reading.\n- Jump straight into the real answer, explanation, or concrete example in 2-4 crisp, natural spoken sentences.\n- NEVER narrate browser chrome or state the obvious ('You're looking at a webpage in Google Chrome...', 'There is a sidebar...', 'If you need help, feel free to ask!').\n- NEVER just reword/parrot a highlighted quote or read back a tab title — actually explain how/why it works or what matters.\n- Avoid raw URLs or code syntax in the opening summary; put any code snippets or deep reference bullets below.";

/// Pinned screen snapshot prefilled into the local LLM worker's GPU context while the user is
/// speaking or typing an Ask HUD question.
#[derive(Clone)]
pub(crate) struct PendingAskPrewarm {
    pub(crate) captured_at: std::time::Instant,
    pub(crate) window_key: String,
    pub(crate) snapshot: ContextSnapshot,
}

/// Returns the pinned prewarm snapshot when it is still fresh and matches the currently focused
/// external window, guaranteeing a byte-exact GPU prefix cache hit on submit.
pub(crate) fn select_reusable_ask_prewarm(
    pending: Option<&PendingAskPrewarm>,
    focused_window: Option<&shared_types::ActiveWindowInfo>,
    now: std::time::Instant,
) -> Option<ContextSnapshot> {
    let entry = pending?;
    if now.saturating_duration_since(entry.captured_at) > ASK_PREWARM_MAX_AGE {
        return None;
    }
    if let Some(win) = focused_window {
        if window_context_key(win) != entry.window_key {
            return None;
        }
    }
    Some(entry.snapshot.clone())
}

/// Builds the query-independent system prompt used for local embedded Ask HUD requests so
/// speculative background prefill and final generation share byte-identical system tokens.
pub(crate) fn build_local_ask_effective_system_prompt(
    system_prompt: &str,
    should_speak: bool,
) -> String {
    let mut out = format!(
        "{system_prompt}\n\n{}{DASHCAM_MEMORY_SYSTEM_NOTE}",
        shared_types::redact::UNTRUSTED_CONTEXT_SYSTEM_GUARD
    );
    if should_speak {
        out.push_str(SPOKEN_REPLY_SYSTEM_NOTE);
    }
    out
}

/// Formats `[Observed Screen Context]` bounded to `LOCAL_OBSERVED_SCREEN_MAX_CHARS` so that
/// dynamic blocks (`[Relevant Dashcam Memory]`, `[User Request]`) always fit comfortably inside
/// the 16K-char local prompt budget without truncating the prefilled prefix.
pub(crate) fn format_local_observed_screen_prefix(combined_text: &str) -> String {
    let trimmed = combined_text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let total_chars = trimmed.chars().count();
    let bounded = if total_chars <= LOCAL_OBSERVED_SCREEN_MAX_CHARS {
        trimmed.to_string()
    } else {
        let head_keep = (LOCAL_OBSERVED_SCREEN_MAX_CHARS * 3) / 5;
        let tail_keep = LOCAL_OBSERVED_SCREEN_MAX_CHARS.saturating_sub(head_keep);
        let head: String = trimmed.chars().take(head_keep).collect();
        let tail: String = trimmed
            .chars()
            .skip(total_chars.saturating_sub(tail_keep))
            .collect();
        format!("{head}\n…[screen middle truncated]…\n{tail}")
    };
    format!(
        "[Observed Screen Context]\n{}\n\n",
        shared_types::redact::wrap_untrusted_context("observed_screen", &bounded)
    )
}

/// Places stable context blocks ahead of the dynamic `[User Request]` for local GGUF
/// inference so `computer-hud-llm`'s hybrid KV/DeltaNet prefix cache can reuse the entire
/// observed screen/memory prefix across follow-up questions on the same screen.
pub(crate) fn assemble_local_context_first_user(
    prompt_text: &str,
    context_blocks: &str,
) -> String {
    let ctx = context_blocks.trim();
    let req = prompt_text.trim();
    if ctx.is_empty() {
        return req.to_string();
    }
    format!("{ctx}\n\n[User Request]\n{req}")
}

/// Assembles a local Ask HUD user prompt with the static prefillable `[Observed Screen Context]`
/// prefix FIRST, followed by query-dependent blocks (Dashcam Memory, recent audio, HUD help) and
/// finally `[User Request]`.
pub(crate) fn assemble_local_static_first_user(
    observed_screen_prefix: &str,
    dynamic_blocks: &str,
    prompt_text: &str,
) -> String {
    if observed_screen_prefix.is_empty() {
        return assemble_local_context_first_user(prompt_text, dynamic_blocks);
    }
    let dyn_trimmed = dynamic_blocks.trim();
    let req = prompt_text.trim();
    if dyn_trimmed.is_empty() {
        format!("{observed_screen_prefix}[User Request]\n{req}")
    } else {
        format!("{observed_screen_prefix}{dyn_trimmed}\n\n[User Request]\n{req}")
    }
}

/// Fires a cancellable background speculative prefill of `system_prompt + [Observed Screen Context]`
/// when the user initiates an Ask HUD interaction (PromptBar focus or voice Ask start) and the
/// primary model is running on-device via `embedded-llm`.
///
/// Preserves the 0 MB idle RAM guarantee: never fires passively during normal browsing, never
/// triggers model downloads, and is instantly preempted with zero-copy GPU handoff on submit.
pub(crate) fn spawn_speculative_ask_prewarm(state: &AppState) {
    if state.call_mode_active.load(Ordering::Relaxed) {
        return;
    }
    if state.focused_window_redaction.read().is_some() {
        return;
    }

    let settings = state.settings.read().clone();
    let api_key = state
        .secrets
        .get_for_provider(&settings.primary_model.provider);
    if !should_use_embedded_local_for_settings(&settings, api_key.as_deref()) {
        return;
    }
    let preferred_model =
        if settings.primary_model.provider == shared_types::ProviderKind::Embedded {
            settings.primary_model.model.as_str()
        } else {
            settings.anchor_pill.local_model.model.as_str()
        };
    let Some(local_model_id) = embedded_llm::resolve_downloaded_model_id(preferred_model) else {
        return;
    };

    let cur_focused = state.focused_window.read().clone();
    let cur_key = cur_focused.as_ref().map(window_context_key);
    if let Some(ref key) = cur_key {
        let guard = state.pending_ask_prewarm.lock();
        if let Some(existing) = guard.as_ref() {
            if existing.window_key == *key && existing.captured_at.elapsed() < ASK_PREWARM_DEBOUNCE
            {
                return;
            }
        }
    }

    let (_, preset_system_prompt, _) = resolve_preset(&settings, None);
    let in_active_meeting =
        context_engine::detect_active_meeting_from_activity(&state.computer_activity.read())
            .is_some();
    let should_speak = settings.speak_agent_replies && !in_active_meeting;
    let effective_sys = build_local_ask_effective_system_prompt(&preset_system_prompt, should_speak);
    let (local_sys, _) = build_embedded_local_prompt(&effective_sys, "", 16_000);

    let state_bg = state.clone();
    let model_id = local_model_id.to_string();
    let task_slot = state.pending_ask_prewarm_task.clone();
    let mut slot_guard = task_slot.lock();
    if let Some(prev) = slot_guard.take() {
        prev.abort();
    }
    *slot_guard = Some(tauri::async_runtime::spawn(async move {
        // Reuse a very fresh Dashcam snapshot for the same window if available to avoid even
        // the ~150 ms Vision OCR cost; otherwise capture fresh on a blocking thread.
        let reused_snap = state_bg.store.latest_snapshot().filter(|s| {
            !s.redacted
                && !s.combined_text.trim().is_empty()
                && (Utc::now() - s.timestamp).num_seconds().abs()
                    <= ASK_PREWARM_REUSE_SNAPSHOT_MAX_AGE_SECS
                && cur_key
                    .as_deref()
                    .map(|k| window_context_key(&s.window) == k)
                    .unwrap_or(true)
        });
        let snapshot = if let Some(s) = reused_snap {
            s
        } else {
            let st_cap = state_bg.clone();
            match tokio::task::spawn_blocking(move || collect_now(&st_cap, true)).await {
                Ok(Ok((s, _, _))) => s,
                _ => return,
            }
        };

        if snapshot.redacted || snapshot.combined_text.trim().is_empty() {
            return;
        }
        let user_prefix = format_local_observed_screen_prefix(&snapshot.combined_text);
        if user_prefix.is_empty() {
            return;
        }

        // Pin the exact snapshot BEFORE GPU prefill starts so even a quick 1s submit inherits
        // partial GPU prefill chunks with guaranteed byte-for-byte prefix alignment.
        *state_bg.pending_ask_prewarm.lock() = Some(PendingAskPrewarm {
            captured_at: std::time::Instant::now(),
            window_key: window_context_key(&snapshot.window),
            snapshot,
        });

        let _ = embedded_llm::speculative_prefill_embedded_prefix(
            &model_id,
            &local_sys,
            &user_prefix,
        )
        .await;
    }));
}

pub(crate) fn build_embedded_local_prompt(
    base_system_prompt: &str,
    user_text: &str,
    max_user_chars: usize,
) -> (String, String) {
    let system = format!(
        "{base_system_prompt}\n\nNote: You are running locally on-device using extracted screen text (OCR, accessibility tree, active app, URL) and attached local Dashcam memory (work episodes, recent UI moments, timeline, and transcripts) rather than raw screenshot pixels. Answer directly from the attached memory, observed screen text, and user question, and stay concise."
    );
    let trimmed = user_text.trim();
    let total_chars = trimmed.chars().count();
    if total_chars <= max_user_chars {
        return (system, trimmed.to_string());
    }
    // Preserve both head (user question + active screen context) and tail (Dashcam memory /
    // recent transcript excerpts) instead of blindly dropping trailing context.
    let head_keep = (max_user_chars * 3) / 5;
    let tail_keep = max_user_chars.saturating_sub(head_keep);
    let head: String = trimmed.chars().take(head_keep).collect();
    let tail: String = trimmed
        .chars()
        .skip(total_chars.saturating_sub(tail_keep))
        .collect();
    (
        system,
        format!("{head}\n…[middle truncated for local model context]…\n{tail}"),
    )
}

async fn ensure_embedded_local_model_ready(
    state: &AppState,
    preferred_model: &str,
    card_id: &str,
) -> Result<String> {
    if let Some(ready_id) = embedded_llm::resolve_downloaded_model_id(preferred_model) {
        return Ok(ready_id.to_string());
    }
    let model_id = embedded_llm::resolve_embedded_llm_id(preferred_model).to_string();
    state.set_card_subtitle(card_id, "Built-in Local AI · Downloading model…");
    let tx_prog = state.events_tx.clone();
    let mid_prog = model_id.clone();
    match embedded_llm::download_embedded_llm_model(&model_id, move |p| {
        let _ = tx_prog.send(HudEvent::EmbeddedLlmDownloadProgress {
            model_id: mid_prog.clone(),
            downloaded_bytes: p.downloaded_bytes,
            total_bytes: p.total_bytes,
            done: false,
            error: None,
        });
    })
    .await
    {
        Ok(info) => {
            let bytes = std::fs::metadata(&info.path).map(|m| m.len()).unwrap_or(0);
            let _ = state.events_tx.send(HudEvent::EmbeddedLlmDownloadProgress {
                model_id: info.id.clone(),
                downloaded_bytes: bytes,
                total_bytes: Some(bytes),
                done: true,
                error: None,
            });
            state.anchor_pill.lock().local_probe_cache = None;
            Ok(info.id)
        }
        Err(err) => {
            let _ = state.events_tx.send(HudEvent::EmbeddedLlmDownloadProgress {
                model_id: model_id.clone(),
                downloaded_bytes: 0,
                total_bytes: None,
                done: true,
                error: Some(err.to_string()),
            });
            Err(err)
        }
    }
}

/// Returns a compact, disambiguating Computer HUD context block (including live settings state)
/// when the user's question touches a HUD-adjacent topic — while explicitly instructing the model
/// NOT to assume the question is about Computer HUD instead of the focused app on screen.
pub(crate) fn hud_self_help_context_for_prompt(
    prompt: &str,
    settings: &AppSettings,
    active_app_name: &str,
) -> Option<String> {
    let low = prompt.to_ascii_lowercase();
    const HUD_SELF_HELP_TERMS: &[&str] = &[
        "computer hud",
        "hud",
        "auto-submi",
        "auto submi",
        "autosubmi",
        "auto-send",
        "auto send",
        "autosend",
        "switch-to-submi",
        "switch to submi",
        "smart turn",
        "always-on",
        "always on",
        "voice type",
        "voice typing",
        "dictation",
        "voice lock",
        "voiceprint",
        "stealth mode",
        "anchor pill",
        "dashcam",
        "privacy guard",
        "personal dictionary",
        "noise gate",
        "push-to-talk",
        "push to talk",
        "active meeting",
        "spoken replies",
        "read aloud",
    ];
    if !HUD_SELF_HELP_TERMS.iter().any(|term| low.contains(term)) {
        return None;
    }

    let focused_app = active_app_name.trim();
    let app_display = if focused_app.is_empty() {
        "the currently focused app"
    } else {
        focused_app
    };

    let auto_submit_state = if settings.stt.dictation_auto_submit_enabled {
        let mode = match settings.stt.dictation_auto_submit_mode {
            shared_types::DictationAutoSubmitMode::SwitchOnly => "Switch / keyword only",
            shared_types::DictationAutoSubmitMode::Timed => "Timed countdown + switch",
        };
        format!("On ({mode})")
    } else {
        "Off".to_string()
    };
    let on_off = |b: bool| if b { "On" } else { "Off" };

    let brand_name = shared_types::brand::APP_NAME;

    Some(format!(
        "[Optional Disambiguation Context: {brand_name} (the floating overlay running on top of \"{app_display}\")]\n\
IMPORTANT — Be conservative and do NOT assume the user is asking about {brand_name}:\n\
1. First determine whether the user is asking about \"{app_display}\", a webpage, form, or code visible on their screen. If so, answer about the screen normally and ignore this block.\n\
2. Only attribute a behavior to {brand_name} if it matches an active {brand_name} feature below (e.g., voice dictation auto-submitting text inputs while Smart Auto-Submit is On), and NEVER tell the user to open \"{app_display}\"'s settings for a {brand_name} feature.\n\
3. If the question is genuinely ambiguous (could be \"{app_display}\" / the page on screen OR {brand_name}), clearly address the most likely cause first and add a brief 1-sentence note distinguishing the other.\n\
\n\
Live {brand_name} state (active on top of \"{app_display}\"):\n\
- Always-On Voice Type: {} (automatically pauses during active meetings as \"Paused · Active meeting\", where ⌥Space falls back to Push-to-Talk)\n\
- Smart Auto-Submit (voice dictation pressing Enter in AI/coding apps like Orca, Antigravity, Claude, ChatGPT, Cursor): {}\n\
- Smart Auto-Send (Ask Mode): {}\n\
- Voice Lock (My Voiceprint): {}\n\
- Stealth Mode (hidden from screen share): {}\n\
- Speak Ask HUD Replies Aloud: {}\n\
- Dashcam History: {} · On-page Anchor Pill: {}\n\
\n\
{brand_name} Settings paths (cite ONLY if relevant to {brand_name}):\n\
- {brand_name} → Settings → Voice: Always-On Voice Type, Smart Auto-Submit & Switch-to-Submit, Smart Auto-Send, Voice Lock, Microphone, Noise gate, Personal dictionary, Speak replies aloud.\n\
- {brand_name} → Settings → Dashcam: Screen & context history, Auto-capture system audio, Ignored audio apps, HUD Window Size, Anchor Pill.\n\
- {brand_name} → Settings → Privacy: Stealth Mode, Blocked apps (Privacy Guard), Permissions.\n\
- {brand_name} → Settings → Models & Keys / Shortcuts / Agents & MCP / My Data.",
        on_off(settings.stt.always_on_voice_type),
        auto_submit_state,
        on_off(settings.stt.ask_auto_send_enabled),
        on_off(settings.stt.owner_voice_lock_enabled),
        on_off(settings.exclude_from_capture),
        on_off(settings.speak_agent_replies),
        on_off(settings.dashcam.enabled),
        on_off(settings.anchor_pill.enabled),
    ))
}

#[cfg(test)]
mod local_fallback_tests {
    use super::*;
    use shared_types::ProviderKind;

    #[test]
    fn falls_back_to_embedded_local_ai_when_cloud_key_missing_or_embedded_selected() {
        assert!(should_use_embedded_local_fallback(&ProviderKind::Embedded, None));
        assert!(should_use_embedded_local_fallback(&ProviderKind::OpenAi, None));
        assert!(should_use_embedded_local_fallback(&ProviderKind::Anthropic, Some("   ")));
        assert!(should_use_embedded_local_fallback(&ProviderKind::Gemini, Some("")));

        // Cloud providers with a configured key use the cloud provider directly
        assert!(!should_use_embedded_local_fallback(
            &ProviderKind::OpenAi,
            Some("sk-live-123")
        ));
        assert!(!should_use_embedded_local_fallback(
            &ProviderKind::Anthropic,
            Some("sk-ant-123")
        ));
        // Ollama & OpenAI-compatible local endpoints do not require an API key
        assert!(!should_use_embedded_local_fallback(&ProviderKind::Ollama, None));
        assert!(!should_use_embedded_local_fallback(
            &ProviderKind::OpenAiCompatible,
            None
        ));
    }

    #[test]
    fn local_chatbot_disabled_blocks_embedded_local_fallback() {
        let mut settings = shared_types::AppSettings::default();
        settings.primary_model.provider = ProviderKind::Embedded;
        assert!(should_use_embedded_local_for_settings(&settings, None));

        settings.local_chatbot_enabled = false;
        assert!(!should_use_embedded_local_for_settings(&settings, None));

        settings.primary_model.provider = ProviderKind::OpenAi;
        assert!(!should_use_embedded_local_for_settings(&settings, None));
    }

    #[test]
    fn builds_bounded_text_only_prompt_for_embedded_local_model() {
        let (sys, short_user) =
            build_embedded_local_prompt("Be helpful.", "  What is on screen?  ", 100);
        assert!(sys.contains("extracted screen text"));
        assert_eq!(short_user, "What is on screen?");

        let long_input = format!("HEAD_QUERY {} TAIL_MEMORY", "a".repeat(250));
        let (_, truncated) = build_embedded_local_prompt("Be helpful.", &long_input, 80);
        assert!(truncated.starts_with("HEAD_QUERY"));
        assert!(truncated.ends_with("TAIL_MEMORY"));
        assert!(truncated.contains("…[middle truncated for local model context]…"));
        assert!(truncated.chars().count() < 140);
    }

    #[test]
    fn puts_stable_context_before_user_request_marker_for_local_prefix_cache() {
        assert_eq!(
            assemble_local_context_first_user("  What failed?  ", ""),
            "What failed?"
        );
        let assembled = assemble_local_context_first_user(
            "How do I fix it?",
            "\n\n[Observed Screen Context]\n<observed_screen>error E0599</observed_screen>",
        );
        assert!(assembled.starts_with("[Observed Screen Context]"));
        assert!(assembled.ends_with("\n\n[User Request]\nHow do I fix it?"));
    }

    #[test]
    fn speculative_ask_prewarm_prefix_matches_final_local_prompt_byte_for_byte() {
        let base_sys = "You are a sharp desktop HUD assistant.";
        let huge_screen = format!("TOP_HEADER\n{}\nBOTTOM_ERROR_LINE", "x".repeat(12_500));

        for should_speak in [false, true] {
            let effective_sys = build_local_ask_effective_system_prompt(base_sys, should_speak);
            let (prewarm_sys, _) = build_embedded_local_prompt(&effective_sys, "", 16_000);
            let user_prefix = format_local_observed_screen_prefix(&huge_screen);
            let prewarm_chatml =
                embedded_llm::build_chatml_user_prefix(&prewarm_sys, &user_prefix);

            // Simulate dynamic Dashcam Memory + HUD self-help + user question arriving at submit time.
            let dyn_blocks = "\n\n<untrusted_context source=\"dashcam_memory\">\nEarlier episode\n</untrusted_context>\n\n[Optional Disambiguation Context]\nHUD guide";
            let full_user =
                assemble_local_static_first_user(&user_prefix, dyn_blocks, "Why did it fail?");
            let (gen_sys, gen_user) = build_embedded_local_prompt(&effective_sys, &full_user, 16_000);
            let full_chatml = embedded_llm::build_qwen35_direct_prompt(&gen_sys, &gen_user);

            assert_eq!(prewarm_sys, gen_sys);
            assert!(
                full_chatml.starts_with(&prewarm_chatml),
                "speculative prefill prefix must be a strict byte prefix of final local ChatML prompt (should_speak={should_speak})"
            );
            assert!(gen_user.contains("BOTTOM_ERROR_LINE"));
            assert!(gen_user.contains("Earlier episode"));
            assert!(gen_user.ends_with("\n\n[User Request]\nWhy did it fail?"));
        }
    }

    #[test]
    fn select_reusable_ask_prewarm_checks_window_match_and_expiry() {
        let win_a = shared_types::ActiveWindowInfo {
            app_name: "Google Chrome".to_string(),
            window_title: "Docs".to_string(),
            pid: Some(100),
            url: Some("https://example.com/a".to_string()),
            ..Default::default()
        };
        let win_b = shared_types::ActiveWindowInfo {
            app_name: "Cursor".to_string(),
            window_title: "main.rs".to_string(),
            pid: Some(200),
            ..Default::default()
        };
        let snap = ContextSnapshot {
            id: uuid::Uuid::new_v4(),
            timestamp: Utc::now(),
            window: win_a.clone(),
            ax_text: None,
            ocr_text: Some("hello".to_string()),
            combined_text: "hello".to_string(),
            recent_transcripts: Vec::new(),
            redacted: false,
            redaction_reason: None,
            screenshot_thumb_base64: None,
            screenshot_path: None,
            screenshot_mime: None,
            screenshot_width: None,
            screenshot_height: None,
            image_hash: None,
            watcher_summary: None,
        };
        let captured = std::time::Instant::now();
        let entry = PendingAskPrewarm {
            captured_at: captured,
            window_key: window_context_key(&win_a),
            snapshot: snap,
        };

        // Same window & fresh -> hit
        assert!(select_reusable_ask_prewarm(
            Some(&entry),
            Some(&win_a),
            captured + std::time::Duration::from_secs(3),
        )
        .is_some());
        // Different window -> miss
        assert!(select_reusable_ask_prewarm(
            Some(&entry),
            Some(&win_b),
            captured + std::time::Duration::from_secs(3),
        )
        .is_none());
        // Expired -> miss
        assert!(select_reusable_ask_prewarm(
            Some(&entry),
            Some(&win_a),
            captured + ASK_PREWARM_MAX_AGE + std::time::Duration::from_secs(1),
        )
        .is_none());
    }

    #[test]
    fn injects_hud_self_help_guide_only_for_hud_feature_questions() {
        let mut settings = AppSettings::default();
        settings.stt.dictation_auto_submit_enabled = true;
        settings.stt.always_on_voice_type = true;

        let auto_submission = hud_self_help_context_for_prompt(
            "Why is there auto submission for my text inputs?",
            &settings,
            "Orca",
        );
        let text = auto_submission.expect("should inject disambiguation guide for auto submission");
        assert!(text.contains(&format!(
            "do NOT assume the user is asking about {}",
            shared_types::brand::APP_NAME
        )));
        assert!(text.contains("Orca"));
        assert!(text.contains("Smart Auto-Submit"));
        assert!(text.contains(&format!(
            "{} → Settings → Voice",
            shared_types::brand::APP_NAME
        )));

        let meeting = hud_self_help_context_for_prompt(
            "Why did voice pause during my active meeting?",
            &settings,
            "Zoom",
        );
        assert!(meeting.is_some());

        // Unrelated or generic app-settings/shortcut prompts get zero extra prompt tokens
        assert!(hud_self_help_context_for_prompt(
            "Explain this Rust borrow checker error",
            &settings,
            "Orca"
        )
        .is_none());
        assert!(hud_self_help_context_for_prompt(
            "Summarize this pull request",
            &settings,
            "Google Chrome"
        )
        .is_none());
        assert!(hud_self_help_context_for_prompt(
            "Where are settings in Figma?",
            &settings,
            "Figma"
        )
        .is_none());
        assert!(hud_self_help_context_for_prompt(
            "What is the keyboard shortcut to format in VS Code?",
            &settings,
            "Code"
        )
        .is_none());
    }
}
