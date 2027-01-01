//! Background workers (Whisper preload/eviction, watcher, audio/window pollers), tray menu, and global hotkeys.

use crate::*;

pub(crate) fn emit_whisper_download_progress(
    events_tx: &broadcast::Sender<HudEvent>,
    progress: DownloadProgress,
    update_voice_banner: bool,
) {
    let _ = events_tx.send(HudEvent::WhisperDownloadProgress {
        model_id: progress.model_id.clone(),
        downloaded_bytes: progress.downloaded_bytes,
        total_bytes: progress.total_bytes,
        done: progress.done,
        error: None,
    });

    if update_voice_banner {
        let engine_label = if is_parakeet_model_id(&progress.model_id) {
            "Parakeet"
        } else {
            "Whisper"
        };
        let msg = if progress.done {
            format!("Transcribing with {engine_label}...")
        } else if let Some(total) = progress.total_bytes.filter(|&t| t > 0) {
            let pct = ((progress.downloaded_bytes as f64 / total as f64) * 100.0).min(100.0);
            format!("Downloading {engine_label} ({pct:.0}%)...")
        } else {
            let mb = progress.downloaded_bytes as f64 / (1024.0 * 1024.0);
            format!("Downloading {engine_label} ({mb:.1} MB)...")
        };
        let _ = events_tx.send(HudEvent::VoiceStateChanged {
            state: VoiceState::Transcribing,
            level: 0.0,
            message: Some(msg),
        });
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn is_macos_bundle_path(target: &std::path::Path) -> bool {
    let Some(ext) = target.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "app"
            | "pkg"
            | "mpkg"
            | "bundle"
            | "prefpane"
            | "workflow"
            | "action"
            | "plugin"
            | "component"
            | "kext"
            | "framework"
            | "xpc"
            | "scptd"
            | "appex"
    )
}

pub(crate) fn is_safe_direct_open_file(target: &std::path::Path) -> bool {
    let Some(ext) = target.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "md" | "txt"
            | "json"
            | "jsonl"
            | "log"
            | "wav"
            | "jpg"
            | "jpeg"
            | "png"
            | "webp"
            | "pdf"
    )
}

pub(crate) fn open_or_reveal_path_blocking(target: &std::path::Path, reveal_in_folder: bool) -> Result<(), String> {
    let is_dir = target.is_dir();
    // Never directly execute scripts, apps, bundles, or unknown file types via OS open handlers;
    // force reveal-in-folder for anything outside our read-only data-file allowlist.
    let force_reveal = !is_dir && !is_safe_direct_open_file(target);

    #[cfg(target_os = "macos")]
    {
        // Never pass a macOS bundle (.app/.pkg/.bundle/etc.) directly to `open`, because macOS
        // treats bundles as directories (`is_dir() == true`) and `open <bundle>` executes them.
        let use_reveal =
            is_macos_bundle_path(target) || force_reveal || (reveal_in_folder && !is_dir);
        let status = if use_reveal {
            std::process::Command::new("open")
                .arg("-R")
                .arg(target)
                .status()
        } else {
            std::process::Command::new("open").arg(target).status()
        };
        match status {
            Ok(s) if s.success() => Ok(()),
            Ok(s) => Err(format!("open command exited with {s}")),
            Err(e) => Err(format!("failed to open path: {e}")),
        }
    }
    #[cfg(target_os = "windows")]
    {
        // `explorer.exe` routinely returns exit code 1 even on success; spawn detached cleanly.
        let spawn_res = if force_reveal || (reveal_in_folder && !is_dir) {
            std::process::Command::new("explorer")
                .arg(format!("/select,{}", target.display()))
                .spawn()
        } else {
            std::process::Command::new("explorer").arg(target).spawn()
        };
        spawn_res
            .map(|_| ())
            .map_err(|e| format!("failed to launch explorer: {e}"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let open_target = if force_reveal || (reveal_in_folder && !is_dir) {
            target.parent().unwrap_or(target)
        } else {
            target
        };
        let status = std::process::Command::new("xdg-open")
            .arg(open_target)
            .status();
        match status {
            Ok(s) if s.success() => Ok(()),
            Ok(s) => Err(format!("xdg-open exited with {s}")),
            Err(e) => Err(format!("failed to open path: {e}")),
        }
    }
}

pub(crate) fn shutdown_cleanup(state: &AppState) {
    // Idempotent guard: tray Quit calls `shutdown_cleanup` before `app_handle.exit(0)`, which then
    // also fires `RunEvent::Exit`. Never run shutdown teardown twice on the main thread.
    if state.shutdown_started.swap(true, Ordering::SeqCst) {
        return;
    }

    if let Some(handle) = state.app_handle.lock().clone() {
        crate::window_state::flush_main_window_bounds(&handle);
    }
    if let Some(sid) = state.call_session.lock().begin_drain() {
        state.call_session.lock().finish_drain(sid);
    }
    state.call_mode_active.store(false, Ordering::SeqCst);
    state.call_paused.store(false, Ordering::SeqCst);
    state.call_mic_before_pause.store(false, Ordering::SeqCst);
    state.dashcam_sys_audio_active.store(false, Ordering::SeqCst);
    state.tool_sys_audio_lease_active.store(false, Ordering::SeqCst);
    state
        .tool_supervisor
        .stop_all_bounded(state, std::time::Duration::from_millis(80));
    state.thread_watches.abort_all();
    state.call_mic_active.store(false, Ordering::SeqCst);
    state.meeting_auto_mic_active.store(false, Ordering::SeqCst);
    state.meeting_mic_user_muted.store(false, Ordering::SeqCst);
    state.call_mic_draining_until_epoch.store(0, Ordering::SeqCst);
    state.call_interim_abort.store(true, Ordering::SeqCst);
    state.audio.set_external_sys_rms(0.0);
    if let Some((_, handle)) = state.mcp_server_task.lock().take() {
        handle.abort();
    }
    if let Some(prev) = state.whisper_preload_task.lock().take() {
        prev.abort();
    }
    abort_ask_keyword_listener(state);
    cancel_anchor_pill_dictation(state, false);
    cancel_prompt_bar_dictation(state, false);
    set_ask_send_hotkey_armed(state, false);
    if let Some(prev) = state.live_dictation.lock().take() {
        prev.stop_flag.store(true, Ordering::Relaxed);
        prev.handle.abort();
    }
    crate::anchor_pill::cancel_inflight_ambient_llm(state);
    state.personal_lora.cancel_active();
    {
        let mut rt = state.anchor_pill.lock();
        if let Some(h) = rt.dwell_task.take() {
            h.abort();
        }
        if let Some(h) = rt.ask_task.take() {
            h.abort();
        }
        if let Some(h) = rt.preload_task.take() {
            h.abort();
        }
        if let Some(flag) = rt.active_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
    }
    let _ = crate::voice_flag::cancel_active_voice_flag(state);

    // Record clean exit and release the single-instance lock BEFORE bounded audio/ML teardown so
    // an abrupt OS exit or relaunch never sees a stale crash marker or held lock.
    if let Some(sess) = hud_devtools::crash_recorder::current_crash_session() {
        let _ = state
            .store
            .mark_dev_session_clean_exit(&sess.session_id, chrono::Utc::now().timestamp_millis());
    }
    hud_devtools::crash_recorder::end_crash_recorder_session();
    let _ = state.instance_lock.lock().take();

    // Strictly time-bounded audio & ML teardown: `shutdown_cleanup` runs synchronously on the
    // macOS AppKit main thread inside `NSApplicationWillTerminateNotification`, where blocking
    // >3s causes macOS Dock to mark the app unresponsive and require Force Quit.
    if state.sys_audio.is_active() {
        state
            .sys_audio
            .stop_with_timeout(std::time::Duration::from_millis(150));
    }
    state
        .audio
        .shutdown_fast(std::time::Duration::from_millis(150));
    embedded_llm::shutdown_embedded_llm_fast(std::time::Duration::from_millis(120));
    clear_whisper_cache_bounded(std::time::Duration::from_millis(120));
}

pub(crate) fn spawn_whisper_preload(state: AppState, delay_startup: bool) {
    let stt_cfg = state.settings.read().stt.clone();
    if stt_cfg.provider != SttProviderKind::LocalWhisper {
        return;
    }

    let slot = state.whisper_preload_task.clone();
    let mut guard = slot.lock();
    if let Some(prev) = guard.take() {
        prev.abort();
    }

    let state_bg = state.clone();
    let events_tx = state.events_tx.clone();
    let handle = tauri::async_runtime::spawn(async move {
        let cfg_for_resolve = stt_cfg.clone();
        let to_download = tokio::task::spawn_blocking(move || {
            let (primary_path, primary_needs_dl, primary_id) =
                resolve_whisper_model_target(&cfg_for_resolve);
            let (stream_path, stream_needs_dl, stream_id) =
                resolve_streaming_whisper_model_target(&cfg_for_resolve);
            let mut list: Vec<String> = Vec::new();
            if stream_needs_dl {
                list.push(stream_id);
            }
            if primary_needs_dl && primary_path != stream_path {
                list.push(primary_id);
            }
            list
        })
        .await
        .unwrap_or_default();

        if delay_startup {
            // Warm the compact streaming model quickly (~150ms after launch) when already
            // downloaded so even an immediate first-start dictation hits a hot Metal state.
            let wait_ms = if to_download.is_empty() { 150 } else { 1500 };
            tokio::time::sleep(std::time::Duration::from_millis(wait_ms)).await;
        }
        let mut all_downloads_ok = true;
        for model_id in to_download {
            tracing::info!(model = %model_id, "starting background STT model pre-download");
            let tx = events_tx.clone();
            if let Err(err) = perception_download_whisper_model(&model_id, move |p| {
                emit_whisper_download_progress(&tx, p, false);
            })
            .await
            {
                all_downloads_ok = false;
                tracing::warn!(model = %model_id, %err, "background STT model pre-download failed");
            }
        }
        // Step 1: Pre-warm the fast streaming STT model FIRST so Pass 1 of live dictation
        // has 0ms cold-start latency and never blocks behind a heavier primary polish model.
        let stream_cfg = stt_cfg.clone();
        let _ = tokio::task::spawn_blocking(move || prewarm_streaming_whisper_model(&stream_cfg))
            .await;

        // If the configured model is ready on disk, evict any temporary fallback engine that
        // may have served dictation while the background upgrade download was in flight.
        if all_downloads_ok {
            let evict_cfg = stt_cfg.clone();
            let _ = tokio::task::spawn_blocking(move || evict_unselected_stt_engines(&evict_cfg))
                .await;
        }

        // Step 2: Ensure lightweight CPU helpers (Silero VAD + Smart Turn).
        if let Err(err) = ensure_silero_vad_model().await {
            tracing::warn!(%err, "background Silero VAD model setup skipped (falling back to energy VAD)");
        }
        if stt_cfg.ask_auto_send_enabled || stt_cfg.dictation_auto_submit_enabled {
            if let Err(err) = ensure_smart_turn_model().await {
                tracing::warn!(%err, "background Smart Turn model setup skipped (falling back to linguistic scoring)");
            }
        }

        // Step 3: In Dual-Model mode, pre-warm the larger primary polish model ONLY when dictation
        // is idle so it never acquires Whisper's global load lock or contends on Metal during live
        // speech. Single-model mode (including default Parakeet TDT) is already hot from Step 1.
        if is_dual_model_active(&stt_cfg) {
            while state_bg.audio.is_recording() || state_bg.live_dictation.lock().is_some() {
                tokio::time::sleep(std::time::Duration::from_millis(400)).await;
            }
            let primary_cfg = stt_cfg.clone();
            let _ =
                tokio::task::spawn_blocking(move || prewarm_primary_whisper_model(&primary_cfg))
                    .await;
        }
    });
    *guard = Some(handle);
}

/// Periodically releases idle heavy Metal models (primary Whisper polish model & embedded Qwen
/// LLM) after inactivity so always-on RAM stays low without adding cold-reload latency during
/// active dictation or Anchor Pill sessions. Compact streaming models (<= 250 MB) stay warm while
/// voice capture is armed, and primary Whisper models get a longer 10-minute grace window while
/// Always-On Voice is armed so short reading/coding breaks don't evict pause-polish / final stop.
pub(crate) fn spawn_idle_model_evictor(state: AppState) {
    const CHECK_INTERVAL: std::time::Duration = std::time::Duration::from_secs(30);
    const IDLE_EVICT_AFTER: std::time::Duration = std::time::Duration::from_secs(180);
    const ARMED_WHISPER_EVICT_AFTER: std::time::Duration = std::time::Duration::from_secs(600);

    tauri::async_runtime::spawn(async move {
        let mut ticker = tokio::time::interval(CHECK_INTERVAL);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        ticker.tick().await; // skip immediate startup tick
        loop {
            ticker.tick().await;
            let keep_fast_streaming = {
                let settings = state.settings.read();
                crate::always_on_voice::should_keep_mic_vad_open(
                    settings.stt.enable_vad,
                    settings.stt.always_on_voice_type,
                    state.always_on_voice_muted.load(Ordering::Relaxed),
                    state.call_mic_active.load(Ordering::Relaxed),
                )
            } || state.live_dictation.lock().is_some()
                || state.anchor_pill_dictation.lock().is_some()
                || state.prompt_bar_dictation.lock().is_some()
                || state.ask_keyword_listener.lock().is_some();
            let tier_evict = std::time::Duration::from_secs(
                hardware_tier::cached_hardware_tier()
                    .recommendation
                    .stt_idle_evict_secs,
            );
            let whisper_evict_after = if keep_fast_streaming {
                tier_evict.max(ARMED_WHISPER_EVICT_AFTER)
            } else {
                tier_evict.min(IDLE_EVICT_AFTER)
            };

            let _ = tokio::task::spawn_blocking(move || {
                let _ = evict_idle_whisper_engines(whisper_evict_after, keep_fast_streaming);
                let _ = embedded_llm::evict_idle_embedded_llm_model(IDLE_EVICT_AFTER);
            })
            .await;
        }
    });
}

pub(crate) fn spawn_background_watcher(state: AppState) {
    tauri::async_runtime::spawn(async move {
        let mut trigger_engine = TriggerEngine::default();
        let mut last_privacy_paused = false;

        loop {
            let (dashcam_active, watching, interval_ms) = {
                let s = state.settings.read();
                (
                    s.dashcam.enabled && !s.dashcam.paused,
                    s.watching_enabled,
                    s.watch_interval_ms.clamp(750, 30_000),
                )
            };

            if !dashcam_active && !watching {
                last_privacy_paused = false;
                state.watcher_notify.notified().await;
                continue;
            }

            tokio::select! {
                _ = tokio::time::sleep(std::time::Duration::from_millis(interval_ms)) => {}
                _ = state.watcher_notify.notified() => {
                    continue;
                }
            }

            // Re-check dashcam / watching after sleep so pausing mid-sleep never triggers capture/LLM.
            let (still_capturing, still_watching, rules, use_watcher_model, watcher_model) = {
                let s = state.settings.read();
                let dc = s.dashcam.enabled && !s.dashcam.paused;
                if !dc && !s.watching_enabled {
                    (false, false, Vec::new(), false, s.watcher_model.clone())
                } else {
                    (
                        true,
                        s.watching_enabled,
                        s.trigger_rules.clone(),
                        s.use_watcher_model,
                        s.watcher_model.clone(),
                    )
                }
            };
            if !still_capturing {
                last_privacy_paused = false;
                continue;
            }

            // Yield Dashcam screen capture + Vision GPU/ANE OCR while foreground live dictation
            // or foreground embedded LLM generation holds Metal/GPU priority so background
            // captures never contend with active speech or Ask HUD replies.
            if state.is_dictation_priority_active() || embedded_llm::is_embedded_llm_generating() {
                context_engine::global_pipeline_perf().record_dictation_yield();
                continue;
            }

            let state_cap = state.clone();
            let res = tokio::task::spawn_blocking(move || collect_now(&state_cap, false)).await;
            let Ok(Ok((snapshot, frame, changed))) = res else {
                continue;
            };

            {
                let s = state.settings.read();
                if !(s.dashcam.enabled && !s.dashcam.paused) && !s.watching_enabled {
                    last_privacy_paused = false;
                    continue;
                }
            }

            if snapshot.redacted != last_privacy_paused {
                last_privacy_paused = snapshot.redacted;
                let click_through = state.settings.read().click_through;
                let _ = state.events_tx.send(HudEvent::WatcherStateChanged {
                    watching: still_watching,
                    click_through,
                    paused_for_privacy: snapshot.redacted,
                });
            }

            // Trigger rules only fire when proactive Watching is explicitly enabled;
            // always-on Dashcam capture stays silent and zero-LLM-cost.
            if !still_watching || !changed || snapshot.redacted {
                continue;
            }

            let now = Utc::now();
            let matches = trigger_engine.evaluate(&snapshot, &rules, now);
            let mut cached_frame_b64: Option<Option<String>> = None;
            let frame_mime = frame
                .as_ref()
                .map(|f| f.mime_type.clone())
                .unwrap_or_else(|| "image/jpeg".to_string());

            for m in matches {
                let mut should_fire = true;
                if m.needs_watcher_llm {
                    if !use_watcher_model {
                        should_fire = false;
                    } else {
                        if cached_frame_b64.is_none() {
                            let b64 = if let Some(f) = frame.clone() {
                                tokio::task::spawn_blocking(move || f.to_base64())
                                    .await
                                    .ok()
                            } else {
                                None
                            };
                            cached_frame_b64 = Some(b64);
                        }
                        let watcher_prompt = m.rule.watcher_prompt.clone().unwrap_or_else(|| {
                            "Reply YES if something actionable or a new question appeared on screen; otherwise NO.".to_string()
                        });
                        let msg = VisionMessage {
                            system_prompt: format!(
                                "You are an ultra-concise screen-change classifier. Reply only YES or NO followed by a 1-sentence reason.\n\n{}",
                                shared_types::redact::UNTRUSTED_CONTEXT_SYSTEM_GUARD
                            ),
                            user_text: format!(
                                "{watcher_prompt}\n\n[Screen Context]\n{}",
                                shared_types::redact::wrap_untrusted_context(
                                    "screen_context",
                                    &snapshot.combined_text,
                                )
                            ),
                            image_base64: cached_frame_b64.as_ref().and_then(|o| o.clone()),
                            image_mime: frame_mime.clone(),
                        };
                        let key = state.secrets.get_for_provider(&watcher_model.provider);
                        match complete_once(&watcher_model, key.as_deref(), &msg).await {
                            Ok(reply) => {
                                should_fire = reply.trim().to_uppercase().starts_with("YES");
                            }
                            Err(err) => {
                                tracing::warn!(%err, "Tier 1 watcher model failed; skipping trigger");
                                should_fire = false;
                            }
                        }
                    }
                }

                if !should_fire || !state.settings.read().watching_enabled {
                    continue;
                }

                trigger_engine.mark_fired(&m.rule.id, now);
                let _ = state.events_tx.send(HudEvent::TriggerFired {
                    rule_id: m.rule.id.clone(),
                    rule_name: m.rule.name.clone(),
                    snapshot_id: snapshot.id,
                    reason: m.reason.clone(),
                });

                if let Some(webhook) = m.rule.webhook_url.as_deref().filter(|s| !s.trim().is_empty()) {
                    let url = webhook.to_string();
                    let mut snap_clone = snapshot.clone();
                    snap_clone.screenshot_thumb_base64 = None;
                    let rule_name = m.rule.name.clone();
                    tauri::async_runtime::spawn(async move {
                        let _ = fire_webhook(
                            &url,
                            json!({
                                "event": "trigger.fired",
                                "rule": rule_name,
                                "snapshot": snap_clone
                            }),
                        )
                        .await;
                    });
                }

                spawn_route_prompt_with_capture(
                    state.clone(),
                    Some(m.rule.action_prompt.clone()),
                    m.rule.preset_id.clone(),
                    m.rule.target_override.clone(),
                    Some(format!("Trigger: {}", m.rule.name)),
                    format!("trigger:{}", m.rule.id),
                    Some((snapshot.clone(), frame.clone())),
                    Vec::new(),
                    None,
                );
                // Fire at most one primary-LLM trigger per tick so rule #2 never aborts rule #1's stream.
                break;
            }
        }
    });
}

pub(crate) fn spawn_audio_level_poller(state: AppState) {
    tauri::async_runtime::spawn(async move {
        let mut tick: u64 = 0;
        let mut last_sys_status_msg: Option<String> = None;
        let mut was_reconnecting = false;
        let mut last_voice_level: f32 = -1.0;
        let mut last_enroll_active = false;
        let mut last_call_level: f32 = -1.0;
        let mut last_call_mic = false;
        let mut last_call_auto = false;
        loop {
            let recording =
                state.audio.is_recording() && !state.is_current_voice_session_stopping();
            let sys_session_active = state.is_any_system_audio_session_active();
            if !recording && !sys_session_active {
                last_sys_status_msg = None;
                was_reconnecting = false;
                last_voice_level = -1.0;
                last_call_level = -1.0;
                if last_enroll_active {
                    last_enroll_active = false;
                    if let Some(app) = state.app_handle.lock().clone() {
                        let _ = app.emit("owner-voice-level", 0.0_f32);
                    }
                }
                state.audio.set_external_sys_rms(0.0);
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                continue;
            }

            tokio::time::sleep(std::time::Duration::from_millis(65)).await;
            tick = tick.wrapping_add(1);
            let enroll_active = state.audio.is_recording()
                && !state.is_current_voice_session_stopping()
                && state.owner_enroll_capture_active.load(Ordering::Relaxed);
            if enroll_active {
                last_voice_level = -1.0;
                last_enroll_active = true;
                let level = state.audio.current_level();
                if let Some(app) = state.app_handle.lock().clone() {
                    let _ = app.emit("owner-voice-level", level);
                }
            } else {
                if last_enroll_active {
                    last_enroll_active = false;
                    if let Some(app) = state.app_handle.lock().clone() {
                        let _ = app.emit("owner-voice-level", 0.0_f32);
                    }
                }
                if state.audio.is_recording()
                    && !state.is_current_voice_session_stopping()
                    && state.voice_flag.lock().is_none()
                {
                    let level = state.audio.current_level();
                    // Skip redundant silent 15 Hz VoiceStateChanged IPC events during quiet pauses.
                    if (level - last_voice_level).abs() >= 0.01 {
                        last_voice_level = level;
                        if state.anchor_pill_dictation.lock().is_some() {
                            if let Some(app) = state.app_handle.lock().clone() {
                                crate::anchor_pill::emit_anchor_voice(
                                    &app,
                                    &crate::anchor_pill::AnchorPillVoicePayload {
                                        state: "listening".to_string(),
                                        level: Some(level),
                                        partial_text: None,
                                        final_text: None,
                                        message: None,
                                    },
                                );
                            }
                        } else {
                            let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                                state: VoiceState::Listening,
                                level,
                                message: None,
                            });
                        }
                    }
                } else {
                    last_voice_level = -1.0;
                }
            }
            if tick.is_multiple_of(2) && state.is_any_system_audio_session_active() {
                let sys_status = state.sys_audio.status();
                let mic_on = state.call_mic_active.load(Ordering::Relaxed);
                let auto_on = state.call_auto_answer.load(Ordering::Relaxed);
                let sys_level = state.sys_audio.current_level();
                // Feed live speaker RMS into mic VAD for dynamic acoustic ducking whenever
                // system audio is active (covers both Record mic and Always-On Voice standby VAD
                // so YouTube/meeting speaker bleed doesn't falsely wake dictation).
                state.audio.set_external_sys_rms(sys_level);
                let level = sys_level.max(if mic_on { state.audio.current_level() } else { 0.0 });

                let status_msg = if let Some((attempt, max_attempts)) = sys_status.reconnecting {
                    was_reconnecting = true;
                    Some(format!(
                        "Reconnecting system audio ({attempt}/{max_attempts})..."
                    ))
                } else if !sys_status.active {
                    was_reconnecting = false;
                    let detail = sys_status
                        .last_error
                        .as_deref()
                        .unwrap_or("system audio stream stopped");
                    Some(format!(
                        "Call audio error: {detail} — re-toggle Record mode to resume"
                    ))
                } else if was_reconnecting {
                    was_reconnecting = false;
                    Some("System audio reconnected".to_string())
                } else {
                    None
                };

                let status_changed = status_msg.is_some() && status_msg != last_sys_status_msg;
                if status_msg.is_none() {
                    last_sys_status_msg = None;
                } else if status_changed {
                    last_sys_status_msg = status_msg.clone();
                }

                // Skip redundant silent CallStateChanged IPC emits when level & flags haven't changed.
                if status_changed
                    || (level - last_call_level).abs() >= 0.01
                    || mic_on != last_call_mic
                    || auto_on != last_call_auto
                {
                    last_call_level = level;
                    last_call_mic = mic_on;
                    last_call_auto = auto_on;
                    emit_call_state(
                        &state,
                        level,
                        if status_changed { status_msg } else { None },
                    );
                }
            } else if tick.is_multiple_of(2) {
                state.audio.set_external_sys_rms(0.0);
            }
        }
    });
}

/// Preserves previously enriched granular sub-context (`context_label` / `context_key`) when a
/// poll for the exact same non-redacted `(pid, app_name, window_title, url)` transiently misses
/// enrichment (e.g. brief CLI/AX timeout), preventing focused-context flicker in the HUD.
pub(crate) fn preserve_granular_context_on_transient_miss(
    prev: Option<&shared_types::ActiveWindowInfo>,
    next: &mut shared_types::ActiveWindowInfo,
) {
    let Some(prev) = prev else {
        return;
    };
    if next.context_key.is_some() || next.context_label.is_some() {
        return;
    }
    let same_window = prev.pid == next.pid
        && prev.app_name == next.app_name
        && prev.window_title == next.window_title
        && prev.url == next.url;
    if same_window {
        next.context_label = prev.context_label.clone();
        next.context_key = prev.context_key.clone();
    }
}

pub(crate) fn spawn_focused_window_poller(state: AppState) {
    struct PendingContextLog {
        window: shared_types::ActiveWindowInfo,
        ctx_key: String,
        trigger: String,
        clicked_label: Option<String>,
        ready_at: tokio::time::Instant,
    }

    type FocusedWindowKey = (
        Option<u32>,
        String,
        String,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
        bool,
    );

    tauri::async_runtime::spawn(async move {
        let mut interaction_rx = start_interaction_monitor();
        let mut last_key: Option<FocusedWindowKey> = None;
        let mut last_logged_ctx_key: Option<String> = None;
        let mut last_logged_display: Option<String> = None;
        let mut current_redacted = false;
        let mut last_enricher_id: Option<&'static str> = None;
        let mut pending_log: Option<PendingContextLog> = None;
        let mut recent_trigger: Option<(String, Option<String>, tokio::time::Instant)> = None;
        let mut followup_check_at: Option<tokio::time::Instant> = None;
        let mut moment_burst_task: Option<tauri::async_runtime::JoinHandle<()>> = None;
        let mut run_now = true;

        loop {
            if run_now {
                run_now = false;
                let privacy = state.settings.read().privacy.clone();
                let need_url =
                    !privacy.blocked_url_patterns.is_empty() || privacy.pause_on_incognito;
                let win_res = tokio::task::spawn_blocking(move || {
                    let (mut win, window_id) =
                        perception::window::inspect_focused_window_for_privacy_with_id(need_url);
                    if perception::is_secure_event_input_enabled() {
                        crate::scrub_sensitive_window_fields(&mut win);
                        return (
                            win,
                            Some("Secure Event Input active (password or protected input)".to_string()),
                        );
                    }
                    let (mut scrubbed, redaction_reason) = scrub_window_if_redacted(win, &privacy);
                    if redaction_reason.is_none() {
                        if let Some(wid) = window_id {
                            perception::window::enrich_granular_context_with_window_id(
                                &mut scrubbed,
                                Some(wid),
                            );
                        } else {
                            enrich_granular_context(&mut scrubbed);
                        }
                        // Re-check privacy in case AX/URL enrichment discovered a blocked URL or child process.
                        let (rechecked, recheck_reason) =
                            scrub_window_if_redacted(scrubbed, &privacy);
                        (rechecked, recheck_reason)
                    } else {
                        (scrubbed, redaction_reason)
                    }
                })
                .await;

                if let Ok((mut scrubbed, redaction_reason)) = win_res {
                    if !scrubbed.app_name.trim().is_empty()
                        || !scrubbed.window_title.trim().is_empty()
                    {
                        let redacted = redaction_reason.is_some();
                        if !redacted {
                            let prev_focused = state.focused_window.read().clone();
                            preserve_granular_context_on_transient_miss(
                                prev_focused.as_ref(),
                                &mut scrubbed,
                            );
                        }
                        let now_enricher = matched_context_enricher_id(&scrubbed);
                        if now_enricher.is_some() && now_enricher != last_enricher_id {
                            // Switching INTO an app backed by a cached context enricher adapter:
                            // force-refresh its cached workspace/tab immediately and schedule a
                            // quick follow-up read.
                            invalidate_context_enricher_for(&scrubbed);
                            followup_check_at = Some(
                                tokio::time::Instant::now()
                                    + std::time::Duration::from_millis(420),
                            );
                        }
                        last_enricher_id = now_enricher;
                        current_redacted = redacted;
                        state.audio.set_dev_ring_privacy_paused(redacted);
                        let key = (
                            scrubbed.pid,
                            scrubbed.app_name.clone(),
                            scrubbed.window_title.clone(),
                            scrubbed.url.clone(),
                            scrubbed.context_label.clone(),
                            scrubbed.context_key.clone(),
                            scrubbed.focused_element_label.clone(),
                            scrubbed.active_child_process.clone(),
                            redacted,
                        );
                        if last_key.as_ref() != Some(&key) {
                            *state.focused_window.write() = Some(scrubbed.clone());
                            *state.focused_window_redaction.write() = redaction_reason.clone();
                            if !redacted {
                                if let Some(media_scope) = extract_media_source_scope(&scrubbed) {
                                    let scope_changed = {
                                        let mut active = state.active_media_scope.write();
                                        if active.as_ref().map(|s| s.key.as_str())
                                            != Some(media_scope.key.as_str())
                                        {
                                            *active = Some(media_scope.clone());
                                            true
                                        } else {
                                            false
                                        }
                                    };
                                    if scope_changed {
                                        state
                                            .call_diarizer
                                            .lock()
                                            .set_source_scope(Some(media_scope.key.clone()));
                                        tracing::info!(
                                            media_scope = %media_scope.key,
                                            media_label = media_scope.label.as_deref().unwrap_or(""),
                                            "Detected new video/media source; isolated transcript speaker scope"
                                        );
                                    }
                                }
                            }
                            if !redacted && scrubbed.pid != Some(std::process::id()) {
                                let now_ms = state.app_boot_instant.elapsed().as_millis() as u64;
                                state.recent_windows.lock().record(scrubbed.clone(), now_ms);
                            }
                            let _ = state.events_tx.send(HudEvent::FocusedWindowChanged {
                                window: Box::new(scrubbed.clone()),
                                redacted,
                                redaction_reason,
                            });
                            crate::anchor_pill::on_focused_window_changed(
                                &state,
                                &scrubbed,
                                redacted,
                            );
                            if !redacted {
                                crate::attention::handle_focused_window_changed(&state, &scrubbed);
                                crate::attention::check_undo_auto_next_jump(&state, &scrubbed);
                                crate::work_context::handle_focused_window_changed(&state, &scrubbed);
                            }
                            last_key = Some(key);

                            // Stage a dwell-debounced Activity Log entry on non-redacted context switches.
                            if !redacted {
                                let ctx_key = scrubbed
                                    .context_key
                                    .clone()
                                    .unwrap_or_else(|| {
                                        format!("app:{}", scrubbed.app_name.trim().to_lowercase())
                                    });
                                let display = format_window_context_display(&scrubbed);
                                if last_logged_ctx_key.is_none() {
                                    // Baseline initial startup window without creating a fake switch card.
                                    last_logged_ctx_key = Some(ctx_key);
                                    last_logged_display = Some(display);
                                } else if last_logged_ctx_key.as_deref() != Some(ctx_key.as_str()) {
                                    let now = tokio::time::Instant::now();
                                    let (trigger, clicked_label) = if let Some((prog_trig, prog_lbl)) =
                                        state.thread_watches.take_recent_programmatic_focus_trigger(
                                            std::time::Duration::from_secs(3),
                                        )
                                    {
                                        spawn_ui_moment_burst(
                                            &state,
                                            &mut moment_burst_task,
                                            context_engine::CaptureTrigger::programmatic(
                                                prog_trig,
                                                prog_lbl.clone(),
                                            ),
                                            &[120],
                                        );
                                        (prog_trig.to_string(), prog_lbl)
                                    } else {
                                        recent_trigger
                                            .as_ref()
                                            .filter(|(_, _, ts)| {
                                                now.saturating_duration_since(*ts)
                                                    <= std::time::Duration::from_secs(2)
                                            })
                                            .map(|(t, lbl, _)| (t.clone(), lbl.clone()))
                                            .unwrap_or_else(|| ("focus".to_string(), None))
                                    };
                                    pending_log = Some(PendingContextLog {
                                        window: scrubbed,
                                        ctx_key,
                                        trigger,
                                        clicked_label,
                                        ready_at: now + std::time::Duration::from_millis(650),
                                    });
                                } else {
                                    // Returned to the already-logged context before dwell completed.
                                    pending_log = None;
                                }
                            } else {
                                pending_log = None;
                            }
                        }
                    }
                }
            }

            let now = tokio::time::Instant::now();
            if let Some(ref pending) = pending_log {
                if now >= pending.ready_at {
                    let pending = pending_log.take().unwrap();
                    let next_display = format_window_context_display(&pending.window);
                    if last_logged_ctx_key.as_deref() != Some(pending.ctx_key.as_str()) {
                        // Always persist click/window switches to `activity-log.jsonl` for full
                        // workflow trajectory capture, but only show cards in the Activity Log UI
                        // when enabled in Settings (and never while Record mode is active).
                        let show_in_ui = state
                            .settings
                            .read()
                            .show_context_switches_in_activity_log;
                        state.record_context_switch_card(
                            &pending.window,
                            &pending.trigger,
                            pending.clicked_label.as_deref(),
                            last_logged_display.as_deref(),
                            show_in_ui,
                        );
                        last_logged_ctx_key = Some(pending.ctx_key);
                        last_logged_display = Some(next_display);
                    }
                }
            }

            let next_poll = now + std::time::Duration::from_millis(600);
            let mut next_wake = next_poll;
            if let Some(ref pending) = pending_log {
                if pending.ready_at < next_wake {
                    next_wake = pending.ready_at;
                }
            }
            if let Some(fu) = followup_check_at {
                if fu < next_wake {
                    next_wake = fu;
                }
            }

            tokio::select! {
                maybe_ev = interaction_rx.recv() => {
                    if let Some(first_ev) = maybe_ev {
                        // Process every friction key signal individually (never coalesce away
                        // rapid Backspace bursts), while keeping navigation events (`Click` /
                        // `AppSwitch` / `Shortcut` / `ManualReturn`) and Anchor Pill pointer
                        // events (`MouseUp` / `RightClick`) in separate slots so a `MouseUp`
                        // arriving 50ms after `Click` never overwrites `Click` (or vice versa).
                        let mut nav_ev: Option<perception::InteractionEvent> = None;
                        let mut pill_ev: Option<perception::InteractionEvent> = None;
                        let mut inspect_ev = |ev: perception::InteractionEvent| {
                            match ev.kind {
                                InteractionKind::BackspaceOrUndo | InteractionKind::ManualReturn => {
                                    handle_dictation_friction_key_event(&state, ev);
                                    crate::anchor_pill::on_user_input_activity(&state);
                                    if ev.kind == InteractionKind::ManualReturn {
                                        nav_ev = Some(ev);
                                    }
                                }
                                InteractionKind::Scroll => {
                                    crate::anchor_pill::on_user_input_activity(&state);
                                }
                                InteractionKind::Shortcut => {
                                    crate::anchor_pill::on_user_input_activity(&state);
                                    nav_ev = Some(ev);
                                }
                                InteractionKind::Click => {
                                    crate::anchor_pill::on_pointer_down(&state, ev.x, ev.y);
                                    nav_ev = Some(ev);
                                }
                                InteractionKind::MouseUp | InteractionKind::RightClick => {
                                    pill_ev = Some(ev);
                                }
                                _ => {
                                    nav_ev = Some(ev);
                                }
                            }
                        };
                        inspect_ev(first_ev);
                        while let Ok(newer) = interaction_rx.try_recv() {
                            inspect_ev(newer);
                        }

                        if let Some(ev) = pill_ev {
                            match ev.kind {
                                InteractionKind::MouseUp => {
                                    crate::anchor_pill::on_mouse_up(
                                        &state,
                                        ev.x,
                                        ev.y,
                                        current_redacted,
                                    );
                                }
                                InteractionKind::RightClick => {
                                    crate::anchor_pill::on_right_click(
                                        &state,
                                        ev.x,
                                        ev.y,
                                        current_redacted,
                                    );
                                }
                                _ => {}
                            }
                        }

                        if let Some(ev) = nav_ev {
                            let ev_now = tokio::time::Instant::now();
                            let focused_snapshot = state.focused_window.read().clone();

                            match ev.kind {
                                InteractionKind::Click => {
                                    let clicked_label = if !current_redacted {
                                        tokio::task::spawn_blocking(move || {
                                            inspect_clicked_element(ev.x, ev.y).and_then(|c| c.label)
                                        })
                                        .await
                                        .ok()
                                        .flatten()
                                    } else {
                                        None
                                    };
                                    recent_trigger =
                                        Some(("click".to_string(), clicked_label.clone(), ev_now));
                                    // Schedule a debounced 2-shot Hot UI Moment burst (+150ms for
                                    // popovers/menus, +650ms for async error toasts/banners) so
                                    // transient UI between 2s watcher ticks is captured in RAM.
                                    spawn_ui_moment_burst(
                                        &state,
                                        &mut moment_burst_task,
                                        context_engine::CaptureTrigger::click(clicked_label),
                                        &[150, 650],
                                    );
                                    // Give the target app ~110ms to apply the click (switch worktree/tab)
                                    // before inspecting focused context, and force-refresh any matching adapter cache.
                                    tokio::time::sleep(std::time::Duration::from_millis(110)).await;
                                    if let Some(ref w) = focused_snapshot {
                                        invalidate_context_enricher_for(w);
                                    }
                                    followup_check_at = Some(
                                        tokio::time::Instant::now()
                                            + std::time::Duration::from_millis(250),
                                    );
                                    run_now = true;
                                }
                                InteractionKind::AppSwitch => {
                                    recent_trigger = Some(("app_switch".to_string(), None, ev_now));
                                    spawn_ui_moment_burst(
                                        &state,
                                        &mut moment_burst_task,
                                        context_engine::CaptureTrigger::app_switch(),
                                        &[150],
                                    );
                                    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                                    if let Some(ref w) = focused_snapshot {
                                        invalidate_context_enricher_for(w);
                                    }
                                    followup_check_at = Some(
                                        tokio::time::Instant::now()
                                            + std::time::Duration::from_millis(250),
                                    );
                                    run_now = true;
                                }
                                InteractionKind::Shortcut | InteractionKind::ManualReturn => {
                                    recent_trigger = Some(("shortcut".to_string(), None, ev_now));
                                    spawn_ui_moment_burst(
                                        &state,
                                        &mut moment_burst_task,
                                        context_engine::CaptureTrigger::shortcut(),
                                        &[180],
                                    );
                                    tokio::time::sleep(std::time::Duration::from_millis(110)).await;
                                    if let Some(ref w) = focused_snapshot {
                                        invalidate_context_enricher_for(w);
                                    }
                                    followup_check_at = Some(
                                        tokio::time::Instant::now()
                                            + std::time::Duration::from_millis(250),
                                    );
                                    run_now = true;
                                }
                                InteractionKind::MouseUp
                                | InteractionKind::RightClick
                                | InteractionKind::BackspaceOrUndo
                                | InteractionKind::Scroll => {}
                            }
                        }
                    } else {
                        tokio::time::sleep_until(next_wake).await;
                        run_now = true;
                    }
                }
                _ = tokio::time::sleep_until(next_wake) => {
                    let woke_at = tokio::time::Instant::now();
                    if followup_check_at.map(|fu| woke_at >= fu).unwrap_or(false) {
                        followup_check_at = None;
                        run_now = true;
                    } else if woke_at >= next_poll {
                        run_now = true;
                    }
                }
            }
        }
    });
}

/// Schedules a debounced, interaction-driven burst of Tier-1 Hot UI Moment captures.
/// Cancels any previous pending burst so rapid clicking never queues overlapping captures,
/// and yields immediately when Dashcam is paused or foreground dictation holds GPU priority.
fn spawn_ui_moment_burst(
    state: &AppState,
    slot: &mut Option<tauri::async_runtime::JoinHandle<()>>,
    trigger: context_engine::CaptureTrigger,
    delays_ms: &[u64],
) {
    if let Some(prev) = slot.take() {
        prev.abort();
    }
    let dashcam_on = {
        let s = state.settings.read();
        s.dashcam.enabled && !s.dashcam.paused
    };
    if !dashcam_on || state.is_dictation_priority_active() {
        return;
    }
    let state_bg = state.clone();
    let schedule: Vec<u64> = delays_ms.to_vec();
    *slot = Some(tauri::async_runtime::spawn(async move {
        let mut elapsed = 0u64;
        for target_ms in schedule {
            let wait = target_ms.saturating_sub(elapsed);
            if wait > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(wait)).await;
            }
            elapsed = target_ms;

            let still_active = {
                let s = state_bg.settings.read();
                s.dashcam.enabled && !s.dashcam.paused
            };
            if !still_active || state_bg.is_dictation_priority_active() {
                break;
            }
            let st = state_bg.clone();
            let trig = trigger.clone();
            let _ = tokio::task::spawn_blocking(move || {
                let _ = collect_now_with_trigger(&st, false, None, 1440, 74, &trig);
            })
            .await;
        }
    }));
}

fn handle_dictation_friction_key_event(state: &AppState, ev: perception::InteractionEvent) {
    let cfg = state.settings.read().dev_recorder.clone();
    if !effective_dev_recorder_enabled(&cfg) || state.audio.is_dev_ring_privacy_paused() {
        return;
    }

    let focused_pid = state
        .focused_window
        .read()
        .as_ref()
        .and_then(|w| w.pid);
    let now_ms = state.monotonic_ms();

    let maybe_flag = match ev.kind {
        InteractionKind::BackspaceOrUndo => {
            let delete_kind =
                hud_devtools::friction_detector::DeleteKeyKind::from_interaction_tag(ev.x);
            // If an external live-dictation session is currently open and has already typed text,
            // attribute immediate Backspace/Undo bursts to it before the idle-standby timeout.
            let active_live = {
                let guard = state.live_dictation.lock();
                guard.as_ref().and_then(|sess| {
                    if sess.ask_mode_active.load(Ordering::Relaxed) {
                        return None;
                    }
                    let typed = sess.typed_text.lock().clone();
                    if typed.trim().is_empty() {
                        return None;
                    }
                    Some((
                        sess.card_id.lock().clone(),
                        sess.target_app_name.lock().clone(),
                        *sess.target_pid.lock(),
                        typed,
                    ))
                })
            };

            let mut tracker = state.dictation_friction.lock();
            if let Some((session_key, app_name, target_pid, typed_text)) = active_live {
                tracker.observe_live_session_delete(
                    &session_key,
                    &app_name,
                    target_pid,
                    &typed_text,
                    delete_kind,
                    focused_pid,
                    now_ms,
                )
            } else {
                tracker.on_delete_key(delete_kind, focused_pid, now_ms)
            }
        }
        InteractionKind::ManualReturn => state
            .dictation_friction
            .lock()
            .on_manual_return(focused_pid, now_ms),
        _ => None,
    };

    if let Some(flag) = maybe_flag {
        crate::commands::spawn_auto_friction_signal(state.clone(), flag);
    }
}

fn tray_display_name(app: &AppHandle) -> String {
    let base = shared_types::brand::APP_NAME;
    let is_debug_bundle = app
        .config()
        .product_name
        .as_deref()
        .map(|name| name.trim_end().ends_with("Debug"))
        .unwrap_or(false);
    if is_debug_bundle && !base.trim_end().ends_with("Debug") {
        format!("{base} Debug")
    } else {
        base.to_string()
    }
}

pub(crate) fn build_tray_menu(app: &AppHandle) -> tauri::Result<tauri::menu::Menu<tauri::Wry>> {
    let toggle_hud = MenuItemBuilder::with_id(
        "toggle_hud",
        format!("Show / Hide {}", shared_types::brand::APP_NAME),
    )
    .build(app)?;
    let toggle_voice_mute =
        MenuItemBuilder::with_id("toggle_voice_mute", "Mute / Unmute Dictation")
            .build(app)?;
    let capture_ask = MenuItemBuilder::with_id("capture_ask", "Capture & Ask").build(app)?;
    let toggle_watch =
        MenuItemBuilder::with_id("toggle_watch", "Toggle Continuous Watching").build(app)?;
    let toggle_anchor_pill =
        MenuItemBuilder::with_id("toggle_anchor_pill", "Toggle Anchor Pill").build(app)?;
    let toggle_stealth =
        MenuItemBuilder::with_id("toggle_stealth", "Toggle Stealth (Hide from Screen Share)")
            .build(app)?;
    let toggle_click_through =
        MenuItemBuilder::with_id("toggle_click_through", "Toggle Click-Through").build(app)?;
    let check_updates =
        MenuItemBuilder::with_id("check_updates", "Check for Updates…").build(app)?;
    let display_name = tray_display_name(app);
    let quit = MenuItemBuilder::with_id("quit", format!("Quit {display_name}"))
        .build(app)?;
    MenuBuilder::new(app)
        .item(&toggle_hud)
        .item(&toggle_voice_mute)
        .item(&capture_ask)
        .item(&toggle_anchor_pill)
        .item(&toggle_watch)
        .item(&toggle_stealth)
        .item(&toggle_click_through)
        .separator()
        .item(&check_updates)
        .item(&quit)
        .build()
}

pub(crate) fn setup_tray_and_hotkeys(app: &AppHandle, state: AppState) {
    // 1. System Tray menu so the HUD can always be recovered or toggled even in click-through mode
    if let Ok(menu) = build_tray_menu(app) {
        let st_menu = state.clone();
        let display_name = tray_display_name(app);
        let mut builder = TrayIconBuilder::with_id(MAIN_TRAY_ID)
            .menu(&menu)
            .tooltip(display_name)
            .on_menu_event(move |app_handle, event| match event.id().as_ref() {
                "toggle_hud" => toggle_window_visibility(app_handle),
                "toggle_voice_mute" => {
                    let st_mute = st_menu.clone();
                    tauri::async_runtime::spawn(async move {
                        let next = !st_mute.always_on_voice_muted.load(Ordering::Relaxed);
                        if let Err(err) =
                            crate::always_on_voice::set_always_on_voice_muted_internal(
                                &st_mute, next,
                            )
                            .await
                        {
                            tracing::warn!(%err, "tray always-on voice mute toggle failed");
                        }
                    });
                }
                "capture_ask" => spawn_route_prompt(
                    st_menu.clone(),
                    None,
                    None,
                    None,
                    None,
                    "tray".to_string(),
                ),
                "toggle_anchor_pill" => {
                    let _ = crate::anchor_pill::toggle_anchor_pill_enabled(&st_menu, app_handle);
                }
                "toggle_watch" => {
                    let cfg = {
                        let mut s = st_menu.settings.write();
                        s.watching_enabled = !s.watching_enabled;
                        s.clone()
                    };
                    spawn_save_settings(st_menu.settings.clone());
                    st_menu.watcher_notify.notify_one();
                    let _ = st_menu.events_tx.send(HudEvent::WatcherStateChanged {
                        watching: cfg.watching_enabled,
                        click_through: cfg.click_through,
                        paused_for_privacy: false,
                    });
                }
                "toggle_stealth" => {
                    let cfg = {
                        let mut s = st_menu.settings.write();
                        s.exclude_from_capture = !s.exclude_from_capture;
                        s.clone()
                    };
                    spawn_save_settings(st_menu.settings.clone());
                    if let Some(win) = app_handle.get_webview_window("main") {
                        apply_window_platform_flags(app_handle, &win, &cfg);
                    }
                    let _ = st_menu
                        .events_tx
                        .send(HudEvent::SettingsUpdated(Box::new(cfg)));
                }
                "toggle_click_through" => {
                    let cfg = {
                        let mut s = st_menu.settings.write();
                        s.click_through = !s.click_through;
                        s.clone()
                    };
                    spawn_save_settings(st_menu.settings.clone());
                    if let Some(win) = app_handle.get_webview_window("main") {
                        let _ = win.set_ignore_cursor_events(cfg.click_through);
                    }
                    let _ = st_menu.events_tx.send(HudEvent::WatcherStateChanged {
                        watching: cfg.watching_enabled,
                        click_through: cfg.click_through,
                        paused_for_privacy: false,
                    });
                }
                "check_updates" => {
                    show_window(app_handle);
                    let _ = app_handle.emit("open-updates-settings", ());
                }
                "quit" => {
                    shutdown_cleanup(&st_menu);
                    app_handle.exit(0);
                }
                _ => {}
            });

        if let Some(icon) = app.default_window_icon() {
            builder = builder.icon(icon.clone());
        }
        if let Ok(tray) = builder.build(app) {
            let hide_tray = state.settings.read().exclude_from_capture;
            let _ = tray.set_visible(!hide_tray);
        }
    }

    // 2. Global Shortcuts
    register_all_hotkeys(app, state);
}

pub(crate) fn register_all_hotkeys(app: &AppHandle, state: AppState) {
    let hotkeys = state.settings.read().hotkeys.clone();
    register_shortcut(app, &hotkeys.toggle_hud, {
        let st = state.clone();
        let sc = hotkeys.toggle_hud.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "toggle_hud", "global_hotkey", &sc);
                toggle_window_visibility(&app_h);
            }
        }
    });

    register_shortcut(app, &hotkeys.capture_and_ask, {
        let st = state.clone();
        let sc = hotkeys.capture_and_ask.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "capture_and_ask", "global_hotkey", &sc);
                show_window(&app_h);
                if is_ask_voice_listening_active(&st) && trigger_send_active_ask_voice(&st) {
                    return;
                }
                spawn_route_prompt(st.clone(), None, None, None, None, "hotkey".to_string());
            }
        }
    });

    register_shortcut(app, &hotkeys.mode_input, {
        let st = state.clone();
        let sc = hotkeys.mode_input.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "mode_input", "global_hotkey", &sc);
                show_window(&app_h);
                spawn_switch_hud_mode(st.clone(), "input");
            }
        }
    });

    register_shortcut(app, &hotkeys.mode_ask, {
        let st = state.clone();
        let sc = hotkeys.mode_ask.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "mode_ask", "global_hotkey", &sc);
                show_window(&app_h);
                spawn_switch_hud_mode(st.clone(), "ask");
            }
        }
    });

    register_shortcut(app, &hotkeys.mode_call, {
        let st = state.clone();
        let sc = hotkeys.mode_call.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "mode_call", "global_hotkey", &sc);
                show_window(&app_h);
                let _ = st.events_tx.send(HudEvent::TranscriptToggled);
            }
        }
    });

    register_shortcut(app, &hotkeys.toggle_shortcut_hints, {
        let st = state.clone();
        let sc = hotkeys.toggle_shortcut_hints.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "leader_shortcuts", "global_hotkey", &sc);
                show_window(&app_h);
                if let Some(win) = app_h.get_webview_window("main") {
                    let _ = win.set_focus();
                }
                let _ = st.events_tx.send(HudEvent::ShortcutHintsToggled);
            }
        }
    });

    register_shortcut(app, &hotkeys.push_to_talk, {
        let st = state.clone();
        let sc = hotkeys.push_to_talk.clone();
        let app_h = app.clone();
        move |sc_state| match sc_state {
            ShortcutState::Pressed => {
                crate::my_data::record_shortcut_usage_event_bg(&st, "voice_mute_or_ptt", "global_hotkey", &sc);
                if st.voice_flag.lock().is_some()
                    || st.owner_enroll_capture_active.load(Ordering::SeqCst)
                {
                    return;
                }
                let is_recording = st.audio.is_recording();
                let is_auto_armed = st
                    .live_dictation
                    .lock()
                    .as_ref()
                    .is_some_and(|s| s.auto_armed)
                    || st
                        .prompt_bar_dictation
                        .lock()
                        .as_ref()
                        .is_some_and(|s| s.auto_armed);
                let anchor_pill_target = !is_recording
                    && crate::anchor_pill::is_dictation_target_active(&st, Some(&app_h));
                let prompt_bar_target = !is_recording
                    && !anchor_pill_target
                    && is_prompt_bar_dictation_target_active(&st);
                let route_action = if !is_recording && !anchor_pill_target && !prompt_bar_target {
                    crate::tools::compute_tool_route_state(&st).voice_hotkey_action
                } else {
                    VoiceHotkeyAction::DictateApp
                };

                let always_on_enabled = st.settings.read().stt.always_on_voice_type;
                let always_on_paused_for_meeting = always_on_enabled
                    && !is_recording
                    && crate::always_on_voice::is_active_meeting_for_current_focus(&st);

                // Context-aware voice hotkey routing:
                // - When the Anchor Pill's follow-up text box is open & focused, ⌥Space dictates
                //   straight into the Anchor Pill (never stealing attention to the main HUD).
                // - In a Meeting window (e.g. Zoom) without Anchor Pill focus, ⌥Space toggles
                //   the Meeting Mic instead of accidentally typing into the call app.
                // - When Focus-Armed Always-On Voice Type is enabled and paused for an active
                //   background meeting/call (e.g. screen-sharing an IDE on Zoom/Meet), ⌥Space
                //   falls back to Push-to-Talk so the user can still dictate on demand without
                //   leaking call conversation into text inputs.
                // - Otherwise when Always-On Voice Type is enabled, ⌥Space is the fast 2-key
                //   Mute / Unmute toggle (muting also cleanly stops any active auto-armed turn
                //   and closes the OS microphone immediately).
                // - When Always-On Voice Type is disabled, ⌥Space starts/stops Push-to-Talk.
                match resolve_ptt_press_action(
                    is_recording,
                    is_auto_armed,
                    st.ptt_toggle_active.load(Ordering::Relaxed),
                    anchor_pill_target,
                    always_on_enabled,
                    always_on_paused_for_meeting,
                    route_action,
                ) {
                    PttPressAction::StopActiveDictation => {
                        st.ptt_toggle_active.store(false, Ordering::Relaxed);
                        *st.ptt_pressed_at.lock() = None;
                        request_ptt_stop_or_defer(&st);
                        return;
                    }
                    PttPressAction::ToggleAlwaysOnMute => {
                        let st_mute = st.clone();
                        tauri::async_runtime::spawn(async move {
                            let currently_muted =
                                st_mute.always_on_voice_muted.load(Ordering::Relaxed);
                            if !currently_muted
                                && crate::always_on_voice::is_room_conversation_cooldown_active(
                                    &st_mute,
                                    None,
                                )
                            {
                                // Pressing ⌥Space while paused for a room conversation immediately
                                // resumes Always-On instead of muting it.
                                crate::always_on_voice::clear_room_conversation_cooldown(&st_mute);
                                crate::always_on_voice::emit_always_on_voice_status(&st_mute);
                                return;
                            }
                            let next = !currently_muted;
                            if let Err(err) =
                                crate::always_on_voice::set_always_on_voice_muted_internal(
                                    &st_mute, next,
                                )
                                .await
                            {
                                tracing::warn!(
                                    %err,
                                    "⌥Space always-on voice mute toggle failed"
                                );
                            }
                        });
                        return;
                    }
                    PttPressAction::IgnoreWhileHeld => {
                        return;
                    }
                    PttPressAction::ToggleMeetingMic => {
                        let st_mic = st.clone();
                        tauri::async_runtime::spawn(async move {
                            if let Err(err) = toggle_call_mic_internal(&st_mic).await {
                                tracing::warn!(%err, "context-aware ⌥Space meeting mic toggle failed");
                            }
                        });
                        return;
                    }
                    PttPressAction::StartDictation => {}
                }
                if st
                    .ptt_start_in_flight
                    .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                    .is_err()
                {
                    return;
                }
                // Record press timestamp & bump session generation immediately BEFORE showing the
                // HUD or starting CoreAudio so shortcut thread never blocks and hold vs tap timing stays exact.
                let pressed_at = std::time::Instant::now();
                st.stop_tts_playback();
                *st.ptt_pressed_at.lock() = Some(pressed_at);
                st.ptt_toggle_active.store(false, Ordering::Relaxed);
                st.ptt_release_pending.store(false, Ordering::SeqCst);
                let my_gen = st.voice_session_gen.fetch_add(1, Ordering::SeqCst) + 1;
                let st_bg = st.clone();
                let app_bg = app_h.clone();
                tauri::async_runtime::spawn(async move {
                    let _start_guard = AtomicBoolResetGuard(st_bg.ptt_start_in_flight.clone());
                    let audio = st_bg.audio.clone();
                    let (start_res, target_win) = tokio::task::spawn_blocking(move || {
                        // Always inspect the current focused window directly (~1ms) so rapid
                        // app switches never paste into a stale 450ms cached window.
                        let mut win = inspect_focused_window_basic();
                        win.focused_element_editable =
                            win.pid.and_then(inspect_focused_element_editable);
                        let res = audio.start();
                        (res, win)
                    })
                    .await
                    .unwrap_or_else(|e| (Err(anyhow::anyhow!("audio worker error: {e}")), Default::default()));

                    // Hold `_start_guard` through `maybe_start_live_dictation` so a concurrent
                    // hotkey press or UI click cannot race live session creation.
                    match start_res {
                        Ok(()) => {
                            if st_bg.voice_session_gen.load(Ordering::SeqCst) != my_gen
                                || st_bg.voice_flag.lock().is_some()
                                || st_bg.owner_enroll_capture_active.load(Ordering::SeqCst)
                            {
                                st_bg.ptt_release_pending.store(false, Ordering::SeqCst);
                                if st_bg.voice_flag.lock().is_none()
                                    && !st_bg.owner_enroll_capture_active.load(Ordering::SeqCst)
                                {
                                    let audio = st_bg.audio.clone();
                                    let _ = tokio::task::spawn_blocking(move || {
                                        let _ = audio.stop_and_take_pcm_16khz();
                                    })
                                    .await;
                                }
                                return;
                            }
                            if st_bg.ptt_release_pending.load(Ordering::SeqCst) {
                                // User finished a hold-release while CoreAudio was still opening.
                                let _ = finish_ptt_start_and_check_release(&st_bg, _start_guard);
                                return;
                            }
                            let route_to_anchor = anchor_pill_target
                                || crate::anchor_pill::is_dictation_target_active(
                                    &st_bg,
                                    Some(&app_bg),
                                );
                            if route_to_anchor {
                                let toggled = st_bg.ptt_toggle_active.load(Ordering::Relaxed);
                                start_anchor_pill_dictation(&st_bg, &app_bg, my_gen, 0, toggled);
                                let _ = finish_ptt_start_and_check_release(&st_bg, _start_guard);
                                return;
                            }
                            let route_to_prompt_bar = prompt_bar_target
                                || is_prompt_bar_dictation_target_active(&st_bg);
                            if route_to_prompt_bar {
                                let toggled = st_bg.ptt_toggle_active.load(Ordering::Relaxed);
                                start_prompt_bar_dictation(&st_bg, my_gen, 0, toggled, false);
                                let _ = finish_ptt_start_and_check_release(&st_bg, _start_guard);
                                return;
                            }
                            let (target_win, force_ask_hud) = resolve_voice_start_target(
                                target_win,
                                st_bg.focused_window.read().clone(),
                                std::process::id(),
                                st_bg.call_mode_active.load(Ordering::Relaxed),
                            );
                            let privacy_blocked = check_target_window_privacy_blocked(
                                &st_bg,
                                Some(&target_win),
                            )
                            .is_some();
                            let ask_app_label = target_win.app_name.trim().to_string();
                            show_window(&app_bg);
                            let live = if force_ask_hud || privacy_blocked {
                                false
                            } else {
                                maybe_start_live_dictation(
                                    &st_bg,
                                    Some(target_win.clone()),
                                    false,
                                    false,
                                )
                            };
                            if !live {
                                maybe_start_ask_keyword_listener(
                                    &st_bg,
                                    my_gen,
                                    Some(target_win),
                                );
                            }
                            if st_bg.ptt_release_pending.load(Ordering::SeqCst) {
                                let _ = finish_ptt_start_and_check_release(&st_bg, _start_guard);
                                return;
                            }
                            let toggled = st_bg.ptt_toggle_active.load(Ordering::Relaxed);
                            let (stt_cfg, hotkeys) = {
                                let s = st_bg.settings.read();
                                (s.stt.clone(), s.hotkeys.clone())
                            };
                            let _ = st_bg.events_tx.send(HudEvent::VoiceStateChanged {
                                state: VoiceState::Listening,
                                level: 0.0,
                                message: Some(if live {
                                    if toggled {
                                        "Live dictating — tap ⌥Space to stop".to_string()
                                    } else {
                                        "Live dictating — tap ⌥Space again (or release hold) to stop"
                                            .to_string()
                                    }
                                } else {
                                    format_ask_listening_message(
                                        &stt_cfg,
                                        &hotkeys,
                                        &ask_app_label,
                                        toggled,
                                        false,
                                    )
                                }),
                            });
                            let _ = finish_ptt_start_and_check_release(&st_bg, _start_guard);
                        }
                        Err(err) => {
                            *st_bg.ptt_pressed_at.lock() = None;
                            st_bg.ptt_toggle_active.store(false, Ordering::Relaxed);
                            st_bg.ptt_release_pending.store(false, Ordering::SeqCst);
                            if anchor_pill_target {
                                crate::anchor_pill::emit_anchor_voice(
                                    &app_bg,
                                    &crate::anchor_pill::AnchorPillVoicePayload {
                                        state: "error".to_string(),
                                        level: Some(0.0),
                                        partial_text: None,
                                        final_text: None,
                                        message: Some(format!("Mic unavailable: {err}")),
                                    },
                                );
                            } else {
                                let _ = st_bg.events_tx.send(HudEvent::VoiceStateChanged {
                                    state: VoiceState::Error,
                                    level: 0.0,
                                    message: Some(format!("Mic unavailable: {err}")),
                                });
                            }
                        }
                    }
                });
            }
            ShortcutState::Released => {
                let pressed_at = st.ptt_pressed_at.lock().take();
                let Some(t0) = pressed_at else {
                    return;
                };
                // Quick tap (< 350ms) latches hands-free toggle mode; longer hold acts as push-to-talk.
                if t0.elapsed() < std::time::Duration::from_millis(350) {
                    st.ptt_toggle_active.store(true, Ordering::Relaxed);
                    if st.audio.is_recording() {
                        if st.anchor_pill_dictation.lock().is_some() {
                            crate::anchor_pill::emit_anchor_voice(
                                &app_h,
                                &crate::anchor_pill::AnchorPillVoicePayload {
                                    state: "listening".to_string(),
                                    level: None,
                                    partial_text: None,
                                    final_text: None,
                                    message: Some("Listening — tap ⌥Space or mic to stop".to_string()),
                                },
                            );
                            return;
                        }
                        if st.prompt_bar_dictation.lock().is_some() {
                            let msg = "Listening · Ask HUD — tap ⌥Space, click mic, or press Enter"
                                .to_string();
                            let session_gen = st.last_prompt_bar_session_gen.load(Ordering::SeqCst);
                            emit_prompt_bar_voice(
                                &st,
                                &PromptBarVoicePayload {
                                    session_gen,
                                    state: "listening".to_string(),
                                    partial_text: None,
                                    final_text: None,
                                    auto_submit: false,
                                    message: Some(msg.clone()),
                                },
                            );
                            let _ = st.events_tx.send(HudEvent::VoiceStateChanged {
                                state: VoiceState::Listening,
                                level: 0.0,
                                message: Some(msg),
                            });
                            return;
                        }
                        let is_live = st.live_dictation.lock().is_some();
                        let (stt_cfg, hotkeys) = {
                            let s = st.settings.read();
                            (s.stt.clone(), s.hotkeys.clone())
                        };
                        let ask_app_label = st
                            .focused_window
                            .read()
                            .as_ref()
                            .map(|w| w.app_name.trim().to_string())
                            .unwrap_or_default();
                        let _ = st.events_tx.send(HudEvent::VoiceStateChanged {
                            state: VoiceState::Listening,
                            level: 0.0,
                            message: Some(if is_live {
                                "Live dictating — tap ⌥Space to stop".to_string()
                            } else {
                                format_ask_listening_message(
                                    &stt_cfg,
                                    &hotkeys,
                                    &ask_app_label,
                                    true,
                                    false,
                                )
                            }),
                        });
                    }
                } else {
                    st.ptt_toggle_active.store(false, Ordering::Relaxed);
                    request_ptt_stop_or_defer(&st);
                }
            }
        }
    });

    register_shortcut(app, &hotkeys.toggle_click_through, {
        let st = state.clone();
        let sc = hotkeys.toggle_click_through.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "toggle_click_through", "global_hotkey", &sc);
                let cfg = {
                    let mut s = st.settings.write();
                    s.click_through = !s.click_through;
                    s.clone()
                };
                spawn_save_settings(st.settings.clone());
                if let Some(win) = app_h.get_webview_window("main") {
                    let _ = win.set_ignore_cursor_events(cfg.click_through);
                }
                let _ = st.events_tx.send(HudEvent::WatcherStateChanged {
                    watching: cfg.watching_enabled,
                    click_through: cfg.click_through,
                    paused_for_privacy: false,
                });
            }
        }
    });

    register_shortcut(app, &hotkeys.toggle_watching, {
        let st = state.clone();
        let sc = hotkeys.toggle_watching.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "toggle_watching", "global_hotkey", &sc);
                let cfg = {
                    let mut s = st.settings.write();
                    s.watching_enabled = !s.watching_enabled;
                    s.clone()
                };
                spawn_save_settings(st.settings.clone());
                st.watcher_notify.notify_one();
                let _ = st.events_tx.send(HudEvent::WatcherStateChanged {
                    watching: cfg.watching_enabled,
                    click_through: cfg.click_through,
                    paused_for_privacy: false,
                });
            }
        }
    });

    register_shortcut(app, &hotkeys.flag_issue, {
        let st = state.clone();
        let sc = hotkeys.flag_issue.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "flag_issue", "global_hotkey", &sc);
                let st_bg = st.clone();
                tauri::async_runtime::spawn(async move {
                    if let Err(err) = crate::voice_flag::toggle_voice_flag_capture(
                        st_bg,
                        "hotkey",
                        None,
                        None,
                    )
                    .await
                    {
                        tracing::warn!(%err, "failed to toggle voice flag capture via hotkey");
                    }
                });
            }
        }
    });

    register_shortcut(app, &hotkeys.toggle_stealth, {
        let st = state.clone();
        let sc = hotkeys.toggle_stealth.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "toggle_stealth", "global_hotkey", &sc);
                let cfg = {
                    let mut s = st.settings.write();
                    s.exclude_from_capture = !s.exclude_from_capture;
                    s.clone()
                };
                spawn_save_settings(st.settings.clone());
                if let Some(win) = app_h.get_webview_window("main") {
                    apply_window_platform_flags(&app_h, &win, &cfg);
                }
                let _ = st
                    .events_tx
                    .send(HudEvent::SettingsUpdated(Box::new(cfg)));
            }
        }
    });

    register_shortcut(app, &hotkeys.toggle_voice_mute, {
        let st = state.clone();
        let sc = hotkeys.toggle_voice_mute.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "toggle_voice_mute", "global_hotkey", &sc);
                let st_mute = st.clone();
                tauri::async_runtime::spawn(async move {
                    let next = !st_mute.always_on_voice_muted.load(Ordering::Relaxed);
                    if let Err(err) =
                        crate::always_on_voice::set_always_on_voice_muted_internal(&st_mute, next)
                            .await
                    {
                        tracing::warn!(%err, "hotkey always-on voice mute toggle failed");
                    }
                });
            }
        }
    });

    register_shortcut(app, &hotkeys.next_attention_item, {
        let st = state.clone();
        let sc = hotkeys.next_attention_item.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "next_attention_item", "global_hotkey", &sc);
                let st_next = st.clone();
                tauri::async_runtime::spawn(async move {
                    match crate::attention::focus_next_attention_item_impl(&st_next).await {
                        Ok(Some(item)) => {
                            tracing::info!(
                                item_id = %item.id,
                                title = %item.title,
                                "jumped to next attention item via global hotkey"
                            );
                        }
                        Ok(None) => {
                            tracing::debug!(
                                "next attention item hotkey pressed with no focusable items queued"
                            );
                        }
                        Err(err) => {
                            tracing::warn!(%err, "next attention item hotkey failed");
                        }
                    }
                });
            }
        }
    });

    register_shortcut(app, &hotkeys.toggle_auto_next, {
        let st = state.clone();
        let sc = hotkeys.toggle_auto_next.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "toggle_auto_next", "global_hotkey", &sc);
                let snap = crate::attention::toggle_flow_auto_advance_for_current_app(&st);
                tracing::info!(
                    enabled = snap.flow_auto_advance,
                    app = snap.flow_auto_advance_app.as_deref().unwrap_or("current"),
                    "toggled per-app Auto-next via global hotkey"
                );
            }
        }
    });

    register_shortcut(app, &hotkeys.toggle_queue, {
        let st = state.clone();
        let sc = hotkeys.toggle_queue.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "toggle_queue", "global_hotkey", &sc);
                show_window(&app_h);
                let _ = st.events_tx.send(HudEvent::AttentionQueueToggled);
            }
        }
    });

    register_shortcut(app, &hotkeys.focus_hud, {
        let st = state.clone();
        let sc = hotkeys.focus_hud.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                crate::my_data::record_shortcut_usage_event_bg(&st, "focus_hud", "global_hotkey", &sc);
                focus_or_toggle_hud_window(&app_h, &st);
            }
        }
    });
}

pub(crate) fn resolve_ptt_press_action(
    is_recording: bool,
    is_auto_armed: bool,
    ptt_toggle_active: bool,
    anchor_pill_target: bool,
    always_on_voice_enabled: bool,
    always_on_paused_for_meeting: bool,
    route_action: VoiceHotkeyAction,
) -> PttPressAction {
    if anchor_pill_target && !is_recording {
        return PttPressAction::StartDictation;
    }
    if !is_recording && !anchor_pill_target && route_action == VoiceHotkeyAction::ToggleMeetingMic {
        return PttPressAction::ToggleMeetingMic;
    }
    if always_on_voice_enabled {
        if is_recording && !is_auto_armed {
            return if ptt_toggle_active {
                PttPressAction::StopActiveDictation
            } else {
                PttPressAction::IgnoreWhileHeld
            };
        }
        if always_on_paused_for_meeting && !is_recording {
            return PttPressAction::StartDictation;
        }
        return PttPressAction::ToggleAlwaysOnMute;
    }
    if is_recording {
        if is_auto_armed || ptt_toggle_active {
            return PttPressAction::StopActiveDictation;
        }
        return PttPressAction::IgnoreWhileHeld;
    }
    PttPressAction::StartDictation
}

pub(crate) fn spawn_switch_hud_mode(state: AppState, mode: &'static str) {
    tauri::async_runtime::spawn(async move {
        if let Err(err) = switch_hud_mode_internal(&state, mode).await {
            tracing::warn!(mode, %err, "failed to switch HUD mode via hotkey");
        }
    });
}

pub(crate) fn register_shortcut<F>(app: &AppHandle, spec: &str, handler: F)
where
    F: Fn(ShortcutState) + Send + Sync + 'static,
{
    let Ok(shortcut) = spec.parse::<Shortcut>() else {
        tracing::warn!(spec, "invalid global shortcut specification");
        return;
    };
    if let Err(err) = app
        .global_shortcut()
        .on_shortcut(shortcut, move |_app, _shortcut, event| {
            handler(event.state());
        })
    {
        tracing::warn!(spec, %err, "failed to register global shortcut");
    }
}

pub(crate) fn toggle_window_visibility(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        if win.is_visible().unwrap_or(false) {
            let _ = win.hide();
        } else {
            let _ = win.show();
            if let Some(st) = app.try_state::<AppState>() {
                let cfg = st.settings.read().clone();
                apply_window_platform_flags(app, &win, &cfg);
            }
        }
    }
}

pub(crate) fn show_window(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let was_hidden = !win.is_visible().unwrap_or(false);
        if was_hidden {
            let _ = win.show();
        }
        if let Some(st) = app.try_state::<AppState>() {
            let cfg = st.settings.read().clone();
            apply_window_platform_flags(app, &win, &cfg);
        }
    }
}

pub(crate) fn resolve_return_focus_target(
    pre_hud: Option<(u32, Option<String>)>,
    last_external: Option<&shared_types::ActiveWindowInfo>,
    self_pid: u32,
) -> Option<(u32, Option<String>)> {
    let normalize_title = |title: Option<String>| -> Option<String> {
        title
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
    };
    if let Some((pid, title)) = pre_hud {
        if pid != 0 && pid != self_pid {
            return Some((pid, normalize_title(title)));
        }
    }
    let ext = last_external?;
    let pid = ext.pid?;
    if pid == 0 || pid == self_pid {
        return None;
    }
    Some((pid, normalize_title(Some(ext.window_title.clone()))))
}

pub(crate) async fn return_focus_to_previous_app_impl(state: &AppState) -> bool {
    let self_pid = std::process::id();
    let pre_hud = state.pre_hud_focus_target.lock().take();
    let last_external = state.focused_window.read().clone();
    let Some((pid, title)) =
        resolve_return_focus_target(pre_hud, last_external.as_ref(), self_pid)
    else {
        return false;
    };
    tokio::task::spawn_blocking(move || focus_app_window_by_title(Some(pid), title.as_deref()))
        .await
        .unwrap_or(false)
}

pub(crate) fn focus_or_toggle_hud_window(app: &AppHandle, state: &AppState) {
    let Some(win) = app.get_webview_window("main") else {
        return;
    };
    let is_visible = win.is_visible().unwrap_or(false);
    let is_focused =
        is_visible && (win.is_focused().unwrap_or(false) || state.hud_focused.load(Ordering::Relaxed));
    if is_focused {
        let st = state.clone();
        tauri::async_runtime::spawn(async move {
            let _ = return_focus_to_previous_app_impl(&st).await;
        });
        return;
    }

    let self_pid = std::process::id();
    let last_external = state.focused_window.read().clone();
    if let Some(target) = resolve_return_focus_target(None, last_external.as_ref(), self_pid) {
        *state.pre_hud_focus_target.lock() = Some(target);
    }

    show_window(app);
    // Activate Bugle explicitly so macOS Accessory/Stealth mode still takes key focus cleanly.
    let _ = activate_app_by_pid(Some(self_pid));
    let _ = win.set_focus();
    state.hud_focused.store(true, Ordering::Relaxed);
    let _ = state.events_tx.send(HudEvent::HudFocused);
}

#[cfg(test)]
mod focused_window_tests {
    use super::preserve_granular_context_on_transient_miss;
    use crate::is_safe_direct_open_file;
    use shared_types::ActiveWindowInfo;

    fn orca_window(label: Option<&str>, key: Option<&str>) -> ActiveWindowInfo {
        ActiveWindowInfo {
            app_name: "Orca".to_string(),
            window_title: "● Orca".to_string(),
            pid: Some(9354),
            context_label: label.map(str::to_string),
            context_key: key.map(str::to_string),
            ..Default::default()
        }
    }

    #[test]
    fn preserves_granular_context_on_transient_enricher_miss_for_same_window() {
        let prev = orca_window(
            Some("computer-hud / main · Improving UI"),
            Some("orca:wt-1|pane:tab-a"),
        );
        let mut next = orca_window(None, None);
        preserve_granular_context_on_transient_miss(Some(&prev), &mut next);
        assert_eq!(
            next.context_label.as_deref(),
            Some("computer-hud / main · Improving UI")
        );
        assert_eq!(next.context_key.as_deref(), Some("orca:wt-1|pane:tab-a"));
    }

    #[test]
    fn does_not_carry_stale_context_when_window_or_tab_title_changes() {
        let prev = ActiveWindowInfo {
            app_name: "Slack".to_string(),
            window_title: "#general - Acme - Slack".to_string(),
            pid: Some(42),
            context_label: Some("Acme / #general".to_string()),
            context_key: Some("slack:acme:general".to_string()),
            ..Default::default()
        };
        let mut next = ActiveWindowInfo {
            app_name: "Slack".to_string(),
            window_title: "#random - Acme - Slack".to_string(),
            pid: Some(42),
            context_label: None,
            context_key: None,
            ..Default::default()
        };
        preserve_granular_context_on_transient_miss(Some(&prev), &mut next);
        assert_eq!(next.context_label, None);
        assert_eq!(next.context_key, None);
    }

    #[test]
    fn does_not_overwrite_new_granular_context() {
        let prev = orca_window(
            Some("computer-hud / main · Tab A"),
            Some("orca:wt-1|pane:tab-a"),
        );
        let mut next = orca_window(
            Some("computer-hud / main · Tab B"),
            Some("orca:wt-1|pane:tab-b"),
        );
        preserve_granular_context_on_transient_miss(Some(&prev), &mut next);
        assert_eq!(
            next.context_label.as_deref(),
            Some("computer-hud / main · Tab B")
        );
        assert_eq!(next.context_key.as_deref(), Some("orca:wt-1|pane:tab-b"));
    }

    #[test]
    fn safe_direct_open_file_blocks_executables_and_allows_read_only_artifacts() {
        for safe in [
            "/tmp/timeline.md",
            "/tmp/frame.jpg",
            "/tmp/clip.WAV",
            "/tmp/manifest.json",
            "/tmp/logs.txt",
            "/tmp/preview.png",
        ] {
            assert!(
                is_safe_direct_open_file(std::path::Path::new(safe)),
                "expected {safe} to be allowed for direct open"
            );
        }
        for unsafe_path in [
            "/tmp/evil.command",
            "/tmp/run.sh",
            "/tmp/payload.exe",
            "/tmp/script.bat",
            "/tmp/App.app",
            "/tmp/launcher.desktop",
            "/tmp/no_extension",
        ] {
            assert!(
                !is_safe_direct_open_file(std::path::Path::new(unsafe_path)),
                "expected {unsafe_path} to force reveal-in-folder instead of direct open"
            );
        }
    }

    #[test]
    fn resolve_return_focus_target_prefers_snapshot_falls_back_and_skips_self_pid() {
        let self_pid = 4242;
        let orca = orca_window(None, None); // pid 9354, title "● Orca"

        // Prefers explicit pre-HUD snapshot over cached focused_window
        assert_eq!(
            super::resolve_return_focus_target(
                Some((7777, Some("  Cursor — main  ".to_string()))),
                Some(&orca),
                self_pid
            ),
            Some((7777, Some("Cursor — main".to_string())))
        );

        // Falls back to last external focused_window when snapshot is absent or self PID
        assert_eq!(
            super::resolve_return_focus_target(None, Some(&orca), self_pid),
            Some((9354, Some("● Orca".to_string())))
        );
        assert_eq!(
            super::resolve_return_focus_target(
                Some((self_pid, Some("Bugle".to_string()))),
                Some(&orca),
                self_pid
            ),
            Some((9354, Some("● Orca".to_string())))
        );

        // Never returns self PID or zero PID
        let self_win = ActiveWindowInfo {
            app_name: "Bugle".to_string(),
            window_title: "Bugle".to_string(),
            pid: Some(self_pid),
            ..Default::default()
        };
        assert_eq!(
            super::resolve_return_focus_target(None, Some(&self_win), self_pid),
            None
        );

        // Trims whitespace-only window titles to None so activate_app_by_pid is used cleanly
        assert_eq!(
            super::resolve_return_focus_target(
                Some((5555, Some("   ".to_string()))),
                None,
                self_pid
            ),
            Some((5555, None))
        );
    }
}
