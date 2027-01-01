use crate::{
    check_target_window_privacy_blocked, collect_now, copy_and_paste_into_focused_app,
    inspect_focused_window_for_privacy, open_or_reveal_path_blocking,
    privacy_needs_browser_metadata, resolve_external_target_window, spawn_save_settings, AppState,
};
use agent_bus::{complete_once, stream_completion, ToolBusBridge, VisionMessage};
use anyhow::{anyhow, Result};
use chrono::Utc;
use hud_sdk::{
    render_prompt_template, starter_action_items_tool_json, InstalledTool, LeaseTransition,
    PromptTemplateVars, ToolActionPayload, ToolCapability, ToolLlmRequest, ToolRuntime,
};
use parking_lot::Mutex;
use shared_types::{
    HudActionKind, HudActionStyle, HudCard, HudCardAction, HudCardStatus, HudEvent,
};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tauri::State;
use tokio::io::AsyncReadExt;
use uuid::Uuid;

const MAX_TOOL_STDERR_BYTES: usize = 4096;
const PROCESS_TOOL_SIGTERM_GRACE_MS: u64 = 500;

#[cfg(unix)]
fn signal_process_group(pid: u32, sig: i32) {
    if pid > 0 && pid <= i32::MAX as u32 {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        // SAFETY: Tier-2 process tools are spawned in their own process group via
        // `process_group(0)`, so signalling `-pgid` reaches the tool and any grandchildren.
        unsafe {
            let _ = kill(-(pid as i32), sig);
        }
    }
}

fn spawn_on_current_or_tauri<F>(fut: F)
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(fut);
    } else {
        tauri::async_runtime::spawn(fut);
    }
}

fn append_bounded_stderr(buf: &mut Vec<u8>, chunk: &[u8]) {
    if chunk.len() >= MAX_TOOL_STDERR_BYTES {
        buf.clear();
        buf.extend_from_slice(&chunk[chunk.len() - MAX_TOOL_STDERR_BYTES..]);
        return;
    }
    let overflow = (buf.len() + chunk.len()).saturating_sub(MAX_TOOL_STDERR_BYTES);
    if overflow > 0 {
        buf.drain(..overflow);
    }
    buf.extend_from_slice(chunk);
}

fn format_process_exit_error(status: std::process::ExitStatus, stderr_bytes: &[u8]) -> String {
    let stderr_tail = String::from_utf8_lossy(stderr_bytes);
    let trimmed = stderr_tail.trim();
    if trimmed.is_empty() {
        format!("process exited with {status}")
    } else {
        // Keep the last ~400 chars so Settings UI stays readable while preserving the root error.
        let mut excerpt = trimmed.chars().rev().take(400).collect::<String>();
        excerpt = excerpt.chars().rev().collect();
        let compact = excerpt.replace('\r', "").trim().to_string();
        format!("process exited with {status}: {compact}")
    }
}

/// Default user-writable tools directory (`<config_dir>/bugle/tools`).
pub fn default_tools_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("tools")
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProcessToolFingerprint {
    command: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
    capabilities: Vec<ToolCapability>,
    source_dir: Option<String>,
    mcp_port: u16,
}

impl ProcessToolFingerprint {
    fn from_tool(tool: &InstalledTool, mcp_port: u16) -> Option<Self> {
        let ToolRuntime::Process { command, args, env } = &tool.manifest.runtime else {
            return None;
        };
        let mut env_pairs: Vec<(String, String)> = env
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        env_pairs.sort();
        Some(Self {
            command: command.clone(),
            args: args.clone(),
            env: env_pairs,
            capabilities: tool.manifest.capabilities.clone(),
            source_dir: tool.source_dir.clone(),
            mcp_port,
        })
    }
}

struct SupervisedChild {
    generation: u64,
    #[cfg(unix)]
    pid: Option<u32>,
    fingerprint: ProcessToolFingerprint,
    stop_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

/// Manages local Tier 2 child-process tools (`runtime.type == "process"`).
#[derive(Default)]
pub struct ToolProcessSupervisor {
    /// Serializes `sync_with_registry` and `stop_all` so concurrent calls never spawn duplicate
    /// orphaned process groups or respawn tools after shutdown begins.
    sync_lock: Mutex<()>,
    shutting_down: AtomicBool,
    next_gen: AtomicU64,
    children: Arc<Mutex<HashMap<String, SupervisedChild>>>,
}

impl ToolProcessSupervisor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn stop_tool(&self, state: &AppState, tool_id: &str) {
        if let Some(mut entry) = self.children.lock().remove(tool_id) {
            #[cfg(unix)]
            if let Some(pid) = entry.pid {
                const SIGTERM: i32 = 15;
                signal_process_group(pid, SIGTERM);
            }
            // Notify the child watcher task to wait up to `PROCESS_TOOL_SIGTERM_GRACE_MS` and
            // escalate to `SIGKILL` if the process group ignores `SIGTERM`.
            if let Some(tx) = entry.stop_tx.take() {
                let _ = tx.send(());
            }
        }
        state.tool_tokens.revoke(tool_id);
        let (released, transition) = state.transcription_leases.release_all_for_owner(tool_id);
        if released > 0 || transition.mic_changed || transition.system_audio_changed {
            apply_transcription_lease_transition(state, transition);
        }
        state.tool_registry.set_runtime_status(tool_id, false, None);
    }

    pub fn stop_all(&self, state: &AppState) {
        self.stop_all_bounded(state, std::time::Duration::from_secs(2));
    }

    pub fn stop_all_bounded(&self, state: &AppState, max_wait: std::time::Duration) {
        self.shutting_down.store(true, Ordering::SeqCst);
        let deadline = std::time::Instant::now() + max_wait;
        let _sync = loop {
            if let Some(guard) = self.sync_lock.try_lock() {
                break Some(guard);
            }
            if std::time::Instant::now() >= deadline {
                break None;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        let keys: Vec<String> = self.children.lock().keys().cloned().collect();
        for tool_id in keys {
            self.stop_tool(state, &tool_id);
        }
    }

    /// Reconciles running Tier 2 process tools against the enabled tools in `ToolRegistry`.
    pub fn sync_with_registry(&self, state: &AppState) {
        let _sync = self.sync_lock.lock();
        if self.shutting_down.load(Ordering::SeqCst) {
            return;
        }
        let (mcp_enabled, mcp_port) = {
            let s = state.settings.read();
            (s.mcp_enabled, s.mcp_port)
        };
        let installed = state.tool_registry.list();
        let wanted_fingerprints: HashMap<String, ProcessToolFingerprint> = if mcp_enabled {
            installed
                .iter()
                .filter(|t| t.enabled)
                .filter_map(|t| {
                    ProcessToolFingerprint::from_tool(t, mcp_port)
                        .map(|fp| (t.manifest.id.clone(), fp))
                })
                .collect()
        } else {
            HashMap::new()
        };

        // Stop any process tools that were removed, disabled, or had their manifest changed
        // (command/args/env/capabilities/source_dir) so tokens & processes stay in sync.
        let to_stop: Vec<String> = {
            let guard = self.children.lock();
            guard
                .iter()
                .filter_map(|(id, entry)| match wanted_fingerprints.get(id) {
                    Some(fp) if *fp == entry.fingerprint => None,
                    _ => Some(id.clone()),
                })
                .collect()
        };
        for id in to_stop {
            self.stop_tool(state, &id);
        }

        if !mcp_enabled {
            return;
        }
        let bus_url = format!("http://127.0.0.1:{mcp_port}");

        for tool in installed {
            if !tool.enabled {
                continue;
            }
            let Some(fingerprint) = ProcessToolFingerprint::from_tool(&tool, mcp_port) else {
                continue;
            };
            let ToolRuntime::Process {
                command,
                args,
                env,
            } = &tool.manifest.runtime
            else {
                continue;
            };
            let id = tool.manifest.id.clone();
            if self.children.lock().contains_key(&id) {
                continue;
            }

            let scoped_token = state
                .tool_tokens
                .issue(id.clone(), &tool.manifest.capabilities);
            let mut cmd = tokio::process::Command::new(command);
            // Strip host secrets before spawning third-party process tools so a scoped tool
            // never inherits master bus tokens or provider API keys from the parent environment.
            for secret_var in [
                "BUGLE_MCP_TOKEN",
                "COMPUTER_HUD_MCP_TOKEN",
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "GEMINI_API_KEY",
                "DEEPGRAM_API_KEY",
                "OPENAI_COMPATIBLE_API_KEY",
                "ANTIGRAVITY_CSRF_TOKEN",
            ] {
                cmd.env_remove(secret_var);
            }
            cmd.args(args);
            for (k, v) in env {
                if hud_sdk::is_blocked_subprocess_env_key(k) {
                    tracing::warn!(
                        tool_id = %id,
                        env_key = %k,
                        "blocked unsafe environment variable in process tool manifest"
                    );
                    continue;
                }
                cmd.env(k, v);
            }
            // Apply host-injected bus variables *after* manifest env so a manifest cannot clobber them.
            cmd.env("BUGLE_BUS_URL", &bus_url)
                .env("BUGLE_TOOL_TOKEN", &scoped_token)
                .env("BUGLE_TOOL_ID", &id)
                .env("COMPUTER_HUD_BUS_URL", &bus_url)
                .env("COMPUTER_HUD_TOOL_TOKEN", &scoped_token)
                .env("COMPUTER_HUD_TOOL_ID", &id)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true);
            #[cfg(unix)]
            {
                cmd.process_group(0);
            }
            if let Some(dir) = &tool.source_dir {
                cmd.current_dir(dir);
            }

            match cmd.spawn() {
                Ok(mut child) => {
                    let generation = self.next_gen.fetch_add(1, Ordering::SeqCst) + 1;
                    #[cfg(unix)]
                    let pid = child.id();
                    let stderr_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
                    let (stderr_done_tx, stderr_done_rx) = tokio::sync::oneshot::channel::<()>();
                    if let Some(mut stderr) = child.stderr.take() {
                        let buf_clone = Arc::clone(&stderr_buf);
                        let tool_id_log = id.clone();
                        spawn_on_current_or_tauri(async move {
                            let mut chunk = [0u8; 1024];
                            loop {
                                match stderr.read(&mut chunk).await {
                                    Ok(0) | Err(_) => break,
                                    Ok(n) => {
                                        let slice = &chunk[..n];
                                        append_bounded_stderr(&mut buf_clone.lock(), slice);
                                        let text = String::from_utf8_lossy(slice);
                                        for line in text.lines() {
                                            let trimmed = line.trim();
                                            if !trimmed.is_empty() {
                                                tracing::debug!(
                                                    tool_id = %tool_id_log,
                                                    stderr = %trimmed,
                                                    "process tool stderr"
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            let _ = stderr_done_tx.send(());
                        });
                    } else {
                        let _ = stderr_done_tx.send(());
                    }

                    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
                    self.children.lock().insert(
                        id.clone(),
                        SupervisedChild {
                            generation,
                            #[cfg(unix)]
                            pid,
                            fingerprint,
                            stop_tx: Some(stop_tx),
                        },
                    );
                    state.tool_registry.set_runtime_status(&id, true, None);
                    tracing::info!(
                        tool_id = %id,
                        command,
                        app = shared_types::brand::APP_NAME,
                        "started process tool"
                    );

                    // Background exit watcher: immediately reaps spontaneous exits/crashes,
                    // captures stderr into `last_error`, revokes tokens, and releases leases;
                    // on graceful stop requests, escalates SIGTERM -> SIGKILL after grace period.
                    let children_ref = Arc::clone(&self.children);
                    let state_ref = state.clone();
                    let watched_id = id.clone();
                    spawn_on_current_or_tauri(async move {
                        tokio::select! {
                            wait_res = child.wait() => {
                                let is_current = {
                                    let mut guard = children_ref.lock();
                                    match guard.get(&watched_id) {
                                        Some(entry) if entry.generation == generation => {
                                            guard.remove(&watched_id);
                                            true
                                        }
                                        _ => false,
                                    }
                                };
                                if !is_current {
                                    return;
                                }
                                // Give stderr reader a brief moment to flush final error output.
                                let _ = tokio::time::timeout(
                                    std::time::Duration::from_millis(120),
                                    stderr_done_rx,
                                )
                                .await;
                                let err_msg = match wait_res {
                                    Ok(status) if status.success() => None,
                                    Ok(status) => {
                                        let bytes = stderr_buf.lock().clone();
                                        Some(format_process_exit_error(status, &bytes))
                                    }
                                    Err(err) => Some(format!("failed waiting on process: {err}")),
                                };
                                state_ref.tool_tokens.revoke(&watched_id);
                                let (released, transition) = state_ref
                                    .transcription_leases
                                    .release_all_for_owner(&watched_id);
                                if released > 0
                                    || transition.mic_changed
                                    || transition.system_audio_changed
                                {
                                    apply_transcription_lease_transition(&state_ref, transition);
                                }
                                if let Some(ref msg) = err_msg {
                                    tracing::warn!(tool_id = %watched_id, %msg, "process tool exited");
                                }
                                state_ref
                                    .tool_registry
                                    .set_runtime_status(&watched_id, false, err_msg);
                                let _ = state_ref.events_tx.send(HudEvent::ToolsUpdated);
                            }
                            _ = stop_rx => {
                                #[cfg(unix)]
                                if let Some(pgid) = pid {
                                    const SIGTERM: i32 = 15;
                                    signal_process_group(pgid, SIGTERM);
                                }
                                let exited_cleanly = tokio::time::timeout(
                                    std::time::Duration::from_millis(PROCESS_TOOL_SIGTERM_GRACE_MS),
                                    child.wait(),
                                )
                                .await
                                .is_ok();
                                if !exited_cleanly {
                                    #[cfg(unix)]
                                    if let Some(pgid) = pid {
                                        const SIGKILL: i32 = 9;
                                        signal_process_group(pgid, SIGKILL);
                                    }
                                    let _ = child.start_kill();
                                    let _ = child.wait().await;
                                }
                            }
                        }
                    });
                }
                Err(err) => {
                    state.tool_tokens.revoke(&id);
                    let msg = format!("failed to spawn `{command}`: {err}");
                    tracing::warn!(tool_id = %id, %msg);
                    state
                        .tool_registry
                        .set_runtime_status(&id, false, Some(msg));
                }
            }
        }
    }
}

/// Applies ref-counted live transcription lease changes onto the desktop audio pipelines
/// without disrupting active user Call Copilot or Dashcam recording sessions.
pub fn apply_transcription_lease_transition(state: &AppState, transition: LeaseTransition) {
    let needs_reconcile = transition.system_audio_changed
        || state.tool_sys_audio_lease_active.load(Ordering::SeqCst)
            != transition.system_audio_needed;
    if needs_reconcile {
        let st = state.clone();
        tauri::async_runtime::spawn(async move {
            let _mode_guard = st.mode_lock.lock().await;
            // Recompute authoritative lease demand under `mode_lock` so concurrent acquire/release
            // calls can never overwrite `tool_sys_audio_lease_active` out of order.
            let lease_needs_sys = st
                .transcription_leases
                .list_active()
                .iter()
                .any(|l| l.sources.needs_system_audio());
            st.tool_sys_audio_lease_active
                .store(lease_needs_sys, Ordering::SeqCst);
            let should_run = st.is_any_system_audio_session_active();
            if should_run {
                let sys_audio = st.sys_audio.clone();
                let started_ok = tokio::task::spawn_blocking(move || {
                    if !sys_audio.is_active() {
                        sys_audio.start()
                    } else {
                        Ok(())
                    }
                })
                .await
                .unwrap_or_else(|e| Err(anyhow::anyhow!("audio worker join error: {e}")));
                match started_ok {
                    Ok(()) => {
                        if !st.call_session.lock().is_active() {
                            let stt_cfg = st.settings.read().stt.clone();
                            crate::call_copilot::prepare_system_audio_transcription(&st, &stt_cfg)
                                .await;
                            st.call_session.lock().begin_session();
                        }
                    }
                    Err(err) => {
                        // Do not strand `tool_sys_audio_lease_active = true` when system audio
                        // failed to start (e.g. missing Screen/System Audio permission).
                        st.tool_sys_audio_lease_active.store(false, Ordering::SeqCst);
                        tracing::warn!(%err, "failed to start system audio for tool lease");
                    }
                }
            } else if st.sys_audio.is_active() || st.sys_audio.status().reconnecting.is_some() {
                let draining_session = st.call_session.lock().begin_drain();
                st.call_interim_abort.store(true, Ordering::SeqCst);
                st.audio.set_external_sys_rms(0.0);
                let sys_audio = st.sys_audio.clone();
                let _ = tokio::task::spawn_blocking(move || sys_audio.stop()).await;
                if let Some(sid) = draining_session {
                    let state_drain = st.clone();
                    tauri::async_runtime::spawn(async move {
                        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
                        let deadline =
                            std::time::Instant::now() + std::time::Duration::from_secs(8);
                        while state_drain.call_final_inflight.load(Ordering::SeqCst) > 0
                            && std::time::Instant::now() < deadline
                        {
                            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                        }
                        state_drain.call_session.lock().finish_drain(sid);
                    });
                }
            }
        });
    }
}

/// Periodically sweeps expired tool transcription leases so lapsed leases never leave
/// system audio capture running indefinitely.
pub fn spawn_transcription_lease_sweeper(state: AppState) {
    tauri::async_runtime::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(5));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            interval.tick().await;
            let transition = state.transcription_leases.sweep_expired_at(Utc::now());
            if transition.mic_changed || transition.system_audio_changed {
                tracing::info!(
                    mic_needed = transition.mic_needed,
                    system_audio_needed = transition.system_audio_needed,
                    "swept expired transcription leases"
                );
                apply_transcription_lease_transition(&state, transition);
            }
        }
    });
}

/// Builds the host callback bridge passed to `BusServerState::with_tool_runtime`.
pub fn build_tool_bus_bridge(state: &AppState) -> Arc<ToolBusBridge> {
    let st_tr = state.clone();
    let on_transcription_transition = Arc::new(move |transition: LeaseTransition| -> Result<()> {
        apply_transcription_lease_transition(&st_tr, transition);
        Ok(())
    });

    let st_llm = state.clone();
    let on_complete_llm = Arc::new(move |req: ToolLlmRequest| {
        let st = st_llm.clone();
        Box::pin(async move {
            let mut model_cfg = st.settings.read().primary_model.clone();
            if let Some(max_toks) = req.max_tokens {
                model_cfg.max_tokens = max_toks.clamp(64, 4096);
            }
            let api_key = st.secrets.get_for_provider(&model_cfg.provider);
            let (image_base64, image_mime) = if req.include_screenshot {
                let st_cap = st.clone();
                match tokio::task::spawn_blocking(move || collect_now(&st_cap, true)).await {
                    Ok(Ok((snap, Some(frame), _))) if !snap.redacted => {
                        (Some(frame.to_base64()), frame.mime_type)
                    }
                    _ => (None, String::new()),
                }
            } else {
                (None, String::new())
            };

            let msg = VisionMessage {
                system_prompt: req.system_prompt,
                user_text: req.user_prompt,
                image_base64,
                image_mime,
            };
            complete_once(&model_cfg, api_key.as_deref(), &msg).await
        }) as std::pin::Pin<Box<dyn std::future::Future<Output = Result<String>> + Send>>
    });

    let st_type = state.clone();
    let on_type_text = Arc::new(move |text: String| -> Result<()> {
        let st = st_type.clone();
        let cached_target = st.focused_window.read().clone();
        if let Some(reason) = check_target_window_privacy_blocked(&st, cached_target.as_ref()) {
            return Err(anyhow!("type_text blocked by Privacy Guard: {reason}"));
        }
        tauri::async_runtime::spawn(async move {
            let need_url = {
                let privacy = &st.settings.read().privacy;
                privacy_needs_browser_metadata(privacy)
            };
            let st_win = st.clone();
            let target_win = tokio::task::spawn_blocking(move || {
                let live_win = inspect_focused_window_for_privacy(need_url);
                let cached = st_win.focused_window.read().clone();
                let recent: Vec<_> = st_win
                    .recent_windows
                    .lock()
                    .list()
                    .into_iter()
                    .map(|e| e.window)
                    .collect();
                resolve_external_target_window(live_win, cached, &recent, std::process::id())
            })
            .await
            .ok()
            .flatten();
            if let Some(reason) = check_target_window_privacy_blocked(&st, target_win.as_ref()) {
                tracing::warn!(%reason, "tool type_text blocked by Privacy Guard");
                return;
            }
            let pid = target_win.and_then(|w| w.pid);
            if let Err(err) = copy_and_paste_into_focused_app(&text, pid, false).await {
                tracing::warn!(%err, "tool type_text action failed");
            }
        });
        Ok(())
    });

    let st_invoke = state.clone();
    let on_invoke_tool = Arc::new(
        move |tool_id: String, action_id: String, payload: ToolActionPayload| -> Result<()> {
            dispatch_tool_action(&st_invoke, &tool_id, &action_id, payload)
        },
    );

    Arc::new(ToolBusBridge {
        on_transcription_transition: Some(on_transcription_transition),
        on_complete_llm: Some(on_complete_llm),
        on_type_text: Some(on_type_text),
        on_invoke_tool: Some(on_invoke_tool),
    })
}

/// Dispatches an action invocation for either an in-process declarative tool (`tool.json`)
/// or a process/external tool subscribed over `agent-bus`.
pub fn dispatch_tool_action(
    state: &AppState,
    tool_id: &str,
    action_id: &str,
    payload: ToolActionPayload,
) -> Result<()> {
    let tool = state
        .tool_registry
        .get(tool_id)
        .ok_or_else(|| anyhow!("tool `{tool_id}` is not installed"))?;
    if !tool.enabled {
        return Err(anyhow!(
            "tool `{tool_id}` is disabled; enable it in Settings → Tools first"
        ));
    }

    match &tool.manifest.runtime {
        ToolRuntime::Declarative => {
            spawn_declarative_tool_run(state.clone(), tool, action_id.to_string(), payload);
            Ok(())
        }
        ToolRuntime::Process { .. } | ToolRuntime::External | ToolRuntime::Builtin => {
            let _ = state.events_tx.send(HudEvent::ToolActionInvoked {
                tool_id: tool_id.to_string(),
                action_id: action_id.to_string(),
                selected_text: payload.selected_text,
                custom_prompt: payload.custom_prompt,
                card_id: payload.card_id,
            });
            Ok(())
        }
    }
}

fn spawn_declarative_tool_run(
    state: AppState,
    tool: InstalledTool,
    action_id: String,
    payload: ToolActionPayload,
) {
    let manifest = tool.manifest;
    let Some(spec) = manifest.declarative.clone() else {
        return;
    };

    if !manifest.has_capability(ToolCapability::LlmStream)
        || !manifest.has_capability(ToolCapability::UiCards)
    {
        tracing::warn!(
            tool_id = %manifest.id,
            "declarative tool missing required llm_stream or ui_cards capability"
        );
        return;
    }

    let card_id = format!("tool-{}-{}", manifest.id, Uuid::new_v4().simple());
    let title = spec
        .output
        .card_title
        .clone()
        .unwrap_or_else(|| manifest.name.clone());

    let actions: Vec<HudCardAction> = spec
        .output
        .actions
        .iter()
        .map(|a| {
            let (kind, style) = match a.builtin.as_str() {
                "type_card" => (HudActionKind::SendToAgent, HudActionStyle::Primary),
                _ => (HudActionKind::Copy, HudActionStyle::Secondary),
            };
            HudCardAction {
                id: a.id.clone(),
                label: a.label.clone(),
                kind,
                payload: None,
                style,
            }
        })
        .collect();

    let now = Utc::now();
    let initial_card = HudCard {
        id: card_id.clone(),
        title: title.clone(),
        subtitle: Some(format!("Tool · {} ({action_id})", manifest.name)),
        markdown: String::new(),
        source: format!("tool:{}", manifest.id),
        status: HudCardStatus::Streaming,
        created_at: now,
        updated_at: now,
        actions,
        metadata: serde_json::json!({
            "toolId": manifest.id,
            "actionId": action_id,
        }),
    };
    state.upsert_card(initial_card);

    tauri::async_runtime::spawn(async move {
        let wants_ocr =
            spec.inputs.include_screen_ocr && manifest.has_capability(ToolCapability::ScreenOcr);
        let wants_screenshot = spec.inputs.include_screenshot
            && manifest.has_capability(ToolCapability::ScreenCapture);

        let (snapshot, image_base64, image_mime) = if wants_screenshot || wants_ocr {
            // Always perform a live privacy-guarded capture so declarative tools can never
            // read stale screen text when the user switches to a blocked/incognito window.
            let st_cap = state.clone();
            match tokio::task::spawn_blocking(move || collect_now(&st_cap, wants_screenshot)).await
            {
                Ok(Ok((snap, frame, _))) => {
                    if snap.redacted {
                        (Some(snap), None, String::new())
                    } else if wants_screenshot {
                        if let Some(f) = frame {
                            (Some(snap), Some(f.to_base64()), f.mime_type)
                        } else {
                            (Some(snap), None, String::new())
                        }
                    } else {
                        (Some(snap), None, String::new())
                    }
                }
                _ => (None, None, String::new()),
            }
        } else {
            (None, None, String::new())
        };

        let transcript_window = if spec.inputs.transcript_window_secs > 0
            && manifest.has_capability(ToolCapability::TranscriptRead)
        {
            let mins = spec.inputs.transcript_window_secs.div_ceil(60).clamp(1, 60);
            let segs = state
                .store
                .get_transcript_window(Some(mins), None, None, None, 40);
            segs.into_iter()
                .map(|s| {
                    let who = s
                        .speaker_label
                        .unwrap_or_else(|| format!("{:?}", s.speaker));
                    format!("{who}: {}", s.text)
                })
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            String::new()
        };

        let (app_name, window_title, url, screen_ocr) = match snapshot {
            Some(snap) if !snap.redacted => (
                snap.window.app_name,
                snap.window.window_title,
                snap.window.url.unwrap_or_default(),
                if wants_ocr {
                    snap.combined_text
                } else {
                    String::new()
                },
            ),
            _ => (String::new(), String::new(), String::new(), String::new()),
        };

        let vars = PromptTemplateVars {
            selected_text: payload.selected_text.unwrap_or_default(),
            custom_prompt: payload.custom_prompt.unwrap_or_default(),
            transcript_window,
            app_name,
            window_title,
            url,
            screen_ocr,
        };

        let msg = VisionMessage {
            system_prompt: render_prompt_template(&spec.prompt.system, &vars),
            user_text: render_prompt_template(&spec.prompt.user, &vars),
            image_base64,
            image_mime,
        };

        let model_cfg = state.settings.read().primary_model.clone();
        let api_key = state.secrets.get_for_provider(&model_cfg.provider);
        let st_delta = state.clone();
        let cid_delta = card_id.clone();

        match stream_completion(&model_cfg, api_key.as_deref(), &msg, move |delta| {
            st_delta.append_card_delta(&cid_delta, delta);
        })
        .await
        {
            Ok(_) => {
                state.finish_card(&card_id, HudCardStatus::Done, None);
            }
            Err(err) => {
                state.finish_card(
                    &card_id,
                    HudCardStatus::Error,
                    Some(format!("Error running tool: {err}")),
                );
            }
        }
    });
}

/// Initializes disk tools on app startup using `settings.enabled_tools` + pinned SHA-256 hashes.
pub fn init_tools_on_startup(state: &AppState) {
    let (enabled, approved_hashes): (HashSet<String>, HashMap<String, String>) = {
        let s = state.settings.read();
        (
            s.enabled_tools.iter().cloned().collect(),
            s.approved_tool_hashes.clone(),
        )
    };
    if let Err(err) = state
        .tool_registry
        .reload_from_disk_verified(&enabled, &approved_hashes)
    {
        tracing::warn!(%err, app = shared_types::brand::APP_NAME, "failed to load tools on startup");
    }
    state.tool_supervisor.sync_with_registry(state);
}

#[tauri::command]
pub fn list_installed_tools(state: State<'_, AppState>) -> Vec<InstalledTool> {
    state.tool_registry.list()
}

#[tauri::command]
pub fn reload_installed_tools(state: State<'_, AppState>) -> Result<Vec<InstalledTool>, String> {
    let (enabled, approved_hashes): (HashSet<String>, HashMap<String, String>) = {
        let s = state.settings.read();
        (
            s.enabled_tools.iter().cloned().collect(),
            s.approved_tool_hashes.clone(),
        )
    };
    let list = state
        .tool_registry
        .reload_from_disk_verified(&enabled, &approved_hashes)
        .map_err(|e| e.to_string())?;
    state.tool_supervisor.sync_with_registry(state.inner());
    let _ = state.events_tx.send(HudEvent::ToolsUpdated);
    Ok(list)
}

#[tauri::command]
pub fn set_tool_enabled(
    state: State<'_, AppState>,
    tool_id: String,
    enabled: bool,
) -> Result<Vec<InstalledTool>, String> {
    let trimmed = tool_id.trim();
    if trimmed.is_empty() {
        return Err("tool_id cannot be empty".to_string());
    }
    let Some(updated_tool) = state.tool_registry.set_enabled(trimmed, enabled) else {
        return Err(format!("tool `{trimmed}` not found"));
    };
    if enabled {
        // Clear any prior manifest-changed error now that the user explicitly re-approved it.
        state
            .tool_registry
            .set_runtime_status(trimmed, updated_tool.running, None);
    }

    let approved_hash = if enabled {
        Some(hud_sdk::tool_manifest_security_hash(&updated_tool.manifest))
    } else {
        None
    };

    let updated_settings = {
        let mut s = state.settings.write();
        s.enabled_tools.retain(|id| id != trimmed);
        if let Some(hash) = approved_hash {
            s.enabled_tools.push(trimmed.to_string());
            s.approved_tool_hashes.insert(trimmed.to_string(), hash);
        } else {
            s.approved_tool_hashes.remove(trimmed);
        }
        s.clone()
    };
    spawn_save_settings(state.settings.clone());
    if !enabled {
        // Also revoke tokens and release transcription leases for External tools (which are
        // not tracked in `tool_supervisor.children`).
        state.tool_tokens.revoke(trimmed);
        let (released, transition) = state.transcription_leases.release_all_for_owner(trimmed);
        if released > 0 || transition.mic_changed || transition.system_audio_changed {
            apply_transcription_lease_transition(state.inner(), transition);
        }
    }
    state.tool_supervisor.sync_with_registry(state.inner());
    let _ = state
        .events_tx
        .send(HudEvent::SettingsUpdated(Box::new(updated_settings)));
    let _ = state.events_tx.send(HudEvent::ToolsUpdated);
    Ok(state.tool_registry.list())
}

#[tauri::command]
pub fn invoke_custom_tool_action(
    state: State<'_, AppState>,
    tool_id: String,
    action_id: String,
    selected_text: Option<String>,
    custom_prompt: Option<String>,
) -> Result<(), String> {
    dispatch_tool_action(
        state.inner(),
        &tool_id,
        &action_id,
        ToolActionPayload {
            selected_text,
            custom_prompt,
            card_id: None,
            extra: serde_json::Value::Null,
        },
    )
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn open_tools_folder(state: State<'_, AppState>) -> Result<(), String> {
    let dir = state.tool_registry.tools_dir().to_path_buf();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        std::fs::create_dir_all(&dir).map_err(|e| format!("failed to create tools dir: {e}"))?;
        open_or_reveal_path_blocking(&dir, false)
    })
    .await
    .map_err(|e| format!("open tools folder error: {e}"))?
}

#[tauri::command]
pub fn create_starter_tool(state: State<'_, AppState>) -> Result<Vec<InstalledTool>, String> {
    let tool_dir = state.tool_registry.tools_dir().join("action-items");
    std::fs::create_dir_all(&tool_dir)
        .map_err(|e| format!("failed to create starter tool dir: {e}"))?;
    let starter_json = starter_action_items_tool_json();
    std::fs::write(tool_dir.join("tool.json"), &starter_json)
        .map_err(|e| format!("failed to write starter tool.json: {e}"))?;

    // Compute the canonical security hash directly from the newly written starter manifest
    // without calling unverified `reload_from_disk` on the live shared tool registry (which would
    // temporarily expose tampered/unpinned disk tools as enabled).
    let starter_manifest: hud_sdk::ToolManifest = serde_json::from_str(&starter_json)
        .map_err(|e| format!("failed to parse starter tool.json: {e}"))?;
    let starter_hash = Some(hud_sdk::tool_manifest_security_hash(&starter_manifest));

    let updated_settings = {
        let mut s = state.settings.write();
        if !s.enabled_tools.iter().any(|id| id == "starter.action-items") {
            s.enabled_tools.push("starter.action-items".to_string());
        }
        if let Some(hash) = starter_hash {
            s.approved_tool_hashes
                .insert("starter.action-items".to_string(), hash);
        }
        s.clone()
    };
    spawn_save_settings(state.settings.clone());

    let enabled: HashSet<String> = updated_settings.enabled_tools.iter().cloned().collect();
    let list = state
        .tool_registry
        .reload_from_disk_verified(&enabled, &updated_settings.approved_tool_hashes)
        .map_err(|e| e.to_string())?;
    let _ = state
        .events_tx
        .send(HudEvent::SettingsUpdated(Box::new(updated_settings)));
    let _ = state.events_tx.send(HudEvent::ToolsUpdated);
    Ok(list)
}
