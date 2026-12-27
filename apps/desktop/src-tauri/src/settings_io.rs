//! Settings persistence, schema migration wrapper, activity log writer, and platform window flags.

use crate::*;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct BootstrapState {
    pub(crate) settings: AppSettings,
    pub(crate) permissions: PermissionStatus,
    pub(crate) secret_status: SecretKeyStatus,
    pub(crate) cards: Vec<HudCard>,
    pub(crate) latest_snapshot: Option<ContextSnapshot>,
    pub(crate) focused_window: Option<shared_types::ActiveWindowInfo>,
    pub(crate) focused_window_redacted: bool,
    pub(crate) focused_window_redaction_reason: Option<String>,
    pub(crate) recent_transcripts: Vec<TranscriptSegment>,
    pub(crate) call_active: bool,
    pub(crate) call_mic_active: bool,
    pub(crate) call_auto_answer: bool,
    pub(crate) mcp_endpoint: String,
    pub(crate) mcp_token_path: String,
    pub(crate) system_audio_backend: String,
    pub(crate) system_audio_supported: bool,
    pub(crate) dashcam_status: shared_types::DashcamStatus,
    pub(crate) tool_route: ToolRouteState,
    pub(crate) always_on_voice: shared_types::AlwaysOnVoiceStatus,
}

pub(crate) fn build_card_context_metadata(
    win: &shared_types::ActiveWindowInfo,
    target_cfg: Option<&AgentTargetConfig>,
    model_name: Option<&str>,
    mode_override: Option<&str>,
) -> serde_json::Value {
    let app_name = win.app_name.trim();
    let window_title = win.window_title.trim();
    let context_label = win
        .context_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let app_display = if app_name.is_empty() {
        "Unknown App".to_string()
    } else {
        app_name.to_string()
    };

    let app_with_title = if let Some(ctx) = context_label {
        if !ctx.eq_ignore_ascii_case(&app_display) {
            format!("{app_display} · {ctx}")
        } else {
            app_display.clone()
        }
    } else if !window_title.is_empty() && window_title != app_display {
        format!("{app_display} — {window_title}")
    } else {
        app_display.clone()
    };

    let (target_mode, talking_to) = if let Some(mode) = mode_override {
        (
            mode.to_string(),
            if mode == "call" {
                format!("Call Copilot ({app_display})")
            } else {
                app_with_title.clone()
            },
        )
    } else if let Some(cfg) = target_cfg {
        match cfg.kind {
            AgentTargetKind::FocusedAppPaste => ("focusedAppPaste".to_string(), app_with_title.clone()),
            AgentTargetKind::FocusedAppAiDraft => (
                "focusedAppAiDraft".to_string(),
                format!("AI Draft → {app_with_title}"),
            ),
            AgentTargetKind::DirectVlm => (
                "directVlm".to_string(),
                match model_name {
                    Some(m) if !m.trim().is_empty() => format!("Ask HUD ({m})"),
                    _ => "Ask HUD".to_string(),
                },
            ),
            AgentTargetKind::OrcaTerminal => (
                "orcaTerminal".to_string(),
                cfg.orca_terminal_label
                    .clone()
                    .or_else(|| cfg.orca_terminal_handle.clone())
                    .unwrap_or_else(|| "Orca Terminal".to_string()),
            ),
            AgentTargetKind::TmuxPane => (
                "tmuxPane".to_string(),
                cfg.tmux_target
                    .as_deref()
                    .map(|t| format!("tmux {t}"))
                    .unwrap_or_else(|| "tmux".to_string()),
            ),
            AgentTargetKind::ActiveTerminal => (
                "activeTerminal".to_string(),
                cfg.terminal_app_name
                    .clone()
                    .unwrap_or_else(|| "Terminal".to_string()),
            ),
            AgentTargetKind::ManagedAntigravity => (
                "managedAntigravity".to_string(),
                "Antigravity Agent".to_string(),
            ),
        }
    } else {
        ("unknown".to_string(), app_with_title.clone())
    };

    json!({
        "appName": if app_name.is_empty() { serde_json::Value::Null } else { json!(app_name) },
        "windowTitle": if window_title.is_empty() { serde_json::Value::Null } else { json!(window_title) },
        "contextLabel": context_label,
        "contextKey": win.context_key,
        "bundleId": win.bundle_id,
        "url": win.url,
        "pid": win.pid,
        "targetMode": target_mode,
        "talkingTo": talking_to,
    })
}

pub(crate) fn activity_log_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("activity-log.jsonl")
}

pub(crate) const MAX_ACTIVITY_LOG_BYTES: u64 = 20 * 1024 * 1024;

pub(crate) fn spawn_activity_log_writer() -> std::sync::mpsc::Sender<(HudCard, Option<shared_types::ActiveWindowInfo>)> {
    let (tx, rx) = std::sync::mpsc::channel::<(HudCard, Option<shared_types::ActiveWindowInfo>)>();
    let _ = std::thread::Builder::new()
        .name("hud-activity-log".to_string())
        .spawn(move || {
            let mut dir_ready = false;
            while let Ok((card, cached_win)) = rx.recv() {
                write_activity_log_entry(&card, cached_win.as_ref(), &mut dir_ready);
            }
        });
    tx
}

pub(crate) fn write_activity_log_entry(
    card: &HudCard,
    cached_win: Option<&shared_types::ActiveWindowInfo>,
    dir_ready: &mut bool,
) {
    let path = activity_log_path();
    if !*dir_ready {
        if let Some(parent) = path.parent() {
            if std::fs::create_dir_all(parent).is_ok() {
                *dir_ready = true;
            }
        }
    }
    let meta = &card.metadata;
    let fallback_win = if meta.get("appName").and_then(|v| v.as_str()).is_none() {
        cached_win.cloned().or_else(|| Some(inspect_focused_window_basic()))
    } else {
        None
    };

    let app_name = meta
        .get("appName")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| {
            fallback_win
                .as_ref()
                .map(|w| w.app_name.trim().to_string())
                .filter(|s| !s.is_empty())
        });
    let window_title = meta
        .get("windowTitle")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| {
            fallback_win
                .as_ref()
                .map(|w| w.window_title.trim().to_string())
                .filter(|s| !s.is_empty())
        });
    let bundle_id = meta
        .get("bundleId")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| fallback_win.as_ref().and_then(|w| w.bundle_id.clone()));
    let url = meta
        .get("url")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| fallback_win.as_ref().and_then(|w| w.url.clone()));
    let pid = meta
        .get("pid")
        .and_then(|v| v.as_u64())
        .or_else(|| fallback_win.as_ref().and_then(|w| w.pid.map(u64::from)));
    let target_mode = meta
        .get("targetMode")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let talking_to = meta
        .get("talkingTo")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| app_name.clone());
    let context_label = meta
        .get("contextLabel")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| fallback_win.as_ref().and_then(|w| w.context_label.clone()));
    let context_key = meta
        .get("contextKey")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| fallback_win.as_ref().and_then(|w| w.context_key.clone()));
    let trigger_action = meta
        .get("triggerAction")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let clicked_element = meta
        .get("clickedElement")
        .and_then(|v| v.as_str())
        .map(str::to_string);

    let entry = json!({
        "timestamp": card.updated_at.to_rfc3339(),
        "id": card.id,
        "title": card.title,
        "subtitle": card.subtitle,
        "source": card.source,
        "status": card.status,
        "appName": app_name,
        "windowTitle": window_title,
        "contextLabel": context_label,
        "contextKey": context_key,
        "triggerAction": trigger_action,
        "clickedElement": clicked_element,
        "bundleId": bundle_id,
        "url": url,
        "pid": pid,
        "targetMode": target_mode,
        "talkingTo": talking_to,
        "text": card.markdown,
    });
    if let Ok(mut line) = serde_json::to_string(&entry) {
        use std::io::Write;
        line.push('\n');
        // Rotate once the JSONL log exceeds 20 MB so disk usage stays bounded.
        if let Ok(md) = std::fs::metadata(&path) {
            if md.len() >= MAX_ACTIVITY_LOG_BYTES {
                let rotated = path.with_extension("jsonl.1");
                let _ = std::fs::rename(&path, rotated);
            }
        }
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        if let Ok(mut file) = opts.open(&path) {
            let _ = file.write_all(line.as_bytes());
        }
    }
}

pub(crate) fn settings_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("settings.json")
}

/// Applies idempotent schema migrations (v1 -> v8) and startup safety resets
/// to a loaded `AppSettings` instance. Returns `true` if any field was modified.
pub fn migrate_settings_in_place(settings: &mut AppSettings, has_openai_key: bool) -> bool {
    desktop_core::settings_migration::migrate_settings_in_place_with_model(
        settings,
        has_openai_key,
        DEFAULT_WHISPER_MODEL_ID,
    )
}

pub(crate) fn load_settings_from_path(path: &std::path::Path, has_openai_key: bool) -> (AppSettings, bool) {
    let had_file = path.exists();
    let (mut settings, parsed_ok) = if had_file {
        match std::fs::read_to_string(path) {
            Ok(raw) => match serde_json::from_str::<AppSettings>(&raw) {
                Ok(parsed) => (parsed, true),
                Err(err) => {
                    tracing::error!(
                        path = %path.display(),
                        %err,
                        "failed to parse settings.json; preserving corrupt file instead of wiping"
                    );
                    let ts = chrono::Utc::now().timestamp();
                    let backup = path.with_file_name(format!("settings.json.corrupt-{ts}"));
                    if !backup.exists() {
                        let _ = std::fs::copy(path, &backup);
                    }
                    (AppSettings::default(), false)
                }
            },
            Err(err) => {
                tracing::error!(
                    path = %path.display(),
                    %err,
                    "failed to read settings.json; falling back to in-memory defaults without overwriting disk"
                );
                (AppSettings::default(), false)
            }
        }
    } else {
        (AppSettings::default(), false)
    };
    let dirty = migrate_settings_in_place(&mut settings, has_openai_key);
    (settings, parsed_ok && dirty)
}

pub(crate) fn load_settings(secrets: &SecretStore) -> AppSettings {
    let path = settings_path();
    let has_openai_key = secrets.get_key("openai").is_some()
        || secrets.get_key("openai_compatible").is_some();
    let (settings, should_save) = load_settings_from_path(&path, has_openai_key);

    if should_save {
        let _ = save_settings(&settings);
    }
    settings
}

pub(crate) static SETTINGS_IO_LOCK: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();

pub(crate) fn save_settings_unlocked(settings: &AppSettings) -> Result<()> {
    let path = settings_path();
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("settings path has no parent directory"))?;
    std::fs::create_dir_all(parent)?;
    let json = serde_json::to_string_pretty(settings)?;
    let tmp_path = parent.join(format!(".settings-{}.json.tmp", uuid::Uuid::new_v4()));
    let write_res = (|| -> Result<()> {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        file.write_all(json.as_bytes())?;
        file.sync_all()?;
        std::fs::rename(&tmp_path, &path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

pub(crate) fn save_settings(settings: &AppSettings) -> Result<()> {
    let _io_guard = SETTINGS_IO_LOCK.get_or_init(|| Mutex::new(())).lock();
    save_settings_unlocked(settings)
}

/// Synchronously persists the *latest* in-memory `AppSettings` under `SETTINGS_IO_LOCK`
/// so callers inside `spawn_blocking` never write a stale pre-lock snapshot out of order.
pub(crate) fn save_latest_settings(settings_lock: &Arc<RwLock<AppSettings>>) -> Result<()> {
    let _io_guard = SETTINGS_IO_LOCK.get_or_init(|| Mutex::new(())).lock();
    let latest = settings_lock.read().clone();
    save_settings_unlocked(&latest)
}

/// Persists the *latest* in-memory `AppSettings` under `SETTINGS_IO_LOCK` so rapid concurrent
/// hotkey toggles or settings edits can never clobber `settings.json` out of order.
pub(crate) fn spawn_save_settings(settings_lock: Arc<RwLock<AppSettings>>) {
    tauri::async_runtime::spawn_blocking(move || {
        let _io_guard = SETTINGS_IO_LOCK.get_or_init(|| Mutex::new(())).lock();
        let latest = settings_lock.read().clone();
        if let Err(err) = save_settings_unlocked(&latest) {
            tracing::warn!(%err, "failed to persist settings.json");
        }
    });
}

pub(crate) fn scrub_sensitive_window_fields(win: &mut shared_types::ActiveWindowInfo) {
    win.window_title.clear();
    win.url = None;
    win.context_label = None;
    win.context_key = None;
    win.focused_element_role = None;
    win.focused_element_label = None;
    win.active_child_process = None;
}

pub(crate) fn scrub_window_if_redacted(
    mut win: shared_types::ActiveWindowInfo,
    privacy: &shared_types::PrivacyConfig,
) -> (shared_types::ActiveWindowInfo, Option<String>) {
    let reason = context_engine::PrivacyGuard::check(&win, privacy);
    if reason.is_some() {
        scrub_sensitive_window_fields(&mut win);
    }
    (win, reason)
}

#[cfg(target_os = "macos")]
pub(crate) const PASTE_SHORTCUT_LABEL: &str = "⌘V";
#[cfg(not(target_os = "macos"))]
pub(crate) const PASTE_SHORTCUT_LABEL: &str = "Ctrl+V";

#[cfg(target_os = "macos")]
pub(crate) const AUTO_PASTE_FALLBACK_HINT: &str = "enable Accessibility for auto-paste";
#[cfg(target_os = "windows")]
pub(crate) const AUTO_PASTE_FALLBACK_HINT: &str = "target window may be elevated for auto-paste";
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub(crate) const AUTO_PASTE_FALLBACK_HINT: &str =
    "install xdotool (X11) or wtype/ydotool (Wayland) for auto-paste";

#[cfg(target_os = "macos")]
pub(crate) const LIVE_TYPING_FALLBACK_HINT: &str = "enable Accessibility for live typing";
#[cfg(target_os = "windows")]
pub(crate) const LIVE_TYPING_FALLBACK_HINT: &str = "target window may be elevated for live typing";
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub(crate) const LIVE_TYPING_FALLBACK_HINT: &str =
    "install xdotool (X11) or wtype/ydotool (Wayland) for live typing";

pub(crate) const MAIN_TRAY_ID: &str = "main-tray";

pub(crate) fn apply_window_platform_flags(app: &AppHandle, window: &WebviewWindow, settings: &AppSettings) {
    let _ = window.set_always_on_top(true);
    let _ = window.set_ignore_cursor_events(settings.click_through);
    let _ = window.set_content_protected(settings.exclude_from_capture);

    #[cfg(target_os = "macos")]
    {
        if let Ok(ns_win) = window.ns_window() {
            unsafe {
                configure_hud_window(ns_win, settings.exclude_from_capture, true);
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        let _ = window.set_skip_taskbar(true);
        if let Ok(hwnd) = window.hwnd() {
            unsafe {
                configure_hud_window(
                    hwnd.0 as *mut std::ffi::c_void,
                    settings.exclude_from_capture,
                    true,
                );
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        let _ = window.set_skip_taskbar(true);
        let _ = window.set_visible_on_all_workspaces(true);
    }

    if let Some(tray) = app.tray_by_id(MAIN_TRAY_ID) {
        let _ = tray.set_visible(!settings.exclude_from_capture);
    }

    crate::anchor_pill::configure_anchor_pill_window(app, settings.exclude_from_capture);
}
