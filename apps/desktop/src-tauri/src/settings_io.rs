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
    pub(crate) active_transcript_session: Option<shared_types::TranscriptSessionSummary>,
    pub(crate) active_resume_markers_ms: Vec<i64>,
    pub(crate) call_active: bool,
    pub(crate) call_paused: bool,
    pub(crate) call_mic_active: bool,
    pub(crate) call_auto_answer: bool,
    pub(crate) mcp_endpoint: String,
    pub(crate) mcp_token_path: String,
    pub(crate) system_audio_backend: String,
    pub(crate) system_audio_supported: bool,
    pub(crate) dashcam_status: shared_types::DashcamStatus,
    pub(crate) tool_route: ToolRouteState,
    pub(crate) always_on_voice: shared_types::AlwaysOnVoiceStatus,
    pub(crate) attention_queue: shared_types::AttentionQueueSnapshot,
    pub(crate) hardware_tier: shared_types::HardwareTierReport,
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

pub(crate) fn activity_log_ui_cutoff_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("activity-log-ui-cutoff.txt")
}

pub(crate) fn load_activity_log_ui_cutoff() -> Option<DateTime<Utc>> {
    let raw = std::fs::read_to_string(activity_log_ui_cutoff_path()).ok()?;
    DateTime::parse_from_rfc3339(raw.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

pub(crate) fn save_activity_log_ui_cutoff(ts: DateTime<Utc>) {
    let path = activity_log_ui_cutoff_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(&path, ts.to_rfc3339());
}

/// Hydrates recent Activity Log cards from `activity-log.jsonl` (O(1) tail read up to 1 MB)
/// so restarting the app preserves the user's Activity Log feed.
pub(crate) fn load_recent_activity_log_cards(
    path: &std::path::Path,
    cutoff: Option<DateTime<Utc>>,
    include_context_switches: bool,
    max_cards: usize,
) -> Vec<HudCard> {
    use std::collections::HashSet;
    use std::io::{Read, Seek, SeekFrom};

    const MAX_TAIL_BYTES: u64 = 1024 * 1024;
    if max_cards == 0 {
        return Vec::new();
    }
    let Ok(mut file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    if len == 0 {
        return Vec::new();
    }
    let start = len.saturating_sub(MAX_TAIL_BYTES);
    if start > 0 && file.seek(SeekFrom::Start(start)).is_err() {
        return Vec::new();
    }
    let mut buf = Vec::with_capacity((len - start).min(MAX_TAIL_BYTES) as usize);
    if file.read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&buf);
    let slice = if start > 0 {
        match text.find('\n') {
            Some(pos) => &text[pos + 1..],
            None => return Vec::new(),
        }
    } else {
        text.as_ref()
    };

    let mut cards = Vec::with_capacity(max_cards.min(64));
    let mut seen_ids: HashSet<String> = HashSet::new();

    for line in slice.lines().rev() {
        if cards.len() >= max_cards {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            continue;
        };
        let source = v
            .get("source")
            .and_then(|s| s.as_str())
            .unwrap_or("activity")
            .to_string();
        if !include_context_switches && source == "context-switch" {
            continue;
        }
        let markdown = v
            .get("text")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .to_string();
        if markdown.trim().is_empty() {
            continue;
        }
        let ts = v
            .get("timestamp")
            .and_then(|s| s.as_str())
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map(|dt| dt.with_timezone(&Utc))
            .unwrap_or_else(Utc::now);
        if let Some(c) = cutoff {
            if ts <= c {
                continue;
            }
        }
        let id = v
            .get("id")
            .and_then(|s| s.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("restored-{}", cards.len()));
        if !seen_ids.insert(id.clone()) {
            continue;
        }
        let title = v
            .get("title")
            .and_then(|s| s.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("Activity")
            .to_string();
        let subtitle = v
            .get("subtitle")
            .and_then(|s| s.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let status = match v.get("status").and_then(|s| s.as_str()) {
            Some("info") => HudCardStatus::Info,
            Some("error") => HudCardStatus::Error,
            _ => HudCardStatus::Done,
        };

        let mut meta = serde_json::Map::new();
        for key in [
            "appName",
            "windowTitle",
            "contextLabel",
            "contextKey",
            "triggerAction",
            "clickedElement",
            "bundleId",
            "url",
            "pid",
            "targetMode",
            "talkingTo",
        ] {
            if let Some(val) = v.get(key) {
                if !val.is_null() {
                    meta.insert(key.to_string(), val.clone());
                }
            }
        }

        cards.push(HudCard {
            id,
            title,
            subtitle,
            markdown,
            status,
            source,
            created_at: ts,
            updated_at: ts,
            actions: Vec::new(),
            metadata: serde_json::Value::Object(meta),
        });
    }

    cards
}

pub(crate) const MAX_ACTIVITY_LOG_BYTES: u64 = 20 * 1024 * 1024;

pub(crate) fn spawn_activity_log_writer(
    store: Arc<ContextStore>,
) -> std::sync::mpsc::Sender<(HudCard, Option<shared_types::ActiveWindowInfo>)> {
    let (tx, rx) = std::sync::mpsc::channel::<(HudCard, Option<shared_types::ActiveWindowInfo>)>();
    let _ = std::thread::Builder::new()
        .name("hud-activity-log".to_string())
        .spawn(move || {
            let mut dir_ready = false;
            while let Ok((card, cached_win)) = rx.recv() {
                write_activity_log_entry(&card, cached_win.as_ref(), &store, &mut dir_ready);
            }
        });
    tx
}

fn classify_card_work_event_kind(source: &str) -> &'static str {
    let lower = source.trim().to_ascii_lowercase();
    if lower == "context-switch" {
        "app_switch"
    } else if lower.contains("dictation") || lower == "push-to-talk" || lower == "voice-type" {
        "dictation"
    } else if lower.contains("anchor") {
        "anchor_qa"
    } else if lower.contains("ask") || lower == "prompt" || lower == "capture-ask" {
        "ask"
    } else if lower.contains("call") || lower.contains("record") {
        "call"
    } else {
        "other"
    }
}

pub(crate) fn write_activity_log_entry(
    card: &HudCard,
    cached_win: Option<&shared_types::ActiveWindowInfo>,
    store: &ContextStore,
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

    // Also project non-redacted interactions into unified `work_episodes` + `work_events` in
    // `memory.db` for chronological work traces, workflow mining, and future opt-in export.
    let is_redacted = meta
        .get("redacted")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let summary_text = card.markdown.trim();
    if !is_redacted && !summary_text.is_empty() {
        let kind = classify_card_work_event_kind(&card.source);
        let resolved_app = app_name
            .clone()
            .or_else(|| talking_to.clone())
            .unwrap_or_else(|| shared_types::brand::APP_NAME.to_string());
        let workspace_project = cached_win
            .or(fallback_win.as_ref())
            .and_then(context_engine::extract_workspace_project);
        let _ = store.record_work_event(&context_engine::WorkEventInput {
            ts_ms: card.updated_at.timestamp_millis(),
            kind: kind.to_string(),
            source: card.source.clone(),
            app_name: resolved_app,
            window_title,
            context_label,
            url,
            workspace_project,
            trigger_action,
            summary: summary_text.to_string(),
            ref_table: None,
            ref_id: Some(card.id.clone()),
            metadata: json!({
                "cardTitle": card.title,
                "subtitle": card.subtitle,
                "clickedElement": clicked_element,
                "targetMode": target_mode,
            }),
        });
    }
}

pub(crate) fn settings_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("settings.json")
}

pub(crate) fn instance_lock_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("app.instance.lock")
}

#[derive(Debug)]
pub(crate) enum InstanceLockOutcome {
    Acquired(std::fs::File),
    AlreadyRunning { existing_pid: Option<u32> },
    IoError(std::io::Error),
}

fn instance_pid_path(lock_path: &std::path::Path) -> PathBuf {
    lock_path.with_extension("pid")
}

fn read_pid_file(path: &std::path::Path) -> Option<u32> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
}

/// Acquires a cross-platform OS exclusive lock (`flock` / `LockFileEx`) so two
/// desktop instances sharing the same data directory (e.g. duplicate `pnpm dev` launches)
/// never run simultaneously. Retries briefly across `wait_budget` so `app.restart()`
/// cleanly hands off while the previous process is still exiting.
pub(crate) fn try_acquire_instance_lock_at(
    path: &std::path::Path,
    wait_budget: std::time::Duration,
) -> InstanceLockOutcome {
    use std::io::{Seek, SeekFrom, Write};

    if let Some(parent) = path.parent() {
        if let Err(err) = std::fs::create_dir_all(parent) {
            return InstanceLockOutcome::IoError(err);
        }
    }

    // Open WITHOUT `.truncate(true)` before locking so a blocked duplicate launch never
    // clobbers the active instance's recorded PID.
    let mut file = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
    {
        Ok(f) => f,
        Err(err) => return InstanceLockOutcome::IoError(err),
    };

    let pid_path = instance_pid_path(path);
    let deadline = std::time::Instant::now() + wait_budget;
    loop {
        match file.try_lock() {
            Ok(()) => {
                let pid_text = format!("{}\n", std::process::id());
                let _ = file.set_len(0);
                let _ = file.seek(SeekFrom::Start(0));
                let _ = file.write_all(pid_text.as_bytes());
                let _ = file.flush();
                // Windows `LockFileEx` holds a mandatory byte-range lock that rejects reads on
                // `path` from other handles (`ERROR_LOCK_VIOLATION`), so mirror the PID into an
                // unlocked sibling `.pid` file for reliable cross-platform duplicate diagnostics.
                let _ = std::fs::write(&pid_path, pid_text.as_bytes());
                return InstanceLockOutcome::Acquired(file);
            }
            Err(std::fs::TryLockError::WouldBlock) => {
                if std::time::Instant::now() >= deadline {
                    let existing_pid = read_pid_file(&pid_path).or_else(|| read_pid_file(path));
                    return InstanceLockOutcome::AlreadyRunning { existing_pid };
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            Err(std::fs::TryLockError::Error(err)) => return InstanceLockOutcome::IoError(err),
        }
    }
}

/// Marker file written by `scripts/test-cold-onboarding.sh` so `Bugle Debug.app`
/// stays attached to its isolated sandbox `HOME` even when macOS System Settings
/// ("Quit & Reopen" after granting Screen Recording) or `Restart HUD` relaunches the
/// debug bundle without the original `open --env HOME=...`.
#[cfg_attr(not(all(target_os = "macos", debug_assertions)), allow(dead_code))]
pub(crate) const DEBUG_SANDBOX_MARKER_PATH: &str = "/tmp/bugle-debug-sandbox-home";

#[cfg_attr(not(all(target_os = "macos", debug_assertions)), allow(dead_code))]
pub(crate) fn resolve_debug_sandbox_home(
    exe_path: &std::path::Path,
    marker_content: &str,
) -> Option<PathBuf> {
    let is_debug_bundle = exe_path.components().any(|c| {
        let s = c.as_os_str();
        s == "Bugle Debug.app" || s == "Computer HUD Debug.app"
    });
    if !is_debug_bundle {
        return None;
    }
    let trimmed = marker_content.trim();
    if trimmed.is_empty() {
        return None;
    }
    let candidate = PathBuf::from(trimmed);
    if !candidate.is_absolute() {
        return None;
    }
    Some(candidate)
}

/// Re-applies the active cold-onboarding sandbox `HOME` for `Computer HUD Debug.app`
/// before any `dirs::*` or Cocoa/WebKit call runs. Must be called at the start of `run()`
/// prior to spawning worker threads. Compiled to a no-op in release and non-macOS builds.
pub(crate) fn apply_debug_sandbox_home_if_active() -> Option<PathBuf> {
    #[cfg(all(target_os = "macos", debug_assertions))]
    {
        let exe = std::env::current_exe().ok()?;
        let content = std::fs::read_to_string(DEBUG_SANDBOX_MARKER_PATH).ok()?;
        let sandbox = resolve_debug_sandbox_home(&exe, &content)?;
        if !sandbox.is_dir() {
            return None;
        }
        if std::env::var_os("HOME").as_deref() != Some(sandbox.as_os_str()) {
            std::env::set_var("HOME", &sandbox);
            return Some(sandbox);
        }
        None
    }
    #[cfg(not(all(target_os = "macos", debug_assertions)))]
    {
        None
    }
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
        let mut fresh = AppSettings::default();
        let report = hardware_tier::cached_hardware_tier();
        hardware_tier::apply_recommended_defaults(&mut fresh, &report);
        (fresh, false)
    };
    let mut dirty = migrate_settings_in_place(&mut settings, has_openai_key);
    let has_account = settings.connected_user_id().is_some();
    if settings.trace_sharing.normalize_for_account(has_account) {
        dirty = true;
    }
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
    let mut normalized = settings.clone();
    let has_account = normalized.connected_user_id().is_some();
    normalized.trace_sharing.normalize_for_account(has_account);
    let json = serde_json::to_string_pretty(&normalized)?;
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

/// Returns `true` when browser URL / private-browsing inspection is required for privacy checks.
#[inline]
pub(crate) fn privacy_needs_browser_metadata(privacy: &shared_types::PrivacyConfig) -> bool {
    !privacy.blocked_url_patterns.is_empty() || privacy.pause_on_incognito
}

/// Centralized privacy/security gate shared across dictation, Fast Action, prompt routing,
/// and card paste actions. Checks macOS Secure Event Input, the live poller's redaction state,
/// and `PrivacyGuard::check` against the provided target window.
pub(crate) fn check_target_window_privacy_blocked(
    state: &AppState,
    win: Option<&shared_types::ActiveWindowInfo>,
) -> Option<String> {
    if perception::is_secure_event_input_enabled() {
        return Some("Secure Event Input active (password or protected field)".to_string());
    }
    if let Some(reason) = state.focused_window_redaction.read().clone() {
        return Some(reason);
    }
    let privacy = state.settings.read().privacy.clone();
    win.and_then(|w| context_engine::PrivacyGuard::check(w, &privacy))
}

/// Resolves an external (non-self) target window when the user clicked inside Bugle's own HUD
/// window (so `inspect_focused_window_basic()` returns our own PID).
pub(crate) fn resolve_external_target_window(
    live_win: shared_types::ActiveWindowInfo,
    cached_focused: Option<shared_types::ActiveWindowInfo>,
    recent_windows: &[shared_types::ActiveWindowInfo],
    own_pid: u32,
) -> Option<shared_types::ActiveWindowInfo> {
    let is_self = |w: &shared_types::ActiveWindowInfo| {
        w.pid == Some(own_pid)
            || w.app_name.trim().is_empty()
            || shared_types::brand::is_self_app_name(&w.app_name)
    };
    if !is_self(&live_win) {
        return Some(live_win);
    }
    if let Some(cached) = cached_focused {
        if !is_self(&cached) {
            return Some(cached);
        }
    }
    recent_windows.iter().find(|w| !is_self(w)).cloned()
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
                    hwnd.0,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_debug_sandbox_home_matches_only_debug_bundle_and_absolute_paths() {
        let sandbox = std::env::temp_dir().join("bugle-cold-first-run");
        let sandbox_str = sandbox.to_string_lossy().into_owned();
        let debug_exe = PathBuf::from(
            "/Users/dev/repo/target/debug/bundle/macos/Bugle Debug.app/Contents/MacOS/bugle-desktop",
        );
        assert_eq!(
            resolve_debug_sandbox_home(&debug_exe, &format!("{sandbox_str}\n")),
            Some(sandbox)
        );

        // Must ignore release bundle and unbundled `pnpm dev` binary.
        let release_exe = PathBuf::from(
            "/Applications/Bugle.app/Contents/MacOS/bugle-desktop",
        );
        assert_eq!(resolve_debug_sandbox_home(&release_exe, &sandbox_str), None);
        let dev_exe = PathBuf::from("/Users/dev/repo/target/debug/bugle-desktop");
        assert_eq!(resolve_debug_sandbox_home(&dev_exe, &sandbox_str), None);

        // Reject empty or relative marker contents.
        assert_eq!(resolve_debug_sandbox_home(&debug_exe, "   \n"), None);
        assert_eq!(
            resolve_debug_sandbox_home(&debug_exe, "relative/sandbox"),
            None
        );
    }

    #[test]
    fn load_settings_preserves_incomplete_onboarding_across_restarts() {
        let tmp = std::env::temp_dir().join(format!(
            "hud-settings-onboarding-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&tmp).expect("create temp dir");
        let path = tmp.join("settings.json");

        // 1. Fresh install (no settings.json yet) -> onboarding stays incomplete.
        let (fresh, should_save) = load_settings_from_path(&path, false);
        assert!(!fresh.onboarding_completed);
        assert!(!should_save);

        // 2. Restart mid-onboarding after saving settings (e.g. cloud key added before
        //    restarting for Screen Recording) -> onboarding must STILL remain incomplete.
        let json = serde_json::to_string_pretty(&fresh).expect("serialize settings");
        std::fs::write(&path, json).expect("write settings.json");
        let (reloaded, _) = load_settings_from_path(&path, true);
        assert!(
            !reloaded.onboarding_completed,
            "restarting mid-onboarding must keep onboarding_completed=false until user finishes or skips"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn privacy_needs_browser_metadata_respects_incognito_even_without_url_patterns() {
        let mut privacy = shared_types::PrivacyConfig::default();
        privacy.blocked_url_patterns.clear();
        privacy.pause_on_incognito = false;
        assert!(!privacy_needs_browser_metadata(&privacy));

        privacy.pause_on_incognito = true;
        assert!(privacy_needs_browser_metadata(&privacy));

        privacy.pause_on_incognito = false;
        privacy.blocked_url_patterns.push("bank.example.com".to_string());
        assert!(privacy_needs_browser_metadata(&privacy));
    }

    #[test]
    fn resolve_external_target_window_skips_self_pid_and_falls_back_to_external() {
        let own_pid = 4242;
        let self_win = shared_types::ActiveWindowInfo {
            app_name: "Bugle".to_string(),
            pid: Some(own_pid),
            ..Default::default()
        };
        let cached_ext = shared_types::ActiveWindowInfo {
            app_name: "Google Chrome".to_string(),
            window_title: "Docs".to_string(),
            pid: Some(1001),
            ..Default::default()
        };
        let recent_ext = shared_types::ActiveWindowInfo {
            app_name: "Cursor".to_string(),
            window_title: "main.rs".to_string(),
            pid: Some(1002),
            ..Default::default()
        };

        // Live external window wins directly.
        let picked = resolve_external_target_window(
            cached_ext.clone(),
            Some(recent_ext.clone()),
            std::slice::from_ref(&recent_ext),
            own_pid,
        );
        assert_eq!(picked.as_ref().map(|w| w.app_name.as_str()), Some("Google Chrome"));

        // Self live window falls back to cached external window.
        let picked = resolve_external_target_window(
            self_win.clone(),
            Some(cached_ext.clone()),
            std::slice::from_ref(&recent_ext),
            own_pid,
        );
        assert_eq!(picked.as_ref().map(|w| w.app_name.as_str()), Some("Google Chrome"));

        // Self live + self cached falls back to recent external window.
        let picked = resolve_external_target_window(
            self_win.clone(),
            Some(self_win.clone()),
            &[self_win.clone(), recent_ext.clone()],
            own_pid,
        );
        assert_eq!(picked.as_ref().map(|w| w.app_name.as_str()), Some("Cursor"));

        // All self -> None.
        let picked = resolve_external_target_window(self_win.clone(), Some(self_win.clone()), &[self_win], own_pid);
        assert!(picked.is_none());
    }

    #[test]
    fn load_recent_activity_log_cards_restores_newest_first_dedups_and_respects_cutoff() {
        let dir = std::env::temp_dir().join(format!("hud-act-restore-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("activity-log.jsonl");
        let lines = [
            json!({
                "timestamp": "2026-12-27T10:00:00+00:00",
                "id": "old-card",
                "title": "Live Dictation",
                "source": "live-dictation",
                "status": "done",
                "appName": "Orca",
                "text": "Before clear cutoff"
            }),
            json!({
                "timestamp": "2026-12-27T11:00:00+00:00",
                "id": "card-1",
                "title": "Live Dictation",
                "subtitle": "Sent to Orca",
                "source": "live-dictation",
                "status": "streaming",
                "appName": "Orca",
                "contextLabel": "computer-hud / main",
                "text": "Draft text"
            }),
            json!({
                "timestamp": "2026-12-27T11:00:05+00:00",
                "id": "card-1",
                "title": "Live Dictation",
                "subtitle": "✓ Auto-sent to Orca",
                "source": "live-dictation",
                "status": "done",
                "appName": "Orca",
                "contextLabel": "computer-hud / main",
                "text": "Final dictated text"
            }),
            json!({
                "timestamp": "2026-12-27T11:01:00+00:00",
                "id": "switch-1",
                "title": "Context Switch",
                "source": "context-switch",
                "status": "done",
                "appName": "Google Chrome",
                "text": "Switched to Google Chrome"
            }),
            json!({
                "timestamp": "2026-12-27T11:02:00+00:00",
                "id": "ask-1",
                "title": "Ask HUD · qwen3.5-4b-q4",
                "source": "manual",
                "status": "done",
                "appName": "Orca",
                "text": "Here is your recap."
            }),
        ];
        let content = lines
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        std::fs::write(&path, content).unwrap();

        let cutoff = DateTime::parse_from_rfc3339("2026-12-27T10:30:00+00:00")
            .unwrap()
            .with_timezone(&Utc);

        let without_switches = load_recent_activity_log_cards(&path, Some(cutoff), false, 60);
        assert_eq!(without_switches.len(), 2);
        assert_eq!(without_switches[0].id, "ask-1");
        assert_eq!(without_switches[1].id, "card-1");
        assert_eq!(without_switches[1].markdown, "Final dictated text");
        assert_eq!(without_switches[1].status, HudCardStatus::Done);
        assert_eq!(
            without_switches[1].metadata.get("contextLabel").and_then(|v| v.as_str()),
            Some("computer-hud / main")
        );

        let with_switches = load_recent_activity_log_cards(&path, Some(cutoff), true, 60);
        assert_eq!(with_switches.len(), 3);
        assert_eq!(with_switches[1].id, "switch-1");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn instance_lock_blocks_duplicate_process_and_releases_cleanly_on_drop() {
        let dir = std::env::temp_dir().join(format!(
            "bugle-instance-lock-test-{}",
            uuid::Uuid::new_v4()
        ));
        let lock_a = dir.join("app.instance.lock");
        let lock_b = dir.join("sandbox").join("app.instance.lock");

        let first = match try_acquire_instance_lock_at(&lock_a, std::time::Duration::from_millis(50))
        {
            InstanceLockOutcome::Acquired(file) => file,
            other => panic!("expected first acquire to succeed, got {other:?}"),
        };

        // Second acquire on the same path must report AlreadyRunning with the recorded PID
        // without clobbering the PID file.
        match try_acquire_instance_lock_at(&lock_a, std::time::Duration::from_millis(60)) {
            InstanceLockOutcome::AlreadyRunning { existing_pid } => {
                assert_eq!(existing_pid, Some(std::process::id()));
            }
            other => panic!("expected duplicate acquire to block, got {other:?}"),
        }

        // An isolated sandbox data dir must acquire independently.
        let sandbox =
            match try_acquire_instance_lock_at(&lock_b, std::time::Duration::from_millis(50)) {
                InstanceLockOutcome::Acquired(file) => file,
                other => panic!("expected independent sandbox acquire to succeed, got {other:?}"),
            };

        // Dropping the first guard (shutdown_cleanup / process exit) must release immediately.
        drop(first);
        let reacquired =
            match try_acquire_instance_lock_at(&lock_a, std::time::Duration::from_millis(50)) {
                InstanceLockOutcome::Acquired(file) => file,
                other => panic!("expected re-acquire after drop to succeed, got {other:?}"),
            };

        drop(reacquired);
        drop(sandbox);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
