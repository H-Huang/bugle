//! Ghost Cursor sidecar manager, pure-Rust AX tree diffing, and risky-control guards.
//!
//! - On macOS, manages a lazy `ghost-cursor watch` child process communicating over
//!   bidirectional NDJSON stdin/stdout with concurrent `abort` support and clean teardown.
//! - On non-macOS platforms, compiles cleanly and returns `GhostCursorError::UnsupportedPlatform`
//!   without spawning any process.
//! - Never spawns a sidecar when `GhostCursorSettings::enabled` is `false`.

#[cfg(target_os = "macos")]
use parking_lot::Mutex;
use shared_types::{
    GhostAbortReason, GhostAxControl, GhostAxDiff, GhostAxSnapshot, GhostAxValueChange,
    GhostControlRiskTier, GhostCursorSettings, GhostRect, GhostSidecarCommand,
    GhostSidecarResponse, GhostTone,
};
#[cfg(target_os = "macos")]
use shared_types::GhostSidecarRequest;
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(target_os = "macos")]
use std::sync::mpsc;
#[cfg(target_os = "macos")]
use std::sync::Arc;
use std::time::Duration;

#[cfg(target_os = "macos")]
use std::io::{BufRead, BufReader, Write};
#[cfg(target_os = "macos")]
use std::process::{Child, ChildStdin, Command, Stdio};

#[cfg(target_os = "macos")]
const DEFAULT_REQUEST_TIMEOUT_MS: u64 = 10_000;

/// Returns `true` on platforms with a native Ghost Cursor sidecar backend.
pub const fn is_ghost_cursor_supported_platform() -> bool {
    cfg!(target_os = "macos")
}

/// Errors returned by [`GhostCursorSidecar`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GhostCursorError {
    Disabled,
    UnsupportedPlatform(&'static str),
    BinaryNotFound(String),
    SpawnFailed(String),
    Io(String),
    Protocol(String),
    Timeout { cmd: String, timeout_ms: u64 },
}

impl fmt::Display for GhostCursorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled => write!(f, "Ghost Cursor is disabled in settings"),
            Self::UnsupportedPlatform(os) => {
                write!(f, "Ghost Cursor sidecar is not supported on {os}")
            }
            Self::BinaryNotFound(path) => {
                write!(f, "Ghost Cursor sidecar binary not found ({path})")
            }
            Self::SpawnFailed(err) => write!(f, "Failed to spawn Ghost Cursor sidecar: {err}"),
            Self::Io(err) => write!(f, "Ghost Cursor sidecar I/O error: {err}"),
            Self::Protocol(err) => write!(f, "Ghost Cursor sidecar protocol error: {err}"),
            Self::Timeout { cmd, timeout_ms } => {
                write!(
                    f,
                    "Ghost Cursor sidecar timed out waiting for `{cmd}` after {timeout_ms}ms"
                )
            }
        }
    }
}

impl std::error::Error for GhostCursorError {}

// ---------------------------------------------------------------------------
// Pure-Rust Risk & Allowlist Classification
// ---------------------------------------------------------------------------

fn normalize_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch.is_alphanumeric() || matches!(ch, '#' | '+' | '.' | '_' | '-') {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

/// Returns `true` if the application is a non-overridable security or credential surface.
pub fn is_forbidden_ghost_app(app_name: &str) -> bool {
    let norm = normalize_label(app_name);
    if norm.is_empty() {
        return false;
    }
    const FORBIDDEN_EXACT: &[&str] = &[
        "system settings",
        "system preferences",
        "keychain access",
        "securityagent",
        "coreservicesuiagent",
        "localauthenticationuiagent",
        "1password",
        "bitwarden",
        "dashlane",
        "keepassxc",
        "lastpass",
        "passwords",
    ];
    if FORBIDDEN_EXACT.contains(&norm.as_str()) {
        return true;
    }
    norm.contains("keychain")
        || norm.contains("securityagent")
        || norm.contains("1password")
        || norm.contains("system settings")
        || norm.contains("system preferences")
}

/// Returns `true` if the app or window title represents a hard-blocked security/payment surface.
pub fn is_forbidden_ghost_window(app_name: &str, window_title: &str) -> bool {
    if is_forbidden_ghost_app(app_name) {
        return true;
    }
    let norm_title = normalize_label(window_title);
    if norm_title.is_empty() {
        return false;
    }
    const FORBIDDEN_TITLE_PHRASES: &[&str] = &[
        "enter your password",
        "wants to make changes",
        "touch id",
        "keychain",
        "billing and payment",
        "payment details",
        "checkout",
        "sudo password",
    ];
    FORBIDDEN_TITLE_PHRASES
        .iter()
        .any(|phrase| norm_title.contains(phrase))
}

/// Returns `true` if `settings` allow Ghost Cursor to act in `app_name`.
pub fn is_app_allowed_by_settings(settings: &GhostCursorSettings, app_name: &str) -> bool {
    if !settings.enabled || is_forbidden_ghost_app(app_name) {
        return false;
    }
    if !settings.allowlist_only {
        return true;
    }
    let target = normalize_label(app_name);
    if target.is_empty() {
        return false;
    }
    settings
        .allowed_apps
        .iter()
        .any(|allowed| normalize_label(allowed) == target)
}

/// Classifies a target AX control into the 4-tier Ghost Cursor risk model.
pub fn classify_control_risk(
    app_name: &str,
    window_title: &str,
    control: &GhostAxControl,
    inspect_only: bool,
) -> GhostControlRiskTier {
    if control.secure
        || control.role == "AXSecureTextField"
        || is_forbidden_ghost_window(app_name, window_title)
    {
        return GhostControlRiskTier::Tier3Forbidden;
    }
    if inspect_only {
        return GhostControlRiskTier::Tier0Inspect;
    }
    if control.risky || crate::fast_action::is_risky_action_target(&control.label) {
        return GhostControlRiskTier::Tier2MutatingConfirm;
    }
    GhostControlRiskTier::Tier1Reversible
}

// ---------------------------------------------------------------------------
// Pure-Rust AX Tree Diffing
// ---------------------------------------------------------------------------

/// Computes a stable deterministic control fingerprint matching the Swift sidecar's
/// 8 pt window-relative quantization when `control.id` is absent.
pub fn control_fingerprint(control: &GhostAxControl, window_bounds: &GhostRect) -> String {
    if !control.id.trim().is_empty() {
        return control.id.clone();
    }
    let norm_label = normalize_label(&control.label);
    let rel_x = (((control.bounds.x - window_bounds.x) / 8.0).round() as i64) * 8;
    let rel_y = (((control.bounds.y - window_bounds.y) / 8.0).round() as i64) * 8;
    format!("{}|{}|{},{}", control.role, norm_label, rel_x, rel_y)
}

fn index_controls<'a>(
    controls: &'a [GhostAxControl],
    window_bounds: &GhostRect,
) -> (Vec<String>, HashMap<String, &'a GhostAxControl>) {
    let mut counts: HashMap<String, usize> = HashMap::with_capacity(controls.len());
    let mut keys = Vec::with_capacity(controls.len());
    let mut map = HashMap::with_capacity(controls.len());

    for ctrl in controls {
        let base = control_fingerprint(ctrl, window_bounds);
        let seen = counts.entry(base.clone()).or_insert(0);
        let key = if *seen == 0 {
            base
        } else {
            format!("{base}#{seen}")
        };
        *seen += 1;
        keys.push(key.clone());
        map.insert(key, ctrl);
    }

    (keys, map)
}

/// Computes a deterministic structural diff between pre-action and post-action AX snapshots.
pub fn diff_ax_snapshots(pre: &GhostAxSnapshot, post: &GhostAxSnapshot) -> GhostAxDiff {
    let (pre_keys, pre_map) = index_controls(&pre.controls, &pre.window_bounds);
    let (post_keys, post_map) = index_controls(&post.controls, &post.window_bounds);

    let mut nodes_added = Vec::new();
    let mut value_changed = Vec::new();
    for key in &post_keys {
        let post_ctrl = post_map[key];
        match pre_map.get(key) {
            None => nodes_added.push(post_ctrl.clone()),
            Some(pre_ctrl) => {
                if !pre_ctrl.secure
                    && !post_ctrl.secure
                    && pre_ctrl.role != "AXSecureTextField"
                    && post_ctrl.role != "AXSecureTextField"
                    && pre_ctrl.value != post_ctrl.value
                {
                    value_changed.push(GhostAxValueChange {
                        control_id: key.clone(),
                        role: post_ctrl.role.clone(),
                        label: post_ctrl.label.clone(),
                        before: pre_ctrl.value.clone(),
                        after: post_ctrl.value.clone(),
                    });
                }
            }
        }
    }

    let mut nodes_removed = Vec::new();
    for key in &pre_keys {
        if !post_map.contains_key(key) {
            nodes_removed.push(pre_map[key].clone());
        }
    }

    let previous_focus_id = pre
        .focused_control
        .as_ref()
        .map(|c| control_fingerprint(c, &pre.window_bounds));
    let current_focus_id = post
        .focused_control
        .as_ref()
        .map(|c| control_fingerprint(c, &post.window_bounds));
    let focus_changed = previous_focus_id != current_focus_id;

    let previous_title = pre.window_title.trim().to_string();
    let current_title = post.window_title.trim().to_string();
    let title_changed = previous_title != current_title;

    GhostAxDiff {
        nodes_added,
        nodes_removed,
        focus_changed,
        previous_focus_id,
        current_focus_id,
        title_changed,
        previous_title,
        current_title,
        value_changed,
    }
}

// ---------------------------------------------------------------------------
// Sidecar Binary Resolution & Process Manager
// ---------------------------------------------------------------------------

/// Locates the `ghost-cursor` sidecar binary on disk (override -> env -> bundled -> dev build).
pub fn resolve_ghost_cursor_binary(override_path: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = override_path {
        if path.is_file() {
            return Some(path.to_path_buf());
        }
        return None;
    }

    if let Ok(env_path) = std::env::var("BUGLE_GHOST_CURSOR_BIN") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("ghost-cursor");
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }

    let dev_roots = [
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."),
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    ];
    for root in dev_roots {
        for profile in ["release", "debug"] {
            let candidate = root
                .join("experiments/ghost-cursor/.build")
                .join(profile)
                .join("ghost-cursor");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

#[cfg(target_os = "macos")]
struct RunningSidecar {
    child: Mutex<Child>,
    stdin: Mutex<ChildStdin>,
    pending: Arc<Mutex<HashMap<String, mpsc::Sender<GhostSidecarResponse>>>>,
    alive: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(target_os = "macos")]
impl RunningSidecar {
    fn spawn(binary: &Path) -> Result<Arc<Self>, GhostCursorError> {
        let mut child = Command::new(binary)
            .arg("watch")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| GhostCursorError::SpawnFailed(e.to_string()))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| GhostCursorError::SpawnFailed("failed to capture sidecar stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| {
                GhostCursorError::SpawnFailed("failed to capture sidecar stdout".into())
            })?;

        let pending: Arc<Mutex<HashMap<String, mpsc::Sender<GhostSidecarResponse>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let alive = Arc::new(std::sync::atomic::AtomicBool::new(true));

        let reader_pending = Arc::clone(&pending);
        let reader_alive = Arc::clone(&alive);
        std::thread::Builder::new()
            .name("ghost-cursor-stdout".to_string())
            .spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines() {
                    let Ok(line) = line else {
                        break;
                    };
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    match serde_json::from_str::<GhostSidecarResponse>(trimmed) {
                        Ok(resp) => {
                            let tx = reader_pending.lock().remove(&resp.id);
                            if let Some(tx) = tx {
                                let _ = tx.send(resp);
                            }
                        }
                        Err(err) => {
                            tracing::debug!(
                                target: "perception::ghost_cursor",
                                error = %err,
                                "Ignoring malformed sidecar stdout line"
                            );
                        }
                    }
                }
                reader_alive.store(false, Ordering::SeqCst);
                reader_pending.lock().clear();
            })
            .map_err(|e| GhostCursorError::SpawnFailed(e.to_string()))?;

        Ok(Arc::new(Self {
            child: Mutex::new(child),
            stdin: Mutex::new(stdin),
            pending,
            alive,
        }))
    }

    fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    fn send(
        &self,
        req: &GhostSidecarRequest,
        timeout: Duration,
    ) -> Result<GhostSidecarResponse, GhostCursorError> {
        let payload = serde_json::to_string(req)
            .map_err(|e| GhostCursorError::Protocol(e.to_string()))?;
        let cmd_name = serde_json::to_value(&req.command)
            .ok()
            .and_then(|v| v.get("cmd").and_then(|c| c.as_str()).map(String::from))
            .unwrap_or_else(|| "unknown".to_string());

        let (tx, rx) = mpsc::channel();
        self.pending.lock().insert(req.id.clone(), tx);

        {
            let mut stdin = self.stdin.lock();
            if let Err(err) = writeln!(stdin, "{payload}").and_then(|_| stdin.flush()) {
                self.pending.lock().remove(&req.id);
                self.alive.store(false, Ordering::SeqCst);
                return Err(GhostCursorError::Io(err.to_string()));
            }
        }

        match rx.recv_timeout(timeout) {
            Ok(resp) => Ok(resp),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.pending.lock().remove(&req.id);
                Err(GhostCursorError::Timeout {
                    cmd: cmd_name,
                    timeout_ms: timeout.as_millis() as u64,
                })
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.alive.store(false, Ordering::SeqCst);
                Err(GhostCursorError::Io("Ghost Cursor sidecar exited".into()))
            }
        }
    }

    fn terminate(&self) {
        self.alive.store(false, Ordering::SeqCst);
        self.pending.lock().clear();
        let mut child = self.child.lock();
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// Manages the lifecycle and bidirectional NDJSON RPC channel for the Ghost Cursor sidecar.
///
/// Guarantees:
/// - Never spawns a sidecar when `GhostCursorSettings::enabled` is `false`.
/// - Supports concurrent `abort` while an `act` or `preview` anticipation beat is in flight.
/// - Terminates the child process cleanly on `shutdown()` or `Drop`.
pub struct GhostCursorSidecar {
    #[cfg(target_os = "macos")]
    binary_override: Option<PathBuf>,
    #[cfg(target_os = "macos")]
    default_timeout: Duration,
    #[cfg(target_os = "macos")]
    next_id: AtomicU64,
    #[cfg(target_os = "macos")]
    process: Mutex<Option<Arc<RunningSidecar>>>,
}

impl Default for GhostCursorSidecar {
    fn default() -> Self {
        Self::new()
    }
}

impl GhostCursorSidecar {
    pub fn new() -> Self {
        Self {
            #[cfg(target_os = "macos")]
            binary_override: None,
            #[cfg(target_os = "macos")]
            default_timeout: Duration::from_millis(DEFAULT_REQUEST_TIMEOUT_MS),
            #[cfg(target_os = "macos")]
            next_id: AtomicU64::new(1),
            #[cfg(target_os = "macos")]
            process: Mutex::new(None),
        }
    }

    pub fn with_binary(path: impl Into<PathBuf>) -> Self {
        #[cfg(target_os = "macos")]
        {
            let mut s = Self::new();
            s.binary_override = Some(path.into());
            s
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = path.into();
            Self::new()
        }
    }

    pub fn with_timeout(self, timeout: Duration) -> Self {
        #[cfg(target_os = "macos")]
        {
            let mut s = self;
            s.default_timeout = timeout;
            s
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = timeout;
            self
        }
    }

    /// Returns `true` if a live sidecar child process is currently running.
    pub fn is_running(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.process
                .lock()
                .as_ref()
                .is_some_and(|proc| proc.is_alive())
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    #[cfg(target_os = "macos")]
    fn next_request_id(&self) -> String {
        let n = self.next_id.fetch_add(1, Ordering::Relaxed);
        format!("gc-{n}")
    }

    /// Sends a structured NDJSON command to the sidecar, lazily spawning it on macOS
    /// if and only if `settings.enabled` is `true`.
    pub fn send_command(
        &self,
        settings: &GhostCursorSettings,
        command: GhostSidecarCommand,
    ) -> Result<GhostSidecarResponse, GhostCursorError> {
        if !settings.enabled {
            return Err(GhostCursorError::Disabled);
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = command;
            return Err(GhostCursorError::UnsupportedPlatform(std::env::consts::OS));
        }

        #[cfg(target_os = "macos")]
        {
            let proc = self.ensure_running_macos()?;
            let req = GhostSidecarRequest {
                id: self.next_request_id(),
                command,
            };
            proc.send(&req, self.default_timeout)
        }
    }

    #[cfg(target_os = "macos")]
    fn ensure_running_macos(&self) -> Result<Arc<RunningSidecar>, GhostCursorError> {
        let mut guard = self.process.lock();
        if let Some(existing) = guard.as_ref() {
            if existing.is_alive() {
                return Ok(Arc::clone(existing));
            }
            existing.terminate();
            *guard = None;
        }

        let bin = resolve_ghost_cursor_binary(self.binary_override.as_deref()).ok_or_else(|| {
            GhostCursorError::BinaryNotFound(
                self.binary_override
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "ghost-cursor".to_string()),
            )
        })?;

        let spawned = RunningSidecar::spawn(&bin)?;
        *guard = Some(Arc::clone(&spawned));
        Ok(spawned)
    }

    pub fn list_windows(
        &self,
        settings: &GhostCursorSettings,
        app_name: Option<String>,
        window_title: Option<String>,
        pid: Option<i32>,
    ) -> Result<GhostSidecarResponse, GhostCursorError> {
        self.send_command(
            settings,
            GhostSidecarCommand::ListWindows {
                app_name,
                window_title,
                pid,
            },
        )
    }

    pub fn list_controls(
        &self,
        settings: &GhostCursorSettings,
        app_name: Option<String>,
        max_nodes: Option<u32>,
    ) -> Result<GhostSidecarResponse, GhostCursorError> {
        self.send_command(
            settings,
            GhostSidecarCommand::ListControls {
                app_name,
                window_id: None,
                window_title: None,
                pid: None,
                max_nodes,
            },
        )
    }

    pub fn snapshot_ax(
        &self,
        settings: &GhostCursorSettings,
        app_name: Option<String>,
        max_nodes: Option<u32>,
    ) -> Result<GhostSidecarResponse, GhostCursorError> {
        self.send_command(
            settings,
            GhostSidecarCommand::SnapshotAx {
                app_name,
                window_id: None,
                window_title: None,
                pid: None,
                max_nodes,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn preview(
        &self,
        settings: &GhostCursorSettings,
        app_name: Option<String>,
        target: Option<String>,
        control_id: Option<String>,
        intent: Option<String>,
        tone: Option<GhostTone>,
        hold_ms: Option<u64>,
        keep_visible: Option<bool>,
    ) -> Result<GhostSidecarResponse, GhostCursorError> {
        self.send_command(
            settings,
            GhostSidecarCommand::Preview {
                app_name,
                window_id: None,
                window_title: None,
                pid: None,
                target,
                control_id,
                intent,
                tone,
                duration_ms: Some(settings.pacing.glide_ms()),
                hold_ms,
                ttl_seconds: None,
                show_border: Some(true),
                keep_visible,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn act(
        &self,
        settings: &GhostCursorSettings,
        app_name: Option<String>,
        target: Option<String>,
        control_id: Option<String>,
        intent: Option<String>,
        allow_risky: bool,
        allow_cg_fallback: bool,
    ) -> Result<GhostSidecarResponse, GhostCursorError> {
        self.send_command(
            settings,
            GhostSidecarCommand::Act {
                app_name,
                window_id: None,
                window_title: None,
                pid: None,
                target,
                control_id,
                intent,
                duration_ms: Some(settings.pacing.glide_ms()),
                anticipation_ms: Some(settings.pacing.anticipation_ms()),
                preview_only: Some(settings.preview_only),
                allow_risky: Some(allow_risky),
                allow_cg_fallback: Some(allow_cg_fallback),
                show_border: Some(true),
                ttl_seconds: None,
            },
        )
    }

    /// Cancels any active operation if a sidecar is already running; never spawns a new process.
    pub fn abort_if_running(
        &self,
        reason: Option<String>,
    ) -> Result<Option<GhostSidecarResponse>, GhostCursorError> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = reason;
            Ok(None)
        }

        #[cfg(target_os = "macos")]
        {
            let proc = {
                let guard = self.process.lock();
                guard.as_ref().filter(|p| p.is_alive()).cloned()
            };
            let Some(proc) = proc else {
                return Ok(None);
            };
            let req = GhostSidecarRequest {
                id: self.next_request_id(),
                command: GhostSidecarCommand::Abort { reason },
            };
            proc.send(&req, Duration::from_secs(2)).map(Some)
        }
    }

    /// Hides overlays if a sidecar is already running; never spawns a new process.
    pub fn hide_if_running(&self) -> Result<Option<GhostSidecarResponse>, GhostCursorError> {
        #[cfg(not(target_os = "macos"))]
        {
            Ok(None)
        }

        #[cfg(target_os = "macos")]
        {
            let proc = {
                let guard = self.process.lock();
                guard.as_ref().filter(|p| p.is_alive()).cloned()
            };
            let Some(proc) = proc else {
                return Ok(None);
            };
            let req = GhostSidecarRequest {
                id: self.next_request_id(),
                command: GhostSidecarCommand::Hide,
            };
            proc.send(&req, Duration::from_secs(2)).map(Some)
        }
    }

    /// Gracefully stops and cleans up any running sidecar process.
    pub fn shutdown(&self) {
        #[cfg(target_os = "macos")]
        {
            let proc = self.process.lock().take();
            if let Some(proc) = proc {
                if proc.is_alive() {
                    let req = GhostSidecarRequest {
                        id: self.next_request_id(),
                        command: GhostSidecarCommand::Quit,
                    };
                    let _ = proc.send(&req, Duration::from_millis(400));
                }
                proc.terminate();
            }
        }
    }
}

impl Drop for GhostCursorSidecar {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Convenience helper checking whether a sidecar response represents a human takeover abort.
pub fn is_human_takeover_abort(reason: Option<GhostAbortReason>) -> bool {
    matches!(
        reason,
        Some(
            GhostAbortReason::EscPressed
                | GhostAbortReason::KeyPressed
                | GhostAbortReason::UserClicked
                | GhostAbortReason::UserScrolled
                | GhostAbortReason::MouseMoved
        )
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_control(
        id: &str,
        role: &str,
        label: &str,
        value: Option<&str>,
        x: f64,
        y: f64,
        secure: bool,
    ) -> GhostAxControl {
        GhostAxControl {
            id: id.to_string(),
            role: role.to_string(),
            label: label.to_string(),
            value: value.map(String::from),
            bounds: GhostRect {
                x,
                y,
                width: 80.0,
                height: 28.0,
            },
            enabled: true,
            supports_press: !secure,
            risky: crate::fast_action::is_risky_action_target(label),
            secure,
        }
    }

    fn sample_snapshot(
        title: &str,
        focused: Option<GhostAxControl>,
        controls: Vec<GhostAxControl>,
    ) -> GhostAxSnapshot {
        GhostAxSnapshot {
            window_id: Some(4182),
            pid: 4242,
            app_name: "Orca".to_string(),
            window_title: title.to_string(),
            window_bounds: GhostRect {
                x: 100.0,
                y: 50.0,
                width: 1200.0,
                height: 800.0,
            },
            focused_control: focused,
            controls,
            captured_at_ms: 1_735_369_200_000,
        }
    }

    #[test]
    fn diff_ax_snapshots_detects_no_op_when_identical() {
        let btn = sample_control("btn-1", "AXButton", "Toggle sidebar", None, 120.0, 70.0, false);
        let pre = sample_snapshot("computer-hud", Some(btn.clone()), vec![btn.clone()]);
        let post = sample_snapshot("computer-hud", Some(btn.clone()), vec![btn]);

        let diff = diff_ax_snapshots(&pre, &post);
        assert!(!diff.is_meaningful_change());
        assert!(diff.nodes_added.is_empty());
        assert!(diff.nodes_removed.is_empty());
        assert!(diff.value_changed.is_empty());
        assert!(!diff.focus_changed);
        assert!(!diff.title_changed);
    }

    #[test]
    fn diff_ax_snapshots_detects_added_removed_focus_title_and_value_changes() {
        let sidebar_btn =
            sample_control("btn-sidebar", "AXButton", "Toggle sidebar", None, 120.0, 70.0, false);
        let checkbox = sample_control(
            "chk-wrap",
            "AXCheckBox",
            "Word wrap",
            Some("0"),
            220.0,
            70.0,
            false,
        );
        let old_tab = sample_control("tab-old", "AXTab", "README.md", None, 300.0, 70.0, false);

        let checkbox_checked = sample_control(
            "chk-wrap",
            "AXCheckBox",
            "Word wrap",
            Some("1"),
            220.0,
            70.0,
            false,
        );
        let new_panel =
            sample_control("btn-diff", "AXButton", "Open Diff", None, 400.0, 70.0, false);

        let pre = sample_snapshot(
            "README.md — Orca",
            Some(sidebar_btn.clone()),
            vec![sidebar_btn.clone(), checkbox, old_tab],
        );
        let post = sample_snapshot(
            "ghost_cursor.rs — Orca",
            Some(new_panel.clone()),
            vec![sidebar_btn, checkbox_checked, new_panel],
        );

        let diff = diff_ax_snapshots(&pre, &post);
        assert!(diff.is_meaningful_change());
        assert_eq!(diff.nodes_added.len(), 1);
        assert_eq!(diff.nodes_added[0].id, "btn-diff");
        assert_eq!(diff.nodes_removed.len(), 1);
        assert_eq!(diff.nodes_removed[0].id, "tab-old");
        assert!(diff.focus_changed);
        assert_eq!(diff.previous_focus_id.as_deref(), Some("btn-sidebar"));
        assert_eq!(diff.current_focus_id.as_deref(), Some("btn-diff"));
        assert!(diff.title_changed);
        assert_eq!(diff.previous_title, "README.md — Orca");
        assert_eq!(diff.current_title, "ghost_cursor.rs — Orca");
        assert_eq!(diff.value_changed.len(), 1);
        assert_eq!(diff.value_changed[0].control_id, "chk-wrap");
        assert_eq!(diff.value_changed[0].before.as_deref(), Some("0"));
        assert_eq!(diff.value_changed[0].after.as_deref(), Some("1"));
    }

    #[test]
    fn diff_ax_snapshots_never_records_secure_field_values() {
        let pre_pw = sample_control(
            "pw-1",
            "AXSecureTextField",
            "Password",
            Some("secret-a"),
            150.0,
            150.0,
            true,
        );
        let post_pw = sample_control(
            "pw-1",
            "AXSecureTextField",
            "Password",
            Some("secret-b"),
            150.0,
            150.0,
            true,
        );

        let pre = sample_snapshot("Login", None, vec![pre_pw]);
        let post = sample_snapshot("Login", None, vec![post_pw]);
        let diff = diff_ax_snapshots(&pre, &post);
        assert!(diff.value_changed.is_empty());
    }

    #[test]
    fn diff_ax_snapshots_disambiguates_duplicate_control_fingerprints() {
        let a1 = sample_control("", "AXButton", "Close", None, 120.0, 70.0, false);
        let a2 = sample_control("", "AXButton", "Close", None, 121.0, 71.0, false);
        let pre = sample_snapshot("Orca", None, vec![a1.clone(), a2]);
        let post = sample_snapshot("Orca", None, vec![a1]);

        let diff = diff_ax_snapshots(&pre, &post);
        assert!(diff.is_meaningful_change());
        assert_eq!(diff.nodes_removed.len(), 1);
        assert!(diff.nodes_added.is_empty());
    }

    #[test]
    fn classify_control_risk_enforces_four_tiers_and_hard_blocks() {
        let safe_btn =
            sample_control("b1", "AXButton", "Toggle sidebar", None, 10.0, 10.0, false);
        let delete_btn =
            sample_control("b2", "AXButton", "Delete branch", None, 10.0, 10.0, false);
        let merge_btn =
            sample_control("b3", "AXButton", "Merge pull request", None, 10.0, 10.0, false);
        let send_btn = sample_control("b4", "AXButton", "Send", None, 10.0, 10.0, false);
        let sign_out_btn = sample_control("b5", "AXButton", "Sign Out", None, 10.0, 10.0, false);
        let pw_field =
            sample_control("pw", "AXSecureTextField", "Password", None, 10.0, 10.0, true);

        assert_eq!(
            classify_control_risk("Orca", "main", &safe_btn, true),
            GhostControlRiskTier::Tier0Inspect
        );
        assert_eq!(
            classify_control_risk("Orca", "main", &safe_btn, false),
            GhostControlRiskTier::Tier1Reversible
        );
        assert_eq!(
            classify_control_risk("Orca", "main", &delete_btn, false),
            GhostControlRiskTier::Tier2MutatingConfirm
        );
        assert_eq!(
            classify_control_risk("Orca", "main", &merge_btn, false),
            GhostControlRiskTier::Tier2MutatingConfirm
        );
        assert_eq!(
            classify_control_risk("Orca", "main", &send_btn, false),
            GhostControlRiskTier::Tier2MutatingConfirm
        );
        assert_eq!(
            classify_control_risk("Orca", "main", &sign_out_btn, false),
            GhostControlRiskTier::Tier2MutatingConfirm
        );

        // Tier 3 hard-blocks override inspect_only as well.
        assert_eq!(
            classify_control_risk("Orca", "main", &pw_field, false),
            GhostControlRiskTier::Tier3Forbidden
        );
        assert_eq!(
            classify_control_risk("Orca", "main", &pw_field, true),
            GhostControlRiskTier::Tier3Forbidden
        );
        assert_eq!(
            classify_control_risk("System Settings", "Privacy & Security", &safe_btn, false),
            GhostControlRiskTier::Tier3Forbidden
        );
        assert_eq!(
            classify_control_risk("Keychain Access", "login", &safe_btn, false),
            GhostControlRiskTier::Tier3Forbidden
        );
        assert_eq!(
            classify_control_risk("1Password", "Vault", &safe_btn, false),
            GhostControlRiskTier::Tier3Forbidden
        );
        assert_eq!(
            classify_control_risk("Chrome", "Stripe Checkout", &safe_btn, false),
            GhostControlRiskTier::Tier3Forbidden
        );
    }

    #[test]
    fn allowlist_and_disabled_settings_gate_apps_strictly() {
        let mut settings = GhostCursorSettings::default();
        assert!(!is_app_allowed_by_settings(&settings, "Orca"));

        settings.enabled = true;
        assert!(is_app_allowed_by_settings(&settings, "Orca"));
        assert!(is_app_allowed_by_settings(&settings, "visual studio code"));
        assert!(!is_app_allowed_by_settings(&settings, "Slack"));
        assert!(!is_app_allowed_by_settings(&settings, "System Settings"));

        settings.allowlist_only = false;
        assert!(is_app_allowed_by_settings(&settings, "Slack"));
        assert!(!is_app_allowed_by_settings(&settings, "Keychain Access"));
    }

    #[test]
    fn sidecar_never_spawns_when_disabled() {
        let settings = GhostCursorSettings::default();
        assert!(!settings.enabled);
        let sidecar = GhostCursorSidecar::with_binary("/nonexistent/should-never-run");

        let err = sidecar
            .list_controls(&settings, Some("Orca".into()), None)
            .unwrap_err();
        assert_eq!(err, GhostCursorError::Disabled);
        assert!(!sidecar.is_running());

        assert_eq!(sidecar.hide_if_running().unwrap(), None);
        assert_eq!(sidecar.abort_if_running(None).unwrap(), None);
        assert!(!sidecar.is_running());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sidecar_roundtrips_bidirectional_ndjson_with_real_binary() {
        use shared_types::GhostActionOutcome;

        let Some(bin) = resolve_ghost_cursor_binary(None) else {
            return;
        };
        let settings = GhostCursorSettings {
            enabled: true,
            ..Default::default()
        };

        let sidecar = GhostCursorSidecar::with_binary(bin).with_timeout(Duration::from_secs(5));
        let hide_resp = sidecar
            .send_command(&settings, GhostSidecarCommand::Hide)
            .expect("hide command should round-trip");
        assert!(hide_resp.ok);
        assert_eq!(hide_resp.outcome, GhostActionOutcome::Hidden);
        assert!(sidecar.is_running());

        let abort_resp = sidecar
            .abort_if_running(Some("test_abort".into()))
            .expect("abort should succeed")
            .expect("sidecar should be running");
        assert!(abort_resp.ok);
        assert_eq!(abort_resp.outcome, GhostActionOutcome::Aborted);
        assert_eq!(abort_resp.abort_reason, Some(GhostAbortReason::ExplicitAbort));

        let list_win_resp = sidecar
            .list_windows(&settings, None, None, None)
            .expect("list_windows should round-trip");
        assert!(
            matches!(
                list_win_resp.outcome,
                GhostActionOutcome::Ok | GhostActionOutcome::AxError
            ),
            "unexpected list_windows outcome: {:?}",
            list_win_resp.outcome
        );

        sidecar.shutdown();
        assert!(!sidecar.is_running());
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn sidecar_reports_unsupported_platform_when_enabled_on_non_macos() {
        let settings = GhostCursorSettings {
            enabled: true,
            ..Default::default()
        };
        let sidecar = GhostCursorSidecar::new();
        let err = sidecar
            .list_controls(&settings, Some("Orca".into()), None)
            .unwrap_err();
        assert_eq!(err, GhostCursorError::UnsupportedPlatform(std::env::consts::OS));
        assert!(!sidecar.is_running());
    }
}
