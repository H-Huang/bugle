use anyhow::Result;
#[cfg(target_os = "macos")]
use serde::Deserialize;
use shared_types::ActiveWindowInfo;

#[derive(Debug, Clone, Default)]
pub struct WindowContext {
    pub info: ActiveWindowInfo,
    pub ax_text: Option<String>,
}

pub trait WindowInspector: Send + Sync {
    fn inspect_active_window(&self) -> Result<WindowContext>;

    /// Returns true when the OS reports Secure Event Input (password field, sudo prompt,
    /// lock screen). Production inspectors query the OS; test mocks default to `false` so
    /// unit tests remain hermetic when run on a locked workstation.
    fn is_secure_event_input_enabled(&self) -> bool {
        false
    }

    /// Lightweight metadata lookup used when Secure Event Input is active so we can record
    /// a redacted snapshot without touching the Accessibility tree.
    fn inspect_focused_window_basic(&self) -> ActiveWindowInfo {
        ActiveWindowInfo::default()
    }

    /// Inspects the active window while evaluating `is_blocked(&info)` BEFORE expensive
    /// Accessibility tree traversal so private/blocked apps (1Password, Keychain, Incognito)
    /// never have their UI text dumped.
    fn inspect_active_window_guarded(
        &self,
        need_url_for_privacy: bool,
        is_blocked: &dyn Fn(&ActiveWindowInfo) -> Option<String>,
    ) -> Result<(WindowContext, Option<String>)> {
        let _ = need_url_for_privacy;
        let ctx = self.inspect_active_window()?;
        let reason = is_blocked(&ctx.info);
        Ok((ctx, reason))
    }
}

#[derive(Default)]
pub struct DefaultWindowInspector;

#[cfg(target_os = "macos")]
#[derive(Debug, Deserialize)]
struct AxPayload {
    title: Option<String>,
    url: Option<String>,
    text: Option<String>,
}

#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AxFocusedContext {
    pub window_title: Option<String>,
    pub window_document: Option<String>,
    pub focused_role: Option<String>,
    pub focused_label: Option<String>,
    pub focused_id: Option<String>,
    #[serde(default)]
    pub focused_editable: Option<bool>,
    pub tab_title: Option<String>,
    pub landmark: Option<String>,
    pub web_title: Option<String>,
    pub web_url: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteractionKind {
    AppSwitch,
    Click,
    Shortcut,
    MouseUp,
    RightClick,
    /// User pressed Backspace/Delete (`x == 0.0`), Option/Cmd+Backspace (`x == 2.0`), or Cmd+Z Undo (`x == 1.0`).
    /// Never captures typed characters; synthetic HUD keystrokes are filtered out natively.
    BackspaceOrUndo,
    /// User manually pressed Return / Keypad Enter without Shift (`x == 1.0` when Cmd+Return).
    /// Synthetic HUD submit keystrokes are filtered out natively.
    ManualReturn,
    /// User scrolled the mouse wheel or trackpad (debounced natively).
    Scroll,
}

impl InteractionKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            InteractionKind::AppSwitch => "app_switch",
            InteractionKind::Click => "click",
            InteractionKind::Shortcut => "shortcut",
            InteractionKind::MouseUp => "mouse_up",
            InteractionKind::RightClick => "right_click",
            InteractionKind::BackspaceOrUndo => "backspace_or_undo",
            InteractionKind::ManualReturn => "manual_return",
            InteractionKind::Scroll => "scroll",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InteractionEvent {
    pub kind: InteractionKind,
    pub x: f64,
    pub y: f64,
}

/// Endpoints and click count of the most recent global text-selection pointer gesture
/// (drag, double/triple-click, or Shift+Click) in top-left Accessibility coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectionGesture {
    pub down_x: f64,
    pub down_y: f64,
    pub up_x: f64,
    pub up_y: f64,
    pub click_count: i32,
}

impl SelectionGesture {
    pub fn drag_distance(&self) -> f64 {
        (self.up_x - self.down_x).hypot(self.up_y - self.down_y)
    }
}

#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClickedElementInfo {
    pub pid: u32,
    pub role: Option<String>,
    pub label: Option<String>,
}

/// Fast (<2ms) lookup of the UI element under a screen click coordinate `(ax_x, ax_y)`.
/// Returns `None` on non-macOS platforms, for our own HUD window, password fields, or overlays.
pub fn inspect_clicked_element(ax_x: f64, ax_y: f64) -> Option<ClickedElementInfo> {
    #[cfg(target_os = "macos")]
    {
        let self_pid = std::process::id();
        let json = crate::macos_ffi::ax_element_at_position(ax_x, ax_y, self_pid)?;
        let mut parsed: ClickedElementInfo = serde_json::from_str(&json).ok()?;
        parsed.label = parsed
            .label
            .as_deref()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !is_generic_input_label(l))
            .map(|l| truncate_context_label(l, 48));
        Some(parsed)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (ax_x, ax_y);
        None
    }
}

#[derive(Debug, Clone, Default, serde::Deserialize, serde::Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SelectedTextInfo {
    pub text: String,
    pub has_bounds: bool,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub mouse_x: f64,
    pub mouse_y: f64,
    #[serde(default)]
    pub hit_pid: Option<u32>,
    #[serde(default)]
    pub hit_app_name: Option<String>,
    #[serde(default)]
    pub hit_bundle_id: Option<String>,
    #[serde(default)]
    pub hit_window_title: Option<String>,
    /// `true` when the AX element holding this selection is an editable input, text area,
    /// URL bar, code editor, or terminal (as opposed to read-only content).
    #[serde(default)]
    pub is_editable: bool,
    /// For canvas/GPU terminals (`xterm.js` in Orca/VS Code/Cursor, Ghostty, Alacritty, Kitty)
    /// that do not expose `AXSelectedText`, holds the target PID so exact selected text is
    /// extracted lazily (via transient Copy + clipboard restore) ONLY if the user clicks Explain.
    #[serde(default)]
    pub deferred_copy_pid: Option<u32>,
}

/// Fast (<1ms on macOS) computer-wide activity probe across all displays:
/// collects visible on-screen windows, external active audio input/output apps, and camera status.
/// Runs on a slow (~1.5s) background cadence and never blocks the dictation/speech path.
pub fn inspect_computer_activity() -> shared_types::ComputerActivitySnapshot {
    #[cfg(target_os = "macos")]
    {
        if let Some(json) = crate::macos_ffi::macos_computer_activity_json() {
            if let Ok(snap) = serde_json::from_str::<shared_types::ComputerActivitySnapshot>(&json) {
                return snap;
            }
        }
        shared_types::ComputerActivitySnapshot::default()
    }
    #[cfg(target_os = "linux")]
    {
        inspect_computer_activity_linux()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        shared_types::ComputerActivitySnapshot::default()
    }
}

#[cfg(any(target_os = "macos", target_os = "linux", all(test, unix)))]
fn run_command_stdout_bounded(
    program: &str,
    args: &[&str],
    timeout: std::time::Duration,
    max_stdout_bytes: u64,
) -> Option<String> {
    use std::io::Read;
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let mut child = std::process::Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    // Drain stdout concurrently on a bounded reader thread so subprocesses emitting more than
    // the OS pipe buffer (16-64 KB) cannot deadlock waiting on `try_wait()`.
    let reader_handle = child.stdout.take().map(|mut out| {
        std::thread::spawn(move || {
            let cap = max_stdout_bytes as usize;
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                match out.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if buf.len() < cap {
                            let take = n.min(cap - buf.len());
                            buf.extend_from_slice(&chunk[..take]);
                        }
                    }
                }
            }
            buf
        })
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let bytes = reader_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let status = status?;
    if !status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(target_os = "linux")]
fn inspect_computer_activity_linux() -> shared_types::ComputerActivitySnapshot {
    let mut snap = shared_types::ComputerActivitySnapshot::default();
    let self_pid = std::process::id();

    // Parse PulseAudio / PipeWire active capture (source-outputs) & playback (sink-inputs)
    // via `pactl` when available; silently skipped on headless/minimal environments.
    if let Some(text) = run_command_stdout_bounded(
        "pactl",
        &["list", "source-outputs"],
        std::time::Duration::from_millis(1500),
        256 * 1024,
    ) {
        for app in parse_pactl_stream_blocks(&text, true, self_pid) {
            if app.is_running_input {
                snap.external_mic_in_use = true;
            }
            snap.active_audio_apps.push(app);
        }
    }
    if let Some(text) = run_command_stdout_bounded(
        "pactl",
        &["list", "sink-inputs"],
        std::time::Duration::from_millis(1500),
        256 * 1024,
    ) {
        for app in parse_pactl_stream_blocks(&text, false, self_pid) {
            if let Some(existing) = snap.active_audio_apps.iter_mut().find(|a| a.pid == app.pid) {
                existing.is_running_output = true;
            } else {
                snap.active_audio_apps.push(app);
            }
        }
    }
    snap
}

#[cfg(any(target_os = "linux", test))]
fn parse_pactl_stream_blocks(
    text: &str,
    is_input: bool,
    self_pid: u32,
) -> Vec<shared_types::ActiveAudioApp> {
    let mut out = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_pid: Option<u32> = None;
    let mut cur_corked = false;

    let flush = |out: &mut Vec<shared_types::ActiveAudioApp>,
                 cur_name: &mut Option<String>,
                 cur_pid: &mut Option<u32>,
                 cur_corked: &mut bool| {
        if !*cur_corked {
            if let (Some(name), Some(pid)) = (cur_name.take(), cur_pid.take()) {
                if pid > 0 && pid != self_pid && !name.is_empty() {
                    out.push(shared_types::ActiveAudioApp {
                        app_name: name,
                        bundle_id: None,
                        pid,
                        is_running_input: is_input,
                        is_running_output: !is_input,
                    });
                }
            }
        }
        *cur_name = None;
        *cur_pid = None;
        *cur_corked = false;
    };

    for raw in text.lines() {
        let line = raw.trim();
        if line.starts_with("Source Output #") || line.starts_with("Sink Input #") {
            flush(&mut out, &mut cur_name, &mut cur_pid, &mut cur_corked);
            continue;
        }
        if let Some(val) = line.strip_prefix("Corked:") {
            cur_corked = val.trim().eq_ignore_ascii_case("yes");
        } else if let Some(val) = line.strip_prefix("application.name = ") {
            cur_name = Some(val.trim().trim_matches('"').to_string());
        } else if let Some(val) = line.strip_prefix("application.process.id = ") {
            cur_pid = val.trim().trim_matches('"').parse::<u32>().ok();
        }
    }
    flush(&mut out, &mut cur_name, &mut cur_pid, &mut cur_corked);
    out
}

/// Fast (<2ms) Accessibility check for whether the currently focused element in `pid`
/// accepts editable text input (e.g., an input box, textarea, or `contenteditable` editor).
/// Returns `None` on non-macOS or when Accessibility permission is unavailable.
pub fn inspect_focused_element_editable(pid: u32) -> Option<bool> {
    #[cfg(target_os = "macos")]
    {
        if pid == 0 || pid == std::process::id() {
            return None;
        }
        crate::macos_ffi::ax_is_focused_element_editable(pid as i32)
    }
    #[cfg(target_os = "linux")]
    {
        crate::linux_a11y::inspect_focused_element_editable(pid)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = pid;
        None
    }
}

/// Returns the endpoints and click count of the most recent text-selection gesture on macOS.
pub fn last_selection_gesture() -> Option<SelectionGesture> {
    #[cfg(target_os = "macos")]
    {
        let (down_x, down_y, up_x, up_y, click_count) =
            crate::macos_ffi::macos_last_selection_gesture()?;
        Some(SelectionGesture {
            down_x,
            down_y,
            up_x,
            up_y,
            click_count,
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Fast (<3ms) check whether a drag/multi-click gesture occurred strictly inside a canvas or
/// GPU-rendered terminal pane (`xterm.js` `xterm-screen` in Orca/VS Code/Cursor, or inner content
/// area of Ghostty/Alacritty/Kitty/WezTerm). Never touches the clipboard.
pub fn is_canvas_terminal_selection_surface(pid: u32, gesture: SelectionGesture) -> bool {
    #[cfg(target_os = "macos")]
    {
        if pid == 0 || pid == std::process::id() {
            return false;
        }
        crate::macos_ffi::ax_canvas_terminal_selection_surface(
            pid as i32,
            gesture.down_x,
            gesture.down_y,
            gesture.up_x,
            gesture.up_y,
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, gesture);
        false
    }
}

/// Fast (<3ms) selected-text lookup for the focused element of `pid` (used by Highlight-to-Ask).
/// Returns `None` on unsupported platforms, for password fields, or when selection is empty / too long.
pub fn inspect_selected_text(pid: u32) -> Option<SelectedTextInfo> {
    #[cfg(target_os = "macos")]
    {
        if pid == 0 || pid == std::process::id() {
            return None;
        }
        let json = crate::macos_ffi::ax_selected_text(pid as i32)?;
        let parsed: SelectedTextInfo = serde_json::from_str(&json).ok()?;
        let trimmed = parsed.text.trim();
        if trimmed.len() < 2 || trimmed.len() > 420 {
            return None;
        }
        Some(SelectedTextInfo {
            text: trimmed.to_string(),
            ..parsed
        })
    }
    #[cfg(target_os = "linux")]
    {
        crate::linux_a11y::inspect_selected_text(pid)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = pid;
        None
    }
}

/// Fast (<5ms) Accessibility lookup of the word or UI element directly under `(ax_x, ax_y)`.
/// Used on right-click to offer an instant Explain pill even when no text was pre-selected.
pub fn inspect_text_at_position(ax_x: f64, ax_y: f64) -> Option<SelectedTextInfo> {
    #[cfg(target_os = "macos")]
    {
        let self_pid = std::process::id();
        let json = crate::macos_ffi::ax_text_at_position(ax_x, ax_y, self_pid)?;
        let parsed: SelectedTextInfo = serde_json::from_str(&json).ok()?;
        let trimmed = parsed.text.trim();
        if trimmed.len() < 2 || trimmed.len() > 420 {
            return None;
        }
        Some(SelectedTextInfo {
            text: trimmed.to_string(),
            ..parsed
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (ax_x, ax_y);
        None
    }
}

/// Extracted Accessibility text (and optional browser URL) for a target window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedWindowAxText {
    pub text: String,
    pub url: Option<String>,
}

/// Fast (<20ms) Accessibility text extraction for a specific window PID (used by Anchor Pill
/// context inspection without triggering a full screenshot/OCR pass).
pub fn extract_window_ax_text(pid: u32, max_nodes: i32, max_chars: i32) -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        if pid == 0 || pid == std::process::id() {
            return None;
        }
        let raw = crate::macos_ffi::ax_extract_focused_window(pid as i32, max_nodes, max_chars)?;
        let parsed: AxPayload = serde_json::from_str(&raw).ok()?;
        parsed
            .text
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }
    #[cfg(target_os = "linux")]
    {
        crate::linux_a11y::extract_window_ax_text(pid, max_nodes, max_chars)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (pid, max_nodes, max_chars);
        None
    }
}

/// Non-focus-stealing Accessibility text extraction for a specific window (matched by `window_id`
/// and optional `title_hint` under `pid`), prioritizing `AXWebArea` content so scrolled web pages
/// and Electron documents return full DOM text rather than browser toolbar/tab-strip chrome.
pub fn extract_target_window_ax_text(
    pid: u32,
    window_id: u32,
    title_hint: Option<&str>,
    max_nodes: i32,
    max_chars: i32,
    timeout_ms: i32,
) -> Option<ExtractedWindowAxText> {
    if pid == 0 || pid == std::process::id() {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        let raw = crate::macos_ffi::ax_extract_window_by_id(
            pid as i32,
            window_id,
            title_hint,
            max_nodes,
            max_chars,
            timeout_ms,
        )?;
        let parsed: AxPayload = serde_json::from_str(&raw).ok()?;
        let text = parsed
            .text
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())?;
        let url = parsed
            .url
            .map(|s| s.trim().to_string())
            .filter(|s| s.starts_with("http://") || s.starts_with("https://"));
        Some(ExtractedWindowAxText { text, url })
    }
    #[cfg(target_os = "linux")]
    {
        let _ = (window_id, title_hint, timeout_ms);
        let text = crate::linux_a11y::extract_window_ax_text(pid, max_nodes, max_chars)?;
        Some(ExtractedWindowAxText { text, url: None })
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (window_id, title_hint, max_nodes, max_chars, timeout_ms);
        None
    }
}

#[cfg(target_os = "macos")]
static INTERACTION_TX: std::sync::OnceLock<tokio::sync::mpsc::Sender<InteractionEvent>> =
    std::sync::OnceLock::new();

#[cfg(target_os = "macos")]
extern "C" fn on_macos_interaction(kind: u32, x: f64, y: f64) {
    let mapped = match kind {
        1 => InteractionKind::AppSwitch,
        2 => InteractionKind::Click,
        3 => InteractionKind::Shortcut,
        4 => InteractionKind::MouseUp,
        5 => InteractionKind::RightClick,
        6 => InteractionKind::BackspaceOrUndo,
        7 => InteractionKind::ManualReturn,
        8 => InteractionKind::Scroll,
        _ => return,
    };
    if let Some(tx) = INTERACTION_TX.get() {
        let _ = tx.try_send(InteractionEvent {
            kind: mapped,
            x,
            y,
        });
    }
}

/// Starts the lightweight OS interaction monitor (app activation, left mouse clicks, and
/// prompt-free navigation shortcuts when Input Monitoring is already enabled) and returns a
/// bounded receiver that wakes the context tracker immediately on user interaction.
pub fn start_interaction_monitor() -> tokio::sync::mpsc::Receiver<InteractionEvent> {
    let (tx, rx) = tokio::sync::mpsc::channel(128);
    #[cfg(target_os = "macos")]
    {
        if INTERACTION_TX.set(tx).is_ok() {
            crate::macos_ffi::start_macos_interaction_monitor(
                std::process::id(),
                on_macos_interaction,
            );
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = tx;
    }
    rx
}

/// Pluggable app-specific granular context enricher (e.g. an external workspace/tab adapter
/// registered from `crates/adapters` at app startup) so core `perception::window` stays free
/// of third-party app CLI polling and layout parsing.
pub trait ContextEnricher: Send + Sync {
    /// Stable adapter identifier (e.g. `"orca"`).
    fn id(&self) -> &'static str;

    /// Returns `true` when this enricher handles the given focused window.
    fn matches(&self, info: &ActiveWindowInfo) -> bool;

    /// Returns `Some((context_label, context_key))` when this enricher can provide a richer
    /// sub-context than generic Accessibility / window-title inspection.
    fn enrich(
        &self,
        info: &ActiveWindowInfo,
        ax: Option<&AxFocusedContext>,
    ) -> Option<(String, String)>;

    /// Invalidates any cached external metadata and kicks off a non-blocking background refresh.
    fn invalidate_cache(&self) {}
}

fn context_enrichers() -> &'static parking_lot::RwLock<Vec<std::sync::Arc<dyn ContextEnricher>>> {
    static ENRICHERS: std::sync::OnceLock<
        parking_lot::RwLock<Vec<std::sync::Arc<dyn ContextEnricher>>>,
    > = std::sync::OnceLock::new();
    ENRICHERS.get_or_init(|| parking_lot::RwLock::new(Vec::new()))
}

/// Registers an app-specific `ContextEnricher` (idempotent per `enricher.id()`).
pub fn register_context_enricher(enricher: std::sync::Arc<dyn ContextEnricher>) {
    let mut guard = context_enrichers().write();
    if let Some(existing) = guard.iter_mut().find(|e| e.id() == enricher.id()) {
        *existing = enricher;
    } else {
        guard.push(enricher);
    }
}

/// Returns the registered enricher ID matching `info`, if any.
pub fn matched_context_enricher_id(info: &ActiveWindowInfo) -> Option<&'static str> {
    let guard = context_enrichers().read();
    guard.iter().find(|e| e.matches(info)).map(|e| e.id())
}

/// Invalidates cached state for any registered enricher matching `info`.
/// Returns `true` if a matching enricher was found and invalidated.
pub fn invalidate_context_enricher_for(info: &ActiveWindowInfo) -> bool {
    let matched: Vec<std::sync::Arc<dyn ContextEnricher>> = {
        let guard = context_enrichers().read();
        guard
            .iter()
            .filter(|e| e.matches(info))
            .cloned()
            .collect()
    };
    if matched.is_empty() {
        return false;
    }
    for enricher in matched {
        enricher.invalidate_cache();
    }
    true
}

fn run_registered_context_enricher(
    info: &ActiveWindowInfo,
    ax: Option<&AxFocusedContext>,
) -> Option<(String, String)> {
    let matched: Vec<std::sync::Arc<dyn ContextEnricher>> = {
        let guard = context_enrichers().read();
        guard
            .iter()
            .filter(|e| e.matches(info))
            .cloned()
            .collect()
    };
    for enricher in matched {
        if let Some(res) = enricher.enrich(info, ax) {
            return Some(res);
        }
    }
    None
}

#[cfg(target_os = "macos")]
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TopOtherWindowPayload {
    app_name: String,
    window_title: String,
    #[serde(default)]
    bundle_id: Option<String>,
    pid: u32,
    #[serde(default)]
    window_id: Option<u32>,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
}

/// Pure helper for non-macOS platforms: when the OS reports our own HUD PID as active,
/// preserve the last known external window (or Z-order underneath window) so clicking HUD
/// buttons never loses the target app.
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn resolve_non_self_window(
    current: ActiveWindowInfo,
    self_pid: u32,
    underneath_fallback: impl FnOnce() -> Option<ActiveWindowInfo>,
    cached_last: &mut Option<ActiveWindowInfo>,
) -> ActiveWindowInfo {
    let is_self = current.pid == Some(self_pid);
    if !is_self && (!current.app_name.is_empty() || !current.window_title.is_empty()) {
        *cached_last = Some(current.clone());
        return current;
    }
    if is_self {
        if let Some(win) = underneath_fallback() {
            *cached_last = Some(win.clone());
            return win;
        }
        if let Some(prev) = cached_last.clone() {
            return prev;
        }
    }
    current
}

#[cfg(not(target_os = "macos"))]
fn last_non_hud_window() -> &'static parking_lot::Mutex<Option<ActiveWindowInfo>> {
    static LAST: std::sync::OnceLock<parking_lot::Mutex<Option<ActiveWindowInfo>>> =
        std::sync::OnceLock::new();
    LAST.get_or_init(|| parking_lot::Mutex::new(None))
}

/// Lightweight lookup of the currently focused (or underneath-HUD) application window.
/// Does NOT run Accessibility tree extraction, AppleScript, screenshot capture, or OCR.
pub fn inspect_focused_window_basic() -> ActiveWindowInfo {
    inspect_focused_window_basic_with_id().0
}

fn inspect_focused_window_basic_with_id() -> (ActiveWindowInfo, Option<u32>) {
    let mut info = ActiveWindowInfo::default();
    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut window_id: Option<u32> = None;

    #[cfg(target_os = "macos")]
    {
        // Use our null-checked, @autoreleasepool-wrapped single-pass CGWindowList helper so
        // polling never leaks ObjC objects, never derefs a NULL window list during sleep/lock,
        // and populates real NSRunningApplication.bundleIdentifier instead of bundleURL.path.
        let self_pid = std::process::id();
        if let Some(json_str) = crate::macos_ffi::macos_focused_window(self_pid) {
            if let Ok(win) = serde_json::from_str::<TopOtherWindowPayload>(&json_str) {
                info.app_name = win.app_name;
                info.window_title = win.window_title;
                info.pid = Some(win.pid);
                window_id = win.window_id.filter(|&id| id != 0);
                info.x = win.x;
                info.y = win.y;
                info.width = win.width;
                info.height = win.height;
                info.bundle_id = win.bundle_id;
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        if let Ok(active) = active_win_pos_rs::get_active_window() {
            info.app_name = active.app_name;
            info.window_title = active.title;
            info.pid = Some(active.process_id as u32);
            info.x = active.position.x as i32;
            info.y = active.position.y as i32;
            info.width = active.position.width.max(0.0) as u32;
            info.height = active.position.height.max(0.0) as u32;
            if !active.process_path.as_os_str().is_empty() {
                info.bundle_id = Some(active.process_path.to_string_lossy().into_owned());
            }
        }
        let self_pid = std::process::id();
        let mut guard = last_non_hud_window().lock();
        info = resolve_non_self_window(
            info,
            self_pid,
            || {
                #[cfg(target_os = "windows")]
                {
                    crate::platform_window::find_top_other_window_windows(self_pid)
                }
                #[cfg(not(target_os = "windows"))]
                {
                    None
                }
            },
            &mut guard,
        );
    }

    (info, window_id)
}

/// Fast focused-window inspection for privacy guards & live previews (skips expensive 240-node
/// Accessibility text extraction, and only queries cached browser URL when `need_url` is true).
pub fn inspect_focused_window_for_privacy(need_url: bool) -> ActiveWindowInfo {
    inspect_focused_window_for_privacy_with_id(need_url).0
}

#[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
pub fn inspect_focused_window_for_privacy_with_id(
    need_url: bool,
) -> (ActiveWindowInfo, Option<u32>) {
    let (mut info, window_id) = inspect_focused_window_basic_with_id();
    #[cfg(target_os = "macos")]
    if need_url && info.url.is_none() && info.pid != Some(std::process::id()) {
        let meta = fetch_macos_browser_url_cached(
            info.pid,
            window_id,
            &info.app_name,
            &info.window_title,
        );
        if info.url.is_none() {
            info.url = meta.url;
        }
        info.is_private |= meta.is_private;
    }
    #[cfg(not(target_os = "macos"))]
    let _ = need_url;
    (info, window_id)
}

fn is_generic_input_label(label: &str) -> bool {
    let low = label
        .trim()
        .trim_end_matches(['.', '…', ':', ' '])
        .to_lowercase();
    low.len() < 2
        || matches!(
            low.as_str(),
            "search"
                | "find"
                | "filter"
                | "input"
                | "prompt"
                | "message"
                | "chat"
                | "text"
                | "editor"
                | "terminal"
                | "type a message"
                | "write a message"
                | "send a message"
                | "ask anything"
                | "ask a follow-up"
                | "ask a question"
                | "enter message"
                | "new message"
        )
}

fn clean_window_title_for_app(app_name: &str, raw_title: &str) -> Option<String> {
    let mut t = raw_title.trim().to_string();
    if t.is_empty() {
        return None;
    }
    let app = app_name.trim();
    if !app.is_empty() {
        for sep in [" — ", " - ", " – ", " | ", " · "] {
            let suffix = format!("{sep}{app}");
            if t.len() > suffix.len() {
                let split = t.len() - suffix.len();
                if t.is_char_boundary(split) && t[split..].eq_ignore_ascii_case(&suffix) {
                    t.truncate(split);
                    t = t.trim().to_string();
                }
            }
        }
        if t.eq_ignore_ascii_case(app) {
            return None;
        }
    }
    if t.is_empty() {
        None
    } else {
        Some(truncate_context_label(&t, 64))
    }
}

pub fn truncate_context_label(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let cut: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{}…", cut.trim_end())
}

pub fn normalize_context_key_part(s: &str) -> String {
    s.trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn extract_url_host(raw_url: &str) -> Option<String> {
    let trimmed = raw_url.trim();
    let without_scheme = if trimmed
        .get(..8)
        .is_some_and(|s| s.eq_ignore_ascii_case("https://"))
    {
        &trimmed[8..]
    } else if trimmed
        .get(..7)
        .is_some_and(|s| s.eq_ignore_ascii_case("http://"))
    {
        &trimmed[7..]
    } else {
        return None;
    };
    let authority = without_scheme.split(['/', '?', '#']).next()?.trim();
    let host_port = authority
        .rsplit_once('@')
        .map_or(authority, |(_, after_at)| after_at)
        .trim();
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        let end = rest.find(']')?;
        let inner = rest[..end].trim();
        if inner.is_empty() {
            return None;
        }
        &host_port[..=end + 1]
    } else {
        let raw_host = host_port.split(':').next()?.trim();
        raw_host
            .strip_prefix("www.")
            .or_else(|| {
                raw_host
                    .get(..4)
                    .is_some_and(|p| p.eq_ignore_ascii_case("www."))
                    .then(|| &raw_host[4..])
            })
            .unwrap_or(raw_host)
    };
    if host.is_empty() {
        None
    } else {
        Some(host.to_lowercase())
    }
}

fn format_document_label(raw_doc: &str) -> Option<String> {
    let trimmed = raw_doc.trim();
    if trimmed.is_empty() || trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return None;
    }
    let path_str = trimmed
        .strip_prefix("file://")
        .unwrap_or(trimmed)
        .replace("%20", " ");
    let parts: Vec<&str> = path_str
        .split('/')
        .filter(|p| !p.is_empty())
        .collect();
    match parts.as_slice() {
        [] => None,
        [only] => Some(truncate_context_label(only, 56)),
        [.., parent, leaf] => Some(truncate_context_label(&format!("{parent} / {leaf}"), 56)),
    }
}

fn format_focused_element_label(ax: &AxFocusedContext) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    for raw in [
        ax.focused_label.as_deref(),
        ax.focused_id.as_deref(),
        ax.landmark.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !parts
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(trimmed))
        {
            parts.push(trimmed.to_string());
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(truncate_context_label(&parts.join(" · "), 96))
    }
}

fn derive_granular_context(
    info: &ActiveWindowInfo,
    ax: Option<&AxFocusedContext>,
    term_proc: Option<&crate::process_tree::TerminalProcessInfo>,
) -> (Option<String>, Option<String>) {
    let app = info.app_name.trim();
    let app_norm = normalize_context_key_part(app);

    // 1. Browser URL + tab title (works for Chrome, Arc, Safari, Brave, Edge, Firefox, etc.).
    let effective_url = info
        .url
        .as_deref()
        .or_else(|| ax.and_then(|a| a.web_url.as_deref()));
    if let Some(host) = effective_url.and_then(extract_url_host) {
        let tab = clean_window_title_for_app(app, &info.window_title)
            .or_else(|| {
                ax.and_then(|a| a.web_title.as_deref())
                    .and_then(|t| clean_window_title_for_app(app, t))
            });
        let label = match tab.as_deref() {
            Some(t) if !t.to_lowercase().contains(&host) => {
                truncate_context_label(&format!("{host} · {t}"), 64)
            }
            Some(t) => truncate_context_label(t, 64),
            None => host.clone(),
        };
        let key = format!(
            "web:{host}|{}",
            normalize_context_key_part(tab.as_deref().unwrap_or(""))
        );
        return (Some(label), Some(key));
    }

    // 3. Universal AX selected tab (Terminal tabs, Xcode tabs, multi-tab native & Electron apps).
    if let Some(tab) = ax
        .and_then(|a| a.tab_title.as_deref())
        .map(str::trim)
        .filter(|t| !t.is_empty() && !t.eq_ignore_ascii_case(app))
    {
        let label = truncate_context_label(tab, 64);
        let key = format!("app:{app_norm}|tab:{}", normalize_context_key_part(&label));
        return (Some(label), Some(key));
    }

    // 4. Native AXDocument path (Xcode, Terminal, TextEdit, Finder, Preview, etc.).
    if let Some(doc_label) = ax
        .and_then(|a| a.window_document.as_deref())
        .and_then(format_document_label)
    {
        let key = format!(
            "app:{app_norm}|doc:{}",
            normalize_context_key_part(&doc_label)
        );
        return (Some(doc_label), Some(key));
    }

    // 4b. Terminal descendant process + CWD context (e.g. `computer-hud · claude` or `computer-hud · zsh`)
    // when AX didn't already provide a specific tab or document path.
    if let Some(tp) = term_proc {
        if let Some((label, key)) = crate::process_tree::format_terminal_cwd_context(
            tp.cwd.as_deref(),
            Some(tp.process_name.as_str()),
        ) {
            return (Some(label), Some(key));
        }
    }

    // 5. Specific conversation/channel input label (e.g. Slack "Message #engineering", Discord "Message #general").
    let specific_input = ax
        .and_then(|a| a.focused_label.as_deref())
        .map(str::trim)
        .filter(|l| !l.is_empty() && !is_generic_input_label(l))
        .and_then(|l| {
            let low = l.to_lowercase();
            if low.starts_with("message ") || low.starts_with("reply to ") || low.starts_with("chat with ") {
                Some(truncate_context_label(l, 56))
            } else {
                None
            }
        });
    if let Some(input_ctx) = specific_input {
        let key = format!(
            "app:{app_norm}|chat:{}",
            normalize_context_key_part(&input_ctx)
        );
        return (Some(input_ctx), Some(key));
    }

    // 6. Meaningful cleaned window title (VS Code/Cursor file+project, Slack channel, Linear issue, Notion page).
    let effective_title = if !info.window_title.trim().is_empty() {
        info.window_title.as_str()
    } else {
        ax.and_then(|a| a.window_title.as_deref()).unwrap_or("")
    };
    if let Some(clean_title) = clean_window_title_for_app(app, effective_title) {
        let key = format!(
            "app:{app_norm}|win:{}",
            normalize_context_key_part(&clean_title)
        );
        return (Some(clean_title), Some(key));
    }

    // 7. AX ancestor landmark or non-generic focused element label (for Electron/web apps with static window titles).
    let ax_sub = ax
        .and_then(|a| {
            a.landmark
                .as_deref()
                .or(a.web_title.as_deref())
                .or(a.focused_label.as_deref())
        })
        .map(str::trim)
        .filter(|s| {
            !s.is_empty() && !s.eq_ignore_ascii_case(app) && !is_generic_input_label(s)
        });
    if let Some(sub) = ax_sub {
        let label = truncate_context_label(sub, 64);
        let key = format!("app:{app_norm}|ax:{}", normalize_context_key_part(&label));
        return (Some(label), Some(key));
    }

    if app_norm.is_empty() {
        (None, None)
    } else {
        (None, Some(format!("app:{app_norm}")))
    }
}

/// Enriches a non-redacted `ActiveWindowInfo` with granular conversation/workspace sub-context
/// (`context_label` & `context_key`) using fast universal Accessibility inspection across all apps
/// plus any registered app-specific `ContextEnricher` adapters.
pub fn enrich_granular_context(info: &mut ActiveWindowInfo) {
    enrich_granular_context_with_window_id(info, None);
}

#[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
pub fn enrich_granular_context_with_window_id(
    info: &mut ActiveWindowInfo,
    window_id: Option<u32>,
) {
    if info.app_name.trim().is_empty() && info.window_title.trim().is_empty() {
        return;
    }

    #[cfg(target_os = "macos")]
    let ax_ctx: Option<AxFocusedContext> = {
        let self_pid = std::process::id();
        info.pid
            .filter(|&p| p != self_pid)
            .and_then(|pid| crate::macos_ffi::ax_focused_context(pid as i32))
            .and_then(|json| serde_json::from_str::<AxFocusedContext>(&json).ok())
    };
    #[cfg(not(target_os = "macos"))]
    let ax_ctx: Option<AxFocusedContext> = None;

    if let Some(ref ax) = ax_ctx {
        if info.window_title.trim().is_empty() {
            if let Some(ref t) = ax.window_title {
                info.window_title = t.clone();
            }
        }
        if info.url.is_none() {
            if let Some(ref u) = ax.web_url {
                info.url = Some(u.clone());
            }
        }
        if ax.focused_editable.is_some() {
            info.focused_element_editable = ax.focused_editable;
        }
        if let Some(role) = ax
            .focused_role
            .as_deref()
            .map(str::trim)
            .filter(|r| !r.is_empty())
        {
            info.focused_element_role = Some(role.to_string());
        }
        if let Some(label) = format_focused_element_label(ax) {
            info.focused_element_label = Some(label);
        }
    }

    #[cfg(target_os = "macos")]
    if info.url.is_none() && info.pid != Some(std::process::id()) {
        let meta = fetch_macos_browser_url_cached(
            info.pid,
            window_id,
            &info.app_name,
            &info.window_title,
        );
        if info.url.is_none() {
            info.url = meta.url;
        }
        info.is_private |= meta.is_private;
    }

    let term_proc = info
        .pid
        .filter(|_| {
            crate::process_tree::is_known_terminal_app(&info.app_name, info.bundle_id.as_deref())
        })
        .and_then(|pid| {
            crate::process_tree::inspect_terminal_process_cached(pid, &info.window_title)
        });
    if let Some(ref tp) = term_proc {
        info.active_child_process = Some(tp.process_name.clone());
    }

    let (label, key) = run_registered_context_enricher(info, ax_ctx.as_ref())
        .map(|(l, k)| (Some(l), Some(k)))
        .unwrap_or_else(|| derive_granular_context(info, ax_ctx.as_ref(), term_proc.as_ref()));
    info.context_label = label;
    info.context_key = key;
}

#[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
fn enrich_window_with_ax_and_url(
    mut info: ActiveWindowInfo,
    window_id: Option<u32>,
) -> WindowContext {
    let mut ax_text = None;

    #[cfg(target_os = "macos")]
    {
        let self_pid = std::process::id();

        if let Some(pid) = info.pid.filter(|&p| p != self_pid) {
            if let Some(json_str) =
                crate::macos_ffi::ax_extract_focused_window(pid as i32, 500, 6000)
            {
                if let Ok(parsed) = serde_json::from_str::<AxPayload>(&json_str) {
                    if let Some(t) = parsed.title {
                        if !t.is_empty() && info.window_title.is_empty() {
                            info.window_title = t;
                        }
                    }
                    if parsed.url.is_some() {
                        info.url = parsed.url;
                    }
                    if let Some(txt) = parsed.text {
                        if !txt.trim().is_empty() {
                            ax_text = Some(txt);
                        }
                    }
                }
            }
        }

        if info.pid != Some(self_pid) && (info.url.is_none() || !info.is_private) {
            let meta = fetch_macos_browser_url_cached(
                info.pid,
                window_id,
                &info.app_name,
                &info.window_title,
            );
            if info.url.is_none() {
                info.url = meta.url;
            }
            info.is_private |= meta.is_private;
        }
    }

    enrich_granular_context_with_window_id(&mut info, window_id);

    WindowContext { info, ax_text }
}

impl WindowInspector for DefaultWindowInspector {
    fn is_secure_event_input_enabled(&self) -> bool {
        crate::is_secure_event_input_enabled()
    }

    fn inspect_focused_window_basic(&self) -> ActiveWindowInfo {
        inspect_focused_window_basic()
    }

    fn inspect_active_window(&self) -> Result<WindowContext> {
        let (info, window_id) = inspect_focused_window_basic_with_id();
        Ok(enrich_window_with_ax_and_url(info, window_id))
    }

    fn inspect_active_window_guarded(
        &self,
        need_url_for_privacy: bool,
        is_blocked: &dyn Fn(&ActiveWindowInfo) -> Option<String>,
    ) -> Result<(WindowContext, Option<String>)> {
        let (info, window_id) = inspect_focused_window_for_privacy_with_id(need_url_for_privacy);
        if let Some(reason) = is_blocked(&info) {
            return Ok((
                WindowContext {
                    info,
                    ax_text: None,
                },
                Some(reason),
            ));
        }
        let ctx = enrich_window_with_ax_and_url(info, window_id);
        // Re-check after AX/URL enrichment in case a browser URL was discovered via AX.
        let reason = is_blocked(&ctx.info);
        if reason.is_some() {
            return Ok((
                WindowContext {
                    info: ctx.info,
                    ax_text: None,
                },
                reason,
            ));
        }
        Ok((ctx, None))
    }
}

#[cfg(target_os = "macos")]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct BrowserWindowMeta {
    url: Option<String>,
    is_private: bool,
}

#[cfg(target_os = "macos")]
fn macos_browser_url_script(app_name: &str) -> Option<String> {
    // Two generic browser family AppleScript templates instead of bespoke per-app logic:
    // - Chromium-family browsers expose `mode of front window` ("incognito") and `URL of active tab`
    // - WebKit-family browsers expose `URL of front document` (Safari) or `current tab` (Orion)
    // Output format: "<0|1>\t<url>" so both URL and private/incognito state come back in ONE spawn.
    let chromium_app = match app_name.trim().to_lowercase().as_str() {
        "google chrome" => Some("Google Chrome"),
        "google chrome canary" => Some("Google Chrome Canary"),
        "brave browser" => Some("Brave Browser"),
        "microsoft edge" => Some("Microsoft Edge"),
        "chromium" => Some("Chromium"),
        "vivaldi" => Some("Vivaldi"),
        "arc" => Some("Arc"),
        "dia" => Some("Dia"),
        "comet" => Some("Comet"),
        "opera" => Some("Opera"),
        _ => None,
    };
    if let Some(app) = chromium_app {
        return Some(format!(
            "tell application \"{app}\"
if (count of windows) > 0 then
    set m to \"normal\"
    try
        set m to (mode of front window) as text
    end try
    set u to \"\"
    try
        set u to (URL of active tab of front window) as text
    end try
    if m is \"incognito\" then
        return \"1\" & tab & u
    else
        return \"0\" & tab & u
    end if
end if
end tell"
        ));
    }

    match app_name.trim().to_lowercase().as_str() {
        "safari" => Some(
            "tell application \"Safari\"
if (count of windows) > 0 then
    set u to \"\"
    try
        set u to (URL of front document) as text
    end try
    return \"0\" & tab & u
end if
end tell"
                .to_string(),
        ),
        "safari technology preview" => Some(
            "tell application \"Safari Technology Preview\"
if (count of windows) > 0 then
    set u to \"\"
    try
        set u to (URL of front document) as text
    end try
    return \"0\" & tab & u
end if
end tell"
                .to_string(),
        ),
        "orion" => Some(
            "tell application \"Orion\"
if (count of windows) > 0 then
    set u to \"\"
    try
        set u to (URL of current tab of front window) as text
    end try
    return \"0\" & tab & u
end if
end tell"
                .to_string(),
        ),
        _ => None,
    }
}

#[cfg(target_os = "macos")]
fn parse_macos_browser_meta(stdout: &str) -> BrowserWindowMeta {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return BrowserWindowMeta::default();
    }
    let (is_private, raw_url) = if let Some((flag, rest)) = trimmed.split_once('\t') {
        (flag.trim() == "1", rest.trim())
    } else {
        (false, trimmed)
    };
    let url = if raw_url.starts_with("http://") || raw_url.starts_with("https://") {
        Some(raw_url.to_string())
    } else {
        None
    };
    BrowserWindowMeta { url, is_private }
}

#[cfg(target_os = "macos")]
struct CachedBrowserUrl {
    pid: Option<u32>,
    window_id: u32,
    app_name: String,
    window_title: String,
    meta: BrowserWindowMeta,
    fetched_at: std::time::Instant,
}

#[cfg(target_os = "macos")]
fn fetch_macos_browser_url_cached_with<F>(
    cache: &parking_lot::Mutex<Vec<CachedBrowserUrl>>,
    pid: Option<u32>,
    window_id: Option<u32>,
    app_name: &str,
    window_title: &str,
    fetcher: F,
) -> BrowserWindowMeta
where
    F: FnOnce(&str) -> BrowserWindowMeta,
{
    use std::time::{Duration, Instant};

    const MAX_CACHE_ENTRIES: usize = 16;
    const POSITIVE_TTL: Duration = Duration::from_secs(12);
    const NEGATIVE_TTL: Duration = Duration::from_secs(10);

    if macos_browser_url_script(app_name).is_none() {
        return BrowserWindowMeta::default();
    }

    // Without a concrete CGWindowID, Chromium Normal and Incognito windows share
    // `(pid, app_name)` and can share `window_title` (e.g. "New Tab"). Bypass the cache
    // rather than risking returning a stale `is_private: false` hit to PrivacyGuard.
    let Some(wid) = window_id.filter(|&id| id != 0) else {
        return fetcher(app_name);
    };

    {
        let mut guard = cache.lock();
        if let Some(pos) = guard.iter().position(|entry| {
            let has_data = entry.meta.url.is_some() || entry.meta.is_private;
            let ttl = if has_data { POSITIVE_TTL } else { NEGATIVE_TTL };
            entry.pid == pid
                && entry.window_id == wid
                && entry.app_name == app_name
                && entry.window_title == window_title
                && entry.fetched_at.elapsed() < ttl
        }) {
            let hit = guard.remove(pos);
            let meta = hit.meta.clone();
            guard.push(hit);
            return meta;
        }
    }

    let meta = fetcher(app_name);
    let mut guard = cache.lock();
    guard.retain(|entry| {
        !(entry.pid == pid
            && entry.window_id == wid
            && entry.app_name == app_name
            && entry.window_title == window_title)
    });
    if guard.len() >= MAX_CACHE_ENTRIES {
        guard.remove(0);
    }
    guard.push(CachedBrowserUrl {
        pid,
        window_id: wid,
        app_name: app_name.to_string(),
        window_title: window_title.to_string(),
        meta: meta.clone(),
        fetched_at: Instant::now(),
    });
    meta
}

#[cfg(target_os = "macos")]
fn fetch_macos_browser_url_cached(
    pid: Option<u32>,
    window_id: Option<u32>,
    app_name: &str,
    window_title: &str,
) -> BrowserWindowMeta {
    use parking_lot::Mutex;
    use std::sync::OnceLock;

    static CACHE: OnceLock<Mutex<Vec<CachedBrowserUrl>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(16)));
    fetch_macos_browser_url_cached_with(
        cache,
        pid,
        window_id,
        app_name,
        window_title,
        fetch_macos_browser_meta,
    )
}

#[cfg(target_os = "macos")]
fn fetch_macos_browser_meta(app_name: &str) -> BrowserWindowMeta {
    let Some(script) = macos_browser_url_script(app_name) else {
        return BrowserWindowMeta::default();
    };
    let Some(stdout_buf) = run_command_stdout_bounded(
        "osascript",
        &["-e", &script],
        std::time::Duration::from_millis(1500),
        64 * 1024,
    ) else {
        return BrowserWindowMeta::default();
    };
    parse_macos_browser_meta(&stdout_buf)
}

/// Canonical AppleScript app name for a supported macOS Chromium-family browser.
#[cfg(target_os = "macos")]
fn macos_chromium_browser_name(app_name: &str) -> Option<&'static str> {
    match app_name.trim().to_lowercase().as_str() {
        "google chrome" => Some("Google Chrome"),
        "google chrome canary" => Some("Google Chrome Canary"),
        "brave browser" => Some("Brave Browser"),
        "microsoft edge" => Some("Microsoft Edge"),
        "chromium" => Some("Chromium"),
        "vivaldi" => Some("Vivaldi"),
        "arc" => Some("Arc"),
        "dia" => Some("Dia"),
        "comet" => Some("Comet"),
        "opera" => Some("Opera"),
        _ => None,
    }
}

/// Generates an AppleScript that enumerates open, non-incognito browser tabs for a
/// supported macOS browser as TSV lines:
/// `<win_idx>\t<tab_idx>\t<0|1 active>\t<url>\t<title>`
///
/// Fetches tab properties in bulk Apple Event lists (e.g. `URL of every tab of every window`)
/// instead of per-tab loops so 100+ tab browser sessions resolve in ~150 ms instead of timing out,
/// and defines `tabChar` via `character id 9` outside `tell` so Safari's `tab` class never shadows
/// the TSV delimiter. Incognito / Private windows are skipped inside AppleScript itself so private
/// URLs never cross into Rust memory.
#[cfg(target_os = "macos")]
fn macos_browser_tabs_script(app_name: &str) -> Option<String> {
    if let Some(app) = macos_chromium_browser_name(app_name) {
        return Some(format!(
            "set tabChar to character id 9
tell application \"{app}\"
    if (count of windows) is 0 then return \"\"
    set outLines to {{}}
    set usedBulk to false
    try
        set allModes to mode of every window
        set allActives to active tab index of every window
        set allUrls to URL of every tab of every window
        set allTitles to title of every tab of every window
        set winCount to count of allUrls
        if (count of allModes) is not winCount then error \"mode count mismatch\"
        repeat with wi from 1 to winCount
            set m to \"normal\"
            try
                set m to (item wi of allModes) as text
            end try
            if m is not \"incognito\" then
                set activeIdx to 0
                try
                    set activeIdx to (item wi of allActives) as integer
                end try
                set urls to item wi of allUrls
                set titles to item wi of allTitles
                set tabCount to count of urls
                repeat with ti from 1 to tabCount
                    set u to \"\"
                    try
                        set u to (item ti of urls) as text
                    end try
                    if u starts with \"http://\" or u starts with \"https://\" then
                        set ttl to \"\"
                        try
                            set ttl to (item ti of titles) as text
                        end try
                        set actFlag to \"0\"
                        if ti is activeIdx then set actFlag to \"1\"
                        set end of outLines to (wi as text) & tabChar & (ti as text) & tabChar & actFlag & tabChar & u & tabChar & ttl
                    end if
                end repeat
            end if
        end repeat
        set usedBulk to true
    end try
    if not usedBulk then
        set winIdx to 0
        repeat with w in windows
            set winIdx to winIdx + 1
            set m to \"normal\"
            try
                set m to (mode of w) as text
            end try
            if m is not \"incognito\" then
                set activeIdx to 0
                try
                    set activeIdx to (active tab index of w) as integer
                end try
                try
                    set urls to URL of every tab of w
                    set titles to title of every tab of w
                    set tabCount to count of urls
                    repeat with ti from 1 to tabCount
                        set u to \"\"
                        try
                            set u to (item ti of urls) as text
                        end try
                        if u starts with \"http://\" or u starts with \"https://\" then
                            set ttl to \"\"
                            try
                                set ttl to (item ti of titles) as text
                            end try
                            set actFlag to \"0\"
                            if ti is activeIdx then set actFlag to \"1\"
                            set end of outLines to (winIdx as text) & tabChar & (ti as text) & tabChar & actFlag & tabChar & u & tabChar & ttl
                        end if
                    end repeat
                end try
            end if
        end repeat
    end if
    set AppleScript's text item delimiters to linefeed
    return outLines as text
end tell"
        ));
    }

    let webkit_app = match app_name.trim().to_lowercase().as_str() {
        "safari" => Some("Safari"),
        "safari technology preview" => Some("Safari Technology Preview"),
        "orion" => Some("Orion"),
        _ => None,
    };
    if let Some(app) = webkit_app {
        return Some(format!(
            "set tabChar to character id 9
tell application \"{app}\"
    if (count of windows) is 0 then return \"\"
    set outLines to {{}}
    set winCount to count of windows
    repeat with wi from 1 to winCount
        set curUrl to \"\"
        try
            set curUrl to (URL of current tab of window wi) as text
        end try
        try
            set urls to URL of every tab of window wi
            set titles to name of every tab of window wi
            set tabCount to count of urls
            repeat with ti from 1 to tabCount
                set u to \"\"
                try
                    set u to (item ti of urls) as text
                end try
                if u starts with \"http://\" or u starts with \"https://\" then
                    set ttl to \"\"
                    try
                        set ttl to (item ti of titles) as text
                    end try
                    set actFlag to \"0\"
                    if u is curUrl and curUrl is not \"\" then set actFlag to \"1\"
                    set end of outLines to (wi as text) & tabChar & (ti as text) & tabChar & actFlag & tabChar & u & tabChar & ttl
                end if
            end repeat
        end try
    end repeat
    set AppleScript's text item delimiters to linefeed
    return outLines as text
end tell"
        ));
    }

    None
}

/// Pure TSV parser for `macos_browser_tabs_script` output.
pub fn parse_browser_tabs_tsv(app_name: &str, stdout: &str) -> Vec<shared_types::BrowserTabInfo> {
    let mut tabs = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(5, '\t');
        let Some(win_str) = parts.next() else {
            continue;
        };
        let Some(tab_str) = parts.next() else {
            continue;
        };
        let Some(active_str) = parts.next() else {
            continue;
        };
        let Some(raw_url) = parts.next() else {
            continue;
        };
        let raw_title = parts.next().unwrap_or("");
        let url = raw_url.trim();
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            continue;
        }
        let Ok(window_index) = win_str.trim().parse::<u32>() else {
            continue;
        };
        let Ok(tab_index) = tab_str.trim().parse::<u32>() else {
            continue;
        };
        let title = raw_title
            .replace(['\t', '\r', '\n'], " ")
            .trim()
            .to_string();
        tabs.push(shared_types::BrowserTabInfo {
            app_name: app_name.to_string(),
            window_index,
            tab_index,
            title,
            url: url.to_string(),
            is_active: active_str.trim() == "1",
            is_private: false,
        });
    }
    tabs
}

#[cfg(any(target_os = "macos", test))]
type BrowserTabsCacheMap =
    std::collections::HashMap<String, (std::time::Instant, Vec<shared_types::BrowserTabInfo>)>;

#[cfg(target_os = "macos")]
const BROWSER_TABS_CACHE_TTL: std::time::Duration = std::time::Duration::from_secs(15);

/// Per-browser cached tab fetcher:
/// - Reuses fresh per-browser entries across subset/superset queries (e.g. a full
///   `list_visible_windows` query warms the exact cache entry used by targeted `capture_screen`).
/// - Fetches multiple cache-missed browsers concurrently via `std::thread::scope` so
///   multi-browser setups pay 1× AppleScript latency instead of N×.
/// - Preserves deterministic browser ordering and negative-caches empty results within `ttl`.
#[cfg(any(target_os = "macos", test))]
fn fetch_browser_tabs_cached_with<F>(
    cache: &parking_lot::Mutex<BrowserTabsCacheMap>,
    browsers: &[String],
    ttl: std::time::Duration,
    fetch_one: F,
) -> Vec<shared_types::BrowserTabInfo>
where
    F: Fn(&str) -> Vec<shared_types::BrowserTabInfo> + Sync,
{
    if browsers.is_empty() {
        return Vec::new();
    }

    let mut per_browser: Vec<Option<Vec<shared_types::BrowserTabInfo>>> =
        vec![None; browsers.len()];
    let mut misses: Vec<(usize, &str)> = Vec::new();
    {
        let guard = cache.lock();
        for (idx, app) in browsers.iter().enumerate() {
            let key = app.to_ascii_lowercase();
            if let Some((fetched_at, tabs)) = guard.get(&key) {
                if fetched_at.elapsed() < ttl {
                    per_browser[idx] = Some(tabs.clone());
                    continue;
                }
            }
            misses.push((idx, app.as_str()));
        }
    }

    if !misses.is_empty() {
        let fetched: Vec<(usize, String, Vec<shared_types::BrowserTabInfo>)> =
            if misses.len() == 1 {
                let (idx, app) = misses[0];
                vec![(idx, app.to_ascii_lowercase(), fetch_one(app))]
            } else {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = misses
                        .iter()
                        .map(|&(idx, app)| {
                            let fetch_ref = &fetch_one;
                            scope.spawn(move || (idx, app.to_ascii_lowercase(), fetch_ref(app)))
                        })
                        .collect();
                    handles
                        .into_iter()
                        .filter_map(|h| h.join().ok())
                        .collect()
                })
            };

        let now = std::time::Instant::now();
        let mut guard = cache.lock();
        for (idx, key, tabs) in fetched {
            guard.insert(key, (now, tabs.clone()));
            per_browser[idx] = Some(tabs);
        }
        if guard.len() > 16 {
            let max_age = std::time::Duration::from_secs(60);
            guard.retain(|_, (at, _)| at.elapsed() < max_age);
        }
    }

    let mut all_tabs = Vec::new();
    for slot in per_browser.into_iter().flatten() {
        all_tabs.extend(slot);
    }
    all_tabs
}

/// Lists open, non-incognito browser tabs for any supported browsers present in
/// `running_app_names` (so closed browsers are NEVER launched by AppleScript).
/// Results are cached per browser (15s TTL) and cache misses run in parallel.
pub fn list_open_browser_tabs(running_app_names: &[String]) -> Vec<shared_types::BrowserTabInfo> {
    #[cfg(target_os = "macos")]
    {
        use parking_lot::Mutex;
        use std::sync::OnceLock;
        use std::time::Duration;

        let mut browsers: Vec<String> = Vec::new();
        for name in running_app_names {
            if macos_browser_tabs_script(name).is_some()
                && !browsers.iter().any(|b| b.eq_ignore_ascii_case(name))
            {
                browsers.push(name.clone());
            }
        }
        if browsers.is_empty() {
            return Vec::new();
        }
        browsers.sort_by_key(|b| b.to_ascii_lowercase());

        static TABS_CACHE: OnceLock<Mutex<BrowserTabsCacheMap>> = OnceLock::new();
        let cache = TABS_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));

        fetch_browser_tabs_cached_with(cache, &browsers, BROWSER_TABS_CACHE_TTL, |app| {
            let Some(script) = macos_browser_tabs_script(app) else {
                return Vec::new();
            };
            run_command_stdout_bounded(
                "osascript",
                &["-e", &script],
                Duration::from_millis(1500),
                256 * 1024,
            )
            .map(|stdout| parse_browser_tabs_tsv(app, &stdout))
            .unwrap_or_default()
        })
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = running_app_names;
        Vec::new()
    }
}

/// Enriches non-private browser `VisibleWindowInfo` entries that lack a `url` by
/// matching against active open tabs of the same browser (preferring exact/prefix
/// title matches, and falling back to the front window's active tab when there is
/// only one visible window for that browser).
pub fn enrich_visible_windows_with_browser_urls(
    windows: &mut [shared_types::VisibleWindowInfo],
    tabs: &[shared_types::BrowserTabInfo],
) {
    if tabs.is_empty() {
        return;
    }
    let mut app_window_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for w in windows.iter() {
        *app_window_counts
            .entry(w.app_name.to_ascii_lowercase())
            .or_insert(0) += 1;
    }

    for w in windows.iter_mut() {
        if w.is_private || w.url.is_some() {
            continue;
        }
        let app_lc = w.app_name.to_ascii_lowercase();
        let active_for_app: Vec<&shared_types::BrowserTabInfo> = tabs
            .iter()
            .filter(|t| !t.is_private && t.is_active && t.app_name.to_ascii_lowercase() == app_lc)
            .collect();
        if active_for_app.is_empty() {
            continue;
        }
        let win_title_lc = w.window_title.trim().to_ascii_lowercase();
        // 1. Prefer an active tab whose title matches or prefixes the OS window title
        //    (e.g., Chrome titles look like "<Tab Title> - Google Chrome - <Profile>").
        if let Some(best) = active_for_app.iter().find(|t| {
            let tl = t.title.trim().to_ascii_lowercase();
            !tl.is_empty() && (win_title_lc == tl || win_title_lc.starts_with(&tl) || win_title_lc.contains(&tl))
        }) {
            w.url = Some(best.url.clone());
            continue;
        }
        // 2. If there is only a single visible window for this browser, use window 1's active tab.
        if app_window_counts.get(&app_lc).copied().unwrap_or(0) == 1 {
            if let Some(front) = active_for_app
                .iter()
                .min_by_key(|t| t.window_index)
            {
                w.url = Some(front.url.clone());
            }
        }
    }
}

/// Detects the OS-level UI appearance (`"dark"`, `"light"`, or `"unknown"`).
/// Uses an in-process CoreFoundation lookup on macOS (zero subprocess spawns), cached for 2s.
pub fn detect_system_appearance() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        use parking_lot::Mutex;
        use std::sync::OnceLock;
        use std::time::{Duration, Instant};

        static APPEARANCE_CACHE: OnceLock<Mutex<Option<(Instant, &'static str)>>> = OnceLock::new();
        let cache = APPEARANCE_CACHE.get_or_init(|| Mutex::new(None));
        {
            let guard = cache.lock();
            if let Some((at, val)) = *guard {
                if at.elapsed() < Duration::from_secs(2) {
                    return val;
                }
            }
        }
        let detected = match crate::macos_ffi::macos_interface_style_is_dark() {
            Some(true) => "dark",
            Some(false) => "light",
            None => "unknown",
        };
        *cache.lock() = Some((Instant::now(), detected));
        detected
    }

    #[cfg(not(target_os = "macos"))]
    {
        "unknown"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_browser_tabs_tsv_filters_non_http_and_parses_active_tabs() {
        let raw = concat!(
            "1\t1\t0\tchrome://settings\tSettings\n",
            "1\t2\t1\thttp://127.0.0.1:4173/bugle/guide/\tQuick Start | Bugle\n",
            "1\t3\t0\thttps://example.com/docs\tDocs\tExtra\n",
            "bad\tline\n",
            "2\t1\t1\tfile:///tmp/secret.html\tLocal\n"
        );
        let parsed = parse_browser_tabs_tsv("Google Chrome", raw);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].window_index, 1);
        assert_eq!(parsed[0].tab_index, 2);
        assert!(parsed[0].is_active);
        assert_eq!(parsed[0].url, "http://127.0.0.1:4173/bugle/guide/");
        assert_eq!(parsed[0].title, "Quick Start | Bugle");
        assert_eq!(parsed[1].title, "Docs Extra");
        assert!(!parsed[1].is_active);
    }

    #[test]
    fn enrich_visible_windows_matches_by_title_and_skips_private_windows() {
        let tabs = vec![
            shared_types::BrowserTabInfo {
                app_name: "Google Chrome".to_string(),
                window_index: 1,
                tab_index: 1,
                title: "Environments & Mic Recipes | Bugle".to_string(),
                url: "http://127.0.0.1:4173/bugle/guide/guides/environments-and-mics/".to_string(),
                is_active: true,
                is_private: false,
            },
            shared_types::BrowserTabInfo {
                app_name: "Google Chrome".to_string(),
                window_index: 2,
                tab_index: 1,
                title: "Settings & Security Reference | Bugle".to_string(),
                url: "http://127.0.0.1:4173/bugle/guide/architecture/end-of-turn-and-settings/"
                    .to_string(),
                is_active: true,
                is_private: false,
            },
        ];
        let mut windows = vec![
            shared_types::VisibleWindowInfo {
                window_id: 10,
                pid: 100,
                app_name: "Google Chrome".to_string(),
                window_title: "Settings & Security Reference | Bugle - Google Chrome".to_string(),
                url: None,
                is_private: false,
                ..Default::default()
            },
            shared_types::VisibleWindowInfo {
                window_id: 11,
                pid: 100,
                app_name: "Google Chrome".to_string(),
                window_title: "Environments & Mic Recipes | Bugle - Google Chrome (Incognito)"
                    .to_string(),
                url: None,
                is_private: true,
                ..Default::default()
            },
        ];
        enrich_visible_windows_with_browser_urls(&mut windows, &tabs);
        assert_eq!(
            windows[0].url.as_deref(),
            Some("http://127.0.0.1:4173/bugle/guide/architecture/end-of-turn-and-settings/")
        );
        assert_eq!(windows[1].url, None);
    }

    #[test]
    fn browser_tabs_cache_shares_per_browser_entries_and_fetches_misses_in_parallel() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::{Duration, Instant};

        let cache = parking_lot::Mutex::new(std::collections::HashMap::new());
        let calls = AtomicUsize::new(0);
        let in_flight = AtomicUsize::new(0);
        let max_concurrent = AtomicUsize::new(0);

        let fetch = |app: &str| {
            calls.fetch_add(1, Ordering::SeqCst);
            let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            max_concurrent.fetch_max(cur, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(40));
            in_flight.fetch_sub(1, Ordering::SeqCst);
            if app.eq_ignore_ascii_case("Safari") {
                // Empty result should still be negative-cached within TTL.
                return Vec::new();
            }
            vec![shared_types::BrowserTabInfo {
                app_name: app.to_string(),
                window_index: 1,
                tab_index: 1,
                title: format!("{app} Tab"),
                url: format!("http://127.0.0.1:4173/{}", app.to_ascii_lowercase()),
                is_active: true,
                is_private: false,
            }]
        };

        // 1. Multi-browser cold miss runs concurrently and preserves deterministic order.
        let both = vec!["Arc".to_string(), "Google Chrome".to_string()];
        let t0 = Instant::now();
        let res1 = fetch_browser_tabs_cached_with(&cache, &both, Duration::from_secs(5), fetch);
        let _elapsed = t0.elapsed();
        assert_eq!(res1.len(), 2);
        assert_eq!(res1[0].app_name, "Arc");
        assert_eq!(res1[1].app_name, "Google Chrome");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(
            max_concurrent.load(Ordering::SeqCst) >= 2,
            "multiple uncached browsers should be queried concurrently"
        );

        // 2. Subset query ("Google Chrome" only) must hit the exact per-browser cache entry!
        let chrome_only = vec!["google chrome".to_string()];
        let res2 =
            fetch_browser_tabs_cached_with(&cache, &chrome_only, Duration::from_secs(5), fetch);
        assert_eq!(res2.len(), 1);
        assert_eq!(res2[0].app_name, "Google Chrome");
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "subset browser query must reuse per-browser cache without re-fetching"
        );

        // 3. Adding a new browser ("Safari") only fetches Safari, keeping Arc/Chrome cached,
        //    and negative-caches Safari's empty tab list.
        let three = vec![
            "Arc".to_string(),
            "Google Chrome".to_string(),
            "Safari".to_string(),
        ];
        let res3 = fetch_browser_tabs_cached_with(&cache, &three, Duration::from_secs(5), fetch);
        assert_eq!(res3.len(), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        let res4 = fetch_browser_tabs_cached_with(&cache, &three, Duration::from_secs(5), fetch);
        assert_eq!(res4.len(), 2);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            3,
            "empty browser tab results should be negative-cached within TTL"
        );

        // 4. Zero TTL expires entries and refreshes.
        let _ = fetch_browser_tabs_cached_with(&cache, &chrome_only, Duration::ZERO, fetch);
        assert_eq!(calls.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn detect_system_appearance_returns_valid_variant_fast() {
        let t0 = std::time::Instant::now();
        let val = detect_system_appearance();
        let elapsed = t0.elapsed();
        assert!(matches!(val, "dark" | "light" | "unknown"));
        #[cfg(target_os = "macos")]
        assert!(
            elapsed < std::time::Duration::from_millis(50),
            "in-process macOS appearance check should not spawn a slow subprocess (took {:?})",
            elapsed
        );
        let _ = elapsed;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn browser_url_script_does_not_match_non_browsers_containing_arc_or_edge() {
        assert!(macos_browser_url_script("Archive Utility").is_none());
        assert!(macos_browser_url_script("Knowledge Base").is_none());
        assert!(macos_browser_url_script("Diablo").is_none());
        assert!(macos_browser_url_script("Operation").is_none());
        assert!(macos_browser_url_script("Arc").is_some());
        assert!(macos_browser_url_script("Google Chrome").is_some());
        assert!(macos_browser_url_script("Safari").is_some());
        assert!(macos_browser_url_script("Dia").is_some());
        assert!(macos_browser_url_script("Comet").is_some());
        assert!(macos_browser_url_script("Opera").is_some());
        assert!(macos_browser_url_script("Orion").is_some());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn parse_macos_browser_meta_parses_incognito_and_normal_urls() {
        let priv_meta = parse_macos_browser_meta("1\thttps://example.com/login\n");
        assert!(priv_meta.is_private);
        assert_eq!(priv_meta.url.as_deref(), Some("https://example.com/login"));

        let priv_newtab = parse_macos_browser_meta("1\tchrome://newtab\n");
        assert!(priv_newtab.is_private);
        assert!(priv_newtab.url.is_none());

        let norm = parse_macos_browser_meta("0\thttps://docs.rs/tokio\n");
        assert!(!norm.is_private);
        assert_eq!(norm.url.as_deref(), Some("https://docs.rs/tokio"));
    }

    #[test]
    fn resolve_non_self_window_preserves_target_when_hud_is_focused() {
        let mut cache = None;
        let editor = ActiveWindowInfo {
            app_name: "Code".to_string(),
            window_title: "App.tsx".to_string(),
            pid: Some(200),
            ..Default::default()
        };
        let first = resolve_non_self_window(editor.clone(), 100, || None, &mut cache);
        assert_eq!(first.pid, Some(200));

        // When HUD (pid 100) becomes active, fall back to cached non-HUD window if Z-order returns None.
        let hud = ActiveWindowInfo {
            app_name: "Computer HUD".to_string(),
            window_title: "Computer HUD".to_string(),
            pid: Some(100),
            ..Default::default()
        };
        let kept = resolve_non_self_window(hud.clone(), 100, || None, &mut cache);
        assert_eq!(kept.pid, Some(200));
        assert_eq!(kept.app_name, "Code");

        // When Z-order underneath lookup finds a newer app (pid 300), prefer it and update cache.
        let browser = ActiveWindowInfo {
            app_name: "Chrome".to_string(),
            window_title: "Docs".to_string(),
            pid: Some(300),
            ..Default::default()
        };
        let updated = resolve_non_self_window(hud, 100, || Some(browser), &mut cache);
        assert_eq!(updated.pid, Some(300));
        assert_eq!(cache.as_ref().and_then(|w| w.pid), Some(300));
    }

    #[test]
    fn derive_granular_context_handles_slack_browser_ide_and_generic_ax() {
        // 1. Slack channel via AX focused placeholder
        let slack_win = ActiveWindowInfo {
            app_name: "Slack".into(),
            window_title: "Acme - Slack".into(),
            ..Default::default()
        };
        let slack_ax = AxFocusedContext {
            focused_label: Some("Message #engineering".into()),
            ..Default::default()
        };
        let (lbl, key) = derive_granular_context(&slack_win, Some(&slack_ax), None);
        assert_eq!(lbl.as_deref(), Some("Message #engineering"));
        assert_eq!(key.as_deref(), Some("app:slack|chat:message #engineering"));

        // 2. Browser tab with URL
        let chrome_win = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            window_title: "PR #42 Fix mic - Google Chrome".into(),
            url: Some("https://www.github.com/org/repo/pull/42".into()),
            ..Default::default()
        };
        let (lbl, key) = derive_granular_context(&chrome_win, None, None);
        assert_eq!(lbl.as_deref(), Some("github.com · PR #42 Fix mic"));
        assert_eq!(key.as_deref(), Some("web:github.com|pr #42 fix mic"));

        // 3. Native app with AXDocument path (Xcode / Terminal / TextEdit)
        let term_win = ActiveWindowInfo {
            app_name: "Terminal".into(),
            window_title: "zsh".into(),
            ..Default::default()
        };
        let term_ax = AxFocusedContext {
            window_document: Some("file:///Users/dev/mycode/computer-hud/".into()),
            ..Default::default()
        };
        let (lbl, key) = derive_granular_context(&term_win, Some(&term_ax), None);
        assert_eq!(lbl.as_deref(), Some("mycode / computer-hud"));
        assert_eq!(key.as_deref(), Some("app:terminal|doc:mycode / computer-hud"));

        // 4. Generic Electron app with static title + AX landmark (ignores generic input placeholders)
        let generic_win = ActiveWindowInfo {
            app_name: "Linear".into(),
            window_title: "Linear".into(),
            ..Default::default()
        };
        let generic_ax = AxFocusedContext {
            focused_label: Some("Type a message...".into()),
            landmark: Some("ENG-335 Voice Latency".into()),
            ..Default::default()
        };
        let (lbl, key) = derive_granular_context(&generic_win, Some(&generic_ax), None);
        assert_eq!(lbl.as_deref(), Some("ENG-335 Voice Latency"));
        assert_eq!(key.as_deref(), Some("app:linear|ax:eng-335 voice latency"));

        // 5. Raw terminal without AXDocument enriched via descendant process + CWD
        let ghostty_win = ActiveWindowInfo {
            app_name: "Ghostty".into(),
            window_title: "~/mycode/computer-hud".into(),
            ..Default::default()
        };
        let tp = crate::process_tree::TerminalProcessInfo {
            child_pid: 4242,
            process_name: "claude".into(),
            cwd: Some("/Users/dev/mycode/computer-hud".into()),
        };
        let (lbl, key) = derive_granular_context(&ghostty_win, None, Some(&tp));
        assert_eq!(lbl.as_deref(), Some("computer-hud · claude"));
        assert_eq!(key.as_deref(), Some("term:computer-hud:claude"));
    }

    #[test]
    fn format_focused_element_label_deduplicates_and_combines_ax_signals() {
        let ax = AxFocusedContext {
            focused_label: Some("Ask Copilot".into()),
            focused_id: Some("chat-input".into()),
            landmark: Some("Ask Copilot".into()),
            ..Default::default()
        };
        assert_eq!(
            format_focused_element_label(&ax).as_deref(),
            Some("Ask Copilot · chat-input")
        );

        let empty = AxFocusedContext::default();
        assert_eq!(format_focused_element_label(&empty), None);
    }

    #[test]
    fn clean_window_title_handles_multibyte_utf8_prefix_without_panicking() {
        // Repro: '●' is 3 UTF-8 bytes; when `t.len() - suffix.len()` landed inside byte 1..2,
        // slicing `&t[split..]` panicked a tokio worker thread.
        assert_eq!(
            clean_window_title_for_app("Cursor", "● a.rs — Cursor").as_deref(),
            Some("● a.rs")
        );
        // Exact length where `t.len() - suffix.len() == 1` inside '●' (bytes 0..3):
        // " — " (5 bytes) + "App" (3 bytes) = 8 bytes; "●123456" = 9 bytes -> split = 1!
        assert_eq!(
            clean_window_title_for_app("App", "●123456").as_deref(),
            Some("●123456")
        );
    }

    #[test]
    fn parse_pactl_stream_blocks_filters_self_pid_and_corked_streams() {
        let sample = r#"
Source Output #11
	Corked: no
	Properties:
		application.name = "Zoom"
		application.process.id = "4200"
Source Output #12
	Corked: yes
	Properties:
		application.name = "PausedApp"
		application.process.id = "4201"
Source Output #13
	Corked: no
	Properties:
		application.name = "Computer HUD"
		application.process.id = "9999"
"#;
        let parsed = parse_pactl_stream_blocks(sample, true, 9999);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].app_name, "Zoom");
        assert_eq!(parsed[0].pid, 4200);
        assert!(parsed[0].is_running_input);
        assert!(!parsed[0].is_running_output);
    }

    #[test]
    fn inspect_computer_activity_returns_valid_snapshot_quickly() {
        let cold_start = std::time::Instant::now();
        let cold_snap = inspect_computer_activity();
        let cold_elapsed = cold_start.elapsed();
        assert!(
            cold_elapsed < std::time::Duration::from_millis(500),
            "cold computer activity probe should stay non-blocking: {cold_elapsed:?}"
        );

        let warm_start = std::time::Instant::now();
        let snap = inspect_computer_activity();
        let warm_elapsed = warm_start.elapsed();
        assert!(
            warm_elapsed < std::time::Duration::from_millis(100),
            "warm computer activity probe should stay ultra-fast: {warm_elapsed:?}"
        );

        // Never include self PID in visible windows or active audio apps.
        let self_pid = std::process::id();
        for s in [&cold_snap, &snap] {
            assert!(s.visible_windows.iter().all(|w| w.pid != Some(self_pid)));
            assert!(s.active_audio_apps.iter().all(|a| a.pid != self_pid));
        }
    }

    #[cfg(unix)]
    #[test]
    fn run_command_stdout_bounded_drains_large_output_without_pipe_deadlock() {
        // Emit >64 KB (> macOS 16 KB pipe buffer) and verify concurrent reader prevents deadlock.
        let out = run_command_stdout_bounded(
            "sh",
            &["-c", "yes 0123456789abcdef | head -n 4096"],
            std::time::Duration::from_millis(1500),
            64 * 1024,
        )
        .expect("large stdout should drain cleanly without timing out");
        assert!(out.len() <= 64 * 1024);
        assert!(out.len() >= 16 * 1024);

        // Verify timeout kills hung child promptly.
        let t0 = std::time::Instant::now();
        let timed_out = run_command_stdout_bounded(
            "sleep",
            &["5"],
            std::time::Duration::from_millis(120),
            1024,
        );
        assert!(timed_out.is_none());
        assert!(t0.elapsed() < std::time::Duration::from_millis(1000));
    }

    #[test]
    fn extract_url_host_handles_ipv6_userinfo_and_uppercase_schemes() {
        assert_eq!(
            extract_url_host("http://[::1]:3000/dashboard").as_deref(),
            Some("[::1]")
        );
        assert_eq!(
            extract_url_host("HTTPS://WWW.Example.COM:8443/path?x=1").as_deref(),
            Some("example.com")
        );
        assert_eq!(
            extract_url_host("https://user:pass@api.github.com/repos").as_deref(),
            Some("api.github.com")
        );
        assert_eq!(extract_url_host("http://[]/bad"), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn browser_url_cache_isolates_normal_and_incognito_windows_by_window_id() {
        let cache = parking_lot::Mutex::new(Vec::new());
        let mut fetch_calls = 0usize;

        // Normal Chrome window (window_id = 101, title = "New Tab") caches is_private=false.
        let m1 = fetch_macos_browser_url_cached_with(
            &cache,
            Some(4242),
            Some(101),
            "Google Chrome",
            "New Tab",
            |_| {
                fetch_calls += 1;
                BrowserWindowMeta {
                    url: Some("https://example.com".into()),
                    is_private: false,
                }
            },
        );
        assert!(!m1.is_private);
        assert_eq!(fetch_calls, 1);

        // Incognito Chrome window shares PID=4242, app="Google Chrome", title="New Tab"
        // but has a distinct CGWindowID (202): must NOT hit Normal's cached `is_private: false`.
        let m2 = fetch_macos_browser_url_cached_with(
            &cache,
            Some(4242),
            Some(202),
            "Google Chrome",
            "New Tab",
            |_| {
                fetch_calls += 1;
                BrowserWindowMeta {
                    url: None,
                    is_private: true,
                }
            },
        );
        assert!(m2.is_private);
        assert_eq!(fetch_calls, 2);

        // Same CGWindowID (202) hits cache without invoking fetcher again.
        let m2_cached = fetch_macos_browser_url_cached_with(
            &cache,
            Some(4242),
            Some(202),
            "Google Chrome",
            "New Tab",
            |_| {
                fetch_calls += 1;
                BrowserWindowMeta::default()
            },
        );
        assert!(m2_cached.is_private);
        assert_eq!(fetch_calls, 2);

        // Missing or zero window_id always bypasses cache.
        let m3 = fetch_macos_browser_url_cached_with(
            &cache,
            Some(4242),
            None,
            "Google Chrome",
            "New Tab",
            |_| {
                fetch_calls += 1;
                BrowserWindowMeta {
                    url: None,
                    is_private: true,
                }
            },
        );
        assert!(m3.is_private);
        assert_eq!(fetch_calls, 3);

        // Negative result (url: None, is_private: false — e.g. chrome://settings or New Tab)
        // IS cached for NEGATIVE_TTL when window_id is preserved.
        let neg1 = fetch_macos_browser_url_cached_with(
            &cache,
            Some(4242),
            Some(303),
            "Google Chrome",
            "Settings",
            |_| {
                fetch_calls += 1;
                BrowserWindowMeta::default()
            },
        );
        assert_eq!(neg1.url, None);
        assert!(!neg1.is_private);
        assert_eq!(fetch_calls, 4);

        let neg2 = fetch_macos_browser_url_cached_with(
            &cache,
            Some(4242),
            Some(303),
            "Google Chrome",
            "Settings",
            |_| {
                fetch_calls += 1;
                BrowserWindowMeta {
                    url: Some("https://should-not-run.example".into()),
                    is_private: false,
                }
            },
        );
        assert_eq!(neg2.url, None);
        assert!(!neg2.is_private);
        assert_eq!(
            fetch_calls, 4,
            "negative browser lookup must hit cache when CGWindowID is passed"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_browser_tabs_script_uses_bulk_fetches_and_safe_tsv_delimiter() {
        let chrome = macos_browser_tabs_script("Google Chrome").expect("chrome script");
        assert!(chrome.starts_with("set tabChar to character id 9"));
        assert!(chrome.contains("if (count of windows) is 0 then return \"\""));
        assert!(chrome.contains("URL of every tab of every window"));
        assert!(chrome.contains("title of every tab of every window"));
        assert!(chrome.contains("mode of every window"));
        assert!(chrome.contains("if m is not \"incognito\""));
        assert!(chrome.contains("URL of every tab of w"));
        assert!(!chrome.contains("repeat with t in tabs of w"));
        assert!(!chrome.contains("& tab &"));

        let safari = macos_browser_tabs_script("Safari").expect("safari script");
        assert!(safari.starts_with("set tabChar to character id 9"));
        assert!(safari.contains("if (count of windows) is 0 then return \"\""));
        assert!(safari.contains("URL of every tab of window wi"));
        assert!(safari.contains("name of every tab of window wi"));
        assert!(!safari.contains("repeat with t in tabs of w"));
        assert!(!safari.contains("& tab &"));

        assert!(macos_browser_tabs_script("Arc").is_some());
        assert!(macos_browser_tabs_script("Orion").is_some());
        assert!(macos_browser_tabs_script("Slack").is_none());
    }
}
