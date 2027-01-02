use crate::AppState;
use agent_bus::{
    complete_once, probe_local_open_source_model, stream_completion,
    validate_local_open_source_model, VisionMessage,
};
use context_engine::{
    is_browser_app_name, is_meeting_window, routing::tool_router::resolve_voice_app_dictate,
};
use parking_lot::Mutex;
#[cfg(any(target_os = "macos", target_os = "windows"))]
use perception::configure_anchor_window;
#[cfg(target_os = "macos")]
use perception::show_anchor_window_without_focus;
use perception::{
    activate_app_by_pid, extract_window_ax_text, inspect_selected_text, inspect_text_at_position,
    DefaultOcrEngine, DefaultScreenCapturer, OcrEngine, SelectedTextInfo, SelectionGesture,
};
use serde::{Deserialize, Serialize};
use shared_types::{
    ActiveWindowInfo, AnchorLocalModelStatus, AnchorPillMode, AnchorPillPayload,
    AnchorPillSettings, EmbeddedLlmModelInfo, HudCard, HudCardStatus, HudEvent, ModelConfig,
    ProviderKind, VoiceAppRoutingConfig,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};
use uuid::Uuid;

pub const ANCHOR_PILL_WINDOW_LABEL: &str = "anchor-pill";

const AMBIENT_COLLAPSED_W: f64 = 340.0;
const AMBIENT_COLLAPSED_H: f64 = 46.0;
const AMBIENT_EXPANDED_W: f64 = 424.0;
const AMBIENT_EXPANDED_H: f64 = 408.0;

const HIGHLIGHT_COLLAPSED_W: f64 = 132.0;
const HIGHLIGHT_COLLAPSED_H: f64 = 42.0;
const HIGHLIGHT_EXPANDED_W: f64 = 424.0;
const HIGHLIGHT_EXPANDED_H: f64 = 408.0;

const HIGHLIGHT_SETTLE_GRACE_MS: u64 = 320;
const HIGHLIGHT_AUTOHIDE_SECS: u64 = 5;
const HIGHLIGHT_NEAR_POINT_MARGIN: f64 = 96.0;
const HIGHLIGHT_HOVER_PAD: f64 = 16.0;

const DISMISS_COOLDOWN: Duration = Duration::from_secs(300);
const SELECTION_DISMISS_COOLDOWN: Duration = Duration::from_secs(20);
const CACHE_TTL: Duration = Duration::from_secs(600);
const LOCAL_PROBE_TTL: Duration = Duration::from_secs(20);
const MAX_CACHE_ENTRIES: usize = 24;

#[derive(Debug, Clone)]
pub struct CachedAmbientSuggestion {
    pub context_badge: String,
    pub primary_question: String,
    pub secondary_questions: Vec<String>,
    pub answer_markdown: String,
    pub created_at: Instant,
}

#[derive(Default)]
pub struct AnchorPillRuntime {
    pub current: Option<AnchorPillPayload>,
    pub anchor_window: Option<ActiveWindowInfo>,
    pub anchor_selection: Option<SelectedTextInfo>,
    pub anchor_context_text: String,
    pub last_pill_rect: Option<(f64, f64, f64, f64)>,
    /// User-dragged top-left origin `(x, y)` in logical screen coordinates for the active pill.
    pub user_moved_origin: Option<(f64, f64)>,
    /// Timestamp of the last programmatic window move so `WindowEvent::Moved` ignores our own moves.
    pub last_programmatic_move_at: Option<Instant>,
    /// Timestamp of the last programmatic window show so transient focus blips don't close it immediately.
    pub last_programmatic_show_at: Option<Instant>,
    pub dismissed_contexts: HashMap<String, Instant>,
    pub dismissed_selection: Option<(String, Instant)>,
    pub ambient_cache: HashMap<String, CachedAmbientSuggestion>,
    pub local_probe_cache: Option<(String, AnchorLocalModelStatus, Instant)>,
    pub generation: u64,
    pub window_focused: bool,
    pub input_focused: bool,
    /// Set to `true` once the user explicitly asks/explains or expands a cached answer on the active pill.
    pub has_user_asked: bool,
    /// Deduplication key `(pill_id, active_question, answer_markdown)` for the last answer archived to main HUD history.
    pub last_archived_key: Option<(String, String, String)>,
    pub dwell_task: Option<tauri::async_runtime::JoinHandle<()>>,
    pub ask_task: Option<tauri::async_runtime::JoinHandle<()>>,
    pub preload_task: Option<tauri::async_runtime::JoinHandle<()>>,
    pub highlight_autohide_task: Option<tauri::async_runtime::JoinHandle<()>>,
    /// Timestamp of the most recent external keyboard, scroll, or outside-pill click event.
    /// Cancels in-flight highlight grace timers so highlight-to-copy/edit never flashes the pill.
    pub last_user_input_at: Option<Instant>,
    pub active_cancel: Option<Arc<AtomicBool>>,
    pub ambient_cancel: Option<Arc<AtomicBool>>,
}

impl AnchorPillRuntime {
    /// Bumps the generation counter, aborts pending dwell/ask/autohide tasks, and signals
    /// in-flight LLM cancellations. Returns the new generation.
    fn cancel_inflight_tasks(&mut self) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        if let Some(h) = self.dwell_task.take() {
            h.abort();
        }
        if let Some(h) = self.ask_task.take() {
            h.abort();
        }
        if let Some(h) = self.highlight_autohide_task.take() {
            h.abort();
        }
        if let Some(flag) = self.active_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
        if let Some(flag) = self.ambient_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
        self.generation
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AnchorPillVoicePayload {
    pub state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partial_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RawAmbientSuggestion {
    #[serde(default = "default_worth_showing")]
    pub worth_showing: bool,
    #[serde(default)]
    pub context_badge: String,
    #[serde(default)]
    pub primary_question: String,
    #[serde(default)]
    pub answer_markdown: String,
    #[serde(default)]
    pub secondary_questions: Vec<String>,
}

fn default_worth_showing() -> bool {
    true
}

/// Applies platform floating/stealth flags to the secondary `anchor-pill` window if present.
pub fn configure_anchor_pill_window(app: &AppHandle, exclude_from_capture: bool) {
    let Some(win) = app.get_webview_window(ANCHOR_PILL_WINDOW_LABEL) else {
        return;
    };
    let _ = win.set_always_on_top(true);
    let _ = win.set_content_protected(exclude_from_capture);

    #[cfg(target_os = "macos")]
    {
        if let Ok(ns_win) = win.ns_window() {
            unsafe {
                configure_anchor_window(ns_win, exclude_from_capture);
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        let _ = win.set_skip_taskbar(true);
        if let Ok(hwnd) = win.hwnd() {
            unsafe {
                configure_anchor_window(hwnd.0, exclude_from_capture);
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        let _ = win.set_skip_taskbar(true);
        let _ = win.set_visible_on_all_workspaces(true);
    }
}

/// Pure Metal-contention guard: skip speculative background ambient LLM pre-answering while
/// live Whisper transcription (mic recording, live dictation, or active call mode) is using
/// the Apple Metal GPU so dictation latency is never degraded by background speculation.
pub fn should_defer_ambient_llm_for_audio(
    mic_recording: bool,
    live_dictation_active: bool,
    call_mode_active: bool,
) -> bool {
    mic_recording || live_dictation_active || call_mode_active
}

/// Immediately cancels any speculative background ambient LLM pre-answer (without disturbing
/// an explicit user-triggered popover question) so live Whisper transcription gets full Metal GPU priority.
pub fn cancel_inflight_ambient_llm(state: &AppState) {
    let mut rt = state.anchor_pill.lock();
    if let Some(flag) = rt.ambient_cancel.take() {
        flag.store(true, Ordering::Relaxed);
    }
}

/// Returns `true` for desktop/utility apps where an ambient suggestion pill would be noise.
pub fn should_skip_ambient_app(app_name: &str, window_title: &str) -> bool {
    let app = app_name.trim().to_lowercase();
    let title = window_title.trim().to_lowercase();
    if app.is_empty() && title.is_empty() {
        return true;
    }
    const SKIP_APPS: &[&str] = &[
        "finder",
        "dock",
        "windowmanager",
        "window server",
        "control center",
        "notification center",
        "spotlight",
        "system settings",
        "system preferences",
        "activity monitor",
        "music",
        "apple music",
        "spotify",
        "tidal",
        "podcasts",
        "photos",
        "clock",
        "calculator",
        "voice memos",
        "screenshot",
        "screensaverengine",
        "loginwindow",
        "1password",
        "keychain access",
        "passwords",
        "bitwarden",
    ];
    if shared_types::brand::is_self_app_name(&app) || SKIP_APPS.iter().any(|s| app == *s) {
        return true;
    }
    title == "desktop" || title == "new tab" || title == "start page"
}

/// Scope predicate for the Single Morphing HUD: ambient page suggestions belong ONLY to
/// reading/browsing contexts (e.g. Chrome, Safari, Arc, PDFs) where the Main HUD morphs into
/// its compact pill. Creation/agent workspaces (Orca, Cursor, VS Code, Terminals) and active
/// calls/meetings use the Full HUD instead and never show ambient pill suggestions.
pub fn should_offer_ambient_suggestion(
    win: &ActiveWindowInfo,
    voice_routing: &VoiceAppRoutingConfig,
    call_active: bool,
) -> bool {
    if call_active || should_skip_ambient_app(&win.app_name, &win.window_title) {
        return false;
    }
    if is_meeting_window(win) {
        return false;
    }
    // Check app-level workspace routing while ignoring transient editable-element focus
    // (clicking Chrome's URL bar or a webpage search box should not drop reading-mode suggestions).
    let mut app_level_win = win.clone();
    app_level_win.focused_element_editable = None;
    !resolve_voice_app_dictate(&app_level_win, voice_routing)
}

/// Computes `(x, y, width, height)` in top-left screen coordinates for the Ambient Pill
/// anchored inside the bottom-right corner of the active window.
pub fn compute_ambient_rect(
    win: &ActiveWindowInfo,
    expanded: bool,
) -> Option<(f64, f64, f64, f64)> {
    if win.width < 280 || win.height < 180 {
        return None;
    }
    let (w, h) = if expanded {
        (AMBIENT_EXPANDED_W, AMBIENT_EXPANDED_H)
    } else {
        (AMBIENT_COLLAPSED_W, AMBIENT_COLLAPSED_H)
    };
    let margin = 18.0;
    let raw_x = (win.x as f64) + (win.width as f64) - w - margin;
    let raw_y = (win.y as f64) + (win.height as f64) - h - margin;
    // Allow negative coordinates on left/upper secondary displays (native show clamps to visibleFrame).
    let x = if win.x >= 0 { raw_x.max(8.0) } else { raw_x };
    let y = if win.y >= 0 { raw_y.max(36.0) } else { raw_y };
    Some((x, y, w, h))
}

/// Computes `(x, y, width, height)` in top-left screen coordinates for the Highlight-to-Ask pill
/// floating right above (or flipping cleanly below) the user's selected text.
pub fn compute_highlight_rect(sel: &SelectedTextInfo, expanded: bool) -> (f64, f64, f64, f64) {
    let (w, h) = if expanded {
        (HIGHLIGHT_EXPANDED_W, HIGHLIGHT_EXPANDED_H)
    } else {
        (HIGHLIGHT_COLLAPSED_W, HIGHLIGHT_COLLAPSED_H)
    };
    let cx = if sel.has_bounds && sel.width > 1.0 {
        sel.x + sel.width * 0.5
    } else {
        sel.mouse_x
    };
    let top_y = if sel.has_bounds && sel.height > 1.0 {
        sel.y
    } else {
        sel.mouse_y
    };
    let bottom_y = if sel.has_bounds && sel.height > 1.0 {
        sel.y + sel.height
    } else {
        sel.mouse_y + 20.0
    };

    // Allow negative coordinates on left/upper secondary displays (native show clamps to visibleFrame).
    let x = if cx >= 0.0 {
        (cx - w * 0.5).max(8.0)
    } else {
        cx - w * 0.5
    };
    let above_y = top_y - h - 10.0;
    let y = if above_y >= 36.0 || top_y < 0.0 {
        above_y
    } else {
        bottom_y + 10.0
    };
    (x, y, w, h)
}

/// Computes `(x, y, width, height)` in top-left screen coordinates for the Right-Click Explain
/// pill, floating cleanly above the cursor so it does not collide with the app's native context
/// menu (which typically opens below-right of the click point).
pub fn compute_right_click_rect(sel: &SelectedTextInfo, expanded: bool) -> (f64, f64, f64, f64) {
    let (w, h) = if expanded {
        (HIGHLIGHT_EXPANDED_W, HIGHLIGHT_EXPANDED_H)
    } else {
        (HIGHLIGHT_COLLAPSED_W, HIGHLIGHT_COLLAPSED_H)
    };
    let anchor_x = if sel.has_bounds && sel.width > 1.0 && (sel.x + sel.width * 0.5 - sel.mouse_x).abs() <= 140.0 {
        sel.x + sel.width * 0.5
    } else {
        sel.mouse_x
    };
    let top_y = if sel.has_bounds && sel.height > 1.0 && (sel.y - sel.mouse_y).abs() <= 80.0 {
        sel.y.min(sel.mouse_y)
    } else {
        sel.mouse_y
    };

    let above_y = top_y - h - 16.0;
    // Allow negative Y on upper secondary displays (macOS native show clamps to visibleFrame).
    if above_y >= 36.0 || top_y < 0.0 {
        let x = if anchor_x >= 0.0 {
            (anchor_x - w * 0.5).max(8.0)
        } else {
            anchor_x - w * 0.5
        };
        (x, above_y, w, h)
    } else {
        // Near the very top edge of the primary monitor: offset left of the cursor so we stay clear
        // of the native context menu opening to the right.
        let left_x = sel.mouse_x - w - 16.0;
        if left_x >= 8.0 {
            (left_x, top_y.max(36.0), w, h)
        } else {
            ((sel.mouse_x + 16.0).max(8.0), top_y.max(36.0), w, h)
        }
    }
}

/// Returns `true` when `(px, py)` lies within `rect = (x, y, w, h)` expanded by `pad` pixels.
fn point_in_rect_padded(px: f64, py: f64, rect: (f64, f64, f64, f64), pad: f64) -> bool {
    let (x, y, w, h) = rect;
    px >= x - pad && px <= x + w + pad && py >= y - pad && py <= y + h + pad
}

/// Returns `true` when `(px, py)` lies within `rect = (x, y, w, h)` (with a small 6px hit-slop).
pub fn point_in_rect(px: f64, py: f64, rect: (f64, f64, f64, f64)) -> bool {
    point_in_rect_padded(px, py, rect, 6.0)
}

fn selection_is_near_point_with_margin(
    sel: &SelectedTextInfo,
    ax_x: f64,
    ax_y: f64,
    margin: f64,
) -> bool {
    if !sel.has_bounds || sel.width <= 1.0 || sel.height <= 1.0 {
        return true;
    }
    ax_x >= sel.x - margin
        && ax_x <= sel.x + sel.width + margin
        && ax_y >= sel.y - margin
        && ax_y <= sel.y + sel.height + margin
}

/// Returns `true` when an AX selection is near the right-click point (or has no known bounds),
/// preventing a stale selection elsewhere on the page from hijacking a right-click on a new word.
pub fn selection_is_near_point(sel: &SelectedTextInfo, ax_x: f64, ax_y: f64) -> bool {
    selection_is_near_point_with_margin(sel, ax_x, ax_y, 140.0)
}

/// Returns `true` when settings permit showing the Explain pill for a highlight or right-click.
pub fn should_allow_highlight_trigger(cfg: &AnchorPillSettings, is_right_click: bool) -> bool {
    if !cfg.enabled {
        return false;
    }
    if is_right_click {
        cfg.right_click_to_ask
    } else {
        cfg.highlight_to_ask
    }
}

/// Returns `true` when `text` looks like meaningful readable content worth offering "Explain" on
/// (as opposed to stray punctuation drags or bare single-token URLs selected for copying).
pub fn selection_text_is_explainable(text: &str) -> bool {
    let trimmed = text.trim();
    let char_count = trimmed.chars().count();
    if !(2..=420).contains(&char_count) {
        return false;
    }
    if trimmed.chars().filter(|c| c.is_alphanumeric()).count() < 2 {
        return false;
    }
    if !trimmed.chars().any(char::is_whitespace) {
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("http://")
            || lower.starts_with("https://")
            || lower.starts_with("mailto:")
            || lower.starts_with("file://")
            || lower.starts_with("www.")
        {
            return false;
        }
    }
    true
}

/// Smart Reading Mode eligibility gate for highlight-triggered Explain pills:
/// - Skips editable inputs, text areas, URL bars, and code editors (`sel.is_editable`).
/// - Skips stale selections far from the pointer (e.g. scrollbar, tab, or window-titlebar drags).
/// - Skips non-readable selections (stray punctuation or bare URLs), except deferred canvas-terminal
///   selections whose text is extracted lazily only when the user clicks Explain.
pub fn is_reading_selection_eligible(sel: &SelectedTextInfo, ax_x: f64, ax_y: f64) -> bool {
    if sel.is_editable {
        return false;
    }
    if !selection_is_near_point_with_margin(sel, ax_x, ax_y, HIGHLIGHT_NEAR_POINT_MARGIN) {
        return false;
    }
    if sel.deferred_copy_pid.is_some() && sel.text.trim().is_empty() {
        return true;
    }
    selection_text_is_explainable(&sel.text)
}

/// Builds a deferred `SelectedTextInfo` anchored to a drag or multi-click gesture inside a
/// canvas/GPU terminal (`xterm.js` in Orca/VS Code/Cursor, Ghostty, Alacritty, Kitty, WezTerm).
/// Requires either a multi-click (`>= 2`) or a deliberate drag (`>= 12px`) so accidental click
/// jiggles never trigger the Explain chip. Text is extracted lazily only on click.
pub fn build_deferred_canvas_terminal_selection(
    pid: u32,
    gesture: SelectionGesture,
) -> Option<SelectedTextInfo> {
    if pid == 0 {
        return None;
    }
    if gesture.click_count < 2 && gesture.drag_distance() < 12.0 {
        return None;
    }
    let min_x = gesture.down_x.min(gesture.up_x);
    let min_y = gesture.down_y.min(gesture.up_y);
    let width = (gesture.up_x - gesture.down_x).abs().max(24.0);
    let height = (gesture.up_y - gesture.down_y).abs().max(18.0);
    Some(SelectedTextInfo {
        text: String::new(),
        has_bounds: true,
        x: min_x,
        y: min_y,
        width,
        height,
        mouse_x: gesture.up_x,
        mouse_y: gesture.up_y,
        is_editable: false,
        deferred_copy_pid: Some(pid),
        ..Default::default()
    })
}

/// Normalizes lazily-copied terminal selection text (preserving readability up to 420 chars)
/// and rejects empty or non-explainable selections.
pub fn normalize_deferred_copied_text(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.chars().count() < 2 {
        return None;
    }
    let bounded: String = if trimmed.chars().count() > 420 {
        trimmed.chars().take(420).collect::<String>().trim_end().to_string()
    } else {
        trimmed.to_string()
    };
    if !selection_text_is_explainable(&bounded) {
        return None;
    }
    Some(bounded)
}

/// Returns `true` if keyboard, scroll, or outside-click user input occurred strictly after `started_at`.
/// Combines in-process interaction timestamps with the OS HID keyboard/scroll idle clock (which works
/// on macOS even when Input Monitoring is not granted).
pub fn user_input_occurred_since(
    started_at: Instant,
    last_recorded_input: Option<Instant>,
    os_keyboard_or_scroll_idle_secs: Option<f64>,
) -> bool {
    if last_recorded_input.is_some_and(|t| t > started_at) {
        return true;
    }
    if let Some(idle_secs) = os_keyboard_or_scroll_idle_secs {
        let elapsed = started_at.elapsed().as_secs_f64();
        if idle_secs.is_finite() && idle_secs >= 0.0 && idle_secs + 0.015 < elapsed {
            return true;
        }
    }
    false
}

const THINK_OPEN_TAGS: &[(&str, &str)] = &[
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<|thought|>", "<|/thought|>"),
];

const SPECIAL_CHAT_TOKENS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|assistant|>",
    "<|user|>",
];

fn trailing_partial_tag_len(text: &str, tags: &[&str]) -> usize {
    let max_probe = tags
        .iter()
        .map(|t| t.len().saturating_sub(1))
        .max()
        .unwrap_or(0)
        .min(text.len());
    for len in (1..=max_probe).rev() {
        let start = text.len() - len;
        if !text.is_char_boundary(start) {
            continue;
        }
        let suffix = &text[start..];
        if tags.iter().any(|tag| tag.starts_with(suffix)) {
            return len;
        }
    }
    0
}

/// Stateful streaming filter that suppresses `<think>...</think>` / `<thought>...</thought>`
/// reasoning spans and leaked special chat tokens even when tags split across arbitrary token
/// boundaries (e.g. `"<"`, `"think"`, `">"`).
#[derive(Debug, Default)]
pub struct ThinkStreamFilter {
    in_think: bool,
    close_tag: &'static str,
    pending: String,
    emitted_any: bool,
}

impl ThinkStreamFilter {
    pub fn new() -> Self {
        Self::default()
    }

    fn push_visible(&mut self, out: &mut String, segment: &str) {
        if segment.is_empty() {
            return;
        }
        if !self.emitted_any {
            let trimmed = segment.trim_start();
            if trimmed.is_empty() {
                return;
            }
            out.push_str(trimmed);
            self.emitted_any = true;
        } else {
            out.push_str(segment);
        }
    }

    pub fn push(&mut self, delta: &str) -> String {
        if delta.is_empty() {
            return String::new();
        }
        self.pending.push_str(delta);
        let mut out = String::new();

        loop {
            if self.in_think {
                if let Some(end_idx) = self.pending.find(self.close_tag) {
                    let after = end_idx + self.close_tag.len();
                    self.pending.drain(..after);
                    self.in_think = false;
                    self.close_tag = "";
                    continue;
                }
                let keep = trailing_partial_tag_len(&self.pending, &[self.close_tag]);
                let drop_len = self.pending.len().saturating_sub(keep);
                if drop_len > 0 {
                    self.pending.drain(..drop_len);
                }
                break;
            }

            // Find earliest opening think tag or leaked special token in `self.pending`.
            let mut earliest: Option<(usize, usize, Option<&'static str>)> = None;
            for &(open, close) in THINK_OPEN_TAGS {
                if let Some(idx) = self.pending.find(open) {
                    if earliest.is_none_or(|(best, _, _)| idx < best) {
                        earliest = Some((idx, open.len(), Some(close)));
                    }
                }
            }
            for &tok in SPECIAL_CHAT_TOKENS {
                if let Some(idx) = self.pending.find(tok) {
                    if earliest.is_none_or(|(best, _, _)| idx < best) {
                        earliest = Some((idx, tok.len(), None));
                    }
                }
            }

            if let Some((idx, tag_len, close_opt)) = earliest {
                let before = self.pending[..idx].to_string();
                self.push_visible(&mut out, &before);
                self.pending.drain(..idx + tag_len);
                if let Some(close) = close_opt {
                    self.in_think = true;
                    self.close_tag = close;
                }
                continue;
            }

            const ALL_OPEN_AND_SPECIAL: &[&str] = &[
                "<think>",
                "<thought>",
                "<|thought|>",
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
                "<|assistant|>",
                "<|user|>",
            ];
            let keep = trailing_partial_tag_len(&self.pending, ALL_OPEN_AND_SPECIAL);
            let emit_len = self.pending.len().saturating_sub(keep);
            if emit_len > 0 {
                let chunk = self.pending[..emit_len].to_string();
                self.push_visible(&mut out, &chunk);
                self.pending.drain(..emit_len);
            }
            break;
        }

        out
    }

    pub fn finish(&mut self) -> String {
        if self.in_think || self.pending.is_empty() {
            self.pending.clear();
            return String::new();
        }
        let rem = std::mem::take(&mut self.pending);
        let mut out = String::new();
        self.push_visible(&mut out, &rem);
        out
    }
}

/// Strips `<think>...</think>` / `<thought>...</thought>` blocks and leaked special chat tokens
/// emitted by local open-source models (e.g. Qwen, DeepSeek-R1) so rendered markdown stays crisp.
pub fn strip_think_blocks(raw: &str) -> String {
    let mut filter = ThinkStreamFilter::new();
    let mut out = filter.push(raw);
    out.push_str(&filter.finish());
    out.trim().to_string()
}

/// Parses structured JSON output from the ambient pre-answer LLM call, stripping optional
/// `<think>` blocks and markdown code fences and sanitizing question lengths.
pub fn parse_ambient_suggestion_json(raw: &str) -> Option<RawAmbientSuggestion> {
    let stripped = strip_think_blocks(raw);
    let trimmed = stripped.trim();
    if trimmed.is_empty() {
        return None;
    }
    let cleaned = if let Some(rest) = trimmed.strip_prefix("```") {
        let after_lang = rest
            .split_once('\n')
            .map(|(_, body)| body)
            .unwrap_or(rest);
        after_lang
            .rsplit_once("```")
            .map(|(body, _)| body)
            .unwrap_or(after_lang)
            .trim()
    } else {
        trimmed
    };

    let json_slice = match (cleaned.find('{'), cleaned.rfind('}')) {
        (Some(start), Some(end)) if end > start => &cleaned[start..=end],
        _ => cleaned,
    };

    let mut parsed: RawAmbientSuggestion = serde_json::from_str(json_slice).ok()?;
    parsed.context_badge = truncate_clean(&parsed.context_badge, 46);
    parsed.primary_question = truncate_clean(&parsed.primary_question, 96);
    parsed.answer_markdown = parsed.answer_markdown.trim().to_string();
    parsed.secondary_questions = parsed
        .secondary_questions
        .into_iter()
        .map(|q| truncate_clean(&q, 90))
        .filter(|q| !q.is_empty() && q != &parsed.primary_question)
        .take(2)
        .collect();

    if !parsed.worth_showing || parsed.primary_question.is_empty() {
        return None;
    }
    Some(parsed)
}

fn truncate_clean(s: &str, max_chars: usize) -> String {
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let count = collapsed.chars().count();
    if count <= max_chars {
        collapsed
    } else {
        let mut out: String = collapsed.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

pub fn format_context_badge(win: &ActiveWindowInfo) -> String {
    let app = win.app_name.trim();
    if let Some(lbl) = win
        .context_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return truncate_clean(&format!("{app} · {lbl}"), 44);
    }
    let title = win.window_title.trim();
    if !title.is_empty() && !title.eq_ignore_ascii_case(app) {
        return truncate_clean(&format!("{app} · {title}"), 44);
    }
    truncate_clean(app, 44)
}

/// Builds ambient suggestions using the matched App Adapter's `actions` when present,
/// falling back cleanly to `build_heuristic_ambient_suggestion`.
pub fn build_adapter_ambient_suggestion(
    registry: &hud_sdk::AdapterRegistry,
    win: &ActiveWindowInfo,
) -> CachedAmbientSuggestion {
    let resolved = registry.resolve(win);
    if !resolved.actions.is_empty() {
        let mut iter = resolved.actions.iter().map(|a| {
            if !a.prompt.trim().is_empty() {
                a.prompt.trim().to_string()
            } else {
                a.label.trim().to_string()
            }
        });
        if let Some(primary) = iter.next() {
            let secondaries: Vec<String> = iter.take(2).collect();
            return CachedAmbientSuggestion {
                context_badge: format_context_badge(win),
                primary_question: primary,
                secondary_questions: secondaries,
                answer_markdown: String::new(),
                created_at: Instant::now(),
            };
        }
    }
    build_heuristic_ambient_suggestion(win)
}

/// Builds a concise heuristic ambient prompt when pre-answering is disabled or no cloud API key
/// is configured yet, so the user still gets tailored one-click questions they can inspect or send to HUD.
pub fn build_heuristic_ambient_suggestion(win: &ActiveWindowInfo) -> CachedAmbientSuggestion {
    let app_low = win.app_name.to_lowercase();
    let title_low = win.window_title.to_lowercase();
    let badge = format_context_badge(win);

    let (primary, secondaries) = if app_low.contains("code")
        || app_low.contains("cursor")
        || app_low.contains("zed")
        || app_low.contains("xcode")
        || app_low.contains("orca")
        || app_low.contains("intellij")
        || app_low.contains("rustrover")
        || app_low.contains("neovim")
    {
        (
            "Explain what this code does and flag risks".to_string(),
            vec![
                "Spot any edge cases or bugs here".to_string(),
                "How should I test or simplify this?".to_string(),
            ],
        )
    } else if app_low.contains("terminal")
        || app_low.contains("iterm")
        || app_low.contains("warp")
        || app_low.contains("ghostty")
        || app_low.contains("alacritty")
    {
        (
            "Explain this terminal output or error".to_string(),
            vec![
                "What is the quickest fix to run next?".to_string(),
                "Summarize the key failure lines".to_string(),
            ],
        )
    } else if app_low.contains("slack")
        || app_low.contains("discord")
        || app_low.contains("teams")
        || app_low.contains("mail")
        || app_low.contains("linear")
    {
        (
            "Summarize this thread & suggest a reply".to_string(),
            vec![
                "What action items or blockers are here?".to_string(),
                "Draft a concise response".to_string(),
            ],
        )
    } else if title_low.contains("pull request") || title_low.contains("github") {
        (
            "Summarize this PR & check for risks".to_string(),
            vec![
                "What are the trickiest changes here?".to_string(),
                "Draft concise review comments".to_string(),
            ],
        )
    } else {
        (
            "Summarize the key concepts on this page".to_string(),
            vec![
                "Explain the trickiest idea simply".to_string(),
                "What should I pay attention to here?".to_string(),
            ],
        )
    };

    CachedAmbientSuggestion {
        context_badge: badge,
        primary_question: primary,
        secondary_questions: secondaries,
        answer_markdown: String::new(),
        created_at: Instant::now(),
    }
}

fn local_model_cache_key(cfg: &ModelConfig) -> String {
    format!(
        "{:?}|{}|{}",
        cfg.provider,
        cfg.base_url.as_deref().unwrap_or("").trim(),
        cfg.model.trim()
    )
}

fn probe_embedded_local_model(
    state: &AppState,
    cfg: &ModelConfig,
    auto_trigger_download: bool,
) -> (AnchorLocalModelStatus, Option<ModelConfig>) {
    let target_id = embedded_llm::resolve_embedded_llm_id(&cfg.model);
    let all_models = embedded_llm::list_embedded_llm_models();
    let downloaded_ids: Vec<String> = all_models
        .iter()
        .filter(|m| m.downloaded)
        .map(|m| m.id.clone())
        .collect();

    if !state.settings.read().local_chatbot_enabled {
        let status = AnchorLocalModelStatus {
            reachable: false,
            endpoint: "embedded://metal-gguf".to_string(),
            configured_model: target_id.to_string(),
            resolved_model: None,
            available_models: downloaded_ids,
            error: Some(
                "Built-in Local AI Assistant is paused to save memory. Resume it in Settings → Models & Keys, or configure a cloud/Ollama provider."
                    .to_string(),
            ),
        };
        return (status, None);
    }

    if let Some(ready_id) = embedded_llm::resolve_downloaded_model_id(target_id) {
        let mut resolved_cfg = cfg.clone();
        resolved_cfg.provider = ProviderKind::Embedded;
        resolved_cfg.model = ready_id.to_string();
        let status = AnchorLocalModelStatus {
            reachable: true,
            endpoint: "embedded://metal-gguf".to_string(),
            configured_model: target_id.to_string(),
            resolved_model: Some(ready_id.to_string()),
            available_models: downloaded_ids,
            error: None,
        };
        return (status, Some(resolved_cfg));
    }

    let progress_msg = if let Some(prog) = embedded_llm::active_download_progress(target_id) {
        if let Some(total) = prog.total_bytes.filter(|t| *t > 0) {
            let pct = ((prog.downloaded_bytes as f64 / total as f64) * 100.0).min(100.0) as u32;
            format!("Downloading built-in model `{target_id}` ({pct}%)…")
        } else {
            let mb = prog.downloaded_bytes / (1024 * 1024);
            format!("Downloading built-in model `{target_id}` ({mb} MB)…")
        }
    } else {
        if auto_trigger_download {
            spawn_embedded_llm_preload(state.clone(), false);
        }
        let size_mb = embedded_llm::find_spec(target_id)
            .map(|s| s.size_mb)
            .unwrap_or(1120);
        format!(
            "Downloading built-in model `{target_id}` (~{size_mb} MB) in the background…"
        )
    };

    let status = AnchorLocalModelStatus {
        reachable: false,
        endpoint: "embedded://metal-gguf".to_string(),
        configured_model: target_id.to_string(),
        resolved_model: None,
        available_models: downloaded_ids,
        error: Some(progress_msg),
    };
    (status, None)
}

async fn resolve_local_anchor_model(
    state: &AppState,
    cfg: &ModelConfig,
    force_refresh: bool,
) -> (AnchorLocalModelStatus, Option<ModelConfig>) {
    if cfg.provider == ProviderKind::Embedded {
        return probe_embedded_local_model(state, cfg, !force_refresh);
    }

    let key = local_model_cache_key(cfg);
    if !force_refresh {
        if let Some((cached_key, status, ts)) = state.anchor_pill.lock().local_probe_cache.clone() {
            if cached_key == key && ts.elapsed() < LOCAL_PROBE_TTL {
                let resolved_cfg = status.resolved_model.as_ref().map(|m| {
                    let mut c = cfg.clone();
                    c.model = m.clone();
                    c
                });
                return (status, resolved_cfg);
            }
        }
    }

    let status = probe_local_open_source_model(cfg).await;
    let resolved_cfg = status.resolved_model.as_ref().map(|m| {
        let mut c = cfg.clone();
        c.model = m.clone();
        c
    });
    state.anchor_pill.lock().local_probe_cache = Some((key, status.clone(), Instant::now()));
    (status, resolved_cfg)
}

fn local_setup_markdown(cfg: &ModelConfig, status: &AnchorLocalModelStatus) -> String {
    if cfg.provider == ProviderKind::Embedded {
        let model = embedded_llm::resolve_embedded_llm_id(&cfg.model);
        let reason = status
            .error
            .as_deref()
            .unwrap_or("Preparing built-in local model…");
        if reason.contains("paused") || reason.contains("turned off") {
            return format!(
                "**Built-in Local AI Assistant is paused:** {reason}\n\n- Downloaded local models stay on disk, and Voice Type, Dashcam, Transcripts, and MCP remain active with **0 MB** local AI memory.\n- Resume it anytime in **Settings → Models & Keys**, or add a cloud/Ollama provider."
            );
        }
        return format!(
            "**Built-in local model preparing (`{model}`):** {reason}\n\n- **Zero external setup:** {} runs an embedded Apple Metal GGUF model directly in-app (no Ollama or cloud API keys required).\n- First-time weights download once automatically in the background — view live progress in **Settings → Dashcam → On-Page Anchor Pill**.\n- Or click **Open in HUD** below to answer immediately with your main HUD.",
            shared_types::brand::APP_NAME
        );
    }
    let model = if cfg.model.trim().is_empty() {
        "qwen3.5:4b"
    } else {
        cfg.model.trim()
    };
    let reason = status
        .error
        .as_deref()
        .unwrap_or("Local open-source model server is offline.");
    format!(
        "**Local open-source model unavailable:** {reason}\n\n- **Zero-dependency option:** switch **Local Runtime** to **Built-in (Bundled Metal GGUF)** in **Settings → Dashcam → On-Page Anchor Pill**.\n- **Or use Ollama / LM Studio / `llama-server`:** run `ollama pull {model}` or configure your localhost URL.\n- Or click **Open in HUD** below to send this question to your main HUD / coding agent."
    )
}

fn position_and_show_anchor_window(
    state: &AppState,
    app: &AppHandle,
    rect: (f64, f64, f64, f64),
    show_now: bool,
    focus_window: bool,
) {
    let Some(win) = app.get_webview_window(ANCHOR_PILL_WINDOW_LABEL) else {
        return;
    };
    {
        let mut rt = state.anchor_pill.lock();
        let now = Instant::now();
        rt.last_programmatic_move_at = Some(now);
        if show_now {
            rt.last_programmatic_show_at = Some(now);
        }
    }
    let (x, y, w, h) = rect;

    #[cfg(target_os = "macos")]
    {
        if let Ok(ns_win) = win.ns_window() {
            unsafe {
                show_anchor_window_without_focus(ns_win, x, y, w, h, show_now);
            }
        }
        if focus_window {
            let _ = win.set_focus();
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = win.set_size(tauri::LogicalSize::new(w, h));
        let _ = win.set_position(tauri::LogicalPosition::new(x, y));
        if show_now {
            let _ = win.show();
        }
        if focus_window {
            let _ = win.set_focus();
        }
    }
}

pub fn hide_anchor_window(app: &AppHandle) {
    if let Some(win) = app.get_webview_window(ANCHOR_PILL_WINDOW_LABEL) {
        let _ = win.hide();
    }
}

fn emit_anchor_state(app: &AppHandle, payload: &AnchorPillPayload) {
    // Emit once to all subscribed windows (main HUD + anchor-pill). Calling `emit_to`
    // separately per label delivers duplicate events in Tauri v2 to any listener registered
    // with `EventTarget::Any` (default `listen()`).
    let _ = app.emit("anchor-pill-state", payload);
}

fn emit_anchor_delta(app: &AppHandle, id: &str, delta: &str) {
    let body = serde_json::json!({ "id": id, "delta": delta });
    let _ = app.emit("anchor-pill-delta", &body);
}

pub fn emit_anchor_voice(app: &AppHandle, payload: &AnchorPillVoicePayload) {
    let _ = app.emit_to(ANCHOR_PILL_WINDOW_LABEL, "anchor-pill-voice", payload);
}

/// Pure routing predicate: voice dictation should stream directly into the Anchor Pill's
/// follow-up text box (and bypass the main HUD) whenever the pill is visible, expanded
/// (so its text box is open), and either the pill window or its input currently has focus.
pub fn should_route_dictation_to_anchor_pill(
    current: Option<&AnchorPillPayload>,
    window_focused: bool,
    input_focused: bool,
) -> bool {
    let Some(cur) = current else {
        return false;
    };
    cur.mode != AnchorPillMode::Hidden && cur.expanded && (input_focused || window_focused)
}

/// Returns `true` when the Anchor Pill popover is open & active so voice dictation should
/// stream straight into the pill's text box instead of the main HUD or background app.
pub fn is_dictation_target_active(state: &AppState, app: Option<&AppHandle>) -> bool {
    let os_focused = app
        .and_then(|a| a.get_webview_window(ANCHOR_PILL_WINDOW_LABEL))
        .and_then(|w| w.is_focused().ok())
        .unwrap_or(false);
    let rt = state.anchor_pill.lock();
    should_route_dictation_to_anchor_pill(
        rt.current.as_ref(),
        rt.window_focused || os_focused,
        rt.input_focused,
    )
}

/// Pure predicate: returns `true` when clicking at `(ax_x, ax_y)` lies outside the active
/// Highlight/Explain pill or popover and should close it.
pub fn should_dismiss_on_outside_pointer_down(
    current: Option<&AnchorPillPayload>,
    last_pill_rect: Option<(f64, f64, f64, f64)>,
    ax_x: f64,
    ax_y: f64,
) -> bool {
    if last_pill_rect.is_some_and(|r| point_in_rect(ax_x, ax_y, r)) {
        return false;
    }
    current.is_some_and(|p| p.mode == AnchorPillMode::Highlight)
}

/// Pure predicate: returns `true` when an expanded Highlight/Explain window should close on
/// losing focus or when the user clicks into the main HUD window, ignoring a brief grace period
/// right after programmatic window presentation.
fn should_dismiss_on_focus_loss(
    current: Option<&AnchorPillPayload>,
    last_programmatic_show_at: Option<Instant>,
) -> bool {
    if last_programmatic_show_at.is_some_and(|ts| ts.elapsed() < Duration::from_millis(250)) {
        return false;
    }
    current.is_some_and(|p| p.mode == AnchorPillMode::Highlight && p.expanded)
}

/// Tracks OS focus transitions of the secondary `anchor-pill` window.
pub fn on_anchor_window_focus_changed(state: &AppState, focused: bool) {
    let (should_handoff, should_hide) = {
        let mut rt = state.anchor_pill.lock();
        rt.window_focused = focused;
        if !focused {
            rt.input_focused = false;
        }
        let handoff = focused
            && rt
                .current
                .as_ref()
                .is_some_and(|p| p.mode != AnchorPillMode::Hidden && p.expanded);
        let hide = !focused
            && should_dismiss_on_focus_loss(rt.current.as_ref(), rt.last_programmatic_show_at);
        (handoff, hide)
    };
    if should_handoff {
        crate::maybe_handoff_active_recording_to_anchor_pill(state);
    } else if should_hide {
        if let Some(app) = state.app_handle.lock().clone() {
            clear_and_hide_with_options(state, &app, false, false);
        }
    }
}

/// Called when the main HUD window gains OS focus (macOS global mouse monitors ignore same-PID
/// clicks, so clicking out of the Explain popover into the main HUD closes the popover here).
pub fn on_main_window_focused(state: &AppState) {
    let should_hide = {
        let rt = state.anchor_pill.lock();
        should_dismiss_on_focus_loss(rt.current.as_ref(), rt.last_programmatic_show_at)
    };
    if should_hide {
        if let Some(app) = state.app_handle.lock().clone() {
            clear_and_hide_with_options(state, &app, false, false);
        }
    }
}

/// Pure helper that updates `last_pill_rect` and `user_moved_origin` from a window move event.
fn apply_anchor_window_moved(
    rt: &mut AnchorPillRuntime,
    phys_x: i32,
    phys_y: i32,
    scale_factor: f64,
) {
    let scale = if scale_factor.is_finite() && scale_factor > 0.0 {
        scale_factor
    } else {
        1.0
    };
    let lx = phys_x as f64 / scale;
    let ly = phys_y as f64 / scale;
    if let Some((_, _, w, h)) = rt.last_pill_rect {
        rt.last_pill_rect = Some((lx, ly, w, h));
    }
    let is_programmatic = rt
        .last_programmatic_move_at
        .map(|ts| ts.elapsed() < Duration::from_millis(250))
        .unwrap_or(false);
    if !is_programmatic && rt.current.is_some() {
        rt.user_moved_origin = Some((lx, ly));
    }
}

/// Tracks OS move events of the secondary `anchor-pill` window so dragging the pill
/// keeps `last_pill_rect` accurate (preventing false outside-click dismissals) and
/// preserves the user's dragged position across expand/collapse/follow-up asks.
pub fn on_anchor_window_moved(state: &AppState, phys_x: i32, phys_y: i32, scale_factor: f64) {
    let mut rt = state.anchor_pill.lock();
    apply_anchor_window_moved(&mut rt, phys_x, phys_y, scale_factor);
}

fn hidden_payload() -> AnchorPillPayload {
    AnchorPillPayload {
        id: String::new(),
        mode: AnchorPillMode::Hidden,
        context_key: String::new(),
        app_name: String::new(),
        context_badge: String::new(),
        window_title: String::new(),
        selected_text: None,
        primary_question: String::new(),
        secondary_questions: Vec::new(),
        active_question: String::new(),
        answer_markdown: String::new(),
        cached: false,
        streaming: false,
        expanded: false,
        api_key_configured: true,
        error: None,
    }
}

/// Syncs Anchor Pill visibility & stealth flags after Settings change.
pub fn sync_after_settings_change(state: &AppState, app: &AppHandle) {
    let (anchor_cfg, exclude) = {
        let s = state.settings.read();
        (s.anchor_pill.clone(), s.exclude_from_capture)
    };
    configure_anchor_pill_window(app, exclude);
    // Invalidate cached local runtime probe whenever Anchor Pill settings change.
    state.anchor_pill.lock().local_probe_cache = None;
    if !anchor_cfg.enabled {
        clear_and_hide(state, app, false);
    } else {
        if anchor_cfg.local_model.provider == ProviderKind::Embedded {
            spawn_embedded_llm_preload(state.clone(), false);
        }
        if !anchor_cfg.ambient_pill {
            let is_ambient = state
                .anchor_pill
                .lock()
                .current
                .as_ref()
                .map(|p| p.mode == AnchorPillMode::Ambient)
                .unwrap_or(false);
            if is_ambient {
                clear_and_hide(state, app, false);
            }
        }
    }
}

/// Builds a main-HUD history card from a completed (or partially answered) Anchor Pill Q&A.
pub fn build_anchor_history_card(
    payload: &AnchorPillPayload,
    anchor_win: Option<&ActiveWindowInfo>,
) -> Option<HudCard> {
    if payload.mode == AnchorPillMode::Hidden {
        return None;
    }
    let question = payload.active_question.trim();
    let answer = strip_think_blocks(&payload.answer_markdown);
    if question.is_empty() || answer.is_empty() {
        return None;
    }

    let selected = payload
        .selected_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let title = match payload.mode {
        AnchorPillMode::Highlight if question.to_ascii_lowercase().starts_with("explain") => {
            "Explain"
        }
        AnchorPillMode::Highlight => "Highlight Ask",
        AnchorPillMode::Ambient => "Anchor Ask",
        AnchorPillMode::Hidden => return None,
    };

    let subtitle = match selected {
        Some(sel) if question.eq_ignore_ascii_case("explain this") => {
            Some(format!("“{}”", truncate_clean(sel, 84)))
        }
        _ => Some(truncate_clean(question, 96)),
    };

    let markdown = match selected {
        Some(sel) => format!("> “{}”\n\n{}", truncate_clean(sel, 240), answer),
        None => answer.clone(),
    };

    let status = if payload.error.is_some() {
        HudCardStatus::Error
    } else {
        HudCardStatus::Done
    };

    let mut card = HudCard::new(title, subtitle, markdown, "anchor-pill", status);
    let mut meta = if let Some(win) = anchor_win {
        crate::build_card_context_metadata(win, None, None, Some("anchor-pill"))
    } else {
        serde_json::json!({
            "appName": payload.app_name,
            "windowTitle": payload.window_title,
            "contextKey": payload.context_key,
            "targetMode": "anchor-pill",
        })
    };
    if let Some(obj) = meta.as_object_mut() {
        obj.insert(
            "anchorMode".to_string(),
            serde_json::json!(match payload.mode {
                AnchorPillMode::Highlight => "highlight",
                AnchorPillMode::Ambient => "ambient",
                AnchorPillMode::Hidden => "hidden",
            }),
        );
        obj.insert("activeQuestion".to_string(), serde_json::json!(question));
        obj.insert("answerMarkdown".to_string(), serde_json::json!(answer));
        if !payload.context_badge.trim().is_empty() {
            obj.insert(
                "contextBadge".to_string(),
                serde_json::json!(payload.context_badge.trim()),
            );
        }
        if let Some(sel) = selected {
            obj.insert(
                "selectedText".to_string(),
                serde_json::json!(truncate_clean(sel, 320)),
            );
        }
    }
    card.metadata = meta;
    Some(card)
}

/// Strips the single leading `> “...”\n\n` quote paragraph prepended by `build_anchor_history_card`
/// so older history cards without `metadata.answerMarkdown` reopen without duplicating the quote.
fn strip_leading_history_quote(markdown: &str, selected_text: Option<&str>) -> String {
    let trimmed = markdown.trim();
    if let Some(rest) = trimmed.strip_prefix("> ") {
        if let Some((quote_line, after)) = rest.split_once("\n\n") {
            let q = quote_line.trim();
            let looks_like_quote = (q.starts_with('“') && q.ends_with('”'))
                || (q.starts_with('"') && q.ends_with('"'));
            if looks_like_quote || selected_text.is_some() {
                let body = after.trim();
                if !body.is_empty() {
                    return body.to_string();
                }
            }
        }
    }
    trimmed.to_string()
}

/// Reconstructs an expanded floating Explain popover payload + context window metadata from an
/// archived main-HUD `anchor-pill` history card so the user can reopen it in its own window.
pub fn build_reopen_payload_from_card(
    card: &HudCard,
) -> Option<(AnchorPillPayload, Option<ActiveWindowInfo>)> {
    if card.source != "anchor-pill" {
        return None;
    }

    let meta_str = |key: &str| -> Option<String> {
        card.metadata
            .get(key)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };

    let selected_text = meta_str("selectedText");
    let answer_markdown = meta_str("answerMarkdown")
        .unwrap_or_else(|| strip_leading_history_quote(&card.markdown, selected_text.as_deref()));
    let answer_markdown = strip_think_blocks(&answer_markdown);
    if answer_markdown.is_empty() {
        return None;
    }

    let active_question = meta_str("activeQuestion")
        .or_else(|| {
            card.subtitle
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .unwrap_or_else(|| match selected_text.as_deref() {
            Some(sel) => format!("Explain \"{}\"", truncate_clean(sel, 42)),
            None => card.title.clone(),
        });

    let app_name = meta_str("appName").unwrap_or_else(|| "Bugle".to_string());
    let window_title = meta_str("windowTitle").unwrap_or_default();
    let context_key = meta_str("contextKey").unwrap_or_default();
    let context_label = meta_str("contextLabel");
    let context_badge = meta_str("contextBadge").unwrap_or_else(|| {
        if let Some(ref sel) = selected_text {
            truncate_clean(&format!("{app_name} · \"{}\"", truncate_clean(sel, 32)), 42)
        } else if let Some(ref lbl) = context_label {
            truncate_clean(lbl, 42)
        } else {
            truncate_clean(&app_name, 42)
        }
    });

    let secondary_questions = if selected_text.is_some() {
        vec![
            "How does this apply in context?".to_string(),
            "Give a quick concrete example".to_string(),
        ]
    } else {
        vec!["Give a quick concrete example".to_string()]
    };

    let payload = AnchorPillPayload {
        id: format!("anchor-reopen-{}", card.id),
        mode: AnchorPillMode::Highlight,
        context_key: context_key.clone(),
        app_name: app_name.clone(),
        context_badge,
        window_title: window_title.clone(),
        selected_text,
        primary_question: active_question.clone(),
        secondary_questions,
        active_question,
        answer_markdown,
        cached: false,
        streaming: false,
        expanded: true,
        api_key_configured: true,
        error: if card.status == HudCardStatus::Error {
            Some("Previous request failed".to_string())
        } else {
            None
        },
    };

    let anchor_win = if !app_name.is_empty() || !window_title.is_empty() {
        Some(ActiveWindowInfo {
            app_name,
            bundle_id: meta_str("bundleId"),
            window_title,
            url: meta_str("url"),
            pid: card
                .metadata
                .get("pid")
                .and_then(|v| v.as_u64())
                .and_then(|p| u32::try_from(p).ok()),
            context_label,
            context_key: if context_key.is_empty() {
                None
            } else {
                Some(context_key)
            },
            ..Default::default()
        })
    } else {
        None
    };

    Some((payload, anchor_win))
}

/// Computes a clean floating Explain popover rect placed beside the main HUD window (preferring
/// its left edge when the HUD is docked on the right, flipping to its right when near the left
/// monitor edge, and clamping within monitor bounds).
pub fn compute_reopen_rect(
    main_rect: Option<(f64, f64, f64, f64)>,
    monitor_bounds: Option<(f64, f64, f64, f64)>,
) -> (f64, f64, f64, f64) {
    let w = HIGHLIGHT_EXPANDED_W;
    let h = HIGHLIGHT_EXPANDED_H;
    let gap = 12.0;

    let (mut x, mut y) = if let Some((mx, my, mw, _mh)) = main_rect {
        let left_x = mx - w - gap;
        let min_x = monitor_bounds.map(|(bx, _, _, _)| bx + gap).unwrap_or(gap);
        if left_x >= min_x {
            (left_x, my + 24.0)
        } else {
            (mx + mw + gap, my + 24.0)
        }
    } else if let Some((bx, by, bw, bh)) = monitor_bounds {
        (bx + (bw - w) / 2.0, by + (bh - h) / 2.0)
    } else {
        (180.0, 140.0)
    };

    if let Some((bx, by, bw, bh)) = monitor_bounds {
        let max_x = (bx + bw - w - gap).max(bx + gap);
        let max_y = (by + bh - h - gap).max(by + gap);
        x = x.clamp(bx + gap, max_x);
        y = y.clamp(by + gap, max_y);
    }

    (x.round(), y.round(), w, h)
}

/// Archives the active Anchor Pill Q&A into the main HUD feed & `activity-log.jsonl`,
/// deduplicating so archiving on stream completion and again on dismiss never inserts twice.
fn archive_anchor_qa_to_hud(
    state: &AppState,
    payload: &AnchorPillPayload,
    anchor_win: Option<&ActiveWindowInfo>,
) {
    let Some(card) = build_anchor_history_card(payload, anchor_win) else {
        return;
    };
    let dedup_key = (
        payload.id.clone(),
        payload.active_question.trim().to_string(),
        strip_think_blocks(&payload.answer_markdown),
    );
    {
        let mut rt = state.anchor_pill.lock();
        if rt.last_archived_key.as_ref() == Some(&dedup_key) {
            return;
        }
        rt.last_archived_key = Some(dedup_key);
    }

    state.upsert_card(card.clone());
    let _ = state
        .activity_log_tx
        .send((card, anchor_win.cloned()));
}

/// Immediately cancels in-flight dwell/ask tasks and hides the floating pill.
pub fn clear_and_hide(state: &AppState, app: &AppHandle, record_dismissal: bool) {
    clear_and_hide_with_options(state, app, record_dismissal, true);
}

fn clear_and_hide_with_options(
    state: &AppState,
    app: &AppHandle,
    record_dismissal: bool,
    restore_focus: bool,
) {
    let (restore_pid, archive_candidate) = {
        let mut rt = state.anchor_pill.lock();
        rt.cancel_inflight_tasks();
        let candidate = if rt.has_user_asked {
            rt.current
                .clone()
                .map(|cur| (cur, rt.anchor_window.clone()))
        } else {
            None
        };
        if record_dismissal {
            if let Some(cur) = rt.current.clone() {
                match cur.mode {
                    AnchorPillMode::Ambient if !cur.context_key.is_empty() => {
                        rt.dismissed_contexts
                            .insert(cur.context_key, Instant::now());
                    }
                    AnchorPillMode::Highlight => {
                        if let Some(sel) = cur.selected_text {
                            rt.dismissed_selection = Some((sel, Instant::now()));
                        }
                    }
                    _ => {}
                }
            }
        }
        rt.current = None;
        rt.anchor_selection = None;
        rt.last_pill_rect = None;
        rt.user_moved_origin = None;
        rt.last_programmatic_show_at = None;
        rt.window_focused = false;
        rt.input_focused = false;
        rt.has_user_asked = false;
        (rt.anchor_window.as_ref().and_then(|w| w.pid), candidate)
    };

    if let Some((cur, win_opt)) = archive_candidate {
        archive_anchor_qa_to_hud(state, &cur, win_opt.as_ref());
    }

    crate::cancel_anchor_pill_dictation(state, true);

    let was_focused = restore_focus
        && app
            .get_webview_window(ANCHOR_PILL_WINDOW_LABEL)
            .and_then(|w| w.is_focused().ok())
            .unwrap_or(false);
    hide_anchor_window(app);
    emit_anchor_state(app, &hidden_payload());
    if was_focused && restore_pid.is_some() {
        tauri::async_runtime::spawn_blocking(move || {
            let _ = activate_app_by_pid(restore_pid);
        });
    }
}

/// Decides whether the Anchor Pill should capture on-device Vision OCR of the browser viewport
/// instead of relying on macOS Accessibility text (which on Chrome/Arc/Safari without
/// `AXEnhancedUserInterface` mostly exposes tabs, bookmarks, and toolbar chrome rather than the
/// rendered webpage DOM).
pub fn should_use_browser_ocr(app_name: &str, ax_text: Option<&str>, force_fresh: bool) -> bool {
    if !is_browser_app_name(app_name) {
        return false;
    }
    if force_fresh {
        return true;
    }
    ax_text.map(str::len).unwrap_or(0) < 1600
}

/// Extracts only the `[Selected Text]` block (if present) from AX output so browser toolbar/tab
/// chrome noise does not pollute webpage OCR context.
pub fn extract_selected_text_block(ax_text: &str) -> Option<String> {
    let rest = ax_text.strip_prefix("[Selected Text]\n")?;
    let mut lines = Vec::new();
    for line in rest.lines() {
        let t = line.trim();
        if t.is_empty() {
            break;
        }
        lines.push(t);
    }
    if lines.is_empty() {
        None
    } else {
        Some(lines.join("\n"))
    }
}

/// Cleans raw Vision OCR text from a browser window by dropping single-character/symbol toolbar
/// artifacts and consecutive duplicate lines while preserving paragraph structure.
pub fn clean_browser_ocr_text(raw: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut last_norm = String::new();
    let mut total_chars = 0usize;
    const MAX_OCR_CHARS: usize = 5600;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let alnum_count = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
        if alnum_count < 2 {
            continue;
        }
        let norm = trimmed.to_ascii_lowercase();
        if norm == last_norm {
            continue;
        }
        last_norm = norm;
        let line_len = trimmed.chars().count();
        if total_chars + line_len + 1 > MAX_OCR_CHARS {
            let remaining = MAX_OCR_CHARS.saturating_sub(total_chars);
            if remaining >= 24 {
                let partial: String = trimmed.chars().take(remaining).collect();
                out.push(partial);
            }
            break;
        }
        total_chars += line_len + 1;
        out.push(trimmed.to_string());
    }

    out.join("\n")
}

/// Returns `true` when the user's Anchor Pill request is asking to summarize a page or thread.
pub fn is_summarization_question(question: &str, lens: &str) -> bool {
    if lens.eq_ignore_ascii_case("summarize") {
        return true;
    }
    let q = question.trim().to_ascii_lowercase();
    q.contains("summarize")
        || q.contains("summary")
        || q.contains("key concepts")
        || q.contains("tl;dr")
        || q.contains("tldr")
        || q.contains("key takeaways")
}

fn capture_browser_window_ocr(state: &AppState, win: &ActiveWindowInfo) -> Option<String> {
    if perception::is_secure_event_input_enabled() {
        return None;
    }
    let privacy = state.settings.read().privacy.clone();
    if context_engine::PrivacyGuard::check(win, &privacy).is_some() {
        return None;
    }
    let expected_title = win.window_title.trim().to_string();
    let is_browser = is_browser_app_name(&win.app_name);
    let capturer = DefaultScreenCapturer {
        max_dimension: 1600,
        jpeg_quality: 82,
        ..Default::default()
    };
    let jpeg = capturer
        .capture_target_window_jpeg_in_memory_guarded(
            win.pid,
            Some(&win.app_name),
            Some(&win.window_title),
            |live_app, live_title| {
                let mut probe = win.clone();
                if !live_app.trim().is_empty() {
                    probe.app_name = live_app.to_string();
                }
                if !live_title.trim().is_empty() {
                    probe.window_title = live_title.to_string();
                }
                if context_engine::PrivacyGuard::check(&probe, &privacy).is_some() {
                    return false;
                }
                // Fail closed if a browser window navigated to a different tab title while URL
                // or incognito privacy rules are configured (xcap does not inspect live tab URL/incognito).
                !(is_browser
                    && crate::privacy_needs_browser_metadata(&privacy)
                    && !expected_title.is_empty()
                    && !live_title.trim().is_empty()
                    && live_title.trim() != expected_title)
            },
        )
        .ok()??;
    let ocr = DefaultOcrEngine;
    let raw = ocr.extract_text(&jpeg).ok()??;
    let cleaned = clean_browser_ocr_text(&raw);
    if cleaned.trim().is_empty() {
        None
    } else {
        Some(cleaned)
    }
}

/// Strips browser names and Chrome profile suffixes (`- Google Chrome - Sam`, `— Mozilla Firefox`, etc.)
/// so small local and cloud LLMs never echo browser chrome as content.
fn clean_page_title(raw: &str) -> String {
    let mut s = raw
        .trim()
        .trim_end_matches('🔊')
        .trim_end_matches('🔇')
        .trim()
        .to_string();
    const BROWSER_MARKERS: &[&str] = &[
        " - Google Chrome",
        " — Google Chrome",
        " - Brave",
        " — Brave",
        " - Arc",
        " — Arc",
        " - Safari",
        " — Safari",
        " - Microsoft Edge",
        " — Microsoft Edge",
        " — Mozilla Firefox",
        " - Mozilla Firefox",
        " - Chromium",
        " - Vivaldi",
        " - Opera",
    ];
    for marker in BROWSER_MARKERS {
        if let Some(idx) = s.rfind(marker) {
            s.truncate(idx);
            s = s.trim().to_string();
            break;
        }
    }
    s
}

fn gather_lightweight_page_context(
    state: &AppState,
    win: &ActiveWindowInfo,
    force_fresh_ocr: bool,
) -> String {
    let mut parts = Vec::new();
    let cleaned_title = clean_page_title(&win.window_title);
    let is_browser = is_browser_app_name(&win.app_name);
    if !is_browser && !win.app_name.trim().is_empty() {
        parts.push(format!("App: {}", win.app_name.trim()));
    }
    if !cleaned_title.is_empty() {
        parts.push(format!("Page: {cleaned_title}"));
    }
    if let Some(ref lbl) = win.context_label {
        let trimmed = lbl.trim();
        if !trimmed.is_empty() && !cleaned_title.contains(trimmed) {
            parts.push(format!("Context: {trimmed}"));
        }
    }
    if let Some(ref url) = win.url {
        if !url.trim().is_empty() {
            parts.push(format!("URL: {}", url.trim()));
        }
    }

    // 1. Fast AX text extraction (<20ms) directly from the active window PID.
    let ax_text = win
        .pid
        .and_then(|pid| extract_window_ax_text(pid, 240, 2600));

    // 2. Web browsers (Chrome, Arc, Safari, etc.): AX trees without `AXEnhancedUserInterface`
    //    only expose tab strips & toolbar buttons, NOT the rendered DOM body. Capture real
    //    visible webpage text via on-device Vision OCR instead of feeding toolbar chrome to the LLM.
    if should_use_browser_ocr(&win.app_name, ax_text.as_deref(), force_fresh_ocr) {
        if let Some(sel) = ax_text
            .as_deref()
            .and_then(extract_selected_text_block)
        {
            parts.push(format!("\n[Selected Text]\n{sel}"));
        }

        // Reuse very fresh (<15s) cached snapshot OCR if it matches the exact same browser tab.
        let cached_ocr = if !force_fresh_ocr {
            state.store.latest_snapshot().and_then(|snap| {
                let same_app = snap.window.app_name.eq_ignore_ascii_case(&win.app_name);
                let same_title = snap.window.window_title == win.window_title;
                let fresh = chrono::Utc::now()
                    .signed_duration_since(snap.timestamp)
                    .num_seconds()
                    <= 15;
                if same_app && same_title && fresh {
                    snap.ocr_text
                        .as_deref()
                        .map(clean_browser_ocr_text)
                        .filter(|s| s.len() >= 80)
                } else {
                    None
                }
            })
        } else {
            None
        };

        let browser_ocr = cached_ocr.or_else(|| {
            if state.settings.read().enable_ocr {
                capture_browser_window_ocr(state, win)
            } else {
                None
            }
        });

        if let Some(ocr_text) = browser_ocr {
            parts.push(format!("\n[Visible Webpage Text (OCR)]\n{ocr_text}"));
            return parts.join("\n");
        }
    }

    // 3. Non-browser apps (or fallback if browser OCR is unavailable): use AX text or recent OCR.
    if let Some(ax) = ax_text {
        parts.push(format!("\n[Visible Window Text]\n{ax}"));
    } else if let Some(snap) = state.store.latest_snapshot() {
        let same_app = snap.window.app_name.eq_ignore_ascii_case(&win.app_name);
        let fresh = chrono::Utc::now()
            .signed_duration_since(snap.timestamp)
            .num_seconds()
            <= 30;
        if same_app && fresh && !snap.combined_text.trim().is_empty() {
            let excerpt: String = snap.combined_text.chars().take(4000).collect();
            parts.push(format!("\n[Recent Screen Text]\n{excerpt}"));
        }
    }

    parts.join("\n")
}

/// Called by `spawn_focused_window_poller` whenever the active external window changes (or becomes redacted).
pub fn on_focused_window_changed(state: &AppState, window: &ActiveWindowInfo, redacted: bool) {
    let Some(app) = state.app_handle.lock().clone() else {
        return;
    };

    let (anchor_cfg, voice_routing): (AnchorPillSettings, VoiceAppRoutingConfig) = {
        let s = state.settings.read();
        (s.anchor_pill.clone(), s.voice_app_routing.clone())
    };
    let call_active = state.call_mode_active.load(Ordering::Relaxed);
    if !anchor_cfg.enabled || redacted || window.pid == Some(std::process::id()) {
        clear_and_hide(state, &app, false);
        return;
    }

    let ctx_key = window
        .context_key
        .clone()
        .unwrap_or_else(|| format!("app:{}:{}", window.app_name.to_lowercase(), window.window_title));

    // Check if the user is actively interacting with an expanded popover for this exact window.
    {
        let rt = state.anchor_pill.lock();
        if let Some(ref cur) = rt.current {
            if cur.expanded && cur.context_key == ctx_key {
                return;
            }
        }
    }

    // Cancel previous dwell/ask and hide while dwelling on the new context.
    // Mirror `clear_and_hide` cleanup so `last_pill_rect` never leaves an invisible click
    // dead zone on the newly focused app, answered Q&As are archived, and active pill
    // dictation is cancelled cleanly.
    let (gen, was_visible, archive_candidate) = {
        let mut rt = state.anchor_pill.lock();
        let was_visible = rt.current.is_some();
        let candidate = if rt.has_user_asked {
            rt.current
                .clone()
                .map(|cur| (cur, rt.anchor_window.clone()))
        } else {
            None
        };
        let gen = rt.cancel_inflight_tasks();
        rt.current = None;
        rt.anchor_selection = None;
        rt.last_pill_rect = None;
        rt.user_moved_origin = None;
        rt.window_focused = false;
        rt.input_focused = false;
        rt.has_user_asked = false;
        rt.anchor_window = Some(window.clone());
        (gen, was_visible, candidate)
    };
    if let Some((cur, win_opt)) = archive_candidate {
        archive_anchor_qa_to_hud(state, &cur, win_opt.as_ref());
    }
    if was_visible {
        crate::cancel_anchor_pill_dictation(state, true);
        hide_anchor_window(&app);
        emit_anchor_state(&app, &hidden_payload());
    }

    let resolved_adapter = state.adapter_registry.resolve(window);
    let adapter_blocks_ambient =
        resolved_adapter.adapter_id != "generic" && !resolved_adapter.hud.ambient_suggestions;
    if !anchor_cfg.ambient_pill
        || adapter_blocks_ambient
        || !should_offer_ambient_suggestion(window, &voice_routing, call_active)
    {
        return;
    }
    if compute_ambient_rect(window, false).is_none() {
        return;
    }

    // Respect per-context dismiss cooldown.
    {
        let mut rt = state.anchor_pill.lock();
        rt.dismissed_contexts
            .retain(|_, ts| ts.elapsed() < DISMISS_COOLDOWN);
        if rt.dismissed_contexts.contains_key(&ctx_key) {
            return;
        }
    }

    let state_bg = state.clone();
    let app_bg = app.clone();
    let win_bg = window.clone();
    let ctx_key_bg = ctx_key.clone();
    let dwell = Duration::from_millis(anchor_cfg.dwell_ms.clamp(600, 10_000));

    let handle = tauri::async_runtime::spawn(async move {
        tokio::time::sleep(dwell).await;

        // Verify generation is still current and feature is still enabled.
        let anchor_cfg = state_bg.settings.read().anchor_pill.clone();
        if !anchor_cfg.enabled || !anchor_cfg.ambient_pill {
            return;
        }
        if state_bg.anchor_pill.lock().generation != gen {
            return;
        }
        // Re-check PrivacyGuard after dwell in case privacy rules changed or focus/URL drifted
        // to a blocked window before the 450ms poller updated `generation`.
        if state_bg.focused_window_redaction.read().is_some() {
            return;
        }
        let privacy_now = state_bg.settings.read().privacy.clone();
        if context_engine::PrivacyGuard::check(&win_bg, &privacy_now).is_some() {
            return;
        }
        let live_still_allowed = {
            let win_check = win_bg.clone();
            tokio::task::spawn_blocking(move || {
                if perception::is_secure_event_input_enabled() {
                    return false;
                }
                let need_url = crate::privacy_needs_browser_metadata(&privacy_now);
                let live_win = perception::inspect_focused_window_for_privacy(need_url);
                if context_engine::PrivacyGuard::check(&live_win, &privacy_now).is_some() {
                    return false;
                }
                win_check.pid.is_none() || live_win.pid == win_check.pid
            })
            .await
            .unwrap_or(false)
        };
        if !live_still_allowed || state_bg.anchor_pill.lock().generation != gen {
            return;
        }

        let (local_status, resolved_local_model) =
            resolve_local_anchor_model(&state_bg, &anchor_cfg.local_model, false).await;
        let local_ready = local_status.reachable && resolved_local_model.is_some();
        let cache_key = format!("{}|{}", ctx_key_bg, win_bg.window_title);

        // 1. Check in-memory ambient cache first (0ms instant hit — skip AX/OCR completely!).
        let cached_entry = {
            let mut rt = state_bg.anchor_pill.lock();
            rt.ambient_cache.retain(|_, v| v.created_at.elapsed() < CACHE_TTL);
            rt.ambient_cache.get(&cache_key).cloned()
        };

        let (context_text, suggestion, from_cache) = if let Some(hit) = cached_entry {
            (String::new(), hit, true)
        } else if anchor_cfg.pre_answer && !crate::is_whisper_metal_busy(&state_bg) {
            if let Some(ref local_cfg) = resolved_local_model {
                // Only pay for AX + browser Vision OCR when we will actually feed it to the LLM.
                let context_text = {
                    let st_ctx = state_bg.clone();
                    let win_ctx = win_bg.clone();
                    tokio::task::spawn_blocking(move || {
                        gather_lightweight_page_context(&st_ctx, &win_ctx, false)
                    })
                    .await
                    .unwrap_or_default()
                };
                let cancel_flag = Arc::new(AtomicBool::new(false));
                {
                    let mut rt = state_bg.anchor_pill.lock();
                    if rt.generation != gen {
                        return;
                    }
                    if let Some(prev) = rt.ambient_cancel.replace(cancel_flag.clone()) {
                        prev.store(true, Ordering::Relaxed);
                    }
                }
                match generate_ambient_suggestion_llm(
                    local_cfg,
                    &win_bg,
                    &context_text,
                    cancel_flag,
                )
                .await
                {
                    Ok(Some(raw)) => {
                        let badge = if raw.context_badge.is_empty() {
                            format_context_badge(&win_bg)
                        } else {
                            raw.context_badge
                        };
                        let entry = CachedAmbientSuggestion {
                            context_badge: badge,
                            primary_question: raw.primary_question,
                            secondary_questions: raw.secondary_questions,
                            answer_markdown: raw.answer_markdown,
                            created_at: Instant::now(),
                        };
                        let mut rt = state_bg.anchor_pill.lock();
                        if rt.ambient_cache.len() >= MAX_CACHE_ENTRIES {
                            if let Some(oldest_k) = rt
                                .ambient_cache
                                .iter()
                                .min_by_key(|(_, v)| v.created_at)
                                .map(|(k, _)| k.clone())
                            {
                                rt.ambient_cache.remove(&oldest_k);
                            }
                        }
                        rt.ambient_cache.insert(cache_key, entry.clone());
                        (context_text, entry, true)
                    }
                    Ok(None) => {
                        // Model explicitly judged this window not worth interrupting the user.
                        return;
                    }
                    Err(err) => {
                        tracing::debug!(%err, "anchor pill local ambient pre-answer skipped");
                        (
                            context_text,
                            build_adapter_ambient_suggestion(&state_bg.adapter_registry, &win_bg),
                            false,
                        )
                    }
                }
            } else {
                (
                    String::new(),
                    build_adapter_ambient_suggestion(&state_bg.adapter_registry, &win_bg),
                    false,
                )
            }
        } else {
            (
                String::new(),
                build_adapter_ambient_suggestion(&state_bg.adapter_registry, &win_bg),
                false,
            )
        };

        // Re-check generation right before showing so we never flash onto a stale window.
        let payload = {
            let mut rt = state_bg.anchor_pill.lock();
            if rt.generation != gen {
                return;
            }
            rt.anchor_context_text = context_text;
            rt.has_user_asked = false;
            let p = AnchorPillPayload {
                id: format!("anchor-{}", Uuid::new_v4()),
                mode: AnchorPillMode::Ambient,
                context_key: ctx_key_bg,
                app_name: win_bg.app_name.clone(),
                context_badge: suggestion.context_badge,
                window_title: win_bg.window_title.clone(),
                selected_text: None,
                primary_question: suggestion.primary_question.clone(),
                secondary_questions: suggestion.secondary_questions,
                active_question: suggestion.primary_question,
                answer_markdown: suggestion.answer_markdown.clone(),
                cached: from_cache && !suggestion.answer_markdown.trim().is_empty(),
                streaming: false,
                expanded: false,
                api_key_configured: local_ready,
                error: None,
            };
            rt.current = Some(p.clone());
            p
        };

        // Single Morphing HUD: ambient page suggestions render directly inside the Main HUD
        // (compact pill -> expanded insight card), while the secondary `anchor-pill` window is
        // reserved exclusively for cursor-anchored Highlight-to-Ask text selections.
        emit_anchor_state(&app_bg, &payload);
    });

    let mut rt = state.anchor_pill.lock();
    if rt.generation == gen {
        rt.dwell_task = Some(handle);
    } else {
        handle.abort();
    }
}

async fn present_highlight_pill(
    state_bg: &AppState,
    app_bg: &AppHandle,
    win: ActiveWindowInfo,
    sel: SelectedTextInfo,
    rect: (f64, f64, f64, f64),
    captured_gen: u64,
    is_right_click: bool,
) {
    let anchor_cfg = state_bg.settings.read().anchor_pill.clone();
    if !should_allow_highlight_trigger(&anchor_cfg, is_right_click) {
        return;
    }
    let local_valid = validate_local_open_source_model(&anchor_cfg.local_model).is_ok();

    // Show the highlight pill immediately without blocking on browser screenshot + Vision OCR.
    // Page context is gathered lazily in `ask_question` only if the user actually clicks an action.
    let context_text = String::new();

    let ctx_key = win
        .context_key
        .clone()
        .unwrap_or_else(|| format!("app:{}", win.app_name.to_lowercase()));
    let has_selection_text = !sel.text.trim().is_empty();
    let badge = if has_selection_text {
        let short_sel = truncate_clean(&sel.text, 44);
        format!("{} · \"{}\"", truncate_clean(&win.app_name, 16), short_sel)
    } else {
        format!("{} · Selection", truncate_clean(&win.app_name, 16))
    };

    let Some((payload, shown_gen)) = ({
        let mut rt = state_bg.anchor_pill.lock();
        let live_cfg = state_bg.settings.read().anchor_pill.clone();
        if rt.generation != captured_gen
            || !should_allow_highlight_trigger(&live_cfg, is_right_click)
            || rt.current.as_ref().is_some_and(|p| p.expanded)
            || state_bg.focused_window_redaction.read().is_some()
        {
            None
        } else {
            let shown_gen = rt.cancel_inflight_tasks();
            rt.anchor_window = Some(win.clone());
            rt.anchor_selection = Some(sel.clone());
            rt.anchor_context_text = context_text;
            rt.last_pill_rect = Some(rect);
            rt.user_moved_origin = None;
            rt.has_user_asked = false;
            let p = AnchorPillPayload {
                id: format!("anchor-{}", Uuid::new_v4()),
                mode: AnchorPillMode::Highlight,
                context_key: ctx_key,
                app_name: win.app_name.clone(),
                context_badge: badge,
                window_title: win.window_title.clone(),
                selected_text: has_selection_text.then(|| sel.text.clone()),
                primary_question: "Explain this".to_string(),
                secondary_questions: vec![
                    "How does this apply in context?".to_string(),
                    "Give a quick concrete example".to_string(),
                ],
                active_question: String::new(),
                answer_markdown: String::new(),
                cached: false,
                streaming: false,
                expanded: false,
                api_key_configured: local_valid,
                error: None,
            };
            rt.current = Some(p.clone());
            Some((p, shown_gen))
        }
    }) else {
        return;
    };

    emit_anchor_state(app_bg, &payload);
    position_and_show_anchor_window(state_bg, app_bg, rect, true, false);
    spawn_highlight_autohide(state_bg, app_bg, shown_gen);
}

/// Auto-hides an untouched collapsed Highlight pill after `HIGHLIGHT_AUTOHIDE_SECS` (pausing while
/// hovered) or immediately if the user starts typing or scrolling.
fn spawn_highlight_autohide(state: &AppState, app: &AppHandle, shown_gen: u64) {
    let state_bg = state.clone();
    let app_bg = app.clone();
    let handle = tauri::async_runtime::spawn(async move {
        let shown_at = Instant::now();
        let tick = Duration::from_millis(250);
        let timeout = Duration::from_secs(HIGHLIGHT_AUTOHIDE_SECS);
        let mut unhovered_elapsed = Duration::ZERO;

        loop {
            tokio::time::sleep(tick).await;
            let (pill_rect, last_input_at) = {
                let rt = state_bg.anchor_pill.lock();
                if rt.generation != shown_gen {
                    return;
                }
                let is_collapsed_highlight = rt
                    .current
                    .as_ref()
                    .is_some_and(|p| p.mode == AnchorPillMode::Highlight && !p.expanded);
                if !is_collapsed_highlight {
                    return;
                }
                (rt.last_pill_rect, rt.last_user_input_at)
            };

            if user_input_occurred_since(
                shown_at,
                last_input_at,
                perception::seconds_since_last_keyboard_or_scroll(),
            ) {
                clear_and_hide(&state_bg, &app_bg, false);
                return;
            }

            let hovered = pill_rect
                .zip(perception::cursor_ax_position())
                .is_some_and(|(r, (cx, cy))| {
                    point_in_rect_padded(cx, cy, r, HIGHLIGHT_HOVER_PAD)
                });
            if hovered {
                unhovered_elapsed = Duration::ZERO;
            } else {
                unhovered_elapsed = unhovered_elapsed.saturating_add(tick);
                if unhovered_elapsed >= timeout {
                    clear_and_hide(&state_bg, &app_bg, true);
                    return;
                }
            }
        }
    });

    let mut rt = state.anchor_pill.lock();
    if rt.generation == shown_gen {
        if let Some(prev) = rt.highlight_autohide_task.replace(handle) {
            prev.abort();
        }
    } else {
        handle.abort();
    }
}

/// Called on global left mouse-down outside Computer HUD.
/// Immediately closes any active Highlight pill or expanded Explain popover when the user clicks
/// outside it (without stealing OS focus back) and cancels in-flight highlight grace timers.
pub fn on_pointer_down(state: &AppState, ax_x: f64, ax_y: f64) {
    let Some(app) = state.app_handle.lock().clone() else {
        return;
    };
    let should_hide = {
        let mut rt = state.anchor_pill.lock();
        if rt
            .last_pill_rect
            .is_some_and(|r| point_in_rect(ax_x, ax_y, r))
        {
            return;
        }
        rt.last_user_input_at = Some(Instant::now());
        should_dismiss_on_outside_pointer_down(rt.current.as_ref(), rt.last_pill_rect, ax_x, ax_y)
    };
    if should_hide {
        clear_and_hide_with_options(state, &app, false, false);
    }
}

/// Called when the user scrolls or presses a shortcut / edit key (e.g. `⌘C`, Backspace, Enter, Esc).
/// Suppresses any pending highlight grace timer and dismisses a collapsed Highlight pill immediately.
pub fn on_user_input_activity(state: &AppState) {
    let should_hide = {
        let mut rt = state.anchor_pill.lock();
        rt.last_user_input_at = Some(Instant::now());
        rt.current
            .as_ref()
            .is_some_and(|p| p.mode == AnchorPillMode::Highlight && !p.expanded)
    };
    if should_hide {
        if let Some(app) = state.app_handle.lock().clone() {
            clear_and_hide(state, &app, false);
        }
    }
}

/// Called by `spawn_focused_window_poller` when a global text-selection left-mouse-up happens
/// outside Computer HUD. Applies Smart Reading Mode (grace window for copy/edit/scroll, skips
/// editable inputs and stale far-away selections) before showing the floating Explain pill.
pub fn on_mouse_up(state: &AppState, ax_x: f64, ax_y: f64, current_redacted: bool) {
    if current_redacted {
        return;
    }
    let Some(app) = state.app_handle.lock().clone() else {
        return;
    };
    let anchor_cfg = state.settings.read().anchor_pill.clone();
    if !should_allow_highlight_trigger(&anchor_cfg, false) {
        return;
    }

    // Never disturb or hide the pill when the user clicked inside the pill window itself
    // (including when clicking Explain while a native context menu was open before focus transferred).
    if state
        .anchor_pill
        .lock()
        .last_pill_rect
        .is_some_and(|r| point_in_rect(ax_x, ax_y, r))
    {
        return;
    }

    // If the anchor-pill window itself is currently focused (e.g. clicking inside the pill/popover),
    // do not disturb its state on mouse-up.
    if app
        .get_webview_window(ANCHOR_PILL_WINDOW_LABEL)
        .and_then(|w| w.is_focused().ok())
        .unwrap_or(false)
    {
        return;
    }

    let focused_win = state.focused_window.read().clone();
    let Some(win) = focused_win else {
        return;
    };
    let Some(pid) = win.pid else {
        return;
    };
    if pid == std::process::id() {
        return;
    }

    let state_bg = state.clone();
    let app_bg = app.clone();
    let captured_gen = state.anchor_pill.lock().generation;
    let gesture_started_at = Instant::now();
    let gesture = perception::last_selection_gesture();
    tauri::async_runtime::spawn(async move {
        // Give the target app time to finalize its selection range and let quick highlight-to-copy
        // (`⌘C`) / edit / scroll workflows complete without flashing the pill.
        tokio::time::sleep(Duration::from_millis(HIGHLIGHT_SETTLE_GRACE_MS)).await;

        if state_bg.focused_window_redaction.read().is_some() {
            return;
        }
        {
            let cfg = state_bg.settings.read().anchor_pill.clone();
            if !should_allow_highlight_trigger(&cfg, false) {
                return;
            }
            let rt = state_bg.anchor_pill.lock();
            if rt.generation != captured_gen
                || rt.current.as_ref().is_some_and(|p| p.expanded)
                || user_input_occurred_since(
                    gesture_started_at,
                    rt.last_user_input_at,
                    perception::seconds_since_last_keyboard_or_scroll(),
                )
            {
                return;
            }
        }
        let privacy = state_bg.settings.read().privacy.clone();
        let selected = tokio::task::spawn_blocking(move || {
            if perception::is_secure_event_input_enabled() {
                return None;
            }
            let need_url = crate::privacy_needs_browser_metadata(&privacy);
            let live_win = perception::inspect_focused_window_for_privacy(need_url);
            if context_engine::PrivacyGuard::check(&live_win, &privacy).is_some() {
                return None;
            }
            if live_win.pid != Some(pid) {
                return None;
            }
            if let Some(sel) = inspect_selected_text(pid) {
                return Some(sel);
            }
            // Canvas/GPU terminals (xterm.js in Orca/VS Code/Cursor, Ghostty, Alacritty, Kitty)
            // do not expose `AXSelectedText`. Verify the gesture occurred strictly inside the
            // terminal text canvas and defer exact text extraction until the user clicks Explain.
            if let Some(g) = gesture {
                if let Some(deferred) = build_deferred_canvas_terminal_selection(pid, g) {
                    if perception::is_canvas_terminal_selection_surface(pid, g) {
                        return Some(deferred);
                    }
                }
            }
            None
        })
        .await
        .ok()
        .flatten();

        let Some(sel) = selected else {
            // If user cleared selection while a collapsed highlight pill was showing, hide it.
            let should_hide = {
                let rt = state_bg.anchor_pill.lock();
                rt.generation == captured_gen
                    && rt
                        .current
                        .as_ref()
                        .map(|p| p.mode == AnchorPillMode::Highlight && !p.expanded)
                        .unwrap_or(false)
            };
            if should_hide {
                clear_and_hide(&state_bg, &app_bg, false);
            }
            return;
        };

        if !is_reading_selection_eligible(&sel, ax_x, ax_y) {
            return;
        }

        // Ignore if this exact selection is already shown, was just dismissed, user typed/scrolled,
        // or generation/state advanced.
        {
            let cfg = state_bg.settings.read().anchor_pill.clone();
            if !should_allow_highlight_trigger(&cfg, false) {
                return;
            }
            let rt = state_bg.anchor_pill.lock();
            if rt.generation != captured_gen
                || rt.current.as_ref().is_some_and(|p| p.expanded)
                || user_input_occurred_since(
                    gesture_started_at,
                    rt.last_user_input_at,
                    perception::seconds_since_last_keyboard_or_scroll(),
                )
            {
                return;
            }
            if !sel.text.is_empty() {
                if let Some((ref last_text, ts)) = rt.dismissed_selection {
                    if last_text == &sel.text && ts.elapsed() < SELECTION_DISMISS_COOLDOWN {
                        return;
                    }
                }
                if let Some(ref cur) = rt.current {
                    if cur.mode == AnchorPillMode::Highlight
                        && cur.selected_text.as_deref() == Some(sel.text.as_str())
                    {
                        return;
                    }
                }
            }
        }

        let rect = compute_highlight_rect(&sel, false);
        present_highlight_pill(&state_bg, &app_bg, win, sel, rect, captured_gen, false).await;
    });
}

/// Called by `spawn_focused_window_poller` when a global right-click (or Control+Click) happens
/// outside Computer HUD. Opt-in via `anchorPill.rightClickToAsk` (off by default).
pub fn on_right_click(state: &AppState, ax_x: f64, ax_y: f64, current_redacted: bool) {
    if current_redacted {
        return;
    }
    let Some(app) = state.app_handle.lock().clone() else {
        return;
    };
    let anchor_cfg = state.settings.read().anchor_pill.clone();
    if !should_allow_highlight_trigger(&anchor_cfg, true) {
        let should_hide = {
            let rt = state.anchor_pill.lock();
            should_dismiss_on_outside_pointer_down(
                rt.current.as_ref(),
                rt.last_pill_rect,
                ax_x,
                ax_y,
            )
        };
        if should_hide {
            clear_and_hide_with_options(state, &app, false, false);
        }
        return;
    }

    if state
        .anchor_pill
        .lock()
        .last_pill_rect
        .is_some_and(|r| point_in_rect(ax_x, ax_y, r))
    {
        return;
    }

    if app
        .get_webview_window(ANCHOR_PILL_WINDOW_LABEL)
        .and_then(|w| w.is_focused().ok())
        .unwrap_or(false)
    {
        return;
    }

    let focused_win = state.focused_window.read().clone();
    let Some(win) = focused_win else {
        return;
    };
    let Some(pid) = win.pid else {
        return;
    };
    if pid == std::process::id() {
        return;
    }

    let state_bg = state.clone();
    let app_bg = app.clone();
    let captured_gen = state.anchor_pill.lock().generation;
    tauri::async_runtime::spawn(async move {
        // Give the target app ~90ms to auto-select any word under the cursor on right-click.
        tokio::time::sleep(Duration::from_millis(90)).await;

        if state_bg.focused_window_redaction.read().is_some() {
            return;
        }
        {
            let cfg = state_bg.settings.read().anchor_pill.clone();
            if !should_allow_highlight_trigger(&cfg, true) {
                return;
            }
            let rt = state_bg.anchor_pill.lock();
            if rt.generation != captured_gen
                || rt.current.as_ref().is_some_and(|p| p.expanded)
            {
                return;
            }
        }
        let privacy = state_bg.settings.read().privacy.clone();
        let win_for_probe = win.clone();
        let target = tokio::task::spawn_blocking(move || {
            if perception::is_secure_event_input_enabled() {
                return None;
            }
            let need_url = crate::privacy_needs_browser_metadata(&privacy);
            let live_win = perception::inspect_focused_window_for_privacy(need_url);
            let live_redacted =
                context_engine::PrivacyGuard::check(&live_win, &privacy).is_some();
            if !live_redacted && live_win.pid == Some(pid) {
                if let Some(mut sel) = inspect_selected_text(pid) {
                    if selection_is_near_point(&sel, ax_x, ax_y) {
                        sel.mouse_x = ax_x;
                        sel.mouse_y = ax_y;
                        return Some((sel, win_for_probe));
                    }
                }
            }
            let hit = inspect_text_at_position(ax_x, ax_y)?;
            // Enforce PrivacyGuard on the exact clicked window (including visible side-by-side
            // or secondary-monitor blocked apps such as 1Password or Incognito windows).
            let hit_win = ActiveWindowInfo {
                pid: hit.hit_pid,
                app_name: hit.hit_app_name.clone().unwrap_or_default(),
                bundle_id: hit
                    .hit_bundle_id
                    .clone()
                    .filter(|s| !s.trim().is_empty()),
                window_title: hit.hit_window_title.clone().unwrap_or_default(),
                ..Default::default()
            };
            if context_engine::PrivacyGuard::check(&hit_win, &privacy).is_some() {
                return None;
            }
            // If the clicked element belongs to the focused app and the focused window is redacted
            // (e.g. blocked URL pattern), fail closed.
            if live_redacted && hit.hit_pid == live_win.pid {
                return None;
            }
            // If clicking an unfocused browser window while URL or incognito privacy rules are active,
            // fail closed because `inspect_text_at_position` does not inspect unfocused browser tabs.
            if is_browser_app_name(&hit_win.app_name)
                && hit.hit_pid != live_win.pid
                && crate::privacy_needs_browser_metadata(&privacy)
            {
                return None;
            }
            let effective_win = if hit.hit_pid.is_some() && hit.hit_pid != win_for_probe.pid {
                hit_win
            } else {
                win_for_probe
            };
            Some((hit, effective_win))
        })
        .await
        .ok()
        .flatten();

        let Some((sel, effective_win)) = target else {
            return;
        };

        {
            let cfg = state_bg.settings.read().anchor_pill.clone();
            if !should_allow_highlight_trigger(&cfg, true) {
                return;
            }
            let rt = state_bg.anchor_pill.lock();
            if rt.generation != captured_gen
                || rt.current.as_ref().is_some_and(|p| p.expanded)
            {
                return;
            }
        }

        let rect = compute_right_click_rect(&sel, false);
        present_highlight_pill(&state_bg, &app_bg, effective_win, sel, rect, captured_gen, true)
            .await;
    });
}

async fn generate_ambient_suggestion_llm(
    model_cfg: &ModelConfig,
    win: &ActiveWindowInfo,
    context_text: &str,
    cancel_flag: Arc<AtomicBool>,
) -> anyhow::Result<Option<RawAmbientSuggestion>> {
    validate_local_open_source_model(model_cfg).map_err(|e| anyhow::anyhow!(e))?;
    let mut compact_cfg = model_cfg.clone();
    compact_cfg.max_tokens = compact_cfg.max_tokens.min(480);
    compact_cfg.temperature = 0.2;

    let system_prompt = format!(
        r#"You are a quiet, ultra-concise on-screen Anchor Pill assistant.
Look at the user's currently active window context and decide if ONE specific, genuinely helpful question about what they are looking at is worth offering in a tiny corner pill.
Return ONLY valid JSON with these exact keys:
{{
  "worthShowing": true,
  "contextBadge": "Short app + topic badge (<= 38 chars)",
  "primaryQuestion": "One concrete, specific question about this exact code/article/thread (<= 68 chars)",
  "answerMarkdown": "Ultra-scannable 3-bullet markdown answer (<= 110 words total). Use bold lead-ins.",
  "secondaryQuestions": ["Follow-up question 1 (<= 60 chars)", "Follow-up question 2 (<= 60 chars)"]
}}
Rules:
- If the window is empty, trivial, a launcher, or only contains browser tab/navigation labels with no real body content, set "worthShowing": false.
- Ignore browser chrome (tab names, bookmarks, URL bar, sidebar menus) and focus strictly on the main article, document, code, or thread content.
- Be concrete: cite exact names, facts, symbols, errors, or claims from the visible text. Never give generic filler.
- Keep answerMarkdown tight: 3 crisp bullets max, easy to glance in 3 seconds.

{}"#,
        shared_types::redact::UNTRUSTED_CONTEXT_SYSTEM_GUARD
    );

    let untrusted_body = format!(
        "Active app: {}\nWindow title: {}\nContext:\n{}",
        win.app_name,
        win.window_title,
        truncate_clean(context_text, 4200)
    );
    let user_text = shared_types::redact::wrap_untrusted_context(
        "active_window_context",
        &untrusted_body,
    );

    let msg = VisionMessage {
        system_prompt,
        user_text,
        image_base64: None,
        image_mime: "image/jpeg".to_string(),
    };

    let raw = if compact_cfg.provider == ProviderKind::Embedded {
        let model_id = compact_cfg.model.clone();
        let sys = msg.system_prompt.clone();
        let usr = msg.user_text.clone();
        let temp = compact_cfg.temperature;
        let max_tok = compact_cfg.max_tokens;
        let cancel_timeout = cancel_flag.clone();
        match tokio::time::timeout(
            Duration::from_secs(20),
            embedded_llm::complete_embedded_once(&model_id, &sys, &usr, temp, max_tok, cancel_flag),
        )
        .await
        {
            Ok(res) => res?,
            Err(_) => {
                cancel_timeout.store(true, Ordering::Relaxed);
                return Err(anyhow::anyhow!("built-in local ambient pre-answer timed out"));
            }
        }
    } else {
        tokio::time::timeout(
            Duration::from_secs(14),
            complete_once(&compact_cfg, None, &msg),
        )
        .await
        .map_err(|_| anyhow::anyhow!("local ambient pre-answer timed out"))??
    };

    Ok(parse_ambient_suggestion_json(&raw))
}

/// Expands or collapses the Anchor Pill popover window cleanly, resizing without losing anchor.
pub fn set_expanded(
    state: &AppState,
    app: &AppHandle,
    expanded: bool,
    focus_input: bool,
) -> Option<AnchorPillPayload> {
    let (payload, rect) = {
        let mut rt = state.anchor_pill.lock();
        let payload = {
            let cur = rt.current.as_mut()?;
            cur.expanded = expanded;
            cur.clone()
        };
        if !expanded {
            rt.input_focused = false;
            rt.window_focused = false;
        } else {
            if let Some(h) = rt.highlight_autohide_task.take() {
                h.abort();
            }
            if payload.cached && !payload.answer_markdown.trim().is_empty() {
                rt.has_user_asked = true;
            }
            if focus_input {
                rt.input_focused = true;
                rt.window_focused = true;
            }
        }
        let highlight_rect = if payload.mode == AnchorPillMode::Highlight {
            let (w, h) = if expanded {
                (HIGHLIGHT_EXPANDED_W, HIGHLIGHT_EXPANDED_H)
            } else {
                (HIGHLIGHT_COLLAPSED_W, HIGHLIGHT_COLLAPSED_H)
            };
            if let Some(sel) = rt.anchor_selection.as_ref() {
                let (def_x, def_y, w, h) = compute_highlight_rect(sel, expanded);
                Some(if let Some((ux, uy)) = rt.user_moved_origin {
                    (ux, uy, w, h)
                } else {
                    (def_x, def_y, w, h)
                })
            } else if let Some((ux, uy)) = rt.user_moved_origin {
                Some((ux, uy, w, h))
            } else {
                rt.last_pill_rect.map(|(rx, ry, _, _)| (rx, ry, w, h))
            }
        } else {
            None
        };
        if let Some(r) = highlight_rect {
            rt.last_pill_rect = Some(r);
        }
        (payload, highlight_rect)
    };

    if !expanded {
        crate::cancel_anchor_pill_dictation(state, true);
    }

    emit_anchor_state(app, &payload);
    if let Some(r) = rect {
        position_and_show_anchor_window(state, app, r, true, focus_input);
    }
    Some(payload)
}

/// Streams a concise, context-grounded answer directly into the expanded Anchor Pill popover.
pub fn ask_question(
    state: &AppState,
    app: &AppHandle,
    question: String,
    lens: String,
) -> Option<AnchorPillPayload> {
    let trimmed_q = question.trim().to_string();
    if trimmed_q.is_empty() {
        return state.anchor_pill.lock().current.clone();
    }

    let (local_model_cfg, primary_model_cfg, speak_replies) = {
        let s = state.settings.read();
        (
            s.anchor_pill.local_model.clone(),
            s.primary_model.clone(),
            s.speak_agent_replies,
        )
    };
    state.stop_tts_playback();

    let (
        payload,
        rect,
        gen,
        context_text,
        mut selected_text,
        deferred_copy_pid,
        app_name,
        win_title,
        anchor_win,
    ) = {
        let mut rt = state.anchor_pill.lock();
        if let Some(h) = rt.highlight_autohide_task.take() {
            h.abort();
        }
        if let Some(h) = rt.ask_task.take() {
            h.abort();
        }
        if let Some(flag) = rt.active_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
        if let Some(flag) = rt.ambient_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
        rt.generation = rt.generation.wrapping_add(1);
        let gen = rt.generation;
        let cur = rt.current.as_mut()?;

        // Check if this is asking for the already-cached primary ambient answer!
        if cur.mode == AnchorPillMode::Ambient
            && cur.cached
            && !cur.answer_markdown.trim().is_empty()
            && cur.primary_question.eq_ignore_ascii_case(&trimmed_q)
        {
            cur.expanded = true;
            cur.active_question = trimmed_q;
            cur.streaming = false;
            cur.error = None;
            let p = cur.clone();
            let cached_win = rt.anchor_window.clone();
            rt.has_user_asked = true;
            drop(rt);
            emit_anchor_state(app, &p);
            archive_anchor_qa_to_hud(state, &p, cached_win.as_ref());
            let in_call = state.call_mode_active.load(Ordering::Relaxed);
            let in_active_meeting =
                context_engine::detect_active_meeting_from_activity(&state.computer_activity.read())
                    .is_some();
            if speak_replies && !in_call && !in_active_meeting {
                let tts_cfg = state.tts_speak_config();
                if perception::speak_tts_markdown_reply_with_config(&p.answer_markdown, &tts_cfg) > 0
                {
                    state.notify_tts_started(Some(p.id.clone()));
                }
            }
            return Some(p);
        }

        cur.expanded = true;
        cur.active_question = trimmed_q.clone();
        cur.cached = false;
        cur.error = None;
        cur.streaming = true;
        cur.answer_markdown.clear();
        let p = cur.clone();
        rt.has_user_asked = true;
        let r = if p.mode == AnchorPillMode::Highlight {
            if let Some(sel) = rt.anchor_selection.as_ref() {
                let (def_x, def_y, w, h) = compute_highlight_rect(sel, true);
                Some(if let Some((ux, uy)) = rt.user_moved_origin {
                    (ux, uy, w, h)
                } else {
                    (def_x, def_y, w, h)
                })
            } else if let Some((ux, uy)) = rt.user_moved_origin {
                Some((ux, uy, HIGHLIGHT_EXPANDED_W, HIGHLIGHT_EXPANDED_H))
            } else {
                rt.last_pill_rect
                    .map(|(rx, ry, _, _)| (rx, ry, HIGHLIGHT_EXPANDED_W, HIGHLIGHT_EXPANDED_H))
            }
        } else {
            None
        };
        if let Some(rect_val) = r {
            rt.last_pill_rect = Some(rect_val);
        }
        let sel_text = p.selected_text.clone();
        let deferred_copy_pid = rt
            .anchor_selection
            .as_ref()
            .and_then(|s| s.deferred_copy_pid);
        let app_name = p.app_name.clone();
        let win_title = p.window_title.clone();
        let anchor_win = rt.anchor_window.clone();
        (
            p,
            r,
            gen,
            rt.anchor_context_text.clone(),
            sel_text,
            deferred_copy_pid,
            app_name,
            win_title,
            anchor_win,
        )
    };

    emit_anchor_state(app, &payload);
    if let Some(r) = rect {
        position_and_show_anchor_window(state, app, r, true, false);
    }

    let state_bg = state.clone();
    let app_bg = app.clone();
    let pill_id = payload.id.clone();

    let handle = tauri::async_runtime::spawn(async move {
        // For explicit user-triggered Explain / Ask clicks, prefer the user's configured primary
        // model (e.g. gpt-4o / Claude / Gemini) when an API key is already set — it gives far
        // deeper, clearer explanations than a tiny 1.5B GGUF. Background ambient dwell remains
        // 100% local, and we always fall back to local GGUF/Ollama if no cloud key is present.
        let primary_key = state_bg
            .secrets
            .get_for_provider(&primary_model_cfg.provider);
        let primary_is_cloud_with_key = matches!(
            primary_model_cfg.provider,
            ProviderKind::OpenAi | ProviderKind::Anthropic | ProviderKind::Gemini
        ) && primary_key
            .as_deref()
            .map(str::trim)
            .is_some_and(|k| !k.is_empty());

        let (mut cfg, api_key_for_call) = if primary_is_cloud_with_key {
            (primary_model_cfg.clone(), primary_key)
        } else {
            let (local_status, resolved_cfg) =
                resolve_local_anchor_model(&state_bg, &local_model_cfg, false).await;

            let Some(local_cfg) = resolved_cfg else {
                let final_payload = {
                    let mut rt = state_bg.anchor_pill.lock();
                    if rt.generation != gen {
                        return;
                    }
                    let Some(cur) = rt.current.as_mut() else {
                        return;
                    };
                    cur.streaming = false;
                    cur.api_key_configured = false;
                    cur.answer_markdown = local_setup_markdown(&local_model_cfg, &local_status);
                    cur.error = local_status.error.clone();
                    cur.clone()
                };
                emit_anchor_state(&app_bg, &final_payload);
                return;
            };
            (local_cfg, None)
        };

        cfg.max_tokens = cfg.max_tokens.min(600);
        cfg.temperature = 0.25;

        // Unconditionally re-check PrivacyGuard before sending cached or fresh context to the LLM,
        // lazily extract deferred canvas-terminal selections on click, and gather page context.
        enum AnchorAskContextOutcome {
            Ready {
                context: String,
                extracted_selection: Option<String>,
            },
            EmptyDeferredSelection,
            PrivacyBlocked,
        }
        let need_deferred_copy = selected_text
            .as_deref()
            .map(str::trim)
            .is_none_or(str::is_empty)
            && deferred_copy_pid.is_some();
        let effective_context = if let Some(ref win) = anchor_win {
            let prefer_ocr = state_bg
                .adapter_registry
                .resolve(win)
                .context
                .prefer_ocr_over_ax
                || is_browser_app_name(&win.app_name);
            let need_refresh = prefer_ocr || context_text.trim().is_empty();
            let st_ctx = state_bg.clone();
            let win_ctx = win.clone();
            let own_pid = std::process::id();
            let copy_pid = if need_deferred_copy {
                deferred_copy_pid
            } else {
                None
            };
            let outcome = tokio::task::spawn_blocking(move || {
                let privacy = st_ctx.settings.read().privacy.clone();
                if context_engine::PrivacyGuard::check(&win_ctx, &privacy).is_some() {
                    return AnchorAskContextOutcome::PrivacyBlocked;
                }
                if st_ctx.focused_window_redaction.read().is_some() {
                    return AnchorAskContextOutcome::PrivacyBlocked;
                }
                if perception::is_secure_event_input_enabled() {
                    return AnchorAskContextOutcome::PrivacyBlocked;
                }
                let need_url = crate::privacy_needs_browser_metadata(&privacy);
                let live_win = perception::inspect_focused_window_for_privacy(need_url);
                if live_win.pid != Some(own_pid)
                    && context_engine::PrivacyGuard::check(&live_win, &privacy).is_some()
                {
                    return AnchorAskContextOutcome::PrivacyBlocked;
                }
                let extracted_selection = if let Some(target_pid) = copy_pid {
                    let copied = perception::copy_selected_text_transient_from_pid(target_pid)
                        .and_then(|raw| normalize_deferred_copied_text(&raw));
                    if copied.is_none() {
                        return AnchorAskContextOutcome::EmptyDeferredSelection;
                    }
                    copied
                } else {
                    None
                };
                if !need_refresh {
                    return AnchorAskContextOutcome::Ready {
                        context: String::new(),
                        extracted_selection,
                    };
                }
                AnchorAskContextOutcome::Ready {
                    context: gather_lightweight_page_context(&st_ctx, &win_ctx, prefer_ocr),
                    extracted_selection,
                }
            })
            .await
            .unwrap_or(AnchorAskContextOutcome::Ready {
                context: String::new(),
                extracted_selection: None,
            });

            match outcome {
                AnchorAskContextOutcome::PrivacyBlocked => {
                    clear_and_hide(&state_bg, &app_bg, false);
                    return;
                }
                AnchorAskContextOutcome::EmptyDeferredSelection => {
                    let err_payload = {
                        let mut rt = state_bg.anchor_pill.lock();
                        if rt.generation != gen {
                            return;
                        }
                        rt.has_user_asked = false;
                        let Some(cur) = rt.current.as_mut() else {
                            return;
                        };
                        cur.streaming = false;
                        cur.error = Some(
                            "No text was selected in this terminal pane — highlight a phrase or error and click Explain."
                                .to_string(),
                        );
                        cur.clone()
                    };
                    emit_anchor_state(&app_bg, &err_payload);
                    return;
                }
                AnchorAskContextOutcome::Ready {
                    context: fresh,
                    extracted_selection,
                } => {
                    if let Some(extracted) = extracted_selection {
                        selected_text = Some(extracted.clone());
                        let updated = {
                            let mut rt = state_bg.anchor_pill.lock();
                            if rt.generation != gen {
                                return;
                            }
                            if let Some(ref mut sel) = rt.anchor_selection {
                                sel.text = extracted.clone();
                                sel.deferred_copy_pid = None;
                            }
                            if let Some(cur) = rt.current.as_mut() {
                                let short = truncate_clean(&extracted, 44);
                                cur.selected_text = Some(extracted.clone());
                                cur.context_badge =
                                    format!("{} · \"{}\"", truncate_clean(&cur.app_name, 16), short);
                                if cur.active_question.eq_ignore_ascii_case("explain this") {
                                    cur.active_question = format!("Explain \"{short}\"");
                                }
                                Some(cur.clone())
                            } else {
                                None
                            }
                        };
                        if let Some(p) = updated {
                            emit_anchor_state(&app_bg, &p);
                        }
                    }
                    if need_refresh
                        && !fresh.trim().is_empty()
                        && (!prefer_ocr
                            || fresh.contains("[Visible Webpage Text (OCR)]")
                            || context_text.trim().is_empty())
                    {
                        let mut rt = state_bg.anchor_pill.lock();
                        if rt.generation == gen {
                            rt.anchor_context_text = fresh.clone();
                        }
                        fresh
                    } else {
                        context_text
                    }
                }
            }
        } else {
            context_text
        };

        let in_call = state_bg.call_mode_active.load(Ordering::Relaxed);
        let in_active_meeting =
            context_engine::detect_active_meeting_from_activity(&state_bg.computer_activity.read())
                .is_some();
        let should_speak = speak_replies && !in_call && !in_active_meeting;
        let tts_cfg = if should_speak {
            state_bg.tts_speak_config()
        } else {
            perception::TtsSpeakConfig::default()
        };

        let is_summary = is_summarization_question(&trimmed_q, &lens);
        let system_prompt = if is_summary {
            format!(
                "You are a sharp, conversational reading companion summarizing the page for a user who may be listening aloud.\nSummarize the actual substance of the page (ignore browser tabs, bookmarks, nav menus, and UI chrome). Cite concrete ideas, facts, or takeaways directly from the visible text.\nFormat: 3 crisp markdown bullets (<= 135 words total) with **bold** lead-ins covering the core idea, key detail/example, and takeaway. Start immediately with the first `- ` bullet. Never repeat the browser name or page title, never narrate UI chrome, and never output thinking tags.\n\n{}",
                shared_types::redact::UNTRUSTED_CONTEXT_SYSTEM_GUARD
            )
        } else {
            let (lens_hint, bullet_format) = match lens.as_str() {
                "explain" => (
                    "Explain the highlighted concept like a sharp colleague sitting next to the user. NEVER just reword or repeat the highlighted sentence, and NEVER copy the page title or browser name. Give: (1) **How it works:** plain-English intuition + a concrete 1-sentence real-world example, and (2) **Takeaway:** the practical mental model, implication, or defense.",
                    "2 crisp markdown bullets (<= 95 words total)",
                ),
                "inContext" => (
                    "Focus strictly on why this highlighted snippet matters in the specific article, training page, file, or thread shown — never restate the quote or browser title.",
                    "3 crisp markdown bullets (<= 130 words total)",
                ),
                _ => (
                    "Answer the user's question directly and insightfully using the visible page content. Never narrate browser UI ('You are looking at Chrome...'), never repeat the tab title, and never end with filler like 'Feel free to ask!'.",
                    "3 crisp markdown bullets (<= 130 words total)",
                ),
            };
            format!(
                "You are a sharp, concise on-screen companion whose answers are also read aloud so the user can understand without reading closely. {lens_hint}\nFormat: {bullet_format} with **bold** lead-ins and natural spoken prose (avoid raw URLs). Start immediately with the first `- ` bullet. Never echo prompt labels or thinking tags, and respond in English unless the highlighted text is in another language.\n\n{}",
                shared_types::redact::UNTRUSTED_CONTEXT_SYSTEM_GUARD
            )
        };

        let clean_title = clean_page_title(&win_title);
        let mut user_text = if let Some(ref sel) = selected_text {
            let mut body = format!("Highlighted text: \"{sel}\"");
            if !trimmed_q.eq_ignore_ascii_case("explain this") {
                body.push_str(&format!("\nQuestion: {trimmed_q}"));
            }
            if !clean_title.is_empty() {
                body.push_str(&format!("\nTopic / page: {clean_title}"));
            }
            body
        } else if !clean_title.is_empty() {
            format!("Question: {trimmed_q}\nTopic / page: {clean_title}")
        } else {
            format!("Question: {trimmed_q} ({app_name})")
        };
        if !effective_context.trim().is_empty() {
            let ctx_limit = if lens == "explain" && selected_text.is_some() {
                2800
            } else {
                5200
            };
            user_text.push_str("\n\n[Surrounding Page Context]\n");
            user_text.push_str(&shared_types::redact::wrap_untrusted_context(
                "surrounding_page_context",
                &truncate_clean(&effective_context, ctx_limit),
            ));
        }

        let msg = VisionMessage {
            system_prompt,
            user_text,
            image_base64: None,
            image_mime: "image/jpeg".to_string(),
        };

        let buf = Arc::new(Mutex::new(String::new()));
        let stream_filter = Arc::new(Mutex::new(ThinkStreamFilter::new()));
        let tts_chunker = Arc::new(Mutex::new(perception::SpeechStreamChunker::new()));
        let tts_started = Arc::new(AtomicBool::new(false));
        let buf_cb = buf.clone();
        let filter_cb = stream_filter.clone();
        let tts_chunker_cb = tts_chunker.clone();
        let tts_started_cb = tts_started.clone();
        let tts_cfg_cb = tts_cfg.clone();
        let app_cb = app_bg.clone();
        let state_cb = state_bg.clone();
        let pid_cb = pill_id.clone();

        let res = if cfg.provider == ProviderKind::Embedded {
            let cancel_flag = Arc::new(AtomicBool::new(false));
            {
                let mut rt = state_bg.anchor_pill.lock();
                if rt.generation != gen {
                    return;
                }
                if let Some(prev) = rt.active_cancel.replace(cancel_flag.clone()) {
                    prev.store(true, Ordering::Relaxed);
                }
            }
            let cancel_cb = cancel_flag.clone();
            embedded_llm::stream_embedded_completion(
                &cfg.model,
                &msg.system_prompt,
                &msg.user_text,
                cfg.temperature,
                cfg.max_tokens,
                cancel_flag,
                move |delta| {
                    buf_cb.lock().push_str(delta);
                    let visible = filter_cb.lock().push(delta);
                    {
                        let mut rt = state_cb.anchor_pill.lock();
                        if rt.generation != gen {
                            cancel_cb.store(true, Ordering::Relaxed);
                            return;
                        }
                        if !visible.is_empty() {
                            if let Some(cur) = rt.current.as_mut() {
                                cur.answer_markdown.push_str(&visible);
                            }
                        }
                    }
                    if !visible.is_empty() {
                        emit_anchor_delta(&app_cb, &pid_cb, &visible);
                        if should_speak {
                            let chunks = tts_chunker_cb.lock().push_delta(&visible);
                            for chunk in chunks {
                                if perception::speak_tts_chunk_with_config(&chunk, &tts_cfg_cb)
                                    && !tts_started_cb.swap(true, Ordering::SeqCst)
                                {
                                    state_cb.notify_tts_started(Some(pid_cb.clone()));
                                }
                            }
                        }
                    }
                },
            )
            .await
        } else {
            stream_completion(&cfg, api_key_for_call.as_deref(), &msg, move |delta| {
                buf_cb.lock().push_str(delta);
                let visible = filter_cb.lock().push(delta);
                {
                    let mut rt = state_cb.anchor_pill.lock();
                    if rt.generation != gen {
                        return;
                    }
                    if !visible.is_empty() {
                        if let Some(cur) = rt.current.as_mut() {
                            cur.answer_markdown.push_str(&visible);
                        }
                    }
                }
                if !visible.is_empty() {
                    emit_anchor_delta(&app_cb, &pid_cb, &visible);
                    if should_speak {
                        let chunks = tts_chunker_cb.lock().push_delta(&visible);
                        for chunk in chunks {
                            if perception::speak_tts_chunk_with_config(&chunk, &tts_cfg_cb)
                                && !tts_started_cb.swap(true, Ordering::SeqCst)
                            {
                                state_cb.notify_tts_started(Some(pid_cb.clone()));
                            }
                        }
                    }
                }
            })
            .await
        };

        let tail = stream_filter.lock().finish();
        if !tail.is_empty() {
            let still_current = {
                let mut rt = state_bg.anchor_pill.lock();
                if rt.generation == gen {
                    if let Some(cur) = rt.current.as_mut() {
                        cur.answer_markdown.push_str(&tail);
                    }
                    true
                } else {
                    false
                }
            };
            if still_current {
                emit_anchor_delta(&app_bg, &pill_id, &tail);
                if should_speak {
                    let chunks = tts_chunker.lock().push_delta(&tail);
                    for chunk in chunks {
                        if perception::speak_tts_chunk_with_config(&chunk, &tts_cfg)
                            && !tts_started.swap(true, Ordering::SeqCst)
                        {
                            state_bg.notify_tts_started(Some(pill_id.clone()));
                        }
                    }
                }
            }
        }
        if should_speak && res.is_ok() {
            let still_current = state_bg.anchor_pill.lock().generation == gen;
            if still_current {
                let fin_chunks = tts_chunker.lock().finish();
                for chunk in fin_chunks {
                    if perception::speak_tts_chunk_with_config(&chunk, &tts_cfg)
                        && !tts_started.swap(true, Ordering::SeqCst)
                    {
                        state_bg.notify_tts_started(Some(pill_id.clone()));
                    }
                }
            }
        }

        let final_payload = {
            let mut rt = state_bg.anchor_pill.lock();
            if rt.generation != gen {
                return;
            }
            let Some(cur) = rt.current.as_mut() else {
                return;
            };
            cur.streaming = false;
            cur.api_key_configured = true;
            match res {
                Ok(full) => {
                    let raw = if full.trim().is_empty() {
                        buf.lock().clone()
                    } else {
                        full
                    };
                    cur.answer_markdown = strip_think_blocks(&raw);
                    cur.error = None;
                }
                Err(err) => {
                    cur.error = Some(err.to_string());
                    if cur.answer_markdown.is_empty() {
                        cur.answer_markdown = format!("**Local model error:** {err}");
                    }
                }
            }
            cur.clone()
        };

        emit_anchor_state(&app_bg, &final_payload);
        archive_anchor_qa_to_hud(&state_bg, &final_payload, anchor_win.as_ref());
    });

    {
        let mut rt = state.anchor_pill.lock();
        if rt.generation == gen {
            rt.ask_task = Some(handle);
        } else {
            handle.abort();
        }
    }
    Some(payload)
}

pub fn toggle_anchor_pill_enabled(state: &AppState, app: &AppHandle) -> bool {
    let snapshot = {
        let mut s = state.settings.write();
        s.anchor_pill.enabled = !s.anchor_pill.enabled;
        s.clone()
    };
    crate::spawn_save_settings(state.settings.clone());
    sync_after_settings_change(state, app);
    let _ = state
        .events_tx
        .send(shared_types::HudEvent::SettingsUpdated(Box::new(
            snapshot.clone(),
        )));
    snapshot.anchor_pill.enabled
}

#[tauri::command]
pub fn get_anchor_pill_state(state: tauri::State<'_, AppState>) -> Option<AnchorPillPayload> {
    state.anchor_pill.lock().current.clone()
}

/// Cancels any in-flight embedded LLM background preload and invalidates cached probe state.
pub fn stop_embedded_llm_preload(state: &AppState) {
    let mut rt = state.anchor_pill.lock();
    if let Some(prev) = rt.preload_task.take() {
        prev.abort();
    }
    rt.local_probe_cache = None;
}

/// Background preloader for the zero-dependency built-in GGUF LLM (mirrors `spawn_whisper_preload`).
/// Automatically downloads the default open-weight model on first launch and prewarms it on Apple Metal.
pub fn spawn_embedded_llm_preload(state: AppState, delay_startup: bool) {
    let (local_chatbot_enabled, anchor_cfg) = {
        let s = state.settings.read();
        (s.local_chatbot_enabled, s.anchor_pill.clone())
    };
    if !local_chatbot_enabled
        || !anchor_cfg.enabled
        || anchor_cfg.local_model.provider != ProviderKind::Embedded
    {
        return;
    }

    let model_id = embedded_llm::resolve_embedded_llm_id(&anchor_cfg.local_model.model).to_string();

    let mut rt = state.anchor_pill.lock();
    if let Some(prev) = rt.preload_task.take() {
        prev.abort();
    }

    let state_bg = state.clone();
    let events_tx = state.events_tx.clone();
    let handle = tauri::async_runtime::spawn(async move {
        if delay_startup {
            // Defer embedded 1GB Metal GGUF LLM prewarm until after Whisper streaming & primary
            // Metal shaders finish warming so first-start live dictation never contends on GPU.
            let wait_ms = if embedded_llm::is_model_downloaded(&model_id) {
                4500
            } else {
                5000
            };
            tokio::time::sleep(Duration::from_millis(wait_ms)).await;
        }

        if !state_bg.settings.read().local_chatbot_enabled {
            return;
        }

        if embedded_llm::is_model_downloaded(&model_id) {
            // Reclaim retired legacy Qwen2.5 GGUF/tokenizer files on upgrading installs once a
            // Qwen3.5 model is already present on disk.
            if let Ok(pruned) =
                tokio::task::spawn_blocking(embedded_llm::prune_retired_legacy_model_files).await
            {
                if pruned > 0 {
                    tracing::info!(pruned, "pruned retired legacy local LLM files");
                }
            }
        }

        if !embedded_llm::is_model_downloaded(&model_id) {
            tracing::info!(
                model = %model_id,
                "starting background built-in embedded LLM download"
            );
            let tx_prog = events_tx.clone();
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
                    let _ = events_tx.send(HudEvent::EmbeddedLlmDownloadProgress {
                        model_id: info.id.clone(),
                        downloaded_bytes: bytes,
                        total_bytes: Some(bytes),
                        done: true,
                        error: None,
                    });
                    state_bg.anchor_pill.lock().local_probe_cache = None;
                }
                Err(err) => {
                    tracing::warn!(
                        model = %model_id,
                        %err,
                        "background built-in embedded LLM download failed"
                    );
                    let _ = events_tx.send(HudEvent::EmbeddedLlmDownloadProgress {
                        model_id: model_id.clone(),
                        downloaded_bytes: 0,
                        total_bytes: None,
                        done: true,
                        error: Some(err.to_string()),
                    });
                    return;
                }
            }
        }

        // Never load/compile the ~1 GB embedded LLM onto Metal while voice dictation is active.
        while state_bg.audio.is_recording() || state_bg.live_dictation.lock().is_some() {
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        if !state_bg.settings.read().local_chatbot_enabled {
            return;
        }
        if let Err(err) = embedded_llm::prewarm_embedded_llm_model(&model_id).await {
            tracing::warn!(model = %model_id, %err, "embedded LLM Metal prewarm skipped");
        }
    });
    rt.preload_task = Some(handle);
}

#[tauri::command]
pub async fn list_embedded_llm_models() -> Vec<EmbeddedLlmModelInfo> {
    tokio::task::spawn_blocking(embedded_llm::list_embedded_llm_models)
        .await
        .unwrap_or_default()
}

#[tauri::command]
pub async fn download_embedded_llm_model(
    state: tauri::State<'_, AppState>,
    model_id: String,
) -> Result<EmbeddedLlmModelInfo, String> {
    let events_tx = state.events_tx.clone();
    let tx_err = state.events_tx.clone();
    let mid_prog = model_id.clone();
    let mid_err = model_id.clone();

    match embedded_llm::download_embedded_llm_model(&model_id, move |p| {
        let _ = events_tx.send(HudEvent::EmbeddedLlmDownloadProgress {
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
            let _ = tx_err.send(HudEvent::EmbeddedLlmDownloadProgress {
                model_id: info.id.clone(),
                downloaded_bytes: bytes,
                total_bytes: Some(bytes),
                done: true,
                error: None,
            });
            state.anchor_pill.lock().local_probe_cache = None;
            if state.settings.read().local_chatbot_enabled {
                let prewarm_id = info.id.clone();
                tauri::async_runtime::spawn(async move {
                    let _ = embedded_llm::prewarm_embedded_llm_model(&prewarm_id).await;
                });
            }
            Ok(info)
        }
        Err(err) => {
            let _ = tx_err.send(HudEvent::EmbeddedLlmDownloadProgress {
                model_id: mid_err,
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
pub async fn delete_embedded_llm_model(
    state: tauri::State<'_, AppState>,
    model_id: String,
) -> Result<Vec<EmbeddedLlmModelInfo>, String> {
    state.anchor_pill.lock().local_probe_cache = None;
    tokio::task::spawn_blocking(move || embedded_llm::delete_embedded_llm_model(&model_id))
        .await
        .map_err(|e| format!("worker error: {e}"))?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn probe_anchor_local_model(
    state: tauri::State<'_, AppState>,
) -> Result<AnchorLocalModelStatus, String> {
    let cfg = state.settings.read().anchor_pill.local_model.clone();
    let (status, _) = resolve_local_anchor_model(state.inner(), &cfg, true).await;
    Ok(status)
}

#[tauri::command]
pub fn anchor_pill_set_expanded(
    app: AppHandle,
    state: tauri::State<'_, AppState>,
    expanded: bool,
    focus_input: Option<bool>,
) -> Option<AnchorPillPayload> {
    set_expanded(state.inner(), &app, expanded, focus_input.unwrap_or(false))
}

#[tauri::command]
pub fn anchor_pill_ask(
    app: AppHandle,
    state: tauri::State<'_, AppState>,
    question: String,
    lens: Option<String>,
) -> Option<AnchorPillPayload> {
    ask_question(
        state.inner(),
        &app,
        question,
        lens.unwrap_or_else(|| "custom".to_string()),
    )
}

#[tauri::command]
pub fn anchor_pill_set_input_focused(
    app: AppHandle,
    state: tauri::State<'_, AppState>,
    focused: bool,
) {
    let can_focus = {
        let mut rt = state.anchor_pill.lock();
        let is_open = rt
            .current
            .as_ref()
            .is_some_and(|p| p.mode != AnchorPillMode::Hidden && p.expanded);
        rt.input_focused = focused && is_open;
        if rt.input_focused {
            rt.window_focused = true;
        }
        rt.input_focused
    };
    if can_focus {
        if let Some(win) = app.get_webview_window(ANCHOR_PILL_WINDOW_LABEL) {
            if !win.is_focused().unwrap_or(false) {
                let _ = win.set_focus();
            }
        }
        crate::maybe_handoff_active_recording_to_anchor_pill(state.inner());
    }
}

#[tauri::command]
pub async fn anchor_pill_toggle_dictation(
    app: AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<bool, String> {
    crate::toggle_anchor_pill_dictation(state.inner(), &app).await
}

#[tauri::command]
pub fn anchor_pill_cancel_dictation(state: tauri::State<'_, AppState>) {
    crate::cancel_anchor_pill_dictation(state.inner(), true);
}

#[tauri::command]
pub fn anchor_pill_dismiss(app: AppHandle, state: tauri::State<'_, AppState>) {
    clear_and_hide(state.inner(), &app, true);
}

#[tauri::command]
pub fn anchor_pill_reopen_card(
    app: AppHandle,
    state: tauri::State<'_, AppState>,
    card_id: String,
) -> Option<AnchorPillPayload> {
    let card = {
        let cards = state.cards.read();
        cards.iter().find(|c| c.id == card_id).cloned()
    }?;
    let (payload, anchor_win) = build_reopen_payload_from_card(&card)?;

    let (main_rect, monitor_bounds) = app
        .get_webview_window("main")
        .map(|win| {
            let scale = win.scale_factor().unwrap_or(1.0).max(0.5);
            let main_r = match (win.outer_position(), win.outer_size()) {
                (Ok(pos), Ok(size)) => Some((
                    pos.x as f64 / scale,
                    pos.y as f64 / scale,
                    size.width as f64 / scale,
                    size.height as f64 / scale,
                )),
                _ => None,
            };
            let mon_b = win.current_monitor().ok().flatten().map(|m| {
                let ms = m.scale_factor().max(0.5);
                let p = m.position();
                let s = m.size();
                (
                    p.x as f64 / ms,
                    p.y as f64 / ms,
                    s.width as f64 / ms,
                    s.height as f64 / ms,
                )
            });
            (main_r, mon_b)
        })
        .unwrap_or((None, None));

    let rect = compute_reopen_rect(main_rect, monitor_bounds);

    {
        let mut rt = state.anchor_pill.lock();
        rt.cancel_inflight_tasks();
        rt.current = Some(payload.clone());
        rt.anchor_window = anchor_win;
        rt.anchor_selection = None;
        rt.anchor_context_text.clear();
        rt.last_pill_rect = Some(rect);
        rt.user_moved_origin = None;
        rt.window_focused = true;
        rt.input_focused = false;
        rt.has_user_asked = true;
        // Pre-seed deduplication key so closing without asking a new follow-up never duplicates
        // this already-archived history card in the main HUD feed.
        rt.last_archived_key = Some((
            payload.id.clone(),
            payload.active_question.trim().to_string(),
            strip_think_blocks(&payload.answer_markdown),
        ));
    }

    emit_anchor_state(&app, &payload);
    position_and_show_anchor_window(state.inner(), &app, rect, true, true);
    Some(payload)
}

/// Shows a synthetic dev-only preview Anchor Pill popover beside the main HUD window without
/// archiving into real history logs.
pub(crate) fn show_dev_preview_anchor_pill(state: &AppState, app: &AppHandle) {
    let (main_rect, monitor_bounds) = app
        .get_webview_window("main")
        .map(|win| {
            let scale = win.scale_factor().unwrap_or(1.0).max(0.5);
            let main_r = match (win.outer_position(), win.outer_size()) {
                (Ok(pos), Ok(size)) => Some((
                    pos.x as f64 / scale,
                    pos.y as f64 / scale,
                    size.width as f64 / scale,
                    size.height as f64 / scale,
                )),
                _ => None,
            };
            let mon_b = win.current_monitor().ok().flatten().map(|m| {
                let ms = m.scale_factor().max(0.5);
                let p = m.position();
                let s = m.size();
                (
                    p.x as f64 / ms,
                    p.y as f64 / ms,
                    s.width as f64 / ms,
                    s.height as f64 / ms,
                )
            });
            (main_r, mon_b)
        })
        .unwrap_or((None, None));

    let rect = compute_reopen_rect(main_rect, monitor_bounds);
    let answer = "**`resolve_dictation_style_preset`** maps the focused app/URL to `Off`, `Casual`, `Structured`, or `CodeLiteral` in <1 ms.\n\n- Explicit per-app pins take precedence.\n- `Default = Off` disables all style rewrites for pure dictation."
        .to_string();
    let payload = AnchorPillPayload {
        id: "dev-preview-anchor-pill".to_string(),
        mode: AnchorPillMode::Highlight,
        context_key: "dev-preview:orca".to_string(),
        app_name: "Orca".to_string(),
        context_badge: "Preview · Highlight-to-Ask".to_string(),
        window_title: "acme-web — main".to_string(),
        selected_text: Some("resolve_dictation_style_preset".to_string()),
        primary_question: "What does this function do?".to_string(),
        secondary_questions: vec![
            "Show fallback order".to_string(),
            "Check edge cases".to_string(),
        ],
        active_question: "What does this function do?".to_string(),
        answer_markdown: answer.clone(),
        cached: false,
        streaming: false,
        expanded: true,
        api_key_configured: true,
        error: None,
    };

    {
        let mut rt = state.anchor_pill.lock();
        rt.cancel_inflight_tasks();
        rt.current = Some(payload.clone());
        rt.anchor_window = None;
        rt.anchor_selection = None;
        rt.anchor_context_text.clear();
        rt.last_pill_rect = Some(rect);
        rt.user_moved_origin = None;
        rt.window_focused = true;
        rt.input_focused = false;
        rt.has_user_asked = false;
        rt.last_archived_key = Some((
            payload.id.clone(),
            payload.active_question.clone(),
            answer,
        ));
    }

    emit_anchor_state(app, &payload);
    position_and_show_anchor_window(state, app, rect, true, true);
}

/// Hides the Anchor Pill only if it is currently showing a dev preview payload.
pub(crate) fn hide_dev_preview_anchor_pill(state: &AppState, app: &AppHandle) -> bool {
    let was_preview = {
        let mut rt = state.anchor_pill.lock();
        let is_preview = rt
            .current
            .as_ref()
            .is_some_and(|p| p.id.starts_with(crate::dev_preview::DEV_PREVIEW_CARD_PREFIX));
        if is_preview {
            rt.current = None;
        }
        is_preview
    };
    if was_preview {
        emit_anchor_state(app, &hidden_payload());
        hide_anchor_window(app);
    }
    was_preview
}

#[tauri::command]
pub fn anchor_pill_send_to_hud(
    app: AppHandle,
    state: tauri::State<'_, AppState>,
    question: String,
) {
    let trimmed = question.trim().to_string();
    let sel_text = state
        .anchor_pill
        .lock()
        .current
        .as_ref()
        .and_then(|p| p.selected_text.clone());
    let prompt = match (trimmed.is_empty(), sel_text) {
        (false, Some(sel)) => format!("{trimmed}\n\nSelected text: \"{sel}\""),
        (false, None) => trimmed,
        (true, Some(sel)) => format!("Explain \"{sel}\" in the context of what is on my screen."),
        (true, None) => "Explain what is currently on my screen concisely.".to_string(),
    };
    clear_and_hide(state.inner(), &app, false);
    crate::show_window(&app);
    crate::spawn_route_prompt(
        state.inner().clone(),
        Some(prompt),
        None,
        None,
        None,
        "anchor-pill".to_string(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_window(app: &str, title: &str, w: u32, h: u32) -> ActiveWindowInfo {
        ActiveWindowInfo {
            app_name: app.to_string(),
            bundle_id: None,
            window_title: title.to_string(),
            url: None,
            pid: Some(4242),
            x: 100,
            y: 80,
            width: w,
            height: h,
            context_label: None,
            context_key: Some(format!("app:{}", app.to_lowercase())),
            ..Default::default()
        }
    }

    #[test]
    fn skips_noisy_utility_and_private_apps() {
        assert!(should_skip_ambient_app("Finder", "Macintosh HD"));
        assert!(should_skip_ambient_app("Spotify", "Now Playing"));
        assert!(should_skip_ambient_app("1Password", "Vault"));
        assert!(should_skip_ambient_app("Google Chrome", "New Tab"));
        assert!(!should_skip_ambient_app("Visual Studio Code", "engine.rs — computer-hud"));
        assert!(!should_skip_ambient_app("Google Chrome", "Designing Local-First CRDTs"));
        assert!(!should_skip_ambient_app("Slack", "#eng-incidents"));
    }

    #[test]
    fn computes_bottom_right_ambient_rect_and_rejects_tiny_windows() {
        let tiny = sample_window("Code", "popup", 180, 90);
        assert!(compute_ambient_rect(&tiny, false).is_none());

        let win = sample_window("Code", "engine.rs", 1200, 800);
        let (x, y, w, h) = compute_ambient_rect(&win, false).unwrap();
        assert_eq!(w, AMBIENT_COLLAPSED_W);
        assert_eq!(h, AMBIENT_COLLAPSED_H);
        assert_eq!(x, 100.0 + 1200.0 - AMBIENT_COLLAPSED_W - 18.0);
        assert_eq!(y, 80.0 + 800.0 - AMBIENT_COLLAPSED_H - 18.0);

        let (ex, ey, ew, eh) = compute_ambient_rect(&win, true).unwrap();
        assert_eq!(ew, AMBIENT_EXPANDED_W);
        assert_eq!(eh, AMBIENT_EXPANDED_H);
        assert!(ey < y);
        assert!(ex < x);
    }

    #[test]
    fn computes_highlight_rect_above_selection_and_flips_below_near_top() {
        let mid_sel = SelectedTextInfo {
            text: "Ordering::SeqCst".to_string(),
            has_bounds: true,
            x: 400.0,
            y: 300.0,
            width: 140.0,
            height: 20.0,
            mouse_x: 470.0,
            mouse_y: 310.0,
            ..Default::default()
        };
        let (x, y, w, h) = compute_highlight_rect(&mid_sel, false);
        assert_eq!(w, HIGHLIGHT_COLLAPSED_W);
        assert_eq!(h, HIGHLIGHT_COLLAPSED_H);
        assert_eq!(x, 470.0 - HIGHLIGHT_COLLAPSED_W * 0.5);
        assert_eq!(y, 300.0 - HIGHLIGHT_COLLAPSED_H - 10.0);

        let top_sel = SelectedTextInfo {
            y: 28.0,
            mouse_y: 30.0,
            ..mid_sel
        };
        let (_, flipped_y, _, _) = compute_highlight_rect(&top_sel, false);
        assert_eq!(flipped_y, 28.0 + 20.0 + 10.0);
    }

    #[test]
    fn computes_right_click_rect_above_native_menu_and_handles_secondary_negative_y_display() {
        let word = SelectedTextInfo {
            text: "ScreenCaptureKit".to_string(),
            has_bounds: true,
            x: 600.0,
            y: 420.0,
            width: 110.0,
            height: 18.0,
            mouse_x: 640.0,
            mouse_y: 428.0,
            ..Default::default()
        };
        let (x, y, w, h) = compute_right_click_rect(&word, false);
        assert_eq!(w, HIGHLIGHT_COLLAPSED_W);
        assert_eq!(h, HIGHLIGHT_COLLAPSED_H);
        // Floats cleanly above the word/cursor so the native context menu opening below-right is unobstructed.
        assert!(y + h < word.y);
        assert!(x >= 8.0);

        // Multi-monitor negative-Y upper display should still place above (native show clamps to visibleFrame).
        let ext_display_word = SelectedTextInfo {
            x: 2100.0,
            y: -480.0,
            mouse_x: 2140.0,
            mouse_y: -472.0,
            ..word.clone()
        };
        let (_, ext_y, _, ext_h) = compute_right_click_rect(&ext_display_word, false);
        assert!(ext_y + ext_h < ext_display_word.y);

        // Near top edge of primary display: shifts left of cursor instead of colliding with native menu below-right.
        let top_edge_word = SelectedTextInfo {
            x: 600.0,
            y: 22.0,
            mouse_x: 640.0,
            mouse_y: 26.0,
            ..word.clone()
        };
        let (left_x, top_y, left_w, _) = compute_right_click_rect(&top_edge_word, false);
        assert!(left_x + left_w < top_edge_word.mouse_x);
        assert!(top_y >= 36.0);

        // Selection proximity & click-inside-pill helpers.
        assert!(selection_is_near_point(&word, 645.0, 430.0));
        assert!(!selection_is_near_point(&word, 1200.0, 900.0));
        let no_bounds = SelectedTextInfo {
            has_bounds: false,
            ..word
        };
        assert!(selection_is_near_point(&no_bounds, 10.0, 10.0));

        assert!(point_in_rect(500.0, 200.0, (400.0, 180.0, 384.0, 46.0)));
        assert!(!point_in_rect(100.0, 100.0, (400.0, 180.0, 384.0, 46.0)));
    }

    #[test]
    fn parses_fenced_and_raw_ambient_json_and_respects_worth_showing_false() {
        let fenced = r#"```json
{
  "worthShowing": true,
  "contextBadge": "VS Code · engine.rs",
  "primaryQuestion": "Why does rollover drop trailing tokens?",
  "answerMarkdown": "- **Cause:** prefix dedup stops early.\n- **Fix:** normalize punctuation first.",
  "secondaryQuestions": ["How to test this?", "Any lock risk?", "Extra third ignored"]
}
```"#;
        let parsed = parse_ambient_suggestion_json(fenced).expect("should parse fenced JSON");
        assert_eq!(parsed.context_badge, "VS Code · engine.rs");
        assert_eq!(parsed.primary_question, "Why does rollover drop trailing tokens?");
        assert_eq!(parsed.secondary_questions.len(), 2);

        let skip = r#"{"worthShowing": false, "primaryQuestion": "noop"}"#;
        assert!(parse_ambient_suggestion_json(skip).is_none());

        let with_think = r#"<think>Let me analyze this Rust error carefully.</think>
{"worthShowing": true, "contextBadge": "VS Code", "primaryQuestion": "Why does this fail?", "answerMarkdown": "- **Cause:** deadlock.", "secondaryQuestions": []}"#;
        let parsed_think = parse_ambient_suggestion_json(with_think).expect("should strip think tags");
        assert_eq!(parsed_think.primary_question, "Why does this fail?");
        assert_eq!(strip_think_blocks("<think>hidden</think>Visible answer"), "Visible answer");
    }

    #[test]
    fn heuristic_suggestions_adapt_to_app_type() {
        let ide = build_heuristic_ambient_suggestion(&sample_window("Cursor", "lib.rs", 1200, 800));
        assert!(ide.primary_question.to_lowercase().contains("code"));

        let slack = build_heuristic_ambient_suggestion(&sample_window("Slack", "#eng", 1200, 800));
        assert!(slack.primary_question.to_lowercase().contains("thread"));
    }

    #[test]
    fn routes_dictation_to_anchor_pill_only_when_expanded_and_focused() {
        assert!(!should_route_dictation_to_anchor_pill(None, true, true));

        let mut payload = hidden_payload();
        assert!(!should_route_dictation_to_anchor_pill(
            Some(&payload),
            true,
            true
        ));

        payload.mode = AnchorPillMode::Ambient;
        payload.expanded = false;
        // Collapsed pill has no open text box — never hijack dictation.
        assert!(!should_route_dictation_to_anchor_pill(
            Some(&payload),
            true,
            true
        ));

        // Expanded popover but unfocused (user clicked back into Chrome / VS Code) — do not hijack.
        payload.expanded = true;
        assert!(!should_route_dictation_to_anchor_pill(
            Some(&payload),
            false,
            false
        ));

        // Expanded popover with input focused or pill window focused -> route directly into pill!
        assert!(should_route_dictation_to_anchor_pill(
            Some(&payload),
            false,
            true
        ));
        assert!(should_route_dictation_to_anchor_pill(
            Some(&payload),
            true,
            false
        ));

        payload.mode = AnchorPillMode::Highlight;
        assert!(should_route_dictation_to_anchor_pill(
            Some(&payload),
            true,
            true
        ));
    }

    #[test]
    fn defers_ambient_llm_whenever_whisper_audio_is_active() {
        assert!(!should_defer_ambient_llm_for_audio(false, false, false));
        assert!(should_defer_ambient_llm_for_audio(true, false, false));
        assert!(should_defer_ambient_llm_for_audio(false, true, false));
        assert!(should_defer_ambient_llm_for_audio(false, false, true));
        assert!(should_defer_ambient_llm_for_audio(true, true, true));
    }

    #[test]
    fn browser_ocr_bypasses_chrome_toolbar_ax_noise_and_cleans_text() {
        let chrome_toolbar_ax = "Back\nForward\nReload\nAddress and search bar\nBookmarks\n".repeat(12);
        assert!(should_use_browser_ocr(
            "Google Chrome",
            Some(&chrome_toolbar_ax),
            false
        ));
        assert!(should_use_browser_ocr("Arc", None, false));
        assert!(should_use_browser_ocr(
            "Google Chrome",
            Some(&"x".repeat(2200)),
            true
        ));
        assert!(!should_use_browser_ocr(
            "Google Chrome",
            Some(&"x".repeat(2200)),
            false
        ));
        assert!(!should_use_browser_ocr("Visual Studio Code", Some(&chrome_toolbar_ax), true));

        let with_sel = "[Selected Text]\nCRDT causal stability\n\nBack\nBookmarks";
        assert_eq!(
            extract_selected_text_block(with_sel).as_deref(),
            Some("CRDT causal stability")
        );
        assert_eq!(extract_selected_text_block("Back\nBookmarks"), None);

        let cleaned = clean_browser_ocr_text(
            "x\n+\n•\nDesigning Local-First CRDTs\nDesigning Local-First CRDTs\nReal article paragraph with concrete facts.\n",
        );
        assert_eq!(
            cleaned,
            "Designing Local-First CRDTs\nReal article paragraph with concrete facts."
        );

        assert!(is_summarization_question(
            "Summarize the key concepts on this page",
            "custom"
        ));
        assert!(is_summarization_question("Give me a TL;DR", "custom"));
        assert!(is_summarization_question("Overview", "summarize"));
        assert!(!is_summarization_question(
            "Why does this Rust borrow fail?",
            "explain"
        ));
    }

    #[test]
    fn ambient_suggestions_skip_workspace_apps_and_calls_but_allow_reading_apps() {
        let routing = VoiceAppRoutingConfig::default();

        // Coding / agent / terminal workspaces should stay Full HUD (no ambient pill).
        for (app, title) in [
            ("Orca", "computer-hud — agent"),
            ("Cursor", "anchor_pill.rs — computer-hud"),
            ("Visual Studio Code", "App.tsx"),
            ("Ghostty", "zsh — cargo t-unit"),
            ("Finder", "Downloads"),
            ("zoom.us", "Weekly Sync"),
        ] {
            let win = sample_window(app, title, 1440, 900);
            assert!(
                !should_offer_ambient_suggestion(&win, &routing, false),
                "expected no ambient suggestion for workspace/utility/meeting app {app}"
            );
        }

        // Reading / browsing contexts should offer ambient suggestions (shown inside Main HUD).
        for (app, title) in [
            ("Google Chrome", "Designing Local-First CRDTs"),
            ("Safari", "Rust Async Book"),
            ("Arc", "Linear — Roadmap"),
            ("Preview", "architecture-spec.pdf"),
        ] {
            let win = sample_window(app, title, 1440, 900);
            assert!(
                should_offer_ambient_suggestion(&win, &routing, false),
                "expected ambient suggestion for reading app {app}"
            );
            // Active call always suppresses ambient suggestions even on a browser tab.
            assert!(
                !should_offer_ambient_suggestion(&win, &routing, true),
                "expected call_active to suppress ambient suggestion for {app}"
            );
        }

        // Meeting tab inside Chrome is suppressed.
        let mut meet = sample_window("Google Chrome", "Meet - abc-defg-hij", 1440, 900);
        meet.url = Some("https://meet.google.com/abc-defg-hij".to_string());
        assert!(!should_offer_ambient_suggestion(&meet, &routing, false));

        // Transient focus in Chrome's URL bar / search input must NOT suppress reading suggestions.
        let mut chrome_search = sample_window("Google Chrome", "Desilu - Wikipedia", 1440, 900);
        chrome_search.focused_element_editable = Some(true);
        assert!(should_offer_ambient_suggestion(
            &chrome_search,
            &routing,
            false
        ));

        // Explicit user voice routing overrides take effect:
        // adding Chrome to type_apps turns it into a dictation workspace (no ambient pill).
        let mut custom_routing = VoiceAppRoutingConfig::default();
        custom_routing.type_apps.push("Google Chrome".to_string());
        let chrome = sample_window("Google Chrome", "Docs", 1440, 900);
        assert!(!should_offer_ambient_suggestion(
            &chrome,
            &custom_routing,
            false
        ));
    }

    #[test]
    fn anchor_window_move_updates_hit_rect_and_records_user_drag() {
        let mut rt = AnchorPillRuntime {
            current: Some(AnchorPillPayload {
                id: "pill-1".to_string(),
                mode: AnchorPillMode::Highlight,
                context_key: "chrome:docs".to_string(),
                app_name: "Google Chrome".to_string(),
                context_badge: "Google Chrome".to_string(),
                window_title: "Docs".to_string(),
                selected_text: Some("CRDT".to_string()),
                primary_question: "Explain CRDT".to_string(),
                secondary_questions: vec![],
                active_question: String::new(),
                answer_markdown: String::new(),
                cached: false,
                streaming: false,
                expanded: false,
                api_key_configured: true,
                error: None,
            }),
            last_pill_rect: Some((100.0, 200.0, 340.0, 46.0)),
            // Programmatic move updates last_pill_rect but must NOT mark user_moved_origin.
            last_programmatic_move_at: Some(Instant::now()),
            ..Default::default()
        };
        apply_anchor_window_moved(&mut rt, 400, 500, 2.0);
        assert_eq!(rt.last_pill_rect, Some((200.0, 250.0, 340.0, 46.0)));
        assert_eq!(rt.user_moved_origin, None);

        // User drag (outside programmatic window) updates both last_pill_rect and user_moved_origin.
        rt.last_programmatic_move_at = Some(Instant::now() - Duration::from_secs(1));
        apply_anchor_window_moved(&mut rt, 1200, 840, 2.0);
        assert_eq!(rt.last_pill_rect, Some((600.0, 420.0, 340.0, 46.0)));
        assert_eq!(rt.user_moved_origin, Some((600.0, 420.0)));
    }

    #[test]
    fn think_stream_filter_strips_split_token_tags_and_special_tokens() {
        let mut filter = ThinkStreamFilter::new();
        let chunks = [
            "<", "thi", "nk>", "internal reasoning ", "with <angle", " brackets>",
            "</", "think", ">\n\n", "- **What it is:** ", "a < b", "<|im_end|>",
        ];
        let mut streamed = String::new();
        for c in chunks {
            streamed.push_str(&filter.push(c));
        }
        streamed.push_str(&filter.finish());
        assert_eq!(streamed, "- **What it is:** a < b");

        // Inline tag + trailing answer in a single delta
        let mut inline = ThinkStreamFilter::new();
        let out = inline.push("<think>hidden</think>  - **Clean:** answer");
        assert_eq!(out + &inline.finish(), "- **Clean:** answer");
    }

    #[test]
    fn selection_text_bounds_use_unicode_chars_not_utf8_bytes() {
        // 200 CJK chars = 600 UTF-8 bytes (> 420 bytes) -> must still be explainable.
        let cjk_200 = "漢".repeat(200);
        assert_eq!(cjk_200.len(), 600);
        assert!(selection_text_is_explainable(&cjk_200));
        assert_eq!(
            normalize_deferred_copied_text(&cjk_200).as_deref(),
            Some(cjk_200.as_str())
        );

        // 450 CJK chars gets truncated to 420 chars (1260 bytes) and accepted.
        let cjk_450 = "漢".repeat(450);
        assert!(!selection_text_is_explainable(&cjk_450));
        let normalized = normalize_deferred_copied_text(&cjk_450).expect("should normalize");
        assert_eq!(normalized.chars().count(), 420);

        // Single multi-byte char (3 UTF-8 bytes, 1 char) must be rejected (< 2 chars).
        assert!(!selection_text_is_explainable("漢"));
        assert!(normalize_deferred_copied_text("漢").is_none());
    }

    #[test]
    fn build_anchor_history_card_preserves_highlight_quote_and_context_metadata() {
        let win = sample_window("Google Chrome", "Secure Code Training", 1440, 900);
        let payload = AnchorPillPayload {
            id: "pill-42".to_string(),
            mode: AnchorPillMode::Highlight,
            context_key: "app:google chrome".to_string(),
            app_name: "Google Chrome".to_string(),
            context_badge: "Google Chrome · \"CSRF\"".to_string(),
            window_title: "Secure Code Training".to_string(),
            selected_text: Some("Cross-Site Request Forgery (CSRF)".to_string()),
            primary_question: "Explain this".to_string(),
            secondary_questions: vec![],
            active_question: "Explain this".to_string(),
            answer_markdown: "- **CSRF:** tricks an authenticated browser into issuing unwanted requests.".to_string(),
            cached: false,
            streaming: false,
            expanded: true,
            api_key_configured: true,
            error: None,
        };

        let card = build_anchor_history_card(&payload, Some(&win)).expect("should build card");
        assert_eq!(card.title, "Explain");
        assert_eq!(card.source, "anchor-pill");
        assert_eq!(card.status, HudCardStatus::Done);
        assert_eq!(
            card.subtitle.as_deref(),
            Some("“Cross-Site Request Forgery (CSRF)”")
        );
        assert!(card.markdown.starts_with("> “Cross-Site Request Forgery (CSRF)”\n\n- **CSRF:**"));
        assert_eq!(
            card.metadata.get("appName").and_then(|v| v.as_str()),
            Some("Google Chrome")
        );
        assert_eq!(
            card.metadata.get("anchorMode").and_then(|v| v.as_str()),
            Some("highlight")
        );

        // Unanswered payload must not create a history card.
        let mut unanswered = payload.clone();
        unanswered.answer_markdown.clear();
        assert!(build_anchor_history_card(&unanswered, Some(&win)).is_none());
    }

    #[test]
    fn clean_page_title_strips_browser_and_profile_suffixes() {
        assert_eq!(
            clean_page_title(
                "Systems Design 101: Distributed Consensus - Acme Learning - Google Chrome - Sam"
            ),
            "Systems Design 101: Distributed Consensus - Acme Learning"
        );
        assert_eq!(
            clean_page_title("PyTorch: A Reference Language - YouTube 🔊 - Google Chrome"),
            "PyTorch: A Reference Language - YouTube 🔊"
        );
        assert_eq!(
            clean_page_title("Rust Book — Mozilla Firefox"),
            "Rust Book"
        );
    }

    #[test]
    fn secondary_monitor_negative_coordinates_are_preserved_for_highlight_and_ambient_rects() {
        let mut left_win = sample_window("Google Chrome", "Docs", 1200, 800);
        left_win.x = -1440;
        left_win.y = -200;
        let (ax, ay, _, _) = compute_ambient_rect(&left_win, false).expect("ambient rect");
        assert!(ax < 0.0, "left monitor ambient x should remain negative, got {ax}");
        assert!(
            ay < 600.0,
            "upper monitor ambient y should not be clamped to primary origin, got {ay}"
        );

        let sel = SelectedTextInfo {
            text: "example".to_string(),
            x: -900.0,
            y: -300.0,
            width: 120.0,
            height: 20.0,
            has_bounds: true,
            mouse_x: -840.0,
            mouse_y: -290.0,
            ..Default::default()
        };
        let (hx, hy, _, _) = compute_highlight_rect(&sel, true);
        assert!(hx < 0.0, "left monitor highlight x should stay negative, got {hx}");
        assert!(hy < -300.0, "upper monitor highlight y should float above selection, got {hy}");
    }

    #[test]
    fn smart_reading_mode_filters_editable_far_stale_punctuation_and_bare_urls() {
        let readable = SelectedTextInfo {
            text: "hysteresis".to_string(),
            has_bounds: true,
            x: 320.0,
            y: 400.0,
            width: 90.0,
            height: 18.0,
            mouse_x: 405.0,
            mouse_y: 410.0,
            is_editable: false,
            ..Default::default()
        };
        assert!(is_reading_selection_eligible(&readable, 405.0, 410.0));

        // Technical terms with punctuation/digits still qualify.
        for term in ["Merkle DAG", "OAuth2", "HTTP/3", "AI", "O(n log n)"] {
            let sel = SelectedTextInfo {
                text: term.to_string(),
                has_bounds: false,
                is_editable: false,
                ..Default::default()
            };
            assert!(
                is_reading_selection_eligible(&sel, 500.0, 500.0),
                "expected readable term '{term}' to be eligible"
            );
        }

        // Editable inputs, code editors, URL bars, and terminals are always skipped.
        let mut editable = readable.clone();
        editable.is_editable = true;
        assert!(!is_reading_selection_eligible(&editable, 405.0, 410.0));

        // Stale selection far away from the pointer (e.g. scrollbar or titlebar drag) is skipped.
        assert!(!is_reading_selection_eligible(&readable, 1280.0, 410.0));
        assert!(!is_reading_selection_eligible(&readable, 405.0, 620.0));

        // Non-readable stray drags (punctuation/single char) and bare copy-paste URLs are skipped.
        for noise in [
            "->",
            "()",
            "//",
            "a",
            "  ",
            "https://docs.rs/tokio/latest/tokio/",
            "http://localhost:3000/api",
            "www.github.com/org/repo",
            "mailto:test@example.com",
        ] {
            let sel = SelectedTextInfo {
                text: noise.to_string(),
                has_bounds: false,
                is_editable: false,
                ..Default::default()
            };
            assert!(
                !is_reading_selection_eligible(&sel, 400.0, 400.0),
                "expected '{noise}' to be skipped by Smart Reading Mode"
            );
        }

        // A readable sentence mentioning a URL/domain is still allowed.
        let sentence = SelectedTextInfo {
            text: "See https://example.com for details".to_string(),
            has_bounds: false,
            is_editable: false,
            ..Default::default()
        };
        assert!(is_reading_selection_eligible(&sentence, 400.0, 400.0));
    }

    #[test]
    fn highlight_and_right_click_triggers_are_independently_gated_and_right_click_defaults_off() {
        let defaults = AnchorPillSettings::default();
        assert!(defaults.enabled);
        assert!(defaults.highlight_to_ask);
        assert!(!defaults.right_click_to_ask);
        assert!(should_allow_highlight_trigger(&defaults, false));
        assert!(!should_allow_highlight_trigger(&defaults, true));

        // Master switch blocks both triggers.
        let mut disabled = defaults.clone();
        disabled.enabled = false;
        disabled.right_click_to_ask = true;
        assert!(!should_allow_highlight_trigger(&disabled, false));
        assert!(!should_allow_highlight_trigger(&disabled, true));

        // Users can opt into right-click-only while turning off highlight-to-ask.
        let mut right_click_only = defaults.clone();
        right_click_only.highlight_to_ask = false;
        right_click_only.right_click_to_ask = true;
        assert!(!should_allow_highlight_trigger(&right_click_only, false));
        assert!(should_allow_highlight_trigger(&right_click_only, true));
    }

    #[test]
    fn user_input_occurred_since_suppresses_copy_or_scroll_during_grace_window_only() {
        let now = Instant::now();
        let started = now - Duration::from_millis(320);

        // Input strictly after gesture start (e.g. Cmd+C or scroll during grace) suppresses pill.
        let during_grace = started + Duration::from_millis(120);
        assert!(user_input_occurred_since(started, Some(during_grace), None));

        // Input at or before gesture start (e.g. the mouse-down that started the drag) does NOT suppress.
        assert!(!user_input_occurred_since(started, Some(started), None));
        let before = started - Duration::from_millis(50);
        assert!(!user_input_occurred_since(started, Some(before), None));

        // OS HID keyboard/scroll idle timer inside the 320ms window suppresses even without Input Monitoring.
        assert!(user_input_occurred_since(started, None, Some(0.10)));
        assert!(user_input_occurred_since(started, None, Some(0.005)));

        // OS HID keyboard/scroll idle timer predating the gesture (e.g. Shift held before Shift+Click) does NOT suppress.
        assert!(!user_input_occurred_since(started, None, Some(0.35)));
        assert!(!user_input_occurred_since(started, None, Some(1.50)));
    }

    #[test]
    fn deferred_canvas_terminal_selection_requires_deliberate_gesture_and_normalizes_text() {
        // Tiny sub-12px single-click jiggle in a terminal must NOT trigger a deferred pill.
        let micro_jiggle = SelectionGesture {
            down_x: 400.0,
            down_y: 300.0,
            up_x: 408.0,
            up_y: 302.0,
            click_count: 1,
        };
        assert!(build_deferred_canvas_terminal_selection(41106, micro_jiggle).is_none());

        // Double-click word selection (0px drag) DOES qualify.
        let dbl_click = SelectionGesture {
            down_x: 500.0,
            down_y: 300.0,
            up_x: 500.0,
            up_y: 300.0,
            click_count: 2,
        };
        let sel_dbl = build_deferred_canvas_terminal_selection(41106, dbl_click)
            .expect("double-click in terminal should build deferred selection");
        assert_eq!(sel_dbl.deferred_copy_pid, Some(41106));
        assert!(sel_dbl.text.is_empty());
        assert!(is_reading_selection_eligible(&sel_dbl, 500.0, 300.0));

        // Deliberate right-to-left drag (>= 12px) normalizes bounding rect and passes eligibility.
        let rtl_drag = SelectionGesture {
            down_x: 680.0,
            down_y: 420.0,
            up_x: 520.0,
            up_y: 400.0,
            click_count: 1,
        };
        let sel_drag = build_deferred_canvas_terminal_selection(41106, rtl_drag)
            .expect("deliberate drag should build deferred selection");
        assert_eq!(sel_drag.x, 520.0);
        assert_eq!(sel_drag.y, 400.0);
        assert_eq!(sel_drag.width, 160.0);
        assert_eq!(sel_drag.height, 20.0);
        assert!(is_reading_selection_eligible(&sel_drag, 520.0, 400.0));
        // Far-away pointer still fails spatial proximity check.
        assert!(!is_reading_selection_eligible(&sel_drag, 1200.0, 900.0));

        // Lazy copied terminal output normalization: accepts real errors/flags, truncates long
        // stack traces cleanly to 420 chars, and rejects stray punctuation or bare URLs.
        assert_eq!(
            normalize_deferred_copied_text("  error[E0308]: mismatched types\n"),
            Some("error[E0308]: mismatched types".to_string())
        );
        let long_trace = "x".repeat(600);
        assert_eq!(
            normalize_deferred_copied_text(&long_trace)
                .expect("long stack trace should truncate cleanly")
                .len(),
            420
        );
        assert!(normalize_deferred_copied_text("   ->  ").is_none());
        assert!(normalize_deferred_copied_text("https://example.com/copy-only").is_none());
    }

    #[test]
    fn outside_pointer_down_and_focus_loss_dismiss_expanded_explain_window_cleanly() {
        let mut expanded_highlight = hidden_payload();
        expanded_highlight.id = "pill-exp-1".to_string();
        expanded_highlight.mode = AnchorPillMode::Highlight;
        expanded_highlight.expanded = true;

        let mut collapsed_highlight = expanded_highlight.clone();
        collapsed_highlight.expanded = false;

        let mut ambient = expanded_highlight.clone();
        ambient.mode = AnchorPillMode::Ambient;

        let rect = Some((200.0, 150.0, HIGHLIGHT_EXPANDED_W, HIGHLIGHT_EXPANDED_H));

        // Clicking inside the Explain window (or within its 6px hit-slop) must NOT dismiss.
        assert!(!should_dismiss_on_outside_pointer_down(
            Some(&expanded_highlight),
            rect,
            320.0,
            260.0
        ));
        assert!(!should_dismiss_on_outside_pointer_down(
            Some(&collapsed_highlight),
            rect,
            200.0,
            150.0
        ));

        // Clicking outside dismisses BOTH collapsed and expanded Highlight/Explain windows.
        assert!(should_dismiss_on_outside_pointer_down(
            Some(&expanded_highlight),
            rect,
            50.0,
            50.0
        ));
        assert!(should_dismiss_on_outside_pointer_down(
            Some(&collapsed_highlight),
            rect,
            800.0,
            800.0
        ));

        // Ambient mode and empty state are never dismissed by outside-pointer highlight logic.
        assert!(!should_dismiss_on_outside_pointer_down(
            Some(&ambient),
            rect,
            50.0,
            50.0
        ));
        assert!(!should_dismiss_on_outside_pointer_down(None, rect, 50.0, 50.0));

        // Focus loss / main HUD focus closes expanded Highlight after the brief show grace window,
        // but never during programmatic presentation or when collapsed / ambient.
        assert!(!should_dismiss_on_focus_loss(
            Some(&expanded_highlight),
            Some(Instant::now())
        ));
        assert!(should_dismiss_on_focus_loss(
            Some(&expanded_highlight),
            Some(Instant::now() - Duration::from_millis(400))
        ));
        assert!(should_dismiss_on_focus_loss(
            Some(&expanded_highlight),
            None
        ));
        assert!(!should_dismiss_on_focus_loss(
            Some(&collapsed_highlight),
            None
        ));
        assert!(!should_dismiss_on_focus_loss(Some(&ambient), None));
    }

    #[test]
    fn reopen_payload_from_history_card_restores_new_and_legacy_explain_cards() {
        let win = sample_window("Orca", "● Orca", 1400, 900);
        let original = AnchorPillPayload {
            id: "pill-orig-1".to_string(),
            mode: AnchorPillMode::Highlight,
            context_key: "orca:repo/main".to_string(),
            app_name: "Orca".to_string(),
            context_badge: "Orca · \"Raft quorum\"".to_string(),
            window_title: "● Orca".to_string(),
            selected_text: Some("Raft quorum".to_string()),
            primary_question: "Explain \"Raft quorum\"".to_string(),
            secondary_questions: vec![],
            active_question: "Explain \"Raft quorum\"".to_string(),
            answer_markdown: "- **How it works:** Needs a majority of nodes.\n- **Takeaway:** Survives minority failures.".to_string(),
            cached: false,
            streaming: false,
            expanded: true,
            api_key_configured: true,
            error: None,
        };

        let card = build_anchor_history_card(&original, Some(&win)).expect("history card");
        let (reopened, reopened_win) =
            build_reopen_payload_from_card(&card).expect("reopened payload");
        assert_eq!(reopened.mode, AnchorPillMode::Highlight);
        assert!(reopened.expanded);
        assert!(!reopened.streaming);
        assert_eq!(reopened.selected_text.as_deref(), Some("Raft quorum"));
        assert_eq!(reopened.active_question, "Explain \"Raft quorum\"");
        assert_eq!(reopened.context_badge, "Orca · \"Raft quorum\"");
        assert_eq!(
            reopened.answer_markdown,
            "- **How it works:** Needs a majority of nodes.\n- **Takeaway:** Survives minority failures."
        );
        assert_eq!(reopened_win.as_ref().map(|w| w.app_name.as_str()), Some("Orca"));

        // Legacy persisted card without `metadata.answerMarkdown` or `metadata.contextBadge`
        // should strip the leading `> “...”\n\n` quote cleanly instead of duplicating it.
        let mut legacy = card.clone();
        if let Some(obj) = legacy.metadata.as_object_mut() {
            obj.remove("answerMarkdown");
            obj.remove("contextBadge");
        }
        let (legacy_reopened, _) =
            build_reopen_payload_from_card(&legacy).expect("legacy reopened payload");
        assert_eq!(
            legacy_reopened.answer_markdown,
            "- **How it works:** Needs a majority of nodes.\n- **Takeaway:** Survives minority failures."
        );
        assert!(legacy_reopened.context_badge.contains("Orca"));

        // Non-anchor cards (e.g., live dictation) must be rejected.
        let dict_card = HudCard::new(
            "Live Dictation",
            None,
            "Hello world",
            "live-dictation",
            HudCardStatus::Done,
        );
        assert!(build_reopen_payload_from_card(&dict_card).is_none());
    }

    #[test]
    fn compute_reopen_rect_places_beside_main_hud_and_clamps_to_monitor() {
        let monitor = Some((0.0, 0.0, 1512.0, 982.0));

        // HUD docked on the right → Explain window opens cleanly to its left.
        let right_hud = Some((1050.0, 100.0, 440.0, 720.0));
        let (x, y, w, h) = compute_reopen_rect(right_hud, monitor);
        assert_eq!(w, HIGHLIGHT_EXPANDED_W);
        assert_eq!(h, HIGHLIGHT_EXPANDED_H);
        assert_eq!(x, (1050.0 - HIGHLIGHT_EXPANDED_W - 12.0).round());
        assert_eq!(y, 124.0);

        // HUD docked on the far left → flips cleanly to its right.
        let left_hud = Some((20.0, 100.0, 440.0, 720.0));
        let (lx, ly, _, _) = compute_reopen_rect(left_hud, monitor);
        assert_eq!(lx, (20.0_f64 + 440.0 + 12.0).round());
        assert_eq!(ly, 124.0);

        // HUD near bottom edge → y clamps inside monitor bounds.
        let bottom_hud = Some((1050.0, 800.0, 440.0, 180.0));
        let (_, by, _, bh) = compute_reopen_rect(bottom_hud, monitor);
        assert!(by + bh <= 982.0 - 12.0);
    }
}
