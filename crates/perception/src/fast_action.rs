//! Single-step fast visual clicking & desktop actions (AX-first -> Apple Vision OCR -> optional VLM).
//!
//! Designed for sub-200ms latency and ~0 MB extra resident RAM:
//! - Tier 1: macOS Accessibility (AX) tree enumeration with exact logical screen bounds (~20-50 ms).
//! - Tier 2: ScreenCaptureKit + Apple Vision `VNRecognizeTextRequest` spatial boxes (~80-150 ms).
//! - Tier 3 (optional, orchestrated by desktop backend): VLM coordinate grounding fallback for
//!   icon-only targets without AX labels or visible text.

use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Minimum confidence to auto-execute an immediate click without asking for confirmation.
/// Kept conservative (`0.85`) so borderline matches always render a 1-click Preview card.
pub const AUTO_EXECUTE_MIN_CONFIDENCE: f32 = 0.85;

/// Minimum confidence to intercept a non-slash natural-language action (e.g. `"click Submit"`);
/// below this threshold, automatic routing falls back to normal Ask rather than dead-ending.
pub const AUTO_ROUTE_MIN_CONFIDENCE: f32 = 0.72;

/// Minimum confidence gap between top hit and runner-up before auto-clicking without confirmation.
pub const AMBIGUITY_MIN_MARGIN: f32 = 0.10;

/// Minimum confidence to surface a candidate for 1-click confirmation.
pub const SUGGEST_MIN_CONFIDENCE: f32 = 0.52;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MouseButtonKind {
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FastActionTier {
    Ax,
    Ocr,
    Vlm,
}

impl FastActionTier {
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Ax => "AX Tree",
            Self::Ocr => "Vision OCR",
            Self::Vlm => "VLM Visual",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScreenRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl ScreenRect {
    pub fn center(self) -> (f64, f64) {
        (self.x + self.width * 0.5, self.y + self.height * 0.5)
    }

    pub fn contains_point(self, px: f64, py: f64, margin: f64) -> bool {
        px >= self.x - margin
            && px <= self.x + self.width + margin
            && py >= self.y - margin
            && py <= self.y + self.height + margin
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum FastActionCommand {
    Click {
        target: String,
        button: MouseButtonKind,
        click_count: u8,
        dry_run: bool,
    },
    Scroll {
        /// Positive scrolls up, negative scrolls down (in line units).
        delta_lines: i32,
        dry_run: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AxUiElement {
    pub role: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub help: String,
    #[serde(default)]
    pub value: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

impl AxUiElement {
    pub fn rect(&self) -> ScreenRect {
        ScreenRect {
            x: self.x,
            y: self.y,
            width: self.w,
            height: self.h,
        }
    }

    pub fn primary_label(&self) -> &str {
        if !self.title.trim().is_empty() {
            self.title.trim()
        } else if !self.description.trim().is_empty() {
            self.description.trim()
        } else if !self.help.trim().is_empty() {
            self.help.trim()
        } else {
            self.value.trim()
        }
    }
}

/// Normalized top-left `(0..1)` OCR text observation returned by Apple Vision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OcrTextBox {
    pub text: String,
    pub confidence: f32,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedVisualTarget {
    pub label: String,
    pub role: Option<String>,
    pub tier: FastActionTier,
    pub confidence: f32,
    pub bounds: ScreenRect,
    pub center_x: f64,
    pub center_y: f64,
}

#[derive(Debug, Clone)]
pub struct LocalTargetResolution {
    pub best: Option<ResolvedVisualTarget>,
    pub alternatives: Vec<ResolvedVisualTarget>,
    pub ax_element_count: usize,
    pub ocr_box_count: usize,
    pub elapsed_ms: u64,
    /// Display logical screen bounds used when Tier 2 captured a frame (for Tier 3 VLM mapping).
    pub display_bounds: Option<ScreenRect>,
    /// Captured screen JPEG bytes if Tier 2 ran (reusable by Tier 3 VLM fallback).
    pub captured_jpeg: Option<Vec<u8>>,
}

/// Parse single-step visual action commands from user text / voice prompts without hijacking
/// normal Q&A questions.
pub fn parse_fast_action_command(raw: &str) -> Option<FastActionCommand> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    let explicit_slash = trimmed.starts_with('/');
    // Never hijack questions ("Why did clicking Submit fail?") unless explicitly slash-prefixed.
    if !explicit_slash && trimmed.ends_with('?') {
        return None;
    }

    // Strip trailing sentence punctuation often added by voice dictation (e.g. "Click Submit.").
    let cleaned = trimmed
        .trim_end_matches(['.', '!'])
        .trim();
    if cleaned.is_empty() {
        return None;
    }

    let body = cleaned.strip_prefix('/').unwrap_or(cleaned).trim();
    let lower = body.to_lowercase();

    // Scroll commands: "scroll down", "scroll up", "scroll down 8", "/scroll up"
    if let Some(rest) = lower
        .strip_prefix("scroll ")
        .or_else(|| lower.strip_prefix("scroll\t"))
    {
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        if tokens.is_empty() || tokens.len() > 3 {
            return None;
        }
        let dir = match tokens[0] {
            "down" => -1,
            "up" => 1,
            _ => return None,
        };
        let amount = tokens
            .get(1)
            .and_then(|t| t.parse::<i32>().ok())
            .map(|n| n.clamp(1, 30))
            .unwrap_or(6);
        return Some(FastActionCommand::Scroll {
            delta_lines: dir * amount,
            dry_run: false,
        });
    }

    let prefixes: &[(&str, MouseButtonKind, u8, bool, bool)] = &[
        ("dry-run click ", MouseButtonKind::Left, 1, true, false),
        ("dry run click ", MouseButtonKind::Left, 1, true, false),
        ("double-click ", MouseButtonKind::Left, 2, false, false),
        ("double click ", MouseButtonKind::Left, 2, false, false),
        ("right-click ", MouseButtonKind::Right, 1, false, false),
        ("right click ", MouseButtonKind::Right, 1, false, false),
        ("click on ", MouseButtonKind::Left, 1, false, false),
        ("click ", MouseButtonKind::Left, 1, false, false),
        ("tap on ", MouseButtonKind::Left, 1, false, false),
        ("tap ", MouseButtonKind::Left, 1, false, false),
        // `find` / `locate` are common in Ask queries ("find the memory leak"), so require `/`.
        ("find ", MouseButtonKind::Left, 1, true, true),
        ("locate ", MouseButtonKind::Left, 1, true, true),
    ];

    for &(prefix, button, click_count, dry_run, slash_only) in prefixes {
        if slash_only && !explicit_slash {
            continue;
        }
        // Match ASCII prefixes directly against `body` (rather than indexing `body` by
        // `prefix.len()` after `to_lowercase()`), because Unicode case-folding can shrink byte
        // length (e.g. Kelvin sign U+212A 3B -> 'k' 1B) and land mid-codepoint.
        if body.len() >= prefix.len()
            && body.is_char_boundary(prefix.len())
            && body[..prefix.len()].eq_ignore_ascii_case(prefix)
        {
            let target_raw = body[prefix.len()..].trim();
            let target = strip_wrapping_quotes(target_raw);
            if target.is_empty() {
                return None;
            }
            // Guard against conversational multi-clause sentences unless slash-prefixed.
            let word_count = target.split_whitespace().count();
            if !explicit_slash && word_count > 5 {
                return None;
            }
            if !explicit_slash && looks_like_conversational_prose(target) {
                return None;
            }
            return Some(FastActionCommand::Click {
                target: target.to_string(),
                button,
                click_count,
                dry_run,
            });
        }
    }

    None
}

/// Parse an input entered explicitly in **Act** mode (where the user already chose Action over
/// Ask). Recognizes `scroll down/up`, `double click`, `right click`, `find`, and `click`, AND
/// treats any bare target label (e.g. `"Toggle sidebar"`) directly as a left-click target.
pub fn parse_explicit_fast_action(raw: &str, dry_run_default: bool) -> Option<FastActionCommand> {
    let trimmed = raw.trim().trim_end_matches(['.', '!', '?']).trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(parsed) = parse_fast_action_command(trimmed) {
        return Some(match parsed {
            FastActionCommand::Click {
                target,
                button,
                click_count,
                dry_run,
            } => FastActionCommand::Click {
                target,
                button,
                click_count,
                dry_run: dry_run || dry_run_default,
            },
            FastActionCommand::Scroll {
                delta_lines,
                dry_run,
            } => FastActionCommand::Scroll {
                delta_lines,
                dry_run: dry_run || dry_run_default,
            },
        });
    }
    let bare = strip_wrapping_quotes(trimmed.strip_prefix('/').unwrap_or(trimmed).trim());
    if bare.is_empty() {
        return None;
    }
    Some(FastActionCommand::Click {
        target: bare.to_string(),
        button: MouseButtonKind::Left,
        click_count: 1,
        dry_run: dry_run_default,
    })
}

fn strip_wrapping_quotes(s: &str) -> &str {
    let s = s.trim();
    for (open, close) in [('"', '"'), ('\'', '\''), ('`', '`'), ('“', '”'), ('‘', '’')] {
        if let Some(inner) = s.strip_prefix(open).and_then(|v| v.strip_suffix(close)) {
            return inner.trim();
        }
    }
    s
}

fn looks_like_conversational_prose(target: &str) -> bool {
    let lower = target.to_lowercase();
    let prose_markers = [
        " if ",
        " because ",
        " why ",
        " how ",
        " what ",
        " does ",
        " isn't ",
        " doesn't ",
        " didn't ",
        " won't ",
    ];
    prose_markers.iter().any(|m| lower.contains(m))
}

/// Returns `true` if the matched UI label represents a destructive or side-effecting control
/// (e.g. Delete, Send, Submit, Merge, Pay, Quit, Sign Out) that must **never** be auto-clicked
/// without explicit 1-click user confirmation.
pub fn is_risky_action_target(label: &str) -> bool {
    let norm = normalize_text(label);
    if norm.is_empty() {
        return false;
    }
    let tokens: Vec<&str> = norm.split_whitespace().collect();
    const RISKY_SINGLE_TOKENS: &[&str] = &[
        "delete",
        "remove",
        "destroy",
        "drop",
        "reset",
        "erase",
        "wipe",
        "clear",
        "format",
        "kill",
        "terminate",
        "quit",
        "shutdown",
        "restart",
        "logout",
        "send",
        "submit",
        "publish",
        "deploy",
        "merge",
        "pay",
        "buy",
        "purchase",
        "confirm",
        "approve",
        "archive",
        "unsubscribe",
        "revoke",
        "force",
        "discard",
        "uninstall",
    ];
    if tokens.iter().any(|t| RISKY_SINGLE_TOKENS.contains(t)) {
        return true;
    }
    const RISKY_PHRASES: &[&str] = &[
        "sign out",
        "log out",
        "close window",
        "shut down",
        "empty trash",
    ];
    RISKY_PHRASES.iter().any(|p| norm.contains(p))
}

/// Returns `true` if a runner-up candidate is close enough in confidence to `best` that
/// auto-clicking could pick the wrong control (downgrade to a 1-click Preview card instead).
pub fn is_ambiguous_match(
    best: &ResolvedVisualTarget,
    alternatives: &[ResolvedVisualTarget],
) -> bool {
    alternatives
        .first()
        .is_some_and(|runner_up| (best.confidence - runner_up.confidence) < AMBIGUITY_MIN_MARGIN)
}

/// Ultra-conservative linguistic gate for bare (no-verb) UI control commands like `"toggle sidebar"`.
///
/// Only short 2-4 word non-question phrases pass; single generic nouns (`"settings"`, `"diff"`),
/// questions, and conversational Ask prompts return `false` in ~0 ms without touching AX.
pub fn is_bare_ui_control_candidate(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('/') {
        return false;
    }
    if trimmed.contains(['?', ':', ';', '\n', '\r', ',']) {
        return false;
    }
    let cleaned = strip_wrapping_quotes(trimmed.trim_end_matches(['.', '!']).trim());
    if cleaned.is_empty() || cleaned.len() > 36 || cleaned.contains(['.', '!']) {
        return false;
    }
    let words: Vec<&str> = cleaned.split_whitespace().collect();
    if !(2..=4).contains(&words.len()) {
        return false;
    }
    let first = words[0].to_lowercase();
    const ASK_OR_PROSE_STARTERS: &[&str] = &[
        "what",
        "why",
        "how",
        "where",
        "when",
        "who",
        "which",
        "can",
        "could",
        "would",
        "should",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "will",
        "explain",
        "tell",
        "describe",
        "summarize",
        "analyze",
        "review",
        "check",
        "fix",
        "debug",
        "write",
        "draft",
        "translate",
        "define",
        "compare",
        "list",
        "help",
        "please",
        "hey",
        "hi",
        "hello",
        "thanks",
        "thank",
        "look",
        "read",
        "find",
        "search",
        "ask",
        "make",
        "give",
    ];
    if ASK_OR_PROSE_STARTERS.contains(&first.as_str()) {
        return false;
    }
    !looks_like_conversational_prose(cleaned)
}

/// Result of a strict live-AX bare-label match against the currently focused window.
#[derive(Debug, Clone)]
pub struct StrictAxMatch {
    pub target: ResolvedVisualTarget,
    /// Number of distinct clickable AX controls matching this exact normalized label.
    pub duplicate_count: usize,
    pub ax_element_count: usize,
    pub elapsed_ms: u64,
}

fn is_clickable_ax_role(role: &str) -> bool {
    matches!(
        role,
        "AXButton"
            | "AXToolbarButton"
            | "AXMenuItem"
            | "AXMenuButton"
            | "AXTab"
            | "AXCheckBox"
            | "AXRadioButton"
            | "AXPopUpButton"
            | "AXDisclosureTriangle"
    )
}

/// Match a bare UI command (e.g. `"toggle sidebar"`) strictly against **enabled, clickable** AX
/// controls whose title/description/help is a verbatim normalized match. Never matches static text,
/// text inputs, disabled controls, or partial substrings.
pub fn match_strict_ax_bare_command(raw: &str, elements: &[AxUiElement]) -> Option<StrictAxMatch> {
    if !is_bare_ui_control_candidate(raw) {
        return None;
    }
    let cleaned = strip_wrapping_quotes(raw.trim().trim_end_matches(['.', '!']).trim());
    let query = parse_target_query(cleaned);
    if query.normalized.is_empty() {
        return None;
    }

    let mut exact_hits: Vec<ResolvedVisualTarget> = Vec::new();
    for el in elements {
        if !el.enabled || el.w < 4.0 || el.h < 4.0 || !is_clickable_ax_role(&el.role) {
            continue;
        }
        let mut matched_label: Option<&str> = None;
        for candidate in [el.title.as_str(), el.description.as_str(), el.help.as_str()] {
            let trimmed = candidate.trim();
            if !trimmed.is_empty() && normalize_text(trimmed) == query.normalized {
                matched_label = Some(trimmed);
                break;
            }
        }
        let Some(label) = matched_label else {
            continue;
        };
        let rect = el.rect();
        let (cx, cy) = rect.center();
        exact_hits.push(ResolvedVisualTarget {
            label: label.to_string(),
            role: Some(el.role.clone()),
            tier: FastActionTier::Ax,
            confidence: 1.0,
            bounds: rect,
            center_x: cx,
            center_y: cy,
        });
    }

    if exact_hits.is_empty() {
        return None;
    }
    dedup_nearby_targets(&mut exact_hits, 12.0);
    let duplicate_count = exact_hits.len();
    let target = exact_hits.into_iter().next()?;
    Some(StrictAxMatch {
        target,
        duplicate_count,
        ax_element_count: elements.len(),
        elapsed_ms: 0,
    })
}

/// Live AX-only probe (~20-40 ms, 0 MB RAM, zero screen capture) for conservative bare-label
/// action routing in the currently focused app window.
pub fn probe_strict_ax_bare_command(
    raw: &str,
    window_pid: Option<u32>,
    window_bounds: Option<ScreenRect>,
) -> Option<StrictAxMatch> {
    if !is_bare_ui_control_candidate(raw) {
        return None;
    }
    let pid = window_pid.filter(|&p| p > 0)?;
    let started = Instant::now();
    let mut elements = list_ax_interactive_elements(pid, 450);
    if let Some(win) = window_bounds {
        let in_win: Vec<AxUiElement> = elements
            .iter()
            .filter(|el| {
                let (cx, cy) = el.rect().center();
                win.contains_point(cx, cy, 8.0)
            })
            .cloned()
            .collect();
        if !in_win.is_empty() {
            elements = in_win;
        }
    }
    let mut matched = match_strict_ax_bare_command(raw, &elements)?;
    matched.elapsed_ms = started.elapsed().as_millis() as u64;
    Some(matched)
}

#[derive(Debug, Clone)]
struct ParsedQuery {
    normalized: String,
    tokens: Vec<String>,
    role_hint: Option<&'static str>,
}

fn parse_target_query(raw: &str) -> ParsedQuery {
    let mut cleaned = normalize_text(raw);
    for leading in ["the ", "a ", "an "] {
        if let Some(rest) = cleaned.strip_prefix(leading) {
            if !rest.is_empty() {
                cleaned = rest.to_string();
                break;
            }
        }
    }

    let role_suffixes: &[(&str, &str)] = &[
        (" button", "AXButton"),
        (" btn", "AXButton"),
        (" tab", "AXTab"),
        (" link", "AXLink"),
        (" checkbox", "AXCheckBox"),
        (" radio", "AXRadioButton"),
        (" menu", "AXMenu"),
        (" field", "AXTextField"),
        (" input", "AXTextField"),
        (" icon", "AXButton"),
    ];
    let mut role_hint = None;
    for &(suffix, ax_role) in role_suffixes {
        if let Some(rest) = cleaned.strip_suffix(suffix) {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                cleaned = trimmed.to_string();
                role_hint = Some(ax_role);
                break;
            }
        }
    }

    let tokens = cleaned
        .split_whitespace()
        .map(str::to_string)
        .collect::<Vec<_>>();
    ParsedQuery {
        normalized: cleaned,
        tokens,
        role_hint,
    }
}

fn normalize_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_alphanumeric() || ch == '#' || ch == '+' || ch == '.' || ch == '_' || ch == '-' {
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

fn score_label_match(query: &ParsedQuery, candidate_raw: &str) -> f32 {
    if query.normalized.is_empty() {
        return 0.0;
    }
    let cand = normalize_text(candidate_raw);
    if cand.is_empty() {
        return 0.0;
    }

    if cand == query.normalized {
        return 1.0;
    }

    let cand_tokens: Vec<&str> = cand.split_whitespace().collect();
    if cand_tokens.is_empty() {
        return 0.0;
    }

    // Whole-word prefix or exact token-slice match (e.g. "Submit" matching "Submit Form").
    if cand.starts_with(&format!("{} ", query.normalized)) {
        let ratio = (query.normalized.len() as f32 / cand.len() as f32).clamp(0.0, 1.0);
        return 0.86 + 0.08 * ratio;
    }
    if cand.ends_with(&format!(" {}", query.normalized))
        || cand.contains(&format!(" {} ", query.normalized))
    {
        let ratio = (query.normalized.len() as f32 / cand.len() as f32).clamp(0.0, 1.0);
        return 0.82 + 0.08 * ratio;
    }

    // All query tokens appear as exact or prefix tokens in candidate.
    if !query.tokens.is_empty() {
        let mut matched_exact = 0usize;
        let mut matched_prefix = 0usize;
        for qt in &query.tokens {
            if cand_tokens.iter().any(|ct| ct == qt) {
                matched_exact += 1;
            } else if qt.len() >= 3 && cand_tokens.iter().any(|ct| ct.starts_with(qt.as_str())) {
                matched_prefix += 1;
            }
        }
        let total = query.tokens.len();
        if matched_exact == total {
            let density = (total as f32 / cand_tokens.len() as f32).clamp(0.0, 1.0);
            return 0.80 + 0.10 * density;
        }
        if matched_exact + matched_prefix == total {
            let density = (total as f32 / cand_tokens.len() as f32).clamp(0.0, 1.0);
            return 0.74 + 0.08 * density;
        }
    }

    // Substring match for single-word identifiers (e.g. "settings" in "open_settings").
    if query.normalized.len() >= 4 && cand.contains(&query.normalized) {
        let ratio = (query.normalized.len() as f32 / cand.len() as f32).clamp(0.0, 1.0);
        return 0.68 + 0.14 * ratio;
    }

    // Dice bigram similarity fallback (handles minor OCR typos like "Settlngs" -> "Settings").
    let dice = dice_bigram_similarity(&query.normalized, &cand);
    if dice >= 0.62 {
        (dice * 0.88).clamp(0.0, 0.78)
    } else {
        0.0
    }
}

fn dice_bigram_similarity(a: &str, b: &str) -> f32 {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    if a_chars.len() < 2 || b_chars.len() < 2 {
        return if a == b { 1.0 } else { 0.0 };
    }
    let mut a_bi: Vec<(char, char)> = a_chars.windows(2).map(|w| (w[0], w[1])).collect();
    let mut b_bi: Vec<(char, char)> = b_chars.windows(2).map(|w| (w[0], w[1])).collect();
    a_bi.sort_unstable();
    b_bi.sort_unstable();

    let (mut i, mut j, mut overlap) = (0usize, 0usize, 0usize);
    while i < a_bi.len() && j < b_bi.len() {
        if a_bi[i] == b_bi[j] {
            overlap += 1;
            i += 1;
            j += 1;
        } else if a_bi[i] < b_bi[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    (2.0 * overlap as f32) / ((a_bi.len() + b_bi.len()) as f32)
}

fn ax_role_bonus(role: &str, role_hint: Option<&str>) -> f32 {
    let base = match role {
        "AXButton" | "AXLink" | "AXTab" | "AXMenuItem" | "AXMenuButton" | "AXToolbarButton" => 0.05,
        "AXCheckBox" | "AXRadioButton" | "AXPopUpButton" | "AXComboBox" | "AXSearchField"
        | "AXTextField" => 0.04,
        "AXRow" | "AXCell" => 0.02,
        "AXStaticText" => 0.0,
        _ => -0.01,
    };
    let hint_bonus = match role_hint {
        Some(hint) if role == hint || role.starts_with(hint) => 0.05,
        _ => 0.0,
    };
    base + hint_bonus
}

/// Rank interactive AX elements against a natural-language target query.
pub fn match_ax_elements(target: &str, elements: &[AxUiElement]) -> Vec<ResolvedVisualTarget> {
    let query = parse_target_query(target);
    if query.normalized.is_empty() {
        return Vec::new();
    }

    let mut ranked: Vec<(f32, ResolvedVisualTarget)> = Vec::new();
    for el in elements {
        if el.w < 4.0 || el.h < 4.0 {
            continue;
        }
        let candidates = [
            el.title.as_str(),
            el.description.as_str(),
            el.help.as_str(),
            el.value.as_str(),
        ];
        let mut best_text_score = 0.0f32;
        let mut matched_label = el.primary_label();
        for text in candidates {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            let s = score_label_match(&query, trimmed);
            if s > best_text_score {
                best_text_score = s;
                matched_label = trimmed;
            }
        }
        if best_text_score < SUGGEST_MIN_CONFIDENCE {
            continue;
        }

        let mut raw_score = best_text_score + ax_role_bonus(&el.role, query.role_hint);
        if !el.enabled {
            raw_score -= 0.35;
        }
        let clamped_conf = raw_score.clamp(0.0, 1.0);
        if clamped_conf < SUGGEST_MIN_CONFIDENCE {
            continue;
        }

        let rect = el.rect();
        let (cx, cy) = rect.center();
        ranked.push((
            raw_score,
            ResolvedVisualTarget {
                label: matched_label.to_string(),
                role: Some(el.role.clone()),
                tier: FastActionTier::Ax,
                confidence: clamped_conf,
                bounds: rect,
                center_x: cx,
                center_y: cy,
            },
        ));
    }

    ranked.sort_by(|a, b| {
        b.0.total_cmp(&a.0).then_with(|| {
            let area_a = a.1.bounds.width * a.1.bounds.height;
            let area_b = b.1.bounds.width * b.1.bounds.height;
            area_a.total_cmp(&area_b)
        })
    });
    let mut out: Vec<ResolvedVisualTarget> = ranked.into_iter().map(|(_, t)| t).collect();
    dedup_nearby_targets(&mut out, 12.0);
    out
}

/// Rank normalized Apple Vision OCR boxes against a target query and project them into logical
/// screen coordinates using `display_bounds`. Also stitches adjacent same-row boxes so multi-word
/// labels split by OCR (e.g. `"Sign"` + `"In"`) match cleanly.
pub fn match_ocr_boxes(
    target: &str,
    boxes: &[OcrTextBox],
    display_bounds: ScreenRect,
    window_filter: Option<ScreenRect>,
) -> Vec<ResolvedVisualTarget> {
    let query = parse_target_query(target);
    if query.normalized.is_empty() || boxes.is_empty() {
        return Vec::new();
    }

    let project = |b: &OcrTextBox| -> ScreenRect {
        ScreenRect {
            x: display_bounds.x + b.x * display_bounds.width,
            y: display_bounds.y + b.y * display_bounds.height,
            width: b.w * display_bounds.width,
            height: b.h * display_bounds.height,
        }
    };

    let mut candidates: Vec<(String, ScreenRect, f32)> = boxes
        .iter()
        .filter(|b| !b.text.trim().is_empty() && b.w > 0.0 && b.h > 0.0)
        .map(|b| (b.text.trim().to_string(), project(b), b.confidence))
        .collect();

    // Stitch adjacent same-row boxes (up to 3 boxes wide) when querying multi-word labels.
    if query.tokens.len() >= 2 && candidates.len() >= 2 {
        let mut sorted = candidates.clone();
        sorted.sort_by(|a, b| {
            let ay = a.1.y + a.1.height * 0.5;
            let by = b.1.y + b.1.height * 0.5;
            ay.total_cmp(&by).then_with(|| a.1.x.total_cmp(&b.1.x))
        });
        let mut stitched = Vec::new();
        for i in 0..sorted.len() {
            let mut text = sorted[i].0.clone();
            let mut rect = sorted[i].1;
            let mut min_conf = sorted[i].2;
            let base_cy = rect.y + rect.height * 0.5;
            let max_gap = (rect.height * 2.2).max(28.0);
            for next in sorted.iter().skip(i + 1).take(3) {
                let next_cy = next.1.y + next.1.height * 0.5;
                let y_tol = rect.height.max(next.1.height) * 0.65;
                if (next_cy - base_cy).abs() > y_tol {
                    continue;
                }
                let gap = next.1.x - (rect.x + rect.width);
                if gap < -8.0 || gap > max_gap {
                    continue;
                }
                text.push(' ');
                text.push_str(&next.0);
                let x0 = rect.x.min(next.1.x);
                let y0 = rect.y.min(next.1.y);
                let x1 = (rect.x + rect.width).max(next.1.x + next.1.width);
                let y1 = (rect.y + rect.height).max(next.1.y + next.1.height);
                rect = ScreenRect {
                    x: x0,
                    y: y0,
                    width: x1 - x0,
                    height: y1 - y0,
                };
                min_conf = min_conf.min(next.2);
                stitched.push((text.clone(), rect, min_conf));
            }
        }
        candidates.extend(stitched);
    }

    let score_set = |restrict_to_window: bool| -> Vec<ResolvedVisualTarget> {
        let mut out = Vec::new();
        for (text, rect, ocr_conf) in &candidates {
            let (cx, cy) = rect.center();
            if restrict_to_window {
                if let Some(win) = window_filter {
                    if !win.contains_point(cx, cy, 8.0) {
                        continue;
                    }
                }
            }
            let text_score = score_label_match(&query, text);
            if text_score < SUGGEST_MIN_CONFIDENCE {
                continue;
            }
            let conf = (text_score * (0.85 + 0.15 * ocr_conf.clamp(0.0, 1.0))).clamp(0.0, 0.99);
            if conf < SUGGEST_MIN_CONFIDENCE {
                continue;
            }
            out.push(ResolvedVisualTarget {
                label: text.clone(),
                role: None,
                tier: FastActionTier::Ocr,
                confidence: conf,
                bounds: *rect,
                center_x: cx,
                center_y: cy,
            });
        }
        out.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        dedup_nearby_targets(&mut out, 16.0);
        out
    };

    if window_filter.is_some() {
        let in_window = score_set(true);
        if !in_window.is_empty() {
            return in_window;
        }
    }
    score_set(false)
}

fn dedup_nearby_targets(items: &mut Vec<ResolvedVisualTarget>, radius: f64) {
    let mut kept: Vec<ResolvedVisualTarget> = Vec::with_capacity(items.len());
    for item in items.drain(..) {
        let dup = kept.iter().any(|k| {
            (k.center_x - item.center_x).abs() <= radius
                && (k.center_y - item.center_y).abs() <= radius
        });
        if !dup {
            kept.push(item);
        }
    }
    *items = kept;
}

/// Parse a VLM grounding JSON reply (`{"found":true,"x":0.5,"y":0.2,"label":"Settings","confidence":0.9}`)
/// and map normalized top-left coordinates onto `display_bounds`.
pub fn parse_vlm_grounding_json(
    raw_reply: &str,
    display_bounds: ScreenRect,
) -> Option<ResolvedVisualTarget> {
    let start = raw_reply.find('{')?;
    let end = raw_reply.rfind('}')?;
    if end <= start {
        return None;
    }
    let slice = &raw_reply[start..=end];
    #[derive(Deserialize)]
    struct VlmCoord {
        #[serde(default = "default_true")]
        found: bool,
        x: Option<f64>,
        y: Option<f64>,
        #[serde(default)]
        label: String,
        #[serde(default)]
        confidence: Option<f32>,
    }
    let parsed: VlmCoord = serde_json::from_str(slice).ok()?;
    if !parsed.found {
        return None;
    }
    let nx = parsed.x?;
    let ny = parsed.y?;
    if !(0.0..=1.0).contains(&nx) || !(0.0..=1.0).contains(&ny) {
        return None;
    }
    let conf = parsed.confidence.unwrap_or(0.75).clamp(0.0, 1.0);
    if conf < SUGGEST_MIN_CONFIDENCE {
        return None;
    }
    let cx = display_bounds.x + nx * display_bounds.width;
    let cy = display_bounds.y + ny * display_bounds.height;
    let box_size = 32.0;
    Some(ResolvedVisualTarget {
        label: if parsed.label.trim().is_empty() {
            "Visual target".to_string()
        } else {
            parsed.label.trim().to_string()
        },
        role: None,
        tier: FastActionTier::Vlm,
        confidence: conf,
        bounds: ScreenRect {
            x: cx - box_size * 0.5,
            y: cy - box_size * 0.5,
            width: box_size,
            height: box_size,
        },
        center_x: cx,
        center_y: cy,
    })
}

/// Run Apple Vision OCR spatial boxes on raw PNG/JPEG image bytes (macOS).
pub fn ocr_boxes_from_image_bytes(image_bytes: &[u8]) -> Vec<OcrTextBox> {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::vision_ocr_boxes(image_bytes)
            .and_then(|json| serde_json::from_str::<Vec<OcrTextBox>>(&json).ok())
            .unwrap_or_default()
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = image_bytes;
        Vec::new()
    }
}

/// List interactive AX elements in the focused window of `pid` (macOS).
pub fn list_ax_interactive_elements(pid: u32, max_nodes: i32) -> Vec<AxUiElement> {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::ax_list_interactive_elements(pid, max_nodes)
            .and_then(|json| serde_json::from_str::<Vec<AxUiElement>>(&json).ok())
            .unwrap_or_default()
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, max_nodes);
        Vec::new()
    }
}

/// Execute Tier 1 (macOS AX tree) -> Tier 2 (ScreenCaptureKit + Apple Vision OCR boxes)
/// locally with ~0 MB extra resident RAM.
pub fn resolve_visual_target_local(
    target: &str,
    window_pid: Option<u32>,
    window_bounds: Option<ScreenRect>,
    capture_for_vlm_on_miss: bool,
) -> LocalTargetResolution {
    let started = Instant::now();

    // Tier 1: Native AX tree on the focused app window (~20-50 ms).
    let ax_elements = window_pid
        .filter(|&pid| pid > 0)
        .map(|pid| list_ax_interactive_elements(pid, 450))
        .unwrap_or_default();
    let ax_element_count = ax_elements.len();
    let ax_matches = match_ax_elements(target, &ax_elements);

    if let Some(top) = ax_matches.first() {
        if top.confidence >= AUTO_EXECUTE_MIN_CONFIDENCE {
            return LocalTargetResolution {
                best: Some(top.clone()),
                alternatives: ax_matches.into_iter().skip(1).take(4).collect(),
                ax_element_count,
                ocr_box_count: 0,
                elapsed_ms: started.elapsed().as_millis() as u64,
                display_bounds: None,
                captured_jpeg: None,
            };
        }
    }

    // Tier 2: ScreenCaptureKit + Apple Vision OCR spatial boxes (~80-150 ms).
    #[cfg(target_os = "macos")]
    let (ocr_box_count, ocr_matches, display_bounds, captured_jpeg) = {
        let mut ocr_box_count = 0usize;
        let mut ocr_matches = Vec::new();
        let mut display_bounds = None;
        let mut captured_jpeg = None;
        let probe_pt = window_bounds.map(ScreenRect::center);
        if let Some((dx, dy, dw, dh)) = crate::macos_ffi::display_bounds_for_point(probe_pt) {
            let drect = ScreenRect {
                x: dx,
                y: dy,
                width: dw,
                height: dh,
            };
            display_bounds = Some(drect);
            if let Some(raw) = crate::macos_ffi::macos_capture_display_bgra(probe_pt, 1600) {
                let rgb = bgra_to_rgb_packed(
                    raw.as_bytes(),
                    raw.width() as usize,
                    raw.height() as usize,
                    raw.bytes_per_row(),
                    raw.is_bgra(),
                );
                if let Some(jpeg) =
                    crate::macos_ffi::macos_encode_rgb_jpeg(&rgb, raw.width(), raw.height(), 82)
                {
                    let boxes = ocr_boxes_from_image_bytes(&jpeg);
                    ocr_box_count = boxes.len();
                    ocr_matches = match_ocr_boxes(target, &boxes, drect, window_bounds);
                    if capture_for_vlm_on_miss {
                        captured_jpeg = Some(jpeg);
                    }
                }
            }
        }
        (ocr_box_count, ocr_matches, display_bounds, captured_jpeg)
    };
    #[cfg(not(target_os = "macos"))]
    let (ocr_box_count, ocr_matches, display_bounds, captured_jpeg) = {
        let _ = (window_bounds, capture_for_vlm_on_miss);
        (0usize, Vec::new(), None, None)
    };

    // Merge AX and OCR candidates by confidence.
    let mut combined = ax_matches;
    combined.extend(ocr_matches);
    combined.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    dedup_nearby_targets(&mut combined, 14.0);

    let best = combined.first().cloned();
    let alternatives = combined.into_iter().skip(1).take(4).collect();

    LocalTargetResolution {
        best,
        alternatives,
        ax_element_count,
        ocr_box_count,
        elapsed_ms: started.elapsed().as_millis() as u64,
        display_bounds,
        captured_jpeg,
    }
}

#[cfg(target_os = "macos")]
fn bgra_to_rgb_packed(
    src: &[u8],
    width: usize,
    height: usize,
    bytes_per_row: usize,
    is_bgra: bool,
) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        let row_start = y * bytes_per_row;
        let row_end = (row_start + width * 4).min(src.len());
        if row_start >= row_end {
            break;
        }
        for px in src[row_start..row_end].as_chunks::<4>().0 {
            if is_bgra {
                rgb.push(px[2]);
                rgb.push(px[1]);
                rgb.push(px[0]);
            } else {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            }
        }
    }
    rgb
}

/// Encode raw image bytes (e.g. JPEG from Tier 2) as standard base64 for Tier 3 VLM grounding.
pub fn encode_jpeg_base64(bytes: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Perform a native OS click at logical screen coordinates `(x, y)`.
pub fn execute_click_at(
    target_pid: Option<u32>,
    x: f64,
    y: f64,
    button: MouseButtonKind,
    click_count: u8,
) -> bool {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::macos_click_point(
            target_pid,
            x,
            y,
            button == MouseButtonKind::Right,
            click_count,
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (target_pid, x, y, button, click_count);
        false
    }
}

/// Perform a native OS scroll wheel event at logical screen coordinates `(x, y)`.
pub fn execute_scroll_at(target_pid: Option<u32>, x: f64, y: f64, delta_lines: i32) -> bool {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::macos_scroll_at_point(target_pid, x, y, delta_lines)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (target_pid, x, y, delta_lines);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fast_action_commands_without_hijacking_questions() {
        assert_eq!(
            parse_fast_action_command("click Submit."),
            Some(FastActionCommand::Click {
                target: "Submit".to_string(),
                button: MouseButtonKind::Left,
                click_count: 1,
                dry_run: false,
            })
        );
        assert_eq!(
            parse_fast_action_command("double click README.md"),
            Some(FastActionCommand::Click {
                target: "README.md".to_string(),
                button: MouseButtonKind::Left,
                click_count: 2,
                dry_run: false,
            })
        );
        assert_eq!(
            parse_fast_action_command("right click \"Merge pull request\""),
            Some(FastActionCommand::Click {
                target: "Merge pull request".to_string(),
                button: MouseButtonKind::Right,
                click_count: 1,
                dry_run: false,
            })
        );
        assert_eq!(
            parse_fast_action_command("/find Settings"),
            Some(FastActionCommand::Click {
                target: "Settings".to_string(),
                button: MouseButtonKind::Left,
                click_count: 1,
                dry_run: true,
            })
        );
        // Bare "find ..." without slash must NOT hijack normal coding/Ask queries.
        assert_eq!(
            parse_fast_action_command("find the memory leak in auth.rs"),
            None
        );
        assert_eq!(parse_fast_action_command("find Settings"), None);
        assert_eq!(
            parse_fast_action_command("scroll down 10"),
            Some(FastActionCommand::Scroll {
                delta_lines: -10,
                dry_run: false,
            })
        );
        assert_eq!(
            parse_fast_action_command("/scroll up"),
            Some(FastActionCommand::Scroll {
                delta_lines: 6,
                dry_run: false,
            })
        );

        // Normal Q&A questions must NEVER be hijacked.
        assert_eq!(parse_fast_action_command("Click Submit?"), None);
        assert_eq!(
            parse_fast_action_command("click here if you want to explain why this failed"),
            None
        );
        assert_eq!(
            parse_fast_action_command("What am I looking at on this page?"),
            None
        );
    }

    #[test]
    fn matches_ax_elements_with_role_priority_and_disabled_penalty() {
        let elements = vec![
            AxUiElement {
                role: "AXStaticText".into(),
                title: "Submit".into(),
                description: String::new(),
                help: String::new(),
                value: String::new(),
                x: 100.0,
                y: 200.0,
                w: 80.0,
                h: 20.0,
                enabled: true,
            },
            AxUiElement {
                role: "AXButton".into(),
                title: "Submit".into(),
                description: String::new(),
                help: String::new(),
                value: String::new(),
                x: 300.0,
                y: 400.0,
                w: 90.0,
                h: 32.0,
                enabled: true,
            },
            AxUiElement {
                role: "AXButton".into(),
                title: "Submit".into(),
                description: String::new(),
                help: String::new(),
                value: String::new(),
                x: 500.0,
                y: 400.0,
                w: 90.0,
                h: 32.0,
                enabled: false,
            },
        ];

        let hits = match_ax_elements("the Submit button", &elements);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].role.as_deref(), Some("AXButton"));
        assert!((hits[0].center_x - 345.0).abs() < 1e-6);
        assert!((hits[0].center_y - 416.0).abs() < 1e-6);
        assert!(hits[0].confidence >= AUTO_EXECUTE_MIN_CONFIDENCE);
    }

    #[test]
    fn matches_ocr_boxes_with_multi_monitor_origin_and_row_stitching() {
        // Secondary display mounted to the left of main display (negative x origin).
        let display = ScreenRect {
            x: -1440.0,
            y: 0.0,
            width: 1440.0,
            height: 900.0,
        };
        let boxes = vec![
            OcrTextBox {
                text: "Sign".into(),
                confidence: 0.98,
                x: 0.50,
                y: 0.20,
                w: 0.04,
                h: 0.03,
            },
            OcrTextBox {
                text: "In".into(),
                confidence: 0.97,
                x: 0.545,
                y: 0.20,
                w: 0.025,
                h: 0.03,
            },
            OcrTextBox {
                text: "Cancel".into(),
                confidence: 0.99,
                x: 0.10,
                y: 0.20,
                w: 0.05,
                h: 0.03,
            },
        ];

        let hits = match_ocr_boxes("Sign In", &boxes, display, None);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].label, "Sign In");
        assert_eq!(hits[0].tier, FastActionTier::Ocr);
        assert!(hits[0].confidence >= AUTO_EXECUTE_MIN_CONFIDENCE);
        // Combined normalized x range [0.50 .. 0.57] -> center 0.535 * 1440 - 1440 = -669.6
        assert!((hits[0].center_x - (-669.6)).abs() < 1.0);
    }

    #[test]
    fn parses_vlm_grounding_json_and_maps_coordinates() {
        let display = ScreenRect {
            x: 0.0,
            y: 0.0,
            width: 1512.0,
            height: 982.0,
        };
        let raw = r#"```json
{"found": true, "x": 0.95, "y": 0.05, "label": "Settings gear", "confidence": 0.91}
```"#;
        let hit = parse_vlm_grounding_json(raw, display).expect("should parse VLM JSON");
        assert_eq!(hit.tier, FastActionTier::Vlm);
        assert_eq!(hit.label, "Settings gear");
        assert!((hit.center_x - 1436.4).abs() < 0.2);
        assert!((hit.center_y - 49.1).abs() < 0.2);
    }

    #[test]
    fn parses_explicit_act_mode_inputs_without_verb_prefix() {
        // Bare target label defaults to left click respecting dry_run_default.
        assert_eq!(
            parse_explicit_fast_action("Toggle sidebar", true),
            Some(FastActionCommand::Click {
                target: "Toggle sidebar".into(),
                button: MouseButtonKind::Left,
                click_count: 1,
                dry_run: true,
            })
        );
        assert_eq!(
            parse_explicit_fast_action("Toggle sidebar", false),
            Some(FastActionCommand::Click {
                target: "Toggle sidebar".into(),
                button: MouseButtonKind::Left,
                click_count: 1,
                dry_run: false,
            })
        );
        // Explicit verb still works, and Preview mode (dry_run_default = true) keeps it safe.
        assert_eq!(
            parse_explicit_fast_action("click Submit", true),
            Some(FastActionCommand::Click {
                target: "Submit".into(),
                button: MouseButtonKind::Left,
                click_count: 1,
                dry_run: true,
            })
        );
        assert_eq!(
            parse_explicit_fast_action("double click README.md", false),
            Some(FastActionCommand::Click {
                target: "README.md".into(),
                button: MouseButtonKind::Left,
                click_count: 2,
                dry_run: false,
            })
        );
        assert_eq!(
            parse_explicit_fast_action("scroll down", false),
            Some(FastActionCommand::Scroll {
                delta_lines: -6,
                dry_run: false,
            })
        );
        assert_eq!(parse_explicit_fast_action("   ", false), None);
    }

    #[test]
    fn conservative_risky_target_and_ambiguity_guards_protect_auto_click() {
        assert!(is_risky_action_target("Delete branch"));
        assert!(is_risky_action_target("Send"));
        assert!(is_risky_action_target("Submit Form"));
        assert!(is_risky_action_target("Merge pull request"));
        assert!(is_risky_action_target("Sign Out"));
        assert!(!is_risky_action_target("Toggle sidebar"));
        assert!(!is_risky_action_target("New tab"));
        assert!(!is_risky_action_target("Show inspector"));

        let top = ResolvedVisualTarget {
            label: "Open".into(),
            role: Some("AXButton".into()),
            tier: FastActionTier::Ax,
            confidence: 0.92,
            bounds: ScreenRect {
                x: 0.0,
                y: 0.0,
                width: 40.0,
                height: 20.0,
            },
            center_x: 20.0,
            center_y: 10.0,
        };
        let close_alt = ResolvedVisualTarget {
            confidence: 0.86,
            center_x: 120.0,
            ..top.clone()
        };
        let distant_alt = ResolvedVisualTarget {
            confidence: 0.70,
            center_x: 120.0,
            ..top.clone()
        };
        assert!(is_ambiguous_match(&top, &[close_alt]));
        assert!(!is_ambiguous_match(&top, &[distant_alt]));
        assert!(!is_ambiguous_match(&top, &[]));
    }

    #[test]
    fn bare_ui_control_candidate_and_strict_ax_matcher_are_very_conservative() {
        // Allowed short 2-4 word control names:
        assert!(is_bare_ui_control_candidate("Toggle sidebar"));
        assert!(is_bare_ui_control_candidate("toggle sidebar."));
        assert!(is_bare_ui_control_candidate("New chat"));
        assert!(is_bare_ui_control_candidate("Show diff panel"));

        // Rejected single words, questions, Ask verbs, and long sentences:
        assert!(!is_bare_ui_control_candidate("settings"));
        assert!(!is_bare_ui_control_candidate("Toggle sidebar?"));
        assert!(!is_bare_ui_control_candidate("how do I toggle sidebar"));
        assert!(!is_bare_ui_control_candidate("explain toggle sidebar"));
        assert!(!is_bare_ui_control_candidate("check sidebar state"));
        assert!(!is_bare_ui_control_candidate("toggle the left sidebar panel right now"));

        let elements = vec![
            AxUiElement {
                role: "AXStaticText".into(),
                title: "Toggle sidebar".into(),
                description: String::new(),
                help: String::new(),
                value: String::new(),
                x: 10.0,
                y: 10.0,
                w: 80.0,
                h: 20.0,
                enabled: true,
            },
            AxUiElement {
                role: "AXButton".into(),
                title: "Toggle sidebar".into(),
                description: String::new(),
                help: String::new(),
                value: String::new(),
                x: 200.0,
                y: 20.0,
                w: 28.0,
                h: 28.0,
                enabled: false,
            },
            AxUiElement {
                role: "AXButton".into(),
                title: "Toggle sidebar".into(),
                description: String::new(),
                help: String::new(),
                value: String::new(),
                x: 400.0,
                y: 20.0,
                w: 28.0,
                h: 28.0,
                enabled: true,
            },
        ];

        // Matches ONLY the enabled AXButton, ignoring AXStaticText and disabled AXButton.
        let hit = match_strict_ax_bare_command("toggle sidebar", &elements)
            .expect("should match exact enabled AXButton");
        assert_eq!(hit.duplicate_count, 1);
        assert!((hit.target.center_x - 414.0).abs() < 1e-6);

        // Partial substring must NEVER match in strict bare mode.
        assert!(match_strict_ax_bare_command("toggle side", &elements).is_none());

        // Duplicate enabled buttons are flagged so the router downgrades to Preview confirmation.
        let mut dup_elements = elements;
        dup_elements.push(AxUiElement {
            role: "AXButton".into(),
            title: "Toggle sidebar".into(),
            description: String::new(),
            help: String::new(),
            value: String::new(),
            x: 600.0,
            y: 20.0,
            w: 28.0,
            h: 28.0,
            enabled: true,
        });
        let dup_hit = match_strict_ax_bare_command("toggle sidebar", &dup_elements)
            .expect("should report duplicate count");
        assert_eq!(dup_hit.duplicate_count, 2);
    }

    #[test]
    fn parse_fast_action_command_does_not_panic_on_unicode_case_fold_shrink() {
        // Kelvin sign U+212A (3 UTF-8 bytes) lowercases to ASCII 'k' (1 byte).
        // Previously `lower.starts_with("click ")` matched and sliced `body[6..]` mid-codepoint.
        assert!(parse_fast_action_command("clic\u{212A} Submit").is_none());
        assert!(parse_fast_action_command("/find\u{212A} button").is_none());
        // Normal mixed-case ASCII prefixes continue to parse cleanly.
        assert_eq!(
            parse_fast_action_command("CLICK Submit"),
            Some(FastActionCommand::Click {
                target: "Submit".to_string(),
                button: MouseButtonKind::Left,
                click_count: 1,
                dry_run: false,
            })
        );
    }
}
