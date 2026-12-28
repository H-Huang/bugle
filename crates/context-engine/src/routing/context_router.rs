use serde::{Deserialize, Serialize};
use shared_types::ActiveWindowInfo;
use std::collections::{HashMap, HashSet};
use std::time::Duration;

/// Stable key identifying a window/page context for recency tracking and delta deduplication.
pub fn window_context_key(win: &ActiveWindowInfo) -> String {
    if let Some(ck) = win.context_key.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return ck.to_lowercase();
    }
    if let Some(url) = win.url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        // Normalize URL down to scheme+host+path (drop volatile query/hash noise)
        let base = url.split(['?', '#']).next().unwrap_or(url);
        return format!("{}::{}", win.app_name.trim().to_lowercase(), base.to_lowercase());
    }
    format!(
        "{}::{}",
        win.app_name.trim().to_lowercase(),
        win.window_title.trim().to_lowercase()
    )
}

/// Compact human-friendly display label for a window badge (e.g. `Chrome · localhost:5173`).
pub fn window_display_label(win: &ActiveWindowInfo) -> String {
    let app = win.app_name.trim();
    let app_short = match app {
        "Google Chrome" => "Chrome",
        "Visual Studio Code" => "VS Code",
        "Microsoft Edge" => "Edge",
        other if !other.is_empty() => other,
        _ => "Focused App",
    };

    if let Some(url) = win.url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let stripped = url
            .strip_prefix("https://")
            .or_else(|| url.strip_prefix("http://"))
            .unwrap_or(url);
        let short_url: String = stripped.split(['?', '#']).next().unwrap_or(stripped).chars().take(36).collect();
        if !short_url.is_empty() {
            return format!("{app_short} · {short_url}");
        }
    }

    if let Some(ctx) = win.context_label.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if !ctx.eq_ignore_ascii_case(app) {
            let short: String = ctx.chars().take(32).collect();
            return format!("{app_short} · {short}");
        }
    }

    let title = win.window_title.trim();
    if !title.is_empty() && !title.eq_ignore_ascii_case(app) {
        let short: String = title.chars().take(30).collect();
        return format!("{app_short} · {short}");
    }

    app_short.to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RecentWindowEntry {
    pub id: String,
    pub key: String,
    pub label: String,
    pub window: ActiveWindowInfo,
    pub last_seen_ms: u64,
}

/// Bounded ring buffer of recently focused non-HUD windows so the local context router can
/// disambiguate prompts referring to a recently visited app (e.g., Chrome `localhost:5173`
/// while typing in Orca).
#[derive(Debug, Clone)]
pub struct RecentWindowBuffer {
    max_entries: usize,
    next_id: u64,
    entries: Vec<RecentWindowEntry>,
}

impl Default for RecentWindowBuffer {
    fn default() -> Self {
        Self::new(6)
    }
}

impl RecentWindowBuffer {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            next_id: 1,
            entries: Vec::new(),
        }
    }

    /// Record a non-redacted focused window. Moves existing matching windows to the front.
    pub fn record(&mut self, window: ActiveWindowInfo, now_ms: u64) {
        if window.app_name.trim().is_empty() {
            return;
        }
        let key = window_context_key(&window);
        let label = window_display_label(&window);

        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            let mut existing = self.entries.remove(pos);
            existing.window = window;
            existing.label = label;
            existing.last_seen_ms = now_ms;
            self.entries.insert(0, existing);
            return;
        }

        let id = format!("w{}", self.next_id);
        self.next_id += 1;
        self.entries.insert(
            0,
            RecentWindowEntry {
                id,
                key,
                label,
                window,
                last_seen_ms: now_ms,
            },
        );
        if self.entries.len() > self.max_entries {
            self.entries.truncate(self.max_entries);
        }
    }

    pub fn list(&self) -> Vec<RecentWindowEntry> {
        self.entries.clone()
    }

    pub fn find_by_id(&self, id: &str) -> Option<&RecentWindowEntry> {
        self.entries.iter().find(|e| e.id == id)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SentContextRecord {
    pub window_key: String,
    pub sent_at_ms: u64,
    pub image_hash: Option<u64>,
    pub had_screenshot: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SentContextTracker {
    by_target: HashMap<String, SentContextRecord>,
}

impl SentContextTracker {
    pub fn record(&mut self, target_key: &str, record: SentContextRecord) {
        self.by_target.insert(target_key.to_string(), record);
    }

    pub fn get(&self, target_key: &str) -> Option<&SentContextRecord> {
        self.by_target.get(target_key)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ContextWindowChoice {
    None,
    Focused,
    Hud,
    Recent {
        #[serde(rename = "windowId")]
        window_id: String,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum TranscriptAttachment {
    None,
    Flagged,
    Recent,
    Full,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum ContextRoutingSource {
    UserOverride,
    LocalRules,
    LocalOllama,
}

/// Optional explicit user override from the `PromptBar` context chip.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ContextOverride {
    /// `"auto"` (default), `"focused"`, `"hud"`, `"none"`, or `"recent:<windowId>"`
    pub mode: String,
    /// Optional explicit screenshot override when not `"auto"`.
    pub force_screenshot: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextRouteInput {
    pub prompt: String,
    /// `"input"`, `"ask"`, or `"call"` (Record mode)
    pub hud_mode: String,
    pub focused_window: Option<ActiveWindowInfo>,
    pub recent_windows: Vec<RecentWindowEntry>,
    pub now_ms: u64,
    pub flagged_count: usize,
    pub has_transcripts: bool,
    pub transcript_tail: Option<String>,
    pub open_agent_sessions: Vec<String>,
    pub last_sent: Option<SentContextRecord>,
    pub screen_changed_since_last_send: bool,
    pub user_override: Option<ContextOverride>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ContextDecision {
    pub window: ContextWindowChoice,
    pub window_label: Option<String>,
    pub attach_page_header: bool,
    pub attach_screenshot: bool,
    pub attach_context_json: bool,
    pub transcript: TranscriptAttachment,
    pub suggested_session: Option<String>,
    pub confidence: f32,
    /// True when the local rules faced a multi-window or semantic ambiguity worth refining
    /// with an optional local Ollama micro-model.
    pub ambiguous: bool,
    pub reason: String,
    pub source: ContextRoutingSource,
}

const HUD_SELF_PHRASES: &[&str] = &[
    "computer hud",
    "the hud",
    "my hud",
    "hud ui",
    "hud top bar",
    "this hud",
    "record mode",
    "recording mode",
    "recording is jittery",
    "recording jitter",
    "ask section",
    "ask mode",
    "input mode",
    "prompt bar",
    "deep-dive reader",
    "deep dive reader",
    "settings drawer",
    "call copilot",
    "activity log",
    "dictation card",
    "flagged breakdown",
];

/// Strong visual/deictic cues that unambiguously indicate the user is referring to UI on screen
/// (safe to trigger auto-context even on a single match in Input mode).
const STRONG_VISUAL_UI_PHRASES: &[&str] = &[
    "this page",
    "this screen",
    "on screen",
    "on this app",
    "on my current app",
    "current page",
    "current app",
    "look at",
    "screenshot",
    "snap",
    "top bar",
    "sidebar",
    "navbar",
    "nav bar",
    "toolbar",
    "layout",
    "ui",
    "ux",
    "css",
    "styling",
    "padding",
    "margin",
    "spacing",
    "alignment",
    "aligned",
    "misaligned",
    "clipped",
    "clipping",
    "cut off",
    "overflow",
    "overlapping",
    "jittery",
    "jitter",
    "flicker",
    "scrollbar",
    "dark mode",
    "responsive",
    "looks weird",
    "messed up",
    "looks broken",
    "visual",
];

const VISUAL_UI_PHRASES: &[&str] = &[
    "this page",
    "this screen",
    "on screen",
    "on this app",
    "on my current app",
    "current page",
    "current app",
    "look at",
    "screenshot",
    "snap",
    "top bar",
    "sidebar",
    "navbar",
    "nav bar",
    "toolbar",
    "header",
    "footer",
    "button",
    "icon",
    "logo",
    "badge",
    "pill",
    "dropdown",
    "modal",
    "dialog",
    "tooltip",
    "layout",
    "ui",
    "ux",
    "css",
    "styling",
    "padding",
    "margin",
    "spacing",
    "alignment",
    "aligned",
    "misaligned",
    "clipped",
    "clipping",
    "cut off",
    "overflow",
    "overlapping",
    "jittery",
    "jitter",
    "flicker",
    "scroll",
    "scrollbar",
    "color",
    "contrast",
    "font",
    "dark mode",
    "responsive",
    "looks weird",
    "messed up",
    "looks broken",
    "visual",
    "render",
    "rendering",
    "chart",
    "table",
    "card",
];

const EXPLICIT_RESNAP_PHRASES: &[&str] = &[
    "screenshot",
    "re-snap",
    "resnap",
    "look again",
    "look at",
    "new screenshot",
    "right now",
    "updated screen",
];

const APP_RELATIVE_PHRASES: &[&str] = &[
    "this app",
    "this tab",
    "this window",
    "this error",
    "this bug",
    "this pr",
    "this repo",
    "this issue",
    "fix it",
    "fix this",
    "what's wrong",
    "whats wrong",
    "why is this",
    "why is it",
    "failing",
    "broken",
    "crash",
    "403",
    "404",
    "500",
    "exception",
    "stack trace",
];

const TRANSCRIPT_PHRASES: &[&str] = &[
    "transcript",
    "recording",
    "what did they say",
    "what did he say",
    "what did she say",
    "what was said",
    "summarize",
    "summary",
    "recap",
    "action items",
    "takeaways",
    "flagged",
    "on the call",
    "in the meeting",
    "from the call",
    "speaker",
];

const FULL_TRANSCRIPT_PHRASES: &[&str] = &[
    "full transcript",
    "entire recording",
    "whole recording",
    "summarize",
    "summary",
    "recap",
    "action items",
    "everything they said",
];

const SELF_CONTAINED_STARTERS: &[&str] = &[
    "write a ",
    "explain ",
    "what is a ",
    "what is the difference",
    "how do i ",
    "how does ",
    "convert ",
    "generate a regex",
    "write a regex",
    "refactor ",
    "add a unit test",
    "add unit tests",
];

const STOP_WORDS: &[&str] = &[
    "the", "and", "for", "with", "this", "that", "from", "into", "your", "have", "what", "when",
    "where", "about", "there", "their", "make", "want", "need", "should", "could", "would", "page",
    "app", "window", "screen", "mode", "main", "http", "https", "www", "com", "org", "net", "fix",
];

fn contains_phrase(haystack_lower: &str, phrase: &str) -> bool {
    if phrase.contains(' ') || phrase.contains('-') {
        haystack_lower.contains(phrase)
    } else {
        // Word-boundary check so "ui" doesn't match "build" or "quick"
        haystack_lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| tok == phrase)
    }
}

#[inline]
fn contains_phrase_with_words(
    haystack_lower: &str,
    words: &HashSet<&str>,
    phrase: &str,
) -> bool {
    if phrase.contains(' ') || phrase.contains('-') {
        haystack_lower.contains(phrase)
    } else {
        words.contains(phrase)
    }
}

fn tokenize_words_borrowed(lower: &str) -> HashSet<&str> {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .collect()
}

fn tokenize_meaningful_borrowed(lower: &str) -> HashSet<&str> {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|tok| tok.len() >= 3 && !STOP_WORDS.contains(tok))
        .collect()
}

fn tokenize_meaningful(text: &str) -> HashSet<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|tok| tok.len() >= 3 && !STOP_WORDS.contains(tok))
        .map(str::to_string)
        .collect()
}

fn score_window_against_prompt(
    prompt_lower: &str,
    prompt_words: &HashSet<&str>,
    prompt_tokens: &HashSet<&str>,
    entry: &RecentWindowEntry,
    now_ms: u64,
    is_focused: bool,
) -> f32 {
    let mut score = 0.0f32;
    let app_lower = entry.window.app_name.trim().to_lowercase();
    let app_short = match app_lower.as_str() {
        "google chrome" => "chrome",
        "visual studio code" => "vscode",
        "microsoft edge" => "edge",
        other => other,
    };

    if (!app_short.is_empty() && contains_phrase_with_words(prompt_lower, prompt_words, app_short))
        || (!app_lower.is_empty() && contains_phrase_with_words(prompt_lower, prompt_words, &app_lower))
    {
        score += 5.0;
    }

    if let Some(url) = entry.window.url.as_deref() {
        let url_lower = url.to_ascii_lowercase();
        if url_lower.contains("localhost")
            && contains_phrase_with_words(prompt_lower, prompt_words, "localhost")
        {
            score += 4.5;
        }
        let mut matched: Vec<&str> = Vec::new();
        for tok in url_lower.split(|c: char| !c.is_ascii_alphanumeric()) {
            if tok.len() >= 3 && prompt_tokens.contains(tok) && !matched.contains(&tok) {
                matched.push(tok);
            }
        }
        score += (matched.len() as f32) * 2.2;
    }

    let title_lower = entry.window.window_title.to_ascii_lowercase();
    let ctx_lower = entry
        .window
        .context_label
        .as_deref()
        .map(str::to_ascii_lowercase);
    let mut meta_matched: Vec<&str> = Vec::new();
    for tok in title_lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok.len() >= 3 && prompt_tokens.contains(tok) && !meta_matched.contains(&tok) {
            meta_matched.push(tok);
        }
    }
    if let Some(ctx) = ctx_lower.as_deref() {
        for tok in ctx.split(|c: char| !c.is_ascii_alphanumeric()) {
            if tok.len() >= 3 && prompt_tokens.contains(tok) && !meta_matched.contains(&tok) {
                meta_matched.push(tok);
            }
        }
    }
    score += (meta_matched.len() as f32) * 1.8;

    // Recency bonus only helps break ties when there is at least some match or focused bias
    let age_secs = now_ms.saturating_sub(entry.last_seen_ms) / 1000;
    if score > 0.0 {
        let recency = (1.0 - (age_secs as f32 / 180.0)).clamp(0.0, 1.0);
        score += recency * 0.8;
        if is_focused {
            score += 0.5;
        }
    }
    score
}

fn suggest_agent_session(
    prompt_lower: &str,
    target_window: &ContextWindowChoice,
    chosen_win: Option<&ActiveWindowInfo>,
    sessions: &[String],
) -> Option<String> {
    if sessions.is_empty() {
        return None;
    }
    if matches!(target_window, ContextWindowChoice::Hud) {
        if let Some(s) = sessions
            .iter()
            .find(|s| shared_types::brand::contains_self_app_name(s))
        {
            return Some(s.clone());
        }
    }
    let prompt_tokens = tokenize_meaningful_borrowed(prompt_lower);
    // Hoist window tokenization ONCE outside the sessions loop.
    let win_lower = chosen_win.map(|win| {
        format!(
            "{} {} {}",
            win.app_name,
            win.window_title,
            win.context_label.as_deref().unwrap_or("")
        )
        .to_ascii_lowercase()
    });
    let win_tokens: Option<HashSet<&str>> = win_lower
        .as_deref()
        .map(tokenize_meaningful_borrowed);

    let mut best: Option<(f32, &String)> = None;
    for s in sessions {
        let s_lower = s.to_ascii_lowercase();
        let mut matched_prompt: Vec<&str> = Vec::new();
        let mut matched_win: Vec<&str> = Vec::new();
        for tok in s_lower.split(|c: char| !c.is_ascii_alphanumeric()) {
            if tok.len() < 3 {
                continue;
            }
            if prompt_tokens.contains(tok) && !matched_prompt.contains(&tok) {
                matched_prompt.push(tok);
            }
            if let Some(ref wt) = win_tokens {
                if wt.contains(tok) && !matched_win.contains(&tok) {
                    matched_win.push(tok);
                }
            }
        }
        let score = (matched_prompt.len() as f32) * 3.0 + (matched_win.len() as f32) * 2.0;
        if score > 0.0 && best.is_none_or(|(b, _)| score > b) {
            best = Some((score, s));
        }
    }
    best.map(|(_, s)| s.clone())
}

fn has_explicit_code_file_ref(prompt: &str) -> bool {
    let exts = [
        ".rs", ".ts", ".tsx", ".js", ".jsx", ".py", ".go", ".css", ".html", ".json", ".toml",
        ".sql", ".md",
    ];
    prompt.split_whitespace().any(|word| {
        let clean = word.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '_' && c != '/');
        exts.iter().any(|ext| clean.ends_with(ext) && clean.len() > ext.len())
    })
}

fn decide_transcript_attachment(
    prompt_lower: &str,
    hud_mode: &str,
    flagged_count: usize,
    has_transcripts: bool,
) -> TranscriptAttachment {
    let mentions_full = FULL_TRANSCRIPT_PHRASES
        .iter()
        .any(|p| contains_phrase(prompt_lower, p));
    let mentions_transcript = TRANSCRIPT_PHRASES
        .iter()
        .any(|p| contains_phrase(prompt_lower, p));

    if mentions_full && has_transcripts {
        return TranscriptAttachment::Full;
    }
    if flagged_count > 0 {
        return TranscriptAttachment::Flagged;
    }
    if mentions_transcript && has_transcripts {
        return TranscriptAttachment::Recent;
    }
    if hud_mode == "call" && has_transcripts {
        return TranscriptAttachment::Recent;
    }
    TranscriptAttachment::None
}

/// Resolved default Subject App for a focused coding workspace (e.g., Orca/Cursor/Ghostty
/// working on `computer-hud` -> `Computer HUD`, or `webapp` -> `Chrome · localhost:3000`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct WorkspaceSubject {
    pub window: ContextWindowChoice,
    pub label: String,
    pub project: Option<String>,
    pub reason: String,
}

fn is_browser_window(win: &ActiveWindowInfo) -> bool {
    let app = win.app_name.trim().to_ascii_lowercase();
    let bundle = win
        .bundle_id
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let combined = format!("{app} {bundle}");
    [
        "chrome", "safari", "firefox", "arc", "brave", "edge", "dia", "zen", "opera", "vivaldi",
    ]
    .iter()
    .any(|b| combined.contains(b))
}

fn is_chat_or_mail_window(win: &ActiveWindowInfo) -> bool {
    let app = win.app_name.trim().to_ascii_lowercase();
    let bundle = win
        .bundle_id
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let combined = format!("{app} {bundle}");
    [
        "slack", "discord", "messages", "teams", "zoom", "telegram", "whatsapp", "signal", "mail",
        "outlook", "superhuman", "spark", "mimestream",
    ]
    .iter()
    .any(|k| combined.contains(k))
}

/// Returns `true` when the focused window is a local coding editor, terminal, or desktop AI
/// coding tool where auto-appending a slim `[HUD Context | ...]` trailer + local screenshot path
/// works natively. Excludes web browsers (where web chats cannot read local `/Users/...` paths)
/// and chat/email apps (Slack, Mail, Messages).
pub fn is_coding_agent_input_window(win: &ActiveWindowInfo) -> bool {
    if is_browser_window(win) {
        return false;
    }
    let app = win.app_name.trim().to_ascii_lowercase();
    let title = win.window_title.trim().to_ascii_lowercase();
    let bundle = win
        .bundle_id
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let app_bundle = format!("{app} {bundle}");

    const CODING_APPS: &[&str] = &[
        "orca",
        "antigravity",
        "cursor",
        "code",
        "windsurf",
        "zed",
        "xcode",
        "intellij",
        "pycharm",
        "webstorm",
        "goland",
        "clion",
        "rustrover",
        "neovim",
        "vim",
        "sublime",
        "terminal",
        "iterm",
        "warp",
        "alacritty",
        "kitty",
        "ghostty",
        "wezterm",
        "hyper",
        "tmux",
        "claude",
        "codex",
    ];
    if CODING_APPS.iter().any(|k| app_bundle.contains(k)) {
        return true;
    }

    // Generic Electron/Tauri desktop coding agent titles
    ["claude code", "codex", "antigravity", "copilot"]
        .iter()
        .any(|k| title.contains(k))
}

fn normalize_project_slug(raw: &str) -> Option<String> {
    let mut s = raw.trim();
    if s.is_empty() {
        return None;
    }
    // Strip trailing branch / status markers like "(main)" or "[feat]"
    for delim in [" (", " ["] {
        if let Some(idx) = s.find(delim) {
            s = s[..idx].trim();
        }
    }
    // If it looks like a filesystem path (`~/projects/computer-hud` or `/Users/dev/webapp`), take basename
    if s.contains('/') || s.contains('\\') {
        s = s
            .rsplit(['/', '\\'])
            .find(|seg| !seg.trim().is_empty())
            .unwrap_or("")
            .trim();
    }
    let clean = s.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_' && c != ' ');
    if clean.len() < 2 || !clean.chars().any(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    // Skip file names with code extensions (`PromptBar.tsx`, `lib.rs`, `Cargo.toml`)
    if has_explicit_code_file_ref(clean) {
        return None;
    }
    let lower = clean.to_ascii_lowercase();
    const NOISE: &[&str] = &[
        "zsh",
        "bash",
        "fish",
        "sh",
        "tmux",
        "orca",
        "cursor",
        "code",
        "visual studio code",
        "windsurf",
        "zed",
        "xcode",
        "terminal",
        "iterm",
        "iterm2",
        "ghostty",
        "warp",
        "wezterm",
        "alacritty",
        "kitty",
        "antigravity",
        "claude",
        "claude code",
        "codex",
        "home",
        "users",
        "desktop",
        "downloads",
        "documents",
        "untitled",
        "welcome",
        "settings",
        "main",
        "master",
    ];
    if NOISE.contains(&lower.as_str()) {
        return None;
    }
    Some(clean.to_string())
}

fn split_by_separators<'a>(input: &'a str, seps: &[&str]) -> Vec<&'a str> {
    let mut parts = vec![input];
    for sep in seps {
        parts = parts
            .into_iter()
            .flat_map(|chunk| chunk.split(sep))
            .collect();
    }
    parts
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

/// Extracts the active repository / project slug from ANY coding workspace window:
/// - Orca (`context_label`: `"computer-hud / main · Antigravity"` -> `"computer-hud"`)
/// - Cursor / VS Code / Zed (`window_title`: `"PromptBar.tsx — computer-hud"` -> `"computer-hud"`)
/// - JetBrains (`window_title`: `"computer-hud – lib.rs"` -> `"computer-hud"`)
/// - Terminal / Ghostty / iTerm / Warp (`window_title`: `"~/mycode/computer-hud"` or `"computer-hud — zsh"` -> `"computer-hud"`)
pub fn extract_workspace_project(win: &ActiveWindowInfo) -> Option<String> {
    if !is_coding_agent_input_window(win) {
        return None;
    }

    // 1. Enriched context label (e.g., Orca's `repo / branch · Agent`)
    if let Some(ctx) = win.context_label.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let head = split_by_separators(ctx, &[" · ", " — ", " | "])
            .into_iter()
            .next()
            .unwrap_or(ctx);
        let repo_part = head.split(" / ").next().unwrap_or(head).trim();
        if let Some(slug) = normalize_project_slug(repo_part) {
            return Some(slug);
        }
    }

    // 2. Window title parsing across IDEs & terminals
    let title = win.window_title.trim();
    if title.is_empty() {
        return None;
    }
    let parts = split_by_separators(title, &[" — ", " – ", " | ", " · ", " - "]);

    // Prefer explicit path segments first (e.g. `~/mycode/computer-hud`)
    for part in &parts {
        if part.contains('/') || part.contains('\\') {
            if let Some(slug) = normalize_project_slug(part) {
                return Some(slug);
            }
        }
    }
    // Otherwise check non-file segments (handles both `file.tsx — repo` and `repo – file.rs`)
    for part in &parts {
        if let Some(slug) = normalize_project_slug(part) {
            return Some(slug);
        }
    }
    None
}

fn compact_alnum_lower(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn is_local_dev_server_window(win: &ActiveWindowInfo) -> bool {
    if !is_browser_window(win) {
        return false;
    }
    let url = win.url.as_deref().unwrap_or("").to_ascii_lowercase();
    let title = win.window_title.to_ascii_lowercase();
    ["localhost", "127.0.0.1", "0.0.0.0", ".local"]
        .iter()
        .any(|needle| url.contains(needle) || title.contains(needle))
}

fn prompt_explicitly_names_window(prompt_lower: &str, win: &ActiveWindowInfo) -> bool {
    let app_lower = win.app_name.trim().to_ascii_lowercase();
    if app_lower.is_empty() {
        return false;
    }
    let app_short = match app_lower.as_str() {
        "visual studio code" => "vscode",
        "google chrome" => "chrome",
        "microsoft edge" => "edge",
        other => other,
    };
    contains_phrase(prompt_lower, app_short) || contains_phrase(prompt_lower, &app_lower)
}

/// Resolves the default **Subject App** for a focused coding workspace so UI/deictic prompts
/// capture the app being developed rather than the terminal/editor the user is typing into.
///
/// Works identically across Orca, Cursor, VS Code, Ghostty, Terminal, iTerm, Zed, JetBrains, etc.:
/// 1. Active workspace project matches Computer HUD (`computer-hud`) -> `Computer HUD`
/// 2. Recent non-coding window matching the active project's name/tokens -> that window
/// 3. Recent browser tab running a local dev server (`localhost` / `127.0.0.1`) -> that browser window
/// 4. Most recent non-coding preview window (excluding Slack/Mail/Messages) seen within 120s -> that window
pub fn resolve_workspace_subject(
    focused: Option<&ActiveWindowInfo>,
    recent_windows: &[RecentWindowEntry],
    now_ms: u64,
) -> Option<WorkspaceSubject> {
    let focused = focused?;
    if !is_coding_agent_input_window(focused) {
        return None;
    }

    let project = extract_workspace_project(focused);

    // 1. Self-app dogfooding match (e.g., workspace matching this app's name/slug in Orca, Cursor, VS Code, Ghostty...)
    if let Some(proj) = project.as_deref() {
        if shared_types::brand::is_self_workspace_name(proj) {
            return Some(WorkspaceSubject {
                window: ContextWindowChoice::Hud,
                label: shared_types::brand::APP_NAME.to_string(),
                project: Some(proj.to_string()),
                reason: format!("Workspace '{proj}' linked to {}", shared_types::brand::APP_NAME),
            });
        }
    }

    // Filter candidate recent preview windows (non-coding, non-chat/mail)
    let mut candidates: Vec<&RecentWindowEntry> = recent_windows
        .iter()
        .filter(|e| !is_coding_agent_input_window(&e.window) && !is_chat_or_mail_window(&e.window))
        .collect();
    candidates.sort_by_key(|a| std::cmp::Reverse(a.last_seen_ms));

    // 2. Match recent preview window against active workspace project name/tokens
    if let Some(proj) = project.as_deref() {
        let proj_compact = compact_alnum_lower(proj);
        let proj_tokens = tokenize_meaningful(proj);
        let mut best_match: Option<(usize, &RecentWindowEntry)> = None;
        for entry in &candidates {
            let meta = format!(
                "{} {} {}",
                entry.window.app_name,
                entry.window.window_title,
                entry.window.url.as_deref().unwrap_or("")
            );
            let mut score = 0usize;
            if proj_compact.len() >= 4 && compact_alnum_lower(&meta).contains(&proj_compact) {
                score += 10;
            }
            let meta_tokens = tokenize_meaningful(&meta);
            score += proj_tokens.intersection(&meta_tokens).count() * 3;
            if score > 0 && best_match.is_none_or(|(b, _)| score > b) {
                best_match = Some((score, *entry));
            }
        }
        if let Some((_, entry)) = best_match {
            return Some(WorkspaceSubject {
                window: ContextWindowChoice::Recent {
                    window_id: entry.id.clone(),
                },
                label: entry.label.clone(),
                project: Some(proj.to_string()),
                reason: format!("Workspace '{proj}' matched {}", entry.label),
            });
        }
    }

    // 3. Recent browser tab on a local dev server (`localhost`, `127.0.0.1`, `.local`)
    if let Some(dev_tab) = candidates
        .iter()
        .find(|e| is_local_dev_server_window(&e.window))
    {
        return Some(WorkspaceSubject {
            window: ContextWindowChoice::Recent {
                window_id: dev_tab.id.clone(),
            },
            label: dev_tab.label.clone(),
            project,
            reason: format!("Linked local dev server {}", dev_tab.label),
        });
    }

    // 4. Most recent non-coding preview window (e.g. Simulator, Figma, Chrome) seen within 120s
    if let Some(latest) = candidates
        .iter()
        .find(|e| now_ms.saturating_sub(e.last_seen_ms) <= 120_000)
    {
        return Some(WorkspaceSubject {
            window: ContextWindowChoice::Recent {
                window_id: latest.id.clone(),
            },
            label: latest.label.clone(),
            project,
            reason: format!("Linked recent preview window {}", latest.label),
        });
    }

    None
}

/// Stage 0: Pure-Rust sub-millisecond local context router (<0.1ms, zero API/network cost).
/// Decides which window (focused, recent background window, Computer HUD itself, or none),
/// whether a screenshot path is warranted, whether transcript/flags apply, and applies
/// delta-deduplication when the same unchanged screen was just sent.
pub fn route_context_local(input: &ContextRouteInput) -> ContextDecision {
    let prompt_trimmed = input.prompt.trim();
    let prompt_lower = prompt_trimmed.to_lowercase();
    let transcript = decide_transcript_attachment(
        &prompt_lower,
        &input.hud_mode,
        input.flagged_count,
        input.has_transcripts,
    );

    // 0. Honor explicit user chip override immediately.
    if let Some(ov) = input.user_override.as_ref() {
        let mode = ov.mode.trim();
        if mode != "auto" && !mode.is_empty() {
            return apply_user_override(input, ov, transcript);
        }
    }

    // Empty prompt (e.g. pressing Capture & Ask hotkey with no text) -> snap focused screen.
    if prompt_trimmed.is_empty() {
        let label = input.focused_window.as_ref().map(window_display_label);
        return ContextDecision {
            window: if input.focused_window.is_some() {
                ContextWindowChoice::Focused
            } else {
                ContextWindowChoice::None
            },
            window_label: label,
            attach_page_header: input.focused_window.is_some(),
            attach_screenshot: input.focused_window.is_some(),
            attach_context_json: input.focused_window.is_some(),
            transcript,
            suggested_session: suggest_agent_session(
                &prompt_lower,
                &ContextWindowChoice::Focused,
                input.focused_window.as_ref(),
                &input.open_agent_sessions,
            ),
            confidence: 0.95,
            ambiguous: false,
            reason: "Quick capture with no prompt".to_string(),
            source: ContextRoutingSource::LocalRules,
        };
    }

    let prompt_words = tokenize_words_borrowed(&prompt_lower);
    let prompt_tokens = tokenize_meaningful_borrowed(&prompt_lower);
    let hud_self_hits = HUD_SELF_PHRASES
        .iter()
        .filter(|p| contains_phrase_with_words(&prompt_lower, &prompt_words, p))
        .count()
        + usize::from(shared_types::brand::contains_self_app_name(&prompt_lower));
    let visual_hits = VISUAL_UI_PHRASES
        .iter()
        .filter(|p| contains_phrase_with_words(&prompt_lower, &prompt_words, p))
        .count();
    let strong_visual_hits = STRONG_VISUAL_UI_PHRASES
        .iter()
        .filter(|p| contains_phrase_with_words(&prompt_lower, &prompt_words, p))
        .count();
    let app_rel_hits = APP_RELATIVE_PHRASES
        .iter()
        .filter(|p| contains_phrase_with_words(&prompt_lower, &prompt_words, p))
        .count();
    let explicit_resnap = EXPLICIT_RESNAP_PHRASES
        .iter()
        .any(|p| contains_phrase_with_words(&prompt_lower, &prompt_words, p));
    let has_file_ref = has_explicit_code_file_ref(prompt_trimmed);
    let looks_self_contained = SELF_CONTAINED_STARTERS
        .iter()
        .any(|p| prompt_lower.starts_with(p));
    let workspace_subject = resolve_workspace_subject(
        input.focused_window.as_ref(),
        &input.recent_windows,
        input.now_ms,
    );
    let names_focused_app = input
        .focused_window
        .as_ref()
        .is_some_and(|w| prompt_explicitly_names_window(&prompt_lower, w));
    // In Input mode, require either a strong visual/deictic cue or >=2 visual cues so single
    // code-overlap words like "card" or "header" don't misfire during normal dictation.
    let visual_trigger = if input.hud_mode == "input" {
        strong_visual_hits > 0 || visual_hits >= 2 || explicit_resnap
    } else {
        visual_hits > 0 || explicit_resnap
    };

    // Score recent windows against prompt tokens to detect references to non-focused windows
    // (e.g., Chrome localhost:5173 while typing in Orca).
    let focused_key = input.focused_window.as_ref().map(window_context_key);
    let mut ranked_windows: Vec<(f32, &RecentWindowEntry)> = input
        .recent_windows
        .iter()
        .map(|entry| {
            let is_focused = focused_key.as_deref() == Some(entry.key.as_str());
            let score = score_window_against_prompt(
                &prompt_lower,
                &prompt_words,
                &prompt_tokens,
                entry,
                input.now_ms,
                is_focused,
            );
            (score, entry)
        })
        .collect();
    ranked_windows.sort_by(|a, b| b.0.total_cmp(&a.0));

    let best_recent = ranked_windows.first().copied();
    let second_recent = ranked_windows.get(1).copied();

    // 1. HUD self-targeting ("in the HUD", "recording is jittery", "ask section", etc.)
    if hud_self_hits > 0 {
        let wants_shot = visual_hits > 0 || explicit_resnap || prompt_lower.contains("ui");
        let mut decision = ContextDecision {
            window: ContextWindowChoice::Hud,
            window_label: Some(shared_types::brand::APP_NAME.to_string()),
            attach_page_header: true,
            attach_screenshot: wants_shot,
            attach_context_json: false,
            transcript,
            suggested_session: suggest_agent_session(
                &prompt_lower,
                &ContextWindowChoice::Hud,
                None,
                &input.open_agent_sessions,
            ),
            confidence: 0.92,
            ambiguous: false,
            reason: if wants_shot {
                format!("Prompt references {} UI", shared_types::brand::APP_NAME)
            } else {
                format!("Prompt references {}", shared_types::brand::APP_NAME)
            },
            source: ContextRoutingSource::LocalRules,
        };
        apply_delta_dedup(
            &mut decision,
            shared_types::brand::SELF_WINDOW_KEY,
            input,
            explicit_resnap,
        );
        return decision;
    }

    // 2. Explicit match to a non-focused recent window (e.g., "fix the layout in Chrome")
    if let Some((top_score, top_entry)) = best_recent {
        let is_focused = focused_key.as_deref() == Some(top_entry.key.as_str());
        let same_app_as_focused = input.focused_window.as_ref().is_some_and(|f| {
            !f.app_name.trim().is_empty()
                && f.app_name
                    .trim()
                    .eq_ignore_ascii_case(top_entry.window.app_name.trim())
        });
        let margin_ok = second_recent.is_none_or(|(s2, _)| top_score - s2 >= 1.5);
        if !is_focused && !(same_app_as_focused && names_focused_app) && top_score >= 4.0 {
            let wants_shot = visual_hits > 0 || explicit_resnap;
            let mut decision = ContextDecision {
                window: ContextWindowChoice::Recent {
                    window_id: top_entry.id.clone(),
                },
                window_label: Some(top_entry.label.clone()),
                attach_page_header: true,
                attach_screenshot: wants_shot,
                attach_context_json: true,
                transcript,
                suggested_session: suggest_agent_session(
                    &prompt_lower,
                    &ContextWindowChoice::Recent {
                        window_id: top_entry.id.clone(),
                    },
                    Some(&top_entry.window),
                    &input.open_agent_sessions,
                ),
                confidence: if margin_ok { 0.88 } else { 0.65 },
                ambiguous: !margin_ok,
                reason: format!("Matched recent window {}", top_entry.label),
                source: ContextRoutingSource::LocalRules,
            };
            apply_delta_dedup(&mut decision, &top_entry.key, input, explicit_resnap);
            return decision;
        }
    }

    // 3. Clearly self-contained code/general prompt with NO visual/deictic/app cues -> None!
    if !visual_trigger
        && app_rel_hits == 0
        && !explicit_resnap
        && (has_file_ref || looks_self_contained || transcript != TranscriptAttachment::None)
    {
        return ContextDecision {
            window: ContextWindowChoice::None,
            window_label: None,
            attach_page_header: false,
            attach_screenshot: false,
            attach_context_json: false,
            transcript,
            suggested_session: suggest_agent_session(
                &prompt_lower,
                &ContextWindowChoice::None,
                input.focused_window.as_ref(),
                &input.open_agent_sessions,
            ),
            confidence: 0.88,
            ambiguous: false,
            reason: if transcript != TranscriptAttachment::None {
                "Transcript-focused prompt (no screen needed)".to_string()
            } else {
                "Self-contained prompt (no screen context needed)".to_string()
            },
            source: ContextRoutingSource::LocalRules,
        };
    }

    // 4. Visual / UI / deictic prompt -> prefer resolved Workspace Subject App (e.g. Computer HUD
    //    or recent dev-server browser) when focused in a coding workspace unless the user explicitly
    //    named the coding app itself; otherwise capture the focused window.
    if visual_trigger {
        if !names_focused_app {
            if let Some(subject) = workspace_subject.as_ref() {
                let (dedup_key, chosen_win_ref, attach_json) = match &subject.window {
                    ContextWindowChoice::Hud => {
                        (shared_types::brand::SELF_WINDOW_KEY.to_string(), None, false)
                    }
                    ContextWindowChoice::Recent { window_id } => {
                        let found = input.recent_windows.iter().find(|e| e.id == *window_id);
                        (
                            found
                                .map(|e| e.key.clone())
                                .unwrap_or_else(|| window_id.clone()),
                            found.map(|e| &e.window),
                            true,
                        )
                    }
                    _ => (String::new(), input.focused_window.as_ref(), true),
                };
                let mut decision = ContextDecision {
                    window: subject.window.clone(),
                    window_label: Some(subject.label.clone()),
                    attach_page_header: true,
                    attach_screenshot: true,
                    attach_context_json: attach_json,
                    transcript,
                    suggested_session: suggest_agent_session(
                        &prompt_lower,
                        &subject.window,
                        chosen_win_ref,
                        &input.open_agent_sessions,
                    ),
                    confidence: 0.91,
                    ambiguous: false,
                    reason: subject.reason.clone(),
                    source: ContextRoutingSource::LocalRules,
                };
                if !dedup_key.is_empty() {
                    apply_delta_dedup(&mut decision, &dedup_key, input, explicit_resnap);
                }
                return decision;
            }
        }

        let Some(focused) = input.focused_window.as_ref() else {
            return ContextDecision {
                window: ContextWindowChoice::None,
                window_label: None,
                attach_page_header: false,
                attach_screenshot: false,
                attach_context_json: false,
                transcript,
                suggested_session: None,
                confidence: 0.6,
                ambiguous: false,
                reason: "Visual prompt, but no focused app detected".to_string(),
                source: ContextRoutingSource::LocalRules,
            };
        };
        let label = window_display_label(focused);
        let key = window_context_key(focused);
        let multi_window_ambiguous = input.recent_windows.len() > 1
            && best_recent.is_none_or(|(s, _)| s < 3.5);
        let mut decision = ContextDecision {
            window: ContextWindowChoice::Focused,
            window_label: Some(label),
            attach_page_header: true,
            attach_screenshot: true,
            attach_context_json: true,
            transcript,
            suggested_session: suggest_agent_session(
                &prompt_lower,
                &ContextWindowChoice::Focused,
                Some(focused),
                &input.open_agent_sessions,
            ),
            confidence: if multi_window_ambiguous { 0.76 } else { 0.90 },
            ambiguous: multi_window_ambiguous,
            reason: "Visual/UI cues detected".to_string(),
            source: ContextRoutingSource::LocalRules,
        };
        apply_delta_dedup(&mut decision, &key, input, explicit_resnap);
        return decision;
    }

    // 5. App-relative / debugging prompt -> lightweight 1-line page header (+ JSON pointer)
    //    preferring the resolved Workspace Subject App when typing inside a coding agent.
    if app_rel_hits > 0 {
        if !names_focused_app {
            if let Some(subject) = workspace_subject.as_ref() {
                let attach_json = !matches!(subject.window, ContextWindowChoice::Hud);
                let chosen_win_ref = match &subject.window {
                    ContextWindowChoice::Recent { window_id } => input
                        .recent_windows
                        .iter()
                        .find(|e| e.id == *window_id)
                        .map(|e| &e.window),
                    _ => None,
                };
                return ContextDecision {
                    window: subject.window.clone(),
                    window_label: Some(subject.label.clone()),
                    attach_page_header: true,
                    attach_screenshot: false,
                    attach_context_json: attach_json,
                    transcript,
                    suggested_session: suggest_agent_session(
                        &prompt_lower,
                        &subject.window,
                        chosen_win_ref,
                        &input.open_agent_sessions,
                    ),
                    confidence: 0.80,
                    ambiguous: false,
                    reason: format!("{} (header only)", subject.reason),
                    source: ContextRoutingSource::LocalRules,
                };
            }
        }
        if let Some(focused) = input.focused_window.as_ref() {
            return ContextDecision {
                window: ContextWindowChoice::Focused,
                window_label: Some(window_display_label(focused)),
                attach_page_header: true,
                attach_screenshot: false,
                attach_context_json: true,
                transcript,
                suggested_session: suggest_agent_session(
                    &prompt_lower,
                    &ContextWindowChoice::Focused,
                    Some(focused),
                    &input.open_agent_sessions,
                ),
                confidence: 0.72,
                ambiguous: input.recent_windows.len() > 1,
                reason: "App-relative prompt (header + pointer only)".to_string(),
                source: ContextRoutingSource::LocalRules,
            };
        }
    }

    // 6. Ambiguous fallback: attach nothing heavy — just 1-line page identity if in Ask mode
    //    with a focused window, and mark `ambiguous = true` so optional local Ollama can decide.
    if input.hud_mode == "ask" {
        if let Some(focused) = input.focused_window.as_ref() {
            return ContextDecision {
                window: ContextWindowChoice::Focused,
                window_label: Some(window_display_label(focused)),
                attach_page_header: true,
                attach_screenshot: false,
                attach_context_json: true,
                transcript,
                suggested_session: suggest_agent_session(
                    &prompt_lower,
                    &ContextWindowChoice::Focused,
                    Some(focused),
                    &input.open_agent_sessions,
                ),
                confidence: 0.55,
                ambiguous: true,
                reason: "Lightweight page header (no screenshot)".to_string(),
                source: ContextRoutingSource::LocalRules,
            };
        }
    }

    ContextDecision {
        window: ContextWindowChoice::None,
        window_label: None,
        attach_page_header: false,
        attach_screenshot: false,
        attach_context_json: false,
        transcript,
        suggested_session: suggest_agent_session(
            &prompt_lower,
            &ContextWindowChoice::None,
            input.focused_window.as_ref(),
            &input.open_agent_sessions,
        ),
        confidence: 0.65,
        ambiguous: input.focused_window.is_some(),
        reason: "No page context required".to_string(),
        source: ContextRoutingSource::LocalRules,
    }
}

fn apply_user_override(
    input: &ContextRouteInput,
    ov: &ContextOverride,
    transcript: TranscriptAttachment,
) -> ContextDecision {
    let mode = ov.mode.trim();
    if mode == "none" {
        return ContextDecision {
            window: ContextWindowChoice::None,
            window_label: None,
            attach_page_header: false,
            attach_screenshot: false,
            attach_context_json: false,
            transcript,
            suggested_session: None,
            confidence: 1.0,
            ambiguous: false,
            reason: "Page context turned off".to_string(),
            source: ContextRoutingSource::UserOverride,
        };
    }
    if mode == "hud" {
        return ContextDecision {
            window: ContextWindowChoice::Hud,
            window_label: Some(shared_types::brand::APP_NAME.to_string()),
            attach_page_header: true,
            attach_screenshot: ov.force_screenshot.unwrap_or(true),
            attach_context_json: false,
            transcript,
            suggested_session: suggest_agent_session(
                &input.prompt.to_lowercase(),
                &ContextWindowChoice::Hud,
                None,
                &input.open_agent_sessions,
            ),
            confidence: 1.0,
            ambiguous: false,
            reason: format!("Pinned {} window", shared_types::brand::APP_NAME),
            source: ContextRoutingSource::UserOverride,
        };
    }
    if let Some(wid) = mode.strip_prefix("recent:") {
        if let Some(entry) = input.recent_windows.iter().find(|e| e.id == wid) {
            return ContextDecision {
                window: ContextWindowChoice::Recent {
                    window_id: entry.id.clone(),
                },
                window_label: Some(entry.label.clone()),
                attach_page_header: true,
                attach_screenshot: ov.force_screenshot.unwrap_or(true),
                attach_context_json: true,
                transcript,
                suggested_session: suggest_agent_session(
                    &input.prompt.to_lowercase(),
                    &ContextWindowChoice::Recent {
                        window_id: entry.id.clone(),
                    },
                    Some(&entry.window),
                    &input.open_agent_sessions,
                ),
                confidence: 1.0,
                ambiguous: false,
                reason: format!("Pinned {}", entry.label),
                source: ContextRoutingSource::UserOverride,
            };
        }
    }
    // Default override: "focused"
    let label = input.focused_window.as_ref().map(window_display_label);
    ContextDecision {
        window: if input.focused_window.is_some() {
            ContextWindowChoice::Focused
        } else {
            ContextWindowChoice::None
        },
        window_label: label,
        attach_page_header: input.focused_window.is_some(),
        attach_screenshot: ov.force_screenshot.unwrap_or(input.focused_window.is_some()),
        attach_context_json: input.focused_window.is_some(),
        transcript,
        suggested_session: suggest_agent_session(
            &input.prompt.to_lowercase(),
            &ContextWindowChoice::Focused,
            input.focused_window.as_ref(),
            &input.open_agent_sessions,
        ),
        confidence: 1.0,
        ambiguous: false,
        reason: "Pinned focused page".to_string(),
        source: ContextRoutingSource::UserOverride,
    }
}

fn apply_delta_dedup(
    decision: &mut ContextDecision,
    chosen_window_key: &str,
    input: &ContextRouteInput,
    explicit_resnap: bool,
) {
    if !decision.attach_screenshot || explicit_resnap {
        return;
    }
    let Some(last) = input.last_sent.as_ref() else {
        return;
    };
    let age_secs = input.now_ms.saturating_sub(last.sent_at_ms) / 1000;
    if last.had_screenshot
        && last.window_key == chosen_window_key
        && age_secs <= 120
        && !input.screen_changed_since_last_send
    {
        decision.attach_screenshot = false;
        decision.reason = format!("{} (screen unchanged since last turn)", decision.reason);
    }
}

// ---------------------------------------------------------------------------
// Stage 1: Optional Local Ollama Micro-LLM Decision Classifier (<= 350ms)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct OllamaRouterResponse {
    window: Option<String>,
    screenshot: Option<bool>,
    transcript: Option<String>,
    agent_session: Option<String>,
    confidence: Option<f32>,
    reason: Option<String>,
}

/// Build the ultra-compact (~180 token) system + user prompt for a tiny local Ollama router
/// model (e.g., `qwen2.5:0.5b` / `qwen2.5:1.5b`).
pub fn build_ollama_router_prompt(input: &ContextRouteInput) -> (String, String) {
    let system = format!("You are a fast local context router for a desktop coding HUD. Given the user's prompt and open windows, output ONLY valid JSON with keys: {{\"window\":\"none\"|\"focused\"|\"hud\"|\"w1\"...,\"screenshot\":bool,\"transcript\":\"none\"|\"flagged\"|\"recent\"|\"full\",\"agent_session\":string|null,\"confidence\":0..1,\"reason\":string}}. Pick \"hud\" if the prompt is about {} itself (its recording/UI/buttons). Pick a recent window id if the prompt refers to that app/tab. Set screenshot=true only if seeing pixels helps. Set window=\"none\" for self-contained coding questions.", shared_types::brand::APP_NAME);

    let recent_summary: Vec<serde_json::Value> = input
        .recent_windows
        .iter()
        .take(5)
        .map(|w| {
            let age_s = input.now_ms.saturating_sub(w.last_seen_ms) / 1000;
            serde_json::json!({
                "id": w.id,
                "app": w.window.app_name,
                "title": w.window.window_title,
                "url": w.window.url,
                "context": w.window.context_label,
                "age_s": age_s,
            })
        })
        .collect();

    let user = serde_json::json!({
        "prompt": input.prompt,
        "hud_mode": input.hud_mode,
        "focused": input.focused_window.as_ref().map(|w| serde_json::json!({
            "app": w.app_name,
            "title": w.window_title,
            "url": w.url,
            "context": w.context_label,
        })),
        "recent_windows": recent_summary,
        "open_sessions": input.open_agent_sessions,
        "flagged_count": input.flagged_count,
        "has_transcripts": input.has_transcripts,
        "transcript_tail": input.transcript_tail.as_deref().map(|t| t.chars().take(140).collect::<String>()),
        "screen_changed": input.screen_changed_since_last_send,
    })
    .to_string();

    (system, user)
}

/// Parse a local Ollama JSON router reply into a validated `ContextDecision`, falling back
/// cleanly to `fallback` if malformed or low-confidence (< 0.55).
pub fn parse_ollama_decision(
    raw_json: &str,
    input: &ContextRouteInput,
    fallback: &ContextDecision,
) -> ContextDecision {
    let trimmed = raw_json.trim();
    let json_slice = match (trimmed.find('{'), trimmed.rfind('}')) {
        (Some(start), Some(end)) if start <= end => &trimmed[start..=end],
        _ => return fallback.clone(),
    };
    let Ok(parsed) = serde_json::from_str::<OllamaRouterResponse>(json_slice) else {
        return fallback.clone();
    };

    let conf = parsed.confidence.unwrap_or(0.75).clamp(0.0, 1.0);
    if conf < 0.55 {
        return fallback.clone();
    }

    let (window, window_label, chosen_key) = match parsed.window.as_deref().map(str::trim) {
        Some("none") => (ContextWindowChoice::None, None, None),
        Some("hud") => (
            ContextWindowChoice::Hud,
            Some(shared_types::brand::APP_NAME.to_string()),
            Some(shared_types::brand::SELF_WINDOW_KEY.to_string()),
        ),
        Some("focused") => match input.focused_window.as_ref() {
            Some(w) => (
                ContextWindowChoice::Focused,
                Some(window_display_label(w)),
                Some(window_context_key(w)),
            ),
            None => (ContextWindowChoice::None, None, None),
        },
        Some(wid) => match input.recent_windows.iter().find(|e| e.id == wid) {
            Some(entry) => (
                ContextWindowChoice::Recent {
                    window_id: entry.id.clone(),
                },
                Some(entry.label.clone()),
                Some(entry.key.clone()),
            ),
            None => return fallback.clone(),
        },
        None => return fallback.clone(),
    };

    let transcript = match parsed.transcript.as_deref().map(str::trim) {
        Some("none") => {
            if input.flagged_count > 0 {
                TranscriptAttachment::Flagged
            } else {
                TranscriptAttachment::None
            }
        }
        Some("flagged") if input.flagged_count > 0 => TranscriptAttachment::Flagged,
        Some("recent") if input.has_transcripts => TranscriptAttachment::Recent,
        Some("full") if input.has_transcripts => TranscriptAttachment::Full,
        _ => fallback.transcript,
    };

    let has_win = !matches!(window, ContextWindowChoice::None);
    let is_hud_win = matches!(window, ContextWindowChoice::Hud);
    let attach_screenshot = has_win && parsed.screenshot.unwrap_or(fallback.attach_screenshot);
    let suggested_session = parsed
        .agent_session
        .filter(|s| input.open_agent_sessions.iter().any(|open| open == s))
        .or_else(|| fallback.suggested_session.clone());

    let mut decision = ContextDecision {
        window,
        window_label,
        attach_page_header: has_win,
        attach_screenshot,
        attach_context_json: has_win && !is_hud_win,
        transcript,
        suggested_session,
        confidence: conf,
        ambiguous: false,
        reason: parsed
            .reason
            .map(|r| r.trim().to_string())
            .filter(|r| !r.is_empty())
            .unwrap_or_else(|| "Routed by local Ollama classifier".to_string()),
        source: ContextRoutingSource::LocalOllama,
    };

    if let Some(key) = chosen_key.as_deref() {
        let explicit_resnap = EXPLICIT_RESNAP_PHRASES
            .iter()
            .any(|p| contains_phrase(&input.prompt.to_lowercase(), p));
        apply_delta_dedup(&mut decision, key, input, explicit_resnap);
    }

    decision
}

/// Stage 1: Optional 100% local Ollama semantic refinement with a strict timeout.
/// Always falls back cleanly to `fallback` if Ollama is unreachable, slow, or malformed.
pub async fn refine_decision_with_ollama(
    base_url: Option<&str>,
    model: &str,
    input: &ContextRouteInput,
    fallback: &ContextDecision,
    timeout_ms: u64,
) -> ContextDecision {
    let model = model.trim();
    if model.is_empty() {
        return fallback.clone();
    }
    let base = base_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("http://127.0.0.1:11434")
        .trim_end_matches('/');

    let (system, user) = build_ollama_router_prompt(input);
    let body = serde_json::json!({
        "model": model,
        "stream": false,
        "format": "json",
        "keep_alive": "10m",
        "options": {
            "temperature": 0.0,
            "num_predict": 96
        },
        "messages": [
            { "role": "system", "content": system },
            { "role": "user", "content": user }
        ]
    });

    static OLLAMA_ROUTER_CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    let client = OLLAMA_ROUTER_CLIENT.get_or_init(reqwest::Client::new);

    let resp = match client
        .post(format!("{base}/api/chat"))
        .timeout(Duration::from_millis(timeout_ms.max(100)))
        .json(&body)
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => r,
        _ => return fallback.clone(),
    };

    let Ok(val) = resp.json::<serde_json::Value>().await else {
        return fallback.clone();
    };
    let Some(content) = val
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
    else {
        return fallback.clone();
    };

    parse_ollama_decision(content, input, fallback)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn win(app: &str, title: &str, url: Option<&str>, ctx: Option<&str>) -> ActiveWindowInfo {
        ActiveWindowInfo {
            app_name: app.to_string(),
            window_title: title.to_string(),
            url: url.map(str::to_string),
            context_label: ctx.map(str::to_string),
            ..Default::default()
        }
    }

    fn base_input(prompt: &str) -> ContextRouteInput {
        let orca = win("Orca", "computer-hud", None, Some("computer-hud / main"));
        let chrome = win(
            "Google Chrome",
            "Analytics Dashboard",
            Some("http://localhost:5173/dashboard"),
            None,
        );
        let mut buf = RecentWindowBuffer::new(6);
        buf.record(chrome, 10_000);
        buf.record(orca.clone(), 18_000);
        ContextRouteInput {
            prompt: prompt.to_string(),
            hud_mode: "ask".to_string(),
            focused_window: Some(orca),
            recent_windows: buf.list(),
            now_ms: 20_000,
            flagged_count: 0,
            has_transcripts: false,
            transcript_tail: None,
            open_agent_sessions: vec![
                "computer-hud / main".to_string(),
                "webapp / main".to_string(),
            ],
            last_sent: None,
            screen_changed_since_last_send: true,
            user_override: None,
        }
    }

    #[test]
    fn routes_hud_self_reference_to_hud_window_and_repo() {
        let input = base_input("in the HUD, the recording is jittery as text is added");
        let decision = route_context_local(&input);
        assert_eq!(decision.window, ContextWindowChoice::Hud);
        assert!(decision.attach_screenshot);
        assert_eq!(
            decision.suggested_session.as_deref(),
            Some("computer-hud / main")
        );
    }

    #[test]
    fn routes_non_focused_recent_window_when_explicitly_referenced() {
        let input = base_input("fix the clipped button in Chrome on localhost");
        let decision = route_context_local(&input);
        assert!(matches!(decision.window, ContextWindowChoice::Recent { .. }));
        assert_eq!(
            decision.window_label.as_deref(),
            Some("Chrome · localhost:5173/dashboard")
        );
        assert!(decision.attach_screenshot);
    }

    #[test]
    fn skips_screen_context_for_self_contained_code_prompt() {
        let input = base_input("add a unit test for dedup_overlap_prefix in dsp.rs");
        let decision = route_context_local(&input);
        assert_eq!(decision.window, ContextWindowChoice::None);
        assert!(!decision.attach_screenshot);
        assert!(!decision.attach_page_header);
    }

    #[test]
    fn delta_dedup_suppresses_redundant_screenshot_when_unchanged() {
        let mut input = base_input("make the top bar spacing tighter");
        // Focused in Orca (`computer-hud / main`) resolves to self HUD (`SELF_WINDOW_KEY`)
        input.last_sent = Some(SentContextRecord {
            window_key: shared_types::brand::SELF_WINDOW_KEY.to_string(),
            sent_at_ms: 15_000,
            image_hash: Some(42),
            had_screenshot: true,
        });
        input.screen_changed_since_last_send = false;
        let decision = route_context_local(&input);
        assert_eq!(decision.window, ContextWindowChoice::Hud);
        assert!(decision.attach_page_header);
        assert!(!decision.attach_screenshot);
    }

    #[test]
    fn attaches_flagged_transcript_without_screen_when_prompt_is_about_recording() {
        let mut input = base_input("summarize what they said about Redis");
        input.hud_mode = "call".to_string();
        input.flagged_count = 2;
        input.has_transcripts = true;
        let decision = route_context_local(&input);
        assert_eq!(decision.window, ContextWindowChoice::None);
        assert_eq!(decision.transcript, TranscriptAttachment::Full);
    }

    #[test]
    fn parses_valid_ollama_json_and_falls_back_on_low_confidence() {
        let input = base_input("the chart numbers look cut off");
        let fallback = route_context_local(&input);
        let chrome_id = input
            .recent_windows
            .iter()
            .find(|e| e.window.app_name == "Google Chrome")
            .unwrap()
            .id
            .clone();

        let raw = format!(
            r#"{{"window":"{chrome_id}","screenshot":true,"transcript":"none","agent_session":"webapp / main","confidence":0.91,"reason":"Analytics Dashboard in Chrome shows charts"}}"#
        );
        let refined = parse_ollama_decision(&raw, &input, &fallback);
        assert_eq!(refined.source, ContextRoutingSource::LocalOllama);
        assert_eq!(
            refined.window,
            ContextWindowChoice::Recent {
                window_id: chrome_id
            }
        );
        assert!(refined.attach_screenshot);
        assert_eq!(refined.suggested_session.as_deref(), Some("webapp / main"));

        // Low-confidence response falls back cleanly
        let low_conf = r#"{"window":"none","screenshot":false,"confidence":0.30}"#;
        let kept = parse_ollama_decision(low_conf, &input, &fallback);
        assert_eq!(kept, fallback);
    }

    #[test]
    fn recent_window_buffer_deduplicates_and_promotes_latest() {
        let mut buf = RecentWindowBuffer::new(3);
        let a = win("Chrome", "Tab A", Some("http://localhost:5173/a"), None);
        let b = win("Orca", "main", None, Some("computer-hud / main"));
        buf.record(a.clone(), 1_000);
        buf.record(b, 2_000);
        buf.record(a, 3_000);
        let list = buf.list();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].window.app_name, "Chrome");
        assert_eq!(list[0].last_seen_ms, 3_000);
    }

    #[test]
    fn identifies_coding_agent_input_windows_and_skips_chat_and_web_apps() {
        assert!(is_coding_agent_input_window(&win(
            "Orca",
            "computer-hud · antigravity",
            None,
            None
        )));
        assert!(is_coding_agent_input_window(&win(
            "Cursor",
            "App.tsx — computer-hud",
            None,
            None
        )));
        assert!(is_coding_agent_input_window(&win(
            "Ghostty",
            "~/projects/webapp — zsh",
            None,
            None
        )));
        // Browser web chats cannot read local `/Users/...` screenshot paths
        assert!(!is_coding_agent_input_window(&win(
            "Google Chrome",
            "Claude",
            Some("https://claude.ai/chat/123"),
            None
        )));
        assert!(!is_coding_agent_input_window(&win(
            "Slack",
            "#engineering",
            None,
            None
        )));
        assert!(!is_coding_agent_input_window(&win(
            "Mail",
            "Inbox",
            None,
            None
        )));
    }

    #[test]
    fn extracts_workspace_project_generically_across_orca_cursor_jetbrains_and_terminals() {
        assert_eq!(
            extract_workspace_project(&win(
                "Orca",
                "Orca",
                None,
                Some("computer-hud / main · Antigravity")
            ))
            .as_deref(),
            Some("computer-hud")
        );
        assert_eq!(
            extract_workspace_project(&win(
                "Cursor",
                "PromptBar.tsx — computer-hud",
                None,
                None
            ))
            .as_deref(),
            Some("computer-hud")
        );
        assert_eq!(
            extract_workspace_project(&win(
                "Ghostty",
                "~/projects/webapp — zsh",
                None,
                None
            ))
            .as_deref(),
            Some("webapp")
        );
        assert_eq!(
            extract_workspace_project(&win(
                "RustRover",
                "computer-hud – router.rs",
                None,
                None
            ))
            .as_deref(),
            Some("computer-hud")
        );
    }

    #[test]
    fn links_workspace_to_subject_app_generically_without_mentioning_app_name() {
        // 1. Orca on `computer-hud` -> generic UI prompt targets Computer HUD (NOT Orca!)
        let mut orca_hud = base_input("the top bar looks misaligned");
        orca_hud.hud_mode = "input".to_string();
        orca_hud.focused_window = Some(win(
            "Orca",
            "Orca",
            None,
            Some("computer-hud / main · Antigravity"),
        ));
        let d1 = route_context_local(&orca_hud);
        assert_eq!(d1.window, ContextWindowChoice::Hud);
        assert!(d1.attach_screenshot);

        // 2. Cursor on `computer-hud` -> identically targets Computer HUD!
        let mut cursor_hud = base_input("this layout looks clipped");
        cursor_hud.hud_mode = "input".to_string();
        cursor_hud.focused_window = Some(win(
            "Cursor",
            "CallCopilotBar.tsx — computer-hud",
            None,
            None,
        ));
        let d2 = route_context_local(&cursor_hud);
        assert_eq!(d2.window, ContextWindowChoice::Hud);
        assert!(d2.attach_screenshot);

        // 3. Ghostty on `webapp` with recent Chrome localhost:3000 -> targets Chrome (NOT Ghostty!)
        let mut ghostty_web = base_input("fix the alignment on this page");
        ghostty_web.hud_mode = "input".to_string();
        ghostty_web.focused_window = Some(win("Ghostty", "~/projects/webapp — zsh", None, None));
        let d3 = route_context_local(&ghostty_web);
        assert!(matches!(d3.window, ContextWindowChoice::Recent { .. }));
        assert!(d3.window_label.as_deref().unwrap_or("").contains("Chrome"));
        assert!(d3.attach_screenshot);

        // 4. Explicit mention of the editor itself still targets the editor
        let mut explicit_orca = base_input("the sidebar in Orca looks clipped");
        explicit_orca.hud_mode = "input".to_string();
        explicit_orca.focused_window = Some(win(
            "Orca",
            "Orca",
            None,
            Some("computer-hud / main · Antigravity"),
        ));
        let d4 = route_context_local(&explicit_orca);
        assert_eq!(d4.window, ContextWindowChoice::Focused);
    }

    #[test]
    fn input_mode_stays_silent_on_casual_dictation_and_code_overlap_words() {
        let mut casual = base_input("shouldn't this work with input when I talk here?");
        casual.hud_mode = "input".to_string();
        let d1 = route_context_local(&casual);
        assert_eq!(d1.window, ContextWindowChoice::None);
        assert!(!d1.attach_page_header);
        assert!(!d1.attach_screenshot);

        // Single code-overlap word ("header") should NOT misfire during normal Input dictation
        let mut code_word = base_input("serialize the header struct into bytes");
        code_word.hud_mode = "input".to_string();
        let d2 = route_context_local(&code_word);
        assert_eq!(d2.window, ContextWindowChoice::None);
        assert!(!d2.attach_page_header);
        assert!(!d2.attach_screenshot);

        // Strong UI cue / HUD cue DOES fire cleanly
        let mut hud_bug = base_input("in the HUD, the recording is jittery when text is added");
        hud_bug.hud_mode = "input".to_string();
        let d3 = route_context_local(&hud_bug);
        assert_eq!(d3.window, ContextWindowChoice::Hud);
        assert!(d3.attach_page_header);
        assert!(d3.attach_screenshot);
    }

    #[test]
    fn parse_ollama_decision_handles_reversed_braces_without_panicking() {
        let input = base_input("explain this");
        let fallback = route_context_local(&input);
        let parsed = parse_ollama_decision("oops } before {", &input, &fallback);
        assert_eq!(parsed.window, fallback.window);
        assert_eq!(parsed.source, fallback.source);
    }
}
