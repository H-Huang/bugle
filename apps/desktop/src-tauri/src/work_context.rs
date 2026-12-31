//! Runtime orchestration for:
//! 1. **Multi-Day Work Brief** (`Projects -> Themes -> Active Threads`) compiled periodically
//!    in the background and injected into Ask HUD on `ActivityRecap` queries.
//! 2. **Live Thread Catch-Up Cards** (`Live Title + What Just Happened + Next Step`) for parallel
//!    Orca / Antigravity / Claude Code / Codex agents, upgrading Attention Queue cards in place,
//!    flashing a brief auto-dismissing Re-Entry card when returning to a thread after being away,
//!    and optionally keeping drifted Orca / Antigravity thread titles fresh.

use crate::*;
use context_engine::{
    alias_fingerprint, build_deterministic_thread_card, parse_and_render_llm_work_brief,
    parse_llm_thread_card_json, render_deterministic_work_brief, should_auto_rename_thread,
    CachedWorkBrief, ThreadCatchupCard,
};
use shared_types::{ActiveWindowInfo, HudActionStyle, HudCardAction, ProviderKind};
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

pub const REENTRY_CARD_ID: &str = "thread-reentry-glimpse";
const BRIEF_SCHEDULER_INTERVAL_SECS: u64 = 15 * 60;
const REENTRY_CARD_AUTO_DISMISS_SECS: u64 = 18;
const REENTRY_PER_THREAD_COOLDOWN_SECS: u64 = 45;
/// Monk, Trafton & Boehm-Davis (2008): working-memory decay climbs steeply and asymptotes
/// around 13–23s under cognitive interference.
const REENTRY_MIN_AWAY_WITH_INTERFERENCE_SECS: u64 = 20;
/// Conservative general baseline when away without tracked cognitive interference (and for
/// non-chat deep-work surfaces like PRs, docs, and editors so quick tab flips never spam).
const REENTRY_MIN_AWAY_GENERAL_SECS: u64 = 120;
/// Minimum dwell in another distinct window before counting it as cognitive interference
/// (avoids false interference from brief <4s alt-tab passthroughs).
const REENTRY_INTERFERENCE_DWELL_SECS: u64 = 4;
/// Minimum dwell before creating a screen-only anchor on departure (bypassed immediately whenever
/// the user dictated or ran Ask HUD on that surface).
const SURFACE_ANCHOR_MIN_DWELL_CHAT_SECS: u64 = 8;
const SURFACE_ANCHOR_MIN_DWELL_DEEP_WORK_SECS: u64 = 20;
/// Grace window so the OS window-focus event right after an Attention Queue jump doesn't
/// dismiss the freshly handed-off Return Recap card.
const REENTRY_ATTENTION_JUMP_GRACE_SECS: u64 = 3;
const REENTRY_SAME_TURN_SUPPRESS_SECS: u64 = 120;
const SURFACE_KIND_CHAT: &str = "surface:chat";
const SURFACE_KIND_WORK: &str = "surface:work";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReturnRecapSurfaceClass {
    /// Passive / utility / media / live-call surfaces — never anchor or show Return Recap cards.
    Excluded,
    /// AI chat, coding agent, and messaging surfaces — fast ~20s interference threshold.
    Conversational,
    /// Code editors, PRs, issues, docs, terminals, browser tabs — calmer 2m threshold + engagement gate.
    DeepWork,
}

fn is_native_agent_source_kind(kind: &str) -> bool {
    matches!(
        kind.trim(),
        "orca" | "antigravity" | "claude-code" | "codex"
    )
}

/// Declarative surface classification backed by `AdapterRegistry` (zero hardcoded app allowlists).
pub(crate) fn classify_return_recap_surface(
    registry: &hud_sdk::AdapterRegistry,
    win: &ActiveWindowInfo,
) -> ReturnRecapSurfaceClass {
    if win.is_private || is_self_hud_window(win, std::process::id()) {
        return ReturnRecapSurfaceClass::Excluded;
    }
    let resolved = registry.resolve(win);
    if resolved.adapter_id == "system-utility"
        || matches!(
            resolved.category,
            hud_sdk::AdapterCategory::Media | hud_sdk::AdapterCategory::Meeting
        )
    {
        return ReturnRecapSurfaceClass::Excluded;
    }
    if matches!(
        resolved.adapter_id.as_str(),
        "orca"
            | "antigravity"
            | "terminal-agent"
            | "ai-chat-agent"
            | "code-editor-chat"
            | "slack"
            | "messaging"
    ) || (resolved.category == hud_sdk::AdapterCategory::Messaging
        && resolved.adapter_id != "code-review")
    {
        return ReturnRecapSurfaceClass::Conversational;
    }
    ReturnRecapSurfaceClass::DeepWork
}

fn strip_leading_unread_badge(raw: &str) -> &str {
    let mut s = raw.trim();
    // Strip leading notification counts like "(3) " or "[2] " or "• "
    if let Some(rest) = s.strip_prefix('(') {
        if let Some((digits, after)) = rest.split_once(')') {
            if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit() || c == '+') {
                s = after.trim_start();
            }
        }
    }
    s.trim_start_matches(['•', '·', '*', '●'])
        .trim()
}

fn normalize_url_surface_key(raw_url: &str) -> Option<String> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower_scheme = trimmed.to_ascii_lowercase();
    if lower_scheme.starts_with("about:")
        || lower_scheme.starts_with("chrome:")
        || lower_scheme.starts_with("arc:")
        || lower_scheme.starts_with("safari:")
        || lower_scheme.starts_with("edge:")
        || lower_scheme.starts_with("file:")
    {
        return None;
    }
    let without_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed);
    // Drop query string and fragment so tokens/anchors don't split keys or leak secrets.
    let no_frag = without_scheme.split('#').next().unwrap_or(without_scheme);
    let no_query = no_frag.split('?').next().unwrap_or(no_frag);
    let (authority, path) = match no_query.find('/') {
        Some(idx) => (&no_query[..idx], &no_query[idx..]),
        None => (no_query, ""),
    };
    let host = authority
        .rsplit_once('@')
        .map(|(_, h)| h)
        .unwrap_or(authority)
        .trim()
        .to_ascii_lowercase();
    if host.is_empty() || host == "newtab" {
        return None;
    }
    let clean_path = path.trim_end_matches('/');
    let combined = if clean_path.is_empty() {
        host
    } else {
        let mut p = clean_path.to_string();
        if p.chars().count() > 96 {
            p = p.chars().take(96).collect();
        }
        format!("{host}{p}")
    };
    let redacted = shared_types::redact::redact_secrets_and_pii(&combined);
    if redacted.trim().is_empty() {
        None
    } else {
        Some(format!("url:{}", redacted.trim()))
    }
}

/// Stable, canonical identity for ANY desktop window, browser tab, channel, or agent pane.
/// Order of specificity: adapter `context_key` -> normalized URL host+path -> `app::cleaned_title`.
pub(crate) fn canonical_surface_key(win: &ActiveWindowInfo) -> Option<String> {
    if let Some(ck) = win
        .context_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(ck.to_string());
    }
    if let Some(url) = win.url.as_deref().and_then(normalize_url_surface_key) {
        return Some(url);
    }
    let app = win.app_name.trim().to_ascii_lowercase();
    let title = strip_leading_unread_badge(&win.window_title);
    if app.is_empty() || title.is_empty() {
        return None;
    }
    let clean_title = shared_types::redact::redact_secrets_and_pii(title);
    let compact: String = clean_title
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(96)
        .collect();
    if compact.is_empty() {
        None
    } else {
        Some(format!("win:{app}::{}", compact.to_ascii_lowercase()))
    }
}

fn surface_thread_key_for(surface_key: &str) -> String {
    format!("surface:{}", surface_key.trim().to_ascii_lowercase())
}

fn surface_display_title(win: &ActiveWindowInfo) -> String {
    if let Some(lbl) = win
        .context_label
        .as_deref()
        .map(strip_leading_unread_badge)
        .filter(|s| s.chars().count() >= 3)
    {
        return truncate_inline_quote(lbl, 60);
    }
    let mut title = strip_leading_unread_badge(&win.window_title).to_string();
    let app = win.app_name.trim();
    // Strip trailing " - <App>" or " — <App>" suffix common in browsers & editors.
    if !app.is_empty() {
        for sep in [" - ", " — ", " – ", " | "] {
            if let Some((head, tail)) = title.rsplit_once(sep) {
                let tail_low = tail.trim().to_ascii_lowercase();
                let app_low = app.to_ascii_lowercase();
                if (tail_low == app_low || tail_low.starts_with(&app_low))
                    && head.trim().chars().count() >= 3
                {
                    title = head.trim().to_string();
                    break;
                }
            }
        }
    }
    let compact = truncate_inline_quote(&title, 60);
    if compact.is_empty() {
        win.app_name.trim().to_string()
    } else {
        compact
    }
}

fn surface_display_source(win: &ActiveWindowInfo) -> String {
    let app = win.app_name.trim();
    if let Some(url) = win.url.as_deref().and_then(normalize_url_surface_key) {
        if let Some(host_and_path) = url.strip_prefix("url:") {
            let host = host_and_path.split('/').next().unwrap_or("").trim();
            let clean_host = host.strip_prefix("www.").unwrap_or(host);
            if !clean_host.is_empty() {
                if app.is_empty() {
                    return clean_host.to_string();
                }
                return format!("{app} · {clean_host}");
            }
        }
    }
    if app.is_empty() {
        "Desktop".to_string()
    } else {
        app.to_string()
    }
}

const WORK_BRIEF_SYSTEM_PROMPT: &str = "\
You compile a concise, grounded executive Work Brief from a user's recent desktop workstreams.
Rules:
- Return ONLY valid JSON: {\"projects\": [{\"name\": \"...\", \"mission\": \"...\", \"themes\": [{\"name\": \"...\", \"status\": \"active|blocked|done\", \"summary\": \"<= 1 sentence\", \"ws_indices\": [0, 1]}]}]}
- Respect `projectAliases` as authoritative canonical project names and missions.
- NEVER promote passive host applications (Orca, Chrome, Terminal, Finder, etc.) to Projects, and NEVER invent project missions from outside knowledge.
- Group workstreams into 2-5 distinct, non-overlapping high-level Themes per Project (never emit duplicate or near-identical themes).
- Keep summaries concrete and grounded strictly in the provided workstreams and snippets.";

const THREAD_CARD_SYSTEM_PROMPT: &str = "\
You summarize the CURRENT live topic and state of a coding/AI agent thread so the user can get back up to speed in 2 seconds after switching away.
Rules:
- Return ONLY valid JSON: {\"live_title\": \"3-6 word current topic title\", \"what_happened\": \"1 crisp sentence of what the agent just finished or answered\", \"next_step\": \"1 crisp sentence listing any concrete questions, decisions, or asks the agent needs from the user\"}
- Stability rule for `live_title`: KEEP `observedTitle` verbatim whenever it still fits the overall task (especially if `latestAgentMessage` is a short status/meta reply or a single sub-step like running tests or checking git status). ONLY propose a different `live_title` when `observedTitle` is empty/generic (e.g. \"New Chat\", \"terminal\", \"zsh\", \"codex\") OR the conversation has clearly pivoted to a genuinely different task.
- Use `lastUserMessage` and `previousSummary` (when provided) together with `latestAgentMessage` to understand what the user asked and whether the agent answered it or has open questions.
- Never include markdown fences, filler preambles, or raw code dumps.";

#[derive(Debug, Clone, Copy)]
struct DepartedThreadState {
    left_at: Instant,
    interfered: bool,
}

#[derive(Debug, Clone)]
struct ShownRecapRecord {
    shown_at: Instant,
    turn_hash: String,
}

#[derive(Debug, Clone)]
struct DepartedWindowInfo {
    key: String,
    window: ActiveWindowInfo,
    surface_class: ReturnRecapSurfaceClass,
    dwelled_secs: u64,
}

#[derive(Debug, Clone)]
struct SurfaceScreenMemory {
    last_text: String,
    departure_text: Option<String>,
    captured_at: Instant,
}

#[derive(Debug, Default)]
struct ReentryTracker {
    active_key: Option<String>,
    active_window: Option<ActiveWindowInfo>,
    active_surface_class: Option<ReturnRecapSurfaceClass>,
    active_entered_at: Option<Instant>,
    departed: HashMap<String, DepartedThreadState>,
    last_shown: HashMap<String, ShownRecapRecord>,
    active_glimpse_gen: u64,
    active_glimpse_thread_key: Option<String>,
    attention_jump_grace_until: Option<Instant>,
}

impl ReentryTracker {
    /// Marks all currently departed threads (other than `except_key`) as having experienced
    /// cognitive interference (e.g. the user dictated/submitted a prompt or engaged in another
    /// thread while away).
    fn mark_interference(&mut self, except_key: Option<&str>) {
        let except_norm = except_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());
        for (k, entry) in self.departed.iter_mut() {
            if except_norm.as_deref() != Some(k.as_str()) {
                entry.interfered = true;
            }
        }
    }

    /// Updates focus tracking for `next_key` and `next_class`.
    /// Returns `(should_dismiss_existing_card, departed_prev_window, Option<(away_secs, interfered)>)`:
    /// - For `Conversational` surfaces: triggers at `>= min_away_interfered` (~20s) after cognitive
    ///   interference elsewhere, or `>= min_away_general` (~120s) otherwise.
    /// - For `DeepWork` surfaces: triggers only at `>= min_away_general` (~120s) so rapid IDE/tab
    ///   flips never spam.
    /// - For `Excluded` surfaces: never triggers a recap, while still recording departure of `prev`.
    #[allow(clippy::too_many_arguments)]
    fn record_focus(
        &mut self,
        next_key: Option<&str>,
        next_window: Option<ActiveWindowInfo>,
        next_class: ReturnRecapSurfaceClass,
        now: Instant,
        min_away_interfered: Duration,
        min_away_general: Duration,
        interference_dwell: Duration,
    ) -> (bool, Option<DepartedWindowInfo>, Option<(u64, bool)>) {
        let normalized = next_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());

        if self.active_key == normalized {
            if next_window.is_some() {
                self.active_window = next_window;
                self.active_surface_class = Some(next_class);
            }
            return (false, None, None);
        }

        let prev_key = self.active_key.take();
        let prev_window = self.active_window.take();
        let prev_class = self
            .active_surface_class
            .take()
            .unwrap_or(ReturnRecapSurfaceClass::Excluded);
        let prev_entered = self.active_entered_at.take();
        let switched_away = prev_key.is_some();

        let mut departed_info = None;
        // If the user dwelled meaningfully in `prev_key` (>= 4s), that context counts as
        // cognitive interference for every *other* departed thread (Altmann & Trafton 2002).
        if let Some(prev) = prev_key {
            let dwell_dur = prev_entered
                .map(|t| now.saturating_duration_since(t))
                .unwrap_or_default();
            if dwell_dur >= interference_dwell {
                self.mark_interference(Some(&prev));
            }
            if let Some(win) = prev_window {
                departed_info = Some(DepartedWindowInfo {
                    key: prev.clone(),
                    window: win,
                    surface_class: prev_class,
                    dwelled_secs: dwell_dur.as_secs(),
                });
            }
            self.departed.insert(
                prev,
                DepartedThreadState {
                    left_at: now,
                    interfered: false,
                },
            );
            // Keep tracker bounded.
            if self.departed.len() > 256 {
                let oldest = self
                    .departed
                    .iter()
                    .min_by_key(|(_, st)| st.left_at)
                    .map(|(k, _)| k.clone());
                if let Some(k) = oldest {
                    self.departed.remove(&k);
                }
            }
        }

        self.active_key = normalized.clone();
        self.active_window = next_window;
        self.active_surface_class = Some(next_class);
        self.active_entered_at = Some(now);

        let in_attention_grace = self
            .attention_jump_grace_until
            .map(|until| now <= until)
            .unwrap_or(false);
        if in_attention_grace {
            // Focus just landed from an Attention Queue jump that already flashed the Return Recap;
            // keep that card visible and don't double-trigger.
            self.attention_jump_grace_until = None;
            return (false, departed_info, None);
        }

        if switched_away {
            self.active_glimpse_thread_key = None;
        }

        if next_class == ReturnRecapSurfaceClass::Excluded {
            return (switched_away, departed_info, None);
        }

        let Some(key) = normalized else {
            return (switched_away, departed_info, None);
        };

        let Some(dep) = self.departed.get(&key).copied() else {
            return (switched_away, departed_info, None);
        };
        let away = now.saturating_duration_since(dep.left_at);
        let threshold = match next_class {
            ReturnRecapSurfaceClass::Conversational => {
                if dep.interfered {
                    min_away_interfered
                } else {
                    min_away_general
                }
            }
            ReturnRecapSurfaceClass::DeepWork => min_away_general,
            ReturnRecapSurfaceClass::Excluded => return (switched_away, departed_info, None),
        };
        if away < threshold {
            return (switched_away, departed_info, None);
        }

        (switched_away, departed_info, Some((away.as_secs(), dep.interfered)))
    }

    /// Checks per-thread cooldown & turn-hash freshness, then records that a recap for
    /// `(thread_key, turn_hash)` is being shown now. Returns `Some(glimpse_gen)` when allowed.
    fn try_claim_show(
        &mut self,
        thread_key: &str,
        turn_hash: &str,
        away_secs: u64,
        now: Instant,
        cooldown: Duration,
    ) -> Option<u64> {
        let key = thread_key.trim().to_ascii_lowercase();
        if let Some(prev) = self.last_shown.get(&key) {
            let since_shown = now.saturating_duration_since(prev.shown_at);
            let same_turn = !turn_hash.is_empty() && prev.turn_hash == turn_hash;
            if same_turn && away_secs < REENTRY_SAME_TURN_SUPPRESS_SECS {
                return None;
            }
            if same_turn && since_shown < cooldown {
                return None;
            }
            if !same_turn && since_shown < Duration::from_secs(5) {
                return None;
            }
        }
        self.last_shown.insert(
            key.clone(),
            ShownRecapRecord {
                shown_at: now,
                turn_hash: turn_hash.to_string(),
            },
        );
        if self.last_shown.len() > 256 {
            let oldest = self
                .last_shown
                .iter()
                .min_by_key(|(_, rec)| rec.shown_at)
                .map(|(k, _)| k.clone());
            if let Some(k) = oldest {
                self.last_shown.remove(&k);
            }
        }
        self.active_glimpse_gen = self.active_glimpse_gen.wrapping_add(1);
        self.active_glimpse_thread_key = Some(key);
        Some(self.active_glimpse_gen)
    }

    fn claim_attention_jump(
        &mut self,
        thread_key: &str,
        turn_hash: &str,
        now: Instant,
    ) -> u64 {
        let key = thread_key.trim().to_ascii_lowercase();
        self.last_shown.insert(
            key.clone(),
            ShownRecapRecord {
                shown_at: now,
                turn_hash: turn_hash.to_string(),
            },
        );
        self.attention_jump_grace_until =
            Some(now + Duration::from_secs(REENTRY_ATTENTION_JUMP_GRACE_SECS));
        self.active_glimpse_gen = self.active_glimpse_gen.wrapping_add(1);
        self.active_glimpse_thread_key = Some(key);
        self.active_glimpse_gen
    }

    fn current_gen(&self) -> u64 {
        self.active_glimpse_gen
    }

    fn active_glimpse_matches(&self, thread_key: &str) -> bool {
        self.active_glimpse_thread_key
            .as_deref()
            .is_some_and(|k| k.eq_ignore_ascii_case(thread_key.trim()))
    }

    fn bump_gen(&mut self) -> u64 {
        self.attention_jump_grace_until = None;
        self.active_glimpse_thread_key = None;
        self.active_glimpse_gen = self.active_glimpse_gen.wrapping_add(1);
        self.active_glimpse_gen
    }
}

pub struct WorkContextRuntime {
    reentry: Mutex<ReentryTracker>,
    /// Most recent redacted user prompt dictated or asked into each normalized `surface_key`
    /// (works across all apps, including web chats, messaging apps, editors, and terminals).
    recent_user_prompts: Mutex<HashMap<String, String>>,
    /// Bounded in-RAM screen text memory per normalized `surface_key` for universal departure
    /// anchoring and departure-vs-return reply diffs across all apps.
    surface_snapshots: Mutex<HashMap<String, SurfaceScreenMemory>>,
    brief_inflight: AtomicBool,
    thread_inflight: Mutex<HashSet<String>>,
    rename_targets: Mutex<HashMap<String, ThreadRenameTarget>>,
    /// Serializes background on-device `embedded-llm` calls so a burst of finishing agent turns
    /// never queues multiple concurrent Metal generations behind foreground Ask/dictation.
    bg_embedded_semaphore: Arc<tokio::sync::Semaphore>,
    scheduler_task: Mutex<Option<tauri::async_runtime::JoinHandle<()>>>,
}

impl Default for WorkContextRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkContextRuntime {
    pub fn new() -> Self {
        Self {
            reentry: Mutex::new(ReentryTracker::default()),
            recent_user_prompts: Mutex::new(HashMap::new()),
            surface_snapshots: Mutex::new(HashMap::new()),
            brief_inflight: AtomicBool::new(false),
            thread_inflight: Mutex::new(HashSet::new()),
            rename_targets: Mutex::new(HashMap::new()),
            bg_embedded_semaphore: Arc::new(tokio::sync::Semaphore::new(1)),
            scheduler_task: Mutex::new(None),
        }
    }
}

#[derive(Clone)]
enum BackgroundLlmTarget {
    Remote {
        config: shared_types::ModelConfig,
        api_key: Option<String>,
    },
    Embedded {
        model_id: String,
    },
}

/// Selects the best available model for low-priority background work-brief and thread-card
/// refinement. Supports both remote/Ollama models AND the on-device `embedded-llm` worker
/// (which yields cleanly to foreground dictation and Ask HUD via `run_background_llm`).
fn select_background_llm(state: &AppState) -> Option<BackgroundLlmTarget> {
    let settings = state.settings.read().clone();

    let try_candidate = |mut cfg: shared_types::ModelConfig| -> Option<BackgroundLlmTarget> {
        if cfg.provider == ProviderKind::Embedded {
            let ready_id = embedded_llm::resolve_downloaded_model_id(&cfg.model)?;
            return Some(BackgroundLlmTarget::Embedded {
                model_id: ready_id.to_string(),
            });
        }
        let api_key = state.secrets.get_for_provider(&cfg.provider);
        let needs_key = matches!(
            cfg.provider,
            ProviderKind::OpenAi | ProviderKind::Anthropic | ProviderKind::Gemini
        );
        if needs_key
            && api_key
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty()
        {
            return None;
        }
        cfg.temperature = 0.1;
        Some(BackgroundLlmTarget::Remote {
            config: cfg,
            api_key,
        })
    };

    if settings.use_watcher_model {
        if let Some(target) = try_candidate(settings.watcher_model.clone()) {
            return Some(target);
        }
    }
    if let Some(target) = try_candidate(settings.primary_model.clone()) {
        return Some(target);
    }

    // Fallback 1: downloaded local embedded model (e.g. Anchor Pill default) when enabled.
    if settings.local_chatbot_enabled {
        if let Some(ready_id) =
            embedded_llm::resolve_downloaded_model_id(&settings.anchor_pill.local_model.model)
        {
            return Some(BackgroundLlmTarget::Embedded {
                model_id: ready_id.to_string(),
            });
        }
    }

    // Fallback 2: fast lightweight cloud model if a provider API key is configured.
    for (provider, model) in [
        (ProviderKind::OpenAi, "gpt-4.1-mini"),
        (ProviderKind::Anthropic, "claude-3-5-haiku-latest"),
        (ProviderKind::Gemini, "gemini-2.5-flash"),
    ] {
        let key = state.secrets.get_for_provider(&provider);
        if key
            .as_deref()
            .map(str::trim)
            .is_some_and(|k| !k.is_empty())
        {
            return Some(BackgroundLlmTarget::Remote {
                config: shared_types::ModelConfig {
                    provider,
                    model: model.to_string(),
                    base_url: None,
                    temperature: 0.1,
                    max_tokens: 512,
                },
                api_key: key,
            });
        }
    }

    None
}

/// Runs a single background completion on either a remote/Ollama model or the idle-yielding
/// local `embedded-llm` worker. Returns `Ok(None)` if skipped to protect foreground latency.
async fn run_background_llm(
    state: &AppState,
    target: BackgroundLlmTarget,
    system_prompt: &str,
    user_text: &str,
    max_tokens: u32,
    timeout_secs: u64,
) -> Result<Option<String>> {
    match target {
        BackgroundLlmTarget::Remote {
            mut config,
            api_key,
        } => {
            config.max_tokens = max_tokens;
            let msg = VisionMessage {
                system_prompt: system_prompt.to_string(),
                user_text: user_text.to_string(),
                image_base64: None,
                image_mime: String::new(),
            };
            match tokio::time::timeout(
                Duration::from_secs(timeout_secs),
                complete_once(&config, api_key.as_deref(), &msg),
            )
            .await
            {
                Ok(Ok(raw)) => Ok(Some(raw)),
                Ok(Err(err)) => Err(err),
                Err(_) => Err(anyhow::anyhow!("remote background LLM timed out")),
            }
        }
        BackgroundLlmTarget::Embedded { model_id } => {
            let Ok(_permit) = state.work_context.bg_embedded_semaphore.acquire().await else {
                return Ok(None);
            };
            // Always yield to active foreground dictation or foreground embedded Ask generations.
            state
                .wait_for_dictation_priority_yield(Duration::from_secs(6))
                .await;
            let wait_deadline = Instant::now() + Duration::from_secs(4);
            while embedded_llm::is_embedded_llm_generating() && Instant::now() < wait_deadline {
                tokio::time::sleep(Duration::from_millis(150)).await;
            }
            if state.is_dictation_priority_active() || embedded_llm::is_embedded_llm_generating() {
                tracing::debug!(
                    "Deferring background embedded-llm call while foreground voice/Ask is active"
                );
                return Ok(None);
            }

            let cancel_flag = Arc::new(AtomicBool::new(false));
            let cancel_on_timeout = cancel_flag.clone();
            match tokio::time::timeout(
                Duration::from_secs(timeout_secs.max(20)),
                embedded_llm::complete_embedded_once(
                    &model_id,
                    system_prompt,
                    user_text,
                    0.1,
                    max_tokens,
                    cancel_flag,
                ),
            )
            .await
            {
                Ok(Ok(raw)) => Ok(Some(raw)),
                Ok(Err(err)) => Err(err),
                Err(_) => {
                    cancel_on_timeout.store(true, Ordering::Relaxed);
                    Err(anyhow::anyhow!("embedded background LLM timed out"))
                }
            }
        }
    }
}

/// Compiles (and caches in `memory.db`) the Multi-Day Work Brief.
/// Always succeeds immediately with a 0-ms deterministic brief if no background cloud/Ollama LLM
/// is available or if the LLM call fails.
pub async fn refresh_work_brief(state: &AppState, force: bool) -> Result<Option<CachedWorkBrief>> {
    let wc_settings = state.settings.read().work_context.clone();
    if !wc_settings.work_brief_enabled && !force {
        return Ok(None);
    }

    if state
        .work_context
        .brief_inflight
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return state.store.load_cached_work_brief();
    }
    struct ResetGuard<'a>(&'a AtomicBool);
    impl Drop for ResetGuard<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }
    let _guard = ResetGuard(&state.work_context.brief_inflight);

    let now_ms = Utc::now().timestamp_millis();
    let aliases = wc_settings.project_aliases;
    let fp = alias_fingerprint(&aliases);

    let store_read = state.store.clone();
    let aliases_read = aliases.clone();
    let (data, existing) = tokio::task::spawn_blocking(move || -> Result<_> {
        let data = store_read.build_work_brief_data(&aliases_read, None, now_ms)?;
        let existing = store_read.load_cached_work_brief()?;
        Ok((data, existing))
    })
    .await??;

    if data.workstreams.is_empty() {
        return Ok(existing);
    }

    if !force {
        if let Some(ref cached) = existing {
            if cached.alias_fingerprint == fp
                && cached.source_max_episode_ms >= data.source_max_episode_ms
                && (cached.is_llm_compiled || select_background_llm(state).is_none())
            {
                return Ok(Some(cached.clone()));
            }
        }
    }

    // Try LLM rollup if a background remote or local embedded model is available; otherwise fall
    // back to the 0-ms deterministic brief.
    let mut compiled_markdown: Option<String> = None;
    let mut is_llm_compiled = false;

    if let Some(target) = select_background_llm(state) {
        let ws_payload: Vec<serde_json::Value> = data
            .workstreams
            .iter()
            .enumerate()
            .take(24)
            .map(|(idx, ws)| {
                json!({
                    "idx": idx,
                    "workspace": ws.workspace_slug,
                    "project": ws.project_name,
                    "label": ws.label,
                    "dictations": ws.dictation_count,
                    "asks": ws.ask_count,
                    "episodes": ws.episode_count,
                    "snippets": ws.recent_snippets,
                })
            })
            .collect();
        let alias_payload: Vec<serde_json::Value> = aliases
            .iter()
            .map(|a| json!({"alias": a.alias, "name": a.name, "mission": a.mission}))
            .collect();
        let user_prompt = serde_json::to_string(&json!({
            "projectAliases": alias_payload,
            "recentMeetings": data.recent_meeting_titles,
            "workstreams": ws_payload,
        }))
        .unwrap_or_default();

        match run_background_llm(
            state,
            target,
            WORK_BRIEF_SYSTEM_PROMPT,
            &user_prompt,
            900,
            25,
        )
        .await
        {
            Ok(Some(raw)) => {
                if let Some(rendered) =
                    parse_and_render_llm_work_brief(&raw, &data, &aliases, now_ms, 2200)
                {
                    compiled_markdown = Some(rendered);
                    is_llm_compiled = true;
                }
            }
            Ok(None) => {}
            Err(err) => {
                tracing::debug!(%err, "Work Brief LLM rollup failed; falling back to deterministic brief");
            }
        }
    }

    let brief_markdown = match compiled_markdown
        .or_else(|| render_deterministic_work_brief(&data, now_ms, 2200))
    {
        Some(md) => md,
        None => return Ok(existing),
    };

    let cached = CachedWorkBrief {
        generated_at_ms: now_ms,
        source_max_episode_ms: data.source_max_episode_ms,
        brief_markdown,
        alias_fingerprint: fp,
        is_llm_compiled,
    };
    let store_save = state.store.clone();
    let cached_save = cached.clone();
    let _ = tokio::task::spawn_blocking(move || store_save.save_cached_work_brief(&cached_save))
        .await;
    Ok(Some(cached))
}

/// Spawns the low-frequency background scheduler that keeps `work_brief_cache` warm whenever
/// new work episodes arrive.
pub(crate) fn spawn_work_brief_scheduler(state: AppState) {
    let bg = state.clone();
    let task = tauri::async_runtime::spawn(async move {
        tokio::time::sleep(Duration::from_secs(20)).await;
        loop {
            if let Err(err) = refresh_work_brief(&bg, false).await {
                tracing::debug!(%err, "Work Brief scheduled refresh skipped");
            }
            tokio::time::sleep(Duration::from_secs(BRIEF_SCHEDULER_INTERVAL_SECS)).await;
        }
    });
    *state.work_context.scheduler_task.lock() = Some(task);
}

/// Triggers a non-blocking Work Brief refresh if the cached brief is absent or stale.
pub(crate) fn maybe_trigger_async_work_brief_refresh(state: &AppState) {
    let st = state.clone();
    tauri::async_runtime::spawn(async move {
        let _ = refresh_work_brief(&st, false).await;
    });
}

// ============================================================================
// Live Thread Catch-Up Enrichment + Optional Auto-Rename
// ============================================================================

#[derive(Clone)]
pub(crate) enum ThreadRenameTarget {
    Orca(Box<adapters::OrcaAgentSession>),
    Antigravity { conversation_id: String },
    None,
}

fn truncate_inline_quote(raw: &str, max_chars: usize) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let cut: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{}…", cut.trim_end())
}

fn format_attention_preview_from_card(card: &ThreadCatchupCard) -> String {
    if let Some(prompt) = card
        .last_user_message
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        format!(
            "You: \"{}\"\n{}\nNext: {}",
            truncate_inline_quote(prompt, 110),
            card.what_happened,
            card.next_step
        )
    } else {
        format!("{}\nNext: {}", card.what_happened, card.next_step)
    }
}

fn format_reentry_card_markdown(card: &ThreadCatchupCard) -> String {
    let prompt = card
        .last_user_message
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let what = card.what_happened.trim();
    let next = card.next_step.trim();

    if card.source_kind == SURFACE_KIND_WORK {
        let mut lines = Vec::with_capacity(3);
        if let Some(p) = prompt {
            lines.push(format!("- **You noted:** \"{}\"", truncate_inline_quote(p, 140)));
        }
        if !what.is_empty() {
            lines.push(format!("- **Where you left off:** {what}"));
        }
        if !next.is_empty() && !next.eq_ignore_ascii_case(what) {
            lines.push(format!("- **Next:** {next}"));
        }
        return lines.join("\n");
    }

    let reply_label = if card.source_kind == SURFACE_KIND_CHAT {
        "Latest"
    } else {
        "Reply"
    };
    if let Some(p) = prompt {
        format!(
            "- **You asked:** \"{}\"\n- **{reply_label}:** {}\n- **Next:** {}",
            truncate_inline_quote(p, 140),
            what,
            next
        )
    } else {
        format!("- **{reply_label}:** {}\n- **Next:** {}", what, next)
    }
}

/// Patches an already-queued Attention Queue item in place (never re-enqueues resolved items)
/// once the background LLM finishes compiling a fresher `(live_title, what_happened, next_step)`.
fn update_live_attention_item_from_card(
    state: &AppState,
    dedupe_key: &str,
    card: &ThreadCatchupCard,
) {
    let preview = format_attention_preview_from_card(card);
    let updated = state
        .attention_queue
        .write()
        .update_item_display_by_dedupe_key(dedupe_key, &card.live_title, &preview);
    if updated {
        crate::attention::emit_attention_snapshot(state);
    }
}

/// Records a finished/blocked agent turn into `thread_catchup_cards` immediately (0 ms) and
/// spawns a deduplicated background LLM refinement pass that:
///   1. Updates the persisted `ThreadCatchupCard` with a crisp `(live_title, what_happened, next_step)`.
///   2. Upgrades any live Attention Queue card for that thread in place.
///   3. Optionally renames drifted Orca / Antigravity thread titles when `auto_rename_agent_threads` is ON.
///
/// Returns `(display_title, display_preview)` to use right away for the Attention Queue item.
#[allow(clippy::too_many_arguments)]
pub(crate) fn observe_agent_thread_turn(
    state: &AppState,
    thread_key: &str,
    context_key: Option<String>,
    source_kind: &str,
    display_source: &str,
    observed_title: &str,
    last_user_message: Option<&str>,
    last_assistant_message: &str,
    reason: &str,
    rename_target: ThreadRenameTarget,
) -> (String, String) {
    let now_ms = Utc::now().timestamp_millis();
    if !matches!(rename_target, ThreadRenameTarget::None) {
        let mut targets = state.work_context.rename_targets.lock();
        if targets.len() >= 120 && !targets.contains_key(thread_key) {
            if let Some(evict) = targets.keys().next().cloned() {
                targets.remove(&evict);
            }
        }
        targets.insert(thread_key.to_string(), rename_target.clone());
    }

    let cached_user_prompt = last_user_message
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            let ck = context_key.as_deref()?.trim().to_ascii_lowercase();
            if ck.is_empty() {
                return None;
            }
            state.work_context.recent_user_prompts.lock().get(&ck).cloned()
        });

    let previous_summary = state
        .store
        .get_thread_catchup_card(thread_key)
        .ok()
        .flatten()
        .map(|prev| prev.what_happened)
        .filter(|s| !s.trim().is_empty());

    let det_card = build_deterministic_thread_card(
        thread_key,
        context_key,
        source_kind,
        display_source,
        observed_title,
        cached_user_prompt.as_deref(),
        last_assistant_message,
        reason,
        now_ms,
    );

    let saved_card = match state.store.upsert_thread_catchup_card(det_card.clone()) {
        Ok(c) => c,
        Err(err) => {
            tracing::debug!(%err, thread_key, "failed to persist deterministic thread catch-up card");
            det_card
        }
    };

    let immediate_title = saved_card.live_title.clone();
    let immediate_preview = format_attention_preview_from_card(&saved_card);

    // If this exact turn is already LLM-refined or no background LLM is available, stop here.
    if saved_card.is_llm_refined || last_assistant_message.trim().len() < 24 {
        return (immediate_title, immediate_preview);
    }

    let Some(llm_target) = select_background_llm(state) else {
        return (immediate_title, immediate_preview);
    };

    let inflight_key = format!("{}:{}", saved_card.thread_key, saved_card.last_turn_hash);
    {
        let mut inflight = state.work_context.thread_inflight.lock();
        if !inflight.insert(inflight_key.clone()) {
            return (immediate_title, immediate_preview);
        }
    }

    let st = state.clone();
    let msg_snippet: String = last_assistant_message.chars().take(1800).collect();
    let reason_owned = reason.to_string();
    let base_card = saved_card;

    tauri::async_runtime::spawn(async move {
        struct InflightGuard<'a>(&'a Mutex<HashSet<String>>, String);
        impl Drop for InflightGuard<'_> {
            fn drop(&mut self) {
                self.0.lock().remove(&self.1);
            }
        }
        let _guard = InflightGuard(&st.work_context.thread_inflight, inflight_key);

        let user_prompt = serde_json::to_string(&json!({
            "source": base_card.display_source,
            "observedTitle": base_card.observed_title,
            "lastUserMessage": base_card.last_user_message,
            "previousSummary": previous_summary,
            "statusReason": reason_owned,
            "latestAgentMessage": msg_snippet,
        }))
        .unwrap_or_default();

        let raw = match run_background_llm(
            &st,
            llm_target,
            THREAD_CARD_SYSTEM_PROMPT,
            &user_prompt,
            220,
            18,
        )
        .await
        {
            Ok(Some(text)) => text,
            Ok(None) => return,
            Err(err) => {
                tracing::debug!(%err, thread_key = %base_card.thread_key, "Thread catch-up LLM refine failed");
                return;
            }
        };

        let Some((live_title, what_happened, next_step)) = parse_llm_thread_card_json(&raw) else {
            return;
        };

        let mut refined = base_card.clone();
        refined.live_title = live_title;
        refined.what_happened = what_happened;
        refined.next_step = next_step;
        refined.is_llm_refined = true;
        refined.updated_at_ms = Utc::now().timestamp_millis();

        let store_save = st.store.clone();
        let refined_for_save = refined.clone();
        let Ok(Ok(persisted)) = tokio::task::spawn_blocking(move || {
            store_save.upsert_thread_catchup_card(refined_for_save)
        })
        .await
        else {
            return;
        };

        update_live_attention_item_from_card(&st, &persisted.thread_key, &persisted);

        // Live title sync (Orca chat/pane or Antigravity conversation) with cooldown & drift hysteresis
        let auto_rename = st.settings.read().work_context.auto_rename_agent_threads;
        let rename_now_ms = Utc::now().timestamp_millis();
        if auto_rename && should_auto_rename_thread(&persisted, rename_now_ms) {
            let rename_res = match rename_target {
                ThreadRenameTarget::Orca(ref sess) => {
                    adapters::rename_orca_agent_thread(sess, &persisted.live_title).await
                }
                ThreadRenameTarget::Antigravity { ref conversation_id } => {
                    adapters::rename_antigravity_conversation(
                        conversation_id,
                        &persisted.live_title,
                    )
                    .await
                }
                ThreadRenameTarget::None => return,
            };
            match rename_res {
                Ok(()) => {
                    tracing::info!(
                        thread_key = %persisted.thread_key,
                        old_title = %persisted.observed_title,
                        new_title = %persisted.live_title,
                        "Auto-renamed drifted agent thread title"
                    );
                    let store_rec = st.store.clone();
                    let tk = persisted.thread_key.clone();
                    let prev_t = persisted.observed_title.clone();
                    let nt = persisted.live_title.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        store_rec.record_thread_auto_rename(&tk, &prev_t, &nt, rename_now_ms)
                    })
                    .await;
                }
                Err(err) => {
                    tracing::debug!(
                        %err,
                        thread_key = %persisted.thread_key,
                        "Skipped auto-rename for agent thread"
                    );
                }
            }
        }
    });

    (immediate_title, immediate_preview)
}

/// Reverts the most recent Bugle auto-rename for `thread_key`: restores the previous title in
/// Orca / Antigravity when the target handle is available, and permanently sets
/// `user_title_locked = true` in SQLite so Bugle never auto-renames that thread again.
pub(crate) async fn revert_thread_auto_rename(
    state: &AppState,
    thread_key: &str,
) -> Result<Option<ThreadCatchupCard>, String> {
    let key = thread_key.trim().to_string();
    if key.is_empty() {
        return Ok(None);
    }

    let store_get = state.store.clone();
    let key_get = key.clone();
    let existing = tokio::task::spawn_blocking(move || store_get.get_thread_catchup_card(&key_get))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;

    let Some(existing) = existing else {
        return Ok(None);
    };

    let restore_title = existing
        .previous_title_before_rename
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let init = existing.initial_title.trim();
            if init.is_empty() { None } else { Some(init) }
        })
        .unwrap_or_else(|| existing.observed_title.trim())
        .to_string();

    if !restore_title.is_empty() {
        let cached_target = state
            .work_context
            .rename_targets
            .lock()
            .get(&key)
            .cloned()
            .or_else(|| {
                key.strip_prefix("external-agent:antigravity:")
                    .filter(|id| !id.trim().is_empty())
                    .map(|id| ThreadRenameTarget::Antigravity {
                        conversation_id: id.to_string(),
                    })
            });

        if let Some(target) = cached_target {
            let res = match target {
                ThreadRenameTarget::Orca(ref sess) => {
                    adapters::rename_orca_agent_thread(sess, &restore_title).await
                }
                ThreadRenameTarget::Antigravity { ref conversation_id } => {
                    adapters::rename_antigravity_conversation(conversation_id, &restore_title).await
                }
                ThreadRenameTarget::None => Ok(()),
            };
            if let Err(err) = res {
                tracing::debug!(
                    %err,
                    thread_key = %key,
                    restore_title = %restore_title,
                    "Could not push reverted title to host app (tab may be closed); locking card locally"
                );
            }
        }
    }

    let store_rev = state.store.clone();
    let key_rev = key.clone();
    let reverted = tokio::task::spawn_blocking(move || store_rev.revert_thread_auto_rename(&key_rev))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;

    if let Some(ref card) = reverted {
        update_live_attention_item_from_card(state, &card.thread_key, card);
    }

    Ok(reverted)
}

// ============================================================================
// Re-Entry Glimpse Card on Focus Switch
// ============================================================================

fn format_away_duration(away_secs: u64) -> String {
    if away_secs < 90 {
        format!("{away_secs}s")
    } else if away_secs < 3600 {
        format!("{}m", away_secs / 60)
    } else {
        format!("{}h {}m", away_secs / 3600, (away_secs % 3600) / 60)
    }
}

fn find_matching_thread_card(
    store: &ContextStore,
    win: &ActiveWindowInfo,
) -> Option<ThreadCatchupCard> {
    if let Some(surface_key) = canonical_surface_key(win) {
        if let Ok(Some(card)) = store.find_thread_catchup_by_context_key(&surface_key) {
            return Some(card);
        }
        let fallback_thread_key = surface_thread_key_for(&surface_key);
        if let Ok(Some(card)) = store.get_thread_catchup_card(&fallback_thread_key) {
            return Some(card);
        }
    }
    // Fallback for standalone Antigravity / Claude Code / Codex windows without a matching
    // context_key: match recently updated native agent cards by title substring only.
    let title_low = win.window_title.trim().to_ascii_lowercase();
    if title_low.len() < 4 {
        return None;
    }
    let cards = store.list_thread_catchup_cards(24).ok()?;
    cards.into_iter().find(|c| {
        if !is_native_agent_source_kind(&c.source_kind) {
            return false;
        }
        let obs = c.observed_title.trim().to_ascii_lowercase();
        let live = c.live_title.trim().to_ascii_lowercase();
        (obs.len() >= 5 && title_low.contains(&obs))
            || (live.len() >= 5 && title_low.contains(&live))
    })
}

/// Immediately dismisses any visible Thread Re-Entry Catch-Up card (e.g. when the user starts
/// speaking/dictating or switches away).
pub(crate) fn dismiss_reentry_card(state: &AppState) {
    state.work_context.reentry.lock().bump_gen();
    state.dismiss_card(REENTRY_CARD_ID);
}

/// Persists (or updates) a universal Return Recap anchor for ANY non-excluded app/tab/chat surface.
/// Never overwrites or downgrades a richer Tier-1 native agent card (`orca`, `antigravity`,
/// `claude-code`, `codex`) bound to the same `surface_key`.
#[allow(clippy::too_many_arguments)]
fn upsert_universal_surface_card(
    state: &AppState,
    surface_key: &str,
    win: &ActiveWindowInfo,
    surface_class: ReturnRecapSurfaceClass,
    user_prompt: Option<&str>,
    latest_text: &str,
    reason: &str,
    allow_llm_refine: bool,
) -> Option<ThreadCatchupCard> {
    if surface_class == ReturnRecapSurfaceClass::Excluded {
        return None;
    }
    let clean_key = surface_key.trim();
    if clean_key.is_empty() {
        return None;
    }

    // Protect Tier-1 native agent transcript cards from being clobbered by screen/dictation fallbacks.
    if let Ok(Some(existing_ctx)) = state.store.find_thread_catchup_by_context_key(clean_key) {
        if is_native_agent_source_kind(&existing_ctx.source_kind) {
            if let Some(prompt) = user_prompt.map(str::trim).filter(|s| !s.is_empty()) {
                let _ = state
                    .store
                    .record_thread_user_prompt_by_context_key(clean_key, prompt);
            }
            return None;
        }
    }

    let thread_key = surface_thread_key_for(clean_key);
    let source_kind = match surface_class {
        ReturnRecapSurfaceClass::Conversational => SURFACE_KIND_CHAT,
        ReturnRecapSurfaceClass::DeepWork => SURFACE_KIND_WORK,
        ReturnRecapSurfaceClass::Excluded => return None,
    };
    let display_source = surface_display_source(win);
    let observed_title = surface_display_title(win);

    let effective_prompt = user_prompt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            state
                .work_context
                .recent_user_prompts
                .lock()
                .get(&clean_key.to_ascii_lowercase())
                .cloned()
        });

    let trimmed_latest = latest_text.trim();
    let fallback_latest = if !trimmed_latest.is_empty() {
        trimmed_latest.to_string()
    } else if effective_prompt.is_some() {
        if surface_class == ReturnRecapSurfaceClass::Conversational {
            format!("Sent your last message in {display_source}.")
        } else {
            format!("Captured your note on {observed_title}.")
        }
    } else {
        return None;
    };

    let now_ms = Utc::now().timestamp_millis();
    let det_card = build_deterministic_thread_card(
        &thread_key,
        Some(clean_key.to_string()),
        source_kind,
        &display_source,
        &observed_title,
        effective_prompt.as_deref(),
        &fallback_latest,
        reason,
        now_ms,
    );

    let saved = state.store.upsert_thread_catchup_card(det_card).ok()?;

    if allow_llm_refine
        && surface_class == ReturnRecapSurfaceClass::Conversational
        && !saved.is_llm_refined
        && trimmed_latest.chars().count() >= 60
    {
        if let Some(llm_target) = select_background_llm(state) {
            let inflight_key = format!("{}:{}", saved.thread_key, saved.last_turn_hash);
            let claimed = state
                .work_context
                .thread_inflight
                .lock()
                .insert(inflight_key.clone());
            if claimed {
                let st = state.clone();
                let msg_snippet: String = trimmed_latest.chars().take(1600).collect();
                let reason_owned = reason.to_string();
                let base_card = saved.clone();
                tauri::async_runtime::spawn(async move {
                    struct InflightGuard<'a>(&'a Mutex<HashSet<String>>, String);
                    impl Drop for InflightGuard<'_> {
                        fn drop(&mut self) {
                            self.0.lock().remove(&self.1);
                        }
                    }
                    let _guard = InflightGuard(&st.work_context.thread_inflight, inflight_key);

                    let user_payload = serde_json::to_string(&json!({
                        "source": base_card.display_source,
                        "observedTitle": base_card.observed_title,
                        "lastUserMessage": base_card.last_user_message,
                        "statusReason": reason_owned,
                        "latestAgentMessage": msg_snippet,
                    }))
                    .unwrap_or_default();

                    let Ok(Some(raw)) = run_background_llm(
                        &st,
                        llm_target,
                        THREAD_CARD_SYSTEM_PROMPT,
                        &user_payload,
                        200,
                        18,
                    )
                    .await
                    else {
                        return;
                    };

                    let Some((live_title, what_happened, next_step)) =
                        parse_llm_thread_card_json(&raw)
                    else {
                        return;
                    };

                    let mut refined = base_card.clone();
                    refined.live_title = live_title;
                    refined.what_happened = what_happened;
                    refined.next_step = next_step;
                    refined.is_llm_refined = true;
                    refined.updated_at_ms = Utc::now().timestamp_millis();

                    let store_save = st.store.clone();
                    let refined_for_save = refined.clone();
                    let Ok(Ok(persisted)) = tokio::task::spawn_blocking(move || {
                        store_save.upsert_thread_catchup_card(refined_for_save)
                    })
                    .await
                    else {
                        return;
                    };

                    // If this universal Return Recap card is currently on screen, smoothly upgrade it.
                    if st
                        .work_context
                        .reentry
                        .lock()
                        .active_glimpse_matches(&persisted.thread_key)
                    {
                        let subtitle = format!("Return recap · {}", persisted.display_source);
                        let gen_id = st.work_context.reentry.lock().current_gen();
                        display_reentry_hud_card(&st, &persisted, subtitle, None, gen_id);
                    }
                });
            }
        }
    }

    Some(saved)
}

/// Observes a non-redacted screen context snapshot across ANY app (called from
/// `prompt_routing::collect_now_with_trigger`).
/// - Caches the latest redacted screen text per canonical surface key for departure anchoring.
/// - On returning to a `Conversational` surface (e.g., ChatGPT/Claude/Gemini web, Cursor/VS Code
///   chat, Slack, Discord), diffs departure screen text vs. current screen text to detect newly
///   arrived replies without any per-app API integration.
pub(crate) fn observe_context_snapshot(state: &AppState, snapshot: &ContextSnapshot) {
    if snapshot.redacted || snapshot.window.is_private {
        return;
    }
    let trimmed = snapshot.combined_text.trim();
    if trimmed.len() < 16 {
        return;
    }
    let surface_class = classify_return_recap_surface(&state.adapter_registry, &snapshot.window);
    if surface_class == ReturnRecapSurfaceClass::Excluded {
        return;
    }
    let Some(surface_key) = canonical_surface_key(&snapshot.window) else {
        return;
    };
    let norm_key = surface_key.to_ascii_lowercase();
    let bounded_text: String = trimmed.chars().take(4000).collect();

    let departure_text_to_diff = {
        let mut snaps = state.work_context.surface_snapshots.lock();
        if snaps.len() >= 128 && !snaps.contains_key(&norm_key) {
            if let Some(oldest) = snaps
                .iter()
                .min_by_key(|(_, mem)| mem.captured_at)
                .map(|(k, _)| k.clone())
            {
                snaps.remove(&oldest);
            }
        }
        let entry = snaps.entry(norm_key).or_insert_with(|| SurfaceScreenMemory {
            last_text: String::new(),
            departure_text: None,
            captured_at: Instant::now(),
        });
        entry.last_text = bounded_text.clone();
        entry.captured_at = Instant::now();
        if surface_class == ReturnRecapSurfaceClass::Conversational {
            entry.departure_text.take()
        } else {
            None
        }
    };

    // If we just returned to a conversational surface and new lines appeared since we left
    // (e.g. a web AI chat or messaging thread replied while we were away), upgrade its anchor.
    let Some(prev_text) = departure_text_to_diff else {
        return;
    };
    let added = context_engine::compute_added_lines(&prev_text, &bounded_text, 480);
    if added.trim().chars().count() < 28 {
        return;
    }

    let st = state.clone();
    let win = snapshot.window.clone();
    tauri::async_runtime::spawn(async move {
        let st_block = st.clone();
        let sk = surface_key.clone();
        let w = win.clone();
        let added_for_save = added.clone();
        let saved = tokio::task::spawn_blocking(move || {
            upsert_universal_surface_card(
                &st_block,
                &sk,
                &w,
                surface_class,
                None,
                &added_for_save,
                "New activity while you were away",
                true,
            )
        })
        .await
        .ok()
        .flatten();

        if let Some(card) = saved {
            if st
                .work_context
                .reentry
                .lock()
                .active_glimpse_matches(&card.thread_key)
            {
                let subtitle = format!("Return recap · updated · {}", card.display_source);
                let gen_id = st.work_context.reentry.lock().current_gen();
                display_reentry_hud_card(&st, &card, subtitle, None, gen_id);
            }
        }
    });
}

/// Anchors a departing window's screen context into `thread_catchup_cards` (non-blocking) when the
/// user either interacted there (dictation/Ask) or dwelled meaningfully, and captures its
/// `departure_text` so returning later can detect newly arrived replies.
fn anchor_departed_surface(state: &AppState, departed: DepartedWindowInfo) {
    if departed.surface_class == ReturnRecapSurfaceClass::Excluded {
        return;
    }
    let norm_key = departed.key.to_ascii_lowercase();

    // Snapshot `departure_text` from our in-RAM screen memory (falling back to latest_snapshot).
    let mut screen_text = {
        let mut snaps = state.work_context.surface_snapshots.lock();
        if let Some(mem) = snaps.get_mut(&norm_key) {
            if !mem.last_text.trim().is_empty() {
                mem.departure_text = Some(mem.last_text.clone());
                Some(mem.last_text.clone())
            } else {
                None
            }
        } else {
            None
        }
    };

    if screen_text.is_none() {
        if let Some(latest) = state.store.latest_snapshot() {
            if !latest.redacted
                && canonical_surface_key(&latest.window)
                    .is_some_and(|k| k.eq_ignore_ascii_case(&departed.key))
                && !latest.combined_text.trim().is_empty()
            {
                let bounded: String = latest.combined_text.trim().chars().take(4000).collect();
                let mut snaps = state.work_context.surface_snapshots.lock();
                snaps.insert(
                    norm_key.clone(),
                    SurfaceScreenMemory {
                        last_text: bounded.clone(),
                        departure_text: Some(bounded.clone()),
                        captured_at: Instant::now(),
                    },
                );
                screen_text = Some(bounded);
            }
        }
    }

    let has_prompt = state
        .work_context
        .recent_user_prompts
        .lock()
        .contains_key(&norm_key);

    let min_dwell = match departed.surface_class {
        ReturnRecapSurfaceClass::Conversational => SURFACE_ANCHOR_MIN_DWELL_CHAT_SECS,
        ReturnRecapSurfaceClass::DeepWork => SURFACE_ANCHOR_MIN_DWELL_DEEP_WORK_SECS,
        ReturnRecapSurfaceClass::Excluded => return,
    };

    if !has_prompt && departed.dwelled_secs < min_dwell {
        return;
    }

    let excerpt = screen_text
        .as_deref()
        .map(|raw| context_engine::clean_screen_excerpt(raw, 260))
        .unwrap_or_default();

    let min_excerpt_chars = match departed.surface_class {
        ReturnRecapSurfaceClass::Conversational => 24,
        ReturnRecapSurfaceClass::DeepWork => 32,
        ReturnRecapSurfaceClass::Excluded => return,
    };
    if !has_prompt && excerpt.chars().count() < min_excerpt_chars {
        return;
    }

    let reason = match departed.surface_class {
        ReturnRecapSurfaceClass::Conversational => "Check for a new reply or continue where you left off",
        ReturnRecapSurfaceClass::DeepWork => "Resume where you left off",
        ReturnRecapSurfaceClass::Excluded => return,
    };

    let st = state.clone();
    // Use `tauri::async_runtime::spawn_blocking` (not `tokio::task::spawn_blocking`):
    // synchronous helpers may be called from threads without an entered Tokio runtime.
    tauri::async_runtime::spawn_blocking(move || {
        let _ = upsert_universal_surface_card(
            &st,
            &departed.key,
            &departed.window,
            departed.surface_class,
            None,
            &excerpt,
            reason,
            false,
        );
    });
}

/// Records a finalized user dictation or Ask HUD interaction across ANY app:
/// 1. Marks all *other* departed threads/surfaces as cognitively interfered (Monk et al. 2008).
/// 2. Caches the redacted prompt for the canonical `surface_key` and updates any existing card,
///    or creates a universal Return Recap anchor immediately so "You asked:" / "You noted:" works
///    even for web chats (ChatGPT, Claude, Gemini), Slack, Cursor, PRs, docs, and terminals.
pub(crate) fn record_user_prompt_activity(
    state: &AppState,
    card: &HudCard,
    cached_win: Option<&ActiveWindowInfo>,
) {
    let is_redacted = card
        .metadata
        .get("redacted")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if is_redacted {
        return;
    }
    let src = card.source.trim().to_ascii_lowercase();
    let is_dictation = matches!(src.as_str(), "live-dictation" | "voice-type" | "dictation");
    let is_ask = matches!(src.as_str(), "ask" | "voice-ask" | "hotkey");
    if !is_dictation && !is_ask {
        return;
    }

    let surface_key = cached_win
        .and_then(canonical_surface_key)
        .or_else(|| {
            card.metadata
                .get("contextKey")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        });

    state
        .work_context
        .reentry
        .lock()
        .mark_interference(surface_key.as_deref());

    let Some(sk) = surface_key else {
        return;
    };

    let raw_prompt = if is_dictation {
        card.markdown.trim()
    } else {
        card.subtitle.as_deref().map(str::trim).unwrap_or("")
    };
    let clean_prompt = shared_types::redact::redact_secrets_and_pii(raw_prompt);
    let snippet = truncate_inline_quote(&clean_prompt, 180);
    if snippet.is_empty() {
        return;
    }

    {
        let mut map = state.work_context.recent_user_prompts.lock();
        let norm = sk.to_ascii_lowercase();
        if map.len() >= 128 && !map.contains_key(&norm) {
            if let Some(first) = map.keys().next().cloned() {
                map.remove(&first);
            }
        }
        map.insert(norm, snippet.clone());
    }

    let Some(win) = cached_win.cloned() else {
        let store = state.store.clone();
        // Called from synchronous `AppState::finish_card_with_details` — must not assume
        // an ambient Tokio runtime context on the calling thread.
        tauri::async_runtime::spawn_blocking(move || {
            let _ = store.record_thread_user_prompt_by_context_key(&sk, &snippet);
        });
        return;
    };

    let surface_class = classify_return_recap_surface(&state.adapter_registry, &win);
    if surface_class == ReturnRecapSurfaceClass::Excluded {
        return;
    }

    let latest_text = if is_ask {
        let ans = shared_types::redact::redact_secrets_and_pii(card.markdown.trim());
        truncate_inline_quote(&ans, 240)
    } else {
        state
            .work_context
            .surface_snapshots
            .lock()
            .get(&sk.to_ascii_lowercase())
            .map(|mem| context_engine::clean_screen_excerpt(&mem.last_text, 240))
            .unwrap_or_default()
    };

    let reason = if is_ask {
        "Resume with Bugle's answer or ask a follow-up"
    } else if surface_class == ReturnRecapSurfaceClass::Conversational {
        "Check for a reply or continue where you left off"
    } else {
        "Resume where you left off"
    };

    let st = state.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _ = st.store.record_thread_user_prompt_by_context_key(&sk, &snippet);
        let _ = upsert_universal_surface_card(
            &st,
            &sk,
            &win,
            surface_class,
            Some(&snippet),
            &latest_text,
            reason,
            false,
        );
    });
}

fn display_reentry_hud_card(
    state: &AppState,
    card: &ThreadCatchupCard,
    subtitle: String,
    away_secs: Option<u64>,
    gen_id: u64,
) {
    let now = Utc::now();
    let hud_card = HudCard {
        id: REENTRY_CARD_ID.to_string(),
        title: card.live_title.clone(),
        subtitle: Some(subtitle),
        markdown: format_reentry_card_markdown(card),
        source: "thread_catchup".to_string(),
        status: HudCardStatus::Info,
        created_at: now,
        updated_at: now,
        actions: vec![HudCardAction {
            id: "dismiss".to_string(),
            label: "Got it".to_string(),
            style: HudActionStyle::Secondary,
            kind: HudActionKind::Dismiss,
            payload: None,
        }],
        metadata: json!({
            "kind": "thread_reentry_glimpse",
            "threadKey": card.thread_key,
            "awaySecs": away_secs,
            "hasUserPrompt": card.last_user_message.is_some(),
        }),
    };
    state.upsert_card(hud_card);

    let st = state.clone();
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(Duration::from_secs(REENTRY_CARD_AUTO_DISMISS_SECS)).await;
        if st.work_context.reentry.lock().current_gen() == gen_id {
            st.dismiss_card(REENTRY_CARD_ID);
        }
    });
}

/// Immediately hands off a Return Recap card to the main HUD when the user jumps to an Attention
/// Queue item (manual click, hotkey, or Auto-Next), so context stays visible after the queue card
/// auto-resolves.
pub(crate) fn show_reentry_card_for_attention_jump(state: &AppState, thread_key: &str) {
    if !state.settings.read().work_context.thread_reentry_card_enabled {
        return;
    }
    let key = thread_key.trim();
    if key.is_empty() {
        return;
    }
    let Ok(Some(card)) = state.store.get_thread_catchup_card(key) else {
        return;
    };
    let age_ms = Utc::now()
        .timestamp_millis()
        .saturating_sub(card.updated_at_ms);
    if age_ms > 24 * 3600 * 1000 {
        return;
    }
    let gen_id = state.work_context.reentry.lock().claim_attention_jump(
        &card.thread_key,
        &card.last_turn_hash,
        Instant::now(),
    );
    let subtitle = format!("Return recap · from queue · {}", card.display_source);
    display_reentry_hud_card(state, &card, subtitle, None, gen_id);
}

/// Called from `background.rs` on every non-redacted focused window change.
/// Tracks when you leave/return to ANY app, tab, channel, or agent thread, anchors departed
/// surfaces automatically, and surfaces a brief, auto-dismissing Return Recap card using
/// research-backed working-memory decay defaults (~20s after cognitive interference for chats,
/// 2m+ for general/deep-work surfaces).
pub(crate) fn handle_focused_window_changed(state: &AppState, win: &ActiveWindowInfo) {
    // Ignore focus changes into Bugle's own floating HUD so clicking/glancing at Bugle doesn't
    // reset your departure timer or dismiss the glimpse prematurely.
    if is_self_hud_window(win, std::process::id()) {
        return;
    }

    let wc = state.settings.read().work_context.clone();
    let surface_class = classify_return_recap_surface(&state.adapter_registry, win);
    let focus_key = canonical_surface_key(win);

    let now = Instant::now();
    let min_away_interfered = Duration::from_secs(REENTRY_MIN_AWAY_WITH_INTERFERENCE_SECS);
    let min_away_general = Duration::from_secs(REENTRY_MIN_AWAY_GENERAL_SECS);
    let interference_dwell = Duration::from_secs(REENTRY_INTERFERENCE_DWELL_SECS);
    let (should_dismiss, departed_prev, trigger) = state.work_context.reentry.lock().record_focus(
        focus_key.as_deref(),
        Some(win.clone()),
        surface_class,
        now,
        min_away_interfered,
        min_away_general,
        interference_dwell,
    );

    if should_dismiss {
        state.dismiss_card(REENTRY_CARD_ID);
    }

    if let Some(departed) = departed_prev {
        if wc.thread_reentry_card_enabled {
            anchor_departed_surface(state, departed);
        }
    }

    if !wc.thread_reentry_card_enabled {
        return;
    }

    let Some((away_secs, _interfered)) = trigger else {
        return;
    };

    let Some(card) = find_matching_thread_card(&state.store, win) else {
        return;
    };

    // Don't show stale catch-up cards older than 24 hours.
    let age_ms = Utc::now()
        .timestamp_millis()
        .saturating_sub(card.updated_at_ms);
    if age_ms > 24 * 3600 * 1000 {
        return;
    }

    let cooldown = Duration::from_secs(REENTRY_PER_THREAD_COOLDOWN_SECS);
    let Some(gen_id) = state.work_context.reentry.lock().try_claim_show(
        &card.thread_key,
        &card.last_turn_hash,
        away_secs,
        now,
        cooldown,
    ) else {
        return;
    };

    let subtitle = format!(
        "Return recap · away {} · {}",
        format_away_duration(away_secs),
        card.display_source
    );
    display_reentry_hud_card(state, &card, subtitle, Some(away_secs), gen_id);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_win(app: &str, title: &str, url: Option<&str>, ctx_key: Option<&str>) -> ActiveWindowInfo {
        ActiveWindowInfo {
            app_name: app.to_string(),
            window_title: title.to_string(),
            url: url.map(str::to_string),
            context_key: ctx_key.map(str::to_string),
            ..Default::default()
        }
    }

    #[test]
    fn canonical_surface_key_normalizes_context_keys_urls_and_unread_badges() {
        // 1. Explicit adapter context_key always wins verbatim.
        let slack = mk_win(
            "Slack",
            "(3) #eng - Acme - Slack",
            None,
            Some("slack:acme:#eng"),
        );
        assert_eq!(
            canonical_surface_key(&slack).as_deref(),
            Some("slack:acme:#eng")
        );

        // 2. Browser URLs strip query params (tokens!), fragments, userinfo, and trailing slashes.
        let chatgpt = mk_win(
            "Google Chrome",
            "Memory Architecture - Google Chrome",
            Some("https://chatgpt.com/c/abc-123/?token=sk-secret#bottom"),
            None,
        );
        assert_eq!(
            canonical_surface_key(&chatgpt).as_deref(),
            Some("url:chatgpt.com/c/abc-123")
        );
        assert_eq!(surface_display_source(&chatgpt), "Google Chrome · chatgpt.com");
        assert_eq!(surface_display_title(&chatgpt), "Memory Architecture");

        // 3. Generic internal browser pages skip URL keying and fall back cleanly.
        let newtab = mk_win("Google Chrome", "New Tab", Some("chrome://newtab"), None);
        assert_eq!(
            canonical_surface_key(&newtab).as_deref(),
            Some("win:google chrome::new tab")
        );

        // 4. Desktop windows strip leading unread counts "(3) " so the key stays stable.
        let mail_unread = mk_win("Mail", "(4) Re: Release checklist", None, None);
        let mail_read = mk_win("Mail", "Re: Release checklist", None, None);
        assert_eq!(
            canonical_surface_key(&mail_unread),
            canonical_surface_key(&mail_read)
        );
    }

    #[test]
    fn classifies_surfaces_declaratively_across_chats_deep_work_and_utilities() {
        let dir = std::env::temp_dir().join(format!(
            "bugle-work-ctx-surface-test-{}",
            uuid::Uuid::new_v4()
        ));
        let registry = adapters::init_adapter_registry(dir.clone(), &[], &[]);

        let chatgpt = mk_win(
            "Google Chrome",
            "ChatGPT",
            Some("https://chatgpt.com/c/123"),
            None,
        );
        assert_eq!(
            classify_return_recap_surface(&registry, &chatgpt),
            ReturnRecapSurfaceClass::Conversational
        );

        let slack = mk_win("Slack", "#eng - Acme - Slack", None, Some("slack:acme:#eng"));
        assert_eq!(
            classify_return_recap_surface(&registry, &slack),
            ReturnRecapSurfaceClass::Conversational
        );

        let pr = mk_win(
            "Google Chrome",
            "Fix noise gate · Pull Request #42",
            Some("https://github.com/acme/app/pull/42"),
            None,
        );
        assert_eq!(
            classify_return_recap_surface(&registry, &pr),
            ReturnRecapSurfaceClass::DeepWork
        );

        let vscode = mk_win("Visual Studio Code", "engine.rs — repo", None, None);
        assert_eq!(
            classify_return_recap_surface(&registry, &vscode),
            ReturnRecapSurfaceClass::DeepWork
        );

        let finder = mk_win("Finder", "Downloads", None, None);
        assert_eq!(
            classify_return_recap_surface(&registry, &finder),
            ReturnRecapSurfaceClass::Excluded
        );

        let mut priv_chat = chatgpt.clone();
        priv_chat.is_private = true;
        assert_eq!(
            classify_return_recap_surface(&registry, &priv_chat),
            ReturnRecapSurfaceClass::Excluded
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reentry_tracker_models_interference_cliff_deep_work_guard_turn_dedupe_and_attention_grace() {
        let mut tracker = ReentryTracker::default();
        let t0 = Instant::now();
        let min_interfered = Duration::from_secs(20);
        let min_general = Duration::from_secs(120);
        let dwell = Duration::from_secs(4);
        let cooldown = Duration::from_secs(45);
        let chat = ReturnRecapSurfaceClass::Conversational;
        let work = ReturnRecapSurfaceClass::DeepWork;
        let excl = ReturnRecapSurfaceClass::Excluded;

        // 1. Initial focus on thread A -> no re-entry yet.
        let (dismissed, departed, trig) = tracker.record_focus(
            Some("orca:a"),
            None,
            chat,
            t0,
            min_interfered,
            min_general,
            dwell,
        );
        assert!(!dismissed);
        assert!(departed.is_none());
        assert!(trig.is_none());

        // 2. Quick 12s hop to thread B (< 20s) even with dwell -> must NOT trigger on return.
        let (dismissed, _, trig) = tracker.record_focus(
            Some("orca:b"),
            None,
            chat,
            t0 + Duration::from_secs(10),
            min_interfered,
            min_general,
            dwell,
        );
        assert!(dismissed);
        assert!(trig.is_none());
        let (dismissed, _, trig) = tracker.record_focus(
            Some("orca:a"),
            None,
            chat,
            t0 + Duration::from_secs(22),
            min_interfered,
            min_general,
            dwell,
        );
        assert!(dismissed);
        assert!(trig.is_none(), "12s away is still inside active working memory");

        // 3. Switch to thread B for 25s (>= 4s dwell = cognitive interference, >= 20s away) -> MUST trigger!
        let _ = tracker.record_focus(
            Some("orca:b"),
            None,
            chat,
            t0 + Duration::from_secs(30),
            min_interfered,
            min_general,
            dwell,
        );
        let (switched, _, trig) = tracker.record_focus(
            Some("orca:a"),
            None,
            chat,
            t0 + Duration::from_secs(55),
            min_interfered,
            min_general,
            dwell,
        );
        assert!(switched);
        assert_eq!(trig, Some((25, true)));
        let gen1 = tracker
            .try_claim_show("orca:a", "turn-1", 25, t0 + Duration::from_secs(55), cooldown)
            .expect("first show for turn-1 should succeed");
        assert_eq!(gen1, 1);

        // 4. Returning again for the SAME turn-1 after only 25s must be suppressed; a NEW turn-2 MUST show!
        assert!(
            tracker
                .try_claim_show("orca:a", "turn-1", 25, t0 + Duration::from_secs(85), cooldown)
                .is_none(),
            "same turn within 2m suppress window must not spam"
        );
        assert!(
            tracker
                .try_claim_show("orca:a", "turn-2", 25, t0 + Duration::from_secs(85), cooldown)
                .is_some(),
            "brand-new reply should show immediately even inside cooldown"
        );

        // 5. DeepWork surfaces require the calmer 2m threshold even with cognitive interference
        //    (prevents noisy recaps on rapid IDE <-> PR/doc tab flips).
        let mut t_work = ReentryTracker::default();
        t_work.record_focus(
            Some("url:github.com/acme/repo/pull/42"),
            None,
            work,
            t0,
            min_interfered,
            min_general,
            dwell,
        );
        t_work.record_focus(
            Some("url:chatgpt.com/c/1"),
            None,
            chat,
            t0 + Duration::from_secs(10),
            min_interfered,
            min_general,
            dwell,
        );
        let (_, _, trig_30s) = t_work.record_focus(
            Some("url:github.com/acme/repo/pull/42"),
            None,
            work,
            t0 + Duration::from_secs(45),
            min_interfered,
            min_general,
            dwell,
        );
        assert!(
            trig_30s.is_none(),
            "35s away on a DeepWork PR must not spam"
        );
        t_work.record_focus(
            Some("url:chatgpt.com/c/1"),
            None,
            chat,
            t0 + Duration::from_secs(50),
            min_interfered,
            min_general,
            dwell,
        );
        let (_, _, trig_130s) = t_work.record_focus(
            Some("url:github.com/acme/repo/pull/42"),
            None,
            work,
            t0 + Duration::from_secs(180),
            min_interfered,
            min_general,
            dwell,
        );
        assert_eq!(trig_130s, Some((130, true)));

        // 6. Excluded surfaces (Finder, Settings, Media) NEVER trigger a Return Recap even after 5m.
        let mut t_excl = ReentryTracker::default();
        t_excl.record_focus(Some("win:finder::downloads"), None, excl, t0, min_interfered, min_general, dwell);
        t_excl.record_focus(Some("orca:a"), None, chat, t0 + Duration::from_secs(5), min_interfered, min_general, dwell);
        let (_, _, trig_excl) = t_excl.record_focus(
            Some("win:finder::downloads"),
            None,
            excl,
            t0 + Duration::from_secs(400),
            min_interfered,
            min_general,
            dwell,
        );
        assert!(trig_excl.is_none(), "Excluded surfaces must never trigger recaps");

        // 7. Explicit dictation/prompt interference marks departed conversational threads immediately.
        let mut t_dict = ReentryTracker::default();
        t_dict.record_focus(Some("url:claude.ai/chat/1"), None, chat, t0, min_interfered, min_general, dwell);
        t_dict.record_focus(None, None, excl, t0 + Duration::from_secs(5), min_interfered, min_general, dwell);
        t_dict.mark_interference(Some("url:chatgpt.com/c/other"));
        let (_, _, trig_dict) = t_dict.record_focus(
            Some("url:claude.ai/chat/1"),
            None,
            chat,
            t0 + Duration::from_secs(28),
            min_interfered,
            min_general,
            dwell,
        );
        assert_eq!(trig_dict, Some((23, true)));

        // 8. Attention Queue jump grace keeps the freshly handed-off card alive on immediate focus callback.
        tracker.claim_attention_jump("orca:c", "turn-9", t0 + Duration::from_secs(200));
        let (dismissed, _, trig_grace) = tracker.record_focus(
            Some("orca:c"),
            None,
            chat,
            t0 + Duration::from_secs(201),
            min_interfered,
            min_general,
            dwell,
        );
        assert!(!dismissed, "grace window must not dismiss handed-off card");
        assert!(trig_grace.is_none(), "grace window must not double-trigger");
    }

    #[test]
    fn formats_reentry_markdown_adaptively_across_native_agent_universal_chat_and_deep_work() {
        let native = build_deterministic_thread_card(
            "orca:term_1",
            Some("orca:wt|pane:1".into()),
            "orca",
            "Orca · bugle",
            "Docs Auto-Restart",
            Some("Why doesn't the docs server automatically restart?"),
            "Astro missed the second config edit and serve-docs.mjs never respawned it.\nWant me to update serve-docs.mjs?",
            "Asking a question",
            1_770_000_000_000,
        );
        let preview = format_attention_preview_from_card(&native);
        assert!(preview.starts_with("You: \"Why doesn't the docs server automatically restart?\""));
        assert!(preview.contains("Next:"));

        let md_native = format_reentry_card_markdown(&native);
        assert!(md_native.contains("- **You asked:** \"Why doesn't the docs server automatically restart?\""));
        assert!(md_native.contains("- **Reply:**"));
        assert!(md_native.contains("- **Next:**"));

        let web_chat = build_deterministic_thread_card(
            "surface:url:chatgpt.com/c/123",
            Some("url:chatgpt.com/c/123".into()),
            SURFACE_KIND_CHAT,
            "Google Chrome · chatgpt.com",
            "Memory Architecture",
            Some("Summarize the working memory decay studies."),
            "Monk et al. (2008) found resumption lag climbs steeply around 13 to 23 seconds.",
            "New activity while you were away",
            1_770_000_000_000,
        );
        let md_chat = format_reentry_card_markdown(&web_chat);
        assert!(md_chat.contains("- **You asked:** \"Summarize the working memory decay studies.\""));
        assert!(md_chat.contains("- **Latest:**"));

        let deep_work = build_deterministic_thread_card(
            "surface:url:github.com/acme/repo/pull/42",
            Some("url:github.com/acme/repo/pull/42".into()),
            SURFACE_KIND_WORK,
            "Google Chrome · github.com",
            "Fix noise gate · PR #42",
            Some("Double-check the attack release timing before approving."),
            "Reviewing dsp.rs hysteresis envelope and silence floor regression tests.",
            "Resume where you left off",
            1_770_000_000_000,
        );
        let md_work = format_reentry_card_markdown(&deep_work);
        assert!(md_work.contains("- **You noted:** \"Double-check the attack release timing before approving.\""));
        assert!(md_work.contains("- **Where you left off:**"));
    }
}
