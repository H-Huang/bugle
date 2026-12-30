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
const REENTRY_CARD_AUTO_DISMISS_SECS: u64 = 12;
const REENTRY_PER_THREAD_COOLDOWN_SECS: u64 = 60;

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
- Return ONLY valid JSON: {\"live_title\": \"3-6 word current topic title\", \"what_happened\": \"1 crisp sentence of what the agent just finished or found\", \"next_step\": \"1 crisp sentence of what it is waiting on or the next user decision\"}
- Stability rule for `live_title`: KEEP `observedTitle` verbatim whenever it still fits the overall task (especially if `latestAgentMessage` is a short status/meta reply or a single sub-step like running tests or checking git status). ONLY propose a different `live_title` when `observedTitle` is empty/generic (e.g. \"New Chat\", \"terminal\", \"zsh\", \"codex\") OR the conversation has clearly pivoted to a genuinely different task.
- Use `previousSummary` (when provided) together with `latestAgentMessage` to understand the broader thread context.
- Never include markdown fences, filler preambles, or raw code dumps.";

#[derive(Debug, Default)]
struct ReentryTracker {
    active_key: Option<String>,
    last_left_at: HashMap<String, Instant>,
    last_shown_at: HashMap<String, Instant>,
    active_glimpse_gen: u64,
}

impl ReentryTracker {
    /// Updates focus tracking for `next_key`. Returns `Some((away_secs, glimpse_gen))` when
    /// `next_key` is a return to a previously departed thread after `>= min_away` and outside
    /// the per-thread cooldown window.
    fn record_focus(
        &mut self,
        next_key: Option<&str>,
        now: Instant,
        min_away: Duration,
        cooldown: Duration,
    ) -> (bool, Option<(u64, u64)>) {
        let normalized = next_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());

        if self.active_key == normalized {
            return (false, None);
        }

        let switched_away = self.active_key.is_some();
        if let Some(prev) = self.active_key.take() {
            self.last_left_at.insert(prev, now);
            // Keep tracker bounded.
            if self.last_left_at.len() > 256 {
                let oldest = self
                    .last_left_at
                    .iter()
                    .min_by_key(|(_, ts)| *ts)
                    .map(|(k, _)| k.clone());
                if let Some(k) = oldest {
                    self.last_left_at.remove(&k);
                }
            }
        }

        self.active_key = normalized.clone();
        let Some(key) = normalized else {
            return (switched_away, None);
        };

        let Some(left_at) = self.last_left_at.get(&key).copied() else {
            return (switched_away, None);
        };
        let away = now.saturating_duration_since(left_at);
        if away < min_away {
            return (switched_away, None);
        }
        if let Some(shown_at) = self.last_shown_at.get(&key).copied() {
            if now.saturating_duration_since(shown_at) < cooldown {
                return (switched_away, None);
            }
        }

        self.last_shown_at.insert(key, now);
        self.active_glimpse_gen = self.active_glimpse_gen.wrapping_add(1);
        (switched_away, Some((away.as_secs(), self.active_glimpse_gen)))
    }

    fn current_gen(&self) -> u64 {
        self.active_glimpse_gen
    }

    fn bump_gen(&mut self) -> u64 {
        self.active_glimpse_gen = self.active_glimpse_gen.wrapping_add(1);
        self.active_glimpse_gen
    }
}

pub struct WorkContextRuntime {
    reentry: Mutex<ReentryTracker>,
    brief_inflight: AtomicBool,
    thread_inflight: Mutex<HashSet<String>>,
    rename_targets: Mutex<HashMap<String, ThreadRenameTarget>>,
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
            brief_inflight: AtomicBool::new(false),
            thread_inflight: Mutex::new(HashSet::new()),
            rename_targets: Mutex::new(HashMap::new()),
            scheduler_task: Mutex::new(None),
        }
    }
}

/// Selects a non-embedded background model config + optional API key so background summarization
/// never contends for the single-threaded local Metal worker used by foreground Ask / dictation.
fn select_background_llm(state: &AppState) -> Option<(shared_types::ModelConfig, Option<String>)> {
    let settings = state.settings.read().clone();
    let candidates: Vec<shared_types::ModelConfig> = if settings.use_watcher_model {
        vec![settings.watcher_model, settings.primary_model]
    } else {
        vec![settings.primary_model]
    };

    for mut cfg in candidates {
        if cfg.provider == ProviderKind::Embedded {
            continue;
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
            continue;
        }
        cfg.temperature = 0.1;
        return Some((cfg, api_key));
    }
    None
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

    // Try LLM rollup if a background cloud/Ollama model is configured; otherwise fall back to
    // the 0-ms deterministic brief.
    let mut compiled_markdown: Option<String> = None;
    let mut is_llm_compiled = false;

    if let Some((mut model_cfg, api_key)) = select_background_llm(state) {
        model_cfg.max_tokens = 900;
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

        let msg = VisionMessage {
            system_prompt: WORK_BRIEF_SYSTEM_PROMPT.to_string(),
            user_text: user_prompt,
            image_base64: None,
            image_mime: String::new(),
        };
        match tokio::time::timeout(
            Duration::from_secs(20),
            complete_once(&model_cfg, api_key.as_deref(), &msg),
        )
        .await
        {
            Ok(Ok(raw)) => {
                if let Some(rendered) =
                    parse_and_render_llm_work_brief(&raw, &data, &aliases, now_ms, 2200)
                {
                    compiled_markdown = Some(rendered);
                    is_llm_compiled = true;
                }
            }
            Ok(Err(err)) => {
                tracing::debug!(%err, "Work Brief LLM rollup failed; falling back to deterministic brief");
            }
            Err(_) => {
                tracing::debug!("Work Brief LLM rollup timed out; falling back to deterministic brief");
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

fn format_attention_preview_from_card(card: &ThreadCatchupCard) -> String {
    format!("{}\nNext: {}", card.what_happened, card.next_step)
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

    let Some((mut model_cfg, api_key)) = select_background_llm(state) else {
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

        model_cfg.max_tokens = 220;
        let user_prompt = serde_json::to_string(&json!({
            "source": base_card.display_source,
            "observedTitle": base_card.observed_title,
            "previousSummary": previous_summary,
            "statusReason": reason_owned,
            "latestAgentMessage": msg_snippet,
        }))
        .unwrap_or_default();

        let msg = VisionMessage {
            system_prompt: THREAD_CARD_SYSTEM_PROMPT.to_string(),
            user_text: user_prompt,
            image_base64: None,
            image_mime: String::new(),
        };

        let raw = match tokio::time::timeout(
            Duration::from_secs(12),
            complete_once(&model_cfg, api_key.as_deref(), &msg),
        )
        .await
        {
            Ok(Ok(text)) => text,
            Ok(Err(err)) => {
                tracing::debug!(%err, thread_key = %base_card.thread_key, "Thread catch-up LLM refine failed");
                return;
            }
            Err(_) => {
                tracing::debug!(thread_key = %base_card.thread_key, "Thread catch-up LLM refine timed out");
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
    if let Some(ctx_key) = win.context_key.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(Some(card)) = store.find_thread_catchup_by_context_key(ctx_key) {
            return Some(card);
        }
    }
    // Fallback for standalone Antigravity / Claude Code / Codex windows without an Orca context_key:
    // match recently updated thread cards whose observed/live title appears in the focused window title.
    let title_low = win.window_title.trim().to_ascii_lowercase();
    if title_low.len() < 4 {
        return None;
    }
    let cards = store.list_thread_catchup_cards(24).ok()?;
    cards.into_iter().find(|c| {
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

/// Called from `background.rs` on every non-redacted focused window change.
/// Tracks when you leave/return to agent threads and surfaces a brief, auto-dismissing
/// 2-line Re-Entry Catch-Up card when returning after `>= reentry_away_mins`.
pub(crate) fn handle_focused_window_changed(state: &AppState, win: &ActiveWindowInfo) {
    // Ignore focus changes into Bugle's own floating HUD so clicking/glancing at Bugle doesn't
    // reset your departure timer or dismiss the glimpse prematurely.
    if is_self_hud_window(win, std::process::id()) {
        return;
    }

    let wc = state.settings.read().work_context.clone();
    let focus_key = win
        .context_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            let wt = win.window_title.trim();
            if wt.is_empty() {
                None
            } else {
                Some(format!("{}::{}", win.app_name.trim(), wt))
            }
        });

    let min_away = Duration::from_secs(u64::from(wc.reentry_away_mins.max(1)) * 60);
    let cooldown = Duration::from_secs(REENTRY_PER_THREAD_COOLDOWN_SECS);
    let (switched_away, trigger) = state.work_context.reentry.lock().record_focus(
        focus_key.as_deref(),
        Instant::now(),
        min_away,
        cooldown,
    );

    if switched_away {
        state.dismiss_card(REENTRY_CARD_ID);
    }

    if !wc.thread_reentry_card_enabled {
        return;
    }

    let Some((away_secs, gen_id)) = trigger else {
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

    let now = Utc::now();
    let hud_card = HudCard {
        id: REENTRY_CARD_ID.to_string(),
        title: card.live_title.clone(),
        subtitle: Some(format!(
            "Catch-up · away {} · {}",
            format_away_duration(away_secs),
            card.display_source
        )),
        markdown: format!(
            "- **Just happened:** {}\n- **Next:** {}",
            card.what_happened, card.next_step
        ),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reentry_tracker_enforces_away_threshold_and_per_thread_cooldown() {
        let mut tracker = ReentryTracker::default();
        let t0 = Instant::now();
        let min_away = Duration::from_secs(180);
        let cooldown = Duration::from_secs(60);

        // First focus on thread A -> no re-entry yet.
        assert_eq!(tracker.record_focus(Some("orca:a"), t0, min_away, cooldown), (false, None));
        // Switch to thread B after 10s.
        assert_eq!(
            tracker.record_focus(Some("orca:b"), t0 + Duration::from_secs(10), min_away, cooldown),
            (true, None)
        );
        // Return to thread A after only 30s (< 180s) -> must NOT trigger.
        assert_eq!(
            tracker.record_focus(Some("orca:a"), t0 + Duration::from_secs(40), min_away, cooldown),
            (true, None)
        );
        // Leave thread A again at t=50s, return at t=260s (210s away >= 180s) -> MUST trigger!
        assert_eq!(
            tracker.record_focus(Some("orca:b"), t0 + Duration::from_secs(50), min_away, cooldown),
            (true, None)
        );
        let (switched, trig) = tracker.record_focus(
            Some("orca:a"),
            t0 + Duration::from_secs(260),
            min_away,
            cooldown,
        );
        assert!(switched);
        let (away_secs, gen1) = trig.expect("should trigger re-entry after >= 3 min away");
        assert_eq!(away_secs, 210);
        assert_eq!(gen1, 1);

        // Immediately flipping B -> A again within 60s cooldown must NOT spam even if min_away=0.
        let _ = tracker.record_focus(Some("orca:b"), t0 + Duration::from_secs(270), Duration::ZERO, cooldown);
        let (_, trig2) = tracker.record_focus(
            Some("orca:a"),
            t0 + Duration::from_secs(290),
            Duration::ZERO,
            cooldown,
        );
        assert!(trig2.is_none(), "cooldown must prevent rapid re-trigger spam");
    }
}
