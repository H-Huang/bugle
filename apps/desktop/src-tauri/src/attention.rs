//! Universal Attention Queue runtime, Orca thread watcher, auto-resolve on focus change,
//! and action executors (Jump & Talk focus / safe URL open / guarded inline reply).

use crate::*;
use serde_json::json;
use shared_types::{
    is_safe_attention_url, sanitize_attention_request, ActiveWindowInfo, AttentionAutoResolve,
    AttentionFocusTarget, AttentionItem, AttentionPriority, AttentionQueueSnapshot,
    AttentionReplyTarget, HudEvent, PushAttentionItemRequest,
};
use std::collections::HashMap;
use std::time::Instant;

pub const MAX_CONCURRENT_WATCHES: usize = 8;
const WATCH_WAIT_SLICE_MS: u64 = 120_000;
const MAX_WATCH_SLICES: usize = 15;
const ORCA_POLLER_ACTIVE_SECS: u64 = 4;
const ORCA_POLLER_IDLE_SECS: u64 = 16;
const FLOW_AUTO_ADVANCE_DELAY_MS: u64 = 280;

struct WatchEntry {
    context_key: String,
    started_at: Instant,
    task: tauri::async_runtime::JoinHandle<()>,
}

/// Manages bounded background watchers (manual Orca `terminal wait` watches + the automatic
/// `orca agent list` poller) and Flow Mode auto-advance state.
pub struct ThreadWatchManager {
    watches: Mutex<HashMap<String, WatchEntry>>,
    orca_working_count: AtomicUsize,
    active_count: Arc<AtomicUsize>,
    flow_auto_advance: Arc<AtomicBool>,
    poller_task: Mutex<Option<tauri::async_runtime::JoinHandle<()>>>,
}

impl Default for ThreadWatchManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ThreadWatchManager {
    pub fn new() -> Self {
        Self {
            watches: Mutex::new(HashMap::new()),
            orca_working_count: AtomicUsize::new(0),
            active_count: Arc::new(AtomicUsize::new(0)),
            flow_auto_advance: Arc::new(AtomicBool::new(true)),
            poller_task: Mutex::new(None),
        }
    }

    pub fn active_count_arc(&self) -> Arc<AtomicUsize> {
        self.active_count.clone()
    }

    pub fn active_count(&self) -> usize {
        self.active_count.load(Ordering::Relaxed)
    }

    pub fn flow_auto_advance_arc(&self) -> Arc<AtomicBool> {
        self.flow_auto_advance.clone()
    }

    pub fn flow_auto_advance(&self) -> bool {
        self.flow_auto_advance.load(Ordering::Relaxed)
    }

    pub fn set_flow_auto_advance(&self, enabled: bool) {
        self.flow_auto_advance.store(enabled, Ordering::Relaxed);
    }

    pub fn set_orca_working_count(&self, count: usize) -> bool {
        let guard = self.watches.lock();
        self.orca_working_count.store(count, Ordering::Relaxed);
        let new_total = guard.len().max(count);
        let prev = self.active_count.swap(new_total, Ordering::Relaxed);
        prev != new_total
    }

    pub fn set_poller_task(&self, task: tauri::async_runtime::JoinHandle<()>) {
        if let Some(prev) = self.poller_task.lock().replace(task) {
            prev.abort();
        }
    }

    pub fn register(
        &self,
        handle: String,
        context_key: String,
        task: tauri::async_runtime::JoinHandle<()>,
    ) {
        let mut guard = self.watches.lock();
        if let Some(prev) = guard.remove(&handle) {
            prev.task.abort();
        }
        if guard.len() >= MAX_CONCURRENT_WATCHES {
            if let Some(oldest_key) = guard
                .iter()
                .min_by_key(|(_, entry)| entry.started_at)
                .map(|(k, _)| k.clone())
            {
                if let Some(evicted) = guard.remove(&oldest_key) {
                    evicted.task.abort();
                }
            }
        }
        guard.insert(
            handle,
            WatchEntry {
                context_key,
                started_at: Instant::now(),
                task,
            },
        );
        let total = guard
            .len()
            .max(self.orca_working_count.load(Ordering::Relaxed));
        self.active_count.store(total, Ordering::Relaxed);
    }

    pub fn remove(&self, handle: &str) -> bool {
        let mut guard = self.watches.lock();
        let removed = guard.remove(handle).is_some();
        let total = guard
            .len()
            .max(self.orca_working_count.load(Ordering::Relaxed));
        self.active_count.store(total, Ordering::Relaxed);
        removed
    }

    /// Cancels any active watch whose `context_key` matches the newly focused window.
    pub fn cancel_for_context_key(&self, focused_context_key: &str) -> bool {
        let focused = focused_context_key.trim();
        if focused.is_empty() {
            return false;
        }
        let focused_lower = focused.to_ascii_lowercase();
        let mut guard = self.watches.lock();
        let matching_keys: Vec<String> = guard
            .iter()
            .filter(|(_, entry)| {
                let entry_lower = entry.context_key.to_ascii_lowercase();
                !entry_lower.is_empty()
                    && (focused_lower == entry_lower || focused_lower.starts_with(&entry_lower))
            })
            .map(|(k, _)| k.clone())
            .collect();
        if matching_keys.is_empty() {
            return false;
        }
        for key in matching_keys {
            if let Some(entry) = guard.remove(&key) {
                entry.task.abort();
            }
        }
        let total = guard
            .len()
            .max(self.orca_working_count.load(Ordering::Relaxed));
        self.active_count.store(total, Ordering::Relaxed);
        true
    }

    pub fn abort_all(&self) {
        if let Some(poller) = self.poller_task.lock().take() {
            poller.abort();
        }
        let mut guard = self.watches.lock();
        for (_, entry) in guard.drain() {
            entry.task.abort();
        }
        self.orca_working_count.store(0, Ordering::Relaxed);
        self.active_count.store(0, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AttentionReplyResult {
    pub delivered: bool,
    pub blocked: bool,
    pub message: String,
}

fn enrich_snapshot(
    state: &AppState,
    mut snapshot: AttentionQueueSnapshot,
    last_auto_advanced_title: Option<String>,
) -> AttentionQueueSnapshot {
    snapshot.flow_auto_advance = state.thread_watches.flow_auto_advance();
    snapshot.last_auto_advanced_title = last_auto_advanced_title;
    snapshot
}

pub(crate) fn current_snapshot(state: &AppState) -> AttentionQueueSnapshot {
    let active_watches = state.thread_watches.active_count();
    let snap = state
        .attention_queue
        .write()
        .snapshot(Utc::now(), active_watches);
    enrich_snapshot(state, snap, None)
}

pub(crate) fn emit_attention_snapshot(state: &AppState) -> AttentionQueueSnapshot {
    emit_attention_snapshot_with_auto_advance(state, None)
}

pub(crate) fn emit_attention_snapshot_with_auto_advance(
    state: &AppState,
    last_auto_advanced_title: Option<String>,
) -> AttentionQueueSnapshot {
    let active_watches = state.thread_watches.active_count();
    let snap = state
        .attention_queue
        .write()
        .snapshot(Utc::now(), active_watches);
    let snapshot = enrich_snapshot(state, snap, last_auto_advanced_title);
    let _ = state
        .events_tx
        .send(HudEvent::AttentionQueueUpdated(snapshot.clone()));
    snapshot
}

pub(crate) fn set_flow_auto_advance_impl(
    state: &AppState,
    enabled: bool,
) -> AttentionQueueSnapshot {
    state.thread_watches.set_flow_auto_advance(enabled);
    emit_attention_snapshot(state)
}

pub(crate) fn upsert_item(
    state: &AppState,
    req: PushAttentionItemRequest,
) -> Result<AttentionItem, String> {
    let now = Utc::now();
    let item = sanitize_attention_request(req, now)?;
    let active_watches = state.thread_watches.active_count();
    let (saved, snapshot) = {
        let mut guard = state.attention_queue.write();
        let saved = guard.upsert(item, now);
        let snapshot = guard.snapshot(now, active_watches);
        (saved, snapshot)
    };
    let snapshot = enrich_snapshot(state, snapshot, None);
    let _ = state
        .events_tx
        .send(HudEvent::AttentionQueueUpdated(snapshot));
    Ok(saved)
}

pub(crate) fn dismiss_item(state: &AppState, id_or_key: &str) -> bool {
    let active_watches = state.thread_watches.active_count();
    let (removed, snapshot) = {
        let mut guard = state.attention_queue.write();
        let removed = guard.resolve(id_or_key);
        let snapshot = if removed {
            Some(guard.snapshot(Utc::now(), active_watches))
        } else {
            None
        };
        (removed, snapshot)
    };
    if let Some(snapshot) = snapshot {
        let snapshot = enrich_snapshot(state, snapshot, None);
        let _ = state
            .events_tx
            .send(HudEvent::AttentionQueueUpdated(snapshot));
    }
    removed
}

pub(crate) fn snooze_item(state: &AppState, id: &str, duration_secs: u64) -> bool {
    let now = Utc::now();
    let active_watches = state.thread_watches.active_count();
    let (updated, snapshot) = {
        let mut guard = state.attention_queue.write();
        let updated = guard.snooze(id, duration_secs, now);
        let snapshot = if updated {
            Some(guard.snapshot(now, active_watches))
        } else {
            None
        };
        (updated, snapshot)
    };
    if let Some(snapshot) = snapshot {
        let snapshot = enrich_snapshot(state, snapshot, None);
        let _ = state
            .events_tx
            .send(HudEvent::AttentionQueueUpdated(snapshot));
    }
    updated
}

/// Auto-resolves queue items matching the newly focused window and cancels any active
/// watch for a thread the user just returned to.
pub(crate) fn handle_focused_window_changed(state: &AppState, win: &ActiveWindowInfo) {
    let resolved_count = state
        .attention_queue
        .write()
        .auto_resolve_for_window(win, Utc::now());
    let cancelled_watch = win
        .context_key
        .as_deref()
        .is_some_and(|ctx_key| state.thread_watches.cancel_for_context_key(ctx_key));
    if resolved_count > 0 || cancelled_watch {
        emit_attention_snapshot(state);
    }
}

fn is_currently_focused_on_context_key(state: &AppState, expected_context_key: &str) -> bool {
    let expected = expected_context_key.trim();
    if expected.is_empty() {
        return false;
    }
    let expected_lower = expected.to_ascii_lowercase();
    state
        .focused_window
        .read()
        .as_ref()
        .and_then(|win| win.context_key.as_deref())
        .map(str::trim)
        .is_some_and(|actual| {
            let actual_lower = actual.to_ascii_lowercase();
            actual_lower == expected_lower || actual_lower.starts_with(&expected_lower)
        })
}

fn build_orca_attention_request(
    info: &adapters::OrcaTerminalInfo,
    priority: AttentionPriority,
    reason: &str,
    preview: String,
) -> PushAttentionItemRequest {
    let worktree = info.display_worktree();
    let title = info
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&worktree)
        .to_string();
    let subtitle = match info.display_branch() {
        Some(branch) if !worktree.is_empty() => Some(format!("{worktree} · {branch}")),
        Some(branch) => Some(branch),
        None if !worktree.is_empty() && worktree != title => Some(worktree),
        None => None,
    };
    let context_key = info.context_key();
    let payload = json!({
        "kind": "terminal",
        "handle": info.handle,
        "incarnationId": info.incarnation_id,
        "worktreeId": info.worktree_id,
        "paneKey": info.pane_key,
        "contextKey": context_key,
        "canCliFocus": true,
    });
    // Never expose quick-reply on permission/approval menus: user must jump to inspect & approve.
    let reply_target = if priority == AttentionPriority::Blocked {
        None
    } else {
        Some(AttentionReplyTarget::AdapterReply {
            adapter_id: "orca".to_string(),
            payload: payload.clone(),
        })
    };

    PushAttentionItemRequest {
        dedupe_key: Some(format!("orca:{}", info.handle)),
        source_id: Some("orca".to_string()),
        source_label: Some("Orca".to_string()),
        priority,
        reason: Some(reason.to_string()),
        title,
        subtitle,
        preview,
        focus_target: AttentionFocusTarget::AdapterTarget {
            adapter_id: "orca".to_string(),
            payload,
        },
        reply_target,
        auto_resolve: Some(AttentionAutoResolve {
            context_key_prefix: Some(context_key),
            url_prefix: None,
            app_name: None,
        }),
        ttl_secs: Some(6 * 3600),
    }
}

fn build_orca_agent_attention_request(
    session: &adapters::OrcaAgentSession,
    priority: AttentionPriority,
    reason: &str,
    preview: String,
) -> PushAttentionItemRequest {
    let context_key = session.context_key();
    let dedupe_key = match session
        .terminal_handle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(handle) => format!("orca:{handle}"),
        None => format!("orca:agent:{}", session.orca_session_id),
    };
    let payload = json!({
        "kind": session.kind,
        "orcaSessionId": session.orca_session_id,
        "handle": session.terminal_handle,
        "worktreeId": session.worktree_id,
        "paneKey": session.pane_key,
        "contextKey": context_key,
        "canCliFocus": session.can_cli_focus(),
    });
    let reply_target = if priority == AttentionPriority::Blocked {
        None
    } else {
        Some(AttentionReplyTarget::AdapterReply {
            adapter_id: "orca".to_string(),
            payload: payload.clone(),
        })
    };

    PushAttentionItemRequest {
        dedupe_key: Some(dedupe_key),
        source_id: Some("orca".to_string()),
        source_label: Some("Orca".to_string()),
        priority,
        reason: Some(reason.to_string()),
        title: session.display_title(),
        subtitle: session.display_subtitle(),
        preview,
        focus_target: AttentionFocusTarget::AdapterTarget {
            adapter_id: "orca".to_string(),
            payload,
        },
        reply_target,
        auto_resolve: Some(AttentionAutoResolve {
            context_key_prefix: Some(context_key),
            url_prefix: None,
            app_name: None,
        }),
        ttl_secs: Some(6 * 3600),
    }
}

fn is_orca_running(state: &AppState) -> bool {
    if state
        .focused_window
        .read()
        .as_ref()
        .is_some_and(adapters::orca::is_orca_app)
    {
        return true;
    }
    state
        .computer_activity
        .read()
        .visible_windows
        .iter()
        .any(|w| {
            let app = w.app_name.trim().to_ascii_lowercase();
            app == "orca" || app.contains("orca")
        })
}

/// Spawns the lightweight background poller that watches ALL live Orca `chat` and `terminal`
/// agents via `orca agent list --json` and enqueues an attention item whenever a working agent
/// finishes its turn or blocks for approval while unfocused.
pub(crate) fn spawn_orca_agent_poller(state: AppState) {
    let poller_state = state.clone();
    let task = tauri::async_runtime::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(1_500)).await;
        let mut prev_working: HashMap<String, bool> = HashMap::new();
        let mut seeded = false;

        loop {
            if !is_orca_running(&poller_state) {
                if poller_state.thread_watches.set_orca_working_count(0) {
                    emit_attention_snapshot(&poller_state);
                }
                tokio::time::sleep(std::time::Duration::from_secs(ORCA_POLLER_IDLE_SECS)).await;
                continue;
            }

            match adapters::list_orca_agents().await {
                Ok(agents) => {
                    let working_count = agents.iter().filter(|a| a.is_working()).count();
                    if poller_state
                        .thread_watches
                        .set_orca_working_count(working_count)
                    {
                        emit_attention_snapshot(&poller_state);
                    }

                    let mut next_working = HashMap::with_capacity(agents.len());
                    for agent in &agents {
                        let now_working = agent.is_working();
                        let was_working = prev_working
                            .get(&agent.orca_session_id)
                            .copied()
                            .unwrap_or(false);
                        next_working.insert(agent.orca_session_id.clone(), now_working);

                        if seeded && was_working && !now_working {
                            let ctx_key = agent.context_key();
                            if is_currently_focused_on_context_key(&poller_state, &ctx_key) {
                                tracing::debug!(
                                    session_id = %agent.orca_session_id,
                                    "Orca agent finished while already focused; skipping notification"
                                );
                                continue;
                            }
                            let (priority, reason, preview) = if agent.is_blocked_state() {
                                (
                                    AttentionPriority::Blocked,
                                    "Waiting for approval",
                                    agent
                                        .last_assistant_message
                                        .as_deref()
                                        .map(str::trim)
                                        .filter(|s| !s.is_empty())
                                        .unwrap_or("Agent is waiting for your approval or input.")
                                        .to_string(),
                                )
                            } else if let Some(msg) = agent
                                .last_assistant_message
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                let (prio, rsn, _) = adapters::classify_orca_terminal_tail(msg);
                                (prio, rsn, msg.to_string())
                            } else if let Some(handle) = agent
                                .terminal_handle
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                let tail = adapters::read_orca_terminal_tail(handle, 40)
                                    .await
                                    .unwrap_or_default();
                                adapters::classify_orca_terminal_tail(&tail)
                            } else {
                                (
                                    AttentionPriority::Ready,
                                    "Finished turn",
                                    "Agent finished and is ready for your follow-up.".to_string(),
                                )
                            };

                            let req = build_orca_agent_attention_request(
                                agent, priority, reason, preview,
                            );
                            if let Err(err) = upsert_item(&poller_state, req) {
                                tracing::warn!(
                                    %err,
                                    session_id = %agent.orca_session_id,
                                    "failed to enqueue Orca agent attention item"
                                );
                            }
                        }
                    }

                    prev_working = next_working;
                    seeded = true;
                }
                Err(err) => {
                    tracing::debug!(%err, "Orca agent poller tick skipped");
                }
            }

            tokio::time::sleep(std::time::Duration::from_secs(ORCA_POLLER_ACTIVE_SECS)).await;
        }
    });

    state.thread_watches.set_poller_task(task);
}

/// Selects the highest-priority focusable Orca queue item that isn't the thread just submitted.
fn select_next_flow_orca_item<'a>(
    items: &'a [AttentionItem],
    submitted_context_key: Option<&str>,
) -> Option<&'a AttentionItem> {
    let submitted_lower = submitted_context_key
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);

    items.iter().find(|item| {
        let AttentionFocusTarget::AdapterTarget {
            adapter_id,
            payload,
        } = &item.focus_target
        else {
            return false;
        };
        if !adapter_id.eq_ignore_ascii_case("orca") {
            return false;
        }
        let can_focus = payload
            .get("canCliFocus")
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| {
                payload
                    .get("handle")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.trim().is_empty())
            });
        if !can_focus {
            return false;
        }
        if let Some(ref sub) = submitted_lower {
            if let Some(item_ctx) = payload
                .get("contextKey")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_ascii_lowercase)
            {
                if &item_ctx == sub || item_ctx.starts_with(sub) || sub.starts_with(&item_ctx) {
                    return false;
                }
            }
        }
        true
    })
}

/// Flow Mode: after the user submits a dictated message in Orca, wait briefly to let the send
/// settle, confirm the user is still in Orca, and automatically jump to the next queued Orca
/// thread that needs attention.
pub(crate) fn maybe_auto_advance_after_orca_submit(
    state: AppState,
    submitted_context_key: Option<String>,
) {
    if !state.thread_watches.flow_auto_advance() {
        return;
    }
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(FLOW_AUTO_ADVANCE_DELAY_MS)).await;
        if !state.thread_watches.flow_auto_advance() {
            return;
        }
        let still_in_orca = state
            .focused_window
            .read()
            .as_ref()
            .is_some_and(adapters::orca::is_orca_app);
        if !still_in_orca {
            return;
        }
        let snapshot = current_snapshot(&state);
        let Some(next) =
            select_next_flow_orca_item(&snapshot.items, submitted_context_key.as_deref()).cloned()
        else {
            return;
        };
        match focus_attention_item_impl(&state, &next.id).await {
            Ok(true) => {
                tracing::info!(
                    item_id = %next.id,
                    title = %next.title,
                    "Flow Mode auto-advanced Orca to next queued thread"
                );
                emit_attention_snapshot_with_auto_advance(&state, Some(next.title));
            }
            Ok(false) => {}
            Err(err) => {
                tracing::debug!(
                    %err,
                    item_id = %next.id,
                    "Flow Mode auto-advance skipped after focus error"
                );
            }
        }
    });
}

/// Arms an asynchronous background watcher for a specific Orca terminal handle.
pub(crate) fn spawn_watch_orca_terminal(state: AppState, info: adapters::OrcaTerminalInfo) {
    let handle = info.handle.clone();
    let context_key = info.context_key();
    let watch_state = state.clone();
    let watch_handle = handle.clone();
    let watch_context_key = context_key.clone();

    let task = tauri::async_runtime::spawn(async move {
        tracing::info!(
            handle = %watch_handle,
            worktree = %info.display_worktree(),
            "armed Orca thread watcher"
        );
        let mut slices = 0usize;
        loop {
            match adapters::wait_for_orca_terminal_idle(&watch_handle, WATCH_WAIT_SLICE_MS).await {
                adapters::OrcaWaitOutcome::Idle => {
                    if !is_currently_focused_on_context_key(&watch_state, &watch_context_key) {
                        let tail = adapters::read_orca_terminal_tail(&watch_handle, 40)
                            .await
                            .unwrap_or_default();
                        let (priority, reason, preview) =
                            adapters::classify_orca_terminal_tail(&tail);
                        let req = build_orca_attention_request(&info, priority, reason, preview);
                        if let Err(err) = upsert_item(&watch_state, req) {
                            tracing::warn!(%err, handle = %watch_handle, "failed to enqueue Orca attention item");
                        }
                    } else {
                        tracing::debug!(
                            handle = %watch_handle,
                            "Orca thread became idle while already focused; skipping notification"
                        );
                    }
                    break;
                }
                adapters::OrcaWaitOutcome::TimedOut => {
                    slices += 1;
                    if slices >= MAX_WATCH_SLICES {
                        tracing::info!(
                            handle = %watch_handle,
                            "Orca thread watcher reached 30m cap; stopping"
                        );
                        break;
                    }
                }
                adapters::OrcaWaitOutcome::Exited => {
                    tracing::debug!(handle = %watch_handle, "watched Orca terminal exited");
                    break;
                }
                adapters::OrcaWaitOutcome::Unavailable(reason) => {
                    tracing::warn!(
                        handle = %watch_handle,
                        %reason,
                        "Orca thread watcher stopped because CLI was unavailable"
                    );
                    break;
                }
            }
        }
        if watch_state.thread_watches.remove(&watch_handle) {
            emit_attention_snapshot(&watch_state);
        }
    });

    state
        .thread_watches
        .register(handle, context_key, task);
    emit_attention_snapshot(&state);
}

/// Resolves an Orca `(worktree_id, pane_key)` to a live terminal handle and arms a background watch.
pub(crate) fn spawn_watch_orca_pane(
    state: AppState,
    worktree_id: String,
    pane_key: Option<String>,
) {
    tauri::async_runtime::spawn(async move {
        if let Some(info) =
            adapters::resolve_orca_terminal_info(&worktree_id, pane_key.as_deref()).await
        {
            spawn_watch_orca_terminal(state, info);
        } else {
            tracing::debug!(
                worktree_id = %worktree_id,
                pane_key = pane_key.as_deref().unwrap_or(""),
                "could not resolve Orca terminal handle to auto-watch after submit"
            );
        }
    });
}

/// On-demand watch command for the currently active Orca terminal (triggered from the HUD Watch button).
pub(crate) async fn watch_current_orca_thread_impl(
    state: &AppState,
) -> Result<AttentionQueueSnapshot, String> {
    let focused_context_key = state
        .focused_window
        .read()
        .as_ref()
        .and_then(|w| w.context_key.clone());

    let resolved = if let Some((wt_id, pane_key)) = focused_context_key
        .as_deref()
        .and_then(adapters::orca::parse_orca_pane_from_context_key)
    {
        adapters::resolve_orca_terminal_info(&wt_id, pane_key.as_deref()).await
    } else {
        None
    };

    let info = match resolved {
        Some(info) => info,
        None => adapters::resolve_active_orca_terminal_info()
            .await
            .ok_or_else(|| {
                "No active Orca terminal found to watch. Focus an Orca pane and try again."
                    .to_string()
            })?,
    };

    spawn_watch_orca_terminal(state.clone(), info);
    Ok(current_snapshot(state))
}

fn find_matching_window_pid(
    state: &AppState,
    app_name: &str,
    window_title_contains: Option<&str>,
) -> Option<u32> {
    let wanted_app = app_name.trim().to_ascii_lowercase();
    if wanted_app.is_empty() {
        return None;
    }
    let wanted_title = window_title_contains
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);

    let activity = state.computer_activity.read();
    let mut app_fallback_pid = None;
    for win in &activity.visible_windows {
        let actual_app = win.app_name.trim().to_ascii_lowercase();
        let app_matches = actual_app == wanted_app || actual_app.contains(&wanted_app);
        if !app_matches {
            continue;
        }
        let Some(pid) = win.pid else {
            continue;
        };
        if let Some(ref title_sub) = wanted_title {
            if win.window_title.to_ascii_lowercase().contains(title_sub) {
                return Some(pid);
            }
            if app_fallback_pid.is_none() {
                app_fallback_pid = Some(pid);
            }
        } else {
            return Some(pid);
        }
    }
    if app_fallback_pid.is_some() {
        return app_fallback_pid;
    }
    drop(activity);

    // Fallback: check last focused window if it matches
    if let Some(win) = state.focused_window.read().as_ref() {
        let actual_app = win.app_name.trim().to_ascii_lowercase();
        if (actual_app == wanted_app || actual_app.contains(&wanted_app)) && win.pid.is_some() {
            return win.pid;
        }
    }
    None
}

fn open_safe_url_os(url: &str) -> Result<bool, String> {
    if !is_safe_attention_url(url) {
        return Err(format!("refusing to open unsafe URL: {url}"));
    }
    #[cfg(target_os = "macos")]
    let status = std::process::Command::new("open")
        .arg(url)
        .status()
        .map_err(|e| format!("failed to launch URL via open: {e}"))?;
    #[cfg(target_os = "linux")]
    let status = std::process::Command::new("xdg-open")
        .arg(url)
        .status()
        .map_err(|e| format!("failed to launch URL via xdg-open: {e}"))?;
    #[cfg(target_os = "windows")]
    let status = std::process::Command::new("cmd")
        .args(["/C", "start", "", url])
        .status()
        .map_err(|e| format!("failed to launch URL via start: {e}"))?;
    Ok(status.success())
}

/// Jumps directly to an attention item's target (Orca pane, app window, or safe URL/deep link)
/// and resolves the item from the queue once focus succeeds.
pub(crate) async fn focus_attention_item_impl(
    state: &AppState,
    id: &str,
) -> Result<bool, String> {
    let item = state
        .attention_queue
        .read()
        .get(id)
        .ok_or_else(|| format!("attention item not found: {id}"))?;

    let focused = match item.focus_target {
        AttentionFocusTarget::OpenUrl { url } => {
            tokio::task::spawn_blocking(move || open_safe_url_os(&url))
                .await
                .map_err(|e| format!("open URL task error: {e}"))??
        }
        AttentionFocusTarget::FocusWindow {
            app_name,
            pid,
            window_title_contains,
        } => {
            let target_pid = pid.or_else(|| {
                find_matching_window_pid(state, &app_name, window_title_contains.as_deref())
            });
            let Some(resolved_pid) = target_pid else {
                return Err(format!("could not find a running window for '{app_name}'"));
            };
            tokio::task::spawn_blocking(move || activate_app_by_pid(Some(resolved_pid)))
                .await
                .map_err(|e| format!("window activation task error: {e}"))?
        }
        AttentionFocusTarget::AdapterTarget {
            adapter_id,
            payload,
        } => {
            if adapter_id.eq_ignore_ascii_case("orca") {
                let handle = payload
                    .get("handle")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                let worktree_id = payload
                    .get("worktreeId")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                let switched = if let Some(handle) = handle {
                    adapters::switch_to_orca_terminal(&handle)
                        .await
                        .map_err(|e| format!("Orca switch failed: {e}"))?
                } else if let Some(wt_id) = worktree_id {
                    adapters::activate_orca_worktree(&wt_id)
                        .await
                        .map_err(|e| format!("Orca worktree activate failed: {e}"))?
                } else {
                    return Err(
                        "Orca focus target missing terminal handle or worktree ID".to_string()
                    );
                };
                if let Some(orca_pid) = find_matching_window_pid(state, "Orca", None) {
                    let _ = tokio::task::spawn_blocking(move || activate_app_by_pid(Some(orca_pid)))
                        .await;
                }
                switched
            } else {
                return Err(format!(
                    "unsupported adapter focus target: '{adapter_id}'"
                ));
            }
        }
    };

    if focused {
        dismiss_item(state, &item.id);
    }
    Ok(focused)
}

/// Sends a guarded inline reply to an attention item (currently Orca terminals with incarnation
/// verification and `agent_prompt_blocked` protection).
pub(crate) async fn reply_attention_item_impl(
    state: &AppState,
    id: &str,
    text: &str,
) -> Result<AttentionReplyResult, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("reply text must not be empty".to_string());
    }
    let item = state
        .attention_queue
        .read()
        .get(id)
        .ok_or_else(|| format!("attention item not found: {id}"))?;
    let Some(reply_target) = item.reply_target.clone() else {
        return Err("This item does not support inline reply — click Jump & Talk instead."
            .to_string());
    };

    match reply_target {
        AttentionReplyTarget::AdapterReply {
            adapter_id,
            payload,
        } => {
            if !adapter_id.eq_ignore_ascii_case("orca") {
                return Err(format!("unsupported inline reply adapter: '{adapter_id}'"));
            }
            let kind = payload
                .get("kind")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_ascii_lowercase);
            let orca_session_id = payload
                .get("orcaSessionId")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let handle = payload
                .get("handle")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let incarnation_id = payload
                .get("incarnationId")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let worktree_id = payload
                .get("worktreeId")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let pane_key = payload
                .get("paneKey")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);

            let is_chat_reply = kind.as_deref() == Some("chat")
                || (handle.is_none() && orca_session_id.is_some());

            let outcome = if is_chat_reply {
                let session_id = orca_session_id
                    .ok_or_else(|| "Orca chat reply target missing session ID".to_string())?;
                adapters::send_text_to_orca_chat(&session_id, trimmed).await
            } else {
                let term_handle = handle
                    .ok_or_else(|| "Orca reply target missing terminal handle".to_string())?;
                adapters::send_text_to_orca_terminal(&term_handle, incarnation_id.as_deref(), trimmed)
                    .await
            };

            match outcome {
                adapters::OrcaSendOutcome::TurnStarted | adapters::OrcaSendOutcome::InputAccepted => {
                    dismiss_item(state, &item.id);
                    if !is_chat_reply {
                        if let Some(wt_id) = worktree_id {
                            spawn_watch_orca_pane(state.clone(), wt_id, pane_key);
                        }
                    }
                    Ok(AttentionReplyResult {
                        delivered: true,
                        blocked: false,
                        message: if is_chat_reply {
                            "Reply sent to Orca chat.".to_string()
                        } else {
                            "Reply sent and thread watcher re-armed.".to_string()
                        },
                    })
                }
                adapters::OrcaSendOutcome::PromptBlocked(msg) => {
                    // Escalate to Blocked and strip reply_target so user jumps to approve safely.
                    let mut escalated = item.clone();
                    escalated.priority = AttentionPriority::Blocked;
                    escalated.reason = "Waiting for approval".to_string();
                    escalated.reply_target = None;
                    if !msg.trim().is_empty() {
                        escalated.preview = msg.clone();
                    }
                    let now = Utc::now();
                    let active_watches = state.thread_watches.active_count();
                    let snapshot = {
                        let mut guard = state.attention_queue.write();
                        guard.upsert(escalated, now);
                        guard.snapshot(now, active_watches)
                    };
                    let snapshot = enrich_snapshot(state, snapshot, None);
                    let _ = state
                        .events_tx
                        .send(HudEvent::AttentionQueueUpdated(snapshot));
                    Ok(AttentionReplyResult {
                        delivered: false,
                        blocked: true,
                        message:
                            "Agent is waiting on a permission/approval prompt. Click Jump & Talk to review."
                                .to_string(),
                    })
                }
                adapters::OrcaSendOutcome::IncarnationMismatch => {
                    dismiss_item(state, &item.id);
                    Err("Terminal restarted or closed since this notification; dismissed stale item."
                        .to_string())
                }
                adapters::OrcaSendOutcome::Failed(err) => Err(format!("Orca reply failed: {err}")),
            }
        }
        AttentionReplyTarget::Callback { .. } => {
            Err("Callback replies are not enabled in this prototype.".to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_orca_attention_request_disables_inline_reply_when_blocked() {
        let info = adapters::OrcaTerminalInfo {
            handle: "term-42".to_string(),
            incarnation_id: Some("inc-1".to_string()),
            worktree_id: "repo::/tmp/computer-hud".to_string(),
            worktree_path: Some("/tmp/computer-hud".to_string()),
            branch: Some("refs/heads/feat/attention".to_string()),
            pane_key: Some("tab-1:leaf-1".to_string()),
            title: Some("Claude Code".to_string()),
            preview: None,
            writable: true,
        };

        let blocked = build_orca_attention_request(
            &info,
            AttentionPriority::Blocked,
            "Waiting for approval",
            "Allow running git push? [y/N]".to_string(),
        );
        assert!(blocked.reply_target.is_none());
        assert_eq!(blocked.dedupe_key.as_deref(), Some("orca:term-42"));
        assert_eq!(
            blocked.subtitle.as_deref(),
            Some("computer-hud · feat/attention")
        );

        let ready = build_orca_attention_request(
            &info,
            AttentionPriority::Ready,
            "Finished",
            "All 18 tests passed.".to_string(),
        );
        assert!(ready.reply_target.is_some());
    }

    #[test]
    fn select_next_flow_orca_item_skips_submitted_and_folder_chats() {
        let now = Utc::now();
        let make_item = |session: adapters::OrcaAgentSession, priority: AttentionPriority| {
            let req = build_orca_agent_attention_request(&session, priority, "Done", "ok".into());
            sanitize_attention_request(req, now).unwrap()
        };

        let folder_chat = make_item(
            adapters::OrcaAgentSession {
                orca_session_id: "sess-folder".into(),
                kind: "chat".into(),
                agent: "claude".into(),
                state: "idle".into(),
                worktree_id: "folder:/Users/dev/notes".into(),
                workspace: Some("notes".into()),
                repo: None,
                pane_key: None,
                terminal_handle: None,
                title: Some("Folder chat".into()),
                last_assistant_message: Some("Done".into()),
                updated_at: None,
            },
            AttentionPriority::Blocked,
        );
        let same_thread = make_item(
            adapters::OrcaAgentSession {
                orca_session_id: "sess-current".into(),
                kind: "terminal".into(),
                agent: "codex".into(),
                state: "idle".into(),
                worktree_id: "repo::/tmp/current".into(),
                workspace: Some("current".into()),
                repo: Some("hud".into()),
                pane_key: Some("tab-1:leaf-1".into()),
                terminal_handle: Some("term-1".into()),
                title: Some("Current thread".into()),
                last_assistant_message: None,
                updated_at: None,
            },
            AttentionPriority::Blocked,
        );
        let next_worktree_chat = make_item(
            adapters::OrcaAgentSession {
                orca_session_id: "sess-next".into(),
                kind: "chat".into(),
                agent: "claude".into(),
                state: "idle".into(),
                worktree_id: "repo::/tmp/next-wt".into(),
                workspace: Some("next-wt".into()),
                repo: Some("hud".into()),
                pane_key: None,
                terminal_handle: None,
                title: Some("Next chat".into()),
                last_assistant_message: Some("Tests green".into()),
                updated_at: None,
            },
            AttentionPriority::Ready,
        );

        let items = vec![folder_chat, same_thread, next_worktree_chat];
        let picked = select_next_flow_orca_item(
            &items,
            Some("orca:repo::/tmp/current|pane:tab-1:leaf-1"),
        )
        .expect("should pick next focusable Orca item");
        assert_eq!(picked.title, "Next chat");
    }
}
