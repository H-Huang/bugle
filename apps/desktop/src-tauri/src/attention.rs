//! Universal Attention Queue runtime, Orca thread watcher, auto-resolve on focus change,
//! and action executors (Jump & Talk focus / safe URL open).

use crate::*;
use serde_json::json;
use shared_types::{
    is_safe_attention_url, sanitize_attention_request, ActiveWindowInfo, AttentionAutoResolve,
    AttentionFocusTarget, AttentionItem, AttentionPriority, AttentionQueueSnapshot, HudEvent,
    PushAttentionItemRequest,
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
    last_flow_scope: Mutex<Option<(String, bool)>>,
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
            // Default ON per app; opted out per app via `attention_auto_next_disabled_apps`.
            flow_auto_advance: Arc::new(AtomicBool::new(true)),
            last_flow_scope: Mutex::new(None),
            poller_task: Mutex::new(None),
        }
    }

    pub fn update_flow_scope(&self, scope_key: Option<String>, enabled: bool) -> bool {
        self.flow_auto_advance.store(enabled, Ordering::Relaxed);
        let next = scope_key.map(|k| (k, enabled));
        let mut guard = self.last_flow_scope.lock();
        if *guard != next {
            *guard = next;
            true
        } else {
            false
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

fn normalize_auto_next_scope_key(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.contains("://") || trimmed.contains('.') {
        if let Some(host) = extract_url_host(trimmed) {
            return Some(host);
        }
    }
    let key = canonical_app_family(trimmed);
    if key.is_empty() {
        None
    } else {
        Some(key)
    }
}

/// Resolves the canonical `(scope_key, display_label)` used for per-app `Auto-next` opt-in.
/// Desktop apps scope by canonical app family (`"orca"`, `"antigravity"`, `"cursor"`, `"vscode"`).
/// Browsers scope by active website host (`"claude.ai"`, `"chatgpt.com"`) when a URL is present.
fn auto_next_scope_for_window(win: &ActiveWindowInfo) -> Option<(String, String)> {
    if adapters::orca::is_orca_app(win) {
        return Some(("orca".to_string(), "Orca".to_string()));
    }
    let app = win.app_name.trim();
    if app.is_empty() || shared_types::brand::is_self_app_name(app) {
        return None;
    }
    if is_browser_app(app) {
        if let Some(host) = win.url.as_deref().and_then(extract_url_host) {
            return Some((host.clone(), host));
        }
    }
    let key = canonical_app_family(app);
    if key.is_empty() {
        None
    } else {
        Some((key, app.to_string()))
    }
}

fn auto_next_scope_for_item(item: &AttentionItem) -> Option<(String, String)> {
    match &item.focus_target {
        AttentionFocusTarget::AdapterTarget { adapter_id, .. } => {
            let key = canonical_app_family(adapter_id);
            if key.is_empty() {
                None
            } else {
                let label = if item.source_label.trim().is_empty() {
                    adapter_id.trim().to_string()
                } else {
                    item.source_label.trim().to_string()
                };
                Some((key, label))
            }
        }
        AttentionFocusTarget::FocusWindow { app_name, .. } => {
            let app = app_name.trim();
            let key = canonical_app_family(app);
            if key.is_empty() {
                None
            } else {
                Some((key, app.to_string()))
            }
        }
        AttentionFocusTarget::OpenUrl { url } => {
            extract_url_host(url).map(|host| (host.clone(), host))
        }
    }
}

/// Returns `true` when `Auto-next` is active for `scope_key` (default ON unless explicitly
/// listed in `disabled_apps`).
fn is_auto_next_enabled_for_scope(disabled_apps: &[String], scope_key: &str) -> bool {
    let Some(target) = normalize_auto_next_scope_key(scope_key) else {
        return false;
    };
    !disabled_apps
        .iter()
        .filter_map(|entry| normalize_auto_next_scope_key(entry))
        .any(|entry| entry == target)
}

fn is_auto_next_enabled_for_window(state: &AppState, win: &ActiveWindowInfo) -> bool {
    let Some((scope_key, _)) = auto_next_scope_for_window(win) else {
        return false;
    };
    let disabled_apps = state
        .settings
        .read()
        .attention_auto_next_disabled_apps
        .clone();
    is_auto_next_enabled_for_scope(&disabled_apps, &scope_key)
}

fn resolve_active_auto_next_scope(
    state: &AppState,
    fallback_items: &[AttentionItem],
) -> Option<(String, String)> {
    state
        .focused_window
        .read()
        .as_ref()
        .and_then(auto_next_scope_for_window)
        .or_else(|| fallback_items.first().and_then(auto_next_scope_for_item))
}

fn enrich_snapshot(
    state: &AppState,
    mut snapshot: AttentionQueueSnapshot,
    last_auto_advanced_title: Option<String>,
    last_auto_advance_was_automatic: bool,
    last_flow_toggle_notice: Option<String>,
) -> AttentionQueueSnapshot {
    let disabled_apps = state
        .settings
        .read()
        .attention_auto_next_disabled_apps
        .clone();
    let active_scope = resolve_active_auto_next_scope(state, &snapshot.items);
    let enabled = active_scope
        .as_ref()
        .map(|(key, _)| is_auto_next_enabled_for_scope(&disabled_apps, key))
        .unwrap_or(true);
    state
        .thread_watches
        .update_flow_scope(active_scope.as_ref().map(|(k, _)| k.clone()), enabled);
    snapshot.flow_auto_advance = enabled;
    snapshot.flow_auto_advance_app = active_scope.map(|(_, label)| label);
    snapshot.flow_auto_advance_disabled_apps = disabled_apps;
    snapshot.last_auto_advanced_title = last_auto_advanced_title;
    snapshot.last_auto_advance_was_automatic = last_auto_advance_was_automatic;
    snapshot.last_flow_toggle_notice = last_flow_toggle_notice;
    snapshot
}

pub(crate) fn current_snapshot(state: &AppState) -> AttentionQueueSnapshot {
    let active_watches = state.thread_watches.active_count();
    let snap = state
        .attention_queue
        .write()
        .snapshot(Utc::now(), active_watches);
    enrich_snapshot(state, snap, None, false, None)
}

pub(crate) fn emit_attention_snapshot(state: &AppState) -> AttentionQueueSnapshot {
    emit_attention_snapshot_with_auto_advance(state, None, false, None)
}

pub(crate) fn emit_attention_snapshot_with_auto_advance(
    state: &AppState,
    last_auto_advanced_title: Option<String>,
    last_auto_advance_was_automatic: bool,
    last_flow_toggle_notice: Option<String>,
) -> AttentionQueueSnapshot {
    let active_watches = state.thread_watches.active_count();
    let snap = state
        .attention_queue
        .write()
        .snapshot(Utc::now(), active_watches);
    let snapshot = enrich_snapshot(
        state,
        snap,
        last_auto_advanced_title,
        last_auto_advance_was_automatic,
        last_flow_toggle_notice,
    );
    let _ = state
        .events_tx
        .send(HudEvent::AttentionQueueUpdated(snapshot.clone()));
    snapshot
}

pub(crate) fn set_flow_auto_advance_impl(
    state: &AppState,
    enabled: bool,
    app_scope: Option<String>,
) -> AttentionQueueSnapshot {
    set_flow_auto_advance_with_notice(state, enabled, app_scope, false)
}

fn set_flow_auto_advance_with_notice(
    state: &AppState,
    enabled: bool,
    app_scope: Option<String>,
    emit_toggle_notice: bool,
) -> AttentionQueueSnapshot {
    let active_watches = state.thread_watches.active_count();
    let fallback_snap = state
        .attention_queue
        .write()
        .snapshot(Utc::now(), active_watches);
    let resolved_scope = app_scope
        .as_deref()
        .and_then(|raw| {
            let trimmed = raw.trim();
            normalize_auto_next_scope_key(trimmed).map(|k| (k, trimmed.to_string()))
        })
        .or_else(|| resolve_active_auto_next_scope(state, &fallback_snap.items));

    let notice = if let Some((scope_key, label)) = resolved_scope {
        let updated_settings = {
            let mut settings = state.settings.write();
            settings
                .attention_auto_next_disabled_apps
                .retain(|existing| {
                    normalize_auto_next_scope_key(existing).as_deref() != Some(scope_key.as_str())
                });
            if !enabled {
                settings.attention_auto_next_disabled_apps.push(scope_key);
            }
            settings.clone()
        };
        spawn_save_settings(state.settings.clone());
        let _ = state
            .events_tx
            .send(HudEvent::SettingsUpdated(Box::new(updated_settings)));
        if emit_toggle_notice {
            Some(if enabled {
                format!("Auto-next on for {label}")
            } else {
                format!("Auto-next off for {label}")
            })
        } else {
            None
        }
    } else {
        state.thread_watches.set_flow_auto_advance(enabled);
        if emit_toggle_notice {
            Some(if enabled {
                "Auto-next on".to_string()
            } else {
                "Auto-next off".to_string()
            })
        } else {
            None
        }
    };

    emit_attention_snapshot_with_auto_advance(state, None, false, notice)
}

/// Global hotkey handler (`Alt+Shift+A` / `⌥⇧A`): toggles `Auto-next` ON/OFF for the currently
/// active app scope and emits a toast confirmation.
pub(crate) fn toggle_flow_auto_advance_for_current_app(
    state: &AppState,
) -> AttentionQueueSnapshot {
    let snap = current_snapshot(state);
    let next_enabled = !snap.flow_auto_advance;
    set_flow_auto_advance_with_notice(state, next_enabled, snap.flow_auto_advance_app, true)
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
    let snapshot = enrich_snapshot(state, snapshot, None, false, None);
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
        let snapshot = enrich_snapshot(state, snapshot, None, false, None);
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
        let snapshot = enrich_snapshot(state, snapshot, None, false, None);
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
    let scope_changed = if let Some((scope_key, _)) = auto_next_scope_for_window(win) {
        let enabled = {
            let disabled = &state.settings.read().attention_auto_next_disabled_apps;
            is_auto_next_enabled_for_scope(disabled, &scope_key)
        };
        state
            .thread_watches
            .update_flow_scope(Some(scope_key), enabled)
    } else {
        false
    };
    if resolved_count > 0 || cancelled_watch || scope_changed {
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
        auto_resolve: Some(AttentionAutoResolve {
            context_key_prefix: Some(context_key),
            url_prefix: None,
            app_name: None,
            window_title_contains: None,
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
        auto_resolve: Some(AttentionAutoResolve {
            context_key_prefix: Some(context_key),
            url_prefix: None,
            app_name: None,
            window_title_contains: None,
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

fn canonical_app_family(app_name: &str) -> String {
    let low = app_name.trim().to_ascii_lowercase();
    match low.as_str() {
        "code" | "visual studio code" | "code - insiders" | "visual studio code - insiders" => {
            "vscode".to_string()
        }
        "google chrome" | "chrome" => "chrome".to_string(),
        "brave browser" | "brave" => "brave".to_string(),
        "microsoft edge" | "edge" => "edge".to_string(),
        "zen browser" | "zen" => "zen".to_string(),
        "iterm" | "iterm2" => "iterm2".to_string(),
        _ => low,
    }
}

fn apps_match(a: &str, b: &str) -> bool {
    let ca = canonical_app_family(a);
    let cb = canonical_app_family(b);
    !ca.is_empty() && ca == cb
}

fn is_browser_app(app_name: &str) -> bool {
    matches!(
        canonical_app_family(app_name).as_str(),
        "chrome"
            | "arc"
            | "safari"
            | "firefox"
            | "brave"
            | "edge"
            | "vivaldi"
            | "opera"
            | "orion"
            | "zen"
            | "dia"
            | "comet"
            | "waterfox"
            | "librewolf"
    )
}

fn extract_url_host(url: &str) -> Option<String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return None;
    }
    let after_scheme = if let Some(idx) = trimmed.find("://") {
        &trimmed[idx + 3..]
    } else {
        trimmed
    };
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .trim();
    if authority.is_empty() {
        return None;
    }
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next()?
    } else {
        host_port.split(':').next()?
    };
    let normalized = host
        .trim()
        .trim_end_matches('.')
        .to_ascii_lowercase();
    let stripped = normalized.strip_prefix("www.").unwrap_or(&normalized);
    if stripped.is_empty() {
        None
    } else {
        Some(stripped.to_string())
    }
}

fn normalize_url_for_compare(url: &str) -> String {
    let without_frag = url.trim().split('#').next().unwrap_or("").trim();
    without_frag.trim_end_matches('/').to_ascii_lowercase()
}

fn is_still_in_same_app(current_win: &ActiveWindowInfo, submitted_win: &ActiveWindowInfo) -> bool {
    if adapters::orca::is_orca_app(submitted_win) {
        return adapters::orca::is_orca_app(current_win);
    }
    if !apps_match(&current_win.app_name, &submitted_win.app_name) {
        return false;
    }
    if is_browser_app(&submitted_win.app_name) {
        if let (Some(sub_host), Some(cur_host)) = (
            submitted_win.url.as_deref().and_then(extract_url_host),
            current_win.url.as_deref().and_then(extract_url_host),
        ) {
            return sub_host == cur_host;
        }
    }
    true
}

/// Selects the highest-priority focusable queue item belonging strictly to the **same app** as
/// `submitted_win` (never jumping across different apps), skipping the thread/window/URL just
/// submitted to.
///
/// - **Orca:** matches focusable Orca pane/worktree items (`canCliFocus == true`) outside the
///   submitted `context_key`.
/// - **Multi-window desktop apps (Antigravity, Cursor, VS Code, Claude, ChatGPT, etc.):**
///   matches `FocusWindow` items for the same app targeting a sibling window (`window_title_contains`
///   not matching the submitted window title, or a distinct PID of the same app).
/// - **Browser AI surfaces (`claude.ai`, `chatgpt.com`, etc.):** matches same-host `OpenUrl` items
///   with a different URL, or sibling browser windows for the same browser app.
fn select_next_same_app_flow_item<'a>(
    items: &'a [AttentionItem],
    submitted_win: &ActiveWindowInfo,
) -> Option<&'a AttentionItem> {
    let submitted_ctx_lower = submitted_win
        .context_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let submitted_title_lower = submitted_win.window_title.trim().to_ascii_lowercase();
    let submitted_is_orca = adapters::orca::is_orca_app(submitted_win);
    let submitted_is_browser = is_browser_app(&submitted_win.app_name);
    let submitted_host = submitted_win.url.as_deref().and_then(extract_url_host);
    let submitted_url_norm = submitted_win
        .url
        .as_deref()
        .map(normalize_url_for_compare)
        .filter(|s| !s.is_empty());

    items.iter().find(|item| {
        if item
            .auto_resolve
            .as_ref()
            .is_some_and(|rule| rule.matches_window(submitted_win))
        {
            return false;
        }

        match &item.focus_target {
            AttentionFocusTarget::AdapterTarget {
                adapter_id,
                payload,
            } => {
                if adapter_id.eq_ignore_ascii_case("orca") {
                    if !submitted_is_orca {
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
                } else if !apps_match(&submitted_win.app_name, adapter_id) {
                    return false;
                }

                if let Some(ref sub) = submitted_ctx_lower {
                    if let Some(item_ctx) = payload
                        .get("contextKey")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_ascii_lowercase)
                    {
                        if &item_ctx == sub
                            || item_ctx.starts_with(sub)
                            || sub.starts_with(&item_ctx)
                        {
                            return false;
                        }
                    }
                }
                true
            }
            AttentionFocusTarget::FocusWindow {
                app_name,
                pid,
                window_title_contains,
            } => {
                let same_app = apps_match(&submitted_win.app_name, app_name)
                    || (pid.is_some() && submitted_win.pid == *pid);
                if !same_app {
                    return false;
                }

                let distinct_pid =
                    pid.is_some() && submitted_win.pid.is_some() && *pid != submitted_win.pid;
                if distinct_pid {
                    return true;
                }

                let Some(needle) = window_title_contains
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    // Same PID and no title selector — cannot target a different window in this app.
                    return false;
                };
                !submitted_title_lower.contains(&needle.to_ascii_lowercase())
            }
            AttentionFocusTarget::OpenUrl { url } => {
                if !submitted_is_browser {
                    return false;
                }
                let (Some(ref sub_host), Some(item_host)) = (&submitted_host, extract_url_host(url))
                else {
                    return false;
                };
                if sub_host != &item_host {
                    return false;
                }
                if let Some(ref sub_url) = submitted_url_norm {
                    if normalize_url_for_compare(url) == *sub_url {
                        return false;
                    }
                }
                true
            }
        }
    })
}

/// Selects the highest-priority focusable queue item (any source: Orca, Slack/URL, app window)
/// for manual "Next in Queue" (`⌥⇧N`), skipping unfocusable Orca folder chats and preferring
/// items outside the currently focused context.
fn select_next_focusable_attention_item<'a>(
    items: &'a [AttentionItem],
    current_context_key: Option<&str>,
) -> Option<&'a AttentionItem> {
    let is_focusable = |item: &&AttentionItem| -> bool {
        match &item.focus_target {
            AttentionFocusTarget::AdapterTarget {
                adapter_id,
                payload,
            } if adapter_id.eq_ignore_ascii_case("orca") => payload
                .get("canCliFocus")
                .and_then(|v| v.as_bool())
                .unwrap_or_else(|| {
                    payload
                        .get("handle")
                        .and_then(|v| v.as_str())
                        .is_some_and(|s| !s.trim().is_empty())
                        || payload
                            .get("worktreeId")
                            .and_then(|v| v.as_str())
                            .is_some_and(|s| {
                                let t = s.trim();
                                !t.is_empty() && !t.to_ascii_lowercase().starts_with("folder:")
                            })
                }),
            _ => true,
        }
    };

    let current_lower = current_context_key
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);

    let matches_current = |item: &AttentionItem| -> bool {
        let Some(ref cur) = current_lower else {
            return false;
        };
        let item_ctx = match &item.focus_target {
            AttentionFocusTarget::AdapterTarget { payload, .. } => payload
                .get("contextKey")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty()),
            _ => None,
        }
        .or_else(|| {
            item.auto_resolve
                .as_ref()
                .and_then(|r| r.context_key_prefix.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        });
        item_ctx.is_some_and(|ctx| {
            let ctx_lower = ctx.to_ascii_lowercase();
            &ctx_lower == cur || ctx_lower.starts_with(cur) || cur.starts_with(&ctx_lower)
        })
    };

    items
        .iter()
        .filter(is_focusable)
        .find(|item| !matches_current(item))
        .or_else(|| items.iter().find(is_focusable))
}

/// Jumps immediately to the highest-priority focusable item in the Attention Queue
/// (triggered via global `⌥⇧N` / `Alt+Shift+N` hotkey or the HUD Next button).
pub(crate) async fn focus_next_attention_item_impl(
    state: &AppState,
) -> Result<Option<AttentionItem>, String> {
    let current_context_key = state
        .focused_window
        .read()
        .as_ref()
        .and_then(|w| w.context_key.clone());
    let snapshot = current_snapshot(state);
    let Some(next) =
        select_next_focusable_attention_item(&snapshot.items, current_context_key.as_deref())
            .cloned()
    else {
        return Ok(None);
    };

    let focused = focus_attention_item_impl(state, &next.id).await?;
    if focused {
        emit_attention_snapshot_with_auto_advance(state, Some(next.title.clone()), false, None);
        Ok(Some(next))
    } else {
        Ok(None)
    }
}

/// Within-app Auto-next: after the user submits a dictated message in an app (Orca, Antigravity,
/// Cursor, VS Code, Claude, ChatGPT, etc.), wait briefly to let the send settle, confirm the user
/// is still inside that same app, and automatically jump to the next queued thread/window/tab
/// belonging strictly to that same app.
pub(crate) fn maybe_auto_advance_within_app_after_submit(
    state: AppState,
    submitted_win: ActiveWindowInfo,
) {
    if !is_auto_next_enabled_for_window(&state, &submitted_win) {
        return;
    }
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(FLOW_AUTO_ADVANCE_DELAY_MS)).await;
        if !is_auto_next_enabled_for_window(&state, &submitted_win) {
            return;
        }
        let still_in_same_app = state
            .focused_window
            .read()
            .as_ref()
            .is_some_and(|cur| is_still_in_same_app(cur, &submitted_win));
        if !still_in_same_app {
            return;
        }
        let snapshot = current_snapshot(&state);
        let Some(next) = select_next_same_app_flow_item(&snapshot.items, &submitted_win).cloned()
        else {
            return;
        };
        match focus_attention_item_impl(&state, &next.id).await {
            Ok(true) => {
                tracing::info!(
                    item_id = %next.id,
                    title = %next.title,
                    app = %submitted_win.app_name,
                    "Auto-next advanced within app to next queued thread"
                );
                emit_attention_snapshot_with_auto_advance(&state, Some(next.title), true, None);
            }
            Ok(false) => {}
            Err(err) => {
                tracing::debug!(
                    %err,
                    item_id = %next.id,
                    app = %submitted_win.app_name,
                    "Auto-next skipped after focus error"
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
            let already_in_same_pid = state
                .focused_window
                .read()
                .as_ref()
                .and_then(|w| w.pid)
                == Some(resolved_pid);
            let title_filter = window_title_contains
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            tokio::task::spawn_blocking(move || {
                if let Some(ref title) = title_filter {
                    if focus_app_window_by_title(Some(resolved_pid), Some(title)) {
                        return true;
                    }
                    // When switching from a different app (manual Jump & Talk), still bring the
                    // target app forward if its window title drifted. When already inside the
                    // same PID (within-app Auto-next), return false so we don't falsely dismiss.
                    if !already_in_same_pid {
                        return activate_app_by_pid(Some(resolved_pid));
                    }
                    false
                } else {
                    activate_app_by_pid(Some(resolved_pid))
                }
            })
            .await
            .map_err(|e| format!("window activation task error: {e}"))?
        }
        AttentionFocusTarget::AdapterTarget {
            adapter_id,
            payload,
        } => {
            if adapter_id.eq_ignore_ascii_case("orca") {
                let switched = match resolve_orca_focus_plan(&payload)? {
                    OrcaFocusPlan::SwitchTerminal(handle) => {
                        adapters::switch_to_orca_terminal(&handle)
                            .await
                            .map_err(|e| format!("Orca switch failed: {e}"))?
                    }
                    OrcaFocusPlan::ActivateWorktree(wt_id) => {
                        adapters::activate_orca_worktree(&wt_id)
                            .await
                            .map_err(|e| format!("Orca worktree activate failed: {e}"))?
                    }
                    OrcaFocusPlan::BringOrcaForwardOnly => {
                        // Orca CLI does not yet support activating `folder:` workspaces;
                        // bring Orca forward cleanly below and return `false` so the queue
                        // item stays visible until selected in Orca's sidebar or replied inline.
                        false
                    }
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum OrcaFocusPlan {
    SwitchTerminal(String),
    ActivateWorktree(String),
    BringOrcaForwardOnly,
}

fn resolve_orca_focus_plan(payload: &serde_json::Value) -> Result<OrcaFocusPlan, String> {
    if let Some(handle) = payload
        .get("handle")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Ok(OrcaFocusPlan::SwitchTerminal(handle.to_string()));
    }
    if let Some(wt_id) = payload
        .get("worktreeId")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let explicit_unfocusable =
            payload.get("canCliFocus").and_then(|v| v.as_bool()) == Some(false);
        if explicit_unfocusable || wt_id.to_ascii_lowercase().starts_with("folder:") {
            return Ok(OrcaFocusPlan::BringOrcaForwardOnly);
        }
        return Ok(OrcaFocusPlan::ActivateWorktree(wt_id.to_string()));
    }
    Err("Orca focus target missing terminal handle or worktree ID".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_orca_attention_request_formats_dedupe_subtitle_and_focus_target() {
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
        assert_eq!(blocked.priority, AttentionPriority::Blocked);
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
        assert_eq!(ready.priority, AttentionPriority::Ready);
        assert_eq!(ready.dedupe_key.as_deref(), Some("orca:term-42"));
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
        let orca_win = ActiveWindowInfo {
            app_name: "Orca".to_string(),
            context_key: Some("orca:repo::/tmp/current|pane:tab-1:leaf-1".to_string()),
            ..Default::default()
        };
        let picked = select_next_same_app_flow_item(&items, &orca_win)
            .expect("should pick next focusable Orca item");
        assert_eq!(picked.title, "Next chat");

        // Manual "Next in Queue" also supports non-Orca URL/window items while skipping folder chats
        // and preferring items outside the currently focused context.
        let slack_item = sanitize_attention_request(
            PushAttentionItemRequest {
                dedupe_key: Some("slack:eng".into()),
                source_id: Some("slack".into()),
                source_label: Some("Slack".into()),
                priority: AttentionPriority::Urgent,
                reason: Some("Mention".into()),
                title: "#eng-alerts".into(),
                subtitle: None,
                preview: "Can you review?".into(),
                focus_target: AttentionFocusTarget::OpenUrl {
                    url: "https://app.slack.com/client/T1/C1".into(),
                },
                auto_resolve: None,
                ttl_secs: None,
            },
            now,
        )
        .unwrap();
        let mixed = vec![items[0].clone(), items[1].clone(), slack_item];
        let next_any = select_next_focusable_attention_item(
            &mixed,
            Some("orca:repo::/tmp/current|pane:tab-1:leaf-1"),
        )
        .expect("should pick Slack URL item");
        assert_eq!(next_any.title, "#eng-alerts");
    }

    #[test]
    fn select_next_same_app_flow_item_scopes_multi_window_ide_and_browser_strictly_within_app() {
        let now = Utc::now();

        let orca_blocked = sanitize_attention_request(
            PushAttentionItemRequest {
                dedupe_key: Some("orca:term-9".into()),
                source_id: Some("orca".into()),
                source_label: Some("Orca".into()),
                priority: AttentionPriority::Blocked,
                reason: Some("Waiting for approval".into()),
                title: "Orca higher priority".into(),
                subtitle: None,
                preview: "Approve?".into(),
                focus_target: AttentionFocusTarget::AdapterTarget {
                    adapter_id: "orca".into(),
                    payload: json!({ "handle": "term-9", "canCliFocus": true }),
                },
                auto_resolve: None,
                ttl_secs: None,
            },
            now,
        )
        .unwrap();

        let same_agy_window = sanitize_attention_request(
            PushAttentionItemRequest {
                dedupe_key: Some("agy:computer-hud".into()),
                source_id: Some("antigravity".into()),
                source_label: Some("Antigravity".into()),
                priority: AttentionPriority::Blocked,
                reason: Some("Ready".into()),
                title: "computer-hud".into(),
                subtitle: None,
                preview: "Done".into(),
                focus_target: AttentionFocusTarget::FocusWindow {
                    app_name: "Antigravity".into(),
                    pid: None,
                    window_title_contains: Some("computer-hud".into()),
                },
                auto_resolve: Some(AttentionAutoResolve {
                    context_key_prefix: None,
                    url_prefix: None,
                    app_name: Some("Antigravity".into()),
                    window_title_contains: Some("computer-hud".into()),
                }),
                ttl_secs: None,
            },
            now,
        )
        .unwrap();

        let sibling_agy_window = sanitize_attention_request(
            PushAttentionItemRequest {
                dedupe_key: Some("agy:billing-service".into()),
                source_id: Some("antigravity".into()),
                source_label: Some("Antigravity".into()),
                priority: AttentionPriority::Ready,
                reason: Some("Finished turn".into()),
                title: "billing-service".into(),
                subtitle: None,
                preview: "Migration ready".into(),
                focus_target: AttentionFocusTarget::FocusWindow {
                    app_name: "Antigravity".into(),
                    pid: None,
                    window_title_contains: Some("billing-service".into()),
                },
                auto_resolve: Some(AttentionAutoResolve {
                    context_key_prefix: None,
                    url_prefix: None,
                    app_name: Some("Antigravity".into()),
                    window_title_contains: Some("billing-service".into()),
                }),
                ttl_secs: None,
            },
            now,
        )
        .unwrap();

        let cursor_window = sanitize_attention_request(
            PushAttentionItemRequest {
                dedupe_key: Some("cursor:api".into()),
                source_id: Some("cursor".into()),
                source_label: Some("Cursor".into()),
                priority: AttentionPriority::Urgent,
                reason: Some("Tests failed".into()),
                title: "api-server".into(),
                subtitle: None,
                preview: "1 failure".into(),
                focus_target: AttentionFocusTarget::FocusWindow {
                    app_name: "Cursor".into(),
                    pid: None,
                    window_title_contains: Some("api-server".into()),
                },
                auto_resolve: None,
                ttl_secs: None,
            },
            now,
        )
        .unwrap();

        let items = vec![
            orca_blocked,
            cursor_window,
            same_agy_window,
            sibling_agy_window,
        ];

        // Submitting in Antigravity ("computer-hud") must skip Orca, Cursor, and "computer-hud",
        // advancing strictly to the sibling Antigravity window ("billing-service").
        let submitted_agy = ActiveWindowInfo {
            app_name: "Antigravity".into(),
            window_title: "computer-hud — Antigravity".into(),
            pid: Some(4200),
            ..Default::default()
        };
        let picked_agy = select_next_same_app_flow_item(&items, &submitted_agy)
            .expect("should pick sibling Antigravity window");
        assert_eq!(picked_agy.title, "billing-service");

        // Browser same-site scoping: submitting on claude.ai only advances to another claude.ai chat,
        // ignoring chatgpt.com and desktop apps.
        let claude_same = sanitize_attention_request(
            PushAttentionItemRequest {
                dedupe_key: Some("claude:1".into()),
                source_id: Some("claude".into()),
                source_label: Some("Claude".into()),
                priority: AttentionPriority::Blocked,
                reason: None,
                title: "Current Claude chat".into(),
                subtitle: None,
                preview: "Done".into(),
                focus_target: AttentionFocusTarget::OpenUrl {
                    url: "https://claude.ai/chat/111".into(),
                },
                auto_resolve: None,
                ttl_secs: None,
            },
            now,
        )
        .unwrap();
        let chatgpt_other = sanitize_attention_request(
            PushAttentionItemRequest {
                dedupe_key: Some("chatgpt:9".into()),
                source_id: Some("chatgpt".into()),
                source_label: Some("ChatGPT".into()),
                priority: AttentionPriority::Urgent,
                reason: None,
                title: "ChatGPT thread".into(),
                subtitle: None,
                preview: "Done".into(),
                focus_target: AttentionFocusTarget::OpenUrl {
                    url: "https://chatgpt.com/c/999".into(),
                },
                auto_resolve: None,
                ttl_secs: None,
            },
            now,
        )
        .unwrap();
        let claude_next = sanitize_attention_request(
            PushAttentionItemRequest {
                dedupe_key: Some("claude:2".into()),
                source_id: Some("claude".into()),
                source_label: Some("Claude".into()),
                priority: AttentionPriority::Ready,
                reason: None,
                title: "Second Claude chat".into(),
                subtitle: None,
                preview: "Draft ready".into(),
                focus_target: AttentionFocusTarget::OpenUrl {
                    url: "https://claude.ai/chat/222".into(),
                },
                auto_resolve: None,
                ttl_secs: None,
            },
            now,
        )
        .unwrap();

        let web_items = vec![claude_same, chatgpt_other, claude_next];
        let submitted_chrome = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            window_title: "Claude".into(),
            url: Some("https://claude.ai/chat/111/".into()),
            ..Default::default()
        };
        let picked_claude = select_next_same_app_flow_item(&web_items, &submitted_chrome)
            .expect("should pick sibling claude.ai tab");
        assert_eq!(picked_claude.title, "Second Claude chat");
    }

    #[test]
    fn resolve_orca_focus_plan_brings_orca_forward_for_folder_workspaces_instead_of_failing() {
        let folder_chat = serde_json::json!({
            "kind": "chat",
            "handle": null,
            "worktreeId": "folder:6cefac5e-9b2f-4bc0-b7d6-4d8d91a42d66",
            "canCliFocus": false,
        });
        assert_eq!(
            resolve_orca_focus_plan(&folder_chat),
            Ok(OrcaFocusPlan::BringOrcaForwardOnly)
        );

        let git_chat = serde_json::json!({
            "kind": "chat",
            "handle": null,
            "worktreeId": "repo::/tmp/my-worktree",
            "canCliFocus": true,
        });
        assert_eq!(
            resolve_orca_focus_plan(&git_chat),
            Ok(OrcaFocusPlan::ActivateWorktree(
                "repo::/tmp/my-worktree".to_string()
            ))
        );

        let terminal = serde_json::json!({
            "kind": "terminal",
            "handle": "term_123",
            "worktreeId": "folder:6cefac5e-9b2f-4bc0-b7d6-4d8d91a42d66",
            "canCliFocus": true,
        });
        assert_eq!(
            resolve_orca_focus_plan(&terminal),
            Ok(OrcaFocusPlan::SwitchTerminal("term_123".to_string()))
        );

        let empty = serde_json::json!({ "kind": "chat" });
        assert!(resolve_orca_focus_plan(&empty).is_err());
    }

    #[test]
    fn per_app_auto_next_defaults_on_and_disables_independently_by_app_and_web_host() {
        let empty: Vec<String> = Vec::new();
        assert!(is_auto_next_enabled_for_scope(&empty, "orca"));
        assert!(is_auto_next_enabled_for_scope(&empty, "antigravity"));
        assert!(is_auto_next_enabled_for_scope(&empty, "claude.ai"));

        let disabled = vec!["antigravity".to_string(), "claude.ai".to_string()];
        let agy_win = ActiveWindowInfo {
            app_name: "Antigravity".into(),
            ..Default::default()
        };
        let orca_win = ActiveWindowInfo {
            app_name: "Orca".into(),
            ..Default::default()
        };
        let claude_tab = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            url: Some("https://claude.ai/chat/123".into()),
            ..Default::default()
        };
        let chatgpt_tab = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            url: Some("https://chatgpt.com/c/456".into()),
            ..Default::default()
        };

        let (agy_key, agy_label) = auto_next_scope_for_window(&agy_win).unwrap();
        assert_eq!(agy_key, "antigravity");
        assert_eq!(agy_label, "Antigravity");
        assert!(!is_auto_next_enabled_for_scope(&disabled, &agy_key));

        let (orca_key, _) = auto_next_scope_for_window(&orca_win).unwrap();
        assert!(is_auto_next_enabled_for_scope(&disabled, &orca_key));

        let (claude_key, claude_label) = auto_next_scope_for_window(&claude_tab).unwrap();
        assert_eq!(claude_key, "claude.ai");
        assert_eq!(claude_label, "claude.ai");
        assert!(!is_auto_next_enabled_for_scope(&disabled, &claude_key));

        let (chatgpt_key, _) = auto_next_scope_for_window(&chatgpt_tab).unwrap();
        assert_eq!(chatgpt_key, "chatgpt.com");
        assert!(is_auto_next_enabled_for_scope(&disabled, &chatgpt_key));
    }
}
