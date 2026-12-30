//! Universal Attention Queue runtime, Orca thread watcher, auto-resolve on focus change,
//! and action executors (Jump & Talk focus / safe URL open).

use crate::*;
use serde_json::json;
use shared_types::{
    is_safe_attention_url, sanitize_attention_request, ActiveWindowInfo, AttentionAutoNextMode,
    AttentionAutoResolve, AttentionFocusTarget, AttentionItem, AttentionPriority,
    AttentionQueueSnapshot, HudEvent, PushAttentionItemRequest,
};
use std::collections::HashMap;
use std::time::Instant;

pub const MAX_CONCURRENT_WATCHES: usize = 8;
const WATCH_WAIT_SLICE_MS: u64 = 120_000;
const MAX_WATCH_SLICES: usize = 15;
const ORCA_POLLER_ACTIVE_SECS: u64 = 4;
const ORCA_POLLER_IDLE_SECS: u64 = 16;
const EXTERNAL_AGENT_POLLER_ACTIVE_SECS: u64 = 4;
const EXTERNAL_AGENT_POLLER_IDLE_SECS: u64 = 10;
const FLOW_AUTO_ADVANCE_DELAY_MS: u64 = 280;
/// Maximum time Auto-next may spend running a live `orca agent list` prune before falling back to
/// the background poller's snapshot so a slow CLI call never stalls focus-switching for seconds.
const FLOW_AUTO_ADVANCE_PRUNE_TIMEOUT_MS: u64 = 450;
/// Hard freshness ceiling after a submit: an Auto-next task older than this MUST abort instead of
/// executing a surprise delayed focus hijack once the user may have resumed speaking or working.
const FLOW_AUTO_ADVANCE_MAX_AGE_MS: u64 = 1_200;
/// Window after an Auto-next jump during which returning to the prior context is recorded as an
/// `undo_jump` friction signal in `dev-recorder`.
const UNDO_AUTO_NEXT_WINDOW_SECS: u64 = 10;

struct WatchEntry {
    watch_id: u64,
    context_key: String,
    started_at: Instant,
    task: tauri::async_runtime::JoinHandle<()>,
}

/// Tracks the most recent programmatic focus jump (`auto_next` or `attention_jump`) so the
/// background context-switch logger tags the jump accurately instead of inheriting a stale click,
/// and so immediate return to the prior surface can be logged as an `undo_jump` friction signal.
#[derive(Debug, Clone)]
pub(crate) struct ProgrammaticFocusMark {
    pub trigger: &'static str,
    pub at: Instant,
    pub trigger_consumed: bool,
    pub episode_id: Option<String>,
    pub app_name: String,
    pub from_context_key: Option<String>,
    pub from_context_label: Option<String>,
    pub to_item_id: Option<String>,
    pub to_title: String,
    pub observed_departure: bool,
}

/// Manages bounded background watchers (manual Orca `terminal wait` watches, the automatic
/// `orca agent list` poller, and the standalone Antigravity / Claude Code / Codex session poller)
/// plus Flow Mode auto-advance state.
pub struct ThreadWatchManager {
    watches: Mutex<HashMap<String, WatchEntry>>,
    next_watch_id: AtomicU64,
    orca_working_count: AtomicUsize,
    external_working_count: AtomicUsize,
    orca_worktree_paths: Mutex<Vec<String>>,
    active_count: Arc<AtomicUsize>,
    flow_auto_advance: Arc<AtomicBool>,
    flow_auto_advance_gen: AtomicU64,
    last_flow_scope: Mutex<Option<(String, bool)>>,
    poller_task: Mutex<Option<tauri::async_runtime::JoinHandle<()>>>,
    external_poller_task: Mutex<Option<tauri::async_runtime::JoinHandle<()>>>,
    last_programmatic_focus: Mutex<Option<ProgrammaticFocusMark>>,
    last_persisted_items_rev: Mutex<u64>,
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
            next_watch_id: AtomicU64::new(1),
            orca_working_count: AtomicUsize::new(0),
            external_working_count: AtomicUsize::new(0),
            orca_worktree_paths: Mutex::new(Vec::new()),
            active_count: Arc::new(AtomicUsize::new(0)),
            // Default ON per app; opted out per app via `attention_auto_next_disabled_apps`.
            flow_auto_advance: Arc::new(AtomicBool::new(true)),
            flow_auto_advance_gen: AtomicU64::new(0),
            last_flow_scope: Mutex::new(None),
            poller_task: Mutex::new(None),
            external_poller_task: Mutex::new(None),
            last_programmatic_focus: Mutex::new(None),
            last_persisted_items_rev: Mutex::new(0),
        }
    }

    pub(crate) fn persist_items_if_newer(
        &self,
        store: &context_engine::ContextStore,
        rev: u64,
        items: &[shared_types::AttentionItem],
    ) -> anyhow::Result<bool> {
        let mut last_rev = self.last_persisted_items_rev.lock();
        if rev <= *last_rev {
            return Ok(false);
        }
        store.replace_attention_queue_items(items)?;
        *last_rev = rev;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_programmatic_focus(
        &self,
        trigger: &'static str,
        episode_id: Option<String>,
        app_name: String,
        from_context_key: Option<String>,
        from_context_label: Option<String>,
        to_item_id: Option<String>,
        to_title: String,
    ) {
        *self.last_programmatic_focus.lock() = Some(ProgrammaticFocusMark {
            trigger,
            at: Instant::now(),
            trigger_consumed: false,
            episode_id,
            app_name,
            from_context_key,
            from_context_label,
            to_item_id,
            to_title,
            observed_departure: false,
        });
    }

    pub(crate) fn clear_programmatic_focus_if_unconsumed(&self) {
        let mut guard = self.last_programmatic_focus.lock();
        if guard.as_ref().is_some_and(|m| !m.trigger_consumed) {
            *guard = None;
        }
    }

    /// Consumes the programmatic focus trigger tag (e.g. `"auto_next"` / `"attention_jump"`)
    /// once for the Activity Log context-switch card while retaining the mark for `undo_jump`
    /// detection if it was an `"auto_next"` jump.
    pub(crate) fn take_recent_programmatic_focus_trigger(
        &self,
        max_age: std::time::Duration,
    ) -> Option<(&'static str, Option<String>)> {
        let mut guard = self.last_programmatic_focus.lock();
        let mark = guard.as_mut()?;
        if mark.trigger_consumed || mark.at.elapsed() > max_age {
            return None;
        }
        mark.trigger_consumed = true;
        let title = mark.to_title.trim();
        let label = if title.is_empty() {
            None
        } else {
            Some(title.to_string())
        };
        Some((mark.trigger, label))
    }

    /// Updates departure/return tracking for the last `"auto_next"` jump. Returns the consumed
    /// mark when the user jumps back to the original surface within `UNDO_AUTO_NEXT_WINDOW_SECS`.
    pub(crate) fn observe_focus_for_undo_jump(
        &self,
        current_context_key: &str,
        now: Instant,
    ) -> Option<(ProgrammaticFocusMark, u64)> {
        let mut guard = self.last_programmatic_focus.lock();
        let mark = guard.as_mut()?;
        if mark.trigger != "auto_next" {
            return None;
        }
        let elapsed = now.saturating_duration_since(mark.at);
        if elapsed > std::time::Duration::from_secs(UNDO_AUTO_NEXT_WINDOW_SECS) {
            *guard = None;
            return None;
        }
        let from_key = mark.from_context_key.as_ref()?;
        let same_as_origin = current_context_key.eq_ignore_ascii_case(from_key);
        if !same_as_origin {
            mark.observed_departure = true;
            return None;
        }
        if mark.observed_departure {
            let consumed = guard.take()?;
            return Some((consumed, elapsed.as_millis() as u64));
        }
        None
    }

    pub fn bump_flow_auto_advance_gen(&self) -> u64 {
        self.flow_auto_advance_gen.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn flow_auto_advance_gen(&self) -> u64 {
        self.flow_auto_advance_gen.load(Ordering::SeqCst)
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

    fn recompute_active_count(&self, manual_watch_count: usize) -> bool {
        let orca = self.orca_working_count.load(Ordering::Relaxed);
        let external = self.external_working_count.load(Ordering::Relaxed);
        let new_total = manual_watch_count.max(orca) + external;
        let prev = self.active_count.swap(new_total, Ordering::Relaxed);
        prev != new_total
    }

    pub fn set_orca_working_count(&self, count: usize) -> bool {
        let guard = self.watches.lock();
        self.orca_working_count.store(count, Ordering::Relaxed);
        self.recompute_active_count(guard.len())
    }

    pub fn set_external_working_count(&self, count: usize) -> bool {
        let guard = self.watches.lock();
        self.external_working_count.store(count, Ordering::Relaxed);
        self.recompute_active_count(guard.len())
    }

    pub fn set_orca_worktree_paths(&self, paths: Vec<String>) {
        *self.orca_worktree_paths.lock() = paths;
    }

    pub fn orca_worktree_paths(&self) -> Vec<String> {
        self.orca_worktree_paths.lock().clone()
    }

    pub fn set_poller_task(&self, task: tauri::async_runtime::JoinHandle<()>) {
        if let Some(prev) = self.poller_task.lock().replace(task) {
            prev.abort();
        }
    }

    pub fn set_external_poller_task(&self, task: tauri::async_runtime::JoinHandle<()>) {
        if let Some(prev) = self.external_poller_task.lock().replace(task) {
            prev.abort();
        }
    }

    pub fn allocate_watch_id(&self) -> u64 {
        self.next_watch_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn register_with_id(
        &self,
        watch_id: u64,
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
                watch_id,
                context_key,
                started_at: Instant::now(),
                task,
            },
        );
        self.recompute_active_count(guard.len());
    }

    /// Removes `handle` only if the currently registered entry still belongs to `watch_id`,
    /// preventing a dying/replaced watcher task from evicting its successor.
    pub fn remove_if_id(&self, handle: &str, watch_id: u64) -> bool {
        let mut guard = self.watches.lock();
        let matches = guard
            .get(handle)
            .is_some_and(|entry| entry.watch_id == watch_id);
        if !matches {
            return false;
        }
        guard.remove(handle);
        self.recompute_active_count(guard.len());
        true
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
        self.recompute_active_count(guard.len());
        true
    }

    pub fn abort_all(&self) {
        if let Some(poller) = self.poller_task.lock().take() {
            poller.abort();
        }
        if let Some(ext_poller) = self.external_poller_task.lock().take() {
            ext_poller.abort();
        }
        let mut guard = self.watches.lock();
        for (_, entry) in guard.drain() {
            entry.task.abort();
        }
        self.orca_working_count.store(0, Ordering::Relaxed);
        self.external_working_count.store(0, Ordering::Relaxed);
        self.orca_worktree_paths.lock().clear();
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

pub(crate) fn is_auto_next_enabled_for_window(state: &AppState, win: &ActiveWindowInfo) -> bool {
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

/// Loads unexpired Attention Queue items and recent transition history from `memory.db`
/// so unread items survive restarts and `pnpm dev` reloads.
pub(crate) fn restore_attention_queue_from_store(
    store: &context_engine::ContextStore,
) -> shared_types::AttentionQueueState {
    let mut queue = shared_types::AttentionQueueState::new();
    let now = Utc::now();
    match store.load_attention_queue_items(now) {
        Ok(items) => {
            let restored = queue.restore_items(items, now);
            if restored > 0 {
                tracing::info!(restored, "Restored persisted Attention Queue item(s) from memory.db");
            }
        }
        Err(err) => {
            tracing::warn!(%err, "failed to load persisted attention_queue_items; starting empty");
        }
    }
    match store.list_attention_events(shared_types::MAX_ATTENTION_HISTORY) {
        Ok(history) => queue.restore_history(history),
        Err(err) => {
            tracing::debug!(%err, "failed to seed attention history from memory.db");
        }
    }
    queue
}

fn persist_attention_history_async(
    store: Arc<context_engine::ContextStore>,
    entries: Vec<shared_types::AttentionHistoryEntry>,
) {
    if entries.is_empty() {
        return;
    }
    // Must use `tauri::async_runtime::spawn_blocking` (not `tokio::task::spawn_blocking`):
    // sync `#[tauri::command]` handlers like `snooze_attention_item` and `dismiss_attention_item`
    // run on the main WebKit/AppKit thread with no ambient Tokio runtime context.
    tauri::async_runtime::spawn_blocking(move || {
        if let Err(err) = store.record_attention_events(&entries) {
            tracing::debug!(%err, count = entries.len(), "failed to persist attention_events");
        }
    });
}

fn persist_attention_items_async(
    store: Arc<context_engine::ContextStore>,
    thread_watches: Arc<ThreadWatchManager>,
    rev: u64,
    items: Vec<shared_types::AttentionItem>,
) {
    tauri::async_runtime::spawn_blocking(move || {
        if let Err(err) = thread_watches.persist_items_if_newer(&store, rev, &items) {
            tracing::debug!(%err, rev, count = items.len(), "failed to persist attention_queue_items");
        }
    });
}

pub(crate) fn flush_pending_attention_persistence(state: &AppState) {
    let (entries, dirty_items) = {
        let mut guard = state.attention_queue.write();
        (guard.drain_pending_history(), guard.take_dirty_items())
    };
    persist_attention_history_async(state.store.clone(), entries);
    if let Some((rev, items)) = dirty_items {
        persist_attention_items_async(
            state.store.clone(),
            state.thread_watches.clone(),
            rev,
            items,
        );
    }
}

fn enrich_snapshot(
    state: &AppState,
    mut snapshot: AttentionQueueSnapshot,
    last_auto_advanced_title: Option<String>,
    last_auto_advance_was_automatic: bool,
    last_flow_toggle_notice: Option<String>,
) -> AttentionQueueSnapshot {
    flush_pending_attention_persistence(state);
    let (disabled_apps, auto_next_mode) = {
        let s = state.settings.read();
        (
            s.attention_auto_next_disabled_apps.clone(),
            s.attention_auto_next_mode,
        )
    };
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
    snapshot.flow_auto_advance_mode = auto_next_mode;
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

/// Global hotkey handler (`Alt+A` / `⌥A`): toggles `Auto-next` ON/OFF for the currently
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
    dismiss_item_with_action(state, id_or_key, "dismissed", None)
}

pub(crate) fn resolve_item(state: &AppState, id_or_key: &str) -> bool {
    dismiss_item_with_action(state, id_or_key, "resolved", None)
}

fn dismiss_item_with_action(
    state: &AppState,
    id_or_key: &str,
    action: &str,
    detail: Option<String>,
) -> bool {
    let active_watches = state.thread_watches.active_count();
    let (removed, snapshot) = {
        let mut guard = state.attention_queue.write();
        let removed = guard.resolve_with_action(id_or_key, action, detail);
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

/// Returns the observable `ActiveWindowInfo.context_key` prefix for auto-resolving an Orca agent.
///
/// Orca's `visualLayouts` only exposes terminal panes (`tab-...:leaf-...`), never structured chat
/// panes (`structured-agent-session-...`). Using the worktree-level prefix (`orca:<worktree_id>`)
/// for chat sessions ensures switching to that workspace in Orca reliably auto-resolves the item
/// and suppresses notifications when already focused, while terminal sessions keep pane-level
/// precision so sibling terminal panes stay isolated.
fn orca_agent_auto_resolve_prefix(session: &adapters::OrcaAgentSession) -> String {
    let is_structured_chat = session.kind.eq_ignore_ascii_case("chat")
        || session
            .pane_key
            .as_deref()
            .is_some_and(|pk| pk.trim().starts_with("structured-agent-session-"));
    if is_structured_chat && !session.worktree_id.trim().is_empty() {
        format!("orca:{}", session.worktree_id.trim())
    } else {
        session.context_key()
    }
}

fn build_orca_agent_attention_request(
    session: &adapters::OrcaAgentSession,
    priority: AttentionPriority,
    reason: &str,
    preview: String,
    bot_name: Option<&str>,
) -> PushAttentionItemRequest {
    let context_key = session.context_key();
    let auto_resolve_prefix = orca_agent_auto_resolve_prefix(session);
    let normalized_bot_name = bot_name.map(str::trim).filter(|s| !s.is_empty());
    let can_cli_focus = session.can_cli_focus() || normalized_bot_name.is_some();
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
        "workspace": session.workspace,
        "botName": normalized_bot_name,
        "paneKey": session.pane_key,
        "contextKey": context_key,
        "canCliFocus": can_cli_focus,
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
            context_key_prefix: Some(auto_resolve_prefix),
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrcaAgentPollPhase {
    Working,
    PendingIdle,
    Idle,
}

/// Hysteresis state machine for `spawn_orca_agent_poller`:
/// - `Working` cancels any pending notification.
/// - `Blocked` (approval/permission prompt) notifies immediately on transition from `Working`.
/// - Regular `Ready` completions require one extra idle tick (~4s) so momentary between-turn
///   or background-task wakeups do not enqueue a still-active agent.
fn advance_orca_poll_phase(
    prev: Option<OrcaAgentPollPhase>,
    now_working: bool,
    is_blocked: bool,
    seeded: bool,
) -> (OrcaAgentPollPhase, bool) {
    if now_working {
        return (OrcaAgentPollPhase::Working, false);
    }
    if !seeded {
        return (OrcaAgentPollPhase::Idle, false);
    }
    match prev {
        Some(OrcaAgentPollPhase::Working) => {
            if is_blocked {
                (OrcaAgentPollPhase::Idle, true)
            } else {
                (OrcaAgentPollPhase::PendingIdle, false)
            }
        }
        Some(OrcaAgentPollPhase::PendingIdle) => (OrcaAgentPollPhase::Idle, true),
        Some(OrcaAgentPollPhase::Idle) | None => (OrcaAgentPollPhase::Idle, false),
    }
}

/// Returns `true` when `item` belongs to an Orca agent that is currently `working`
/// (and not blocked on an approval prompt), meaning the queued item is now stale.
fn item_matches_working_orca_agent(
    item: &AttentionItem,
    agent: &adapters::OrcaAgentSession,
) -> bool {
    if !agent.is_working() || agent.is_blocked_state() {
        return false;
    }

    let is_orca_item = item.source_id.eq_ignore_ascii_case("orca")
        || matches!(
            &item.focus_target,
            AttentionFocusTarget::AdapterTarget { adapter_id, .. }
                if adapter_id.eq_ignore_ascii_case("orca")
        );
    if !is_orca_item {
        return false;
    }

    let payload = match &item.focus_target {
        AttentionFocusTarget::AdapterTarget { payload, .. } => Some(payload),
        _ => None,
    };

    if let Some(handle) = agent
        .terminal_handle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if item.dedupe_key.eq_ignore_ascii_case(&format!("orca:{handle}")) {
            return true;
        }
        if payload
            .and_then(|p| p.get("handle"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .is_some_and(|h| h.eq_ignore_ascii_case(handle))
        {
            return true;
        }
    }

    let session_id = agent.orca_session_id.trim();
    if !session_id.is_empty() {
        if item
            .dedupe_key
            .eq_ignore_ascii_case(&format!("orca:agent:{session_id}"))
        {
            return true;
        }
        if payload
            .and_then(|p| p.get("orcaSessionId"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .is_some_and(|sid| sid.eq_ignore_ascii_case(session_id))
        {
            return true;
        }
    }

    // Only fall back to contextKey matching when the agent has an explicit pane_key so a working
    // pane never prunes a genuinely idle sibling pane in the same worktree.
    if agent
        .pane_key
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty())
    {
        let agent_ctx = agent.context_key();
        if payload
            .and_then(|p| p.get("contextKey"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .is_some_and(|c| c.eq_ignore_ascii_case(&agent_ctx))
        {
            return true;
        }
    }

    false
}

fn prune_working_orca_items_in_queue(
    queue: &mut shared_types::AttentionQueueState,
    agents: &[adapters::OrcaAgentSession],
) -> usize {
    let working: Vec<&adapters::OrcaAgentSession> = agents
        .iter()
        .filter(|a| a.is_working() && !a.is_blocked_state())
        .collect();
    if working.is_empty() {
        return 0;
    }
    queue.remove_matching_with_action(
        |item| {
            working
                .iter()
                .any(|agent| item_matches_working_orca_agent(item, agent))
        },
        "pruned_working",
        Some("Orca agent resumed working".to_string()),
    )
}

fn prune_working_orca_items(state: &AppState, agents: &[adapters::OrcaAgentSession]) -> usize {
    let pruned = {
        let mut guard = state.attention_queue.write();
        prune_working_orca_items_in_queue(&mut guard, agents)
    };
    if pruned > 0 {
        tracing::info!(
            pruned,
            "Pruned stale Orca attention item(s) whose agent resumed working"
        );
        emit_attention_snapshot(state);
    }
    pruned
}

/// Refreshes live Orca agent statuses right before Auto-next or manual Next jumps, pruning any
/// queued Orca items whose agent resumed working since the last background poll tick.
async fn prune_stale_working_orca_items_live(state: &AppState) {
    let has_orca_items = current_snapshot(state).items.iter().any(|item| {
        item.source_id.eq_ignore_ascii_case("orca")
            || matches!(
                &item.focus_target,
                AttentionFocusTarget::AdapterTarget { adapter_id, .. }
                    if adapter_id.eq_ignore_ascii_case("orca")
            )
    });
    if !has_orca_items {
        return;
    }
    if let Ok(agents) = adapters::list_orca_agents().await {
        let working_count = agents.iter().filter(|a| a.is_working()).count();
        let count_changed = state.thread_watches.set_orca_working_count(working_count);
        let pruned = prune_working_orca_items(state, &agents);
        if count_changed && pruned == 0 {
            emit_attention_snapshot(state);
        }
    }
}

struct AgentTurnAttentionNotice<'a> {
    thread_key: &'a str,
    context_key: Option<String>,
    source_kind: &'a str,
    display_source: &'a str,
    observed_title: &'a str,
    last_user_message: Option<&'a str>,
    raw_message: &'a str,
    reason: &'a str,
    rename_target: crate::work_context::ThreadRenameTarget,
    session_log_id: &'a str,
    is_focused: bool,
}

/// Shared turn-completion pipeline for both the Orca poller and the standalone external-agent
/// poller: records/refines the thread catch-up card, skips notification when the thread is already
/// focused, and otherwise overlays the live title/preview before upserting into the Attention Queue.
async fn observe_and_enqueue_agent_turn<F, Fut>(
    state: &AppState,
    notice: AgentTurnAttentionNotice<'_>,
    build_req: F,
) where
    F: FnOnce(String) -> Fut,
    Fut: std::future::Future<Output = PushAttentionItemRequest>,
{
    let (live_title, enriched_preview) = crate::work_context::observe_agent_thread_turn(
        state,
        notice.thread_key,
        notice.context_key,
        notice.source_kind,
        notice.display_source,
        notice.observed_title,
        notice.last_user_message,
        notice.raw_message,
        notice.reason,
        notice.rename_target,
    );
    if notice.is_focused {
        tracing::debug!(
            source = notice.source_kind,
            session_id = notice.session_log_id,
            "Agent finished while already focused; updated catch-up card, skipping notification"
        );
        return;
    }
    let mut req = build_req(enriched_preview).await;
    if !live_title.trim().is_empty() {
        req.title = live_title;
    }
    if let Err(err) = upsert_item(state, req) {
        tracing::warn!(
            %err,
            source = notice.source_kind,
            session_id = notice.session_log_id,
            "failed to enqueue agent attention item"
        );
    }
}

/// Spawns the lightweight background poller that watches ALL live Orca `chat` and `terminal`
/// agents via `orca agent list --json`, prunes stale queued items whenever an agent resumes
/// working, and enqueues an attention item whenever a working agent finishes its turn or blocks
/// for approval while unfocused.
pub(crate) fn spawn_orca_agent_poller(state: AppState) {
    let poller_state = state.clone();
    let task = tauri::async_runtime::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(1_500)).await;
        let mut prev_phases: HashMap<String, OrcaAgentPollPhase> = HashMap::new();
        let mut seeded = false;

        loop {
            if !is_orca_running(&poller_state) {
                poller_state.thread_watches.set_orca_worktree_paths(Vec::new());
                if poller_state.thread_watches.set_orca_working_count(0) {
                    emit_attention_snapshot(&poller_state);
                }
                tokio::time::sleep(std::time::Duration::from_secs(ORCA_POLLER_IDLE_SECS)).await;
                continue;
            }

            match adapters::list_orca_agents().await {
                Ok(agents) => {
                    let mut seen_wt = std::collections::HashSet::new();
                    let wt_paths: Vec<String> = agents
                        .iter()
                        .flat_map(|a| {
                            a.workspace
                                .as_deref()
                                .into_iter()
                                .chain(std::iter::once(adapters::extract_orca_worktree_path(
                                    &a.worktree_id,
                                )))
                        })
                        .map(str::trim)
                        .filter(|s| !s.is_empty() && !s.starts_with("folder:"))
                        .filter(|s| seen_wt.insert(s.to_ascii_lowercase()))
                        .map(str::to_string)
                        .collect();
                    poller_state.thread_watches.set_orca_worktree_paths(wt_paths);
                    let working_count = agents.iter().filter(|a| a.is_working()).count();
                    let count_changed = poller_state
                        .thread_watches
                        .set_orca_working_count(working_count);
                    let pruned = prune_working_orca_items(&poller_state, &agents);
                    if count_changed && pruned == 0 {
                        emit_attention_snapshot(&poller_state);
                    }

                    let mut next_phases = HashMap::with_capacity(agents.len());
                    for agent in &agents {
                        let now_working = agent.is_working();
                        let is_blocked = agent.is_blocked_state();
                        let prev = prev_phases.get(&agent.orca_session_id).copied();
                        let (next_phase, should_notify) =
                            advance_orca_poll_phase(prev, now_working, is_blocked, seeded);
                        next_phases.insert(agent.orca_session_id.clone(), next_phase);

                        if should_notify {
                            let ctx_key = agent.context_key();
                            let (priority, reason, preview) = if is_blocked {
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

                            let thread_key = match agent
                                .terminal_handle
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                Some(handle) => format!("orca:{handle}"),
                                None => format!("orca:agent:{}", agent.orca_session_id),
                            };
                            let display_src = agent
                                .display_subtitle()
                                .map(|s| format!("Orca · {s}"))
                                .unwrap_or_else(|| "Orca".to_string());
                            let observed_title = agent.display_title();
                            let resolve_prefix = orca_agent_auto_resolve_prefix(agent);
                            let is_focused = is_currently_focused_on_context_key(
                                &poller_state,
                                &resolve_prefix,
                            );
                            observe_and_enqueue_agent_turn(
                                &poller_state,
                                AgentTurnAttentionNotice {
                                    thread_key: &thread_key,
                                    context_key: Some(ctx_key),
                                    source_kind: "orca",
                                    display_source: &display_src,
                                    observed_title: &observed_title,
                                    last_user_message: agent.last_user_message.as_deref(),
                                    raw_message: &preview,
                                    reason,
                                    rename_target: crate::work_context::ThreadRenameTarget::Orca(
                                        Box::new(agent.clone()),
                                    ),
                                    session_log_id: &agent.orca_session_id,
                                    is_focused,
                                },
                                |enriched_preview| async move {
                                    let bot_name = if !agent.can_cli_focus()
                                        && agent.kind.eq_ignore_ascii_case("chat")
                                    {
                                        let bot_names = adapters::list_orca_bot_names().await;
                                        adapters::match_orca_bot_name(agent, &bot_names)
                                            .map(str::to_string)
                                    } else {
                                        None
                                    };
                                    build_orca_agent_attention_request(
                                        agent,
                                        priority,
                                        reason,
                                        enriched_preview,
                                        bot_name.as_deref(),
                                    )
                                },
                            )
                            .await;
                        }
                    }

                    prev_phases = next_phases;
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

fn is_terminal_or_editor_host_app(app_name: &str) -> bool {
    matches!(
        canonical_app_family(app_name).as_str(),
        "terminal"
            | "iterm2"
            | "ghostty"
            | "warp"
            | "wezterm"
            | "kitty"
            | "alacritty"
            | "hyper"
            | "vscode"
            | "cursor"
            | "windsurf"
            | "zed"
    )
}

/// Resolves the best visible desktop window `(app_name, pid, window_title_contains)` for a
/// standalone Antigravity, Claude Code, or Codex session.
///
/// Returns `None` when neither a dedicated desktop app nor a matching terminal/editor window is
/// currently visible (e.g. a CLI session hosted inside Orca or a headless background subagent),
/// preventing unfocusable phantom queue items (`could not find a running window for '...'`).
fn resolve_external_agent_focus_target(
    visible_windows: &[shared_types::VisibleWindowSummary],
    session: &adapters::ExternalAgentSession,
) -> Option<(String, Option<u32>, Option<String>)> {
    let hint_lower = session.focus_app_hint.to_ascii_lowercase();
    let workspace = session.workspace_name();
    let ws_lower = workspace.as_deref().map(str::to_ascii_lowercase);

    // 1. Prefer a dedicated app window (Antigravity, Claude, Codex) matching workspace title.
    let mut dedicated_fallback: Option<(String, Option<u32>)> = None;
    for win in visible_windows {
        let app_lower = win.app_name.trim().to_ascii_lowercase();
        if app_lower == hint_lower || app_lower.contains(&hint_lower) {
            if let Some(ref ws) = ws_lower {
                if win.window_title.to_ascii_lowercase().contains(ws) {
                    return Some((win.app_name.clone(), win.pid, workspace));
                }
            }
            if dedicated_fallback.is_none() {
                dedicated_fallback = Some((win.app_name.clone(), win.pid));
            }
        }
    }

    // 2. For CLI sessions (Claude Code, Codex, Antigravity CLI), prefer a visible terminal/editor
    //    window whose title explicitly names the workspace folder.
    if let Some(ref ws) = ws_lower {
        for win in visible_windows {
            if is_terminal_or_editor_host_app(&win.app_name)
                && win.window_title.to_ascii_lowercase().contains(ws)
            {
                return Some((win.app_name.clone(), win.pid, workspace));
            }
        }
    }

    // 3. Terminal/editor window explicitly mentioning the agent keyword (e.g. "claude", "codex",
    //    "antigravity", "agy") — checked before generic dedicated fallback so CLI sessions aren't
    //    misdirected to an unrelated desktop chat window.
    let agent_keywords: &[&str] = match session.kind {
        adapters::ExternalAgentKind::Antigravity => &["antigravity", "agy"],
        adapters::ExternalAgentKind::ClaudeCode => &["claude"],
        adapters::ExternalAgentKind::Codex => &["codex"],
    };
    for win in visible_windows {
        if is_terminal_or_editor_host_app(&win.app_name) {
            let title_lower = win.window_title.to_ascii_lowercase();
            if agent_keywords.iter().any(|kw| title_lower.contains(kw)) {
                return Some((win.app_name.clone(), win.pid, workspace));
            }
        }
    }

    // 4. Dedicated app window fallback (even without workspace title match).
    if let Some((app, pid)) = dedicated_fallback {
        return Some((app, pid, workspace));
    }

    None
}

fn is_currently_focused_on_external_session(
    state: &AppState,
    resolved_app: &str,
    resolved_pid: Option<u32>,
    workspace_hint: Option<&str>,
) -> bool {
    let focused = state.focused_window.read();
    let Some(win) = focused.as_ref() else {
        return false;
    };
    let pid_matches = resolved_pid.is_some() && win.pid == resolved_pid;
    let app_matches = apps_match(&win.app_name, resolved_app);
    if !pid_matches && !app_matches {
        return false;
    }
    if let Some(ws) = workspace_hint.map(str::trim).filter(|s| !s.is_empty()) {
        let ws_lower = ws.to_ascii_lowercase();
        let title_matches = win.window_title.to_ascii_lowercase().contains(&ws_lower);
        let ctx_matches = win
            .context_key
            .as_deref()
            .is_some_and(|k| k.to_ascii_lowercase().contains(&ws_lower));
        // If we are inside a shared terminal/editor host, require the workspace name to match so
        // another tab/window in the same terminal isn't suppressed.
        if is_terminal_or_editor_host_app(&win.app_name) {
            return title_matches || ctx_matches;
        }
    }
    true
}

fn build_external_agent_attention_request_with_target(
    session: &adapters::ExternalAgentSession,
    focus_target: (String, Option<u32>, Option<String>),
    priority: AttentionPriority,
    reason: String,
    preview: String,
) -> PushAttentionItemRequest {
    let (app_name, pid, title_filter) = focus_target;
    let subtitle = session
        .workspace_name()
        .map(|ws| format!("{} · {ws}", session.kind.display_name()))
        .or_else(|| Some(session.kind.display_name().to_string()));

    PushAttentionItemRequest {
        dedupe_key: Some(session.dedup_key()),
        source_id: Some(session.kind.source_id().to_string()),
        source_label: Some(session.kind.display_name().to_string()),
        title: session.title.clone(),
        subtitle,
        reason: Some(reason),
        preview,
        priority,
        focus_target: AttentionFocusTarget::FocusWindow {
            app_name: app_name.clone(),
            pid,
            window_title_contains: title_filter.clone(),
        },
        auto_resolve: Some(AttentionAutoResolve {
            app_name: Some(app_name),
            window_title_contains: title_filter,
            ..Default::default()
        }),
        ttl_secs: Some(3600),
    }
}

#[cfg(test)]
fn build_external_agent_attention_request(
    session: &adapters::ExternalAgentSession,
    visible_windows: &[shared_types::VisibleWindowSummary],
) -> Option<PushAttentionItemRequest> {
    let focus_target = resolve_external_agent_focus_target(visible_windows, session)?;
    let (priority, reason, preview) = session.classify_attention();
    Some(build_external_agent_attention_request_with_target(
        session,
        focus_target,
        priority,
        reason,
        preview,
    ))
}

fn prune_working_external_agent_items_in_queue(
    queue: &mut shared_types::AttentionQueueState,
    sessions: &[adapters::ExternalAgentSession],
) -> usize {
    let working_keys: std::collections::HashSet<String> = sessions
        .iter()
        .filter(|s| s.phase == adapters::ExternalAgentPhase::Working)
        .map(adapters::ExternalAgentSession::dedup_key)
        .collect();
    if working_keys.is_empty() {
        return 0;
    }
    queue.remove_matching_with_action(
        |item| working_keys.contains(&item.dedupe_key),
        "pruned_working",
        Some("Agent resumed working".to_string()),
    )
}

fn prune_working_external_agent_items(
    state: &AppState,
    sessions: &[adapters::ExternalAgentSession],
) -> usize {
    let pruned = {
        let mut guard = state.attention_queue.write();
        prune_working_external_agent_items_in_queue(&mut guard, sessions)
    };
    if pruned > 0 {
        tracing::info!(
            pruned,
            "Pruned stale external-agent attention item(s) whose agent resumed working"
        );
        emit_attention_snapshot(state);
    }
    pruned
}

/// Spawns the lightweight background poller that watches standalone Antigravity, Claude Code,
/// and Codex sessions outside Orca, pruning stale items on resume and enqueuing attention items
/// when a working session finishes or blocks for input while unfocused.
pub(crate) fn spawn_external_agent_poller(state: AppState) {
    let poller_state = state.clone();
    let task = tauri::async_runtime::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_secs(3)).await;
        let mut prev_phases: HashMap<String, adapters::ExternalAgentPhase> = HashMap::new();
        let mut seeded = false;

        loop {
            let orca_wts = poller_state.thread_watches.orca_worktree_paths();
            let sessions = adapters::list_external_agent_sessions(&orca_wts).await;
            let working_count = sessions
                .iter()
                .filter(|s| s.phase == adapters::ExternalAgentPhase::Working)
                .count();
            let count_changed = poller_state
                .thread_watches
                .set_external_working_count(working_count);
            let pruned = prune_working_external_agent_items(&poller_state, &sessions);
            if count_changed && pruned == 0 {
                emit_attention_snapshot(&poller_state);
            }

            let visible_windows = poller_state
                .computer_activity
                .read()
                .visible_windows
                .clone();

            let mut next_phases = HashMap::with_capacity(sessions.len());
            for session in &sessions {
                let prev = prev_phases.get(&session.session_id).copied();
                let (next_phase, should_notify) = adapters::advance_external_agent_phase(
                    prev,
                    session.phase,
                    session.last_turn_aborted,
                    seeded,
                );
                next_phases.insert(session.session_id.clone(), next_phase);

                if should_notify {
                    let Some((resolved_app, resolved_pid, title_filter)) =
                        resolve_external_agent_focus_target(&visible_windows, session)
                    else {
                        tracing::debug!(
                            session_id = %session.session_id,
                            app_hint = %session.focus_app_hint,
                            "External agent has no matching visible desktop window; skipping unfocusable attention item"
                        );
                        continue;
                    };
                    let (ext_priority, ext_reason, ext_preview) = session.classify_attention();
                    let display_src = session
                        .workspace_name()
                        .map(|ws| format!("{} · {ws}", session.kind.display_name()))
                        .unwrap_or_else(|| session.kind.display_name().to_string());
                    let rename_target = if session.kind == adapters::ExternalAgentKind::Antigravity {
                        adapters::extract_antigravity_conversation_id(&session.session_id)
                            .map(|cid| crate::work_context::ThreadRenameTarget::Antigravity {
                                conversation_id: cid.to_string(),
                            })
                            .unwrap_or(crate::work_context::ThreadRenameTarget::None)
                    } else {
                        crate::work_context::ThreadRenameTarget::None
                    };
                    let raw_msg = session
                        .last_assistant_message
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or(&ext_preview);
                    let dedup_key = session.dedup_key();
                    let is_focused = is_currently_focused_on_external_session(
                        &poller_state,
                        &resolved_app,
                        resolved_pid,
                        title_filter.as_deref(),
                    );
                    observe_and_enqueue_agent_turn(
                        &poller_state,
                        AgentTurnAttentionNotice {
                            thread_key: &dedup_key,
                            context_key: None,
                            source_kind: session.kind.source_id(),
                            display_source: &display_src,
                            observed_title: &session.title,
                            last_user_message: session.last_user_message.as_deref(),
                            raw_message: raw_msg,
                            reason: &ext_reason,
                            rename_target,
                            session_log_id: &session.session_id,
                            is_focused,
                        },
                        |enriched_preview| {
                            let req = build_external_agent_attention_request_with_target(
                                session,
                                (resolved_app, resolved_pid, title_filter),
                                ext_priority,
                                ext_reason.clone(),
                                enriched_preview,
                            );
                            async move { req }
                        },
                    )
                    .await;
                }
            }

            prev_phases = next_phases;
            seeded = true;

            let sleep_secs = if working_count > 0 {
                EXTERNAL_AGENT_POLLER_ACTIVE_SECS
            } else {
                EXTERNAL_AGENT_POLLER_IDLE_SECS
            };
            tokio::time::sleep(std::time::Duration::from_secs(sleep_secs)).await;
        }
    });

    state.thread_watches.set_external_poller_task(task);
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

/// Returns `true` only when `current_win` is still on the **same surface** (app + pane/window/URL)
/// where the dictation was submitted. Prevents Auto-next from yanking the user away after they
/// already manually clicked into another Orca pane, sibling IDE window, or browser tab.
fn is_still_on_submitted_surface(
    current_win: &ActiveWindowInfo,
    submitted_win: &ActiveWindowInfo,
) -> bool {
    if !is_still_in_same_app(current_win, submitted_win) {
        return false;
    }

    let sub_ctx = submitted_win
        .context_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let cur_ctx = current_win
        .context_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    if let (Some(sub), Some(cur)) = (sub_ctx, cur_ctx) {
        // Allow worktree-only vs worktree|pane prefix lag on the same surface while rejecting
        // distinct panes (`...|pane:A` vs `...|pane:B`) or distinct worktrees.
        return cur == sub || cur.starts_with(&sub) || sub.starts_with(&cur);
    }

    if let (Some(sub_pid), Some(cur_pid)) = (submitted_win.pid, current_win.pid) {
        if sub_pid != cur_pid {
            return false;
        }
    }
    if is_browser_app(&submitted_win.app_name) {
        if let (Some(sub_url), Some(cur_url)) = (
            submitted_win
                .url
                .as_deref()
                .map(normalize_url_for_compare)
                .filter(|s| !s.is_empty()),
            current_win
                .url
                .as_deref()
                .map(normalize_url_for_compare)
                .filter(|s| !s.is_empty()),
        ) {
            if sub_url != cur_url {
                return false;
            }
        }
    }
    let sub_title = submitted_win.window_title.trim();
    let cur_title = current_win.window_title.trim();
    if !sub_title.is_empty() && !cur_title.is_empty() && !sub_title.eq_ignore_ascii_case(cur_title)
    {
        return false;
    }
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AutoNextAbortReason {
    Disabled,
    SupersededByNewerSubmit,
    StaleDelayExceeded,
    VoiceSessionChanged,
    UserSpeakingOrDictating,
    FocusMovedOffSubmittedSurface,
}

impl AutoNextAbortReason {
    fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::SupersededByNewerSubmit => "superseded_by_newer_submit",
            Self::StaleDelayExceeded => "stale_delay_exceeded",
            Self::VoiceSessionChanged => "voice_session_changed",
            Self::UserSpeakingOrDictating => "user_speaking_or_dictating",
            Self::FocusMovedOffSubmittedSurface => "focus_moved_off_submitted_surface",
        }
    }
}

fn normalized_window_surface_key(win: &ActiveWindowInfo) -> String {
    win.context_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| {
            format!(
                "{}::{}",
                win.app_name.trim().to_ascii_lowercase(),
                win.window_title.trim().to_ascii_lowercase()
            )
        })
}

#[allow(clippy::too_many_arguments)]
fn spawn_dev_auto_next_event(
    state: &AppState,
    outcome: &'static str,
    episode_id: Option<String>,
    app_name: String,
    from_context: Option<String>,
    to_item_id: Option<String>,
    to_title: Option<String>,
    prune_ms: Option<u64>,
    elapsed_ms: Option<u64>,
    abort_reason: Option<String>,
) {
    let cfg = state.settings.read().dev_recorder.clone();
    if !effective_dev_recorder_enabled(&cfg) || state.audio.is_dev_ring_privacy_paused() {
        return;
    }
    tauri::async_runtime::spawn_blocking(move || {
        if let Err(err) = record_dev_auto_next_event(
            &dev_recorder_dir(),
            DevAutoNextEventInput {
                outcome,
                episode_id: episode_id.as_deref(),
                app: &app_name,
                from_context: from_context.as_deref(),
                to_item_id: to_item_id.as_deref(),
                to_title: to_title.as_deref(),
                prune_ms,
                elapsed_ms: elapsed_ms.unwrap_or(0),
                abort_reason: abort_reason.as_deref(),
            },
        ) {
            tracing::debug!(%err, outcome, "failed to record dev auto_next telemetry");
        }
    });
}

/// Observes a non-redacted focus change and records an `undo_jump` friction event if the user
/// quickly returned to the surface Auto-next just jumped them away from.
pub(crate) fn check_undo_auto_next_jump(state: &AppState, current_win: &ActiveWindowInfo) {
    let current_key = normalized_window_surface_key(current_win);
    if let Some((mark, return_elapsed_ms)) = state
        .thread_watches
        .observe_focus_for_undo_jump(&current_key, Instant::now())
    {
        tracing::info!(
            app = %mark.app_name,
            to_title = %mark.to_title,
            return_elapsed_ms,
            "Auto-next jump undone by user returning to prior context"
        );
        spawn_dev_auto_next_event(
            state,
            "undo_jump",
            mark.episode_id,
            mark.app_name,
            mark.from_context_label,
            mark.to_item_id,
            Some(mark.to_title),
            None,
            Some(return_elapsed_ms),
            None,
        );
    }
}

struct AutoNextPreconditionInput<'a> {
    enabled_for_window: bool,
    expected_gen: u64,
    current_gen: u64,
    elapsed_ms: u64,
    expected_voice_gen: u64,
    current_voice_gen: u64,
    user_speaking_or_dictating: bool,
    current_win: Option<&'a ActiveWindowInfo>,
    submitted_win: &'a ActiveWindowInfo,
}

fn evaluate_auto_next_preconditions(
    input: &AutoNextPreconditionInput<'_>,
) -> Result<(), AutoNextAbortReason> {
    if !input.enabled_for_window {
        return Err(AutoNextAbortReason::Disabled);
    }
    if input.current_gen != input.expected_gen {
        return Err(AutoNextAbortReason::SupersededByNewerSubmit);
    }
    if input.elapsed_ms > FLOW_AUTO_ADVANCE_MAX_AGE_MS {
        return Err(AutoNextAbortReason::StaleDelayExceeded);
    }
    if input.current_voice_gen != input.expected_voice_gen {
        return Err(AutoNextAbortReason::VoiceSessionChanged);
    }
    if input.user_speaking_or_dictating {
        return Err(AutoNextAbortReason::UserSpeakingOrDictating);
    }
    let still_on_surface = input
        .current_win
        .is_some_and(|cur| is_still_on_submitted_surface(cur, input.submitted_win));
    if !still_on_surface {
        return Err(AutoNextAbortReason::FocusMovedOffSubmittedSurface);
    }
    Ok(())
}

fn is_user_actively_speaking_or_dictating(state: &AppState) -> bool {
    let (_, active_vad_samples) = state.audio.vad_progress();
    if active_vad_samples > 0 {
        return true;
    }
    let guard = state.live_dictation.lock();
    if let Some(session) = guard.as_ref() {
        let still_running = !session.stop_flag.load(Ordering::Relaxed);
        if still_running {
            if session.auto_armed {
                return true;
            }
            if session.user_touched_after_inject.load(Ordering::Relaxed)
                || !session.typed_text.lock().trim().is_empty()
            {
                return true;
            }
        }
    }
    false
}

fn check_auto_next_preconditions(
    state: &AppState,
    submitted_win: &ActiveWindowInfo,
    expected_gen: u64,
    expected_voice_gen: u64,
    scheduled_at: Instant,
) -> Result<(), AutoNextAbortReason> {
    let current_win = state.focused_window.read().clone();
    evaluate_auto_next_preconditions(&AutoNextPreconditionInput {
        enabled_for_window: is_auto_next_enabled_for_window(state, submitted_win),
        expected_gen,
        current_gen: state.thread_watches.flow_auto_advance_gen(),
        elapsed_ms: scheduled_at.elapsed().as_millis() as u64,
        expected_voice_gen,
        current_voice_gen: state.voice_session_gen.load(Ordering::SeqCst),
        user_speaking_or_dictating: is_user_actively_speaking_or_dictating(state),
        current_win: current_win.as_ref(),
        submitted_win,
    })
}

/// Eligibility gate for automatic within-app Auto-next, honoring the user's configured
/// [`AttentionAutoNextMode`]:
/// - `Blocked` & `Urgent`: always eligible (approvals, blocking questions, actionable next-step
///   follow-up proposals, and errors).
/// - `Ready`:
///   - `AttentionAutoNextMode::AllWaiting`: eligible (after any higher-priority `Blocked`/`Urgent`
///     items because the queue is priority-sorted).
///   - `AttentionAutoNextMode::NeedsInput` (default): only eligible for external/unclassified items
///     whose untruncated preview asks a blocking question or actionable follow-up; already-classified
///     concluded Orca turns remain in the Queue for manual review (`⌥N` / click).
/// - `Info`: never auto-advanced in either mode.
fn is_item_eligible_for_auto_next(item: &AttentionItem, mode: AttentionAutoNextMode) -> bool {
    match item.priority {
        AttentionPriority::Blocked | AttentionPriority::Urgent => true,
        AttentionPriority::Ready => match mode {
            AttentionAutoNextMode::AllWaiting => true,
            AttentionAutoNextMode::NeedsInput => {
                if item.source_id.eq_ignore_ascii_case("orca")
                    || item.reason.eq_ignore_ascii_case("Finished turn")
                {
                    return false;
                }
                let preview = item.preview.trim();
                if preview.is_empty() || preview.ends_with('…') {
                    return false;
                }
                adapters::text_asks_blocking_question(preview)
            }
        },
        AttentionPriority::Info => false,
    }
}

/// Selects the highest-priority focusable queue item belonging strictly to the **same app** as
/// `submitted_win` (never jumping across different apps) that passes the configured Auto-next
/// eligibility policy (`mode`), skipping the thread/window/URL just submitted to.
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
    mode: AttentionAutoNextMode,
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
        if !is_item_eligible_for_auto_next(item, mode) {
            return false;
        }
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
                    if !is_orca_payload_cli_focusable(payload) {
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

fn is_orca_payload_cli_focusable(payload: &serde_json::Value) -> bool {
    if let Some(explicit) = payload.get("canCliFocus").and_then(|v| v.as_bool()) {
        return explicit;
    }
    let has_handle = payload
        .get("handle")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.trim().is_empty());
    let has_bot_chat = payload
        .get("botName")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.trim().is_empty())
        && payload
            .get("orcaSessionId")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.trim().is_empty());
    let has_git_worktree = payload
        .get("worktreeId")
        .and_then(|v| v.as_str())
        .is_some_and(|s| {
            let t = s.trim();
            !t.is_empty() && !t.to_ascii_lowercase().starts_with("folder:")
        });
    has_handle || has_bot_chat || has_git_worktree
}

/// Selects the highest-priority focusable queue item (any source: Orca, Slack/URL, app window)
/// for manual "Next in Queue" (`⌥N`), skipping unfocusable Orca folder chats and preferring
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
            } if adapter_id.eq_ignore_ascii_case("orca") => {
                is_orca_payload_cli_focusable(payload)
            }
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
/// (triggered via global `⌥N` / `Alt+N` hotkey or the HUD Next button).
pub(crate) async fn focus_next_attention_item_impl(
    state: &AppState,
) -> Result<Option<AttentionItem>, String> {
    state.thread_watches.bump_flow_auto_advance_gen();
    prune_stale_working_orca_items_live(state).await;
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
/// is still idle on that exact surface (not speaking, not dictating, not already switched away,
/// and not delayed past the freshness deadline), and automatically jump to the next queued
/// thread/window/tab belonging strictly to that same app.
pub(crate) fn maybe_auto_advance_within_app_after_submit(
    state: AppState,
    submitted_win: ActiveWindowInfo,
    episode_id: Option<String>,
) {
    if !is_auto_next_enabled_for_window(&state, &submitted_win) {
        return;
    }
    let expected_gen = state.thread_watches.bump_flow_auto_advance_gen();
    let expected_voice_gen = state.voice_session_gen.load(Ordering::SeqCst);
    let scheduled_at = Instant::now();
    let from_context_label = Some(format_window_context_display(&submitted_win));

    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(FLOW_AUTO_ADVANCE_DELAY_MS)).await;
        if let Err(reason) = check_auto_next_preconditions(
            &state,
            &submitted_win,
            expected_gen,
            expected_voice_gen,
            scheduled_at,
        ) {
            let elapsed_ms = scheduled_at.elapsed().as_millis() as u64;
            tracing::debug!(
                ?reason,
                app = %submitted_win.app_name,
                elapsed_ms,
                "Auto-next aborted before prune"
            );
            spawn_dev_auto_next_event(
                &state,
                "aborted",
                episode_id.clone(),
                submitted_win.app_name.clone(),
                from_context_label.clone(),
                None,
                None,
                None,
                Some(elapsed_ms),
                Some(reason.as_str().to_string()),
            );
            return;
        }
        let prune_ms = if adapters::orca::is_orca_app(&submitted_win) {
            let prune_started = Instant::now();
            let _ = tokio::time::timeout(
                std::time::Duration::from_millis(FLOW_AUTO_ADVANCE_PRUNE_TIMEOUT_MS),
                prune_stale_working_orca_items_live(&state),
            )
            .await;
            Some(prune_started.elapsed().as_millis() as u64)
        } else {
            None
        };
        // Re-verify EVERY precondition right before focusing so a slow subprocess or speech
        // starting during the prune window can NEVER yank focus mid-talk.
        if let Err(reason) = check_auto_next_preconditions(
            &state,
            &submitted_win,
            expected_gen,
            expected_voice_gen,
            scheduled_at,
        ) {
            let elapsed_ms = scheduled_at.elapsed().as_millis() as u64;
            tracing::info!(
                ?reason,
                app = %submitted_win.app_name,
                prune_ms = prune_ms.unwrap_or(0),
                elapsed_ms,
                "Auto-next aborted right before focus jump"
            );
            spawn_dev_auto_next_event(
                &state,
                "aborted",
                episode_id.clone(),
                submitted_win.app_name.clone(),
                from_context_label.clone(),
                None,
                None,
                prune_ms,
                Some(elapsed_ms),
                Some(reason.as_str().to_string()),
            );
            return;
        }
        let snapshot = current_snapshot(&state);
        let auto_next_mode = snapshot.flow_auto_advance_mode;
        let Some(next) =
            select_next_same_app_flow_item(&snapshot.items, &submitted_win, auto_next_mode)
                .cloned()
        else {
            if !snapshot.items.is_empty() {
                let elapsed_ms = scheduled_at.elapsed().as_millis() as u64;
                let has_ready_same_app = auto_next_mode == AttentionAutoNextMode::NeedsInput
                    && select_next_same_app_flow_item(
                        &snapshot.items,
                        &submitted_win,
                        AttentionAutoNextMode::AllWaiting,
                    )
                    .is_some();
                let skip_reason = if has_ready_same_app {
                    format!(
                        "needs_input_only_ready_waiting:queued={}",
                        snapshot.items.len()
                    )
                } else {
                    format!("no_eligible_same_app_item:queued={}", snapshot.items.len())
                };
                tracing::debug!(
                    skip_reason = %skip_reason,
                    app = %submitted_win.app_name,
                    mode = ?auto_next_mode,
                    queued = snapshot.items.len(),
                    elapsed_ms,
                    "Auto-next skipped: no eligible same-app candidate"
                );
                spawn_dev_auto_next_event(
                    &state,
                    "skipped",
                    episode_id,
                    submitted_win.app_name.clone(),
                    from_context_label,
                    None,
                    None,
                    prune_ms,
                    Some(elapsed_ms),
                    Some(skip_reason),
                );
            }
            return;
        };
        match focus_attention_item_with_trigger(
            &state,
            &next.id,
            "auto_next",
            episode_id.clone(),
            Some(&submitted_win),
        )
        .await
        {
            Ok(true) => {
                let elapsed_ms = scheduled_at.elapsed().as_millis() as u64;
                tracing::info!(
                    item_id = %next.id,
                    title = %next.title,
                    app = %submitted_win.app_name,
                    prune_ms = prune_ms.unwrap_or(0),
                    elapsed_ms,
                    "Auto-next advanced within app to next queued thread"
                );
                spawn_dev_auto_next_event(
                    &state,
                    "jumped",
                    episode_id,
                    submitted_win.app_name.clone(),
                    from_context_label,
                    Some(next.id.clone()),
                    Some(next.title.clone()),
                    prune_ms,
                    Some(elapsed_ms),
                    None,
                );
                emit_attention_snapshot_with_auto_advance(&state, Some(next.title), true, None);
            }
            Ok(false) => {}
            Err(err) => {
                let elapsed_ms = scheduled_at.elapsed().as_millis() as u64;
                tracing::debug!(
                    %err,
                    item_id = %next.id,
                    app = %submitted_win.app_name,
                    "Auto-next skipped after focus error"
                );
                spawn_dev_auto_next_event(
                    &state,
                    "aborted",
                    episode_id,
                    submitted_win.app_name.clone(),
                    from_context_label,
                    Some(next.id.clone()),
                    Some(next.title.clone()),
                    prune_ms,
                    Some(elapsed_ms),
                    Some(format!("focus_error:{err}")),
                );
            }
        }
    });
}

/// Arms an asynchronous background watcher for a specific Orca terminal handle.
pub(crate) fn spawn_watch_orca_terminal(state: AppState, info: adapters::OrcaTerminalInfo) {
    let handle = info.handle.clone();
    let context_key = info.context_key();
    let watch_id = state.thread_watches.allocate_watch_id();
    let (registered_tx, registered_rx) = tokio::sync::oneshot::channel::<()>();
    let watch_state = state.clone();
    let watch_handle = handle.clone();
    let watch_context_key = context_key.clone();

    let task = tauri::async_runtime::spawn(async move {
        // Ensure `register_with_id` completes before this task can ever exit and run `remove_if_id`.
        let _ = registered_rx.await;
        tracing::info!(
            handle = %watch_handle,
            worktree = %info.display_worktree(),
            "armed Orca thread watcher"
        );
        let mut slices = 0usize;
        loop {
            match adapters::wait_for_orca_terminal_idle(&watch_handle, WATCH_WAIT_SLICE_MS).await {
                adapters::OrcaWaitOutcome::Idle => {
                    // Guard against momentary TUI idle gaps while Orca still reports this terminal's
                    // agent as actively working (e.g. background task / queued prompt).
                    let still_working = adapters::list_orca_agents().await.ok().is_some_and(|agents| {
                        agents.iter().any(|a| {
                            a.is_working()
                                && !a.is_blocked_state()
                                && a.terminal_handle
                                    .as_deref()
                                    .map(str::trim)
                                    .is_some_and(|h| h.eq_ignore_ascii_case(&watch_handle))
                        })
                    });
                    if still_working {
                        slices += 1;
                        if slices >= MAX_WATCH_SLICES {
                            break;
                        }
                        tokio::time::sleep(std::time::Duration::from_secs(ORCA_POLLER_ACTIVE_SECS))
                            .await;
                        continue;
                    }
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
        if watch_state
            .thread_watches
            .remove_if_id(&watch_handle, watch_id)
        {
            emit_attention_snapshot(&watch_state);
        }
    });

    state
        .thread_watches
        .register_with_id(watch_id, handle, context_key, task);
    let _ = registered_tx.send(());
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
    // Use `tauri_plugin_opener::open_url` (which delegates to `open` on macOS, `xdg-open` on
    // Linux, and Win32 `ShellExecuteW` on Windows — never invoking `cmd.exe /C`).
    tauri_plugin_opener::open_url(url.trim(), None::<&str>)
        .map_err(|e| format!("failed to launch URL: {e}"))?;
    Ok(true)
}

/// Jumps directly to an attention item's target (Orca pane, app window, or safe URL/deep link)
/// and resolves the item from the queue once focus succeeds.
pub(crate) async fn focus_attention_item_impl(
    state: &AppState,
    id: &str,
) -> Result<bool, String> {
    focus_attention_item_with_trigger(state, id, "attention_jump", None, None).await
}

async fn focus_attention_item_with_trigger(
    state: &AppState,
    id: &str,
    trigger: &'static str,
    episode_id: Option<String>,
    from_win: Option<&ActiveWindowInfo>,
) -> Result<bool, String> {
    let item = state
        .attention_queue
        .read()
        .get(id)
        .ok_or_else(|| format!("attention item not found: {id}"))?;

    let fallback_win = if from_win.is_none() {
        state.focused_window.read().clone()
    } else {
        None
    };
    let origin = from_win.or(fallback_win.as_ref());
    state.thread_watches.record_programmatic_focus(
        trigger,
        episode_id.clone(),
        origin
            .map(|w| w.app_name.clone())
            .unwrap_or_else(|| item.source_label.clone()),
        origin.map(normalized_window_surface_key),
        origin.map(format_window_context_display),
        Some(item.id.clone()),
        item.title.clone(),
    );

    let focus_result: Result<bool, String> = async {
        match item.focus_target {
            AttentionFocusTarget::OpenUrl { url } => {
                tokio::task::spawn_blocking(move || open_safe_url_os(&url))
                    .await
                    .map_err(|e| format!("open URL task error: {e}"))?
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
                .map_err(|e| format!("window activation task error: {e}"))
            }
            AttentionFocusTarget::AdapterTarget {
                adapter_id,
                payload,
            } => {
                if adapter_id.eq_ignore_ascii_case("orca") {
                    let plan = resolve_orca_focus_plan(&payload)?;
                    let (switched, unfocusable_hint) = match plan {
                        OrcaFocusPlan::SwitchTerminal(handle) => (
                            adapters::switch_to_orca_terminal(&handle)
                                .await
                                .map_err(|e| format!("Orca switch failed: {e}"))?,
                            None,
                        ),
                        OrcaFocusPlan::FocusBotChat {
                            session_id,
                            bot_name,
                        } => {
                            let ok = adapters::focus_orca_bot_chat(&session_id, &bot_name)
                                .await
                                .map_err(|e| format!("Orca bot chat focus failed: {e}"))?;
                            (
                                ok,
                                (!ok).then(|| {
                                    format!(
                                        "Brought Orca forward — couldn't open bot chat '{}' directly; select it in Orca's sidebar.",
                                        item.title
                                    )
                                }),
                            )
                        }
                        OrcaFocusPlan::ActivateWorktree(wt_id) => (
                            adapters::activate_orca_worktree(&wt_id)
                                .await
                                .map_err(|e| format!("Orca worktree activate failed: {e}"))?,
                            None,
                        ),
                        OrcaFocusPlan::BringOrcaForwardOnly => {
                            // Best-effort fallback for already-queued or unindexed Orca bot chats:
                            // try `orca bot chats open` with `workspace` or item title first.
                            let is_chat = payload
                                .get("kind")
                                .and_then(|v| v.as_str())
                                .is_some_and(|k| k.eq_ignore_ascii_case("chat"));
                            let session_id = payload
                                .get("orcaSessionId")
                                .and_then(|v| v.as_str())
                                .map(str::trim)
                                .filter(|s| !s.is_empty());
                            let candidate_bot = payload
                                .get("workspace")
                                .and_then(|v| v.as_str())
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .or_else(|| {
                                    let t = item.title.trim();
                                    (!t.is_empty()).then_some(t)
                                });
                            let focused_bot = if is_chat {
                                if let (Some(sid), Some(bot)) = (session_id, candidate_bot) {
                                    adapters::focus_orca_bot_chat(sid, bot)
                                        .await
                                        .unwrap_or(false)
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            (
                                focused_bot,
                                (!focused_bot).then(|| {
                                    format!(
                                        "Brought Orca forward — select '{}' in Orca's sidebar (Orca CLI can't focus non-bot folder chats directly).",
                                        item.title
                                    )
                                }),
                            )
                        }
                    };
                    if let Some(orca_pid) = find_matching_window_pid(state, "Orca", None) {
                        let _ = tokio::task::spawn_blocking(move || {
                            activate_app_by_pid(Some(orca_pid))
                        })
                        .await;
                    }
                    if !switched && trigger != "auto_next" {
                        if let Some(hint) = unfocusable_hint {
                            return Err(hint);
                        }
                    }
                    Ok(switched)
                } else {
                    Err(format!(
                        "unsupported adapter focus target: '{adapter_id}'"
                    ))
                }
            }
        }
    }
    .await;

    let focused = match focus_result {
        Ok(true) => true,
        Ok(false) => {
            state.thread_watches.clear_programmatic_focus_if_unconsumed();
            false
        }
        Err(err) => {
            state.thread_watches.clear_programmatic_focus_if_unconsumed();
            return Err(err);
        }
    };

    if focused {
        let action = if trigger == "auto_next" {
            "jumped_auto_next"
        } else {
            "jumped_manual"
        };
        dismiss_item_with_action(state, &item.id, action, episode_id);
        crate::work_context::show_reentry_card_for_attention_jump(state, &item.dedupe_key);
    }
    Ok(focused)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OrcaFocusPlan {
    SwitchTerminal(String),
    FocusBotChat {
        session_id: String,
        bot_name: String,
    },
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
    if let (Some(bot_name), Some(session_id)) = (
        payload
            .get("botName")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty()),
        payload
            .get("orcaSessionId")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty()),
    ) {
        return Ok(OrcaFocusPlan::FocusBotChat {
            session_id: session_id.to_string(),
            bot_name: bot_name.to_string(),
        });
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
            let req =
                build_orca_agent_attention_request(&session, priority, "Done", "ok".into(), None);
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
                last_user_message: None,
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
                last_user_message: None,
                updated_at: None,
            },
            AttentionPriority::Blocked,
        );
        let next_concluded_chat = make_item(
            adapters::OrcaAgentSession {
                orca_session_id: "sess-concluded".into(),
                kind: "chat".into(),
                agent: "claude".into(),
                state: "idle".into(),
                worktree_id: "repo::/tmp/concluded-wt".into(),
                workspace: Some("concluded-wt".into()),
                repo: Some("hud".into()),
                pane_key: None,
                terminal_handle: None,
                title: Some("Concluded chat".into()),
                last_assistant_message: Some("All tests green. Want me to push?".into()),
                last_user_message: None,
                updated_at: None,
            },
            AttentionPriority::Ready,
        );
        let next_question_chat = make_item(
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
                last_assistant_message: Some(
                    "Which cache eviction policy do you prefer: LRU or TTL?".into(),
                ),
                last_user_message: None,
                updated_at: None,
            },
            AttentionPriority::Blocked,
        );

        let items = vec![
            folder_chat,
            same_thread,
            next_concluded_chat.clone(),
            next_question_chat,
        ];
        let orca_win = ActiveWindowInfo {
            app_name: "Orca".to_string(),
            context_key: Some("orca:repo::/tmp/current|pane:tab-1:leaf-1".to_string()),
            ..Default::default()
        };
        // NeedsInput Auto-next skips the concluded Ready chat and picks the Blocked question chat
        let picked = select_next_same_app_flow_item(
            &items,
            &orca_win,
            AttentionAutoNextMode::NeedsInput,
        )
        .expect("should pick next focusable actionable Orca item");
        assert_eq!(picked.title, "Next chat");

        // In a priority-sorted queue (Blocked ahead of Ready), AllWaiting still picks Blocked first
        let mut sorted_items = items.clone();
        sorted_items.sort_by_key(|item| item.priority);
        let picked_all_priority = select_next_same_app_flow_item(
            &sorted_items,
            &orca_win,
            AttentionAutoNextMode::AllWaiting,
        )
        .expect("AllWaiting should pick the highest-priority focusable Orca item");
        assert_eq!(picked_all_priority.title, "Next chat");

        // When only a concluded Ready Orca thread exists, NeedsInput stays put while AllWaiting
        // advances directly to it and manual Next in Queue (`⌥N`) still lets the user jump.
        let concluded_only = vec![next_concluded_chat];
        assert!(select_next_same_app_flow_item(
            &concluded_only,
            &orca_win,
            AttentionAutoNextMode::NeedsInput,
        )
        .is_none());
        let picked_ready_all = select_next_same_app_flow_item(
            &concluded_only,
            &orca_win,
            AttentionAutoNextMode::AllWaiting,
        )
        .expect("AllWaiting should advance to focusable Ready Orca items");
        assert_eq!(picked_ready_all.title, "Concluded chat");
        let manual_next = select_next_focusable_attention_item(
            &concluded_only,
            Some("orca:repo::/tmp/current|pane:tab-1:leaf-1"),
        )
        .expect("manual Next should still reach concluded Ready items");
        assert_eq!(manual_next.title, "Concluded chat");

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

        let sibling_agy_concluded = sanitize_attention_request(
            PushAttentionItemRequest {
                dedupe_key: Some("agy:concluded-service".into()),
                source_id: Some("antigravity".into()),
                source_label: Some("Antigravity".into()),
                priority: AttentionPriority::Ready,
                reason: Some("Finished turn".into()),
                title: "concluded-service".into(),
                subtitle: None,
                preview: "Migration ready. All tests passed.".into(),
                focus_target: AttentionFocusTarget::FocusWindow {
                    app_name: "Antigravity".into(),
                    pid: None,
                    window_title_contains: Some("concluded-service".into()),
                },
                auto_resolve: Some(AttentionAutoResolve {
                    context_key_prefix: None,
                    url_prefix: None,
                    app_name: Some("Antigravity".into()),
                    window_title_contains: Some("concluded-service".into()),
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
                reason: Some("Needs input".into()),
                title: "billing-service".into(),
                subtitle: None,
                preview: "Should we backfill existing invoices or only new ones?".into(),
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
            sibling_agy_concluded,
            sibling_agy_window,
        ];

        // Submitting in Antigravity ("computer-hud") must skip Orca, Cursor, "computer-hud",
        // AND the concluded sibling ("concluded-service"), advancing strictly to the sibling
        // Antigravity window asking a blocking question ("billing-service").
        let submitted_agy = ActiveWindowInfo {
            app_name: "Antigravity".into(),
            window_title: "computer-hud — Antigravity".into(),
            pid: Some(4200),
            ..Default::default()
        };
        let picked_agy = select_next_same_app_flow_item(
            &items,
            &submitted_agy,
            AttentionAutoNextMode::NeedsInput,
        )
        .expect("should pick sibling Antigravity window asking a question");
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
                preview: "Which tone do you prefer for the launch email: crisp or narrative?".into(),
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
        let picked_claude = select_next_same_app_flow_item(
            &web_items,
            &submitted_chrome,
            AttentionAutoNextMode::NeedsInput,
        )
        .expect("should pick sibling claude.ai tab");
        assert_eq!(picked_claude.title, "Second Claude chat");
    }

    #[test]
    fn resolve_orca_focus_plan_handles_bot_chats_worktrees_terminals_and_folder_fallback() {
        let bot_chat = serde_json::json!({
            "kind": "chat",
            "handle": null,
            "orcaSessionId": "sess-bot-1",
            "worktreeId": "folder:test-bot-workspace",
            "workspace": "PR Reviewer",
            "botName": "PR Reviewer",
            "canCliFocus": true,
        });
        assert_eq!(
            resolve_orca_focus_plan(&bot_chat),
            Ok(OrcaFocusPlan::FocusBotChat {
                session_id: "sess-bot-1".to_string(),
                bot_name: "PR Reviewer".to_string(),
            })
        );
        assert!(is_orca_payload_cli_focusable(&bot_chat));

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
        assert!(!is_orca_payload_cli_focusable(&folder_chat));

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
    fn orca_structured_chat_auto_resolves_on_worktree_focus_while_terminals_stay_pane_scoped() {
        let bot_chat_session = adapters::OrcaAgentSession {
            orca_session_id: "sess-chat-42".into(),
            kind: "chat".into(),
            agent: "claude".into(),
            state: "done".into(),
            worktree_id: "folder:test-bot-workspace".into(),
            workspace: Some("PR Reviewer".into()),
            repo: None,
            pane_key: Some("structured-agent-session-sess-chat-42:leaf-9".into()),
            terminal_handle: None,
            title: Some("PR Reviewer".into()),
            last_assistant_message: Some("Review complete.".into()),
            last_user_message: None,
            updated_at: None,
        };
        let req = build_orca_agent_attention_request(
            &bot_chat_session,
            AttentionPriority::Ready,
            "Finished turn",
            "Review complete.".into(),
            Some("PR Reviewer"),
        );
        // Observable worktree-level prefix matches `OrcaContextEnricher` output (`orca:folder:...`).
        assert_eq!(
            req.auto_resolve
                .as_ref()
                .and_then(|r| r.context_key_prefix.as_deref()),
            Some("orca:folder:test-bot-workspace")
        );
        let now = Utc::now();
        let saved = sanitize_attention_request(req, now).unwrap();
        let mut queue = shared_types::AttentionQueueState::new();
        queue.upsert(saved, now);

        // Visiting a different workspace does NOT auto-resolve.
        let other_win = ActiveWindowInfo {
            app_name: "Orca".into(),
            context_key: Some("orca:folder:other-workspace".into()),
            ..Default::default()
        };
        assert_eq!(queue.auto_resolve_for_window(&other_win, now), 0);

        // Visiting the bot chat's workspace (no `pane:structured-agent-session-...`) DOES auto-resolve.
        let chat_win = ActiveWindowInfo {
            app_name: "Orca".into(),
            context_key: Some("orca:folder:test-bot-workspace".into()),
            ..Default::default()
        };
        assert_eq!(queue.auto_resolve_for_window(&chat_win, now), 1);

        // Negative guard: terminal sessions keep exact pane-level prefix so sibling panes stay isolated.
        let term_session = adapters::OrcaAgentSession {
            orca_session_id: "sess-term-1".into(),
            kind: "terminal".into(),
            agent: "codex".into(),
            state: "done".into(),
            worktree_id: "repo::/tmp/acme".into(),
            workspace: Some("main".into()),
            repo: Some("acme".into()),
            pane_key: Some("tab-1:leaf-a".into()),
            terminal_handle: Some("term_a".into()),
            title: Some("Terminal A".into()),
            last_assistant_message: None,
            last_user_message: None,
            updated_at: None,
        };
        let term_req = build_orca_agent_attention_request(
            &term_session,
            AttentionPriority::Ready,
            "Finished turn",
            "Done".into(),
            None,
        );
        assert_eq!(
            term_req
                .auto_resolve
                .as_ref()
                .and_then(|r| r.context_key_prefix.as_deref()),
            Some("orca:repo::/tmp/acme|pane:tab-1:leaf-a")
        );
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

    #[test]
    fn prune_working_orca_items_clears_resumed_agents_without_touching_idle_siblings_or_other_apps() {
        let now = Utc::now();
        let mut queue = shared_types::AttentionQueueState::new();

        let resumed_terminal_agent = adapters::OrcaAgentSession {
            orca_session_id: "sess-widget".into(),
            kind: "terminal".into(),
            agent: "antigravity".into(),
            state: "working".into(),
            worktree_id: "repo::/tmp/computer-hud".into(),
            workspace: Some("main".into()),
            repo: Some("computer-hud".into()),
            pane_key: Some("tab-1:leaf-a".into()),
            terminal_handle: Some("term_widget".into()),
            title: Some("Screen-Aware Floating Agent Widget".into()),
            last_assistant_message: None,
            last_user_message: None,
            updated_at: None,
        };
        let idle_sibling_pane = adapters::OrcaAgentSession {
            orca_session_id: "sess-sibling".into(),
            kind: "terminal".into(),
            agent: "antigravity".into(),
            state: "done".into(),
            worktree_id: "repo::/tmp/computer-hud".into(),
            workspace: Some("main".into()),
            repo: Some("computer-hud".into()),
            pane_key: Some("tab-1:leaf-b".into()),
            terminal_handle: Some("term_sibling".into()),
            title: Some("Sibling idle pane".into()),
            last_assistant_message: None,
            last_user_message: None,
            updated_at: None,
        };
        let resumed_chat_agent = adapters::OrcaAgentSession {
            orca_session_id: "sess-chat-99".into(),
            kind: "chat".into(),
            agent: "claude".into(),
            state: "working".into(),
            worktree_id: "folder:abc".into(),
            workspace: Some("PR shepherd".into()),
            repo: None,
            pane_key: None,
            terminal_handle: None,
            title: Some("PR shepherd".into()),
            last_assistant_message: None,
            last_user_message: None,
            updated_at: None,
        };

        // Enqueue: (1) resumed terminal, (2) idle sibling in same worktree, (3) resumed chat, (4) non-Orca item
        for req in [
            build_orca_agent_attention_request(
                &resumed_terminal_agent,
                AttentionPriority::Ready,
                "Finished turn",
                "Done".into(),
                None,
            ),
            build_orca_agent_attention_request(
                &idle_sibling_pane,
                AttentionPriority::Ready,
                "Finished turn",
                "Ready".into(),
                None,
            ),
            build_orca_agent_attention_request(
                &resumed_chat_agent,
                AttentionPriority::Ready,
                "Finished turn",
                "Done".into(),
                None,
            ),
            PushAttentionItemRequest {
                dedupe_key: Some("slack:eng".into()),
                source_id: Some("slack".into()),
                source_label: Some("Slack".into()),
                priority: AttentionPriority::Urgent,
                reason: Some("Mention".into()),
                title: "#eng".into(),
                subtitle: None,
                preview: "Ping".into(),
                focus_target: AttentionFocusTarget::OpenUrl {
                    url: "https://app.slack.com/client/T1/C1".into(),
                },
                auto_resolve: None,
                ttl_secs: None,
            },
        ] {
            queue.upsert(sanitize_attention_request(req, now).unwrap(), now);
        }

        let pruned = prune_working_orca_items_in_queue(
            &mut queue,
            &[resumed_terminal_agent, idle_sibling_pane, resumed_chat_agent],
        );
        assert_eq!(pruned, 2);

        let snap = queue.snapshot(now, 2);
        let titles: Vec<&str> = snap.items.iter().map(|i| i.title.as_str()).collect();
        assert_eq!(titles, vec!["#eng", "Sibling idle pane"]);
    }

    #[test]
    fn orca_poll_phase_hysteresis_filters_brief_idle_blips_but_notifies_blocked_immediately() {
        // Initial seed never notifies
        assert_eq!(
            advance_orca_poll_phase(None, false, false, false),
            (OrcaAgentPollPhase::Idle, false)
        );
        assert_eq!(
            advance_orca_poll_phase(None, true, false, false),
            (OrcaAgentPollPhase::Working, false)
        );

        // Normal completion: 1st idle tick -> PendingIdle (no notify), 2nd idle tick -> Idle (notify)
        assert_eq!(
            advance_orca_poll_phase(Some(OrcaAgentPollPhase::Working), false, false, true),
            (OrcaAgentPollPhase::PendingIdle, false)
        );
        assert_eq!(
            advance_orca_poll_phase(Some(OrcaAgentPollPhase::PendingIdle), false, false, true),
            (OrcaAgentPollPhase::Idle, true)
        );
        // Subsequent idle ticks do not re-notify
        assert_eq!(
            advance_orca_poll_phase(Some(OrcaAgentPollPhase::Idle), false, false, true),
            (OrcaAgentPollPhase::Idle, false)
        );

        // Brief between-turn blip: Working -> PendingIdle -> Working suppresses false notification
        assert_eq!(
            advance_orca_poll_phase(Some(OrcaAgentPollPhase::PendingIdle), true, false, true),
            (OrcaAgentPollPhase::Working, false)
        );

        // Approval / blocked prompts notify immediately without 1-tick delay
        assert_eq!(
            advance_orca_poll_phase(Some(OrcaAgentPollPhase::Working), false, true, true),
            (OrcaAgentPollPhase::Idle, true)
        );
    }

    #[test]
    fn conservative_auto_next_eligibility_filters_concluded_and_truncated_items() {
        let now = Utc::now();
        let make = |source_id: &str, priority: AttentionPriority, reason: Option<&str>, preview: &str| {
            sanitize_attention_request(
                PushAttentionItemRequest {
                    dedupe_key: None,
                    source_id: Some(source_id.into()),
                    source_label: None,
                    priority,
                    reason: reason.map(str::to_string),
                    title: "Test item".into(),
                    subtitle: None,
                    preview: preview.into(),
                    focus_target: AttentionFocusTarget::FocusWindow {
                        app_name: "Antigravity".into(),
                        pid: None,
                        window_title_contains: Some("other".into()),
                    },
                    auto_resolve: None,
                    ttl_secs: None,
                },
                now,
            )
            .unwrap()
        };

        // Blocked & Urgent are always Auto-next eligible in both modes
        for mode in [
            AttentionAutoNextMode::NeedsInput,
            AttentionAutoNextMode::AllWaiting,
        ] {
            assert!(is_item_eligible_for_auto_next(
                &make(
                    "orca",
                    AttentionPriority::Blocked,
                    Some("Asking a question"),
                    "Which branch should I push to?",
                ),
                mode,
            ));
            assert!(is_item_eligible_for_auto_next(
                &make(
                    "orca",
                    AttentionPriority::Urgent,
                    Some("Finished with error"),
                    "test result: FAILED",
                ),
                mode,
            ));
        }

        // Concluded Orca Ready turns are skipped in NeedsInput, eligible in AllWaiting
        let concluded_orca = make(
            "orca",
            AttentionPriority::Ready,
            Some("Finished turn"),
            "You asked why? Fixed it.",
        );
        assert!(!is_item_eligible_for_auto_next(
            &concluded_orca,
            AttentionAutoNextMode::NeedsInput,
        ));
        assert!(is_item_eligible_for_auto_next(
            &concluded_orca,
            AttentionAutoNextMode::AllWaiting,
        ));

        // External Ready items in NeedsInput are eligible only when untruncated preview asks a
        // blocking question or actionable follow-up proposal; AllWaiting allows all Ready items.
        assert!(is_item_eligible_for_auto_next(
            &make(
                "antigravity",
                AttentionPriority::Ready,
                None,
                "Should we migrate the old table or create a new one?",
            ),
            AttentionAutoNextMode::NeedsInput,
        ));
        assert!(is_item_eligible_for_auto_next(
            &make(
                "antigravity",
                AttentionPriority::Ready,
                None,
                "Want me to build the eval harness and run the baseline benchmark?",
            ),
            AttentionAutoNextMode::NeedsInput,
        ));
        let concluded_ext = make(
            "antigravity",
            AttentionPriority::Ready,
            None,
            "All 18 tests passed. Want me to commit and push?",
        );
        assert!(!is_item_eligible_for_auto_next(
            &concluded_ext,
            AttentionAutoNextMode::NeedsInput,
        ));
        assert!(is_item_eligible_for_auto_next(
            &concluded_ext,
            AttentionAutoNextMode::AllWaiting,
        ));
        assert!(!is_item_eligible_for_auto_next(
            &make(
                "antigravity",
                AttentionPriority::Ready,
                None,
                "Which option? (truncated preview)…",
            ),
            AttentionAutoNextMode::NeedsInput,
        ));
        // Info is NEVER auto-advanced in either mode
        for mode in [
            AttentionAutoNextMode::NeedsInput,
            AttentionAutoNextMode::AllWaiting,
        ] {
            assert!(!is_item_eligible_for_auto_next(
                &make(
                    "antigravity",
                    AttentionPriority::Info,
                    None,
                    "Which option do you prefer?",
                ),
                mode,
            ));
        }
    }

    #[test]
    fn auto_next_preconditions_block_mid_talk_manual_pane_switch_and_stale_delays() {
        let submitted = ActiveWindowInfo {
            app_name: "Orca".into(),
            window_title: "● Orca".into(),
            pid: Some(41106),
            context_key: Some(
                "orca:wt1::/repo/computer-hud|pane:aaa:111".into(),
            ),
            ..Default::default()
        };
        let same_pane = submitted.clone();
        let same_worktree_prefix_lag = ActiveWindowInfo {
            context_key: Some("orca:wt1::/repo/computer-hud".into()),
            ..submitted.clone()
        };
        let different_pane_same_worktree = ActiveWindowInfo {
            context_key: Some(
                "orca:wt1::/repo/computer-hud|pane:bbb:222".into(),
            ),
            ..submitted.clone()
        };
        let different_worktree = ActiveWindowInfo {
            context_key: Some("orca:wt2::/repo/other".into()),
            ..submitted.clone()
        };

        let base = || AutoNextPreconditionInput {
            enabled_for_window: true,
            expected_gen: 7,
            current_gen: 7,
            elapsed_ms: 350,
            expected_voice_gen: 42,
            current_voice_gen: 42,
            user_speaking_or_dictating: false,
            current_win: Some(&same_pane),
            submitted_win: &submitted,
        };

        // Positive: idle on same surface within freshness window advances cleanly.
        assert_eq!(evaluate_auto_next_preconditions(&base()), Ok(()));
        assert_eq!(
            evaluate_auto_next_preconditions(&AutoNextPreconditionInput {
                current_win: Some(&same_worktree_prefix_lag),
                ..base()
            }),
            Ok(())
        );

        // Negative guards: user started talking / new voice session / active VAD.
        assert_eq!(
            evaluate_auto_next_preconditions(&AutoNextPreconditionInput {
                current_voice_gen: 43,
                ..base()
            }),
            Err(AutoNextAbortReason::VoiceSessionChanged)
        );
        assert_eq!(
            evaluate_auto_next_preconditions(&AutoNextPreconditionInput {
                user_speaking_or_dictating: true,
                ..base()
            }),
            Err(AutoNextAbortReason::UserSpeakingOrDictating)
        );

        // Negative guards: user already manually switched Orca panes or worktrees.
        assert_eq!(
            evaluate_auto_next_preconditions(&AutoNextPreconditionInput {
                current_win: Some(&different_pane_same_worktree),
                ..base()
            }),
            Err(AutoNextAbortReason::FocusMovedOffSubmittedSurface)
        );
        assert_eq!(
            evaluate_auto_next_preconditions(&AutoNextPreconditionInput {
                current_win: Some(&different_worktree),
                ..base()
            }),
            Err(AutoNextAbortReason::FocusMovedOffSubmittedSurface)
        );

        // Negative guards: stale delay (e.g., 3.4s slow CLI stall) or superseded submit.
        assert_eq!(
            evaluate_auto_next_preconditions(&AutoNextPreconditionInput {
                elapsed_ms: FLOW_AUTO_ADVANCE_MAX_AGE_MS + 1,
                ..base()
            }),
            Err(AutoNextAbortReason::StaleDelayExceeded)
        );
        assert_eq!(
            evaluate_auto_next_preconditions(&AutoNextPreconditionInput {
                current_gen: 8,
                ..base()
            }),
            Err(AutoNextAbortReason::SupersededByNewerSubmit)
        );
        assert_eq!(
            evaluate_auto_next_preconditions(&AutoNextPreconditionInput {
                enabled_for_window: false,
                ..base()
            }),
            Err(AutoNextAbortReason::Disabled)
        );
    }

    #[test]
    fn programmatic_focus_tags_auto_next_once_and_detects_quick_undo_jump() {
        let mgr = ThreadWatchManager::new();
        mgr.record_programmatic_focus(
            "auto_next",
            Some("card-ep-42".into()),
            "Orca".into(),
            Some("orca:worktree:alpha:pane:0".into()),
            Some("Orca · alpha".into()),
            Some("item-beta".into()),
            "beta".into(),
        );

        // Activity-log trigger consumes once, preventing a stale "click" from leaking onto the jump.
        assert_eq!(
            mgr.take_recent_programmatic_focus_trigger(std::time::Duration::from_secs(3)),
            Some(("auto_next", Some("beta".to_string())))
        );
        assert_eq!(
            mgr.take_recent_programmatic_focus_trigger(std::time::Duration::from_secs(3)),
            None
        );

        let now = Instant::now();
        // Before departure is observed, staying on origin does NOT trigger undo_jump.
        assert!(mgr
            .observe_focus_for_undo_jump("orca:worktree:alpha:pane:0", now)
            .is_none());
        // Departure to the target surface arms undo_jump detection.
        assert!(mgr
            .observe_focus_for_undo_jump("orca:worktree:beta:pane:0", now)
            .is_none());
        // Returning to origin within 10s records an undo_jump with episode correlation.
        let (mark, elapsed_ms) = mgr
            .observe_focus_for_undo_jump(
                "orca:worktree:alpha:pane:0",
                now + std::time::Duration::from_millis(900),
            )
            .expect("expected undo_jump detection on quick return");
        assert_eq!(mark.episode_id.as_deref(), Some("card-ep-42"));
        assert_eq!(mark.to_title, "beta");
        assert!(elapsed_ms >= 900);
        // Consumed after firing once.
        assert!(mgr
            .observe_focus_for_undo_jump(
                "orca:worktree:alpha:pane:0",
                now + std::time::Duration::from_secs(1),
            )
            .is_none());

        // Returning after the 10s window expires without firing undo_jump.
        mgr.record_programmatic_focus(
            "auto_next",
            None,
            "Orca".into(),
            Some("orca:worktree:alpha:pane:0".into()),
            None,
            None,
            "gamma".into(),
        );
        assert!(mgr
            .observe_focus_for_undo_jump("orca:worktree:gamma:pane:0", now)
            .is_none());
        assert!(mgr
            .observe_focus_for_undo_jump(
                "orca:worktree:alpha:pane:0",
                now + std::time::Duration::from_secs(UNDO_AUTO_NEXT_WINDOW_SECS + 1),
            )
            .is_none());
    }

    #[test]
    fn external_agent_focus_target_and_pruning_handle_cli_and_dedicated_apps() {
        let windows = vec![
            shared_types::VisibleWindowSummary {
                pid: Some(101),
                app_name: "Ghostty".into(),
                window_title: "claude — computer-hud".into(),
                bundle_id: None,
            },
            shared_types::VisibleWindowSummary {
                pid: Some(202),
                app_name: "Antigravity".into(),
                window_title: "Antigravity — computer-hud".into(),
                bundle_id: None,
            },
        ];

        let claude_sess = adapters::ExternalAgentSession {
            kind: adapters::ExternalAgentKind::ClaudeCode,
            session_id: "claude:abc".into(),
            title: "computer-hud · Fix Voice Lock".into(),
            cwd: Some("/Users/dev/mycode/computer-hud".into()),
            phase: adapters::ExternalAgentPhase::Idle,
            last_turn_aborted: false,
            explicit_block_reason: None,
            last_assistant_message: Some(
                "Should we gate on 1.5s pre-roll or 2.0s before falling back?".into(),
            ),
            last_user_message: None,
            updated_at_secs: 1_700_000_000,
            focus_app_hint: "Claude".into(),
        };
        let req = build_external_agent_attention_request(&claude_sess, &windows)
            .expect("should match visible Ghostty window");
        assert_eq!(req.source_id.as_deref(), Some("claude-code"));
        assert_eq!(req.priority, AttentionPriority::Blocked);
        assert_eq!(req.reason.as_deref(), Some("Asking a question"));
        assert_eq!(
            req.focus_target,
            AttentionFocusTarget::FocusWindow {
                app_name: "Ghostty".into(),
                pid: Some(101),
                window_title_contains: Some("computer-hud".into()),
            }
        );

        let agy_sess = adapters::ExternalAgentSession {
            kind: adapters::ExternalAgentKind::Antigravity,
            session_id: "antigravity:conv-9".into(),
            title: "Antigravity · Audit docs".into(),
            cwd: Some("/Users/dev/mycode/computer-hud".into()),
            phase: adapters::ExternalAgentPhase::Idle,
            last_turn_aborted: false,
            explicit_block_reason: None,
            last_assistant_message: Some("All docs updated and build passed.".into()),
            last_user_message: None,
            updated_at_secs: 1_700_000_000,
            focus_app_hint: "Antigravity".into(),
        };
        let agy_req = build_external_agent_attention_request(&agy_sess, &windows)
            .expect("should match visible Antigravity window");
        assert_eq!(agy_req.priority, AttentionPriority::Ready);
        assert_eq!(
            agy_req.focus_target,
            AttentionFocusTarget::FocusWindow {
                app_name: "Antigravity".into(),
                pid: Some(202),
                window_title_contains: Some("computer-hud".into()),
            }
        );

        // When Antigravity is NOT running (e.g. user is in Orca + Slack), do NOT fabricate an
        // unreachable FocusWindow("Antigravity") item that would fail on jump.
        let orca_only_windows = vec![
            shared_types::VisibleWindowSummary {
                pid: Some(303),
                app_name: "Orca".into(),
                window_title: "Orca".into(),
                bundle_id: None,
            },
            shared_types::VisibleWindowSummary {
                pid: Some(304),
                app_name: "Slack".into(),
                window_title: "general - Acme - Slack".into(),
                bundle_id: None,
            },
        ];
        assert!(
            build_external_agent_attention_request(&agy_sess, &orca_only_windows).is_none(),
            "must skip external agent when no matching desktop or terminal window exists"
        );

        // Standalone Antigravity CLI running inside Terminal resolves to Terminal, not Antigravity.
        let terminal_windows = vec![shared_types::VisibleWindowSummary {
            pid: Some(404),
            app_name: "Terminal".into(),
            window_title: "computer-hud — -zsh".into(),
            bundle_id: None,
        }];
        let agy_term_req = build_external_agent_attention_request(&agy_sess, &terminal_windows)
            .expect("standalone Antigravity CLI in Terminal must resolve to Terminal");
        assert_eq!(
            agy_term_req.focus_target,
            AttentionFocusTarget::FocusWindow {
                app_name: "Terminal".into(),
                pid: Some(404),
                window_title_contains: Some("computer-hud".into()),
            }
        );

        // Enqueue both, then resume Claude Code -> only Claude Code item is pruned.
        let mut queue = shared_types::AttentionQueueState::default();
        let now = chrono::Utc::now();
        let _ = queue.upsert(sanitize_attention_request(req, now).unwrap(), now);
        let _ = queue.upsert(sanitize_attention_request(agy_req, now).unwrap(), now);
        assert_eq!(queue.snapshot(now, 0).total_count, 2);

        let mut resumed_claude = claude_sess;
        resumed_claude.phase = adapters::ExternalAgentPhase::Working;
        let pruned = prune_working_external_agent_items_in_queue(&mut queue, &[resumed_claude, agy_sess]);
        assert_eq!(pruned, 1);
        let snap = queue.snapshot(now, 0);
        assert_eq!(snap.total_count, 1);
        assert_eq!(snap.items[0].source_id, "antigravity");

        // ThreadWatchManager sums Orca + external working counts cleanly.
        let mgr = ThreadWatchManager::new();
        assert!(mgr.set_orca_working_count(2));
        assert!(mgr.set_external_working_count(3));
        assert_eq!(mgr.active_count(), 5);
        mgr.abort_all();
        assert_eq!(mgr.active_count(), 0);
    }

    #[test]
    fn persist_attention_history_async_does_not_panic_outside_tokio_runtime() {
        // Mirrors sync `#[tauri::command]` handlers (e.g. `snooze_attention_item` /
        // `dismiss_attention_item`) invoked on the main WebKit/AppKit thread.
        assert!(
            tokio::runtime::Handle::try_current().is_err(),
            "test must run outside an ambient Tokio runtime"
        );
        let dir = std::env::temp_dir().join(format!(
            "bugle-attn-history-sync-test-{}",
            uuid::Uuid::new_v4()
        ));
        let store = Arc::new(context_engine::ContextStore::new(
            4,
            4,
            dir.join("latest.json"),
        ));
        let mut queue = shared_types::AttentionQueueState::default();
        let now = chrono::Utc::now();
        let req = PushAttentionItemRequest {
            dedupe_key: Some("orca:snooze-test".into()),
            source_id: Some("orca".into()),
            source_label: Some("Orca".into()),
            priority: AttentionPriority::Ready,
            reason: Some("Ready for input".into()),
            title: "Verify snooze".into(),
            subtitle: None,
            preview: "Ready for input".into(),
            focus_target: AttentionFocusTarget::FocusWindow {
                app_name: "Orca".into(),
                pid: None,
                window_title_contains: None,
            },
            auto_resolve: None,
            ttl_secs: None,
        };
        let saved = queue.upsert(sanitize_attention_request(req, now).unwrap(), now);
        assert!(queue.snooze(&saved.id, 15 * 60, now));
        let entries = queue.drain_pending_history();
        assert!(!entries.is_empty());
        let (rev, items) = queue.take_dirty_items().expect("queue should be dirty");
        let watches = Arc::new(ThreadWatchManager::new());

        // Previously panicked with `TryCurrentError` -> SIGABRT via `tokio::task::spawn_blocking`.
        persist_attention_history_async(store.clone(), entries);
        persist_attention_items_async(store.clone(), watches.clone(), rev, items.clone());

        // Revision guard: an older revision must never overwrite a newer persisted state.
        let newer_rev = rev + 1;
        assert!(watches.persist_items_if_newer(&store, newer_rev, &[]).unwrap());
        assert!(
            !watches.persist_items_if_newer(&store, rev, &items).unwrap(),
            "stale revision must be skipped"
        );
        assert!(store.load_attention_queue_items(now).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn thread_watch_remove_if_id_never_evicts_replacement_watch() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mgr = ThreadWatchManager::new();
        let id1 = mgr.allocate_watch_id();
        let id2 = mgr.allocate_watch_id();
        assert_ne!(id1, id2);

        rt.block_on(async {
            let t1 = tauri::async_runtime::spawn(std::future::pending::<()>());
            mgr.register_with_id(id1, "term_1".into(), "orca:wt|pane:1".into(), t1);
            assert_eq!(mgr.active_count(), 1);

            // Replace handle with a newer watch id2.
            let t2 = tauri::async_runtime::spawn(std::future::pending::<()>());
            mgr.register_with_id(id2, "term_1".into(), "orca:wt|pane:1".into(), t2);
            assert_eq!(mgr.active_count(), 1);

            // Stale cleanup from old task id1 must NOT evict id2.
            assert!(!mgr.remove_if_id("term_1", id1));
            assert_eq!(mgr.active_count(), 1);

            // Matching cleanup from id2 removes it cleanly.
            assert!(mgr.remove_if_id("term_1", id2));
            assert_eq!(mgr.active_count(), 0);
        });
    }
}
