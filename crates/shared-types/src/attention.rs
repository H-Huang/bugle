use crate::ActiveWindowInfo;
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub const MAX_ATTENTION_ITEMS: usize = 32;
pub const MAX_ATTENTION_TITLE_CHARS: usize = 160;
pub const MAX_ATTENTION_SUBTITLE_CHARS: usize = 180;
pub const MAX_ATTENTION_REASON_CHARS: usize = 80;
pub const MAX_ATTENTION_PREVIEW_CHARS: usize = 600;

/// Priority order for active attention items (lowest enum discriminant sorts first).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Default)]
#[serde(rename_all = "camelCase")]
pub enum AttentionPriority {
    /// Permission/approval prompt or explicit human decision blocking progress.
    Blocked = 0,
    /// Failed check/error, VIP direct message, or urgent mention.
    Urgent = 1,
    /// Watched thread/task finished and waiting for next instruction.
    #[default]
    Ready = 2,
    /// Low-priority completion or FYI that still has a jump target.
    Info = 3,
}

impl AttentionPriority {
    pub fn from_str_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "blocked" | "approval" | "permission" => Self::Blocked,
            "urgent" | "error" | "high" | "failed" => Self::Urgent,
            "info" | "low" => Self::Info,
            _ => Self::Ready,
        }
    }
}

/// Universal "how to jump directly to this thing" primitive.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum AttentionFocusTarget {
    /// Deep link (`https://`, `slack://`, `vscode://`, `cursor://`, `linear://`, `mailto:`).
    OpenUrl { url: String },
    /// Any native desktop app window.
    #[serde(rename_all = "camelCase")]
    FocusWindow {
        app_name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pid: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_title_contains: Option<String>,
    },
    /// Adapter-managed multi-pane surface (e.g. Orca terminal pane, tmux pane).
    #[serde(rename_all = "camelCase")]
    AdapterTarget {
        adapter_id: String,
        #[serde(default)]
        payload: serde_json::Value,
    },
}

/// Matches against Bugle's live `ActiveWindowInfo` so switching to the target auto-clears it.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AttentionAutoResolve {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_key_prefix: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url_prefix: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_title_contains: Option<String>,
}

impl AttentionAutoResolve {
    pub fn matches_window(&self, win: &ActiveWindowInfo) -> bool {
        let mut has_rule = false;

        if let Some(wanted_key) = self
            .context_key_prefix
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            has_rule = true;
            let Some(actual) = win.context_key.as_deref().map(str::trim) else {
                return false;
            };
            if !actual
                .to_ascii_lowercase()
                .starts_with(&wanted_key.to_ascii_lowercase())
            {
                return false;
            }
        }

        if let Some(wanted_url) = self
            .url_prefix
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            has_rule = true;
            let Some(actual) = win.url.as_deref().map(str::trim) else {
                return false;
            };
            if !actual
                .to_ascii_lowercase()
                .starts_with(&wanted_url.to_ascii_lowercase())
            {
                return false;
            }
        }

        if let Some(wanted_app) = self
            .app_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            has_rule = true;
            let actual = win.app_name.trim();
            if actual.is_empty() || !actual.eq_ignore_ascii_case(wanted_app) {
                return false;
            }
        }

        if let Some(wanted_title) = self
            .window_title_contains
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            has_rule = true;
            let actual = win.window_title.trim();
            if actual.is_empty()
                || !actual
                    .to_ascii_lowercase()
                    .contains(&wanted_title.to_ascii_lowercase())
            {
                return false;
            }
        }

        has_rule
    }
}

/// One unresolved item requiring the user's active attention.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AttentionItem {
    pub id: String,
    pub dedupe_key: String,
    pub source_id: String,
    pub source_label: String,
    pub priority: AttentionPriority,
    pub reason: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<String>,
    pub preview: String,
    pub focus_target: AttentionFocusTarget,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_resolve: Option<AttentionAutoResolve>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snoozed_until: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<DateTime<Utc>>,
}

/// Input payload accepted by IPC, MCP, and local producers to upsert an attention item.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PushAttentionItemRequest {
    #[serde(default)]
    pub dedupe_key: Option<String>,
    #[serde(default)]
    pub source_id: Option<String>,
    #[serde(default)]
    pub source_label: Option<String>,
    #[serde(default)]
    pub priority: AttentionPriority,
    #[serde(default)]
    pub reason: Option<String>,
    pub title: String,
    #[serde(default)]
    pub subtitle: Option<String>,
    #[serde(default)]
    pub preview: String,
    pub focus_target: AttentionFocusTarget,
    #[serde(default)]
    pub auto_resolve: Option<AttentionAutoResolve>,
    #[serde(default)]
    pub ttl_secs: Option<u64>,
}

/// Broadcast snapshot sent to the HUD whenever the queue or watch count changes.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct AttentionQueueSnapshot {
    pub items: Vec<AttentionItem>,
    pub total_count: usize,
    pub snoozed_count: usize,
    pub active_watches: usize,
    #[serde(default)]
    pub flow_auto_advance: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow_auto_advance_app: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flow_auto_advance_disabled_apps: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_auto_advanced_title: Option<String>,
    #[serde(default)]
    pub last_auto_advance_was_automatic: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_flow_toggle_notice: Option<String>,
}

/// Only allow safe web and known desktop app deep-link schemes (never `file://`, `javascript:`, etc.).
pub fn is_safe_attention_url(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 2048 || trimmed.chars().any(|c| c.is_control()) {
        return false;
    }
    let Some((scheme, rest)) = trimmed.split_once(':') else {
        return false;
    };
    if rest.trim().is_empty() {
        return false;
    }
    matches!(
        scheme.to_ascii_lowercase().as_str(),
        "https" | "http" | "slack" | "vscode" | "cursor" | "linear" | "mailto"
    )
}

fn truncate_clean(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

pub fn sanitize_attention_request(
    req: PushAttentionItemRequest,
    now: DateTime<Utc>,
) -> Result<AttentionItem, String> {
    let title = truncate_clean(&req.title, MAX_ATTENTION_TITLE_CHARS);
    if title.is_empty() {
        return Err("attention item title must not be empty".to_string());
    }

    match &req.focus_target {
        AttentionFocusTarget::OpenUrl { url } => {
            if !is_safe_attention_url(url) {
                return Err(format!("unsupported or unsafe attention focus URL: {url}"));
            }
        }
        AttentionFocusTarget::FocusWindow { app_name, .. } => {
            if app_name.trim().is_empty() {
                return Err("focusWindow target requires a non-empty appName".to_string());
            }
        }
        AttentionFocusTarget::AdapterTarget { adapter_id, .. } => {
            if adapter_id.trim().is_empty() {
                return Err("adapterTarget requires a non-empty adapterId".to_string());
            }
        }
    }

    let source_id = req
        .source_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("external")
        .to_string();
    let source_label = req
        .source_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| truncate_clean(s, 48))
        .unwrap_or_else(|| source_id.clone());
    let dedupe_key = req
        .dedupe_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| truncate_clean(s, 180))
        .unwrap_or_else(|| format!("{source_id}:{}", Uuid::new_v4()));
    let reason = req
        .reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| truncate_clean(s, MAX_ATTENTION_REASON_CHARS))
        .unwrap_or_else(|| match req.priority {
            AttentionPriority::Blocked => "Needs your decision".to_string(),
            AttentionPriority::Urgent => "Needs attention".to_string(),
            AttentionPriority::Ready => "Ready for follow-up".to_string(),
            AttentionPriority::Info => "Completed".to_string(),
        });
    let subtitle = req
        .subtitle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| truncate_clean(s, MAX_ATTENTION_SUBTITLE_CHARS));
    let preview = truncate_clean(&req.preview, MAX_ATTENTION_PREVIEW_CHARS);
    let expires_at = req
        .ttl_secs
        .filter(|&secs| secs > 0)
        .map(|secs| now + Duration::seconds(secs.min(7 * 24 * 3600) as i64));

    Ok(AttentionItem {
        id: Uuid::new_v4().to_string(),
        dedupe_key,
        source_id,
        source_label,
        priority: req.priority,
        reason,
        title,
        subtitle,
        preview,
        focus_target: req.focus_target,
        auto_resolve: req.auto_resolve,
        snoozed_until: None,
        created_at: now,
        updated_at: now,
        expires_at,
    })
}

/// Pure in-memory deduplicated, priority-ordered attention queue.
#[derive(Debug, Default)]
pub struct AttentionQueueState {
    items: Vec<AttentionItem>,
}

impl AttentionQueueState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn prune_expired(&mut self, now: DateTime<Utc>) -> bool {
        let before = self.items.len();
        self.items
            .retain(|item| item.expires_at.is_none_or(|exp| exp > now));
        self.items.len() != before
    }

    fn sort(&mut self) {
        self.items.sort_by(|a, b| {
            a.priority
                .cmp(&b.priority)
                .then_with(|| b.updated_at.cmp(&a.updated_at))
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    /// Upserts an item by `dedupe_key` (clearing any prior snooze because new activity arrived).
    pub fn upsert(&mut self, mut item: AttentionItem, now: DateTime<Utc>) -> AttentionItem {
        self.prune_expired(now);
        if let Some(existing) = self
            .items
            .iter_mut()
            .find(|e| e.dedupe_key == item.dedupe_key)
        {
            item.id = existing.id.clone();
            item.created_at = existing.created_at;
            item.updated_at = now;
            item.snoozed_until = None;
            *existing = item.clone();
        } else {
            item.updated_at = now;
            self.items.push(item.clone());
        }
        self.sort();
        if self.items.len() > MAX_ATTENTION_ITEMS {
            self.items.truncate(MAX_ATTENTION_ITEMS);
        }
        item
    }

    pub fn get(&self, id: &str) -> Option<AttentionItem> {
        self.items.iter().find(|i| i.id == id).cloned()
    }

    /// Dismisses an item by either `id` or `dedupe_key`. Returns `true` if removed.
    pub fn resolve(&mut self, id_or_dedupe_key: &str) -> bool {
        let key = id_or_dedupe_key.trim();
        let before = self.items.len();
        self.items
            .retain(|item| item.id != key && item.dedupe_key != key);
        self.items.len() != before
    }

    /// Removes all items matching `predicate` and returns the number removed.
    pub fn remove_matching<F>(&mut self, mut predicate: F) -> usize
    where
        F: FnMut(&AttentionItem) -> bool,
    {
        let before = self.items.len();
        self.items.retain(|item| !predicate(item));
        before - self.items.len()
    }

    pub fn snooze(&mut self, id: &str, duration_secs: u64, now: DateTime<Utc>) -> bool {
        let secs = duration_secs.clamp(60, 24 * 3600) as i64;
        if let Some(item) = self.items.iter_mut().find(|i| i.id == id) {
            item.snoozed_until = Some(now + Duration::seconds(secs));
            return true;
        }
        false
    }

    /// Auto-resolves any items whose `auto_resolve` rule matches the newly focused window.
    pub fn auto_resolve_for_window(
        &mut self,
        win: &ActiveWindowInfo,
        now: DateTime<Utc>,
    ) -> usize {
        self.prune_expired(now);
        let before = self.items.len();
        self.items.retain(|item| {
            !item
                .auto_resolve
                .as_ref()
                .is_some_and(|rule| rule.matches_window(win))
        });
        before - self.items.len()
    }

    /// Returns a snapshot of currently unsnoozed, unexpired items sorted by priority.
    pub fn snapshot(&mut self, now: DateTime<Utc>, active_watches: usize) -> AttentionQueueSnapshot {
        self.prune_expired(now);
        self.sort();
        let mut visible = Vec::new();
        let mut snoozed_count = 0usize;
        for item in &self.items {
            if item.snoozed_until.is_some_and(|until| until > now) {
                snoozed_count += 1;
            } else {
                visible.push(item.clone());
            }
        }
        let total_count = visible.len();
        AttentionQueueSnapshot {
            items: visible,
            total_count,
            snoozed_count,
            active_watches,
            flow_auto_advance: true,
            flow_auto_advance_app: None,
            flow_auto_advance_disabled_apps: Vec::new(),
            last_auto_advanced_title: None,
            last_auto_advance_was_automatic: false,
            last_flow_toggle_notice: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_req(
        dedupe_key: &str,
        priority: AttentionPriority,
        title: &str,
    ) -> PushAttentionItemRequest {
        PushAttentionItemRequest {
            dedupe_key: Some(dedupe_key.to_string()),
            source_id: Some("orca".to_string()),
            source_label: Some("Orca".to_string()),
            priority,
            reason: None,
            title: title.to_string(),
            subtitle: Some("repo · main".to_string()),
            preview: "All tests passed.".to_string(),
            focus_target: AttentionFocusTarget::OpenUrl {
                url: "https://github.com/org/repo/pull/42".to_string(),
            },
            auto_resolve: Some(AttentionAutoResolve {
                context_key_prefix: Some("orca:wt-1|pane:p1".to_string()),
                url_prefix: None,
                app_name: None,
                window_title_contains: None,
            }),
            ttl_secs: Some(3600),
        }
    }

    #[test]
    fn queue_deduplicates_ranks_by_priority_and_auto_resolves_on_focus() {
        let mut q = AttentionQueueState::new();
        let t0 = Utc::now();

        let ready = sanitize_attention_request(
            sample_req("orca:term_1", AttentionPriority::Ready, "First thread"),
            t0,
        )
        .unwrap();
        let blocked = sanitize_attention_request(
            sample_req("orca:term_2", AttentionPriority::Blocked, "Needs approval"),
            t0 + Duration::seconds(1),
        )
        .unwrap();
        let urgent = sanitize_attention_request(
            sample_req("slack:C123:99", AttentionPriority::Urgent, "DM from Alice"),
            t0 + Duration::seconds(2),
        )
        .unwrap();

        let r1 = q.upsert(ready, t0);
        q.upsert(blocked, t0 + Duration::seconds(1));
        q.upsert(urgent, t0 + Duration::seconds(2));

        // Upserting same dedupe_key preserves id and updates title without duplicating.
        let ready_updated = sanitize_attention_request(
            sample_req("orca:term_1", AttentionPriority::Ready, "First thread v2"),
            t0 + Duration::seconds(3),
        )
        .unwrap();
        let r1_again = q.upsert(ready_updated, t0 + Duration::seconds(3));
        assert_eq!(r1_again.id, r1.id);

        let snap = q.snapshot(t0 + Duration::seconds(4), 1);
        assert_eq!(snap.total_count, 3);
        assert_eq!(snap.active_watches, 1);
        assert_eq!(snap.items[0].priority, AttentionPriority::Blocked);
        assert_eq!(snap.items[1].priority, AttentionPriority::Urgent);
        assert_eq!(snap.items[2].title, "First thread v2");

        // Snoozing hides item until snoozed_until passes.
        assert!(q.snooze(&snap.items[0].id, 300, t0 + Duration::seconds(5)));
        let snoozed_snap = q.snapshot(t0 + Duration::seconds(6), 1);
        assert_eq!(snoozed_snap.total_count, 2);
        assert_eq!(snoozed_snap.snoozed_count, 1);

        // Focusing a window matching context_key_prefix auto-resolves matching items.
        let win = ActiveWindowInfo {
            app_name: "Orca".to_string(),
            context_key: Some("orca:wt-1|pane:p1:extra".to_string()),
            ..Default::default()
        };
        let cleared = q.auto_resolve_for_window(&win, t0 + Duration::seconds(7));
        assert_eq!(cleared, 3);
        assert_eq!(q.snapshot(t0 + Duration::seconds(7), 0).total_count, 0);
    }

    #[test]
    fn rejects_unsafe_attention_focus_urls() {
        assert!(is_safe_attention_url("https://github.com/org/repo/pull/1"));
        assert!(is_safe_attention_url("slack://channel?team=T1&id=C1"));
        assert!(is_safe_attention_url("vscode://file/tmp/a.rs"));
        assert!(!is_safe_attention_url("file:///etc/passwd"));
        assert!(!is_safe_attention_url("javascript:alert(1)"));
        assert!(!is_safe_attention_url("https://evil.com/\nfoo"));
    }

    #[test]
    fn auto_resolve_with_window_title_only_clears_matching_sibling_window() {
        let rule = AttentionAutoResolve {
            context_key_prefix: None,
            url_prefix: None,
            app_name: Some("Antigravity".to_string()),
            window_title_contains: Some("billing-service".to_string()),
        };

        let other_win = ActiveWindowInfo {
            app_name: "Antigravity".to_string(),
            window_title: "computer-hud — Antigravity".to_string(),
            ..Default::default()
        };
        assert!(!rule.matches_window(&other_win));

        let target_win = ActiveWindowInfo {
            app_name: "Antigravity".to_string(),
            window_title: "billing-service — Antigravity".to_string(),
            ..Default::default()
        };
        assert!(rule.matches_window(&target_win));
    }
}
