//! Structured work episodes & chronological work traces inside `memory.db`.
//!
//! Groups contiguous user activity (app switches, dictations, Ask HUD prompts, Anchor Pill Q&As,
//! call cards, automatic friction signals, and manual flags) into coherent `work_episodes`
//! containing ordered `work_events`.
//!
//! Designed from day one for:
//! - Easy local inspection in the `My Data` viewer
//! - Workflow mining (ordered multi-app step sequences with project context)
//! - Future opt-in training / sharing (`share_state`: `'local'` | `'approved'` | `'excluded'`,
//!   URL stripped to domain only, zero query tokens)

use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use shared_types::{
    ActiveWindowInfo, AttentionHistoryEntry, AttentionItem, AttentionPriority, MAX_ATTENTION_ITEMS,
};
use uuid::Uuid;

/// Idle gap (ms) after which a new interaction starts a fresh `work_episode` (5 minutes).
pub const EPISODE_IDLE_GAP_MS: i64 = 5 * 60 * 1_000;
/// Adjacent identical `app_switch` dedup window (ms).
const DUPLICATE_SWITCH_WINDOW_MS: i64 = 3_000;
/// Max characters kept for `work_events.summary` so traces stay compact and readable.
const MAX_EVENT_SUMMARY_CHARS: usize = 600;

#[derive(Debug, Clone)]
pub struct WorkEventInput {
    pub ts_ms: i64,
    /// Canonical event kind: `"app_switch"`, `"dictation"`, `"ask"`, `"anchor_qa"`, `"call"`,
    /// `"friction"`, `"flag"`, or `"other"`.
    pub kind: String,
    pub source: String,
    pub app_name: String,
    pub window_title: Option<String>,
    pub context_label: Option<String>,
    pub url: Option<String>,
    pub workspace_project: Option<String>,
    pub trigger_action: Option<String>,
    pub summary: String,
    pub ref_table: Option<String>,
    pub ref_id: Option<String>,
    pub metadata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkEpisodeRow {
    pub id: String,
    pub started_at_ms: i64,
    pub ended_at_ms: i64,
    pub workspace_project: Option<String>,
    pub primary_app: String,
    pub apps: Vec<String>,
    pub title: String,
    pub event_count: usize,
    pub dictation_count: usize,
    pub ask_count: usize,
    pub friction_count: usize,
    pub flag_count: usize,
    pub share_state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkEventRow {
    pub id: String,
    pub episode_id: String,
    pub seq: usize,
    pub ts_ms: i64,
    pub kind: String,
    pub source: String,
    pub app_name: String,
    pub window_title: Option<String>,
    pub context_label: Option<String>,
    pub url_domain: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url_path: Option<String>,
    pub trigger_action: Option<String>,
    pub summary: String,
    pub ref_table: Option<String>,
    pub ref_id: Option<String>,
    pub metadata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkEpisodeDetail {
    pub schema_version: u32,
    pub episode: WorkEpisodeRow,
    pub events: Vec<WorkEventRow>,
}

pub(crate) fn init_work_traces_schema(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS work_episodes (
            id TEXT PRIMARY KEY,
            started_at_ms INTEGER NOT NULL,
            ended_at_ms INTEGER NOT NULL,
            workspace_project TEXT,
            primary_app TEXT NOT NULL,
            apps_json TEXT NOT NULL DEFAULT '[]',
            title TEXT NOT NULL,
            event_count INTEGER NOT NULL DEFAULT 0,
            dictation_count INTEGER NOT NULL DEFAULT 0,
            ask_count INTEGER NOT NULL DEFAULT 0,
            friction_count INTEGER NOT NULL DEFAULT 0,
            flag_count INTEGER NOT NULL DEFAULT 0,
            share_state TEXT NOT NULL DEFAULT 'local',
            user_id TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_work_episodes_ended
            ON work_episodes(ended_at_ms DESC);
        CREATE INDEX IF NOT EXISTS idx_work_episodes_project
            ON work_episodes(workspace_project, ended_at_ms DESC);
        CREATE INDEX IF NOT EXISTS idx_work_episodes_share
            ON work_episodes(share_state, ended_at_ms DESC);

        CREATE TABLE IF NOT EXISTS work_events (
            id TEXT PRIMARY KEY,
            episode_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            ts_ms INTEGER NOT NULL,
            kind TEXT NOT NULL,
            source TEXT NOT NULL,
            app_name TEXT NOT NULL,
            window_title TEXT,
            context_label TEXT,
            url_domain TEXT,
            url_path TEXT,
            trigger_action TEXT,
            summary TEXT NOT NULL,
            ref_table TEXT,
            ref_id TEXT,
            metadata_json TEXT NOT NULL DEFAULT '{}'
        );
        CREATE INDEX IF NOT EXISTS idx_work_events_episode_seq
            ON work_events(episode_id, seq ASC);
        CREATE INDEX IF NOT EXISTS idx_work_events_ts
            ON work_events(ts_ms DESC);
        CREATE INDEX IF NOT EXISTS idx_work_events_kind
            ON work_events(kind, ts_ms DESC);

        CREATE TABLE IF NOT EXISTS attention_events (
            id TEXT PRIMARY KEY,
            ts_ms INTEGER NOT NULL,
            action TEXT NOT NULL,
            item_id TEXT NOT NULL,
            dedupe_key TEXT NOT NULL,
            source_label TEXT NOT NULL,
            priority TEXT NOT NULL,
            reason TEXT NOT NULL,
            title TEXT NOT NULL,
            preview TEXT NOT NULL,
            detail TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_attention_events_ts
            ON attention_events(ts_ms DESC);
        CREATE INDEX IF NOT EXISTS idx_attention_events_action
            ON attention_events(action, ts_ms DESC);

        CREATE TABLE IF NOT EXISTS attention_queue_items (
            id TEXT PRIMARY KEY,
            dedupe_key TEXT NOT NULL UNIQUE,
            updated_at_ms INTEGER NOT NULL,
            expires_at_ms INTEGER,
            item_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_attention_queue_items_expires
            ON attention_queue_items(expires_at_ms);",
    )?;
    // Idempotent migrations for existing `memory.db` files.
    let has_user_id: bool = conn
        .prepare("PRAGMA table_info(work_episodes)")?
        .query_map([], |r| r.get::<_, String>(1))?
        .flatten()
        .any(|col| col == "user_id");
    if !has_user_id {
        conn.execute("ALTER TABLE work_episodes ADD COLUMN user_id TEXT", [])?;
    }
    let has_url_path: bool = conn
        .prepare("PRAGMA table_info(work_events)")?
        .query_map([], |r| r.get::<_, String>(1))?
        .flatten()
        .any(|col| col == "url_path");
    if !has_url_path {
        conn.execute("ALTER TABLE work_events ADD COLUMN url_path TEXT", [])?;
    }
    Ok(())
}

/// Extracts only the hostname/domain from a URL (stripping credentials, path, query, fragment)
/// so sensitive tokens or query parameters are never stored in `work_events`.
pub fn extract_url_domain(raw_url: Option<&str>) -> Option<String> {
    let trimmed = raw_url.map(str::trim).filter(|s| !s.is_empty())?;
    let without_scheme = trimmed
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(trimmed);
    let authority = without_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    // Drop optional `user:pass@` prefix.
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, h)| h)
        .unwrap_or(authority);
    let host = if host_port.starts_with('[') {
        host_port.split(']').next().unwrap_or("").trim_start_matches('[')
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    let clean = host.trim().to_ascii_lowercase();
    if clean.is_empty() || !clean.contains('.') && clean != "localhost" {
        None
    } else {
        Some(clean)
    }
}

/// Extracts a scrubbed `host/path` identifier from a URL (stripping scheme, credentials, query
/// parameters, and fragment, and running secret/PII redaction) so concrete artifacts like PRs,
/// Linear issues, or job pages can be tracked without ever storing query tokens.
pub fn extract_scrubbed_url_path(raw_url: Option<&str>) -> Option<String> {
    let domain = extract_url_domain(raw_url)?;
    let trimmed = raw_url?.trim();
    let without_scheme = trimmed
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(trimmed);
    let before_query = without_scheme.split(['?', '#']).next().unwrap_or("");
    let (_, raw_path) = before_query.split_once('/')?;
    let clean_path = raw_path.trim().trim_matches('/');
    if clean_path.is_empty() {
        return None;
    }
    let scrubbed_path = shared_types::redact::redact_secrets_and_pii(clean_path);
    let combined = format!("{domain}/{scrubbed_path}");
    if combined.chars().count() <= 200 {
        Some(combined)
    } else {
        Some(combined.chars().take(200).collect())
    }
}

fn infer_workspace_project(input: &WorkEventInput) -> Option<String> {
    if let Some(proj) = input
        .workspace_project
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(proj.to_string());
    }
    let synthetic_win = ActiveWindowInfo {
        app_name: input.app_name.clone(),
        window_title: input.window_title.clone().unwrap_or_default(),
        context_label: input.context_label.clone(),
        ..Default::default()
    };
    crate::extract_workspace_project(&synthetic_win)
}

fn clip_summary(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= MAX_EVENT_SUMMARY_CHARS {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(MAX_EVENT_SUMMARY_CHARS).collect();
        out.push('…');
        out
    }
}

fn build_episode_title(
    workspace_project: Option<&str>,
    apps: &[String],
    dictation_count: usize,
    ask_count: usize,
    friction_count: usize,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(proj) = workspace_project.map(str::trim).filter(|s| !s.is_empty()) {
        parts.push(proj.to_string());
    }
    if !apps.is_empty() {
        let preview = if apps.len() <= 3 {
            apps.join(" → ")
        } else {
            format!("{} → {} (+{})", apps[0], apps[1], apps.len() - 2)
        };
        parts.push(preview);
    }
    let mut stats: Vec<String> = Vec::new();
    if dictation_count > 0 {
        stats.push(format!(
            "{dictation_count} {}",
            if dictation_count == 1 {
                "dictation"
            } else {
                "dictations"
            }
        ));
    }
    if ask_count > 0 {
        stats.push(format!("{ask_count} ask"));
    }
    if friction_count > 0 {
        stats.push(format!("{friction_count} friction"));
    }
    if !stats.is_empty() {
        parts.push(stats.join(", "));
    }
    if parts.is_empty() {
        "Work session".to_string()
    } else {
        parts.join(" · ")
    }
}

fn parse_episode_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<WorkEpisodeRow> {
    let apps_json: String = r.get(5)?;
    let apps: Vec<String> = serde_json::from_str(&apps_json).unwrap_or_default();
    Ok(WorkEpisodeRow {
        id: r.get(0)?,
        started_at_ms: r.get(1)?,
        ended_at_ms: r.get(2)?,
        workspace_project: r.get(3)?,
        primary_app: r.get(4)?,
        apps,
        title: r.get(6)?,
        event_count: r.get::<_, i64>(7)?.max(0) as usize,
        dictation_count: r.get::<_, i64>(8)?.max(0) as usize,
        ask_count: r.get::<_, i64>(9)?.max(0) as usize,
        friction_count: r.get::<_, i64>(10)?.max(0) as usize,
        flag_count: r.get::<_, i64>(11)?.max(0) as usize,
        share_state: r.get(12)?,
        user_id: r.get(13)?,
    })
}

fn parse_event_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<WorkEventRow> {
    let metadata_json: String = r.get(14)?;
    let metadata = serde_json::from_str(&metadata_json).unwrap_or_else(|_| serde_json::json!({}));
    Ok(WorkEventRow {
        id: r.get(0)?,
        episode_id: r.get(1)?,
        seq: r.get::<_, i64>(2)?.max(0) as usize,
        ts_ms: r.get(3)?,
        kind: r.get(4)?,
        source: r.get(5)?,
        app_name: r.get(6)?,
        window_title: r.get(7)?,
        context_label: r.get(8)?,
        url_domain: r.get(9)?,
        trigger_action: r.get(10)?,
        summary: r.get(11)?,
        ref_table: r.get(12)?,
        ref_id: r.get(13)?,
        metadata,
        url_path: r.get(15)?,
    })
}

fn redact_json_strings(val: &mut serde_json::Value) {
    match val {
        serde_json::Value::String(s) => {
            *s = shared_types::redact::redact_secrets_and_pii(s);
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                redact_json_strings(item);
            }
        }
        serde_json::Value::Object(map) => {
            for item in map.values_mut() {
                redact_json_strings(item);
            }
        }
        _ => {}
    }
}

/// Appends a work event, automatically attaching it to the active `work_episode` or opening a
/// new episode on idle gap (>5m) or workspace project switch. Returns the assigned `episode_id`.
pub(crate) fn record_work_event(
    conn: &Connection,
    input: &WorkEventInput,
) -> rusqlite::Result<String> {
    let app_clean = input.app_name.trim();
    let app_name = if app_clean.is_empty() {
        "Unknown App".to_string()
    } else {
        app_clean.to_string()
    };
    let window_title = input
        .window_title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(shared_types::redact::redact_secrets_and_pii);
    let context_label = input
        .context_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(shared_types::redact::redact_secrets_and_pii);
    let trigger_action = input
        .trigger_action
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let url_domain = extract_url_domain(input.url.as_deref());
    let url_path = extract_scrubbed_url_path(input.url.as_deref());
    let inferred_project = infer_workspace_project(input)
        .map(|p| shared_types::redact::redact_secrets_and_pii(&p));
    let summary = clip_summary(&shared_types::redact::redact_secrets_and_pii(&input.summary));
    let is_meta_attachment = matches!(input.kind.as_str(), "friction" | "flag");

    let latest_ep: Option<WorkEpisodeRow> = conn
        .query_row(
            "SELECT id, started_at_ms, ended_at_ms, workspace_project, primary_app, apps_json,
                    title, event_count, dictation_count, ask_count, friction_count, flag_count,
                    share_state, user_id
             FROM work_episodes
             ORDER BY ended_at_ms DESC
             LIMIT 1",
            [],
            parse_episode_row,
        )
        .optional()?;

    let mut target_ep = match latest_ep {
        Some(ep) => {
            let gap_ms = input.ts_ms.saturating_sub(ep.ended_at_ms);
            let within_idle_gap = gap_ms <= EPISODE_IDLE_GAP_MS;
            let project_switched = !is_meta_attachment
                && ep.workspace_project.is_some()
                && inferred_project.is_some()
                && ep.workspace_project != inferred_project;
            if within_idle_gap && !project_switched {
                Some(ep)
            } else {
                None
            }
        }
        None => None,
    };

    // Deduplicate rapid identical adjacent `app_switch` events within the same episode.
    if input.kind == "app_switch" {
        if let Some(ref ep) = target_ep {
            struct LastWorkEvent {
                kind: String,
                ts_ms: i64,
                app_name: String,
                context_label: Option<String>,
                window_title: Option<String>,
            }
            let last_ev: Option<LastWorkEvent> = conn
                .query_row(
                    "SELECT kind, ts_ms, app_name, context_label, window_title
                     FROM work_events
                     WHERE episode_id = ?1
                     ORDER BY seq DESC
                     LIMIT 1",
                    params![ep.id],
                    |r| {
                        Ok(LastWorkEvent {
                            kind: r.get(0)?,
                            ts_ms: r.get(1)?,
                            app_name: r.get(2)?,
                            context_label: r.get(3)?,
                            window_title: r.get(4)?,
                        })
                    },
                )
                .optional()?;
            if let Some(last) = last_ev {
                if last.kind == "app_switch"
                    && input.ts_ms.saturating_sub(last.ts_ms) <= DUPLICATE_SWITCH_WINDOW_MS
                    && last.app_name == app_name
                    && last.context_label == context_label
                    && last.window_title == window_title
                {
                    return Ok(ep.id.clone());
                }
            }
        }
    }

    let is_dictation = input.kind == "dictation";
    let is_ask = matches!(input.kind.as_str(), "ask" | "anchor_qa");
    let is_friction = input.kind == "friction";
    let is_flag = input.kind == "flag";

    let (episode_id, next_seq) = if let Some(ref mut ep) = target_ep {
        if ep.workspace_project.is_none() {
            ep.workspace_project = inferred_project;
        }
        if !ep.apps.iter().any(|a| a == &app_name) {
            ep.apps.push(app_name.clone());
        }
        ep.ended_at_ms = ep.ended_at_ms.max(input.ts_ms);
        ep.started_at_ms = ep.started_at_ms.min(input.ts_ms);
        ep.event_count = ep.event_count.saturating_add(1);
        if is_dictation {
            ep.dictation_count = ep.dictation_count.saturating_add(1);
        }
        if is_ask {
            ep.ask_count = ep.ask_count.saturating_add(1);
        }
        if is_friction {
            ep.friction_count = ep.friction_count.saturating_add(1);
        }
        if is_flag {
            ep.flag_count = ep.flag_count.saturating_add(1);
        }
        ep.title = build_episode_title(
            ep.workspace_project.as_deref(),
            &ep.apps,
            ep.dictation_count,
            ep.ask_count,
            ep.friction_count,
        );
        let apps_json = serde_json::to_string(&ep.apps).unwrap_or_else(|_| "[]".to_string());
        conn.execute(
            "UPDATE work_episodes
             SET started_at_ms = ?1,
                 ended_at_ms = ?2,
                 workspace_project = ?3,
                 apps_json = ?4,
                 title = ?5,
                 event_count = ?6,
                 dictation_count = ?7,
                 ask_count = ?8,
                 friction_count = ?9,
                 flag_count = ?10
             WHERE id = ?11",
            params![
                ep.started_at_ms,
                ep.ended_at_ms,
                ep.workspace_project,
                apps_json,
                ep.title,
                ep.event_count as i64,
                ep.dictation_count as i64,
                ep.ask_count as i64,
                ep.friction_count as i64,
                ep.flag_count as i64,
                ep.id,
            ],
        )?;
        (ep.id.clone(), ep.event_count)
    } else {
        let ep_id = format!("ep-{}", Uuid::new_v4().simple());
        let apps = vec![app_name.clone()];
        let dictation_count = usize::from(is_dictation);
        let ask_count = usize::from(is_ask);
        let friction_count = usize::from(is_friction);
        let flag_count = usize::from(is_flag);
        let title = build_episode_title(
            inferred_project.as_deref(),
            &apps,
            dictation_count,
            ask_count,
            friction_count,
        );
        let apps_json = serde_json::to_string(&apps).unwrap_or_else(|_| "[]".to_string());
        conn.execute(
            "INSERT INTO work_episodes (
                id, started_at_ms, ended_at_ms, workspace_project, primary_app,
                apps_json, title, event_count, dictation_count, ask_count,
                friction_count, flag_count, share_state
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 1, ?8, ?9, ?10, ?11, 'local')",
            params![
                ep_id,
                input.ts_ms,
                input.ts_ms,
                inferred_project,
                app_name,
                apps_json,
                title,
                dictation_count as i64,
                ask_count as i64,
                friction_count as i64,
                flag_count as i64,
            ],
        )?;
        (ep_id, 1)
    };

    let event_id = format!("ev-{}", Uuid::new_v4().simple());
    let mut scrubbed_metadata = input.metadata.clone();
    redact_json_strings(&mut scrubbed_metadata);
    let metadata_json =
        serde_json::to_string(&scrubbed_metadata).unwrap_or_else(|_| "{}".to_string());
    conn.execute(
        "INSERT INTO work_events (
            id, episode_id, seq, ts_ms, kind, source, app_name, window_title,
            context_label, url_domain, url_path, trigger_action, summary, ref_table, ref_id, metadata_json
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
        params![
            event_id,
            episode_id,
            next_seq as i64,
            input.ts_ms,
            input.kind,
            input.source,
            app_name,
            window_title,
            context_label,
            url_domain,
            url_path,
            trigger_action,
            summary,
            input.ref_table,
            input.ref_id,
            metadata_json,
        ],
    )?;

    Ok(episode_id)
}

fn like_pattern(query: Option<&str>) -> Option<String> {
    let trimmed = query.map(str::trim).filter(|s| !s.is_empty())?;
    let escaped = trimmed
        .replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_");
    Some(format!("%{escaped}%"))
}

pub(crate) fn list_work_episodes(
    conn: &Connection,
    share_state: Option<&str>,
    query: Option<&str>,
    limit: usize,
) -> rusqlite::Result<Vec<WorkEpisodeRow>> {
    let clamped = limit.clamp(1, 200) as i64;
    let state_filter = share_state
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"));
    let pattern = like_pattern(query);
    let mut stmt = conn.prepare(
        "SELECT id, started_at_ms, ended_at_ms, workspace_project, primary_app, apps_json,
                title, event_count, dictation_count, ask_count, friction_count, flag_count,
                share_state, user_id
         FROM work_episodes
         WHERE (?1 IS NULL OR share_state = ?1)
           AND (?2 IS NULL
                OR title LIKE ?2 ESCAPE '\\'
                OR primary_app LIKE ?2 ESCAPE '\\'
                OR apps_json LIKE ?2 ESCAPE '\\'
                OR COALESCE(workspace_project, '') LIKE ?2 ESCAPE '\\'
                OR EXISTS (
                    SELECT 1 FROM work_events e
                    WHERE e.episode_id = work_episodes.id
                      AND (e.summary LIKE ?2 ESCAPE '\\'
                           OR COALESCE(e.context_label, '') LIKE ?2 ESCAPE '\\'
                           OR COALESCE(e.url_domain, '') LIKE ?2 ESCAPE '\\')
                ))
         ORDER BY ended_at_ms DESC
         LIMIT ?3",
    )?;
    let rows = stmt.query_map(params![state_filter, pattern, clamped], parse_episode_row)?;
    Ok(rows.flatten().collect())
}

pub(crate) fn list_all_approved_work_episodes(
    conn: &Connection,
) -> rusqlite::Result<Vec<WorkEpisodeRow>> {
    let mut stmt = conn.prepare(
        "SELECT id, started_at_ms, ended_at_ms, workspace_project, primary_app, apps_json,
                title, event_count, dictation_count, ask_count, friction_count, flag_count,
                share_state, user_id
         FROM work_episodes
         WHERE share_state = 'approved'
         ORDER BY ended_at_ms DESC",
    )?;
    let rows = stmt.query_map([], parse_episode_row)?;
    Ok(rows.flatten().collect())
}

/// Loads every `'approved'` work episode together with its ordered `work_events` in just
/// 2 SQL queries (eliminating 2N+1 per-episode queries) so callers can drop the DB lock
/// before running PII scrubbing, hashing, and disk export I/O.
pub(crate) fn load_approved_episode_details(
    conn: &Connection,
) -> rusqlite::Result<Vec<WorkEpisodeDetail>> {
    let episodes = list_all_approved_work_episodes(conn)?;
    if episodes.is_empty() {
        return Ok(Vec::new());
    }
    let mut events_by_ep: std::collections::HashMap<String, Vec<WorkEventRow>> =
        std::collections::HashMap::with_capacity(episodes.len());
    let mut stmt = conn.prepare(
        "SELECT e.id, e.episode_id, e.seq, e.ts_ms, e.kind, e.source, e.app_name, e.window_title,
                e.context_label, e.url_domain, e.trigger_action, e.summary, e.ref_table, e.ref_id, e.metadata_json,
                e.url_path
         FROM work_events e
         INNER JOIN work_episodes ep ON ep.id = e.episode_id
         WHERE ep.share_state = 'approved'
         ORDER BY e.episode_id, e.seq ASC, e.ts_ms ASC",
    )?;
    let rows = stmt.query_map([], parse_event_row)?;
    for ev in rows.flatten() {
        events_by_ep
            .entry(ev.episode_id.clone())
            .or_default()
            .push(ev);
    }
    Ok(episodes
        .into_iter()
        .map(|episode| {
            let events = events_by_ep.remove(&episode.id).unwrap_or_default();
            WorkEpisodeDetail {
                schema_version: 1,
                episode,
                events,
            }
        })
        .collect())
}

pub(crate) fn list_work_events(
    conn: &Connection,
    query: Option<&str>,
    limit: usize,
) -> rusqlite::Result<Vec<WorkEventRow>> {
    let clamped = limit.clamp(1, 200) as i64;
    let pattern = like_pattern(query);
    let mut stmt = conn.prepare(
        "SELECT id, episode_id, seq, ts_ms, kind, source, app_name, window_title,
                context_label, url_domain, trigger_action, summary, ref_table, ref_id, metadata_json,
                url_path
         FROM work_events
         WHERE (?1 IS NULL
                OR app_name LIKE ?1 ESCAPE '\\'
                OR kind LIKE ?1 ESCAPE '\\'
                OR summary LIKE ?1 ESCAPE '\\'
                OR COALESCE(context_label, '') LIKE ?1 ESCAPE '\\'
                OR COALESCE(url_domain, '') LIKE ?1 ESCAPE '\\'
                OR COALESCE(url_path, '') LIKE ?1 ESCAPE '\\')
         ORDER BY ts_ms DESC, seq DESC
         LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![pattern, clamped], parse_event_row)?;
    Ok(rows.flatten().collect())
}

pub(crate) fn get_work_episode_detail(
    conn: &Connection,
    episode_id: &str,
) -> rusqlite::Result<Option<WorkEpisodeDetail>> {
    let Some(episode) = conn
        .query_row(
            "SELECT id, started_at_ms, ended_at_ms, workspace_project, primary_app, apps_json,
                    title, event_count, dictation_count, ask_count, friction_count, flag_count,
                    share_state, user_id
             FROM work_episodes
             WHERE id = ?1",
            params![episode_id],
            parse_episode_row,
        )
        .optional()?
    else {
        return Ok(None);
    };

    let mut stmt = conn.prepare(
        "SELECT id, episode_id, seq, ts_ms, kind, source, app_name, window_title,
                context_label, url_domain, trigger_action, summary, ref_table, ref_id, metadata_json,
                url_path
         FROM work_events
         WHERE episode_id = ?1
         ORDER BY seq ASC, ts_ms ASC",
    )?;
    let events: Vec<WorkEventRow> = stmt
        .query_map(params![episode_id], parse_event_row)?
        .flatten()
        .collect();

    Ok(Some(WorkEpisodeDetail {
        schema_version: 1,
        episode,
        events,
    }))
}

pub(crate) fn update_work_episode_share_state(
    conn: &Connection,
    episode_id: &str,
    share_state: &str,
    user_id: Option<&str>,
) -> rusqlite::Result<bool> {
    let clean_uid = user_id.map(str::trim).filter(|s| !s.is_empty());
    let changed = if share_state == "approved" {
        conn.execute(
            "UPDATE work_episodes
             SET share_state = ?1,
                 user_id = COALESCE(?2, user_id)
             WHERE id = ?3",
            params![share_state, clean_uid, episode_id],
        )?
    } else {
        conn.execute(
            "UPDATE work_episodes SET share_state = ?1 WHERE id = ?2",
            params![share_state, episode_id],
        )?
    };
    Ok(changed > 0)
}

/// Persists a batch of Attention Queue lifecycle transitions into `attention_events`.
pub(crate) fn record_attention_events(
    conn: &Connection,
    entries: &[AttentionHistoryEntry],
) -> rusqlite::Result<usize> {
    if entries.is_empty() {
        return Ok(0);
    }
    let mut stmt = conn.prepare(
        "INSERT INTO attention_events (
            id, ts_ms, action, item_id, dedupe_key, source_label, priority,
            reason, title, preview, detail
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
    )?;
    let mut inserted = 0usize;
    for entry in entries {
        let id = format!("att-{}", Uuid::new_v4().simple());
        let priority_str = match entry.priority {
            AttentionPriority::Blocked => "blocked",
            AttentionPriority::Urgent => "urgent",
            AttentionPriority::Ready => "ready",
            AttentionPriority::Info => "info",
        };
        let dedupe_key = shared_types::redact::redact_secrets_and_pii(&entry.dedupe_key);
        let source_label = shared_types::redact::redact_secrets_and_pii(&entry.source_label);
        let reason = shared_types::redact::redact_secrets_and_pii(&entry.reason);
        let title = shared_types::redact::redact_secrets_and_pii(&entry.title);
        let preview = clip_summary(&shared_types::redact::redact_secrets_and_pii(&entry.preview));
        let detail = entry
            .detail
            .as_deref()
            .map(shared_types::redact::redact_secrets_and_pii);
        stmt.execute(params![
            id,
            entry.ts.timestamp_millis(),
            entry.action,
            entry.item_id,
            dedupe_key,
            source_label,
            priority_str,
            reason,
            title,
            preview,
            detail,
        ])?;
        inserted += 1;
    }
    Ok(inserted)
}

/// Reads the most recent persisted Attention Queue transitions (newest first).
pub(crate) fn list_attention_events(
    conn: &Connection,
    limit: usize,
) -> rusqlite::Result<Vec<AttentionHistoryEntry>> {
    let clamped = limit.clamp(1, 500) as i64;
    let mut stmt = conn.prepare(
        "SELECT ts_ms, action, item_id, dedupe_key, source_label, priority,
                reason, title, preview, detail
         FROM attention_events
         ORDER BY ts_ms DESC
         LIMIT ?1",
    )?;
    let rows = stmt.query_map(params![clamped], |r| {
        let ts_ms: i64 = r.get(0)?;
        let priority_raw: String = r.get(5)?;
        Ok(AttentionHistoryEntry {
            ts: DateTime::<Utc>::from_timestamp_millis(ts_ms).unwrap_or_else(Utc::now),
            action: r.get(1)?,
            item_id: r.get(2)?,
            dedupe_key: r.get(3)?,
            source_label: r.get(4)?,
            priority: AttentionPriority::from_str_loose(&priority_raw),
            reason: r.get(6)?,
            title: r.get(7)?,
            preview: r.get(8)?,
            detail: r.get(9)?,
        })
    })?;
    Ok(rows.flatten().collect())
}

/// Replaces the persisted active/snoozed Attention Queue items with `items`.
///
/// Display fields (`title`, `subtitle`, `reason`, `preview`) are redacted before writing to
/// SQLite while preserving structural routing fields (`id`, `dedupe_key`, `focus_target`,
/// `auto_resolve`, timestamps) so restored items remain jumpable and auto-resolvable.
pub(crate) fn replace_attention_queue_items(
    conn: &Connection,
    items: &[AttentionItem],
) -> rusqlite::Result<usize> {
    conn.execute("DELETE FROM attention_queue_items", [])?;
    if items.is_empty() {
        return Ok(0);
    }
    let mut stmt = conn.prepare(
        "INSERT OR REPLACE INTO attention_queue_items (
            id, dedupe_key, updated_at_ms, expires_at_ms, item_json
        ) VALUES (?1, ?2, ?3, ?4, ?5)",
    )?;
    let mut written = 0usize;
    for raw in items.iter().take(MAX_ATTENTION_ITEMS) {
        let mut item = raw.clone();
        item.title = shared_types::redact::redact_secrets_and_pii(&item.title);
        item.subtitle = item
            .subtitle
            .as_deref()
            .map(shared_types::redact::redact_secrets_and_pii);
        item.reason = shared_types::redact::redact_secrets_and_pii(&item.reason);
        item.preview = shared_types::redact::redact_secrets_and_pii(&item.preview);
        let Ok(item_json) = serde_json::to_string(&item) else {
            continue;
        };
        stmt.execute(params![
            item.id,
            item.dedupe_key,
            item.updated_at.timestamp_millis(),
            item.expires_at.map(|ts| ts.timestamp_millis()),
            item_json,
        ])?;
        written += 1;
    }
    Ok(written)
}

/// Loads all non-expired persisted Attention Queue items (including snoozed ones).
pub(crate) fn load_attention_queue_items(
    conn: &Connection,
    now: DateTime<Utc>,
) -> rusqlite::Result<Vec<AttentionItem>> {
    let now_ms = now.timestamp_millis();
    let limit = MAX_ATTENTION_ITEMS as i64;
    let mut stmt = conn.prepare(
        "SELECT item_json
         FROM attention_queue_items
         WHERE expires_at_ms IS NULL OR expires_at_ms > ?1
         ORDER BY updated_at_ms DESC
         LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![now_ms, limit], |r| r.get::<_, String>(0))?;
    let mut items = Vec::new();
    for raw in rows.flatten() {
        if let Ok(item) = serde_json::from_str::<AttentionItem>(&raw) {
            items.push(item);
        }
    }
    Ok(items)
}

/// Prunes aged `'local'` / `'excluded'` episodes, their events, and aged `attention_events`
/// older than `cutoff_ts_ms`, preserving `'approved'` training/workflow episodes permanently.
pub(crate) fn prune_work_traces(
    conn: &Connection,
    cutoff_ts_ms: i64,
) -> rusqlite::Result<(usize, usize)> {
    let pruned_events = conn.execute(
        "DELETE FROM work_events
         WHERE episode_id IN (
             SELECT id FROM work_episodes
             WHERE share_state != 'approved' AND ended_at_ms < ?1
         )",
        params![cutoff_ts_ms],
    )?;
    let pruned_episodes = conn.execute(
        "DELETE FROM work_episodes
         WHERE share_state != 'approved' AND ended_at_ms < ?1",
        params![cutoff_ts_ms],
    )?;
    let _ = conn.execute(
        "DELETE FROM attention_events WHERE ts_ms < ?1",
        params![cutoff_ts_ms],
    )?;
    let now_ms = Utc::now().timestamp_millis();
    let _ = conn.execute(
        "DELETE FROM attention_queue_items WHERE expires_at_ms IS NOT NULL AND expires_at_ms <= ?1",
        params![now_ms],
    )?;
    Ok((pruned_episodes, pruned_events))
}
