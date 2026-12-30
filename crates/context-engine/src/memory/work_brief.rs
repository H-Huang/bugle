//! Persisted Multi-Day Work Brief (`Projects -> Themes -> Active Threads`) and
//! per-thread Live Catch-Up Cards (`Live Title + What Just Happened + Next Decision`).
//!
//! Designed to be 100% domain-agnostic (zero hardcoded project/repo names), strictly
//! privacy-respecting (persists locally in `memory.db`), and immediately useful at 0 ms
//! via deterministic compilation before any optional background LLM rollup runs.

use anyhow::Result;
use chrono::{DateTime, Local, TimeZone, Utc};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use shared_types::ProjectAlias;
use std::collections::{BTreeMap, HashMap, HashSet};

const WORK_BRIEF_CACHE_KEY: &str = "default";
const DEFAULT_BRIEF_LOOKBACK_DAYS: i64 = 14;
const DEFAULT_BRIEF_MAX_EPISODES: usize = 160;
const HALF_LIFE_MS: f64 = 12.0 * 3600.0 * 1000.0;
const MAX_SNIPPET_CHARS: usize = 110;
const MAX_TITLE_CHARS: usize = 64;
const MAX_LINE_CHARS: usize = 180;
/// Minimum cooldown between consecutive non-generic auto-renames on the same thread (10 minutes).
pub const AUTO_RENAME_COOLDOWN_MS: i64 = 10 * 60 * 1000;
/// Maximum token Jaccard overlap allowed for a non-generic title to be considered a genuine topic pivot.
const AUTO_RENAME_DRIFT_MAX_JACCARD: f64 = 0.40;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct CachedWorkBrief {
    pub generated_at_ms: i64,
    pub source_max_episode_ms: i64,
    pub brief_markdown: String,
    pub alias_fingerprint: String,
    pub is_llm_compiled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ThreadCatchupCard {
    /// Stable thread key (e.g. `"orca:term_123"`, `"orca:agent:abc"`, `"external-agent:antigravity:..."`).
    pub thread_key: String,
    /// Optional window `context_key` for O(1) focus-switch lookup (e.g. `"orca:<wt>|pane:<pane>"`).
    pub context_key: Option<String>,
    /// Source family (`"orca"`, `"antigravity"`, `"claude-code"`, `"codex"`).
    pub source_kind: String,
    /// Human-readable source + workspace subtitle (e.g. `"Orca · Bugle"` or `"Antigravity · computer-hud"`).
    pub display_source: String,
    /// First observed title when Bugle began tracking this thread.
    pub initial_title: String,
    /// Most recently observed raw title from the host app/agent.
    pub observed_title: String,
    /// Fresh 3–6 word topic title derived from the latest turns.
    pub live_title: String,
    /// 1-line summary of what the agent just finished or changed.
    pub what_happened: String,
    /// 1-line summary of what it's waiting on / next user decision.
    pub next_step: String,
    /// Redacted snippet of the user's most recent prompt in this thread ("You asked:").
    #[serde(default)]
    pub last_user_message: Option<String>,
    /// Deterministic hash of the latest turn payload so identical turns are never re-summarized.
    pub last_turn_hash: String,
    /// True once upgraded by an LLM pass (deterministic cards start false and can be upgraded).
    pub is_llm_refined: bool,
    /// Last title Bugle wrote back via Orca/Antigravity auto-rename, if any.
    pub last_auto_renamed_title: Option<String>,
    /// Epoch ms of the most recent Bugle auto-rename on this thread (used for cooldown hysteresis).
    #[serde(default)]
    pub last_auto_renamed_at_ms: Option<i64>,
    /// Exact title replaced by the most recent Bugle auto-rename, so 1-click Revert restores it cleanly.
    #[serde(default)]
    pub previous_title_before_rename: Option<String>,
    /// Set to `true` automatically if the user manually edits or reverts the thread's title.
    pub user_title_locked: bool,
    pub updated_at_ms: i64,
}

/// Compact summary of one active workstream fed into either the deterministic renderer or the
/// background LLM Macro-Rollup prompt.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkstreamSummaryItem {
    pub id: String,
    pub workspace_slug: Option<String>,
    pub project_name: String,
    pub project_mission: String,
    pub label: String,
    pub score: f64,
    pub episode_count: usize,
    pub dictation_count: usize,
    pub ask_count: usize,
    pub last_seen_ms: i64,
    pub apps: Vec<String>,
    pub recent_snippets: Vec<String>,
}

/// Snapshot returned by `build_work_brief_input` for both deterministic rendering and LLM rollup.
#[derive(Debug, Clone)]
pub struct WorkBriefBuildData {
    pub source_max_episode_ms: i64,
    pub episode_count: usize,
    pub workstreams: Vec<WorkstreamSummaryItem>,
    pub recent_meeting_titles: Vec<String>,
}

pub(crate) fn init_work_brief_schema(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS work_brief_cache (
            id TEXT PRIMARY KEY,
            generated_at_ms INTEGER NOT NULL,
            source_max_episode_ms INTEGER NOT NULL,
            brief_markdown TEXT NOT NULL,
            alias_fingerprint TEXT NOT NULL DEFAULT '',
            is_llm_compiled INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS thread_catchup_cards (
            thread_key TEXT PRIMARY KEY,
            context_key TEXT,
            source_kind TEXT NOT NULL,
            display_source TEXT NOT NULL,
            initial_title TEXT NOT NULL,
            observed_title TEXT NOT NULL,
            live_title TEXT NOT NULL,
            what_happened TEXT NOT NULL,
            next_step TEXT NOT NULL,
            last_user_message TEXT,
            last_turn_hash TEXT NOT NULL,
            is_llm_refined INTEGER NOT NULL DEFAULT 0,
            last_auto_renamed_title TEXT,
            last_auto_renamed_at_ms INTEGER,
            previous_title_before_rename TEXT,
            user_title_locked INTEGER NOT NULL DEFAULT 0,
            updated_at_ms INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_thread_catchup_context_key
            ON thread_catchup_cards(context_key, updated_at_ms DESC);
        CREATE INDEX IF NOT EXISTS idx_thread_catchup_updated
            ON thread_catchup_cards(updated_at_ms DESC);",
    )?;
    // Idempotent schema migrations for existing `memory.db` files created before cooldown/revert columns.
    let _ = conn.execute(
        "ALTER TABLE thread_catchup_cards ADD COLUMN last_auto_renamed_at_ms INTEGER",
        [],
    );
    let _ = conn.execute(
        "ALTER TABLE thread_catchup_cards ADD COLUMN previous_title_before_rename TEXT",
        [],
    );
    let _ = conn.execute(
        "ALTER TABLE thread_catchup_cards ADD COLUMN last_user_message TEXT",
        [],
    );
    Ok(())
}

pub fn alias_fingerprint(aliases: &[ProjectAlias]) -> String {
    let mut normalized: Vec<String> = aliases
        .iter()
        .map(|a| {
            format!(
                "{}|{}|{}",
                a.alias.trim().to_ascii_lowercase(),
                a.name.trim(),
                a.mission.trim()
            )
        })
        .filter(|s| !s.starts_with('|'))
        .collect();
    normalized.sort();
    fnv1a_hex(&normalized.join("\n"))
}

pub fn fnv1a_hex(input: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in input.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn truncate_clean(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let cut: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{}…", cut.trim_end())
}

fn normalize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_matches('-').to_string()
}

fn is_generic_host_app(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "" | "orca"
            | "terminal"
            | "iterm"
            | "iterm2"
            | "warp"
            | "ghostty"
            | "kitty"
            | "wezterm"
            | "alacritty"
            | "google chrome"
            | "chrome"
            | "safari"
            | "arc"
            | "firefox"
            | "brave browser"
            | "finder"
            | "system settings"
            | "electron"
            | "bugle"
            | "bugle debug"
            | "computer hud"
    )
}

/// Returns `true` when `title` is an empty/placeholder/generic tab or pane label
/// (e.g. `"New Chat"`, `"zsh"`, `"codex"`, `"terminal"`) that should be upgraded promptly
/// once an LLM topic title is available.
pub fn is_generic_thread_title(title: &str) -> bool {
    let low = title.trim().to_ascii_lowercase();
    if low.is_empty() || is_generic_host_app(&low) {
        return true;
    }
    matches!(
        low.as_str(),
        "new chat"
            | "new thread"
            | "new conversation"
            | "new session"
            | "new tab"
            | "untitled"
            | "untitled chat"
            | "untitled thread"
            | "untitled conversation"
            | "chat"
            | "thread"
            | "conversation"
            | "session"
            | "agent"
            | "pane"
            | "bash"
            | "zsh"
            | "sh"
            | "fish"
            | "shell"
            | "claude"
            | "claude code"
            | "codex"
            | "antigravity"
            | "cursor"
            | "windsurf"
            | "opencode"
            | "gemini"
    )
}

fn resolve_project_display(
    raw_workspace: Option<&str>,
    aliases: &[ProjectAlias],
) -> (Option<String>, String, String) {
    let slug = raw_workspace
        .map(str::trim)
        .filter(|s| !s.is_empty() && !is_generic_host_app(s))
        .map(str::to_string);
    if let Some(ref raw) = slug {
        let low = raw.to_ascii_lowercase();
        let norm = normalize_slug(raw);
        for pin in aliases {
            let pin_alias = pin.alias.trim();
            if pin_alias.is_empty() || pin.name.trim().is_empty() {
                continue;
            }
            if pin_alias.eq_ignore_ascii_case(&low) || normalize_slug(pin_alias) == norm {
                return (
                    Some(raw.clone()),
                    pin.name.trim().to_string(),
                    pin.mission.trim().to_string(),
                );
            }
        }
        return (Some(raw.clone()), raw.clone(), String::new());
    }
    (None, "General / Cross-App".to_string(), String::new())
}

fn clean_workstream_label(
    workspace_project: Option<&str>,
    primary_app: &str,
    raw_title: &str,
) -> String {
    let mut cleaned = raw_title.trim().to_string();
    // Strip leading "<app> · " or "<app> — " noise if already known.
    for sep in [" · ", " — ", " - "] {
        if let Some((head, tail)) = cleaned.split_once(sep) {
            if head.trim().eq_ignore_ascii_case(primary_app.trim()) && !tail.trim().is_empty() {
                cleaned = tail.trim().to_string();
            }
        }
    }
    // Strip leading "<workspace> / <branch> · " when followed by a cleaner thread topic.
    if let Some(ws) = workspace_project.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some((head, tail)) = cleaned.split_once(" · ") {
            if head.to_ascii_lowercase().starts_with(&ws.to_ascii_lowercase())
                && !tail.trim().is_empty()
            {
                cleaned = tail.trim().to_string();
            }
        }
    }
    let cleaned = truncate_clean(&cleaned, 72);
    if cleaned.is_empty() {
        workspace_project
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(primary_app)
            .to_string()
    } else {
        cleaned
    }
}

/// Aggregates up to `DEFAULT_BRIEF_LOOKBACK_DAYS` of `work_episodes`, substantive `work_events`,
/// and recent `transcript_sessions` into ranked, alias-resolved workstreams.
pub(crate) fn build_work_brief_data(
    conn: &Connection,
    aliases: &[ProjectAlias],
    since_minutes: Option<u32>,
    now_ms: i64,
) -> Result<WorkBriefBuildData> {
    let lookback_ms = since_minutes
        .map(|m| i64::from(m.max(15)) * 60_000)
        .unwrap_or(DEFAULT_BRIEF_LOOKBACK_DAYS * 24 * 3600 * 1000);
    let cutoff_ms = now_ms.saturating_sub(lookback_ms);

    let mut ep_stmt = conn.prepare(
        "SELECT id, started_at_ms, ended_at_ms, workspace_project, primary_app, apps_json, title,
                event_count, dictation_count, ask_count, friction_count, flag_count
         FROM work_episodes
         WHERE ended_at_ms >= ?1
         ORDER BY ended_at_ms DESC
         LIMIT ?2",
    )?;
    struct EpRec {
        id: String,
        ended_at_ms: i64,
        workspace_project: Option<String>,
        primary_app: String,
        apps: Vec<String>,
        title: String,
        event_count: usize,
        dictation_count: usize,
        ask_count: usize,
        flag_count: usize,
    }
    let episodes: Vec<EpRec> = ep_stmt
        .query_map(params![cutoff_ms, DEFAULT_BRIEF_MAX_EPISODES as i64], |r| {
            let apps_json: String = r.get(5)?;
            let apps: Vec<String> = serde_json::from_str(&apps_json).unwrap_or_default();
            Ok(EpRec {
                id: r.get(0)?,
                ended_at_ms: r.get(2)?,
                workspace_project: r.get(3)?,
                primary_app: r.get(4)?,
                apps,
                title: r.get(6)?,
                event_count: r.get::<_, i64>(7).unwrap_or(0).max(0) as usize,
                dictation_count: r.get::<_, i64>(8).unwrap_or(0).max(0) as usize,
                ask_count: r.get::<_, i64>(9).unwrap_or(0).max(0) as usize,
                flag_count: r.get::<_, i64>(11).unwrap_or(0).max(0) as usize,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    let source_max_episode_ms = episodes.first().map(|e| e.ended_at_ms).unwrap_or(0);
    let episode_count = episodes.len();

    // Fetch substantive user utterances (`dictation`, `ask`, `anchor_qa`, `call`, `flag`) in window
    // in a single bounded SQL query (O(1) queries instead of N+1).
    let mut snippets_by_ep: HashMap<String, Vec<String>> = HashMap::new();
    let mut ev_stmt = conn.prepare(
        "SELECT episode_id, kind, summary
         FROM work_events
         WHERE ts_ms >= ?1 AND kind IN ('dictation', 'ask', 'anchor_qa', 'flag', 'call')
         ORDER BY ts_ms DESC
         LIMIT 500",
    )?;
    let ev_rows = ev_stmt.query_map(params![cutoff_ms], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
        ))
    })?;
    for row in ev_rows.flatten() {
        let (ep_id, _kind, summary) = row;
        let clean = truncate_clean(&summary, MAX_SNIPPET_CHARS);
        if clean.chars().count() < 10 {
            continue;
        }
        let entry = snippets_by_ep.entry(ep_id).or_default();
        if entry.len() < 3 && !entry.iter().any(|s| s.eq_ignore_ascii_case(&clean)) {
            entry.push(clean);
        }
    }

    // Recent meeting/transcript titles (ignore trivial/empty).
    let mut recent_meeting_titles: Vec<String> = Vec::new();
    if let Ok(mut tr_stmt) = conn.prepare(
        "SELECT title, duration_secs
         FROM transcript_sessions
         WHERE ended_at_ms >= ?1 AND word_count >= 25
         ORDER BY ended_at_ms DESC
         LIMIT 6",
    ) {
        if let Ok(rows) = tr_stmt.query_map(params![cutoff_ms], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1).unwrap_or(0)))
        }) {
            for (title, secs) in rows.flatten() {
                let t = truncate_clean(&title, 64);
                if !t.is_empty() {
                    let mins = (secs / 60).max(1);
                    recent_meeting_titles.push(format!("{t} ({mins}m)"));
                }
            }
        }
    }

    // Fold episodes into canonical workstreams with half-life decayed priority.
    struct Acc {
        id: String,
        workspace_slug: Option<String>,
        project_name: String,
        project_mission: String,
        label: String,
        score: f64,
        episode_count: usize,
        dictation_count: usize,
        ask_count: usize,
        last_seen_ms: i64,
        apps: Vec<String>,
        snippets: Vec<String>,
    }

    let mut by_ws: HashMap<String, Acc> = HashMap::new();
    for ep in episodes {
        let (ws_slug, proj_name, proj_mission) =
            resolve_project_display(ep.workspace_project.as_deref(), aliases);
        let label = clean_workstream_label(ws_slug.as_deref(), &ep.primary_app, &ep.title);
        let proj_key = normalize_slug(&proj_name);
        let label_key = normalize_slug(&label);
        let ws_id = if proj_key.is_empty() {
            format!("general::{}", if label_key.is_empty() { "session" } else { &label_key })
        } else {
            format!("{proj_key}::{}", if label_key.is_empty() { "main" } else { &label_key })
        };

        let age_ms = (now_ms - ep.ended_at_ms).max(0) as f64;
        let decay = 0.5_f64.powf(age_ms / HALF_LIFE_MS);
        let raw_weight = (ep.dictation_count as f64) * 3.0
            + (ep.ask_count as f64) * 2.5
            + (ep.flag_count as f64) * 2.0
            + (ep.event_count.min(20) as f64) * 0.35;
        let delta_score = raw_weight.max(0.25) * decay;

        let acc = by_ws.entry(ws_id.clone()).or_insert_with(|| Acc {
            id: ws_id,
            workspace_slug: ws_slug.clone(),
            project_name: proj_name.clone(),
            project_mission: proj_mission.clone(),
            label: label.clone(),
            score: 0.0,
            episode_count: 0,
            dictation_count: 0,
            ask_count: 0,
            last_seen_ms: ep.ended_at_ms,
            apps: Vec::new(),
            snippets: Vec::new(),
        });
        acc.score += delta_score;
        acc.episode_count += 1;
        acc.dictation_count += ep.dictation_count;
        acc.ask_count += ep.ask_count;
        if ep.ended_at_ms > acc.last_seen_ms {
            acc.last_seen_ms = ep.ended_at_ms;
        }
        for app in ep.apps.into_iter().chain(std::iter::once(ep.primary_app)) {
            let a = app.trim();
            if !a.is_empty()
                && acc.apps.len() < 4
                && !acc.apps.iter().any(|x| x.eq_ignore_ascii_case(a))
            {
                acc.apps.push(a.to_string());
            }
        }
        if let Some(snips) = snippets_by_ep.get(&ep.id) {
            for s in snips {
                if acc.snippets.len() < 2 && !acc.snippets.iter().any(|x| x.eq_ignore_ascii_case(s))
                {
                    acc.snippets.push(s.clone());
                }
            }
        }
    }

    let mut workstreams: Vec<WorkstreamSummaryItem> = by_ws
        .into_values()
        .map(|a| WorkstreamSummaryItem {
            id: a.id,
            workspace_slug: a.workspace_slug,
            project_name: a.project_name,
            project_mission: a.project_mission,
            label: a.label,
            score: (a.score * 100.0).round() / 100.0,
            episode_count: a.episode_count,
            dictation_count: a.dictation_count,
            ask_count: a.ask_count,
            last_seen_ms: a.last_seen_ms,
            apps: a.apps,
            recent_snippets: a.snippets,
        })
        .collect();

    workstreams.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.last_seen_ms.cmp(&a.last_seen_ms))
    });
    workstreams.truncate(28);

    Ok(WorkBriefBuildData {
        source_max_episode_ms,
        episode_count,
        workstreams,
        recent_meeting_titles,
    })
}

fn format_relative_age(ts_ms: i64, now_ms: i64) -> String {
    let diff_secs = ((now_ms - ts_ms) / 1000).max(0);
    if diff_secs < 120 {
        "just now".to_string()
    } else if diff_secs < 3600 {
        format!("{}m ago", diff_secs / 60)
    } else if diff_secs < 48 * 3600 {
        format!("{}h ago", diff_secs / 3600)
    } else {
        let days = diff_secs / (24 * 3600);
        let dt: DateTime<Local> = Utc
            .timestamp_millis_opt(ts_ms)
            .single()
            .unwrap_or_else(Utc::now)
            .with_timezone(&Local);
        format!("{days}d ago ({})", dt.format("%b %d"))
    }
}

/// Renders a crisp 0-ms deterministic `Projects -> Active Threads (+ verbatim snippets)` brief.
pub fn render_deterministic_work_brief(
    data: &WorkBriefBuildData,
    now_ms: i64,
    max_chars: usize,
) -> Option<String> {
    if data.workstreams.is_empty() {
        return None;
    }

    // Group substantive workstreams by project, preserving ranked order.
    let mut by_proj: BTreeMap<String, Vec<&WorkstreamSummaryItem>> = BTreeMap::new();
    let mut proj_scores: HashMap<String, f64> = HashMap::new();
    let mut proj_missions: HashMap<String, String> = HashMap::new();

    for ws in &data.workstreams {
        // Keep substantive threads (or top threads if all are passive browsing).
        by_proj.entry(ws.project_name.clone()).or_default().push(ws);
        *proj_scores.entry(ws.project_name.clone()).or_insert(0.0) += ws.score;
        if !ws.project_mission.is_empty() {
            proj_missions
                .entry(ws.project_name.clone())
                .or_insert_with(|| ws.project_mission.clone());
        }
    }

    let mut proj_order: Vec<(String, f64)> = proj_scores.into_iter().collect();
    proj_order.sort_by(|a, b| {
        let a_gen = a.0 == "General / Cross-App";
        let b_gen = b.0 == "General / Cross-App";
        a_gen
            .cmp(&b_gen)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut out = String::from("[Multi-Day Work Brief]\n");
    for (proj_name, _) in proj_order.into_iter().take(5) {
        let Some(items) = by_proj.get(&proj_name) else {
            continue;
        };
        let mission_part = proj_missions
            .get(&proj_name)
            .map(|m| format!(" — {m}"))
            .unwrap_or_default();
        let header = format!("## {proj_name}{mission_part}\n");
        if out.len() + header.len() > max_chars {
            break;
        }
        out.push_str(&header);

        for ws in items.iter().take(4) {
            let age = format_relative_age(ws.last_seen_ms, now_ms);
            let mut stats = Vec::new();
            if ws.dictation_count > 0 {
                stats.push(format!("{} voice", ws.dictation_count));
            }
            if ws.ask_count > 0 {
                stats.push(format!("{} ask", ws.ask_count));
            }
            if stats.is_empty() {
                stats.push(format!("{} sessions", ws.episode_count));
            }
            let snip = ws
                .recent_snippets
                .first()
                .map(|s| format!(" — \"{}\"", truncate_clean(s, 88)))
                .unwrap_or_default();
            let line = format!(
                "- {} ({}, {}){}\n",
                ws.label,
                age,
                stats.join(", "),
                snip
            );
            if out.len() + line.len() > max_chars {
                break;
            }
            out.push_str(&line);
        }
    }

    if !data.recent_meeting_titles.is_empty() {
        let line = format!(
            "Recent meetings/calls: {}\n",
            data.recent_meeting_titles.join(" · ")
        );
        if out.len() + line.len() <= max_chars {
            out.push_str(&line);
        }
    }

    Some(out.trim_end().to_string())
}

/// Validates and renders the strict JSON output of the background LLM Work Brief Macro-Rollup.
/// Enforces grounded project names (respecting user `ProjectAlias` pins) and deduplicates
/// near-identical theme titles within each project.
pub fn parse_and_render_llm_work_brief(
    raw_llm_output: &str,
    data: &WorkBriefBuildData,
    aliases: &[ProjectAlias],
    now_ms: i64,
    max_chars: usize,
) -> Option<String> {
    let json_str = extract_json_object(raw_llm_output)?;
    let val: serde_json::Value = serde_json::from_str(&json_str).ok()?;
    let raw_projects = val.get("projects")?.as_array()?;
    if raw_projects.is_empty() {
        return None;
    }

    // Index workstreams by idx so we can attach 1 verbatim recent snippet per theme cleanly!
    let ws_by_idx: HashMap<usize, &WorkstreamSummaryItem> =
        data.workstreams.iter().enumerate().collect();

    let mut out = String::from("[Multi-Day Work Brief]\n");
    let mut rendered_projects = 0usize;

    for proj in raw_projects.iter().take(5) {
        let raw_name = proj
            .get("name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");
        if raw_name.is_empty() || is_generic_host_app(raw_name) {
            continue;
        }
        // Apply user alias pin authority if the LLM echoed a raw folder slug.
        let alias_match = aliases.iter().find(|a| {
            !a.alias.trim().is_empty()
                && !a.name.trim().is_empty()
                && (a.alias.trim().eq_ignore_ascii_case(raw_name)
                    || a.name.trim().eq_ignore_ascii_case(raw_name)
                    || normalize_slug(&a.alias) == normalize_slug(raw_name))
        });
        let canonical_name = alias_match
            .map(|a| a.name.trim().to_string())
            .unwrap_or_else(|| truncate_clean(raw_name, 60));
        let mission = alias_match
            .map(|a| a.mission.trim().to_string())
            .filter(|m| !m.is_empty())
            .or_else(|| {
                proj.get("mission")
                    .and_then(|v| v.as_str())
                    .map(|s| truncate_clean(s, 120))
                    .filter(|s| !s.is_empty())
            });

        let header = match mission {
            Some(m) => format!("## {canonical_name} — {m}\n"),
            None => format!("## {canonical_name}\n"),
        };
        if out.len() + header.len() > max_chars {
            break;
        }
        out.push_str(&header);
        rendered_projects += 1;

        let mut seen_theme_tokens: Vec<HashSet<String>> = Vec::new();
        if let Some(themes) = proj.get("themes").and_then(|v| v.as_array()) {
            for theme in themes.iter().take(5) {
                let tname = theme
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(|s| truncate_clean(s, 64))
                    .unwrap_or_default();
                if tname.is_empty() {
                    continue;
                }
                let t_toks = theme_tokens(&tname);
                if seen_theme_tokens
                    .iter()
                    .any(|prev| token_jaccard(prev, &t_toks) >= 0.48)
                {
                    continue;
                }
                seen_theme_tokens.push(t_toks);

                let status = theme
                    .get("status")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| matches!(*s, "active" | "blocked" | "done"))
                    .unwrap_or("active");
                let summary = theme
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .map(|s| truncate_clean(s, 140))
                    .unwrap_or_default();

                // Attach freshest verbatim snippet & age from referenced workstream indices.
                let mut freshest_ts = 0i64;
                let mut best_snip: Option<String> = None;
                if let Some(idxs) = theme.get("ws_indices").and_then(|v| v.as_array()) {
                    for iv in idxs {
                        if let Some(idx) = iv.as_u64().map(|n| n as usize) {
                            if let Some(ws) = ws_by_idx.get(&idx) {
                                if ws.last_seen_ms > freshest_ts {
                                    freshest_ts = ws.last_seen_ms;
                                    if let Some(s) = ws.recent_snippets.first() {
                                        best_snip = Some(s.clone());
                                    }
                                }
                            }
                        }
                    }
                }
                let age_tag = if freshest_ts > 0 {
                    format!(", {}", format_relative_age(freshest_ts, now_ms))
                } else {
                    String::new()
                };
                let snip_part = best_snip
                    .map(|s| format!(" (recent: \"{}\")", truncate_clean(&s, 72)))
                    .unwrap_or_default();
                let line = if summary.is_empty() {
                    format!("- [{status}{age_tag}] {tname}{snip_part}\n")
                } else {
                    format!("- [{status}{age_tag}] {tname}: {summary}{snip_part}\n")
                };
                if out.len() + line.len() > max_chars {
                    break;
                }
                out.push_str(&line);
            }
        }
    }

    if rendered_projects == 0 {
        return None;
    }

    if !data.recent_meeting_titles.is_empty() {
        let line = format!(
            "Recent meetings/calls: {}\n",
            data.recent_meeting_titles.join(" · ")
        );
        if out.len() + line.len() <= max_chars {
            out.push_str(&line);
        }
    }

    Some(out.trim_end().to_string())
}

pub(crate) fn load_cached_work_brief(conn: &Connection) -> Result<Option<CachedWorkBrief>> {
    conn.query_row(
        "SELECT generated_at_ms, source_max_episode_ms, brief_markdown, alias_fingerprint, is_llm_compiled
         FROM work_brief_cache
         WHERE id = ?1",
        params![WORK_BRIEF_CACHE_KEY],
        |r| {
            Ok(CachedWorkBrief {
                generated_at_ms: r.get(0)?,
                source_max_episode_ms: r.get(1)?,
                brief_markdown: r.get(2)?,
                alias_fingerprint: r.get(3)?,
                is_llm_compiled: r.get::<_, i64>(4).unwrap_or(0) != 0,
            })
        },
    )
    .optional()
    .map_err(Into::into)
}

pub(crate) fn save_cached_work_brief(conn: &Connection, brief: &CachedWorkBrief) -> Result<()> {
    let brief_markdown = shared_types::redact::redact_secrets_and_pii(&brief.brief_markdown);
    conn.execute(
        "INSERT INTO work_brief_cache (
            id, generated_at_ms, source_max_episode_ms, brief_markdown, alias_fingerprint, is_llm_compiled
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT(id) DO UPDATE SET
            generated_at_ms = excluded.generated_at_ms,
            source_max_episode_ms = excluded.source_max_episode_ms,
            brief_markdown = excluded.brief_markdown,
            alias_fingerprint = excluded.alias_fingerprint,
            is_llm_compiled = excluded.is_llm_compiled",
        params![
            WORK_BRIEF_CACHE_KEY,
            brief.generated_at_ms,
            brief.source_max_episode_ms,
            brief_markdown,
            brief.alias_fingerprint,
            i64::from(brief.is_llm_compiled),
        ],
    )?;
    Ok(())
}

// ============================================================================
// Thread Catch-Up Cards & Safe Auto-Rename Guards
// ============================================================================

fn theme_tokens(text: &str) -> HashSet<String> {
    const STOP: &[&str] = &[
        "and", "the", "for", "with", "from", "into", "that", "this", "your", "work", "thread",
    ];
    text.to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 3 && !STOP.contains(t))
        .map(str::to_string)
        .collect()
}

pub fn token_jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Extracts the first balanced JSON object `{...}` from an LLM response (handling optional ```json fences).
pub fn extract_json_object(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|s| s.trim_end().strip_suffix("```").unwrap_or(s))
        .unwrap_or(trimmed)
        .trim();
    let start = stripped.find('{')?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    for (rel_idx, ch) in stripped[start..].char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(stripped[start..=start + rel_idx].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

/// Deterministic 0-ms 3-line Thread Catch-Up Card from the latest agent message & reason.
#[allow(clippy::too_many_arguments)]
pub fn build_deterministic_thread_card(
    thread_key: &str,
    context_key: Option<String>,
    source_kind: &str,
    display_source: &str,
    observed_title: &str,
    last_user_message: Option<&str>,
    last_assistant_message: &str,
    reason: &str,
    now_ms: i64,
) -> ThreadCatchupCard {
    let observed_title = shared_types::redact::redact_secrets_and_pii(observed_title);
    let last_user_message = last_user_message
        .map(shared_types::redact::redact_secrets_and_pii)
        .map(|s| truncate_clean(&s, MAX_LINE_CHARS))
        .filter(|s| !s.is_empty());
    let last_assistant_message =
        shared_types::redact::redact_secrets_and_pii(last_assistant_message);
    let reason = shared_types::redact::redact_secrets_and_pii(reason);
    let context_key = context_key
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii);
    let clean_observed = truncate_clean(&observed_title, MAX_TITLE_CHARS);
    let cleaned_lines: Vec<String> = last_assistant_message
        .lines()
        .map(|l| {
            l.trim()
                .trim_start_matches(['#', '-', '*', '>', '`'])
                .trim()
        })
        .filter(|l| {
            let len = l.chars().count();
            len >= 12
                && !l.starts_with("```")
                && !l.starts_with('|')
                && !l.starts_with("http://")
                && !l.starts_with("https://")
        })
        .map(|l| truncate_clean(l, MAX_LINE_CHARS))
        .collect();

    let what_happened = cleaned_lines
        .first()
        .cloned()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            let fallback = truncate_clean(&last_assistant_message, MAX_LINE_CHARS);
            if fallback.is_empty() {
                format!("{display_source} finished its latest turn.")
            } else {
                fallback
            }
        });

    let next_step = cleaned_lines
        .iter()
        .rev()
        .find(|l| l.ends_with('?') || l.to_ascii_lowercase().contains("want me to") || l.to_ascii_lowercase().contains("should i") || l.to_ascii_lowercase().contains("which "))
        .cloned()
        .unwrap_or_else(|| {
            let r = reason.trim();
            if r.is_empty() {
                "Ready for your review or next instruction.".to_string()
            } else {
                format!("{r} — review latest output and reply.")
            }
        });

    let live_title = if clean_observed.is_empty() {
        truncate_clean(&what_happened, 48)
    } else {
        clean_observed.clone()
    };

    let turn_hash = fnv1a_hex(&format!("{reason}\n{last_assistant_message}"));

    ThreadCatchupCard {
        thread_key: thread_key.to_string(),
        context_key,
        source_kind: source_kind.to_string(),
        display_source: display_source.to_string(),
        initial_title: clean_observed.clone(),
        observed_title: clean_observed,
        live_title,
        what_happened,
        next_step,
        last_user_message,
        last_turn_hash: turn_hash,
        is_llm_refined: false,
        last_auto_renamed_title: None,
        last_auto_renamed_at_ms: None,
        previous_title_before_rename: None,
        user_title_locked: false,
        updated_at_ms: now_ms,
    }
}

/// Parses strict JSON `{"live_title": "...", "what_happened": "...", "next_step": "..."}`
/// returned by the background LLM thread catch-up pass.
pub fn parse_llm_thread_card_json(raw: &str) -> Option<(String, String, String)> {
    let json_str = extract_json_object(raw)?;
    let val: serde_json::Value = serde_json::from_str(&json_str).ok()?;
    let live_title = val
        .get("live_title")
        .or_else(|| val.get("liveTitle"))
        .and_then(|v| v.as_str())
        .map(|s| truncate_clean(s, MAX_TITLE_CHARS))
        .filter(|s| s.chars().count() >= 4)?;
    let what_happened = val
        .get("what_happened")
        .or_else(|| val.get("whatHappened"))
        .and_then(|v| v.as_str())
        .map(|s| truncate_clean(s, MAX_LINE_CHARS))
        .filter(|s| s.chars().count() >= 8)?;
    let next_step = val
        .get("next_step")
        .or_else(|| val.get("nextStep"))
        .and_then(|v| v.as_str())
        .map(|s| truncate_clean(s, MAX_LINE_CHARS))
        .filter(|s| s.chars().count() >= 6)?;
    Some((live_title, what_happened, next_step))
}

/// Pure policy check deciding whether Bugle should programmatically rename an Orca/Antigravity
/// thread to `card.live_title`.
///
/// Guarantees:
/// - NEVER overwrites a title manually edited or reverted by the user (`user_title_locked`).
/// - Requires an LLM-refined title (never renames tabs using a rough deterministic heuristic).
/// - Generic placeholder titles (`"New Chat"`, `"zsh"`, `"codex"`, etc.) upgrade promptly.
/// - Non-generic titles enforce both a 10-minute per-thread cooldown (`AUTO_RENAME_COOLDOWN_MS`)
///   and strict drift hysteresis (`Jaccard < 0.40`) so tabs never suffer turn-by-turn title churn.
pub fn should_auto_rename_thread(card: &ThreadCatchupCard, now_ms: i64) -> bool {
    if card.user_title_locked || !card.is_llm_refined {
        return false;
    }
    let candidate = card.live_title.trim();
    if candidate.len() < 6 || candidate.len() > MAX_TITLE_CHARS {
        return false;
    }
    let word_count = candidate.split_whitespace().count();
    if !(2..=9).contains(&word_count) {
        return false;
    }
    if is_generic_thread_title(candidate) {
        return false;
    }
    if card
        .last_auto_renamed_title
        .as_deref()
        .is_some_and(|prev| prev.trim().eq_ignore_ascii_case(candidate))
    {
        return false;
    }
    let observed = card.observed_title.trim();
    if observed.eq_ignore_ascii_case(candidate) {
        return false;
    }
    if !is_generic_thread_title(observed) {
        if let Some(last_ts) = card.last_auto_renamed_at_ms {
            if now_ms.saturating_sub(last_ts) < AUTO_RENAME_COOLDOWN_MS {
                return false;
            }
        }
        let obs_toks = theme_tokens(observed);
        let cand_toks = theme_tokens(candidate);
        if !obs_toks.is_empty() && token_jaccard(&obs_toks, &cand_toks) >= AUTO_RENAME_DRIFT_MAX_JACCARD {
            return false;
        }
    }
    true
}

/// Upserts a `ThreadCatchupCard`, preserving `initial_title`, auto-rename history, and
/// automatically detecting if the user manually renamed the thread outside Bugle.
pub(crate) fn upsert_thread_catchup_card(
    conn: &Connection,
    mut card: ThreadCatchupCard,
) -> Result<ThreadCatchupCard> {
    card.context_key = card
        .context_key
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii);
    card.display_source = shared_types::redact::redact_secrets_and_pii(&card.display_source);
    card.initial_title = shared_types::redact::redact_secrets_and_pii(&card.initial_title);
    card.observed_title = shared_types::redact::redact_secrets_and_pii(&card.observed_title);
    card.live_title = shared_types::redact::redact_secrets_and_pii(&card.live_title);
    card.what_happened = shared_types::redact::redact_secrets_and_pii(&card.what_happened);
    card.next_step = shared_types::redact::redact_secrets_and_pii(&card.next_step);
    card.last_user_message = card
        .last_user_message
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii)
        .map(|s| truncate_clean(&s, MAX_LINE_CHARS))
        .filter(|s| !s.is_empty());
    card.last_auto_renamed_title = card
        .last_auto_renamed_title
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii);
    card.previous_title_before_rename = card
        .previous_title_before_rename
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii);
    if let Some(existing) = get_thread_catchup_card(conn, &card.thread_key)? {
        card.initial_title = existing.initial_title.clone();
        if card.last_auto_renamed_title.is_none() {
            card.last_auto_renamed_title = existing.last_auto_renamed_title.clone();
        }
        if card.last_auto_renamed_at_ms.is_none() {
            card.last_auto_renamed_at_ms = existing.last_auto_renamed_at_ms;
        }
        if card.previous_title_before_rename.is_none() {
            card.previous_title_before_rename = existing.previous_title_before_rename.clone();
        }
        if card.last_user_message.is_none() {
            card.last_user_message = existing.last_user_message.clone();
        }
        let obs = card.observed_title.trim();
        let user_edited = !obs.is_empty()
            && !obs.eq_ignore_ascii_case(existing.initial_title.trim())
            && !obs.eq_ignore_ascii_case(existing.observed_title.trim())
            && existing
                .last_auto_renamed_title
                .as_deref()
                .map(|r| !obs.eq_ignore_ascii_case(r.trim()))
                .unwrap_or(true);
        card.user_title_locked = existing.user_title_locked || card.user_title_locked || user_edited;
        // Never downgrade an LLM-refined card for the SAME turn back to a deterministic one.
        if existing.is_llm_refined
            && !card.is_llm_refined
            && existing.last_turn_hash == card.last_turn_hash
        {
            card.live_title = existing.live_title;
            card.what_happened = existing.what_happened;
            card.next_step = existing.next_step;
            card.is_llm_refined = true;
        }
    }

    conn.execute(
        "INSERT INTO thread_catchup_cards (
            thread_key, context_key, source_kind, display_source,
            initial_title, observed_title, live_title, what_happened, next_step,
            last_user_message, last_turn_hash, is_llm_refined, last_auto_renamed_title,
            last_auto_renamed_at_ms, previous_title_before_rename,
            user_title_locked, updated_at_ms
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)
         ON CONFLICT(thread_key) DO UPDATE SET
            context_key = COALESCE(excluded.context_key, thread_catchup_cards.context_key),
            source_kind = excluded.source_kind,
            display_source = excluded.display_source,
            initial_title = excluded.initial_title,
            observed_title = excluded.observed_title,
            live_title = excluded.live_title,
            what_happened = excluded.what_happened,
            next_step = excluded.next_step,
            last_user_message = COALESCE(excluded.last_user_message, thread_catchup_cards.last_user_message),
            last_turn_hash = excluded.last_turn_hash,
            is_llm_refined = excluded.is_llm_refined,
            last_auto_renamed_title = excluded.last_auto_renamed_title,
            last_auto_renamed_at_ms = excluded.last_auto_renamed_at_ms,
            previous_title_before_rename = excluded.previous_title_before_rename,
            user_title_locked = excluded.user_title_locked,
            updated_at_ms = excluded.updated_at_ms",
        params![
            card.thread_key,
            card.context_key,
            card.source_kind,
            card.display_source,
            card.initial_title,
            card.observed_title,
            card.live_title,
            card.what_happened,
            card.next_step,
            card.last_user_message,
            card.last_turn_hash,
            i64::from(card.is_llm_refined),
            card.last_auto_renamed_title,
            card.last_auto_renamed_at_ms,
            card.previous_title_before_rename,
            i64::from(card.user_title_locked),
            card.updated_at_ms,
        ],
    )?;

    // Keep table bounded to the 120 freshest threads.
    conn.execute(
        "DELETE FROM thread_catchup_cards
         WHERE thread_key NOT IN (
            SELECT thread_key FROM thread_catchup_cards ORDER BY updated_at_ms DESC LIMIT 120
         )",
        [],
    )?;

    Ok(card)
}

pub(crate) fn record_thread_auto_rename(
    conn: &Connection,
    thread_key: &str,
    previous_title: &str,
    new_title: &str,
    now_ms: i64,
) -> Result<()> {
    let prev_clean = shared_types::redact::redact_secrets_and_pii(previous_title.trim());
    let new_clean = shared_types::redact::redact_secrets_and_pii(new_title.trim());
    conn.execute(
        "UPDATE thread_catchup_cards
         SET previous_title_before_rename = COALESCE(NULLIF(?2, ''), observed_title),
             last_auto_renamed_title = ?3,
             last_auto_renamed_at_ms = ?4,
             observed_title = ?3
         WHERE thread_key = ?1",
        params![thread_key, prev_clean, new_clean, now_ms],
    )?;
    Ok(())
}

/// Reverts the most recent Bugle auto-rename on `thread_key`, restoring its pre-rename title
/// and permanently locking `user_title_locked = true` so Bugle never auto-renames it again.
pub(crate) fn revert_thread_auto_rename(
    conn: &Connection,
    thread_key: &str,
) -> Result<Option<ThreadCatchupCard>> {
    let Some(existing) = get_thread_catchup_card(conn, thread_key)? else {
        return Ok(None);
    };
    let restored = existing
        .previous_title_before_rename
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let init = existing.initial_title.trim();
            if init.is_empty() {
                None
            } else {
                Some(init)
            }
        })
        .unwrap_or_else(|| existing.observed_title.trim())
        .to_string();

    conn.execute(
        "UPDATE thread_catchup_cards
         SET observed_title = ?2,
             live_title = ?2,
             last_auto_renamed_title = NULL,
             last_auto_renamed_at_ms = NULL,
             previous_title_before_rename = NULL,
             user_title_locked = 1
         WHERE thread_key = ?1",
        params![thread_key, restored],
    )?;
    get_thread_catchup_card(conn, thread_key)
}

pub(crate) fn record_thread_user_prompt_by_context_key(
    conn: &Connection,
    context_key: &str,
    prompt: &str,
) -> Result<()> {
    let ctx = shared_types::redact::redact_secrets_and_pii(context_key.trim());
    let clean_prompt = truncate_clean(
        &shared_types::redact::redact_secrets_and_pii(prompt),
        MAX_LINE_CHARS,
    );
    if ctx.is_empty() || clean_prompt.is_empty() {
        return Ok(());
    }
    conn.execute(
        "UPDATE thread_catchup_cards
         SET last_user_message = ?2
         WHERE lower(context_key) = lower(?1)",
        params![ctx, clean_prompt],
    )?;
    Ok(())
}

fn row_to_thread_card(r: &rusqlite::Row<'_>) -> rusqlite::Result<ThreadCatchupCard> {
    Ok(ThreadCatchupCard {
        thread_key: r.get(0)?,
        context_key: r.get(1)?,
        source_kind: r.get(2)?,
        display_source: r.get(3)?,
        initial_title: r.get(4)?,
        observed_title: r.get(5)?,
        live_title: r.get(6)?,
        what_happened: r.get(7)?,
        next_step: r.get(8)?,
        last_user_message: r.get(9)?,
        last_turn_hash: r.get(10)?,
        is_llm_refined: r.get::<_, i64>(11).unwrap_or(0) != 0,
        last_auto_renamed_title: r.get(12)?,
        last_auto_renamed_at_ms: r.get(13)?,
        previous_title_before_rename: r.get(14)?,
        user_title_locked: r.get::<_, i64>(15).unwrap_or(0) != 0,
        updated_at_ms: r.get(16)?,
    })
}

pub(crate) fn get_thread_catchup_card(
    conn: &Connection,
    thread_key: &str,
) -> Result<Option<ThreadCatchupCard>> {
    conn.query_row(
        "SELECT thread_key, context_key, source_kind, display_source,
                initial_title, observed_title, live_title, what_happened, next_step,
                last_user_message, last_turn_hash, is_llm_refined, last_auto_renamed_title,
                last_auto_renamed_at_ms, previous_title_before_rename,
                user_title_locked, updated_at_ms
         FROM thread_catchup_cards
         WHERE thread_key = ?1",
        params![thread_key],
        row_to_thread_card,
    )
    .optional()
    .map_err(Into::into)
}

pub(crate) fn find_thread_catchup_by_context_key(
    conn: &Connection,
    context_key: &str,
) -> Result<Option<ThreadCatchupCard>> {
    let trimmed = context_key.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let clean = shared_types::redact::redact_secrets_and_pii(trimmed);
    conn.query_row(
        "SELECT thread_key, context_key, source_kind, display_source,
                initial_title, observed_title, live_title, what_happened, next_step,
                last_user_message, last_turn_hash, is_llm_refined, last_auto_renamed_title,
                last_auto_renamed_at_ms, previous_title_before_rename,
                user_title_locked, updated_at_ms
         FROM thread_catchup_cards
         WHERE lower(context_key) = lower(?1)
         ORDER BY updated_at_ms DESC
         LIMIT 1",
        params![clean],
        row_to_thread_card,
    )
    .optional()
    .map_err(Into::into)
}

pub(crate) fn list_thread_catchup_cards(
    conn: &Connection,
    limit: usize,
) -> Result<Vec<ThreadCatchupCard>> {
    let mut stmt = conn.prepare(
        "SELECT thread_key, context_key, source_kind, display_source,
                initial_title, observed_title, live_title, what_happened, next_step,
                last_user_message, last_turn_hash, is_llm_refined, last_auto_renamed_title,
                last_auto_renamed_at_ms, previous_title_before_rename,
                user_title_locked, updated_at_ms
         FROM thread_catchup_cards
         ORDER BY updated_at_ms DESC
         LIMIT ?1",
    )?;
    let rows = stmt
        .query_map(params![limit.clamp(1, 100) as i64], row_to_thread_card)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::work_traces::{init_work_traces_schema, record_work_event, WorkEventInput};

    fn test_conn() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        init_work_traces_schema(&conn).unwrap();
        init_work_brief_schema(&conn).unwrap();
        conn
    }

    #[test]
    fn deterministic_work_brief_applies_project_aliases_and_keeps_verbatim_snippets() {
        let conn = test_conn();
        let now_ms = 1_770_000_000_000i64;
        // Two episodes in an old folder slug (`old-slug`) + one in `ml-research`
        for (i, (proj, title, text)) in [
            (
                "old-slug",
                "Orca · old-slug / main · Voice Auto-Submit",
                "Let's tighten the auto-submit timeout so it does not fire mid-sentence",
            ),
            (
                "old-slug",
                "Orca · old-slug / main · Voice Auto-Submit",
                "Verify the switch-to-submit grace window test passes",
            ),
            (
                "ml-research",
                "Orca · ml-research / sweep · Ablation Framework",
                "Run the low-priority GPU sweep across context lengths",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            record_work_event(
                &conn,
                &WorkEventInput {
                    ts_ms: now_ms - ((3 - i) as i64) * 3_600_000,
                    kind: "dictation".to_string(),
                    source: "dictation".to_string(),
                    app_name: "Orca".to_string(),
                    window_title: Some(title.to_string()),
                    context_label: Some(title.to_string()),
                    url: None,
                    workspace_project: Some(proj.to_string()),
                    trigger_action: None,
                    summary: text.to_string(),
                    ref_table: None,
                    ref_id: None,
                    metadata: serde_json::json!({}),
                },
            )
            .unwrap();
        }

        let aliases = vec![ProjectAlias {
            alias: "old-slug".to_string(),
            name: "Renamed Product".to_string(),
            mission: "Voice-first desktop HUD".to_string(),
        }];

        let data = build_work_brief_data(&conn, &aliases, None, now_ms).unwrap();
        assert_eq!(data.workstreams.len(), 2);
        let rendered = render_deterministic_work_brief(&data, now_ms, 2200).unwrap();
        assert!(rendered.contains("## Renamed Product — Voice-first desktop HUD"));
        assert!(rendered.contains("ml-research"));
        assert!(rendered.contains("switch-to-submit grace window") || rendered.contains("auto-submit timeout"));
    }

    #[test]
    fn llm_work_brief_parser_deduplicates_themes_and_drops_generic_host_apps() {
        let now_ms = 1_770_000_000_000i64;
        let data = WorkBriefBuildData {
            source_max_episode_ms: now_ms,
            episode_count: 5,
            workstreams: vec![WorkstreamSummaryItem {
                id: "alpha::sweeps".to_string(),
                workspace_slug: Some("alpha".to_string()),
                project_name: "Alpha".to_string(),
                project_mission: String::new(),
                label: "Ablation Sweeps".to_string(),
                score: 9.0,
                episode_count: 3,
                dictation_count: 4,
                ask_count: 0,
                last_seen_ms: now_ms - 600_000,
                apps: vec!["Orca".to_string()],
                recent_snippets: vec!["Compare p99 latency across sweep runs".to_string()],
            }],
            recent_meeting_titles: vec![],
        };
        let raw_llm = r#"```json
        {
          "projects": [
            {
              "name": "Orca",
              "mission": "Hallucinated ERP software",
              "themes": [{"name": "Terminal Stuff", "status": "active", "summary": "Ignore me", "ws_indices": [0]}]
            },
            {
              "name": "alpha",
              "mission": "Observability model",
              "themes": [
                {"name": "Ablation Sweeps & GPU Tuning", "status": "active", "summary": "Running context-length ablations.", "ws_indices": [0]},
                {"name": "Ablation Sweeps GPU Tuning", "status": "active", "summary": "Duplicate theme.", "ws_indices": [0]}
              ]
            }
          ]
        }
        ```"#;
        let aliases = vec![ProjectAlias {
            alias: "alpha".to_string(),
            name: "Alpha Research".to_string(),
            mission: "Pinned mission".to_string(),
        }];
        let rendered = parse_and_render_llm_work_brief(raw_llm, &data, &aliases, now_ms, 2200)
            .expect("should parse valid brief");
        assert!(!rendered.contains("Orca"), "generic host app must be dropped");
        assert!(rendered.contains("## Alpha Research — Pinned mission"));
        assert!(rendered.contains("Ablation Sweeps & GPU Tuning"));
        assert!(!rendered.contains("Duplicate theme"), "near-duplicate theme must be dropped");
        assert!(rendered.contains("Compare p99 latency"));
    }

    #[test]
    fn thread_card_detects_manual_user_rename_and_blocks_auto_rename() {
        let conn = test_conn();
        let mut card = build_deterministic_thread_card(
            "external-agent:antigravity:conv-1",
            Some("antigravity:conv-1".to_string()),
            "antigravity",
            "Antigravity · my-repo",
            "Old Stale Title From Monday",
            Some("Build the Work Brief cache and wire it up"),
            "Finished building the Work Brief cache and verified 12 unit tests pass.\nWhich surface should we wire first?",
            "Asking a question",
            1_000,
        );
        card.live_title = "Work Brief Cache & Wiring".to_string();
        card.is_llm_refined = true;
        let saved = upsert_thread_catchup_card(&conn, card).unwrap();
        assert!(!saved.user_title_locked);
        assert!(should_auto_rename_thread(&saved, 1_000));

        // Simulate Bugle auto-renaming to `Work Brief Cache & Wiring`
        record_thread_auto_rename(
            &conn,
            &saved.thread_key,
            &saved.observed_title,
            "Work Brief Cache & Wiring",
            1_000,
        )
        .unwrap();
        let after_auto = get_thread_catchup_card(&conn, &saved.thread_key).unwrap().unwrap();
        assert_eq!(
            after_auto.previous_title_before_rename.as_deref(),
            Some("Old Stale Title From Monday")
        );
        assert!(!should_auto_rename_thread(&after_auto, 2_000), "must not re-rename to same title");

        // Now simulate the USER manually renaming the thread to "My Custom Pin"
        let mut next_turn = build_deterministic_thread_card(
            "external-agent:antigravity:conv-1",
            Some("antigravity:conv-1".to_string()),
            "antigravity",
            "Antigravity · my-repo",
            "My Custom Pin",
            None,
            "Added Settings UI controls and ran typecheck.",
            "Finished turn",
            2_000 + AUTO_RENAME_COOLDOWN_MS,
        );
        next_turn.live_title = "Settings UI Controls".to_string();
        next_turn.is_llm_refined = true;
        let locked = upsert_thread_catchup_card(&conn, next_turn).unwrap();
        assert!(locked.user_title_locked, "manual user rename must permanently lock auto-rename");
        assert!(!should_auto_rename_thread(&locked, 2_000 + AUTO_RENAME_COOLDOWN_MS));
    }

    #[test]
    fn auto_rename_enforces_cooldown_hysteresis_generic_bypass_and_revert_lock() {
        let conn = test_conn();
        let t0 = 1_770_000_000_000i64;

        // 1. Generic placeholder title ("New Chat") upgrades immediately.
        let mut generic = build_deterministic_thread_card(
            "orca:term_42",
            Some("orca:wt|pane:42".to_string()),
            "orca",
            "Orca · bugle",
            "New Chat",
            Some("Calibrate the VAD threshold"),
            "Implemented VAD threshold calibration and verified DSP tests.",
            "Finished turn",
            t0,
        );
        generic.live_title = "VAD Threshold Calibration".to_string();
        generic.is_llm_refined = true;
        let saved = upsert_thread_catchup_card(&conn, generic).unwrap();
        assert!(is_generic_thread_title("New Chat"));
        assert!(is_generic_thread_title("zsh"));
        assert!(!is_generic_thread_title("VAD Threshold Calibration"));
        assert!(should_auto_rename_thread(&saved, t0));

        record_thread_auto_rename(
            &conn,
            &saved.thread_key,
            &saved.observed_title,
            "VAD Threshold Calibration",
            t0,
        )
        .unwrap();

        // 2. Within 10-min cooldown, even a completely different topic must NOT churn the title.
        let mut soon = get_thread_catchup_card(&conn, &saved.thread_key).unwrap().unwrap();
        soon.live_title = "Settings Drawer Layout".to_string();
        soon.is_llm_refined = true;
        assert!(
            !should_auto_rename_thread(&soon, t0 + 60_000),
            "cooldown must block rapid title churn"
        );

        // 3. After cooldown expires, minor wording tweak (Jaccard >= 0.40) must STILL not churn.
        let mut minor = soon.clone();
        minor.live_title = "VAD Threshold Tuning".to_string(); // overlap: vad, threshold (2/4 = 0.50 >= 0.40)
        assert!(
            !should_auto_rename_thread(&minor, t0 + AUTO_RENAME_COOLDOWN_MS + 1),
            "minor wording drift should not churn an already accurate title"
        );

        // 4. After cooldown expires, a genuine topic pivot (Jaccard < 0.40) IS allowed.
        assert!(
            should_auto_rename_thread(&soon, t0 + AUTO_RENAME_COOLDOWN_MS + 1),
            "true topic pivot after cooldown should be allowed"
        );
        record_thread_auto_rename(
            &conn,
            &saved.thread_key,
            "VAD Threshold Calibration",
            "Settings Drawer Layout",
            t0 + AUTO_RENAME_COOLDOWN_MS + 1,
        )
        .unwrap();

        // 5. Reverting restores the pre-rename title and permanently locks `user_title_locked`.
        let reverted = revert_thread_auto_rename(&conn, &saved.thread_key)
            .unwrap()
            .expect("card should exist");
        assert_eq!(reverted.observed_title, "VAD Threshold Calibration");
        assert_eq!(reverted.live_title, "VAD Threshold Calibration");
        assert!(reverted.last_auto_renamed_title.is_none());
        assert!(reverted.user_title_locked);
        let mut after_revert = reverted.clone();
        after_revert.live_title = "Completely New Topic".to_string();
        after_revert.is_llm_refined = true;
        assert!(
            !should_auto_rename_thread(&after_revert, t0 + 3 * AUTO_RENAME_COOLDOWN_MS),
            "reverted thread must remain locked forever"
        );
    }

    #[test]
    fn thread_catchup_cards_redact_secrets_and_pii_before_persisting() {
        let conn = test_conn();
        let dummy_key = "sk-proj-abcdefghijklmnopqrstuvwxyz123456";
        let dummy_ssn = "123-45-6789";
        let card = build_deterministic_thread_card(
            "orca:term_99",
            Some(format!("orca:wt|key={dummy_key}")),
            "orca",
            "Orca · demo",
            &format!("Rotate {dummy_key}"),
            Some(&format!("Please rotate {dummy_key} for SSN {dummy_ssn}")),
            &format!("Updated config for SSN {dummy_ssn} with {dummy_key}.\nShould I deploy {dummy_key}?"),
            &format!("Waiting on {dummy_key}"),
            1_770_000_000_000,
        );
        let saved = upsert_thread_catchup_card(&conn, card).unwrap();
        let loaded = get_thread_catchup_card(&conn, "orca:term_99")
            .unwrap()
            .unwrap();
        assert!(loaded.last_user_message.is_some());
        for field in [
            loaded.observed_title.as_str(),
            loaded.live_title.as_str(),
            loaded.what_happened.as_str(),
            loaded.next_step.as_str(),
            loaded.last_user_message.as_deref().unwrap_or(""),
            loaded.context_key.as_deref().unwrap_or(""),
            saved.what_happened.as_str(),
        ] {
            assert!(!field.contains(dummy_key), "secret leaked into: {field}");
            assert!(!field.contains(dummy_ssn), "SSN leaked into: {field}");
        }

        // Recording a dictated user prompt updates `last_user_message` by context_key (redacted).
        record_thread_user_prompt_by_context_key(
            &conn,
            loaded.context_key.as_deref().unwrap(),
            &format!("Ship the fix without exposing {dummy_key}"),
        )
        .unwrap();
        let updated = get_thread_catchup_card(&conn, "orca:term_99")
            .unwrap()
            .unwrap();
        let updated_prompt = updated.last_user_message.as_deref().unwrap_or("");
        assert!(updated_prompt.contains("Ship the fix"));
        assert!(!updated_prompt.contains(dummy_key));
    }
}
