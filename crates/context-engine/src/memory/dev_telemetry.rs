//! Structured SQLite tables for Dev Flight Recorder telemetry inside the unified `memory.db`.
//!
//! Tables are cleanly separated by signal tier so raw utterances, implicit friction telemetry,
//! and explicit user bug flags can be queried together (e.g. friction rates by app or git commit)
//! while maintaining independent retention policies and an easy future split if ever needed:
//! - `dev_utterances`: baseline utterance denominator (bounded retention, default 90 days)
//! - `dev_friction_signals`: implicit auto-detected friction events (`auto_heavy_backspace`,
//!   `auto_missed_submit`) linked to `utterance_id` and rolling `signals/<id>/` audio bundles
//! - `dev_flags`: explicit user-triggered bug reports (`flags/<id>/`), never auto-pruned

use chrono::DateTime;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Threshold (ms) above which an MCP tool call is classified as slow in persistent analytics.
pub const MCP_SLOW_CALL_ANALYTICS_THRESHOLD_MS: f64 = 500.0;

/// Default retention window (days) for structured `dev_utterances` and `dev_friction_signals` rows.
/// Explicit `dev_flags` rows are never auto-pruned.
pub const DEFAULT_DEV_TELEMETRY_RETENTION_DAYS: u64 = 90;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DevUtteranceRow {
    pub id: String,
    pub ts_ms: i64,
    pub source: String,
    pub app_name: String,
    pub context_label: Option<String>,
    pub model: String,
    pub raw_transcript: String,
    pub typed_text: Option<String>,
    pub final_text: String,
    pub vad_threshold: f32,
    pub raw_rms: Option<f32>,
    pub processed_rms: Option<f32>,
    pub audio_secs: f32,
    pub dropped_words: Vec<String>,
    pub anomalies: Vec<String>,
    pub clip_dir: Option<String>,
    pub git_head: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DevFrictionSignalRow {
    pub id: String,
    pub ts_ms: i64,
    pub trigger: String,
    pub utterance_id: Option<String>,
    pub app_name: String,
    pub context_label: Option<String>,
    pub source: Option<String>,
    pub typed_text: String,
    pub typed_chars: u32,
    pub delay_ms: u64,
    pub backspaces: u32,
    pub word_deletes: u32,
    pub undos: u32,
    pub stt_model: String,
    pub vad_threshold: f32,
    pub raw_rms: Option<f32>,
    pub processed_rms: Option<f32>,
    pub audio_secs: f32,
    pub signal_dir: Option<String>,
    pub note: Option<String>,
    pub git_head: Option<String>,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DevFlagRow {
    pub id: String,
    pub ts_ms: i64,
    pub trigger: String,
    pub app_name: Option<String>,
    pub context_label: Option<String>,
    pub card_id: Option<String>,
    pub typed_text: Option<String>,
    pub corrected_text: Option<String>,
    pub note: Option<String>,
    pub stt_model: String,
    pub vad_threshold: f32,
    pub raw_rms: Option<f32>,
    pub processed_rms: Option<f32>,
    pub audio_secs: f32,
    pub flag_dir: String,
    pub git_head: Option<String>,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DevFrictionBucketStats {
    pub key: String,
    pub utterances: usize,
    pub total_signals: usize,
    pub heavy_backspaces: usize,
    pub missed_submits: usize,
    pub friction_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DevFrictionAnalyticsSummary {
    pub since_days: u32,
    pub total_utterances: usize,
    pub total_signals: usize,
    pub total_flags: usize,
    pub overall_friction_rate: f64,
    pub by_app: Vec<DevFrictionBucketStats>,
    pub by_commit: Vec<DevFrictionBucketStats>,
    pub recent_signals: Vec<DevFrictionSignalRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ShortcutUsageEventRow {
    pub id: String,
    pub ts_ms: i64,
    pub action_id: String,
    /// `"global_hotkey"`, `"leader_key"`, or `"hud_local"`
    pub trigger_kind: String,
    pub shortcut: String,
    pub key_count: u32,
    pub app_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ShortcutUsageBucketStats {
    pub action_id: String,
    pub shortcut: String,
    pub trigger_kind: String,
    pub key_count: u32,
    pub count: usize,
    pub share: f64,
    pub last_used_ms: i64,
    /// True when a frequently used shortcut takes 3+ keys and is a strong candidate
    /// to promote to a shorter 2-key chord.
    pub high_key_count_candidate: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ShortcutUsageAnalyticsSummary {
    pub since_days: u32,
    pub total_events: usize,
    pub by_action: Vec<ShortcutUsageBucketStats>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct McpToolEventRow {
    pub id: String,
    pub ts_ms: i64,
    pub tool_name: String,
    pub client_name: Option<String>,
    pub ok: bool,
    pub error_code: Option<i64>,
    pub duration_ms: f64,
    pub payload_bytes: usize,
    pub git_head: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct McpToolUsageBucketStats {
    pub tool_name: String,
    pub calls: usize,
    pub share: f64,
    pub error_calls: usize,
    pub error_rate: f64,
    pub slow_calls: usize,
    pub avg_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub avg_payload_bytes: usize,
    pub max_payload_bytes: usize,
    pub last_used_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct McpClientUsageStats {
    pub client_name: String,
    pub calls: usize,
    pub share: f64,
    pub error_calls: usize,
    pub last_used_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct McpDailyUsageBucket {
    pub day: String,
    pub calls: usize,
    pub error_calls: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct McpToolUsageAnalyticsSummary {
    pub since_days: u32,
    pub total_calls: usize,
    pub error_calls: usize,
    pub error_rate: f64,
    pub slow_calls: usize,
    pub total_payload_bytes: u64,
    pub unique_tools_used: usize,
    pub registered_tool_count: usize,
    pub by_tool: Vec<McpToolUsageBucketStats>,
    pub unused_tools: Vec<String>,
    pub by_client: Vec<McpClientUsageStats>,
    pub by_day: Vec<McpDailyUsageBucket>,
}

/// Counts the number of distinct key tokens in a shortcut chord or leader sequence
/// (e.g. `"Alt+Space"` -> 2, `"Alt+S -> A"` -> 3, `"CommandOrControl+Alt+Shift+G"` -> 4).
pub fn count_shortcut_keys(shortcut: &str) -> u32 {
    let trimmed = shortcut.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let count = trimmed
        .split("->")
        .flat_map(|part| part.split('+'))
        .map(str::trim)
        .filter(|tok| !tok.is_empty())
        .count();
    (count.max(1)) as u32
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DevSessionRow {
    pub id: String,
    pub started_ts_ms: i64,
    pub ended_ts_ms: Option<i64>,
    pub clean_exit: bool,
    pub app_version: String,
    pub git_head: Option<String>,
    pub os: String,
    pub arch: String,
    pub is_debug: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DevCrashRow {
    pub id: String,
    pub ts_ms: i64,
    /// `"rust_panic"`, `"frontend_error"`, `"frontend_rejection"`, or `"unclean_exit"`
    pub kind: String,
    pub signature: String,
    pub message: String,
    pub location: Option<String>,
    pub thread: Option<String>,
    pub app_version: String,
    pub git_head: Option<String>,
    pub os: String,
    pub session_id: Option<String>,
    pub bundle_dir: String,
    pub os_crash_path: Option<String>,
    /// `"open"`, `"resolved"`, or `"ignored"`
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DevCrashSignatureBucket {
    pub signature: String,
    pub kind: String,
    pub count: usize,
    pub last_seen_ms: i64,
    pub sample_message: String,
    pub sample_location: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DevCrashCommitBucket {
    pub git_head: String,
    pub sessions: usize,
    pub crashes: usize,
    pub crash_free_rate: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DevCrashAnalyticsSummary {
    pub since_days: u32,
    pub total_sessions: usize,
    pub crashed_sessions: usize,
    pub crash_free_session_rate: f64,
    pub total_crashes: usize,
    pub open_crashes: usize,
    pub by_signature: Vec<DevCrashSignatureBucket>,
    pub by_commit: Vec<DevCrashCommitBucket>,
    pub recent_crashes: Vec<DevCrashRow>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct MemoryDbTableCounts {
    pub snapshots: usize,
    pub transcripts: usize,
    #[serde(default)]
    pub transcript_sessions: usize,
    pub clips: usize,
    pub dev_utterances: usize,
    pub dev_friction_signals: usize,
    pub dev_flags: usize,
    #[serde(default)]
    pub dev_crashes: usize,
    #[serde(default)]
    pub shortcut_usage_events: usize,
    #[serde(default)]
    pub mcp_tool_events: usize,
    pub work_episodes: usize,
    pub work_events: usize,
}

pub(crate) fn init_dev_telemetry_schema(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS dev_utterances (
            id TEXT PRIMARY KEY,
            ts_ms INTEGER NOT NULL,
            source TEXT NOT NULL,
            app_name TEXT NOT NULL,
            context_label TEXT,
            model TEXT NOT NULL,
            raw_transcript TEXT NOT NULL,
            typed_text TEXT,
            final_text TEXT NOT NULL,
            vad_threshold REAL NOT NULL,
            raw_rms REAL,
            processed_rms REAL,
            audio_secs REAL NOT NULL DEFAULT 0,
            dropped_words_json TEXT NOT NULL DEFAULT '[]',
            anomalies_json TEXT NOT NULL DEFAULT '[]',
            clip_dir TEXT,
            git_head TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_dev_utterances_ts ON dev_utterances(ts_ms);
        CREATE INDEX IF NOT EXISTS idx_dev_utterances_app_ts ON dev_utterances(app_name, ts_ms);
        CREATE INDEX IF NOT EXISTS idx_dev_utterances_git ON dev_utterances(git_head);

        CREATE TABLE IF NOT EXISTS dev_friction_signals (
            id TEXT PRIMARY KEY,
            ts_ms INTEGER NOT NULL,
            trigger TEXT NOT NULL,
            utterance_id TEXT,
            app_name TEXT NOT NULL,
            context_label TEXT,
            source TEXT,
            typed_text TEXT NOT NULL,
            typed_chars INTEGER NOT NULL DEFAULT 0,
            delay_ms INTEGER NOT NULL DEFAULT 0,
            backspaces INTEGER NOT NULL DEFAULT 0,
            word_deletes INTEGER NOT NULL DEFAULT 0,
            undos INTEGER NOT NULL DEFAULT 0,
            stt_model TEXT NOT NULL,
            vad_threshold REAL NOT NULL,
            raw_rms REAL,
            processed_rms REAL,
            audio_secs REAL NOT NULL DEFAULT 0,
            signal_dir TEXT,
            note TEXT,
            git_head TEXT,
            status TEXT NOT NULL DEFAULT 'open'
        );
        CREATE INDEX IF NOT EXISTS idx_dev_friction_ts ON dev_friction_signals(ts_ms);
        CREATE INDEX IF NOT EXISTS idx_dev_friction_trigger_app
            ON dev_friction_signals(trigger, app_name, ts_ms);
        CREATE INDEX IF NOT EXISTS idx_dev_friction_git ON dev_friction_signals(git_head);
        CREATE INDEX IF NOT EXISTS idx_dev_friction_utterance ON dev_friction_signals(utterance_id);
        CREATE INDEX IF NOT EXISTS idx_dev_friction_status_ts ON dev_friction_signals(status, ts_ms DESC);

        CREATE TABLE IF NOT EXISTS dev_flags (
            id TEXT PRIMARY KEY,
            ts_ms INTEGER NOT NULL,
            trigger TEXT NOT NULL,
            app_name TEXT,
            context_label TEXT,
            card_id TEXT,
            typed_text TEXT,
            corrected_text TEXT,
            note TEXT,
            stt_model TEXT NOT NULL,
            vad_threshold REAL NOT NULL,
            raw_rms REAL,
            processed_rms REAL,
            audio_secs REAL NOT NULL DEFAULT 0,
            flag_dir TEXT NOT NULL,
            git_head TEXT,
            status TEXT NOT NULL DEFAULT 'open'
        );
        CREATE INDEX IF NOT EXISTS idx_dev_flags_ts ON dev_flags(ts_ms);
        CREATE INDEX IF NOT EXISTS idx_dev_flags_status ON dev_flags(status, ts_ms);

        CREATE TABLE IF NOT EXISTS shortcut_usage_events (
            id TEXT PRIMARY KEY,
            ts_ms INTEGER NOT NULL,
            action_id TEXT NOT NULL,
            trigger_kind TEXT NOT NULL,
            shortcut TEXT NOT NULL,
            key_count INTEGER NOT NULL DEFAULT 1,
            app_name TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_shortcut_usage_ts ON shortcut_usage_events(ts_ms);
        CREATE INDEX IF NOT EXISTS idx_shortcut_usage_action_ts
            ON shortcut_usage_events(action_id, ts_ms);

        CREATE TABLE IF NOT EXISTS mcp_tool_events (
            id TEXT PRIMARY KEY,
            ts_ms INTEGER NOT NULL,
            tool_name TEXT NOT NULL,
            client_name TEXT,
            ok INTEGER NOT NULL DEFAULT 1,
            error_code INTEGER,
            duration_ms REAL NOT NULL DEFAULT 0,
            payload_bytes INTEGER NOT NULL DEFAULT 0,
            git_head TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_mcp_tool_events_ts ON mcp_tool_events(ts_ms);
        CREATE INDEX IF NOT EXISTS idx_mcp_tool_events_tool_ts
            ON mcp_tool_events(tool_name, ts_ms);
        CREATE INDEX IF NOT EXISTS idx_mcp_tool_events_client_ts
            ON mcp_tool_events(client_name, ts_ms);

        CREATE TABLE IF NOT EXISTS dev_sessions (
            id TEXT PRIMARY KEY,
            started_ts_ms INTEGER NOT NULL,
            ended_ts_ms INTEGER,
            clean_exit INTEGER NOT NULL DEFAULT 0,
            app_version TEXT NOT NULL,
            git_head TEXT,
            os TEXT NOT NULL,
            arch TEXT NOT NULL,
            is_debug INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_dev_sessions_started ON dev_sessions(started_ts_ms);
        CREATE INDEX IF NOT EXISTS idx_dev_sessions_git ON dev_sessions(git_head);

        CREATE TABLE IF NOT EXISTS dev_crashes (
            id TEXT PRIMARY KEY,
            ts_ms INTEGER NOT NULL,
            kind TEXT NOT NULL,
            signature TEXT NOT NULL,
            message TEXT NOT NULL,
            location TEXT,
            thread TEXT,
            app_version TEXT NOT NULL,
            git_head TEXT,
            os TEXT NOT NULL,
            session_id TEXT,
            bundle_dir TEXT NOT NULL,
            os_crash_path TEXT,
            status TEXT NOT NULL DEFAULT 'open'
        );
        CREATE INDEX IF NOT EXISTS idx_dev_crashes_ts ON dev_crashes(ts_ms);
        CREATE INDEX IF NOT EXISTS idx_dev_crashes_sig ON dev_crashes(signature, ts_ms);
        CREATE INDEX IF NOT EXISTS idx_dev_crashes_git ON dev_crashes(git_head);
        CREATE INDEX IF NOT EXISTS idx_dev_crashes_status ON dev_crashes(status, ts_ms DESC);",
    )
}

pub(crate) fn insert_dev_utterance(
    conn: &Connection,
    row: &DevUtteranceRow,
) -> rusqlite::Result<()> {
    let scrubbed_context = row
        .context_label
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_raw = shared_types::redact::redact_secrets_and_pii(&row.raw_transcript);
    let scrubbed_typed = row
        .typed_text
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_final = shared_types::redact::redact_secrets_and_pii(&row.final_text);
    let scrubbed_dropped: Vec<String> = row
        .dropped_words
        .iter()
        .map(|w| shared_types::redact::redact_secrets_and_pii(w))
        .collect();
    let dropped_json =
        serde_json::to_string(&scrubbed_dropped).unwrap_or_else(|_| "[]".to_string());
    let anomalies_json = serde_json::to_string(&row.anomalies).unwrap_or_else(|_| "[]".to_string());
    conn.execute(
        "INSERT OR REPLACE INTO dev_utterances (
            id, ts_ms, source, app_name, context_label, model,
            raw_transcript, typed_text, final_text, vad_threshold,
            raw_rms, processed_rms, audio_secs,
            dropped_words_json, anomalies_json, clip_dir, git_head
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
        params![
            row.id,
            row.ts_ms,
            row.source,
            row.app_name,
            scrubbed_context,
            row.model,
            scrubbed_raw,
            scrubbed_typed,
            scrubbed_final,
            f64::from(row.vad_threshold),
            row.raw_rms.map(f64::from),
            row.processed_rms.map(f64::from),
            f64::from(row.audio_secs),
            dropped_json,
            anomalies_json,
            row.clip_dir,
            row.git_head,
        ],
    )?;
    Ok(())
}

pub(crate) fn insert_dev_friction_signal(
    conn: &Connection,
    row: &DevFrictionSignalRow,
) -> rusqlite::Result<()> {
    let status = if row.status.trim().is_empty() {
        "open"
    } else {
        row.status.as_str()
    };
    let scrubbed_context = row
        .context_label
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_typed = shared_types::redact::redact_secrets_and_pii(&row.typed_text);
    let scrubbed_note = row
        .note
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii);
    conn.execute(
        "INSERT OR REPLACE INTO dev_friction_signals (
            id, ts_ms, trigger, utterance_id, app_name, context_label, source,
            typed_text, typed_chars, delay_ms, backspaces, word_deletes, undos,
            stt_model, vad_threshold, raw_rms, processed_rms, audio_secs,
            signal_dir, note, git_head, status
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6, ?7,
            ?8, ?9, ?10, ?11, ?12, ?13,
            ?14, ?15, ?16, ?17, ?18,
            ?19, ?20, ?21, ?22
        )",
        params![
            row.id,
            row.ts_ms,
            row.trigger,
            row.utterance_id,
            row.app_name,
            scrubbed_context,
            row.source,
            scrubbed_typed,
            i64::from(row.typed_chars),
            row.delay_ms as i64,
            i64::from(row.backspaces),
            i64::from(row.word_deletes),
            i64::from(row.undos),
            row.stt_model,
            f64::from(row.vad_threshold),
            row.raw_rms.map(f64::from),
            row.processed_rms.map(f64::from),
            f64::from(row.audio_secs),
            row.signal_dir,
            scrubbed_note,
            row.git_head,
            status,
        ],
    )?;
    Ok(())
}

pub(crate) fn insert_dev_flag(conn: &Connection, row: &DevFlagRow) -> rusqlite::Result<()> {
    let status = if row.status.trim().is_empty() {
        "open"
    } else {
        row.status.as_str()
    };
    let scrubbed_context = row
        .context_label
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_typed = row
        .typed_text
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_corrected = row
        .corrected_text
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_note = row
        .note
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii);
    conn.execute(
        "INSERT OR REPLACE INTO dev_flags (
            id, ts_ms, trigger, app_name, context_label, card_id,
            typed_text, corrected_text, note, stt_model, vad_threshold,
            raw_rms, processed_rms, audio_secs, flag_dir, git_head, status
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6,
            ?7, ?8, ?9, ?10, ?11,
            ?12, ?13, ?14, ?15, ?16, ?17
        )",
        params![
            row.id,
            row.ts_ms,
            row.trigger,
            row.app_name,
            scrubbed_context,
            row.card_id,
            scrubbed_typed,
            scrubbed_corrected,
            scrubbed_note,
            row.stt_model,
            f64::from(row.vad_threshold),
            row.raw_rms.map(f64::from),
            row.processed_rms.map(f64::from),
            f64::from(row.audio_secs),
            row.flag_dir,
            row.git_head,
            status,
        ],
    )?;
    Ok(())
}

/// Prunes aged baseline utterances and implicit friction signals while preserving explicit `dev_flags`.
pub(crate) fn prune_dev_telemetry(
    conn: &Connection,
    cutoff_ts_ms: i64,
) -> rusqlite::Result<(usize, usize)> {
    let pruned_utterances = conn.execute(
        "DELETE FROM dev_utterances WHERE ts_ms < ?1",
        params![cutoff_ts_ms],
    )?;
    let pruned_signals = conn.execute(
        "DELETE FROM dev_friction_signals WHERE ts_ms < ?1",
        params![cutoff_ts_ms],
    )?;
    let _ = conn.execute(
        "DELETE FROM shortcut_usage_events WHERE ts_ms < ?1",
        params![cutoff_ts_ms],
    )?;
    let _ = conn.execute(
        "DELETE FROM mcp_tool_events WHERE ts_ms < ?1",
        params![cutoff_ts_ms],
    )?;
    Ok((pruned_utterances, pruned_signals))
}

fn compute_rate(signals: usize, utterances: usize) -> f64 {
    if utterances == 0 {
        0.0
    } else {
        (signals as f64 / utterances as f64).min(1.0)
    }
}

fn collect_bucket_stats(
    utterance_counts: HashMap<String, usize>,
    signal_counts: HashMap<String, (usize, usize, usize)>,
) -> Vec<DevFrictionBucketStats> {
    let mut keys: Vec<String> = utterance_counts
        .keys()
        .chain(signal_counts.keys())
        .cloned()
        .collect();
    keys.sort();
    keys.dedup();

    let mut out: Vec<DevFrictionBucketStats> = keys
        .into_iter()
        .map(|key| {
            let utterances = utterance_counts.get(&key).copied().unwrap_or(0);
            let (total_signals, heavy_backspaces, missed_submits) =
                signal_counts.get(&key).copied().unwrap_or((0, 0, 0));
            DevFrictionBucketStats {
                key,
                utterances,
                total_signals,
                heavy_backspaces,
                missed_submits,
                friction_rate: compute_rate(total_signals, utterances),
            }
        })
        .collect();

    out.sort_by(|a, b| {
        b.total_signals
            .cmp(&a.total_signals)
            .then_with(|| b.utterances.cmp(&a.utterances))
            .then_with(|| a.key.cmp(&b.key))
    });
    out
}

pub(crate) fn query_dev_friction_analytics(
    conn: &Connection,
    since_ts_ms: i64,
    since_days: u32,
    recent_limit: usize,
) -> rusqlite::Result<DevFrictionAnalyticsSummary> {
    let total_utterances: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM dev_utterances WHERE ts_ms >= ?1",
            params![since_ts_ms],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0)
        .max(0) as usize;

    let total_signals: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM dev_friction_signals WHERE ts_ms >= ?1 AND status != 'ignored'",
            params![since_ts_ms],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0)
        .max(0) as usize;

    let total_flags: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM dev_flags WHERE ts_ms >= ?1 AND status != 'positive' AND trigger != 'card_feedback_good'",
            params![since_ts_ms],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0)
        .max(0) as usize;

    let mut app_utts = HashMap::new();
    {
        let mut stmt = conn.prepare(
            "SELECT app_name, COUNT(*) FROM dev_utterances WHERE ts_ms >= ?1 GROUP BY app_name",
        )?;
        let rows = stmt.query_map(params![since_ts_ms], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as usize))
        })?;
        for row in rows.flatten() {
            app_utts.insert(row.0, row.1);
        }
    }

    let mut app_sigs = HashMap::new();
    {
        let mut stmt = conn.prepare(
            "SELECT app_name,
                    COUNT(*),
                    SUM(CASE WHEN trigger = 'auto_heavy_backspace' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN trigger = 'auto_missed_submit' THEN 1 ELSE 0 END)
             FROM dev_friction_signals
             WHERE ts_ms >= ?1 AND status != 'ignored'
             GROUP BY app_name",
        )?;
        let rows = stmt.query_map(params![since_ts_ms], |r| {
            Ok((
                r.get::<_, String>(0)?,
                (
                    r.get::<_, i64>(1)?.max(0) as usize,
                    r.get::<_, i64>(2)?.max(0) as usize,
                    r.get::<_, i64>(3)?.max(0) as usize,
                ),
            ))
        })?;
        for row in rows.flatten() {
            app_sigs.insert(row.0, row.1);
        }
    }

    let mut commit_utts = HashMap::new();
    {
        let mut stmt = conn.prepare(
            "SELECT COALESCE(git_head, 'unknown'), COUNT(*)
             FROM dev_utterances
             WHERE ts_ms >= ?1
             GROUP BY COALESCE(git_head, 'unknown')",
        )?;
        let rows = stmt.query_map(params![since_ts_ms], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as usize))
        })?;
        for row in rows.flatten() {
            commit_utts.insert(row.0, row.1);
        }
    }

    let mut commit_sigs = HashMap::new();
    {
        let mut stmt = conn.prepare(
            "SELECT COALESCE(git_head, 'unknown'),
                    COUNT(*),
                    SUM(CASE WHEN trigger = 'auto_heavy_backspace' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN trigger = 'auto_missed_submit' THEN 1 ELSE 0 END)
             FROM dev_friction_signals
             WHERE ts_ms >= ?1 AND status != 'ignored'
             GROUP BY COALESCE(git_head, 'unknown')",
        )?;
        let rows = stmt.query_map(params![since_ts_ms], |r| {
            Ok((
                r.get::<_, String>(0)?,
                (
                    r.get::<_, i64>(1)?.max(0) as usize,
                    r.get::<_, i64>(2)?.max(0) as usize,
                    r.get::<_, i64>(3)?.max(0) as usize,
                ),
            ))
        })?;
        for row in rows.flatten() {
            commit_sigs.insert(row.0, row.1);
        }
    }

    let mut recent_signals = Vec::new();
    if recent_limit > 0 {
        let mut stmt = conn.prepare(
            "SELECT id, ts_ms, trigger, utterance_id, app_name, context_label, source,
                    typed_text, typed_chars, delay_ms, backspaces, word_deletes, undos,
                    stt_model, vad_threshold, raw_rms, processed_rms, audio_secs,
                    signal_dir, note, git_head, status
             FROM dev_friction_signals
             WHERE ts_ms >= ?1
             ORDER BY ts_ms DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![since_ts_ms, recent_limit as i64], |r| {
            Ok(DevFrictionSignalRow {
                id: r.get(0)?,
                ts_ms: r.get(1)?,
                trigger: r.get(2)?,
                utterance_id: r.get(3)?,
                app_name: r.get(4)?,
                context_label: r.get(5)?,
                source: r.get(6)?,
                typed_text: r.get(7)?,
                typed_chars: r.get::<_, i64>(8)?.max(0) as u32,
                delay_ms: r.get::<_, i64>(9)?.max(0) as u64,
                backspaces: r.get::<_, i64>(10)?.max(0) as u32,
                word_deletes: r.get::<_, i64>(11)?.max(0) as u32,
                undos: r.get::<_, i64>(12)?.max(0) as u32,
                stt_model: r.get(13)?,
                vad_threshold: r.get::<_, f64>(14)? as f32,
                raw_rms: r.get::<_, Option<f64>>(15)?.map(|v| v as f32),
                processed_rms: r.get::<_, Option<f64>>(16)?.map(|v| v as f32),
                audio_secs: r.get::<_, f64>(17)? as f32,
                signal_dir: r.get(18)?,
                note: r.get(19)?,
                git_head: r.get(20)?,
                status: r.get(21)?,
            })
        })?;
        for row in rows.flatten() {
            recent_signals.push(row);
        }
    }

    Ok(DevFrictionAnalyticsSummary {
        since_days,
        total_utterances,
        total_signals,
        total_flags,
        overall_friction_rate: compute_rate(total_signals, total_utterances),
        by_app: collect_bucket_stats(app_utts, app_sigs),
        by_commit: collect_bucket_stats(commit_utts, commit_sigs),
        recent_signals,
    })
}

fn like_pattern(query: Option<&str>) -> Option<String> {
    let trimmed = query.map(str::trim).filter(|s| !s.is_empty())?;
    let escaped = trimmed
        .replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_");
    Some(format!("%{escaped}%"))
}

fn table_row_count(conn: &Connection, table: &str) -> usize {
    let sql = format!("SELECT COUNT(*) FROM {table}");
    conn.query_row(&sql, [], |r| r.get::<_, i64>(0))
        .unwrap_or(0)
        .max(0) as usize
}

pub(crate) fn query_memory_db_table_counts(conn: &Connection) -> MemoryDbTableCounts {
    MemoryDbTableCounts {
        snapshots: table_row_count(conn, "snapshots"),
        transcripts: table_row_count(conn, "transcripts"),
        transcript_sessions: table_row_count(conn, "transcript_sessions"),
        clips: table_row_count(conn, "clips"),
        dev_utterances: table_row_count(conn, "dev_utterances"),
        dev_friction_signals: table_row_count(conn, "dev_friction_signals"),
        dev_flags: table_row_count(conn, "dev_flags"),
        dev_crashes: table_row_count(conn, "dev_crashes"),
        shortcut_usage_events: table_row_count(conn, "shortcut_usage_events"),
        mcp_tool_events: table_row_count(conn, "mcp_tool_events"),
        work_episodes: table_row_count(conn, "work_episodes"),
        work_events: table_row_count(conn, "work_events"),
    }
}

pub(crate) fn list_dev_utterances(
    conn: &Connection,
    query: Option<&str>,
    limit: usize,
) -> rusqlite::Result<Vec<DevUtteranceRow>> {
    let clamped = limit.clamp(1, 200) as i64;
    let pattern = like_pattern(query);
    let mut stmt = conn.prepare(
        "SELECT id, ts_ms, source, app_name, context_label, model,
                raw_transcript, typed_text, final_text, vad_threshold,
                raw_rms, processed_rms, audio_secs,
                dropped_words_json, anomalies_json, clip_dir, git_head
         FROM dev_utterances
         WHERE (?1 IS NULL
                OR app_name LIKE ?1 ESCAPE '\\'
                OR COALESCE(context_label, '') LIKE ?1 ESCAPE '\\'
                OR raw_transcript LIKE ?1 ESCAPE '\\'
                OR COALESCE(typed_text, '') LIKE ?1 ESCAPE '\\'
                OR final_text LIKE ?1 ESCAPE '\\'
                OR source LIKE ?1 ESCAPE '\\'
                OR COALESCE(git_head, '') LIKE ?1 ESCAPE '\\')
         ORDER BY ts_ms DESC
         LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![pattern, clamped], |r| {
        let dropped_json: String = r.get(13)?;
        let anomalies_json: String = r.get(14)?;
        Ok(DevUtteranceRow {
            id: r.get(0)?,
            ts_ms: r.get(1)?,
            source: r.get(2)?,
            app_name: r.get(3)?,
            context_label: r.get(4)?,
            model: r.get(5)?,
            raw_transcript: r.get(6)?,
            typed_text: r.get(7)?,
            final_text: r.get(8)?,
            vad_threshold: r.get::<_, f64>(9)? as f32,
            raw_rms: r.get::<_, Option<f64>>(10)?.map(|v| v as f32),
            processed_rms: r.get::<_, Option<f64>>(11)?.map(|v| v as f32),
            audio_secs: r.get::<_, f64>(12)? as f32,
            dropped_words: serde_json::from_str(&dropped_json).unwrap_or_default(),
            anomalies: serde_json::from_str(&anomalies_json).unwrap_or_default(),
            clip_dir: r.get(15)?,
            git_head: r.get(16)?,
        })
    })?;
    Ok(rows.flatten().collect())
}

pub(crate) fn list_dev_friction_signals(
    conn: &Connection,
    status: Option<&str>,
    query: Option<&str>,
    limit: usize,
) -> rusqlite::Result<Vec<DevFrictionSignalRow>> {
    let clamped = limit.clamp(1, 200) as i64;
    let status_filter = status
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"));
    let pattern = like_pattern(query);
    let mut stmt = conn.prepare(
        "SELECT id, ts_ms, trigger, utterance_id, app_name, context_label, source,
                typed_text, typed_chars, delay_ms, backspaces, word_deletes, undos,
                stt_model, vad_threshold, raw_rms, processed_rms, audio_secs,
                signal_dir, note, git_head, status
         FROM dev_friction_signals
         WHERE (?1 IS NULL OR status = ?1)
           AND (?2 IS NULL
                OR app_name LIKE ?2 ESCAPE '\\'
                OR trigger LIKE ?2 ESCAPE '\\'
                OR typed_text LIKE ?2 ESCAPE '\\'
                OR COALESCE(note, '') LIKE ?2 ESCAPE '\\'
                OR COALESCE(context_label, '') LIKE ?2 ESCAPE '\\'
                OR COALESCE(git_head, '') LIKE ?2 ESCAPE '\\')
         ORDER BY ts_ms DESC
         LIMIT ?3",
    )?;
    let rows = stmt.query_map(params![status_filter, pattern, clamped], |r| {
        Ok(DevFrictionSignalRow {
            id: r.get(0)?,
            ts_ms: r.get(1)?,
            trigger: r.get(2)?,
            utterance_id: r.get(3)?,
            app_name: r.get(4)?,
            context_label: r.get(5)?,
            source: r.get(6)?,
            typed_text: r.get(7)?,
            typed_chars: r.get::<_, i64>(8)?.max(0) as u32,
            delay_ms: r.get::<_, i64>(9)?.max(0) as u64,
            backspaces: r.get::<_, i64>(10)?.max(0) as u32,
            word_deletes: r.get::<_, i64>(11)?.max(0) as u32,
            undos: r.get::<_, i64>(12)?.max(0) as u32,
            stt_model: r.get(13)?,
            vad_threshold: r.get::<_, f64>(14)? as f32,
            raw_rms: r.get::<_, Option<f64>>(15)?.map(|v| v as f32),
            processed_rms: r.get::<_, Option<f64>>(16)?.map(|v| v as f32),
            audio_secs: r.get::<_, f64>(17)? as f32,
            signal_dir: r.get(18)?,
            note: r.get(19)?,
            git_head: r.get(20)?,
            status: r.get(21)?,
        })
    })?;
    Ok(rows.flatten().collect())
}

pub(crate) fn list_dev_flags(
    conn: &Connection,
    query: Option<&str>,
    limit: usize,
) -> rusqlite::Result<Vec<DevFlagRow>> {
    let clamped = limit.clamp(1, 200) as i64;
    let pattern = like_pattern(query);
    let mut stmt = conn.prepare(
        "SELECT id, ts_ms, trigger, app_name, context_label, card_id,
                typed_text, corrected_text, note, stt_model, vad_threshold,
                raw_rms, processed_rms, audio_secs, flag_dir, git_head, status
         FROM dev_flags
         WHERE (?1 IS NULL
                OR COALESCE(app_name, '') LIKE ?1 ESCAPE '\\'
                OR trigger LIKE ?1 ESCAPE '\\'
                OR COALESCE(typed_text, '') LIKE ?1 ESCAPE '\\'
                OR COALESCE(corrected_text, '') LIKE ?1 ESCAPE '\\'
                OR COALESCE(note, '') LIKE ?1 ESCAPE '\\'
                OR COALESCE(git_head, '') LIKE ?1 ESCAPE '\\')
         ORDER BY ts_ms DESC
         LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![pattern, clamped], |r| {
        Ok(DevFlagRow {
            id: r.get(0)?,
            ts_ms: r.get(1)?,
            trigger: r.get(2)?,
            app_name: r.get(3)?,
            context_label: r.get(4)?,
            card_id: r.get(5)?,
            typed_text: r.get(6)?,
            corrected_text: r.get(7)?,
            note: r.get(8)?,
            stt_model: r.get(9)?,
            vad_threshold: r.get::<_, f64>(10)? as f32,
            raw_rms: r.get::<_, Option<f64>>(11)?.map(|v| v as f32),
            processed_rms: r.get::<_, Option<f64>>(12)?.map(|v| v as f32),
            audio_secs: r.get::<_, f64>(13)? as f32,
            flag_dir: r.get(14)?,
            git_head: r.get(15)?,
            status: r.get(16)?,
        })
    })?;
    Ok(rows.flatten().collect())
}

pub(crate) fn update_dev_friction_signal_status(
    conn: &Connection,
    id: &str,
    status: &str,
) -> rusqlite::Result<bool> {
    let changed = conn.execute(
        "UPDATE dev_friction_signals SET status = ?1 WHERE id = ?2",
        params![status, id],
    )?;
    Ok(changed > 0)
}

pub(crate) fn insert_shortcut_usage_event(
    conn: &Connection,
    row: &ShortcutUsageEventRow,
) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT OR REPLACE INTO shortcut_usage_events (
            id, ts_ms, action_id, trigger_kind, shortcut, key_count, app_name
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![
            row.id,
            row.ts_ms,
            row.action_id,
            row.trigger_kind,
            row.shortcut,
            i64::from(row.key_count),
            row.app_name,
        ],
    )?;
    Ok(())
}

pub(crate) fn list_shortcut_usage_events(
    conn: &Connection,
    query: Option<&str>,
    limit: usize,
) -> rusqlite::Result<Vec<ShortcutUsageEventRow>> {
    let clamped = limit.clamp(1, 200) as i64;
    let pattern = like_pattern(query);
    let mut stmt = conn.prepare(
        "SELECT id, ts_ms, action_id, trigger_kind, shortcut, key_count, app_name
         FROM shortcut_usage_events
         WHERE (?1 IS NULL
                OR action_id LIKE ?1 ESCAPE '\\'
                OR trigger_kind LIKE ?1 ESCAPE '\\'
                OR shortcut LIKE ?1 ESCAPE '\\'
                OR COALESCE(app_name, '') LIKE ?1 ESCAPE '\\')
         ORDER BY ts_ms DESC
         LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![pattern, clamped], |r| {
        Ok(ShortcutUsageEventRow {
            id: r.get(0)?,
            ts_ms: r.get(1)?,
            action_id: r.get(2)?,
            trigger_kind: r.get(3)?,
            shortcut: r.get(4)?,
            key_count: r.get::<_, i64>(5)?.max(0) as u32,
            app_name: r.get(6)?,
        })
    })?;
    Ok(rows.flatten().collect())
}

pub(crate) fn query_shortcut_usage_analytics(
    conn: &Connection,
    since_ts_ms: i64,
    since_days: u32,
    top_limit: usize,
) -> rusqlite::Result<ShortcutUsageAnalyticsSummary> {
    let total_events: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM shortcut_usage_events WHERE ts_ms >= ?1",
            params![since_ts_ms],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0)
        .max(0) as usize;

    let clamped = top_limit.clamp(1, 100) as i64;
    let mut stmt = conn.prepare(
        "SELECT action_id,
                trigger_kind,
                shortcut,
                MAX(key_count) AS key_count,
                COUNT(*) AS cnt,
                MAX(ts_ms) AS last_used_ms
         FROM shortcut_usage_events
         WHERE ts_ms >= ?1
         GROUP BY action_id, trigger_kind, shortcut
         ORDER BY cnt DESC, last_used_ms DESC, action_id ASC
         LIMIT ?2",
    )?;

    let mut by_action = Vec::new();
    let rows = stmt.query_map(params![since_ts_ms, clamped], |r| {
        let action_id: String = r.get(0)?;
        let trigger_kind: String = r.get(1)?;
        let shortcut: String = r.get(2)?;
        let key_count = r.get::<_, i64>(3)?.max(0) as u32;
        let count = r.get::<_, i64>(4)?.max(0) as usize;
        let last_used_ms: i64 = r.get(5)?;
        Ok((action_id, trigger_kind, shortcut, key_count, count, last_used_ms))
    })?;

    for row in rows.flatten() {
        let (action_id, trigger_kind, shortcut, key_count, count, last_used_ms) = row;
        let share = if total_events == 0 {
            0.0
        } else {
            (count as f64 / total_events as f64).min(1.0)
        };
        let high_key_count_candidate = key_count >= 3 && count >= 5 && share >= 0.10;
        by_action.push(ShortcutUsageBucketStats {
            action_id,
            shortcut,
            trigger_kind,
            key_count,
            count,
            share,
            last_used_ms,
            high_key_count_candidate,
        });
    }

    Ok(ShortcutUsageAnalyticsSummary {
        since_days,
        total_events,
        by_action,
    })
}

#[inline]
fn round_tenth_ms(ms: f64) -> f64 {
    (ms.max(0.0) * 10.0).round() / 10.0
}

pub(crate) fn insert_mcp_tool_event(
    conn: &Connection,
    row: &McpToolEventRow,
) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT OR REPLACE INTO mcp_tool_events (
            id, ts_ms, tool_name, client_name, ok, error_code,
            duration_ms, payload_bytes, git_head
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        params![
            row.id,
            row.ts_ms,
            row.tool_name,
            row.client_name,
            if row.ok { 1_i64 } else { 0_i64 },
            row.error_code,
            round_tenth_ms(row.duration_ms),
            row.payload_bytes as i64,
            row.git_head,
        ],
    )?;
    Ok(())
}

pub(crate) fn list_mcp_tool_events(
    conn: &Connection,
    query: Option<&str>,
    limit: usize,
) -> rusqlite::Result<Vec<McpToolEventRow>> {
    let clamped = limit.clamp(1, 200) as i64;
    let pattern = like_pattern(query);
    let mut stmt = conn.prepare(
        "SELECT id, ts_ms, tool_name, client_name, ok, error_code,
                duration_ms, payload_bytes, git_head
         FROM mcp_tool_events
         WHERE (?1 IS NULL
                OR tool_name LIKE ?1 ESCAPE '\\'
                OR COALESCE(client_name, '') LIKE ?1 ESCAPE '\\'
                OR COALESCE(git_head, '') LIKE ?1 ESCAPE '\\')
         ORDER BY ts_ms DESC
         LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![pattern, clamped], |r| {
        Ok(McpToolEventRow {
            id: r.get(0)?,
            ts_ms: r.get(1)?,
            tool_name: r.get(2)?,
            client_name: r.get(3)?,
            ok: r.get::<_, i64>(4)? != 0,
            error_code: r.get(5)?,
            duration_ms: r.get::<_, f64>(6)?.max(0.0),
            payload_bytes: r.get::<_, i64>(7)?.max(0) as usize,
            git_head: r.get(8)?,
        })
    })?;
    Ok(rows.flatten().collect())
}

pub(crate) fn query_mcp_tool_usage_analytics(
    conn: &Connection,
    since_ts_ms: i64,
    since_days: u32,
    registered_tools: &[String],
) -> rusqlite::Result<McpToolUsageAnalyticsSummary> {
    struct ToolAcc {
        calls: usize,
        error_calls: usize,
        slow_calls: usize,
        durations: Vec<f64>,
        max_ms: f64,
        total_payload_bytes: u64,
        max_payload_bytes: usize,
        last_used_ms: i64,
    }

    struct ClientAcc {
        calls: usize,
        error_calls: usize,
        last_used_ms: i64,
    }

    let mut stmt = conn.prepare(
        "SELECT ts_ms, tool_name, client_name, ok, duration_ms, payload_bytes
         FROM mcp_tool_events
         WHERE ts_ms >= ?1
         ORDER BY ts_ms ASC",
    )?;

    let mut total_calls = 0usize;
    let mut error_calls = 0usize;
    let mut slow_calls = 0usize;
    let mut total_payload_bytes = 0u64;
    let mut tools: HashMap<String, ToolAcc> = HashMap::new();
    let mut clients: HashMap<String, ClientAcc> = HashMap::new();
    let mut days: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    let rows = stmt.query_map(params![since_ts_ms], |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, Option<String>>(2)?,
            r.get::<_, i64>(3)? != 0,
            r.get::<_, f64>(4)?.max(0.0),
            r.get::<_, i64>(5)?.max(0) as usize,
        ))
    })?;

    for row in rows.flatten() {
        let (ts_ms, tool_name, client_opt, ok, duration_ms, payload_bytes) = row;
        total_calls += 1;
        if !ok {
            error_calls += 1;
        }
        let is_slow = duration_ms >= MCP_SLOW_CALL_ANALYTICS_THRESHOLD_MS;
        if is_slow {
            slow_calls += 1;
        }
        total_payload_bytes = total_payload_bytes.saturating_add(payload_bytes as u64);

        let tool_entry = tools.entry(tool_name).or_insert_with(|| ToolAcc {
            calls: 0,
            error_calls: 0,
            slow_calls: 0,
            durations: Vec::new(),
            max_ms: 0.0,
            total_payload_bytes: 0,
            max_payload_bytes: 0,
            last_used_ms: ts_ms,
        });
        tool_entry.calls += 1;
        if !ok {
            tool_entry.error_calls += 1;
        }
        if is_slow {
            tool_entry.slow_calls += 1;
        }
        tool_entry.durations.push(duration_ms);
        if duration_ms > tool_entry.max_ms {
            tool_entry.max_ms = duration_ms;
        }
        tool_entry.total_payload_bytes = tool_entry
            .total_payload_bytes
            .saturating_add(payload_bytes as u64);
        if payload_bytes > tool_entry.max_payload_bytes {
            tool_entry.max_payload_bytes = payload_bytes;
        }
        if ts_ms > tool_entry.last_used_ms {
            tool_entry.last_used_ms = ts_ms;
        }

        let client_key = client_opt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("unknown")
            .to_string();
        let client_entry = clients.entry(client_key).or_insert_with(|| ClientAcc {
            calls: 0,
            error_calls: 0,
            last_used_ms: ts_ms,
        });
        client_entry.calls += 1;
        if !ok {
            client_entry.error_calls += 1;
        }
        if ts_ms > client_entry.last_used_ms {
            client_entry.last_used_ms = ts_ms;
        }

        if let Some(dt) = DateTime::from_timestamp_millis(ts_ms) {
            let day_key = dt.format("%Y-%m-%d").to_string();
            let day_entry = days.entry(day_key).or_insert((0, 0));
            day_entry.0 += 1;
            if !ok {
                day_entry.1 += 1;
            }
        }
    }

    let mut used_names: HashSet<String> = HashSet::with_capacity(tools.len());
    let mut by_tool: Vec<McpToolUsageBucketStats> = tools
        .into_iter()
        .map(|(tool_name, mut acc)| {
            used_names.insert(tool_name.clone());
            acc.durations.sort_by(|a, b| a.total_cmp(b));
            let sum_ms: f64 = acc.durations.iter().copied().sum();
            let avg_ms = round_tenth_ms(sum_ms / acc.durations.len().max(1) as f64);
            let p95_idx = ((acc.durations.len().saturating_sub(1)) as f64 * 0.95).ceil() as usize;
            let p95_ms = round_tenth_ms(acc.durations.get(p95_idx).copied().unwrap_or(0.0));
            let avg_payload_bytes = (acc.total_payload_bytes / acc.calls.max(1) as u64) as usize;
            McpToolUsageBucketStats {
                tool_name,
                calls: acc.calls,
                share: compute_rate(acc.calls, total_calls),
                error_calls: acc.error_calls,
                error_rate: compute_rate(acc.error_calls, acc.calls),
                slow_calls: acc.slow_calls,
                avg_ms,
                p95_ms,
                max_ms: round_tenth_ms(acc.max_ms),
                avg_payload_bytes,
                max_payload_bytes: acc.max_payload_bytes,
                last_used_ms: acc.last_used_ms,
            }
        })
        .collect();
    by_tool.sort_by(|a, b| {
        b.calls
            .cmp(&a.calls)
            .then_with(|| b.last_used_ms.cmp(&a.last_used_ms))
            .then_with(|| a.tool_name.cmp(&b.tool_name))
    });

    let mut unused_tools: Vec<String> = registered_tools
        .iter()
        .filter(|name| !used_names.contains(*name))
        .cloned()
        .collect();
    unused_tools.sort();
    unused_tools.dedup();

    let mut by_client: Vec<McpClientUsageStats> = clients
        .into_iter()
        .map(|(client_name, acc)| McpClientUsageStats {
            client_name,
            calls: acc.calls,
            share: compute_rate(acc.calls, total_calls),
            error_calls: acc.error_calls,
            last_used_ms: acc.last_used_ms,
        })
        .collect();
    by_client.sort_by(|a, b| {
        b.calls
            .cmp(&a.calls)
            .then_with(|| b.last_used_ms.cmp(&a.last_used_ms))
            .then_with(|| a.client_name.cmp(&b.client_name))
    });

    let by_day: Vec<McpDailyUsageBucket> = days
        .into_iter()
        .map(|(day, (calls, errs))| McpDailyUsageBucket {
            day,
            calls,
            error_calls: errs,
        })
        .collect();

    Ok(McpToolUsageAnalyticsSummary {
        since_days,
        total_calls,
        error_calls,
        error_rate: compute_rate(error_calls, total_calls),
        slow_calls,
        total_payload_bytes,
        unique_tools_used: by_tool.len(),
        registered_tool_count: registered_tools.len(),
        by_tool,
        unused_tools,
        by_client,
        by_day,
    })
}

pub(crate) fn insert_dev_session(conn: &Connection, row: &DevSessionRow) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT OR REPLACE INTO dev_sessions (
            id, started_ts_ms, ended_ts_ms, clean_exit, app_version, git_head, os, arch, is_debug
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        params![
            row.id,
            row.started_ts_ms,
            row.ended_ts_ms,
            i64::from(row.clean_exit),
            row.app_version,
            row.git_head,
            row.os,
            row.arch,
            i64::from(row.is_debug),
        ],
    )?;
    Ok(())
}

pub(crate) fn mark_dev_session_clean_exit(
    conn: &Connection,
    session_id: &str,
    ended_ts_ms: i64,
) -> rusqlite::Result<bool> {
    let changed = conn.execute(
        "UPDATE dev_sessions SET clean_exit = 1, ended_ts_ms = ?1 WHERE id = ?2",
        params![ended_ts_ms, session_id],
    )?;
    Ok(changed > 0)
}

pub(crate) fn insert_dev_crash(conn: &Connection, row: &DevCrashRow) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT OR IGNORE INTO dev_crashes (
            id, ts_ms, kind, signature, message, location, thread,
            app_version, git_head, os, session_id, bundle_dir, os_crash_path, status
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
        params![
            row.id,
            row.ts_ms,
            row.kind,
            row.signature,
            row.message,
            row.location,
            row.thread,
            row.app_version,
            row.git_head,
            row.os,
            row.session_id,
            row.bundle_dir,
            row.os_crash_path,
            row.status,
        ],
    )?;
    Ok(())
}

pub(crate) fn list_dev_crashes(
    conn: &Connection,
    status: Option<&str>,
    query: Option<&str>,
    limit: usize,
) -> rusqlite::Result<Vec<DevCrashRow>> {
    let clamped = limit.clamp(1, 200) as i64;
    let status_filter = status
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"));
    let pattern = like_pattern(query);
    let mut stmt = conn.prepare(
        "SELECT id, ts_ms, kind, signature, message, location, thread,
                app_version, git_head, os, session_id, bundle_dir, os_crash_path, status
         FROM dev_crashes
         WHERE (?1 IS NULL OR status = ?1)
           AND (?2 IS NULL
                OR kind LIKE ?2 ESCAPE '\\'
                OR signature LIKE ?2 ESCAPE '\\'
                OR message LIKE ?2 ESCAPE '\\'
                OR COALESCE(location, '') LIKE ?2 ESCAPE '\\'
                OR COALESCE(git_head, '') LIKE ?2 ESCAPE '\\'
                OR COALESCE(app_version, '') LIKE ?2 ESCAPE '\\')
         ORDER BY ts_ms DESC
         LIMIT ?3",
    )?;
    let rows = stmt.query_map(params![status_filter, pattern, clamped], |r| {
        Ok(DevCrashRow {
            id: r.get(0)?,
            ts_ms: r.get(1)?,
            kind: r.get(2)?,
            signature: r.get(3)?,
            message: r.get(4)?,
            location: r.get(5)?,
            thread: r.get(6)?,
            app_version: r.get(7)?,
            git_head: r.get(8)?,
            os: r.get(9)?,
            session_id: r.get(10)?,
            bundle_dir: r.get(11)?,
            os_crash_path: r.get(12)?,
            status: r.get(13)?,
        })
    })?;
    Ok(rows.flatten().collect())
}

pub(crate) fn update_dev_crash_status(
    conn: &Connection,
    id: &str,
    status: &str,
) -> rusqlite::Result<bool> {
    let changed = conn.execute(
        "UPDATE dev_crashes SET status = ?1 WHERE id = ?2",
        params![status, id],
    )?;
    Ok(changed > 0)
}

pub(crate) fn query_dev_crash_analytics(
    conn: &Connection,
    since_ms: i64,
    since_days: u32,
    recent_limit: usize,
) -> rusqlite::Result<DevCrashAnalyticsSummary> {
    let total_sessions: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM dev_sessions WHERE started_ts_ms >= ?1",
            params![since_ms],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0)
        .max(0) as usize;

    let mut stmt = conn.prepare(
        "SELECT id, ts_ms, kind, signature, message, location, thread,
                app_version, git_head, os, session_id, bundle_dir, os_crash_path, status
         FROM dev_crashes
         WHERE ts_ms >= ?1 AND status != 'ignored'
         ORDER BY ts_ms DESC",
    )?;
    let rows: Vec<DevCrashRow> = stmt
        .query_map(params![since_ms], |r| {
            Ok(DevCrashRow {
                id: r.get(0)?,
                ts_ms: r.get(1)?,
                kind: r.get(2)?,
                signature: r.get(3)?,
                message: r.get(4)?,
                location: r.get(5)?,
                thread: r.get(6)?,
                app_version: r.get(7)?,
                git_head: r.get(8)?,
                os: r.get(9)?,
                session_id: r.get(10)?,
                bundle_dir: r.get(11)?,
                os_crash_path: r.get(12)?,
                status: r.get(13)?,
            })
        })?
        .flatten()
        .collect();

    let total_crashes = rows.len();
    let open_crashes = rows.iter().filter(|r| r.status == "open").count();

    let mut crashed_session_keys: HashSet<String> = HashSet::new();
    let mut sig_map: HashMap<String, DevCrashSignatureBucket> = HashMap::new();
    let mut commit_crashes: HashMap<String, usize> = HashMap::new();
    for row in &rows {
        let sess_key = row
            .session_id
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("crash:{}", row.id));
        crashed_session_keys.insert(sess_key);

        let entry = sig_map
            .entry(row.signature.clone())
            .or_insert_with(|| DevCrashSignatureBucket {
                signature: row.signature.clone(),
                kind: row.kind.clone(),
                count: 0,
                last_seen_ms: row.ts_ms,
                sample_message: row.message.clone(),
                sample_location: row.location.clone(),
            });
        entry.count += 1;
        if row.ts_ms > entry.last_seen_ms {
            entry.last_seen_ms = row.ts_ms;
            entry.sample_message = row.message.clone();
            entry.sample_location = row.location.clone();
        }

        if let Some(sha) = row
            .git_head
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            *commit_crashes.entry(sha.to_string()).or_insert(0) += 1;
        }
    }

    let mut commit_sessions: HashMap<String, usize> = HashMap::new();
    {
        let mut s_stmt = conn.prepare(
            "SELECT git_head, COUNT(*)
             FROM dev_sessions
             WHERE started_ts_ms >= ?1 AND git_head IS NOT NULL AND TRIM(git_head) != ''
             GROUP BY git_head",
        )?;
        let s_rows = s_stmt.query_map(params![since_ms], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as usize))
        })?;
        for (sha, cnt) in s_rows.flatten() {
            commit_sessions.insert(sha, cnt);
        }
    }

    let mut by_signature: Vec<DevCrashSignatureBucket> = sig_map.into_values().collect();
    by_signature.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| b.last_seen_ms.cmp(&a.last_seen_ms))
            .then_with(|| a.signature.cmp(&b.signature))
    });
    by_signature.truncate(12);

    let mut all_commits: HashSet<String> = commit_crashes.keys().cloned().collect();
    all_commits.extend(commit_sessions.keys().cloned());
    let mut by_commit: Vec<DevCrashCommitBucket> = all_commits
        .into_iter()
        .map(|git_head| {
            let crashes = *commit_crashes.get(&git_head).unwrap_or(&0);
            let sessions = (*commit_sessions.get(&git_head).unwrap_or(&0)).max(crashes);
            let crash_free_rate = if sessions == 0 {
                1.0
            } else {
                let clean = sessions.saturating_sub(crashes);
                (clean as f64 / sessions as f64).clamp(0.0, 1.0)
            };
            DevCrashCommitBucket {
                git_head,
                sessions,
                crashes,
                crash_free_rate,
            }
        })
        .collect();
    by_commit.sort_by(|a, b| {
        b.crashes
            .cmp(&a.crashes)
            .then_with(|| b.sessions.cmp(&a.sessions))
            .then_with(|| a.git_head.cmp(&b.git_head))
    });
    by_commit.truncate(12);

    let crashed_sessions = crashed_session_keys.len();
    let effective_sessions = total_sessions.max(crashed_sessions);
    let crash_free_session_rate = if effective_sessions == 0 {
        1.0
    } else {
        (effective_sessions.saturating_sub(crashed_sessions) as f64 / effective_sessions as f64)
            .clamp(0.0, 1.0)
    };

    let recent_crashes = rows.into_iter().take(recent_limit.clamp(1, 50)).collect();

    Ok(DevCrashAnalyticsSummary {
        since_days,
        total_sessions: effective_sessions,
        crashed_sessions,
        crash_free_session_rate,
        total_crashes,
        open_crashes,
        by_signature,
        by_commit,
        recent_crashes,
    })
}

#[cfg(test)]
mod crash_telemetry_tests {
    use super::*;

    #[test]
    fn crash_analytics_aggregates_sessions_signatures_commits_and_excludes_ignored() {
        let conn = Connection::open_in_memory().unwrap();
        init_dev_telemetry_schema(&conn).unwrap();

        let t0 = 1_700_000_000_000i64;
        for (idx, clean) in [(1, true), (2, true), (3, false), (4, true)] {
            insert_dev_session(
                &conn,
                &DevSessionRow {
                    id: format!("sess-{idx}"),
                    started_ts_ms: t0 + idx * 1_000,
                    ended_ts_ms: clean.then_some(t0 + idx * 1_000 + 500),
                    clean_exit: clean,
                    app_version: "0.1.0".into(),
                    git_head: Some("abc1234".into()),
                    os: "macos".into(),
                    arch: "aarch64".into(),
                    is_debug: false,
                },
            )
            .unwrap();
        }
        assert!(mark_dev_session_clean_exit(&conn, "sess-1", t0 + 9_999).unwrap());

        insert_dev_crash(
            &conn,
            &DevCrashRow {
                id: "crash-1".into(),
                ts_ms: t0 + 3_100,
                kind: "rust_panic".into(),
                signature: "panic:src/attention.rs:100".into(),
                message: "index out of bounds".into(),
                location: Some("src/attention.rs:100".into()),
                thread: Some("main".into()),
                app_version: "0.1.0".into(),
                git_head: Some("abc1234".into()),
                os: "macos".into(),
                session_id: Some("sess-3".into()),
                bundle_dir: "/tmp/crashes/1".into(),
                os_crash_path: None,
                status: "open".into(),
            },
        )
        .unwrap();
        insert_dev_crash(
            &conn,
            &DevCrashRow {
                id: "crash-2".into(),
                ts_ms: t0 + 3_200,
                kind: "rust_panic".into(),
                signature: "panic:src/attention.rs:100".into(),
                message: "index out of bounds".into(),
                location: Some("src/attention.rs:100".into()),
                thread: Some("main".into()),
                app_version: "0.1.0".into(),
                git_head: Some("abc1234".into()),
                os: "macos".into(),
                session_id: Some("sess-3".into()),
                bundle_dir: "/tmp/crashes/2".into(),
                os_crash_path: None,
                status: "open".into(),
            },
        )
        .unwrap();
        insert_dev_crash(
            &conn,
            &DevCrashRow {
                id: "crash-ignored".into(),
                ts_ms: t0 + 4_100,
                kind: "frontend_error".into(),
                signature: "js:TypeError".into(),
                message: "ignored test error".into(),
                location: None,
                thread: None,
                app_version: "0.1.0".into(),
                git_head: Some("abc1234".into()),
                os: "macos".into(),
                session_id: Some("sess-4".into()),
                bundle_dir: "/tmp/crashes/3".into(),
                os_crash_path: None,
                status: "open".into(),
            },
        )
        .unwrap();
        assert!(update_dev_crash_status(&conn, "crash-ignored", "ignored").unwrap());

        let summary = query_dev_crash_analytics(&conn, t0, 30, 10).unwrap();
        assert_eq!(summary.total_sessions, 4);
        assert_eq!(summary.crashed_sessions, 1);
        assert!((summary.crash_free_session_rate - 0.75).abs() < 1e-6);
        assert_eq!(summary.total_crashes, 2);
        assert_eq!(summary.open_crashes, 2);
        assert_eq!(summary.by_signature.len(), 1);
        assert_eq!(summary.by_signature[0].count, 2);
        assert_eq!(summary.by_commit.len(), 1);
        assert_eq!(summary.by_commit[0].crashes, 2);
        assert_eq!(list_dev_crashes(&conn, Some("open"), None, 10).unwrap().len(), 2);
        assert_eq!(list_dev_crashes(&conn, Some("ignored"), None, 10).unwrap().len(), 1);
    }
}
