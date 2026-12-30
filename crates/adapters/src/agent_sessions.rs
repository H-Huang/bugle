//! Lightweight, read-only local session discovery & turn-state polling for standalone
//! coding agents outside Orca:
//! - **Antigravity** (local `ConversationService/ListConversations` when env vars are present,
//!   plus `~/.gemini/antigravity-cli/brain/*/…/transcript.jsonl` and
//!   `~/.gemini/antigravity/brain/*/…/transcript.jsonl`)
//! - **Claude Code** (`~/.claude/projects/<encoded-cwd>/<session-id>.jsonl`)
//! - **Codex** (`~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl`)
//!
//! Design invariants:
//! - **Bounded I/O:** never reads multi-megabyte JSONL files in full; reads at most a 4 KB header
//!   plus a 64 KB tail (`SeekFrom::End`), and only inspects files modified within `max_age_secs`.
//! - **Zero double-notifications with Orca:** skips automated Orca bot dirs (`--orca-bots-` /
//!   `/.orca/bots/`) and any session whose `cwd` matches a live Orca worktree path.
//! - **Shared turn classifier:** reuses `crate::classify_agent_output` so blocking questions,
//!   approvals, errors, actionable follow-up proposals, and concluded summaries behave identically
//!   across Orca, Antigravity, Claude Code, and Codex.

use serde_json::Value;
use shared_types::AttentionPriority;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const HEADER_READ_BYTES: usize = 4 * 1024;
const TAIL_READ_BYTES: usize = 64 * 1024;
/// Default recency window for discovering active/recently-finished standalone agent sessions.
pub const DEFAULT_SESSION_RECENCY_SECS: u64 = 30 * 60;
/// Cap on recent session files parsed per provider per poll tick.
const MAX_SESSIONS_PER_PROVIDER: usize = 12;
/// If a session's last JSONL step looks `Working` (e.g. a killed terminal mid-tool-call) and the
/// file hasn't been touched for > 10 minutes, stop treating it as actively working.
const STALE_WORKING_TIMEOUT_SECS: u64 = 10 * 60;
const MAX_TITLE_CHARS: usize = 72;
const MAX_MESSAGE_CHARS: usize = 1200;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExternalAgentKind {
    Antigravity,
    ClaudeCode,
    Codex,
}

impl ExternalAgentKind {
    pub fn source_id(self) -> &'static str {
        match self {
            Self::Antigravity => "antigravity",
            Self::ClaudeCode => "claude-code",
            Self::Codex => "codex",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Antigravity => "Antigravity",
            Self::ClaudeCode => "Claude Code",
            Self::Codex => "Codex",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalAgentPhase {
    Working,
    Blocked,
    Idle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalAgentSession {
    pub kind: ExternalAgentKind,
    /// Stable globally unique session identifier (e.g. `"claude:<uuid>"`, `"codex:<uuid>"`,
    /// `"antigravity:<conv-id>"`).
    pub session_id: String,
    /// Human-readable thread title (custom title, Antigravity summary, or workspace basename).
    pub title: String,
    /// Optional workspace / CWD path.
    pub cwd: Option<String>,
    /// Current inferred run phase.
    pub phase: ExternalAgentPhase,
    /// True when the latest turn ended via an explicit user abort/cancel (never notify as finished).
    pub last_turn_aborted: bool,
    /// Structured block reason when a tool/UI prompt explicitly awaits user input (e.g.,
    /// `AskUserQuestion`, `ExitPlanMode`, `request_user_input`).
    pub explicit_block_reason: Option<String>,
    /// Latest assistant response text for turn classification and HUD preview.
    pub last_assistant_message: Option<String>,
    /// Latest human prompt text for "You asked:" Return Recap & Attention Queue context.
    pub last_user_message: Option<String>,
    /// Last modification time of the backing session state (UNIX epoch seconds).
    pub updated_at_secs: i64,
    /// Preferred app family hint for window focus fallback.
    pub focus_app_hint: String,
}

impl ExternalAgentSession {
    /// Short workspace folder name derived from `cwd` (e.g. `"computer-hud"`).
    pub fn workspace_name(&self) -> Option<String> {
        let cwd = self.cwd.as_deref()?.trim();
        if cwd.is_empty() {
            return None;
        }
        Path::new(cwd)
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    }

    pub fn dedup_key(&self) -> String {
        format!("external-agent:{}", self.session_id)
    }

    /// Classifies the session's current finished/blocked state into `(priority, reason, preview)`
    /// using the shared deterministic agent-output classifier.
    pub fn classify_attention(&self) -> (AttentionPriority, String, String) {
        if let Some(block_reason) = self
            .explicit_block_reason
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let preview = self
                .last_assistant_message
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| truncate_chars(s, 400))
                .unwrap_or_else(|| format!("{} is waiting for your input.", self.kind.display_name()));
            return (AttentionPriority::Blocked, block_reason.to_string(), preview);
        }

        if let Some(msg) = self
            .last_assistant_message
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let (priority, reason, preview) = crate::classify_agent_output(msg);
            let effective_priority = if self.phase == ExternalAgentPhase::Blocked
                && priority > AttentionPriority::Blocked
            {
                AttentionPriority::Blocked
            } else {
                priority
            };
            return (effective_priority, reason.to_string(), preview);
        }

        if self.phase == ExternalAgentPhase::Blocked {
            (
                AttentionPriority::Blocked,
                "Waiting for input".to_string(),
                format!("{} is waiting for your input.", self.kind.display_name()),
            )
        } else {
            (
                AttentionPriority::Ready,
                "Finished turn".to_string(),
                format!(
                    "{} finished and is ready for your follow-up.",
                    self.kind.display_name()
                ),
            )
        }
    }
}

/// Pure hysteresis transition state machine for external agent sessions:
/// - Never notifies on initial seed tick (`seeded == false`) so old idle sessions never spam.
/// - Notifies when a `Working` session finishes (`Idle`, unless `last_turn_aborted == true`).
/// - Notifies when a session newly enters `Blocked` (from `Working`, `Idle`, or first appearance
///   after seeding).
pub fn advance_external_agent_phase(
    prev: Option<ExternalAgentPhase>,
    current: ExternalAgentPhase,
    last_turn_aborted: bool,
    seeded: bool,
) -> (ExternalAgentPhase, bool) {
    if !seeded {
        return (current, false);
    }
    let should_notify = match (prev, current) {
        (_, ExternalAgentPhase::Working) => false,
        (Some(ExternalAgentPhase::Blocked), ExternalAgentPhase::Blocked) => false,
        (_, ExternalAgentPhase::Blocked) => true,
        (Some(ExternalAgentPhase::Working), ExternalAgentPhase::Idle) => !last_turn_aborted,
        _ => false,
    };
    (current, should_notify)
}

/// Strips Orca's `<repo-uuid>::` prefix from a `worktree_id` (e.g.
/// `"9cc62de9-...::/Users/dev/orca/workspaces/repo/wt"` -> `"/Users/dev/orca/workspaces/repo/wt"`),
/// returning the trimmed filesystem path or bare token.
pub fn extract_orca_worktree_path(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some((_, suffix)) = trimmed.rsplit_once("::") {
        let s = suffix.trim();
        if !s.is_empty() {
            return s;
        }
    }
    trimmed
}

/// Returns `true` if `cwd` belongs to an automated Orca bot directory or matches any live Orca
/// worktree path (preventing double-notifications when Orca is already watching the session).
pub fn is_session_covered_by_orca(cwd: Option<&str>, orca_worktrees: &[String]) -> bool {
    let Some(raw) = cwd.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let normalized = normalize_path_for_compare(raw);
    if normalized.contains("/.orca/bots/")
        || normalized.ends_with("/.orca/bots")
        || normalized.contains("--orca-bots-")
    {
        return true;
    }
    let in_orca_workspaces_dir =
        normalized.contains("/orca/workspaces/") || normalized.contains("/orca-workspaces/");
    orca_worktrees.iter().any(|wt| {
        let wt_norm = normalize_path_for_compare(extract_orca_worktree_path(wt));
        if wt_norm.is_empty() {
            return false;
        }
        if wt_norm.contains('/') {
            normalized == wt_norm
                || normalized
                    .strip_prefix(&wt_norm)
                    .is_some_and(|rest| rest.starts_with('/'))
        } else {
            // Bare Orca workspace/worktree token (e.g. "ddray-to-boom"): only match paths inside
            // an Orca workspace directory so standalone repos with a similar name are never hidden.
            in_orca_workspaces_dir
                && (normalized.ends_with(&format!("/{wt_norm}"))
                    || normalized.ends_with(&format!("-{wt_norm}"))
                    || normalized.contains(&format!("-{wt_norm}/")))
        }
    })
}

fn normalize_path_for_compare(raw: &str) -> String {
    let trimmed = raw.trim().replace('\\', "/");
    trimmed.trim_end_matches('/').to_ascii_lowercase()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn system_time_to_epoch_secs(ts: SystemTime) -> i64 {
    ts.duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn read_head_and_tail_lines(path: &Path) -> std::io::Result<(Vec<String>, Vec<String>)> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();

    let head_len = (len as usize).min(HEADER_READ_BYTES);
    let mut head_buf = vec![0u8; head_len];
    file.read_exact(&mut head_buf)?;
    let head_str = String::from_utf8_lossy(&head_buf);
    let head_lines: Vec<String> = head_str
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();

    if len as usize <= TAIL_READ_BYTES {
        let mut full_buf = Vec::with_capacity(len as usize);
        file.seek(SeekFrom::Start(0))?;
        file.read_to_end(&mut full_buf)?;
        let full_str = String::from_utf8_lossy(&full_buf);
        let tail_lines = full_str
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect();
        return Ok((head_lines, tail_lines));
    }

    let start = len.saturating_sub(TAIL_READ_BYTES as u64);
    file.seek(SeekFrom::Start(start))?;
    let mut tail_buf = Vec::with_capacity(TAIL_READ_BYTES);
    file.read_to_end(&mut tail_buf)?;
    let tail_str = String::from_utf8_lossy(&tail_buf);
    // Drop the first line when seeking mid-file because it is likely truncated.
    let mut iter = tail_str.lines();
    let _ = iter.next();
    let tail_lines = iter
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    Ok((head_lines, tail_lines))
}

fn collect_recent_files(
    candidates: Vec<(PathBuf, SystemTime)>,
    now: SystemTime,
    max_age: Duration,
    limit: usize,
) -> Vec<(PathBuf, SystemTime)> {
    let mut fresh: Vec<(PathBuf, SystemTime)> = candidates
        .into_iter()
        .filter(|(_, mtime)| {
            now.duration_since(*mtime)
                .map(|age| age <= max_age)
                .unwrap_or(true)
        })
        .collect();
    fresh.sort_by_key(|a| std::cmp::Reverse(a.1));
    fresh.truncate(limit);
    fresh
}

fn is_stale_working(mtime: SystemTime, now: SystemTime) -> bool {
    now.duration_since(mtime)
        .map(|age| age > Duration::from_secs(STALE_WORKING_TIMEOUT_SECS))
        .unwrap_or(false)
}

// ---------------------------------------------------------------------------
// Claude Code (`~/.claude/projects/<encoded-cwd>/<session-id>.jsonl`)
// ---------------------------------------------------------------------------

fn clean_user_prompt_text(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let low = trimmed.to_ascii_lowercase();
    // Skip synthetic harness/system frames so "You asked:" always reflects genuine user prompts.
    if low.starts_with("<system_message>")
        || low.starts_with("<context_summary>")
        || low.starts_with("<environment_context>")
        || low.starts_with("<permissions instructions>")
        || low.starts_with("<command-message>")
        || low.starts_with("<local-command-stdout>")
        || low.starts_with("<system-reminder>")
        || low.starts_with("# agents.md instructions")
    {
        return None;
    }
    let collapsed: String = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        None
    } else {
        Some(truncate_chars(&collapsed, MAX_MESSAGE_CHARS))
    }
}

fn extract_claude_content_text(content: &Value) -> Option<String> {
    if let Some(s) = content.as_str() {
        let trimmed = s.trim();
        return if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
    }
    let arr = content.as_array()?;
    let mut parts = Vec::new();
    for item in arr {
        if item.get("type").and_then(Value::as_str) == Some("text") {
            if let Some(t) = item.get("text").and_then(Value::as_str) {
                let trimmed = t.trim();
                if !trimmed.is_empty() {
                    parts.push(trimmed);
                }
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

fn claude_blocking_tool_name(content: &Value) -> Option<&'static str> {
    let arr = content.as_array()?;
    for item in arr {
        if item.get("type").and_then(Value::as_str) == Some("tool_use") {
            if let Some(name) = item.get("name").and_then(Value::as_str) {
                match name {
                    "AskUserQuestion" => return Some("Asking a question"),
                    "ExitPlanMode" => return Some("Waiting for plan approval"),
                    _ => {}
                }
            }
        }
    }
    None
}

fn claude_has_tool_use(content: &Value) -> bool {
    content.as_array().is_some_and(|arr| {
        arr.iter()
            .any(|item| item.get("type").and_then(Value::as_str) == Some("tool_use"))
    })
}

/// Parses a single Claude Code JSONL session file from bounded head + tail lines.
pub fn parse_claude_code_session(
    path: &Path,
    mtime: SystemTime,
    now: SystemTime,
) -> Option<ExternalAgentSession> {
    let parent_name = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if parent_name.contains("--orca-bots-") {
        return None;
    }

    let (head_lines, tail_lines) = read_head_and_tail_lines(path).ok()?;
    let file_stem = path.file_stem()?.to_str()?.trim();
    if file_stem.is_empty() {
        return None;
    }

    let mut session_id = file_stem.to_string();
    let mut custom_title: Option<String> = None;
    let mut cwd: Option<String> = None;
    let mut last_assistant_message: Option<String> = None;
    let mut last_user_message: Option<String> = None;
    let mut phase: Option<ExternalAgentPhase> = None;
    let mut explicit_block_reason: Option<String> = None;
    let mut saw_real_event = false;

    for line in head_lines.iter().chain(tail_lines.iter()) {
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if let Some(sid) = val
            .get("sessionId")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            session_id = sid.to_string();
        }
        if let Some(t) = val
            .get("customTitle")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            custom_title = Some(t.to_string());
        }
        if let Some(c) = val
            .get("cwd")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cwd = Some(c.to_string());
        }
    }

    for line in &tail_lines {
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if val
            .get("isSidechain")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            continue;
        }
        let kind = val.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "user" | "api-request" => {
                saw_real_event = true;
                phase = Some(ExternalAgentPhase::Working);
                explicit_block_reason = None;
                let is_meta = val.get("isMeta").and_then(Value::as_bool).unwrap_or(false);
                if kind == "user" && !is_meta {
                    if let Some(content) = val.get("message").and_then(|m| m.get("content")) {
                        if let Some(text) =
                            extract_claude_content_text(content).and_then(|t| clean_user_prompt_text(&t))
                        {
                            last_user_message = Some(text);
                        }
                    }
                }
            }
            "assistant" => {
                saw_real_event = true;
                let msg = val.get("message");
                let content = msg.and_then(|m| m.get("content"));
                let stop_reason = msg
                    .and_then(|m| m.get("stop_reason"))
                    .and_then(Value::as_str);

                if let Some(c) = content {
                    if let Some(text) = extract_claude_content_text(c) {
                        last_assistant_message = Some(truncate_chars(&text, MAX_MESSAGE_CHARS));
                    }
                    if let Some(block_reason) = claude_blocking_tool_name(c) {
                        phase = Some(ExternalAgentPhase::Blocked);
                        explicit_block_reason = Some(block_reason.to_string());
                        continue;
                    }
                }

                if stop_reason == Some("end_turn") {
                    phase = Some(ExternalAgentPhase::Idle);
                    explicit_block_reason = None;
                } else if stop_reason == Some("tool_use")
                    || content.is_some_and(claude_has_tool_use)
                {
                    phase = Some(ExternalAgentPhase::Working);
                    explicit_block_reason = None;
                } else if last_assistant_message.is_some() && stop_reason.is_some() {
                    phase = Some(ExternalAgentPhase::Idle);
                    explicit_block_reason = None;
                }
            }
            "system" => {
                let subtype = val.get("subtype").and_then(Value::as_str).unwrap_or("");
                if matches!(subtype, "stop_hook_summary" | "turn_duration")
                    && saw_real_event
                    && phase != Some(ExternalAgentPhase::Blocked)
                {
                    phase = Some(ExternalAgentPhase::Idle);
                }
            }
            _ => {}
        }
    }

    if !saw_real_event {
        return None;
    }

    let mut final_phase = phase.unwrap_or(ExternalAgentPhase::Idle);
    if final_phase == ExternalAgentPhase::Working && is_stale_working(mtime, now) {
        return None;
    }
    if final_phase == ExternalAgentPhase::Idle && last_assistant_message.is_none() {
        // Guard against synthetic hook-only files with no visible reply.
        final_phase = ExternalAgentPhase::Idle;
    }

    let workspace = cwd
        .as_deref()
        .and_then(|c| Path::new(c).file_name().and_then(|n| n.to_str()))
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let title = match (custom_title.as_deref(), workspace) {
        (Some(t), Some(ws)) if !t.eq_ignore_ascii_case(ws) => {
            truncate_chars(&format!("{ws} · {t}"), MAX_TITLE_CHARS)
        }
        (Some(t), _) => truncate_chars(t, MAX_TITLE_CHARS),
        (None, Some(ws)) => truncate_chars(&format!("Claude Code · {ws}"), MAX_TITLE_CHARS),
        (None, None) => "Claude Code session".to_string(),
    };

    Some(ExternalAgentSession {
        kind: ExternalAgentKind::ClaudeCode,
        session_id: format!("claude:{session_id}"),
        title,
        cwd,
        phase: final_phase,
        last_turn_aborted: false,
        explicit_block_reason,
        last_assistant_message,
        last_user_message,
        updated_at_secs: system_time_to_epoch_secs(mtime),
        focus_app_hint: "Claude".to_string(),
    })
}

pub fn discover_claude_code_sessions_in(
    projects_dir: &Path,
    now: SystemTime,
    max_age: Duration,
    orca_worktrees: &[String],
) -> Vec<ExternalAgentSession> {
    let Ok(project_entries) = std::fs::read_dir(projects_dir) else {
        return Vec::new();
    };
    let mut candidates = Vec::new();
    for proj in project_entries.flatten() {
        let proj_path = proj.path();
        if !proj_path.is_dir() {
            continue;
        }
        if proj_path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains("--orca-bots-"))
        {
            continue;
        }
        let Ok(files) = std::fs::read_dir(&proj_path) else {
            continue;
        };
        for file in files.flatten() {
            let p = file.path();
            if p.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            if let Ok(meta) = file.metadata() {
                if let Ok(mtime) = meta.modified() {
                    candidates.push((p, mtime));
                }
            }
        }
    }

    // Scan a slightly wider bounded recent window before filtering Orca worktrees so active Orca
    // sessions don't crowd out genuine standalone sessions from the top `MAX_SESSIONS_PER_PROVIDER`.
    collect_recent_files(candidates, now, max_age, MAX_SESSIONS_PER_PROVIDER * 4)
        .into_iter()
        .filter_map(|(path, mtime)| parse_claude_code_session(&path, mtime, now))
        .filter(|s| !is_session_covered_by_orca(s.cwd.as_deref(), orca_worktrees))
        .take(MAX_SESSIONS_PER_PROVIDER)
        .collect()
}

// ---------------------------------------------------------------------------
// Codex (`~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl`)
// ---------------------------------------------------------------------------

fn extract_codex_message_text(payload: &Value) -> Option<String> {
    let content = payload.get("content")?;
    if let Some(s) = content.as_str() {
        let trimmed = s.trim();
        return if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
    }
    let arr = content.as_array()?;
    let mut parts = Vec::new();
    for item in arr {
        if let Some(t) = item.get("text").and_then(Value::as_str) {
            let trimmed = t.trim();
            if !trimmed.is_empty() {
                parts.push(trimmed);
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

/// Parses a single Codex rollout JSONL session file from bounded head + tail lines.
pub fn parse_codex_session(
    path: &Path,
    mtime: SystemTime,
    now: SystemTime,
) -> Option<ExternalAgentSession> {
    let (head_lines, tail_lines) = read_head_and_tail_lines(path).ok()?;
    let file_stem = path.file_stem()?.to_str()?.trim();
    if file_stem.is_empty() {
        return None;
    }

    let mut session_id = file_stem.to_string();
    let mut cwd: Option<String> = None;
    let mut last_assistant_message: Option<String> = None;
    let mut last_user_message: Option<String> = None;
    let mut phase: Option<ExternalAgentPhase> = None;
    let mut last_turn_aborted = false;
    let mut explicit_block_reason: Option<String> = None;
    let mut saw_real_event = false;

    for line in &head_lines {
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if val.get("type").and_then(Value::as_str) == Some("session_meta") {
            if let Some(payload) = val.get("payload") {
                if let Some(id) = payload
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    session_id = id.to_string();
                }
                if let Some(c) = payload
                    .get("cwd")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    cwd = Some(c.to_string());
                }
            }
        }
    }

    for line in &tail_lines {
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let top_type = val.get("type").and_then(Value::as_str).unwrap_or("");
        let payload = val.get("payload");
        match top_type {
            "turn_context" => {
                if let Some(c) = payload
                    .and_then(|p| p.get("cwd"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    cwd = Some(c.to_string());
                }
            }
            "event_msg" => {
                let p_type = payload
                    .and_then(|p| p.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                match p_type {
                    "task_started" => {
                        saw_real_event = true;
                        phase = Some(ExternalAgentPhase::Working);
                        last_turn_aborted = false;
                        explicit_block_reason = None;
                    }
                    "task_complete" => {
                        saw_real_event = true;
                        phase = Some(ExternalAgentPhase::Idle);
                        last_turn_aborted = false;
                        explicit_block_reason = None;
                        if let Some(msg) = payload
                            .and_then(|p| p.get("last_agent_message"))
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            last_assistant_message =
                                Some(truncate_chars(msg, MAX_MESSAGE_CHARS));
                        }
                    }
                    "turn_aborted" => {
                        saw_real_event = true;
                        phase = Some(ExternalAgentPhase::Idle);
                        last_turn_aborted = true;
                        explicit_block_reason = None;
                    }
                    "request_user_input" => {
                        saw_real_event = true;
                        phase = Some(ExternalAgentPhase::Blocked);
                        last_turn_aborted = false;
                        explicit_block_reason = Some("Asking a question".to_string());
                    }
                    "user_message" => {
                        saw_real_event = true;
                        if let Some(msg) = payload
                            .and_then(|p| p.get("message"))
                            .and_then(Value::as_str)
                            .and_then(clean_user_prompt_text)
                        {
                            last_user_message = Some(msg);
                        }
                    }
                    _ => {}
                }
            }
            "response_item" => {
                let p_type = payload
                    .and_then(|p| p.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let role = payload
                    .and_then(|p| p.get("role"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if p_type == "message" && role == "assistant" {
                    saw_real_event = true;
                    if let Some(msg) = payload.and_then(extract_codex_message_text) {
                        last_assistant_message = Some(truncate_chars(&msg, MAX_MESSAGE_CHARS));
                    }
                } else if p_type == "message" && role == "user" {
                    saw_real_event = true;
                    if let Some(msg) = payload
                        .and_then(extract_codex_message_text)
                        .and_then(|t| clean_user_prompt_text(&t))
                    {
                        last_user_message = Some(msg);
                    }
                } else if matches!(p_type, "function_call" | "custom_tool_call") {
                    saw_real_event = true;
                    let name = payload
                        .and_then(|p| p.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if name == "request_user_input" {
                        phase = Some(ExternalAgentPhase::Blocked);
                        explicit_block_reason = Some("Asking a question".to_string());
                    } else if phase.is_none() {
                        phase = Some(ExternalAgentPhase::Working);
                    }
                }
            }
            _ => {}
        }
    }

    if !saw_real_event {
        return None;
    }

    let final_phase = phase.unwrap_or(ExternalAgentPhase::Idle);
    if final_phase == ExternalAgentPhase::Working && is_stale_working(mtime, now) {
        return None;
    }

    let workspace = cwd
        .as_deref()
        .and_then(|c| Path::new(c).file_name().and_then(|n| n.to_str()))
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let title = match workspace {
        Some(ws) => truncate_chars(&format!("Codex · {ws}"), MAX_TITLE_CHARS),
        None => "Codex session".to_string(),
    };

    Some(ExternalAgentSession {
        kind: ExternalAgentKind::Codex,
        session_id: format!("codex:{session_id}"),
        title,
        cwd,
        phase: final_phase,
        last_turn_aborted,
        explicit_block_reason,
        last_assistant_message,
        last_user_message,
        updated_at_secs: system_time_to_epoch_secs(mtime),
        focus_app_hint: "Codex".to_string(),
    })
}

fn collect_jsonl_recursive(dir: &Path, depth: usize, out: &mut Vec<(PathBuf, SystemTime)>) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_jsonl_recursive(&p, depth + 1, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            if let Ok(meta) = entry.metadata() {
                if let Ok(mtime) = meta.modified() {
                    out.push((p, mtime));
                }
            }
        }
    }
}

pub fn discover_codex_sessions_in(
    sessions_dir: &Path,
    now: SystemTime,
    max_age: Duration,
    orca_worktrees: &[String],
) -> Vec<ExternalAgentSession> {
    let mut candidates = Vec::new();
    collect_jsonl_recursive(sessions_dir, 0, &mut candidates);
    collect_recent_files(candidates, now, max_age, MAX_SESSIONS_PER_PROVIDER * 4)
        .into_iter()
        .filter_map(|(path, mtime)| parse_codex_session(&path, mtime, now))
        .filter(|s| !is_session_covered_by_orca(s.cwd.as_deref(), orca_worktrees))
        .take(MAX_SESSIONS_PER_PROVIDER)
        .collect()
}

// ---------------------------------------------------------------------------
// Antigravity (local `transcript.jsonl` + optional `ConversationService`)
// ---------------------------------------------------------------------------

fn extract_antigravity_user_request_text(raw: &str) -> Option<String> {
    let body = if let Some(start) = raw.find("<USER_REQUEST>") {
        let after = &raw[start + "<USER_REQUEST>".len()..];
        after.split("</USER_REQUEST>").next().unwrap_or(after)
    } else if raw.contains("<SYSTEM_MESSAGE>") || raw.contains("<CONTEXT_SUMMARY>") {
        return None;
    } else {
        raw
    };
    clean_user_prompt_text(body)
}

fn extract_antigravity_user_request_title(raw: &str) -> Option<String> {
    let body = if let Some(start) = raw.find("<USER_REQUEST>") {
        let after = &raw[start + "<USER_REQUEST>".len()..];
        after.split("</USER_REQUEST>").next().unwrap_or(after)
    } else {
        raw
    };
    let first_line = body
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('<'))?;
    let collapsed: String = first_line.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        None
    } else {
        Some(truncate_chars(&collapsed, 52))
    }
}

/// Parses a local Antigravity `transcript.jsonl` (from `antigravity-cli` or `antigravity` IDE/App).
pub fn parse_antigravity_transcript(
    conv_id: &str,
    path: &Path,
    mtime: SystemTime,
    now: SystemTime,
) -> Option<ExternalAgentSession> {
    let (head_lines, tail_lines) = read_head_and_tail_lines(path).ok()?;
    let conv_id = conv_id.trim();
    if conv_id.is_empty() {
        return None;
    }

    let mut prompt_title: Option<String> = None;
    for line in &head_lines {
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if val.get("type").and_then(Value::as_str) == Some("USER_INPUT") {
            if let Some(c) = val.get("content").and_then(Value::as_str) {
                if let Some(t) = extract_antigravity_user_request_title(c) {
                    prompt_title = Some(t);
                    break;
                }
            }
        }
    }

    let mut last_assistant_message: Option<String> = None;
    let mut last_user_message: Option<String> = None;
    let mut last_step_type: Option<String> = None;
    let mut last_step_status: Option<String> = None;
    let mut last_step_has_text = false;
    let mut saw_any_step = false;

    for line in &tail_lines {
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let Some(step_type) = val.get("type").and_then(Value::as_str) else {
            continue;
        };
        saw_any_step = true;
        let status = val
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let content_text = val
            .get("content")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());

        if step_type == "PLANNER_RESPONSE" {
            if let Some(text) = content_text {
                last_assistant_message = Some(truncate_chars(text, MAX_MESSAGE_CHARS));
            }
        } else if step_type == "USER_INPUT" {
            if let Some(text) = content_text.and_then(extract_antigravity_user_request_text) {
                last_user_message = Some(text);
            }
        }
        last_step_type = Some(step_type.to_string());
        last_step_status = Some(status);
        last_step_has_text = content_text.is_some();
    }

    if !saw_any_step {
        return None;
    }

    let is_final_planner_reply = last_step_type.as_deref() == Some("PLANNER_RESPONSE")
        && last_step_status.as_deref() == Some("DONE")
        && last_step_has_text;

    let phase = if is_final_planner_reply {
        ExternalAgentPhase::Idle
    } else {
        ExternalAgentPhase::Working
    };

    if phase == ExternalAgentPhase::Working && is_stale_working(mtime, now) {
        return None;
    }

    let title = match prompt_title {
        Some(t) => truncate_chars(&format!("Antigravity · {t}"), MAX_TITLE_CHARS),
        None => "Antigravity conversation".to_string(),
    };

    Some(ExternalAgentSession {
        kind: ExternalAgentKind::Antigravity,
        session_id: format!("antigravity:{conv_id}"),
        title,
        cwd: None,
        phase,
        last_turn_aborted: false,
        explicit_block_reason: None,
        last_assistant_message,
        last_user_message,
        updated_at_secs: system_time_to_epoch_secs(mtime),
        focus_app_hint: "Antigravity".to_string(),
    })
}

#[derive(Debug, Default)]
struct AntigravitySummaryMeta {
    title: Option<String>,
    workspaces: Vec<String>,
    is_subagent: bool,
}

/// Converts a `file://` URI (e.g. `"file:///Users/dev/my%20repo"`) into a local filesystem path.
fn file_uri_to_local_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let rest = trimmed
        .strip_prefix("file://localhost")
        .or_else(|| trimmed.strip_prefix("file://"))?;
    let mut bytes = Vec::with_capacity(rest.len());
    let raw_bytes = rest.as_bytes();
    let mut i = 0;
    while i < raw_bytes.len() {
        if raw_bytes[i] == b'%' && i + 2 < raw_bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&raw_bytes[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    bytes.push(b);
                    i += 3;
                    continue;
                }
            }
        }
        bytes.push(raw_bytes[i]);
        i += 1;
    }
    let decoded = String::from_utf8_lossy(&bytes).into_owned();
    // On Windows, `file:///C:/foo` has a leading slash before the drive letter.
    let path = if decoded.len() >= 3
        && decoded.starts_with('/')
        && decoded.as_bytes()[1].is_ascii_alphabetic()
        && decoded.as_bytes()[2] == b':'
    {
        decoded[1..].to_string()
    } else {
        decoded
    };
    let trimmed_path = path.trim();
    if trimmed_path.is_empty() {
        None
    } else {
        Some(trimmed_path.to_string())
    }
}

/// Reads workspace paths, titles, and subagent nesting metadata for recent Antigravity
/// conversations from `<brain_dir>/../conversation_summaries.db` (read-only, bounded PK lookups).
fn load_antigravity_summary_metadata(
    brain_dir: &Path,
    conv_ids: &[&str],
) -> HashMap<String, AntigravitySummaryMeta> {
    let mut out = HashMap::new();
    if conv_ids.is_empty() {
        return out;
    }
    let Some(db_path) = brain_dir.parent().map(|p| p.join("conversation_summaries.db")) else {
        return out;
    };
    if !db_path.is_file() {
        return out;
    }
    let flags =
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let Ok(conn) = rusqlite::Connection::open_with_flags(&db_path, flags) else {
        return out;
    };
    let _ = conn.busy_timeout(Duration::from_millis(200));
    let Ok(mut stmt) = conn.prepare(
        "SELECT title, workspace_uris, parent_conversation_id, nesting_depth \
         FROM conversation_summaries WHERE conversation_id = ?1",
    ) else {
        return out;
    };
    for &cid in conv_ids {
        let row = stmt.query_row([cid], |r| {
            let title: String = r.get::<_, Option<String>>(0)?.unwrap_or_default();
            let uris_json: String = r.get::<_, Option<String>>(1)?.unwrap_or_default();
            let parent_id: String = r.get::<_, Option<String>>(2)?.unwrap_or_default();
            let nesting_depth: i64 = r.get::<_, Option<i64>>(3)?.unwrap_or(0);
            Ok((title, uris_json, parent_id, nesting_depth))
        });
        if let Ok((title, uris_json, parent_id, nesting_depth)) = row {
            let workspaces = serde_json::from_str::<Vec<String>>(&uris_json)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|u| file_uri_to_local_path(&u))
                .collect();
            let clean_title = Some(title.trim().to_string()).filter(|s| !s.is_empty());
            let is_subagent = nesting_depth > 0 || !parent_id.trim().is_empty();
            out.insert(
                cid.to_string(),
                AntigravitySummaryMeta {
                    title: clean_title,
                    workspaces,
                    is_subagent,
                },
            );
        }
    }
    out
}

fn discover_antigravity_transcripts_with_exclusions(
    brain_dirs: &[PathBuf],
    now: SystemTime,
    max_age: Duration,
    orca_worktrees: &[String],
) -> (Vec<ExternalAgentSession>, HashSet<String>) {
    let mut candidates: Vec<(String, PathBuf, PathBuf, SystemTime)> = Vec::new();
    for brain_dir in brain_dirs {
        let Ok(entries) = std::fs::read_dir(brain_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let conv_dir = entry.path();
            if !conv_dir.is_dir() {
                continue;
            }
            let Some(conv_id) = conv_dir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let transcript = conv_dir
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl");
            if let Ok(meta) = std::fs::metadata(&transcript) {
                if let Ok(mtime) = meta.modified() {
                    if now
                        .duration_since(mtime)
                        .map(|age| age <= max_age)
                        .unwrap_or(true)
                    {
                        candidates.push((conv_id.to_string(), brain_dir.clone(), transcript, mtime));
                    }
                }
            }
        }
    }

    candidates.sort_by_key(|a| std::cmp::Reverse(a.3));
    candidates.truncate(MAX_SESSIONS_PER_PROVIDER * 4);

    // Batch-load `conversation_summaries.db` metadata per brain root for the recent candidates.
    let mut ids_by_brain: HashMap<PathBuf, Vec<String>> = HashMap::new();
    for (cid, brain_dir, _, _) in &candidates {
        ids_by_brain
            .entry(brain_dir.clone())
            .or_default()
            .push(cid.clone());
    }
    let mut summary_meta: HashMap<(PathBuf, String), AntigravitySummaryMeta> = HashMap::new();
    for (brain_dir, ids) in &ids_by_brain {
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        for (cid, meta) in load_antigravity_summary_metadata(brain_dir, &refs) {
            summary_meta.insert((brain_dir.clone(), cid), meta);
        }
    }

    let mut seen_ids = HashSet::new();
    let mut excluded_ids = HashSet::new();
    let mut out = Vec::new();
    for (conv_id, brain_dir, path, mtime) in candidates {
        if !seen_ids.insert(conv_id.clone()) {
            continue;
        }
        let meta = summary_meta.remove(&(brain_dir, conv_id.clone()));
        if let Some(ref m) = meta {
            if m.is_subagent
                || m.workspaces
                    .iter()
                    .any(|w| is_session_covered_by_orca(Some(w.as_str()), orca_worktrees))
            {
                excluded_ids.insert(conv_id);
                continue;
            }
        }
        if let Some(mut session) = parse_antigravity_transcript(&conv_id, &path, mtime, now) {
            if let Some(m) = meta {
                if let Some(t) = m.title {
                    session.title = truncate_chars(&format!("Antigravity · {t}"), MAX_TITLE_CHARS);
                }
                session.cwd = m.workspaces.into_iter().next();
            }
            if is_session_covered_by_orca(session.cwd.as_deref(), orca_worktrees) {
                excluded_ids.insert(conv_id);
                continue;
            }
            out.push(session);
            if out.len() >= MAX_SESSIONS_PER_PROVIDER {
                break;
            }
        }
    }
    (out, excluded_ids)
}

pub fn discover_antigravity_transcripts_in(
    brain_dirs: &[PathBuf],
    now: SystemTime,
    max_age: Duration,
    orca_worktrees: &[String],
) -> Vec<ExternalAgentSession> {
    discover_antigravity_transcripts_with_exclusions(brain_dirs, now, max_age, orca_worktrees).0
}

/// Optional live enrichment via `ConversationService/ListConversations` when Bugle inherits
/// `ANTIGRAVITY_LS_ADDRESS` and `ANTIGRAVITY_CSRF_TOKEN`.
async fn fetch_antigravity_api_states() -> HashMap<String, (Option<String>, ExternalAgentPhase, bool)>
{
    let mut out = HashMap::new();
    let Some(addr) = std::env::var("ANTIGRAVITY_LS_ADDRESS")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    else {
        return out;
    };
    let Some(csrf) = std::env::var("ANTIGRAVITY_CSRF_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    else {
        return out;
    };

    let base = if addr.starts_with("http://") || addr.starts_with("https://") {
        addr.trim_end_matches('/').to_string()
    } else {
        format!("http://{}", addr.trim_end_matches('/'))
    };
    let url = format!("{base}/product.v1.ConversationService/ListConversations");

    let Ok(client) = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(2))
        .timeout(Duration::from_secs(3))
        .build()
    else {
        return out;
    };

    let Ok(resp) = client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Connect-Protocol-Version", "1")
        .header("x-antigravity-csrf-token", csrf)
        .json(&serde_json::json!({ "pageSize": 20, "includeArchived": false }))
        .send()
        .await
    else {
        return out;
    };
    if !resp.status().is_success() {
        return out;
    }
    let Ok(val) = resp.json::<Value>().await else {
        return out;
    };
    let Some(list) = val.get("conversations").and_then(Value::as_array) else {
        return out;
    };
    for conv in list {
        let Some(id) = conv.get("id").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        if id.is_empty() {
            continue;
        }
        let title = conv
            .pointer("/annotations/title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                conv.pointer("/state/summary")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .map(str::to_string);
        let run_state = conv
            .pointer("/state/runState")
            .and_then(Value::as_str)
            .unwrap_or("");
        let (phase, aborted) = match run_state {
            "RUN_STATE_RUNNING" => (ExternalAgentPhase::Working, false),
            "RUN_STATE_CANCELLING" => (ExternalAgentPhase::Idle, true),
            _ => (ExternalAgentPhase::Idle, false),
        };
        out.insert(id.to_string(), (title, phase, aborted));
    }
    out
}

/// Discovers all recent standalone Antigravity, Claude Code, and Codex sessions on this machine,
/// automatically excluding Orca-owned worktrees and bot directories.
pub async fn list_external_agent_sessions(orca_worktrees: &[String]) -> Vec<ExternalAgentSession> {
    let Some(home) = dirs::home_dir() else {
        return Vec::new();
    };
    let now = SystemTime::now();
    let max_age = Duration::from_secs(DEFAULT_SESSION_RECENCY_SECS);
    let orca_wts = orca_worktrees.to_vec();

    let agy_api_states = fetch_antigravity_api_states().await;

    let home_clone = home.clone();
    let (mut sessions, excluded_agy_ids) = tokio::task::spawn_blocking(move || {
        let mut all = Vec::new();

        // 1. Claude Code
        let claude_dir = home_clone.join(".claude").join("projects");
        if claude_dir.is_dir() {
            all.extend(discover_claude_code_sessions_in(
                &claude_dir,
                now,
                max_age,
                &orca_wts,
            ));
        }

        // 2. Codex
        let codex_dir = home_clone.join(".codex").join("sessions");
        if codex_dir.is_dir() {
            all.extend(discover_codex_sessions_in(
                &codex_dir,
                now,
                max_age,
                &orca_wts,
            ));
        }

        // 3. Antigravity (CLI + App/IDE brain directories)
        let agy_dirs = vec![
            home_clone
                .join(".gemini")
                .join("antigravity-cli")
                .join("brain"),
            home_clone.join(".gemini").join("antigravity").join("brain"),
        ];
        let (agy_sessions, excluded) = discover_antigravity_transcripts_with_exclusions(
            &agy_dirs,
            now,
            max_age,
            &orca_wts,
        );
        all.extend(agy_sessions);

        (all, excluded)
    })
    .await
    .unwrap_or_default();

    // Merge authoritative ConversationService runState & titles when available.
    if !agy_api_states.is_empty() {
        let mut seen_agy: HashSet<String> = excluded_agy_ids;
        for s in &mut sessions {
            if s.kind == ExternalAgentKind::Antigravity {
                if let Some(conv_id) = s.session_id.strip_prefix("antigravity:") {
                    seen_agy.insert(conv_id.to_string());
                    if let Some((api_title, api_phase, api_aborted)) = agy_api_states.get(conv_id) {
                        if let Some(t) = api_title {
                            s.title = truncate_chars(&format!("Antigravity · {t}"), MAX_TITLE_CHARS);
                        }
                        s.phase = *api_phase;
                        s.last_turn_aborted = *api_aborted;
                    }
                }
            }
        }
        for (conv_id, (api_title, api_phase, api_aborted)) in agy_api_states {
            if !seen_agy.contains(&conv_id) {
                let title = match api_title {
                    Some(t) => truncate_chars(&format!("Antigravity · {t}"), MAX_TITLE_CHARS),
                    None => "Antigravity conversation".to_string(),
                };
                sessions.push(ExternalAgentSession {
                    kind: ExternalAgentKind::Antigravity,
                    session_id: format!("antigravity:{conv_id}"),
                    title,
                    cwd: None,
                    phase: api_phase,
                    last_turn_aborted: api_aborted,
                    explicit_block_reason: None,
                    last_assistant_message: None,
                    last_user_message: None,
                    updated_at_secs: system_time_to_epoch_secs(now),
                    focus_app_hint: "Antigravity".to_string(),
                });
            }
        }
    }

    sessions
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_test_dir(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bugle-{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn phase_hysteresis_never_notifies_on_seed_and_respects_abort() {
        // Initial seed never notifies, even if blocked or idle.
        assert_eq!(
            advance_external_agent_phase(None, ExternalAgentPhase::Idle, false, false),
            (ExternalAgentPhase::Idle, false)
        );
        assert_eq!(
            advance_external_agent_phase(None, ExternalAgentPhase::Blocked, false, false),
            (ExternalAgentPhase::Blocked, false)
        );

        // Working -> Idle notifies unless aborted.
        assert_eq!(
            advance_external_agent_phase(
                Some(ExternalAgentPhase::Working),
                ExternalAgentPhase::Idle,
                false,
                true
            ),
            (ExternalAgentPhase::Idle, true)
        );
        assert_eq!(
            advance_external_agent_phase(
                Some(ExternalAgentPhase::Working),
                ExternalAgentPhase::Idle,
                true,
                true
            ),
            (ExternalAgentPhase::Idle, false)
        );

        // Steady Idle -> Idle does not re-notify.
        assert_eq!(
            advance_external_agent_phase(
                Some(ExternalAgentPhase::Idle),
                ExternalAgentPhase::Idle,
                false,
                true
            ),
            (ExternalAgentPhase::Idle, false)
        );

        // Entering Blocked notifies once; staying Blocked does not spam.
        assert_eq!(
            advance_external_agent_phase(
                Some(ExternalAgentPhase::Working),
                ExternalAgentPhase::Blocked,
                false,
                true
            ),
            (ExternalAgentPhase::Blocked, true)
        );
        assert_eq!(
            advance_external_agent_phase(
                Some(ExternalAgentPhase::Blocked),
                ExternalAgentPhase::Blocked,
                false,
                true
            ),
            (ExternalAgentPhase::Blocked, false)
        );
    }

    #[test]
    fn orca_dedup_skips_bot_dirs_and_live_worktrees_only() {
        let live = vec![
            "/Users/dev/orca-workspaces/repo-feat".to_string(),
            "11111111-2222-3333-4444-555555555555::/Users/dev/orca/workspaces/acme/feature-a"
                .to_string(),
            "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee::/Users/dev/mycode/acme-repo".to_string(),
            "bare-token".to_string(),
        ];
        assert!(is_session_covered_by_orca(
            Some("/Users/dev/.orca/bots/pr-shepherd"),
            &live
        ));
        assert!(is_session_covered_by_orca(
            Some("/Users/dev/orca-workspaces/repo-feat/crates/foo"),
            &live
        ));
        // Orca `<repo-uuid>::` worktree IDs must match both `/orca/workspaces/...` and regular repos.
        assert!(is_session_covered_by_orca(
            Some("/Users/dev/orca/workspaces/acme/feature-a"),
            &live
        ));
        assert!(is_session_covered_by_orca(
            Some("/Users/dev/orca/workspaces/acme/feature-a/subdir"),
            &live
        ));
        assert!(is_session_covered_by_orca(
            Some("/Users/dev/mycode/acme-repo"),
            &live
        ));
        assert!(is_session_covered_by_orca(
            Some("/Users/dev/orca/workspaces/acme/bare-token"),
            &live
        ));
        // Negative guards: inactive worktrees or unrelated repos are not hidden.
        assert!(!is_session_covered_by_orca(
            Some("/Users/dev/orca-workspaces/repo-feat-other"),
            &live
        ));
        assert!(!is_session_covered_by_orca(
            Some("/Users/dev/mycode/computer-hud"),
            &live
        ));
        assert!(!is_session_covered_by_orca(
            Some("/Users/dev/mycode/bare-token"),
            &live
        ));
    }

    #[test]
    fn parses_claude_code_working_blocked_and_end_turn_states() {
        let dir = temp_test_dir("claude-session");
        let proj = dir.join("-Users-dev-mycode-bugle");
        std::fs::create_dir_all(&proj).unwrap();
        let file = proj.join("sess-123.jsonl");
        let now = SystemTime::now();

        // 1. Working on tool_use (plus ignored sidechain end_turn)
        std::fs::write(
            &file,
            concat!(
                r#"{"type":"custom-title","customTitle":"Fix voice lock","sessionId":"sess-123"}"#,
                "\n",
                r#"{"type":"user","cwd":"/Users/dev/mycode/bugle","message":{"role":"user","content":"check voice lock"}}"#,
                "\n",
                r#"{"type":"assistant","isSidechain":false,"message":{"role":"assistant","stop_reason":"tool_use","content":[{"type":"tool_use","name":"Bash"}]}}"#,
                "\n",
                r#"{"type":"assistant","isSidechain":true,"message":{"role":"assistant","stop_reason":"end_turn","content":[{"type":"text","text":"subagent done"}]}}"#,
                "\n"
            ),
        )
        .unwrap();
        let s = parse_claude_code_session(&file, now, now).unwrap();
        assert_eq!(s.phase, ExternalAgentPhase::Working);
        assert_eq!(s.title, "bugle · Fix voice lock");

        // 2. Blocked on AskUserQuestion
        let mut f = std::fs::OpenOptions::new().append(true).open(&file).unwrap();
        writeln!(
            f,
            r#"{{"type":"assistant","isSidechain":false,"message":{{"role":"assistant","stop_reason":"tool_use","content":[{{"type":"text","text":"Which approach do you prefer?"}},{{"type":"tool_use","name":"AskUserQuestion"}}]}}}}"#
        )
        .unwrap();
        let s = parse_claude_code_session(&file, now, now).unwrap();
        assert_eq!(s.phase, ExternalAgentPhase::Blocked);
        assert_eq!(s.explicit_block_reason.as_deref(), Some("Asking a question"));
        let (prio, reason, _) = s.classify_attention();
        assert_eq!(prio, AttentionPriority::Blocked);
        assert_eq!(reason, "Asking a question");

        // 3. Finished turn with end_turn + stop_hook_summary
        writeln!(
            f,
            r#"{{"type":"assistant","isSidechain":false,"message":{{"role":"assistant","stop_reason":"end_turn","content":[{{"type":"text","text":"All tests pass. Want me to build the release bundle next?"}}]}}}}"#
        )
        .unwrap();
        writeln!(f, r#"{{"type":"system","subtype":"stop_hook_summary"}}"#).unwrap();
        let s = parse_claude_code_session(&file, now, now).unwrap();
        assert_eq!(s.phase, ExternalAgentPhase::Idle);
        let (prio, reason, _) = s.classify_attention();
        assert_eq!(prio, AttentionPriority::Blocked);
        assert_eq!(reason, "Asking a question");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_codex_working_complete_and_aborted_states() {
        let dir = temp_test_dir("codex-session");
        let file = dir.join("rollout-2026-12-29-abc.jsonl");
        let now = SystemTime::now();

        std::fs::write(
            &file,
            concat!(
                r#"{"type":"session_meta","payload":{"id":"codex-99","cwd":"/Users/dev/mycode/bugle"}}"#,
                "\n",
                r#"{"type":"event_msg","payload":{"type":"task_started","turn_id":"t1"}}"#,
                "\n"
            ),
        )
        .unwrap();
        let s = parse_codex_session(&file, now, now).unwrap();
        assert_eq!(s.session_id, "codex:codex-99");
        assert_eq!(s.phase, ExternalAgentPhase::Working);
        assert_eq!(s.title, "Codex · bugle");

        // Complete turn
        let mut f = std::fs::OpenOptions::new().append(true).open(&file).unwrap();
        writeln!(
            f,
            r#"{{"type":"event_msg","payload":{{"type":"task_complete","last_agent_message":"Implemented the fix and all 42 tests passed."}}}}"#
        )
        .unwrap();
        let s = parse_codex_session(&file, now, now).unwrap();
        assert_eq!(s.phase, ExternalAgentPhase::Idle);
        assert!(!s.last_turn_aborted);
        let (prio, _, _) = s.classify_attention();
        assert_eq!(prio, AttentionPriority::Ready);

        // Aborted turn should not trigger notification
        writeln!(
            f,
            r#"{{"type":"event_msg","payload":{{"type":"task_started","turn_id":"t2"}}}}"#
        )
        .unwrap();
        writeln!(
            f,
            r#"{{"type":"event_msg","payload":{{"type":"turn_aborted","reason":"user_cancelled"}}}}"#
        )
        .unwrap();
        let s = parse_codex_session(&file, now, now).unwrap();
        assert_eq!(s.phase, ExternalAgentPhase::Idle);
        assert!(s.last_turn_aborted);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_antigravity_transcript_working_and_final_reply_states() {
        let dir = temp_test_dir("agy-session");
        let file = dir.join("transcript.jsonl");
        let now = SystemTime::now();

        // Tool-call turn in flight -> Working
        std::fs::write(
            &file,
            concat!(
                r#"{"step_index":0,"type":"USER_INPUT","status":"DONE","content":"<USER_REQUEST>\nFix the Parakeet hotword trie\n</USER_REQUEST>"}"#,
                "\n",
                r#"{"step_index":1,"type":"PLANNER_RESPONSE","status":"DONE","content":null}"#,
                "\n",
                r#"{"step_index":2,"type":"GENERIC","status":"RUNNING","content":"running cargo test"}"#,
                "\n"
            ),
        )
        .unwrap();
        let s = parse_antigravity_transcript("conv-1", &file, now, now).unwrap();
        assert_eq!(s.phase, ExternalAgentPhase::Working);
        assert_eq!(s.title, "Antigravity · Fix the Parakeet hotword trie");

        // Final text response -> Idle, classified as Blocked when asking a decision
        let mut f = std::fs::OpenOptions::new().append(true).open(&file).unwrap();
        writeln!(
            f,
            r#"{{"step_index":3,"type":"PLANNER_RESPONSE","status":"DONE","content":"Should we use option A (trie) or option B (regex)?"}}"#
        )
        .unwrap();
        let s = parse_antigravity_transcript("conv-1", &file, now, now).unwrap();
        assert_eq!(s.phase, ExternalAgentPhase::Idle);
        let (prio, reason, _) = s.classify_attention();
        assert_eq!(prio, AttentionPriority::Blocked);
        assert_eq!(reason, "Asking a question");

        // Stale working session (>10 min untouched) is ignored
        let stale_mtime = now - Duration::from_secs(STALE_WORKING_TIMEOUT_SECS + 60);
        std::fs::write(
            &file,
            r#"{"step_index":0,"type":"USER_INPUT","status":"DONE","content":"hello"}"#,
        )
        .unwrap();
        assert!(parse_antigravity_transcript("conv-1", &file, stale_mtime, now).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn antigravity_discovery_enriches_summary_db_and_filters_orca_and_subagents() {
        let root = temp_test_dir("agy-discovery");
        let brain = root.join("brain");
        let now = SystemTime::now();

        let write_conv = |id: &str, prompt: &str, reply: &str| {
            let logs = brain.join(id).join(".system_generated").join("logs");
            std::fs::create_dir_all(&logs).unwrap();
            std::fs::write(
                logs.join("transcript.jsonl"),
                format!(
                    "{{\"step_index\":0,\"type\":\"USER_INPUT\",\"status\":\"DONE\",\"content\":\"<USER_REQUEST>\\n{prompt}\\n</USER_REQUEST>\"}}\n\
                     {{\"step_index\":1,\"type\":\"PLANNER_RESPONSE\",\"status\":\"DONE\",\"content\":\"{reply}\"}}\n"
                ),
            )
            .unwrap();
        };

        write_conv("conv-orca", "Review PR", "All checks green.");
        write_conv("conv-subagent", "Audit diff", "ZERO ACTIONABLE BUGS FOUND");
        write_conv("conv-standalone", "Fix parser", "Fixed the edge case.");

        // Populate a synthetic `conversation_summaries.db` right next to `brain/`.
        let db_path = root.join("conversation_summaries.db");
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute(
            "CREATE TABLE conversation_summaries (
                conversation_id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                workspace_uris TEXT NOT NULL DEFAULT '[]',
                parent_conversation_id TEXT NOT NULL DEFAULT '',
                nesting_depth INTEGER NOT NULL DEFAULT 0
            )",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![
                "conv-orca",
                "Orca PR Review",
                r#"["file:///Users/dev/orca/workspaces/acme/feature-1"]"#,
                "",
                0i64
            ],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![
                "conv-subagent",
                "Subagent Audit",
                r#"["file:///Users/dev/mycode/standalone%20app"]"#,
                "conv-standalone",
                1i64
            ],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![
                "conv-standalone",
                "Parser Edge Case",
                r#"["file:///Users/dev/mycode/standalone%20app"]"#,
                "",
                0i64
            ],
        )
        .unwrap();
        drop(conn);

        let orca_wts = vec![
            "11111111-2222-3333-4444-555555555555::/Users/dev/orca/workspaces/acme/feature-1"
                .to_string(),
        ];
        let sessions =
            discover_antigravity_transcripts_in(&[brain], now, Duration::from_secs(600), &orca_wts);

        assert_eq!(sessions.len(), 1, "only standalone non-subagent should remain");
        let s = &sessions[0];
        assert_eq!(s.session_id, "antigravity:conv-standalone");
        assert_eq!(s.title, "Antigravity · Parser Edge Case");
        assert_eq!(s.cwd.as_deref(), Some("/Users/dev/mycode/standalone app"));
        assert_eq!(s.workspace_name().as_deref(), Some("standalone app"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn extracts_last_user_message_across_claude_codex_and_antigravity_while_skipping_harness_noise() {
        let root = temp_test_dir("last-user-msg");
        let now = SystemTime::now();

        // 1. Claude Code: skips tool_result and isMeta, keeps real human prompt.
        let claude_file = root.join("claude-session.jsonl");
        std::fs::write(
            &claude_file,
            concat!(
                r#"{"type":"user","sessionId":"c1","cwd":"/Users/dev/demo","message":{"content":"Fix the auth token refresh race"}}"#, "\n",
                r#"{"type":"user","isMeta":true,"message":{"content":"synthetic meta"}}"#, "\n",
                r#"{"type":"user","message":{"content":[{"type":"tool_result","content":"ok"}]}}"#, "\n",
                r#"{"type":"assistant","message":{"stop_reason":"end_turn","content":[{"type":"text","text":"Fixed and verified."}]}}"#, "\n"
            ),
        )
        .unwrap();
        let claude = parse_claude_code_session(&claude_file, now, now).unwrap();
        assert_eq!(
            claude.last_user_message.as_deref(),
            Some("Fix the auth token refresh race")
        );

        // 2. Codex: skips <environment_context>, keeps real user message.
        let codex_file = root.join("codex-session.jsonl");
        std::fs::write(
            &codex_file,
            concat!(
                r#"{"type":"session_meta","payload":{"id":"x1","cwd":"/Users/dev/demo"}}"#, "\n",
                r#"{"type":"response_item","payload":{"type":"message","role":"user","content":[{"text":"<environment_context>macOS</environment_context>"}]}}"#, "\n",
                r#"{"type":"response_item","payload":{"type":"message","role":"user","content":[{"text":"Add retry jitter to the webhook worker"}]}}"#, "\n",
                r#"{"type":"event_msg","payload":{"type":"task_complete","last_agent_message":"Added exponential backoff with jitter."}}"#, "\n"
            ),
        )
        .unwrap();
        let codex = parse_codex_session(&codex_file, now, now).unwrap();
        assert_eq!(
            codex.last_user_message.as_deref(),
            Some("Add retry jitter to the webhook worker")
        );

        // 3. Antigravity: unwraps <USER_REQUEST>, skips <SYSTEM_MESSAGE>.
        let agy_file = root.join("transcript.jsonl");
        std::fs::write(
            &agy_file,
            concat!(
                r#"{"type":"USER_INPUT","status":"DONE","content":"<USER_REQUEST>\nAdd Return Recap to the HUD\n</USER_REQUEST>"}"#, "\n",
                r#"{"type":"USER_INPUT","status":"DONE","content":"<SYSTEM_MESSAGE>Task finished</SYSTEM_MESSAGE>"}"#, "\n",
                r#"{"type":"PLANNER_RESPONSE","status":"DONE","content":"Implemented Return Recap."}"#, "\n"
            ),
        )
        .unwrap();
        let agy = parse_antigravity_transcript("conv-1", &agy_file, now, now).unwrap();
        assert_eq!(
            agy.last_user_message.as_deref(),
            Some("Add Return Recap to the HUD")
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
