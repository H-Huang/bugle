//! Local-first Crash Flight Recorder integrated into Bugle's Dev Flight Recorder (`dev-recorder/crashes/`).
//!
//! Captures four classes of failures completely on-device (zero cloud telemetry):
//! 1. Rust panics via `std::panic::set_hook` (synchronous disk write, no Tokio/SQLite lock risk)
//! 2. Frontend React ErrorBoundary & global JS errors/rejections via IPC
//! 3. Native crashes (`SIGABRT`/`SIGSEGV`/OOM) & release unclean exits detected on next boot via
//!    `active-session.json` sentinel + macOS `DiagnosticReports/*.ips` harvester
//! 4. Pre-redacted `github-issue.md` inside every bundle for 1-click local analysis or future bug filing.

use crate::dev_recorder::{
    current_git_head_cached, dev_recorder_dir, snapshot_recent_logs, timeline_path_for,
};
use chrono::{DateTime, Utc};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_CRASH_MESSAGE_CHARS: usize = 2_000;
const MAX_BACKTRACE_BYTES: usize = 128 * 1024;
const ACTIVE_SESSION_FILENAME: &str = "active-session.json";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ActiveSessionSentinel {
    pub session_id: String,
    pub pid: u32,
    pub started_ts_ms: i64,
    pub app_version: String,
    pub git_head: Option<String>,
    pub os: String,
    pub arch: String,
    pub is_debug: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct CrashBundleManifest {
    pub id: String,
    pub ts: String,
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
    pub arch: String,
    pub session_id: Option<String>,
    pub session_uptime_secs: Option<u64>,
    pub bundle_dir: String,
    pub os_crash_path: Option<String>,
}

#[derive(Debug, Clone)]
pub struct FrontendCrashInput {
    pub kind: String,
    pub message: String,
    pub stack: Option<String>,
    pub component_stack: Option<String>,
    pub location: Option<String>,
    pub app_version: String,
}

#[derive(Debug, Clone)]
pub struct SessionBootReport {
    pub current_session: ActiveSessionSentinel,
    pub recovered_unclean_crash: Option<CrashBundleManifest>,
    pub all_disk_manifests: Vec<CrashBundleManifest>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpsCrashSummary {
    pub signal: Option<String>,
    pub exception: Option<String>,
    pub top_frame: Option<String>,
    pub backtrace_excerpt: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CrashTimelineEvent<'a> {
    kind: &'static str,
    ts: &'a str,
    id: &'a str,
    crash_kind: &'a str,
    signature: &'a str,
    message: &'a str,
    location: Option<&'a str>,
    git_head: Option<&'a str>,
    bundle_dir: &'a str,
}

static CURRENT_SESSION: OnceLock<Mutex<Option<ActiveSessionSentinel>>> = OnceLock::new();
static PANIC_IN_PROGRESS: AtomicBool = AtomicBool::new(false);

fn current_session_slot() -> &'static Mutex<Option<ActiveSessionSentinel>> {
    CURRENT_SESSION.get_or_init(|| Mutex::new(None))
}

pub fn current_crash_session() -> Option<ActiveSessionSentinel> {
    current_session_slot().lock().clone()
}

pub fn crashes_dir(base_dir: &Path) -> PathBuf {
    base_dir.join("crashes")
}

/// Scrubs secrets, PII, and local OS home directory usernames (`/Users/<name>/`, `/home/<name>/`,
/// `C:\Users\<name>\`) so crash bundles and generated GitHub issue templates stay safe to share.
pub fn redact_crash_text(input: &str) -> String {
    let mut out = shared_types::redact::redact_secrets_and_pii(input);
    for prefix in ["/Users/", "/home/", "C:\\Users\\", "c:\\users\\"] {
        out = scrub_home_username(&out, prefix);
    }
    out
}

fn scrub_home_username(text: &str, prefix: &str) -> String {
    let sep = if prefix.contains('\\') { '\\' } else { '/' };
    let mut result = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find(prefix) {
        result.push_str(&rest[..pos]);
        result.push_str(prefix);
        let after = &rest[pos + prefix.len()..];
        let end = after
            .find(|c: char| c == sep || c.is_whitespace() || matches!(c, '"' | '\'' | ')' | ']' | ',' | ':'))
            .unwrap_or(after.len());
        let segment = &after[..end];
        if segment.is_empty()
            || matches!(
                segment,
                "dev" | "test" | "user" | "<user>" | "Shared" | "Public" | "Default"
            )
        {
            result.push_str(segment);
        } else {
            result.push_str("<user>");
        }
        rest = &after[end..];
    }
    result.push_str(rest);
    result
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max_chars).collect();
    out.push('…');
    out
}

fn truncate_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = s[..end].to_string();
    out.push_str("\n…[truncated]\n");
    out
}

fn normalize_repo_location(loc: &str) -> String {
    let clean = redact_crash_text(loc).replace('\\', "/");
    for marker in ["/apps/", "/crates/", "/src/"] {
        if let Some(idx) = clean.find(marker) {
            return clean[idx + 1..].to_string();
        }
    }
    clean
}

/// Computes a stable, groupable crash signature across repeated occurrences.
pub fn build_crash_signature(
    kind: &str,
    message: &str,
    location: Option<&str>,
    top_frame: Option<&str>,
) -> String {
    match kind {
        "rust_panic" => {
            if let Some(loc) = location.map(str::trim).filter(|s| !s.is_empty()) {
                format!("panic:{}", truncate_chars(&normalize_repo_location(loc), 100))
            } else {
                let first_line = message.lines().next().unwrap_or("unknown").trim();
                format!("panic:{}", truncate_chars(first_line, 80))
            }
        }
        "frontend_error" | "frontend_rejection" => {
            let first_line = message.lines().next().unwrap_or("unknown").trim();
            let prefix = if kind == "frontend_rejection" {
                "js_rejection"
            } else {
                "js_error"
            };
            format!("{prefix}:{}", truncate_chars(first_line, 80))
        }
        "unclean_exit" => {
            let sig = location
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("no_os_report");
            match top_frame.map(str::trim).filter(|s| !s.is_empty()) {
                Some(frame) => format!("native:{sig}:{}", truncate_chars(frame, 80)),
                None => format!("native:{sig}"),
            }
        }
        other => format!(
            "{}:{}",
            other.trim(),
            truncate_chars(message.lines().next().unwrap_or("unknown").trim(), 80)
        ),
    }
}

/// Formats a privacy-redacted Markdown GitHub Issue body ready for local triage or bug filing.
pub fn format_crash_github_issue_markdown(
    manifest: &CrashBundleManifest,
    backtrace: &str,
    logs_tail: &str,
) -> String {
    let mut md = String::with_capacity(2048);
    let short_msg = truncate_chars(manifest.message.lines().next().unwrap_or("App crash"), 96);
    md.push_str(&format!("# Crash Report: `{}`\n\n", manifest.signature));
    md.push_str(&format!("**Summary:** {}\n\n", redact_crash_text(&short_msg)));
    md.push_str("## Environment\n");
    md.push_str(&format!("- **Bugle version:** `{}`\n", manifest.app_version));
    md.push_str(&format!(
        "- **Commit:** `{}`\n",
        manifest.git_head.as_deref().unwrap_or("unknown")
    ));
    md.push_str(&format!("- **Platform:** `{} ({})`\n", manifest.os, manifest.arch));
    md.push_str(&format!("- **Crash kind:** `{}`\n", manifest.kind));
    md.push_str(&format!("- **Timestamp (UTC):** `{}`\n", manifest.ts));
    if let Some(ref loc) = manifest.location {
        md.push_str(&format!("- **Location:** `{}`\n", redact_crash_text(loc)));
    }
    if let Some(ref thread) = manifest.thread {
        md.push_str(&format!("- **Thread:** `{}`\n", redact_crash_text(thread)));
    }
    if let Some(uptime) = manifest.session_uptime_secs {
        md.push_str(&format!("- **Session uptime:** `{}s`\n", uptime));
    }

    md.push_str("\n## Error Message\n```\n");
    md.push_str(&redact_crash_text(&manifest.message));
    md.push_str("\n```\n");

    let bt_trimmed = backtrace.trim();
    if !bt_trimmed.is_empty() {
        md.push_str("\n<details>\n<summary>Backtrace (redacted)</summary>\n\n```\n");
        let excerpt: String = bt_trimmed.lines().take(60).collect::<Vec<_>>().join("\n");
        md.push_str(&redact_crash_text(&excerpt));
        md.push_str("\n```\n</details>\n");
    }

    let log_lines: Vec<&str> = logs_tail.lines().collect();
    if !log_lines.is_empty() {
        let start = log_lines.len().saturating_sub(40);
        let tail = log_lines[start..].join("\n");
        md.push_str("\n<details>\n<summary>Recent Backend Logs (last 40 lines, redacted)</summary>\n\n```\n");
        md.push_str(&redact_crash_text(&tail));
        md.push_str("\n```\n</details>\n");
    }

    md.push_str("\n## Steps to Reproduce (optional)\n1. \n");
    md
}

/// Parses a macOS JSON v2 `.ips` crash report (header JSON line + payload JSON body) to extract
/// signal, exception type, top crashed-thread symbol, and a compact backtrace excerpt.
pub fn parse_macos_ips_summary(raw: &str) -> Option<IpsCrashSummary> {
    // `.ips` v2 files begin with a single-line JSON header followed by the full JSON body.
    let body_str = match raw.find('\n') {
        Some(idx) if raw[..idx].trim_start().starts_with('{') => raw[idx + 1..].trim(),
        _ => raw.trim(),
    };
    let val: serde_json::Value = serde_json::from_str(body_str).ok()?;

    let signal = val
        .pointer("/termination/indicator")
        .or_else(|| val.pointer("/termination/signal"))
        .or_else(|| val.pointer("/exception/signal"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    let exc_type = val
        .pointer("/exception/type")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let exc_subtype = val
        .pointer("/exception/subtype")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let exception = match (exc_type, exc_subtype) {
        (Some(t), Some(st)) => Some(format!("{t} ({st})")),
        (Some(t), None) => Some(t.to_string()),
        (None, Some(st)) => Some(st.to_string()),
        (None, None) => None,
    };

    let used_images = val
        .get("usedImages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let image_name = |idx: usize| -> String {
        used_images
            .get(idx)
            .and_then(|img| img.get("name").and_then(|v| v.as_str()))
            .unwrap_or("unknown")
            .to_string()
    };

    let threads = val.get("threads").and_then(|v| v.as_array());
    let faulting_idx = val
        .get("faultingThread")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);
    let crashed_thread = threads.and_then(|arr| {
        faulting_idx
            .and_then(|i| arr.get(i))
            .or_else(|| {
                arr.iter()
                    .find(|t| t.get("triggered").and_then(|v| v.as_bool()) == Some(true))
            })
            .or_else(|| arr.first())
    });

    let mut top_frame: Option<String> = None;
    let mut lines = Vec::new();
    if let Some(frames) = crashed_thread
        .and_then(|t| t.get("frames"))
        .and_then(|v| v.as_array())
    {
        for (i, frame) in frames.iter().take(20).enumerate() {
            let img = frame
                .get("imageIndex")
                .and_then(|v| v.as_u64())
                .map(|idx| image_name(idx as usize))
                .unwrap_or_else(|| "?".to_string());
            let sym = frame
                .get("symbol")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let offset = frame
                .get("symbolLocation")
                .or_else(|| frame.get("imageOffset"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let formatted = match sym {
                Some(s) => format!("{i:>2}: {img} :: {s} + {offset}"),
                None => format!("{i:>2}: {img} + 0x{offset:x}"),
            };
            if top_frame.is_none() {
                if let Some(s) = sym {
                    // Prefer first non-abort/non-kernel frame if possible; fall back below.
                    let is_generic_abort = matches!(
                        s,
                        "__pthread_kill" | "pthread_kill" | "abort" | "rust_begin_unwind"
                    );
                    if !is_generic_abort {
                        top_frame = Some(format!("{img}:{s}"));
                    }
                }
            }
            lines.push(formatted);
        }
        if top_frame.is_none() {
            top_frame = frames.first().and_then(|f| {
                f.get("symbol")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
        }
    }

    Some(IpsCrashSummary {
        signal,
        exception,
        top_frame,
        backtrace_excerpt: lines.join("\n"),
    })
}

fn is_bugle_ips_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if !lower.ends_with(".ips") {
        return false;
    }
    lower.starts_with("bugle")
        || lower.starts_with("computer-hud")
        || lower.starts_with("com.bugle.")
}

/// Searches macOS DiagnosticReports directories for the newest unharvested Bugle `.ips` crash dump
/// written at or after `session_started_ms` (with 5s clock slack).
pub fn find_matching_macos_ips_report(
    search_dirs: &[PathBuf],
    session_started_ms: i64,
    already_harvested: &HashSet<String>,
) -> Option<PathBuf> {
    let min_ms = session_started_ms.saturating_sub(5_000);
    let mut best: Option<(i64, PathBuf)> = None;
    for dir in search_dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !is_bugle_ips_filename(name) {
                continue;
            }
            let path_str = path.to_string_lossy().to_string();
            if already_harvested.contains(&path_str) {
                continue;
            }
            let mtime_ms = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);
            if mtime_ms < min_ms {
                continue;
            }
            if best.as_ref().is_none_or(|(prev_ms, _)| mtime_ms > *prev_ms) {
                best = Some((mtime_ms, path));
            }
        }
    }
    best.map(|(_, p)| p)
}

#[cfg(target_os = "macos")]
fn default_macos_diagnostic_dirs() -> Vec<PathBuf> {
    let Some(home) = dirs::home_dir() else {
        return Vec::new();
    };
    let base = home.join("Library").join("Logs").join("DiagnosticReports");
    vec![base.clone(), base.join("Retired")]
}

#[cfg(not(target_os = "macos"))]
fn default_macos_diagnostic_dirs() -> Vec<PathBuf> {
    Vec::new()
}

fn write_private_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    file.write_all(bytes)
}

fn append_crash_timeline(base_dir: &Path, now: DateTime<Utc>, manifest: &CrashBundleManifest) {
    use std::io::Write;
    let event = CrashTimelineEvent {
        kind: "crash",
        ts: &manifest.ts,
        id: &manifest.id,
        crash_kind: &manifest.kind,
        signature: &manifest.signature,
        message: &manifest.message,
        location: manifest.location.as_deref(),
        git_head: manifest.git_head.as_deref(),
        bundle_dir: &manifest.bundle_dir,
    };
    let Ok(mut line) = serde_json::to_string(&event) else {
        return;
    };
    line.push('\n');
    let path = timeline_path_for(base_dir, now);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    if let Ok(mut f) = opts.open(&path) {
        let _ = f.write_all(line.as_bytes());
    }
}

#[allow(clippy::too_many_arguments)]
fn write_crash_bundle(
    base_dir: &Path,
    now: DateTime<Utc>,
    kind: &str,
    message: &str,
    location: Option<String>,
    thread: Option<String>,
    top_frame: Option<&str>,
    backtrace: &str,
    logs: &str,
    app_version: &str,
    git_head: Option<String>,
    session: Option<&ActiveSessionSentinel>,
    os_crash_source_path: Option<&Path>,
) -> std::io::Result<CrashBundleManifest> {
    let id = format!(
        "crash-{}",
        &uuid::Uuid::new_v4().simple().to_string()[..10]
    );
    let stamp = now.format("%Y%m%d-%H%M%S");
    let kind_slug: String = kind
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let dir = crashes_dir(base_dir).join(format!("{stamp}-{kind_slug}-{id}"));
    std::fs::create_dir_all(&dir)?;

    let redacted_message = truncate_chars(&redact_crash_text(message), MAX_CRASH_MESSAGE_CHARS);
    let redacted_location = location
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(normalize_repo_location);
    let signature = build_crash_signature(
        kind,
        &redacted_message,
        redacted_location.as_deref(),
        top_frame,
    );
    let now_ms = now.timestamp_millis();
    let session_uptime_secs = session.map(|s| {
        now_ms
            .saturating_sub(s.started_ts_ms)
            .max(0) as u64
            / 1000
    });

    let os_crash_path = os_crash_source_path.map(|p| p.to_string_lossy().to_string());
    if let Some(src_ips) = os_crash_source_path {
        if let Ok(raw_ips) = std::fs::read(src_ips) {
            let _ = write_private_file(&dir.join("os-crash.ips"), &raw_ips);
        }
    }

    let manifest = CrashBundleManifest {
        id,
        ts: now.to_rfc3339(),
        ts_ms: now_ms,
        kind: kind.to_string(),
        signature,
        message: redacted_message,
        location: redacted_location,
        thread: thread.map(|t| redact_crash_text(&t)),
        app_version: app_version.to_string(),
        git_head,
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        session_id: session.map(|s| s.session_id.clone()),
        session_uptime_secs,
        bundle_dir: dir.to_string_lossy().to_string(),
        os_crash_path,
    };

    let redacted_bt = truncate_bytes(&redact_crash_text(backtrace), MAX_BACKTRACE_BYTES);
    let redacted_logs = truncate_bytes(&redact_crash_text(logs), MAX_BACKTRACE_BYTES);
    let issue_md = format_crash_github_issue_markdown(&manifest, &redacted_bt, &redacted_logs);

    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    write_private_file(&dir.join("manifest.json"), &manifest_bytes)?;
    if !redacted_bt.trim().is_empty() {
        write_private_file(&dir.join("backtrace.txt"), redacted_bt.as_bytes())?;
    }
    if !redacted_logs.trim().is_empty() {
        write_private_file(&dir.join("logs.txt"), redacted_logs.as_bytes())?;
    }
    write_private_file(&dir.join("github-issue.md"), issue_md.as_bytes())?;

    append_crash_timeline(base_dir, now, &manifest);
    Ok(manifest)
}

/// Scans all saved `dev-recorder/crashes/*/manifest.json` files on disk.
pub fn scan_crash_manifests(base_dir: &Path) -> Vec<CrashBundleManifest> {
    let dir = crashes_dir(base_dir);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let manifest_path = entry.path().join("manifest.json");
        let Ok(raw) = std::fs::read_to_string(&manifest_path) else {
            continue;
        };
        if let Ok(manifest) = serde_json::from_str::<CrashBundleManifest>(&raw) {
            out.push(manifest);
        }
    }
    out.sort_by_key(|a| std::cmp::Reverse(a.ts_ms));
    out
}

/// Starts a Crash Flight Recorder session:
/// 1. Reads any stale `active-session.json` left by an unclean previous exit.
/// 2. Harvests any matching macOS `.ips` crash report (and in release builds, records unclean exits
///    even without an OS dump; in debug builds, skips bare `Ctrl+C` / `pnpm dev` reloads unless
///    an OS crash report exists).
/// 3. Writes the fresh `active-session.json` sentinel for this process.
pub fn begin_crash_recorder_session_in(
    base_dir: &Path,
    app_version: &str,
    is_debug: bool,
    diagnostic_dirs: &[PathBuf],
) -> SessionBootReport {
    let mut all_disk_manifests = scan_crash_manifests(base_dir);
    let recorded_sessions: HashSet<String> = all_disk_manifests
        .iter()
        .filter_map(|m| m.session_id.clone())
        .collect();
    let harvested_ips: HashSet<String> = all_disk_manifests
        .iter()
        .filter_map(|m| m.os_crash_path.clone())
        .collect();

    let sentinel_path = base_dir.join(ACTIVE_SESSION_FILENAME);
    let mut recovered_unclean_crash: Option<CrashBundleManifest> = None;

    if let Ok(raw) = std::fs::read_to_string(&sentinel_path) {
        if let Ok(prev) = serde_json::from_str::<ActiveSessionSentinel>(&raw) {
            let already_has_crash = recorded_sessions.contains(&prev.session_id);
            if !already_has_crash {
                let matched_ips = find_matching_macos_ips_report(
                    diagnostic_dirs,
                    prev.started_ts_ms,
                    &harvested_ips,
                );
                let should_record = matched_ips.is_some() || !prev.is_debug;
                if should_record {
                    let ips_summary = matched_ips
                        .as_deref()
                        .and_then(|p| std::fs::read_to_string(p).ok())
                        .and_then(|txt| parse_macos_ips_summary(&txt));
                    let (msg, loc, top_frame, bt) = match ips_summary {
                        Some(sum) => {
                            let signal_label = sum
                                .signal
                                .clone()
                                .or_else(|| sum.exception.clone())
                                .unwrap_or_else(|| "NATIVE_CRASH".to_string());
                            let message = match (&sum.signal, &sum.exception) {
                                (Some(s), Some(e)) => {
                                    format!("Previous session terminated abnormally ({s}: {e})")
                                }
                                (Some(s), None) => {
                                    format!("Previous session terminated abnormally ({s})")
                                }
                                (None, Some(e)) => {
                                    format!("Previous session terminated abnormally ({e})")
                                }
                                (None, None) => {
                                    "Previous session terminated abnormally (OS crash report captured)"
                                        .to_string()
                                }
                            };
                            (
                                message,
                                Some(signal_label),
                                sum.top_frame,
                                sum.backtrace_excerpt,
                            )
                        }
                        None => (
                            "Previous session exited unexpectedly without clean shutdown (possible native crash, SIGKILL, or OOM)"
                                .to_string(),
                            Some("no_os_report".to_string()),
                            None,
                            String::new(),
                        ),
                    };

                    let now = Utc::now();
                    if let Ok(manifest) = write_crash_bundle(
                        base_dir,
                        now,
                        "unclean_exit",
                        &msg,
                        loc,
                        None,
                        top_frame.as_deref(),
                        &bt,
                        "",
                        &prev.app_version,
                        prev.git_head.clone(),
                        Some(&prev),
                        matched_ips.as_deref(),
                    ) {
                        all_disk_manifests.insert(0, manifest.clone());
                        recovered_unclean_crash = Some(manifest);
                    }
                }
            }
        }
    }

    let now_ms = Utc::now().timestamp_millis();
    let current = ActiveSessionSentinel {
        session_id: format!(
            "sess-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..12]
        ),
        pid: std::process::id(),
        started_ts_ms: now_ms,
        app_version: app_version.to_string(),
        git_head: current_git_head_cached(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        is_debug,
    };
    *current_session_slot().lock() = Some(current.clone());
    if let Ok(bytes) = serde_json::to_vec_pretty(&current) {
        let _ = write_private_file(&sentinel_path, &bytes);
    }

    SessionBootReport {
        current_session: current,
        recovered_unclean_crash,
        all_disk_manifests,
    }
}

pub fn begin_crash_recorder_session(app_version: &str, is_debug: bool) -> SessionBootReport {
    let base_dir = dev_recorder_dir();
    let dirs = default_macos_diagnostic_dirs();
    begin_crash_recorder_session_in(&base_dir, app_version, is_debug, &dirs)
}

/// Removes `active-session.json` during clean app shutdown so next launch knows the exit was clean.
pub fn end_crash_recorder_session_in(base_dir: &Path) {
    let sentinel_path = base_dir.join(ACTIVE_SESSION_FILENAME);
    let _ = std::fs::remove_file(sentinel_path);
}

pub fn end_crash_recorder_session() {
    end_crash_recorder_session_in(&dev_recorder_dir());
}

/// Records a frontend React ErrorBoundary or unhandled JS error/rejection bundle on disk.
pub fn record_frontend_crash_bundle_in(
    base_dir: &Path,
    input: FrontendCrashInput,
) -> std::io::Result<CrashBundleManifest> {
    let session = current_crash_session();
    let kind = if input.kind.eq_ignore_ascii_case("frontend_rejection") {
        "frontend_rejection"
    } else {
        "frontend_error"
    };
    let mut bt = String::new();
    if let Some(stack) = input.stack.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        bt.push_str("=== JS Stack ===\n");
        bt.push_str(stack);
        bt.push('\n');
    }
    if let Some(comp) = input
        .component_stack
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !bt.is_empty() {
            bt.push('\n');
        }
        bt.push_str("=== React Component Stack ===\n");
        bt.push_str(comp);
        bt.push('\n');
    }
    let logs = snapshot_recent_logs();
    let git_head = session
        .as_ref()
        .and_then(|s| s.git_head.clone())
        .or_else(current_git_head_cached);
    write_crash_bundle(
        base_dir,
        Utc::now(),
        kind,
        &input.message,
        input.location,
        Some("webview-main".to_string()),
        None,
        &bt,
        &logs,
        &input.app_version,
        git_head,
        session.as_ref(),
        None,
    )
}

pub fn record_frontend_crash_bundle(
    input: FrontendCrashInput,
) -> std::io::Result<CrashBundleManifest> {
    record_frontend_crash_bundle_in(&dev_recorder_dir(), input)
}

/// Installs a global `std::panic::set_hook` that synchronously writes a redacted crash bundle
/// (`manifest.json`, `backtrace.txt`, `logs.txt`, `github-issue.md`) under `dev-recorder/crashes/`
/// without touching Tokio or SQLite locks, then delegates to the previous panic hook.
pub fn install_rust_panic_hook(app_version: &'static str) {
    let base_dir = dev_recorder_dir();
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if PANIC_IN_PROGRESS
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            let payload_msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = info.payload().downcast_ref::<String>() {
                s.clone()
            } else {
                "non-string panic payload".to_string()
            };
            let location = info
                .location()
                .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()));
            let thread_name = std::thread::current()
                .name()
                .unwrap_or("unnamed")
                .to_string();
            let bt = std::backtrace::Backtrace::force_capture().to_string();
            let logs = snapshot_recent_logs();
            let session = current_crash_session();
            let git_head = session
                .as_ref()
                .and_then(|s| s.git_head.clone())
                .or_else(current_git_head_cached);

            let _ = write_crash_bundle(
                &base_dir,
                Utc::now(),
                "rust_panic",
                &payload_msg,
                location,
                Some(thread_name),
                None,
                &bt,
                &logs,
                app_version,
                git_head,
                session.as_ref(),
                None,
            );
            PANIC_IN_PROGRESS.store(false, Ordering::SeqCst);
        }
        prev_hook(info);
    }));
}

/// Ensures mtime helper compiles cleanly across platforms in tests.
#[allow(dead_code)]
fn _system_time_ms(t: SystemTime) -> i64 {
    t.duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_millis() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bugle-crash-recorder-{label}-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn redacts_home_usernames_and_secrets_and_builds_stable_signatures() {
        let raw = "panic at /Users/alice/mycode/bugle/apps/desktop/src-tauri/src/attention.rs:42 with key sk-proj-abcdefghijklmnopqrstuvwxyz123456";
        let redacted = redact_crash_text(raw);
        assert!(!redacted.contains("/Users/alice/"));
        assert!(redacted.contains("/Users/<user>/"));
        assert!(!redacted.contains("sk-proj-abcdefghijklmnopqrstuvwxyz123456"));

        let sig = build_crash_signature(
            "rust_panic",
            "index out of bounds",
            Some("/Users/alice/mycode/bugle/apps/desktop/src-tauri/src/attention.rs:42:5"),
            None,
        );
        assert_eq!(sig, "panic:apps/desktop/src-tauri/src/attention.rs:42:5");

        let js_sig = build_crash_signature(
            "frontend_error",
            "TypeError: Cannot read properties of undefined\nat App.tsx:10",
            None,
            None,
        );
        assert_eq!(
            js_sig,
            "js_error:TypeError: Cannot read properties of undefined"
        );
    }

    #[test]
    fn parses_macos_ips_v2_and_recovers_unclean_session_with_ips_attachment() {
        let base = temp_dir("ips");
        let diag_dir = base.join("diag");
        std::fs::create_dir_all(&diag_dir).unwrap();

        let prev = ActiveSessionSentinel {
            session_id: "sess-crashed-1".into(),
            pid: 99999,
            started_ts_ms: Utc::now().timestamp_millis() - 10_000,
            app_version: "0.2.0".into(),
            git_head: Some("deadbee".into()),
            os: "macos".into(),
            arch: "aarch64".into(),
            is_debug: true,
        };
        std::fs::write(
            base.join(ACTIVE_SESSION_FILENAME),
            serde_json::to_vec(&prev).unwrap(),
        )
        .unwrap();

        let ips_content = format!(
            "{}\n{}",
            r#"{"app_name":"bugle-desktop","timestamp":"2026-12-30 10:00:00.00 +0000"}"#,
            serde_json::json!({
                "exception": { "type": "EXC_CRASH", "signal": "SIGABRT" },
                "termination": { "indicator": "SIGABRT" },
                "faultingThread": 0,
                "usedImages": [
                    { "name": "libsystem_kernel.dylib" },
                    { "name": "bugle-desktop" }
                ],
                "threads": [
                    {
                        "triggered": true,
                        "frames": [
                            { "imageIndex": 0, "symbol": "__pthread_kill", "symbolLocation": 8 },
                            { "imageIndex": 1, "symbol": "bugle_desktop::attention::focus_item", "symbolLocation": 44 }
                        ]
                    }
                ]
            })
        );
        let ips_path = diag_dir.join("bugle-desktop-2026-12-30-100000.ips");
        std::fs::write(&ips_path, &ips_content).unwrap();

        let parsed = parse_macos_ips_summary(&ips_content).unwrap();
        assert_eq!(parsed.signal.as_deref(), Some("SIGABRT"));
        assert_eq!(
            parsed.top_frame.as_deref(),
            Some("bugle-desktop:bugle_desktop::attention::focus_item")
        );

        // Even in debug mode, a matching `.ips` crash report triggers recovery!
        let report =
            begin_crash_recorder_session_in(&base, "0.2.0", true, std::slice::from_ref(&diag_dir));
        let crash = report
            .recovered_unclean_crash
            .expect("should recover crash when matching .ips exists");
        assert_eq!(crash.kind, "unclean_exit");
        assert_eq!(
            crash.signature,
            "native:SIGABRT:bugle-desktop:bugle_desktop::attention::focus_item"
        );
        assert!(Path::new(&crash.bundle_dir).join("os-crash.ips").exists());
        assert!(Path::new(&crash.bundle_dir).join("github-issue.md").exists());

        // Negative guard: in debug mode with NO new `.ips` dump (e.g. Ctrl+C / pnpm dev reload),
        // starting a new session must NOT create a false-positive unclean_exit crash.
        let report2 =
            begin_crash_recorder_session_in(&base, "0.2.0", true, std::slice::from_ref(&diag_dir));
        assert!(report2.recovered_unclean_crash.is_none());

        // Clean shutdown removes sentinel, so release boot afterwards reports no crash.
        end_crash_recorder_session_in(&base);
        assert!(!base.join(ACTIVE_SESSION_FILENAME).exists());
        let report3 = begin_crash_recorder_session_in(&base, "0.2.0", false, &[diag_dir]);
        assert!(report3.recovered_unclean_crash.is_none());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn records_frontend_crash_bundle_with_redacted_github_issue_template() {
        let base = temp_dir("frontend");
        let manifest = record_frontend_crash_bundle_in(
            &base,
            FrontendCrashInput {
                kind: "frontend_error".into(),
                message: "TypeError: Cannot read properties of null in /Users/alice/work".into(),
                stack: Some("at AttentionQueueDrawer (AttentionQueueDrawer.tsx:120:5)".into()),
                component_stack: Some("in AttentionQueueDrawer\nin App".into()),
                location: Some("AttentionQueueDrawer.tsx:120".into()),
                app_version: "0.2.0".into(),
            },
        )
        .unwrap();

        assert_eq!(manifest.kind, "frontend_error");
        assert!(!manifest.message.contains("/Users/alice/"));
        let issue_md =
            std::fs::read_to_string(Path::new(&manifest.bundle_dir).join("github-issue.md"))
                .unwrap();
        assert!(issue_md.contains("# Crash Report:"));
        assert!(issue_md.contains("AttentionQueueDrawer"));
        assert!(!issue_md.contains("/Users/alice/"));

        let _ = std::fs::remove_dir_all(&base);
    }
}
