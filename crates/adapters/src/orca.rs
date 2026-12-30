use crate::{run_cmd_with_timeout, SessionAdapter};
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use perception::{
    normalize_context_key_part, truncate_context_label, AxFocusedContext, ContextEnricher,
};
use shared_types::{
    ActiveWindowInfo, AgentTargetConfig, AgentTargetKind, DiscoveredSession,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

// ============================================================================
// 1. Orca Context Enricher (`perception::ContextEnricher`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct OrcaActiveWorktree {
    worktree_id: String,
    repo: String,
    display_name: String,
    active_pane_key: Option<String>,
    active_pane_title: Option<String>,
    active_terminal_handle: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OrcaPaneHandle {
    worktree_id: String,
    pane_key: String,
    handle: String,
}

struct OrcaCache {
    last_refresh: Option<Instant>,
    value: Option<OrcaActiveWorktree>,
    /// Bounded recent `(worktree_id, pane_key, terminal_handle)` cache populated from every
    /// `orca terminal list --worktree active` refresh so Switch-to-Submit ("Fire & Walk Away")
    /// can target the *previous* Orca pane in 0 ms even after `value` moves to the new pane.
    recent_handles: Vec<OrcaPaneHandle>,
}

fn orca_cache_state() -> (
    &'static parking_lot::Mutex<OrcaCache>,
    &'static AtomicBool,
    &'static AtomicBool,
) {
    static CACHE: OnceLock<parking_lot::Mutex<OrcaCache>> = OnceLock::new();
    static IN_FLIGHT: AtomicBool = AtomicBool::new(false);
    static REFRESH_NEEDED: AtomicBool = AtomicBool::new(false);
    let mutex = CACHE.get_or_init(|| {
        parking_lot::Mutex::new(OrcaCache {
            last_refresh: None,
            value: None,
            recent_handles: Vec::new(),
        })
    });
    (mutex, &IN_FLIGHT, &REFRESH_NEEDED)
}

/// Parses `(worktree_id, pane_key)` back out of an Orca `context_key` produced by
/// `format_orca_context` (e.g. `"orca:<wt_id>|pane:<tabId>:<leafId>"`), serving as a
/// fallback when `current_orca_pane` was not yet cached when dictation started.
pub fn parse_orca_pane_from_context_key(context_key: &str) -> Option<(String, Option<String>)> {
    let rest = context_key.trim().strip_prefix("orca:")?;
    if rest.is_empty() {
        return None;
    }
    if let Some((wt, pane)) = rest.split_once("|pane:") {
        let wt = wt.trim();
        let pane = pane.trim();
        if wt.is_empty() && pane.is_empty() {
            return None;
        }
        return Some((
            wt.to_string(),
            (!pane.is_empty()).then(|| pane.to_string()),
        ));
    }
    let wt = rest.split('|').next().unwrap_or("").trim();
    if wt.is_empty() {
        return None;
    }
    Some((wt.to_string(), None))
}

fn record_recent_orca_handles(recent: &mut Vec<OrcaPaneHandle>, entries: Vec<OrcaPaneHandle>) {
    const MAX_RECENT_HANDLES: usize = 128;
    for entry in entries {
        let wt = entry.worktree_id.trim().to_string();
        let pane = entry.pane_key.trim().to_string();
        let handle = entry.handle.trim().to_string();
        if handle.is_empty() || (wt.is_empty() && pane.is_empty()) {
            continue;
        }
        recent.retain(|e| !(e.worktree_id == wt && e.pane_key.eq_ignore_ascii_case(&pane)));
        recent.push(OrcaPaneHandle {
            worktree_id: wt,
            pane_key: pane,
            handle,
        });
    }
    if recent.len() > MAX_RECENT_HANDLES {
        let drain_count = recent.len() - MAX_RECENT_HANDLES;
        recent.drain(0..drain_count);
    }
}

fn lookup_recent_orca_handle(
    recent: &[OrcaPaneHandle],
    worktree_id: &str,
    pane_key: Option<&str>,
) -> Option<String> {
    let wanted_wt = worktree_id.trim();
    let wanted_pane = pane_key.map(str::trim).filter(|s| !s.is_empty());

    if let Some(wp) = wanted_pane {
        if !wanted_wt.is_empty() {
            if let Some(found) = recent
                .iter()
                .rev()
                .find(|e| e.worktree_id == wanted_wt && e.pane_key.eq_ignore_ascii_case(wp))
            {
                return Some(found.handle.clone());
            }
        }
        if let Some(found) = recent.iter().rev().find(|e| {
            (wanted_wt.is_empty() || e.worktree_id.is_empty())
                && e.pane_key.eq_ignore_ascii_case(wp)
        }) {
            return Some(found.handle.clone());
        }
        return None;
    }

    if !wanted_wt.is_empty() {
        return recent
            .iter()
            .rev()
            .find(|e| e.worktree_id == wanted_wt)
            .map(|e| e.handle.clone());
    }

    None
}

fn extract_orca_terminal_handles_from_json(val: &serde_json::Value) -> Vec<OrcaPaneHandle> {
    let Some(terminals) = val.pointer("/result/terminals").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for t in terminals {
        let connected = t.get("connected").and_then(|v| v.as_bool()).unwrap_or(false);
        let writable = t.get("writable").and_then(|v| v.as_bool()).unwrap_or(false);
        let orphaned = t.get("orphaned").and_then(|v| v.as_bool()).unwrap_or(false);
        if !connected || !writable || orphaned {
            continue;
        }
        let Some(handle) = t.get("handle").and_then(|v| v.as_str()).map(str::trim) else {
            continue;
        };
        if handle.is_empty() {
            continue;
        }
        let t_wt = t.get("worktreeId").and_then(|v| v.as_str()).unwrap_or("").trim();
        let tab_id = t.get("tabId").and_then(|v| v.as_str()).unwrap_or("").trim();
        let leaf_id = t.get("leafId").and_then(|v| v.as_str()).unwrap_or("").trim();
        let candidate_pane = if !tab_id.is_empty() && !leaf_id.is_empty() {
            format!("{tab_id}:{leaf_id}")
        } else if !leaf_id.is_empty() {
            leaf_id.to_string()
        } else {
            tab_id.to_string()
        };
        out.push(OrcaPaneHandle {
            worktree_id: t_wt.to_string(),
            pane_key: candidate_pane,
            handle: handle.to_string(),
        });
    }
    out
}

fn contains_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    haystack
        .as_bytes()
        .windows(n.len())
        .any(|w| w.eq_ignore_ascii_case(n))
}

pub fn is_orca_app(info: &ActiveWindowInfo) -> bool {
    info.app_name.trim().eq_ignore_ascii_case("orca")
        || info
            .bundle_id
            .as_deref()
            .map(|b| contains_ignore_ascii_case(b, "orca"))
            .unwrap_or(false)
}

/// Returns the cached `(worktree_id, active_pane_key)` for the most recently focused Orca pane
/// without blocking on CLI calls. Used to safely target the previous Orca pane when accelerating
/// Smart Turn auto-submit across a context switch.
pub fn current_cached_orca_pane_target() -> Option<(String, Option<String>)> {
    let (mutex, _, _) = orca_cache_state();
    let guard = mutex.lock();
    let wt = guard.value.as_ref()?;
    if wt.worktree_id.trim().is_empty() && wt.active_pane_key.is_none() {
        return None;
    }
    Some((wt.worktree_id.clone(), wt.active_pane_key.clone()))
}

fn match_orca_terminal_handle_in_json(
    val: &serde_json::Value,
    worktree_id: &str,
    pane_key: Option<&str>,
) -> Option<String> {
    let terminals = val.pointer("/result/terminals").and_then(|v| v.as_array())?;
    let wanted_pane = pane_key.map(str::trim).filter(|s| !s.is_empty());
    let wanted_wt = worktree_id.trim();

    let mut fallback_pane_match: Option<String> = None;
    for t in terminals {
        let connected = t.get("connected").and_then(|v| v.as_bool()).unwrap_or(false);
        let writable = t.get("writable").and_then(|v| v.as_bool()).unwrap_or(false);
        let orphaned = t.get("orphaned").and_then(|v| v.as_bool()).unwrap_or(false);
        if !connected || !writable || orphaned {
            continue;
        }
        let Some(handle) = t.get("handle").and_then(|v| v.as_str()) else {
            continue;
        };
        let t_wt = t.get("worktreeId").and_then(|v| v.as_str()).unwrap_or("").trim();
        let tab_id = t.get("tabId").and_then(|v| v.as_str()).unwrap_or("").trim();
        let leaf_id = t.get("leafId").and_then(|v| v.as_str()).unwrap_or("").trim();
        let candidate_pane = if !tab_id.is_empty() && !leaf_id.is_empty() {
            format!("{tab_id}:{leaf_id}")
        } else if !leaf_id.is_empty() {
            leaf_id.to_string()
        } else {
            tab_id.to_string()
        };

        if let Some(wp) = wanted_pane {
            if candidate_pane.eq_ignore_ascii_case(wp) {
                if wanted_wt.is_empty() || t_wt == wanted_wt {
                    return Some(handle.to_string());
                }
                if t_wt.is_empty() && fallback_pane_match.is_none() {
                    fallback_pane_match = Some(handle.to_string());
                }
            }
        } else if !wanted_wt.is_empty() && t_wt == wanted_wt {
            return Some(handle.to_string());
        }
    }
    fallback_pane_match
}

fn build_orca_send_enter_args(handle: &str) -> Vec<String> {
    // Note: Orca CLI rejects `--text=` with `invalid_argument: Missing value for --text`,
    // whereas `--enter` alone sends a bare Enter keystroke cleanly to the target terminal.
    vec![
        "terminal".to_string(),
        "send".to_string(),
        format!("--terminal={handle}"),
        "--enter".to_string(),
        "--json".to_string(),
    ]
}

fn build_orca_terminal_list_args(worktree_id: &str) -> Vec<String> {
    let wt = worktree_id.trim();
    let mut args = vec!["terminal".to_string(), "list".to_string()];
    if !wt.is_empty() {
        args.push("--worktree".to_string());
        args.push(wt.to_string());
    }
    args.push("--limit".to_string());
    args.push("100".to_string());
    args.push("--json".to_string());
    args
}

async fn send_enter_to_orca_handle(bin: &Path, handle: &str) -> bool {
    let mut send_cmd = tokio::process::Command::new(bin);
    send_cmd.args(build_orca_send_enter_args(handle));
    let res = match run_cmd_with_timeout(send_cmd, Duration::from_secs(5), "`orca terminal send`")
        .await
    {
        Ok(res) => res,
        Err(err) => {
            tracing::warn!(handle, error = %err, "orca terminal send --enter failed");
            return false;
        }
    };
    if !res.status.success() {
        tracing::warn!(
            handle,
            status = %res.status,
            stdout = %String::from_utf8_lossy(&res.stdout).trim(),
            stderr = %String::from_utf8_lossy(&res.stderr).trim(),
            "orca terminal send --enter returned non-zero status"
        );
        return false;
    }
    if let Ok(resp) = serde_json::from_slice::<serde_json::Value>(&res.stdout) {
        if resp.get("ok").and_then(|v| v.as_bool()) == Some(false) {
            tracing::warn!(
                handle,
                response = %resp,
                "orca terminal send --enter rejected by Orca"
            );
            return false;
        }
    }
    true
}

fn match_cached_active_orca_handle(
    wt: &OrcaActiveWorktree,
    worktree_id: &str,
    pane_key: Option<&str>,
) -> Option<String> {
    let wanted_wt = worktree_id.trim();
    let wt_matches = wanted_wt.is_empty() || wt.worktree_id.trim() == wanted_wt;
    if !wt_matches {
        return None;
    }
    let wanted_pane = pane_key.map(str::trim).filter(|s| !s.is_empty());
    let pane_matches = match wanted_pane {
        Some(wp) => wt
            .active_pane_key
            .as_deref()
            .map(str::trim)
            .is_some_and(|pk| pk.eq_ignore_ascii_case(wp)),
        None => !wanted_wt.is_empty(),
    };
    if pane_matches {
        wt.active_terminal_handle.clone()
    } else {
        None
    }
}

/// Sends an Enter submit key directly to the specified Orca terminal pane (`worktree_id`, `pane_key`)
/// via the Orca CLI so context-switch acceleration submits the previous Orca pane without touching
/// whichever pane or app the user just switched to. Returns `true` if delivered.
pub async fn send_enter_to_orca_pane(worktree_id: &str, pane_key: Option<&str>) -> bool {
    let Some(bin) = find_orca_bin() else {
        tracing::warn!("orca CLI binary not found for Switch-to-Submit");
        return false;
    };

    // Fast path: reuse the cached terminal handle for `(worktree_id, pane_key)` from either the
    // active pane or `recent_handles` (critical for Orca-to-Orca switches where `value` has
    // already moved to the newly focused pane).
    let cached_handle = {
        let (mutex, _, _) = orca_cache_state();
        let guard = mutex.lock();
        let active_match = guard
            .value
            .as_ref()
            .and_then(|wt| match_cached_active_orca_handle(wt, worktree_id, pane_key));
        active_match.or_else(|| {
            lookup_recent_orca_handle(&guard.recent_handles, worktree_id, pane_key)
        })
    };
    if let Some(handle) = cached_handle {
        if send_enter_to_orca_handle(&bin, &handle).await {
            return true;
        }
    }

    // Fallback: query the specific target worktree so users with >40 terminals across
    // worktrees never lose their target pane to global `--limit` truncation.
    let mut list_cmd = tokio::process::Command::new(&bin);
    list_cmd.args(build_orca_terminal_list_args(worktree_id));
    let Ok(output) =
        run_cmd_with_timeout(list_cmd, Duration::from_secs(4), "`orca terminal list`").await
    else {
        tracing::warn!(worktree_id, ?pane_key, "orca terminal list fallback timed out/failed");
        return false;
    };
    if !output.status.success() {
        tracing::warn!(
            worktree_id,
            ?pane_key,
            status = %output.status,
            "orca terminal list fallback returned non-zero status"
        );
        return false;
    }
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&output.stdout) else {
        return false;
    };
    let discovered = extract_orca_terminal_handles_from_json(&val);
    if !discovered.is_empty() {
        let (mutex, _, _) = orca_cache_state();
        let mut guard = mutex.lock();
        record_recent_orca_handles(&mut guard.recent_handles, discovered);
    }
    let Some(handle) = match_orca_terminal_handle_in_json(&val, worktree_id, pane_key) else {
        tracing::warn!(
            worktree_id,
            ?pane_key,
            "no matching writable Orca terminal found for Switch-to-Submit"
        );
        return false;
    };
    send_enter_to_orca_handle(&bin, &handle).await
}

/// Metadata for a live Orca terminal returned by `orca terminal list --json` / `show --json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrcaTerminalInfo {
    pub handle: String,
    pub incarnation_id: Option<String>,
    pub worktree_id: String,
    pub worktree_path: Option<String>,
    pub branch: Option<String>,
    pub pane_key: Option<String>,
    pub title: Option<String>,
    pub preview: Option<String>,
    pub writable: bool,
}

impl OrcaTerminalInfo {
    pub fn display_worktree(&self) -> String {
        if let Some(ref path) = self.worktree_path {
            if let Some(name) = Path::new(path).file_name().and_then(|s| s.to_str()) {
                if !name.trim().is_empty() {
                    return name.trim().to_string();
                }
            }
        }
        self.worktree_id
            .rsplit("::")
            .next()
            .and_then(|p| Path::new(p).file_name().and_then(|s| s.to_str()))
            .unwrap_or(self.worktree_id.as_str())
            .to_string()
    }

    pub fn display_branch(&self) -> Option<String> {
        self.branch
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|b| b.strip_prefix("refs/heads/").unwrap_or(b).to_string())
    }

    pub fn context_key(&self) -> String {
        match self.pane_key.as_deref().filter(|s| !s.is_empty()) {
            Some(pk) => format!("orca:{}|pane:{pk}", self.worktree_id),
            None => format!("orca:{}", self.worktree_id),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrcaWaitOutcome {
    Idle,
    Exited,
    TimedOut,
    Unavailable(String),
}

fn parse_orca_terminal_info_list(val: &serde_json::Value) -> Vec<OrcaTerminalInfo> {
    let Some(arr) = val
        .get("result")
        .and_then(|r| r.get("terminals"))
        .and_then(|t| t.as_array())
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(handle) = item
            .get("handle")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        if item.get("orphaned").and_then(|v| v.as_bool()) == Some(true) {
            continue;
        }
        let worktree_id = item
            .get("worktreeId")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let tab_id = item
            .get("tabId")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let leaf_id = item
            .get("leafId")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let pane_key = match (tab_id, leaf_id) {
            (Some(t), Some(l)) => Some(format!("{t}:{l}")),
            (Some(t), None) => Some(t.to_string()),
            (None, Some(l)) => Some(l.to_string()),
            (None, None) => None,
        };
        out.push(OrcaTerminalInfo {
            handle: handle.to_string(),
            incarnation_id: item
                .get("incarnationId")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            worktree_id,
            worktree_path: item
                .get("worktreePath")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            branch: item
                .get("branch")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            pane_key,
            title: item
                .get("title")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            preview: item
                .get("preview")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            writable: item
                .get("writable")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
        });
    }
    out
}

/// Lists live Orca terminals (optionally scoped to a worktree selector such as `"active"` or a worktree ID).
pub async fn list_orca_terminals(
    worktree_selector: Option<&str>,
    limit: usize,
) -> Result<Vec<OrcaTerminalInfo>> {
    let bin = find_orca_bin().ok_or_else(|| anyhow!("orca CLI binary not found"))?;
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.args(["terminal", "list"]);
    if let Some(wt) = worktree_selector.map(str::trim).filter(|s| !s.is_empty()) {
        cmd.args(["--worktree", wt]);
    }
    cmd.args(["--limit", &limit.clamp(1, 200).to_string(), "--json"]);
    let output = run_cmd_with_timeout(cmd, Duration::from_secs(5), "`orca terminal list`").await?;
    if !output.status.success() {
        return Err(anyhow!(
            "orca terminal list failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let val: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    Ok(parse_orca_terminal_info_list(&val))
}

/// Resolves full `OrcaTerminalInfo` (including `handle` and `incarnation_id`) for a `(worktree_id, pane_key)` pair.
pub async fn resolve_orca_terminal_info(
    worktree_id: &str,
    pane_key: Option<&str>,
) -> Option<OrcaTerminalInfo> {
    let wt = worktree_id.trim();
    let selector = (!wt.is_empty()).then_some(wt);
    let list = list_orca_terminals(selector, 100).await.ok()?;
    let wanted_pane = pane_key.map(str::trim).filter(|s| !s.is_empty());

    if let Some(wp) = wanted_pane {
        if let Some(exact) = list.iter().find(|t| {
            t.writable
                && (wt.is_empty() || t.worktree_id == wt)
                && t.pane_key
                    .as_deref()
                    .is_some_and(|pk| pk.eq_ignore_ascii_case(wp))
        }) {
            return Some(exact.clone());
        }
        if let Some(by_pane) = list.iter().find(|t| {
            t.writable
                && t.pane_key
                    .as_deref()
                    .is_some_and(|pk| pk.eq_ignore_ascii_case(wp))
        }) {
            return Some(by_pane.clone());
        }
    }
    list.into_iter()
        .find(|t| t.writable && (wt.is_empty() || t.worktree_id == wt))
}

/// Resolves the currently active Orca terminal (from cached pane target or `--worktree active`).
pub async fn resolve_active_orca_terminal_info() -> Option<OrcaTerminalInfo> {
    if let Some((wt_id, pane_key)) = current_cached_orca_pane_target() {
        if let Some(info) = resolve_orca_terminal_info(&wt_id, pane_key.as_deref()).await {
            return Some(info);
        }
    }
    let list = list_orca_terminals(Some("active"), 25).await.ok()?;
    list.into_iter().find(|t| t.writable)
}

/// Waits for an Orca terminal to reach `tui-idle` (or exit) using `orca terminal wait`.
/// Uses `kill_on_drop(true)` so aborting the watch future kills the child process immediately.
pub async fn wait_for_orca_terminal_idle(handle: &str, timeout_ms: u64) -> OrcaWaitOutcome {
    let Some(bin) = find_orca_bin() else {
        return OrcaWaitOutcome::Unavailable("orca CLI binary not found".to_string());
    };
    let timeout_ms = timeout_ms.clamp(1_000, 300_000);
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.args([
        "terminal",
        "wait",
        "--terminal",
        handle,
        "--for",
        "tui-idle",
        "--timeout-ms",
        &timeout_ms.to_string(),
        "--json",
    ]);
    cmd.stdin(std::process::Stdio::null());
    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::piped());
    cmd.kill_on_drop(true);

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => return OrcaWaitOutcome::Unavailable(err.to_string()),
    };
    let hard_timeout = Duration::from_millis(timeout_ms.saturating_add(5_000));
    let output = match tokio::time::timeout(hard_timeout, child.wait_with_output()).await {
        Ok(Ok(out)) => out,
        Ok(Err(err)) => return OrcaWaitOutcome::Unavailable(err.to_string()),
        Err(_) => return OrcaWaitOutcome::TimedOut,
    };

    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&output.stdout) {
        return parse_orca_wait_outcome(&val, output.status.success());
    }
    if output.status.success() {
        OrcaWaitOutcome::Idle
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        if stderr.to_ascii_lowercase().contains("timeout") {
            OrcaWaitOutcome::TimedOut
        } else {
            OrcaWaitOutcome::Unavailable(stderr)
        }
    }
}

fn parse_orca_wait_outcome(val: &serde_json::Value, exit_ok: bool) -> OrcaWaitOutcome {
    let ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(exit_ok);
    if !ok {
        let err_code = val
            .get("error")
            .and_then(|e| e.get("code").or_else(|| e.as_str().map(|_| e)))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let err_msg = val
            .get("error")
            .and_then(|e| e.get("message").and_then(|m| m.as_str()).or_else(|| e.as_str()))
            .unwrap_or(err_code);
        let low = format!("{err_code} {err_msg}").to_ascii_lowercase();
        if low.contains("timeout") || low.contains("timed_out") {
            return OrcaWaitOutcome::TimedOut;
        }
        if low.contains("exit") || low.contains("closed") || low.contains("not_found") {
            return OrcaWaitOutcome::Exited;
        }
        return OrcaWaitOutcome::Unavailable(err_msg.to_string());
    }

    let result = val.get("result");
    if result
        .and_then(|r| r.get("timedOut").or_else(|| r.get("timeout")))
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        return OrcaWaitOutcome::TimedOut;
    }
    if result
        .and_then(|r| r.get("satisfied"))
        .and_then(|v| v.as_bool())
        == Some(false)
    {
        return OrcaWaitOutcome::TimedOut;
    }
    let status = result
        .and_then(|r| {
            r.get("status")
                .or_else(|| r.get("terminal").and_then(|t| t.get("status")))
        })
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if status == "exited" || status == "closed" {
        return OrcaWaitOutcome::Exited;
    }
    OrcaWaitOutcome::Idle
}

fn parse_orca_read_tail(val: &serde_json::Value) -> String {
    let Some(term) = val.get("result").and_then(|r| r.get("terminal")) else {
        return String::new();
    };
    if let Some(lines) = term.get("tail").and_then(|t| t.as_array()) {
        return lines
            .iter()
            .filter_map(|v| v.as_str())
            .collect::<Vec<_>>()
            .join("\n");
    }
    term.get("tail")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string()
}

/// Reads the rendered screen (with fallback to stream tail) of a live Orca terminal.
pub async fn read_orca_terminal_tail(handle: &str, max_lines: usize) -> Result<String> {
    let bin = find_orca_bin().ok_or_else(|| anyhow!("orca CLI binary not found"))?;
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.args([
        "terminal",
        "read",
        "--terminal",
        handle,
        "--screen",
        "--limit",
        &max_lines.clamp(10, 120).to_string(),
        "--json",
    ]);
    let output = run_cmd_with_timeout(cmd, Duration::from_secs(5), "`orca terminal read`").await?;
    if !output.status.success() {
        return Err(anyhow!(
            "orca terminal read failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let val: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    Ok(parse_orca_read_tail(&val))
}

/// Asks Orca to show the specified terminal tab/pane.
pub async fn switch_to_orca_terminal(handle: &str) -> Result<bool> {
    let bin = find_orca_bin().ok_or_else(|| anyhow!("orca CLI binary not found"))?;
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.args(["terminal", "switch", "--terminal", handle, "--json"]);
    let output =
        run_cmd_with_timeout(cmd, Duration::from_secs(5), "`orca terminal switch`").await?;
    if !output.status.success() {
        return Err(anyhow!(
            "orca terminal switch failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&output.stdout) {
        if val.get("ok").and_then(|v| v.as_bool()) == Some(false) {
            return Ok(false);
        }
        if let Some(nav) = val
            .get("result")
            .and_then(|r| r.get("focus"))
            .and_then(|f| f.get("navigated"))
            .and_then(|v| v.as_bool())
        {
            return Ok(nav);
        }
    }
    Ok(true)
}

fn strip_ansi_sequences(raw: &str) -> String {
    if !raw.contains('\x1b') {
        return raw.to_string();
    }
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    let mut prev_esc = false;
                    for c in chars.by_ref() {
                        if c == '\x07' || (prev_esc && c == '\\') {
                            break;
                        }
                        prev_esc = c == '\x1b';
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => break,
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn is_box_or_divider_line(line: &str) -> bool {
    line.is_empty()
        || line.chars().all(|c| {
            matches!(
                c,
                '─' | '━'
                    | '═'
                    | '│'
                    | '┃'
                    | '┌'
                    | '┐'
                    | '└'
                    | '┘'
                    | '├'
                    | '┤'
                    | '┬'
                    | '┴'
                    | '┼'
                    | '╭'
                    | '╮'
                    | '╰'
                    | '╯'
                    | '-'
                    | '='
                    | '_'
                    | '*'
                    | ' '
            )
        })
}

fn is_tui_chrome_line(line: &str) -> bool {
    let trimmed = line.trim();
    if is_box_or_divider_line(trimmed) {
        return true;
    }
    // Bare shell / agent prompt markers with no message content.
    if matches!(trimmed, ">" | "❯" | "›" | "$" | "%" | "»" | "λ") {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    lower.contains("? for shortcuts")
        || lower.contains("esc to interrupt")
        || lower.contains("shift+tab")
        || lower.contains("ctrl+c to")
        || lower.contains("bypass permissions on")
        || lower.contains("auto-accept edits")
        || lower.contains("context left")
        || (lower.contains("tokens") && (lower.contains("ctrl+") || lower.contains("·")))
}

fn is_fence_delimiter(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("```") || trimmed.starts_with("~~~")
}

/// Extracts non-code prose lines from an assistant message or terminal tail, preserving
/// paragraph breaks (`None`) and gracefully handling truncated tails that begin mid-fence.
fn extract_prose_blocks(cleaned: &str) -> Vec<Option<String>> {
    let raw_lines: Vec<&str> = cleaned.lines().collect();
    let fence_count = raw_lines.iter().filter(|l| is_fence_delimiter(l)).count();
    // If an odd number of fences appears in a truncated tail, assume we entered mid-code-block
    // so the first fence closes the truncated block and subsequent prose is preserved.
    let mut in_fence = fence_count % 2 == 1
        && raw_lines
            .iter()
            .rposition(|l| is_fence_delimiter(l))
            .is_some_and(|idx| idx + 1 < raw_lines.len());

    let mut blocks: Vec<Option<String>> = Vec::new();
    for raw in raw_lines {
        if is_fence_delimiter(raw) {
            in_fence = !in_fence;
            blocks.push(None);
            continue;
        }
        if in_fence {
            continue;
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            blocks.push(None);
            continue;
        }
        if is_tui_chrome_line(trimmed) {
            continue;
        }
        blocks.push(Some(trimmed.to_string()));
    }
    blocks
}

fn strip_markdown_and_list_prefix(line: &str) -> String {
    let mut s = line.trim();
    loop {
        if let Some(rest) = s
            .strip_prefix("- ")
            .or_else(|| s.strip_prefix("* "))
            .or_else(|| s.strip_prefix("• "))
            .or_else(|| s.strip_prefix("> "))
            .or_else(|| s.strip_prefix("❯ "))
        {
            s = rest.trim_start();
            continue;
        }
        // Numbered list prefix like `1. ` or `2) `
        let digit_len = s.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digit_len > 0 && digit_len <= 2 {
            let after_digits = &s[digit_len..];
            if let Some(rest) = after_digits
                .strip_prefix(". ")
                .or_else(|| after_digits.strip_prefix(") "))
            {
                s = rest.trim_start();
                continue;
            }
        }
        break;
    }
    s.replace("**", "")
        .replace("__", "")
        .replace('`', "")
        .trim()
        .to_string()
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        current.push(ch);
        if matches!(ch, '?' | '!' | '.') {
            let next_is_boundary = chars
                .get(idx + 1)
                .is_none_or(|n| n.is_whitespace() || matches!(n, '"' | '\'' | ')' | ']'));
            // Avoid splitting abbreviations/numbers like `v1.2` or `App.tsx` on `.`.
            let dot_in_identifier = ch == '.'
                && chars
                    .get(idx + 1)
                    .is_some_and(|n| n.is_ascii_alphanumeric());
            if next_is_boundary && !dot_in_identifier {
                let s = current.trim().to_string();
                if !s.is_empty() {
                    sentences.push(s);
                }
                current.clear();
            }
        }
    }
    let tail = current.trim();
    if !tail.is_empty() {
        sentences.push(tail.to_string());
    }
    sentences
}

fn has_explicit_choice_or_preference_signal(q_lower: &str) -> bool {
    let direct_choice = q_lower.contains("which ")
        || q_lower.contains("do you prefer")
        || q_lower.contains("would you prefer")
        || q_lower.contains("what do you prefer")
        || q_lower.contains("what would you prefer")
        || q_lower.contains("would you rather")
        || q_lower.contains("how should i ")
        || q_lower.contains("how should we ")
        || q_lower.contains("how would you like")
        || q_lower.contains("what should i ")
        || q_lower.contains("what should we ")
        || q_lower.contains("where should i ")
        || q_lower.contains("where should we ")
        || q_lower.contains("option a")
        || q_lower.contains("option 1");
    if direct_choice {
        return true;
    }

    // Explicit A-vs-B decision question (`should we use X or Y?`), excluding boilerplate
    // optional post-completion pairs like `commit or push`.
    if q_lower.contains(" or ")
        && (q_lower.contains("should i ")
            || q_lower.contains("should we ")
            || q_lower.contains("do you want ")
            || q_lower.contains("would you like ")
            || q_lower.contains("prefer ")
            || q_lower.contains("instead of"))
    {
        let trivial_signoff_pair = q_lower.contains("commit or push")
            || q_lower.contains("commit and/or push")
            || q_lower.contains("anything else");
        return !trivial_signoff_pair;
    }

    false
}

fn strip_offer_question_prefix(q_lower: &str) -> Option<&str> {
    let normalized = q_lower
        .trim_start_matches(|c: char| !c.is_ascii_alphanumeric())
        .trim_start_matches("also ")
        .trim_start_matches("just ")
        .trim_start_matches("next ")
        .trim_start_matches("now ")
        .trim_start_matches(|c: char| !c.is_ascii_alphanumeric());
    const OFFER_PREFIXES: &[&str] = &[
        "would you like me to ",
        "do you want me to ",
        "want me to ",
        "ready for me to ",
        "should i go ahead and ",
        "should i go ahead ",
        "can i go ahead and ",
        "shall i go ahead and ",
        "shall i ",
        "should i ",
        "should we ",
        "would you like to ",
        "do you want to ",
        "want to ",
        "ready to ",
        "can i ",
        "may i ",
        "mind if i ",
    ];
    OFFER_PREFIXES
        .iter()
        .find_map(|prefix| normalized.strip_prefix(prefix))
}

/// Returns `true` when the proposed action after an offer lead-in ("Want me to ...",
/// "Would you like me to ...", "Ready to ...") is strictly a trivial git/PR housekeeping
/// wrap-up (e.g. "commit and push", "open a PR", "merge") with no substantive follow-up work
/// or secondary design question attached.
fn is_trivial_git_wrapup_action(action_lower: &str) -> bool {
    let trimmed = action_lower.trim().trim_end_matches(['?', '!', '.', '"', '\'', ')', ']']);
    if trimmed.is_empty() {
        return false;
    }
    // Compound multi-clause questions (e.g. "implement this — and would you like ...?") are never
    // trivial wrap-ups.
    if trimmed.contains("—")
        || trimmed.contains(" -- ")
        || trimmed.contains("would you ")
        || trimmed.contains("do you ")
        || trimmed.contains("should ")
    {
        return false;
    }

    const GIT_WRAPUP_WORDS: &[&str] = &[
        "commit",
        "commits",
        "push",
        "merge",
        "pr",
        "prs",
        "pull",
        "request",
        "stash",
        "stage",
        "amend",
        "tag",
        "git",
    ];
    const WRAPUP_VERBS_AND_FILLER: &[&str] = &[
        "go",
        "ahead",
        "open",
        "create",
        "file",
        "submit",
        "draft",
        "make",
        "prepare",
        "and",
        "or",
        "a",
        "an",
        "the",
        "this",
        "that",
        "these",
        "those",
        "it",
        "them",
        "my",
        "your",
        "our",
        "to",
        "for",
        "you",
        "up",
        "now",
        "just",
        "also",
        "please",
        "change",
        "changes",
        "diff",
        "work",
        "code",
        "branch",
        "origin",
        "main",
        "remote",
        "all",
        "everything",
        "here",
        "with",
        "on",
        "into",
    ];

    let mut saw_git_word = false;
    for raw_word in trimmed.split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '/') {
        if raw_word.is_empty() {
            continue;
        }
        // Handle "and/or" as filler.
        if raw_word == "and/or" {
            continue;
        }
        if GIT_WRAPUP_WORDS.contains(&raw_word) {
            saw_git_word = true;
            continue;
        }
        if WRAPUP_VERBS_AND_FILLER.contains(&raw_word) {
            continue;
        }
        // Any other domain or implementation word (e.g. "implement", "build", "watch", "fallback",
        // "benchmark", "test", "publish") means this is a real next-step proposal.
        return false;
    }

    saw_git_word
}

fn is_optional_signoff_question(q_lower: &str) -> bool {
    if has_explicit_choice_or_preference_signal(q_lower) {
        return false;
    }
    if q_lower.contains("anything else")
        || q_lower.contains("is there anything")
        || q_lower.contains("can i help")
        || q_lower.contains("how can i help")
        || q_lower.contains("let me know if")
        || q_lower.contains("feel free to")
        || q_lower.contains("any other questions")
    {
        return true;
    }
    let normalized = q_lower
        .trim_start_matches(|c: char| !c.is_ascii_alphanumeric())
        .trim_start_matches("also ")
        .trim_start_matches("just ");
    if normalized.starts_with("would you like any ") || normalized.starts_with("do you want any ") {
        return true;
    }
    if let Some(action) = strip_offer_question_prefix(q_lower) {
        return is_trivial_git_wrapup_action(action);
    }
    false
}

/// Returns `true` when the question proposes a concrete, non-trivial next action for the agent to
/// take pending the user's go-ahead (e.g. "Want me to build X and run the benchmark?",
/// "Should I go ahead and implement this?", "Want me to watch the logs until it finishes?").
fn is_actionable_followup_proposal(q_lower: &str) -> bool {
    let Some(action) = strip_offer_question_prefix(q_lower) else {
        return false;
    };
    let trimmed = action
        .trim()
        .trim_end_matches(['?', '!', '.', '"', '\'', ')', ']']);
    !trimmed.is_empty() && !is_trivial_git_wrapup_action(trimmed)
}

fn has_explicit_blocker_request(trailing_lower: &str) -> bool {
    const BLOCKER_PHRASES: &[&str] = &[
        "before i proceed",
        "before proceeding",
        "before we proceed",
        "before i continue",
        "before i make",
        "before making",
        "before editing",
        "before running",
        "before implementing",
        "could you clarify",
        "can you clarify",
        "please clarify",
        "need clarification",
        "could you confirm",
        "can you confirm",
        "please confirm",
        "could you provide",
        "can you provide",
        "please provide",
        "could you share",
        "can you share",
        "please share",
        "need your input",
        "need your decision",
        "need your approval",
        "waiting for your",
        "waiting on your",
        "blocked on",
        "let me know which",
        "tell me which",
        "reply with",
        "choose one",
        "pick one",
    ];
    BLOCKER_PHRASES.iter().any(|p| trailing_lower.contains(p))
}

fn looks_like_concluded_summary(full_prose_lower: &str) -> bool {
    const COMPLETION_SIGNALS: &[&str] = &[
        "what changed",
        "changes made",
        "files modified",
        "files updated",
        "verification",
        "test results",
        "all tests pass",
        "tests passed",
        "tests pass",
        "0 failed",
        "typecheck passed",
        "build succeeded",
        "clippy clean",
        "successfully committed",
        "committed as",
        "pushed to",
        "i've updated",
        "i have updated",
        "i've implemented",
        "i have implemented",
        "i've fixed",
        "i have fixed",
        "done!",
        "all set",
        "summary:",
        "### summary",
        "## summary",
    ];
    COMPLETION_SIGNALS
        .iter()
        .any(|sig| full_prose_lower.contains(sig))
}

/// Pure, zero-LLM structural classifier that returns `true` only when an agent's output is
/// genuinely asking the user a blocking question, decision, or clarification request — and
/// returns `false` for completed summaries and polite optional sign-offs (e.g. "Want me to push?").
pub fn text_asks_blocking_question(raw_text: &str) -> bool {
    let cleaned = strip_ansi_sequences(raw_text);
    let blocks = extract_prose_blocks(&cleaned);
    let all_prose: Vec<String> = blocks
        .iter()
        .filter_map(|b| b.as_deref().map(strip_markdown_and_list_prefix))
        .filter(|s| !s.is_empty())
        .collect();
    if all_prose.is_empty() {
        return false;
    }

    // Collect the trailing paragraph (up to 6 lines, stopping at a blank break or heading once
    // we have collected at least one line) so earlier quoted/explained questions don't false-fire.
    let mut trailing_rev: Vec<String> = Vec::new();
    for entry in blocks.iter().rev() {
        match entry {
            None => {
                if !trailing_rev.is_empty() {
                    break;
                }
            }
            Some(raw_line) => {
                if raw_line.starts_with('#') && !trailing_rev.is_empty() {
                    break;
                }
                let cleaned_line = strip_markdown_and_list_prefix(raw_line);
                if !cleaned_line.is_empty() {
                    trailing_rev.push(cleaned_line);
                    if trailing_rev.len() >= 6 {
                        break;
                    }
                }
            }
        }
    }
    trailing_rev.reverse();
    if trailing_rev.is_empty() {
        return false;
    }

    let trailing_joined = trailing_rev.join(" ");
    let trailing_lower = trailing_joined.to_ascii_lowercase();
    if has_explicit_blocker_request(&trailing_lower) {
        return true;
    }

    let question_sentences: Vec<String> = trailing_rev
        .iter()
        .flat_map(|line| split_sentences(line))
        .filter(|s| s.trim_end_matches(['"', '\'', ')', ']']).ends_with('?'))
        .collect();

    if question_sentences.is_empty() {
        return false;
    }

    let substantive_questions: Vec<String> = question_sentences
        .into_iter()
        .filter(|q| !is_optional_signoff_question(&q.to_ascii_lowercase()))
        .collect();
    if substantive_questions.is_empty() {
        return false;
    }

    // Explicit choice/preference questions and concrete next-step follow-up proposals always need
    // the user's answer/go-ahead, even if earlier sections summarized completed findings or Phase 1.
    if substantive_questions.iter().any(|q| {
        let lower = q.to_ascii_lowercase();
        has_explicit_choice_or_preference_signal(&lower) || is_actionable_followup_proposal(&lower)
    }) {
        return true;
    }

    // Otherwise stay conservative: if the turn already looks like a completed summary/verification
    // report, treat a casual closing `?` ("Does this look good?") as non-blocking.
    let full_prose_lower = all_prose.join("\n").to_ascii_lowercase();
    !looks_like_concluded_summary(&full_prose_lower)
}

/// Deterministic classifier for agent/terminal output:
/// - Approval / permission prompts -> `Blocked` ("Waiting for approval")
/// - Unresolved build/test/runtime failures -> `Urgent` ("Finished with error")
/// - Blocking questions / decision requests -> `Blocked` ("Asking a question")
/// - Clean completions & polite sign-offs -> `Ready` ("Finished turn")
pub fn classify_orca_terminal_tail(
    raw_tail: &str,
) -> (shared_types::AttentionPriority, &'static str, String) {
    let cleaned = strip_ansi_sequences(raw_tail);
    let meaningful: Vec<&str> = cleaned
        .lines()
        .map(str::trim)
        .filter(|line| !is_tui_chrome_line(line))
        .collect();

    let preview_lines: Vec<&str> = meaningful
        .iter()
        .rev()
        .take(4)
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let preview = if preview_lines.is_empty() {
        "Thread is idle and ready for your next prompt.".to_string()
    } else {
        preview_lines.join("\n")
    };

    let recent_lower = meaningful
        .iter()
        .rev()
        .take(10)
        .copied()
        .collect::<Vec<_>>()
        .join("\n")
        .to_ascii_lowercase();

    let is_blocked = recent_lower.contains("do you want to proceed")
        || recent_lower.contains("allow once")
        || recent_lower.contains("allow for this session")
        || recent_lower.contains("approve this command")
        || recent_lower.contains("permission required")
        || recent_lower.contains("trust this folder")
        || recent_lower.contains("press enter to confirm")
        || recent_lower.contains("approve plan")
        || recent_lower.contains("awaiting approval")
        || recent_lower.contains("waiting for your approval")
        || recent_lower.contains("enter to select")
        || recent_lower.contains("[y/n]")
        || recent_lower.contains("(y/n)");
    if is_blocked {
        return (
            shared_types::AttentionPriority::Blocked,
            "Waiting for approval",
            preview,
        );
    }

    let has_error_marker = |s: &str| {
        s.contains("error:")
            || s.contains("panicked at")
            || s.contains("test result: failed")
            || s.contains("command failed")
            || s.contains("exit status 1")
            || s.contains("err_pnpm_")
            || s.contains("build failed")
            || s.contains("compilation failed")
    };
    let last_line_lower = meaningful
        .last()
        .copied()
        .unwrap_or("")
        .to_ascii_lowercase();
    let tail_two_lower = meaningful
        .iter()
        .rev()
        .take(2)
        .copied()
        .collect::<Vec<_>>()
        .join("\n")
        .to_ascii_lowercase();
    let resolved_in_tail = !has_error_marker(&last_line_lower)
        && (tail_two_lower.contains("0 failed")
            || tail_two_lower.contains("all tests pass")
            || tail_two_lower.contains("tests passed")
            || tail_two_lower.contains("build succeeded")
            || tail_two_lower.contains("fixed"));

    if has_error_marker(&recent_lower) && !resolved_in_tail {
        return (
            shared_types::AttentionPriority::Urgent,
            "Finished with error",
            preview,
        );
    }

    if text_asks_blocking_question(&cleaned) {
        return (
            shared_types::AttentionPriority::Blocked,
            "Asking a question",
            preview,
        );
    }

    (
        shared_types::AttentionPriority::Ready,
        "Finished turn",
        preview,
    )
}

/// Live Orca agent session (`chat` or `terminal`) returned by `orca agent list --json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrcaAgentSession {
    pub orca_session_id: String,
    pub kind: String,
    pub agent: String,
    pub state: String,
    pub worktree_id: String,
    pub workspace: Option<String>,
    pub repo: Option<String>,
    pub pane_key: Option<String>,
    pub terminal_handle: Option<String>,
    pub title: Option<String>,
    pub last_assistant_message: Option<String>,
    pub last_user_message: Option<String>,
    pub updated_at: Option<u64>,
}

impl OrcaAgentSession {
    pub fn is_working(&self) -> bool {
        matches!(
            self.state.trim().to_ascii_lowercase().as_str(),
            "working" | "running" | "in_progress" | "streaming"
        )
    }

    pub fn is_blocked_state(&self) -> bool {
        let lower = self.state.trim().to_ascii_lowercase();
        lower.contains("wait") || lower.contains("block") || lower.contains("approval") || lower.contains("permission")
    }

    pub fn is_folder_workspace(&self) -> bool {
        self.worktree_id
            .trim()
            .to_ascii_lowercase()
            .starts_with("folder:")
    }

    /// Returns `true` when Orca's CLI can navigate the UI directly to this agent's pane/worktree.
    pub fn can_cli_focus(&self) -> bool {
        self.terminal_handle
            .as_deref()
            .is_some_and(|h| !h.trim().is_empty())
            || (!self.worktree_id.trim().is_empty() && !self.is_folder_workspace())
    }

    pub fn context_key(&self) -> String {
        match self.pane_key.as_deref().filter(|s| !s.is_empty()) {
            Some(pk) => format!("orca:{}|pane:{pk}", self.worktree_id),
            None => format!("orca:{}", self.worktree_id),
        }
    }

    pub fn display_title(&self) -> String {
        self.title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                self.workspace
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or("Orca thread")
            .to_string()
    }

    pub fn display_subtitle(&self) -> Option<String> {
        let ws = self
            .workspace
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let repo = self
            .repo
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        match (repo, ws) {
            (Some(r), Some(w)) if !r.eq_ignore_ascii_case(w) => Some(format!("{r} · {w}")),
            (Some(r), _) => Some(r.to_string()),
            (None, Some(w)) => Some(w.to_string()),
            (None, None) => None,
        }
    }
}

/// Builds the primary CLI arguments for programmatically renaming an Orca chat tab
/// (`orca chat rename`) or terminal tab (`orca terminal rename`).
pub fn build_orca_rename_args(session: &OrcaAgentSession, new_title: &str) -> Option<Vec<String>> {
    let title = new_title.trim();
    if title.is_empty() {
        return None;
    }
    if session.kind.eq_ignore_ascii_case("chat") {
        let sid = session.orca_session_id.trim();
        if sid.is_empty() {
            return None;
        }
        return Some(vec![
            "chat".to_string(),
            "rename".to_string(),
            "--session".to_string(),
            sid.to_string(),
            "--name".to_string(),
            title.to_string(),
            "--json".to_string(),
        ]);
    }
    let handle = session
        .terminal_handle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    Some(vec![
        "terminal".to_string(),
        "rename".to_string(),
        "--terminal".to_string(),
        handle.to_string(),
        "--title".to_string(),
        title.to_string(),
        "--json".to_string(),
    ])
}

/// Programmatically updates an Orca chat tab's name (`orca chat rename`) or terminal tab + pane
/// title (`orca terminal rename`, plus best-effort `orca terminal set-pane-title` so split-pane
/// headers stay in sync with the visible tab title and `orca agent list`).
pub async fn rename_orca_agent_thread(session: &OrcaAgentSession, new_title: &str) -> Result<()> {
    let args = build_orca_rename_args(session, new_title)
        .ok_or_else(|| anyhow!("Orca session has neither chat session ID nor terminal handle"))?;
    let bin = find_orca_bin().ok_or_else(|| anyhow!("orca CLI binary not found"))?;
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.args(&args);
    let output = run_cmd_with_timeout(cmd, Duration::from_secs(5), "`orca rename`").await?;
    let primary_ok = output.status.success();

    // For terminal sessions, also sync the individual pane header via `set-pane-title` so split
    // panes reflect the updated title (and serve as fallback if `terminal rename` fails).
    if args.first().map(String::as_str) == Some("terminal") {
        if let Some(handle) = session
            .terminal_handle
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let mut pane_cmd = tokio::process::Command::new(&bin);
            pane_cmd.args([
                "terminal",
                "set-pane-title",
                "--terminal",
                handle,
                "--title",
                new_title.trim(),
                "--json",
            ]);
            let pane_ok = run_cmd_with_timeout(
                pane_cmd,
                Duration::from_secs(5),
                "`orca terminal set-pane-title`",
            )
            .await
            .map(|o| o.status.success())
            .unwrap_or(false);
            if primary_ok || pane_ok {
                return Ok(());
            }
        }
    } else if primary_ok {
        return Ok(());
    }
    Err(anyhow!(
        "orca rename failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr).trim()
    ))
}

pub fn parse_orca_agent_list(raw: &str) -> Result<Vec<OrcaAgentSession>> {
    let val: serde_json::Value = serde_json::from_str(raw)?;
    let arr = val
        .get("result")
        .and_then(|r| r.get("agents"))
        .and_then(|a| a.as_array())
        .ok_or_else(|| anyhow!("orca agent list missing result.agents"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(session_id) = item
            .get("orcaSessionId")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let state = item
            .get("mainAgentState")
            .or_else(|| item.get("state"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let kind = item
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("terminal")
            .trim()
            .to_string();
        let agent = item
            .get("agent")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let worktree_id = item
            .get("worktreeId")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let opt_str = |key: &str| {
            item.get(key)
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
        };
        out.push(OrcaAgentSession {
            orca_session_id: session_id.to_string(),
            kind,
            agent,
            state,
            worktree_id,
            workspace: opt_str("workspace"),
            repo: opt_str("repo"),
            pane_key: opt_str("paneKey"),
            terminal_handle: opt_str("terminalHandle"),
            title: opt_str("title"),
            last_assistant_message: opt_str("lastAssistantMessage"),
            last_user_message: opt_str("lastUserMessage").or_else(|| opt_str("lastPrompt")),
            updated_at: item.get("updatedAt").and_then(|v| v.as_u64()),
        });
    }
    Ok(out)
}

/// Lists all live Orca `chat` and `terminal` agent sessions in a single CLI call.
pub async fn list_orca_agents() -> Result<Vec<OrcaAgentSession>> {
    let bin = find_orca_bin().ok_or_else(|| anyhow!("orca CLI binary not found"))?;
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.args(["agent", "list", "--json"]);
    let output =
        run_cmd_with_timeout(cmd, Duration::from_secs(6), "`orca agent list`").await?;
    if !output.status.success() {
        return Err(anyhow!(
            "orca agent list failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let raw = String::from_utf8_lossy(&output.stdout);
    parse_orca_agent_list(&raw)
}

/// Asks Orca to activate a Git worktree in the UI (folder workspaces are not yet supported by Orca CLI).
pub async fn activate_orca_worktree(worktree_id: &str) -> Result<bool> {
    let trimmed = worktree_id.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed.to_ascii_lowercase().starts_with("folder:") {
        return Err(anyhow!(
            "Folder workspaces cannot be focused from Orca CLI yet — open it from the Orca sidebar or use inline Reply."
        ));
    }
    let bin = find_orca_bin().ok_or_else(|| anyhow!("orca CLI binary not found"))?;
    let selector = if trimmed.starts_with("id:") {
        trimmed.to_string()
    } else {
        format!("id:{trimmed}")
    };
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.args(["worktree", "activate", "--worktree", &selector, "--json"]);
    let output =
        run_cmd_with_timeout(cmd, Duration::from_secs(6), "`orca worktree activate`").await?;
    if !output.status.success() {
        return Err(anyhow!(
            "orca worktree activate failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&output.stdout) {
        if val.get("ok").and_then(|v| v.as_bool()) == Some(false) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Parses `orca bot list --json` output into trimmed bot display names.
pub fn parse_orca_bot_list(raw: &str) -> Result<Vec<String>> {
    let val: serde_json::Value = serde_json::from_str(raw)?;
    let arr = val
        .get("result")
        .and_then(|r| r.get("bots"))
        .and_then(|b| b.as_array())
        .ok_or_else(|| anyhow!("orca bot list missing result.bots"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(name) = item
            .get("name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !out
                .iter()
                .any(|existing: &String| existing.eq_ignore_ascii_case(name))
            {
                out.push(name.to_string());
            }
        }
    }
    Ok(out)
}

/// Returns the matching Orca bot display name for a session (checking `workspace`, then `title`).
pub fn match_orca_bot_name<'a>(
    session: &OrcaAgentSession,
    bot_names: &'a [String],
) -> Option<&'a str> {
    let candidates = [session.workspace.as_deref(), session.title.as_deref()];
    for candidate in candidates.into_iter().flatten() {
        let trimmed = candidate.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(found) = bot_names.iter().find(|b| b.eq_ignore_ascii_case(trimmed)) {
            return Some(found.as_str());
        }
    }
    None
}

/// Cached lookup of configured Orca bot display names (`orca bot list --json`, 60s TTL).
pub async fn list_orca_bot_names() -> Vec<String> {
    const BOT_LIST_TTL: Duration = Duration::from_secs(60);
    static BOT_CACHE: OnceLock<parking_lot::Mutex<(Option<Instant>, Vec<String>)>> =
        OnceLock::new();
    let mutex = BOT_CACHE.get_or_init(|| parking_lot::Mutex::new((None, Vec::new())));

    {
        let guard = mutex.lock();
        if let Some(last) = guard.0 {
            if last.elapsed() < BOT_LIST_TTL {
                return guard.1.clone();
            }
        }
    }

    let Some(bin) = find_orca_bin() else {
        return Vec::new();
    };
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.args(["bot", "list", "--json"]);
    let fetched = match run_cmd_with_timeout(cmd, Duration::from_secs(5), "`orca bot list`").await {
        Ok(output) if output.status.success() => {
            let raw = String::from_utf8_lossy(&output.stdout);
            parse_orca_bot_list(&raw).ok()
        }
        _ => None,
    };

    let mut guard = mutex.lock();
    if let Some(names) = fetched {
        guard.0 = Some(Instant::now());
        guard.1 = names.clone();
        names
    } else {
        // Avoid hot-looping if `orca bot list` fails on an older Orca CLI; keep prior list.
        guard.0 = Some(Instant::now());
        guard.1.clone()
    }
}

/// Builds the CLI arguments for focusing an Orca bot chat (`orca bot chats open ... --focus --json`).
pub fn build_orca_bot_chat_focus_args(orca_session_id: &str, bot_name: &str) -> Option<Vec<String>> {
    let sid = orca_session_id.trim();
    let bot = bot_name.trim();
    if sid.is_empty() || bot.is_empty() {
        return None;
    }
    let chat_arg = if sid.starts_with("chat:") {
        sid.to_string()
    } else {
        format!("chat:{sid}")
    };
    Some(vec![
        "bot".to_string(),
        "chats".to_string(),
        "open".to_string(),
        chat_arg,
        "--bot".to_string(),
        bot.to_string(),
        "--focus".to_string(),
        "--json".to_string(),
    ])
}

/// Parses `orca bot chats --bot <name> --json` and returns the bot's best workspace entry chat ID
/// (preferring an open `home: true` chat, then any open chat).
pub fn parse_orca_bot_home_chat_id(raw: &str) -> Option<String> {
    let val: serde_json::Value = serde_json::from_str(raw).ok()?;
    let chats = val.pointer("/result/chats")?.as_array()?;
    let extract_id = |item: &serde_json::Value| {
        item.get("id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
    };
    let is_closed = |item: &serde_json::Value| {
        item.get("closed").and_then(|v| v.as_bool()) == Some(true)
    };
    let is_home = |item: &serde_json::Value| {
        item.get("home").and_then(|v| v.as_bool()) == Some(true)
    };

    chats
        .iter()
        .find(|c| is_home(c) && !is_closed(c))
        .and_then(extract_id)
        .or_else(|| chats.iter().find(|c| !is_closed(c)).and_then(extract_id))
        .or_else(|| chats.iter().find(|c| is_home(c)).and_then(extract_id))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrcaBotFocusOutcome {
    /// Target chat tab was opened and focused in Orca.
    Focused,
    /// Bot exists, but this session ID is an ad-hoc chat tab not registered under `orca bot chats`
    /// (caller can fall back to opening the bot's home chat to focus the workspace).
    ChatNotManagedByBot,
    /// Target is not a known Orca bot or Orca declined navigation.
    NotABotOrUnnavigable,
}

/// Parses `orca bot chats open --focus --json` stdout/stderr into a structured outcome.
pub fn parse_orca_bot_chat_focus_outcome(
    stdout: &str,
    stderr: &str,
    exit_ok: bool,
) -> Result<OrcaBotFocusOutcome> {
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(stdout) {
        if val.get("ok").and_then(|v| v.as_bool()) == Some(true) {
            if val
                .pointer("/result/focus/navigated")
                .and_then(|v| v.as_bool())
                == Some(false)
            {
                return Ok(OrcaBotFocusOutcome::NotABotOrUnnavigable);
            }
            return Ok(OrcaBotFocusOutcome::Focused);
        }
        if val.get("ok").and_then(|v| v.as_bool()) == Some(false) {
            let code = val
                .pointer("/error/code")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let message = val
                .pointer("/error/message")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown Orca error");
            let msg_lower = message.to_ascii_lowercase();
            if msg_lower.contains("has no chat") {
                return Ok(OrcaBotFocusOutcome::ChatNotManagedByBot);
            }
            if code.eq_ignore_ascii_case("invalid_argument")
                || code.eq_ignore_ascii_case("not_found")
                || msg_lower.contains("no bot named")
                || msg_lower.contains("not found")
            {
                return Ok(OrcaBotFocusOutcome::NotABotOrUnnavigable);
            }
            return Err(anyhow!("orca bot chats open failed: {message}"));
        }
    }
    if !exit_ok {
        let combined = format!("{stdout}\n{stderr}").to_ascii_lowercase();
        if combined.contains("has no chat") {
            return Ok(OrcaBotFocusOutcome::ChatNotManagedByBot);
        }
        if combined.contains("no bot named") || combined.contains("not found") {
            return Ok(OrcaBotFocusOutcome::NotABotOrUnnavigable);
        }
        let detail = stderr.trim();
        return Err(anyhow!(
            "orca bot chats open failed: {}",
            if detail.is_empty() {
                stdout.trim()
            } else {
                detail
            }
        ));
    }
    Ok(OrcaBotFocusOutcome::Focused)
}

async fn run_orca_bot_chat_open(
    bin: &Path,
    orca_session_id: &str,
    bot_name: &str,
) -> Result<OrcaBotFocusOutcome> {
    let Some(args) = build_orca_bot_chat_focus_args(orca_session_id, bot_name) else {
        return Ok(OrcaBotFocusOutcome::NotABotOrUnnavigable);
    };
    let mut cmd = tokio::process::Command::new(bin);
    cmd.args(&args);
    let output =
        run_cmd_with_timeout(cmd, Duration::from_secs(6), "`orca bot chats open`").await?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    parse_orca_bot_chat_focus_outcome(&stdout, &stderr, output.status.success())
}

async fn lookup_orca_bot_home_chat_id(bin: &Path, bot_name: &str) -> Option<String> {
    let mut cmd = tokio::process::Command::new(bin);
    cmd.args(["bot", "chats", "--bot", bot_name.trim(), "--json"]);
    let output = run_cmd_with_timeout(cmd, Duration::from_secs(5), "`orca bot chats`")
        .await
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let raw = String::from_utf8_lossy(&output.stdout);
    parse_orca_bot_home_chat_id(&raw)
}

/// Opens and focuses a specific Orca bot chat tab in the Orca window.
/// If `orca_session_id` is an ad-hoc chat tab inside the bot's folder workspace (not listed in
/// `orca bot chats`), falls back to focusing the bot's home chat so Orca switches into that
/// bot's workspace cleanly instead of failing.
pub async fn focus_orca_bot_chat(orca_session_id: &str, bot_name: &str) -> Result<bool> {
    if build_orca_bot_chat_focus_args(orca_session_id, bot_name).is_none() {
        return Ok(false);
    }
    let bin = find_orca_bin().ok_or_else(|| anyhow!("orca CLI binary not found"))?;
    match run_orca_bot_chat_open(&bin, orca_session_id, bot_name).await? {
        OrcaBotFocusOutcome::Focused => Ok(true),
        OrcaBotFocusOutcome::NotABotOrUnnavigable => Ok(false),
        OrcaBotFocusOutcome::ChatNotManagedByBot => {
            let Some(home_id) = lookup_orca_bot_home_chat_id(&bin, bot_name).await else {
                return Ok(false);
            };
            let requested = orca_session_id
                .trim()
                .strip_prefix("chat:")
                .unwrap_or(orca_session_id.trim());
            if home_id.eq_ignore_ascii_case(requested) {
                return Ok(false);
            }
            Ok(matches!(
                run_orca_bot_chat_open(&bin, &home_id, bot_name).await?,
                OrcaBotFocusOutcome::Focused
            ))
        }
    }
}

fn merge_orca_cache_update(
    prev: Option<&OrcaActiveWorktree>,
    mut fetched: OrcaActiveWorktree,
) -> OrcaActiveWorktree {
    if fetched.active_pane_key.is_none() {
        if let Some(prev) = prev {
            if !fetched.worktree_id.is_empty()
                && prev.worktree_id == fetched.worktree_id
                && prev.active_pane_key.is_some()
            {
                fetched.active_pane_key = prev.active_pane_key.clone();
                if fetched.active_pane_title.is_none() {
                    fetched.active_pane_title = prev.active_pane_title.clone();
                }
                if fetched.active_terminal_handle.is_none() {
                    fetched.active_terminal_handle = prev.active_terminal_handle.clone();
                }
            }
        }
    }
    fetched
}

fn spawn_orca_cache_refresh(
    mutex: &'static parking_lot::Mutex<OrcaCache>,
    in_flight: &'static AtomicBool,
    refresh_needed: &'static AtomicBool,
) {
    if in_flight
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        std::thread::spawn(move || {
            loop {
                refresh_needed.store(false, Ordering::Release);
                let fetched = fetch_orca_active_worktree();
                {
                    let mut guard = mutex.lock();
                    guard.last_refresh = Some(Instant::now());
                    if let Some((next, discovered_handles)) = fetched {
                        let merged = merge_orca_cache_update(guard.value.as_ref(), next);
                        record_recent_orca_handles(&mut guard.recent_handles, discovered_handles);
                        if let Some(ref handle) = merged.active_terminal_handle {
                            record_recent_orca_handles(
                                &mut guard.recent_handles,
                                vec![OrcaPaneHandle {
                                    worktree_id: merged.worktree_id.clone(),
                                    pane_key: merged.active_pane_key.clone().unwrap_or_default(),
                                    handle: handle.clone(),
                                }],
                            );
                        }
                        guard.value = Some(merged);
                    }
                }
                if !refresh_needed.swap(false, Ordering::AcqRel) {
                    in_flight.store(false, Ordering::Release);
                    // Handle an invalidation that landed right before clearing `in_flight`.
                    if refresh_needed.load(Ordering::Acquire)
                        && in_flight
                            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                    {
                        continue;
                    }
                    break;
                }
            }
        });
    }
}

/// Immediately invalidates the cached Orca active worktree/tab and kicks off a non-blocking
/// refresh so clicking a different worktree or agent tab in Orca updates context in ~350–500ms
/// instead of waiting for the 1.2s cache TTL (even if a stale refresh was already in flight).
pub fn invalidate_orca_worktree_cache() {
    let (mutex, in_flight, refresh_needed) = orca_cache_state();
    {
        let mut guard = mutex.lock();
        guard.last_refresh = None;
    }
    refresh_needed.store(true, Ordering::Release);
    spawn_orca_cache_refresh(mutex, in_flight, refresh_needed);
}

/// Non-blocking cached query of Orca's active UI worktree + active agent tab/pane.
/// Returns the latest cached context immediately and kicks off a background refresh
/// at most once every 5s (clicks/app switches invalidate immediately) so we avoid
/// continuous CLI subprocess churn while Orca stays focused.
fn cached_orca_active_worktree() -> Option<OrcaActiveWorktree> {
    let (mutex, in_flight, refresh_needed) = orca_cache_state();

    let (cached, should_refresh) = {
        let guard = mutex.lock();
        let stale = guard
            .last_refresh
            .map(|t| t.elapsed() >= Duration::from_millis(5000))
            .unwrap_or(true);
        (guard.value.clone(), stale)
    };

    if should_refresh {
        spawn_orca_cache_refresh(mutex, in_flight, refresh_needed);
    }

    cached
}

fn kill_child_process_tree(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        let pid = child.id();
        if pid > 0 {
            extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            // Terminate the entire process group created via `process_group(0)` so any
            // descendant subprocesses holding stdout open are reaped immediately.
            unsafe {
                let _ = kill(-(pid as i32), 9);
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn run_orca_cli_stdout(cli: &str, args: &[&str], timeout: Duration) -> Option<String> {
    use std::io::Read;
    use std::process::Stdio;

    let mut cmd = std::process::Command::new(cli);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd.spawn().ok()?;

    // Drain stdout concurrently on a helper thread BEFORE waiting on the child.
    // With dozens/hundreds of worktrees, `orca worktree ps --json` outputs >600 KB,
    // which exceeds macOS's 64 KB pipe buffer and deadlocks if waited on before reading.
    let stdout_pipe = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut out = stdout_pipe;
        let mut buf = String::new();
        let _ = out.read_to_string(&mut buf);
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_child_process_tree(&mut child);
                    return None;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(_) => {
                kill_child_process_tree(&mut child);
                return None;
            }
        }
    };

    let stdout_buf = reader.join().ok()?;
    if !status.success() {
        return None;
    }
    Some(stdout_buf)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OrcaActivePane {
    tab_id: String,
    leaf_id: String,
    tab_title: String,
    leaf_title: String,
}

impl OrcaActivePane {
    fn pane_key(&self) -> Option<String> {
        let tab = self.tab_id.trim();
        let leaf = self.leaf_id.trim();
        if !tab.is_empty() && !leaf.is_empty() {
            Some(format!("{tab}:{leaf}"))
        } else if !tab.is_empty() {
            Some(tab.to_string())
        } else if !leaf.is_empty() {
            Some(leaf.to_string())
        } else {
            None
        }
    }
}

fn find_leaf_title_in_pane_tree(node: &serde_json::Value, target_leaf_id: &str) -> Option<String> {
    let obj = node.as_object()?;
    if let Some(leaf_id) = obj.get("leafId").and_then(|v| v.as_str()) {
        if target_leaf_id.is_empty() || leaf_id == target_leaf_id {
            return obj
                .get("title")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
        }
    }
    for key in ["first", "second"] {
        if let Some(child) = obj.get(key) {
            if let Some(found) = find_leaf_title_in_pane_tree(child, target_leaf_id) {
                return Some(found);
            }
        }
    }
    if let Some(children) = obj.get("children").and_then(|v| v.as_array()) {
        for child in children {
            if let Some(found) = find_leaf_title_in_pane_tree(child, target_leaf_id) {
                return Some(found);
            }
        }
    }
    None
}

fn find_active_leaf_in_pane_tree(node: &serde_json::Value) -> Option<(String, String)> {
    let obj = node.as_object()?;
    if obj.get("active").and_then(|v| v.as_bool()) == Some(true) {
        if let Some(leaf_id) = obj.get("leafId").and_then(|v| v.as_str()) {
            let title = obj
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            return Some((leaf_id.trim().to_string(), title));
        }
    }
    for key in ["first", "second"] {
        if let Some(child) = obj.get(key) {
            if let Some(found) = find_active_leaf_in_pane_tree(child) {
                return Some(found);
            }
        }
    }
    if let Some(children) = obj.get("children").and_then(|v| v.as_array()) {
        for child in children {
            if let Some(found) = find_active_leaf_in_pane_tree(child) {
                return Some(found);
            }
        }
    }
    None
}

fn layout_node_has_explicit_focus(node: &serde_json::Value) -> bool {
    let Some(obj) = node.as_object() else {
        return false;
    };
    if obj.get("focused").and_then(|v| v.as_bool()) == Some(true) {
        return true;
    }
    let node_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
    if node_type == "group" {
        if obj.get("active").and_then(|v| v.as_bool()) == Some(true) {
            return true;
        }
        if let Some(tabs) = obj.get("tabs").and_then(|v| v.as_array()) {
            let active_tab_id = obj
                .get("activeTabId")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let active_tab = tabs
                .iter()
                .find(|t| {
                    !active_tab_id.is_empty()
                        && t.get("tabId").and_then(|v| v.as_str()).map(str::trim)
                            == Some(active_tab_id)
                })
                .or_else(|| tabs.first());
            if let Some(tab) = active_tab {
                if tab.get("focused").and_then(|v| v.as_bool()) == Some(true) {
                    return true;
                }
                if let Some(panes) = tab.get("panes") {
                    if layout_node_has_explicit_focus(panes) {
                        return true;
                    }
                }
            }
        }
        return false;
    }
    for key in ["first", "second", "panes"] {
        if let Some(child) = obj.get(key) {
            if layout_node_has_explicit_focus(child) {
                return true;
            }
        }
    }
    if let Some(children) = obj.get("children").and_then(|v| v.as_array()) {
        for child in children {
            if layout_node_has_explicit_focus(child) {
                return true;
            }
        }
    }
    false
}

fn extract_active_pane_from_layout_node(node: &serde_json::Value) -> Option<OrcaActivePane> {
    let obj = node.as_object()?;
    let node_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
    if node_type == "group" {
        let active_tab_id = obj
            .get("activeTabId")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let tabs = obj.get("tabs").and_then(|v| v.as_array())?;
        let active_tab = tabs
            .iter()
            .find(|t| {
                !active_tab_id.is_empty()
                    && t.get("tabId").and_then(|v| v.as_str()).map(str::trim)
                        == Some(active_tab_id)
            })
            .or_else(|| tabs.first())?;
        let tab_id = active_tab
            .get("tabId")
            .and_then(|v| v.as_str())
            .unwrap_or(active_tab_id)
            .trim()
            .to_string();
        let tab_title = active_tab
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let mut leaf_id = active_tab
            .get("activeLeafId")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let mut leaf_title = String::new();
        if let Some(panes) = active_tab.get("panes") {
            if leaf_id.is_empty() {
                if let Some((active_leaf, active_title)) = find_active_leaf_in_pane_tree(panes) {
                    leaf_id = active_leaf;
                    leaf_title = active_title;
                }
            } else if let Some(found) = find_leaf_title_in_pane_tree(panes, &leaf_id) {
                leaf_title = found;
            }
        }
        if !tab_id.is_empty() || !leaf_id.is_empty() {
            return Some(OrcaActivePane {
                tab_id,
                leaf_id,
                tab_title,
                leaf_title,
            });
        }
        return None;
    }

    // Split/container layout: prefer any branch with explicit focus/active group, else active leaf, else first hit.
    let mut fallback: Option<OrcaActivePane> = None;
    let mut active_leaf_fallback: Option<OrcaActivePane> = None;
    let mut candidates: Vec<&serde_json::Value> = Vec::new();
    for key in ["first", "second"] {
        if let Some(child) = obj.get(key) {
            candidates.push(child);
        }
    }
    if let Some(children) = obj.get("children").and_then(|v| v.as_array()) {
        candidates.extend(children.iter());
    }
    for child in candidates {
        let is_explicitly_focused = layout_node_has_explicit_focus(child);
        let has_active_leaf = find_active_leaf_in_pane_tree(child).is_some();
        if let Some(found) = extract_active_pane_from_layout_node(child) {
            if is_explicitly_focused {
                return Some(found);
            }
            if has_active_leaf && active_leaf_fallback.is_none() {
                active_leaf_fallback = Some(found.clone());
            }
            if fallback.is_none() {
                fallback = Some(found);
            }
        }
    }
    active_leaf_fallback.or(fallback)
}

/// Parses `orca terminal list --worktree active --include-visual-layouts --json` to extract
/// the currently focused tab/leaf inside `expected_worktree_id`.
#[cfg(test)]
fn parse_orca_active_pane_from_visual_layouts(
    json_str: &str,
    expected_worktree_id: &str,
) -> Option<OrcaActivePane> {
    parse_orca_layout_once(json_str, expected_worktree_id).and_then(|l| l.active_pane)
}

fn is_generic_orca_pane_title(title: &str) -> bool {
    let low = title.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "" | "orca" | "agy-neon" | "agy" | "claude" | "codex" | "zsh" | "bash" | "fish" | "sh"
    )
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct OrcaPsAgentActivity {
    #[serde(default)]
    title: Option<String>,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct OrcaPsAgent {
    #[serde(default)]
    pane_key: Option<String>,
    #[serde(default)]
    agent_type: Option<String>,
    #[serde(default)]
    conversation_name: Option<String>,
    #[serde(default)]
    task_title: Option<String>,
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    activity: Option<OrcaPsAgentActivity>,
}

fn match_orca_agent_for_pane<'a>(
    agents: &'a [OrcaPsAgent],
    pane: &OrcaActivePane,
    pane_key: Option<&str>,
) -> Option<&'a OrcaPsAgent> {
    let pk = pane_key?.trim();
    if pk.is_empty() {
        return None;
    }
    // Prefer an exact `<tabId>:<leafId>` match first so split panes within the same tab
    // never resolve to a sibling agent's title.
    if let Some(exact) = agents
        .iter()
        .find(|a| a.pane_key.as_deref().map(str::trim) == Some(pk))
    {
        return Some(exact);
    }
    let tab_id = pane.tab_id.trim();
    if tab_id.is_empty() {
        return None;
    }
    let tab_prefix = format!("{tab_id}:");
    agents.iter().find(|a| {
        a.pane_key
            .as_deref()
            .map(|k| k.trim().starts_with(&tab_prefix))
            .unwrap_or(false)
    })
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct PsWorktree {
    #[serde(default)]
    worktree_id: String,
    #[serde(default)]
    repo: String,
    #[serde(default)]
    display_name: String,
    #[serde(default)]
    is_active: bool,
    #[serde(default)]
    agents: Vec<OrcaPsAgent>,
}

/// Streams `worktrees` from `orca worktree ps --json` and keeps ONLY the first `isActive: true`
/// entry, skipping inactive entries' heavy `agents` arrays and all entries after the active one.
fn de_active_ps_worktree<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<PsWorktree>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{IgnoredAny, MapAccess, SeqAccess, Visitor};

    struct MaybeActiveWorktree(Option<PsWorktree>);

    impl<'de> serde::Deserialize<'de> for MaybeActiveWorktree {
        fn deserialize<D2>(deserializer: D2) -> std::result::Result<Self, D2::Error>
        where
            D2: serde::Deserializer<'de>,
        {
            struct WtVisitor;
            impl<'de> Visitor<'de> for WtVisitor {
                type Value = MaybeActiveWorktree;

                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("an Orca ps worktree object")
                }

                fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
                where
                    M: MapAccess<'de>,
                {
                    let mut worktree_id: Option<std::borrow::Cow<'de, str>> = None;
                    let mut repo: Option<std::borrow::Cow<'de, str>> = None;
                    let mut display_name: Option<std::borrow::Cow<'de, str>> = None;
                    let mut is_active: Option<bool> = None;
                    let mut agents: Option<Vec<OrcaPsAgent>> = None;

                    while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                        // Once we know `isActive == false`, skip all remaining fields (especially
                        // `agents`) with zero heap allocation.
                        if is_active == Some(false) {
                            let _: IgnoredAny = map.next_value()?;
                            continue;
                        }
                        match key.as_ref() {
                            "worktreeId" => {
                                worktree_id = map.next_value()?;
                            }
                            "repo" => {
                                repo = map.next_value()?;
                            }
                            "displayName" => {
                                display_name = map.next_value()?;
                            }
                            "isActive" => {
                                let v: Option<bool> = map.next_value()?;
                                is_active = Some(v.unwrap_or(false));
                            }
                            "agents" => {
                                agents = map.next_value()?;
                            }
                            _ => {
                                let _: IgnoredAny = map.next_value()?;
                            }
                        }
                    }

                    if is_active == Some(true) {
                        Ok(MaybeActiveWorktree(Some(PsWorktree {
                            worktree_id: worktree_id
                                .map(std::borrow::Cow::into_owned)
                                .unwrap_or_default(),
                            repo: repo.map(std::borrow::Cow::into_owned).unwrap_or_default(),
                            display_name: display_name
                                .map(std::borrow::Cow::into_owned)
                                .unwrap_or_default(),
                            is_active: true,
                            agents: agents.unwrap_or_default(),
                        })))
                    } else {
                        Ok(MaybeActiveWorktree(None))
                    }
                }
            }

            deserializer.deserialize_map(WtVisitor)
        }
    }

    struct ActiveWorktreeSeqVisitor;
    impl<'de> Visitor<'de> for ActiveWorktreeSeqVisitor {
        type Value = Option<PsWorktree>;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a sequence of Orca ps worktrees")
        }

        fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut found: Option<PsWorktree> = None;
            while let Some(item) = seq.next_element::<MaybeActiveWorktree>()? {
                if let Some(wt) = item.0 {
                    found = Some(wt);
                    break;
                }
            }
            while seq.next_element::<IgnoredAny>()?.is_some() {}
            Ok(found)
        }
    }

    deserializer.deserialize_seq(ActiveWorktreeSeqVisitor)
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct BorrowedOrcaTerminal<'a> {
    #[serde(default)]
    connected: Option<bool>,
    #[serde(default)]
    writable: Option<bool>,
    #[serde(default)]
    orphaned: Option<bool>,
    #[serde(default, borrow)]
    handle: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    worktree_id: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    tab_id: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    leaf_id: Option<std::borrow::Cow<'a, str>>,
}

struct ParsedOrcaLayout<'a> {
    active_pane: Option<OrcaActivePane>,
    terminals: Vec<BorrowedOrcaTerminal<'a>>,
}

/// Parses `orca terminal list --worktree active --include-visual-layouts --json` in a single pass:
/// extracts the matching `visualLayouts` entry's active pane AND typed terminal entries without
/// double-parsing the JSON or building a `serde_json::Value` DOM for terminal metadata.
fn parse_orca_layout_once<'a>(
    layout_json: &'a str,
    expected_worktree_id: &str,
) -> Option<ParsedOrcaLayout<'a>> {
    use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};

    struct LayoutEntrySeed<'b> {
        expected_wt: &'b str,
    }

    impl<'de> DeserializeSeed<'de> for LayoutEntrySeed<'_> {
        type Value = (Option<String>, Option<serde_json::Value>);

        fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            struct EntryVisitor<'b> {
                expected_wt: &'b str,
            }
            impl<'de> Visitor<'de> for EntryVisitor<'_> {
                type Value = (Option<String>, Option<serde_json::Value>);

                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("a visualLayout object")
                }

                fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
                where
                    M: MapAccess<'de>,
                {
                    let mut wt_id: Option<String> = None;
                    let mut wt_mismatch = false;
                    let mut root: Option<serde_json::Value> = None;

                    while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                        if wt_mismatch {
                            let _: IgnoredAny = map.next_value()?;
                            continue;
                        }
                        match key.as_ref() {
                            "worktreeId" => {
                                let v: Option<std::borrow::Cow<'de, str>> = map.next_value()?;
                                if let Some(s) = v {
                                    let trimmed = s.trim();
                                    if !self.expected_wt.is_empty() && trimmed != self.expected_wt {
                                        wt_mismatch = true;
                                        root = None;
                                    } else {
                                        wt_id = Some(trimmed.to_string());
                                    }
                                }
                            }
                            "root" => {
                                root = map.next_value()?;
                            }
                            _ => {
                                let _: IgnoredAny = map.next_value()?;
                            }
                        }
                    }
                    if wt_mismatch {
                        Ok((None, None))
                    } else {
                        Ok((wt_id, root))
                    }
                }
            }
            deserializer.deserialize_map(EntryVisitor {
                expected_wt: self.expected_wt,
            })
        }
    }

    struct VisualLayoutsSeed<'b> {
        expected_wt: &'b str,
    }

    impl<'de> DeserializeSeed<'de> for VisualLayoutsSeed<'_> {
        type Value = Option<serde_json::Value>;

        fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            struct SeqVisitor<'b> {
                expected_wt: &'b str,
            }
            impl<'de> Visitor<'de> for SeqVisitor<'_> {
                type Value = Option<serde_json::Value>;

                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("visualLayouts sequence or null")
                }

                fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                    Ok(None)
                }

                fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
                    Ok(None)
                }

                fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
                where
                    A: SeqAccess<'de>,
                {
                    let mut count = 0usize;
                    let mut matched_root: Option<serde_json::Value> = None;
                    let mut single_root: Option<serde_json::Value> = None;

                    while let Some((wt_id, root)) = seq.next_element_seed(LayoutEntrySeed {
                        expected_wt: self.expected_wt,
                    })? {
                        count += 1;
                        if !self.expected_wt.is_empty() {
                            if wt_id.as_deref() == Some(self.expected_wt) {
                                matched_root = root;
                                break;
                            }
                        } else if count == 1 {
                            single_root = root;
                        } else {
                            single_root = None;
                            break;
                        }
                    }
                    while seq.next_element::<IgnoredAny>()?.is_some() {}
                    if !self.expected_wt.is_empty() {
                        Ok(matched_root)
                    } else if count == 1 {
                        Ok(single_root)
                    } else {
                        Ok(None)
                    }
                }
            }
            deserializer.deserialize_any(SeqVisitor {
                expected_wt: self.expected_wt,
            })
        }
    }

    struct ResultSeed<'b> {
        expected_wt: &'b str,
    }

    impl<'de> DeserializeSeed<'de> for ResultSeed<'_> {
        type Value = (Option<serde_json::Value>, Vec<BorrowedOrcaTerminal<'de>>);

        fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            struct ResVisitor<'b> {
                expected_wt: &'b str,
            }
            impl<'de> Visitor<'de> for ResVisitor<'_> {
                type Value = (Option<serde_json::Value>, Vec<BorrowedOrcaTerminal<'de>>);

                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("result object or null")
                }

                fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                    Ok((None, Vec::new()))
                }

                fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
                    Ok((None, Vec::new()))
                }

                fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
                where
                    M: MapAccess<'de>,
                {
                    let mut root = None;
                    let mut terminals = Vec::new();
                    while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                        match key.as_ref() {
                            "visualLayouts" => {
                                root = map.next_value_seed(VisualLayoutsSeed {
                                    expected_wt: self.expected_wt,
                                })?;
                            }
                            "terminals" => {
                                terminals = map
                                    .next_value::<Option<Vec<BorrowedOrcaTerminal<'de>>>>()?
                                    .unwrap_or_default();
                            }
                            _ => {
                                let _: IgnoredAny = map.next_value()?;
                            }
                        }
                    }
                    Ok((root, terminals))
                }
            }
            deserializer.deserialize_any(ResVisitor {
                expected_wt: self.expected_wt,
            })
        }
    }

    struct RespSeed<'b> {
        expected_wt: &'b str,
    }

    impl<'de> DeserializeSeed<'de> for RespSeed<'_> {
        type Value = Option<(Option<serde_json::Value>, Vec<BorrowedOrcaTerminal<'de>>)>;

        fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            struct RespVisitor<'b> {
                expected_wt: &'b str,
            }
            impl<'de> Visitor<'de> for RespVisitor<'_> {
                type Value = Option<(Option<serde_json::Value>, Vec<BorrowedOrcaTerminal<'de>>)>;

                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("Orca terminal list response")
                }

                fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
                where
                    M: MapAccess<'de>,
                {
                    let mut ok = false;
                    let mut result = None;
                    while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                        match key.as_ref() {
                            "ok" => {
                                ok = map.next_value::<Option<bool>>()?.unwrap_or(false);
                            }
                            "result" => {
                                result = Some(map.next_value_seed(ResultSeed {
                                    expected_wt: self.expected_wt,
                                })?);
                            }
                            _ => {
                                let _: IgnoredAny = map.next_value()?;
                            }
                        }
                    }
                    Ok(result.map(|(root, terminals)| (if ok { root } else { None }, terminals)))
                }
            }
            deserializer.deserialize_map(RespVisitor {
                expected_wt: self.expected_wt,
            })
        }
    }

    let mut de = serde_json::Deserializer::from_str(layout_json);
    let (root, terminals) = RespSeed {
        expected_wt: expected_worktree_id,
    }
    .deserialize(&mut de)
    .ok()??;
    let active_pane = root
        .as_ref()
        .and_then(extract_active_pane_from_layout_node);
    Some(ParsedOrcaLayout {
        active_pane,
        terminals,
    })
}

fn parse_orca_worktree_and_layout(
    ps_stdout: &str,
    layout_stdout: Option<&str>,
) -> Option<(OrcaActiveWorktree, Vec<OrcaPaneHandle>)> {
    #[derive(serde::Deserialize)]
    struct PsResp {
        ok: bool,
        result: Option<PsResult>,
    }
    #[derive(serde::Deserialize)]
    struct PsResult {
        #[serde(default, deserialize_with = "de_active_ps_worktree")]
        worktrees: Option<PsWorktree>,
    }

    let parsed: PsResp = serde_json::from_str(ps_stdout).ok()?;
    if !parsed.ok {
        return None;
    }
    let active = parsed.result?.worktrees?;
    if !active.is_active || (active.worktree_id.is_empty() && active.repo.is_empty()) {
        return None;
    }

    let parsed_layout = layout_stdout
        .and_then(|json| parse_orca_layout_once(json, &active.worktree_id));

    let (active_pane_key, active_pane_title) =
        if let Some(pane) = parsed_layout.as_ref().and_then(|l| l.active_pane.as_ref()) {
            let pane_key = pane.pane_key();
            let matched_agent = match_orca_agent_for_pane(&active.agents, pane, pane_key.as_deref());
            let agent_rich_title = matched_agent.and_then(|a| {
                [
                    a.conversation_name.as_deref(),
                    a.task_title.as_deref(),
                    a.display_name.as_deref(),
                    a.activity.as_ref().and_then(|act| act.title.as_deref()),
                ]
                .into_iter()
                .flatten()
                .map(str::trim)
                .find(|t| !is_generic_orca_pane_title(t))
                .map(str::to_string)
            });
            let best_title = agent_rich_title
                .or_else(|| {
                    let t = pane.tab_title.trim();
                    if !t.is_empty() && !t.eq_ignore_ascii_case("orca") {
                        Some(t.to_string())
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    let t = pane.leaf_title.trim();
                    if !t.is_empty() {
                        Some(t.to_string())
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    matched_agent
                        .and_then(|a| a.agent_type.as_deref())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                });
            (pane_key, best_title)
        } else {
            (None, None)
        };

    // Single pass over typed terminal entries: collect all discovered handles AND resolve the
    // active terminal handle simultaneously.
    let mut discovered_handles = Vec::new();
    let mut active_terminal_handle: Option<String> = None;
    let mut fallback_pane_match: Option<String> = None;
    let wanted_pane = active_pane_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let wanted_wt = active.worktree_id.trim();

    if let Some(layout) = parsed_layout {
        discovered_handles.reserve(layout.terminals.len());
        for t in layout.terminals {
            if !t.connected.unwrap_or(false)
                || !t.writable.unwrap_or(false)
                || t.orphaned.unwrap_or(false)
            {
                continue;
            }
            let Some(raw_handle) = t.handle.as_deref() else {
                continue;
            };
            let trimmed_handle = raw_handle.trim();
            let t_wt = t.worktree_id.as_deref().unwrap_or("").trim();
            let tab_id = t.tab_id.as_deref().unwrap_or("").trim();
            let leaf_id = t.leaf_id.as_deref().unwrap_or("").trim();
            let candidate_pane = if !tab_id.is_empty() && !leaf_id.is_empty() {
                format!("{tab_id}:{leaf_id}")
            } else if !leaf_id.is_empty() {
                leaf_id.to_string()
            } else {
                tab_id.to_string()
            };

            if active_terminal_handle.is_none() {
                if let Some(wp) = wanted_pane {
                    if candidate_pane.eq_ignore_ascii_case(wp) {
                        if wanted_wt.is_empty() || t_wt == wanted_wt {
                            active_terminal_handle = Some(raw_handle.to_string());
                        } else if t_wt.is_empty() && fallback_pane_match.is_none() {
                            fallback_pane_match = Some(raw_handle.to_string());
                        }
                    }
                } else if !wanted_wt.is_empty() && t_wt == wanted_wt {
                    active_terminal_handle = Some(raw_handle.to_string());
                }
            }

            if !trimmed_handle.is_empty() {
                discovered_handles.push(OrcaPaneHandle {
                    worktree_id: t_wt.to_string(),
                    pane_key: candidate_pane,
                    handle: trimmed_handle.to_string(),
                });
            }
        }
    }
    if active_terminal_handle.is_none() {
        active_terminal_handle = fallback_pane_match;
    }

    Some((
        OrcaActiveWorktree {
            worktree_id: active.worktree_id,
            repo: active.repo,
            display_name: active.display_name,
            active_pane_key,
            active_pane_title,
            active_terminal_handle,
        },
        discovered_handles,
    ))
}

fn fetch_orca_active_worktree() -> Option<(OrcaActiveWorktree, Vec<OrcaPaneHandle>)> {
    let cli = std::env::var("ORCA_CLI_COMMAND")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| find_orca_bin().map(|p| p.to_string_lossy().to_string()))
        .unwrap_or_else(|| "orca".to_string());

    // Fetch active worktree metadata and active visual tab/pane layout in parallel (~350ms total).
    let cli_for_layout = cli.clone();
    let layout_thread = std::thread::spawn(move || {
        run_orca_cli_stdout(
            &cli_for_layout,
            &[
                "terminal",
                "list",
                "--worktree",
                "active",
                "--include-visual-layouts",
                "--json",
            ],
            Duration::from_millis(2500),
        )
    });

    let ps_stdout = run_orca_cli_stdout(
        &cli,
        &["worktree", "ps", "--json"],
        Duration::from_millis(2500),
    );
    let layout_stdout = layout_thread.join().ok().flatten();

    let stdout_buf = ps_stdout?;
    parse_orca_worktree_and_layout(&stdout_buf, layout_stdout.as_deref())
}

fn format_orca_context(
    wt: &OrcaActiveWorktree,
    ax: Option<&AxFocusedContext>,
) -> (String, String) {
    let base = if !wt.repo.is_empty() && !wt.display_name.is_empty() {
        format!("{} / {}", wt.repo, wt.display_name)
    } else if !wt.repo.is_empty() {
        wt.repo.clone()
    } else {
        wt.display_name.clone()
    };
    let pane_title = wt
        .active_pane_title
        .as_deref()
        .map(str::trim)
        .filter(|t| {
            !t.is_empty()
                && !t.eq_ignore_ascii_case("orca")
                && !t.eq_ignore_ascii_case(&wt.repo)
                && !t.eq_ignore_ascii_case(&wt.display_name)
        });
    let ax_tab = ax
        .and_then(|a| a.tab_title.as_deref())
        .map(str::trim)
        .filter(|t| {
            !t.is_empty()
                && !t.eq_ignore_ascii_case("orca")
                && !t.eq_ignore_ascii_case(&wt.repo)
                && !t.eq_ignore_ascii_case(&wt.display_name)
        });
    let extra_label = pane_title.or(ax_tab);
    let label = match extra_label {
        Some(tab) => truncate_context_label(&format!("{base} · {tab}"), 72),
        None => truncate_context_label(&base, 64),
    };
    let key = if let Some(pane_key) = wt
        .active_pane_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty())
    {
        format!(
            "orca:{}|pane:{}",
            wt.worktree_id,
            normalize_context_key_part(pane_key)
        )
    } else if let Some(tab) = ax_tab {
        format!("orca:{}|{}", wt.worktree_id, normalize_context_key_part(tab))
    } else {
        format!("orca:{}", wt.worktree_id)
    };
    (label, key)
}

#[derive(Default)]
pub struct OrcaContextEnricher;

impl OrcaContextEnricher {
    pub fn new() -> Self {
        Self
    }
}

impl ContextEnricher for OrcaContextEnricher {
    fn id(&self) -> &'static str {
        "orca"
    }

    fn matches(&self, info: &ActiveWindowInfo) -> bool {
        is_orca_app(info)
    }

    fn enrich(
        &self,
        _info: &ActiveWindowInfo,
        ax: Option<&AxFocusedContext>,
    ) -> Option<(String, String)> {
        let wt = cached_orca_active_worktree()?;
        Some(format_orca_context(&wt, ax))
    }

    fn invalidate_cache(&self) {
        invalidate_orca_worktree_cache();
    }
}

// ============================================================================
// 2. Orca Terminal Session Adapter (`SessionAdapter`)
// ============================================================================

fn find_orca_bin() -> Option<PathBuf> {
    if let Ok(env_cli) = std::env::var("ORCA_CLI_COMMAND") {
        let trimmed = env_cli.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    static DETECTED: OnceLock<PathBuf> = OnceLock::new();
    let path = DETECTED.get_or_init(|| {
        for candidate in [
            "/Applications/Orca.app/Contents/Resources/bin/orca",
            "/usr/local/bin/orca",
            "/opt/homebrew/bin/orca",
        ] {
            let p = PathBuf::from(candidate);
            if p.exists() {
                return p;
            }
        }
        PathBuf::from("orca")
    });
    Some(path.clone())
}

pub struct OrcaTerminalAdapter;

#[async_trait]
impl SessionAdapter for OrcaTerminalAdapter {
    fn id(&self) -> &'static str {
        "orca"
    }

    fn handles(&self, kind: &AgentTargetKind) -> bool {
        *kind == AgentTargetKind::OrcaTerminal
    }

    async fn discover(&self) -> Result<Vec<DiscoveredSession>> {
        let bin = find_orca_bin().ok_or_else(|| anyhow!("orca not found"))?;
        let mut cmd = tokio::process::Command::new(bin);
        cmd.args(["terminal", "list", "--limit", "40", "--json"]);
        let output =
            run_cmd_with_timeout(cmd, Duration::from_secs(5), "`orca terminal list`").await?;

        if !output.status.success() {
            return Ok(Vec::new());
        }

        let val: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        let terminals = val
            .pointer("/result/terminals")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        let mut out = Vec::new();
        for t in terminals {
            let connected = t.get("connected").and_then(|v| v.as_bool()).unwrap_or(false);
            let writable = t.get("writable").and_then(|v| v.as_bool()).unwrap_or(false);
            let orphaned = t.get("orphaned").and_then(|v| v.as_bool()).unwrap_or(false);
            if !connected || !writable || orphaned {
                continue;
            }
            let Some(handle) = t.get("handle").and_then(|v| v.as_str()) else {
                continue;
            };
            let title = t
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("Terminal");
            let worktree_path = t
                .get("worktreePath")
                .and_then(|v| v.as_str())
                .map(ToString::to_string);
            let repo_name = worktree_path
                .as_deref()
                .and_then(|p| Path::new(p).file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("workspace");
            let branch = t
                .get("branch")
                .and_then(|v| v.as_str())
                .map(|b| b.trim_start_matches("refs/heads/").to_string());
            let agent_identity = t
                .get("agentIdentity")
                .and_then(|v| v.as_str())
                .map(ToString::to_string);

            let badge = agent_identity
                .as_deref()
                .map(|a| format!("[{a}] "))
                .unwrap_or_default();
            let label = format!("{badge}{repo_name} · {title}");

            out.push(DiscoveredSession {
                id: handle.to_string(),
                kind: AgentTargetKind::OrcaTerminal,
                label,
                worktree_path,
                branch,
                agent_identity,
                connected,
            });
        }

        // Prioritize terminals recognized as live AI agents (antigravity/claude/codex) first
        out.sort_by_key(|s| if s.agent_identity.is_some() { 0 } else { 1 });
        Ok(out)
    }

    async fn dispatch(&self, config: &AgentTargetConfig, payload: &str) -> Result<String> {
        let handle = config
            .orca_terminal_handle
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| anyhow!("no Orca terminal selected in HUD target picker"))?;
        let bin = find_orca_bin().ok_or_else(|| anyhow!("orca CLI not found"))?;
        let mut cmd = tokio::process::Command::new(bin);
        // Use `--flag=value` syntax so payloads starting with `-` are never parsed as flags.
        cmd.args([
            "terminal",
            "send",
            &format!("--terminal={handle}"),
            &format!("--text={payload}"),
        ]);
        if config.auto_submit {
            cmd.args(["--enter", "--wait-submit", "5"]);
        }
        cmd.arg("--json");

        let output =
            run_cmd_with_timeout(cmd, Duration::from_secs(15), "`orca terminal send`").await?;
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        if !output.status.success() {
            return Err(anyhow!("orca terminal send failed: {stderr} {stdout}"));
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&stdout) {
            if val.get("ok").and_then(|v| v.as_bool()) == Some(false) {
                return Err(anyhow!("orca terminal send rejected: {stdout}"));
            }
        }
        Ok(format!(
            "Delivered prompt to Orca session ({})",
            config.orca_terminal_label.as_deref().unwrap_or(handle)
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_orca_context_formats_worktree_and_distinguishes_agents_within_same_worktree() {
        let base_wt = OrcaActiveWorktree {
            worktree_id: "repo1::/code/computer-hud".into(),
            repo: "computer-hud".into(),
            display_name: "main".into(),
            active_pane_key: None,
            active_pane_title: None,
            active_terminal_handle: None,
        };
        let (lbl, key) = format_orca_context(&base_wt, None);
        assert_eq!(lbl, "computer-hud / main");
        assert_eq!(key, "orca:repo1::/code/computer-hud");

        let agent_a = OrcaActiveWorktree {
            worktree_id: "repo1::/code/computer-hud".into(),
            repo: "computer-hud".into(),
            display_name: "main".into(),
            active_pane_key: Some("tab-aaa:leaf-111".into()),
            active_pane_title: Some("Screen-Aware Floating Agent Widget".into()),
            active_terminal_handle: None,
        };
        let agent_b = OrcaActiveWorktree {
            worktree_id: "repo1::/code/computer-hud".into(),
            repo: "computer-hud".into(),
            display_name: "main".into(),
            active_pane_key: Some("tab-bbb:leaf-222".into()),
            active_pane_title: Some("Improving Text-to-Speech Latency".into()),
            active_terminal_handle: None,
        };
        let (lbl_a, key_a) = format_orca_context(&agent_a, None);
        let (lbl_b, key_b) = format_orca_context(&agent_b, None);
        assert_eq!(
            lbl_a,
            "computer-hud / main · Screen-Aware Floating Agent Widget"
        );
        assert_eq!(
            lbl_b,
            "computer-hud / main · Improving Text-to-Speech Latency"
        );
        assert_ne!(key_a, key_b);
        assert_eq!(
            key_a,
            "orca:repo1::/code/computer-hud|pane:tab-aaa:leaf-111"
        );
        assert_eq!(
            key_b,
            "orca:repo1::/code/computer-hud|pane:tab-bbb:leaf-222"
        );

        // Auto-renaming an existing conversation in the SAME tab/leaf must keep context_key
        // identical so live dictation never splits mid-conversation.
        let agent_a_renamed = OrcaActiveWorktree {
            active_pane_title: Some("New Conversation Title".into()),
            ..agent_a
        };
        let (lbl_renamed, key_renamed) = format_orca_context(&agent_a_renamed, None);
        assert_eq!(lbl_renamed, "computer-hud / main · New Conversation Title");
        assert_eq!(key_renamed, key_a);
    }

    #[test]
    fn parse_orca_visual_layout_extracts_active_tab_and_rejects_mismatched_worktree() {
        let json = r#"{
            "ok": true,
            "result": {
                "visualLayouts": [
                    {
                        "worktreeId": "wt-1::/code/computer-hud",
                        "root": {
                            "type": "group",
                            "groupId": "g1",
                            "activeTabId": "tab-2",
                            "tabs": [
                                {
                                    "tabId": "tab-1",
                                    "title": "First Agent",
                                    "activeLeafId": "leaf-1",
                                    "panes": { "type": "terminal", "leafId": "leaf-1", "title": "agy-neon", "active": false }
                                },
                                {
                                    "tabId": "tab-2",
                                    "title": "Second Agent",
                                    "activeLeafId": "leaf-2",
                                    "panes": { "type": "terminal", "leafId": "leaf-2", "title": "agy-neon", "active": true }
                                }
                            ]
                        }
                    }
                ]
            }
        }"#;

        let pane = parse_orca_active_pane_from_visual_layouts(json, "wt-1::/code/computer-hud")
            .expect("should parse active tab from group layout");
        assert_eq!(pane.tab_id, "tab-2");
        assert_eq!(pane.leaf_id, "leaf-2");
        assert_eq!(pane.tab_title, "Second Agent");
        assert_eq!(pane.leaf_title, "agy-neon");
        assert_eq!(pane.pane_key().as_deref(), Some("tab-2:leaf-2"));

        // Mismatched worktreeId must return None so a concurrent switch never mixes tabs across worktrees.
        assert!(parse_orca_active_pane_from_visual_layouts(json, "wt-other::/code/foo").is_none());
    }

    #[test]
    fn merge_orca_cache_update_preserves_pane_on_transient_layout_timeout() {
        let prev = OrcaActiveWorktree {
            worktree_id: "wt-1".into(),
            repo: "computer-hud".into(),
            display_name: "main".into(),
            active_pane_key: Some("tab-1:leaf-1".into()),
            active_pane_title: Some("Agent A".into()),
            active_terminal_handle: Some("term-1".into()),
        };
        let transient_miss_same_wt = OrcaActiveWorktree {
            worktree_id: "wt-1".into(),
            repo: "computer-hud".into(),
            display_name: "main".into(),
            active_pane_key: None,
            active_pane_title: None,
            active_terminal_handle: None,
        };
        let merged = merge_orca_cache_update(Some(&prev), transient_miss_same_wt);
        assert_eq!(merged.active_pane_key.as_deref(), Some("tab-1:leaf-1"));
        assert_eq!(merged.active_pane_title.as_deref(), Some("Agent A"));
        assert_eq!(merged.active_terminal_handle.as_deref(), Some("term-1"));

        // Different worktree must NOT inherit the old worktree's pane.
        let switched_wt = OrcaActiveWorktree {
            worktree_id: "wt-2".into(),
            repo: "computer-hud".into(),
            display_name: "feat".into(),
            active_pane_key: None,
            active_pane_title: None,
            active_terminal_handle: None,
        };
        let merged_other = merge_orca_cache_update(Some(&prev), switched_wt);
        assert!(merged_other.active_pane_key.is_none());
        assert!(merged_other.active_pane_title.is_none());
        assert!(merged_other.active_terminal_handle.is_none());
    }

    #[test]
    fn match_orca_agent_for_pane_prefers_exact_leaf_over_sibling_in_same_tab() {
        let agents = vec![
            OrcaPsAgent {
                pane_key: Some("tab-1:leaf-1".into()),
                agent_type: Some("agy".into()),
                conversation_name: Some("Left Split Agent".into()),
                task_title: None,
                display_name: None,
                activity: None,
            },
            OrcaPsAgent {
                pane_key: Some("tab-1:leaf-2".into()),
                agent_type: Some("agy".into()),
                conversation_name: Some("Right Split Agent".into()),
                task_title: None,
                display_name: None,
                activity: None,
            },
        ];
        let right_pane = OrcaActivePane {
            tab_id: "tab-1".into(),
            leaf_id: "leaf-2".into(),
            tab_title: "Split Tab".into(),
            leaf_title: "agy-neon".into(),
        };
        let matched =
            match_orca_agent_for_pane(&agents, &right_pane, right_pane.pane_key().as_deref())
                .expect("should match exact leaf");
        assert_eq!(
            matched.conversation_name.as_deref(),
            Some("Right Split Agent")
        );

        // Unknown leaf in the same tab still falls back to tab prefix.
        let fallback_pane = OrcaActivePane {
            tab_id: "tab-1".into(),
            leaf_id: "leaf-99".into(),
            tab_title: "Split Tab".into(),
            leaf_title: "agy-neon".into(),
        };
        let fallback = match_orca_agent_for_pane(
            &agents,
            &fallback_pane,
            fallback_pane.pane_key().as_deref(),
        )
        .expect("should fall back to tab prefix");
        assert_eq!(fallback.conversation_name.as_deref(), Some("Left Split Agent"));
    }

    #[test]
    fn parse_orca_visual_layout_selects_focused_second_group_in_split() {
        let json = r#"{
            "ok": true,
            "result": {
                "visualLayouts": [
                    {
                        "worktreeId": "wt-1",
                        "root": {
                            "type": "split",
                            "first": {
                                "type": "group",
                                "activeTabId": "tab-left",
                                "tabs": [
                                    {
                                        "tabId": "tab-left",
                                        "title": "Left Group Agent",
                                        "activeLeafId": "leaf-left",
                                        "panes": { "type": "terminal", "leafId": "leaf-left", "title": "agy-neon", "active": true }
                                    }
                                ]
                            },
                            "second": {
                                "type": "group",
                                "activeTabId": "tab-right",
                                "tabs": [
                                    {
                                        "tabId": "tab-right",
                                        "title": "Right Group Agent",
                                        "activeLeafId": "leaf-right",
                                        "panes": { "type": "terminal", "leafId": "leaf-right", "title": "agy-neon", "active": true, "focused": true }
                                    }
                                ]
                            }
                        }
                    }
                ]
            }
        }"#;

        let pane = parse_orca_active_pane_from_visual_layouts(json, "wt-1")
            .expect("should pick focused second group");
        assert_eq!(pane.tab_id, "tab-right");
        assert_eq!(pane.leaf_id, "leaf-right");
        assert_eq!(pane.tab_title, "Right Group Agent");
    }

    #[test]
    fn orca_send_enter_args_omit_empty_text_flag_and_list_args_scope_to_worktree() {
        let send_args = build_orca_send_enter_args("term_abc");
        assert!(
            !send_args.iter().any(|a| a.starts_with("--text")),
            "Orca CLI rejects empty `--text=` with invalid_argument; bare `--enter` must omit --text: {send_args:?}"
        );
        assert_eq!(
            send_args,
            vec!["terminal", "send", "--terminal=term_abc", "--enter", "--json"]
        );

        let scoped_list = build_orca_terminal_list_args("repo1::/code/computer-hud");
        assert_eq!(
            scoped_list,
            vec![
                "terminal",
                "list",
                "--worktree",
                "repo1::/code/computer-hud",
                "--limit",
                "100",
                "--json",
            ]
        );

        let unscoped_list = build_orca_terminal_list_args("   ");
        assert!(!unscoped_list.iter().any(|a| a == "--worktree"));
    }

    #[test]
    fn recent_orca_handles_preserve_previous_pane_across_switch_and_parse_context_key() {
        let json: serde_json::Value = serde_json::from_str(
            r#"{
                "ok": true,
                "result": {
                    "terminals": [
                        {
                            "handle": "term_prev",
                            "worktreeId": "wt-1::/code/computer-hud",
                            "tabId": "Tab-AAA",
                            "leafId": "Leaf-111",
                            "connected": true,
                            "writable": true,
                            "orphaned": false
                        },
                        {
                            "handle": "term_next",
                            "worktreeId": "wt-1::/code/computer-hud",
                            "tabId": "Tab-BBB",
                            "leafId": "Leaf-222",
                            "connected": true,
                            "writable": true,
                            "orphaned": false
                        },
                        {
                            "handle": "term_dead",
                            "worktreeId": "wt-1::/code/computer-hud",
                            "tabId": "Tab-CCC",
                            "leafId": "Leaf-333",
                            "connected": false,
                            "writable": true,
                            "orphaned": false
                        }
                    ]
                }
            }"#,
        )
        .expect("valid json");

        let mut recent = Vec::new();
        record_recent_orca_handles(&mut recent, extract_orca_terminal_handles_from_json(&json));
        assert_eq!(recent.len(), 2, "disconnected terminals must be skipped");

        // Lowercased context_key round-trip must still resolve the previous pane's handle
        // even after active focus moves to Tab-BBB.
        let (wt, pane) = parse_orca_pane_from_context_key(
            "orca:wt-1::/code/computer-hud|pane:tab-aaa:leaf-111",
        )
        .expect("should parse pane from context key");
        assert_eq!(wt, "wt-1::/code/computer-hud");
        assert_eq!(pane.as_deref(), Some("tab-aaa:leaf-111"));
        assert_eq!(
            lookup_recent_orca_handle(&recent, &wt, pane.as_deref()).as_deref(),
            Some("term_prev")
        );
        assert_eq!(
            match_orca_terminal_handle_in_json(&json, &wt, pane.as_deref()).as_deref(),
            Some("term_prev")
        );

        // Context key without explicit `|pane:` still parses the worktree id cleanly.
        assert_eq!(
            parse_orca_pane_from_context_key("orca:wt-1::/code/computer-hud"),
            Some(("wt-1::/code/computer-hud".to_string(), None))
        );
        assert_eq!(parse_orca_pane_from_context_key("slack:general"), None);

        // Worktree disambiguation: identical pane key in another worktree must NOT match
        // when a different worktreeId is requested.
        let cross_wt_json: serde_json::Value = serde_json::from_str(
            r#"{
                "ok": true,
                "result": {
                    "terminals": [
                        {
                            "handle": "term_wt_a",
                            "worktreeId": "wt-a",
                            "tabId": "Tab-1",
                            "leafId": "Leaf-1",
                            "connected": true,
                            "writable": true,
                            "orphaned": false
                        },
                        {
                            "handle": "term_wt_b",
                            "worktreeId": "wt-b",
                            "tabId": "Tab-1",
                            "leafId": "Leaf-1",
                            "connected": true,
                            "writable": true,
                            "orphaned": false
                        }
                    ]
                }
            }"#,
        )
        .expect("valid json");
        assert_eq!(
            match_orca_terminal_handle_in_json(&cross_wt_json, "wt-b", Some("Tab-1:Leaf-1"))
                .as_deref(),
            Some("term_wt_b")
        );
        assert_eq!(
            match_orca_terminal_handle_in_json(&cross_wt_json, "wt-c", Some("Tab-1:Leaf-1")),
            None
        );

        // Cached active pane and recent_handles must also enforce worktree disambiguation
        // so identical pane keys across two worktrees never send Enter to the wrong worktree.
        let mut cross_recent = Vec::new();
        record_recent_orca_handles(
            &mut cross_recent,
            extract_orca_terminal_handles_from_json(&cross_wt_json),
        );
        assert_eq!(
            lookup_recent_orca_handle(&cross_recent, "wt-b", Some("Tab-1:Leaf-1")).as_deref(),
            Some("term_wt_b")
        );
        assert_eq!(
            lookup_recent_orca_handle(&cross_recent, "wt-c", Some("Tab-1:Leaf-1")),
            None,
            "recent handle cache must not fall back across distinct worktree IDs"
        );
        let active_wt = OrcaActiveWorktree {
            worktree_id: "wt-a".into(),
            repo: "repo".into(),
            display_name: "main".into(),
            active_pane_key: Some("Tab-1:Leaf-1".into()),
            active_pane_title: None,
            active_terminal_handle: Some("term_wt_a".into()),
        };
        assert_eq!(
            match_cached_active_orca_handle(&active_wt, "wt-a", Some("Tab-1:Leaf-1")).as_deref(),
            Some("term_wt_a")
        );
        assert_eq!(
            match_cached_active_orca_handle(&active_wt, "wt-b", Some("Tab-1:Leaf-1")),
            None,
            "cached active pane must not match a different worktree ID"
        );
    }

    #[test]
    fn parse_orca_worktree_and_layout_single_pass_selects_active_and_handles() {
        // Test both key orderings (`agents` before `isActive` and `isActive` before `agents`).
        let ps_json = serde_json::json!({
            "ok": true,
            "result": {
                "worktrees": [
                    {
                        "worktreeId": "wt-inactive-1",
                        "repo": "other",
                        "displayName": "old",
                        "isActive": false,
                        "agents": [{ "paneKey": "t0:l0", "conversationName": "Should Skip" }]
                    },
                    {
                        "agents": [{ "paneKey": "tab-2:leaf-9", "conversationName": "Active Agent Task" }],
                        "worktreeId": "wt-active",
                        "repo": "computer-hud",
                        "displayName": "main",
                        "isActive": true
                    },
                    {
                        "worktreeId": "wt-inactive-2",
                        "repo": "ignored",
                        "displayName": "tail",
                        "isActive": false,
                        "agents": []
                    }
                ]
            }
        })
        .to_string();

        let layout_json = serde_json::json!({
            "ok": true,
            "result": {
                "terminals": [
                    {
                        "handle": "term-other",
                        "worktreeId": "wt-inactive-1",
                        "tabId": "tab-2",
                        "leafId": "leaf-9",
                        "connected": true,
                        "writable": true,
                        "orphaned": false
                    },
                    {
                        "handle": "term-active",
                        "worktreeId": "wt-active",
                        "tabId": "tab-2",
                        "leafId": "leaf-9",
                        "connected": true,
                        "writable": true,
                        "orphaned": false
                    }
                ],
                "visualLayouts": [
                    {
                        "worktreeId": "wt-inactive-1",
                        "root": { "type": "group", "tabs": [] }
                    },
                    {
                        "worktreeId": "wt-active",
                        "root": {
                            "type": "group",
                            "focused": true,
                            "activeTabId": "tab-2",
                            "tabs": [{
                                "tabId": "tab-2",
                                "title": "claude",
                                "activeLeafId": "leaf-9",
                                "panes": { "type": "leaf", "leafId": "leaf-9", "title": "claude", "active": true }
                            }]
                        }
                    }
                ]
            }
        })
        .to_string();

        let (wt, handles) = parse_orca_worktree_and_layout(&ps_json, Some(&layout_json)).unwrap();
        assert_eq!(wt.worktree_id, "wt-active");
        assert_eq!(wt.repo, "computer-hud");
        assert_eq!(wt.active_pane_key.as_deref(), Some("tab-2:leaf-9"));
        assert_eq!(wt.active_pane_title.as_deref(), Some("Active Agent Task"));
        assert_eq!(wt.active_terminal_handle.as_deref(), Some("term-active"));
        assert_eq!(handles.len(), 2);

        // Regression: `"visualLayouts": null` must NOT discard `terminals` handles.
        let null_layouts_json = serde_json::json!({
            "ok": true,
            "result": {
                "terminals": [{
                    "handle": "term-fallback",
                    "worktreeId": "wt-active",
                    "tabId": "tab-2",
                    "leafId": "leaf-9",
                    "connected": true,
                    "writable": true,
                    "orphaned": false
                }],
                "visualLayouts": null
            }
        })
        .to_string();
        let (wt2, handles2) =
            parse_orca_worktree_and_layout(&ps_json, Some(&null_layouts_json)).unwrap();
        assert_eq!(wt2.active_pane_key, None);
        assert_eq!(wt2.active_terminal_handle.as_deref(), Some("term-fallback"));
        assert_eq!(handles2.len(), 1);
    }

    #[test]
    fn classifies_orca_terminal_tail_and_parses_wait_outcomes() {
        let (p_blocked, reason_b, _) =
            classify_orca_terminal_tail("Run git push?\n1. Allow once\n2. Deny\n");
        assert_eq!(p_blocked, shared_types::AttentionPriority::Blocked);
        assert_eq!(reason_b, "Waiting for approval");

        let (p_err, reason_e, _) =
            classify_orca_terminal_tail("Compiling foo\nerror: cannot find value `x`\n");
        assert_eq!(p_err, shared_types::AttentionPriority::Urgent);
        assert_eq!(reason_e, "Finished with error");

        let (p_ready, reason_r, preview) =
            classify_orca_terminal_tail("────────\nAll 42 tests passed.\nDone!\n");
        assert_eq!(p_ready, shared_types::AttentionPriority::Ready);
        assert_eq!(reason_r, "Finished turn");
        assert!(preview.contains("All 42 tests passed."));

        assert_eq!(
            parse_orca_wait_outcome(&serde_json::json!({"ok": true, "result": {"satisfied": true}}), true),
            OrcaWaitOutcome::Idle
        );
        assert_eq!(
            parse_orca_wait_outcome(&serde_json::json!({"ok": true, "result": {"timedOut": true}}), true),
            OrcaWaitOutcome::TimedOut
        );
        assert_eq!(
            parse_orca_wait_outcome(&serde_json::json!({"ok": false, "error": {"code": "timeout"}}), false),
            OrcaWaitOutcome::TimedOut
        );
    }

    #[test]
    fn classifies_blocking_questions_separately_from_concluded_turns_and_polite_signoffs() {
        // 1. Concluded work with polite optional sign-off or passive status -> Ready (NOT Blocked / NOT Auto-next)
        for concluded in [
            "Updated TranscriptDrawer and ran pnpm test:ui (185/185 passed).",
            "Done! All 42 tests passed. Would you like me to commit and push?",
            "All tests green. Want me to push?",
            "### What Changed\n- Rebalanced layout\n### Verification\n- 22/22 test files passed\n\nWant me to open a PR?",
            "Ready to commit and push these changes to origin?",
            "I've implemented the cache optimization and verified benchmarks. Does this look good?",
            "Fixed the build and committed as abc123. Let me know if you need anything else!",
            "PR #673 CI is all green and job-51d38102 is running on Dialga. Checking back in ~10 minutes.",
            "Here is the snippet:\n```rust\nlet x = foo()?;\n```\nAll tests pass.",
            "Fixed the panic (error: expected `;`).\nAll 42 tests passed (0 failed).",
        ] {
            let (prio, reason, _) = classify_orca_terminal_tail(concluded);
            assert_eq!(
                prio,
                shared_types::AttentionPriority::Ready,
                "expected Ready for concluded message: {concluded}"
            );
            assert_eq!(reason, "Finished turn");
        }

        // 2. Real blocking questions, design decisions, and actionable next-step follow-up proposals -> Blocked ("Asking a question")
        for blocking in [
            "Which approach do you prefer: keeping a single KV slot or adding a secondary slot?",
            "### What Changed\n- Updated the schema.\n\nBefore I proceed with the UI, should we use a compact bar or a side drawer?",
            "Could you clarify whether Auto-next should apply to browser tabs too?",
            "I found two config files: dev.toml and prod.toml. Should I update both?",
            "\x1b[36mBefore making changes, please confirm the target branch name.\x1b[0m\n────────\n❯\n? for shortcuts · shift+tab to cycle",
            "Should I go ahead and implement this — and would you like **manual** speaker renames to stay session-only too?",
            "Want me to build `whisper-lora parakeet eval` and run the first baseline vs Stage 1 benchmark on your local data?",
            "*(Status: submitted only—training checks have not been observed yet.)* Want me to watch the CI logs until it finishes and publish the smoke report?",
            "---\n\nWant me to add the token fallback to `scripts/ci_runner.py` and live-test it from your laptop right now?",
            "### Summary\n- Stage 1 tests passed (163/163).\n\nWould you like me to wire up Stage 2 training and run the eval suite next?",
            "Would you like me to commit and push, or wait for CI first?",
        ] {
            let (prio, reason, _) = classify_orca_terminal_tail(blocking);
            assert_eq!(
                prio,
                shared_types::AttentionPriority::Blocked,
                "expected Blocked for blocking question: {blocking}"
            );
            assert_eq!(reason, "Asking a question");
        }
    }

    #[test]
    fn parses_orca_agent_list_for_chats_and_terminals() {
        let raw = serde_json::json!({
            "ok": true,
            "result": {
                "agents": [
                    {
                        "orcaSessionId": "codex_1",
                        "kind": "terminal",
                        "agent": "codex",
                        "state": "working",
                        "mainAgentState": "working",
                        "worktreeId": "repo::/tmp/w1",
                        "workspace": "w1",
                        "repo": "my-repo",
                        "paneKey": "tab1:leaf1",
                        "terminalHandle": "term_1",
                        "title": "Audit loop",
                        "lastAssistantMessage": null,
                        "updatedAt": 100
                    },
                    {
                        "orcaSessionId": "chat_1",
                        "kind": "chat",
                        "agent": "claude",
                        "state": "done",
                        "mainAgentState": "done",
                        "worktreeId": "folder:abc",
                        "workspace": "Job investigator",
                        "paneKey": "structured-agent-session-chat_1:leaf2",
                        "title": "Job investigator",
                        "lastAssistantMessage": "All done.",
                        "updatedAt": 200
                    },
                    {
                        "orcaSessionId": "chat_2",
                        "kind": "chat",
                        "agent": "claude",
                        "state": "done",
                        "worktreeId": "repo::/tmp/pr681",
                        "workspace": "PR 681",
                        "repo": "research",
                        "title": "PR 681 review",
                        "lastAssistantMessage": "Regression test passes."
                    }
                ]
            }
        })
        .to_string();

        let sessions = parse_orca_agent_list(&raw).unwrap();
        assert_eq!(sessions.len(), 3);
        assert!(sessions[0].is_working());
        assert!(sessions[0].can_cli_focus());
        assert_eq!(sessions[0].display_subtitle().as_deref(), Some("my-repo · w1"));

        assert!(!sessions[1].is_working());
        assert!(sessions[1].is_folder_workspace());
        assert!(!sessions[1].can_cli_focus());

        assert!(!sessions[2].is_folder_workspace());
        assert!(sessions[2].can_cli_focus());
        assert_eq!(sessions[2].display_subtitle().as_deref(), Some("research · PR 681"));

        // Verify rename CLI arguments: terminal tabs use `terminal rename`, chats use `chat rename`.
        let term_args = build_orca_rename_args(&sessions[0], "Voice VAD Tuning").unwrap();
        assert_eq!(
            term_args,
            vec!["terminal", "rename", "--terminal", "term_1", "--title", "Voice VAD Tuning", "--json"]
        );
        let chat_args = build_orca_rename_args(&sessions[1], "PR Review Summary").unwrap();
        assert_eq!(
            chat_args,
            vec!["chat", "rename", "--session", "chat_1", "--name", "PR Review Summary", "--json"]
        );
        assert!(build_orca_rename_args(&sessions[0], "   ").is_none());
    }

    #[test]
    fn parses_orca_bot_list_and_builds_bot_chat_focus_args() {
        let raw = serde_json::json!({
            "ok": true,
            "result": {
                "bots": [
                    { "id": "b1", "name": "PR Reviewer" },
                    { "id": "b2", "name": "  QA Helper  " },
                    { "id": "b3", "name": "pr reviewer" },
                    { "id": "b4", "name": "" }
                ]
            }
        })
        .to_string();

        let bots = parse_orca_bot_list(&raw).unwrap();
        assert_eq!(bots, vec!["PR Reviewer", "QA Helper"]);

        let session = OrcaAgentSession {
            orca_session_id: "sess-42".to_string(),
            kind: "chat".to_string(),
            agent: "claude".to_string(),
            state: "done".to_string(),
            worktree_id: "folder:test-bot-1".to_string(),
            workspace: Some("pr reviewer".to_string()),
            repo: None,
            pane_key: Some("structured-agent-session-sess-42:leaf-1".to_string()),
            terminal_handle: None,
            title: Some("Custom title".to_string()),
            last_assistant_message: None,
            last_user_message: None,
            updated_at: None,
        };
        assert_eq!(match_orca_bot_name(&session, &bots), Some("PR Reviewer"));

        let mut non_bot = session.clone();
        non_bot.workspace = Some("Scratchpad".to_string());
        non_bot.title = Some("Scratchpad".to_string());
        assert_eq!(match_orca_bot_name(&non_bot, &bots), None);

        let args = build_orca_bot_chat_focus_args("sess-42", "PR Reviewer").unwrap();
        assert_eq!(
            args,
            vec!["bot", "chats", "open", "chat:sess-42", "--bot", "PR Reviewer", "--focus", "--json"]
        );
        let already_prefixed =
            build_orca_bot_chat_focus_args("chat:sess-42", "PR Reviewer").unwrap();
        assert_eq!(already_prefixed[3], "chat:sess-42");
        assert!(build_orca_bot_chat_focus_args("", "PR Reviewer").is_none());
        assert!(build_orca_bot_chat_focus_args("sess-42", "  ").is_none());

        // Response parsing: ok, navigated=false, ad-hoc chat in bot workspace, non-bot, real error
        assert_eq!(
            parse_orca_bot_chat_focus_outcome(
                r#"{"ok":true,"result":{"focus":{"navigated":true}}}"#,
                "",
                true
            )
            .unwrap(),
            OrcaBotFocusOutcome::Focused
        );
        assert_eq!(
            parse_orca_bot_chat_focus_outcome(
                r#"{"ok":true,"result":{"focus":{"navigated":false}}}"#,
                "",
                true
            )
            .unwrap(),
            OrcaBotFocusOutcome::NotABotOrUnnavigable
        );
        assert_eq!(
            parse_orca_bot_chat_focus_outcome(
                r#"{"ok":false,"error":{"code":"invalid_argument","message":"PR Reviewer has no chat sess-adhoc. `orca bot chats` lists them."}}"#,
                "",
                false
            )
            .unwrap(),
            OrcaBotFocusOutcome::ChatNotManagedByBot
        );
        assert_eq!(
            parse_orca_bot_chat_focus_outcome(
                r#"{"ok":false,"error":{"code":"invalid_argument","message":"No bot named Scratchpad"}}"#,
                "",
                false
            )
            .unwrap(),
            OrcaBotFocusOutcome::NotABotOrUnnavigable
        );
        assert!(parse_orca_bot_chat_focus_outcome(
            r#"{"ok":false,"error":{"code":"internal","message":"daemon disconnected"}}"#,
            "",
            false
        )
        .is_err());

        // Home chat fallback lookup prefers open home chat over closed/secondary chats
        let chats_json = serde_json::json!({
            "ok": true,
            "result": {
                "bot": "PR Reviewer",
                "chats": [
                    { "id": "chat-closed", "home": false, "closed": true },
                    { "id": "chat-home", "home": true, "closed": false },
                    { "id": "chat-other", "home": false, "closed": false }
                ]
            }
        })
        .to_string();
        assert_eq!(
            parse_orca_bot_home_chat_id(&chats_json).as_deref(),
            Some("chat-home")
        );
    }
}
