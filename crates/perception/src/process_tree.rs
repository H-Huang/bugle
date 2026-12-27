//! Generic OS-level process-tree & CWD inspection for terminal emulators and live app discovery.
//!
//! Keeps terminal intelligence completely declarative and app-agnostic: instead of hardcoding
//! per-terminal AppleScript/IPC hacks, we inspect standard POSIX/macOS process hierarchies
//! (`ps` + `lsof` on macOS, `ps` + `/proc` on Linux) with a short TTL cache so hot-path window
//! polling stays non-blocking (<0.05 ms on cache hits).

use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Lightweight process row parsed from `ps -eo pid=,ppid=,args=`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessEntry {
    pub pid: u32,
    pub ppid: u32,
    pub args: String,
}

/// Resolved foreground descendant process + working directory for a focused terminal emulator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalProcessInfo {
    pub child_pid: u32,
    pub process_name: String,
    pub cwd: Option<String>,
}

/// Canonical terminal emulator names (ordered for display/discovery).
pub const KNOWN_TERMINAL_APPS: &[&str] = &[
    "Ghostty",
    "iTerm2",
    "Warp",
    "Terminal",
    "Alacritty",
    "kitty",
    "WezTerm",
    "Hyper",
    "Rio",
    "Tabby",
];

const KNOWN_TERMINAL_BUNDLE_IDS: &[&str] = &[
    "com.mitchellh.ghostty",
    "com.googlecode.iterm2",
    "dev.warp.Warp-Stable",
    "com.apple.Terminal",
    "org.alacritty",
    "net.kovidgoyal.kitty",
    "com.github.wez.wezterm",
];

const INTERACTIVE_SHELLS: &[&str] = &[
    "zsh", "bash", "fish", "sh", "dash", "ksh", "tcsh", "csh", "nu", "nushell", "elvish", "xonsh",
];

const RUNTIME_WRAPPERS: &[&str] = &[
    "node", "nodejs", "bun", "deno", "python", "python3", "python3.11", "python3.12",
    "python3.13", "ruby", "perl", "uv", "npx", "tsx", "env",
];

const IGNORED_HELPER_PROCESSES: &[&str] = &[
    "login",
    "gitstatusd",
    "gitstatusd-darwin-arm64",
    "gitstatusd-darwin-x86_64",
    "gitstatusd-linux-x86_64",
    "gitstatusd-linux-aarch64",
    "ssh-agent",
    "gpg-agent",
    "caffeinate",
    "fswatch",
    "watchman",
    "mdworker",
    "crashpad_handler",
    "chrome_crashpad_handler",
];

/// Returns `true` when `(app_name, bundle_id)` identifies a known terminal emulator so we only
/// run descendant process-tree inspection for terminals (zero cost for browsers/Slack/editors).
pub fn is_known_terminal_app(app_name: &str, bundle_id: Option<&str>) -> bool {
    if let Some(bid) = bundle_id.map(str::trim).filter(|b| !b.is_empty()) {
        if KNOWN_TERMINAL_BUNDLE_IDS
            .iter()
            .any(|known| known.eq_ignore_ascii_case(bid))
        {
            return true;
        }
    }
    let app = app_name.trim();
    if app.is_empty() {
        return false;
    }
    KNOWN_TERMINAL_APPS
        .iter()
        .any(|known| known.eq_ignore_ascii_case(app))
        || app.eq_ignore_ascii_case("iTerm")
        || app.eq_ignore_ascii_case("GNOME Terminal")
        || app.eq_ignore_ascii_case("Konsole")
        || app.eq_ignore_ascii_case("Foot")
        || app.eq_ignore_ascii_case("Tilix")
        || app.eq_ignore_ascii_case("Windows Terminal")
}

/// Normalizes a binary or command path (`-zsh`, `/opt/homebrew/bin/claude`, `node.exe`) to its
/// lowercase executable basename.
pub fn normalize_process_basename(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches('"').trim_matches('\'');
    let without_login_dash = trimmed.strip_prefix('-').unwrap_or(trimmed);
    let base = without_login_dash
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(without_login_dash);
    base.strip_suffix(".exe")
        .or_else(|| base.strip_suffix(".EXE"))
        .unwrap_or(base)
        .trim()
        .to_ascii_lowercase()
}

/// Extracts the effective CLI name from a `ps` `args` command line. When a CLI runs inside a
/// script runtime (`node /opt/homebrew/bin/claude --resume` or `python3 -m aider`), returns the
/// script/module name (`"claude"`, `"aider"`) instead of the generic runtime wrapper (`"node"`,
/// `"python3"`).
pub fn extract_effective_process_name(args: &str) -> String {
    let tokens: Vec<&str> = args.split_whitespace().collect();
    let Some(&first) = tokens.first() else {
        return String::new();
    };
    let base = normalize_process_basename(first);
    if !RUNTIME_WRAPPERS.contains(&base.as_str()) {
        return base;
    }

    // Skip argv[0] (the runtime itself), then inspect script/module arguments.
    let mut i = 1usize;
    while i < tokens.len() {
        let tok = tokens[i];
        // Handle `python3 -m <module>` or `uv run <tool>` or `npx -y <pkg>`.
        if tok == "-m" || tok == "run" {
            if let Some(next) = tokens.get(i + 1) {
                let candidate = normalize_process_basename(next);
                if !candidate.is_empty() && !candidate.starts_with('-') {
                    return candidate;
                }
            }
            i += 2;
            continue;
        }
        // Skip flags and env assignments (`FOO=bar`).
        if tok.starts_with('-') || tok.contains('=') {
            i += 1;
            continue;
        }
        let candidate = normalize_process_basename(tok);
        if candidate.is_empty() {
            i += 1;
            continue;
        }
        // Handle `env node /path/to/codex` by continuing if the first token is itself a runtime.
        if RUNTIME_WRAPPERS.contains(&candidate.as_str()) {
            i += 1;
            continue;
        }
        // Strip common JS/PY extensions (`cli.js` -> check parent dir if generic filename).
        let stem = candidate
            .strip_suffix(".mjs")
            .or_else(|| candidate.strip_suffix(".cjs"))
            .or_else(|| candidate.strip_suffix(".js"))
            .or_else(|| candidate.strip_suffix(".py"))
            .or_else(|| candidate.strip_suffix(".ts"))
            .unwrap_or(&candidate);
        if matches!(stem, "cli" | "index" | "main" | "bin" | "entry") {
            // Try the parent package directory name (e.g. `.../claude-code/cli.js` -> `claude-code`).
            if let Some(parent) = Path::new(tok)
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
            {
                let parent_norm = normalize_process_basename(parent);
                if !parent_norm.is_empty()
                    && !matches!(parent_norm.as_str(), "bin" | "dist" | "lib" | "src" | "build")
                {
                    return parent_norm;
                }
            }
        }
        return stem.to_string();
    }

    base
}

/// Parses `ps -eo pid=,ppid=,args=` output into `ProcessEntry` rows.
pub fn parse_ps_output(stdout: &str) -> Vec<ProcessEntry> {
    let mut out = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(pid_end) = trimmed.find(char::is_whitespace) else {
            continue;
        };
        let Ok(pid) = trimmed[..pid_end].parse::<u32>() else {
            continue;
        };
        let after_pid = trimmed[pid_end..].trim_start();
        let Some(ppid_end) = after_pid.find(char::is_whitespace) else {
            continue;
        };
        let Ok(ppid) = after_pid[..ppid_end].parse::<u32>() else {
            continue;
        };
        let rest = after_pid[ppid_end..].trim_start();
        if rest.is_empty() {
            continue;
        }
        // Fast path: typical `ps` args contain single ASCII spaces — avoid allocating a `Vec<&str>`.
        let args = if !rest.contains("  ") && !rest.bytes().any(|b| b == b'\t' || b == b'\r') {
            rest.to_string()
        } else {
            let mut normalized = String::with_capacity(rest.len());
            for (i, tok) in rest.split_whitespace().enumerate() {
                if i > 0 {
                    normalized.push(' ');
                }
                normalized.push_str(tok);
            }
            normalized
        };
        out.push(ProcessEntry { pid, ppid, args });
    }
    out
}

fn is_shell_name(name: &str) -> bool {
    INTERACTIVE_SHELLS.contains(&name)
}

fn is_ignored_helper(name: &str) -> bool {
    name.is_empty()
        || IGNORED_HELPER_PROCESSES
            .iter()
            .any(|h| name == *h || name.starts_with("gitstatusd"))
}

/// Walks the descendant process tree rooted at `root_pid` and selects the most relevant active
/// foreground process `(child_pid, effective_name)`.
///
/// Preference order:
/// 1. Deepest non-shell, non-helper descendant (e.g., `claude`, `codex`, `nvim`, `cargo`).
///    Ties break toward the highest PID (most recently spawned interactive command).
/// 2. Otherwise the deepest interactive shell (`zsh`, `bash`, `fish`, etc.) so we can still
///    resolve the terminal's working directory.
pub fn pick_active_child_process(root_pid: u32, entries: &[ProcessEntry]) -> Option<(u32, String)> {
    let mut children_by_ppid: HashMap<u32, Vec<&ProcessEntry>> = HashMap::new();
    for e in entries {
        if e.pid != e.ppid {
            children_by_ppid.entry(e.ppid).or_default().push(e);
        }
    }

    let mut stack: Vec<(u32, usize)> = vec![(root_pid, 0)];
    let mut visited: HashSet<u32> = HashSet::from([root_pid]);
    let mut best_non_shell: Option<(usize, u32, String)> = None;
    let mut best_shell: Option<(usize, u32, String)> = None;

    while let Some((pid, depth)) = stack.pop() {
        let Some(children) = children_by_ppid.get(&pid) else {
            continue;
        };
        for child in children {
            if !visited.insert(child.pid) {
                continue;
            }
            let next_depth = depth + 1;
            let name = extract_effective_process_name(&child.args);
            if !is_ignored_helper(&name) {
                if is_shell_name(&name) {
                    let better = best_shell
                        .as_ref()
                        .is_none_or(|(d, p, _)| (next_depth, child.pid) > (*d, *p));
                    if better {
                        best_shell = Some((next_depth, child.pid, name));
                    }
                } else {
                    let better = best_non_shell
                        .as_ref()
                        .is_none_or(|(d, p, _)| (next_depth, child.pid) > (*d, *p));
                    if better {
                        best_non_shell = Some((next_depth, child.pid, name));
                    }
                }
            }
            stack.push((child.pid, next_depth));
        }
    }

    best_non_shell
        .or(best_shell)
        .map(|(_, pid, name)| (pid, name))
}

/// Parses `lsof -a -p <pid> -d cwd -Fn` output and extracts the absolute CWD path.
pub fn parse_lsof_cwd_output(stdout: &str) -> Option<String> {
    for line in stdout.lines() {
        if let Some(path) = line.strip_prefix('n') {
            let trimmed = path.trim();
            if !trimmed.is_empty() && trimmed.starts_with('/') {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Formats a terminal `(cwd, process_name)` pair into a concise `(context_label, context_key)`
/// such as `("computer-hud · claude", "term:computer-hud:claude")`.
pub fn format_terminal_cwd_context(
    cwd: Option<&str>,
    process_name: Option<&str>,
) -> Option<(String, String)> {
    let folder = cwd
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .and_then(|c| {
            let trimmed = c.trim_end_matches('/');
            if trimmed.is_empty() {
                Some("/".to_string())
            } else {
                Path::new(trimmed)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
            }
        });
    let proc_clean = process_name
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| p.to_string());

    match (folder, proc_clean) {
        (Some(dir), Some(proc_name)) => {
            let label = crate::window::truncate_context_label(&format!("{dir} · {proc_name}"), 64);
            let key = format!(
                "term:{}:{}",
                crate::window::normalize_context_key_part(&dir),
                crate::window::normalize_context_key_part(&proc_name)
            );
            Some((label, key))
        }
        (Some(dir), None) => {
            let label = crate::window::truncate_context_label(&dir, 64);
            let key = format!("term:{}", crate::window::normalize_context_key_part(&dir));
            Some((label, key))
        }
        (None, Some(proc_name)) if !is_shell_name(&proc_name) => {
            let label = crate::window::truncate_context_label(&proc_name, 64);
            let key = format!(
                "term::{}",
                crate::window::normalize_context_key_part(&proc_name)
            );
            Some((label, key))
        }
        _ => None,
    }
}

/// Pure matcher that filters `candidates` to those present in `running_names` (case-insensitive,
/// preserving candidate order and deduplicating).
pub fn match_running_candidates(candidates: &[&str], running_names: &[String]) -> Vec<String> {
    let running_lower: HashSet<String> = running_names
        .iter()
        .map(|s| normalize_process_basename(s))
        .filter(|s| !s.is_empty())
        .collect();
    let mut matched = Vec::new();
    let mut seen = HashSet::new();
    for &cand in candidates {
        let norm = cand.trim().to_ascii_lowercase();
        let alias_hit = running_lower.contains(&norm)
            || (norm == "iterm2" && running_lower.contains("iterm"))
            || (norm == "wezterm" && running_lower.contains("wezterm-gui"));
        if alias_hit && seen.insert(norm) {
            matched.push(cand.to_string());
        }
    }
    matched
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn run_command_bounded(program: &str, args: &[&str], timeout_ms: u64) -> Option<String> {
    use std::io::Read;
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    const MAX_STDOUT_BYTES: u64 = 4 * 1024 * 1024;

    let mut child = std::process::Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    // Drain stdout concurrently on a helper thread BEFORE polling `try_wait()` so commands
    // producing >64 KB (e.g. `ps -eo pid=,ppid=,args=` on macOS/Linux) never fill the OS pipe
    // buffer and deadlock until timeout.
    let stdout_pipe = child.stdout.take();
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(out) = stdout_pipe {
            let _ = out.take(MAX_STDOUT_BYTES).read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = reader.join();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return None;
            }
        }
    };
    let bytes = reader.join().ok()?;
    if !status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(target_os = "macos")]
fn resolve_process_cwd(pid: u32) -> Option<String> {
    let pid_str = pid.to_string();
    let stdout = run_command_bounded("lsof", &["-a", "-p", &pid_str, "-d", "cwd", "-Fn"], 400)?;
    parse_lsof_cwd_output(&stdout)
}

#[cfg(target_os = "linux")]
fn resolve_process_cwd(pid: u32) -> Option<String> {
    std::fs::read_link(format!("/proc/{pid}/cwd"))
        .ok()
        .map(|p| p.to_string_lossy().into_owned())
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
#[allow(dead_code)]
fn resolve_process_cwd(_pid: u32) -> Option<String> {
    None
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
struct CachedTerminalProcess {
    pid: u32,
    window_title: String,
    info: Option<TerminalProcessInfo>,
    fetched_at: std::time::Instant,
}

/// Inspects the active descendant process + CWD for a focused terminal emulator (`pid`),
/// cached for 1.5s per `(pid, window_title)` so window polling stays non-blocking.
pub fn inspect_terminal_process_cached(
    pid: u32,
    window_title: &str,
) -> Option<TerminalProcessInfo> {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        use parking_lot::Mutex;
        use std::sync::OnceLock;
        use std::time::{Duration, Instant};

        if pid == 0 || pid == std::process::id() {
            return None;
        }

        static CACHE: OnceLock<Mutex<Option<CachedTerminalProcess>>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(None));
        {
            let guard = cache.lock();
            if let Some(entry) = guard.as_ref() {
                if entry.pid == pid
                    && entry.window_title == window_title
                    && entry.fetched_at.elapsed() < Duration::from_millis(1500)
                {
                    return entry.info.clone();
                }
            }
        }

        let info = run_command_bounded("ps", &["-eo", "pid=,ppid=,args="], 400)
            .map(|stdout| parse_ps_output(&stdout))
            .and_then(|entries| pick_active_child_process(pid, &entries))
            .map(|(child_pid, process_name)| {
                let cwd = resolve_process_cwd(child_pid);
                TerminalProcessInfo {
                    child_pid,
                    process_name,
                    cwd,
                }
            });

        *cache.lock() = Some(CachedTerminalProcess {
            pid,
            window_title: window_title.to_string(),
            info: info.clone(),
            fetched_at: Instant::now(),
        });
        info
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (pid, window_title);
        None
    }
}

/// Detects which known terminal emulator apps from `candidates` are currently running on the host.
pub fn detect_running_terminal_apps(candidates: &[&str]) -> Vec<String> {
    let mut running_names: Vec<String> = Vec::new();

    // 1. Include visible window app names (fast <1ms on macOS).
    let activity = crate::window::inspect_computer_activity();
    for win in activity.visible_windows {
        if !win.app_name.trim().is_empty() {
            running_names.push(win.app_name);
        }
    }

    // 2. Also include running process basenames so minimized/other-Space terminals are discovered.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if let Some(stdout) = run_command_bounded("ps", &["-eo", "comm="], 400) {
        for line in stdout.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                running_names.push(trimmed.to_string());
            }
        }
    }

    match_running_candidates(candidates, &running_names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_effective_process_name_unwraps_node_and_python_cli_agents() {
        assert_eq!(
            extract_effective_process_name("node /opt/homebrew/bin/claude --resume"),
            "claude"
        );
        assert_eq!(
            extract_effective_process_name("node /usr/local/lib/node_modules/@openai/codex/bin/codex.js"),
            "codex"
        );
        assert_eq!(
            extract_effective_process_name("node /Users/dev/.npm/claude-code/cli.js --model opus"),
            "claude-code"
        );
        assert_eq!(
            extract_effective_process_name("python3 -m aider --watch"),
            "aider"
        );
        assert_eq!(extract_effective_process_name("-zsh"), "zsh");
        assert_eq!(
            extract_effective_process_name("/opt/homebrew/bin/nvim src/main.rs"),
            "nvim"
        );
    }

    #[test]
    fn pick_active_child_process_prefers_deepest_agent_over_shell_and_ignores_helpers() {
        let sample = "\
  100    1 /Applications/Ghostty.app/Contents/MacOS/ghostty
  101  100 login -fp dev
  102  101 -zsh
  103  102 gitstatusd-darwin-arm64
  104  102 node /opt/homebrew/bin/claude --continue
";
        let entries = parse_ps_output(sample);
        assert_eq!(
            pick_active_child_process(100, &entries),
            Some((104, "claude".to_string()))
        );

        // When only shell + gitstatusd are running, fall back to the interactive shell.
        let shell_only = "\
  200    1 ghostty
  201  200 -zsh
  202  201 gitstatusd-darwin-arm64
";
        let entries_shell = parse_ps_output(shell_only);
        assert_eq!(
            pick_active_child_process(200, &entries_shell),
            Some((201, "zsh".to_string()))
        );
    }

    #[test]
    fn parse_lsof_cwd_and_format_terminal_context_behave_cleanly() {
        let lsof = "p104\nfcwd\nn/Users/dev/mycode/computer-hud\n";
        let cwd = parse_lsof_cwd_output(lsof);
        assert_eq!(cwd.as_deref(), Some("/Users/dev/mycode/computer-hud"));

        let (label, key) =
            format_terminal_cwd_context(cwd.as_deref(), Some("claude")).unwrap();
        assert_eq!(label, "computer-hud · claude");
        assert_eq!(key, "term:computer-hud:claude");

        let (shell_label, shell_key) =
            format_terminal_cwd_context(cwd.as_deref(), Some("zsh")).unwrap();
        assert_eq!(shell_label, "computer-hud · zsh");
        assert_eq!(shell_key, "term:computer-hud:zsh");
    }

    #[test]
    fn match_running_candidates_filters_to_live_terminals_and_handles_aliases() {
        let running = vec![
            "/Applications/Ghostty.app/Contents/MacOS/ghostty".to_string(),
            "/Applications/iTerm.app/Contents/MacOS/iTerm".to_string(),
            "/Applications/WezTerm.app/Contents/MacOS/wezterm-gui".to_string(),
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome".to_string(),
        ];
        let matched = match_running_candidates(KNOWN_TERMINAL_APPS, &running);
        assert_eq!(matched, vec!["Ghostty", "iTerm2", "WezTerm"]);
    }

    #[test]
    fn is_known_terminal_app_matches_terminals_and_rejects_other_apps() {
        assert!(is_known_terminal_app("Ghostty", Some("com.mitchellh.ghostty")));
        assert!(is_known_terminal_app("Terminal", None));
        assert!(is_known_terminal_app("Warp", None));
        assert!(!is_known_terminal_app("Google Chrome", Some("com.google.Chrome")));
        assert!(!is_known_terminal_app("Slack", Some("com.tinyspeck.slackmacgap")));
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn run_command_bounded_drains_large_stdout_without_pipe_buffer_deadlock() {
        // Emit ~160 KB (exceeds the 64 KB OS pipe buffer) and ensure it completes cleanly
        // without blocking until timeout.
        let out = run_command_bounded(
            "/bin/sh",
            &["-c", "yes 0123456789abcdef0123456789abcdef | head -n 5000"],
            2000,
        )
        .expect("large stdout command must not deadlock on pipe buffer");
        assert!(out.len() > 128 * 1024);
    }
}
