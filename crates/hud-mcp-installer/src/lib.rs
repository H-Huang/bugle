use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use shared_types::brand;
use std::path::{Path, PathBuf};

fn all_mcp_server_keys() -> Vec<&'static str> {
    let mut keys = vec![brand::MCP_SERVER_NAME];
    for slug in brand::all_known_slugs() {
        if !keys.iter().any(|k| k.eq_ignore_ascii_case(slug)) {
            keys.push(slug);
        }
    }
    keys
}

fn rule_marker_start_for(key: &str) -> String {
    format!("<!-- {key}-mcp:start -->")
}

fn rule_marker_end_for(key: &str) -> String {
    format!("<!-- {key}-mcp:end -->")
}

fn toml_marker_start_for(key: &str) -> String {
    format!("# >>> {key}-mcp >>>")
}

fn toml_marker_end_for(key: &str) -> String {
    format!("# <<< {key}-mcp <<<")
}

fn core_auto_context_rule_body() -> String {
    let srv = brand::MCP_SERVER_NAME;
    format!(
        "You have access to the `{srv}` MCP server, which observes the user's live desktop windows across all displays, recent app/browser transitions, and diarized voice/call transcripts (always respecting Privacy Guard).\n\
Whenever the user refers to what they are currently seeing, watching, reading, or hearing (\"this page\", \"the landing page\", \"this video\", \"this bug\", \"look at this\", \"what I was just looking at\", \"my call\", or a `[HUD Context | ...]` pointer) — OR names an app, channel, ticket, or document that may already be open on desktop (especially when a direct service connector like Slack is disconnected or unavailable) — proactively call `{srv}` MCP tools before asking them to connect a service or paste context:\n\
- `list_visible_windows` — list all non-redacted visible windows across all displays (pass `query` for a named channel/app/doc such as `project-prs` even if the user didn't say it's on screen, then `capture_screen` on a matching window and report what is visibly open, including whether thread replies are expanded).\n\
- `capture_screen` — take a fresh screenshot right now; pass optional `windowId`, `appName`, or `title` to capture a specific non-focused window without switching focus, or omit them for the active window. Pass `includeAxText: true` to also extract full scrolled Accessibility/DOM text (including below-the-fold page content), or combine with `includeImage: false` for fast text-only reads.\n\
- `get_current_context` — active app, title, URL, extracted Accessibility/OCR text, recent transcripts, and latest screenshot path.\n\
- `get_recent_moments` — inspect the last 0–180s of clicks, tab/app switches, and newly-appeared UI text (toasts, modals, error banners); pass `contactSheet: true` for a numbered grid JPEG.\n\
- `get_timeline` — chronological recent app/tab switches and spoken turns (pass `includeVoiceEvents: true` to interleave voice/Auto-next events).\n\
- `search_memory` — full-text search across past screens and diarized transcripts.\n\
- `get_transcript_window` — recent spoken/meeting quotes.\n\
- `list_attention_items` / `list_hud_cards` — inspect queued attention items (pass `includeHistory: true` for recent jumps/resolutions) and active HUD cards.\n\
- `get_runtime_status` / `get_recent_voice_events` / `inspect_voice_bundle` / `get_recent_runtime_logs` — read-only diagnostics for voice, Smart Turn, Auto-next, and HUD behavior."
    )
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct McpClientStatus {
    pub id: String,
    pub name: String,
    pub config_path: String,
    pub detected: bool,
    pub configured: bool,
    pub needs_update: bool,
    pub rule_path: Option<String>,
    pub rule_installed: bool,
    #[serde(default)]
    pub rule_needs_update: bool,
    pub binary_path: String,
    pub binary_available: bool,
    pub restart_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpInstallResult {
    pub client: McpClientStatus,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfigFormat {
    /// Standard `{ "mcpServers": { "bugle": { "command": "...", "env": { "BUGLE_PORT": "..." } } } }`
    JsonMcpServers,
    /// VS Code `{ "servers": { "bugle": { "type": "stdio", "command": "...", "env": { "BUGLE_PORT": "..." } } } }`
    JsonVsCodeServers,
    /// Zed `{ "context_servers": { "bugle": { "command": "...", "args": [], "env": { "BUGLE_PORT": "..." } } } }`
    JsonZedContextServers,
    /// OpenCode `{ "mcp": { "bugle": { "type": "local", "command": ["..."], "environment": { "BUGLE_PORT": "..." }, "enabled": true } } }`
    JsonOpenCodeMcp,
    /// Codex TOML `[mcp_servers.bugle]`
    CodexToml,
}

impl ConfigFormat {
    fn json_servers_key(self) -> Option<&'static str> {
        match self {
            Self::JsonMcpServers => Some("mcpServers"),
            Self::JsonVsCodeServers => Some("servers"),
            Self::JsonZedContextServers => Some("context_servers"),
            Self::JsonOpenCodeMcp => Some("mcp"),
            Self::CodexToml => None,
        }
    }

    fn json_env_key(self) -> &'static str {
        match self {
            Self::JsonOpenCodeMcp => "environment",
            _ => "env",
        }
    }

    fn build_json_entry(self, binary_path: &str, port: u16) -> Value {
        let port_str = port.to_string();
        match self {
            Self::JsonMcpServers => json!({
                "command": binary_path,
                "env": {
                    "BUGLE_PORT": port_str
                }
            }),
            Self::JsonVsCodeServers => json!({
                "type": "stdio",
                "command": binary_path,
                "env": {
                    "BUGLE_PORT": port_str
                }
            }),
            Self::JsonZedContextServers => json!({
                "command": binary_path,
                "args": [],
                "env": {
                    "BUGLE_PORT": port_str
                }
            }),
            Self::JsonOpenCodeMcp => json!({
                "type": "local",
                "command": [binary_path],
                "environment": {
                    "BUGLE_PORT": port_str
                },
                "enabled": true
            }),
            Self::CodexToml => Value::Null,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RuleKind {
    AntigravitySkillFile,
    CursorMdcFile,
    FencedMarkdownBlock,
}

struct ClientSpec {
    id: &'static str,
    name: &'static str,
    config_path: PathBuf,
    config_format: ConfigFormat,
    detect_dir: PathBuf,
    rule_spec: Option<(PathBuf, RuleKind)>,
    restart_hint: &'static str,
}

fn mcp_binary_name() -> String {
    brand::mcp_binary_filename()
}

/// Resolves the best path to the stdio MCP proxy binary and whether it exists on disk.
pub fn resolve_mcp_binary_path() -> (String, bool) {
    let bin_name = mcp_binary_name();
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(&bin_name));
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join(&bin_name));
                if let Some(target_root) = parent.parent() {
                    candidates.push(target_root.join("debug").join(&bin_name));
                    candidates.push(target_root.join("release").join(&bin_name));
                }
            }
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            candidates.push(dir.join(&bin_name));
        }
    }

    for candidate in candidates {
        if candidate.is_file() {
            return (candidate.to_string_lossy().into_owned(), true);
        }
    }

    (bin_name, false)
}

fn known_clients() -> Vec<ClientSpec> {
    let Some(home) = dirs::home_dir() else {
        return Vec::new();
    };

    let claude_desktop_dir = if cfg!(target_os = "macos") {
        home.join("Library")
            .join("Application Support")
            .join("Claude")
    } else if cfg!(target_os = "windows") {
        dirs::config_dir()
            .unwrap_or_else(|| home.join("AppData").join("Roaming"))
            .join("Claude")
    } else {
        dirs::config_dir()
            .unwrap_or_else(|| home.join(".config"))
            .join("Claude")
    };

    let vscode_user_dir = if cfg!(target_os = "macos") {
        home.join("Library")
            .join("Application Support")
            .join("Code")
            .join("User")
    } else if cfg!(target_os = "windows") {
        dirs::config_dir()
            .unwrap_or_else(|| home.join("AppData").join("Roaming"))
            .join("Code")
            .join("User")
    } else {
        dirs::config_dir()
            .unwrap_or_else(|| home.join(".config"))
            .join("Code")
            .join("User")
    };

    let xdg_config_dir = if cfg!(target_os = "windows") {
        dirs::config_dir().unwrap_or_else(|| home.join(".config"))
    } else {
        home.join(".config")
    };
    let zed_dir = xdg_config_dir.join("zed");
    let opencode_dir = xdg_config_dir.join("opencode");
    let windsurf_dir = home.join(".codeium").join("windsurf");

    vec![
        ClientSpec {
            id: "antigravity",
            name: "Antigravity",
            config_path: home
                .join(".gemini")
                .join("config")
                .join("mcp_config.json"),
            config_format: ConfigFormat::JsonMcpServers,
            detect_dir: home.join(".gemini").join("config"),
            rule_spec: Some((
                home.join(".gemini")
                    .join("config")
                    .join("skills")
                    .join(brand::APP_SLUG)
                    .join("SKILL.md"),
                RuleKind::AntigravitySkillFile,
            )),
            restart_hint: "Antigravity hot-reloads MCP automatically; start a new chat to pick up skill changes.",
        },
        ClientSpec {
            id: "claude-code",
            name: "Claude Code",
            config_path: home.join(".claude.json"),
            config_format: ConfigFormat::JsonMcpServers,
            detect_dir: home.join(".claude"),
            rule_spec: Some((
                home.join(".claude").join("CLAUDE.md"),
                RuleKind::FencedMarkdownBlock,
            )),
            restart_hint: "Start a new Claude Code session (or run /mcp) to activate.",
        },
        ClientSpec {
            id: "codex",
            name: "Codex",
            config_path: home.join(".codex").join("config.toml"),
            config_format: ConfigFormat::CodexToml,
            detect_dir: home.join(".codex"),
            rule_spec: Some((
                home.join(".codex").join("AGENTS.md"),
                RuleKind::FencedMarkdownBlock,
            )),
            restart_hint: "Start a new Codex session to activate.",
        },
        ClientSpec {
            id: "cursor",
            name: "Cursor",
            config_path: home.join(".cursor").join("mcp.json"),
            config_format: ConfigFormat::JsonMcpServers,
            detect_dir: home.join(".cursor"),
            rule_spec: Some((
                home.join(".cursor")
                    .join("rules")
                    .join(format!("{}.mdc", brand::APP_SLUG)),
                RuleKind::CursorMdcFile,
            )),
            restart_hint: "Reload MCP servers in Cursor Settings → MCP to activate.",
        },
        ClientSpec {
            id: "claude-desktop",
            name: "Claude Desktop",
            config_path: claude_desktop_dir.join("claude_desktop_config.json"),
            config_format: ConfigFormat::JsonMcpServers,
            detect_dir: claude_desktop_dir,
            rule_spec: None,
            restart_hint: "Restart Claude Desktop to activate.",
        },
        ClientSpec {
            id: "vscode",
            name: "VS Code",
            config_path: vscode_user_dir.join("mcp.json"),
            config_format: ConfigFormat::JsonVsCodeServers,
            detect_dir: vscode_user_dir,
            rule_spec: None,
            restart_hint: "Reload VS Code (or click Start in MCP: List Servers) to activate.",
        },
        ClientSpec {
            id: "windsurf",
            name: "Windsurf",
            config_path: windsurf_dir.join("mcp_config.json"),
            config_format: ConfigFormat::JsonMcpServers,
            detect_dir: windsurf_dir.clone(),
            rule_spec: Some((
                windsurf_dir.join("memories").join("global_rules.md"),
                RuleKind::FencedMarkdownBlock,
            )),
            restart_hint: "Refresh MCP servers in Windsurf Settings → Cascade → MCP to activate.",
        },
        ClientSpec {
            id: "zed",
            name: "Zed",
            config_path: zed_dir.join("settings.json"),
            config_format: ConfigFormat::JsonZedContextServers,
            detect_dir: zed_dir,
            rule_spec: None,
            restart_hint: "Zed hot-reloads context_servers automatically; open Agent Panel to use.",
        },
        ClientSpec {
            id: "opencode",
            name: "OpenCode",
            config_path: opencode_dir.join("opencode.json"),
            config_format: ConfigFormat::JsonOpenCodeMcp,
            detect_dir: opencode_dir.clone(),
            rule_spec: Some((
                opencode_dir.join("AGENTS.md"),
                RuleKind::FencedMarkdownBlock,
            )),
            restart_hint: "Start a new OpenCode session to activate.",
        },
    ]
}

fn resolve_write_target_preserving_symlinks(target_path: &Path) -> Result<PathBuf, String> {
    let mut current = target_path.to_path_buf();
    for _ in 0..40 {
        let Ok(meta) = std::fs::symlink_metadata(&current) else {
            return Ok(current);
        };
        if !meta.file_type().is_symlink() {
            return Ok(current);
        }
        let link = std::fs::read_link(&current)
            .map_err(|e| format!("Failed to read symlink {}: {e}", current.display()))?;
        current = if link.is_absolute() {
            link
        } else {
            current.parent().unwrap_or_else(|| Path::new(".")).join(link)
        };
    }
    Err(format!(
        "Too many symlink levels while resolving {}",
        target_path.display()
    ))
}

fn atomic_write_file(
    target_path: &Path,
    contents: &[u8],
    existing_perms: Option<std::fs::Permissions>,
) -> Result<(), String> {
    let effective_target = resolve_write_target_preserving_symlinks(target_path)?;
    let target_path = effective_target.as_path();

    if let Some(parent) = target_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
    }

    let tmp_name = format!(
        ".{}.{}.tmp.{}.{}",
        target_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("cfg"),
        brand::APP_SLUG,
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    );
    let tmp_path = target_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(tmp_name);

    let write_res: std::io::Result<()> = (|| {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
            let target_mode = existing_perms
                .as_ref()
                .map(|p| p.mode() & 0o777)
                .unwrap_or(0o600);
            opts.mode(target_mode);
        }
        #[cfg(not(unix))]
        let _ = existing_perms;

        let mut file = opts.open(&tmp_path)?;
        file.write_all(contents)?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "Failed to write temp file {}: {e}",
            tmp_path.display()
        ));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = existing_perms.unwrap_or_else(|| std::fs::Permissions::from_mode(0o600));
        if let Err(e) = std::fs::set_permissions(&tmp_path, perms) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!(
                "Failed to set permissions on temp file {}: {e}",
                tmp_path.display()
            ));
        }
    }

    std::fs::rename(&tmp_path, target_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("Failed to atomically replace {}: {e}", target_path.display())
    })
}

fn inspect_client_spec(
    spec: &ClientSpec,
    port: u16,
    binary_path: &str,
    binary_available: bool,
) -> McpClientStatus {
    let detected = spec.config_path.is_file() || spec.detect_dir.is_dir();
    let (configured, config_needs_update) = match spec.config_format {
        ConfigFormat::CodexToml => {
            inspect_existing_codex_toml_entry(&spec.config_path, port, binary_path, binary_available)
        }
        json_format => inspect_existing_json_entry(
            &spec.config_path,
            json_format,
            port,
            binary_path,
            binary_available,
        ),
    };

    let (rule_path, rule_installed, rule_needs_update) = match spec.rule_spec.as_ref() {
        Some((path, kind)) => {
            let (installed, stale) = inspect_rule_status(path, *kind);
            (
                Some(path.to_string_lossy().into_owned()),
                installed,
                stale,
            )
        }
        None => (None, false, false),
    };

    McpClientStatus {
        id: spec.id.to_string(),
        name: spec.name.to_string(),
        config_path: spec.config_path.to_string_lossy().into_owned(),
        detected,
        configured,
        needs_update: config_needs_update || rule_needs_update,
        rule_path,
        rule_installed,
        rule_needs_update,
        binary_path: binary_path.to_string(),
        binary_available,
        restart_hint: spec.restart_hint.to_string(),
    }
}

fn extract_json_entry_command(entry: &Map<String, Value>) -> &str {
    if let Some(s) = entry.get("command").and_then(Value::as_str) {
        return s.trim();
    }
    // OpenCode uses `"command": ["/path/to/bugle-mcp", ...]`
    if let Some(first) = entry
        .get("command")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(Value::as_str)
    {
        return first.trim();
    }
    // Older Zed schema nested `{ "command": { "path": "..." } }`
    if let Some(path_str) = entry
        .get("command")
        .and_then(Value::as_object)
        .and_then(|obj| obj.get("path"))
        .and_then(Value::as_str)
    {
        return path_str.trim();
    }
    ""
}

fn inspect_existing_json_entry(
    config_path: &Path,
    format: ConfigFormat,
    port: u16,
    expected_binary_path: &str,
    binary_available: bool,
) -> (bool, bool) {
    let Some(servers_key) = format.json_servers_key() else {
        return (false, false);
    };
    let Ok(raw) = std::fs::read_to_string(config_path) else {
        return (false, false);
    };
    let Ok(parsed) = serde_json::from_str::<Value>(&raw) else {
        return (false, false);
    };
    let Some(servers) = parsed.get(servers_key).and_then(Value::as_object) else {
        return (false, false);
    };
    let has_legacy = brand::LEGACY_SLUGS.iter().any(|slug| {
        servers
            .get(*slug)
            .and_then(Value::as_object)
            .is_some_and(|e| {
                let c = extract_json_entry_command(e);
                let u = e
                    .get("url")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                !c.is_empty() || !u.is_empty()
            })
    });
    let Some(entry) = servers
        .get(brand::MCP_SERVER_NAME)
        .and_then(Value::as_object)
    else {
        return if has_legacy {
            (true, true)
        } else {
            (false, false)
        };
    };

    let cmd = extract_json_entry_command(entry);
    let url = entry
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if cmd.is_empty() && url.is_empty() {
        return if has_legacy {
            (true, true)
        } else {
            (false, false)
        };
    }

    let expected_port = port.to_string();
    let env_key = format.json_env_key();
    let configured_port = entry
        .get(env_key)
        .or_else(|| entry.get("env"))
        .and_then(Value::as_object)
        .and_then(|e| e.get("BUGLE_PORT").or_else(|| e.get("COMPUTER_HUD_PORT")))
        .and_then(Value::as_str)
        .unwrap_or("");

    let port_mismatch = !cmd.is_empty() && configured_port != expected_port;
    let cmd_missing_on_disk = !cmd.is_empty()
        && binary_available
        && cmd != expected_binary_path
        && !Path::new(cmd).is_file();

    (true, port_mismatch || cmd_missing_on_disk || has_legacy)
}

#[cfg(test)]
fn inspect_existing_json_mcp_entry(
    config_path: &Path,
    port: u16,
    expected_binary_path: &str,
    binary_available: bool,
) -> (bool, bool) {
    inspect_existing_json_entry(
        config_path,
        ConfigFormat::JsonMcpServers,
        port,
        expected_binary_path,
        binary_available,
    )
}

/// Strips a trailing `# ...` TOML comment while respecting single/double quoted strings
/// and backslash escapes inside double-quoted strings.
fn strip_toml_inline_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return line[..idx].trim_end(),
                _ => {}
            }
        }
    }
    line.trim_end()
}

fn strip_fenced_marker_pair(raw: &str, start_marker: &str, end_marker: &str) -> String {
    let mut cleaned = raw.to_string();
    while let Some(start) = cleaned.find(start_marker) {
        let search_from = start + start_marker.len();
        let Some(rel_end) = cleaned[search_from..].find(end_marker) else {
            break;
        };
        let end_start = search_from + rel_end;
        // If an orphaned start marker appeared earlier in the file, match the innermost
        // start marker preceding `end_marker` so user content in between is never deleted.
        let inner_start = match cleaned[search_from..end_start].rfind(start_marker) {
            Some(rel_inner) => search_from + rel_inner,
            None => start,
        };
        let after_end = end_start + end_marker.len();
        let before = cleaned[..inner_start].trim_end_matches(['\r', '\n']);
        let after = cleaned[after_end..].trim_start_matches(['\r', '\n']);
        cleaned = match (before.is_empty(), after.is_empty()) {
            (true, true) => String::new(),
            (true, false) => format!("{after}\n"),
            (false, true) => format!("{before}\n"),
            (false, false) => format!("{before}\n\n{after}\n"),
        };
    }
    cleaned
}

fn is_toml_table_header_line(code: &str, bracket_depth: i32) -> bool {
    if bracket_depth != 0 || !code.starts_with('[') || !code.ends_with(']') {
        return false;
    }
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for ch in code.chars() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        match ch {
            '"' => in_double = true,
            '\'' => in_single = true,
            '=' | ',' => return false,
            _ => {}
        }
    }
    !in_single && !in_double
}

fn update_toml_array_depth(code: &str, depth: &mut i32) {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for ch in code.chars() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        match ch {
            '"' => in_double = true,
            '\'' => in_single = true,
            '[' => *depth += 1,
            ']' => *depth = (*depth - 1).max(0),
            _ => {}
        }
    }
}

fn parse_toml_string_value(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        let inner = &trimmed[1..trimmed.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('\\') => out.push('\\'),
                    Some('"') => out.push('"'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(ch);
            }
        }
        out
    } else if trimmed.len() >= 2 && trimmed.starts_with('\'') && trimmed.ends_with('\'') {
        trimmed[1..trimmed.len() - 1].to_string()
    } else {
        trimmed.to_string()
    }
}

fn strip_codex_computer_hud_sections(raw: &str) -> String {
    let keys = all_mcp_server_keys();
    // 1. Strip fenced block(s) for current and legacy MCP keys if present
    let mut cleaned = raw.to_string();
    for key in &keys {
        let start_marker = toml_marker_start_for(key);
        let end_marker = toml_marker_end_for(key);
        cleaned = strip_fenced_marker_pair(&cleaned, &start_marker, &end_marker);
    }

    // 2. Also strip any unfenced `[mcp_servers.<key>]` / `[mcp_servers.<key>.env]` tables
    let mut out_lines: Vec<&str> = Vec::new();
    let mut skipping = false;
    let mut array_depth = 0i32;
    for line in cleaned.lines() {
        let code = strip_toml_inline_comment(line).trim();
        if is_toml_table_header_line(code, array_depth) {
            let header = code.trim_matches(|c| c == '[' || c == ']').trim();
            skipping = keys.iter().any(|key| {
                header == format!("mcp_servers.{key}")
                    || header == format!("mcp_servers.\"{key}\"")
                    || header.starts_with(&format!("mcp_servers.{key}."))
                    || header.starts_with(&format!("mcp_servers.\"{key}\"."))
            });
        } else {
            update_toml_array_depth(code, &mut array_depth);
        }
        if !skipping {
            out_lines.push(line);
        }
    }

    let joined = out_lines.join("\n");
    let trimmed = joined.trim_end();
    if trimmed.is_empty() {
        String::new()
    } else {
        format!("{trimmed}\n")
    }
}

fn inspect_existing_codex_toml_entry(
    config_path: &Path,
    port: u16,
    expected_binary_path: &str,
    binary_available: bool,
) -> (bool, bool) {
    let Ok(raw) = std::fs::read_to_string(config_path) else {
        return (false, false);
    };

    let srv = brand::MCP_SERVER_NAME;
    let main_bare = format!("mcp_servers.{srv}");
    let main_quoted = format!("mcp_servers.\"{srv}\"");
    let env_bare = format!("mcp_servers.{srv}.env");
    let env_quoted = format!("mcp_servers.\"{srv}\".env");

    let mut in_main = false;
    let mut in_env = false;
    let mut in_legacy_main = false;
    let mut found_section = false;
    let mut found_legacy_section = false;
    let mut cmd = String::new();
    let mut legacy_cmd = String::new();
    let mut configured_port = String::new();
    let mut array_depth = 0i32;

    for line in raw.lines() {
        let code = strip_toml_inline_comment(line).trim();
        if code.is_empty() {
            continue;
        }
        if is_toml_table_header_line(code, array_depth) {
            let header = code.trim_matches(|c| c == '[' || c == ']').trim();
            in_main = header == main_bare || header == main_quoted;
            in_env = header == env_bare || header == env_quoted;
            in_legacy_main = brand::LEGACY_SLUGS.iter().any(|slug| {
                header == format!("mcp_servers.{slug}")
                    || header == format!("mcp_servers.\"{slug}\"")
            });
            if in_main {
                found_section = true;
            }
            if in_legacy_main {
                found_legacy_section = true;
            }
            continue;
        }
        if array_depth == 0 {
            if let Some((k, v)) = code.split_once('=') {
                let key = k.trim();
                let val = parse_toml_string_value(v);
                if in_main && key == "command" {
                    cmd = val;
                } else if in_legacy_main && key == "command" {
                    legacy_cmd = val;
                } else if in_env && (key == "BUGLE_PORT" || key == "COMPUTER_HUD_PORT") {
                    configured_port = val;
                }
            }
        }
        update_toml_array_depth(code, &mut array_depth);
    }

    let has_legacy = found_legacy_section && !legacy_cmd.is_empty();
    if !found_section || cmd.is_empty() {
        return if has_legacy {
            (true, true)
        } else {
            (false, false)
        };
    }

    let expected_port = port.to_string();
    let port_mismatch = configured_port != expected_port;
    let cmd_missing = binary_available
        && cmd != expected_binary_path
        && !Path::new(&cmd).is_file();
    (true, port_mismatch || cmd_missing || has_legacy)
}

fn toml_escape_string(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Atomically merges `[mcp_servers.bugle]` into Codex's `config.toml`.
pub fn upsert_codex_toml_mcp_entry(
    config_path: &Path,
    binary_path: &str,
    port: u16,
) -> Result<(), String> {
    let existing_perms = std::fs::metadata(config_path).ok().map(|m| m.permissions());
    let existing = if config_path.is_file() {
        std::fs::read_to_string(config_path)
            .map_err(|e| format!("Failed to read {}: {e}", config_path.display()))?
    } else {
        String::new()
    };

    let base = strip_codex_computer_hud_sections(&existing);
    let srv = brand::MCP_SERVER_NAME;
    let start_marker = toml_marker_start_for(srv);
    let end_marker = toml_marker_end_for(srv);
    let block = format!(
        "{start_marker}\n[mcp_servers.{srv}]\ncommand = \"{}\"\n\n[mcp_servers.{srv}.env]\nBUGLE_PORT = \"{port}\"\n{end_marker}\n",
        toml_escape_string(binary_path)
    );
    let next = if base.trim().is_empty() {
        block
    } else {
        format!("{}\n{block}", base.trim_end_matches('\n'))
    };

    atomic_write_file(config_path, next.as_bytes(), existing_perms)
}

/// Atomically removes ONLY `[mcp_servers.computer-hud]` from Codex's `config.toml`.
pub fn remove_codex_toml_mcp_entry(config_path: &Path) -> Result<(), String> {
    if !config_path.is_file() {
        return Ok(());
    }
    let existing_perms = std::fs::metadata(config_path).ok().map(|m| m.permissions());
    let existing = std::fs::read_to_string(config_path)
        .map_err(|e| format!("Failed to read {}: {e}", config_path.display()))?;
    let next = strip_codex_computer_hud_sections(&existing);
    if next == existing {
        return Ok(());
    }
    atomic_write_file(config_path, next.as_bytes(), existing_perms)
}

/// Atomically merges the Bugle MCP server entry into a client's JSON config file using the
/// client's native schema (`mcpServers`, `servers`, `context_servers`, or `mcp`) while
/// preserving every other key, server entry, and Unix file permission mode.
fn upsert_json_mcp_entry_in_file(
    config_path: &Path,
    format: ConfigFormat,
    binary_path: &str,
    port: u16,
) -> Result<(), String> {
    let servers_key = format
        .json_servers_key()
        .ok_or_else(|| "Cannot write non-JSON MCP format as JSON".to_string())?;
    let existing_perms = std::fs::metadata(config_path).ok().map(|m| m.permissions());

    let mut root: Value = if config_path.is_file() {
        let raw = std::fs::read_to_string(config_path)
            .map_err(|e| format!("Failed to read {}: {e}", config_path.display()))?;
        if raw.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str::<Value>(&raw).map_err(|e| {
                format!(
                    "Existing config {} is not valid JSON (left untouched): {e}",
                    config_path.display()
                )
            })?
        }
    } else {
        json!({})
    };

    let root_obj = root.as_object_mut().ok_or_else(|| {
        format!(
            "Existing config {} root must be a JSON object (left untouched)",
            config_path.display()
        )
    })?;

    if !root_obj.contains_key(servers_key) {
        root_obj.insert(servers_key.to_string(), Value::Object(Map::new()));
    }
    let servers_obj = root_obj
        .get_mut(servers_key)
        .and_then(Value::as_object_mut)
        .ok_or_else(|| {
            format!(
                "Existing config {} has a non-object `{servers_key}` field (left untouched)",
                config_path.display()
            )
        })?;

    for key in all_mcp_server_keys() {
        if key != brand::MCP_SERVER_NAME {
            servers_obj.remove(key);
        }
    }
    servers_obj.insert(
        brand::MCP_SERVER_NAME.to_string(),
        format.build_json_entry(binary_path, port),
    );

    let serialized = serde_json::to_string_pretty(&root)
        .map_err(|e| format!("Failed to serialize MCP config JSON: {e}"))?
        + "\n";

    atomic_write_file(config_path, serialized.as_bytes(), existing_perms)
}

/// Atomically merges `mcpServers["bugle"]` into a client's JSON config file while
/// preserving every other key, server entry, and Unix file permission mode.
pub fn upsert_mcp_entry_in_file(
    config_path: &Path,
    binary_path: &str,
    port: u16,
) -> Result<(), String> {
    upsert_json_mcp_entry_in_file(config_path, ConfigFormat::JsonMcpServers, binary_path, port)
}

fn remove_json_mcp_entry_from_file(config_path: &Path, format: ConfigFormat) -> Result<(), String> {
    let Some(servers_key) = format.json_servers_key() else {
        return Ok(());
    };
    if !config_path.is_file() {
        return Ok(());
    }
    let existing_perms = std::fs::metadata(config_path).ok().map(|m| m.permissions());
    let raw = std::fs::read_to_string(config_path)
        .map_err(|e| format!("Failed to read {}: {e}", config_path.display()))?;
    if raw.trim().is_empty() {
        return Ok(());
    }
    let mut root = serde_json::from_str::<Value>(&raw).map_err(|e| {
        format!(
            "Existing config {} is not valid JSON (left untouched): {e}",
            config_path.display()
        )
    })?;
    let Some(servers_obj) = root
        .as_object_mut()
        .and_then(|o| o.get_mut(servers_key))
        .and_then(Value::as_object_mut)
    else {
        return Ok(());
    };
    let mut removed_any = false;
    for key in all_mcp_server_keys() {
        if servers_obj.remove(key).is_some() {
            removed_any = true;
        }
    }
    if !removed_any {
        return Ok(());
    }

    let serialized = serde_json::to_string_pretty(&root)
        .map_err(|e| format!("Failed to serialize MCP config JSON: {e}"))?
        + "\n";
    atomic_write_file(config_path, serialized.as_bytes(), existing_perms)
}

/// Atomically removes ONLY `mcpServers["bugle"]` from a client's JSON config file.
pub fn remove_mcp_entry_from_file(config_path: &Path) -> Result<(), String> {
    remove_json_mcp_entry_from_file(config_path, ConfigFormat::JsonMcpServers)
}

fn render_rule_payload(kind: RuleKind) -> String {
    let body = core_auto_context_rule_body();
    let app = brand::APP_NAME;
    let srv = brand::MCP_SERVER_NAME;
    match kind {
        RuleKind::AntigravitySkillFile => format!(
            "---\nname: {srv}\ndescription: >-\n  Observe the user's live desktop windows across all displays, take fresh\n  non-focus-stealing screenshots, inspect recent app/tab timelines, and search\n  diarized voice or meeting transcripts via the {srv} MCP server. Use\n  proactively whenever the user refers to what they are seeing, watching,\n  reading, or hearing (\"this page\", \"this bug\", \"look at this\", \"my screen\",\n  \"what I was just looking at\", \"my call\") or includes a [HUD Context | ...]\n  trailer.\n---\n\n# {app} Live Screen & Audio Context\n\n{body}\n"
        ),
        RuleKind::CursorMdcFile => format!(
            "---\ndescription: Pull live screen, recent window, and audio context from {app} MCP\nalwaysApply: true\n---\n\n{body}\n"
        ),
        RuleKind::FencedMarkdownBlock => {
            let start_marker = rule_marker_start_for(srv);
            let end_marker = rule_marker_end_for(srv);
            format!("{start_marker}\n## {app} Live Context (MCP)\n\n{body}\n{end_marker}\n")
        }
    }
}

fn legacy_antigravity_rule_paths(skill_path: &Path) -> Vec<PathBuf> {
    // `~/.gemini/config/skills/<slug>/SKILL.md` -> legacy `~/.gemini/config/rules/<slug>.md`
    // and legacy `~/.gemini/config/skills/<legacy_slug>/SKILL.md`.
    let Some(config_dir) = skill_path.parent().and_then(Path::parent).and_then(Path::parent) else {
        return Vec::new();
    };
    let mut paths = Vec::new();
    for slug in brand::all_known_slugs() {
        paths.push(config_dir.join("rules").join(format!("{slug}.md")));
        if !slug.eq_ignore_ascii_case(brand::APP_SLUG) {
            paths.push(config_dir.join("skills").join(slug).join("SKILL.md"));
        }
    }
    paths
}

fn legacy_cursor_rule_paths(rule_path: &Path) -> Vec<PathBuf> {
    let Some(rules_dir) = rule_path.parent() else {
        return Vec::new();
    };
    brand::LEGACY_SLUGS
        .iter()
        .filter(|slug| !slug.eq_ignore_ascii_case(brand::APP_SLUG))
        .map(|slug| rules_dir.join(format!("{slug}.mdc")))
        .collect()
}

fn normalize_rule_text(text: &str) -> String {
    text.replace("\r\n", "\n").trim().to_string()
}

/// Returns `(rule_installed, rule_needs_update)` for the given rule path & format.
fn inspect_rule_status(rule_path: &Path, kind: RuleKind) -> (bool, bool) {
    let expected = normalize_rule_text(&render_rule_payload(kind));
    match kind {
        RuleKind::AntigravitySkillFile | RuleKind::CursorMdcFile => {
            let Ok(raw) = std::fs::read_to_string(rule_path) else {
                // Legacy rules/skills from earlier releases count as installed + needing upgrade.
                if kind == RuleKind::AntigravitySkillFile
                    && legacy_antigravity_rule_paths(rule_path)
                        .iter()
                        .any(|legacy| legacy.is_file())
                {
                    return (true, true);
                }
                if kind == RuleKind::CursorMdcFile
                    && legacy_cursor_rule_paths(rule_path)
                        .iter()
                        .any(|legacy| legacy.is_file())
                {
                    return (true, true);
                }
                return (false, false);
            };
            let needs_update = normalize_rule_text(&raw) != expected;
            (true, needs_update)
        }
        RuleKind::FencedMarkdownBlock => {
            let Ok(raw) = std::fs::read_to_string(rule_path) else {
                return (false, false);
            };
            let find_block = |key: &str| -> Option<&str> {
                let start = rule_marker_start_for(key);
                let end = rule_marker_end_for(key);
                let start_idx = raw.find(&start)?;
                let search_from = start_idx + start.len();
                let rel_end = raw[search_from..].find(&end)?;
                let end_start = search_from + rel_end;
                let inner_start = match raw[search_from..end_start].rfind(&start) {
                    Some(rel_inner) => search_from + rel_inner,
                    None => start_idx,
                };
                Some(&raw[inner_start..end_start + end.len()])
            };
            let has_legacy = brand::LEGACY_SLUGS
                .iter()
                .any(|slug| find_block(slug).is_some());
            let Some(block) = find_block(brand::MCP_SERVER_NAME) else {
                return if has_legacy {
                    (true, true)
                } else {
                    (false, false)
                };
            };
            let needs_update = normalize_rule_text(block) != expected || has_legacy;
            (true, needs_update)
        }
    }
}

#[cfg(test)]
fn inspect_rule_installed(rule_path: &Path, kind: RuleKind) -> bool {
    inspect_rule_status(rule_path, kind).0
}

fn strip_fenced_markdown_block(raw: &str) -> String {
    let mut cleaned = raw.to_string();
    for key in all_mcp_server_keys() {
        let start_marker = rule_marker_start_for(key);
        let end_marker = rule_marker_end_for(key);
        cleaned = strip_fenced_marker_pair(&cleaned, &start_marker, &end_marker);
    }
    cleaned
}

fn apply_rule_for_path(rule_path: &Path, kind: RuleKind, enabled: bool) -> Result<(), String> {
    let content = render_rule_payload(kind);
    match kind {
        RuleKind::AntigravitySkillFile => {
            // Always clean up legacy `~/.gemini/config/rules/<slug>.md` and old-slug skill files.
            for legacy in legacy_antigravity_rule_paths(rule_path) {
                if legacy.is_file() {
                    let _ = std::fs::remove_file(&legacy);
                    if legacy.file_name().is_some_and(|n| n == "SKILL.md") {
                        if let Some(legacy_dir) = legacy.parent() {
                            let _ = std::fs::remove_dir(legacy_dir);
                        }
                    }
                }
            }
            if enabled {
                let existing_perms = std::fs::metadata(rule_path).ok().map(|m| m.permissions());
                atomic_write_file(rule_path, content.as_bytes(), existing_perms)
            } else {
                if rule_path.is_file() {
                    std::fs::remove_file(rule_path)
                        .map_err(|e| format!("Failed to remove skill {}: {e}", rule_path.display()))?;
                }
                if let Some(skill_dir) = rule_path.parent() {
                    let _ = std::fs::remove_dir(skill_dir);
                }
                Ok(())
            }
        }
        RuleKind::CursorMdcFile => {
            for legacy in legacy_cursor_rule_paths(rule_path) {
                if legacy.is_file() {
                    let _ = std::fs::remove_file(&legacy);
                }
            }
            if enabled {
                let existing_perms = std::fs::metadata(rule_path).ok().map(|m| m.permissions());
                atomic_write_file(rule_path, content.as_bytes(), existing_perms)
            } else if rule_path.is_file() {
                std::fs::remove_file(rule_path)
                    .map_err(|e| format!("Failed to remove rule {}: {e}", rule_path.display()))
            } else {
                Ok(())
            }
        }
        RuleKind::FencedMarkdownBlock => {
            let existing_perms = std::fs::metadata(rule_path).ok().map(|m| m.permissions());
            let existing = if rule_path.is_file() {
                std::fs::read_to_string(rule_path)
                    .map_err(|e| format!("Failed to read {}: {e}", rule_path.display()))?
            } else {
                String::new()
            };
            let cleaned = strip_fenced_markdown_block(&existing);
            if !enabled {
                if existing == cleaned {
                    return Ok(());
                }
                return atomic_write_file(rule_path, cleaned.as_bytes(), existing_perms);
            }
            let next = if cleaned.trim().is_empty() {
                content
            } else {
                format!("{}\n\n{content}", cleaned.trim_end_matches('\n'))
            };
            atomic_write_file(rule_path, next.as_bytes(), existing_perms)
        }
    }
}

/// Inspects all supported local coding agents and reports whether Computer HUD MCP & auto-query
/// rules are wired in.
pub fn inspect_mcp_clients(port: u16) -> Vec<McpClientStatus> {
    let (binary_path, binary_available) = resolve_mcp_binary_path();
    known_clients()
        .iter()
        .map(|spec| inspect_client_spec(spec, port, &binary_path, binary_available))
        .collect()
}

/// Wires Computer HUD MCP (and optionally its always-on auto-query rule) into a supported agent.
pub fn install_mcp_for_client(
    client_id: &str,
    port: u16,
    include_rule: bool,
) -> Result<McpInstallResult, String> {
    let clients = known_clients();
    let spec = clients
        .iter()
        .find(|c| c.id == client_id)
        .ok_or_else(|| format!("Unknown MCP client '{client_id}'"))?;

    let (binary_path, binary_available) = resolve_mcp_binary_path();
    match spec.config_format {
        ConfigFormat::CodexToml => {
            upsert_codex_toml_mcp_entry(&spec.config_path, &binary_path, port)?;
        }
        json_format => {
            upsert_json_mcp_entry_in_file(&spec.config_path, json_format, &binary_path, port)?;
        }
    }

    let mut rule_wired = false;
    if include_rule {
        if let Some((rule_path, kind)) = spec.rule_spec.as_ref() {
            apply_rule_for_path(rule_path, *kind, true)?;
            rule_wired = true;
        }
    }

    let status = inspect_client_spec(spec, port, &binary_path, binary_available);
    let message = if binary_available {
        if rule_wired {
            format!(
                "Enabled {} MCP + auto-context rule for {}. {}",
                brand::APP_NAME, spec.name, spec.restart_hint
            )
        } else {
            format!(
                "Wired {} MCP into {}. {}",
                brand::APP_NAME, spec.name, spec.restart_hint
            )
        }
    } else {
        format!(
            "Wrote {} MCP config for {} (build `{}` binary first). {}",
            brand::APP_NAME, spec.name, brand::MCP_BINARY_NAME, spec.restart_hint
        )
    };

    Ok(McpInstallResult {
        client: status,
        message,
    })
}

/// Cleanly removes ONLY `computer-hud` from a supported coding agent's MCP config.
pub fn uninstall_mcp_for_client(client_id: &str, port: u16) -> Result<McpInstallResult, String> {
    let clients = known_clients();
    let spec = clients
        .iter()
        .find(|c| c.id == client_id)
        .ok_or_else(|| format!("Unknown MCP client '{client_id}'"))?;

    match spec.config_format {
        ConfigFormat::CodexToml => remove_codex_toml_mcp_entry(&spec.config_path)?,
        json_format => remove_json_mcp_entry_from_file(&spec.config_path, json_format)?,
    }

    let (binary_path, binary_available) = resolve_mcp_binary_path();
    let status = inspect_client_spec(spec, port, &binary_path, binary_available);
    Ok(McpInstallResult {
        client: status,
        message: format!("Removed {} MCP from {}.", brand::APP_NAME, spec.name),
    })
}

/// Enables or cleanly removes the always-on auto-context agent rule for a supported coding agent.
pub fn set_mcp_rule_for_client(
    client_id: &str,
    port: u16,
    enabled: bool,
) -> Result<McpInstallResult, String> {
    let clients = known_clients();
    let spec = clients
        .iter()
        .find(|c| c.id == client_id)
        .ok_or_else(|| format!("Unknown MCP client '{client_id}'"))?;

    let (rule_path, kind) = spec
        .rule_spec
        .as_ref()
        .ok_or_else(|| format!("{} uses built-in MCP instructions (no local rule file).", spec.name))?;

    apply_rule_for_path(rule_path, *kind, enabled)?;

    let (binary_path, binary_available) = resolve_mcp_binary_path();
    let status = inspect_client_spec(spec, port, &binary_path, binary_available);
    let message = if enabled {
        format!(
            "Enabled always-on auto-context rule for {} ({}).",
            spec.name,
            rule_path.display()
        )
    } else {
        format!("Disabled auto-context rule for {}.", spec.name)
    };

    Ok(McpInstallResult {
        client: status,
        message,
    })
}

fn refresh_outdated_rules_for_specs(specs: &[ClientSpec]) -> Vec<String> {
    let mut refreshed = Vec::new();
    for spec in specs {
        let Some((rule_path, kind)) = spec.rule_spec.as_ref() else {
            continue;
        };
        let (installed, needs_update) = inspect_rule_status(rule_path, *kind);
        if installed && needs_update && apply_rule_for_path(rule_path, *kind, true).is_ok() {
            refreshed.push(spec.id.to_string());
        }
    }
    refreshed
}

/// Silently refreshes any *already-installed* managed MCP rule/skill files whose content drifted
/// after a Bugle upgrade (for example when new MCP tool parameters are added).
/// Never creates rule files for clients that do not already have a Bugle rule installed.
/// Returns the IDs of clients whose rule files were refreshed.
pub fn refresh_outdated_mcp_rules() -> Vec<String> {
    refresh_outdated_rules_for_specs(&known_clients())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsert_and_remove_json_preserves_existing_keys_and_other_mcp_servers() {
        let dir = std::env::temp_dir().join(format!(
            "computer-hud-mcp-inst-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("claude.json");

        std::fs::write(
            &cfg,
            r#"{
  "numStartups": 42,
  "projects": { "/tmp/demo": { "allowedTools": ["Read"] } },
  "mcpServers": {
    "linear": { "url": "https://mcp.linear.app/mcp" }
  }
}"#,
        )
        .unwrap();

        upsert_mcp_entry_in_file(&cfg, "/usr/local/bin/bugle-mcp", 38421).unwrap();

        let parsed: Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        assert_eq!(parsed["numStartups"], 42);
        assert_eq!(parsed["projects"]["/tmp/demo"]["allowedTools"][0], "Read");
        assert_eq!(
            parsed["mcpServers"]["linear"]["url"],
            "https://mcp.linear.app/mcp"
        );
        assert_eq!(
            parsed["mcpServers"][brand::MCP_SERVER_NAME]["command"],
            "/usr/local/bin/bugle-mcp"
        );
        assert_eq!(
            parsed["mcpServers"][brand::MCP_SERVER_NAME]["env"]["BUGLE_PORT"],
            "38421"
        );

        let (configured, needs_update) =
            inspect_existing_json_mcp_entry(&cfg, 38421, "/usr/local/bin/bugle-mcp", false);
        assert!(configured);
        assert!(!needs_update);

        let (configured_port, needs_update_port) =
            inspect_existing_json_mcp_entry(&cfg, 49999, "/usr/local/bin/bugle-mcp", false);
        assert!(configured_port);
        assert!(needs_update_port);

        // Removing cleanly strips only our MCP entry and keeps everything else intact
        remove_mcp_entry_from_file(&cfg).unwrap();
        let after: Value = serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        assert_eq!(after["numStartups"], 42);
        assert_eq!(after["mcpServers"]["linear"]["url"], "https://mcp.linear.app/mcp");
        assert!(after["mcpServers"].get(brand::MCP_SERVER_NAME).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn upsert_and_remove_codex_toml_preserves_other_sections() {
        let dir = std::env::temp_dir().join(format!(
            "computer-hud-codex-toml-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("config.toml");

        std::fs::write(
            &cfg,
            "model = \"gpt-5\"\n\n[mcp_servers.linear]\nurl = \"https://mcp.linear.app/mcp\"\n",
        )
        .unwrap();

        upsert_codex_toml_mcp_entry(&cfg, "/usr/local/bin/computer-hud-mcp", 38421).unwrap();
        let (configured, needs_update) =
            inspect_existing_codex_toml_entry(&cfg, 38421, "/usr/local/bin/computer-hud-mcp", false);
        assert!(configured);
        assert!(!needs_update);

        let text = std::fs::read_to_string(&cfg).unwrap();
        assert!(text.contains("model = \"gpt-5\""));
        assert!(text.contains("[mcp_servers.linear]"));
        assert!(text.contains(&format!("[mcp_servers.{}]", brand::MCP_SERVER_NAME)));

        remove_codex_toml_mcp_entry(&cfg).unwrap();
        let cleaned = std::fs::read_to_string(&cfg).unwrap();
        assert!(cleaned.contains("model = \"gpt-5\""));
        assert!(cleaned.contains("[mcp_servers.linear]"));
        assert!(!cleaned.contains(brand::MCP_SERVER_NAME));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rule_files_and_fenced_markdown_blocks_install_and_uninstall_cleanly() {
        let dir = std::env::temp_dir().join(format!(
            "computer-hud-rules-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // Dedicated Antigravity global skill (`skills/bugle/SKILL.md`) + legacy migration
        let agy_skill = dir
            .join("skills")
            .join(brand::APP_SLUG)
            .join("SKILL.md");
        let legacy_rule = dir.join("rules").join(format!("{}.md", brand::APP_SLUG));
        std::fs::create_dir_all(legacy_rule.parent().unwrap()).unwrap();
        std::fs::write(&legacy_rule, "---\ntrigger: always_on\n---\nold rule\n").unwrap();
        assert_eq!(
            inspect_rule_status(&agy_skill, RuleKind::AntigravitySkillFile),
            (true, true)
        );

        apply_rule_for_path(&agy_skill, RuleKind::AntigravitySkillFile, true).unwrap();
        assert_eq!(
            inspect_rule_status(&agy_skill, RuleKind::AntigravitySkillFile),
            (true, false)
        );
        assert!(
            !legacy_rule.exists(),
            "legacy rules/computer-hud.md should be cleaned up on skill install"
        );
        let agy_text = std::fs::read_to_string(&agy_skill).unwrap();
        assert!(agy_text.contains(&format!("name: {}", brand::MCP_SERVER_NAME)));
        assert!(agy_text.contains("description:"));
        assert!(agy_text.contains("list_visible_windows"));
        assert!(agy_text.contains("get_current_context"));
        apply_rule_for_path(&agy_skill, RuleKind::AntigravitySkillFile, false).unwrap();
        assert!(!agy_skill.exists());
        assert_eq!(
            inspect_rule_status(&agy_skill, RuleKind::AntigravitySkillFile),
            (false, false)
        );

        // Fenced Markdown block inside existing CLAUDE.md + stale rule detection
        let claude_md = dir.join("CLAUDE.md");
        let start_marker = rule_marker_start_for(brand::MCP_SERVER_NAME);
        let end_marker = rule_marker_end_for(brand::MCP_SERVER_NAME);
        std::fs::write(
            &claude_md,
            format!("# Personal Rules\n\nAlways use ripgrep.\n\n{start_marker}\nold content\n{end_marker}\n"),
        )
        .unwrap();
        assert_eq!(
            inspect_rule_status(&claude_md, RuleKind::FencedMarkdownBlock),
            (true, true)
        );

        apply_rule_for_path(&claude_md, RuleKind::FencedMarkdownBlock, true).unwrap();
        assert!(inspect_rule_installed(&claude_md, RuleKind::FencedMarkdownBlock));
        assert_eq!(
            inspect_rule_status(&claude_md, RuleKind::FencedMarkdownBlock),
            (true, false)
        );
        let with_rule = std::fs::read_to_string(&claude_md).unwrap();
        assert!(with_rule.contains("Always use ripgrep."));
        assert!(with_rule.contains(&start_marker));
        assert!(with_rule.contains("list_visible_windows"));

        // Disabling cleanly restores only user's original content
        apply_rule_for_path(&claude_md, RuleKind::FencedMarkdownBlock, false).unwrap();
        assert!(!inspect_rule_installed(&claude_md, RuleKind::FencedMarkdownBlock));
        let restored = std::fs::read_to_string(&claude_md).unwrap();
        assert!(restored.contains("Always use ripgrep."));
        assert!(!restored.contains(&start_marker));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn upsert_refuses_to_clobber_invalid_json() {
        let dir = std::env::temp_dir().join(format!(
            "computer-hud-mcp-bad-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("broken.json");
        std::fs::write(&cfg, "{ not valid json").unwrap();

        let err = upsert_mcp_entry_in_file(&cfg, "/bin/computer-hud-mcp", 38421)
            .expect_err("should refuse malformed JSON");
        assert!(err.contains("left untouched"));
        assert_eq!(std::fs::read_to_string(&cfg).unwrap(), "{ not valid json");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn codex_toml_handles_inline_comments_and_commented_headers() {
        let dir = std::env::temp_dir().join(format!(
            "computer-hud-codex-comments-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("config.toml");
        let srv = brand::MCP_SERVER_NAME;
        std::fs::write(
            &cfg,
            format!(
                r#"
# [mcp_servers.{srv}]
# command = "/old/commented"

[mcp_servers.{srv}] # live section
command = "/usr/local/bin/computer-hud-mcp" # binary path

[mcp_servers.{srv}.env] # env vars
COMPUTER_HUD_PORT = "38421" # local port

[mcp_servers.other] # keep this section!
command = "/usr/local/bin/other"
"#
            ),
        )
        .unwrap();

        let (configured, needs_update) = inspect_existing_codex_toml_entry(
            &cfg,
            38421,
            "/usr/local/bin/computer-hud-mcp",
            false,
        );
        assert!(configured);
        assert!(!needs_update);

        let stripped = strip_codex_computer_hud_sections(&std::fs::read_to_string(&cfg).unwrap());
        assert!(stripped.contains("[mcp_servers.other]"));
        assert!(stripped.contains("command = \"/usr/local/bin/other\""));
        assert!(!stripped.contains(&format!("[mcp_servers.{srv}] # live section")));
        assert!(!stripped.contains("COMPUTER_HUD_PORT"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fenced_stripping_handles_stray_earlier_end_marker_and_toml_unescapes_windows_path() {
        let key = brand::MCP_SERVER_NAME;
        let start = rule_marker_start_for(key);
        let end = rule_marker_end_for(key);
        let md = format!("stray {end}\n\nkeep before\n{start}\nmanaged body\n{end}\nkeep after\n");
        let stripped = strip_fenced_markdown_block(&md);
        assert!(!stripped.contains("managed body"));
        assert!(stripped.contains("keep before"));
        assert!(stripped.contains("keep after"));

        let dir = std::env::temp_dir().join(format!(
            "computer-hud-codex-win-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("config.toml");
        std::fs::write(
            &cfg,
            format!(
                r#"
[mcp_servers.{key}]
command = "C:\\Program Files\\Bugle\\bugle-mcp.exe"
args = [
  "--stdio",
  "[not-a-header]"
]

[mcp_servers.{key}.env]
COMPUTER_HUD_PORT = "38421"

[other]
enabled = true
"#
            ),
        )
        .unwrap();
        let (configured, needs_update) = inspect_existing_codex_toml_entry(
            &cfg,
            38421,
            r"C:\Program Files\Bugle\bugle-mcp.exe",
            true,
        );
        assert!(configured);
        assert!(
            !needs_update,
            "escaped Windows path in TOML must match unescaped expected_binary_path"
        );
        let cleaned = strip_codex_computer_hud_sections(&std::fs::read_to_string(&cfg).unwrap());
        assert!(!cleaned.contains("bugle-mcp.exe"));
        assert!(!cleaned.contains("[not-a-header]"));
        assert!(cleaned.contains("[other]"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn orphaned_start_marker_never_eats_user_content_on_upsert_or_strip() {
        let key = brand::MCP_SERVER_NAME;
        let start = rule_marker_start_for(key);
        let end = rule_marker_end_for(key);
        let md = format!(
            "intro\n{start}\nIMPORTANT USER NOTES\n\n{start}\nold managed body\n{end}\ntrailer\r\n"
        );
        let stripped = strip_fenced_markdown_block(&md);
        assert!(
            stripped.contains("IMPORTANT USER NOTES"),
            "orphaned earlier start marker must not eat user notes: {stripped}"
        );
        assert!(stripped.contains("trailer"));
        assert!(!stripped.contains("old managed body"));
    }

    #[test]
    fn codex_strip_preserves_quoted_toml_headers_with_comma_or_equals() {
        let key = brand::MCP_SERVER_NAME;
        let raw = format!(
            r#"[mcp_servers.{key}]
command = "/usr/local/bin/bugle-mcp"

[projects."/Users/dev/foo,bar"]
trust_level = "trusted"

[projects."/Users/dev/a=b"]
trust_level = "untrusted"
"#
        );
        let cleaned = strip_codex_computer_hud_sections(&raw);
        assert!(!cleaned.contains("bugle-mcp"));
        assert!(cleaned.contains(r#"[projects."/Users/dev/foo,bar"]"#));
        assert!(cleaned.contains(r#"trust_level = "trusted""#));
        assert!(cleaned.contains(r#"[projects."/Users/dev/a=b"]"#));
        assert!(cleaned.contains(r#"trust_level = "untrusted""#));
    }

    #[test]
    fn legacy_slug_detection_flags_json_toml_and_fenced_rules_for_migration() {
        let dir = std::env::temp_dir().join(format!(
            "bugle-legacy-inspect-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let json_cfg = dir.join("mcp.json");
        std::fs::write(
            &json_cfg,
            r#"{"mcpServers":{"computer-hud":{"command":"/bin/computer-hud-mcp","env":{"COMPUTER_HUD_PORT":"38421"}}}}"#,
        )
        .unwrap();
        assert_eq!(
            inspect_existing_json_mcp_entry(&json_cfg, 38421, "/bin/bugle-mcp", false),
            (true, true)
        );

        let toml_cfg = dir.join("config.toml");
        std::fs::write(
            &toml_cfg,
            "[mcp_servers.computer-hud]\ncommand = \"/bin/computer-hud-mcp\"\n[mcp_servers.computer-hud.env]\nCOMPUTER_HUD_PORT = \"38421\"\n",
        )
        .unwrap();
        assert_eq!(
            inspect_existing_codex_toml_entry(&toml_cfg, 38421, "/bin/bugle-mcp", false),
            (true, true)
        );

        let md_rule = dir.join("CLAUDE.md");
        std::fs::write(
            &md_rule,
            "# Rules\n<!-- computer-hud-mcp:start -->\nold rule\n<!-- computer-hud-mcp:end -->\n",
        )
        .unwrap();
        assert_eq!(
            inspect_rule_status(&md_rule, RuleKind::FencedMarkdownBlock),
            (true, true)
        );

        // No-op remove_codex_toml_mcp_entry skips rewriting untouched files.
        let clean_toml = dir.join("untouched.toml");
        std::fs::write(&clean_toml, "[other]\nflag = true\n").unwrap();
        let before_mtime = std::fs::metadata(&clean_toml).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        remove_codex_toml_mcp_entry(&clean_toml).unwrap();
        let after_mtime = std::fs::metadata(&clean_toml).unwrap().modified().unwrap();
        assert_eq!(before_mtime, after_mtime);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_file_preserves_dotfile_symlinks() {
        let dir = std::env::temp_dir().join(format!(
            "bugle-symlink-write-{}",
            uuid::Uuid::new_v4()
        ));
        let dotfiles = dir.join("dotfiles");
        let client_dir = dir.join("claude");
        std::fs::create_dir_all(&dotfiles).unwrap();
        std::fs::create_dir_all(&client_dir).unwrap();

        let real_file = dotfiles.join("CLAUDE.md");
        std::fs::write(&real_file, "# Original\n").unwrap();
        let link_path = client_dir.join("CLAUDE.md");
        std::os::unix::fs::symlink(&real_file, &link_path).unwrap();

        atomic_write_file(&link_path, b"# Updated\n", None).unwrap();

        assert!(
            std::fs::symlink_metadata(&link_path)
                .unwrap()
                .file_type()
                .is_symlink(),
            "atomic_write_file must not replace dotfile symlink with a regular file"
        );
        assert_eq!(std::fs::read_to_string(&real_file).unwrap(), "# Updated\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vscode_zed_and_opencode_json_formats_roundtrip_and_preserve_sibling_keys() {
        let dir = std::env::temp_dir().join(format!(
            "bugle-multi-format-mcp-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. VS Code: `servers` + `type: "stdio"`
        let vscode_cfg = dir.join("vscode-mcp.json");
        std::fs::write(
            &vscode_cfg,
            r#"{ "inputs": [], "servers": { "other": { "command": "npx" } } }"#,
        )
        .unwrap();
        upsert_json_mcp_entry_in_file(
            &vscode_cfg,
            ConfigFormat::JsonVsCodeServers,
            "/opt/bugle-mcp",
            39175,
        )
        .unwrap();
        assert_eq!(
            inspect_existing_json_entry(
                &vscode_cfg,
                ConfigFormat::JsonVsCodeServers,
                39175,
                "/opt/bugle-mcp",
                false
            ),
            (true, false)
        );
        let parsed: Value =
            serde_json::from_str(&std::fs::read_to_string(&vscode_cfg).unwrap()).unwrap();
        assert_eq!(parsed["servers"]["bugle"]["type"], "stdio");
        assert_eq!(parsed["servers"]["bugle"]["command"], "/opt/bugle-mcp");
        assert_eq!(parsed["servers"]["bugle"]["env"]["BUGLE_PORT"], "39175");
        assert_eq!(parsed["servers"]["other"]["command"], "npx");
        remove_json_mcp_entry_from_file(&vscode_cfg, ConfigFormat::JsonVsCodeServers).unwrap();
        assert_eq!(
            inspect_existing_json_entry(
                &vscode_cfg,
                ConfigFormat::JsonVsCodeServers,
                39175,
                "/opt/bugle-mcp",
                false
            ),
            (false, false)
        );

        // 2. Zed: `context_servers` + `args: []`
        let zed_cfg = dir.join("zed-settings.json");
        std::fs::write(&zed_cfg, r#"{ "theme": "One Dark" }"#).unwrap();
        upsert_json_mcp_entry_in_file(
            &zed_cfg,
            ConfigFormat::JsonZedContextServers,
            "/opt/bugle-mcp",
            39175,
        )
        .unwrap();
        assert_eq!(
            inspect_existing_json_entry(
                &zed_cfg,
                ConfigFormat::JsonZedContextServers,
                39175,
                "/opt/bugle-mcp",
                false
            ),
            (true, false)
        );
        let zed_parsed: Value =
            serde_json::from_str(&std::fs::read_to_string(&zed_cfg).unwrap()).unwrap();
        assert_eq!(zed_parsed["theme"], "One Dark");
        assert_eq!(
            zed_parsed["context_servers"]["bugle"]["command"],
            "/opt/bugle-mcp"
        );
        assert_eq!(zed_parsed["context_servers"]["bugle"]["args"], json!([]));
        remove_json_mcp_entry_from_file(&zed_cfg, ConfigFormat::JsonZedContextServers).unwrap();
        assert_eq!(
            inspect_existing_json_entry(
                &zed_cfg,
                ConfigFormat::JsonZedContextServers,
                39175,
                "/opt/bugle-mcp",
                false
            ),
            (false, false)
        );

        // 3. OpenCode: `mcp` + `type: "local"` + array `command` + `environment`
        let oc_cfg = dir.join("opencode.json");
        std::fs::write(&oc_cfg, r#"{ "model": "anthropic/claude" }"#).unwrap();
        upsert_json_mcp_entry_in_file(
            &oc_cfg,
            ConfigFormat::JsonOpenCodeMcp,
            "/opt/bugle-mcp",
            39175,
        )
        .unwrap();
        assert_eq!(
            inspect_existing_json_entry(
                &oc_cfg,
                ConfigFormat::JsonOpenCodeMcp,
                39175,
                "/opt/bugle-mcp",
                false
            ),
            (true, false)
        );
        // Port drift is detected cleanly for OpenCode's `environment` object too.
        assert_eq!(
            inspect_existing_json_entry(
                &oc_cfg,
                ConfigFormat::JsonOpenCodeMcp,
                40000,
                "/opt/bugle-mcp",
                false
            ),
            (true, true)
        );
        let oc_parsed: Value =
            serde_json::from_str(&std::fs::read_to_string(&oc_cfg).unwrap()).unwrap();
        assert_eq!(oc_parsed["model"], "anthropic/claude");
        assert_eq!(oc_parsed["mcp"]["bugle"]["type"], "local");
        assert_eq!(
            oc_parsed["mcp"]["bugle"]["command"],
            json!(["/opt/bugle-mcp"])
        );
        assert_eq!(
            oc_parsed["mcp"]["bugle"]["environment"]["BUGLE_PORT"],
            "39175"
        );
        assert_eq!(oc_parsed["mcp"]["bugle"]["enabled"], true);
        remove_json_mcp_entry_from_file(&oc_cfg, ConfigFormat::JsonOpenCodeMcp).unwrap();
        assert_eq!(
            inspect_existing_json_entry(
                &oc_cfg,
                ConfigFormat::JsonOpenCodeMcp,
                39175,
                "/opt/bugle-mcp",
                false
            ),
            (false, false)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refresh_outdated_rules_updates_stale_installed_rules_and_skips_uninstalled_clients() {
        let dir = std::env::temp_dir().join(format!(
            "bugle-rule-refresh-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let stale_skill = dir.join("skills").join("bugle").join("SKILL.md");
        std::fs::create_dir_all(stale_skill.parent().unwrap()).unwrap();
        std::fs::write(&stale_skill, "# Old Bugle Skill\n").unwrap();

        let stale_claude = dir.join("CLAUDE.md");
        std::fs::write(
            &stale_claude,
            "# User Rules\n\n<!-- bugle-mcp:start -->\nold body\n<!-- bugle-mcp:end -->\n",
        )
        .unwrap();

        let uninstalled_windsurf = dir.join("windsurf").join("global_rules.md");

        let specs = vec![
            ClientSpec {
                id: "antigravity",
                name: "Antigravity",
                config_path: dir.join("mcp_config.json"),
                config_format: ConfigFormat::JsonMcpServers,
                detect_dir: dir.clone(),
                rule_spec: Some((stale_skill.clone(), RuleKind::AntigravitySkillFile)),
                restart_hint: "",
            },
            ClientSpec {
                id: "claude-code",
                name: "Claude Code",
                config_path: dir.join("claude.json"),
                config_format: ConfigFormat::JsonMcpServers,
                detect_dir: dir.clone(),
                rule_spec: Some((stale_claude.clone(), RuleKind::FencedMarkdownBlock)),
                restart_hint: "",
            },
            ClientSpec {
                id: "windsurf",
                name: "Windsurf",
                config_path: dir.join("windsurf.json"),
                config_format: ConfigFormat::JsonMcpServers,
                detect_dir: dir.clone(),
                rule_spec: Some((uninstalled_windsurf.clone(), RuleKind::FencedMarkdownBlock)),
                restart_hint: "",
            },
        ];

        let refreshed = refresh_outdated_rules_for_specs(&specs);
        assert_eq!(refreshed, vec!["antigravity", "claude-code"]);

        // Second pass is a strict no-op (already up-to-date).
        assert!(refresh_outdated_rules_for_specs(&specs).is_empty());

        // User notes in CLAUDE.md are preserved and new `includeAxText` docs are present.
        let claude_after = std::fs::read_to_string(&stale_claude).unwrap();
        assert!(claude_after.contains("# User Rules"));
        assert!(claude_after.contains("includeAxText"));

        // Uninstalled Windsurf rule must NOT have been created.
        assert!(!uninstalled_windsurf.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
