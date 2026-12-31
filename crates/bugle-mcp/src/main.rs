use anyhow::Result;
use serde_json::Value;
use shared_types::{brand, mcp};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

#[derive(Debug, PartialEq, Eq)]
enum CliAction {
    Run { toolsets: Option<String> },
    Help,
}

fn usage_text() -> String {
    format!(
        "Usage: bugle-mcp [--toolsets <list>]\n\n\
         Stdio-to-HTTP MCP proxy for {app}.\n\n\
         Options:\n\
         \x20 --toolsets <list>  Comma-separated toolsets to expose in tools/list\n\
         \x20                    (overrides BUGLE_MCP_TOOLSETS).\n\
         \x20                    Values: screen, memory, hud, attention, dev, core, default, all\n\
         \x20 -h, --help         Show this help message and exit.\n\n\
         Environment:\n\
         \x20 BUGLE_PORT           Local HTTP port (default: 38421)\n\
         \x20 BUGLE_MCP_TOKEN      Bearer token (auto-loaded from config dir if unset)\n\
         \x20 BUGLE_MCP_TOOLSETS   Default comma-separated toolset filter\n",
        app = brand::APP_NAME
    )
}

fn parse_cli_args<I>(args: I, env_toolsets: Option<&str>) -> std::result::Result<CliAction, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter();
    let _bin = iter.next();
    let mut cli_toolsets: Option<String> = None;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(CliAction::Help),
            "--toolsets" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --toolsets".to_string())?;
                cli_toolsets = Some(mcp::normalize_mcp_toolsets_spec(&val)?);
            }
            other => {
                if let Some(val) = other.strip_prefix("--toolsets=") {
                    cli_toolsets = Some(mcp::normalize_mcp_toolsets_spec(val)?);
                } else {
                    return Err(format!("unknown argument: {other}\n\n{}", usage_text()));
                }
            }
        }
    }

    let toolsets = match cli_toolsets {
        Some(spec) => Some(spec),
        None => match env_toolsets.map(str::trim).filter(|s| !s.is_empty()) {
            Some(spec) => Some(mcp::normalize_mcp_toolsets_spec(spec)?),
            None => None,
        },
    };

    Ok(CliAction::Run { toolsets })
}

fn load_mcp_token() -> Option<String> {
    std::env::var("BUGLE_MCP_TOKEN")
        .or_else(|_| std::env::var("COMPUTER_HUD_MCP_TOKEN"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let cfg = dirs::config_dir()?;
            for slug in brand::all_known_slugs() {
                let p = cfg.join(slug).join("mcp-token");
                if let Ok(raw) = std::fs::read_to_string(&p) {
                    let trimmed = raw.trim();
                    if !trimmed.is_empty() {
                        return Some(trimmed.to_string());
                    }
                }
            }
            None
        })
}

async fn write_ndjson_line(stdout: &mut tokio::io::Stdout, line: &str) -> Result<()> {
    stdout.write_all(line.as_bytes()).await?;
    stdout.write_all(b"\n").await?;
    stdout.flush().await?;
    Ok(())
}

/// Stdio-to-HTTP MCP proxy for Bugle.
/// Configure this binary in Antigravity (`~/.gemini/antigravity-cli/settings.json`),
/// Claude Desktop, or Cursor to connect any MCP agent to your live floating HUD.
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let env_toolsets = std::env::var("BUGLE_MCP_TOOLSETS").ok();
    let toolsets = match parse_cli_args(std::env::args(), env_toolsets.as_deref()) {
        Ok(CliAction::Help) => {
            print!("{}", usage_text());
            return Ok(());
        }
        Ok(CliAction::Run { toolsets }) => toolsets,
        Err(err) => {
            eprintln!("bugle-mcp: {err}");
            std::process::exit(2);
        }
    };

    let port: u16 = std::env::var("BUGLE_PORT")
        .or_else(|_| std::env::var("COMPUTER_HUD_PORT"))
        .ok()
        .and_then(|s| s.trim().parse::<u16>().ok())
        .unwrap_or(38421);
    let endpoint = format!("http://127.0.0.1:{port}/mcp");

    let mut token = load_mcp_token();
    let mut client_name: Option<String> = None;
    let mut initialized = false;
    let mut last_tools_hash: Option<String> = None;

    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(5))
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut stdout = tokio::io::stdout();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let parsed: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                let err_resp = serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {err}") }
                });
                write_ndjson_line(&mut stdout, &err_resp.to_string()).await?;
                continue;
            }
        };

        // Reload token from disk if proxy launched before Bugle generated mcp-token.
        if token.is_none() {
            token = load_mcp_token();
        }

        let method = parsed
            .get("method")
            .and_then(Value::as_str)
            .map(str::to_string);
        if method.as_deref() == Some("initialize") {
            if let Some(name) = parsed
                .pointer("/params/clientInfo/name")
                .and_then(Value::as_str)
                .and_then(sanitize_mcp_client_header)
            {
                client_name = Some(name);
            }
        }

        let is_notification = parsed.is_object() && parsed.get("id").is_none();
        let req_id = parsed.get("id").cloned().unwrap_or(Value::Null);

        let send_once = |tok: &Option<String>, client_hdr: &Option<String>| {
            let mut req = client.post(&endpoint).json(&parsed);
            if let Some(ref t) = tok {
                req = req.bearer_auth(t);
            }
            if let Some(ref c) = client_hdr {
                req = req.header("x-bugle-mcp-client", c);
            }
            if let Some(ref ts) = toolsets {
                req = req.header(mcp::MCP_TOOLSETS_HEADER, ts);
            }
            req.send()
        };

        let mut resp_res = send_once(&token, &client_name).await;
        // If HUD rotated or created mcp-token after proxy startup, reload and retry once on 401.
        if let Ok(ref resp) = resp_res {
            if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
                let refreshed = load_mcp_token();
                if refreshed != token && refreshed.is_some() {
                    token = refreshed;
                    resp_res = send_once(&token, &client_name).await;
                }
            }
        }

        match resp_res {
            Ok(resp) => {
                if is_notification {
                    continue;
                }
                let status = resp.status();
                let resp_tools_hash = resp
                    .headers()
                    .get("x-bugle-tools-hash")
                    .and_then(|v| v.to_str().ok())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let text = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    let err_resp = serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32000,
                            "message": format!("{} MCP HTTP {status}: {}", brand::APP_NAME, text.trim())
                        }
                    });
                    write_ndjson_line(&mut stdout, &err_resp.to_string()).await?;
                    continue;
                }
                // Compact-serialize JSON so embedded newlines never corrupt NDJSON stdout.
                let out_line = match serde_json::from_str::<Value>(text.trim()) {
                    Ok(val) => serde_json::to_string(&val).unwrap_or_default(),
                    Err(_) => serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32603,
                            "message": format!("{} MCP returned invalid or empty JSON response", brand::APP_NAME)
                        }
                    })
                    .to_string(),
                };
                if !out_line.is_empty() {
                    write_ndjson_line(&mut stdout, &out_line).await?;
                }
                if should_emit_tools_list_changed(
                    method.as_deref(),
                    &mut initialized,
                    &mut last_tools_hash,
                    resp_tools_hash.as_deref(),
                ) {
                    let notif = serde_json::json!({
                        "jsonrpc": "2.0",
                        "method": "notifications/tools/list_changed"
                    });
                    write_ndjson_line(&mut stdout, &notif.to_string()).await?;
                }
            }
            Err(err) => {
                if is_notification {
                    continue;
                }
                let err_resp = serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32000,
                        "message": format!("{} is not running on {endpoint}: {err}", brand::APP_NAME)
                    }
                });
                write_ndjson_line(&mut stdout, &err_resp.to_string()).await?;
            }
        }
    }

    Ok(())
}

/// Sanitizes an arbitrary MCP `clientInfo.name` so it is always a valid HTTP header value
/// (printable ASCII, <= 64 bytes) and never poisons `reqwest`'s request builder.
fn sanitize_mcp_client_header(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .chars()
        .filter(|c| c.is_ascii() && !c.is_ascii_control())
        .collect::<String>()
        .trim()
        .chars()
        .take(64)
        .collect();
    if cleaned.is_empty() {
        return None;
    }
    reqwest::header::HeaderValue::from_str(&cleaned)
        .ok()
        .map(|_| cleaned)
}

/// Tracks the server's `x-bugle-tools-hash` header across requests so the stdio proxy
/// emits `notifications/tools/list_changed` whenever Bugle restarts with an updated tool catalog.
fn should_emit_tools_list_changed(
    method: Option<&str>,
    initialized: &mut bool,
    last_tools_hash: &mut Option<String>,
    observed_hash: Option<&str>,
) -> bool {
    let Some(hash) = observed_hash.map(str::trim).filter(|s| !s.is_empty()) else {
        if method == Some("initialize") {
            *initialized = true;
        }
        return false;
    };
    match method {
        Some("initialize") => {
            *initialized = true;
            *last_tools_hash = Some(hash.to_string());
            false
        }
        Some("tools/list") => {
            *last_tools_hash = Some(hash.to_string());
            false
        }
        _ => {
            if !*initialized {
                *last_tools_hash = Some(hash.to_string());
                return false;
            }
            let changed = last_tools_hash
                .as_deref()
                .is_some_and(|prev| prev != hash);
            *last_tools_hash = Some(hash.to_string());
            changed
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tools_list_changed_fires_only_when_hash_changes_after_initialize() {
        let mut initialized = false;
        let mut last_hash = None;

        // Initial handshake records hash without emitting notification.
        assert!(!should_emit_tools_list_changed(
            Some("initialize"),
            &mut initialized,
            &mut last_hash,
            Some("hash-v1")
        ));
        assert!(initialized);
        assert_eq!(last_hash.as_deref(), Some("hash-v1"));

        // Same hash on subsequent tool call -> no notification.
        assert!(!should_emit_tools_list_changed(
            Some("tools/call"),
            &mut initialized,
            &mut last_hash,
            Some("hash-v1")
        ));

        // Server restarted with new tools -> emits notification once and updates hash.
        assert!(should_emit_tools_list_changed(
            Some("tools/call"),
            &mut initialized,
            &mut last_hash,
            Some("hash-v2")
        ));
        assert_eq!(last_hash.as_deref(), Some("hash-v2"));

        // Next call with hash-v2 -> no duplicate notification.
        assert!(!should_emit_tools_list_changed(
            Some("tools/call"),
            &mut initialized,
            &mut last_hash,
            Some("hash-v2")
        ));

        // Explicit tools/list refreshes hash without re-notifying.
        assert!(!should_emit_tools_list_changed(
            Some("tools/list"),
            &mut initialized,
            &mut last_hash,
            Some("hash-v3")
        ));
        assert_eq!(last_hash.as_deref(), Some("hash-v3"));
    }

    #[test]
    fn sanitize_mcp_client_header_handles_non_ascii_and_control_chars() {
        assert_eq!(
            sanitize_mcp_client_header("Antigravity CLI 1.0"),
            Some("Antigravity CLI 1.0".to_string())
        );
        // Mixed non-ASCII + CRLF gets scrubbed to valid ASCII header value.
        assert_eq!(
            sanitize_mcp_client_header("  MyClient 🚀\r\nInjected  "),
            Some("MyClient Injected".to_string())
        );
        // Pure emoji/CJK falls back to None rather than poisoning reqwest headers.
        assert_eq!(sanitize_mcp_client_header("🚀日本語"), None);
        assert_eq!(sanitize_mcp_client_header("   \n\t  "), None);
        // Long ASCII names are capped at 64 chars.
        let long = "a".repeat(120);
        assert_eq!(sanitize_mcp_client_header(&long).unwrap().len(), 64);
    }
}
