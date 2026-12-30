//! Read-only, strictly localhost-only browser diagnostics for MCP agents (`get_browser_diagnostics`).
//!
//! Security & privacy guarantees:
//! - Strictly restricted to loopback HTTP(S) origins (`127.0.0.1`, `localhost`, `[::1]`, `*.localhost`).
//! - Never inspects external/remote websites, private/incognito sessions, or `file://` URLs.
//! - Never steals window focus or mutates the user's live browser tabs.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Duration;

const MAX_CONSOLE_ERRORS: usize = 25;
const MAX_CONSOLE_WARNINGS: usize = 15;
const MAX_ASSET_CHECKS: usize = 12;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ConsoleDiagnostic {
    pub level: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct FailedAssetDiagnostic {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<u16>,
    pub error: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct CdpTargetSummary {
    pub port: u16,
    pub title: String,
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DomSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub dom_bytes: usize,
    pub empty_islands: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BrowserDiagnosticsReport {
    pub url: String,
    pub source: String,
    pub color_scheme: String,
    pub viewport: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
    pub console_errors: Vec<ConsoleDiagnostic>,
    pub console_warnings: Vec<ConsoleDiagnostic>,
    pub failed_assets: Vec<FailedAssetDiagnostic>,
    pub dom_summary: DomSummary,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cdp_targets: Vec<CdpTargetSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Validates that `raw_url` is strictly a loopback `http://` or `https://` URL
/// without embedded credentials.
pub fn is_loopback_http_url(raw_url: &str) -> bool {
    let trimmed = raw_url.trim();
    let rest = if let Some(r) = trimmed.strip_prefix("http://") {
        r
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        r
    } else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return false;
    }

    let host = if authority.starts_with('[') {
        let Some(end) = authority.find(']') else {
            return false;
        };
        let after = &authority[end + 1..];
        if !after.is_empty() {
            let Some(port_str) = after.strip_prefix(':') else {
                return false;
            };
            if port_str.parse::<u16>().is_err() {
                return false;
            }
        }
        &authority[..=end]
    } else {
        let (h, port_opt) = match authority.split_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (authority, None),
        };
        if let Some(p) = port_opt {
            if p.parse::<u16>().is_err() {
                return false;
            }
        }
        h
    };

    let host_lc = host.to_ascii_lowercase();
    host_lc == "localhost"
        || host_lc == "127.0.0.1"
        || host_lc == "[::1]"
        || (host_lc.ends_with(".localhost")
            && host_lc.len() > ".localhost".len()
            && host_lc
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-'))
}

/// Probes common loopback CDP ports (e.g. 9222, 9223) for open localhost page targets.
pub async fn probe_cdp_localhost_targets(explicit_port: Option<u16>) -> Vec<CdpTargetSummary> {
    let ports: Vec<u16> = match explicit_port {
        Some(p) => vec![p],
        None => vec![9222, 9223],
    };
    let client = match reqwest::Client::builder()
        .connect_timeout(Duration::from_millis(200))
        .timeout(Duration::from_millis(350))
        .build()
    {
        Ok(c) => c,
        Err(_) => return Vec::new(),
    };

    let mut out = Vec::new();
    for port in ports {
        let endpoint = format!("http://127.0.0.1:{port}/json/list");
        let Ok(resp) = client.get(&endpoint).send().await else {
            continue;
        };
        if !resp.status().is_success() {
            continue;
        }
        let Ok(list) = resp.json::<Vec<serde_json::Value>>().await else {
            continue;
        };
        for item in list {
            if item.get("type").and_then(|v| v.as_str()) != Some("page") {
                continue;
            }
            let Some(url) = item.get("url").and_then(|v| v.as_str()) else {
                continue;
            };
            if !is_loopback_http_url(url) {
                continue;
            }
            let title = item
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            out.push(CdpTargetSummary {
                port,
                title: shared_types::redact::redact_secrets_and_pii(&title),
                url: shared_types::redact::redact_url(url),
            });
        }
    }
    out
}

/// Finds a local Chromium-based browser binary suitable for headless diagnostics.
pub fn find_chromium_binary() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    let candidates: &[&str] = &[
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ];
    #[cfg(target_os = "linux")]
    let candidates: &[&str] = &[
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/usr/bin/brave-browser",
        "/usr/bin/microsoft-edge",
    ];
    #[cfg(target_os = "windows")]
    let candidates: &[&str] = &[
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ];
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    let candidates: &[&str] = &[];

    for path in candidates {
        let p = PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Parses Chrome `--enable-logging=stderr` console output into structured errors and warnings.
pub fn parse_chrome_console_logs(stderr: &str) -> (Vec<ConsoleDiagnostic>, Vec<ConsoleDiagnostic>) {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut seen = HashSet::new();

    for line in stderr.lines() {
        let Some(console_idx) = line.find("CONSOLE:") else {
            continue;
        };
        let rest = &line[console_idx + "CONSOLE:".len()..];
        let Some((line_num_part, after_bracket)) = rest.split_once("] ") else {
            continue;
        };
        let parsed_line = line_num_part.trim().parse::<u32>().ok();

        let (raw_msg, source_opt) = if let Some(src_idx) = after_bracket.rfind(", source: ") {
            let msg = after_bracket[..src_idx].trim();
            let src = after_bracket[src_idx + ", source: ".len()..].trim();
            let clean_src = src
                .rfind(" (")
                .map(|i| src[..i].trim())
                .unwrap_or(src);
            (msg, Some(clean_src.to_string()))
        } else {
            (after_bracket.trim(), None)
        };

        let msg = raw_msg
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(raw_msg)
            .trim();
        if msg.is_empty() {
            continue;
        }

        // Ignore noisy benign dev-server startup logs.
        let msg_lc = msg.to_ascii_lowercase();
        if msg_lc.starts_with("[vite] connecting")
            || msg_lc.starts_with("[vite] connected")
            || msg_lc.starts_with("[astro] initializing prefetch")
            || msg_lc.contains("download the react devtools")
        {
            continue;
        }

        let is_error = msg_lc.contains("uncaught")
            || msg_lc.contains("error")
            || msg_lc.contains("typeerror")
            || msg_lc.contains("referenceerror")
            || msg_lc.contains("syntaxerror")
            || msg_lc.contains("failed to fetch")
            || msg_lc.contains("failed to load")
            || msg_lc.contains("hydration");

        let is_warn = !is_error
            && (msg_lc.contains("warn") || msg_lc.contains("deprecated") || msg_lc.contains("mismatch"));

        if !is_error && !is_warn {
            continue;
        }

        let dedupe_key = format!("{}|{}|{:?}", is_error, msg, source_opt);
        if !seen.insert(dedupe_key) {
            continue;
        }

        let diag = ConsoleDiagnostic {
            level: if is_error {
                "error".to_string()
            } else {
                "warning".to_string()
            },
            message: shared_types::redact::redact_secrets_and_pii(msg),
            source: source_opt.map(|s| shared_types::redact::redact_url(&s)),
            line: parsed_line,
        };

        if is_error && errors.len() < MAX_CONSOLE_ERRORS {
            errors.push(diag);
        } else if is_warn && warnings.len() < MAX_CONSOLE_WARNINGS {
            warnings.push(diag);
        }
    }

    (errors, warnings)
}

/// Inspects a rendered HTML DOM snapshot for title and empty hydrated islands/roots.
pub fn inspect_dom_summary(dom: &str) -> DomSummary {
    let title = extract_tag_inner_text(dom, "title")
        .map(|t| shared_types::redact::redact_secrets_and_pii(t.trim()))
        .filter(|t| !t.is_empty());

    let mut empty_islands = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel_start) = dom[cursor..].find("<astro-island") {
        let start = cursor + rel_start;
        let Some(rel_gt) = dom[start..].find('>') else {
            break;
        };
        let open_end = start + rel_gt + 1;
        let open_tag = &dom[start..open_end];
        let Some(rel_close) = dom[open_end..].find("</astro-island>") else {
            break;
        };
        let inner = dom[open_end..open_end + rel_close].trim();
        if inner.is_empty() {
            let label = extract_attr_value(open_tag, "component-url")
                .unwrap_or_else(|| "astro-island".to_string());
            if !empty_islands.contains(&label) {
                empty_islands.push(label);
            }
        }
        cursor = open_end + rel_close + "</astro-island>".len();
    }

    DomSummary {
        title,
        dom_bytes: dom.len(),
        empty_islands,
    }
}

fn extract_tag_inner_text<'a>(html: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let start = html.find(&open)?;
    let gt = html[start..].find('>')? + start + 1;
    let end = html[gt..].find(&close)? + gt;
    Some(&html[gt..end])
}

fn extract_attr_value(tag: &str, attr: &str) -> Option<String> {
    let needle = format!("{attr}=\"");
    let start = tag.find(&needle)? + needle.len();
    let end = tag[start..].find('"')? + start;
    Some(tag[start..end].to_string())
}

/// Extracts relative or loopback `<script src="...">` and `<link href="...">` asset URLs
/// from HTML so we can spot 404/500/504 asset failures on localhost servers.
pub fn extract_local_asset_urls(page_url: &str, html: &str) -> Vec<String> {
    let origin = match extract_origin(page_url) {
        Some(o) => o,
        None => return Vec::new(),
    };
    let mut urls = Vec::new();
    let mut seen = HashSet::new();

    for (tag_prefix, attr) in [("<script", "src"), ("<link", "href")] {
        let mut pos = 0usize;
        while let Some(rel) = html[pos..].find(tag_prefix) {
            let start = pos + rel;
            let Some(gt) = html[start..].find('>') else {
                break;
            };
            let tag = &html[start..=start + gt];
            pos = start + gt + 1;
            if tag_prefix == "<link" && !tag.contains("stylesheet") && !tag.contains("modulepreload")
            {
                continue;
            }
            let Some(raw) = extract_attr_value(tag, attr) else {
                continue;
            };
            let resolved = if raw.starts_with("http://") || raw.starts_with("https://") {
                if !is_loopback_http_url(&raw) {
                    continue;
                }
                raw
            } else if raw.starts_with('/') {
                format!("{origin}{raw}")
            } else {
                continue;
            };
            if seen.insert(resolved.clone()) {
                urls.push(resolved);
                if urls.len() >= MAX_ASSET_CHECKS {
                    return urls;
                }
            }
        }
    }
    urls
}

fn extract_origin(url: &str) -> Option<String> {
    let scheme_end = url.find("://")? + 3;
    let rest = &url[scheme_end..];
    let host_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    Some(url[..scheme_end + host_end].to_string())
}

/// Runs read-only localhost browser diagnostics for `url`.
pub async fn run_localhost_browser_diagnostics(
    url: &str,
    color_scheme: &str,
    viewport_width: u32,
    viewport_height: u32,
    cdp_port: Option<u16>,
) -> Result<BrowserDiagnosticsReport, String> {
    if !is_loopback_http_url(url) {
        return Err(
            "get_browser_diagnostics only permits localhost/loopback http(s) URLs (127.0.0.1, localhost, [::1])"
                .to_string(),
        );
    }

    let cdp_targets = probe_cdp_localhost_targets(cdp_port).await;

    // 1. Check direct HTTP status of the target URL and localhost subresource scripts/styles.
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_millis(800))
        .timeout(Duration::from_secs(2))
        .build()
        .map_err(|e| format!("failed to build HTTP client: {e}"))?;

    let mut http_status = None;
    let mut failed_assets = Vec::new();
    let mut initial_html = String::new();

    match client.get(url).send().await {
        Ok(resp) => {
            let status = resp.status();
            http_status = Some(status.as_u16());
            if !status.is_success() {
                failed_assets.push(FailedAssetDiagnostic {
                    url: shared_types::redact::redact_url(url),
                    status: Some(status.as_u16()),
                    error: format!("Page returned HTTP {}", status.as_u16()),
                });
            } else if let Ok(body) = resp.text().await {
                initial_html = body;
            }
        }
        Err(err) => {
            failed_assets.push(FailedAssetDiagnostic {
                url: shared_types::redact::redact_url(url),
                status: None,
                error: format!("Request failed: {err}"),
            });
        }
    }

    // 2. Run a bounded headless Chromium probe if a local browser binary is installed.
    let mut console_errors = Vec::new();
    let mut console_warnings = Vec::new();
    let mut dom_summary = DomSummary::default();
    let mut source = "http_only".to_string();
    let mut note = None;

    if let Some(chrome_bin) = find_chromium_binary() {
        let mut cmd = tokio::process::Command::new(&chrome_bin);
        cmd.arg("--headless=new")
            .arg("--disable-gpu")
            .arg("--no-first-run")
            .arg("--no-default-browser-check")
            .arg("--enable-logging=stderr")
            .arg("--virtual-time-budget=2500")
            .arg(format!("--window-size={viewport_width},{viewport_height}"));
        if color_scheme.eq_ignore_ascii_case("dark") {
            cmd.arg("--force-dark-mode");
        }
        cmd.arg("--dump-dom").arg(url);
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());

        match tokio::time::timeout(Duration::from_secs(9), cmd.output()).await {
            Ok(Ok(output)) => {
                source = "headless_probe".to_string();
                let stderr_text = String::from_utf8_lossy(&output.stderr);
                let stdout_text = String::from_utf8_lossy(&output.stdout);
                let (errs, warns) = parse_chrome_console_logs(&stderr_text);
                console_errors = errs;
                console_warnings = warns;
                dom_summary = inspect_dom_summary(&stdout_text);
                if initial_html.is_empty() && !stdout_text.is_empty() {
                    initial_html = stdout_text.into_owned();
                }
            }
            Ok(Err(err)) => {
                note = Some(format!("Headless browser launch failed: {err}"));
            }
            Err(_) => {
                note = Some("Headless browser probe timed out after 9s".to_string());
            }
        }
    } else {
        note = Some("No local Chrome/Chromium/Edge binary found; returned HTTP check only".to_string());
    }

    // 3. Probe local script/stylesheet assets for 4xx/5xx/504 errors.
    if !initial_html.is_empty() {
        let asset_urls = extract_local_asset_urls(url, &initial_html);
        for asset_url in asset_urls {
            match client.get(&asset_url).send().await {
                Ok(resp) if !resp.status().is_success() => {
                    failed_assets.push(FailedAssetDiagnostic {
                        url: shared_types::redact::redact_url(&asset_url),
                        status: Some(resp.status().as_u16()),
                        error: format!("HTTP {}", resp.status().as_u16()),
                    });
                }
                Err(err) => {
                    failed_assets.push(FailedAssetDiagnostic {
                        url: shared_types::redact::redact_url(&asset_url),
                        status: None,
                        error: format!("{err}"),
                    });
                }
                Ok(_) => {}
            }
        }
    }

    Ok(BrowserDiagnosticsReport {
        url: shared_types::redact::redact_url(url),
        source,
        color_scheme: color_scheme.to_string(),
        viewport: format!("{viewport_width}x{viewport_height}"),
        http_status,
        console_errors,
        console_warnings,
        failed_assets,
        dom_summary,
        cdp_targets,
        note,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_url_validator_allows_only_local_http_and_blocks_bypass_attempts() {
        assert!(is_loopback_http_url("http://127.0.0.1:4173/bugle/guide/"));
        assert!(is_loopback_http_url("http://localhost:3000/app?x=1"));
        assert!(is_loopback_http_url("https://localhost/"));
        assert!(is_loopback_http_url("http://[::1]:5173/"));
        assert!(is_loopback_http_url("http://docs.localhost:4321/"));

        assert!(!is_loopback_http_url("https://example.com/"));
        assert!(!is_loopback_http_url("http://127.0.0.1.evil.com/"));
        assert!(!is_loopback_http_url("http://user:pass@localhost:3000/"));
        assert!(!is_loopback_http_url("http://192.168.1.20:3000/"));
        assert!(!is_loopback_http_url("file:///etc/passwd"));
        assert!(!is_loopback_http_url("chrome://settings"));
        assert!(!is_loopback_http_url("http://localhost:notaport/"));
    }

    #[test]
    fn parse_chrome_console_logs_extracts_errors_and_ignores_vite_noise() {
        let stderr = r#"
[123:456:1230/100834.538:INFO:CONSOLE:1521] "[vite] connecting...", source: http://127.0.0.1:4173/@vite/client (1521)
[123:456:1230/100834.546:INFO:CONSOLE:1644] "[vite] connected.", source: http://127.0.0.1:4173/@vite/client (1644)
[123:456:1230/100834.634:INFO:CONSOLE:112] "Uncaught TypeError: jsxDEV is not a function", source: http://127.0.0.1:4173/src/components/PresetConfigurator.tsx (112)
[123:456:1230/100834.635:INFO:CONSOLE:112] "Uncaught TypeError: jsxDEV is not a function", source: http://127.0.0.1:4173/src/components/PresetConfigurator.tsx (112)
[123:456:1230/100834.700:INFO:CONSOLE:42] "Warning: hydration mismatch on button", source: http://127.0.0.1:4173/src/App.tsx (42)
"#;
        let (errs, warns) = parse_chrome_console_logs(stderr);
        assert_eq!(errs.len(), 2); // hydration error + TypeError (deduped)
        assert_eq!(errs[0].message, "Uncaught TypeError: jsxDEV is not a function");
        assert_eq!(
            errs[0].source.as_deref(),
            Some("http://127.0.0.1:4173/src/components/PresetConfigurator.tsx")
        );
        assert_eq!(errs[0].line, Some(112));
        assert!(warns.is_empty());
    }

    #[test]
    fn inspect_dom_summary_detects_empty_astro_islands() {
        let dom = r#"<html><head><title>Environments &amp; Mic Recipes | Bugle</title></head><body><astro-island uid="1" component-url="/src/components/PresetConfigurator.tsx"></astro-island><astro-island uid="2" component-url="/src/components/Ok.tsx"><div>Rendered</div></astro-island></body></html>"#;
        let summary = inspect_dom_summary(dom);
        assert_eq!(
            summary.title.as_deref(),
            Some("Environments &amp; Mic Recipes | Bugle")
        );
        assert_eq!(
            summary.empty_islands,
            vec!["/src/components/PresetConfigurator.tsx".to_string()]
        );
    }

    #[test]
    fn extract_local_asset_urls_resolves_relative_and_skips_external() {
        let html = r#"
          <script type="module" src="/src/components/App.tsx"></script>
          <script src="https://cdn.example.com/lib.js"></script>
          <link rel="stylesheet" href="/src/styles/custom.css">
          <link rel="icon" href="/favicon.svg">
        "#;
        let assets = extract_local_asset_urls("http://127.0.0.1:4173/bugle/guide/", html);
        assert_eq!(
            assets,
            vec![
                "http://127.0.0.1:4173/src/components/App.tsx",
                "http://127.0.0.1:4173/src/styles/custom.css"
            ]
        );
    }
}
