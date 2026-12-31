//! End-to-end release benchmark harness for Bugle's MCP server & `bugle-mcp` stdio proxy.
//!
//! Follows MCP server benchmarking best practices:
//! 1. **Schema footprint**: `tools/list` byte size & estimated LLM context-window tokens.
//! 2. **Transport overhead**: `bugle-mcp` stdio cold start (`spawn → initialize → tools/list`)
//!    and per-request stdio→HTTP proxy hop cost (`stdio_ping` vs `http_ping`).
//! 3. **Realistic corpus scale**: configurable SQLite WAL + FTS5 database (default 10,000 rows)
//!    with multi-paragraph screen snapshots, transcripts, and HD JPEG keyframes.
//! 4. **Live desktop mode (`--live`)**: optional real WindowServer + ScreenCaptureKit + bulk
//!    browser-tab + OCR + AX benchmark (never prints private window titles/URLs/text).
//! 5. **Structured JSON & baseline diffing**: `--json`, `--save <file>`, `--compare <baseline>`,
//!    and `--fail-on-regression` for before/after PR comparisons.
//!
//! Run via:
//!   pnpm bench:mcp
//!   pnpm bench:mcp:live
//!   pnpm bench:mcp -- --rows 25000 --save /tmp/mcp-baseline.json
//!   pnpm bench:mcp -- --compare /tmp/mcp-baseline.json --fail-on-regression

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use agent_bus::{start_local_server, BusServerState};
use chrono::{Duration as ChronoDuration, Utc};
use context_engine::ContextStore;
use image::codecs::jpeg::JpegEncoder;
use image::{Rgb, RgbImage};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use shared_types::{
    ActiveWindowInfo, ContextSnapshot, PrivacyConfig, TranscriptSegment, TranscriptSource,
    TranscriptSpeaker, VisibleWindowInfo,
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::broadcast;
use uuid::Uuid;

const BENCH_SCHEMA_VERSION: u32 = 1;
const REGRESSION_REL_THRESHOLD: f64 = 0.20;
const REGRESSION_ABS_NOISE_FLOOR_MS: f64 = 5.0;
const SCHEMA_GROWTH_THRESHOLD: f64 = 0.15;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create temp bench dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone)]
struct CliConfig {
    live: bool,
    rows: usize,
    iters: usize,
    stdio_bin: Option<PathBuf>,
    json_stdout: bool,
    save_path: Option<PathBuf>,
    compare_path: Option<PathBuf>,
    fail_on_regression: bool,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            live: false,
            rows: 10_000,
            iters: 15,
            stdio_bin: None,
            json_stdout: false,
            save_path: None,
            compare_path: None,
            fail_on_regression: false,
        }
    }
}

fn parse_args() -> CliConfig {
    let mut cfg = CliConfig::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--live" => cfg.live = true,
            "--json" => cfg.json_stdout = true,
            "--fail-on-regression" => cfg.fail_on_regression = true,
            "--rows" => {
                let v = args.next().expect("--rows requires an integer");
                cfg.rows = v.parse::<usize>().expect("invalid --rows").clamp(500, 100_000);
            }
            "--iters" => {
                let v = args.next().expect("--iters requires an integer");
                cfg.iters = v.parse::<usize>().expect("invalid --iters").clamp(3, 200);
            }
            "--stdio-bin" => {
                let v = args.next().expect("--stdio-bin requires a path");
                cfg.stdio_bin = Some(PathBuf::from(v));
            }
            "--save" => {
                let v = args.next().expect("--save requires a file path");
                cfg.save_path = Some(PathBuf::from(v));
            }
            "--compare" => {
                let v = args.next().expect("--compare requires a baseline JSON path");
                cfg.compare_path = Some(PathBuf::from(v));
            }
            "--help" | "-h" => {
                println!(
                    "Usage: bench_mcp [OPTIONS]\n\n\
                     Options:\n\
                       --live                 Also benchmark real OS window discovery, browser tabs, and capture_screen\n\
                       --rows <N>             Total synthetic FTS5 corpus rows (default: 10000)\n\
                       --iters <N>            Measured iterations per metric (default: 15)\n\
                       --stdio-bin <PATH>     Path to compiled `bugle-mcp` binary for stdio proxy benchmarks\n\
                       --json                 Emit machine-readable JSON report to stdout\n\
                       --save <PATH>          Write JSON report to file for future --compare runs\n\
                       --compare <PATH>       Compare p95 latencies and schema footprint against a saved baseline\n\
                       --fail-on-regression   Exit non-zero if --compare detects a latency or schema regression"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {other} (pass --help for usage)");
                std::process::exit(2);
            }
        }
    }
    cfg
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MetricSummary {
    calls: usize,
    avg_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    max_ms: f64,
    avg_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SchemaFootprint {
    tool_count: usize,
    tools_list_bytes: usize,
    estimated_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BenchmarkReport {
    schema_version: u32,
    timestamp: String,
    git_head: Option<String>,
    profile: String,
    os: String,
    arch: String,
    corpus_rows: usize,
    iterations: usize,
    live_included: bool,
    schema: SchemaFootprint,
    stdio_proxy_overhead_ms: Option<f64>,
    metrics: BTreeMap<String, MetricSummary>,
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn summarize_samples(samples_ms: &[f64], bytes: &[usize]) -> MetricSummary {
    assert!(!samples_ms.is_empty());
    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let avg = sorted.iter().sum::<f64>() / n as f64;
    let p50 = sorted[((n - 1) as f64 * 0.50).round() as usize];
    let p95 = sorted[((n - 1) as f64 * 0.95).ceil() as usize];
    let max = *sorted.last().unwrap_or(&0.0);
    let avg_bytes = if bytes.is_empty() {
        0
    } else {
        bytes.iter().sum::<usize>() / bytes.len()
    };
    MetricSummary {
        calls: n,
        avg_ms: round2(avg),
        p50_ms: round2(p50),
        p95_ms: round2(p95),
        max_ms: round2(max),
        avg_bytes,
    }
}

fn git_short_head() -> Option<String> {
    std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

fn synthetic_jpeg_bytes(width: u32, height: u32, seed: u8) -> Vec<u8> {
    let mut img = RgbImage::new(width, height);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let r = ((x + u32::from(seed) * 19) % 255) as u8;
        let g = ((y + u32::from(seed) * 37) % 255) as u8;
        let b = (((x ^ y) + u32::from(seed) * 53) % 255) as u8;
        *px = Rgb([r, g, b]);
    }
    let mut out = Vec::with_capacity(64 * 1024);
    let mut enc = JpegEncoder::new_with_quality(Cursor::new(&mut out), 78);
    enc.encode_image(&img).expect("encode synthetic jpeg");
    out
}

fn synthetic_snapshot(
    app_name: &str,
    window_title: &str,
    url: Option<&str>,
    text: &str,
    ts: chrono::DateTime<Utc>,
    screenshot_path: Option<String>,
) -> ContextSnapshot {
    ContextSnapshot {
        id: Uuid::new_v4(),
        timestamp: ts,
        window: ActiveWindowInfo {
            app_name: app_name.to_string(),
            bundle_id: Some(format!(
                "com.example.{}",
                app_name.to_lowercase().replace(' ', "")
            )),
            window_title: window_title.to_string(),
            url: url.map(str::to_string),
            pid: Some(4242),
            x: 0,
            y: 0,
            width: 1440,
            height: 900,
            ..Default::default()
        },
        ax_text: Some(text.to_string()),
        ocr_text: Some(text.to_string()),
        combined_text: text.to_string(),
        image_hash: Some(0x1234_5678_9abc_def0),
        screenshot_path,
        screenshot_thumb_base64: None,
        screenshot_mime: Some("image/jpeg".to_string()),
        screenshot_width: Some(1280),
        screenshot_height: Some(720),
        recent_transcripts: Vec::new(),
        redacted: false,
        redaction_reason: None,
        watcher_summary: None,
    }
}

async fn http_mcp_call(
    client: &reqwest::Client,
    base_url: &str,
    token: &str,
    id: u64,
    method: &str,
    params: Value,
) -> (Value, f64, usize) {
    let body = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params,
    });
    let t0 = Instant::now();
    let resp = client
        .post(format!("{base_url}/mcp"))
        .header("Authorization", format!("Bearer {token}"))
        .header("Content-Type", "application/json")
        .json(&body)
        .send()
        .await
        .expect("POST /mcp failed");
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let raw = resp.bytes().await.expect("read MCP body");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let len = raw.len();
    let val: Value = serde_json::from_slice(&raw).expect("parse MCP JSON-RPC");
    assert!(val.get("error").is_none(), "MCP error for {method}: {val}");
    (val, ms, len)
}

async fn read_stdio_json_line(
    reader: &mut BufReader<tokio::process::ChildStdout>,
) -> (Value, usize) {
    let mut line = String::new();
    let n = tokio::time::timeout(Duration::from_secs(10), reader.read_line(&mut line))
        .await
        .expect("timed out waiting for bugle-mcp stdout")
        .expect("read stdout");
    assert!(n > 0, "bugle-mcp closed stdout unexpectedly");
    let val: Value = serde_json::from_str(line.trim())
        .unwrap_or_else(|e| panic!("invalid JSON from bugle-mcp: {e}; raw={line:?}"));
    (val, line.len())
}

async fn bench_stdio_proxy(
    stdio_bin: &Path,
    port: u16,
    token: &str,
    iters: usize,
    metrics: &mut BTreeMap<String, MetricSummary>,
) {
    // 1. Cold start: spawn -> initialize -> notifications/initialized -> tools/list
    let cold_runs = iters.clamp(3, 5);
    let mut cold_ms = Vec::with_capacity(cold_runs);
    let mut cold_bytes = Vec::with_capacity(cold_runs);
    for _ in 0..cold_runs {
        let t0 = Instant::now();
        let mut child = Command::new(stdio_bin)
            .env("BUGLE_PORT", port.to_string())
            .env("BUGLE_MCP_TOKEN", token)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn bugle-mcp");
        let mut stdin = child.stdin.take().unwrap();
        let mut reader = BufReader::new(child.stdout.take().unwrap());

        stdin
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"clientInfo\":{\"name\":\"bench-mcp\",\"version\":\"1.0\"}}}\n")
            .await
            .unwrap();
        stdin.flush().await.unwrap();
        let (init, _) = read_stdio_json_line(&mut reader).await;
        assert!(init.get("error").is_none());

        stdin
            .write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n")
            .await
            .unwrap();
        stdin.flush().await.unwrap();
        let (list, bytes) = read_stdio_json_line(&mut reader).await;
        assert!(list.get("error").is_none());

        cold_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        cold_bytes.push(bytes);

        drop(stdin);
        let _ = child.wait().await;
    }
    metrics.insert(
        "stdio_cold_start".to_string(),
        summarize_samples(&cold_ms, &cold_bytes),
    );

    // 2. Warm persistent stdio session: ping, get_current_context, search_memory
    let mut child = Command::new(stdio_bin)
        .env("BUGLE_PORT", port.to_string())
        .env("BUGLE_MCP_TOKEN", token)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn persistent bugle-mcp");
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    // Warmup ping
    stdin
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n")
        .await
        .unwrap();
    stdin.flush().await.unwrap();
    let _ = read_stdio_json_line(&mut reader).await;

    let mut req_id = 10u64;
    let workloads: [(&str, Value); 3] = [
        ("stdio_ping", json!({ "method": "ping", "params": {} })),
        (
            "stdio_get_current_context",
            json!({
                "method": "tools/call",
                "params": { "name": "get_current_context", "arguments": { "includeImage": false } }
            }),
        ),
        (
            "stdio_search_memory_broad",
            json!({
                "method": "tools/call",
                "params": { "name": "search_memory", "arguments": { "query": "bugle", "limit": 20 } }
            }),
        ),
    ];

    for (metric_name, template) in workloads {
        let mut times = Vec::with_capacity(iters);
        let mut sizes = Vec::with_capacity(iters);
        for _ in 0..iters {
            req_id += 1;
            let req = json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": template["method"],
                "params": template["params"],
            });
            let line = format!("{req}\n");
            let t0 = Instant::now();
            stdin.write_all(line.as_bytes()).await.unwrap();
            stdin.flush().await.unwrap();
            let (resp, bytes) = read_stdio_json_line(&mut reader).await;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
            sizes.push(bytes);
            assert!(
                resp.get("error").is_none(),
                "stdio error on {metric_name}: {resp}"
            );
        }
        metrics.insert(metric_name.to_string(), summarize_samples(&times, &sizes));
    }

    drop(stdin);
    let _ = child.wait().await;
}

async fn bench_live_desktop(
    client: &reqwest::Client,
    iters: usize,
    metrics: &mut BTreeMap<String, MetricSummary>,
) {
    let tmp = TempDirGuard::new("bugle-mcp-bench-live");
    let store = Arc::new(ContextStore::new(20, 20, tmp.0.join("latest.json")));
    let cards = Arc::new(RwLock::new(Vec::new()));
    let (tx, _rx) = broadcast::channel(32);
    let token = "bench-live-token";
    let privacy = PrivacyConfig::default();
    let snap_dir = tmp.0.join("snaps");
    std::fs::create_dir_all(&snap_dir).unwrap();

    let priv_list = privacy.clone();
    let priv_tabs = privacy.clone();
    let priv_cap = privacy.clone();
    let snap_dir_cap = snap_dir.clone();

    let state = BusServerState::new(token.to_string(), store, cards, tx, None)
        .with_window_capture_callbacks(
            Arc::new(move || agent_bus::list_visible_windows_with_privacy(&priv_list)),
            Arc::new(|_| Err(anyhow::anyhow!("options callback preferred"))),
        )
        .with_window_capture_with_options_callback(Arc::new(move |selector, image_opts| {
            agent_bus::capture_window_with_privacy_and_options(
                &selector,
                &priv_cap,
                true,
                snap_dir_cap.clone(),
                &image_opts,
            )
        }))
        .with_browser_tabs_callback(Arc::new(move |apps| {
            agent_bus::list_browser_tabs_with_privacy(&priv_tabs, apps)
        }));

    let (addr, server_handle) = start_local_server(0, state).await.expect("start live bench server");
    let base_url = format!("http://{addr}");

    // 1. Cold list_visible_windows (first OS fetch + bulk AppleScript browser tabs)
    let (cold_resp, cold_ms, cold_bytes) = http_mcp_call(
        client,
        &base_url,
        token,
        1,
        "tools/call",
        json!({ "name": "list_visible_windows", "arguments": { "forceRefresh": true, "includeBrowserTabs": true } }),
    )
    .await;
    metrics.insert(
        "live_list_visible_windows_cold".to_string(),
        summarize_samples(&[cold_ms], &[cold_bytes]),
    );

    // Pick a real visible non-private window ID (prefer large window >= 300x200) without logging its title.
    let target_window_id: Option<u64> = cold_resp
        .pointer("/result/content/0/text")
        .and_then(Value::as_str)
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .and_then(|v| {
            v.get("windows")?
                .as_array()?
                .iter()
                .find(|w| {
                    w.get("width").and_then(Value::as_u64).unwrap_or(0) >= 300
                        && w.get("height").and_then(Value::as_u64).unwrap_or(0) >= 200
                })
                .and_then(|w| w.get("windowId").and_then(Value::as_u64))
        });

    // 2. Warm list_visible_windows + list_browser_tabs
    let warm_iters = iters.min(10);
    let mut win_warm_ms = Vec::with_capacity(warm_iters);
    let mut win_warm_bytes = Vec::with_capacity(warm_iters);
    let mut tabs_warm_ms = Vec::with_capacity(warm_iters);
    let mut tabs_warm_bytes = Vec::with_capacity(warm_iters);
    for i in 0..warm_iters {
        let (_, ms, bytes) = http_mcp_call(
            client,
            &base_url,
            token,
            10 + i as u64,
            "tools/call",
            json!({ "name": "list_visible_windows", "arguments": { "limit": 25 } }),
        )
        .await;
        win_warm_ms.push(ms);
        win_warm_bytes.push(bytes);

        let (_, ms, bytes) = http_mcp_call(
            client,
            &base_url,
            token,
            30 + i as u64,
            "tools/call",
            json!({ "name": "list_browser_tabs", "arguments": { "limit": 40 } }),
        )
        .await;
        tabs_warm_ms.push(ms);
        tabs_warm_bytes.push(bytes);
    }
    metrics.insert(
        "live_list_visible_windows_warm".to_string(),
        summarize_samples(&win_warm_ms, &win_warm_bytes),
    );
    metrics.insert(
        "live_list_browser_tabs_warm".to_string(),
        summarize_samples(&tabs_warm_ms, &tabs_warm_bytes),
    );

    // 3. Live capture_screen variants on a real visible window
    if let Some(wid) = target_window_id {
        let cap_iters = iters.clamp(3, 5);
        let variants: [(&str, Value); 4] = [
            (
                "live_capture_screen_jpeg",
                json!({ "windowId": wid, "runOcr": false, "maxWidth": 1280 }),
            ),
            (
                "live_capture_screen_png_crop",
                json!({
                    "windowId": wid,
                    "runOcr": false,
                    "format": "png",
                    "crop": { "x": 0.1, "y": 0.1, "width": 0.5, "height": 0.5 }
                }),
            ),
            (
                "live_capture_screen_ocr",
                json!({ "windowId": wid, "runOcr": true, "maxWidth": 1280 }),
            ),
            (
                "live_capture_screen_ax",
                json!({ "windowId": wid, "runOcr": false, "includeAxText": true, "maxWidth": 1280 }),
            ),
        ];

        for (idx, (metric_name, args)) in variants.into_iter().enumerate() {
            let mut times = Vec::with_capacity(cap_iters);
            let mut sizes = Vec::with_capacity(cap_iters);
            for iter in 0..cap_iters {
                let (_, ms, bytes) = http_mcp_call(
                    client,
                    &base_url,
                    token,
                    100 + (idx * 20 + iter) as u64,
                    "tools/call",
                    json!({ "name": "capture_screen", "arguments": args }),
                )
                .await;
                times.push(ms);
                sizes.push(bytes);
            }
            metrics.insert(metric_name.to_string(), summarize_samples(&times, &sizes));
        }
    } else {
        eprintln!("(live capture_screen skipped: no visible >=300x200 window available)");
    }

    server_handle.abort();
}

fn print_human_report(report: &BenchmarkReport, baseline: Option<&BenchmarkReport>) -> bool {
    let mut had_regression = false;
    println!(
        "\nBugle MCP Benchmark ({}, {}/{}, git={}, corpus={} rows, iters={})",
        report.profile,
        report.os,
        report.arch,
        report.git_head.as_deref().unwrap_or("unknown"),
        report.corpus_rows,
        report.iterations
    );

    let schema_note = if let Some(base) = baseline {
        let growth = if base.schema.tools_list_bytes > 0 {
            (report.schema.tools_list_bytes as f64 - base.schema.tools_list_bytes as f64)
                / base.schema.tools_list_bytes as f64
        } else {
            0.0
        };
        if growth > SCHEMA_GROWTH_THRESHOLD {
            had_regression = true;
            format!(" [REGRESSION {:+.1}%]", growth * 100.0)
        } else {
            format!(" [{:+.1}% vs baseline]", growth * 100.0)
        }
    } else {
        String::new()
    };
    println!(
        "Schema footprint : {} tools | {:.1} KB | ~{} est. tokens{}",
        report.schema.tool_count,
        report.schema.tools_list_bytes as f64 / 1024.0,
        report.schema.estimated_tokens,
        schema_note
    );
    if let Some(overhead) = report.stdio_proxy_overhead_ms {
        println!("Stdio proxy hop  : +{overhead:.2} ms p50 over direct HTTP");
    }

    println!();
    if baseline.is_some() {
        println!(
            "{:<34} {:>5} {:>9} {:>9} {:>9} {:>8} {:>11}  STATUS",
            "METRIC", "CALLS", "P50", "P95", "MAX", "AVG_KB", "DELTA_P95"
        );
        println!("{}", "-".repeat(106));
    } else {
        println!(
            "{:<34} {:>5} {:>9} {:>9} {:>9} {:>8}",
            "METRIC", "CALLS", "P50", "P95", "MAX", "AVG_KB"
        );
        println!("{}", "-".repeat(80));
    }

    for (name, m) in &report.metrics {
        let kb = m.avg_bytes as f64 / 1024.0;
        if let Some(base) = baseline.and_then(|b| b.metrics.get(name)) {
            let diff_ms = m.p95_ms - base.p95_ms;
            let rel = if base.p95_ms > 0.05 {
                diff_ms / base.p95_ms
            } else {
                0.0
            };
            let status = if rel > REGRESSION_REL_THRESHOLD && diff_ms > REGRESSION_ABS_NOISE_FLOOR_MS {
                had_regression = true;
                "REGRESSION"
            } else if rel < -0.15 && diff_ms < -2.0 {
                "FASTER"
            } else {
                "OK"
            };
            println!(
                "{:<34} {:>5} {:>7.2}ms {:>7.2}ms {:>7.2}ms {:>7.1}K {:>+9.1}%  {}",
                name,
                m.calls,
                m.p50_ms,
                m.p95_ms,
                m.max_ms,
                kb,
                rel * 100.0,
                status
            );
        } else {
            println!(
                "{:<34} {:>5} {:>7.2}ms {:>7.2}ms {:>7.2}ms {:>7.1}K",
                name, m.calls, m.p50_ms, m.p95_ms, m.max_ms, kb
            );
        }
    }
    println!();
    had_regression
}

#[tokio::main]
async fn main() {
    let cfg = parse_args();
    let baseline: Option<BenchmarkReport> = cfg.compare_path.as_ref().map(|p| {
        let raw = std::fs::read_to_string(p)
            .unwrap_or_else(|e| panic!("failed to read baseline {}: {e}", p.display()));
        serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("invalid baseline JSON {}: {e}", p.display()))
    });

    let tmp = TempDirGuard::new("bugle-mcp-bench");
    let frames_dir = tmp.0.join("frames");
    std::fs::create_dir_all(&frames_dir).unwrap();
    let store = Arc::new(
        ContextStore::open_persistent(
            tmp.0.join("memory.db"),
            frames_dir.clone(),
            tmp.0.join("latest.json"),
        )
        .expect("open persistent bench store"),
    );

    // Seed realistic synthetic corpus (85% screen snapshots, 15% transcripts) + 6 HD JPEGs.
    let seed_t0 = Instant::now();
    let snap_rows = (cfg.rows * 85) / 100;
    let tx_rows = cfg.rows.saturating_sub(snap_rows);
    let now = Utc::now();

    let mut frame_paths = Vec::with_capacity(6);
    for idx in 0..6u8 {
        let p = frames_dir.join(format!("bench-hd-{idx}.jpg"));
        std::fs::write(&p, synthetic_jpeg_bytes(1280, 720, idx + 10)).unwrap();
        frame_paths.push(p.to_string_lossy().into_owned());
    }

    let filler =
        "Telemetry pipeline metrics dashboard build verification rollout latency budget ";
    for i in 0..snap_rows {
        let app = match i % 3 {
            0 => "Google Chrome",
            1 => "Slack",
            _ => "Orca",
        };
        let url = if app == "Google Chrome" {
            Some(if i % 6 == 0 {
                "https://github.example/acme/service/pulls"
            } else {
                "https://docs.example/engineering/perf"
            })
        } else {
            None
        };
        let kw = if i % 2 == 0 {
            "bugle release checklist"
        } else {
            "quarterly roadmap notes"
        };
        let extra = if i % 5 == 0 {
            "project prs deployment review"
        } else {
            "compiler diagnostics output"
        };
        let body = format!("Entry #{i} {kw} {extra} {}", filler.repeat(3));
        let frame_path = if i < frame_paths.len() {
            Some(frame_paths[i].clone())
        } else {
            None
        };
        store.push_snapshot(synthetic_snapshot(
            app,
            &format!("Workspace Window #{i}"),
            url,
            &body,
            now - ChronoDuration::seconds((i as i64) * 3),
            frame_path,
        ));
    }
    for i in 0..tx_rows {
        store.push_transcript(TranscriptSegment {
            id: Uuid::new_v4(),
            timestamp: now - ChronoDuration::seconds((i as i64) * 7),
            speaker: TranscriptSpeaker::User,
            source: TranscriptSource::Vad,
            text: format!(
                "Voice note #{i} covering bugle release checklist and project prs review"
            ),
            speaker_id: Some("you".to_string()),
            speaker_label: Some("You".to_string()),
            speaker_color: Some(0),
        });
    }
    if !cfg.json_stdout {
        eprintln!(
            "Seeded {} FTS5 rows ({snap_rows} snapshots, {tx_rows} transcripts) in {:.2}s",
            cfg.rows,
            seed_t0.elapsed().as_secs_f64()
        );
    }

    let cards = Arc::new(RwLock::new(Vec::new()));
    let (tx, _rx) = broadcast::channel(64);
    let token = "bench-mcp-token";
    let state = BusServerState::new(token.to_string(), store, cards, tx, None)
        .with_window_capture_callbacks(
            Arc::new(|| {
                Ok((0..24)
                    .map(|idx| VisibleWindowInfo {
                        window_id: 4000 + idx,
                        pid: 8000 + idx,
                        app_name: if idx % 2 == 0 {
                            "Google Chrome".to_string()
                        } else {
                            "Slack".to_string()
                        },
                        window_title: format!("Synthetic Window #{idx}"),
                        url: (idx % 2 == 0)
                            .then(|| format!("https://github.example/acme/service/pull/{idx}")),
                        width: 1440,
                        height: 900,
                        is_primary_display: idx == 0,
                        is_focused: idx == 0,
                        ..Default::default()
                    })
                    .collect())
            }),
            Arc::new(|_| Err(anyhow::anyhow!("unused in synthetic bench"))),
        );

    let (addr, server_handle) = start_local_server(0, state).await.expect("start bench server");
    let base_url = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap();

    // Measure tools/list schema footprint
    let (tools_val, _, tools_bytes) =
        http_mcp_call(&client, &base_url, token, 1, "tools/list", json!({})).await;
    let tool_count = tools_val
        .pointer("/result/tools")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let schema = SchemaFootprint {
        tool_count,
        tools_list_bytes: tools_bytes,
        estimated_tokens: tools_bytes / 4,
    };

    // Warm caches once before sampling
    let _ = http_mcp_call(
        &client,
        &base_url,
        token,
        2,
        "tools/call",
        json!({ "name": "list_visible_windows", "arguments": {} }),
    )
    .await;
    let _ = http_mcp_call(
        &client,
        &base_url,
        token,
        3,
        "tools/call",
        json!({ "name": "search_memory", "arguments": { "query": "bugle", "limit": 20 } }),
    )
    .await;

    let mut metrics: BTreeMap<String, MetricSummary> = BTreeMap::new();
    let mut req_id = 100u64;

    let http_workloads: [(&str, &str, Value, usize); 9] = [
        ("http_ping", "ping", json!({}), cfg.iters),
        ("tools_list", "tools/list", json!({}), cfg.iters),
        (
            "get_current_context",
            "tools/call",
            json!({ "name": "get_current_context", "arguments": { "includeImage": false } }),
            cfg.iters,
        ),
        (
            "list_visible_windows_warm",
            "tools/call",
            json!({ "name": "list_visible_windows", "arguments": { "limit": 25 } }),
            cfg.iters,
        ),
        (
            "search_memory_broad",
            "tools/call",
            json!({ "name": "search_memory", "arguments": { "query": "bugle", "limit": 20 } }),
            cfg.iters,
        ),
        (
            "search_memory_phrase",
            "tools/call",
            json!({ "name": "search_memory", "arguments": { "query": "project prs deployment", "limit": 20 } }),
            cfg.iters,
        ),
        (
            "search_memory_domain",
            "tools/call",
            json!({ "name": "search_memory", "arguments": { "query": "bugle", "domain": "github.example", "limit": 20 } }),
            cfg.iters,
        ),
        (
            "get_timeline",
            "tools/call",
            json!({ "name": "get_timeline", "arguments": { "sinceMinutes": 60, "limit": 30 } }),
            cfg.iters,
        ),
        (
            "get_recent_moments_contact_sheet",
            "tools/call",
            json!({
                "name": "get_recent_moments",
                "arguments": { "secondsAgoEnd": 30, "contactSheet": true, "includeTopImages": 2 }
            }),
            cfg.iters.clamp(3, 5),
        ),
    ];

    for (name, method, params, runs) in http_workloads {
        let mut times = Vec::with_capacity(runs);
        let mut sizes = Vec::with_capacity(runs);
        for _ in 0..runs {
            req_id += 1;
            let (_, ms, bytes) =
                http_mcp_call(&client, &base_url, token, req_id, method, params.clone()).await;
            times.push(ms);
            sizes.push(bytes);
        }
        metrics.insert(name.to_string(), summarize_samples(&times, &sizes));
    }

    // Stdio proxy benchmarks (using real compiled `bugle-mcp` binary)
    if let Some(ref bin) = cfg.stdio_bin {
        bench_stdio_proxy(bin, addr.port(), token, cfg.iters, &mut metrics).await;
    }

    server_handle.abort();

    // Optional live macOS / desktop benchmark
    if cfg.live {
        bench_live_desktop(&client, cfg.iters, &mut metrics).await;
    }

    let stdio_proxy_overhead_ms = match (metrics.get("stdio_ping"), metrics.get("http_ping")) {
        (Some(sp), Some(hp)) => Some(round2((sp.p50_ms - hp.p50_ms).max(0.0))),
        _ => None,
    };

    let report = BenchmarkReport {
        schema_version: BENCH_SCHEMA_VERSION,
        timestamp: Utc::now().to_rfc3339(),
        git_head: git_short_head(),
        profile: if cfg!(debug_assertions) {
            "debug".to_string()
        } else {
            "release".to_string()
        },
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        corpus_rows: cfg.rows,
        iterations: cfg.iters,
        live_included: cfg.live,
        schema,
        stdio_proxy_overhead_ms,
        metrics,
    };

    if let Some(ref path) = cfg.save_path {
        let pretty = serde_json::to_string_pretty(&report).expect("serialize benchmark JSON");
        std::fs::write(path, pretty)
            .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
    }

    let had_regression = if cfg.json_stdout {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).expect("serialize JSON")
        );
        baseline.is_some_and(|base| {
            report.metrics.iter().any(|(k, m)| {
                base.metrics.get(k).is_some_and(|b| {
                    let diff = m.p95_ms - b.p95_ms;
                    b.p95_ms > 0.05
                        && (diff / b.p95_ms) > REGRESSION_REL_THRESHOLD
                        && diff > REGRESSION_ABS_NOISE_FLOOR_MS
                })
            })
        })
    } else {
        print_human_report(&report, baseline.as_ref())
    };

    if cfg.fail_on_regression && had_regression {
        eprintln!("MCP benchmark detected a latency or schema regression against baseline.");
        std::process::exit(1);
    }
}
