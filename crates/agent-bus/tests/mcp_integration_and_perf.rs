//! End-to-end MCP HTTP/JSON-RPC integration tests and latency regression benchmarks.
//!
//! - Runs against a real loopback `agent_bus::start_local_server` backed by a real persistent
//!   SQLite `ContextStore` (FTS5 + snapshots + transcripts + `mcp_tool_events` telemetry).
//! - All default tests are 100% synthetic, deterministic, and safe for CI (`cargo t`).
//! - The `#[ignore]` macOS benchmark exercises real live WindowServer + Chrome/Safari bulk
//!   AppleScript tab enumeration (`pnpm test:mcp:live`).

use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use agent_bus::{
    mcp_registered_tool_names, start_local_server, BusServerState, TargetedWindowCaptureResult,
};
use chrono::{Duration as ChronoDuration, Utc};
use context_engine::ContextStore;
use image::codecs::jpeg::JpegEncoder;
use image::{Rgb, RgbImage};
use parking_lot::RwLock;
use perception::CapturedFrame;
use serde_json::{json, Value};
use shared_types::{
    ActiveWindowInfo, BrowserTabInfo, ContextSnapshot, TranscriptSegment, TranscriptSource,
    TranscriptSpeaker, VisibleWindowInfo,
};
use tokio::sync::broadcast;
use uuid::Uuid;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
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
            bundle_id: Some(format!("com.example.{}", app_name.to_lowercase().replace(' ', ""))),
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

async fn mcp_call(
    client: &reqwest::Client,
    base_url: &str,
    token: &str,
    id: u64,
    method: &str,
    params: Value,
) -> (Value, Duration) {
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
        .expect("POST /mcp succeeded");
    let elapsed = t0.elapsed();
    assert_eq!(
        resp.status(),
        reqwest::StatusCode::OK,
        "unexpected HTTP status for {method}"
    );
    let val: Value = resp.json().await.expect("parse MCP JSON-RPC response");
    assert_eq!(val["id"], json!(id));
    (val, elapsed)
}

async fn mcp_tool_call(
    client: &reqwest::Client,
    base_url: &str,
    token: &str,
    id: u64,
    tool_name: &str,
    arguments: Value,
) -> (Value, Duration) {
    mcp_call(
        client,
        base_url,
        token,
        id,
        "tools/call",
        json!({ "name": tool_name, "arguments": arguments }),
    )
    .await
}

fn parse_tool_text_json(resp: &Value) -> Value {
    assert!(
        resp.get("error").is_none(),
        "unexpected JSON-RPC error: {resp}"
    );
    let text = resp
        .pointer("/result/content/0/text")
        .and_then(Value::as_str)
        .expect("expected first content block to be text");
    serde_json::from_str(text)
        .unwrap_or_else(|e| panic!("tool text was not valid JSON: {e}; raw={text}"))
}

fn percentile_ms(samples: &mut [f64], pct: f64) -> f64 {
    assert!(!samples.is_empty());
    samples.sort_by(|a, b| a.total_cmp(b));
    let idx = ((samples.len() as f64 - 1.0) * pct).round() as usize;
    samples[idx.min(samples.len() - 1)]
}

#[tokio::test]
async fn mcp_http_end_to_end_discovery_capture_memory_and_telemetry() {
    let tmp = TempDirGuard::new("bugle-mcp-e2e");
    let db_path = tmp.0.join("memory.db");
    let frames_dir = tmp.0.join("frames");
    let latest_json = tmp.0.join("latest.json");
    std::fs::create_dir_all(&frames_dir).unwrap();

    let store = Arc::new(
        ContextStore::open_persistent(db_path, frames_dir.clone(), latest_json)
            .expect("open persistent store"),
    );

    // Seed two synthetic snapshots with real JPEG frames on disk + one redacted snapshot + one transcript.
    let now = Utc::now();
    let frame1 = frames_dir.join("snap-1.jpg");
    let frame2 = frames_dir.join("snap-2.jpg");
    let jpeg1 = synthetic_jpeg_bytes(640, 360, 1);
    let jpeg2 = synthetic_jpeg_bytes(640, 360, 2);
    std::fs::write(&frame1, &jpeg1).unwrap();
    std::fs::write(&frame2, &jpeg2).unwrap();

    let mut redacted = ContextSnapshot::redacted(
        ActiveWindowInfo {
            app_name: "1Password".to_string(),
            window_title: "Vault".to_string(),
            ..Default::default()
        },
        "blocked app",
    );
    redacted.timestamp = now - ChronoDuration::seconds(50);
    store.push_snapshot(redacted);

    let snap1 = synthetic_snapshot(
        "Slack",
        "#project-prs — Acme Workspace",
        None,
        "Alex Rivera posted PR #428 checklist for deployment pipeline",
        now - ChronoDuration::seconds(40),
        Some(frame1.to_string_lossy().into_owned()),
    );
    let snap1_id = snap1.id.to_string();
    store.push_snapshot(snap1);

    let snap2 = synthetic_snapshot(
        "Google Chrome",
        "Pull Request #428 · acme/service",
        Some("https://github.example/acme/service/pull/428"),
        "All checks passed on release pipeline and latency benchmark",
        now - ChronoDuration::seconds(15),
        Some(frame2.to_string_lossy().into_owned()),
    );
    store.push_snapshot(snap2);

    store.push_transcript(TranscriptSegment {
        id: Uuid::new_v4(),
        timestamp: now - ChronoDuration::seconds(20),
        speaker: TranscriptSpeaker::User,
        source: TranscriptSource::Vad,
        text: "Let's verify the project-prs deployment checklist before merging".to_string(),
        speaker_id: Some("you".to_string()),
        speaker_label: Some("You".to_string()),
        speaker_color: Some(0),
    });

    let list_calls = Arc::new(AtomicUsize::new(0));
    let list_calls_cb = list_calls.clone();
    let capture_calls = Arc::new(AtomicUsize::new(0));
    let capture_calls_cb = capture_calls.clone();

    let windows_fixture = vec![
        VisibleWindowInfo {
            window_id: 1001,
            pid: 5001,
            app_name: "Orca".to_string(),
            window_title: "acme-service — main".to_string(),
            width: 1920,
            height: 1080,
            is_primary_display: false,
            is_focused: true,
            ..Default::default()
        },
        VisibleWindowInfo {
            window_id: 1002,
            pid: 5002,
            app_name: "Slack".to_string(),
            window_title: "#project-prs — Acme Workspace".to_string(),
            width: 1440,
            height: 900,
            is_primary_display: true,
            ..Default::default()
        },
        VisibleWindowInfo {
            window_id: 1003,
            pid: 5003,
            app_name: "Google Chrome".to_string(),
            window_title: "Pull Request #428 · acme/service".to_string(),
            url: Some("https://github.example/acme/service/pull/428".to_string()),
            width: 1440,
            height: 900,
            is_primary_display: true,
            ..Default::default()
        },
        VisibleWindowInfo {
            window_id: 1004,
            pid: 5004,
            app_name: "1Password".to_string(),
            window_title: "Vault".to_string(),
            width: 900,
            height: 600,
            ..Default::default()
        },
    ];
    let windows_for_list = windows_fixture.clone();
    let windows_for_capture = windows_fixture.clone();

    let tabs_fixture = vec![
        BrowserTabInfo {
            app_name: "Google Chrome".to_string(),
            window_index: 1,
            tab_index: 1,
            title: "Pull Request #428 · acme/service".to_string(),
            url: "https://github.example/acme/service/pull/428".to_string(),
            is_active: true,
            is_private: false,
        },
        BrowserTabInfo {
            app_name: "Google Chrome".to_string(),
            window_index: 1,
            tab_index: 2,
            title: "Local Dev Dashboard".to_string(),
            url: "http://127.0.0.1:4173/dashboard".to_string(),
            is_active: false,
            is_private: false,
        },
    ];

    let cards = Arc::new(RwLock::new(Vec::new()));
    let (tx, _rx) = broadcast::channel(64);
    let token = "mcp-integration-secret-token";
    let state = BusServerState::new(token.to_string(), store.clone(), cards.clone(), tx, None)
        .with_window_capture_callbacks(
            Arc::new(move || {
                list_calls_cb.fetch_add(1, Ordering::SeqCst);
                Ok(windows_for_list.clone())
            }),
            Arc::new(|_| unreachable!("options callback should be preferred")),
        )
        .with_window_capture_with_options_callback(Arc::new(move |selector, image_opts| {
            capture_calls_cb.fetch_add(1, Ordering::SeqCst);
            let target = windows_for_capture
                .iter()
                .find(|w| {
                    selector.window_id.is_some_and(|id| id == w.window_id)
                        || selector
                            .app_name
                            .as_deref()
                            .is_some_and(|a| w.app_name.eq_ignore_ascii_case(a))
                })
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("no matching window"))?;

            if target.app_name == "1Password" {
                let mut redacted_win = target;
                redacted_win.window_title = "[redacted]".to_string();
                return Ok((
                    TargetedWindowCaptureResult {
                        window: redacted_win,
                        timestamp: Utc::now(),
                        ocr_text: String::new(),
                        ax_text: String::new(),
                        screenshot_path: None,
                        screenshot_mime: None,
                        screenshot_width: None,
                        screenshot_height: None,
                        redacted: true,
                        redaction_reason: Some("blocked app".to_string()),
                    },
                    None,
                    false,
                ));
            }

            let raw_rgb = vec![48u8; 320 * 180 * 3];
            let processed =
                agent_bus::image_ops::process_rgb_pixels(&raw_rgb, 320, 180, &image_opts, 80)?;
            let frame = CapturedFrame {
                width: processed.width,
                height: processed.height,
                mime_type: processed.mime_type.clone(),
                bytes: processed.bytes,
                thumb_base64: None,
                image_hash: 0xdead_beef,
                saved_path: None,
                appearance: None,
            };
            let res = TargetedWindowCaptureResult {
                window: target,
                timestamp: Utc::now(),
                ocr_text: if selector.run_ocr {
                    "Alex Rivera: Ready to ship #project-prs".to_string()
                } else {
                    String::new()
                },
                ax_text: String::new(),
                screenshot_path: None,
                screenshot_mime: Some(processed.mime_type),
                screenshot_width: Some(processed.width),
                screenshot_height: Some(processed.height),
                redacted: false,
                redaction_reason: None,
            };
            Ok((res, Some(frame), processed.cropped))
        }))
        .with_browser_tabs_callback(Arc::new(move |_running_apps| tabs_fixture.clone()));

    let (addr, server_handle) = start_local_server(0, state).await.expect("start MCP server");
    let base_url = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();

    // 1. Auth & DNS-rebinding security checks
    let unauth = client
        .post(format!("{base_url}/mcp"))
        .json(&json!({"jsonrpc":"2.0","id":1,"method":"ping"}))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

    let rebind = client
        .post(format!("{base_url}/mcp"))
        .header("Host", "evil.attacker.example")
        .header("Authorization", format!("Bearer {token}"))
        .json(&json!({"jsonrpc":"2.0","id":2,"method":"ping"}))
        .send()
        .await
        .unwrap();
    assert_eq!(rebind.status(), reqwest::StatusCode::FORBIDDEN);

    // 2. initialize + tools/list contract checks
    let (init, _) = mcp_call(
        &client,
        &base_url,
        token,
        10,
        "initialize",
        json!({ "clientInfo": { "name": "mcp-e2e-suite", "version": "1.0" } }),
    )
    .await;
    assert_eq!(
        init.pointer("/result/serverInfo/name").and_then(Value::as_str),
        Some(shared_types::brand::MCP_SERVER_NAME)
    );

    let (tools_resp, _) = mcp_call(&client, &base_url, token, 11, "tools/list", json!({})).await;
    let tools = tools_resp
        .pointer("/result/tools")
        .and_then(Value::as_array)
        .expect("tools array");
    let listed_names: Vec<String> = tools
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str).map(str::to_string))
        .collect();
    for expected in mcp_registered_tool_names() {
        assert!(
            listed_names.contains(&expected),
            "tools/list missing registered tool {expected}"
        );
    }
    for dev_only in [
        "get_runtime_status",
        "get_recent_voice_events",
        "inspect_voice_bundle",
        "get_recent_runtime_logs",
    ] {
        assert!(
            !listed_names.contains(&dev_only.to_string()),
            "default tools/list should hide dev-only tool {dev_only}"
        );
    }
    let tools_payload_bytes = serde_json::to_vec(&tools_resp).unwrap().len();
    assert!(
        tools_payload_bytes < 17_000,
        "default tools/list schema payload regressed above compactness budget: {tools_payload_bytes} bytes"
    );
    let list_win_desc = tools
        .iter()
        .find(|t| t["name"] == "list_visible_windows")
        .and_then(|t| t["description"].as_str())
        .expect("list_visible_windows description");
    assert!(
        list_win_desc.contains("#project-prs") && list_win_desc.contains("capture_screen"),
        "expected connector-fallback discovery example in list_visible_windows description"
    );

    // 3. Connector-fallback discovery (`list_visible_windows`) + 2s cache verification
    let (win_resp, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        12,
        "list_visible_windows",
        json!({ "query": "project-prs", "includeBrowserTabs": true }),
    )
    .await;
    let win_json = parse_tool_text_json(&win_resp);
    assert_eq!(win_json["count"], json!(1));
    assert_eq!(win_json["windows"][0]["appName"], json!("Slack"));
    assert_eq!(win_json["windows"][0]["windowId"], json!(1002));
    assert_eq!(list_calls.load(Ordering::SeqCst), 1);

    // Second call within TTL hits cache without re-invoking OS callback
    let (win_cached, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        13,
        "list_visible_windows",
        json!({ "appName": "Chrome" }),
    )
    .await;
    let win_cached_json = parse_tool_text_json(&win_cached);
    assert_eq!(win_cached_json["count"], json!(1));
    assert_eq!(
        win_cached_json["windows"][0]["url"],
        json!("https://github.example/acme/service/pull/428")
    );
    assert_eq!(list_calls.load(Ordering::SeqCst), 1, "expected cache hit");

    // forceRefresh bypasses cache
    let (_, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        14,
        "list_visible_windows",
        json!({ "forceRefresh": true }),
    )
    .await;
    assert_eq!(list_calls.load(Ordering::SeqCst), 2, "expected forceRefresh bypass");

    // 4. Targeted capture_screen with crop + lossless PNG + privacy redaction
    let (cap_resp, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        15,
        "capture_screen",
        json!({
            "windowId": 1002,
            "runOcr": true,
            "format": "png",
            "crop": { "x": 0.1, "y": 0.1, "width": 0.5, "height": 0.5 }
        }),
    )
    .await;
    let cap_meta = parse_tool_text_json(&cap_resp);
    assert_eq!(cap_meta["window"]["appName"], json!("Slack"));
    assert_eq!(cap_meta["cropped"], json!(true));
    assert!(!cap_meta["redacted"].as_bool().unwrap_or(false));
    assert_eq!(
        cap_resp.pointer("/result/content/1/type"),
        Some(&json!("image"))
    );
    assert_eq!(
        cap_resp.pointer("/result/content/1/mimeType"),
        Some(&json!("image/png"))
    );
    assert_eq!(capture_calls.load(Ordering::SeqCst), 1);

    let (redacted_cap, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        16,
        "capture_screen",
        json!({ "windowId": 1004 }),
    )
    .await;
    let redacted_meta = parse_tool_text_json(&redacted_cap);
    assert_eq!(redacted_meta["redacted"], json!(true));
    assert!(
        redacted_cap.pointer("/result/content/1").is_none(),
        "redacted window capture must not attach image bytes"
    );

    // 5. list_browser_tabs (localhostOnly filter)
    let (tabs_resp, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        17,
        "list_browser_tabs",
        json!({ "localhostOnly": true }),
    )
    .await;
    let tabs_json = parse_tool_text_json(&tabs_resp);
    assert_eq!(tabs_json["count"], json!(1));
    assert_eq!(tabs_json["tabs"][0]["url"], json!("http://127.0.0.1:4173/dashboard"));

    // 6. search_memory, get_timeline, get_current_context, get_recent_moments, get_snapshot_frame
    let (search_resp, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        18,
        "search_memory",
        json!({ "query": "checklist", "limit": 10 }),
    )
    .await;
    let search_json = parse_tool_text_json(&search_resp);
    let hits = search_json["hits"].as_array().expect("hits array");
    assert_eq!(hits.len(), 2, "expected screen + transcript hits (never redacted)");

    let (domain_search, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        19,
        "search_memory",
        json!({ "query": "pipeline", "domain": "github.example", "limit": 10 }),
    )
    .await;
    let domain_hits = parse_tool_text_json(&domain_search)["hits"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(domain_hits.len(), 1);
    assert_eq!(domain_hits[0]["appName"], json!("Google Chrome"));

    let (timeline_resp, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        20,
        "get_timeline",
        json!({ "sinceMinutes": 5, "limit": 10 }),
    )
    .await;
    let timeline_items = parse_tool_text_json(&timeline_resp)["items"]
        .as_array()
        .expect("timeline items")
        .len();
    assert!(timeline_items >= 3);

    let (ctx_resp, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        21,
        "get_current_context",
        json!({ "includeImage": false }),
    )
    .await;
    let ctx_json = parse_tool_text_json(&ctx_resp);
    assert_eq!(ctx_json["snapshot"]["appName"], json!("Google Chrome"));

    let (moments_resp, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        22,
        "get_recent_moments",
        json!({
            "secondsAgoEnd": 90,
            "contactSheet": true,
            "includeTopImages": 2
        }),
    )
    .await;
    let moments_json = parse_tool_text_json(&moments_resp);
    assert_eq!(moments_json["source"], json!("sqlite_snapshots"));
    assert_eq!(moments_json["contactSheetAttached"], json!(true));
    assert_eq!(moments_json["moments"].as_array().unwrap().len(), 2);
    // Content blocks: [0]=JSON text, [1]=contact sheet JPEG, [2..=3]=2 top images
    let content_blocks = moments_resp
        .pointer("/result/content")
        .and_then(Value::as_array)
        .expect("moments content array");
    assert_eq!(content_blocks.len(), 4);

    let (frame_resp, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        23,
        "get_snapshot_frame",
        json!({ "snapshotId": snap1_id }),
    )
    .await;
    assert_eq!(
        frame_resp.pointer("/result/content/1/type"),
        Some(&json!("image"))
    );

    // 7. HUD cards & attention queue lifecycle
    let (card_resp, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        24,
        "push_hud_card",
        json!({ "id": "e2e-card", "title": "Build Green", "markdown": "All checks passed" }),
    )
    .await;
    assert_eq!(parse_tool_text_json(&card_resp)["cardId"], json!("e2e-card"));
    let (_, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        25,
        "dismiss_hud_card",
        json!({ "id": "e2e-card" }),
    )
    .await;
    assert!(cards.read().is_empty());

    let (attn_resp, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        26,
        "push_attention_item",
        json!({
            "title": "PR #428 needs review",
            "appName": "Google Chrome",
            "priority": "ready"
        }),
    )
    .await;
    let attn_id = parse_tool_text_json(&attn_resp)["id"]
        .as_str()
        .unwrap()
        .to_string();
    let (attn_list, _) =
        mcp_tool_call(&client, &base_url, token, 27, "list_attention_items", json!({})).await;
    assert_eq!(
        parse_tool_text_json(&attn_list)["items"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let (_, _) = mcp_tool_call(
        &client,
        &base_url,
        token,
        28,
        "resolve_attention_item",
        json!({ "id": attn_id }),
    )
    .await;

    // 8. Verify SQLite mcp_tool_events telemetry & GET /perf latency reporting
    let events = store
        .list_mcp_tool_events(None, 50)
        .expect("list mcp_tool_events");
    assert!(
        events.len() >= 15,
        "expected persisted mcp_tool_events rows, got {}",
        events.len()
    );
    assert!(events.iter().all(|e| e.ok && e.payload_bytes > 0));
    assert!(events.iter().any(|e| e.tool_name == "list_visible_windows"));
    assert!(events.iter().any(|e| e.tool_name == "capture_screen"));
    assert!(events.iter().any(|e| e.tool_name == "search_memory"));

    let perf_resp: Value = client
        .get(format!("{base_url}/api/perf"))
        .header("Authorization", format!("Bearer {token}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        perf_resp
            .pointer("/mcp/toolLatencies/list_visible_windows/calls")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            >= 3,
        "expected /perf to expose MCP per-tool latency metrics: {perf_resp}"
    );

    server_handle.abort();
}

#[tokio::test]
async fn mcp_http_concurrent_load_handles_parallel_requests_cleanly() {
    let tmp = TempDirGuard::new("bugle-mcp-concurrent");
    let store = Arc::new(
        ContextStore::open_persistent(
            tmp.0.join("memory.db"),
            tmp.0.join("frames"),
            tmp.0.join("latest.json"),
        )
        .expect("open store"),
    );

    let now = Utc::now();
    for i in 0..40 {
        store.push_snapshot(synthetic_snapshot(
            "Google Chrome",
            &format!("Issue #{i}"),
            Some("https://github.example/acme/service"),
            &format!("synthetic sprint backlog item {i} with shared keyword deploy"),
            now - ChronoDuration::seconds(i),
            None,
        ));
    }

    let cards = Arc::new(RwLock::new(Vec::new()));
    let (tx, _rx) = broadcast::channel(64);
    let token = "mcp-concurrent-token";
    let state = BusServerState::new(token.to_string(), store, cards, tx, None)
        .with_window_capture_callbacks(
            Arc::new(|| {
                Ok(vec![VisibleWindowInfo {
                    window_id: 2001,
                    pid: 6001,
                    app_name: "Slack".to_string(),
                    window_title: "#eng-alerts".to_string(),
                    width: 1280,
                    height: 800,
                    is_primary_display: true,
                    ..Default::default()
                }])
            }),
            Arc::new(|_| Err(anyhow::anyhow!("unused"))),
        );

    let (addr, server_handle) = start_local_server(0, state).await.expect("start server");
    let base_url = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();

    let mut tasks = Vec::new();
    for i in 0..8u64 {
        let c = client.clone();
        let u = base_url.clone();
        tasks.push(tokio::spawn(async move {
            let (resp, _) = mcp_tool_call(
                &c,
                &u,
                token,
                100 + i,
                "list_visible_windows",
                json!({ "query": "eng-alerts" }),
            )
            .await;
            let parsed = parse_tool_text_json(&resp);
            assert_eq!(parsed["count"], json!(1));
        }));
    }
    for i in 0..8u64 {
        let c = client.clone();
        let u = base_url.clone();
        tasks.push(tokio::spawn(async move {
            let (resp, _) = mcp_tool_call(
                &c,
                &u,
                token,
                200 + i,
                "search_memory",
                json!({ "query": "deploy", "limit": 10 }),
            )
            .await;
            let parsed = parse_tool_text_json(&resp);
            assert_eq!(parsed["hits"].as_array().unwrap().len(), 10);
        }));
    }

    for task in tasks {
        task.await.expect("concurrent MCP call panicked");
    }
    server_handle.abort();
}

#[tokio::test]
async fn mcp_perf_regression_hot_paths_stay_within_latency_budgets() {
    let tmp = TempDirGuard::new("bugle-mcp-perf");
    let frames_dir = tmp.0.join("frames");
    std::fs::create_dir_all(&frames_dir).unwrap();
    let store = Arc::new(
        ContextStore::open_persistent(
            tmp.0.join("memory.db"),
            frames_dir.clone(),
            tmp.0.join("latest.json"),
        )
        .expect("open perf store"),
    );

    // Seed a realistic corpus: 1,500 multi-paragraph snapshots + 300 transcripts + 4 HD JPEGs.
    let now = Utc::now();
    let mut frame_paths = Vec::new();
    for idx in 0..4u8 {
        let p = frames_dir.join(format!("hd-{idx}.jpg"));
        std::fs::write(&p, synthetic_jpeg_bytes(1280, 720, idx + 10)).unwrap();
        frame_paths.push(p.to_string_lossy().into_owned());
    }

    let filler = "Telemetry pipeline metrics dashboard build status verification rollout latency budget ";
    for i in 0..1_500i64 {
        let is_common = i % 2 == 0;
        let keyword = if is_common {
            "bugle release checklist"
        } else {
            "quarterly roadmap notes"
        };
        let app = if i % 3 == 0 {
            "Google Chrome"
        } else if i % 3 == 1 {
            "Slack"
        } else {
            "Orca"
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
        let frame_path = if i < 4 {
            Some(frame_paths[i as usize].clone())
        } else {
            None
        };
        let body = format!(
            "Item #{i} {keyword} {} {}",
            filler.repeat(4),
            if i % 5 == 0 {
                "slack #project-prs review thread"
            } else {
                "local compiler output"
            }
        );
        store.push_snapshot(synthetic_snapshot(
            app,
            &format!("Workspace Window #{i}"),
            url,
            &body,
            now - ChronoDuration::seconds(i * 2),
            frame_path,
        ));
    }
    for i in 0..300i64 {
        store.push_transcript(TranscriptSegment {
            id: Uuid::new_v4(),
            timestamp: now - ChronoDuration::seconds(i * 5),
            speaker: TranscriptSpeaker::User,
            source: TranscriptSource::Vad,
            text: format!(
                "Voice note {i} discussing bugle release checklist and latency budget targets"
            ),
            speaker_id: Some("you".to_string()),
            speaker_label: Some("You".to_string()),
            speaker_color: Some(0),
        });
    }

    let cards = Arc::new(RwLock::new(Vec::new()));
    let (tx, _rx) = broadcast::channel(64);
    let token = "mcp-perf-token";
    let state = BusServerState::new(token.to_string(), store, cards, tx, None)
        .with_window_capture_callbacks(
            Arc::new(|| {
                Ok((0..20)
                    .map(|idx| VisibleWindowInfo {
                        window_id: 3000 + idx,
                        pid: 7000 + idx,
                        app_name: if idx % 2 == 0 {
                            "Google Chrome".to_string()
                        } else {
                            "Slack".to_string()
                        },
                        window_title: format!("Window #{idx}"),
                        url: (idx % 2 == 0)
                            .then(|| format!("https://github.example/acme/repo/pull/{idx}")),
                        width: 1440,
                        height: 900,
                        is_primary_display: idx == 0,
                        is_focused: idx == 0,
                        ..Default::default()
                    })
                    .collect())
            }),
            Arc::new(|_| Err(anyhow::anyhow!("unused"))),
        );

    let (addr, server_handle) = start_local_server(0, state).await.expect("start perf server");
    let base_url = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .unwrap();

    // Warm caches once before sampling.
    let _ = mcp_tool_call(&client, &base_url, token, 1, "list_visible_windows", json!({})).await;
    let _ = mcp_tool_call(
        &client,
        &base_url,
        token,
        2,
        "search_memory",
        json!({ "query": "bugle", "limit": 20 }),
    )
    .await;

    let mut ctx_ms = Vec::new();
    let mut win_ms = Vec::new();
    let mut search_ms = Vec::new();
    let mut timeline_ms = Vec::new();

    for iter in 0..10u64 {
        let (_, dt) = mcp_tool_call(
            &client,
            &base_url,
            token,
            10 + iter,
            "get_current_context",
            json!({ "includeImage": false }),
        )
        .await;
        ctx_ms.push(dt.as_secs_f64() * 1000.0);

        let (_, dt) = mcp_tool_call(
            &client,
            &base_url,
            token,
            30 + iter,
            "list_visible_windows",
            json!({ "limit": 25 }),
        )
        .await;
        win_ms.push(dt.as_secs_f64() * 1000.0);

        let (resp, dt) = mcp_tool_call(
            &client,
            &base_url,
            token,
            50 + iter,
            "search_memory",
            json!({ "query": "bugle", "limit": 20 }),
        )
        .await;
        assert_eq!(
            parse_tool_text_json(&resp)["hits"].as_array().unwrap().len(),
            20
        );
        search_ms.push(dt.as_secs_f64() * 1000.0);

        let (_, dt) = mcp_tool_call(
            &client,
            &base_url,
            token,
            70 + iter,
            "get_timeline",
            json!({ "sinceMinutes": 60, "limit": 30 }),
        )
        .await;
        timeline_ms.push(dt.as_secs_f64() * 1000.0);
    }

    let (moments_resp, moments_dt) = mcp_tool_call(
        &client,
        &base_url,
        token,
        99,
        "get_recent_moments",
        json!({
            "secondsAgoEnd": 30,
            "contactSheet": true,
            "includeTopImages": 2
        }),
    )
    .await;
    assert_eq!(
        moments_resp
            .pointer("/result/content")
            .and_then(Value::as_array)
            .unwrap()
            .len(),
        4
    );

    let ctx_p95 = percentile_ms(&mut ctx_ms, 0.95);
    let win_p95 = percentile_ms(&mut win_ms, 0.95);
    let search_p95 = percentile_ms(&mut search_ms, 0.95);
    let timeline_p95 = percentile_ms(&mut timeline_ms, 0.95);
    let moments_ms = moments_dt.as_secs_f64() * 1000.0;

    eprintln!(
        "\n[MCP Perf Summary — 1,800 FTS rows, 4 HD JPEGs, loopback HTTP]\n\
         - get_current_context  p95: {ctx_p95:6.2} ms\n\
         - list_visible_windows p95: {win_p95:6.2} ms (warm cache)\n\
         - search_memory        p95: {search_p95:6.2} ms (broad term matching ~1,050 rows)\n\
         - get_timeline         p95: {timeline_p95:6.2} ms\n\
         - get_recent_moments       : {moments_ms:6.2} ms (contactSheet + 2 top images)\n"
    );

    // Generous debug-mode regression guardrails so slow CI runners stay flake-free while
    // immediately catching architectural regressions (e.g. accidental full-table sort or timeout).
    assert!(
        ctx_p95 < 100.0,
        "get_current_context p95 regression: {ctx_p95:.2} ms"
    );
    assert!(
        win_p95 < 50.0,
        "list_visible_windows warm p95 regression: {win_p95:.2} ms"
    );
    assert!(
        search_p95 < 150.0,
        "search_memory FTS5 p95 regression: {search_p95:.2} ms"
    );
    assert!(
        timeline_p95 < 100.0,
        "get_timeline p95 regression: {timeline_p95:.2} ms"
    );
    assert!(
        moments_ms < 2500.0,
        "get_recent_moments contactSheet+topImages regression: {moments_ms:.2} ms"
    );

    server_handle.abort();
}

/// Live macOS OS-level MCP window-discovery + bulk browser-tab benchmark.
/// Run locally with: `pnpm test:mcp:live`
#[cfg(target_os = "macos")]
#[test]
#[ignore = "live macOS WindowServer & running browser benchmark"]
fn mcp_perf_live_macos_browser_tabs_and_window_list_benchmark() {
    let privacy = shared_types::PrivacyConfig::default();

    let t0 = Instant::now();
    let windows_cold = agent_bus::list_visible_windows_with_privacy(&privacy)
        .expect("list_visible_windows_with_privacy cold");
    let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let running_apps: Vec<String> = windows_cold.iter().map(|w| w.app_name.clone()).collect();
    let t1 = Instant::now();
    let tabs_warm = agent_bus::list_browser_tabs_with_privacy(&privacy, &running_apps);
    let tabs_warm_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let windows_warm = agent_bus::list_visible_windows_with_privacy(&privacy)
        .expect("list_visible_windows_with_privacy warm");
    let warm_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let enriched_urls = windows_warm.iter().filter(|w| w.url.is_some()).count();
    eprintln!(
        "\n[Live macOS MCP Benchmark]\n\
         - list_visible_windows_with_privacy (cold): {cold_ms:6.1} ms ({} windows, {} with URLs)\n\
         - list_browser_tabs_with_privacy    (warm): {tabs_warm_ms:6.1} ms ({} tabs)\n\
         - list_visible_windows_with_privacy (warm): {warm_ms:6.1} ms\n",
        windows_cold.len(),
        enriched_urls,
        tabs_warm.len(),
    );

    assert!(
        cold_ms < 800.0,
        "cold list_visible_windows_with_privacy exceeded 800 ms budget: {cold_ms:.1} ms"
    );
    assert!(
        warm_ms < 100.0,
        "warm list_visible_windows_with_privacy exceeded 100 ms budget: {warm_ms:.1} ms"
    );
}
