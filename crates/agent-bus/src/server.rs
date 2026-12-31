use anyhow::Result;
use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use chrono::Utc;
use context_engine::ContextStore;
use futures_util::{SinkExt, StreamExt};
use parking_lot::RwLock;
use perception::{
    list_visible_windows as perception_list_visible_windows, CapturedFrame, DefaultOcrEngine,
    DefaultScreenCapturer, DefaultWindowInspector, OcrEngine, RawWindowCaptureOutcome,
};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};
use shared_types::{
    sanitize_attention_request, AttentionAutoResolve, AttentionFocusTarget, AttentionItem,
    AttentionPriority, AttentionQueueSnapshot, AttentionQueueState, ContextSnapshot,
    HudActionKind, HudActionStyle, HudCard, HudCardAction, HudCardStatus, HudEvent, PrivacyConfig,
    PushAttentionItemRequest, VisibleWindowInfo, WindowCaptureSelector, MAX_HUD_CARDS,
};
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::{broadcast, OwnedSemaphorePermit, Semaphore};
use tower_http::cors::{AllowOrigin, Any, CorsLayer};

pub type CaptureCallback = Arc<
    dyn Fn() -> Result<(shared_types::ContextSnapshot, Option<CapturedFrame>)> + Send + Sync,
>;

pub type ListWindowsCallback = Arc<dyn Fn() -> Result<Vec<VisibleWindowInfo>> + Send + Sync>;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TargetedWindowCaptureResult {
    pub window: VisibleWindowInfo,
    pub timestamp: chrono::DateTime<Utc>,
    #[serde(default)]
    pub ocr_text: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub ax_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenshot_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenshot_mime: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenshot_width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenshot_height: Option<u32>,
    #[serde(default)]
    pub redacted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redaction_reason: Option<String>,
}

const MCP_SLOW_CALL_THRESHOLD_MS: f64 = 500.0;
const MAX_MCP_TOOL_SAMPLES: usize = 32;
const MAX_MCP_SLOW_CALLS: usize = 10;

#[inline]
fn round_tenth_ms(ms: f64) -> f64 {
    (ms * 10.0).round() / 10.0
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct McpToolLatencyStats {
    pub calls: u64,
    #[serde(default)]
    pub error_calls: u64,
    pub avg_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub last_ms: f64,
    pub last_payload_bytes: usize,
    pub slow_calls: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct McpSlowCall {
    pub ts_ms: i64,
    pub tool: String,
    pub duration_ms: f64,
    pub payload_bytes: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PipelinePerfReport {
    pub context_pipeline: context_engine::PipelinePerfSnapshot,
    pub mcp: McpUsageStats,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct McpUsageStats {
    pub total_calls: u64,
    #[serde(default)]
    pub error_calls: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_called_at: Option<chrono::DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_tool: Option<String>,
    #[serde(default)]
    pub tool_counts: std::collections::BTreeMap<String, u64>,
    #[serde(default)]
    pub connected_clients: Vec<String>,
    #[serde(default)]
    pub slow_calls: u64,
    #[serde(default)]
    pub tool_latencies: std::collections::BTreeMap<String, McpToolLatencyStats>,
    #[serde(default)]
    pub recent_slow_calls: Vec<McpSlowCall>,
    #[serde(skip)]
    recent_samples: std::collections::BTreeMap<String, std::collections::VecDeque<f64>>,
    #[serde(skip)]
    last_client: Option<String>,
}

impl McpUsageStats {
    pub fn record_client(&mut self, raw_name: &str) {
        let mut name = raw_name.trim().to_string();
        if name.is_empty() {
            return;
        }
        truncate_chars(&mut name, 64);
        self.last_client = Some(name.clone());
        if !self
            .connected_clients
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(&name))
        {
            if self.connected_clients.len() >= 16 {
                self.connected_clients.remove(0);
            }
            self.connected_clients.push(name);
        }
    }

    pub fn last_client(&self) -> Option<String> {
        self.last_client.clone()
    }

    pub fn record_tool_call_with_metrics(
        &mut self,
        tool_name: &str,
        duration_ms: f64,
        payload_bytes: usize,
    ) {
        self.record_tool_call_outcome(tool_name, duration_ms, payload_bytes, true);
    }

    pub fn record_tool_call_outcome(
        &mut self,
        tool_name: &str,
        duration_ms: f64,
        payload_bytes: usize,
        ok: bool,
    ) {
        let now = Utc::now();
        let rounded_ms = round_tenth_ms(duration_ms.max(0.0));
        self.total_calls = self.total_calls.saturating_add(1);
        if !ok {
            self.error_calls = self.error_calls.saturating_add(1);
        }
        self.last_called_at = Some(now);
        self.last_tool = Some(tool_name.to_string());
        *self.tool_counts.entry(tool_name.to_string()).or_insert(0) += 1;

        let samples = self
            .recent_samples
            .entry(tool_name.to_string())
            .or_default();
        if samples.len() >= MAX_MCP_TOOL_SAMPLES {
            samples.pop_front();
        }
        samples.push_back(rounded_ms);

        let mut sorted: Vec<f64> = samples.iter().copied().collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let sum: f64 = sorted.iter().copied().sum();
        let avg_ms = round_tenth_ms(sum / sorted.len().max(1) as f64);
        let p95_idx = ((sorted.len().saturating_sub(1)) as f64 * 0.95).ceil() as usize;
        let p95_ms = round_tenth_ms(*sorted.get(p95_idx).unwrap_or(&rounded_ms));

        let is_slow = rounded_ms >= MCP_SLOW_CALL_THRESHOLD_MS;
        let entry = self
            .tool_latencies
            .entry(tool_name.to_string())
            .or_default();
        entry.calls = entry.calls.saturating_add(1);
        if !ok {
            entry.error_calls = entry.error_calls.saturating_add(1);
        }
        entry.avg_ms = avg_ms;
        entry.p95_ms = p95_ms;
        entry.max_ms = round_tenth_ms(entry.max_ms.max(rounded_ms));
        entry.last_ms = rounded_ms;
        entry.last_payload_bytes = payload_bytes;
        if is_slow {
            entry.slow_calls = entry.slow_calls.saturating_add(1);
            self.slow_calls = self.slow_calls.saturating_add(1);
            if self.recent_slow_calls.len() >= MAX_MCP_SLOW_CALLS {
                self.recent_slow_calls.remove(0);
            }
            self.recent_slow_calls.push(McpSlowCall {
                ts_ms: now.timestamp_millis(),
                tool: tool_name.to_string(),
                duration_ms: rounded_ms,
                payload_bytes,
            });
        }
    }
}

pub type CaptureActiveOptionsCallback = Arc<
    dyn Fn(bool) -> Result<(shared_types::ContextSnapshot, Option<CapturedFrame>)> + Send + Sync,
>;

pub type VisibleSummaryCallback =
    Arc<dyn Fn() -> Vec<shared_types::VisibleWindowSummary> + Send + Sync>;

pub type DashcamStatusCallback = Arc<dyn Fn() -> shared_types::DashcamStatus + Send + Sync>;

pub type DevVoiceEventsCallback = Arc<
    dyn Fn(u64, Option<i64>, Option<String>, Option<String>, usize) -> Vec<serde_json::Value>
        + Send
        + Sync,
>;

pub type DevVoiceBundleCallback =
    Arc<dyn Fn(String, usize, usize) -> Option<serde_json::Value> + Send + Sync>;

pub type DevRuntimeLogsCallback = Arc<dyn Fn(Option<String>, usize) -> Vec<String> + Send + Sync>;

pub type RuntimeStatusCallback = Arc<dyn Fn() -> serde_json::Value + Send + Sync>;
/// Non-blocking snapshot of active foreground user-interaction reasons (e.g. `"dictation"`,
/// `"voice_stop"`, `"ask_stream"`), reported on localhost `GET /health` so dev hot-swaps never
/// interrupt live speech or an in-flight Ask reply.
pub type ForegroundBusyCallback = Arc<dyn Fn() -> Vec<String> + Send + Sync>;

pub type AttentionSnapshotCallback = Arc<dyn Fn() -> AttentionQueueSnapshot + Send + Sync>;
pub type AttentionUpsertCallback = Arc<
    dyn Fn(PushAttentionItemRequest) -> std::result::Result<AttentionItem, String> + Send + Sync,
>;
pub type AttentionResolveCallback = Arc<dyn Fn(&str) -> bool + Send + Sync>;

pub type CaptureWindowCallback = Arc<
    dyn Fn(WindowCaptureSelector) -> Result<(TargetedWindowCaptureResult, Option<CapturedFrame>)>
        + Send
        + Sync,
>;

/// Single-pass targeted window capture callback that receives MCP `ImageProcessOptions`
/// directly so raw captured pixels are cropped, resized, and encoded once (no JPEG
/// encode -> decode -> re-encode round-trip). Returns `(result, frame, cropped)`.
pub type CaptureWindowWithOptionsCallback = Arc<
    dyn Fn(
            WindowCaptureSelector,
            crate::image_ops::ImageProcessOptions,
        ) -> Result<(TargetedWindowCaptureResult, Option<CapturedFrame>, bool)>
        + Send
        + Sync,
>;

pub type ListBrowserTabsCallback =
    Arc<dyn Fn(&[String]) -> Vec<shared_types::BrowserTabInfo> + Send + Sync>;

/// Lists open, non-incognito browser tabs for the given running apps after filtering
/// through `PrivacyGuard` and scrubbing titles/URLs.
pub fn list_browser_tabs_with_privacy(
    privacy: &PrivacyConfig,
    running_apps: &[String],
) -> Vec<shared_types::BrowserTabInfo> {
    perception::list_open_browser_tabs(running_apps)
        .into_iter()
        .filter(|t| {
            !t.is_private
                && context_engine::PrivacyGuard::check(&t.to_active_window_info(), privacy)
                    .is_none()
        })
        .map(|mut t| {
            if !t.title.is_empty() {
                t.title = shared_types::redact::redact_secrets_and_pii(&t.title);
            }
            t.url = shared_types::redact::redact_url(&t.url);
            t
        })
        .collect()
}

/// Lists visible on-screen windows across all displays after filtering out any window
/// blocked by `PrivacyGuard` so private titles never leak to external agents.
pub fn list_visible_windows_with_privacy(
    privacy: &PrivacyConfig,
) -> Result<Vec<VisibleWindowInfo>> {
    let active = perception::window::inspect_focused_window_basic();
    let mut windows = perception_list_visible_windows(Some(&active))?;
    let running_apps: Vec<String> = windows.iter().map(|w| w.app_name.clone()).collect();
    let raw_tabs = perception::list_open_browser_tabs(&running_apps);
    perception::enrich_visible_windows_with_browser_urls(&mut windows, &raw_tabs);
    Ok(windows
        .into_iter()
        .filter(|w| {
            context_engine::PrivacyGuard::check(&w.to_active_window_info(), privacy).is_none()
        })
        .map(|mut w| {
            if !w.window_title.is_empty() {
                w.window_title = shared_types::redact::redact_secrets_and_pii(&w.window_title);
            }
            if let Some(ref url) = w.url {
                w.url = Some(shared_types::redact::redact_url(url));
            }
            w
        })
        .collect())
}

/// Captures a specific visible window across any display while enforcing `PrivacyGuard`
/// *before* reading any pixels, applying `image_opts` (crop, maxWidth, JPEG/lossless PNG)
/// in a single pass directly on raw RGB pixels with zero intermediate JPEG round-trip.
/// Returns `(result, frame, cropped)`.
pub fn capture_window_with_privacy_and_options(
    selector: &WindowCaptureSelector,
    privacy: &PrivacyConfig,
    enable_ocr: bool,
    snapshot_dir: std::path::PathBuf,
    image_opts: &crate::image_ops::ImageProcessOptions,
) -> Result<(TargetedWindowCaptureResult, Option<CapturedFrame>, bool)> {
    let active = perception::window::inspect_focused_window_basic();
    // When cropping a sub-region, capture up to 2880px (or requested maxWidth, min 1440px)
    // so the cropped output retains Retina clarity before any final resize.
    let capture_max_dim = if image_opts.crop.is_some() {
        image_opts.max_width.unwrap_or(2048).clamp(1440, 2880)
    } else {
        image_opts.max_width.unwrap_or(1440)
    };
    let capturer = DefaultScreenCapturer {
        max_dimension: capture_max_dim,
        jpeg_quality: 80,
        snapshot_dir,
        max_saved_files: usize::MAX,
    };
    let outcome = capturer.capture_window_by_selector_pixels_guarded(selector, Some(&active), |w| {
        context_engine::PrivacyGuard::check(&w.to_active_window_info(), privacy)
    })?;

    match outcome {
        RawWindowCaptureOutcome::Blocked { mut window, reason } => {
            window.window_title = "[redacted]".to_string();
            window.url = None;
            Ok((
                TargetedWindowCaptureResult {
                    window,
                    timestamp: Utc::now(),
                    ocr_text: String::new(),
                    ax_text: String::new(),
                    screenshot_path: None,
                    screenshot_mime: None,
                    screenshot_width: None,
                    screenshot_height: None,
                    redacted: true,
                    redaction_reason: Some(reason),
                },
                None,
                false,
            ))
        }
        RawWindowCaptureOutcome::Captured { mut window, pixels } => {
            let need_tab_enrichment = window.url.is_none() && !window.is_private;
            let want_ax_text = selector.include_ax_text && !window.is_private;
            let ax_max_chars = selector
                .max_text_chars
                .unwrap_or(DEFAULT_MCP_MAX_TEXT_CHARS)
                .clamp(200, 20_000) as i32;
            let app_for_tabs = window.app_name.clone();
            let ax_pid = window.pid;
            let ax_wid = window.window_id;
            let ax_title_hint = window.window_title.clone();
            let (processed_res, saved_path, tabs, extracted_ax) =
                if need_tab_enrichment || want_ax_text {
                    std::thread::scope(|scope| {
                        let tabs_handle = need_tab_enrichment.then(|| {
                            scope.spawn(|| {
                                list_browser_tabs_with_privacy(
                                    privacy,
                                    std::slice::from_ref(&app_for_tabs),
                                )
                            })
                        });
                        let ax_handle = want_ax_text.then(|| {
                            scope.spawn(|| {
                                perception::extract_target_window_ax_text(
                                    ax_pid,
                                    ax_wid,
                                    Some(&ax_title_hint),
                                    1500,
                                    ax_max_chars,
                                    500,
                                )
                            })
                        });
                        let processed_res = crate::image_ops::process_rgb_pixels(
                            &pixels.rgb,
                            pixels.width,
                            pixels.height,
                            image_opts,
                            capturer.jpeg_quality,
                        );
                        let saved_path = processed_res.as_ref().ok().and_then(|processed| {
                            let ext = if processed.mime_type.eq_ignore_ascii_case("image/png") {
                                "png"
                            } else {
                                "jpg"
                            };
                            capturer.save_window_snapshot_bytes(&processed.bytes, ext)
                        });
                        let tabs = tabs_handle
                            .and_then(|h| h.join().ok())
                            .unwrap_or_default();
                        let extracted_ax = ax_handle.and_then(|h| h.join().ok()).flatten();
                        (processed_res, saved_path, tabs, extracted_ax)
                    })
                } else {
                    let processed_res = crate::image_ops::process_rgb_pixels(
                        &pixels.rgb,
                        pixels.width,
                        pixels.height,
                        image_opts,
                        capturer.jpeg_quality,
                    );
                    let saved_path = processed_res.as_ref().ok().and_then(|processed| {
                        let ext = if processed.mime_type.eq_ignore_ascii_case("image/png") {
                            "png"
                        } else {
                            "jpg"
                        };
                        capturer.save_window_snapshot_bytes(&processed.bytes, ext)
                    });
                    (processed_res, saved_path, Vec::new(), None)
                };
            let processed = processed_res?;

            if need_tab_enrichment && !tabs.is_empty() {
                perception::enrich_visible_windows_with_browser_urls(
                    std::slice::from_mut(&mut window),
                    &tabs,
                );
            }
            let ax_text = if let Some(ax) = extracted_ax {
                if window.url.is_none() {
                    if let Some(ax_url) = ax.url {
                        window.url = Some(ax_url);
                    }
                }
                shared_types::redact::redact_secrets_and_pii(&ax.text)
            } else {
                String::new()
            };
            if !window.window_title.is_empty() {
                window.window_title =
                    shared_types::redact::redact_secrets_and_pii(&window.window_title);
            }
            if let Some(ref url) = window.url {
                window.url = Some(shared_types::redact::redact_url(url));
            }
            let ocr_text = if enable_ocr && selector.run_ocr {
                let ocr = DefaultOcrEngine;
                let raw = ocr
                    .extract_text(&processed.bytes)
                    .ok()
                    .flatten()
                    .unwrap_or_default();
                shared_types::redact::redact_secrets_and_pii(&raw)
            } else {
                String::new()
            };
            let frame = CapturedFrame {
                width: processed.width,
                height: processed.height,
                mime_type: processed.mime_type.clone(),
                bytes: processed.bytes,
                thumb_base64: None,
                image_hash: pixels.image_hash,
                saved_path: saved_path.clone(),
                appearance: Some(processed.appearance),
            };
            let result = TargetedWindowCaptureResult {
                window,
                timestamp: Utc::now(),
                ocr_text,
                ax_text,
                screenshot_path: saved_path,
                screenshot_mime: Some(frame.mime_type.clone()),
                screenshot_width: Some(frame.width),
                screenshot_height: Some(frame.height),
                redacted: false,
                redaction_reason: None,
            };
            Ok((result, Some(frame), processed.cropped))
        }
    }
}

/// Captures a specific visible window across any display while enforcing `PrivacyGuard`
/// *before* reading any pixels, plus optional on-device OCR.
pub fn capture_window_with_privacy(
    selector: &WindowCaptureSelector,
    privacy: &PrivacyConfig,
    enable_ocr: bool,
    snapshot_dir: std::path::PathBuf,
) -> Result<(TargetedWindowCaptureResult, Option<CapturedFrame>)> {
    let (res, frame, _) = capture_window_with_privacy_and_options(
        selector,
        privacy,
        enable_ocr,
        snapshot_dir,
        &crate::image_ops::ImageProcessOptions::default(),
    )?;
    Ok((res, frame))
}

const MAX_CARD_ID_CHARS: usize = 128;
const MAX_CARD_TITLE_CHARS: usize = 512;
const MAX_CARD_SUBTITLE_CHARS: usize = 512;
pub(crate) const MAX_CARD_MARKDOWN_BYTES: usize = 128 * 1024;
const MAX_CARD_ACTIONS: usize = 16;
const MAX_WS_CONNECTIONS: usize = 32;
pub(crate) const MAX_WS_FRAME_BYTES: usize = 128 * 1024;
pub(crate) const MAX_WS_MESSAGE_BYTES: usize = 512 * 1024;
const VISIBLE_WINDOWS_CACHE_TTL: Duration = Duration::from_secs(2);
const DEFAULT_MCP_MAX_TEXT_CHARS: usize = 6_000;
const MAX_MCP_TEXT_CHARS: usize = 20_000;

type VisibleWindowsCache = Arc<RwLock<Option<(std::time::Instant, Vec<VisibleWindowInfo>)>>>;

#[derive(Clone)]
pub struct BusServerState {
    /// Live rotatable MCP bearer token (`mcp-token` file). Grants access ONLY to
    /// `/mcp` and legacy context/card/WS endpoints — NEVER to `/api/v1/*` host-control routes.
    pub token: Arc<RwLock<String>>,
    /// Dedicated ephemeral 256-bit host-control token for `/api/v1/*` master endpoints.
    /// Kept strictly in-memory and distinct from `mcp-token` so external MCP clients
    /// cannot register arbitrary tools, type keystrokes, or acquire audio leases.
    pub host_token: String,
    pub store: Arc<ContextStore>,
    pub cards: Arc<RwLock<Vec<HudCard>>>,
    pub attention_queue: Arc<RwLock<AttentionQueueState>>,
    pub attention_active_watches: Arc<AtomicUsize>,
    pub attention_flow_auto_advance: Arc<AtomicBool>,
    pub on_attention_snapshot: Option<AttentionSnapshotCallback>,
    pub on_attention_upsert: Option<AttentionUpsertCallback>,
    pub on_attention_resolve: Option<AttentionResolveCallback>,
    pub events_tx: broadcast::Sender<HudEvent>,
    pub on_capture: CaptureCallback,
    pub on_capture_with_ocr: Option<CaptureActiveOptionsCallback>,
    pub on_list_windows: ListWindowsCallback,
    pub on_list_browser_tabs: ListBrowserTabsCallback,
    pub on_visible_summary: Option<VisibleSummaryCallback>,
    pub on_dashcam_status: Option<DashcamStatusCallback>,
    pub on_dev_voice_events: Option<DevVoiceEventsCallback>,
    pub on_dev_voice_bundle: Option<DevVoiceBundleCallback>,
    pub on_dev_runtime_logs: Option<DevRuntimeLogsCallback>,
    pub on_runtime_status: Option<RuntimeStatusCallback>,
    pub on_foreground_busy: Option<ForegroundBusyCallback>,
    pub on_capture_window: CaptureWindowCallback,
    pub on_capture_window_with_opts: Option<CaptureWindowWithOptionsCallback>,
    pub(crate) visible_windows_cache: VisibleWindowsCache,
    pub clips_dir: Arc<RwLock<Option<String>>>,
    pub mcp_usage: Arc<RwLock<McpUsageStats>>,
    pub git_head: Option<String>,
    pub tool_registry: Arc<hud_sdk::ToolRegistry>,
    pub tool_tokens: Arc<hud_sdk::ToolTokenStore>,
    pub transcription_leases: Arc<hud_sdk::TranscriptionLeaseManager>,
    pub tool_bridge: Arc<crate::tools_api::ToolBusBridge>,
    pub(crate) ws_conn_limit: Arc<Semaphore>,
    pub(crate) capture_lock: Arc<Semaphore>,
    pub(crate) active_tool_ws_counts: Arc<RwLock<std::collections::HashMap<(String, String), usize>>>,
}

impl BusServerState {
    pub fn new(
        token: String,
        store: Arc<ContextStore>,
        cards: Arc<RwLock<Vec<HudCard>>>,
        events_tx: broadcast::Sender<HudEvent>,
        on_capture: Option<CaptureCallback>,
    ) -> Self {
        let capture_cb: CaptureCallback = on_capture.unwrap_or_else(|| {
            let store_clone = store.clone();
            Arc::new(move || {
                let inspector = DefaultWindowInspector;
                let capturer = DefaultScreenCapturer::default();
                let ocr = DefaultOcrEngine;
                let detector = context_engine::ChangeDetector::default();
                let res = context_engine::collect_context_snapshot(
                    &inspector,
                    &capturer,
                    &ocr,
                    &PrivacyConfig::default(),
                    &store_clone,
                    &detector,
                    true,
                    true,
                )?;
                Ok((res.snapshot, res.frame))
            })
        });

        let default_list_windows_cb: ListWindowsCallback =
            Arc::new(|| list_visible_windows_with_privacy(&PrivacyConfig::default()));
        let default_list_browser_tabs_cb: ListBrowserTabsCallback = Arc::new(|running_apps| {
            list_browser_tabs_with_privacy(&PrivacyConfig::default(), running_apps)
        });
        let store_for_win_cap = store.clone();
        let default_capture_window_cb: CaptureWindowCallback = Arc::new(move |selector| {
            capture_window_with_privacy(
                &selector,
                &PrivacyConfig::default(),
                true,
                store_for_win_cap.frames_dir().to_path_buf(),
            )
        });
        let store_for_win_cap_opts = store.clone();
        let default_capture_window_with_opts_cb: CaptureWindowWithOptionsCallback =
            Arc::new(move |selector, image_opts| {
                capture_window_with_privacy_and_options(
                    &selector,
                    &PrivacyConfig::default(),
                    true,
                    store_for_win_cap_opts.frames_dir().to_path_buf(),
                    &image_opts,
                )
            });

        let default_tools_dir = dirs::config_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join(shared_types::brand::APP_SLUG)
            .join("tools");

        Self {
            token: Arc::new(RwLock::new(token)),
            host_token: crate::secrets::generate_random_hex_token(),
            store,
            cards,
            attention_queue: Arc::new(RwLock::new(AttentionQueueState::new())),
            attention_active_watches: Arc::new(AtomicUsize::new(0)),
            attention_flow_auto_advance: Arc::new(AtomicBool::new(false)),
            on_attention_snapshot: None,
            on_attention_upsert: None,
            on_attention_resolve: None,
            events_tx,
            on_capture: capture_cb,
            on_capture_with_ocr: None,
            on_list_windows: default_list_windows_cb,
            on_list_browser_tabs: default_list_browser_tabs_cb,
            on_visible_summary: None,
            on_dashcam_status: None,
            on_dev_voice_events: None,
            on_dev_voice_bundle: None,
            on_dev_runtime_logs: None,
            on_runtime_status: None,
            on_foreground_busy: None,
            on_capture_window: default_capture_window_cb,
            on_capture_window_with_opts: Some(default_capture_window_with_opts_cb),
            visible_windows_cache: Arc::new(RwLock::new(None)),
            clips_dir: Arc::new(RwLock::new(None)),
            mcp_usage: Arc::new(RwLock::new(McpUsageStats::default())),
            git_head: None,
            tool_registry: Arc::new(hud_sdk::ToolRegistry::new(default_tools_dir)),
            tool_tokens: Arc::new(hud_sdk::ToolTokenStore::new()),
            transcription_leases: Arc::new(hud_sdk::TranscriptionLeaseManager::new()),
            tool_bridge: Arc::new(crate::tools_api::ToolBusBridge::default()),
            ws_conn_limit: Arc::new(Semaphore::new(MAX_WS_CONNECTIONS)),
            capture_lock: Arc::new(Semaphore::new(1)),
            active_tool_ws_counts: Arc::new(RwLock::new(std::collections::HashMap::new())),
        }
    }

    pub fn with_shared_token(mut self, token: Arc<RwLock<String>>) -> Self {
        self.token = token;
        self
    }

    pub fn current_token(&self) -> String {
        self.token.read().clone()
    }

    pub fn rotate_token(&self, new_token: String) {
        *self.token.write() = new_token;
    }

    pub fn with_clips_dir(mut self, clips_dir: Arc<RwLock<Option<String>>>) -> Self {
        self.clips_dir = clips_dir;
        self
    }

    pub fn with_mcp_usage(mut self, mcp_usage: Arc<RwLock<McpUsageStats>>) -> Self {
        self.mcp_usage = mcp_usage;
        self
    }

    pub fn with_git_head(mut self, git_head: Option<String>) -> Self {
        self.git_head = git_head;
        self
    }

    pub fn with_attention_queue(
        mut self,
        attention_queue: Arc<RwLock<AttentionQueueState>>,
        attention_active_watches: Arc<AtomicUsize>,
        attention_flow_auto_advance: Arc<AtomicBool>,
    ) -> Self {
        self.attention_queue = attention_queue;
        self.attention_active_watches = attention_active_watches;
        self.attention_flow_auto_advance = attention_flow_auto_advance;
        self
    }

    /// Routes Attention Queue reads and mutations through the host app's single write/enrich/persist
    /// pipeline instead of the standalone in-memory fallback.
    pub fn with_attention_callbacks(
        mut self,
        on_snapshot: AttentionSnapshotCallback,
        on_upsert: AttentionUpsertCallback,
        on_resolve: AttentionResolveCallback,
    ) -> Self {
        self.on_attention_snapshot = Some(on_snapshot);
        self.on_attention_upsert = Some(on_upsert);
        self.on_attention_resolve = Some(on_resolve);
        self
    }

    pub fn attention_snapshot(&self) -> AttentionQueueSnapshot {
        if let Some(ref cb) = self.on_attention_snapshot {
            return cb();
        }
        let active_watches = self.attention_active_watches.load(Ordering::Relaxed);
        let mut snap = self
            .attention_queue
            .write()
            .snapshot(Utc::now(), active_watches);
        snap.flow_auto_advance = self.attention_flow_auto_advance.load(Ordering::Relaxed);
        snap
    }

    pub fn upsert_attention_item(
        &self,
        req: PushAttentionItemRequest,
    ) -> std::result::Result<AttentionItem, String> {
        if let Some(ref cb) = self.on_attention_upsert {
            return cb(req);
        }
        let now = Utc::now();
        let item = sanitize_attention_request(req, now)?;
        let active_watches = self.attention_active_watches.load(Ordering::Relaxed);
        let flow_auto_advance = self.attention_flow_auto_advance.load(Ordering::Relaxed);
        let (saved, snapshot) = {
            let mut guard = self.attention_queue.write();
            let saved = guard.upsert(item, now);
            let mut snapshot = guard.snapshot(now, active_watches);
            snapshot.flow_auto_advance = flow_auto_advance;
            (saved, snapshot)
        };
        let _ = self
            .events_tx
            .send(HudEvent::AttentionQueueUpdated(snapshot));
        Ok(saved)
    }

    pub fn resolve_attention_item(&self, id_or_dedupe_key: &str) -> bool {
        if let Some(ref cb) = self.on_attention_resolve {
            return cb(id_or_dedupe_key);
        }
        let active_watches = self.attention_active_watches.load(Ordering::Relaxed);
        let flow_auto_advance = self.attention_flow_auto_advance.load(Ordering::Relaxed);
        let (removed, snapshot) = {
            let mut guard = self.attention_queue.write();
            let removed = guard.resolve(id_or_dedupe_key);
            let snapshot = if removed {
                let mut s = guard.snapshot(Utc::now(), active_watches);
                s.flow_auto_advance = flow_auto_advance;
                Some(s)
            } else {
                None
            };
            (removed, snapshot)
        };
        if let Some(snapshot) = snapshot {
            let _ = self
                .events_tx
                .send(HudEvent::AttentionQueueUpdated(snapshot));
        }
        removed
    }

    pub fn with_window_capture_callbacks(
        mut self,
        on_list_windows: ListWindowsCallback,
        on_capture_window: CaptureWindowCallback,
    ) -> Self {
        self.on_list_windows = on_list_windows;
        self.on_capture_window = on_capture_window;
        // Clear the default single-pass callback so custom `on_capture_window` callbacks
        // are honored unless `with_window_capture_with_options_callback` is also wired.
        self.on_capture_window_with_opts = None;
        self
    }

    pub fn with_window_capture_with_options_callback(
        mut self,
        on_capture_window_with_opts: CaptureWindowWithOptionsCallback,
    ) -> Self {
        self.on_capture_window_with_opts = Some(on_capture_window_with_opts);
        self
    }

    pub fn with_browser_tabs_callback(
        mut self,
        on_list_browser_tabs: ListBrowserTabsCallback,
    ) -> Self {
        self.on_list_browser_tabs = on_list_browser_tabs;
        self
    }

    pub fn with_active_capture_with_ocr(
        mut self,
        on_capture_with_ocr: CaptureActiveOptionsCallback,
    ) -> Self {
        self.on_capture_with_ocr = Some(on_capture_with_ocr);
        self
    }

    pub fn with_visible_summary_callback(
        mut self,
        on_visible_summary: VisibleSummaryCallback,
    ) -> Self {
        self.on_visible_summary = Some(on_visible_summary);
        self
    }

    pub fn with_dashcam_status_callback(
        mut self,
        on_dashcam_status: DashcamStatusCallback,
    ) -> Self {
        self.on_dashcam_status = Some(on_dashcam_status);
        self
    }

    pub fn with_dev_telemetry_callbacks(
        mut self,
        on_dev_voice_events: DevVoiceEventsCallback,
        on_dev_voice_bundle: DevVoiceBundleCallback,
        on_dev_runtime_logs: DevRuntimeLogsCallback,
        on_runtime_status: RuntimeStatusCallback,
    ) -> Self {
        self.on_dev_voice_events = Some(on_dev_voice_events);
        self.on_dev_voice_bundle = Some(on_dev_voice_bundle);
        self.on_dev_runtime_logs = Some(on_dev_runtime_logs);
        self.on_runtime_status = Some(on_runtime_status);
        self
    }

    pub fn with_foreground_busy_callback(
        mut self,
        on_foreground_busy: ForegroundBusyCallback,
    ) -> Self {
        self.on_foreground_busy = Some(on_foreground_busy);
        self
    }

    pub fn with_tool_bridge(mut self, bridge: Arc<crate::tools_api::ToolBusBridge>) -> Self {
        self.tool_bridge = bridge;
        self
    }

    pub fn with_tool_runtime(
        mut self,
        registry: Arc<hud_sdk::ToolRegistry>,
        tokens: Arc<hud_sdk::ToolTokenStore>,
        leases: Arc<hud_sdk::TranscriptionLeaseManager>,
        bridge: Arc<crate::tools_api::ToolBusBridge>,
    ) -> Self {
        self.tool_registry = registry;
        self.tool_tokens = tokens;
        self.transcription_leases = leases;
        self.tool_bridge = bridge;
        self
    }

    pub fn upsert_card(&self, card: HudCard) -> HudCard {
        self.upsert_card_for_owner(card, None)
            .expect("unrestricted upsert cannot fail ownership check")
    }

    /// Atomically verifies card ownership (when `required_owner` is `Some`) and upserts `card`
    /// under a single `self.cards.write()` lock, preventing TOCTOU overwrites across tools/host.
    /// Returns `None` if an existing card with `card.id` is owned by a different source.
    pub fn upsert_card_for_owner(
        &self,
        card: HudCard,
        required_owner: Option<&str>,
    ) -> Option<HudCard> {
        let evicted_ids: Vec<String> = {
            let mut guard = self.cards.write();
            if let Some(existing) = guard.iter_mut().find(|c| c.id == card.id) {
                if let Some(owner) = required_owner {
                    if existing.source != owner {
                        return None;
                    }
                }
                *existing = card.clone();
                Vec::new()
            } else {
                guard.insert(0, card.clone());
                if guard.len() > MAX_HUD_CARDS {
                    guard.drain(MAX_HUD_CARDS..).map(|c| c.id).collect()
                } else {
                    Vec::new()
                }
            }
        };
        let _ = self
            .events_tx
            .send(HudEvent::CardUpserted(Box::new(card.clone())));
        for evicted_id in evicted_ids {
            let _ = self
                .events_tx
                .send(HudEvent::CardDismissed { card_id: evicted_id });
        }
        Some(card)
    }

    pub fn dismiss_card(&self, card_id: &str) -> bool {
        self.dismiss_card_for_owner(card_id, None)
            .expect("unrestricted dismiss cannot fail ownership check")
    }

    /// Atomically verifies card ownership (when `required_owner` is `Some`) and removes `card_id`
    /// under a single `self.cards.write()` lock. Returns `None` if an existing card with `card_id`
    /// is owned by another source, or `Some(removed)` otherwise.
    pub fn dismiss_card_for_owner(
        &self,
        card_id: &str,
        required_owner: Option<&str>,
    ) -> Option<bool> {
        let removed = {
            let mut guard = self.cards.write();
            if let Some(owner) = required_owner {
                if guard
                    .iter()
                    .find(|c| c.id == card_id)
                    .is_some_and(|c| c.source != owner)
                {
                    return None;
                }
            }
            let before = guard.len();
            guard.retain(|c| c.id != card_id);
            guard.len() < before
        };
        if removed {
            let _ = self.events_tx.send(HudEvent::CardDismissed {
                card_id: card_id.to_string(),
            });
        }
        Some(removed)
    }
}

pub(crate) fn is_allowed_cors_origin(origin: &axum::http::HeaderValue) -> bool {
    let Ok(s) = origin.to_str() else {
        return false;
    };
    let Ok(url) = reqwest::Url::parse(s) else {
        return false;
    };
    if !matches!(url.scheme(), "http" | "https" | "tauri") {
        return false;
    }
    matches!(
        url.host_str(),
        Some("localhost" | "127.0.0.1" | "[::1]" | "tauri.localhost")
    )
}

fn is_allowed_host_header(host: &axum::http::HeaderValue) -> bool {
    let Ok(s) = host.to_str() else {
        return false;
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return false;
    }
    let host_only = if let Some(rest) = trimmed.strip_prefix('[') {
        let Some((inside, after)) = rest.split_once(']') else {
            return false;
        };
        if !after.is_empty() && !after.starts_with(':') {
            return false;
        }
        inside
    } else if let Some((h, _port)) = trimmed.rsplit_once(':') {
        h
    } else {
        trimmed
    };
    matches!(
        host_only.to_ascii_lowercase().as_str(),
        "localhost" | "127.0.0.1" | "::1"
    )
}

async fn check_host_header(req: Request, next: Next) -> Response {
    if let Some(host) = req.headers().get(header::HOST) {
        if !is_allowed_host_header(host) {
            return (StatusCode::FORBIDDEN, "forbidden host").into_response();
        }
        return next.run(req).await;
    }
    if let Some(authority) = req.uri().authority() {
        if let Ok(hv) = axum::http::HeaderValue::from_str(authority.as_str()) {
            if is_allowed_host_header(&hv) {
                return next.run(req).await;
            }
        }
        return (StatusCode::FORBIDDEN, "forbidden host").into_response();
    }
    (StatusCode::BAD_REQUEST, "missing host header").into_response()
}

fn truncate_chars(s: &mut String, max_chars: usize) {
    if s.chars().count() > max_chars {
        if let Some((idx, _)) = s.char_indices().nth(max_chars) {
            s.truncate(idx);
        }
    }
}

pub(crate) fn truncate_bytes_utf8(s: &mut String, max_bytes: usize) {
    if s.len() > max_bytes {
        let mut idx = max_bytes;
        while idx > 0 && !s.is_char_boundary(idx) {
            idx -= 1;
        }
        s.truncate(idx);
    }
}

pub(crate) fn sanitize_and_validate_card(card: &mut HudCard) -> std::result::Result<(), String> {
    let trimmed_id = card.id.trim().to_string();
    if trimmed_id.is_empty() {
        return Err("card id must not be empty".to_string());
    }
    if trimmed_id.chars().count() > MAX_CARD_ID_CHARS {
        return Err(format!("card id exceeds {MAX_CARD_ID_CHARS} characters"));
    }
    card.id = trimmed_id;
    truncate_chars(&mut card.title, MAX_CARD_TITLE_CHARS);
    if let Some(sub) = card.subtitle.as_mut() {
        truncate_chars(sub, MAX_CARD_SUBTITLE_CHARS);
    }
    truncate_bytes_utf8(&mut card.markdown, MAX_CARD_MARKDOWN_BYTES);
    card.actions.truncate(MAX_CARD_ACTIONS);
    for action in &card.actions {
        if matches!(action.kind, HudActionKind::RunWebhook) {
            let raw = action
                .payload
                .as_deref()
                .ok_or_else(|| "webhook action missing URL payload".to_string())?;
            validate_webhook_url(raw).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub fn build_router(state: BusServerState) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(|origin, _| {
            is_allowed_cors_origin(origin)
        }))
        .allow_methods(Any)
        .allow_headers(Any);

    Router::new()
        .route("/health", get(health_handler))
        .route("/api/context", get(get_context_handler))
        .route("/api/context/history", get(get_context_history_handler))
        .route("/api/cards", get(list_cards_handler).post(push_card_handler))
        .route("/api/cards/{id}", delete(delete_card_handler))
        .route(
            "/api/attention",
            get(list_attention_handler).post(push_attention_handler),
        )
        .route("/api/attention/{id}", delete(delete_attention_handler))
        .route("/api/mcp/stats", get(get_mcp_stats_handler))
        .route("/api/mcp/analytics", get(get_mcp_analytics_handler))
        .route("/api/perf", get(get_perf_handler))
        .route("/mcp", post(mcp_handler))
        .route("/ws", get(ws_handler))
        .merge(crate::tools_api::tool_api_router())
        .layer(middleware::from_fn(check_host_header))
        .layer(cors)
        .with_state(state)
}

pub async fn serve_local_server(port: u16, state: BusServerState) -> Result<()> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let bound = listener.local_addr()?;
    let router = build_router(state);
    tracing::info!(%bound, app = shared_types::brand::APP_NAME, "started local MCP + WebSocket server");
    axum::serve(listener, router).await?;
    Ok(())
}

pub async fn start_local_server(
    port: u16,
    state: BusServerState,
) -> Result<(SocketAddr, tokio::task::JoinHandle<()>)> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let bound = listener.local_addr()?;
    let router = build_router(state);

    let handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::error!(%err, "local agent-bus server exited with error");
        }
    });

    tracing::info!(%bound, app = shared_types::brand::APP_NAME, "started local MCP + WebSocket server");
    Ok((bound, handle))
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_auth(headers: &HeaderMap, query_token: Option<&str>, expected: &str) -> bool {
    if expected.is_empty() {
        // Fail closed: never allow unauthenticated access if token is missing/empty.
        return false;
    }
    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        if let Some(bearer) = auth
            .strip_prefix("Bearer ")
            .or_else(|| auth.strip_prefix("bearer "))
        {
            if constant_time_eq(bearer.trim().as_bytes(), expected.as_bytes()) {
                return true;
            }
        }
    }
    if let Some(tok) = query_token {
        if constant_time_eq(tok.as_bytes(), expected.as_bytes()) {
            return true;
        }
    }
    false
}

async fn health_handler(State(state): State<BusServerState>) -> impl IntoResponse {
    let busy_reasons = state
        .on_foreground_busy
        .as_ref()
        .map(|cb| cb())
        .unwrap_or_default();
    Json(json!({
        "ok": true,
        "service": format!("{}-agent-bus", shared_types::brand::APP_SLUG),
        "version": env!("CARGO_PKG_VERSION"),
        "busy": !busy_reasons.is_empty(),
        "busyReasons": busy_reasons,
    }))
}

/// Strips large base64 thumbnail blobs from snapshots returned over text-oriented MCP/REST
/// endpoints to prevent megabyte-scale JSON responses and LLM token waste.
pub(crate) fn strip_snapshot_thumb(mut snap: ContextSnapshot) -> ContextSnapshot {
    snap.screenshot_thumb_base64 = None;
    snap
}

#[inline]
fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len()
        && s.is_char_boundary(prefix.len())
        && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

fn lean_snapshot_text(snap: &ContextSnapshot, max_chars: usize) -> (String, bool) {
    if snap.redacted || max_chars == 0 {
        return (String::new(), false);
    }
    let source = if !snap.combined_text.trim().is_empty() {
        snap.combined_text.as_str()
    } else if let Some(ax) = snap.ax_text.as_deref().filter(|s| !s.trim().is_empty()) {
        ax
    } else {
        snap.ocr_text
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_default()
    };

    // Single-pass streaming filter + char-capped copy: avoids per-line `to_ascii_lowercase()`,
    // `Vec<&str>`, `join("\n")`, and second `format!` allocation, and exits early once
    // `max_chars` is exceeded by any non-whitespace character.
    let mut out = String::with_capacity(max_chars.min(source.len()).saturating_add(4));
    let mut started = false;
    let mut char_count = 0usize;
    let mut truncated = false;

    'lines: for line in source.lines() {
        let trimmed = line.trim();
        if starts_with_ignore_ascii_case(trimmed, "active app:")
            || starts_with_ignore_ascii_case(trimmed, "window:")
            || starts_with_ignore_ascii_case(trimmed, "url:")
        {
            continue;
        }

        let segment = if !started {
            let s = line.trim_start();
            if s.is_empty() {
                continue;
            }
            started = true;
            s
        } else {
            if char_count < max_chars {
                out.push('\n');
                char_count += 1;
            }
            line
        };

        if char_count < max_chars {
            let remaining = max_chars - char_count;
            if segment.is_ascii() {
                if segment.len() <= remaining {
                    out.push_str(segment);
                    char_count += segment.len();
                } else {
                    out.push_str(&segment[..remaining]);
                    char_count = max_chars;
                    if !segment[remaining..].trim().is_empty() {
                        truncated = true;
                        break 'lines;
                    }
                }
            } else if segment.len() <= remaining {
                // UTF-8 byte length is an upper bound on char count, so the whole line fits.
                out.push_str(segment);
                char_count += segment.chars().count();
            } else {
                let mut iter = segment.char_indices();
                let mut end_byte = segment.len();
                let mut filled = false;
                for _ in 0..remaining {
                    if let Some((idx, ch)) = iter.next() {
                        end_byte = idx + ch.len_utf8();
                        char_count += 1;
                    } else {
                        filled = true;
                        break;
                    }
                }
                out.push_str(&segment[..end_byte]);
                if !filled && !segment[end_byte..].trim().is_empty() {
                    truncated = true;
                    break 'lines;
                }
            }
        } else if !trimmed.is_empty() {
            truncated = true;
            break 'lines;
        }
    }

    let trimmed_len = out.trim_end().len();
    out.truncate(trimmed_len);
    if truncated {
        out.push('…');
        (out, true)
    } else {
        (out, false)
    }
}

fn lean_snapshot_json(snap: &ContextSnapshot, max_text_chars: usize) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("id".into(), json!(snap.id));
    obj.insert("timestamp".into(), json!(snap.timestamp));
    obj.insert("appName".into(), json!(snap.window.app_name));
    obj.insert("windowTitle".into(), json!(snap.window.window_title));
    if let Some(url) = snap.window.url.as_deref().filter(|u| !u.trim().is_empty()) {
        obj.insert("url".into(), json!(url));
    }
    if let Some(label) = snap
        .window
        .context_label
        .as_deref()
        .filter(|l| !l.trim().is_empty())
    {
        obj.insert("contextLabel".into(), json!(label));
    }
    if snap.redacted {
        obj.insert("redacted".into(), json!(true));
        if let Some(reason) = snap.redaction_reason.as_deref() {
            obj.insert("redactionReason".into(), json!(reason));
        }
        return Value::Object(obj);
    }
    if let Some(path) = snap.screenshot_path.as_deref() {
        obj.insert("screenshotPath".into(), json!(path));
    }
    if let Some(w) = snap.screenshot_width {
        obj.insert("screenshotWidth".into(), json!(w));
    }
    if let Some(h) = snap.screenshot_height {
        obj.insert("screenshotHeight".into(), json!(h));
    }
    let (text, truncated) = lean_snapshot_text(snap, max_text_chars);
    if !text.is_empty() {
        obj.insert("text".into(), json!(text));
    }
    if truncated {
        obj.insert("textTruncated".into(), json!(true));
    }
    Value::Object(obj)
}

fn lean_history_item_json(snap: &ContextSnapshot) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("id".into(), json!(snap.id));
    obj.insert("timestamp".into(), json!(snap.timestamp));
    obj.insert("appName".into(), json!(snap.window.app_name));
    obj.insert("windowTitle".into(), json!(snap.window.window_title));
    if let Some(url) = snap.window.url.as_deref().filter(|u| !u.trim().is_empty()) {
        obj.insert("url".into(), json!(url));
    }
    if let Some(label) = snap
        .window
        .context_label
        .as_deref()
        .filter(|l| !l.trim().is_empty())
    {
        obj.insert("contextLabel".into(), json!(label));
    }
    if snap.redacted {
        obj.insert("redacted".into(), json!(true));
        obj.insert("excerpt".into(), json!("[Redacted by PrivacyGuard]"));
    } else {
        let excerpt = context_engine::clean_screen_excerpt(&snap.combined_text, 220);
        if !excerpt.is_empty() {
            obj.insert("excerpt".into(), json!(excerpt));
        }
        if let Some(path) = snap.screenshot_path.as_deref() {
            obj.insert("screenshotPath".into(), json!(path));
            obj.insert("hasScreenshot".into(), json!(true));
        }
    }
    Value::Object(obj)
}

fn lean_transcript_json(seg: &shared_types::TranscriptSegment) -> Value {
    json!({
        "id": seg.id,
        "timestamp": seg.timestamp,
        "speaker": seg.display_speaker(),
        "text": seg.text,
    })
}

fn lean_visible_window_json(w: &VisibleWindowInfo) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("windowId".into(), json!(w.window_id));
    obj.insert("appName".into(), json!(w.app_name));
    obj.insert("windowTitle".into(), json!(w.window_title));
    if let Some(url) = w.url.as_deref().filter(|u| !u.trim().is_empty()) {
        obj.insert("url".into(), json!(url));
    }
    if let Some(disp) = w.display_name.as_deref().filter(|d| !d.trim().is_empty()) {
        obj.insert("displayName".into(), json!(disp));
    }
    obj.insert("isPrimaryDisplay".into(), json!(w.is_primary_display));
    if w.is_focused {
        obj.insert("isFocused".into(), json!(true));
    }
    obj.insert("width".into(), json!(w.width));
    obj.insert("height".into(), json!(w.height));
    Value::Object(obj)
}

fn lean_targeted_capture_json(result: &TargetedWindowCaptureResult, max_text_chars: usize) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("window".into(), lean_visible_window_json(&result.window));
    obj.insert("timestamp".into(), json!(result.timestamp));
    if result.redacted {
        obj.insert("redacted".into(), json!(true));
        if let Some(reason) = result.redaction_reason.as_deref() {
            obj.insert("redactionReason".into(), json!(reason));
        }
        return Value::Object(obj);
    }
    if let Some(path) = result.screenshot_path.as_deref() {
        obj.insert("screenshotPath".into(), json!(path));
    }
    if let Some(w) = result.screenshot_width {
        obj.insert("screenshotWidth".into(), json!(w));
    }
    if let Some(h) = result.screenshot_height {
        obj.insert("screenshotHeight".into(), json!(h));
    }
    let trimmed = result.ocr_text.trim();
    if !trimmed.is_empty() && max_text_chars > 0 {
        let mut chars = trimmed.chars();
        let taken: String = chars.by_ref().take(max_text_chars).collect();
        if chars.next().is_some() {
            obj.insert("ocrText".into(), json!(format!("{}…", taken.trim_end())));
            obj.insert("textTruncated".into(), json!(true));
        } else {
            obj.insert("ocrText".into(), json!(taken));
        }
    }
    let ax_trimmed = result.ax_text.trim();
    if !ax_trimmed.is_empty() && max_text_chars > 0 {
        let mut chars = ax_trimmed.chars();
        let taken: String = chars.by_ref().take(max_text_chars).collect();
        if chars.next().is_some() {
            obj.insert("axText".into(), json!(format!("{}…", taken.trim_end())));
            obj.insert("textTruncated".into(), json!(true));
        } else {
            obj.insert("axText".into(), json!(taken));
        }
    }
    Value::Object(obj)
}

async fn get_context_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.current_token()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }
    Json(json!({
        "latest": state.store.latest_snapshot().map(strip_snapshot_thumb),
        "recentTranscripts": state.store.recent_transcripts(10),
    }))
    .into_response()
}

#[derive(Deserialize)]
struct HistoryQuery {
    limit: Option<usize>,
}

async fn get_context_history_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    Query(q): Query<HistoryQuery>,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.current_token()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }
    let limit = q.limit.unwrap_or(10).min(50);
    let store = state.store.clone();
    let (snapshots, transcripts) = match tokio::task::spawn_blocking(move || {
        let snapshots: Vec<ContextSnapshot> = store
            .list_snapshots(limit)
            .into_iter()
            .map(strip_snapshot_thumb)
            .collect();
        let transcripts = store.recent_transcripts(limit);
        (snapshots, transcripts)
    })
    .await
    {
        Ok(pair) => pair,
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("history query failed: {err}") })),
            )
                .into_response();
        }
    };
    Json(json!({
        "snapshots": snapshots,
        "transcripts": transcripts,
    }))
    .into_response()
}

async fn list_cards_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.current_token()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }
    let cards = state.cards.read().clone();
    Json(json!({ "cards": cards })).into_response()
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PushCardBody {
    id: Option<String>,
    title: String,
    subtitle: Option<String>,
    markdown: String,
    source: Option<String>,
    status: Option<HudCardStatus>,
    actions: Option<Vec<HudCardAction>>,
}

async fn push_card_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.current_token()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }
    let body: PushCardBody = match serde_json::from_slice(&raw_body) {
        Ok(b) => b,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("invalid card payload: {err}") })),
            )
                .into_response();
        }
    };
    let mut card = HudCard::new(
        body.title,
        body.subtitle,
        body.markdown,
        body.source.unwrap_or_else(|| "external-agent".to_string()),
        body.status.unwrap_or(HudCardStatus::Info),
    );
    if let Some(id) = body.id {
        card.id = id;
    }
    if let Some(actions) = body.actions {
        card.actions = actions;
    }
    if let Err(err) = sanitize_and_validate_card(&mut card) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("invalid card payload: {err}") })),
        )
            .into_response();
    }
    let saved = state.upsert_card(card);
    (StatusCode::CREATED, Json(saved)).into_response()
}

async fn delete_card_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.current_token()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }
    let removed = state.dismiss_card(&id);
    Json(json!({ "removed": removed })).into_response()
}

async fn list_attention_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.current_token()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }
    Json(state.attention_snapshot()).into_response()
}

async fn push_attention_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.current_token()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }
    let req: PushAttentionItemRequest = match serde_json::from_slice(&raw_body) {
        Ok(b) => b,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("invalid attention payload: {err}") })),
            )
                .into_response();
        }
    };
    match state.upsert_attention_item(req) {
        Ok(saved) => (StatusCode::CREATED, Json(saved)).into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("invalid attention payload: {err}") })),
        )
            .into_response(),
    }
}

async fn delete_attention_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.current_token()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }
    let removed = state.resolve_attention_item(&id);
    Json(json!({ "removed": removed })).into_response()
}

#[derive(Deserialize)]
struct WsQuery {
    token: Option<String>,
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<BusServerState>,
    headers: HeaderMap,
    Query(q): Query<WsQuery>,
) -> impl IntoResponse {
    if let Some(origin) = headers.get(header::ORIGIN) {
        if !is_allowed_cors_origin(origin) {
            return (StatusCode::FORBIDDEN, "forbidden origin").into_response();
        }
    }
    let expected = state.current_token();
    if !check_auth(&headers, q.token.as_deref(), &expected) {
        return (StatusCode::UNAUTHORIZED, "unauthorized").into_response();
    }
    let Ok(permit) = state.ws_conn_limit.clone().try_acquire_owned() else {
        return (StatusCode::SERVICE_UNAVAILABLE, "too many websocket connections").into_response();
    };
    ws.max_frame_size(MAX_WS_FRAME_BYTES)
        .max_message_size(MAX_WS_MESSAGE_BYTES)
        .on_upgrade(move |socket| handle_ws_client(socket, state, expected, permit))
}

async fn handle_ws_client(
    socket: WebSocket,
    state: BusServerState,
    presented_token: String,
    _permit: OwnedSemaphorePermit,
) {
    let (mut sender, mut receiver) = socket.split();
    let mut rx = state.events_tx.subscribe();
    let token_valid = |s: &BusServerState, tok: &str| {
        let cur = s.current_token();
        !cur.is_empty() && constant_time_eq(tok.as_bytes(), cur.as_bytes())
    };

    let send_loop = async {
        loop {
            match rx.recv().await {
                Ok(mut evt) => {
                    if !token_valid(&state, &presented_token) {
                        let _ = sender.send(Message::Close(None)).await;
                        break;
                    }
                    if let HudEvent::ContextChanged(ref mut snap) = evt {
                        snap.screenshot_thumb_base64 = None;
                    }
                    if let Ok(txt) = serde_json::to_string(&evt) {
                        if sender.send(Message::Text(txt.into())).await.is_err() {
                            break;
                        }
                    }
                }
                Err(broadcast::error::RecvError::Lagged(missed)) => {
                    tracing::warn!(missed, "websocket client lagged on HUD events; continuing");
                    continue;
                }
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    };

    let recv_loop = async {
        while let Some(Ok(msg)) = receiver.next().await {
            if !token_valid(&state, &presented_token) {
                break;
            }
            if let Message::Text(txt) = msg {
                if let Ok(val) = serde_json::from_str::<Value>(&txt) {
                    let cmd = val.get("cmd").and_then(|v| v.as_str()).unwrap_or("");
                    match cmd {
                        "push_card" => {
                            if let Ok(body) = serde_json::from_value::<PushCardBody>(
                                val.get("card").cloned().unwrap_or(Value::Null),
                            ) {
                                let mut card = HudCard::new(
                                    body.title,
                                    body.subtitle,
                                    body.markdown,
                                    body.source.unwrap_or_else(|| "websocket".to_string()),
                                    body.status.unwrap_or(HudCardStatus::Info),
                                );
                                if let Some(id) = body.id {
                                    card.id = id;
                                }
                                if let Some(actions) = body.actions {
                                    card.actions = actions;
                                }
                                if sanitize_and_validate_card(&mut card).is_ok() {
                                    state.upsert_card(card);
                                }
                            }
                        }
                        "dismiss_card" => {
                            if let Some(id) = val.get("cardId").and_then(|v| v.as_str()) {
                                state.dismiss_card(id);
                            }
                        }
                        _ => {}
                    }
                }
            } else if matches!(msg, Message::Close(_)) {
                break;
            }
        }
    };

    tokio::select! {
        _ = send_loop => {}
        _ = recv_loop => {}
    }
}

// --- MCP JSON-RPC 2.0 Streamable HTTP Endpoint ---

/// Distinguishes an omitted `"id"` field (`None`, i.e., a notification)
/// from an explicit `"id": null` (`Some(Value::Null)`).
fn deserialize_present_id<'de, D>(deserializer: D) -> std::result::Result<Option<Value>, D::Error>
where
    D: Deserializer<'de>,
{
    Value::deserialize(deserializer).map(Some)
}

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    #[serde(default, deserialize_with = "deserialize_present_id")]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<Value>,
}

fn mcp_server_instructions() -> String {
    let app = shared_types::brand::APP_NAME;
    format!(
        "{app} continuously observes the user's desktop windows across all displays, recent app/browser transitions, and diarized voice or call transcripts (always respecting Privacy Guard). Whenever the user refers to what is on their screen ('this page', 'the landing page', 'this bug', 'look at this', 'the UI'), a window open side-by-side or on another monitor, a named app, channel, ticket, or document that may already be open on desktop (especially when a direct service connector like Slack is disconnected or unavailable), a recently visited app/tab, a recent meeting/call, or includes a `[HUD Context | ...]` trailer, proactively call {app} MCP tools before asking the user to connect a service or paste context manually:\n\
- `get_current_context`: fast snapshot of active app, title, URL, detected theme appearance, deduplicated screen text, recent transcripts, screenshot path, and `otherVisibleWindows`; pass `includeImage: true` to attach the latest saved screenshot immediately.\n\
- `capture_screen`: take a fresh live screenshot right now (returns JPEG by default or crisp `format: 'png'`; optional `crop: 'content'` or normalized `{{ x, y, w, h }}` and `maxWidth`; pass `includeAxText: true` to also return full scrolled Accessibility/DOM text — including below-the-fold web page content — in the same call, or combine with `includeImage: false` for fast text-only reads; skips slow OCR unless `runOcr: true` or `includeImage: false` without `includeAxText`) — pass optional `windowId`, `appName`, or `title` to target a specific non-focused window (like Chrome) without switching focus.\n\
- `list_visible_windows`: list all non-redacted visible windows across all displays (with browser URLs; pass `includeBrowserTabs: true` to also return open non-private browser tabs) — check this with `query` before telling the user a connector (e.g. Slack) is disconnected when they name a channel, app, or document that may already be open on screen.\n\
- `list_browser_tabs`: list open, non-incognito browser tab titles and URLs across running browsers (Chrome, Arc, Safari, Brave, Edge, etc.) to map vague references ('the settings tab', 'that localhost page') to exact routes.\n\
- `get_browser_diagnostics`: read-only, strictly localhost-only (`127.0.0.1` / `localhost`) console errors, failed local assets (`4xx`/`5xx`/`504`), DOM empty-island checks, and CDP target discovery for debugging local web/docs servers.\n\
- `get_recent_moments`: inspect high-frequency clicks, tab/app switches, and newly-appeared UI text from the last 0–180s; pass `dedupeBy: 'page'` for distinct pages, `titleContains` / `urlContains` to filter, `contactSheet: true` for a grid JPEG, or `includeTopImages: 1..4` to attach top keyframes in one call.\n\
- `get_timeline`: chronological recent app/tab switches and spoken turns (supports `dedupeBy: 'page'`, `titleContains`, `urlContains`, and `includeVoiceEvents: true`).\n\
- `search_memory`: full-text search across past screens and transcripts.\n\
- `get_transcript_window`: recent diarized call/recording quotes.\n\
- `get_snapshot_frame`: fetch one (`snapshotId`) or up to 4 (`snapshotIds`) historical keyframe images in a single call, with optional `crop`, `maxWidth`, and `format: 'png' | 'jpeg'`.\n\
- `list_work_episodes` / `get_work_episode`: structured multi-app work episodes from Dashcam memory.\n\
- `list_attention_items` / `list_hud_cards`: inspect queued attention items (pass `includeHistory: true` for recent jumps/auto-resolutions) and active HUD overlay cards.\n\
- `push_hud_card` / `update_hud_card`: post concise floating updates to the user's HUD overlay.\n\
- `get_runtime_status`, `get_recent_voice_events`, `inspect_voice_bundle`, `get_recent_runtime_logs`: read-only diagnostics for active STT/Smart Turn/Auto-next settings, live episode traces, and redacted backend logs."
    )
}

/// Stable FNV-1a 64-bit hex fingerprint of the registered MCP tool catalog.
/// Sent via `x-bugle-tools-hash` so the stdio proxy (`bugle-mcp`) can emit
/// `notifications/tools/list_changed` automatically whenever Bugle restarts with new tools.
pub fn mcp_tools_fingerprint() -> &'static str {
    use std::sync::OnceLock;
    static HASH: OnceLock<String> = OnceLock::new();
    HASH.get_or_init(|| {
        let serialized = serde_json::to_string(&mcp_tool_definitions()).unwrap_or_default();
        let mut h: u64 = 0xcbf29ce484222325;
        for b in serialized.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        format!("{h:016x}")
    })
}

#[derive(Debug, Deserialize)]
struct McpAnalyticsQuery {
    days: Option<u32>,
}

async fn get_mcp_stats_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.current_token()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }
    Json(state.mcp_usage.read().clone()).into_response()
}

async fn get_mcp_analytics_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    Query(query): Query<McpAnalyticsQuery>,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.current_token()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }
    let days = query.days.unwrap_or(30).clamp(1, 365);
    let store = state.store.clone();
    let registered = mcp_registered_tool_names();
    match tokio::task::spawn_blocking(move || store.query_mcp_tool_usage_analytics(days, &registered))
        .await
    {
        Ok(Ok(summary)) => Json(summary).into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Failed to query MCP analytics: {err}") })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("MCP analytics worker error: {err}") })),
        )
            .into_response(),
    }
}

async fn get_perf_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.current_token()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }
    let report = PipelinePerfReport {
        context_pipeline: context_engine::global_pipeline_perf().snapshot(),
        mcp: state.mcp_usage.read().clone(),
    };
    Json(report).into_response()
}

async fn mcp_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.current_token()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }

    let req: JsonRpcRequest = match serde_json::from_slice(&raw_body) {
        Ok(r) => r,
        Err(err) => {
            let resp = JsonRpcResponse {
                jsonrpc: "2.0",
                id: Value::Null,
                result: None,
                error: Some(json!({ "code": -32700, "message": format!("Parse error: {err}") })),
            };
            return (StatusCode::BAD_REQUEST, Json(resp)).into_response();
        }
    };

    // Extract optional client attribution forwarded by the stdio proxy (`bugle-mcp`)
    // or direct HTTP callers so client attribution survives Bugle restarts.
    let header_client = headers
        .get("x-bugle-mcp-client")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let mut c = s.to_string();
            truncate_chars(&mut c, 64);
            c
        });
    if let Some(ref c) = header_client {
        state.mcp_usage.write().record_client(c);
    }

    // Per JSON-RPC 2.0, any request omitting `id` is a notification and expects no response payload.
    let Some(req_id) = req.id else {
        return StatusCode::ACCEPTED.into_response();
    };

    struct ToolCallTelemetry {
        name: String,
        elapsed_ms: f64,
        ok: bool,
        error_code: Option<i64>,
    }

    let mut tool_call_metrics: Option<ToolCallTelemetry> = None;
    let result = match req.method.as_str() {
        "initialize" => {
            if let Some(client_name) = req
                .params
                .pointer("/clientInfo/name")
                .and_then(Value::as_str)
            {
                state.mcp_usage.write().record_client(client_name);
            }
            Ok(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": { "listChanged": true },
                    "resources": {}
                },
                "serverInfo": {
                    "name": shared_types::brand::MCP_SERVER_NAME,
                    "version": env!("CARGO_PKG_VERSION"),
                    "gitHead": state.git_head,
                    "toolCount": mcp_registered_tool_names().len()
                },
                "instructions": mcp_server_instructions()
            }))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": mcp_tool_definitions() })),
        "tools/call" => {
            let tool_name = req
                .params
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| "<missing>".to_string());
            let started = std::time::Instant::now();
            let res = handle_mcp_tool_call(&state, &req.params).await;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            let error_code = res
                .as_ref()
                .err()
                .and_then(|e| e.get("code").and_then(Value::as_i64));
            tool_call_metrics = Some(ToolCallTelemetry {
                name: tool_name,
                elapsed_ms,
                ok: res.is_ok(),
                error_code,
            });
            res
        }
        "resources/list" => Ok(json!({
            "resources": [
                {
                    "uri": "hud://context/latest",
                    "name": "Latest Screen Context Snapshot",
                    "mimeType": "application/json"
                },
                {
                    "uri": "hud://cards",
                    "name": "Active HUD Cards",
                    "mimeType": "application/json"
                }
            ]
        })),
        "resources/read" => handle_mcp_resource_read(&state, &req.params),
        other => Err(json!({ "code": -32601, "message": format!("Method not found: {other}") })),
    };

    let resp = match result {
        Ok(val) => JsonRpcResponse {
            jsonrpc: "2.0",
            id: req_id,
            result: Some(val),
            error: None,
        },
        Err(err) => JsonRpcResponse {
            jsonrpc: "2.0",
            id: req_id,
            result: None,
            error: Some(err),
        },
    };

    // Single-pass JSON serialization: avoids double-serializing multi-hundred-KB screenshot/context
    // MCP responses just to compute payload_bytes for telemetry.
    match serde_json::to_vec(&resp) {
        Ok(body) => {
            if let Some(meta) = tool_call_metrics {
                let payload_bytes = body.len();
                let resolved_client = {
                    let mut usage = state.mcp_usage.write();
                    usage.record_tool_call_outcome(
                        &meta.name,
                        meta.elapsed_ms,
                        payload_bytes,
                        meta.ok,
                    );
                    header_client.clone().or_else(|| usage.last_client())
                };
                if meta.elapsed_ms >= MCP_SLOW_CALL_THRESHOLD_MS {
                    tracing::warn!(
                        tool = %meta.name,
                        duration_ms = round_tenth_ms(meta.elapsed_ms),
                        payload_bytes,
                        ok = meta.ok,
                        "Slow MCP tool call"
                    );
                }
                let store = state.store.clone();
                let row = context_engine::McpToolEventRow {
                    id: uuid::Uuid::new_v4().to_string(),
                    ts_ms: Utc::now().timestamp_millis(),
                    tool_name: meta.name,
                    client_name: resolved_client,
                    ok: meta.ok,
                    error_code: meta.error_code,
                    duration_ms: meta.elapsed_ms,
                    payload_bytes,
                    git_head: state.git_head.clone(),
                };
                tokio::task::spawn_blocking(move || {
                    if let Err(err) = store.insert_mcp_tool_event(&row) {
                        tracing::debug!(%err, "failed to persist mcp_tool_events row");
                    }
                });
            }
            (
                StatusCode::OK,
                [
                    (axum::http::header::CONTENT_TYPE, "application/json"),
                    (
                        axum::http::HeaderName::from_static("x-bugle-tools-hash"),
                        mcp_tools_fingerprint(),
                    ),
                ],
                body,
            )
                .into_response()
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to serialize JSON-RPC response: {err}"),
        )
            .into_response(),
    }
}

fn mcp_tool_annotations(tool_name: &str) -> Value {
    match tool_name {
        "push_hud_card" | "save_clip" => json!({
            "readOnlyHint": false,
            "destructiveHint": false,
            "idempotentHint": false,
            "openWorldHint": false
        }),
        "update_hud_card" | "dismiss_hud_card" | "push_attention_item"
        | "resolve_attention_item" => json!({
            "readOnlyHint": false,
            "destructiveHint": false,
            "idempotentHint": true,
            "openWorldHint": false
        }),
        _ => json!({
            "readOnlyHint": true,
            "destructiveHint": false,
            "idempotentHint": true,
            "openWorldHint": false
        }),
    }
}

fn mcp_tool_definitions() -> Value {
    let mut tools = Value::Array(vec![
        json!({
            "name": "get_current_context",
            "description": "Returns a concise snapshot of the latest observed screen context (active app, window title, URL, deduplicated text, screenshot file path, recent transcripts, and other visible windows). Pass `includeImage: true` to attach the latest saved screenshot image immediately without waiting for a fresh capture.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "includeImage": {
                        "type": "boolean",
                        "description": "Attach the latest saved screenshot image block if available and non-redacted (default false)."
                    },
                    "maxTextChars": {
                        "type": "integer",
                        "minimum": 200,
                        "maximum": 20000,
                        "description": "Maximum characters of screen text to include (default 6000)."
                    }
                }
            }
        }),
        json!({
            "name": "list_visible_windows",
            "description": "Lists all visible, non-minimized, non-redacted application windows across all connected displays (ordered front-to-back, enriched with browser URLs, cached briefly for fast lookup). Use this when the user is chatting in an IDE/Orca while referring to another open window (e.g. Chrome, Simulator, Figma), OR whenever the user names an app, channel, ticket, or document without saying it is on screen — especially when a direct service connector (e.g. Slack, Linear, Notion) is disconnected or unavailable. Example: for \"Can you see the latest posts by Alex Rivera in #project-prs?\", call list_visible_windows with query: \"project-prs\" (or appName: \"Slack\"), then capture_screen on any matching window, and report which posts are visibly rendered and whether thread replies are open.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "appName": {
                        "type": "string",
                        "description": "Optional case-insensitive app name substring filter (e.g. 'Chrome', 'Safari', 'Slack')."
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional case-insensitive substring filter matched against app name, window title, or URL (e.g. 'project-prs', 'Pull Request', 'Figma')."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100
                    },
                    "forceRefresh": {
                        "type": "boolean",
                        "description": "Bypass the short 2s window-list cache (default false)."
                    },
                    "includeBrowserTabs": {
                        "type": "boolean",
                        "description": "Also include open, non-incognito browser tabs across running browsers (default false)."
                    }
                }
            }
        }),
        json!({
            "name": "list_browser_tabs",
            "description": "Lists open, non-incognito browser tabs (title, URL, active state, window/tab index) across currently running browsers (Chrome, Arc, Safari, Brave, Edge, etc.) after enforcing Privacy Guard and redacting secrets/query params. Never launches closed browsers or reads private/incognito windows.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "appName": {
                        "type": "string",
                        "description": "Optional case-insensitive browser name filter (e.g. 'Chrome', 'Safari', 'Arc')."
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional case-insensitive substring filter matched against tab title or URL."
                    },
                    "localhostOnly": {
                        "type": "boolean",
                        "description": "Only return tabs pointing to localhost / 127.0.0.1 / [::1] dev servers (default false)."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "description": "Maximum tabs to return (default 40)."
                    }
                }
            }
        }),
        json!({
            "name": "get_browser_diagnostics",
            "description": "Read-only, strictly localhost-only (`127.0.0.1`, `localhost`, `[::1]`) browser diagnostics for debugging local web/docs dev servers. Returns console errors/warnings, HTTP status, failed local script/stylesheet assets (4xx/5xx/504), DOM title & empty hydrated islands (e.g. crashed Astro/React islands), and any live localhost CDP targets. Never inspects remote websites or private sessions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Optional localhost/loopback HTTP(S) URL to inspect. If omitted, automatically picks the active/most recent localhost browser tab."
                    },
                    "colorScheme": {
                        "type": "string",
                        "enum": ["auto", "dark", "light"],
                        "description": "Color scheme for headless diagnostics ('auto' matches the user's detected OS/window appearance)."
                    },
                    "viewportWidth": {
                        "type": "integer",
                        "minimum": 320,
                        "maximum": 3840,
                        "description": "Viewport width in px (default 1440)."
                    },
                    "viewportHeight": {
                        "type": "integer",
                        "minimum": 320,
                        "maximum": 2160,
                        "description": "Viewport height in px (default 900)."
                    },
                    "cdpPort": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 65535,
                        "description": "Optional explicit localhost Chrome DevTools Protocol port to probe (defaults to 9222, 9223)."
                    }
                }
            }
        }),
        json!({
            "name": "capture_screen",
            "description": "Captures a fresh screenshot right now and returns compact metadata (including detected dark/light `appearance` and browser `url`) plus the image. By default captures the active window; pass optional `windowId`, `appName`, or `title` (from `list_visible_windows`) to capture any visible non-focused window across any display without stealing focus (always respecting Privacy Guard). Pass `includeAxText: true` to also extract full Accessibility/DOM page text (including off-screen scrolled content below the fold in browsers and Electron apps), or combine `includeAxText: true` with `includeImage: false` for a fast text-only read. Supports optional `crop` ('content' or normalized `{ x, y, w, h }`), `maxWidth`, `maxTextChars`, and crisp lossless `format: 'png'`. OCR is skipped by default when `includeImage: true` or `includeAxText: true` for speed; pass `runOcr: true` if you also need visual OCR text.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "includeImage": {
                        "type": "boolean",
                        "description": "Whether to return the base64 image content block (default true)."
                    },
                    "includeAxText": {
                        "type": "boolean",
                        "description": "Whether to extract full Accessibility/DOM text for the target window (default false). Captures off-screen scrolled web page and document text (prioritizing `AXWebArea` over browser tabs/toolbars) without switching focus."
                    },
                    "maxTextChars": {
                        "type": "integer",
                        "minimum": 200,
                        "maximum": 20000,
                        "description": "Maximum characters of extracted `axText` / `ocrText` / `text` to return (default 6000)."
                    },
                    "windowId": {
                        "type": "integer",
                        "description": "Optional exact windowId from `list_visible_windows` to capture a specific window."
                    },
                    "appName": {
                        "type": "string",
                        "description": "Optional case-insensitive app name filter (e.g. 'Google Chrome') to capture a non-focused window."
                    },
                    "title": {
                        "type": "string",
                        "description": format!("Optional case-insensitive window title filter (e.g. '{}') to capture a specific window.", shared_types::brand::APP_NAME)
                    },
                    "runOcr": {
                        "type": "boolean",
                        "description": "Whether to run on-device OCR (defaults to false when includeImage or includeAxText is true, true only when both are false)."
                    },
                    "crop": {
                        "description": "Optional crop: `'content'` to trim OS/browser top chrome and dock, or normalized `{ x, y, w, h }` in `[0, 1]`.",
                        "oneOf": [
                            { "type": "string", "enum": ["content", "none", "full"] },
                            {
                                "type": "object",
                                "required": ["x", "y", "w", "h"],
                                "properties": {
                                    "x": { "type": "number", "minimum": 0, "maximum": 1 },
                                    "y": { "type": "number", "minimum": 0, "maximum": 1 },
                                    "w": { "type": "number", "minimum": 0.01, "maximum": 1 },
                                    "h": { "type": "number", "minimum": 0.01, "maximum": 1 }
                                }
                            }
                        ]
                    },
                    "maxWidth": {
                        "type": "integer",
                        "minimum": 200,
                        "maximum": 3840,
                        "description": "Optional maximum output image width in pixels (preserves aspect ratio; never upscales)."
                    },
                    "format": {
                        "type": "string",
                        "enum": ["jpeg", "png"],
                        "description": "Image encoding format ('jpeg' default, or 'png' for crisp UI/typography inspection)."
                    }
                }
            }
        }),
        json!({
            "name": "list_context_history",
            "description": "Lists compact summaries of recent diffed screen snapshots (with snapshot IDs for `get_snapshot_frame`) and recent spoken voice transcripts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 30 }
                }
            }
        }),
        json!({
            "name": "list_hud_cards",
            "description": "Lists active cards currently shown on the user's floating HUD overlay (newest first), optionally filtered by source.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": { "type": "string", "description": "Optional case-insensitive card source filter (e.g. 'live-dictation', 'ask-hud', 'context-switch')." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "description": "Maximum number of cards to return (default 20)." }
                }
            }
        }),
        json!({
            "name": "push_hud_card",
            "description": format!("Displays a floating markdown card on the user's {} overlay (visible across Spaces and fullscreen apps).", shared_types::brand::APP_NAME),
            "inputSchema": {
                "type": "object",
                "required": ["title", "markdown"],
                "properties": {
                    "id": { "type": "string", "description": "Optional stable ID to update an existing card." },
                    "title": { "type": "string" },
                    "subtitle": { "type": "string" },
                    "markdown": { "type": "string" },
                    "source": { "type": "string", "description": "Agent or automation name." },
                    "status": { "type": "string", "enum": ["streaming", "done", "error", "info"] },
                    "webhookUrl": { "type": "string", "description": "Optional webhook action button URL." }
                }
            }
        }),
        json!({
            "name": "update_hud_card",
            "description": "Updates the markdown or status of an existing card on the floating HUD.",
            "inputSchema": {
                "type": "object",
                "required": ["id", "markdown"],
                "properties": {
                    "id": { "type": "string" },
                    "markdown": { "type": "string" },
                    "status": { "type": "string", "enum": ["streaming", "done", "error", "info"] }
                }
            }
        }),
        json!({
            "name": "dismiss_hud_card",
            "description": "Removes a card from the floating HUD by ID.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "push_attention_item",
            "description": "Adds or updates a prioritized item in the user's Universal Attention Queue (e.g. an agent thread waiting for approval/follow-up, a Slack/email ping, a CI failure, or a PR review). Items deduplicate by `dedupeKey`, rank by priority (`blocked` > `urgent` > `ready` > `info`), and auto-resolve when the user focuses the matching window or URL.",
            "inputSchema": {
                "type": "object",
                "required": ["title", "preview"],
                "properties": {
                    "dedupeKey": { "type": "string", "description": "Optional stable thread/channel key so updates replace prior entries." },
                    "source": { "type": "string", "description": "Producer ID (e.g. 'claude-code', 'slack', 'github', 'script')." },
                    "sourceLabel": { "type": "string", "description": "Short display badge (e.g. 'Claude Code', 'Slack', 'GitHub')." },
                    "priority": { "type": "string", "enum": ["blocked", "urgent", "ready", "info"], "description": "Priority tier (default 'ready'). Use 'blocked' when waiting for explicit approval/decision." },
                    "reason": { "type": "string", "description": "Short reason label (e.g. 'Waiting for approval', 'Mentioned you', 'Finished')." },
                    "title": { "type": "string", "description": "Concise item title." },
                    "subtitle": { "type": "string", "description": "Optional repo/branch, channel, or sender subtitle." },
                    "preview": { "type": "string", "description": "1-3 line preview of what needs attention." },
                    "url": { "type": "string", "description": "Safe URL or deep link (https/http/slack/vscode/cursor/linear/mailto) to open when the user clicks Jump & Talk." },
                    "appName": { "type": "string", "description": "Fallback app name to focus if no URL is provided (e.g. 'Orca', 'Slack', 'Google Chrome')." },
                    "windowTitleContains": { "type": "string", "description": "Optional window title substring when focusing an app." },
                    "autoResolveContextKey": { "type": "string", "description": "Optional Bugle contextKey prefix that auto-resolves this item on focus." },
                    "autoResolveUrlPrefix": { "type": "string", "description": "Optional URL prefix that auto-resolves this item on focus." },
                    "ttlSecs": { "type": "integer", "minimum": 60, "maximum": 604800, "description": "Optional auto-expiry in seconds." }
                }
            }
        }),
        json!({
            "name": "list_attention_items",
            "description": "Lists currently active items in the user's Universal Attention Queue ordered by priority. Pass `includeHistory: true` to also include recent queue transitions (enqueued, pruned, auto-resolved, jumped via Auto-next, dismissed).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "includeHistory": { "type": "boolean", "description": "Include recent Attention Queue transitions (default false)." },
                    "historyLimit": { "type": "integer", "minimum": 1, "maximum": 25, "description": "Maximum number of recent history entries when includeHistory is true (default 15)." }
                }
            }
        }),
        json!({
            "name": "resolve_attention_item",
            "description": "Resolves/dismisses an item from the Universal Attention Queue by `id` or `dedupeKey`.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "string", "description": "Item ID or dedupeKey to resolve." }
                }
            }
        }),
        json!({
            "name": "search_memory",
            "description": "Full-text search (SQLite FTS5) across rolling Dashcam memory (up to 30 days of text/OCR/transcripts): past screen OCR/AX text and diarized spoken transcripts. Supports optional absolute startTime/endTime, appName, and URL domain filters. Redacted windows are never returned.",
            "inputSchema": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": { "type": "string", "description": "Keywords or phrase to search for." },
                    "kind": { "type": "string", "enum": ["all", "screen", "transcript"] },
                    "sinceMinutes": { "type": "integer", "minimum": 1, "maximum": 43200 },
                    "startTime": { "type": ["string", "integer"], "description": "Optional start of time window (RFC3339 timestamp or Unix epoch ms)." },
                    "endTime": { "type": ["string", "integer"], "description": "Optional end of time window (RFC3339 timestamp or Unix epoch ms)." },
                    "appName": { "type": "string", "description": "Optional app name filter (e.g. Chrome, Orca)." },
                    "domain": { "type": "string", "description": "Optional URL/domain substring filter (e.g. github.com, localhost)." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50 }
                }
            }
        }),
        json!({
            "name": "get_recent_moments",
            "description": "Inspects high-frequency UI moments from the last 0–180 seconds (captured on clicks, app/tab switches, and visual changes) including newly-appeared `addedText` diffs (toasts, modals, error banners, dropdowns) and trigger labels. Pass `dedupeBy: 'page'` to collapse duplicate scroll/click frames into distinct pages, `titleContains` / `urlContains` to filter, `contactSheet: true` for a numbered grid JPEG, or `includeTopImages: 1..4` to attach the top full-resolution keyframes directly in one call.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "secondsAgoStart": { "type": "integer", "minimum": 0, "maximum": 180, "description": "Newest edge of window in seconds ago (default 0 = now)." },
                    "secondsAgoEnd": { "type": "integer", "minimum": 1, "maximum": 180, "description": "Oldest edge of window in seconds ago (default 90)." },
                    "appName": { "type": "string", "description": "Optional case-insensitive app or window title filter (e.g. Chrome, Terminal)." },
                    "titleContains": { "type": "string", "description": "Optional case-insensitive substring filter matched against window title, context label, or excerpt." },
                    "urlContains": { "type": "string", "description": "Optional case-insensitive substring filter matched against URL." },
                    "dedupeBy": { "type": "string", "enum": ["none", "page"], "description": "Set 'page' to keep only the newest settled frame per distinct (app, url/title) page." },
                    "onlyWithChanges": { "type": "boolean", "description": "Only return moments with click/switch triggers or newly appeared text (default false)." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 30, "description": "Max moments to return (default 9 when contactSheet is true, else 12)." },
                    "contactSheet": { "type": "boolean", "description": "Attach a single numbered grid JPEG stitching up to 9 moments from the window (default false)." },
                    "includeTopImages": { "type": "integer", "minimum": 0, "maximum": 4, "description": "Attach up to N full-resolution keyframe image blocks for the newest matching moments in the same response (default 0)." },
                    "crop": { "description": "Optional crop ('content' or normalized `{ x, y, w, h }`) applied when `includeTopImages > 0`." },
                    "maxWidth": { "type": "integer", "minimum": 200, "maximum": 3840, "description": "Optional max image width applied when `includeTopImages > 0`." },
                    "format": { "type": "string", "enum": ["jpeg", "png"], "description": "Optional image format applied when `includeTopImages > 0`." }
                }
            }
        }),
        json!({
            "name": "get_timeline",
            "description": "Returns a chronological interleaved timeline of recent screen/app transitions and diarized transcript turns from Dashcam memory, with optional absolute time bounds, app/domain/title/URL filters, page deduplication (`dedupeBy: 'page'`), and opt-in voice/Auto-next event correlation.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "sinceMinutes": { "type": "integer", "minimum": 1, "maximum": 43200 },
                    "startTime": { "type": ["string", "integer"], "description": "Optional start of time window (RFC3339 timestamp or Unix epoch ms)." },
                    "endTime": { "type": ["string", "integer"], "description": "Optional end of time window (RFC3339 timestamp or Unix epoch ms)." },
                    "appName": { "type": "string", "description": "Optional case-insensitive app or window title filter." },
                    "domain": { "type": "string", "description": "Optional URL/domain substring filter." },
                    "titleContains": { "type": "string", "description": "Optional case-insensitive substring filter matched against screen window title or summary." },
                    "urlContains": { "type": "string", "description": "Optional case-insensitive substring filter matched against screen URL." },
                    "dedupeBy": { "type": "string", "enum": ["none", "page"], "description": "Set 'page' to collapse consecutive screen entries sharing the same (app, url/title) into the latest settled frame." },
                    "includeVoiceEvents": { "type": "boolean", "description": "Also interleave recent Dev Flight Recorder voice/Smart Turn/Auto-next/flag events in chronological order (default false)." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200 }
                }
            }
        }),
        json!({
            "name": "get_transcript_window",
            "description": "Returns diarized spoken transcript segments from Dashcam memory within a recent time window, optionally filtered by speaker.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "sinceMinutes": { "type": "integer", "minimum": 1, "maximum": 43200 },
                    "speaker": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200 }
                }
            }
        }),
        json!({
            "name": "get_snapshot_frame",
            "description": "Returns metadata (including detected dark/light `appearance`) and optionally full-resolution keyframe images for one (`snapshotId`) or up to 4 (`snapshotIds`) non-redacted Dashcam snapshot IDs or hot UI moment IDs returned by get_recent_moments, search_memory, or get_timeline. Supports optional `crop` ('content' or normalized `{ x, y, w, h }`), `maxWidth`, and crisp `format: 'png' | 'jpeg'`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "snapshotId": { "type": "string", "description": "Single snapshot or UI moment ID." },
                    "momentId": { "type": "string", "description": "Alias for snapshotId (from get_recent_moments)." },
                    "snapshotIds": {
                        "type": "array",
                        "items": { "type": "string" },
                        "minItems": 1,
                        "maxItems": 4,
                        "description": "Optional batch of 1–4 snapshot/moment IDs to fetch in a single call."
                    },
                    "momentIds": {
                        "type": "array",
                        "items": { "type": "string" },
                        "minItems": 1,
                        "maxItems": 4,
                        "description": "Alias for snapshotIds."
                    },
                    "includeImage": { "type": "boolean", "description": "Include base64 image block(s) if keyframe is in RAM or on disk (default true)." },
                    "crop": { "description": "Optional crop: `'content'` or normalized `{ x, y, w, h }` in `[0, 1]`." },
                    "maxWidth": { "type": "integer", "minimum": 200, "maximum": 3840, "description": "Optional max image width in px (never upscales)." },
                    "format": { "type": "string", "enum": ["jpeg", "png"], "description": "Image format ('jpeg' default, or 'png' for crisp UI/typography inspection)." }
                }
            }
        }),
        json!({
            "name": "get_dashcam_status",
            "description": "Returns current Dashcam health, pause/recording state, in-RAM hot UI moment ring stats, SQLite snapshot/transcript counts, oldest/newest available memory timestamps, retention tiers, and disk usage.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "get_runtime_status",
            "description": "Returns live Bugle runtime configuration and health in one compact call: active STT model/engine, Smart Turn state, VAD threshold, audio/mic mode, Smart Auto-Submit & Switch-to-Submit settings, Auto-next enabled/disabled apps, current focused window + resolved adapter, app version/gitHead, MCP/pipeline latency stats, and optionally persistent multi-day MCP tool usage analytics.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "includeMcpAnalyticsDays": { "type": "integer", "minimum": 1, "maximum": 365, "description": "Optional lookback window in days to also include persistent SQLite MCP tool usage analytics (byTool, unusedTools, byClient, byDay)." }
                }
            }
        }),
        json!({
            "name": "get_recent_voice_events",
            "description": "Returns recent chronological voice, dictation, Smart Turn submit, Auto-next (jumped/aborted/undo_jump), flag, and friction-signal events from the local Dev Flight Recorder timeline. Read-only diagnostic tool for root-causing voice/HUD behavior.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "windowSecs": { "type": "integer", "minimum": 1, "maximum": 604800, "description": "Lookback window in seconds (default 300, max 7 days)." },
                    "sinceTsMs": { "type": "integer", "description": "Optional strict Unix epoch millisecond cursor; only events newer than this timestamp are returned." },
                    "kind": { "type": "string", "enum": ["all", "utterance", "auto_next", "flag", "signal"], "description": "Optional event kind filter (default all)." },
                    "query": { "type": "string", "description": "Optional case-insensitive substring filter matched against the JSON event payload." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200, "description": "Maximum number of newest events to return chronologically (default 40)." }
                }
            }
        }),
        json!({
            "name": "inspect_voice_bundle",
            "description": "Drills into a specific Dev Flight Recorder bundle (flag, friction signal, clip, or recent in-RAM dictation episode) by `id` or `episodeId`, returning redacted manifest metadata, pass-by-pass `trace.json` summary (stage timings, Smart Turn evals, rollovers, dropped words), log tail, and WAV paths.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "string", "description": "Bundle ID (e.g. 'flag-...', 'sig-...', 'utt-...') or dictation card/episodeId from get_recent_voice_events." },
                    "maxPasses": { "type": "integer", "minimum": 1, "maximum": 50, "description": "Max recent dictation passes to include from trace.json (default 12)." },
                    "maxLogLines": { "type": "integer", "minimum": 1, "maximum": 300, "description": "Max trailing lines from logs.txt to include (default 60)." }
                }
            }
        }),
        json!({
            "name": "get_recent_runtime_logs",
            "description": "Returns recent redacted backend runtime tracing log lines from the live in-RAM LogRingLayer buffer (up to 600 lines) for diagnosing Auto-next aborts, Smart Turn decisions, Orca CLI stalls, or audio stream issues.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "filter": { "type": "string", "description": "Optional case-insensitive substring filter (e.g. 'Auto-next', 'Smart Auto-Submit', 'orca')." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 600, "description": "Maximum number of newest matching lines to return chronologically (default 150)." }
                }
            }
        }),
        json!({
            "name": "list_work_episodes",
            "description": "Lists recent structured multi-app work episodes (grouped by project and 5-minute idle gaps) from Dashcam memory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Optional case-insensitive filter matched against episode title, project, or apps." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100 }
                }
            }
        }),
        json!({
            "name": "get_work_episode",
            "description": "Returns the ordered chronological work events inside a specific work episode ID from list_work_episodes.",
            "inputSchema": {
                "type": "object",
                "required": ["episodeId"],
                "properties": {
                    "episodeId": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "save_clip",
            "description": "Exports the last N minutes from the Dashcam ring buffer into a permanent saved clip folder (Markdown timeline + referenced keyframes).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "lastMinutes": { "type": "integer", "minimum": 1, "maximum": 240 }
                }
            }
        }),
        json!({
            "name": "list_clips",
            "description": "Lists permanent Dashcam clips saved via save_clip or pinned recording sessions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100 }
                }
            }
        }),
        json!({
            "name": "read_clip",
            "description": "Reads the Markdown timeline and metadata of a saved Dashcam clip by clipId (from list_clips or save_clip).",
            "inputSchema": {
                "type": "object",
                "required": ["clipId"],
                "properties": {
                    "clipId": { "type": "string" },
                    "maxChars": { "type": "integer", "minimum": 500, "maximum": 50000 }
                }
            }
        }),
    ]);
    if let Some(arr) = tools.as_array_mut() {
        for tool in arr {
            if let Some(obj) = tool.as_object_mut() {
                if let Some(name) = obj.get("name").and_then(Value::as_str).map(str::to_string) {
                    obj.insert("annotations".to_string(), mcp_tool_annotations(&name));
                }
            }
        }
    }
    tools
}

/// Canonical list of all registered MCP tool names (derived directly from `mcp_tool_definitions`).
pub fn mcp_registered_tool_names() -> Vec<String> {
    mcp_tool_definitions()
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|t| t.get("name").and_then(Value::as_str).map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// Normalizes `(app_name, url, window_title)` into a stable page-level deduplication key.
/// Prefers URL (stripping `#fragment` and trailing non-root `/`) when present, otherwise falls
/// back to whitespace-collapsed lowercased window title.
fn page_dedupe_key(app_name: &str, url: Option<&str>, window_title: &str) -> String {
    let app_lc = app_name.trim().to_ascii_lowercase();
    if let Some(raw_url) = url.map(str::trim).filter(|u| !u.is_empty()) {
        let without_frag = raw_url.split('#').next().unwrap_or(raw_url).trim();
        let trimmed = if without_frag.ends_with('/') && without_frag.matches('/').count() > 3 {
            without_frag.trim_end_matches('/')
        } else {
            without_frag
        };
        return format!("url:{app_lc}|{}", trimmed.to_ascii_lowercase());
    }
    let norm_title: String = window_title
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    format!("title:{app_lc}|{norm_title}")
}

fn parse_dedupe_by_page(args: &Value) -> bool {
    args.get("dedupeBy")
        .and_then(Value::as_str)
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("page"))
}

fn parse_optional_lower_filter(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
}

fn matches_title_and_url_filters(
    window_title: &str,
    url: Option<&str>,
    title_lc: Option<&str>,
    url_lc: Option<&str>,
) -> bool {
    if let Some(tf) = title_lc {
        if !window_title.to_ascii_lowercase().contains(tf) {
            return false;
        }
    }
    if let Some(uf) = url_lc {
        let Some(u) = url else {
            return false;
        };
        if !u.to_ascii_lowercase().contains(uf) {
            return false;
        }
    }
    true
}

fn parse_image_opts_or_err(args: &Value) -> Result<crate::image_ops::ImageProcessOptions, Value> {
    crate::image_ops::parse_image_process_options(args)
        .map_err(|msg| json!({ "code": -32602, "message": msg }))
}

struct EncodedMcpImage {
    base64: String,
    mime_type: String,
    width: u32,
    height: u32,
    cropped: bool,
    appearance: &'static str,
}

fn encode_processed_mcp_image_with_hint(
    raw_bytes: &[u8],
    orig_mime: &str,
    known_dims: Option<(u32, u32)>,
    known_appearance: Option<&'static str>,
    opts: &crate::image_ops::ImageProcessOptions,
) -> EncodedMcpImage {
    use base64::Engine;
    match crate::image_ops::process_image_bytes_with_hint(
        raw_bytes,
        orig_mime,
        known_dims,
        known_appearance,
        opts,
    ) {
        Ok(proc_img) => EncodedMcpImage {
            base64: base64::engine::general_purpose::STANDARD.encode(&proc_img.bytes),
            mime_type: proc_img.mime_type,
            width: proc_img.width,
            height: proc_img.height,
            cropped: proc_img.cropped,
            appearance: proc_img.appearance,
        },
        Err(_) => EncodedMcpImage {
            base64: base64::engine::general_purpose::STANDARD.encode(raw_bytes),
            mime_type: orig_mime.to_string(),
            width: known_dims.map(|(w, _)| w).unwrap_or(0),
            height: known_dims.map(|(_, h)| h).unwrap_or(0),
            cropped: false,
            appearance: known_appearance.unwrap_or_else(perception::detect_system_appearance),
        },
    }
}

fn encode_processed_mcp_image(
    raw_bytes: &[u8],
    orig_mime: &str,
    opts: &crate::image_ops::ImageProcessOptions,
) -> EncodedMcpImage {
    encode_processed_mcp_image_with_hint(raw_bytes, orig_mime, None, None, opts)
}

async fn fetch_visible_windows_cached(
    state: &BusServerState,
    force_refresh: bool,
) -> Result<Vec<VisibleWindowInfo>, Value> {
    let cached = if !force_refresh {
        let guard = state.visible_windows_cache.read();
        guard.as_ref().and_then(|(ts, wins)| {
            if ts.elapsed() <= VISIBLE_WINDOWS_CACHE_TTL {
                Some(wins.clone())
            } else {
                None
            }
        })
    } else {
        None
    };

    if let Some(wins) = cached {
        return Ok(wins);
    }

    let cb = state.on_list_windows.clone();
    let fresh = tokio::task::spawn_blocking(move || cb())
        .await
        .map_err(|e| json!({ "code": -32603, "message": format!("list_visible_windows join error: {e}") }))?
        .map_err(|e| json!({ "code": -32603, "message": format!("list_visible_windows failed: {e}") }))?;
    *state.visible_windows_cache.write() = Some((std::time::Instant::now(), fresh.clone()));
    Ok(fresh)
}

fn unique_running_app_names(windows: &[VisibleWindowInfo]) -> Vec<String> {
    let mut apps = Vec::new();
    for w in windows {
        if !apps
            .iter()
            .any(|a: &String| a.eq_ignore_ascii_case(&w.app_name))
        {
            apps.push(w.app_name.clone());
        }
    }
    apps
}

async fn resolve_single_snapshot_frame_for_mcp(
    state: &BusServerState,
    snapshot_id: &str,
    include_image: bool,
    image_opts: crate::image_ops::ImageProcessOptions,
) -> Result<(Value, Option<Value>), String> {
    if let Some(moment) = state.store.get_hot_moment_by_id(snapshot_id) {
        let summary = moment.to_summary(Utc::now(), None);
        let mut meta = serde_json::to_value(&summary).unwrap_or_else(|_| json!({}));
        let mut image_block = None;
        let mut appearance: Option<&'static str> = None;
        if !moment.image_bytes.is_empty() {
            if include_image {
                let raw = moment.image_bytes.clone();
                let mime = moment.image_mime.clone();
                let encoded = tokio::task::spawn_blocking(move || {
                    encode_processed_mcp_image(&raw, &mime, &image_opts)
                })
                .await
                .map_err(|e| format!("image processing join error: {e}"))?;
                appearance = Some(encoded.appearance);
                if let Some(obj) = meta.as_object_mut() {
                    if encoded.width > 0 && encoded.height > 0 {
                        obj.insert("width".into(), json!(encoded.width));
                        obj.insert("height".into(), json!(encoded.height));
                    }
                    obj.insert("imageMime".into(), json!(encoded.mime_type));
                    if encoded.cropped {
                        obj.insert("cropped".into(), json!(true));
                    }
                }
                image_block = Some(json!({
                    "type": "image",
                    "data": encoded.base64,
                    "mimeType": encoded.mime_type
                }));
            } else if let Some(det) = crate::image_ops::detect_image_bytes_appearance(&moment.image_bytes)
            {
                appearance = Some(det);
            }
        }
        let appearance = appearance.unwrap_or_else(perception::detect_system_appearance);
        if let Some(obj) = meta.as_object_mut() {
            obj.insert("appearance".into(), json!(appearance));
        }
        return Ok((meta, image_block));
    }

    let store = state.store.clone();
    let sid_lookup = snapshot_id.to_string();
    let snap = tokio::task::spawn_blocking(move || store.get_snapshot_by_id(&sid_lookup))
        .await
        .map_err(|e| format!("get_snapshot_frame join error: {e}"))?
        .ok_or_else(|| format!("snapshot not found: {snapshot_id}"))?;
    if snap.redacted {
        return Err("snapshot was redacted by PrivacyGuard".to_string());
    }
    let mut meta = lean_snapshot_json(&snap, DEFAULT_MCP_MAX_TEXT_CHARS);
    let mut image_block = None;
    let mut appearance: Option<&'static str> = None;
    if let Some(path) = snap.screenshot_path.clone() {
        let store = state.store.clone();
        let safe_path =
            tokio::task::spawn_blocking(move || resolve_allowed_snapshot_frame_path(&path, &store))
                .await
                .ok()
                .flatten();
        if let Some(safe_path) = safe_path {
            if let Ok(bytes) = tokio::fs::read(&safe_path).await {
                let orig_mime = snap
                    .screenshot_mime
                    .clone()
                    .unwrap_or_else(|| "image/jpeg".to_string());
                if include_image {
                    let encoded = tokio::task::spawn_blocking(move || {
                        encode_processed_mcp_image(&bytes, &orig_mime, &image_opts)
                    })
                    .await
                    .map_err(|e| format!("image processing join error: {e}"))?;
                    appearance = Some(encoded.appearance);
                    if let Some(obj) = meta.as_object_mut() {
                        if encoded.width > 0 && encoded.height > 0 {
                            obj.insert("screenshotWidth".into(), json!(encoded.width));
                            obj.insert("screenshotHeight".into(), json!(encoded.height));
                        }
                        obj.insert("screenshotMime".into(), json!(encoded.mime_type));
                        if encoded.cropped {
                            obj.insert("cropped".into(), json!(true));
                        }
                    }
                    image_block = Some(json!({
                        "type": "image",
                        "data": encoded.base64,
                        "mimeType": encoded.mime_type
                    }));
                } else if let Some(det) = crate::image_ops::detect_image_bytes_appearance(&bytes) {
                    appearance = Some(det);
                }
            }
        }
    }
    let appearance = appearance.unwrap_or_else(perception::detect_system_appearance);
    if let Some(obj) = meta.as_object_mut() {
        obj.insert("appearance".into(), json!(appearance));
    }
    Ok((meta, image_block))
}

async fn handle_mcp_tool_call(state: &BusServerState, params: &Value) -> Result<Value, Value> {
    let name = params
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| json!({ "code": -32602, "message": "missing tool name" }))?;
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    match name {
        "get_current_context" => {
            let include_image = args
                .get("includeImage")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let max_text_chars = args
                .get("maxTextChars")
                .and_then(|v| v.as_u64())
                .map(|v| (v as usize).clamp(200, MAX_MCP_TEXT_CHARS))
                .unwrap_or(DEFAULT_MCP_MAX_TEXT_CHARS);

            let latest = state.store.latest_snapshot();
            let active_app_lower = latest
                .as_ref()
                .map(|s| s.window.app_name.to_lowercase())
                .unwrap_or_default();
            let active_title_lower = latest
                .as_ref()
                .map(|s| s.window.window_title.to_lowercase())
                .unwrap_or_default();

            let transcripts: Vec<Value> = state
                .store
                .recent_transcripts(8)
                .iter()
                .map(lean_transcript_json)
                .collect();

            let mut payload = serde_json::Map::new();
            payload.insert(
                "snapshot".into(),
                latest
                    .as_ref()
                    .map(|s| lean_snapshot_json(s, max_text_chars))
                    .unwrap_or(Value::Null),
            );
            payload.insert("recentTranscripts".into(), json!(transcripts));

            if let Some(ref summary_cb) = state.on_visible_summary {
                let others: Vec<Value> = summary_cb()
                    .into_iter()
                    .filter(|w| {
                        !(w.app_name.to_lowercase() == active_app_lower
                            && w.window_title.to_lowercase() == active_title_lower)
                    })
                    .take(8)
                    .map(|w| {
                        json!({
                            "appName": w.app_name,
                            "windowTitle": shared_types::redact::redact_secrets_and_pii(&w.window_title),
                        })
                    })
                    .collect();
                if !others.is_empty() {
                    payload.insert("otherVisibleWindows".into(), json!(others));
                }
            }

            let mut appearance: Option<&'static str> = None;
            let mut image_block: Option<Value> = None;
            if include_image {
                if let Some(ref snap) = latest {
                    if !snap.redacted {
                        if let Some(path) = snap.screenshot_path.clone() {
                            let store = state.store.clone();
                            let safe_path = tokio::task::spawn_blocking(move || {
                                resolve_allowed_snapshot_frame_path(&path, &store)
                            })
                            .await
                            .ok()
                            .flatten();
                            if let Some(safe_path) = safe_path {
                                if let Ok(bytes) = tokio::fs::read(&safe_path).await {
                                    if let Some(det) =
                                        crate::image_ops::detect_image_bytes_appearance(&bytes)
                                    {
                                        appearance = Some(det);
                                    }
                                    use base64::Engine;
                                    let b64 =
                                        base64::engine::general_purpose::STANDARD.encode(&bytes);
                                    let mime = snap
                                        .screenshot_mime
                                        .clone()
                                        .unwrap_or_else(|| "image/jpeg".to_string());
                                    image_block = Some(json!({
                                        "type": "image",
                                        "data": b64,
                                        "mimeType": mime
                                    }));
                                }
                            }
                        }
                    }
                }
            }
            let appearance = appearance.unwrap_or_else(perception::detect_system_appearance);
            payload.insert("appearance".into(), json!(appearance));

            let mut content = vec![json!({
                "type": "text",
                "text": serde_json::to_string(&Value::Object(payload)).unwrap_or_default()
            })];
            if let Some(img) = image_block {
                content.push(img);
            }

            Ok(json!({ "content": content }))
        }
        "list_visible_windows" => {
            let app_filter = parse_optional_lower_filter(&args, "appName");
            let query_filter = parse_optional_lower_filter(&args, "query");
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(25)
                .clamp(1, 100) as usize;
            let force_refresh = args
                .get("forceRefresh")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let include_browser_tabs = args
                .get("includeBrowserTabs")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);

            let windows = fetch_visible_windows_cached(state, force_refresh).await?;
            let running_apps = if include_browser_tabs {
                unique_running_app_names(&windows)
            } else {
                Vec::new()
            };

            let filtered: Vec<Value> = windows
                .into_iter()
                .filter(|w| {
                    if let Some(ref af) = app_filter {
                        if !w.app_name.to_lowercase().contains(af.as_str()) {
                            return false;
                        }
                    }
                    if let Some(ref qf) = query_filter {
                        let url_matches = w
                            .url
                            .as_deref()
                            .is_some_and(|u| u.to_lowercase().contains(qf.as_str()));
                        if !w.app_name.to_lowercase().contains(qf.as_str())
                            && !w.window_title.to_lowercase().contains(qf.as_str())
                            && !url_matches
                        {
                            return false;
                        }
                    }
                    true
                })
                .take(limit)
                .map(|w| lean_visible_window_json(&w))
                .collect();

            let mut payload = serde_json::Map::new();
            payload.insert("count".into(), json!(filtered.len()));
            payload.insert("windows".into(), json!(filtered));

            if include_browser_tabs {
                let tab_cb = state.on_list_browser_tabs.clone();
                let tabs = tokio::task::spawn_blocking(move || tab_cb(&running_apps))
                    .await
                    .unwrap_or_default();
                let filtered_tabs: Vec<shared_types::BrowserTabInfo> = tabs
                    .into_iter()
                    .filter(|t| {
                        if let Some(ref af) = app_filter {
                            if !t.app_name.to_lowercase().contains(af.as_str()) {
                                return false;
                            }
                        }
                        if let Some(ref qf) = query_filter {
                            if !t.app_name.to_lowercase().contains(qf.as_str())
                                && !t.title.to_lowercase().contains(qf.as_str())
                                && !t.url.to_lowercase().contains(qf.as_str())
                            {
                                return false;
                            }
                        }
                        true
                    })
                    .take(40)
                    .collect();
                payload.insert("browserTabs".into(), json!(filtered_tabs));
            }

            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&Value::Object(payload)).unwrap_or_default() }]
            }))
        }
        "list_browser_tabs" => {
            let app_filter = parse_optional_lower_filter(&args, "appName");
            let query_filter = parse_optional_lower_filter(&args, "query");
            let localhost_only = args
                .get("localhostOnly")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(40)
                .clamp(1, 100) as usize;

            let running_apps = fetch_visible_windows_cached(state, false)
                .await
                .map(|wins| unique_running_app_names(&wins))
                .unwrap_or_default();
            let tab_cb = state.on_list_browser_tabs.clone();
            let tabs = tokio::task::spawn_blocking(move || tab_cb(&running_apps))
                .await
                .map_err(|e| json!({ "code": -32603, "message": format!("list_browser_tabs join error: {e}") }))?;

            let filtered: Vec<shared_types::BrowserTabInfo> = tabs
                .into_iter()
                .filter(|t| {
                    if localhost_only && !crate::browser_diag::is_loopback_http_url(&t.url) {
                        return false;
                    }
                    if let Some(ref af) = app_filter {
                        if !t.app_name.to_lowercase().contains(af.as_str()) {
                            return false;
                        }
                    }
                    if let Some(ref qf) = query_filter {
                        if !t.app_name.to_lowercase().contains(qf.as_str())
                            && !t.title.to_lowercase().contains(qf.as_str())
                            && !t.url.to_lowercase().contains(qf.as_str())
                        {
                            return false;
                        }
                    }
                    true
                })
                .take(limit)
                .collect();

            let payload = json!({
                "count": filtered.len(),
                "tabs": filtered,
            });
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&payload).unwrap_or_default() }]
            }))
        }
        "get_browser_diagnostics" => {
            let explicit_url = args
                .get("url")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);

            let resolved_url = if let Some(u) = explicit_url {
                u
            } else {
                let running_apps = fetch_visible_windows_cached(state, false)
                    .await
                    .map(|wins| unique_running_app_names(&wins))
                    .unwrap_or_default();
                let tab_cb = state.on_list_browser_tabs.clone();
                let tabs = tokio::task::spawn_blocking(move || tab_cb(&running_apps))
                    .await
                    .unwrap_or_default();
                let from_tabs = tabs
                    .iter()
                    .find(|t| t.is_active && crate::browser_diag::is_loopback_http_url(&t.url))
                    .or_else(|| {
                        tabs.iter()
                            .find(|t| crate::browser_diag::is_loopback_http_url(&t.url))
                    })
                    .map(|t| t.url.clone());

                from_tabs
                    .or_else(|| {
                        state
                            .store
                            .latest_snapshot()
                            .and_then(|s| s.window.url)
                            .filter(|u| crate::browser_diag::is_loopback_http_url(u))
                    })
                    .ok_or_else(|| {
                        json!({
                            "code": -32602,
                            "message": "No open localhost browser tab found; pass an explicit localhost `url` (e.g. 'http://127.0.0.1:4173/')"
                        })
                    })?
            };

            if !crate::browser_diag::is_loopback_http_url(&resolved_url) {
                return Err(json!({
                    "code": -32602,
                    "message": "get_browser_diagnostics only permits localhost/loopback http(s) URLs (127.0.0.1, localhost, [::1])"
                }));
            }

            let color_scheme = match args
                .get("colorScheme")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("dark") => "dark",
                Some("light") => "light",
                _ => {
                    if perception::detect_system_appearance() == "dark" {
                        "dark"
                    } else {
                        "light"
                    }
                }
            };
            let viewport_width = args
                .get("viewportWidth")
                .and_then(|v| v.as_u64())
                .unwrap_or(1440)
                .clamp(320, 3840) as u32;
            let viewport_height = args
                .get("viewportHeight")
                .and_then(|v| v.as_u64())
                .unwrap_or(900)
                .clamp(320, 2160) as u32;
            let cdp_port = args
                .get("cdpPort")
                .and_then(|v| v.as_u64())
                .and_then(|p| u16::try_from(p).ok())
                .filter(|&p| p >= 1024);

            let report = crate::browser_diag::run_localhost_browser_diagnostics(
                &resolved_url,
                color_scheme,
                viewport_width,
                viewport_height,
                cdp_port,
            )
            .await
            .map_err(|msg| json!({ "code": -32602, "message": msg }))?;

            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&report).unwrap_or_default() }]
            }))
        }
        "capture_screen" => {
            let include_image = args
                .get("includeImage")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let include_ax_text = args
                .get("includeAxText")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let max_text_chars = args
                .get("maxTextChars")
                .and_then(|v| v.as_u64())
                .map(|v| (v as usize).clamp(200, 20_000))
                .unwrap_or(DEFAULT_MCP_MAX_TEXT_CHARS);
            let run_ocr = args
                .get("runOcr")
                .and_then(|v| v.as_bool())
                .unwrap_or(!include_image && !include_ax_text);
            let image_opts = parse_image_opts_or_err(&args)?;
            let selector = WindowCaptureSelector {
                window_id: args
                    .get("windowId")
                    .and_then(|v| v.as_u64())
                    .and_then(|v| u32::try_from(v).ok()),
                app_name: args
                    .get("appName")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                title: args
                    .get("title")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                run_ocr,
                include_ax_text,
                max_text_chars: Some(max_text_chars),
            };
            let _capture_permit = state
                .capture_lock
                .acquire()
                .await
                .map_err(|e| json!({ "code": -32603, "message": format!("capture semaphore closed: {e}") }))?;

            if selector.has_target() {
                let (result, frame, pre_processed, pre_cropped) =
                    if let Some(ref cb_opts) = state.on_capture_window_with_opts {
                        let cb = cb_opts.clone();
                        let (r, f, cropped) =
                            tokio::task::spawn_blocking(move || cb(selector, image_opts))
                                .await
                                .map_err(|e| {
                                    json!({ "code": -32603, "message": format!("targeted capture join error: {e}") })
                                })?
                                .map_err(|e| {
                                    json!({ "code": -32603, "message": format!("targeted capture failed: {e}") })
                                })?;
                        (r, f, true, cropped)
                    } else {
                        let cb = state.on_capture_window.clone();
                        let (r, f) = tokio::task::spawn_blocking(move || cb(selector))
                            .await
                            .map_err(|e| {
                                json!({ "code": -32603, "message": format!("targeted capture join error: {e}") })
                            })?
                            .map_err(|e| {
                                json!({ "code": -32603, "message": format!("targeted capture failed: {e}") })
                            })?;
                        (r, f, false, false)
                    };

                let mut meta = lean_targeted_capture_json(&result, max_text_chars);
                let mut appearance: Option<&'static str> = None;
                let mut image_block = None;
                if !result.redacted {
                    if let Some(f) = frame {
                        if pre_processed {
                            // Single-pass path: frame was already cropped, resized, and encoded
                            // once directly from raw RGB pixels (no JPEG decode / re-encode).
                            appearance = f
                                .appearance
                                .or_else(|| crate::image_ops::detect_image_bytes_appearance(&f.bytes));
                            if let Some(obj) = meta.as_object_mut() {
                                if f.width > 0 && f.height > 0 {
                                    obj.insert("screenshotWidth".into(), json!(f.width));
                                    obj.insert("screenshotHeight".into(), json!(f.height));
                                }
                                obj.insert("screenshotMime".into(), json!(f.mime_type));
                                if pre_cropped {
                                    obj.insert("cropped".into(), json!(true));
                                }
                            }
                            if include_image {
                                let mime = f.mime_type.clone();
                                let b64 = tokio::task::spawn_blocking(move || f.to_base64())
                                    .await
                                    .map_err(|e| {
                                        json!({ "code": -32603, "message": format!("image base64 join error: {e}") })
                                    })?;
                                image_block = Some(json!({
                                    "type": "image",
                                    "data": b64,
                                    "mimeType": mime
                                }));
                            }
                        } else if include_image {
                            let encoded = tokio::task::spawn_blocking(move || {
                                encode_processed_mcp_image_with_hint(
                                    &f.bytes,
                                    &f.mime_type,
                                    Some((f.width, f.height)),
                                    f.appearance,
                                    &image_opts,
                                )
                            })
                            .await
                            .map_err(|e| json!({ "code": -32603, "message": format!("image processing join error: {e}") }))?;
                            appearance = Some(encoded.appearance);
                            if let Some(obj) = meta.as_object_mut() {
                                if encoded.width > 0 && encoded.height > 0 {
                                    obj.insert("screenshotWidth".into(), json!(encoded.width));
                                    obj.insert("screenshotHeight".into(), json!(encoded.height));
                                }
                                obj.insert("screenshotMime".into(), json!(encoded.mime_type));
                                if encoded.cropped {
                                    obj.insert("cropped".into(), json!(true));
                                }
                            }
                            image_block = Some(json!({
                                "type": "image",
                                "data": encoded.base64,
                                "mimeType": encoded.mime_type
                            }));
                        } else {
                            appearance = f
                                .appearance
                                .or_else(|| crate::image_ops::detect_image_bytes_appearance(&f.bytes));
                        }
                    }
                }
                let appearance = appearance.unwrap_or_else(perception::detect_system_appearance);
                if let Some(obj) = meta.as_object_mut() {
                    obj.insert("appearance".into(), json!(appearance));
                }
                let mut content = vec![json!({
                    "type": "text",
                    "text": serde_json::to_string(&meta).unwrap_or_default()
                })];
                if let Some(img) = image_block {
                    content.push(img);
                }
                return Ok(json!({ "content": content }));
            }

            let capture_res = if let Some(ref cb_opts) = state.on_capture_with_ocr {
                let cb = cb_opts.clone();
                tokio::task::spawn_blocking(move || cb(run_ocr))
                    .await
                    .map_err(|e| json!({ "code": -32603, "message": format!("capture join error: {e}") }))?
                    .map_err(|e| json!({ "code": -32603, "message": format!("capture failed: {e}") }))?
            } else {
                let cb = state.on_capture.clone();
                tokio::task::spawn_blocking(move || cb())
                    .await
                    .map_err(|e| json!({ "code": -32603, "message": format!("capture join error: {e}") }))?
                    .map_err(|e| json!({ "code": -32603, "message": format!("capture failed: {e}") }))?
            };

            let (snapshot, frame) = capture_res;
            let mut meta = lean_snapshot_json(&snapshot, max_text_chars);
            let mut appearance: Option<&'static str> = None;
            let mut image_block = None;
            if !snapshot.redacted {
                if include_ax_text {
                    let expected_app = snapshot.window.app_name.clone();
                    let expected_title = snapshot.window.window_title.clone();
                    let ax_chars = max_text_chars as i32;
                    let ax_extracted = tokio::task::spawn_blocking(move || {
                        let active = perception::window::inspect_focused_window_basic();
                        if active.is_private
                            || (!expected_app.is_empty()
                                && !active.app_name.eq_ignore_ascii_case(&expected_app))
                        {
                            return None;
                        }
                        let pid = active.pid?;
                        perception::extract_target_window_ax_text(
                            pid,
                            0,
                            Some(&expected_title),
                            1500,
                            ax_chars,
                            500,
                        )
                    })
                    .await
                    .ok()
                    .flatten();
                    if let Some(ax) = ax_extracted {
                        let redacted = shared_types::redact::redact_secrets_and_pii(&ax.text);
                        let trimmed = redacted.trim();
                        if !trimmed.is_empty() {
                            if let Some(obj) = meta.as_object_mut() {
                                let mut chars = trimmed.chars();
                                let taken: String = chars.by_ref().take(max_text_chars).collect();
                                if chars.next().is_some() {
                                    obj.insert(
                                        "axText".into(),
                                        json!(format!("{}…", taken.trim_end())),
                                    );
                                    obj.insert("textTruncated".into(), json!(true));
                                } else {
                                    obj.insert("axText".into(), json!(taken));
                                }
                            }
                        }
                    }
                }
                if let Some(f) = frame {
                    if include_image {
                        let encoded = tokio::task::spawn_blocking(move || {
                            encode_processed_mcp_image_with_hint(
                                &f.bytes,
                                &f.mime_type,
                                Some((f.width, f.height)),
                                f.appearance,
                                &image_opts,
                            )
                        })
                        .await
                        .map_err(|e| json!({ "code": -32603, "message": format!("image processing join error: {e}") }))?;
                        appearance = Some(encoded.appearance);
                        if let Some(obj) = meta.as_object_mut() {
                            if encoded.width > 0 && encoded.height > 0 {
                                obj.insert("screenshotWidth".into(), json!(encoded.width));
                                obj.insert("screenshotHeight".into(), json!(encoded.height));
                            }
                            obj.insert("screenshotMime".into(), json!(encoded.mime_type));
                            if encoded.cropped {
                                obj.insert("cropped".into(), json!(true));
                            }
                        }
                        image_block = Some(json!({
                            "type": "image",
                            "data": encoded.base64,
                            "mimeType": encoded.mime_type
                        }));
                    } else {
                        appearance = f
                            .appearance
                            .or_else(|| crate::image_ops::detect_image_bytes_appearance(&f.bytes));
                    }
                }
            }
            let appearance = appearance.unwrap_or_else(perception::detect_system_appearance);
            if let Some(obj) = meta.as_object_mut() {
                obj.insert("appearance".into(), json!(appearance));
            }
            let mut content = vec![json!({
                "type": "text",
                "text": serde_json::to_string(&meta).unwrap_or_default()
            })];
            if let Some(img) = image_block {
                content.push(img);
            }
            Ok(json!({ "content": content }))
        }
        "list_context_history" => {
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(10)
                .min(30) as usize;
            let store = state.store.clone();
            let (snapshots, transcripts) = tokio::task::spawn_blocking(move || {
                let snapshots: Vec<Value> = store
                    .list_snapshots(limit)
                    .iter()
                    .map(lean_history_item_json)
                    .collect();
                let transcripts: Vec<Value> = store
                    .recent_transcripts(limit)
                    .iter()
                    .map(lean_transcript_json)
                    .collect();
                (snapshots, transcripts)
            })
            .await
            .map_err(|e| {
                json!({ "code": -32603, "message": format!("list_context_history join error: {e}") })
            })?;
            let payload = json!({
                "snapshots": snapshots,
                "transcripts": transcripts,
            });
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&payload).unwrap_or_default() }]
            }))
        }
        "list_hud_cards" => {
            let source_filter = args
                .get("source")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_ascii_lowercase);
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(20)
                .clamp(1, 50) as usize;
            let cards: Vec<HudCard> = state
                .cards
                .read()
                .iter()
                .filter(|c| {
                    source_filter
                        .as_deref()
                        .is_none_or(|s| c.source.eq_ignore_ascii_case(s))
                })
                .take(limit)
                .cloned()
                .collect();
            let payload = json!({
                "count": cards.len(),
                "cards": cards,
            });
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&payload).unwrap_or_default() }]
            }))
        }
        "push_hud_card" => {
            let title = args
                .get("title")
                .and_then(|v| v.as_str())
                .ok_or_else(|| json!({ "code": -32602, "message": "missing title" }))?;
            let markdown = args
                .get("markdown")
                .and_then(|v| v.as_str())
                .ok_or_else(|| json!({ "code": -32602, "message": "missing markdown" }))?;
            let subtitle = args
                .get("subtitle")
                .and_then(|v| v.as_str())
                .map(ToString::to_string);
            let source = args
                .get("source")
                .and_then(|v| v.as_str())
                .unwrap_or("mcp-agent");
            let status = parse_card_status(args.get("status").and_then(|v| v.as_str()));

            let mut card = HudCard::new(title, subtitle, markdown, source, status);
            if let Some(id) = args.get("id").and_then(|v| v.as_str()) {
                card.id = id.to_string();
            }
            if let Some(webhook) = args.get("webhookUrl").and_then(|v| v.as_str()) {
                card.actions.push(HudCardAction {
                    id: "webhook".to_string(),
                    label: "Run Automation".to_string(),
                    style: HudActionStyle::Primary,
                    kind: HudActionKind::RunWebhook,
                    payload: Some(webhook.to_string()),
                });
            }
            if let Err(err) = sanitize_and_validate_card(&mut card) {
                return Err(json!({ "code": -32602, "message": format!("invalid card: {err}") }));
            }
            let saved = state.upsert_card(card);
            Ok(json!({
                "content": [{ "type": "text", "text": json!({ "cardId": saved.id, "ok": true }).to_string() }]
            }))
        }
        "update_hud_card" => {
            let id = args
                .get("id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| json!({ "code": -32602, "message": "missing id" }))?;
            let markdown = args
                .get("markdown")
                .and_then(|v| v.as_str())
                .ok_or_else(|| json!({ "code": -32602, "message": "missing markdown" }))?;
            let status = args
                .get("status")
                .and_then(|v| v.as_str())
                .map(|s| parse_card_status(Some(s)));

            let mut capped_markdown = markdown.to_string();
            truncate_bytes_utf8(&mut capped_markdown, MAX_CARD_MARKDOWN_BYTES);

            let updated = {
                let mut guard = state.cards.write();
                if let Some(card) = guard.iter_mut().find(|c| c.id == id) {
                    card.markdown = capped_markdown;
                    if let Some(st) = status {
                        card.status = st;
                    }
                    card.updated_at = Utc::now();
                    Some(card.clone())
                } else {
                    None
                }
            };
            if let Some(card) = updated {
                let _ = state.events_tx.send(HudEvent::CardUpserted(Box::new(card)));
                Ok(json!({ "content": [{ "type": "text", "text": "{\"ok\":true}" }] }))
            } else {
                Err(json!({ "code": -32602, "message": format!("card not found: {id}") }))
            }
        }
        "dismiss_hud_card" => {
            let id = args
                .get("id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| json!({ "code": -32602, "message": "missing id" }))?;
            let removed = state.dismiss_card(id);
            Ok(json!({
                "content": [{ "type": "text", "text": json!({ "removed": removed }).to_string() }]
            }))
        }
        "push_attention_item" => {
            let title = args
                .get("title")
                .and_then(|v| v.as_str())
                .ok_or_else(|| json!({ "code": -32602, "message": "missing title" }))?;
            let preview = args
                .get("preview")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let priority = match args
                .get("priority")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("blocked") => AttentionPriority::Blocked,
                Some("urgent") => AttentionPriority::Urgent,
                Some("info") => AttentionPriority::Info,
                _ => AttentionPriority::Ready,
            };
            let url = args
                .get("url")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let app_name = args
                .get("appName")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let window_title_contains = args
                .get("windowTitleContains")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);

            let focus_target = if let Some(u) = url {
                AttentionFocusTarget::OpenUrl { url: u.to_string() }
            } else if let Some(app) = app_name {
                AttentionFocusTarget::FocusWindow {
                    app_name: app.to_string(),
                    pid: None,
                    window_title_contains: window_title_contains.clone(),
                }
            } else {
                return Err(json!({
                    "code": -32602,
                    "message": "push_attention_item requires either 'url' or 'appName'"
                }));
            };

            let auto_resolve_context = args
                .get("autoResolveContextKey")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let auto_resolve_url = args
                .get("autoResolveUrlPrefix")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .or_else(|| url.map(ToString::to_string));
            let auto_resolve = if auto_resolve_context.is_some()
                || auto_resolve_url.is_some()
                || app_name.is_some()
            {
                Some(AttentionAutoResolve {
                    context_key_prefix: auto_resolve_context,
                    url_prefix: auto_resolve_url,
                    app_name: if url.is_none() {
                        app_name.map(ToString::to_string)
                    } else {
                        None
                    },
                    window_title_contains: if url.is_none() {
                        window_title_contains
                    } else {
                        None
                    },
                })
            } else {
                None
            };

            let req = PushAttentionItemRequest {
                dedupe_key: args
                    .get("dedupeKey")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string),
                source_id: args
                    .get("source")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string)
                    .or_else(|| Some("mcp".to_string())),
                source_label: args
                    .get("sourceLabel")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string),
                priority,
                reason: args
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string),
                title: title.to_string(),
                subtitle: args
                    .get("subtitle")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string),
                preview: preview.to_string(),
                focus_target,
                auto_resolve,
                ttl_secs: args.get("ttlSecs").and_then(|v| v.as_u64()),
            };

            match state.upsert_attention_item(req) {
                Ok(saved) => Ok(json!({
                    "content": [{ "type": "text", "text": json!({ "id": saved.id, "dedupeKey": saved.dedupe_key, "ok": true }).to_string() }]
                })),
                Err(err) => Err(json!({ "code": -32602, "message": err })),
            }
        }
        "list_attention_items" => {
            let include_history = args
                .get("includeHistory")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let history_limit = args
                .get("historyLimit")
                .and_then(|v| v.as_u64())
                .unwrap_or(15)
                .clamp(1, shared_types::attention::MAX_ATTENTION_HISTORY as u64)
                as usize;
            let snapshot = state.attention_snapshot();
            let mut val = serde_json::to_value(&snapshot).unwrap_or_else(|_| json!({}));
            if include_history {
                let history = state.attention_queue.read().recent_history(history_limit);
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("history".to_string(), json!(history));
                }
            }
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&val).unwrap_or_default() }]
            }))
        }
        "resolve_attention_item" => {
            let id = args
                .get("id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| json!({ "code": -32602, "message": "missing id" }))?;
            let removed = state.resolve_attention_item(id);
            Ok(json!({
                "content": [{ "type": "text", "text": json!({ "removed": removed }).to_string() }]
            }))
        }
        "search_memory" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| json!({ "code": -32602, "message": "missing query" }))?;
            let kind = args
                .get("kind")
                .and_then(|v| v.as_str())
                .filter(|k| *k != "all");
            let since_minutes = args
                .get("sinceMinutes")
                .and_then(|v| v.as_u64())
                .map(|m| m.clamp(1, 43_200));
            let start_ms = args.get("startTime").and_then(parse_time_arg_ms);
            let end_ms = args.get("endTime").and_then(parse_time_arg_ms);
            let query = query.to_string();
            let kind = kind.map(str::to_string);
            let app_name = args
                .get("appName")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let domain = args
                .get("domain")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(10)
                .clamp(1, 50) as usize;
            let store = state.store.clone();
            let hits = tokio::task::spawn_blocking(move || {
                store.search_memory_filtered(
                    &query,
                    kind.as_deref(),
                    since_minutes,
                    start_ms,
                    end_ms,
                    app_name.as_deref(),
                    domain.as_deref(),
                    limit,
                )
            })
            .await
            .map_err(|e| json!({ "code": -32603, "message": format!("search_memory join error: {e}") }))?;
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&json!({ "hits": hits })).unwrap_or_default() }]
            }))
        }
        "get_recent_moments" => {
            let secs_start = args
                .get("secondsAgoStart")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
                .min(180);
            let secs_end = args
                .get("secondsAgoEnd")
                .and_then(|v| v.as_u64())
                .unwrap_or(90)
                .clamp(1, 180);
            let (near_secs, far_secs) = if secs_start <= secs_end {
                (secs_start, secs_end)
            } else {
                (secs_end, secs_start)
            };
            let app_name = args
                .get("appName")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let title_contains = parse_optional_lower_filter(&args, "titleContains");
            let url_contains = parse_optional_lower_filter(&args, "urlContains");
            let dedupe_by_page = parse_dedupe_by_page(&args);
            let only_with_changes = args
                .get("onlyWithChanges")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let contact_sheet = args
                .get("contactSheet")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let include_top_images = args
                .get("includeTopImages")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
                .min(4) as usize;
            let image_opts = parse_image_opts_or_err(&args)?;
            let default_limit = if contact_sheet { 9 } else { 12 };
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(default_limit)
                .clamp(1, if contact_sheet { 9 } else { 30 }) as usize;

            let now = Utc::now();
            let now_ms = now.timestamp_millis();
            let start_ms = now_ms.saturating_sub((far_secs as i64).saturating_mul(1000));
            let end_ms = now_ms.saturating_sub((near_secs as i64).saturating_mul(1000));
            let fetch_limit =
                if dedupe_by_page || title_contains.is_some() || url_contains.is_some() {
                    limit.saturating_mul(6).clamp(limit, 180)
                } else {
                    limit
                };

            let store = state.store.clone();
            let app_filter = app_name.clone();
            let (summaries, sheet_jpeg, top_images, source_tier) =
                tokio::task::spawn_blocking(move || {
                    let hot_raw = store.query_hot_moments(
                        start_ms,
                        end_ms,
                        app_filter.as_deref(),
                        only_with_changes,
                        fetch_limit,
                    );
                    if !hot_raw.is_empty() {
                        let filtered: Vec<_> = hot_raw
                            .into_iter()
                            .filter(|m| {
                                matches_title_and_url_filters(
                                    &m.window_title,
                                    m.url.as_deref(),
                                    title_contains.as_deref(),
                                    url_contains.as_deref(),
                                )
                            })
                            .collect();
                        let selected: Vec<_> = if dedupe_by_page {
                            let mut seen = std::collections::HashSet::new();
                            let mut rev_kept = Vec::with_capacity(limit);
                            for m in filtered.into_iter().rev() {
                                let key = page_dedupe_key(
                                    &m.app_name,
                                    m.url.as_deref(),
                                    &m.window_title,
                                );
                                if seen.insert(key) {
                                    rev_kept.push(m);
                                    if rev_kept.len() >= limit {
                                        break;
                                    }
                                }
                            }
                            rev_kept.reverse();
                            rev_kept
                        } else if filtered.len() > limit {
                            filtered[filtered.len() - limit..].to_vec()
                        } else {
                            filtered
                        };

                        let summaries: Vec<context_engine::HotUiMomentSummary> = selected
                            .iter()
                            .enumerate()
                            .map(|(i, m)| {
                                m.to_summary(now, if contact_sheet { Some(i + 1) } else { None })
                            })
                            .collect();
                        let sheet = if contact_sheet && !selected.is_empty() {
                            let pairs: Vec<(usize, &[u8])> = selected
                                .iter()
                                .enumerate()
                                .map(|(i, m)| (i + 1, m.image_bytes.as_slice()))
                                .collect();
                            crate::contact_sheet::build_contact_sheet_jpeg(&pairs).ok()
                        } else {
                            None
                        };
                        let mut top_imgs: Vec<(String, EncodedMcpImage)> = Vec::new();
                        if include_top_images > 0 {
                            let candidates: Vec<_> = selected
                                .iter()
                                .rev()
                                .filter(|m| !m.image_bytes.is_empty())
                                .take(include_top_images)
                                .collect();
                            if candidates.len() <= 1 {
                                for m in candidates.into_iter().rev() {
                                    let enc = encode_processed_mcp_image(
                                        &m.image_bytes,
                                        &m.image_mime,
                                        &image_opts,
                                    );
                                    top_imgs.push((m.id.clone(), enc));
                                }
                            } else {
                                top_imgs = std::thread::scope(|scope| {
                                    let handles: Vec<_> = candidates
                                        .into_iter()
                                        .rev()
                                        .map(|m| {
                                            scope.spawn(move || {
                                                (
                                                    m.id.clone(),
                                                    encode_processed_mcp_image(
                                                        &m.image_bytes,
                                                        &m.image_mime,
                                                        &image_opts,
                                                    ),
                                                )
                                            })
                                        })
                                        .collect();
                                    handles
                                        .into_iter()
                                        .filter_map(|h| h.join().ok())
                                        .collect()
                                });
                            }
                        }
                        return (summaries, sheet, top_imgs, "hot_ram_ring");
                    }

                    // Graceful fallback to recent Tier-2 snapshots in SQLite when hot RAM ring has none.
                    let snaps = store.get_snapshots_in_range(
                        start_ms,
                        end_ms,
                        fetch_limit.saturating_mul(2),
                    );
                    let app_lc = app_filter
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_ascii_lowercase());
                    let matching: Vec<_> = snaps
                        .into_iter()
                        .filter(|s| !s.redacted)
                        .filter(|s| {
                            app_lc.as_ref().is_none_or(|af| {
                                s.window.app_name.to_ascii_lowercase().contains(af)
                                    || s.window.window_title.to_ascii_lowercase().contains(af)
                            })
                        })
                        .filter(|s| {
                            matches_title_and_url_filters(
                                &s.window.window_title,
                                s.window.url.as_deref(),
                                title_contains.as_deref(),
                                url_contains.as_deref(),
                            )
                        })
                        .collect();

                    let selected: Vec<_> = if dedupe_by_page {
                        let mut seen = std::collections::HashSet::new();
                        let mut rev_kept = Vec::with_capacity(limit);
                        for s in matching.into_iter().rev() {
                            let key = page_dedupe_key(
                                &s.window.app_name,
                                s.window.url.as_deref(),
                                &s.window.window_title,
                            );
                            if seen.insert(key) {
                                rev_kept.push(s);
                                if rev_kept.len() >= limit {
                                    break;
                                }
                            }
                        }
                        rev_kept.reverse();
                        rev_kept
                    } else if matching.len() > limit {
                        matching[matching.len() - limit..].to_vec()
                    } else {
                        matching
                    };

                    let mut prev_text = String::new();
                    let mut summaries = Vec::with_capacity(selected.len());
                    let mut disk_frames: Vec<(usize, Vec<u8>)> = Vec::new();
                    let mut kept_snaps = Vec::with_capacity(selected.len());
                    for s in &selected {
                        let added_text = if prev_text.is_empty() {
                            String::new()
                        } else {
                            context_engine::compute_added_lines(&prev_text, &s.combined_text, 600)
                        };
                        let had_prev = !prev_text.is_empty();
                        prev_text = s.combined_text.clone();
                        if only_with_changes && had_prev && added_text.trim().is_empty() {
                            continue;
                        }
                        let slot_idx = summaries.len() + 1;
                        let seconds_ago = now
                            .signed_duration_since(s.timestamp)
                            .num_seconds()
                            .max(0);
                        let mut has_image = false;
                        if contact_sheet {
                            if let Some(ref p) = s.screenshot_path {
                                if let Some(safe) = resolve_allowed_snapshot_frame_path(p, &store) {
                                    if let Ok(bytes) = std::fs::read(&safe) {
                                        has_image = !bytes.is_empty();
                                        disk_frames.push((slot_idx, bytes));
                                    }
                                }
                            }
                        } else {
                            has_image = s.screenshot_path.is_some();
                        }
                        kept_snaps.push(s);
                        summaries.push(context_engine::HotUiMomentSummary {
                            slot: if contact_sheet { Some(slot_idx) } else { None },
                            id: s.id.to_string(),
                            timestamp: s.timestamp,
                            seconds_ago,
                            trigger: "snapshot".to_string(),
                            trigger_label: None,
                            app_name: s.window.app_name.clone(),
                            window_title: s.window.window_title.clone(),
                            url: s.window.url.clone(),
                            context_label: s.window.context_label.clone(),
                            added_text,
                            excerpt: context_engine::clean_screen_excerpt(&s.combined_text, 220),
                            width: s.screenshot_width.unwrap_or(0),
                            height: s.screenshot_height.unwrap_or(0),
                            has_image,
                        });
                    }
                    let sheet = if contact_sheet && !disk_frames.is_empty() {
                        let refs: Vec<(usize, &[u8])> = disk_frames
                            .iter()
                            .map(|(slot, b)| (*slot, b.as_slice()))
                            .collect();
                        crate::contact_sheet::build_contact_sheet_jpeg(&refs).ok()
                    } else {
                        None
                    };
                    let mut top_imgs: Vec<(String, EncodedMcpImage)> = Vec::new();
                    if include_top_images > 0 {
                        let mut disk_candidates: Vec<(String, Vec<u8>, String)> = Vec::new();
                        for s in kept_snaps.into_iter().rev() {
                            if let Some(ref p) = s.screenshot_path {
                                if let Some(safe) = resolve_allowed_snapshot_frame_path(p, &store) {
                                    if let Ok(bytes) = std::fs::read(&safe) {
                                        if !bytes.is_empty() {
                                            let orig_mime = s
                                                .screenshot_mime
                                                .as_deref()
                                                .unwrap_or("image/jpeg")
                                                .to_string();
                                            disk_candidates.push((
                                                s.id.to_string(),
                                                bytes,
                                                orig_mime,
                                            ));
                                            if disk_candidates.len() >= include_top_images {
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        disk_candidates.reverse();
                        if disk_candidates.len() <= 1 {
                            for (id, bytes, orig_mime) in disk_candidates {
                                let enc =
                                    encode_processed_mcp_image(&bytes, &orig_mime, &image_opts);
                                top_imgs.push((id, enc));
                            }
                        } else {
                            top_imgs = std::thread::scope(|scope| {
                                let handles: Vec<_> = disk_candidates
                                    .into_iter()
                                    .map(|(id, bytes, orig_mime)| {
                                        let opts_ref = &image_opts;
                                        scope.spawn(move || {
                                            let enc = encode_processed_mcp_image(
                                                &bytes,
                                                &orig_mime,
                                                opts_ref,
                                            );
                                            (id, enc)
                                        })
                                    })
                                    .collect();
                                handles
                                    .into_iter()
                                    .filter_map(|h| h.join().ok())
                                    .collect()
                            });
                        }
                    }
                    (summaries, sheet, top_imgs, "sqlite_snapshots")
                })
                .await
                .map_err(|e| json!({ "code": -32603, "message": format!("get_recent_moments join error: {e}") }))?;

            let included_ids: Vec<&str> = top_images.iter().map(|(id, _)| id.as_str()).collect();
            let mut payload = json!({
                "source": source_tier,
                "windowSecondsAgo": { "start": near_secs, "end": far_secs },
                "dedupeBy": if dedupe_by_page { "page" } else { "none" },
                "contactSheetAttached": sheet_jpeg.is_some(),
                "moments": summaries,
            });
            if !included_ids.is_empty() {
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("includedImageMomentIds".into(), json!(included_ids));
                }
            }
            let mut content = vec![json!({
                "type": "text",
                "text": serde_json::to_string(&payload).unwrap_or_default()
            })];
            if let Some((jpeg_bytes, _, _)) = sheet_jpeg {
                use base64::Engine;
                let b64 = base64::engine::general_purpose::STANDARD.encode(&jpeg_bytes);
                content.push(json!({
                    "type": "image",
                    "data": b64,
                    "mimeType": "image/jpeg"
                }));
            }
            for (_, enc) in top_images {
                content.push(json!({
                    "type": "image",
                    "data": enc.base64,
                    "mimeType": enc.mime_type
                }));
            }
            Ok(json!({ "content": content }))
        }
        "get_timeline" => {
            let start_ms = args.get("startTime").and_then(parse_time_arg_ms);
            let end_ms = args.get("endTime").and_then(parse_time_arg_ms);
            let since_minutes = if start_ms.is_some() {
                args.get("sinceMinutes")
                    .and_then(|v| v.as_u64())
                    .map(|m| m.clamp(1, 43_200))
            } else {
                Some(
                    args.get("sinceMinutes")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(30)
                        .clamp(1, 43_200),
                )
            };
            let app_name = args
                .get("appName")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let domain = args
                .get("domain")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let title_contains = parse_optional_lower_filter(&args, "titleContains");
            let url_contains = parse_optional_lower_filter(&args, "urlContains");
            let dedupe_by_page = parse_dedupe_by_page(&args);
            let include_voice_events = args
                .get("includeVoiceEvents")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(40)
                .clamp(1, 200) as usize;
            let fetch_limit =
                if dedupe_by_page || title_contains.is_some() || url_contains.is_some() {
                    limit.saturating_mul(6).clamp(limit, 600)
                } else {
                    limit
                };
            let store = state.store.clone();
            let app_filter_voice = app_name.clone();
            let raw_items = tokio::task::spawn_blocking(move || {
                store.get_timeline_filtered(
                    since_minutes,
                    start_ms,
                    end_ms,
                    app_name.as_deref(),
                    domain.as_deref(),
                    fetch_limit,
                )
            })
            .await
            .map_err(|e| json!({ "code": -32603, "message": format!("get_timeline join error: {e}") }))?;

            let has_screen_filter = title_contains.is_some() || url_contains.is_some();
            let filtered_items: Vec<shared_types::TimelineItem> = raw_items
                .into_iter()
                .filter(|item| match item {
                    shared_types::TimelineItem::Screen {
                        window_title, url, ..
                    } => matches_title_and_url_filters(
                        window_title,
                        url.as_deref(),
                        title_contains.as_deref(),
                        url_contains.as_deref(),
                    ),
                    shared_types::TimelineItem::Transcript { .. } => !has_screen_filter,
                })
                .collect();

            let mut items: Vec<shared_types::TimelineItem> = if dedupe_by_page {
                let mut deduped: Vec<shared_types::TimelineItem> =
                    Vec::with_capacity(filtered_items.len());
                let mut last_screen_key: Option<String> = None;
                for item in filtered_items {
                    match &item {
                        shared_types::TimelineItem::Screen {
                            app_name,
                            window_title,
                            url,
                            ..
                        } => {
                            let key = page_dedupe_key(app_name, url.as_deref(), window_title);
                            if last_screen_key.as_deref() == Some(key.as_str()) {
                                // Replace previous screen item in the same consecutive page run with the newest settled frame.
                                if let Some(prev_idx) = deduped
                                    .iter()
                                    .rposition(|it| matches!(it, shared_types::TimelineItem::Screen { .. }))
                                {
                                    deduped[prev_idx] = item;
                                } else {
                                    deduped.push(item);
                                }
                            } else {
                                last_screen_key = Some(key);
                                deduped.push(item);
                            }
                        }
                        shared_types::TimelineItem::Transcript { .. } => {
                            deduped.push(item);
                        }
                    }
                }
                deduped
            } else {
                filtered_items
            };
            if items.len() > limit {
                let start = items.len() - limit;
                items.drain(0..start);
            }

            if !include_voice_events {
                return Ok(json!({
                    "content": [{ "type": "text", "text": serde_json::to_string(&json!({ "items": items })).unwrap_or_default() }]
                }));
            }

            let voice_window_secs = if let Some(s_ms) = start_ms {
                let now_ms = Utc::now().timestamp_millis();
                ((now_ms.saturating_sub(s_ms)) / 1000).clamp(60, 604_800) as u64
            } else {
                since_minutes
                    .unwrap_or(30)
                    .saturating_mul(60)
                    .clamp(60, 604_800)
            };
            let voice_cb = state.on_dev_voice_events.clone();
            let voice_events = tokio::task::spawn_blocking(move || match voice_cb {
                Some(cb) => cb(voice_window_secs, None, None, app_filter_voice, limit),
                None => Vec::new(),
            })
            .await
            .map_err(|e| json!({ "code": -32603, "message": format!("get_timeline voice events join error: {e}") }))?;

            let mut merged: Vec<(i64, Value)> = Vec::with_capacity(items.len() + voice_events.len());
            for item in items {
                let ts_ms = match &item {
                    shared_types::TimelineItem::Screen { timestamp, .. }
                    | shared_types::TimelineItem::Transcript { timestamp, .. } => {
                        timestamp.timestamp_millis()
                    }
                };
                if let Ok(v) = serde_json::to_value(item) {
                    merged.push((ts_ms, v));
                }
            }
            for ev in voice_events {
                let Some(ts_str) = ev.get("ts").and_then(Value::as_str) else {
                    continue;
                };
                let Ok(ts) = chrono::DateTime::parse_from_rfc3339(ts_str) else {
                    continue;
                };
                let ts_ms = ts.timestamp_millis();
                if let Some(s_ms) = start_ms {
                    if ts_ms < s_ms {
                        continue;
                    }
                }
                if let Some(e_ms) = end_ms {
                    if ts_ms > e_ms {
                        continue;
                    }
                }
                let mut wrapped = ev.clone();
                if let Some(obj) = wrapped.as_object_mut() {
                    obj.insert("timestamp".to_string(), json!(ts_str));
                    obj.insert("source".to_string(), json!("dev_recorder"));
                    if let Some(raw_kind) = obj.get("kind").and_then(Value::as_str).map(str::to_string)
                    {
                        obj.insert("voiceKind".to_string(), json!(raw_kind));
                        obj.insert("kind".to_string(), json!("voice_event"));
                    }
                }
                merged.push((ts_ms, wrapped));
            }
            merged.sort_by_key(|(ts, _)| *ts);
            if merged.len() > limit {
                let start = merged.len() - limit;
                merged.drain(0..start);
            }
            let merged_items: Vec<Value> = merged.into_iter().map(|(_, v)| v).collect();
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&json!({ "items": merged_items })).unwrap_or_default() }]
            }))
        }
        "get_transcript_window" => {
            let since_minutes = Some(
                args.get("sinceMinutes")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(30)
                    .clamp(1, 43_200),
            );
            let speaker = args
                .get("speaker")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(60)
                .clamp(1, 200) as usize;
            let store = state.store.clone();
            let segments = tokio::task::spawn_blocking(move || {
                store.get_transcript_window(since_minutes, None, None, speaker.as_deref(), limit)
            })
            .await
            .map_err(|e| json!({ "code": -32603, "message": format!("get_transcript_window join error: {e}") }))?;
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&json!({ "segments": segments })).unwrap_or_default() }]
            }))
        }
        "get_snapshot_frame" => {
            let include_image = args
                .get("includeImage")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let image_opts = parse_image_opts_or_err(&args)?;

            let batch_ids: Option<Vec<String>> = args
                .get("snapshotIds")
                .or_else(|| args.get("momentIds"))
                .and_then(|v| v.as_array())
                .map(|arr| {
                    let mut out = Vec::new();
                    for item in arr {
                        if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                            if !out.iter().any(|existing| existing == s) {
                                out.push(s.to_string());
                            }
                        }
                    }
                    out
                });

            if let Some(ids) = batch_ids {
                if ids.is_empty() || ids.len() > 4 {
                    return Err(json!({
                        "code": -32602,
                        "message": "snapshotIds/momentIds must contain between 1 and 4 non-empty IDs"
                    }));
                }
                let results = futures_util::future::join_all(ids.iter().map(|id| async move {
                    let res =
                        resolve_single_snapshot_frame_for_mcp(state, id, include_image, image_opts)
                            .await;
                    (id.clone(), res)
                }))
                .await;
                let mut frames = Vec::with_capacity(ids.len());
                let mut missing = Vec::new();
                let mut image_blocks = Vec::new();
                for (id, res) in results {
                    match res {
                        Ok((meta, img)) => {
                            frames.push(meta);
                            if let Some(block) = img {
                                image_blocks.push(block);
                            }
                        }
                        Err(reason) => {
                            missing.push(json!({ "id": id, "reason": reason }));
                        }
                    }
                }
                let mut payload = json!({
                    "count": frames.len(),
                    "frames": frames,
                });
                if !missing.is_empty() {
                    if let Some(obj) = payload.as_object_mut() {
                        obj.insert("missing".into(), json!(missing));
                    }
                }
                let mut content = vec![json!({
                    "type": "text",
                    "text": serde_json::to_string(&payload).unwrap_or_default()
                })];
                content.extend(image_blocks);
                return Ok(json!({ "content": content }));
            }

            let snapshot_id = args
                .get("snapshotId")
                .or_else(|| args.get("momentId"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| json!({ "code": -32602, "message": "missing snapshotId or snapshotIds" }))?
                .to_string();

            let (meta, img_block) =
                resolve_single_snapshot_frame_for_mcp(state, &snapshot_id, include_image, image_opts)
                    .await
                    .map_err(|msg| json!({ "code": -32602, "message": msg }))?;

            let mut content = vec![json!({
                "type": "text",
                "text": serde_json::to_string(&meta).unwrap_or_default()
            })];
            if let Some(block) = img_block {
                content.push(block);
            }
            Ok(json!({ "content": content }))
        }
        "get_dashcam_status" => {
            let status_cb = state.on_dashcam_status.clone();
            let store = state.store.clone();
            let status = tokio::task::spawn_blocking(move || match status_cb {
                Some(cb) => cb(),
                None => store.dashcam_status(&shared_types::DashcamSettings::default(), false),
            })
            .await
            .map_err(|e| json!({ "code": -32603, "message": format!("get_dashcam_status join error: {e}") }))?;
            let mut val = serde_json::to_value(&status).unwrap_or_else(|_| json!({}));
            if let Some(obj) = val.as_object_mut() {
                obj.insert("serverVersion".into(), json!(env!("CARGO_PKG_VERSION")));
                obj.insert("gitHead".into(), json!(state.git_head));
                obj.insert("toolCount".into(), json!(mcp_registered_tool_names().len()));
            }
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&val).unwrap_or_default() }]
            }))
        }
        "get_runtime_status" => {
            let include_analytics_days = args
                .get("includeMcpAnalyticsDays")
                .and_then(|v| v.as_u64())
                .map(|d| (d as u32).clamp(1, 365));
            let perf = PipelinePerfReport {
                context_pipeline: context_engine::global_pipeline_perf().snapshot(),
                mcp: state.mcp_usage.read().clone(),
            };
            let runtime_cb = state.on_runtime_status.clone();
            let store = state.store.clone();
            let mut runtime = tokio::task::spawn_blocking(move || match runtime_cb {
                Some(cb) => cb(),
                None => json!({ "available": false }),
            })
            .await
            .map_err(|e| json!({ "code": -32603, "message": format!("get_runtime_status join error: {e}") }))?;
            if let Some(obj) = runtime.as_object_mut() {
                obj.insert(
                    "perf".to_string(),
                    serde_json::to_value(&perf).unwrap_or_else(|_| json!({})),
                );
                if let Some(days) = include_analytics_days {
                    let registered = mcp_registered_tool_names();
                    let analytics = tokio::task::spawn_blocking(move || {
                        store.query_mcp_tool_usage_analytics(days, &registered)
                    })
                    .await
                    .ok()
                    .and_then(Result::ok);
                    if let Some(summary) = analytics {
                        obj.insert(
                            "mcpAnalytics".to_string(),
                            serde_json::to_value(&summary).unwrap_or_else(|_| json!({})),
                        );
                    }
                }
            }
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&runtime).unwrap_or_default() }]
            }))
        }
        "get_recent_voice_events" => {
            let window_secs = args
                .get("windowSecs")
                .and_then(|v| v.as_u64())
                .unwrap_or(300)
                .clamp(1, 604_800);
            let since_ts_ms = args.get("sinceTsMs").and_then(|v| v.as_i64());
            let kind = args
                .get("kind")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"))
                .map(ToString::to_string);
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(40)
                .clamp(1, 200) as usize;
            let cb = state.on_dev_voice_events.clone();
            let events = tokio::task::spawn_blocking(move || match cb {
                Some(cb) => cb(window_secs, since_ts_ms, kind, query, limit),
                None => Vec::new(),
            })
            .await
            .map_err(|e| json!({ "code": -32603, "message": format!("get_recent_voice_events join error: {e}") }))?;
            let newest_ts_ms = events
                .last()
                .and_then(|e| e.get("ts").and_then(Value::as_str))
                .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                .map(|dt| dt.timestamp_millis());
            let payload = json!({
                "windowSecs": window_secs,
                "sinceTsMs": since_ts_ms,
                "newestTsMs": newest_ts_ms,
                "count": events.len(),
                "events": events,
            });
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&payload).unwrap_or_default() }]
            }))
        }
        "inspect_voice_bundle" => {
            let id = args
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| json!({ "code": -32602, "message": "missing id" }))?
                .to_string();
            let max_passes = args
                .get("maxPasses")
                .and_then(|v| v.as_u64())
                .unwrap_or(12)
                .clamp(1, 50) as usize;
            let max_log_lines = args
                .get("maxLogLines")
                .and_then(|v| v.as_u64())
                .unwrap_or(60)
                .clamp(1, 300) as usize;
            let cb = state.on_dev_voice_bundle.clone();
            let bundle = tokio::task::spawn_blocking(move || match cb {
                Some(cb) => cb(id, max_passes, max_log_lines),
                None => None,
            })
            .await
            .map_err(|e| json!({ "code": -32603, "message": format!("inspect_voice_bundle join error: {e}") }))?;
            match bundle {
                Some(found) => Ok(json!({
                    "content": [{ "type": "text", "text": serde_json::to_string(&found).unwrap_or_default() }]
                })),
                None => Err(json!({ "code": -32602, "message": "voice bundle not found" })),
            }
        }
        "get_recent_runtime_logs" => {
            let filter = args
                .get("filter")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(150)
                .clamp(1, 600) as usize;
            let lines = match state.on_dev_runtime_logs.as_ref() {
                Some(cb) => cb(filter, limit),
                None => Vec::new(),
            };
            let payload = json!({
                "count": lines.len(),
                "lines": lines,
            });
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&payload).unwrap_or_default() }]
            }))
        }
        "list_work_episodes" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(20)
                .clamp(1, 100) as usize;
            let store = state.store.clone();
            let episodes = tokio::task::spawn_blocking(move || {
                store.list_work_episodes(None, query.as_deref(), limit)
            })
            .await
            .map_err(|e| json!({ "code": -32603, "message": format!("list_work_episodes join error: {e}") }))?
            .map_err(|e| json!({ "code": -32603, "message": format!("list_work_episodes failed: {e}") }))?;
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&json!({ "episodes": episodes })).unwrap_or_default() }]
            }))
        }
        "get_work_episode" => {
            let episode_id = args
                .get("episodeId")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| json!({ "code": -32602, "message": "missing episodeId" }))?
                .to_string();
            let store = state.store.clone();
            let eid = episode_id.clone();
            let detail = tokio::task::spawn_blocking(move || store.get_work_episode_detail(&eid))
                .await
                .map_err(|e| json!({ "code": -32603, "message": format!("get_work_episode join error: {e}") }))?
                .map_err(|e| json!({ "code": -32603, "message": format!("get_work_episode failed: {e}") }))?
                .ok_or_else(|| json!({ "code": -32602, "message": format!("work episode not found: {episode_id}") }))?;
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&detail).unwrap_or_default() }]
            }))
        }
        "save_clip" => {
            let title = args
                .get("title")
                .and_then(|v| v.as_str())
                .map(ToString::to_string);
            let last_minutes = args
                .get("lastMinutes")
                .and_then(|v| v.as_u64())
                .unwrap_or(15)
                .clamp(1, 240);
            let store = state.store.clone();
            let custom_dir = state.clips_dir.read().clone();
            let base_dir = context_engine::default_clips_dir(custom_dir.as_deref());
            let clip = tokio::task::spawn_blocking(move || {
                context_engine::export_retroactive_clip(
                    &store,
                    last_minutes,
                    context_engine::ExportClipOptions {
                        title,
                        kind: "retroactive".to_string(),
                        base_dir,
                        flagged_excerpts: Vec::new(),
                    },
                )
            })
            .await
            .map_err(|e| json!({ "code": -32603, "message": format!("save_clip join error: {e}") }))?
            .map_err(|e| json!({ "code": -32603, "message": format!("save_clip failed: {e}") }))?;
            let _ = state.events_tx.send(HudEvent::DashcamClipSaved(clip.clone()));
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&clip).unwrap_or_default() }]
            }))
        }
        "list_clips" => {
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(20)
                .clamp(1, 100) as usize;
            let store = state.store.clone();
            let clips = tokio::task::spawn_blocking(move || store.list_saved_clips(limit))
                .await
                .map_err(|e| json!({ "code": -32603, "message": format!("list_clips join error: {e}") }))?;
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&json!({ "clips": clips })).unwrap_or_default() }]
            }))
        }
        "read_clip" => {
            let clip_id = args
                .get("clipId")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| json!({ "code": -32602, "message": "missing clipId" }))?
                .to_string();
            let max_chars = args
                .get("maxChars")
                .and_then(|v| v.as_u64())
                .unwrap_or(16_000)
                .clamp(500, 50_000) as usize;
            let store = state.store.clone();
            let cid = clip_id.clone();
            let custom_dir = state.clips_dir.read().clone();
            let clips_root = context_engine::default_clips_dir(custom_dir.as_deref());
            let (clip, markdown) = tokio::task::spawn_blocking(move || -> Result<_, String> {
                let clip = store
                    .get_saved_clip_by_id(&cid)
                    .ok_or_else(|| format!("clip not found: {cid}"))?;
                let root_canon = std::fs::canonicalize(&clips_root)
                    .map_err(|e| format!("clips directory unavailable: {e}"))?;
                let md_canon = std::fs::canonicalize(&clip.markdown_path)
                    .map_err(|e| format!("clip markdown missing: {e}"))?;
                if !md_canon.is_file() || !md_canon.starts_with(&root_canon) {
                    return Err("clip markdown path outside allowed clips directory".to_string());
                }
                let mut text = std::fs::read_to_string(&md_canon)
                    .map_err(|e| format!("failed to read clip markdown: {e}"))?;
                if text.chars().count() > max_chars {
                    let truncated: String = text.chars().take(max_chars).collect();
                    text = format!("{truncated}\n\n… [truncated to {max_chars} chars]");
                }
                Ok((clip, text))
            })
            .await
            .map_err(|e| json!({ "code": -32603, "message": format!("read_clip join error: {e}") }))?
            .map_err(|msg| json!({ "code": -32602, "message": msg }))?;
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&json!({ "clip": clip, "markdown": markdown })).unwrap_or_default() }]
            }))
        }
        other => Err(json!({ "code": -32602, "message": format!("Unknown tool: {other}") })),
    }
}

fn handle_mcp_resource_read(state: &BusServerState, params: &Value) -> Result<Value, Value> {
    let uri = params
        .get("uri")
        .and_then(|v| v.as_str())
        .ok_or_else(|| json!({ "code": -32602, "message": "missing uri" }))?;
    match uri {
        "hud://context/latest" => {
            let light = state.store.latest_snapshot().map(strip_snapshot_thumb);
            let text = serde_json::to_string(&light).unwrap_or_else(|_| "null".to_string());
            Ok(json!({
                "contents": [{ "uri": uri, "mimeType": "application/json", "text": text }]
            }))
        }
        "hud://cards" => {
            let cards = state.cards.read().clone();
            let text = serde_json::to_string_pretty(&cards).unwrap_or_else(|_| "[]".to_string());
            Ok(json!({
                "contents": [{ "uri": uri, "mimeType": "application/json", "text": text }]
            }))
        }
        _ => Err(json!({ "code": -32602, "message": format!("Unknown resource URI: {uri}") })),
    }
}

/// Ensures `get_snapshot_frame` only reads canonical image files contained inside the store's
/// snapshot directories (`frames_dir`, `latest_json_path` parent, or cache `snapshots/`),
/// preventing symlink or DB-tampering path traversal reads of arbitrary local files.
fn resolve_allowed_snapshot_frame_path(
    raw_path: &str,
    store: &ContextStore,
) -> Option<std::path::PathBuf> {
    let candidate = std::fs::canonicalize(raw_path).ok()?;
    if !candidate.is_file() {
        return None;
    }
    let ext = candidate
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())?;
    if !matches!(ext.as_str(), "jpg" | "jpeg" | "png" | "webp") {
        return None;
    }
    let mut allowed_roots = Vec::with_capacity(3);
    if let Ok(p) = std::fs::canonicalize(store.frames_dir()) {
        allowed_roots.push(p);
    }
    if let Some(parent) = store.latest_json_path().parent() {
        if let Ok(p) = std::fs::canonicalize(parent) {
            allowed_roots.push(p);
        }
    }
    if let Some(cache) = dirs::cache_dir() {
        let snap_dir = cache
            .join(shared_types::brand::APP_SLUG)
            .join("snapshots");
        if let Ok(p) = std::fs::canonicalize(snap_dir) {
            allowed_roots.push(p);
        }
    }
    if allowed_roots.iter().any(|root| candidate.starts_with(root)) {
        Some(candidate)
    } else {
        None
    }
}

fn parse_time_arg_ms(val: &Value) -> Option<i64> {
    if let Some(ms) = val.as_i64() {
        return Some(ms);
    }
    if let Some(s) = val.as_str() {
        let trimmed = s.trim();
        if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(trimmed) {
            return Some(dt.timestamp_millis());
        }
        if let Ok(ms) = trimmed.parse::<i64>() {
            return Some(ms);
        }
    }
    None
}

fn parse_card_status(s: Option<&str>) -> HudCardStatus {
    match s.unwrap_or("info") {
        "streaming" => HudCardStatus::Streaming,
        "done" => HudCardStatus::Done,
        "error" => HudCardStatus::Error,
        _ => HudCardStatus::Info,
    }
}

static WEBHOOK_HTTP_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

fn webhook_http_client() -> &'static reqwest::Client {
    WEBHOOK_HTTP_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(15))
            // Prevent SSRF redirect chains to cloud metadata or link-local addresses.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

fn is_forbidden_webhook_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let octets = v4.octets();
            let is_cgnat = octets[0] == 100 && (octets[1] & 0xc0) == 64;
            v4.is_link_local() || v4.is_unspecified() || v4.is_broadcast() || is_cgnat
        }
        IpAddr::V6(v6) => {
            let seg0 = v6.segments()[0];
            let is_link_local = (seg0 & 0xffc0) == 0xfe80;
            let is_ula = (seg0 & 0xfe00) == 0xfc00; // includes AWS IMDSv2 IPv6 fd00:ec2::254
            if v6.is_unspecified() || is_link_local || is_ula {
                return true;
            }
            if let Some(v4) = v6.to_ipv4_mapped().or_else(|| v6.to_ipv4()) {
                return is_forbidden_webhook_ip(IpAddr::V4(v4));
            }
            false
        }
    }
}

pub fn validate_webhook_url(raw: &str) -> Result<reqwest::Url> {
    let url = reqwest::Url::parse(raw.trim())
        .map_err(|e| anyhow::anyhow!("invalid webhook URL: {e}"))?;
    if !matches!(url.scheme(), "http" | "https") {
        anyhow::bail!("webhook URL must use http or https scheme");
    }
    let host = url
        .host_str()
        .ok_or_else(|| anyhow::anyhow!("webhook URL missing host"))?;
    let host_unwrapped = host.trim_start_matches('[').trim_end_matches(']');
    let host_lower = host_unwrapped.trim_end_matches('.').to_ascii_lowercase();
    if host_lower == "metadata.google.internal"
        || host_lower == "metadata.goog"
        || host_lower == "metadata"
    {
        anyhow::bail!("webhook target host {host} is not allowed");
    }
    if let Ok(ip) = host_unwrapped.parse::<IpAddr>() {
        if is_forbidden_webhook_ip(ip) {
            anyhow::bail!("webhook target IP {ip} is not allowed");
        }
    }
    Ok(url)
}

fn scrub_json_strings(val: &mut Value) {
    match val {
        Value::String(s) => {
            *s = shared_types::redact::redact_secrets_and_pii(s);
        }
        Value::Array(items) => {
            for item in items {
                scrub_json_strings(item);
            }
        }
        Value::Object(map) => {
            for v in map.values_mut() {
                scrub_json_strings(v);
            }
        }
        _ => {}
    }
}

/// Sends an outbound JSON webhook payload (used by trigger rules or card action buttons).
/// Pins validated DNS resolution results onto the HTTP client to eliminate DNS-rebinding TOCTOU.
pub async fn fire_webhook(url: &str, mut payload: Value) -> Result<u16> {
    scrub_json_strings(&mut payload);
    let parsed = validate_webhook_url(url)?;
    let resp = if let (Some(host), Some(port)) = (parsed.host_str(), parsed.port_or_known_default())
    {
        let host_unwrapped = host.trim_start_matches('[').trim_end_matches(']');
        if host_unwrapped.parse::<IpAddr>().is_err() {
            let resolved: Vec<SocketAddr> = tokio::net::lookup_host((host_unwrapped, port))
                .await
                .map_err(|e| anyhow::anyhow!("webhook DNS lookup failed: {e}"))?
                .collect();
            if resolved.is_empty() {
                anyhow::bail!("webhook target host {host} resolved to no addresses");
            }
            for addr in &resolved {
                if is_forbidden_webhook_ip(addr.ip()) {
                    anyhow::bail!(
                        "webhook target host {host} resolved to forbidden IP {}",
                        addr.ip()
                    );
                }
            }
            let pinned_client = reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(10))
                .timeout(Duration::from_secs(15))
                .redirect(reqwest::redirect::Policy::none())
                .resolve_to_addrs(host_unwrapped, &resolved)
                .build()?;
            pinned_client.post(parsed).json(&payload).send().await?
        } else {
            webhook_http_client()
                .post(parsed)
                .json(&payload)
                .send()
                .await?
        }
    } else {
        webhook_http_client()
            .post(parsed)
            .json(&payload)
            .send()
            .await?
    };
    Ok(resp.status().as_u16())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn mcp_roundtrip_auth_push_and_dismiss_card() {
        let store = Arc::new(ContextStore::default());
        let cards = Arc::new(RwLock::new(Vec::new()));
        let (tx, _rx) = broadcast::channel(32);
        let state = BusServerState::new("test-secret-token".to_string(), store, cards.clone(), tx, None);

        let (addr, handle) = start_local_server(0, state).await.expect("start server");
        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // 1. Unauthorized call rejected
        let unauth = client
            .post(format!("{base}/mcp"))
            .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "ping"}))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // 2. Initialize succeeds with bearer token
        let init = client
            .post(format!("{base}/mcp"))
            .bearer_auth("test-secret-token")
            .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
            .send()
            .await
            .unwrap();
        assert_eq!(init.status(), StatusCode::OK);
        let init_json: Value = init.json().await.unwrap();
        assert_eq!(
            init_json.pointer("/result/serverInfo/name").and_then(|v| v.as_str()),
            Some(shared_types::brand::MCP_SERVER_NAME)
        );

        // 3. Push card via MCP tool
        let push = client
            .post(format!("{base}/mcp"))
            .bearer_auth("test-secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "push_hud_card",
                    "arguments": {
                        "id": "card-test-1",
                        "title": "Agent Update",
                        "markdown": "Fixed the padding bug!"
                    }
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(push.status(), StatusCode::OK);
        assert_eq!(cards.read().len(), 1);
        assert_eq!(cards.read()[0].title, "Agent Update");

        // 4. Update card via MCP tool
        let update = client
            .post(format!("{base}/mcp"))
            .bearer_auth("test-secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "update_hud_card",
                    "arguments": {
                        "id": "card-test-1",
                        "markdown": "Updated: tests passing!",
                        "status": "done"
                    }
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(update.status(), StatusCode::OK);
        assert_eq!(cards.read()[0].markdown, "Updated: tests passing!");
        assert_eq!(cards.read()[0].status, HudCardStatus::Done);

        // 2. Authorized initialize returns serverInfo + agent usage instructions
        let init_resp: Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("test-secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "clientInfo": { "name": "antigravity", "version": "1.0.0" }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let instructions = init_resp
            .pointer("/result/instructions")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        assert!(instructions.contains("get_current_context"));
        assert!(instructions.contains("search_memory"));
        assert!(instructions.contains("get_timeline"));
        assert!(instructions.contains("list_visible_windows"));

        // Verify live MCP usage stats tracked the client and tool calls
        let stats: McpUsageStats = client
            .get(format!("{base}/api/mcp/stats"))
            .bearer_auth("test-secret-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(stats.total_calls, 2);
        assert_eq!(stats.last_tool.as_deref(), Some("update_hud_card"));
        assert_eq!(stats.tool_counts.get("push_hud_card"), Some(&1));
        assert_eq!(stats.tool_counts.get("update_hud_card"), Some(&1));
        assert_eq!(stats.connected_clients, vec!["antigravity".to_string()]);

        // 5. List tools & read resources
        let tools_resp: Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("test-secret-token")
            .json(&json!({"jsonrpc": "2.0", "id": 4, "method": "tools/list"}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            tools_resp
                .pointer("/result/tools")
                .and_then(|v| v.as_array())
                .map(|a| a.len()),
            Some(28)
        );

        let res_read: Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("test-secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "resources/read",
                "params": { "uri": "hud://cards" }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let cards_json_str = res_read
            .pointer("/result/contents/0/text")
            .and_then(|v| v.as_str())
            .unwrap();
        assert!(cards_json_str.contains("card-test-1"));

        // 6. Health & REST card listing
        let health: Value = client
            .get(format!("{base}/health"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(health.get("ok").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(health.get("busy").and_then(|v| v.as_bool()), Some(false));
        assert_eq!(
            health.get("busyReasons").and_then(|v| v.as_array()).map(Vec::len),
            Some(0)
        );

        // 7. Dismiss card via MCP tool
        let dismiss = client
            .post(format!("{base}/mcp"))
            .bearer_auth("test-secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "dismiss_hud_card",
                    "arguments": { "id": "card-test-1" }
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(dismiss.status(), StatusCode::OK);
        assert!(cards.read().is_empty());

        // 8. Notification without id returns 202 Accepted; explicit id: null returns JSON-RPC response with id: null
        let notif = client
            .post(format!("{base}/mcp"))
            .bearer_auth("test-secret-token")
            .json(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
            .send()
            .await
            .unwrap();
        assert_eq!(notif.status(), StatusCode::ACCEPTED);

        let null_id_resp: Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("test-secret-token")
            .json(&json!({"jsonrpc": "2.0", "id": null, "method": "ping"}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(null_id_resp.get("id").is_some());
        assert!(null_id_resp["id"].is_null());

        handle.abort();
    }

    #[test]
    fn check_auth_fails_closed_on_empty_expected_token() {
        let headers = HeaderMap::new();
        assert!(!check_auth(&headers, None, ""));
        assert!(!check_auth(&headers, Some(""), ""));
    }

    #[test]
    fn validate_webhook_url_blocks_metadata_and_non_http() {
        assert!(validate_webhook_url("http://169.254.169.254/latest/meta-data/").is_err());
        assert!(validate_webhook_url("http://[::ffff:169.254.169.254]/latest/meta-data/").is_err());
        assert!(validate_webhook_url("http://[fd00:ec2::254]/latest/meta-data/").is_err());
        assert!(validate_webhook_url("http://100.100.100.200/latest/meta-data/").is_err());
        assert!(validate_webhook_url("http://metadata.google.internal/computeMetadata/v1/").is_err());
        assert!(validate_webhook_url("http://metadata.goog/computeMetadata/v1/").is_err());
        assert!(validate_webhook_url("file:///etc/passwd").is_err());
        assert!(validate_webhook_url("https://example.com/hook").is_ok());
        assert!(validate_webhook_url("http://127.0.0.1:8080/hook").is_ok());
    }

    #[test]
    fn host_header_allowlist_blocks_dns_rebinding() {
        use axum::http::HeaderValue;
        assert!(is_allowed_host_header(&HeaderValue::from_static("127.0.0.1:47291")));
        assert!(is_allowed_host_header(&HeaderValue::from_static("localhost:47291")));
        assert!(is_allowed_host_header(&HeaderValue::from_static("[::1]:47291")));
        assert!(!is_allowed_host_header(&HeaderValue::from_static("evil.rebind.example:47291")));
        assert!(!is_allowed_host_header(&HeaderValue::from_static("localhost.evil.com")));
    }

    #[tokio::test]
    async fn health_endpoint_reports_foreground_busy_callback() {
        let store = Arc::new(ContextStore::new(
            16,
            16,
            std::env::temp_dir().join("bugle-health-busy-test.json"),
        ));
        let cards = Arc::new(RwLock::new(Vec::new()));
        let (tx, _rx) = broadcast::channel(8);
        let busy_flag = Arc::new(AtomicBool::new(true));
        let busy_for_cb = busy_flag.clone();
        let state = BusServerState::new("tok".to_string(), store, cards, tx, None)
            .with_foreground_busy_callback(Arc::new(move || {
                if busy_for_cb.load(Ordering::SeqCst) {
                    vec!["dictation".to_string()]
                } else {
                    Vec::new()
                }
            }));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_handle = tokio::spawn(async move {
            axum::serve(listener, build_router(state)).await.unwrap();
        });

        let client = reqwest::Client::new();
        let url = format!("http://{addr}/health");
        let h1: Value = client.get(&url).send().await.unwrap().json().await.unwrap();
        assert_eq!(h1.get("busy").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(h1.get("busyReasons"), Some(&json!(["dictation"])));

        busy_flag.store(false, Ordering::SeqCst);
        let h2: Value = client.get(&url).send().await.unwrap().json().await.unwrap();
        assert_eq!(h2.get("busy").and_then(|v| v.as_bool()), Some(false));
        assert_eq!(h2.get("busyReasons"), Some(&json!([])));

        server_handle.abort();
    }

    #[tokio::test]
    async fn host_header_middleware_rejects_missing_and_rebound_hosts() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let store = Arc::new(ContextStore::default());
        let cards = Arc::new(RwLock::new(Vec::new()));
        let (tx, _rx) = broadcast::channel(8);
        let state = BusServerState::new("tok".to_string(), store, cards, tx, None);
        let (addr, handle) = start_local_server(0, state).await.expect("start server");

        // HTTP/1.0 request without Host header must be rejected (400 Bad Request)
        let mut s1 = tokio::net::TcpStream::connect(addr).await.unwrap();
        s1.write_all(b"GET /health HTTP/1.0\r\n\r\n").await.unwrap();
        let mut buf1 = String::new();
        s1.read_to_string(&mut buf1).await.unwrap();
        assert!(
            buf1.starts_with("HTTP/1.0 400") || buf1.starts_with("HTTP/1.1 400"),
            "expected 400 for missing Host header, got: {buf1}"
        );

        // Request with spoofed Host header must be rejected (403 Forbidden)
        let mut s2 = tokio::net::TcpStream::connect(addr).await.unwrap();
        s2.write_all(b"GET /health HTTP/1.1\r\nHost: evil.rebind.example\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut buf2 = String::new();
        s2.read_to_string(&mut buf2).await.unwrap();
        assert!(
            buf2.starts_with("HTTP/1.1 403"),
            "expected 403 for rebound Host header, got: {buf2}"
        );

        handle.abort();
    }

    #[test]
    fn strip_snapshot_thumb_removes_large_base64_blob() {
        let snap = ContextSnapshot {
            id: uuid::Uuid::new_v4(),
            timestamp: Utc::now(),
            window: shared_types::ActiveWindowInfo::default(),
            ax_text: Some("hello".to_string()),
            ocr_text: None,
            combined_text: "hello".to_string(),
            image_hash: Some(42),
            screenshot_path: Some("/tmp/latest.jpg".to_string()),
            screenshot_thumb_base64: Some("A".repeat(120_000)),
            screenshot_mime: Some("image/jpeg".to_string()),
            screenshot_width: Some(1280),
            screenshot_height: Some(720),
            recent_transcripts: Vec::new(),
            redacted: false,
            redaction_reason: None,
            watcher_summary: None,
        };
        let full_len = serde_json::to_string(&snap).unwrap().len();
        let stripped = strip_snapshot_thumb(snap);
        let stripped_len = serde_json::to_string(&stripped).unwrap().len();
        assert!(stripped.screenshot_thumb_base64.is_none());
        assert!(
            full_len / stripped_len >= 100,
            "expected >=100x smaller MCP payload ({full_len} -> {stripped_len})"
        );
    }

    #[tokio::test]
    async fn mcp_dashcam_memory_tools_search_timeline_transcript_and_frame() {
        let dir = std::env::temp_dir().join(format!("hud-mcp-mem-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let frame_path = dir.join("frame.jpg");
        std::fs::write(&frame_path, b"jpeg-frame-bytes").unwrap();

        let store = Arc::new(ContextStore::new(16, 64, dir.join("latest.json")));
        let snap = ContextSnapshot {
            id: uuid::Uuid::new_v4(),
            timestamp: Utc::now(),
            window: shared_types::ActiveWindowInfo {
                app_name: "Orca".to_string(),
                window_title: "computer-hud — main".to_string(),
                ..Default::default()
            },
            ax_text: Some("Dashcam FTS5 memory store verified".to_string()),
            ocr_text: None,
            combined_text: "Dashcam FTS5 memory store verified".to_string(),
            image_hash: Some(77),
            screenshot_path: Some(frame_path.to_string_lossy().to_string()),
            screenshot_thumb_base64: None,
            screenshot_mime: Some("image/jpeg".to_string()),
            screenshot_width: Some(1280),
            screenshot_height: Some(720),
            recent_transcripts: Vec::new(),
            redacted: false,
            redaction_reason: None,
            watcher_summary: None,
        };
        let snap_id = snap.id.to_string();
        store.push_snapshot(snap);
        store.push_transcript(
            shared_types::TranscriptSegment::new(
                shared_types::TranscriptSpeaker::System,
                shared_types::TranscriptSource::SystemAudio,
                "Check the FTS5 memory latency.",
            )
            .with_speaker_identity("spk_1", "Alice", Some(0)),
        );

        let cards = Arc::new(RwLock::new(Vec::new()));
        let (tx, _) = broadcast::channel(16);
        let state = BusServerState::new("tok".to_string(), store, cards, tx, None);

        let search_res = handle_mcp_tool_call(
            &state,
            &json!({ "name": "search_memory", "arguments": { "query": "FTS5 memory", "limit": 5 } }),
        )
        .await
        .expect("search_memory ok");
        let search_txt = search_res["content"][0]["text"].as_str().unwrap();
        assert!(search_txt.contains("Orca"));
        assert!(search_txt.contains("Alice"));

        let timeline_res = handle_mcp_tool_call(
            &state,
            &json!({ "name": "get_timeline", "arguments": { "sinceMinutes": 10, "limit": 10 } }),
        )
        .await
        .expect("get_timeline ok");
        assert!(timeline_res["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Check the FTS5 memory latency."));

        let transcript_res = handle_mcp_tool_call(
            &state,
            &json!({ "name": "get_transcript_window", "arguments": { "speaker": "Alice" } }),
        )
        .await
        .expect("get_transcript_window ok");
        assert!(transcript_res["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Alice"));

        let frame_res = handle_mcp_tool_call(
            &state,
            &json!({ "name": "get_snapshot_frame", "arguments": { "snapshotId": snap_id } }),
        )
        .await
        .expect("get_snapshot_frame ok");
        assert_eq!(frame_res["content"].as_array().unwrap().len(), 2);
        assert_eq!(frame_res["content"][1]["type"], "image");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn mcp_list_visible_windows_and_targeted_capture_screen() {
        let store = Arc::new(ContextStore::default());
        let cards = Arc::new(RwLock::new(Vec::new()));
        let (tx, _) = broadcast::channel(16);

        let stub_windows = vec![
            VisibleWindowInfo {
                window_id: 11,
                pid: 100,
                app_name: "Orca".into(),
                window_title: "computer-hud".into(),
                width: 1920,
                height: 1000,
                display_name: Some("External".into()),
                is_primary_display: false,
                is_focused: true,
                ..Default::default()
            },
            VisibleWindowInfo {
                window_id: 22,
                pid: 200,
                app_name: "Google Chrome".into(),
                window_title: "Computer HUD — Open-Source Landing Page".into(),
                width: 1440,
                height: 900,
                display_name: Some("Built-in".into()),
                is_primary_display: true,
                is_focused: false,
                ..Default::default()
            },
        ];

        let list_cb_wins = stub_windows.clone();
        let list_cb: ListWindowsCallback = Arc::new(move || Ok(list_cb_wins.clone()));
        let cap_cb_wins = stub_windows.clone();
        let cap_cb: CaptureWindowCallback = Arc::new(move |selector| {
            let idx = perception::select_best_window_index(&cap_cb_wins, &selector)
                .ok_or_else(|| anyhow::anyhow!("not found"))?;
            let win = cap_cb_wins[idx].clone();
            let frame = CapturedFrame {
                width: 1440,
                height: 900,
                mime_type: "image/jpeg".into(),
                bytes: vec![0xff, 0xd8, 0xff, 0xd9],
                thumb_base64: None,
                image_hash: 42,
                saved_path: Some("/tmp/win-test.jpg".into()),
                appearance: None,
            };
            Ok((
                TargetedWindowCaptureResult {
                    window: win,
                    timestamp: Utc::now(),
                    ocr_text: if selector.run_ocr {
                        "Open-source, local-first AI".into()
                    } else {
                        String::new()
                    },
                    ax_text: if selector.include_ax_text {
                        "Full scrolled page text including below-the-fold options".into()
                    } else {
                        String::new()
                    },
                    screenshot_path: frame.saved_path.clone(),
                    screenshot_mime: Some("image/jpeg".into()),
                    screenshot_width: Some(1440),
                    screenshot_height: Some(900),
                    redacted: false,
                    redaction_reason: None,
                },
                Some(frame),
            ))
        });

        let state = BusServerState::new("tok".to_string(), store, cards, tx, None)
            .with_window_capture_callbacks(list_cb, cap_cb);

        // 1. Tool list advertises list_visible_windows + targeted capture_screen params
        let defs = mcp_tool_definitions();
        let tools = defs.as_array().unwrap();
        let list_def = tools
            .iter()
            .find(|t| t["name"] == "list_visible_windows")
            .expect("list_visible_windows tool definition");
        let list_desc = list_def["description"].as_str().unwrap_or("");
        assert!(list_desc.contains("#project-prs"));
        assert!(list_desc.contains("capture_screen"));
        assert!(list_desc.contains("thread replies"));
        let cap_def = tools.iter().find(|t| t["name"] == "capture_screen").unwrap();
        assert!(cap_def["inputSchema"]["properties"].get("windowId").is_some());
        assert!(cap_def["inputSchema"]["properties"].get("appName").is_some());
        assert!(cap_def["inputSchema"]["properties"].get("title").is_some());
        assert!(cap_def["inputSchema"]["properties"]
            .get("includeAxText")
            .is_some());
        assert!(cap_def["inputSchema"]["properties"]
            .get("maxTextChars")
            .is_some());

        // 2. list_visible_windows filters by appName & query cleanly
        let list_res = handle_mcp_tool_call(
            &state,
            &json!({ "name": "list_visible_windows", "arguments": { "appName": "chrome" } }),
        )
        .await
        .expect("list_visible_windows ok");
        let list_payload: Value =
            serde_json::from_str(list_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(list_payload["count"], 1);
        assert_eq!(list_payload["windows"][0]["windowId"], 22);

        // 3. capture_screen with appName/title captures Chrome without switching active focus
        let cap_res = handle_mcp_tool_call(
            &state,
            &json!({
                "name": "capture_screen",
                "arguments": {
                    "appName": "Google Chrome",
                    "title": "Landing Page",
                    "includeImage": true,
                    "runOcr": true
                }
            }),
        )
        .await
        .expect("targeted capture_screen ok");
        let blocks = cap_res["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[1]["type"], "image");
        let meta: Value = serde_json::from_str(blocks[0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(meta["window"]["windowId"], 22);
        assert_eq!(meta["ocrText"], "Open-source, local-first AI");
        assert!(meta.get("axText").is_none());

        // 4. capture_screen with includeAxText: true + includeImage: false returns full AX text
        //    and skips slow OCR by default without attaching an image block.
        let ax_res = handle_mcp_tool_call(
            &state,
            &json!({
                "name": "capture_screen",
                "arguments": {
                    "windowId": 22,
                    "includeImage": false,
                    "includeAxText": true,
                    "maxTextChars": 200
                }
            }),
        )
        .await
        .expect("targeted ax capture_screen ok");
        let ax_blocks = ax_res["content"].as_array().unwrap();
        assert_eq!(ax_blocks.len(), 1);
        let ax_meta: Value =
            serde_json::from_str(ax_blocks[0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(
            ax_meta["axText"],
            "Full scrolled page text including below-the-fold options"
        );
        assert!(
            ax_meta.get("ocrText").is_none(),
            "runOcr should default to false when includeAxText is true"
        );

        // 5. Redacted windows must never emit axText even when populated.
        let redacted_meta = lean_targeted_capture_json(
            &TargetedWindowCaptureResult {
                window: VisibleWindowInfo {
                    window_id: 23,
                    app_name: "1Password".into(),
                    window_title: "[redacted]".into(),
                    ..Default::default()
                },
                timestamp: Utc::now(),
                ocr_text: "should not appear".into(),
                ax_text: "secret vault text".into(),
                screenshot_path: None,
                screenshot_mime: None,
                screenshot_width: None,
                screenshot_height: None,
                redacted: true,
                redaction_reason: Some("excluded app".into()),
            },
            6000,
        );
        assert_eq!(redacted_meta["redacted"], true);
        assert!(redacted_meta.get("axText").is_none());
        assert!(redacted_meta.get("ocrText").is_none());
    }

    #[test]
    fn scrub_json_strings_redacts_nested_secrets_for_webhooks() {
        let mut payload = json!({
            "event": "trigger",
            "text": "leaked sk-proj-abcdefghijklmnopqrstuvwx123456 and Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
            "nested": ["normal text", "postgres://admin:supersecret@db.internal:5432/app"]
        });
        scrub_json_strings(&mut payload);
        let text = payload["text"].as_str().unwrap();
        assert!(!text.contains("sk-proj-"));
        assert!(!text.contains("eyJhbGci"));
        assert_eq!(payload["nested"][0].as_str().unwrap(), "normal text");
        let db = payload["nested"][1].as_str().unwrap();
        assert!(!db.contains("supersecret"));
    }

    #[tokio::test]
    async fn mcp_lean_context_supports_include_image_history_summaries_and_window_cache() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = std::env::temp_dir().join(format!("hud-mcp-lean-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let frame_path = dir.join("latest.jpg");
        std::fs::write(&frame_path, b"\xff\xd8\xff\xd9").unwrap();

        let store = Arc::new(ContextStore::new(16, 64, dir.join("latest.json")));
        let big_body = "Actual editor content line\n".repeat(40);
        let snap = ContextSnapshot {
            id: uuid::Uuid::new_v4(),
            timestamp: Utc::now(),
            window: shared_types::ActiveWindowInfo {
                app_name: "Orca".into(),
                window_title: "computer-hud".into(),
                ..Default::default()
            },
            ax_text: Some(big_body.clone()),
            ocr_text: Some(big_body.clone()),
            combined_text: format!(
                "Active App: Orca — computer-hud\n--- Accessibility Text ---\n{big_body}"
            ),
            image_hash: Some(99),
            screenshot_path: Some(frame_path.to_string_lossy().to_string()),
            screenshot_thumb_base64: Some("A".repeat(4096)),
            screenshot_mime: Some("image/jpeg".into()),
            screenshot_width: Some(1440),
            screenshot_height: Some(900),
            recent_transcripts: Vec::new(),
            redacted: false,
            redaction_reason: None,
            watcher_summary: None,
        };
        store.push_snapshot(snap);

        let list_calls = Arc::new(AtomicUsize::new(0));
        let list_calls_cb = list_calls.clone();
        let list_cb: ListWindowsCallback = Arc::new(move || {
            list_calls_cb.fetch_add(1, Ordering::SeqCst);
            Ok(vec![VisibleWindowInfo {
                window_id: 7,
                pid: 42,
                app_name: "Google Chrome".into(),
                window_title: "Docs".into(),
                width: 1440,
                height: 900,
                is_primary_display: true,
                is_focused: false,
                ..Default::default()
            }])
        });

        let summary_cb: VisibleSummaryCallback = Arc::new(|| {
            vec![
                shared_types::VisibleWindowSummary {
                    app_name: "Orca".into(),
                    bundle_id: None,
                    window_title: "computer-hud".into(),
                    pid: Some(10),
                },
                shared_types::VisibleWindowSummary {
                    app_name: "Google Chrome".into(),
                    bundle_id: None,
                    window_title: "Docs".into(),
                    pid: Some(42),
                },
            ]
        });

        let last_run_ocr = Arc::new(RwLock::new(None::<bool>));
        let last_run_ocr_cb = last_run_ocr.clone();
        let store_cap = store.clone();
        let cap_with_ocr: CaptureActiveOptionsCallback = Arc::new(move |run_ocr| {
            *last_run_ocr_cb.write() = Some(run_ocr);
            let s = store_cap.latest_snapshot().unwrap();
            Ok((s, None))
        });

        let cards = Arc::new(RwLock::new(Vec::new()));
        let (tx, _) = broadcast::channel(8);
        let state = BusServerState::new("tok".to_string(), store, cards, tx, None)
            .with_window_capture_callbacks(
                list_cb,
                Arc::new(|_| Err(anyhow::anyhow!("unused"))),
            )
            .with_visible_summary_callback(summary_cb)
            .with_active_capture_with_ocr(cap_with_ocr);

        // 1. get_current_context deduplicates text, includes otherVisibleWindows, and attaches image on includeImage: true
        let ctx = handle_mcp_tool_call(
            &state,
            &json!({ "name": "get_current_context", "arguments": { "includeImage": true } }),
        )
        .await
        .expect("get_current_context ok");
        let blocks = ctx["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[1]["type"], "image");
        let ctx_json: Value = serde_json::from_str(blocks[0]["text"].as_str().unwrap()).unwrap();
        assert!(ctx_json["snapshot"].get("axText").is_none());
        assert!(ctx_json["snapshot"].get("ocrText").is_none());
        assert!(ctx_json["snapshot"].get("combinedText").is_none());
        assert!(ctx_json["snapshot"]["text"]
            .as_str()
            .unwrap()
            .contains("Actual editor content line"));
        assert_eq!(ctx_json["otherVisibleWindows"].as_array().unwrap().len(), 1);
        assert_eq!(ctx_json["otherVisibleWindows"][0]["appName"], "Google Chrome");

        // 2. list_context_history returns compact summaries instead of full text dumps
        let hist = handle_mcp_tool_call(
            &state,
            &json!({ "name": "list_context_history", "arguments": { "limit": 5 } }),
        )
        .await
        .expect("list_context_history ok");
        let hist_json: Value =
            serde_json::from_str(hist["content"][0]["text"].as_str().unwrap()).unwrap();
        let h0 = &hist_json["snapshots"][0];
        assert!(h0.get("axText").is_none());
        assert!(h0.get("combinedText").is_none());
        assert!(h0["excerpt"].as_str().unwrap().len() <= 230);
        assert_eq!(h0["hasScreenshot"], true);

        // 3. list_visible_windows caches within 2s and refreshes when forceRefresh: true
        let _ = handle_mcp_tool_call(
            &state,
            &json!({ "name": "list_visible_windows", "arguments": {} }),
        )
        .await
        .unwrap();
        let _ = handle_mcp_tool_call(
            &state,
            &json!({ "name": "list_visible_windows", "arguments": {} }),
        )
        .await
        .unwrap();
        assert_eq!(list_calls.load(Ordering::SeqCst), 1);
        let _ = handle_mcp_tool_call(
            &state,
            &json!({ "name": "list_visible_windows", "arguments": { "forceRefresh": true } }),
        )
        .await
        .unwrap();
        assert_eq!(list_calls.load(Ordering::SeqCst), 2);

        // 4. capture_screen defaults runOcr to !includeImage
        let _ = handle_mcp_tool_call(
            &state,
            &json!({ "name": "capture_screen", "arguments": { "includeImage": true } }),
        )
        .await
        .unwrap();
        assert_eq!(*last_run_ocr.read(), Some(false));
        let _ = handle_mcp_tool_call(
            &state,
            &json!({ "name": "capture_screen", "arguments": { "includeImage": false } }),
        )
        .await
        .unwrap();
        assert_eq!(*last_run_ocr.read(), Some(true));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn snapshot_frame_path_containment_blocks_outside_files_and_non_images() {
        let dir = std::env::temp_dir().join(format!("hud-frame-safe-{}", uuid::Uuid::new_v4()));
        let outside =
            std::env::temp_dir().join(format!("hud-frame-outside-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        let store = ContextStore::new(8, 16, dir.join("latest.json"));
        let good_img = dir.join("ok.jpg");
        let bad_ext = dir.join("secrets.json");
        let outside_img = outside.join("escape.jpg");
        std::fs::write(&good_img, b"jpg").unwrap();
        std::fs::write(&bad_ext, b"{}").unwrap();
        std::fs::write(&outside_img, b"jpg").unwrap();

        assert!(resolve_allowed_snapshot_frame_path(good_img.to_str().unwrap(), &store).is_some());
        assert!(resolve_allowed_snapshot_frame_path(bad_ext.to_str().unwrap(), &store).is_none());
        assert!(
            resolve_allowed_snapshot_frame_path(outside_img.to_str().unwrap(), &store).is_none()
        );

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&outside);
    }

    #[tokio::test]
    async fn mcp_tool_latency_stats_and_perf_endpoint_work() {
        let dir = std::env::temp_dir().join(format!("hud-perf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = Arc::new(ContextStore::new(8, 16, dir.join("latest.json")));
        let cards = Arc::new(RwLock::new(Vec::new()));
        let (tx, _rx) = broadcast::channel(8);
        let state = BusServerState::new("secret-token".to_string(), store, cards, tx, None);

        {
            let mut stats = state.mcp_usage.write();
            stats.record_tool_call_with_metrics("get_current_context", 12.4, 1800);
            stats.record_tool_call_with_metrics("capture_screen", 640.2, 410_000);
        }

        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            axum::http::HeaderValue::from_static("Bearer secret-token"),
        );
        let resp = get_perf_handler(State(state), headers).await.into_response();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["mcp"]["totalCalls"], 2);
        assert_eq!(json["mcp"]["slowCalls"], 1);
        assert_eq!(json["mcp"]["toolLatencies"]["get_current_context"]["calls"], 1);
        assert_eq!(
            json["mcp"]["toolLatencies"]["get_current_context"]["lastPayloadBytes"],
            1800
        );
        assert_eq!(json["mcp"]["recentSlowCalls"].as_array().unwrap().len(), 1);
        assert_eq!(json["mcp"]["recentSlowCalls"][0]["tool"], "capture_screen");
        assert!(json["contextPipeline"]["stages"]["excludeWindows"].is_object());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn upsert_card_eviction_broadcasts_card_dismissed() {
        let dir = std::env::temp_dir().join(format!("hud-evict-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = Arc::new(ContextStore::new(4, 4, dir.join("latest.json")));
        let cards = Arc::new(RwLock::new(Vec::new()));
        let (tx, mut rx) = broadcast::channel(64);
        let state = BusServerState::new("tok".to_string(), store, cards, tx, None);

        for i in 0..=MAX_HUD_CARDS {
            let mut card = HudCard::new(
                format!("Card {i}"),
                None,
                "body".to_string(),
                "test".to_string(),
                HudCardStatus::Info,
            );
            card.id = format!("card-{i}");
            state.upsert_card(card);
        }

        let mut dismissed = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            if let HudEvent::CardDismissed { card_id } = ev {
                dismissed.push(card_id);
            }
        }
        assert_eq!(dismissed, vec!["card-0".to_string()]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn mcp_dashcam_v2_moments_contact_sheet_episodes_and_clips_roundtrip() {
        let dir = std::env::temp_dir().join(format!("hud-mcp-v2-{}", uuid::Uuid::new_v4()));
        let clips_dir = dir.join("clips");
        std::fs::create_dir_all(&clips_dir).unwrap();
        let store = Arc::new(
            ContextStore::open_persistent(
                dir.join("memory.db"),
                dir.join("frames"),
                dir.join("latest.json"),
            )
            .unwrap(),
        );

        // Create two tiny valid JPEGs for the Tier-1 RAM Hot UI Moment ring.
        let make_jpeg = |r: u8, g: u8, b: u8| -> Vec<u8> {
            let img = image::RgbImage::from_pixel(320, 200, image::Rgb([r, g, b]));
            let mut out = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::Cursor::new(&mut out), 75)
                .encode(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgb8)
                .unwrap();
            out
        };

        store.push_hot_moment(context_engine::HotUiMoment {
            id: "moment-1".to_string(),
            timestamp: Utc::now() - chrono::Duration::seconds(40),
            trigger: "click".to_string(),
            trigger_label: Some("Save Settings".to_string()),
            app_name: "Google Chrome".to_string(),
            window_title: "Settings".to_string(),
            url: Some("https://app.example.com/settings".to_string()),
            context_label: None,
            added_text: "Error 429: Rate limit exceeded".to_string(),
            excerpt: "Settings · Error 429: Rate limit exceeded".to_string(),
            image_hash: Some(0x1111),
            image_mime: "image/jpeg".to_string(),
            width: 320,
            height: 200,
            image_bytes: Arc::new(make_jpeg(210, 50, 50)),
        });
        store.push_hot_moment(context_engine::HotUiMoment {
            id: "moment-2".to_string(),
            timestamp: Utc::now() - chrono::Duration::seconds(15),
            trigger: "app_switch".to_string(),
            trigger_label: None,
            app_name: "Orca".to_string(),
            window_title: "computer-hud".to_string(),
            url: None,
            context_label: Some("main".to_string()),
            added_text: "Asking agent about rate limit".to_string(),
            excerpt: "Orca · main".to_string(),
            image_hash: Some(0xEEEE),
            image_mime: "image/jpeg".to_string(),
            width: 320,
            height: 200,
            image_bytes: Arc::new(make_jpeg(40, 120, 210)),
        });

        let ep_id = store
            .record_work_event(&context_engine::WorkEventInput {
                ts_ms: Utc::now().timestamp_millis(),
                kind: "dictation".to_string(),
                source: "live".to_string(),
                app_name: "Orca".to_string(),
                window_title: Some("computer-hud".to_string()),
                context_label: Some("main".to_string()),
                url: None,
                workspace_project: Some("computer-hud".to_string()),
                trigger_action: Some("voice".to_string()),
                summary: "Fix the 429 error banner".to_string(),
                ref_table: None,
                ref_id: None,
                metadata: json!({}),
            })
            .unwrap();

        let (events_tx, _) = broadcast::channel(16);
        let state = BusServerState::new(
            "tok".to_string(),
            store.clone(),
            Arc::new(RwLock::new(Vec::new())),
            events_tx,
            None,
        )
        .with_clips_dir(Arc::new(RwLock::new(Some(
            clips_dir.to_string_lossy().to_string(),
        ))));

        // 1. `get_recent_moments` with `contactSheet: true` returns moments + stitched JPEG.
        let res = handle_mcp_tool_call(
            &state,
            &json!({
                "name": "get_recent_moments",
                "arguments": { "secondsAgoStart": 0, "secondsAgoEnd": 90, "contactSheet": true }
            }),
        )
        .await
        .unwrap();
        let content = res["content"].as_array().unwrap();
        assert_eq!(content.len(), 2, "expected text metadata + contact sheet image");
        assert_eq!(content[1]["type"], "image");
        assert_eq!(content[1]["mimeType"], "image/jpeg");
        let parsed: Value = serde_json::from_str(content[0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed["source"], "hot_ram_ring");
        assert_eq!(parsed["contactSheetAttached"], true);
        let moments = parsed["moments"].as_array().unwrap();
        assert_eq!(moments.len(), 2);
        assert_eq!(moments[0]["slot"], 1);
        assert_eq!(moments[0]["trigger"], "click");
        assert_eq!(moments[0]["triggerLabel"], "Save Settings");
        assert_eq!(moments[0]["addedText"], "Error 429: Rate limit exceeded");

        // 2. `get_snapshot_frame` resolves RAM moment directly via `momentId`.
        let frame_res = handle_mcp_tool_call(
            &state,
            &json!({ "name": "get_snapshot_frame", "arguments": { "momentId": "moment-1" } }),
        )
        .await
        .unwrap();
        let frame_content = frame_res["content"].as_array().unwrap();
        assert_eq!(frame_content.len(), 2);
        assert_eq!(frame_content[1]["type"], "image");

        // 3. `get_dashcam_status` reports hot ring stats and text retention days.
        let status_res = handle_mcp_tool_call(
            &state,
            &json!({ "name": "get_dashcam_status", "arguments": {} }),
        )
        .await
        .unwrap();
        let status_json: Value =
            serde_json::from_str(status_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(status_json["hotMomentCount"], 2);
        assert_eq!(status_json["textRetentionDays"], 14);

        // 4. `list_work_episodes` + `get_work_episode`.
        let eps_res = handle_mcp_tool_call(
            &state,
            &json!({ "name": "list_work_episodes", "arguments": { "query": "computer-hud" } }),
        )
        .await
        .unwrap();
        let eps_json: Value =
            serde_json::from_str(eps_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(eps_json["episodes"].as_array().unwrap().len(), 1);
        let ep_detail_res = handle_mcp_tool_call(
            &state,
            &json!({ "name": "get_work_episode", "arguments": { "episodeId": ep_id } }),
        )
        .await
        .unwrap();
        let ep_detail: Value =
            serde_json::from_str(ep_detail_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(ep_detail["events"].as_array().unwrap().len(), 1);

        // 5. `save_clip` -> `list_clips` -> `read_clip`.
        let clip_res = handle_mcp_tool_call(
            &state,
            &json!({ "name": "save_clip", "arguments": { "title": "Bug Repro", "lastMinutes": 5 } }),
        )
        .await
        .unwrap();
        let clip_json: Value =
            serde_json::from_str(clip_res["content"][0]["text"].as_str().unwrap()).unwrap();
        let clip_id = clip_json["id"].as_str().unwrap().to_string();

        let list_clips_res = handle_mcp_tool_call(
            &state,
            &json!({ "name": "list_clips", "arguments": { "limit": 5 } }),
        )
        .await
        .unwrap();
        let list_clips_json: Value =
            serde_json::from_str(list_clips_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(list_clips_json["clips"].as_array().unwrap().len(), 1);

        let read_clip_res = handle_mcp_tool_call(
            &state,
            &json!({ "name": "read_clip", "arguments": { "clipId": clip_id } }),
        )
        .await
        .unwrap();
        let read_clip_json: Value =
            serde_json::from_str(read_clip_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(read_clip_json["markdown"]
            .as_str()
            .unwrap()
            .contains("Bug Repro"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "release performance benchmark"]
    fn bench_mcp_single_vs_double_serialize() {
        use std::hint::black_box;
        use std::time::Instant;

        // Simulate a realistic 512 KB base64 screenshot + screen context MCP tool response.
        let fake_b64 = "A".repeat(512 * 1024);
        let result_val = json!({
            "content": [
                { "type": "text", "text": "Observed screen text ".repeat(200) },
                { "type": "image", "data": fake_b64, "mimeType": "image/jpeg" }
            ]
        });

        let mut old_us = Vec::new();
        let mut new_us = Vec::new();
        for _ in 0..15 {
            let resp_old = JsonRpcResponse {
                jsonrpc: "2.0",
                id: json!(1),
                result: Some(result_val.clone()),
                error: None,
            };
            let t0 = Instant::now();
            let metric_bytes = serde_json::to_vec(resp_old.result.as_ref().unwrap())
                .unwrap()
                .len();
            let body_old = serde_json::to_vec(&resp_old).unwrap();
            black_box((metric_bytes, &body_old));
            old_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);

            let resp_new = JsonRpcResponse {
                jsonrpc: "2.0",
                id: json!(1),
                result: Some(result_val.clone()),
                error: None,
            };
            let t1 = Instant::now();
            let body_new = serde_json::to_vec(&resp_new).unwrap();
            let metric_bytes_new = body_new.len();
            black_box((metric_bytes_new, &body_new));
            new_us.push(t1.elapsed().as_secs_f64() * 1_000_000.0);

            assert_eq!(body_old, body_new, "single-pass JSON bytes must match exactly");
        }
        old_us.sort_by(|a, b| a.total_cmp(b));
        new_us.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH mcp_handler serialize (512KB image payload): old_median={:.1}us (p95={:.1}us) new_median={:.1}us (p95={:.1}us) speedup={:.2}x",
            old_us[7], old_us[14], new_us[7], new_us[14], old_us[7] / new_us[7].max(1e-6)
        );
    }

    #[test]
    fn lean_snapshot_text_streaming_matches_reference_edge_cases() {
        let cases = [
            ("Active App: Foo\nWindow: Bar\nURL: https://x\n  hello   \n   ", 5usize),
            ("  hello\n   \nworld", 5),
            ("  hello\n   \nworld", 7),
            ("hello  \nworld", 10),
            ("hello  \n   ", 7),
            ("hello \na", 7),
            ("hello \na", 8),
            ("résumé — café\nline two", 8),
            ("Active App: X\n\n   \n", 10),
        ];
        for (raw, limit) in cases {
            let mut snap = ContextSnapshot::redacted(shared_types::ActiveWindowInfo::default(), "");
            snap.redacted = false;
            snap.combined_text = raw.to_string();

            // Reference implementation:
            let cleaned = raw
                .lines()
                .filter(|line| {
                    let l = line.trim().to_ascii_lowercase();
                    !(l.starts_with("active app:") || l.starts_with("window:") || l.starts_with("url:"))
                })
                .collect::<Vec<_>>()
                .join("\n");
            let trimmed = cleaned.trim();
            let mut chars = trimmed.chars();
            let taken: String = chars.by_ref().take(limit).collect();
            let expected = if chars.next().is_some() {
                (format!("{}…", taken.trim_end()), true)
            } else {
                (taken, false)
            };

            assert_eq!(
                lean_snapshot_text(&snap, limit),
                expected,
                "mismatch for raw={raw:?} limit={limit}"
            );
        }
    }

    #[tokio::test]
    async fn mcp_and_http_attention_queue_roundtrip_and_rejects_unsafe_url() {
        let store = Arc::new(ContextStore::default());
        let cards = Arc::new(RwLock::new(Vec::new()));
        let (tx, mut rx) = broadcast::channel(16);
        let state = BusServerState::new("secret-token".to_string(), store, cards, tx, None);
        let (addr, handle) = start_local_server(0, state.clone())
            .await
            .expect("start server");
        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // 1. Push via MCP tool
        let resp = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "push_attention_item",
                    "arguments": {
                        "dedupeKey": "slack:C123",
                        "source": "slack",
                        "sourceLabel": "Slack",
                        "priority": "urgent",
                        "reason": "Mentioned you",
                        "title": "#eng-alerts — Deploy check",
                        "preview": "@alex can you approve the rollout?",
                        "url": "https://app.slack.com/client/T1/C123"
                    }
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let ev = rx.try_recv().expect("expected AttentionQueueUpdated event");
        assert!(matches!(ev, HudEvent::AttentionQueueUpdated(ref s) if s.total_count == 1));

        // 2. Reject unsafe file:// URL via HTTP POST /api/attention
        let bad_resp = client
            .post(format!("{base}/api/attention"))
            .bearer_auth("secret-token")
            .json(&json!({
                "title": "Evil",
                "preview": "Nope",
                "focusTarget": { "kind": "openUrl", "url": "file:///etc/passwd" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);

        // 3. List via HTTP GET /api/attention
        let list_resp = client
            .get(format!("{base}/api/attention"))
            .bearer_auth("secret-token")
            .send()
            .await
            .unwrap();
        assert_eq!(list_resp.status(), StatusCode::OK);
        let snap: AttentionQueueSnapshot = list_resp.json().await.unwrap();
        assert_eq!(snap.total_count, 1);
        assert_eq!(snap.items[0].source_label, "Slack");

        // 4. Resolve via MCP resolve_attention_item by dedupeKey
        let resolve_resp = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "resolve_attention_item",
                    "arguments": { "id": "slack:C123" }
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resolve_resp.status(), StatusCode::OK);
        assert_eq!(state.attention_snapshot().total_count, 0);

        handle.abort();
    }

    #[tokio::test]
    async fn mcp_dev_voice_events_and_runtime_logs_tools_filter_and_return_payloads() {
        let store = Arc::new(ContextStore::default());
        let cards = Arc::new(RwLock::new(vec![
            HudCard::new(
                "Live Dictation",
                Some("Streaming".to_string()),
                "hello",
                "live-dictation",
                HudCardStatus::Done,
            ),
            HudCard::new(
                "Ask HUD",
                None,
                "answer",
                "ask-hud",
                HudCardStatus::Done,
            ),
        ]));
        let (tx, _rx) = broadcast::channel(16);

        let now_iso = Utc::now().to_rfc3339();
        let now_iso_cb = now_iso.clone();
        let voice_cb: DevVoiceEventsCallback =
            Arc::new(move |window_secs, since_ts_ms, kind, query, limit| {
                let all = vec![
                    json!({
                        "ts": now_iso_cb,
                        "kind": "utterance",
                        "episodeId": "ep-1",
                        "submitTrigger": "timed_countdown",
                        "turnScore": 0.91,
                        "typedText": "run cargo test",
                        "windowSecsSeen": window_secs,
                    }),
                    json!({
                        "ts": now_iso_cb,
                        "kind": "auto_next",
                        "outcome": "aborted",
                        "episodeId": "ep-1",
                        "abortReason": "user_speaking_or_dictating",
                        "pruneMs": 450,
                    }),
                ];
                let mut filtered: Vec<serde_json::Value> = all
                    .into_iter()
                    .filter(|ev| {
                        since_ts_ms.is_none_or(|cursor| {
                            ev.get("ts")
                                .and_then(Value::as_str)
                                .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                                .is_some_and(|dt| dt.timestamp_millis() > cursor)
                        })
                    })
                    .filter(|ev| {
                        kind.as_deref()
                            .is_none_or(|k| ev.get("kind").and_then(|v| v.as_str()) == Some(k))
                    })
                    .filter(|ev| {
                        query.as_deref().is_none_or(|q| {
                            ev.to_string()
                                .to_ascii_lowercase()
                                .contains(&q.to_ascii_lowercase())
                        })
                    })
                    .collect();
                if filtered.len() > limit {
                    filtered.drain(0..filtered.len() - limit);
                }
                filtered
            });

        let bundle_cb: DevVoiceBundleCallback = Arc::new(|id, max_passes, max_logs| {
            (id == "ep-1").then(|| {
                json!({
                    "bundleKind": "ram_repro",
                    "id": id,
                    "maxPasses": max_passes,
                    "maxLogLines": max_logs,
                    "traceSummary": { "passCount": 3, "droppedWords": [] }
                })
            })
        });

        let logs_cb: DevRuntimeLogsCallback = Arc::new(|filter, limit| {
            let all = vec![
                "2026-12-29 INFO Smart Auto-Submit firing score=0.91".to_string(),
                "2026-12-29 INFO Auto-next aborted right before focus jump".to_string(),
                "2026-12-29 DEBUG unrelated heartbeat".to_string(),
            ];
            let mut filtered: Vec<String> = all
                .into_iter()
                .filter(|line| {
                    filter.as_deref().is_none_or(|f| {
                        line.to_ascii_lowercase()
                            .contains(&f.to_ascii_lowercase())
                    })
                })
                .collect();
            if filtered.len() > limit {
                filtered.drain(0..filtered.len() - limit);
            }
            filtered
        });

        let status_cb: RuntimeStatusCallback = Arc::new(|| {
            json!({
                "stt": { "model": "parakeet-tdt-0.6b-v2", "vadThreshold": 0.025 },
                "autoNext": { "enabledForFocusedApp": true }
            })
        });

        let state = BusServerState::new("secret-token".into(), store, cards, tx, None)
            .with_dev_telemetry_callbacks(voice_cb, bundle_cb, logs_cb, status_cb);

        let (addr, handle) = start_local_server(0, state).await.expect("start server");
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // 1. Every advertised tool has complete MCP annotations, and all new diagnostic tools appear.
        let list_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let tools = list_resp["result"]["tools"].as_array().unwrap();
        for tool in tools {
            let ann = tool
                .get("annotations")
                .expect("every MCP tool must include annotations");
            assert!(ann.get("readOnlyHint").and_then(Value::as_bool).is_some());
            assert!(ann.get("destructiveHint").and_then(Value::as_bool).is_some());
            assert!(ann.get("idempotentHint").and_then(Value::as_bool).is_some());
            assert!(ann.get("openWorldHint").and_then(Value::as_bool).is_some());
        }
        let find_tool = |name: &str| {
            tools
                .iter()
                .find(|t| t.get("name").and_then(Value::as_str) == Some(name))
                .expect(name)
        };
        assert_eq!(find_tool("get_runtime_status")["annotations"]["readOnlyHint"], true);
        assert_eq!(find_tool("inspect_voice_bundle")["annotations"]["readOnlyHint"], true);
        assert_eq!(find_tool("list_hud_cards")["annotations"]["readOnlyHint"], true);
        assert_eq!(find_tool("push_hud_card")["annotations"]["readOnlyHint"], false);

        // 2. `get_recent_voice_events` filters by kind and returns newestTsMs cursor.
        let voice_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "get_recent_voice_events",
                    "arguments": { "windowSecs": 600, "kind": "auto_next", "limit": 10 }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let voice_text = voice_resp["result"]["content"][0]["text"].as_str().unwrap();
        let voice_body: serde_json::Value = serde_json::from_str(voice_text).unwrap();
        assert_eq!(voice_body["windowSecs"], 600);
        assert_eq!(voice_body["count"], 1);
        assert!(voice_body["newestTsMs"].as_i64().is_some());
        assert_eq!(voice_body["events"][0]["outcome"], "aborted");

        // 3. `get_recent_runtime_logs` filters by substring and returns matching lines.
        let logs_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "get_recent_runtime_logs",
                    "arguments": { "filter": "Auto-next", "limit": 50 }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let logs_text = logs_resp["result"]["content"][0]["text"].as_str().unwrap();
        let logs_body: serde_json::Value = serde_json::from_str(logs_text).unwrap();
        assert_eq!(logs_body["count"], 1);

        // 4. `get_runtime_status` merges live desktop status with `perf`.
        let status_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": { "name": "get_runtime_status", "arguments": {} }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let status_body: serde_json::Value =
            serde_json::from_str(status_resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(status_body["stt"]["model"], "parakeet-tdt-0.6b-v2");
        assert!(status_body["perf"]["mcp"]["totalCalls"].as_u64().is_some());

        // 5. `inspect_voice_bundle` returns trace summary for matching ID.
        let bundle_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": { "name": "inspect_voice_bundle", "arguments": { "id": "ep-1" } }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let bundle_body: serde_json::Value =
            serde_json::from_str(bundle_resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(bundle_body["bundleKind"], "ram_repro");
        assert_eq!(bundle_body["traceSummary"]["passCount"], 3);

        // 6. `list_hud_cards` filters by source.
        let cards_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": { "name": "list_hud_cards", "arguments": { "source": "live-dictation" } }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let cards_body: serde_json::Value =
            serde_json::from_str(cards_resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(cards_body["count"], 1);
        assert_eq!(cards_body["cards"][0]["source"], "live-dictation");

        // 7. `list_attention_items(includeHistory: true)` returns queue transition history.
        let _ = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "push_attention_item",
                    "arguments": { "dedupeKey": "orca:test", "appName": "Orca", "title": "test", "preview": "approve?" }
                }
            }))
            .send()
            .await
            .unwrap();
        let _ = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": { "name": "resolve_attention_item", "arguments": { "id": "orca:test" } }
            }))
            .send()
            .await
            .unwrap();
        let att_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "list_attention_items",
                    "arguments": { "includeHistory": true, "historyLimit": 10 }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let att_body: serde_json::Value =
            serde_json::from_str(att_resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(att_body["totalCount"], 0);
        let hist = att_body["history"].as_array().unwrap();
        assert_eq!(hist.len(), 2);
        assert_eq!(hist[0]["action"], "resolved");
        assert_eq!(hist[1]["action"], "enqueued");

        // 8. `get_timeline(includeVoiceEvents: true)` interleaves dev_recorder events.
        let tl_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "get_timeline",
                    "arguments": { "sinceMinutes": 10, "includeVoiceEvents": true, "limit": 20 }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let tl_body: serde_json::Value =
            serde_json::from_str(tl_resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        let tl_items = tl_body["items"].as_array().unwrap();
        assert!(tl_items.iter().any(|i| i["kind"] == "voice_event" && i["voiceKind"] == "auto_next"));

        // 9. Failed MCP tool call + `x-bugle-mcp-client` header attribution are recorded in both
        //    in-memory `McpUsageStats` and persistent SQLite `/api/mcp/analytics` & `get_runtime_status`.
        let err_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .header("x-bugle-mcp-client", "antigravity-cli")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "nonexistent_tool",
                    "arguments": {}
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(err_resp["error"].is_object());

        // Give the background SQLite insert task a brief moment to flush.
        tokio::time::sleep(Duration::from_millis(40)).await;

        let stats_resp: McpUsageStats = client
            .get(format!("{base}/api/mcp/stats"))
            .bearer_auth("secret-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(stats_resp.error_calls >= 1);
        assert!(stats_resp
            .connected_clients
            .iter()
            .any(|c| c == "antigravity-cli"));
        assert_eq!(
            stats_resp
                .tool_latencies
                .get("nonexistent_tool")
                .map(|s| s.error_calls),
            Some(1)
        );

        let analytics_resp: context_engine::McpToolUsageAnalyticsSummary = client
            .get(format!("{base}/api/mcp/analytics?days=30"))
            .bearer_auth("secret-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(analytics_resp.total_calls >= 8);
        assert_eq!(analytics_resp.error_calls, 1);
        assert_eq!(
            analytics_resp.registered_tool_count,
            mcp_registered_tool_names().len()
        );
        assert!(analytics_resp
            .by_client
            .iter()
            .any(|c| c.client_name == "antigravity-cli" && c.error_calls >= 1));
        assert!(analytics_resp
            .unused_tools
            .iter()
            .any(|t| t == "save_clip"));

        let rt_analytics_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "get_runtime_status",
                    "arguments": { "includeMcpAnalyticsDays": 7 }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let rt_analytics_body: serde_json::Value = serde_json::from_str(
            rt_analytics_resp["result"]["content"][0]["text"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(rt_analytics_body["mcpAnalytics"]["sinceDays"], 7);
        assert!(rt_analytics_body["mcpAnalytics"]["totalCalls"].as_u64().unwrap() >= 8);

        handle.abort();
    }

    #[test]
    fn attention_callbacks_override_standalone_queue_mutations_and_snapshots() {
        let store = Arc::new(ContextStore::default());
        let cards = Arc::new(RwLock::new(Vec::new()));
        let (events_tx, _) = broadcast::channel(8);

        let snap_calls = Arc::new(AtomicUsize::new(0));
        let upsert_calls = Arc::new(AtomicUsize::new(0));
        let resolve_calls = Arc::new(AtomicUsize::new(0));

        let sc = snap_calls.clone();
        let uc = upsert_calls.clone();
        let rc = resolve_calls.clone();

        let state = BusServerState::new("tok".into(), store, cards, events_tx, None)
            .with_attention_callbacks(
                Arc::new(move || {
                    sc.fetch_add(1, Ordering::Relaxed);
                    AttentionQueueSnapshot {
                        flow_auto_advance: true,
                        flow_auto_advance_app: Some("Orca".into()),
                        ..Default::default()
                    }
                }),
                Arc::new(move |req| {
                    uc.fetch_add(1, Ordering::Relaxed);
                    sanitize_attention_request(req, Utc::now())
                }),
                Arc::new(move |key| {
                    rc.fetch_add(1, Ordering::Relaxed);
                    key == "orca:test"
                }),
            );

        let snap = state.attention_snapshot();
        assert_eq!(snap.flow_auto_advance_app.as_deref(), Some("Orca"));
        assert_eq!(snap_calls.load(Ordering::Relaxed), 1);

        let saved = state
            .upsert_attention_item(PushAttentionItemRequest {
                dedupe_key: Some("orca:test".into()),
                source_id: Some("orca".into()),
                source_label: Some("Orca".into()),
                title: "Delegated item".into(),
                subtitle: None,
                reason: Some("Ready".into()),
                preview: "Done".into(),
                priority: shared_types::AttentionPriority::Ready,
                focus_target: shared_types::AttentionFocusTarget::FocusWindow {
                    app_name: "Orca".into(),
                    pid: None,
                    window_title_contains: None,
                },
                auto_resolve: None,
                ttl_secs: Some(300),
            })
            .expect("delegated upsert should succeed");
        assert_eq!(saved.dedupe_key, "orca:test");
        assert_eq!(upsert_calls.load(Ordering::Relaxed), 1);
        // Standalone queue was NOT touched because the host callback owned the write path.
        assert_eq!(state.attention_queue.write().snapshot(Utc::now(), 0).total_count, 0);

        assert!(state.resolve_attention_item("orca:test"));
        assert!(!state.resolve_attention_item("orca:missing"));
        assert_eq!(resolve_calls.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn mcp_v2_improvements_dedupe_batch_crop_tabs_diag_and_sync() {
        let store = Arc::new(ContextStore::default());
        let cards = Arc::new(RwLock::new(Vec::new()));
        let (events_tx, _) = broadcast::channel(16);

        let make_jpeg = |w: u32, h: u32, r: u8, g: u8, b: u8| -> Vec<u8> {
            let img = image::RgbImage::from_pixel(w, h, image::Rgb([r, g, b]));
            let mut out = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::Cursor::new(&mut out), 85)
                .encode(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgb8)
                .unwrap();
            out
        };

        let dark_bytes = make_jpeg(600, 400, 20, 22, 26);
        let light_bytes = make_jpeg(600, 400, 245, 246, 248);

        // Two bursts on the same docs page (different hash fragment) + one distinct page.
        let now = Utc::now();
        store.push_hot_moment(context_engine::HotUiMoment {
            id: "m-docs-old".into(),
            timestamp: now - chrono::Duration::seconds(50),
            trigger: "scroll".into(),
            trigger_label: None,
            app_name: "Google Chrome".into(),
            window_title: "Recipes | Docs".into(),
            url: Some("http://127.0.0.1:4173/guide/recipes/#top".into()),
            context_label: None,
            added_text: "old scroll".into(),
            excerpt: "Recipes old".into(),
            image_hash: Some(1),
            image_mime: "image/jpeg".into(),
            width: 600,
            height: 400,
            image_bytes: Arc::new(dark_bytes.clone()),
        });
        store.push_hot_moment(context_engine::HotUiMoment {
            id: "m-docs-new".into(),
            timestamp: now - chrono::Duration::seconds(30),
            trigger: "click".into(),
            trigger_label: None,
            app_name: "Google Chrome".into(),
            window_title: "Recipes | Docs".into(),
            url: Some("http://127.0.0.1:4173/guide/recipes/#table".into()),
            context_label: None,
            added_text: "settled table".into(),
            excerpt: "Recipes settled".into(),
            image_hash: Some(2),
            image_mime: "image/jpeg".into(),
            width: 600,
            height: 400,
            image_bytes: Arc::new(dark_bytes.clone()),
        });
        store.push_hot_moment(context_engine::HotUiMoment {
            id: "m-settings".into(),
            timestamp: now - chrono::Duration::seconds(10),
            trigger: "app_switch".into(),
            trigger_label: None,
            app_name: "Google Chrome".into(),
            window_title: "Settings | Docs".into(),
            url: Some("http://127.0.0.1:4173/guide/settings/".into()),
            context_label: None,
            added_text: "light theme".into(),
            excerpt: "Settings light".into(),
            image_hash: Some(3),
            image_mime: "image/jpeg".into(),
            width: 600,
            height: 400,
            image_bytes: Arc::new(light_bytes.clone()),
        });

        let make_snap = |title: &str, url: &str, ts: chrono::DateTime<Utc>| ContextSnapshot {
            id: uuid::Uuid::new_v4(),
            timestamp: ts,
            window: shared_types::ActiveWindowInfo {
                app_name: "Google Chrome".into(),
                window_title: title.into(),
                bundle_id: None,
                pid: Some(123),
                url: Some(url.into()),
                context_label: None,
                ..Default::default()
            },
            ax_text: None,
            ocr_text: Some(title.into()),
            combined_text: title.into(),
            image_hash: None,
            screenshot_path: None,
            screenshot_thumb_base64: None,
            screenshot_mime: None,
            screenshot_width: None,
            screenshot_height: None,
            recent_transcripts: Vec::new(),
            redacted: false,
            redaction_reason: None,
            watcher_summary: None,
        };

        // Also seed SQLite snapshots for `get_timeline(dedupeBy: "page")`.
        for (title, url, offset_s) in [
            ("Recipes | Docs", "http://127.0.0.1:4173/guide/recipes/", 60),
            ("Recipes | Docs", "http://127.0.0.1:4173/guide/recipes/#sec", 40),
            ("Settings | Docs", "http://127.0.0.1:4173/guide/settings/", 20),
        ] {
            let snap = make_snap(title, url, now - chrono::Duration::seconds(offset_s));
            store.push_snapshot(snap);
        }

        let dark_for_cap = dark_bytes.clone();
        let state = BusServerState::new(
            "secret-token".into(),
            store,
            cards,
            events_tx,
            Some(Arc::new(move || {
                let snap = make_snap(
                    "Recipes | Docs",
                    "http://127.0.0.1:4173/guide/recipes/",
                    Utc::now(),
                );
                Ok((
                    snap,
                    Some(perception::CapturedFrame {
                        bytes: dark_for_cap.clone(),
                        mime_type: "image/jpeg".into(),
                        width: 600,
                        height: 400,
                        thumb_base64: None,
                        image_hash: 42,
                        saved_path: None,
                        appearance: None,
                    }),
                ))
            })),
        )
        .with_git_head(Some("abc1234".into()))
        .with_window_capture_callbacks(
            Arc::new(|| {
                Ok(vec![VisibleWindowInfo {
                    window_id: 77,
                    app_name: "Google Chrome".into(),
                    window_title: "Recipes | Docs".into(),
                    bundle_id: None,
                    url: Some("http://127.0.0.1:4173/guide/recipes/".into()),
                    pid: 123,
                    x: 0,
                    y: 0,
                    width: 1440,
                    height: 900,
                    display_name: Some("Built-in".into()),
                    is_primary_display: true,
                    is_focused: false,
                    is_private: false,
                }])
            }),
            Arc::new(|_| anyhow::bail!("unused")),
        )
        .with_browser_tabs_callback(Arc::new(|_| {
            vec![
                shared_types::BrowserTabInfo {
                    app_name: "Google Chrome".into(),
                    window_index: 1,
                    tab_index: 1,
                    title: "Recipes | Docs".into(),
                    url: "http://127.0.0.1:4173/guide/recipes/".into(),
                    is_active: true,
                    is_private: false,
                },
                shared_types::BrowserTabInfo {
                    app_name: "Google Chrome".into(),
                    window_index: 1,
                    tab_index: 2,
                    title: "Example External".into(),
                    url: "https://example.com/docs".into(),
                    is_active: false,
                    is_private: false,
                },
            ]
        }));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = build_router(state);
        let handle = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // 1. initialize returns listChanged: true, gitHead, toolCount, and x-bugle-tools-hash header.
        let init_http = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }))
            .send()
            .await
            .unwrap();
        let tools_hash = init_http
            .headers()
            .get("x-bugle-tools-hash")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        assert_eq!(tools_hash, mcp_tools_fingerprint());
        let init_body: serde_json::Value = init_http.json().await.unwrap();
        assert_eq!(init_body["result"]["capabilities"]["tools"]["listChanged"], true);
        assert_eq!(init_body["result"]["serverInfo"]["gitHead"], "abc1234");
        assert_eq!(
            init_body["result"]["serverInfo"]["toolCount"],
            mcp_registered_tool_names().len()
        );

        // 2. get_dashcam_status includes serverVersion, gitHead, toolCount.
        let dash_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": { "name": "get_dashcam_status", "arguments": {} }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let dash_body: serde_json::Value =
            serde_json::from_str(dash_resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(dash_body["gitHead"], "abc1234");
        assert_eq!(dash_body["toolCount"], mcp_registered_tool_names().len());
        assert!(dash_body["serverVersion"].as_str().is_some());

        // 3. get_recent_moments with dedupeBy="page" + includeTopImages=2 + crop="content" + format="png".
        let mom_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "get_recent_moments",
                    "arguments": {
                        "dedupeBy": "page",
                        "urlContains": "127.0.0.1:4173",
                        "includeTopImages": 2,
                        "crop": "content",
                        "format": "png"
                    }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let mom_content = mom_resp["result"]["content"].as_array().unwrap();
        assert_eq!(mom_content.len(), 3, "text + 2 attached top PNG images");
        assert_eq!(mom_content[1]["mimeType"], "image/png");
        assert_eq!(mom_content[2]["mimeType"], "image/png");
        let mom_body: serde_json::Value =
            serde_json::from_str(mom_content[0]["text"].as_str().unwrap()).unwrap();
        let moments = mom_body["moments"].as_array().unwrap();
        assert_eq!(moments.len(), 2, "two bursts on recipes should dedupe to newest");
        assert_eq!(moments[0]["id"], "m-docs-new");
        assert_eq!(moments[1]["id"], "m-settings");

        // 4. get_timeline with dedupeBy="page" collapses consecutive same-page snapshots.
        let tl_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "get_timeline",
                    "arguments": { "dedupeBy": "page", "urlContains": "127.0.0.1:4173" }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let tl_body: serde_json::Value =
            serde_json::from_str(tl_resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(tl_body["items"].as_array().unwrap().len(), 2);

        // 5. get_snapshot_frame batch snapshotIds returns frames + missing + processed PNGs + appearance.
        let batch_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "get_snapshot_frame",
                    "arguments": {
                        "snapshotIds": ["m-docs-new", "m-settings", "does-not-exist"],
                        "crop": "content",
                        "maxWidth": 300,
                        "format": "png"
                    }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let batch_content = batch_resp["result"]["content"].as_array().unwrap();
        assert_eq!(batch_content.len(), 3, "text + 2 PNG blocks");
        assert_eq!(batch_content[1]["mimeType"], "image/png");
        let batch_body: serde_json::Value =
            serde_json::from_str(batch_content[0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(batch_body["count"], 2);
        assert_eq!(batch_body["frames"][0]["appearance"], "dark");
        assert_eq!(batch_body["frames"][0]["cropped"], true);
        assert_eq!(batch_body["frames"][0]["width"], 300);
        assert_eq!(batch_body["frames"][1]["appearance"], "light");
        assert_eq!(batch_body["missing"].as_array().unwrap().len(), 1);

        // 6. list_browser_tabs (localhostOnly) & list_visible_windows(includeBrowserTabs).
        let tabs_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": { "name": "list_browser_tabs", "arguments": { "localhostOnly": true } }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let tabs_body: serde_json::Value =
            serde_json::from_str(tabs_resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(tabs_body["count"], 1);
        assert_eq!(tabs_body["tabs"][0]["url"], "http://127.0.0.1:4173/guide/recipes/");

        let wins_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "list_visible_windows",
                    "arguments": { "includeBrowserTabs": true, "query": "4173" }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let wins_body: serde_json::Value =
            serde_json::from_str(wins_resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(wins_body["count"], 1);
        assert_eq!(wins_body["browserTabs"].as_array().unwrap().len(), 1);

        // 7. get_browser_diagnostics strictly rejects non-loopback URLs.
        let diag_err: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "get_browser_diagnostics",
                    "arguments": { "url": "https://example.com/" }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(diag_err["error"]["code"], -32602);

        // 8. capture_screen honors crop/maxWidth/format and returns detected visual appearance.
        let cap_resp: serde_json::Value = client
            .post(format!("{base}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "capture_screen",
                    "arguments": { "crop": "content", "maxWidth": 400, "format": "png" }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let cap_content = cap_resp["result"]["content"].as_array().unwrap();
        assert_eq!(cap_content[1]["mimeType"], "image/png");
        let cap_body: serde_json::Value =
            serde_json::from_str(cap_content[0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(cap_body["appearance"], "dark");
        assert_eq!(cap_body["cropped"], true);
        assert_eq!(cap_body["screenshotWidth"], 400);

        handle.abort();
    }

    #[tokio::test]
    async fn mcp_targeted_capture_uses_single_pass_options_callback_without_redecode() {
        let store = Arc::new(ContextStore::default());
        let cards = Arc::new(RwLock::new(Vec::new()));
        let (tx, _) = broadcast::channel(16);

        let sentinel_png = b"\x89PNG-single-pass-sentinel".to_vec();
        let sentinel_clone = sentinel_png.clone();
        let received_opts = Arc::new(RwLock::new(None));
        let received_opts_cb = received_opts.clone();

        let state = BusServerState::new("secret-token".into(), store, cards, tx, None)
            .with_window_capture_with_options_callback(Arc::new(move |selector, opts| {
                *received_opts_cb.write() = Some(opts);
                let frame = CapturedFrame {
                    width: 640,
                    height: 360,
                    mime_type: "image/png".into(),
                    bytes: sentinel_clone.clone(),
                    thumb_base64: None,
                    image_hash: 7,
                    saved_path: None,
                    appearance: Some("light"),
                };
                Ok((
                    TargetedWindowCaptureResult {
                        window: VisibleWindowInfo {
                            window_id: 91,
                            app_name: selector.app_name.unwrap_or_else(|| "Google Chrome".into()),
                            window_title: "Docs".into(),
                            ..Default::default()
                        },
                        timestamp: Utc::now(),
                        ocr_text: String::new(),
                        ax_text: String::new(),
                        screenshot_path: None,
                        screenshot_mime: Some("image/png".into()),
                        screenshot_width: Some(640),
                        screenshot_height: Some(360),
                        redacted: false,
                        redaction_reason: None,
                    },
                    Some(frame),
                    opts.crop.is_some(),
                ))
            }));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = build_router(state);
        let handle = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });

        let client = reqwest::Client::new();
        let resp: serde_json::Value = client
            .post(format!("http://{addr}/mcp"))
            .bearer_auth("secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "capture_screen",
                    "arguments": {
                        "appName": "Google Chrome",
                        "crop": "content",
                        "maxWidth": 640,
                        "format": "png"
                    }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();

        let opts = received_opts.read().expect("single-pass callback must be invoked");
        assert_eq!(opts.crop, Some(crate::image_ops::CropSpec::Content));
        assert_eq!(opts.max_width, Some(640));
        assert_eq!(opts.format, Some(crate::image_ops::ImageFormatOpt::Png));

        let content = resp["result"]["content"].as_array().unwrap();
        let meta: serde_json::Value =
            serde_json::from_str(content[0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(meta["appearance"], "light");
        assert_eq!(meta["cropped"], true);
        assert_eq!(meta["screenshotWidth"], 640);
        assert_eq!(meta["screenshotMime"], "image/png");
        assert_eq!(content[1]["mimeType"], "image/png");
        use base64::Engine;
        let returned = base64::engine::general_purpose::STANDARD
            .decode(content[1]["data"].as_str().unwrap())
            .unwrap();
        assert_eq!(
            returned, sentinel_png,
            "single-pass frame bytes must be passed through without re-encoding"
        );

        handle.abort();
    }
}
