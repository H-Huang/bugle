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
    DefaultScreenCapturer, DefaultWindowInspector, OcrEngine, WindowCaptureOutcome,
};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};
use shared_types::{
    ContextSnapshot, HudActionKind, HudActionStyle, HudCard, HudCardAction, HudCardStatus,
    HudEvent, PrivacyConfig, VisibleWindowInfo, WindowCaptureSelector, MAX_HUD_CARDS,
};
use std::net::{IpAddr, SocketAddr};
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

pub type CaptureWindowCallback = Arc<
    dyn Fn(WindowCaptureSelector) -> Result<(TargetedWindowCaptureResult, Option<CapturedFrame>)>
        + Send
        + Sync,
>;

/// Lists visible on-screen windows across all displays after filtering out any window
/// blocked by `PrivacyGuard` so private titles never leak to external agents.
pub fn list_visible_windows_with_privacy(
    privacy: &PrivacyConfig,
) -> Result<Vec<VisibleWindowInfo>> {
    let active = perception::window::inspect_focused_window_basic();
    let windows = perception_list_visible_windows(Some(&active))?;
    Ok(windows
        .into_iter()
        .filter(|w| {
            context_engine::PrivacyGuard::check(&w.to_active_window_info(), privacy).is_none()
        })
        .collect())
}

/// Captures a specific visible window across any display while enforcing `PrivacyGuard`
/// *before* reading any pixels, plus optional on-device OCR.
pub fn capture_window_with_privacy(
    selector: &WindowCaptureSelector,
    privacy: &PrivacyConfig,
    enable_ocr: bool,
    snapshot_dir: std::path::PathBuf,
) -> Result<(TargetedWindowCaptureResult, Option<CapturedFrame>)> {
    let active = perception::window::inspect_focused_window_basic();
    let capturer = DefaultScreenCapturer {
        max_dimension: 2048,
        jpeg_quality: 90,
        snapshot_dir,
        max_saved_files: usize::MAX,
    };
    let outcome = capturer.capture_window_by_selector_guarded(selector, Some(&active), |w| {
        context_engine::PrivacyGuard::check(&w.to_active_window_info(), privacy)
    })?;

    match outcome {
        WindowCaptureOutcome::Blocked { window, reason } => Ok((
            TargetedWindowCaptureResult {
                window,
                timestamp: Utc::now(),
                ocr_text: String::new(),
                screenshot_path: None,
                screenshot_mime: None,
                screenshot_width: None,
                screenshot_height: None,
                redacted: true,
                redaction_reason: Some(reason),
            },
            None,
        )),
        WindowCaptureOutcome::Captured { window, frame } => {
            let ocr_text = if enable_ocr && selector.run_ocr {
                let ocr = DefaultOcrEngine;
                ocr.extract_text(&frame.bytes)
                    .ok()
                    .flatten()
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let result = TargetedWindowCaptureResult {
                window,
                timestamp: Utc::now(),
                ocr_text,
                screenshot_path: frame.saved_path.clone(),
                screenshot_mime: Some(frame.mime_type.clone()),
                screenshot_width: Some(frame.width),
                screenshot_height: Some(frame.height),
                redacted: false,
                redaction_reason: None,
            };
            Ok((result, Some(frame)))
        }
    }
}

const MAX_CARD_ID_CHARS: usize = 128;
const MAX_CARD_TITLE_CHARS: usize = 512;
const MAX_CARD_SUBTITLE_CHARS: usize = 512;
pub(crate) const MAX_CARD_MARKDOWN_BYTES: usize = 128 * 1024;
const MAX_CARD_ACTIONS: usize = 16;
const MAX_WS_CONNECTIONS: usize = 32;
pub(crate) const MAX_WS_FRAME_BYTES: usize = 128 * 1024;
pub(crate) const MAX_WS_MESSAGE_BYTES: usize = 512 * 1024;

#[derive(Clone)]
pub struct BusServerState {
    pub token: String,
    pub store: Arc<ContextStore>,
    pub cards: Arc<RwLock<Vec<HudCard>>>,
    pub events_tx: broadcast::Sender<HudEvent>,
    pub on_capture: CaptureCallback,
    pub on_list_windows: ListWindowsCallback,
    pub on_capture_window: CaptureWindowCallback,
    pub clips_dir: Arc<RwLock<Option<String>>>,
    pub tool_registry: Arc<hud_sdk::ToolRegistry>,
    pub tool_tokens: Arc<hud_sdk::ToolTokenStore>,
    pub transcription_leases: Arc<hud_sdk::TranscriptionLeaseManager>,
    pub tool_bridge: Arc<crate::tools_api::ToolBusBridge>,
    pub(crate) ws_conn_limit: Arc<Semaphore>,
    pub(crate) capture_lock: Arc<Semaphore>,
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
        let store_for_win_cap = store.clone();
        let default_capture_window_cb: CaptureWindowCallback = Arc::new(move |selector| {
            capture_window_with_privacy(
                &selector,
                &PrivacyConfig::default(),
                true,
                store_for_win_cap.frames_dir().to_path_buf(),
            )
        });

        let default_tools_dir = dirs::config_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join(shared_types::brand::APP_SLUG)
            .join("tools");

        Self {
            token,
            store,
            cards,
            events_tx,
            on_capture: capture_cb,
            on_list_windows: default_list_windows_cb,
            on_capture_window: default_capture_window_cb,
            clips_dir: Arc::new(RwLock::new(None)),
            tool_registry: Arc::new(hud_sdk::ToolRegistry::new(default_tools_dir)),
            tool_tokens: Arc::new(hud_sdk::ToolTokenStore::new()),
            transcription_leases: Arc::new(hud_sdk::TranscriptionLeaseManager::new()),
            tool_bridge: Arc::new(crate::tools_api::ToolBusBridge::default()),
            ws_conn_limit: Arc::new(Semaphore::new(MAX_WS_CONNECTIONS)),
            capture_lock: Arc::new(Semaphore::new(1)),
        }
    }

    pub fn with_clips_dir(mut self, clips_dir: Arc<RwLock<Option<String>>>) -> Self {
        self.clips_dir = clips_dir;
        self
    }

    pub fn with_window_capture_callbacks(
        mut self,
        on_list_windows: ListWindowsCallback,
        on_capture_window: CaptureWindowCallback,
    ) -> Self {
        self.on_list_windows = on_list_windows;
        self.on_capture_window = on_capture_window;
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
        {
            let mut guard = self.cards.write();
            if let Some(existing) = guard.iter_mut().find(|c| c.id == card.id) {
                if let Some(owner) = required_owner {
                    if existing.source != owner {
                        return None;
                    }
                }
                *existing = card.clone();
            } else {
                guard.insert(0, card.clone());
                if guard.len() > MAX_HUD_CARDS {
                    guard.truncate(MAX_HUD_CARDS);
                }
            }
        }
        let _ = self
            .events_tx
            .send(HudEvent::CardUpserted(Box::new(card.clone())));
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
    }
    next.run(req).await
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

async fn health_handler() -> impl IntoResponse {
    Json(json!({
        "ok": true,
        "service": format!("{}-agent-bus", shared_types::brand::APP_SLUG),
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

/// Strips large base64 thumbnail blobs from snapshots returned over text-oriented MCP/REST
/// endpoints to prevent megabyte-scale JSON responses and LLM token waste.
pub(crate) fn strip_snapshot_thumb(mut snap: ContextSnapshot) -> ContextSnapshot {
    snap.screenshot_thumb_base64 = None;
    snap
}

async fn get_context_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.token) {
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
    if !check_auth(&headers, None, &state.token) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }
    let limit = q.limit.unwrap_or(10).min(50);
    let snapshots: Vec<ContextSnapshot> = state
        .store
        .list_snapshots(limit)
        .into_iter()
        .map(strip_snapshot_thumb)
        .collect();
    Json(json!({
        "snapshots": snapshots,
        "transcripts": state.store.recent_transcripts(limit),
    }))
    .into_response()
}

async fn list_cards_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.token) {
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
    if !check_auth(&headers, None, &state.token) {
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
    if !check_auth(&headers, None, &state.token) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" }))).into_response();
    }
    let removed = state.dismiss_card(&id);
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
    if !check_auth(&headers, q.token.as_deref(), &state.token) {
        return (StatusCode::UNAUTHORIZED, "unauthorized").into_response();
    }
    let Ok(permit) = state.ws_conn_limit.clone().try_acquire_owned() else {
        return (StatusCode::SERVICE_UNAVAILABLE, "too many websocket connections").into_response();
    };
    ws.max_frame_size(MAX_WS_FRAME_BYTES)
        .max_message_size(MAX_WS_MESSAGE_BYTES)
        .on_upgrade(move |socket| handle_ws_client(socket, state, permit))
}

async fn handle_ws_client(socket: WebSocket, state: BusServerState, _permit: OwnedSemaphorePermit) {
    let (mut sender, mut receiver) = socket.split();
    let mut rx = state.events_tx.subscribe();

    let send_loop = async {
        loop {
            match rx.recv().await {
                Ok(mut evt) => {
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
        "{app} continuously observes the user's desktop windows across all displays, recent app/browser transitions, and diarized voice or call transcripts (always respecting Privacy Guard). Whenever the user refers to what is on their screen ('this page', 'the landing page', 'this bug', 'look at this', 'the UI'), a window open side-by-side or on another monitor, a recently visited app/tab, a recent meeting/call, or includes a `[HUD Context | ...]` trailer, proactively call {app} MCP tools instead of asking the user to paste context manually:\n- `list_visible_windows`: list all non-redacted visible windows across all displays (great when the user is chatting in Orca/an IDE while looking at Chrome or another app on a second window/monitor).\n- `capture_screen`: take a fresh screenshot right now — pass optional `windowId`, `appName`, or `title` to capture a specific non-focused window (like Chrome) without switching the user's focus, or omit them to capture the active window.\n- `get_current_context`: active app, title, URL, extracted Accessibility/OCR text, recent transcripts, and screenshot path.\n- `get_timeline`: chronological recent app/tab switches and spoken turns.\n- `search_memory`: full-text search across past screens and transcripts.\n- `get_transcript_window`: recent diarized call/recording quotes.\n- `get_snapshot_frame`: fetch a specific historical keyframe image returned by `search_memory` or `get_timeline`.\n- `push_hud_card` / `update_hud_card`: post concise floating updates to the user's HUD overlay."
    )
}

async fn mcp_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> impl IntoResponse {
    if !check_auth(&headers, None, &state.token) {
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

    // Per JSON-RPC 2.0, any request omitting `id` is a notification and expects no response payload.
    let Some(req_id) = req.id else {
        return StatusCode::ACCEPTED.into_response();
    };

    let result = match req.method.as_str() {
        "initialize" => Ok(json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {},
                "resources": {}
            },
            "serverInfo": {
                "name": shared_types::brand::MCP_SERVER_NAME,
                "version": env!("CARGO_PKG_VERSION")
            },
            "instructions": mcp_server_instructions()
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": mcp_tool_definitions() })),
        "tools/call" => handle_mcp_tool_call(&state, &req.params).await,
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

    Json(resp).into_response()
}

fn mcp_tool_definitions() -> Value {
    json!([
        {
            "name": "get_current_context",
            "description": "Returns the latest observed screen context snapshot (active app, window title, URL, extracted Accessibility/OCR text, recent voice transcripts, and screenshot file path).",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "list_visible_windows",
            "description": "Lists all visible, non-minimized, non-redacted application windows across all connected displays (ordered front-to-back). Use this when the user is chatting in an IDE/Orca while referring to another open window (e.g. Chrome, Simulator, Figma) on the same or another monitor.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "appName": {
                        "type": "string",
                        "description": "Optional case-insensitive app name substring filter (e.g. 'Chrome', 'Safari')."
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional case-insensitive substring filter matched against app name or window title."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100
                    }
                }
            }
        },
        {
            "name": "capture_screen",
            "description": "Captures a fresh screenshot and text right now and returns both structured metadata and the JPEG image. By default captures the active window; pass optional `windowId`, `appName`, or `title` (from `list_visible_windows`) to capture any visible non-focused window across any display without stealing focus (always respecting Privacy Guard).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "includeImage": {
                        "type": "boolean",
                        "description": "Whether to return the base64 JPEG image content block (default true)."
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
                        "description": "Whether to run on-device OCR on targeted window captures (default true)."
                    }
                }
            }
        },
        {
            "name": "list_context_history",
            "description": "Lists recent diffed screen context snapshots and recent spoken voice transcripts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 30 }
                }
            }
        },
        {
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
        },
        {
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
        },
        {
            "name": "dismiss_hud_card",
            "description": "Removes a card from the floating HUD by ID.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "string" }
                }
            }
        },
        {
            "name": "search_memory",
            "description": "Full-text search (SQLite FTS5) across rolling Dashcam memory: past screen OCR/AX text and diarized spoken transcripts. Redacted windows are never returned.",
            "inputSchema": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": { "type": "string", "description": "Keywords or phrase to search for." },
                    "kind": { "type": "string", "enum": ["all", "screen", "transcript"] },
                    "sinceMinutes": { "type": "integer", "minimum": 1, "maximum": 1440 },
                    "appName": { "type": "string", "description": "Optional app name filter (e.g. Chrome, Orca)." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50 }
                }
            }
        },
        {
            "name": "get_timeline",
            "description": "Returns a chronological interleaved timeline of recent screen/app transitions and diarized transcript turns from Dashcam memory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "sinceMinutes": { "type": "integer", "minimum": 1, "maximum": 1440 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200 }
                }
            }
        },
        {
            "name": "get_transcript_window",
            "description": "Returns diarized spoken transcript segments from Dashcam memory within a recent time window, optionally filtered by speaker.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "sinceMinutes": { "type": "integer", "minimum": 1, "maximum": 1440 },
                    "speaker": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200 }
                }
            }
        },
        {
            "name": "get_snapshot_frame",
            "description": "Returns metadata and optionally the saved keyframe image for a specific non-redacted Dashcam snapshot ID returned by search_memory or get_timeline.",
            "inputSchema": {
                "type": "object",
                "required": ["snapshotId"],
                "properties": {
                    "snapshotId": { "type": "string" },
                    "includeImage": { "type": "boolean", "description": "Include base64 image block if the keyframe file is still on disk (default true)." }
                }
            }
        },
        {
            "name": "save_clip",
            "description": "Exports the last N minutes from the Dashcam ring buffer into a permanent saved clip folder (Markdown timeline + referenced keyframes).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "lastMinutes": { "type": "integer", "minimum": 1, "maximum": 240 }
                }
            }
        }
    ])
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
            let payload = json!({
                "snapshot": state.store.latest_snapshot().map(strip_snapshot_thumb),
                "recentTranscripts": state.store.recent_transcripts(10),
                "latestJsonPath": state.store.latest_json_path(),
            });
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&payload).unwrap_or_default() }]
            }))
        }
        "list_visible_windows" => {
            let app_filter = args
                .get("appName")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_lowercase);
            let query_filter = args
                .get("query")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_lowercase);
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(25)
                .clamp(1, 100) as usize;
            let cb = state.on_list_windows.clone();
            let windows = tokio::task::spawn_blocking(move || cb())
                .await
                .map_err(|e| json!({ "code": -32603, "message": format!("list_visible_windows join error: {e}") }))?
                .map_err(|e| json!({ "code": -32603, "message": format!("list_visible_windows failed: {e}") }))?;

            let filtered: Vec<VisibleWindowInfo> = windows
                .into_iter()
                .filter(|w| {
                    if let Some(ref af) = app_filter {
                        if !w.app_name.to_lowercase().contains(af.as_str()) {
                            return false;
                        }
                    }
                    if let Some(ref qf) = query_filter {
                        if !w.app_name.to_lowercase().contains(qf.as_str())
                            && !w.window_title.to_lowercase().contains(qf.as_str())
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
                "windows": filtered,
            });
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&payload).unwrap_or_default() }]
            }))
        }
        "capture_screen" => {
            let include_image = args
                .get("includeImage")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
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
                run_ocr: args
                    .get("runOcr")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            };
            let _capture_permit = state
                .capture_lock
                .acquire()
                .await
                .map_err(|e| json!({ "code": -32603, "message": format!("capture semaphore closed: {e}") }))?;

            if selector.has_target() {
                let cb = state.on_capture_window.clone();
                let (result, frame) = tokio::task::spawn_blocking(move || cb(selector))
                    .await
                    .map_err(|e| json!({ "code": -32603, "message": format!("targeted capture join error: {e}") }))?
                    .map_err(|e| json!({ "code": -32603, "message": format!("targeted capture failed: {e}") }))?;

                let mut content = vec![json!({
                    "type": "text",
                    "text": serde_json::to_string(&result).unwrap_or_default()
                })];
                if include_image && !result.redacted {
                    if let Some(f) = frame {
                        content.push(json!({
                            "type": "image",
                            "data": f.to_base64(),
                            "mimeType": f.mime_type
                        }));
                    }
                }
                return Ok(json!({ "content": content }));
            }

            let cb = state.on_capture.clone();
            let capture_res = tokio::task::spawn_blocking(move || cb())
                .await
                .map_err(|e| json!({ "code": -32603, "message": format!("capture join error: {e}") }))?
                .map_err(|e| json!({ "code": -32603, "message": format!("capture failed: {e}") }))?;

            let (snapshot, frame) = capture_res;
            let light_snapshot = strip_snapshot_thumb(snapshot);
            let mut content = vec![json!({
                "type": "text",
                "text": serde_json::to_string(&light_snapshot).unwrap_or_default()
            })];
            if include_image {
                if let Some(f) = frame {
                    content.push(json!({
                        "type": "image",
                        "data": f.to_base64(),
                        "mimeType": f.mime_type
                    }));
                }
            }
            Ok(json!({ "content": content }))
        }
        "list_context_history" => {
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(10)
                .min(30) as usize;
            let snapshots: Vec<ContextSnapshot> = state
                .store
                .list_snapshots(limit)
                .into_iter()
                .map(strip_snapshot_thumb)
                .collect();
            let payload = json!({
                "snapshots": snapshots,
                "transcripts": state.store.recent_transcripts(limit),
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
                .map(|m| m.clamp(1, 1440));
            let app_name = args.get("appName").and_then(|v| v.as_str());
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(10)
                .clamp(1, 50) as usize;
            let hits = state
                .store
                .search_memory(query, kind, since_minutes, app_name, limit);
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&json!({ "hits": hits })).unwrap_or_default() }]
            }))
        }
        "get_timeline" => {
            let since_minutes = Some(
                args.get("sinceMinutes")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(30)
                    .clamp(1, 1440),
            );
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(40)
                .clamp(1, 200) as usize;
            let items = state.store.get_timeline(since_minutes, None, None, limit);
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&json!({ "items": items })).unwrap_or_default() }]
            }))
        }
        "get_transcript_window" => {
            let since_minutes = Some(
                args.get("sinceMinutes")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(30)
                    .clamp(1, 1440),
            );
            let speaker = args.get("speaker").and_then(|v| v.as_str());
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(60)
                .clamp(1, 200) as usize;
            let segments =
                state
                    .store
                    .get_transcript_window(since_minutes, None, None, speaker, limit);
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&json!({ "segments": segments })).unwrap_or_default() }]
            }))
        }
        "get_snapshot_frame" => {
            let snapshot_id = args
                .get("snapshotId")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| json!({ "code": -32602, "message": "missing snapshotId" }))?;
            let include_image = args
                .get("includeImage")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let snap = state
                .store
                .get_snapshot_by_id(snapshot_id)
                .ok_or_else(|| json!({ "code": -32602, "message": format!("snapshot not found: {snapshot_id}") }))?;
            if snap.redacted {
                return Err(json!({ "code": -32602, "message": "snapshot was redacted by PrivacyGuard" }));
            }
            let light = strip_snapshot_thumb(snap.clone());
            let mut content = vec![json!({
                "type": "text",
                "text": serde_json::to_string(&light).unwrap_or_default()
            })];
            if include_image {
                if let Some(path) = snap.screenshot_path.as_deref() {
                    if let Ok(bytes) = tokio::fs::read(path).await {
                        use base64::Engine;
                        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                        let mime = snap
                            .screenshot_mime
                            .clone()
                            .unwrap_or_else(|| "image/jpeg".to_string());
                        content.push(json!({
                            "type": "image",
                            "data": b64,
                            "mimeType": mime
                        }));
                    }
                }
            }
            Ok(json!({ "content": content }))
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

/// Sends an outbound JSON webhook payload (used by trigger rules or card action buttons).
/// Pins validated DNS resolution results onto the HTTP client to eliminate DNS-rebinding TOCTOU.
pub async fn fire_webhook(url: &str, payload: Value) -> Result<u16> {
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
            .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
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
            Some(12)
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
            };
            Ok((
                TargetedWindowCaptureResult {
                    window: win,
                    timestamp: Utc::now(),
                    ocr_text: "Open-source, local-first AI".into(),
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
        assert!(tools.iter().any(|t| t["name"] == "list_visible_windows"));
        let cap_def = tools.iter().find(|t| t["name"] == "capture_screen").unwrap();
        assert!(cap_def["inputSchema"]["properties"].get("windowId").is_some());
        assert!(cap_def["inputSchema"]["properties"].get("appName").is_some());
        assert!(cap_def["inputSchema"]["properties"].get("title").is_some());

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
                "arguments": { "appName": "Google Chrome", "title": "Landing Page", "includeImage": true }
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
    }
}
