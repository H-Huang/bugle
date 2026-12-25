use crate::server::{
    sanitize_and_validate_card, strip_snapshot_thumb, truncate_bytes_utf8, BusServerState,
    MAX_CARD_MARKDOWN_BYTES, MAX_WS_FRAME_BYTES, MAX_WS_MESSAGE_BYTES,
};
use anyhow::Result;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, patch, post};
use axum::{Json, Router};
use chrono::Utc;
use futures_util::{SinkExt, StreamExt};
use hud_sdk::{
    LeaseTransition, ToolActionPayload, ToolCapability, ToolLlmRequest, ToolManifest,
    ToolPrincipal, TranscriptionLeaseRequest,
};
use serde::Deserialize;
use serde_json::json;
use shared_types::{HudCard, HudCardAction, HudCardStatus, HudEvent};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::OwnedSemaphorePermit;

pub type TranscriptionTransitionCallback =
    Arc<dyn Fn(LeaseTransition) -> Result<()> + Send + Sync>;
pub type LlmCompleteCallback = Arc<
    dyn Fn(ToolLlmRequest) -> Pin<Box<dyn Future<Output = Result<String>> + Send>> + Send + Sync,
>;
pub type TypeTextCallback = Arc<dyn Fn(String) -> Result<()> + Send + Sync>;
pub type InvokeToolActionCallback =
    Arc<dyn Fn(String, String, ToolActionPayload) -> Result<()> + Send + Sync>;

/// Optional host callbacks bridging `agent-bus` tool API requests into the desktop runtime.
#[derive(Default)]
pub struct ToolBusBridge {
    pub on_transcription_transition: Option<TranscriptionTransitionCallback>,
    pub on_complete_llm: Option<LlmCompleteCallback>,
    pub on_type_text: Option<TypeTextCallback>,
    pub on_invoke_tool: Option<InvokeToolActionCallback>,
}

impl ToolBusBridge {
    pub fn notify_transcription(&self, transition: LeaseTransition) {
        if (transition.mic_changed || transition.system_audio_changed)
            && self.on_transcription_transition.is_some()
        {
            if let Some(cb) = &self.on_transcription_transition {
                if let Err(err) = cb(transition) {
                    tracing::warn!(%err, "transcription lease transition callback failed");
                }
            }
        }
    }
}

pub fn tool_api_router() -> Router<BusServerState> {
    Router::new()
        .route("/api/v1/tools", get(list_tools_handler))
        .route("/api/v1/tools/register", post(register_tool_handler))
        .route("/api/v1/tools/{id}", delete(unregister_tool_handler))
        .route(
            "/api/v1/tools/{id}/actions/{action_id}",
            post(invoke_tool_action_handler),
        )
        .route("/api/v1/tools/events", get(tool_ws_events_handler))
        .route(
            "/api/v1/leases/transcription",
            get(list_transcription_leases_handler).post(acquire_transcription_lease_handler),
        )
        .route(
            "/api/v1/leases/transcription/{lease_id}/renew",
            post(renew_transcription_lease_handler),
        )
        .route(
            "/api/v1/leases/transcription/{lease_id}",
            delete(release_transcription_lease_handler),
        )
        .route("/api/v1/context", get(v1_get_context_handler))
        .route("/api/v1/capture", post(v1_capture_handler))
        .route("/api/v1/memory/search", post(v1_search_memory_handler))
        .route("/api/v1/transcripts", get(v1_get_transcripts_handler))
        .route("/api/v1/llm/complete", post(v1_llm_complete_handler))
        .route("/api/v1/input/type", post(v1_type_text_handler))
        .route("/api/v1/cards", post(v1_upsert_card_handler))
        .route(
            "/api/v1/cards/{id}",
            patch(v1_patch_card_handler).delete(v1_delete_card_handler),
        )
}

fn extract_bearer_or_query<'a>(headers: &'a HeaderMap, query_token: Option<&'a str>) -> Option<&'a str> {
    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        if let Some(bearer) = auth
            .strip_prefix("Bearer ")
            .or_else(|| auth.strip_prefix("bearer "))
        {
            let trimmed = bearer.trim();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    query_token.map(str::trim).filter(|s| !s.is_empty())
}

fn authenticate_request(
    headers: &HeaderMap,
    query_token: Option<&str>,
    state: &BusServerState,
) -> std::result::Result<ToolPrincipal, Response> {
    let presented = extract_bearer_or_query(headers, query_token).ok_or_else(|| {
        (StatusCode::UNAUTHORIZED, Json(json!({ "error": "missing bearer token" }))).into_response()
    })?;
    state
        .tool_tokens
        .authenticate(presented, &state.token)
        .ok_or_else(|| {
            (StatusCode::UNAUTHORIZED, Json(json!({ "error": "invalid bearer token" })))
                .into_response()
        })
}

fn require_capability(
    principal: &ToolPrincipal,
    cap: ToolCapability,
) -> std::result::Result<(), Response> {
    if principal.has_capability(cap) {
        Ok(())
    } else {
        Err((
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!("tool `{}` lacks required capability `{cap:?}`", principal.tool_id()),
                "requiredCapability": cap,
            })),
        )
            .into_response())
    }
}

async fn list_tools_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = authenticate_request(&headers, None, &state) {
        return resp;
    }
    Json(json!({ "tools": state.tool_registry.list() })).into_response()
}

async fn register_tool_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    Json(manifest): Json<ToolManifest>,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if !matches!(principal, ToolPrincipal::Master) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "only master token may register external tools" })),
        )
            .into_response();
    }

    match state.tool_registry.register_external(manifest) {
        Ok(tool) => {
            let scoped_token = state
                .tool_tokens
                .issue(tool.manifest.id.clone(), &tool.manifest.capabilities);
            let _ = state.events_tx.send(HudEvent::ToolsUpdated);
            Json(json!({
                "tool": tool,
                "token": scoped_token,
            }))
            .into_response()
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

async fn unregister_tool_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    AxumPath(tool_id): AxumPath<String>,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let allowed = matches!(principal, ToolPrincipal::Master) || principal.tool_id() == tool_id;
    if !allowed {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "cannot unregister another tool" })),
        )
            .into_response();
    }

    let removed = state.tool_registry.unregister_external(&tool_id);
    state.tool_tokens.revoke(&tool_id);
    let (released_leases, transition) = state
        .transcription_leases
        .release_all_for_owner(&tool_id);
    state.tool_bridge.notify_transcription(transition);
    if removed {
        let _ = state.events_tx.send(HudEvent::ToolsUpdated);
    }
    Json(json!({
        "removed": removed,
        "releasedLeases": released_leases,
    }))
    .into_response()
}

async fn invoke_tool_action_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    AxumPath((tool_id, action_id)): AxumPath<(String, String)>,
    Json(payload): Json<ToolActionPayload>,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let allowed = matches!(principal, ToolPrincipal::Master) || principal.tool_id() == tool_id;
    if !allowed {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "cannot invoke actions on another tool" })),
        )
            .into_response();
    }

    if let Some(cb) = &state.tool_bridge.on_invoke_tool {
        if let Err(err) = cb(tool_id.clone(), action_id.clone(), payload.clone()) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": err.to_string() })),
            )
                .into_response();
        }
    } else {
        let _ = state.events_tx.send(HudEvent::ToolActionInvoked {
            tool_id,
            action_id,
            selected_text: payload.selected_text,
            custom_prompt: payload.custom_prompt,
            card_id: payload.card_id,
        });
    }
    Json(json!({ "ok": true })).into_response()
}

async fn list_transcription_leases_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = require_capability(&principal, ToolCapability::TranscriptionLease) {
        return resp;
    }
    let leases = state.transcription_leases.list_active();
    Json(json!({ "leases": leases })).into_response()
}

async fn acquire_transcription_lease_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    Json(req): Json<TranscriptionLeaseRequest>,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = require_capability(&principal, ToolCapability::TranscriptionLease) {
        return resp;
    }
    let (lease, transition) = state
        .transcription_leases
        .acquire(principal.tool_id().to_string(), req);
    state.tool_bridge.notify_transcription(transition);
    Json(json!({
        "lease": lease,
        "micActive": transition.mic_needed,
        "systemAudioActive": transition.system_audio_needed,
    }))
    .into_response()
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RenewLeaseBody {
    #[serde(default)]
    ttl_secs: Option<u64>,
}

async fn renew_transcription_lease_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    AxumPath(lease_id): AxumPath<String>,
    Json(body): Json<RenewLeaseBody>,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = require_capability(&principal, ToolCapability::TranscriptionLease) {
        return resp;
    }
    let owner = match &principal {
        ToolPrincipal::Master => None,
        ToolPrincipal::ScopedTool { tool_id, .. } => Some(tool_id.as_str()),
    };
    match state
        .transcription_leases
        .renew(&lease_id, owner, body.ttl_secs)
    {
        Some(lease) => Json(json!({ "lease": lease })).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "lease not found or not owned by caller" })),
        )
            .into_response(),
    }
}

async fn release_transcription_lease_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    AxumPath(lease_id): AxumPath<String>,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = require_capability(&principal, ToolCapability::TranscriptionLease) {
        return resp;
    }
    let owner = match &principal {
        ToolPrincipal::Master => None,
        ToolPrincipal::ScopedTool { tool_id, .. } => Some(tool_id.as_str()),
    };
    let (released, transition) = state.transcription_leases.release(&lease_id, owner);
    state.tool_bridge.notify_transcription(transition);
    Json(json!({
        "released": released,
        "micActive": transition.mic_needed,
        "systemAudioActive": transition.system_audio_needed,
    }))
    .into_response()
}

async fn v1_get_context_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = require_capability(&principal, ToolCapability::ScreenOcr) {
        return resp;
    }
    let latest = state.store.latest_snapshot().map(strip_snapshot_thumb);
    let transcripts = if principal.has_capability(ToolCapability::TranscriptRead) {
        state.store.recent_transcripts(12)
    } else {
        Vec::new()
    };
    Json(json!({
        "latest": latest,
        "recentTranscripts": transcripts,
    }))
    .into_response()
}

async fn v1_capture_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = require_capability(&principal, ToolCapability::ScreenCapture) {
        return resp;
    }
    let Ok(_permit) = state.capture_lock.clone().acquire_owned().await else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "capture unavailable" })),
        )
            .into_response();
    };
    let cb = state.on_capture.clone();
    match tokio::task::spawn_blocking(move || cb()).await {
        Ok(Ok((snap, _frame))) => Json(json!({
            "snapshot": strip_snapshot_thumb(snap),
        }))
        .into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("capture worker failed: {err}") })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SearchMemoryBody {
    query: String,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    since_minutes: Option<u64>,
    #[serde(default)]
    app_name: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

async fn v1_search_memory_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    Json(body): Json<SearchMemoryBody>,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = require_capability(&principal, ToolCapability::MemorySearch) {
        return resp;
    }
    let q = body.query.trim();
    if q.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "query must not be empty" })),
        )
            .into_response();
    }
    let kind = body.kind.as_deref().filter(|k| *k != "all");
    let since = body.since_minutes.map(|m| m.clamp(1, 1440));
    let limit = body.limit.unwrap_or(10).clamp(1, 50);
    let hits = state
        .store
        .search_memory(q, kind, since, body.app_name.as_deref(), limit);
    Json(json!({ "hits": hits })).into_response()
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TranscriptQuery {
    since_minutes: Option<u64>,
    speaker: Option<String>,
    limit: Option<usize>,
}

async fn v1_get_transcripts_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    Query(q): Query<TranscriptQuery>,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = require_capability(&principal, ToolCapability::TranscriptRead) {
        return resp;
    }
    let since = Some(q.since_minutes.unwrap_or(15).clamp(1, 1440));
    let limit = q.limit.unwrap_or(60).clamp(1, 200);
    let segments = state
        .store
        .get_transcript_window(since, None, None, q.speaker.as_deref(), limit);
    Json(json!({ "segments": segments })).into_response()
}

async fn v1_llm_complete_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    Json(req): Json<ToolLlmRequest>,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = require_capability(&principal, ToolCapability::LlmStream) {
        return resp;
    }
    if req.include_screenshot {
        if let Err(resp) = require_capability(&principal, ToolCapability::ScreenCapture) {
            return resp;
        }
    }
    let Some(cb) = &state.tool_bridge.on_complete_llm else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(json!({ "error": "LLM completion bridge is not attached on this host" })),
        )
            .into_response();
    };
    match cb(req).await {
        Ok(text) => Json(json!({ "text": text })).into_response(),
        Err(err) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TypeTextBody {
    text: String,
}

async fn v1_type_text_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    Json(body): Json<TypeTextBody>,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = require_capability(&principal, ToolCapability::InputType) {
        return resp;
    }
    let Some(cb) = &state.tool_bridge.on_type_text else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(json!({ "error": "type_text bridge is not attached on this host" })),
        )
            .into_response();
    };
    match cb(body.text) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

async fn v1_upsert_card_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    Json(mut card): Json<HudCard>,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = require_capability(&principal, ToolCapability::UiCards) {
        return resp;
    }
    if card.source.trim().is_empty() {
        card.source = format!("tool:{}", principal.tool_id());
    }
    if let Err(msg) = sanitize_and_validate_card(&mut card) {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))).into_response();
    }
    let saved = state.upsert_card(card);
    Json(saved).into_response()
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PatchCardBody {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    subtitle: Option<String>,
    #[serde(default)]
    markdown: Option<String>,
    #[serde(default)]
    status: Option<HudCardStatus>,
    #[serde(default)]
    actions: Option<Vec<HudCardAction>>,
}

async fn v1_patch_card_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(patch): Json<PatchCardBody>,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = require_capability(&principal, ToolCapability::UiCards) {
        return resp;
    }
    let updated = {
        let mut guard = state.cards.write();
        if let Some(card) = guard.iter_mut().find(|c| c.id == id) {
            let mut next = card.clone();
            if let Some(t) = patch.title {
                next.title = t;
            }
            if let Some(sub) = patch.subtitle {
                next.subtitle = Some(sub);
            }
            if let Some(mut md) = patch.markdown {
                truncate_bytes_utf8(&mut md, MAX_CARD_MARKDOWN_BYTES);
                next.markdown = md;
            }
            if let Some(st) = patch.status {
                next.status = st;
            }
            if let Some(actions) = patch.actions {
                next.actions = actions;
            }
            next.updated_at = Utc::now();
            if let Err(msg) = sanitize_and_validate_card(&mut next) {
                return (StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))).into_response();
            }
            *card = next.clone();
            Some(next)
        } else {
            None
        }
    };
    match updated {
        Some(card) => {
            let _ = state
                .events_tx
                .send(HudEvent::CardUpserted(Box::new(card.clone())));
            Json(card).into_response()
        }
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("card not found: {id}") })),
        )
            .into_response(),
    }
}

async fn v1_delete_card_handler(
    State(state): State<BusServerState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = require_capability(&principal, ToolCapability::UiCards) {
        return resp;
    }
    let removed = state.dismiss_card(&id);
    Json(json!({ "removed": removed })).into_response()
}

#[derive(Deserialize)]
struct ToolWsQuery {
    token: Option<String>,
}

async fn tool_ws_events_handler(
    ws: WebSocketUpgrade,
    State(state): State<BusServerState>,
    headers: HeaderMap,
    Query(q): Query<ToolWsQuery>,
) -> Response {
    let principal = match authenticate_request(&headers, q.token.as_deref(), &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Ok(permit) = state.ws_conn_limit.clone().try_acquire_owned() else {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({ "error": "too many websocket connections" })),
        )
            .into_response();
    };
    ws.max_frame_size(MAX_WS_FRAME_BYTES)
        .max_message_size(MAX_WS_MESSAGE_BYTES)
        .on_upgrade(move |socket| handle_tool_ws(socket, state, principal, permit))
}

fn event_allowed_for_principal(ev: &HudEvent, principal: &ToolPrincipal) -> bool {
    match ev {
        HudEvent::VoiceTranscribed(_) | HudEvent::CallTranscriptInterim { .. } => {
            principal.has_capability(ToolCapability::TranscriptRead)
        }
        HudEvent::ContextChanged(_) | HudEvent::FocusedWindowChanged { .. } => {
            principal.has_capability(ToolCapability::ScreenOcr)
        }
        HudEvent::CardUpserted(_)
        | HudEvent::CardTokenDelta { .. }
        | HudEvent::CardDismissed { .. }
        | HudEvent::CardActionClicked { .. } => principal.has_capability(ToolCapability::UiCards),
        HudEvent::ToolActionInvoked { tool_id, .. } => {
            matches!(principal, ToolPrincipal::Master) || principal.tool_id() == tool_id
        }
        HudEvent::ToolsUpdated => true,
        _ => matches!(principal, ToolPrincipal::Master),
    }
}

async fn handle_tool_ws(
    socket: WebSocket,
    state: BusServerState,
    principal: ToolPrincipal,
    _permit: OwnedSemaphorePermit,
) {
    let mut rx = state.events_tx.subscribe();
    let (mut sender, mut receiver) = socket.split();

    let hello = json!({
        "type": "hello",
        "toolId": principal.tool_id(),
    });
    let _ = sender.send(Message::Text(hello.to_string().into())).await;

    let principal_for_send = principal.clone();
    let send_task = tokio::spawn(async move {
        while let Ok(ev) = rx.recv().await {
            if !event_allowed_for_principal(&ev, &principal_for_send) {
                continue;
            }
            if let Ok(text) = serde_json::to_string(&ev) {
                if sender.send(Message::Text(text.into())).await.is_err() {
                    break;
                }
            }
        }
    });

    while let Some(Ok(msg)) = receiver.next().await {
        if matches!(msg, Message::Close(_)) {
            break;
        }
    }

    send_task.abort();

    // Auto-release any transcription leases held by a disconnected scoped tool so
    // crashed external tools never leave mic/system audio running.
    if let ToolPrincipal::ScopedTool { tool_id, .. } = principal {
        let (released, transition) = state
            .transcription_leases
            .release_all_for_owner(&tool_id);
        if released > 0 {
            tracing::info!(
                tool_id,
                released,
                "auto-released transcription leases after tool WS disconnect"
            );
            state.tool_bridge.notify_transcription(transition);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::start_local_server;
    use context_engine::ContextStore;
    use hud_sdk::{ToolRuntime, UiSlot};
    use parking_lot::RwLock;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::broadcast;
    use uuid::Uuid;

    #[tokio::test]
    async fn scoped_tool_token_enforces_capabilities_and_manages_transcription_leases() {
        let tmp_db = std::env::temp_dir().join(format!("hud-bus-tool-{}.db", Uuid::new_v4()));
        let store = Arc::new(ContextStore::new(16, 32, tmp_db.clone()));
        let cards = Arc::new(RwLock::new(Vec::new()));
        let (tx, _rx) = broadcast::channel(32);

        let sys_audio_flag = Arc::new(AtomicBool::new(false));
        let flag_clone = sys_audio_flag.clone();
        let bridge = Arc::new(ToolBusBridge {
            on_transcription_transition: Some(Arc::new(move |tr| {
                flag_clone.store(tr.system_audio_needed, Ordering::SeqCst);
                Ok(())
            })),
            ..Default::default()
        });

        let master = "master-token-999999";
        let state = BusServerState::new(master.into(), store, cards, tx, None)
            .with_tool_bridge(bridge);
        let (bound, handle) = start_local_server(0, state).await.unwrap();
        let base = format!("http://{bound}");
        let client = reqwest::Client::new();

        // 1. Register an external tool with ONLY TranscriptionLease + UiCards (no ScreenCapture!)
        let manifest = ToolManifest {
            schema_version: 1,
            id: "ext.meeting-helper".into(),
            name: "Meeting Helper".into(),
            version: "1.0.0".into(),
            description: "Watches call transcripts".into(),
            capabilities: vec![ToolCapability::TranscriptionLease, ToolCapability::UiCards],
            slots: vec![UiSlot::TranscriptAction {
                id: "summarize".into(),
                label: "Summarize".into(),
                icon: None,
                hint: None,
            }],
            runtime: ToolRuntime::External,
            declarative: None,
        };
        let reg_resp = client
            .post(format!("{base}/api/v1/tools/register"))
            .bearer_auth(master)
            .json(&manifest)
            .send()
            .await
            .unwrap();
        assert_eq!(reg_resp.status(), reqwest::StatusCode::OK);
        let reg_json: serde_json::Value = reg_resp.json().await.unwrap();
        let scoped_token = reg_json["token"].as_str().unwrap().to_string();

        // 2. Scoped tool CANNOT call /api/v1/capture (missing ScreenCapture -> 403)
        let cap_resp = client
            .post(format!("{base}/api/v1/capture"))
            .bearer_auth(&scoped_token)
            .send()
            .await
            .unwrap();
        assert_eq!(cap_resp.status(), reqwest::StatusCode::FORBIDDEN);

        // 3. Scoped tool CAN acquire a live transcription lease -> flips host callback ON
        let lease_resp = client
            .post(format!("{base}/api/v1/leases/transcription"))
            .bearer_auth(&scoped_token)
            .json(&json!({ "sources": "systemAudio", "diarize": true, "ttlSecs": 60 }))
            .send()
            .await
            .unwrap();
        assert_eq!(lease_resp.status(), reqwest::StatusCode::OK);
        assert!(sys_audio_flag.load(Ordering::SeqCst));
        let lease_json: serde_json::Value = lease_resp.json().await.unwrap();
        let lease_id = lease_json["lease"]["leaseId"].as_str().unwrap().to_string();

        // 4. Releasing the lease flips host callback OFF
        let rel_resp = client
            .delete(format!("{base}/api/v1/leases/transcription/{lease_id}"))
            .bearer_auth(&scoped_token)
            .send()
            .await
            .unwrap();
        assert_eq!(rel_resp.status(), reqwest::StatusCode::OK);
        assert!(!sys_audio_flag.load(Ordering::SeqCst));

        handle.abort();
        let _ = std::fs::remove_file(&tmp_db);
    }
}
