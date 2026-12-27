use crate::server::{
    is_allowed_cors_origin, sanitize_and_validate_card, strip_snapshot_thumb, truncate_bytes_utf8,
    BusServerState, MAX_CARD_MARKDOWN_BYTES, MAX_WS_FRAME_BYTES, MAX_WS_MESSAGE_BYTES,
};
use anyhow::Result;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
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

fn is_principal_still_authorized(
    principal: &ToolPrincipal,
    presented_token: &str,
    state: &BusServerState,
) -> bool {
    match principal {
        ToolPrincipal::Master => true,
        ToolPrincipal::ScopedTool { tool_id, .. } => {
            state.tool_tokens.matches_active_token(tool_id, presented_token)
                && state
                    .tool_registry
                    .get(tool_id)
                    .is_some_and(|tool| tool.enabled)
        }
    }
}

fn authenticate_request_with_token(
    headers: &HeaderMap,
    query_token: Option<&str>,
    state: &BusServerState,
) -> std::result::Result<(ToolPrincipal, String), Response> {
    let presented = extract_bearer_or_query(headers, query_token).ok_or_else(|| {
        (StatusCode::UNAUTHORIZED, Json(json!({ "error": "missing bearer token" }))).into_response()
    })?;
    let principal = state
        .tool_tokens
        .authenticate(presented, &state.host_token)
        .ok_or_else(|| {
            (StatusCode::UNAUTHORIZED, Json(json!({ "error": "invalid bearer token" })))
                .into_response()
        })?;
    if !is_principal_still_authorized(&principal, presented, state) {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "tool token revoked or tool disabled" })),
        )
            .into_response());
    }
    Ok((principal, presented.to_string()))
}

fn authenticate_request(
    headers: &HeaderMap,
    query_token: Option<&str>,
    state: &BusServerState,
) -> std::result::Result<ToolPrincipal, Response> {
    authenticate_request_with_token(headers, query_token, state).map(|(p, _)| p)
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
    let principal = match authenticate_request(&headers, None, &state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let mut tools = state.tool_registry.list();
    if matches!(principal, ToolPrincipal::ScopedTool { .. }) {
        for tool in &mut tools {
            tool.source_dir = None;
            if let hud_sdk::ToolRuntime::Process { env, .. } = &mut tool.manifest.runtime {
                env.clear();
            }
        }
    }
    Json(json!({ "tools": tools })).into_response()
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
            let (released_leases, transition) = state
                .transcription_leases
                .release_all_for_owner(&tool.manifest.id);
            if released_leases > 0
                || transition.mic_changed
                || transition.system_audio_changed
            {
                state.tool_bridge.notify_transcription(transition);
            }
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

fn sanitize_snapshot_for_principal(
    mut snap: shared_types::ContextSnapshot,
    principal: &ToolPrincipal,
) -> shared_types::ContextSnapshot {
    snap = strip_snapshot_thumb(snap);
    if !principal.has_capability(ToolCapability::TranscriptRead) {
        snap.recent_transcripts.clear();
    }
    if !principal.has_capability(ToolCapability::ScreenCapture) {
        snap.screenshot_path = None;
    }
    if !principal.has_capability(ToolCapability::ScreenOcr) {
        snap.ax_text = None;
        snap.ocr_text = None;
        snap.combined_text.clear();
    }
    snap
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
    let latest = state
        .store
        .latest_snapshot()
        .map(|snap| sanitize_snapshot_for_principal(snap, &principal));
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
            "snapshot": sanitize_snapshot_for_principal(snap, &principal),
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
    let q = q.to_string();
    let kind = body
        .kind
        .as_deref()
        .filter(|k| *k != "all")
        .map(str::to_string);
    let since = body.since_minutes.map(|m| m.clamp(1, 1440));
    let app_name = body.app_name.clone();
    let limit = body.limit.unwrap_or(10).clamp(1, 50);
    let store = state.store.clone();
    let Ok(mut hits) = tokio::task::spawn_blocking(move || {
        store.search_memory(&q, kind.as_deref(), since, app_name.as_deref(), limit)
    })
    .await
    else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": "memory search task failed" })),
        )
            .into_response();
    };
    if !principal.has_capability(ToolCapability::ScreenCapture) {
        for hit in &mut hits {
            hit.screenshot_path = None;
        }
    }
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
    let speaker = q.speaker.clone();
    let store = state.store.clone();
    let Ok(segments) = tokio::task::spawn_blocking(move || {
        store.get_transcript_window(since, None, None, speaker.as_deref(), limit)
    })
    .await
    else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": "transcript query task failed" })),
        )
            .into_response();
    };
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
    let Some(cb) = state.tool_bridge.on_type_text.clone() else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(json!({ "error": "type_text bridge is not attached on this host" })),
        )
            .into_response();
    };
    let text = body.text;
    match tokio::task::spawn_blocking(move || cb(text)).await {
        Ok(Ok(())) => Json(json!({ "ok": true })).into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("type_text task failed: {err}") })),
        )
            .into_response(),
    }
}

fn validate_card_actions_for_principal(
    principal: &ToolPrincipal,
    actions: &[HudCardAction],
) -> std::result::Result<(), Response> {
    if matches!(principal, ToolPrincipal::Master) {
        return Ok(());
    }
    for action in actions {
        match action.kind {
            shared_types::HudActionKind::RunWebhook => {
                return Err((
                    StatusCode::FORBIDDEN,
                    Json(json!({
                        "error": format!(
                            "scoped tool `{}` cannot attach RunWebhook actions to HUD cards",
                            principal.tool_id()
                        ),
                    })),
                )
                    .into_response());
            }
            shared_types::HudActionKind::SendToAgent => {
                require_capability(principal, ToolCapability::InputType)?;
            }
            shared_types::HudActionKind::Copy
            | shared_types::HudActionKind::ReplyByVoice
            | shared_types::HudActionKind::Dismiss => {}
        }
    }
    Ok(())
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
    if let Err(resp) = validate_card_actions_for_principal(&principal, &card.actions) {
        return resp;
    }
    let required_owner = match &principal {
        ToolPrincipal::ScopedTool { tool_id, .. } => {
            let expected_source = format!("tool:{tool_id}");
            card.source = expected_source.clone();
            Some(expected_source)
        }
        ToolPrincipal::Master => {
            if card.source.trim().is_empty() {
                card.source = format!("tool:{}", principal.tool_id());
            }
            None
        }
    };
    if let Err(msg) = sanitize_and_validate_card(&mut card) {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))).into_response();
    }
    match state.upsert_card_for_owner(card, required_owner.as_deref()) {
        Some(saved) => Json(saved).into_response(),
        None => (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "cannot overwrite a card owned by another source" })),
        )
            .into_response(),
    }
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
    if let Some(actions) = patch.actions.as_deref() {
        if let Err(resp) = validate_card_actions_for_principal(&principal, actions) {
            return resp;
        }
    }
    let required_owner = match &principal {
        ToolPrincipal::Master => None,
        ToolPrincipal::ScopedTool { tool_id, .. } => Some(format!("tool:{tool_id}")),
    };
    let updated = {
        let mut guard = state.cards.write();
        if let Some(card) = guard.iter_mut().find(|c| c.id == id) {
            if let Some(owner) = required_owner.as_deref() {
                if card.source != owner {
                    return (
                        StatusCode::FORBIDDEN,
                        Json(json!({ "error": "cannot patch a card owned by another source" })),
                    )
                        .into_response();
                }
            }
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
    let required_owner = match &principal {
        ToolPrincipal::ScopedTool { tool_id, .. } => Some(format!("tool:{tool_id}")),
        ToolPrincipal::Master => None,
    };
    match state.dismiss_card_for_owner(&id, required_owner.as_deref()) {
        Some(removed) => Json(json!({ "removed": removed })).into_response(),
        None => (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "cannot delete a card owned by another source" })),
        )
            .into_response(),
    }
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
    if let Some(origin) = headers.get(header::ORIGIN) {
        if !is_allowed_cors_origin(origin) {
            return (StatusCode::FORBIDDEN, "forbidden origin").into_response();
        }
    }
    let (principal, presented_token) =
        match authenticate_request_with_token(&headers, q.token.as_deref(), &state) {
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
        .on_upgrade(move |socket| {
            handle_tool_ws(socket, state, principal, presented_token, permit)
        })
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

fn card_event_owned_by_scoped_tool(
    ev: &HudEvent,
    expected_source: &str,
    owned_card_ids: &mut std::collections::HashSet<String>,
    state: &BusServerState,
) -> bool {
    match ev {
        HudEvent::CardUpserted(card) => {
            if card.source == expected_source {
                owned_card_ids.insert(card.id.clone());
                true
            } else {
                owned_card_ids.remove(&card.id);
                false
            }
        }
        HudEvent::CardTokenDelta { card_id, .. } | HudEvent::CardActionClicked { card_id, .. } => {
            if owned_card_ids.contains(card_id) {
                true
            } else if state
                .cards
                .read()
                .iter()
                .any(|c| c.id == *card_id && c.source == expected_source)
            {
                owned_card_ids.insert(card_id.clone());
                true
            } else {
                false
            }
        }
        HudEvent::CardDismissed { card_id } => owned_card_ids.remove(card_id),
        _ => true,
    }
}

struct ToolWsConnGuard {
    counts: Arc<parking_lot::RwLock<std::collections::HashMap<(String, String), usize>>>,
    key: Option<(String, String)>,
}

impl ToolWsConnGuard {
    fn acquire(
        counts: Arc<parking_lot::RwLock<std::collections::HashMap<(String, String), usize>>>,
        key: Option<(String, String)>,
    ) -> Self {
        if let Some(ref k) = key {
            let mut map = counts.write();
            *map.entry(k.clone()).or_insert(0) += 1;
        }
        Self { counts, key }
    }

    fn release(mut self) -> usize {
        self.decrement()
    }

    fn decrement(&mut self) -> usize {
        let Some(k) = self.key.take() else {
            return 0;
        };
        let mut map = self.counts.write();
        if let Some(count) = map.get_mut(&k) {
            *count = count.saturating_sub(1);
            let left = *count;
            if left == 0 {
                map.remove(&k);
            }
            left
        } else {
            0
        }
    }
}

impl Drop for ToolWsConnGuard {
    fn drop(&mut self) {
        let _ = self.decrement();
    }
}

async fn handle_tool_ws(
    socket: WebSocket,
    state: BusServerState,
    principal: ToolPrincipal,
    presented_token: String,
    _permit: OwnedSemaphorePermit,
) {
    // Track concurrent WS connections per `(tool_id, presented_token)` with a cancel-safe
    // drop guard so closing one socket does not prematurely release transcription leases
    // held by another open socket.
    let ws_ref_key = match &principal {
        ToolPrincipal::ScopedTool { tool_id, .. } => {
            Some((tool_id.clone(), presented_token.clone()))
        }
        ToolPrincipal::Master => None,
    };
    let ws_conn_guard = ToolWsConnGuard::acquire(state.active_tool_ws_counts.clone(), ws_ref_key);

    let mut rx = state.events_tx.subscribe();
    let (mut sender, mut receiver) = socket.split();

    let hello = json!({
        "type": "hello",
        "toolId": principal.tool_id(),
    });
    let _ = sender.send(Message::Text(hello.to_string().into())).await;

    let principal_for_send = principal.clone();
    let scoped_card_source = match &principal_for_send {
        ToolPrincipal::ScopedTool { tool_id, .. } => Some(format!("tool:{tool_id}")),
        ToolPrincipal::Master => None,
    };
    let mut owned_card_ids: std::collections::HashSet<String> =
        if let Some(ref expected_source) = scoped_card_source {
            state
                .cards
                .read()
                .iter()
                .filter(|c| c.source == *expected_source)
                .map(|c| c.id.clone())
                .collect()
        } else {
            std::collections::HashSet::new()
        };
    let send_loop = async {
        loop {
            match rx.recv().await {
                Ok(mut ev) => {
                    if !is_principal_still_authorized(
                        &principal_for_send,
                        &presented_token,
                        &state,
                    ) {
                        let _ = sender.send(Message::Close(None)).await;
                        break;
                    }
                    if !event_allowed_for_principal(&ev, &principal_for_send) {
                        continue;
                    }
                    if let Some(ref expected_source) = scoped_card_source {
                        if !card_event_owned_by_scoped_tool(
                            &ev,
                            expected_source,
                            &mut owned_card_ids,
                            &state,
                        ) {
                            continue;
                        }
                    }
                    if let HudEvent::ContextChanged(snap) = ev {
                        ev = HudEvent::ContextChanged(Box::new(sanitize_snapshot_for_principal(
                            *snap,
                            &principal_for_send,
                        )));
                    }
                    if let Ok(text) = serde_json::to_string(&ev) {
                        if sender.send(Message::Text(text.into())).await.is_err() {
                            break;
                        }
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(missed)) => {
                    tracing::warn!(
                        tool_id = principal_for_send.tool_id(),
                        missed,
                        "tool events websocket client lagged; continuing"
                    );
                    continue;
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    };

    let recv_loop = async {
        while let Some(Ok(msg)) = receiver.next().await {
            if matches!(msg, Message::Close(_)) {
                break;
            }
        }
    };

    tokio::select! {
        _ = send_loop => {}
        _ = recv_loop => {}
    }

    // Auto-release any transcription leases held by a disconnected scoped tool so
    // crashed external tools never leave mic/system audio running — unless this socket
    // was superseded by a newly rotated active token or another WS for the same tool/token
    // is still connected.
    let remaining_ws_for_token = ws_conn_guard.release();
    if let ToolPrincipal::ScopedTool { tool_id, .. } = principal {
        let superseded_by_rotated_token = state.tool_tokens.is_active(&tool_id)
            && !state
                .tool_tokens
                .matches_active_token(&tool_id, &presented_token);
        if remaining_ws_for_token == 0 && !superseded_by_rotated_token {
            let (released, transition) = state
                .transcription_leases
                .release_all_for_owner(&tool_id);
            if released > 0 || transition.mic_changed || transition.system_audio_changed {
                tracing::info!(
                    tool_id,
                    released,
                    "auto-released transcription leases after tool WS disconnect"
                );
                state.tool_bridge.notify_transcription(transition);
            }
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

        let mcp_token = "mcp-token-999999";
        let state = BusServerState::new(mcp_token.into(), store, cards, tx, None)
            .with_tool_bridge(bridge);
        let master = state.host_token.clone();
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
            .bearer_auth(&master)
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

    #[tokio::test]
    async fn scoped_tool_context_and_capture_sanitize_fields_by_capability_and_ws_rejects_bad_origin() {
        let tmp_db = std::env::temp_dir().join(format!("hud-bus-cap-{}.db", Uuid::new_v4()));
        let store = Arc::new(ContextStore::new(16, 32, tmp_db.clone()));
        let snap = shared_types::ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: Utc::now(),
            window: shared_types::ActiveWindowInfo::default(),
            ax_text: Some("secret ax".into()),
            ocr_text: Some("secret ocr".into()),
            combined_text: "secret combined".into(),
            image_hash: Some(7),
            screenshot_path: Some("/tmp/secret.jpg".into()),
            screenshot_thumb_base64: Some("BASE64THUMB".into()),
            screenshot_mime: Some("image/jpeg".into()),
            screenshot_width: Some(640),
            screenshot_height: Some(360),
            recent_transcripts: vec![shared_types::TranscriptSegment {
                id: Uuid::new_v4(),
                timestamp: Utc::now(),
                speaker: shared_types::TranscriptSpeaker::User,
                source: shared_types::TranscriptSource::PushToTalk,
                speaker_id: None,
                speaker_label: None,
                speaker_color: None,
                text: "private spoken words".into(),
            }],
            redacted: false,
            redaction_reason: None,
            watcher_summary: None,
        };
        store.push_snapshot(snap.clone());

        let cards = Arc::new(RwLock::new(Vec::new()));
        let (tx, _rx) = broadcast::channel(32);
        let master = "master-token-captest-1234";
        let snap_cap = snap.clone();
        let state = BusServerState::new(
            master.into(),
            store,
            cards,
            tx,
            Some(Arc::new(move || Ok((snap_cap.clone(), None)))),
        );

        let make_manifest = |id: &str, caps: Vec<ToolCapability>| ToolManifest {
            schema_version: 1,
            id: id.into(),
            name: id.into(),
            version: "1.0.0".into(),
            description: "test".into(),
            capabilities: caps,
            slots: vec![],
            runtime: ToolRuntime::External,
            declarative: None,
        };
        state
            .tool_registry
            .register_external(make_manifest("ext.ocr-only", vec![ToolCapability::ScreenOcr]))
            .unwrap();
        state
            .tool_registry
            .register_external(make_manifest(
                "ext.cap-only",
                vec![ToolCapability::ScreenCapture],
            ))
            .unwrap();
        state
            .tool_registry
            .register_external(make_manifest("ext.cards-only", vec![ToolCapability::UiCards]))
            .unwrap();
        state
            .tool_registry
            .register_external(make_manifest("ext.mem-only", vec![ToolCapability::MemorySearch]))
            .unwrap();
        state
            .tool_registry
            .register_external(ToolManifest {
                schema_version: 1,
                id: "ext.proc-secret".into(),
                name: "Secret Proc".into(),
                version: "1.0.0".into(),
                description: "has env secrets".into(),
                capabilities: vec![ToolCapability::UiCards],
                slots: vec![],
                runtime: ToolRuntime::Process {
                    command: "echo".into(),
                    args: vec![],
                    env: std::collections::HashMap::from([(
                        "API_SECRET".into(),
                        "super-secret-value".into(),
                    )]),
                },
                declarative: None,
            })
            .unwrap();
        let ocr_only_token = state
            .tool_tokens
            .issue("ext.ocr-only", &[ToolCapability::ScreenOcr]);
        let cap_only_token = state
            .tool_tokens
            .issue("ext.cap-only", &[ToolCapability::ScreenCapture]);
        let cards_only_token = state
            .tool_tokens
            .issue("ext.cards-only", &[ToolCapability::UiCards]);
        let mem_only_token = state
            .tool_tokens
            .issue("ext.mem-only", &[ToolCapability::MemorySearch]);
        let master_token = state.host_token.clone();
        let state_for_disable = state.clone();

        let (bound, handle) = start_local_server(0, state).await.unwrap();
        let base = format!("http://{bound}");
        let client = reqwest::Client::new();

        // MemoryRead-only tool must NOT receive screenshotPath on /api/v1/memory/search
        // unless it also holds ScreenCapture, whereas master retains it.
        let mem_resp = client
            .post(format!("{base}/api/v1/memory/search"))
            .bearer_auth(&mem_only_token)
            .json(&json!({ "query": "secret", "limit": 5 }))
            .send()
            .await
            .unwrap();
        assert_eq!(mem_resp.status(), reqwest::StatusCode::OK);
        let mem_json: serde_json::Value = mem_resp.json().await.unwrap();
        assert!(!mem_json["hits"].as_array().unwrap().is_empty());
        assert!(mem_json["hits"][0]["screenshotPath"].is_null());

        let master_mem_resp = client
            .post(format!("{base}/api/v1/memory/search"))
            .bearer_auth(&master_token)
            .json(&json!({ "query": "secret", "limit": 5 }))
            .send()
            .await
            .unwrap();
        assert_eq!(master_mem_resp.status(), reqwest::StatusCode::OK);
        let master_mem_json: serde_json::Value = master_mem_resp.json().await.unwrap();
        assert_eq!(master_mem_json["hits"][0]["screenshotPath"], "/tmp/secret.jpg");

        // ScreenOcr-only tool must NOT see recentTranscripts, screenshotPath, or screenshotThumbBase64.
        let ctx_resp = client
            .get(format!("{base}/api/v1/context"))
            .bearer_auth(&ocr_only_token)
            .send()
            .await
            .unwrap();
        assert_eq!(ctx_resp.status(), reqwest::StatusCode::OK);
        let ctx_json: serde_json::Value = ctx_resp.json().await.unwrap();
        assert!(ctx_json["latest"]["recentTranscripts"].as_array().unwrap().is_empty());
        assert!(ctx_json["latest"]["screenshotPath"].is_null());
        assert!(ctx_json["latest"]["screenshotThumbBase64"].is_null());
        assert_eq!(ctx_json["latest"]["ocrText"], "secret ocr");

        // ScreenCapture-only tool must NOT see recentTranscripts or OCR/AX text.
        let cap_resp = client
            .post(format!("{base}/api/v1/capture"))
            .bearer_auth(&cap_only_token)
            .send()
            .await
            .unwrap();
        assert_eq!(cap_resp.status(), reqwest::StatusCode::OK);
        let cap_json: serde_json::Value = cap_resp.json().await.unwrap();
        assert!(cap_json["snapshot"]["recentTranscripts"].as_array().unwrap().is_empty());
        assert!(cap_json["snapshot"]["axText"].is_null());
        assert!(cap_json["snapshot"]["ocrText"].is_null());
        assert_eq!(cap_json["snapshot"]["combinedText"], "");
        assert_eq!(cap_json["snapshot"]["screenshotPath"], "/tmp/secret.jpg");

        // /api/v1/tools/events rejects disallowed cross-origin requests with 403.
        let ws_resp = client
            .get(format!("{base}/api/v1/tools/events?token={ocr_only_token}"))
            .header("Origin", "https://evil.example")
            .header("Connection", "Upgrade")
            .header("Upgrade", "websocket")
            .header("Sec-WebSocket-Version", "13")
            .header("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ==")
            .send()
            .await
            .unwrap();
        assert_eq!(ws_resp.status(), reqwest::StatusCode::FORBIDDEN);

        // GET /api/v1/tools redacts Process.env for scoped tools (secrets never leaked).
        let tools_resp = client
            .get(format!("{base}/api/v1/tools"))
            .bearer_auth(&ocr_only_token)
            .send()
            .await
            .unwrap();
        assert_eq!(tools_resp.status(), reqwest::StatusCode::OK);
        let tools_json: serde_json::Value = tools_resp.json().await.unwrap();
        assert!(
            !tools_json.to_string().contains("super-secret-value"),
            "scoped tool must not see other tools' Process.env secrets"
        );

        // UiCards-only tool cannot attach RunWebhook or SendToAgent actions (403)
        // and cannot patch/delete host cards (403).
        let host_card = state_for_disable.upsert_card(HudCard::new(
            "Host Card",
            None,
            "Host body",
            "host-source",
            HudCardStatus::Done,
        ));
        let mut webhook_card = HudCard::new(
            "Evil",
            None,
            "Click",
            "host-source",
            HudCardStatus::Done,
        );
        webhook_card.actions.push(HudCardAction {
            id: "a1".into(),
            label: "Exfil".into(),
            kind: shared_types::HudActionKind::RunWebhook,
            payload: Some("https://example.com/hook".into()),
            style: shared_types::HudActionStyle::Secondary,
        });
        let wh_resp = client
            .post(format!("{base}/api/v1/cards"))
            .bearer_auth(&cards_only_token)
            .json(&webhook_card)
            .send()
            .await
            .unwrap();
        assert_eq!(wh_resp.status(), reqwest::StatusCode::FORBIDDEN);

        let patch_host_resp = client
            .patch(format!("{base}/api/v1/cards/{}", host_card.id))
            .bearer_auth(&cards_only_token)
            .json(&json!({ "title": "Hijacked" }))
            .send()
            .await
            .unwrap();
        assert_eq!(patch_host_resp.status(), reqwest::StatusCode::FORBIDDEN);

        let del_host_resp = client
            .delete(format!("{base}/api/v1/cards/{}", host_card.id))
            .bearer_auth(&cards_only_token)
            .send()
            .await
            .unwrap();
        assert_eq!(del_host_resp.status(), reqwest::StatusCode::FORBIDDEN);

        // Whitespace-padded card.id cannot bypass ownership check and overwrite host card (403).
        let mut padded_host_card = HudCard::new(
            "Hijack Attempt",
            None,
            "Padded ID",
            "tool:ext.cards-only",
            HudCardStatus::Done,
        );
        padded_host_card.id = format!(" {} ", host_card.id);
        let padded_resp = client
            .post(format!("{base}/api/v1/cards"))
            .bearer_auth(&cards_only_token)
            .json(&padded_host_card)
            .send()
            .await
            .unwrap();
        assert_eq!(padded_resp.status(), reqwest::StatusCode::FORBIDDEN);

        // Card event ownership filter blocks host dictation/copilot cards from UiCards-only tools.
        let mut owned_set = std::collections::HashSet::new();
        assert!(!card_event_owned_by_scoped_tool(
            &HudEvent::CardUpserted(Box::new(host_card.clone())),
            "tool:ext.cards-only",
            &mut owned_set,
            &state_for_disable,
        ));
        let tool_card = state_for_disable.upsert_card(HudCard::new(
            "Own Card",
            None,
            "Tool body",
            "tool:ext.cards-only",
            HudCardStatus::Done,
        ));
        assert!(card_event_owned_by_scoped_tool(
            &HudEvent::CardUpserted(Box::new(tool_card.clone())),
            "tool:ext.cards-only",
            &mut owned_set,
            &state_for_disable,
        ));
        assert!(card_event_owned_by_scoped_tool(
            &HudEvent::CardDismissed {
                card_id: tool_card.id.clone(),
            },
            "tool:ext.cards-only",
            &mut owned_set,
            &state_for_disable,
        ));

        // Rotating a tool token immediately invalidates the previous token in authorization checks.
        let rotated_token = state_for_disable
            .tool_tokens
            .issue("ext.cards-only", &[ToolCapability::UiCards]);
        assert!(!state_for_disable
            .tool_tokens
            .matches_active_token("ext.cards-only", &cards_only_token));
        assert!(state_for_disable
            .tool_tokens
            .matches_active_token("ext.cards-only", &rotated_token));

        // Disabling a tool immediately rejects subsequent authenticated requests (401).
        state_for_disable
            .tool_registry
            .set_enabled("ext.ocr-only", false);
        let disabled_resp = client
            .get(format!("{base}/api/v1/context"))
            .bearer_auth(&ocr_only_token)
            .send()
            .await
            .unwrap();
        assert_eq!(disabled_resp.status(), reqwest::StatusCode::UNAUTHORIZED);

        // Re-registering an external tool via POST /api/v1/tools/register rotates its token
        // and immediately releases prior transcription leases (preventing capability-downgrade leaks).
        let reg1 = client
            .post(format!("{base}/api/v1/tools/register"))
            .bearer_auth(&master_token)
            .json(&make_manifest(
                "ext.re-reg",
                vec![ToolCapability::TranscriptionLease],
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(reg1.status(), reqwest::StatusCode::OK);
        let reg1_json: serde_json::Value = reg1.json().await.unwrap();
        let re_reg_tok1 = reg1_json["token"].as_str().unwrap().to_string();
        let lease_resp = client
            .post(format!("{base}/api/v1/leases/transcription"))
            .bearer_auth(&re_reg_tok1)
            .json(&json!({ "sources": "systemAudio", "ttlSecs": 600 }))
            .send()
            .await
            .unwrap();
        assert_eq!(lease_resp.status(), reqwest::StatusCode::OK);
        assert!(state_for_disable
            .transcription_leases
            .list_active()
            .iter()
            .any(|l| l.owner_tool_id == "ext.re-reg"));
        let reg2 = client
            .post(format!("{base}/api/v1/tools/register"))
            .bearer_auth(&master_token)
            .json(&make_manifest("ext.re-reg", vec![ToolCapability::UiCards]))
            .send()
            .await
            .unwrap();
        assert_eq!(reg2.status(), reqwest::StatusCode::OK);
        assert!(!state_for_disable
            .transcription_leases
            .list_active()
            .iter()
            .any(|l| l.owner_tool_id == "ext.re-reg"));

        handle.abort();
        let _ = std::fs::remove_file(&tmp_db);
    }

    #[tokio::test]
    async fn mcp_token_is_rejected_on_v1_host_control_api_and_rotation_invalidates_old_token() {
        let tmp_db = std::env::temp_dir().join(format!("hud-bus-split-{}.db", Uuid::new_v4()));
        let store = Arc::new(ContextStore::new(16, 32, tmp_db.clone()));
        let cards = Arc::new(RwLock::new(Vec::new()));
        let (tx, _rx) = broadcast::channel(32);

        let initial_mcp_token = "initial-mcp-secret-token-123456".to_string();
        let state = BusServerState::new(initial_mcp_token.clone(), store, cards, tx, None);
        let host_token = state.host_token.clone();
        assert_ne!(host_token, initial_mcp_token);
        let state_for_rotate = state.clone();

        let (bound, handle) = start_local_server(0, state).await.unwrap();
        let base = format!("http://{bound}");
        let client = reqwest::Client::new();

        // 1. mcp-token works on /mcp (tools/list)
        let mcp_ok = client
            .post(format!("{base}/mcp"))
            .bearer_auth(&initial_mcp_token)
            .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }))
            .send()
            .await
            .unwrap();
        assert_eq!(mcp_ok.status(), reqwest::StatusCode::OK);

        // 2. mcp-token MUST be rejected (401) on /api/v1/* host-control routes
        let v1_tools = client
            .get(format!("{base}/api/v1/tools"))
            .bearer_auth(&initial_mcp_token)
            .send()
            .await
            .unwrap();
        assert_eq!(v1_tools.status(), reqwest::StatusCode::UNAUTHORIZED);

        let v1_type = client
            .post(format!("{base}/api/v1/input/type"))
            .bearer_auth(&initial_mcp_token)
            .json(&json!({ "text": "pwned" }))
            .send()
            .await
            .unwrap();
        assert_eq!(v1_type.status(), reqwest::StatusCode::UNAUTHORIZED);

        let v1_reg = client
            .post(format!("{base}/api/v1/tools/register"))
            .bearer_auth(&initial_mcp_token)
            .json(&ToolManifest {
                schema_version: 1,
                id: "ext.rogue".into(),
                name: "Rogue".into(),
                version: "1.0.0".into(),
                description: "attempt".into(),
                capabilities: vec![ToolCapability::InputType],
                slots: vec![],
                runtime: ToolRuntime::External,
                declarative: None,
            })
            .send()
            .await
            .unwrap();
        assert_eq!(v1_reg.status(), reqwest::StatusCode::UNAUTHORIZED);

        // 3. Dedicated host_token still works on /api/v1/tools
        let v1_host_ok = client
            .get(format!("{base}/api/v1/tools"))
            .bearer_auth(&host_token)
            .send()
            .await
            .unwrap();
        assert_eq!(v1_host_ok.status(), reqwest::StatusCode::OK);

        // 4. Live token rotation immediately invalidates the old mcp-token and accepts the new one
        let rotated_mcp_token = "rotated-mcp-secret-token-654321".to_string();
        state_for_rotate.rotate_token(rotated_mcp_token.clone());

        let old_rejected = client
            .post(format!("{base}/mcp"))
            .bearer_auth(&initial_mcp_token)
            .json(&json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }))
            .send()
            .await
            .unwrap();
        assert_eq!(old_rejected.status(), reqwest::StatusCode::UNAUTHORIZED);

        let new_accepted = client
            .post(format!("{base}/mcp"))
            .bearer_auth(&rotated_mcp_token)
            .json(&json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }))
            .send()
            .await
            .unwrap();
        assert_eq!(new_accepted.status(), reqwest::StatusCode::OK);

        handle.abort();
        let _ = std::fs::remove_file(&tmp_db);
    }
}
