use std::net::SocketAddr;
use std::sync::Arc;

use agent_bus::{stream_completion, VisionMessage};
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::Router;
use shared_types::{ModelConfig, ProviderKind};
use tokio::sync::Mutex;

// ---------------------------------------------------------------------------
// Mock-HTTP SSE / NDJSON streaming tests for all 4 LLM providers
// (The standalone `bugle-mcp` stdio binary E2E tests live in `crates/bugle-mcp/tests/mcp_stdio_e2e.rs`.)
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct CapturedRequest {
    auth_header: Option<String>,
    anthropic_key: Option<String>,
    gemini_key: Option<String>,
    uri: String,
}

#[derive(Clone)]
struct MockProviderState {
    mode: Arc<Mutex<String>>,
    last_req: Arc<Mutex<CapturedRequest>>,
}

async fn spawn_mock_provider_server(
    router: Router,
) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (addr, handle)
}

fn chunked_body(chunks: Vec<Vec<u8>>) -> Body {
    let stream = futures_util::stream::iter(
        chunks
            .into_iter()
            .map(Ok::<Vec<u8>, std::io::Error>),
    );
    Body::from_stream(stream)
}

fn split_bytes_in_half(s: &str) -> (Vec<u8>, Vec<u8>) {
    let bytes = s.as_bytes();
    // Deliberately split inside a multi-byte UTF-8 sequence when present (e.g. 🚀 = 4 bytes)
    let split_at = bytes
        .windows(4)
        .position(|w| w == "🚀".as_bytes())
        .map(|idx| idx + 2)
        .unwrap_or(bytes.len() / 2);
    (bytes[..split_at].to_vec(), bytes[split_at..].to_vec())
}

fn sample_msg() -> VisionMessage {
    VisionMessage {
        system_prompt: "Be concise".to_string(),
        user_text: "Hello provider".to_string(),
        image_base64: None,
        image_mime: "image/png".to_string(),
    }
}

fn model_cfg(provider: ProviderKind, model: &str, base_url: String) -> ModelConfig {
    ModelConfig {
        provider,
        model: model.to_string(),
        base_url: Some(base_url),
        temperature: 0.2,
        max_tokens: 128,
    }
}

#[tokio::test]
async fn openai_sse_streaming_handles_split_utf8_headers_errors_and_no_redirects() {
    let state = MockProviderState {
        mode: Arc::new(Mutex::new("ok".to_string())),
        last_req: Arc::new(Mutex::new(CapturedRequest::default())),
    };

    let handler = |State(st): State<MockProviderState>, headers: HeaderMap, uri: Uri| async move {
        *st.last_req.lock().await = CapturedRequest {
            auth_header: headers
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string),
            uri: uri.to_string(),
            ..Default::default()
        };
        let mode = st.mode.lock().await.clone();
        match mode.as_str() {
            "ok" => {
                let line1 = "data: {\"choices\":[{\"delta\":{\"content\":\"Hi 🚀 \"}}]}\n\n";
                let (c1, c2) = split_bytes_in_half(line1);
                let c3 = "data: {\"choices\":[{\"delta\":{\"content\":\"日本語\"}}]}\n\ndata: [DONE]\n\n"
                    .as_bytes()
                    .to_vec();
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(chunked_body(vec![c1, c2, c3]))
                    .unwrap()
            }
            "stream_err" => {
                let body = "data: {\"error\":{\"message\":\"rate limit mid-stream\"}}\n\n";
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from(body))
                    .unwrap()
            }
            "http_429" => (StatusCode::TOO_MANY_REQUESTS, "quota exceeded").into_response(),
            "redirect" => Response::builder()
                .status(StatusCode::FOUND)
                .header("location", "https://evil.example/steal-key")
                .body(Body::empty())
                .unwrap(),
            _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        }
    };

    let router = Router::new()
        .route("/v1/chat/completions", post(handler))
        .with_state(state.clone());
    let (addr, server) = spawn_mock_provider_server(router).await;
    let cfg = model_cfg(
        ProviderKind::OpenAi,
        "gpt-4.1-mini",
        format!("http://{addr}/v1"),
    );

    // 1. Happy path with split multi-byte UTF-8 across chunks
    let mut deltas = Vec::new();
    let full = stream_completion(&cfg, Some("sk-test-openai"), &sample_msg(), |d| {
        deltas.push(d.to_string());
    })
    .await
    .expect("openai stream ok");
    assert_eq!(full, "Hi 🚀 日本語");
    assert!(!full.contains('\u{FFFD}'));
    assert_eq!(deltas, vec!["Hi 🚀 ", "日本語"]);
    assert_eq!(
        state.last_req.lock().await.auth_header.as_deref(),
        Some("Bearer sk-test-openai")
    );

    // 2. Mid-stream error JSON propagates cleanly
    *state.mode.lock().await = "stream_err".to_string();
    let err = stream_completion(&cfg, Some("sk-test-openai"), &sample_msg(), |_| {})
        .await
        .expect_err("mid-stream error should fail");
    assert!(err.to_string().contains("rate limit mid-stream"), "{err}");

    // 3. HTTP 429 propagates status/body
    *state.mode.lock().await = "http_429".to_string();
    let err = stream_completion(&cfg, Some("sk-test-openai"), &sample_msg(), |_| {})
        .await
        .expect_err("429 should fail");
    assert!(err.to_string().contains("429"), "{err}");

    // 4. Redirect is refused (prevents credential exfiltration)
    *state.mode.lock().await = "redirect".to_string();
    let err = stream_completion(&cfg, Some("sk-test-openai"), &sample_msg(), |_| {})
        .await
        .expect_err("302 redirect must not be followed");
    assert!(err.to_string().contains("302"), "{err}");

    server.abort();
}

#[tokio::test]
async fn anthropic_sse_streaming_handles_split_utf8_headers_and_midstream_errors() {
    let state = MockProviderState {
        mode: Arc::new(Mutex::new("ok".to_string())),
        last_req: Arc::new(Mutex::new(CapturedRequest::default())),
    };

    let handler = |State(st): State<MockProviderState>, headers: HeaderMap, uri: Uri| async move {
        *st.last_req.lock().await = CapturedRequest {
            anthropic_key: headers
                .get("x-api-key")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string),
            uri: uri.to_string(),
            ..Default::default()
        };
        let mode = st.mode.lock().await.clone();
        match mode.as_str() {
            "ok" => {
                let line1 = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Claude 🚀 \"}}\n\n";
                let (c1, c2) = split_bytes_in_half(line1);
                let c3 = b"data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"ready\"}}\n\ndata: {\"type\":\"message_stop\"}\n\n".to_vec();
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(chunked_body(vec![c1, c2, c3]))
                    .unwrap()
            }
            "stream_err" => {
                let body = "event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\"overloaded_error\"}}\n\n";
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from(body))
                    .unwrap()
            }
            _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        }
    };

    let router = Router::new()
        .route("/v1/messages", post(handler))
        .with_state(state.clone());
    let (addr, server) = spawn_mock_provider_server(router).await;
    let cfg = model_cfg(
        ProviderKind::Anthropic,
        "claude-sonnet-4-5",
        format!("http://{addr}"),
    );

    let mut deltas = Vec::new();
    let full = stream_completion(&cfg, Some("sk-ant-test"), &sample_msg(), |d| {
        deltas.push(d.to_string());
    })
    .await
    .expect("anthropic stream ok");
    assert_eq!(full, "Claude 🚀 ready");
    assert_eq!(deltas, vec!["Claude 🚀 ", "ready"]);
    assert_eq!(
        state.last_req.lock().await.anthropic_key.as_deref(),
        Some("sk-ant-test")
    );

    *state.mode.lock().await = "stream_err".to_string();
    let err = stream_completion(&cfg, Some("sk-ant-test"), &sample_msg(), |_| {})
        .await
        .expect_err("anthropic mid-stream error should fail");
    assert!(err.to_string().contains("overloaded_error"), "{err}");

    server.abort();
}

#[tokio::test]
async fn gemini_sse_streaming_uses_header_not_query_key_and_handles_errors() {
    let state = MockProviderState {
        mode: Arc::new(Mutex::new("ok".to_string())),
        last_req: Arc::new(Mutex::new(CapturedRequest::default())),
    };

    let handler = |State(st): State<MockProviderState>, headers: HeaderMap, uri: Uri| async move {
        *st.last_req.lock().await = CapturedRequest {
            gemini_key: headers
                .get("x-goog-api-key")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string),
            uri: uri.to_string(),
            ..Default::default()
        };
        let mode = st.mode.lock().await.clone();
        match mode.as_str() {
            "ok" => {
                let line1 = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Gemini 🚀 \"}]}}]}\n\n";
                let (c1, c2) = split_bytes_in_half(line1);
                let c3 = b"data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"streaming\"}]}}]}\n\n".to_vec();
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(chunked_body(vec![c1, c2, c3]))
                    .unwrap()
            }
            _ => (StatusCode::INTERNAL_SERVER_ERROR, "backend unavailable").into_response(),
        }
    };

    let router = Router::new()
        .route("/v1beta/models/{model_action}", post(handler))
        .with_state(state.clone());
    let (addr, server) = spawn_mock_provider_server(router).await;
    let cfg = model_cfg(
        ProviderKind::Gemini,
        "gemini-2.5-flash",
        format!("http://{addr}"),
    );

    let mut deltas = Vec::new();
    let full = stream_completion(&cfg, Some("AIza-secret-test-key"), &sample_msg(), |d| {
        deltas.push(d.to_string());
    })
    .await
    .expect("gemini stream ok");
    assert_eq!(full, "Gemini 🚀 streaming");
    assert_eq!(deltas, vec!["Gemini 🚀 ", "streaming"]);

    let captured = state.last_req.lock().await.clone();
    assert_eq!(
        captured.gemini_key.as_deref(),
        Some("AIza-secret-test-key"),
        "Gemini key must be passed in x-goog-api-key header"
    );
    assert!(
        !captured.uri.contains("AIza-secret-test-key"),
        "Gemini key must NEVER appear in request URL query string: {}",
        captured.uri
    );

    *state.mode.lock().await = "err".to_string();
    let err = stream_completion(&cfg, Some("AIza-secret-test-key"), &sample_msg(), |_| {})
        .await
        .expect_err("500 should fail");
    assert!(err.to_string().contains("500"), "{err}");

    server.abort();
}

#[tokio::test]
async fn ollama_ndjson_streaming_handles_split_utf8_and_midstream_errors() {
    let state = MockProviderState {
        mode: Arc::new(Mutex::new("ok".to_string())),
        last_req: Arc::new(Mutex::new(CapturedRequest::default())),
    };

    let handler = |State(st): State<MockProviderState>| async move {
        let mode = st.mode.lock().await.clone();
        match mode.as_str() {
            "ok" => {
                let line1 = "{\"message\":{\"content\":\"Local 🚀 \"},\"done\":false}\n";
                let (c1, c2) = split_bytes_in_half(line1);
                let c3 = b"{\"message\":{\"content\":\"llama\"},\"done\":true}\n".to_vec();
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "application/x-ndjson")
                    .body(chunked_body(vec![c1, c2, c3]))
                    .unwrap()
            }
            _ => {
                let body = "{\"error\":\"model 'missing' not found\"}\n";
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "application/x-ndjson")
                    .body(Body::from(body))
                    .unwrap()
            }
        }
    };

    let router = Router::new()
        .route("/api/chat", post(handler))
        .with_state(state.clone());
    let (addr, server) = spawn_mock_provider_server(router).await;
    let cfg = model_cfg(
        ProviderKind::Ollama,
        "qwen3.5:4b",
        format!("http://{addr}"),
    );

    let mut deltas = Vec::new();
    let full = stream_completion(&cfg, None, &sample_msg(), |d| {
        deltas.push(d.to_string());
    })
    .await
    .expect("ollama stream ok");
    assert_eq!(full, "Local 🚀 llama");
    assert_eq!(deltas, vec!["Local 🚀 ", "llama"]);

    *state.mode.lock().await = "err".to_string();
    let err = stream_completion(&cfg, None, &sample_msg(), |_| {})
        .await
        .expect_err("ollama mid-stream error should fail");
    assert!(err.to_string().contains("not found"), "{err}");

    server.abort();
}
