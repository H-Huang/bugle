use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use serde_json::{json, Value};
use shared_types::{AnchorLocalModelStatus, ModelConfig, ProviderKind};
use std::sync::OnceLock;
use std::time::Duration;

fn shared_http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(120))
            .pool_idle_timeout(Duration::from_secs(90))
            .tcp_nodelay(true)
            // Never auto-follow redirects on authenticated LLM requests (prevents
            // cross-host credential leakage and SSRF redirect chains).
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

pub fn is_local_endpoint(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url.trim()) else {
        return false;
    };
    matches!(
        parsed.host_str().map(|h| h.to_ascii_lowercase()).as_deref(),
        Some("127.0.0.1" | "localhost" | "[::1]" | "::1")
    )
}

fn is_forbidden_provider_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let octets = v4.octets();
            let is_cgnat = octets[0] == 100 && (octets[1] & 0xc0) == 64;
            v4.is_link_local() || v4.is_unspecified() || v4.is_broadcast() || is_cgnat
        }
        std::net::IpAddr::V6(v6) => {
            let seg0 = v6.segments()[0];
            let is_link_local = (seg0 & 0xffc0) == 0xfe80;
            let is_ula = (seg0 & 0xfe00) == 0xfc00;
            if v6.is_unspecified() || is_link_local || is_ula {
                return true;
            }
            if let Some(v4) = v6.to_ipv4_mapped().or_else(|| v6.to_ipv4()) {
                return is_forbidden_provider_ip(std::net::IpAddr::V4(v4));
            }
            false
        }
    }
}

/// Validates an outbound LLM provider URL before sending prompts or API keys:
/// - allows `http://` only for loopback endpoints (`127.0.0.1`, `localhost`, `[::1]`)
/// - requires `https://` for all remote endpoints
/// - rejects unspecified (`0.0.0.0` / `::`), link-local, ULA, CGNAT, and cloud metadata hosts
pub fn validate_provider_endpoint(url: &str) -> Result<()> {
    let parsed = reqwest::Url::parse(url.trim())
        .map_err(|e| anyhow!("invalid provider endpoint URL: {e}"))?;
    let scheme = parsed.scheme();
    if !matches!(scheme, "http" | "https") {
        return Err(anyhow!(
            "provider endpoint must use http:// (localhost only) or https://"
        ));
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| anyhow!("provider endpoint URL is missing a host"))?;
    let host_unwrapped = host.trim_start_matches('[').trim_end_matches(']');
    let host_lower = host_unwrapped.trim_end_matches('.').to_ascii_lowercase();
    if matches!(
        host_lower.as_str(),
        "metadata.google.internal" | "metadata.goog" | "metadata"
    ) {
        return Err(anyhow!("provider endpoint host {host} is not allowed"));
    }
    if let Ok(ip) = host_unwrapped.parse::<std::net::IpAddr>() {
        if is_forbidden_provider_ip(ip) {
            return Err(anyhow!("provider endpoint IP {ip} is not allowed"));
        }
    }
    if scheme == "http" && !is_local_endpoint(url) {
        return Err(anyhow!(
            "remote provider endpoint must use https:// to protect API keys and prompts (http:// is allowed only for localhost / 127.0.0.1 / [::1])"
        ));
    }
    Ok(())
}

fn truncate_err_body(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let truncated: String = trimmed.chars().take(max_chars).collect();
    format!("{truncated}…")
}

const MAX_SSE_LINE_BYTES: usize = 2 * 1024 * 1024;

fn is_openai_reasoning_model(model: &str) -> bool {
    let m = model.trim().to_ascii_lowercase();
    m.starts_with("o1")
        || m.starts_with("o3")
        || m.starts_with("o4")
        || m.starts_with("gpt-5")
}

/// UTF-8-safe byte buffer that yields complete `\n`-delimited lines without ever
/// splitting multi-byte UTF-8 sequences across HTTP chunks, and flushes any final
/// trailing line on EOF.
struct Utf8LineSplitter {
    buf: Vec<u8>,
}

impl Utf8LineSplitter {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn push_and_drain<F>(&mut self, bytes: &[u8], mut on_line: F) -> Result<()>
    where
        F: FnMut(&str) -> Result<()>,
    {
        if self.buf.len().saturating_add(bytes.len()) > MAX_SSE_LINE_BYTES {
            return Err(anyhow!(
                "provider stream line exceeded maximum buffer size ({MAX_SSE_LINE_BYTES} bytes)"
            ));
        }
        self.buf.extend_from_slice(bytes);
        let mut start = 0;
        while let Some(rel) = self.buf[start..].iter().position(|&b| b == b'\n') {
            let end = start + rel;
            let line = String::from_utf8_lossy(&self.buf[start..end]);
            on_line(line.trim())?;
            start = end + 1;
        }
        if start > 0 {
            self.buf.drain(0..start);
        }
        Ok(())
    }

    fn finish<F>(&mut self, mut on_line: F) -> Result<()>
    where
        F: FnMut(&str) -> Result<()>,
    {
        if !self.buf.is_empty() {
            let tail = std::mem::take(&mut self.buf);
            let line = String::from_utf8_lossy(&tail);
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                on_line(trimmed)?;
            }
        }
        Ok(())
    }
}

fn parse_openai_sse_line(line: &str) -> Result<Option<String>> {
    if !line.starts_with("data:") {
        return Ok(None);
    }
    let payload = line.trim_start_matches("data:").trim();
    if payload == "[DONE]" || payload.is_empty() {
        return Ok(None);
    }
    let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) else {
        return Ok(None);
    };
    if let Some(err_obj) = val.get("error").filter(|v| !v.is_null()) {
        let msg = err_obj
            .get("message")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| err_obj.to_string());
        return Err(anyhow!("OpenAI stream error: {msg}"));
    }
    let delta = val
        .pointer("/choices/0/delta/content")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Ok(delta)
}

fn parse_anthropic_sse_line(line: &str) -> Result<Option<String>> {
    if !line.starts_with("data:") {
        return Ok(None);
    }
    let payload = line.trim_start_matches("data:").trim();
    if payload.is_empty() {
        return Ok(None);
    }
    let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) else {
        return Ok(None);
    };
    match val.get("type").and_then(|v| v.as_str()) {
        Some("error") => {
            let msg = val
                .pointer("/error/message")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| val.to_string());
            Err(anyhow!("Anthropic stream error: {msg}"))
        }
        Some("content_block_delta") => Ok(val
            .pointer("/delta/text")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string)),
        _ => Ok(None),
    }
}

fn parse_gemini_sse_line(line: &str) -> Result<Vec<String>> {
    if !line.starts_with("data:") {
        return Ok(Vec::new());
    }
    let payload = line.trim_start_matches("data:").trim();
    if payload.is_empty() {
        return Ok(Vec::new());
    }
    let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) else {
        return Ok(Vec::new());
    };
    if let Some(err_obj) = val.get("error").filter(|v| !v.is_null()) {
        let msg = err_obj
            .get("message")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| err_obj.to_string());
        return Err(anyhow!("Gemini stream error: {msg}"));
    }
    if let Some(block_reason) = val
        .pointer("/promptFeedback/blockReason")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        return Err(anyhow!("Gemini blocked prompt: {block_reason}"));
    }
    let mut out = Vec::new();
    if let Some(parts) = val
        .pointer("/candidates/0/content/parts")
        .and_then(|v| v.as_array())
    {
        for part in parts {
            // Skip Gemini 2.5 thinking/reasoning parts so internal CoT doesn't pollute HUD answers.
            if part.get("thought").and_then(|v| v.as_bool()) == Some(true) {
                continue;
            }
            if let Some(delta) = part.get("text").and_then(|v| v.as_str()) {
                if !delta.is_empty() {
                    out.push(delta.to_string());
                }
            }
        }
    }
    Ok(out)
}

fn parse_ollama_ndjson_line(line: &str) -> Result<Option<String>> {
    if line.is_empty() {
        return Ok(None);
    }
    let Ok(val) = serde_json::from_str::<serde_json::Value>(line) else {
        return Ok(None);
    };
    if let Some(err_msg) = val.get("error").and_then(|v| v.as_str()) {
        return Err(anyhow!("Ollama stream error: {err_msg}"));
    }
    Ok(val
        .pointer("/message/content")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string))
}

#[derive(Debug, Clone)]
pub struct VisionMessage {
    pub system_prompt: String,
    pub user_text: String,
    pub image_base64: Option<String>,
    pub image_mime: String,
}

struct VisionMessageRef<'a> {
    system_prompt: &'a str,
    user_text: std::borrow::Cow<'a, str>,
    image_base64: Option<&'a str>,
    image_mime: &'a str,
}

fn prepare_vision_message<'a>(config: &ModelConfig, msg: &'a VisionMessage) -> VisionMessageRef<'a> {
    // Defense-in-depth egress scrubber: redact secrets, tokens, and PII before sending any
    // prompt payload to a non-local cloud or remote endpoint, borrowing `image_base64` instead
    // of cloning multi-megabyte screenshots.
    let user_text = if validate_local_open_source_model(config).is_err() {
        std::borrow::Cow::Owned(shared_types::redact::redact_secrets_and_pii(&msg.user_text))
    } else {
        std::borrow::Cow::Borrowed(msg.user_text.as_str())
    };
    VisionMessageRef {
        system_prompt: msg.system_prompt.as_str(),
        user_text,
        image_base64: msg.image_base64.as_deref(),
        image_mime: msg.image_mime.as_str(),
    }
}

/// Streams tokens from the configured provider (OpenAI, Anthropic, Gemini, Ollama, OpenAI-compatible)
/// invoking `on_delta` for each streamed text fragment, and returns the full assembled text.
pub async fn stream_completion<F>(
    config: &ModelConfig,
    api_key: Option<&str>,
    msg: &VisionMessage,
    mut on_delta: F,
) -> Result<String>
where
    F: FnMut(&str) + Send,
{
    let effective_msg = prepare_vision_message(config, msg);
    match config.provider {
        ProviderKind::OpenAi | ProviderKind::OpenAiCompatible => {
            stream_openai(config, api_key, &effective_msg, &mut on_delta).await
        }
        ProviderKind::Anthropic => {
            stream_anthropic(config, api_key, &effective_msg, &mut on_delta).await
        }
        ProviderKind::Gemini => {
            stream_gemini(config, api_key, &effective_msg, &mut on_delta).await
        }
        ProviderKind::Ollama => stream_ollama(config, &effective_msg, &mut on_delta).await,
        ProviderKind::Embedded => Err(anyhow!(
            "ProviderKind::Embedded runs in-process via the bundled embedded-llm engine"
        )),
    }
}

/// Ensures `cfg` points strictly to a local open-source model (the bundled in-process GGUF engine,
/// Ollama, or a loopback OpenAI-compatible runtime like LM Studio, llama.cpp `llama-server`, or
/// Apple MLX `mlx_lm.server`). Rejects closed-source cloud providers and non-localhost endpoints.
pub fn validate_local_open_source_model(cfg: &ModelConfig) -> std::result::Result<String, String> {
    match cfg.provider {
        ProviderKind::Embedded => Ok("embedded://metal-gguf".to_string()),
        ProviderKind::Ollama => {
            let base = cfg
                .base_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("http://127.0.0.1:11434")
                .trim_end_matches('/')
                .to_string();
            if !is_local_endpoint(&base) {
                return Err(format!(
                    "Anchor Pill is local-only; Ollama endpoint `{base}` must be on localhost/127.0.0.1."
                ));
            }
            Ok(base)
        }
        ProviderKind::OpenAiCompatible => {
            let base = cfg
                .base_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "Set a local Base URL (e.g. http://127.0.0.1:1234/v1 for LM Studio or http://127.0.0.1:8080/v1 for llama-server / MLX).".to_string()
                })?
                .trim_end_matches('/')
                .to_string();
            if !is_local_endpoint(&base) {
                return Err(format!(
                    "Anchor Pill is local-only; `{base}` is not a localhost endpoint."
                ));
            }
            Ok(base)
        }
        ProviderKind::OpenAi | ProviderKind::Anthropic | ProviderKind::Gemini => Err(
            "Anchor Pill only uses fast local open-source models (built-in GGUF engine, Ollama, llama.cpp, LM Studio, or MLX) — never closed-source cloud APIs.".to_string(),
        ),
    }
}

/// Picks the best fast local open-source model from the locally installed/loaded list, preferring
/// the user's configured model first and falling back to fast small open-weight models.
pub fn resolve_best_local_model(configured: &str, available: &[String]) -> Option<String> {
    if available.is_empty() {
        return None;
    }
    let want = configured.trim();
    if !want.is_empty() {
        if let Some(exact) = available.iter().find(|m| m.eq_ignore_ascii_case(want)) {
            return Some(exact.clone());
        }
        let want_low = want.to_ascii_lowercase();
        let want_prefix = format!("{want_low}:");
        if let Some(pref) = available.iter().find(|m| {
            let ml = m.to_ascii_lowercase();
            ml.starts_with(&want_prefix) || ml == format!("{want_low}:latest")
        }) {
            return Some(pref.clone());
        }
    }

    const FAST_OPEN_PRIORITY: &[&str] = &[
        "qwen2.5:3b",
        "qwen3:4b",
        "llama3.2:3b",
        "gemma3:4b",
        "phi4-mini",
        "qwen2.5:1.5b",
        "qwen3:1.7b",
        "llama3.2:1b",
        "qwen2.5:7b",
        "qwen3:8b",
        "gemma3:12b",
        "llama3.1:8b",
        "mistral",
    ];
    for candidate in FAST_OPEN_PRIORITY {
        if let Some(found) = available
            .iter()
            .find(|m| m.to_ascii_lowercase().starts_with(candidate))
        {
            return Some(found.clone());
        }
    }
    available.first().cloned()
}

/// Fast (<700 ms) health & model-discovery probe against the configured local open-source LLM server.
pub async fn probe_local_open_source_model(cfg: &ModelConfig) -> AnchorLocalModelStatus {
    let configured_model = cfg.model.trim().to_string();
    let base = match validate_local_open_source_model(cfg) {
        Ok(b) => b,
        Err(err) => {
            return AnchorLocalModelStatus {
                reachable: false,
                endpoint: cfg.base_url.clone().unwrap_or_default(),
                configured_model,
                resolved_model: None,
                available_models: Vec::new(),
                error: Some(err),
            };
        }
    };

    let client = shared_http_client();
    let probe_timeout = Duration::from_millis(750);

    match cfg.provider {
        ProviderKind::Ollama => {
            let url = format!("{base}/api/tags");
            match client.get(&url).timeout(probe_timeout).send().await {
                Ok(resp) if resp.status().is_success() => {
                    let json: Value = resp.json().await.unwrap_or(Value::Null);
                    let models: Vec<String> = json
                        .get("models")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|m| m.get("name").and_then(|n| n.as_str()))
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default();
                    let resolved = resolve_best_local_model(&configured_model, &models);
                    let error = if resolved.is_none() {
                        Some(format!(
                            "Ollama is running at {base}, but no models are installed yet. Run `ollama pull {}`.",
                            if configured_model.is_empty() {
                                "qwen2.5:3b"
                            } else {
                                &configured_model
                            }
                        ))
                    } else {
                        None
                    };
                    AnchorLocalModelStatus {
                        reachable: true,
                        endpoint: base,
                        configured_model,
                        resolved_model: resolved,
                        available_models: models,
                        error,
                    }
                }
                Ok(resp) => AnchorLocalModelStatus {
                    reachable: false,
                    endpoint: base,
                    configured_model,
                    resolved_model: None,
                    available_models: Vec::new(),
                    error: Some(format!("Ollama returned HTTP {}", resp.status())),
                },
                Err(_) => AnchorLocalModelStatus {
                    reachable: false,
                    endpoint: base.clone(),
                    configured_model,
                    resolved_model: None,
                    available_models: Vec::new(),
                    error: Some(format!("Ollama is not running at {base}")),
                },
            }
        }
        ProviderKind::OpenAiCompatible => {
            let url = if base.ends_with("/v1") {
                format!("{base}/models")
            } else {
                format!("{base}/v1/models")
            };
            match client.get(&url).timeout(probe_timeout).send().await {
                Ok(resp) if resp.status().is_success() => {
                    let json: Value = resp.json().await.unwrap_or(Value::Null);
                    let models: Vec<String> = json
                        .get("data")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|m| m.get("id").and_then(|n| n.as_str()))
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default();
                    let resolved = resolve_best_local_model(&configured_model, &models)
                        .or_else(|| {
                            if configured_model.is_empty() {
                                None
                            } else {
                                Some(configured_model.clone())
                            }
                        });
                    AnchorLocalModelStatus {
                        reachable: true,
                        endpoint: base,
                        configured_model,
                        resolved_model: resolved,
                        available_models: models,
                        error: None,
                    }
                }
                Ok(resp) => AnchorLocalModelStatus {
                    reachable: false,
                    endpoint: base,
                    configured_model,
                    resolved_model: None,
                    available_models: Vec::new(),
                    error: Some(format!("Local server returned HTTP {}", resp.status())),
                },
                Err(_) => AnchorLocalModelStatus {
                    reachable: false,
                    endpoint: base.clone(),
                    configured_model,
                    resolved_model: None,
                    available_models: Vec::new(),
                    error: Some(format!("No local OpenAI-compatible server responding at {base}")),
                },
            }
        }
        _ => AnchorLocalModelStatus {
            reachable: false,
            endpoint: base,
            configured_model,
            resolved_model: None,
            available_models: Vec::new(),
            error: Some("Anchor Pill requires a local open-source provider.".to_string()),
        },
    }
}

/// Non-streaming convenience helper (used by Tier 1 watcher model classification).
pub async fn complete_once(
    config: &ModelConfig,
    api_key: Option<&str>,
    msg: &VisionMessage,
) -> Result<String> {
    stream_completion(config, api_key, msg, |_| {}).await
}

async fn stream_openai<F>(
    config: &ModelConfig,
    api_key: Option<&str>,
    msg: &VisionMessageRef<'_>,
    on_delta: &mut F,
) -> Result<String>
where
    F: FnMut(&str),
{
    let base = config
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("https://api.openai.com/v1");
    let url = format!("{}/chat/completions", base.trim_end_matches('/'));
    validate_provider_endpoint(&url)?;
    let model = config.model.trim();
    let is_local = is_local_endpoint(&url);

    if !is_local && api_key.map(str::trim).unwrap_or("").is_empty() {
        return Err(anyhow!(
            "missing API key for OpenAI / compatible endpoint (configure in Settings or set OPENAI_API_KEY)"
        ));
    }

    let mut content_parts = vec![json!({ "type": "text", "text": msg.user_text })];
    if let Some(b64) = &msg.image_base64 {
        content_parts.push(json!({
            "type": "image_url",
            "image_url": {
                "url": format!("data:{};base64,{}", msg.image_mime, b64)
            }
        }));
    }

    let mut body = json!({
        "model": model,
        "stream": true,
        "messages": [
            { "role": "system", "content": msg.system_prompt },
            { "role": "user", "content": content_parts }
        ]
    });
    if !is_local && is_openai_reasoning_model(model) {
        body["max_completion_tokens"] = json!(config.max_tokens);
    } else {
        body["temperature"] = json!(config.temperature);
        body["max_tokens"] = json!(config.max_tokens);
    }

    let client = shared_http_client();
    let mut req = client.post(&url).json(&body);
    if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
        req = req.bearer_auth(key);
    }

    let resp = req.send().await.context("OpenAI request failed")?;
    let status = resp.status();
    if !status.is_success() {
        let err_text = truncate_err_body(&resp.text().await.unwrap_or_default(), 512);
        return Err(anyhow!("OpenAI API error ({status}): {err_text}"));
    }

    let mut stream = resp.bytes_stream();
    let mut splitter = Utf8LineSplitter::new();
    let mut full = String::with_capacity(512);

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        splitter.push_and_drain(&bytes, |line| {
            if let Some(delta) = parse_openai_sse_line(line)? {
                full.push_str(&delta);
                on_delta(&delta);
            }
            Ok(())
        })?;
    }
    splitter.finish(|line| {
        if let Some(delta) = parse_openai_sse_line(line)? {
            full.push_str(&delta);
            on_delta(&delta);
        }
        Ok(())
    })?;

    Ok(full)
}

async fn stream_anthropic<F>(
    config: &ModelConfig,
    api_key: Option<&str>,
    msg: &VisionMessageRef<'_>,
    on_delta: &mut F,
) -> Result<String>
where
    F: FnMut(&str),
{
    let key = api_key
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .ok_or_else(|| anyhow!("missing Anthropic API key (configure in Settings or set ANTHROPIC_API_KEY)"))?;
    let base = config
        .base_url
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://api.anthropic.com".to_string());
    let url = anthropic_messages_url(&base);
    validate_provider_endpoint(&url)?;

    let mut content_parts = Vec::new();
    if let Some(b64) = &msg.image_base64 {
        content_parts.push(json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": msg.image_mime,
                "data": b64
            }
        }));
    }
    content_parts.push(json!({ "type": "text", "text": msg.user_text }));

    let body = json!({
        "model": config.model.trim(),
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "system": msg.system_prompt,
        "stream": true,
        "messages": [
            { "role": "user", "content": content_parts }
        ]
    });

    let client = shared_http_client();
    let resp = client
        .post(&url)
        .header("x-api-key", key)
        .header("anthropic-version", "2023-06-01")
        .json(&body)
        .send()
        .await
        .context("Anthropic request failed")?;

    let status = resp.status();
    if !status.is_success() {
        let err_text = truncate_err_body(&resp.text().await.unwrap_or_default(), 512);
        return Err(anyhow!("Anthropic API error ({status}): {err_text}"));
    }

    let mut stream = resp.bytes_stream();
    let mut splitter = Utf8LineSplitter::new();
    let mut full = String::with_capacity(512);

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        splitter.push_and_drain(&bytes, |line| {
            if let Some(delta) = parse_anthropic_sse_line(line)? {
                full.push_str(&delta);
                on_delta(&delta);
            }
            Ok(())
        })?;
    }
    splitter.finish(|line| {
        if let Some(delta) = parse_anthropic_sse_line(line)? {
            full.push_str(&delta);
            on_delta(&delta);
        }
        Ok(())
    })?;

    Ok(full)
}

fn anthropic_messages_url(base: &str) -> String {
    let trimmed = base.trim().trim_end_matches('/');
    if trimmed.ends_with("/v1") {
        format!("{trimmed}/messages")
    } else {
        format!("{trimmed}/v1/messages")
    }
}

fn gemini_stream_url(base: &str, model: &str) -> Result<String> {
    let model = model.trim();
    if model.is_empty()
        || model.contains('/')
        || model.contains('?')
        || model.contains('#')
        || model.contains("..")
    {
        return Err(anyhow!("invalid Gemini model identifier: {model:?}"));
    }
    let trimmed = base.trim().trim_end_matches('/');
    if trimmed.ends_with("/v1beta") {
        Ok(format!("{trimmed}/models/{model}:streamGenerateContent?alt=sse"))
    } else {
        Ok(format!(
            "{trimmed}/v1beta/models/{model}:streamGenerateContent?alt=sse"
        ))
    }
}

async fn stream_gemini<F>(
    config: &ModelConfig,
    api_key: Option<&str>,
    msg: &VisionMessageRef<'_>,
    on_delta: &mut F,
) -> Result<String>
where
    F: FnMut(&str),
{
    let key = api_key
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .ok_or_else(|| anyhow!("missing Gemini API key (configure in Settings or set GEMINI_API_KEY)"))?;
    let base = config
        .base_url
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://generativelanguage.googleapis.com".to_string());
    // Pass Gemini API key via `x-goog-api-key` header instead of `?key=...` query param so
    // `reqwest::Error` Display strings can never leak the secret key into HUD cards or logs.
    let url = gemini_stream_url(&base, &config.model)?;
    validate_provider_endpoint(&url)?;

    let mut parts = vec![json!({ "text": msg.user_text })];
    if let Some(b64) = &msg.image_base64 {
        parts.push(json!({
            "inline_data": {
                "mime_type": msg.image_mime,
                "data": b64
            }
        }));
    }

    let body = json!({
        "system_instruction": { "parts": [{ "text": msg.system_prompt }] },
        "contents": [{ "role": "user", "parts": parts }],
        "generationConfig": {
            "temperature": config.temperature,
            "maxOutputTokens": config.max_tokens
        }
    });

    let client = shared_http_client();
    let resp = client
        .post(&url)
        .header("x-goog-api-key", key)
        .json(&body)
        .send()
        .await
        .context("Gemini request failed")?;

    let status = resp.status();
    if !status.is_success() {
        let err_text = truncate_err_body(&resp.text().await.unwrap_or_default(), 512);
        return Err(anyhow!("Gemini API error ({status}): {err_text}"));
    }

    let mut stream = resp.bytes_stream();
    let mut splitter = Utf8LineSplitter::new();
    let mut full = String::with_capacity(512);

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        splitter.push_and_drain(&bytes, |line| {
            for delta in parse_gemini_sse_line(line)? {
                full.push_str(&delta);
                on_delta(&delta);
            }
            Ok(())
        })?;
    }
    splitter.finish(|line| {
        for delta in parse_gemini_sse_line(line)? {
            full.push_str(&delta);
            on_delta(&delta);
        }
        Ok(())
    })?;

    Ok(full)
}

async fn stream_ollama<F>(
    config: &ModelConfig,
    msg: &VisionMessageRef<'_>,
    on_delta: &mut F,
) -> Result<String>
where
    F: FnMut(&str),
{
    let base = config
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("http://127.0.0.1:11434");
    let url = format!("{}/api/chat", base.trim_end_matches('/'));
    validate_provider_endpoint(&url)?;

    let mut user_msg = json!({
        "role": "user",
        "content": msg.user_text
    });
    if let Some(b64) = &msg.image_base64 {
        user_msg["images"] = json!([b64]);
    }

    let body = json!({
        "model": config.model.trim(),
        "stream": true,
        "options": {
            "temperature": config.temperature,
            "num_predict": config.max_tokens
        },
        "messages": [
            { "role": "system", "content": msg.system_prompt },
            user_msg
        ]
    });

    let client = shared_http_client();
    let resp = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .with_context(|| format!("Ollama request failed (is Ollama running at {base}?)"))?;

    let status = resp.status();
    if !status.is_success() {
        let err_text = truncate_err_body(&resp.text().await.unwrap_or_default(), 512);
        return Err(anyhow!("Ollama API error ({status}): {err_text}"));
    }

    let mut stream = resp.bytes_stream();
    let mut splitter = Utf8LineSplitter::new();
    let mut full = String::with_capacity(512);

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        splitter.push_and_drain(&bytes, |line| {
            if let Some(delta) = parse_ollama_ndjson_line(line)? {
                full.push_str(&delta);
                on_delta(&delta);
            }
            Ok(())
        })?;
    }
    splitter.finish(|line| {
        if let Some(delta) = parse_ollama_ndjson_line(line)? {
            full.push_str(&delta);
            on_delta(&delta);
        }
        Ok(())
    })?;

    Ok(full)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_splitter_preserves_multibyte_chars_across_chunks_and_flushes_eof() {
        let mut splitter = Utf8LineSplitter::new();
        let line1 = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello — 🚀\"}}]}\n";
        let line2 = "data: {\"choices\":[{\"delta\":{\"content\":\"final\"}}]}"; // no trailing newline
        let combined = format!("{line1}{line2}");
        let bytes = combined.as_bytes();

        // Split right in the middle of the 3-byte em-dash '—' and 4-byte emoji '🚀'
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            splitter
                .push_and_drain(chunk, |line| {
                    if let Some(d) = parse_openai_sse_line(line)? {
                        out.push_str(&d);
                    }
                    Ok(())
                })
                .unwrap();
        }
        splitter
            .finish(|line| {
                if let Some(d) = parse_openai_sse_line(line)? {
                    out.push_str(&d);
                }
                Ok(())
            })
            .unwrap();

        assert_eq!(out, "Hello — 🚀final");
    }

    #[test]
    fn detects_mid_stream_provider_errors() {
        let anthropic_err = r#"data: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#;
        assert!(parse_anthropic_sse_line(anthropic_err).is_err());

        let openai_err = r#"data: {"error":{"message":"rate limit exceeded"}}"#;
        assert!(parse_openai_sse_line(openai_err).is_err());

        let ollama_err = r#"{"error":"model not found"}"#;
        assert!(parse_ollama_ndjson_line(ollama_err).is_err());
    }

    #[test]
    fn identifies_reasoning_models_and_local_endpoints() {
        assert!(is_openai_reasoning_model("o3-mini"));
        assert!(is_openai_reasoning_model("gpt-5"));
        assert!(!is_openai_reasoning_model("gpt-4o"));
        assert!(is_local_endpoint("http://[::1]:8000/v1/chat/completions"));
        assert!(is_local_endpoint("http://127.0.0.1:11434/api/chat"));
        assert!(!is_local_endpoint("http://0.0.0.0:11434/api/chat"));
        assert!(!is_local_endpoint("https://api.openai.com/v1/chat/completions"));
        assert!(!is_local_endpoint("https://localhost.evil.com/v1/chat/completions"));
        assert!(!is_local_endpoint("https://127.0.0.1.evil.com/v1/chat/completions"));
    }

    #[test]
    fn validate_provider_endpoint_enforces_tls_and_blocks_metadata() {
        assert!(validate_provider_endpoint("https://api.openai.com/v1/chat/completions").is_ok());
        assert!(validate_provider_endpoint("http://127.0.0.1:11434/api/chat").is_ok());
        assert!(validate_provider_endpoint("http://localhost:8080/v1/chat/completions").is_ok());
        assert!(validate_provider_endpoint("http://[::1]:8080/v1/chat/completions").is_ok());
        // Plaintext HTTP to non-loopback hosts is rejected
        assert!(validate_provider_endpoint("http://api.openai.com/v1/chat/completions").is_err());
        assert!(validate_provider_endpoint("http://192.168.1.50:11434/api/chat").is_err());
        // Unspecified / metadata / link-local / non-HTTP schemes are rejected
        assert!(validate_provider_endpoint("http://0.0.0.0:11434/api/chat").is_err());
        assert!(validate_provider_endpoint("https://169.254.169.254/latest/meta-data").is_err());
        assert!(validate_provider_endpoint("https://[::ffff:169.254.169.254]/v1").is_err());
        assert!(validate_provider_endpoint("https://[fd00:ec2::254]/v1").is_err());
        assert!(validate_provider_endpoint("https://metadata.google.internal/v1").is_err());
        assert!(validate_provider_endpoint("file:///etc/passwd").is_err());
    }

    #[test]
    fn gemini_url_normalizes_v1beta_and_rejects_path_injection() {
        assert_eq!(
            gemini_stream_url("https://generativelanguage.googleapis.com", "gemini-2.5-flash")
                .unwrap(),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
        );
        assert_eq!(
            gemini_stream_url("https://proxy.example.com/v1beta/", "gemini-2.5-flash").unwrap(),
            "https://proxy.example.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
        );
        assert!(gemini_stream_url("https://generativelanguage.googleapis.com", "../secret").is_err());
        assert!(gemini_stream_url("https://generativelanguage.googleapis.com", "a?b=c").is_err());
    }

    #[test]
    fn validates_strictly_local_open_source_anchor_models() {
        let embedded = ModelConfig {
            provider: ProviderKind::Embedded,
            model: "qwen2.5-1.5b-q4".to_string(),
            base_url: None,
            temperature: 0.2,
            max_tokens: 480,
        };
        assert_eq!(
            validate_local_open_source_model(&embedded).as_deref(),
            Ok("embedded://metal-gguf")
        );

        let ollama = ModelConfig {
            provider: ProviderKind::Ollama,
            model: "qwen2.5:3b".to_string(),
            base_url: Some("http://127.0.0.1:11434".to_string()),
            temperature: 0.2,
            max_tokens: 480,
        };
        assert!(validate_local_open_source_model(&ollama).is_ok());

        let cloud = ModelConfig {
            provider: ProviderKind::OpenAi,
            model: "gpt-4o".to_string(),
            base_url: None,
            temperature: 0.2,
            max_tokens: 480,
        };
        assert!(validate_local_open_source_model(&cloud).is_err());

        let remote_compat = ModelConfig {
            provider: ProviderKind::OpenAiCompatible,
            model: "qwen".to_string(),
            base_url: Some("https://api.example.com/v1".to_string()),
            temperature: 0.2,
            max_tokens: 480,
        };
        assert!(validate_local_open_source_model(&remote_compat).is_err());

        let local_mlx = ModelConfig {
            provider: ProviderKind::OpenAiCompatible,
            model: "mlx-community/Qwen2.5-3B-Instruct-4bit".to_string(),
            base_url: Some("http://127.0.0.1:8080/v1".to_string()),
            temperature: 0.2,
            max_tokens: 480,
        };
        assert!(validate_local_open_source_model(&local_mlx).is_ok());
    }

    #[test]
    fn resolves_configured_or_fastest_installed_local_model() {
        let avail = vec!["llama3.1:8b".to_string(), "qwen2.5:3b".to_string()];
        assert_eq!(
            resolve_best_local_model("llama3.1:8b", &avail).as_deref(),
            Some("llama3.1:8b")
        );
        assert_eq!(
            resolve_best_local_model("missing:7b", &avail).as_deref(),
            Some("qwen2.5:3b")
        );
        assert_eq!(resolve_best_local_model("qwen2.5:3b", &[]), None);
    }

    #[test]
    fn gemini_parser_skips_thinking_parts_and_anthropic_normalizes_v1_url() {
        let line = r#"data: {"candidates":[{"content":{"parts":[{"text":"internal chain","thought":true},{"text":"Final answer."}]}}]}"#;
        let parts = parse_gemini_sse_line(line).unwrap();
        assert_eq!(parts, vec!["Final answer.".to_string()]);

        assert_eq!(
            anthropic_messages_url("https://api.anthropic.com"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            anthropic_messages_url("https://proxy.example.com/v1/"),
            "https://proxy.example.com/v1/messages"
        );
    }

    #[test]
    fn prepare_vision_message_scrubs_cloud_without_cloning_image() {
        let cloud_cfg = ModelConfig {
            provider: ProviderKind::OpenAi,
            model: "gpt-4o".to_string(),
            base_url: None,
            temperature: 0.2,
            max_tokens: 512,
        };
        let b64 = "B".repeat(128 * 1024);
        let msg = VisionMessage {
            system_prompt: "sys".to_string(),
            user_text: "key sk-proj-abcdefghijklmnopqrstuvwxyz123456".to_string(),
            image_base64: Some(b64),
            image_mime: "image/jpeg".to_string(),
        };
        let prepared = prepare_vision_message(&cloud_cfg, &msg);
        assert!(!prepared.user_text.contains("sk-proj-"));
        assert_eq!(
            prepared.image_base64.unwrap().as_ptr(),
            msg.image_base64.as_deref().unwrap().as_ptr(),
            "image_base64 must be borrowed zero-copy"
        );
    }

    #[test]
    #[ignore = "release performance benchmark"]
    fn bench_vision_egress_scrub_zero_clone() {
        use std::hint::black_box;
        use std::time::Instant;

        let cloud_cfg = ModelConfig {
            provider: ProviderKind::OpenAi,
            model: "gpt-4o".to_string(),
            base_url: None,
            temperature: 0.2,
            max_tokens: 512,
        };
        let msg = VisionMessage {
            system_prompt: "You are an assistant.".to_string(),
            user_text: "Explain this screen architecture diagram cleanly.".to_string(),
            image_base64: Some("Z".repeat(1_500_000)),
            image_mime: "image/jpeg".to_string(),
        };

        let mut old_us = Vec::new();
        let mut new_us = Vec::new();
        for _ in 0..15 {
            let t0 = Instant::now();
            let cloned = VisionMessage {
                system_prompt: msg.system_prompt.clone(),
                user_text: shared_types::redact::redact_secrets_and_pii(&msg.user_text),
                image_base64: msg.image_base64.clone(),
                image_mime: msg.image_mime.clone(),
            };
            black_box(&cloned);
            old_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);

            let t1 = Instant::now();
            let borrowed = prepare_vision_message(&cloud_cfg, &msg);
            black_box(&borrowed);
            new_us.push(t1.elapsed().as_secs_f64() * 1_000_000.0);

            assert_eq!(cloned.user_text, borrowed.user_text.as_ref());
            assert_eq!(cloned.image_base64.as_deref(), borrowed.image_base64);
        }
        old_us.sort_by(|a, b| a.total_cmp(b));
        new_us.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH prepare_vision_message (1.5MB screenshot): old_median={:.1}us (p95={:.1}us) new_median={:.1}us (p95={:.1}us) speedup={:.2}x",
            old_us[7], old_us[14], new_us[7], new_us[14], old_us[7] / new_us[7].max(1e-6)
        );
    }
}
