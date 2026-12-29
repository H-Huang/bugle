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

fn model_discovery_http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(4))
            .timeout(Duration::from_secs(6))
            .pool_idle_timeout(Duration::from_secs(30))
            .tcp_nodelay(true)
            // Never auto-follow redirects on authenticated model-discovery requests.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

const MAX_MODEL_DISCOVERY_BODY_BYTES: usize = 2 * 1024 * 1024;
const MAX_DISCOVERED_MODELS: usize = 200;

fn is_safe_model_id(id: &str) -> bool {
    let trimmed = id.trim();
    if trimmed.is_empty() || trimmed.len() > 128 || trimmed.contains("..") {
        return false;
    }
    trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':' | b'/'))
}

async fn read_bounded_json(resp: reqwest::Response, max_bytes: usize) -> Result<Value> {
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::with_capacity(16 * 1024);
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.context("failed reading model list response body")?;
        if buf.len().saturating_add(bytes.len()) > max_bytes {
            return Err(anyhow!(
                "provider model list exceeded {} KB safety limit",
                max_bytes / 1024
            ));
        }
        buf.extend_from_slice(&bytes);
    }
    serde_json::from_slice(&buf).context("failed to parse provider model list JSON")
}

const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

async fn read_bounded_text(resp: reqwest::Response, max_bytes: usize) -> String {
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    while let Some(chunk) = stream.next().await {
        let Ok(bytes) = chunk else {
            break;
        };
        let remaining = max_bytes.saturating_sub(buf.len());
        if remaining == 0 {
            break;
        }
        let take = bytes.len().min(remaining);
        buf.extend_from_slice(&bytes[..take]);
        if buf.len() >= max_bytes {
            break;
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

fn is_openai_chat_model_id(id: &str) -> bool {
    let m = id.trim().to_ascii_lowercase();
    let is_chat_family = m.starts_with("gpt-")
        || m.starts_with("o1")
        || m.starts_with("o3")
        || m.starts_with("o4")
        || m.starts_with("chatgpt-");
    if !is_chat_family {
        return false;
    }
    const NON_CHAT_SUBSTRINGS: &[&str] = &[
        "embedding",
        "whisper",
        "tts",
        "dall-e",
        "moderation",
        "realtime",
        "transcribe",
        "sora",
        "babbage",
        "davinci",
        "-audio",
        "-image",
        "image-",
        "instruct",
    ];
    !NON_CHAT_SUBSTRINGS.iter().any(|bad| m.contains(bad))
}

fn parse_openai_models_json(val: &Value, strict_openai_chat_filter: bool) -> Vec<String> {
    let mut entries: Vec<(i64, String)> = val
        .get("data")
        .and_then(|d| d.as_array())
        .into_iter()
        .flatten()
        .filter_map(|item| {
            let id = item.get("id").and_then(|v| v.as_str())?.trim();
            if !is_safe_model_id(id) {
                return None;
            }
            if strict_openai_chat_filter {
                if !is_openai_chat_model_id(id) {
                    return None;
                }
            } else {
                let low = id.to_ascii_lowercase();
                if low.contains("embedding")
                    || low.contains("whisper")
                    || low.contains("rerank")
                    || low.contains("tts")
                {
                    return None;
                }
            }
            let created = item.get("created").and_then(|v| v.as_i64()).unwrap_or(0);
            Some((created, id.to_string()))
        })
        .collect();

    entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = Vec::with_capacity(entries.len().min(MAX_DISCOVERED_MODELS));
    for (_, id) in entries {
        if !out.iter().any(|existing| existing == &id) {
            out.push(id);
            if out.len() >= MAX_DISCOVERED_MODELS {
                break;
            }
        }
    }
    out
}

fn parse_anthropic_models_json(val: &Value) -> Vec<String> {
    let mut out = Vec::new();
    for item in val
        .get("data")
        .and_then(|d| d.as_array())
        .into_iter()
        .flatten()
    {
        if let Some(id) = item.get("id").and_then(|v| v.as_str()).map(str::trim) {
            if is_safe_model_id(id) && !out.iter().any(|e| e == id) {
                out.push(id.to_string());
                if out.len() >= MAX_DISCOVERED_MODELS {
                    break;
                }
            }
        }
    }
    out
}

fn parse_gemini_models_json(val: &Value) -> Vec<String> {
    let mut out = Vec::new();
    for item in val
        .get("models")
        .and_then(|d| d.as_array())
        .into_iter()
        .flatten()
    {
        let supports_generate = item
            .get("supportedGenerationMethods")
            .and_then(|m| m.as_array())
            .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("generateContent")));
        if !supports_generate {
            continue;
        }
        let Some(raw_name) = item.get("name").and_then(|v| v.as_str()).map(str::trim) else {
            continue;
        };
        let id = raw_name.strip_prefix("models/").unwrap_or(raw_name);
        let low = id.to_ascii_lowercase();
        if !is_safe_model_id(id)
            || low.contains("embedding")
            || low.contains("aqa")
            || low.contains("imagen")
            || low.contains("veo")
            || low.contains("tts")
        {
            continue;
        }
        if !out.iter().any(|e| e == id) {
            out.push(id.to_string());
            if out.len() >= MAX_DISCOVERED_MODELS {
                break;
            }
        }
    }
    out
}

fn parse_ollama_models_json(val: &Value) -> Vec<String> {
    let mut out = Vec::new();
    for item in val
        .get("models")
        .and_then(|d| d.as_array())
        .into_iter()
        .flatten()
    {
        if let Some(name) = item.get("name").and_then(|v| v.as_str()).map(str::trim) {
            if is_safe_model_id(name) && !out.iter().any(|e| e == name) {
                out.push(name.to_string());
                if out.len() >= MAX_DISCOVERED_MODELS {
                    break;
                }
            }
        }
    }
    out
}

/// Discovers chat-capable models available from the selected provider API.
///
/// Security invariants:
/// - Reuses `validate_provider_endpoint` (HTTPS required for remote hosts, blocks metadata/link-local IPs)
/// - Uses a non-redirecting client (`redirect::Policy::none()`) so credentials can never be redirected
/// - Sends Gemini keys in the `x-goog-api-key` header (never in query URLs)
/// - Caps response size (2 MB) and sanitizes every returned model ID
pub async fn list_provider_models(
    provider: &ProviderKind,
    base_url: Option<&str>,
    api_key: Option<&str>,
) -> Result<Vec<String>> {
    let custom_base = base_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('/'));
    let key = api_key.map(str::trim).filter(|k| !k.is_empty());

    match provider {
        ProviderKind::Embedded => Ok(embedded_llm::list_embedded_llm_models()
            .into_iter()
            .map(|m| m.id)
            .collect()),
        ProviderKind::OpenAi => {
            let base = custom_base.unwrap_or("https://api.openai.com/v1");
            let url = format!("{base}/models");
            validate_provider_endpoint(&url)?;
            let is_local = is_local_endpoint(&url);
            if !is_local && key.is_none() {
                return Err(anyhow!(
                    "Add an OpenAI API key in API Keys below to load live models"
                ));
            }
            let mut req = model_discovery_http_client().get(&url);
            if let Some(k) = key {
                req = req.bearer_auth(k);
            }
            let resp = req.send().await.context("OpenAI models request failed")?;
            let status = resp.status();
            if !status.is_success() {
                let err_text = truncate_err_body(&read_bounded_text(resp, MAX_ERROR_BODY_BYTES).await, 300);
                return Err(anyhow!("OpenAI models error ({status}): {err_text}"));
            }
            let val = read_bounded_json(resp, MAX_MODEL_DISCOVERY_BODY_BYTES).await?;
            Ok(parse_openai_models_json(&val, true))
        }
        ProviderKind::OpenAiCompatible => {
            let base = custom_base.ok_or_else(|| {
                anyhow!("Set a Custom Base URL first to discover models from an OpenAI-compatible endpoint")
            })?;
            let url = if base.ends_with("/models") {
                base.to_string()
            } else {
                format!("{base}/models")
            };
            validate_provider_endpoint(&url)?;
            let mut req = model_discovery_http_client().get(&url);
            if let Some(k) = key {
                req = req.bearer_auth(k);
            }
            let resp = req
                .send()
                .await
                .context("OpenAI-compatible models request failed")?;
            let status = resp.status();
            if !status.is_success() {
                let err_text = truncate_err_body(&read_bounded_text(resp, MAX_ERROR_BODY_BYTES).await, 300);
                return Err(anyhow!("Endpoint models error ({status}): {err_text}"));
            }
            let val = read_bounded_json(resp, MAX_MODEL_DISCOVERY_BODY_BYTES).await?;
            Ok(parse_openai_models_json(&val, false))
        }
        ProviderKind::Anthropic => {
            let base = custom_base.unwrap_or("https://api.anthropic.com");
            let url = if base.ends_with("/v1") {
                format!("{base}/models?limit=100")
            } else {
                format!("{base}/v1/models?limit=100")
            };
            validate_provider_endpoint(&url)?;
            let k = key.ok_or_else(|| {
                anyhow!("Add an Anthropic API key in API Keys below to load live models")
            })?;
            let resp = model_discovery_http_client()
                .get(&url)
                .header("x-api-key", k)
                .header("anthropic-version", "2023-06-01")
                .send()
                .await
                .context("Anthropic models request failed")?;
            let status = resp.status();
            if !status.is_success() {
                let err_text = truncate_err_body(&read_bounded_text(resp, MAX_ERROR_BODY_BYTES).await, 300);
                return Err(anyhow!("Anthropic models error ({status}): {err_text}"));
            }
            let val = read_bounded_json(resp, MAX_MODEL_DISCOVERY_BODY_BYTES).await?;
            Ok(parse_anthropic_models_json(&val))
        }
        ProviderKind::Gemini => {
            let base = custom_base.unwrap_or("https://generativelanguage.googleapis.com");
            let url = if base.ends_with("/v1beta") {
                format!("{base}/models?pageSize=100")
            } else {
                format!("{base}/v1beta/models?pageSize=100")
            };
            validate_provider_endpoint(&url)?;
            let k = key.ok_or_else(|| {
                anyhow!("Add a Google Gemini API key in API Keys below to load live models")
            })?;
            let resp = model_discovery_http_client()
                .get(&url)
                .header("x-goog-api-key", k)
                .send()
                .await
                .context("Gemini models request failed")?;
            let status = resp.status();
            if !status.is_success() {
                let err_text = truncate_err_body(&read_bounded_text(resp, MAX_ERROR_BODY_BYTES).await, 300);
                return Err(anyhow!("Gemini models error ({status}): {err_text}"));
            }
            let val = read_bounded_json(resp, MAX_MODEL_DISCOVERY_BODY_BYTES).await?;
            Ok(parse_gemini_models_json(&val))
        }
        ProviderKind::Ollama => {
            let base = custom_base.unwrap_or("http://127.0.0.1:11434");
            let url = format!("{base}/api/tags");
            validate_provider_endpoint(&url)?;
            let resp = model_discovery_http_client()
                .get(&url)
                .send()
                .await
                .context("Ollama /api/tags request failed (is Ollama running?)")?;
            let status = resp.status();
            if !status.is_success() {
                let err_text = truncate_err_body(&read_bounded_text(resp, MAX_ERROR_BODY_BYTES).await, 300);
                return Err(anyhow!("Ollama models error ({status}): {err_text}"));
            }
            let val = read_bounded_json(resp, MAX_MODEL_DISCOVERY_BODY_BYTES).await?;
            Ok(parse_ollama_models_json(&val))
        }
    }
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

fn de_first_openai_choice_content<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<std::borrow::Cow<'de, str>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{IgnoredAny, SeqAccess, Visitor};
    use std::borrow::Cow;

    #[derive(serde::Deserialize)]
    struct OpenAiDelta<'a> {
        #[serde(default, borrow)]
        content: Option<Cow<'a, str>>,
    }

    #[derive(serde::Deserialize)]
    struct OpenAiChoice<'a> {
        #[serde(default, borrow)]
        delta: Option<OpenAiDelta<'a>>,
    }

    struct FirstChoiceVisitor;

    impl<'de> Visitor<'de> for FirstChoiceVisitor {
        type Value = Option<Cow<'de, str>>;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a sequence of OpenAI stream choices or null")
        }

        fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let first = seq
                .next_element::<OpenAiChoice<'de>>()?
                .and_then(|c| c.delta)
                .and_then(|d| d.content);
            while seq.next_element::<IgnoredAny>()?.is_some() {}
            Ok(first)
        }
    }

    deserializer.deserialize_any(FirstChoiceVisitor)
}

fn parse_openai_sse_line(line: &str) -> Result<Option<String>> {
    use std::borrow::Cow;

    #[derive(serde::Deserialize)]
    struct OpenAiStreamChunk<'a> {
        #[serde(default)]
        error: Option<serde_json::Value>,
        #[serde(default, borrow, deserialize_with = "de_first_openai_choice_content")]
        choices: Option<Cow<'a, str>>,
    }

    if !line.starts_with("data:") {
        return Ok(None);
    }
    let payload = line.trim_start_matches("data:").trim();
    if payload == "[DONE]" || payload.is_empty() {
        return Ok(None);
    }
    let Ok(chunk) = serde_json::from_str::<OpenAiStreamChunk<'_>>(payload) else {
        return Ok(None);
    };
    if let Some(err_obj) = chunk.error.filter(|v| !v.is_null()) {
        let msg = err_obj
            .get("message")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| err_obj.to_string());
        return Err(anyhow!("OpenAI stream error: {msg}"));
    }
    Ok(chunk
        .choices
        .filter(|s| !s.is_empty())
        .map(Cow::into_owned))
}

fn parse_anthropic_sse_line(line: &str) -> Result<Option<String>> {
    use std::borrow::Cow;

    #[derive(serde::Deserialize)]
    struct AnthropicDelta<'a> {
        #[serde(default, borrow)]
        text: Option<Cow<'a, str>>,
    }

    #[derive(serde::Deserialize)]
    struct AnthropicStreamEvent<'a> {
        #[serde(default, rename = "type", borrow)]
        event_type: Option<Cow<'a, str>>,
        #[serde(default, borrow)]
        delta: Option<AnthropicDelta<'a>>,
        #[serde(default)]
        error: Option<serde_json::Value>,
    }

    if !line.starts_with("data:") {
        return Ok(None);
    }
    let payload = line.trim_start_matches("data:").trim();
    if payload.is_empty() {
        return Ok(None);
    }
    let Ok(event) = serde_json::from_str::<AnthropicStreamEvent<'_>>(payload) else {
        return Ok(None);
    };
    match event.event_type.as_deref() {
        Some("error") => {
            let msg = event
                .error
                .as_ref()
                .and_then(|e| e.get("message"))
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| {
                    serde_json::from_str::<serde_json::Value>(payload)
                        .map(|v| v.to_string())
                        .unwrap_or_else(|_| payload.to_string())
                });
            Err(anyhow!("Anthropic stream error: {msg}"))
        }
        Some("content_block_delta") => Ok(event
            .delta
            .and_then(|d| d.text)
            .filter(|s| !s.is_empty())
            .map(Cow::into_owned)),
        _ => Ok(None),
    }
}

#[derive(serde::Deserialize)]
struct GeminiStreamPart<'a> {
    #[serde(default)]
    thought: Option<bool>,
    #[serde(default, borrow)]
    text: Option<std::borrow::Cow<'a, str>>,
}

fn de_first_gemini_candidate_parts<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<GeminiStreamPart<'de>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{IgnoredAny, SeqAccess, Visitor};

    #[derive(serde::Deserialize)]
    struct GeminiContent<'a> {
        #[serde(default, borrow)]
        parts: Option<Vec<GeminiStreamPart<'a>>>,
    }

    #[derive(serde::Deserialize)]
    struct GeminiCandidate<'a> {
        #[serde(default, borrow)]
        content: Option<GeminiContent<'a>>,
    }

    struct FirstCandidateVisitor;

    impl<'de> Visitor<'de> for FirstCandidateVisitor {
        type Value = Vec<GeminiStreamPart<'de>>;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a sequence of Gemini candidates or null")
        }

        fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
            Ok(Vec::new())
        }

        fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
            Ok(Vec::new())
        }

        fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let first = seq
                .next_element::<GeminiCandidate<'de>>()?
                .and_then(|c| c.content)
                .and_then(|c| c.parts)
                .unwrap_or_default();
            while seq.next_element::<IgnoredAny>()?.is_some() {}
            Ok(first)
        }
    }

    deserializer.deserialize_any(FirstCandidateVisitor)
}

fn parse_gemini_sse_line(line: &str) -> Result<Vec<String>> {
    use std::borrow::Cow;

    #[derive(serde::Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct GeminiPromptFeedback<'a> {
        #[serde(default, borrow)]
        block_reason: Option<Cow<'a, str>>,
    }

    #[derive(serde::Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct GeminiStreamChunk<'a> {
        #[serde(default)]
        error: Option<serde_json::Value>,
        #[serde(default, borrow)]
        prompt_feedback: Option<GeminiPromptFeedback<'a>>,
        #[serde(
            default,
            borrow,
            deserialize_with = "de_first_gemini_candidate_parts"
        )]
        candidates: Vec<GeminiStreamPart<'a>>,
    }

    if !line.starts_with("data:") {
        return Ok(Vec::new());
    }
    let payload = line.trim_start_matches("data:").trim();
    if payload.is_empty() {
        return Ok(Vec::new());
    }
    let Ok(chunk) = serde_json::from_str::<GeminiStreamChunk<'_>>(payload) else {
        return Ok(Vec::new());
    };
    if let Some(err_obj) = chunk.error.filter(|v| !v.is_null()) {
        let msg = err_obj
            .get("message")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| err_obj.to_string());
        return Err(anyhow!("Gemini stream error: {msg}"));
    }
    if let Some(block_reason) = chunk
        .prompt_feedback
        .and_then(|pf| pf.block_reason)
        .filter(|s| !s.is_empty())
    {
        return Err(anyhow!("Gemini blocked prompt: {block_reason}"));
    }
    let mut out = Vec::new();
    for part in chunk.candidates {
        // Skip Gemini 2.5 thinking/reasoning parts so internal CoT doesn't pollute HUD answers.
        if part.thought == Some(true) {
            continue;
        }
        if let Some(delta) = part.text {
            if !delta.is_empty() {
                out.push(delta.into_owned());
            }
        }
    }
    Ok(out)
}

fn parse_ollama_ndjson_line(line: &str) -> Result<Option<String>> {
    use std::borrow::Cow;

    #[derive(serde::Deserialize)]
    struct OllamaMessage<'a> {
        #[serde(default, borrow)]
        content: Option<Cow<'a, str>>,
    }

    #[derive(serde::Deserialize)]
    struct OllamaStreamChunk<'a> {
        #[serde(default, borrow)]
        error: Option<Cow<'a, str>>,
        #[serde(default, borrow)]
        message: Option<OllamaMessage<'a>>,
    }

    if line.is_empty() {
        return Ok(None);
    }
    let Ok(chunk) = serde_json::from_str::<OllamaStreamChunk<'_>>(line) else {
        return Ok(None);
    };
    if let Some(err_msg) = chunk.error {
        return Err(anyhow!("Ollama stream error: {err_msg}"));
    }
    Ok(chunk
        .message
        .and_then(|m| m.content)
        .filter(|s| !s.is_empty())
        .map(Cow::into_owned))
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
        ProviderKind::Embedded => {
            let model_id =
                if let Some(ready) = embedded_llm::resolve_downloaded_model_id(&config.model) {
                    ready
                } else {
                    embedded_llm::download_embedded_llm_model(&config.model, |_| {}).await?;
                    embedded_llm::resolve_downloaded_model_id(&config.model).ok_or_else(|| {
                        anyhow!(
                            "Built-in local model `{}` is not ready after download",
                            config.model
                        )
                    })?
                };
            let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            embedded_llm::stream_embedded_completion(
                model_id,
                effective_msg.system_prompt,
                effective_msg.user_text.as_ref(),
                config.temperature,
                config.max_tokens,
                cancel,
                &mut on_delta,
            )
            .await
        }
    }
}

/// Ensures `cfg` points strictly to a local open-source model (the bundled isolated `llama.cpp`
/// GGUF worker, Ollama, or a loopback OpenAI-compatible runtime like LM Studio, llama.cpp
/// `llama-server`, or Apple MLX `mlx_lm.server`). Rejects closed-source cloud providers and
/// non-localhost endpoints.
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
        "qwen3.5:4b",
        "qwen3.5:2b",
        "qwen3-vl:4b",
        "qwen3:4b",
        "qwen3.5:0.8b",
        "qwen3-vl:2b",
        "qwen3:1.7b",
        "llama3.2:3b",
        "gemma3:4b",
        "phi4-mini",
        "qwen3:8b",
        "llama3.2:1b",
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
        ProviderKind::Embedded => {
            let installed: Vec<String> = embedded_llm::list_embedded_llm_models()
                .into_iter()
                .filter(|m| m.downloaded)
                .map(|m| m.id)
                .collect();
            let resolved = resolve_best_local_model(&configured_model, &installed);
            let error = if resolved.is_none() {
                Some(
                    "Built-in local engine is ready, but no GGUF model is downloaded yet. Download one in Settings → Models."
                        .to_string(),
                )
            } else {
                None
            };
            AnchorLocalModelStatus {
                reachable: true,
                endpoint: base,
                configured_model,
                resolved_model: resolved,
                available_models: installed,
                error,
            }
        }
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
                                "qwen3.5:4b"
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
        let err_text = truncate_err_body(&read_bounded_text(resp, MAX_ERROR_BODY_BYTES).await, 512);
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
        let err_text = truncate_err_body(&read_bounded_text(resp, MAX_ERROR_BODY_BYTES).await, 512);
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
        let err_text = truncate_err_body(&read_bounded_text(resp, MAX_ERROR_BODY_BYTES).await, 512);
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

/// Returns `true` for Ollama hybrid-thinking models where disabling thinking (`"think": false`)
/// prevents hidden reasoning tokens from consuming short HUD / watcher `num_predict` budgets.
/// Non-thinking models reject `"think"` with HTTP 400 on Ollama `/api/chat`, so we only opt in
/// for known thinking-capable families and still fall back cleanly on HTTP 400.
fn ollama_supports_think_toggle(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    let (repo, tag) = lower.split_once(':').unwrap_or((&lower, ""));
    let base = repo.rsplit('/').next().unwrap_or(repo);
    if tag.contains("thinking") {
        return true;
    }
    matches!(base, "qwen3.5" | "qwen3")
}

fn build_ollama_chat_body(
    config: &ModelConfig,
    msg: &VisionMessageRef<'_>,
    disable_thinking: bool,
) -> Value {
    let mut user_msg = json!({
        "role": "user",
        "content": msg.user_text
    });
    if let Some(b64) = &msg.image_base64 {
        user_msg["images"] = json!([b64]);
    }

    let mut body = json!({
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
    if disable_thinking {
        body["think"] = json!(false);
    }
    body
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

    let disable_thinking = ollama_supports_think_toggle(&config.model);
    let body = build_ollama_chat_body(config, msg, disable_thinking);

    let client = shared_http_client();
    let mut resp = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .with_context(|| format!("Ollama request failed (is Ollama running at {base}?)"))?;

    let mut status = resp.status();
    if !status.is_success() {
        let err_text = truncate_err_body(&read_bounded_text(resp, MAX_ERROR_BODY_BYTES).await, 512);
        // If a custom Ollama Modelfile or older Ollama build rejects `"think": false`, retry once
        // without the `think` field so custom tags keep working seamlessly.
        if disable_thinking
            && status == reqwest::StatusCode::BAD_REQUEST
            && err_text.to_ascii_lowercase().contains("think")
        {
            let fallback_body = build_ollama_chat_body(config, msg, false);
            resp = client
                .post(&url)
                .json(&fallback_body)
                .send()
                .await
                .with_context(|| format!("Ollama retry failed (is Ollama running at {base}?)"))?;
            status = resp.status();
            if !status.is_success() {
                let retry_err =
                    truncate_err_body(&read_bounded_text(resp, MAX_ERROR_BODY_BYTES).await, 512);
                return Err(anyhow!("Ollama API error ({status}): {retry_err}"));
            }
        } else {
            return Err(anyhow!("Ollama API error ({status}): {err_text}"));
        }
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
            model: "qwen3.5-4b-q4".to_string(),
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
            model: "qwen3:4b".to_string(),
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
            model: "mlx-community/Qwen3.5-4B-4bit".to_string(),
            base_url: Some("http://127.0.0.1:8080/v1".to_string()),
            temperature: 0.2,
            max_tokens: 480,
        };
        assert!(validate_local_open_source_model(&local_mlx).is_ok());
    }

    #[test]
    fn resolves_configured_or_fastest_installed_local_model() {
        let avail = vec![
            "llama3.1:8b".to_string(),
            "gemma3:4b".to_string(),
            "qwen3:4b".to_string(),
            "qwen3.5:4b".to_string(),
        ];
        assert_eq!(
            resolve_best_local_model("llama3.1:8b", &avail).as_deref(),
            Some("llama3.1:8b")
        );
        // Prefers compact, Apache-2.0, multimodal `qwen3.5:4b` over older `qwen3:4b`
        // and larger models.
        assert_eq!(
            resolve_best_local_model("missing:7b", &avail).as_deref(),
            Some("qwen3.5:4b")
        );
        let lighter_avail = vec![
            "qwen3:8b".to_string(),
            "qwen3:4b".to_string(),
            "qwen3.5:2b".to_string(),
        ];
        assert_eq!(
            resolve_best_local_model("missing:7b", &lighter_avail).as_deref(),
            Some("qwen3.5:2b")
        );
        assert_eq!(resolve_best_local_model("qwen3.5:4b", &[]), None);
    }

    #[test]
    fn ollama_think_toggle_only_applies_to_hybrid_thinking_models() {
        assert!(ollama_supports_think_toggle("qwen3.5:4b"));
        assert!(ollama_supports_think_toggle("qwen3.5:2b"));
        assert!(ollama_supports_think_toggle("qwen3.5:0.8b"));
        assert!(ollama_supports_think_toggle("qwen3:4b"));
        assert!(ollama_supports_think_toggle("qwen3-vl:4b-thinking"));
        assert!(!ollama_supports_think_toggle("qwen3-vl:4b"));
        assert!(!ollama_supports_think_toggle("llama3.2:3b"));
        assert!(!ollama_supports_think_toggle("gemma3:4b"));

        let qwen35 = ModelConfig {
            provider: ProviderKind::Ollama,
            model: "qwen3.5:4b".to_string(),
            base_url: Some("http://127.0.0.1:11434".to_string()),
            temperature: 0.1,
            max_tokens: 256,
        };
        let msg = VisionMessageRef {
            system_prompt: "Be concise.",
            user_text: std::borrow::Cow::Borrowed("Summarize."),
            image_base64: None,
            image_mime: "image/jpeg",
        };
        let with_toggle =
            build_ollama_chat_body(&qwen35, &msg, ollama_supports_think_toggle(&qwen35.model));
        assert_eq!(with_toggle.get("think"), Some(&json!(false)));

        let llama = ModelConfig {
            model: "llama3.2:3b".to_string(),
            ..qwen35
        };
        let without_toggle =
            build_ollama_chat_body(&llama, &msg, ollama_supports_think_toggle(&llama.model));
        assert!(without_toggle.get("think").is_none());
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
    fn model_discovery_parsers_filter_chat_models_and_reject_unsafe_ids() {
        assert!(is_safe_model_id("gpt-5.2-pro"));
        assert!(is_safe_model_id("meta-llama/Llama-3.3-70B:latest"));
        assert!(!is_safe_model_id("../etc/passwd"));
        assert!(!is_safe_model_id("gpt-4o?key=evil"));
        assert!(!is_safe_model_id("gpt-4o\nX-Injected: 1"));
        assert!(!is_safe_model_id(""));

        let openai_json = json!({
            "data": [
                { "id": "text-embedding-3-large", "created": 999 },
                { "id": "whisper-1", "created": 998 },
                { "id": "gpt-4o-realtime-preview", "created": 997 },
                { "id": "gpt-4o", "created": 1715000000 },
                { "id": "gpt-5", "created": 1755000000 },
                { "id": "o4-mini", "created": 1745000000 },
                { "id": "../bad-model", "created": 1999999999 }
            ]
        });
        assert_eq!(
            parse_openai_models_json(&openai_json, true),
            vec!["gpt-5", "o4-mini", "gpt-4o"]
        );

        let gemini_json = json!({
            "models": [
                { "name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"] },
                { "name": "models/gemini-2.5-pro", "supportedGenerationMethods": ["generateContent"] },
                { "name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"] },
                { "name": "models/imagen-3.0", "supportedGenerationMethods": ["generateContent"] }
            ]
        });
        assert_eq!(
            parse_gemini_models_json(&gemini_json),
            vec!["gemini-2.5-pro", "gemini-2.5-flash"]
        );

        let anthropic_json = json!({
            "data": [
                { "id": "claude-sonnet-4-20250514" },
                { "id": "claude-3-5-haiku-latest" },
                { "id": "bad id with spaces" }
            ]
        });
        assert_eq!(
            parse_anthropic_models_json(&anthropic_json),
            vec!["claude-sonnet-4-20250514", "claude-3-5-haiku-latest"]
        );

        let ollama_json = json!({
            "models": [
                { "name": "qwen3.5:4b" },
                { "name": "llama3.2:3b" }
            ]
        });
        assert_eq!(
            parse_ollama_models_json(&ollama_json),
            vec!["qwen3.5:4b", "llama3.2:3b"]
        );
    }

    #[tokio::test]
    async fn probe_local_open_source_model_handles_embedded_provider() {
        let cfg = ModelConfig {
            provider: ProviderKind::Embedded,
            model: "qwen3.5-4b-q4".to_string(),
            base_url: None,
            temperature: 0.2,
            max_tokens: 256,
        };
        let status = probe_local_open_source_model(&cfg).await;
        assert!(
            status.reachable,
            "embedded provider must be reported reachable, got error={:?}",
            status.error
        );
        assert_ne!(
            status.error.as_deref(),
            Some("Anchor Pill requires a local open-source provider.")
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

    #[test]
    fn typed_sse_parsers_handle_errors_escapes_thoughts_and_empty_chunks() {
        // OpenAI: escaped content, [DONE], error object with/without message, null choices
        assert_eq!(
            parse_openai_sse_line(
                r#"data: {"choices":[{"delta":{"content":"hello \"world\"\n"}}]}"#
            )
            .unwrap()
            .as_deref(),
            Some("hello \"world\"\n")
        );
        assert_eq!(parse_openai_sse_line("data: [DONE]").unwrap(), None);
        assert_eq!(
            parse_openai_sse_line(r#"data: {"choices":null}"#).unwrap(),
            None
        );
        assert!(parse_openai_sse_line(r#"data: {"error":{"message":"rate limit"}}"#)
            .unwrap_err()
            .to_string()
            .contains("rate limit"));

        // Anthropic: delta text, ping, error with and without message
        assert_eq!(
            parse_anthropic_sse_line(
                r#"data: {"type":"content_block_delta","delta":{"text":"hi"}}"#
            )
            .unwrap()
            .as_deref(),
            Some("hi")
        );
        assert_eq!(
            parse_anthropic_sse_line(r#"data: {"type":"ping"}"#).unwrap(),
            None
        );
        assert!(parse_anthropic_sse_line(
            r#"data: {"type":"error","error":{"message":"overloaded"}}"#
        )
        .unwrap_err()
        .to_string()
        .contains("overloaded"));
        assert!(
            parse_anthropic_sse_line(r#"data: {"type":"error","error":"overloaded"}"#)
                .unwrap_err()
                .to_string()
                .contains("overloaded")
        );
        assert!(
            parse_anthropic_sse_line(r#"data: {"type":"error","error":{"message":500}}"#)
                .unwrap_err()
                .to_string()
                .contains("500")
        );

        // Gemini: skips thought parts, emits answer parts, surfaces blockReason & error (even with null parts)
        assert_eq!(
            parse_gemini_sse_line(
                r#"data: {"candidates":[{"content":{"parts":[{"thought":true,"text":"secret"},{"text":"visible"}]}}]}"#
            )
            .unwrap(),
            vec!["visible".to_string()]
        );
        assert!(parse_gemini_sse_line(
            r#"data: {"candidates":[{"content":{"parts":null}}],"promptFeedback":{"blockReason":"SAFETY"}}"#
        )
        .unwrap_err()
        .to_string()
        .contains("SAFETY"));

        // Ollama: content and error
        assert_eq!(
            parse_ollama_ndjson_line(r#"{"message":{"content":"tok"}}"#)
                .unwrap()
                .as_deref(),
            Some("tok")
        );
        assert!(parse_ollama_ndjson_line(r#"{"error":"model not found"}"#)
            .unwrap_err()
            .to_string()
            .contains("model not found"));
    }
}
