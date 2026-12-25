use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use serde_json::json;
use shared_types::{ModelConfig, ProviderKind};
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
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

fn is_local_endpoint(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url.trim()) else {
        return false;
    };
    matches!(
        parsed.host_str().map(|h| h.to_ascii_lowercase()).as_deref(),
        Some("127.0.0.1" | "localhost" | "[::1]" | "::1" | "0.0.0.0")
    )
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
    match config.provider {
        ProviderKind::OpenAi | ProviderKind::OpenAiCompatible => {
            stream_openai(config, api_key, msg, &mut on_delta).await
        }
        ProviderKind::Anthropic => stream_anthropic(config, api_key, msg, &mut on_delta).await,
        ProviderKind::Gemini => stream_gemini(config, api_key, msg, &mut on_delta).await,
        ProviderKind::Ollama => stream_ollama(config, msg, &mut on_delta).await,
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
    msg: &VisionMessage,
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
    msg: &VisionMessage,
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
    msg: &VisionMessage,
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
    msg: &VisionMessage,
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
        assert!(!is_local_endpoint("https://api.openai.com/v1/chat/completions"));
        assert!(!is_local_endpoint("https://localhost.evil.com/v1/chat/completions"));
        assert!(!is_local_endpoint("https://127.0.0.1.evil.com/v1/chat/completions"));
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
}
