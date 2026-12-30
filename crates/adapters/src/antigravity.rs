use crate::SessionAdapter;
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use serde_json::json;
use shared_types::{AgentTargetConfig, AgentTargetKind};
use std::sync::OnceLock;
use std::time::Duration;

static MANAGED_HTTP_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

fn managed_http_client() -> &'static reqwest::Client {
    MANAGED_HTTP_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(60))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub struct AntigravityAdapter;

#[async_trait]
impl SessionAdapter for AntigravityAdapter {
    fn id(&self) -> &'static str {
        "antigravity"
    }

    fn handles(&self, kind: &AgentTargetKind) -> bool {
        *kind == AgentTargetKind::ManagedAntigravity
    }

    async fn dispatch(&self, config: &AgentTargetConfig, payload: &str) -> Result<String> {
        dispatch_to_managed_antigravity(config, payload).await
    }
}

/// Dispatches a prompt to a managed Antigravity agent using either the local
/// Antigravity `ConversationService` (when ANTIGRAVITY_LS_ADDRESS + ANTIGRAVITY_CSRF_TOKEN are present)
/// or the public `google-antigravity` Python SDK if installed.
pub async fn dispatch_to_managed_antigravity(
    config: &AgentTargetConfig,
    prompt: &str,
) -> Result<String> {
    if let (Some(addr), Some(csrf)) = (
        non_empty_env("ANTIGRAVITY_LS_ADDRESS"),
        non_empty_env("ANTIGRAVITY_CSRF_TOKEN"),
    ) {
        let base = if addr.starts_with("http://") || addr.starts_with("https://") {
            addr.trim_end_matches('/').to_string()
        } else {
            format!("http://{}", addr.trim_end_matches('/'))
        };
        let url = format!("{base}/product.v1.ConversationService/CreateConversation");
        let mut body = json!({
            "title": format!("{} Task", shared_types::brand::APP_NAME),
            "model": "flash",
            "tags": [shared_types::brand::APP_SLUG],
            "prompt": [{ "text": prompt }]
        });
        if let Some(proj) = config
            .antigravity_project_id
            .clone()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| non_empty_env("ANTIGRAVITY_PROJECT_ID"))
        {
            body["projectId"] = json!(proj);
        }

        let resp = managed_http_client()
            .post(&url)
            .header("Content-Type", "application/json")
            .header("Connect-Protocol-Version", "1")
            .header("x-antigravity-csrf-token", csrf)
            .json(&body)
            .send()
            .await
            .context("failed to call Antigravity ConversationService")?;

        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(anyhow!("ConversationService returned {status}: {text}"));
        }
        let val: serde_json::Value = serde_json::from_str(&text).unwrap_or(json!({}));
        let id = val
            .pointer("/conversation/id")
            .and_then(|v| v.as_str())
            .unwrap_or("created");
        return Ok(format!(
            "Started Antigravity conversation `{id}` with your HUD prompt & screen context."
        ));
    }

    // Fallback: try `google-antigravity` Python SDK if installed locally
    let py_code = r#"
import asyncio, os, sys
from google.antigravity import Agent, LocalAgentConfig, CapabilitiesConfig

async def main():
    prompt = sys.stdin.read()
    cfg = LocalAgentConfig(capabilities=CapabilitiesConfig())
    async with Agent(cfg) as agent:
        resp = await agent.chat(prompt)
        async for tok in resp:
            sys.stdout.write(tok)
            sys.stdout.flush()

asyncio.run(main())
"#;
    use tokio::io::AsyncWriteExt;
    let mut cmd = tokio::process::Command::new("python3");
    cmd.args(["-c", py_code])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd
        .spawn()
        .context("failed to launch python3 for Antigravity SDK")?;

    let output = tokio::time::timeout(Duration::from_secs(120), async {
        if let Some(mut stdin) = child.stdin.take() {
            if let Err(err) = stdin.write_all(prompt.as_bytes()).await {
                if err.kind() != std::io::ErrorKind::BrokenPipe {
                    return Err(anyhow::Error::from(err));
                }
            }
        }
        child.wait_with_output().await.map_err(anyhow::Error::from)
    })
    .await
    .map_err(|_| anyhow!("Antigravity Python SDK timed out after 120s"))??;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!(
            "Managed Antigravity target requires either ANTIGRAVITY_LS_ADDRESS/ANTIGRAVITY_CSRF_TOKEN env vars or `pip install google-antigravity`.\nDetails: {stderr}"
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// Extracts the raw Antigravity conversation ID from a Bugle session/dedupe key
/// (e.g. `"external-agent:antigravity:<id>"` or `"antigravity:<id>"`).
pub fn extract_antigravity_conversation_id(session_or_key: &str) -> Option<&str> {
    let trimmed = session_or_key.trim();
    let rest = trimmed
        .strip_prefix("external-agent:antigravity:")
        .or_else(|| trimmed.strip_prefix("antigravity:"))
        .unwrap_or(trimmed)
        .trim();
    if rest.is_empty()
        || !rest
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return None;
    }
    Some(rest)
}

/// Updates an Antigravity conversation's user-visible title via the local
/// `ConversationService/UpdateConversation` endpoint when `ANTIGRAVITY_LS_ADDRESS`
/// and `ANTIGRAVITY_CSRF_TOKEN` are available in the environment.
pub async fn rename_antigravity_conversation(conversation_id: &str, new_title: &str) -> Result<()> {
    let conv_id = extract_antigravity_conversation_id(conversation_id)
        .ok_or_else(|| anyhow!("invalid Antigravity conversation ID"))?;
    let title = new_title.trim();
    if title.is_empty() {
        return Err(anyhow!("cannot rename Antigravity conversation to empty title"));
    }
    let (Some(addr), Some(csrf)) = (
        non_empty_env("ANTIGRAVITY_LS_ADDRESS"),
        non_empty_env("ANTIGRAVITY_CSRF_TOKEN"),
    ) else {
        return Err(anyhow!(
            "ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN not set; skipping Antigravity rename"
        ));
    };
    let base = if addr.starts_with("http://") || addr.starts_with("https://") {
        addr.trim_end_matches('/').to_string()
    } else {
        format!("http://{}", addr.trim_end_matches('/'))
    };
    let url = format!("{base}/product.v1.ConversationService/UpdateConversation");
    let body = json!({
        "conversationId": conv_id,
        "annotations": { "title": title }
    });
    let resp = tokio::time::timeout(
        Duration::from_secs(6),
        managed_http_client()
            .post(&url)
            .header("Content-Type", "application/json")
            .header("Connect-Protocol-Version", "1")
            .header("x-antigravity-csrf-token", csrf)
            .json(&body)
            .send(),
    )
    .await
    .map_err(|_| anyhow!("Antigravity UpdateConversation timed out"))?
    .context("failed to call Antigravity UpdateConversation")?;

    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(anyhow!("UpdateConversation returned {status}: {text}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_antigravity_conversation_id_safely() {
        assert_eq!(
            extract_antigravity_conversation_id("external-agent:antigravity:08924817-74a7"),
            Some("08924817-74a7")
        );
        assert_eq!(
            extract_antigravity_conversation_id("antigravity:abc_123"),
            Some("abc_123")
        );
        assert_eq!(extract_antigravity_conversation_id("bad/path/../id"), None);
        assert_eq!(extract_antigravity_conversation_id(""), None);
    }
}
