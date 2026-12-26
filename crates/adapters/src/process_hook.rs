//! Tier 2 Process Hook runner for user-installed adapters (`AdapterRuntime::Process`).
//!
//! Protocol:
//! - Spawns `command` with `args` and optional `env`.
//! - Writes one JSON object (`ProcessHookRequest`) to stdin and closes stdin.
//! - Reads one JSON object (`ProcessHookResponse`) from stdout within `timeout_ms`
//!   (clamped to `200..=5000` ms) with `kill_on_drop(true)`.

use anyhow::{anyhow, Context, Result};
use hud_sdk::AdapterRuntime;
use serde::{Deserialize, Serialize};
use shared_types::{ActiveWindowInfo, DiscoveredSession};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const MAX_HOOK_STDOUT_BYTES: u64 = 256 * 1024;
const MAX_HOOK_STDERR_BYTES: u64 = 32 * 1024;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProcessHookRequest<'a> {
    pub op: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window: Option<&'a ActiveWindowInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload: Option<&'a str>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProcessHookResponse {
    /// For `op: "enrich"`
    #[serde(default)]
    pub context_label: Option<String>,
    #[serde(default)]
    pub context_key: Option<String>,
    #[serde(default)]
    pub vocab_hints: Vec<String>,
    /// For `op: "discover"`
    #[serde(default)]
    pub sessions: Vec<DiscoveredSession>,
    /// For `op: "submit"` / `op: "dispatch"`
    #[serde(default)]
    pub ok: Option<bool>,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ProcessExecConfig {
    pub command: String,
    pub args: Vec<String>,
    pub env: HashMap<String, String>,
    pub timeout_ms: u64,
}

impl ProcessExecConfig {
    pub fn from_runtime(runtime: &AdapterRuntime) -> Option<Self> {
        match runtime {
            AdapterRuntime::Process {
                command,
                args,
                env,
                timeout_ms,
            } => Some(Self {
                command: command.clone(),
                args: args.clone(),
                env: env.clone(),
                timeout_ms: (*timeout_ms).clamp(200, 5000),
            }),
            _ => None,
        }
    }
}

/// Async JSON-over-stdio hook invocation (used by `discover`, `dispatch`, `submit`).
pub async fn run_process_hook_async(
    cfg: &ProcessExecConfig,
    req: &ProcessHookRequest<'_>,
) -> Result<ProcessHookResponse> {
    let payload = serde_json::to_vec(req).context("failed to serialize process hook request")?;

    let mut cmd = tokio::process::Command::new(&cfg.command);
    cmd.args(&cfg.args)
        .envs(&cfg.env)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn adapter process `{}`", cfg.command))?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&payload).await;
        let _ = stdin.write_all(b"\n").await;
        let _ = stdin.shutdown().await;
    }

    let timeout = Duration::from_millis(cfg.timeout_ms);
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    let run_fut = async move {
        let out_fut = async {
            let mut buf = Vec::new();
            if let Some(out) = stdout_pipe.as_mut() {
                let _ = out.take(MAX_HOOK_STDOUT_BYTES).read_to_end(&mut buf).await;
            }
            buf
        };
        let err_fut = async {
            let mut buf = Vec::new();
            if let Some(err) = stderr_pipe.as_mut() {
                let _ = err.take(MAX_HOOK_STDERR_BYTES).read_to_end(&mut buf).await;
            }
            buf
        };
        let (stdout, stderr, status) = tokio::join!(out_fut, err_fut, child.wait());
        let status = status?;
        Ok::<_, std::io::Error>((status, stdout, stderr))
    };

    let (status, stdout, stderr) = tokio::time::timeout(timeout, run_fut)
        .await
        .map_err(|_| {
            anyhow!(
                "adapter process `{}` timed out after {}ms",
                cfg.command,
                cfg.timeout_ms
            )
        })?
        .with_context(|| format!("adapter process `{}` failed", cfg.command))?;

    parse_hook_output(&cfg.command, status.success(), &stdout, &stderr)
}

/// Blocking JSON-over-stdio hook invocation (used from background cache refresh threads
/// inside synchronous `perception::ContextEnricher`).
pub fn run_process_hook_blocking(
    cfg: &ProcessExecConfig,
    req: &ProcessHookRequest<'_>,
) -> Result<ProcessHookResponse> {
    let payload = serde_json::to_vec(req).context("failed to serialize process hook request")?;

    let mut child = std::process::Command::new(&cfg.command)
        .args(&cfg.args)
        .envs(&cfg.env)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn adapter process `{}`", cfg.command))?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&payload);
        let _ = stdin.write_all(b"\n");
    }

    // Drain stdout and stderr concurrently BEFORE waiting on the child so hooks emitting
    // >64 KB never fill the OS pipe buffer and deadlock until timeout.
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(out) = stdout_pipe {
            let _ = out.take(MAX_HOOK_STDOUT_BYTES).read_to_end(&mut buf);
        }
        buf
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(err) = stderr_pipe {
            let _ = err.take(MAX_HOOK_STDERR_BYTES).read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + Duration::from_millis(cfg.timeout_ms);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdout_reader.join();
                    let _ = stderr_reader.join();
                    return Err(anyhow!(
                        "adapter process `{}` timed out after {}ms",
                        cfg.command,
                        cfg.timeout_ms
                    ));
                }
                std::thread::sleep(Duration::from_millis(12));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                return Err(anyhow!("adapter process `{}` wait failed: {e}", cfg.command));
            }
        }
    };

    let stdout = stdout_reader.join().unwrap_or_default();
    let stderr = stderr_reader.join().unwrap_or_default();

    parse_hook_output(&cfg.command, status.success(), &stdout, &stderr)
}

fn parse_hook_output(
    command: &str,
    success: bool,
    stdout: &[u8],
    stderr: &[u8],
) -> Result<ProcessHookResponse> {
    if !success {
        let err_text = String::from_utf8_lossy(stderr).trim().to_string();
        return Err(anyhow!(
            "adapter process `{command}` exited non-zero: {}",
            if err_text.is_empty() {
                "(no stderr)"
            } else {
                &err_text
            }
        ));
    }
    let raw = String::from_utf8_lossy(stdout);
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(ProcessHookResponse::default());
    }
    let parsed: ProcessHookResponse = serde_json::from_str(trimmed).with_context(|| {
        format!("adapter process `{command}` returned invalid JSON on stdout")
    })?;
    if let Some(err) = parsed.error.as_deref().filter(|s| !s.trim().is_empty()) {
        return Err(anyhow!("adapter process `{command}` reported error: {err}"));
    }
    Ok(parsed)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn process_hook_async_roundtrips_json_over_stdio() {
        let cfg = ProcessExecConfig {
            command: "/bin/sh".to_string(),
            args: vec![
                "-c".to_string(),
                r#"cat >/dev/null; printf '{"ok":true,"message":"submitted","contextLabel":"ENG-42","contextKey":"linear:eng-42"}'"#.to_string(),
            ],
            env: HashMap::new(),
            timeout_ms: 1500,
        };
        let win = ActiveWindowInfo {
            app_name: "Linear".to_string(),
            window_title: "ENG-42".to_string(),
            ..Default::default()
        };
        let resp = run_process_hook_async(
            &cfg,
            &ProcessHookRequest {
                op: "submit",
                window: Some(&win),
                target_id: None,
                payload: None,
            },
        )
        .await
        .expect("process hook should succeed");
        assert_eq!(resp.ok, Some(true));
        assert_eq!(resp.message.as_deref(), Some("submitted"));
        assert_eq!(resp.context_label.as_deref(), Some("ENG-42"));
        assert_eq!(resp.context_key.as_deref(), Some("linear:eng-42"));
    }

    #[test]
    fn process_hook_blocking_roundtrips_enrich_response() {
        let cfg = ProcessExecConfig {
            command: "/bin/sh".to_string(),
            args: vec![
                "-c".to_string(),
                r#"cat >/dev/null; printf '{"contextLabel":"Ops / #alerts","contextKey":"ops:alerts"}'"#.to_string(),
            ],
            env: HashMap::new(),
            timeout_ms: 1500,
        };
        let resp = run_process_hook_blocking(
            &cfg,
            &ProcessHookRequest {
                op: "enrich",
                window: None,
                target_id: None,
                payload: None,
            },
        )
        .expect("blocking hook should succeed");
        assert_eq!(resp.context_label.as_deref(), Some("Ops / #alerts"));
        assert_eq!(resp.context_key.as_deref(), Some("ops:alerts"));
    }
}
