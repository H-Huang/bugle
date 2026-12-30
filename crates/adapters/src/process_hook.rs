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
use std::path::PathBuf;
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
    pub source_dir: Option<PathBuf>,
}

impl ProcessExecConfig {
    pub fn from_runtime(runtime: &AdapterRuntime) -> Option<Self> {
        Self::from_runtime_with_dir(runtime, None)
    }

    pub fn from_runtime_with_dir(
        runtime: &AdapterRuntime,
        source_dir: Option<PathBuf>,
    ) -> Option<Self> {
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
                source_dir,
            }),
            _ => None,
        }
    }
}

/// Async JSON-over-stdio hook invocation (used by `discover`, `dispatch`, `submit`).
/// Sensitive host environment variables stripped before spawning third-party adapter hooks.
const HOST_SECRET_ENV_VARS: &[&str] = &[
    "BUGLE_MCP_TOKEN",
    "COMPUTER_HUD_MCP_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "DEEPGRAM_API_KEY",
    "OPENAI_COMPATIBLE_API_KEY",
    "ANTIGRAVITY_CSRF_TOKEN",
];

#[cfg(unix)]
fn kill_process_group(pid: u32) {
    if pid > 0 && pid <= i32::MAX as u32 {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        const SIGKILL: i32 = 9;
        // SAFETY: Sending SIGKILL to the dedicated process group created via `process_group(0)`
        // before reaping the leader PID prevents orphan shell grandchildren (e.g. `dash -c`).
        unsafe {
            let _ = kill(-(pid as i32), SIGKILL);
        }
    }
}

pub async fn run_process_hook_async(
    cfg: &ProcessExecConfig,
    req: &ProcessHookRequest<'_>,
) -> Result<ProcessHookResponse> {
    let payload = serde_json::to_vec(req).context("failed to serialize process hook request")?;

    let mut cmd = tokio::process::Command::new(&cfg.command);
    for var in HOST_SECRET_ENV_VARS {
        cmd.env_remove(var);
    }
    cmd.args(&cfg.args)
        .envs(
            cfg.env
                .iter()
                .filter(|(k, _)| !hud_sdk::is_blocked_subprocess_env_key(k)),
        )
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }
    if let Some(dir) = &cfg.source_dir {
        cmd.current_dir(dir);
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn adapter process `{}`", cfg.command))?;
    #[cfg(unix)]
    let child_pid = child.id();

    let timeout = Duration::from_millis(cfg.timeout_ms);
    let mut stdin_pipe = child.stdin.take();
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let run_fut = async move {
        let in_fut = async move {
            if let Some(mut stdin) = stdin_pipe.take() {
                let _ = stdin.write_all(&payload).await;
                let _ = stdin.write_all(b"\n").await;
                let _ = stdin.shutdown().await;
            }
        };
        let out_fut = async move {
            let mut buf = Vec::new();
            if let Some(mut out) = stdout_pipe {
                let _ = (&mut out)
                    .take(MAX_HOOK_STDOUT_BYTES)
                    .read_to_end(&mut buf)
                    .await;
                let _ = tokio::io::copy(&mut out, &mut tokio::io::sink()).await;
            }
            buf
        };
        let err_fut = async move {
            let mut buf = Vec::new();
            if let Some(mut err) = stderr_pipe {
                let _ = (&mut err)
                    .take(MAX_HOOK_STDERR_BYTES)
                    .read_to_end(&mut buf)
                    .await;
                let _ = tokio::io::copy(&mut err, &mut tokio::io::sink()).await;
            }
            buf
        };
        let (_, stdout, stderr, status) = tokio::join!(in_fut, out_fut, err_fut, child.wait());
        let status = status?;
        Ok::<_, std::io::Error>((status, stdout, stderr))
    };

    let (status, stdout, stderr) = tokio::time::timeout(timeout, run_fut)
        .await
        .map_err(|_| {
            #[cfg(unix)]
            if let Some(pid) = child_pid {
                kill_process_group(pid);
            }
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

    let mut cmd = std::process::Command::new(&cfg.command);
    for var in HOST_SECRET_ENV_VARS {
        cmd.env_remove(var);
    }
    cmd.args(&cfg.args)
        .envs(
            cfg.env
                .iter()
                .filter(|(k, _)| !hud_sdk::is_blocked_subprocess_env_key(k)),
        )
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    if let Some(dir) = &cfg.source_dir {
        cmd.current_dir(dir);
    }
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn adapter process `{}`", cfg.command))?;

    // Drain stdout/stderr AND feed stdin concurrently on worker threads BEFORE polling the
    // deadline so a stalled child or >64 KB payload can never block outside the timeout budget.
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdin_pipe = child.stdin.take();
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
    let stdin_writer = std::thread::spawn(move || {
        if let Some(mut stdin) = stdin_pipe {
            let _ = stdin.write_all(&payload);
            let _ = stdin.write_all(b"\n");
        }
    });

    let deadline = Instant::now() + Duration::from_millis(cfg.timeout_ms);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    #[cfg(unix)]
                    kill_process_group(child.id());
                    let _ = child.kill();
                    let _ = child.wait();
                    drop((stdin_writer, stdout_reader, stderr_reader));
                    return Err(anyhow!(
                        "adapter process `{}` timed out after {}ms",
                        cfg.command,
                        cfg.timeout_ms
                    ));
                }
                std::thread::sleep(Duration::from_millis(12));
            }
            Err(e) => {
                #[cfg(unix)]
                kill_process_group(child.id());
                let _ = child.kill();
                let _ = child.wait();
                drop((stdin_writer, stdout_reader, stderr_reader));
                return Err(anyhow!("adapter process `{}` wait failed: {e}", cfg.command));
            }
        }
    };

    let _ = stdin_writer.join();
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
            source_dir: None,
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
            source_dir: None,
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

    #[test]
    fn process_hook_blocking_enforces_timeout_on_stalled_large_stdin_and_honors_source_dir() {
        // 1. Stalled child that ignores stdin with >128KB payload must time out cleanly instead of deadlocking.
        let big_payload = "x".repeat(160 * 1024);
        let stall_cfg = ProcessExecConfig {
            command: "/bin/sh".to_string(),
            args: vec!["-c".to_string(), "sleep 5".to_string()],
            env: HashMap::new(),
            timeout_ms: 80,
            source_dir: None,
        };
        let started = Instant::now();
        let res = run_process_hook_blocking(
            &stall_cfg,
            &ProcessHookRequest {
                op: "enrich",
                window: None,
                target_id: None,
                payload: Some(&big_payload),
            },
        );
        assert!(res.is_err());
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "blocking hook should respect timeout even with >64KB payload"
        );

        // 2. source_dir sets current working directory.
        let tmp = std::env::temp_dir().join(format!("hud-hook-dir-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let cwd_cfg = ProcessExecConfig {
            command: "/bin/sh".to_string(),
            args: vec![
                "-c".to_string(),
                r#"cat >/dev/null; printf '{"contextLabel":"%s"}' "$(basename "$PWD")""#.to_string(),
            ],
            env: HashMap::new(),
            timeout_ms: 1500,
            source_dir: Some(tmp.clone()),
        };
        let resp = run_process_hook_blocking(
            &cwd_cfg,
            &ProcessHookRequest {
                op: "enrich",
                window: None,
                target_id: None,
                payload: None,
            },
        )
        .expect("cwd hook should succeed");
        assert_eq!(
            resp.context_label.as_deref(),
            tmp.file_name().and_then(|n| n.to_str())
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn process_hook_async_drains_large_stderr_without_deadlocking_or_sigpipe() {
        let cfg = ProcessExecConfig {
            command: "/bin/sh".to_string(),
            args: vec![
                "-c".to_string(),
                // Emit ~256 KiB of stderr (well above MAX_HOOK_STDERR_BYTES and OS pipe buffer)
                // then write valid JSON to stdout and exit 0.
                r#"cat >/dev/null; dd if=/dev/zero bs=1024 count=256 2>/dev/null | tr '\0' 'e' >&2; printf '{"contextLabel":"Drained OK"}'"#.to_string(),
            ],
            env: HashMap::new(),
            timeout_ms: 4_000,
            source_dir: None,
        };
        let resp = run_process_hook_async(
            &cfg,
            &ProcessHookRequest {
                op: "enrich",
                window: None,
                target_id: None,
                payload: None,
            },
        )
        .await
        .expect("async hook should drain excess stderr without deadlock or SIGPIPE");
        assert_eq!(resp.context_label.as_deref(), Some("Drained OK"));
    }
}
