use crate::SessionAdapter;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use shared_types::{AgentTargetConfig, AgentTargetKind, DiscoveredSession};

pub struct ActiveTerminalAdapter;

#[async_trait]
impl SessionAdapter for ActiveTerminalAdapter {
    fn id(&self) -> &'static str {
        "active-terminal"
    }

    fn handles(&self, kind: &AgentTargetKind) -> bool {
        *kind == AgentTargetKind::ActiveTerminal
    }

    async fn discover(&self) -> Result<Vec<DiscoveredSession>> {
        let running = tokio::task::spawn_blocking(|| {
            perception::detect_running_terminal_apps(perception::KNOWN_TERMINAL_APPS)
        })
        .await
        .unwrap_or_default();

        let platform_prefix = if cfg!(target_os = "macos") {
            "Terminal App"
        } else {
            "Terminal"
        };
        let sessions = running
            .into_iter()
            .map(|app| DiscoveredSession {
                id: app.clone(),
                kind: AgentTargetKind::ActiveTerminal,
                label: format!("{platform_prefix}: {app}"),
                worktree_path: None,
                branch: None,
                agent_identity: None,
                connected: true,
            })
            .collect();
        Ok(sessions)
    }

    async fn dispatch(&self, config: &AgentTargetConfig, payload: &str) -> Result<String> {
        dispatch_macos_terminal(
            config
                .terminal_app_name
                .as_deref()
                .unwrap_or("Terminal"),
            payload,
            config.auto_submit,
        )
        .await
    }
}

async fn dispatch_macos_terminal(
    app_name: &str,
    payload: &str,
    auto_submit: bool,
) -> Result<String> {
    #[cfg(target_os = "macos")]
    {
        use crate::run_cmd_with_timeout;
        use anyhow::Context;
        use std::time::Duration;
        use tokio::io::AsyncWriteExt;

        // Put payload on pasteboard via pbcopy, activate target terminal, send Cmd+V (+ Return)
        let mut pb_cmd = tokio::process::Command::new("pbcopy");
        pb_cmd.stdin(std::process::Stdio::piped()).kill_on_drop(true);
        let mut pb = pb_cmd.spawn().context("failed to spawn pbcopy")?;
        let pb_status = tokio::time::timeout(Duration::from_secs(5), async {
            if let Some(mut stdin) = pb.stdin.take() {
                stdin.write_all(payload.as_bytes()).await?;
                stdin.shutdown().await?;
            }
            pb.wait().await
        })
        .await
        .map_err(|_| anyhow!("pbcopy timed out"))?
        .context("failed to write/wait for pbcopy")?;
        if !pb_status.success() {
            return Err(anyhow!("pbcopy exited with status {pb_status}"));
        }

        // Pass app_name via argv so quotes/backslashes can never inject AppleScript.
        let script = if auto_submit {
            "on run argv\nset targetApp to item 1 of argv\ntell application targetApp to activate\ndelay 0.15\ntell application \"System Events\"\nkeystroke \"v\" using command down\ndelay 0.1\nkey code 36\nend tell\nend run"
        } else {
            "on run argv\nset targetApp to item 1 of argv\ntell application targetApp to activate\ndelay 0.15\ntell application \"System Events\"\nkeystroke \"v\" using command down\nend tell\nend run"
        };
        let mut osa_cmd = tokio::process::Command::new("osascript");
        osa_cmd.args(["-e", script, "--", app_name]);
        let out = run_cmd_with_timeout(
            osa_cmd,
            Duration::from_secs(10),
            "osascript for terminal paste",
        )
        .await?;
        if !out.status.success() {
            return Err(anyhow!(
                "AppleScript paste failed (check Accessibility permission): {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        Ok(format!("Pasted prompt into macOS `{app_name}`"))
    }

    #[cfg(not(target_os = "macos"))]
    {
        let text = payload.to_string();
        let ok = tokio::task::spawn_blocking(move || {
            if !perception::copy_text_to_clipboard_transient_native(&text) {
                return false;
            }
            perception::paste_into_focused_app(None, auto_submit)
        })
        .await
        .unwrap_or(false);
        if ok {
            Ok(format!("Pasted prompt into `{app_name}`"))
        } else {
            Err(anyhow!(
                "Could not paste into `{app_name}` on this OS (on Linux, install xdotool for X11 or wtype/ydotool for Wayland, or use tmux/Orca)"
            ))
        }
    }
}
