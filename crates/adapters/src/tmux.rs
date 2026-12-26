use crate::{run_cmd_with_timeout, SessionAdapter};
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use shared_types::{AgentTargetConfig, AgentTargetKind, DiscoveredSession};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

fn find_tmux_bin() -> PathBuf {
    static DETECTED: OnceLock<PathBuf> = OnceLock::new();
    DETECTED
        .get_or_init(|| {
            for candidate in [
                "/opt/homebrew/bin/tmux",
                "/usr/local/bin/tmux",
                "/usr/bin/tmux",
            ] {
                let p = PathBuf::from(candidate);
                if p.exists() {
                    return p;
                }
            }
            PathBuf::from("tmux")
        })
        .clone()
}

pub struct TmuxPaneAdapter;

#[async_trait]
impl SessionAdapter for TmuxPaneAdapter {
    fn id(&self) -> &'static str {
        "tmux"
    }

    fn handles(&self, kind: &AgentTargetKind) -> bool {
        *kind == AgentTargetKind::TmuxPane
    }

    async fn discover(&self) -> Result<Vec<DiscoveredSession>> {
        let mut cmd = tokio::process::Command::new(find_tmux_bin());
        cmd.args([
            "list-panes",
            "-a",
            "-F",
            "#{pane_id}\t#{session_name}:#{window_index}.#{pane_index}\t#{pane_current_command}\t#{pane_current_path}\t#{pane_title}",
        ]);
        let output = run_cmd_with_timeout(cmd, Duration::from_secs(5), "`tmux list-panes`").await?;

        if !output.status.success() {
            return Ok(Vec::new());
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut out = Vec::new();
        for line in stdout.lines() {
            let parts: Vec<&str> = line.splitn(5, '\t').collect();
            if parts.len() < 4 {
                continue;
            }
            let pane_id = parts[0].trim();
            let display_target = parts[1].trim();
            let cmd_name = parts[2].trim();
            let path = parts[3].trim();
            out.push(DiscoveredSession {
                id: pane_id.to_string(),
                kind: AgentTargetKind::TmuxPane,
                label: format!("tmux {display_target} ({cmd_name})"),
                worktree_path: Some(path.to_string()),
                branch: None,
                agent_identity: if cmd_name.contains("agy")
                    || cmd_name.contains("claude")
                    || cmd_name.contains("codex")
                {
                    Some(cmd_name.to_string())
                } else {
                    None
                },
                connected: true,
            });
        }
        Ok(out)
    }

    async fn dispatch(&self, config: &AgentTargetConfig, payload: &str) -> Result<String> {
        let target = config
            .tmux_target
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| anyhow!("no tmux pane configured (e.g. main:0.0)"))?;

        let tmux_bin = find_tmux_bin();
        let buf_name = format!("hud-{}", uuid::Uuid::new_v4());
        let mut set_cmd = tokio::process::Command::new(&tmux_bin);
        set_cmd.args(["set-buffer", "-b", &buf_name, "--", payload]);
        let set_buf =
            run_cmd_with_timeout(set_cmd, Duration::from_secs(10), "`tmux set-buffer`").await?;
        if !set_buf.status.success() {
            return Err(anyhow!(
                "tmux set-buffer failed: {}",
                String::from_utf8_lossy(&set_buf.stderr)
            ));
        }

        // Use `-p` (bracketed paste) and `-d` (delete buffer after paste) so embedded
        // newlines in scraped screen text don't execute as shell commands.
        let mut paste_cmd = tokio::process::Command::new(&tmux_bin);
        paste_cmd.args(["paste-buffer", "-d", "-p", "-b", &buf_name, "-t", target]);
        let paste =
            run_cmd_with_timeout(paste_cmd, Duration::from_secs(10), "`tmux paste-buffer`").await;
        let paste = match paste {
            Ok(out) if out.status.success() => out,
            other => {
                let mut del_cmd = tokio::process::Command::new(&tmux_bin);
                del_cmd.args(["delete-buffer", "-b", &buf_name]);
                let _ = run_cmd_with_timeout(
                    del_cmd,
                    Duration::from_secs(5),
                    "`tmux delete-buffer`",
                )
                .await;
                match other {
                    Ok(out) => {
                        return Err(anyhow!(
                            "tmux paste-buffer failed: {}",
                            String::from_utf8_lossy(&out.stderr)
                        ));
                    }
                    Err(e) => return Err(e),
                }
            }
        };
        let _ = paste;

        if config.auto_submit {
            // Allow interactive TUI agents (Claude Code, Codex, etc.) time to finish
            // processing the bracketed-paste closing escape sequence before receiving Enter.
            tokio::time::sleep(Duration::from_millis(80)).await;
            let mut enter_cmd = tokio::process::Command::new(&tmux_bin);
            enter_cmd.args(["send-keys", "-t", target, "Enter"]);
            let enter_out =
                run_cmd_with_timeout(enter_cmd, Duration::from_secs(10), "`tmux send-keys`")
                    .await?;
            if !enter_out.status.success() {
                return Err(anyhow!(
                    "tmux send-keys Enter failed: {}",
                    String::from_utf8_lossy(&enter_out.stderr)
                ));
            }
        }
        Ok(format!("Delivered prompt to tmux pane `{target}`"))
    }
}
