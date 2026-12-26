//! External app & agent-session adapters (Orca, Antigravity, tmux, and terminal apps).
//!
//! Keeping third-party integrations behind `perception::ContextEnricher` and `SessionAdapter`
//! traits keeps core crates (`perception`, `dictation-core`, `context-engine`, `agent-bus`)
//! completely free of app-specific CLI polling and routing logic.

pub mod antigravity;
pub mod orca;
pub mod terminal_app;
pub mod tmux;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use shared_types::{AgentTargetConfig, AgentTargetKind, ContextSnapshot, DiscoveredSession};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

pub use antigravity::{dispatch_to_managed_antigravity, AntigravityAdapter};
pub use orca::{
    current_cached_orca_pane_target, send_enter_to_orca_pane, OrcaContextEnricher,
    OrcaTerminalAdapter,
};
pub use terminal_app::ActiveTerminalAdapter;
pub use tmux::TmuxPaneAdapter;

/// Pluggable output/session adapter for discovering live external targets and delivering prompts.
#[async_trait]
pub trait SessionAdapter: Send + Sync {
    /// Stable adapter identifier (e.g. `"orca"`, `"tmux"`, `"antigravity"`).
    fn id(&self) -> &'static str;

    /// Returns `true` if this adapter handles the given `AgentTargetKind`.
    fn handles(&self, kind: &AgentTargetKind) -> bool;

    /// Discovers currently available live sessions for this adapter (defaults to empty).
    async fn discover(&self) -> Result<Vec<DiscoveredSession>> {
        Ok(Vec::new())
    }

    /// Delivers a formatted prompt payload to the target specified in `config`.
    async fn dispatch(&self, config: &AgentTargetConfig, payload: &str) -> Result<String>;
}

/// Registers all built-in app-specific context enrichers (currently Orca) with `perception`.
/// Safe to call multiple times (registration is idempotent per adapter ID).
pub fn register_default_context_enrichers() {
    perception::register_context_enricher(Arc::new(OrcaContextEnricher::new()));
}

/// Returns the default ordered list of external session/agent adapters.
pub fn default_session_adapters() -> Vec<Arc<dyn SessionAdapter>> {
    vec![
        Arc::new(OrcaTerminalAdapter),
        Arc::new(TmuxPaneAdapter),
        Arc::new(ActiveTerminalAdapter),
        Arc::new(AntigravityAdapter),
    ]
}

/// Discovers live sessions concurrently across all registered session adapters.
pub async fn discover_live_sessions() -> Vec<DiscoveredSession> {
    let adapters = default_session_adapters();
    let futs = adapters.iter().map(|a| {
        let adapter = Arc::clone(a);
        async move { adapter.discover().await.unwrap_or_default() }
    });
    let mut sessions = Vec::new();
    for mut batch in futures_join_all(futs).await {
        sessions.append(&mut batch);
    }
    sessions
}

async fn futures_join_all<F, T>(futs: impl IntoIterator<Item = F>) -> Vec<T>
where
    F: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    let handles: Vec<_> = futs.into_iter().map(tokio::spawn).collect();
    let mut out = Vec::with_capacity(handles.len());
    for h in handles {
        if let Ok(val) = h.await {
            out.push(val);
        }
    }
    out
}

/// Dispatches a formatted prompt into the adapter matching `config.kind`
/// (`OrcaTerminal`, `TmuxPane`, `ActiveTerminal`, or `ManagedAntigravity`).
pub async fn dispatch_to_adapter(config: &AgentTargetConfig, payload: &str) -> Result<String> {
    for adapter in default_session_adapters() {
        if adapter.handles(&config.kind) {
            return adapter.dispatch(config, payload).await;
        }
    }
    Err(anyhow!(
        "target {:?} is not handled by any registered session adapter",
        config.kind
    ))
}

/// Shared subprocess helper with bounded timeout and `kill_on_drop(true)`.
pub(crate) async fn run_cmd_with_timeout(
    mut cmd: tokio::process::Command,
    timeout: Duration,
    label: &str,
) -> Result<std::process::Output> {
    cmd.kill_on_drop(true);
    let output = tokio::time::timeout(timeout, cmd.output())
        .await
        .map_err(|_| anyhow!("{label} timed out after {}s", timeout.as_secs()))?
        .with_context(|| format!("failed to run {label}"))?;
    Ok(output)
}

/// Formats a spoken/typed prompt bundled with live screen context for delivery into a live agent session.
pub fn format_agent_prompt(
    user_prompt: &str,
    snapshot: Option<&ContextSnapshot>,
    latest_json_path: Option<&Path>,
    include_screenshot_path: bool,
) -> String {
    let mut lines = Vec::new();
    lines.push(user_prompt.trim().to_string());

    if let Some(snap) = snapshot {
        if !snap.redacted {
            let mut meta = Vec::new();
            if !snap.window.app_name.is_empty() {
                meta.push(format!("App: {}", snap.window.app_name));
            }
            if !snap.window.window_title.is_empty() {
                meta.push(format!("Title: {}", snap.window.window_title));
            }
            if let Some(url) = snap.window.url.as_deref() {
                meta.push(format!("URL: {url}"));
            }
            if include_screenshot_path {
                if let Some(img) = snap.screenshot_path.as_deref() {
                    meta.push(format!("Screenshot: {img}"));
                }
            }
            if let Some(json_p) = latest_json_path {
                meta.push(format!("Context JSON: {}", json_p.display()));
            }
            if !meta.is_empty() {
                lines.push(String::new());
                lines.push(format!("[Computer HUD Context | {}]", meta.join(" | ")));
            }
            let snippet = snap.combined_text.trim();
            if !snippet.is_empty() {
                let capped = if snippet.len() > 800 {
                    let mut end = 800;
                    while !snippet.is_char_boundary(end) && end > 0 {
                        end -= 1;
                    }
                    format!("{}...", &snippet[..end])
                } else {
                    snippet.to_string()
                };
                lines.push(format!("Visible excerpt:\n{capped}"));
            }
        }
    }

    lines.join("\n")
}

/// Progressive, pointer-first options for formatting a slim agent brief (~40-80 tokens).
#[derive(Debug, Clone, Default)]
pub struct AgentBriefOptions<'a> {
    pub app_name: Option<&'a str>,
    pub window_title: Option<&'a str>,
    pub url: Option<&'a str>,
    pub context_label: Option<&'a str>,
    pub screenshot_path: Option<&'a str>,
    pub context_json_path: Option<&'a Path>,
    pub flagged_excerpts: &'a [String],
    pub transcript_block: Option<&'a str>,
    pub include_page_header: bool,
}

/// Formats a compact, pointer-first prompt brief for coding agents (Orca, Claude Code, Codex,
/// Antigravity, Cursor, or clipboard paste). Avoids noisy OCR walls by sending only the
/// 1-line page identity, optional window-cropped screenshot path, and optional flagged/transcript lines.
pub fn format_agent_brief(user_prompt: &str, opts: &AgentBriefOptions<'_>) -> String {
    let mut sections: Vec<String> = Vec::new();
    let trimmed = user_prompt.trim();
    if !trimmed.is_empty() {
        sections.push(trimmed.to_string());
    }

    if opts.include_page_header {
        let mut meta = Vec::new();
        if let Some(app) = opts.app_name.map(str::trim).filter(|s| !s.is_empty()) {
            meta.push(format!("App: {app}"));
        }
        if let Some(ctx) = opts.context_label.map(str::trim).filter(|s| !s.is_empty()) {
            if opts.app_name.is_none_or(|a| !a.trim().eq_ignore_ascii_case(ctx)) {
                meta.push(format!("Context: {ctx}"));
            }
        }
        if let Some(title) = opts.window_title.map(str::trim).filter(|s| !s.is_empty()) {
            let dup_app = opts.app_name.is_some_and(|a| a.trim().eq_ignore_ascii_case(title));
            let dup_ctx = opts
                .context_label
                .is_some_and(|c| c.trim().eq_ignore_ascii_case(title));
            if !dup_app && !dup_ctx {
                meta.push(format!("Title: {title}"));
            }
        }
        if let Some(url) = opts.url.map(str::trim).filter(|s| !s.is_empty()) {
            meta.push(format!("URL: {url}"));
        }
        if let Some(img) = opts.screenshot_path.map(str::trim).filter(|s| !s.is_empty()) {
            meta.push(format!("Screenshot: {img}"));
        }
        if let Some(json_p) = opts.context_json_path {
            meta.push(format!("Details: {}", json_p.display()));
        }
        if !meta.is_empty() {
            sections.push(format!("[HUD Context | {}]", meta.join(" | ")));
        }
    }

    let clean_flags: Vec<&str> = opts
        .flagged_excerpts
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if !clean_flags.is_empty() {
        let mut block = String::from("[Flagged Transcript]\n");
        for (idx, item) in clean_flags.iter().enumerate() {
            if idx > 0 {
                block.push('\n');
            }
            block.push_str(&format!("{}. \"{item}\"", idx + 1));
        }
        sections.push(block);
    }

    if let Some(transcript) = opts.transcript_block.map(str::trim).filter(|s| !s.is_empty()) {
        sections.push(format!("[Recording Transcript]\n{transcript}"));
    }

    sections.join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use shared_types::ActiveWindowInfo;
    use uuid::Uuid;

    #[test]
    fn formats_slim_pointer_first_agent_brief() {
        let flags = vec!["Speaker 1: the recording is jittery".to_string()];
        let brief = format_agent_brief(
            "Fix the recording jitter as text is added",
            &AgentBriefOptions {
                app_name: Some("Computer HUD"),
                window_title: Some("Record Mode"),
                url: None,
                context_label: None,
                screenshot_path: Some("/tmp/snap-hud.jpg"),
                context_json_path: None,
                flagged_excerpts: &flags,
                transcript_block: None,
                include_page_header: true,
            },
        );
        assert!(brief.contains("Fix the recording jitter as text is added"));
        assert!(brief.contains("[HUD Context | App: Computer HUD | Title: Record Mode | Screenshot: /tmp/snap-hud.jpg]"));
        assert!(brief.contains("[Flagged Transcript]\n1. \"Speaker 1: the recording is jittery\""));
        assert!(!brief.contains("Visible excerpt:"));

        // Self-contained prompt with header disabled produces pure prompt text
        let pure = format_agent_brief("Write a unit test for dsp.rs", &AgentBriefOptions::default());
        assert_eq!(pure, "Write a unit test for dsp.rs");
    }

    #[test]
    fn formats_agent_prompt_with_screen_context_and_paths() {
        let snap = ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: Utc::now(),
            window: ActiveWindowInfo {
                app_name: "Google Chrome".to_string(),
                window_title: "Localhost Dashboard".to_string(),
                url: Some("http://localhost:5173".to_string()),
                ..Default::default()
            },
            ax_text: None,
            ocr_text: None,
            combined_text: "Card padding looks misaligned".to_string(),
            image_hash: None,
            screenshot_path: Some("/tmp/snap-1.jpg".to_string()),
            screenshot_thumb_base64: None,
            screenshot_mime: Some("image/jpeg".to_string()),
            screenshot_width: Some(1280),
            screenshot_height: Some(720),
            recent_transcripts: Vec::new(),
            redacted: false,
            redaction_reason: None,
            watcher_summary: None,
        };

        let formatted = format_agent_prompt(
            "Fix the card padding",
            Some(&snap),
            Some(Path::new("/tmp/latest.json")),
            true,
        );
        assert!(formatted.contains("Fix the card padding"));
        assert!(formatted.contains("http://localhost:5173"));
        assert!(formatted.contains("/tmp/snap-1.jpg"));
        assert!(formatted.contains("/tmp/latest.json"));
    }
}
