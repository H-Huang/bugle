//! External app & agent-session adapters (Orca, Antigravity, tmux, and terminal apps).
//!
//! Keeping third-party integrations behind `perception::ContextEnricher` and `SessionAdapter`
//! traits keeps core crates (`perception`, `dictation-core`, `context-engine`, `agent-bus`)
//! completely free of app-specific CLI polling and routing logic.

pub mod agent_sessions;
pub mod antigravity;
pub mod builtin_manifests;
pub mod enricher;
pub mod orca;
pub mod process_hook;
pub mod terminal_app;
pub mod tmux;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use hud_sdk::{AdapterCapability, AdapterRegistry, AdapterSubmitKey};
use shared_types::{
    ActiveWindowInfo, AgentTargetConfig, AgentTargetKind, ContextSnapshot, DiscoveredSession,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

pub use agent_sessions::{
    advance_external_agent_phase, is_session_covered_by_orca, list_external_agent_sessions,
    ExternalAgentKind, ExternalAgentPhase, ExternalAgentSession,
};
pub use antigravity::{dispatch_to_managed_antigravity, AntigravityAdapter};
pub use builtin_manifests::builtin_adapter_manifests;
pub use enricher::AdapterRegistryEnricher;
pub use orca::{
    activate_orca_worktree, classify_orca_terminal_tail,
    classify_orca_terminal_tail as classify_agent_output, current_cached_orca_pane_target,
    list_orca_agents, list_orca_terminals, parse_orca_agent_list, read_orca_terminal_tail,
    resolve_active_orca_terminal_info, resolve_orca_terminal_info, send_enter_to_orca_pane,
    switch_to_orca_terminal, text_asks_blocking_question, wait_for_orca_terminal_idle,
    OrcaAgentSession, OrcaContextEnricher, OrcaTerminalAdapter, OrcaTerminalInfo, OrcaWaitOutcome,
};
pub use process_hook::{
    run_process_hook_async, run_process_hook_blocking, ProcessExecConfig, ProcessHookRequest,
    ProcessHookResponse,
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

/// Initializes an `AdapterRegistry` populated with all built-in adapter manifests plus
/// any user-installed manifests discovered in `adapters_dir`.
pub fn init_adapter_registry(
    adapters_dir: PathBuf,
    enabled_ids: &[String],
    disabled_ids: &[String],
) -> Arc<AdapterRegistry> {
    init_adapter_registry_inner(adapters_dir, enabled_ids, disabled_ids, None)
}

/// Initializes an `AdapterRegistry` while enforcing SHA-256 manifest hash pinning on
/// disk-installed adapters against `approved_hashes`.
pub fn init_adapter_registry_verified(
    adapters_dir: PathBuf,
    enabled_ids: &[String],
    disabled_ids: &[String],
    approved_hashes: &std::collections::HashMap<String, String>,
) -> Arc<AdapterRegistry> {
    init_adapter_registry_inner(
        adapters_dir,
        enabled_ids,
        disabled_ids,
        Some(approved_hashes),
    )
}

fn init_adapter_registry_inner(
    adapters_dir: PathBuf,
    enabled_ids: &[String],
    disabled_ids: &[String],
    approved_hashes: Option<&std::collections::HashMap<String, String>>,
) -> Arc<AdapterRegistry> {
    let registry = Arc::new(AdapterRegistry::new(adapters_dir));
    for manifest in builtin_adapter_manifests() {
        let id = manifest.id.clone();
        if let Err(err) = registry.register_builtin(manifest) {
            tracing::warn!(adapter = %id, error = %err, "failed to register builtin adapter");
            continue;
        }
        if disabled_ids.iter().any(|d| d == &id) {
            let _ = registry.set_enabled(&id, false);
        }
    }
    let enabled_set: std::collections::HashSet<String> = enabled_ids.iter().cloned().collect();
    let disabled_set: std::collections::HashSet<String> = disabled_ids.iter().cloned().collect();
    let res = match approved_hashes {
        Some(hashes) => registry.reload_from_disk_verified(&enabled_set, &disabled_set, hashes),
        None => registry.reload_from_disk(&enabled_set, &disabled_set),
    };
    if let Err(err) = res {
        tracing::warn!(error = %err, "failed to load disk adapters on startup");
    }
    registry
}

/// Registers both built-in native enrichers (`OrcaContextEnricher`) and the extensible
/// `AdapterRegistryEnricher` (declarative regex templates + Tier 2 process hooks).
pub fn register_adapter_enrichers(registry: Arc<AdapterRegistry>) {
    perception::register_context_enricher(Arc::new(OrcaContextEnricher::new()));
    perception::register_context_enricher(Arc::new(AdapterRegistryEnricher::new(registry)));
}

/// Attempts an adapter-specific submit (`AdapterSubmitKey::AdapterCustom`) for `win`:
/// - For built-in `"orca"`, submits via `send_enter_to_orca_pane` when a cached pane target exists.
/// - For Tier 2 `Process` adapters declaring `AdapterCapability::InputSubmit`, invokes `op: "submit"`.
///
/// Returns `Some(true)` if delivered, `Some(false)` if a custom adapter attempted delivery and failed,
/// or `None` if the resolved adapter uses standard OS keystroke submission (`Enter`/`CmdEnter`).
pub async fn dispatch_submit_via_adapter(
    registry: &AdapterRegistry,
    win: &ActiveWindowInfo,
    cached_orca_pane: Option<(&str, Option<&str>)>,
) -> Option<bool> {
    let resolved = registry.resolve(win);
    if resolved.submit.submit_key != AdapterSubmitKey::AdapterCustom {
        return None;
    }

    if resolved.adapter_id == "orca" && matches!(resolved.runtime, hud_sdk::AdapterRuntime::Builtin)
    {
        if let Some((wt_id, pane_key)) = cached_orca_pane {
            return Some(send_enter_to_orca_pane(wt_id, pane_key).await);
        }
        if let Some((wt_id, pane_key)) = win
            .context_key
            .as_deref()
            .and_then(orca::parse_orca_pane_from_context_key)
        {
            return Some(send_enter_to_orca_pane(&wt_id, pane_key.as_deref()).await);
        }
        return Some(false);
    }

    if resolved
        .capabilities
        .contains(&AdapterCapability::InputSubmit)
    {
        if let Some(cfg) = ProcessExecConfig::from_runtime_with_dir(
            &resolved.runtime,
            resolved.source_dir.as_deref().map(std::path::PathBuf::from),
        ) {
            let res = run_process_hook_async(
                &cfg,
                &ProcessHookRequest {
                    op: "submit",
                    window: Some(win),
                    target_id: None,
                    payload: None,
                },
            )
            .await;
            return match res {
                Ok(resp) => {
                    registry.set_last_error(&resolved.adapter_id, None);
                    Some(resp.ok.unwrap_or(true))
                }
                Err(err) => {
                    tracing::warn!(
                        adapter = %resolved.adapter_id,
                        error = %err,
                        "process adapter submit hook failed"
                    );
                    registry.set_last_error(&resolved.adapter_id, Some(err.to_string()));
                    Some(false)
                }
            };
        }
    }

    None
}

/// Discovers live sessions across all built-in session adapters plus any enabled Tier 2
/// `Process` adapters declaring `AdapterCapability::SessionDiscover`.
pub async fn discover_live_sessions_with_registry(
    registry: &AdapterRegistry,
) -> Vec<DiscoveredSession> {
    let mut sessions = discover_live_sessions().await;
    let process_adapters: Vec<(String, ProcessExecConfig)> = registry
        .list()
        .into_iter()
        .filter(|a| {
            a.enabled
                && a.manifest
                    .capabilities
                    .contains(&AdapterCapability::SessionDiscover)
        })
        .filter_map(|a| {
            ProcessExecConfig::from_runtime_with_dir(
                &a.manifest.runtime,
                a.source_dir.map(std::path::PathBuf::from),
            )
            .map(|cfg| (a.manifest.id, cfg))
        })
        .collect();

    if process_adapters.is_empty() {
        return sessions;
    }

    let futs = process_adapters.into_iter().map(|(id, cfg)| async move {
        let res = run_process_hook_async(
            &cfg,
            &ProcessHookRequest {
                op: "discover",
                window: None,
                target_id: None,
                payload: None,
            },
        )
        .await;
        match res {
            Ok(resp) => resp.sessions,
            Err(err) => {
                tracing::debug!(adapter = %id, error = %err, "process adapter session discover failed");
                Vec::new()
            }
        }
    });
    for mut batch in futures_join_all(futs).await {
        sessions.append(&mut batch);
    }
    sessions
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
                lines.push(format!("[{} Context | {}]", shared_types::brand::APP_NAME, meta.join(" | ")));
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

    #[test]
    fn builtin_adapter_registry_resolves_all_core_app_categories() {
        let tmp = std::env::temp_dir().join(format!("hud-adapters-lib-{}", Uuid::new_v4()));
        let reg = init_adapter_registry(tmp, &[], &[]);

        // Orca -> built-in coding agent with AdapterCustom submit
        let orca = reg.resolve(&ActiveWindowInfo {
            app_name: "Orca".to_string(),
            ..Default::default()
        });
        assert_eq!(orca.adapter_id, "orca");
        assert!(orca.submit.auto_submit_allowed);
        assert_eq!(orca.submit.submit_key, AdapterSubmitKey::AdapterCustom);

        // Slack desktop -> extracts channel & workspace, blocks auto-submit
        let slack = reg.resolve(&ActiveWindowInfo {
            app_name: "Slack".to_string(),
            window_title: "#eng-hud - Acme Corp - Slack".to_string(),
            ..Default::default()
        });
        assert_eq!(slack.adapter_id, "slack");
        assert!(!slack.submit.auto_submit_allowed);
        assert_eq!(
            slack.matched_context_label.as_deref(),
            Some("Acme Corp / #eng-hud")
        );

        // Google Meet inside Chrome -> Meeting adapter beats generic Browser
        let meet = reg.resolve(&ActiveWindowInfo {
            app_name: "Google Chrome".to_string(),
            window_title: "Meet - abc-defg-hij".to_string(),
            url: Some("https://meet.google.com/abc-defg-hij".to_string()),
            ..Default::default()
        });
        assert_eq!(meet.adapter_id, "meeting");
        assert_eq!(
            meet.voice.default_route,
            hud_sdk::AdapterVoiceRoute::MeetingMic
        );

        // Raw Ghostty shell -> Terminal (CommandTranslate, Ask HUD, no auto-submit!)
        let term = reg.resolve(&ActiveWindowInfo {
            app_name: "Ghostty".to_string(),
            window_title: "zsh — ~/mycode/computer-hud".to_string(),
            ..Default::default()
        });
        assert_eq!(term.adapter_id, "terminal");
        assert_eq!(
            term.voice.speech_mode,
            hud_sdk::AdapterSpeechMode::CommandTranslate
        );
        assert_eq!(term.voice.default_route, hud_sdk::AdapterVoiceRoute::Ask);
        assert!(!term.voice.always_on_eligible);
        assert!(!term.submit.auto_submit_allowed);

        // Ghostty running Claude Code -> Terminal Coding Agent (NaturalLanguage + AutoSubmit!)
        let term_agent = reg.resolve(&ActiveWindowInfo {
            app_name: "Ghostty".to_string(),
            window_title: "claude — computer-hud".to_string(),
            ..Default::default()
        });
        assert_eq!(term_agent.adapter_id, "terminal-agent");
        assert_eq!(term_agent.category, hud_sdk::AdapterCategory::CodingAgent);
        assert_eq!(
            term_agent.voice.speech_mode,
            hud_sdk::AdapterSpeechMode::NaturalLanguage
        );
        assert!(term_agent.voice.always_on_eligible);
        assert!(term_agent.submit.auto_submit_allowed);

        // Ghostty with folder window title but `claude` child process -> Terminal Coding Agent!
        let term_agent_proc = reg.resolve(&ActiveWindowInfo {
            app_name: "Ghostty".to_string(),
            bundle_id: Some("com.mitchellh.ghostty".to_string()),
            window_title: "~/mycode/computer-hud".to_string(),
            active_child_process: Some("claude".to_string()),
            ..Default::default()
        });
        assert_eq!(term_agent_proc.adapter_id, "terminal-agent");
        assert!(term_agent_proc.submit.auto_submit_allowed);

        // Ghostty with folder window title and `zsh` child process -> stays raw Terminal!
        let term_shell_proc = reg.resolve(&ActiveWindowInfo {
            app_name: "Ghostty".to_string(),
            bundle_id: Some("com.mitchellh.ghostty".to_string()),
            window_title: "~/mycode/computer-hud".to_string(),
            active_child_process: Some("zsh".to_string()),
            ..Default::default()
        });
        assert_eq!(term_shell_proc.adapter_id, "terminal");
        assert!(!term_shell_proc.submit.auto_submit_allowed);

        // Chrome watching YouTube -> Video & Learning (Media, prefers Transcript drawer)
        let youtube = reg.resolve(&ActiveWindowInfo {
            app_name: "Google Chrome".to_string(),
            bundle_id: Some("com.google.Chrome".to_string()),
            window_title: "Rust Async Deep Dive - YouTube".to_string(),
            url: Some("https://www.youtube.com/watch?v=abc123".to_string()),
            ..Default::default()
        });
        assert_eq!(youtube.adapter_id, "video-learning");
        assert_eq!(youtube.category, hud_sdk::AdapterCategory::Media);
        assert!(youtube.hud.prefer_transcript_drawer);
        assert_eq!(youtube.voice.default_route, hud_sdk::AdapterVoiceRoute::Ask);
        assert!(!youtube.submit.auto_submit_allowed);

        // Cursor -> AI Chat & Coding Agent (AutoSubmit)
        let cursor = reg.resolve(&ActiveWindowInfo {
            app_name: "Cursor".to_string(),
            ..Default::default()
        });
        assert_eq!(cursor.adapter_id, "ai-chat-agent");
        assert!(cursor.submit.auto_submit_allowed);

        // VS Code focused inside Copilot Chat -> IDE AI Chat & Assistant (AutoSubmit!)
        let vscode_chat = reg.resolve(&ActiveWindowInfo {
            app_name: "Visual Studio Code".to_string(),
            bundle_id: Some("com.microsoft.VSCode".to_string()),
            window_title: "main.rs — computer-hud".to_string(),
            focused_element_role: Some("AXTextArea".to_string()),
            focused_element_label: Some("Ask Copilot · chat-input".to_string()),
            ..Default::default()
        });
        assert_eq!(vscode_chat.adapter_id, "code-editor-chat");
        assert!(vscode_chat.submit.auto_submit_allowed);
        assert_eq!(
            vscode_chat.voice.default_route,
            hud_sdk::AdapterVoiceRoute::Type
        );

        // VS Code focused in a code buffer (even one named chat.rs) -> Code Editor (Disabled!)
        let vscode = reg.resolve(&ActiveWindowInfo {
            app_name: "Visual Studio Code".to_string(),
            bundle_id: Some("com.microsoft.VSCode".to_string()),
            window_title: "chat.rs — computer-hud".to_string(),
            focused_element_role: Some("AXTextArea".to_string()),
            focused_element_label: Some("chat.rs · monaco-editor".to_string()),
            ..Default::default()
        });
        assert_eq!(vscode.adapter_id, "code-editor");
        assert!(!vscode.submit.auto_submit_allowed);
        assert_eq!(
            vscode.submit.effective_submit_mode(),
            hud_sdk::AdapterSubmitMode::Disabled
        );

        // GitHub PR in Chrome -> Code Review (CmdEnter + KeywordOnly)
        let gh = reg.resolve(&ActiveWindowInfo {
            app_name: "Google Chrome".to_string(),
            url: Some("https://github.com/acme/repo/pull/42".to_string()),
            ..Default::default()
        });
        assert_eq!(gh.adapter_id, "code-review");
        assert_eq!(gh.submit.submit_key, AdapterSubmitKey::CmdEnter);
        assert_eq!(
            gh.submit.effective_submit_mode(),
            hud_sdk::AdapterSubmitMode::KeywordOnly
        );

        // Spotify -> System Utility (silent, no ambient suggestions, no voice)
        let spotify = reg.resolve(&ActiveWindowInfo {
            app_name: "Spotify".to_string(),
            ..Default::default()
        });
        assert_eq!(spotify.adapter_id, "system-utility");
        assert!(!spotify.hud.ambient_suggestions);
        assert_eq!(
            spotify.voice.speech_mode,
            hud_sdk::AdapterSpeechMode::Disabled
        );

        // Regular Chrome page -> Browser
        let chrome = reg.resolve(&ActiveWindowInfo {
            app_name: "Google Chrome".to_string(),
            url: Some("https://docs.rs/tokio".to_string()),
            ..Default::default()
        });
        assert_eq!(chrome.adapter_id, "browser");
        assert!(chrome.context.prefer_ocr_over_ax);

        // Unknown desktop app -> Generic fallback
        let other = reg.resolve(&ActiveWindowInfo {
            app_name: "Preview".to_string(),
            ..Default::default()
        });
        assert_eq!(other.adapter_id, "generic");
    }

    #[test]
    fn claude_and_chatgpt_desktop_and_web_resolve_to_ai_chat_agent() {
        let tmp = std::env::temp_dir().join(format!(
            "hud-adapters-ai-chat-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let reg = init_adapter_registry(tmp.clone(), &[], &[]);
        let _ = std::fs::remove_dir_all(&tmp);
        let cases = [
            ActiveWindowInfo {
                app_name: "Claude".to_string(),
                bundle_id: Some("com.anthropic.claudefordesktop".to_string()),
                ..Default::default()
            },
            ActiveWindowInfo {
                app_name: "ChatGPT".to_string(),
                bundle_id: Some("com.openai.chat".to_string()),
                ..Default::default()
            },
            ActiveWindowInfo {
                app_name: "ChatGPT".to_string(),
                bundle_id: Some("com.openai.codex".to_string()),
                ..Default::default()
            },
            ActiveWindowInfo {
                app_name: "Google Chrome".to_string(),
                url: Some("https://claude.ai/new".to_string()),
                ..Default::default()
            },
            ActiveWindowInfo {
                app_name: "Google Chrome".to_string(),
                url: Some("https://chatgpt.com/c/abc123".to_string()),
                ..Default::default()
            },
            ActiveWindowInfo {
                app_name: "Safari".to_string(),
                url: Some("https://chat.openai.com/chat".to_string()),
                ..Default::default()
            },
        ];

        for win in &cases {
            let resolved = reg.resolve(win);
            assert_eq!(
                resolved.adapter_id, "ai-chat-agent",
                "expected ai-chat-agent for app={} url={:?}",
                win.app_name, win.url
            );
            assert!(resolved.voice.always_on_eligible);
            assert!(resolved.submit.auto_submit_allowed);
            assert_eq!(resolved.submit.submit_key, AdapterSubmitKey::Enter);
            assert!(resolved.submit.accelerate_on_switch);
        }
    }

    #[test]
    fn privacy_blocked_apps_resolve_to_system_utility() {
        let tmp = std::env::temp_dir().join(format!(
            "hud-adapters-privacy-blocked-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let reg = init_adapter_registry(tmp.clone(), &[], &[]);
        let _ = std::fs::remove_dir_all(&tmp);

        let blocked_apps = shared_types::PrivacyConfig::default().blocked_apps;
        assert!(!blocked_apps.is_empty());

        for app_name in &blocked_apps {
            let resolved = reg.resolve(&ActiveWindowInfo {
                app_name: app_name.clone(),
                ..Default::default()
            });
            assert_eq!(
                resolved.adapter_id, "system-utility",
                "expected system-utility for PrivacyConfig blocked app '{app_name}'"
            );
            assert!(resolved.context.ignore_audio_capture);
            assert!(!resolved.hud.ambient_suggestions);
            assert!(resolved.hud.prefer_collapsed);
            assert_eq!(
                resolved.voice.speech_mode,
                hud_sdk::AdapterSpeechMode::Disabled
            );
            assert!(!resolved.voice.always_on_eligible);
            assert!(!resolved.submit.auto_submit_allowed);
            assert_eq!(
                resolved.submit.effective_submit_mode(),
                hud_sdk::AdapterSubmitMode::Disabled
            );
        }
    }
}
