pub mod adapters;
pub mod leases;
pub mod registry;
pub mod tokens;

pub use adapters::{
    adapter_manifest_security_hash, starter_custom_adapter_json, url_matches_pattern,
    AdapterActionSpec, AdapterBriefFormat, AdapterCapability, AdapterCategory,
    AdapterContextPolicy, AdapterHudPolicy, AdapterManifest, AdapterMatchRule, AdapterPromptStyle,
    AdapterRegistry, AdapterRuntime, AdapterSource, AdapterSpeechMode, AdapterSubmitKey,
    AdapterSubmitMode, AdapterSubmitPolicy, AdapterVoicePolicy, AdapterVoiceRoute,
    InstalledAdapter, ResolvedAdapter,
};
pub use leases::{
    AudioStreamKind, LeaseTransition, TranscriptionLeaseInfo, TranscriptionLeaseManager,
    TranscriptionLeaseRequest,
};
pub use registry::{
    render_prompt_template, starter_action_items_tool_json, PromptTemplateVars, ToolRegistry,
};
pub use tokens::{ToolPrincipal, ToolTokenStore};

use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use shared_types::{ContextSnapshot, HudCard, HudEvent, TranscriptSegment};
use std::collections::HashMap;
use tokio::sync::broadcast;

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Computes a canonical SHA-256 fingerprint covering the security-sensitive execution surface
/// of a `ToolManifest`: `id`, `runtime` (with sorted `env` keys), sorted `capabilities`,
/// and declarative prompt/input/output specs. Benign metadata (such as `description` or
/// JSON whitespace/key ordering) does not alter the digest, whereas changing `Declarative`
/// to `Process`, altering `command`/`args`/`env`, escalating `capabilities`, or tampering
/// with a prompt immediately invalidates prior approval.
pub fn tool_manifest_security_hash(manifest: &ToolManifest) -> String {
    use std::collections::BTreeMap;

    let mut caps: Vec<String> = manifest
        .capabilities
        .iter()
        .filter_map(|c| serde_json::to_string(c).ok())
        .collect();
    caps.sort();
    caps.dedup();

    let canonical_runtime = match &manifest.runtime {
        ToolRuntime::Builtin => serde_json::json!({ "type": "builtin" }),
        ToolRuntime::Declarative => serde_json::json!({ "type": "declarative" }),
        ToolRuntime::External => serde_json::json!({ "type": "external" }),
        ToolRuntime::Process { command, args, env } => {
            let sorted_env: BTreeMap<&String, &String> = env.iter().collect();
            serde_json::json!({
                "type": "process",
                "command": command,
                "args": args,
                "env": sorted_env,
            })
        }
    };

    let payload = serde_json::json!({
        "v": 1,
        "id": manifest.id,
        "runtime": canonical_runtime,
        "capabilities": caps,
        "declarative": manifest.declarative,
    });
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    sha256_hex(&bytes)
}

/// Returns `true` for environment variable names that must never be supplied by untrusted
/// `tool.json` / `adapter.json` manifests when spawning subprocesses (dynamic-linker injection,
/// shell/runtime startup hooks, and host bus control variables).
pub fn is_blocked_subprocess_env_key(key: &str) -> bool {
    let upper = key.trim().to_ascii_uppercase();
    if upper.is_empty() {
        return true;
    }
    if upper.starts_with("DYLD_") || upper.starts_with("LD_") || upper.starts_with("_RLD_") {
        return true;
    }
    matches!(
        upper.as_str(),
        "IFS"
            | "BASH_ENV"
            | "ENV"
            | "ZDOTDIR"
            | "NODE_OPTIONS"
            | "PYTHONSTARTUP"
            | "PYTHONPATH"
            | "RUBYOPT"
            | "PERL5OPT"
            | "JAVA_TOOL_OPTIONS"
            | "_JAVA_OPTIONS"
            | "GCONV_PATH"
            | "LOCPATH"
            | "HOSTALIASES"
            | "BUGLE_MCP_TOKEN"
            | "BUGLE_TOOL_TOKEN"
            | "BUGLE_BUS_URL"
            | "BUGLE_TOOL_ID"
            | "COMPUTER_HUD_MCP_TOKEN"
            | "COMPUTER_HUD_TOOL_TOKEN"
            | "COMPUTER_HUD_BUS_URL"
            | "COMPUTER_HUD_TOOL_ID"
    )
}

/// Explicit capability scopes declared by a tool in its manifest.
///
/// Enforced on both in-process declarative tools and out-of-process `agent-bus` tools via
/// per-tool scoped bearer tokens.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ToolCapability {
    TranscriptRead,
    TranscriptionLease,
    ScreenOcr,
    ScreenCapture,
    MemorySearch,
    LlmStream,
    InputType,
    AgentDispatch,
    UiCards,
}

impl ToolCapability {
    pub fn is_sensitive(self) -> bool {
        matches!(
            self,
            Self::ScreenCapture | Self::InputType | Self::TranscriptionLease | Self::AgentDispatch
        )
    }
}

/// Declarative UI surfaces where an installed tool can appear in the HUD shell.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum UiSlot {
    /// Pinned button in the HUD rail / top action bar.
    Rail {
        id: String,
        label: String,
        #[serde(default)]
        icon: Option<String>,
    },
    /// Button in the inline action tray when clicking a transcript section.
    TranscriptAction {
        id: String,
        label: String,
        #[serde(default)]
        icon: Option<String>,
        #[serde(default)]
        hint: Option<String>,
    },
    /// Global shortcut trigger (reserved for future shortcut binding).
    Hotkey {
        id: String,
        #[serde(alias = "default_shortcut")]
        default_shortcut: String,
    },
    /// Auto-surfaces when focused app or URL matches.
    ContextRule {
        #[serde(default)]
        apps: Vec<String>,
        #[serde(default, alias = "url_patterns")]
        url_patterns: Vec<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum ToolRuntime {
    /// Built directly into the host binary.
    Builtin,
    /// Zero-code declarative `tool.json` prompt/action tool executed in-process.
    Declarative,
    /// Local child process spawned by the host with `BUGLE_BUS_URL` + scoped token.
    Process {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: HashMap<String, String>,
    },
    /// External/remote tool connecting dynamically over `agent-bus`.
    External,
}

/// Context inputs gathered by the host before executing a declarative `tool.json` prompt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DeclarativeInputs {
    #[serde(default = "default_true")]
    pub selected_text: bool,
    #[serde(default = "default_transcript_window_secs")]
    pub transcript_window_secs: u64,
    #[serde(default = "default_true")]
    pub include_screen_ocr: bool,
    #[serde(default)]
    pub include_screenshot: bool,
}

fn default_true() -> bool {
    true
}

fn default_transcript_window_secs() -> u64 {
    120
}

impl Default for DeclarativeInputs {
    fn default() -> Self {
        Self {
            selected_text: true,
            transcript_window_secs: default_transcript_window_secs(),
            include_screen_ocr: true,
            include_screenshot: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DeclarativePrompt {
    pub system: String,
    pub user: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DeclarativeOutputAction {
    pub id: String,
    pub label: String,
    /// Built-in card action behavior: `"copy_card"` or `"type_card"`.
    #[serde(default = "default_copy_action")]
    pub builtin: String,
}

fn default_copy_action() -> String {
    "copy_card".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DeclarativeOutput {
    #[serde(default = "default_output_target")]
    pub target: String,
    #[serde(default)]
    pub card_title: Option<String>,
    #[serde(default)]
    pub actions: Vec<DeclarativeOutputAction>,
}

fn default_output_target() -> String {
    "hudCard".to_string()
}

impl Default for DeclarativeOutput {
    fn default() -> Self {
        Self {
            target: default_output_target(),
            card_title: None,
            actions: vec![DeclarativeOutputAction {
                id: "copy".to_string(),
                label: "Copy".to_string(),
                builtin: "copy_card".to_string(),
            }],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DeclarativeToolSpec {
    #[serde(default)]
    pub inputs: DeclarativeInputs,
    pub prompt: DeclarativePrompt,
    #[serde(default)]
    pub output: DeclarativeOutput,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ToolManifest {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub capabilities: Vec<ToolCapability>,
    #[serde(default)]
    pub slots: Vec<UiSlot>,
    #[serde(default = "default_runtime")]
    pub runtime: ToolRuntime,
    #[serde(default)]
    pub declarative: Option<DeclarativeToolSpec>,
}

fn default_schema_version() -> u32 {
    1
}

fn default_version() -> String {
    "0.1.0".to_string()
}

fn default_runtime() -> ToolRuntime {
    ToolRuntime::Declarative
}

impl ToolManifest {
    pub fn has_capability(&self, cap: ToolCapability) -> bool {
        self.capabilities.contains(&cap)
    }

    pub fn validate(&self) -> Result<()> {
        let id = self.id.as_str();
        if id.is_empty() || id.len() > 96 {
            anyhow::bail!("tool id must be 1..=96 characters");
        }
        if !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        {
            anyhow::bail!("tool id `{id}` contains invalid characters (allowed: a-zA-Z0-9._-)");
        }
        if id == "." || id == ".." || id.contains("..") || id.starts_with('.') || id.ends_with('.') {
            anyhow::bail!("tool id `{id}` must not start/end with `.` or contain `..`");
        }
        if id.eq_ignore_ascii_case("master") {
            anyhow::bail!("tool id `{id}` is reserved");
        }
        if self.name.trim().is_empty() {
            anyhow::bail!("tool `{id}` must have a non-empty name");
        }
        match &self.runtime {
            ToolRuntime::Declarative => {
                let spec = self.declarative.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("declarative tool `{id}` requires a `prompt` / `declarative` spec")
                })?;
                if spec.prompt.user.trim().is_empty() {
                    anyhow::bail!("declarative tool `{id}` must have a non-empty `prompt.user`");
                }
            }
            ToolRuntime::Process { command, .. } => {
                if command.trim().is_empty() {
                    anyhow::bail!("process tool `{id}` requires a non-empty `runtime.command`");
                }
            }
            ToolRuntime::Builtin | ToolRuntime::External => {}
        }
        Ok(())
    }
}

/// View of an installed or dynamically registered tool returned to the UI & API.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct InstalledTool {
    pub manifest: ToolManifest,
    pub enabled: bool,
    pub running: bool,
    #[serde(default)]
    pub source_dir: Option<String>,
    #[serde(default)]
    pub last_error: Option<String>,
}

/// Payload delivered when a user invokes a tool slot action (e.g. clicking a transcript action).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ToolActionPayload {
    #[serde(default)]
    pub selected_text: Option<String>,
    #[serde(default)]
    pub custom_prompt: Option<String>,
    #[serde(default)]
    pub card_id: Option<String>,
    #[serde(default)]
    pub extra: serde_json::Value,
}

/// Request from a tool to run an LLM completion via the host's configured model provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolLlmRequest {
    pub system_prompt: String,
    pub user_prompt: String,
    #[serde(default)]
    pub include_screenshot: bool,
    #[serde(default)]
    pub max_tokens: Option<u32>,
}

/// Stable host capability contract exposed to native `HudTool` implementations.
#[async_trait]
pub trait HudHostApi: Send + Sync {
    async fn acquire_transcription(&self, req: TranscriptionLeaseRequest) -> Result<String>;
    async fn release_transcription(&self, lease_id: &str) -> Result<()>;
    fn subscribe_events(&self) -> broadcast::Receiver<HudEvent>;
    async fn get_current_context(&self) -> Result<Option<ContextSnapshot>>;
    async fn capture_screen(&self) -> Result<ContextSnapshot>;
    async fn get_transcript_window(&self, seconds: u64) -> Result<Vec<TranscriptSegment>>;
    async fn complete_llm(&self, req: ToolLlmRequest) -> Result<String>;
    async fn type_text(&self, text: &str) -> Result<()>;
    async fn upsert_card(&self, card: HudCard) -> Result<HudCard>;
    async fn dismiss_card(&self, card_id: &str) -> Result<bool>;
}

/// Trait implemented by native in-process Rust tools (both built-in MIT tools and
/// optional private crates linked into commercial builds).
#[async_trait]
pub trait HudTool: Send + Sync {
    fn manifest(&self) -> &ToolManifest;

    async fn on_event(&self, _event: &HudEvent, _host: &dyn HudHostApi) -> Result<()> {
        Ok(())
    }

    async fn on_action(
        &self,
        action_id: &str,
        payload: ToolActionPayload,
        host: &dyn HudHostApi,
    ) -> Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_manifest_rejects_reserved_master_id() {
        let manifest = ToolManifest {
            schema_version: 1,
            id: "Master".into(),
            name: "Spoof".into(),
            version: "1.0.0".into(),
            description: String::new(),
            capabilities: vec![ToolCapability::TranscriptionLease],
            slots: vec![],
            runtime: ToolRuntime::External,
            declarative: None,
        };
        assert!(manifest.validate().is_err());

        // Whitespace-padded IDs must also be rejected (not trimmed away during validation).
        let padded = ToolManifest {
            id: " valid-tool ".into(),
            ..manifest
        };
        assert!(padded.validate().is_err());

        for bad_id in [".", "..", "a..b", ".leading", "trailing."] {
            let mut m = padded.clone();
            m.id = bad_id.into();
            assert!(m.validate().is_err(), "tool id {bad_id:?} must be rejected");
        }
    }

    #[test]
    fn ui_slot_serializes_camel_case_and_accepts_legacy_snake_case_aliases() {
        let hotkey = UiSlot::Hotkey {
            id: "hk".into(),
            default_shortcut: "Alt+Shift+K".into(),
        };
        let json_hk = serde_json::to_value(&hotkey).unwrap();
        assert_eq!(json_hk["defaultShortcut"], "Alt+Shift+K");
        assert!(json_hk.get("default_shortcut").is_none());

        let legacy_hk: UiSlot = serde_json::from_str(
            r#"{"type":"hotkey","id":"hk","default_shortcut":"Alt+K"}"#,
        )
        .unwrap();
        assert_eq!(
            legacy_hk,
            UiSlot::Hotkey {
                id: "hk".into(),
                default_shortcut: "Alt+K".into(),
            }
        );

        let ctx_rule = UiSlot::ContextRule {
            apps: vec!["Chrome".into()],
            url_patterns: vec!["linear.app/*".into()],
        };
        let json_ctx = serde_json::to_value(&ctx_rule).unwrap();
        assert_eq!(json_ctx["urlPatterns"][0], "linear.app/*");
        assert!(json_ctx.get("url_patterns").is_none());

        let legacy_ctx: UiSlot = serde_json::from_str(
            r#"{"type":"contextRule","apps":["Chrome"],"url_patterns":["github.com/*"]}"#,
        )
        .unwrap();
        assert_eq!(
            legacy_ctx,
            UiSlot::ContextRule {
                apps: vec!["Chrome".into()],
                url_patterns: vec!["github.com/*".into()],
            }
        );
    }

    #[test]
    fn blocked_subprocess_env_keys_strip_linker_and_runtime_hooks() {
        for blocked in [
            "DYLD_INSERT_LIBRARIES",
            "dyld_framework_path",
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
            "BASH_ENV",
            "NODE_OPTIONS",
            "PYTHONSTARTUP",
            "BUGLE_MCP_TOKEN",
            "COMPUTER_HUD_MCP_TOKEN",
            "",
        ] {
            assert!(
                is_blocked_subprocess_env_key(blocked),
                "expected {blocked:?} to be blocked"
            );
        }
        for allowed in ["RUST_LOG", "MY_TOOL_MODE", "LANG", "NO_COLOR"] {
            assert!(
                !is_blocked_subprocess_env_key(allowed),
                "expected {allowed:?} to be allowed"
            );
        }
    }
}
