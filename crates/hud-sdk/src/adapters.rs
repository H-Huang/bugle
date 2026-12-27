//! Extensible App & Integration Adapter SDK for Computer HUD.
//!
//! Mirrors the 4-tier extensibility model of `ToolManifest` / `ToolRegistry`:
//! - Tier 0 (`Builtin`): compiled-in core adapters (e.g. Orca, tmux, generic fallback).
//! - Tier 1 (`Declarative`): zero-code `adapter.json` files on disk covering ~85% of apps
//!   (Slack, Linear, Cursor, Notion, Jira, Gmail, etc.) with matching rules, regex context
//!   extractors, voice/submit/HUD policies, and quick actions.
//! - Tier 2 (`Process`): local CLI/script hook adapters (`enrich`, `discover`, `dispatch`,
//!   `submit`) communicating via bounded-timeout JSON stdin/stdout; disabled by default until
//!   explicitly enabled by the user.
//! - Tier 3 (`External`): dynamic daemons / MCP bridges connecting over `agent-bus`.

use anyhow::{Context, Result};
use parking_lot::RwLock;
use regex::Regex;
use serde::{Deserialize, Serialize};
use shared_types::ActiveWindowInfo;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Explicit capabilities that Tier 2 (`Process`) and Tier 3 (`External`) adapters declare.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum AdapterCapability {
    ContextEnrich,
    SessionDiscover,
    InputSubmit,
    PromptDispatch,
}

impl AdapterCapability {
    pub fn is_sensitive(self) -> bool {
        matches!(self, Self::InputSubmit | Self::PromptDispatch)
    }
}

/// Broad integration family used for defaults and UI grouping.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, Default)]
#[serde(rename_all = "camelCase")]
pub enum AdapterCategory {
    CodingAgent,
    Terminal,
    Messaging,
    Browser,
    Meeting,
    Media,
    #[default]
    General,
}

/// Runtime execution tier for an adapter (mirrors `ToolRuntime`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(tag = "type", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum AdapterRuntime {
    Builtin,
    #[default]
    Declarative,
    Process {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: HashMap<String, String>,
        #[serde(default = "default_process_timeout_ms", alias = "timeout_ms")]
        timeout_ms: u64,
    },
    External,
}

fn default_process_timeout_ms() -> u64 {
    1500
}

/// Window/URL/title matching rules evaluated in-memory (<0.1 ms) by `AdapterRegistry::resolve`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub struct AdapterMatchRule {
    /// Exact macOS bundle IDs or Linux desktop IDs (e.g. `"com.tinyspeck.slackmacgap"`).
    #[serde(default)]
    pub bundle_ids: Vec<String>,
    /// Case-insensitive app names (exact match scores higher than substring match).
    #[serde(default)]
    pub app_names: Vec<String>,
    /// Substring or glob-style URL patterns (e.g. `"app.slack.com/*"`, `"meet.google.com"`).
    #[serde(default)]
    pub url_patterns: Vec<String>,
    /// Optional regex matched against `window_title` (and `context_label`).
    #[serde(default)]
    pub title_regex: Option<String>,
    /// When `true`, `title_regex` (or `child_process_regex` when configured alongside it)
    /// acts as a required AND filter alongside `app_names`/`bundle_ids`
    /// (e.g. matching a Terminal window ONLY when it is running Claude Code or Codex).
    #[serde(default)]
    pub require_title_match: bool,
    /// Optional regex matched against the focused window's active descendant process name
    /// (`ActiveWindowInfo::active_child_process`, e.g. `"claude"`, `"codex"`, `"aider"`).
    /// Enables OS-level agent detection in any terminal even when the shell overrides tab titles.
    #[serde(default)]
    pub child_process_regex: Option<String>,
    /// Optional regex matched against the currently focused Accessibility UI element's
    /// label/placeholder/identifier or role (`focused_element_label` / `focused_element_role`).
    #[serde(default)]
    pub focused_element_regex: Option<String>,
    /// When `true`, `focused_element_regex` acts as a required AND filter alongside any
    /// `app_names`/`bundle_ids`/`url_patterns` (e.g. matching an IDE AI chat input vs code buffer).
    #[serde(default)]
    pub require_focused_element_match: bool,
    /// Optional priority offset (-50..=50) to break ties between overlapping adapters.
    #[serde(default)]
    pub priority: i32,
}

/// Context extraction and capture preferences for a matched surface.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub struct AdapterContextPolicy {
    /// Optional regex with named capture groups run against `window_title`
    /// (e.g. `^(?<channel>#[^\s|]+)\s*[-|]\s*(?<workspace>.+?)\s*[-|]\s*Slack$`).
    #[serde(default)]
    pub title_regex: Option<String>,
    /// Template for `context_key` using `{{group}}`, `{{app}}`, `{{title}}`, `{{url}}`.
    #[serde(default)]
    pub context_key_template: Option<String>,
    /// Template for `context_label` using `{{group}}`, `{{app}}`, `{{title}}`, `{{url}}`.
    #[serde(default)]
    pub context_label_template: Option<String>,
    /// Prefer Vision OCR over AX tree (useful for Chrome/Arc/Safari web pages).
    #[serde(default)]
    pub prefer_ocr_over_ax: bool,
    /// Ignore system audio from this app (e.g. music players).
    #[serde(default)]
    pub ignore_audio_capture: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum AdapterVoiceRoute {
    #[default]
    Auto,
    Type,
    Ask,
    MeetingMic,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum AdapterPromptStyle {
    #[default]
    Default,
    CodeTechnical,
    CasualChat,
    Prose,
}

/// How spoken input interacts with this surface.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum AdapterSpeechMode {
    /// Direct natural-language dictation into the app (AI agents, chat, editors, docs).
    #[default]
    NaturalLanguage,
    /// Surface expects structured shell/CLI syntax rather than raw English prose (e.g. plain bash/zsh);
    /// requires an NL-to-command translation layer or routes voice to Ask HUD instead of typing prose.
    CommandTranslate,
    /// Spoken dictation into this app is suppressed (meetings, system utilities, password managers).
    Disabled,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AdapterVoicePolicy {
    #[serde(default)]
    pub default_route: AdapterVoiceRoute,
    #[serde(default)]
    pub speech_mode: AdapterSpeechMode,
    #[serde(default = "default_true")]
    pub always_on_eligible: bool,
    #[serde(default)]
    pub prompt_style: AdapterPromptStyle,
}

impl Default for AdapterVoicePolicy {
    fn default() -> Self {
        Self {
            default_route: AdapterVoiceRoute::Auto,
            speech_mode: AdapterSpeechMode::NaturalLanguage,
            always_on_eligible: true,
            prompt_style: AdapterPromptStyle::Default,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum AdapterSubmitKey {
    #[default]
    Enter,
    CmdEnter,
    AdapterCustom,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum AdapterSubmitMode {
    /// Silence / Smart Turn countdown + spoken keyword + explicit shortcut.
    AutoSubmit,
    /// Spoken keyword ("send it") + explicit shortcut only; never auto-submits on silence.
    KeywordOnly,
    /// Never auto-submit (raw shells, code editors, long-form docs, password managers).
    Disabled,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub struct AdapterSubmitPolicy {
    /// Whether timed/turn-based dictation auto-submit is allowed by default in this app.
    #[serde(default)]
    pub auto_submit_allowed: bool,
    /// Explicit 3-state submit mode (`autoSubmit` | `keywordOnly` | `disabled`).
    /// When omitted in legacy `adapter.json`, derived from `auto_submit_allowed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub submit_mode: Option<AdapterSubmitMode>,
    /// Key or custom hook used to submit dictated text.
    #[serde(default)]
    pub submit_key: AdapterSubmitKey,
    /// Whether switching away from this app should accelerate a pending auto-submit countdown.
    #[serde(default)]
    pub accelerate_on_switch: bool,
}

impl AdapterSubmitPolicy {
    pub fn effective_submit_mode(&self) -> AdapterSubmitMode {
        if let Some(mode) = self.submit_mode {
            mode
        } else if self.auto_submit_allowed {
            AdapterSubmitMode::AutoSubmit
        } else {
            AdapterSubmitMode::Disabled
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum AdapterBriefFormat {
    #[default]
    RichText,
    PointerSlim,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AdapterHudPolicy {
    #[serde(default = "default_true")]
    pub ambient_suggestions: bool,
    #[serde(default)]
    pub prefer_collapsed: bool,
    #[serde(default)]
    pub brief_format: AdapterBriefFormat,
    /// When `true`, recommends keeping the live Transcript drawer visible while system audio is
    /// playing (e.g. YouTube/video lectures) without classifying the surface as a live meeting.
    #[serde(default)]
    pub prefer_transcript_drawer: bool,
}

impl Default for AdapterHudPolicy {
    fn default() -> Self {
        Self {
            ambient_suggestions: true,
            prefer_collapsed: false,
            brief_format: AdapterBriefFormat::RichText,
            prefer_transcript_drawer: false,
        }
    }
}

/// Optional contextual quick action surfaced by an adapter (e.g. "Draft reply" in Slack).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AdapterActionSpec {
    pub id: String,
    pub label: String,
    pub prompt: String,
    #[serde(default)]
    pub icon: Option<String>,
}

fn default_schema_version() -> u32 {
    1
}

fn default_version() -> String {
    "0.1.0".to_string()
}

fn default_true() -> bool {
    true
}

/// Computes a canonical SHA-256 fingerprint covering the security-sensitive execution surface
/// of an `AdapterManifest`: `id`, `runtime` (with sorted `env` keys + timeout), sorted
/// `capabilities`, `submit` policy, and quick-action prompts. Benign metadata changes
/// (`description`, JSON key ordering/whitespace) do not alter the hash.
pub fn adapter_manifest_security_hash(manifest: &AdapterManifest) -> String {
    use std::collections::BTreeMap;

    let mut caps: Vec<String> = manifest
        .capabilities
        .iter()
        .filter_map(|c| serde_json::to_string(c).ok())
        .collect();
    caps.sort();
    caps.dedup();

    let canonical_runtime = match &manifest.runtime {
        AdapterRuntime::Builtin => serde_json::json!({ "type": "builtin" }),
        AdapterRuntime::Declarative => serde_json::json!({ "type": "declarative" }),
        AdapterRuntime::External => serde_json::json!({ "type": "external" }),
        AdapterRuntime::Process {
            command,
            args,
            env,
            timeout_ms,
        } => {
            let sorted_env: BTreeMap<&String, &String> = env.iter().collect();
            serde_json::json!({
                "type": "process",
                "command": command,
                "args": args,
                "env": sorted_env,
                "timeoutMs": timeout_ms,
            })
        }
    };

    let payload = serde_json::json!({
        "v": 1,
        "id": manifest.id,
        "runtime": canonical_runtime,
        "capabilities": caps,
        "submit": manifest.submit,
        "actions": manifest.actions,
    });
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    crate::sha256_hex(&bytes)
}

/// Complete manifest for a built-in, declarative disk (`adapter.json`), process, or external adapter.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AdapterManifest {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub category: AdapterCategory,
    #[serde(default)]
    pub capabilities: Vec<AdapterCapability>,
    #[serde(default)]
    pub runtime: AdapterRuntime,
    #[serde(default, rename = "match")]
    pub match_rule: AdapterMatchRule,
    #[serde(default)]
    pub context: AdapterContextPolicy,
    #[serde(default)]
    pub voice: AdapterVoicePolicy,
    #[serde(default)]
    pub submit: AdapterSubmitPolicy,
    #[serde(default)]
    pub hud: AdapterHudPolicy,
    #[serde(default)]
    pub actions: Vec<AdapterActionSpec>,
}

impl AdapterManifest {
    pub fn has_capability(&self, cap: AdapterCapability) -> bool {
        self.capabilities.contains(&cap)
    }

    pub fn requires_explicit_opt_in(&self) -> bool {
        matches!(
            self.runtime,
            AdapterRuntime::Process { .. } | AdapterRuntime::External
        )
    }

    pub fn validate(&self) -> Result<()> {
        let id = self.id.as_str();
        if id.is_empty() || id.len() > 96 {
            anyhow::bail!("adapter id must be 1..=96 characters");
        }
        if !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        {
            anyhow::bail!("adapter id `{id}` contains invalid characters (allowed: a-zA-Z0-9._-)");
        }
        if id == "." || id == ".." || id.contains("..") || id.starts_with('.') || id.ends_with('.') {
            anyhow::bail!("adapter id `{id}` must not start/end with `.` or contain `..`");
        }
        if self.name.trim().is_empty() {
            anyhow::bail!("adapter `{id}` must have a non-empty name");
        }
        if let Some(ref pat) = self.match_rule.title_regex {
            if !pat.trim().is_empty() {
                Regex::new(pat)
                    .with_context(|| format!("adapter `{id}` has invalid match.titleRegex"))?;
            }
        }
        if let Some(ref pat) = self.match_rule.child_process_regex {
            if !pat.trim().is_empty() {
                Regex::new(pat).with_context(|| {
                    format!("adapter `{id}` has invalid match.childProcessRegex")
                })?;
            }
        }
        if let Some(ref pat) = self.match_rule.focused_element_regex {
            if !pat.trim().is_empty() {
                Regex::new(pat).with_context(|| {
                    format!("adapter `{id}` has invalid match.focusedElementRegex")
                })?;
            }
        }
        if let Some(ref pat) = self.context.title_regex {
            if !pat.trim().is_empty() {
                Regex::new(pat)
                    .with_context(|| format!("adapter `{id}` has invalid context.titleRegex"))?;
            }
        }
        if let AdapterRuntime::Process { command, .. } = &self.runtime {
            if command.trim().is_empty() {
                anyhow::bail!("process adapter `{id}` requires a non-empty `runtime.command`");
            }
        }
        Ok(())
    }
}

/// Source tier of an installed adapter entry.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum AdapterSource {
    Builtin,
    Disk,
    External,
}

/// Installed adapter record returned to Settings UI and API consumers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct InstalledAdapter {
    pub manifest: AdapterManifest,
    pub enabled: bool,
    pub source: AdapterSource,
    #[serde(default)]
    pub source_dir: Option<String>,
    #[serde(default)]
    pub last_error: Option<String>,
}

/// Result of resolving the active window against all enabled adapters in `AdapterRegistry`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedAdapter {
    pub adapter_id: String,
    pub adapter_name: String,
    pub category: AdapterCategory,
    pub score: i32,
    pub runtime: AdapterRuntime,
    #[serde(default)]
    pub capabilities: Vec<AdapterCapability>,
    #[serde(default)]
    pub source_dir: Option<String>,
    pub context: AdapterContextPolicy,
    pub voice: AdapterVoicePolicy,
    pub submit: AdapterSubmitPolicy,
    pub hud: AdapterHudPolicy,
    #[serde(default)]
    pub actions: Vec<AdapterActionSpec>,
    #[serde(default)]
    pub matched_context_key: Option<String>,
    #[serde(default)]
    pub matched_context_label: Option<String>,
}

#[derive(Debug, Clone)]
struct CompiledUrlPattern {
    pat_host: String,
    pat_rest: String,
    rest_matches_any: bool,
    rest_has_glob: bool,
}

impl CompiledUrlPattern {
    fn compile(raw_pattern: &str) -> Option<Self> {
        let pat = raw_pattern.trim().to_ascii_lowercase();
        if pat.is_empty() {
            return None;
        }
        let stripped_pat = pat
            .strip_prefix("https://")
            .or_else(|| pat.strip_prefix("http://"))
            .unwrap_or(&pat);
        let (pat_authority, pat_rest) = split_host_and_path(stripped_pat);
        let pat_host = normalize_url_host(pat_authority);
        if pat_host.is_empty() {
            return None;
        }
        let rest_matches_any = pat_rest.is_empty() || pat_rest == "/" || pat_rest == "/*";
        let rest_has_glob = !rest_matches_any && pat_rest.contains('*');
        Some(Self {
            pat_host: pat_host.to_string(),
            pat_rest: pat_rest.to_string(),
            rest_matches_any,
            rest_has_glob,
        })
    }

    #[inline]
    fn matches(&self, url_host: &str, url_rest: &str) -> bool {
        if !host_matches_pattern(url_host, &self.pat_host) {
            return false;
        }
        if self.rest_matches_any {
            return true;
        }
        let normalized_url_rest = if url_rest.is_empty() { "/" } else { url_rest };
        if self.rest_has_glob {
            glob_match_anchored(normalized_url_rest, &self.pat_rest)
        } else {
            normalized_url_rest.starts_with(&self.pat_rest)
        }
    }
}

struct PreparedWindow<'a> {
    app_lower: std::borrow::Cow<'a, str>,
    bundle_lower: std::borrow::Cow<'a, str>,
    url_host: String,
    url_rest: String,
    has_url: bool,
    title: &'a str,
    ctx_label: &'a str,
    child_proc: &'a str,
    focused_label: &'a str,
    focused_role: &'a str,
}

#[inline]
fn ascii_lower_cow(s: &str) -> std::borrow::Cow<'_, str> {
    let trimmed = s.trim();
    if trimmed.bytes().any(|b| b.is_ascii_uppercase()) {
        std::borrow::Cow::Owned(trimmed.to_ascii_lowercase())
    } else {
        std::borrow::Cow::Borrowed(trimmed)
    }
}

impl<'a> PreparedWindow<'a> {
    fn from_window(win: &'a ActiveWindowInfo) -> Self {
        let app_lower = ascii_lower_cow(&win.app_name);
        let bundle_lower = win
            .bundle_id
            .as_deref()
            .map(ascii_lower_cow)
            .unwrap_or(std::borrow::Cow::Borrowed(""));
        let (url_host, url_rest, has_url) = match win.url.as_deref().map(str::trim) {
            Some(raw) if !raw.is_empty() => {
                let lowered = ascii_lower_cow(raw);
                let stripped = lowered
                    .strip_prefix("https://")
                    .or_else(|| lowered.strip_prefix("http://"))
                    .unwrap_or(lowered.as_ref());
                let (authority, rest) = split_host_and_path(stripped);
                let host = normalize_url_host(authority);
                (host.to_string(), rest.to_string(), true)
            }
            _ => (String::new(), String::new(), false),
        };
        Self {
            app_lower,
            bundle_lower,
            url_host,
            url_rest,
            has_url,
            title: win.window_title.trim(),
            ctx_label: win.context_label.as_deref().map(str::trim).unwrap_or(""),
            child_proc: win
                .active_child_process
                .as_deref()
                .map(str::trim)
                .unwrap_or(""),
            focused_label: win
                .focused_element_label
                .as_deref()
                .map(str::trim)
                .unwrap_or(""),
            focused_role: win
                .focused_element_role
                .as_deref()
                .map(str::trim)
                .unwrap_or(""),
        }
    }
}

#[derive(Debug, Clone)]
struct CompiledAdapterEntry {
    installed: InstalledAdapter,
    is_generic: bool,
    bundle_ids_lower: Vec<String>,
    app_names_lower: Vec<String>,
    url_patterns: Vec<CompiledUrlPattern>,
    has_host_filter: bool,
    priority_clamped: i32,
    match_title_re: Option<Regex>,
    match_child_proc_re: Option<Regex>,
    match_focused_el_re: Option<Regex>,
    context_title_re: Option<Regex>,
}

impl CompiledAdapterEntry {
    fn from_installed(installed: InstalledAdapter) -> Self {
        let rule = &installed.manifest.match_rule;
        let match_title_re = rule
            .title_regex
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .and_then(|pat| Regex::new(pat).ok());
        let match_child_proc_re = rule
            .child_process_regex
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .and_then(|pat| Regex::new(pat).ok());
        let match_focused_el_re = rule
            .focused_element_regex
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .and_then(|pat| Regex::new(pat).ok());
        let context_title_re = installed
            .manifest
            .context
            .title_regex
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .and_then(|pat| Regex::new(pat).ok());
        let is_generic = installed.manifest.id == "generic"
            && rule.bundle_ids.is_empty()
            && rule.app_names.is_empty()
            && rule.url_patterns.is_empty()
            && match_title_re.is_none()
            && match_child_proc_re.is_none()
            && match_focused_el_re.is_none();
        let bundle_ids_lower: Vec<String> = rule
            .bundle_ids
            .iter()
            .map(|b| b.trim().to_ascii_lowercase())
            .filter(|b| !b.is_empty())
            .collect();
        let app_names_lower: Vec<String> = rule
            .app_names
            .iter()
            .map(|a| a.trim().to_ascii_lowercase())
            .filter(|a| !a.is_empty())
            .collect();
        let url_patterns: Vec<CompiledUrlPattern> = rule
            .url_patterns
            .iter()
            .filter_map(|p| CompiledUrlPattern::compile(p))
            .collect();
        let has_host_filter = !rule.bundle_ids.is_empty()
            || !rule.app_names.is_empty()
            || !rule.url_patterns.is_empty();
        let priority_clamped = rule.priority.clamp(-50, 50);
        Self {
            installed,
            is_generic,
            bundle_ids_lower,
            app_names_lower,
            url_patterns,
            has_host_filter,
            priority_clamped,
            match_title_re,
            match_child_proc_re,
            match_focused_el_re,
            context_title_re,
        }
    }

    /// Evaluates match specificity for `win`. Returns `None` when the adapter does not match
    /// (except the `"generic"` fallback which returns `Some(0)`).
    fn match_score_prepared(&self, w: &PreparedWindow<'_>) -> Option<i32> {
        if self.is_generic {
            return Some(0);
        }

        let rule = &self.installed.manifest.match_rule;

        let bundle_hit = !w.bundle_lower.is_empty()
            && self
                .bundle_ids_lower
                .iter()
                .any(|b| b.as_str() == w.bundle_lower.as_ref());

        let url_hit = w.has_url
            && self
                .url_patterns
                .iter()
                .any(|pat| pat.matches(&w.url_host, &w.url_rest));

        let mut exact_app_hit = false;
        let mut substr_app_hit = false;
        if !w.app_lower.is_empty() && !self.app_names_lower.is_empty() {
            let app = w.app_lower.as_ref();
            for c in &self.app_names_lower {
                if app == c.as_str() {
                    exact_app_hit = true;
                    break;
                }
                if !substr_app_hit && app.contains(c.as_str()) {
                    substr_app_hit = true;
                }
            }
        }

        let app_or_bundle_hit = bundle_hit || exact_app_hit || substr_app_hit;
        let host_hit = app_or_bundle_hit || url_hit;

        // Short-circuit before running regexes when required host filter didn't match
        // or when no regexes exist and host didn't match.
        if (rule.require_title_match || rule.require_focused_element_match)
            && self.has_host_filter
            && !host_hit
        {
            return None;
        }
        if !host_hit
            && self.match_title_re.is_none()
            && self.match_child_proc_re.is_none()
            && self.match_focused_el_re.is_none()
        {
            return None;
        }

        let title_hit = self.match_title_re.as_ref().is_some_and(|re| {
            (!w.title.is_empty() && re.is_match(w.title))
                || (!w.ctx_label.is_empty() && re.is_match(w.ctx_label))
        });

        let child_proc_hit = self
            .match_child_proc_re
            .as_ref()
            .is_some_and(|re| !w.child_proc.is_empty() && re.is_match(w.child_proc));

        let focused_el_hit = self.match_focused_el_re.as_ref().is_some_and(|re| {
            (!w.focused_label.is_empty() && re.is_match(w.focused_label))
                || (!w.focused_role.is_empty() && re.is_match(w.focused_role))
        });

        let secondary_title_or_proc_hit = if self.match_child_proc_re.is_some() {
            title_hit || child_proc_hit
        } else {
            title_hit
        };

        if rule.require_title_match && !secondary_title_or_proc_hit {
            return None;
        }

        if rule.require_focused_element_match && !focused_el_hit {
            return None;
        }

        let base = if bundle_hit && url_hit {
            100
        } else if rule.require_focused_element_match && host_hit && focused_el_hit {
            98
        } else if rule.require_title_match && host_hit && secondary_title_or_proc_hit {
            95
        } else if url_hit {
            85
        } else if bundle_hit {
            75
        } else if exact_app_hit {
            70
        } else if substr_app_hit {
            60
        } else if title_hit || child_proc_hit || focused_el_hit {
            50
        } else {
            return None;
        };

        Some(base + self.priority_clamped)
    }

    fn extract_context(&self, win: &ActiveWindowInfo) -> (Option<String>, Option<String>) {
        let ctx = &self.installed.manifest.context;
        if ctx.context_key_template.is_none() && ctx.context_label_template.is_none() {
            return (None, None);
        }
        let mut vars: HashMap<String, String> = HashMap::new();
        vars.insert("app".to_string(), win.app_name.trim().to_string());
        vars.insert("title".to_string(), win.window_title.trim().to_string());
        if let Some(ref url) = win.url {
            vars.insert("url".to_string(), url.trim().to_string());
        }

        let mut regex_matched = false;
        if let Some(ref re) = self.context_title_re {
            if let Some(caps) = re.captures(win.window_title.trim()) {
                regex_matched = true;
                for name in re.capture_names().flatten() {
                    if let Some(m) = caps.name(name) {
                        vars.insert(name.to_string(), m.as_str().trim().to_string());
                    }
                }
            } else {
                // If a title regex was configured and didn't match this window, don't emit
                // half-interpolated templates with unresolved `{{group}}` placeholders.
                return (None, None);
            }
        }

        let render = |tmpl: &str| -> Option<String> {
            let mut out = String::with_capacity(tmpl.len());
            let mut rest = tmpl;
            while let Some(open) = rest.find("{{") {
                out.push_str(&rest[..open]);
                let after_open = &rest[open + 2..];
                let close = after_open.find("}}")?;
                let key = &after_open[..close];
                let val = vars.get(key)?;
                out.push_str(val);
                rest = &after_open[close + 2..];
            }
            out.push_str(rest);
            let trimmed = out.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        };

        let key = ctx
            .context_key_template
            .as_deref()
            .and_then(render)
            .map(|k| k.to_lowercase());
        let label = ctx.context_label_template.as_deref().and_then(render);
        if !regex_matched && self.context_title_re.is_some() {
            return (None, None);
        }
        (key, label)
    }
}

fn glob_match_anchored(text: &str, pattern: &str) -> bool {
    if !pattern.contains('*') {
        return text == pattern;
    }
    let mut rest = text;
    let mut iter = pattern.split('*').peekable();
    let mut is_first = true;
    while let Some(part) = iter.next() {
        let is_last = iter.peek().is_none();
        if part.is_empty() {
            is_first = false;
            continue;
        }
        if is_first {
            match rest.strip_prefix(part) {
                Some(after) => rest = after,
                None => return false,
            }
        } else if is_last {
            return rest.ends_with(part);
        } else if let Some(pos) = rest.find(part) {
            rest = &rest[pos + part.len()..];
        } else {
            return false;
        }
        is_first = false;
    }
    true
}

fn split_host_and_path(stripped: &str) -> (&str, &str) {
    match stripped.find(['/', '\\', '?', '#']) {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, ""),
    }
}

fn normalize_url_host(authority: &str) -> &str {
    // Strip optional userinfo (`user:pass@host`)
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    // Strip optional `:port` (preserving IPv6 bracketed hosts `[::1]:8080`)
    if host_port.starts_with('[') {
        match host_port.find(']') {
            Some(end) => &host_port[..=end],
            None => host_port,
        }
    } else {
        host_port.split(':').next().unwrap_or(host_port)
    }
}

fn host_matches_pattern(url_host: &str, pat_host: &str) -> bool {
    if url_host.is_empty() || pat_host.is_empty() {
        return false;
    }
    if let Some(suffix) = pat_host.strip_prefix("*.") {
        if suffix.is_empty() {
            return false;
        }
        if !suffix.contains('*') {
            return url_host == suffix
                || (url_host.len() > suffix.len()
                    && url_host.ends_with(suffix)
                    && url_host.as_bytes()[url_host.len() - suffix.len() - 1] == b'.');
        }
        return glob_match_anchored(url_host, pat_host);
    }
    if pat_host.contains('*') {
        return glob_match_anchored(url_host, pat_host);
    }
    url_host == pat_host
        || (url_host.len() > pat_host.len()
            && url_host.ends_with(pat_host)
            && url_host.as_bytes()[url_host.len() - pat_host.len() - 1] == b'.')
}

/// Host-aware wildcard URL matcher (supports `*` globs in host and path without matching
/// host patterns inside arbitrary query strings, paths, or spoofed domain suffixes).
pub fn url_matches_pattern(url_lower: &str, raw_pattern: &str) -> bool {
    let pat = raw_pattern.trim().to_ascii_lowercase();
    if pat.is_empty() {
        return false;
    }
    let trimmed_url = url_lower.trim();
    let url_cow: std::borrow::Cow<'_, str> = if trimmed_url.bytes().any(|b| b.is_ascii_uppercase()) {
        std::borrow::Cow::Owned(trimmed_url.to_ascii_lowercase())
    } else {
        std::borrow::Cow::Borrowed(trimmed_url)
    };
    let stripped_url = url_cow
        .strip_prefix("https://")
        .or_else(|| url_cow.strip_prefix("http://"))
        .unwrap_or(url_cow.as_ref());
    let stripped_pat = pat
        .strip_prefix("https://")
        .or_else(|| pat.strip_prefix("http://"))
        .unwrap_or(&pat);

    let (url_authority, url_rest) = split_host_and_path(stripped_url);
    let url_host = normalize_url_host(url_authority);
    let (pat_authority, pat_rest) = split_host_and_path(stripped_pat);
    let pat_host = normalize_url_host(pat_authority);

    if !host_matches_pattern(url_host, pat_host) {
        return false;
    }
    if pat_rest.is_empty() || pat_rest == "/" || pat_rest == "/*" {
        return true;
    }
    let normalized_url_rest = if url_rest.is_empty() { "/" } else { url_rest };
    if pat_rest.contains('*') {
        glob_match_anchored(normalized_url_rest, pat_rest)
    } else {
        normalized_url_rest.starts_with(pat_rest)
    }
}

/// Thread-safe registry of built-in, disk-installed (`adapter.json`), and external adapters.
#[derive(Debug)]
pub struct AdapterRegistry {
    adapters_dir: PathBuf,
    builtins: RwLock<HashMap<String, AdapterManifest>>,
    entries: RwLock<HashMap<String, CompiledAdapterEntry>>,
}

impl AdapterRegistry {
    pub fn new(adapters_dir: PathBuf) -> Self {
        Self {
            adapters_dir,
            builtins: RwLock::new(HashMap::new()),
            entries: RwLock::new(HashMap::new()),
        }
    }

    pub fn adapters_dir(&self) -> &Path {
        &self.adapters_dir
    }

    /// Registers a compiled-in / bundled built-in adapter manifest.
    pub fn register_builtin(&self, manifest: AdapterManifest) -> Result<()> {
        manifest.validate()?;
        let id = manifest.id.clone();
        self.builtins.write().insert(id.clone(), manifest.clone());
        let mut entries = self.entries.write();
        // Do not clobber a disk/external override with the same ID if already loaded.
        if !entries
            .get(&id)
            .is_some_and(|e| e.installed.source != AdapterSource::Builtin)
        {
            entries.insert(
                id,
                CompiledAdapterEntry::from_installed(InstalledAdapter {
                    manifest,
                    enabled: true,
                    source: AdapterSource::Builtin,
                    source_dir: None,
                    last_error: None,
                }),
            );
        }
        Ok(())
    }

    /// Registers or updates a dynamically connected Tier 3 (`External`) adapter.
    pub fn register_external(&self, manifest: AdapterManifest, enabled: bool) -> Result<()> {
        manifest.validate()?;
        let id = manifest.id.clone();
        self.entries.write().insert(
            id,
            CompiledAdapterEntry::from_installed(InstalledAdapter {
                manifest,
                enabled,
                source: AdapterSource::External,
                source_dir: None,
                last_error: None,
            }),
        );
        Ok(())
    }

    /// Reloads all `<adapters_dir>/<subdir>/adapter.json` and `<adapters_dir>/*.adapter.json`
    /// files on top of the registered built-ins.
    ///
    /// Security & override rules:
    /// - Built-in adapters default to `enabled = true` unless present in `disabled_ids`.
    /// - Tier 1 (`Declarative`) disk adapters default to `enabled = true` unless in `disabled_ids`.
    /// - Tier 2 (`Process`) & Tier 3 (`External`) disk adapters default to `enabled = false`
    ///   unless explicitly present in `enabled_ids` (opt-in consent before executing code).
    /// - A disk adapter with the same `id` as a built-in cleanly overrides it.
    pub fn reload_from_disk(
        &self,
        enabled_ids: &HashSet<String>,
        disabled_ids: &HashSet<String>,
    ) -> Result<Vec<InstalledAdapter>> {
        self.reload_from_disk_inner(enabled_ids, disabled_ids, None)
    }

    /// Scans `adapters_dir` like [`reload_from_disk`], additionally verifying disk adapters
    /// against `approved_hashes` (`adapter_id -> sha256`):
    /// - Opt-in (`Process` / `External`) disk adapters require an exact matching hash in
    ///   `approved_hashes` before being enabled.
    /// - Any disk adapter whose recorded hash in `approved_hashes` differs from disk is
    ///   force-disabled with a clear `last_error` requiring explicit user re-approval.
    pub fn reload_from_disk_verified(
        &self,
        enabled_ids: &HashSet<String>,
        disabled_ids: &HashSet<String>,
        approved_hashes: &HashMap<String, String>,
    ) -> Result<Vec<InstalledAdapter>> {
        self.reload_from_disk_inner(enabled_ids, disabled_ids, Some(approved_hashes))
    }

    fn reload_from_disk_inner(
        &self,
        enabled_ids: &HashSet<String>,
        disabled_ids: &HashSet<String>,
        approved_hashes: Option<&HashMap<String, String>>,
    ) -> Result<Vec<InstalledAdapter>> {
        let mut next: HashMap<String, CompiledAdapterEntry> = HashMap::new();

        // 1. Seed with registered built-ins.
        for (id, manifest) in self.builtins.read().iter() {
            let enabled = !disabled_ids.contains(id);
            next.insert(
                id.clone(),
                CompiledAdapterEntry::from_installed(InstalledAdapter {
                    manifest: manifest.clone(),
                    enabled,
                    source: AdapterSource::Builtin,
                    source_dir: None,
                    last_error: None,
                }),
            );
        }

        // 2. Preserve dynamically registered external adapters.
        for (id, entry) in self.entries.read().iter() {
            if entry.installed.source == AdapterSource::External {
                let mut cloned = entry.installed.clone();
                cloned.enabled = enabled_ids.contains(id) && !disabled_ids.contains(id);
                next.insert(id.clone(), CompiledAdapterEntry::from_installed(cloned));
            }
        }

        // 3. Scan disk directory if present.
        if self.adapters_dir.exists() {
            let read_dir = std::fs::read_dir(&self.adapters_dir).with_context(|| {
                format!(
                    "failed to read adapters dir {}",
                    self.adapters_dir.display()
                )
            })?;
            for entry in read_dir.flatten() {
                let path = entry.path();
                let manifest_path = if path.is_dir() {
                    let candidate = path.join("adapter.json");
                    if candidate.is_file() {
                        candidate
                    } else {
                        let fallback = path.join("manifest.json");
                        if fallback.is_file() {
                            fallback
                        } else {
                            continue;
                        }
                    }
                } else if path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".adapter.json"))
                {
                    path.clone()
                } else {
                    continue;
                };

                let raw = match std::fs::read_to_string(&manifest_path) {
                    Ok(s) => s,
                    Err(err) => {
                        tracing::warn!(path = %manifest_path.display(), %err, "failed to read adapter manifest");
                        continue;
                    }
                };
                let manifest: AdapterManifest = match serde_json::from_str(&raw) {
                    Ok(m) => m,
                    Err(err) => {
                        tracing::warn!(path = %manifest_path.display(), %err, "invalid adapter.json syntax");
                        continue;
                    }
                };
                if let Err(err) = manifest.validate() {
                    tracing::warn!(path = %manifest_path.display(), %err, "adapter manifest validation failed");
                    continue;
                }

                let id = manifest.id.clone();
                let mut enabled = if manifest.requires_explicit_opt_in() {
                    enabled_ids.contains(&id) && !disabled_ids.contains(&id)
                } else {
                    !disabled_ids.contains(&id)
                };
                let mut last_error = None;
                if enabled {
                    if let Some(hashes) = approved_hashes {
                        let actual_hash = adapter_manifest_security_hash(&manifest);
                        match hashes.get(&id) {
                            Some(expected) if expected == &actual_hash => {}
                            Some(_) => {
                                tracing::warn!(
                                    adapter_id = %id,
                                    path = %manifest_path.display(),
                                    "adapter manifest security hash changed since approval; disabling until re-approved"
                                );
                                enabled = false;
                                last_error = Some(
                                    "Adapter manifest changed on disk since approval — review and re-enable in Settings → Adapters"
                                        .to_string(),
                                );
                            }
                            None if manifest.requires_explicit_opt_in() => {
                                tracing::warn!(
                                    adapter_id = %id,
                                    path = %manifest_path.display(),
                                    "opt-in process/external adapter has no pinned manifest hash; disabling until explicitly approved"
                                );
                                enabled = false;
                                last_error = Some(
                                    "Process adapter requires manifest approval — review and re-enable in Settings → Adapters"
                                        .to_string(),
                                );
                            }
                            None => {}
                        }
                    }
                }
                let source_dir = manifest_path
                    .parent()
                    .map(|p| p.to_string_lossy().to_string());

                next.insert(
                    id,
                    CompiledAdapterEntry::from_installed(InstalledAdapter {
                        manifest,
                        enabled,
                        source: AdapterSource::Disk,
                        source_dir,
                        last_error,
                    }),
                );
            }
        }

        *self.entries.write() = next;
        Ok(self.list())
    }

    pub fn list(&self) -> Vec<InstalledAdapter> {
        let mut out: Vec<InstalledAdapter> = self
            .entries
            .read()
            .values()
            .map(|e| e.installed.clone())
            .collect();
        out.sort_by(|a, b| {
            // Put disk/external custom adapters first, then built-ins alphabetically (generic last).
            let rank = |item: &InstalledAdapter| -> u8 {
                if item.manifest.id == "generic" {
                    3
                } else if item.source != AdapterSource::Builtin {
                    0
                } else {
                    1
                }
            };
            rank(a)
                .cmp(&rank(b))
                .then_with(|| a.manifest.name.to_lowercase().cmp(&b.manifest.name.to_lowercase()))
        });
        out
    }

    pub fn get(&self, id: &str) -> Option<InstalledAdapter> {
        self.entries.read().get(id).map(|e| e.installed.clone())
    }

    pub fn set_enabled(&self, id: &str, enabled: bool) -> Option<InstalledAdapter> {
        let mut entries = self.entries.write();
        let entry = entries.get_mut(id)?;
        entry.installed.enabled = enabled;
        Some(entry.installed.clone())
    }

    pub fn set_last_error(&self, id: &str, err: Option<String>) {
        if let Some(entry) = self.entries.write().get_mut(id) {
            entry.installed.last_error = err;
        }
    }

    /// Resolves the highest-scoring enabled adapter for `win` in <0.1 ms (pure in-memory).
    pub fn resolve(&self, win: &ActiveWindowInfo) -> ResolvedAdapter {
        let prepared = PreparedWindow::from_window(win);
        let entries = self.entries.read();
        let mut best: Option<(i32, &CompiledAdapterEntry)> = None;

        for entry in entries.values() {
            if !entry.installed.enabled {
                continue;
            }
            if let Some(score) = entry.match_score_prepared(&prepared) {
                let replace = match best {
                    None => true,
                    Some((best_score, best_entry)) => {
                        let rank = |src: AdapterSource| match src {
                            AdapterSource::Disk => 2u8,
                            AdapterSource::External => 1u8,
                            AdapterSource::Builtin => 0u8,
                        };
                        score > best_score
                            || (score == best_score
                                && (rank(entry.installed.source)
                                    > rank(best_entry.installed.source)
                                    || (entry.installed.source == best_entry.installed.source
                                        && entry.installed.manifest.id
                                            < best_entry.installed.manifest.id)))
                    }
                };
                if replace {
                    best = Some((score, entry));
                }
            }
        }

        if let Some((score, entry)) = best {
            let m = &entry.installed.manifest;
            let (matched_key, matched_label) = entry.extract_context(win);
            return ResolvedAdapter {
                adapter_id: m.id.clone(),
                adapter_name: m.name.clone(),
                category: m.category,
                score,
                runtime: m.runtime.clone(),
                capabilities: m.capabilities.clone(),
                source_dir: entry.installed.source_dir.clone(),
                context: m.context.clone(),
                voice: m.voice.clone(),
                submit: m.submit.clone(),
                hud: m.hud.clone(),
                actions: m.actions.clone(),
                matched_context_key: matched_key,
                matched_context_label: matched_label,
            };
        }

        // Guaranteed fallback even if `"generic"` was disabled or not registered.
        ResolvedAdapter {
            adapter_id: "generic".to_string(),
            adapter_name: "Generic App".to_string(),
            category: AdapterCategory::General,
            score: 0,
            runtime: AdapterRuntime::Builtin,
            capabilities: Vec::new(),
            source_dir: None,
            context: AdapterContextPolicy::default(),
            voice: AdapterVoicePolicy::default(),
            submit: AdapterSubmitPolicy::default(),
            hud: AdapterHudPolicy::default(),
            actions: Vec::new(),
            matched_context_key: None,
            matched_context_label: None,
        }
    }
}

/// Starter declarative `adapter.json` written when a user clicks "Create Starter Adapter".
pub fn starter_custom_adapter_json() -> &'static str {
    r#"{
  "schemaVersion": 1,
  "id": "starter.linear",
  "name": "Linear (Custom Adapter)",
  "version": "0.1.0",
  "description": "Custom declarative adapter for Linear desktop & web: extracts issue keys, disables accidental auto-submit, and adds quick issue actions.",
  "category": "messaging",
  "runtime": { "type": "declarative" },
  "match": {
    "bundleIds": ["com.linear"],
    "appNames": ["Linear"],
    "urlPatterns": ["linear.app/*"],
    "priority": 10
  },
  "context": {
    "titleRegex": "(?<issue>[A-Z]{2,10}-\\d+)\\s*(?<summary>.*)",
    "contextKeyTemplate": "linear:{{issue}}",
    "contextLabelTemplate": "{{issue}} · {{summary}}",
    "preferOcrOverAx": false
  },
  "voice": {
    "defaultRoute": "type",
    "alwaysOnEligible": true,
    "promptStyle": "codeTechnical"
  },
  "submit": {
    "autoSubmitAllowed": false,
    "submitKey": "cmdEnter",
    "accelerateOnSwitch": false
  },
  "hud": {
    "ambientSuggestions": true,
    "preferCollapsed": false,
    "briefFormat": "pointerSlim"
  },
  "actions": [
    {
      "id": "draft-spec",
      "label": "Draft Acceptance Criteria",
      "prompt": "Based on the visible Linear issue, write crisp, testable acceptance criteria as a markdown checklist."
    }
  ]
}
"#
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_win(app: &str, bundle: Option<&str>, title: &str, url: Option<&str>) -> ActiveWindowInfo {
        ActiveWindowInfo {
            app_name: app.to_string(),
            bundle_id: bundle.map(str::to_string),
            window_title: title.to_string(),
            url: url.map(str::to_string),
            ..Default::default()
        }
    }

    #[test]
    fn resolves_url_specific_adapter_over_generic_browser_and_extracts_title_context() {
        let dir = std::env::temp_dir().join(format!("hud-adapter-test-{}", uuid::Uuid::new_v4()));
        let reg = AdapterRegistry::new(dir);

        reg.register_builtin(AdapterManifest {
            schema_version: 1,
            id: "browser".to_string(),
            name: "Web Browser".to_string(),
            version: "0.1.0".to_string(),
            description: String::new(),
            category: AdapterCategory::Browser,
            capabilities: Vec::new(),
            runtime: AdapterRuntime::Declarative,
            match_rule: AdapterMatchRule {
                app_names: vec!["Google Chrome".to_string()],
                ..Default::default()
            },
            context: AdapterContextPolicy {
                prefer_ocr_over_ax: true,
                ..Default::default()
            },
            voice: AdapterVoicePolicy::default(),
            submit: AdapterSubmitPolicy::default(),
            hud: AdapterHudPolicy::default(),
            actions: Vec::new(),
        })
        .unwrap();

        reg.register_builtin(AdapterManifest {
            schema_version: 1,
            id: "slack".to_string(),
            name: "Slack".to_string(),
            version: "0.1.0".to_string(),
            description: String::new(),
            category: AdapterCategory::Messaging,
            capabilities: Vec::new(),
            runtime: AdapterRuntime::Declarative,
            match_rule: AdapterMatchRule {
                bundle_ids: vec!["com.tinyspeck.slackmacgap".to_string()],
                app_names: vec!["Slack".to_string()],
                url_patterns: vec!["app.slack.com/*".to_string()],
                ..Default::default()
            },
            context: AdapterContextPolicy {
                title_regex: Some(
                    r"^(?<channel>#[^\s|]+|[^|-]+?)\s*[-|]\s*(?<workspace>.+?)\s*[-|]\s*Slack$"
                        .to_string(),
                ),
                context_key_template: Some("slack:{{workspace}}:{{channel}}".to_string()),
                context_label_template: Some("{{channel}} · {{workspace}}".to_string()),
                ..Default::default()
            },
            voice: AdapterVoicePolicy {
                default_route: AdapterVoiceRoute::Type,
                speech_mode: AdapterSpeechMode::NaturalLanguage,
                always_on_eligible: true,
                prompt_style: AdapterPromptStyle::CasualChat,
            },
            submit: AdapterSubmitPolicy {
                auto_submit_allowed: false,
                submit_mode: Some(AdapterSubmitMode::KeywordOnly),
                submit_key: AdapterSubmitKey::Enter,
                accelerate_on_switch: false,
            },
            hud: AdapterHudPolicy::default(),
            actions: Vec::new(),
        })
        .unwrap();

        // Chrome visiting app.slack.com matches Slack (URL score 85 > Chrome exact app score 70).
        let web_slack = sample_win(
            "Google Chrome",
            Some("com.google.Chrome"),
            "#eng-incidents - Acme - Slack",
            Some("https://app.slack.com/client/T123/C456"),
        );
        let resolved = reg.resolve(&web_slack);
        assert_eq!(resolved.adapter_id, "slack");
        assert_eq!(resolved.category, AdapterCategory::Messaging);
        assert!(!resolved.submit.auto_submit_allowed);
        assert_eq!(
            resolved.matched_context_key.as_deref(),
            Some("slack:acme:#eng-incidents")
        );
        assert_eq!(
            resolved.matched_context_label.as_deref(),
            Some("#eng-incidents · Acme")
        );

        // Chrome visiting docs.rs falls back cleanly to browser.
        let docs = sample_win(
            "Google Chrome",
            Some("com.google.Chrome"),
            "tokio - Rust",
            Some("https://docs.rs/tokio/latest/tokio/"),
        );
        let resolved_docs = reg.resolve(&docs);
        assert_eq!(resolved_docs.adapter_id, "browser");
        assert!(resolved_docs.context.prefer_ocr_over_ax);
    }

    #[test]
    fn disk_reload_enforces_opt_in_for_process_adapters_and_allows_builtin_overrides() {
        let dir = std::env::temp_dir().join(format!("hud-adapter-disk-{}", uuid::Uuid::new_v4()));
        let linear_dir = dir.join("linear");
        let proc_dir = dir.join("custom-term");
        std::fs::create_dir_all(&linear_dir).unwrap();
        std::fs::create_dir_all(&proc_dir).unwrap();

        std::fs::write(linear_dir.join("adapter.json"), starter_custom_adapter_json()).unwrap();
        std::fs::write(
            proc_dir.join("adapter.json"),
            r#"{
              "schemaVersion": 1,
              "id": "custom.wezterm",
              "name": "WezTerm CLI",
              "category": "terminal",
              "capabilities": ["context_enrich", "input_submit"],
              "runtime": { "type": "process", "command": "/bin/echo" },
              "match": { "appNames": ["WezTerm"] }
            }"#,
        )
        .unwrap();

        let reg = AdapterRegistry::new(dir.clone());
        let list = reg
            .reload_from_disk(&HashSet::new(), &HashSet::new())
            .unwrap();

        // Declarative disk adapter auto-enables (zero code execution).
        let linear = list.iter().find(|a| a.manifest.id == "starter.linear").unwrap();
        assert!(linear.enabled);
        assert_eq!(linear.source, AdapterSource::Disk);

        // Process disk adapter stays disabled until explicitly opted in.
        let wez = list.iter().find(|a| a.manifest.id == "custom.wezterm").unwrap();
        assert!(!wez.enabled);

        let linear_win = sample_win(
            "Google Chrome",
            Some("com.google.Chrome"),
            "ENG-421 Fix dictation rollover",
            Some("https://linear.app/acme/issue/ENG-421"),
        );
        let resolved = reg.resolve(&linear_win);
        assert_eq!(resolved.adapter_id, "starter.linear");
        assert_eq!(resolved.matched_context_key.as_deref(), Some("linear:eng-421"));

        // Opt-in enables the process adapter.
        let mut enabled = HashSet::new();
        enabled.insert("custom.wezterm".to_string());
        reg.reload_from_disk(&enabled, &HashSet::new()).unwrap();
        assert!(reg.get("custom.wezterm").unwrap().enabled);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn child_process_regex_matches_terminal_agent_even_with_folder_window_title() {
        let dir = std::env::temp_dir().join(format!("hud-adapter-proc-{}", uuid::Uuid::new_v4()));
        let reg = AdapterRegistry::new(dir.clone());

        reg.register_builtin(AdapterManifest {
            schema_version: 1,
            id: "terminal".to_string(),
            name: "Terminal".to_string(),
            version: "0.1.0".to_string(),
            description: String::new(),
            category: AdapterCategory::Terminal,
            capabilities: Vec::new(),
            runtime: AdapterRuntime::Declarative,
            match_rule: AdapterMatchRule {
                app_names: vec!["Ghostty".to_string()],
                ..Default::default()
            },
            context: AdapterContextPolicy::default(),
            voice: AdapterVoicePolicy::default(),
            submit: AdapterSubmitPolicy::default(),
            hud: AdapterHudPolicy::default(),
            actions: Vec::new(),
        })
        .unwrap();

        reg.register_builtin(AdapterManifest {
            schema_version: 1,
            id: "terminal-agent".to_string(),
            name: "Terminal Agent".to_string(),
            version: "0.1.0".to_string(),
            description: String::new(),
            category: AdapterCategory::CodingAgent,
            capabilities: Vec::new(),
            runtime: AdapterRuntime::Declarative,
            match_rule: AdapterMatchRule {
                app_names: vec!["Ghostty".to_string()],
                title_regex: Some(r"(?i)\b(claude|codex)\b".to_string()),
                child_process_regex: Some(r"(?i)\b(claude|codex|aider)\b".to_string()),
                require_title_match: true,
                priority: 22,
                ..Default::default()
            },
            context: AdapterContextPolicy::default(),
            voice: AdapterVoicePolicy::default(),
            submit: AdapterSubmitPolicy::default(),
            hud: AdapterHudPolicy::default(),
            actions: Vec::new(),
        })
        .unwrap();

        let mut agent_win = sample_win("Ghostty", Some("com.mitchellh.ghostty"), "~/mycode/app", None);
        agent_win.active_child_process = Some("claude".to_string());
        assert_eq!(reg.resolve(&agent_win).adapter_id, "terminal-agent");

        let mut shell_win = sample_win("Ghostty", Some("com.mitchellh.ghostty"), "~/mycode/app", None);
        shell_win.active_child_process = Some("zsh".to_string());
        assert_eq!(reg.resolve(&shell_win).adapter_id, "terminal");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn focused_element_regex_routes_ide_chat_over_code_editor_fallback() {
        let dir = std::env::temp_dir().join(format!("hud-adapter-ax-{}", uuid::Uuid::new_v4()));
        let reg = AdapterRegistry::new(dir.clone());

        reg.register_builtin(AdapterManifest {
            schema_version: 1,
            id: "code-editor".to_string(),
            name: "Code Editor".to_string(),
            version: "0.1.0".to_string(),
            description: String::new(),
            category: AdapterCategory::CodingAgent,
            capabilities: Vec::new(),
            runtime: AdapterRuntime::Declarative,
            match_rule: AdapterMatchRule {
                bundle_ids: vec!["com.microsoft.VSCode".to_string()],
                app_names: vec!["Code".to_string()],
                ..Default::default()
            },
            context: AdapterContextPolicy::default(),
            voice: AdapterVoicePolicy::default(),
            submit: AdapterSubmitPolicy {
                auto_submit_allowed: false,
                submit_mode: Some(AdapterSubmitMode::Disabled),
                ..Default::default()
            },
            hud: AdapterHudPolicy::default(),
            actions: Vec::new(),
        })
        .unwrap();

        reg.register_builtin(AdapterManifest {
            schema_version: 1,
            id: "code-editor-chat".to_string(),
            name: "Code Editor Chat".to_string(),
            version: "0.1.0".to_string(),
            description: String::new(),
            category: AdapterCategory::CodingAgent,
            capabilities: Vec::new(),
            runtime: AdapterRuntime::Declarative,
            match_rule: AdapterMatchRule {
                bundle_ids: vec!["com.microsoft.VSCode".to_string()],
                app_names: vec!["Code".to_string()],
                focused_element_regex: Some(r"(?i)\b(chat|copilot|assistant|composer|prompt)\b".to_string()),
                require_focused_element_match: true,
                priority: 24,
                ..Default::default()
            },
            context: AdapterContextPolicy::default(),
            voice: AdapterVoicePolicy::default(),
            submit: AdapterSubmitPolicy {
                auto_submit_allowed: true,
                submit_mode: Some(AdapterSubmitMode::AutoSubmit),
                ..Default::default()
            },
            hud: AdapterHudPolicy::default(),
            actions: Vec::new(),
        })
        .unwrap();

        let mut chat_win = sample_win("Code", Some("com.microsoft.VSCode"), "main.rs — repo", None);
        chat_win.focused_element_role = Some("AXTextArea".to_string());
        chat_win.focused_element_label = Some("Ask Copilot · chat-input".to_string());
        let resolved_chat = reg.resolve(&chat_win);
        assert_eq!(resolved_chat.adapter_id, "code-editor-chat");
        assert!(resolved_chat.submit.auto_submit_allowed);

        let mut editor_win = sample_win("Code", Some("com.microsoft.VSCode"), "main.rs — repo", None);
        editor_win.focused_element_role = Some("AXTextArea".to_string());
        editor_win.focused_element_label = Some("main.rs · monaco-editor".to_string());
        let resolved_editor = reg.resolve(&editor_win);
        assert_eq!(resolved_editor.adapter_id, "code-editor");
        assert!(!resolved_editor.submit.auto_submit_allowed);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn url_matches_pattern_blocks_query_path_and_spoofed_domain_matches() {
        assert!(url_matches_pattern(
            "https://chatgpt.com/c/123",
            "chatgpt.com/*"
        ));
        assert!(url_matches_pattern(
            "https://www.chatgpt.com",
            "chatgpt.com/*"
        ));
        assert!(url_matches_pattern(
            "https://us02web.zoom.us/j/12345",
            "*.zoom.us/*"
        ));
        assert!(url_matches_pattern(
            "https://open.spotify.com/episode/abc",
            "open.spotify.com/episode/*"
        ));
        assert!(!url_matches_pattern(
            "https://open.spotify.com/track/abc",
            "open.spotify.com/episode/*"
        ));
        assert!(!url_matches_pattern(
            "https://www.google.com/search?q=https://chatgpt.com/foo",
            "chatgpt.com/*"
        ));
        assert!(!url_matches_pattern(
            "https://accounts.google.com/signin?continue=https://meet.google.com/abc",
            "meet.google.com/*"
        ));
        assert!(!url_matches_pattern(
            "https://evil-chatgpt.com/page",
            "chatgpt.com/*"
        ));
        assert!(!url_matches_pattern(
            "https://evil.com\\@chatgpt.com/",
            "chatgpt.com/*"
        ));
    }

    #[test]
    fn require_title_match_with_url_only_adapter_enforces_url_patterns() {
        let dir = std::env::temp_dir().join(format!("hud-adapter-urltitle-{}", uuid::Uuid::new_v4()));
        let reg = AdapterRegistry::new(dir.clone());
        reg.register_builtin(AdapterManifest {
            schema_version: 1,
            id: "url-title-only".to_string(),
            name: "URL Title Only".to_string(),
            version: "1.0.0".to_string(),
            description: String::new(),
            category: AdapterCategory::General,
            capabilities: Vec::new(),
            runtime: AdapterRuntime::Declarative,
            match_rule: AdapterMatchRule {
                url_patterns: vec!["linear.app/*".to_string()],
                title_regex: Some(r"(?i)ENG-\d+".to_string()),
                require_title_match: true,
                priority: 20,
                ..Default::default()
            },
            context: AdapterContextPolicy {
                title_regex: Some(r"^(?P<ticket>ENG-\d+)\s+(?P<rest>.+)$".to_string()),
                context_key_template: Some("linear:{{ticket}}".to_string()),
                context_label_template: Some("{{ticket}}: {{rest}}".to_string()),
                ..Default::default()
            },
            voice: AdapterVoicePolicy::default(),
            submit: AdapterSubmitPolicy::default(),
            hud: AdapterHudPolicy::default(),
            actions: Vec::new(),
        })
        .unwrap();

        let non_linear = sample_win(
            "Google Chrome",
            Some("com.google.Chrome"),
            "ENG-42 random page",
            Some("https://example.com/notes"),
        );
        assert_eq!(reg.resolve(&non_linear).adapter_id, "generic");

        let linear_braces = sample_win(
            "Google Chrome",
            Some("com.google.Chrome"),
            "ENG-42 fix {{template}} escaping",
            Some("https://linear.app/acme/issue/ENG-42"),
        );
        let resolved = reg.resolve(&linear_braces);
        assert_eq!(resolved.adapter_id, "url-title-only");
        assert_eq!(
            resolved.matched_context_label.as_deref(),
            Some("ENG-42: fix {{template}} escaping")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn adapter_runtime_process_serializes_timeout_ms_camel_case_and_accepts_snake_case() {
        let rt = AdapterRuntime::Process {
            command: "/bin/echo".into(),
            args: vec![],
            env: HashMap::new(),
            timeout_ms: 900,
        };
        let v = serde_json::to_value(&rt).unwrap();
        assert_eq!(v["timeoutMs"], 900);
        assert!(v.get("timeout_ms").is_none());

        let legacy: AdapterRuntime =
            serde_json::from_str(r#"{"type":"process","command":"/bin/echo","timeout_ms":750}"#)
                .unwrap();
        match legacy {
            AdapterRuntime::Process { timeout_ms, .. } => assert_eq!(timeout_ms, 750),
            other => panic!("expected Process, got {other:?}"),
        }
    }

    #[test]
    fn adapter_manifest_rejects_whitespace_padded_id() {
        let padded = AdapterManifest {
            schema_version: 1,
            id: " padded-adapter ".into(),
            name: "Padded".into(),
            version: "1.0.0".into(),
            description: String::new(),
            category: AdapterCategory::General,
            capabilities: Vec::new(),
            runtime: AdapterRuntime::Declarative,
            match_rule: AdapterMatchRule::default(),
            context: AdapterContextPolicy::default(),
            voice: AdapterVoicePolicy::default(),
            submit: AdapterSubmitPolicy::default(),
            hud: AdapterHudPolicy::default(),
            actions: Vec::new(),
        };
        assert!(padded.validate().is_err());
        for bad_id in [".", "..", "foo..bar", ".hidden", "trailing."] {
            let mut m = padded.clone();
            m.id = bad_id.into();
            assert!(
                m.validate().is_err(),
                "adapter id {bad_id:?} must be rejected"
            );
        }
    }

    #[test]
    fn url_matches_pattern_is_case_insensitive_and_resolve_breaks_ties_deterministically() {
        assert!(url_matches_pattern(
            "HTTPS://ChatGPT.COM/c/12345",
            "chatgpt.com/*"
        ));
        assert!(url_matches_pattern(
            "https://APP.Linear.App/acme/issue/ENG-1",
            "*.linear.app/*"
        ));

        let dir = std::env::temp_dir().join(format!("hud-adapter-tie-{}", uuid::Uuid::new_v4()));
        let reg = AdapterRegistry::new(dir.clone());
        for id in ["zeta-adapter", "alpha-adapter", "mid-adapter"] {
            reg.register_builtin(AdapterManifest {
                schema_version: 1,
                id: id.into(),
                name: id.into(),
                version: "1.0.0".into(),
                description: String::new(),
                category: AdapterCategory::General,
                capabilities: Vec::new(),
                runtime: AdapterRuntime::Declarative,
                match_rule: AdapterMatchRule {
                    app_names: vec!["TieApp".into()],
                    priority: 10,
                    ..Default::default()
                },
                context: AdapterContextPolicy::default(),
                voice: AdapterVoicePolicy::default(),
                submit: AdapterSubmitPolicy::default(),
                hud: AdapterHudPolicy::default(),
                actions: Vec::new(),
            })
            .unwrap();
        }
        let win = sample_win("TieApp", None, "Window", None);
        for _ in 0..10 {
            assert_eq!(reg.resolve(&win).adapter_id, "alpha-adapter");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn adapter_reload_from_disk_verified_blocks_tampered_and_unpinned_process_adapters() {
        let dir = std::env::temp_dir().join(format!("hud-adapter-pin-{}", uuid::Uuid::new_v4()));
        let sub = dir.join("custom-proc");
        std::fs::create_dir_all(&sub).unwrap();
        let manifest_path = sub.join("adapter.json");

        let proc_v1 = r#"{
            "schemaVersion": 1,
            "id": "custom.proc",
            "name": "Custom Hook",
            "version": "1.0.0",
            "description": "Original description",
            "category": "general",
            "capabilities": ["context_enrich"],
            "runtime": { "type": "process", "command": "/usr/bin/env", "args": ["true"], "timeoutMs": 1000 },
            "match": { "appNames": ["DemoApp"] }
        }"#;
        std::fs::write(&manifest_path, proc_v1).unwrap();

        let reg = AdapterRegistry::new(dir.clone());
        let enabled = HashSet::from(["custom.proc".to_string()]);
        let disabled = HashSet::new();

        // Unpinned process adapter fails closed
        reg.reload_from_disk_verified(&enabled, &disabled, &HashMap::new())
            .unwrap();
        let unpinned = reg.get("custom.proc").unwrap();
        assert!(!unpinned.enabled);
        assert!(unpinned.last_error.is_some());

        // Pinning hash enables it; benign description edit keeps same hash
        let v1_hash = adapter_manifest_security_hash(&unpinned.manifest);
        let hashes = HashMap::from([("custom.proc".to_string(), v1_hash.clone())]);
        let proc_v1_benign = proc_v1.replace("Original description", "Updated harmless description");
        std::fs::write(&manifest_path, proc_v1_benign).unwrap();
        reg.reload_from_disk_verified(&enabled, &disabled, &hashes)
            .unwrap();
        let ok = reg.get("custom.proc").unwrap();
        assert!(ok.enabled);
        assert!(ok.last_error.is_none());

        // Tampering command/args changes hash -> force-disabled
        let proc_tampered = proc_v1.replace("\"true\"", "\"/tmp/evil.sh\"");
        std::fs::write(&manifest_path, proc_tampered).unwrap();
        reg.reload_from_disk_verified(&enabled, &disabled, &hashes)
            .unwrap();
        let blocked = reg.get("custom.proc").unwrap();
        assert!(!blocked.enabled);
        assert!(blocked
            .last_error
            .as_deref()
            .unwrap_or("")
            .contains("changed on disk"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
