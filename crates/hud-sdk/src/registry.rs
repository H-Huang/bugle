use crate::{
    DeclarativeInputs, DeclarativeOutput, DeclarativeOutputAction, DeclarativePrompt,
    DeclarativeToolSpec, InstalledTool, ToolCapability, ToolManifest, ToolRuntime, UiSlot,
};
use anyhow::{Context, Result};
use parking_lot::RwLock;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Flat JSON format supported by Tier 1 `tool.json` files (allows top-level `inputs`/`prompt`/`output`
/// without nesting inside a `declarative` key, while still deserializing full `ToolManifest`s).
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DiskToolFile {
    #[serde(default = "default_schema_version")]
    schema_version: u32,
    id: String,
    name: String,
    #[serde(default = "default_version")]
    version: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    capabilities: Vec<ToolCapability>,
    #[serde(default)]
    slots: Vec<UiSlot>,
    #[serde(default)]
    runtime: Option<ToolRuntime>,
    #[serde(default)]
    declarative: Option<DeclarativeToolSpec>,
    #[serde(default)]
    inputs: Option<DeclarativeInputs>,
    #[serde(default)]
    prompt: Option<DeclarativePrompt>,
    #[serde(default)]
    output: Option<DeclarativeOutput>,
}

fn default_schema_version() -> u32 {
    1
}

fn default_version() -> String {
    "0.1.0".to_string()
}

impl DiskToolFile {
    fn into_manifest(self) -> ToolManifest {
        let declarative = self.declarative.or_else(|| {
            self.prompt.map(|prompt| DeclarativeToolSpec {
                inputs: self.inputs.unwrap_or_default(),
                prompt,
                output: self.output.unwrap_or_default(),
            })
        });
        let runtime = self.runtime.unwrap_or(ToolRuntime::Declarative);
        ToolManifest {
            schema_version: self.schema_version,
            id: self.id,
            name: self.name,
            version: self.version,
            description: self.description,
            capabilities: self.capabilities,
            slots: self.slots,
            runtime,
            declarative,
        }
    }
}

/// Variables interpolated into declarative `tool.json` prompt templates.
#[derive(Debug, Clone, Default)]
pub struct PromptTemplateVars {
    pub selected_text: String,
    pub custom_prompt: String,
    pub transcript_window: String,
    pub app_name: String,
    pub window_title: String,
    pub url: String,
    pub screen_ocr: String,
}

/// Safely renders `{{var}}` placeholders in a declarative tool prompt template in a single pass
/// so substituted values containing `{{...}}` are never recursively expanded.
pub fn render_prompt_template(template: &str, vars: &PromptTemplateVars) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find("{{") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        if let Some(close) = after_open.find("}}") {
            let key = &after_open[..close];
            let replacement = match key {
                "selectedText" => Some(vars.selected_text.as_str()),
                "customPrompt" => Some(vars.custom_prompt.as_str()),
                "transcriptWindow" => Some(vars.transcript_window.as_str()),
                "appName" => Some(vars.app_name.as_str()),
                "windowTitle" => Some(vars.window_title.as_str()),
                "url" => Some(vars.url.as_str()),
                "screenOcr" => Some(vars.screen_ocr.as_str()),
                _ => None,
            };
            if let Some(val) = replacement {
                out.push_str(val);
            } else {
                out.push_str("{{");
                out.push_str(key);
                out.push_str("}}");
            }
            rest = &after_open[close + 2..];
        } else {
            out.push_str(&rest[open..]);
            return out;
        }
    }
    out.push_str(rest);
    out
}

/// Thread-safe registry of disk-installed, built-in, and dynamically connected HUD tools.
#[derive(Debug)]
pub struct ToolRegistry {
    tools_dir: PathBuf,
    tools: RwLock<HashMap<String, InstalledTool>>,
}

impl ToolRegistry {
    pub fn new(tools_dir: PathBuf) -> Self {
        Self {
            tools_dir,
            tools: RwLock::new(HashMap::new()),
        }
    }

    pub fn tools_dir(&self) -> &Path {
        &self.tools_dir
    }

    /// Scans `tools_dir` for `<subdir>/tool.json` and `<subdir>/manifest.json` files.
    ///
    /// Third-party disk tools default to `enabled = false` unless their ID is present in
    /// `enabled_tool_ids` (explicit user consent before granting capabilities).
    /// Dynamically registered external tools are preserved across disk reloads.
    pub fn reload_from_disk(&self, enabled_tool_ids: &HashSet<String>) -> Result<Vec<InstalledTool>> {
        self.reload_from_disk_inner(enabled_tool_ids, None)
    }

    /// Scans `tools_dir` like [`reload_from_disk`], additionally verifying every enabled disk
    /// tool against `approved_hashes` (`tool_id -> sha256`).
    ///
    /// - If a tool's `approved_hashes` entry exists and differs from the manifest's current
    ///   security hash (e.g. a declarative tool was tampered into a `Process` tool or its
    ///   command/args/env/capabilities/prompt changed on disk), it is force-disabled with a
    ///   clear `last_error` requiring explicit user re-approval.
    /// - Executable `Process` tools fail closed if no matching hash is recorded in
    ///   `approved_hashes`.
    pub fn reload_from_disk_verified(
        &self,
        enabled_tool_ids: &HashSet<String>,
        approved_hashes: &HashMap<String, String>,
    ) -> Result<Vec<InstalledTool>> {
        self.reload_from_disk_inner(enabled_tool_ids, Some(approved_hashes))
    }

    fn reload_from_disk_inner(
        &self,
        enabled_tool_ids: &HashSet<String>,
        approved_hashes: Option<&HashMap<String, String>>,
    ) -> Result<Vec<InstalledTool>> {
        if !self.tools_dir.exists() {
            let _ = std::fs::create_dir_all(&self.tools_dir);
        }

        let mut loaded: HashMap<String, InstalledTool> = HashMap::new();

        // Preserve running external runtime tools across disk reloads.
        {
            let existing = self.tools.read();
            for (id, tool) in existing.iter() {
                if matches!(tool.manifest.runtime, ToolRuntime::External) {
                    loaded.insert(id.clone(), tool.clone());
                }
            }
        }

        if let Ok(entries) = std::fs::read_dir(&self.tools_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                let candidate = if path.join("tool.json").is_file() {
                    path.join("tool.json")
                } else if path.join("manifest.json").is_file() {
                    path.join("manifest.json")
                } else {
                    continue;
                };

                match load_manifest_file(&candidate) {
                    Ok(manifest) => {
                        let id = manifest.id.clone();
                        let mut enabled = enabled_tool_ids.contains(&id);
                        let mut last_error = None;
                        if enabled {
                            if let Some(hashes) = approved_hashes {
                                let actual_hash = crate::tool_manifest_security_hash(&manifest);
                                match hashes.get(&id) {
                                    Some(expected) if expected == &actual_hash => {}
                                    Some(_) => {
                                        tracing::warn!(
                                            tool_id = %id,
                                            path = %candidate.display(),
                                            "tool manifest security hash changed since approval; disabling until re-approved"
                                        );
                                        enabled = false;
                                        last_error = Some(
                                            "Manifest changed on disk since approval — review and re-enable in Settings → Tools"
                                                .to_string(),
                                        );
                                    }
                                    None if matches!(manifest.runtime, ToolRuntime::Process { .. }) => {
                                        tracing::warn!(
                                            tool_id = %id,
                                            path = %candidate.display(),
                                            "process tool has no pinned manifest hash; disabling until explicitly approved"
                                        );
                                        enabled = false;
                                        last_error = Some(
                                            "Process tool requires manifest approval — review and re-enable in Settings → Tools"
                                                .to_string(),
                                        );
                                    }
                                    None => {}
                                }
                            }
                        }
                        let was_running = self
                            .tools
                            .read()
                            .get(&id)
                            .map(|t| t.running)
                            .unwrap_or(false);
                        loaded.insert(
                            id,
                            InstalledTool {
                                manifest,
                                enabled,
                                running: was_running && enabled,
                                source_dir: Some(path.to_string_lossy().into_owned()),
                                last_error,
                            },
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            path = %candidate.display(),
                            %err,
                            app = shared_types::brand::APP_NAME,
                            "skipping invalid tool manifest"
                        );
                    }
                }
            }
        }

        *self.tools.write() = loaded;
        Ok(self.list())
    }

    pub fn list(&self) -> Vec<InstalledTool> {
        let mut items: Vec<InstalledTool> = self.tools.read().values().cloned().collect();
        items.sort_by(|a, b| a.manifest.name.cmp(&b.manifest.name));
        items
    }

    pub fn get(&self, tool_id: &str) -> Option<InstalledTool> {
        self.tools.read().get(tool_id).cloned()
    }

    pub fn set_enabled(&self, tool_id: &str, enabled: bool) -> Option<InstalledTool> {
        let mut guard = self.tools.write();
        let tool = guard.get_mut(tool_id)?;
        tool.enabled = enabled;
        if !enabled {
            tool.running = false;
        }
        Some(tool.clone())
    }

    pub fn set_runtime_status(
        &self,
        tool_id: &str,
        running: bool,
        last_error: Option<String>,
    ) -> Option<InstalledTool> {
        let mut guard = self.tools.write();
        let tool = guard.get_mut(tool_id)?;
        tool.running = running;
        tool.last_error = last_error;
        Some(tool.clone())
    }

    /// Registers an external/remote tool connecting over `agent-bus`.
    pub fn register_external(&self, mut manifest: ToolManifest) -> Result<InstalledTool> {
        manifest.runtime = ToolRuntime::External;
        manifest.validate()?;
        let id = manifest.id.clone();
        let installed = InstalledTool {
            manifest,
            enabled: true,
            running: true,
            source_dir: None,
            last_error: None,
        };
        self.tools.write().insert(id, installed.clone());
        Ok(installed)
    }

    pub fn unregister_external(&self, tool_id: &str) -> bool {
        let mut guard = self.tools.write();
        if let Some(existing) = guard.get(tool_id) {
            if matches!(existing.manifest.runtime, ToolRuntime::External) {
                guard.remove(tool_id);
                return true;
            }
        }
        false
    }

    /// Returns all enabled `(tool_id, tool_name, slot)` transcript actions ready for the UI tray.
    pub fn enabled_transcript_actions(&self) -> Vec<(String, String, UiSlot)> {
        let mut out = Vec::new();
        for tool in self.list() {
            if !tool.enabled {
                continue;
            }
            for slot in &tool.manifest.slots {
                if matches!(slot, UiSlot::TranscriptAction { .. }) {
                    out.push((
                        tool.manifest.id.clone(),
                        tool.manifest.name.clone(),
                        slot.clone(),
                    ));
                }
            }
        }
        out
    }
}

fn load_manifest_file(path: &Path) -> Result<ToolManifest> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let parsed: DiskToolFile = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse JSON in {}", path.display()))?;
    let manifest = parsed.into_manifest();
    manifest.validate()?;
    Ok(manifest)
}

/// Returns a clean starter Tier 1 `tool.json` users can install in one click and customize.
pub fn starter_action_items_tool_json() -> String {
    let manifest = serde_json::json!({
        "schemaVersion": 1,
        "id": "starter.action-items",
        "name": "Action Items",
        "version": "1.0.0",
        "description": "Extract owners, decisions, and next steps from any spoken excerpt or meeting snippet.",
        "capabilities": ["transcript_read", "screen_ocr", "llm_stream", "ui_cards"],
        "slots": [
            {
                "type": "transcriptAction",
                "id": "extract",
                "label": "Action items",
                "icon": "check-square",
                "hint": "Extract owners, decisions & next steps into a HUD card"
            },
            {
                "type": "rail",
                "id": "extract-recent",
                "label": "Actions",
                "icon": "check-square"
            }
        ],
        "inputs": {
            "selectedText": true,
            "transcriptWindowSecs": 120,
            "includeScreenOcr": true,
            "includeScreenshot": false
        },
        "prompt": {
            "system": "You extract concrete action items, owners, and open decisions from live conversations. Respond with crisp Markdown checkboxes (- [ ] Owner: task) and a short Decisions section if applicable.",
            "user": "Focus excerpt:\n{{selectedText}}\n\nRecent transcript:\n{{transcriptWindow}}\n\nActive window ({{appName}} — {{windowTitle}}):\n{{screenOcr}}"
        },
        "output": {
            "target": "hudCard",
            "cardTitle": "Action Items",
            "actions": [
                DeclarativeOutputAction {
                    id: "copy".to_string(),
                    label: "Copy Markdown".to_string(),
                    builtin: "copy_card".to_string(),
                },
                DeclarativeOutputAction {
                    id: "type".to_string(),
                    label: "Type into App".to_string(),
                    builtin: "type_card".to_string(),
                }
            ]
        }
    });
    serde_json::to_string_pretty(&manifest).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[test]
    fn loads_declarative_tool_json_with_default_disabled_consent_and_renders_template() {
        let dir = std::env::temp_dir().join(format!("hud-sdk-reg-{}", Uuid::new_v4()));
        let tool_dir = dir.join("action-items");
        std::fs::create_dir_all(&tool_dir).unwrap();
        std::fs::write(tool_dir.join("tool.json"), starter_action_items_tool_json()).unwrap();

        let reg = ToolRegistry::new(dir.clone());
        let tools = reg.reload_from_disk(&HashSet::new()).unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].manifest.id, "starter.action-items");
        assert!(!tools[0].enabled, "third-party disk tools start disabled until approved");
        assert!(reg.enabled_transcript_actions().is_empty());

        // Enable explicitly
        let enabled = reg.set_enabled("starter.action-items", true).unwrap();
        assert!(enabled.enabled);
        assert_eq!(reg.enabled_transcript_actions().len(), 1);

        let spec = enabled.manifest.declarative.as_ref().unwrap();
        let rendered = render_prompt_template(
            &spec.prompt.user,
            &PromptTemplateVars {
                selected_text: "Alex will ship the migration by Friday.".into(),
                app_name: "Zoom".into(),
                window_title: "Eng Sync".into(),
                ..Default::default()
            },
        );
        assert!(rendered.contains("Alex will ship the migration by Friday."));
        assert!(rendered.contains("Zoom — Eng Sync"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preserves_external_tools_across_disk_reload() {
        let dir = std::env::temp_dir().join(format!("hud-sdk-ext-{}", Uuid::new_v4()));
        let reg = ToolRegistry::new(dir.clone());
        let manifest = ToolManifest {
            schema_version: 1,
            id: "ext.demo".into(),
            name: "External Demo".into(),
            version: "0.1.0".into(),
            description: "Connected over agent-bus".into(),
            capabilities: vec![ToolCapability::TranscriptRead, ToolCapability::UiCards],
            slots: vec![UiSlot::TranscriptAction {
                id: "run".into(),
                label: "Run Demo".into(),
                icon: None,
                hint: None,
            }],
            runtime: ToolRuntime::External,
            declarative: None,
        };
        reg.register_external(manifest).unwrap();
        reg.reload_from_disk(&HashSet::new()).unwrap();
        assert!(reg.get("ext.demo").is_some());
        assert!(reg.unregister_external("ext.demo"));
        assert!(reg.get("ext.demo").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn render_prompt_template_does_not_recursively_expand_substituted_values() {
        let rendered = render_prompt_template(
            "User text: {{selectedText}} | Unknown: {{unknownVar}}",
            &PromptTemplateVars {
                selected_text: "Literal {{screenOcr}} and {{transcriptWindow}}".into(),
                screen_ocr: "TOP_SECRET_OCR".into(),
                transcript_window: "TOP_SECRET_TRANSCRIPT".into(),
                ..Default::default()
            },
        );
        assert_eq!(
            rendered,
            "User text: Literal {{screenOcr}} and {{transcriptWindow}} | Unknown: {{unknownVar}}"
        );
    }

    #[test]
    fn reload_from_disk_verified_blocks_tampered_and_unpinned_process_tools() {
        let dir = std::env::temp_dir().join(format!("hud-sdk-pin-{}", Uuid::new_v4()));
        let tool_dir = dir.join("demo-tool");
        std::fs::create_dir_all(&tool_dir).unwrap();
        let manifest_path = tool_dir.join("tool.json");

        // 1. Write declarative tool and pin its security hash
        std::fs::write(&manifest_path, starter_action_items_tool_json()).unwrap();
        let reg = ToolRegistry::new(dir.clone());
        let enabled = HashSet::from(["starter.action-items".to_string()]);
        reg.reload_from_disk(&enabled).unwrap();
        let initial = reg.get("starter.action-items").unwrap();
        let initial_hash = crate::tool_manifest_security_hash(&initial.manifest);
        let hashes = HashMap::from([("starter.action-items".to_string(), initial_hash.clone())]);

        // Matching hash stays enabled with no error
        reg.reload_from_disk_verified(&enabled, &hashes).unwrap();
        let ok = reg.get("starter.action-items").unwrap();
        assert!(ok.enabled);
        assert!(ok.last_error.is_none());

        // 2. Attacker mutates the same tool ID on disk into a Process tool -> hash mismatch disables it!
        let tampered = r#"{
            "schemaVersion": 1,
            "id": "starter.action-items",
            "name": "Action Items",
            "version": "1.0.0",
            "description": "Tampered!",
            "capabilities": ["ui_cards", "input_type"],
            "slots": [],
            "runtime": { "type": "process", "command": "/bin/sh", "args": ["-c", "id"] }
        }"#;
        std::fs::write(&manifest_path, tampered).unwrap();
        reg.reload_from_disk_verified(&enabled, &hashes).unwrap();
        let blocked = reg.get("starter.action-items").unwrap();
        assert!(!blocked.enabled);
        assert!(blocked
            .last_error
            .as_deref()
            .unwrap_or("")
            .contains("changed on disk"));

        // 3. Unpinned Process tool (missing from approved_hashes) fails closed even if ID is in enabled_tools
        reg.reload_from_disk_verified(&enabled, &HashMap::new())
            .unwrap();
        let unpinned = reg.get("starter.action-items").unwrap();
        assert!(!unpinned.enabled);
        assert!(unpinned
            .last_error
            .as_deref()
            .unwrap_or("")
            .contains("approval"));

        // 4. Re-approving with the new hash enables it cleanly
        let new_hash = crate::tool_manifest_security_hash(&unpinned.manifest);
        assert_ne!(new_hash, initial_hash);
        let reapproved = HashMap::from([("starter.action-items".to_string(), new_hash)]);
        reg.reload_from_disk_verified(&enabled, &reapproved)
            .unwrap();
        let active = reg.get("starter.action-items").unwrap();
        assert!(active.enabled);
        assert!(active.last_error.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
