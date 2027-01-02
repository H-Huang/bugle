//! Grounded conversational Settings & Capabilities Assistant for Ask HUD chat.
//!
//! Uses the user's configured primary LLM (cloud, Ollama, or built-in local embedded LLM)
//! with the live sanitized Settings Capability Catalog to:
//! 1. Explain how Bugle features work and honestly report whether something is supported,
//!    partially supported, or not supported yet.
//! 2. Map plain-English symptom complaints or goals (e.g. "hide that floating bubble",
//!    "stop pressing enter early", "ignore Spotify") to concrete, typed `proposedChanges`.
//!
//! Safety invariants:
//! - Never includes API keys, tokens, or secrets in any prompt sent to an LLM.
//! - Only proposes changes; the frontend validates every operation against typed bounds
//!   and risk tiers and requires explicit user click ("Apply") with 1-click Undo.

use crate::*;
use serde::{Deserialize, Serialize};
use shared_types::{ModelConfig, ProviderKind};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Duration;

const SETTINGS_ASSISTANT_SYSTEM_PROMPT: &str = "\
You are the built-in Settings & Capabilities Assistant for Bugle (a local-first desktop AI HUD).
You receive:
- `catalog`: the authoritative JSON list of Bugle's real settings (`capabilities`), their live current values, allowed types/options/ranges, whether `editable` is true, and known `unsupported` capabilities.
- `history`: optional recent settings-chat turns for conversational follow-ups.
- `prompt`: the user's latest question, complaint, or request.

Rules (STRICT):
1. Return ONLY valid JSON with this exact shape (no markdown fences, no commentary outside JSON):
   {
     \"supportStatus\": \"supported\" | \"partiallySupported\" | \"notSupported\" | \"info\",
     \"answer\": \"1-3 concise, friendly sentences answering the question and referencing current live values when relevant.\",
     \"proposedChanges\": [
       { \"capabilityId\": \"<exact id from catalog.capabilities>\", \"op\": \"set\" | \"add\" | \"remove\", \"value\": true | false | \"string\" | 123, \"reason\": \"short reason\" }
     ],
     \"relatedSettingIds\": [\"<exact settingId from catalog.capabilities>\"],
     \"followUpHint\": \"optional short next-step tip or null\"
   }
2. NEVER invent setting IDs, option values, or features that are not in `catalog`.
3. If the user asks about a feature in `catalog.unsupported` or anything clearly absent from `catalog.capabilities`, set `supportStatus` to \"notSupported\" (or \"partiallySupported\" if a close workaround exists), explain honestly, leave `proposedChanges` empty unless they asked to configure a real workaround, and cite any relevant `closestSettingIds` in `relatedSettingIds`.
4. Only emit `proposedChanges` for capabilities with `editable: true`:
   - `boolean` capabilities: `op: \"set\"`, `value: true` or `false` (JSON boolean, never a string).
   - `enum` capabilities: `op: \"set\"`, `value` MUST be one of the exact option keys listed before `(` in `options`.
   - `number` capabilities: `op: \"set\"`, `value` MUST be a JSON number within `range`.
   - `stringList` capabilities: `op: \"add\"` or `\"remove\"`, `value` MUST be a concise item string (e.g. \"Spotify\", \"Slack\").
5. NEVER propose changes for `editable: false` capabilities (API keys, mic picker, hotkeys, destructive data deletion); instead explain where to configure them in Settings using their exact `clickPath` and include their `settingId` in `relatedSettingIds`.
6. If the user only asked a question without asking to change anything (e.g. \"how does X work?\" or \"is X supported?\"), leave `proposedChanges` empty unless they clearly expressed frustration/intent to change it (e.g. \"this floating pill is annoying\", \"stop transcribing Spotify\", \"screen share mode\").
7. When telling the user where to click or how to test/change a setting manually, ALWAYS quote the exact `clickPath` from `catalog.capabilities` (e.g. `Settings → Voice → Dictation Style & Formatting → Default dictation style`) and exact button/option labels from `options`. NEVER invent or paraphrase tab labels (for example, the tab is literally `Voice`, never `Voice & Dictation`).
8. Keep `answer` concise, concrete, and jargon-free.";

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SettingsAssistantTurnInput {
    pub prompt: String,
    pub answer: String,
    #[serde(default)]
    pub applied_summary: Option<String>,
    #[serde(default)]
    pub related_setting_ids: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SettingsAssistantRequest {
    pub prompt: String,
    pub catalog_json: String,
    #[serde(default)]
    pub history: Vec<SettingsAssistantTurnInput>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SettingsPatchOpDto {
    pub capability_id: String,
    pub op: String,
    pub value: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SettingsAssistantResponse {
    pub llm_used: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_label: Option<String>,
    pub support_status: String,
    pub answer: String,
    #[serde(default)]
    pub proposed_changes: Vec<SettingsPatchOpDto>,
    #[serde(default)]
    pub related_setting_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow_up_hint: Option<String>,
}

enum SelectedAssistantModel {
    Remote {
        config: ModelConfig,
        api_key: Option<String>,
        label: String,
    },
    Embedded {
        model_id: String,
        label: String,
    },
}

fn select_settings_assistant_model(state: &AppState) -> Option<SelectedAssistantModel> {
    let settings = state.settings.read().clone();

    let try_remote = |mut cfg: ModelConfig| -> Option<SelectedAssistantModel> {
        if cfg.provider == ProviderKind::Embedded {
            return None;
        }
        let api_key = state.secrets.get_for_provider(&cfg.provider);
        let needs_key = matches!(
            cfg.provider,
            ProviderKind::OpenAi | ProviderKind::Anthropic | ProviderKind::Gemini
        );
        if needs_key
            && api_key
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty()
        {
            return None;
        }
        cfg.temperature = 0.1;
        cfg.max_tokens = 900;
        let label = cfg.model.clone();
        Some(SelectedAssistantModel::Remote {
            config: cfg,
            api_key,
            label,
        })
    };

    let try_embedded = |preferred: Option<&str>| -> Option<SelectedAssistantModel> {
        if !settings.local_chatbot_enabled {
            return None;
        }
        let pref = preferred
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&settings.anchor_pill.local_model.model);
        let ready_id = embedded_llm::resolve_downloaded_model_id(pref)?;
        Some(SelectedAssistantModel::Embedded {
            label: format!("Local AI · {ready_id}"),
            model_id: ready_id.to_string(),
        })
    };

    // 1. Respect user's configured primary model first.
    if settings.primary_model.provider == ProviderKind::Embedded {
        if let Some(m) = try_embedded(Some(&settings.primary_model.model)) {
            return Some(m);
        }
    } else if let Some(m) = try_remote(settings.primary_model.clone()) {
        return Some(m);
    }

    // 2. Fallback to watcher model if enabled and ready.
    if settings.use_watcher_model {
        if settings.watcher_model.provider == ProviderKind::Embedded {
            if let Some(m) = try_embedded(Some(&settings.watcher_model.model)) {
                return Some(m);
            }
        } else if let Some(m) = try_remote(settings.watcher_model.clone()) {
            return Some(m);
        }
    }

    // 3. Fallback to any downloaded built-in local AI model when primary cloud key isn't set.
    try_embedded(None)
}

fn strip_think_blocks(raw: &str) -> String {
    let mut out = raw.to_string();
    while let Some(start) = out.find("<think>") {
        if let Some(rel_end) = out[start..].find("</think>") {
            let end = start + rel_end + "</think>".len();
            out.replace_range(start..end, "");
        } else {
            out.truncate(start);
            break;
        }
    }
    out.trim().to_string()
}

fn extract_json_object_slice(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        return Some(trimmed);
    }
    // Strip markdown code fence if present.
    if let Some(fence_start) = trimmed.find("```") {
        let after_fence = &trimmed[fence_start + 3..];
        let after_lang = after_fence
            .find('\n')
            .map(|i| &after_fence[i + 1..])
            .unwrap_or(after_fence);
        if let Some(fence_end) = after_lang.rfind("```") {
            let inner = after_lang[..fence_end].trim();
            if let (Some(a), Some(b)) = (inner.find('{'), inner.rfind('}')) {
                if b > a {
                    return Some(&inner[a..=b]);
                }
            }
        }
    }
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    (end > start).then_some(&trimmed[start..=end])
}

fn normalize_support_status(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().replace(['_', '-', ' '], "").as_str() {
        "supported" => "supported".to_string(),
        "partiallysupported" | "partial" => "partiallySupported".to_string(),
        "notsupported" | "unsupported" => "notSupported".to_string(),
        _ => "info".to_string(),
    }
}

/// Parses raw LLM output into a structured `SettingsAssistantResponse`.
/// Returns `None` if the output cannot be parsed into valid JSON with a non-empty answer.
pub fn parse_settings_assistant_json(
    raw: &str,
    model_label: Option<String>,
) -> Option<SettingsAssistantResponse> {
    let cleaned = strip_think_blocks(raw);
    let json_slice = extract_json_object_slice(&cleaned)?;
    let val: serde_json::Value = serde_json::from_str(json_slice).ok()?;
    let obj = val.as_object()?;

    let answer = obj
        .get("answer")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_string();

    let support_status = obj
        .get("supportStatus")
        .or_else(|| obj.get("support_status"))
        .and_then(|v| v.as_str())
        .map(normalize_support_status)
        .unwrap_or_else(|| "info".to_string());

    let mut proposed_changes = Vec::new();
    if let Some(arr) = obj
        .get("proposedChanges")
        .or_else(|| obj.get("proposed_changes"))
        .and_then(|v| v.as_array())
    {
        for item in arr.iter().take(10) {
            let Some(m) = item.as_object() else {
                continue;
            };
            let Some(cap_id) = m
                .get("capabilityId")
                .or_else(|| m.get("capability_id"))
                .or_else(|| m.get("id"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let op = m
                .get("op")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or_else(|| "set".to_string());
            if !matches!(op.as_str(), "set" | "add" | "remove") {
                continue;
            }
            let Some(value) = m.get("value").cloned() else {
                continue;
            };
            if value.is_null() || value.is_object() || value.is_array() {
                continue;
            }
            let reason = m
                .get("reason")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            proposed_changes.push(SettingsPatchOpDto {
                capability_id: cap_id.to_string(),
                op,
                value,
                reason,
            });
        }
    }

    let related_setting_ids = obj
        .get("relatedSettingIds")
        .or_else(|| obj.get("related_setting_ids"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()))
                .take(6)
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    let follow_up_hint = obj
        .get("followUpHint")
        .or_else(|| obj.get("follow_up_hint"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    Some(SettingsAssistantResponse {
        llm_used: true,
        model_label,
        support_status,
        answer,
        proposed_changes,
        related_setting_ids,
        follow_up_hint,
    })
}

fn build_user_payload(req: &SettingsAssistantRequest) -> String {
    let history: Vec<serde_json::Value> = req
        .history
        .iter()
        .rev()
        .take(3)
        .rev()
        .map(|turn| {
            serde_json::json!({
                "prompt": turn.prompt.chars().take(240).collect::<String>(),
                "answer": turn.answer.chars().take(360).collect::<String>(),
                "appliedSummary": turn.applied_summary,
                "relatedSettingIds": turn.related_setting_ids,
            })
        })
        .collect();

    let catalog_val: serde_json::Value =
        serde_json::from_str(&req.catalog_json).unwrap_or_else(|_| serde_json::json!({}));

    serde_json::to_string(&serde_json::json!({
        "prompt": req.prompt.trim(),
        "history": history,
        "catalog": catalog_val,
    }))
    .unwrap_or_default()
}

fn fallback_no_llm() -> SettingsAssistantResponse {
    SettingsAssistantResponse {
        llm_used: false,
        model_label: None,
        support_status: "info".to_string(),
        answer: String::new(),
        proposed_changes: Vec::new(),
        related_setting_ids: Vec::new(),
        follow_up_hint: None,
    }
}

#[tauri::command]
pub async fn ask_settings_assistant(
    state: tauri::State<'_, AppState>,
    request: SettingsAssistantRequest,
) -> Result<SettingsAssistantResponse, String> {
    let prompt = request.prompt.trim();
    if prompt.is_empty() {
        return Ok(fallback_no_llm());
    }

    let Some(selected) = select_settings_assistant_model(state.inner()) else {
        return Ok(fallback_no_llm());
    };

    let user_text = build_user_payload(&request);

    let (raw_result, model_label) = match selected {
        SelectedAssistantModel::Remote {
            config,
            api_key,
            label,
        } => {
            let msg = VisionMessage {
                system_prompt: SETTINGS_ASSISTANT_SYSTEM_PROMPT.to_string(),
                user_text,
                image_base64: None,
                image_mime: String::new(),
            };
            let res = tokio::time::timeout(
                Duration::from_secs(18),
                complete_once(&config, api_key.as_deref(), &msg),
            )
            .await;
            let raw = match res {
                Ok(Ok(text)) => Ok(text),
                Ok(Err(err)) => Err(err.to_string()),
                Err(_) => Err("settings assistant request timed out".to_string()),
            };
            (raw, label)
        }
        SelectedAssistantModel::Embedded { model_id, label } => {
            let cancel_flag = Arc::new(AtomicBool::new(false));
            let cancel_timeout = cancel_flag.clone();
            let res = tokio::time::timeout(
                Duration::from_secs(24),
                embedded_llm::complete_embedded_once(
                    &model_id,
                    SETTINGS_ASSISTANT_SYSTEM_PROMPT,
                    &user_text,
                    0.1,
                    700,
                    cancel_flag,
                ),
            )
            .await;
            let raw = match res {
                Ok(Ok(text)) => Ok(text),
                Ok(Err(err)) => Err(err.to_string()),
                Err(_) => {
                    cancel_timeout.store(true, Ordering::Relaxed);
                    Err("built-in local AI settings assistant timed out".to_string())
                }
            };
            (raw, label)
        }
    };

    match raw_result {
        Ok(raw) => {
            if let Some(parsed) = parse_settings_assistant_json(&raw, Some(model_label)) {
                Ok(parsed)
            } else {
                tracing::debug!(
                    raw_len = raw.len(),
                    "Settings assistant returned non-JSON output; falling back to local guide"
                );
                Ok(fallback_no_llm())
            }
        }
        Err(err) => {
            tracing::debug!(%err, "Settings assistant LLM call failed; falling back to local guide");
            Ok(fallback_no_llm())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_clean_and_fenced_settings_assistant_json() {
        let raw = r#"<think>User wants to stop auto-submitting on timer and hide the floating pill.</think>
```json
{
  "supportStatus": "supported",
  "answer": "You can switch Smart Auto-Submit to switch-only mode and turn off the floating Anchor Pill.",
  "proposedChanges": [
    { "capabilityId": "voice-dictation-auto-submit-mode", "op": "set", "value": "switchOnly", "reason": "Avoid premature timer submission" },
    { "capabilityId": "anchor-pill-enabled", "op": "set", "value": false, "reason": "Hide floating pill" }
  ],
  "relatedSettingIds": ["voice-dictation-auto-submit", "anchor-pill-enabled"],
  "followUpHint": "You can undo either change anytime."
}
```"#;

        let parsed = parse_settings_assistant_json(raw, Some("gpt-4o".into()))
            .expect("should parse wrapped JSON");
        assert!(parsed.llm_used);
        assert_eq!(parsed.model_label.as_deref(), Some("gpt-4o"));
        assert_eq!(parsed.support_status, "supported");
        assert_eq!(parsed.proposed_changes.len(), 2);
        assert_eq!(
            parsed.proposed_changes[0].capability_id,
            "voice-dictation-auto-submit-mode"
        );
        assert_eq!(parsed.proposed_changes[0].value, serde_json::json!("switchOnly"));
        assert_eq!(parsed.proposed_changes[1].value, serde_json::json!(false));
        assert_eq!(
            parsed.related_setting_ids,
            vec!["voice-dictation-auto-submit", "anchor-pill-enabled"]
        );
    }

    #[test]
    fn normalizes_unsupported_status_and_drops_malformed_patch_ops() {
        let raw = r#"{
            "support_status": "not_supported",
            "answer": "Bugle does not support cloud sync yet.",
            "proposed_changes": [
                { "capabilityId": "good-one", "op": "add", "value": "Spotify" },
                { "capabilityId": "bad-op", "op": "delete_all", "value": true },
                { "capabilityId": "nested-bad", "op": "set", "value": {"nested": 1} }
            ],
            "related_setting_ids": ["data-storage"]
        }"#;

        let parsed = parse_settings_assistant_json(raw, None).expect("should parse");
        assert_eq!(parsed.support_status, "notSupported");
        assert_eq!(parsed.proposed_changes.len(), 1);
        assert_eq!(parsed.proposed_changes[0].capability_id, "good-one");
        assert_eq!(parsed.proposed_changes[0].op, "add");
        assert_eq!(parsed.proposed_changes[0].value, serde_json::json!("Spotify"));
    }

    #[test]
    fn returns_none_for_unparseable_or_empty_answer() {
        assert!(parse_settings_assistant_json("just plain text without json", None).is_none());
        assert!(parse_settings_assistant_json(r#"{"supportStatus":"info","answer":"   "}"#, None).is_none());
    }

    #[test]
    fn build_user_payload_bounds_history_to_last_three_turns() {
        let req = SettingsAssistantRequest {
            prompt: "Actually make it switch only".into(),
            catalog_json: r#"{"capabilities":[]}"#.into(),
            history: (1..=5)
                .map(|i| SettingsAssistantTurnInput {
                    prompt: format!("turn {i}"),
                    answer: format!("answer {i}"),
                    applied_summary: None,
                    related_setting_ids: vec![],
                })
                .collect(),
        };
        let payload = build_user_payload(&req);
        let parsed: serde_json::Value = serde_json::from_str(&payload).unwrap();
        let hist = parsed["history"].as_array().unwrap();
        assert_eq!(hist.len(), 3);
        assert_eq!(hist[0]["prompt"], "turn 3");
        assert_eq!(hist[2]["prompt"], "turn 5");
    }
}
