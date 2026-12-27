//! App Adapter extensibility commands and startup wiring.
//!
//! Mirrors `tools::extensibility` for `<config>/computer-hud/adapters/*` so users and
//! third-party contributors can add declarative (`adapter.json`) or CLI process-hook adapters
//! for any desktop app or web URL without rebuilding Computer HUD.

use crate::{open_or_reveal_path_blocking, spawn_save_settings, AppState};
use context_engine::AdapterRouteHint;
use dictation_core::{
    resolve_dictation_submit_policy_with_adapter, AdapterSubmitHint, DictationSubmitPolicy,
    DictationSubmitResolution, SubmitKeyKind,
};
use hud_sdk::{
    starter_custom_adapter_json, AdapterBriefFormat, AdapterCategory, AdapterSpeechMode,
    AdapterSubmitKey, AdapterSubmitMode, AdapterVoiceRoute, InstalledAdapter, ResolvedAdapter,
};
use shared_types::{ActiveWindowInfo, HudEvent, SttConfig};
use std::collections::HashSet;
use std::path::PathBuf;
use tauri::State;

/// Converts a `ResolvedAdapter` into a lightweight `AdapterRouteHint` for `context-engine`.
/// Returns `None` for the `"generic"` fallback so generic heuristics apply cleanly.
pub fn adapter_route_hint(resolved: &ResolvedAdapter) -> Option<AdapterRouteHint> {
    if resolved.adapter_id == "generic" {
        return None;
    }
    let default_dictate = match resolved.voice.default_route {
        AdapterVoiceRoute::Type => Some(true),
        AdapterVoiceRoute::Ask | AdapterVoiceRoute::MeetingMic => Some(false),
        AdapterVoiceRoute::Auto => None,
    };
    Some(AdapterRouteHint {
        is_meeting: resolved.category == AdapterCategory::Meeting,
        is_media: resolved.category == AdapterCategory::Media,
        is_coding_agent: resolved.category == AdapterCategory::CodingAgent,
        is_shell_command_translate: resolved.voice.speech_mode
            == AdapterSpeechMode::CommandTranslate,
        is_speech_disabled: resolved.voice.speech_mode == AdapterSpeechMode::Disabled,
        default_dictate,
        brief_ready: resolved.hud.brief_format == AdapterBriefFormat::PointerSlim,
        prefer_transcript_drawer: resolved.hud.prefer_transcript_drawer,
    })
}

/// Converts a `ResolvedAdapter`'s submit policy into a `dictation_core::AdapterSubmitHint`.
/// Returns `None` for the `"generic"` fallback.
pub fn adapter_submit_hint(resolved: &ResolvedAdapter) -> Option<AdapterSubmitHint> {
    if resolved.adapter_id == "generic" {
        return None;
    }
    let policy = match resolved.submit.effective_submit_mode() {
        AdapterSubmitMode::AutoSubmit => DictationSubmitPolicy::AutoSubmit,
        AdapterSubmitMode::KeywordOnly => DictationSubmitPolicy::KeywordOnly,
        AdapterSubmitMode::Disabled => DictationSubmitPolicy::Disabled,
    };
    let submit_key = match resolved.submit.submit_key {
        AdapterSubmitKey::CmdEnter => SubmitKeyKind::CmdReturn,
        AdapterSubmitKey::Enter | AdapterSubmitKey::AdapterCustom => SubmitKeyKind::Return,
    };
    Some(AdapterSubmitHint {
        policy,
        submit_key,
        accelerate_on_switch: resolved.submit.accelerate_on_switch,
        is_surface_specific: matches!(
            resolved.adapter_id.as_str(),
            "code-editor-chat" | "terminal-agent"
        ),
    })
}

/// Single-source-of-truth dictation submit resolver backed by `AppState.adapter_registry`.
pub fn resolve_dictation_submit_for_window(
    state: &AppState,
    win: &ActiveWindowInfo,
    stt_cfg: &SttConfig,
) -> DictationSubmitResolution {
    let resolved = state.adapter_registry.resolve(win);
    let hint = adapter_submit_hint(&resolved);
    resolve_dictation_submit_policy_with_adapter(
        &win.app_name,
        &win.window_title,
        win.url.as_deref(),
        &stt_cfg.dictation_auto_submit_apps,
        stt_cfg.dictation_auto_submit_enabled,
        stt_cfg.ask_send_keyword_enabled,
        hint,
    )
}

/// Maps a resolved adapter category to a compact bucket label for local voice dataset metadata.
pub fn adapter_app_category(resolved: &ResolvedAdapter) -> &'static str {
    match resolved.category {
        AdapterCategory::CodingAgent => "code",
        AdapterCategory::Terminal => "terminal",
        AdapterCategory::Messaging => "chat",
        AdapterCategory::Browser => "browser",
        AdapterCategory::Meeting => "meeting",
        AdapterCategory::Media => "media",
        AdapterCategory::General => "other",
    }
}

pub fn default_adapters_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("adapters")
}

/// Registers adapter enrichers and ensures disk adapters are synced with current settings.
pub fn init_adapters_on_startup(state: &AppState) {
    let (enabled, disabled, approved_hashes) = {
        let s = state.settings.read();
        (
            s.enabled_adapters.iter().cloned().collect::<HashSet<_>>(),
            s.disabled_adapters.iter().cloned().collect::<HashSet<_>>(),
            s.approved_adapter_hashes.clone(),
        )
    };
    if let Err(err) =
        state
            .adapter_registry
            .reload_from_disk_verified(&enabled, &disabled, &approved_hashes)
    {
        tracing::warn!(%err, app = shared_types::brand::APP_NAME, "failed to load adapters on startup");
    }
    adapters::register_adapter_enrichers(state.adapter_registry.clone());
}

#[tauri::command]
pub fn list_installed_adapters(state: State<'_, AppState>) -> Vec<InstalledAdapter> {
    state.adapter_registry.list()
}

#[tauri::command]
pub fn resolve_active_adapter(state: State<'_, AppState>) -> ResolvedAdapter {
    let win = state.focused_window.read().clone().unwrap_or_default();
    state.adapter_registry.resolve(&win)
}

#[tauri::command]
pub fn reload_installed_adapters(
    state: State<'_, AppState>,
) -> Result<Vec<InstalledAdapter>, String> {
    let (enabled, disabled, approved_hashes) = {
        let s = state.settings.read();
        (
            s.enabled_adapters.iter().cloned().collect::<HashSet<_>>(),
            s.disabled_adapters.iter().cloned().collect::<HashSet<_>>(),
            s.approved_adapter_hashes.clone(),
        )
    };
    let list = state
        .adapter_registry
        .reload_from_disk_verified(&enabled, &disabled, &approved_hashes)
        .map_err(|e| e.to_string())?;
    let _ = state.events_tx.send(HudEvent::AdaptersUpdated);
    Ok(list)
}

#[tauri::command]
pub fn set_adapter_enabled(
    state: State<'_, AppState>,
    adapter_id: String,
    enabled: bool,
) -> Result<Vec<InstalledAdapter>, String> {
    let trimmed = adapter_id.trim();
    if trimmed.is_empty() {
        return Err("adapter_id cannot be empty".to_string());
    }
    let Some(updated_adapter) = state.adapter_registry.set_enabled(trimmed, enabled) else {
        return Err(format!("adapter `{trimmed}` not found"));
    };
    if enabled {
        state.adapter_registry.set_last_error(trimmed, None);
    }

    let approved_hash = if enabled && updated_adapter.source != hud_sdk::AdapterSource::Builtin {
        Some(hud_sdk::adapter_manifest_security_hash(
            &updated_adapter.manifest,
        ))
    } else {
        None
    };

    let updated_settings = {
        let mut s = state.settings.write();
        s.enabled_adapters.retain(|id| id != trimmed);
        s.disabled_adapters.retain(|id| id != trimmed);
        if enabled {
            s.enabled_adapters.push(trimmed.to_string());
            if let Some(hash) = approved_hash {
                s.approved_adapter_hashes.insert(trimmed.to_string(), hash);
            }
        } else {
            s.disabled_adapters.push(trimmed.to_string());
            s.approved_adapter_hashes.remove(trimmed);
        }
        s.clone()
    };
    spawn_save_settings(state.settings.clone());
    let _ = state
        .events_tx
        .send(HudEvent::SettingsUpdated(Box::new(updated_settings)));
    let _ = state.events_tx.send(HudEvent::AdaptersUpdated);
    Ok(state.adapter_registry.list())
}

#[tauri::command]
pub async fn open_adapters_folder(state: State<'_, AppState>) -> Result<(), String> {
    let dir = state.adapter_registry.adapters_dir().to_path_buf();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create adapters dir: {e}"))?;
        open_or_reveal_path_blocking(&dir, false)
    })
    .await
    .map_err(|e| format!("open adapters folder error: {e}"))?
}

#[tauri::command]
pub fn create_starter_adapter(
    state: State<'_, AppState>,
) -> Result<Vec<InstalledAdapter>, String> {
    let adapter_dir = state.adapter_registry.adapters_dir().join("starter-linear");
    std::fs::create_dir_all(&adapter_dir)
        .map_err(|e| format!("failed to create starter adapter dir: {e}"))?;
    std::fs::write(
        adapter_dir.join("adapter.json"),
        starter_custom_adapter_json(),
    )
    .map_err(|e| format!("failed to write starter adapter.json: {e}"))?;

    let starter_hash = serde_json::from_str::<hud_sdk::AdapterManifest>(starter_custom_adapter_json())
        .ok()
        .map(|m| hud_sdk::adapter_manifest_security_hash(&m));

    let updated_settings = {
        let mut s = state.settings.write();
        s.disabled_adapters.retain(|id| id != "starter.linear");
        if !s.enabled_adapters.iter().any(|id| id == "starter.linear") {
            s.enabled_adapters.push("starter.linear".to_string());
        }
        if let Some(hash) = starter_hash {
            s.approved_adapter_hashes
                .insert("starter.linear".to_string(), hash);
        }
        s.clone()
    };
    spawn_save_settings(state.settings.clone());

    let enabled: HashSet<String> = updated_settings.enabled_adapters.iter().cloned().collect();
    let disabled: HashSet<String> = updated_settings.disabled_adapters.iter().cloned().collect();
    let list = state
        .adapter_registry
        .reload_from_disk_verified(&enabled, &disabled, &updated_settings.approved_adapter_hashes)
        .map_err(|e| e.to_string())?;
    let _ = state
        .events_tx
        .send(HudEvent::SettingsUpdated(Box::new(updated_settings)));
    let _ = state.events_tx.send(HudEvent::AdaptersUpdated);
    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;
    use context_engine::{evaluate_active_tools, ContextSignals, ToolOverrides};
    use shared_types::VoiceAppRoutingConfig;

    #[test]
    fn raw_shell_terminal_routes_to_command_translate_while_terminal_agent_dictates() {
        let dir = std::env::temp_dir().join(format!("hud-ext-test-{}", uuid::Uuid::new_v4()));
        let reg = adapters::init_adapter_registry(dir, &[], &[]);

        // 1. Raw zsh in Ghostty -> CommandTranslate -> routes to Ask HUD, no auto-submit
        let zsh_win = ActiveWindowInfo {
            app_name: "Ghostty".to_string(),
            window_title: "zsh — ~/mycode/computer-hud".to_string(),
            focused_element_editable: Some(true),
            ..Default::default()
        };
        let zsh_resolved = reg.resolve(&zsh_win);
        let zsh_route = evaluate_active_tools(
            &ContextSignals {
                focused_window: zsh_win.clone(),
                voice_app_routing: VoiceAppRoutingConfig::default(),
                adapter_hint: adapter_route_hint(&zsh_resolved),
                ..Default::default()
            },
            &ToolOverrides::default(),
        );
        assert!(!zsh_route.dictate_ready);
        assert!(zsh_route.reason.contains("Shell terminal"));
        let zsh_submit = resolve_dictation_submit_policy_with_adapter(
            &zsh_win.app_name,
            &zsh_win.window_title,
            None,
            &[],
            true,
            true,
            adapter_submit_hint(&zsh_resolved),
        );
        assert_eq!(zsh_submit.policy, DictationSubmitPolicy::Disabled);

        // 2. Claude Code running inside Ghostty -> NaturalLanguage -> dictates + AutoSubmit
        let claude_win = ActiveWindowInfo {
            app_name: "Ghostty".to_string(),
            window_title: "claude — computer-hud".to_string(),
            focused_element_editable: Some(true),
            ..Default::default()
        };
        let claude_resolved = reg.resolve(&claude_win);
        let claude_route = evaluate_active_tools(
            &ContextSignals {
                focused_window: claude_win.clone(),
                voice_app_routing: VoiceAppRoutingConfig::default(),
                adapter_hint: adapter_route_hint(&claude_resolved),
                ..Default::default()
            },
            &ToolOverrides::default(),
        );
        assert!(claude_route.dictate_ready);
        let claude_submit = resolve_dictation_submit_policy_with_adapter(
            &claude_win.app_name,
            &claude_win.window_title,
            None,
            &[],
            true,
            true,
            adapter_submit_hint(&claude_resolved),
        );
        assert_eq!(claude_submit.policy, DictationSubmitPolicy::AutoSubmit);
        assert!(claude_submit.can_accelerate_on_switch);

        // 3. GitHub PR in Chrome -> KeywordOnly + CmdReturn
        let gh_win = ActiveWindowInfo {
            app_name: "Google Chrome".to_string(),
            url: Some("https://github.com/acme/hud/pull/99".to_string()),
            ..Default::default()
        };
        let gh_resolved = reg.resolve(&gh_win);
        let gh_submit = resolve_dictation_submit_policy_with_adapter(
            &gh_win.app_name,
            &gh_win.window_title,
            gh_win.url.as_deref(),
            &[],
            true,
            true,
            adapter_submit_hint(&gh_resolved),
        );
        assert_eq!(gh_submit.policy, DictationSubmitPolicy::KeywordOnly);
        assert_eq!(gh_submit.submit_key, SubmitKeyKind::CmdReturn);

        // 4. Spotlight resolves to system-utility -> Disabled (no contradiction with defaults)
        let spotlight_win = ActiveWindowInfo {
            app_name: "Spotlight".to_string(),
            ..Default::default()
        };
        let spotlight_resolved = reg.resolve(&spotlight_win);
        let spotlight_submit = resolve_dictation_submit_policy_with_adapter(
            &spotlight_win.app_name,
            &spotlight_win.window_title,
            None,
            &dictation_core::default_auto_submit_apps(),
            true,
            true,
            adapter_submit_hint(&spotlight_resolved),
        );
        assert_eq!(spotlight_submit.policy, DictationSubmitPolicy::Disabled);
    }
}
