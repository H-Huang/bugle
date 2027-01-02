pub mod extensibility;
pub use hud_devtools::{dictation_trace, live_dictation};

use crate::AppState;
use chrono::Utc;
use context_engine::{evaluate_active_tools, ContextSignals, ToolOverrides, ToolRouteState};
use std::sync::atomic::Ordering;
use tauri::State;

pub fn compute_tool_route_state_for_window(
    state: &AppState,
    focused_window: shared_types::ActiveWindowInfo,
) -> ToolRouteState {
    let hud_focused = state.hud_focused.load(Ordering::Relaxed);
    let (dashcam_paused, voice_app_routing) = {
        let s = state.settings.read();
        (s.dashcam.paused, s.voice_app_routing.clone())
    };

    // Recent system-audio speech within the last 45s indicates live call/video dialogue.
    let recent_system_speech = state
        .last_system_speech_at
        .lock()
        .is_some_and(|ts| (Utc::now() - ts).num_seconds() <= 45);

    // Also check if a meeting window was recently focused in the rolling window buffer.
    let meeting_in_recent = state
        .recent_windows
        .lock()
        .list()
        .iter()
        .take(3)
        .any(|w| {
            state.adapter_registry.resolve(&w.window).category == hud_sdk::AdapterCategory::Meeting
        });

    let resolved = state.adapter_registry.resolve(&focused_window);
    let adapter_hint = crate::adapters_ext::adapter_route_hint(&resolved);

    let computer_meeting_active =
        context_engine::detect_active_meeting_from_activity(&state.computer_activity.read())
            .is_some();

    let signals = ContextSignals {
        focused_window,
        hud_focused,
        meeting_app_running_or_focused: computer_meeting_active
            || (meeting_in_recent && state.sys_audio.is_active()),
        recent_system_speech,
        dashcam_paused,
        voice_app_routing,
        adapter_hint,
    };
    let overrides = state.tool_overrides.read().clone();
    evaluate_active_tools(&signals, &overrides)
}

pub fn compute_tool_route_state(state: &AppState) -> ToolRouteState {
    let focused_window = state.focused_window.read().clone().unwrap_or_default();
    compute_tool_route_state_for_window(state, focused_window)
}

#[tauri::command]
pub fn get_tool_route_state(state: State<'_, AppState>) -> ToolRouteState {
    compute_tool_route_state(state.inner())
}

#[tauri::command]
pub fn set_tool_overrides(
    state: State<'_, AppState>,
    overrides: ToolOverrides,
) -> ToolRouteState {
    *state.tool_overrides.write() = overrides;
    compute_tool_route_state(state.inner())
}

/// Pins a specific app's voice routing action (`"type"` | `"ask"` | `"auto"`), persists settings,
/// clears any stale global `dictate` manual override so the per-app rule applies immediately, and
/// returns the recomputed `ToolRouteState`.
fn apply_voice_app_action(
    routing: &mut shared_types::VoiceAppRoutingConfig,
    app_name: &str,
    action: &str,
) -> Result<(), String> {
    let trimmed = app_name.trim();
    if trimmed.is_empty() {
        return Err("app_name cannot be empty".to_string());
    }
    let validated_action = match action.trim().to_ascii_lowercase().as_str() {
        "type" => "type",
        "ask" => "ask",
        "auto" => "auto",
        other => return Err(format!("unsupported voice app action `{other}`")),
    };
    let normalized = trimmed.to_ascii_lowercase();
    routing
        .type_apps
        .retain(|a| a.trim().to_ascii_lowercase() != normalized);
    routing
        .ask_apps
        .retain(|a| a.trim().to_ascii_lowercase() != normalized);
    match validated_action {
        "type" => routing.type_apps.push(trimmed.to_string()),
        "ask" => routing.ask_apps.push(trimmed.to_string()),
        "auto" => {}
        _ => unreachable!(),
    }
    Ok(())
}

#[tauri::command]
pub fn set_voice_app_action(
    state: State<'_, AppState>,
    app_name: String,
    action: String,
) -> Result<ToolRouteState, String> {
    let updated_settings = {
        let mut s = state.settings.write();
        apply_voice_app_action(&mut s.voice_app_routing, &app_name, &action)?;
        s.clone()
    };
    // Clear any temporary manual dictate override so the newly selected per-app rule takes effect immediately.
    state.tool_overrides.write().dictate = None;
    crate::spawn_save_settings(state.settings.clone());
    let _ = state
        .events_tx
        .send(shared_types::HudEvent::SettingsUpdated(Box::new(
            updated_settings,
        )));
    Ok(compute_tool_route_state(state.inner()))
}

/// Pins a specific app's dictation style preset (`"auto"` | `"casual"` | `"structured"` |
/// `"codeLiteral"`), persists settings, and returns the recomputed `ToolRouteState`.
fn apply_voice_app_style(
    routing: &mut shared_types::VoiceAppRoutingConfig,
    app_name: &str,
    style: &str,
) -> Result<(), String> {
    let trimmed = app_name.trim();
    if trimmed.is_empty() {
        return Err("app_name cannot be empty".to_string());
    }
    let validated_style = match style.trim().to_ascii_lowercase().as_str() {
        "auto" => shared_types::DictationStylePreset::Auto,
        "off" | "pure" | "none" | "raw" => shared_types::DictationStylePreset::Off,
        "casual" => shared_types::DictationStylePreset::Casual,
        "structured" => shared_types::DictationStylePreset::Structured,
        "codeliteral" | "code_literal" | "code-literal" => {
            shared_types::DictationStylePreset::CodeLiteral
        }
        other => return Err(format!("unsupported voice app style `{other}`")),
    };
    let normalized = trimmed.to_ascii_lowercase();
    routing
        .app_styles
        .retain(|k, _| k.trim().to_ascii_lowercase() != normalized);
    if validated_style != shared_types::DictationStylePreset::Auto {
        routing
            .app_styles
            .insert(trimmed.to_string(), validated_style);
    }
    Ok(())
}

#[tauri::command]
pub fn set_voice_app_style(
    state: State<'_, AppState>,
    app_name: String,
    style: String,
) -> Result<ToolRouteState, String> {
    let updated_settings = {
        let mut s = state.settings.write();
        apply_voice_app_style(&mut s.voice_app_routing, &app_name, &style)?;
        s.clone()
    };
    crate::spawn_save_settings(state.settings.clone());
    let _ = state
        .events_tx
        .send(shared_types::HudEvent::SettingsUpdated(Box::new(
            updated_settings,
        )));
    Ok(compute_tool_route_state(state.inner()))
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DictationStylePreviewRequest {
    pub app_name: String,
    pub text: String,
    #[serde(default)]
    pub default_style: Option<shared_types::DictationStylePreset>,
    #[serde(default)]
    pub app_styles: Option<std::collections::BTreeMap<String, shared_types::DictationStylePreset>>,
}

#[derive(Debug, Clone, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DictationStylePreviewVariants {
    pub off: String,
    pub casual: String,
    pub structured: String,
    pub code_literal: String,
}

#[derive(Debug, Clone, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DictationStylePreviewResponse {
    pub app_name: String,
    pub resolved_style: shared_types::DictationStylePreset,
    /// `"appOverride"` | `"defaultStyle"` | `"autoDetected"`
    pub resolution_source: String,
    /// Output with style formatting turned off (`Off` / pure dictation; still respects filler/vocab settings).
    pub baseline_output: String,
    /// Live streaming output while speaking under the resolved style.
    pub streaming_output: String,
    /// Finalized output when pausing/stopping under the resolved style.
    pub final_output: String,
    pub style_changed: bool,
    pub all_styles: DictationStylePreviewVariants,
}

fn style_resolution_source(
    app_name: &str,
    routing: &shared_types::VoiceAppRoutingConfig,
) -> &'static str {
    let app = app_name.trim().to_ascii_lowercase();
    if !app.is_empty() {
        let has_override = routing.app_styles.iter().any(|(rule_app, &preset)| {
            if preset == shared_types::DictationStylePreset::Auto {
                return false;
            }
            let norm = rule_app.trim().to_ascii_lowercase();
            !norm.is_empty() && (app == norm || app.contains(&norm) || norm.contains(&app))
        });
        if has_override {
            return "appOverride";
        }
    }
    if routing.default_style != shared_types::DictationStylePreset::Auto {
        return "defaultStyle";
    }
    "autoDetected"
}

pub(crate) fn compute_dictation_style_preview(
    app_name: &str,
    text: &str,
    routing: &shared_types::VoiceAppRoutingConfig,
    adapter_hint: Option<context_engine::AdapterRouteHint>,
    remove_filler_words: bool,
    custom_vocabulary: &[String],
    learned_terms: &[String],
) -> DictationStylePreviewResponse {
    let clean_app = app_name.trim();
    let synthetic_win = shared_types::ActiveWindowInfo {
        app_name: clean_app.to_string(),
        window_title: clean_app.to_string(),
        ..Default::default()
    };
    let resolved_style =
        context_engine::resolve_dictation_style_preset(&synthetic_win, routing, adapter_hint);
    let resolution_source = style_resolution_source(clean_app, routing).to_string();

    let base_pipeline = dictation_core::DictationTextPipeline::with_adaptive_vocabulary(
        remove_filler_words,
        custom_vocabulary,
        learned_terms,
        &[],
        &[],
    );
    let baseline_output = base_pipeline
        .clone()
        .with_style(dictation_core::DictationStyle::Standard)
        .apply_final(text);
    let active_pipeline = base_pipeline
        .clone()
        .with_style(crate::dictation::to_core_dictation_style(resolved_style));
    let streaming_output = active_pipeline.apply(text);
    let final_output = active_pipeline.apply_final(text);

    let all_styles = DictationStylePreviewVariants {
        off: baseline_output.clone(),
        casual: base_pipeline
            .clone()
            .with_style(dictation_core::DictationStyle::Casual)
            .apply_final(text),
        structured: base_pipeline
            .clone()
            .with_style(dictation_core::DictationStyle::Structured)
            .apply_final(text),
        code_literal: base_pipeline
            .with_style(dictation_core::DictationStyle::CodeLiteral)
            .apply_final(text),
    };

    DictationStylePreviewResponse {
        app_name: clean_app.to_string(),
        resolved_style,
        resolution_source,
        style_changed: final_output != baseline_output,
        baseline_output,
        streaming_output,
        final_output,
        all_styles,
    }
}

#[tauri::command]
pub fn preview_dictation_style(
    state: State<'_, AppState>,
    request: DictationStylePreviewRequest,
) -> DictationStylePreviewResponse {
    let (mut routing, stt_cfg) = {
        let s = state.settings.read();
        (s.voice_app_routing.clone(), s.stt.clone())
    };
    if let Some(default_style) = request.default_style {
        routing.default_style = default_style;
    }
    if let Some(app_styles) = request.app_styles {
        routing.app_styles = app_styles;
    }
    let learned_terms = if stt_cfg.auto_learn_vocabulary {
        state.voice_dataset.top_learned_pipeline_entries(24)
    } else {
        Vec::new()
    };
    let clean_app = request.app_name.trim();
    let synthetic_win = shared_types::ActiveWindowInfo {
        app_name: clean_app.to_string(),
        window_title: clean_app.to_string(),
        ..Default::default()
    };
    let resolved_adapter = state.adapter_registry.resolve(&synthetic_win);
    let adapter_hint = crate::adapters_ext::adapter_route_hint(&resolved_adapter);

    compute_dictation_style_preview(
        clean_app,
        &request.text,
        &routing,
        adapter_hint,
        stt_cfg.remove_filler_words,
        &stt_cfg.custom_vocabulary,
        &learned_terms,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_voice_app_action_rejects_invalid_action_without_mutating_existing_rule() {
        let mut routing = shared_types::VoiceAppRoutingConfig::default();
        routing.type_apps.push("Orca".to_string());
        routing.ask_apps.push("Safari".to_string());

        let err = apply_voice_app_action(&mut routing, "Orca", "invalid_mode").unwrap_err();
        assert!(err.contains("unsupported voice app action"));
        assert_eq!(routing.type_apps, vec!["Orca".to_string()]);
        assert_eq!(routing.ask_apps, vec!["Safari".to_string()]);

        // Valid transition moves app cleanly.
        apply_voice_app_action(&mut routing, "Orca", "ask").unwrap();
        assert!(routing.type_apps.is_empty());
        assert_eq!(
            routing.ask_apps,
            vec!["Safari".to_string(), "Orca".to_string()]
        );
    }

    #[test]
    fn apply_voice_app_style_validates_and_updates_case_insensitively() {
        let mut routing = shared_types::VoiceAppRoutingConfig::default();
        apply_voice_app_style(&mut routing, "Slack", "casual").unwrap();
        assert_eq!(
            routing.app_styles.get("Slack"),
            Some(&shared_types::DictationStylePreset::Casual)
        );

        let err = apply_voice_app_style(&mut routing, "Slack", "bogus").unwrap_err();
        assert!(err.contains("unsupported voice app style"));
        assert_eq!(
            routing.app_styles.get("Slack"),
            Some(&shared_types::DictationStylePreset::Casual)
        );

        apply_voice_app_style(&mut routing, "slack", "codeLiteral").unwrap();
        assert_eq!(routing.app_styles.len(), 1);
        assert_eq!(
            routing.app_styles.get("slack"),
            Some(&shared_types::DictationStylePreset::CodeLiteral)
        );

        apply_voice_app_style(&mut routing, "Slack", "off").unwrap();
        assert_eq!(
            routing.app_styles.get("Slack"),
            Some(&shared_types::DictationStylePreset::Off)
        );

        apply_voice_app_style(&mut routing, "Slack", "auto").unwrap();
        assert!(routing.app_styles.is_empty());
    }

    #[test]
    fn compute_dictation_style_preview_shows_all_presets_and_off_pure_dictation() {
        let mut routing = shared_types::VoiceAppRoutingConfig::default();

        // Auto Slack -> Casual drops trailing period on short single sentence
        let slack_preview = compute_dictation_style_preview(
            "Slack",
            "Sounds good.",
            &routing,
            None,
            true,
            &[],
            &[],
        );
        assert_eq!(
            slack_preview.resolved_style,
            shared_types::DictationStylePreset::Casual
        );
        assert_eq!(slack_preview.resolution_source, "autoDetected");
        assert_eq!(slack_preview.baseline_output, "Sounds good.");
        assert_eq!(slack_preview.final_output, "Sounds good");
        assert!(slack_preview.style_changed);

        // Auto Orca -> CodeLiteral expands spoken filenames
        let orca_preview = compute_dictation_style_preview(
            "Orca",
            "Open cargo dot toml and main dot rs.",
            &routing,
            None,
            true,
            &[],
            &[],
        );
        assert_eq!(
            orca_preview.resolved_style,
            shared_types::DictationStylePreset::CodeLiteral
        );
        assert_eq!(orca_preview.final_output, "Open Cargo.toml and main.rs.");
        assert_eq!(
            orca_preview.baseline_output,
            "Open cargo dot toml and main dot rs."
        );
        assert!(orca_preview.style_changed);

        // Global Off disables all style formatting (pure dictation)
        routing.default_style = shared_types::DictationStylePreset::Off;
        let off_preview = compute_dictation_style_preview(
            "Orca",
            "Open cargo dot toml and main dot rs.",
            &routing,
            None,
            true,
            &[],
            &[],
        );
        assert_eq!(
            off_preview.resolved_style,
            shared_types::DictationStylePreset::Off
        );
        assert_eq!(off_preview.resolution_source, "defaultStyle");
        assert_eq!(off_preview.final_output, off_preview.baseline_output);
        assert!(!off_preview.style_changed);
        // Side-by-side variants still show what each preset would do for clarity
        assert_eq!(
            off_preview.all_styles.code_literal,
            "Open Cargo.toml and main.rs."
        );
    }
}
