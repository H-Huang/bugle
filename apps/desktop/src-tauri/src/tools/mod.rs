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
#[tauri::command]
pub fn set_voice_app_action(
    state: State<'_, AppState>,
    app_name: String,
    action: String,
) -> Result<ToolRouteState, String> {
    let trimmed = app_name.trim().to_string();
    if trimmed.is_empty() {
        return Err("app_name cannot be empty".to_string());
    }
    let normalized = trimmed.to_ascii_lowercase();
    let updated_settings = {
        let mut s = state.settings.write();
        s.voice_app_routing
            .type_apps
            .retain(|a| a.trim().to_ascii_lowercase() != normalized);
        s.voice_app_routing
            .ask_apps
            .retain(|a| a.trim().to_ascii_lowercase() != normalized);
        match action.trim().to_ascii_lowercase().as_str() {
            "type" => s.voice_app_routing.type_apps.push(trimmed),
            "ask" => s.voice_app_routing.ask_apps.push(trimmed),
            "auto" => {}
            other => return Err(format!("unsupported voice app action `{other}`")),
        }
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
