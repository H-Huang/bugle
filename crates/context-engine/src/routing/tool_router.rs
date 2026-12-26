use crate::routing::context_router::is_coding_agent_input_window;
use serde::{Deserialize, Serialize};
use shared_types::{ActiveWindowInfo, VoiceAppRoutingConfig, VoiceRoutingMode};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum HudScenario {
    Coding,
    Meeting,
    Interview,
    General,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum VoiceHotkeyAction {
    DictateApp,
    DictateHud,
    ToggleMeetingMic,
}

#[derive(Debug, Clone, Default)]
pub struct ContextSignals {
    pub focused_window: ActiveWindowInfo,
    pub hud_focused: bool,
    pub meeting_app_running_or_focused: bool,
    pub recent_system_speech: bool,
    pub dashcam_paused: bool,
    pub voice_app_routing: VoiceAppRoutingConfig,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ToolOverrides {
    #[serde(default)]
    pub dictate: Option<bool>,
    #[serde(default)]
    pub transcript_drawer: Option<bool>,
    #[serde(default)]
    pub meeting_mic: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ToolRouteState {
    pub scenario: HudScenario,
    pub dictate_ready: bool,
    pub transcript_recommended: bool,
    pub meeting_mic_recommended: bool,
    pub brief_ready: bool,
    pub voice_hotkey_action: VoiceHotkeyAction,
    pub reason: String,
}

const MEETING_APP_KEYWORDS: &[&str] = &[
    "zoom",
    "google meet",
    "microsoft teams",
    "webex",
    "facetime",
    "tuple",
    "around",
    "whereby",
    "gather",
    "chime",
    "bluejeans",
    "gotomeeting",
];

const MEETING_URL_KEYWORDS: &[&str] = &[
    "meet.google.com",
    "zoom.us",
    "teams.microsoft.com",
    "teams.live.com",
    "webex.com",
    "whereby.com",
    "huddle",
];

const CODING_INTERVIEW_URL_KEYWORDS: &[&str] = &[
    "coderpad",
    "leetcode",
    "codesignal",
    "hackerrank",
    "excalidraw",
    "replit",
    "codesandbox",
    "stackblitz",
    "github.com",
    "gitlab.com",
];

const TEXT_INPUT_APP_KEYWORDS: &[&str] = &[
    "slack",
    "notion",
    "linear",
    "obsidian",
    "notes",
    "messages",
    "mail",
    "superhuman",
    "discord",
    "figma",
    "docs",
];

pub fn is_meeting_window(win: &ActiveWindowInfo) -> bool {
    let app = win.app_name.to_ascii_lowercase();
    let title = win.window_title.to_ascii_lowercase();
    let url = win.url.as_deref().unwrap_or("").to_ascii_lowercase();

    if MEETING_APP_KEYWORDS.iter().any(|k| app.contains(k)) {
        return true;
    }
    if MEETING_URL_KEYWORDS.iter().any(|k| url.contains(k)) {
        return true;
    }
    if title.contains("huddle") || title.contains("google meet") || title.contains("zoom meeting") {
        return true;
    }
    false
}

pub fn is_ignored_audio_app(app_name: &str, ignored_apps: &[String]) -> bool {
    let lower = app_name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    ignored_apps.iter().any(|ignored| {
        let ig = ignored.trim().to_ascii_lowercase();
        !ig.is_empty() && (lower == ig || lower.contains(&ig))
    })
}

fn app_matches_list(app_name: &str, list: &[String]) -> bool {
    let lower = app_name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    list.iter().any(|entry| {
        let e = entry.trim().to_ascii_lowercase();
        !e.is_empty() && (lower == e || lower.contains(&e))
    })
}

/// Resolves whether voice input for `win` should live-type into the focused app (`true`)
/// or ask the HUD with automatic screen/page context (`false`).
///
/// Precedence:
/// 1. Explicit `ask_apps` entry -> `false` (Ask HUD)
/// 2. Explicit `type_apps` entry -> `true` (Type into app)
/// 3. `mode` default:
///    - `CodingApps`: `true` for coding/agent apps (Orca, Cursor, VS Code, terminals, etc.) OR when
///      the user's text cursor is focused inside an editable text field (`focused_element_editable == Some(true)`),
///      `false` otherwise (reading/browsing/highlighting asks the HUD)
///    - `AllApps`: `true`
///    - `SelectedAppsOnly`: `false`
pub fn resolve_voice_app_dictate(win: &ActiveWindowInfo, cfg: &VoiceAppRoutingConfig) -> bool {
    if app_matches_list(&win.app_name, &cfg.ask_apps) {
        return false;
    }
    if app_matches_list(&win.app_name, &cfg.type_apps) {
        return true;
    }
    match cfg.mode {
        VoiceRoutingMode::CodingApps => {
            is_coding_agent_input_window(win) || win.focused_element_editable == Some(true)
        }
        VoiceRoutingMode::AllApps => true,
        VoiceRoutingMode::SelectedAppsOnly => false,
    }
}

pub fn is_coding_or_text_window(win: &ActiveWindowInfo) -> bool {
    if is_coding_agent_input_window(win) {
        return true;
    }
    let app = win.app_name.to_ascii_lowercase();
    let title = win.window_title.to_ascii_lowercase();
    let url = win.url.as_deref().unwrap_or("").to_ascii_lowercase();

    if CODING_INTERVIEW_URL_KEYWORDS
        .iter()
        .any(|k| url.contains(k) || title.contains(k))
    {
        return true;
    }
    if TEXT_INPUT_APP_KEYWORDS.iter().any(|k| app.contains(k)) {
        return true;
    }
    false
}

/// Evaluates which tools should be armed/prioritized based on live computer context signals
/// and any explicit manual user overrides (which always take precedence).
pub fn evaluate_active_tools(
    signals: &ContextSignals,
    overrides: &ToolOverrides,
) -> ToolRouteState {
    let focused_is_meeting = is_meeting_window(&signals.focused_window);
    let active_system_speech = signals.recent_system_speech && !signals.dashcam_paused;
    let meeting_signal =
        focused_is_meeting || signals.meeting_app_running_or_focused || active_system_speech;
    let is_coding_agent = is_coding_agent_input_window(&signals.focused_window);
    let is_coding_or_text = is_coding_or_text_window(&signals.focused_window);
    let explicit_ask = app_matches_list(
        &signals.focused_window.app_name,
        &signals.voice_app_routing.ask_apps,
    );
    let explicit_type = !explicit_ask
        && app_matches_list(
            &signals.focused_window.app_name,
            &signals.voice_app_routing.type_apps,
        );
    let app_allows_dictate =
        resolve_voice_app_dictate(&signals.focused_window, &signals.voice_app_routing);

    let (scenario, mut dictate_ready, mut transcript_recommended, mut meeting_mic_recommended, brief_ready, mut reason) =
        if meeting_signal && is_coding_or_text && !focused_is_meeting {
            let interview_dictate = !explicit_ask
                && (app_allows_dictate
                    || (signals.voice_app_routing.mode != VoiceRoutingMode::SelectedAppsOnly
                        && is_coding_or_text));
            (
                HudScenario::Interview,
                interview_dictate,
                true,
                true,
                is_coding_agent,
                format!(
                    "Active call audio while working in {} — Transcript & {} ready",
                    non_empty_app(&signals.focused_window),
                    if interview_dictate { "Dictate" } else { "Ask HUD" }
                ),
            )
        } else if focused_is_meeting && !explicit_type && !explicit_ask {
            (
                HudScenario::Meeting,
                false,
                true,
                true,
                false,
                format!(
                    "Meeting context ({}) — Transcript prioritized, auto-dictation off",
                    non_empty_app(&signals.focused_window)
                ),
            )
        } else if is_coding_agent {
            (
                HudScenario::Coding,
                app_allows_dictate,
                false,
                false,
                true,
                if app_allows_dictate {
                    format!(
                        "Coding workspace ({}) — Voice types into app & Agent Brief ready",
                        non_empty_app(&signals.focused_window)
                    )
                } else {
                    format!(
                        "{} pinned to Ask HUD — Voice asks about active context",
                        non_empty_app(&signals.focused_window)
                    )
                },
            )
        } else {
            (
                HudScenario::General,
                app_allows_dictate,
                signals.meeting_app_running_or_focused,
                false,
                false,
                if app_allows_dictate {
                    format!(
                        "{} — Voice types into app",
                        non_empty_app(&signals.focused_window)
                    )
                } else {
                    format!(
                        "{} — Voice asks HUD with live page context",
                        non_empty_app(&signals.focused_window)
                    )
                },
            )
        };

    // Apply explicit user overrides (manual toggles always win until cleared).
    if let Some(d) = overrides.dictate {
        dictate_ready = d;
        reason = if d {
            "Dictate manually enabled".to_string()
        } else {
            "Dictate manually paused".to_string()
        };
    }
    if let Some(t) = overrides.transcript_drawer {
        transcript_recommended = t;
    }
    if let Some(m) = overrides.meeting_mic {
        meeting_mic_recommended = m;
    }

    let voice_hotkey_action = if signals.hud_focused {
        VoiceHotkeyAction::DictateHud
    } else if dictate_ready {
        VoiceHotkeyAction::DictateApp
    } else if focused_is_meeting && !explicit_ask && overrides.dictate != Some(false) {
        VoiceHotkeyAction::ToggleMeetingMic
    } else {
        VoiceHotkeyAction::DictateHud
    };

    ToolRouteState {
        scenario,
        dictate_ready,
        transcript_recommended,
        meeting_mic_recommended,
        brief_ready,
        voice_hotkey_action,
        reason,
    }
}

fn non_empty_app(win: &ActiveWindowInfo) -> &str {
    let trimmed = win.app_name.trim();
    if trimmed.is_empty() {
        "Active Window"
    } else {
        trimmed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn win(app: &str, title: &str, url: Option<&str>) -> ActiveWindowInfo {
        ActiveWindowInfo {
            app_name: app.to_string(),
            window_title: title.to_string(),
            url: url.map(str::to_string),
            ..Default::default()
        }
    }

    #[test]
    fn meeting_window_disarms_auto_dictation_and_surfaces_transcript() {
        let state = evaluate_active_tools(
            &ContextSignals {
                focused_window: win("Zoom", "Zoom Meeting", None),
                meeting_app_running_or_focused: true,
                recent_system_speech: true,
                ..Default::default()
            },
            &ToolOverrides::default(),
        );
        assert_eq!(state.scenario, HudScenario::Meeting);
        assert!(!state.dictate_ready);
        assert!(state.transcript_recommended);
        assert_eq!(state.voice_hotkey_action, VoiceHotkeyAction::ToggleMeetingMic);
    }

    #[test]
    fn coding_in_orca_enables_dictation_and_agent_brief() {
        let state = evaluate_active_tools(
            &ContextSignals {
                focused_window: win("Orca", "computer-hud — main", None),
                ..Default::default()
            },
            &ToolOverrides::default(),
        );
        assert_eq!(state.scenario, HudScenario::Coding);
        assert!(state.dictate_ready);
        assert!(state.brief_ready);
        assert!(!state.transcript_recommended);
        assert_eq!(state.voice_hotkey_action, VoiceHotkeyAction::DictateApp);
    }

    #[test]
    fn mixed_interview_zoom_audio_plus_coderpad_keeps_both_transcript_and_dictate_ready() {
        let state = evaluate_active_tools(
            &ContextSignals {
                focused_window: win(
                    "Google Chrome",
                    "CoderPad — Live Interview",
                    Some("https://app.coderpad.io/sandbox"),
                ),
                recent_system_speech: true,
                ..Default::default()
            },
            &ToolOverrides::default(),
        );
        assert_eq!(state.scenario, HudScenario::Interview);
        assert!(state.transcript_recommended);
        assert!(state.dictate_ready);
        assert_eq!(state.voice_hotkey_action, VoiceHotkeyAction::DictateApp);
    }

    #[test]
    fn manual_override_wins_over_auto_routing_and_hud_focus_routes_to_hud_prompt() {
        let overridden = evaluate_active_tools(
            &ContextSignals {
                focused_window: win("Zoom", "Zoom Meeting", None),
                meeting_app_running_or_focused: true,
                ..Default::default()
            },
            &ToolOverrides {
                dictate: Some(true),
                ..Default::default()
            },
        );
        assert!(overridden.dictate_ready);
        assert_eq!(overridden.voice_hotkey_action, VoiceHotkeyAction::DictateApp);

        let hud_focused = evaluate_active_tools(
            &ContextSignals {
                focused_window: win("Zoom", "Zoom Meeting", None),
                hud_focused: true,
                meeting_app_running_or_focused: true,
                ..Default::default()
            },
            &ToolOverrides::default(),
        );
        assert_eq!(hud_focused.voice_hotkey_action, VoiceHotkeyAction::DictateHud);
    }

    #[test]
    fn chrome_browsing_defaults_to_ask_hud_while_orca_coding_defaults_to_type() {
        let chrome = evaluate_active_tools(
            &ContextSignals {
                focused_window: win(
                    "Google Chrome",
                    "Rust Ownership Docs",
                    Some("https://doc.rust-lang.org/book/ch04-01-what-is-ownership.html"),
                ),
                ..Default::default()
            },
            &ToolOverrides::default(),
        );
        assert_eq!(chrome.scenario, HudScenario::General);
        assert!(!chrome.dictate_ready);
        assert_eq!(chrome.voice_hotkey_action, VoiceHotkeyAction::DictateHud);

        let orca = evaluate_active_tools(
            &ContextSignals {
                focused_window: win("Orca", "computer-hud — main", None),
                ..Default::default()
            },
            &ToolOverrides::default(),
        );
        assert_eq!(orca.scenario, HudScenario::Coding);
        assert!(orca.dictate_ready);
        assert_eq!(orca.voice_hotkey_action, VoiceHotkeyAction::DictateApp);
    }

    #[test]
    fn per_app_voice_routing_overrides_and_modes_work_deterministically() {
        // Pinning Chrome to `type_apps` enables typing in Chrome under CodingApps default.
        let chrome_type = evaluate_active_tools(
            &ContextSignals {
                focused_window: win("Google Chrome", "Gmail — Compose", Some("https://mail.google.com")),
                voice_app_routing: VoiceAppRoutingConfig {
                    mode: VoiceRoutingMode::CodingApps,
                    type_apps: vec!["Google Chrome".to_string()],
                    ask_apps: vec![],
                },
                ..Default::default()
            },
            &ToolOverrides::default(),
        );
        assert!(chrome_type.dictate_ready);
        assert_eq!(chrome_type.voice_hotkey_action, VoiceHotkeyAction::DictateApp);

        // Pinning Orca to `ask_apps` overrides CodingApps so Orca asks HUD instead of typing.
        let orca_ask = evaluate_active_tools(
            &ContextSignals {
                focused_window: win("Orca", "computer-hud — main", None),
                voice_app_routing: VoiceAppRoutingConfig {
                    mode: VoiceRoutingMode::CodingApps,
                    type_apps: vec![],
                    ask_apps: vec!["Orca".to_string()],
                },
                ..Default::default()
            },
            &ToolOverrides::default(),
        );
        assert!(!orca_ask.dictate_ready);
        assert_eq!(orca_ask.voice_hotkey_action, VoiceHotkeyAction::DictateHud);

        // AllApps types everywhere except apps listed in `ask_apps`.
        let all_apps_cfg = VoiceAppRoutingConfig {
            mode: VoiceRoutingMode::AllApps,
            type_apps: vec![],
            ask_apps: vec!["Google Chrome".to_string()],
        };
        assert!(!resolve_voice_app_dictate(
            &win("Google Chrome", "Docs", None),
            &all_apps_cfg
        ));
        assert!(resolve_voice_app_dictate(
            &win("Slack", "#eng", None),
            &all_apps_cfg
        ));

        // SelectedAppsOnly only types in explicitly listed `type_apps`.
        let selected_only = VoiceAppRoutingConfig {
            mode: VoiceRoutingMode::SelectedAppsOnly,
            type_apps: vec!["Orca".to_string()],
            ask_apps: vec![],
        };
        assert!(resolve_voice_app_dictate(
            &win("Orca", "main", None),
            &selected_only
        ));
        assert!(!resolve_voice_app_dictate(
            &win("Cursor", "lib.rs", None),
            &selected_only
        ));
    }

    #[test]
    fn background_system_speech_in_non_meeting_app_does_not_hijack_into_meeting_mode() {
        let state = evaluate_active_tools(
            &ContextSignals {
                focused_window: win("Google Chrome", "Docs — New Tab", Some("https://example.com")),
                recent_system_speech: true,
                voice_app_routing: VoiceAppRoutingConfig {
                    mode: VoiceRoutingMode::AllApps,
                    ..Default::default()
                },
                ..Default::default()
            },
            &ToolOverrides::default(),
        );
        assert!(state.dictate_ready);
        assert_eq!(state.voice_hotkey_action, VoiceHotkeyAction::DictateApp);
    }

    #[test]
    fn editable_caret_in_browser_routes_to_type_while_reading_routes_to_ask() {
        let cfg = VoiceAppRoutingConfig {
            mode: VoiceRoutingMode::CodingApps,
            type_apps: vec![],
            ask_apps: vec![],
        };
        let mut chrome_reading = win("Google Chrome", "GitHub PR #42", Some("https://github.com"));
        chrome_reading.focused_element_editable = Some(false);
        assert!(!resolve_voice_app_dictate(&chrome_reading, &cfg));

        let mut chrome_input = win("Google Chrome", "GitHub PR #42", Some("https://github.com"));
        chrome_input.focused_element_editable = Some(true);
        assert!(resolve_voice_app_dictate(&chrome_input, &cfg));

        // Explicit `ask_apps` pin still overrides even if an editable input is focused.
        let pinned_ask = VoiceAppRoutingConfig {
            mode: VoiceRoutingMode::CodingApps,
            type_apps: vec![],
            ask_apps: vec!["Google Chrome".to_string()],
        };
        assert!(!resolve_voice_app_dictate(&chrome_input, &pinned_ask));
    }

    #[test]
    fn ignored_audio_apps_matches_spotify_and_apple_music_case_insensitively() {
        let ignored = vec!["Spotify".to_string(), "Apple Music".to_string()];
        assert!(is_ignored_audio_app("spotify", &ignored));
        assert!(is_ignored_audio_app("Apple Music", &ignored));
        assert!(!is_ignored_audio_app("Zoom", &ignored));
    }
}
