use crate::routing::context_router::is_coding_agent_input_window;
use serde::{Deserialize, Serialize};
use shared_types::{
    ActiveWindowInfo, ComputerActivitySnapshot, DictationStylePreset, VisibleWindowSummary,
    VoiceAppRoutingConfig, VoiceRoutingMode,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum HudScenario {
    Coding,
    Meeting,
    General,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum VoiceHotkeyAction {
    DictateApp,
    DictateHud,
    ToggleMeetingMic,
}

/// Lightweight adapter-derived routing hints passed from `AdapterRegistry::resolve`
/// so `context-engine` stays decoupled from `hud-sdk` while honoring every built-in and
/// user-installed `adapter.json` policy as the single source of truth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AdapterRouteHint {
    pub is_meeting: bool,
    pub is_media: bool,
    pub is_coding_agent: bool,
    pub is_shell_command_translate: bool,
    pub is_speech_disabled: bool,
    pub default_dictate: Option<bool>,
    pub brief_ready: bool,
    pub prefer_transcript_drawer: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ContextSignals {
    pub focused_window: ActiveWindowInfo,
    pub hud_focused: bool,
    pub meeting_app_running_or_focused: bool,
    pub recent_system_speech: bool,
    pub dashcam_paused: bool,
    pub voice_app_routing: VoiceAppRoutingConfig,
    pub adapter_hint: Option<AdapterRouteHint>,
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
    #[serde(default)]
    pub dictation_style: DictationStylePreset,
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

const DEDICATED_MEETING_BUNDLE_KEYWORDS: &[&str] = &[
    "us.zoom.xos",
    "us.zoom.aomhost",
    "us.zoom.caphost",
    "zoom.us",
    "microsoft.teams",
    "apple.facetime",
    "webex",
    "app.tuple",
    "amazon.chime",
    "bluejeans",
    "gotomeeting",
];

/// Returns `true` for dedicated video/voice conferencing apps (Zoom, FaceTime, Teams, Webex,
/// Tuple, etc.) whose active CoreAudio output stream unambiguously indicates a live call —
/// strictly excluding general-purpose browsers (Chrome, Safari, Arc, Firefox) and general chat
/// apps (Slack, Discord) that play non-meeting media or notification chimes.
pub fn is_dedicated_meeting_audio_app(app_name: &str, bundle_id: Option<&str>) -> bool {
    let app = app_name.trim().to_ascii_lowercase();
    let bundle = bundle_id.unwrap_or("").trim().to_ascii_lowercase();

    if MEETING_APP_KEYWORDS.iter().any(|k| app.contains(k))
        || app == "aomhost"
        || app == "caphost"
    {
        return true;
    }
    DEDICATED_MEETING_BUNDLE_KEYWORDS
        .iter()
        .any(|k| bundle.contains(k))
}

/// Returns `true` for apps capable of hosting a call/meeting audio stream (dedicated meeting apps,
/// browsers for Google Meet / web calls, Slack Huddles, and Discord voice). Used to distinguish a
/// live meeting session from unrelated media players (e.g., Spotify, Music, VLC) after a call ends.
pub fn is_meeting_compatible_audio_app(app_name: &str, bundle_id: Option<&str>) -> bool {
    if is_dedicated_meeting_audio_app(app_name, bundle_id) {
        return true;
    }
    let lower = app_name.trim().to_ascii_lowercase();
    let bundle = bundle_id.unwrap_or("").trim().to_ascii_lowercase();
    lower.contains("chrome")
        || lower.contains("safari")
        || lower.contains("arc")
        || lower.contains("firefox")
        || lower.contains("brave")
        || lower.contains("edge")
        || lower.contains("slack")
        || lower.contains("discord")
        || bundle.contains("google.chrome")
        || bundle.contains("apple.safari")
        || bundle.contains("thebrowser.browser")
        || bundle.contains("mozilla.firefox")
        || bundle.contains("brave.browser")
        || bundle.contains("microsoft.edgemac")
        || bundle.contains("tinyspeck.slackmacgap")
        || bundle.contains("hnc.discord")
}

const MEETING_URL_KEYWORDS: &[&str] = &[
    "meet.google.com",
    "zoom.us",
    "teams.microsoft.com",
    "teams.live.com",
    "webex.com",
    "whereby.com",
    "messenger.com/groupcall",
    "messenger.com/call",
    "facebook.com/groupcall",
    "huddle",
];

const WEB_CODING_URL_KEYWORDS: &[&str] = &[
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

const CASUAL_STYLE_APP_KEYWORDS: &[&str] = &[
    "slack",
    "messages",
    "imessage",
    "discord",
    "whatsapp",
    "telegram",
    "signal",
    "messenger",
    "wechat",
    "line",
    "mattermost",
    "zulip",
];

const CASUAL_STYLE_URL_KEYWORDS: &[&str] = &[
    "app.slack.com",
    "discord.com",
    "web.whatsapp.com",
    "web.telegram.org",
    "messenger.com/t/",
    "x.com",
    "twitter.com",
    "threads.net",
    "reddit.com",
];

const CODE_LITERAL_APP_KEYWORDS: &[&str] = &[
    "orca",
    "cursor",
    "windsurf",
    "visual studio code",
    "vscode",
    "code",
    "zed",
    "xcode",
    "ghostty",
    "warp",
    "iterm",
    "terminal",
    "alacritty",
    "kitty",
    "wezterm",
    "intellij",
    "pycharm",
    "goland",
    "rustrover",
    "webstorm",
    "clion",
    "datagrip",
    "android studio",
    "sublime text",
    "neovide",
    "antigravity",
    "claude",
    "codex",
];

const STRUCTURED_STYLE_APP_KEYWORDS: &[&str] = &[
    "mail",
    "outlook",
    "superhuman",
    "spark",
    "notion",
    "obsidian",
    "notes",
    "pages",
    "microsoft word",
    "linear",
    "bear",
    "craft",
    "ulysses",
    "ia writer",
];

const STRUCTURED_STYLE_URL_KEYWORDS: &[&str] = &[
    "mail.google.com",
    "outlook.live.com",
    "outlook.office.com",
    "mail.superhuman.com",
    "app.fastmail.com",
    "mail.proton.me",
    "hey.com",
    "docs.google.com",
    "notion.so",
    "linear.app",
    "atlassian.net",
    "coda.io",
    "substack.com",
    "medium.com",
];

/// Resolves the concrete dictation style preset (`Casual`, `Structured`, or `CodeLiteral`)
/// for the focused window. Never returns `DictationStylePreset::Auto`.
///
/// Precedence:
/// 1. Explicit per-app override in `routing.app_styles` (exact case-insensitive match first,
///    then substring match; `Auto` entries are ignored).
/// 2. Explicit `routing.default_style` when not `Auto`.
/// 3. Automatic app/URL/adapter heuristics:
///    - IDEs, terminals & coding agents -> `CodeLiteral`
///    - Chat & messaging apps -> `Casual`
///    - Email, docs & general apps -> `Structured`
pub fn resolve_dictation_style_preset(
    win: &ActiveWindowInfo,
    routing: &VoiceAppRoutingConfig,
    adapter_hint: Option<AdapterRouteHint>,
) -> DictationStylePreset {
    let app = win.app_name.trim().to_ascii_lowercase();
    let url = win.url.as_deref().unwrap_or("").trim().to_ascii_lowercase();

    if !app.is_empty() && !routing.app_styles.is_empty() {
        // 1a. Exact case-insensitive match first
        for (rule_app, &preset) in &routing.app_styles {
            if preset == DictationStylePreset::Auto {
                continue;
            }
            let norm = rule_app.trim().to_ascii_lowercase();
            if !norm.is_empty() && app == norm {
                return preset;
            }
        }
        // 1b. Substring match fallback
        for (rule_app, &preset) in &routing.app_styles {
            if preset == DictationStylePreset::Auto {
                continue;
            }
            let norm = rule_app.trim().to_ascii_lowercase();
            if !norm.is_empty() && (app.contains(&norm) || norm.contains(&app)) {
                return preset;
            }
        }
    }

    if routing.default_style != DictationStylePreset::Auto {
        return routing.default_style;
    }

    // 3. Automatic category inference
    if adapter_hint.is_some_and(|h| h.is_coding_agent || h.is_shell_command_translate)
        || is_coding_agent_input_window(win)
        || CODE_LITERAL_APP_KEYWORDS.iter().any(|k| {
            if *k == "code" {
                app == "code" || app == "code - insiders"
            } else {
                app.contains(k)
            }
        })
        || WEB_CODING_URL_KEYWORDS.iter().any(|k| url.contains(k))
    {
        return DictationStylePreset::CodeLiteral;
    }

    if CASUAL_STYLE_APP_KEYWORDS.iter().any(|k| app.contains(k))
        || CASUAL_STYLE_URL_KEYWORDS.iter().any(|k| url.contains(k))
    {
        return DictationStylePreset::Casual;
    }

    if STRUCTURED_STYLE_APP_KEYWORDS.iter().any(|k| app.contains(k))
        || STRUCTURED_STYLE_URL_KEYWORDS.iter().any(|k| url.contains(k))
    {
        return DictationStylePreset::Structured;
    }

    DictationStylePreset::Structured
}

pub fn is_meeting_window(win: &ActiveWindowInfo) -> bool {
    let app = win.app_name.to_ascii_lowercase();
    let title = win.window_title.to_ascii_lowercase();
    let url = win.url.as_deref().unwrap_or("").to_ascii_lowercase();

    if is_dedicated_meeting_audio_app(&win.app_name, win.bundle_id.as_deref()) {
        return true;
    }
    if MEETING_APP_KEYWORDS.iter().any(|k| app.contains(k)) {
        return true;
    }
    if MEETING_URL_KEYWORDS.iter().any(|k| url.contains(k)) {
        return true;
    }
    if title.contains("huddle")
        || title.contains("google meet")
        || title.contains("zoom meeting")
        || title.contains("messenger call")
    {
        return true;
    }
    false
}

/// Returns true if a visible on-screen window on any display looks like a meeting/call surface.
pub fn is_visible_meeting_window(win: &VisibleWindowSummary) -> bool {
    let title = win.window_title.to_ascii_lowercase();
    let bundle = win
        .bundle_id
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();

    if is_dedicated_meeting_audio_app(&win.app_name, win.bundle_id.as_deref()) {
        return true;
    }
    if bundle.contains("hnc.discord") {
        return true;
    }
    if title.contains("huddle")
        || title.contains("google meet")
        || title.contains("meet - ")
        || title.contains("zoom meeting")
        || title.contains("microsoft teams")
        || title.contains("messenger call")
    {
        return true;
    }
    false
}

fn is_system_audio_helper(app_name: &str, bundle_id: Option<&str>) -> bool {
    let app = app_name.trim().to_ascii_lowercase();
    let bid = bundle_id.unwrap_or("").trim().to_ascii_lowercase();
    app.is_empty()
        || app == "coreaudiod"
        || app == "audiomxd"
        || app == "control center"
        || app == "siri"
        || app == "airplayxpchelper"
        || bid.starts_with("com.apple.audio")
        || bid == "com.apple.controlcenter"
        || bid == "com.apple.siri"
        || bid == "com.apple.soundanalysis"
}

/// Determines from a computer-wide [`ComputerActivitySnapshot`] (all visible windows across
/// multiple monitors, external mic streams, per-process audio output, and camera status) whether
/// the user is actively in a meeting/call vs. passively watching a video/media.
///
/// Returns `Some(app_name)` when an active call/meeting is detected, or `None` when idle or
/// passively watching videos (e.g. YouTube on another monitor with audio playing).
pub fn detect_active_meeting_from_activity(snapshot: &ComputerActivitySnapshot) -> Option<String> {
    // 1. Strongest hardware signal: another user app currently holds an active microphone input
    //    stream (Zoom, Google Meet in Chrome/Arc/Safari, FaceTime, Slack Huddle, Teams, Discord).
    //    Passive video playback (YouTube, Netflix, Coursera) NEVER opens microphone input.
    if let Some(mic_app) = snapshot
        .active_audio_apps
        .iter()
        .find(|a| a.is_running_input && !is_system_audio_helper(&a.app_name, a.bundle_id.as_deref()))
    {
        return Some(mic_app.app_name.clone());
    }

    let visible_meetings: Vec<&VisibleWindowSummary> = snapshot
        .visible_windows
        .iter()
        .filter(|w| is_visible_meeting_window(w))
        .collect();

    let window_playing_audio = |mw: &VisibleWindowSummary| -> bool {
        let mw_app_low = mw.app_name.to_ascii_lowercase();
        snapshot.active_audio_apps.iter().any(|a| {
            if !a.is_running_output || is_system_audio_helper(&a.app_name, a.bundle_id.as_deref()) {
                return false;
            }
            if let (Some(wpid), apid) = (mw.pid, a.pid) {
                if wpid == apid {
                    return true;
                }
            }
            let a_low = a.app_name.to_ascii_lowercase();
            !a_low.is_empty()
                && (a_low == mw_app_low
                    || a_low.contains(&mw_app_low)
                    || mw_app_low.contains(&a_low))
        })
    };

    let visible_meeting_with_audio = visible_meetings
        .iter()
        .copied()
        .find(|mw| window_playing_audio(mw));

    // 2. Camera active while a meeting window is visible on any display (e.g. muted on Zoom/Meet
    //    on monitor #2 with video on). Prefer the visible meeting window that is actively playing
    //    audio so an idle background Zoom launcher never shadows an active browser call.
    if snapshot.camera_in_use {
        if let Some(mw) = visible_meeting_with_audio.or_else(|| visible_meetings.first().copied()) {
            return Some(mw.app_name.clone());
        }
        // Camera on + a browser/comm app actively playing audio (e.g. Meet/Teams in background tab).
        if let Some(audio_app) = snapshot.active_audio_apps.iter().find(|a| {
            a.is_running_output && !is_system_audio_helper(&a.app_name, a.bundle_id.as_deref())
        }) {
            if is_meeting_compatible_audio_app(&audio_app.app_name, audio_app.bundle_id.as_deref())
            {
                return Some(audio_app.app_name.clone());
            }
        }
    }

    // 3. Any visible meeting window on ANY display while that meeting app is actively playing
    //    audio output (catches muted + camera-off Zoom/Meet/Messenger/Teams/FaceTime on monitor #2
    //    even if an idle leftover Zoom window appears earlier in the window list!).
    if let Some(mw) = visible_meeting_with_audio {
        return Some(mw.app_name.clone());
    }

    // 4. Dedicated meeting/call app (Zoom, FaceTime, Teams, Webex, Tuple, etc. — never a general
    //    browser or chat app) actively playing audio output even when its window is minimized, on
    //    another Space, occluded behind a full-screen app like Orca, or collapsed to a floating
    //    mini PiP window (layer != 0). Once the user leaves the call, the app stops CoreAudio
    //    output immediately so idle leftover meeting windows stay unblocked.
    if let Some(meeting_audio) = snapshot.active_audio_apps.iter().find(|a| {
        a.is_running_output
            && !is_system_audio_helper(&a.app_name, a.bundle_id.as_deref())
            && is_dedicated_meeting_audio_app(&a.app_name, a.bundle_id.as_deref())
    }) {
        return Some(meeting_audio.app_name.clone());
    }

    None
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
    resolve_voice_app_dictate_with_hint(win, cfg, None)
}

/// Resolves whether voice input for `win` should live-type into the focused app (`true`)
/// or ask the HUD with automatic screen/page context (`false`), incorporating an optional
/// `AdapterRouteHint` from `AdapterRegistry`.
///
/// Explicit user pins (`ask_apps` / `type_apps`) always take top precedence; otherwise
/// raw shell terminals (`CommandTranslate`) and disabled surfaces route to Ask HUD while
/// natural-language coding agents dictate directly.
pub fn resolve_voice_app_dictate_with_hint(
    win: &ActiveWindowInfo,
    cfg: &VoiceAppRoutingConfig,
    hint: Option<AdapterRouteHint>,
) -> bool {
    if app_matches_list(&win.app_name, &cfg.ask_apps) {
        return false;
    }
    if app_matches_list(&win.app_name, &cfg.type_apps) {
        return true;
    }
    if let Some(h) = hint {
        if h.is_speech_disabled || h.is_shell_command_translate {
            return false;
        }
        if let Some(default_dictate) = h.default_dictate {
            if cfg.mode == VoiceRoutingMode::CodingApps {
                return default_dictate;
            }
        }
        return match cfg.mode {
            VoiceRoutingMode::CodingApps => {
                h.is_coding_agent || win.focused_element_editable == Some(true)
            }
            VoiceRoutingMode::AllApps => true,
            VoiceRoutingMode::SelectedAppsOnly => false,
        };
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

    if WEB_CODING_URL_KEYWORDS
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
    let focused_is_meeting = signals
        .adapter_hint
        .map(|h| h.is_meeting)
        .unwrap_or_else(|| is_meeting_window(&signals.focused_window));
    let focused_is_media = signals.adapter_hint.is_some_and(|h| h.is_media);
    let prefer_transcript_drawer = signals
        .adapter_hint
        .is_some_and(|h| h.prefer_transcript_drawer);
    let active_system_speech = signals.recent_system_speech && !signals.dashcam_paused;
    let meeting_signal =
        focused_is_meeting || signals.meeting_app_running_or_focused || active_system_speech;
    let is_coding_agent = signals
        .adapter_hint
        .map(|h| h.is_coding_agent)
        .unwrap_or_else(|| is_coding_agent_input_window(&signals.focused_window));
    let is_shell_translate = signals
        .adapter_hint
        .is_some_and(|h| h.is_shell_command_translate);
    let adapter_brief_ready = signals
        .adapter_hint
        .map(|h| h.brief_ready)
        .unwrap_or(is_coding_agent);
    let is_coding_or_text = is_coding_agent || is_coding_or_text_window(&signals.focused_window);
    let explicit_ask = app_matches_list(
        &signals.focused_window.app_name,
        &signals.voice_app_routing.ask_apps,
    );
    let explicit_type = !explicit_ask
        && app_matches_list(
            &signals.focused_window.app_name,
            &signals.voice_app_routing.type_apps,
        );
    let app_allows_dictate = resolve_voice_app_dictate_with_hint(
        &signals.focused_window,
        &signals.voice_app_routing,
        signals.adapter_hint,
    );

    let (scenario, mut dictate_ready, mut transcript_recommended, mut meeting_mic_recommended, brief_ready, mut reason) =
        if meeting_signal && is_coding_or_text && !focused_is_meeting {
            let adapter_forbids_dictate = !explicit_type
                && signals
                    .adapter_hint
                    .is_some_and(|h| h.is_shell_command_translate || h.is_speech_disabled);
            let allow_dictate = !explicit_ask
                && !adapter_forbids_dictate
                && (app_allows_dictate
                    || (signals.voice_app_routing.mode != VoiceRoutingMode::SelectedAppsOnly
                        && is_coding_or_text));
            (
                HudScenario::Coding,
                allow_dictate,
                true,
                true,
                is_coding_agent,
                format!(
                    "Active call audio while working in {} — Transcript & {} ready",
                    non_empty_app(&signals.focused_window),
                    if allow_dictate { "Dictate" } else { "Ask HUD" }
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
        } else if is_shell_translate && !explicit_type {
            (
                HudScenario::Coding,
                false,
                false,
                false,
                adapter_brief_ready,
                format!(
                    "Shell terminal ({}) — Voice asks HUD for commands (switch to a coding agent tab for natural-language dictation)",
                    non_empty_app(&signals.focused_window)
                ),
            )
        } else if is_coding_agent {
            (
                HudScenario::Coding,
                app_allows_dictate,
                false,
                false,
                adapter_brief_ready,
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
        } else if focused_is_media && !explicit_type {
            (
                HudScenario::General,
                app_allows_dictate,
                prefer_transcript_drawer || active_system_speech || signals.meeting_app_running_or_focused,
                false,
                false,
                format!(
                    "Media / Video learning ({}) — Live Transcript ready, voice asks HUD",
                    non_empty_app(&signals.focused_window)
                ),
            )
        } else {
            (
                HudScenario::General,
                app_allows_dictate,
                prefer_transcript_drawer || signals.meeting_app_running_or_focused,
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

    let dictation_style = resolve_dictation_style_preset(
        &signals.focused_window,
        &signals.voice_app_routing,
        signals.adapter_hint,
    );

    ToolRouteState {
        scenario,
        dictate_ready,
        transcript_recommended,
        meeting_mic_recommended,
        brief_ready,
        voice_hotkey_action,
        dictation_style,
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
    fn mixed_call_audio_plus_web_editor_keeps_both_transcript_and_dictate_ready() {
        let state = evaluate_active_tools(
            &ContextSignals {
                focused_window: win(
                    "Google Chrome",
                    "CodeSandbox — Pair Session",
                    Some("https://codesandbox.io/s/demo"),
                ),
                recent_system_speech: true,
                ..Default::default()
            },
            &ToolOverrides::default(),
        );
        assert_eq!(state.scenario, HudScenario::Coding);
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
                    ..Default::default()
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
                    ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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

    #[test]
    fn computer_activity_distinguishes_multi_monitor_meetings_from_passive_youtube() {
        use shared_types::{ActiveAudioApp, ComputerActivitySnapshot, VisibleWindowSummary};

        // 1. Passive YouTube video on monitor #2 (Chrome playing audio output, no mic, no camera)
        //    must NEVER be classified as an active meeting.
        let youtube = ComputerActivitySnapshot {
            visible_windows: vec![
                VisibleWindowSummary {
                    app_name: "Orca".into(),
                    window_title: "computer-hud".into(),
                    pid: Some(100),
                    ..Default::default()
                },
                VisibleWindowSummary {
                    app_name: "Google Chrome".into(),
                    window_title: "How LoRA Fine-Tuning Works - YouTube".into(),
                    pid: Some(200),
                    ..Default::default()
                },
            ],
            active_audio_apps: vec![ActiveAudioApp {
                app_name: "Google Chrome".into(),
                pid: 200,
                is_running_input: false,
                is_running_output: true,
                ..Default::default()
            }],
            external_mic_in_use: false,
            camera_in_use: false,
        };
        assert_eq!(detect_active_meeting_from_activity(&youtube), None);

        // 2. Unmuted Google Meet in background Chrome tab (external mic in use) -> active meeting!
        let chrome_meet_mic = ComputerActivitySnapshot {
            active_audio_apps: vec![ActiveAudioApp {
                app_name: "Google Chrome".into(),
                pid: 200,
                is_running_input: true,
                is_running_output: true,
                ..Default::default()
            }],
            external_mic_in_use: true,
            ..Default::default()
        };
        assert_eq!(
            detect_active_meeting_from_activity(&chrome_meet_mic).as_deref(),
            Some("Google Chrome")
        );

        // 3. Muted + camera-off Zoom on monitor #2 actively playing audio -> active meeting!
        let zoom_monitor2 = ComputerActivitySnapshot {
            visible_windows: vec![VisibleWindowSummary {
                app_name: "zoom.us".into(),
                bundle_id: Some("us.zoom.xos".into()),
                window_title: "Zoom Meeting".into(),
                pid: Some(300),
            }],
            active_audio_apps: vec![ActiveAudioApp {
                app_name: "zoom.us".into(),
                pid: 300,
                is_running_input: false,
                is_running_output: true,
                ..Default::default()
            }],
            external_mic_in_use: false,
            camera_in_use: false,
        };
        assert_eq!(
            detect_active_meeting_from_activity(&zoom_monitor2).as_deref(),
            Some("zoom.us")
        );

        // 4. Idle Zoom window left open after call ended (no mic, no camera, no audio) -> None!
        let idle_zoom = ComputerActivitySnapshot {
            visible_windows: zoom_monitor2.visible_windows.clone(),
            active_audio_apps: vec![],
            external_mic_in_use: false,
            camera_in_use: false,
        };
        assert_eq!(detect_active_meeting_from_activity(&idle_zoom), None);

        // 5. Muted Zoom on monitor #2 with camera ON -> active meeting!
        let zoom_cam_only = ComputerActivitySnapshot {
            camera_in_use: true,
            ..idle_zoom
        };
        assert_eq!(
            detect_active_meeting_from_activity(&zoom_cam_only).as_deref(),
            Some("zoom.us")
        );

        // 6. Muted + camera-off Zoom minimized / on another Space / floating PiP behind Orca
        //    (no layer-0 Zoom window in visible_windows) while actively playing call audio ->
        //    still detected as active meeting!
        let occluded_zoom = ComputerActivitySnapshot {
            visible_windows: vec![VisibleWindowSummary {
                app_name: "Orca".into(),
                window_title: "computer-hud".into(),
                pid: Some(100),
                ..Default::default()
            }],
            active_audio_apps: vec![ActiveAudioApp {
                app_name: "Zoom".into(),
                bundle_id: Some("us.zoom.xos".into()),
                pid: 300,
                is_running_input: false,
                is_running_output: true,
            }],
            external_mic_in_use: false,
            camera_in_use: false,
        };
        assert_eq!(
            detect_active_meeting_from_activity(&occluded_zoom).as_deref(),
            Some("Zoom")
        );

        // 7. Zoom audio host helper (aomhost) playing call audio with no visible layer-0 window ->
        //    still detected as active meeting!
        let zoom_helper_audio = ComputerActivitySnapshot {
            visible_windows: vec![],
            active_audio_apps: vec![ActiveAudioApp {
                app_name: "aomhost".into(),
                bundle_id: Some("us.zoom.aomhost".into()),
                pid: 301,
                is_running_input: false,
                is_running_output: true,
            }],
            external_mic_in_use: false,
            camera_in_use: false,
        };
        assert_eq!(
            detect_active_meeting_from_activity(&zoom_helper_audio).as_deref(),
            Some("aomhost")
        );

        // 8. Negative guard: Slack notification chime or Spotify playback (not a dedicated meeting
        //    app, no mic, no camera, no visible Huddle window) must NOT pause dictation!
        let slack_chime = ComputerActivitySnapshot {
            visible_windows: vec![VisibleWindowSummary {
                app_name: "Orca".into(),
                window_title: "computer-hud".into(),
                pid: Some(100),
                ..Default::default()
            }],
            active_audio_apps: vec![ActiveAudioApp {
                app_name: "Slack".into(),
                bundle_id: Some("com.tinyspeck.slackmacgap".into()),
                pid: 400,
                is_running_input: false,
                is_running_output: true,
            }],
            external_mic_in_use: false,
            camera_in_use: false,
        };
        assert_eq!(detect_active_meeting_from_activity(&slack_chime), None);

        // 9. `us.zoom.xos` bundle ID identifies visible meeting windows even with empty title.
        assert!(is_visible_meeting_window(&VisibleWindowSummary {
            app_name: "Workplace".into(),
            bundle_id: Some("us.zoom.xos".into()),
            window_title: String::new(),
            pid: Some(300),
        }));
    }

    #[test]
    fn video_learning_media_adapter_recommends_transcript_without_meeting_mic() {
        let sig = ContextSignals {
            focused_window: win(
                "Google Chrome",
                "Systems Programming Lecture - YouTube",
                Some("https://www.youtube.com/watch?v=abc123"),
            ),
            recent_system_speech: true,
            adapter_hint: Some(AdapterRouteHint {
                is_media: true,
                prefer_transcript_drawer: true,
                default_dictate: Some(false),
                ..Default::default()
            }),
            ..Default::default()
        };
        let state = evaluate_active_tools(&sig, &ToolOverrides::default());
        assert_eq!(state.scenario, HudScenario::General);
        assert!(state.transcript_recommended);
        assert!(!state.meeting_mic_recommended);
        assert!(!state.dictate_ready);
        assert_eq!(state.voice_hotkey_action, VoiceHotkeyAction::DictateHud);
    }

    #[test]
    fn active_call_does_not_override_shell_command_translate_or_disabled_adapter() {
        let base_win = win("Terminal", "zsh — ~/mycode", None);

        let shell_sig = ContextSignals {
            focused_window: base_win.clone(),
            recent_system_speech: true,
            adapter_hint: Some(AdapterRouteHint {
                is_shell_command_translate: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let shell_state = evaluate_active_tools(&shell_sig, &ToolOverrides::default());
        assert!(
            !shell_state.dictate_ready,
            "raw shell terminal with CommandTranslate must stay non-dictating during active call"
        );

        let disabled_sig = ContextSignals {
            focused_window: base_win,
            recent_system_speech: true,
            adapter_hint: Some(AdapterRouteHint {
                is_speech_disabled: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let disabled_state = evaluate_active_tools(&disabled_sig, &ToolOverrides::default());
        assert!(
            !disabled_state.dictate_ready,
            "speech-disabled adapter must stay non-dictating during active call"
        );
    }

    #[test]
    fn messenger_call_detected_even_when_idle_zoom_window_appears_first() {
        use shared_types::ActiveAudioApp;

        let messenger_win = win(
            "Google Chrome",
            "Messenger call - Google Chrome - Alex",
            Some("https://www.messenger.com/groupcall/ROOM:123456/"),
        );
        assert!(is_meeting_window(&messenger_win));

        let messenger_chat = win(
            "Google Chrome",
            "Messenger - Google Chrome",
            Some("https://www.messenger.com/t/987654321"),
        );
        assert!(!is_meeting_window(&messenger_chat));

        // Idle Zoom launcher sits BEFORE the active Chrome Messenger call in z-order.
        // Audio is playing only from Google Chrome — detection MUST pick Google Chrome.
        let snap = ComputerActivitySnapshot {
            visible_windows: vec![
                VisibleWindowSummary {
                    app_name: "zoom.us".into(),
                    bundle_id: Some("us.zoom.xos".into()),
                    window_title: "Zoom Workplace".into(),
                    pid: Some(100),
                },
                VisibleWindowSummary {
                    app_name: "Google Chrome".into(),
                    bundle_id: Some("com.google.Chrome".into()),
                    window_title: "Messenger call - Google Chrome - Alex".into(),
                    pid: Some(200),
                },
            ],
            active_audio_apps: vec![ActiveAudioApp {
                pid: 200,
                app_name: "Google Chrome".into(),
                bundle_id: Some("com.google.Chrome".into()),
                is_running_input: false,
                is_running_output: true,
            }],
            camera_in_use: false,
            external_mic_in_use: false,
        };
        assert_eq!(
            detect_active_meeting_from_activity(&snap).as_deref(),
            Some("Google Chrome")
        );

        // Even with camera active, prefer the audio-playing Messenger call over idle Zoom.
        let mut cam_snap = snap.clone();
        cam_snap.camera_in_use = true;
        assert_eq!(
            detect_active_meeting_from_activity(&cam_snap).as_deref(),
            Some("Google Chrome")
        );
    }

    #[test]
    fn resolves_per_app_dictation_style_presets_with_overrides_and_auto_heuristics() {
        let mut routing = VoiceAppRoutingConfig::default();

        // Auto heuristics: chat -> Casual, email/docs -> Structured, IDEs/terminals -> CodeLiteral
        assert_eq!(
            resolve_dictation_style_preset(&win("Slack", "#eng-general", None), &routing, None),
            DictationStylePreset::Casual
        );
        assert_eq!(
            resolve_dictation_style_preset(&win("Messages", "Alex Rivera", None), &routing, None),
            DictationStylePreset::Casual
        );
        assert_eq!(
            resolve_dictation_style_preset(
                &win("Google Chrome", "Inbox - Gmail", Some("https://mail.google.com/mail/u/0/")),
                &routing,
                None
            ),
            DictationStylePreset::Structured
        );
        assert_eq!(
            resolve_dictation_style_preset(&win("Notion", "Q1 Roadmap", None), &routing, None),
            DictationStylePreset::Structured
        );
        assert_eq!(
            resolve_dictation_style_preset(&win("Orca", "bugle — main", None), &routing, None),
            DictationStylePreset::CodeLiteral
        );
        assert_eq!(
            resolve_dictation_style_preset(&win("Ghostty", "zsh", None), &routing, None),
            DictationStylePreset::CodeLiteral
        );

        // Explicit per-app override beats Auto heuristics & default_style
        routing
            .app_styles
            .insert("Slack".to_string(), DictationStylePreset::Structured);
        routing.default_style = DictationStylePreset::Casual;
        assert_eq!(
            resolve_dictation_style_preset(&win("Slack", "#exec-updates", None), &routing, None),
            DictationStylePreset::Structured
        );
        // Unmapped app falls back to explicit default_style
        assert_eq!(
            resolve_dictation_style_preset(&win("Notion", "Notes", None), &routing, None),
            DictationStylePreset::Casual
        );

        // Global Off disables style formatting everywhere unless explicitly pinned per-app
        routing.default_style = DictationStylePreset::Off;
        assert_eq!(
            resolve_dictation_style_preset(&win("Orca", "bugle — main", None), &routing, None),
            DictationStylePreset::Off
        );
        assert_eq!(
            resolve_dictation_style_preset(&win("Messages", "Sam Taylor", None), &routing, None),
            DictationStylePreset::Off
        );
        // Per-app Off works even when default_style is Auto
        routing.default_style = DictationStylePreset::Auto;
        routing
            .app_styles
            .insert("Orca".to_string(), DictationStylePreset::Off);
        assert_eq!(
            resolve_dictation_style_preset(&win("Orca", "bugle — main", None), &routing, None),
            DictationStylePreset::Off
        );
        assert_eq!(
            resolve_dictation_style_preset(&win("Messages", "Sam Taylor", None), &routing, None),
            DictationStylePreset::Casual
        );
    }
}
