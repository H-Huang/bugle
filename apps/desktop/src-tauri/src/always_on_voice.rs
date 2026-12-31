//! Focus-Armed Always-On Voice Type:
//!
//! Keeps local Silero VAD standby running at ~1% CPU / 0% Metal GPU and automatically wakes
//! zero-clip Live Dictation (+ Smart Turn auto-submit) ONLY when:
//! 1. Always-On Voice Type is enabled and not muted (toggle Mute/Unmute via HUD controls,
//!    tray menu, or `⌥Space` / `Alt+Space` (secondary `⌥⇧M` / `Alt+Shift+M` still works; `⌥Space` falls back to Push-to-Talk when Always-On is disabled)).
//! 2. Transcript Mic (`call_mic_active`) is inactive and Anchor Pill is not dictating.
//!    (Having the system-audio Transcript drawer open with "Your Mic" off keeps Always-On armed.)
//! 3. The focused window is not Privacy-Guarded / redacted and is not the HUD itself.
//! 4. macOS Accessibility confirms the cursor is inside a non-password editable text input
//!    (`focused_element_editable == Some(true)` — `AXSecureTextField` always returns `Some(false)`).
//! 5. Per-app Voice App Routing & Always-On scope permit dictation into that app.
//! 6. Local Silero VAD confirms human speech (rejecting mechanical keyboards, clicks, desk bumps).
//!
//! When muted (and neither legacy Hands-Free VAD nor Call Mic is active), the CoreAudio input
//! stream is closed completely so the macOS orange mic indicator turns off and Bluetooth headsets
//! return to full-quality A2DP audio.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use chrono::Utc;
use perception::{inspect_focused_element_editable, inspect_focused_window_basic};
use shared_types::{
    ActiveWindowInfo, AlwaysOnVoiceScope, AlwaysOnVoiceStatus, HudCardStatus, HudEvent,
    SttProviderKind, VoiceState,
};
use tauri::State;

use crate::{
    maybe_start_live_dictation, scrub_window_if_redacted,
    should_voice_dictate_to_focused_app_for_window, AppState,
};

/// Minimum 16 kHz sample count (including VAD pre-roll) before the standby watcher inspects
/// focus and runs the Silero + near-field RMS speech gate (~300 ms of buffered audio; full
/// pre-roll is preserved on promotion so zero leading syllables are clipped while brief coughs
/// and throat clears like "Ahem." or "Oh" are filtered out).
const STANDBY_WAKE_MIN_SAMPLES: usize = 4_800;

/// Minimum buffered 16 kHz samples (~500 ms) before running the first fast streaming Whisper
/// wake-word probe when no editable text input is focused.
const WAKE_WORD_PROBE_MIN_SAMPLES: usize = 8_000;

/// Sample threshold (~1.55 s including 0.75 s pre-roll) for a single follow-up wake-word probe
/// (e.g. `"Hey Bugle"` or soft leading pause) before silently ignoring the rest of a
/// non-wake-word speech epoch.
const WAKE_WORD_PROBE_FINAL_SAMPLES: usize = 24_800;

/// Minimum fresh 16 kHz audio samples (~200 ms) to wait before re-probing a standby speech epoch
/// whose earlier opening failed the Always-On wake gate (e.g. mouse click, inhale, or soft opening
/// syllable before sustained speech arrived in the same VAD epoch).
const WAKE_GATE_RETRY_DELTA_SAMPLES: usize = 3_200;

/// Minimum buffered 16 kHz samples (~1.25 s including 0.75 s pre-roll = ~0.5 s post-onset) before
/// logging a once-per-epoch info line when the standby wake gate rejects non-speech noise.
const WAKE_GATE_REJECT_LOG_MIN_SAMPLES: usize = 20_000;

/// Maximum opening window (~2.5 s) inspected by a standby wake-word Whisper probe.
const WAKE_WORD_PROBE_MAX_SAMPLES: usize = 40_000;

/// Seconds of zero OS keyboard/mouse/scroll input before Always-On Voice automatically pauses
/// ("Away from keyboard"). Any mouse move, scroll, click, or keypress immediately re-arms it,
/// preventing accidental dictation when the user steps away while leaving plenty of time (2 min)
/// to read an agent response or code diff before speaking.
pub const DEFAULT_ALWAYS_ON_AFK_DISARM_SECS: f64 = 120.0;

/// Duration (in seconds) that Always-On Voice pauses after Owner Voice Lock rejects live
/// non-owner room speech (not system-audio speaker bleed), preventing the user's immediate reply
/// in a side conversation from accidentally waking dictation. Fresh mouse/keyboard interaction
/// after the cooldown begins, or pressing `⌥Space` / `Alt+Space`, clears it immediately.
pub const ROOM_CONVERSATION_COOLDOWN_SECS: u64 = 18;

#[derive(Debug, Clone, Copy)]
pub struct RoomConversationCooldown {
    pub armed_at: std::time::Instant,
    pub expires_at: std::time::Instant,
}

/// Returns `true` when fresh OS keyboard/mouse/scroll activity occurred strictly *after* the
/// room-conversation cooldown was armed (with a 0.35s guard margin so a click right before a
/// coworker spoke doesn't prematurely clear the cooldown).
pub(crate) fn should_clear_room_cooldown_for_input(
    elapsed_since_armed_secs: f64,
    user_idle_secs: Option<f64>,
) -> bool {
    elapsed_since_armed_secs >= 0.45
        && user_idle_secs.is_some_and(|idle| idle < elapsed_since_armed_secs - 0.35)
}

/// Arms (or extends) the room-conversation Always-On pause and emits the updated HUD status.
pub fn trigger_room_conversation_cooldown(state: &AppState) {
    let now = std::time::Instant::now();
    state.clear_owner_verified();
    *state.room_conversation_cooldown.lock() = Some(RoomConversationCooldown {
        armed_at: now,
        expires_at: now + std::time::Duration::from_secs(ROOM_CONVERSATION_COOLDOWN_SECS),
    });
    tracing::info!(
        cooldown_secs = ROOM_CONVERSATION_COOLDOWN_SECS,
        "always-on paused for room conversation after non-owner room speech"
    );
    emit_always_on_voice_status(state);
}

/// Minimum live system-audio RMS level treated as active playback speech/audio for
/// immediate speaker-bleed protection before Whisper finalizes a transcript chunk.
const LIVE_SYS_AUDIO_SPEECH_RMS: f32 = 0.012;

/// Pure helper deciding whether system-audio loopback is currently carrying speech or spoke
/// within `max_transcript_age_secs`. Combines lock-free live Silero VAD progress and RMS
/// (~35 ms latency) with finalized transcript recency so speaker-bleed guards are never blind
/// during the 5–15 s window before a remote turn finalizes.
pub(crate) fn is_system_audio_speech_live(
    sys_audio_active: bool,
    live_speech_samples: usize,
    live_rms: f32,
    secs_since_last_transcript: Option<i64>,
    max_transcript_age_secs: i64,
) -> bool {
    if !sys_audio_active {
        return false;
    }
    live_speech_samples > 0
        || (live_rms.is_finite() && live_rms >= LIVE_SYS_AUDIO_SPEECH_RMS)
        || secs_since_last_transcript.is_some_and(|secs| secs <= max_transcript_age_secs)
}

/// Returns `true` when system-audio loopback (YouTube, call audio, media playback) is actively
/// carrying speech right now or detected speech within the last 5 seconds, helping distinguish
/// speaker bleed from live room voices without waiting 5–15 s for Whisper batch finalization.
pub fn is_system_audio_recently_speaking(state: &AppState) -> bool {
    let sys_active = state.sys_audio.is_active();
    if !sys_active {
        return false;
    }
    let (_, live_samples) = state.sys_audio.speech_progress();
    let live_rms = state.sys_audio.current_level();
    let secs_since_last = state
        .last_system_speech_at
        .lock()
        .map(|ts| (Utc::now() - ts).num_seconds());
    is_system_audio_speech_live(sys_active, live_samples, live_rms, secs_since_last, 5)
}

/// Clears any active room-conversation Always-On pause. Returns `true` if one was active.
pub fn clear_room_conversation_cooldown(state: &AppState) -> bool {
    state.room_conversation_cooldown.lock().take().is_some()
}

/// Returns `true` if the room-conversation cooldown is currently active, auto-clearing it when
/// expired or when fresh user input occurred after the cooldown started.
pub fn is_room_conversation_cooldown_active(
    state: &AppState,
    user_idle_secs: Option<f64>,
) -> bool {
    let mut guard = state.room_conversation_cooldown.lock();
    let Some(cooldown) = *guard else {
        return false;
    };
    let now = std::time::Instant::now();
    if now >= cooldown.expires_at {
        *guard = None;
        return false;
    }
    let elapsed = now.saturating_duration_since(cooldown.armed_at).as_secs_f64();
    if should_clear_room_cooldown_for_input(elapsed, user_idle_secs) {
        *guard = None;
        return false;
    }
    true
}

/// Single source of truth for whether the CoreAudio microphone VAD loop should remain open.
/// Returns `false` when Always-On is muted (and neither legacy `enable_vad` nor Call Mic is on),
/// guaranteeing that muting closes the OS mic stream cleanly.
pub fn should_keep_mic_vad_open(
    enable_vad: bool,
    always_on_voice_type: bool,
    always_on_muted: bool,
    call_mic_active: bool,
) -> bool {
    call_mic_active || enable_vad || (always_on_voice_type && !always_on_muted)
}

/// Returns `true` when startup should defer opening the CoreAudio microphone stream during
/// first-run onboarding so macOS does not display a surprise Microphone permission dialog before
/// the user reads the welcome screen and chooses to grant microphone access.
pub fn should_defer_mic_during_onboarding(
    onboarding_completed: bool,
    mic_granted: bool,
) -> bool {
    !onboarding_completed && !mic_granted
}

/// Pure classifier for `AlwaysOnVoiceScope::AiAndCodingAppsOnly`.
pub fn is_ai_or_coding_app(
    app_name: &str,
    window_title: &str,
    url: Option<&str>,
    auto_submit_apps: &[String],
) -> bool {
    let app_low = app_name.trim().to_ascii_lowercase();
    let title_low = window_title.trim().to_ascii_lowercase();
    let url_low = url.unwrap_or("").trim().to_ascii_lowercase();

    // 1. Anything matching the user's AI/agent auto-submit allowlist or AI web URLs.
    let submit_policy = dictation_core::resolve_dictation_submit_policy(
        app_name,
        window_title,
        url,
        auto_submit_apps,
        true,
        false,
    );
    if submit_policy.policy == dictation_core::DictationSubmitPolicy::AutoSubmit {
        return true;
    }

    // 2. Explicit coding editors, terminals, and developer tools.
    const CODING_APPS: &[&str] = &[
        "orca",
        "antigravity",
        "cursor",
        "windsurf",
        "visual studio code",
        "code",
        "zed",
        "xcode",
        "terminal",
        "iterm2",
        "iterm",
        "ghostty",
        "warp",
        "wezterm",
        "alacritty",
        "kitty",
        "hyper",
        "intellij",
        "webstorm",
        "pycharm",
        "clion",
        "rustrover",
        "goland",
        "android studio",
        "sublime text",
        "neovim",
        "nvim",
        "emacs",
        "claude",
        "chatgpt",
        "perplexity",
        "linear",
    ];
    if CODING_APPS
        .iter()
        .any(|needle| app_low == *needle || app_low.contains(needle))
    {
        return true;
    }

    // 3. Browser tabs on common AI / dev work surfaces.
    const AI_DEV_DOMAINS: &[&str] = &[
        "claude.ai",
        "chatgpt.com",
        "chat.openai.com",
        "perplexity.ai",
        "gemini.google.com",
        "aistudio.google.com",
        "github.com",
        "linear.app",
    ];
    AI_DEV_DOMAINS
        .iter()
        .any(|dom| url_low.contains(dom) || title_low.contains(dom))
}

#[derive(Debug, Clone)]
pub struct AlwaysOnEligibilityInput<'a> {
    pub enabled: bool,
    pub muted: bool,
    pub provider_supported: bool,
    /// True only when the Transcript's "Your Mic" toggle is actively recording the user's
    /// microphone into the call transcript (passive system-audio Transcript viewing stays armed).
    pub call_mic_active: bool,
    /// True when computer context detects an active meeting/call (Zoom, Meet, Teams, FaceTime,
    /// Huddle focused, OR a recent meeting window with live system-audio speech in the background).
    /// Passive video/media playback (YouTube, courses, podcasts) leaves this `false`.
    pub active_meeting_context: bool,
    /// True during the brief post-rejection cooldown after Owner Voice Lock hears a live non-owner
    /// speaker in the room (not media bleed), preventing the user's side-conversation reply from
    /// waking Always-On dictation.
    pub room_conversation_cooldown: bool,
    pub window_redacted: bool,
    pub hud_focused: bool,
    pub prompt_bar_focused: bool,
    pub anchor_pill_dictating: bool,
    pub prompt_bar_dictating: bool,
    pub dictate_ready: bool,
    pub focused_element_editable: Option<bool>,
    pub scope: AlwaysOnVoiceScope,
    pub app_name: &'a str,
    pub window_title: &'a str,
    pub url: Option<&'a str>,
    pub auto_submit_apps: &'a [String],
    /// Optional policy override from a matched non-generic App Adapter (`voice.alwaysOnEligible`).
    pub adapter_always_on_eligible: Option<bool>,
    /// Seconds elapsed since last OS keyboard/mouse/scroll input (None when actively dictating or
    /// when OS idle time is unavailable).
    pub user_idle_secs: Option<f64>,
    /// Away-from-keyboard disarm threshold in seconds (`<= 0.0` disables AFK disarm).
    pub afk_disarm_secs: f64,
}

/// Pure eligibility gate deciding whether Always-On Voice Type is currently armed for the
/// focused window & element. Returns `(armed, human_reason)`.
pub fn evaluate_always_on_voice_eligibility(input: &AlwaysOnEligibilityInput<'_>) -> (bool, String) {
    if !input.enabled {
        return (false, "Always-On off".to_string());
    }
    if input.muted {
        return (false, "Muted".to_string());
    }
    if !input.provider_supported {
        return (false, "Requires Local Whisper".to_string());
    }
    if input.call_mic_active {
        return (false, "Paused · Transcript mic active".to_string());
    }
    if input.active_meeting_context {
        let hint = if cfg!(target_os = "macos") {
            "Paused · Active meeting (⌥Space to talk)"
        } else {
            "Paused · Active meeting (Alt+Space to talk)"
        };
        return (false, hint.to_string());
    }
    if input.anchor_pill_dictating {
        return (false, "Anchor Pill dictating".to_string());
    }
    if input.prompt_bar_dictating {
        return (false, "Ask HUD dictating".to_string());
    }
    if input.window_redacted {
        return (false, "Paused · Privacy Guard".to_string());
    }
    if input.room_conversation_cooldown {
        let hint = if cfg!(target_os = "macos") {
            "Paused · Room conversation (click or ⌥Space)"
        } else {
            "Paused · Room conversation (click or Alt+Space)"
        };
        return (false, hint.to_string());
    }
    if input.afk_disarm_secs > 0.0
        && input
            .user_idle_secs
            .is_some_and(|idle| idle >= input.afk_disarm_secs)
    {
        return (false, "Paused · Away from keyboard".to_string());
    }
    if input.hud_focused {
        if input.prompt_bar_focused {
            return (true, "Armed · Ask HUD".to_string());
        }
        return (false, "Standby · HUD focused".to_string());
    }
    if !input.dictate_ready {
        return (false, "Standby · App set to Ask HUD".to_string());
    }
    if input.focused_element_editable != Some(true) {
        return (false, "Standby · Focus a text input".to_string());
    }
    if input.scope == AlwaysOnVoiceScope::AiAndCodingAppsOnly {
        let eligible = match input.adapter_always_on_eligible {
            Some(flag) => flag,
            None => is_ai_or_coding_app(
                input.app_name,
                input.window_title,
                input.url,
                input.auto_submit_apps,
            ),
        };
        if !eligible {
            return (false, "Standby · AI & coding apps only".to_string());
        }
    } else if input.adapter_always_on_eligible == Some(false) {
        return (false, "Standby · Disabled by app adapter".to_string());
    }
    let app_label = input.app_name.trim();
    if app_label.is_empty() {
        (true, "Armed".to_string())
    } else {
        (true, format!("Armed · {app_label}"))
    }
}

/// Pure eligibility gate deciding whether standby wake-word spotting (e.g. `"Bugle, ..."`)
/// is permitted when Always-On Voice Type is NOT armed for typing into a focused text field.
/// Enforces every safety guard (Mute, Local Whisper, Transcript Mic, Active Meeting, Privacy Guard,
/// Room Conversation Cooldown, AFK) while permitting wake-word Ask HUD from reading apps, browsers,
/// PDFs, Desktop, or the HUD itself.
pub fn is_wake_word_standby_eligible(
    input: &AlwaysOnEligibilityInput<'_>,
    wake_word_enabled: bool,
    wake_word: &str,
) -> bool {
    if !wake_word_enabled || wake_word.trim().is_empty() {
        return false;
    }
    if !input.enabled
        || input.muted
        || !input.provider_supported
        || input.call_mic_active
        || input.active_meeting_context
        || input.window_redacted
        || input.room_conversation_cooldown
        || input.anchor_pill_dictating
        || input.prompt_bar_dictating
    {
        return false;
    }
    if input.afk_disarm_secs > 0.0
        && input
            .user_idle_secs
            .is_some_and(|idle| idle >= input.afk_disarm_secs)
    {
        return false;
    }
    true
}

/// Pure policy deciding whether a background call/meeting is currently live.
///
/// Combines OS hardware/window activity (`detect_active_meeting_from_activity`) with Bugle's own
/// live system-audio speech signal, active `meeting:*` media scope, and rolling recent-window
/// history — while explicitly guarding against non-meeting media (e.g. YouTube) and unrelated
/// audio players (e.g. Spotify/Music) after leaving a call.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_background_meeting_live(
    computer_meeting_detected: bool,
    sys_audio_active: bool,
    live_sys_speech_samples: usize,
    secs_since_last_sys_transcript: Option<i64>,
    active_media_scope_key: Option<&str>,
    recent_has_meeting_window: bool,
    has_active_audio_apps: bool,
    has_meeting_compatible_audio_app: bool,
) -> bool {
    if computer_meeting_detected {
        return true;
    }
    if !sys_audio_active {
        return false;
    }
    let scope_is_meeting = active_media_scope_key.is_some_and(|k| k.starts_with("meeting:"));
    let scope_is_non_meeting_media =
        active_media_scope_key.is_some_and(|k| !k.is_empty() && !k.starts_with("meeting:"));
    if scope_is_non_meeting_media {
        return false;
    }
    if !scope_is_meeting && !recent_has_meeting_window {
        return false;
    }
    // If CoreAudio reports active audio apps, require at least one meeting-compatible app
    // (dedicated meeting app, browser, Slack, or Discord) so playing Spotify/Music/VLC right
    // after leaving a call never holds Always-On paused.
    if has_active_audio_apps && !has_meeting_compatible_audio_app {
        return false;
    }
    if live_sys_speech_samples > 0 {
        return true;
    }
    // Keep a full 45 s turn-pause window while a meeting-compatible app is actively outputting
    // audio (e.g. Google Meet in a background Chrome tab); if no CoreAudio output process is
    // running at all (e.g. user just clicked "Leave meeting", or platform lacks per-app audio),
    // decay promptly after 12 s.
    let tail_secs = if has_meeting_compatible_audio_app {
        45
    } else {
        12
    };
    secs_since_last_sys_transcript.is_some_and(|secs| secs <= tail_secs)
}

/// Returns `true` when computer-wide hardware/window activity or live system-audio meeting
/// context indicates a call or meeting is active in the background (external mic in use, camera
/// active with a meeting/browser app, dedicated meeting app playing audio even when occluded or
/// minimized, or an active meeting session/recent meeting window with live system speech).
pub fn is_background_meeting_live(state: &AppState) -> bool {
    let (computer_meeting_detected, has_active_audio_apps, has_meeting_compatible_audio_app) = {
        let activity = state.computer_activity.read();
        let detected = context_engine::detect_active_meeting_from_activity(&activity).is_some();
        let mut any_output = false;
        let mut compat_output = false;
        for app in &activity.active_audio_apps {
            if app.is_running_output {
                any_output = true;
                if context_engine::is_meeting_compatible_audio_app(
                    &app.app_name,
                    app.bundle_id.as_deref(),
                ) {
                    compat_output = true;
                    break;
                }
            }
        }
        (detected, any_output, compat_output)
    };
    if computer_meeting_detected {
        return true;
    }
    let sys_audio_active = state.sys_audio.is_active();
    if !sys_audio_active {
        return false;
    }
    let (_, live_sys_speech_samples) = state.sys_audio.speech_progress();
    let secs_since_last_sys_transcript = state
        .last_system_speech_at
        .lock()
        .map(|ts| (Utc::now() - ts).num_seconds());
    let active_media_scope_key = state
        .active_media_scope
        .read()
        .as_ref()
        .map(|s| s.key.clone());
    let recent_has_meeting_window = state
        .recent_windows
        .lock()
        .list()
        .iter()
        .any(|entry| {
            context_engine::is_meeting_window(&entry.window)
                || state.adapter_registry.resolve(&entry.window).category
                    == hud_sdk::AdapterCategory::Meeting
        });
    evaluate_background_meeting_live(
        computer_meeting_detected,
        sys_audio_active,
        live_sys_speech_samples,
        secs_since_last_sys_transcript,
        active_media_scope_key.as_deref(),
        recent_has_meeting_window,
        has_active_audio_apps,
        has_meeting_compatible_audio_app,
    )
}

/// Returns `true` when Always-On Voice Type is currently paused due to an active meeting or call
/// (either the focused window is a meeting app or a background call/recording is active).
pub fn is_active_meeting_for_current_focus(state: &AppState) -> bool {
    let focused_is_meeting = state.focused_window.read().as_ref().is_some_and(|w| {
        context_engine::is_meeting_window(w)
            || state.adapter_registry.resolve(w).category == hud_sdk::AdapterCategory::Meeting
    });
    focused_is_meeting || is_background_meeting_live(state)
}

/// Merges rich poller-populated window metadata (`url`, `is_private`, `active_child_process`,
/// `focused_element_role`, `focused_element_label`, `context_key`, `context_label`) into a fresh
/// lightweight `<2ms` `inspect_focused_window_basic()` snapshot when both describe the same window.
pub(crate) fn merge_cached_window_enrichment(
    mut win: ActiveWindowInfo,
    cached: Option<&ActiveWindowInfo>,
) -> ActiveWindowInfo {
    let Some(c) = cached else {
        return win;
    };
    let same_pid_and_app = c.pid == win.pid && c.app_name == win.app_name;
    if !same_pid_and_app {
        return win;
    }
    if win.context_label.is_none() {
        win.context_label = c.context_label.clone();
    }
    if win.context_key.is_none() {
        win.context_key = c.context_key.clone();
    }
    if c.window_title == win.window_title {
        if win.url.is_none() {
            win.url = c.url.clone();
        }
        win.is_private |= c.is_private;
        if win.active_child_process.is_none() {
            win.active_child_process = c.active_child_process.clone();
        }
        if win.focused_element_role.is_none() {
            win.focused_element_role = c.focused_element_role.clone();
        }
        if win.focused_element_label.is_none() {
            win.focused_element_label = c.focused_element_label.clone();
        }
    }
    win
}

pub fn compute_always_on_voice_status(
    state: &AppState,
    window_override: Option<&ActiveWindowInfo>,
) -> AlwaysOnVoiceStatus {
    let (enabled, provider_supported, privacy_cfg) = {
        let s = state.settings.read();
        let en = s.stt.always_on_voice_type;
        let prov = s.stt.provider == SttProviderKind::LocalWhisper;
        let priv_cfg = if en { Some(s.privacy.clone()) } else { None };
        (en, prov, priv_cfg)
    };
    let muted = state.always_on_voice_muted.load(Ordering::Relaxed);
    let prompt_bar_auto_active = state
        .prompt_bar_dictation
        .lock()
        .as_ref()
        .is_some_and(|s| s.auto_armed);
    let wake_word_ask_active = state
        .ask_keyword_listener
        .lock()
        .as_ref()
        .is_some_and(|s| s.wake_word_triggered);
    let active = state
        .live_dictation
        .lock()
        .as_ref()
        .is_some_and(|s| s.auto_armed)
        || prompt_bar_auto_active
        || wake_word_ask_active;

    // Fast path when Always-On Voice is disabled or muted: skip all window scrubbing,
    // adapter resolution, computer-activity inspection, and recent-window walks.
    if !enabled || muted {
        let reason = if !enabled {
            "Always-On Voice disabled".to_string()
        } else {
            "Always-On Voice muted".to_string()
        };
        return AlwaysOnVoiceStatus {
            enabled,
            armed: false,
            muted,
            active,
            reason,
        };
    }

    let (always_on_voice_scope, dictation_auto_submit_apps) = {
        let s = state.settings.read();
        (
            s.stt.always_on_voice_scope,
            s.stt.dictation_auto_submit_apps.clone(),
        )
    };
    let call_mic_active = state.call_mic_active.load(Ordering::Relaxed);
    let hud_focused = state.hud_focused.load(Ordering::Relaxed);
    let prompt_bar_focused = hud_focused && state.prompt_bar_focused.load(Ordering::Relaxed);
    let anchor_pill_dictating = state.anchor_pill_dictation.lock().is_some();
    let prompt_bar_dictating = state.prompt_bar_dictation.lock().is_some();

    let cached_win = state.focused_window.read().clone();
    let cached_redacted = state.focused_window_redaction.read().is_some()
        && match (window_override, cached_win.as_ref()) {
            (None, _) => true,
            (Some(live), Some(cached)) => live.pid.is_some() && live.pid == cached.pid,
            (Some(_), None) => false,
        };
    let win = match window_override {
        Some(live) => Some(merge_cached_window_enrichment(
            live.clone(),
            cached_win.as_ref(),
        )),
        None => cached_win,
    };

    let (
        window_redacted,
        dictate_ready,
        app_name,
        window_title,
        url,
        focused_editable,
        adapter_always_on_eligible,
        focused_is_meeting,
    ) = match win {
        Some(w) => {
            let privacy_ref = privacy_cfg.as_ref().expect("privacy_cfg populated when enabled");
            let (_, redaction_reason) = scrub_window_if_redacted(w.clone(), privacy_ref);
            let dictate_ok = should_voice_dictate_to_focused_app_for_window(state, Some(&w));
            let resolved = state.adapter_registry.resolve(&w);
            let is_meeting = context_engine::is_meeting_window(&w)
                || resolved.category == hud_sdk::AdapterCategory::Meeting;
            let adapter_override = if resolved.adapter_id != "generic" {
                if resolved.category == hud_sdk::AdapterCategory::Meeting
                    || resolved.voice.speech_mode != hud_sdk::AdapterSpeechMode::NaturalLanguage
                {
                    Some(false)
                } else if resolved.voice.always_on_eligible {
                    Some(true)
                } else {
                    None
                }
            } else {
                None
            };
            (
                redaction_reason.is_some() || cached_redacted,
                dictate_ok,
                w.app_name,
                w.window_title,
                w.url,
                w.focused_element_editable,
                adapter_override,
                is_meeting,
            )
        }
        None => (false, false, String::new(), String::new(), None, None, None, false),
    };

    // Distinguish an active background meeting from passive video watching (YouTube, courses, etc.):
    // 1. Computer-wide hardware + multi-monitor activity cache (0 ms read: external mic in use,
    //    camera active with meeting/browser, or visible meeting window on another monitor playing audio).
    // 2. Fallback: a meeting window in the last 3 windows while system audio is actively speaking.
    let active_meeting_context = focused_is_meeting || is_background_meeting_live(state);

    let user_idle_secs = if active {
        None
    } else {
        perception::seconds_since_last_user_input()
    };
    let room_conversation_cooldown = if active {
        false
    } else {
        is_room_conversation_cooldown_active(state, user_idle_secs)
    };

    let (armed, reason) = evaluate_always_on_voice_eligibility(&AlwaysOnEligibilityInput {
        enabled,
        muted,
        provider_supported,
        call_mic_active,
        active_meeting_context,
        room_conversation_cooldown,
        window_redacted,
        hud_focused,
        prompt_bar_focused,
        anchor_pill_dictating,
        prompt_bar_dictating,
        dictate_ready,
        focused_element_editable: focused_editable,
        scope: always_on_voice_scope,
        app_name: &app_name,
        window_title: &window_title,
        url: url.as_deref(),
        auto_submit_apps: &dictation_auto_submit_apps,
        adapter_always_on_eligible,
        user_idle_secs,
        afk_disarm_secs: DEFAULT_ALWAYS_ON_AFK_DISARM_SECS,
    });

    AlwaysOnVoiceStatus {
        enabled,
        muted,
        armed,
        active,
        reason: if active && (prompt_bar_auto_active || wake_word_ask_active) {
            "Listening · Ask HUD".to_string()
        } else if active && !app_name.trim().is_empty() {
            format!("Listening · {}", app_name.trim())
        } else if active {
            "Listening".to_string()
        } else {
            reason
        },
    }
}

pub fn is_window_eligible_for_auto_arm(state: &AppState, win: &ActiveWindowInfo) -> bool {
    compute_always_on_voice_status(state, Some(win)).armed
}

/// Evaluates whether standby wake-word spotting is eligible for the current live focus snapshot
/// (respecting Privacy Guard, active meetings, Room Conversation Cooldown, and AFK disarm).
pub fn is_wake_word_standby_eligible_for_window(
    state: &AppState,
    live_win: &ActiveWindowInfo,
) -> bool {
    let (enabled, provider_supported, wake_word_enabled, wake_word, privacy_cfg) = {
        let s = state.settings.read();
        (
            s.stt.always_on_voice_type,
            s.stt.provider == SttProviderKind::LocalWhisper,
            s.stt.wake_word_enabled,
            s.stt.wake_word.clone(),
            s.privacy.clone(),
        )
    };
    if !enabled || !provider_supported || !wake_word_enabled || wake_word.trim().is_empty() {
        return false;
    }
    let muted = state.always_on_voice_muted.load(Ordering::Relaxed);
    let call_mic_active = state.call_mic_active.load(Ordering::Relaxed);
    let anchor_pill_dictating = state.anchor_pill_dictation.lock().is_some();
    let prompt_bar_dictating = state.prompt_bar_dictation.lock().is_some();

    let cached_win = state.focused_window.read().clone();
    let cached_redacted = state.focused_window_redaction.read().is_some()
        && cached_win
            .as_ref()
            .is_some_and(|c| live_win.pid.is_some() && live_win.pid == c.pid);
    let enriched = merge_cached_window_enrichment(live_win.clone(), cached_win.as_ref());
    let (_, redaction_reason) = scrub_window_if_redacted(enriched.clone(), &privacy_cfg);
    let resolved = state.adapter_registry.resolve(&enriched);
    let focused_is_meeting = context_engine::is_meeting_window(&enriched)
        || resolved.category == hud_sdk::AdapterCategory::Meeting;
    let active_meeting_context = focused_is_meeting || is_background_meeting_live(state);
    let user_idle_secs = perception::seconds_since_last_user_input();
    let room_conversation_cooldown = is_room_conversation_cooldown_active(state, user_idle_secs);

    is_wake_word_standby_eligible(
        &AlwaysOnEligibilityInput {
            enabled,
            muted,
            provider_supported,
            call_mic_active,
            active_meeting_context,
            room_conversation_cooldown,
            window_redacted: redaction_reason.is_some() || cached_redacted,
            hud_focused: state.hud_focused.load(Ordering::Relaxed),
            prompt_bar_focused: false,
            anchor_pill_dictating,
            prompt_bar_dictating,
            dictate_ready: false,
            focused_element_editable: enriched.focused_element_editable,
            scope: AlwaysOnVoiceScope::AllEditableInputs,
            app_name: &enriched.app_name,
            window_title: &enriched.window_title,
            url: enriched.url.as_deref(),
            auto_submit_apps: &[],
            adapter_always_on_eligible: None,
            user_idle_secs,
            afk_disarm_secs: DEFAULT_ALWAYS_ON_AFK_DISARM_SECS,
        },
        wake_word_enabled,
        &wake_word,
    )
}

pub fn emit_always_on_voice_status(state: &AppState) -> AlwaysOnVoiceStatus {
    let status = compute_always_on_voice_status(state, None);
    let _ = state
        .events_tx
        .send(HudEvent::AlwaysOnVoiceStatusChanged(status.clone()));
    status
}

/// Applies the effective mic VAD state (`should_keep_mic_vad_open`) to the CoreAudio worker thread.
pub async fn sync_effective_mic_vad(state: &AppState) -> Result<(), String> {
    let (enable_vad, always_on, threshold) = {
        let s = state.settings.read();
        (
            s.stt.enable_vad,
            s.stt.always_on_voice_type,
            s.stt.vad_threshold,
        )
    };
    let muted = state.always_on_voice_muted.load(Ordering::Relaxed);
    let call_mic = state.call_mic_active.load(Ordering::Relaxed);
    let effective = should_keep_mic_vad_open(enable_vad, always_on, muted, call_mic);
    let audio = state.audio.clone();
    tokio::task::spawn_blocking(move || audio.configure_vad(effective, threshold))
        .await
        .map_err(|e| format!("audio worker error: {e}"))?
        .map_err(|e| e.to_string())
}

/// Drops an active auto-armed Live Dictation session cleanly back into silent VAD standby
/// (only if `expected_stop_flag` still matches the active session so newer sessions are untouched).
pub fn spawn_return_auto_armed_to_standby(
    state: AppState,
    expected_stop_flag: Arc<AtomicBool>,
) {
    // Take the matching session synchronously *before* spawning so the caller's
    // `DisarmAskSendHotkeyGuard::drop` cannot clear `live_dictation` before this task runs.
    let removed = {
        let mut guard = state.live_dictation.lock();
        if guard
            .as_ref()
            .is_some_and(|s| Arc::ptr_eq(&s.stop_flag, &expected_stop_flag))
        {
            guard.take()
        } else {
            None
        }
    };
    let Some(session) = removed else {
        return;
    };
    session.stop_flag.store(true, Ordering::Relaxed);
    let expected_gen = state.voice_session_gen.load(Ordering::SeqCst);
    spawn_release_taken_session_to_standby(state, expected_gen);
}

/// Releases an already-taken Live Dictation session cleanly back into silent VAD standby (stopping
/// any still-open CoreAudio recording stream, disarming contextual send hotkeys, and emitting
/// `VoiceState::Idle` + Always-On status). Used both by `spawn_return_auto_armed_to_standby` and
/// when a wake-word hot-pivot fails to start the replacement Ask listener after taking the slot.
pub fn spawn_release_taken_session_to_standby(state: AppState, expected_gen: u64) {
    if !crate::is_voice_send_shortcut_needed(&state) {
        crate::set_cancel_auto_send_hotkey_armed(&state, false);
        crate::set_ask_send_hotkey_armed(&state, false);
    }

    tauri::async_runtime::spawn(async move {
        if state.voice_session_gen.load(Ordering::SeqCst) != expected_gen
            || state.is_voice_stopping_for_gen(expected_gen)
            || crate::dictation::any_mic_consumer_active(&state)
        {
            return;
        }
        if state.audio.is_recording() {
            let audio = state.audio.clone();
            let _ = tokio::task::spawn_blocking(move || {
                let _ = audio.stop_and_take_pcm_16khz();
            })
            .await;
        }
        if state.voice_session_gen.load(Ordering::SeqCst) != expected_gen {
            return;
        }
        let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
            state: VoiceState::Idle,
            level: 0.0,
            message: None,
        });
        emit_always_on_voice_status(&state);
    });
}

/// Immediately releases any auto-armed external Live Dictation session back to VAD standby when
/// the user focuses the HUD's `PromptBar` chat box, preventing the paused external session from
/// holding the microphone open and starving hands-free PromptBar wake.
pub fn release_auto_armed_live_dictation_for_prompt_bar(state: &AppState) -> bool {
    let info = {
        let guard = state.live_dictation.lock();
        guard.as_ref().and_then(|s| {
            if s.auto_armed
                && !s.send_ask_requested.load(Ordering::SeqCst)
                && !s.active_timed_countdown.load(Ordering::Relaxed)
            {
                Some((
                    s.stop_flag.clone(),
                    s.card_id.lock().clone(),
                    s.typed_text.lock().clone(),
                    s.target_app_name.lock().clone(),
                ))
            } else {
                None
            }
        })
    };
    let Some((stop_flag, card_id, typed, display)) = info else {
        return false;
    };
    let trimmed = typed.trim();
    if trimmed.is_empty() {
        state.dismiss_card(&card_id);
    } else {
        {
            let mut guard = state.cards.write();
            if let Some(c) = guard.iter_mut().find(|c| c.id == card_id) {
                c.subtitle = Some(format!("Dictated into {display}"));
            }
        }
        state.finish_card_if_streaming(&card_id, HudCardStatus::Done, Some(trimmed.to_string()));
    }
    spawn_return_auto_armed_to_standby(state.clone(), stop_flag);
    true
}

/// Updates `always_on_voice_muted`, cancels any active live dictation when muting,
/// syncs OS mic VAD (closing the mic stream on mute when not otherwise required), and emits UI state.
pub async fn set_always_on_voice_muted_internal(
    state: &AppState,
    muted: bool,
) -> Result<AlwaysOnVoiceStatus, String> {
    state.always_on_voice_muted.store(muted, Ordering::SeqCst);
    clear_room_conversation_cooldown(state);

    if muted
        && state.voice_flag.lock().is_none()
        && !state.owner_enroll_capture_active.load(Ordering::SeqCst)
    {
        // Immediately stop any active dictation / Ask / Anchor Pill session so Mute silences
        // the microphone instantaneously without wedging `⌥Space`.
        state.ptt_toggle_active.store(false, Ordering::Relaxed);
        *state.ptt_pressed_at.lock() = None;
        state.ptt_release_pending.store(false, Ordering::SeqCst);
        let had_ask = state.ask_keyword_listener.lock().is_some();
        let had_anchor = state.anchor_pill_dictation.lock().is_some();
        let had_prompt_bar = state.prompt_bar_dictation.lock().is_some();
        crate::abort_ask_keyword_listener(state);
        crate::cancel_anchor_pill_dictation(state, false);
        crate::cancel_prompt_bar_dictation(state, false);
        let active_session = state.live_dictation.lock().take();
        let had_live = active_session.is_some();
        if let Some(session) = active_session {
            session.stop_flag.store(true, Ordering::Relaxed);
            session.handle.abort();
            let typed = session.typed_text.lock().clone();
            let card_id = session.card_id.lock().clone();
            if typed.trim().is_empty() {
                state.dismiss_card(&card_id);
            } else {
                state.finish_card_if_streaming(
                    &card_id,
                    shared_types::HudCardStatus::Done,
                    Some(typed),
                );
            }
        }
        let had_recording = state.audio.is_recording();
        if had_live || had_ask || had_anchor || had_prompt_bar || had_recording {
            state.voice_session_gen.fetch_add(1, Ordering::SeqCst);
            if !crate::is_voice_send_shortcut_needed(state) {
                crate::set_cancel_auto_send_hotkey_armed(state, false);
                crate::set_ask_send_hotkey_armed(state, false);
            }
            if state.audio.is_recording()
                && state.voice_flag.lock().is_none()
                && !state.owner_enroll_capture_active.load(Ordering::SeqCst)
            {
                let audio = state.audio.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    let _ = audio.stop_and_take_pcm_16khz();
                })
                .await;
            }
            let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                state: VoiceState::Idle,
                level: 0.0,
                message: None,
            });
        }
    }

    {
        let _mode_guard = state.mode_lock.lock().await;
        if let Err(err) = sync_effective_mic_vad(state).await {
            tracing::warn!(%err, muted, "failed to sync mic VAD after always-on mute change");
        }
    }

    Ok(emit_always_on_voice_status(state))
}

#[tauri::command]
pub async fn toggle_always_on_voice_mute(
    state: State<'_, AppState>,
) -> Result<AlwaysOnVoiceStatus, String> {
    let next = !state.always_on_voice_muted.load(Ordering::Relaxed);
    set_always_on_voice_muted_internal(state.inner(), next).await
}

/// Low-frequency (~1.5 s) background OS activity watcher (all visible windows across displays,
/// external audio input/output processes, and camera-in-use metadata). Runs off the audio/speech
/// path and updates `state.computer_activity` so dictation reads it in nanoseconds (0 ms latency).
pub fn spawn_computer_activity_watcher(state: AppState) {
    tauri::async_runtime::spawn(async move {
        let mut last_meeting: Option<String> = None;
        let mut last_visual_probe_at: Option<std::time::Instant> = None;
        let mut session_tracker = crate::transcript_sessions::SessionLifecycleTracker::default();
        loop {
            let mut active_meeting_with_audio = false;
            if let Ok(snap) = tokio::task::spawn_blocking(perception::inspect_computer_activity).await
            {
                let detected = context_engine::detect_active_meeting_from_activity(&snap);
                let meeting_active = detected.is_some();
                let left_meeting = last_meeting.is_some() && !meeting_active;
                if detected != last_meeting {
                    tracing::debug!(
                        active_meeting = ?detected,
                        visible_windows = snap.visible_windows.len(),
                        external_mic_in_use = snap.external_mic_in_use,
                        camera_in_use = snap.camera_in_use,
                        "computer activity meeting context updated"
                    );
                    last_meeting = detected.clone();
                }
                crate::transcript_sessions::tick_session_lifecycle(
                    &state,
                    &snap,
                    meeting_active,
                    &mut session_tracker,
                );
                *state.computer_activity.write() = snap;

                // Automatically capture the user's own mic ("You") during detected meetings while
                // system audio is recording, and cleanly disarm once the meeting ends.
                crate::sync_meeting_auto_mic(&state, detected.as_deref()).await;

                if let Some(ref meeting_app) = detected {
                    let sys_audio_active = state.is_any_system_audio_session_active();
                    active_meeting_with_audio = sys_audio_active;
                    if sys_audio_active
                        && state.focused_window_redaction.read().is_none()
                        && !crate::dashcam::should_skip_system_audio_transcription(&state)
                    {
                        // AX-first (~1-3ms, zero GPU). Only allow the Tier-2 visual border+OCR
                        // fallback while at least one remote speaker is still generic ("Speaker N")
                        // and at most once every 2.5s so steady-state meetings pay ~0% GPU/CPU.
                        let allow_visual = crate::has_unlabeled_remote_speakers(&state)
                            && last_visual_probe_at
                                .map(|t| t.elapsed() >= std::time::Duration::from_millis(2500))
                                .unwrap_or(true);
                        let app_hint = meeting_app.clone();
                        let cached_self = state
                            .meeting_speaker_timeline
                            .lock()
                            .cached_self_name()
                            .map(str::to_string);
                        if let Ok(ui_snap_opt) = tokio::task::spawn_blocking(move || {
                            perception::probe_meeting_ui_snapshot(
                                Some(&app_hint),
                                cached_self.as_deref(),
                                allow_visual,
                            )
                        })
                        .await
                        {
                            if let Some(ui_snap) = ui_snap_opt {
                                if allow_visual
                                    && matches!(
                                        ui_snap.active_speaker.as_ref().map(|s| s.source),
                                        Some(
                                            perception::ActiveSpeakerSource::MeetingVisualBorderOcr
                                                | perception::ActiveSpeakerSource::ZoomVisualBorderOcr
                                        ) | None
                                    )
                                {
                                    last_visual_probe_at = Some(std::time::Instant::now());
                                }
                                let now_ms = state.app_boot_instant.elapsed().as_millis() as u64;
                                state
                                    .meeting_speaker_timeline
                                    .lock()
                                    .record(now_ms, ui_snap);
                            } else if allow_visual {
                                last_visual_probe_at = Some(std::time::Instant::now());
                            }
                        }
                    }
                } else if left_meeting {
                    state.meeting_speaker_timeline.lock().clear();
                    last_visual_probe_at = None;
                }
            }
            // Keep crisp ~1.2s speaker-timeline resolution ONLY while in an active meeting with
            // system audio capture; otherwise 1.5s when voice is armed, or 5s when idle.
            let voice_active = (state.settings.read().stt.always_on_voice_type
                && !state.always_on_voice_muted.load(Ordering::Relaxed))
                || state.audio.is_recording()
                || state.call_mode_active.load(Ordering::Relaxed);
            let sleep_ms = if active_meeting_with_audio {
                1200
            } else if voice_active {
                1500
            } else {
                5000
            };
            tokio::time::sleep(std::time::Duration::from_millis(sleep_ms)).await;
        }
    });
}

/// Lightweight fingerprint used by `spawn_always_on_voice_watcher` to avoid
/// recomputing privacy scrubbing, adapter resolution, and CoreGraphics idle-time
/// checks at 15.4 Hz when focus and voice flags are unchanged.
#[derive(Clone, PartialEq, Eq)]
struct AlwaysOnWatcherFingerprint {
    enabled: bool,
    muted: bool,
    call_mic_active: bool,
    hud_focused: bool,
    prompt_bar_focused: bool,
    dictation_active: bool,
    redacted: bool,
    room_conversation_cooldown: bool,
    focused_pid: Option<u32>,
    focused_editable: Option<bool>,
    focused_app: String,
    focused_title: String,
}

fn capture_always_on_fingerprint(state: &AppState) -> AlwaysOnWatcherFingerprint {
    let enabled = state.settings.read().stt.always_on_voice_type;
    let muted = state.always_on_voice_muted.load(Ordering::Relaxed);
    let call_mic_active = state.call_mic_active.load(Ordering::Relaxed);
    let hud_focused = state.hud_focused.load(Ordering::Relaxed);
    let prompt_bar_focused = hud_focused && state.prompt_bar_focused.load(Ordering::Relaxed);
    let dictation_active = state.live_dictation.lock().is_some()
        || state.prompt_bar_dictation.lock().is_some()
        || state.anchor_pill_dictation.lock().is_some()
        || state.ask_keyword_listener.lock().is_some();
    let redacted = state.focused_window_redaction.read().is_some();
    let room_conversation_cooldown = state.room_conversation_cooldown.lock().is_some();
    let (focused_pid, focused_editable, focused_app, focused_title) = {
        let guard = state.focused_window.read();
        match guard.as_ref() {
            Some(w) => (
                w.pid,
                w.focused_element_editable,
                w.app_name.clone(),
                w.window_title.clone(),
            ),
            None => (None, None, String::new(), String::new()),
        }
    };
    AlwaysOnWatcherFingerprint {
        enabled,
        muted,
        call_mic_active,
        hud_focused,
        prompt_bar_focused,
        dictation_active,
        redacted,
        room_conversation_cooldown,
        focused_pid,
        focused_editable,
        focused_app,
        focused_title,
    }
}

/// Signature identifying the focus & arming state for which a standby speech epoch was already
/// evaluated. Including `armed` ensures that returning from AFK or clearing a room-conversation
/// cooldown inside the *same* editable input immediately re-evaluates active speech instead of
/// leaving the epoch silently blacklisted.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WakeCheckSignature {
    pub pid: Option<u32>,
    pub editable: Option<bool>,
    pub prompt_bar_focused: bool,
    pub armed: bool,
}

/// Returns `true` when standby wake polling can safely skip re-checking `epoch` because the exact
/// same `(epoch, focus, armed)` signature was already evaluated and dismissed.
pub(crate) fn should_skip_checked_wake_epoch(
    epoch: u64,
    last_checked_epoch: u64,
    current_sig: WakeCheckSignature,
    last_checked_sig: WakeCheckSignature,
) -> bool {
    epoch == last_checked_epoch && current_sig == last_checked_sig
}

/// Returns `true` when a standby epoch that recently failed the wake gate (RMS / Silero
/// continuity) should wait for `WAKE_GATE_RETRY_DELTA_SAMPLES` (~200 ms) of fresh audio before
/// re-evaluating, rather than permanently blacklisting the epoch (which would swallow real speech
/// that starts within `< 440 ms` of a mouse click, inhale, or soft opening syllable).
pub(crate) fn should_skip_wake_gate_retry(
    epoch: u64,
    active_samples: usize,
    current_sig: WakeCheckSignature,
    last_reject_epoch: u64,
    last_reject_samples: usize,
    last_reject_sig: WakeCheckSignature,
) -> bool {
    epoch == last_reject_epoch
        && current_sig == last_reject_sig
        && active_samples < last_reject_samples.saturating_add(WAKE_GATE_RETRY_DELTA_SAMPLES)
}

const PAUSED_SKIP_LOG_COOLDOWN_MS: u64 = 30_000;

/// Rate-limits repeated `"always-on skipped standby speech epoch while paused"` `INFO` logs when
/// the same `(reason, app)` guard stays active (e.g. during a 30-minute meeting or AFK stretch).
/// Always logs immediately on the first occurrence or whenever `(reason, app)` changes, and
/// surfaces a `suppressed` count on periodic summaries so `LogRingLayer` keeps full signal.
#[derive(Debug, Default)]
pub(crate) struct PausedSkipLogGate {
    last_reason: String,
    last_app: String,
    last_logged_ms: Option<u64>,
    suppressed: u32,
}

impl PausedSkipLogGate {
    pub(crate) fn decide(&mut self, reason: &str, app: &str, now_ms: u64) -> Option<u32> {
        let same_key = self.last_reason == reason && self.last_app == app;
        let elapsed_ok = self
            .last_logged_ms
            .is_none_or(|prev| now_ms.saturating_sub(prev) >= PAUSED_SKIP_LOG_COOLDOWN_MS);
        if !same_key || elapsed_ok {
            let suppressed = if same_key { self.suppressed } else { 0 };
            self.last_reason.clear();
            self.last_reason.push_str(reason);
            self.last_app.clear();
            self.last_app.push_str(app);
            self.last_logged_ms = Some(now_ms);
            self.suppressed = 0;
            Some(suppressed)
        } else {
            self.suppressed = self.suppressed.saturating_add(1);
            None
        }
    }
}

/// Background standby watcher:
/// - Tracks status transitions cleanly for the HUD pill (no polling spam).
/// - On Silero-verified speech onset while focused on an eligible editable text input,
///   promotes the VAD pre-roll + onset buffer straight into zero-clip Live Dictation.
pub fn spawn_always_on_voice_watcher(state: AppState) {
    tauri::async_runtime::spawn(async move {
        let mut last_emitted: Option<AlwaysOnVoiceStatus> = None;
        let mut last_fingerprint: Option<AlwaysOnWatcherFingerprint> = None;
        let mut last_status_computed_at: Option<std::time::Instant> = None;
        let mut last_checked_epoch: u64 = 0;
        let mut last_checked_window_sig = WakeCheckSignature::default();
        let mut last_gate_reject_epoch: u64 = 0;
        let mut last_gate_reject_samples: usize = 0;
        let mut last_gate_reject_sig = WakeCheckSignature::default();
        let mut last_gate_reject_logged_epoch: u64 = 0;
        let mut paused_skip_log_gate = PausedSkipLogGate::default();
        let mut last_wake_probe_epoch: u64 = 0;
        let mut consecutive_wake_vp_rejects: u8 = 0;
        let mut last_wake_vp_reject_at: Option<std::time::Instant> = None;
        let mut next_sleep_ms: u64 = 65;

        loop {
            tokio::time::sleep(std::time::Duration::from_millis(next_sleep_ms)).await;

            // Only re-run full status evaluation (privacy regexes, adapter resolution,
            // recent-window walk, CoreGraphics idle query) when inputs change or every
            // 300ms while staying responsive at 65ms for lock-free VAD speech onset.
            let fp = capture_always_on_fingerprint(&state);
            let now = std::time::Instant::now();
            let status_stale = last_status_computed_at
                .map(|t| now.saturating_duration_since(t) >= std::time::Duration::from_millis(300))
                .unwrap_or(true);
            let status = if last_emitted.is_none()
                || last_fingerprint.as_ref() != Some(&fp)
                || status_stale
            {
                let computed = compute_always_on_voice_status(&state, None);
                last_fingerprint = Some(fp);
                last_status_computed_at = Some(now);
                if last_emitted.as_ref() != Some(&computed) {
                    let _ = state
                        .events_tx
                        .send(HudEvent::AlwaysOnVoiceStatusChanged(computed.clone()));
                    last_emitted = Some(computed.clone());
                }
                computed
            } else {
                last_emitted.clone().expect("checked non-None above")
            };

            if !status.enabled || status.muted {
                next_sleep_ms = 350;
                continue;
            }
            if state.call_mic_active.load(Ordering::Relaxed)
                || state.audio.is_recording()
                || state.is_voice_stopping()
                || state.ptt_start_in_flight.load(Ordering::Relaxed)
                || state.live_dictation.lock().is_some()
                || state.anchor_pill_dictation.lock().is_some()
                || state.prompt_bar_dictation.lock().is_some()
                || state.ask_keyword_listener.lock().is_some()
                || state.voice_flag.lock().is_some()
                || state.owner_enroll_capture_active.load(Ordering::Relaxed)
                || perception::is_tts_speaking_or_recent(500)
            {
                next_sleep_ms = 150;
                continue;
            }
            next_sleep_ms = 65;

            let (epoch, active_samples) = state.audio.vad_progress();
            if active_samples < STANDBY_WAKE_MIN_SAMPLES {
                continue;
            }

            // Re-check within the same speech epoch if the focused window, editability, or
            // arming state (e.g. returning from AFK or room-conversation cooldown) changed.
            let cached_pb_focused = crate::is_prompt_bar_dictation_target_active(&state);
            let cached_sig = {
                let guard = state.focused_window.read();
                let (pid, editable) = guard
                    .as_ref()
                    .map(|w| (w.pid, w.focused_element_editable))
                    .unwrap_or((None, None));
                WakeCheckSignature {
                    pid,
                    editable,
                    prompt_bar_focused: cached_pb_focused,
                    armed: status.armed,
                }
            };
            if should_skip_checked_wake_epoch(
                epoch,
                last_checked_epoch,
                cached_sig,
                last_checked_window_sig,
            ) || should_skip_wake_gate_retry(
                epoch,
                active_samples,
                cached_sig,
                last_gate_reject_epoch,
                last_gate_reject_samples,
                last_gate_reject_sig,
            ) {
                continue;
            }

            // Run a fresh <2 ms Accessibility editable check right at speech onset so we never
            // act on a stale 450 ms cached window after a rapid Cmd+Tab or click.
            let audio_for_check = state.audio.clone();
            let probe = tokio::task::spawn_blocking(move || {
                let mut win = inspect_focused_window_basic();
                win.focused_element_editable =
                    win.pid.and_then(inspect_focused_element_editable);
                let vad_snap = audio_for_check.snapshot_vad_wake_16khz().ok();
                (win, vad_snap)
            })
            .await;

            let Ok((live_win, vad_snap)) = probe else {
                continue;
            };

            let live_pb_focused = crate::is_prompt_bar_dictation_target_active(&state);
            let live_status = compute_always_on_voice_status(&state, Some(&live_win));
            let live_sig = WakeCheckSignature {
                pid: live_win.pid,
                editable: live_win.focused_element_editable,
                prompt_bar_focused: live_pb_focused,
                armed: live_status.armed,
            };
            let wake_word_standby_only =
                !live_status.armed && is_wake_word_standby_eligible_for_window(&state, &live_win);
            if !live_status.armed && !wake_word_standby_only {
                // Log once per blacklisted epoch when speech was skipped due to a pause guard
                // (AFK, room cooldown, active meeting, Privacy Guard) so missed wakes are visible.
                if live_status.reason.starts_with("Paused") {
                    let now_ms = state.app_boot_instant.elapsed().as_millis() as u64;
                    if let Some(suppressed) = paused_skip_log_gate.decide(
                        &live_status.reason,
                        &live_win.app_name,
                        now_ms,
                    ) {
                        tracing::info!(
                            epoch,
                            app = %live_win.app_name,
                            reason = %live_status.reason,
                            active_samples,
                            suppressed,
                            "always-on skipped standby speech epoch while paused"
                        );
                    } else {
                        tracing::debug!(
                            epoch,
                            app = %live_win.app_name,
                            reason = %live_status.reason,
                            active_samples,
                            "always-on skipped standby speech epoch while paused (throttled)"
                        );
                    }
                }
                last_checked_epoch = epoch;
                last_checked_window_sig = live_sig;
                continue;
            }

            let Some(wake_snap) = vad_snap else {
                continue;
            };
            let min_required_samples = if wake_word_standby_only {
                if last_wake_probe_epoch == epoch {
                    WAKE_WORD_PROBE_FINAL_SAMPLES
                } else {
                    WAKE_WORD_PROBE_MIN_SAMPLES
                }
            } else {
                STANDBY_WAKE_MIN_SAMPLES
            };
            if wake_snap.epoch != epoch || wake_snap.pcm_16k.len() < min_required_samples {
                continue;
            }

            // Gate on pre-AGC near-field SNR/distance + post-AGC continuity + Silero VAD
            // (~1 ms CPU, 0% Metal GPU) AND optional Own-Voice Print verification (~1.7 ms Apple
            // Neural Engine, 0% Metal GPU) inside a single blocking hop so clicks, throat clears,
            // across-the-room chatter, and YouTube/speaker bleed never wake Live Dictation or
            // trigger standby wake-word Whisper probes.
            let (vp_enabled, vp_threshold, vad_threshold, stt_cfg_for_wake) = {
                let s = state.settings.read();
                (
                    s.stt.owner_voice_lock_enabled,
                    s.stt.owner_voice_lock_threshold,
                    s.stt.vad_threshold,
                    if wake_word_standby_only {
                        Some(s.stt.clone())
                    } else {
                        None
                    },
                )
            };
            let check_owner_vp = vp_enabled && state.has_active_owner_voiceprint();
            let system_audio_speaking = is_system_audio_recently_speaking(&state);
            let strict_bleed_guard = system_audio_speaking && !check_owner_vp;
            let entry_vp_threshold =
                desktop_core::dictation_policy::effective_entry_voice_lock_threshold(
                    vp_threshold,
                    state.secs_since_owner_verified(),
                    system_audio_speaking || state.is_any_system_audio_session_active(),
                );
            let state_for_gate = state.clone();
            let gate_res = tokio::task::spawn_blocking(move || {
                let snap_len = wake_snap.pcm_16k.len();
                let raw_peak_rms = wake_snap.raw_peak_rms;
                let noise_floor_rms = wake_snap.noise_floor_rms;
                let learned_speech_rms = wake_snap.learned_speech_rms;
                if let Err(reject_reason) = perception::evaluate_always_on_wake_gate_with_stats(
                    &wake_snap,
                    vad_threshold,
                    strict_bleed_guard,
                ) {
                    return (
                        Err(reject_reason),
                        None,
                        snap_len,
                        None,
                        raw_peak_rms,
                        noise_floor_rms,
                        learned_speech_rms,
                    );
                }
                let outcome = if check_owner_vp {
                    crate::owner_voice::verify_owner_pcm(
                        &state_for_gate,
                        &wake_snap.pcm_16k,
                        entry_vp_threshold,
                    )
                } else {
                    None
                };
                let probe_pcm = if wake_word_standby_only {
                    let cap = wake_snap.pcm_16k.len().min(WAKE_WORD_PROBE_MAX_SAMPLES);
                    Some(wake_snap.pcm_16k[..cap].to_vec())
                } else {
                    None
                };
                (
                    Ok(()),
                    outcome,
                    snap_len,
                    probe_pcm,
                    raw_peak_rms,
                    noise_floor_rms,
                    learned_speech_rms,
                )
            })
            .await
            .unwrap_or((
                Err(perception::AlwaysOnWakeGateRejection::WakeRms),
                None,
                0,
                None,
                0.0,
                None,
                None,
            ));

            let (
                gate_outcome,
                owner_outcome,
                snap_len,
                probe_pcm,
                raw_peak_rms,
                noise_floor_rms,
                learned_speech_rms,
            ) = gate_res;
            if let Err(reject_reason) = gate_outcome {
                // Do NOT permanently blacklist `epoch` on a wake-gate rejection: a mouse click,
                // inhale, keypress, or soft opening syllable followed within < 440 ms by real
                // speech shares the same VAD epoch. Pace retries by ~200 ms of fresh audio (~1 ms
                // CPU Silero, 0% GPU) and log at most once per epoch once sustained non-speech
                // accumulates.
                last_gate_reject_epoch = epoch;
                last_gate_reject_samples = active_samples;
                last_gate_reject_sig = live_sig;
                if active_samples >= WAKE_GATE_REJECT_LOG_MIN_SAMPLES
                    && last_gate_reject_logged_epoch != epoch
                {
                    tracing::info!(
                        epoch,
                        reason = reject_reason.as_str(),
                        snap_len,
                        raw_peak_rms = format!("{raw_peak_rms:.5}"),
                        noise_floor_rms = ?noise_floor_rms,
                        learned_speech_rms = ?learned_speech_rms,
                        strict_bleed_guard,
                        app = %live_win.app_name,
                        "always-on wake gate rejected standby speech epoch (will retry on fresh audio)"
                    );
                    last_gate_reject_logged_epoch = epoch;
                }
                continue;
            }
            if check_owner_vp {
                if let Some(outcome) = owner_outcome {
                    if !outcome.is_accepted() {
                        if should_defer_wake_voice_lock_reject(
                            snap_len,
                            outcome.similarity(),
                            entry_vp_threshold,
                            outcome.rival_similarity(),
                        ) {
                            // Short opening or borderline miss without a strong rival: wait for
                            // more speech in the VAD ring before blacklisting this epoch.
                            continue;
                        }
                        if last_wake_vp_reject_at
                            .is_some_and(|t| t.elapsed() > std::time::Duration::from_secs(20))
                        {
                            consecutive_wake_vp_rejects = 0;
                        }
                        consecutive_wake_vp_rejects =
                            consecutive_wake_vp_rejects.saturating_add(1);
                        last_wake_vp_reject_at = Some(std::time::Instant::now());
                        let trigger_cooldown =
                            desktop_core::dictation_policy::should_trigger_room_conversation_cooldown(
                                outcome.similarity(),
                                vp_threshold,
                                outcome.rival_similarity(),
                                system_audio_speaking,
                                consecutive_wake_vp_rejects,
                            );
                        tracing::info!(
                            similarity = format!("{:.3}", outcome.similarity()),
                            rival = ?outcome.rival_similarity(),
                            threshold = format!("{:.2}", vp_threshold),
                            rejects = consecutive_wake_vp_rejects,
                            trigger_cooldown,
                            system_audio_speaking,
                            "always-on voice lock rejected non-owner speech before wake"
                        );
                        // Only arm the 18 s room-conversation pause on decisive non-owner speech
                        // (clearly non-owner or repeat rejection) so a single borderline owner
                        // miss never deafens Always-On for 18 seconds.
                        if trigger_cooldown {
                            trigger_room_conversation_cooldown(&state);
                        }
                        last_checked_epoch = epoch;
                        last_checked_window_sig = live_sig;
                        continue;
                    }
                    consecutive_wake_vp_rejects = 0;
                    last_wake_vp_reject_at = None;
                    if outcome.similarity() >= vp_threshold {
                        state.record_owner_verified_now();
                    }
                } else {
                    match desktop_core::dictation_policy::evaluate_unverified_voice_lock_action(
                        snap_len,
                        system_audio_speaking,
                    ) {
                        desktop_core::dictation_policy::UnverifiedVoiceLockAction::WaitForMoreSpeech => {
                            // Wait for >= 0.5 s of Silero-confirmed voiced speech (accounting for
                            // leading pre-roll silence) so CAM++ scores before waking.
                            continue;
                        }
                        desktop_core::dictation_policy::UnverifiedVoiceLockAction::RejectSystemAudioBleed => {
                            tracing::info!(
                                epoch,
                                snap_len,
                                system_audio_speaking,
                                app = %live_win.app_name,
                                "always-on voice lock skipped unverifiable speech during active system audio"
                            );
                            last_checked_epoch = epoch;
                            last_checked_window_sig = live_sig;
                            continue;
                        }
                        desktop_core::dictation_policy::UnverifiedVoiceLockAction::AllowFallback => {}
                    }
                }
            }

            // Outside editable text inputs, run at most 1–2 fast streaming Whisper probes on the
            // opening audio slice to spot the configured wake word (default `"Bugle"`).
            let standby_wake_match = if wake_word_standby_only {
                let (Some(stt_cfg), Some(pcm_for_probe)) = (stt_cfg_for_wake, probe_pcm) else {
                    continue;
                };
                let wake_spec = stt_cfg.wake_word.clone();
                let matched = crate::dictation::probe_standby_wake_word(
                    &state,
                    &stt_cfg,
                    pcm_for_probe,
                    &wake_spec,
                )
                .await;
                match matched {
                    Some(m) => Some(m),
                    None => {
                        if snap_len >= WAKE_WORD_PROBE_FINAL_SAMPLES {
                            last_checked_epoch = epoch;
                            last_checked_window_sig = live_sig;
                        } else {
                            last_wake_probe_epoch = epoch;
                        }
                        continue;
                    }
                }
            } else {
                None
            };

            if state.voice_flag.lock().is_some()
                || state.owner_enroll_capture_active.load(Ordering::SeqCst)
            {
                continue;
            }

            // Acquire the same CAS guard as manual `⌥Space` so hotkey presses never race.
            if state
                .ptt_start_in_flight
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                continue;
            }
            let _start_guard = crate::AtomicBoolResetGuard(state.ptt_start_in_flight.clone());
            state.ptt_release_pending.store(false, Ordering::SeqCst);

            let my_gen = state.voice_session_gen.fetch_add(1, Ordering::SeqCst) + 1;
            let audio_promote = state.audio.clone();
            let promote_res = tokio::task::spawn_blocking(move || audio_promote.start_from_vad())
                .await
                .unwrap_or_else(|e| Err(anyhow::anyhow!("audio worker error: {e}")));

            match promote_res {
                Ok(seed_samples) => {
                    if state.voice_session_gen.load(Ordering::SeqCst) != my_gen
                        || state.always_on_voice_muted.load(Ordering::Relaxed)
                        || state.call_mic_active.load(Ordering::Relaxed)
                        || state.voice_flag.lock().is_some()
                        || state.owner_enroll_capture_active.load(Ordering::SeqCst)
                    {
                        if state.voice_flag.lock().is_none()
                            && !state.owner_enroll_capture_active.load(Ordering::SeqCst)
                        {
                            let audio_abort = state.audio.clone();
                            let _ = tokio::task::spawn_blocking(move || {
                                let _ = audio_abort.stop_and_take_pcm_16khz();
                            })
                            .await;
                        }
                        state.ptt_release_pending.store(false, Ordering::SeqCst);
                        drop(_start_guard);
                        continue;
                    }

                    if let Some(wake_match) = standby_wake_match {
                        let started = crate::dictation::start_wake_word_ask_session(
                            &state,
                            my_gen,
                            Some(live_win.clone()),
                            wake_match.matched_phrase.clone(),
                        );
                        last_checked_epoch = epoch;
                        last_checked_window_sig = live_sig;
                        if started {
                            tracing::info!(
                                wake_phrase = %wake_match.matched_phrase,
                                app = %live_win.app_name,
                                seed_samples,
                                "standby wake word promoted speech into Ask HUD"
                            );
                            let active_status =
                                compute_always_on_voice_status(&state, Some(&live_win));
                            last_emitted = Some(active_status);
                            let _ = crate::finish_ptt_start_and_check_release(&state, _start_guard);
                        } else {
                            let audio_abort = state.audio.clone();
                            let _ = tokio::task::spawn_blocking(move || {
                                let _ = audio_abort.stop_and_take_pcm_16khz();
                            })
                            .await;
                            state.ptt_release_pending.store(false, Ordering::SeqCst);
                            drop(_start_guard);
                        }
                    } else if crate::is_prompt_bar_dictation_target_active(&state) {
                        crate::start_prompt_bar_dictation(&state, my_gen, 0, false, true);
                        tracing::info!(
                            seed_samples,
                            "focus-armed always-on voice type woke into HUD PromptBar dictation"
                        );
                        let active_status = compute_always_on_voice_status(&state, Some(&live_win));
                        let _ = state.events_tx.send(HudEvent::AlwaysOnVoiceStatusChanged(
                            active_status.clone(),
                        ));
                        last_emitted = Some(active_status);
                        let _ = crate::finish_ptt_start_and_check_release(&state, _start_guard);
                    } else {
                        let started =
                            maybe_start_live_dictation(&state, Some(live_win.clone()), false, true);

                        if started {
                            tracing::info!(
                                app = %live_win.app_name,
                                seed_samples,
                                "focus-armed always-on voice type woke into live dictation"
                            );
                            let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                                state: VoiceState::Listening,
                                level: 0.0,
                                message: Some(format!(
                                    "Always-On listening · {} (tap ⌥Space to stop)",
                                    live_win.app_name.trim()
                                )),
                            });
                            let active_status =
                                compute_always_on_voice_status(&state, Some(&live_win));
                            let _ = state.events_tx.send(HudEvent::AlwaysOnVoiceStatusChanged(
                                active_status.clone(),
                            ));
                            last_emitted = Some(active_status);
                            let _ = crate::finish_ptt_start_and_check_release(&state, _start_guard);
                        } else {
                            let audio_abort = state.audio.clone();
                            let _ = tokio::task::spawn_blocking(move || {
                                let _ = audio_abort.stop_and_take_pcm_16khz();
                            })
                            .await;
                            state.ptt_release_pending.store(false, Ordering::SeqCst);
                            drop(_start_guard);
                        }
                    }
                }
                Err(err) => {
                    state.ptt_release_pending.store(false, Ordering::SeqCst);
                    drop(_start_guard);
                    tracing::warn!(%err, "failed to promote VAD speech into always-on live dictation");
                }
            }
        }
    });
}

/// Defers short (< 1.5s) or borderline (< 2.5s) non-rival Voice Lock rejections during always-on
/// wake so a leading breath/inhale, soft opening syllable, or brief cadence dip doesn't
/// permanently blacklist the current speech epoch.
pub(crate) fn should_defer_wake_voice_lock_reject(
    snap_len: usize,
    similarity: f32,
    threshold: f32,
    rival_similarity: Option<f32>,
) -> bool {
    let strong_rival = rival_similarity.is_some_and(|r| r >= 0.42);
    if strong_rival {
        return false;
    }
    let borderline = similarity >= (threshold - 0.12).max(0.0);
    let max_defer_samples = if borderline { 40_000 } else { 24_000 };
    snap_len < max_defer_samples
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_apps() -> Vec<String> {
        vec![
            "Orca".to_string(),
            "Claude".to_string(),
            "ChatGPT".to_string(),
            "Cursor".to_string(),
            "Antigravity".to_string(),
        ]
    }

    fn base_input<'a>(apps: &'a [String]) -> AlwaysOnEligibilityInput<'a> {
        AlwaysOnEligibilityInput {
            enabled: true,
            muted: false,
            provider_supported: true,
            call_mic_active: false,
            active_meeting_context: false,
            room_conversation_cooldown: false,
            window_redacted: false,
            hud_focused: false,
            prompt_bar_focused: false,
            anchor_pill_dictating: false,
            prompt_bar_dictating: false,
            dictate_ready: true,
            focused_element_editable: Some(true),
            scope: AlwaysOnVoiceScope::AllEditableInputs,
            app_name: "Orca",
            window_title: "computer-hud",
            url: None,
            auto_submit_apps: apps,
            adapter_always_on_eligible: None,
            user_idle_secs: Some(5.0),
            afk_disarm_secs: DEFAULT_ALWAYS_ON_AFK_DISARM_SECS,
        }
    }

    #[test]
    fn arms_only_when_cursor_is_in_editable_input_and_guards_pass() {
        let apps = default_apps();
        let inp = base_input(&apps);
        let (armed, reason) = evaluate_always_on_voice_eligibility(&inp);
        assert!(armed);
        assert_eq!(reason, "Armed · Orca");

        // Non-editable reading webpage -> NEVER arms
        let mut reading = base_input(&apps);
        reading.app_name = "Google Chrome";
        reading.focused_element_editable = Some(false);
        assert!(!evaluate_always_on_voice_eligibility(&reading).0);

        // Unknown Accessibility focus (e.g., AXSecureTextField or ungranted AX) -> NEVER arms
        let mut unknown = base_input(&apps);
        unknown.focused_element_editable = None;
        assert!(!evaluate_always_on_voice_eligibility(&unknown).0);

        // Privacy-guarded / redacted window (e.g., 1Password) -> NEVER arms
        let mut redacted = base_input(&apps);
        redacted.window_redacted = true;
        let (armed, reason) = evaluate_always_on_voice_eligibility(&redacted);
        assert!(!armed);
        assert!(reason.contains("Privacy Guard"));

        // Custom third-party coding adapter opts a non-builtin app into AI-and-coding scope
        let mut custom_coding = base_input(&apps);
        custom_coding.scope = AlwaysOnVoiceScope::AiAndCodingAppsOnly;
        custom_coding.app_name = "MyCustomAgentIDE";
        custom_coding.adapter_always_on_eligible = Some(true);
        assert!(evaluate_always_on_voice_eligibility(&custom_coding).0);

        // Meeting adapter explicitly suppresses always-on voice even in AllEditableInputs
        let mut meeting = base_input(&apps);
        meeting.app_name = "Zoom";
        meeting.adapter_always_on_eligible = Some(false);
        let (armed, reason) = evaluate_always_on_voice_eligibility(&meeting);
        assert!(!armed);
        assert!(reason.contains("adapter"));

        // Transcript "Your Mic" actively recording -> NEVER arms (passive system-audio Transcript
        // with call_mic_active=false stays armed so users can dictate while watching videos).
        let mut call_mic = base_input(&apps);
        call_mic.call_mic_active = true;
        let (armed, reason) = evaluate_always_on_voice_eligibility(&call_mic);
        assert!(!armed);
        assert!(reason.contains("Transcript mic"));

        // Active meeting context (Zoom/Meet/Teams focused or live background meeting call) -> NEVER arms
        let mut active_meeting = base_input(&apps);
        active_meeting.active_meeting_context = true;
        let (armed, reason) = evaluate_always_on_voice_eligibility(&active_meeting);
        assert!(!armed);
        assert!(reason.contains("Active meeting"));

        // Muted via ⌥Space -> NEVER arms
        let mut muted = base_input(&apps);
        muted.muted = true;
        let (armed, reason) = evaluate_always_on_voice_eligibility(&muted);
        assert!(!armed);
        assert!(reason.contains("Muted"));

        // Disabled in settings -> NEVER arms
        let mut disabled = base_input(&apps);
        disabled.enabled = false;
        assert!(!evaluate_always_on_voice_eligibility(&disabled).0);

        // App explicitly routed to Ask HUD -> NEVER arms
        let mut ask_only = base_input(&apps);
        ask_only.dictate_ready = false;
        assert!(!evaluate_always_on_voice_eligibility(&ask_only).0);

        // HUD itself focused (Settings, feed, etc.) -> NEVER arms
        let mut hud = base_input(&apps);
        hud.hud_focused = true;
        assert!(!evaluate_always_on_voice_eligibility(&hud).0);

        // HUD focused with the Ask chat box (`PromptBar`) explicitly focused -> ARMS for Ask HUD
        // even when external app routing is Ask-only, AX editable is None, or scope is AI-only!
        let mut hud_prompt = base_input(&apps);
        hud_prompt.hud_focused = true;
        hud_prompt.prompt_bar_focused = true;
        hud_prompt.dictate_ready = false;
        hud_prompt.focused_element_editable = None;
        hud_prompt.scope = AlwaysOnVoiceScope::AiAndCodingAppsOnly;
        hud_prompt.app_name = "Computer HUD";
        let (armed, reason) = evaluate_always_on_voice_eligibility(&hud_prompt);
        assert!(armed);
        assert_eq!(reason, "Armed · Ask HUD");

        // Safety guards still block HUD PromptBar when muted, in an active meeting, or already dictating
        let mut hud_prompt_muted = hud_prompt.clone();
        hud_prompt_muted.muted = true;
        assert!(!evaluate_always_on_voice_eligibility(&hud_prompt_muted).0);

        let mut hud_prompt_meeting = hud_prompt.clone();
        hud_prompt_meeting.active_meeting_context = true;
        assert!(!evaluate_always_on_voice_eligibility(&hud_prompt_meeting).0);

        let mut hud_prompt_busy = hud_prompt.clone();
        hud_prompt_busy.prompt_bar_dictating = true;
        assert!(!evaluate_always_on_voice_eligibility(&hud_prompt_busy).0);

        // Room conversation cooldown pauses Always-On (including Ask HUD) until click or ⌥Space
        let mut room_convo = base_input(&apps);
        room_convo.room_conversation_cooldown = true;
        let (armed, reason) = evaluate_always_on_voice_eligibility(&room_convo);
        assert!(!armed);
        assert!(reason.contains("Room conversation"));

        let mut hud_prompt_room = hud_prompt.clone();
        hud_prompt_room.room_conversation_cooldown = true;
        assert!(!evaluate_always_on_voice_eligibility(&hud_prompt_room).0);

        // Away from keyboard (>= 120s idle) -> pauses automatically until next input
        let mut afk = base_input(&apps);
        afk.user_idle_secs = Some(121.0);
        let (armed, reason) = evaluate_always_on_voice_eligibility(&afk);
        assert!(!armed);
        assert!(reason.contains("Away from keyboard"));

        // Reading an agent reply for 45s (or 119s) without touching mouse/keyboard stays armed
        let mut reading_pause = base_input(&apps);
        reading_pause.user_idle_secs = Some(45.0);
        assert!(evaluate_always_on_voice_eligibility(&reading_pause).0);

        let mut active_user = base_input(&apps);
        active_user.user_idle_secs = Some(119.0);
        assert!(evaluate_always_on_voice_eligibility(&active_user).0);
    }

    #[test]
    fn room_conversation_cooldown_clears_only_on_fresh_post_cooldown_input() {
        // Click right before cooldown armed (elapsed=0.2s, idle=0.25s) must NOT clear it.
        assert!(!should_clear_room_cooldown_for_input(0.20, Some(0.25)));
        // User stays idle during side conversation (elapsed=3.0s, idle=8.0s) -> stays paused.
        assert!(!should_clear_room_cooldown_for_input(3.0, Some(8.0)));
        // User clicks or moves mouse 2s into cooldown (elapsed=2.5s, idle=0.1s) -> clears now!
        assert!(should_clear_room_cooldown_for_input(2.5, Some(0.1)));
        // OS idle unavailable -> stays paused until timer expires or ⌥Space pressed.
        assert!(!should_clear_room_cooldown_for_input(5.0, None));
    }

    #[test]
    fn wake_word_standby_allows_non_editable_apps_while_enforcing_all_safety_guards() {
        let apps = default_apps();

        // Reading Chrome (non-editable, Ask-only) -> NOT armed for typing, YES eligible for wake word!
        let mut chrome_reading = base_input(&apps);
        chrome_reading.app_name = "Google Chrome";
        chrome_reading.focused_element_editable = Some(false);
        chrome_reading.dictate_ready = false;
        assert!(!evaluate_always_on_voice_eligibility(&chrome_reading).0);
        assert!(is_wake_word_standby_eligible(&chrome_reading, true, "bugle"));

        // Disabled or empty wake word -> never eligible
        assert!(!is_wake_word_standby_eligible(&chrome_reading, false, "bugle"));
        assert!(!is_wake_word_standby_eligible(&chrome_reading, true, "   "));

        // Safety guards block wake-word standby identically to Always-On Voice Type
        let mut muted = chrome_reading.clone();
        muted.muted = true;
        assert!(!is_wake_word_standby_eligible(&muted, true, "bugle"));

        let mut meeting = chrome_reading.clone();
        meeting.active_meeting_context = true;
        assert!(!is_wake_word_standby_eligible(&meeting, true, "bugle"));

        let mut redacted = chrome_reading.clone();
        redacted.window_redacted = true;
        assert!(!is_wake_word_standby_eligible(&redacted, true, "bugle"));

        let mut room_cd = chrome_reading.clone();
        room_cd.room_conversation_cooldown = true;
        assert!(!is_wake_word_standby_eligible(&room_cd, true, "bugle"));

        let mut afk = chrome_reading.clone();
        afk.user_idle_secs = Some(125.0);
        assert!(!is_wake_word_standby_eligible(&afk, true, "bugle"));
    }

    #[test]
    fn ai_and_coding_scope_restricts_to_ai_and_dev_apps() {
        let apps = default_apps();

        let mut orca = base_input(&apps);
        orca.scope = AlwaysOnVoiceScope::AiAndCodingAppsOnly;
        assert!(evaluate_always_on_voice_eligibility(&orca).0);

        let mut slack = base_input(&apps);
        slack.scope = AlwaysOnVoiceScope::AiAndCodingAppsOnly;
        slack.app_name = "Slack";
        slack.window_title = "#general";
        assert!(!evaluate_always_on_voice_eligibility(&slack).0);

        let mut chrome_claude = base_input(&apps);
        chrome_claude.scope = AlwaysOnVoiceScope::AiAndCodingAppsOnly;
        chrome_claude.app_name = "Google Chrome";
        chrome_claude.url = Some("https://claude.ai/chat/123");
        assert!(evaluate_always_on_voice_eligibility(&chrome_claude).0);

        let mut vscode = base_input(&apps);
        vscode.scope = AlwaysOnVoiceScope::AiAndCodingAppsOnly;
        vscode.app_name = "Visual Studio Code";
        assert!(evaluate_always_on_voice_eligibility(&vscode).0);
    }

    #[test]
    fn muting_always_on_closes_mic_stream_when_no_other_consumer_needs_vad() {
        // Always-On enabled & unmuted -> VAD stays open in silent standby
        assert!(should_keep_mic_vad_open(false, true, false, false));
        // Always-On muted & no legacy VAD & no Call Mic -> mic stream closes completely!
        assert!(!should_keep_mic_vad_open(false, true, true, false));
        // Legacy hands-free VAD enabled -> stays open even if Always-On is muted
        assert!(should_keep_mic_vad_open(true, true, true, false));
        // Call Mic active -> stays open even if Always-On is muted
        assert!(should_keep_mic_vad_open(false, true, true, true));
        // Everything off -> mic stream closed
        assert!(!should_keep_mic_vad_open(false, false, false, false));
    }

    #[test]
    fn defers_mic_stream_on_startup_only_during_ungranted_onboarding() {
        // First launch (onboarding not completed, mic not granted yet) -> defer mic open
        assert!(should_defer_mic_during_onboarding(false, false));
        // Once mic permission is granted during onboarding -> safe to open immediately
        assert!(!should_defer_mic_during_onboarding(false, true));
        // Returning user (onboarding completed) -> never defer
        assert!(!should_defer_mic_during_onboarding(true, false));
        assert!(!should_defer_mic_during_onboarding(true, true));
    }

    #[test]
    fn wake_voice_lock_defers_short_and_borderline_non_rival_rejects_without_blacklisting_epoch() {
        // Short (< 1.5s = 24,000 samples) opening without a strong rival -> defer even if low.
        assert!(should_defer_wake_voice_lock_reject(17_728, 0.15, 0.38, None));
        assert!(should_defer_wake_voice_lock_reject(
            23_999,
            0.15,
            0.38,
            Some(0.30)
        ));
        // Clearly non-owner (< threshold - 0.12 = 0.26) rejects once >= 1.5s accumulated.
        assert!(!should_defer_wake_voice_lock_reject(24_000, 0.18, 0.38, None));
        // Borderline miss (e.g. 0.29 at threshold 0.38, rival=None) defers up to 2.5s (40,000)
        // so soft/off-axis owner speech gets another half-second of voiced context before reject.
        assert!(should_defer_wake_voice_lock_reject(28_000, 0.29, 0.38, None));
        assert!(!should_defer_wake_voice_lock_reject(40_000, 0.29, 0.38, None));
        // Strong rival (>= 0.42) rejects immediately even on a short wake slice.
        assert!(!should_defer_wake_voice_lock_reject(
            12_000,
            0.35,
            0.38,
            Some(0.42)
        ));
    }

    #[test]
    fn wake_check_signature_re_evaluates_same_epoch_when_armed_state_recovers() {
        let paused_sig = WakeCheckSignature {
            pid: Some(1234),
            editable: Some(true),
            prompt_bar_focused: false,
            armed: false,
        };
        let armed_sig = WakeCheckSignature {
            armed: true,
            ..paused_sig
        };
        // Same epoch & same paused signature stays skipped to avoid polling spam.
        assert!(should_skip_checked_wake_epoch(42, 42, paused_sig, paused_sig));
        // Moving the mouse / clicking in the SAME text box flips `armed: false -> true`:
        // MUST NOT skip so the active speech epoch wakes immediately!
        assert!(!should_skip_checked_wake_epoch(42, 42, armed_sig, paused_sig));
        // Advancing to a new speech epoch always re-evaluates even with identical focus.
        assert!(!should_skip_checked_wake_epoch(43, 42, armed_sig, armed_sig));
    }

    #[test]
    fn wake_gate_retry_paces_same_epoch_without_blacklisting_following_speech() {
        let armed_sig = WakeCheckSignature {
            pid: Some(1234),
            editable: Some(true),
            prompt_bar_focused: false,
            armed: true,
        };
        let other_sig = WakeCheckSignature {
            pid: Some(5678),
            ..armed_sig
        };
        // Reject at 14_000 samples (e.g. click/inhale/soft onset right after preroll).
        // Within < WAKE_GATE_RETRY_DELTA_SAMPLES (3_200 = 200 ms), skip polling spam.
        assert!(should_skip_wake_gate_retry(
            7, 14_000, armed_sig, 7, 14_000, armed_sig
        ));
        assert!(should_skip_wake_gate_retry(
            7, 15_500, armed_sig, 7, 14_000, armed_sig
        ));
        assert!(should_skip_wake_gate_retry(
            7, 17_199, armed_sig, 7, 14_000, armed_sig
        ));
        // Once >= 200 ms of fresh audio arrives in the SAME epoch, MUST re-evaluate so real
        // speech following a click/inhale or soft opening syllable wakes instead of being dropped.
        assert!(!should_skip_wake_gate_retry(
            7, 17_200, armed_sig, 7, 14_000, armed_sig
        ));
        assert!(!should_skip_wake_gate_retry(
            7, 24_000, armed_sig, 7, 14_000, armed_sig
        ));
        // Changing focus/armed signature or advancing to a new epoch always retries immediately.
        assert!(!should_skip_wake_gate_retry(
            7, 14_500, other_sig, 7, 14_000, armed_sig
        ));
        assert!(!should_skip_wake_gate_retry(
            8, 14_500, armed_sig, 7, 14_000, armed_sig
        ));
    }

    #[test]
    fn paused_skip_log_gate_throttles_same_guard_and_surfaces_transitions_immediately() {
        let mut gate = PausedSkipLogGate::default();
        // First occurrence logs immediately with 0 suppressed.
        assert_eq!(gate.decide("Paused · Active meeting", "Zoom", 1_000), Some(0));
        // Repeated epochs under the exact same guard within 30 s are suppressed & counted.
        assert_eq!(gate.decide("Paused · Active meeting", "Zoom", 5_000), None);
        assert_eq!(gate.decide("Paused · Active meeting", "Zoom", 20_000), None);
        // Once 30 s elapses, emits periodic summary with suppressed=2.
        assert_eq!(
            gate.decide("Paused · Active meeting", "Zoom", 31_000),
            Some(2)
        );
        // Switching pause reason or focused app surfaces immediately with suppressed=0.
        assert_eq!(gate.decide("Paused · Active meeting", "Zoom", 35_000), None);
        assert_eq!(
            gate.decide("Paused · Privacy Guard", "Zoom", 36_000),
            Some(0)
        );
        assert_eq!(
            gate.decide("Paused · Privacy Guard", "Notes", 37_000),
            Some(0)
        );
    }

    #[test]
    fn merge_cached_window_enrichment_preserves_privacy_and_adapter_fields_only_for_same_window() {
        let cached = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            bundle_id: Some("com.google.Chrome".into()),
            window_title: "Private Tab".into(),
            pid: Some(4242),
            url: Some("https://claude.ai/chat/123".into()),
            is_private: true,
            active_child_process: Some("claude".into()),
            focused_element_role: Some("AXTextArea".into()),
            focused_element_label: Some("Message Claude".into()),
            context_key: Some("chrome:claude".into()),
            context_label: Some("Claude".into()),
            ..Default::default()
        };
        let live_same = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            window_title: "Private Tab".into(),
            pid: Some(4242),
            focused_element_editable: Some(true),
            ..Default::default()
        };
        let merged = merge_cached_window_enrichment(live_same, Some(&cached));
        assert!(merged.is_private);
        assert_eq!(merged.url.as_deref(), Some("https://claude.ai/chat/123"));
        assert_eq!(merged.active_child_process.as_deref(), Some("claude"));
        assert_eq!(merged.focused_element_role.as_deref(), Some("AXTextArea"));
        assert_eq!(merged.focused_element_label.as_deref(), Some("Message Claude"));
        assert_eq!(merged.context_key.as_deref(), Some("chrome:claude"));

        // Different tab title on same PID must NOT inherit previous tab's private/URL metadata.
        let live_other_tab = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            window_title: "Public Docs".into(),
            pid: Some(4242),
            ..Default::default()
        };
        let merged_other = merge_cached_window_enrichment(live_other_tab, Some(&cached));
        assert!(!merged_other.is_private);
        assert!(merged_other.url.is_none());
        assert!(merged_other.focused_element_role.is_none());
    }

    #[test]
    fn system_audio_speech_live_detects_in_progress_speech_without_transcript_lag() {
        // Inactive system audio is always false regardless of stale timestamps or RMS.
        assert!(!is_system_audio_speech_live(false, 4_000, 0.05, Some(1), 5));

        // Live Silero speech samples catch a remote speaker immediately before Whisper finalizes.
        assert!(is_system_audio_speech_live(true, 1_600, 0.002, None, 5));
        assert!(is_system_audio_speech_live(true, 1_600, 0.002, Some(30), 5));

        // Live system-audio RMS above floor catches speech immediately too.
        assert!(is_system_audio_speech_live(true, 0, 0.02, Some(30), 5));

        // Recent finalized transcript within window stays true during brief inter-word silence.
        assert!(is_system_audio_speech_live(true, 0, 0.001, Some(4), 5));

        // Quiet system audio with stale transcript returns false.
        assert!(!is_system_audio_speech_live(true, 0, 0.001, Some(10), 5));
        assert!(!is_system_audio_speech_live(true, 0, 0.001, None, 5));
    }

    #[test]
    fn background_meeting_live_persists_across_app_switches_and_clears_for_media_or_silence() {
        // 1. OS hardware/window detection wins immediately (e.g. occluded Zoom playing audio).
        assert!(evaluate_background_meeting_live(
            true, false, 0, None, None, false, false, false
        ));

        // 2. Hidden browser Google Meet after switching through 4+ Orca panes (evicted from
        //    recent_windows): active `meeting:*` scope + live speech + Chrome audio -> live!
        assert!(evaluate_background_meeting_live(
            false,
            true,
            3_200,
            Some(14),
            Some("meeting:google-meet:abc-defg-hij"),
            false,
            true,
            true
        ));

        // 3. Same hidden Google Meet during a 25s silent pause while Chrome audio stays open -> live!
        assert!(evaluate_background_meeting_live(
            false,
            true,
            0,
            Some(25),
            Some("meeting:google-meet:abc-defg-hij"),
            false,
            true,
            true
        ));

        // 4. Negative guard: switching to YouTube (`youtube:*` scope) immediately unblocks Always-On
        //    even if a meeting window is still in recent_windows and system audio is speaking!
        assert!(!evaluate_background_meeting_live(
            false,
            true,
            4_800,
            Some(1),
            Some("youtube:dQw4w9WgXcQ"),
            true,
            true,
            true
        ));

        // 5. Negative guard: leaving meeting and playing Spotify (not meeting-compatible audio app)
        //    unblocks Always-On immediately even if stale `meeting:*` scope hasn't sealed yet.
        assert!(!evaluate_background_meeting_live(
            false,
            true,
            4_800,
            Some(2),
            Some("meeting:zoom:zoom-meeting"),
            true,
            true,
            false
        ));

        // 6. Negative guard: after leaving meeting into silence (no audio apps running, >12s since
        //    last speech) Always-On re-arms promptly.
        assert!(!evaluate_background_meeting_live(
            false,
            true,
            0,
            Some(15),
            Some("meeting:zoom:zoom-meeting"),
            true,
            false,
            false
        ));
    }
}
