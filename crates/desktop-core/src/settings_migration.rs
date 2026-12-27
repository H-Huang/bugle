//! Idempotent schema migrations (v1 -> v9) and startup safety resets for `AppSettings`.

use shared_types::{AppSettings, PromptPreset, SttProviderKind};

/// Applies idempotent schema migrations (v1 -> v2 -> ... -> v9) and startup
/// safety resets to a loaded `AppSettings` instance. Returns `true` if any field was modified.
pub fn migrate_settings_in_place_with_model(
    settings: &mut AppSettings,
    has_openai_key: bool,
    default_whisper_model_id: &str,
) -> bool {
    let mut dirty = false;

    // Never start locked in click-through mode across restarts.
    if settings.click_through {
        settings.click_through = false;
        dirty = true;
    }

    // One-time migration for pre-v2 configs so existing users get non-colliding hotkeys
    // and screenshot-friendly default visibility.
    if settings.settings_version < 2 {
        if settings.hotkeys.toggle_click_through == "CommandOrControl+Shift+T" {
            settings.hotkeys.toggle_click_through = "CommandOrControl+Alt+Shift+T".to_string();
        }
        if settings.hotkeys.toggle_watching == "CommandOrControl+Shift+W" {
            settings.hotkeys.toggle_watching = "CommandOrControl+Alt+Shift+W".to_string();
        }
        settings.exclude_from_capture = false;
        settings.settings_version = 2;
        dirty = true;
    }

    // One-time migration for v3: switch default Apple Speech (which fails when macOS Siri &
    // Dictation are disabled) or keyless OpenAI STT over to cross-platform embedded Whisper.
    if settings.settings_version < 3 {
        let should_switch_to_local_whisper = settings.stt.provider == SttProviderKind::AppleSpeech
            || (!has_openai_key
                && settings.stt.provider == SttProviderKind::OpenAiCompatible
                && settings.stt.base_url.is_none());
        if should_switch_to_local_whisper {
            settings.stt.provider = SttProviderKind::LocalWhisper;
            settings.stt.model = default_whisper_model_id.to_string();
        }
        settings.settings_version = 3;
        dirty = true;
    }

    // One-time migration for v4: switch the default Anchor Pill local model from external
    // Ollama (`qwen2.5:3b`) over to the zero-dependency bundled Metal GGUF engine.
    if settings.settings_version < 4 {
        let is_old_default = settings.anchor_pill.local_model.provider
            == shared_types::ProviderKind::Ollama
            && settings.anchor_pill.local_model.model.trim() == "qwen2.5:3b";
        if is_old_default {
            settings.anchor_pill.local_model = shared_types::default_anchor_local_model();
        }
        settings.settings_version = 4;
        dirty = true;
    }

    // One-time migration for v5: move Show / Hide HUD (`toggle_hud`) from the 3-key chord
    // `CommandOrControl+Shift+Space` to `Alt+S` (`⌥S`), and retire the manual `paste_screenshot`
    // ("Attach Context") shortcut since context attachment is now automatic.
    if settings.settings_version < 5 {
        if settings.hotkeys.toggle_hud == "CommandOrControl+Shift+Space" {
            settings.hotkeys.toggle_hud = "Alt+S".to_string();
        }
        settings.hotkeys.paste_screenshot.clear();
        settings.settings_version = 5;
        dirty = true;
    }

    // One-time migration for v6: upgrade the previous default voice submit keyword
    // (`"submit, send it"` or `"send it"`) to `"submit, send, send it"` so both `"submit"`
    // and `"send"` work out of the box without clobbering custom user keywords.
    if settings.settings_version < 6 {
        let cur = settings.stt.ask_send_keyword.trim().to_ascii_lowercase();
        if cur == "submit, send it" || cur == "send it" {
            settings.stt.ask_send_keyword = "submit, send, send it".to_string();
        }
        settings.settings_version = 6;
        dirty = true;
    }

    // One-time migration for v7: bind `Alt+S` (`⌥S`) to Show Shortcut Badges
    // (`toggle_shortcut_hints`) instead of `Alt+Slash`, and restore `toggle_hud` to
    // `CommandOrControl+Shift+Space` if v5 previously moved it to `Alt+S`.
    if settings.settings_version < 7 {
        if settings.hotkeys.toggle_hud == "Alt+S" {
            settings.hotkeys.toggle_hud = "CommandOrControl+Shift+Space".to_string();
        }
        if matches!(
            settings.hotkeys.toggle_shortcut_hints.as_str(),
            "Alt+Slash" | "CommandOrControl+Shift+/" | ""
        ) {
            settings.hotkeys.toggle_shortcut_hints = "Alt+S".to_string();
        }
        settings.hotkeys.paste_screenshot.clear();
        settings.settings_version = 7;
        dirty = true;
    }

    // One-time migration for v8: make automatic TTS replies (`speak_agent_replies`) strictly
    // opt-in so installs that briefly saved `true` during prototyping start muted while still
    // honoring any explicit user opt-in afterward.
    if settings.settings_version < 8 {
        settings.speak_agent_replies = false;
        settings.settings_version = 8;
        dirty = true;
    }

    // One-time migration for v9: retire the built-in "Interview Assistant" preset and
    // "Interview Question Watcher" trigger rule so Ask HUD defaults to general screen Q&A.
    if settings.settings_version < 9 {
        settings.presets.retain(|p| p.id != "interview");
        if !settings.presets.iter().any(|p| p.id == "general") {
            settings.presets.insert(
                0,
                PromptPreset {
                    id: "general".to_string(),
                    name: "General Screen Helper".to_string(),
                    system_prompt: "You are a fast, helpful on-screen HUD assistant. Be concise, accurate, and directly answer based on the visible screen context.".to_string(),
                    default_user_prompt: "Summarize what is on my screen and highlight anything actionable.".to_string(),
                },
            );
        }
        if settings.active_preset_id == "interview"
            || !settings
                .presets
                .iter()
                .any(|p| p.id == settings.active_preset_id)
        {
            settings.active_preset_id = "general".to_string();
        }
        settings
            .trigger_rules
            .retain(|r| r.id != "interview-question");
        for rule in &mut settings.trigger_rules {
            if rule.preset_id.as_deref() == Some("interview") {
                rule.preset_id = Some("general".to_string());
            }
        }
        settings.settings_version = 9;
        dirty = true;
    }

    if !settings.presets.iter().any(|p| p.id == "call-copilot") {
        settings.presets.push(PromptPreset {
            id: "call-copilot".to_string(),
            name: "Call Copilot".to_string(),
            system_prompt: "You are a real-time silent Call Copilot on the user's HUD. Combine what is being said on the call with what is visible on screen. Give ultra-scannable markdown with:\n### Quick Answer\n- 2-3 crisp talking points the user can say right now\n### Smart Questions to Ask\n- 2-3 sharp follow-up questions or clarifications worth asking\nKeep every bullet short (<= 18 words) so the user can glance and speak naturally.".to_string(),
            default_user_prompt: "Help me respond to what is currently being discussed on this call and suggest smart questions to ask.".to_string(),
        });
        dirty = true;
    }

    if settings.stt.data_collection.speaker_id.trim().is_empty() {
        settings.stt.data_collection.speaker_id = uuid::Uuid::new_v4().to_string();
        dirty = true;
    }

    dirty
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migrates_v1_through_v9_and_is_idempotent_afterward() {
        let mut s = AppSettings {
            settings_version: 1,
            click_through: true,
            speak_agent_replies: true,
            active_preset_id: "interview".to_string(),
            ..Default::default()
        };
        s.presets.insert(
            0,
            PromptPreset {
                id: "interview".to_string(),
                name: "Interview Assistant".to_string(),
                system_prompt: "coach".to_string(),
                default_user_prompt: "answer".to_string(),
            },
        );
        s.stt.provider = SttProviderKind::AppleSpeech;
        s.hotkeys.toggle_hud = "CommandOrControl+Shift+Space".to_string();
        s.hotkeys.toggle_shortcut_hints = "Alt+Slash".to_string();
        s.hotkeys.paste_screenshot = "Alt+S".to_string();
        s.stt.ask_send_keyword = "send it".to_string();

        assert!(migrate_settings_in_place_with_model(
            &mut s,
            false,
            "large-v3-turbo-q8_0"
        ));
        assert_eq!(s.settings_version, 9);
        assert!(!s.click_through);
        assert!(!s.speak_agent_replies);
        assert_eq!(s.active_preset_id, "general");
        assert!(!s.presets.iter().any(|p| p.id == "interview"));
        assert!(!s.trigger_rules.iter().any(|r| r.id == "interview-question"));
        assert_eq!(s.stt.provider, SttProviderKind::LocalWhisper);
        assert_eq!(s.stt.model, "large-v3-turbo-q8_0");
        assert_eq!(s.hotkeys.toggle_hud, "CommandOrControl+Shift+Space");
        assert_eq!(s.hotkeys.toggle_shortcut_hints, "Alt+S");
        assert!(s.hotkeys.paste_screenshot.is_empty());
        assert_eq!(s.stt.ask_send_keyword, "submit, send, send it");

        // Second pass is a strict no-op, even after explicit user opt-in at v9.
        s.speak_agent_replies = true;
        assert!(!migrate_settings_in_place_with_model(
            &mut s,
            false,
            "large-v3-turbo-q8_0"
        ));
        assert!(s.speak_agent_replies);
    }
}
