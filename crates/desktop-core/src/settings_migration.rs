//! Idempotent schema migrations (v1 -> v14) and startup safety resets for `AppSettings`.

use shared_types::{AppSettings, PromptPreset, SttProviderKind};

fn is_english_stt_language(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return true;
    }
    let base = trimmed.split(['-', '_']).next().unwrap_or(trimmed);
    base.eq_ignore_ascii_case("en")
}

/// Applies idempotent schema migrations (v1 -> v2 -> ... -> v14) and startup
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

    // One-time migration for v10: retire sticky `"debugger"` (`Code & UI Debugger`) as the
    // default Ask HUD persona so Ask HUD uses the adaptive `"general"` prompt cleanly, and
    // upgrade the legacy 1-line `"general"` system prompt unless the user customized it.
    if settings.settings_version < 10 {
        const LEGACY_GENERAL_PROMPT: &str = "You are a fast, helpful on-screen HUD assistant. Be concise, accurate, and directly answer based on the visible screen context.";
        let adaptive_general_prompt = AppSettings::default()
            .presets
            .into_iter()
            .find(|p| p.id == "general")
            .map(|p| p.system_prompt)
            .unwrap_or_else(|| LEGACY_GENERAL_PROMPT.to_string());

        if let Some(general) = settings.presets.iter_mut().find(|p| p.id == "general") {
            if general.system_prompt.trim() == LEGACY_GENERAL_PROMPT {
                general.system_prompt = adaptive_general_prompt;
            }
        } else {
            settings.presets.insert(
                0,
                PromptPreset {
                    id: "general".to_string(),
                    name: "General Screen Helper".to_string(),
                    system_prompt: adaptive_general_prompt,
                    default_user_prompt:
                        "Summarize what is on my screen and highlight anything actionable."
                            .to_string(),
                },
            );
        }

        if settings.active_preset_id == "debugger"
            || settings.active_preset_id.trim().is_empty()
            || !settings
                .presets
                .iter()
                .any(|p| p.id == settings.active_preset_id)
        {
            settings.active_preset_id = "general".to_string();
        }
        settings.settings_version = 10;
        dirty = true;
    }

    // One-time migration for v11: upgrade built-in local LLM selections from retired Qwen2.5
    // Candle GGUFs to the Qwen3.5 llama.cpp catalog while preserving external Ollama/custom models.
    if settings.settings_version < 11 {
        if settings.anchor_pill.local_model.provider == shared_types::ProviderKind::Embedded {
            let upgraded = match settings.anchor_pill.local_model.model.trim().to_ascii_lowercase().as_str() {
                "qwen2.5-0.5b-q4" => Some("qwen3.5-0.8b-q4".to_string()),
                "qwen2.5-1.5b-q3" => Some("qwen3.5-2b-q4".to_string()),
                "qwen2.5-1.5b-q4" | "qwen2.5-3b-q4" | "" => {
                    Some(shared_types::default_anchor_local_model().model)
                }
                _ => None,
            };
            if let Some(next_model) = upgraded {
                settings.anchor_pill.local_model.model = next_model;
            }
        }
        settings.settings_version = 11;
        dirty = true;
    }

    // One-time migration for v12: simplify Attention Queue defaults from 3-key chords
    // (`Alt+Shift+N`, `Alt+Shift+A`) to ergonomic 2-key shortcuts (`Alt+N`, `Alt+A`),
    // preserving any custom user bindings.
    if settings.settings_version < 12 {
        if settings.hotkeys.next_attention_item == "Alt+Shift+N" {
            settings.hotkeys.next_attention_item = "Alt+N".to_string();
        }
        if settings.hotkeys.toggle_auto_next == "Alt+Shift+A" {
            settings.hotkeys.toggle_auto_next = "Alt+A".to_string();
        }
        settings.settings_version = 12;
        dirty = true;
    }

    // One-time migration for v13: upgrade untouched English installs on the old Dual-Model
    // Whisper default (`large-v3-turbo-q8_0` + `auto`/`small.en-q5_1`) to single-model
    // Parakeet TDT (`default_whisper_model_id`), while preserving non-English languages,
    // custom Whisper model choices, custom LoRA `whisper_model_path` overrides, and cloud STT.
    if settings.settings_version < 13 {
        let has_custom_path = settings
            .stt
            .whisper_model_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_some();
        let is_old_default_model = matches!(
            settings.stt.model.trim().to_ascii_lowercase().as_str(),
            "" | "on-device" | "large-v3-turbo-q8_0"
        );
        let is_old_default_streaming = matches!(
            settings
                .stt
                .streaming_model
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            None | Some("") | Some("auto") | Some("small.en-q5_1")
        );
        if settings.stt.provider == SttProviderKind::LocalWhisper
            && !has_custom_path
            && is_english_stt_language(&settings.stt.language)
            && is_old_default_model
            && is_old_default_streaming
        {
            settings.stt.model = default_whisper_model_id.to_string();
            settings.stt.streaming_model = None;
        }
        settings.settings_version = 13;
        dirty = true;
    }

    // One-time migration for v14: upgrade the untouched legacy Ollama watcher default
    // (`qwen2.5vl:7b`) to the compact multimodal `qwen3.5:4b`, while preserving configs
    // where the user explicitly enabled `use_watcher_model` or chose another model.
    if settings.settings_version < 14 {
        if !settings.use_watcher_model
            && settings.watcher_model.provider == shared_types::ProviderKind::Ollama
            && settings
                .watcher_model
                .model
                .trim()
                .eq_ignore_ascii_case("qwen2.5vl:7b")
        {
            settings.watcher_model.model = "qwen3.5:4b".to_string();
        }
        settings.settings_version = 14;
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
    fn migrates_v1_through_v14_and_is_idempotent_afterward() {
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
        s.hotkeys.next_attention_item = "Alt+Shift+N".to_string();
        s.hotkeys.toggle_auto_next = "Alt+Shift+A".to_string();
        s.stt.ask_send_keyword = "send it".to_string();

        assert!(migrate_settings_in_place_with_model(
            &mut s,
            false,
            "parakeet-tdt-0.6b-v2"
        ));
        assert_eq!(s.settings_version, 14);
        assert!(!s.click_through);
        assert!(!s.speak_agent_replies);
        assert_eq!(s.active_preset_id, "general");
        assert!(!s.presets.iter().any(|p| p.id == "interview"));
        assert!(!s.trigger_rules.iter().any(|r| r.id == "interview-question"));
        assert_eq!(s.stt.provider, SttProviderKind::LocalWhisper);
        assert_eq!(s.stt.model, "parakeet-tdt-0.6b-v2");
        assert_eq!(s.stt.streaming_model, None);
        assert_eq!(s.hotkeys.toggle_hud, "CommandOrControl+Shift+Space");
        assert_eq!(s.hotkeys.toggle_shortcut_hints, "Alt+S");
        assert!(s.hotkeys.paste_screenshot.is_empty());
        assert_eq!(s.hotkeys.next_attention_item, "Alt+N");
        assert_eq!(s.hotkeys.toggle_auto_next, "Alt+A");
        assert_eq!(s.stt.ask_send_keyword, "submit, send, send it");
        let general_prompt = s
            .presets
            .iter()
            .find(|p| p.id == "general")
            .expect("general preset")
            .system_prompt
            .as_str();
        assert!(general_prompt.contains("Skip filler preambles"));

        // Second pass is a strict no-op, even after explicit user opt-in / Whisper switch at v13.
        s.speak_agent_replies = true;
        s.hotkeys.next_attention_item = "Alt+Shift+N".to_string();
        s.stt.model = "large-v3-turbo-q8_0".to_string();
        s.stt.streaming_model = Some("small.en-q5_1".to_string());
        assert!(!migrate_settings_in_place_with_model(
            &mut s,
            false,
            "parakeet-tdt-0.6b-v2"
        ));
        assert!(s.speak_agent_replies);
        assert_eq!(s.hotkeys.next_attention_item, "Alt+Shift+N");
        assert_eq!(s.stt.model, "large-v3-turbo-q8_0");
        assert_eq!(s.stt.streaming_model.as_deref(), Some("small.en-q5_1"));

        // Stale v9 installs stuck on `"debugger"` migrate cleanly to `"general"`, while custom
        // user presets are preserved untouched.
        let mut stale_debugger = AppSettings {
            settings_version: 9,
            active_preset_id: "debugger".to_string(),
            ..Default::default()
        };
        assert!(migrate_settings_in_place_with_model(
            &mut stale_debugger,
            false,
            "parakeet-tdt-0.6b-v2"
        ));
        assert_eq!(stale_debugger.settings_version, 14);
        assert_eq!(stale_debugger.active_preset_id, "general");

        let mut custom_preset = AppSettings {
            settings_version: 9,
            active_preset_id: "my-custom".to_string(),
            ..Default::default()
        };
        custom_preset.presets.push(PromptPreset {
            id: "my-custom".to_string(),
            name: "Concise Reviewer".to_string(),
            system_prompt: "Custom reviewer prompt.".to_string(),
            default_user_prompt: "Review.".to_string(),
        });
        assert!(migrate_settings_in_place_with_model(
            &mut custom_preset,
            false,
            "parakeet-tdt-0.6b-v2"
        ));
        assert_eq!(custom_preset.settings_version, 14);
        assert_eq!(custom_preset.active_preset_id, "my-custom");

        // v10 installs on legacy `qwen2.5-1.5b-q4` upgrade to the Qwen3.5 default, while
        // explicit `qwen2.5-0.5b-q4` upgrades to ultra-light `qwen3.5-0.8b-q4`.
        let mut v10_legacy = AppSettings {
            settings_version: 10,
            ..Default::default()
        };
        v10_legacy.anchor_pill.local_model.provider = shared_types::ProviderKind::Embedded;
        v10_legacy.anchor_pill.local_model.model = "qwen2.5-1.5b-q4".to_string();
        assert!(migrate_settings_in_place_with_model(
            &mut v10_legacy,
            false,
            "parakeet-tdt-0.6b-v2"
        ));
        assert_eq!(v10_legacy.settings_version, 14);
        assert_eq!(
            v10_legacy.anchor_pill.local_model.model,
            shared_types::default_anchor_local_model().model
        );

        let mut v10_ultralight = AppSettings {
            settings_version: 10,
            ..Default::default()
        };
        v10_ultralight.anchor_pill.local_model.provider = shared_types::ProviderKind::Embedded;
        v10_ultralight.anchor_pill.local_model.model = "qwen2.5-0.5b-q4".to_string();
        assert!(migrate_settings_in_place_with_model(
            &mut v10_ultralight,
            false,
            "parakeet-tdt-0.6b-v2"
        ));
        assert_eq!(v10_ultralight.anchor_pill.local_model.model, "qwen3.5-0.8b-q4");

        // v11 installs preserve custom Next / Auto-next hotkeys while migrating old defaults.
        let mut v11_custom_hotkeys = AppSettings {
            settings_version: 11,
            ..Default::default()
        };
        v11_custom_hotkeys.hotkeys.next_attention_item = "Alt+J".to_string();
        v11_custom_hotkeys.hotkeys.toggle_auto_next = "Alt+Shift+A".to_string();
        assert!(migrate_settings_in_place_with_model(
            &mut v11_custom_hotkeys,
            false,
            "parakeet-tdt-0.6b-v2"
        ));
        assert_eq!(v11_custom_hotkeys.settings_version, 14);
        assert_eq!(v11_custom_hotkeys.hotkeys.next_attention_item, "Alt+J");
        assert_eq!(v11_custom_hotkeys.hotkeys.toggle_auto_next, "Alt+A");

        // v12 untouched English Whisper Dual-Model default migrates to single-model Parakeet TDT.
        let mut v12_default_en = AppSettings {
            settings_version: 12,
            ..Default::default()
        };
        v12_default_en.stt.model = "large-v3-turbo-q8_0".to_string();
        v12_default_en.stt.streaming_model = Some("small.en-q5_1".to_string());
        v12_default_en.stt.language = "en".to_string();
        assert!(migrate_settings_in_place_with_model(
            &mut v12_default_en,
            false,
            "parakeet-tdt-0.6b-v2"
        ));
        assert_eq!(v12_default_en.settings_version, 14);
        assert_eq!(v12_default_en.stt.model, "parakeet-tdt-0.6b-v2");
        assert_eq!(v12_default_en.stt.streaming_model, None);

        // v12 non-English installs stay on multilingual Whisper.
        let mut v12_multilingual = AppSettings {
            settings_version: 12,
            ..Default::default()
        };
        v12_multilingual.stt.model = "large-v3-turbo-q8_0".to_string();
        v12_multilingual.stt.language = "es".to_string();
        assert!(migrate_settings_in_place_with_model(
            &mut v12_multilingual,
            false,
            "parakeet-tdt-0.6b-v2"
        ));
        assert_eq!(v12_multilingual.settings_version, 14);
        assert_eq!(v12_multilingual.stt.model, "large-v3-turbo-q8_0");

        // v12 custom Whisper model or custom LoRA path is preserved untouched.
        let mut v12_custom_lora = AppSettings {
            settings_version: 12,
            ..Default::default()
        };
        v12_custom_lora.stt.model = "large-v3-turbo-q8_0".to_string();
        v12_custom_lora.stt.whisper_model_path = Some("/tmp/my-lora.bin".to_string());
        assert!(migrate_settings_in_place_with_model(
            &mut v12_custom_lora,
            false,
            "parakeet-tdt-0.6b-v2"
        ));
        assert_eq!(v12_custom_lora.stt.model, "large-v3-turbo-q8_0");
        assert_eq!(
            v12_custom_lora.stt.whisper_model_path.as_deref(),
            Some("/tmp/my-lora.bin")
        );

        let mut v12_custom_model = AppSettings {
            settings_version: 12,
            ..Default::default()
        };
        v12_custom_model.stt.model = "base.en-q5_1".to_string();
        assert!(migrate_settings_in_place_with_model(
            &mut v12_custom_model,
            false,
            "parakeet-tdt-0.6b-v2"
        ));
        assert_eq!(v12_custom_model.stt.model, "base.en-q5_1");

        // v13 untouched `qwen2.5vl:7b` watcher default upgrades to `qwen3.5:4b`;
        // active `use_watcher_model = true` preserves the user's configured model.
        let mut v13_default_watcher = AppSettings {
            settings_version: 13,
            use_watcher_model: false,
            ..Default::default()
        };
        v13_default_watcher.watcher_model.model = "qwen2.5vl:7b".to_string();
        assert!(migrate_settings_in_place_with_model(
            &mut v13_default_watcher,
            false,
            "parakeet-tdt-0.6b-v2"
        ));
        assert_eq!(v13_default_watcher.settings_version, 14);
        assert_eq!(v13_default_watcher.watcher_model.model, "qwen3.5:4b");

        let mut v13_active_watcher = AppSettings {
            settings_version: 13,
            use_watcher_model: true,
            ..Default::default()
        };
        v13_active_watcher.watcher_model.model = "qwen2.5vl:7b".to_string();
        assert!(migrate_settings_in_place_with_model(
            &mut v13_active_watcher,
            false,
            "parakeet-tdt-0.6b-v2"
        ));
        assert_eq!(v13_active_watcher.settings_version, 14);
        assert_eq!(v13_active_watcher.watcher_model.model, "qwen2.5vl:7b");
    }
}
