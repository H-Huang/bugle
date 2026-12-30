//! Cross-boundary regression tests catching silent drift between:
//! 1. Frontend `invoke("...")` calls in `apps/desktop/src/lib/ipc.ts` and registered Tauri
//!    commands in `apps/desktop/src-tauri/src/lib.rs` (`tauri::generate_handler![...]`).
//! 2. Tauri window labels in `tauri.conf.json` and `capabilities/default.json`.
//! 3. Legacy `settings.json` backwards compatibility and schema migrations (v1 -> v4).
//! 4. Rust <-> TypeScript camelCase JSON contracts for Anchor Pill & embedded LLM payloads.

use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::migrate_settings_in_place;
use shared_types::{
    AlwaysOnVoiceScope, AlwaysOnVoiceStatus, AnchorLocalModelStatus, AnchorPillMode,
    AnchorPillPayload, AppSettings, EmbeddedLlmModelInfo, HudEvent, ProviderKind, SttProviderKind,
};

fn tauri_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Extracts all string command names from `invoke<...>("cmd_name"` or `invoke("cmd_name"` in `ipc.ts`.
fn extract_ts_invoked_commands(src: &str) -> BTreeSet<String> {
    let mut cmds = BTreeSet::new();
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if src[i..].starts_with("invoke") {
            let before_ok = i == 0
                || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_' || bytes[i - 1] == b'.');
            if before_ok {
                let mut j = i + "invoke".len();
                // Skip optional generic parameter `<...>` (handling nested `<...>`).
                if j < bytes.len() && bytes[j] == b'<' {
                    let mut depth = 0usize;
                    while j < bytes.len() {
                        match bytes[j] {
                            b'<' => depth += 1,
                            b'>' => {
                                depth -= 1;
                                if depth == 0 {
                                    j += 1;
                                    break;
                                }
                            }
                            _ => {}
                        }
                        j += 1;
                    }
                }
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'(' {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() && (bytes[j] == b'"' || bytes[j] == b'\'') {
                        let quote = bytes[j];
                        j += 1;
                        let start = j;
                        while j < bytes.len() && bytes[j] != quote {
                            j += 1;
                        }
                        if j > start && j < bytes.len() {
                            let name = &src[start..j];
                            if name
                                .bytes()
                                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
                            {
                                cmds.insert(name.to_string());
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }
    cmds
}

/// Extracts all registered command names inside `tauri::generate_handler![...]` in `lib.rs`.
fn extract_rust_registered_commands(src: &str) -> BTreeSet<String> {
    let marker = "tauri::generate_handler![";
    let start = src
        .find(marker)
        .expect("lib.rs must contain tauri::generate_handler![")
        + marker.len();
    let rest = &src[start..];
    let end = rest
        .find("])")
        .expect("tauri::generate_handler![ must close with ])");
    let body = &rest[..end];

    let mut cmds = BTreeSet::new();
    for raw_line in body.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        for token in line.split(',') {
            let trimmed = token.trim();
            if trimmed.is_empty() {
                continue;
            }
            let leaf = trimmed.rsplit("::").next().unwrap_or(trimmed).trim();
            if !leaf.is_empty() {
                cmds.insert(leaf.to_string());
            }
        }
    }
    cmds
}

#[test]
fn every_frontend_ipc_command_is_registered_in_tauri_handler() {
    let root = tauri_root();
    let ipc_ts_path = root.join("../src/lib/ipc.ts");
    let lib_rs_path = root.join("src/lib.rs");

    let ipc_ts = std::fs::read_to_string(&ipc_ts_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", ipc_ts_path.display()));
    let lib_rs = std::fs::read_to_string(&lib_rs_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", lib_rs_path.display()));

    let invoked = extract_ts_invoked_commands(&ipc_ts);
    let registered = extract_rust_registered_commands(&lib_rs);

    assert!(
        invoked.len() >= 30,
        "expected at least 30 frontend IPC commands in ipc.ts, parsed only {}",
        invoked.len()
    );
    assert!(
        registered.len() >= 30,
        "expected at least 30 backend commands in generate_handler![], parsed only {}",
        registered.len()
    );

    let missing: Vec<&String> = invoked.difference(&registered).collect();
    assert!(
        missing.is_empty(),
        "Frontend ipc.ts invokes Tauri command(s) NOT registered in lib.rs generate_handler![]: {missing:?}"
    );
}

#[test]
fn tauri_windows_and_capabilities_stay_in_sync() {
    let root = tauri_root();
    let conf: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("tauri.conf.json")).expect("read tauri.conf.json"),
    )
    .expect("parse tauri.conf.json");
    let caps: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("capabilities/default.json"))
            .expect("read capabilities/default.json"),
    )
    .expect("parse capabilities/default.json");

    let conf_labels: BTreeSet<String> = conf["app"]["windows"]
        .as_array()
        .expect("app.windows array")
        .iter()
        .filter_map(|w| w["label"].as_str().map(str::to_string))
        .collect();
    let cap_labels: BTreeSet<String> = caps["windows"]
        .as_array()
        .expect("capabilities windows array")
        .iter()
        .filter_map(|w| w.as_str().map(str::to_string))
        .collect();

    assert!(conf_labels.contains("main"), "missing main window in tauri.conf.json");
    assert!(
        conf_labels.contains("anchor-pill"),
        "missing anchor-pill window in tauri.conf.json"
    );

    // `tauri-plugin-updater` panics during app startup if `plugins.updater` is missing or malformed.
    let updater_cfg = &conf["plugins"]["updater"];
    assert!(
        updater_cfg.is_object(),
        "plugins.updater must be an object in tauri.conf.json so tauri-plugin-updater initializes cleanly"
    );
    assert!(
        updater_cfg["pubkey"].is_string(),
        "plugins.updater.pubkey must be a string in tauri.conf.json"
    );
    assert_eq!(
        updater_cfg["requireSignedVersion"].as_bool(),
        Some(true),
        "plugins.updater.requireSignedVersion must be enabled to cryptographically bind signed versions"
    );
    let endpoints = updater_cfg["endpoints"]
        .as_array()
        .expect("plugins.updater.endpoints must be an array");
    assert!(
        !endpoints.is_empty()
            && endpoints
                .iter()
                .all(|e| e.as_str().is_some_and(|u| u.starts_with("https://"))),
        "plugins.updater.endpoints must contain valid https:// URLs"
    );
    for label in &conf_labels {
        assert!(
            cap_labels.contains(label),
            "window `{label}` in tauri.conf.json is missing from capabilities/default.json"
        );
    }
}

#[test]
fn legacy_settings_migrate_cleanly_to_v4_without_clobbering_custom_models() {
    // 1. Legacy v1 settings: click-through stuck on, Apple Speech, pre-Dashcam / pre-AnchorPill JSON.
    let mut v1_json = serde_json::to_value(AppSettings::default()).unwrap();
    let obj = v1_json.as_object_mut().unwrap();
    obj.insert("settingsVersion".to_string(), serde_json::json!(1));
    obj.insert("clickThrough".to_string(), serde_json::json!(true));
    obj.insert("excludeFromCapture".to_string(), serde_json::json!(true));
    obj.remove("dashcam");
    obj.remove("anchorPill");
    obj.remove("voiceAppRouting");
    obj.remove("enabledTools");
    obj["stt"]["provider"] = serde_json::json!("appleSpeech");
    obj["hotkeys"]["toggleClickThrough"] = serde_json::json!("CommandOrControl+Shift+T");

    let mut v1: AppSettings =
        serde_json::from_value(v1_json).expect("v1 settings JSON must deserialize cleanly");
    assert!(migrate_settings_in_place(&mut v1, false));
    assert_eq!(v1.settings_version, 14);
    assert!(!v1.click_through, "click_through must reset on startup");
    assert_eq!(v1.stt.provider, SttProviderKind::LocalWhisper);
    assert_eq!(v1.stt.model, "parakeet-tdt-0.6b-v2");
    assert_eq!(v1.anchor_pill.local_model.provider, ProviderKind::Embedded);
    assert_eq!(
        v1.anchor_pill.local_model.model,
        shared_types::default_anchor_local_model().model
    );
    assert!(v1.dashcam.enabled);

    // 2. Previous v3 default Ollama Anchor Pill (`qwen2.5:3b`) migrates to zero-dep Embedded.
    let mut v3_default = AppSettings {
        settings_version: 3,
        ..Default::default()
    };
    v3_default.anchor_pill.local_model.provider = ProviderKind::Ollama;
    v3_default.anchor_pill.local_model.model = "qwen2.5:3b".to_string();
    assert!(migrate_settings_in_place(&mut v3_default, false));
    assert_eq!(v3_default.settings_version, 14);
    assert_eq!(
        v3_default.anchor_pill.local_model.provider,
        ProviderKind::Embedded
    );
    assert_eq!(
        v3_default.anchor_pill.local_model.model,
        shared_types::default_anchor_local_model().model
    );

    // 3. Explicit user Ollama customization (`llama3.2:3b`) is preserved across migration.
    let mut v3_custom = AppSettings {
        settings_version: 3,
        ..Default::default()
    };
    v3_custom.anchor_pill.local_model.provider = ProviderKind::Ollama;
    v3_custom.anchor_pill.local_model.model = "llama3.2:3b".to_string();
    assert!(migrate_settings_in_place(&mut v3_custom, false));
    assert_eq!(v3_custom.settings_version, 14);
    assert_eq!(
        v3_custom.anchor_pill.local_model.provider,
        ProviderKind::Ollama
    );
    assert_eq!(v3_custom.anchor_pill.local_model.model, "llama3.2:3b");

    // 4. v4 -> v7 clears retired `paste_screenshot`, keeps `toggle_hud` on
    //    `CommandOrControl+Shift+Space`, and binds `Alt+S` to Show Shortcut Badges.
    let mut v4_default = AppSettings {
        settings_version: 4,
        ..Default::default()
    };
    v4_default.hotkeys.toggle_hud = "CommandOrControl+Shift+Space".to_string();
    v4_default.hotkeys.toggle_shortcut_hints = "Alt+Slash".to_string();
    v4_default.hotkeys.paste_screenshot = "Alt+S".to_string();
    assert!(migrate_settings_in_place(&mut v4_default, false));
    assert_eq!(v4_default.settings_version, 14);
    assert_eq!(v4_default.hotkeys.toggle_hud, "CommandOrControl+Shift+Space");
    assert_eq!(v4_default.hotkeys.toggle_shortcut_hints, "Alt+S");
    assert!(v4_default.hotkeys.paste_screenshot.is_empty());

    let mut v4_custom = AppSettings {
        settings_version: 4,
        ..Default::default()
    };
    v4_custom.hotkeys.toggle_hud = "Alt+H".to_string();
    v4_custom.hotkeys.toggle_shortcut_hints = "Alt+K".to_string();
    v4_custom.hotkeys.paste_screenshot = "Alt+S".to_string();
    assert!(migrate_settings_in_place(&mut v4_custom, false));
    assert_eq!(v4_custom.settings_version, 14);
    assert_eq!(v4_custom.hotkeys.toggle_hud, "Alt+H");
    assert_eq!(v4_custom.hotkeys.toggle_shortcut_hints, "Alt+K");
    assert!(v4_custom.hotkeys.paste_screenshot.is_empty());

    // 5. v5 -> v7 upgrades old default `"submit, send it"` to `"submit, send, send it"` while
    //    preserving custom user keywords like `"over"`, and moves `Alt+S` from `toggle_hud`
    //    onto `toggle_shortcut_hints`.
    let mut v5_default = AppSettings {
        settings_version: 5,
        ..Default::default()
    };
    v5_default.stt.ask_send_keyword = "submit, send it".to_string();
    v5_default.hotkeys.toggle_hud = "Alt+S".to_string();
    v5_default.hotkeys.toggle_shortcut_hints = "Alt+Slash".to_string();
    assert!(migrate_settings_in_place(&mut v5_default, false));
    assert_eq!(v5_default.settings_version, 14);
    assert_eq!(v5_default.stt.ask_send_keyword, "submit, send, send it");
    assert_eq!(v5_default.hotkeys.toggle_hud, "CommandOrControl+Shift+Space");
    assert_eq!(v5_default.hotkeys.toggle_shortcut_hints, "Alt+S");

    let mut v5_custom = AppSettings {
        settings_version: 5,
        ..Default::default()
    };
    v5_custom.stt.ask_send_keyword = "over".to_string();
    assert!(migrate_settings_in_place(&mut v5_custom, false));
    assert_eq!(v5_custom.settings_version, 14);
    assert_eq!(v5_custom.stt.ask_send_keyword, "over");

    // 6. v7 -> v8 resets prototype auto-speech opt-in to false once, then preserves explicit opt-in.
    let mut v7_tts = AppSettings {
        settings_version: 7,
        speak_agent_replies: true,
        ..Default::default()
    };
    assert!(migrate_settings_in_place(&mut v7_tts, false));
    assert_eq!(v7_tts.settings_version, 14);
    assert!(!v7_tts.speak_agent_replies);
    assert_eq!(v7_tts.active_preset_id, "general");
    assert!(!v7_tts.presets.iter().any(|p| p.id == "interview"));
    assert!(!v7_tts
        .trigger_rules
        .iter()
        .any(|r| r.id == "interview-question"));

    // 7. Migration is idempotent once at v9 and preserves user opt-in.
    v7_tts.speak_agent_replies = true;
    assert!(!migrate_settings_in_place(&mut v7_tts, false));
    assert!(v7_tts.speak_agent_replies);
    assert!(!migrate_settings_in_place(&mut v5_custom, false));
}

#[test]
fn embedded_llm_and_anchor_pill_ipc_json_contracts_match_typescript() {
    assert_eq!(
        serde_json::to_value(ProviderKind::Embedded).unwrap(),
        serde_json::json!("embedded")
    );

    let model_info = serde_json::to_value(EmbeddedLlmModelInfo {
        id: "qwen3.5-4b-q4".to_string(),
        label: "Qwen3.5 4B".to_string(),
        filename: "Qwen3.5-4B-Q4_K_M.gguf".to_string(),
        size_mb: 2614,
        recommended: true,
        downloaded: false,
        path: "/tmp/qwen.gguf".to_string(),
    })
    .unwrap();
    assert_eq!(model_info["sizeMb"], 2614);
    assert_eq!(model_info["downloaded"], false);

    let dl_evt = serde_json::to_value(HudEvent::EmbeddedLlmDownloadProgress {
        model_id: "qwen3.5-4b-q4".to_string(),
        downloaded_bytes: 512,
        total_bytes: Some(1024),
        done: false,
        error: None,
    })
    .unwrap();
    assert_eq!(dl_evt["type"], "embeddedLlmDownloadProgress");
    assert_eq!(dl_evt["data"]["modelId"], "qwen3.5-4b-q4");
    assert_eq!(dl_evt["data"]["downloadedBytes"], 512);
    assert_eq!(dl_evt["data"]["totalBytes"], 1024);

    let status = serde_json::to_value(AnchorLocalModelStatus {
        reachable: true,
        endpoint: "embedded://metal-gguf".to_string(),
        configured_model: "qwen3.5-4b-q4".to_string(),
        resolved_model: Some("qwen3.5-4b-q4".to_string()),
        available_models: vec!["qwen3.5-4b-q4".to_string()],
        error: None,
    })
    .unwrap();
    assert_eq!(status["configuredModel"], "qwen3.5-4b-q4");
    assert_eq!(status["resolvedModel"], "qwen3.5-4b-q4");

    let pill = serde_json::to_value(AnchorPillPayload {
        id: "anchor-1".to_string(),
        mode: AnchorPillMode::Highlight,
        context_key: "app:code".to_string(),
        app_name: "Code".to_string(),
        context_badge: "Code · lib.rs".to_string(),
        window_title: "lib.rs".to_string(),
        selected_text: Some("Mutex".to_string()),
        primary_question: "Explain Mutex".to_string(),
        secondary_questions: vec![],
        active_question: String::new(),
        answer_markdown: String::new(),
        cached: false,
        streaming: false,
        expanded: false,
        api_key_configured: true,
        error: None,
    })
    .unwrap();
    assert_eq!(pill["mode"], "highlight");
    assert_eq!(pill["selectedText"], "Mutex");
    assert_eq!(pill["primaryQuestion"], "Explain Mutex");
}

#[test]
fn always_on_voice_type_json_contract_and_legacy_defaults_match_ts() {
    let status = AlwaysOnVoiceStatus {
        enabled: true,
        muted: false,
        armed: true,
        active: false,
        reason: "Armed · Orca".to_string(),
    };
    let evt = serde_json::to_value(HudEvent::AlwaysOnVoiceStatusChanged(status)).unwrap();
    assert_eq!(evt["type"], "alwaysOnVoiceStatusChanged");
    assert_eq!(evt["data"]["enabled"], true);
    assert_eq!(evt["data"]["muted"], false);
    assert_eq!(evt["data"]["armed"], true);
    assert_eq!(evt["data"]["active"], false);
    assert_eq!(evt["data"]["reason"], "Armed · Orca");

    assert_eq!(
        serde_json::to_value(AlwaysOnVoiceScope::AllEditableInputs).unwrap(),
        "allEditableInputs"
    );
    assert_eq!(
        serde_json::to_value(AlwaysOnVoiceScope::AiAndCodingAppsOnly).unwrap(),
        "aiAndCodingAppsOnly"
    );

    // Legacy settings.json without the new Always-On / Wake Word fields deserializes cleanly with defaults.
    let mut legacy = serde_json::to_value(AppSettings::default()).unwrap();
    if let Some(stt) = legacy.get_mut("stt").and_then(|v| v.as_object_mut()) {
        stt.remove("alwaysOnVoiceType");
        stt.remove("alwaysOnVoiceScope");
        stt.remove("alwaysOnIdleStandbySecs");
        stt.remove("wakeWordEnabled");
        stt.remove("wakeWord");
    }
    if let Some(hotkeys) = legacy.get_mut("hotkeys").and_then(|v| v.as_object_mut()) {
        hotkeys.remove("toggleVoiceMute");
    }
    let parsed: AppSettings = serde_json::from_value(legacy).unwrap();
    assert!(parsed.stt.always_on_voice_type);
    assert_eq!(
        parsed.stt.always_on_voice_scope,
        AlwaysOnVoiceScope::AllEditableInputs
    );
    assert_eq!(parsed.stt.always_on_idle_standby_secs, 5);
    assert!(parsed.stt.wake_word_enabled);
    assert_eq!(parsed.stt.wake_word, "bugle");
    assert_eq!(parsed.hotkeys.toggle_voice_mute, "Alt+Shift+M");
}

#[test]
fn owner_voiceprint_json_contract_and_legacy_settings_defaults_match_ts() {
    let status = shared_types::OwnerVoiceprintStatus {
        enrolled: true,
        sample_count: 3,
        backend_id: "coreml-campplus-v1".to_string(),
        active_backend_id: "coreml-campplus-v1".to_string(),
        needs_re_enroll: false,
        neural_ane_ready: true,
        threshold: 0.38,
        enabled: true,
        strict_manual: false,
        enrollment_clips_saved: 3,
        dataset_dir: "/tmp/voice-dataset".to_string(),
        enrollment_clips: vec![shared_types::OwnerVoiceEnrollmentClip {
            id: "clip-1".to_string(),
            prompt_text: "Deploy the quantized Whisper service.".to_string(),
            duration_secs: 3.2,
            created_at: "2026-12-26T18:00:00Z".to_string(),
        }],
    };
    let val = serde_json::to_value(&status).unwrap();
    assert_eq!(val["enrolled"], true);
    assert_eq!(val["sampleCount"], 3);
    assert_eq!(val["backendId"], "coreml-campplus-v1");
    assert_eq!(val["activeBackendId"], "coreml-campplus-v1");
    assert_eq!(val["needsReEnroll"], false);
    assert_eq!(val["neuralAneReady"], true);
    assert_eq!(val["enrollmentClipsSaved"], 3);
    assert_eq!(val["strictManual"], false);
    assert_eq!(val["enrollmentClips"][0]["id"], "clip-1");
    assert_eq!(
        val["enrollmentClips"][0]["promptText"],
        "Deploy the quantized Whisper service."
    );

    // Legacy settings.json without ownerVoiceLock* fields deserializes cleanly with defaults.
    let mut legacy = serde_json::to_value(AppSettings::default()).unwrap();
    if let Some(stt) = legacy.get_mut("stt").and_then(|v| v.as_object_mut()) {
        stt.remove("ownerVoiceLockEnabled");
        stt.remove("ownerVoiceLockStrictManual");
        stt.remove("ownerVoiceLockThreshold");
    }
    let parsed: AppSettings = serde_json::from_value(legacy).unwrap();
    assert!(!parsed.stt.owner_voice_lock_enabled);
    assert!(!parsed.stt.owner_voice_lock_strict_manual);
    assert!((parsed.stt.owner_voice_lock_threshold - 0.38).abs() < 1e-5);
}

fn extract_settings_assistant_accounted_paths(ts_src: &str) -> BTreeSet<String> {
    let mut paths = BTreeSet::new();

    // 1. Extract `settingsPath: "..."` entries from SETTINGS_CAPABILITIES.
    for line in ts_src.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("settingsPath:") {
            let val = rest.trim().trim_end_matches(',').trim();
            if val.len() >= 2 && val.starts_with('"') && val.ends_with('"') {
                paths.insert(val[1..val.len() - 1].to_string());
            }
        }
    }

    // 2. Extract keys from `export const NON_CHAT_SETTINGS_PATHS: ... = { ... };`.
    if let Some(start_idx) = ts_src.find("export const NON_CHAT_SETTINGS_PATHS") {
        let block = &ts_src[start_idx..];
        if let Some(brace_open) = block.find('{') {
            let after_open = &block[brace_open + 1..];
            if let Some(brace_close) = after_open.find("};") {
                for line in after_open[..brace_close].lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() || trimmed.starts_with("//") {
                        continue;
                    }
                    if let Some(colon_idx) = trimmed.find(':') {
                        let raw_key = trimmed[..colon_idx].trim();
                        let key = raw_key
                            .strip_prefix('"')
                            .and_then(|s| s.strip_suffix('"'))
                            .unwrap_or(raw_key);
                        if !key.is_empty() {
                            paths.insert(key.to_string());
                        }
                    }
                }
            }
        }
    }

    paths
}

#[test]
fn app_settings_fields_are_accounted_for_in_settings_assistant_registry() {
    let ts_path = tauri_root().join("../src/lib/settingsAssistant.ts");
    let ts_src = std::fs::read_to_string(&ts_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", ts_path.display()));
    let accounted = extract_settings_assistant_accounted_paths(&ts_src);
    assert!(
        accounted.len() >= 30,
        "expected >= 30 accounted settings paths in settingsAssistant.ts, got {}",
        accounted.len()
    );

    let default_json = serde_json::to_value(AppSettings::default()).unwrap();
    let root = default_json
        .as_object()
        .expect("AppSettings must serialize as a JSON object");

    let mut missing = Vec::new();
    for (top_key, val) in root {
        // If the entire top-level object/field is explicitly accounted for (e.g. primaryModel,
        // hotkeys, excludeFromCapture), we're covered.
        if accounted.contains(top_key) {
            continue;
        }
        // Otherwise, if it's a nested settings struct (stt, dashcam, anchorPill, workContext,
        // ghostCursor, etc.), every child field must be explicitly registered.
        if let Some(child_map) = val.as_object() {
            if child_map.is_empty() {
                missing.push(top_key.clone());
                continue;
            }
            for child_key in child_map.keys() {
                let full_path = format!("{top_key}.{child_key}");
                if !accounted.contains(&full_path) {
                    missing.push(full_path);
                }
            }
        } else {
            missing.push(top_key.clone());
        }
    }

    missing.sort();
    assert!(
        missing.is_empty(),
        "New AppSettings field(s) are not registered in apps/desktop/src/lib/settingsAssistant.ts: {:?}\n\
         Add a typed capability with `settingsPath` in SETTINGS_CAPABILITIES so users can ask about & update it in chat,\n\
         or explicitly add it to NON_CHAT_SETTINGS_PATHS if it is internal/runtime-only or unsafe to edit via chat.",
        missing
    );
}
