use super::*;
use crate::live_dictation::*;
use chrono::Duration;
use hud_devtools::transcript_export::{
    sanitize_transcript_slug, validate_saved_transcript_filename, write_saved_transcript_to_dir,
    SaveTranscriptContextInput, SaveTranscriptFlagInput, SaveTranscriptSectionInput,
};


#[test]
fn filters_ptt_noise_but_keeps_short_words() {
    assert!(is_ptt_noise(""));
    assert!(is_ptt_noise("."));
    assert!(is_ptt_noise("..."));
    assert!(is_ptt_noise("[BLANK_AUDIO]"));
    assert!(!is_ptt_noise("ok"));
    assert!(!is_ptt_noise("fix the bug"));
}

#[test]
fn streams_live_with_zero_backspaces_and_self_corrects_in_place() {
    // 1. Happy path: pure append with 0 backspaces.
    let t1 = compute_live_target_text("Can we do.", "Can we do live word by", "", false);
    assert_eq!(t1.as_deref(), Some("Can we do"));
    assert_eq!(
        compute_text_replace_diff("", t1.as_deref().unwrap()),
        Some((0, "Can we do".to_string()))
    );

    let t2 = compute_live_target_text(
        "Can we do live word by",
        "Can we do live word by word and show",
        "Can we do",
        false,
    );
    assert_eq!(t2.as_deref(), Some("Can we do live word by"));
    assert_eq!(
        compute_text_replace_diff("Can we do", t2.as_deref().unwrap()),
        Some((0, " live word by".to_string()))
    );

    // 2. Final pass on stop appends remaining words + punctuation with 0 backspaces.
    assert_eq!(
        compute_text_replace_diff(
            "Can we do live word by",
            "Can we do live word by word and show up?"
        ),
        Some((0, " word and show up?".to_string()))
    );

    // 3. Single unstable word is held back until a pause or following word arrives.
    assert_eq!(compute_live_target_text("ahem", "ahem", "", false), None);

    // 4. Pause commit strips premature period; final pass restores exact punctuation.
    let paused = compute_live_target_text("Hello world.", "Hello world.", "", true);
    assert_eq!(paused.as_deref(), Some("Hello world"));
    assert_eq!(
        compute_text_replace_diff("Hello world", "Hello world?"),
        Some((0, "?".to_string()))
    );

    // 5. Momentary early-word disagreement holds off 1 pass instead of erasing already-typed text.
    assert_eq!(
        compute_live_target_text(
            "ahem app should be clear",
            "And the app should be clear where",
            "ahem app should be clear",
            false,
        ),
        None
    );

    // 6. Once the revised prefix agrees on the next pass, self-corrects cleanly in one edit
    // with zero duplicated words.
    let revised = compute_live_target_text(
        "And the app should be clear where",
        "And the app should be clear where we",
        "ahem app should be clear",
        false,
    );
    assert_eq!(revised.as_deref(), Some("And the app should be clear where"));
    assert_eq!(
        compute_text_replace_diff("ahem app should be clear", revised.as_deref().unwrap()),
        Some((24, "And the app should be clear where".to_string()))
    );

    // 7. Dual-Model primary polish on stop replaces only the divergent tail with minimal backspaces
    // (keeps the shared "app" prefix and replaces only " layer range" -> "lication layer latency.").
    assert_eq!(
        compute_text_replace_diff(
            "We should be clear about app layer range",
            "We should be clear about application layer latency."
        ),
        Some((12, "lication layer latency.".to_string()))
    );

    // 8. Empty or identical desired text produces no edit (never wipes out on blank pass).
    assert_eq!(compute_text_replace_diff("Hello", ""), None);
    assert_eq!(compute_text_replace_diff("Hello", "Hello"), None);
}

#[test]
fn prefix_locked_live_diff_never_scrambles_committed_text_on_competing_speaker() {
    // 1. Even if Whisper rewrites word #2 of a 55-char sentence ("Can we display..." -> "Could you display..."),
    //    compute_safe_tail_diff MUST NOT send 50+ backspaces (which scrambles Electron/Orca into "CanHUD?").
    //    Instead it anchor-aligns "our computer" and appends " HUD?" with 0 backspaces!
    let typed = "Can we display the application window in our computer";
    let revised = "Could you display the application window in our computer HUD?";
    let diff = compute_safe_tail_diff(typed, revised, MAX_LIVE_BACKSPACES);
    assert_eq!(diff, Some((0, " HUD?".to_string())));
    assert_eq!(
        apply_tail_edit(typed, 0, " HUD?"),
        "Can we display the application window in our computer HUD?"
    );

    // 2. Completed sentence boundary is permanently locked even if within MAX_LIVE_BACKSPACES.
    let two_sentences = "Done with step one. Now check";
    let rewritten_first = "Done with step two. Now check the logs";
    let diff2 = compute_safe_tail_diff(two_sentences, rewritten_first, MAX_LIVE_BACKSPACES);
    assert_eq!(diff2, Some((0, " the logs".to_string())));

    // 3. Totally unrelated background-speaker hallucination produces NO edit (refuses to wipe typed text).
    let diff3 = compute_safe_tail_diff(
        "Can we display the application window in our computer HUD?",
        "If you put the scissors outside then you'll have to move the board",
        MAX_LIVE_BACKSPACES,
    );
    assert_eq!(diff3, None);

    // 4. Short tail self-correction within MAX_LIVE_BACKSPACES still works seamlessly.
    let diff4 = compute_safe_tail_diff(
        "We should be clear about app layer range",
        "We should be clear about application layer latency.",
        MAX_LIVE_BACKSPACES,
    );
    assert_eq!(diff4, Some((12, "lication layer latency.".to_string())));

    // 5. Capitalization-only flicker ("Just test" -> "just test now") MUST NOT backspace
    //    already-typed words just to change case.
    let diff5 = compute_safe_tail_diff("Just test", "just test now", MAX_LIVE_BACKSPACES);
    assert_eq!(diff5, Some((0, " now".to_string())));
}

#[test]
fn default_hotkeys_all_parse_as_valid_shortcuts() {
    let hk = shared_types::HotkeyConfig::default();
    assert_eq!(hk.toggle_hud, "CommandOrControl+Shift+Space");
    assert_eq!(hk.toggle_shortcut_hints, "Alt+S");
    assert!(hk.paste_screenshot.is_empty());
    for spec in [
        hk.toggle_hud.as_str(),
        hk.capture_and_ask.as_str(),
        hk.push_to_talk.as_str(),
        hk.send_ask.as_str(),
        hk.cancel_auto_send.as_str(),
        hk.mode_input.as_str(),
        hk.mode_ask.as_str(),
        hk.mode_call.as_str(),
        hk.toggle_shortcut_hints.as_str(),
        hk.toggle_click_through.as_str(),
        hk.toggle_watching.as_str(),
        hk.flag_issue.as_str(),
        hk.toggle_stealth.as_str(),
        hk.toggle_voice_mute.as_str(),
    ] {
        assert!(
            spec.parse::<Shortcut>().is_ok(),
            "default hotkey `{spec}` failed to parse"
        );
    }
}

#[test]
fn call_final_guard_clears_abort_flag_even_when_mixed_single_and_dual_guards_overlap() {
    let counter = Arc::new(AtomicUsize::new(0));
    let abort_flag = Arc::new(AtomicBool::new(false));
    let dictation_priority = Arc::new(AtomicUsize::new(0));
    let guard_single = CallFinalGuard::enter(&counter, &abort_flag, &dictation_priority, true);
    assert!(abort_flag.load(Ordering::SeqCst));
    let guard_dual = CallFinalGuard::enter(&counter, &abort_flag, &dictation_priority, false);
    drop(guard_single);
    // Still 1 guard active
    assert!(abort_flag.load(Ordering::SeqCst));
    drop(guard_dual);
    // Last guard exited -> MUST clear abort_flag unconditionally when dictation isn't active
    assert!(!abort_flag.load(Ordering::SeqCst));

    // When foreground dictation holds priority, CallFinalGuard drop must NOT clear abort_flag.
    dictation_priority.store(1, Ordering::SeqCst);
    let guard_during_dictation =
        CallFinalGuard::enter(&counter, &abort_flag, &dictation_priority, true);
    drop(guard_during_dictation);
    assert!(abort_flag.load(Ordering::SeqCst));
}

#[test]
fn live_target_text_does_not_freeze_on_standalone_punctuation_token() {
    let target = compute_live_target_text(
        "Wait ... let us check",
        "Wait ... let us check the logs",
        "Wait",
        false,
    );
    assert_eq!(target.as_deref(), Some("Wait ... let us check"));
}

#[test]
fn safe_tail_diff_does_not_false_match_single_cjk_char_anchor() {
    // 1 CJK char is 3 UTF-8 bytes but only 1 char; must not anchor-match when prefix diverges.
    let typed = "这是一个非常长的前缀句子用于测试安全锁定 的";
    let unrelated = "完全不同的背景说话内容 的 后面还有更多词";
    assert_eq!(compute_safe_tail_diff(typed, unrelated, 4), None);
}

#[test]
fn windowed_live_transcript_merges_across_25s_rollover_without_duplicating_overlap() {
    use crate::live_dictation::merge_windowed_live_transcript;
    assert_eq!(
        merge_windowed_live_transcript(
            "First sentence before the pause.",
            "before the pause. Now I am talking again"
        ),
        "First sentence before the pause. Now I am talking again"
    );
    assert_eq!(
        merge_windowed_live_transcript("Already typed text", ""),
        "Already typed text"
    );
}

#[test]
fn diarize_timed_turns_splits_mid_chunk_speaker_switch_and_coalesces_same_speaker() {
    struct MockTurnEmbedder;
    impl SpeakerEmbedder for MockTurnEmbedder {
        fn backend_id(&self) -> &'static str {
            "mock-v1"
        }
        fn dimension(&self) -> usize {
            2
        }
        fn default_threshold(&self) -> f32 {
            0.70
        }
        fn embed(&self, pcm_16k: &[f32]) -> Option<Vec<f32>> {
            if pcm_16k.len() < 4_800 {
                return None;
            }
            let mean: f32 = pcm_16k.iter().copied().sum::<f32>() / pcm_16k.len() as f32;
            if mean > 0.0 {
                Some(vec![1.0, 0.0])
            } else {
                Some(vec![0.0, 1.0])
            }
        }
    }

    // 6.0 s chunk: 0..2s Speaker A (+0.2), 2..3.5s Speaker A (+0.2), 3.5..3.7s tiny interjection,
    // 3.7..6.0s Speaker B (-0.2).
    let mut pcm = vec![0.2f32; 56_000]; // 0..3.5s
    pcm.extend(vec![0.2f32; 3_200]); // 3.5..3.7s (too short to embed -> inherits Speaker A)
    pcm.extend(vec![-0.2f32; 36_800]); // 3.7..6.0s Speaker B

    let segments = vec![
        WhisperTimedSegment {
            start_ms: 0,
            end_ms: 2_000,
            text: "Welcome back everyone.".to_string(),
        },
        WhisperTimedSegment {
            start_ms: 2_000,
            end_ms: 3_500,
            text: "Today we are testing two speakers.".to_string(),
        },
        WhisperTimedSegment {
            start_ms: 3_500,
            end_ms: 3_700,
            text: "Right.".to_string(),
        },
        WhisperTimedSegment {
            start_ms: 3_700,
            end_ms: 6_000,
            text: "Totally, and my voice is completely different.".to_string(),
        },
    ];

    let embedder = MockTurnEmbedder;
    let mut diarizer = SpeakerClusterer::new("mock-v1", 0.70, 8);
    let turns = diarize_timed_turns(
        &embedder,
        &mut diarizer,
        &pcm,
        &segments,
        "fallback",
        "",
        None,
        None,
    );

    assert_eq!(turns.len(), 2, "expected 2 speaker turns, got {turns:?}");
    assert_eq!(turns[0].speaker_id.as_deref(), Some("spk-1"));
    assert_eq!(
        turns[0].text,
        "Welcome back everyone. Today we are testing two speakers. Right."
    );
    assert_eq!(turns[1].speaker_id.as_deref(), Some("spk-2"));
    assert_eq!(
        turns[1].text,
        "Totally, and my voice is completely different."
    );
}

#[test]
fn saved_transcript_validates_filenames_and_writes_markdown() {
    assert!(validate_saved_transcript_filename("../secret.md").is_err());
    assert!(validate_saved_transcript_filename("sub/file.md").is_err());
    assert!(validate_saved_transcript_filename("notes.txt").is_err());
    assert!(validate_saved_transcript_filename("").is_err());
    assert_eq!(
        validate_saved_transcript_filename("2026-12-25_zoom.md").unwrap(),
        "2026-12-25_zoom.md"
    );
    assert_eq!(
        sanitize_transcript_slug("Zoom — Weekly Architecture Sync!"),
        "zoom-weekly-architecture-sync"
    );

    let tmp_dir =
        std::env::temp_dir().join(format!("hud-transcript-test-{}", uuid::Uuid::new_v4()));
    let sections = vec![
        SaveTranscriptSectionInput {
            speaker_label: "Alice".to_string(),
            timestamp: Some("2026-12-25T11:30:00Z".to_string()),
            text: "Can we ship the Redis optimization today?".to_string(),
        },
        SaveTranscriptSectionInput {
            speaker_label: "You".to_string(),
            timestamp: Some("2026-12-25T11:31:00Z".to_string()),
            text: "Yes, benchmarks are green.".to_string(),
        },
    ];
    let flags = vec![SaveTranscriptFlagInput {
        speaker_label: "Alice".to_string(),
        text: "Redis optimization".to_string(),
        is_phrase: true,
    }];

    let page_contexts = vec![
        SaveTranscriptContextInput {
            app_name: "Google Chrome".to_string(),
            window_title: "Weekly Sync — Docs".to_string(),
            url: Some("https://docs.example.com/weekly-sync".to_string()),
            captured_at: Some("2026-12-25T11:30:00Z".to_string()),
            text: "Agenda:\n1. Redis p99 latency\n2. Cache rollout".to_string(),
        },
        // Consecutive duplicate should be deduplicated automatically
        SaveTranscriptContextInput {
            app_name: "Google Chrome".to_string(),
            window_title: "Weekly Sync — Docs".to_string(),
            url: Some("https://docs.example.com/weekly-sync".to_string()),
            captured_at: Some("2026-12-25T11:30:20Z".to_string()),
            text: "Agenda:\n1. Redis p99 latency\n2. Cache rollout".to_string(),
        },
        SaveTranscriptContextInput {
            app_name: "GitHub".to_string(),
            window_title: "PR #42 — Pipelining".to_string(),
            url: Some("https://github.com/org/repo/pull/42".to_string()),
            captured_at: Some("2026-12-25T11:31:00Z".to_string()),
            text: "Diff: pipeline batch size 32".to_string(),
        },
    ];

    let first = write_saved_transcript_to_dir(
        &tmp_dir,
        Some("Weekly Sync"),
        Some("Zoom — Weekly Sync"),
        &sections,
        &flags,
        &page_contexts,
        Some(300),
        None,
        chrono::Local::now(),
    )
    .expect("should write initial transcript");

    assert!(first.file_name.ends_with("_weekly-sync.md"));
    assert_eq!(first.section_count, 2);
    assert_eq!(first.flag_count, 1);
    assert_eq!(first.page_context_count, 2);

    let content = std::fs::read_to_string(&first.path).expect("should read saved markdown");
    assert!(content.contains("# Weekly Sync"));
    assert!(content.contains("- **Duration:** 5m 00s"));
    assert!(content.contains("- **Context:** Zoom — Weekly Sync"));
    assert!(content.contains("- **URL:** https://docs.example.com/weekly-sync"));
    assert!(content.contains("- **Speakers:** Alice, You"));
    assert!(content.contains("- **Page Snapshots:** 2"));
    assert!(content.contains("## Page Context"));
    assert!(content.contains("Agenda:\n1. Redis p99 latency\n2. Cache rollout"));
    assert!(content.contains("Diff: pipeline batch size 32"));
    assert!(content.contains("## Flagged Moments"));
    assert!(content.contains("**Alice** *(phrase)*: \"Redis optimization\""));
    assert!(content.contains("Can we ship the Redis optimization today?"));
    assert!(content.contains("Yes, benchmarks are green."));

    // Saving again with existing_file_name updates the same file in place
    let mut updated_sections = sections.clone();
    updated_sections.push(SaveTranscriptSectionInput {
        speaker_label: "Alice".to_string(),
        timestamp: None,
        text: "Awesome, let's merge it.".to_string(),
    });
    let second = write_saved_transcript_to_dir(
        &tmp_dir,
        Some("Weekly Sync"),
        Some("Zoom — Weekly Sync"),
        &updated_sections,
        &flags,
        &page_contexts,
        Some(320),
        Some(&first.file_name),
        chrono::Local::now(),
    )
    .expect("should update existing transcript");

    assert_eq!(second.file_name, first.file_name);
    assert_eq!(second.section_count, 3);
    assert_eq!(second.page_context_count, 2);
    let updated_content = std::fs::read_to_string(&second.path).expect("should read updated");
    assert!(updated_content.contains("Awesome, let's merge it."));
    assert!(updated_content.contains("- **Duration:** 5m 20s"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn explicit_paste_context_routes_post_dictation_and_falls_back_cleanly() {
    let now = Utc::now();
    let mut fresh_dictation = HudCard::new(
        "Live Dictation",
        Some("Live dictated into Orca".to_string()),
        "Check the layout in Chrome\n\n[HUD Context | App: Chrome]",
        "live-dictation",
        HudCardStatus::Done,
    );
    fresh_dictation.created_at = now - Duration::seconds(15);

    let mut stale_dictation = HudCard::new(
        "Live Dictation",
        None,
        "Old dictation from earlier",
        "live-dictation",
        HudCardStatus::Done,
    );
    stale_dictation.created_at = now - Duration::seconds(300);

    let hint = recent_dictation_hint_from_cards(&[fresh_dictation, stale_dictation], now);
    assert_eq!(hint, "Check the layout in Chrome");

    // Coding app with plain dictation (no verbal cue) -> resolves WorkspaceSubject (Computer HUD)
    let orca_win = shared_types::ActiveWindowInfo {
        app_name: "Orca".to_string(),
        window_title: "computer-hud".to_string(),
        context_label: Some("computer-hud / main · Antigravity".to_string()),
        ..Default::default()
    };
    let empty_decision = ContextDecision {
        window: ContextWindowChoice::None,
        window_label: None,
        attach_page_header: false,
        attach_screenshot: false,
        attach_context_json: true,
        transcript: TranscriptAttachment::None,
        suggested_session: None,
        confidence: 0.9,
        ambiguous: false,
        reason: "No cues".to_string(),
        source: context_engine::ContextRoutingSource::LocalRules,
    };
    let coding_resolved = finalize_explicit_paste_decision(
        empty_decision.clone(),
        &orca_win,
        &[],
        10_000,
        false,
        true,
        false,
    )
    .expect("coding app should resolve to concrete context decision");
    assert_eq!(coding_resolved.window, ContextWindowChoice::Hud);
    assert!(coding_resolved.attach_page_header);
    assert!(coding_resolved.attach_screenshot);
    assert!(!coding_resolved.attach_context_json);

    // Non-coding app without explicit override -> returns None to trigger PNG screenshot fallback
    let slack_win = shared_types::ActiveWindowInfo {
        app_name: "Slack".to_string(),
        window_title: "#general".to_string(),
        ..Default::default()
    };
    assert!(finalize_explicit_paste_decision(
        empty_decision.clone(),
        &slack_win,
        &[],
        10_000,
        false,
        false,
        false,
    )
    .is_none());

    // Explicit user override (even in Slack) honors selected source + transcript toggle
    let override_decision = ContextDecision {
        window: ContextWindowChoice::Focused,
        window_label: Some("Slack · #general".to_string()),
        attach_page_header: false,
        attach_screenshot: false,
        attach_context_json: true,
        transcript: TranscriptAttachment::None,
        suggested_session: None,
        confidence: 1.0,
        ambiguous: false,
        reason: "User override".to_string(),
        source: context_engine::ContextRoutingSource::UserOverride,
    };
    let explicit = finalize_explicit_paste_decision(
        override_decision,
        &slack_win,
        &[],
        10_000,
        true,
        false,
        true,
    )
    .expect("explicit override should always resolve");
    assert!(explicit.attach_page_header);
    assert!(!explicit.attach_screenshot);
    assert_eq!(explicit.transcript, TranscriptAttachment::Recent);

    // Exact voice-session tracking prevents duplicate auto-context for the same dictation
    // without blocking a new dictation session right afterwards with a hardcoded timer.
    assert!(is_manual_context_already_attached_for_session(7, Some(7)));
    assert!(!is_manual_context_already_attached_for_session(7, Some(8)));
    assert!(!is_manual_context_already_attached_for_session(0, Some(0)));
    assert!(!is_manual_context_already_attached_for_session(7, None));
}

#[test]
fn option_space_toggles_mute_in_always_on_mode_and_dictates_when_off() {
    // When Always-On Voice is enabled (and not paused for a meeting), ⌥Space acts as the fast
    // 2-key Mute/Unmute toggle both in standby and during an active auto-armed turn.
    assert_eq!(
        resolve_ptt_press_action(
            false,
            false,
            false,
            false,
            true,
            false,
            VoiceHotkeyAction::DictateApp
        ),
        PttPressAction::ToggleAlwaysOnMute
    );
    assert_eq!(
        resolve_ptt_press_action(
            true,
            true,
            false,
            false,
            true,
            false,
            VoiceHotkeyAction::DictateApp
        ),
        PttPressAction::ToggleAlwaysOnMute
    );
    // When Always-On Voice is paused for an active background meeting/call (e.g. screen-sharing
    // an IDE on Zoom/Meet), ⌥Space falls back to Push-to-Talk so the user can dictate on demand
    // without leaving the call unprotected.
    assert_eq!(
        resolve_ptt_press_action(
            false,
            false,
            false,
            false,
            true,
            true,
            VoiceHotkeyAction::DictateApp
        ),
        PttPressAction::StartDictation
    );
    assert_eq!(
        resolve_ptt_press_action(
            true,
            false,
            true,
            false,
            true,
            true,
            VoiceHotkeyAction::DictateApp
        ),
        PttPressAction::StopActiveDictation
    );
    assert_eq!(
        resolve_ptt_press_action(
            true,
            false,
            false,
            false,
            true,
            true,
            VoiceHotkeyAction::DictateApp
        ),
        PttPressAction::IgnoreWhileHeld
    );
    // Anchor Pill focused still dictates into the Anchor Pill (even when Always-On is enabled).
    assert_eq!(
        resolve_ptt_press_action(
            false,
            false,
            false,
            true,
            true,
            false,
            VoiceHotkeyAction::ToggleMeetingMic
        ),
        PttPressAction::StartDictation
    );
    // Meeting window without Anchor Pill focus still toggles meeting mic (even when paused for meeting).
    assert_eq!(
        resolve_ptt_press_action(
            false,
            false,
            false,
            false,
            true,
            true,
            VoiceHotkeyAction::ToggleMeetingMic
        ),
        PttPressAction::ToggleMeetingMic
    );
    // When Always-On Voice is disabled, ⌥Space starts/stops Push-to-Talk normally.
    assert_eq!(
        resolve_ptt_press_action(
            false,
            false,
            false,
            false,
            false,
            false,
            VoiceHotkeyAction::DictateApp
        ),
        PttPressAction::StartDictation
    );
    assert_eq!(
        resolve_ptt_press_action(
            false,
            false,
            false,
            false,
            false,
            false,
            VoiceHotkeyAction::DictateHud
        ),
        PttPressAction::StartDictation
    );
    assert_eq!(
        resolve_ptt_press_action(
            true,
            false,
            true,
            false,
            false,
            false,
            VoiceHotkeyAction::DictateApp
        ),
        PttPressAction::StopActiveDictation
    );
    // Key-repeat while holding push-to-talk is ignored until release.
    assert_eq!(
        resolve_ptt_press_action(
            true,
            false,
            false,
            false,
            false,
            false,
            VoiceHotkeyAction::DictateApp
        ),
        PttPressAction::IgnoreWhileHeld
    );
}

#[test]
fn slice_live_utterance_pcm_trims_prefix_and_caps_to_30s_tail() {
    let pcm: Vec<f32> = (0..10).map(|i| i as f32).collect();
    // Normal window offset after base_sample.
    assert_eq!(slice_live_utterance_pcm(100, &pcm, 104), vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    // Window start earlier than base_sample clamps cleanly to 0.
    assert_eq!(slice_live_utterance_pcm(100, &pcm, 80), pcm);
    // Window start past slice end returns empty rather than panicking.
    assert!(slice_live_utterance_pcm(100, &pcm, 200).is_empty());

    // Utterances longer than MAX_REPRO_PCM_SAMPLES keep the most recent 30s tail.
    let long_len = dictation_trace::MAX_REPRO_PCM_SAMPLES + 123;
    let long_pcm: Vec<f32> = (0..long_len).map(|i| i as f32).collect();
    let trimmed = slice_live_utterance_pcm(0, &long_pcm, 0);
    assert_eq!(trimmed.len(), dictation_trace::MAX_REPRO_PCM_SAMPLES);
    assert_eq!(trimmed[0], 123.0);
    assert_eq!(*trimmed.last().unwrap(), (long_len - 1) as f32);
}

#[test]
fn youtube_transcript_voice_routing_and_auto_send_helpers() {
    let self_pid = 4242;
    let youtube_win = shared_types::ActiveWindowInfo {
        app_name: "Google Chrome".to_string(),
        window_title: "Rust Async Explained - YouTube".to_string(),
        pid: Some(9001),
        url: Some("https://www.youtube.com/watch?v=abc123".to_string()),
        focused_element_editable: Some(false),
        ..Default::default()
    };
    let orca_win = shared_types::ActiveWindowInfo {
        app_name: "Orca".to_string(),
        window_title: "computer-hud".to_string(),
        pid: Some(9002),
        focused_element_editable: Some(true),
        ..Default::default()
    };
    let self_hud_win = shared_types::ActiveWindowInfo {
        app_name: "Computer HUD".to_string(),
        window_title: "Computer HUD".to_string(),
        pid: Some(self_pid),
        focused_element_editable: Some(false),
        ..Default::default()
    };
    let self_hud_prompt_input = shared_types::ActiveWindowInfo {
        focused_element_editable: Some(true),
        ..self_hud_win.clone()
    };

    assert!(is_self_hud_window(&self_hud_win, self_pid));
    assert!(!is_self_hud_window(&youtube_win, self_pid));
    assert!(!is_self_hud_window(&orca_win, self_pid));

    // 1. On the Transcript page with Computer HUD focused: preserve YouTube context and force Ask HUD.
    let (resolved, force_ask) = resolve_voice_start_target(
        self_hud_win.clone(),
        Some(youtube_win.clone()),
        self_pid,
        true,
    );
    assert_eq!(resolved.app_name, "Google Chrome");
    assert!(force_ask);

    // 2. Clicking PromptBar input inside HUD (even outside Transcript page): never self-dictate or hijack Orca.
    let (resolved_input, force_ask_input) = resolve_voice_start_target(
        self_hud_prompt_input,
        Some(orca_win.clone()),
        self_pid,
        false,
    );
    assert_eq!(resolved_input.app_name, "Orca");
    assert!(force_ask_input);

    // 3. Clicking non-input HUD Dictate button outside Transcript page still targets cached Orca for live dictation.
    let (resolved_dictate, force_ask_dictate) = resolve_voice_start_target(
        self_hud_win,
        Some(orca_win.clone()),
        self_pid,
        false,
    );
    assert_eq!(resolved_dictate.app_name, "Orca");
    assert!(!force_ask_dictate);

    // 4. Smart Turn auto-send stays active while passively transcribing YouTube (call_mic_active=false, non-meeting),
    //    and stays suppressed during an actual meeting or active call mic.
    assert!(!is_live_call_suppressing_auto_send(
        false,
        context_engine::is_meeting_window(&youtube_win)
    ));
    assert!(is_live_call_suppressing_auto_send(true, false));
    assert!(is_live_call_suppressing_auto_send(false, true));

    // 5. Spoken or typed Ask HUD questions on the Transcript page use the Record Q&A prompt;
    //    external FocusedAppPaste dictation does not.
    assert!(should_use_record_qa_prompt(
        &AgentTargetKind::DirectVlm,
        true,
        true,
        None,
        true
    ));
    assert!(!should_use_record_qa_prompt(
        &AgentTargetKind::FocusedAppPaste,
        true,
        true,
        None,
        true
    ));
    assert!(!should_use_record_qa_prompt(
        &AgentTargetKind::DirectVlm,
        true,
        false,
        None,
        true
    ));
    assert!(!should_use_record_qa_prompt(
        &AgentTargetKind::DirectVlm,
        true,
        true,
        Some("code-review"),
        true
    ));
}

#[test]
fn record_segment_audio_ring_matches_highlighted_word_and_replaces_cleanly() {
    let ring = Mutex::new(std::collections::VecDeque::new());
    push_recent_record_segment_audio(
        &ring,
        "seg-1".to_string(),
        "Welcome to the Rust tutorial.".to_string(),
        Arc::new(vec![0.1f32; 16_000]),
    );
    push_recent_record_segment_audio(
        &ring,
        "seg-2".to_string(),
        "Today we build a Tory desktop app.".to_string(),
        Arc::new(vec![0.2f32; 24_000]),
    );

    let ids = vec!["seg-1".to_string(), "seg-2".to_string()];
    let (pcm, matched_text) =
        resolve_record_segment_audio(&ring, &ids, "Tory").expect("matched segment");
    assert_eq!(pcm.len(), 24_000);
    assert_eq!(matched_text, "Today we build a Tory desktop app.");

    let fixed = replace_excerpt_in_text(&matched_text, "tory", "Tauri");
    assert_eq!(fixed, "Today we build a Tauri desktop app.");

    let terms = extract_correction_terms("Tory", "Tauri");
    assert_eq!(terms, vec!["Tauri".to_string()]);
}

#[test]
fn load_settings_from_path_preserves_corrupt_file_and_writes_backup() {
    let tmp = std::env::temp_dir().join(format!("hud-settings-corrupt-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&tmp).unwrap();
    let path = tmp.join("settings.json");
    let corrupt_json = r#"{"primaryModel": { truncated"#;
    std::fs::write(&path, corrupt_json).unwrap();

    let (loaded, should_persist) = load_settings_from_path(&path, false);
    assert_eq!(loaded.settings_version, AppSettings::default().settings_version);
    assert!(
        !should_persist,
        "corrupt settings.json must NOT trigger auto-overwrite with defaults"
    );
    // Original corrupt settings.json must NOT be overwritten with defaults.
    assert_eq!(std::fs::read_to_string(&path).unwrap(), corrupt_json);
    let backups: Vec<_> = std::fs::read_dir(&tmp)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("settings.json.corrupt-"))
        .collect();
    assert_eq!(backups.len(), 1, "expected exactly one corrupt backup file");
    assert_eq!(
        std::fs::read_to_string(backups[0].path()).unwrap(),
        corrupt_json
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn reveal_local_path_roots_reject_outside_paths_and_allow_configured_files() {
    let tmp = std::env::temp_dir().join(format!("hud-reveal-roots-{}", uuid::Uuid::new_v4()));
    let clips_dir = tmp.join("clips");
    let bin_dir = tmp.join("bin");
    std::fs::create_dir_all(&clips_dir).unwrap();
    std::fs::create_dir_all(&bin_dir).unwrap();
    let allowed_bin = bin_dir.join("whisper-cli");
    let sibling_bin = bin_dir.join("unrelated-bin");
    let clip_file = clips_dir.join("clip-1.mp4");
    std::fs::write(&allowed_bin, b"").unwrap();
    std::fs::write(&sibling_bin, b"").unwrap();
    std::fs::write(&clip_file, b"").unwrap();

    let mut settings = AppSettings::default();
    settings.dashcam.clips_dir = Some(clips_dir.to_string_lossy().to_string());
    settings.stt.whisper_bin_path = Some(allowed_bin.to_string_lossy().to_string());
    let roots = commands::allowed_reveal_roots(&settings);

    assert!(desktop_core::my_data::validate_path_inside_hud_roots(
        &clip_file.to_string_lossy(),
        &roots
    )
    .is_ok());
    assert!(desktop_core::my_data::validate_path_inside_hud_roots(
        &allowed_bin.to_string_lossy(),
        &roots
    )
    .is_ok());
    // Allowing a configured binary file must NOT expose sibling files in the same directory.
    assert!(desktop_core::my_data::validate_path_inside_hud_roots(
        &sibling_bin.to_string_lossy(),
        &roots
    )
    .is_err());

    #[cfg(target_os = "macos")]
    {
        assert!(background::is_macos_bundle_path(std::path::Path::new(
            "/Applications/Terminal.app"
        )));
        assert!(background::is_macos_bundle_path(std::path::Path::new(
            "/tmp/evil.PKG"
        )));
        assert!(!background::is_macos_bundle_path(std::path::Path::new(
            "/tmp/clips"
        )));
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn peak_frame_rms_preserves_short_speech_after_vad_preroll_silence() {
    // 0.7 s silent VAD pre-roll (11,200 samples) + 0.3 s quiet speech (4,800 samples at 0.020 RMS).
    let mut pcm = vec![0.0f32; 11_200];
    pcm.extend(std::iter::repeat_n(0.020f32, 4_800));
    let speech_gate = (0.025f32 * 0.6).clamp(0.008, 0.04); // 0.015

    // Whole-slice RMS is diluted below `speech_gate` by the leading silent pre-roll.
    assert!(dictation_core::compute_rms(&pcm) < speech_gate);
    // Peak 100 ms frame RMS cleanly detects the speech burst.
    assert!(peak_frame_rms(&pcm, 1_600) >= speech_gate);
    assert_eq!(peak_frame_rms(&[], 1_600), 0.0);
}
