pub mod audio;
pub mod capture;
pub mod diarization;
pub mod fast_action;
pub mod ghost_cursor;
pub mod linux_a11y;
#[cfg(target_os = "macos")]
pub mod macos_ffi;
pub mod ocr;
pub mod parakeet;
pub mod platform_window;
pub mod process_tree;
pub mod qos;
pub mod silero_vad;
pub mod smart_turn;
pub mod tts;
pub mod voice_dataset;
pub mod voice_prompt;
pub mod whisper;
pub mod window;
pub mod zoom_speaker;

pub use audio::{
    check_always_on_raw_near_field, check_always_on_wake_rms, compute_rms, dedup_overlap_prefix,
    effective_mic_vad_threshold, encode_pcm_16khz_to_wav, encode_pcm_16khz_to_wav_base64,
    encode_pcm_to_wav_16khz, evaluate_always_on_wake_gate,
    evaluate_always_on_wake_gate_with_stats, is_record_stt_noise, list_input_devices,
    passes_always_on_wake_gate, passes_always_on_wake_gate_with_stats, passes_silero_speech_gate,
    process_mic_pcm, process_mic_pcm_with_tracker, sanitize_pcm_in_place, sanitize_sample,
    transcribe_wav, transcribe_wav_with_context, transcribe_wav_with_progress,
    AlwaysOnWakeGateRejection, AudioRecorderHandle, CallSessionState, CallSessionTracker,
    DefaultSystemAudioCapturer, EchoDeduplicator, MicLevelTracker, RecordAudioChunker,
    RecoveryAction, SegmentDisposition, StreamRecoveryPolicy, SystemAudioCapturer,
    SystemAudioHandle, SystemAudioStatus, VadWakeSnapshot, DEV_RING_CAPACITY_SAMPLES,
};
pub use capture::{
    capture_fast_preview, capture_fast_preview_excluding, capture_screen_png,
    capture_screen_png_excluding, compute_dhash, compute_dhash_pixels, downsample_pixels_to_rgb,
    hamming_distance, list_visible_windows, mask_excluded_window_rects, select_best_window_index,
    CaptureProbe, CapturedFrame, DefaultScreenCapturer, ExcludedWindow, ScreenCapturer,
    WindowCaptureOutcome,
};

/// Returns the single process-wide ONNX Runtime [`ort::environment::Environment`].
///
/// `ort 2.0` enforces a strict single-environment-per-process invariant via a process-global
/// `OnceLock<Weak<EnvironmentInner>>`: calling `ort::init().build()` a second time fails with
/// `"only one environment is allowed per process"`, and dropping the last strong `Environment`
/// handle permanently poisons that `OnceLock` for future session loads (e.g. after idle eviction).
/// Keeping one strong handle in a `OnceLock` lets Smart Turn, Parakeet TDT, and any future ONNX
/// sessions coexist and reload cleanly across idle evictions.
pub(crate) fn shared_ort_environment() -> anyhow::Result<ort::environment::Environment> {
    use std::sync::OnceLock;
    static ORT_ENV: OnceLock<std::result::Result<ort::environment::Environment, String>> =
        OnceLock::new();
    match ORT_ENV.get_or_init(|| {
        let name = format!("{}-onnx", shared_types::brand::APP_SLUG);
        ort::init()
            .with_name(&name)
            .build()
            .map_err(|e| format!("failed to initialize shared ONNX Runtime environment: {e}"))
    }) {
        Ok(env) => Ok(env.clone()),
        Err(msg) => Err(anyhow::anyhow!("{msg}")),
    }
}

/// Returns `true` when the OS currently has Secure Event Input enabled (macOS password fields,
/// `SecurityAgent` prompts, 1Password unlock, `sudo` with Secure Keyboard Entry).
/// Cheap (<1 µs) in-process Carbon check on macOS; `false` on other platforms.
pub fn is_secure_event_input_enabled() -> bool {
    #[cfg(target_os = "macos")]
    {
        macos_ffi::macos_is_secure_input_enabled()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}
pub use diarization::{
    ensure_coreml_speaker_model, find_cached_coreml_speaker_model, HybridSpeakerEmbedder,
    VoiceprintStore,
};
pub use fast_action::{
    encode_jpeg_base64, execute_click_at, execute_scroll_at, is_ambiguous_match,
    is_bare_ui_control_candidate, is_risky_action_target, list_ax_interactive_elements,
    match_ax_elements, match_ocr_boxes, match_strict_ax_bare_command, ocr_boxes_from_image_bytes,
    parse_explicit_fast_action, parse_fast_action_command, parse_vlm_grounding_json,
    probe_strict_ax_bare_command, resolve_visual_target_local, AxUiElement, FastActionCommand,
    FastActionTier, LocalTargetResolution, MouseButtonKind, OcrTextBox, ResolvedVisualTarget,
    ScreenRect, StrictAxMatch, AUTO_EXECUTE_MIN_CONFIDENCE, AUTO_ROUTE_MIN_CONFIDENCE,
    SUGGEST_MIN_CONFIDENCE,
};
pub use ghost_cursor::{
    classify_control_risk, control_fingerprint, diff_ax_snapshots, is_app_allowed_by_settings,
    is_forbidden_ghost_app, is_forbidden_ghost_window, is_ghost_cursor_supported_platform,
    is_human_takeover_abort, resolve_ghost_cursor_binary, GhostCursorError, GhostCursorSidecar,
};
pub use ocr::{DefaultOcrEngine, OcrEngine};
pub use parakeet::{is_parakeet_model_id, PARAKEET_TDT_V2_MODEL_ID};
pub use process_tree::{
    detect_running_terminal_apps, format_terminal_cwd_context, inspect_terminal_process_cached,
    is_known_terminal_app, TerminalProcessInfo, KNOWN_TERMINAL_APPS,
};
pub use platform_window::{
    activate_app_by_pid, check_permissions, configure_anchor_window, configure_hud_window,
    copy_png_to_clipboard, copy_selected_text_transient_from_pid, copy_text_to_clipboard_native,
    copy_text_to_clipboard_transient_native, cursor_ax_position, focus_app_window_by_title,
    paste_into_focused_app, press_submit_key_in_app, register_hud_dock_icon_png,
    replace_tail_in_focused_app, request_permission, seconds_since_last_keyboard_or_scroll,
    seconds_since_last_user_input, show_anchor_window_without_focus, type_text_into_focused_app,
    verify_hud_stealth,
};
pub use silero_vad::{
    analyze_speech as analyze_silero_vad_speech, clear_silero_vad_cache, ensure_silero_vad_model,
    find_cached_silero_vad_model, has_human_speech as silero_has_human_speech,
    is_silero_vad_available, SileroVadAnalysis, DEFAULT_SILERO_SPEECH_THRESHOLD,
    SILERO_VAD_FRAME_SAMPLES,
};
pub use smart_turn::{
    clear_smart_turn_cache, ensure_smart_turn_model, find_cached_smart_turn_model,
    is_smart_turn_available, predict_smart_turn_eou, SMART_TURN_FILENAME,
};
pub use tts::{
    clean_text_for_speech, is_speaking as is_tts_speaking,
    is_speaking_or_recent as is_tts_speaking_or_recent, speak_chunk as speak_tts_chunk,
    speak_chunk_with_config as speak_tts_chunk_with_config,
    speak_markdown_reply as speak_tts_markdown_reply,
    speak_markdown_reply_with_config as speak_tts_markdown_reply_with_config, stop as stop_tts,
    SpeechStreamChunker, TtsSpeakConfig, DEFAULT_TTS_RATE,
};
pub use voice_dataset::{
    default_voice_dataset_dir, LearnedVocabEntry, NewVoiceClipInput, VoiceClipRecord,
    VoiceCorrectionExample, VoiceDatasetStore, VoiceLabelQuality, VoiceSyncStatus,
    VOICE_ENROLLMENT_APP_CATEGORY,
};
pub use voice_prompt::{
    build_whisper_initial_prompt, classify_app_category, extract_correction_new_terms,
    extract_rare_spoken_terms, extract_removed_misheard_terms, extract_screen_terms,
    extract_window_terms, is_noise_learned_term,
};
pub use whisper::{
    clear_whisper_cache, delete_whisper_model, download_whisper_model,
    evict_idle_whisper_engines, evict_unselected_stt_engines, is_dual_model_active,
    is_primary_whisper_model_cached,
    list_whisper_models, loaded_whisper_models, prewarm_primary_whisper_model,
    prewarm_streaming_whisper_model,
    prewarm_whisper_model, resolve_streaming_whisper_model_target, resolve_whisper_model_target,
    streaming_max_tokens_for_samples, transcribe_embedded_whisper_pcm,
    transcribe_embedded_whisper_pcm_configured, transcribe_embedded_whisper_pcm_detailed,
    transcribe_embedded_whisper_pcm_with_options, transcribe_embedded_whisper_pcm_with_prompt,
    DownloadProgress, WhisperStageTimings, WhisperTimedSegment, WhisperTranscribeOptions,
    WhisperTranscriptionResult, DEFAULT_WHISPER_MODEL_ID, SLOW_WHISPER_PASS_THRESHOLD_MS,
};
pub use window::{
    enrich_granular_context, extract_window_ax_text, inspect_clicked_element,
    inspect_computer_activity, inspect_focused_element_editable, inspect_focused_window_basic,
    inspect_focused_window_for_privacy, inspect_selected_text, inspect_text_at_position,
    invalidate_context_enricher_for, is_canvas_terminal_selection_surface, last_selection_gesture,
    matched_context_enricher_id, normalize_context_key_part, register_context_enricher,
    start_interaction_monitor, truncate_context_label, AxFocusedContext, ClickedElementInfo,
    ContextEnricher, DefaultWindowInspector, InteractionEvent, InteractionKind, SelectedTextInfo,
    SelectionGesture, WindowContext, WindowInspector,
};
pub use zoom_speaker::{
    classify_meeting_window, clean_speaker_name, crop_name_pill_rgb, detect_local_os_user_full_name,
    detect_meeting_highlight_tiles_strided, detect_zoom_green_speaker_tiles,
    extract_active_speaker_from_ax, extract_local_user_name_from_ax,
    extract_meeting_snapshot_from_ax, extract_speaker_from_visual_frame, is_generic_speaker_label,
    is_likely_conference_room_name, is_zoom_floating_window_title, is_zoom_meeting_window_title,
    probe_meeting_ui_snapshot, probe_zoom_active_speaker, select_meeting_windows,
    ActiveSpeakerSource, AxWindowTexts, DetectedActiveSpeaker, HighlightPalette, MeetingAppKind,
    MeetingSpeakerAutoLabeler, MeetingSpeakerTimeline, MeetingUiSnapshot, SpeakerLabelUpdate,
    TileRect, ZoomWindowInfo,
};
