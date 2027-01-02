#[cfg(feature = "dev-dylib")]
#[allow(unused_extern_crates)]
extern crate hud_dev_dylib;

pub mod adapters_ext;
pub mod always_on_voice;
pub mod anchor_pill;
pub mod attention;
mod background;
mod call_copilot;
mod commands;
pub mod dashcam;
mod dictation;
mod fast_action;
pub mod my_data;
pub mod owner_voice;
mod prompt_routing;
mod dev_preview;
pub mod settings_assistant;
mod settings_io;
#[cfg(test)]
mod ipc_contract_tests;
#[cfg(test)]
mod record_mode_e2e_tests;
#[cfg(test)]
mod security_and_runtime_tests;
#[cfg(test)]
mod tests;
pub mod tools;
mod transcript_sessions;
pub mod updater;
pub mod voice_flag;
pub mod voice_inspector;
mod window_state;
pub mod work_context;

pub use dashcam::dev_recorder;
pub use desktop_core::personal_lora;
pub use desktop_core::text_helpers::{
    format_flagged_excerpts, format_transcript_for_prompt, is_record_conversation_card,
    should_auto_trigger_call_copilot,
};
pub use hud_mcp_installer as mcp_installer;
pub use settings_io::migrate_settings_in_place;
pub use tools::{dictation_trace, live_dictation};

pub(crate) use background::*;
pub(crate) use call_copilot::*;
pub(crate) use commands::{
    spawn_dev_utterance_recording, spawn_dev_utterance_recording_with_meta,
};
pub(crate) use desktop_core::text_helpers::{
    active_ask_send_keyword, apply_ask_send_keyword_strip, classify_live_context_transition,
    combine_ask_amend_prompt, extract_correction_terms, extract_media_source_scope,
    format_ask_card_hint, format_ask_listening_message, format_focused_paste_payload,
    format_hotkey_label_for_platform, format_window_context_display,
    is_live_call_suppressing_auto_send, is_self_hud_window, is_stt_noise,
    normalize_base_segment_id,
    replace_excerpt_in_text, resolve_call_inspect_lens, resolve_preset,
    resolve_vad_call_session_id, resolve_voice_start_target,
    should_abort_mic_on_call_mode_start, should_trigger_ask_keyword_submit,
    should_use_record_qa_prompt, AskKeywordStripOutcome, CallInspectLensSpec,
    LiveContextTransition, MediaSourceScope, PttPressAction,
};
pub(crate) use dictation::*;
pub(crate) use prompt_routing::*;
pub(crate) use settings_io::*;

pub(crate) use crate::dashcam::dev_recorder::{
    clear_fifo_clips, compute_dev_recorder_stats, current_git_head_cached, dev_recorder_dir,
    effective_dev_recorder_enabled, generate_dev_utterance_id, inspect_dev_voice_bundle,
    read_recent_dev_events_since, record_dev_auto_next_event, record_dev_utterance,
    save_dev_flag_bundle, save_dev_signal_bundle, snapshot_recent_log_lines,
    summarize_dictation_trace_value, DevAutoNextEventInput, DevFlagInput, DevSignalInput,
    DevSubmitDecisionMeta, DevUtteranceInput, LogRingLayer, DEFAULT_FLAG_AUDIO_SECONDS,
    DEFAULT_SIGNAL_AUDIO_SECONDS, MAX_FLAG_AUDIO_SECONDS,
};

pub(crate) use crate::tools::dictation_trace::{
    compute_transcript_edit_diff, dictation_repros_dir, format_feedback_note, is_positive_feedback,
    sanitize_feedback_tags, save_drop_repro_bundle, save_record_repro_bundle, tail_repro_pcm,
    DictationReproSummary, DictationTraceRecord, DictationTraceRecorder, RecordReproInput,
    RecordReproTranscriptLine,
};
pub(crate) use crate::tools::live_dictation::{
    apply_tail_edit, compute_safe_tail_diff, is_ptt_noise, FinalAudioPlan, LiveDictationEngine,
    MAX_FINAL_BACKSPACES,
};
pub(crate) use adapters::{
    discover_live_sessions_with_registry, dispatch_submit_via_adapter, dispatch_to_adapter,
    format_agent_brief, format_agent_prompt, init_adapter_registry_verified, AgentBriefOptions,
};
pub(crate) use agent_bus::{
    complete_once, fire_webhook, load_or_create_mcp_token, serve_local_server, stream_completion,
    BusServerState, SecretStore, VisionMessage,
};
pub(crate) use anyhow::Result;
pub(crate) use chrono::{DateTime, Utc};
pub(crate) use context_engine::{
    is_coding_agent_input_window, refine_decision_with_ollama,
    retrieve_dashcam_context_with_options, route_context_local, window_context_key,
    window_display_label, ChangeDetector, ContextDecision, ContextOverride, ContextRouteInput,
    ContextStore, ContextWindowChoice, DevFlagRow, DevFrictionSignalRow, DevUtteranceRow,
    RecentWindowBuffer, RecentWindowEntry, SentContextRecord, SentContextTracker, ToolOverrides,
    ToolRouteState, TranscriptAttachment, TriggerEngine, VoiceHotkeyAction,
    DEFAULT_DEV_TELEMETRY_RETENTION_DAYS,
};
pub use call_core::{diarize_timed_turns, DiarizedTurn};
pub(crate) use call_core::SpeakerClusterer;
pub(crate) use dictation_core::SpeakerEmbedder;
pub(crate) use parking_lot::{Mutex, RwLock};
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub(crate) use perception::configure_hud_window;
#[cfg(target_os = "macos")]
pub(crate) use perception::ensure_coreml_speaker_model;
pub(crate) use perception::{
    activate_app_by_pid, build_whisper_initial_prompt, check_permissions,
    classify_app_category, clear_whisper_cache_bounded,
    dedup_overlap_prefix, delete_whisper_model as perception_delete_whisper_model,
    download_whisper_model as perception_download_whisper_model, encode_pcm_16khz_to_wav,
    enrich_granular_context, ensure_silero_vad_model,
    ensure_smart_turn_model, evict_idle_whisper_engines, evict_unselected_stt_engines,
    extract_correction_new_terms,
    extract_rare_spoken_terms,
    extract_screen_terms, extract_window_terms, focus_app_window_by_title, inspect_clicked_element,
    inspect_focused_element_editable, inspect_focused_window_basic,
    inspect_focused_window_for_privacy, inspect_selected_text, invalidate_context_enricher_for,
    is_dual_model_active, is_parakeet_model_id, is_primary_whisper_model_cached,
    is_record_stt_noise,
    is_smart_turn_available, list_input_devices as perception_list_input_devices,
    list_whisper_models as perception_list_whisper_models, matched_context_enricher_id,
    paste_into_focused_app, predict_smart_turn_eou, press_submit_key_in_app,
    prewarm_primary_whisper_model, prewarm_streaming_whisper_model, prewarm_whisper_model,
    replace_tail_in_focused_app, request_permission,
    resolve_streaming_whisper_model_target, resolve_whisper_model_target,
    seconds_since_last_user_input,
    start_interaction_monitor, transcribe_embedded_whisper_pcm_configured,
    transcribe_embedded_whisper_pcm_detailed, transcribe_embedded_whisper_pcm_with_options,
    transcribe_wav_with_context, transcribe_wav_with_progress, verify_hud_stealth,
    AudioRecorderHandle, CallSessionTracker, CapturedFrame, DefaultOcrEngine,
    DefaultScreenCapturer, DefaultSystemAudioCapturer, DefaultWindowInspector, DownloadProgress,
    EchoDeduplicator, HybridSpeakerEmbedder, InteractionKind, NewVoiceClipInput,
    SegmentDisposition, SystemAudioCapturer, SystemAudioHandle, VoiceDatasetStore,
    VoiceprintStore, WhisperTimedSegment, WhisperTranscribeOptions, DEFAULT_WHISPER_MODEL_ID,
};
pub(crate) use serde::{Deserialize, Serialize};
pub(crate) use serde_json::json;
pub(crate) use shared_types::{
    AgentTargetConfig, AgentTargetKind, AppSettings, AudioInputDeviceInfo, ContextSnapshot,
    DevFlagSummary, DevRecorderStats, DiscoveredSession, HudActionKind, HudCard, HudCardStatus,
    HudEvent, InputContextMode, PermissionStatus, SecretKeyStatus,
    StealthVerification, SttConfig,
    SttProviderKind, TranscriptSegment, TranscriptSource, TranscriptSpeaker,
    VoiceDataCollectionMode, VoiceDatasetStats, VoiceState, WhisperModelInfo,
};
pub(crate) use std::path::PathBuf;
pub(crate) use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
pub(crate) use std::sync::Arc;
pub(crate) use tauri::menu::{MenuBuilder, MenuItemBuilder};
pub(crate) use tauri::tray::TrayIconBuilder;
pub(crate) use tauri::{AppHandle, Emitter, Manager, State, WebviewWindow};
pub(crate) use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};
pub(crate) use tokio::sync::broadcast;

type RunningMcpServer = (u16, tauri::async_runtime::JoinHandle<()>);

pub(crate) type ReturnFocusTarget = (u32, Option<String>);

#[derive(Clone)]
pub struct AppState {
    pub settings: Arc<RwLock<AppSettings>>,
    pub store: Arc<ContextStore>,
    pub(crate) capture_single_flight: Arc<crate::prompt_routing::CaptureSingleFlight>,
    pub voice_dataset: Arc<VoiceDatasetStore>,
    pub user_profile: Arc<desktop_core::user_profile::UserProfileStore>,
    pub personal_lora: Arc<personal_lora::PersonalLoraManager>,
    pub cards: Arc<RwLock<Vec<HudCard>>>,
    pub attention_queue: Arc<RwLock<shared_types::AttentionQueueState>>,
    pub thread_watches: Arc<crate::attention::ThreadWatchManager>,
    pub work_context: Arc<crate::work_context::WorkContextRuntime>,
    pub secrets: SecretStore,
    pub audio: AudioRecorderHandle,
    pub sys_audio: SystemAudioHandle,
    pub call_mode_active: Arc<AtomicBool>,
    /// True when the user explicitly paused transcript recording (stops both system audio and
    /// call-mic transcription without pausing Dashcam visual capture or sealing the session).
    pub call_paused: Arc<AtomicBool>,
    /// Remembers whether `call_mic_active` was enabled before `call_paused` was toggled on so
    /// resuming transcript recording restores the user's mic preference automatically.
    pub call_mic_before_pause: Arc<AtomicBool>,
    pub dashcam_sys_audio_active: Arc<AtomicBool>,
    pub tool_sys_audio_lease_active: Arc<AtomicBool>,
    pub call_mic_active: Arc<AtomicBool>,
    /// True when `call_mic_active` was automatically armed for a detected live meeting (so we
    /// cleanly disarm it once the meeting ends without clobbering manual Record Mode sessions).
    pub meeting_auto_mic_active: Arc<AtomicBool>,
    /// True when the user explicitly muted their mic during the current detected meeting;
    /// cleared automatically once the meeting ends so future meetings still auto-capture "You".
    pub meeting_mic_user_muted: Arc<AtomicBool>,
    pub call_auto_answer: Arc<AtomicBool>,
    pub always_on_voice_muted: Arc<AtomicBool>,
    /// True when first-run onboarding deferred opening the CoreAudio mic stream until mic
    /// permission is granted or onboarding completes.
    pub mic_startup_deferred: Arc<AtomicBool>,
    call_mic_draining_until_epoch: Arc<AtomicU64>,
    call_session: Arc<Mutex<CallSessionTracker>>,
    call_echo_dedup: Arc<Mutex<EchoDeduplicator>>,
    call_embedder: Arc<HybridSpeakerEmbedder>,
    call_diarizer: Arc<Mutex<SpeakerClusterer>>,
    voiceprints: Arc<VoiceprintStore>,
    /// In-RAM cached owner voiceprint for the active speaker backend (zero disk I/O in hot voice loops).
    owner_voiceprint: Arc<RwLock<Option<dictation_core::SavedVoiceprint>>>,
    /// Temporary Always-On pause armed when Owner Voice Lock rejects live non-owner room speech,
    /// preventing the owner's reply 2s later from waking dictation. Cleared by fresh user input or `⌥Space`.
    pub room_conversation_cooldown:
        Arc<Mutex<Option<always_on_voice::RoomConversationCooldown>>>,
    /// Monotonic timestamp of the most recent full-threshold (`>= vp_threshold`) Owner Voice Lock
    /// verification, enabling bounded continuity hysteresis for quiet follow-up phrases.
    pub last_owner_verified_at: Arc<Mutex<Option<std::time::Instant>>>,
    /// True while Settings is capturing an enrollment / voice-test sample (pauses Always-On standby).
    pub owner_enroll_capture_active: Arc<AtomicBool>,
    app_boot_instant: std::time::Instant,
    pub last_call_ai_at: Arc<Mutex<Option<DateTime<Utc>>>>,
    pub call_words_since_ai: Arc<AtomicUsize>,
    call_final_inflight: Arc<AtomicUsize>,
    call_interim_abort: Arc<AtomicBool>,
    /// Active foreground dictation / Ask / Anchor Pill Whisper passes (RAII-guarded).
    /// Call/Dashcam interim & finalized transcription yield to foreground dictation so typing
    /// latency stays snappy even while live system-audio transcription is running.
    dictation_priority_count: Arc<AtomicUsize>,
    /// Monotonic `app_boot_instant` ms until which background call transcription continues
    /// yielding between consecutive live-dictation streaming passes (~1.5s burst grace).
    dictation_priority_grace_until_ms: Arc<AtomicU64>,
    dictation_priority_notify: Arc<tokio::sync::Notify>,
    last_finalized_sys_epoch: Arc<AtomicU64>,
    last_finalized_mic_epoch: Arc<AtomicU64>,
    pub events_tx: broadcast::Sender<HudEvent>,
    pub mcp_token: Arc<RwLock<String>>,
    pub mcp_token_path: PathBuf,
    mcp_server_task: Arc<Mutex<Option<RunningMcpServer>>>,
    mcp_clips_dir: Arc<RwLock<Option<String>>>,
    pub mcp_usage: Arc<RwLock<agent_bus::McpUsageStats>>,
    pub active_stream_task: Arc<Mutex<Option<tauri::async_runtime::JoinHandle<()>>>>,
    pub(crate) pending_ask_prewarm:
        Arc<Mutex<Option<crate::prompt_routing::PendingAskPrewarm>>>,
    pub(crate) pending_ask_prewarm_task:
        Arc<Mutex<Option<tauri::async_runtime::JoinHandle<()>>>>,
    pub call_inspect_task: Arc<Mutex<Option<tauri::async_runtime::JoinHandle<()>>>>,
    pub focused_window: Arc<RwLock<Option<shared_types::ActiveWindowInfo>>>,
    /// PrivacyGuard redaction reason for `focused_window` *before* its sensitive fields
    /// (title, URL, context_label) were scrubbed. Preserved so downstream privacy checks
    /// still know a cached scrubbed window is redacted (e.g., blocked URL / Incognito).
    pub focused_window_redaction: Arc<RwLock<Option<String>>>,
    /// Last focused video/podcast/media/meeting source so switching browser tabs to a different
    /// video automatically starts a fresh speaker scope without splitting when clicking HUD/IDE.
    pub active_media_scope: Arc<RwLock<Option<MediaSourceScope>>>,
    pub recent_windows: Arc<Mutex<RecentWindowBuffer>>,
    /// Low-frequency (~1.5s) computer-wide snapshot (all displays' visible windows, external
    /// mic/audio apps, camera status). Read in nanoseconds on the voice/dictation path.
    pub computer_activity: Arc<RwLock<shared_types::ComputerActivitySnapshot>>,
    pub sent_context_tracker: Arc<Mutex<SentContextTracker>>,
    pub hud_focused: Arc<AtomicBool>,
    pub prompt_bar_focused: Arc<AtomicBool>,
    /// External `(pid, optional window_title)` captured right before focusing the HUD so
    /// pressing `Esc` or the Focus HUD hotkey again returns keyboard focus to the previous app.
    pub pre_hud_focus_target: Arc<Mutex<Option<ReturnFocusTarget>>>,
    pub last_system_speech_at: Arc<Mutex<Option<DateTime<Utc>>>>,
    pub tool_overrides: Arc<RwLock<ToolOverrides>>,
    pub tool_registry: Arc<hud_sdk::ToolRegistry>,
    pub adapter_registry: Arc<hud_sdk::AdapterRegistry>,
    pub tool_tokens: Arc<hud_sdk::ToolTokenStore>,
    pub transcription_leases: Arc<hud_sdk::TranscriptionLeaseManager>,
    pub tool_supervisor: Arc<crate::tools::extensibility::ToolProcessSupervisor>,
    live_dictation: Arc<Mutex<Option<LiveDictationSession>>>,
    ask_keyword_listener: Arc<Mutex<Option<AskKeywordListenerSession>>>,
    anchor_pill_dictation: Arc<Mutex<Option<AnchorPillDictationSession>>>,
    prompt_bar_dictation: Arc<Mutex<Option<PromptBarDictationSession>>>,
    last_prompt_bar_session_gen: Arc<AtomicU64>,
    recent_dictation_repros: Arc<Mutex<Vec<RecentDictationRepro>>>,
    pub(crate) dictation_friction:
        Arc<Mutex<hud_devtools::friction_detector::DictationFrictionTracker>>,
    recent_record_segment_audio: Arc<Mutex<std::collections::VecDeque<RecentRecordSegmentAudio>>>,
    ptt_pressed_at: Arc<Mutex<Option<std::time::Instant>>>,
    ptt_toggle_active: Arc<AtomicBool>,
    ptt_start_in_flight: Arc<AtomicBool>,
    ptt_release_pending: Arc<AtomicBool>,
    mode_lock: Arc<tokio::sync::Mutex<()>>,
    voice_session_gen: Arc<AtomicU64>,
    /// Generation currently being drained by `spawn_stop_voice_and_route`, or
    /// `VOICE_STOPPING_GEN_IDLE` (`u64::MAX`) when no stop is in flight.
    voice_stopping_gen: Arc<AtomicU64>,
    /// Active outbound submit/send operations (Enter / Cmd+Enter keystroke injection, Orca
    /// targeted pane submit, or agent adapter dispatch) guarded via `enter_outbound_send()`.
    outbound_send_in_flight: Arc<AtomicUsize>,
    watcher_notify: Arc<tokio::sync::Notify>,
    whisper_preload_task: Arc<Mutex<Option<tauri::async_runtime::JoinHandle<()>>>>,
    activity_log_tx: std::sync::mpsc::Sender<(HudCard, Option<shared_types::ActiveWindowInfo>)>,
    app_handle: Arc<Mutex<Option<AppHandle>>>,
    armed_ask_send_shortcut: Arc<Mutex<Option<Shortcut>>>,
    armed_cancel_auto_send_shortcut: Arc<Mutex<Option<Shortcut>>>,
    pub anchor_pill: Arc<Mutex<crate::anchor_pill::AnchorPillRuntime>>,
    pub updater: Arc<crate::updater::UpdaterRuntime>,
    pub voice_flag: Arc<Mutex<Option<crate::voice_flag::ActiveVoiceFlagSession>>>,
    tts_active_card_id: Arc<Mutex<Option<String>>>,
    tts_watch_gen: Arc<AtomicU64>,
    pub(crate) instance_lock: Arc<Mutex<Option<std::fs::File>>>,
    pub(crate) shutdown_started: Arc<AtomicBool>,
}

pub(crate) const VOICE_STOPPING_GEN_IDLE: u64 = u64::MAX;

/// RAII guard that keeps `AppState.outbound_send_in_flight > 0` while an external Enter submit,
/// Orca targeted pane submit, or agent adapter dispatch is executing.
pub(crate) struct OutboundSendGuard(Arc<AtomicUsize>);

impl Drop for OutboundSendGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl AppState {
    pub(crate) fn enter_outbound_send(&self) -> OutboundSendGuard {
        self.outbound_send_in_flight.fetch_add(1, Ordering::AcqRel);
        OutboundSendGuard(self.outbound_send_in_flight.clone())
    }
    pub(crate) fn is_voice_stopping(&self) -> bool {
        self.voice_stopping_gen.load(Ordering::SeqCst) != VOICE_STOPPING_GEN_IDLE
    }

    pub(crate) fn is_voice_stopping_for_gen(&self, session_gen: u64) -> bool {
        self.voice_stopping_gen.load(Ordering::SeqCst) == session_gen
    }

    pub(crate) fn is_current_voice_session_stopping(&self) -> bool {
        let cur_gen = self.voice_session_gen.load(Ordering::SeqCst);
        self.voice_stopping_gen.load(Ordering::SeqCst) == cur_gen
    }

    pub(crate) fn is_any_system_audio_session_active(&self) -> bool {
        let paused = self.call_paused.load(Ordering::Relaxed);
        (!paused
            && (self.call_mode_active.load(Ordering::Relaxed)
                || self.dashcam_sys_audio_active.load(Ordering::Relaxed)))
            || self.tool_sys_audio_lease_active.load(Ordering::Relaxed)
    }

    /// Non-blocking snapshot of active foreground user interactions:
    /// - `"dictation"` — actively speaking / recording / streaming dictation passes
    /// - `"pending_send"` — utterance finished and waiting to send (Smart Auto-Submit / Auto-Send
    ///   countdown ring ticking, Ask prompt bar focused / send shortcut armed / keyword listener
    ///   armed, or push-to-talk start/release transition in flight)
    /// - `"sending"` — outbound Enter / Orca submit / adapter dispatch actively mid-send
    /// - `"voice_stop"` — draining stop-voice & route pass
    /// - `"ask_stream"` — streaming an Ask HUD answer
    /// - `"voice_flag"` / `"voice_enroll"` / `"tts"` — voice flag, enrollment, or TTS playback
    ///
    /// Exposed on localhost `GET /health` so `scripts/dev-watch.mjs` defers binary hot-swaps until
    /// the user finishes speaking AND any pending/in-flight send completes.
    pub(crate) fn foreground_busy_reasons(&self) -> Vec<String> {
        let mut reasons = Vec::new();
        let dictation_active = self.is_dictation_priority_active()
            || self.live_dictation.try_lock().is_none_or(|g| g.is_some())
            || self
                .prompt_bar_dictation
                .try_lock()
                .is_none_or(|g| g.is_some())
            || self
                .anchor_pill_dictation
                .try_lock()
                .is_none_or(|g| g.is_some());
        if dictation_active {
            reasons.push("dictation".to_string());
        }
        let countdown_active = self.cards.try_read().is_none_or(|cards| {
            cards.iter().any(|c| {
                c.metadata
                    .get("autoSendCountdown")
                    .is_some_and(|v| !v.is_null())
            })
        });
        let pending_send = countdown_active
            || self
                .ask_keyword_listener
                .try_lock()
                .is_none_or(|g| g.is_some())
            || self
                .armed_ask_send_shortcut
                .try_lock()
                .is_none_or(|g| g.is_some())
            || self
                .armed_cancel_auto_send_shortcut
                .try_lock()
                .is_none_or(|g| g.is_some())
            || self.prompt_bar_focused.load(Ordering::Relaxed)
            || self.ptt_start_in_flight.load(Ordering::SeqCst)
            || self.ptt_release_pending.load(Ordering::SeqCst)
            || self.ptt_toggle_active.load(Ordering::Relaxed);
        if pending_send {
            reasons.push("pending_send".to_string());
        }
        if self.outbound_send_in_flight.load(Ordering::Acquire) > 0 {
            reasons.push("sending".to_string());
        }
        if self.is_voice_stopping() {
            reasons.push("voice_stop".to_string());
        }
        if self.voice_flag.try_lock().is_none_or(|g| g.is_some()) {
            reasons.push("voice_flag".to_string());
        }
        if self.owner_enroll_capture_active.load(Ordering::Relaxed) {
            reasons.push("voice_enroll".to_string());
        }
        if self
            .active_stream_task
            .try_lock()
            .is_none_or(|g| g.as_ref().is_some_and(|h| !h.inner().is_finished()))
        {
            reasons.push("ask_stream".to_string());
        }
        if self
            .tts_active_card_id
            .try_lock()
            .is_none_or(|g| g.is_some())
        {
            reasons.push("tts".to_string());
        }
        reasons
    }

    /// Returns true when an owner voiceprint is cached in RAM for the currently active speaker backend.
    pub(crate) fn has_active_owner_voiceprint(&self) -> bool {
        let active_backend = self.call_embedder.backend_id();
        self.owner_voiceprint
            .read()
            .as_ref()
            .is_some_and(|vp| vp.backend_id == active_backend && !vp.embedding.is_empty())
    }

    pub(crate) fn record_owner_verified_now(&self) {
        *self.last_owner_verified_at.lock() = Some(std::time::Instant::now());
    }

    pub(crate) fn clear_owner_verified(&self) {
        *self.last_owner_verified_at.lock() = None;
    }

    pub(crate) fn secs_since_owner_verified(&self) -> Option<f64> {
        self.last_owner_verified_at
            .lock()
            .map(|t| t.elapsed().as_secs_f64())
    }

    pub(crate) fn monotonic_ms(&self) -> u64 {
        self.app_boot_instant.elapsed().as_millis() as u64
    }

    /// Immediately stops any in-flight or queued local TTS playback and notifies the HUD UI.
    pub(crate) fn stop_tts_playback(&self) {
        self.tts_watch_gen.fetch_add(1, Ordering::SeqCst);
        perception::stop_tts();
        if self.tts_active_card_id.lock().take().is_some() {
            let _ = self.events_tx.send(HudEvent::TtsSpeakingChanged {
                speaking: false,
                card_id: None,
            });
        }
    }

    /// Builds the TTS config using the user's OpenAI key for streaming neural voice (`gpt-4o-mini-tts`)
    /// when configured, falling back automatically to native macOS `AVSpeechSynthesizer`.
    pub(crate) fn tts_speak_config(&self) -> perception::TtsSpeakConfig {
        perception::TtsSpeakConfig::with_openai_key(self.secrets.get_key("openai"))
    }

    /// Records the card currently being spoken aloud and watches for natural completion to clear UI state.
    pub(crate) fn notify_tts_started(&self, card_id: Option<String>) {
        *self.tts_active_card_id.lock() = card_id.clone();
        let _ = self.events_tx.send(HudEvent::TtsSpeakingChanged {
            speaking: true,
            card_id,
        });
        let my_gen = self.tts_watch_gen.fetch_add(1, Ordering::SeqCst) + 1;
        let state = self.clone();
        tauri::async_runtime::spawn(async move {
            let started_at = std::time::Instant::now();
            // Brief grace window so AVSpeechSynthesizer starts dequeuing on its serial queue.
            tokio::time::sleep(std::time::Duration::from_millis(160)).await;
            loop {
                if state.tts_watch_gen.load(Ordering::SeqCst) != my_gen {
                    return;
                }
                if !perception::is_tts_speaking()
                    || started_at.elapsed() > std::time::Duration::from_secs(120)
                {
                    if state.tts_watch_gen.load(Ordering::SeqCst) == my_gen {
                        *state.tts_active_card_id.lock() = None;
                        let _ = state.events_tx.send(HudEvent::TtsSpeakingChanged {
                            speaking: false,
                            card_id: None,
                        });
                    }
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(120)).await;
            }
        });
    }

    /// Immediately claims the Metal GPU & Whisper priority floor for a starting foreground
    /// dictation burst (aborting any in-flight background Call interim pass right away so
    /// Pass 1 of live dictation never waits behind a call caption).
    pub(crate) fn claim_dictation_priority_burst(&self) {
        const BURST_GRACE_MS: u64 = 1_500;
        let until_ms = self.monotonic_ms().saturating_add(BURST_GRACE_MS);
        self.dictation_priority_grace_until_ms
            .fetch_max(until_ms, Ordering::SeqCst);
        self.call_interim_abort.store(true, Ordering::SeqCst);
    }

    /// Acquires an RAII foreground dictation priority guard around a Whisper inference pass.
    ///
    /// When `extend_grace_on_drop` is `true` (streaming / pause-polish passes), dropping the
    /// guard extends the short inter-pass grace window so background call transcription does
    /// not jump in between Pass 1 and Pass 2. When `false` (final stop pass / one-shot voice
    /// note), dropping clears the grace window immediately so queued call turns resume in <1ms.
    pub(crate) fn enter_dictation_priority(
        &self,
        extend_grace_on_drop: bool,
    ) -> DictationPriorityGuard {
        DictationPriorityGuard::enter(self, extend_grace_on_drop)
    }

    /// Releases any active inter-pass grace window immediately (e.g. when dictation is
    /// canceled or finishes by reusing text without a final Whisper pass) and wakes
    /// deferred background call transcription.
    pub(crate) fn release_dictation_priority_grace(&self) {
        self.dictation_priority_grace_until_ms
            .store(0, Ordering::SeqCst);
        if self.dictation_priority_count.load(Ordering::SeqCst) == 0
            && self.call_final_inflight.load(Ordering::SeqCst) == 0
        {
            self.call_interim_abort.store(false, Ordering::SeqCst);
        }
        self.dictation_priority_notify.notify_waiters();
    }

    /// Returns `true` while foreground dictation holds Whisper/Metal priority (either an
    /// active pass or within the short inter-pass burst grace window).
    pub(crate) fn is_dictation_priority_active(&self) -> bool {
        if self.dictation_priority_count.load(Ordering::SeqCst) > 0 {
            return true;
        }
        let until_ms = self
            .dictation_priority_grace_until_ms
            .load(Ordering::SeqCst);
        until_ms > 0 && self.monotonic_ms() < until_ms
    }

    /// Waits for active foreground dictation to yield Whisper/Metal, bounded by `max_wait`
    /// so long dictation monologues never drop or indefinitely starve call transcription.
    pub(crate) async fn wait_for_dictation_priority_yield(&self, max_wait: std::time::Duration) {
        if !self.is_dictation_priority_active() {
            return;
        }
        let deadline = std::time::Instant::now() + max_wait;
        loop {
            // Register notification BEFORE re-checking state (zero missed wakeups).
            let notified = self.dictation_priority_notify.notified();
            let active_count = self.dictation_priority_count.load(Ordering::SeqCst);
            let now_ms = self.monotonic_ms();
            let grace_until_ms = self
                .dictation_priority_grace_until_ms
                .load(Ordering::SeqCst);
            if active_count == 0 && now_ms >= grace_until_ms {
                return;
            }
            let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
                return;
            };
            if remaining.is_zero() {
                return;
            }
            let slice = if active_count > 0 {
                remaining.min(std::time::Duration::from_millis(200))
            } else {
                let grace_rem = std::time::Duration::from_millis(
                    grace_until_ms.saturating_sub(now_ms).saturating_add(5),
                );
                remaining.min(grace_rem)
            };
            let _ = tokio::time::timeout(slice, notified).await;
        }
    }

    fn upsert_card(&self, card: HudCard) -> HudCard {
        {
            let mut guard = self.cards.write();
            if let Some(existing) = guard.iter_mut().find(|c| c.id == card.id) {
                *existing = card.clone();
            } else {
                guard.insert(0, card.clone());
                if guard.len() > shared_types::MAX_HUD_CARDS {
                    guard.truncate(shared_types::MAX_HUD_CARDS);
                }
            }
        }
        let _ = self
            .events_tx
            .send(HudEvent::CardUpserted(Box::new(card.clone())));
        card
    }

    /// Actively logs a non-redacted granular context switch to `activity-log.jsonl` for full
    /// workflow trajectory capture. Only inserts a visible card into the HUD Activity Log when
    /// `show_in_ui` is true (controlled by `settings.show_context_switches_in_activity_log`, off
    /// by default so clicks don't clutter or evict recent dictations).
    fn record_context_switch_card(
        &self,
        win: &shared_types::ActiveWindowInfo,
        trigger: &str,
        clicked_label: Option<&str>,
        prev_display: Option<&str>,
        show_in_ui: bool,
    ) -> Option<HudCard> {
        let display = format_window_context_display(win);
        if display.trim().is_empty() || display == "App" {
            return None;
        }
        let target_key = win.context_key.as_deref();
        let subtitle = match (trigger, clicked_label) {
            ("auto_next", Some(lbl)) if !lbl.is_empty() => Some(format!("Auto-next · {lbl}")),
            ("auto_next", _) => Some("Auto-next".to_string()),
            ("attention_jump", Some(lbl)) if !lbl.is_empty() => {
                Some(format!("Attention jump · {lbl}"))
            }
            ("attention_jump", _) => Some("Attention jump".to_string()),
            ("click", Some(lbl)) => Some(format!("Clicked \"{lbl}\"")),
            ("click", None) => Some("Clicked".to_string()),
            ("shortcut", _) => Some("Keyboard switch".to_string()),
            ("app_switch", _) => match prev_display {
                Some(prev) if !prev.is_empty() && prev != display => Some(format!("From {prev}")),
                _ => Some("Switched app".to_string()),
            },
            _ => match prev_display {
                Some(prev) if !prev.is_empty() && prev != display => Some(format!("From {prev}")),
                _ => Some("Context changed".to_string()),
            },
        };

        let mut meta = build_card_context_metadata(win, None, None, None);
        if let Some(obj) = meta.as_object_mut() {
            obj.insert("triggerAction".to_string(), json!(trigger));
            if let Some(lbl) = clicked_label {
                obj.insert("clickedElement".to_string(), json!(lbl));
            }
            if let Some(prev) = prev_display {
                if !prev.is_empty() && prev != display {
                    obj.insert("previousContext".to_string(), json!(prev));
                }
            }
        }

        let mut card = HudCard::new(
            "Context Switch",
            subtitle,
            format!("Switched to {display}"),
            "context-switch",
            HudCardStatus::Done,
        );
        card.metadata = meta;

        if show_in_ui {
            {
                let mut guard = self.cards.write();
                // Skip logging duplicate adjacent context-switch entries for the exact same context.
                let top_non_streaming = guard
                    .iter()
                    .find(|c| !(c.source == "live-dictation" && c.status == HudCardStatus::Streaming));
                if let Some(top) = top_non_streaming {
                    if top.source == "context-switch"
                        && top.metadata.get("contextKey").and_then(|v| v.as_str()) == target_key
                        && top.markdown == card.markdown
                    {
                        return None;
                    }
                }
                let pin_below_live = guard
                    .first()
                    .map(|c| {
                        c.source == "live-dictation"
                            && c.status == HudCardStatus::Streaming
                            && c.metadata.get("contextKey").and_then(|v| v.as_str()) == target_key
                    })
                    .unwrap_or(false);
                if pin_below_live {
                    guard.insert(1, card.clone());
                } else {
                    guard.insert(0, card.clone());
                }
                if guard.len() > shared_types::MAX_HUD_CARDS {
                    guard.truncate(shared_types::MAX_HUD_CARDS);
                }
            }

            let _ = self
                .events_tx
                .send(HudEvent::CardUpserted(Box::new(card.clone())));
        }

        // Always persist to `activity-log.jsonl` so the full click/window trajectory is preserved.
        let _ = self
            .activity_log_tx
            .send((card.clone(), Some(win.clone())));
        Some(card)
    }

    fn append_card_delta(&self, card_id: &str, delta: &str) {
        {
            let mut guard = self.cards.write();
            if let Some(card) = guard.iter_mut().find(|c| c.id == card_id) {
                card.markdown.push_str(delta);
                card.updated_at = Utc::now();
            }
        }
        let _ = self.events_tx.send(HudEvent::CardTokenDelta {
            card_id: card_id.to_string(),
            delta: delta.to_string(),
        });
    }

    fn finish_card(&self, card_id: &str, status: HudCardStatus, final_markdown: Option<String>) {
        self.finish_card_with_details(card_id, status, final_markdown, None, None, false);
    }

    fn finish_card_if_streaming(
        &self,
        card_id: &str,
        status: HudCardStatus,
        final_markdown: Option<String>,
    ) {
        self.finish_card_with_details(card_id, status, final_markdown, None, None, true);
    }

    fn finish_card_with_details(
        &self,
        card_id: &str,
        status: HudCardStatus,
        final_markdown: Option<String>,
        subtitle: Option<String>,
        metadata: Option<serde_json::Value>,
        only_if_streaming: bool,
    ) {
        let updated = {
            let mut guard = self.cards.write();
            if let Some(card) = guard.iter_mut().find(|c| c.id == card_id) {
                if only_if_streaming && card.status != HudCardStatus::Streaming {
                    return;
                }
                card.status = status;
                if let Some(sub) = subtitle {
                    card.subtitle = Some(sub);
                }
                if let Some(meta) = metadata {
                    card.metadata = meta;
                }
                if let Some(md) = final_markdown {
                    card.markdown = md;
                }
                card.updated_at = Utc::now();
                Some(card.clone())
            } else {
                None
            }
        };
        if let Some(card) = updated {
            if matches!(card.status, HudCardStatus::Done | HudCardStatus::Info)
                && !card.markdown.trim().is_empty()
            {
                let cached_win = self.focused_window.read().clone();
                crate::work_context::record_user_prompt_activity(self, &card, cached_win.as_ref());
                let _ = self.activity_log_tx.send((card.clone(), cached_win));
            }
            let _ = self.events_tx.send(HudEvent::CardUpserted(Box::new(card)));
        }
    }

    fn set_card_metadata(&self, card_id: &str, metadata: serde_json::Value) {
        let updated = {
            let mut guard = self.cards.write();
            if let Some(card) = guard.iter_mut().find(|c| c.id == card_id) {
                card.metadata = metadata;
                card.updated_at = Utc::now();
                Some(card.clone())
            } else {
                None
            }
        };
        if let Some(card) = updated {
            let _ = self.events_tx.send(HudEvent::CardUpserted(Box::new(card)));
        }
    }

    pub(crate) fn set_card_subtitle(&self, card_id: &str, subtitle: impl Into<String>) {
        let sub = subtitle.into();
        let updated = {
            let mut guard = self.cards.write();
            if let Some(card) = guard.iter_mut().find(|c| c.id == card_id) {
                card.subtitle = Some(sub);
                card.updated_at = Utc::now();
                Some(card.clone())
            } else {
                None
            }
        };
        if let Some(card) = updated {
            let _ = self.events_tx.send(HudEvent::CardUpserted(Box::new(card)));
        }
    }

    fn merge_card_metadata_fields(&self, card_id: &str, patch: serde_json::Value) {
        let Some(patch_obj) = patch.as_object() else {
            return;
        };
        let updated = {
            let mut guard = self.cards.write();
            if let Some(card) = guard.iter_mut().find(|c| c.id == card_id) {
                if !card.metadata.is_object() {
                    card.metadata = json!({});
                }
                if let Some(obj) = card.metadata.as_object_mut() {
                    for (k, v) in patch_obj {
                        obj.insert(k.clone(), v.clone());
                    }
                }
                card.updated_at = Utc::now();
                Some(card.clone())
            } else {
                None
            }
        };
        if let Some(card) = updated {
            let _ = self.events_tx.send(HudEvent::CardUpserted(Box::new(card)));
        }
    }

    fn dismiss_card(&self, card_id: &str) -> bool {
        let removed = {
            let mut guard = self.cards.write();
            let before = guard.len();
            guard.retain(|c| c.id != card_id);
            guard.len() < before
        };
        if removed {
            let _ = self.events_tx.send(HudEvent::CardDismissed {
                card_id: card_id.to_string(),
            });
        }
        removed
    }

    /// Marks any streaming feed cards (excluding `call-inspect:*` Deep-Dive Reader cards,
    /// `screenshot:*` capture cards, and any currently-active live dictation card) as `Done` so
    /// aborting/cancelling an LLM stream never leaves a stuck spinner or permanently disables
    /// Call Copilot actions.
    fn finish_streaming_feed_cards(&self) {
        let live_card_id = self
            .live_dictation
            .lock()
            .as_ref()
            .map(|s| s.card_id.lock().clone());
        let stale_ids: Vec<String> = self
            .cards
            .read()
            .iter()
            .filter(|c| {
                c.status == HudCardStatus::Streaming
                    && !c.source.starts_with("call-inspect:")
                    && !c.source.starts_with("screenshot:")
                    && live_card_id.as_deref() != Some(c.id.as_str())
            })
            .map(|c| c.id.clone())
            .collect();
        for cid in stale_ids {
            self.finish_card_if_streaming(&cid, HudCardStatus::Done, None);
        }
    }

    fn cancel_call_inspect_internal(&self) {
        if let Some(handle) = self.call_inspect_task.lock().take() {
            handle.abort();
        }
        let streaming_ids: Vec<String> = self
            .cards
            .read()
            .iter()
            .filter(|c| c.source.starts_with("call-inspect:") && c.status == HudCardStatus::Streaming)
            .map(|c| c.id.clone())
            .collect();
        for cid in streaming_ids {
            self.finish_card_if_streaming(&cid, HudCardStatus::Done, None);
        }
    }
}

pub(crate) struct DictationPriorityGuard {
    count: Arc<AtomicUsize>,
    grace_until_ms: Arc<AtomicU64>,
    call_final_inflight: Arc<AtomicUsize>,
    call_interim_abort: Arc<AtomicBool>,
    notify: Arc<tokio::sync::Notify>,
    boot_instant: std::time::Instant,
    extend_grace_on_drop: bool,
}

impl DictationPriorityGuard {
    const INTER_PASS_GRACE_MS: u64 = 1_500;

    pub(crate) fn enter(state: &AppState, extend_grace_on_drop: bool) -> Self {
        Self::enter_raw(
            state.dictation_priority_count.clone(),
            state.dictation_priority_grace_until_ms.clone(),
            state.call_final_inflight.clone(),
            state.call_interim_abort.clone(),
            state.dictation_priority_notify.clone(),
            state.app_boot_instant,
            extend_grace_on_drop,
        )
    }

    pub(crate) fn enter_raw(
        count: Arc<AtomicUsize>,
        grace_until_ms: Arc<AtomicU64>,
        call_final_inflight: Arc<AtomicUsize>,
        call_interim_abort: Arc<AtomicBool>,
        notify: Arc<tokio::sync::Notify>,
        boot_instant: std::time::Instant,
        extend_grace_on_drop: bool,
    ) -> Self {
        count.fetch_add(1, Ordering::SeqCst);
        call_interim_abort.store(true, Ordering::SeqCst);
        Self {
            count,
            grace_until_ms,
            call_final_inflight,
            call_interim_abort,
            notify,
            boot_instant,
            extend_grace_on_drop,
        }
    }
}

impl Drop for DictationPriorityGuard {
    fn drop(&mut self) {
        if self.extend_grace_on_drop {
            let until_ms = (self.boot_instant.elapsed().as_millis() as u64)
                .saturating_add(Self::INTER_PASS_GRACE_MS);
            self.grace_until_ms.fetch_max(until_ms, Ordering::SeqCst);
        } else {
            self.grace_until_ms.store(0, Ordering::SeqCst);
        }
        let prev = self.count.fetch_sub(1, Ordering::SeqCst);
        if prev <= 1 {
            if !self.extend_grace_on_drop && self.call_final_inflight.load(Ordering::SeqCst) == 0 {
                self.call_interim_abort.store(false, Ordering::SeqCst);
            }
            self.notify.notify_waiters();
        }
    }
}

const DEFAULT_TERMINAL_LOG_FILTER: &str = "warn,whisper_rs::ggml_logging_hook=error";
const DEFAULT_RING_LOG_FILTER: &str =
    "info,whisper_rs=warn,whisper_rs::ggml_logging_hook=error,ort=warn,hyper=warn,h2=warn,reqwest=warn,rustls=warn";

/// Resolves `(terminal_filter, ring_filter)` specs for `tracing_subscriber`.
///
/// By default, terminal stdout (`pnpm dev`) stays quiet at `warn` while the in-RAM `LogRingLayer`
/// (snapshotted into Dev Flight Recorder flags/crashes and live MCP `get_recent_runtime_logs`)
/// retains high-signal `info`+ state transitions. Setting `RUST_LOG` overrides both; setting
/// `BUGLE_LOG_RING` overrides the ring independently.
pub(crate) fn resolve_tracing_filter_specs(
    rust_log: Option<&str>,
    ring_log: Option<&str>,
) -> (String, String) {
    let rust_log = rust_log.map(str::trim).filter(|s| !s.is_empty());
    let ring_log = ring_log.map(str::trim).filter(|s| !s.is_empty());
    let terminal = rust_log
        .unwrap_or(DEFAULT_TERMINAL_LOG_FILTER)
        .to_string();
    let ring = ring_log
        .or(rust_log)
        .unwrap_or(DEFAULT_RING_LOG_FILTER)
        .to_string();
    (terminal, ring)
}

/// Marks a local Bugle data/cache directory with `.metadata_never_index` on macOS so Spotlight
/// (`mds_stores`) does not wake up indexing high-churn Dashcam SQLite WAL, JPEGs, or WAV clips.
#[cfg(target_os = "macos")]
pub(crate) fn ensure_spotlight_excluded(dir: &std::path::Path) {
    if std::fs::create_dir_all(dir).is_ok() {
        let marker = dir.join(".metadata_never_index");
        if !marker.exists() {
            let _ = std::fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&marker);
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let reattached_debug_sandbox = settings_io::apply_debug_sandbox_home_if_active();

    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::util::SubscriberInitExt;
    use tracing_subscriber::Layer;

    let (terminal_spec, ring_spec) = resolve_tracing_filter_specs(
        std::env::var("RUST_LOG").ok().as_deref(),
        std::env::var("BUGLE_LOG_RING").ok().as_deref(),
    );
    let terminal_filter = tracing_subscriber::EnvFilter::try_new(&terminal_spec)
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(DEFAULT_TERMINAL_LOG_FILTER));
    let ring_filter = tracing_subscriber::EnvFilter::try_new(&ring_spec)
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(DEFAULT_RING_LOG_FILTER));

    let _ = tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .compact()
                .with_filter(terminal_filter),
        )
        .with(LogRingLayer.with_filter(ring_filter))
        .try_init();

    // Install synchronous Rust panic hook immediately so any panic persists a redacted crash
    // bundle (`manifest.json`, `backtrace.txt`, `logs.txt`, `github-issue.md`) under
    // `dev-recorder/crashes/` before process abort.
    hud_devtools::crash_recorder::install_rust_panic_hook(env!("CARGO_PKG_VERSION"));

    if let Some(sandbox_dir) = reattached_debug_sandbox {
        tracing::info!(
            sandbox = %sandbox_dir.display(),
            "re-attached Bugle Debug.app to active cold-onboarding sandbox HOME"
        );
    }

    // One-time migration of legacy config/data/cache directories if brand.json slug changed.
    shared_types::brand::migrate_legacy_app_dirs();

    // Enforce a single desktop instance per data directory (prevents duplicate dev/release
    // launches from fighting over global hotkeys, mic capture, SQLite, and MCP ports while
    // keeping cold-onboarding sandboxes isolated via their own HOME).
    let instance_lock_file = match settings_io::try_acquire_instance_lock_at(
        &settings_io::instance_lock_path(),
        std::time::Duration::from_millis(1500),
    ) {
        settings_io::InstanceLockOutcome::Acquired(file) => Some(file),
        settings_io::InstanceLockOutcome::AlreadyRunning { existing_pid } => {
            tracing::warn!(
                existing_pid = ?existing_pid,
                "another {} instance is already running for this data directory; exiting duplicate launch",
                shared_types::brand::APP_NAME
            );
            return;
        }
        settings_io::InstanceLockOutcome::IoError(err) => {
            tracing::warn!(%err, "failed to acquire single-instance lock; continuing startup");
            None
        }
    };

    let secrets = SecretStore;
    let settings = load_settings(&secrets);
    let adapter_registry = init_adapter_registry_verified(
        crate::adapters_ext::default_adapters_dir(),
        &settings.enabled_adapters,
        &settings.disabled_adapters,
        &settings.approved_adapter_hashes,
    );
    // Register pluggable app context enrichers (built-in Orca + extensible AdapterRegistry).
    adapters::register_adapter_enrichers(adapter_registry.clone());
    let (mcp_token, mcp_token_path) = match load_or_create_mcp_token() {
        Ok(pair) => pair,
        Err(err) => {
            tracing::error!(%err, "failed to load/create persisted MCP token; using ephemeral token");
            (
                format!(
                    "{}{}",
                    uuid::Uuid::new_v4().simple(),
                    uuid::Uuid::new_v4().simple()
                ),
                PathBuf::new(),
            )
        }
    };
    let (events_tx, _) = broadcast::channel::<HudEvent>(512);
    let voiceprints_dir = dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG);
    let voiceprints = Arc::new(VoiceprintStore::new(&voiceprints_dir));
    // Start with the 0ms pure-Rust acoustic embedder so CoreML ANE model loading never blocks
    // main-thread app startup; `spawn_speaker_model_ensure` hot-upgrades to CoreML asynchronously
    // right after `.setup()` completes.
    let call_embedder = Arc::new(HybridSpeakerEmbedder::acoustic_only());
    let initial_diarizer = SpeakerClusterer::new(
        call_embedder.backend_id(),
        call_embedder.default_threshold(),
        8,
    );
    // Remote speaker labels stay strictly session-only; `voiceprints.json` persists only the
    // user's own enrolled Voice Lock profile (`__owner_me__`).
    let initial_owner_voiceprint = voiceprints.load_owner(call_embedder.backend_id());

    #[cfg(target_os = "macos")]
    {
        if let Some(data_root) = dirs::data_local_dir().or_else(dirs::config_dir) {
            ensure_spotlight_excluded(&data_root.join(shared_types::brand::APP_SLUG));
        }
        if let Some(cache_root) = dirs::cache_dir() {
            ensure_spotlight_excluded(&cache_root.join(shared_types::brand::APP_SLUG));
        }
    }

    let persistent_store = Arc::new(ContextStore::open_persistent_default().unwrap_or_else(|err| {
        tracing::warn!(%err, "failed to open persistent SQLite Dashcam store; falling back to in-memory");
        ContextStore::default()
    }));

    // Start local Crash Flight Recorder session: recover any previous unclean exit / `.ips`
    // native crash report and idempotently index all crash bundles on disk into `memory.db`.
    {
        let boot_report = hud_devtools::crash_recorder::begin_crash_recorder_session(
            env!("CARGO_PKG_VERSION"),
            cfg!(debug_assertions),
        );
        let sess = &boot_report.current_session;
        let _ = persistent_store.insert_dev_session(&context_engine::DevSessionRow {
            id: sess.session_id.clone(),
            started_ts_ms: sess.started_ts_ms,
            ended_ts_ms: None,
            clean_exit: false,
            app_version: sess.app_version.clone(),
            git_head: sess.git_head.clone(),
            os: sess.os.clone(),
            arch: sess.arch.clone(),
            is_debug: sess.is_debug,
        });
        for manifest in &boot_report.all_disk_manifests {
            let _ = persistent_store.insert_dev_crash(&context_engine::DevCrashRow {
                id: manifest.id.clone(),
                ts_ms: manifest.ts_ms,
                kind: manifest.kind.clone(),
                signature: manifest.signature.clone(),
                message: manifest.message.clone(),
                location: manifest.location.clone(),
                thread: manifest.thread.clone(),
                app_version: manifest.app_version.clone(),
                git_head: manifest.git_head.clone(),
                os: manifest.os.clone(),
                session_id: manifest.session_id.clone(),
                bundle_dir: manifest.bundle_dir.clone(),
                os_crash_path: manifest.os_crash_path.clone(),
                status: "open".to_string(),
            });
        }
        if let Some(ref recovered) = boot_report.recovered_unclean_crash {
            tracing::warn!(
                crash_id = %recovered.id,
                signature = %recovered.signature,
                bundle_dir = %recovered.bundle_dir,
                "recovered previous unclean exit into local Crash Flight Recorder"
            );
        }
    }

    let initial_clips_dir = settings.dashcam.clips_dir.clone();
    let initial_cards = load_recent_activity_log_cards(
        &activity_log_path(),
        load_activity_log_ui_cutoff(),
        settings.show_context_switches_in_activity_log,
        shared_types::MAX_HUD_CARDS,
    );
    let initial_attention_queue =
        crate::attention::restore_attention_queue_from_store(&persistent_store);
    let app_state = AppState {
        settings: Arc::new(RwLock::new(settings)),
        store: persistent_store.clone(),
        capture_single_flight: Arc::new(crate::prompt_routing::CaptureSingleFlight::default()),
        voice_dataset: Arc::new(VoiceDatasetStore::default()),
        user_profile: Arc::new(desktop_core::user_profile::UserProfileStore::new(
            desktop_core::my_data::hud_data_root_dir(),
        )),
        personal_lora: Arc::new(personal_lora::PersonalLoraManager::new()),
        cards: Arc::new(RwLock::new(initial_cards)),
        attention_queue: Arc::new(RwLock::new(initial_attention_queue)),
        thread_watches: Arc::new(crate::attention::ThreadWatchManager::new()),
        work_context: Arc::new(crate::work_context::WorkContextRuntime::new()),
        secrets,
        audio: AudioRecorderHandle::spawn(),
        sys_audio: SystemAudioHandle::spawn(),
        call_mode_active: Arc::new(AtomicBool::new(false)),
        call_paused: Arc::new(AtomicBool::new(false)),
        call_mic_before_pause: Arc::new(AtomicBool::new(false)),
        dashcam_sys_audio_active: Arc::new(AtomicBool::new(false)),
        tool_sys_audio_lease_active: Arc::new(AtomicBool::new(false)),
        call_mic_active: Arc::new(AtomicBool::new(false)),
        meeting_auto_mic_active: Arc::new(AtomicBool::new(false)),
        meeting_mic_user_muted: Arc::new(AtomicBool::new(false)),
        call_auto_answer: Arc::new(AtomicBool::new(false)),
        always_on_voice_muted: Arc::new(AtomicBool::new(false)),
        mic_startup_deferred: Arc::new(AtomicBool::new(false)),
        call_mic_draining_until_epoch: Arc::new(AtomicU64::new(0)),
        call_session: Arc::new(Mutex::new(CallSessionTracker::new())),
        call_echo_dedup: Arc::new(Mutex::new(EchoDeduplicator::new(6_000, 24))),
        call_embedder,
        call_diarizer: Arc::new(Mutex::new(initial_diarizer)),
        voiceprints,
        owner_voiceprint: Arc::new(RwLock::new(initial_owner_voiceprint)),
        room_conversation_cooldown: Arc::new(Mutex::new(None)),
        last_owner_verified_at: Arc::new(Mutex::new(None)),
        owner_enroll_capture_active: Arc::new(AtomicBool::new(false)),
        app_boot_instant: std::time::Instant::now(),
        last_call_ai_at: Arc::new(Mutex::new(None)),
        call_words_since_ai: Arc::new(AtomicUsize::new(0)),
        call_final_inflight: Arc::new(AtomicUsize::new(0)),
        call_interim_abort: Arc::new(AtomicBool::new(false)),
        dictation_priority_count: Arc::new(AtomicUsize::new(0)),
        dictation_priority_grace_until_ms: Arc::new(AtomicU64::new(0)),
        dictation_priority_notify: Arc::new(tokio::sync::Notify::new()),
        last_finalized_sys_epoch: Arc::new(AtomicU64::new(0)),
        last_finalized_mic_epoch: Arc::new(AtomicU64::new(0)),
        events_tx,
        mcp_token: Arc::new(RwLock::new(mcp_token)),
        mcp_token_path,
        mcp_server_task: Arc::new(Mutex::new(None)),
        mcp_clips_dir: Arc::new(RwLock::new(initial_clips_dir)),
        mcp_usage: Arc::new(RwLock::new(agent_bus::McpUsageStats::default())),
        active_stream_task: Arc::new(Mutex::new(None)),
        pending_ask_prewarm: Arc::new(Mutex::new(None)),
        pending_ask_prewarm_task: Arc::new(Mutex::new(None)),
        call_inspect_task: Arc::new(Mutex::new(None)),
        focused_window: Arc::new(RwLock::new(None)),
        focused_window_redaction: Arc::new(RwLock::new(None)),
        active_media_scope: Arc::new(RwLock::new(None)),
        recent_windows: Arc::new(Mutex::new(RecentWindowBuffer::new(6))),
        computer_activity: Arc::new(RwLock::new(shared_types::ComputerActivitySnapshot::default())),
        sent_context_tracker: Arc::new(Mutex::new(SentContextTracker::default())),
        hud_focused: Arc::new(AtomicBool::new(false)),
        prompt_bar_focused: Arc::new(AtomicBool::new(false)),
        pre_hud_focus_target: Arc::new(Mutex::new(None)),
        last_system_speech_at: Arc::new(Mutex::new(None)),
        tool_overrides: Arc::new(RwLock::new(ToolOverrides::default())),
        tool_registry: Arc::new(hud_sdk::ToolRegistry::new(
            crate::tools::extensibility::default_tools_dir(),
        )),
        adapter_registry,
        tool_tokens: Arc::new(hud_sdk::ToolTokenStore::new()),
        transcription_leases: Arc::new(hud_sdk::TranscriptionLeaseManager::new()),
        tool_supervisor: Arc::new(crate::tools::extensibility::ToolProcessSupervisor::new()),
        live_dictation: Arc::new(Mutex::new(None)),
        ask_keyword_listener: Arc::new(Mutex::new(None)),
        anchor_pill_dictation: Arc::new(Mutex::new(None)),
        prompt_bar_dictation: Arc::new(Mutex::new(None)),
        last_prompt_bar_session_gen: Arc::new(AtomicU64::new(0)),
        recent_dictation_repros: Arc::new(Mutex::new(Vec::new())),
        dictation_friction: Arc::new(Mutex::new(
            hud_devtools::friction_detector::DictationFrictionTracker::new(),
        )),
        recent_record_segment_audio: Arc::new(Mutex::new(std::collections::VecDeque::new())),
        ptt_pressed_at: Arc::new(Mutex::new(None)),
        ptt_toggle_active: Arc::new(AtomicBool::new(false)),
        ptt_start_in_flight: Arc::new(AtomicBool::new(false)),
        ptt_release_pending: Arc::new(AtomicBool::new(false)),
        mode_lock: Arc::new(tokio::sync::Mutex::new(())),
        voice_session_gen: Arc::new(AtomicU64::new(0)),
        voice_stopping_gen: Arc::new(AtomicU64::new(VOICE_STOPPING_GEN_IDLE)),
        outbound_send_in_flight: Arc::new(AtomicUsize::new(0)),
        watcher_notify: Arc::new(tokio::sync::Notify::new()),
        whisper_preload_task: Arc::new(Mutex::new(None)),
        activity_log_tx: spawn_activity_log_writer(persistent_store),
        app_handle: Arc::new(Mutex::new(None)),
        armed_ask_send_shortcut: Arc::new(Mutex::new(None)),
        armed_cancel_auto_send_shortcut: Arc::new(Mutex::new(None)),
        anchor_pill: Arc::new(Mutex::new(crate::anchor_pill::AnchorPillRuntime::default())),
        updater: Arc::new(crate::updater::UpdaterRuntime::new()),
        voice_flag: Arc::new(Mutex::new(None)),
        tts_active_card_id: Arc::new(Mutex::new(None)),
        tts_watch_gen: Arc::new(AtomicU64::new(0)),
        instance_lock: Arc::new(Mutex::new(instance_lock_file)),
        shutdown_started: Arc::new(AtomicBool::new(false)),
    };

    let setup_state = app_state.clone();
    let exit_state = app_state.clone();

    tauri::Builder::default()
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .plugin(tauri_plugin_clipboard_manager::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(app_state)
        .setup(move |app| {
            let handle = app.handle().clone();
            *setup_state.app_handle.lock() = Some(handle.clone());

            // Register our app icon upfront so toggling macOS ActivationPolicy back from
            // Accessory (Stealth ON) to Regular (Stealth OFF) restores the real Dock icon
            // instead of macOS's generic `exec` icon in unbundled `tauri dev` builds.
            perception::register_hud_dock_icon_png(include_bytes!("../icons/icon.png"));

            // Configure native floating HUD window behavior
            if let Some(win) = app.get_webview_window("main") {
                let cfg = setup_state.settings.read().clone();
                // The app boots expanded; enforce expanded min-size so manual drags
                // cannot crush drawers/toolbars down to the compact 220x38 floor.
                let _ = win.set_min_size(Some(tauri::LogicalSize::new(380.0_f64, 360.0_f64)));
                window_state::restore_main_window_position(&win);
                apply_window_platform_flags(&handle, &win, &cfg);
            }

            // Bridge broadcast HudEvents into Tauri frontend events
            let mut rx = setup_state.events_tx.subscribe();
            let emit_handle = handle.clone();
            tauri::async_runtime::spawn(async move {
                loop {
                    match rx.recv().await {
                        Ok(evt) => {
                            let _ = emit_handle.emit("hud-event", &evt);
                        }
                        Err(broadcast::error::RecvError::Lagged(missed)) => {
                            tracing::warn!(missed, "Tauri hud-event bridge lagged; continuing");
                            continue;
                        }
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
            });

            // Lazily refresh the local Adaptive User Profile in the background if stale (>30 min)
            // so domain/project vocabulary and cadence tuning stay fresh without slowing startup.
            let profile_store = setup_state.user_profile.clone();
            tauri::async_runtime::spawn(async move {
                if profile_store.is_stale(1_800) {
                    let _ = tokio::task::spawn_blocking(move || {
                        profile_store.refresh_from_disk();
                    })
                    .await;
                }
            });

            // Start embedded local MCP + WebSocket server (dynamically managed via `sync_local_mcp_server`)
            sync_local_mcp_server(&setup_state);
            crate::tools::extensibility::init_tools_on_startup(&setup_state);
            crate::adapters_ext::init_adapters_on_startup(&setup_state);

            // Start background watcher, audio level poller, VAD consumer, tray, and global shortcuts
            let (
                input_device,
                enable_vad,
                always_on_voice,
                vad_threshold,
                enable_dev_ring,
                onboarding_completed,
            ) = {
                let s = setup_state.settings.read();
                (
                    s.stt.input_device.clone(),
                    s.stt.enable_vad,
                    s.stt.always_on_voice_type,
                    s.stt.vad_threshold,
                    effective_dev_recorder_enabled(&s.dev_recorder),
                    s.onboarding_completed,
                )
            };
            let _ = setup_state.audio.set_input_device(input_device);
            spawn_background_watcher(setup_state.clone());
            crate::dashcam::spawn_dashcam_pruner(setup_state.clone());
            crate::tools::extensibility::spawn_transcription_lease_sweeper(setup_state.clone());
            spawn_audio_level_poller(setup_state.clone());
            spawn_focused_window_poller(setup_state.clone());
            spawn_vad_consumer(setup_state.clone());
            crate::always_on_voice::spawn_computer_activity_watcher(setup_state.clone());
            crate::always_on_voice::spawn_always_on_voice_watcher(setup_state.clone());
            crate::attention::spawn_orca_agent_poller(setup_state.clone());
            crate::attention::spawn_external_agent_poller(setup_state.clone());
            crate::work_context::spawn_work_brief_scheduler(setup_state.clone());
            spawn_call_audio_consumer(setup_state.clone());
            spawn_call_live_interim_worker(setup_state.clone());
            spawn_whisper_preload(setup_state.clone(), true);
            spawn_idle_model_evictor(setup_state.clone());
            crate::anchor_pill::spawn_embedded_llm_preload(setup_state.clone(), true);
            spawn_speaker_model_ensure(setup_state.clone());
            setup_tray_and_hotkeys(&handle, setup_state.clone());
            crate::updater::spawn_background_update_checker(handle.clone(), setup_state.clone());

            // Always apply saved `vad_threshold` to the audio worker so the mic noise gate
            // uses the user's sensitivity setting even when Hands-Free VAD is disabled,
            // deferring opening the mic stream during first-run onboarding until mic permission
            // is granted or onboarding finishes, and start hybrid Dashcam system audio when ready.
            let vad_audio = setup_state.audio.clone();
            let restore_state = setup_state.clone();
            tauri::async_runtime::spawn(async move {
                let perms = tokio::task::spawn_blocking(check_permissions)
                    .await
                    .unwrap_or_else(|_| check_permissions());
                let defer_mic = crate::always_on_voice::should_defer_mic_during_onboarding(
                    onboarding_completed,
                    perms.microphone,
                );
                if defer_mic {
                    restore_state
                        .mic_startup_deferred
                        .store(true, Ordering::SeqCst);
                }
                let initial_vad_open = !defer_mic
                    && crate::always_on_voice::should_keep_mic_vad_open(
                        enable_vad,
                        always_on_voice,
                        false,
                        false,
                    );
                let initial_dev_ring = !defer_mic && enable_dev_ring;
                let _ = tokio::task::spawn_blocking(move || {
                    let _ = vad_audio.configure_vad(initial_vad_open, vad_threshold);
                    if initial_dev_ring {
                        let _ = vad_audio.configure_dev_ring(true);
                    }
                })
                .await;
                if perms.screen_recording {
                    if let Err(err) = ensure_dashcam_system_audio(&restore_state).await {
                        tracing::debug!(%err, "dashcam auto system audio deferred");
                    }
                }
            });

            Ok(())
        })
        .on_window_event(|window, event| match event {
            tauri::WindowEvent::Focused(focused) => {
                if let Some(state) = window.try_state::<AppState>() {
                    if window.label() == "main" {
                        state.hud_focused.store(*focused, Ordering::Relaxed);
                        if !*focused {
                            *state.pre_hud_focus_target.lock() = None;
                        }
                        // Keep `prompt_bar_focused` intact across window blur/focus transitions:
                        // `is_prompt_bar_dictation_target_active` already gates on `hud_focused`,
                        // and macOS WKWebView preserves `document.activeElement === input` across
                        // window reactivation without re-firing `<input onFocus>`.
                        if *focused {
                            crate::anchor_pill::on_main_window_focused(state.inner());
                        }
                        if *focused && state.prompt_bar_focused.load(Ordering::Relaxed) {
                            crate::always_on_voice::release_auto_armed_live_dictation_for_prompt_bar(
                                state.inner(),
                            );
                        }
                        let _ = crate::always_on_voice::emit_always_on_voice_status(state.inner());
                    } else if window.label() == crate::anchor_pill::ANCHOR_PILL_WINDOW_LABEL {
                        crate::anchor_pill::on_anchor_window_focus_changed(
                            state.inner(),
                            *focused,
                        );
                    }
                }
            }
            tauri::WindowEvent::Moved(_) | tauri::WindowEvent::Resized(_)
                if window.label() == "main" =>
            {
                window_state::on_main_window_bounds_event(window);
            }
            tauri::WindowEvent::Moved(pos)
                if window.label() == crate::anchor_pill::ANCHOR_PILL_WINDOW_LABEL =>
            {
                if let Some(state) = window.try_state::<AppState>() {
                    let scale = window.scale_factor().unwrap_or(1.0);
                    crate::anchor_pill::on_anchor_window_moved(
                        state.inner(),
                        pos.x,
                        pos.y,
                        scale,
                    );
                }
            }
            tauri::WindowEvent::CloseRequested { api, .. } if window.label() == "main" => {
                // Keep `"main"` recoverable instead of destroying it while hidden `"anchor-pill"`
                // keeps the process alive with no visible window; Cmd+Q / Tray Quit still exits
                // via `RunEvent::ExitRequested`.
                window_state::flush_main_window_bounds(window.app_handle());
                api.prevent_close();
                let _ = window.hide();
            }
            tauri::WindowEvent::Destroyed if window.label() == "main" => {
                // Safety net: never allow hidden `"anchor-pill"` to keep a headless process alive
                // if the OS destroys `"main"`.
                window.app_handle().exit(0);
            }
            _ => {}
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_bootstrap_state,
            commands::update_settings,
            commands::set_secret_key,
            commands::list_whisper_models,
            commands::list_audio_input_devices,
            commands::download_whisper_model,
            commands::delete_whisper_model,
            commands::get_voice_dataset_stats,
            owner_voice::get_owner_voiceprint_status,
            owner_voice::start_owner_voice_capture,
            owner_voice::cancel_owner_voice_capture,
            owner_voice::finish_owner_voice_sample,
            owner_voice::test_owner_voice_match,
            owner_voice::get_owner_voice_enrollment_clip_wav,
            owner_voice::delete_owner_voice_sample,
            owner_voice::clear_owner_voiceprint,
            commands::get_personal_lora_status,
            commands::start_personal_lora_training,
            commands::run_personal_lora_eval,
            commands::revert_personal_parakeet_model,
            commands::cancel_personal_lora_training,
            commands::set_personal_lora_schedule,
            commands::open_voice_dataset_folder,
            voice_inspector::open_local_data_explorer,
            voice_inspector::open_voice_dataset_inspector,
            voice_inspector::get_voice_dataset_inspector_state,
            voice_inspector::run_voice_dataset_audit,
            voice_inspector::read_voice_inspector_wav,
            voice_inspector::update_voice_inspector_clip,
            voice_inspector::delete_voice_inspector_clip,
            voice_inspector::bulk_exclude_quarantined_clips,
            commands::clear_voice_dataset,
            commands::clear_learned_vocabulary,
            commands::flag_dictation_drop,
            commands::flag_record_mishear,
            commands::flag_record_word_correction,
            commands::open_dictation_repros_folder,
            commands::flag_dev_issue,
            commands::toggle_voice_flag,
            commands::finish_voice_flag,
            commands::cancel_voice_flag,
            commands::get_dev_recorder_stats,
            commands::open_dev_recorder_folder,
            commands::clear_dev_recorder_clips,
            commands::get_permissions,
            commands::request_os_permission,
            commands::restart_app,
            commands::toggle_stealth,
            commands::verify_stealth,
            commands::set_main_window_resizable,
            commands::set_call_mode,
            commands::set_call_paused,
            commands::toggle_call_mic,
            commands::set_call_auto_answer,
            commands::ask_call_copilot,
            commands::inspect_call_transcript,
            commands::cancel_call_inspect,
            commands::capture_recording_context_snapshot,
            commands::save_call_transcript,
            commands::open_saved_transcript,
            commands::list_transcript_sessions,
            commands::get_transcript_session,
            commands::rename_transcript_session,
            commands::delete_transcript_session,
            commands::merge_transcript_sessions,
            commands::export_transcript_session_markdown,
            commands::start_new_transcript_session,
            commands::pick_local_path,
            commands::reveal_local_path,
            commands::clear_transcripts,
            commands::rename_call_speaker,
            commands::merge_call_speakers,
            commands::discover_sessions,
            commands::capture_fast_preview_frame,
            commands::capture_preview_now,
            commands::capture_and_ask,
            commands::get_recent_windows,
            commands::copy_agent_brief,
            commands::start_voice_recording,
            commands::stop_voice_and_submit,
            commands::set_prompt_bar_focused,
            commands::cancel_prompt_bar_dictation,
            commands::send_active_ask_voice,
            commands::cancel_active_auto_send,
            commands::get_smart_turn_status,
            commands::cancel_active_stream,
            commands::stop_tts_speech,
            commands::speak_card_reply,
            commands::dismiss_card,
            commands::clear_cards,
            commands::trigger_card_action,
            commands::copy_to_clipboard,
            commands::get_mcp_config_snippet,
            commands::rotate_mcp_token,
            commands::get_mcp_clients_status,
            commands::get_mcp_usage_stats,
            commands::get_mcp_usage_analytics,
            commands::get_pipeline_perf_stats,
            commands::reset_pipeline_perf_stats,
            commands::get_app_resource_usage,
            commands::get_hardware_tier,
            commands::apply_hardware_tier_defaults,
            commands::unload_local_ai_worker,
            commands::install_mcp_client,
            commands::uninstall_mcp_client,
            commands::set_mcp_rule_enabled,
            dashcam::get_dashcam_status,
            dashcam::set_dashcam_paused,
            dashcam::save_dashcam_clip,
            dashcam::start_dashcam_session,
            dashcam::stop_dashcam_session,
            dashcam::open_dashcam_clip,
            tools::get_tool_route_state,
            tools::set_tool_overrides,
            tools::set_voice_app_action,
            tools::set_voice_app_style,
            tools::preview_dictation_style,
            owner_voice::poll_style_playground_voice_capture,
            owner_voice::finish_style_playground_voice_capture,
            dev_preview::trigger_dev_preview,
            dev_preview::clear_dev_previews,
            always_on_voice::toggle_always_on_voice_mute,
            tools::extensibility::list_installed_tools,
            tools::extensibility::reload_installed_tools,
            tools::extensibility::set_tool_enabled,
            tools::extensibility::invoke_custom_tool_action,
            tools::extensibility::open_tools_folder,
            tools::extensibility::create_starter_tool,
            adapters_ext::list_installed_adapters,
            adapters_ext::resolve_active_adapter,
            adapters_ext::reload_installed_adapters,
            adapters_ext::set_adapter_enabled,
            adapters_ext::open_adapters_folder,
            adapters_ext::create_starter_adapter,
            anchor_pill::get_anchor_pill_state,
            anchor_pill::probe_anchor_local_model,
            anchor_pill::list_embedded_llm_models,
            commands::list_provider_models,
            anchor_pill::download_embedded_llm_model,
            anchor_pill::delete_embedded_llm_model,
            anchor_pill::anchor_pill_set_expanded,
            anchor_pill::anchor_pill_set_input_focused,
            anchor_pill::anchor_pill_toggle_dictation,
            anchor_pill::anchor_pill_cancel_dictation,
            anchor_pill::anchor_pill_ask,
            anchor_pill::anchor_pill_dismiss,
            anchor_pill::anchor_pill_reopen_card,
            anchor_pill::anchor_pill_send_to_hud,
            my_data::get_my_data_overview,
            my_data::refresh_adaptive_profile,
            my_data::update_adaptive_profile_overrides,
            my_data::reset_adaptive_profile,
            my_data::query_my_data_timeline,
            my_data::clear_my_data_store,
            my_data::open_my_data_path,
            my_data::get_my_data_friction_analytics,
            my_data::record_shortcut_usage,
            my_data::query_my_data_db_table,
            my_data::set_friction_signal_status,
            my_data::set_crash_status,
            commands::report_frontend_crash,
            my_data::list_my_data_work_episodes,
            my_data::get_my_data_work_episode,
            my_data::set_work_episode_share_state,
            my_data::connect_trace_account,
            my_data::disconnect_trace_account,
            my_data::set_trace_sharing_config,
            my_data::preview_my_data_trace_export,
            my_data::export_my_data_work_traces,
            fast_action::execute_fast_action_click,
            updater::get_updater_status,
            updater::check_for_updates,
            updater::list_available_releases,
            updater::install_update,
            commands::set_attention_flow_mode,
            commands::watch_current_orca_thread,
            commands::focus_attention_item,
            commands::focus_next_attention_item,
            commands::snooze_attention_item,
            commands::dismiss_attention_item,
            commands::return_focus_to_previous_app,
            commands::get_work_brief,
            commands::refresh_work_brief,
            commands::list_thread_catchup_cards,
            commands::revert_thread_auto_rename,
            settings_assistant::ask_settings_assistant,
        ])
        .build(tauri::generate_context!())
        .unwrap_or_else(|e| panic!("error while building {}: {e}", shared_types::brand::APP_NAME))
        .run(move |app_handle, event| {
            match event {
                tauri::RunEvent::ExitRequested { .. } => {
                    window_state::flush_main_window_bounds(app_handle);
                }
                tauri::RunEvent::Exit => {
                    shutdown_cleanup(&exit_state);
                }
                #[cfg(target_os = "macos")]
                tauri::RunEvent::Reopen { .. } => {
                    // Recover the HUD window if launched from Spotlight/Applications while
                    // Stealth Mode has hidden the Dock and menu-bar tray icon.
                    show_window(app_handle);
                }
                _ => {}
            }
        });
}

#[cfg(test)]
mod dictation_priority_tests {
    use super::*;

    #[test]
    fn dictation_priority_guard_sets_and_clears_abort_and_grace() {
        let count = Arc::new(AtomicUsize::new(0));
        let grace = Arc::new(AtomicU64::new(0));
        let call_final = Arc::new(AtomicUsize::new(0));
        let interim_abort = Arc::new(AtomicBool::new(false));
        let notify = Arc::new(tokio::sync::Notify::new());
        let boot = std::time::Instant::now();

        {
            let _g = DictationPriorityGuard::enter_raw(
                count.clone(),
                grace.clone(),
                call_final.clone(),
                interim_abort.clone(),
                notify.clone(),
                boot,
                true,
            );
            assert_eq!(count.load(Ordering::SeqCst), 1);
            assert!(interim_abort.load(Ordering::SeqCst));
        }
        // Streaming guard extends grace so inter-pass gap stays protected.
        assert_eq!(count.load(Ordering::SeqCst), 0);
        assert!(grace.load(Ordering::SeqCst) > 0);

        {
            let _final_g = DictationPriorityGuard::enter_raw(
                count.clone(),
                grace.clone(),
                call_final.clone(),
                interim_abort.clone(),
                notify.clone(),
                boot,
                false,
            );
            assert_eq!(count.load(Ordering::SeqCst), 1);
            assert!(interim_abort.load(Ordering::SeqCst));
        }
        // Final stop guard clears grace and interim abort immediately so call transcription resumes.
        assert_eq!(count.load(Ordering::SeqCst), 0);
        assert_eq!(grace.load(Ordering::SeqCst), 0);
        assert!(!interim_abort.load(Ordering::SeqCst));
    }

    #[test]
    fn dictation_priority_guard_preserves_abort_while_call_final_inflight() {
        let count = Arc::new(AtomicUsize::new(0));
        let grace = Arc::new(AtomicU64::new(0));
        let call_final = Arc::new(AtomicUsize::new(1));
        let interim_abort = Arc::new(AtomicBool::new(false));
        let notify = Arc::new(tokio::sync::Notify::new());
        let boot = std::time::Instant::now();

        {
            let _g = DictationPriorityGuard::enter_raw(
                count.clone(),
                grace.clone(),
                call_final.clone(),
                interim_abort.clone(),
                notify.clone(),
                boot,
                false,
            );
            assert!(interim_abort.load(Ordering::SeqCst));
        }
        assert_eq!(count.load(Ordering::SeqCst), 0);
        assert!(
            interim_abort.load(Ordering::SeqCst),
            "must keep call_interim_abort set while a call finalization is still in flight"
        );
    }
}
