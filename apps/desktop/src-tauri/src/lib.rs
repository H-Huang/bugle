#[cfg(feature = "dev-dylib")]
#[allow(unused_extern_crates)]
extern crate hud_dev_dylib;

pub mod always_on_voice;
pub mod anchor_pill;
pub mod dashcam;
pub mod my_data;
#[cfg(test)]
mod ipc_contract_tests;
#[cfg(test)]
mod record_mode_e2e_tests;
pub mod tools;
pub mod voice_flag;

pub use dashcam::dev_recorder;
pub use hud_mcp_installer as mcp_installer;
pub use tools::{dictation_trace, live_dictation};

use crate::dashcam::dev_recorder::{
    clear_fifo_clips, compute_dev_recorder_stats, dev_recorder_dir,
    effective_dev_recorder_enabled, record_dev_utterance, save_dev_flag_bundle, DevFlagInput,
    DevUtteranceInput, LogRingLayer, DEFAULT_FLAG_AUDIO_SECONDS, MAX_FLAG_AUDIO_SECONDS,
};

use crate::tools::dictation_trace::{
    compute_transcript_edit_diff, dictation_repros_dir, save_drop_repro_bundle,
    save_record_repro_bundle, tail_repro_pcm, DictationReproSummary, DictationTraceRecord,
    DictationTraceRecorder, RecordReproInput, RecordReproTranscriptLine,
};
use crate::tools::live_dictation::{
    apply_tail_edit, compute_safe_tail_diff, is_ptt_noise, FinalAudioPlan, LiveDictationEngine,
    MAX_FINAL_BACKSPACES,
};
use adapters::{
    discover_live_sessions, dispatch_to_adapter, format_agent_brief, format_agent_prompt,
    register_default_context_enrichers, AgentBriefOptions,
};
use agent_bus::{
    complete_once, fire_webhook, load_or_create_mcp_token, start_local_server, stream_completion,
    BusServerState, SecretStore, VisionMessage,
};
use anyhow::Result;
use chrono::{DateTime, Utc};
use context_engine::{
    collect_context_snapshot, is_coding_agent_input_window, refine_decision_with_ollama,
    resolve_workspace_subject, retrieve_dashcam_context, route_context_local, window_context_key,
    window_display_label, ChangeDetector, ContextDecision, ContextOverride, ContextRouteInput,
    ContextStore, ContextWindowChoice, RecentWindowBuffer, RecentWindowEntry, SentContextRecord,
    SentContextTracker, ToolOverrides, ToolRouteState, TranscriptAttachment, TriggerEngine,
    VoiceHotkeyAction,
};
pub use dictation_core::diarization::{diarize_timed_turns, DiarizedTurn};
use dictation_core::diarization::{SpeakerClusterer, SpeakerEmbedder};
use parking_lot::{Mutex, RwLock};
#[cfg(any(target_os = "macos", target_os = "windows"))]
use perception::configure_hud_window;
#[cfg(target_os = "macos")]
use perception::ensure_coreml_speaker_model;
use perception::{
    activate_app_by_pid, build_whisper_initial_prompt, capture_fast_preview, capture_screen_png,
    check_permissions,
    classify_app_category, clear_whisper_cache, copy_png_to_clipboard,
    dedup_overlap_prefix, delete_whisper_model as perception_delete_whisper_model,
    download_whisper_model as perception_download_whisper_model, encode_pcm_16khz_to_wav,
    enrich_granular_context, ensure_silero_vad_model,
    ensure_smart_turn_model, evict_idle_whisper_engines, extract_correction_new_terms,
    extract_rare_spoken_terms,
    extract_screen_terms, extract_window_terms, inspect_clicked_element,
    inspect_focused_element_editable, inspect_focused_window_basic,
    inspect_focused_window_for_privacy, inspect_selected_text, invalidate_context_enricher_for,
    is_dual_model_active, is_record_stt_noise, is_smart_turn_available,
    list_input_devices as perception_list_input_devices,
    list_whisper_models as perception_list_whisper_models, matched_context_enricher_id,
    paste_into_focused_app, predict_smart_turn_eou, press_submit_key_in_app,
    prewarm_primary_whisper_model, prewarm_streaming_whisper_model, prewarm_whisper_model,
    replace_tail_in_focused_app, request_permission,
    resolve_streaming_whisper_model_target, resolve_whisper_model_target,
    seconds_since_last_user_input,
    start_interaction_monitor, transcribe_embedded_whisper_pcm_detailed,
    transcribe_embedded_whisper_pcm_with_options, transcribe_wav_with_context,
    transcribe_wav_with_progress, verify_hud_stealth, AudioRecorderHandle, CallSessionTracker,
    CapturedFrame,
    DefaultOcrEngine, DefaultScreenCapturer, DefaultSystemAudioCapturer, DefaultWindowInspector,
    DownloadProgress, EchoDeduplicator, HybridSpeakerEmbedder, InteractionKind, NewVoiceClipInput,
    SegmentDisposition, SystemAudioCapturer, SystemAudioHandle, VoiceDatasetStore,
    VoiceprintStore, WhisperTimedSegment, DEFAULT_WHISPER_MODEL_ID,
};
use serde::Serialize;
use serde_json::json;
use shared_types::{
    AgentTargetConfig, AgentTargetKind, AppSettings, AudioInputDeviceInfo, ContextSnapshot,
    DevFlagSummary, DevRecorderStats, DiscoveredSession, HudActionKind, HudCard, HudCardStatus,
    HudEvent, InputContextMode, PermissionStatus, PromptPreset, SecretKeyStatus,
    StealthVerification, SttConfig,
    SttProviderKind, TranscriptSegment, TranscriptSource, TranscriptSpeaker,
    VoiceDataCollectionMode, VoiceDatasetStats, VoiceState, WhisperModelInfo,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use tauri::menu::{MenuBuilder, MenuItemBuilder};
use tauri::tray::TrayIconBuilder;
use tauri::{AppHandle, Emitter, Manager, State, WebviewWindow};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};
use tokio::sync::broadcast;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiveContextTransition {
    /// Same app/context (or transient missing granular key) — do nothing.
    Unchanged,
    /// Same app/PID just received its first granular context key from the background poller
    /// (`None -> Some(...)`) — enrich card metadata/subtitle in-place without splitting or
    /// resetting the Whisper audio window mid-sentence.
    EnrichInPlace,
    /// Genuine switch to a different app/PID or a different granular worktree/pane/channel/tab —
    /// seal the previous card and isolate the new context's audio & typing buffer.
    SwitchContext,
}

fn classify_live_context_transition(
    current_pid: Option<u32>,
    current_context_key: Option<&str>,
    latest_pid: Option<u32>,
    latest_context_key: Option<&str>,
) -> LiveContextTransition {
    let pid_changed = match (current_pid, latest_pid) {
        (Some(cur), Some(next)) => cur != next,
        _ => false,
    };
    if pid_changed {
        return LiveContextTransition::SwitchContext;
    }
    match (current_context_key, latest_context_key) {
        (Some(cur), Some(next)) if cur != next => LiveContextTransition::SwitchContext,
        (None, Some(_)) => LiveContextTransition::EnrichInPlace,
        _ => LiveContextTransition::Unchanged,
    }
}

struct AskKeywordListenerSession {
    stop_flag: Arc<AtomicBool>,
    cancel_auto_send_requested: Arc<AtomicBool>,
    card_id: String,
    handle: tauri::async_runtime::JoinHandle<()>,
}

struct AnchorPillDictationSession {
    stop_flag: Arc<AtomicBool>,
    start_sample_offset: usize,
    last_preview: Arc<Mutex<String>>,
    handle: Option<tauri::async_runtime::JoinHandle<()>>,
}

struct LiveDictationSession {
    auto_armed: bool,
    stop_flag: Arc<AtomicBool>,
    split_episode_requested: Arc<AtomicBool>,
    ask_mode_active: Arc<AtomicBool>,
    send_ask_requested: Arc<AtomicBool>,
    cancel_auto_send_requested: Arc<AtomicBool>,
    target_pid: Arc<Mutex<Option<u32>>>,
    target_app_name: Arc<Mutex<String>>,
    target_context_key: Arc<Mutex<Option<String>>>,
    user_touched_after_inject: Arc<AtomicBool>,
    card_id: Arc<Mutex<String>>,
    typed_text: Arc<Mutex<String>>,
    engine_snapshot: Arc<Mutex<LiveDictationEngine>>,
    trace_recorder: Arc<Mutex<DictationTraceRecorder>>,
    last_infer_ms: Arc<Mutex<Option<f64>>>,
    last_model_id: Arc<Mutex<Option<String>>>,
    initial_prompt: Arc<Mutex<Option<String>>>,
    handle: tauri::async_runtime::JoinHandle<()>,
}

#[derive(Clone)]
struct RecentDictationRepro {
    card_id: String,
    pcm_16k: Vec<f32>,
    trace: DictationTraceRecord,
}

type RunningMcpServer = (u16, tauri::async_runtime::JoinHandle<()>);

#[derive(Clone)]
pub struct AppState {
    pub settings: Arc<RwLock<AppSettings>>,
    pub store: Arc<ContextStore>,
    pub voice_dataset: Arc<VoiceDatasetStore>,
    pub cards: Arc<RwLock<Vec<HudCard>>>,
    pub secrets: SecretStore,
    pub audio: AudioRecorderHandle,
    pub sys_audio: SystemAudioHandle,
    pub call_mode_active: Arc<AtomicBool>,
    pub dashcam_sys_audio_active: Arc<AtomicBool>,
    pub tool_sys_audio_lease_active: Arc<AtomicBool>,
    pub call_mic_active: Arc<AtomicBool>,
    pub call_auto_answer: Arc<AtomicBool>,
    pub always_on_voice_muted: Arc<AtomicBool>,
    call_mic_draining_until_epoch: Arc<AtomicU64>,
    call_session: Arc<Mutex<CallSessionTracker>>,
    call_echo_dedup: Arc<Mutex<EchoDeduplicator>>,
    call_embedder: Arc<HybridSpeakerEmbedder>,
    call_diarizer: Arc<Mutex<SpeakerClusterer>>,
    voiceprints: Arc<VoiceprintStore>,
    app_boot_instant: std::time::Instant,
    pub last_call_ai_at: Arc<Mutex<Option<DateTime<Utc>>>>,
    pub call_words_since_ai: Arc<AtomicUsize>,
    call_final_inflight: Arc<AtomicUsize>,
    call_interim_abort: Arc<AtomicBool>,
    last_finalized_sys_epoch: Arc<AtomicU64>,
    last_finalized_mic_epoch: Arc<AtomicU64>,
    pub events_tx: broadcast::Sender<HudEvent>,
    pub mcp_token: String,
    pub mcp_token_path: PathBuf,
    mcp_server_task: Arc<Mutex<Option<RunningMcpServer>>>,
    mcp_clips_dir: Arc<RwLock<Option<String>>>,
    pub active_stream_task: Arc<Mutex<Option<tauri::async_runtime::JoinHandle<()>>>>,
    pub call_inspect_task: Arc<Mutex<Option<tauri::async_runtime::JoinHandle<()>>>>,
    pub focused_window: Arc<RwLock<Option<shared_types::ActiveWindowInfo>>>,
    pub recent_windows: Arc<Mutex<RecentWindowBuffer>>,
    pub sent_context_tracker: Arc<Mutex<SentContextTracker>>,
    pub hud_focused: Arc<AtomicBool>,
    pub last_system_speech_at: Arc<Mutex<Option<DateTime<Utc>>>>,
    pub tool_overrides: Arc<RwLock<ToolOverrides>>,
    pub tool_registry: Arc<hud_sdk::ToolRegistry>,
    pub tool_tokens: Arc<hud_sdk::ToolTokenStore>,
    pub transcription_leases: Arc<hud_sdk::TranscriptionLeaseManager>,
    pub tool_supervisor: Arc<crate::tools::extensibility::ToolProcessSupervisor>,
    live_dictation: Arc<Mutex<Option<LiveDictationSession>>>,
    ask_keyword_listener: Arc<Mutex<Option<AskKeywordListenerSession>>>,
    anchor_pill_dictation: Arc<Mutex<Option<AnchorPillDictationSession>>>,
    recent_dictation_repros: Arc<Mutex<Vec<RecentDictationRepro>>>,
    ptt_pressed_at: Arc<Mutex<Option<std::time::Instant>>>,
    ptt_toggle_active: Arc<AtomicBool>,
    ptt_start_in_flight: Arc<AtomicBool>,
    ptt_release_pending: Arc<AtomicBool>,
    mode_lock: Arc<tokio::sync::Mutex<()>>,
    voice_session_gen: Arc<AtomicU64>,
    manual_context_session_gen: Arc<AtomicU64>,
    voice_stopping: Arc<AtomicBool>,
    watcher_notify: Arc<tokio::sync::Notify>,
    whisper_preload_task: Arc<Mutex<Option<tauri::async_runtime::JoinHandle<()>>>>,
    activity_log_tx: std::sync::mpsc::Sender<(HudCard, Option<shared_types::ActiveWindowInfo>)>,
    app_handle: Arc<Mutex<Option<AppHandle>>>,
    armed_ask_send_shortcut: Arc<Mutex<Option<Shortcut>>>,
    armed_cancel_auto_send_shortcut: Arc<Mutex<Option<Shortcut>>>,
    pub anchor_pill: Arc<Mutex<crate::anchor_pill::AnchorPillRuntime>>,
    pub voice_flag: Arc<Mutex<Option<crate::voice_flag::ActiveVoiceFlagSession>>>,
}

impl AppState {
    pub(crate) fn is_any_system_audio_session_active(&self) -> bool {
        self.call_mode_active.load(Ordering::Relaxed)
            || self.dashcam_sys_audio_active.load(Ordering::Relaxed)
            || self.tool_sys_audio_lease_active.load(Ordering::Relaxed)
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

fn normalize_base_segment_id(segment_id: &str) -> &str {
    segment_id
        .split_once(":phrase")
        .map(|(base, _)| base)
        .unwrap_or(segment_id)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BootstrapState {
    settings: AppSettings,
    permissions: PermissionStatus,
    secret_status: SecretKeyStatus,
    cards: Vec<HudCard>,
    latest_snapshot: Option<ContextSnapshot>,
    focused_window: Option<shared_types::ActiveWindowInfo>,
    focused_window_redacted: bool,
    focused_window_redaction_reason: Option<String>,
    recent_transcripts: Vec<TranscriptSegment>,
    call_active: bool,
    call_mic_active: bool,
    call_auto_answer: bool,
    mcp_endpoint: String,
    mcp_token_path: String,
    system_audio_backend: String,
    system_audio_supported: bool,
    dashcam_status: shared_types::DashcamStatus,
    tool_route: ToolRouteState,
    always_on_voice: shared_types::AlwaysOnVoiceStatus,
}

fn format_window_context_display(win: &shared_types::ActiveWindowInfo) -> String {
    let app_name = win.app_name.trim();
    let app_display = if app_name.is_empty() {
        "focused app"
    } else {
        app_name
    };
    if let Some(ctx) = win
        .context_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !ctx.eq_ignore_ascii_case(app_display) {
            return format!("{app_display} · {ctx}");
        }
    }
    let title = win.window_title.trim();
    if !title.is_empty() && !title.eq_ignore_ascii_case(app_display) {
        return format!("{app_display} · {title}");
    }
    app_display.to_string()
}

fn build_card_context_metadata(
    win: &shared_types::ActiveWindowInfo,
    target_cfg: Option<&AgentTargetConfig>,
    model_name: Option<&str>,
    mode_override: Option<&str>,
) -> serde_json::Value {
    let app_name = win.app_name.trim();
    let window_title = win.window_title.trim();
    let context_label = win
        .context_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let app_display = if app_name.is_empty() {
        "Unknown App".to_string()
    } else {
        app_name.to_string()
    };

    let app_with_title = if let Some(ctx) = context_label {
        if !ctx.eq_ignore_ascii_case(&app_display) {
            format!("{app_display} · {ctx}")
        } else {
            app_display.clone()
        }
    } else if !window_title.is_empty() && window_title != app_display {
        format!("{app_display} — {window_title}")
    } else {
        app_display.clone()
    };

    let (target_mode, talking_to) = if let Some(mode) = mode_override {
        (
            mode.to_string(),
            if mode == "call" {
                format!("Call Copilot ({app_display})")
            } else {
                app_with_title.clone()
            },
        )
    } else if let Some(cfg) = target_cfg {
        match cfg.kind {
            AgentTargetKind::FocusedAppPaste => ("focusedAppPaste".to_string(), app_with_title.clone()),
            AgentTargetKind::FocusedAppAiDraft => (
                "focusedAppAiDraft".to_string(),
                format!("AI Draft → {app_with_title}"),
            ),
            AgentTargetKind::DirectVlm => (
                "directVlm".to_string(),
                match model_name {
                    Some(m) if !m.trim().is_empty() => format!("Ask HUD ({m})"),
                    _ => "Ask HUD".to_string(),
                },
            ),
            AgentTargetKind::OrcaTerminal => (
                "orcaTerminal".to_string(),
                cfg.orca_terminal_label
                    .clone()
                    .or_else(|| cfg.orca_terminal_handle.clone())
                    .unwrap_or_else(|| "Orca Terminal".to_string()),
            ),
            AgentTargetKind::TmuxPane => (
                "tmuxPane".to_string(),
                cfg.tmux_target
                    .as_deref()
                    .map(|t| format!("tmux {t}"))
                    .unwrap_or_else(|| "tmux".to_string()),
            ),
            AgentTargetKind::ActiveTerminal => (
                "activeTerminal".to_string(),
                cfg.terminal_app_name
                    .clone()
                    .unwrap_or_else(|| "Terminal".to_string()),
            ),
            AgentTargetKind::ManagedAntigravity => (
                "managedAntigravity".to_string(),
                "Antigravity Agent".to_string(),
            ),
        }
    } else {
        ("unknown".to_string(), app_with_title.clone())
    };

    json!({
        "appName": if app_name.is_empty() { serde_json::Value::Null } else { json!(app_name) },
        "windowTitle": if window_title.is_empty() { serde_json::Value::Null } else { json!(window_title) },
        "contextLabel": context_label,
        "contextKey": win.context_key,
        "bundleId": win.bundle_id,
        "url": win.url,
        "pid": win.pid,
        "targetMode": target_mode,
        "talkingTo": talking_to,
    })
}

fn activity_log_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("computer-hud")
        .join("activity-log.jsonl")
}

const MAX_ACTIVITY_LOG_BYTES: u64 = 20 * 1024 * 1024;

fn spawn_activity_log_writer() -> std::sync::mpsc::Sender<(HudCard, Option<shared_types::ActiveWindowInfo>)> {
    let (tx, rx) = std::sync::mpsc::channel::<(HudCard, Option<shared_types::ActiveWindowInfo>)>();
    let _ = std::thread::Builder::new()
        .name("hud-activity-log".to_string())
        .spawn(move || {
            let mut dir_ready = false;
            while let Ok((card, cached_win)) = rx.recv() {
                write_activity_log_entry(&card, cached_win.as_ref(), &mut dir_ready);
            }
        });
    tx
}

fn write_activity_log_entry(
    card: &HudCard,
    cached_win: Option<&shared_types::ActiveWindowInfo>,
    dir_ready: &mut bool,
) {
    let path = activity_log_path();
    if !*dir_ready {
        if let Some(parent) = path.parent() {
            if std::fs::create_dir_all(parent).is_ok() {
                *dir_ready = true;
            }
        }
    }
    let meta = &card.metadata;
    let fallback_win = if meta.get("appName").and_then(|v| v.as_str()).is_none() {
        cached_win.cloned().or_else(|| Some(inspect_focused_window_basic()))
    } else {
        None
    };

    let app_name = meta
        .get("appName")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| {
            fallback_win
                .as_ref()
                .map(|w| w.app_name.trim().to_string())
                .filter(|s| !s.is_empty())
        });
    let window_title = meta
        .get("windowTitle")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| {
            fallback_win
                .as_ref()
                .map(|w| w.window_title.trim().to_string())
                .filter(|s| !s.is_empty())
        });
    let bundle_id = meta
        .get("bundleId")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| fallback_win.as_ref().and_then(|w| w.bundle_id.clone()));
    let url = meta
        .get("url")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| fallback_win.as_ref().and_then(|w| w.url.clone()));
    let pid = meta
        .get("pid")
        .and_then(|v| v.as_u64())
        .or_else(|| fallback_win.as_ref().and_then(|w| w.pid.map(u64::from)));
    let target_mode = meta
        .get("targetMode")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let talking_to = meta
        .get("talkingTo")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| app_name.clone());
    let context_label = meta
        .get("contextLabel")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| fallback_win.as_ref().and_then(|w| w.context_label.clone()));
    let context_key = meta
        .get("contextKey")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| fallback_win.as_ref().and_then(|w| w.context_key.clone()));
    let trigger_action = meta
        .get("triggerAction")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let clicked_element = meta
        .get("clickedElement")
        .and_then(|v| v.as_str())
        .map(str::to_string);

    let entry = json!({
        "timestamp": card.updated_at.to_rfc3339(),
        "id": card.id,
        "title": card.title,
        "subtitle": card.subtitle,
        "source": card.source,
        "status": card.status,
        "appName": app_name,
        "windowTitle": window_title,
        "contextLabel": context_label,
        "contextKey": context_key,
        "triggerAction": trigger_action,
        "clickedElement": clicked_element,
        "bundleId": bundle_id,
        "url": url,
        "pid": pid,
        "targetMode": target_mode,
        "talkingTo": talking_to,
        "text": card.markdown,
    });
    if let Ok(mut line) = serde_json::to_string(&entry) {
        use std::io::Write;
        line.push('\n');
        // Rotate once the JSONL log exceeds 20 MB so disk usage stays bounded.
        if let Ok(md) = std::fs::metadata(&path) {
            if md.len() >= MAX_ACTIVITY_LOG_BYTES {
                let rotated = path.with_extension("jsonl.1");
                let _ = std::fs::rename(&path, rotated);
            }
        }
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        if let Ok(mut file) = opts.open(&path) {
            let _ = file.write_all(line.as_bytes());
        }
    }
}

fn settings_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("computer-hud")
        .join("settings.json")
}

/// Applies idempotent schema migrations (v1 -> v2 -> v3 -> v4) and startup safety resets
/// to a loaded `AppSettings` instance. Returns `true` if any field was modified.
pub fn migrate_settings_in_place(settings: &mut AppSettings, has_openai_key: bool) -> bool {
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
            settings.stt.model = DEFAULT_WHISPER_MODEL_ID.to_string();
        }
        settings.settings_version = 3;
        dirty = true;
    }

    // One-time migration for v4: switch the default Anchor Pill local model from external
    // Ollama (`qwen2.5:3b`) over to the zero-dependency bundled Metal GGUF engine.
    if settings.settings_version < 4 {
        let is_old_default = settings.anchor_pill.local_model.provider == shared_types::ProviderKind::Ollama
            && settings.anchor_pill.local_model.model.trim() == "qwen2.5:3b";
        if is_old_default {
            settings.anchor_pill.local_model = shared_types::default_anchor_local_model();
        }
        settings.settings_version = 4;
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

fn load_settings(secrets: &SecretStore) -> AppSettings {
    let path = settings_path();
    let had_file = path.exists();
    let mut settings = std::fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str::<AppSettings>(&s).ok())
        .unwrap_or_default();
    let has_openai_key = secrets.get_key("openai").is_some()
        || secrets.get_key("openai_compatible").is_some();
    let dirty = migrate_settings_in_place(&mut settings, has_openai_key);

    if dirty && had_file {
        let _ = save_settings(&settings);
    }
    settings
}

static SETTINGS_IO_LOCK: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();

fn save_settings_unlocked(settings: &AppSettings) -> Result<()> {
    let path = settings_path();
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("settings path has no parent directory"))?;
    std::fs::create_dir_all(parent)?;
    let json = serde_json::to_string_pretty(settings)?;
    let tmp_path = parent.join(format!(".settings-{}.json.tmp", uuid::Uuid::new_v4()));
    let write_res = (|| -> Result<()> {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        file.write_all(json.as_bytes())?;
        file.sync_all()?;
        std::fs::rename(&tmp_path, &path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

fn save_settings(settings: &AppSettings) -> Result<()> {
    let _io_guard = SETTINGS_IO_LOCK.get_or_init(|| Mutex::new(())).lock();
    save_settings_unlocked(settings)
}

/// Persists the *latest* in-memory `AppSettings` under `SETTINGS_IO_LOCK` so rapid concurrent
/// hotkey toggles or settings edits can never clobber `settings.json` out of order.
fn spawn_save_settings(settings_lock: Arc<RwLock<AppSettings>>) {
    tauri::async_runtime::spawn_blocking(move || {
        let _io_guard = SETTINGS_IO_LOCK.get_or_init(|| Mutex::new(())).lock();
        let latest = settings_lock.read().clone();
        if let Err(err) = save_settings_unlocked(&latest) {
            tracing::warn!(%err, "failed to persist settings.json");
        }
    });
}

fn scrub_window_if_redacted(
    mut win: shared_types::ActiveWindowInfo,
    privacy: &shared_types::PrivacyConfig,
) -> (shared_types::ActiveWindowInfo, Option<String>) {
    let reason = context_engine::PrivacyGuard::check(&win, privacy);
    if reason.is_some() {
        win.window_title.clear();
        win.url = None;
        win.context_label = None;
        win.context_key = None;
    }
    (win, reason)
}

#[cfg(target_os = "macos")]
const PASTE_SHORTCUT_LABEL: &str = "⌘V";
#[cfg(not(target_os = "macos"))]
const PASTE_SHORTCUT_LABEL: &str = "Ctrl+V";

#[cfg(target_os = "macos")]
const AUTO_PASTE_FALLBACK_HINT: &str = "enable Accessibility for auto-paste";
#[cfg(target_os = "windows")]
const AUTO_PASTE_FALLBACK_HINT: &str = "target window may be elevated for auto-paste";
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
const AUTO_PASTE_FALLBACK_HINT: &str =
    "install xdotool (X11) or wtype/ydotool (Wayland) for auto-paste";

#[cfg(target_os = "macos")]
const LIVE_TYPING_FALLBACK_HINT: &str = "enable Accessibility for live typing";
#[cfg(target_os = "windows")]
const LIVE_TYPING_FALLBACK_HINT: &str = "target window may be elevated for live typing";
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
const LIVE_TYPING_FALLBACK_HINT: &str =
    "install xdotool (X11) or wtype/ydotool (Wayland) for live typing";

const MAIN_TRAY_ID: &str = "main-tray";

fn apply_window_platform_flags(app: &AppHandle, window: &WebviewWindow, settings: &AppSettings) {
    let _ = window.set_always_on_top(true);
    let _ = window.set_ignore_cursor_events(settings.click_through);
    let _ = window.set_content_protected(settings.exclude_from_capture);

    #[cfg(target_os = "macos")]
    {
        if let Ok(ns_win) = window.ns_window() {
            unsafe {
                configure_hud_window(ns_win, settings.exclude_from_capture, true);
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        let _ = window.set_skip_taskbar(true);
        if let Ok(hwnd) = window.hwnd() {
            unsafe {
                configure_hud_window(
                    hwnd.0 as *mut std::ffi::c_void,
                    settings.exclude_from_capture,
                    true,
                );
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        let _ = window.set_skip_taskbar(true);
        let _ = window.set_visible_on_all_workspaces(true);
    }

    if let Some(tray) = app.tray_by_id(MAIN_TRAY_ID) {
        let _ = tray.set_visible(!settings.exclude_from_capture);
    }

    crate::anchor_pill::configure_anchor_pill_window(app, settings.exclude_from_capture);
}

fn collect_now(
    state: &AppState,
    force_capture: bool,
) -> Result<(ContextSnapshot, Option<CapturedFrame>, bool)> {
    let (privacy, enable_ocr) = {
        let s = state.settings.read();
        (s.privacy.clone(), s.enable_ocr)
    };
    let inspector = DefaultWindowInspector;
    let capturer = DefaultScreenCapturer {
        max_dimension: if force_capture { 2048 } else { 1440 },
        jpeg_quality: if force_capture { 90 } else { 76 },
        snapshot_dir: state.store.frames_dir().to_path_buf(),
        // Bounded disk eviction is managed by ContextStore::prune() so pinned sessions survive.
        max_saved_files: usize::MAX,
    };
    let ocr = DefaultOcrEngine;
    let detector = ChangeDetector::default();
    let res = collect_context_snapshot(
        &inspector,
        &capturer,
        &ocr,
        &privacy,
        &state.store,
        &detector,
        enable_ocr,
        force_capture,
    )?;
    if res.changed {
        let _ = state
            .events_tx
            .send(HudEvent::ContextChanged(Box::new(res.snapshot.clone())));
        let _ = crate::dashcam::emit_dashcam_status(state);
    }
    Ok((res.snapshot, res.frame, res.changed))
}

async fn copy_text_to_clipboard(text: &str) -> Result<()> {
    {
        let owned = text.to_string();
        let copied_native = tokio::task::spawn_blocking(move || {
            perception::copy_text_to_clipboard_native(&owned)
        })
        .await
        .unwrap_or(false);
        if copied_native {
            return Ok(());
        }
    }

    use std::process::Stdio;
    use tokio::io::AsyncWriteExt;

    #[cfg(target_os = "macos")]
    let mut cmd = tokio::process::Command::new("pbcopy");

    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = tokio::process::Command::new("clip");
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        c
    };

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let mut cmd = {
        let use_wayland = std::env::var_os("WAYLAND_DISPLAY")
            .map(|v| !v.is_empty())
            .unwrap_or(false);
        if use_wayland {
            tokio::process::Command::new("wl-copy")
        } else {
            let mut c = tokio::process::Command::new("xclip");
            c.args(["-selection", "clipboard"]);
            c
        }
    };

    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;

    let payload = text.as_bytes();
    let status = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(payload).await?;
            stdin.shutdown().await?;
        }
        child.wait().await
    })
    .await
    .map_err(|_| anyhow::anyhow!("clipboard helper timed out"))??;

    if !status.success() {
        return Err(anyhow::anyhow!("clipboard helper exited with {status}"));
    }
    Ok(())
}

async fn copy_and_paste_into_focused_app(
    text: &str,
    target_pid: Option<u32>,
    press_enter: bool,
) -> Result<bool> {
    copy_text_to_clipboard(text).await?;
    let pasted = tokio::task::spawn_blocking(move || {
        paste_into_focused_app(target_pid, press_enter)
    })
    .await
    .unwrap_or(false);
    Ok(pasted)
}

fn format_focused_paste_payload(prompt_text: &str) -> String {
    prompt_text.trim().to_string()
}

fn resolve_preset(settings: &AppSettings, preset_override: Option<&str>) -> (String, String, String) {
    let target_id = preset_override.unwrap_or(&settings.active_preset_id);
    if let Some(p) = settings.presets.iter().find(|p| p.id == target_id) {
        (
            p.name.clone(),
            p.system_prompt.clone(),
            p.default_user_prompt.clone(),
        )
    } else {
        (
            "HUD Assistant".to_string(),
            "You are a concise, real-time on-screen assistant.".to_string(),
            "Explain or answer what is currently on my screen.".to_string(),
        )
    }
}

pub fn format_transcript_for_prompt(transcripts: &[TranscriptSegment], max_chars: usize) -> String {
    if transcripts.is_empty() {
        return String::new();
    }
    let mut kept_rev: Vec<String> = Vec::with_capacity(transcripts.len());
    let mut used = 0usize;
    for t in transcripts.iter().rev() {
        let who = t.display_speaker();
        let line = format!("- **{who}:** {}", t.text.trim());
        let line_len = line.len() + 1;
        if used + line_len > max_chars && !kept_rev.is_empty() {
            break;
        }
        used += line_len;
        kept_rev.push(line);
    }
    kept_rev.reverse();
    kept_rev.join("\n")
}

pub fn format_flagged_excerpts(flagged: &[String]) -> Option<String> {
    let items: Vec<String> = flagged
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .enumerate()
        .map(|(i, s)| format!("{}. \"{}\"", i + 1, s))
        .collect();
    if items.is_empty() {
        None
    } else {
        Some(items.join("\n"))
    }
}

fn spawn_route_prompt(
    state: AppState,
    user_prompt: Option<String>,
    preset_override: Option<String>,
    target_override: Option<AgentTargetKind>,
    card_title_override: Option<String>,
    source_label: String,
) {
    spawn_route_prompt_with_capture(
        state,
        user_prompt,
        preset_override,
        target_override,
        card_title_override,
        source_label,
        None,
        Vec::new(),
        None,
    );
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct AgentBriefSummary {
    brief: String,
    decision: ContextDecision,
    screenshot_path: Option<String>,
}

fn agent_target_dedup_key(target: &AgentTargetConfig) -> String {
    match target.kind {
        AgentTargetKind::OrcaTerminal => format!(
            "orca:{}",
            target.orca_terminal_handle.as_deref().unwrap_or("default")
        ),
        AgentTargetKind::TmuxPane => {
            format!("tmux:{}", target.tmux_target.as_deref().unwrap_or("default"))
        }
        AgentTargetKind::ActiveTerminal => format!(
            "term:{}",
            target.terminal_app_name.as_deref().unwrap_or("default")
        ),
        AgentTargetKind::ManagedAntigravity => format!(
            "agy:{}",
            target.antigravity_project_id.as_deref().unwrap_or("default")
        ),
        _ => "clipboard".to_string(),
    }
}

fn build_context_route_input(
    state: &AppState,
    prompt: &str,
    flagged_count: usize,
    target_key: &str,
    user_override: Option<ContextOverride>,
) -> ContextRouteInput {
    let now_ms = state.app_boot_instant.elapsed().as_millis() as u64;
    let settings = state.settings.read().clone();
    let route = crate::tools::compute_tool_route_state(state);
    let hud_mode = if route.dictate_ready
        && settings.active_target.kind == AgentTargetKind::FocusedAppPaste
    {
        "input".to_string()
    } else if route.scenario == context_engine::HudScenario::Meeting {
        "call".to_string()
    } else {
        "ask".to_string()
    };
    let focused_window = state.focused_window.read().clone();
    let recent_windows = state.recent_windows.lock().list();
    let recent_transcripts = state.store.recent_transcripts(3);
    let has_transcripts = !recent_transcripts.is_empty();
    let transcript_tail = recent_transcripts
        .first()
        .map(|t| t.text.clone());
    let last_sent = state.sent_context_tracker.lock().get(target_key).cloned();
    let latest_snap = state.store.latest_snapshot();
    let screen_changed_since_last_send = match (last_sent.as_ref(), latest_snap.as_ref()) {
        (Some(prev), Some(snap)) => {
            let cur_key = window_context_key(&snap.window);
            if cur_key != prev.window_key {
                true
            } else {
                match (prev.image_hash, snap.image_hash) {
                    (Some(a), Some(b)) => (a ^ b).count_ones() >= 5,
                    _ => true,
                }
            }
        }
        _ => true,
    };

    let open_agent_sessions = settings
        .active_target
        .orca_terminal_label
        .clone()
        .into_iter()
        .collect();

    ContextRouteInput {
        prompt: prompt.to_string(),
        hud_mode,
        focused_window,
        recent_windows,
        now_ms,
        flagged_count,
        has_transcripts,
        transcript_tail,
        open_agent_sessions,
        last_sent,
        screen_changed_since_last_send,
        user_override,
    }
}

async fn resolve_local_context_decision(
    state: &AppState,
    prompt: &str,
    flagged_count: usize,
    target_key: &str,
    user_override: Option<ContextOverride>,
) -> ContextDecision {
    let input = build_context_route_input(state, prompt, flagged_count, target_key, user_override);
    let local = route_context_local(&input);
    if !local.ambiguous {
        return local;
    }
    let watcher = state.settings.read().watcher_model.clone();
    if watcher.provider == shared_types::ProviderKind::Ollama {
        return refine_decision_with_ollama(
            watcher.base_url.as_deref(),
            &watcher.model,
            &input,
            &local,
            350,
        )
        .await;
    }
    local
}

async fn assemble_routed_agent_brief(
    state: &AppState,
    prompt: &str,
    flagged_excerpts: &[String],
    target_key: &str,
    decision: &ContextDecision,
    include_screenshot_setting: bool,
    fallback_snapshot: Option<&ContextSnapshot>,
) -> (String, Option<String>, Option<shared_types::ActiveWindowInfo>) {
    let chosen_win: Option<shared_types::ActiveWindowInfo> = match &decision.window {
        ContextWindowChoice::None => None,
        ContextWindowChoice::Hud => Some(shared_types::ActiveWindowInfo {
            app_name: "Computer HUD".to_string(),
            window_title: if state.settings.read().active_target.kind == AgentTargetKind::FocusedAppPaste {
                "Input Mode".to_string()
            } else if state.call_mode_active.load(Ordering::Relaxed)
                && crate::tools::compute_tool_route_state(state).scenario
                    == context_engine::HudScenario::Meeting
            {
                "Record Mode".to_string()
            } else {
                "Ask Mode".to_string()
            },
            pid: Some(std::process::id()),
            ..Default::default()
        }),
        ContextWindowChoice::Focused => state
            .focused_window
            .read()
            .clone()
            .or_else(|| fallback_snapshot.map(|s| s.window.clone())),
        ContextWindowChoice::Recent { window_id } => state
            .recent_windows
            .lock()
            .find_by_id(window_id)
            .map(|e| e.window.clone())
            .or_else(|| state.focused_window.read().clone()),
    };

    let want_screenshot = decision.attach_screenshot && include_screenshot_setting;
    let mut screenshot_path: Option<String> = None;
    let mut captured_hash: Option<u64> = None;

    if want_screenshot {
        if let Some(target_win) = chosen_win.clone() {
            let is_hud = matches!(decision.window, ContextWindowChoice::Hud);
            let is_recent = matches!(decision.window, ContextWindowChoice::Recent { .. });
            let cap_res = tokio::task::spawn_blocking(move || {
                let capturer = DefaultScreenCapturer::default();
                let pid = target_win.pid;
                let app = Some(target_win.app_name.as_str());
                let title = Some(target_win.window_title.as_str());
                capturer
                    .capture_target_window(pid, app, title)
                    .or_else(|_| {
                        if is_hud || is_recent {
                            Err(anyhow::anyhow!("target window capture unavailable"))
                        } else {
                            perception::ScreenCapturer::capture_active(&capturer, Some(&target_win))
                        }
                    })
            })
            .await;

            if let Ok(Ok(frame)) = cap_res {
                screenshot_path = frame.saved_path;
                captured_hash = Some(frame.image_hash);
            }
        }
        if screenshot_path.is_none() {
            screenshot_path = fallback_snapshot.and_then(|s| s.screenshot_path.clone());
            captured_hash = captured_hash.or_else(|| fallback_snapshot.and_then(|s| s.image_hash));
        }
    }

    let transcript_block = match decision.transcript {
        TranscriptAttachment::None | TranscriptAttachment::Flagged => None,
        TranscriptAttachment::Recent => {
            let mut segs = state.store.recent_transcripts(16);
            segs.reverse();
            let txt = format_transcript_for_prompt(&segs, 3_500);
            (!txt.is_empty()).then_some(txt)
        }
        TranscriptAttachment::Full => {
            let mut segs = state.store.recent_transcripts(120);
            segs.reverse();
            let txt = format_transcript_for_prompt(&segs, 16_000);
            (!txt.is_empty()).then_some(txt)
        }
    };

    let flags_slice: &[String] = match decision.transcript {
        TranscriptAttachment::Flagged | TranscriptAttachment::Full | TranscriptAttachment::Recent
            if !flagged_excerpts.is_empty() =>
        {
            flagged_excerpts
        }
        _ => &[],
    };

    let json_path = state.store.latest_json_path();
    let brief = format_agent_brief(
        prompt,
        &AgentBriefOptions {
            app_name: chosen_win.as_ref().map(|w| w.app_name.as_str()),
            window_title: chosen_win.as_ref().map(|w| w.window_title.as_str()),
            url: chosen_win.as_ref().and_then(|w| w.url.as_deref()),
            context_label: chosen_win.as_ref().and_then(|w| w.context_label.as_deref()),
            screenshot_path: screenshot_path.as_deref(),
            context_json_path: decision.attach_context_json.then_some(json_path.as_path()),
            flagged_excerpts: flags_slice,
            transcript_block: transcript_block.as_deref(),
            include_page_header: decision.attach_page_header,
        },
    );

    if let Some(win) = chosen_win.as_ref() {
        let win_key = if matches!(decision.window, ContextWindowChoice::Hud) {
            "computer-hud::self".to_string()
        } else {
            window_context_key(win)
        };
        let now_ms = state.app_boot_instant.elapsed().as_millis() as u64;
        state.sent_context_tracker.lock().record(
            target_key,
            SentContextRecord {
                window_key: win_key,
                sent_at_ms: now_ms,
                image_hash: captured_hash,
                had_screenshot: screenshot_path.is_some(),
            },
        );
    }

    (brief, screenshot_path, chosen_win)
}

fn format_auto_context_subtitle_badge(
    decision: &ContextDecision,
    screenshot_path: Option<&str>,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(label) = decision.window_label.as_deref() {
        parts.push(label.to_string());
    }
    if screenshot_path.is_some() {
        parts.push("Snap".to_string());
    }
    if decision.transcript == TranscriptAttachment::Flagged {
        parts.push("Flagged".to_string());
    } else if matches!(
        decision.transcript,
        TranscriptAttachment::Recent | TranscriptAttachment::Full
    ) {
        parts.push("Transcript".to_string());
    }
    if parts.is_empty() {
        "Context".to_string()
    } else {
        parts.join(" · ")
    }
}

fn is_manual_context_already_attached_for_session(
    manual_session_gen: u64,
    session_gen: Option<u64>,
) -> bool {
    session_gen.is_some_and(|g| g != 0 && manual_session_gen == g)
}

/// Evaluates our 100% local progressive context router for Input mode (`⌥1` live dictation / paste).
/// Returns `Some((trailer, decision, screenshot_path))` ONLY when:
/// 1. `settings.input_context_mode` allows this focused app (`CodingApps` = IDEs/terminals/AI web apps, `Always` = any app, `Off` = disabled), AND
/// 2. Context was not already manually attached (`⌥S`) for this exact voice session, AND
/// 3. The dictated text actually warrants context (HUD self-reference, recent window match, visual/UI cues, or explicit transcript reference).
async fn maybe_build_input_context_trailer(
    state: &AppState,
    target_win: &shared_types::ActiveWindowInfo,
    dictated_text: &str,
    session_gen: Option<u64>,
) -> Option<(String, ContextDecision, Option<String>)> {
    let mode = state.settings.read().input_context_mode;
    match mode {
        InputContextMode::Off => return None,
        InputContextMode::CodingApps => {
            if !is_coding_agent_input_window(target_win) {
                return None;
            }
        }
        InputContextMode::Always => {}
    }

    let trimmed = dictated_text.trim();
    if trimmed.is_empty() {
        return None;
    }

    if is_manual_context_already_attached_for_session(
        state.manual_context_session_gen.load(Ordering::SeqCst),
        session_gen,
    ) {
        return None;
    }

    let dedup_key = format!("input:{}", window_context_key(target_win));
    let mut decision =
        resolve_local_context_decision(state, trimmed, 0, &dedup_key, None).await;

    let wants_anything = decision.attach_page_header
        || decision.attach_screenshot
        || decision.transcript != TranscriptAttachment::None;
    if !wants_anything {
        return None;
    }

    // Keep inline Input trailers crisp and low-noise: omit the `Details: .../latest.json` pointer
    // so the pasted prompt carries only App/URL/Screenshot (plus optional transcript excerpts).
    decision.attach_context_json = false;

    let (trailer_raw, screenshot_path, _) = assemble_routed_agent_brief(
        state,
        "",
        &[],
        &dedup_key,
        &decision,
        true,
        None,
    )
    .await;

    let trailer = trailer_raw.trim().to_string();
    if trailer.is_empty() {
        return None;
    }

    Some((trailer, decision, screenshot_path))
}

#[allow(clippy::too_many_arguments)]
fn spawn_route_prompt_with_capture(
    state: AppState,
    user_prompt: Option<String>,
    preset_override: Option<String>,
    target_override: Option<AgentTargetKind>,
    card_title_override: Option<String>,
    source_label: String,
    prefetched_capture: Option<(ContextSnapshot, Option<CapturedFrame>)>,
    flagged_excerpts: Vec<String>,
    context_override: Option<ContextOverride>,
) {
    // Abort any previous in-flight streaming request cleanly and clear any stale streaming card.
    // Hold `task_slot.lock()` across take+abort+spawn+store so concurrent callers cannot leak a task.
    let task_slot = state.active_stream_task.clone();
    let mut slot_guard = task_slot.lock();
    if let Some(prev) = slot_guard.take() {
        prev.abort();
    }
    state.finish_streaming_feed_cards();

    let handle = tauri::async_runtime::spawn(async move {
        let settings = state.settings.read().clone();
        let in_call = state.call_mode_active.load(Ordering::Relaxed);
        let has_call_transcript = !state.store.recent_transcripts(1).is_empty()
            || !flagged_excerpts.is_empty();
        let is_voice_dictation = source_label == "voice";
        let explicit_prompt = user_prompt
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let is_record_qa =
            !is_voice_dictation && in_call && has_call_transcript && preset_override.is_none() && explicit_prompt.is_some();
        let effective_preset = preset_override
            .as_deref()
            .or(if is_record_qa { Some("call-copilot") } else { None });
        let (preset_name, preset_system_prompt, default_prompt) =
            resolve_preset(&settings, effective_preset);
        let system_prompt = if is_record_qa {
            "You are a sharp, accurate assistant analyzing a live audio recording transcript (and optional visible screen context) inside a floating desktop HUD. Answer the user's question directly and concisely using the recording transcript. Pay special attention to any [Flagged Moments / Phrases by User] when relevant. Reference speakers (Them / You) or exact quotes when helpful. Format in clean, scannable markdown and never fabricate details not present in the transcript or screen.".to_string()
        } else {
            preset_system_prompt
        };
        let prompt_text = explicit_prompt.clone().unwrap_or(default_prompt);

        let mut target_cfg: AgentTargetConfig = settings.active_target.clone();
        if let Some(override_kind) = target_override {
            target_cfg.kind = override_kind;
        } else if is_voice_dictation
            && matches!(
                target_cfg.kind,
                AgentTargetKind::DirectVlm | AgentTargetKind::FocusedAppPaste
            )
        {
            // Per-app voice routing: Type directly into coding/selected apps, or Ask HUD with
            // automatic screenshot + URL + OCR page context when browsing (e.g. Chrome).
            target_cfg.kind = if should_voice_dictate_to_focused_app(&state) {
                AgentTargetKind::FocusedAppPaste
            } else {
                AgentTargetKind::DirectVlm
            };
        } else if !is_voice_dictation
            && matches!(
                target_cfg.kind,
                AgentTargetKind::FocusedAppPaste | AgentTargetKind::FocusedAppAiDraft
            )
        {
            // Typed HUD PromptBar questions / Ask Screen hotkey always answer inside the HUD
            // rather than pasting the user's own question into the focused app.
            target_cfg.kind = AgentTargetKind::DirectVlm;
        }

        let card_title = card_title_override.unwrap_or_else(|| match target_cfg.kind {
            AgentTargetKind::DirectVlm if is_record_qa => {
                format!("Record · Q&A ({})", settings.primary_model.model)
            }
            AgentTargetKind::DirectVlm => format!("{preset_name} · {}", settings.primary_model.model),
            AgentTargetKind::FocusedAppPaste => "Dictated to App".to_string(),
            AgentTargetKind::FocusedAppAiDraft => {
                format!("AI Draft → Input · {}", settings.primary_model.model)
            }
            AgentTargetKind::OrcaTerminal => "Sent to Live Orca Agent".to_string(),
            AgentTargetKind::TmuxPane => "Sent to tmux Agent".to_string(),
            AgentTargetKind::ActiveTerminal => "Sent to Terminal Agent".to_string(),
            AgentTargetKind::ManagedAntigravity => "Managed Antigravity Agent".to_string(),
        });

        // Fast-path: pure speech-to-text / direct text paste into the focused app.
        // Skips screenshot capture, Vision OCR, AX text extraction, and LLM calls completely.
        if target_cfg.kind == AgentTargetKind::FocusedAppPaste {
            let Some(raw_text) = explicit_prompt else {
                state.upsert_card(HudCard::new(
                    card_title,
                    None,
                    "Hold **⌥Space** and speak (or type text below) to paste into your focused input.".to_string(),
                    source_label,
                    HudCardStatus::Info,
                ));
                return;
            };
            let payload = format_focused_paste_payload(&raw_text);
            let card = state.upsert_card(HudCard::new(
                card_title,
                None,
                String::new(),
                source_label,
                HudCardStatus::Streaming,
            ));
            let card_id = card.id.clone();

            let target_win = tokio::task::spawn_blocking(inspect_focused_window_basic)
                .await
                .unwrap_or_default();
            state.set_card_metadata(
                &card_id,
                build_card_context_metadata(
                    &target_win,
                    Some(&target_cfg),
                    Some(&settings.primary_model.model),
                    None,
                ),
            );
            let app_name = if target_win.app_name.trim().is_empty() {
                "focused app".to_string()
            } else {
                target_win.app_name.clone()
            };

            let mut final_payload = payload.clone();
            let mut pasted_subtitle = format!("Pasted into {app_name}");
            let cur_session_gen = state.voice_session_gen.load(Ordering::SeqCst);
            if let Some((trailer, decision, screenshot_path)) =
                maybe_build_input_context_trailer(&state, &target_win, &payload, Some(cur_session_gen))
                    .await
            {
                if trailer.contains('\n') {
                    final_payload = format!("{payload}\n\n{trailer}");
                } else {
                    final_payload = format!("{payload} {trailer}");
                }
                let badge = format_auto_context_subtitle_badge(
                    &decision,
                    screenshot_path.as_deref(),
                );
                pasted_subtitle = format!("Pasted into {app_name} · +{badge}");
            }

            // Paste clean text into the input box without auto-pressing Enter so the user
            // can review, keep dictating, or submit when ready.
            match copy_and_paste_into_focused_app(&final_payload, target_win.pid, false).await {
                Ok(true) => {
                    state.finish_card_with_details(
                        &card_id,
                        HudCardStatus::Done,
                        Some(final_payload),
                        Some(pasted_subtitle),
                        None,
                        false,
                    );
                }
                Ok(false) => {
                    state.finish_card_with_details(
                        &card_id,
                        HudCardStatus::Info,
                        Some(final_payload),
                        Some(format!(
                            "Copied to clipboard — press {PASTE_SHORTCUT_LABEL} in {app_name} ({AUTO_PASTE_FALLBACK_HINT})"
                        )),
                        None,
                        false,
                    );
                }
                Err(err) => {
                    state.finish_card(
                        &card_id,
                        HudCardStatus::Error,
                        Some(format!("**Paste Error:** {err}")),
                    );
                }
            }
            return;
        }

        let card_source = if in_call && !source_label.starts_with("call:") {
            format!("call:{source_label}")
        } else {
            source_label
        };
        let card = state.upsert_card(HudCard::new(
            card_title,
            Some(prompt_text.clone()),
            String::new(),
            card_source,
            HudCardStatus::Streaming,
        ));
        let card_id = card.id.clone();

        let is_coding_agent_target = matches!(
            target_cfg.kind,
            AgentTargetKind::OrcaTerminal
                | AgentTargetKind::TmuxPane
                | AgentTargetKind::ActiveTerminal
                | AgentTargetKind::ManagedAntigravity
        );

        // Fast progressive path for coding agents: run our 100% local context router first so
        // self-contained prompts skip display capture + OCR completely, and visual/HUD/recent-window
        // prompts capture ONLY the exact target window and send a slim ~50-token pointer-first brief.
        if is_coding_agent_target {
            let dedup_key = agent_target_dedup_key(&target_cfg);
            let decision = resolve_local_context_decision(
                &state,
                &prompt_text,
                flagged_excerpts.len(),
                &dedup_key,
                context_override,
            )
            .await;

            let fallback_snap = prefetched_capture.map(|(s, _)| s);
            let (formatted, screenshot_path, chosen_win) = assemble_routed_agent_brief(
                &state,
                &prompt_text,
                &flagged_excerpts,
                &dedup_key,
                &decision,
                target_cfg.include_screenshot_path,
                fallback_snap.as_ref(),
            )
            .await;

            if let Some(win) = chosen_win.as_ref() {
                state.set_card_metadata(
                    &card_id,
                    build_card_context_metadata(
                        win,
                        Some(&target_cfg),
                        Some(&settings.primary_model.model),
                        if in_call { Some("call") } else { None },
                    ),
                );
            }

            match dispatch_to_adapter(&target_cfg, &formatted).await {
                Ok(summary) => {
                    if target_cfg.kind == AgentTargetKind::ManagedAntigravity {
                        state.finish_card(&card_id, HudCardStatus::Done, Some(summary));
                    } else {
                        let ctx_note = decision
                            .window_label
                            .as_deref()
                            .map(|lbl| {
                                if screenshot_path.is_some() {
                                    format!("**Context:** {lbl} + window screenshot")
                                } else {
                                    format!("**Context:** {lbl} (header only)")
                                }
                            })
                            .unwrap_or_else(|| "**Context:** text only".to_string());
                        let md = format!(
                            "{summary}\n\n> **Prompt:** {prompt_text}\n\n{ctx_note} · *{}*",
                            decision.reason
                        );
                        state.finish_card(&card_id, HudCardStatus::Done, Some(md));
                    }
                }
                Err(err) => state.finish_card(
                    &card_id,
                    HudCardStatus::Error,
                    Some(format!("**Session Bridge Error:** {err}")),
                ),
            }
            return;
        }

        // Reuse prefetched capture from the watcher loop when available (avoids redundant
        // screenshot + AX + Vision OCR on every fired trigger); otherwise capture fresh now.
        let cap_res = if let Some((snap, frame)) = prefetched_capture {
            Ok(Ok((snap, frame, true)))
        } else {
            let state_for_cap = state.clone();
            tokio::task::spawn_blocking(move || collect_now(&state_for_cap, true)).await
        };

        let (snapshot, frame) = match cap_res {
            Ok(Ok((mut snap, mut frame, _))) => {
                if snap.redacted && !in_call {
                    state.finish_card(
                        &card_id,
                        HudCardStatus::Info,
                        Some(format!(
                            "Capture paused by Privacy Guard: {}",
                            snap.redaction_reason
                                .unwrap_or_else(|| "blocked window".to_string())
                        )),
                    );
                    return;
                }
                if snap.redacted && in_call {
                    // In Call Mode, still answer from the live call transcript while omitting redacted screen data.
                    snap.combined_text.clear();
                    frame = None;
                }
                (snap, frame)
            }
            Ok(Err(err)) => {
                state.finish_card(
                    &card_id,
                    HudCardStatus::Error,
                    Some(format!("Screen capture failed: {err}")),
                );
                return;
            }
            Err(err) => {
                state.finish_card(
                    &card_id,
                    HudCardStatus::Error,
                    Some(format!("Capture worker error: {err}")),
                );
                return;
            }
        };

        let mut enriched_win = snapshot.window.clone();
        if enriched_win.context_key.is_none() || enriched_win.context_label.is_none() {
            if let Some(cached) = state.focused_window.read().clone() {
                if cached.pid == enriched_win.pid && cached.app_name == enriched_win.app_name {
                    if enriched_win.context_label.is_none() {
                        enriched_win.context_label = cached.context_label;
                    }
                    if enriched_win.context_key.is_none() {
                        enriched_win.context_key = cached.context_key;
                    }
                }
            }
            if enriched_win.context_key.is_none() {
                enriched_win.context_key = Some(window_context_key(&enriched_win));
            }
            if enriched_win.context_label.is_none() {
                let lbl = window_display_label(&enriched_win);
                if !lbl.trim().is_empty() && lbl.trim() != enriched_win.app_name.trim() {
                    enriched_win.context_label = Some(lbl);
                }
            }
        }

        state.set_card_metadata(
            &card_id,
            build_card_context_metadata(
                &enriched_win,
                Some(&target_cfg),
                Some(&settings.primary_model.model),
                if in_call { Some("call") } else { None },
            ),
        );

        match target_cfg.kind {
            AgentTargetKind::DirectVlm => {
                let mut combined_user = prompt_text.clone();
                if !snapshot.combined_text.trim().is_empty() {
                    combined_user.push_str("\n\n[Observed Screen Context]\n");
                    combined_user.push_str(&snapshot.combined_text);
                }
                if in_call {
                    if let Some(flagged_block) = format_flagged_excerpts(&flagged_excerpts) {
                        combined_user.push_str("\n\n[Flagged Moments / Phrases by User]\n");
                        combined_user.push_str(&flagged_block);
                    }
                    let mut call_transcripts = state.store.recent_transcripts(120);
                    call_transcripts.reverse(); // chronological: oldest -> newest
                    let formatted = format_transcript_for_prompt(&call_transcripts, 16_000);
                    if !formatted.is_empty() {
                        combined_user.push_str("\n\n[Recording Transcript (oldest → newest)]\n");
                        combined_user.push_str(&formatted);
                    }
                } else if !snapshot.recent_transcripts.is_empty() {
                    let transcript_lines: Vec<String> = snapshot
                        .recent_transcripts
                        .iter()
                        .take(5)
                        .rev()
                        .map(|t| format!("- {:?}: {}", t.speaker, t.text))
                        .collect();
                    combined_user.push_str("\n\n[Recent Voice Context (oldest → newest)]\n");
                    combined_user.push_str(&transcript_lines.join("\n"));
                }
                // Fast (<5 ms) local FTS5 + time-aware Dashcam memory retrieval for cross-app/past recall.
                let retrieved = retrieve_dashcam_context(&state.store, &prompt_text, 2800);
                if let Some(mem_block) = retrieved.formatted_block {
                    combined_user.push_str("\n\n");
                    combined_user.push_str(&mem_block);
                }

                let (image_base64, image_mime) = if let Some(f) = frame {
                    tokio::task::spawn_blocking(move || (Some(f.to_base64()), f.mime_type))
                        .await
                        .unwrap_or_else(|_| (None, "image/jpeg".to_string()))
                } else {
                    (None, "image/jpeg".to_string())
                };
                let effective_system_prompt = if image_base64.is_some() {
                    format!(
                        "{system_prompt}\n\nA live screenshot of the user's currently focused screen is attached directly to this message along with extracted screen text (OCR/AX/URL). Use the attached screenshot and screen text directly to answer what is visible on screen — never claim you cannot see the screen or current page."
                    )
                } else {
                    system_prompt
                };
                let msg = VisionMessage {
                    system_prompt: effective_system_prompt,
                    user_text: combined_user,
                    image_base64,
                    image_mime,
                };

                let api_key = state
                    .secrets
                    .get_for_provider(&settings.primary_model.provider);
                let requires_key = matches!(
                    settings.primary_model.provider,
                    shared_types::ProviderKind::OpenAi
                        | shared_types::ProviderKind::Anthropic
                        | shared_types::ProviderKind::Gemini
                );
                if requires_key && api_key.as_deref().map(str::trim).unwrap_or("").is_empty() {
                    let msg = format!(
                        "No API key configured for **{:?}** (`{}`).\n\n**Two ways to use Computer HUD right now:**\n1. **Zero API Keys (Recommended):** Click the **Target pill** in the top-left and pick a live **Orca Antigravity / Claude / Codex** session to send your voice & screen straight to your coding agent.\n2. **Direct HUD Answers:** Open **Settings → Models** and add an OpenAI, Anthropic, or Gemini key (or switch to local **Ollama**).",
                        settings.primary_model.provider, settings.primary_model.model
                    );
                    state.finish_card(&card_id, HudCardStatus::Info, Some(msg));
                    return;
                }

                let state_delta = state.clone();
                let cid_delta = card_id.clone();

                match stream_completion(
                    &settings.primary_model,
                    api_key.as_deref(),
                    &msg,
                    move |delta| {
                        state_delta.append_card_delta(&cid_delta, delta);
                    },
                )
                .await
                {
                    Ok(_) => state.finish_card(&card_id, HudCardStatus::Done, None),
                    Err(err) => state.finish_card(
                        &card_id,
                        HudCardStatus::Error,
                        Some(format!("**Model Error:** {err}")),
                    ),
                }
            }
            AgentTargetKind::FocusedAppPaste => {
                unreachable!("FocusedAppPaste is handled before screen capture")
            }
            AgentTargetKind::FocusedAppAiDraft => {
                let mut combined_user = prompt_text.clone();
                if !snapshot.combined_text.trim().is_empty() {
                    combined_user.push_str("\n\n[Observed Screen Context]\n");
                    combined_user.push_str(&snapshot.combined_text);
                }

                let draft_system = "You are a coding and writing copilot drafting text to be pasted directly into the user's currently focused input field (IDE, PR review, chat, or browser). Return ONLY the exact text, code, or reply to paste — no preamble, no meta-commentary, and no wrapper explanations unless the user asked for them.".to_string();
                let (image_base64, image_mime) = if let Some(f) = frame {
                    tokio::task::spawn_blocking(move || (Some(f.to_base64()), f.mime_type))
                        .await
                        .unwrap_or_else(|_| (None, "image/jpeg".to_string()))
                } else {
                    (None, "image/jpeg".to_string())
                };
                let msg = VisionMessage {
                    system_prompt: draft_system,
                    user_text: combined_user,
                    image_base64,
                    image_mime,
                };

                let api_key = state
                    .secrets
                    .get_for_provider(&settings.primary_model.provider);
                let requires_key = matches!(
                    settings.primary_model.provider,
                    shared_types::ProviderKind::OpenAi
                        | shared_types::ProviderKind::Anthropic
                        | shared_types::ProviderKind::Gemini
                );
                if requires_key && api_key.as_deref().map(str::trim).unwrap_or("").is_empty() {
                    state.finish_card(
                        &card_id,
                        HudCardStatus::Info,
                        Some(format!(
                            "No API key configured for **{:?}** (`{}`). Add a key in **Settings → Models**, or switch target to **Focused Input (Voice + Screen)** for zero-API-key pasting.",
                            settings.primary_model.provider, settings.primary_model.model
                        )),
                    );
                    return;
                }

                let state_delta = state.clone();
                let cid_delta = card_id.clone();
                let draft_buf = Arc::new(Mutex::new(String::new()));
                let draft_collector = draft_buf.clone();

                match stream_completion(
                    &settings.primary_model,
                    api_key.as_deref(),
                    &msg,
                    move |delta| {
                        draft_collector.lock().push_str(delta);
                        state_delta.append_card_delta(&cid_delta, delta);
                    },
                )
                .await
                {
                    Ok(_) => {
                        let final_draft = draft_buf.lock().trim().to_string();
                        let app_name = if snapshot.window.app_name.trim().is_empty() {
                            "focused app".to_string()
                        } else {
                            snapshot.window.app_name.clone()
                        };
                        let footer = if final_draft.is_empty() {
                            String::new()
                        } else {
                            match copy_and_paste_into_focused_app(
                                &final_draft,
                                snapshot.window.pid,
                                target_cfg.auto_submit,
                            )
                            .await
                            {
                                Ok(true) => format!("\n\n---\n*Pasted into **{app_name}**.*"),
                                Ok(false) => format!(
                                    "\n\n---\n*Copied to clipboard — press **{PASTE_SHORTCUT_LABEL}** in **{app_name}** ({AUTO_PASTE_FALLBACK_HINT}).*"
                                ),
                                Err(err) => format!("\n\n---\n*Paste warning: {err}*"),
                            }
                        };
                        if !footer.is_empty() {
                            state.append_card_delta(&card_id, &footer);
                        }
                        state.finish_card(&card_id, HudCardStatus::Done, None);
                    }
                    Err(err) => state.finish_card(
                        &card_id,
                        HudCardStatus::Error,
                        Some(format!("**Model Error:** {err}")),
                    ),
                }
            }
            AgentTargetKind::OrcaTerminal
            | AgentTargetKind::TmuxPane
            | AgentTargetKind::ActiveTerminal
            | AgentTargetKind::ManagedAntigravity => {
                unreachable!("coding agent targets are routed via local progressive brief above")
            }
        }
    });

    *slot_guard = Some(handle);
}

fn build_active_whisper_prompt(
    state: &AppState,
    stt_cfg: &SttConfig,
) -> (Option<String>, Vec<String>) {
    let screen_terms = if stt_cfg.use_screen_context_prompt {
        let mut terms = Vec::new();
        let mut seen = std::collections::HashSet::new();
        // Always check the live focused window's `context_label` / `window_title` first so
        // `use_screen_context_prompt` still provides workspace/repo/thread domain terms even when
        // periodic screen Watching is off (honoring privacy blocked apps).
        let focused = state.focused_window.read().clone();
        let is_blocked = focused.as_ref().is_some_and(|win| {
            let blocked = &state.settings.read().privacy.blocked_apps;
            let app_lower = win.app_name.to_ascii_lowercase();
            blocked
                .iter()
                .any(|b| !b.trim().is_empty() && app_lower.contains(&b.trim().to_ascii_lowercase()))
        });
        if !is_blocked {
            for t in extract_window_terms(focused.as_ref(), 8) {
                if seen.insert(t.to_ascii_lowercase()) {
                    terms.push(t);
                }
            }
        }
        let snap = state.store.latest_snapshot();
        for t in extract_screen_terms(snap.as_ref(), 8) {
            if terms.len() >= 8 {
                break;
            }
            if seen.insert(t.to_ascii_lowercase()) {
                terms.push(t);
            }
        }
        terms
    } else {
        Vec::new()
    };
    let learned_terms = if stt_cfg.auto_learn_vocabulary {
        state.voice_dataset.top_learned_terms(8)
    } else {
        Vec::new()
    };
    let canonical_vocab = dictation_core::extract_canonical_terms(&stt_cfg.custom_vocabulary);
    let prompt = build_whisper_initial_prompt(&canonical_vocab, &learned_terms, &screen_terms);
    (prompt, screen_terms)
}

/// Confidence-gated few-shot LLM polish for low-confidence accented/ambiguous utterances.
/// Pays 0 ms on clean passes (`avg_token_prob >= 0.68 && min_token_prob >= 0.35`) and always
/// falls back cleanly to `raw_text` on timeout, error, or excessive rewrite divergence.
async fn maybe_smart_polish_transcript(
    state: &AppState,
    stt_cfg: &SttConfig,
    raw_text: &str,
    avg_token_prob: Option<f32>,
    min_token_prob: Option<f32>,
    screen_terms: &[String],
) -> Option<String> {
    if !stt_cfg.smart_polish {
        return None;
    }
    let trimmed = raw_text.trim();
    if trimmed.is_empty() || trimmed.split_whitespace().count() < 2 {
        return None;
    }
    let low_conf = avg_token_prob.is_some_and(|p| p < 0.68)
        || min_token_prob.is_some_and(|p| p < 0.35);
    if !low_conf {
        return None;
    }

    let (mut model_cfg, api_key) = {
        let s = state.settings.read();
        let cfg = if s.use_watcher_model {
            s.watcher_model.clone()
        } else {
            s.primary_model.clone()
        };
        let key = state.secrets.get_for_provider(&cfg.provider);
        (cfg, key)
    };
    let requires_key = matches!(
        model_cfg.provider,
        shared_types::ProviderKind::OpenAi
            | shared_types::ProviderKind::Anthropic
            | shared_types::ProviderKind::Gemini
    );
    if requires_key && api_key.as_deref().map(str::trim).unwrap_or("").is_empty() {
        return None;
    }

    model_cfg.temperature = 0.0;
    model_cfg.max_tokens = 256;

    let examples = state.voice_dataset.recent_correction_examples(8);
    let learned_vocab = state.voice_dataset.top_learned_terms(8);

    let canonical_vocab = dictation_core::extract_canonical_terms(&stt_cfg.custom_vocabulary);
    let mut context_lines = Vec::new();
    let mut vocab_bag: Vec<&str> = Vec::new();
    for t in &canonical_vocab {
        vocab_bag.push(t.as_str());
    }
    for t in screen_terms {
        vocab_bag.push(t.as_str());
    }
    for t in &learned_vocab {
        vocab_bag.push(t.as_str());
    }
    vocab_bag.truncate(20);
    if !vocab_bag.is_empty() {
        context_lines.push(format!("Relevant vocabulary: {}", vocab_bag.join(", ")));
    }
    if !examples.is_empty() {
        let ex_str: Vec<String> = examples
            .iter()
            .map(|e| format!("\"{}\" -> \"{}\"", e.heard, e.intended))
            .collect();
        context_lines.push(format!(
            "Past speech-to-text fixes for this speaker: {}",
            ex_str.join("; ")
        ));
    }

    let user_text = if context_lines.is_empty() {
        format!("Transcript:\n{trimmed}")
    } else {
        format!("{}\n\nTranscript:\n{trimmed}", context_lines.join("\n"))
    };

    let msg = VisionMessage {
        system_prompt: "You fix ONLY obvious speech-to-text / phonetic mishearings using the provided vocabulary and speaker examples. Preserve the speaker's exact meaning, tone, and wording. Do not answer questions, do not add commentary, do not wrap in quotes. Return ONLY the corrected transcript on a single line.".to_string(),
        user_text,
        image_base64: None,
        image_mime: String::new(),
    };

    let reply = match tokio::time::timeout(
        std::time::Duration::from_millis(1600),
        complete_once(&model_cfg, api_key.as_deref(), &msg),
    )
    .await
    {
        Ok(Ok(text)) => text,
        Ok(Err(err)) => {
            tracing::debug!(%err, "smart polish skipped on LLM error");
            return None;
        }
        Err(_) => {
            tracing::debug!("smart polish timed out after 1600ms; keeping raw Whisper transcript");
            return None;
        }
    };

    let cleaned = reply
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .replace('\n', " ");
    let cleaned = cleaned.trim().to_string();
    if cleaned.is_empty() || cleaned == trimmed {
        return None;
    }

    // Safety guardrail: reject runaway LLM responses that drastically alter length.
    let orig_words = trimmed.split_whitespace().count();
    let new_words = cleaned.split_whitespace().count();
    let max_delta = ((orig_words as f32 * 0.45).ceil() as usize).max(2);
    if new_words.abs_diff(orig_words) > max_delta {
        tracing::debug!(
            orig_words,
            new_words,
            "smart polish rejected due to excessive length divergence"
        );
        return None;
    }

    Some(cleaned)
}

#[allow(clippy::too_many_arguments)]
fn spawn_voice_usage_recording(
    state: AppState,
    stt_cfg: SttConfig,
    card_id: Option<String>,
    pcm_16k: Vec<f32>,
    streaming_model: Option<String>,
    final_model: String,
    raw_streaming_text: Option<String>,
    raw_final_text: String,
    polished_text: Option<String>,
    avg_token_prob: Option<f32>,
    min_token_prob: Option<f32>,
    initial_prompt_used: Option<String>,
) {
    let privacy = state.settings.read().privacy.clone();
    let focused_win = state.focused_window.read().clone();
    let latest_snap_redacted = state
        .store
        .latest_snapshot()
        .is_some_and(|s| s.redacted);

    if latest_snap_redacted {
        return;
    }
    if let Some(ref win) = focused_win {
        if context_engine::PrivacyGuard::check(win, &privacy).is_some() {
            return;
        }
    }

    let app_category = focused_win
        .as_ref()
        .map(|w| classify_app_category(&w.app_name, w.bundle_id.as_deref()))
        .unwrap_or("other")
        .to_string();

    tauri::async_runtime::spawn(async move {
        let state_bg = state.clone();
        let save_res = tokio::task::spawn_blocking(move || -> Option<String> {
            // 1. Auto-grow personal vocabulary from high-confidence finalized passes.
            if stt_cfg.auto_learn_vocabulary && avg_token_prob.is_none_or(|p| p >= 0.85) {
                let source_text = polished_text.as_deref().unwrap_or(&raw_final_text);
                let rare = extract_rare_spoken_terms(source_text);
                if !rare.is_empty() {
                    if let Err(err) = state_bg.voice_dataset.record_learned_terms(&rare, 1) {
                        tracing::warn!(%err, "failed to record auto-learned voice terms");
                    }
                }
            }

            // 2. Optionally record 16 kHz WAV + manifest.jsonl entry when opted in locally.
            if stt_cfg.data_collection.mode != VoiceDataCollectionMode::LocalOnly
                || pcm_16k.is_empty()
            {
                return None;
            }
            let speaker_id = if stt_cfg.data_collection.speaker_id.trim().is_empty() {
                "local-user".to_string()
            } else {
                stt_cfg.data_collection.speaker_id.clone()
            };
            match state_bg.voice_dataset.save_clip(NewVoiceClipInput {
                pcm_16k,
                speaker_id,
                language: stt_cfg.language.clone(),
                streaming_model,
                final_model,
                beam_size: stt_cfg.final_pass_beam_size.clamp(1, 5),
                raw_streaming_text,
                raw_final_text,
                polished_text,
                avg_token_prob,
                min_token_prob,
                initial_prompt_used,
                app_category,
                max_storage_mb: stt_cfg.data_collection.max_storage_mb,
            }) {
                Ok(clip_id) => clip_id,
                Err(err) => {
                    tracing::warn!(%err, "failed to save local voice dataset clip");
                    None
                }
            }
        })
        .await;

        if let (Some(cid), Ok(Some(clip_id))) = (card_id, save_res) {
            state.merge_card_metadata_fields(&cid, json!({ "clipId": clip_id }));
        }
    });
}

fn resolve_vad_call_session_id(
    call_mic_active: bool,
    segment_epoch: u64,
    mic_draining_until_epoch: u64,
    active_or_draining_session_id: Option<u64>,
) -> Option<u64> {
    if call_mic_active
        || (mic_draining_until_epoch > 0 && segment_epoch <= mic_draining_until_epoch)
    {
        active_or_draining_session_id
    } else {
        None
    }
}

fn should_abort_mic_on_call_mode_start(allow_auto_mic: bool, call_mic_default_on: bool) -> bool {
    allow_auto_mic && call_mic_default_on
}

fn should_voice_dictate_to_focused_app_for_window(
    state: &AppState,
    window_override: Option<&shared_types::ActiveWindowInfo>,
) -> bool {
    let is_special_non_dictate_target = {
        let s = state.settings.read();
        !matches!(
            s.active_target.kind,
            AgentTargetKind::FocusedAppPaste | AgentTargetKind::DirectVlm
        )
    };
    let route = match window_override {
        Some(win) => crate::tools::compute_tool_route_state_for_window(state, win.clone()),
        None => crate::tools::compute_tool_route_state(state),
    };
    let manual_dictate = state.tool_overrides.read().dictate;
    // Live dictation & hands-free VAD run alongside always-on Dashcam system audio whenever
    // Dictate is armed (unless a meeting window is focused without manual override or an
    // explicit non-dictate agent target is selected).
    if let Some(forced) = manual_dictate {
        forced
    } else if is_special_non_dictate_target {
        false
    } else {
        route.dictate_ready
    }
}

fn should_voice_dictate_to_focused_app(state: &AppState) -> bool {
    should_voice_dictate_to_focused_app_for_window(state, None)
}

fn maybe_start_live_dictation(
    state: &AppState,
    captured_win: Option<shared_types::ActiveWindowInfo>,
    force_activate_target: bool,
    auto_armed: bool,
) -> bool {
    let mut target_win = captured_win
        .or_else(|| state.focused_window.read().clone())
        .unwrap_or_else(inspect_focused_window_basic);
    // Preserve any already-enriched granular context from the background poller when PID/app match.
    if target_win.context_key.is_none() || target_win.context_label.is_none() {
        if let Some(cached) = state.focused_window.read().clone() {
            if cached.pid == target_win.pid && cached.app_name == target_win.app_name {
                if target_win.context_label.is_none() {
                    target_win.context_label = cached.context_label;
                }
                if target_win.context_key.is_none() {
                    target_win.context_key = cached.context_key;
                }
            }
        }
    }

    let (active_target, stt_cfg, primary_model_name) = {
        let dictate_enabled =
            should_voice_dictate_to_focused_app_for_window(state, Some(&target_win));
        let s = state.settings.read();
        if !dictate_enabled || s.stt.provider != SttProviderKind::LocalWhisper {
            return false;
        }
        let mut target_for_meta = s.active_target.clone();
        target_for_meta.kind = AgentTargetKind::FocusedAppPaste;
        (
            target_for_meta,
            s.stt.clone(),
            s.primary_model.model.clone(),
        )
    };

    // Yield the Metal GPU to live dictation immediately across ALL entry points (UI button,
    // ⌥Space hotkey, and Focus-Armed Always-On wake) so background Anchor Pill Qwen inference
    // never slows Pass 1 of Whisper.
    crate::anchor_pill::cancel_inflight_ambient_llm(state);
    // Abort any stale live session cleanly and close its orphaned streaming card.
    // Note: do NOT abort `whisper_preload_task` — it warms the streaming model first, loads
    // Silero/Smart Turn on CPU, and automatically defers heavy primary model loading until idle.
    abort_ask_keyword_listener(state);
    if let Some(prev) = state.live_dictation.lock().take() {
        prev.stop_flag.store(true, Ordering::Relaxed);
        prev.handle.abort();
        let typed = prev.typed_text.lock().clone();
        let prev_card_id = prev.card_id.lock().clone();
        if typed.is_empty() {
            state.dismiss_card(&prev_card_id);
        } else {
            state.finish_card_if_streaming(&prev_card_id, HudCardStatus::Done, Some(typed));
        }
    }
    let initial_display = format_window_context_display(&target_win);
    let initial_pid = target_win.pid;
    let initial_context_key = target_win.context_key.clone();

    let mut initial_card = HudCard::new(
        "Live Dictation",
        Some(format!("Streaming into {initial_display}...")),
        String::new(),
        "live-dictation",
        HudCardStatus::Streaming,
    );
    initial_card.metadata = build_card_context_metadata(
        &target_win,
        Some(&active_target),
        Some(&primary_model_name),
        None,
    );
    let card = state.upsert_card(initial_card);
    let initial_meta = card.metadata.clone();
    let card_id = Arc::new(Mutex::new(card.id.clone()));
    let target_pid = Arc::new(Mutex::new(initial_pid));
    let target_app_name = Arc::new(Mutex::new(initial_display.clone()));
    let target_context_key = Arc::new(Mutex::new(initial_context_key.clone()));
    let user_touched_after_inject = Arc::new(AtomicBool::new(false));

    crate::live_dictation::register_perception_vad();
    let dual_model = is_dual_model_active(&stt_cfg);
    let vad_threshold = stt_cfg.vad_threshold;
    let stop_flag = Arc::new(AtomicBool::new(false));
    let split_episode_requested = Arc::new(AtomicBool::new(false));
    let ask_mode_active = Arc::new(AtomicBool::new(false));
    let send_ask_requested = Arc::new(AtomicBool::new(false));
    let cancel_auto_send_requested = Arc::new(AtomicBool::new(false));
    set_ask_send_hotkey_armed(state, true);
    let typed_text = Arc::new(Mutex::new(String::new()));
    let engine_snapshot = Arc::new(Mutex::new(
        LiveDictationEngine::new(dual_model)
            .with_noise_gate(vad_threshold)
            .with_silero_vad(true),
    ));
    let trace_recorder = Arc::new(Mutex::new(DictationTraceRecorder::new(
        card.id.clone(),
        initial_display.clone(),
        dual_model,
    )));
    let last_infer_ms = Arc::new(Mutex::new(None::<f64>));
    let last_model_id = Arc::new(Mutex::new(None::<String>));
    let (built_prompt, _) = build_active_whisper_prompt(state, &stt_cfg);
    let initial_prompt = Arc::new(Mutex::new(built_prompt));

    let st = state.clone();
    let stop_clone = stop_flag.clone();
    let split_episode_clone = split_episode_requested.clone();
    let ask_mode_active_clone = ask_mode_active.clone();
    let send_ask_requested_clone = send_ask_requested.clone();
    let cancel_auto_send_clone = cancel_auto_send_requested.clone();
    let initial_win = target_win.clone();
    let typed_clone = typed_text.clone();
    let engine_snapshot_clone = engine_snapshot.clone();
    let trace_clone = trace_recorder.clone();
    let infer_ms_clone = last_infer_ms.clone();
    let model_id_clone = last_model_id.clone();
    let initial_prompt_clone = initial_prompt.clone();
    let card_id_clone = card_id.clone();
    let target_pid_clone = target_pid.clone();
    let target_app_name_clone = target_app_name.clone();
    let target_context_key_clone = target_context_key.clone();
    let user_touched_clone = user_touched_after_inject.clone();
    let active_target_clone = active_target.clone();
    let primary_model_clone = primary_model_name.clone();

    let handle = tauri::async_runtime::spawn(async move {
        let _disarm_ask_hotkey = DisarmAskSendHotkeyGuard(st.clone());
        // If dictation was started from a HUD button click or while the HUD had keyboard focus,
        // return focus to the target app (e.g. Orca) immediately so live keystrokes stream directly
        // into its input field instead of pausing on `hud_focused`.
        if (force_activate_target || st.hud_focused.load(Ordering::Relaxed)) && initial_pid.is_some()
        {
            let pid_to_focus = initial_pid;
            let activated = tokio::task::spawn_blocking(move || activate_app_by_pid(pid_to_focus))
                .await
                .unwrap_or(false);
            if activated {
                st.hud_focused.store(false, Ordering::Relaxed);
                tokio::time::sleep(std::time::Duration::from_millis(80)).await;
            }
        }
        // Brief initial buffer so first syllables are captured cleanly before Pass 1.
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        let mut engine = LiveDictationEngine::new(dual_model)
            .with_noise_gate(vad_threshold)
            .with_silero_vad(true);
        let mut last_sample_count: usize = 0;
        let mut hud_was_focused = false;
        let mut last_injected_at: Option<std::time::Instant> = None;
        let mut last_word_injected_at: Option<std::time::Instant> = None;
        let mut current_dictates_to_app = true;
        let mut pending_ask_keyword_confirm: Option<(usize, String, String)> = None;
        let mut ask_first_speech_samples: Option<usize> = None;
        let mut ask_last_speech_samples: usize = 0;
        let mut ask_last_speech_at: Option<std::time::Instant> = None;
        let mut ask_last_transcribed_samples: usize = 0;
        let mut ask_last_eval_samples: usize = 0;
        let mut ask_last_eval_text = String::new();
        let mut ask_hold_retry_pending = false;
        let mut ask_countdown: Option<AskAutoSendCountdown> = None;
        let mut ask_amend_prefix: Option<String> = None;
        let mut last_auto_sent_ask: Option<LastAutoSentAsk> = None;
        let mut dictation_countdown: Option<DictationAutoSubmitCountdown> = None;
        let mut recently_interrupted_dictation_countdown: Option<(
            DictationAutoSubmitCountdown,
            std::time::Instant,
        )> = None;
        let mut first_user_interaction_at: Option<std::time::Instant> = None;
        let mut explicit_auto_send_cancel = false;
        let mut pending_dictation_keyword_confirm: Option<(usize, usize, String, String, dictation_core::SubmitKeyKind)> = None;
        let mut dictation_first_speech_samples: Option<usize> = None;
        let mut dictation_last_speech_samples: usize = 0;
        let mut dictation_last_speech_at: Option<std::time::Instant> = None;
        let mut dictation_last_transcribed_samples: usize = 0;
        let mut dictation_last_eval_samples: usize = 0;
        let mut dictation_last_eval_text = String::new();
        let mut dictation_hold_retry_pending = false;
        let mut auto_send_suppressed_until_speech = false;
        let mut auto_armed_last_activity_at = std::time::Instant::now();
        let mut current_win = initial_win;
        let mut current_orca_pane = if adapters::orca::is_orca_app(&current_win) {
            adapters::current_cached_orca_pane_target()
        } else {
            None
        };
        let mut current_pid = initial_pid;
        let mut current_display = initial_display;
        let mut current_context_key = initial_context_key;
        let mut current_meta = initial_meta;
        let mut current_card_id = card_id_clone.lock().clone();
        let text_pipeline = dictation_core::DictationTextPipeline::new(
            stt_cfg.remove_filler_words,
            &stt_cfg.custom_vocabulary,
        );

        let user_interacted_since = |injected_at: Option<std::time::Instant>| -> bool {
            let Some(since) = injected_at else {
                return false;
            };
            let elapsed = since.elapsed().as_secs_f64();
            if elapsed <= 0.12 {
                return false;
            }
            seconds_since_last_user_input().is_some_and(|idle_secs| idle_secs + 0.08 < elapsed)
        };

        while !stop_clone.load(Ordering::Relaxed) {
            if cancel_auto_send_clone.swap(false, Ordering::SeqCst) {
                let mut cancelled = false;
                if ask_countdown.take().is_some() {
                    set_ask_card_countdown_metadata(&st, &current_card_id, None);
                    cancelled = true;
                }
                if dictation_countdown.take().is_some() {
                    set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                    cancelled = true;
                }
                pending_ask_keyword_confirm = None;
                pending_dictation_keyword_confirm = None;
                recently_interrupted_dictation_countdown = None;
                ask_hold_retry_pending = false;
                dictation_hold_retry_pending = false;
                if cancelled {
                    auto_send_suppressed_until_speech = true;
                    explicit_auto_send_cancel = true;
                }
            }
            if split_episode_clone.swap(false, Ordering::SeqCst) {
                // User flagged the active dictation card: seal it cleanly so future speech never
                // appends onto the flagged clip, and start a fresh dictation episode immediately
                // (even if the HUD is currently focused) so the user can keep dictating & flag again.
                let audio_len = st.audio.clone();
                let req_win = engine.window_start_sample;
                let split_sample_count = tokio::task::spawn_blocking(move || {
                    audio_len
                        .snapshot_pcm_16khz_window_if_ready(req_win, usize::MAX, 0, usize::MAX, 0)
                        .map(|(len, _)| len)
                        .ok()
                })
                .await
                .ok()
                .flatten()
                .unwrap_or(last_sample_count)
                .max(last_sample_count);

                let prev_text = if !engine.typed_text.trim().is_empty() {
                    engine.typed_text.trim().to_string()
                } else {
                    engine.last_transcript.trim().to_string()
                };
                let already_corrected = {
                    let mut guard = st.cards.write();
                    if let Some(c) = guard.iter_mut().find(|c| c.id == current_card_id) {
                        c.subtitle = Some(if prev_text.is_empty() {
                            format!("Flagged clip · {current_display}")
                        } else {
                            format!("Dictated into {current_display}")
                        });
                        c.metadata
                            .get("corrected")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false)
                    } else {
                        false
                    }
                };
                st.finish_card_if_streaming(
                    &current_card_id,
                    HudCardStatus::Done,
                    if already_corrected || prev_text.is_empty() {
                        None
                    } else {
                        Some(prev_text)
                    },
                );

                let mut next_card = HudCard::new(
                    "Live Dictation",
                    Some(format!("Streaming into {current_display}...")),
                    String::new(),
                    "live-dictation",
                    HudCardStatus::Streaming,
                );
                next_card.metadata = current_meta.clone();
                let inserted = st.upsert_card(next_card);
                current_card_id = inserted.id;
                *card_id_clone.lock() = current_card_id.clone();

                let _ = trace_clone.lock().start_new_episode(
                    "flag_split",
                    current_card_id.clone(),
                    current_display.clone(),
                    &engine,
                );

                engine.reset_for_context_switch(split_sample_count);
                last_injected_at = None;
                last_word_injected_at = None;
                recently_interrupted_dictation_countdown = None;
                first_user_interaction_at = None;
                explicit_auto_send_cancel = false;
                user_touched_clone.store(false, Ordering::Relaxed);
                last_sample_count = split_sample_count;
                typed_clone.lock().clear();
                *engine_snapshot_clone.lock() = engine.clone();
            }
            if st.hud_focused.load(Ordering::Relaxed) {
                // Pause live dictation while the user has keyboard focus inside the HUD itself
                // (e.g., typing a Flag comment, fixing a transcript, or editing Settings) so
                // mechanical keyclicks never wake Whisper and OS injection never steals focus.
                hud_was_focused = true;
                tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                continue;
            }
            // Detect granular context switches (Orca worktrees, Slack channels, browser tabs,
            // IDE files, or app switches) while keeping dictation continuously running.
            let latest_win_opt = st.focused_window.read().clone();
            if let Some(latest_win) = latest_win_opt {
                let latest_key = latest_win.context_key.clone();
                let latest_dictates =
                    should_voice_dictate_to_focused_app_for_window(&st, Some(&latest_win));
                let transition = match classify_live_context_transition(
                    current_pid,
                    current_context_key.as_deref(),
                    latest_win.pid,
                    latest_key.as_deref(),
                ) {
                    LiveContextTransition::Unchanged
                        if latest_dictates != current_dictates_to_app =>
                    {
                        LiveContextTransition::SwitchContext
                    }
                    other => other,
                };
                match transition {
                    LiveContextTransition::Unchanged => {}
                    LiveContextTransition::EnrichInPlace => {
                        // First granular enrichment for the exact same app/PID (`None -> Some(...)`):
                        // update card subtitle/metadata and context tracking in-place so we NEVER
                        // slice an active utterance in half (e.g. "cargo" | "-ippy").
                        let next_display = format_window_context_display(&latest_win);
                        let next_meta = build_card_context_metadata(
                            &latest_win,
                            Some(&active_target_clone),
                            Some(&primary_model_clone),
                            None,
                        );
                        current_meta = next_meta.clone();
                        current_win = latest_win.clone();
                        if adapters::orca::is_orca_app(&current_win) {
                            current_orca_pane = adapters::current_cached_orca_pane_target();
                        }
                        current_display = next_display.clone();
                        current_context_key = latest_key;
                        *target_app_name_clone.lock() = current_display.clone();
                        *target_context_key_clone.lock() = current_context_key.clone();
                        let updated = {
                            let mut guard = st.cards.write();
                            if let Some(c) = guard.iter_mut().find(|c| c.id == current_card_id) {
                                c.subtitle = Some(format!("Streaming into {next_display}..."));
                                if let (Some(dst), Some(src)) =
                                    (c.metadata.as_object_mut(), next_meta.as_object())
                                {
                                    for (k, v) in src {
                                        dst.insert(k.clone(), v.clone());
                                    }
                                } else {
                                    c.metadata = next_meta;
                                }
                                c.updated_at = Utc::now();
                                Some(c.clone())
                            } else {
                                None
                            }
                        };
                        if let Some(c) = updated {
                            let _ = st.events_tx.send(HudEvent::CardUpserted(Box::new(c)));
                        }
                        let (refreshed_prompt, _) = build_active_whisper_prompt(&st, &stt_cfg);
                        *initial_prompt_clone.lock() = refreshed_prompt;
                    }
                    LiveContextTransition::SwitchContext => {
                    let next_display = format_window_context_display(&latest_win);
                    let next_dictates =
                        should_voice_dictate_to_focused_app_for_window(&st, Some(&latest_win));
                    let (cur_stt_cfg, cur_hotkeys) = {
                        let s = st.settings.read();
                        (s.stt.clone(), s.hotkeys.clone())
                    };
                    let mut next_target = active_target_clone.clone();
                    next_target.kind = if next_dictates {
                        AgentTargetKind::FocusedAppPaste
                    } else {
                        AgentTargetKind::DirectVlm
                    };
                    let next_meta = build_card_context_metadata(
                        &latest_win,
                        Some(&next_target),
                        Some(&primary_model_clone),
                        None,
                    );
                    current_meta = next_meta.clone();
                    let prev_text = if !engine.typed_text.trim().is_empty() {
                        engine.typed_text.trim().to_string()
                    } else {
                        engine.last_transcript.trim().to_string()
                    };

                    let next_card_title = if next_dictates {
                        "Live Dictation"
                    } else {
                        "Ask HUD"
                    };
                    let next_card_source = if next_dictates {
                        "live-dictation"
                    } else {
                        "ask-listening"
                    };
                    let next_card_subtitle = if next_dictates {
                        format!("Streaming into {next_display}...")
                    } else {
                        format_ask_card_hint(&cur_stt_cfg, &cur_hotkeys, &next_display)
                    };

                    let prev_card_id = current_card_id.clone();
                    let had_prev_text = !prev_text.is_empty();

                    // Context-Switch Acceleration ("Fire & Walk Away"):
                    // If a Smart Turn countdown was ticking when the user switched contexts and
                    // `auto_submit_accelerate_on_switch` is enabled, submit into the PREVIOUS
                    // context immediately instead of dropping the countdown!
                    let mut accelerated_status: Option<(&'static str, String)> = None;
                    if !current_dictates_to_app {
                        if let Some(fired) = ask_countdown.take() {
                            set_ask_card_countdown_metadata(&st, &current_card_id, None);
                            if cur_stt_cfg.auto_submit_accelerate_on_switch
                                && !fired.prompt.trim().is_empty()
                            {
                                tracing::info!(
                                    score = format!("{:.2}", fired.score),
                                    smart_turn = fired.used_smart_turn,
                                    prompt = %fired.prompt,
                                    "accelerating Ask Smart Auto-Send on context switch"
                                );
                                let _ = st.events_tx.send(HudEvent::VoiceTranscribed(
                                    TranscriptSegment::new(
                                        TranscriptSpeaker::User,
                                        TranscriptSource::PushToTalk,
                                        fired.prompt.clone(),
                                    ),
                                ));
                                spawn_route_prompt_with_capture(
                                    st.clone(),
                                    Some(fired.prompt),
                                    None,
                                    Some(AgentTargetKind::DirectVlm),
                                    None,
                                    "voice".to_string(),
                                    None,
                                    Vec::new(),
                                    None,
                                );
                                accelerated_status = Some((
                                    "accelerated",
                                    format!("Sent from {current_display} on switch"),
                                ));
                            }
                        }
                    } else if cur_stt_cfg.auto_submit_accelerate_on_switch
                        && !explicit_auto_send_cancel
                    {
                        const SWITCH_GESTURE_GRACE_MS: u128 = 650;
                        let recovered_cd = dictation_countdown.take().or_else(|| {
                            recently_interrupted_dictation_countdown
                                .take()
                                .filter(|(_, at)| at.elapsed().as_millis() <= SWITCH_GESTURE_GRACE_MS)
                                .map(|(cd, _)| cd)
                        });
                        if recovered_cd.is_some() {
                            set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                        }
                        // Also accelerate when the user finished a syntactically complete prompt
                        // in an AutoSubmit target and immediately switched panes/apps before the
                        // 400ms silence gate or pause-polish finished arming the countdown.
                        let switch_cd = recovered_cd.or_else(|| {
                            if !had_prev_text {
                                return None;
                            }
                            let interaction_was_prior_edit = first_user_interaction_at
                                .is_some_and(|at| at.elapsed().as_millis() > SWITCH_GESTURE_GRACE_MS);
                            if interaction_was_prior_edit {
                                return None;
                            }
                            let recent_speech_ok = dictation_last_speech_at
                                .is_some_and(|t| t.elapsed().as_secs() <= 8);
                            if !recent_speech_ok {
                                return None;
                            }
                            let prev_submit_res = dictation_core::resolve_dictation_submit_policy(
                                &current_win.app_name,
                                &current_win.window_title,
                                current_win.url.as_deref(),
                                &cur_stt_cfg.dictation_auto_submit_apps,
                                cur_stt_cfg.dictation_auto_submit_enabled,
                                cur_stt_cfg.ask_send_keyword_enabled,
                            );
                            if prev_submit_res.policy
                                != dictation_core::DictationSubmitPolicy::AutoSubmit
                                || !prev_submit_res.can_accelerate_on_switch
                            {
                                return None;
                            }
                            let syn = dictation_core::syntactic_closure_score(&prev_text);
                            if syn < 0.55 {
                                return None;
                            }
                            Some(DictationAutoSubmitCountdown {
                                started_at: std::time::Instant::now(),
                                total_ms: 0,
                                armed_only: true,
                                typed_text: prev_text.clone(),
                                score: syn,
                                used_smart_turn: false,
                                submit_key: prev_submit_res.submit_key,
                                can_accelerate_on_switch: true,
                                target_pid: current_pid,
                                target_display: current_display.clone(),
                                orca_pane: current_orca_pane.clone(),
                            })
                        });
                        if let Some(cd) = switch_cd {
                            if cd.can_accelerate_on_switch {
                                let use_cmd_enter =
                                    cd.submit_key == dictation_core::SubmitKeyKind::CmdReturn;
                                let delivered = if let Some((wt_id, pane_key)) = cd.orca_pane.clone() {
                                    // Target the previous Orca pane directly via Orca CLI so even
                                    // same-app pane switches never hit Enter in the new pane!
                                    adapters::send_enter_to_orca_pane(&wt_id, pane_key.as_deref()).await
                                } else if cd.target_pid.is_some() && cd.target_pid != latest_win.pid {
                                    // Cross-app switch: post Return strictly to prev_pid without
                                    // stealing focus from the newly selected app.
                                    let pid = cd.target_pid;
                                    tokio::task::spawn_blocking(move || {
                                        press_submit_key_in_app(pid, use_cmd_enter, true)
                                    })
                                    .await
                                    .unwrap_or(false)
                                } else {
                                    false
                                };
                                tracing::info!(
                                    target = %cd.target_display,
                                    delivered,
                                    same_pid = cd.target_pid == latest_win.pid,
                                    had_orca_pane = cd.orca_pane.is_some(),
                                    "accelerated external dictation submit on context switch"
                                );
                                if delivered {
                                    accelerated_status = Some((
                                        "accelerated",
                                        format!("✓ Sent to {current_display} on switch"),
                                    ));
                                } else {
                                    accelerated_status = Some((
                                        "kept",
                                        format!("Draft kept in {current_display}"),
                                    ));
                                }
                            }
                        }
                    } else if dictation_countdown.take().is_some() {
                        set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                    }

                    if had_prev_text {
                        // Seal the previous context's card cleanly.
                        {
                            let mut guard = st.cards.write();
                            if let Some(c) = guard.iter_mut().find(|c| c.id == current_card_id) {
                                if current_dictates_to_app {
                                    c.subtitle = Some(
                                        accelerated_status
                                            .as_ref()
                                            .map(|(_, sub)| sub.clone())
                                            .unwrap_or_else(|| {
                                                format!("Dictated into {current_display}")
                                            }),
                                    );
                                } else if let Some((_, ref sub)) = accelerated_status {
                                    c.title = "Ask HUD · Sent on Switch".to_string();
                                    c.source = "ask-draft".to_string();
                                    c.subtitle = Some(sub.clone());
                                } else {
                                    c.title = "Ask HUD · Unsent Draft".to_string();
                                    c.source = "ask-draft".to_string();
                                    c.subtitle = Some(format!("Draft from {current_display}"));
                                }
                                if let Some((tag, _)) = accelerated_status {
                                    if !c.metadata.is_object() {
                                        c.metadata = json!({});
                                    }
                                    if let Some(obj) = c.metadata.as_object_mut() {
                                        obj.insert("autoSendStatus".to_string(), json!(tag));
                                        obj.insert(
                                            "autoSendTarget".to_string(),
                                            json!(current_display),
                                        );
                                    }
                                }
                            }
                        }
                        st.finish_card_if_streaming(
                            &current_card_id,
                            HudCardStatus::Done,
                            Some(prev_text),
                        );

                        // In Focus-Armed Always-On mode, if the newly focused window is not an
                        // eligible editable input (e.g. reading docs after "Fire & Walk Away"),
                        // drop straight back to silent VAD standby instead of opening an Ask card.
                        if auto_armed
                            && !crate::always_on_voice::is_window_eligible_for_auto_arm(
                                &st,
                                &latest_win,
                            )
                        {
                            stop_clone.store(true, Ordering::Relaxed);
                            crate::always_on_voice::spawn_return_auto_armed_to_standby(
                                st.clone(),
                                stop_clone.clone(),
                            );
                            break;
                        }

                        let mut next_card = HudCard::new(
                            next_card_title,
                            Some(next_card_subtitle),
                            String::new(),
                            next_card_source,
                            HudCardStatus::Streaming,
                        );
                        next_card.metadata = next_meta;
                        let inserted = st.upsert_card(next_card);
                        current_card_id = inserted.id;
                        *card_id_clone.lock() = current_card_id.clone();
                    } else if auto_armed
                        && !crate::always_on_voice::is_window_eligible_for_auto_arm(
                            &st,
                            &latest_win,
                        )
                    {
                        // Nothing spoken yet and user clicked out of an editable field -> dismiss
                        // the empty card and return to silent VAD standby cleanly.
                        st.dismiss_card(&current_card_id);
                        stop_clone.store(true, Ordering::Relaxed);
                        crate::always_on_voice::spawn_return_auto_armed_to_standby(
                            st.clone(),
                            stop_clone.clone(),
                        );
                        break;
                    } else {
                        // Nothing spoken in the previous context yet — retarget the waiting card in place.
                        let updated = {
                            let mut guard = st.cards.write();
                            if let Some(c) = guard.iter_mut().find(|c| c.id == current_card_id) {
                                c.title = next_card_title.to_string();
                                c.source = next_card_source.to_string();
                                c.subtitle = Some(next_card_subtitle);
                                c.metadata = next_meta;
                                c.updated_at = Utc::now();
                                Some(c.clone())
                            } else {
                                None
                            }
                        };
                        if let Some(c) = updated {
                            let _ = st.events_tx.send(HudEvent::CardUpserted(Box::new(c)));
                        }
                    }

                    // Persist diagnostic trace before resetting the engine for the new context.
                    // When a brand-new card was created for the next context, reset per-episode
                    // trace buffers (`session_id`, `passes`, `recent_passes`) cleanly so flags on
                    // the new card never carry stale passes from the previous app/worktree.
                    let flushed_ctx = if had_prev_text {
                        trace_clone.lock().start_new_episode(
                            "context_switch",
                            current_card_id.clone(),
                            next_display.clone(),
                            &engine,
                        )
                    } else {
                        trace_clone
                            .lock()
                            .switch_context(next_display.clone(), &engine)
                    };
                    if let Some(rec) = flushed_ctx {
                        if current_dictates_to_app
                            && (!rec.anomalies.is_empty() || !rec.dropped_words.is_empty())
                        {
                            st.merge_card_metadata_fields(
                                &prev_card_id,
                                json!({
                                    "dictationAnomalies": rec.anomalies,
                                    "dictationDroppedWords": rec.dropped_words,
                                }),
                            );
                        }
                        if had_prev_text && current_dictates_to_app {
                            let audio_snap = st.audio.clone();
                            let pcm_tail = tokio::task::spawn_blocking(move || {
                                audio_snap
                                    .snapshot_pcm_16khz_tail(dictation_trace::MAX_REPRO_PCM_SAMPLES)
                                    .map(|p| tail_repro_pcm(&p))
                                    .unwrap_or_default()
                            })
                            .await
                            .unwrap_or_default();
                            let pcm_for_dev = tail_repro_pcm(&pcm_tail);
                            let dev_typed = rec.typed_text.clone();
                            let dev_raw = rec.last_transcript.clone();
                            let dev_dropped = rec.dropped_words.clone();
                            let dev_anomalies = rec.anomalies.clone();
                            let dev_app = rec.app_name.clone();
                            let voice_ds_pcm = if cur_stt_cfg.data_collection.mode
                                == VoiceDataCollectionMode::LocalOnly
                            {
                                Some(pcm_for_dev.clone())
                            } else {
                                None
                            };
                            let mut cache = st.recent_dictation_repros.lock();
                            cache.retain(|r| r.card_id != prev_card_id);
                            cache.push(RecentDictationRepro {
                                card_id: prev_card_id.clone(),
                                pcm_16k: pcm_tail,
                                trace: rec,
                            });
                            if cache.len() > 5 {
                                cache.remove(0);
                            }
                            drop(cache);
                            spawn_live_dictation_voice_dataset_recording(
                                st.clone(),
                                prev_card_id,
                                dev_typed.clone(),
                                engine.window_start_sample,
                                last_sample_count,
                                initial_prompt_clone.lock().clone(),
                                voice_ds_pcm,
                            );
                            spawn_dev_utterance_recording(
                                st.clone(),
                                "live_dictation_switch",
                                dev_app,
                                None,
                                dev_raw,
                                Some(dev_typed.clone()),
                                dev_typed,
                                stt_cfg.model.clone(),
                                stt_cfg.vad_threshold,
                                dev_dropped,
                                dev_anomalies,
                                Some(pcm_for_dev),
                            );
                        }
                    }

                    // Query the current live sample counter BEFORE resetting so audio spoken
                    // between the previous Whisper pass and the context switch never leaks into
                    // the newly focused worktree/channel/app.
                    let audio_for_count = st.audio.clone();
                    let live_sample_count = tokio::task::spawn_blocking(move || {
                        audio_for_count
                            .snapshot_pcm_16khz_window_if_ready(usize::MAX, 0, usize::MAX, 0, 0)
                            .ok()
                            .map(|(total, _)| total)
                    })
                    .await
                    .ok()
                    .flatten()
                    .unwrap_or(last_sample_count);
                    last_sample_count = live_sample_count;

                    // Reset typing shadow buffer & anchor future Whisper windows at `live_sample_count`
                    // so backspaces and audio never bleed across worktrees/channels/apps.
                    engine.reset_for_context_switch(live_sample_count);
                    last_injected_at = None;
                    last_word_injected_at = None;
                    pending_ask_keyword_confirm = None;
                    ask_first_speech_samples = None;
                    ask_last_speech_samples = 0;
                    ask_last_speech_at = None;
                    ask_last_transcribed_samples = 0;
                    ask_last_eval_samples = 0;
                    ask_last_eval_text.clear();
                    ask_hold_retry_pending = false;
                    if ask_countdown.take().is_some() {
                        set_ask_card_countdown_metadata(&st, &current_card_id, None);
                    }
                    if dictation_countdown.take().is_some() {
                        set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                    }
                    recently_interrupted_dictation_countdown = None;
                    first_user_interaction_at = None;
                    explicit_auto_send_cancel = false;
                    pending_dictation_keyword_confirm = None;
                    dictation_first_speech_samples = None;
                    dictation_last_speech_samples = 0;
                    dictation_last_speech_at = None;
                    dictation_last_transcribed_samples = 0;
                    dictation_last_eval_samples = 0;
                    dictation_last_eval_text.clear();
                    dictation_hold_retry_pending = false;
                    auto_send_suppressed_until_speech = false;
                    ask_amend_prefix = None;
                    last_auto_sent_ask = None;
                    send_ask_requested_clone.store(false, Ordering::SeqCst);
                    cancel_auto_send_clone.store(false, Ordering::SeqCst);
                    user_touched_clone.store(false, Ordering::Relaxed);
                    typed_clone.lock().clear();
                    *engine_snapshot_clone.lock() = engine.clone();

                    let mode_changed = current_dictates_to_app != next_dictates;
                    current_dictates_to_app = next_dictates;
                    ask_mode_active_clone.store(!next_dictates, Ordering::SeqCst);
                    set_ask_send_hotkey_armed(&st, true);

                    current_win = latest_win.clone();
                    current_orca_pane = if adapters::orca::is_orca_app(&current_win) {
                        adapters::current_cached_orca_pane_target()
                    } else {
                        None
                    };
                    current_pid = latest_win.pid;
                    current_display = next_display;
                    current_context_key = latest_key;
                    *target_pid_clone.lock() = current_pid;
                    *target_app_name_clone.lock() = current_display.clone();
                    *target_context_key_clone.lock() = current_context_key.clone();
                    let (refreshed_prompt, _) = build_active_whisper_prompt(&st, &stt_cfg);
                    *initial_prompt_clone.lock() = refreshed_prompt;

                    if mode_changed {
                        let msg = if next_dictates {
                            let ptt = format_hotkey_label_for_platform(&cur_hotkeys.push_to_talk);
                            format!("Live dictating into {current_display} — tap {ptt} to stop")
                        } else {
                            format_ask_listening_message(
                                &cur_stt_cfg,
                                &cur_hotkeys,
                                &latest_win.app_name,
                                true,
                                false,
                            )
                        };
                        let _ = st.events_tx.send(HudEvent::VoiceStateChanged {
                            state: VoiceState::Listening,
                            level: 0.0,
                            message: Some(msg),
                        });
                    }
                    }
                }
            }

            // Explicit Send Now (`⌥↩` / Send Now button) while dictating into an external app:
            // immediately cancel any countdown, strip any trailing spoken submit keyword, inject
            // the app's submit key (`Return` or `Cmd+Return`), and start a clean next episode.
            if current_dictates_to_app && send_ask_requested_clone.swap(false, Ordering::SeqCst) {
                let cur_stt_cfg = st.settings.read().stt.clone();
                let res = dictation_core::resolve_dictation_submit_policy(
                    &current_win.app_name,
                    &current_win.window_title,
                    current_win.url.as_deref(),
                    &cur_stt_cfg.dictation_auto_submit_apps,
                    cur_stt_cfg.dictation_auto_submit_enabled,
                    cur_stt_cfg.ask_send_keyword_enabled,
                );
                let had_cd = dictation_countdown.take().is_some();
                if had_cd {
                    set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                }
                pending_dictation_keyword_confirm = None;
                let draft = engine.typed_text.trim().to_string();
                if !draft.is_empty() || had_cd {
                    let strip_plan = active_ask_send_keyword(&cur_stt_cfg).and_then(|kw| {
                        dictation_core::plan_external_keyword_strip(&engine.typed_text, &kw)
                    });
                    let (kw_strip, final_text) = match strip_plan {
                        Some((bs, suffix, cleaned)) => (Some((bs, suffix)), cleaned),
                        None => (None, draft),
                    };
                    let delivered = execute_external_dictation_submit(
                        current_pid,
                        res.submit_key,
                        kw_strip,
                    )
                    .await;
                    if delivered {
                        last_injected_at = Some(std::time::Instant::now());
                        last_word_injected_at = None;
                        recently_interrupted_dictation_countdown = None;
                        first_user_interaction_at = None;
                        explicit_auto_send_cancel = false;
                        dictation_first_speech_samples = None;
                        dictation_last_speech_samples = 0;
                        dictation_last_speech_at = None;
                        dictation_last_transcribed_samples = 0;
                        dictation_last_eval_samples = 0;
                        dictation_last_eval_text.clear();
                        dictation_hold_retry_pending = false;
                        auto_send_suppressed_until_speech = false;
                        let send_now_prompt = initial_prompt_clone.lock().clone();
                        if auto_armed {
                            seal_submitted_dictation_card_only(
                                &st,
                                &current_card_id,
                                &current_display,
                                &final_text,
                                "sent",
                                format!("✓ Sent to {current_display}"),
                                engine.window_start_sample,
                                last_sample_count,
                                send_now_prompt,
                                None,
                            );
                            stop_clone.store(true, Ordering::Relaxed);
                            crate::always_on_voice::spawn_return_auto_armed_to_standby(
                                st.clone(),
                                stop_clone.clone(),
                            );
                            break;
                        }
                        seal_submitted_dictation_and_open_next(
                            &st,
                            &mut current_card_id,
                            &card_id_clone,
                            &current_display,
                            &current_meta,
                            &final_text,
                            "sent",
                            format!("✓ Sent to {current_display}"),
                            &trace_clone,
                            &mut engine,
                            &typed_clone,
                            &engine_snapshot_clone,
                            last_sample_count,
                            send_now_prompt,
                            None,
                        );
                        continue;
                    }
                }
            }

            // When continuous voice is currently focused on an Ask HUD app (e.g. Chrome),
            // check for an explicit Send request (`⌥↩` / `⌘⇧A` / Send button) BEFORE starting
            // another streaming pass so the spoken question dispatches immediately while
            // keeping continuous voice ready.
            if !current_dictates_to_app && send_ask_requested_clone.swap(false, Ordering::SeqCst) {
                let mut draft = if !engine.typed_text.trim().is_empty() {
                    engine.typed_text.trim().to_string()
                } else {
                    engine.last_transcript.trim().to_string()
                };
                let audio_for_send = st.audio.clone();
                let req_win = engine.window_start_sample;
                let snap_for_send = tokio::task::spawn_blocking(move || {
                    audio_for_send
                        .snapshot_pcm_16khz_window_if_ready(req_win, 3_200, 0, 0, usize::MAX)
                        .ok()
                })
                .await
                .ok()
                .flatten();
                let mut reset_sample_count = last_sample_count;
                if let Some((total_len, maybe_pcm)) = snap_for_send {
                    reset_sample_count = total_len.max(last_sample_count);
                    if draft.is_empty() {
                        if let Some(pcm) = maybe_pcm {
                            let progress_tx = st.events_tx.clone();
                            if let Ok((txt, _, _)) = transcribe_embedded_whisper_pcm_with_options(
                                &stt_cfg,
                                pcm,
                                None,
                                true,
                                true,
                                Some(stop_clone.clone()),
                                move |p| {
                                    emit_whisper_download_progress(&progress_tx, p, true);
                                },
                            )
                            .await
                            {
                                let cleaned = text_pipeline.apply(txt.trim());
                                if !is_ptt_noise(&cleaned) {
                                    draft = cleaned;
                                }
                            }
                        }
                    }
                }
                let (cur_stt_cfg, cur_hotkeys) = {
                    let s = st.settings.read();
                    (s.stt.clone(), s.hotkeys.clone())
                };
                let final_question = match apply_ask_send_keyword_strip(&draft, &cur_stt_cfg) {
                    AskKeywordStripOutcome::Stripped { prompt, .. } => prompt,
                    AskKeywordStripOutcome::EmptyAfterStrip { .. } => String::new(),
                    AskKeywordStripOutcome::Unchanged(t) => t,
                };
                let final_question =
                    combine_ask_amend_prompt(ask_amend_prefix.as_deref(), &final_question);
                if !final_question.trim().is_empty() {
                    let sent_prompt = final_question.trim().to_string();
                    let _ = st.events_tx.send(HudEvent::VoiceTranscribed(
                        TranscriptSegment::new(
                            TranscriptSpeaker::User,
                            TranscriptSource::PushToTalk,
                            sent_prompt.clone(),
                        ),
                    ));
                    spawn_route_prompt_with_capture(
                        st.clone(),
                        Some(sent_prompt),
                        None,
                        Some(AgentTargetKind::DirectVlm),
                        None,
                        "voice".to_string(),
                        None,
                        Vec::new(),
                        None,
                    );
                    last_sample_count = reset_sample_count;
                    engine.reset_for_context_switch(reset_sample_count);
                    pending_ask_keyword_confirm = None;
                    ask_first_speech_samples = None;
                    ask_last_speech_samples = 0;
                    ask_last_speech_at = None;
                    ask_last_transcribed_samples = 0;
                    ask_last_eval_samples = 0;
                    ask_last_eval_text.clear();
                    ask_hold_retry_pending = false;
                    if ask_countdown.take().is_some() {
                        set_ask_card_countdown_metadata(&st, &current_card_id, None);
                    }
                    ask_amend_prefix = None;
                    last_auto_sent_ask = None;
                    typed_clone.lock().clear();
                    *engine_snapshot_clone.lock() = engine.clone();
                    let updated = {
                        let mut guard = st.cards.write();
                        if let Some(c) = guard.iter_mut().find(|c| c.id == current_card_id) {
                            c.markdown.clear();
                            c.subtitle = Some(format_ask_card_hint(
                                &cur_stt_cfg,
                                &cur_hotkeys,
                                &current_display,
                            ));
                            c.updated_at = Utc::now();
                            Some(c.clone())
                        } else {
                            None
                        }
                    };
                    if let Some(c) = updated {
                        let _ = st.events_tx.send(HudEvent::CardUpserted(Box::new(c)));
                    }
                    continue;
                } else {
                    let send_key = format_hotkey_label_for_platform(&cur_hotkeys.send_ask);
                    let _ = st.events_tx.send(HudEvent::VoiceStateChanged {
                        state: VoiceState::Listening,
                        level: 0.0,
                        message: Some(format!(
                            "Speak your question about {current_display}, then press {send_key} to send"
                        )),
                    });
                }
            }

            if let Some(since) = last_injected_at {
                let elapsed = since.elapsed().as_secs_f64();
                // Latch manual user input occurring strictly AFTER our last live injection and
                // >= 150ms ago so pressing the stop hotkey itself never false-triggers this flag.
                if elapsed > 0.25
                    && seconds_since_last_user_input()
                        .is_some_and(|idle| idle >= 0.15 && idle + 0.08 < elapsed)
                {
                    user_touched_clone.store(true, Ordering::Relaxed);
                }
            }
            let audio = st.audio.clone();
            let prev_samples = last_sample_count;
            let req_window_start = engine.window_start_sample;
            let snap = tokio::task::spawn_blocking(move || {
                audio.snapshot_pcm_16khz_window_if_ready(
                    req_window_start,
                    4_000,
                    prev_samples,
                    640, // 40ms granularity for rapid wake-up after silent pauses
                    usize::MAX,
                )
            })
            .await;
            let (sample_count, pcm_slice) = match snap {
                Ok(Ok((len, Some(buf)))) => (len, buf),
                Ok(Ok((len, None))) => {
                    if hud_was_focused && len > 0 {
                        hud_was_focused = false;
                        last_sample_count = len;
                        last_injected_at = None;
                        engine.skip_muted_audio(len);
                        *engine_snapshot_clone.lock() = engine.clone();
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                    continue;
                }
                _ => {
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                    continue;
                }
            };
            last_sample_count = sample_count;
            if hud_was_focused {
                hud_was_focused = false;
                last_injected_at = None;
                engine.skip_muted_audio(sample_count);
                *engine_snapshot_clone.lock() = engine.clone();
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                continue;
            }
            let base_sample = sample_count.saturating_sub(pcm_slice.len());

            // Continuous Ask HUD mode (e.g., Orca -> Chrome):
            // 1. Confirm trailing voice send keyword after 250ms quiet tail.
            // 2. Smart Auto-Send (Smart Turn v3 + linguistic completeness + desktop cues) with
            //    cancellable countdown and 1.8s Continue-to-Amend recovery.
            if !current_dictates_to_app {
                let (cur_stt_cfg, cur_hotkeys) = {
                    let s = st.settings.read();
                    (s.stt.clone(), s.hotkeys.clone())
                };
                let speech_gate = (cur_stt_cfg.vad_threshold * 0.6).clamp(0.008, 0.04);
                let recent_len = sample_count.saturating_sub(prev_samples).min(pcm_slice.len());
                let recent_chunk = &pcm_slice[pcm_slice.len().saturating_sub(recent_len)..];
                let recent_scan_len = recent_len.max(4_096).min(pcm_slice.len());
                let recent_scan = &pcm_slice[pcm_slice.len().saturating_sub(recent_scan_len)..];
                let recent_is_speech = (!recent_chunk.is_empty()
                    && dictation_core::compute_rms(recent_chunk) >= speech_gate)
                    || (!recent_scan.is_empty() && engine.has_speech_in_slice(recent_scan));

                if recent_is_speech {
                    auto_armed_last_activity_at = std::time::Instant::now();
                    auto_send_suppressed_until_speech = false;
                    if ask_first_speech_samples.is_none() {
                        ask_first_speech_samples = Some(sample_count);
                    }
                    ask_last_speech_samples = sample_count;
                    ask_last_speech_at = Some(std::time::Instant::now());
                    ask_hold_retry_pending = false;
                    if ask_countdown.take().is_some() {
                        set_ask_card_countdown_metadata(&st, &current_card_id, None);
                    }
                    // Continue-to-Amend: if the user resumes speaking within 1.8s of an
                    // automatic send, abort the partial LLM stream and combine the prompt!
                    if let Some(prev_sent) = last_auto_sent_ask.take() {
                        if prev_sent.sent_at.elapsed().as_millis()
                            <= ASK_AUTO_SEND_AMEND_WINDOW_MS as u128
                        {
                            tracing::info!(
                                prev_prompt = %prev_sent.prompt,
                                "continuous Ask Continue-to-Amend triggered — aborting partial stream"
                            );
                            abort_recent_auto_sent_ask(&st, &prev_sent.pre_send_card_ids);
                            ask_amend_prefix = Some(prev_sent.prompt);
                        }
                    }
                } else if let Some(ref prev_sent) = last_auto_sent_ask {
                    if prev_sent.sent_at.elapsed().as_millis()
                        > ASK_AUTO_SEND_AMEND_WINDOW_MS as u128
                    {
                        last_auto_sent_ask = None;
                    }
                }

                if let Some((seen_at_samples, ref _matched_kw, ref stripped_prompt)) =
                    pending_ask_keyword_confirm.clone()
                {
                    let tail_quiet_samples: usize = 4_000;
                    let tail_start = pcm_slice.len().saturating_sub(tail_quiet_samples);
                    let tail_is_quiet = pcm_slice.len() >= tail_quiet_samples
                        && dictation_core::compute_rms(&pcm_slice[tail_start..]) < speech_gate;
                    if tail_is_quiet
                        && sample_count.saturating_sub(seen_at_samples) >= tail_quiet_samples
                        && !stripped_prompt.trim().is_empty()
                    {
                        let prompt = combine_ask_amend_prompt(
                            ask_amend_prefix.as_deref(),
                            stripped_prompt.trim(),
                        );
                        pending_ask_keyword_confirm = None;
                        ask_first_speech_samples = None;
                        ask_last_speech_samples = 0;
                        ask_last_speech_at = None;
                        ask_last_transcribed_samples = 0;
                        ask_last_eval_samples = 0;
                        ask_last_eval_text.clear();
                        ask_hold_retry_pending = false;
                        if ask_countdown.take().is_some() {
                            set_ask_card_countdown_metadata(&st, &current_card_id, None);
                        }
                        ask_amend_prefix = None;
                        last_auto_sent_ask = None;
                        let _ = st.events_tx.send(HudEvent::VoiceTranscribed(
                            TranscriptSegment::new(
                                TranscriptSpeaker::User,
                                TranscriptSource::PushToTalk,
                                prompt.clone(),
                            ),
                        ));
                        spawn_route_prompt_with_capture(
                            st.clone(),
                            Some(prompt),
                            None,
                            Some(AgentTargetKind::DirectVlm),
                            None,
                            "voice".to_string(),
                            None,
                            Vec::new(),
                            None,
                        );
                        engine.reset_for_context_switch(sample_count);
                        typed_clone.lock().clear();
                        *engine_snapshot_clone.lock() = engine.clone();
                        let updated = {
                            let mut guard = st.cards.write();
                            if let Some(c) =
                                guard.iter_mut().find(|c| c.id == current_card_id)
                            {
                                c.markdown.clear();
                                c.subtitle = Some(format_ask_card_hint(
                                    &cur_stt_cfg,
                                    &cur_hotkeys,
                                    &current_display,
                                ));
                                c.updated_at = Utc::now();
                                Some(c.clone())
                            } else {
                                None
                            }
                        };
                        if let Some(c) = updated {
                            let _ = st.events_tx.send(HudEvent::CardUpserted(Box::new(c)));
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                        continue;
                    }
                }

                // Active Smart Auto-Send countdown check: fire once the timer completes cleanly.
                if let Some(cd) = ask_countdown.as_ref() {
                    if cd.started_at.elapsed().as_millis() >= cd.total_ms as u128 {
                        let fired = ask_countdown.take().unwrap();
                        set_ask_card_countdown_metadata(&st, &current_card_id, None);
                        let pre_send_card_ids: std::collections::HashSet<String> =
                            st.cards.read().iter().map(|c| c.id.clone()).collect();
                        tracing::info!(
                            score = format!("{:.2}", fired.score),
                            smart_turn = fired.used_smart_turn,
                            prompt = %fired.prompt,
                            "continuous Ask Smart Auto-Send firing"
                        );
                        let _ = st.events_tx.send(HudEvent::VoiceTranscribed(
                            TranscriptSegment::new(
                                TranscriptSpeaker::User,
                                TranscriptSource::PushToTalk,
                                fired.prompt.clone(),
                            ),
                        ));
                        spawn_route_prompt_with_capture(
                            st.clone(),
                            Some(fired.prompt.clone()),
                            None,
                            Some(AgentTargetKind::DirectVlm),
                            None,
                            "voice".to_string(),
                            None,
                            Vec::new(),
                            None,
                        );
                        last_auto_sent_ask = Some(LastAutoSentAsk {
                            sent_at: std::time::Instant::now(),
                            prompt: fired.prompt,
                            pre_send_card_ids,
                        });
                        ask_amend_prefix = None;
                        ask_first_speech_samples = None;
                        ask_last_speech_samples = 0;
                        ask_last_speech_at = None;
                        ask_last_transcribed_samples = 0;
                        ask_last_eval_samples = 0;
                        ask_last_eval_text.clear();
                        ask_hold_retry_pending = false;
                        pending_ask_keyword_confirm = None;
                        engine.reset_for_context_switch(sample_count);
                        typed_clone.lock().clear();
                        *engine_snapshot_clone.lock() = engine.clone();
                        let updated = {
                            let mut guard = st.cards.write();
                            if let Some(c) =
                                guard.iter_mut().find(|c| c.id == current_card_id)
                            {
                                c.markdown.clear();
                                c.subtitle = Some(format_ask_card_hint(
                                    &cur_stt_cfg,
                                    &cur_hotkeys,
                                    &current_display,
                                ));
                                c.updated_at = Utc::now();
                                Some(c.clone())
                            } else {
                                None
                            }
                        };
                        if let Some(c) = updated {
                            let _ = st.events_tx.send(HudEvent::CardUpserted(Box::new(c)));
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                        continue;
                    }
                } else if cur_stt_cfg.ask_auto_send_enabled
                    && !auto_send_suppressed_until_speech
                    && pending_ask_keyword_confirm.is_none()
                    && !recent_is_speech
                {
                    let silence_ms = ask_last_speech_at
                        .map(|t| t.elapsed().as_millis() as u64)
                        .unwrap_or(0);
                    let raw_draft = if !engine.typed_text.trim().is_empty() {
                        engine.typed_text.trim().to_string()
                    } else {
                        engine.last_transcript.trim().to_string()
                    };
                    let candidate =
                        combine_ask_amend_prompt(ask_amend_prefix.as_deref(), &raw_draft);
                    let has_unevaluated_ask = !candidate.trim().is_empty()
                        && (candidate != ask_last_eval_text
                            || (ask_last_speech_samples > 0
                                && ask_last_transcribed_samples >= ask_last_speech_samples
                                && ask_last_eval_samples < ask_last_speech_samples));
                    let due_hold_retry =
                        ask_hold_retry_pending && !candidate.trim().is_empty() && silence_ms >= 1_250;
                    if (has_unevaluated_ask && silence_ms >= 400) || due_hold_retry {
                        ask_last_eval_samples = ask_last_speech_samples
                            .max(ask_last_transcribed_samples)
                            .max(sample_count);
                        ask_last_eval_text = candidate.clone();
                        ask_hold_retry_pending = false;
                        let tail_start = pcm_slice
                            .len()
                            .saturating_sub(dictation_core::SMART_TURN_WINDOW_SAMPLES);
                        let tail_8s = pcm_slice[tail_start..].to_vec();
                        let speech_secs = ask_first_speech_samples
                            .map(|s| sample_count.saturating_sub(s) as f32 / 16_000.0)
                            .unwrap_or(0.0);
                        let focused_editable = st
                            .focused_window
                            .read()
                            .as_ref()
                            .and_then(|w| w.focused_element_editable)
                            .unwrap_or(false);
                        let eval = evaluate_ask_auto_send_turn(
                            &st,
                            tail_8s,
                            candidate.clone(),
                            current_pid,
                            focused_editable,
                            speech_secs,
                        )
                        .await;
                        if let dictation_core::TurnDecision::WaitMs(target_wait_ms) = eval.decision
                        {
                            let remaining_ms =
                                target_wait_ms.saturating_sub(silence_ms).max(450);
                            let used_smart_turn = eval.acoustic_eou.is_some();
                            set_ask_card_countdown_metadata(
                                &st,
                                &current_card_id,
                                Some((remaining_ms, eval.combined_score, used_smart_turn)),
                            );
                            ask_countdown = Some(AskAutoSendCountdown {
                                started_at: std::time::Instant::now(),
                                total_ms: remaining_ms,
                                prompt: candidate,
                                score: eval.combined_score,
                                used_smart_turn,
                            });
                        } else if !due_hold_retry && eval.suppressed_reason.is_none() {
                            // Borderline early acoustic Hold (~400ms silence): re-check once after
                            // sustained silence (1.65s) when the Smart Turn tail is cleanly quiet.
                            ask_hold_retry_pending = true;
                        }
                    }
                }
            } else {
                // External App Dictation (e.g., Orca, Claude, ChatGPT, Slack, Terminal):
                // 1. Track speech pauses & immediately abort any active countdown if the user
                //    resumes speaking or touches keyboard/mouse.
                // 2. Confirm trailing spoken submit keyword ("send it") after 250ms quiet tail,
                //    backspace-strip the trigger phrase, and press Enter / Cmd+Enter.
                // 3. For allowlisted Safe Auto-Submit apps (Orca, Claude, ChatGPT, etc.), run
                //    Smart Turn v3 end-of-turn detection with a visible, cancellable countdown.
                let cur_stt_cfg = st.settings.read().stt.clone();
                let submit_res = dictation_core::resolve_dictation_submit_policy(
                    &current_win.app_name,
                    &current_win.window_title,
                    current_win.url.as_deref(),
                    &cur_stt_cfg.dictation_auto_submit_apps,
                    cur_stt_cfg.dictation_auto_submit_enabled,
                    cur_stt_cfg.ask_send_keyword_enabled,
                );
                let speech_gate = (cur_stt_cfg.vad_threshold * 0.6).clamp(0.008, 0.04);
                let recent_len = sample_count.saturating_sub(prev_samples).min(pcm_slice.len());
                let recent_chunk = &pcm_slice[pcm_slice.len().saturating_sub(recent_len)..];
                // Use Silero-backed `engine.has_speech_in_slice` on a ~256ms tail window so
                // low-gain microphones (e.g. Fifine USB mics at ~0.001-0.009 raw RMS) accurately
                // detect speech activity and post-speech silence for Smart Turn auto-submit.
                let recent_scan_len = recent_len.max(4_096).min(pcm_slice.len());
                let recent_scan = &pcm_slice[pcm_slice.len().saturating_sub(recent_scan_len)..];
                let recent_is_speech = (!recent_chunk.is_empty()
                    && dictation_core::compute_rms(recent_chunk) >= speech_gate)
                    || (!recent_scan.is_empty() && engine.has_speech_in_slice(recent_scan));

                if recent_is_speech {
                    auto_armed_last_activity_at = std::time::Instant::now();
                    auto_send_suppressed_until_speech = false;
                    explicit_auto_send_cancel = false;
                    recently_interrupted_dictation_countdown = None;
                    first_user_interaction_at = None;
                    if current_orca_pane.is_none() && adapters::orca::is_orca_app(&current_win) {
                        current_orca_pane = adapters::current_cached_orca_pane_target();
                    }
                    if dictation_first_speech_samples.is_none() {
                        dictation_first_speech_samples = Some(sample_count);
                    }
                    dictation_last_speech_samples = sample_count;
                    dictation_last_speech_at = Some(std::time::Instant::now());
                    dictation_hold_retry_pending = false;
                    if dictation_countdown.take().is_some() {
                        set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                    }
                } else if user_interacted_since(last_injected_at) {
                    first_user_interaction_at.get_or_insert_with(std::time::Instant::now);
                    if let Some(cd) = dictation_countdown.take() {
                        set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                        // Preserve briefly so a click/Cmd+Tab that triggers SwitchContext ~50-250ms
                        // later still completes "Fire & Walk Away" instead of dropping the submit.
                        recently_interrupted_dictation_countdown =
                            Some((cd, std::time::Instant::now()));
                        auto_send_suppressed_until_speech = true;
                    }
                    pending_dictation_keyword_confirm = None;
                }

                // Confirm pending trailing spoken submit keyword after 250ms quiet tail.
                if let Some((seen_at_samples, bs, ref suffix, ref cleaned, submit_key)) =
                    pending_dictation_keyword_confirm.clone()
                {
                    let tail_quiet_samples: usize = 4_000;
                    let tail_start = pcm_slice.len().saturating_sub(tail_quiet_samples);
                    let tail_is_quiet = pcm_slice.len() >= tail_quiet_samples
                        && dictation_core::compute_rms(&pcm_slice[tail_start..]) < speech_gate
                        && !engine.has_speech_in_slice(&pcm_slice[tail_start..]);
                    if tail_is_quiet
                        && sample_count.saturating_sub(seen_at_samples) >= tail_quiet_samples
                        && !cleaned.trim().is_empty()
                    {
                        pending_dictation_keyword_confirm = None;
                        if dictation_countdown.take().is_some() {
                            set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                        }
                        let delivered = execute_external_dictation_submit(
                            current_pid,
                            submit_key,
                            Some((bs, suffix.clone())),
                        )
                        .await;
                        if delivered {
                            last_injected_at = Some(std::time::Instant::now());
                            last_word_injected_at = None;
                            recently_interrupted_dictation_countdown = None;
                            first_user_interaction_at = None;
                            explicit_auto_send_cancel = false;
                            dictation_first_speech_samples = None;
                            dictation_last_speech_samples = 0;
                            dictation_last_speech_at = None;
                            dictation_last_transcribed_samples = 0;
                            dictation_last_eval_samples = 0;
                            dictation_last_eval_text.clear();
                            dictation_hold_retry_pending = false;
                            auto_send_suppressed_until_speech = false;
                            let kw_pcm = if cur_stt_cfg.data_collection.mode
                                == VoiceDataCollectionMode::LocalOnly
                            {
                                Some(slice_live_utterance_pcm(
                                    base_sample,
                                    &pcm_slice,
                                    engine.window_start_sample,
                                ))
                            } else {
                                None
                            };
                            let kw_prompt = initial_prompt_clone.lock().clone();
                            if auto_armed {
                                seal_submitted_dictation_card_only(
                                    &st,
                                    &current_card_id,
                                    &current_display,
                                    cleaned,
                                    "sent",
                                    format!("✓ Sent to {current_display}"),
                                    engine.window_start_sample,
                                    sample_count,
                                    kw_prompt,
                                    kw_pcm,
                                );
                                stop_clone.store(true, Ordering::Relaxed);
                                crate::always_on_voice::spawn_return_auto_armed_to_standby(
                                    st.clone(),
                                    stop_clone.clone(),
                                );
                                break;
                            }
                            seal_submitted_dictation_and_open_next(
                                &st,
                                &mut current_card_id,
                                &card_id_clone,
                                &current_display,
                                &current_meta,
                                cleaned,
                                "sent",
                                format!("✓ Sent to {current_display}"),
                                &trace_clone,
                                &mut engine,
                                &typed_clone,
                                &engine_snapshot_clone,
                                sample_count,
                                kw_prompt,
                                kw_pcm,
                            );
                            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                            continue;
                        }
                    }
                }

                // Active Smart Turn auto-submit countdown expiry check (skipped in SwitchOnly armed mode).
                if let Some(cd) = dictation_countdown.as_ref() {
                    if !cd.armed_only
                        && cd.started_at.elapsed().as_millis() >= cd.total_ms as u128
                    {
                        let fired = dictation_countdown.take().unwrap();
                        set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                        tracing::info!(
                            score = format!("{:.2}", fired.score),
                            smart_turn = fired.used_smart_turn,
                            target = %fired.target_display,
                            "external dictation Smart Auto-Submit firing"
                        );
                        let delivered = execute_external_dictation_submit(
                            fired.target_pid,
                            fired.submit_key,
                            None,
                        )
                        .await;
                        if delivered {
                            let final_submitted = if !engine.typed_text.trim().is_empty() {
                                engine.typed_text.trim().to_string()
                            } else {
                                fired.typed_text.clone()
                            };
                            last_injected_at = Some(std::time::Instant::now());
                            last_word_injected_at = None;
                            recently_interrupted_dictation_countdown = None;
                            first_user_interaction_at = None;
                            explicit_auto_send_cancel = false;
                            dictation_first_speech_samples = None;
                            dictation_last_speech_samples = 0;
                            dictation_last_speech_at = None;
                            dictation_last_transcribed_samples = 0;
                            dictation_last_eval_samples = 0;
                            dictation_last_eval_text.clear();
                            dictation_hold_retry_pending = false;
                            auto_send_suppressed_until_speech = false;
                            let auto_pcm = if cur_stt_cfg.data_collection.mode
                                == VoiceDataCollectionMode::LocalOnly
                            {
                                Some(slice_live_utterance_pcm(
                                    base_sample,
                                    &pcm_slice,
                                    engine.window_start_sample,
                                ))
                            } else {
                                None
                            };
                            let auto_prompt = initial_prompt_clone.lock().clone();
                            if auto_armed {
                                seal_submitted_dictation_card_only(
                                    &st,
                                    &current_card_id,
                                    &current_display,
                                    &final_submitted,
                                    "sent",
                                    format!("✓ Auto-sent to {current_display}"),
                                    engine.window_start_sample,
                                    sample_count,
                                    auto_prompt,
                                    auto_pcm,
                                );
                                stop_clone.store(true, Ordering::Relaxed);
                                crate::always_on_voice::spawn_return_auto_armed_to_standby(
                                    st.clone(),
                                    stop_clone.clone(),
                                );
                                break;
                            }
                            seal_submitted_dictation_and_open_next(
                                &st,
                                &mut current_card_id,
                                &card_id_clone,
                                &current_display,
                                &current_meta,
                                &final_submitted,
                                "sent",
                                format!("✓ Auto-sent to {current_display}"),
                                &trace_clone,
                                &mut engine,
                                &typed_clone,
                                &engine_snapshot_clone,
                                sample_count,
                                auto_prompt,
                                auto_pcm,
                            );
                            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                            continue;
                        }
                    }
                } else if submit_res.policy == dictation_core::DictationSubmitPolicy::AutoSubmit
                    && !auto_send_suppressed_until_speech
                    && pending_dictation_keyword_confirm.is_none()
                    && !recent_is_speech
                    && !user_interacted_since(last_injected_at)
                {
                    let candidate = engine.typed_text.trim().to_string();
                    let has_unevaluated_update = !candidate.is_empty()
                        && (candidate != dictation_last_eval_text
                            || dictation_last_eval_samples
                                < dictation_last_speech_samples
                                    .max(dictation_last_transcribed_samples));
                    let speech_silence_ms = dictation_last_speech_at
                        .map(|t| t.elapsed().as_millis() as u64)
                        .unwrap_or(u64::MAX);
                    let word_type_silence_ms = last_word_injected_at
                        .map(|t| t.elapsed().as_millis() as u64)
                        .unwrap_or(u64::MAX);
                    let inject_settle_ok = last_injected_at
                        .map(|t| t.elapsed().as_millis() >= 120)
                        .unwrap_or(true);
                    let silence_ms = speech_silence_ms.min(word_type_silence_ms);
                    let due_hold_retry = dictation_hold_retry_pending
                        && !candidate.is_empty()
                        && (1_250..u64::MAX).contains(&silence_ms);
                    if inject_settle_ok
                        && ((has_unevaluated_update && (400..u64::MAX).contains(&silence_ms))
                            || due_hold_retry)
                    {
                        dictation_last_eval_samples = dictation_last_speech_samples
                            .max(dictation_last_transcribed_samples)
                            .max(sample_count);
                        dictation_last_eval_text = candidate.clone();
                        dictation_hold_retry_pending = false;
                        let can_accel = cur_stt_cfg.auto_submit_accelerate_on_switch
                            && submit_res.can_accelerate_on_switch;
                        if cur_stt_cfg.dictation_auto_submit_mode
                            == shared_types::DictationAutoSubmitMode::SwitchOnly
                        {
                            if can_accel {
                                if adapters::orca::is_orca_app(&current_win) {
                                    current_orca_pane = adapters::current_cached_orca_pane_target();
                                }
                                set_dictation_card_countdown_metadata(
                                    &st,
                                    &current_card_id,
                                    &current_display,
                                    true,
                                    true,
                                    Some((0, 1.0, false)),
                                );
                                dictation_countdown = Some(DictationAutoSubmitCountdown {
                                    started_at: std::time::Instant::now(),
                                    total_ms: 0,
                                    armed_only: true,
                                    typed_text: candidate,
                                    score: 1.0,
                                    used_smart_turn: false,
                                    submit_key: submit_res.submit_key,
                                    can_accelerate_on_switch: true,
                                    target_pid: current_pid,
                                    target_display: current_display.clone(),
                                    orca_pane: current_orca_pane.clone(),
                                });
                            }
                        } else {
                            let tail_start = pcm_slice
                                .len()
                                .saturating_sub(dictation_core::SMART_TURN_WINDOW_SAMPLES);
                            let tail_8s = pcm_slice[tail_start..].to_vec();
                            let speech_secs = dictation_first_speech_samples
                                .map(|s| sample_count.saturating_sub(s) as f32 / 16_000.0)
                                .unwrap_or(1.0);
                            // In external dictation mode, the user is intentionally dictating into
                            // an editable prompt box (e.g. Orca / Claude), so pass `focused_editable: false`
                            // to turn_detector's suppression guard which otherwise assumes editing a doc.
                            let eval = evaluate_ask_auto_send_turn(
                                &st,
                                tail_8s,
                                candidate.clone(),
                                current_pid,
                                false,
                                speech_secs,
                            )
                            .await;
                            let remaining_ms_opt = dictation_core::external_dictation_remaining_ms(
                                eval.decision,
                                eval.combined_score,
                                silence_ms,
                            );
                            trace_clone.lock().record_turn_eval(
                                &candidate,
                                &eval,
                                silence_ms,
                                due_hold_retry,
                                remaining_ms_opt,
                            );
                            tracing::info!(
                                target = %current_display,
                                candidate = %candidate,
                                decision = ?eval.decision,
                                combined = format!("{:.2}", eval.combined_score),
                                syntactic = format!("{:.2}", eval.syntactic_score),
                                acoustic_eou = ?eval.acoustic_eou,
                                suppressed = ?eval.suppressed_reason,
                                silence_ms,
                                remaining_ms = ?remaining_ms_opt,
                                due_hold_retry,
                                "external dictation Smart Turn evaluated"
                            );
                            if let Some(remaining_ms) = remaining_ms_opt {
                                let used_smart_turn = eval.acoustic_eou.is_some();
                                if adapters::orca::is_orca_app(&current_win) {
                                    current_orca_pane = adapters::current_cached_orca_pane_target();
                                }
                                set_dictation_card_countdown_metadata(
                                    &st,
                                    &current_card_id,
                                    &current_display,
                                    can_accel,
                                    false,
                                    Some((remaining_ms, eval.combined_score, used_smart_turn)),
                                );
                                dictation_countdown = Some(DictationAutoSubmitCountdown {
                                    started_at: std::time::Instant::now(),
                                    total_ms: remaining_ms,
                                    armed_only: false,
                                    typed_text: candidate,
                                    score: eval.combined_score,
                                    used_smart_turn,
                                    submit_key: submit_res.submit_key,
                                    can_accelerate_on_switch: can_accel,
                                    target_pid: current_pid,
                                    target_display: current_display.clone(),
                                    orca_pane: current_orca_pane.clone(),
                                });
                            } else if !due_hold_retry && eval.suppressed_reason.is_none() {
                                // Borderline early acoustic Hold (~550ms silence): re-check once
                                // after sustained silence (1.65s) so long utterances never stall.
                                dictation_hold_retry_pending = true;
                            }
                        }
                    }
                }
                // Focus-Armed Always-On idle standby return: after sustained silence with no
                // pending auto-submit countdown or keyword confirmation, return cleanly to silent
                // Silero VAD standby so the Metal GPU is freed immediately for Anchor Pill.
                if auto_armed
                    && dictation_countdown.is_none()
                    && pending_dictation_keyword_confirm.is_none()
                    && !recent_is_speech
                {
                    let standby_secs = cur_stt_cfg.always_on_idle_standby_secs.clamp(2, 30);
                    if auto_armed_last_activity_at.elapsed()
                        >= std::time::Duration::from_secs(standby_secs)
                    {
                        let typed = engine.typed_text.trim().to_string();
                        if typed.is_empty() {
                            st.dismiss_card(&current_card_id);
                        } else {
                            {
                                let mut guard = st.cards.write();
                                if let Some(c) = guard.iter_mut().find(|c| c.id == current_card_id)
                                {
                                    c.subtitle = Some(format!("Dictated into {current_display}"));
                                }
                            }
                            st.finish_card_if_streaming(
                                &current_card_id,
                                HudCardStatus::Done,
                                Some(typed.clone()),
                            );
                            let idle_pcm = if cur_stt_cfg.data_collection.mode
                                == VoiceDataCollectionMode::LocalOnly
                            {
                                Some(slice_live_utterance_pcm(
                                    base_sample,
                                    &pcm_slice,
                                    engine.window_start_sample,
                                ))
                            } else {
                                None
                            };
                            spawn_live_dictation_voice_dataset_recording(
                                st.clone(),
                                current_card_id.clone(),
                                typed,
                                engine.window_start_sample,
                                sample_count,
                                initial_prompt_clone.lock().clone(),
                                idle_pcm,
                            );
                        }
                        stop_clone.store(true, Ordering::Relaxed);
                        crate::always_on_voice::spawn_return_auto_armed_to_standby(
                            st.clone(),
                            stop_clone.clone(),
                        );
                        break;
                    }
                }
            }

            let Some(window_slice) = engine.slice_window_from(base_sample, &pcm_slice) else {
                // Idle-pause primary-model polish (dual-model always-on dictation):
                // Once streaming has parked asleep after >=800ms of silence, run a single
                // primary-model (`large-v3-turbo`, beam=3 + context prompt) polish pass so
                // streaming slips are fixed in place even when dictation is left always on.
                if let Some(polish_slice) = engine.plan_pause_polish_from(base_sample, &pcm_slice) {
                    if !user_interacted_since(last_injected_at) {
                        let polish_pcm = polish_slice.to_vec();
                        let active_prompt = initial_prompt_clone.lock().clone();
                        let progress_tx = st.events_tx.clone();
                        let polish_res = transcribe_embedded_whisper_pcm_detailed(
                            &stt_cfg,
                            polish_pcm,
                            active_prompt.as_deref(),
                            false,
                            false,
                            Some(stop_clone.clone()),
                            move |p| {
                                emit_whisper_download_progress(&progress_tx, p, true);
                            },
                        )
                        .await;

                        if stop_clone.load(Ordering::Relaxed) {
                            *engine_snapshot_clone.lock() = engine.clone();
                            break;
                        }
                        if st.hud_focused.load(Ordering::Relaxed) {
                            hud_was_focused = true;
                            *engine_snapshot_clone.lock() = engine.clone();
                            continue;
                        }

                        // Verify neither focus, physical keyboard/mouse input, nor resumed speech
                        // invalidated the cursor during the ~400ms primary-model polish pass.
                        let context_still_matches = {
                            let latest = st.focused_window.read().clone();
                            latest.as_ref().is_none_or(|w| {
                                let key_ok = w.context_key.is_none()
                                    || w.context_key == current_context_key;
                                let pid_ok =
                                    w.pid.is_none() || current_pid.is_none() || w.pid == current_pid;
                                key_ok && pid_ok
                            })
                        };
                        let user_touched_input = user_interacted_since(last_injected_at);
                        let resumed_speech = if context_still_matches && !user_touched_input {
                            let audio_chk = st.audio.clone();
                            let tail_opt = tokio::task::spawn_blocking(move || {
                                audio_chk
                                    .snapshot_pcm_16khz_window_if_ready(
                                        sample_count,
                                        320,
                                        sample_count,
                                        320,
                                        usize::MAX,
                                    )
                                    .ok()
                                    .and_then(|(_, buf)| buf)
                            })
                            .await
                            .ok()
                            .flatten();
                            tail_opt
                                .as_deref()
                                .is_some_and(|t| engine.has_speech_in_slice(t))
                        } else {
                            false
                        };

                        if context_still_matches && !user_touched_input && !resumed_speech {
                            if let Ok(res) = polish_res {
                                *infer_ms_clone.lock() = Some(res.inference_ms);
                                *model_id_clone.lock() = Some(res.model_id.clone());
                                let polished_cleaned = text_pipeline.apply(&res.text);
                                if let Some(plan) = engine.plan_pause_polish_diff(&polished_cleaned) {
                                    let typed_ok = if !current_dictates_to_app {
                                        // Ask HUD mode (e.g. Chrome): never inject keystrokes into the app.
                                        true
                                    } else if let Some((backspaces, ref insert)) = plan.delta {
                                        let insert_for_type = insert.clone();
                                        let pid_for_type = current_pid;
                                        let ok = tokio::task::spawn_blocking(move || {
                                            replace_tail_in_focused_app(
                                                pid_for_type,
                                                backspaces,
                                                &insert_for_type,
                                            )
                                        })
                                        .await
                                        .unwrap_or(false);
                                        if ok {
                                            let now = std::time::Instant::now();
                                            last_injected_at = Some(now);
                                            if backspaces > 0
                                                || insert.chars().any(|c| c.is_alphanumeric())
                                            {
                                                last_word_injected_at = Some(now);
                                            }
                                            user_touched_clone.store(false, Ordering::Relaxed);
                                        }
                                        ok
                                    } else {
                                        false
                                    };
                                    let hud_preview = engine.commit_pause_polish(&plan, typed_ok);
                                    *typed_clone.lock() = engine.typed_text.clone();
                                    *engine_snapshot_clone.lock() = engine.clone();
                                    // Keep Smart Turn auto-submit / Ask auto-send in sync after
                                    // pause-polish (e.g. when `large-v3-turbo` appends terminal
                                    // `?` or fixes trailing words after a slow streaming pass).
                                    if current_dictates_to_app {
                                        dictation_last_transcribed_samples =
                                            dictation_last_transcribed_samples.max(sample_count);
                                        if !engine.typed_text.trim().is_empty() {
                                            if dictation_first_speech_samples.is_none() {
                                                dictation_first_speech_samples =
                                                    Some(engine.window_start_sample);
                                            }
                                            if dictation_last_speech_at.is_none() {
                                                dictation_last_speech_at =
                                                    Some(std::time::Instant::now());
                                            }
                                            if plan.delta.is_some() {
                                                dictation_hold_retry_pending = false;
                                            }
                                        }
                                    } else {
                                        ask_last_transcribed_samples =
                                            ask_last_transcribed_samples.max(sample_count);
                                        if !engine.typed_text.trim().is_empty() {
                                            if ask_first_speech_samples.is_none() {
                                                ask_first_speech_samples =
                                                    Some(engine.window_start_sample);
                                            }
                                            if ask_last_speech_at.is_none() {
                                                ask_last_speech_at =
                                                    Some(std::time::Instant::now());
                                            }
                                            if plan.delta.is_some() {
                                                ask_hold_retry_pending = false;
                                            }
                                        }
                                    }
                                    let live_anomalies = {
                                        let mut trace = trace_clone.lock();
                                        trace.record_pass(
                                            sample_count,
                                            engine.window_start_sample,
                                            &res.model_id,
                                            res.inference_ms,
                                            &res.text,
                                            &plan,
                                            typed_ok,
                                            engine.typed_text.chars().count(),
                                        );
                                        trace.live_anomalies(&engine)
                                    };
                                    tracing::debug!(
                                        model = %res.model_id,
                                        infer_ms = format_args!("{:.0}", res.inference_ms),
                                        samples = sample_count,
                                        win_start = engine.window_start_sample,
                                        raw = %res.text.trim(),
                                        delta = ?plan.delta,
                                        strategy = ?plan.strategy,
                                        typed_ok,
                                        typed = %engine.typed_text,
                                        hud = %hud_preview,
                                        "live dictation pause polish"
                                    );
                                    let updated = {
                                        let mut guard = st.cards.write();
                                        if let Some(c) =
                                            guard.iter_mut().find(|c| c.id == current_card_id)
                                        {
                                            if current_dictates_to_app {
                                                c.subtitle = Some(format!(
                                                    "Streaming into {current_display} ({} · {:.0}ms polish)",
                                                    res.model_id, res.inference_ms
                                                ));
                                            }
                                            c.markdown = hud_preview;
                                            if current_dictates_to_app && !live_anomalies.is_empty() {
                                                if !c.metadata.is_object() {
                                                    c.metadata = json!({});
                                                }
                                                if let Some(obj) = c.metadata.as_object_mut() {
                                                    obj.insert(
                                                        "dictationAnomalies".to_string(),
                                                        json!(live_anomalies),
                                                    );
                                                }
                                            }
                                            c.updated_at = Utc::now();
                                            Some(c.clone())
                                        } else {
                                            None
                                        }
                                    };
                                    if let Some(c) = updated {
                                        let _ =
                                            st.events_tx.send(HudEvent::CardUpserted(Box::new(c)));
                                    }
                                }
                            }
                        } else {
                            tracing::debug!(
                                context_still_matches,
                                user_touched_input,
                                resumed_speech,
                                "skipped pause-polish OS edit due to concurrent user activity"
                            );
                        }
                    }
                }
                *engine_snapshot_clone.lock() = engine.clone();
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                continue;
            };
            {
                let mut trace = trace_clone.lock();
                if trace.has_new_rollover(&engine) {
                    trace.flush_to_disk("rollover", &engine, None, None);
                }
            }
            *engine_snapshot_clone.lock() = engine.clone();
            let pcm_window = window_slice.to_vec();

            let progress_tx = st.events_tx.clone();
            // Do NOT pass glossary `initial_prompt` ("Context terms: ...") to quantized streaming
            // models (`small.en-q5_1`, greedy beam=1): it doubles latency (~90ms -> ~170-300ms) and
            // degrades common phrases (e.g. "Was this updated?" -> "What's this updated?").
            // Reserve `initial_prompt` for `large-v3-turbo` (single-model streaming, pause-polish,
            // and final stop passes) where beam search benefits from screen/vocab context.
            let streaming_prompt = if dual_model {
                None
            } else {
                initial_prompt_clone.lock().clone()
            };
            let stt_res = transcribe_embedded_whisper_pcm_with_options(
                &stt_cfg,
                pcm_window,
                streaming_prompt.as_deref(),
                true,
                true,
                Some(stop_clone.clone()),
                move |p| {
                    emit_whisper_download_progress(&progress_tx, p, true);
                },
            )
            .await;

            if stop_clone.load(Ordering::Relaxed) {
                *engine_snapshot_clone.lock() = engine.clone();
                break;
            }
            if st.hud_focused.load(Ordering::Relaxed) {
                hud_was_focused = true;
                continue;
            }

            if let Ok((transcript, infer_ms, model_used)) = stt_res {
                *infer_ms_clone.lock() = Some(infer_ms);
                *model_id_clone.lock() = Some(model_used.clone());
                let cleaned_transcript = text_pipeline.apply(&transcript);
                // Re-verify focus, manual keyboard/mouse interaction, and episode-split flags right
                // before typing so a window switch or click during Whisper inference never injects
                // backspaces or characters into the wrong app/cursor position.
                let context_still_matches = {
                    let latest = st.focused_window.read().clone();
                    latest.as_ref().is_none_or(|w| {
                        let key_ok =
                            w.context_key.is_none() || w.context_key == current_context_key;
                        let pid_ok =
                            w.pid.is_none() || current_pid.is_none() || w.pid == current_pid;
                        key_ok && pid_ok
                    })
                };
                if !context_still_matches
                    || user_interacted_since(last_injected_at)
                    || split_episode_clone.load(Ordering::SeqCst)
                {
                    *engine_snapshot_clone.lock() = engine.clone();
                    continue;
                }
                if let Some(plan) = engine.plan_pass(sample_count, &cleaned_transcript) {
                    let typed_ok = if !current_dictates_to_app {
                        // Ask HUD mode (e.g. Chrome): stream live text to HUD card only;
                        // never inject OS keystrokes into a browser / non-input app.
                        true
                    } else if let Some((backspaces, ref insert)) = plan.delta {
                        let insert_for_type = insert.clone();
                        let pid_for_type = current_pid;
                        let ok = tokio::task::spawn_blocking(move || {
                            replace_tail_in_focused_app(pid_for_type, backspaces, &insert_for_type)
                        })
                        .await
                        .unwrap_or(false);
                        if ok {
                            let now = std::time::Instant::now();
                            last_injected_at = Some(now);
                            last_word_injected_at = Some(now);
                            user_touched_clone.store(false, Ordering::Relaxed);
                        }
                        ok
                    } else {
                        false
                    };

                    let hud_preview = engine.commit_pass(&plan, typed_ok);
                    if typed_ok || !cleaned_transcript.trim().is_empty() {
                        auto_armed_last_activity_at = std::time::Instant::now();
                    }
                    *typed_clone.lock() = engine.typed_text.clone();
                    *engine_snapshot_clone.lock() = engine.clone();
                    let live_anomalies = {
                        let mut trace = trace_clone.lock();
                        trace.record_pass(
                            sample_count,
                            engine.window_start_sample,
                            &model_used,
                            infer_ms,
                            &transcript,
                            &plan,
                            typed_ok,
                            engine.typed_text.chars().count(),
                        );
                        trace.live_anomalies(&engine)
                    };

                    tracing::debug!(
                        model = %model_used,
                        infer_ms = format_args!("{infer_ms:.0}"),
                        samples = sample_count,
                        win_start = engine.window_start_sample,
                        raw = %transcript.trim(),
                        delta = ?plan.delta,
                        strategy = ?plan.strategy,
                        typed_ok,
                        typed = %engine.typed_text,
                        hud = %hud_preview,
                        ask_mode = !current_dictates_to_app,
                        "live dictation pass"
                    );

                    // Show live partial transcript + real GPU ms latency in the HUD card.
                    {
                        let updated = {
                            let mut guard = st.cards.write();
                            if let Some(c) = guard.iter_mut().find(|c| c.id == current_card_id) {
                                if current_dictates_to_app {
                                    c.subtitle = Some(format!(
                                        "Streaming into {current_display} ({model_used} · {:.0}ms/pass)",
                                        infer_ms
                                    ));
                                }
                                c.markdown = hud_preview.clone();
                                if current_dictates_to_app && !live_anomalies.is_empty() {
                                    if !c.metadata.is_object() {
                                        c.metadata = json!({});
                                    }
                                    if let Some(obj) = c.metadata.as_object_mut() {
                                        obj.insert(
                                            "dictationAnomalies".to_string(),
                                            json!(live_anomalies),
                                        );
                                    }
                                }
                                c.updated_at = Utc::now();
                                Some(c.clone())
                            } else {
                                None
                            }
                        };
                        if let Some(c) = updated {
                            let _ = st.events_tx.send(HudEvent::CardUpserted(Box::new(c)));
                        }
                    }

                    // In continuous Ask HUD mode (e.g. switched from Orca -> Chrome), also detect
                    // the user's configured trailing send keyword (e.g. "... send it") so they can
                    // submit hands-free without touching the keyboard.
                    if !current_dictates_to_app {
                        ask_last_transcribed_samples = sample_count;
                        if let Some(ref prefix) = ask_amend_prefix {
                            let combined_preview =
                                combine_ask_amend_prompt(Some(prefix.as_str()), &hud_preview);
                            let updated = {
                                let mut guard = st.cards.write();
                                if let Some(c) =
                                    guard.iter_mut().find(|c| c.id == current_card_id)
                                {
                                    c.markdown = combined_preview;
                                    c.updated_at = Utc::now();
                                    Some(c.clone())
                                } else {
                                    None
                                }
                            };
                            if let Some(c) = updated {
                                let _ = st.events_tx.send(HudEvent::CardUpserted(Box::new(c)));
                            }
                        }
                        let (cur_stt_cfg, cur_hotkeys) = {
                            let s = st.settings.read();
                            (s.stt.clone(), s.hotkeys.clone())
                        };
                        let speech_gate = (cur_stt_cfg.vad_threshold * 0.6).clamp(0.008, 0.04);
                        let tail_quiet_samples: usize = 4_000;
                        let tail_start = pcm_slice.len().saturating_sub(tail_quiet_samples);
                        let tail_is_quiet = pcm_slice.len() >= tail_quiet_samples
                            && dictation_core::compute_rms(&pcm_slice[tail_start..]) < speech_gate;

                        let mut auto_submit_prompt: Option<String> = None;
                        if let Some(ref kw_spec) = active_ask_send_keyword(&cur_stt_cfg) {
                            if let Some(m) =
                                dictation_core::match_trailing_send_keyword(&hud_preview, kw_spec)
                            {
                                if !m.stripped_prompt.is_empty() {
                                    if tail_is_quiet {
                                        auto_submit_prompt = Some(m.stripped_prompt);
                                    } else {
                                        pending_ask_keyword_confirm = Some((
                                            sample_count,
                                            m.matched_keyword,
                                            m.stripped_prompt,
                                        ));
                                    }
                                }
                            } else {
                                pending_ask_keyword_confirm = None;
                            }
                        } else {
                            pending_ask_keyword_confirm = None;
                        }

                        if let Some(prompt) = auto_submit_prompt {
                            let prompt =
                                combine_ask_amend_prompt(ask_amend_prefix.as_deref(), &prompt);
                            pending_ask_keyword_confirm = None;
                            ask_first_speech_samples = None;
                            ask_last_speech_samples = 0;
                            ask_last_speech_at = None;
                            ask_last_transcribed_samples = 0;
                            ask_last_eval_samples = 0;
                            ask_last_eval_text.clear();
                            ask_hold_retry_pending = false;
                            if ask_countdown.take().is_some() {
                                set_ask_card_countdown_metadata(&st, &current_card_id, None);
                            }
                            ask_amend_prefix = None;
                            last_auto_sent_ask = None;
                            let _ = st.events_tx.send(HudEvent::VoiceTranscribed(
                                TranscriptSegment::new(
                                    TranscriptSpeaker::User,
                                    TranscriptSource::PushToTalk,
                                    prompt.clone(),
                                ),
                            ));
                            spawn_route_prompt_with_capture(
                                st.clone(),
                                Some(prompt),
                                None,
                                Some(AgentTargetKind::DirectVlm),
                                None,
                                "voice".to_string(),
                                None,
                                Vec::new(),
                                None,
                            );
                            engine.reset_for_context_switch(sample_count);
                            typed_clone.lock().clear();
                            *engine_snapshot_clone.lock() = engine.clone();
                            let updated = {
                                let mut guard = st.cards.write();
                                if let Some(c) =
                                    guard.iter_mut().find(|c| c.id == current_card_id)
                                {
                                    c.markdown.clear();
                                    c.subtitle = Some(format_ask_card_hint(
                                        &cur_stt_cfg,
                                        &cur_hotkeys,
                                        &current_display,
                                    ));
                                    c.updated_at = Utc::now();
                                    Some(c.clone())
                                } else {
                                    None
                                }
                            };
                            if let Some(c) = updated {
                                let _ = st.events_tx.send(HudEvent::CardUpserted(Box::new(c)));
                            }
                        }
                    } else {
                        // External app dictation post-pass: record latest transcribed speech sample
                        // for Smart Turn evaluation and check for trailing spoken submit keyword.
                        dictation_last_transcribed_samples = sample_count;
                        if !engine.typed_text.trim().is_empty() {
                            if dictation_first_speech_samples.is_none() {
                                dictation_first_speech_samples = Some(engine.window_start_sample);
                            }
                            dictation_last_speech_samples = dictation_last_speech_samples
                                .max(engine.last_speech_sample)
                                .max(sample_count);
                            if dictation_last_speech_at.is_none() {
                                dictation_last_speech_at = Some(std::time::Instant::now());
                            }
                        }
                        let cur_stt_cfg = st.settings.read().stt.clone();
                        let dev_rec_cfg = st.settings.read().dev_recorder.clone();
                        if effective_dev_recorder_enabled(&dev_rec_cfg)
                            && !dev_rec_cfg.voice_flag_phrases.trim().is_empty()
                        {
                            let flag_speech_gate =
                                (cur_stt_cfg.vad_threshold * 0.6).clamp(0.008, 0.04);
                            let flag_tail_quiet_samples: usize = 6_400; // 400ms quiet tail
                            let flag_tail_start =
                                pcm_slice.len().saturating_sub(flag_tail_quiet_samples);
                            let flag_tail_is_quiet = pcm_slice.len() >= flag_tail_quiet_samples
                                && dictation_core::compute_rms(&pcm_slice[flag_tail_start..])
                                    < flag_speech_gate;
                            if flag_tail_is_quiet {
                                if let Some(flag_match) = dictation_core::detect_voice_flag_phrase(
                                    &engine.typed_text,
                                    &dev_rec_cfg.voice_flag_phrases,
                                ) {
                                    if dictation_countdown.take().is_some() {
                                        set_card_auto_send_countdown_metadata(
                                            &st,
                                            &current_card_id,
                                            None,
                                        );
                                    }
                                    if flag_match.backspaces > 0 || !flag_match.suffix.is_empty() {
                                        let bs = flag_match.backspaces;
                                        let sfx = flag_match.suffix.clone();
                                        let pid = current_pid;
                                        let _ = tokio::task::spawn_blocking(move || {
                                            replace_tail_in_focused_app(pid, bs, &sfx)
                                        })
                                        .await;
                                        last_injected_at = Some(std::time::Instant::now());
                                    }
                                    engine.typed_text = flag_match.cleaned_prefix.clone();
                                    *typed_clone.lock() = engine.typed_text.clone();
                                    *engine_snapshot_clone.lock() = engine.clone();
                                    let st_flag = st.clone();
                                    let spoken_note = flag_match.spoken_note.clone();
                                    if spoken_note.is_empty() {
                                        stop_clone.store(true, Ordering::Relaxed);
                                        tauri::async_runtime::spawn(async move {
                                            let _ = crate::voice_flag::toggle_voice_flag_capture(
                                                st_flag,
                                                "voice_phrase",
                                                None,
                                                None,
                                            )
                                            .await;
                                        });
                                        break;
                                    } else {
                                        engine.reset_for_context_switch(sample_count);
                                        *typed_clone.lock() = String::new();
                                        *engine_snapshot_clone.lock() = engine.clone();
                                        dictation_first_speech_samples = None;
                                        dictation_last_speech_samples = 0;
                                        dictation_last_speech_at = None;
                                        dictation_last_transcribed_samples = 0;
                                        dictation_last_eval_samples = 0;
                                        dictation_last_eval_text.clear();
                                        tauri::async_runtime::spawn(async move {
                                            if let Err(err) =
                                                crate::voice_flag::save_spoken_phrase_flag(
                                                    st_flag,
                                                    spoken_note,
                                                    None,
                                                )
                                                .await
                                            {
                                                tracing::warn!(
                                                    %err,
                                                    "failed to save spoken voice-phrase flag"
                                                );
                                            }
                                        });
                                        continue;
                                    }
                                }
                            }
                        }
                        let submit_res = dictation_core::resolve_dictation_submit_policy(
                            &current_win.app_name,
                            &current_win.window_title,
                            current_win.url.as_deref(),
                            &cur_stt_cfg.dictation_auto_submit_apps,
                            cur_stt_cfg.dictation_auto_submit_enabled,
                            cur_stt_cfg.ask_send_keyword_enabled,
                        );
                        if submit_res.policy != dictation_core::DictationSubmitPolicy::Disabled {
                            let speech_gate =
                                (cur_stt_cfg.vad_threshold * 0.6).clamp(0.008, 0.04);
                            let tail_quiet_samples: usize = 4_000;
                            let tail_start = pcm_slice.len().saturating_sub(tail_quiet_samples);
                            let tail_is_quiet = pcm_slice.len() >= tail_quiet_samples
                                && dictation_core::compute_rms(&pcm_slice[tail_start..])
                                    < speech_gate;
                            if let Some(ref kw_spec) = active_ask_send_keyword(&cur_stt_cfg) {
                                if let Some((bs, suffix, cleaned)) =
                                    dictation_core::plan_external_keyword_strip(
                                        &engine.typed_text,
                                        kw_spec,
                                    )
                                {
                                    if tail_is_quiet {
                                        pending_dictation_keyword_confirm = None;
                                        if dictation_countdown.take().is_some() {
                                            set_card_auto_send_countdown_metadata(
                                                &st,
                                                &current_card_id,
                                                None,
                                            );
                                        }
                                        let delivered = execute_external_dictation_submit(
                                            current_pid,
                                            submit_res.submit_key,
                                            Some((bs, suffix)),
                                        )
                                        .await;
                                        if delivered {
                                            last_injected_at = Some(std::time::Instant::now());
                                            last_word_injected_at = None;
                                            recently_interrupted_dictation_countdown = None;
                                            first_user_interaction_at = None;
                                            explicit_auto_send_cancel = false;
                                            dictation_first_speech_samples = None;
                                            dictation_last_speech_samples = 0;
                                            dictation_last_speech_at = None;
                                            dictation_last_transcribed_samples = 0;
                                            dictation_last_eval_samples = 0;
                                            dictation_last_eval_text.clear();
                                            dictation_hold_retry_pending = false;
                                            auto_send_suppressed_until_speech = false;
                                            let post_kw_pcm = if cur_stt_cfg.data_collection.mode
                                                == VoiceDataCollectionMode::LocalOnly
                                            {
                                                Some(slice_live_utterance_pcm(
                                                    base_sample,
                                                    &pcm_slice,
                                                    engine.window_start_sample,
                                                ))
                                            } else {
                                                None
                                            };
                                            let post_kw_prompt =
                                                initial_prompt_clone.lock().clone();
                                            if auto_armed {
                                                seal_submitted_dictation_card_only(
                                                    &st,
                                                    &current_card_id,
                                                    &current_display,
                                                    &cleaned,
                                                    "sent",
                                                    format!("✓ Sent to {current_display}"),
                                                    engine.window_start_sample,
                                                    sample_count,
                                                    post_kw_prompt,
                                                    post_kw_pcm,
                                                );
                                                stop_clone.store(true, Ordering::Relaxed);
                                                crate::always_on_voice::spawn_return_auto_armed_to_standby(
                                                    st.clone(),
                                                    stop_clone.clone(),
                                                );
                                                break;
                                            }
                                            seal_submitted_dictation_and_open_next(
                                                &st,
                                                &mut current_card_id,
                                                &card_id_clone,
                                                &current_display,
                                                &current_meta,
                                                &cleaned,
                                                "sent",
                                                format!("✓ Sent to {current_display}"),
                                                &trace_clone,
                                                &mut engine,
                                                &typed_clone,
                                                &engine_snapshot_clone,
                                                sample_count,
                                                post_kw_prompt,
                                                post_kw_pcm,
                                            );
                                        }
                                    } else {
                                        pending_dictation_keyword_confirm = Some((
                                            sample_count,
                                            bs,
                                            suffix,
                                            cleaned,
                                            submit_res.submit_key,
                                        ));
                                    }
                                } else {
                                    pending_dictation_keyword_confirm = None;
                                }
                            } else {
                                pending_dictation_keyword_confirm = None;
                            }
                        } else {
                            pending_dictation_keyword_confirm = None;
                        }
                    }
                } else {
                    *engine_snapshot_clone.lock() = engine.clone();
                }
            }
        }
    });

    *state.live_dictation.lock() = Some(LiveDictationSession {
        auto_armed,
        stop_flag,
        split_episode_requested,
        ask_mode_active,
        send_ask_requested,
        cancel_auto_send_requested,
        target_pid,
        target_app_name,
        target_context_key,
        user_touched_after_inject,
        card_id,
        typed_text,
        engine_snapshot,
        trace_recorder,
        last_infer_ms,
        last_model_id,
        initial_prompt,
        handle,
    });
    true
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum AskKeywordStripOutcome {
    Unchanged(String),
    Stripped {
        prompt: String,
        matched_keyword: String,
    },
    EmptyAfterStrip {
        matched_keyword: String,
    },
}

fn active_ask_send_keyword(stt: &SttConfig) -> Option<String> {
    if !stt.ask_send_keyword_enabled {
        return None;
    }
    let spec = stt.ask_send_keyword.trim();
    if spec.is_empty() {
        return None;
    }
    dictation_core::primary_send_keyword(spec).map(|_| spec.to_string())
}

fn apply_ask_send_keyword_strip(transcript: &str, stt: &SttConfig) -> AskKeywordStripOutcome {
    let Some(keyword_spec) = active_ask_send_keyword(stt) else {
        return AskKeywordStripOutcome::Unchanged(transcript.to_string());
    };
    match dictation_core::match_trailing_send_keyword(transcript, &keyword_spec) {
        Some(m) if m.stripped_prompt.is_empty() => AskKeywordStripOutcome::EmptyAfterStrip {
            matched_keyword: m.matched_keyword,
        },
        Some(m) => AskKeywordStripOutcome::Stripped {
            prompt: m.stripped_prompt,
            matched_keyword: m.matched_keyword,
        },
        None => AskKeywordStripOutcome::Unchanged(transcript.to_string()),
    }
}

fn should_trigger_ask_keyword_submit(
    keyword_match: &dictation_core::TrailingKeywordMatch,
    sample_count: usize,
    tail_window_samples: usize,
    had_prior_speech: bool,
    tail_is_quiet: bool,
) -> bool {
    let has_prompt_before_keyword = !keyword_match.stripped_prompt.is_empty()
        || (sample_count > tail_window_samples && had_prior_speech);
    has_prompt_before_keyword && tail_is_quiet
}

fn format_hotkey_label_for_platform(spec: &str) -> String {
    let raw = spec.trim();
    if raw.is_empty() {
        return String::new();
    }
    let is_mac = cfg!(target_os = "macos");
    let parts: Vec<String> = raw
        .split('+')
        .map(|part| {
            let trimmed = part.trim();
            let lower = trimmed.to_ascii_lowercase();
            if is_mac {
                match lower.as_str() {
                    "commandorcontrol" | "cmdorctrl" | "command" | "cmd" | "super" => {
                        "⌘".to_string()
                    }
                    "control" | "ctrl" => "⌃".to_string(),
                    "alt" | "option" => "⌥".to_string(),
                    "shift" => "⇧".to_string(),
                    "space" => "Space".to_string(),
                    "enter" | "return" => "↩".to_string(),
                    "slash" => "/".to_string(),
                    _ if trimmed.len() == 1 => trimmed.to_ascii_uppercase(),
                    _ => trimmed.to_string(),
                }
            } else {
                match lower.as_str() {
                    "commandorcontrol" | "cmdorctrl" | "control" | "ctrl" => "Ctrl".to_string(),
                    "command" | "cmd" | "super" => "Super".to_string(),
                    "alt" | "option" => "Alt".to_string(),
                    "shift" => "Shift".to_string(),
                    "space" => "Space".to_string(),
                    "enter" | "return" => "Enter".to_string(),
                    "slash" => "/".to_string(),
                    _ if trimmed.len() == 1 => trimmed.to_ascii_uppercase(),
                    _ => trimmed.to_string(),
                }
            }
        })
        .collect();
    if is_mac {
        parts.join("")
    } else {
        parts.join("+")
    }
}

const ASK_AUTO_SEND_AMEND_WINDOW_MS: u64 = 1_800;

#[derive(Debug, Clone)]
struct AskAutoSendCountdown {
    started_at: std::time::Instant,
    total_ms: u64,
    prompt: String,
    score: f32,
    used_smart_turn: bool,
}

#[derive(Debug, Clone)]
struct DictationAutoSubmitCountdown {
    started_at: std::time::Instant,
    total_ms: u64,
    armed_only: bool,
    typed_text: String,
    score: f32,
    used_smart_turn: bool,
    submit_key: dictation_core::SubmitKeyKind,
    can_accelerate_on_switch: bool,
    target_pid: Option<u32>,
    target_display: String,
    orca_pane: Option<(String, Option<String>)>,
}

struct AutoSendCountdownUiMeta<'a> {
    total_ms: u64,
    score: f32,
    used_smart_turn: bool,
    kind: &'a str,
    target_label: &'a str,
    can_accelerate: bool,
    armed_only: bool,
}

#[derive(Debug, Clone)]
struct LastAutoSentAsk {
    sent_at: std::time::Instant,
    prompt: String,
    pre_send_card_ids: std::collections::HashSet<String>,
}

fn combine_ask_amend_prompt(prefix: Option<&str>, current: &str) -> String {
    let cur = current.trim();
    let Some(pre) = prefix.map(str::trim).filter(|s| !s.is_empty()) else {
        return cur.to_string();
    };
    if cur.is_empty() {
        return pre.to_string();
    }
    let pre_low = pre.to_ascii_lowercase();
    let cur_low = cur.to_ascii_lowercase();
    if cur_low.starts_with(&pre_low) {
        return cur.to_string();
    }
    format!("{pre} {cur}")
}

fn set_card_auto_send_countdown_metadata(
    state: &AppState,
    card_id: &str,
    countdown: Option<AutoSendCountdownUiMeta<'_>>,
) {
    // Only capture global Esc while an automatic timer is actively ticking (never hijack Esc
    // indefinitely in SwitchOnly armed mode).
    set_cancel_auto_send_hotkey_armed(state, countdown.as_ref().is_some_and(|m| !m.armed_only));
    let updated = {
        let mut guard = state.cards.write();
        if let Some(c) = guard.iter_mut().find(|c| c.id == card_id) {
            if !c.metadata.is_object() {
                c.metadata = json!({});
            }
            let obj = c.metadata.as_object_mut().expect("metadata object");
            match countdown {
                Some(meta) => {
                    obj.insert("autoSendTotalMs".to_string(), json!(meta.total_ms));
                    obj.insert(
                        "autoSendStartedAtMs".to_string(),
                        json!(Utc::now().timestamp_millis()),
                    );
                    obj.insert(
                        "autoSendScore".to_string(),
                        json!((meta.score * 100.0).round() / 100.0),
                    );
                    obj.insert(
                        "autoSendMode".to_string(),
                        json!(if meta.armed_only {
                            "switch-only"
                        } else if meta.used_smart_turn {
                            "smart-turn"
                        } else {
                            "linguistic"
                        }),
                    );
                    obj.insert("autoSendKind".to_string(), json!(meta.kind));
                    obj.insert("autoSendTarget".to_string(), json!(meta.target_label));
                    obj.insert(
                        "autoSendCanAccelerate".to_string(),
                        json!(meta.can_accelerate),
                    );
                    obj.insert("autoSendArmedOnly".to_string(), json!(meta.armed_only));
                    obj.remove("autoSendStatus");
                    c.updated_at = Utc::now();
                    Some(c.clone())
                }
                None => {
                    let removed = obj.remove("autoSendTotalMs").is_some()
                        | obj.remove("autoSendStartedAtMs").is_some()
                        | obj.remove("autoSendScore").is_some()
                        | obj.remove("autoSendMode").is_some()
                        | obj.remove("autoSendKind").is_some()
                        | obj.remove("autoSendTarget").is_some()
                        | obj.remove("autoSendCanAccelerate").is_some()
                        | obj.remove("autoSendArmedOnly").is_some();
                    if removed {
                        c.updated_at = Utc::now();
                        Some(c.clone())
                    } else {
                        None
                    }
                }
            }
        } else {
            None
        }
    };
    if let Some(card) = updated {
        let _ = state.events_tx.send(HudEvent::CardUpserted(Box::new(card)));
    }
}

fn set_ask_card_countdown_metadata(
    state: &AppState,
    card_id: &str,
    countdown: Option<(u64, f32, bool)>,
) {
    let can_accelerate = state.settings.read().stt.auto_submit_accelerate_on_switch;
    let meta = countdown.map(|(total_ms, score, used_smart_turn)| AutoSendCountdownUiMeta {
        total_ms,
        score,
        used_smart_turn,
        kind: "ask",
        target_label: "Ask HUD",
        can_accelerate,
        armed_only: false,
    });
    set_card_auto_send_countdown_metadata(state, card_id, meta);
}

fn set_dictation_card_countdown_metadata(
    state: &AppState,
    card_id: &str,
    target_label: &str,
    can_accelerate: bool,
    armed_only: bool,
    countdown: Option<(u64, f32, bool)>,
) {
    let meta = countdown.map(|(total_ms, score, used_smart_turn)| AutoSendCountdownUiMeta {
        total_ms,
        score,
        used_smart_turn,
        kind: "dictation",
        target_label,
        can_accelerate,
        armed_only,
    });
    set_card_auto_send_countdown_metadata(state, card_id, meta);
}

fn slice_live_utterance_pcm(
    base_sample: usize,
    pcm_slice: &[f32],
    window_start_sample: usize,
) -> Vec<f32> {
    let rel_start = window_start_sample
        .saturating_sub(base_sample)
        .min(pcm_slice.len());
    let mut slice = &pcm_slice[rel_start..];
    if slice.len() > dictation_trace::MAX_REPRO_PCM_SAMPLES {
        slice = &slice[slice.len() - dictation_trace::MAX_REPRO_PCM_SAMPLES..];
    }
    slice.to_vec()
}

#[allow(clippy::too_many_arguments)]
fn spawn_live_dictation_voice_dataset_recording(
    state: AppState,
    card_id: String,
    final_text: String,
    window_start_sample: usize,
    sample_count: usize,
    initial_prompt_used: Option<String>,
    pcm_override: Option<Vec<f32>>,
) {
    let trimmed = final_text.trim().to_string();
    if trimmed.is_empty() {
        return;
    }
    let stt_cfg = state.settings.read().stt.clone();
    let wants_dataset = stt_cfg.data_collection.mode == VoiceDataCollectionMode::LocalOnly;
    if !wants_dataset && !stt_cfg.auto_learn_vocabulary {
        return;
    }

    let streaming_model = stt_cfg
        .streaming_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let final_model = stt_cfg.model.clone();

    if !wants_dataset {
        spawn_voice_usage_recording(
            state,
            stt_cfg,
            Some(card_id),
            Vec::new(),
            streaming_model,
            final_model,
            Some(trimmed.clone()),
            trimmed,
            None,
            None,
            None,
            initial_prompt_used,
        );
        return;
    }

    if let Some(mut pcm) = pcm_override {
        if pcm.len() > dictation_trace::MAX_REPRO_PCM_SAMPLES {
            let excess = pcm.len() - dictation_trace::MAX_REPRO_PCM_SAMPLES;
            pcm.drain(..excess);
        }
        spawn_voice_usage_recording(
            state,
            stt_cfg,
            Some(card_id),
            pcm,
            streaming_model,
            final_model,
            Some(trimmed.clone()),
            trimmed,
            None,
            None,
            None,
            initial_prompt_used,
        );
        return;
    }

    tauri::async_runtime::spawn(async move {
        let audio = state.audio.clone();
        let wanted_len = sample_count
            .saturating_sub(window_start_sample)
            .clamp(8_000, dictation_trace::MAX_REPRO_PCM_SAMPLES);
        let pcm = tokio::task::spawn_blocking(move || {
            let slice = audio
                .snapshot_pcm_16khz_window_if_ready(
                    window_start_sample,
                    0,
                    window_start_sample,
                    0,
                    dictation_trace::MAX_REPRO_PCM_SAMPLES,
                )
                .ok()
                .and_then(|(_, opt)| opt)
                .unwrap_or_default();
            let mut out = if slice.len() >= 8_000 {
                slice
            } else {
                audio
                    .snapshot_pcm_16khz_tail(wanted_len)
                    .unwrap_or_default()
            };
            if out.len() > dictation_trace::MAX_REPRO_PCM_SAMPLES {
                let excess = out.len() - dictation_trace::MAX_REPRO_PCM_SAMPLES;
                out.drain(..excess);
            }
            out
        })
        .await
        .unwrap_or_default();

        spawn_voice_usage_recording(
            state,
            stt_cfg,
            Some(card_id),
            pcm,
            streaming_model,
            final_model,
            Some(trimmed.clone()),
            trimmed,
            None,
            None,
            None,
            initial_prompt_used,
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn seal_submitted_dictation_card_only(
    state: &AppState,
    current_card_id: &str,
    current_display: &str,
    submitted_text: &str,
    status_tag: &str,
    subtitle_label: String,
    window_start_sample: usize,
    sample_count: usize,
    initial_prompt_used: Option<String>,
    utterance_pcm: Option<Vec<f32>>,
) {
    set_card_auto_send_countdown_metadata(state, current_card_id, None);
    {
        let mut guard = state.cards.write();
        if let Some(c) = guard.iter_mut().find(|c| c.id == current_card_id) {
            c.subtitle = Some(subtitle_label);
            if !c.metadata.is_object() {
                c.metadata = json!({});
            }
            if let Some(obj) = c.metadata.as_object_mut() {
                obj.insert("autoSendStatus".to_string(), json!(status_tag));
                obj.insert("autoSendTarget".to_string(), json!(current_display));
            }
        }
    }
    state.finish_card_if_streaming(
        current_card_id,
        HudCardStatus::Done,
        if submitted_text.trim().is_empty() {
            None
        } else {
            Some(submitted_text.trim().to_string())
        },
    );
    spawn_live_dictation_voice_dataset_recording(
        state.clone(),
        current_card_id.to_string(),
        submitted_text.to_string(),
        window_start_sample,
        sample_count,
        initial_prompt_used,
        utterance_pcm,
    );
}

#[allow(clippy::too_many_arguments)]
fn seal_submitted_dictation_and_open_next(
    state: &AppState,
    current_card_id: &mut String,
    card_id_shared: &Arc<Mutex<String>>,
    current_display: &str,
    current_meta: &serde_json::Value,
    submitted_text: &str,
    status_tag: &str,
    subtitle_label: String,
    trace_shared: &Arc<Mutex<DictationTraceRecorder>>,
    engine: &mut LiveDictationEngine,
    typed_shared: &Arc<Mutex<String>>,
    engine_snapshot_shared: &Arc<Mutex<LiveDictationEngine>>,
    reset_sample_count: usize,
    initial_prompt_used: Option<String>,
    utterance_pcm: Option<Vec<f32>>,
) {
    let sealed_card_id = current_card_id.clone();
    let sealed_window_start = engine.window_start_sample;
    set_card_auto_send_countdown_metadata(state, current_card_id, None);
    {
        let mut guard = state.cards.write();
        if let Some(c) = guard.iter_mut().find(|c| c.id == *current_card_id) {
            c.subtitle = Some(subtitle_label);
            if !c.metadata.is_object() {
                c.metadata = json!({});
            }
            if let Some(obj) = c.metadata.as_object_mut() {
                obj.insert("autoSendStatus".to_string(), json!(status_tag));
                obj.insert("autoSendTarget".to_string(), json!(current_display));
            }
        }
    }
    state.finish_card_if_streaming(
        current_card_id,
        HudCardStatus::Done,
        if submitted_text.trim().is_empty() {
            None
        } else {
            Some(submitted_text.trim().to_string())
        },
    );
    spawn_live_dictation_voice_dataset_recording(
        state.clone(),
        sealed_card_id,
        submitted_text.to_string(),
        sealed_window_start,
        reset_sample_count,
        initial_prompt_used,
        utterance_pcm,
    );

    let mut next_card = HudCard::new(
        "Live Dictation",
        Some(format!("Streaming into {current_display}...")),
        String::new(),
        "live-dictation",
        HudCardStatus::Streaming,
    );
    next_card.metadata = current_meta.clone();
    let inserted = state.upsert_card(next_card);
    *current_card_id = inserted.id;
    *card_id_shared.lock() = current_card_id.clone();

    let _ = trace_shared.lock().start_new_episode(
        "auto_submit",
        current_card_id.clone(),
        current_display.to_string(),
        engine,
    );
    engine.reset_for_context_switch(reset_sample_count);
    typed_shared.lock().clear();
    *engine_snapshot_shared.lock() = engine.clone();
}

async fn execute_external_dictation_submit(
    target_pid: Option<u32>,
    submit_key: dictation_core::SubmitKeyKind,
    keyword_strip: Option<(usize, String)>,
) -> bool {
    let use_cmd_enter = submit_key == dictation_core::SubmitKeyKind::CmdReturn;
    tokio::task::spawn_blocking(move || {
        if let Some((bs, suffix)) = keyword_strip {
            if bs > 0 || !suffix.is_empty() {
                let _ = replace_tail_in_focused_app(target_pid, bs, &suffix);
                std::thread::sleep(std::time::Duration::from_millis(45));
            }
        }
        press_submit_key_in_app(target_pid, use_cmd_enter, false)
    })
    .await
    .unwrap_or(false)
}

fn abort_recent_auto_sent_ask(
    state: &AppState,
    pre_send_card_ids: &std::collections::HashSet<String>,
) {
    if let Some(handle) = state.active_stream_task.lock().take() {
        handle.abort();
    }
    let to_dismiss: Vec<String> = {
        let guard = state.cards.read();
        guard
            .iter()
            .filter(|c| {
                !pre_send_card_ids.contains(&c.id)
                    && c.source != "ask-listening"
                    && c.source != "live-dictation"
            })
            .map(|c| c.id.clone())
            .collect()
    };
    for cid in to_dismiss {
        state.dismiss_card(&cid);
    }
}

async fn evaluate_ask_auto_send_turn(
    state: &AppState,
    pcm_tail_8s: Vec<f32>,
    transcript: String,
    target_pid: Option<u32>,
    focused_editable: bool,
    speech_duration_secs: f32,
) -> dictation_core::TurnEvaluation {
    let in_active_call = state.call_mode_active.load(Ordering::Relaxed);
    let vad_threshold = state.settings.read().stt.vad_threshold;
    tokio::task::spawn_blocking(move || {
        // Apply high-pass filter + AGC before Smart Turn v3 so low-gain USB microphones
        // (e.g. ~0.001 raw RMS) produce clean speech prosody features just like Whisper sees.
        let mut processed_tail = pcm_tail_8s;
        dictation_core::process_mic_pcm(&mut processed_tail, vad_threshold);
        let p_eou = predict_smart_turn_eou(&processed_tail);
        let has_selected_text = target_pid.and_then(inspect_selected_text).is_some();
        let idle_keyboard_secs = seconds_since_last_user_input().unwrap_or(2.0) as f32;
        let signals = dictation_core::TurnContextSignals {
            has_selected_text,
            idle_keyboard_secs,
            focused_element_editable: focused_editable,
            in_active_call,
            speech_duration_secs,
        };
        dictation_core::compute_adaptive_turn_score(p_eou, &transcript, &signals)
    })
    .await
    .unwrap_or(dictation_core::TurnEvaluation {
        decision: dictation_core::TurnDecision::Hold,
        combined_score: 0.0,
        syntactic_score: 0.0,
        acoustic_eou: None,
        context_score: 0.0,
        suppressed_reason: Some("worker_error"),
    })
}

fn format_ask_card_hint(
    stt: &SttConfig,
    hotkeys: &shared_types::HotkeyConfig,
    ask_display: &str,
) -> String {
    let send_key = format_hotkey_label_for_platform(&hotkeys.send_ask);
    let ptt_key = format_hotkey_label_for_platform(&hotkeys.push_to_talk);
    let primary_kw = active_ask_send_keyword(stt)
        .and_then(|spec| dictation_core::primary_send_keyword(&spec));
    if stt.ask_auto_send_enabled && stt.provider == SttProviderKind::LocalWhisper {
        return match (primary_kw, !send_key.is_empty()) {
            (Some(kw), true) => format!(
                "Listening about {ask_display} · auto-sends on pause, {send_key}, or say \"{kw}\""
            ),
            (Some(kw), false) => format!(
                "Listening about {ask_display} · auto-sends on pause or say \"{kw}\""
            ),
            (None, true) => format!(
                "Listening about {ask_display} · auto-sends on pause (or {send_key})"
            ),
            (None, false) => format!("Listening about {ask_display} · auto-sends on pause"),
        };
    }
    match (primary_kw, !send_key.is_empty()) {
        (Some(kw), true) => {
            format!("Listening about {ask_display} · press {send_key} or say \"{kw}\" to send")
        }
        (Some(kw), false) => {
            format!("Listening about {ask_display} · say \"{kw}\" or tap {ptt_key} to send")
        }
        (None, true) => {
            format!("Listening about {ask_display} · press {send_key} or tap {ptt_key} to send")
        }
        (None, false) => format!("Listening about {ask_display} · tap {ptt_key} to send"),
    }
}

fn format_ask_listening_message(
    stt: &SttConfig,
    hotkeys: &shared_types::HotkeyConfig,
    ask_app_label: &str,
    toggled: bool,
    clicked_mic: bool,
) -> String {
    let send_key = format_hotkey_label_for_platform(&hotkeys.send_ask);
    let ptt_key = format_hotkey_label_for_platform(&hotkeys.push_to_talk);
    let send_hint = if !send_key.is_empty() {
        format!("press {send_key}")
    } else {
        format!("tap {ptt_key}")
    };
    let primary_kw = active_ask_send_keyword(stt)
        .and_then(|spec| dictation_core::primary_send_keyword(&spec));
    let can_auto_stop = stt.provider == SttProviderKind::LocalWhisper;
    if stt.ask_auto_send_enabled && can_auto_stop {
        let suffix = match primary_kw {
            Some(kw) => format!("auto-sends on pause, {send_hint}, or say \"{kw}\""),
            None => format!("auto-sends on pause ({send_hint} to send now)"),
        };
        if !ask_app_label.is_empty() {
            return format!("Ask HUD ({ask_app_label}) — {suffix}");
        }
        return format!("Ask HUD — {suffix}");
    }
    if let Some(kw) = primary_kw.filter(|_| can_auto_stop) {
        if !ask_app_label.is_empty() {
            return format!(
                "Ask HUD ({ask_app_label}) — {send_hint} or say \"{kw}\" to send"
            );
        }
        return format!("Ask HUD — {send_hint} or say \"{kw}\" to send");
    }
    if clicked_mic {
        if !ask_app_label.is_empty() {
            format!("Ask HUD ({ask_app_label}) — {send_hint} or click Send")
        } else {
            format!("Ask HUD — {send_hint} or click Send")
        }
    } else if !ask_app_label.is_empty() {
        if toggled {
            format!("Ask HUD ({ask_app_label}) — {send_hint} or tap {ptt_key} to send")
        } else {
            format!("Ask HUD ({ask_app_label}) — release, {send_hint}, or tap {ptt_key}")
        }
    } else if toggled {
        format!("Ask HUD — {send_hint} or tap {ptt_key} to send")
    } else {
        format!("Ask HUD — {send_hint}, release, or tap {ptt_key} to send")
    }
}

fn is_ask_voice_listening_active(state: &AppState) -> bool {
    if state.ask_keyword_listener.lock().is_some() {
        return true;
    }
    state
        .live_dictation
        .lock()
        .as_ref()
        .is_some_and(|s| s.ask_mode_active.load(Ordering::SeqCst))
}

fn is_voice_send_shortcut_needed(state: &AppState) -> bool {
    state.live_dictation.lock().is_some() || state.ask_keyword_listener.lock().is_some()
}

fn set_ask_send_hotkey_armed(state: &AppState, armed: bool) {
    let app_opt = state.app_handle.lock().clone();
    let Some(app) = app_opt else {
        return;
    };
    let mut guard = state.armed_ask_send_shortcut.lock();
    if !armed {
        if let Some(prev) = guard.take() {
            let _ = app.global_shortcut().unregister(prev);
        }
        return;
    }
    let spec = state.settings.read().hotkeys.send_ask.clone();
    let Ok(shortcut) = spec.parse::<Shortcut>() else {
        tracing::warn!(spec, "invalid send_ask hotkey specification");
        return;
    };
    if *guard == Some(shortcut) {
        return;
    }
    if let Some(prev) = guard.take() {
        let _ = app.global_shortcut().unregister(prev);
    }
    let st = state.clone();
    let app_h = app.clone();
    match app
        .global_shortcut()
        .on_shortcut(shortcut, move |_app, _sc, event| {
            if event.state() == ShortcutState::Pressed {
                if is_ask_voice_listening_active(&st) {
                    show_window(&app_h);
                }
                let _ = trigger_send_active_voice(&st);
            }
        }) {
        Ok(()) => {
            *guard = Some(shortcut);
        }
        Err(err) => {
            tracing::warn!(spec, %err, "failed to arm contextual send_ask shortcut");
        }
    }
}

fn set_cancel_auto_send_hotkey_armed(state: &AppState, armed: bool) {
    let app_opt = state.app_handle.lock().clone();
    let Some(app) = app_opt else {
        return;
    };
    let mut guard = state.armed_cancel_auto_send_shortcut.lock();
    if !armed {
        if let Some(prev) = guard.take() {
            let _ = app.global_shortcut().unregister(prev);
        }
        return;
    }
    let spec = state.settings.read().hotkeys.cancel_auto_send.clone();
    if spec.trim().is_empty() {
        return;
    }
    let Ok(shortcut) = spec.parse::<Shortcut>() else {
        tracing::warn!(spec, "invalid cancel_auto_send hotkey specification");
        return;
    };
    if *guard == Some(shortcut) {
        return;
    }
    if let Some(prev) = guard.take() {
        let _ = app.global_shortcut().unregister(prev);
    }
    let st = state.clone();
    match app
        .global_shortcut()
        .on_shortcut(shortcut, move |_app, _sc, event| {
            if event.state() == ShortcutState::Pressed {
                let _ = trigger_cancel_active_auto_send(&st);
            }
        }) {
        Ok(()) => {
            *guard = Some(shortcut);
        }
        Err(err) => {
            tracing::warn!(spec, %err, "failed to arm contextual cancel_auto_send shortcut");
        }
    }
}

struct DisarmAskSendHotkeyGuard(AppState);

impl Drop for DisarmAskSendHotkeyGuard {
    fn drop(&mut self) {
        set_cancel_auto_send_hotkey_armed(&self.0, false);
        if !is_voice_send_shortcut_needed(&self.0) {
            set_ask_send_hotkey_armed(&self.0, false);
        }
    }
}

fn trigger_send_active_voice(state: &AppState) -> bool {
    if let Some(session) = state.live_dictation.lock().as_ref() {
        session.send_ask_requested.store(true, Ordering::SeqCst);
        return true;
    }
    trigger_send_active_ask_voice(state)
}

fn trigger_cancel_active_auto_send(state: &AppState) -> bool {
    set_cancel_auto_send_hotkey_armed(state, false);
    if let Some(session) = state.live_dictation.lock().as_ref() {
        session.cancel_auto_send_requested.store(true, Ordering::SeqCst);
        return true;
    }
    if let Some(listener) = state.ask_keyword_listener.lock().as_ref() {
        listener
            .cancel_auto_send_requested
            .store(true, Ordering::SeqCst);
        return true;
    }
    false
}

fn trigger_send_active_ask_voice(state: &AppState) -> bool {
    if let Some(session) = state.live_dictation.lock().as_ref() {
        if session.ask_mode_active.load(Ordering::SeqCst) {
            session.send_ask_requested.store(true, Ordering::SeqCst);
            return true;
        }
    }
    if state.ask_keyword_listener.lock().is_some()
        || (state.audio.is_recording() && !should_voice_dictate_to_focused_app(state))
    {
        state.ptt_toggle_active.store(false, Ordering::Relaxed);
        *state.ptt_pressed_at.lock() = None;
        spawn_stop_voice_and_route(state.clone());
        return true;
    }
    false
}

fn abort_ask_keyword_listener(state: &AppState) {
    if let Some(prev) = state.ask_keyword_listener.lock().take() {
        prev.stop_flag.store(true, Ordering::Relaxed);
        prev.handle.abort();
        state.dismiss_card(&prev.card_id);
    }
    set_cancel_auto_send_hotkey_armed(state, false);
    if !is_voice_send_shortcut_needed(state) {
        set_ask_send_hotkey_armed(state, false);
    }
}

/// Spawns a live streaming voice preview & optional send-keyword listener while recording in Ask
/// mode so the user sees every word they are sending to Ask HUD in real time (e.g. while focused
/// on Google Chrome on another screen) and can say their configured trailing keyword to submit.
fn maybe_start_ask_keyword_listener(
    state: &AppState,
    session_gen: u64,
    captured_win: Option<shared_types::ActiveWindowInfo>,
) -> bool {
    abort_ask_keyword_listener(state);

    let (stt_cfg, hotkeys, primary_model_name, active_target) = {
        let s = state.settings.read();
        let mut target = s.active_target.clone();
        target.kind = AgentTargetKind::DirectVlm;
        (
            s.stt.clone(),
            s.hotkeys.clone(),
            s.primary_model.model.clone(),
            target,
        )
    };
    if stt_cfg.provider != SttProviderKind::LocalWhisper {
        return false;
    }
    let keyword_spec = active_ask_send_keyword(&stt_cfg);

    let mut target_win = captured_win
        .or_else(|| state.focused_window.read().clone())
        .unwrap_or_else(inspect_focused_window_basic);
    if target_win.context_key.is_none() || target_win.context_label.is_none() {
        if let Some(cached) = state.focused_window.read().clone() {
            if cached.pid == target_win.pid && cached.app_name == target_win.app_name {
                if target_win.context_label.is_none() {
                    target_win.context_label = cached.context_label;
                }
                if target_win.context_key.is_none() {
                    target_win.context_key = cached.context_key;
                }
            }
        }
        if target_win.context_key.is_none() {
            target_win.context_key = Some(window_context_key(&target_win));
        }
        if target_win.context_label.is_none() {
            let lbl = window_display_label(&target_win);
            if !lbl.trim().is_empty() && lbl.trim() != target_win.app_name.trim() {
                target_win.context_label = Some(lbl);
            }
        }
    }

    let target_pid = target_win.pid;
    let target_editable = target_win.focused_element_editable.unwrap_or(false);
    let ask_display = format_window_context_display(&target_win);
    let hint_subtitle = format_ask_card_hint(&stt_cfg, &hotkeys, &ask_display);
    let hint_subtitle_clone = hint_subtitle.clone();

    let mut preview_card = HudCard::new(
        "Ask HUD",
        Some(hint_subtitle),
        String::new(),
        "ask-listening",
        HudCardStatus::Streaming,
    );
    preview_card.metadata = build_card_context_metadata(
        &target_win,
        Some(&active_target),
        Some(&primary_model_name),
        None,
    );
    let inserted = state.upsert_card(preview_card);
    let card_id = inserted.id;
    let card_id_clone = card_id.clone();

    set_ask_send_hotkey_armed(state, true);

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_clone = stop_flag.clone();
    let cancel_auto_send_requested = Arc::new(AtomicBool::new(false));
    let cancel_auto_send_clone = cancel_auto_send_requested.clone();
    let initial_context_key = target_win.context_key.clone();
    let st = state.clone();

    let handle = tauri::async_runtime::spawn(async move {
        let _disarm_ask_hotkey = DisarmAskSendHotkeyGuard(st.clone());
        // Scan up to Whisper's 30s single-window cap so the user sees their full live spoken
        // question in real time while still detecting trailing send keywords cleanly.
        const PREVIEW_WINDOW_SAMPLES: usize = 16_000 * 30;
        const MIN_TOTAL_SAMPLES: usize = 6_400; // 0.4s
        const MIN_POLL_DELTA_SAMPLES: usize = 2_400; // 150ms
        const TAIL_QUIET_SAMPLES: usize = 4_000; // 250ms post-keyword pause guard

        let speech_gate = (stt_cfg.vad_threshold * 0.6).clamp(0.008, 0.04);
        let text_pipeline = dictation_core::DictationTextPipeline::new(
            stt_cfg.remove_filler_words,
            &stt_cfg.custom_vocabulary,
        );
        let mut last_seen_samples: usize = 0;
        let mut first_speech_samples: Option<usize> = None;
        let mut last_speech_samples: usize = 0;
        let mut last_speech_at: Option<std::time::Instant> = None;
        let mut last_whisper_speech_samples: usize = 0;
        let mut last_eval_speech_samples: usize = 0;
        let mut had_prior_speech = false;
        let mut last_preview_text = String::new();
        let mut last_clean_transcript = String::new();
        let mut pending_keyword_confirm: Option<(usize, String)> = None;
        let mut auto_countdown: Option<AskAutoSendCountdown> = None;
        let mut auto_send_suppressed_until_speech = false;
        let mut amend_prefix: Option<String> = None;
        let mut amend_pcm_offset: usize = 0;
        let mut pending_amend_window: Option<LastAutoSentAsk> = None;

        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        while !stop_clone.load(Ordering::Relaxed) {
            if st.voice_session_gen.load(Ordering::SeqCst) != session_gen
                || !st.audio.is_recording()
            {
                break;
            }
            if cancel_auto_send_clone.swap(false, Ordering::SeqCst) {
                if auto_countdown.take().is_some() {
                    set_ask_card_countdown_metadata(&st, &card_id_clone, None);
                }
                auto_send_suppressed_until_speech = true;
            }

            let audio = st.audio.clone();
            let prev_samples = last_seen_samples;
            let snap = tokio::task::spawn_blocking(move || {
                audio.snapshot_pcm_16khz_window_if_ready(
                    0,
                    MIN_TOTAL_SAMPLES,
                    prev_samples,
                    MIN_POLL_DELTA_SAMPLES,
                    usize::MAX,
                )
            })
            .await;

            let (sample_count, pcm_slice) = match snap {
                Ok(Ok((len, Some(buf)))) => (len, buf),
                _ => {
                    // Check amend-window expiry cleanly even if no new audio delta arrived.
                    if let Some(ref sent) = pending_amend_window {
                        if sent.sent_at.elapsed().as_millis()
                            >= ASK_AUTO_SEND_AMEND_WINDOW_MS as u128
                        {
                            let audio_stop = st.audio.clone();
                            let _ = tokio::task::spawn_blocking(move || {
                                let _ = audio_stop.stop_and_take_pcm_16khz();
                            })
                            .await;
                            st.ptt_toggle_active.store(false, Ordering::Relaxed);
                            *st.ptt_pressed_at.lock() = None;
                            st.dismiss_card(&card_id_clone);
                            let _ = st.events_tx.send(HudEvent::VoiceStateChanged {
                                state: VoiceState::Idle,
                                level: 0.0,
                                message: None,
                            });
                            break;
                        }
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                    continue;
                }
            };

            let prev_len = prev_samples.min(pcm_slice.len());
            let new_chunk = &pcm_slice[prev_len..];
            let new_rms = dictation_core::compute_rms(new_chunk);
            let recent_is_speech = if new_rms >= speech_gate {
                true
            } else if !new_chunk.is_empty() && pcm_slice.len() >= 3_200 {
                // Support low-gain USB mics (e.g. ~0.001 raw RMS) by checking DSP-leveled RMS
                // against the trailing 1s noise floor.
                let ctx_start = pcm_slice.len().saturating_sub(16_000);
                let mut ctx = pcm_slice[ctx_start..].to_vec();
                dictation_core::process_mic_pcm(&mut ctx, stt_cfg.vad_threshold);
                let tail_len = new_chunk.len().min(ctx.len());
                dictation_core::compute_rms(&ctx[ctx.len() - tail_len..]) >= speech_gate
            } else {
                false
            };
            last_seen_samples = sample_count;

            if recent_is_speech {
                had_prior_speech = true;
                auto_send_suppressed_until_speech = false;
                if first_speech_samples.is_none() {
                    first_speech_samples = Some(sample_count);
                }
                last_speech_samples = sample_count;
                last_speech_at = Some(std::time::Instant::now());
                // User resumed speaking after a candidate keyword or countdown -> cancel immediately!
                pending_keyword_confirm = None;
                if auto_countdown.take().is_some() {
                    set_ask_card_countdown_metadata(&st, &card_id_clone, None);
                }
                // Continue-to-Amend: if user resumes speaking within 1.8s after auto-send fired,
                // abort the partial LLM stream, restore the Ask card seeded with the prior prompt,
                // and keep listening for the continuation!
                if let Some(prev_sent) = pending_amend_window.take() {
                    tracing::info!(
                        prev_prompt = %prev_sent.prompt,
                        "standalone Ask Continue-to-Amend triggered — aborting partial stream"
                    );
                    abort_recent_auto_sent_ask(&st, &prev_sent.pre_send_card_ids);
                    amend_prefix = Some(prev_sent.prompt.clone());
                    amend_pcm_offset = sample_count.saturating_sub(3_200);
                    last_clean_transcript.clear();
                    last_eval_speech_samples = 0;
                    let updated = {
                        let mut guard = st.cards.write();
                        if let Some(c) = guard.iter_mut().find(|c| c.id == card_id_clone) {
                            c.subtitle = Some(hint_subtitle_clone.clone());
                            c.markdown = format!("{} …", prev_sent.prompt);
                            c.updated_at = Utc::now();
                            Some(c.clone())
                        } else {
                            None
                        }
                    };
                    if let Some(card) = updated {
                        let _ = st.events_tx.send(HudEvent::CardUpserted(Box::new(card)));
                    }
                }
            }

            // If we already auto-sent and the 1.8s Continue-to-Amend window has elapsed silently,
            // stop the mic cleanly and dismiss the listening card.
            if let Some(ref sent) = pending_amend_window {
                if sent.sent_at.elapsed().as_millis() >= ASK_AUTO_SEND_AMEND_WINDOW_MS as u128 {
                    let audio_stop = st.audio.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        let _ = audio_stop.stop_and_take_pcm_16khz();
                    })
                    .await;
                    st.ptt_toggle_active.store(false, Ordering::Relaxed);
                    *st.ptt_pressed_at.lock() = None;
                    st.dismiss_card(&card_id_clone);
                    let _ = st.events_tx.send(HudEvent::VoiceStateChanged {
                        state: VoiceState::Idle,
                        level: 0.0,
                        message: None,
                    });
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                continue;
            }

            let tail_start = pcm_slice.len().saturating_sub(TAIL_QUIET_SAMPLES);
            let tail_is_quiet = pcm_slice.len() >= TAIL_QUIET_SAMPLES
                && dictation_core::compute_rms(&pcm_slice[tail_start..]) < speech_gate;

            // Fast-path: we already saw the trailing keyword on the previous pass while the
            // user's final syllable was still decaying; now 250ms of quiet has settled with no
            // resumed speech -> trigger immediately without an extra Whisper pass.
            if let Some((seen_at_samples, ref matched_kw)) = pending_keyword_confirm {
                if tail_is_quiet
                    && sample_count.saturating_sub(seen_at_samples) >= TAIL_QUIET_SAMPLES
                {
                    tracing::info!(
                        keyword = %matched_kw,
                        samples = sample_count,
                        "ask-mode send keyword confirmed after quiet tail — auto-submitting"
                    );
                    st.ptt_toggle_active.store(false, Ordering::Relaxed);
                    *st.ptt_pressed_at.lock() = None;
                    spawn_stop_voice_and_route(st.clone());
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                continue;
            }

            // Active Smart Auto-Send countdown: fire once timer completes OR immediately if the
            // user switches to another context while `auto_submit_accelerate_on_switch` is enabled!
            if let Some(cd) = auto_countdown.as_ref() {
                let context_switched = st.settings.read().stt.auto_submit_accelerate_on_switch
                    && st.focused_window.read().as_ref().is_some_and(|w| {
                        matches!(
                            classify_live_context_transition(
                                target_pid,
                                initial_context_key.as_deref(),
                                w.pid,
                                w.context_key.as_deref(),
                            ),
                            LiveContextTransition::SwitchContext
                        )
                    });
                if context_switched || cd.started_at.elapsed().as_millis() >= cd.total_ms as u128 {
                    let fired = auto_countdown.take().unwrap();
                    set_ask_card_countdown_metadata(&st, &card_id_clone, None);
                    let pre_send_card_ids: std::collections::HashSet<String> =
                        st.cards.read().iter().map(|c| c.id.clone()).collect();
                    tracing::info!(
                        score = format!("{:.2}", fired.score),
                        smart_turn = fired.used_smart_turn,
                        accelerated_by_switch = context_switched,
                        prompt = %fired.prompt,
                        "standalone Ask Smart Auto-Send firing"
                    );
                    let _ = st.events_tx.send(HudEvent::VoiceTranscribed(
                        TranscriptSegment::new(
                            TranscriptSpeaker::User,
                            TranscriptSource::PushToTalk,
                            fired.prompt.clone(),
                        ),
                    ));
                    spawn_route_prompt_with_capture(
                        st.clone(),
                        Some(fired.prompt.clone()),
                        None,
                        Some(AgentTargetKind::DirectVlm),
                        None,
                        "voice".to_string(),
                        None,
                        Vec::new(),
                        None,
                    );
                    let updated = {
                        let mut guard = st.cards.write();
                        if let Some(c) = guard.iter_mut().find(|c| c.id == card_id_clone) {
                            c.subtitle =
                                Some("Sent — keep speaking within 2s to add more…".to_string());
                            c.updated_at = Utc::now();
                            Some(c.clone())
                        } else {
                            None
                        }
                    };
                    if let Some(card) = updated {
                        let _ = st.events_tx.send(HudEvent::CardUpserted(Box::new(card)));
                    }
                    pending_amend_window = Some(LastAutoSentAsk {
                        sent_at: std::time::Instant::now(),
                        prompt: fired.prompt,
                        pre_send_card_ids,
                    });
                    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                    continue;
                }
            }

            // Skip Whisper completely while idle/silent with no new speech since the last check,
            // and evaluate Smart Auto-Send once 380ms of quiet has settled after the latest pass.
            if last_speech_samples <= last_whisper_speech_samples {
                let cur_auto_send = st.settings.read().stt.ask_auto_send_enabled;
                if cur_auto_send
                    && !auto_send_suppressed_until_speech
                    && auto_countdown.is_none()
                    && last_speech_samples > 0
                    && last_eval_speech_samples < last_speech_samples
                {
                    let silence_ms = last_speech_at
                        .map(|t| t.elapsed().as_millis() as u64)
                        .unwrap_or(0);
                    let candidate = combine_ask_amend_prompt(
                        amend_prefix.as_deref(),
                        &last_clean_transcript,
                    );
                    if silence_ms >= 380 && !candidate.trim().is_empty() {
                        last_eval_speech_samples = last_speech_samples;
                        let tail_start = pcm_slice
                            .len()
                            .saturating_sub(dictation_core::SMART_TURN_WINDOW_SAMPLES);
                        let tail_8s = pcm_slice[tail_start..].to_vec();
                        let speech_secs = first_speech_samples
                            .map(|s| sample_count.saturating_sub(s) as f32 / 16_000.0)
                            .unwrap_or(0.0);
                        let eval = evaluate_ask_auto_send_turn(
                            &st,
                            tail_8s,
                            candidate.clone(),
                            target_pid,
                            target_editable,
                            speech_secs,
                        )
                        .await;
                        if !stop_clone.load(Ordering::Relaxed)
                            && st.voice_session_gen.load(Ordering::SeqCst) == session_gen
                        {
                            if let dictation_core::TurnDecision::WaitMs(target_wait_ms) =
                                eval.decision
                            {
                                let remaining_ms =
                                    target_wait_ms.saturating_sub(silence_ms).max(450);
                                let used_smart_turn = eval.acoustic_eou.is_some();
                                set_ask_card_countdown_metadata(
                                    &st,
                                    &card_id_clone,
                                    Some((remaining_ms, eval.combined_score, used_smart_turn)),
                                );
                                auto_countdown = Some(AskAutoSendCountdown {
                                    started_at: std::time::Instant::now(),
                                    total_ms: remaining_ms,
                                    prompt: candidate,
                                    score: eval.combined_score,
                                    used_smart_turn,
                                });
                            }
                        }
                    }
                }
                tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                continue;
            }

            let effective_start = amend_pcm_offset.min(pcm_slice.len());
            let active_slice = &pcm_slice[effective_start..];
            let whisper_start = active_slice.len().saturating_sub(PREVIEW_WINDOW_SAMPLES);
            let clipped_prefix = whisper_start > 0;
            let pcm_window = active_slice[whisper_start..].to_vec();
            last_whisper_speech_samples = last_speech_samples;

            let progress_tx = st.events_tx.clone();
            let stt_res = transcribe_embedded_whisper_pcm_with_options(
                &stt_cfg,
                pcm_window,
                None,
                true,
                true,
                Some(stop_clone.clone()),
                move |p| {
                    emit_whisper_download_progress(&progress_tx, p, true);
                },
            )
            .await;

            if stop_clone.load(Ordering::Relaxed)
                || st.voice_session_gen.load(Ordering::SeqCst) != session_gen
                || !st.audio.is_recording()
            {
                break;
            }

            if let Ok((transcript, _infer_ms, _model_used)) = stt_res {
                let cleaned = text_pipeline.apply(transcript.trim());
                if !is_ptt_noise(&cleaned) {
                    last_clean_transcript = cleaned.clone();
                    let combined =
                        combine_ask_amend_prompt(amend_prefix.as_deref(), &cleaned);
                    let preview_display = if clipped_prefix && amend_prefix.is_none() {
                        format!("… {combined}")
                    } else {
                        combined
                    };
                    if preview_display != last_preview_text {
                        last_preview_text = preview_display.clone();
                        let updated = {
                            let mut guard = st.cards.write();
                            if let Some(c) = guard.iter_mut().find(|c| c.id == card_id_clone) {
                                c.markdown = preview_display;
                                c.updated_at = Utc::now();
                                Some(c.clone())
                            } else {
                                None
                            }
                        };
                        if let Some(card) = updated {
                            let _ = st
                                .events_tx
                                .send(HudEvent::CardUpserted(Box::new(card)));
                        }
                    }
                }

                if let Some(ref kw_spec) = keyword_spec {
                    if let Some(m) =
                        dictation_core::match_trailing_send_keyword(&cleaned, kw_spec)
                    {
                        if should_trigger_ask_keyword_submit(
                            &m,
                            sample_count,
                            PREVIEW_WINDOW_SAMPLES,
                            had_prior_speech,
                            tail_is_quiet,
                        ) {
                            tracing::info!(
                                keyword = %m.matched_keyword,
                                samples = sample_count,
                                "ask-mode send keyword detected — auto-submitting"
                            );
                            st.ptt_toggle_active.store(false, Ordering::Relaxed);
                            *st.ptt_pressed_at.lock() = None;
                            spawn_stop_voice_and_route(st.clone());
                            break;
                        } else if !m.stripped_prompt.is_empty()
                            || (sample_count > PREVIEW_WINDOW_SAMPLES && had_prior_speech)
                        {
                            // Keyword detected right as the user finished speaking; wait briefly
                            // for 250ms quiet tail to make sure they aren't continuing the sentence.
                            pending_keyword_confirm = Some((sample_count, m.matched_keyword));
                        }
                    }
                }
            }

            tokio::time::sleep(std::time::Duration::from_millis(120)).await;
        }
    });

    *state.ask_keyword_listener.lock() = Some(AskKeywordListenerSession {
        stop_flag,
        cancel_auto_send_requested,
        card_id,
        handle,
    });
    true
}

struct DismissCardGuard {
    state: AppState,
    card_id: Option<String>,
}

impl DismissCardGuard {
    fn new(state: AppState, card_id: Option<String>) -> Self {
        Self { state, card_id }
    }

    fn dismiss_now(&mut self) {
        if let Some(cid) = self.card_id.take() {
            self.state.dismiss_card(&cid);
        }
    }
}

impl Drop for DismissCardGuard {
    fn drop(&mut self) {
        self.dismiss_now();
    }
}

struct AtomicBoolResetGuard(Arc<AtomicBool>);

/// Starts a live voice dictation session targeted exclusively at the Anchor Pill's follow-up
/// text box. Never creates main HUD cards, never injects OS keystrokes into background apps,
/// and emits all voice state / streaming partials directly to the `anchor-pill` window.
fn start_anchor_pill_dictation(
    state: &AppState,
    app: &AppHandle,
    session_gen: u64,
    start_sample_offset: usize,
    toggled: bool,
) {
    if let Some(prev) = state.anchor_pill_dictation.lock().take() {
        prev.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = prev.handle {
            h.abort();
        }
    }

    let stt_cfg = state.settings.read().stt.clone();
    let stop_flag = Arc::new(AtomicBool::new(false));
    let last_preview = Arc::new(Mutex::new(String::new()));

    crate::anchor_pill::emit_anchor_voice(
        app,
        &crate::anchor_pill::AnchorPillVoicePayload {
            state: "listening".to_string(),
            level: Some(0.0),
            partial_text: None,
            final_text: None,
            message: Some(if toggled {
                "Listening — tap ⌥Space or mic to stop".to_string()
            } else {
                "Listening — release ⌥Space or tap again to stop".to_string()
            }),
        },
    );

    let handle = if stt_cfg.provider == SttProviderKind::LocalWhisper {
        let stop_clone = stop_flag.clone();
        let last_preview_clone = last_preview.clone();
        let st = state.clone();
        let app_bg = app.clone();
        let (initial_prompt, _) = build_active_whisper_prompt(state, &stt_cfg);

        Some(tauri::async_runtime::spawn(async move {
            const PREVIEW_WINDOW_SAMPLES: usize = 16_000 * 30;
            const MIN_NEW_SAMPLES: usize = 4_800; // 0.3s
            const MIN_POLL_DELTA_SAMPLES: usize = 2_400; // 150ms

            let speech_gate = (stt_cfg.vad_threshold * 0.6).clamp(0.008, 0.04);
            let text_pipeline = dictation_core::DictationTextPipeline::new(
                stt_cfg.remove_filler_words,
                &stt_cfg.custom_vocabulary,
            );
            let mut last_seen_samples: usize = start_sample_offset;
            let mut last_speech_samples: usize = start_sample_offset;
            let mut last_whisper_speech_samples: usize = start_sample_offset;
            let mut last_emitted = String::new();

            tokio::time::sleep(std::time::Duration::from_millis(80)).await;

            while !stop_clone.load(Ordering::Relaxed)
                && st.voice_session_gen.load(Ordering::SeqCst) == session_gen
                && st.audio.is_recording()
            {
                let audio = st.audio.clone();
                let req_start = start_sample_offset;
                let req_last = last_seen_samples;
                let snap = tokio::task::spawn_blocking(move || {
                    audio.snapshot_pcm_16khz_window_if_ready(
                        req_start,
                        req_last,
                        MIN_POLL_DELTA_SAMPLES,
                        PREVIEW_WINDOW_SAMPLES,
                        start_sample_offset.saturating_add(MIN_NEW_SAMPLES),
                    )
                })
                .await
                .ok()
                .and_then(|r| r.ok());

                let Some((sample_count, Some(pcm_slice))) = snap else {
                    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                    continue;
                };

                let delta_samples = sample_count.saturating_sub(last_seen_samples);
                last_seen_samples = sample_count;

                let recent_len = delta_samples.clamp(1_600, pcm_slice.len().max(1));
                let recent_start = pcm_slice.len().saturating_sub(recent_len);
                let recent_rms = dictation_core::compute_rms(&pcm_slice[recent_start..]);
                if recent_rms >= speech_gate {
                    last_speech_samples = sample_count;
                }

                if last_speech_samples <= last_whisper_speech_samples {
                    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                    continue;
                }

                let whisper_start = pcm_slice.len().saturating_sub(PREVIEW_WINDOW_SAMPLES);
                let pcm_window = pcm_slice[whisper_start..].to_vec();
                last_whisper_speech_samples = last_speech_samples;

                let progress_tx = st.events_tx.clone();
                let stt_res = transcribe_embedded_whisper_pcm_with_options(
                    &stt_cfg,
                    pcm_window,
                    initial_prompt.as_deref(),
                    true,
                    true,
                    Some(stop_clone.clone()),
                    move |p| {
                        emit_whisper_download_progress(&progress_tx, p, true);
                    },
                )
                .await;

                if stop_clone.load(Ordering::Relaxed)
                    || st.voice_session_gen.load(Ordering::SeqCst) != session_gen
                    || !st.audio.is_recording()
                {
                    break;
                }

                if let Ok((transcript, _infer_ms, _model_used)) = stt_res {
                    let cleaned = text_pipeline.apply(transcript.trim());
                    if !is_ptt_noise(&cleaned) && cleaned != last_emitted {
                        last_emitted = cleaned.clone();
                        *last_preview_clone.lock() = cleaned.clone();
                        crate::anchor_pill::emit_anchor_voice(
                            &app_bg,
                            &crate::anchor_pill::AnchorPillVoicePayload {
                                state: "listening".to_string(),
                                level: None,
                                partial_text: Some(cleaned),
                                final_text: None,
                                message: None,
                            },
                        );
                    }
                }

                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
        }))
    } else {
        None
    };

    *state.anchor_pill_dictation.lock() = Some(AnchorPillDictationSession {
        stop_flag,
        start_sample_offset,
        last_preview,
        handle,
    });
}

/// Returns `true` while Whisper Metal inference (mic recording, live dictation, or call mode)
/// is active so speculative Anchor Pill background LLM pre-answering yields GPU priority.
pub(crate) fn is_whisper_metal_busy(state: &AppState) -> bool {
    crate::anchor_pill::should_defer_ambient_llm_for_audio(
        state.audio.is_recording(),
        state.live_dictation.lock().is_some() || state.anchor_pill_dictation.lock().is_some(),
        state.call_mode_active.load(Ordering::Relaxed),
    )
}

/// Immediately cancels an active Anchor Pill dictation session without writing any final
/// transcript into the input box or routing anything to the main HUD.
pub(crate) fn cancel_anchor_pill_dictation(state: &AppState, stop_audio: bool) {
    let session = state.anchor_pill_dictation.lock().take();
    let Some(session) = session else {
        return;
    };
    session.stop_flag.store(true, Ordering::Relaxed);
    if let Some(h) = session.handle {
        h.abort();
    }
    state.ptt_toggle_active.store(false, Ordering::Relaxed);
    *state.ptt_pressed_at.lock() = None;
    state.ptt_release_pending.store(false, Ordering::SeqCst);
    if stop_audio && state.audio.is_recording() {
        state.voice_session_gen.fetch_add(1, Ordering::SeqCst);
        let audio = state.audio.clone();
        tauri::async_runtime::spawn(async move {
            let _ = tokio::task::spawn_blocking(move || {
                let _ = audio.stop_and_take_pcm_16khz();
            })
            .await;
        });
    }
    if let Some(app) = state.app_handle.lock().clone() {
        crate::anchor_pill::emit_anchor_voice(
            &app,
            &crate::anchor_pill::AnchorPillVoicePayload {
                state: "idle".to_string(),
                level: Some(0.0),
                partial_text: None,
                final_text: None,
                message: None,
            },
        );
    }
}

/// If the user already had hands-free dictation running (in main HUD / another app) and clicks
/// into the Anchor Pill's text box, seamlessly hand off the active mic recording to the Anchor
/// Pill so subsequent speech streams straight into the pill without polluting the main HUD.
pub(crate) fn maybe_handoff_active_recording_to_anchor_pill(state: &AppState) {
    if !state.audio.is_recording()
        || state.voice_stopping.load(Ordering::Relaxed)
        || state.anchor_pill_dictation.lock().is_some()
    {
        return;
    }
    let Some(app) = state.app_handle.lock().clone() else {
        return;
    };

    // Cleanly close any main HUD Ask or Live Dictation session before taking over the mic.
    abort_ask_keyword_listener(state);
    if let Some(prev) = state.live_dictation.lock().take() {
        prev.stop_flag.store(true, Ordering::Relaxed);
        prev.handle.abort();
        let typed = prev.typed_text.lock().clone();
        let prev_card_id = prev.card_id.lock().clone();
        if typed.trim().is_empty() {
            state.dismiss_card(&prev_card_id);
        } else {
            state.finish_card_if_streaming(&prev_card_id, HudCardStatus::Done, Some(typed));
        }
    }
    let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
        state: VoiceState::Idle,
        level: 0.0,
        message: None,
    });

    let session_gen = state.voice_session_gen.load(Ordering::SeqCst);
    let toggled = state.ptt_toggle_active.load(Ordering::Relaxed);
    let st = state.clone();
    tauri::async_runtime::spawn(async move {
        let audio = st.audio.clone();
        let offset = tokio::task::spawn_blocking(move || {
            audio
                .snapshot_pcm_16khz_window_if_ready(0, usize::MAX, 0, usize::MAX, 0)
                .ok()
                .map(|(len, _)| len)
                .unwrap_or(0)
        })
        .await
        .unwrap_or(0);
        if st.audio.is_recording()
            && !st.voice_stopping.load(Ordering::Relaxed)
            && st.voice_session_gen.load(Ordering::SeqCst) == session_gen
            && crate::anchor_pill::is_dictation_target_active(&st, Some(&app))
        {
            start_anchor_pill_dictation(&st, &app, session_gen, offset, toggled);
        }
    });
}

/// Starts or stops voice dictation directly from the Anchor Pill's inline Mic button.
pub(crate) async fn toggle_anchor_pill_dictation(
    state: &AppState,
    app: &AppHandle,
) -> Result<bool, String> {
    // If already dictating into the Anchor Pill, stop and finalize into its text box.
    if state.anchor_pill_dictation.lock().is_some() {
        state.ptt_toggle_active.store(false, Ordering::Relaxed);
        *state.ptt_pressed_at.lock() = None;
        if state.ptt_start_in_flight.load(Ordering::SeqCst) {
            state.ptt_release_pending.store(true, Ordering::SeqCst);
        } else {
            spawn_stop_voice_and_route(state.clone());
        }
        return Ok(false);
    }

    // Mark the pill's input focused so the session stays anchored to the pill.
    {
        let mut rt = state.anchor_pill.lock();
        if let Some(ref mut cur) = rt.current {
            if cur.mode != shared_types::AnchorPillMode::Hidden {
                cur.expanded = true;
                rt.window_focused = true;
                rt.input_focused = true;
            }
        }
    }

    // If mic is already recording elsewhere, hand it off seamlessly into the Anchor Pill.
    if state.audio.is_recording() {
        maybe_handoff_active_recording_to_anchor_pill(state);
        return Ok(true);
    }

    if state
        .ptt_start_in_flight
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Ok(true);
    }
    let _start_guard = AtomicBoolResetGuard(state.ptt_start_in_flight.clone());
    crate::anchor_pill::cancel_inflight_ambient_llm(state);
    state.ptt_release_pending.store(false, Ordering::SeqCst);
    let my_gen = state.voice_session_gen.fetch_add(1, Ordering::SeqCst) + 1;

    let audio = state.audio.clone();
    let start_res = tokio::task::spawn_blocking(move || audio.start())
        .await
        .map_err(|e| format!("audio worker error: {e}"))?;

    if let Err(err) = start_res {
        let msg = format!("Mic unavailable: {err}");
        crate::anchor_pill::emit_anchor_voice(
            app,
            &crate::anchor_pill::AnchorPillVoicePayload {
                state: "error".to_string(),
                level: Some(0.0),
                partial_text: None,
                final_text: None,
                message: Some(msg.clone()),
            },
        );
        return Err(msg);
    }

    if state.ptt_release_pending.swap(false, Ordering::SeqCst) {
        drop(_start_guard);
        spawn_stop_voice_and_route(state.clone());
        return Ok(false);
    }
    if state.voice_session_gen.load(Ordering::SeqCst) != my_gen {
        let audio = state.audio.clone();
        let _ = tokio::task::spawn_blocking(move || {
            let _ = audio.stop_and_take_pcm_16khz();
        })
        .await;
        return Ok(false);
    }

    state.ptt_toggle_active.store(true, Ordering::Relaxed);
    *state.ptt_pressed_at.lock() = None;
    start_anchor_pill_dictation(state, app, my_gen, 0, true);
    Ok(true)
}

impl Drop for AtomicBoolResetGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

fn spawn_stop_voice_and_route(state: AppState) {
    if state
        .voice_stopping
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    let session_gen = state.voice_session_gen.load(Ordering::SeqCst);
    let stop_triggered_at = std::time::Instant::now();
    tauri::async_runtime::spawn(async move {
        let _stopping_guard = AtomicBoolResetGuard(state.voice_stopping.clone());
        let live_session = state.live_dictation.lock().take();
        let live_was_ask_mode = live_session
            .as_ref()
            .is_some_and(|s| s.ask_mode_active.load(Ordering::SeqCst));
        if let Some(ref session) = live_session {
            // Immediately triggers the whisper.cpp abort callback so stale passes stop in milliseconds.
            session.stop_flag.store(true, Ordering::Relaxed);
        }
        let anchor_session = state.anchor_pill_dictation.lock().take();
        let is_anchor_session = anchor_session.is_some();
        if let Some(ref anchor) = anchor_session {
            anchor.stop_flag.store(true, Ordering::Relaxed);
        }
        let ask_listener = state.ask_keyword_listener.lock().take();
        set_ask_send_hotkey_armed(&state, false);
        let mut ask_preview_guard = DismissCardGuard::new(
            state.clone(),
            ask_listener.as_ref().map(|l| l.card_id.clone()),
        );
        if let Some(ref listener) = ask_listener {
            listener.stop_flag.store(true, Ordering::Relaxed);
            let updated = {
                let mut guard = state.cards.write();
                if let Some(c) = guard.iter_mut().find(|c| c.id == listener.card_id) {
                    c.subtitle = Some("Finalizing question...".to_string());
                    c.updated_at = Utc::now();
                    Some(c.clone())
                } else {
                    None
                }
            };
            if let Some(card) = updated {
                let _ = state
                    .events_tx
                    .send(HudEvent::CardUpserted(Box::new(card)));
            }
        }

        if !state.audio.is_recording() {
            if let Some(session) = live_session {
                let _ = session.handle.await;
                let cid = session.card_id.lock().clone();
                state.dismiss_card(&cid);
            }
            if let Some(anchor) = anchor_session {
                if let Some(h) = anchor.handle {
                    let _ = h.await;
                }
                if let Some(app) = state.app_handle.lock().clone() {
                    crate::anchor_pill::emit_anchor_voice(
                        &app,
                        &crate::anchor_pill::AnchorPillVoicePayload {
                            state: "idle".to_string(),
                            level: Some(0.0),
                            partial_text: None,
                            final_text: None,
                            message: None,
                        },
                    );
                }
                return;
            }
            if let Some(listener) = ask_listener {
                let _ = listener.handle.await;
            }
            if state.voice_session_gen.load(Ordering::SeqCst) == session_gen {
                let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                    state: VoiceState::Idle,
                    level: 0.0,
                    message: None,
                });
            }
            return;
        }
        if is_anchor_session {
            if let Some(app) = state.app_handle.lock().clone() {
                crate::anchor_pill::emit_anchor_voice(
                    &app,
                    &crate::anchor_pill::AnchorPillVoicePayload {
                        state: "transcribing".to_string(),
                        level: Some(0.0),
                        partial_text: None,
                        final_text: None,
                        message: Some("Finishing…".to_string()),
                    },
                );
            }
        } else {
            let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                state: VoiceState::Transcribing,
                level: 0.0,
                message: Some("Finishing transcription...".to_string()),
            });
        }

        let stt_cfg = state.settings.read().stt.clone();
        let is_local_whisper = stt_cfg.provider == SttProviderKind::LocalWhisper;
        let text_pipeline = dictation_core::DictationTextPipeline::new(
            stt_cfg.remove_filler_words,
            &stt_cfg.custom_vocabulary,
        );

        // Adaptive stop-tail capture (max 250 ms):
        // Prevents clipping the final syllable when the user releases the hotkey right as they
        // finish speaking, while adding 0 ms latency if speech already settled before stop.
        let tail_threshold = (stt_cfg.vad_threshold * 0.55).clamp(0.008, 0.04);
        let initial_level = state.audio.current_level();
        if state.audio.is_recording() && initial_level >= tail_threshold * 0.4 {
            let max_tail_ms = if initial_level >= tail_threshold { 250 } else { 50 };
            let tail_deadline =
                tokio::time::Instant::now() + std::time::Duration::from_millis(max_tail_ms);
            let mut quiet_ticks = 0u8;
            while tokio::time::Instant::now() < tail_deadline {
                if !state.audio.is_recording()
                    || state.voice_session_gen.load(Ordering::SeqCst) != session_gen
                {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                if state.audio.current_level() < tail_threshold {
                    quiet_ticks = quiet_ticks.saturating_add(1);
                    if quiet_ticks >= 3 {
                        break;
                    }
                } else {
                    quiet_ticks = 0;
                }
            }
        }

        let audio = state.audio.clone();

        // LocalWhisper uses direct 16kHz f32 PCM (zero WAV encode/decode overhead);
        // external/cloud providers encode WAV.
        let captured = if is_local_whisper {
            tokio::task::spawn_blocking(move || audio.stop_and_take_pcm_16khz_with_offset())
                .await
                .map(|r| r.map(|pcm| (Some(pcm), None::<Vec<u8>>)))
        } else {
            tokio::task::spawn_blocking(move || audio.stop_and_encode_wav())
                .await
                .map(|r| r.map(|wav| (None::<(usize, Vec<f32>)>, Some(wav))))
        };

        // Wait for the aborted live streaming task, Anchor Pill streamer, or Ask keyword listener
        // to exit cleanly before running the final pass / flushing the final diff.
        if let Some(listener) = ask_listener {
            let _ = listener.handle.await;
        }
        let finished_anchor = if let Some(anchor) = anchor_session {
            if let Some(h) = anchor.handle {
                let _ = h.await;
            }
            let preview = anchor.last_preview.lock().clone();
            Some((anchor.start_sample_offset, preview))
        } else {
            None
        };
        let finished_live = if let Some(session) = live_session {
            let _ = session.handle.await;
            let already_typed = session.typed_text.lock().clone();
            let engine_state = session.engine_snapshot.lock().clone();
            let trace_recorder = session.trace_recorder.clone();
            let last_ms = *session.last_infer_ms.lock();
            let last_model = session.last_model_id.lock().clone();
            let session_prompt = session.initial_prompt.lock().clone();
            let final_pid = *session.target_pid.lock();
            let final_app_name = session.target_app_name.lock().clone();
            let final_context_key = session.target_context_key.lock().clone();
            let user_touched_before_stop = session
                .user_touched_after_inject
                .load(Ordering::Relaxed);
            let final_card_id = session.card_id.lock().clone();
            Some((
                final_pid,
                final_app_name,
                final_context_key,
                user_touched_before_stop,
                final_card_id,
                already_typed,
                engine_state,
                trace_recorder,
                last_ms,
                last_model,
                session_prompt,
            ))
        } else {
            None
        };

        // Audio stream has stopped and live dictation has exited; release `voice_stopping`
        // BEFORE running final Whisper inference so a rapid follow-up dictation session
        // can stop cleanly and its audio level meter is never suppressed.
        drop(_stopping_guard);

        let (pcm_opt, wav_opt) = match captured {
            Ok(Ok(pair)) => pair,
            Ok(Err(err)) => {
                if let Some((_, _, _, _, card_id, _, _, _, _, _, _)) = finished_live {
                    state.finish_card(
                        &card_id,
                        HudCardStatus::Error,
                        Some(format!("Audio capture error: {err}")),
                    );
                }
                if finished_anchor.is_some() {
                    if let Some(app) = state.app_handle.lock().clone() {
                        crate::anchor_pill::emit_anchor_voice(
                            &app,
                            &crate::anchor_pill::AnchorPillVoicePayload {
                                state: "error".to_string(),
                                level: Some(0.0),
                                partial_text: None,
                                final_text: None,
                                message: Some(format!("Audio capture error: {err}")),
                            },
                        );
                    }
                } else {
                    let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                        state: VoiceState::Error,
                        level: 0.0,
                        message: Some(format!("Audio capture error: {err}")),
                    });
                }
                return;
            }
            Err(err) => {
                if let Some((_, _, _, _, card_id, _, _, _, _, _, _)) = finished_live {
                    state.finish_card(
                        &card_id,
                        HudCardStatus::Error,
                        Some(format!("Audio thread error: {err}")),
                    );
                }
                if finished_anchor.is_some() {
                    if let Some(app) = state.app_handle.lock().clone() {
                        crate::anchor_pill::emit_anchor_voice(
                            &app,
                            &crate::anchor_pill::AnchorPillVoicePayload {
                                state: "error".to_string(),
                                level: Some(0.0),
                                partial_text: None,
                                final_text: None,
                                message: Some(format!("Audio thread error: {err}")),
                            },
                        );
                    }
                } else {
                    let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                        state: VoiceState::Error,
                        level: 0.0,
                        message: Some(format!("Audio thread error: {err}")),
                    });
                }
                return;
            }
        };

        let api_key = match stt_cfg.provider {
            SttProviderKind::OpenAiCompatible => state
                .secrets
                .get_key("openai_compatible")
                .or_else(|| state.secrets.get_key("openai")),
            SttProviderKind::Deepgram => state.secrets.get_key("deepgram"),
            SttProviderKind::LocalWhisper
            | SttProviderKind::AppleSpeech
            | SttProviderKind::LocalWhisperCli => None,
        };

        let (fresh_prompt, screen_terms) = build_active_whisper_prompt(&state, &stt_cfg);
        let active_initial_prompt = finished_live
            .as_ref()
            .and_then(|f| f.10.clone())
            .or(fresh_prompt);
        let mut recorded_pcm: Vec<f32> = Vec::new();
        let dev_rec_enabled = {
            let dev_cfg = state.settings.read().dev_recorder.clone();
            effective_dev_recorder_enabled(&dev_cfg)
        };
        let should_capture_pcm = stt_cfg.data_collection.mode == VoiceDataCollectionMode::LocalOnly
            || finished_live.is_some()
            || dev_rec_enabled;

        let progress_tx = state.events_tx.clone();
        struct FinalSttOutcome {
            text: String,
            ms: Option<f64>,
            model: Option<String>,
            avg_prob: Option<f32>,
            min_prob: Option<f32>,
        }
        let stt_result: Result<FinalSttOutcome> = if is_local_whisper {
            let (pcm_base, pcm_16k) = pcm_opt.unwrap_or((0, Vec::new()));
            if let Some((_, _, _, _, _, _, ref engine_state, _, last_ms, ref last_model, _)) =
                finished_live
            {
                match engine_state.plan_final_audio_from(pcm_base, &pcm_16k) {
                    FinalAudioPlan::ReuseText(text) => {
                        if should_capture_pcm {
                            let rel_start = engine_state
                                .window_start_sample
                                .saturating_sub(pcm_base)
                                .min(pcm_16k.len());
                            recorded_pcm = crate::live_dictation::trim_outer_silence_slice(
                                &pcm_16k[rel_start..],
                            )
                            .to_vec();
                        }
                        Ok(FinalSttOutcome {
                            text,
                            ms: last_ms,
                            model: last_model.clone(),
                            avg_prob: None,
                            min_prob: None,
                        })
                    }
                    FinalAudioPlan::RunWhisper { prefix, pcm_slice } => {
                        let final_pcm = pcm_slice.to_vec();
                        if should_capture_pcm {
                            recorded_pcm = final_pcm.clone();
                        }
                        // Final stop pass always runs with `streaming_mode = false` (full multi-segment
                        // beam-search decoding, no token cap) using the primary model.
                        transcribe_embedded_whisper_pcm_detailed(
                            &stt_cfg,
                            final_pcm,
                            active_initial_prompt.as_deref(),
                            false,
                            false,
                            None,
                            move |p| {
                                emit_whisper_download_progress(&progress_tx, p, true);
                            },
                        )
                        .await
                        .map(|res| {
                            let merged = match prefix {
                                Some(ref p) if !is_ptt_noise(&res.text) => {
                                    engine_state.merge_prefix_with_window(p, res.text.trim())
                                }
                                Some(ref p) => p.clone(),
                                None => res.text,
                            };
                            FinalSttOutcome {
                                text: merged,
                                ms: Some(res.inference_ms),
                                model: Some(res.model_id),
                                avg_prob: res.avg_token_prob,
                                min_prob: res.min_token_prob,
                            }
                        })
                    }
                }
            } else if let Some((anchor_start_offset, _)) = finished_anchor.as_ref() {
                let rel_start = anchor_start_offset
                    .saturating_sub(pcm_base)
                    .min(pcm_16k.len());
                let anchor_pcm = pcm_16k[rel_start..].to_vec();
                if anchor_pcm.len() >= 4_000 {
                    if should_capture_pcm {
                        recorded_pcm =
                            crate::live_dictation::trim_outer_silence_slice(&anchor_pcm).to_vec();
                    }
                    transcribe_embedded_whisper_pcm_detailed(
                        &stt_cfg,
                        anchor_pcm,
                        active_initial_prompt.as_deref(),
                        false,
                        false,
                        None,
                        move |p| {
                            emit_whisper_download_progress(&progress_tx, p, true);
                        },
                    )
                    .await
                    .map(|res| FinalSttOutcome {
                        text: res.text,
                        ms: Some(res.inference_ms),
                        model: Some(res.model_id),
                        avg_prob: res.avg_token_prob,
                        min_prob: res.min_token_prob,
                    })
                } else {
                    Ok(FinalSttOutcome {
                        text: String::new(),
                        ms: None,
                        model: None,
                        avg_prob: None,
                        min_prob: None,
                    })
                }
            } else if pcm_16k.len() >= 4_000 {
                if should_capture_pcm {
                    recorded_pcm =
                        crate::live_dictation::trim_outer_silence_slice(&pcm_16k).to_vec();
                }
                transcribe_embedded_whisper_pcm_detailed(
                    &stt_cfg,
                    pcm_16k,
                    active_initial_prompt.as_deref(),
                    false,
                    false,
                    None,
                    move |p| {
                        emit_whisper_download_progress(&progress_tx, p, true);
                    },
                )
                .await
                .map(|res| FinalSttOutcome {
                    text: res.text,
                    ms: Some(res.inference_ms),
                    model: Some(res.model_id),
                    avg_prob: res.avg_token_prob,
                    min_prob: res.min_token_prob,
                })
            } else {
                Ok(FinalSttOutcome {
                    text: String::new(),
                    ms: None,
                    model: None,
                    avg_prob: None,
                    min_prob: None,
                })
            }
        } else {
            let wav_bytes = wav_opt.unwrap_or_default();
            transcribe_wav_with_progress(
                &stt_cfg,
                api_key.as_deref(),
                &wav_bytes,
                move |p| {
                    emit_whisper_download_progress(&progress_tx, p, true);
                },
            )
            .await
            .map(|text| FinalSttOutcome {
                text,
                ms: None,
                model: None,
                avg_prob: None,
                min_prob: None,
            })
        };

        // If this dictation was targeted at the Anchor Pill's follow-up text box, deliver the
        // final transcript straight to `anchor-pill` and NEVER mutate main HUD cards or inject
        // OS keystrokes into the background app.
        if let Some((_, last_preview)) = finished_anchor {
            let superseded = state.voice_session_gen.load(Ordering::SeqCst) != session_gen;
            let app_opt = state.app_handle.lock().clone();
            match stt_result {
                Ok(outcome) => {
                    let raw_final_text = outcome.text.trim().to_string();
                    let cleaned_final_text = text_pipeline.apply(&raw_final_text);
                    if is_ptt_noise(&cleaned_final_text) {
                        let fallback = if !last_preview.trim().is_empty() {
                            Some(last_preview)
                        } else {
                            None
                        };
                        if !superseded {
                            if let Some(app) = app_opt {
                                crate::anchor_pill::emit_anchor_voice(
                                    &app,
                                    &crate::anchor_pill::AnchorPillVoicePayload {
                                        state: "idle".to_string(),
                                        level: Some(0.0),
                                        partial_text: None,
                                        final_text: fallback.clone(),
                                        message: if fallback.is_none() {
                                            Some("No speech detected".to_string())
                                        } else {
                                            None
                                        },
                                    },
                                );
                            }
                        }
                        return;
                    }

                    let polished_text = maybe_smart_polish_transcript(
                        &state,
                        &stt_cfg,
                        &cleaned_final_text,
                        outcome.avg_prob,
                        outcome.min_prob,
                        &screen_terms,
                    )
                    .await
                    .map(|p| text_pipeline.apply(&p));
                    let final_text = polished_text
                        .clone()
                        .unwrap_or_else(|| cleaned_final_text.clone());

                    if !superseded {
                        if let Some(app) = app_opt {
                            crate::anchor_pill::emit_anchor_voice(
                                &app,
                                &crate::anchor_pill::AnchorPillVoicePayload {
                                    state: "idle".to_string(),
                                    level: Some(0.0),
                                    partial_text: None,
                                    final_text: Some(final_text.clone()),
                                    message: None,
                                },
                            );
                        }
                    }

                    let dev_cfg = state.settings.read().dev_recorder.clone();
                    if effective_dev_recorder_enabled(&dev_cfg) {
                        let win_snap = state.focused_window.read().clone();
                        spawn_dev_utterance_recording(
                            state.clone(),
                            "anchor_pill_dictation",
                            win_snap
                                .as_ref()
                                .map(|w| w.app_name.clone())
                                .unwrap_or_else(|| "Anchor Pill".to_string()),
                            win_snap.and_then(|w| w.context_label),
                            raw_final_text,
                            if last_preview.trim().is_empty() {
                                None
                            } else {
                                Some(last_preview)
                            },
                            final_text,
                            outcome
                                .model
                                .unwrap_or_else(|| stt_cfg.model.clone()),
                            stt_cfg.vad_threshold,
                            Vec::new(),
                            Vec::new(),
                            if recorded_pcm.is_empty() {
                                None
                            } else {
                                Some(tail_repro_pcm(&recorded_pcm))
                            },
                        );
                    }
                }
                Err(err) => {
                    if !superseded {
                        if let Some(app) = app_opt {
                            crate::anchor_pill::emit_anchor_voice(
                                &app,
                                &crate::anchor_pill::AnchorPillVoicePayload {
                                    state: "error".to_string(),
                                    level: Some(0.0),
                                    partial_text: None,
                                    final_text: None,
                                    message: Some(format!("STT failed: {err}")),
                                },
                            );
                        }
                    }
                }
            }
            return;
        }

        // If this was a live dictation session, apply the minimal in-place diff so the focused app
        // matches the exact final transcript character-for-character (including primary-model polish).
        // If continuous voice had switched into Ask HUD mode (e.g. Orca -> Google Chrome), NEVER
        // inject OS keystrokes into Chrome — dismiss the preview card and ask the HUD instead.
        if let Some((
            target_pid,
            app_name,
            target_context_key,
            user_touched_before_stop,
            card_id,
            already_typed,
            engine_state,
            trace_recorder,
            last_ms,
            last_model,
            _,
        )) = finished_live
        {
            if live_was_ask_mode {
                state.dismiss_card(&card_id);
                let superseded = state.voice_session_gen.load(Ordering::SeqCst) != session_gen;
                match stt_result {
                    Ok(outcome) => {
                        let raw_final_text = outcome.text.trim().to_string();
                        let cleaned_final_text = text_pipeline.apply(&raw_final_text);
                        if !superseded {
                            let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                                state: VoiceState::Idle,
                                level: 0.0,
                                message: None,
                            });
                        }
                        if is_ptt_noise(&cleaned_final_text) {
                            if !superseded {
                                let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                                    state: VoiceState::Idle,
                                    level: 0.0,
                                    message: Some("No speech detected".to_string()),
                                });
                            }
                            return;
                        }
                        let polished_text = maybe_smart_polish_transcript(
                            &state,
                            &stt_cfg,
                            &cleaned_final_text,
                            outcome.avg_prob,
                            outcome.min_prob,
                            &screen_terms,
                        )
                        .await
                        .map(|p| text_pipeline.apply(&p));
                        let final_text = polished_text
                            .clone()
                            .unwrap_or_else(|| cleaned_final_text.clone());
                        let prompt_to_send = match apply_ask_send_keyword_strip(&final_text, &stt_cfg)
                        {
                            AskKeywordStripOutcome::Stripped { prompt, .. } => prompt,
                            AskKeywordStripOutcome::EmptyAfterStrip { .. } => return,
                            AskKeywordStripOutcome::Unchanged(t) => t,
                        };
                        if !prompt_to_send.trim().is_empty() {
                            let _ = state.events_tx.send(HudEvent::VoiceTranscribed(
                                TranscriptSegment::new(
                                    TranscriptSpeaker::User,
                                    TranscriptSource::PushToTalk,
                                    prompt_to_send.clone(),
                                ),
                            ));
                            spawn_route_prompt_with_capture(
                                state.clone(),
                                Some(prompt_to_send),
                                None,
                                Some(AgentTargetKind::DirectVlm),
                                None,
                                "voice".to_string(),
                                None,
                                Vec::new(),
                                None,
                            );
                        }
                    }
                    Err(err) => {
                        if !superseded {
                            let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                                state: VoiceState::Error,
                                level: 0.0,
                                message: Some(format!("STT failed: {err}")),
                            });
                        }
                    }
                }
                return;
            }
            match stt_result {
                Ok(outcome) => {
                    let raw_final_text = outcome.text.trim().to_string();
                    let cleaned_final_text = text_pipeline.apply(&raw_final_text);
                    if is_ptt_noise(&cleaned_final_text) {
                        trace_recorder
                            .lock()
                            .flush_to_disk("stop_noise", &engine_state, None, None);
                        if already_typed.is_empty() {
                            state.dismiss_card(&card_id);
                        } else {
                            state.finish_card_with_details(
                                &card_id,
                                HudCardStatus::Done,
                                Some(already_typed),
                                Some(format!("Dictated into {app_name}")),
                                None,
                                false,
                            );
                        }
                        if state.voice_session_gen.load(Ordering::SeqCst) == session_gen {
                            let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                                state: VoiceState::Idle,
                                level: 0.0,
                                message: Some("No speech detected".to_string()),
                            });
                        }
                        return;
                    }
                    let polished_text = maybe_smart_polish_transcript(
                        &state,
                        &stt_cfg,
                        &cleaned_final_text,
                        outcome.avg_prob,
                        outcome.min_prob,
                        &screen_terms,
                    )
                    .await
                    .map(|p| text_pipeline.apply(&p));
                    let final_text = polished_text
                        .clone()
                        .unwrap_or_else(|| cleaned_final_text.clone());
                    let mut display_text = final_text.clone();
                    let mut status = HudCardStatus::Done;
                    let shown_ms = outcome.ms.or(last_ms);
                    let shown_model = outcome.model.clone().or_else(|| last_model.clone());
                    let mut subtitle = match (shown_model.as_deref(), shown_ms) {
                        (Some(m), Some(ms)) => format!("Dictated into {app_name} ({m} · {ms:.0}ms/pass)"),
                        (None, Some(ms)) => format!("Dictated into {app_name} · {ms:.0}ms/pass"),
                        _ => format!("Dictated into {app_name}"),
                    };

                    let superseded = state.voice_session_gen.load(Ordering::SeqCst) != session_gen;
                    let hud_focused_now = state.hud_focused.load(Ordering::Relaxed);
                    let context_still_matches = {
                        let latest = state.focused_window.read().clone();
                        latest.as_ref().is_none_or(|w| {
                            let key_ok = w.context_key.is_none()
                                || target_context_key.is_none()
                                || w.context_key == target_context_key;
                            let pid_ok =
                                w.pid.is_none() || target_pid.is_none() || w.pid == target_pid;
                            key_ok && pid_ok
                        })
                    };
                    let stop_elapsed = stop_triggered_at.elapsed().as_secs_f64();
                    let user_interacted_during_stop = stop_elapsed > 0.30
                        && seconds_since_last_user_input()
                            .is_some_and(|idle| idle + 0.25 < stop_elapsed);
                    let safe_to_inject = !superseded
                        && !hud_focused_now
                        && context_still_matches
                        && !user_interacted_during_stop;

                    if safe_to_inject {
                        if let Some((backspaces, insert)) =
                            compute_safe_tail_diff(&already_typed, &final_text, MAX_FINAL_BACKSPACES)
                        {
                            if user_touched_before_stop
                                && !already_typed.is_empty()
                                && backspaces > 0
                            {
                                tracing::debug!(
                                    backspaces,
                                    "skipped destructive stop-reconciliation backspaces after manual user input"
                                );
                                display_text = already_typed.clone();
                            } else {
                                let insert_for_type = insert.clone();
                                let typed_ok = tokio::task::spawn_blocking(move || {
                                    replace_tail_in_focused_app(
                                        target_pid,
                                        backspaces,
                                        &insert_for_type,
                                    )
                                })
                                .await
                                .unwrap_or(false);

                                if typed_ok {
                                    display_text =
                                        apply_tail_edit(&already_typed, backspaces, &insert);
                                } else if already_typed.is_empty() {
                                    // Accessibility missing & nothing typed yet — fall back to clipboard copy + paste attempt.
                                    let pasted = copy_and_paste_into_focused_app(
                                        &final_text,
                                        target_pid,
                                        false,
                                    )
                                    .await
                                    .unwrap_or(false);
                                    if !pasted {
                                        status = HudCardStatus::Info;
                                        subtitle = format!(
                                            "Copied to clipboard — press {PASTE_SHORTCUT_LABEL} in {app_name} ({LIVE_TYPING_FALLBACK_HINT})"
                                        );
                                    }
                                } else {
                                    // Partial text was already typed into the focused app: copy final text to clipboard
                                    // without pasting so we never duplicate what is already in the text box.
                                    let _ = copy_text_to_clipboard(&final_text).await;
                                    status = HudCardStatus::Info;
                                    subtitle = format!(
                                        "Copied polished transcript to clipboard (could not update tail in {app_name})"
                                    );
                                }
                            }
                        } else if !already_typed.is_empty() {
                            display_text = already_typed.clone();
                        }
                    } else if !already_typed.is_empty() {
                        tracing::debug!(
                            superseded,
                            hud_focused_now,
                            context_still_matches,
                            user_interacted_during_stop,
                            "skipped stop-reconciliation OS edit due to focus change or concurrent user input"
                        );
                        display_text = already_typed.clone();
                    }

                    if display_text.is_empty() {
                        display_text = already_typed.clone();
                    }

                    // Auto-attach slim [HUD Context | ...] trailer right after dictated text
                    // when dictating into a coding agent / terminal / eligible app and the prompt
                    // calls for visual, HUD, recent-window, or transcript context.
                    // Never inject after the user already took over the input box (e.g. pressed Enter,
                    // edited text, or explicitly pressed ⌥S Attach Context).
                    let mut card_markdown = display_text.clone();
                    let mut auto_context_meta: Option<(String, Option<String>)> = None;
                    if safe_to_inject
                        && !user_touched_before_stop
                        && !display_text.is_empty()
                        && status == HudCardStatus::Done
                    {
                        let effective_target_win = state
                            .focused_window
                            .read()
                            .clone()
                            .unwrap_or_else(|| shared_types::ActiveWindowInfo {
                                app_name: app_name.clone(),
                                pid: target_pid,
                                ..Default::default()
                            });
                        if let Some((trailer, decision, screenshot_path)) =
                            maybe_build_input_context_trailer(
                                &state,
                                &effective_target_win,
                                &display_text,
                                Some(session_gen),
                            )
                            .await
                        {
                            let injected = if !trailer.contains('\n') {
                                // Single-line inline trailer: safe in every terminal/TUI (zero Enter risk,
                                // zero clipboard clobbering), with clipboard-paste fallback if Accessibility unavailable.
                                let inline_suffix = format!(" {trailer}");
                                let suffix_for_type = inline_suffix.clone();
                                let typed = tokio::task::spawn_blocking(move || {
                                    replace_tail_in_focused_app(target_pid, 0, &suffix_for_type)
                                })
                                .await
                                .unwrap_or(false);
                                if typed {
                                    true
                                } else {
                                    copy_and_paste_into_focused_app(
                                        &inline_suffix,
                                        target_pid,
                                        false,
                                    )
                                    .await
                                    .unwrap_or(false)
                                }
                            } else {
                                let multi_suffix = format!("\n\n{trailer}");
                                copy_and_paste_into_focused_app(&multi_suffix, target_pid, false)
                                    .await
                                    .unwrap_or(false)
                            };

                            if injected {
                                let badge = format_auto_context_subtitle_badge(
                                    &decision,
                                    screenshot_path.as_deref(),
                                );
                                subtitle = format!("{subtitle} · +{badge}");
                                card_markdown = format!("{display_text}\n\n{trailer}");
                                auto_context_meta = Some((badge, screenshot_path));
                            }
                        }
                    }

                    let flushed_stop = trace_recorder.lock().flush_to_disk(
                        "stop",
                        &engine_state,
                        Some(&final_text),
                        Some(&display_text),
                    );

                    tracing::info!(
                        app = %app_name,
                        text = %display_text,
                        "live dictation finished"
                    );

                    state.finish_card_with_details(
                        &card_id,
                        status,
                        Some(card_markdown),
                        Some(subtitle),
                        None,
                        false,
                    );
                    let mut extra_meta = serde_json::Map::new();
                    extra_meta.insert("rawTranscript".to_string(), json!(raw_final_text));
                    if let Some((badge, shot)) = auto_context_meta {
                        extra_meta.insert("autoContextBadge".to_string(), json!(badge));
                        if let Some(path) = shot {
                            extra_meta.insert("autoContextScreenshot".to_string(), json!(path));
                        }
                    }
                    let dev_rec_meta = if let Some(rec) = flushed_stop.as_ref() {
                        (rec.dropped_words.clone(), rec.anomalies.clone())
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    if let Some(rec) = flushed_stop {
                        if !rec.anomalies.is_empty() {
                            extra_meta
                                .insert("dictationAnomalies".to_string(), json!(rec.anomalies));
                        }
                        if !rec.dropped_words.is_empty() {
                            extra_meta.insert(
                                "dictationDroppedWords".to_string(),
                                json!(rec.dropped_words),
                            );
                        }
                        let mut cache = state.recent_dictation_repros.lock();
                        cache.retain(|r| r.card_id != card_id);
                        cache.push(RecentDictationRepro {
                            card_id: card_id.clone(),
                            pcm_16k: tail_repro_pcm(&recorded_pcm),
                            trace: rec,
                        });
                        if cache.len() > 5 {
                            cache.remove(0);
                        }
                    }
                    state.merge_card_metadata_fields(&card_id, serde_json::Value::Object(extra_meta));

                    // Fire-and-forget Dev Flight Recorder clip + searchable daily JSONL entry.
                    {
                        let dev_cfg = state.settings.read().dev_recorder.clone();
                        if effective_dev_recorder_enabled(&dev_cfg) {
                            let ctx_label = state
                                .focused_window
                                .read()
                                .as_ref()
                                .and_then(|w| w.context_label.clone());
                            spawn_dev_utterance_recording(
                                state.clone(),
                                "live_dictation",
                                app_name.clone(),
                                ctx_label,
                                raw_final_text.clone(),
                                if already_typed.trim().is_empty() {
                                    None
                                } else {
                                    Some(already_typed.clone())
                                },
                                display_text.clone(),
                                shown_model
                                    .clone()
                                    .unwrap_or_else(|| stt_cfg.model.clone()),
                                stt_cfg.vad_threshold,
                                dev_rec_meta.0,
                                dev_rec_meta.1,
                                Some(tail_repro_pcm(&recorded_pcm)),
                            );
                        }
                    }

                    // Fire-and-forget usage learning (auto-vocab + optional local WAV dataset).
                    spawn_voice_usage_recording(
                        state.clone(),
                        stt_cfg.clone(),
                        Some(card_id.clone()),
                        recorded_pcm,
                        last_model,
                        shown_model.unwrap_or_else(|| stt_cfg.model.clone()),
                        if already_typed.trim().is_empty() {
                            None
                        } else {
                            Some(already_typed.clone())
                        },
                        raw_final_text,
                        polished_text,
                        outcome.avg_prob,
                        outcome.min_prob,
                        active_initial_prompt,
                    );

                    // Input-mode Push-to-Talk dictation is already logged in the Activity Feed;
                    // only mirror into the Transcript drawer when the Transcript mic is explicitly active.
                    if state.call_mic_active.load(Ordering::Relaxed) {
                        let seg = TranscriptSegment::new(
                            TranscriptSpeaker::User,
                            TranscriptSource::PushToTalk,
                            display_text,
                        );
                        state.store.push_transcript(seg.clone());
                        let _ = state.events_tx.send(HudEvent::VoiceTranscribed(seg));
                    }
                    if !superseded {
                        let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                            state: VoiceState::Idle,
                            level: 0.0,
                            message: None,
                        });
                    }
                }
                Err(err) => {
                    trace_recorder
                        .lock()
                        .flush_to_disk("stop_error", &engine_state, None, None);
                    state.finish_card(&card_id, HudCardStatus::Error, Some(format!("{err}")));
                    if state.voice_session_gen.load(Ordering::SeqCst) == session_gen {
                        let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                            state: VoiceState::Error,
                            level: 0.0,
                            message: Some(format!("STT failed: {err}")),
                        });
                    }
                }
            }
            return;
        }

        let superseded = state.voice_session_gen.load(Ordering::SeqCst) != session_gen;
        match stt_result {
            Ok(outcome) => {
                let raw_final_text = outcome.text.trim().to_string();
                let cleaned_final_text = text_pipeline.apply(&raw_final_text);
                if is_ptt_noise(&cleaned_final_text) {
                    if !superseded {
                        let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                            state: VoiceState::Idle,
                            level: 0.0,
                            message: Some("No speech detected".to_string()),
                        });
                    }
                } else if !superseded {
                    let polished_text = maybe_smart_polish_transcript(
                        &state,
                        &stt_cfg,
                        &cleaned_final_text,
                        outcome.avg_prob,
                        outcome.min_prob,
                        &screen_terms,
                    )
                    .await
                    .map(|p| text_pipeline.apply(&p));
                    let final_text = polished_text
                        .clone()
                        .unwrap_or_else(|| cleaned_final_text.clone());
                    {
                        let dev_cfg = state.settings.read().dev_recorder.clone();
                        if effective_dev_recorder_enabled(&dev_cfg) {
                            let win_snap = state.focused_window.read().clone();
                            spawn_dev_utterance_recording(
                                state.clone(),
                                "push_to_talk",
                                win_snap
                                    .as_ref()
                                    .map(|w| w.app_name.clone())
                                    .unwrap_or_default(),
                                win_snap.and_then(|w| w.context_label),
                                raw_final_text.clone(),
                                None,
                                final_text.clone(),
                                outcome
                                    .model
                                    .clone()
                                    .unwrap_or_else(|| stt_cfg.model.clone()),
                                stt_cfg.vad_threshold,
                                Vec::new(),
                                Vec::new(),
                                Some(tail_repro_pcm(&recorded_pcm)),
                            );
                        }
                    }
                    spawn_voice_usage_recording(
                        state.clone(),
                        stt_cfg.clone(),
                        None,
                        recorded_pcm,
                        None,
                        outcome.model.unwrap_or_else(|| stt_cfg.model.clone()),
                        None,
                        raw_final_text,
                        polished_text,
                        outcome.avg_prob,
                        outcome.min_prob,
                        active_initial_prompt,
                    );
                    ask_preview_guard.dismiss_now();
                    handle_completed_transcript(
                        &state,
                        final_text,
                        TranscriptSource::PushToTalk,
                    );
                }
            }
            Err(err) => {
                if !superseded {
                    let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                        state: VoiceState::Error,
                        level: 0.0,
                        message: Some(format!("STT failed: {err}")),
                    });
                }
                state.upsert_card(HudCard::new(
                    "Voice Transcription Error",
                    None,
                    format!("{err}"),
                    "voice",
                    HudCardStatus::Error,
                ));
            }
        }
    });
}

fn handle_completed_transcript(state: &AppState, mut transcript: String, source: TranscriptSource) {
    // Strip any configured trailing Ask-mode send keyword (e.g. "... send it") before sending
    // to the LLM or mirroring to the transcript, while never altering live Voice Type dictation.
    if !should_voice_dictate_to_focused_app(state) {
        let stt_cfg = state.settings.read().stt.clone();
        match apply_ask_send_keyword_strip(&transcript, &stt_cfg) {
            AskKeywordStripOutcome::Stripped {
                prompt,
                matched_keyword,
            } => {
                tracing::debug!(
                    keyword = %matched_keyword,
                    "stripped trailing Ask-mode send keyword from transcript"
                );
                transcript = prompt;
            }
            AskKeywordStripOutcome::EmptyAfterStrip { matched_keyword } => {
                tracing::debug!(
                    keyword = %matched_keyword,
                    "Ask-mode transcript contained only the send keyword; ignoring empty prompt"
                );
                let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                    state: VoiceState::Idle,
                    level: 0.0,
                    message: Some("No question spoken before send keyword".to_string()),
                });
                return;
            }
            AskKeywordStripOutcome::Unchanged(_) => {}
        }
    }

    if state.call_mic_active.load(Ordering::Relaxed) {
        let seg = TranscriptSegment::new(TranscriptSpeaker::User, source, transcript.clone());
        state.store.push_transcript(seg.clone());
        let _ = state.events_tx.send(HudEvent::VoiceTranscribed(seg));
    }
    let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
        state: VoiceState::Idle,
        level: 0.0,
        message: None,
    });

    spawn_route_prompt(
        state.clone(),
        Some(transcript),
        None,
        None,
        None,
        "voice".to_string(),
    );
}

struct CallFinalGuard {
    counter: Arc<AtomicUsize>,
    abort_flag: Arc<AtomicBool>,
}

impl CallFinalGuard {
    fn enter(
        counter: &Arc<AtomicUsize>,
        abort_flag: &Arc<AtomicBool>,
        should_abort_interim: bool,
    ) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        if should_abort_interim {
            abort_flag.store(true, Ordering::SeqCst);
        }
        Self {
            counter: counter.clone(),
            abort_flag: abort_flag.clone(),
        }
    }
}

impl Drop for CallFinalGuard {
    fn drop(&mut self) {
        let prev = self.counter.fetch_sub(1, Ordering::SeqCst);
        if prev <= 1 {
            // Unconditionally clear abort_flag when the last final guard exits so switching
            // between single-model and dual-model mid-call can never leave interim passes wedged.
            self.abort_flag.store(false, Ordering::SeqCst);
        }
    }
}

fn build_speaker_rolling_context(
    state: &AppState,
    speaker: TranscriptSpeaker,
) -> (String, Option<String>) {
    let recent: Vec<String> = state
        .store
        .recent_transcripts(8)
        .into_iter()
        .filter(|s| s.speaker == speaker)
        .take(2)
        .map(|s| s.text)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let prev_line = recent.last().cloned().unwrap_or_default();
    let rolling_prompt = if recent.is_empty() {
        None
    } else {
        // Keep Whisper's initial prompt concise (~220 chars tail) so long call utterances never
        // blow past Whisper's 224-token prompt budget or slow down encoder prefill.
        let joined = recent.join(" ");
        const MAX_PROMPT_CHARS: usize = 220;
        let char_count = joined.chars().count();
        if char_count <= MAX_PROMPT_CHARS {
            Some(joined)
        } else {
            let skip = char_count - MAX_PROMPT_CHARS;
            let byte_idx = joined
                .char_indices()
                .nth(skip)
                .map(|(i, _)| i)
                .unwrap_or(0);
            let tail = joined[byte_idx..].trim_start();
            let aligned = tail.split_once(' ').map(|(_, rest)| rest).unwrap_or(tail);
            Some(aligned.to_string())
        }
    };
    (prev_line, rolling_prompt)
}

fn emit_call_interim(
    state: &AppState,
    speaker: TranscriptSpeaker,
    text: String,
    latency_ms: Option<u32>,
) {
    let _ = state.events_tx.send(HudEvent::CallTranscriptInterim {
        speaker,
        text,
        latency_ms,
    });
}

fn spawn_vad_consumer(state: AppState) {
    let mut vad_rx = state.audio.subscribe_vad_pcm_segments();
    tauri::async_runtime::spawn(async move {
        loop {
            let (epoch, pcm_16k) = match vad_rx.recv().await {
                Ok(v) => v,
                Err(broadcast::error::RecvError::Lagged(missed)) => {
                    tracing::warn!(missed, "VAD audio consumer lagged; skipping dropped segments");
                    continue;
                }
                Err(broadcast::error::RecvError::Closed) => break,
            };
            let call_session_id = resolve_vad_call_session_id(
                state.call_mic_active.load(Ordering::SeqCst),
                epoch,
                state.call_mic_draining_until_epoch.load(Ordering::SeqCst),
                state.call_session.lock().active_or_draining_id(),
            );
            let in_call = call_session_id.is_some();
            let sys_rms_at_recv = if in_call {
                state.sys_audio.current_level()
            } else {
                0.0
            };
            let stt_cfg = state.settings.read().stt.clone();
            // When VAD is only open for Focus-Armed Always-On Voice Type standby (and legacy
            // Hands-Free VAD is off), ignore finalized non-call VAD segments so speaking on a
            // non-editable webpage never triggers rogue Ask HUD transcriptions or GPU work.
            if !in_call && !stt_cfg.enable_vad {
                continue;
            }
            // Enter `CallFinalGuard` BEFORE advancing `last_finalized_mic_epoch` so the live
            // interim worker never observes `finalized >= epoch && !final_inflight` and blanks
            // the active caption prematurely before the finalized transcript arrives.
            let _guard = if in_call {
                let single_model = stt_cfg.provider == SttProviderKind::LocalWhisper
                    && !is_dual_model_active(&stt_cfg);
                Some(CallFinalGuard::enter(
                    &state.call_final_inflight,
                    &state.call_interim_abort,
                    single_model,
                ))
            } else {
                None
            };
            state
                .last_finalized_mic_epoch
                .fetch_max(epoch, Ordering::SeqCst);
            if !in_call {
                let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                    state: VoiceState::Transcribing,
                    level: 0.0,
                    message: Some("Transcribing hands-free speech...".to_string()),
                });
            }
            let api_key = match stt_cfg.provider {
                SttProviderKind::OpenAiCompatible => state
                    .secrets
                    .get_key("openai_compatible")
                    .or_else(|| state.secrets.get_key("openai")),
                SttProviderKind::Deepgram => state.secrets.get_key("deepgram"),
                SttProviderKind::LocalWhisper
                | SttProviderKind::AppleSpeech
                | SttProviderKind::LocalWhisperCli => None,
            };
            let (prev_line, rolling_prompt) = if in_call {
                build_speaker_rolling_context(&state, TranscriptSpeaker::User)
            } else {
                (String::new(), None)
            };

            let vad_dur_secs = pcm_16k.len() as f32 / 16_000.0;
            let dev_rec_vad_pcm = {
                let dev_cfg = state.settings.read().dev_recorder.clone();
                if effective_dev_recorder_enabled(&dev_cfg) {
                    Some(pcm_16k.clone())
                } else {
                    None
                }
            };
            let progress_tx = state.events_tx.clone();
            let stt_res: Result<(String, Option<u32>)> =
                if stt_cfg.provider == SttProviderKind::LocalWhisper {
                    // Finalized VAD chunks always use the high-accuracy primary model.
                    transcribe_embedded_whisper_pcm_with_options(
                        &stt_cfg,
                        pcm_16k,
                        rolling_prompt.as_deref(),
                        false,
                        false,
                        None,
                        move |p| {
                            emit_whisper_download_progress(&progress_tx, p, !in_call);
                        },
                    )
                    .await
                    .map(|(text, ms, _)| (text, Some(ms.round() as u32)))
                } else {
                    let wav_res = tokio::task::spawn_blocking(move || encode_pcm_16khz_to_wav(&pcm_16k))
                        .await
                        .unwrap_or_else(|e| Err(anyhow::anyhow!("wav encoder worker error: {e}")));
                    match wav_res {
                        Ok(wav_bytes) => {
                            if in_call {
                                transcribe_wav_with_context(
                                    &stt_cfg,
                                    api_key.as_deref(),
                                    &wav_bytes,
                                    rolling_prompt.as_deref(),
                                    move |p| {
                                        emit_whisper_download_progress(&progress_tx, p, false);
                                    },
                                )
                                .await
                                .map(|text| (text, None))
                            } else {
                                transcribe_wav_with_progress(
                                    &stt_cfg,
                                    api_key.as_deref(),
                                    &wav_bytes,
                                    move |p| {
                                        emit_whisper_download_progress(&progress_tx, p, true);
                                    },
                                )
                                .await
                                .map(|text| (text, None))
                            }
                        }
                        Err(e) => Err(e),
                    }
                };

            match stt_res {
                Ok((raw_transcript, latency_ms)) => {
                    if let Some(sid) = call_session_id {
                        // Record-owned mic segment: NEVER leak into Input/Ask mode even if the
                        // user stopped Record Mode mid-transcription!
                        let disposition = state.call_session.lock().evaluate_segment(sid);
                        if matches!(disposition, SegmentDisposition::Accept { .. }) {
                            let raw_cleaned = raw_transcript.trim();
                            if !is_record_stt_noise(raw_cleaned) {
                                let cleaned = dedup_overlap_prefix(&prev_line, raw_cleaned);
                                if !is_record_stt_noise(&cleaned) {
                                    let now_ms =
                                        state.app_boot_instant.elapsed().as_millis() as u64;
                                    let sys_active = sys_rms_at_recv >= 0.012
                                        || state.sys_audio.current_level() >= 0.012;
                                    let is_echo = state.call_echo_dedup.lock().is_mic_echo(
                                        &cleaned,
                                        now_ms,
                                        sys_active,
                                    );
                                    if is_echo {
                                        tracing::debug!(
                                            text = %cleaned,
                                            "suppressed speaker-to-mic acoustic echo in Record Mode"
                                        );
                                    } else {
                                        if let Some(pcm_for_dev) = dev_rec_vad_pcm {
                                            let win_snap = state.focused_window.read().clone();
                                            spawn_dev_utterance_recording(
                                                state.clone(),
                                                "call_mic_vad",
                                                win_snap
                                                    .as_ref()
                                                    .map(|w| w.app_name.clone())
                                                    .unwrap_or_default(),
                                                win_snap.and_then(|w| w.context_label),
                                                raw_cleaned.to_string(),
                                                None,
                                                cleaned.clone(),
                                                stt_cfg.model.clone(),
                                                stt_cfg.vad_threshold,
                                                Vec::new(),
                                                Vec::new(),
                                                Some(pcm_for_dev),
                                            );
                                        }
                                        state
                                            .call_diarizer
                                            .lock()
                                            .record_user_speech_secs(vad_dur_secs);
                                        let seg = TranscriptSegment::new(
                                            TranscriptSpeaker::User,
                                            TranscriptSource::Vad,
                                            cleaned,
                                        )
                                        .with_speaker_identity("you", "You", None);
                                        state.store.push_transcript(seg.clone());
                                        let _ = state.events_tx.send(HudEvent::VoiceTranscribed(seg));
                                    }
                                }
                            }
                        }
                        // Clear interim AFTER VoiceTranscribed so the frontend swaps interim -> final
                        // atomically (zero disappear/reappear flash), while still clearing noise/echo.
                        let (cur_epoch, cur_samples) = state.audio.vad_progress();
                        if cur_epoch <= epoch || cur_samples == 0 {
                            emit_call_interim(
                                &state,
                                TranscriptSpeaker::User,
                                String::new(),
                                latency_ms,
                            );
                        }
                    } else if state.call_mic_active.load(Ordering::Relaxed) {
                        // Transcript mic turned on while a hands-free utterance was in-flight; drop cleanly.
                        if !state.audio.is_recording() {
                            let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                                state: VoiceState::Idle,
                                level: 0.0,
                                message: None,
                            });
                        }
                    } else {
                        let raw_cleaned = raw_transcript.trim();
                        let text_pipeline = dictation_core::DictationTextPipeline::new(
                            stt_cfg.remove_filler_words,
                            &stt_cfg.custom_vocabulary,
                        );
                        let cleaned = text_pipeline.apply(raw_cleaned);
                        if cleaned.len() >= 3 && !is_stt_noise(&cleaned) {
                            if let Some(pcm_for_dev) = dev_rec_vad_pcm {
                                let win_snap = state.focused_window.read().clone();
                                spawn_dev_utterance_recording(
                                    state.clone(),
                                    "hands_free_vad",
                                    win_snap
                                        .as_ref()
                                        .map(|w| w.app_name.clone())
                                        .unwrap_or_default(),
                                    win_snap.and_then(|w| w.context_label),
                                    raw_cleaned.to_string(),
                                    None,
                                    cleaned.clone(),
                                    stt_cfg.model.clone(),
                                    stt_cfg.vad_threshold,
                                    Vec::new(),
                                    Vec::new(),
                                    Some(pcm_for_dev),
                                );
                            }
                            handle_completed_transcript(
                                &state,
                                cleaned,
                                TranscriptSource::Vad,
                            );
                        } else if !state.audio.is_recording() {
                            let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                                state: VoiceState::Idle,
                                level: 0.0,
                                message: None,
                            });
                        }
                    }
                }
                Err(err) => {
                    tracing::warn!(%err, "VAD transcription failed");
                    if in_call {
                        emit_call_interim(&state, TranscriptSpeaker::User, String::new(), None);
                    } else if !state.audio.is_recording() {
                        let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                            state: VoiceState::Idle,
                            level: 0.0,
                            message: None,
                        });
                    }
                }
            }
        }
    });
}

fn is_stt_noise(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.len() < 3 || !trimmed.chars().any(|c| c.is_alphanumeric()) {
        return true;
    }
    let lower = trimmed.to_lowercase();
    matches!(
        lower.as_str(),
        "[blank_audio]"
            | "(blank audio)"
            | "[silence]"
            | "(silence)"
            | "[music]"
            | "(music)"
            | "[applause]"
            | "thank you."
            | "thanks for watching."
            | "you"
    ) || (trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.len() < 28)
}

fn looks_like_call_question(text: &str) -> bool {
    let lower = text.trim().to_lowercase();
    if lower.is_empty() {
        return false;
    }
    if lower.contains('?') {
        return true;
    }
    const CUES: &[&str] = &[
        "what ",
        "what's ",
        "whats ",
        "how ",
        "how's ",
        "why ",
        "when ",
        "where ",
        "which ",
        "who ",
        "can you ",
        "could you ",
        "would you ",
        "do you ",
        "did you ",
        "have you ",
        "are you ",
        "tell me ",
        "explain ",
        "walk me through",
        "thoughts on",
        "what do you think",
        "any questions",
        "does that make sense",
        "how would you",
        "why did you",
    ];
    CUES.iter().any(|cue| lower.contains(cue))
}

pub fn should_auto_trigger_call_copilot(
    latest_text: &str,
    words_since_ai: usize,
    last_ai_at: Option<DateTime<Utc>>,
    now: DateTime<Utc>,
) -> bool {
    let elapsed_secs = last_ai_at
        .map(|prev| (now - prev).num_seconds())
        .unwrap_or(999);
    if elapsed_secs < 12 {
        return false;
    }
    let word_count = latest_text.split_whitespace().count();
    if looks_like_call_question(latest_text) && word_count >= 4 {
        return true;
    }
    words_since_ai >= 30 && elapsed_secs >= 22
}

fn emit_call_state(state: &AppState, level: f32, message: Option<String>) {
    let _ = state.events_tx.send(HudEvent::CallStateChanged {
        active: state.call_mode_active.load(Ordering::Relaxed),
        mic_active: state.call_mic_active.load(Ordering::Relaxed),
        auto_answer: state.call_auto_answer.load(Ordering::Relaxed),
        level,
        message,
    });
}

static SPEAKER_MODEL_DOWNLOAD_INFLIGHT: AtomicBool = AtomicBool::new(false);
static VOICEPRINT_IO_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn spawn_upsert_voiceprint(
    call_diarizer: Arc<Mutex<SpeakerClusterer>>,
    voiceprints: Arc<VoiceprintStore>,
    profile_id: String,
    fallback_vp: dictation_core::diarization::SavedVoiceprint,
) {
    tauri::async_runtime::spawn_blocking(move || {
        let _io_guard = VOICEPRINT_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Re-read the latest in-memory voiceprint snapshot for this profile under the IO lock
        // so out-of-order blocking tasks from rapid renames/merges can never overwrite newer state.
        let latest = call_diarizer
            .lock()
            .saved_voiceprint_by_id(&profile_id)
            .unwrap_or(fallback_vp);
        if let Err(err) = voiceprints.upsert(latest) {
            tracing::warn!(%err, profile_id = %profile_id, "failed to persist speaker voiceprint");
        }
    });
}

fn sync_diarizer_backend(state: &AppState) {
    let target_backend = state.call_embedder.backend_id();
    let target_threshold = state.call_embedder.default_threshold();
    let needs_upgrade = state.call_diarizer.lock().backend_id() != target_backend;
    if !needs_upgrade {
        return;
    }
    let saved = {
        let _io_guard = VOICEPRINT_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        state.voiceprints.load_all()
    };
    let mut diarizer = state.call_diarizer.lock();
    if diarizer.backend_id() != target_backend {
        let mut next = SpeakerClusterer::new(target_backend, target_threshold, 8);
        next.load_saved_voiceprints(saved);
        *diarizer = next;
        tracing::info!(
            backend = target_backend,
            threshold = target_threshold,
            "Upgraded live speaker diarizer backend"
        );
    }
}

/// Ensures the ~14 MB pre-compiled CAM++ CoreML speaker-embedding model (`CamPlusPlus.mlmodelc`)
/// is cached locally on macOS and hot-upgrades `state.call_embedder` onto Apple Neural Engine
/// without blocking app startup or active transcription.
fn spawn_speaker_model_ensure(state: AppState) {
    if state.call_embedder.is_neural_active() {
        let embedder = state.call_embedder.clone();
        tauri::async_runtime::spawn(async move {
            let _ = tokio::task::spawn_blocking(move || embedder.warmup()).await;
        });
        return;
    }
    if SPEAKER_MODEL_DOWNLOAD_INFLIGHT
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    tauri::async_runtime::spawn(async move {
        struct ResetGuard;
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                SPEAKER_MODEL_DOWNLOAD_INFLIGHT.store(false, Ordering::SeqCst);
            }
        }
        let _reset = ResetGuard;

        #[cfg(target_os = "macos")]
        match ensure_coreml_speaker_model().await {
            Ok(path) => {
                let embedder = state.call_embedder.clone();
                let upgraded = tokio::task::spawn_blocking(move || {
                    let ok = embedder.try_reload_coreml();
                    if ok {
                        embedder.warmup();
                    }
                    ok
                })
                .await
                .unwrap_or(false);
                if upgraded {
                    sync_diarizer_backend(&state);
                    tracing::info!(
                        path = %path.display(),
                        backend = state.call_embedder.backend_id(),
                        "Hot-upgraded speaker diarization to CoreML neural embeddings"
                    );
                }
            }
            Err(err) => {
                tracing::warn!(
                    %err,
                    "background CAM++ CoreML speaker model download skipped (continuing with acoustic fallback)"
                );
            }
        }
    });
}

fn spawn_call_audio_consumer(state: AppState) {
    let mut seg_rx = state.sys_audio.subscribe_pcm_segments();
    tauri::async_runtime::spawn(async move {
        loop {
            let (epoch, pcm_16k) = match seg_rx.recv().await {
                Ok(v) => v,
                Err(broadcast::error::RecvError::Lagged(missed)) => {
                    tracing::warn!(missed, "Call system-audio consumer lagged; skipping dropped segments");
                    continue;
                }
                Err(broadcast::error::RecvError::Closed) => break,
            };
            let Some(seg_session_id) = state.call_session.lock().active_or_draining_id() else {
                state
                    .last_finalized_sys_epoch
                    .fetch_max(epoch, Ordering::SeqCst);
                continue;
            };
            if crate::dashcam::should_skip_system_audio_transcription(&state) {
                state
                    .last_finalized_sys_epoch
                    .fetch_max(epoch, Ordering::SeqCst);
                continue;
            }
            let stt_cfg = state.settings.read().stt.clone();
            let single_model = stt_cfg.provider == SttProviderKind::LocalWhisper
                && !is_dual_model_active(&stt_cfg);
            // Enter `CallFinalGuard` BEFORE advancing `last_finalized_sys_epoch` so the live
            // interim worker never blanks the caption before the finalized segment is ready.
            let _guard = CallFinalGuard::enter(
                &state.call_final_inflight,
                &state.call_interim_abort,
                single_model,
            );
            state
                .last_finalized_sys_epoch
                .fetch_max(epoch, Ordering::SeqCst);
            let api_key = match stt_cfg.provider {
                SttProviderKind::OpenAiCompatible => state
                    .secrets
                    .get_key("openai_compatible")
                    .or_else(|| state.secrets.get_key("openai")),
                SttProviderKind::Deepgram => state.secrets.get_key("deepgram"),
                SttProviderKind::LocalWhisper
                | SttProviderKind::AppleSpeech
                | SttProviderKind::LocalWhisperCli => None,
            };
            let (prev_line, rolling_prompt) =
                build_speaker_rolling_context(&state, TranscriptSpeaker::System);

            let emb_pcm = pcm_16k.clone();
            let pcm_for_turns = pcm_16k.clone();
            let embedder = state.call_embedder.clone();
            // Run full-chunk speaker embedding in parallel with Whisper so single-turn chunks
            // pay ~0ms diarization latency.
            let emb_task = tokio::task::spawn_blocking(move || embedder.embed(&emb_pcm));

            let progress_tx = state.events_tx.clone();
            let stt_res: Result<(String, Vec<WhisperTimedSegment>, Option<u32>)> =
                if stt_cfg.provider == SttProviderKind::LocalWhisper {
                    // Finalized call chunks always use the high-accuracy primary model.
                    transcribe_embedded_whisper_pcm_detailed(
                        &stt_cfg,
                        pcm_16k,
                        rolling_prompt.as_deref(),
                        false,
                        false,
                        None,
                        move |p| {
                            emit_whisper_download_progress(&progress_tx, p, false);
                        },
                    )
                    .await
                    .map(|res| (res.text, res.segments, Some(res.inference_ms.round() as u32)))
                } else {
                    let wav_res = tokio::task::spawn_blocking(move || encode_pcm_16khz_to_wav(&pcm_16k))
                        .await
                        .unwrap_or_else(|e| Err(anyhow::anyhow!("wav encoder worker error: {e}")));
                    match wav_res {
                        Ok(wav_bytes) => transcribe_wav_with_context(
                            &stt_cfg,
                            api_key.as_deref(),
                            &wav_bytes,
                            rolling_prompt.as_deref(),
                            move |p| {
                                emit_whisper_download_progress(&progress_tx, p, false);
                            },
                        )
                        .await
                        .map(|text| (text, Vec::new(), None)),
                        Err(e) => Err(e),
                    }
                };
            let embedding_opt = emb_task.await.ok().flatten();

            // Evaluate session disposition AFTER async STT completes:
            // - Active(same session): commit transcript + allow auto-copilot.
            // - Draining(same session): commit final drained sentence, suppress late auto-copilot.
            // - Idle / newer session: drop stale segment cleanly.
            let allow_auto_copilot = match state.call_session.lock().evaluate_segment(seg_session_id)
            {
                SegmentDisposition::Accept { allow_auto_copilot } => allow_auto_copilot,
                SegmentDisposition::Drop => continue,
            };

            match stt_res {
                Ok((raw_text, timed_segments, latency_ms)) => {
                    let state_for_turns = state.clone();
                    let prev_line_owned = prev_line.clone();
                    let now_ms = state.app_boot_instant.elapsed().as_millis() as u64;
                    let turns = tokio::task::spawn_blocking(move || {
                        sync_diarizer_backend(&state_for_turns);
                        let mut diarizer = state_for_turns.call_diarizer.lock();
                        let fallback_last_speaker = state_for_turns
                            .store
                            .recent_transcripts(8)
                            .into_iter()
                            .find(|t| {
                                t.speaker == TranscriptSpeaker::System && t.speaker_id.is_some()
                            })
                            .map(|last_remote| {
                                (
                                    last_remote
                                        .speaker_id
                                        .unwrap_or_else(|| "spk-1".to_string()),
                                    last_remote
                                        .speaker_label
                                        .unwrap_or_else(|| "Speaker 1".to_string()),
                                    last_remote.speaker_color,
                                )
                            });
                        let turns = diarize_timed_turns(
                            state_for_turns.call_embedder.as_ref(),
                            &mut diarizer,
                            &pcm_for_turns,
                            &timed_segments,
                            &raw_text,
                            &prev_line_owned,
                            embedding_opt.as_deref(),
                            fallback_last_speaker,
                        );
                        if turns.is_empty() {
                            return turns;
                        }
                        let backend_id = state_for_turns.call_embedder.backend_id();
                        // Hold `call_diarizer` across store push + event emission so concurrent
                        // `rename_call_speaker` / `merge_call_speakers` can never interleave and
                        // leave zombie deleted speakers or stale pre-rename labels.
                        for turn in &turns {
                            tracing::info!(
                                backend = backend_id,
                                speaker_id = turn.speaker_id.as_deref().unwrap_or("none"),
                                label = turn.speaker_label.as_deref().unwrap_or("Them"),
                                similarity = format_args!("{:.3}", turn.similarity),
                                is_new = turn.is_new,
                                dur_secs = format_args!("{:.2}", turn.dur_secs),
                                turns_in_chunk = turns.len(),
                                "diarized system-audio turn"
                            );
                            state_for_turns
                                .call_echo_dedup
                                .lock()
                                .record_system_utterance(&turn.text, now_ms);
                            let mut seg = TranscriptSegment::new(
                                TranscriptSpeaker::System,
                                TranscriptSource::SystemAudio,
                                turn.text.clone(),
                            );
                            if let (Some(id), Some(label)) =
                                (turn.speaker_id.clone(), turn.speaker_label.clone())
                            {
                                seg = seg.with_speaker_identity(id, label, turn.speaker_color);
                            }
                            state_for_turns.store.push_transcript(seg.clone());
                            let _ = state_for_turns
                                .events_tx
                                .send(HudEvent::VoiceTranscribed(seg));
                        }
                        turns
                    })
                    .await
                    .unwrap_or_default();

                    // Clear interim AFTER diarization + VoiceTranscribed emission so the UI
                    // swaps interim -> finalized text in one atomic render (zero blink/collapse).
                    let (cur_epoch, cur_samples) = state.sys_audio.speech_progress();
                    if cur_epoch <= epoch || cur_samples == 0 {
                        emit_call_interim(
                            &state,
                            TranscriptSpeaker::System,
                            String::new(),
                            latency_ms,
                        );
                    }

                    if turns.is_empty() {
                        continue;
                    }
                    *state.last_system_speech_at.lock() = Some(Utc::now());
                    let _ = crate::dashcam::emit_dashcam_status(&state);

                    let mut combined_text = String::new();
                    for turn in &turns {
                        if !combined_text.is_empty() {
                            combined_text.push(' ');
                        }
                        combined_text.push_str(&turn.text);
                    }

                    let added_words = combined_text.split_whitespace().count();
                    let total_words = state
                        .call_words_since_ai
                        .fetch_add(added_words, Ordering::Relaxed)
                        + added_words;

                    let auto_enabled =
                        allow_auto_copilot && state.call_auto_answer.load(Ordering::Relaxed);
                    let stream_busy = state.cards.read().iter().any(|c| {
                        c.status == HudCardStatus::Streaming
                            && !c.source.starts_with("call-inspect:")
                    });
                    let should_trigger = if auto_enabled && !stream_busy {
                        let now = Utc::now();
                        let mut last_at_guard = state.last_call_ai_at.lock();
                        if should_auto_trigger_call_copilot(
                            &combined_text,
                            total_words,
                            *last_at_guard,
                            now,
                        ) {
                            state.call_words_since_ai.store(0, Ordering::Relaxed);
                            *last_at_guard = Some(now);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if should_trigger {
                        spawn_call_copilot_assist(state.clone(), "auto".to_string(), Vec::new());
                    }
                }
                Err(err) => {
                    emit_call_interim(&state, TranscriptSpeaker::System, String::new(), None);
                    tracing::warn!(%err, "call audio transcription failed");
                    emit_call_state(
                        &state,
                        0.0,
                        Some(format!("Call STT warning: {err}")),
                    );
                }
            }
        }
    });
}

/// Real-time streaming interim caption worker for Call Mode (Local Whisper Metal GPU).
/// Snapshots in-progress speech every ~200ms directly as 16kHz PCM so words appear live
/// mid-sentence with sub-second latency, while yielding immediately to finalized chunks.
fn spawn_call_live_interim_worker(state: AppState) {
    tauri::async_runtime::spawn(async move {
        let mut last_sys_epoch: u64 = 0;
        let mut last_sys_samples: usize = 0;
        let mut sys_has_interim = false;

        let mut last_mic_epoch: u64 = 0;
        let mut last_mic_samples: usize = 0;
        let mut mic_has_interim = false;

        let mut last_chosen_speaker: Option<TranscriptSpeaker> = None;

        loop {
            if !state.is_any_system_audio_session_active() {
                if sys_has_interim {
                    emit_call_interim(&state, TranscriptSpeaker::System, String::new(), None);
                    sys_has_interim = false;
                }
                if mic_has_interim {
                    emit_call_interim(&state, TranscriptSpeaker::User, String::new(), None);
                    mic_has_interim = false;
                }
                last_sys_samples = 0;
                last_mic_samples = 0;
                last_chosen_speaker = None;
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
                continue;
            }

            let stt_cfg = state.settings.read().stt.clone();
            if stt_cfg.provider != SttProviderKind::LocalWhisper {
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                continue;
            }

            // Pure path comparison (zero disk I/O).
            let dual_model = is_dual_model_active(&stt_cfg);
            if !dual_model && state.call_final_inflight.load(Ordering::SeqCst) > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(35)).await;
                continue;
            }

            // Lock-free atomic progress check BEFORE touching audio threads or spawning blocking tasks:
            // eliminates 40 spawn_blocking/sec + full PCM clones during silence or small deltas.
            let mic_active = state.call_mic_active.load(Ordering::Relaxed);
            let skip_sys_audio = crate::dashcam::should_skip_system_audio_transcription(&state);
            let (sys_epoch, sys_samples) = if skip_sys_audio {
                (0, 0)
            } else {
                state.sys_audio.speech_progress()
            };
            let (mic_epoch, mic_samples) = if mic_active {
                state.audio.vad_progress()
            } else {
                (0, 0)
            };

            let final_inflight = state.call_final_inflight.load(Ordering::SeqCst) > 0;
            let finalized_sys = state.last_finalized_sys_epoch.load(Ordering::SeqCst);
            let finalized_mic = state.last_finalized_mic_epoch.load(Ordering::SeqCst);

            if skip_sys_audio {
                if sys_has_interim {
                    emit_call_interim(&state, TranscriptSpeaker::System, String::new(), None);
                    sys_has_interim = false;
                }
                last_sys_samples = 0;
            } else if sys_samples == 0 {
                // Clear stale interim once the epoch has been finalized OR if the audio thread
                // advanced past `last_sys_epoch` (e.g. a sub-minimum noise burst was discarded).
                if sys_has_interim
                    && !final_inflight
                    && (last_sys_epoch <= finalized_sys || sys_epoch > last_sys_epoch)
                {
                    emit_call_interim(&state, TranscriptSpeaker::System, String::new(), None);
                    sys_has_interim = false;
                }
                last_sys_samples = 0;
            }
            if mic_samples == 0 {
                if mic_has_interim
                    && !final_inflight
                    && (last_mic_epoch <= finalized_mic || mic_epoch > last_mic_epoch)
                {
                    emit_call_interim(&state, TranscriptSpeaker::User, String::new(), None);
                    mic_has_interim = false;
                }
                last_mic_samples = 0;
            }

            // Minimum 0.20s spoken (3,200 samples) + >= 0.20s new audio since last pass (3,200 samples)
            // (~5 Hz updates: responsive while preventing partial-syllable tail jitter).
            let sys_delta = if sys_epoch != last_sys_epoch {
                sys_samples
            } else {
                sys_samples.saturating_sub(last_sys_samples)
            };
            let sys_ready = sys_samples >= 3_200
                && sys_epoch > finalized_sys
                && (sys_epoch != last_sys_epoch || sys_delta >= 3_200);

            let mic_delta = if mic_epoch != last_mic_epoch {
                mic_samples
            } else {
                mic_samples.saturating_sub(last_mic_samples)
            };
            let mic_ready = mic_active
                && mic_samples >= 3_200
                && mic_epoch > finalized_mic
                && (mic_epoch != last_mic_epoch || mic_delta >= 3_200);

            // Alternate fairly when both speakers are talking simultaneously so neither starves.
            let chosen_speaker = match (sys_ready, mic_ready) {
                (true, true) => match last_chosen_speaker {
                    Some(TranscriptSpeaker::System) => Some(TranscriptSpeaker::User),
                    _ => Some(TranscriptSpeaker::System),
                },
                (true, false) => Some(TranscriptSpeaker::System),
                (false, true) => Some(TranscriptSpeaker::User),
                (false, false) => None,
            };

            let Some(speaker) = chosen_speaker else {
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                continue;
            };

            // Snapshot ONLY the chosen speaker's buffer (zero wasted work for the other channel).
            let snap_res = match speaker {
                TranscriptSpeaker::System => {
                    let sys_audio = state.sys_audio.clone();
                    tokio::task::spawn_blocking(move || sys_audio.snapshot_speech_pcm_16khz())
                        .await
                        .ok()
                        .and_then(|r| r.ok())
                }
                TranscriptSpeaker::User => {
                    let mic_audio = state.audio.clone();
                    tokio::task::spawn_blocking(move || mic_audio.snapshot_vad_pcm_16khz())
                        .await
                        .ok()
                        .and_then(|r| r.ok())
                }
            };
            let Some((epoch, pcm_16k)) = snap_res.filter(|(_, buf)| buf.len() >= 3_200) else {
                tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                continue;
            };

            // Skip wasted GPU inference if this epoch was finalized while snapshotting.
            let already_finalized = match speaker {
                TranscriptSpeaker::System => {
                    state.last_finalized_sys_epoch.load(Ordering::SeqCst)
                }
                TranscriptSpeaker::User => {
                    state.last_finalized_mic_epoch.load(Ordering::SeqCst)
                }
            };
            if epoch <= already_finalized {
                continue;
            }

            last_chosen_speaker = Some(speaker.clone());
            let sample_count = pcm_16k.len();
            match speaker {
                TranscriptSpeaker::System => {
                    last_sys_epoch = epoch;
                    last_sys_samples = sample_count;
                }
                TranscriptSpeaker::User => {
                    last_mic_epoch = epoch;
                    last_mic_samples = sample_count;
                }
            }

            let (prev_line, rolling_prompt) = build_speaker_rolling_context(&state, speaker.clone());
            let progress_tx = state.events_tx.clone();
            let abort_flag = if dual_model {
                None
            } else {
                Some(state.call_interim_abort.clone())
            };
            let res = transcribe_embedded_whisper_pcm_with_options(
                &stt_cfg,
                pcm_16k,
                rolling_prompt.as_deref(),
                true,
                true,
                abort_flag,
                move |p| {
                    emit_whisper_download_progress(&progress_tx, p, false);
                },
            )
            .await;

            if !state.is_any_system_audio_session_active() {
                continue;
            }
            if speaker == TranscriptSpeaker::System
                && crate::dashcam::should_skip_system_audio_transcription(&state)
            {
                continue;
            }

            // Discard if this utterance was already finalized while inference was running.
            let latest_finalized = match speaker {
                TranscriptSpeaker::System => {
                    state.last_finalized_sys_epoch.load(Ordering::SeqCst)
                }
                TranscriptSpeaker::User => {
                    state.last_finalized_mic_epoch.load(Ordering::SeqCst)
                }
            };
            if epoch <= latest_finalized {
                continue;
            }

            if let Ok((raw_text, infer_ms, _model_used)) = res {
                let raw_cleaned = raw_text.trim();
                if !is_record_stt_noise(raw_cleaned) {
                    let cleaned = dedup_overlap_prefix(&prev_line, raw_cleaned);
                    if !is_record_stt_noise(&cleaned) {
                        emit_call_interim(
                            &state,
                            speaker.clone(),
                            cleaned,
                            Some(infer_ms.round() as u32),
                        );
                        match speaker {
                            TranscriptSpeaker::System => sys_has_interim = true,
                            TranscriptSpeaker::User => mic_has_interim = true,
                        }
                    }
                }
            }
        }
    });
}

fn spawn_call_copilot_assist(state: AppState, mode: String, flagged_excerpts: Vec<String>) {
    let task_slot = state.active_stream_task.clone();
    let mut slot_guard = task_slot.lock();
    if let Some(prev) = slot_guard.take() {
        prev.abort();
    }
    state.finish_streaming_feed_cards();

    let settings = state.settings.read().clone();
    let (title, instruction) = match mode.as_str() {
        "flagged" => (
            format!("Record · Flagged Breakdown ({})", settings.primary_model.model),
            "Analyze the specific moments and phrases the user flagged from the recording transcript below (grounded in the surrounding transcript and visible screen).\nFormat concisely in scannable markdown:\n### Flagged Moments Explained\n- For each flagged phrase/line, explain what it means, why it matters, and any key context or jargon\n### Connections & Implications\n- 1-2 bullets connecting the flagged points to the wider discussion\n### Follow-up Questions or Next Steps\n- 2 crisp questions or checks worth raising based on what was flagged",
        ),
        "questions" => (
            format!("Record · What to Ask ({})", settings.primary_model.model),
            "Based on the recording transcript, any flagged phrases, and what is visible on my screen, suggest the highest-signal questions I should ask right now.\nFormat concisely as:\n### Clarifying Questions\n- 2-3 sharp questions to uncover missing requirements, assumptions, or edge cases\n### Strategic / Technical Follow-ups\n- 2 thoughtful questions that show deep understanding or challenge trade-offs\nKeep every bullet short and directly speakable.",
        ),
        "summary" => (
            format!("Record · Summary ({})", settings.primary_model.model),
            "Summarize this recording so far in ultra-scannable markdown (highlighting any flagged moments if present):\n### Key Points Discussed\n- 3-5 crisp bullets\n### Decisions & Action Items\n- 2-3 bullets\n### Open Questions\n- 1-2 bullets",
        ),
        _ => (
            format!("Record · Quick Answer ({})", settings.primary_model.model),
            "Help me respond immediately to the latest question or topic from the recording. Combine the transcript, any flagged moments, and what is visible on my screen.\nFormat concisely as:\n### Quick Answer (Say This)\n- 2-3 crisp, natural talking points I can say right now\n### Key Context\n- 1-2 short facts connecting the recording and my screen (omit if nothing relevant on screen)\n### Smart Questions to Ask\n- 2 sharp follow-up questions I could ask next",
        ),
    };

    let mut transcripts = state.store.recent_transcripts(120);
    transcripts.reverse(); // chronological: oldest -> newest
    let latest_line = if mode == "flagged" && !flagged_excerpts.is_empty() {
        format!(
            "{} flagged {}",
            flagged_excerpts.len(),
            if flagged_excerpts.len() == 1 {
                "item"
            } else {
                "items"
            }
        )
    } else {
        transcripts
            .last()
            .map(|t| t.text.clone())
            .unwrap_or_else(|| "Using visible screen context".to_string())
    };

    // Upsert synchronously BEFORE spawning so concurrent auto-triggers observe `stream_busy == true`.
    let card = state.upsert_card(HudCard::new(
        title,
        Some(latest_line),
        String::new(),
        format!("call:{mode}"),
        HudCardStatus::Streaming,
    ));
    let card_id = card.id.clone();

    let handle = tauri::async_runtime::spawn(async move {
        // Capture fresh screen context (shared slides, code, docs, interviewer prompt)
        let state_for_cap = state.clone();
        let cap_res = tokio::task::spawn_blocking(move || collect_now(&state_for_cap, true)).await;
        let (snapshot_opt, frame_opt, redacted_win) = match cap_res {
            Ok(Ok((snap, frame, _))) if !snap.redacted => (Some(snap), frame, None),
            Ok(Ok((snap, _, _))) => (None, None, Some(snap.window)),
            _ => (None, None, None),
        };
        let call_win = if let Some(s) = snapshot_opt.as_ref() {
            s.window.clone()
        } else if let Some(w) = redacted_win {
            w
        } else {
            let privacy = settings.privacy.clone();
            tokio::task::spawn_blocking(move || {
                let need_url = !privacy.blocked_url_patterns.is_empty();
                scrub_window_if_redacted(inspect_focused_window_for_privacy(need_url), &privacy).0
            })
            .await
            .unwrap_or_default()
        };
        state.set_card_metadata(
            &card_id,
            build_card_context_metadata(
                &call_win,
                None,
                Some(&settings.primary_model.model),
                Some("call"),
            ),
        );

        let mut user_text = instruction.to_string();
        if let Some(flagged_block) = format_flagged_excerpts(&flagged_excerpts) {
            user_text.push_str("\n\n[Flagged Moments / Phrases by User]\n");
            user_text.push_str(&flagged_block);
        }
        let formatted_transcript = format_transcript_for_prompt(&transcripts, 16_000);
        if !formatted_transcript.is_empty() {
            user_text.push_str("\n\n[Recording Transcript (oldest → newest)]\n");
            user_text.push_str(&formatted_transcript);
        } else {
            user_text.push_str("\n\n[Recording Transcript]\n(No audio transcribed yet — answer based on the visible screen context.)");
        }

        if let Some(snap) = snapshot_opt.as_ref() {
            if !snap.combined_text.trim().is_empty() {
                let truncated: String = snap.combined_text.chars().take(2400).collect();
                user_text.push_str(&format!(
                    "\n\n[Visible Screen ({} — {})]\n{}",
                    snap.window.app_name, snap.window.window_title, truncated
                ));
            }
        }

        let (_, system_prompt, _) = resolve_preset(&settings, Some("call-copilot"));
        let (image_base64, image_mime) = if let Some(f) = frame_opt {
            tokio::task::spawn_blocking(move || (Some(f.to_base64()), f.mime_type))
                .await
                .unwrap_or_else(|_| (None, "image/jpeg".to_string()))
        } else {
            (None, "image/jpeg".to_string())
        };
        let msg = VisionMessage {
            system_prompt,
            user_text,
            image_base64,
            image_mime,
        };

        let api_key = state
            .secrets
            .get_for_provider(&settings.primary_model.provider);
        let requires_key = matches!(
            settings.primary_model.provider,
            shared_types::ProviderKind::OpenAi
                | shared_types::ProviderKind::Anthropic
                | shared_types::ProviderKind::Gemini
        );
        if requires_key && api_key.as_deref().map(str::trim).unwrap_or("").is_empty() {
            state.finish_card(
                &card_id,
                HudCardStatus::Info,
                Some(format!(
                    "No API key configured for **{:?}** (`{}`). Add an API key in **Settings → Models** (or switch to local Ollama) to enable Call Copilot answers.",
                    settings.primary_model.provider, settings.primary_model.model
                )),
            );
            return;
        }

        let state_delta = state.clone();
        let cid_delta = card_id.clone();
        match stream_completion(
            &settings.primary_model,
            api_key.as_deref(),
            &msg,
            move |delta| {
                state_delta.append_card_delta(&cid_delta, delta);
            },
        )
        .await
        {
            Ok(_) => state.finish_card(&card_id, HudCardStatus::Done, None),
            Err(err) => state.finish_card(
                &card_id,
                HudCardStatus::Error,
                Some(format!("**Call Copilot Error:** {err}")),
            ),
        }
    });

    *slot_guard = Some(handle);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CallInspectLensSpec {
    normalized: &'static str,
    label: &'static str,
    instruction: &'static str,
    system_prompt: &'static str,
    fast_text_only: bool,
    context_before: usize,
    context_after: usize,
    fallback_recent: usize,
    max_tokens_cap: Option<u32>,
}

fn resolve_call_inspect_lens(lens: &str) -> CallInspectLensSpec {
    const DEEP_DIVE_SYSTEM_PROMPT: &str = "You are a sharp, real-time Call Deep-Dive Reader inside a floating desktop HUD. The user clicked a specific part of their live call transcript to read more about it in a dedicated pop-up section while the call continues. Explain concepts, references, jargon, implications, and tactics clearly and accurately in crisp scannable markdown. Avoid filler intros or apologies; jump straight into high-signal information.";
    const FAST_DEFINE_SYSTEM_PROMPT: &str = "You are an ultra-fast live-conversation term explainer inside a floating desktop HUD. The user highlighted an unfamiliar term or phrase while talking. Give an accurate, plain-English 3-bullet card scannable in under 5 seconds. No preamble, no filler, no extra headings.";

    match lens {
        "define" => CallInspectLensSpec {
            normalized: "define",
            label: "Quick Define",
            instruction: "Define the focused term or phrase below using the immediate surrounding conversation for context.\nRespond with ONLY this exact 3-bullet card (no intro, no outro, no extra headings):\n1. **What it is:** 1 plain-English sentence explaining the term or concept.\n2. **Why it matters here:** 1 concise bullet on the tradeoff, implication, or role in this conversation.\n3. **Natural follow-up:** 1 smart, natural thing I can say or ask out loud right now.",
            system_prompt: FAST_DEFINE_SYSTEM_PROMPT,
            fast_text_only: true,
            context_before: 2,
            context_after: 2,
            fallback_recent: 4,
            max_tokens_cap: Some(280),
        },
        "critique" => CallInspectLensSpec {
            normalized: "critique",
            label: "Critique",
            instruction: "Critically evaluate the focused transcript excerpt below—stress-test the reasoning, claims, and framing using the surrounding call context and visible screen.\nFormat clearly in scannable markdown:\n### Core Claim & Strengths\n- 1-2 bullets summarizing what is solid or well-founded\n### Weaknesses, Gaps & Counterarguments\n- 2-3 sharp, concrete critiques (flawed logic, missing evidence, edge cases, or better alternatives)\n### How to Push Back Constructively\n- 1-2 concise ways to challenge or sharpen this point live",
            system_prompt: DEEP_DIVE_SYSTEM_PROMPT,
            fast_text_only: false,
            context_before: 6,
            context_after: 4,
            fallback_recent: 16,
            max_tokens_cap: None,
        },
        "reply" => CallInspectLensSpec {
            normalized: "reply",
            label: "How to Reply",
            instruction: "Help me respond directly to the focused transcript excerpt below, taking the surrounding call context and visible screen into account.\nFormat clearly in scannable markdown:\n### What You Can Say\n- 2-3 natural, directly speakable talking points\n### Concise One-Liner\n- One crisp sentence if I only have 5 seconds\n### Tone & Framing Tip\n- 1 short tactical note on nuance or what to emphasize",
            system_prompt: DEEP_DIVE_SYSTEM_PROMPT,
            fast_text_only: false,
            context_before: 6,
            context_after: 4,
            fallback_recent: 16,
            max_tokens_cap: None,
        },
        "questions" => CallInspectLensSpec {
            normalized: "questions",
            label: "Follow-up Questions",
            instruction: "Suggest the sharpest follow-up questions I can ask specifically about the focused transcript excerpt below.\nFormat clearly in scannable markdown:\n### Clarifying Questions\n- 2-3 direct questions to nail down specifics, definitions, or expectations\n### Deeper Technical / Strategic Probes\n- 2-3 thoughtful questions that uncover trade-offs, edge cases, or hidden constraints",
            system_prompt: DEEP_DIVE_SYSTEM_PROMPT,
            fast_text_only: false,
            context_before: 6,
            context_after: 4,
            fallback_recent: 16,
            max_tokens_cap: None,
        },
        "risks" => CallInspectLensSpec {
            normalized: "risks",
            label: "Risks & Fact-Check",
            instruction: "Critically examine the focused transcript excerpt below for assumptions, edge cases, blind spots, or claims worth verifying.\nFormat clearly in scannable markdown:\n### Hidden Assumptions & Trade-offs\n- 2-3 crisp bullets\n### Things to Verify / Watch Out For\n- 2-3 concrete checks, potential pitfalls, or counter-considerations",
            system_prompt: DEEP_DIVE_SYSTEM_PROMPT,
            fast_text_only: false,
            context_before: 6,
            context_after: 4,
            fallback_recent: 16,
            max_tokens_cap: None,
        },
        "custom" => CallInspectLensSpec {
            normalized: "custom",
            label: "Custom Deep Dive",
            instruction: "Answer my specific question about the focused transcript excerpt below, grounded in the surrounding call context and visible screen. Be direct, thorough yet easy to scan during a live call.",
            system_prompt: DEEP_DIVE_SYSTEM_PROMPT,
            fast_text_only: false,
            context_before: 6,
            context_after: 4,
            fallback_recent: 16,
            max_tokens_cap: None,
        },
        _ => CallInspectLensSpec {
            normalized: "explain",
            label: "Deep Dive",
            instruction: "Give me a clear, helpful deep-dive explanation of the focused transcript excerpt below so I can quickly read and understand every detail during the call.\nFormat clearly in scannable markdown:\n### What This Means\n- Plain-English explanation of the point, concept, or reference\n### Key Concepts & Background\n- Break down any jargon, acronyms, architecture, or implicit context mentioned (omit if self-explanatory)\n### Why It Matters in This Call\n- 1-2 bullets tying it to the surrounding conversation and visible screen",
            system_prompt: DEEP_DIVE_SYSTEM_PROMPT,
            fast_text_only: false,
            context_before: 6,
            context_after: 4,
            fallback_recent: 16,
            max_tokens_cap: None,
        },
    }
}

fn select_call_inspect_model(
    settings: &AppSettings,
    secrets: &SecretStore,
    spec: CallInspectLensSpec,
) -> (shared_types::ModelConfig, Option<String>) {
    let mut cfg = if spec.fast_text_only && settings.use_watcher_model {
        let watcher = &settings.watcher_model;
        let watcher_key = secrets.get_for_provider(&watcher.provider);
        let watcher_requires_key = matches!(
            watcher.provider,
            shared_types::ProviderKind::OpenAi
                | shared_types::ProviderKind::Anthropic
                | shared_types::ProviderKind::Gemini
        );
        if !watcher_requires_key
            || watcher_key
                .as_deref()
                .map(str::trim)
                .is_some_and(|k| !k.is_empty())
        {
            watcher.clone()
        } else {
            settings.primary_model.clone()
        }
    } else {
        settings.primary_model.clone()
    };

    if let Some(cap) = spec.max_tokens_cap {
        cfg.max_tokens = cfg.max_tokens.min(cap);
        cfg.temperature = cfg.temperature.min(0.25);
    }

    let api_key = secrets.get_for_provider(&cfg.provider);
    (cfg, api_key)
}

fn spawn_call_transcript_inspect(
    state: AppState,
    segment_id: String,
    excerpt: String,
    speaker: String,
    lens: String,
    custom_question: Option<String>,
) -> String {
    let task_slot = state.call_inspect_task.clone();
    let mut slot_guard = task_slot.lock();
    if let Some(prev) = slot_guard.take() {
        prev.abort();
    }
    // Mark any previously streaming call-inspect card as Done so switching tabs mid-stream never leaves a stuck spinner.
    let stale_ids: Vec<String> = state
        .cards
        .read()
        .iter()
        .filter(|c| c.source.starts_with("call-inspect:") && c.status == HudCardStatus::Streaming)
        .map(|c| c.id.clone())
        .collect();
    for cid in stale_ids {
        state.finish_card_if_streaming(&cid, HudCardStatus::Done, None);
    }

    let settings = state.settings.read().clone();
    let spec = resolve_call_inspect_lens(&lens);
    let (model_cfg, api_key) = select_call_inspect_model(&settings, &state.secrets, spec);
    let clean_excerpt = excerpt.trim().to_string();
    let custom_q = custom_question
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let title = format!("Transcript · {} ({})", spec.label, model_cfg.model);
    let subtitle = if let Some(ref q) = custom_q {
        Some(q.clone())
    } else {
        Some(clean_excerpt.chars().take(120).collect())
    };
    let source = format!("call-inspect:{segment_id}:{}", spec.normalized);

    // Upsert synchronously so the UI gets an immediate card_id to bind the pop-up reader to.
    let card = state.upsert_card(HudCard::new(
        title,
        subtitle,
        String::new(),
        source,
        HudCardStatus::Streaming,
    ));
    let card_id = card.id.clone();
    let card_id_for_task = card_id.clone();

    let handle = tauri::async_runtime::spawn(async move {
        let speaker_trimmed = speaker.trim();
        let speaker_label: &str = if speaker_trimmed.eq_ignore_ascii_case("user") {
            "You"
        } else if speaker_trimmed.eq_ignore_ascii_case("system") || speaker_trimmed.is_empty() {
            "Them"
        } else {
            speaker_trimmed
        };

        let mut all_transcripts = state.store.recent_transcripts(80);
        all_transcripts.reverse(); // chronological: oldest -> newest

        let base_segment_id = normalize_base_segment_id(&segment_id);
        let window_slice: Vec<TranscriptSegment> = if let Some(idx) = all_transcripts
            .iter()
            .position(|t| t.id.to_string() == base_segment_id)
        {
            let start = idx.saturating_sub(spec.context_before);
            let end = (idx + spec.context_after).min(all_transcripts.len());
            all_transcripts[start..end].to_vec()
        } else {
            let start = all_transcripts.len().saturating_sub(spec.fallback_recent);
            all_transcripts[start..].to_vec()
        };

        // Fast text-only lenses (e.g. "define") skip screenshot capture & Vision OCR entirely
        // so first-token latency stays ~1s during live dialogue.
        let (snapshot_opt, frame_opt, call_win) = if spec.fast_text_only {
            let cached_win = state.focused_window.read().clone().unwrap_or_default();
            (None, None, cached_win)
        } else {
            // Capture fresh screen context (shared slides, code, docs, diagrams)
            let state_for_cap = state.clone();
            let cap_res =
                tokio::task::spawn_blocking(move || collect_now(&state_for_cap, true)).await;
            let (snap_opt, frm_opt, redacted_win) = match cap_res {
                Ok(Ok((snap, frame, _))) if !snap.redacted => (Some(snap), frame, None),
                Ok(Ok((snap, _, _))) => (None, None, Some(snap.window)),
                _ => (None, None, None),
            };
            let win = if let Some(s) = snap_opt.as_ref() {
                s.window.clone()
            } else if let Some(w) = redacted_win {
                w
            } else {
                let privacy = settings.privacy.clone();
                tokio::task::spawn_blocking(move || {
                    let need_url = !privacy.blocked_url_patterns.is_empty();
                    scrub_window_if_redacted(inspect_focused_window_for_privacy(need_url), &privacy)
                        .0
                })
                .await
                .unwrap_or_default()
            };
            (snap_opt, frm_opt, win)
        };
        state.set_card_metadata(
            &card_id_for_task,
            build_card_context_metadata(
                &call_win,
                None,
                Some(&model_cfg.model),
                Some("call-inspect"),
            ),
        );

        let mut user_text = spec.instruction.to_string();
        user_text.push_str(&format!(
            "\n\n[Focused Transcript Excerpt ({speaker_label})]\n\"{}\"",
            clean_excerpt
        ));
        if let Some(ref q) = custom_q {
            user_text.push_str(&format!("\n\n[My Question About This Excerpt]\n{q}"));
        }

        if !window_slice.is_empty() {
            let lines: Vec<String> = window_slice
                .iter()
                .map(|t| {
                    let who = t.display_speaker();
                    let marker = if t.id.to_string() == base_segment_id {
                        ">>> "
                    } else {
                        "- "
                    };
                    format!("{marker}**{who}:** {}", t.text)
                })
                .collect();
            user_text.push_str("\n\n[Surrounding Call Context (oldest → newest)]\n");
            user_text.push_str(&lines.join("\n"));
        }

        if let Some(snap) = snapshot_opt.as_ref() {
            if !snap.combined_text.trim().is_empty() {
                let truncated: String = snap.combined_text.chars().take(2400).collect();
                user_text.push_str(&format!(
                    "\n\n[Visible Screen ({} — {})]\n{}",
                    snap.window.app_name, snap.window.window_title, truncated
                ));
            }
        }

        let system_prompt = spec.system_prompt.to_string();

        let (image_base64, image_mime) = if let Some(f) = frame_opt {
            tokio::task::spawn_blocking(move || (Some(f.to_base64()), f.mime_type))
                .await
                .unwrap_or_else(|_| (None, "image/jpeg".to_string()))
        } else {
            (None, "image/jpeg".to_string())
        };
        let msg = VisionMessage {
            system_prompt,
            user_text,
            image_base64,
            image_mime,
        };

        let requires_key = matches!(
            model_cfg.provider,
            shared_types::ProviderKind::OpenAi
                | shared_types::ProviderKind::Anthropic
                | shared_types::ProviderKind::Gemini
        );
        if requires_key && api_key.as_deref().map(str::trim).unwrap_or("").is_empty() {
            state.finish_card(
                &card_id_for_task,
                HudCardStatus::Info,
                Some(format!(
                    "No API key configured for **{:?}** (`{}`). Add an API key in **Settings → Models** (or switch to local Ollama) to read transcript deep dives.",
                    model_cfg.provider, model_cfg.model
                )),
            );
            return;
        }

        let state_delta = state.clone();
        let cid_delta = card_id_for_task.clone();
        match stream_completion(
            &model_cfg,
            api_key.as_deref(),
            &msg,
            move |delta| {
                state_delta.append_card_delta(&cid_delta, delta);
            },
        )
        .await
        {
            Ok(_) => state.finish_card(&card_id_for_task, HudCardStatus::Done, None),
            Err(err) => state.finish_card(
                &card_id_for_task,
                HudCardStatus::Error,
                Some(format!("**Deep-Dive Error:** {err}")),
            ),
        }
    });

    *slot_guard = Some(handle);
    card_id
}

fn emit_whisper_download_progress(
    events_tx: &broadcast::Sender<HudEvent>,
    progress: DownloadProgress,
    update_voice_banner: bool,
) {
    let _ = events_tx.send(HudEvent::WhisperDownloadProgress {
        model_id: progress.model_id.clone(),
        downloaded_bytes: progress.downloaded_bytes,
        total_bytes: progress.total_bytes,
        done: progress.done,
        error: None,
    });

    if update_voice_banner {
        let msg = if progress.done {
            "Transcribing with Whisper...".to_string()
        } else if let Some(total) = progress.total_bytes.filter(|&t| t > 0) {
            let pct = ((progress.downloaded_bytes as f64 / total as f64) * 100.0).min(100.0);
            format!(
                "Downloading Whisper {} ({pct:.0}%)...",
                progress.model_id
            )
        } else {
            let mb = progress.downloaded_bytes as f64 / (1024.0 * 1024.0);
            format!(
                "Downloading Whisper {} ({mb:.1} MB)...",
                progress.model_id
            )
        };
        let _ = events_tx.send(HudEvent::VoiceStateChanged {
            state: VoiceState::Transcribing,
            level: 0.0,
            message: Some(msg),
        });
    }
}

// --- Tauri IPC Commands ---

#[tauri::command]
async fn list_whisper_models() -> Vec<WhisperModelInfo> {
    tokio::task::spawn_blocking(perception_list_whisper_models)
        .await
        .unwrap_or_default()
}

#[tauri::command]
async fn list_audio_input_devices() -> Vec<AudioInputDeviceInfo> {
    tokio::task::spawn_blocking(perception_list_input_devices)
        .await
        .unwrap_or_default()
}

#[tauri::command]
async fn download_whisper_model(
    state: State<'_, AppState>,
    model_id: String,
) -> Result<WhisperModelInfo, String> {
    let events_tx = state.events_tx.clone();
    let tx_err = state.events_tx.clone();
    let model_for_err = model_id.clone();

    match perception_download_whisper_model(&model_id, move |p| {
        emit_whisper_download_progress(&events_tx, p, false);
    })
    .await
    {
        Ok(info) => Ok(info),
        Err(err) => {
            let _ = tx_err.send(HudEvent::WhisperDownloadProgress {
                model_id: model_for_err,
                downloaded_bytes: 0,
                total_bytes: None,
                done: true,
                error: Some(err.to_string()),
            });
            Err(err.to_string())
        }
    }
}

#[tauri::command]
async fn delete_whisper_model(model_id: String) -> Result<Vec<WhisperModelInfo>, String> {
    tokio::task::spawn_blocking(move || perception_delete_whisper_model(&model_id))
        .await
        .map_err(|e| format!("worker error: {e}"))?
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn get_bootstrap_state(state: State<'_, AppState>) -> Result<BootstrapState, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        let settings = st.settings.read().clone();
        let sys_audio = DefaultSystemAudioCapturer;
        let mut recent_transcripts = st.store.recent_transcripts(200);
        recent_transcripts.reverse();
        let focused_window_raw = st.focused_window.read().clone().or_else(|| {
            let need_url = !settings.privacy.blocked_url_patterns.is_empty();
            let w = inspect_focused_window_for_privacy(need_url);
            if w.app_name.trim().is_empty() && w.window_title.trim().is_empty() {
                None
            } else {
                Some(w)
            }
        });
        let (focused_window, redaction_reason) = match focused_window_raw {
            Some(w) => {
                let (scrubbed, reason) = scrub_window_if_redacted(w, &settings.privacy);
                (Some(scrubbed), reason)
            }
            None => (None, None),
        };
        BootstrapState {
            mcp_endpoint: format!("http://127.0.0.1:{}/mcp", settings.mcp_port),
            mcp_token_path: st.mcp_token_path.to_string_lossy().into_owned(),
            settings,
            permissions: check_permissions(),
            secret_status: st.secrets.status(),
            cards: st.cards.read().clone(),
            latest_snapshot: st.store.latest_snapshot(),
            focused_window,
            focused_window_redacted: redaction_reason.is_some(),
            focused_window_redaction_reason: redaction_reason,
            recent_transcripts,
            call_active: st.call_mode_active.load(Ordering::Relaxed),
            call_mic_active: st.call_mic_active.load(Ordering::Relaxed),
            call_auto_answer: st.call_auto_answer.load(Ordering::Relaxed),
            system_audio_backend: sys_audio.backend_name().to_string(),
            system_audio_supported: sys_audio.is_supported(),
            dashcam_status: crate::dashcam::current_dashcam_status(&st),
            tool_route: crate::tools::compute_tool_route_state(&st),
            always_on_voice: crate::always_on_voice::compute_always_on_voice_status(&st, None),
        }
    })
    .await
    .map_err(|e| format!("bootstrap worker error: {e}"))
}

/// Cleanly halts any active live dictation or manual PTT session before Record Mode claims the
/// microphone, preserving non-empty typed cards as `Done` and flushing diagnostic traces.
async fn abort_active_mic_dictation_for_call(state: &AppState) {
    state.ptt_toggle_active.store(false, Ordering::Relaxed);
    *state.ptt_pressed_at.lock() = None;
    state.voice_session_gen.fetch_add(1, Ordering::SeqCst);
    abort_ask_keyword_listener(state);
    if let Some(prev) = state.whisper_preload_task.lock().take() {
        prev.abort();
    }
    if let Some(prev) = state.live_dictation.lock().take() {
        prev.stop_flag.store(true, Ordering::Relaxed);
        prev.handle.abort();
        let cid = prev.card_id.lock().clone();
        let typed = prev.typed_text.lock().clone();
        let engine_snap = prev.engine_snapshot.lock().clone();
        let _ = prev
            .trace_recorder
            .lock()
            .flush_to_disk("preempted_by_call_mic", &engine_snap, None, None);
        if typed.trim().is_empty() {
            state.dismiss_card(&cid);
        } else {
            state.finish_card(&cid, HudCardStatus::Done, Some(typed));
        }
    }
    if state.audio.is_recording() {
        let audio = state.audio.clone();
        let _ = tokio::task::spawn_blocking(move || audio.stop_and_take_pcm_16khz()).await;
        let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
            state: VoiceState::Idle,
            level: 0.0,
            message: None,
        });
    }
}

/// Ensures the diarizer backend & saved voiceprints are loaded and the local Whisper model is
/// warmed before streaming system audio.
async fn prepare_system_audio_transcription(state: &AppState, stt_cfg: &shared_types::SttConfig) {
    state.call_interim_abort.store(false, Ordering::SeqCst);
    state.call_echo_dedup.lock().clear();
    let state_for_diarizer = state.clone();
    let _ = tokio::task::spawn_blocking(move || {
        sync_diarizer_backend(&state_for_diarizer);
        let saved = {
            let _io_guard = VOICEPRINT_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            state_for_diarizer.voiceprints.load_all()
        };
        let mut diarizer = state_for_diarizer.call_diarizer.lock();
        // Only reset active session clusters when the transcript store is empty; pausing/resuming
        // Record Mode with existing transcripts must keep active clusters & `spk-N` numbering intact
        // so resumed speech never collides with earlier `spk-1` transcripts or breaks merge/rename.
        if state_for_diarizer.store.recent_transcripts(1).is_empty() {
            diarizer.reset_session();
        }
        diarizer.load_saved_voiceprints(saved);
    })
    .await;
    spawn_speaker_model_ensure(state.clone());
    if stt_cfg.provider == SttProviderKind::LocalWhisper {
        let cfg = stt_cfg.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(err) = prewarm_whisper_model(&cfg) {
                tracing::warn!(%err, "failed to pre-warm Whisper model");
            }
        });
    }
}

async fn drain_call_mic_before_disable(state: &AppState) {
    // Keep `call_mic_active = true` until `drain_vad()` has emitted any in-progress sentence and
    // updated `vad_progress()`, then record the exact drained epoch watermark so queued segments
    // stay routed to the Record transcript even after `call_mic_active` becomes `false`.
    let audio_drain = state.audio.clone();
    let _ = tokio::task::spawn_blocking(move || audio_drain.drain_vad()).await;
    let (post_drain_epoch, _) = state.audio.vad_progress();
    let drained_epoch = post_drain_epoch.saturating_sub(1);
    if drained_epoch > 0 {
        state
            .call_mic_draining_until_epoch
            .fetch_max(drained_epoch, Ordering::SeqCst);
    }
    state.call_mic_active.store(false, Ordering::SeqCst);
    state.audio.set_external_sys_rms(0.0);
}

async fn set_call_mode_unlocked(state: &AppState, enabled: bool) -> Result<bool, String> {
    set_call_mode_unlocked_with_mic_policy(state, enabled, true).await
}

async fn set_call_mode_unlocked_with_mic_policy(
    state: &AppState,
    enabled: bool,
    allow_auto_mic: bool,
) -> Result<bool, String> {
    if !enabled {
        let keep_dashcam_bg = {
            let cfg = &state.settings.read().dashcam;
            cfg.enabled && !cfg.paused && cfg.auto_system_audio
        };
        let was_active = state.call_mode_active.swap(false, Ordering::SeqCst);
        let was_mic = state.call_mic_active.load(Ordering::SeqCst);
        state.cancel_call_inspect_internal();

        if was_mic {
            drain_call_mic_before_disable(state).await;
            let (enable_vad, always_on, vad_threshold) = {
                let s = state.settings.read();
                (
                    s.stt.enable_vad,
                    s.stt.always_on_voice_type,
                    s.stt.vad_threshold,
                )
            };
            let effective_vad = crate::always_on_voice::should_keep_mic_vad_open(
                enable_vad,
                always_on,
                state.always_on_voice_muted.load(Ordering::Relaxed),
                false,
            );
            let audio = state.audio.clone();
            let _ = tokio::task::spawn_blocking(move || {
                audio.configure_vad(effective_vad, vad_threshold)
            })
            .await;
            emit_call_interim(state, TranscriptSpeaker::User, String::new(), None);
        }

        if keep_dashcam_bg && (was_active || state.sys_audio.is_active()) {
            // Keep always-on Dashcam system audio running silently in the background without
            // leaving foreground Record Mode active (no Ask-mode hijacking or privacy bypass).
            state.dashcam_sys_audio_active.store(true, Ordering::SeqCst);
            emit_call_state(state, 0.0, None);
            return Ok(false);
        }

        // Transition session to `Draining(id)` BEFORE stopping capture so the final spoken
        // sentence drained by `sys_audio.stop()` still transcribes cleanly into the transcript.
        let draining_session = state.call_session.lock().begin_drain();
        state.dashcam_sys_audio_active.store(false, Ordering::SeqCst);
        state.call_interim_abort.store(true, Ordering::SeqCst);
        state.audio.set_external_sys_rms(0.0);
        if was_active || state.sys_audio.is_active() || state.sys_audio.status().reconnecting.is_some()
        {
            let sys_audio = state.sys_audio.clone();
            let _ = tokio::task::spawn_blocking(move || sys_audio.stop()).await;
        }
        if let Some(sid) = draining_session {
            let state_drain = state.clone();
            tauri::async_runtime::spawn(async move {
                // Allow consumers a brief beat to dequeue drained PCM segments before polling
                // `call_final_inflight == 0` (bounded at 8s so draining can never hang).
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(8);
                while state_drain.call_final_inflight.load(Ordering::SeqCst) > 0
                    && std::time::Instant::now() < deadline
                {
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                }
                state_drain.call_session.lock().finish_drain(sid);
            });
        }
        state.call_interim_abort.store(false, Ordering::SeqCst);
        emit_call_interim(state, TranscriptSpeaker::System, String::new(), None);
        emit_call_interim(state, TranscriptSpeaker::User, String::new(), None);
        emit_call_state(state, 0.0, None);
        return Ok(false);
    }

    if state.call_mode_active.load(Ordering::SeqCst) {
        return Ok(true);
    }

    let stt_cfg = state.settings.read().stt.clone();
    let will_take_mic = should_abort_mic_on_call_mode_start(allow_auto_mic, stt_cfg.call_mic_default_on);

    if will_take_mic {
        abort_active_mic_dictation_for_call(state).await;
    }

    // Auto-enable the user's mic ("You") BEFORE starting the system audio tap so macOS CoreAudio
    // initializes the physical input device prior to creating a Process Tap aggregate device.
    // If mic access is unavailable, degrade gracefully to system-audio-only without failing Record Mode.
    let mut mic_started = false;
    if will_take_mic {
        let audio = state.audio.clone();
        let vad_threshold = stt_cfg.vad_threshold;
        match tokio::task::spawn_blocking(move || audio.configure_vad(true, vad_threshold)).await {
            Ok(Ok(())) => {
                mic_started = true;
            }
            Ok(Err(err)) => {
                tracing::warn!(%err, "failed to auto-enable You mic on Record Mode start; continuing with system audio");
            }
            Err(err) => {
                tracing::warn!(%err, "call mic worker error on Record Mode start; continuing with system audio");
            }
        }
    }

    // Reuse an already-running background Dashcam system-audio tap seamlessly (zero CoreAudio
    // restart glitch), otherwise start a fresh system audio capture stream.
    let tap_already_running =
        state.dashcam_sys_audio_active.load(Ordering::SeqCst) && state.sys_audio.is_active();
    if !tap_already_running {
        let sys_audio = state.sys_audio.clone();
        let start_res = tokio::task::spawn_blocking(move || sys_audio.start())
            .await
            .map_err(|e| format!("call audio worker error: {e}"))?;
        if let Err(err) = start_res {
            if mic_started {
                let audio = state.audio.clone();
                let effective_vad = crate::always_on_voice::should_keep_mic_vad_open(
                    stt_cfg.enable_vad,
                    stt_cfg.always_on_voice_type,
                    state.always_on_voice_muted.load(Ordering::Relaxed),
                    false,
                );
                let vad_threshold = stt_cfg.vad_threshold;
                let _ = tokio::task::spawn_blocking(move || {
                    audio.configure_vad(effective_vad, vad_threshold)
                })
                .await;
            }
            let msg = format!("Call audio failed: {err}");
            emit_call_state(state, 0.0, Some(msg.clone()));
            return Err(msg);
        }
        prepare_system_audio_transcription(state, &stt_cfg).await;
        state.call_session.lock().begin_session();
    } else if !state.call_session.lock().is_active() {
        state.call_session.lock().begin_session();
    }

    state.call_mode_active.store(true, Ordering::SeqCst);
    state.call_mic_active.store(mic_started, Ordering::SeqCst);
    state.call_words_since_ai.store(0, Ordering::Relaxed);
    emit_call_state(
        state,
        0.0,
        Some(if mic_started {
            "Listening to call audio + your mic (You)".to_string()
        } else {
            format!(
                "Listening to call audio ({})",
                perception::DefaultSystemAudioCapturer.backend_name()
            )
        }),
    );
    Ok(true)
}

async fn persist_last_hud_mode_unlocked(state: &AppState, mode: &str) {
    let to_save = {
        let mut guard = state.settings.write();
        if guard.last_hud_mode.as_deref() == Some(mode) {
            return;
        }
        guard.last_hud_mode = Some(mode.to_string());
        guard.clone()
    };
    if let Ok(Err(err)) = tokio::task::spawn_blocking(move || save_settings(&to_save)).await {
        tracing::warn!(%err, mode, "failed to persist last HUD mode");
    }
}

/// Starts background Dashcam system-audio capture WITHOUT flipping foreground `call_mode_active`
/// or touching the microphone, so Ask Mode, Privacy Guard, and `call_mic_default_on` remain
/// completely unaffected while Dashcam buffers system speech in the background.
pub(crate) async fn ensure_dashcam_system_audio(state: &AppState) -> Result<bool, String> {
    let cfg = state.settings.read().dashcam.clone();
    if !cfg.enabled || cfg.paused || !cfg.auto_system_audio {
        return Ok(false);
    }
    if !perception::DefaultSystemAudioCapturer.is_supported() {
        return Ok(false);
    }
    if state.call_mode_active.load(Ordering::SeqCst)
        || (state.dashcam_sys_audio_active.load(Ordering::SeqCst) && state.sys_audio.is_active())
    {
        state.dashcam_sys_audio_active.store(true, Ordering::SeqCst);
        return Ok(true);
    }
    let _mode_guard = state.mode_lock.lock().await;
    if state.call_mode_active.load(Ordering::SeqCst)
        || (state.dashcam_sys_audio_active.load(Ordering::SeqCst) && state.sys_audio.is_active())
    {
        state.dashcam_sys_audio_active.store(true, Ordering::SeqCst);
        return Ok(true);
    }
    let stt_cfg = state.settings.read().stt.clone();
    let sys_audio = state.sys_audio.clone();
    let start_res = tokio::task::spawn_blocking(move || sys_audio.start())
        .await
        .map_err(|e| format!("dashcam audio worker error: {e}"))?;
    if let Err(err) = start_res {
        return Err(format!("Dashcam system audio failed: {err}"));
    }
    prepare_system_audio_transcription(state, &stt_cfg).await;
    state.call_session.lock().begin_session();
    state.dashcam_sys_audio_active.store(true, Ordering::SeqCst);
    let _ = crate::dashcam::emit_dashcam_status(state);
    Ok(true)
}

/// Stops background Dashcam system-audio capture when Dashcam is paused, disabled, or
/// `auto_system_audio` is turned off (leaves explicit foreground Record Mode untouched unless
/// the caller explicitly stopped it first).
pub(crate) async fn stop_dashcam_background_audio_internal(state: &AppState) {
    let _mode_guard = state.mode_lock.lock().await;
    let was_bg = state.dashcam_sys_audio_active.swap(false, Ordering::SeqCst);
    if state.call_mode_active.load(Ordering::SeqCst) {
        return;
    }
    if !was_bg && !state.sys_audio.is_active() && state.sys_audio.status().reconnecting.is_none() {
        return;
    }
    let draining_session = state.call_session.lock().begin_drain();
    state.call_interim_abort.store(true, Ordering::SeqCst);
    state.audio.set_external_sys_rms(0.0);
    let sys_audio = state.sys_audio.clone();
    let _ = tokio::task::spawn_blocking(move || sys_audio.stop()).await;
    if let Some(sid) = draining_session {
        let state_drain = state.clone();
        tauri::async_runtime::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(8);
            while state_drain.call_final_inflight.load(Ordering::SeqCst) > 0
                && std::time::Instant::now() < deadline
            {
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
            state_drain.call_session.lock().finish_drain(sid);
        });
    }
    state.call_interim_abort.store(false, Ordering::SeqCst);
    emit_call_interim(state, TranscriptSpeaker::System, String::new(), None);
    let _ = crate::dashcam::emit_dashcam_status(state);
}

/// Starts, stops, or restarts the embedded local MCP + WebSocket server whenever `mcp_enabled`,
/// `mcp_port`, or `dashcam.clips_dir` changes at runtime.
pub(crate) fn sync_local_mcp_server(state: &AppState) {
    let (mcp_enabled, mcp_port, clips_dir) = {
        let s = state.settings.read();
        (s.mcp_enabled, s.mcp_port, s.dashcam.clips_dir.clone())
    };
    *state.mcp_clips_dir.write() = clips_dir;

    let mut slot = state.mcp_server_task.lock();
    if !mcp_enabled {
        if let Some((_, handle)) = slot.take() {
            handle.abort();
        }
        return;
    }
    if let Some((running_port, handle)) = slot.as_ref() {
        if *running_port == mcp_port && !handle.inner().is_finished() {
            return;
        }
    }
    if let Some((_, prev_handle)) = slot.take() {
        prev_handle.abort();
    }

    let st_for_cap = state.clone();
    let capture_cb = Arc::new(move || {
        let (snap, frame, _) = collect_now(&st_for_cap, true)?;
        Ok((snap, frame))
    });
    let bus_state = BusServerState::new(
        state.mcp_token.clone(),
        state.store.clone(),
        state.cards.clone(),
        state.events_tx.clone(),
        Some(capture_cb),
    )
    .with_clips_dir(state.mcp_clips_dir.clone())
    .with_tool_runtime(
        state.tool_registry.clone(),
        state.tool_tokens.clone(),
        state.transcription_leases.clone(),
        crate::tools::extensibility::build_tool_bus_bridge(state),
    );
    let handle = tauri::async_runtime::spawn(async move {
        if let Err(err) = start_local_server(mcp_port, bus_state).await {
            tracing::error!(%err, mcp_port, "failed to start local MCP/WS server");
        }
    });
    *slot = Some((mcp_port, handle));
}

pub(crate) async fn set_call_mode_internal(state: &AppState, enabled: bool) -> Result<bool, String> {
    let _mode_guard = state.mode_lock.lock().await;
    let active = set_call_mode_unlocked(state, enabled).await?;
    let next_mode = if active {
        "call"
    } else if state.settings.read().active_target.kind == AgentTargetKind::FocusedAppPaste {
        "input"
    } else {
        "ask"
    };
    persist_last_hud_mode_unlocked(state, next_mode).await;
    let _ = crate::dashcam::emit_dashcam_status(state);
    Ok(active)
}

#[tauri::command]
async fn set_call_mode(state: State<'_, AppState>, enabled: bool) -> Result<bool, String> {
    set_call_mode_internal(state.inner(), enabled).await
}

async fn switch_hud_mode_internal(state: &AppState, mode: &str) -> Result<AppSettings, String> {
    let _mode_guard = state.mode_lock.lock().await;
    match mode {
        "call" => {
            if !state.call_mode_active.load(Ordering::SeqCst) {
                set_call_mode_unlocked(state, true).await?;
            }
            persist_last_hud_mode_unlocked(state, "call").await;
            let settings = state.settings.read().clone();
            let _ = state.events_tx.send(HudEvent::ModeSwitched {
                mode: "call".to_string(),
                settings: Box::new(settings.clone()),
            });
            Ok(settings)
        }
        "input" | "ask" => {
            if state.call_mode_active.load(Ordering::SeqCst) {
                let _ = set_call_mode_unlocked(state, false).await;
            }
            let next_kind = if mode == "input" {
                AgentTargetKind::FocusedAppPaste
            } else {
                AgentTargetKind::DirectVlm
            };
            let (prev_kind, prev_mode, to_save) = {
                let mut guard = state.settings.write();
                let prev = guard.active_target.kind.clone();
                let prev_m = guard.last_hud_mode.clone();
                guard.active_target.kind = next_kind.clone();
                guard.last_hud_mode = Some(mode.to_string());
                (prev, prev_m, guard.clone())
            };
            if let Err(err) = tokio::task::spawn_blocking(move || save_settings(&to_save))
                .await
                .map_err(|e| format!("settings worker error: {e}"))?
                .map_err(|e| e.to_string())
            {
                let mut guard = state.settings.write();
                if guard.active_target.kind == next_kind {
                    guard.active_target.kind = prev_kind;
                    guard.last_hud_mode = prev_mode;
                }
                return Err(err);
            }
            let updated = state.settings.read().clone();
            tracing::info!(mode, active_target = ?updated.active_target.kind, "switched HUD mode");
            let _ = state.events_tx.send(HudEvent::ModeSwitched {
                mode: mode.to_string(),
                settings: Box::new(updated.clone()),
            });
            Ok(updated)
        }
        other => Err(format!("unknown HUD mode: {other}")),
    }
}

#[tauri::command]
async fn toggle_call_mic(state: State<'_, AppState>) -> Result<bool, String> {
    toggle_call_mic_internal(state.inner()).await
}

async fn toggle_call_mic_internal(state: &AppState) -> Result<bool, String> {
    let _mode_guard = state.mode_lock.lock().await;
    if !state.call_mode_active.load(Ordering::SeqCst) {
        // Composable Mic tool: automatically spin up the transcript session (without forcing mic yet)
        // so clicking Mic works anytime without needing to switch into a legacy mode first.
        let _ = set_call_mode_unlocked_with_mic_policy(state, true, false).await;
    }
    let next = !state.call_mic_active.load(Ordering::SeqCst);
    if next {
        abort_active_mic_dictation_for_call(state).await;
    }
    let (vad_threshold, enable_global_vad, always_on_voice) = {
        let s = state.settings.read();
        (
            s.stt.vad_threshold,
            s.stt.enable_vad,
            s.stt.always_on_voice_type,
        )
    };
    let effective_vad = crate::always_on_voice::should_keep_mic_vad_open(
        enable_global_vad,
        always_on_voice,
        state.always_on_voice_muted.load(Ordering::Relaxed),
        next,
    );
    if !next {
        // Flush any in-progress spoken sentence before muting `You` mic, keeping its drained
        // epoch watermarked so `spawn_vad_consumer` never leaks it into Input/Ask mode.
        drain_call_mic_before_disable(state).await;
    }
    let audio = state.audio.clone();
    tokio::task::spawn_blocking(move || audio.configure_vad(effective_vad, vad_threshold))
        .await
        .map_err(|e| format!("audio worker error: {e}"))?
        .map_err(|e| e.to_string())?;
    state.call_mic_active.store(next, Ordering::SeqCst);
    // Persist the user's mic preference so future Record Mode sessions remember it.
    let to_save = {
        let mut s = state.settings.write();
        s.stt.call_mic_default_on = next;
        s.clone()
    };
    let _ = state
        .events_tx
        .send(HudEvent::SettingsUpdated(Box::new(to_save)));
    spawn_save_settings(state.settings.clone());
    if !next {
        emit_call_interim(state, TranscriptSpeaker::User, String::new(), None);
    }
    emit_call_state(
        state,
        state.sys_audio.current_level(),
        Some(if next {
            "Also transcribing your mic (You)".to_string()
        } else {
            "Listening to call audio only (Them)".to_string()
        }),
    );
    Ok(next)
}

#[tauri::command]
fn set_call_auto_answer(state: State<'_, AppState>, enabled: bool) -> bool {
    state.call_auto_answer.store(enabled, Ordering::Relaxed);
    emit_call_state(&state, state.sys_audio.current_level(), None);
    enabled
}

#[tauri::command]
fn ask_call_copilot(
    state: State<'_, AppState>,
    mode: String,
    flagged_excerpts: Option<Vec<String>>,
) {
    state.call_words_since_ai.store(0, Ordering::Relaxed);
    *state.last_call_ai_at.lock() = Some(Utc::now());
    spawn_call_copilot_assist(
        state.inner().clone(),
        mode,
        flagged_excerpts.unwrap_or_default(),
    );
}

#[tauri::command]
fn inspect_call_transcript(
    state: State<'_, AppState>,
    segment_id: String,
    excerpt: String,
    speaker: String,
    lens: String,
    custom_question: Option<String>,
) -> String {
    spawn_call_transcript_inspect(
        state.inner().clone(),
        segment_id,
        excerpt,
        speaker,
        lens,
        custom_question,
    )
}

#[tauri::command]
fn cancel_call_inspect(state: State<'_, AppState>) {
    state.cancel_call_inspect_internal();
}

use hud_devtools::transcript_export::{
    context_from_snapshot, saved_transcripts_dir, validate_saved_transcript_filename,
    write_saved_transcript_to_dir, SaveTranscriptContextInput, SaveTranscriptFlagInput,
    SaveTranscriptSectionInput, SavedTranscriptSummary,
};
#[cfg(test)]
use hud_devtools::transcript_export::sanitize_transcript_slug;

#[tauri::command]
async fn capture_recording_context_snapshot(
    state: State<'_, AppState>,
) -> Result<Option<SaveTranscriptContextInput>, String> {
    let st = state.inner().clone();
    let captured = tokio::task::spawn_blocking(move || collect_now(&st, true))
        .await
        .map_err(|e| format!("context snapshot worker error: {e}"))?;
    match captured {
        Ok((snapshot, _, _)) => Ok(context_from_snapshot(&snapshot)),
        Err(err) => {
            tracing::debug!(%err, "live recording context capture failed; trying latest cached snapshot");
            Ok(state
                .store
                .latest_snapshot()
                .as_ref()
                .and_then(context_from_snapshot))
        }
    }
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn save_call_transcript(
    state: State<'_, AppState>,
    title: Option<String>,
    context: Option<String>,
    sections: Vec<SaveTranscriptSectionInput>,
    flagged_excerpts: Option<Vec<SaveTranscriptFlagInput>>,
    page_contexts: Option<Vec<SaveTranscriptContextInput>>,
    include_page_context: Option<bool>,
    duration_secs: Option<u64>,
    existing_file_name: Option<String>,
) -> Result<SavedTranscriptSummary, String> {
    let resolved_sections = if !sections.is_empty() {
        sections
    } else {
        let mut recent = state.store.recent_transcripts(400);
        recent.reverse();
        recent
            .into_iter()
            .filter(|seg| !seg.text.trim().is_empty())
            .map(|seg| SaveTranscriptSectionInput {
                speaker_label: seg.speaker_label.unwrap_or_else(|| match seg.speaker {
                    TranscriptSpeaker::System => "Them".to_string(),
                    TranscriptSpeaker::User => "You".to_string(),
                }),
                timestamp: Some(seg.timestamp.to_rfc3339()),
                text: seg.text,
            })
            .collect()
    };

    let want_page_context = include_page_context.unwrap_or(true);
    let mut resolved_contexts = page_contexts.unwrap_or_default();
    if want_page_context && resolved_contexts.is_empty() {
        let st = state.inner().clone();
        let fresh = tokio::task::spawn_blocking(move || collect_now(&st, true))
            .await
            .ok()
            .and_then(|res| res.ok())
            .and_then(|(snap, _, _)| context_from_snapshot(&snap));
        if let Some(ctx) = fresh.or_else(|| {
            state
                .store
                .latest_snapshot()
                .as_ref()
                .and_then(context_from_snapshot)
        }) {
            resolved_contexts.push(ctx);
        }
    }

    let resolved_context = context
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty())
        .or_else(|| {
            let win = state.focused_window.read().clone()?;
            let app = win.app_name.trim();
            let wt = win.window_title.trim();
            match (app.is_empty(), wt.is_empty()) {
                (false, false) => Some(format!("{app} — {wt}")),
                (false, true) => Some(app.to_string()),
                (true, false) => Some(wt.to_string()),
                (true, true) => None,
            }
        });

    let dir = saved_transcripts_dir();
    let flags = flagged_excerpts.unwrap_or_default();
    let summary = tokio::task::spawn_blocking(move || {
        write_saved_transcript_to_dir(
            &dir,
            title.as_deref(),
            resolved_context.as_deref(),
            &resolved_sections,
            &flags,
            &resolved_contexts,
            duration_secs,
            existing_file_name.as_deref(),
            chrono::Local::now(),
        )
    })
    .await
    .map_err(|e| format!("save transcript worker error: {e}"))??;
    tracing::info!(
        file = %summary.file_name,
        sections = summary.section_count,
        flags = summary.flag_count,
        page_contexts = summary.page_context_count,
        "saved recording transcript"
    );
    Ok(summary)
}

fn open_or_reveal_path_blocking(target: &std::path::Path, reveal_in_folder: bool) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let status = if reveal_in_folder && !target.is_dir() {
            std::process::Command::new("open")
                .arg("-R")
                .arg(target)
                .status()
        } else {
            std::process::Command::new("open").arg(target).status()
        };
        match status {
            Ok(s) if s.success() => Ok(()),
            Ok(s) => Err(format!("open command exited with {s}")),
            Err(e) => Err(format!("failed to open path: {e}")),
        }
    }
    #[cfg(target_os = "windows")]
    {
        // `explorer.exe` routinely returns exit code 1 even on success; spawn detached cleanly.
        let spawn_res = if reveal_in_folder && !target.is_dir() {
            std::process::Command::new("explorer")
                .arg(format!("/select,{}", target.display()))
                .spawn()
        } else {
            std::process::Command::new("explorer").arg(target).spawn()
        };
        spawn_res
            .map(|_| ())
            .map_err(|e| format!("failed to launch explorer: {e}"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let open_target = if reveal_in_folder && !target.is_dir() {
            target.parent().unwrap_or(target)
        } else {
            target
        };
        let status = std::process::Command::new("xdg-open")
            .arg(open_target)
            .status();
        match status {
            Ok(s) if s.success() => Ok(()),
            Ok(s) => Err(format!("xdg-open exited with {s}")),
            Err(e) => Err(format!("failed to open path: {e}")),
        }
    }
}

#[tauri::command]
async fn open_saved_transcript(
    file_name: Option<String>,
    reveal: Option<bool>,
) -> Result<(), String> {
    let reveal_in_folder = reveal.unwrap_or(false);
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let dir = saved_transcripts_dir();
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create transcripts folder: {e}"))?;

        let target = if let Some(name) = file_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let valid = validate_saved_transcript_filename(name)?;
            let candidate = dir.join(valid);
            if candidate.exists() {
                candidate
            } else {
                dir.clone()
            }
        } else {
            dir.clone()
        };
        open_or_reveal_path_blocking(&target, reveal_in_folder && target != dir)
    })
    .await
    .map_err(|e| format!("open transcript worker error: {e}"))?
}

#[tauri::command]
async fn pick_local_path(
    kind: String,
    prompt: Option<String>,
) -> Result<Option<String>, String> {
    let pick_dir = kind.eq_ignore_ascii_case("directory") || kind.eq_ignore_ascii_case("folder");
    let prompt_text = prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(if pick_dir {
            "Choose folder"
        } else {
            "Choose file"
        })
        .to_string();

    tokio::task::spawn_blocking(move || -> Result<Option<String>, String> {
        #[cfg(target_os = "macos")]
        {
            let script = if pick_dir {
                "on run argv\nreturn POSIX path of (choose folder with prompt (item 1 of argv))\nend run"
            } else {
                "on run argv\nreturn POSIX path of (choose file with prompt (item 1 of argv))\nend run"
            };
            let output = std::process::Command::new("osascript")
                .arg("-e")
                .arg(script)
                .arg("--")
                .arg(&prompt_text)
                .output()
                .map_err(|e| format!("failed to launch native picker: {e}"))?;
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                // User cancelled (-128) is not an error.
                if stderr.contains("-128") || stderr.to_lowercase().contains("cancel") {
                    return Ok(None);
                }
                return Err(format!("picker failed: {}", stderr.trim()));
            }
            let chosen = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if chosen.is_empty() {
                Ok(None)
            } else {
                let trimmed = chosen.trim_end_matches('/').to_string();
                Ok(Some(if trimmed.is_empty() { chosen } else { trimmed }))
            }
        }
        #[cfg(target_os = "windows")]
        {
            let ps = if pick_dir {
                "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.FolderBrowserDialog; if ($d.ShowDialog() -eq 'OK') { Write-Output $d.SelectedPath }"
            } else {
                "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; if ($d.ShowDialog() -eq 'OK') { Write-Output $d.FileName }"
            };
            let output = std::process::Command::new("powershell")
                .args(["-NoProfile", "-Command", ps])
                .output()
                .map_err(|e| format!("failed to launch native picker: {e}"))?;
            let chosen = String::from_utf8_lossy(&output.stdout).trim().to_string();
            Ok(if chosen.is_empty() { None } else { Some(chosen) })
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            let mut cmd = std::process::Command::new("zenity");
            cmd.arg("--file-selection").arg("--title").arg(&prompt_text);
            if pick_dir {
                cmd.arg("--directory");
            }
            let output = cmd
                .output()
                .map_err(|e| format!("failed to launch file picker: {e}"))?;
            if !output.status.success() {
                return Ok(None);
            }
            let chosen = String::from_utf8_lossy(&output.stdout).trim().to_string();
            Ok(if chosen.is_empty() { None } else { Some(chosen) })
        }
    })
    .await
    .map_err(|e| format!("picker worker error: {e}"))?
}

#[tauri::command]
async fn reveal_local_path(path: String) -> Result<(), String> {
    let trimmed = path.trim().to_string();
    if trimmed.is_empty() {
        return Err("path is empty".into());
    }
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let expanded = if let Some(rest) = trimmed.strip_prefix("~/") {
            dirs::home_dir()
                .map(|h| h.join(rest))
                .unwrap_or_else(|| PathBuf::from(&trimmed))
        } else {
            PathBuf::from(&trimmed)
        };
        let target = if expanded.exists() {
            expanded
        } else if let Some(parent) = expanded.parent().filter(|p| p.exists()) {
            parent.to_path_buf()
        } else {
            return Err(format!("path does not exist: {}", expanded.display()));
        };
        open_or_reveal_path_blocking(&target, true)
    })
    .await
    .map_err(|e| format!("reveal path worker error: {e}"))?
}

#[tauri::command]
fn clear_transcripts(state: State<'_, AppState>) {
    state.cancel_call_inspect_internal();
    state.store.clear_transcripts();
    state.call_echo_dedup.lock().clear();
    state.call_diarizer.lock().reset_session();
    state.call_words_since_ai.store(0, Ordering::Relaxed);
    *state.last_call_ai_at.lock() = None;
    let inspect_ids: Vec<String> = state
        .cards
        .read()
        .iter()
        .filter(|c| c.source.starts_with("call-inspect:"))
        .map(|c| c.id.clone())
        .collect();
    for id in inspect_ids {
        state.dismiss_card(&id);
    }
    emit_call_interim(&state, TranscriptSpeaker::System, String::new(), None);
    emit_call_interim(&state, TranscriptSpeaker::User, String::new(), None);
}

#[tauri::command]
fn rename_call_speaker(
    state: State<'_, AppState>,
    speaker_id: String,
    label: String,
) -> Result<String, String> {
    let clean = label.trim().to_string();
    if clean.is_empty() {
        return Err("Speaker name cannot be empty".to_string());
    }
    let clean: String = clean.chars().take(40).collect();
    let saved_vp = {
        let mut diarizer = state.call_diarizer.lock();
        let vp = diarizer.rename_speaker(&speaker_id, &clean);
        state.store.rename_transcript_speaker(&speaker_id, &clean);
        let _ = state.events_tx.send(HudEvent::SpeakerRenamed {
            speaker_id,
            label: clean.clone(),
        });
        vp
    };
    if let Some(vp) = saved_vp {
        let profile_id = vp.id.clone();
        spawn_upsert_voiceprint(
            state.call_diarizer.clone(),
            state.voiceprints.clone(),
            profile_id,
            vp,
        );
    }
    Ok(clean)
}

#[tauri::command]
fn merge_call_speakers(
    state: State<'_, AppState>,
    source_id: String,
    target_id: String,
) -> Result<String, String> {
    if source_id == target_id {
        return Err("Cannot merge a speaker into itself".to_string());
    }
    let (target_label, updated_vp) = {
        let mut diarizer = state.call_diarizer.lock();
        let Some((label, vp)) = diarizer.merge_speakers(&source_id, &target_id) else {
            return Err("Could not find both speakers to merge".to_string());
        };
        let color = diarizer
            .clusters()
            .iter()
            .find(|c| c.id == target_id)
            .map(|c| c.color_idx);
        state
            .store
            .merge_transcript_speakers(&source_id, &target_id, &label, color);
        let _ = state.events_tx.send(HudEvent::SpeakersMerged {
            source_id,
            target_id,
            target_label: label.clone(),
            target_color: color,
        });
        (label, vp)
    };
    if let Some(vp) = updated_vp {
        let profile_id = vp.id.clone();
        spawn_upsert_voiceprint(
            state.call_diarizer.clone(),
            state.voiceprints.clone(),
            profile_id,
            vp,
        );
    }
    Ok(target_label)
}

#[tauri::command]
async fn update_settings(
    app: AppHandle,
    state: State<'_, AppState>,
    mut settings: AppSettings,
) -> Result<AppSettings, String> {
    let call_active_now = state.call_mode_active.load(Ordering::Relaxed);
    settings.last_hud_mode = Some(if call_active_now {
        "call".to_string()
    } else if settings.active_target.kind == AgentTargetKind::DirectVlm {
        "ask".to_string()
    } else {
        "input".to_string()
    });
    let settings_lock = state.settings.clone();
    let (prev, settings) = tokio::task::spawn_blocking(move || -> Result<(AppSettings, AppSettings)> {
        let _io_guard = SETTINGS_IO_LOCK.get_or_init(|| Mutex::new(())).lock();
        let prev = settings_lock.read().clone();
        if settings.stt.data_collection.speaker_id.trim().is_empty() {
            settings.stt.data_collection.speaker_id = if prev
                .stt
                .data_collection
                .speaker_id
                .trim()
                .is_empty()
            {
                uuid::Uuid::new_v4().to_string()
            } else {
                prev.stt.data_collection.speaker_id.clone()
            };
        }
        *settings_lock.write() = settings.clone();
        if let Err(err) = save_settings_unlocked(&settings) {
            *settings_lock.write() = prev;
            return Err(err);
        }
        Ok((prev, settings))
    })
    .await
    .map_err(|e| format!("settings worker error: {e}"))?
    .map_err(|e| e.to_string())?;

    if prev.stt.input_device != settings.stt.input_device {
        let _ = state
            .audio
            .set_input_device(settings.stt.input_device.clone());
    }

    let vad_changed = prev.stt.enable_vad != settings.stt.enable_vad
        || prev.stt.always_on_voice_type != settings.stt.always_on_voice_type
        || (prev.stt.vad_threshold - settings.stt.vad_threshold).abs() > 1e-6;
    if vad_changed {
        // Re-unmute automatically when the user explicitly toggles Always-On back ON in Settings.
        if !prev.stt.always_on_voice_type && settings.stt.always_on_voice_type {
            state.always_on_voice_muted.store(false, Ordering::SeqCst);
        }
        let _mode_guard = state.mode_lock.lock().await;
        let effective_vad = crate::always_on_voice::should_keep_mic_vad_open(
            settings.stt.enable_vad,
            settings.stt.always_on_voice_type,
            state.always_on_voice_muted.load(Ordering::Relaxed),
            state.call_mic_active.load(Ordering::Relaxed),
        );
        let audio = state.audio.clone();
        let threshold = settings.stt.vad_threshold;
        tokio::task::spawn_blocking(move || audio.configure_vad(effective_vad, threshold))
            .await
            .map_err(|e| format!("audio worker error: {e}"))?
            .map_err(|e| e.to_string())?;
    }
    if prev.stt.always_on_voice_type != settings.stt.always_on_voice_type
        || prev.stt.always_on_voice_scope != settings.stt.always_on_voice_scope
        || prev.stt.provider != settings.stt.provider
    {
        crate::always_on_voice::emit_always_on_voice_status(state.inner());
    }

    let prev_dev_rec = effective_dev_recorder_enabled(&prev.dev_recorder);
    let next_dev_rec = effective_dev_recorder_enabled(&settings.dev_recorder);
    if prev_dev_rec != next_dev_rec {
        let _mode_guard = state.mode_lock.lock().await;
        let audio = state.audio.clone();
        tokio::task::spawn_blocking(move || audio.configure_dev_ring(next_dev_rec))
            .await
            .map_err(|e| format!("audio worker error: {e}"))?
            .map_err(|e| e.to_string())?;
    }

    if prev.hotkeys != settings.hotkeys {
        let _ = app.global_shortcut().unregister_all();
        *state.armed_ask_send_shortcut.lock() = None;
        *state.armed_cancel_auto_send_shortcut.lock() = None;
        register_all_hotkeys(&app, state.inner().clone());
        if is_voice_send_shortcut_needed(state.inner()) {
            set_ask_send_hotkey_armed(state.inner(), true);
        }
    }

    if let Some(win) = app.get_webview_window("main") {
        apply_window_platform_flags(&app, &win, &settings);
    }
    if prev.anchor_pill != settings.anchor_pill
        || prev.exclude_from_capture != settings.exclude_from_capture
    {
        crate::anchor_pill::sync_after_settings_change(state.inner(), &app);
    }

    if prev.mcp_enabled != settings.mcp_enabled
        || prev.mcp_port != settings.mcp_port
        || prev.dashcam.clips_dir != settings.dashcam.clips_dir
    {
        sync_local_mcp_server(state.inner());
    }

    if prev.watching_enabled != settings.watching_enabled
        || prev.watch_interval_ms != settings.watch_interval_ms
        || prev.dashcam != settings.dashcam
    {
        state.watcher_notify.notify_one();
    }
    if prev.dashcam != settings.dashcam {
        if !settings.dashcam.enabled || settings.dashcam.paused || !settings.dashcam.auto_system_audio {
            if (!settings.dashcam.enabled || settings.dashcam.paused)
                && state.call_mode_active.load(Ordering::SeqCst)
                && state.store.active_pinned_session().is_none()
            {
                let _ = set_call_mode_internal(state.inner(), false).await;
            }
            stop_dashcam_background_audio_internal(state.inner()).await;
        } else {
            let _ = ensure_dashcam_system_audio(state.inner()).await;
        }
        let _ = crate::dashcam::emit_dashcam_status(state.inner());
    }

    let _ = state.events_tx.send(HudEvent::WatcherStateChanged {
        watching: settings.watching_enabled,
        click_through: settings.click_through,
        paused_for_privacy: false,
    });
    let _ = state
        .events_tx
        .send(HudEvent::SettingsUpdated(Box::new(settings.clone())));

    let stt_model_changed = prev.stt.provider != settings.stt.provider
        || prev.stt.model != settings.stt.model
        || prev.stt.streaming_model != settings.stt.streaming_model
        || prev.stt.whisper_model_path != settings.stt.whisper_model_path
        || prev.stt.language != settings.stt.language;
    if stt_model_changed {
        spawn_whisper_preload(state.inner().clone(), false);
    }

    Ok(settings)
}

#[tauri::command]
async fn set_secret_key(
    state: State<'_, AppState>,
    provider: String,
    key: String,
) -> Result<SecretKeyStatus, String> {
    let secrets = state.secrets.clone();
    tokio::task::spawn_blocking(move || {
        secrets.set_key(&provider, &key)?;
        Ok::<_, anyhow::Error>(secrets.status())
    })
    .await
    .map_err(|e| format!("secret worker error: {e}"))?
    .map_err(|e| e.to_string())
}

#[tauri::command]
fn get_permissions() -> PermissionStatus {
    check_permissions()
}

#[tauri::command]
fn request_os_permission(kind: String) -> PermissionStatus {
    request_permission(&kind)
}

fn shutdown_cleanup(state: &AppState) {
    if let Some(sid) = state.call_session.lock().begin_drain() {
        state.call_session.lock().finish_drain(sid);
    }
    state.call_mode_active.store(false, Ordering::SeqCst);
    state.dashcam_sys_audio_active.store(false, Ordering::SeqCst);
    state.tool_sys_audio_lease_active.store(false, Ordering::SeqCst);
    state.tool_supervisor.stop_all(state);
    state.call_mic_active.store(false, Ordering::SeqCst);
    state.call_mic_draining_until_epoch.store(0, Ordering::SeqCst);
    state.call_interim_abort.store(true, Ordering::SeqCst);
    state.audio.set_external_sys_rms(0.0);
    if let Some((_, handle)) = state.mcp_server_task.lock().take() {
        handle.abort();
    }
    if let Some(prev) = state.whisper_preload_task.lock().take() {
        prev.abort();
    }
    abort_ask_keyword_listener(state);
    set_ask_send_hotkey_armed(state, false);
    if let Some(prev) = state.live_dictation.lock().take() {
        prev.stop_flag.store(true, Ordering::Relaxed);
        prev.handle.abort();
    }
    crate::anchor_pill::cancel_inflight_ambient_llm(state);
    if state.sys_audio.is_active() {
        state.sys_audio.stop();
    }
    let _ = crate::voice_flag::cancel_active_voice_flag(state);
    if state.audio.is_recording() {
        let _ = state.audio.stop_and_take_pcm_16khz();
    }
    let _ = state.audio.configure_vad(false, 0.025);
    let _ = state.audio.configure_dev_ring(false);
    {
        let mut rt = state.anchor_pill.lock();
        if let Some(h) = rt.dwell_task.take() {
            h.abort();
        }
        if let Some(h) = rt.ask_task.take() {
            h.abort();
        }
        if let Some(h) = rt.preload_task.take() {
            h.abort();
        }
        if let Some(flag) = rt.active_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
    }
    embedded_llm::clear_embedded_llm_cache();
    clear_whisper_cache();
}

#[tauri::command]
fn restart_app(app: AppHandle, state: State<'_, AppState>) {
    shutdown_cleanup(state.inner());
    app.restart();
}

#[tauri::command]
fn get_voice_dataset_stats(state: State<'_, AppState>) -> VoiceDatasetStats {
    state.voice_dataset.stats()
}

#[tauri::command]
async fn open_voice_dataset_folder(state: State<'_, AppState>) -> Result<(), String> {
    let dir = state.voice_dataset.root_dir().to_path_buf();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        std::fs::create_dir_all(&dir).map_err(|e| format!("failed to create dataset dir: {e}"))?;
        open_or_reveal_path_blocking(&dir, false)
    })
    .await
    .map_err(|e| format!("open dataset worker error: {e}"))?
}

#[tauri::command]
async fn clear_voice_dataset(state: State<'_, AppState>) -> Result<VoiceDatasetStats, String> {
    let ds = state.voice_dataset.clone();
    tokio::task::spawn_blocking(move || {
        ds.clear_dataset()?;
        Ok::<VoiceDatasetStats, anyhow::Error>(ds.stats())
    })
    .await
    .map_err(|e| format!("dataset worker error: {e}"))?
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn clear_learned_vocabulary(state: State<'_, AppState>) -> Result<VoiceDatasetStats, String> {
    let ds = state.voice_dataset.clone();
    tokio::task::spawn_blocking(move || {
        ds.clear_learned_profile()?;
        Ok::<VoiceDatasetStats, anyhow::Error>(ds.stats())
    })
    .await
    .map_err(|e| format!("dataset worker error: {e}"))?
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn submit_voice_correction(
    state: State<'_, AppState>,
    card_id: String,
    clip_id: Option<String>,
    raw_text: String,
    corrected_text: String,
) -> Result<VoiceDatasetStats, String> {
    let cleaned = corrected_text.trim().to_string();
    if cleaned.is_empty() {
        return Err("Corrected transcript cannot be empty".to_string());
    }
    let new_terms = extract_correction_new_terms(&raw_text, &cleaned);
    let ds = state.voice_dataset.clone();
    let raw_clone = raw_text.clone();
    let cleaned_clone = cleaned.clone();
    let stats = tokio::task::spawn_blocking(move || {
        ds.record_user_correction(clip_id.as_deref(), &raw_clone, &cleaned_clone, &new_terms)?;
        Ok::<VoiceDatasetStats, anyhow::Error>(ds.stats())
    })
    .await
    .map_err(|e| format!("voice correction worker error: {e}"))?
    .map_err(|e| e.to_string())?;

    // Update the card body and mark it corrected in the HUD feed.
    let updated = {
        let mut guard = state.cards.write();
        if let Some(card) = guard.iter_mut().find(|c| c.id == card_id) {
            card.markdown = cleaned;
            if !card.metadata.is_object() {
                card.metadata = json!({});
            }
            if let Some(obj) = card.metadata.as_object_mut() {
                obj.insert("corrected".to_string(), json!(true));
                obj.entry("rawTranscript".to_string())
                    .or_insert_with(|| json!(raw_text));
            }
            card.updated_at = Utc::now();
            Some(card.clone())
        } else {
            None
        }
    };
    if let Some(card) = updated {
        let _ = state
            .events_tx
            .send(HudEvent::CardUpserted(Box::new(card)));
    }

    Ok(stats)
}

#[tauri::command]
async fn flag_dictation_drop(
    state: State<'_, AppState>,
    card_id: String,
    expected_note: Option<String>,
    corrected_text: Option<String>,
) -> Result<DictationReproSummary, String> {
    let (card_text, original_raw_text, clip_id) = {
        let guard = state.cards.read();
        guard
            .iter()
            .find(|c| c.id == card_id)
            .map(|c| {
                let raw = c
                    .metadata
                    .get("rawTranscript")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| c.markdown.clone());
                let clip = c
                    .metadata
                    .get("clipId")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                (c.markdown.clone(), raw, clip)
            })
            .unwrap_or_default()
    };

    let cleaned_corrected = corrected_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let edit_diff = cleaned_corrected
        .as_deref()
        .and_then(|edited| compute_transcript_edit_diff(&original_raw_text, edited));
    let effective_corrected = edit_diff.as_ref().map(|d| d.edited_text.clone());

    // 1. If this card is the actively streaming live dictation session, snapshot the live mic
    //    ring buffer (from this episode's start, up to 30s) and current pass-by-pass trace
    //    without interrupting microphone capture.
    let live_match = {
        let guard = state.live_dictation.lock();
        guard.as_ref().and_then(|sess| {
            if sess.card_id.lock().as_str() == card_id.as_str() {
                let engine = sess.engine_snapshot.lock().clone();
                let trace = sess
                    .trace_recorder
                    .lock()
                    .snapshot_record("user_flagged", &engine, None, None);
                Some((trace, engine.context_start_sample))
            } else {
                None
            }
        })
    };

    let was_live_card = live_match.is_some();
    let (trace_opt, pcm_opt) = if let Some((live_trace, episode_start_sample)) = live_match {
        let audio = state.audio.clone();
        let pcm = tokio::task::spawn_blocking(move || {
            // Prefer slicing from this episode's start (with 0.5s pre-roll) so back-to-back flags
            // after an episode split capture only the newly flagged episode's audio.
            let from_episode = if episode_start_sample > 0 {
                let req_start = episode_start_sample.saturating_sub(8_000);
                audio
                    .snapshot_pcm_16khz_window_if_ready(req_start, 0, 0, 0, usize::MAX)
                    .ok()
                    .and_then(|(_, buf)| buf)
                    .filter(|p| !p.is_empty())
                    .map(|p| tail_repro_pcm(&p))
            } else {
                None
            };
            from_episode.or_else(|| {
                audio
                    .snapshot_pcm_16khz_tail(dictation_trace::MAX_REPRO_PCM_SAMPLES)
                    .map(|p| tail_repro_pcm(&p))
                    .ok()
            })
        })
        .await
        .unwrap_or(None);
        if let Some(ref pcm_buf) = pcm {
            // Cache this episode's trace + PCM so the sealed card can still be re-flagged later
            // (e.g. to add/update a note) after the live loop advances to the next episode.
            let mut cache = state.recent_dictation_repros.lock();
            cache.retain(|r| r.card_id != card_id);
            cache.push(RecentDictationRepro {
                card_id: card_id.clone(),
                pcm_16k: pcm_buf.clone(),
                trace: live_trace.clone(),
            });
            if cache.len() > 5 {
                cache.remove(0);
            }
        }
        (Some(live_trace), pcm)
    } else {
        // 2. Otherwise check the recent completed/context-switched dictation repro cache.
        let cached = state
            .recent_dictation_repros
            .lock()
            .iter()
            .rev()
            .find(|r| r.card_id == card_id)
            .map(|r| (r.trace.clone(), r.pcm_16k.clone()));
        match cached {
            Some((trace, pcm)) => (Some(trace), Some(pcm)),
            None => (None, None),
        }
    };

    let card_id_bg = card_id.clone();
    let note_bg = expected_note.clone();
    let card_text_bg = original_raw_text.clone();
    let corrected_bg = effective_corrected.clone();
    let diff_bg = edit_diff.clone();
    let clip_id_bg = clip_id.clone();
    let voice_ds_bg = state.voice_dataset.clone();
    let trace_for_dev = trace_opt.clone();
    let pcm_for_dev = pcm_opt.clone();
    let settings_for_dev = state.settings.read().clone();
    let window_for_dev = state.focused_window.read().clone();
    let audio_for_dev = state.audio.clone();
    let summary = tokio::task::spawn_blocking(move || {
        let dir = dictation_repros_dir();
        let repro = save_drop_repro_bundle(
            &dir,
            &card_id_bg,
            &card_text_bg,
            corrected_bg.as_deref(),
            diff_bg.as_ref(),
            note_bg.as_deref(),
            trace_opt.as_ref(),
            pcm_opt.as_deref(),
        )?;
        // Also mirror into `dev-recorder/flags/` + today's searchable JSONL so agents and
        // offline personalization see audio, raw transcript, edited transcript, structured diff, and note.
        let raw_samples = (DEFAULT_FLAG_AUDIO_SECONDS as usize) * 16_000;
        let raw_ring_pcm = audio_for_dev
            .snapshot_dev_ring_tail(raw_samples)
            .ok()
            .filter(|p| !p.is_empty());
        let _ = save_dev_flag_bundle(
            &dev_recorder_dir(),
            DevFlagInput {
                trigger: "card_flag",
                note: note_bg.as_deref(),
                window: window_for_dev.as_ref(),
                settings: &settings_for_dev,
                trace: trace_for_dev.as_ref(),
                raw_pcm_16k: raw_ring_pcm.as_deref(),
                fallback_processed_pcm_16k: pcm_for_dev.as_deref(),
                voice_note_pcm_16k: None,
                logs_override: None,
                card_id: Some(&card_id_bg),
                card_text: Some(&card_text_bg),
                corrected_text: corrected_bg.as_deref(),
                edit_diff: diff_bg.as_ref(),
            },
        );
        // When the user edited the transcript inside the unified Flag flow, also record the
        // `(raw -> corrected)` pair in the local voice dataset for offline personalization.
        if let Some(ref edited) = corrected_bg {
            let new_terms = extract_correction_new_terms(&card_text_bg, edited);
            if let Err(err) = voice_ds_bg.record_user_correction(
                clip_id_bg.as_deref(),
                &card_text_bg,
                edited,
                &new_terms,
            ) {
                tracing::warn!(error = %err, "failed to record flagged edit in voice dataset");
            }
        }
        Ok::<_, std::io::Error>(repro)
    })
    .await
    .map_err(|e| format!("repro save worker error: {e}"))?
    .map_err(|e| format!("failed to save drop repro: {e}"))?;

    let cleaned_note = expected_note
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let updated_card = {
        let mut guard = state.cards.write();
        if let Some(card) = guard.iter_mut().find(|c| c.id == card_id) {
            if !card.metadata.is_object() {
                card.metadata = json!({});
            }
            if let Some(obj) = card.metadata.as_object_mut() {
                obj.insert(
                    "dictationFlaggedPath".to_string(),
                    json!(summary.json_path),
                );
                obj.insert(
                    "dictationFlaggedAudioSecs".to_string(),
                    json!(summary.audio_seconds),
                );
                if let Some(note) = cleaned_note {
                    obj.insert("dictationFlaggedNote".to_string(), json!(note));
                }
                if let Some(ref edited) = effective_corrected {
                    card.markdown = edited.clone();
                    obj.insert("corrected".to_string(), json!(true));
                    obj.entry("rawTranscript".to_string())
                        .or_insert_with(|| json!(card_text));
                }
            }
            card.updated_at = Utc::now();
            Some(card.clone())
        } else {
            None
        }
    };
    if let Some(card) = updated_card {
        let _ = state
            .events_tx
            .send(HudEvent::CardUpserted(Box::new(card)));
    }

    // Seal this flagged episode and immediately start a fresh live dictation episode so the user
    // can keep dictating in a clean card and flag again without stopping the mic.
    if was_live_card {
        if let Some(sess) = state.live_dictation.lock().as_ref() {
            if sess.card_id.lock().as_str() == card_id.as_str() {
                sess.split_episode_requested.store(true, Ordering::SeqCst);
            }
        }
    }

    tracing::warn!(
        card_id = %card_id,
        json_path = %summary.json_path,
        wav_path = ?summary.wav_path,
        audio_seconds = summary.audio_seconds,
        expected_note = ?cleaned_note,
        "user flagged dictation drop repro"
    );

    Ok(summary)
}

#[tauri::command]
async fn open_dictation_repros_folder() -> Result<(), String> {
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let dir = dictation_repros_dir();
        std::fs::create_dir_all(&dir).map_err(|e| format!("failed to create repros dir: {e}"))?;
        open_or_reveal_path_blocking(&dir, false)
    })
    .await
    .map_err(|e| format!("open repros worker error: {e}"))?
}

#[allow(clippy::too_many_arguments)]
fn spawn_dev_utterance_recording(
    state: AppState,
    source: &'static str,
    app_name: String,
    context_label: Option<String>,
    raw_transcript: String,
    typed_text: Option<String>,
    final_text: String,
    model: String,
    vad_threshold: f32,
    dropped_words: Vec<String>,
    anomalies: Vec<String>,
    processed_pcm_16k: Option<Vec<f32>>,
) {
    let cfg = state.settings.read().dev_recorder.clone();
    if !effective_dev_recorder_enabled(&cfg) || state.audio.is_dev_ring_privacy_paused() {
        return;
    }
    let processed_pcm_16k = processed_pcm_16k.filter(|p| !p.is_empty());
    let audio = state.audio.clone();
    let wanted_raw_samples = processed_pcm_16k
        .as_ref()
        .map(|p| p.len().clamp(16_000, 16_000 * 60))
        .unwrap_or(16_000 * 15);
    tauri::async_runtime::spawn_blocking(move || {
        let raw_pcm = audio
            .snapshot_dev_ring_tail(wanted_raw_samples)
            .ok()
            .filter(|p| !p.is_empty());
        if let Err(err) = record_dev_utterance(
            &dev_recorder_dir(),
            &cfg,
            DevUtteranceInput {
                source,
                app_name: &app_name,
                context_label: context_label.as_deref(),
                raw_transcript: &raw_transcript,
                typed_text: typed_text.as_deref(),
                final_text: &final_text,
                model: &model,
                vad_threshold,
                dropped_words: &dropped_words,
                anomalies: &anomalies,
                raw_pcm_16k: raw_pcm.as_deref(),
                processed_pcm_16k: processed_pcm_16k.as_deref(),
            },
        ) {
            tracing::warn!(%err, "failed to record Dev Flight Recorder utterance");
        }
    });
}

async fn flag_dev_issue_internal(
    state: AppState,
    trigger: &'static str,
    note: Option<String>,
    seconds: Option<u32>,
) -> Result<DevFlagSummary, String> {
    let secs = seconds
        .unwrap_or(DEFAULT_FLAG_AUDIO_SECONDS)
        .clamp(5, MAX_FLAG_AUDIO_SECONDS);
    let max_samples = (secs as usize) * 16_000;

    // Immediately freeze raw pre-DSP audio from the 5-min RAM ring before anything overwrites it.
    let audio = state.audio.clone();
    let raw_pcm = tokio::task::spawn_blocking(move || {
        audio
            .snapshot_dev_ring_tail(max_samples)
            .ok()
            .filter(|p| !p.is_empty())
    })
    .await
    .unwrap_or(None);

    // Attach active live dictation trace if running, otherwise most recent cached dictation trace.
    let live_trace = {
        let guard = state.live_dictation.lock();
        guard.as_ref().map(|sess| {
            let engine = sess.engine_snapshot.lock().clone();
            let card_id = sess.card_id.lock().clone();
            let trace = sess
                .trace_recorder
                .lock()
                .snapshot_record("dev_flag", &engine, None, None);
            (Some(card_id), trace)
        })
    };

    let (card_id_opt, trace_opt, fallback_proc_pcm) = if let Some((cid, trace)) = live_trace {
        (cid, Some(trace), None)
    } else {
        let recent = state.recent_dictation_repros.lock().last().cloned();
        match recent {
            Some(r) => (Some(r.card_id), Some(r.trace), Some(r.pcm_16k)),
            None => (None, None, None),
        }
    };

    let settings = state.settings.read().clone();
    let window = state.focused_window.read().clone();
    let note_bg = note.clone();

    let summary = tokio::task::spawn_blocking(move || {
        save_dev_flag_bundle(
            &dev_recorder_dir(),
            DevFlagInput {
                trigger,
                note: note_bg.as_deref(),
                window: window.as_ref(),
                settings: &settings,
                trace: trace_opt.as_ref(),
                raw_pcm_16k: raw_pcm.as_deref(),
                fallback_processed_pcm_16k: fallback_proc_pcm.as_deref(),
                voice_note_pcm_16k: None,
                logs_override: None,
                card_id: card_id_opt.as_deref(),
                card_text: None,
                corrected_text: None,
                edit_diff: None,
            },
        )
    })
    .await
    .map_err(|e| format!("dev flag worker error: {e}"))?
    .map_err(|e| format!("failed to save Dev Flight Recorder flag: {e}"))?;

    tracing::warn!(
        flag_id = %summary.id,
        flag_dir = %summary.flag_dir,
        audio_seconds = summary.audio_seconds,
        trigger,
        note = ?note,
        "saved Dev Flight Recorder flag bundle"
    );
    let _ = state.events_tx.send(HudEvent::DevFlagSaved(summary.clone()));
    if state.call_mode_active.load(Ordering::Relaxed) {
        if let Err(err) = save_record_mishear_repro_internal(
            state.clone(),
            trigger,
            note.clone(),
            None,
            seconds,
        )
        .await
        {
            tracing::warn!(%err, "failed to mirror Record-mode hotkey flag into dictation-repros");
        }
    }
    Ok(summary)
}

async fn save_record_mishear_repro_internal(
    state: AppState,
    trigger: &'static str,
    expected_note: Option<String>,
    excerpt: Option<String>,
    seconds: Option<u32>,
) -> Result<DictationReproSummary, String> {
    let clamped_secs = seconds.unwrap_or(60).clamp(10, 60) as usize;
    let max_samples = clamped_secs * 16_000;
    let sys_audio = state.sys_audio.clone();
    let mic_audio = state.audio.clone();
    let (sys_pcm, mic_pcm) = tokio::task::spawn_blocking(move || {
        let sys = sys_audio
            .snapshot_recent_pcm_16khz(max_samples)
            .ok()
            .filter(|p| !p.is_empty());
        let mic = mic_audio
            .snapshot_dev_ring_tail(max_samples)
            .ok()
            .filter(|p| !p.is_empty());
        (sys, mic)
    })
    .await
    .map_err(|e| format!("record repro snapshot worker error: {e}"))?;

    let mut recent = state.store.recent_transcripts(24);
    recent.reverse(); // chronological: oldest -> newest
    let transcripts: Vec<RecordReproTranscriptLine> = recent
        .into_iter()
        .map(|seg| RecordReproTranscriptLine {
            id: seg.id.to_string(),
            timestamp: seg.timestamp.to_rfc3339(),
            speaker: match seg.speaker {
                TranscriptSpeaker::System => "system".to_string(),
                TranscriptSpeaker::User => "user".to_string(),
            },
            text: seg.text,
        })
        .collect();

    let settings = state.settings.read().clone();
    let app_name = state
        .focused_window
        .read()
        .as_ref()
        .map(|w| w.app_name.clone())
        .unwrap_or_default();
    let mic_active = state.call_mic_active.load(Ordering::Relaxed);
    let streaming_model = settings
        .stt
        .streaming_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let dual_model = streaming_model.is_some();

    let note_bg = expected_note.clone();
    let summary = tokio::task::spawn_blocking(move || {
        save_record_repro_bundle(
            &dictation_repros_dir(),
            RecordReproInput {
                trigger,
                app_name: &app_name,
                model: &settings.stt.model,
                streaming_model: streaming_model.as_deref(),
                dual_model,
                mic_active,
                vad_threshold: settings.stt.vad_threshold,
                excerpt: excerpt.as_deref(),
                expected_note: note_bg.as_deref(),
                transcripts: &transcripts,
                system_pcm_16k: sys_pcm.as_deref(),
                mic_pcm_16k: mic_pcm.as_deref(),
            },
        )
    })
    .await
    .map_err(|e| format!("record repro write worker error: {e}"))?
    .map_err(|e| format!("failed to save Record mishear repro bundle: {e}"))?;

    tracing::warn!(
        json_path = %summary.json_path,
        wav_path = ?summary.wav_path,
        audio_seconds = summary.audio_seconds,
        transcripts = summary.pass_count,
        trigger,
        expected_note = ?expected_note,
        "saved Record-mode mishear repro bundle"
    );
    Ok(summary)
}

#[tauri::command]
async fn flag_record_mishear(
    state: State<'_, AppState>,
    expected_note: Option<String>,
    excerpt: Option<String>,
    seconds: Option<u32>,
) -> Result<DictationReproSummary, String> {
    save_record_mishear_repro_internal(
        state.inner().clone(),
        "record_ui",
        expected_note,
        excerpt,
        seconds,
    )
    .await
}

#[tauri::command]
async fn flag_dev_issue(
    state: State<'_, AppState>,
    note: Option<String>,
    seconds: Option<u32>,
) -> Result<DevFlagSummary, String> {
    flag_dev_issue_internal(state.inner().clone(), "ui", note, seconds).await
}

#[tauri::command]
async fn toggle_voice_flag(
    state: State<'_, AppState>,
    excerpt: Option<String>,
    seconds: Option<u32>,
) -> Result<bool, String> {
    crate::voice_flag::toggle_voice_flag_capture(state.inner().clone(), "ui_voice", excerpt, seconds)
        .await
}

#[tauri::command]
fn finish_voice_flag(
    state: State<'_, AppState>,
    note_override: Option<String>,
) -> Result<bool, String> {
    Ok(crate::voice_flag::finish_active_voice_flag(
        state.inner(),
        note_override,
    ))
}

#[tauri::command]
fn cancel_voice_flag(state: State<'_, AppState>) -> Result<bool, String> {
    Ok(crate::voice_flag::cancel_active_voice_flag(state.inner()))
}

#[tauri::command]
async fn get_dev_recorder_stats(state: State<'_, AppState>) -> Result<DevRecorderStats, String> {
    let cfg = state.settings.read().dev_recorder.clone();
    let ring_active = state.audio.is_dev_ring_enabled();
    let ring_seconds = state.audio.dev_ring_seconds();
    let privacy_paused = state.audio.is_dev_ring_privacy_paused();
    tokio::task::spawn_blocking(move || {
        compute_dev_recorder_stats(
            &dev_recorder_dir(),
            &cfg,
            ring_active,
            ring_seconds,
            privacy_paused,
        )
    })
    .await
    .map_err(|e| format!("dev recorder stats worker error: {e}"))
}

#[tauri::command]
async fn open_dev_recorder_folder() -> Result<(), String> {
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let dir = dev_recorder_dir();
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create dev-recorder dir: {e}"))?;
        open_or_reveal_path_blocking(&dir, false)
    })
    .await
    .map_err(|e| format!("open dev-recorder worker error: {e}"))?
}

#[tauri::command]
async fn clear_dev_recorder_clips(state: State<'_, AppState>) -> Result<DevRecorderStats, String> {
    let cfg = state.settings.read().dev_recorder.clone();
    let ring_active = state.audio.is_dev_ring_enabled();
    let ring_seconds = state.audio.dev_ring_seconds();
    let privacy_paused = state.audio.is_dev_ring_privacy_paused();
    tokio::task::spawn_blocking(move || {
        let dir = dev_recorder_dir();
        clear_fifo_clips(&dir)?;
        Ok::<_, std::io::Error>(compute_dev_recorder_stats(
            &dir,
            &cfg,
            ring_active,
            ring_seconds,
            privacy_paused,
        ))
    })
    .await
    .map_err(|e| format!("dev recorder clear worker error: {e}"))?
    .map_err(|e| format!("failed to clear dev-recorder clips: {e}"))
}

#[tauri::command]
async fn discover_sessions() -> Vec<DiscoveredSession> {
    discover_live_sessions().await
}

#[tauri::command]
fn toggle_stealth(app: AppHandle, state: State<'_, AppState>) -> Result<bool, String> {
    let settings = {
        let mut s = state.settings.write();
        s.exclude_from_capture = !s.exclude_from_capture;
        s.clone()
    };
    spawn_save_settings(state.settings.clone());
    if let Some(win) = app.get_webview_window("main") {
        apply_window_platform_flags(&app, &win, &settings);
    }
    let _ = state
        .events_tx
        .send(HudEvent::SettingsUpdated(Box::new(settings.clone())));
    Ok(settings.exclude_from_capture)
}

#[tauri::command]
async fn verify_stealth(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<StealthVerification, String> {
    let enabled = state.settings.read().exclude_from_capture;
    let tray_hidden = if let Some(tray) = app.tray_by_id(MAIN_TRAY_ID) {
        if enabled {
            // Re-assert tray invisibility in case OS recreated status item.
            let _ = tray.set_visible(false);
        }
        enabled
    } else {
        true
    };

    let raw_handle_addr: usize = if let Some(win) = app.get_webview_window("main") {
        #[cfg(target_os = "macos")]
        {
            win.ns_window().map(|p| p as usize).unwrap_or(0)
        }
        #[cfg(target_os = "windows")]
        {
            win.hwnd().map(|h| h.0 as usize).unwrap_or(0)
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            let _ = win;
            0
        }
    } else {
        0
    };

    // Brief settle so WindowServer commits a just-toggled sharingType/tray state before readback.
    tokio::time::sleep(std::time::Duration::from_millis(60)).await;

    tokio::task::spawn_blocking(move || unsafe {
        verify_hud_stealth(raw_handle_addr, enabled, tray_hidden)
    })
    .await
    .map_err(|e| format!("stealth verification worker error: {e}"))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct FastPreviewFrame {
    window: shared_types::ActiveWindowInfo,
    thumb_base64: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    redacted: bool,
    redaction_reason: Option<String>,
}

#[tauri::command]
async fn capture_fast_preview_frame(
    state: State<'_, AppState>,
) -> Result<FastPreviewFrame, String> {
    let privacy = state.settings.read().privacy.clone();
    tokio::task::spawn_blocking(move || {
        // Fast metadata + cached URL privacy check — skips expensive 240-node AX text dump.
        let need_url = !privacy.blocked_url_patterns.is_empty();
        let win_info = inspect_focused_window_for_privacy(need_url);
        if let Some(reason) = context_engine::PrivacyGuard::check(&win_info, &privacy) {
            return Ok(FastPreviewFrame {
                window: win_info,
                thumb_base64: None,
                width: None,
                height: None,
                redacted: true,
                redaction_reason: Some(reason),
            });
        }
        let (thumb, w, h) =
            capture_fast_preview(Some(&win_info)).map_err(|e| e.to_string())?;
        Ok(FastPreviewFrame {
            window: win_info,
            thumb_base64: Some(thumb),
            width: Some(w),
            height: Some(h),
            redacted: false,
            redaction_reason: None,
        })
    })
    .await
    .map_err(|e| format!("preview worker error: {e}"))?
}

#[tauri::command]
async fn capture_preview_now(state: State<'_, AppState>) -> Result<ContextSnapshot, String> {
    let st = state.inner().clone();
    let (snapshot, _, _) = tokio::task::spawn_blocking(move || collect_now(&st, true))
        .await
        .map_err(|e| format!("preview worker error: {e}"))?
        .map_err(|e| format!("screen capture failed: {e}"))?;
    Ok(snapshot)
}

/// Returns the most recent dictated phrase (within 120s) from the HUD card feed so explicit
/// post-input `Attach Context` (`⌥S`) can route against what the user just spoke.
fn recent_dictation_hint_from_cards(cards: &[HudCard], now: DateTime<Utc>) -> String {
    for card in cards {
        let is_voice_card = card.source == "live-dictation"
            || card.source == "voice"
            || card.source.starts_with("voice:");
        if !is_voice_card || card.status == HudCardStatus::Error {
            continue;
        }
        let age_secs = (now - card.created_at).num_seconds();
        if !(0..=120).contains(&age_secs) {
            continue;
        }
        let raw = card
            .markdown
            .split("\n\n[HUD Context")
            .next()
            .unwrap_or(&card.markdown)
            .trim();
        if !raw.is_empty() {
            return raw.to_string();
        }
    }
    String::new()
}

/// Ensures an explicit `Attach Context` (`⌥S`) action always resolves to a concrete decision:
/// - When `has_override` is true, honor the user's explicit selection directly.
/// - When auto-routing returns nothing (e.g. plain speech like "Test, test, test." or typed text):
///   - In coding/agent apps, fall back to the active WorkspaceSubject (or focused window) with
///     page header + screenshot path.
///   - In non-coding apps (Slack, Chrome, Mail, Notes), return `None` to signal PNG screenshot
///     paste fallback since chat/browser apps cannot read local `/Users/.../snap.png` file paths.
fn finalize_explicit_paste_decision(
    mut decision: ContextDecision,
    target_win: &shared_types::ActiveWindowInfo,
    recent_windows: &[RecentWindowEntry],
    now_ms: u64,
    has_override: bool,
    has_recent_hint: bool,
    include_transcript: bool,
) -> Option<ContextDecision> {
    if include_transcript && decision.transcript == TranscriptAttachment::None {
        decision.transcript = TranscriptAttachment::Recent;
    }

    if has_override {
        if !matches!(decision.window, ContextWindowChoice::None) {
            decision.attach_page_header = true;
        }
        decision.attach_context_json = false;
        let wants_anything = decision.attach_page_header
            || decision.attach_screenshot
            || decision.transcript != TranscriptAttachment::None;
        return wants_anything.then_some(decision);
    }

    if !is_coding_agent_input_window(target_win) {
        return None;
    }

    let wants_anything = decision.attach_page_header
        || decision.attach_screenshot
        || decision.transcript != TranscriptAttachment::None;
    let should_prefer_subject = !wants_anything
        || (!has_recent_hint && matches!(decision.window, ContextWindowChoice::Focused));
    if should_prefer_subject {
        if let Some(subject) = resolve_workspace_subject(Some(target_win), recent_windows, now_ms) {
            decision.window = subject.window;
            decision.window_label = Some(subject.label);
            decision.reason = format!("Explicit attach · {}", subject.reason);
        } else if !wants_anything {
            decision.window = ContextWindowChoice::Focused;
            decision.window_label = Some(window_display_label(target_win));
            decision.reason = "Explicit attach · current window".to_string();
        }
        decision.attach_page_header = true;
        decision.attach_screenshot = true;
    }

    decision.attach_context_json = false;
    Some(decision)
}

fn spawn_paste_context(
    state: AppState,
    source_label: String,
    context_override: Option<ContextOverride>,
    include_transcript: bool,
    raw_screenshot_only: bool,
) {
    if raw_screenshot_only {
        spawn_paste_screenshot(state, source_label);
        return;
    }

    // Record the active voice session generation so if the user pressed Attach Context (`⌥S`)
    // during or while finalizing a dictation, its stop handler won't append a duplicate trailer —
    // without blocking any subsequent new dictation session with an arbitrary timer.
    let cur_gen = state.voice_session_gen.load(Ordering::SeqCst);
    if cur_gen != 0 {
        state
            .manual_context_session_gen
            .store(cur_gen, Ordering::SeqCst);
    }
    if let Some(sess) = state.live_dictation.lock().as_ref() {
        sess.user_touched_after_inject
            .store(true, Ordering::Relaxed);
    }

    tauri::async_runtime::spawn(async move {
        // Defer inserting the Context Activity Log card until after capture/assembly so
        // capturing Computer HUD itself never includes a transient "Context · Thinking..." card.
        let card_source = format!("context:{source_label}");
        let upsert_result_card = |state: &AppState,
                                  status: HudCardStatus,
                                  subtitle: Option<String>,
                                  markdown: String,
                                  meta: Option<serde_json::Value>| {
            let mut card = HudCard::new("Context", subtitle, markdown, card_source.clone(), status);
            if let Some(m) = meta {
                card.metadata = m;
            }
            state.upsert_card(card);
        };

        let privacy = state.settings.read().privacy.clone();
        let cached_focused = state.focused_window.read().clone();
        let own_pid = std::process::id();

        let win_res = tokio::task::spawn_blocking(move || {
            let live_win = inspect_focused_window_for_privacy(true);
            let target_win = if live_win.pid == Some(own_pid) || live_win.app_name.trim().is_empty()
            {
                cached_focused.unwrap_or(live_win)
            } else {
                live_win
            };
            if let Some(reason) = context_engine::PrivacyGuard::check(&target_win, &privacy) {
                return Err(Box::new((target_win, reason)));
            }
            Ok(target_win)
        })
        .await;

        let target_win = match win_res {
            Ok(Ok(win)) => win,
            Ok(Err(blocked)) => {
                let (mut blocked_win, reason) = *blocked;
                blocked_win.window_title.clear();
                blocked_win.url = None;
                let meta = build_card_context_metadata(
                    &blocked_win,
                    Some(&state.settings.read().active_target),
                    None,
                    None,
                );
                upsert_result_card(
                    &state,
                    HudCardStatus::Info,
                    Some("Paused for privacy".to_string()),
                    format!("Context attach skipped for privacy: {reason}"),
                    Some(meta),
                );
                return;
            }
            Err(err) => {
                upsert_result_card(
                    &state,
                    HudCardStatus::Error,
                    None,
                    format!("**Context Attach Error:** {err}"),
                    None,
                );
                return;
            }
        };

        let has_override = context_override.is_some();
        let recent_hint = if has_override {
            String::new()
        } else {
            let cards_snapshot = state.cards.read().clone();
            recent_dictation_hint_from_cards(&cards_snapshot, Utc::now())
        };
        let has_recent_hint = !recent_hint.is_empty();
        let dedup_key = format!("input:{}", window_context_key(&target_win));
        let raw_decision = resolve_local_context_decision(
            &state,
            &recent_hint,
            0,
            &dedup_key,
            context_override,
        )
        .await;

        let recent_windows = state.recent_windows.lock().list();
        let now_ms = state.app_boot_instant.elapsed().as_millis() as u64;
        let Some(decision) = finalize_explicit_paste_decision(
            raw_decision,
            &target_win,
            &recent_windows,
            now_ms,
            has_override,
            has_recent_hint,
            include_transcript,
        ) else {
            // Non-coding app with no explicit text override: paste raw PNG screenshot instead
            // of local file paths the target app cannot read.
            let target_win_for_cap = target_win.clone();
            let cap_res = tokio::task::spawn_blocking(move || {
                let (png_bytes, width, height, saved_path) =
                    capture_screen_png(Some(&target_win_for_cap), 1920)?;
                if !copy_png_to_clipboard(&png_bytes) {
                    return Err(anyhow::anyhow!(
                        "failed to copy screenshot PNG to OS clipboard"
                    ));
                }
                let pasted = paste_into_focused_app(target_win_for_cap.pid, false);
                Ok::<_, anyhow::Error>((width, height, saved_path, pasted))
            })
            .await;

            match cap_res {
                Ok(Ok((width, height, saved_path, pasted))) => {
                    let app_name = if target_win.app_name.trim().is_empty() {
                        "focused app".to_string()
                    } else {
                        target_win.app_name.clone()
                    };
                    let (status, subtitle) = if pasted {
                        (
                            HudCardStatus::Done,
                            format!("Pasted screenshot PNG into {app_name} ({width}×{height})"),
                        )
                    } else {
                        (
                            HudCardStatus::Info,
                            format!(
                                "Copied screenshot ({width}×{height}) — press {PASTE_SHORTCUT_LABEL} in {app_name} to paste"
                            ),
                        )
                    };
                    let body = saved_path
                        .map(|p| format!("Attached `{width}×{height}` PNG (`{p}`)."))
                        .unwrap_or_else(|| format!("Attached `{width}×{height}` PNG screenshot."));
                    let meta = build_card_context_metadata(
                        &target_win,
                        Some(&state.settings.read().active_target),
                        None,
                        None,
                    );
                    upsert_result_card(&state, status, Some(subtitle), body, Some(meta));
                }
                Ok(Err(err)) => {
                    upsert_result_card(
                        &state,
                        HudCardStatus::Error,
                        None,
                        format!("**Context Screenshot Error:** {err}"),
                        None,
                    );
                }
                Err(err) => {
                    upsert_result_card(
                        &state,
                        HudCardStatus::Error,
                        None,
                        format!("**Context Worker Error:** {err}"),
                        None,
                    );
                }
            }
            return;
        };

        let latest_snap = state.store.latest_snapshot();
        let (trailer_raw, screenshot_path, _) = assemble_routed_agent_brief(
            &state,
            "",
            &[],
            &dedup_key,
            &decision,
            decision.attach_screenshot,
            latest_snap.as_ref(),
        )
        .await;
        let trailer = trailer_raw.trim().to_string();
        if trailer.is_empty() {
            upsert_result_card(
                &state,
                HudCardStatus::Info,
                None,
                "No context selected to attach.".to_string(),
                None,
            );
            return;
        }

        let target_pid = target_win.pid;
        let injected = if !trailer.contains('\n') {
            let inline_suffix = format!(" {trailer}");
            let suffix_for_type = inline_suffix.clone();
            let typed = tokio::task::spawn_blocking(move || {
                replace_tail_in_focused_app(target_pid, 0, &suffix_for_type)
            })
            .await
            .unwrap_or(false);
            if typed {
                true
            } else {
                copy_and_paste_into_focused_app(&inline_suffix, target_pid, false)
                    .await
                    .unwrap_or(false)
            }
        } else {
            let multi_suffix = format!("\n\n{trailer}");
            copy_and_paste_into_focused_app(&multi_suffix, target_pid, false)
                .await
                .unwrap_or(false)
        };

        let app_name = if target_win.app_name.trim().is_empty() {
            "focused app".to_string()
        } else {
            target_win.app_name.clone()
        };
        let badge = format_auto_context_subtitle_badge(&decision, screenshot_path.as_deref());
        let (status, subtitle) = if injected {
            (
                HudCardStatus::Done,
                format!("Attached into {app_name} · +{badge}"),
            )
        } else {
            let _ = copy_text_to_clipboard(&trailer).await;
            (
                HudCardStatus::Info,
                format!("Copied context ({badge}) — press {PASTE_SHORTCUT_LABEL} in {app_name} to paste"),
            )
        };
        let mut meta = build_card_context_metadata(
            &target_win,
            Some(&state.settings.read().active_target),
            None,
            None,
        );
        if let Some(obj) = meta.as_object_mut() {
            obj.insert("autoContextBadge".to_string(), serde_json::json!(badge));
            if let Some(path) = screenshot_path {
                obj.insert("autoContextScreenshot".to_string(), serde_json::json!(path));
            }
        }
        upsert_result_card(&state, status, Some(subtitle), trailer, Some(meta));
    });
}

fn spawn_paste_screenshot(state: AppState, source_label: String) {
    tauri::async_runtime::spawn(async move {
        let card = state.upsert_card(HudCard::new(
            "Screenshot",
            Some("Capturing current page...".to_string()),
            String::new(),
            format!("screenshot:{source_label}"),
            HudCardStatus::Streaming,
        ));
        let card_id = card.id.clone();
        let privacy = state.settings.read().privacy.clone();

        let cap_res = tokio::task::spawn_blocking(move || {
            let need_url = !privacy.blocked_url_patterns.is_empty();
            let target_win = inspect_focused_window_for_privacy(need_url);
            if let Some(reason) = context_engine::PrivacyGuard::check(&target_win, &privacy) {
                return Ok::<_, anyhow::Error>(Err((target_win, reason)));
            }
            let (png_bytes, width, height, saved_path) =
                capture_screen_png(Some(&target_win), 1920)?;
            let copied = copy_png_to_clipboard(&png_bytes);
            if !copied {
                return Err(anyhow::anyhow!(
                    "failed to copy screenshot PNG to OS clipboard"
                ));
            }
            let pasted = paste_into_focused_app(target_win.pid, false);
            Ok(Ok((target_win, width, height, saved_path, pasted)))
        })
        .await;

        match cap_res {
            Ok(Ok(Err((mut target_win, reason)))) => {
                target_win.window_title.clear();
                target_win.url = None;
                let meta = build_card_context_metadata(
                    &target_win,
                    Some(&state.settings.read().active_target),
                    None,
                    None,
                );
                state.finish_card_with_details(
                    &card_id,
                    HudCardStatus::Info,
                    Some(format!("Screenshot skipped for privacy: {reason}")),
                    Some("Paused for privacy".to_string()),
                    Some(meta),
                    false,
                );
            }
            Ok(Ok(Ok((target_win, width, height, saved_path, pasted)))) => {
                let app_name = if target_win.app_name.trim().is_empty() {
                    "focused app".to_string()
                } else {
                    target_win.app_name.clone()
                };
                let (status, subtitle) = if pasted {
                    (
                        HudCardStatus::Done,
                        format!("Pasted screenshot into {app_name} ({width}×{height})"),
                    )
                } else {
                    (
                        HudCardStatus::Info,
                        format!(
                            "Copied screenshot ({width}×{height}) — press {PASTE_SHORTCUT_LABEL} in {app_name} to paste"
                        ),
                    )
                };
                let body = saved_path
                    .map(|p| format!("Attached `{width}×{height}` PNG (`{p}`)."))
                    .unwrap_or_else(|| format!("Attached `{width}×{height}` PNG screenshot."));
                let screenshot_meta = build_card_context_metadata(
                    &target_win,
                    Some(&state.settings.read().active_target),
                    None,
                    None,
                );
                state.finish_card_with_details(
                    &card_id,
                    status,
                    Some(body),
                    Some(subtitle),
                    Some(screenshot_meta),
                    false,
                );
            }
            Ok(Err(err)) => {
                state.finish_card(
                    &card_id,
                    HudCardStatus::Error,
                    Some(format!("**Screenshot Error:** {err}")),
                );
            }
            Err(err) => {
                state.finish_card(
                    &card_id,
                    HudCardStatus::Error,
                    Some(format!("**Screenshot Worker Error:** {err}")),
                );
            }
        }
    });
}

#[tauri::command]
fn capture_and_ask(
    state: State<'_, AppState>,
    prompt: Option<String>,
    flagged_excerpts: Option<Vec<String>>,
    context_override: Option<ContextOverride>,
) {
    spawn_route_prompt_with_capture(
        state.inner().clone(),
        prompt,
        None,
        None,
        None,
        "manual".to_string(),
        None,
        flagged_excerpts.unwrap_or_default(),
        context_override,
    );
}

#[tauri::command]
fn get_recent_windows(state: State<'_, AppState>) -> Vec<RecentWindowEntry> {
    state.recent_windows.lock().list()
}

#[tauri::command]
async fn copy_agent_brief(
    state: State<'_, AppState>,
    prompt: Option<String>,
    flagged_excerpts: Option<Vec<String>>,
    context_override: Option<ContextOverride>,
) -> Result<AgentBriefSummary, String> {
    let st = state.inner().clone();
    let text = prompt.unwrap_or_default();
    let flags = flagged_excerpts.unwrap_or_default();
    let decision = resolve_local_context_decision(
        &st,
        &text,
        flags.len(),
        "clipboard",
        context_override,
    )
    .await;
    let latest = st.store.latest_snapshot();
    let (brief, screenshot_path, _) = assemble_routed_agent_brief(
        &st,
        &text,
        &flags,
        "clipboard",
        &decision,
        true,
        latest.as_ref(),
    )
    .await;
    copy_text_to_clipboard(&brief)
        .await
        .map_err(|e| format!("Failed to copy agent brief: {e}"))?;
    Ok(AgentBriefSummary {
        brief,
        decision,
        screenshot_path,
    })
}

#[tauri::command]
fn paste_context_to_app(
    state: State<'_, AppState>,
    context_override: Option<ContextOverride>,
    include_transcript: Option<bool>,
    raw_screenshot_only: Option<bool>,
) {
    spawn_paste_context(
        state.inner().clone(),
        "manual".to_string(),
        context_override,
        include_transcript.unwrap_or(false),
        raw_screenshot_only.unwrap_or(false),
    );
}

#[tauri::command]
async fn start_voice_recording(state: State<'_, AppState>) -> Result<(), String> {
    if state.audio.is_recording() {
        return Ok(());
    }
    if state
        .ptt_start_in_flight
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Ok(());
    }
    let _start_guard = AtomicBoolResetGuard(state.ptt_start_in_flight.clone());
    crate::anchor_pill::cancel_inflight_ambient_llm(state.inner());
    state.ptt_release_pending.store(false, Ordering::SeqCst);
    let my_gen = state.voice_session_gen.fetch_add(1, Ordering::SeqCst) + 1;

    let audio = state.audio.clone();
    let (start_res, target_win) = tokio::task::spawn_blocking(move || {
        let mut win = inspect_focused_window_basic();
        win.focused_element_editable = win.pid.and_then(inspect_focused_element_editable);
        let res = audio.start();
        (res, win)
    })
    .await
    .map_err(|e| format!("audio worker error: {e}"))?;

    if let Err(err) = start_res {
        let msg = format!("Mic unavailable: {err}");
        let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
            state: VoiceState::Error,
            level: 0.0,
            message: Some(msg.clone()),
        });
        return Err(msg);
    }
    if state.ptt_release_pending.swap(false, Ordering::SeqCst) {
        spawn_stop_voice_and_route(state.inner().clone());
        return Ok(());
    }
    if state.voice_session_gen.load(Ordering::SeqCst) != my_gen {
        let audio = state.audio.clone();
        let _ = tokio::task::spawn_blocking(move || {
            let _ = audio.stop_and_take_pcm_16khz();
        })
        .await;
        return Ok(());
    }
    {
        let mut overrides = state.tool_overrides.write();
        if overrides.dictate == Some(false) {
            overrides.dictate = None;
        }
    }
    state.ptt_toggle_active.store(true, Ordering::Relaxed);
    *state.ptt_pressed_at.lock() = None;
    let ask_app_label = target_win.app_name.trim().to_string();
    let live = maybe_start_live_dictation(state.inner(), Some(target_win.clone()), true, false);
    if !live {
        maybe_start_ask_keyword_listener(state.inner(), my_gen, Some(target_win));
    }
    if state.ptt_release_pending.swap(false, Ordering::SeqCst) {
        drop(_start_guard);
        spawn_stop_voice_and_route(state.inner().clone());
        return Ok(());
    }
    let (stt_cfg, hotkeys) = {
        let s = state.settings.read();
        (s.stt.clone(), s.hotkeys.clone())
    };
    let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
        state: VoiceState::Listening,
        level: 0.0,
        message: Some(if live {
            "Live dictating — tap ⌥Space or click mic to stop".to_string()
        } else {
            format_ask_listening_message(&stt_cfg, &hotkeys, &ask_app_label, true, true)
        }),
    });
    Ok(())
}

#[tauri::command]
fn stop_voice_and_submit(state: State<'_, AppState>) {
    state.ptt_toggle_active.store(false, Ordering::Relaxed);
    *state.ptt_pressed_at.lock() = None;
    if state.ptt_start_in_flight.load(Ordering::SeqCst) {
        state.ptt_release_pending.store(true, Ordering::SeqCst);
        return;
    }
    spawn_stop_voice_and_route(state.inner().clone());
}

#[tauri::command]
fn send_active_ask_voice(state: State<'_, AppState>) -> bool {
    trigger_send_active_voice(state.inner())
}

#[tauri::command]
fn cancel_active_auto_send(state: State<'_, AppState>) -> bool {
    trigger_cancel_active_auto_send(state.inner())
}

#[tauri::command]
fn get_smart_turn_status() -> serde_json::Value {
    json!({
        "available": is_smart_turn_available(),
        "filename": perception::SMART_TURN_FILENAME,
    })
}

#[tauri::command]
fn cancel_active_stream(state: State<'_, AppState>) {
    if let Some(handle) = state.active_stream_task.lock().take() {
        handle.abort();
    }
    state.finish_streaming_feed_cards();
}

#[tauri::command]
fn dismiss_card(state: State<'_, AppState>, card_id: String) -> bool {
    state.dismiss_card(&card_id)
}

pub fn is_record_conversation_card(card: &HudCard) -> bool {
    if card.source.starts_with("call-inspect:") {
        return false;
    }
    card.source.starts_with("call:")
        || card
            .metadata
            .get("targetMode")
            .and_then(|v| v.as_str())
            == Some("call")
}

#[tauri::command]
fn clear_cards(state: State<'_, AppState>, scope: Option<String>) {
    // Preserve cached/open `call-inspect:*` Deep-Dive Reader cards; optionally scope clearing
    // to only Record conversation cards ("call") or only non-Record activity/ask cards ("activity").
    let scope_str = scope.as_deref().unwrap_or("all");
    let ids: Vec<String> = state
        .cards
        .read()
        .iter()
        .filter(|c| {
            if c.source.starts_with("call-inspect:") {
                return false;
            }
            match scope_str {
                "call" => is_record_conversation_card(c),
                "activity" => !is_record_conversation_card(c),
                _ => true,
            }
        })
        .map(|c| c.id.clone())
        .collect();
    for id in ids {
        state.dismiss_card(&id);
    }
}

#[tauri::command]
async fn trigger_card_action(
    state: State<'_, AppState>,
    card_id: String,
    action_id: String,
) -> Result<String, String> {
    let found = {
        let guard = state.cards.read();
        guard.iter().find(|c| c.id == card_id).cloned()
    };
    let Some(card) = found else {
        return Err("card not found".to_string());
    };
    let Some(action) = card.actions.iter().find(|a| a.id == action_id).cloned() else {
        return Err("action not found".to_string());
    };

    let _ = state.events_tx.send(HudEvent::CardActionClicked {
        card_id: card_id.clone(),
        action_id: action_id.clone(),
        action_kind: action.kind.clone(),
        payload: action.payload.clone(),
    });

    match action.kind {
        HudActionKind::Dismiss => {
            state.dismiss_card(&card_id);
            Ok("Dismissed".to_string())
        }
        HudActionKind::SendToAgent => {
            let prompt = action
                .payload
                .clone()
                .unwrap_or_else(|| format!("Follow up on this HUD card ({}):\n\n{}", card.title, card.markdown));
            let target_cfg = state.settings.read().active_target.clone();
            if target_cfg.kind == AgentTargetKind::DirectVlm {
                return Err(
                    "Select a Focused Input or Live Agent Target (Orca / tmux / Terminal) in the top bar first."
                        .to_string(),
                );
            }
            if matches!(
                target_cfg.kind,
                AgentTargetKind::FocusedAppPaste | AgentTargetKind::FocusedAppAiDraft
            ) {
                let target_win = tokio::task::spawn_blocking(inspect_focused_window_basic)
                    .await
                    .unwrap_or_default();
                let press_enter =
                    target_cfg.kind == AgentTargetKind::FocusedAppAiDraft && target_cfg.auto_submit;
                let paste_text = action.payload.as_deref().unwrap_or(&card.markdown);
                let pasted =
                    copy_and_paste_into_focused_app(paste_text, target_win.pid, press_enter)
                        .await
                        .map_err(|e| e.to_string())?;
                return Ok(if pasted {
                    "Pasted into focused app".to_string()
                } else {
                    "Copied to clipboard (press ⌘V)".to_string()
                });
            }
            let snap = state.store.latest_snapshot();
            let formatted = format_agent_prompt(
                &prompt,
                snap.as_ref(),
                Some(state.store.latest_json_path().as_path()),
                target_cfg.include_screenshot_path,
            );
            dispatch_to_adapter(&target_cfg, &formatted)
                .await
                .map_err(|e| e.to_string())
        }
        HudActionKind::RunWebhook => {
            let url = action
                .payload
                .ok_or_else(|| "missing webhook URL on action".to_string())?;
            let status = fire_webhook(
                &url,
                json!({
                    "event": "hud.action_clicked",
                    "card": card,
                    "snapshot": state.store.latest_snapshot(),
                }),
            )
            .await
            .map_err(|e| e.to_string())?;
            Ok(format!("Webhook returned HTTP {status}"))
        }
        HudActionKind::Copy | HudActionKind::ReplyByVoice => Ok("Handled in UI".to_string()),
    }
}

#[tauri::command]
fn get_mcp_config_snippet(state: State<'_, AppState>) -> String {
    let port = state.settings.read().mcp_port;
    let (bin_path, _) = mcp_installer::resolve_mcp_binary_path();

    serde_json::to_string_pretty(&json!({
        "mcpServers": {
            "computer-hud": {
                "command": bin_path,
                "env": {
                    "COMPUTER_HUD_PORT": port.to_string()
                }
            }
        }
    }))
    .unwrap_or_default()
}

#[tauri::command]
async fn get_mcp_clients_status(
    state: State<'_, AppState>,
) -> Result<Vec<mcp_installer::McpClientStatus>, String> {
    let port = state.settings.read().mcp_port;
    tokio::task::spawn_blocking(move || mcp_installer::inspect_mcp_clients(port))
        .await
        .map_err(|e| format!("MCP status worker error: {e}"))
}

#[tauri::command]
async fn install_mcp_client(
    state: State<'_, AppState>,
    client_id: String,
    include_rule: Option<bool>,
) -> Result<mcp_installer::McpInstallResult, String> {
    let (port, was_disabled) = {
        let mut s = state.settings.write();
        let was_off = !s.mcp_enabled;
        if was_off {
            s.mcp_enabled = true;
        }
        (s.mcp_port, was_off)
    };
    if was_disabled {
        sync_local_mcp_server(state.inner());
        spawn_save_settings(state.settings.clone());
        let updated = state.settings.read().clone();
        let _ = state
            .events_tx
            .send(HudEvent::SettingsUpdated(Box::new(updated)));
    }

    let with_rule = include_rule.unwrap_or(false);
    tokio::task::spawn_blocking(move || {
        mcp_installer::install_mcp_for_client(&client_id, port, with_rule)
    })
    .await
    .map_err(|e| format!("MCP installer worker error: {e}"))?
}

#[tauri::command]
async fn uninstall_mcp_client(
    state: State<'_, AppState>,
    client_id: String,
) -> Result<mcp_installer::McpInstallResult, String> {
    let port = state.settings.read().mcp_port;
    tokio::task::spawn_blocking(move || mcp_installer::uninstall_mcp_for_client(&client_id, port))
        .await
        .map_err(|e| format!("MCP uninstall worker error: {e}"))?
}

#[tauri::command]
async fn set_mcp_rule_enabled(
    state: State<'_, AppState>,
    client_id: String,
    enabled: bool,
) -> Result<mcp_installer::McpInstallResult, String> {
    let port = state.settings.read().mcp_port;
    tokio::task::spawn_blocking(move || {
        mcp_installer::set_mcp_rule_for_client(&client_id, port, enabled)
    })
    .await
    .map_err(|e| format!("MCP rule worker error: {e}"))?
}

// --- Background Loops & Global Hotkeys ---

fn spawn_whisper_preload(state: AppState, delay_startup: bool) {
    let stt_cfg = state.settings.read().stt.clone();
    if stt_cfg.provider != SttProviderKind::LocalWhisper {
        return;
    }

    let slot = state.whisper_preload_task.clone();
    let mut guard = slot.lock();
    if let Some(prev) = guard.take() {
        prev.abort();
    }

    let state_bg = state.clone();
    let events_tx = state.events_tx.clone();
    let handle = tauri::async_runtime::spawn(async move {
        let cfg_for_resolve = stt_cfg.clone();
        let to_download = tokio::task::spawn_blocking(move || {
            let (primary_path, primary_needs_dl, primary_id) =
                resolve_whisper_model_target(&cfg_for_resolve);
            let (stream_path, stream_needs_dl, stream_id) =
                resolve_streaming_whisper_model_target(&cfg_for_resolve);
            let mut list: Vec<String> = Vec::new();
            if stream_needs_dl {
                list.push(stream_id);
            }
            if primary_needs_dl && primary_path != stream_path {
                list.push(primary_id);
            }
            list
        })
        .await
        .unwrap_or_default();

        if delay_startup {
            // Warm the compact streaming model quickly (~150ms after launch) when already
            // downloaded so even an immediate first-start dictation hits a hot Metal state.
            let wait_ms = if to_download.is_empty() { 150 } else { 1500 };
            tokio::time::sleep(std::time::Duration::from_millis(wait_ms)).await;
        }
        for model_id in to_download {
            tracing::info!(model = %model_id, "starting background Whisper model pre-download");
            let tx = events_tx.clone();
            if let Err(err) = perception_download_whisper_model(&model_id, move |p| {
                emit_whisper_download_progress(&tx, p, false);
            })
            .await
            {
                tracing::warn!(model = %model_id, %err, "background Whisper model pre-download failed");
            }
        }
        // Step 1: Pre-warm the fast streaming Whisper model FIRST so Pass 1 of live dictation
        // has 0ms cold-start latency and never blocks behind the ~1.5 GB primary polish model.
        let stream_cfg = stt_cfg.clone();
        let _ = tokio::task::spawn_blocking(move || prewarm_streaming_whisper_model(&stream_cfg))
            .await;

        // Step 2: Ensure lightweight CPU helpers (Silero VAD + Smart Turn v3.2).
        if let Err(err) = ensure_silero_vad_model().await {
            tracing::warn!(%err, "background Silero VAD model setup skipped (falling back to energy VAD)");
        }
        if stt_cfg.ask_auto_send_enabled {
            if let Err(err) = ensure_smart_turn_model().await {
                tracing::warn!(%err, "background Smart Turn v3 model setup skipped (falling back to linguistic scoring)");
            }
        }

        // Step 3: Pre-warm the larger primary polish model ONLY when dictation is idle so it
        // never acquires Whisper's global load lock or contends on Metal during live speech.
        while state_bg.audio.is_recording() || state_bg.live_dictation.lock().is_some() {
            tokio::time::sleep(std::time::Duration::from_millis(400)).await;
        }
        let primary_cfg = stt_cfg.clone();
        let _ = tokio::task::spawn_blocking(move || prewarm_primary_whisper_model(&primary_cfg))
            .await;
    });
    *guard = Some(handle);
}

/// Periodically releases idle heavy Metal models (primary Whisper polish model & embedded Qwen
/// LLM) after 3 minutes of inactivity so always-on RAM stays low without adding any latency during
/// active dictation or Anchor Pill sessions. Compact streaming models (<= 250 MB) stay warm while
/// voice capture is armed.
fn spawn_idle_model_evictor(state: AppState) {
    const CHECK_INTERVAL: std::time::Duration = std::time::Duration::from_secs(30);
    const IDLE_EVICT_AFTER: std::time::Duration = std::time::Duration::from_secs(180);

    tauri::async_runtime::spawn(async move {
        let mut ticker = tokio::time::interval(CHECK_INTERVAL);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        ticker.tick().await; // skip immediate startup tick
        loop {
            ticker.tick().await;
            let keep_fast_streaming = {
                let settings = state.settings.read();
                crate::always_on_voice::should_keep_mic_vad_open(
                    settings.stt.enable_vad,
                    settings.stt.always_on_voice_type,
                    state.always_on_voice_muted.load(Ordering::Relaxed),
                    state.call_mic_active.load(Ordering::Relaxed),
                )
            } || state.live_dictation.lock().is_some()
                || state.anchor_pill_dictation.lock().is_some()
                || state.ask_keyword_listener.lock().is_some();

            let _ = tokio::task::spawn_blocking(move || {
                let _ = evict_idle_whisper_engines(IDLE_EVICT_AFTER, keep_fast_streaming);
                let _ = embedded_llm::evict_idle_embedded_llm_model(IDLE_EVICT_AFTER);
            })
            .await;
        }
    });
}

fn spawn_background_watcher(state: AppState) {
    tauri::async_runtime::spawn(async move {
        let mut trigger_engine = TriggerEngine::default();
        let mut last_privacy_paused = false;

        loop {
            let (dashcam_active, watching, interval_ms) = {
                let s = state.settings.read();
                (
                    s.dashcam.enabled && !s.dashcam.paused,
                    s.watching_enabled,
                    s.watch_interval_ms.clamp(750, 30_000),
                )
            };

            if !dashcam_active && !watching {
                last_privacy_paused = false;
                state.watcher_notify.notified().await;
                continue;
            }

            tokio::select! {
                _ = tokio::time::sleep(std::time::Duration::from_millis(interval_ms)) => {}
                _ = state.watcher_notify.notified() => {
                    continue;
                }
            }

            // Re-check dashcam / watching after sleep so pausing mid-sleep never triggers capture/LLM.
            let (still_capturing, still_watching, rules, use_watcher_model, watcher_model) = {
                let s = state.settings.read();
                let dc = s.dashcam.enabled && !s.dashcam.paused;
                if !dc && !s.watching_enabled {
                    (false, false, Vec::new(), false, s.watcher_model.clone())
                } else {
                    (
                        true,
                        s.watching_enabled,
                        s.trigger_rules.clone(),
                        s.use_watcher_model,
                        s.watcher_model.clone(),
                    )
                }
            };
            if !still_capturing {
                last_privacy_paused = false;
                continue;
            }

            let state_cap = state.clone();
            let res = tokio::task::spawn_blocking(move || collect_now(&state_cap, false)).await;
            let Ok(Ok((snapshot, frame, changed))) = res else {
                continue;
            };

            {
                let s = state.settings.read();
                if !(s.dashcam.enabled && !s.dashcam.paused) && !s.watching_enabled {
                    last_privacy_paused = false;
                    continue;
                }
            }

            if snapshot.redacted != last_privacy_paused {
                last_privacy_paused = snapshot.redacted;
                let click_through = state.settings.read().click_through;
                let _ = state.events_tx.send(HudEvent::WatcherStateChanged {
                    watching: still_watching,
                    click_through,
                    paused_for_privacy: snapshot.redacted,
                });
            }

            // Trigger rules only fire when proactive Watching is explicitly enabled;
            // always-on Dashcam capture stays silent and zero-LLM-cost.
            if !still_watching || !changed || snapshot.redacted {
                continue;
            }

            let now = Utc::now();
            let matches = trigger_engine.evaluate(&snapshot, &rules, now);
            let mut cached_frame_b64: Option<Option<String>> = None;
            let frame_mime = frame
                .as_ref()
                .map(|f| f.mime_type.clone())
                .unwrap_or_else(|| "image/jpeg".to_string());

            for m in matches {
                let mut should_fire = true;
                if m.needs_watcher_llm {
                    if !use_watcher_model {
                        should_fire = false;
                    } else {
                        if cached_frame_b64.is_none() {
                            let b64 = if let Some(f) = frame.clone() {
                                tokio::task::spawn_blocking(move || f.to_base64())
                                    .await
                                    .ok()
                            } else {
                                None
                            };
                            cached_frame_b64 = Some(b64);
                        }
                        let watcher_prompt = m.rule.watcher_prompt.clone().unwrap_or_else(|| {
                            "Reply YES if something actionable or a new question appeared on screen; otherwise NO.".to_string()
                        });
                        let msg = VisionMessage {
                            system_prompt: "You are an ultra-concise screen-change classifier. Reply only YES or NO followed by a 1-sentence reason.".to_string(),
                            user_text: format!(
                                "{watcher_prompt}\n\n[Screen Context]\n{}",
                                snapshot.combined_text
                            ),
                            image_base64: cached_frame_b64.as_ref().and_then(|o| o.clone()),
                            image_mime: frame_mime.clone(),
                        };
                        let key = state.secrets.get_for_provider(&watcher_model.provider);
                        match complete_once(&watcher_model, key.as_deref(), &msg).await {
                            Ok(reply) => {
                                should_fire = reply.trim().to_uppercase().starts_with("YES");
                            }
                            Err(err) => {
                                tracing::warn!(%err, "Tier 1 watcher model failed; skipping trigger");
                                should_fire = false;
                            }
                        }
                    }
                }

                if !should_fire || !state.settings.read().watching_enabled {
                    continue;
                }

                trigger_engine.mark_fired(&m.rule.id, now);
                let _ = state.events_tx.send(HudEvent::TriggerFired {
                    rule_id: m.rule.id.clone(),
                    rule_name: m.rule.name.clone(),
                    snapshot_id: snapshot.id,
                    reason: m.reason.clone(),
                });

                if let Some(webhook) = m.rule.webhook_url.as_deref().filter(|s| !s.trim().is_empty()) {
                    let url = webhook.to_string();
                    let mut snap_clone = snapshot.clone();
                    snap_clone.screenshot_thumb_base64 = None;
                    let rule_name = m.rule.name.clone();
                    tauri::async_runtime::spawn(async move {
                        let _ = fire_webhook(
                            &url,
                            json!({
                                "event": "trigger.fired",
                                "rule": rule_name,
                                "snapshot": snap_clone
                            }),
                        )
                        .await;
                    });
                }

                spawn_route_prompt_with_capture(
                    state.clone(),
                    Some(m.rule.action_prompt.clone()),
                    m.rule.preset_id.clone(),
                    m.rule.target_override.clone(),
                    Some(format!("Trigger: {}", m.rule.name)),
                    format!("trigger:{}", m.rule.id),
                    Some((snapshot.clone(), frame.clone())),
                    Vec::new(),
                    None,
                );
                // Fire at most one primary-LLM trigger per tick so rule #2 never aborts rule #1's stream.
                break;
            }
        }
    });
}

fn spawn_audio_level_poller(state: AppState) {
    tauri::async_runtime::spawn(async move {
        let mut tick: u64 = 0;
        let mut last_sys_status_msg: Option<String> = None;
        let mut was_reconnecting = false;
        let mut last_voice_level: f32 = -1.0;
        let mut last_call_level: f32 = -1.0;
        let mut last_call_mic = false;
        let mut last_call_auto = false;
        loop {
            let recording =
                state.audio.is_recording() && !state.voice_stopping.load(Ordering::Relaxed);
            let sys_session_active = state.is_any_system_audio_session_active();
            if !recording && !sys_session_active {
                last_sys_status_msg = None;
                was_reconnecting = false;
                last_voice_level = -1.0;
                last_call_level = -1.0;
                state.audio.set_external_sys_rms(0.0);
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                continue;
            }

            tokio::time::sleep(std::time::Duration::from_millis(65)).await;
            tick = tick.wrapping_add(1);
            if state.audio.is_recording() && !state.voice_stopping.load(Ordering::Relaxed) {
                let level = state.audio.current_level();
                // Skip redundant silent 15 Hz VoiceStateChanged IPC events during quiet pauses.
                if (level - last_voice_level).abs() >= 0.01 {
                    last_voice_level = level;
                    if state.anchor_pill_dictation.lock().is_some() {
                        if let Some(app) = state.app_handle.lock().clone() {
                            crate::anchor_pill::emit_anchor_voice(
                                &app,
                                &crate::anchor_pill::AnchorPillVoicePayload {
                                    state: "listening".to_string(),
                                    level: Some(level),
                                    partial_text: None,
                                    final_text: None,
                                    message: None,
                                },
                            );
                        }
                    } else {
                        let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                            state: VoiceState::Listening,
                            level,
                            message: None,
                        });
                    }
                }
            } else {
                last_voice_level = -1.0;
            }
            if tick.is_multiple_of(2) && state.is_any_system_audio_session_active() {
                let sys_status = state.sys_audio.status();
                let mic_on = state.call_mic_active.load(Ordering::Relaxed);
                let auto_on = state.call_auto_answer.load(Ordering::Relaxed);
                let sys_level = state.sys_audio.current_level();
                // Feed live speaker RMS into mic VAD for dynamic acoustic ducking.
                state
                    .audio
                    .set_external_sys_rms(if mic_on { sys_level } else { 0.0 });
                let level = sys_level.max(if mic_on { state.audio.current_level() } else { 0.0 });

                let status_msg = if let Some((attempt, max_attempts)) = sys_status.reconnecting {
                    was_reconnecting = true;
                    Some(format!(
                        "Reconnecting system audio ({attempt}/{max_attempts})..."
                    ))
                } else if !sys_status.active {
                    was_reconnecting = false;
                    let detail = sys_status
                        .last_error
                        .as_deref()
                        .unwrap_or("system audio stream stopped");
                    Some(format!(
                        "Call audio error: {detail} — re-toggle Record mode to resume"
                    ))
                } else if was_reconnecting {
                    was_reconnecting = false;
                    Some("System audio reconnected".to_string())
                } else {
                    None
                };

                let status_changed = status_msg.is_some() && status_msg != last_sys_status_msg;
                if status_msg.is_none() {
                    last_sys_status_msg = None;
                } else if status_changed {
                    last_sys_status_msg = status_msg.clone();
                }

                // Skip redundant silent CallStateChanged IPC emits when level & flags haven't changed.
                if status_changed
                    || (level - last_call_level).abs() >= 0.01
                    || mic_on != last_call_mic
                    || auto_on != last_call_auto
                {
                    last_call_level = level;
                    last_call_mic = mic_on;
                    last_call_auto = auto_on;
                    emit_call_state(
                        &state,
                        level,
                        if status_changed { status_msg } else { None },
                    );
                }
            }
        }
    });
}

fn spawn_focused_window_poller(state: AppState) {
    struct PendingContextLog {
        window: shared_types::ActiveWindowInfo,
        ctx_key: String,
        trigger: String,
        clicked_label: Option<String>,
        ready_at: tokio::time::Instant,
    }

    type FocusedWindowKey = (
        Option<u32>,
        String,
        String,
        Option<String>,
        Option<String>,
        bool,
    );

    tauri::async_runtime::spawn(async move {
        let mut interaction_rx = start_interaction_monitor();
        let mut last_key: Option<FocusedWindowKey> = None;
        let mut last_logged_ctx_key: Option<String> = None;
        let mut last_logged_display: Option<String> = None;
        let mut current_redacted = false;
        let mut last_enricher_id: Option<&'static str> = None;
        let mut pending_log: Option<PendingContextLog> = None;
        let mut recent_trigger: Option<(String, Option<String>, tokio::time::Instant)> = None;
        let mut followup_check_at: Option<tokio::time::Instant> = None;
        let mut run_now = true;

        loop {
            if run_now {
                run_now = false;
                let privacy = state.settings.read().privacy.clone();
                let need_url = !privacy.blocked_url_patterns.is_empty();
                let win_res = tokio::task::spawn_blocking(move || {
                    let win = inspect_focused_window_for_privacy(need_url);
                    let (mut scrubbed, redaction_reason) = scrub_window_if_redacted(win, &privacy);
                    if redaction_reason.is_none() {
                        enrich_granular_context(&mut scrubbed);
                        // Re-check privacy in case AX/URL enrichment discovered a blocked URL.
                        let (rechecked, recheck_reason) =
                            scrub_window_if_redacted(scrubbed, &privacy);
                        (rechecked, recheck_reason)
                    } else {
                        (scrubbed, redaction_reason)
                    }
                })
                .await;

                if let Ok((scrubbed, redaction_reason)) = win_res {
                    if !scrubbed.app_name.trim().is_empty()
                        || !scrubbed.window_title.trim().is_empty()
                    {
                        let now_enricher = matched_context_enricher_id(&scrubbed);
                        if now_enricher.is_some() && now_enricher != last_enricher_id {
                            // Switching INTO an app backed by a cached context enricher adapter:
                            // force-refresh its cached workspace/tab immediately and schedule a
                            // quick follow-up read.
                            invalidate_context_enricher_for(&scrubbed);
                            followup_check_at = Some(
                                tokio::time::Instant::now()
                                    + std::time::Duration::from_millis(420),
                            );
                        }
                        last_enricher_id = now_enricher;
                        let redacted = redaction_reason.is_some();
                        current_redacted = redacted;
                        state.audio.set_dev_ring_privacy_paused(redacted);
                        let key = (
                            scrubbed.pid,
                            scrubbed.app_name.clone(),
                            scrubbed.window_title.clone(),
                            scrubbed.context_label.clone(),
                            scrubbed.context_key.clone(),
                            redacted,
                        );
                        if last_key.as_ref() != Some(&key) {
                            *state.focused_window.write() = Some(scrubbed.clone());
                            if !redacted && scrubbed.pid != Some(std::process::id()) {
                                let now_ms = state.app_boot_instant.elapsed().as_millis() as u64;
                                state.recent_windows.lock().record(scrubbed.clone(), now_ms);
                            }
                            let _ = state.events_tx.send(HudEvent::FocusedWindowChanged {
                                window: scrubbed.clone(),
                                redacted,
                                redaction_reason,
                            });
                            crate::anchor_pill::on_focused_window_changed(
                                &state,
                                &scrubbed,
                                redacted,
                            );
                            last_key = Some(key);

                            // Stage a dwell-debounced Activity Log entry on non-redacted context switches.
                            if !redacted {
                                let ctx_key = scrubbed
                                    .context_key
                                    .clone()
                                    .unwrap_or_else(|| {
                                        format!("app:{}", scrubbed.app_name.trim().to_lowercase())
                                    });
                                let display = format_window_context_display(&scrubbed);
                                if last_logged_ctx_key.is_none() {
                                    // Baseline initial startup window without creating a fake switch card.
                                    last_logged_ctx_key = Some(ctx_key);
                                    last_logged_display = Some(display);
                                } else if last_logged_ctx_key.as_deref() != Some(ctx_key.as_str()) {
                                    let now = tokio::time::Instant::now();
                                    let (trigger, clicked_label) = recent_trigger
                                        .as_ref()
                                        .filter(|(_, _, ts)| {
                                            now.saturating_duration_since(*ts)
                                                <= std::time::Duration::from_secs(2)
                                        })
                                        .map(|(t, lbl, _)| (t.clone(), lbl.clone()))
                                        .unwrap_or_else(|| ("focus".to_string(), None));
                                    pending_log = Some(PendingContextLog {
                                        window: scrubbed,
                                        ctx_key,
                                        trigger,
                                        clicked_label,
                                        ready_at: now + std::time::Duration::from_millis(650),
                                    });
                                } else {
                                    // Returned to the already-logged context before dwell completed.
                                    pending_log = None;
                                }
                            } else {
                                pending_log = None;
                            }
                        }
                    }
                }
            }

            let now = tokio::time::Instant::now();
            if let Some(ref pending) = pending_log {
                if now >= pending.ready_at {
                    let pending = pending_log.take().unwrap();
                    let next_display = format_window_context_display(&pending.window);
                    if last_logged_ctx_key.as_deref() != Some(pending.ctx_key.as_str()) {
                        // Always persist click/window switches to `activity-log.jsonl` for full
                        // workflow trajectory capture, but only show cards in the Activity Log UI
                        // when enabled in Settings (and never while Record mode is active).
                        let show_in_ui = state
                            .settings
                            .read()
                            .show_context_switches_in_activity_log;
                        state.record_context_switch_card(
                            &pending.window,
                            &pending.trigger,
                            pending.clicked_label.as_deref(),
                            last_logged_display.as_deref(),
                            show_in_ui,
                        );
                        last_logged_ctx_key = Some(pending.ctx_key);
                        last_logged_display = Some(next_display);
                    }
                }
            }

            let next_poll = now + std::time::Duration::from_millis(600);
            let mut next_wake = next_poll;
            if let Some(ref pending) = pending_log {
                if pending.ready_at < next_wake {
                    next_wake = pending.ready_at;
                }
            }
            if let Some(fu) = followup_check_at {
                if fu < next_wake {
                    next_wake = fu;
                }
            }

            tokio::select! {
                maybe_ev = interaction_rx.recv() => {
                    if let Some(mut ev) = maybe_ev {
                        // Coalesce burst events already queued so rapid double-clicks trigger once.
                        while let Ok(newer) = interaction_rx.try_recv() {
                            ev = newer;
                        }
                        let ev_now = tokio::time::Instant::now();
                        let focused_snapshot = state.focused_window.read().clone();

                        match ev.kind {
                            InteractionKind::Click => {
                                let clicked_label = if !current_redacted {
                                    tokio::task::spawn_blocking(move || {
                                        inspect_clicked_element(ev.x, ev.y).and_then(|c| c.label)
                                    })
                                    .await
                                    .ok()
                                    .flatten()
                                } else {
                                    None
                                };
                                recent_trigger = Some(("click".to_string(), clicked_label, ev_now));
                                // Give the target app ~110ms to apply the click (switch worktree/tab)
                                // before inspecting focused context, and force-refresh any matching adapter cache.
                                tokio::time::sleep(std::time::Duration::from_millis(110)).await;
                                if let Some(ref w) = focused_snapshot {
                                    invalidate_context_enricher_for(w);
                                }
                                followup_check_at = Some(
                                    tokio::time::Instant::now()
                                        + std::time::Duration::from_millis(420),
                                );
                                run_now = true;
                            }
                            InteractionKind::AppSwitch => {
                                recent_trigger = Some(("app_switch".to_string(), None, ev_now));
                                tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                                if let Some(ref w) = focused_snapshot {
                                    invalidate_context_enricher_for(w);
                                }
                                followup_check_at = Some(
                                    tokio::time::Instant::now()
                                        + std::time::Duration::from_millis(420),
                                );
                                run_now = true;
                            }
                            InteractionKind::Shortcut => {
                                recent_trigger = Some(("shortcut".to_string(), None, ev_now));
                                tokio::time::sleep(std::time::Duration::from_millis(110)).await;
                                if let Some(ref w) = focused_snapshot {
                                    invalidate_context_enricher_for(w);
                                }
                                followup_check_at = Some(
                                    tokio::time::Instant::now()
                                        + std::time::Duration::from_millis(420),
                                );
                                run_now = true;
                            }
                            InteractionKind::MouseUp => {
                                crate::anchor_pill::on_mouse_up(
                                    &state,
                                    ev.x,
                                    ev.y,
                                    current_redacted,
                                );
                            }
                            InteractionKind::RightClick => {
                                crate::anchor_pill::on_right_click(
                                    &state,
                                    ev.x,
                                    ev.y,
                                    current_redacted,
                                );
                            }
                        }
                    } else {
                        tokio::time::sleep_until(next_wake).await;
                        run_now = true;
                    }
                }
                _ = tokio::time::sleep_until(next_wake) => {
                    let woke_at = tokio::time::Instant::now();
                    if followup_check_at.map(|fu| woke_at >= fu).unwrap_or(false) {
                        followup_check_at = None;
                        run_now = true;
                    } else if woke_at >= next_poll {
                        run_now = true;
                    }
                }
            }
        }
    });
}

fn build_tray_menu(app: &AppHandle) -> tauri::Result<tauri::menu::Menu<tauri::Wry>> {
    let toggle_hud = MenuItemBuilder::with_id("toggle_hud", "Show / Hide HUD").build(app)?;
    let toggle_voice_mute =
        MenuItemBuilder::with_id("toggle_voice_mute", "Mute / Unmute Dictation")
            .build(app)?;
    let capture_ask = MenuItemBuilder::with_id("capture_ask", "Capture & Ask").build(app)?;
    let toggle_watch =
        MenuItemBuilder::with_id("toggle_watch", "Toggle Continuous Watching").build(app)?;
    let toggle_anchor_pill =
        MenuItemBuilder::with_id("toggle_anchor_pill", "Toggle Anchor Pill").build(app)?;
    let toggle_stealth =
        MenuItemBuilder::with_id("toggle_stealth", "Toggle Stealth (Hide from Screen Share)")
            .build(app)?;
    let toggle_click_through =
        MenuItemBuilder::with_id("toggle_click_through", "Toggle Click-Through").build(app)?;
    let quit = MenuItemBuilder::with_id("quit", "Quit Computer HUD").build(app)?;
    MenuBuilder::new(app)
        .item(&toggle_hud)
        .item(&toggle_voice_mute)
        .item(&capture_ask)
        .item(&toggle_anchor_pill)
        .item(&toggle_watch)
        .item(&toggle_stealth)
        .item(&toggle_click_through)
        .separator()
        .item(&quit)
        .build()
}

fn setup_tray_and_hotkeys(app: &AppHandle, state: AppState) {
    // 1. System Tray menu so the HUD can always be recovered or toggled even in click-through mode
    if let Ok(menu) = build_tray_menu(app) {
        let st_menu = state.clone();
        let mut builder = TrayIconBuilder::with_id(MAIN_TRAY_ID)
            .menu(&menu)
            .tooltip("Computer HUD")
            .on_menu_event(move |app_handle, event| match event.id().as_ref() {
                "toggle_hud" => toggle_window_visibility(app_handle),
                "toggle_voice_mute" => {
                    let st_mute = st_menu.clone();
                    tauri::async_runtime::spawn(async move {
                        let next = !st_mute.always_on_voice_muted.load(Ordering::Relaxed);
                        if let Err(err) =
                            crate::always_on_voice::set_always_on_voice_muted_internal(
                                &st_mute, next,
                            )
                            .await
                        {
                            tracing::warn!(%err, "tray always-on voice mute toggle failed");
                        }
                    });
                }
                "capture_ask" => spawn_route_prompt(
                    st_menu.clone(),
                    None,
                    None,
                    None,
                    None,
                    "tray".to_string(),
                ),
                "toggle_anchor_pill" => {
                    let _ = crate::anchor_pill::toggle_anchor_pill_enabled(&st_menu, app_handle);
                }
                "toggle_watch" => {
                    let cfg = {
                        let mut s = st_menu.settings.write();
                        s.watching_enabled = !s.watching_enabled;
                        s.clone()
                    };
                    spawn_save_settings(st_menu.settings.clone());
                    st_menu.watcher_notify.notify_one();
                    let _ = st_menu.events_tx.send(HudEvent::WatcherStateChanged {
                        watching: cfg.watching_enabled,
                        click_through: cfg.click_through,
                        paused_for_privacy: false,
                    });
                }
                "toggle_stealth" => {
                    let cfg = {
                        let mut s = st_menu.settings.write();
                        s.exclude_from_capture = !s.exclude_from_capture;
                        s.clone()
                    };
                    spawn_save_settings(st_menu.settings.clone());
                    if let Some(win) = app_handle.get_webview_window("main") {
                        apply_window_platform_flags(app_handle, &win, &cfg);
                    }
                    let _ = st_menu
                        .events_tx
                        .send(HudEvent::SettingsUpdated(Box::new(cfg)));
                }
                "toggle_click_through" => {
                    let cfg = {
                        let mut s = st_menu.settings.write();
                        s.click_through = !s.click_through;
                        s.clone()
                    };
                    spawn_save_settings(st_menu.settings.clone());
                    if let Some(win) = app_handle.get_webview_window("main") {
                        let _ = win.set_ignore_cursor_events(cfg.click_through);
                    }
                    let _ = st_menu.events_tx.send(HudEvent::WatcherStateChanged {
                        watching: cfg.watching_enabled,
                        click_through: cfg.click_through,
                        paused_for_privacy: false,
                    });
                }
                "quit" => {
                    shutdown_cleanup(&st_menu);
                    app_handle.exit(0);
                }
                _ => {}
            });

        if let Some(icon) = app.default_window_icon() {
            builder = builder.icon(icon.clone());
        }
        if let Ok(tray) = builder.build(app) {
            let hide_tray = state.settings.read().exclude_from_capture;
            let _ = tray.set_visible(!hide_tray);
        }
    }

    // 2. Global Shortcuts
    register_all_hotkeys(app, state);
}

fn register_all_hotkeys(app: &AppHandle, state: AppState) {
    let hotkeys = state.settings.read().hotkeys.clone();
    register_shortcut(app, &hotkeys.toggle_hud, {
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                toggle_window_visibility(&app_h);
            }
        }
    });

    register_shortcut(app, &hotkeys.capture_and_ask, {
        let st = state.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                show_window(&app_h);
                if is_ask_voice_listening_active(&st) && trigger_send_active_ask_voice(&st) {
                    return;
                }
                spawn_route_prompt(st.clone(), None, None, None, None, "hotkey".to_string());
            }
        }
    });

    register_shortcut(app, &hotkeys.paste_screenshot, {
        let st = state.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                spawn_paste_context(st.clone(), "hotkey".to_string(), None, false, false);
            }
        }
    });

    register_shortcut(app, &hotkeys.mode_input, {
        let st = state.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                show_window(&app_h);
                spawn_switch_hud_mode(st.clone(), "input");
            }
        }
    });

    register_shortcut(app, &hotkeys.mode_ask, {
        let st = state.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                show_window(&app_h);
                spawn_switch_hud_mode(st.clone(), "ask");
            }
        }
    });

    register_shortcut(app, &hotkeys.mode_call, {
        let st = state.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                show_window(&app_h);
                spawn_switch_hud_mode(st.clone(), "call");
            }
        }
    });

    register_shortcut(app, &hotkeys.toggle_shortcut_hints, {
        let st = state.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                show_window(&app_h);
                let _ = st.events_tx.send(HudEvent::ShortcutHintsToggled);
            }
        }
    });

    register_shortcut(app, &hotkeys.push_to_talk, {
        let st = state.clone();
        let app_h = app.clone();
        move |sc_state| match sc_state {
            ShortcutState::Pressed => {
                let is_recording = st.audio.is_recording();
                let is_auto_armed = st
                    .live_dictation
                    .lock()
                    .as_ref()
                    .is_some_and(|s| s.auto_armed);
                let anchor_pill_target = !is_recording
                    && crate::anchor_pill::is_dictation_target_active(&st, Some(&app_h));
                let route_action = if !is_recording && !anchor_pill_target {
                    crate::tools::compute_tool_route_state(&st).voice_hotkey_action
                } else {
                    VoiceHotkeyAction::DictateApp
                };

                // Context-aware voice hotkey routing:
                // - When already recording (manual tap-to-dictate or Always-On auto-armed),
                //   tapping ⌥Space stops & finalizes the active dictation cleanly.
                // - When the Anchor Pill's follow-up text box is open & focused, ⌥Space dictates
                //   straight into the Anchor Pill (never stealing attention to the main HUD).
                // - In a Meeting window (e.g. Zoom) without a manual Dictate override, ⌥Space
                //   toggles the Meeting Mic instead of accidentally typing into the call app.
                // - Otherwise, ⌥Space ALWAYS starts Push-to-Talk / Tap-to-Dictate — even when
                //   Focus-Armed Always-On Voice Type is enabled or muted.
                match resolve_ptt_press_action(
                    is_recording,
                    is_auto_armed,
                    st.ptt_toggle_active.load(Ordering::Relaxed),
                    anchor_pill_target,
                    route_action,
                ) {
                    PttPressAction::StopActiveDictation => {
                        st.ptt_toggle_active.store(false, Ordering::Relaxed);
                        *st.ptt_pressed_at.lock() = None;
                        spawn_stop_voice_and_route(st.clone());
                        return;
                    }
                    PttPressAction::IgnoreWhileHeld => {
                        return;
                    }
                    PttPressAction::ToggleMeetingMic => {
                        let st_mic = st.clone();
                        tauri::async_runtime::spawn(async move {
                            if let Err(err) = toggle_call_mic_internal(&st_mic).await {
                                tracing::warn!(%err, "context-aware ⌥Space meeting mic toggle failed");
                            }
                        });
                        return;
                    }
                    PttPressAction::StartDictation => {}
                }
                if st
                    .ptt_start_in_flight
                    .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                    .is_err()
                {
                    return;
                }
                // Record press timestamp & bump session generation immediately BEFORE showing the
                // HUD or starting CoreAudio so shortcut thread never blocks and hold vs tap timing stays exact.
                let pressed_at = std::time::Instant::now();
                *st.ptt_pressed_at.lock() = Some(pressed_at);
                st.ptt_toggle_active.store(false, Ordering::Relaxed);
                st.ptt_release_pending.store(false, Ordering::SeqCst);
                let my_gen = st.voice_session_gen.fetch_add(1, Ordering::SeqCst) + 1;
                let st_bg = st.clone();
                let app_bg = app_h.clone();
                tauri::async_runtime::spawn(async move {
                    let _start_guard = AtomicBoolResetGuard(st_bg.ptt_start_in_flight.clone());
                    let audio = st_bg.audio.clone();
                    let (start_res, target_win) = tokio::task::spawn_blocking(move || {
                        // Always inspect the current focused window directly (~1ms) so rapid
                        // app switches never paste into a stale 450ms cached window.
                        let mut win = inspect_focused_window_basic();
                        win.focused_element_editable =
                            win.pid.and_then(inspect_focused_element_editable);
                        let res = audio.start();
                        (res, win)
                    })
                    .await
                    .unwrap_or_else(|e| (Err(anyhow::anyhow!("audio worker error: {e}")), Default::default()));

                    // Hold `_start_guard` through `maybe_start_live_dictation` so a concurrent
                    // hotkey press or UI click cannot race live session creation.
                    match start_res {
                        Ok(()) => {
                            if st_bg.ptt_release_pending.swap(false, Ordering::SeqCst) {
                                // User finished a hold-release while CoreAudio was still opening.
                                drop(_start_guard);
                                spawn_stop_voice_and_route(st_bg.clone());
                                return;
                            }
                            if st_bg.voice_session_gen.load(Ordering::SeqCst) != my_gen {
                                let audio = st_bg.audio.clone();
                                let _ = tokio::task::spawn_blocking(move || {
                                    let _ = audio.stop_and_take_pcm_16khz();
                                })
                                .await;
                                return;
                            }
                            let route_to_anchor = anchor_pill_target
                                || crate::anchor_pill::is_dictation_target_active(
                                    &st_bg,
                                    Some(&app_bg),
                                );
                            if route_to_anchor {
                                let toggled = st_bg.ptt_toggle_active.load(Ordering::Relaxed);
                                start_anchor_pill_dictation(&st_bg, &app_bg, my_gen, 0, toggled);
                                if st_bg.ptt_release_pending.swap(false, Ordering::SeqCst) {
                                    drop(_start_guard);
                                    spawn_stop_voice_and_route(st_bg.clone());
                                }
                                return;
                            }
                            let ask_app_label = target_win.app_name.trim().to_string();
                            show_window(&app_bg);
                            let live =
                                maybe_start_live_dictation(&st_bg, Some(target_win.clone()), false, false);
                            if !live {
                                maybe_start_ask_keyword_listener(
                                    &st_bg,
                                    my_gen,
                                    Some(target_win),
                                );
                            }
                            if st_bg.ptt_release_pending.swap(false, Ordering::SeqCst) {
                                drop(_start_guard);
                                spawn_stop_voice_and_route(st_bg.clone());
                                return;
                            }
                            let toggled = st_bg.ptt_toggle_active.load(Ordering::Relaxed);
                            let (stt_cfg, hotkeys) = {
                                let s = st_bg.settings.read();
                                (s.stt.clone(), s.hotkeys.clone())
                            };
                            let _ = st_bg.events_tx.send(HudEvent::VoiceStateChanged {
                                state: VoiceState::Listening,
                                level: 0.0,
                                message: Some(if live {
                                    if toggled {
                                        "Live dictating — tap ⌥Space to stop".to_string()
                                    } else {
                                        "Live dictating — tap ⌥Space again (or release hold) to stop"
                                            .to_string()
                                    }
                                } else {
                                    format_ask_listening_message(
                                        &stt_cfg,
                                        &hotkeys,
                                        &ask_app_label,
                                        toggled,
                                        false,
                                    )
                                }),
                            });
                        }
                        Err(err) => {
                            *st_bg.ptt_pressed_at.lock() = None;
                            st_bg.ptt_toggle_active.store(false, Ordering::Relaxed);
                            st_bg.ptt_release_pending.store(false, Ordering::SeqCst);
                            if anchor_pill_target {
                                crate::anchor_pill::emit_anchor_voice(
                                    &app_bg,
                                    &crate::anchor_pill::AnchorPillVoicePayload {
                                        state: "error".to_string(),
                                        level: Some(0.0),
                                        partial_text: None,
                                        final_text: None,
                                        message: Some(format!("Mic unavailable: {err}")),
                                    },
                                );
                            } else {
                                let _ = st_bg.events_tx.send(HudEvent::VoiceStateChanged {
                                    state: VoiceState::Error,
                                    level: 0.0,
                                    message: Some(format!("Mic unavailable: {err}")),
                                });
                            }
                        }
                    }
                });
            }
            ShortcutState::Released => {
                let pressed_at = st.ptt_pressed_at.lock().take();
                let Some(t0) = pressed_at else {
                    return;
                };
                // Quick tap (< 350ms) latches hands-free toggle mode; longer hold acts as push-to-talk.
                if t0.elapsed() < std::time::Duration::from_millis(350) {
                    st.ptt_toggle_active.store(true, Ordering::Relaxed);
                    if st.audio.is_recording() {
                        if st.anchor_pill_dictation.lock().is_some() {
                            crate::anchor_pill::emit_anchor_voice(
                                &app_h,
                                &crate::anchor_pill::AnchorPillVoicePayload {
                                    state: "listening".to_string(),
                                    level: None,
                                    partial_text: None,
                                    final_text: None,
                                    message: Some("Listening — tap ⌥Space or mic to stop".to_string()),
                                },
                            );
                            return;
                        }
                        let is_live = st.live_dictation.lock().is_some();
                        let (stt_cfg, hotkeys) = {
                            let s = st.settings.read();
                            (s.stt.clone(), s.hotkeys.clone())
                        };
                        let ask_app_label = st
                            .focused_window
                            .read()
                            .as_ref()
                            .map(|w| w.app_name.trim().to_string())
                            .unwrap_or_default();
                        let _ = st.events_tx.send(HudEvent::VoiceStateChanged {
                            state: VoiceState::Listening,
                            level: 0.0,
                            message: Some(if is_live {
                                "Live dictating — tap ⌥Space to stop".to_string()
                            } else {
                                format_ask_listening_message(
                                    &stt_cfg,
                                    &hotkeys,
                                    &ask_app_label,
                                    true,
                                    false,
                                )
                            }),
                        });
                    }
                } else {
                    st.ptt_toggle_active.store(false, Ordering::Relaxed);
                    if st.ptt_start_in_flight.load(Ordering::SeqCst) {
                        st.ptt_release_pending.store(true, Ordering::SeqCst);
                    } else {
                        spawn_stop_voice_and_route(st.clone());
                    }
                }
            }
        }
    });

    register_shortcut(app, &hotkeys.toggle_click_through, {
        let st = state.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                let cfg = {
                    let mut s = st.settings.write();
                    s.click_through = !s.click_through;
                    s.clone()
                };
                spawn_save_settings(st.settings.clone());
                if let Some(win) = app_h.get_webview_window("main") {
                    let _ = win.set_ignore_cursor_events(cfg.click_through);
                }
                let _ = st.events_tx.send(HudEvent::WatcherStateChanged {
                    watching: cfg.watching_enabled,
                    click_through: cfg.click_through,
                    paused_for_privacy: false,
                });
            }
        }
    });

    register_shortcut(app, &hotkeys.toggle_watching, {
        let st = state.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                let cfg = {
                    let mut s = st.settings.write();
                    s.watching_enabled = !s.watching_enabled;
                    s.clone()
                };
                spawn_save_settings(st.settings.clone());
                st.watcher_notify.notify_one();
                let _ = st.events_tx.send(HudEvent::WatcherStateChanged {
                    watching: cfg.watching_enabled,
                    click_through: cfg.click_through,
                    paused_for_privacy: false,
                });
            }
        }
    });

    register_shortcut(app, &hotkeys.flag_issue, {
        let st = state.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                let st_bg = st.clone();
                tauri::async_runtime::spawn(async move {
                    if let Err(err) = crate::voice_flag::toggle_voice_flag_capture(
                        st_bg,
                        "hotkey",
                        None,
                        None,
                    )
                    .await
                    {
                        tracing::warn!(%err, "failed to toggle voice flag capture via hotkey");
                    }
                });
            }
        }
    });

    register_shortcut(app, &hotkeys.toggle_stealth, {
        let st = state.clone();
        let app_h = app.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                let cfg = {
                    let mut s = st.settings.write();
                    s.exclude_from_capture = !s.exclude_from_capture;
                    s.clone()
                };
                spawn_save_settings(st.settings.clone());
                if let Some(win) = app_h.get_webview_window("main") {
                    apply_window_platform_flags(&app_h, &win, &cfg);
                }
                let _ = st
                    .events_tx
                    .send(HudEvent::SettingsUpdated(Box::new(cfg)));
            }
        }
    });

    register_shortcut(app, &hotkeys.toggle_voice_mute, {
        let st = state.clone();
        move |sc_state| {
            if sc_state == ShortcutState::Pressed {
                let st_mute = st.clone();
                tauri::async_runtime::spawn(async move {
                    let next = !st_mute.always_on_voice_muted.load(Ordering::Relaxed);
                    if let Err(err) =
                        crate::always_on_voice::set_always_on_voice_muted_internal(&st_mute, next)
                            .await
                    {
                        tracing::warn!(%err, "hotkey always-on voice mute toggle failed");
                    }
                });
            }
        }
    });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PttPressAction {
    StartDictation,
    StopActiveDictation,
    ToggleMeetingMic,
    IgnoreWhileHeld,
}

fn resolve_ptt_press_action(
    is_recording: bool,
    is_auto_armed: bool,
    ptt_toggle_active: bool,
    anchor_pill_target: bool,
    route_action: VoiceHotkeyAction,
) -> PttPressAction {
    if is_recording {
        if is_auto_armed || ptt_toggle_active {
            return PttPressAction::StopActiveDictation;
        }
        return PttPressAction::IgnoreWhileHeld;
    }
    if !anchor_pill_target && route_action == VoiceHotkeyAction::ToggleMeetingMic {
        return PttPressAction::ToggleMeetingMic;
    }
    PttPressAction::StartDictation
}

fn spawn_switch_hud_mode(state: AppState, mode: &'static str) {
    tauri::async_runtime::spawn(async move {
        if let Err(err) = switch_hud_mode_internal(&state, mode).await {
            tracing::warn!(mode, %err, "failed to switch HUD mode via hotkey");
        }
    });
}

fn register_shortcut<F>(app: &AppHandle, spec: &str, handler: F)
where
    F: Fn(ShortcutState) + Send + Sync + 'static,
{
    let Ok(shortcut) = spec.parse::<Shortcut>() else {
        tracing::warn!(spec, "invalid global shortcut specification");
        return;
    };
    if let Err(err) = app
        .global_shortcut()
        .on_shortcut(shortcut, move |_app, _shortcut, event| {
            handler(event.state());
        })
    {
        tracing::warn!(spec, %err, "failed to register global shortcut");
    }
}

fn toggle_window_visibility(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        if win.is_visible().unwrap_or(false) {
            let _ = win.hide();
        } else {
            let _ = win.show();
            if let Some(st) = app.try_state::<AppState>() {
                let cfg = st.settings.read().clone();
                apply_window_platform_flags(app, &win, &cfg);
            }
        }
    }
}

fn show_window(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let was_hidden = !win.is_visible().unwrap_or(false);
        if was_hidden {
            let _ = win.show();
        }
        if let Some(st) = app.try_state::<AppState>() {
            let cfg = st.settings.read().clone();
            apply_window_platform_flags(app, &win, &cfg);
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::util::SubscriberInitExt;

    let _ = tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
            // Keep terminal + Dev Flight Recorder logs clean and scannable by default:
            // suppress per-chunk whisper.cpp / Silero VAD / ggml Metal C logs and chatty
            // third-party crates. Opt in to verbose pass-by-pass logs with RUST_LOG.
            "info,whisper_rs=warn,whisper_rs::ggml_logging_hook=error,ort=warn,hyper=warn,h2=warn,reqwest=warn,rustls=warn"
                .into()
        }))
        .with(tracing_subscriber::fmt::layer().compact())
        .with(LogRingLayer)
        .try_init();

    // Register pluggable external app context enrichers (e.g. Orca) with `perception`.
    register_default_context_enrichers();

    let secrets = SecretStore;
    let settings = load_settings(&secrets);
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
        .join("computer-hud");
    let voiceprints = Arc::new(VoiceprintStore::new(&voiceprints_dir));
    let call_embedder = Arc::new(HybridSpeakerEmbedder::init());
    let mut initial_diarizer = SpeakerClusterer::new(
        call_embedder.backend_id(),
        call_embedder.default_threshold(),
        8,
    );
    initial_diarizer.load_saved_voiceprints(voiceprints.load_all());

    let persistent_store = ContextStore::open_persistent_default().unwrap_or_else(|err| {
        tracing::warn!(%err, "failed to open persistent SQLite Dashcam store; falling back to in-memory");
        ContextStore::default()
    });

    let initial_clips_dir = settings.dashcam.clips_dir.clone();
    let app_state = AppState {
        settings: Arc::new(RwLock::new(settings)),
        store: Arc::new(persistent_store),
        voice_dataset: Arc::new(VoiceDatasetStore::default()),
        cards: Arc::new(RwLock::new(Vec::new())),
        secrets,
        audio: AudioRecorderHandle::spawn(),
        sys_audio: SystemAudioHandle::spawn(),
        call_mode_active: Arc::new(AtomicBool::new(false)),
        dashcam_sys_audio_active: Arc::new(AtomicBool::new(false)),
        tool_sys_audio_lease_active: Arc::new(AtomicBool::new(false)),
        call_mic_active: Arc::new(AtomicBool::new(false)),
        call_auto_answer: Arc::new(AtomicBool::new(false)),
        always_on_voice_muted: Arc::new(AtomicBool::new(false)),
        call_mic_draining_until_epoch: Arc::new(AtomicU64::new(0)),
        call_session: Arc::new(Mutex::new(CallSessionTracker::new())),
        call_echo_dedup: Arc::new(Mutex::new(EchoDeduplicator::default())),
        call_embedder,
        call_diarizer: Arc::new(Mutex::new(initial_diarizer)),
        voiceprints,
        app_boot_instant: std::time::Instant::now(),
        last_call_ai_at: Arc::new(Mutex::new(None)),
        call_words_since_ai: Arc::new(AtomicUsize::new(0)),
        call_final_inflight: Arc::new(AtomicUsize::new(0)),
        call_interim_abort: Arc::new(AtomicBool::new(false)),
        last_finalized_sys_epoch: Arc::new(AtomicU64::new(0)),
        last_finalized_mic_epoch: Arc::new(AtomicU64::new(0)),
        events_tx,
        mcp_token,
        mcp_token_path,
        mcp_server_task: Arc::new(Mutex::new(None)),
        mcp_clips_dir: Arc::new(RwLock::new(initial_clips_dir)),
        active_stream_task: Arc::new(Mutex::new(None)),
        call_inspect_task: Arc::new(Mutex::new(None)),
        focused_window: Arc::new(RwLock::new(None)),
        recent_windows: Arc::new(Mutex::new(RecentWindowBuffer::new(6))),
        sent_context_tracker: Arc::new(Mutex::new(SentContextTracker::default())),
        hud_focused: Arc::new(AtomicBool::new(false)),
        last_system_speech_at: Arc::new(Mutex::new(None)),
        tool_overrides: Arc::new(RwLock::new(ToolOverrides::default())),
        tool_registry: Arc::new(hud_sdk::ToolRegistry::new(
            crate::tools::extensibility::default_tools_dir(),
        )),
        tool_tokens: Arc::new(hud_sdk::ToolTokenStore::new()),
        transcription_leases: Arc::new(hud_sdk::TranscriptionLeaseManager::new()),
        tool_supervisor: Arc::new(crate::tools::extensibility::ToolProcessSupervisor::new()),
        live_dictation: Arc::new(Mutex::new(None)),
        ask_keyword_listener: Arc::new(Mutex::new(None)),
        anchor_pill_dictation: Arc::new(Mutex::new(None)),
        recent_dictation_repros: Arc::new(Mutex::new(Vec::new())),
        ptt_pressed_at: Arc::new(Mutex::new(None)),
        ptt_toggle_active: Arc::new(AtomicBool::new(false)),
        ptt_start_in_flight: Arc::new(AtomicBool::new(false)),
        ptt_release_pending: Arc::new(AtomicBool::new(false)),
        mode_lock: Arc::new(tokio::sync::Mutex::new(())),
        voice_session_gen: Arc::new(AtomicU64::new(0)),
        manual_context_session_gen: Arc::new(AtomicU64::new(0)),
        voice_stopping: Arc::new(AtomicBool::new(false)),
        watcher_notify: Arc::new(tokio::sync::Notify::new()),
        whisper_preload_task: Arc::new(Mutex::new(None)),
        activity_log_tx: spawn_activity_log_writer(),
        app_handle: Arc::new(Mutex::new(None)),
        armed_ask_send_shortcut: Arc::new(Mutex::new(None)),
        armed_cancel_auto_send_shortcut: Arc::new(Mutex::new(None)),
        anchor_pill: Arc::new(Mutex::new(crate::anchor_pill::AnchorPillRuntime::default())),
        voice_flag: Arc::new(Mutex::new(None)),
    };

    let setup_state = app_state.clone();
    let exit_state = app_state.clone();

    tauri::Builder::default()
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .plugin(tauri_plugin_clipboard_manager::init())
        .plugin(tauri_plugin_opener::init())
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

            // Start embedded local MCP + WebSocket server (dynamically managed via `sync_local_mcp_server`)
            sync_local_mcp_server(&setup_state);
            crate::tools::extensibility::init_tools_on_startup(&setup_state);

            // Start background watcher, audio level poller, VAD consumer, tray, and global shortcuts
            let (input_device, enable_vad, always_on_voice, vad_threshold, enable_dev_ring) = {
                let s = setup_state.settings.read();
                (
                    s.stt.input_device.clone(),
                    s.stt.enable_vad,
                    s.stt.always_on_voice_type,
                    s.stt.vad_threshold,
                    effective_dev_recorder_enabled(&s.dev_recorder),
                )
            };
            let initial_vad_open = crate::always_on_voice::should_keep_mic_vad_open(
                enable_vad,
                always_on_voice,
                false,
                false,
            );
            let _ = setup_state.audio.set_input_device(input_device);
            spawn_background_watcher(setup_state.clone());
            crate::dashcam::spawn_dashcam_pruner(setup_state.clone());
            spawn_audio_level_poller(setup_state.clone());
            spawn_focused_window_poller(setup_state.clone());
            spawn_vad_consumer(setup_state.clone());
            crate::always_on_voice::spawn_always_on_voice_watcher(setup_state.clone());
            spawn_call_audio_consumer(setup_state.clone());
            spawn_call_live_interim_worker(setup_state.clone());
            spawn_whisper_preload(setup_state.clone(), true);
            spawn_idle_model_evictor(setup_state.clone());
            crate::anchor_pill::spawn_embedded_llm_preload(setup_state.clone(), true);
            spawn_speaker_model_ensure(setup_state.clone());
            setup_tray_and_hotkeys(&handle, setup_state.clone());

            // Always apply saved `vad_threshold` to the audio worker so the mic noise gate
            // uses the user's sensitivity setting even when Hands-Free VAD is disabled,
            // and start hybrid Dashcam system audio (mic OFF by default) when enabled.
            let vad_audio = setup_state.audio.clone();
            let restore_state = setup_state.clone();
            tauri::async_runtime::spawn(async move {
                let _ = tokio::task::spawn_blocking(move || {
                    let _ = vad_audio.configure_vad(initial_vad_open, vad_threshold);
                    if enable_dev_ring {
                        let _ = vad_audio.configure_dev_ring(true);
                    }
                })
                .await;
                let perms = check_permissions();
                if perms.screen_recording {
                    if let Err(err) = ensure_dashcam_system_audio(&restore_state).await {
                        tracing::debug!(%err, "dashcam auto system audio deferred");
                    }
                }
            });

            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::Focused(focused) = event {
                if let Some(state) = window.try_state::<AppState>() {
                    if window.label() == "main" {
                        state.hud_focused.store(*focused, Ordering::Relaxed);
                    } else if window.label() == crate::anchor_pill::ANCHOR_PILL_WINDOW_LABEL {
                        crate::anchor_pill::on_anchor_window_focus_changed(
                            state.inner(),
                            *focused,
                        );
                    }
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_bootstrap_state,
            update_settings,
            set_secret_key,
            list_whisper_models,
            list_audio_input_devices,
            download_whisper_model,
            delete_whisper_model,
            get_voice_dataset_stats,
            open_voice_dataset_folder,
            clear_voice_dataset,
            clear_learned_vocabulary,
            submit_voice_correction,
            flag_dictation_drop,
            flag_record_mishear,
            open_dictation_repros_folder,
            flag_dev_issue,
            toggle_voice_flag,
            finish_voice_flag,
            cancel_voice_flag,
            get_dev_recorder_stats,
            open_dev_recorder_folder,
            clear_dev_recorder_clips,
            get_permissions,
            request_os_permission,
            restart_app,
            toggle_stealth,
            verify_stealth,
            set_call_mode,
            toggle_call_mic,
            set_call_auto_answer,
            ask_call_copilot,
            inspect_call_transcript,
            cancel_call_inspect,
            capture_recording_context_snapshot,
            save_call_transcript,
            open_saved_transcript,
            pick_local_path,
            reveal_local_path,
            clear_transcripts,
            rename_call_speaker,
            merge_call_speakers,
            discover_sessions,
            capture_fast_preview_frame,
            capture_preview_now,
            capture_and_ask,
            get_recent_windows,
            copy_agent_brief,
            paste_context_to_app,
            start_voice_recording,
            stop_voice_and_submit,
            send_active_ask_voice,
            cancel_active_auto_send,
            get_smart_turn_status,
            cancel_active_stream,
            dismiss_card,
            clear_cards,
            trigger_card_action,
            get_mcp_config_snippet,
            get_mcp_clients_status,
            install_mcp_client,
            uninstall_mcp_client,
            set_mcp_rule_enabled,
            dashcam::get_dashcam_status,
            dashcam::set_dashcam_paused,
            dashcam::save_dashcam_clip,
            dashcam::start_dashcam_session,
            dashcam::stop_dashcam_session,
            dashcam::open_dashcam_clip,
            tools::get_tool_route_state,
            tools::set_tool_overrides,
            tools::set_voice_app_action,
            always_on_voice::get_always_on_voice_status,
            always_on_voice::set_always_on_voice_muted,
            always_on_voice::toggle_always_on_voice_mute,
            tools::extensibility::list_installed_tools,
            tools::extensibility::reload_installed_tools,
            tools::extensibility::set_tool_enabled,
            tools::extensibility::invoke_custom_tool_action,
            tools::extensibility::open_tools_folder,
            tools::extensibility::create_starter_tool,
            anchor_pill::get_anchor_pill_state,
            anchor_pill::probe_anchor_local_model,
            anchor_pill::list_embedded_llm_models,
            anchor_pill::download_embedded_llm_model,
            anchor_pill::delete_embedded_llm_model,
            anchor_pill::anchor_pill_set_expanded,
            anchor_pill::anchor_pill_set_input_focused,
            anchor_pill::anchor_pill_toggle_dictation,
            anchor_pill::anchor_pill_cancel_dictation,
            anchor_pill::anchor_pill_ask,
            anchor_pill::anchor_pill_dismiss,
            anchor_pill::anchor_pill_send_to_hud,
            my_data::get_my_data_overview,
            my_data::query_my_data_timeline,
            my_data::clear_my_data_store,
            my_data::open_my_data_path,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Computer HUD")
        .run(move |app_handle, event| {
            #[cfg(not(target_os = "macos"))]
            let _ = &app_handle;
            match event {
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
mod tests {
    use super::*;
    use crate::live_dictation::*;
    use chrono::Duration;

    #[test]
    fn detects_call_questions_and_respects_cooldown() {
        assert!(looks_like_call_question("How would you scale this service?"));
        assert!(looks_like_call_question("Can you walk me through your caching strategy"));
        assert!(looks_like_call_question("Tell me about a time you handled an outage"));
        assert!(!looks_like_call_question("Okay sounds good let's move on."));

        let now = Utc::now();
        // Inside 12s cooldown -> false
        assert!(!should_auto_trigger_call_copilot(
            "How would you handle backpressure here?",
            10,
            Some(now - Duration::seconds(5)),
            now
        ));
        // Past cooldown + question -> true
        assert!(should_auto_trigger_call_copilot(
            "How would you handle backpressure here?",
            10,
            Some(now - Duration::seconds(15)),
            now
        ));
        // Long monologue >= 30 words & >= 22s -> true
        assert!(should_auto_trigger_call_copilot(
            "We migrated our billing pipeline to event sourcing last quarter.",
            32,
            Some(now - Duration::seconds(25)),
            now
        ));
    }

    #[test]
    fn formats_focused_paste_payload_cleanly() {
        let out = format_focused_paste_payload("  Fix this null check  ");
        assert_eq!(out, "Fix this null check");
        assert!(!out.contains("[Screen Context"));
    }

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
    fn normalize_base_segment_id_strips_phrase_suffix() {
        assert_eq!(
            normalize_base_segment_id("abc-123:phrase:9f2a"),
            "abc-123"
        );
        assert_eq!(normalize_base_segment_id("abc-123:phrase"), "abc-123");
        assert_eq!(normalize_base_segment_id("abc-123"), "abc-123");
    }

    #[test]
    fn default_hotkeys_all_parse_as_valid_shortcuts() {
        let hk = shared_types::HotkeyConfig::default();
        for spec in [
            hk.toggle_hud.as_str(),
            hk.capture_and_ask.as_str(),
            hk.push_to_talk.as_str(),
            hk.send_ask.as_str(),
            hk.cancel_auto_send.as_str(),
            hk.paste_screenshot.as_str(),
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
        let guard_single = CallFinalGuard::enter(&counter, &abort_flag, true);
        assert!(abort_flag.load(Ordering::SeqCst));
        let guard_dual = CallFinalGuard::enter(&counter, &abort_flag, false);
        drop(guard_single);
        // Still 1 guard active
        assert!(abort_flag.load(Ordering::SeqCst));
        drop(guard_dual);
        // Last guard exited -> MUST clear abort_flag unconditionally
        assert!(!abort_flag.load(Ordering::SeqCst));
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
    fn initial_granular_enrichment_on_same_pid_enriches_in_place_without_splitting_sentence() {
        // Repro from drop-20261224-201511 ("i said cargo clippy" -> split into "cargo" | "Opie..."):
        // Same PID transitioning from None -> Some(key) is first background enrichment, NOT a switch.
        assert_eq!(
            classify_live_context_transition(Some(9354), None, Some(9354), Some("orca:pane-1")),
            LiveContextTransition::EnrichInPlace
        );
        // Transient missing granular key on same PID must not reset or flip state.
        assert_eq!(
            classify_live_context_transition(Some(9354), Some("orca:pane-1"), Some(9354), None),
            LiveContextTransition::Unchanged
        );
        // Same PID + same key is unchanged.
        assert_eq!(
            classify_live_context_transition(
                Some(9354),
                Some("orca:pane-1"),
                Some(9354),
                Some("orca:pane-1")
            ),
            LiveContextTransition::Unchanged
        );
        // Same PID switching between two distinct panes/worktrees IS a genuine context switch.
        assert_eq!(
            classify_live_context_transition(
                Some(9354),
                Some("orca:pane-1"),
                Some(9354),
                Some("orca:pane-2")
            ),
            LiveContextTransition::SwitchContext
        );
        // Switching to a different app/PID is always a genuine context switch, even before enrichment.
        assert_eq!(
            classify_live_context_transition(Some(9354), None, Some(1234), Some("slack:general")),
            LiveContextTransition::SwitchContext
        );
        assert_eq!(
            classify_live_context_transition(Some(9354), None, Some(1234), None),
            LiveContextTransition::SwitchContext
        );
    }

    #[test]
    fn record_conversation_cards_are_isolated_from_activity_log_and_inspect_cards() {
        let auto_card = HudCard::new(
            "Call Copilot · Live Answer",
            Some("What is the latency budget?".into()),
            "Target <150ms.",
            "call:auto",
            HudCardStatus::Done,
        );
        let followup_card = HudCard::new(
            "Call Copilot · gemini",
            Some("What did they say about timelines?".into()),
            "Next Tuesday.",
            "call:manual",
            HudCardStatus::Done,
        );
        let mut legacy_meta_card = HudCard::new(
            "Call Copilot",
            None,
            "Answer",
            "manual",
            HudCardStatus::Done,
        );
        legacy_meta_card.metadata = json!({ "targetMode": "call" });
        let inspect_card = HudCard::new(
            "Explain",
            None,
            "Deep dive",
            "call-inspect:seg-1:explain",
            HudCardStatus::Done,
        );
        let context_switch = HudCard::new(
            "Context Switch",
            None,
            "Switched to Orca",
            "context-switch",
            HudCardStatus::Done,
        );
        let dictation_card = HudCard::new(
            "Dictated to App",
            None,
            "Hello world",
            "live-dictation",
            HudCardStatus::Done,
        );

        assert!(is_record_conversation_card(&auto_card));
        assert!(is_record_conversation_card(&followup_card));
        assert!(is_record_conversation_card(&legacy_meta_card));
        assert!(!is_record_conversation_card(&inspect_card));
        assert!(!is_record_conversation_card(&context_switch));
        assert!(!is_record_conversation_card(&dictation_card));
    }

    #[test]
    fn format_transcript_and_flagged_excerpts_prioritize_recent_lines_and_clean_flags() {
        let segs = vec![
            TranscriptSegment::new(
                TranscriptSpeaker::System,
                TranscriptSource::SystemAudio,
                "Old intro line that should be dropped when cap is tiny".to_string(),
            ),
            TranscriptSegment::new(
                TranscriptSpeaker::User,
                TranscriptSource::Vad,
                "Question about latency".to_string(),
            ),
            TranscriptSegment::new(
                TranscriptSpeaker::System,
                TranscriptSource::SystemAudio,
                "p99 is 45ms".to_string(),
            ),
        ];
        let trimmed = format_transcript_for_prompt(&segs, 60);
        assert!(!trimmed.contains("Old intro line"));
        assert!(trimmed.contains("- **You:** Question about latency"));
        assert!(trimmed.contains("- **Them:** p99 is 45ms"));

        let empty_flags = format_flagged_excerpts(&["   ".to_string(), "".to_string()]);
        assert!(empty_flags.is_none());

        let flags = format_flagged_excerpts(&[
            "Them: p99 is 45ms".to_string(),
            "  ".to_string(),
            "You: Question about latency".to_string(),
        ])
        .expect("should format non-empty flags");
        assert!(flags.contains("1. \"Them: p99 is 45ms\""));
        assert!(flags.contains("2. \"You: Question about latency\""));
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
    fn resolve_call_inspect_define_lens_uses_fast_three_bullet_spec() {
        let define = resolve_call_inspect_lens("define");
        assert_eq!(define.normalized, "define");
        assert_eq!(define.label, "Quick Define");
        assert!(define.fast_text_only);
        assert_eq!(define.context_before, 2);
        assert_eq!(define.context_after, 2);
        assert_eq!(define.max_tokens_cap, Some(280));
        assert!(define.instruction.contains("What it is:"));
        assert!(define.instruction.contains("Why it matters here:"));
        assert!(define.instruction.contains("Natural follow-up:"));

        let explain = resolve_call_inspect_lens("explain");
        assert_eq!(explain.normalized, "explain");
        assert!(!explain.fast_text_only);
        assert_eq!(explain.max_tokens_cap, None);

        let unknown = resolve_call_inspect_lens("unknown-lens");
        assert_eq!(unknown.normalized, "explain");
        assert!(!unknown.fast_text_only);
    }

    #[test]
    fn hands_free_vad_and_live_dictation_coexist_with_dashcam_system_audio() {
        // Dashcam system audio keeps a background call_session active with `call_mic_active = false`.
        // Hands-free VAD must NOT be hijacked into the call transcript unless `call_mic_active = true`
        // or the segment belongs to an explicitly drained call-mic epoch (`epoch <= draining_until`).
        assert_eq!(resolve_vad_call_session_id(false, 10, 0, Some(42)), None);
        assert_eq!(resolve_vad_call_session_id(true, 10, 0, Some(42)), Some(42));
        assert_eq!(resolve_vad_call_session_id(true, 10, 0, None), None);
        // Drained call-mic sentence emitted right as Record Mode / mic turns off still routes
        // into the Record transcript instead of leaking into Input/Ask mode!
        assert_eq!(resolve_vad_call_session_id(false, 10, 10, Some(42)), Some(42));
        assert_eq!(resolve_vad_call_session_id(false, 9, 10, Some(42)), Some(42));
        // Any subsequent hands-free VAD segment (`epoch > draining_until`) routes normally to Input/Ask.
        assert_eq!(resolve_vad_call_session_id(false, 11, 10, Some(42)), None);

        // Starting Dashcam system audio (`allow_auto_mic = false`) must NEVER abort live dictation.
        assert!(!should_abort_mic_on_call_mode_start(false, true));
        assert!(!should_abort_mic_on_call_mode_start(false, false));
        assert!(!should_abort_mic_on_call_mode_start(true, false));
        assert!(should_abort_mic_on_call_mode_start(true, true));
    }

    #[test]
    fn ask_send_keyword_stripping_trigger_guards_and_hints_behave_cleanly() {
        let mut stt = SttConfig::default();
        assert!(stt.ask_send_keyword_enabled);
        assert_eq!(stt.ask_send_keyword, "submit, send it");

        // Strips trailing "submit" keyword cleanly
        assert_eq!(
            apply_ask_send_keyword_strip("Run the unit tests, submit.", &stt),
            AskKeywordStripOutcome::Stripped {
                prompt: "Run the unit tests".to_string(),
                matched_keyword: "submit".to_string(),
            }
        );

        // Strips trailing keyword & connector comma while preserving question
        assert_eq!(
            apply_ask_send_keyword_strip("What is causing this error, send it.", &stt),
            AskKeywordStripOutcome::Stripped {
                prompt: "What is causing this error".to_string(),
                matched_keyword: "send it".to_string(),
            }
        );

        // Standalone keyword never submits an empty prompt
        assert_eq!(
            apply_ask_send_keyword_strip("Send it!", &stt),
            AskKeywordStripOutcome::EmptyAfterStrip {
                matched_keyword: "send it".to_string(),
            }
        );

        // Mid-sentence usage is untouched
        assert_eq!(
            apply_ask_send_keyword_strip("How do I send it to the backend?", &stt),
            AskKeywordStripOutcome::Unchanged("How do I send it to the backend?".to_string())
        );

        // Disabling keyword leaves text completely unchanged and drops hint from banner
        stt.ask_send_keyword_enabled = false;
        assert_eq!(
            apply_ask_send_keyword_strip("Explain this, send it.", &stt),
            AskKeywordStripOutcome::Unchanged("Explain this, send it.".to_string())
        );
        let hotkeys = shared_types::HotkeyConfig::default();
        let disabled_msg =
            format_ask_listening_message(&stt, &hotkeys, "Google Chrome", true, false);
        assert!(!disabled_msg.contains("say \""));
        let send_label = format_hotkey_label_for_platform(&hotkeys.send_ask);
        assert!(disabled_msg.contains(&send_label));

        // Re-enabled with custom aliases shows primary keyword + send shortcut hint for LocalWhisper
        stt.ask_send_keyword_enabled = true;
        stt.ask_send_keyword = "over, submit".to_string();
        let enabled_msg =
            format_ask_listening_message(&stt, &hotkeys, "Google Chrome", true, false);
        assert!(enabled_msg.contains("say \"over\""));
        assert!(enabled_msg.contains(&send_label));
        let card_hint = format_ask_card_hint(&stt, &hotkeys, "Google Chrome");
        assert!(card_hint.contains("say \"over\""));
        assert!(card_hint.contains("auto-sends on pause"));

        // Turning off Smart Auto-Send removes the auto-send copy cleanly.
        stt.ask_auto_send_enabled = false;
        let manual_hint = format_ask_card_hint(&stt, &hotkeys, "Google Chrome");
        assert!(!manual_hint.contains("auto-sends"));
        assert!(manual_hint.contains("say \"over\""));

        // Continue-to-amend prompt joining avoids duplicating prefix when Whisper re-transcribes it.
        assert_eq!(
            combine_ask_amend_prompt(Some("What am I looking at?"), "Specifically the top chart."),
            "What am I looking at? Specifically the top chart."
        );
        assert_eq!(
            combine_ask_amend_prompt(
                Some("What am I looking at"),
                "what am I looking at on the left?"
            ),
            "what am I looking at on the left?"
        );
        assert_eq!(
            combine_ask_amend_prompt(None, "  Explain this error  "),
            "Explain this error"
        );
        assert!(card_hint.contains(&send_label));
        assert_eq!(
            apply_ask_send_keyword_strip("Summarize this tab submit.", &stt),
            AskKeywordStripOutcome::Stripped {
                prompt: "Summarize this tab".to_string(),
                matched_keyword: "submit".to_string(),
            }
        );

        // Trigger guards: require quiet tail, reject empty standalone keyword on short clip,
        // allow standalone keyword in tail window when earlier recording had speech.
        let with_prompt = dictation_core::TrailingKeywordMatch {
            stripped_prompt: "Summarize this".into(),
            matched_keyword: "over".into(),
        };
        assert!(!should_trigger_ask_keyword_submit(
            &with_prompt,
            32_000,
            96_000,
            true,
            false
        ));
        assert!(should_trigger_ask_keyword_submit(
            &with_prompt,
            32_000,
            96_000,
            true,
            true
        ));

        let empty_in_tail = dictation_core::TrailingKeywordMatch {
            stripped_prompt: String::new(),
            matched_keyword: "over".into(),
        };
        assert!(!should_trigger_ask_keyword_submit(
            &empty_in_tail,
            32_000,
            96_000,
            true,
            true
        ));
        assert!(should_trigger_ask_keyword_submit(
            &empty_in_tail,
            160_000,
            96_000,
            true,
            true
        ));
    }

    #[test]
    fn option_space_always_starts_or_stops_dictation_instead_of_hijacking_to_mute() {
        // Normal press when idle starts dictation immediately (both DictateApp & DictateHud).
        assert_eq!(
            resolve_ptt_press_action(false, false, false, false, VoiceHotkeyAction::DictateApp),
            PttPressAction::StartDictation
        );
        assert_eq!(
            resolve_ptt_press_action(false, false, false, false, VoiceHotkeyAction::DictateHud),
            PttPressAction::StartDictation
        );
        // Anchor Pill focused always dictates into the Anchor Pill (even if meeting route).
        assert_eq!(
            resolve_ptt_press_action(
                false,
                false,
                false,
                true,
                VoiceHotkeyAction::ToggleMeetingMic
            ),
            PttPressAction::StartDictation
        );
        // Meeting window without Anchor Pill focus toggles meeting mic.
        assert_eq!(
            resolve_ptt_press_action(
                false,
                false,
                false,
                false,
                VoiceHotkeyAction::ToggleMeetingMic
            ),
            PttPressAction::ToggleMeetingMic
        );
        // Second tap during manual toggle or auto-armed Always-On stops & finalizes dictation.
        assert_eq!(
            resolve_ptt_press_action(true, false, true, false, VoiceHotkeyAction::DictateApp),
            PttPressAction::StopActiveDictation
        );
        assert_eq!(
            resolve_ptt_press_action(true, true, false, false, VoiceHotkeyAction::DictateApp),
            PttPressAction::StopActiveDictation
        );
        // Key-repeat while holding push-to-talk is ignored until release.
        assert_eq!(
            resolve_ptt_press_action(true, false, false, false, VoiceHotkeyAction::DictateApp),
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
}
