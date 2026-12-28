//! Tap-to-Flag Voice Note + Spoken Phrase Flagging workflow.
//!
//! Workflow when the user taps the Flag hotkey (`⌘ ⌥ ⇧ F`) or clicks Voice Flag:
//! 1. Immediately freezes the preceding repro context (60s pre-DSP mic ring, Record-mode
//!    system audio + transcripts if active, active/recent dictation trace, focused window,
//!    and trigger-time backend logs) BEFORE capturing spoken commentary so the bug note
//!    never pollutes the repro audio.
//! 2. Plays a subtle macOS audio chime (`Tink`) and emits `DevFlagCaptureStateChanged`
//!    so the HUD displays a non-focus-stealing Voice Flag pill (supporting speaking,
//!    typing an override note, instant Done, or Cancel).
//! 3. Records spoken commentary and auto-stops cleanly on a natural speech pause (~1.6s),
//!    a second tap of `⌘ ⌥ ⇧ F`, a 4.5s silent timeout (falls back to instant silent flag),
//!    or a 20s hard ceiling.
//! 4. Transcribes the spoken note locally via Whisper (or configured STT provider), saves
//!    `voice_note.wav` alongside the frozen repro artifacts, atomically writes `manifest.json`
//!    last for `watch-repros`, mirrors to `dictation-repros` in Record mode, plays a subtle
//!    confirm chime (`Pop`), and emits `DevFlagSaved`.

use std::sync::atomic::Ordering;
use std::time::Duration;

use hud_devtools::dev_recorder::{
    dev_recorder_dir, save_dev_flag_bundle, snapshot_recent_logs, DevFlagInput,
};
use hud_devtools::dictation_trace::{
    dictation_repros_dir, save_record_repro_bundle, DictationTraceRecord, RecordReproInput,
    RecordReproTranscriptLine,
};
use shared_types::{
    ActiveWindowInfo, AppSettings, DevFlagCaptureState, DevFlagSummary, HudCardStatus, HudEvent,
    SttProviderKind, TranscriptSpeaker, VoiceState,
};
use tokio::sync::mpsc;

use crate::{
    emit_whisper_download_progress, transcribe_embedded_whisper_pcm_detailed,
    transcribe_wav_with_progress, AppState, DEFAULT_FLAG_AUDIO_SECONDS, MAX_FLAG_AUDIO_SECONDS,
};
pub use desktop_core::voice_flag::{
    play_flag_chime, FlagChime, VoiceFlagSilenceTracker, VoiceFlagTickDecision,
    MIN_TRANSCRIBE_SAMPLES, POLL_INTERVAL_MS,
};

#[derive(Debug, Clone)]
pub enum VoiceFlagCommand {
    Finish { typed_note_override: Option<String> },
    Cancel,
}

static NEXT_VOICE_FLAG_SESSION_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

pub enum ActiveVoiceFlagSession {
    Starting {
        id: u64,
    },
    Active {
        id: u64,
        cmd_tx: mpsc::UnboundedSender<VoiceFlagCommand>,
    },
}

impl ActiveVoiceFlagSession {
    fn id(&self) -> u64 {
        match self {
            Self::Starting { id } | Self::Active { id, .. } => *id,
        }
    }
}

struct VoiceFlagStartingGuard {
    state: AppState,
    id: u64,
    armed: bool,
}

impl Drop for VoiceFlagStartingGuard {
    fn drop(&mut self) {
        if self.armed {
            let mut guard = self.state.voice_flag.lock();
            if guard.as_ref().is_some_and(|s| s.id() == self.id) {
                *guard = None;
            }
        }
    }
}

/// Frozen repro context captured at the exact instant the user initiates a flag.
pub struct FrozenFlagSnapshot {
    pub trigger: &'static str,
    pub raw_pcm_16k: Option<Vec<f32>>,
    pub fallback_proc_pcm_16k: Option<Vec<f32>>,
    pub sys_pcm_16k: Option<Vec<f32>>,
    pub record_transcripts: Vec<RecordReproTranscriptLine>,
    pub call_mode_active: bool,
    pub call_mic_active: bool,
    pub trace: Option<DictationTraceRecord>,
    pub card_id: Option<String>,
    pub window: Option<ActiveWindowInfo>,
    pub settings: AppSettings,
    pub logs_snapshot: String,
    pub excerpt: Option<String>,
    pub frozen_audio_seconds: f32,
}

fn emit_capture_state(state: &AppState, payload: DevFlagCaptureState) {
    let _ = state
        .events_tx
        .send(HudEvent::DevFlagCaptureStateChanged(payload));
}

fn emit_idle_capture_state(state: &AppState) {
    emit_capture_state(
        state,
        DevFlagCaptureState {
            active: false,
            phase: "idle".to_string(),
            trigger: None,
            elapsed_ms: 0,
            speech_detected: false,
            frozen_audio_seconds: 0.0,
            excerpt: None,
        },
    );
}

/// Immediately freezes all repro artifacts (audio rings, active/recent trace, logs, context)
/// before any voice-note recording starts.
pub async fn freeze_flag_snapshot(
    state: &AppState,
    trigger: &'static str,
    excerpt: Option<String>,
    seconds: Option<u32>,
) -> FrozenFlagSnapshot {
    let secs = seconds
        .unwrap_or(DEFAULT_FLAG_AUDIO_SECONDS)
        .clamp(5, MAX_FLAG_AUDIO_SECONDS);
    let max_samples = (secs as usize) * 16_000;
    let call_mode_active = state.call_mode_active.load(Ordering::Relaxed);
    let call_mic_active = state.call_mic_active.load(Ordering::Relaxed);
    let mirror_record = call_mode_active || excerpt.is_some();
    let privacy_paused = state.audio.is_dev_ring_privacy_paused()
        || state.focused_window_redaction.read().is_some()
        || perception::is_secure_event_input_enabled();

    let audio = state.audio.clone();
    let sys_audio = state.sys_audio.clone();
    let (raw_pcm_16k, sys_pcm_16k) = if privacy_paused {
        (None, None)
    } else {
        tokio::task::spawn_blocking(move || {
            let raw = audio
                .snapshot_dev_ring_tail(max_samples)
                .ok()
                .filter(|p| !p.is_empty());
            let sys = if mirror_record {
                sys_audio
                    .snapshot_recent_pcm_16khz(max_samples)
                    .ok()
                    .filter(|p| !p.is_empty())
            } else {
                None
            };
            (raw, sys)
        })
        .await
        .unwrap_or((None, None))
    };

    let live_trace = if privacy_paused {
        None
    } else {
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

    let (card_id, trace, fallback_proc_pcm_16k) = if privacy_paused {
        (None, None, None)
    } else if let Some((cid, tr)) = live_trace {
        (cid, Some(tr), None)
    } else {
        let recent = state.recent_dictation_repros.lock().last().cloned();
        match recent {
            Some(r) => (Some(r.card_id), Some(r.trace), Some(r.pcm_16k)),
            None => (None, None, None),
        }
    };

    let record_transcripts = if mirror_record && !privacy_paused {
        let mut recent = state.store.recent_transcripts(24);
        recent.reverse();
        recent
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
            .collect()
    } else {
        Vec::new()
    };

    let settings = state.settings.read().clone();
    let window = if privacy_paused {
        None
    } else {
        state.focused_window.read().clone()
    };
    let logs_snapshot = if privacy_paused {
        String::new()
    } else {
        snapshot_recent_logs()
    };
    let frozen_audio_seconds = raw_pcm_16k
        .as_ref()
        .or(fallback_proc_pcm_16k.as_ref())
        .or(sys_pcm_16k.as_ref())
        .map(|p| (p.len() as f32 / 16_000.0 * 10.0).round() / 10.0)
        .unwrap_or(0.0);

    FrozenFlagSnapshot {
        trigger,
        raw_pcm_16k,
        fallback_proc_pcm_16k,
        sys_pcm_16k,
        record_transcripts,
        call_mode_active,
        call_mic_active,
        trace,
        card_id,
        window,
        settings,
        logs_snapshot,
        excerpt,
        frozen_audio_seconds,
    }
}

/// Cleanly aborts any active live dictation session before starting voice-flag capture so the
/// user's spoken bug report is never injected into the active app.
async fn abort_active_dictation_for_voice_flag(state: &AppState) {
    state.ptt_toggle_active.store(false, Ordering::Relaxed);
    *state.ptt_pressed_at.lock() = None;
    state.ptt_release_pending.store(false, Ordering::SeqCst);
    state
        .owner_enroll_capture_active
        .store(false, Ordering::SeqCst);
    state.voice_session_gen.fetch_add(1, Ordering::SeqCst);
    crate::abort_ask_keyword_listener(state);
    crate::cancel_anchor_pill_dictation(state, false);
    crate::cancel_prompt_bar_dictation(state, false);
    let live_sess = state.live_dictation.lock().take();
    if let Some(sess) = live_sess {
        sess.stop_flag.store(true, Ordering::Relaxed);
        let card_id = sess.card_id.lock().clone();
        let _ = sess.handle.await;
        state.finish_card(&card_id, HudCardStatus::Done, None);
    }
    if !crate::is_voice_send_shortcut_needed(state) {
        crate::set_cancel_auto_send_hotkey_armed(state, false);
        crate::set_ask_send_hotkey_armed(state, false);
    }
    if state.audio.is_recording() {
        let audio = state.audio.clone();
        let _ = tokio::task::spawn_blocking(move || audio.stop_and_take_pcm_16khz()).await;
    }
    let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
        state: VoiceState::Idle,
        level: 0.0,
        message: None,
    });
}

async fn transcribe_voice_note(state: &AppState, pcm_16k: Vec<f32>) -> Result<String, String> {
    let trimmed = crate::live_dictation::trim_outer_silence_slice(&pcm_16k).to_vec();
    if trimmed.len() < MIN_TRANSCRIBE_SAMPLES {
        return Ok(String::new());
    }
    let stt_cfg = state.settings.read().stt.clone();
    let progress_tx = state.events_tx.clone();
    if stt_cfg.provider == SttProviderKind::LocalWhisper {
        let _prio = state.enter_dictation_priority(false);
        let res = transcribe_embedded_whisper_pcm_detailed(
            &stt_cfg,
            trimmed,
            Some("Developer bug report describing a dictation, transcription, or HUD issue."),
            false,
            false,
            None,
            move |p| emit_whisper_download_progress(&progress_tx, p, true),
        )
        .await
        .map_err(|e| format!("voice flag Whisper transcription failed: {e}"))?;
        Ok(res.text.trim().to_string())
    } else {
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
        let wav_bytes = perception::encode_pcm_16khz_to_wav(&trimmed)
            .map_err(|e| format!("voice flag WAV encode failed: {e}"))?;
        let text = transcribe_wav_with_progress(
            &stt_cfg,
            api_key.as_deref(),
            &wav_bytes,
            move |p| emit_whisper_download_progress(&progress_tx, p, true),
        )
        .await
        .map_err(|e| format!("voice flag STT failed: {e}"))?;
        Ok(text.trim().to_string())
    }
}

/// Persists a frozen flag snapshot + optional spoken note & voice-note WAV to Dev Flight Recorder
/// (and mirrors to `dictation-repros` when in Call/Record mode or when an excerpt is attached).
pub async fn persist_frozen_flag(
    state: &AppState,
    frozen: FrozenFlagSnapshot,
    note: Option<String>,
    voice_note_pcm_16k: Option<Vec<f32>>,
) -> Result<DevFlagSummary, String> {
    let cleaned_note = note
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let mirror_record = frozen.call_mode_active || frozen.excerpt.is_some();

    let raw_for_record = if mirror_record {
        frozen.raw_pcm_16k.clone()
    } else {
        None
    };
    let sys_for_record = frozen.sys_pcm_16k;
    let transcripts_for_record = frozen.record_transcripts;
    let excerpt_for_record = frozen.excerpt;
    let settings_for_record = frozen.settings.clone();
    let app_name_for_record = frozen
        .window
        .as_ref()
        .map(|w| w.app_name.clone())
        .unwrap_or_default();
    let call_mic_active = frozen.call_mic_active;
    let trigger = frozen.trigger;

    let note_for_dev = cleaned_note.clone();
    let store_for_dev = state.store.clone();
    let summary = tokio::task::spawn_blocking(move || {
        let summary = save_dev_flag_bundle(
            &dev_recorder_dir(),
            DevFlagInput {
                trigger,
                note: note_for_dev.as_deref(),
                window: frozen.window.as_ref(),
                settings: &frozen.settings,
                trace: frozen.trace.as_ref(),
                raw_pcm_16k: frozen.raw_pcm_16k.as_deref(),
                fallback_processed_pcm_16k: frozen.fallback_proc_pcm_16k.as_deref(),
                voice_note_pcm_16k: voice_note_pcm_16k.as_deref(),
                logs_override: Some(&frozen.logs_snapshot),
                card_id: frozen.card_id.as_deref(),
                card_text: None,
                corrected_text: None,
                edit_diff: None,
            },
        )?;
        let flag_ts_ms = chrono::Utc::now().timestamp_millis();
        let flag_app = frozen
            .window
            .as_ref()
            .map(|w| w.app_name.clone())
            .or_else(|| frozen.trace.as_ref().map(|t| t.app_name.clone()));
        let flag_ctx = frozen
            .window
            .as_ref()
            .and_then(|w| w.context_label.clone());
        let flag_typed = frozen
            .trace
            .as_ref()
            .map(|t| t.typed_text.clone())
            .filter(|s| !s.trim().is_empty());
        let _ = store_for_dev.record_dev_flag_row(&crate::DevFlagRow {
            id: summary.id.clone(),
            ts_ms: flag_ts_ms,
            trigger: trigger.to_string(),
            app_name: flag_app.clone(),
            context_label: flag_ctx.clone(),
            card_id: frozen.card_id.clone(),
            typed_text: flag_typed.clone(),
            corrected_text: None,
            note: note_for_dev.clone(),
            stt_model: frozen.settings.stt.model.clone(),
            vad_threshold: frozen.settings.stt.vad_threshold,
            raw_rms: None,
            processed_rms: None,
            audio_secs: summary.audio_seconds,
            flag_dir: summary.flag_dir.clone(),
            git_head: crate::current_git_head_cached(),
            status: "open".to_string(),
        });
        let _ = store_for_dev.record_work_event(&context_engine::WorkEventInput {
            ts_ms: flag_ts_ms,
            kind: "flag".to_string(),
            source: trigger.to_string(),
            app_name: flag_app.unwrap_or_else(|| shared_types::brand::APP_NAME.to_string()),
            window_title: frozen.window.as_ref().map(|w| w.window_title.clone()),
            context_label: flag_ctx,
            url: frozen.window.as_ref().and_then(|w| w.url.clone()),
            workspace_project: frozen
                .window
                .as_ref()
                .and_then(context_engine::extract_workspace_project),
            trigger_action: Some(trigger.to_string()),
            summary: note_for_dev
                .or(flag_typed)
                .unwrap_or_else(|| format!("Voice flag ({trigger})")),
            ref_table: Some("dev_flags".to_string()),
            ref_id: Some(summary.id.clone()),
            metadata: serde_json::json!({ "flagDir": summary.flag_dir }),
        });
        Ok::<_, std::io::Error>(summary)
    })
    .await
    .map_err(|e| format!("dev flag worker error: {e}"))?
    .map_err(|e| format!("failed to save Dev Flight Recorder flag: {e}"))?;

    tracing::warn!(
        flag_id = %summary.id,
        flag_dir = %summary.flag_dir,
        audio_seconds = summary.audio_seconds,
        trigger,
        note = ?cleaned_note,
        has_voice_note = summary.voice_note_wav_path.is_some(),
        "saved Dev Flight Recorder flag bundle"
    );

    if mirror_record {
        let note_for_rec = cleaned_note.clone();
        let streaming_model = settings_for_record
            .stt
            .streaming_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let dual_model = streaming_model.is_some();
        let rec_res = tokio::task::spawn_blocking(move || {
            save_record_repro_bundle(
                &dictation_repros_dir(),
                RecordReproInput {
                    trigger,
                    app_name: &app_name_for_record,
                    model: &settings_for_record.stt.model,
                    streaming_model: streaming_model.as_deref(),
                    dual_model,
                    mic_active: call_mic_active,
                    vad_threshold: settings_for_record.stt.vad_threshold,
                    excerpt: excerpt_for_record.as_deref(),
                    expected_note: note_for_rec.as_deref(),
                    transcripts: &transcripts_for_record,
                    system_pcm_16k: sys_for_record.as_deref(),
                    mic_pcm_16k: raw_for_record.as_deref(),
                },
            )
        })
        .await;
        if let Err(err) = rec_res.map_err(|e| e.to_string()).and_then(|r| r.map_err(|e| e.to_string())) {
            tracing::warn!(%err, "failed to mirror voice flag into dictation-repros");
        }
    }

    let _ = state.events_tx.send(HudEvent::DevFlagSaved(summary.clone()));
    Ok(summary)
}

/// Immediately saves a flag triggered by a spoken dictation command (e.g. `"flag bug, dropped X"`)
/// without needing a second voice-note recording pass.
pub async fn save_spoken_phrase_flag(
    state: AppState,
    spoken_note: String,
    seconds: Option<u32>,
) -> Result<DevFlagSummary, String> {
    let chimes = state.settings.read().dev_recorder.flag_audio_chimes;
    let frozen = freeze_flag_snapshot(&state, "voice_phrase", None, seconds).await;
    let res = persist_frozen_flag(&state, frozen, Some(spoken_note), None).await;
    match &res {
        Ok(_) => play_flag_chime(chimes, FlagChime::Saved),
        Err(_) => play_flag_chime(chimes, FlagChime::Cancelled),
    }
    res
}

/// Starts a tap-to-flag voice-note session — or, if one is already listening, stops & saves it.
pub async fn toggle_voice_flag_capture(
    state: AppState,
    trigger: &'static str,
    excerpt: Option<String>,
    seconds: Option<u32>,
) -> Result<bool, String> {
    // Atomically check-or-claim the single voice-flag slot before any `.await`:
    // - If already Active: finish immediately and transcribe/save.
    // - If another invocation is Starting (freezing snapshot / opening mic): ignore duplicate press.
    // - Otherwise reserve Starting { id } with a drop guard so errors/cancellations always release it.
    let session_id = {
        let mut guard = state.voice_flag.lock();
        match guard.as_ref() {
            Some(ActiveVoiceFlagSession::Active { cmd_tx, .. }) => {
                let _ = cmd_tx.send(VoiceFlagCommand::Finish {
                    typed_note_override: None,
                });
                return Ok(false);
            }
            Some(ActiveVoiceFlagSession::Starting { .. }) => {
                return Ok(false);
            }
            None => {
                let id = NEXT_VOICE_FLAG_SESSION_ID.fetch_add(1, Ordering::SeqCst);
                *guard = Some(ActiveVoiceFlagSession::Starting { id });
                id
            }
        }
    };
    let mut starting_guard = VoiceFlagStartingGuard {
        state: state.clone(),
        id: session_id,
        armed: true,
    };

    let chimes_enabled = state.settings.read().dev_recorder.flag_audio_chimes;
    let vad_threshold = state.settings.read().stt.vad_threshold;

    // 1. Freeze repro artifacts BEFORE stopping live dictation or starting voice-note recording.
    let frozen = freeze_flag_snapshot(&state, trigger, excerpt, seconds).await;
    let frozen_audio_seconds = frozen.frozen_audio_seconds;
    let frozen_excerpt = frozen.excerpt.clone();

    // 2. Cleanly stop any in-flight live dictation so our spoken bug note is never typed.
    abort_active_dictation_for_voice_flag(&state).await;

    // 3. Open mic capture for the spoken note.
    let audio_for_start = state.audio.clone();
    if let Err(err) = tokio::task::spawn_blocking(move || audio_for_start.start())
        .await
        .map_err(|e| format!("voice flag audio start worker error: {e}"))?
    {
        // Mic unavailable? Still save the frozen repro immediately so the flag is never lost!
        tracing::warn!(%err, "voice flag mic start failed; saving instant silent flag");
        play_flag_chime(chimes_enabled, FlagChime::Cancelled);
        let _ = persist_frozen_flag(&state, frozen, None, None).await;
        return Err(format!("Mic unavailable (saved silent flag instead): {err}"));
    }

    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<VoiceFlagCommand>();
    {
        let mut guard = state.voice_flag.lock();
        *guard = Some(ActiveVoiceFlagSession::Active {
            id: session_id,
            cmd_tx,
        });
    }
    starting_guard.armed = false;

    play_flag_chime(chimes_enabled, FlagChime::Start);
    emit_capture_state(
        &state,
        DevFlagCaptureState {
            active: true,
            phase: "listening".to_string(),
            trigger: Some(trigger.to_string()),
            elapsed_ms: 0,
            speech_detected: false,
            frozen_audio_seconds,
            excerpt: frozen_excerpt.clone(),
        },
    );

    let st_bg = state.clone();
    tauri::async_runtime::spawn(async move {
        let mut tracker = VoiceFlagSilenceTracker::new();
        let speech_rms_gate = (vad_threshold * 0.75).clamp(0.010, 0.045);
        let mut last_len: usize = 0;
        let mut tick_count: u64 = 0;

        let outcome: Option<Option<String>> = loop {
            tokio::select! {
                maybe_cmd = cmd_rx.recv() => {
                    match maybe_cmd {
                        Some(VoiceFlagCommand::Cancel) => break None,
                        Some(VoiceFlagCommand::Finish { typed_note_override }) => {
                            break Some(typed_note_override);
                        }
                        None => break Some(None),
                    }
                }
                _ = tokio::time::sleep(Duration::from_millis(POLL_INTERVAL_MS)) => {
                    tick_count += 1;
                    let audio = st_bg.audio.clone();
                    let (total_samples, rms, silero_speech) = tokio::task::spawn_blocking(move || {
                        let (total_samples, snap) = audio
                            .snapshot_pcm_16khz_tail_with_total(16_000)
                            .unwrap_or((0, Vec::new()));
                        let rms = if snap.len() >= 1_600 {
                            dictation_core::compute_rms(&snap[snap.len().saturating_sub(3_200)..])
                        } else {
                            0.0
                        };
                        let silero_speech = if rms >= speech_rms_gate * 0.5 && snap.len() >= 3_200 {
                            let tail = &snap[snap.len().saturating_sub(12_800)..];
                            perception::silero_has_human_speech(
                                tail,
                                perception::DEFAULT_SILERO_SPEECH_THRESHOLD,
                                1,
                            )
                            .unwrap_or(false)
                        } else {
                            false
                        };
                        (total_samples, rms, silero_speech)
                    })
                    .await
                    .unwrap_or((last_len, 0.0, false));

                    let has_speech = voice_flag_tick_has_speech(
                        rms,
                        speech_rms_gate,
                        total_samples,
                        last_len,
                        silero_speech,
                    );
                    last_len = total_samples;

                    let decision = tracker.advance(POLL_INTERVAL_MS, has_speech);
                    if tick_count.is_multiple_of(2) {
                        emit_capture_state(
                            &st_bg,
                            DevFlagCaptureState {
                                active: true,
                                phase: "listening".to_string(),
                                trigger: Some(trigger.to_string()),
                                elapsed_ms: tracker.elapsed_ms,
                                speech_detected: tracker.speech_detected,
                                frozen_audio_seconds,
                                excerpt: frozen_excerpt.clone(),
                            },
                        );
                    }
                    match decision {
                        VoiceFlagTickDecision::Continue => {}
                        VoiceFlagTickDecision::AutoStopAfterSpeech
                        | VoiceFlagTickDecision::AutoStopNoSpeech
                        | VoiceFlagTickDecision::AutoStopMaxDuration => {
                            break Some(None);
                        }
                    }
                }
            }
        };

        // Stop mic capture cleanly before transcribing or cancelling.
        let audio = st_bg.audio.clone();
        let captured_pcm = tokio::task::spawn_blocking(move || audio.stop_and_take_pcm_16khz())
            .await
            .ok()
            .and_then(|r| r.ok())
            .unwrap_or_default();

        // Release active session slot only if it still belongs to this session.
        {
            let mut guard = st_bg.voice_flag.lock();
            if guard.as_ref().is_some_and(|s| s.id() == session_id) {
                *guard = None;
            }
        }

        let Some(typed_note_override) = outcome else {
            // Cancelled explicitly by user.
            play_flag_chime(chimes_enabled, FlagChime::Cancelled);
            emit_idle_capture_state(&st_bg);
            return;
        };

        let (final_note, voice_note_pcm) = if let Some(typed) = typed_note_override
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            (Some(typed), None)
        } else if tracker.speech_detected || captured_pcm.len() >= MIN_TRANSCRIBE_SAMPLES {
            let trimmed =
                crate::live_dictation::trim_outer_silence_slice(&captured_pcm).to_vec();
            let trimmed_rms = dictation_core::compute_rms(&trimmed);
            if trimmed.len() >= MIN_TRANSCRIBE_SAMPLES && trimmed_rms >= speech_rms_gate * 0.45 {
                emit_capture_state(
                    &st_bg,
                    DevFlagCaptureState {
                        active: true,
                        phase: "transcribing".to_string(),
                        trigger: Some(trigger.to_string()),
                        elapsed_ms: tracker.elapsed_ms,
                        speech_detected: true,
                        frozen_audio_seconds,
                        excerpt: frozen_excerpt.clone(),
                    },
                );
                let note = match transcribe_voice_note(&st_bg, trimmed.clone()).await {
                    Ok(text) if !text.trim().is_empty() => Some(text),
                    Ok(_) => None,
                    Err(err) => {
                        tracing::warn!(%err, "voice flag note transcription failed; saving bundle with voice_note.wav");
                        None
                    }
                };
                (note, Some(trimmed))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        match persist_frozen_flag(&st_bg, frozen, final_note, voice_note_pcm).await {
            Ok(_) => {
                play_flag_chime(chimes_enabled, FlagChime::Saved);
            }
            Err(err) => {
                tracing::warn!(%err, "failed to persist voice flag bundle");
                play_flag_chime(chimes_enabled, FlagChime::Cancelled);
            }
        }
        emit_idle_capture_state(&st_bg);
    });

    Ok(true)
}

/// Immediately finishes an active voice-flag capture (optionally overriding with a typed note).
pub fn finish_active_voice_flag(state: &AppState, typed_note_override: Option<String>) -> bool {
    let guard = state.voice_flag.lock();
    if let Some(ActiveVoiceFlagSession::Active { cmd_tx, .. }) = guard.as_ref() {
        let _ = cmd_tx.send(VoiceFlagCommand::Finish {
            typed_note_override,
        });
        true
    } else {
        false
    }
}

/// Evaluates whether a 100 ms voice-flag polling tick detected active speech.
/// Uses the monotonic `total_samples` count (rather than the capped 16,000-sample tail slice
/// length) so the RMS fallback continues working past 1.0 s when Silero VAD is unavailable.
fn voice_flag_tick_has_speech(
    rms: f32,
    speech_rms_gate: f32,
    total_samples: usize,
    last_total_samples: usize,
    silero_speech: bool,
) -> bool {
    (rms >= speech_rms_gate && total_samples != last_total_samples) || silero_speech
}

/// Cancels an active voice-flag capture without writing a bundle.
pub fn cancel_active_voice_flag(state: &AppState) -> bool {
    let guard = state.voice_flag.lock();
    if let Some(ActiveVoiceFlagSession::Active { cmd_tx, .. }) = guard.as_ref() {
        let _ = cmd_tx.send(VoiceFlagCommand::Cancel);
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_fallback_keeps_detecting_speech_past_one_second_tail_cap() {
        let gate = 0.015;
        // At 1.2s (19_200 total samples) -> 1.3s (20_800 total samples), tail slice length would
        // saturate at 16_000, but monotonic total_samples still advances so RMS fallback stays true.
        assert!(voice_flag_tick_has_speech(0.05, gate, 20_800, 19_200, false));
        // When audio stream stalls (no new samples), RMS fallback is false unless Silero says speech.
        assert!(!voice_flag_tick_has_speech(0.05, gate, 20_800, 20_800, false));
        assert!(voice_flag_tick_has_speech(0.005, gate, 20_800, 20_800, true));
    }
}
