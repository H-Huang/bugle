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
    SttProviderKind, TranscriptSpeaker,
};
use tokio::sync::mpsc;

use crate::{
    emit_whisper_download_progress, transcribe_embedded_whisper_pcm_detailed,
    transcribe_wav_with_progress, AppState, DEFAULT_FLAG_AUDIO_SECONDS, MAX_FLAG_AUDIO_SECONDS,
};

const POLL_INTERVAL_MS: u64 = 100;
const NO_SPEECH_TIMEOUT_MS: u64 = 4_500;
const POST_SPEECH_SILENCE_MS: u64 = 1_600;
const MIN_SPEECH_ARM_MS: u64 = 200;
const MAX_CAPTURE_MS: u64 = 20_000;
const MIN_TRANSCRIBE_SAMPLES: usize = 3_200; // 200ms @ 16kHz

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlagChime {
    Start,
    Saved,
    Cancelled,
}

/// Plays a subtle non-blocking native macOS system sound when `enabled` is true.
pub fn play_flag_chime(enabled: bool, kind: FlagChime) {
    if !enabled {
        return;
    }
    #[cfg(target_os = "macos")]
    {
        let (path, volume) = match kind {
            FlagChime::Start => ("/System/Library/Sounds/Tink.aiff", "0.35"),
            FlagChime::Saved => ("/System/Library/Sounds/Pop.aiff", "0.35"),
            FlagChime::Cancelled => ("/System/Library/Sounds/Basso.aiff", "0.25"),
        };
        if !std::path::Path::new(path).exists() {
            return;
        }
        let path_owned = path.to_string();
        let vol_owned = volume.to_string();
        std::thread::spawn(move || {
            let _ = std::process::Command::new("/usr/bin/afplay")
                .args(["-v", &vol_owned, &path_owned])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
        });
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = kind;
    }
}

#[derive(Debug, Clone)]
pub enum VoiceFlagCommand {
    Finish { typed_note_override: Option<String> },
    Cancel,
}

pub struct ActiveVoiceFlagSession {
    pub cmd_tx: mpsc::UnboundedSender<VoiceFlagCommand>,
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

/// Pure, deterministic speech/silence auto-stop tracker for voice-flag note capture.
#[derive(Debug, Clone, Default)]
pub struct VoiceFlagSilenceTracker {
    pub elapsed_ms: u64,
    pub speech_ms: u64,
    pub trailing_silence_ms: u64,
    pub speech_detected: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceFlagTickDecision {
    Continue,
    AutoStopAfterSpeech,
    AutoStopNoSpeech,
    AutoStopMaxDuration,
}

impl VoiceFlagSilenceTracker {
    pub fn new() -> Self {
        Self {
            elapsed_ms: 0,
            speech_ms: 0,
            trailing_silence_ms: 0,
            speech_detected: false,
        }
    }

    pub fn advance(&mut self, dt_ms: u64, chunk_has_speech: bool) -> VoiceFlagTickDecision {
        self.elapsed_ms = self.elapsed_ms.saturating_add(dt_ms);
        if chunk_has_speech {
            self.speech_ms = self.speech_ms.saturating_add(dt_ms);
            self.trailing_silence_ms = 0;
            if self.speech_ms >= MIN_SPEECH_ARM_MS {
                self.speech_detected = true;
            }
        } else if self.speech_detected {
            self.trailing_silence_ms = self.trailing_silence_ms.saturating_add(dt_ms);
        }

        if self.elapsed_ms >= MAX_CAPTURE_MS {
            return VoiceFlagTickDecision::AutoStopMaxDuration;
        }
        if self.speech_detected && self.trailing_silence_ms >= POST_SPEECH_SILENCE_MS {
            return VoiceFlagTickDecision::AutoStopAfterSpeech;
        }
        if !self.speech_detected && self.elapsed_ms >= NO_SPEECH_TIMEOUT_MS {
            return VoiceFlagTickDecision::AutoStopNoSpeech;
        }
        VoiceFlagTickDecision::Continue
    }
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

    let audio = state.audio.clone();
    let sys_audio = state.sys_audio.clone();
    let (raw_pcm_16k, sys_pcm_16k) = tokio::task::spawn_blocking(move || {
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
    .unwrap_or((None, None));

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

    let (card_id, trace, fallback_proc_pcm_16k) = if let Some((cid, tr)) = live_trace {
        (cid, Some(tr), None)
    } else {
        let recent = state.recent_dictation_repros.lock().last().cloned();
        match recent {
            Some(r) => (Some(r.card_id), Some(r.trace), Some(r.pcm_16k)),
            None => (None, None, None),
        }
    };

    let record_transcripts = if mirror_record {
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
    let window = state.focused_window.read().clone();
    let logs_snapshot = snapshot_recent_logs();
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
    let live_sess = state.live_dictation.lock().take();
    if let Some(sess) = live_sess {
        sess.stop_flag.store(true, Ordering::Relaxed);
        let card_id = sess.card_id.lock().clone();
        let _ = sess.handle.await;
        state.finish_card(&card_id, HudCardStatus::Done, None);
    }
    if state.audio.is_recording() {
        let audio = state.audio.clone();
        let _ = tokio::task::spawn_blocking(move || audio.stop_and_take_pcm_16khz()).await;
    }
}

async fn transcribe_voice_note(state: &AppState, pcm_16k: Vec<f32>) -> Result<String, String> {
    let trimmed = crate::live_dictation::trim_outer_silence_slice(&pcm_16k).to_vec();
    if trimmed.len() < MIN_TRANSCRIBE_SAMPLES {
        return Ok(String::new());
    }
    let stt_cfg = state.settings.read().stt.clone();
    let progress_tx = state.events_tx.clone();
    if stt_cfg.provider == SttProviderKind::LocalWhisper {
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
    let summary = tokio::task::spawn_blocking(move || {
        save_dev_flag_bundle(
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
    // Second tap while listening → finish immediately and transcribe/save.
    {
        let guard = state.voice_flag.lock();
        if let Some(active) = guard.as_ref() {
            let _ = active.cmd_tx.send(VoiceFlagCommand::Finish {
                typed_note_override: None,
            });
            return Ok(false);
        }
    }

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
        *guard = Some(ActiveVoiceFlagSession { cmd_tx });
    }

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
                    let snap = tokio::task::spawn_blocking(move || {
                        audio.snapshot_pcm_16khz_tail(16_000)
                    })
                    .await
                    .ok()
                    .and_then(|r| r.ok())
                    .unwrap_or_default();

                    let rms = if snap.len() >= 1_600 {
                        dictation_core::compute_rms(&snap[snap.len().saturating_sub(3_200)..])
                    } else {
                        0.0
                    };
                    let silero_speech = if rms >= speech_rms_gate * 0.5 && snap.len() >= 3_200 {
                        let tail = snap[snap.len().saturating_sub(12_800)..].to_vec();
                        tokio::task::spawn_blocking(move || {
                            perception::silero_has_human_speech(
                                &tail,
                                perception::DEFAULT_SILERO_SPEECH_THRESHOLD,
                                1,
                            )
                        })
                        .await
                        .ok()
                        .flatten()
                        .unwrap_or(false)
                    } else {
                        false
                    };
                    let has_speech = (rms >= speech_rms_gate && snap.len() != last_len) || silero_speech;
                    last_len = snap.len();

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

        // Release active session slot so the user can start another flag immediately.
        st_bg.voice_flag.lock().take();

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
    if let Some(active) = guard.as_ref() {
        let _ = active.cmd_tx.send(VoiceFlagCommand::Finish {
            typed_note_override,
        });
        true
    } else {
        false
    }
}

/// Cancels an active voice-flag capture without writing a bundle.
pub fn cancel_active_voice_flag(state: &AppState) -> bool {
    let guard = state.voice_flag.lock();
    if let Some(active) = guard.as_ref() {
        let _ = active.cmd_tx.send(VoiceFlagCommand::Cancel);
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_flag_tracker_auto_stops_on_post_speech_silence() {
        let mut t = VoiceFlagSilenceTracker::new();
        // 300ms of speech arms speech_detected
        assert_eq!(t.advance(100, true), VoiceFlagTickDecision::Continue);
        assert_eq!(t.advance(100, true), VoiceFlagTickDecision::Continue);
        assert!(t.speech_detected);
        assert_eq!(t.advance(100, true), VoiceFlagTickDecision::Continue);

        // 1500ms of silence still continues
        for _ in 0..15 {
            assert_eq!(t.advance(100, false), VoiceFlagTickDecision::Continue);
        }
        // 1600ms of trailing silence triggers auto-stop
        assert_eq!(
            t.advance(100, false),
            VoiceFlagTickDecision::AutoStopAfterSpeech
        );
    }

    #[test]
    fn voice_flag_tracker_falls_back_to_silent_flag_when_no_speech_arrives() {
        let mut t = VoiceFlagSilenceTracker::new();
        for _ in 0..44 {
            assert_eq!(t.advance(100, false), VoiceFlagTickDecision::Continue);
        }
        assert!(!t.speech_detected);
        assert_eq!(
            t.advance(100, false),
            VoiceFlagTickDecision::AutoStopNoSpeech
        );
    }

    #[test]
    fn voice_flag_tracker_respects_hard_max_duration_cap() {
        let mut t = VoiceFlagSilenceTracker::new();
        for _ in 0..199 {
            assert_eq!(t.advance(100, true), VoiceFlagTickDecision::Continue);
        }
        assert_eq!(
            t.advance(100, true),
            VoiceFlagTickDecision::AutoStopMaxDuration
        );
    }
}
