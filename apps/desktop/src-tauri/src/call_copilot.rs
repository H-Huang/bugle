//! Record / Call Mode audio consumers, VAD, speaker diarization, live copilot, and lifecycle helpers.

use crate::*;

pub(crate) const MAX_RECORD_SEGMENT_AUDIO_RING: usize = 40;

#[derive(Clone)]
pub(crate) struct RecentRecordSegmentAudio {
    pub(crate) segment_id: String,
    pub(crate) text: String,
    pub(crate) pcm_16k: Arc<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordWordCorrectionResult {
    pub clip_id: Option<String>,
    pub audio_seconds: f64,
    pub corrected: bool,
    pub learned_terms: Vec<String>,
    pub corrected_segment_text: Option<String>,
    pub speaker_id: String,
    pub dataset_stats: VoiceDatasetStats,
}

pub(crate) fn push_recent_record_segment_audio(
    ring: &Mutex<std::collections::VecDeque<RecentRecordSegmentAudio>>,
    segment_id: String,
    text: String,
    pcm_16k: Arc<Vec<f32>>,
) {
    if pcm_16k.is_empty() {
        return;
    }
    let mut guard = ring.lock();
    guard.push_back(RecentRecordSegmentAudio {
        segment_id,
        text,
        pcm_16k,
    });
    while guard.len() > MAX_RECORD_SEGMENT_AUDIO_RING {
        guard.pop_front();
    }
}

pub(crate) fn resolve_record_segment_audio(
    ring: &Mutex<std::collections::VecDeque<RecentRecordSegmentAudio>>,
    segment_ids: &[String],
    excerpt: &str,
) -> Option<(Vec<f32>, String)> {
    let guard = ring.lock();
    let needle = excerpt.trim().to_lowercase();

    // 1. Best match: a specific constituent segment whose text contains the highlighted word/phrase.
    if !needle.is_empty() {
        for entry in guard.iter().rev() {
            if segment_ids.iter().any(|id| id == &entry.segment_id)
                && entry.text.to_lowercase().contains(&needle)
            {
                let mut pcm = entry.pcm_16k.as_ref().clone();
                if pcm.len() > dictation_trace::MAX_REPRO_PCM_SAMPLES {
                    let excess = pcm.len() - dictation_trace::MAX_REPRO_PCM_SAMPLES;
                    pcm.drain(..excess);
                }
                return Some((pcm, entry.text.clone()));
            }
        }
    }

    // 2. Next best: concatenate unique PCM chunks across all constituent segments in chronological order.
    let mut out_pcm: Vec<f32> = Vec::new();
    let mut out_texts: Vec<String> = Vec::new();
    let mut seen_ptrs: Vec<*const Vec<f32>> = Vec::new();
    for entry in guard.iter() {
        if segment_ids.iter().any(|id| id == &entry.segment_id) {
            out_texts.push(entry.text.clone());
            let ptr = Arc::as_ptr(&entry.pcm_16k);
            if !seen_ptrs.contains(&ptr) {
                seen_ptrs.push(ptr);
                out_pcm.extend_from_slice(&entry.pcm_16k);
            }
        }
    }
    if out_pcm.is_empty() {
        return None;
    }
    if out_pcm.len() > dictation_trace::MAX_REPRO_PCM_SAMPLES {
        let excess = out_pcm.len() - dictation_trace::MAX_REPRO_PCM_SAMPLES;
        out_pcm.drain(..excess);
    }
    Some((out_pcm, out_texts.join(" ")))
}

pub(crate) fn handle_completed_transcript(
    state: &AppState,
    mut transcript: String,
    source: TranscriptSource,
    force_direct_vlm: bool,
) {
    // Strip any configured trailing Ask-mode send keyword (e.g. "... send it") before sending
    // to the LLM or mirroring to the transcript, while never altering live Voice Type dictation.
    if force_direct_vlm || !should_voice_dictate_to_focused_app(state) {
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
        crate::transcript_sessions::record_live_transcript_segment(state, seg);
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
        if force_direct_vlm {
            Some(AgentTargetKind::DirectVlm)
        } else {
            None
        },
        None,
        "voice".to_string(),
    );
}

pub(crate) struct CallFinalGuard {
    pub(crate) counter: Arc<AtomicUsize>,
    pub(crate) abort_flag: Arc<AtomicBool>,
    pub(crate) dictation_priority_count: Arc<AtomicUsize>,
}

impl CallFinalGuard {
    pub(crate) fn enter(
        counter: &Arc<AtomicUsize>,
        abort_flag: &Arc<AtomicBool>,
        dictation_priority_count: &Arc<AtomicUsize>,
        should_abort_interim: bool,
    ) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        if should_abort_interim {
            abort_flag.store(true, Ordering::SeqCst);
        }
        Self {
            counter: counter.clone(),
            abort_flag: abort_flag.clone(),
            dictation_priority_count: dictation_priority_count.clone(),
        }
    }
}

impl Drop for CallFinalGuard {
    fn drop(&mut self) {
        let prev = self.counter.fetch_sub(1, Ordering::SeqCst);
        if prev <= 1 && self.dictation_priority_count.load(Ordering::SeqCst) == 0 {
            // Unconditionally clear abort_flag when the last final guard exits (and no
            // foreground dictation holds priority) so interim passes never stay wedged.
            self.abort_flag.store(false, Ordering::SeqCst);
        }
    }
}

pub(crate) fn build_speaker_rolling_context(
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

pub(crate) fn emit_call_interim(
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

pub(crate) fn spawn_vad_consumer(state: AppState) {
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
            if !in_call && (!stt_cfg.enable_vad || perception::is_tts_speaking_or_recent(500)) {
                continue;
            }
            if in_call {
                let explicit_recording = state.call_mode_active.load(Ordering::Relaxed)
                    || state.store.active_pinned_session().is_some();
                if !explicit_recording && is_remote_cloud_stt(&stt_cfg) {
                    // Never silently stream passive background meeting mic audio to a remote
                    // cloud STT provider; mirror `spawn_call_audio_consumer`'s local-only guard.
                    state
                        .last_finalized_mic_epoch
                        .fetch_max(epoch, Ordering::SeqCst);
                    continue;
                }
            }
            if stt_cfg.provider == SttProviderKind::LocalWhisper {
                // Yield Metal GPU & Whisper model mutexes to active foreground dictation first;
                // queued call-mic chunks are buffered and transcribed right after dictation pauses.
                state
                    .wait_for_dictation_priority_yield(std::time::Duration::from_secs(12))
                    .await;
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
                    &state.dictation_priority_count,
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
            let record_seg_vad_pcm = if in_call {
                Some(Arc::new(pcm_16k.clone()))
            } else {
                None
            };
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
                                        if let Some(seg_pcm) = record_seg_vad_pcm {
                                            push_recent_record_segment_audio(
                                                &state.recent_record_segment_audio,
                                                seg.id.to_string(),
                                                seg.text.clone(),
                                                seg_pcm,
                                            );
                                        }
                                        crate::transcript_sessions::record_live_transcript_segment(
                                            &state, seg,
                                        );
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
                                false,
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

pub(crate) fn emit_call_state(state: &AppState, level: f32, message: Option<String>) {
    let _ = state.events_tx.send(HudEvent::CallStateChanged {
        active: state.call_mode_active.load(Ordering::Relaxed),
        paused: state.call_paused.load(Ordering::Relaxed),
        mic_active: state.call_mic_active.load(Ordering::Relaxed),
        auto_answer: state.call_auto_answer.load(Ordering::Relaxed),
        level,
        message,
    });
}

pub(crate) static SPEAKER_MODEL_DOWNLOAD_INFLIGHT: AtomicBool = AtomicBool::new(false);
pub(crate) static VOICEPRINT_IO_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) fn sync_diarizer_backend(state: &AppState) {
    let target_backend = state.call_embedder.backend_id();
    let target_threshold = state.call_embedder.default_threshold();
    let needs_upgrade = state.call_diarizer.lock().backend_id() != target_backend;
    if !needs_upgrade {
        return;
    }
    let mut diarizer = state.call_diarizer.lock();
    if diarizer.backend_id() != target_backend {
        let prev_scope = diarizer.active_source_scope().map(str::to_string);
        let mut next = SpeakerClusterer::new(target_backend, target_threshold, 8);
        next.set_source_scope(prev_scope);
        *diarizer = next;
        tracing::info!(
            backend = target_backend,
            threshold = target_threshold,
            "Upgraded live speaker diarizer backend"
        );
    }
    drop(diarizer);
    owner_voice::refresh_owner_voiceprint_cache(state);
}

/// Ensures the ~14 MB pre-compiled CAM++ CoreML speaker-embedding model (`CamPlusPlus.mlmodelc`)
/// is cached locally on macOS and hot-upgrades `state.call_embedder` onto Apple Neural Engine
/// without blocking app startup or active transcription.
pub(crate) fn spawn_speaker_model_ensure(state: AppState) {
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

fn is_remote_cloud_stt(stt_cfg: &shared_types::SttConfig) -> bool {
    match stt_cfg.provider {
        SttProviderKind::Deepgram => true,
        SttProviderKind::OpenAiCompatible => {
            let base = stt_cfg
                .base_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("https://api.openai.com/v1");
            !agent_bus::is_local_endpoint(base)
        }
        SttProviderKind::LocalWhisper
        | SttProviderKind::AppleSpeech
        | SttProviderKind::LocalWhisperCli => false,
    }
}

pub(crate) fn spawn_call_audio_consumer(state: AppState) {
    let mut seg_rx = state.sys_audio.subscribe_pcm_segments();
    tauri::async_runtime::spawn(async move {
        let mut last_chunk_media_scope: Option<String> = None;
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
            let explicit_recording = state.call_mode_active.load(Ordering::Relaxed)
                || state.store.active_pinned_session().is_some();
            if !explicit_recording && is_remote_cloud_stt(&stt_cfg) {
                // Never silently stream passive background Dashcam system audio to a remote
                // cloud STT provider; background system-audio transcription stays local-only
                // unless the user explicitly started Record / Call Mode or a pinned session.
                state
                    .last_finalized_sys_epoch
                    .fetch_max(epoch, Ordering::SeqCst);
                continue;
            }
            if stt_cfg.provider == SttProviderKind::LocalWhisper {
                // Yield Metal GPU & `large-v3-turbo` mutex to active foreground dictation so live
                // voice typing stays fast while system audio is being transcribed in the background.
                // Segments remain buffered in `seg_rx` (cap 48) so zero transcript lines are lost.
                state
                    .wait_for_dictation_priority_yield(std::time::Duration::from_secs(12))
                    .await;
                if crate::dashcam::should_skip_system_audio_transcription(&state)
                    || state.call_session.lock().active_or_draining_id().is_none()
                {
                    state
                        .last_finalized_sys_epoch
                        .fetch_max(epoch, Ordering::SeqCst);
                    continue;
                }
            }
            let single_model = stt_cfg.provider == SttProviderKind::LocalWhisper
                && !is_dual_model_active(&stt_cfg);
            // Enter `CallFinalGuard` BEFORE advancing `last_finalized_sys_epoch` so the live
            // interim worker never blanks the caption before the finalized segment is ready.
            let _guard = CallFinalGuard::enter(
                &state.call_final_inflight,
                &state.call_interim_abort,
                &state.dictation_priority_count,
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
            let chunk_media_scope = state
                .active_media_scope
                .read()
                .as_ref()
                .map(|s| s.key.clone())
                .or_else(|| {
                    state
                        .focused_window
                        .read()
                        .as_ref()
                        .and_then(extract_media_source_scope)
                        .map(|s| s.key)
                });
            let switched_media = chunk_media_scope.is_some()
                && last_chunk_media_scope.is_some()
                && chunk_media_scope != last_chunk_media_scope;
            last_chunk_media_scope = chunk_media_scope.clone();
            let (prev_line, rolling_prompt) = if switched_media {
                // Don't carry the previous video's trailing words/prompt into a brand-new video.
                (String::new(), None)
            } else {
                build_speaker_rolling_context(&state, TranscriptSpeaker::System)
            };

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
                    let chunk_media_scope_for_turns = chunk_media_scope.clone();
                    let now_ms = state.app_boot_instant.elapsed().as_millis() as u64;
                    let turns = tokio::task::spawn_blocking(move || {
                        sync_diarizer_backend(&state_for_turns);
                        let mut diarizer = state_for_turns.call_diarizer.lock();
                        if chunk_media_scope_for_turns.is_some() {
                            diarizer.set_source_scope(chunk_media_scope_for_turns.clone());
                        }
                        let fallback_last_speaker = if diarizer.active_source_scope().is_some() {
                            diarizer.last_speaker_in_active_scope()
                        } else {
                            state_for_turns
                                .store
                                .recent_transcripts(8)
                                .into_iter()
                                .find(|t| {
                                    t.speaker == TranscriptSpeaker::System
                                        && t.speaker_id.is_some()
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
                                })
                        };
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
                        let chunk_pcm = Arc::new(pcm_for_turns);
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
                            push_recent_record_segment_audio(
                                &state_for_turns.recent_record_segment_audio,
                                seg.id.to_string(),
                                seg.text.clone(),
                                chunk_pcm.clone(),
                            );
                            crate::transcript_sessions::record_live_transcript_segment(
                                &state_for_turns,
                                seg,
                            );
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
                    let _ = crate::dashcam::emit_dashcam_status_async(&state).await;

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
/// Snapshots in-progress speech every ~350ms directly as 16kHz PCM so words appear live
/// mid-sentence with sub-second latency, stabilized via prefix locking so words never
/// collapse or bounce the transcript viewport while yielding immediately to finalized chunks.
pub(crate) fn spawn_call_live_interim_worker(state: AppState) {
    tauri::async_runtime::spawn(async move {
        let mut last_sys_epoch: u64 = 0;
        let mut last_sys_samples: usize = 0;
        let mut sys_has_interim = false;
        let mut sys_stabilizer = call_core::CallInterimStabilizer::new();

        let mut last_mic_epoch: u64 = 0;
        let mut last_mic_samples: usize = 0;
        let mut mic_has_interim = false;
        let mut mic_stabilizer = call_core::CallInterimStabilizer::new();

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
                sys_stabilizer.reset();
                mic_stabilizer.reset();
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
            // Hold live interim passes while a finalized chunk is in flight in BOTH single- and
            // dual-model modes: in dual-model mode, running epoch E+1 early (on its 0.85s overlap)
            // before VoiceTranscribed(E) lands would wipe out epoch E's multi-line interim with a
            // tiny 2-3 word caption and bounce the entire transcript down then back up on confirm.
            if state.call_final_inflight.load(Ordering::SeqCst) > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(35)).await;
                continue;
            }

            // Always yield speculative call interim captions to active foreground dictation so
            // live voice typing gets exclusive access to the streaming Whisper model & Metal GPU.
            // Finalized call turns still capture 100% of the transcript with zero lost words.
            if state.is_dictation_priority_active() {
                state
                    .wait_for_dictation_priority_yield(std::time::Duration::from_millis(250))
                    .await;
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
                sys_stabilizer.reset();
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
                    sys_stabilizer.reset();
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
                    mic_stabilizer.reset();
                }
                last_mic_samples = 0;
            }

            // Minimum 0.35s spoken (5,600 samples) + >= 0.35s new audio since last pass (5,600 samples)
            // (~2.8 Hz updates: avoids 1-syllable hallucinations and tail flicker while staying live).
            const INTERIM_MIN_SAMPLES: usize = 5_600;
            let sys_delta = if sys_epoch != last_sys_epoch {
                sys_samples
            } else {
                sys_samples.saturating_sub(last_sys_samples)
            };
            let sys_ready = sys_samples >= INTERIM_MIN_SAMPLES
                && sys_epoch > finalized_sys
                && (sys_epoch != last_sys_epoch || sys_delta >= INTERIM_MIN_SAMPLES);

            let mic_delta = if mic_epoch != last_mic_epoch {
                mic_samples
            } else {
                mic_samples.saturating_sub(last_mic_samples)
            };
            let mic_ready = mic_active
                && mic_samples >= INTERIM_MIN_SAMPLES
                && mic_epoch > finalized_mic
                && (mic_epoch != last_mic_epoch || mic_delta >= INTERIM_MIN_SAMPLES);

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
            let Some((epoch, pcm_16k)) = snap_res.filter(|(_, buf)| buf.len() >= INTERIM_MIN_SAMPLES) else {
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
            // Always arm `call_interim_abort` (in BOTH single- and dual-model modes) so starting
            // foreground dictation can cancel an in-flight call interim pass mid-decode in <5ms.
            // Dekker ordering: clear `call_interim_abort` BEFORE re-checking priority/final flags
            // so a concurrent `DictationPriorityGuard::enter` or `CallFinalGuard::enter` can never
            // have its `store(true)` overwritten.
            let _ = dual_model;
            state.call_interim_abort.store(false, Ordering::SeqCst);
            if state.is_dictation_priority_active()
                || state.call_final_inflight.load(Ordering::SeqCst) > 0
            {
                continue;
            }
            let abort_flag = Some(state.call_interim_abort.clone());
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
            if state.is_dictation_priority_active()
                || state.call_interim_abort.load(Ordering::SeqCst)
            {
                continue;
            }
            if speaker == TranscriptSpeaker::System
                && crate::dashcam::should_skip_system_audio_transcription(&state)
            {
                continue;
            }

            // Discard if this utterance was already finalized OR a newer finalization started
            // while inference was running (prevents overwriting an in-flight epoch's caption).
            let latest_finalized = match speaker {
                TranscriptSpeaker::System => {
                    state.last_finalized_sys_epoch.load(Ordering::SeqCst)
                }
                TranscriptSpeaker::User => {
                    state.last_finalized_mic_epoch.load(Ordering::SeqCst)
                }
            };
            if epoch <= latest_finalized || state.call_final_inflight.load(Ordering::SeqCst) > 0 {
                continue;
            }

            if let Ok((raw_text, infer_ms, _model_used)) = res {
                let raw_cleaned = raw_text.trim();
                if !is_record_stt_noise(raw_cleaned) {
                    let cleaned = dedup_overlap_prefix(&prev_line, raw_cleaned);
                    if !is_record_stt_noise(&cleaned) {
                        let stabilized = match speaker {
                            TranscriptSpeaker::System => sys_stabilizer.update(epoch, &cleaned),
                            TranscriptSpeaker::User => mic_stabilizer.update(epoch, &cleaned),
                        };
                        if let Some(stable_text) = stabilized {
                            if speaker == TranscriptSpeaker::System {
                                let now_ms = state.app_boot_instant.elapsed().as_millis() as u64;
                                state
                                    .call_echo_dedup
                                    .lock()
                                    .record_system_utterance(&stable_text, now_ms);
                            }
                            emit_call_interim(
                                &state,
                                speaker.clone(),
                                stable_text,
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
        }
    });
}

pub(crate) fn spawn_call_copilot_assist(state: AppState, mode: String, flagged_excerpts: Vec<String>) {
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
            user_text.push_str(&shared_types::redact::wrap_untrusted_context(
                "recording_transcript",
                &formatted_transcript,
            ));
        } else {
            user_text.push_str("\n\n[Recording Transcript]\n(No audio transcribed yet — answer based on the visible screen context.)");
        }

        if let Some(snap) = snapshot_opt.as_ref() {
            if !snap.combined_text.trim().is_empty() {
                let truncated: String = snap.combined_text.chars().take(2400).collect();
                let screen_body = format!(
                    "App: {} — {}\n{}",
                    snap.window.app_name, snap.window.window_title, truncated
                );
                user_text.push_str("\n\n[Visible Screen]\n");
                user_text.push_str(&shared_types::redact::wrap_untrusted_context(
                    "visible_screen",
                    &screen_body,
                ));
            }
        }

        let (_, base_system_prompt, _) = resolve_preset(&settings, Some("call-copilot"));
        let system_prompt = format!(
            "{base_system_prompt}\n\n{}",
            shared_types::redact::UNTRUSTED_CONTEXT_SYSTEM_GUARD
        );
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

pub(crate) fn select_call_inspect_model(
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

pub(crate) fn spawn_call_transcript_inspect(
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
            user_text.push_str(&shared_types::redact::wrap_untrusted_context(
                "surrounding_call_context",
                &lines.join("\n"),
            ));
        }

        if let Some(snap) = snapshot_opt.as_ref() {
            if !snap.combined_text.trim().is_empty() {
                let truncated: String = snap.combined_text.chars().take(2400).collect();
                let screen_body = format!(
                    "App: {} — {}\n{}",
                    snap.window.app_name, snap.window.window_title, truncated
                );
                user_text.push_str("\n\n[Visible Screen]\n");
                user_text.push_str(&shared_types::redact::wrap_untrusted_context(
                    "visible_screen",
                    &screen_body,
                ));
            }
        }

        let system_prompt = format!(
            "{}\n\n{}",
            spec.system_prompt,
            shared_types::redact::UNTRUSTED_CONTEXT_SYSTEM_GUARD
        );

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

/// Cleanly halts any active live dictation or manual PTT session before Record Mode claims the
/// microphone, preserving non-empty typed cards as `Done` and flushing diagnostic traces.
pub(crate) async fn abort_active_mic_dictation_for_call(state: &AppState) {
    state.ptt_toggle_active.store(false, Ordering::Relaxed);
    *state.ptt_pressed_at.lock() = None;
    state.ptt_release_pending.store(false, Ordering::SeqCst);
    state.voice_session_gen.fetch_add(1, Ordering::SeqCst);
    abort_ask_keyword_listener(state);
    crate::cancel_anchor_pill_dictation(state, false);
    crate::cancel_prompt_bar_dictation(state, false);
    if let Some(prev) = state.whisper_preload_task.lock().take() {
        prev.abort();
    }
    if let Some(prev) = state.live_dictation.lock().take() {
        prev.stop_flag.store(true, Ordering::Relaxed);
        prev.handle.abort();
        let cid = prev.card_id.lock().clone();
        let typed = prev.typed_text.lock().clone();
        let engine_snap = prev.engine_snapshot.lock().clone();
        if !crate::dictation::is_dictation_privacy_paused(state) {
            let _ = prev
                .trace_recorder
                .lock()
                .flush_to_disk("preempted_by_call_mic", &engine_snap, None, None);
        }
        if typed.trim().is_empty() {
            state.dismiss_card(&cid);
        } else {
            state.finish_card(&cid, HudCardStatus::Done, Some(typed));
        }
    }
    if state.audio.is_recording()
        && state.voice_flag.lock().is_none()
        && !state.owner_enroll_capture_active.load(Ordering::SeqCst)
    {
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
pub(crate) async fn prepare_system_audio_transcription(state: &AppState, stt_cfg: &shared_types::SttConfig) {
    state.call_interim_abort.store(false, Ordering::SeqCst);
    state.call_echo_dedup.lock().clear();
    let state_for_diarizer = state.clone();
    let _ = tokio::task::spawn_blocking(move || {
        sync_diarizer_backend(&state_for_diarizer);
        let mut diarizer = state_for_diarizer.call_diarizer.lock();
        // Only reset active session clusters when the transcript store is empty; pausing/resuming
        // Record Mode with existing transcripts must keep active clusters & `spk-N` numbering intact
        // so resumed speech never collides with earlier `spk-1` transcripts or breaks merge/rename.
        if state_for_diarizer.store.recent_transcripts(1).is_empty() {
            diarizer.reset_session();
        }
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

pub(crate) async fn drain_call_mic_before_disable(state: &AppState) {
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

pub(crate) async fn set_call_mode_unlocked(state: &AppState, enabled: bool) -> Result<bool, String> {
    set_call_mode_unlocked_with_mic_policy(state, enabled, true).await
}

pub(crate) async fn set_call_mode_unlocked_with_mic_policy(
    state: &AppState,
    enabled: bool,
    allow_auto_mic: bool,
) -> Result<bool, String> {
    if !enabled {
        let keep_dashcam_bg = state.settings.read().dashcam.allows_auto_system_audio()
            && !state.call_paused.load(Ordering::SeqCst);
        let was_active = state.call_mode_active.swap(false, Ordering::SeqCst);
        let was_mic = state.call_mic_active.load(Ordering::SeqCst);
        state.meeting_auto_mic_active.store(false, Ordering::SeqCst);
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
            if was_active {
                let st_seal = state.clone();
                tokio::task::spawn_blocking(move || {
                    let _ = crate::transcript_sessions::seal_active_session_and_sync(
                        &st_seal,
                        shared_types::TranscriptSessionCutoffReason::Stopped,
                        false,
                    );
                });
            }
            emit_call_state(state, 0.0, None);
            crate::always_on_voice::emit_always_on_voice_status(state);
            return Ok(false);
        }

        if state.tool_sys_audio_lease_active.load(Ordering::SeqCst) {
            // An extensibility tool holds an active system-audio transcription lease:
            // exit foreground Record Mode without stopping the shared `sys_audio` capture.
            state.dashcam_sys_audio_active.store(false, Ordering::SeqCst);
            if was_active {
                let st_seal = state.clone();
                tokio::task::spawn_blocking(move || {
                    let _ = crate::transcript_sessions::seal_active_session_and_sync(
                        &st_seal,
                        shared_types::TranscriptSessionCutoffReason::Stopped,
                        false,
                    );
                });
            }
            emit_call_state(state, 0.0, None);
            crate::always_on_voice::emit_always_on_voice_status(state);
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
                if !state_drain.call_mode_active.load(Ordering::SeqCst) {
                    let st_seal = state_drain.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        crate::transcript_sessions::seal_active_session_and_sync(
                            &st_seal,
                            shared_types::TranscriptSessionCutoffReason::Stopped,
                            false,
                        )
                    })
                    .await;
                }
            });
        } else if was_active {
            let st_seal = state.clone();
            tokio::task::spawn_blocking(move || {
                let _ = crate::transcript_sessions::seal_active_session_and_sync(
                    &st_seal,
                    shared_types::TranscriptSessionCutoffReason::Stopped,
                    false,
                );
            });
        }
        if state.dictation_priority_count.load(Ordering::SeqCst) == 0
            && state.call_final_inflight.load(Ordering::SeqCst) == 0
        {
            state.call_interim_abort.store(false, Ordering::SeqCst);
        }
        emit_call_interim(state, TranscriptSpeaker::System, String::new(), None);
        emit_call_interim(state, TranscriptSpeaker::User, String::new(), None);
        emit_call_state(state, 0.0, None);
        crate::always_on_voice::emit_always_on_voice_status(state);
        return Ok(false);
    }

    if state.call_mode_active.load(Ordering::SeqCst) {
        return Ok(true);
    }

    if state.call_paused.load(Ordering::SeqCst) {
        // Keep foreground Transcript drawer open without starting audio capture while the user
        // has explicitly paused transcript recording (Dashcam screen capture remains unaffected).
        state.call_mode_active.store(true, Ordering::SeqCst);
        emit_call_state(state, 0.0, Some("Transcript recording paused".to_string()));
        crate::always_on_voice::emit_always_on_voice_status(state);
        return Ok(true);
    }

    let stt_cfg = state.settings.read().stt.clone();
    let already_mic = state.call_mic_active.load(Ordering::SeqCst);
    let will_take_mic = (allow_auto_mic && already_mic)
        || should_abort_mic_on_call_mode_start(allow_auto_mic, stt_cfg.call_mic_default_on);

    if will_take_mic && !already_mic {
        abort_active_mic_dictation_for_call(state).await;
    }

    // Auto-enable the user's mic ("You") BEFORE starting the system audio tap so macOS CoreAudio
    // initializes the physical input device prior to creating a Process Tap aggregate device.
    // If mic access is unavailable, degrade gracefully to system-audio-only without failing Record Mode.
    let mut mic_started = already_mic && allow_auto_mic;
    if will_take_mic && !already_mic {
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

    let final_mic = if allow_auto_mic {
        mic_started
    } else {
        already_mic
    };
    state.call_mode_active.store(true, Ordering::SeqCst);
    state.call_mic_active.store(final_mic, Ordering::SeqCst);
    state.call_words_since_ai.store(0, Ordering::Relaxed);
    emit_call_state(
        state,
        0.0,
        Some(if final_mic {
            "Listening to call audio + your mic (You)".to_string()
        } else {
            format!(
                "Listening to call audio ({})",
                perception::DefaultSystemAudioCapturer.backend_name()
            )
        }),
    );
    crate::always_on_voice::emit_always_on_voice_status(state);
    Ok(true)
}

pub(crate) async fn persist_last_hud_mode_unlocked(state: &AppState, mode: &str) {
    {
        let mut guard = state.settings.write();
        if guard.last_hud_mode.as_deref() == Some(mode) {
            return;
        }
        guard.last_hud_mode = Some(mode.to_string());
    }
    let settings_lock = state.settings.clone();
    if let Ok(Err(err)) =
        tokio::task::spawn_blocking(move || save_latest_settings(&settings_lock)).await
    {
        tracing::warn!(%err, mode, "failed to persist last HUD mode");
    }
}

/// Starts background Dashcam system-audio capture WITHOUT flipping foreground `call_mode_active`
/// or touching the microphone, so Ask Mode, Privacy Guard, and `call_mic_default_on` remain
/// completely unaffected while Dashcam buffers system speech in the background.
pub(crate) async fn ensure_dashcam_system_audio(state: &AppState) -> Result<bool, String> {
    if state.call_paused.load(Ordering::SeqCst) {
        return Ok(false);
    }
    let cfg = state.settings.read().dashcam.clone();
    if !cfg.allows_auto_system_audio() {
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
    if state.call_paused.load(Ordering::SeqCst) {
        return Ok(false);
    }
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
    let _ = crate::dashcam::emit_dashcam_status_async(state).await;
    Ok(true)
}

/// Stops background Dashcam system-audio capture when Dashcam is paused, disabled, or
/// `auto_system_audio` is turned off (leaves explicit foreground Record Mode untouched unless
/// the caller explicitly stopped it first).
pub(crate) async fn stop_dashcam_background_audio_internal(state: &AppState) {
    let _mode_guard = state.mode_lock.lock().await;
    let was_bg = state.dashcam_sys_audio_active.swap(false, Ordering::SeqCst);
    if state.call_mode_active.load(Ordering::SeqCst)
        || state.tool_sys_audio_lease_active.load(Ordering::SeqCst)
    {
        return;
    }
    if !was_bg && !state.sys_audio.is_active() && state.sys_audio.status().reconnecting.is_none() {
        return;
    }
    if state.meeting_auto_mic_active.swap(false, Ordering::SeqCst)
        && state.call_mic_active.load(Ordering::SeqCst)
    {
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
        crate::always_on_voice::emit_always_on_voice_status(state);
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
    if state.dictation_priority_count.load(Ordering::SeqCst) == 0
        && state.call_final_inflight.load(Ordering::SeqCst) == 0
    {
        state.call_interim_abort.store(false, Ordering::SeqCst);
    }
    emit_call_interim(state, TranscriptSpeaker::System, String::new(), None);
    let _ = crate::dashcam::emit_dashcam_status_async(state).await;
}

/// Starts, stops, or restarts the embedded local MCP + WebSocket server whenever `mcp_enabled`,
/// `mcp_port`, or `dashcam.clips_dir` changes at runtime.
pub(crate) fn sync_local_mcp_server(state: &AppState) {
    let (mcp_enabled, mcp_port, clips_dir) = {
        let s = state.settings.read();
        (s.mcp_enabled, s.mcp_port, s.dashcam.clips_dir.clone())
    };
    *state.mcp_clips_dir.write() = clips_dir;

    let should_resync_tools = {
        let mut slot = state.mcp_server_task.lock();
        if !mcp_enabled {
            let had_server = if let Some((_, handle)) = slot.take() {
                handle.abort();
                true
            } else {
                false
            };
            drop(slot);
            if had_server || !state.tool_registry.list().is_empty() {
                state.tool_supervisor.sync_with_registry(state);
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
            let (snap, frame, _) = collect_now_with_options(&st_for_cap, true, None, 1440, 80)?;
            Ok((snap, frame))
        });
        let st_for_cap_ocr = state.clone();
        let capture_with_ocr_cb: agent_bus::CaptureActiveOptionsCallback =
            Arc::new(move |run_ocr| {
                let (snap, frame, _) =
                    collect_now_with_options(&st_for_cap_ocr, true, Some(run_ocr), 1440, 80)?;
                Ok((snap, frame))
            });
        let st_for_list = state.clone();
        let list_windows_cb = Arc::new(move || {
            let privacy = st_for_list.settings.read().privacy.clone();
            agent_bus::list_visible_windows_with_privacy(&privacy)
        });
        let st_for_summary = state.clone();
        let visible_summary_cb: agent_bus::VisibleSummaryCallback = Arc::new(move || {
            let privacy = st_for_summary.settings.read().privacy.clone();
            let windows = st_for_summary.computer_activity.read().visible_windows.clone();
            windows
                .into_iter()
                .filter(|w| {
                    let info = shared_types::ActiveWindowInfo {
                        app_name: w.app_name.clone(),
                        bundle_id: w.bundle_id.clone(),
                        window_title: w.window_title.clone(),
                        pid: w.pid,
                        ..Default::default()
                    };
                    context_engine::PrivacyGuard::check(&info, &privacy).is_none()
                })
                .collect()
        });
        let st_for_win_cap = state.clone();
        let capture_window_cb = Arc::new(move |selector| {
            let (privacy, enable_ocr) = {
                let s = st_for_win_cap.settings.read();
                (s.privacy.clone(), s.enable_ocr)
            };
            agent_bus::capture_window_with_privacy(
                &selector,
                &privacy,
                enable_ocr,
                st_for_win_cap.store.frames_dir().to_path_buf(),
            )
        });
        let st_for_win_cap_opts = state.clone();
        let capture_window_with_opts_cb: agent_bus::CaptureWindowWithOptionsCallback =
            Arc::new(move |selector, image_opts| {
                let (privacy, enable_ocr) = {
                    let s = st_for_win_cap_opts.settings.read();
                    (s.privacy.clone(), s.enable_ocr)
                };
                agent_bus::capture_window_with_privacy_and_options(
                    &selector,
                    &privacy,
                    enable_ocr,
                    st_for_win_cap_opts.store.frames_dir().to_path_buf(),
                    &image_opts,
                )
            });
        let state_for_dashcam = state.clone();
        let dashcam_status_cb: agent_bus::DashcamStatusCallback =
            Arc::new(move || crate::dashcam::current_dashcam_status(&state_for_dashcam));
        let dev_voice_events_cb: agent_bus::DevVoiceEventsCallback =
            Arc::new(|window_secs, since_ts_ms, kind, query, limit| {
                read_recent_dev_events_since(
                    &dev_recorder_dir(),
                    window_secs,
                    since_ts_ms,
                    kind.as_deref(),
                    query.as_deref(),
                    limit,
                )
            });
        let state_for_bundle = state.clone();
        let dev_voice_bundle_cb: agent_bus::DevVoiceBundleCallback =
            Arc::new(move |id, max_passes, max_log_lines| {
                if let Some(found) = inspect_dev_voice_bundle(
                    &dev_recorder_dir(),
                    &id,
                    max_passes,
                    max_log_lines,
                ) {
                    return Some(found);
                }
                // Fallback: inspect recent in-RAM dictation repro episodes by card/episodeId
                // even if the user never hit Flag on that utterance.
                let trimmed = id.trim();
                let repro = state_for_bundle
                    .recent_dictation_repros
                    .lock()
                    .iter()
                    .rev()
                    .find(|r| r.card_id.eq_ignore_ascii_case(trimmed))
                    .cloned();
                repro.map(|r| {
                    let scrubbed = r.trace.redacted();
                    let trace_val = serde_json::to_value(&scrubbed).unwrap_or_else(|_| json!({}));
                    json!({
                        "bundleKind": "ram_repro",
                        "episodeId": r.card_id,
                        "audioSeconds": (r.pcm_16k.len() as f32 / 16_000.0 * 10.0).round() / 10.0,
                        "traceSummary": summarize_dictation_trace_value(&trace_val, max_passes),
                        "logsTail": snapshot_recent_log_lines(None, max_log_lines),
                        "files": {},
                    })
                })
            });
        let dev_runtime_logs_cb: agent_bus::DevRuntimeLogsCallback =
            Arc::new(|filter, limit| snapshot_recent_log_lines(filter.as_deref(), limit));
        let state_for_runtime = state.clone();
        let runtime_status_cb: agent_bus::RuntimeStatusCallback = Arc::new(move || {
            let s = state_for_runtime.settings.read().clone();
            let focused_raw = state_for_runtime.focused_window.read().clone();
            let (focused_json, submit_policy_json, auto_next_for_focused) = match focused_raw {
                Some(ref w) => {
                    let redacted = state_for_runtime
                        .focused_window_redaction
                        .read()
                        .is_some()
                        || context_engine::PrivacyGuard::check(w, &s.privacy).is_some();
                    let submit_res = crate::adapters_ext::resolve_dictation_submit_for_window(
                        &state_for_runtime,
                        w,
                        &s.stt,
                    );
                    let adapter_target = state_for_runtime.adapter_registry.resolve(w);
                    let auto_next_enabled =
                        crate::attention::is_auto_next_enabled_for_window(&state_for_runtime, w);
                    let win_json = if redacted {
                        json!({
                            "redacted": true,
                            "appName": w.app_name,
                        })
                    } else {
                        json!({
                            "redacted": false,
                            "appName": w.app_name,
                            "windowTitle": shared_types::redact::redact_secrets_and_pii(&w.window_title),
                            "url": w.url.as_deref().map(shared_types::redact::redact_url),
                            "contextLabel": w.context_label,
                            "contextKey": w.context_key,
                            "pid": w.pid,
                            "editable": w.focused_element_editable,
                            "adapterId": adapter_target.adapter_id,
                        })
                    };
                    (
                        Some(win_json),
                        Some(json!({
                            "policy": format!("{:?}", submit_res.policy),
                            "submitKey": format!("{:?}", submit_res.submit_key),
                        })),
                        Some(auto_next_enabled),
                    )
                }
                None => (None, None, None),
            };
            let (vad_epoch, active_vad_samples) = state_for_runtime.audio.vad_progress();
            let live_dictation_info = {
                let guard = state_for_runtime.live_dictation.lock();
                guard.as_ref().map(|sess| {
                    json!({
                        "active": !sess.stop_flag.load(Ordering::Relaxed),
                        "autoArmed": sess.auto_armed,
                        "cardId": sess.card_id.lock().clone(),
                        "lastInferMs": *sess.last_infer_ms.lock(),
                    })
                })
            };
            let attention_snap = state_for_runtime.attention_queue.write().snapshot(
                Utc::now(),
                state_for_runtime.thread_watches.active_count(),
            );
            json!({
                "appVersion": env!("CARGO_PKG_VERSION"),
                "gitHead": current_git_head_cached(),
                "stt": {
                    "provider": s.stt.provider,
                    "model": s.stt.model,
                    "streamingModel": s.stt.streaming_model,
                    "language": s.stt.language,
                    "vadEnabled": s.stt.enable_vad,
                    "vadThreshold": s.stt.vad_threshold,
                    "smartTurnAvailable": is_smart_turn_available(),
                    "dictationAutoSubmitEnabled": s.stt.dictation_auto_submit_enabled,
                    "dictationAutoSubmitMode": s.stt.dictation_auto_submit_mode,
                    "autoSubmitAccelerateOnSwitch": s.stt.auto_submit_accelerate_on_switch,
                    "askAutoSendEnabled": s.stt.ask_auto_send_enabled,
                    "alwaysOnVoiceType": s.stt.always_on_voice_type,
                    "alwaysOnVoiceScope": s.stt.always_on_voice_scope,
                    "alwaysOnMuted": state_for_runtime.always_on_voice_muted.load(Ordering::Relaxed),
                    "ownerVoiceLockEnabled": s.stt.owner_voice_lock_enabled,
                },
                "audio": {
                    "micRecording": state_for_runtime.audio.is_recording(),
                    "devRingPrivacyPaused": state_for_runtime.audio.is_dev_ring_privacy_paused(),
                    "vadEpoch": vad_epoch,
                    "activeVadSamples": active_vad_samples,
                    "callModeActive": state_for_runtime.call_mode_active.load(Ordering::Relaxed),
                    "liveDictation": live_dictation_info,
                },
                "autoNext": {
                    "flowAutoAdvance": state_for_runtime.thread_watches.flow_auto_advance(),
                    "enabledForFocusedApp": auto_next_for_focused,
                    "mode": s.attention_auto_next_mode,
                    "disabledApps": s.attention_auto_next_disabled_apps,
                    "activeAttentionItems": attention_snap.total_count,
                    "snoozedAttentionItems": attention_snap.snoozed_count,
                    "activeWatches": attention_snap.active_watches,
                },
                "devRecorder": {
                    "enabled": effective_dev_recorder_enabled(&s.dev_recorder),
                    "dir": dev_recorder_dir().to_string_lossy().to_string(),
                },
                "focusedWindow": focused_json,
                "focusedSubmitResolution": submit_policy_json,
            })
        });
        let busy_state = state.clone();
        let bus_state = BusServerState::new(
            state.mcp_token.read().clone(),
            state.store.clone(),
            state.cards.clone(),
            state.events_tx.clone(),
            Some(capture_cb),
        )
        .with_shared_token(state.mcp_token.clone())
        .with_active_capture_with_ocr(capture_with_ocr_cb)
        .with_window_capture_callbacks(list_windows_cb, capture_window_cb)
        .with_window_capture_with_options_callback(capture_window_with_opts_cb)
        .with_browser_tabs_callback({
            let st = state.clone();
            Arc::new(move |running_apps: &[String]| {
                let privacy = st.settings.read().privacy.clone();
                agent_bus::list_browser_tabs_with_privacy(&privacy, running_apps)
            })
        })
        .with_visible_summary_callback(visible_summary_cb)
        .with_dashcam_status_callback(dashcam_status_cb)
        .with_dev_telemetry_callbacks(
            dev_voice_events_cb,
            dev_voice_bundle_cb,
            dev_runtime_logs_cb,
            runtime_status_cb,
        )
        .with_dev_tools_enabled_callback({
            let st = state.clone();
            Arc::new(move || effective_dev_recorder_enabled(&st.settings.read().dev_recorder))
        })
        .with_foreground_busy_callback(Arc::new(move || busy_state.foreground_busy_reasons()))
        .with_clips_dir(state.mcp_clips_dir.clone())
        .with_mcp_usage(state.mcp_usage.clone())
        .with_git_head(current_git_head_cached())
        .with_attention_queue(
            state.attention_queue.clone(),
            state.thread_watches.active_count_arc(),
            state.thread_watches.flow_auto_advance_arc(),
        )
        .with_attention_callbacks(
            {
                let st = state.clone();
                Arc::new(move || crate::attention::current_snapshot(&st))
            },
            {
                let st = state.clone();
                Arc::new(move |req| crate::attention::upsert_item(&st, req))
            },
            {
                let st = state.clone();
                Arc::new(move |id_or_key| crate::attention::resolve_item(&st, id_or_key))
            },
        )
        .with_tool_runtime(
            state.tool_registry.clone(),
            state.tool_tokens.clone(),
            state.transcription_leases.clone(),
            crate::tools::extensibility::build_tool_bus_bridge(state),
        );
        let handle = tauri::async_runtime::spawn(async move {
            if let Err(err) = serve_local_server(mcp_port, bus_state).await {
                tracing::error!(%err, mcp_port, "local MCP/WS server exited with error");
            }
        });
        *slot = Some((mcp_port, handle));
        true
    };
    if should_resync_tools {
        state.tool_supervisor.sync_with_registry(state);
        tauri::async_runtime::spawn_blocking(|| {
            let refreshed = crate::mcp_installer::refresh_outdated_mcp_rules();
            if !refreshed.is_empty() {
                tracing::info!(
                    ?refreshed,
                    "auto-refreshed managed MCP auto-context rules on startup"
                );
            }
        });
    }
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
    let _ = crate::dashcam::emit_dashcam_status_async(state).await;
    Ok(active)
}

/// Pauses or resumes transcript recording (system audio + call mic) independently of Dashcam
/// screen capture and without sealing or clearing the active transcript session.
pub(crate) async fn set_call_paused_internal(
    state: &AppState,
    paused: bool,
) -> Result<bool, String> {
    if paused {
        let _mode_guard = state.mode_lock.lock().await;
        let was_paused = state.call_paused.swap(true, Ordering::SeqCst);
        if was_paused {
            emit_call_state(state, 0.0, Some("Transcript recording paused".to_string()));
            let _ = crate::dashcam::emit_dashcam_status_async(state).await;
            return Ok(true);
        }

        let was_mic = state.call_mic_active.load(Ordering::SeqCst);
        state.call_mic_before_pause.store(was_mic, Ordering::SeqCst);
        state.meeting_auto_mic_active.store(false, Ordering::SeqCst);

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

        state.dashcam_sys_audio_active.store(false, Ordering::SeqCst);
        state.call_interim_abort.store(true, Ordering::SeqCst);
        state.audio.set_external_sys_rms(0.0);
        if !state.tool_sys_audio_lease_active.load(Ordering::SeqCst)
            && (state.sys_audio.is_active() || state.sys_audio.status().reconnecting.is_some())
        {
            let sys_audio = state.sys_audio.clone();
            let _ = tokio::task::spawn_blocking(move || sys_audio.stop()).await;
        }
        if state.dictation_priority_count.load(Ordering::SeqCst) == 0
            && state.call_final_inflight.load(Ordering::SeqCst) == 0
        {
            state.call_interim_abort.store(false, Ordering::SeqCst);
        }
        emit_call_interim(state, TranscriptSpeaker::System, String::new(), None);
        emit_call_interim(state, TranscriptSpeaker::User, String::new(), None);
        emit_call_state(state, 0.0, Some("Transcript recording paused".to_string()));
        crate::always_on_voice::emit_always_on_voice_status(state);
        drop(_mode_guard);
        let _ = crate::dashcam::emit_dashcam_status_async(state).await;
        return Ok(true);
    }

    let should_resume_dashcam_bg = {
        let _mode_guard = state.mode_lock.lock().await;
        state.call_paused.store(false, Ordering::SeqCst);

        if state.call_mode_active.load(Ordering::SeqCst) {
            let stt_cfg = state.settings.read().stt.clone();
            let want_mic = state.call_mic_before_pause.swap(false, Ordering::SeqCst);
            let mut mic_started = state.call_mic_active.load(Ordering::SeqCst);

            if want_mic && !mic_started {
                abort_active_mic_dictation_for_call(state).await;
                let audio = state.audio.clone();
                let vad_threshold = stt_cfg.vad_threshold;
                match tokio::task::spawn_blocking(move || audio.configure_vad(true, vad_threshold))
                    .await
                {
                    Ok(Ok(())) => {
                        mic_started = true;
                    }
                    Ok(Err(err)) => {
                        tracing::warn!(%err, "failed to restore You mic on transcript resume; continuing with system audio");
                    }
                    Err(err) => {
                        tracing::warn!(%err, "call mic worker error on transcript resume; continuing with system audio");
                    }
                }
            }

            if !state.sys_audio.is_active() {
                let sys_audio = state.sys_audio.clone();
                let start_res = tokio::task::spawn_blocking(move || sys_audio.start())
                    .await
                    .map_err(|e| format!("call audio worker error: {e}"))?;
                if let Err(err) = start_res {
                    state.call_paused.store(true, Ordering::SeqCst);
                    state.call_mic_before_pause.store(want_mic, Ordering::SeqCst);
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
                    let msg = format!("Call audio failed to resume: {err}");
                    emit_call_state(state, 0.0, Some(msg.clone()));
                    return Err(msg);
                }
                prepare_system_audio_transcription(state, &stt_cfg).await;
            }
            if !state.call_session.lock().is_active() {
                state.call_session.lock().begin_session();
            }

            state.call_mic_active.store(mic_started, Ordering::SeqCst);
            emit_call_state(
                state,
                state.sys_audio.current_level(),
                Some(if mic_started {
                    "Transcript recording resumed (call audio + your mic)".to_string()
                } else {
                    "Transcript recording resumed".to_string()
                }),
            );
            crate::always_on_voice::emit_always_on_voice_status(state);
            false
        } else {
            state.call_mic_before_pause.store(false, Ordering::SeqCst);
            emit_call_state(state, 0.0, None);
            state.settings.read().dashcam.allows_auto_system_audio()
        }
    };

    if should_resume_dashcam_bg {
        let _ = ensure_dashcam_system_audio(state).await;
    }
    let _ = crate::dashcam::emit_dashcam_status_async(state).await;
    Ok(false)
}

pub(crate) async fn switch_hud_mode_internal(state: &AppState, mode: &str) -> Result<AppSettings, String> {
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
            let (prev_kind, prev_mode) = {
                let mut guard = state.settings.write();
                let prev = guard.active_target.kind.clone();
                let prev_m = guard.last_hud_mode.clone();
                guard.active_target.kind = next_kind.clone();
                guard.last_hud_mode = Some(mode.to_string());
                (prev, prev_m)
            };
            let settings_lock = state.settings.clone();
            if let Err(err) =
                tokio::task::spawn_blocking(move || save_latest_settings(&settings_lock))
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

pub(crate) async fn toggle_call_mic_internal(state: &AppState) -> Result<bool, String> {
    let _mode_guard = state.mode_lock.lock().await;
    if state.call_paused.load(Ordering::SeqCst) {
        emit_call_state(state, 0.0, Some("Transcript recording paused".to_string()));
        return Ok(false);
    }
    if !state.call_mode_active.load(Ordering::SeqCst) {
        // Composable Mic tool: automatically spin up the transcript session (without forcing mic yet)
        // so clicking Mic works anytime without needing to switch into a legacy mode first.
        set_call_mode_unlocked_with_mic_policy(state, true, false).await?;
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
    let in_detected_meeting =
        context_engine::detect_active_meeting_from_activity(&state.computer_activity.read())
            .is_some();
    state.call_mic_active.store(next, Ordering::SeqCst);
    // Explicit user toggle supersedes automatic meeting mic management for this meeting.
    state.meeting_auto_mic_active.store(false, Ordering::SeqCst);
    state
        .meeting_mic_user_muted
        .store(in_detected_meeting && !next, Ordering::SeqCst);
    // Persist the user's mic preference so future Record Mode sessions remember it, except when
    // muting mid-meeting (one-off mute during a call shouldn't permanently disable "You" capture
    // for all future meetings).
    if should_persist_call_mic_default_on(next, in_detected_meeting) {
        let to_save = {
            let mut s = state.settings.write();
            s.stt.call_mic_default_on = next;
            s.clone()
        };
        let _ = state
            .events_tx
            .send(HudEvent::SettingsUpdated(Box::new(to_save)));
        spawn_save_settings(state.settings.clone());
    }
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
    crate::always_on_voice::emit_always_on_voice_status(state);
    Ok(next)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn should_auto_enable_meeting_mic(
    meeting_active: bool,
    sys_audio_active: bool,
    skip_sys_audio: bool,
    passive_remote_cloud_stt: bool,
    call_mic_active: bool,
    user_muted_this_meeting: bool,
    mic_recording_or_dictating: bool,
    mic_startup_deferred: bool,
) -> bool {
    meeting_active
        && sys_audio_active
        && !skip_sys_audio
        && !passive_remote_cloud_stt
        && !call_mic_active
        && !user_muted_this_meeting
        && !mic_recording_or_dictating
        && !mic_startup_deferred
}

pub(crate) fn should_persist_call_mic_default_on(next: bool, in_detected_meeting: bool) -> bool {
    next || !in_detected_meeting
}

/// Automatically arms/disarms `call_mic_active` ("You") whenever a live video/audio meeting is
/// detected alongside an active system-audio capture session (foreground Record Mode or passive
/// Dashcam), so the user's own voice is captured alongside remote participants without requiring
/// manual mic toggling. Steady-state ticks are lock-free and allocate nothing.
pub(crate) async fn sync_meeting_auto_mic(state: &AppState, meeting_app: Option<&str>) {
    let meeting_active = meeting_app.is_some();
    if !meeting_active {
        state.meeting_mic_user_muted.store(false, Ordering::SeqCst);
        if !state.meeting_auto_mic_active.load(Ordering::Relaxed) {
            return;
        }
        let _mode_guard = state.mode_lock.lock().await;
        if state.meeting_auto_mic_active.swap(false, Ordering::SeqCst)
            && state.call_mic_active.load(Ordering::SeqCst)
        {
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
            emit_call_state(state, state.sys_audio.current_level(), None);
            crate::always_on_voice::emit_always_on_voice_status(state);
            tracing::info!("disarmed auto-started meeting mic capture after meeting ended");
        }
        return;
    }

    let sys_audio_active = state.is_any_system_audio_session_active();
    let skip_sys_audio = crate::dashcam::should_skip_system_audio_transcription(state);
    let explicit_recording = state.call_mode_active.load(Ordering::Relaxed)
        || state.store.active_pinned_session().is_some();
    let (passive_blocked, vad_threshold) = {
        let s = state.settings.read();
        (
            !explicit_recording
                && (is_remote_cloud_stt(&s.stt) || !s.dashcam.allows_auto_system_audio()),
            s.stt.vad_threshold,
        )
    };

    // If system audio paused or switched to privacy-redacted/unconsented/cloud-only mid-meeting,
    // disarm any auto-started meeting mic promptly.
    if state.meeting_auto_mic_active.load(Ordering::Relaxed)
        && (!sys_audio_active || skip_sys_audio || passive_blocked)
    {
        let _mode_guard = state.mode_lock.lock().await;
        if state.meeting_auto_mic_active.swap(false, Ordering::SeqCst)
            && state.call_mic_active.load(Ordering::SeqCst)
        {
            drain_call_mic_before_disable(state).await;
            let (enable_vad, always_on, threshold) = {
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
            let _ = tokio::task::spawn_blocking(move || audio.configure_vad(effective_vad, threshold))
                .await;
            emit_call_interim(state, TranscriptSpeaker::User, String::new(), None);
            emit_call_state(state, state.sys_audio.current_level(), None);
            crate::always_on_voice::emit_always_on_voice_status(state);
        }
        return;
    }

    let mic_busy = state.audio.is_recording() || state.live_dictation.lock().is_some();
    if !should_auto_enable_meeting_mic(
        true,
        sys_audio_active,
        skip_sys_audio,
        passive_blocked,
        state.call_mic_active.load(Ordering::Relaxed),
        state.meeting_mic_user_muted.load(Ordering::Relaxed),
        mic_busy,
        state.mic_startup_deferred.load(Ordering::Relaxed),
    ) {
        return;
    }

    let _mode_guard = state.mode_lock.lock().await;
    // Re-validate under `mode_lock` so a concurrent toggle or dictation start always wins.
    let mic_busy_locked = state.audio.is_recording() || state.live_dictation.lock().is_some();
    if !should_auto_enable_meeting_mic(
        true,
        state.is_any_system_audio_session_active(),
        crate::dashcam::should_skip_system_audio_transcription(state),
        passive_blocked,
        state.call_mic_active.load(Ordering::SeqCst),
        state.meeting_mic_user_muted.load(Ordering::SeqCst),
        mic_busy_locked,
        state.mic_startup_deferred.load(Ordering::Relaxed),
    ) {
        return;
    }

    let audio = state.audio.clone();
    match tokio::task::spawn_blocking(move || audio.configure_vad(true, vad_threshold)).await {
        Ok(Ok(())) => {
            {
                let mut sess = state.call_session.lock();
                if !sess.is_active() {
                    sess.begin_session();
                }
            }
            state.call_mic_active.store(true, Ordering::SeqCst);
            state.meeting_auto_mic_active.store(true, Ordering::SeqCst);
            emit_call_state(
                state,
                state.sys_audio.current_level(),
                Some("Capturing meeting audio + your mic (You)".to_string()),
            );
            crate::always_on_voice::emit_always_on_voice_status(state);
            tracing::info!(
                meeting = ?meeting_app,
                "auto-enabled meeting mic capture (You) for active meeting"
            );
        }
        Ok(Err(err)) => {
            tracing::warn!(%err, meeting = ?meeting_app, "failed to auto-enable meeting mic capture");
        }
        Err(err) => {
            tracing::warn!(%err, meeting = ?meeting_app, "meeting auto-mic worker error");
        }
    }
}

#[cfg(test)]
mod egress_tests {
    use super::is_remote_cloud_stt;
    use shared_types::{SttConfig, SttProviderKind};

    #[test]
    fn classifies_local_vs_remote_cloud_stt_for_passive_dashcam_guard() {
        let mut cfg = SttConfig {
            provider: SttProviderKind::LocalWhisper,
            ..Default::default()
        };
        assert!(!is_remote_cloud_stt(&cfg));

        cfg.provider = SttProviderKind::AppleSpeech;
        assert!(!is_remote_cloud_stt(&cfg));

        cfg.provider = SttProviderKind::Deepgram;
        assert!(is_remote_cloud_stt(&cfg));

        cfg.provider = SttProviderKind::OpenAiCompatible;
        cfg.base_url = None;
        assert!(is_remote_cloud_stt(&cfg));

        cfg.base_url = Some("http://127.0.0.1:8080/v1".to_string());
        assert!(!is_remote_cloud_stt(&cfg));

        cfg.base_url = Some("https://api.groq.com/openai/v1".to_string());
        assert!(is_remote_cloud_stt(&cfg));
    }

    #[test]
    fn meeting_auto_mic_policy_guards_privacy_mute_and_onboarding() {
        use super::{should_auto_enable_meeting_mic, should_persist_call_mic_default_on};

        // Active meeting + local system audio -> auto-enable You mic.
        assert!(should_auto_enable_meeting_mic(
            true, true, false, false, false, false, false, false
        ));
        // Not in a meeting or no system audio capture -> never auto-enable.
        assert!(!should_auto_enable_meeting_mic(
            false, true, false, false, false, false, false, false
        ));
        assert!(!should_auto_enable_meeting_mic(
            true, false, false, false, false, false, false, false
        ));
        // Privacy paused / redacted or passive remote cloud STT -> never auto-enable.
        assert!(!should_auto_enable_meeting_mic(
            true, true, true, false, false, false, false, false
        ));
        assert!(!should_auto_enable_meeting_mic(
            true, true, false, true, false, false, false, false
        ));
        // Already enabled, user muted for this meeting, active PTT dictation, or onboarding -> skip.
        assert!(!should_auto_enable_meeting_mic(
            true, true, false, false, true, false, false, false
        ));
        assert!(!should_auto_enable_meeting_mic(
            true, true, false, false, false, true, false, false
        ));
        assert!(!should_auto_enable_meeting_mic(
            true, true, false, false, false, false, true, false
        ));
        assert!(!should_auto_enable_meeting_mic(
            true, true, false, false, false, false, false, true
        ));

        // Muting mid-meeting should NOT permanently clobber `call_mic_default_on` for future meetings.
        assert!(!should_persist_call_mic_default_on(false, true));
        assert!(should_persist_call_mic_default_on(true, true));
        assert!(should_persist_call_mic_default_on(false, false));
        assert!(should_persist_call_mic_default_on(true, false));
    }
}
