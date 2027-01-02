//! Own-Voice Print ("Voice Lock") enrollment, local gold fine-tuning archival, and
//! sub-2ms Apple Neural Engine speaker verification.
//!
//! Design goals:
//! - **Zero extra latency / zero Metal GPU contention:** Reuses the existing `HybridSpeakerEmbedder`
//!   (`CamPlusPlus` 192-D CoreML model on Apple Neural Engine, ~1.7 ms/call) and caches the owner's
//!   centroid in RAM (`AppState.owner_voiceprint`) so hot-path checks perform zero disk I/O.
//! - **Fine-tuning ready from day 1:** Every prompted enrollment sample can be saved into
//!   `VoiceDatasetStore` as a private (`0600`) 16 kHz mono WAV + `VoiceLabelQuality::GoldUserEdit`
//!   record (`app_category: "voice_enrollment"`), feeding `personal_lora` directly and enabling
//!   future voiceprint re-embedding if the speaker model upgrades.

use std::sync::atomic::Ordering;

use dictation_core::voiceprint::{
    cosine_similarity, verify_owner_embedding, OwnerVerifyOutcome, SavedVoiceprint,
    SpeakerEmbedder, OWNER_VERIFY_MIN_SAMPLES,
};
use shared_types::{
    HudCardStatus, HudEvent, OwnerVoiceSampleResult, OwnerVoiceTestResult, OwnerVoiceprintStatus,
    VoiceState,
};
use tauri::State;

use crate::{
    save_latest_settings, spawn_speaker_model_ensure, AppState, VOICEPRINT_IO_LOCK,
};

/// Rebuilds the owner voiceprint centroid from all currently archived enrollment WAV clips so
/// removing or replacing an individual sample completely eliminates the old clip's embedding.
/// Clears the owner voiceprint when no clips remain.
pub(crate) fn rebuild_owner_voiceprint_from_clips(
    state: &AppState,
) -> Result<Option<SavedVoiceprint>, String> {
    let backend_id = state.call_embedder.backend_id();
    let clips = state.voice_dataset.list_enrollment_clips();
    if clips.is_empty() {
        let _io_guard = VOICEPRINT_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        state
            .voiceprints
            .clear_owner()
            .map_err(|e| format!("Failed to clear owner voiceprint: {e}"))?;
        *state.owner_voiceprint.write() = None;
        state.clear_owner_verified();
        return Ok(None);
    }

    let mut embeddings: Vec<Vec<f32>> = Vec::with_capacity(clips.len());
    for clip in &clips {
        match state.voice_dataset.read_enrollment_clip_pcm_16khz(&clip.id) {
            Ok(pcm) => {
                if let Some(emb) = state.call_embedder.embed(&pcm) {
                    embeddings.push(emb);
                } else {
                    tracing::warn!(
                        clip_id = %clip.id,
                        "skipped archived enrollment clip with unextractable embedding during rebuild"
                    );
                }
            }
            Err(err) => {
                tracing::warn!(
                    clip_id = %clip.id,
                    %err,
                    "failed to read archived enrollment clip during voiceprint rebuild"
                );
            }
        }
    }

    let _io_guard = VOICEPRINT_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let rebuilt = state
        .voiceprints
        .replace_owner_embeddings(backend_id, &embeddings)
        .map_err(|e| format!("Failed to rebuild owner voiceprint: {e}"))?;
    *state.owner_voiceprint.write() = rebuilt.clone();
    if rebuilt.is_none() {
        state.clear_owner_verified();
    }
    Ok(rebuilt)
}

async fn disable_owner_voice_lock_if_enabled(st: &AppState) {
    let updated_settings = {
        let mut s = st.settings.write();
        if s.stt.owner_voice_lock_enabled {
            s.stt.owner_voice_lock_enabled = false;
            Some(s.clone())
        } else {
            None
        }
    };
    if let Some(next_settings) = updated_settings {
        let settings_lock = st.settings.clone();
        if let Ok(Err(err)) =
            tokio::task::spawn_blocking(move || save_latest_settings(&settings_lock)).await
        {
            tracing::warn!(%err, "failed to persist cleared owner_voice_lock_enabled");
        }
        let _ = st
            .events_tx
            .send(HudEvent::SettingsUpdated(Box::new(next_settings)));
    }
}

/// Refreshes the in-RAM cached owner voiceprint for the currently active speaker backend.
pub fn refresh_owner_voiceprint_cache(state: &AppState) {
    let active_backend = state.call_embedder.backend_id();
    let _io_guard = VOICEPRINT_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let loaded = state.voiceprints.load_owner(active_backend);
    *state.owner_voiceprint.write() = loaded;
}

/// Builds a complete UI status snapshot for the owner voiceprint & enrollment dataset clips.
pub fn build_owner_voiceprint_status(state: &AppState) -> OwnerVoiceprintStatus {
    let active_backend = state.call_embedder.backend_id().to_string();
    let neural_ane_ready = state.call_embedder.is_neural_active();

    let (active_owner, any_owner) = {
        let _io_guard = VOICEPRINT_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let active_owner = state.voiceprints.load_owner(&active_backend);
        let any_owner = state.voiceprints.load_any_owner();
        *state.owner_voiceprint.write() = active_owner.clone();
        (active_owner, any_owner)
    };

    let (enrolled, sample_count, backend_id, needs_re_enroll) = match active_owner {
        Some(vp) => (true, vp.sample_count, vp.backend_id, false),
        None => match any_owner {
            Some(legacy) => (
                false,
                legacy.sample_count,
                legacy.backend_id,
                true,
            ),
            None => (false, 0, active_backend.clone(), false),
        },
    };

    let (enabled, strict_manual, threshold) = {
        let s = state.settings.read();
        (
            s.stt.owner_voice_lock_enabled,
            s.stt.owner_voice_lock_strict_manual,
            s.stt.owner_voice_lock_threshold,
        )
    };

    let enrollment_clips = state.voice_dataset.list_enrollment_clips();
    let enrollment_clips_saved = enrollment_clips.len();
    let dataset_dir = state.voice_dataset.root_dir().to_string_lossy().into_owned();

    OwnerVoiceprintStatus {
        enrolled,
        sample_count,
        backend_id,
        active_backend_id: active_backend,
        needs_re_enroll,
        neural_ane_ready,
        threshold,
        enabled,
        strict_manual,
        enrollment_clips_saved,
        dataset_dir,
        enrollment_clips,
    }
}

/// Maximum trailing 16 kHz audio fed into Voice Lock (`verify_owner_pcm`) per check (3 s).
/// CAM++ speaker embeddings saturate well within 2–3 s, so capping bounds both the PCM clone
/// and Silero speech extraction cost when an utterance enters with a longer window.
pub const OWNER_VERIFY_MAX_PROBE_SAMPLES: usize = 16_000 * 3;

/// Returns the exact trailing probe window scored by [`verify_owner_pcm`].
pub(crate) fn slice_owner_verify_probe(pcm_16k: &[f32]) -> &[f32] {
    if pcm_16k.len() > OWNER_VERIFY_MAX_PROBE_SAMPLES {
        &pcm_16k[pcm_16k.len() - OWNER_VERIFY_MAX_PROBE_SAMPLES..]
    } else {
        pcm_16k
    }
}

/// Runs a sub-2ms ANE speaker check against the in-RAM cached owner voiceprint.
///
/// Returns:
/// - `None` if no owner voiceprint is active for the current backend, audio is `< 0.5 s`, or
///   the embedder couldn't extract a voiced embedding (caller should not hard-reject).
/// - `Some(OwnerVerifyOutcome::Accept { .. })` when the voice matches the enrolled owner.
/// - `Some(OwnerVerifyOutcome::Reject { .. })` when the voice is another speaker or matches an
///   active YouTube/remote speaker cluster strongly.
pub fn verify_owner_pcm(
    state: &AppState,
    pcm_16k: &[f32],
    threshold: f32,
) -> Option<OwnerVerifyOutcome> {
    verify_owner_pcm_with_min_voiced(state, pcm_16k, threshold, OWNER_VERIFY_MIN_SAMPLES)
}

/// Selects remote speaker centroids from `call_diarizer` that can physically bleed out of the
/// speakers into the microphone right now.
///
/// - When system audio is silent (`!system_audio_speaking`), returns empty — an idle Dashcam
///   loopback session or a meeting that ended minutes ago cannot bleed through silent speakers.
/// - When system audio is actively speaking, restricts rivals to clusters belonging to the
///   currently active media/call `source_scope` so stale speakers from earlier tabs/calls do not
///   interfere with the active playback scope.
pub(crate) fn select_active_rival_centroids(
    system_audio_speaking: bool,
    active_scope: Option<&str>,
    clusters: &[call_core::diarization::SpeakerCluster],
    expected_dim: usize,
) -> Vec<Vec<f32>> {
    if !system_audio_speaking || expected_dim == 0 {
        return Vec::new();
    }
    clusters
        .iter()
        .filter(|c| {
            c.centroid.len() == expected_dim && c.source_scope.as_deref() == active_scope
        })
        .map(|c| c.centroid.clone())
        .collect()
}

/// Variant of [`verify_owner_pcm`] that requires at least `min_voiced_samples` (clamped at or
/// above `OWNER_VERIFY_MIN_SAMPLES`) of Silero-confirmed voiced speech inside the trailing probe
/// window before scoring. Used by mid-session Voice Lock so a 3 s tail dominated by a thinking
/// pause + brief soft resume onset returns `None` instead of a noisy low-similarity reject.
pub fn verify_owner_pcm_with_min_voiced(
    state: &AppState,
    pcm_16k: &[f32],
    threshold: f32,
    min_voiced_samples: usize,
) -> Option<OwnerVerifyOutcome> {
    let min_voiced = min_voiced_samples.max(OWNER_VERIFY_MIN_SAMPLES);
    if pcm_16k.len() < min_voiced {
        return None;
    }
    let probe_pcm = slice_owner_verify_probe(pcm_16k);
    let active_backend = state.call_embedder.backend_id();
    let owner_vp = state.owner_voiceprint.read().clone()?;
    if owner_vp.backend_id != active_backend || owner_vp.embedding.is_empty() {
        return None;
    }

    // Strip non-speech inhales, sighs, keyboard clicks, and leading preroll silence via Silero VAD
    // before computing the speaker embedding so a pre-speech breath can never drag an owner's
    // cosine similarity below threshold and chop the opening of their sentence.
    let speech_only_owned = perception::silero_vad::extract_human_speech_pcm(
        probe_pcm,
        perception::silero_vad::DEFAULT_SILERO_SPEECH_THRESHOLD,
    );
    let embed_pcm: &[f32] = match speech_only_owned.as_deref() {
        Some(voiced) if voiced.len() < min_voiced => return None,
        Some(voiced) => voiced,
        None => probe_pcm,
    };

    let candidate_emb = state.call_embedder.embed(embed_pcm)?;
    if candidate_emb.len() != owner_vp.embedding.len() {
        return None;
    }

    // Only supply remote speaker centroids as rival voiceprints when system audio is actually
    // speaking/recently active — idle Dashcam loopback cannot physically bleed into the mic, and
    // scoping to `active_source_scope()` prevents stale speakers from earlier calls/tabs from
    // vetoing the owner.
    let system_audio_speaking =
        crate::always_on_voice::is_system_audio_recently_speaking(state);
    let rival_vecs: Vec<Vec<f32>> = if system_audio_speaking {
        let diarizer = state.call_diarizer.lock();
        if diarizer.backend_id() == active_backend {
            select_active_rival_centroids(
                true,
                diarizer.active_source_scope(),
                diarizer.clusters(),
                candidate_emb.len(),
            )
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let rival_refs: Vec<&[f32]> = rival_vecs.iter().map(|v| v.as_slice()).collect();

    Some(verify_owner_embedding(
        &owner_vp.embedding,
        &candidate_emb,
        threshold,
        &rival_refs,
    ))
}

async fn stop_conflicting_mic_sessions_for_enrollment(state: &AppState) {
    state.ptt_toggle_active.store(false, Ordering::Relaxed);
    *state.ptt_pressed_at.lock() = None;
    state.ptt_release_pending.store(false, Ordering::SeqCst);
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
    if state.audio.is_recording() && state.voice_flag.lock().is_none() {
        let audio = state.audio.clone();
        let _ = tokio::task::spawn_blocking(move || audio.stop_and_take_pcm_16khz()).await;
    }
    let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
        state: VoiceState::Idle,
        level: 0.0,
        message: None,
    });
}

#[tauri::command]
pub async fn get_owner_voiceprint_status(
    state: State<'_, AppState>,
) -> Result<OwnerVoiceprintStatus, String> {
    if !state.call_embedder.is_neural_active() {
        spawn_speaker_model_ensure(state.inner().clone());
    }
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || build_owner_voiceprint_status(&st))
        .await
        .map_err(|e| format!("voiceprint status worker error: {e}"))
}

#[tauri::command]
pub async fn start_owner_voice_capture(state: State<'_, AppState>) -> Result<(), String> {
    let st = state.inner();
    if st.voice_flag.lock().is_some() {
        return Err(
            "Finish or cancel the active voice bug report before recording a voiceprint sample."
                .to_string(),
        );
    }
    if !st.call_embedder.is_neural_active() {
        spawn_speaker_model_ensure(st.clone());
    }
    // Pause Always-On Voice watcher & abort any active live dictation before opening enrollment mic.
    if st
        .owner_enroll_capture_active
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("Voice enrollment capture is already in progress.".to_string());
    }
    // RAII guard ensures `owner_enroll_capture_active` is cleared on ANY error path (including
    // `spawn_blocking` JoinError or cancellation) unless `audio.start()` succeeds.
    struct StartEnrollmentGuard<'a>(&'a AppState, bool);
    impl Drop for StartEnrollmentGuard<'_> {
        fn drop(&mut self) {
            if self.1 {
                self.0
                    .owner_enroll_capture_active
                    .store(false, Ordering::SeqCst);
            }
        }
    }
    let mut start_guard = StartEnrollmentGuard(st, true);
    stop_conflicting_mic_sessions_for_enrollment(st).await;

    if st.voice_flag.lock().is_some()
        || !st.owner_enroll_capture_active.load(Ordering::SeqCst)
    {
        return Err(
            "Voice enrollment capture was interrupted — please try recording again.".to_string(),
        );
    }

    let audio = st.audio.clone();
    let res = tokio::task::spawn_blocking(move || audio.start())
        .await
        .map_err(|e| format!("enrollment mic worker error: {e}"))?;
    if let Err(err) = res {
        return Err(format!("Failed to start microphone capture: {err}"));
    }
    if st.voice_flag.lock().is_some()
        || !st.owner_enroll_capture_active.load(Ordering::SeqCst)
    {
        if st.voice_flag.lock().is_none() {
            let audio = st.audio.clone();
            let _ = tokio::task::spawn_blocking(move || audio.stop_and_take_pcm_16khz()).await;
        }
        return Err(
            "Voice enrollment capture was interrupted — please try recording again.".to_string(),
        );
    }
    start_guard.1 = false;
    Ok(())
}

#[tauri::command]
pub async fn cancel_owner_voice_capture(state: State<'_, AppState>) -> Result<(), String> {
    let st = state.inner();
    if st.owner_enroll_capture_active.swap(false, Ordering::SeqCst) && st.audio.is_recording() {
        let audio = st.audio.clone();
        let _ = tokio::task::spawn_blocking(move || audio.stop_and_take_pcm_16khz()).await;
    }
    Ok(())
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaygroundVoiceCaptureResult {
    pub raw_text: String,
    pub duration_secs: f64,
    pub decode_ms: u64,
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaygroundVoicePollResult {
    pub recording: bool,
    pub total_samples: usize,
    pub duration_secs: f64,
    pub level: f32,
    pub raw_text: Option<String>,
    pub decode_ms: Option<u64>,
    pub live_streaming: bool,
}

/// Non-destructive live poll during a Style Playground mic capture (`start_owner_voice_capture`).
/// Returns real-time mic level + elapsed duration and, for local speech engines (Parakeet / Whisper
/// / Moonshine), streams interim transcriptions as the user speaks so the playground displays what
/// they are actually saying in real time.
#[tauri::command]
pub async fn poll_style_playground_voice_capture(
    state: State<'_, AppState>,
    prev_samples: Option<usize>,
) -> Result<PlaygroundVoicePollResult, String> {
    let st = state.inner();
    if !st.owner_enroll_capture_active.load(Ordering::SeqCst) || !st.audio.is_recording() {
        return Ok(PlaygroundVoicePollResult {
            recording: false,
            total_samples: 0,
            duration_secs: 0.0,
            level: 0.0,
            raw_text: None,
            decode_ms: None,
            live_streaming: false,
        });
    }

    let audio = st.audio.clone();
    let (total_samples, pcm) = tokio::task::spawn_blocking(move || {
        audio.snapshot_pcm_16khz_tail_with_total(16_000 * 15)
    })
    .await
    .map_err(|e| format!("playground mic poll worker error: {e}"))?
    .map_err(|e| format!("Failed to snapshot live mic audio: {e}"))?;

    let duration_secs = total_samples as f64 / 16_000.0;
    // Compute live normalized mic level from the most recent ~100 ms of PCM.
    let level = if pcm.is_empty() {
        0.0
    } else {
        let tail = &pcm[pcm.len().saturating_sub(1_600)..];
        let sum_sq: f32 = tail.iter().map(|s| s * s).sum();
        let rms = (sum_sq / tail.len() as f32).sqrt();
        (rms * 6.0).clamp(0.0, 1.0)
    };

    let stt_cfg = st.settings.read().stt.clone();
    let live_streaming = stt_cfg.provider == shared_types::SttProviderKind::LocalWhisper;
    let prev = prev_samples.unwrap_or(0);
    let min_samples = 4_800usize; // 0.30s
    let min_delta = 3_200usize; // 0.20s new audio before running another streaming pass

    if !live_streaming || total_samples < min_samples || total_samples.saturating_sub(prev) < min_delta
    {
        return Ok(PlaygroundVoicePollResult {
            recording: true,
            total_samples,
            duration_secs,
            level,
            raw_text: None,
            decode_ms: None,
            live_streaming,
        });
    }

    let trimmed = crate::live_dictation::trim_outer_silence_slice(&pcm).to_vec();
    if trimmed.len() < min_samples {
        return Ok(PlaygroundVoicePollResult {
            recording: true,
            total_samples,
            duration_secs,
            level,
            raw_text: None,
            decode_ms: None,
            live_streaming,
        });
    }

    let progress_tx = st.events_tx.clone();
    let started = std::time::Instant::now();
    let _prio = st.enter_dictation_priority(false);
    let res = perception::transcribe_embedded_whisper_pcm_detailed(
        &stt_cfg,
        trimmed,
        None,
        true,
        true,
        None,
        move |p| crate::background::emit_whisper_download_progress(&progress_tx, p, true),
    )
    .await
    .map_err(|e| format!("Live transcription failed: {e}"))?;

    let text = res.text.trim().to_string();
    Ok(PlaygroundVoicePollResult {
        recording: st.owner_enroll_capture_active.load(Ordering::SeqCst),
        total_samples,
        duration_secs,
        level,
        raw_text: if text.is_empty() { None } else { Some(text) },
        decode_ms: Some(started.elapsed().as_millis() as u64),
        live_streaming,
    })
}

/// Finishes an active Settings mic capture (`start_owner_voice_capture`) and transcribes it with
/// the user's configured speech engine so the Dictation Style Playground can preview live speech
/// across apps and presets without leaving Settings.
#[tauri::command]
pub async fn finish_style_playground_voice_capture(
    state: State<'_, AppState>,
) -> Result<PlaygroundVoiceCaptureResult, String> {
    let st = state.inner();
    if !st.owner_enroll_capture_active.swap(false, Ordering::SeqCst) {
        return Err("Mic capture was interrupted — please click Speak to try again.".to_string());
    }

    let audio = st.audio.clone();
    let pcm = tokio::task::spawn_blocking(move || audio.stop_and_take_pcm_16khz())
        .await
        .map_err(|e| format!("playground mic stop worker error: {e}"))?
        .map_err(|e| format!("Failed to stop microphone capture: {e}"))?;

    let trimmed = crate::live_dictation::trim_outer_silence_slice(&pcm).to_vec();
    let duration_secs = trimmed.len() as f64 / 16_000.0;
    if trimmed.len() < 4_800 {
        return Err("No speech detected — try speaking a full phrase and clicking Stop.".to_string());
    }

    let stt_cfg = st.settings.read().stt.clone();
    let progress_tx = st.events_tx.clone();
    let started = std::time::Instant::now();

    let raw_text = if stt_cfg.provider == shared_types::SttProviderKind::LocalWhisper {
        let _prio = st.enter_dictation_priority(false);
        let res = perception::transcribe_embedded_whisper_pcm_detailed(
            &stt_cfg,
            trimmed,
            None,
            false,
            false,
            None,
            move |p| crate::background::emit_whisper_download_progress(&progress_tx, p, true),
        )
        .await
        .map_err(|e| format!("Transcription failed: {e}"))?;
        res.text.trim().to_string()
    } else {
        let api_key = match stt_cfg.provider {
            shared_types::SttProviderKind::OpenAiCompatible => st
                .secrets
                .get_key("openai_compatible")
                .or_else(|| st.secrets.get_key("openai")),
            shared_types::SttProviderKind::Deepgram => st.secrets.get_key("deepgram"),
            shared_types::SttProviderKind::LocalWhisper
            | shared_types::SttProviderKind::AppleSpeech
            | shared_types::SttProviderKind::LocalWhisperCli => None,
        };
        let wav_bytes = perception::encode_pcm_16khz_to_wav(&trimmed)
            .map_err(|e| format!("WAV encode failed: {e}"))?;
        perception::transcribe_wav_with_progress(
            &stt_cfg,
            api_key.as_deref(),
            &wav_bytes,
            move |p| crate::background::emit_whisper_download_progress(&progress_tx, p, true),
        )
        .await
        .map_err(|e| format!("Transcription failed: {e}"))?
        .trim()
        .to_string()
    };

    Ok(PlaygroundVoiceCaptureResult {
        raw_text,
        duration_secs,
        decode_ms: started.elapsed().as_millis() as u64,
    })
}

#[tauri::command]
pub async fn finish_owner_voice_sample(
    state: State<'_, AppState>,
    prompt_text: String,
    save_for_training: Option<bool>,
    replace_clip_id: Option<String>,
) -> Result<OwnerVoiceSampleResult, String> {
    let st = state.inner();
    if !st.owner_enroll_capture_active.swap(false, Ordering::SeqCst) {
        return Err("Voice enrollment capture was interrupted — please record again.".to_string());
    }

    let audio = st.audio.clone();
    let pcm = tokio::task::spawn_blocking(move || audio.stop_and_take_pcm_16khz())
        .await
        .map_err(|e| format!("enrollment stop worker error: {e}"))?
        .map_err(|e| format!("Failed to stop microphone capture: {e}"))?;

    let trimmed = crate::live_dictation::trim_outer_silence_slice(&pcm).to_vec();
    let duration_secs = trimmed.len() as f64 / 16_000.0;
    if trimmed.len() < OWNER_VERIFY_MIN_SAMPLES {
        return Err(
            "Sample was too short — please speak the full sentence naturally and try again."
                .to_string(),
        );
    }

    // Ensure Apple Neural Engine CAM++ model is loaded before computing the owner's voiceprint
    // (on macOS, downloads the ~14 MB model once if not cached yet; falls back gracefully offline).
    #[cfg(target_os = "macos")]
    if !st.call_embedder.is_neural_active()
        && perception::ensure_coreml_speaker_model().await.is_ok()
    {
        let embedder = st.call_embedder.clone();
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
            let st_sync = st.clone();
            let _ =
                tokio::task::spawn_blocking(move || crate::sync_diarizer_backend(&st_sync)).await;
        }
    }

    let save_training = save_for_training.unwrap_or(true);
    let replace_id = replace_clip_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let (language, max_storage_mb) = {
        let s = st.settings.read();
        (s.stt.language.clone(), s.stt.data_collection.max_storage_mb)
    };

    let st_work = st.clone();
    let prompt_clean = prompt_text.trim().to_string();
    let replace_id_for_log = replace_id.clone();
    let (vp, sim_to_existing, clip_id, playback_wav_base64) = tokio::task::spawn_blocking(move || {
        if !perception::passes_silero_speech_gate(&trimmed) {
            return Err(
                "No clear human speech detected — check your microphone input and speak naturally."
                    .to_string(),
            );
        }
        let backend_id = st_work.call_embedder.backend_id();
        let embedding = st_work
            .call_embedder
            .embed(&trimmed)
            .ok_or_else(|| "Voice sample was too quiet to extract a voiceprint — please try again.".to_string())?;

        let (vp, sim_to_existing, clip_id) = if let Some(old_clip_id) = replace_id {
            let sim_to_existing = st_work
                .owner_voiceprint
                .read()
                .as_ref()
                .filter(|existing| {
                    existing.backend_id == backend_id && existing.embedding.len() == embedding.len()
                })
                .map(|existing| cosine_similarity(&existing.embedding, &embedding));

            let new_clip_id = st_work
                .voice_dataset
                .replace_gold_enrollment_clip(
                    &old_clip_id,
                    &trimmed,
                    &prompt_clean,
                    &language,
                    backend_id,
                    max_storage_mb,
                )
                .map_err(|e| format!("Failed to replace enrollment sample: {e}"))?;

            let vp = match rebuild_owner_voiceprint_from_clips(&st_work)? {
                Some(rebuilt) => rebuilt,
                None => {
                    let _io_guard = VOICEPRINT_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    let (fallback_vp, _) = st_work
                        .voiceprints
                        .upsert_owner_sample(backend_id, &embedding)
                        .map_err(|e| format!("Failed to persist owner voiceprint: {e}"))?;
                    *st_work.owner_voiceprint.write() = Some(fallback_vp.clone());
                    fallback_vp
                }
            };
            (vp, sim_to_existing, Some(new_clip_id))
        } else {
            let (vp, sim_to_existing) = {
                let _io_guard = VOICEPRINT_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                st_work
                    .voiceprints
                    .upsert_owner_sample(backend_id, &embedding)
                    .map_err(|e| format!("Failed to persist owner voiceprint: {e}"))?
            };
            *st_work.owner_voiceprint.write() = Some(vp.clone());

            let clip_id = if save_training && !prompt_clean.is_empty() {
                match st_work.voice_dataset.save_gold_enrollment_clip(
                    &trimmed,
                    &prompt_clean,
                    &language,
                    backend_id,
                    max_storage_mb,
                ) {
                    Ok(id) => id,
                    Err(err) => {
                        tracing::warn!(%err, "failed to archive voice enrollment clip to voice dataset");
                        None
                    }
                }
            } else {
                None
            };
            (vp, sim_to_existing, clip_id)
        };

        let playback_wav_base64 = perception::encode_pcm_16khz_to_wav_base64(&trimmed, 10).ok();
        Ok((vp, sim_to_existing, clip_id, playback_wav_base64))
    })
    .await
    .map_err(|e| format!("enrollment embedding worker error: {e}"))??;

    // Auto-enable Voice Lock on first enrolled sample so it works right out of the box.
    if vp.sample_count == 1 && replace_id_for_log.is_none() {
        let updated_settings = {
            let mut s = st.settings.write();
            if !s.stt.owner_voice_lock_enabled {
                s.stt.owner_voice_lock_enabled = true;
                Some(s.clone())
            } else {
                None
            }
        };
        if let Some(next_settings) = updated_settings {
            let settings_lock = st.settings.clone();
            if let Ok(Err(err)) =
                tokio::task::spawn_blocking(move || save_latest_settings(&settings_lock)).await
            {
                tracing::warn!(%err, "failed to persist auto-enabled owner_voice_lock_enabled");
            }
            let _ = st
                .events_tx
                .send(HudEvent::SettingsUpdated(Box::new(next_settings)));
        }
    }

    let st_status = st.clone();
    let status = tokio::task::spawn_blocking(move || build_owner_voiceprint_status(&st_status))
        .await
        .map_err(|e| format!("voiceprint status worker error: {e}"))?;

    tracing::info!(
        sample_count = vp.sample_count,
        backend = %vp.backend_id,
        sim_to_existing = ?sim_to_existing,
        duration_secs = format!("{duration_secs:.2}"),
        saved_clip = ?clip_id,
        replaced_clip = ?replace_id_for_log,
        "enrolled owner voiceprint sample"
    );

    Ok(OwnerVoiceSampleResult {
        status,
        similarity_to_existing: sim_to_existing,
        duration_secs,
        clip_id,
        playback_wav_base64,
    })
}

#[tauri::command]
pub async fn test_owner_voice_match(
    state: State<'_, AppState>,
) -> Result<OwnerVoiceTestResult, String> {
    let st = state.inner();
    if !st.owner_enroll_capture_active.swap(false, Ordering::SeqCst) {
        return Err("Voice enrollment capture was interrupted — please record again.".to_string());
    }

    let audio = st.audio.clone();
    let pcm = tokio::task::spawn_blocking(move || audio.stop_and_take_pcm_16khz())
        .await
        .map_err(|e| format!("voice test stop worker error: {e}"))?
        .map_err(|e| format!("Failed to stop microphone capture: {e}"))?;

    let trimmed = crate::live_dictation::trim_outer_silence_slice(&pcm).to_vec();
    let duration_secs = trimmed.len() as f64 / 16_000.0;
    if trimmed.len() < OWNER_VERIFY_MIN_SAMPLES {
        return Err("Test clip was too short — speak for at least 1 second.".to_string());
    }

    let threshold = st.settings.read().stt.owner_voice_lock_threshold;
    let st_work = st.clone();
    tokio::task::spawn_blocking(move || {
        let backend_id = st_work.call_embedder.backend_id().to_string();
        let owner_vp = st_work
            .owner_voiceprint
            .read()
            .clone()
            .filter(|vp| vp.backend_id == backend_id)
            .ok_or_else(|| "No active voiceprint enrolled for this backend yet.".to_string())?;
        if !perception::passes_silero_speech_gate(&trimmed) {
            return Err("No clear speech detected — please try again.".to_string());
        }
        let emb = st_work
            .call_embedder
            .embed(&trimmed)
            .ok_or_else(|| "Could not extract a voiceprint from that clip — please try again.".to_string())?;
        let outcome = verify_owner_embedding(&owner_vp.embedding, &emb, threshold, &[]);
        let playback_wav_base64 = perception::encode_pcm_16khz_to_wav_base64(&trimmed, 10).ok();
        Ok(OwnerVoiceTestResult {
            matched: outcome.is_accepted(),
            similarity: outcome.similarity(),
            threshold,
            duration_secs,
            backend_id,
            playback_wav_base64,
        })
    })
    .await
    .map_err(|e| format!("voice test worker error: {e}"))?
}

#[tauri::command]
pub async fn get_owner_voice_enrollment_clip_wav(
    state: State<'_, AppState>,
    clip_id: String,
) -> Result<String, String> {
    let dataset = state.inner().voice_dataset.clone();
    tokio::task::spawn_blocking(move || dataset.read_enrollment_clip_wav_base64(&clip_id))
        .await
        .map_err(|e| format!("enrollment clip reader worker error: {e}"))?
        .map_err(|e| format!("Failed to read enrolled sample audio: {e}"))
}

#[tauri::command]
pub async fn delete_owner_voice_sample(
    state: State<'_, AppState>,
    clip_id: String,
) -> Result<OwnerVoiceprintStatus, String> {
    let target_id = clip_id.trim().to_string();
    if target_id.is_empty() {
        return Err("clip_id must not be empty".to_string());
    }
    let st = state.inner();
    let st_work = st.clone();
    let rebuilt = tokio::task::spawn_blocking(move || {
        let deleted = st_work
            .voice_dataset
            .delete_enrollment_clip(&target_id)
            .map_err(|e| format!("Failed to delete enrollment sample: {e}"))?;
        if !deleted {
            return Err("Enrollment sample not found.".to_string());
        }
        rebuild_owner_voiceprint_from_clips(&st_work)
    })
    .await
    .map_err(|e| format!("delete enrollment sample worker error: {e}"))??;

    if rebuilt.is_none() {
        disable_owner_voice_lock_if_enabled(st).await;
    }

    tracing::info!(
        remaining_samples = rebuilt.as_ref().map(|v| v.sample_count).unwrap_or(0),
        "removed owner voiceprint enrollment sample and rebuilt centroid"
    );

    let st_status = st.clone();
    tokio::task::spawn_blocking(move || build_owner_voiceprint_status(&st_status))
        .await
        .map_err(|e| format!("voiceprint status worker error: {e}"))
}

#[tauri::command]
pub async fn clear_owner_voiceprint(
    state: State<'_, AppState>,
) -> Result<OwnerVoiceprintStatus, String> {
    let st = state.inner();
    let st_del = st.clone();
    tokio::task::spawn_blocking(move || {
        {
            let _io_guard = VOICEPRINT_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            st_del
                .voiceprints
                .clear_owner()
                .map_err(|e| format!("Failed to clear owner voiceprint: {e}"))?;
            *st_del.owner_voiceprint.write() = None;
            st_del.clear_owner_verified();
        }
        if let Err(err) = st_del.voice_dataset.delete_all_enrollment_clips() {
            tracing::warn!(%err, "failed to clean up archived enrollment clips during clear");
        }
        Ok::<(), String>(())
    })
    .await
    .map_err(|e| format!("clear voiceprint worker error: {e}"))??;

    disable_owner_voice_lock_if_enabled(st).await;

    let st_status = st.clone();
    tokio::task::spawn_blocking(move || build_owner_voiceprint_status(&st_status))
        .await
        .map_err(|e| format!("voiceprint status worker error: {e}"))
}
