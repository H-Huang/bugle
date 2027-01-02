//! Live dictation engine orchestration, smart polish, Ask auto-send countdowns, and Anchor Pill dictation.

use crate::*;
pub(crate) use desktop_core::dictation_policy::{
    classify_recent_speech_fast_path, detect_recent_dictation_speech_with_vad,
    dictation_speech_gate, dictation_whisper_pass_policy_spec,
    effective_entry_voice_lock_threshold, effective_human_idle_secs,
    evaluate_unverified_voice_lock_action, is_active_user_input_during_pass,
    is_post_pass_keyword_tail_quiet, live_snapshot_poll_delta_samples,
    mid_session_voice_lock_probe_len, mid_session_voice_lock_threshold,
    repro_window_start_sample, should_auto_clear_short_accidental_prefix_on_voice_lock,
    should_defer_live_voice_lock_reject, should_hard_reject_mid_session_voice_lock,
    should_pace_live_streaming_pass, should_run_mid_session_voice_lock,
    should_trigger_room_conversation_cooldown, slice_live_utterance_pcm, trim_pcm_vec_in_place,
    user_interacted_after_injection, window_matches_live_context, DictationWhisperPassKind,
    RecentSpeechFastPath, StreamingPreviewPoll, StreamingPreviewPoller, UnverifiedVoiceLockAction,
    MID_SESSION_VOICE_LOCK_MIN_VOICED_SAMPLES, PREVIEW_MIN_POLL_DELTA_SAMPLES,
    PREVIEW_WINDOW_SAMPLES,
};

/// Re-warms the primary Whisper polish model (`large-v3-turbo*`) on a background blocking thread
/// after idle Metal RAM eviction so dual-model `pause_polish` automatically resumes without
/// blocking fast streaming passes (`small.en` cache hits never contend with `load_lock`).
fn spawn_primary_whisper_rewarm_if_needed(stt_cfg: &SttConfig) {
    static PRIMARY_REWARM_IN_FLIGHT: AtomicBool = AtomicBool::new(false);
    if !is_dual_model_active(stt_cfg) || is_primary_whisper_model_cached(stt_cfg) {
        return;
    }
    if PRIMARY_REWARM_IN_FLIGHT
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            PRIMARY_REWARM_IN_FLIGHT.store(false, Ordering::SeqCst);
        }
    }
    let primary_cfg = stt_cfg.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _guard = ResetGuard;
        match prewarm_primary_whisper_model(&primary_cfg) {
            Ok(()) => tracing::info!(
                model = %primary_cfg.model,
                "re-warmed evicted primary Whisper model in background for dual-model polish"
            ),
            Err(err) => tracing::debug!(
                model = %primary_cfg.model,
                error = %err,
                "background primary Whisper re-warm skipped/failed"
            ),
        }
    });
}

/// Dispatches structured `tracing::warn!` + bounded JSONL persistence (`slow-dictation-passes.jsonl`)
/// on a blocking worker whenever a live dictation pass or active inter-pass gap exceeds 1,000 ms.
/// No-op when `event` is `None` (fast passes pay zero allocations or task spawns).
fn spawn_log_slow_dictation_pass(event: Option<dictation_trace::SlowDictationPassEvent>) {
    if let Some(ev) = event {
        tauri::async_runtime::spawn_blocking(move || {
            dictation_trace::emit_and_persist_slow_pass_event(&ev);
        });
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct TickStageTimings {
    snapshot_dsp_ms: f64,
    slice_vad_ms: f64,
    turn_eval_ms: f64,
    post_polish_check_ms: f64,
    voice_lock_ms: f64,
}

fn build_pass_stage_timings(
    kind: &str,
    active_gap_ms: f64,
    tick: TickStageTimings,
    whisper: perception::WhisperStageTimings,
    inject_ms: f64,
    total_pass_ms: f64,
) -> dictation_trace::PassStageTimings {
    dictation_trace::PassStageTimings {
        kind: kind.to_string(),
        active_gap_ms,
        snapshot_dsp_ms: tick.snapshot_dsp_ms,
        slice_vad_ms: tick.slice_vad_ms,
        turn_eval_ms: tick.turn_eval_ms,
        post_polish_check_ms: tick.post_polish_check_ms,
        voice_lock_ms: tick.voice_lock_ms,
        queue_ms: whisper.queue_ms,
        model_load_ms: whisper.model_load_ms,
        vad_ms: whisper.vad_ms,
        lock_wait_ms: whisper.lock_wait_ms,
        decode_ms: whisper.decode_ms,
        inject_ms,
        total_pass_ms,
        bottleneck: None,
    }
}

struct PendingTurnEval {
    is_ask: bool,
    candidate: String,
    started_silence_ms: u64,
    started_at: std::time::Instant,
    due_hold_retry: bool,
    can_accel: bool,
    submit_key: dictation_core::SubmitKeyKind,
    handle: tokio::task::JoinHandle<dictation_core::TurnEvaluation>,
}

fn cancel_pending_turn_eval(slot: &mut Option<PendingTurnEval>) {
    if let Some(pending) = slot.take() {
        pending.handle.abort();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DictationWhisperPassPolicy {
    pub(crate) options: WhisperTranscribeOptions,
    pub(crate) use_initial_prompt: bool,
    pub(crate) extend_priority_grace: bool,
}

pub(crate) fn dictation_whisper_pass_policy(
    kind: DictationWhisperPassKind,
    stt_cfg: &SttConfig,
) -> DictationWhisperPassPolicy {
    let spec = dictation_whisper_pass_policy_spec(kind, is_dual_model_active(stt_cfg));
    DictationWhisperPassPolicy {
        options: WhisperTranscribeOptions {
            use_streaming_model: spec.use_streaming_model,
            streaming_mode: spec.streaming_mode,
            beam_size_override: spec.beam_size_override,
            skip_eager_vad: spec.skip_eager_vad,
        },
        use_initial_prompt: spec.use_initial_prompt,
        extend_priority_grace: spec.extend_priority_grace,
    }
}

async fn run_dictation_whisper_pass(
    state: &AppState,
    stt_cfg: &SttConfig,
    pcm_16k: Vec<f32>,
    initial_prompt: Option<&str>,
    kind: DictationWhisperPassKind,
    abort_flag: Option<Arc<AtomicBool>>,
) -> Result<perception::WhisperTranscriptionResult> {
    let policy = dictation_whisper_pass_policy(kind, stt_cfg);
    let effective_prompt = if policy.use_initial_prompt {
        initial_prompt
    } else {
        None
    };
    let progress_tx = state.events_tx.clone();
    let _prio = state.enter_dictation_priority(policy.extend_priority_grace);
    transcribe_embedded_whisper_pcm_configured(
        stt_cfg,
        pcm_16k,
        effective_prompt,
        policy.options,
        abort_flag,
        move |p| {
            emit_whisper_download_progress(&progress_tx, p, true);
        },
    )
    .await
}

/// Fast 1-shot streaming Whisper probe used exclusively by standby wake-word spotting outside
/// editable text inputs (after Silero VAD, near-field SNR, and optional Owner Voice Lock have
/// already passed at ~0% GPU). Biases the decoder with the user's configured wake word(s) so
/// custom wake words (default `"Bugle"`) are recognized reliably on quantized streaming models.
pub(crate) async fn probe_standby_wake_word(
    state: &AppState,
    stt_cfg: &SttConfig,
    pcm_16k: Vec<f32>,
    wake_word_spec: &str,
) -> Option<dictation_core::WakeWordMatch> {
    if pcm_16k.is_empty() || wake_word_spec.trim().is_empty() {
        return None;
    }
    let policy = dictation_whisper_pass_policy(
        DictationWhisperPassKind::StreamingPreview {
            speech_preverified: true,
        },
        stt_cfg,
    );
    let wake_prompt = dictation_core::build_wake_word_whisper_prompt(wake_word_spec);
    let progress_tx = state.events_tx.clone();
    let _prio = state.enter_dictation_priority(false);
    let stt = transcribe_embedded_whisper_pcm_configured(
        stt_cfg,
        pcm_16k,
        wake_prompt.as_deref(),
        policy.options,
        None,
        move |p| {
            emit_whisper_download_progress(&progress_tx, p, true);
        },
    )
    .await
    .ok()?;
    let text_pipeline = dictation_core::DictationTextPipeline::new(
        stt_cfg.remove_filler_words,
        &stt_cfg.custom_vocabulary,
    );
    let cleaned = text_pipeline.apply(stt.text.trim());
    dictation_core::match_leading_wake_word(&cleaned, wake_word_spec, true)
}

/// Unified recent-speech detector for `LiveDictationEngine` ticks (both Continuous Ask HUD and
/// External App Dictation). Keeps the O(1) dead-silence prefloor fast path inline (zero spawn
/// overhead) and offloads Silero VAD onto `spawn_blocking`, priming the engine's single-tick
/// incremental Silero cache so `slice_window_bounds_from` reuses the exact same O(delta) scan.
async fn detect_live_engine_recent_speech_async(
    mut engine: LiveDictationEngine,
    base_sample: usize,
    pcm_slice: &[f32],
    recent_len: usize,
    vad_threshold: f32,
) -> (LiveDictationEngine, bool) {
    match classify_recent_speech_fast_path(&engine, pcm_slice, recent_len, vad_threshold) {
        RecentSpeechFastPath::Speech => (engine, true),
        RecentSpeechFastPath::Silence => (engine, false),
        RecentSpeechFastPath::NeedsSilero {
            scan_len,
            target_offset,
        } => {
            let sample_count = base_sample.saturating_add(pcm_slice.len());
            let target_len = scan_len.saturating_sub(target_offset);
            let recent_target_abs = sample_count.saturating_sub(target_len);
            const MAX_FUSE_LOOKBACK_SAMPLES: usize = 8_000;
            let effective_target_abs = engine
                .next_incremental_silero_target(base_sample, sample_count)
                .filter(|&t| {
                    t <= recent_target_abs
                        && recent_target_abs.saturating_sub(t) <= MAX_FUSE_LOOKBACK_SAMPLES
                })
                .unwrap_or(recent_target_abs);
            let sub_base = effective_target_abs
                .saturating_sub(engine.silero_warmup_samples())
                .max(base_sample);
            let rel_sub = sub_base - base_sample;
            let recent_scan = pcm_slice[rel_sub..].to_vec();
            tokio::task::spawn_blocking(move || {
                let is_speech = engine.probe_recent_speech_tail_and_prime_cache(
                    sub_base,
                    &recent_scan,
                    target_len,
                );
                (engine, is_speech)
            })
            .await
            .expect("recent_speech_silero worker panicked")
        }
    }
}

/// Returns `true` when real human keyboard/mouse input occurred after `since` (absorbing async
/// macOS WindowServer HID settle lag via `user_interacted_after_injection`).
pub(crate) fn has_user_interacted_since(since: Option<std::time::Instant>) -> bool {
    let Some(since) = since else {
        return false;
    };
    user_interacted_after_injection(since.elapsed().as_secs_f64(), seconds_since_last_user_input())
}

pub(crate) async fn poll_streaming_preview_window(
    poller: &mut StreamingPreviewPoller,
    audio: perception::AudioRecorderHandle,
    vad_threshold: f32,
    force_pass: bool,
) -> Option<StreamingPreviewPoll> {
    let req = poller.snapshot_request();
    let snap = tokio::task::spawn_blocking(move || {
        audio.snapshot_pcm_16khz_window_if_ready(
            req.req_start,
            req.min_total,
            req.req_last,
            req.min_poll_delta,
            req.max_snap_samples,
        )
    })
    .await
    .ok()
    .and_then(|r| r.ok());

    let (sample_count, Some(pcm_slice)) = snap? else {
        return None;
    };
    Some(poller.process_snapshot_with(
        sample_count,
        &pcm_slice,
        force_pass,
        |slice, recent_len| detect_recent_dictation_speech(slice, recent_len, vad_threshold),
    ))
}

pub(crate) struct AskKeywordListenerSession {
    pub(crate) stop_flag: Arc<AtomicBool>,
    pub(crate) cancel_auto_send_requested: Arc<AtomicBool>,
    pub(crate) card_id: String,
    pub(crate) wake_word_triggered: bool,
    pub(crate) handle: tauri::async_runtime::JoinHandle<()>,
}

pub(crate) struct AnchorPillDictationSession {
    pub(crate) stop_flag: Arc<AtomicBool>,
    pub(crate) start_sample_offset: usize,
    pub(crate) last_preview: Arc<Mutex<String>>,
    pub(crate) handle: Option<tauri::async_runtime::JoinHandle<()>>,
}

pub(crate) struct PromptBarDictationSession {
    pub(crate) auto_armed: bool,
    pub(crate) stop_flag: Arc<AtomicBool>,
    pub(crate) start_sample_offset: usize,
    pub(crate) last_preview: Arc<Mutex<String>>,
    pub(crate) auto_submit_on_finish: Arc<AtomicBool>,
    pub(crate) handle: Option<tauri::async_runtime::JoinHandle<()>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PromptBarVoicePayload {
    pub session_gen: u64,
    pub state: String,
    pub partial_text: Option<String>,
    pub final_text: Option<String>,
    pub auto_submit: bool,
    pub message: Option<String>,
}

pub(crate) struct LiveDictationSession {
    pub(crate) auto_armed: bool,
    pub(crate) stop_flag: Arc<AtomicBool>,
    pub(crate) split_episode_requested: Arc<AtomicBool>,
    pub(crate) ask_mode_active: Arc<AtomicBool>,
    pub(crate) send_ask_requested: Arc<AtomicBool>,
    pub(crate) cancel_auto_send_requested: Arc<AtomicBool>,
    pub(crate) active_timed_countdown: Arc<AtomicBool>,
    pub(crate) target_pid: Arc<Mutex<Option<u32>>>,
    pub(crate) target_app_name: Arc<Mutex<String>>,
    pub(crate) target_context_key: Arc<Mutex<Option<String>>>,
    pub(crate) user_touched_after_inject: Arc<AtomicBool>,
    pub(crate) card_id: Arc<Mutex<String>>,
    pub(crate) typed_text: Arc<Mutex<String>>,
    pub(crate) engine_snapshot: Arc<Mutex<LiveDictationEngine>>,
    pub(crate) trace_recorder: Arc<Mutex<DictationTraceRecorder>>,
    pub(crate) last_infer_ms: Arc<Mutex<Option<f64>>>,
    pub(crate) last_model_id: Arc<Mutex<Option<String>>>,
    pub(crate) initial_prompt: Arc<Mutex<Option<String>>>,
    pub(crate) handle: tauri::async_runtime::JoinHandle<()>,
}

#[derive(Clone)]
pub(crate) struct RecentDictationRepro {
    pub(crate) card_id: String,
    pub(crate) pcm_16k: Vec<f32>,
    pub(crate) trace: DictationTraceRecord,
}

pub(crate) fn build_active_whisper_prompt(
    state: &AppState,
    stt_cfg: &SttConfig,
) -> (Option<String>, Vec<String>) {
    let focused = state.focused_window.read().clone();
    let is_blocked = focused.as_ref().is_some_and(|win| {
        let blocked = &state.settings.read().privacy.blocked_apps;
        let app_lower = win.app_name.to_ascii_lowercase();
        blocked
            .iter()
            .any(|b| !b.trim().is_empty() && app_lower.contains(&b.trim().to_ascii_lowercase()))
    });
    let screen_terms = if stt_cfg.use_screen_context_prompt {
        let mut terms = Vec::new();
        let mut seen = std::collections::HashSet::new();
        // Always check the live focused window's `context_label` / `window_title` first so
        // `use_screen_context_prompt` still provides workspace/repo/thread domain terms even when
        // periodic screen Watching is off (honoring privacy blocked apps).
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
    let canonical_vocab = dictation_core::extract_canonical_terms(&stt_cfg.custom_vocabulary);
    // Parakeet TDT uses acoustically-gated decoder-level shallow-fusion biasing (~0 ms overhead,
    // no KV-cache slowdown and no acoustic prior drift on unrelated frames), so we can safely feed
    // pinned custom terms + auto-learned terms + active Adaptive User Profile terms + screen terms
    // even when `custom_vocabulary` is empty.
    //
    // By contrast, distilled 4-layer Whisper decoders (`large-v3-turbo*`) and fast streaming models
    // suffer a 2-3x latency hit and acoustic prior drift (e.g. "worktree" -> "park tree"/"ParcTree")
    // when passive window-title or auto-learned words are prepended as `initial_prompt` on every
    // pass, so Whisper only receives `initial_prompt` when `custom_vocabulary` is explicitly pinned.
    let has_custom_whisper_path = stt_cfg
        .whisper_model_path
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    let prompt = if !has_custom_whisper_path
        && perception::parakeet::is_parakeet_model_id(&stt_cfg.model)
    {
        let learned_terms = if stt_cfg.auto_learn_vocabulary {
            state.voice_dataset.top_learned_terms(16)
        } else {
            Vec::new()
        };
        let combined_context = if is_blocked {
            None
        } else {
            focused.as_ref().map(|w| match w.context_label.as_deref() {
                Some(lbl) if !lbl.trim().is_empty() => format!("{} {}", w.window_title, lbl),
                _ => w.window_title.clone(),
            })
        };
        let profile_terms = state.user_profile.active_vocabulary_for_context(
            if is_blocked {
                None
            } else {
                focused.as_ref().map(|w| w.app_name.as_str())
            },
            combined_context.as_deref(),
            if is_blocked {
                None
            } else {
                focused.as_ref().and_then(|w| w.url.as_deref())
            },
        );
        let mut combined = Vec::new();
        combined.extend(canonical_vocab.iter().cloned());
        combined.extend(learned_terms);
        combined.extend(profile_terms);
        combined.extend(screen_terms.iter().cloned());
        let hotwords = dictation_core::extract_context_bias_terms(
            None,
            &combined,
            dictation_core::DEFAULT_MAX_BIAS_TERMS,
        );
        if hotwords.is_empty() {
            None
        } else {
            Some(format!("Context terms: {}.", hotwords.join(", ")))
        }
    } else if canonical_vocab.is_empty() {
        None
    } else {
        let learned_terms = if stt_cfg.auto_learn_vocabulary {
            state.voice_dataset.top_learned_terms(8)
        } else {
            Vec::new()
        };
        build_whisper_initial_prompt(&canonical_vocab, &learned_terms, &screen_terms)
    };
    (prompt, screen_terms)
}

/// Builds the zero-latency deterministic post-processing pipeline for dictation by layering
/// user-pinned `custom_vocabulary` first, followed by auto-learned personal terms, active
/// Adaptive User Profile terms (inferred domain packs + active workspace/project vocabulary),
/// active window/screen terms, and unambiguous built-in proper nouns without adding Whisper
/// `initial_prompt` latency.
/// Maps shared settings `DictationStylePreset` to `dictation_core::DictationStyle`.
pub(crate) fn to_core_dictation_style(
    preset: shared_types::DictationStylePreset,
) -> dictation_core::DictationStyle {
    match preset {
        shared_types::DictationStylePreset::Auto | shared_types::DictationStylePreset::Off => {
            dictation_core::DictationStyle::Standard
        }
        shared_types::DictationStylePreset::Casual => dictation_core::DictationStyle::Casual,
        shared_types::DictationStylePreset::Structured => {
            dictation_core::DictationStyle::Structured
        }
        shared_types::DictationStylePreset::CodeLiteral => {
            dictation_core::DictationStyle::CodeLiteral
        }
    }
}

/// Resolves the concrete dictation style (`Off`, `Casual`, `Structured`, or `CodeLiteral`) for the
/// currently focused external window using `voice_app_routing` + adapter hints.
pub(crate) fn resolve_active_dictation_style(
    state: &AppState,
    focused: Option<&shared_types::ActiveWindowInfo>,
) -> shared_types::DictationStylePreset {
    let routing = state.settings.read().voice_app_routing.clone();
    match focused {
        Some(win) => {
            let resolved = state.adapter_registry.resolve(win);
            let adapter_hint = crate::adapters_ext::adapter_route_hint(&resolved);
            context_engine::resolve_dictation_style_preset(win, &routing, adapter_hint)
        }
        None => match routing.default_style {
            shared_types::DictationStylePreset::Auto => {
                shared_types::DictationStylePreset::Structured
            }
            explicit => explicit,
        },
    }
}

pub(crate) fn build_active_text_pipeline(
    state: &AppState,
    stt_cfg: &SttConfig,
    screen_terms: &[String],
) -> dictation_core::DictationTextPipeline {
    let learned_terms = if stt_cfg.auto_learn_vocabulary {
        state.voice_dataset.top_learned_pipeline_entries(24)
    } else {
        Vec::new()
    };
    let focused = state.focused_window.read().clone();
    let is_blocked = focused.as_ref().is_some_and(|win| {
        let blocked = &state.settings.read().privacy.blocked_apps;
        let app_lower = win.app_name.to_ascii_lowercase();
        blocked
            .iter()
            .any(|b| !b.trim().is_empty() && app_lower.contains(&b.trim().to_ascii_lowercase()))
    });
    let combined_context = if is_blocked {
        None
    } else {
        focused.as_ref().map(|w| match w.context_label.as_deref() {
            Some(lbl) if !lbl.trim().is_empty() => format!("{} {}", w.window_title, lbl),
            _ => w.window_title.clone(),
        })
    };
    let profile_terms = state.user_profile.active_vocabulary_for_context(
        if is_blocked {
            None
        } else {
            focused.as_ref().map(|w| w.app_name.as_str())
        },
        combined_context.as_deref(),
        if is_blocked {
            None
        } else {
            focused.as_ref().and_then(|w| w.url.as_deref())
        },
    );
    let active_style = resolve_active_dictation_style(state, focused.as_ref());
    dictation_core::DictationTextPipeline::with_adaptive_vocabulary(
        stt_cfg.remove_filler_words,
        &stt_cfg.custom_vocabulary,
        &learned_terms,
        &profile_terms,
        screen_terms,
    )
    .with_style(to_core_dictation_style(active_style))
}

/// Optional final-pass LLM polish for `Structured` (Email/Docs) dictation when `smart_polish` is
/// enabled. Pays **0 ms** for `Casual` and `CodeLiteral` styles (preserving sub-200 ms streaming
/// and instant Switch-to-Submit / Fire-and-Walk-Away) and always falls back cleanly to `raw_text`
/// on timeout, error, or excessive rewrite divergence.
pub(crate) async fn maybe_smart_polish_transcript(
    state: &AppState,
    stt_cfg: &SttConfig,
    raw_text: &str,
    avg_token_prob: Option<f32>,
    min_token_prob: Option<f32>,
    screen_terms: &[String],
    style: dictation_core::DictationStyle,
) -> Option<String> {
    if !stt_cfg.smart_polish || style != dictation_core::DictationStyle::Structured {
        return None;
    }
    let trimmed = raw_text.trim();
    let word_count = trimmed.split_whitespace().count();
    if trimmed.is_empty() || word_count < 2 {
        return None;
    }
    let low_conf = avg_token_prob.is_some_and(|p| p < 0.68)
        || min_token_prob.is_some_and(|p| p < 0.35);
    if !low_conf && word_count < 6 {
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
        system_prompt: "You lightly polish dictated prose for email or documents: fix obvious speech-to-text mishearings using the provided vocabulary and speaker examples, clean punctuation, and resolve obvious mid-sentence self-corrections (e.g. 'at 2, actually 3' -> 'at 3'). Preserve the speaker's exact intent, facts, and structure (keep intentional line breaks or numbered lists). Do not answer questions, do not add commentary, and do not wrap in quotes. Return ONLY the polished transcript.".to_string(),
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
        .trim()
        .to_string();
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
pub(crate) fn spawn_voice_usage_recording(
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

    if latest_snap_redacted || state.focused_window_redaction.read().is_some() {
        return;
    }
    if let Some(ref win) = focused_win {
        if context_engine::PrivacyGuard::check(win, &privacy).is_some() {
            return;
        }
    }

    let app_category = focused_win
        .as_ref()
        .map(|w| {
            let resolved = state.adapter_registry.resolve(w);
            if resolved.adapter_id != "generic" {
                crate::adapters_ext::adapter_app_category(&resolved)
            } else {
                classify_app_category(&w.app_name, w.bundle_id.as_deref())
            }
        })
        .unwrap_or("other")
        .to_string();

    tauri::async_runtime::spawn(async move {
        let state_bg = state.clone();
        let save_res = tokio::task::spawn_blocking(move || -> Option<String> {
            // 1. Auto-grow personal vocabulary ONLY from verified high-confidence finalized passes
            //    (never when token probabilities are unavailable or contain a low-confidence token,
            //    which previously allowed Whisper mishears like "ParcTree" to self-poison vocab).
            if stt_cfg.auto_learn_vocabulary
                && avg_token_prob.is_some_and(|p| p >= 0.85)
                && min_token_prob.is_none_or(|p| p >= 0.50)
            {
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

pub(crate) fn should_voice_dictate_to_focused_app_for_window(
    state: &AppState,
    window_override: Option<&shared_types::ActiveWindowInfo>,
) -> bool {
    if perception::is_secure_event_input_enabled()
        || state.focused_window_redaction.read().is_some()
    {
        return false;
    }
    let privacy = state.settings.read().privacy.clone();
    if let Some(win) = window_override {
        if context_engine::PrivacyGuard::check(win, &privacy).is_some() {
            return false;
        }
    }
    let self_pid = std::process::id();
    if let Some(win) = window_override {
        if is_self_hud_window(win, self_pid) {
            return false;
        }
    } else if (state.hud_focused.load(Ordering::Relaxed)
        && state.call_mode_active.load(Ordering::Relaxed))
        || state
            .focused_window
            .read()
            .as_ref()
            .is_some_and(|w| is_self_hud_window(w, self_pid))
    {
        return false;
    }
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

pub(crate) fn should_voice_dictate_to_focused_app(state: &AppState) -> bool {
    should_voice_dictate_to_focused_app_for_window(state, None)
}

pub(crate) fn maybe_start_live_dictation(
    state: &AppState,
    captured_win: Option<shared_types::ActiveWindowInfo>,
    force_activate_target: bool,
    auto_armed: bool,
) -> bool {
    let mut target_win = captured_win
        .or_else(|| state.focused_window.read().clone())
        .unwrap_or_else(inspect_focused_window_basic);
    // Preserve any already-enriched metadata (`url`, `is_private`, `active_child_process`,
    // `focused_element_*`, `context_key`/`label`) from the background poller when the window matches.
    let cached_win = state.focused_window.read().clone();
    target_win =
        crate::always_on_voice::merge_cached_window_enrichment(target_win, cached_win.as_ref());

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

    if !auto_armed {
        // Explicit user-initiated dictation (`⌥Space` / UI button) always clears any room pause.
        crate::always_on_voice::clear_room_conversation_cooldown(state);
    }
    // Yield the Metal GPU to live dictation immediately across ALL entry points (UI button,
    // ⌥Space hotkey, and Focus-Armed Always-On wake) so background Anchor Pill Qwen inference
    // and background Call/Dashcam Whisper passes never slow Pass 1 of live dictation.
    crate::anchor_pill::cancel_inflight_ambient_llm(state);
    state.claim_dictation_priority_burst();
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
    spawn_primary_whisper_rewarm_if_needed(&stt_cfg);
    let vad_threshold = stt_cfg.vad_threshold;
    let stop_flag = Arc::new(AtomicBool::new(false));
    let split_episode_requested = Arc::new(AtomicBool::new(false));
    let ask_mode_active = Arc::new(AtomicBool::new(false));
    let send_ask_requested = Arc::new(AtomicBool::new(false));
    let cancel_auto_send_requested = Arc::new(AtomicBool::new(false));
    let active_timed_countdown = Arc::new(AtomicBool::new(false));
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
    let (built_prompt, initial_screen_terms) = build_active_whisper_prompt(state, &stt_cfg);
    let initial_prompt = Arc::new(Mutex::new(built_prompt));

    let st = state.clone();
    let stop_clone = stop_flag.clone();
    let split_episode_clone = split_episode_requested.clone();
    let ask_mode_active_clone = ask_mode_active.clone();
    let send_ask_requested_clone = send_ask_requested.clone();
    let cancel_auto_send_clone = cancel_auto_send_requested.clone();
    let active_timed_countdown_clone = active_timed_countdown.clone();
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
        let mut disarm_ask_hotkey = DisarmAskSendHotkeyGuard::new(
            st.clone(),
            VoiceSendSessionSlot::LiveDictation,
            stop_clone.clone(),
        );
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
        let mut verified_owner_window_start: Option<usize> = None;
        let mut mid_session_voice_lock_episode_start: usize = 0;
        let mut last_mid_session_voice_lock_sample: usize = 0;
        let mut mid_session_voice_lock_rejects: u8 = 0;
        let mut pre_whisper_voice_lock_rejects: u8 = 0;
        let mut pending_standalone_wake_word: Option<(String, std::time::Instant)> = None;
        let mut episode_start_sample: usize = 0;
        let mut last_sample_count: usize = 0;
        let mut hud_was_focused = false;
        let mut last_injected_at: Option<std::time::Instant> = None;
        let mut last_voice_flag_checked_text = String::new();
        let mut last_voice_flag_checked_phrases = String::new();
        let mut last_word_injected_at: Option<std::time::Instant> = None;
        let mut current_dictates_to_app = true;
        let mut auto_fsm: dictation_core::AutoSubmitStateMachine<
            ExternalSubmitTarget,
            std::collections::HashSet<String>,
        > = dictation_core::AutoSubmitStateMachine::new();
        let mut auto_armed_last_activity_at = std::time::Instant::now();
        let mut current_win = initial_win;
        let mut last_engine_snapshot_sig: (usize, usize, usize, usize, usize) =
            (usize::MAX, 0, 0, 0, 0);
        let mut current_orca_pane = if adapters::orca::is_orca_app(&current_win) {
            current_win
                .context_key
                .as_deref()
                .and_then(adapters::orca::parse_orca_pane_from_context_key)
                .or_else(adapters::current_cached_orca_pane_target)
        } else {
            None
        };
        let mut current_pid = initial_pid;
        let mut current_display = initial_display;
        let mut current_context_key = initial_context_key;
        let mut current_meta = initial_meta;
        let mut current_card_id = card_id_clone.lock().clone();
        let mut text_pipeline =
            build_active_text_pipeline(&st, &stt_cfg, &initial_screen_terms);
        // Tracks when the previous active streaming pass ended so we can detect >1s inter-pass
        // stalls during continuous speech (reset whenever the loop intentionally parks idle,
        // pauses for HUD focus, or switches contexts).
        let mut last_active_pass_finished_at: Option<std::time::Instant> = None;
        // Consecutive mid-utterance streaming passes that produced zero transcript diff; feeds
        // adaptive pacing so sustained vowels / trailing silence don't spin Metal GPU back-to-back.
        let mut consecutive_no_change_passes: u8 = 0;
        // Background Smart Turn ONNX evaluation handle so ~100-350ms turn scoring never stalls
        // the streaming dictation loop if the user resumes speaking mid-evaluation.
        let mut pending_turn_eval: Option<PendingTurnEval> = None;

        while !stop_clone.load(Ordering::Relaxed) {
            let has_active_timed_cd = auto_fsm
                .external_countdown
                .as_ref()
                .is_some_and(|cd| !cd.armed_only)
                || auto_fsm.ask_countdown.is_some();
            active_timed_countdown_clone.store(has_active_timed_cd, Ordering::Relaxed);
            if cancel_auto_send_clone.swap(false, Ordering::SeqCst) {
                cancel_pending_turn_eval(&mut pending_turn_eval);
                let cleared = auto_fsm.cancel_explicit();
                if cleared.ask {
                    set_ask_card_countdown_metadata(&st, &current_card_id, None);
                }
                if cleared.external {
                    set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                }
            }
            if split_episode_clone.swap(false, Ordering::SeqCst) {
                cancel_pending_turn_eval(&mut pending_turn_eval);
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
                episode_start_sample = split_sample_count;
                last_injected_at = None;
                last_word_injected_at = None;
                last_active_pass_finished_at = None;
                auto_fsm.recently_interrupted_external = None;
                auto_fsm.first_user_interaction_at = None;
                auto_fsm.explicit_cancel = false;
                user_touched_clone.store(false, Ordering::Relaxed);
                last_sample_count = split_sample_count;
                typed_clone.lock().clear();
                *engine_snapshot_clone.lock() = engine.clone();
            }
            if st.hud_focused.load(Ordering::Relaxed) {
                // Never deadlock an already-armed external Smart Auto-Submit countdown (or an
                // explicit "Send now" click on the HUD card) when the user focuses the HUD window
                // (e.g. glancing at cards or scrolling the Activity Log). Deliver Enter in the
                // background to the target app/pane without stealing focus from the HUD.
                let mut hud_can_release_to_standby = auto_fsm.is_external_idle_for_standby();
                if current_dictates_to_app {
                    let now_hud = std::time::Instant::now();
                    let manual_send_now = send_ask_requested_clone.swap(false, Ordering::SeqCst);
                    let bg_submit_req = if manual_send_now {
                        let cur_stt_cfg = st.settings.read().stt.clone();
                        let res = crate::adapters_ext::resolve_dictation_submit_for_window(
                            &st,
                            &current_win,
                            &cur_stt_cfg,
                        );
                        let prev_cd = auto_fsm.external_countdown.take();
                        if prev_cd.is_some() {
                            set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                        }
                        auto_fsm.pending_external_keyword = None;
                        let draft = engine.typed_text.trim().to_string();
                        if !draft.is_empty() || prev_cd.is_some() {
                            let target_pid = prev_cd
                                .as_ref()
                                .and_then(|cd| cd.target.target_pid)
                                .or(current_pid);
                            let orca_pane = prev_cd
                                .as_ref()
                                .and_then(|cd| cd.target.orca_pane.clone())
                                .or_else(|| current_orca_pane.clone());
                            let final_text = if !draft.is_empty() {
                                draft
                            } else {
                                prev_cd
                                    .as_ref()
                                    .map(|cd| cd.typed_text.clone())
                                    .unwrap_or_default()
                            };
                            Some((
                                target_pid,
                                orca_pane,
                                res.submit_key,
                                final_text,
                                format!("✓ Sent to {current_display}"),
                                true,
                                1.0_f32,
                                false,
                                prev_cd.as_ref().map(|cd| cd.total_ms),
                            ))
                        } else {
                            None
                        }
                    } else {
                        match auto_fsm.poll_hud_focused_external_action(now_hud) {
                            dictation_core::HudFocusedExternalAction::BackgroundSubmit(fired) => {
                                set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                                let final_text = if !engine.typed_text.trim().is_empty() {
                                    engine.typed_text.trim().to_string()
                                } else {
                                    fired.typed_text.clone()
                                };
                                Some((
                                    fired.target.target_pid.or(current_pid),
                                    fired
                                        .target
                                        .orca_pane
                                        .clone()
                                        .or_else(|| current_orca_pane.clone()),
                                    fired.submit_key,
                                    final_text,
                                    format!("✓ Auto-sent to {current_display}"),
                                    false,
                                    fired.score,
                                    fired.used_smart_turn,
                                    Some(fired.total_ms),
                                ))
                            }
                            dictation_core::HudFocusedExternalAction::CanReleaseToStandby => {
                                hud_can_release_to_standby = true;
                                None
                            }
                            dictation_core::HudFocusedExternalAction::KeepWaiting => {
                                hud_can_release_to_standby = false;
                                None
                            }
                        }
                    };

                    if let Some((
                        target_pid,
                        orca_pane,
                        submit_key,
                        final_submitted,
                        subtitle,
                        is_manual,
                        score,
                        used_smart_turn,
                        countdown_ms,
                    )) = bg_submit_req
                    {
                        tracing::info!(
                            score = format!("{:.2}", score),
                            smart_turn = used_smart_turn,
                            manual = is_manual,
                            target = %current_display,
                            "external dictation Smart Auto-Submit firing in background while HUD focused"
                        );
                        let _send_guard = st.enter_outbound_send();
                        let resolved_target = st.adapter_registry.resolve(&current_win);
                        let delivered = if resolved_target.submit.submit_key
                            == hud_sdk::AdapterSubmitKey::AdapterCustom
                        {
                            dispatch_submit_via_adapter(
                                &st.adapter_registry,
                                &current_win,
                                orca_pane
                                    .as_ref()
                                    .map(|(wt, pk)| (wt.as_str(), pk.as_deref())),
                            )
                            .await
                            .unwrap_or(false)
                        } else if let Some(pid) = target_pid {
                            let use_cmd_enter =
                                submit_key == dictation_core::SubmitKeyKind::CmdReturn;
                            tokio::task::spawn_blocking(move || {
                                press_submit_key_in_app(Some(pid), use_cmd_enter, true)
                            })
                            .await
                            .unwrap_or(false)
                        } else {
                            false
                        };
                        if delivered {
                            if let Some((wt_id, pane_key)) = orca_pane.clone() {
                                crate::attention::spawn_watch_orca_pane(
                                    st.clone(),
                                    wt_id,
                                    pane_key,
                                );
                            }
                            last_injected_at = Some(std::time::Instant::now());
                            last_word_injected_at = None;
                            cancel_pending_turn_eval(&mut pending_turn_eval);
                            auto_fsm.reset_external_episode();
                            let audio_for_repro = st.audio.clone();
                            let auto_pcm = tokio::task::spawn_blocking(move || {
                                audio_for_repro
                                    .snapshot_pcm_16khz_tail(dictation_trace::MAX_REPRO_PCM_SAMPLES)
                                    .map(|p| tail_repro_pcm(&p))
                                    .ok()
                            })
                            .await
                            .ok()
                            .flatten();
                            let auto_prompt = initial_prompt_clone.lock().clone();
                            let bg_submit_meta = Some(DevSubmitDecisionMeta {
                                episode_id: Some(current_card_id.clone()),
                                submit_trigger: Some(if is_manual {
                                    "manual_shortcut".to_string()
                                } else {
                                    "timed_countdown_hud_focused".to_string()
                                }),
                                turn_score: (!is_manual).then_some(score),
                                used_smart_turn: (!is_manual).then_some(used_smart_turn),
                                countdown_ms,
                                infer_ms: *infer_ms_clone.lock(),
                            });
                            if auto_armed {
                                seal_submitted_dictation_card_only(
                                    &st,
                                    &current_card_id,
                                    &current_display,
                                    &final_submitted,
                                    "sent",
                                    subtitle,
                                    &trace_clone,
                                    &engine,
                                    last_sample_count,
                                    auto_prompt,
                                    auto_pcm,
                                    bg_submit_meta,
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
                                subtitle,
                                &trace_clone,
                                &mut engine,
                                &typed_clone,
                                &engine_snapshot_clone,
                                last_sample_count,
                                auto_prompt,
                                auto_pcm,
                                bg_submit_meta,
                            );
                            episode_start_sample = last_sample_count;
                            hud_was_focused = true;
                            last_active_pass_finished_at = None;
                            tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                            continue;
                        }
                        hud_can_release_to_standby = true;
                    }
                } else {
                    // Ask HUD mode while HUD window itself is focused: still honor explicit
                    // "Send now" clicks and expire any ticking Smart Auto-Send countdown cleanly
                    // so Ask cards never freeze at `0.0s` or drop manual Send clicks.
                    let now_hud = std::time::Instant::now();
                    let manual_ask_send = send_ask_requested_clone.swap(false, Ordering::SeqCst);
                    let ask_prompt_to_send: Option<(String, bool, f32, bool)> = if manual_ask_send {
                        let prev_cd = auto_fsm.ask_countdown.take();
                        if prev_cd.is_some() {
                            set_ask_card_countdown_metadata(&st, &current_card_id, None);
                        }
                        let raw_draft = if !engine.typed_text.trim().is_empty() {
                            engine.typed_text.trim().to_string()
                        } else if !engine.last_transcript.trim().is_empty() {
                            engine.last_transcript.trim().to_string()
                        } else {
                            prev_cd
                                .as_ref()
                                .map(|cd| cd.prompt.clone())
                                .unwrap_or_default()
                        };
                        let cur_stt_cfg = st.settings.read().stt.clone();
                        let stripped = match apply_ask_send_keyword_strip(&raw_draft, &cur_stt_cfg)
                        {
                            AskKeywordStripOutcome::Stripped { prompt, .. } => prompt,
                            AskKeywordStripOutcome::EmptyAfterStrip { .. } => String::new(),
                            AskKeywordStripOutcome::Unchanged(t) => t,
                        };
                        let combined = combine_ask_amend_prompt(
                            auto_fsm.ask_amend_prefix.as_deref(),
                            &stripped,
                        );
                        let trimmed = combined.trim().to_string();
                        if trimmed.is_empty() {
                            None
                        } else {
                            Some((trimmed, true, 1.0_f32, false))
                        }
                    } else if let Some(fired) = auto_fsm.poll_expired_ask_countdown(now_hud) {
                        set_ask_card_countdown_metadata(&st, &current_card_id, None);
                        Some((fired.prompt, false, fired.score, fired.used_smart_turn))
                    } else {
                        None
                    };

                    if let Some((prompt, is_manual, score, used_smart_turn)) = ask_prompt_to_send {
                        cancel_pending_turn_eval(&mut pending_turn_eval);
                        let (cur_stt_cfg, cur_hotkeys) = {
                            let s = st.settings.read();
                            (s.stt.clone(), s.hotkeys.clone())
                        };
                        let pre_send_card_ids: std::collections::HashSet<String> =
                            st.cards.read().iter().map(|c| c.id.clone()).collect();
                        tracing::info!(
                            score = format!("{:.2}", score),
                            smart_turn = used_smart_turn,
                            manual = is_manual,
                            prompt_len = prompt.len(),
                            "continuous Ask dispatch firing while HUD focused"
                        );
                        let _ = st.events_tx.send(HudEvent::VoiceTranscribed(
                            TranscriptSegment::new(
                                TranscriptSpeaker::User,
                                TranscriptSource::PushToTalk,
                                prompt.clone(),
                            ),
                        ));
                        spawn_route_prompt_with_capture(
                            st.clone(),
                            Some(prompt.clone()),
                            None,
                            Some(AgentTargetKind::DirectVlm),
                            None,
                            "voice".to_string(),
                            None,
                            Vec::new(),
                            None,
                        );
                        auto_fsm.reset_ask_episode();
                        if !is_manual {
                            auto_fsm.last_auto_sent_ask = Some(LastAutoSentAsk {
                                sent_at: std::time::Instant::now(),
                                prompt,
                                meta: pre_send_card_ids,
                            });
                        }
                        active_timed_countdown_clone.store(false, Ordering::Relaxed);
                        engine.reset_for_context_switch(last_sample_count);
                        episode_start_sample = last_sample_count;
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
                        hud_was_focused = true;
                        last_active_pass_finished_at = None;
                        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                        continue;
                    }
                    hud_can_release_to_standby = auto_fsm.ask_countdown.is_none();
                }
                active_timed_countdown_clone.store(
                    auto_fsm
                        .external_countdown
                        .as_ref()
                        .is_some_and(|cd| !cd.armed_only)
                        || auto_fsm.ask_countdown.is_some(),
                    Ordering::Relaxed,
                );
                // If this is an auto-armed external session and the user focused the HUD's
                // PromptBar (or left the HUD focused past the idle standby timeout), release
                // the external session back to VAD standby immediately instead of holding the
                // microphone hostage in a pause loop — unless a timed countdown or manual send
                // is still in flight.
                if auto_armed {
                    let prompt_bar_wants_mic = is_prompt_bar_dictation_target_active(&st);
                    let standby_secs = st
                        .settings
                        .read()
                        .stt
                        .always_on_idle_standby_secs
                        .clamp(2, 30);
                    let idle_timed_out = hud_can_release_to_standby
                        && auto_armed_last_activity_at.elapsed()
                            >= std::time::Duration::from_secs(standby_secs);
                    let safe_to_release = hud_can_release_to_standby
                        && !send_ask_requested_clone.load(Ordering::SeqCst);
                    if safe_to_release && (prompt_bar_wants_mic || idle_timed_out) {
                        auto_fsm.external_countdown = None;
                        set_dictation_card_countdown_metadata(
                            &st,
                            &current_card_id,
                            &current_display,
                            false,
                            false,
                            None,
                        );
                        let typed = engine.typed_text.trim().to_string();
                        if typed.is_empty() {
                            st.dismiss_card(&current_card_id);
                        } else {
                            {
                                let mut guard = st.cards.write();
                                if let Some(c) =
                                    guard.iter_mut().find(|c| c.id == current_card_id)
                                {
                                    c.subtitle = Some(format!("Dictated into {current_display}"));
                                }
                            }
                            let audio_for_repro = st.audio.clone();
                            let win_start = engine.window_start_sample;
                            let idle_pcm = tokio::task::spawn_blocking(move || {
                                let from_win = if win_start > 0 {
                                    audio_for_repro
                                        .snapshot_pcm_16khz_window_if_ready(
                                            win_start.saturating_sub(8_000),
                                            0,
                                            0,
                                            0,
                                            usize::MAX,
                                        )
                                        .ok()
                                        .and_then(|(_, buf)| buf)
                                        .filter(|p| !p.is_empty())
                                        .map(|p| tail_repro_pcm(&p))
                                } else {
                                    None
                                };
                                from_win.or_else(|| {
                                    audio_for_repro
                                        .snapshot_pcm_16khz_tail(
                                            dictation_trace::MAX_REPRO_PCM_SAMPLES,
                                        )
                                        .map(|p| tail_repro_pcm(&p))
                                        .ok()
                                })
                            })
                            .await
                            .ok()
                            .flatten();
                            cache_recent_dictation_repro(
                                &st,
                                &current_card_id,
                                &trace_clone,
                                &engine,
                                &typed,
                                idle_pcm.as_deref(),
                                "always_on_hud_focus_standby",
                            );
                            st.finish_card_if_streaming(
                                &current_card_id,
                                HudCardStatus::Done,
                                Some(typed),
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
                // Pause live dictation while the user has keyboard focus inside the HUD itself
                // (e.g., typing a Flag comment, fixing a transcript, or editing Settings) so
                // mechanical keyclicks never wake Whisper and OS injection never steals focus.
                hud_was_focused = true;
                last_active_pass_finished_at = None;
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
                            current_orca_pane = current_win
                                .context_key
                                .as_deref()
                                .and_then(adapters::orca::parse_orca_pane_from_context_key)
                                .or_else(adapters::current_cached_orca_pane_target);
                        }
                        current_display = next_display.clone();
                        current_context_key = latest_key;
                        if let Some(cd) = auto_fsm.external_countdown.as_mut() {
                            cd.target.target_display = current_display.clone();
                            if cd.target.orca_pane.is_none() {
                                cd.target.orca_pane = current_orca_pane.clone();
                            }
                        }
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
                                    if dst.contains_key("autoSendTarget") {
                                        dst.insert(
                                            "autoSendTarget".to_string(),
                                            json!(next_display),
                                        );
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
                        let (refreshed_prompt, refreshed_screen_terms) =
                            build_active_whisper_prompt(&st, &stt_cfg);
                        *initial_prompt_clone.lock() = refreshed_prompt;
                        text_pipeline =
                            build_active_text_pipeline(&st, &stt_cfg, &refreshed_screen_terms);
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
                    let mut switch_submit_meta: Option<DevSubmitDecisionMeta> = None;
                    if !current_dictates_to_app {
                        if let Some(fired) = auto_fsm.ask_countdown.take() {
                            set_ask_card_countdown_metadata(&st, &current_card_id, None);
                            if cur_stt_cfg.auto_submit_accelerate_on_switch
                                && !fired.prompt.trim().is_empty()
                            {
                                tracing::info!(
                                    score = format!("{:.2}", fired.score),
                                    smart_turn = fired.used_smart_turn,
                                    prompt_len = fired.prompt.len(),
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
                        && !auto_fsm.explicit_cancel
                    {
                        let now = std::time::Instant::now();
                        let recovered_cd = auto_fsm.take_external_countdown_for_switch(now);
                        if recovered_cd.is_some() {
                            set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                        }
                        let switch_cd = recovered_cd.or_else(|| {
                            if !had_prev_text || !auto_fsm.eligible_for_switch_fallback(now) {
                                return None;
                            }
                            let prev_submit_res =
                                crate::adapters_ext::resolve_dictation_submit_for_window(
                                    &st,
                                    &current_win,
                                    &cur_stt_cfg,
                                );
                            if prev_submit_res.policy
                                != dictation_core::DictationSubmitPolicy::AutoSubmit
                                || !prev_submit_res.can_accelerate_on_switch
                            {
                                return None;
                            }
                            let syn = dictation_core::switch_submit_fallback_score(
                                &prev_text,
                                &engine.last_transcript,
                                auto_armed,
                                auto_fsm.last_avg_token_prob,
                            )?;
                            Some(DictationAutoSubmitCountdown {
                                started_at: now,
                                total_ms: 0,
                                armed_only: true,
                                typed_text: prev_text.clone(),
                                score: syn,
                                used_smart_turn: false,
                                submit_key: prev_submit_res.submit_key,
                                can_accelerate_on_switch: true,
                                target: ExternalSubmitTarget {
                                    target_pid: current_pid,
                                    target_display: current_display.clone(),
                                    orca_pane: current_orca_pane.clone(),
                                },
                            })
                        });
                        if let Some(cd) = switch_cd {
                            let resolved_prev = st.adapter_registry.resolve(&current_win);
                            let has_adapter_custom = resolved_prev.submit.submit_key
                                == hud_sdk::AdapterSubmitKey::AdapterCustom;
                            let dispatch = dictation_core::plan_switch_submit_dispatch(
                                cd.can_accelerate_on_switch,
                                has_adapter_custom,
                                cd.target.target_pid,
                                latest_win.pid,
                                cd.submit_key,
                            );
                            if cd.can_accelerate_on_switch {
                                let _send_guard = st.enter_outbound_send();
                                let delivered = match dispatch {
                                    dictation_core::SwitchSubmitDispatch::AdapterCustom => {
                                        dispatch_submit_via_adapter(
                                            &st.adapter_registry,
                                            &current_win,
                                            cd.target
                                                .orca_pane
                                                .as_ref()
                                                .map(|(wt, pk)| (wt.as_str(), pk.as_deref())),
                                        )
                                        .await
                                        .unwrap_or(false)
                                    }
                                    dictation_core::SwitchSubmitDispatch::BackgroundPidKey {
                                        target_pid,
                                        submit_key,
                                    } => {
                                        let use_cmd_enter =
                                            submit_key == dictation_core::SubmitKeyKind::CmdReturn;
                                        tokio::task::spawn_blocking(move || {
                                            press_submit_key_in_app(
                                                Some(target_pid),
                                                use_cmd_enter,
                                                true,
                                            )
                                        })
                                        .await
                                        .unwrap_or(false)
                                    }
                                    dictation_core::SwitchSubmitDispatch::KeepDraft => false,
                                };
                                tracing::info!(
                                    target = %cd.target.target_display,
                                    delivered,
                                    same_pid = cd.target.target_pid == latest_win.pid,
                                    had_orca_pane = cd.target.orca_pane.is_some(),
                                    "accelerated external dictation submit on context switch"
                                );
                                if delivered {
                                    if let Some((wt_id, pane_key)) = cd.target.orca_pane.clone() {
                                        crate::attention::spawn_watch_orca_pane(
                                            st.clone(),
                                            wt_id,
                                            pane_key,
                                        );
                                    }
                                    switch_submit_meta = Some(DevSubmitDecisionMeta {
                                        episode_id: Some(prev_card_id.clone()),
                                        submit_trigger: Some("switch".to_string()),
                                        turn_score: Some(cd.score),
                                        used_smart_turn: Some(cd.used_smart_turn),
                                        countdown_ms: Some(cd.total_ms),
                                        infer_ms: *infer_ms_clone.lock(),
                                    });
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
                    } else if auto_fsm.external_countdown.take().is_some() {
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
                        // skip creating a new streaming card — we will return to silent VAD
                        // standby right after flushing the completed episode's trace, repro cache,
                        // and Switch-to-Submit telemetry below.
                        let return_to_standby = auto_armed
                            && !crate::always_on_voice::is_window_eligible_for_auto_arm(
                                &st,
                                &latest_win,
                            );

                        if !return_to_standby {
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
                        }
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
                    let privacy_paused = is_dictation_privacy_paused(&st);
                    let flushed_ctx = if privacy_paused {
                        if had_prev_text {
                            trace_clone.lock().reset_episode_without_flush(
                                current_card_id.clone(),
                                next_display.clone(),
                                &engine,
                            );
                        } else {
                            let _ = trace_clone
                                .lock()
                                .switch_context(next_display.clone(), &engine);
                        }
                        None
                    } else if had_prev_text {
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
                            let pcm_for_dev = pcm_tail.clone();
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
                            let prev_card_id_for_meta = prev_card_id.clone();
                            spawn_live_dictation_voice_dataset_recording(
                                st.clone(),
                                prev_card_id,
                                dev_typed.clone(),
                                engine.window_start_sample,
                                last_sample_count,
                                initial_prompt_clone.lock().clone(),
                                voice_ds_pcm,
                                engine.last_avg_token_prob,
                                engine.last_min_token_prob,
                            );
                            let switch_meta = switch_submit_meta.take().or_else(|| {
                                Some(DevSubmitDecisionMeta {
                                    episode_id: Some(prev_card_id_for_meta),
                                    submit_trigger: Some("context_switch_draft".to_string()),
                                    turn_score: None,
                                    used_smart_turn: None,
                                    countdown_ms: None,
                                    infer_ms: *infer_ms_clone.lock(),
                                })
                            });
                            spawn_dev_utterance_recording_with_meta(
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
                                switch_meta,
                            );
                        }
                    }

                    // Complete the deferred "Fire & Walk Away" return to silent VAD standby now
                    // that the previous episode's trace, repro cache, and Switch-to-Submit
                    // telemetry have been flushed cleanly.
                    if had_prev_text
                        && auto_armed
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

                    // Query the current live sample counter BEFORE resetting so audio spoken
                    // between the previous Whisper pass and the context switch never leaks into
                    // the newly focused worktree/channel/app.
                    let audio_for_count = st.audio.clone();
                    let cur_window_start = engine.window_start_sample;
                    let live_sample_count = tokio::task::spawn_blocking(move || {
                        audio_for_count
                            .snapshot_pcm_16khz_window_if_ready(
                                cur_window_start,
                                usize::MAX,
                                0,
                                usize::MAX,
                                0,
                            )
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
                    episode_start_sample = live_sample_count;
                    last_injected_at = None;
                    last_word_injected_at = None;
                    last_active_pass_finished_at = None;
                    cancel_pending_turn_eval(&mut pending_turn_eval);
                    let cleared = auto_fsm.reset_all();
                    if cleared.ask {
                        set_ask_card_countdown_metadata(&st, &current_card_id, None);
                    }
                    if cleared.external {
                        set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                    }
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
                        current_win
                            .context_key
                            .as_deref()
                            .and_then(adapters::orca::parse_orca_pane_from_context_key)
                            .or_else(adapters::current_cached_orca_pane_target)
                    } else {
                        None
                    };
                    current_pid = latest_win.pid;
                    current_display = next_display;
                    current_context_key = latest_key;
                    *target_pid_clone.lock() = current_pid;
                    *target_app_name_clone.lock() = current_display.clone();
                    *target_context_key_clone.lock() = current_context_key.clone();
                    let (refreshed_prompt, refreshed_screen_terms) =
                        build_active_whisper_prompt(&st, &stt_cfg);
                    *initial_prompt_clone.lock() = refreshed_prompt;
                    text_pipeline =
                        build_active_text_pipeline(&st, &stt_cfg, &refreshed_screen_terms);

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
                let res = crate::adapters_ext::resolve_dictation_submit_for_window(
                    &st,
                    &current_win,
                    &cur_stt_cfg,
                );
                let had_cd = auto_fsm.external_countdown.take().is_some();
                if had_cd {
                    set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                }
                auto_fsm.pending_external_keyword = None;
                let draft = engine.typed_text.trim().to_string();
                if !draft.is_empty() || had_cd {
                    let strip_plan = active_ask_send_keyword(&cur_stt_cfg).and_then(|kw| {
                        dictation_core::plan_external_keyword_strip(&engine.typed_text, &kw)
                    });
                    let (kw_strip, final_text) = match strip_plan {
                        Some((bs, suffix, cleaned)) => (Some((bs, suffix)), cleaned),
                        None => {
                            if !has_user_interacted_since(last_injected_at) {
                                if let Some((bs, suffix, updated)) =
                                    dictation_core::plan_streaming_terminal_punct_flush_for_style(
                                        &engine.typed_text,
                                        &engine.last_transcript,
                                        text_pipeline.style(),
                                    )
                                {
                                    (Some((bs, suffix)), updated)
                                } else {
                                    (None, draft)
                                }
                            } else {
                                (None, draft)
                            }
                        }
                    };
                    let delivered = execute_external_dictation_submit(
                        &st,
                        current_pid,
                        res.submit_key,
                        kw_strip,
                    )
                    .await;
                    if delivered {
                        let submitted_card_id = current_card_id.clone();
                        if !final_text.is_empty() && final_text != engine.typed_text.trim() {
                            engine.typed_text = final_text.clone();
                        }
                        last_injected_at = Some(std::time::Instant::now());
                        last_word_injected_at = None;
                        cancel_pending_turn_eval(&mut pending_turn_eval);
                        auto_fsm.reset_external_episode();
                        let send_now_prompt = initial_prompt_clone.lock().clone();
                        let manual_submit_meta = Some(DevSubmitDecisionMeta {
                            episode_id: Some(submitted_card_id.clone()),
                            submit_trigger: Some("manual_shortcut".to_string()),
                            turn_score: None,
                            used_smart_turn: None,
                            countdown_ms: None,
                            infer_ms: *infer_ms_clone.lock(),
                        });
                        if auto_armed {
                            seal_submitted_dictation_card_only(
                                &st,
                                &current_card_id,
                                &current_display,
                                &final_text,
                                "sent",
                                format!("✓ Sent to {current_display}"),
                                &trace_clone,
                                &engine,
                                last_sample_count,
                                send_now_prompt,
                                None,
                                manual_submit_meta,
                            );
                            stop_clone.store(true, Ordering::Relaxed);
                            crate::always_on_voice::spawn_return_auto_armed_to_standby(
                                st.clone(),
                                stop_clone.clone(),
                            );
                            crate::attention::maybe_auto_advance_within_app_after_submit(
                                st.clone(),
                                current_win.clone(),
                                Some(submitted_card_id),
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
                            manual_submit_meta,
                        );
                        crate::attention::maybe_auto_advance_within_app_after_submit(
                            st.clone(),
                            current_win.clone(),
                            Some(submitted_card_id),
                        );
                        episode_start_sample = last_sample_count;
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
                            if let Ok(res) = run_dictation_whisper_pass(
                                &st,
                                &stt_cfg,
                                pcm,
                                None,
                                DictationWhisperPassKind::StreamingPreview {
                                    speech_preverified: false,
                                },
                                Some(stop_clone.clone()),
                            )
                            .await
                            {
                                let cleaned = text_pipeline.apply(res.text.trim());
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
                    combine_ask_amend_prompt(auto_fsm.ask_amend_prefix.as_deref(), &final_question);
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
                    episode_start_sample = reset_sample_count;
                    if auto_fsm.reset_ask_episode() {
                        set_ask_card_countdown_metadata(&st, &current_card_id, None);
                    }
                    auto_fsm.last_auto_sent_ask = None;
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
                // WindowServer HID drain settle margin, and >= 150ms ago so pressing the stop
                // hotkey itself never false-triggers this flag.
                if elapsed > 0.30
                    && seconds_since_last_user_input()
                        .is_some_and(|idle| idle >= 0.15 && idle + 0.25 < elapsed)
                {
                    user_touched_clone.store(true, Ordering::Relaxed);
                }
            }
            let tick_started_at = std::time::Instant::now();
            let audio = st.audio.clone();
            let prev_samples = last_sample_count;
            let req_window_start = engine.window_start_sample;
            let has_pending_timers = pending_turn_eval.is_some()
                || auto_fsm.pending_ask_keyword.is_some()
                || auto_fsm.pending_external_keyword.is_some()
                || auto_fsm.ask_countdown.is_some()
                || auto_fsm.external_countdown.is_some()
                || auto_fsm.last_auto_sent_ask.is_some()
                || auto_fsm.ask_hold_retry_at_ms.is_some()
                || auto_fsm.external_hold_retry_at_ms.is_some();
            let poll_min_delta = live_snapshot_poll_delta_samples(
                hud_was_focused,
                last_active_pass_finished_at.is_some(),
                has_pending_timers,
                req_window_start,
                engine.last_transcribed_samples,
                prev_samples,
                consecutive_no_change_passes,
            );
            let snap = tokio::task::spawn_blocking(move || {
                audio.snapshot_pcm_16khz_window_if_ready(
                    req_window_start,
                    4_000,
                    prev_samples,
                    poll_min_delta,
                    usize::MAX,
                )
            })
            .await;
            let mut tick_timings = TickStageTimings {
                snapshot_dsp_ms: tick_started_at.elapsed().as_secs_f64() * 1000.0,
                ..Default::default()
            };
            let (sample_count, pcm_slice) = match snap {
                Ok(Ok((len, Some(buf)))) => (len, buf),
                Ok(Ok((len, None))) => {
                    if hud_was_focused && len > 0 {
                        hud_was_focused = false;
                        last_sample_count = len;
                        last_injected_at = None;
                        last_active_pass_finished_at = None;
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
                last_active_pass_finished_at = None;
                engine.skip_muted_audio(sample_count);
                *engine_snapshot_clone.lock() = engine.clone();
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                continue;
            }
            let base_sample = sample_count.saturating_sub(pcm_slice.len());

            // Continuous Ask HUD mode (e.g., Orca -> Chrome):
            // 1. Confirm trailing voice send keyword after 250ms quiet tail.
            // 2. Smart Auto-Send (Smart Turn + linguistic completeness + desktop cues) with
            //    cancellable countdown and 1.8s Continue-to-Amend recovery.
            if !current_dictates_to_app {
                let (cur_stt_cfg, cur_hotkeys) = {
                    let s = st.settings.read();
                    (s.stt.clone(), s.hotkeys.clone())
                };
                let speech_gate = dictation_speech_gate(cur_stt_cfg.vad_threshold);
                let recent_len = sample_count.saturating_sub(prev_samples).min(pcm_slice.len());
                let recent_vad_t0 = std::time::Instant::now();
                let (probed_engine, recent_is_speech) = detect_live_engine_recent_speech_async(
                    engine,
                    base_sample,
                    &pcm_slice,
                    recent_len,
                    cur_stt_cfg.vad_threshold,
                )
                .await;
                engine = probed_engine;
                tick_timings.slice_vad_ms += recent_vad_t0.elapsed().as_secs_f64() * 1000.0;

                let now = std::time::Instant::now();
                if recent_is_speech {
                    let (confirmed_speech, cleared_ask_cd, amend_win) =
                        auto_fsm.on_ask_speech_tick(sample_count, recent_len, now);
                    if confirmed_speech {
                        cancel_pending_turn_eval(&mut pending_turn_eval);
                        auto_armed_last_activity_at = now;
                        if cleared_ask_cd {
                            set_ask_card_countdown_metadata(&st, &current_card_id, None);
                        }
                        if let Some(prev_sent) = amend_win {
                            tracing::info!(
                                prev_prompt_len = prev_sent.prompt.len(),
                                "continuous Ask Continue-to-Amend triggered — aborting partial stream"
                            );
                            abort_recent_auto_sent_ask(&st, &prev_sent.meta);
                            auto_fsm.ask_amend_prefix = Some(prev_sent.prompt);
                        }
                    }
                } else {
                    auto_fsm.on_ask_quiet_tick();
                    auto_fsm.expire_ask_amend_window(now);
                }

                let ask_tail_quiet = pcm_slice.len() >= dictation_core::KEYWORD_QUIET_TAIL_SAMPLES
                    && dictation_core::compute_rms(
                        &pcm_slice[pcm_slice.len() - dictation_core::KEYWORD_QUIET_TAIL_SAMPLES..],
                    ) < speech_gate;
                if let Some(confirmed_kw) =
                    auto_fsm.poll_pending_ask_keyword(sample_count, ask_tail_quiet)
                {
                    if !confirmed_kw.prompt.trim().is_empty() {
                        cancel_pending_turn_eval(&mut pending_turn_eval);
                        let prompt = combine_ask_amend_prompt(
                            auto_fsm.ask_amend_prefix.as_deref(),
                            confirmed_kw.prompt.trim(),
                        );
                        if auto_fsm.reset_ask_episode() {
                            set_ask_card_countdown_metadata(&st, &current_card_id, None);
                        }
                        auto_fsm.last_auto_sent_ask = None;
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
                        episode_start_sample = sample_count;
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
                if let Some(fired) = auto_fsm.poll_expired_ask_countdown(now) {
                    cancel_pending_turn_eval(&mut pending_turn_eval);
                    set_ask_card_countdown_metadata(&st, &current_card_id, None);
                    let pre_send_card_ids: std::collections::HashSet<String> =
                        st.cards.read().iter().map(|c| c.id.clone()).collect();
                    tracing::info!(
                        score = format!("{:.2}", fired.score),
                        smart_turn = fired.used_smart_turn,
                        prompt_len = fired.prompt.len(),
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
                    auto_fsm.reset_ask_episode();
                    auto_fsm.last_auto_sent_ask = Some(LastAutoSentAsk {
                        sent_at: std::time::Instant::now(),
                        prompt: fired.prompt,
                        meta: pre_send_card_ids,
                    });
                    engine.reset_for_context_switch(sample_count);
                    episode_start_sample = sample_count;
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
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                    continue;
                } else if auto_fsm.ask_countdown.is_none()
                    && cur_stt_cfg.ask_auto_send_enabled
                    && !auto_fsm.suppressed_until_speech
                    && auto_fsm.pending_ask_keyword.is_none()
                    && !recent_is_speech
                {
                    let silence_ms = auto_fsm
                        .ask_last_speech_at
                        .map(|t| t.elapsed().as_millis() as u64)
                        .unwrap_or(0);
                    let raw_draft = if !engine.typed_text.trim().is_empty() {
                        engine.typed_text.trim().to_string()
                    } else {
                        engine.last_transcript.trim().to_string()
                    };
                    let candidate = combine_ask_amend_prompt(
                        auto_fsm.ask_amend_prefix.as_deref(),
                        &raw_draft,
                    );
                    let has_unevaluated_ask = !candidate.trim().is_empty()
                        && (candidate != auto_fsm.ask_last_eval_text
                            || (auto_fsm.ask_last_speech_samples > 0
                                && auto_fsm.ask_last_transcribed_samples
                                    >= auto_fsm.ask_last_speech_samples
                                && auto_fsm.ask_last_eval_samples
                                    < auto_fsm.ask_last_speech_samples));
                    let due_hold_retry = auto_fsm
                        .ask_hold_retry_at_ms
                        .is_some_and(|target_ms| silence_ms >= target_ms)
                        && !candidate.trim().is_empty();
                    let pause_polish_pending = is_primary_whisper_model_cached(&cur_stt_cfg)
                        && engine.has_pending_pause_polish(sample_count);
                    if pending_turn_eval
                        .as_ref()
                        .is_some_and(|p| p.is_ask && p.handle.is_finished())
                    {
                        if let Some(pending) = pending_turn_eval.take() {
                            if let Ok(raw_eval) = pending.handle.await {
                                if pending.candidate == candidate {
                                    let effective_silence_ms = pending
                                        .started_silence_ms
                                        .saturating_add(pending.started_at.elapsed().as_millis() as u64);
                                    let eval = dictation_core::apply_sustained_silence_override(
                                        raw_eval,
                                        effective_silence_ms,
                                    );
                                    if let dictation_core::TurnDecision::WaitMs(target_wait_ms) =
                                        eval.decision
                                    {
                                        let remaining_ms = target_wait_ms
                                            .saturating_sub(effective_silence_ms)
                                            .max(450);
                                        let used_smart_turn = eval.acoustic_eou.is_some();
                                        set_ask_card_countdown_metadata(
                                            &st,
                                            &current_card_id,
                                            Some((remaining_ms, eval.combined_score, used_smart_turn)),
                                        );
                                        let ask_prompt =
                                            dictation_core::transcript_with_streaming_terminal_punct(
                                                &pending.candidate,
                                                &engine.last_transcript,
                                            );
                                        auto_fsm.ask_countdown = Some(AskAutoSendCountdown {
                                            started_at: std::time::Instant::now(),
                                            total_ms: remaining_ms,
                                            prompt: ask_prompt,
                                            score: eval.combined_score,
                                            used_smart_turn,
                                        });
                                    } else {
                                        auto_fsm.ask_hold_retry_at_ms =
                                            dictation_core::next_hold_retry_silence_ms(
                                                &eval,
                                                effective_silence_ms,
                                            );
                                    }
                                }
                            }
                        }
                    } else if pending_turn_eval.is_none()
                        && !pause_polish_pending
                        && ((has_unevaluated_ask && silence_ms >= 400) || due_hold_retry)
                    {
                        auto_fsm.ask_last_eval_samples = auto_fsm
                            .ask_last_speech_samples
                            .max(auto_fsm.ask_last_transcribed_samples)
                            .max(sample_count);
                        auto_fsm.ask_last_eval_text = candidate.clone();
                        auto_fsm.ask_hold_retry_at_ms = None;
                        let tail_8s = dictation_core::slice_smart_turn_audio_window(
                            &pcm_slice,
                            base_sample,
                            auto_fsm.ask_last_speech_samples,
                        );
                        let speech_secs = auto_fsm
                            .ask_first_speech_samples
                            .map(|s| sample_count.saturating_sub(s) as f32 / 16_000.0)
                            .unwrap_or(0.0);
                        let focused_editable = st
                            .focused_window
                            .read()
                            .as_ref()
                            .and_then(|w| w.focused_element_editable)
                            .unwrap_or(false);
                        let st_turn = st.clone();
                        let cand_for_task = dictation_core::transcript_with_streaming_terminal_punct(
                            &candidate,
                            &engine.last_transcript,
                        );
                        let handle = tokio::spawn(async move {
                            evaluate_ask_auto_send_turn(
                                &st_turn,
                                tail_8s,
                                cand_for_task,
                                current_pid,
                                focused_editable,
                                speech_secs,
                                None,
                            )
                            .await
                        });
                        pending_turn_eval = Some(PendingTurnEval {
                            is_ask: true,
                            candidate,
                            started_silence_ms: silence_ms,
                            started_at: std::time::Instant::now(),
                            due_hold_retry,
                            can_accel: false,
                            submit_key: dictation_core::SubmitKeyKind::Return,
                            handle,
                        });
                    }
                }
            } else {
                // External App Dictation (e.g., Orca, Claude, ChatGPT, Slack, Terminal):
                // 1. Track speech pauses & immediately abort any active countdown if the user
                //    resumes speaking or touches keyboard/mouse.
                // 2. Confirm trailing spoken submit keyword ("send it") after 250ms quiet tail,
                //    backspace-strip the trigger phrase, and press Enter / Cmd+Enter.
                // 3. For allowlisted Safe Auto-Submit apps (Orca, Claude, ChatGPT, etc.), run
                //    Smart Turn end-of-turn detection with a visible, cancellable countdown.
                let cur_stt_cfg = st.settings.read().stt.clone();
                let submit_res = crate::adapters_ext::resolve_dictation_submit_for_window(
                    &st,
                    &current_win,
                    &cur_stt_cfg,
                );
                let speech_gate = dictation_speech_gate(cur_stt_cfg.vad_threshold);
                let recent_len = sample_count.saturating_sub(prev_samples).min(pcm_slice.len());
                let recent_vad_t0 = std::time::Instant::now();
                let (probed_engine, recent_is_speech) = detect_live_engine_recent_speech_async(
                    engine,
                    base_sample,
                    &pcm_slice,
                    recent_len,
                    cur_stt_cfg.vad_threshold,
                )
                .await;
                engine = probed_engine;
                tick_timings.slice_vad_ms += recent_vad_t0.elapsed().as_secs_f64() * 1000.0;

                let now = std::time::Instant::now();
                if recent_is_speech {
                    let (confirmed_speech, cleared_ext_cd) =
                        auto_fsm.on_external_speech_tick(sample_count, recent_len, now);
                    if confirmed_speech {
                        cancel_pending_turn_eval(&mut pending_turn_eval);
                        auto_armed_last_activity_at = now;
                        if current_orca_pane.is_none() && adapters::orca::is_orca_app(&current_win) {
                            current_orca_pane = current_win
                                .context_key
                                .as_deref()
                                .and_then(adapters::orca::parse_orca_pane_from_context_key)
                                .or_else(adapters::current_cached_orca_pane_target);
                        }
                        if cleared_ext_cd {
                            set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                        }
                    }
                } else {
                    auto_fsm.on_external_quiet_tick();
                    if has_user_interacted_since(last_injected_at) {
                        cancel_pending_turn_eval(&mut pending_turn_eval);
                        if auto_fsm.on_external_user_interaction(now) {
                            set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                        }
                    }
                }

                // Check spoken voice-flag phrase on quiet ticks BEFORE keyword confirm or Smart
                // Turn auto-submit. In single-model mode `slice_window` sleeps after 250ms of
                // silence so post-pass alone would miss the 400ms quiet-tail gate and allow Smart
                // Auto-Submit to send "flag bug ..." to the target app.
                // Skip redundant 25 Hz RMS + phrase tokenization when `(typed_text, phrases)`
                // already evaluated negative during quiet silence.
                let voice_flag_phrases_to_check: Option<String> =
                    if !recent_is_speech && !engine.typed_text.is_empty() && pcm_slice.len() >= 6_400 {
                        let settings_guard = st.settings.read();
                        let cfg = &settings_guard.dev_recorder;
                        if effective_dev_recorder_enabled(cfg)
                            && !cfg.voice_flag_phrases.trim().is_empty()
                            && (last_voice_flag_checked_text != engine.typed_text
                                || last_voice_flag_checked_phrases != cfg.voice_flag_phrases)
                        {
                            Some(cfg.voice_flag_phrases.clone())
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                if let Some(voice_flag_phrases) = voice_flag_phrases_to_check {
                    let tail_6400_rms = dictation_core::compute_rms(
                        &pcm_slice[pcm_slice.len() - 6_400..],
                    );
                    if tail_6400_rms < speech_gate {
                        if let Some(flag_match) = dictation_core::detect_voice_flag_phrase(
                            &engine.typed_text,
                            &voice_flag_phrases,
                        ) {
                            last_voice_flag_checked_text.clear();
                            last_voice_flag_checked_phrases.clear();
                            cancel_pending_turn_eval(&mut pending_turn_eval);
                            auto_fsm.pending_external_keyword = None;
                            if auto_fsm.external_countdown.take().is_some() {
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
                                disarm_ask_hotkey.preserve_slot_for_handoff();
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
                                episode_start_sample = sample_count;
                                *typed_clone.lock() = String::new();
                                *engine_snapshot_clone.lock() = engine.clone();
                                auto_fsm.reset_external_episode();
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
                                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                                continue;
                            }
                        } else {
                            last_voice_flag_checked_text.clear();
                            last_voice_flag_checked_text.push_str(&engine.typed_text);
                            last_voice_flag_checked_phrases = voice_flag_phrases;
                        }
                    }
                }

                // Confirm pending trailing spoken submit keyword after 250ms quiet tail.
                let ext_tail_quiet = if auto_fsm.pending_external_keyword.is_some()
                    && pcm_slice.len() >= dictation_core::KEYWORD_QUIET_TAIL_SAMPLES
                {
                    let tail = &pcm_slice
                        [pcm_slice.len() - dictation_core::KEYWORD_QUIET_TAIL_SAMPLES..];
                    if dictation_core::compute_rms(tail) >= speech_gate {
                        false
                    } else if !engine.meets_silero_prefloor(tail) {
                        true
                    } else {
                        let tail_owned = tail.to_vec();
                        let probe = engine.clone();
                        let kw_vad_t0 = std::time::Instant::now();
                        let has_speech = tokio::task::spawn_blocking(move || {
                            probe.has_speech_in_slice(&tail_owned)
                        })
                        .await
                        .unwrap_or(false);
                        tick_timings.slice_vad_ms += kw_vad_t0.elapsed().as_secs_f64() * 1000.0;
                        !has_speech
                    }
                } else {
                    false
                };
                if let Some(confirmed_kw) =
                    auto_fsm.poll_pending_external_keyword(sample_count, ext_tail_quiet)
                {
                    cancel_pending_turn_eval(&mut pending_turn_eval);
                    if auto_fsm.external_countdown.take().is_some() {
                        set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                    }
                    let delivered = execute_external_dictation_submit(
                        &st,
                        current_pid,
                        confirmed_kw.submit_key,
                        Some((confirmed_kw.backspaces, confirmed_kw.suffix_insert.clone())),
                    )
                    .await;
                    if delivered {
                        let submitted_card_id = current_card_id.clone();
                        last_injected_at = Some(std::time::Instant::now());
                        last_word_injected_at = None;
                        cancel_pending_turn_eval(&mut pending_turn_eval);
                        auto_fsm.reset_external_episode();
                        let cleaned = &confirmed_kw.cleaned_text;
                        let kw_pcm = Some(
                            snapshot_episode_repro_pcm(
                                &st.audio,
                                base_sample,
                                &pcm_slice,
                                episode_start_sample,
                                engine.window_start_sample,
                                sample_count,
                            )
                            .await,
                        );
                        let kw_prompt = initial_prompt_clone.lock().clone();
                        let kw_submit_meta = Some(DevSubmitDecisionMeta {
                            episode_id: Some(submitted_card_id.clone()),
                            submit_trigger: Some("keyword".to_string()),
                            turn_score: None,
                            used_smart_turn: None,
                            countdown_ms: None,
                            infer_ms: *infer_ms_clone.lock(),
                        });
                        if auto_armed {
                            seal_submitted_dictation_card_only(
                                &st,
                                &current_card_id,
                                &current_display,
                                cleaned,
                                "sent",
                                format!("✓ Sent to {current_display}"),
                                &trace_clone,
                                &engine,
                                sample_count,
                                kw_prompt,
                                kw_pcm,
                                kw_submit_meta,
                            );
                            stop_clone.store(true, Ordering::Relaxed);
                            crate::always_on_voice::spawn_return_auto_armed_to_standby(
                                st.clone(),
                                stop_clone.clone(),
                            );
                            crate::attention::maybe_auto_advance_within_app_after_submit(
                                st.clone(),
                                current_win.clone(),
                                Some(submitted_card_id),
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
                            kw_submit_meta,
                        );
                        crate::attention::maybe_auto_advance_within_app_after_submit(
                            st.clone(),
                            current_win.clone(),
                            Some(submitted_card_id),
                        );
                        episode_start_sample = sample_count;
                        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                        continue;
                    }
                }

                // Active Smart Turn auto-submit countdown expiry check (skipped in SwitchOnly armed mode).
                if let Some(fired) = auto_fsm.poll_expired_external_countdown(now) {
                    set_card_auto_send_countdown_metadata(&st, &current_card_id, None);
                    tracing::info!(
                        score = format!("{:.2}", fired.score),
                        smart_turn = fired.used_smart_turn,
                        target = %fired.target.target_display,
                        "external dictation Smart Auto-Submit firing"
                    );
                    let punct_flush = if !has_user_interacted_since(last_injected_at) {
                        dictation_core::plan_streaming_terminal_punct_flush_for_style(
                            &engine.typed_text,
                            &engine.last_transcript,
                            text_pipeline.style(),
                        )
                    } else {
                        None
                    };
                    let pre_submit_edit = punct_flush
                        .as_ref()
                        .map(|(bs, suffix, _)| (*bs, suffix.clone()));
                    let delivered = execute_external_dictation_submit(
                        &st,
                        fired.target.target_pid,
                        fired.submit_key,
                        pre_submit_edit,
                    )
                    .await;
                    if delivered {
                        let submitted_card_id = current_card_id.clone();
                        if let Some((_, _, updated_typed)) = punct_flush {
                            engine.typed_text = updated_typed;
                        }
                        let final_submitted = if !engine.typed_text.trim().is_empty() {
                            engine.typed_text.trim().to_string()
                        } else {
                            fired.typed_text.clone()
                        };
                        last_injected_at = Some(std::time::Instant::now());
                        last_word_injected_at = None;
                        cancel_pending_turn_eval(&mut pending_turn_eval);
                        auto_fsm.reset_external_episode();
                        let auto_pcm = Some(
                            snapshot_episode_repro_pcm(
                                &st.audio,
                                base_sample,
                                &pcm_slice,
                                episode_start_sample,
                                engine.window_start_sample,
                                sample_count,
                            )
                            .await,
                        );
                        let auto_prompt = initial_prompt_clone.lock().clone();
                        let timed_submit_meta = Some(DevSubmitDecisionMeta {
                            episode_id: Some(submitted_card_id.clone()),
                            submit_trigger: Some("timed_countdown".to_string()),
                            turn_score: Some(fired.score),
                            used_smart_turn: Some(fired.used_smart_turn),
                            countdown_ms: Some(fired.total_ms),
                            infer_ms: *infer_ms_clone.lock(),
                        });
                        if auto_armed {
                            seal_submitted_dictation_card_only(
                                &st,
                                &current_card_id,
                                &current_display,
                                &final_submitted,
                                "sent",
                                format!("✓ Auto-sent to {current_display}"),
                                &trace_clone,
                                &engine,
                                sample_count,
                                auto_prompt,
                                auto_pcm,
                                timed_submit_meta,
                            );
                            stop_clone.store(true, Ordering::Relaxed);
                            crate::always_on_voice::spawn_return_auto_armed_to_standby(
                                st.clone(),
                                stop_clone.clone(),
                            );
                            crate::attention::maybe_auto_advance_within_app_after_submit(
                                st.clone(),
                                current_win.clone(),
                                Some(submitted_card_id),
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
                            timed_submit_meta,
                        );
                        crate::attention::maybe_auto_advance_within_app_after_submit(
                            st.clone(),
                            current_win.clone(),
                            Some(submitted_card_id),
                        );
                        episode_start_sample = sample_count;
                        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                        continue;
                    }
                } else if auto_fsm.external_countdown.is_none()
                    && submit_res.policy == dictation_core::DictationSubmitPolicy::AutoSubmit
                    && !auto_fsm.suppressed_until_speech
                    && auto_fsm.pending_external_keyword.is_none()
                    && !recent_is_speech
                    && !has_user_interacted_since(last_injected_at)
                {
                    let candidate = engine.typed_text.trim().to_string();
                    let has_unevaluated_update = !candidate.is_empty()
                        && (candidate != auto_fsm.external_last_eval_text
                            || auto_fsm.external_last_eval_samples
                                < auto_fsm
                                    .external_last_speech_samples
                                    .max(auto_fsm.external_last_transcribed_samples));
                    let speech_silence_ms = auto_fsm
                        .external_last_speech_at
                        .map(|t| t.elapsed().as_millis() as u64)
                        .unwrap_or(u64::MAX);
                    let word_type_silence_ms = last_word_injected_at
                        .map(|t| t.elapsed().as_millis() as u64)
                        .unwrap_or(u64::MAX);
                    let inject_settle_ok = last_injected_at
                        .map(|t| t.elapsed().as_millis() >= 120)
                        .unwrap_or(true);
                    let silence_ms = speech_silence_ms.min(word_type_silence_ms);
                    let due_hold_retry = auto_fsm
                        .external_hold_retry_at_ms
                        .is_some_and(|target_ms| silence_ms >= target_ms)
                        && !candidate.is_empty();
                    let pause_polish_pending = cur_stt_cfg.dictation_auto_submit_mode
                        != shared_types::DictationAutoSubmitMode::SwitchOnly
                        && is_primary_whisper_model_cached(&cur_stt_cfg)
                        && engine.has_pending_pause_polish(sample_count);
                    if pending_turn_eval
                        .as_ref()
                        .is_some_and(|p| !p.is_ask && p.handle.is_finished())
                    {
                        if let Some(pending) = pending_turn_eval.take() {
                            if let Ok(raw_eval) = pending.handle.await {
                                if pending.candidate == candidate {
                                    let effective_silence_ms = pending
                                        .started_silence_ms
                                        .saturating_add(pending.started_at.elapsed().as_millis() as u64);
                                    let eval = dictation_core::apply_sustained_silence_override(
                                        raw_eval,
                                        effective_silence_ms,
                                    );
                                    let cadence_bias_ms = st.user_profile.countdown_bias_ms();
                                    let remaining_ms_opt =
                                        dictation_core::external_dictation_remaining_ms_with_bias(
                                            eval.decision,
                                            eval.combined_score,
                                            effective_silence_ms,
                                            cadence_bias_ms,
                                        );
                                    trace_clone.lock().record_turn_eval(
                                        &pending.candidate,
                                        &eval,
                                        effective_silence_ms,
                                        pending.due_hold_retry,
                                        remaining_ms_opt,
                                    );
                                    tracing::info!(
                                        target = %current_display,
                                        candidate_len = pending.candidate.len(),
                                        decision = ?eval.decision,
                                        combined = format!("{:.2}", eval.combined_score),
                                        syntactic = format!("{:.2}", eval.syntactic_score),
                                        acoustic_eou = ?eval.acoustic_eou,
                                        suppressed = ?eval.suppressed_reason,
                                        silence_ms = effective_silence_ms,
                                        remaining_ms = ?remaining_ms_opt,
                                        due_hold_retry = pending.due_hold_retry,
                                        "external dictation Smart Turn evaluated"
                                    );
                                    if let Some(remaining_ms) = remaining_ms_opt {
                                        let used_smart_turn = eval.acoustic_eou.is_some();
                                        if current_orca_pane.is_none()
                                            && adapters::orca::is_orca_app(&current_win)
                                        {
                                            current_orca_pane = current_win
                                                .context_key
                                                .as_deref()
                                                .and_then(
                                                    adapters::orca::parse_orca_pane_from_context_key,
                                                )
                                                .or_else(adapters::current_cached_orca_pane_target);
                                        }
                                        let mut countdown_typed = pending.candidate;
                                        if !has_user_interacted_since(last_injected_at) {
                                            if let Some((bs, suffix, updated_typed)) =
                                                dictation_core::plan_streaming_terminal_punct_flush_for_style(
                                                    &engine.typed_text,
                                                    &engine.last_transcript,
                                                    text_pipeline.style(),
                                                )
                                            {
                                                let pid = current_pid;
                                                let sfx = suffix.clone();
                                                let typed_ok = tokio::task::spawn_blocking(move || {
                                                    replace_tail_in_focused_app(pid, bs, &sfx)
                                                })
                                                .await
                                                .unwrap_or(false);
                                                if typed_ok {
                                                    last_injected_at =
                                                        Some(std::time::Instant::now());
                                                    engine.typed_text = updated_typed.clone();
                                                    *typed_clone.lock() = updated_typed.clone();
                                                    *engine_snapshot_clone.lock() = engine.clone();
                                                    auto_fsm.external_last_eval_text =
                                                        updated_typed.clone();
                                                    countdown_typed = updated_typed.clone();
                                                    let updated_card = {
                                                        let mut guard = st.cards.write();
                                                        if let Some(c) = guard
                                                            .iter_mut()
                                                            .find(|c| c.id == current_card_id)
                                                        {
                                                            c.markdown = updated_typed;
                                                            c.updated_at = Utc::now();
                                                            Some(c.clone())
                                                        } else {
                                                            None
                                                        }
                                                    };
                                                    if let Some(c) = updated_card {
                                                        let _ = st.events_tx.send(
                                                            HudEvent::CardUpserted(Box::new(c)),
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                        set_dictation_card_countdown_metadata(
                                            &st,
                                            &current_card_id,
                                            &current_display,
                                            pending.can_accel,
                                            false,
                                            Some((remaining_ms, eval.combined_score, used_smart_turn)),
                                        );
                                        auto_fsm.external_countdown =
                                            Some(DictationAutoSubmitCountdown {
                                                started_at: std::time::Instant::now(),
                                                total_ms: remaining_ms,
                                                armed_only: false,
                                                typed_text: countdown_typed,
                                                score: eval.combined_score,
                                                used_smart_turn,
                                                submit_key: pending.submit_key,
                                                can_accelerate_on_switch: pending.can_accel,
                                                target: ExternalSubmitTarget {
                                                    target_pid: current_pid,
                                                    target_display: current_display.clone(),
                                                    orca_pane: current_orca_pane.clone(),
                                                },
                                            });
                                    } else {
                                        auto_fsm.external_hold_retry_at_ms =
                                            dictation_core::next_hold_retry_silence_ms(
                                                &eval,
                                                effective_silence_ms,
                                            );
                                    }
                                }
                            }
                        }
                    } else if pending_turn_eval.is_none()
                        && !pause_polish_pending
                        && inject_settle_ok
                        && ((has_unevaluated_update && (400..u64::MAX).contains(&silence_ms))
                            || due_hold_retry)
                    {
                        auto_fsm.external_last_eval_samples = auto_fsm
                            .external_last_speech_samples
                            .max(auto_fsm.external_last_transcribed_samples)
                            .max(sample_count);
                        auto_fsm.external_last_eval_text = candidate.clone();
                        auto_fsm.external_hold_retry_at_ms = None;
                        let accidental_guard = dictation_core::auto_submit_accidental_guard_reason(
                            &candidate,
                            auto_armed,
                            auto_fsm.last_avg_token_prob,
                        );
                        if let Some(guard_reason) = accidental_guard {
                            tracing::info!(
                                target = %current_display,
                                candidate_len = candidate.len(),
                                auto_armed,
                                avg_token_prob = ?auto_fsm.last_avg_token_prob,
                                reason = guard_reason,
                                "external dictation auto-submit suppressed by accidental-utterance guard"
                            );
                        } else {
                            let can_accel = cur_stt_cfg.auto_submit_accelerate_on_switch
                                && submit_res.can_accelerate_on_switch;
                            if cur_stt_cfg.dictation_auto_submit_mode
                                == shared_types::DictationAutoSubmitMode::SwitchOnly
                            {
                                if can_accel {
                                    if current_orca_pane.is_none()
                                        && adapters::orca::is_orca_app(&current_win)
                                    {
                                        current_orca_pane = current_win
                                            .context_key
                                            .as_deref()
                                            .and_then(
                                                adapters::orca::parse_orca_pane_from_context_key,
                                            )
                                            .or_else(adapters::current_cached_orca_pane_target);
                                    }
                                    let mut armed_typed = candidate;
                                    if !has_user_interacted_since(last_injected_at) {
                                        if let Some((bs, suffix, updated_typed)) =
                                            dictation_core::plan_streaming_terminal_punct_flush_for_style(
                                                &engine.typed_text,
                                                &engine.last_transcript,
                                                text_pipeline.style(),
                                            )
                                        {
                                            let pid = current_pid;
                                            let sfx = suffix.clone();
                                            let typed_ok = tokio::task::spawn_blocking(move || {
                                                replace_tail_in_focused_app(pid, bs, &sfx)
                                            })
                                            .await
                                            .unwrap_or(false);
                                            if typed_ok {
                                                last_injected_at =
                                                    Some(std::time::Instant::now());
                                                engine.typed_text = updated_typed.clone();
                                                *typed_clone.lock() = updated_typed.clone();
                                                *engine_snapshot_clone.lock() = engine.clone();
                                                auto_fsm.external_last_eval_text =
                                                    updated_typed.clone();
                                                armed_typed = updated_typed.clone();
                                                let updated_card = {
                                                    let mut guard = st.cards.write();
                                                    if let Some(c) = guard
                                                        .iter_mut()
                                                        .find(|c| c.id == current_card_id)
                                                    {
                                                        c.markdown = updated_typed;
                                                        c.updated_at = Utc::now();
                                                        Some(c.clone())
                                                    } else {
                                                        None
                                                    }
                                                };
                                                if let Some(c) = updated_card {
                                                    let _ = st.events_tx.send(
                                                        HudEvent::CardUpserted(Box::new(c)),
                                                    );
                                                }
                                            }
                                        }
                                    }
                                    set_dictation_card_countdown_metadata(
                                        &st,
                                        &current_card_id,
                                        &current_display,
                                        true,
                                        true,
                                        Some((0, 1.0, false)),
                                    );
                                    auto_fsm.external_countdown =
                                        Some(DictationAutoSubmitCountdown {
                                            started_at: std::time::Instant::now(),
                                            total_ms: 0,
                                            armed_only: true,
                                            typed_text: armed_typed,
                                            score: 1.0,
                                            used_smart_turn: false,
                                            submit_key: submit_res.submit_key,
                                            can_accelerate_on_switch: true,
                                            target: ExternalSubmitTarget {
                                                target_pid: current_pid,
                                                target_display: current_display.clone(),
                                                orca_pane: current_orca_pane.clone(),
                                            },
                                        });
                                }
                            } else {
                                let tail_8s = dictation_core::slice_smart_turn_audio_window(
                                    &pcm_slice,
                                    base_sample,
                                    auto_fsm.external_last_speech_samples,
                                );
                                let speech_secs = auto_fsm
                                    .external_first_speech_samples
                                    .map(|s| sample_count.saturating_sub(s) as f32 / 16_000.0)
                                    .unwrap_or(1.0);
                                let st_turn = st.clone();
                                let cand_for_task =
                                    dictation_core::transcript_with_streaming_terminal_punct(
                                        &candidate,
                                        &engine.last_transcript,
                                    );
                                let injected_at_for_turn = last_injected_at;
                                let handle = tokio::spawn(async move {
                                    evaluate_ask_auto_send_turn(
                                        &st_turn,
                                        tail_8s,
                                        cand_for_task,
                                        current_pid,
                                        false,
                                        speech_secs,
                                        injected_at_for_turn,
                                    )
                                    .await
                                });
                                pending_turn_eval = Some(PendingTurnEval {
                                    is_ask: false,
                                    candidate,
                                    started_silence_ms: silence_ms,
                                    started_at: std::time::Instant::now(),
                                    due_hold_retry,
                                    can_accel,
                                    submit_key: submit_res.submit_key,
                                    handle,
                                });
                            }
                        }
                    }
                }
                // Pause-after-wake pivot: if the user said just the wake word ("Bugle") while
                // focused in a text box and paused (>= 380 ms of quiet), hot-pivot the active
                // recording straight into Ask HUD with 0 keystrokes ever typed into the text box.
                if let Some((wake_phrase, held_at)) = pending_standalone_wake_word.clone() {
                    if !engine.typed_text.trim().is_empty() {
                        pending_standalone_wake_word = None;
                    } else if !recent_is_speech
                        && held_at.elapsed() >= std::time::Duration::from_millis(380)
                    {
                        hot_pivot_live_dictation_to_wake_word_ask(
                            &st,
                            &stop_clone,
                            &current_card_id,
                            &mut disarm_ask_hotkey,
                            Some(current_win.clone()),
                            wake_phrase,
                            None,
                            false,
                        );
                        break;
                    }
                }
                if auto_armed
                    && auto_fsm.is_external_idle_for_standby()
                    && pending_turn_eval.is_none()
                    && auto_fsm.external_hold_retry_at_ms.is_none()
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
                            let idle_pcm = Some(
                                snapshot_episode_repro_pcm(
                                    &st.audio,
                                    base_sample,
                                    &pcm_slice,
                                    episode_start_sample,
                                    engine.window_start_sample,
                                    sample_count,
                                )
                                .await,
                            );
                            let idle_audio_secs = idle_pcm
                                .as_ref()
                                .map(|p| p.len() as f32 / 16_000.0)
                                .filter(|&s| s > 0.0)
                                .unwrap_or_else(|| {
                                    sample_count.saturating_sub(episode_start_sample) as f32
                                        / 16_000.0
                                });
                            let ambient_discard =
                                dictation_core::ambient_idle_standby_discard_reason(
                                    &typed,
                                    idle_audio_secs,
                                    auto_fsm.last_avg_token_prob,
                                );
                            let mut cleared_from_app = false;
                            if let Some(discard_reason) = ambient_discard {
                                let safe_to_clear = current_dictates_to_app
                                    && window_matches_live_context(
                                        st.focused_window.read().as_ref(),
                                        current_context_key.as_deref(),
                                        current_pid,
                                    )
                                    && !has_user_interacted_since(last_injected_at)
                                    && !user_touched_clone.load(Ordering::Relaxed);
                                if safe_to_clear {
                                    let backspaces = engine.typed_text.chars().count();
                                    let pid_for_clear = current_pid;
                                    cleared_from_app = tokio::task::spawn_blocking(move || {
                                        replace_tail_in_focused_app(pid_for_clear, backspaces, "")
                                    })
                                    .await
                                    .unwrap_or(false);
                                }
                                tracing::info!(
                                    reason = discard_reason,
                                    audio_secs = format!("{idle_audio_secs:.1}"),
                                    avg_token_prob = ?auto_fsm.last_avg_token_prob,
                                    cleared_from_app,
                                    text = %typed,
                                    "always-on idle standby classified capture as accidental ambient speech"
                                );
                            }
                            {
                                let mut guard = st.cards.write();
                                if let Some(c) = guard.iter_mut().find(|c| c.id == current_card_id)
                                {
                                    c.subtitle = Some(if ambient_discard.is_some() {
                                        if cleared_from_app {
                                            format!(
                                                "Ignored background speech (cleared from {current_display})"
                                            )
                                        } else {
                                            "Ignored background speech".to_string()
                                        }
                                    } else {
                                        format!("Dictated into {current_display}")
                                    });
                                }
                            }
                            st.finish_card_if_streaming(
                                &current_card_id,
                                HudCardStatus::Done,
                                Some(typed.clone()),
                            );
                            let source_label = if ambient_discard.is_some() {
                                "always_on_ambient_discarded"
                            } else {
                                "always_on_idle_standby"
                            };
                            cache_recent_dictation_repro(
                                &st,
                                &current_card_id,
                                &trace_clone,
                                &engine,
                                &typed,
                                idle_pcm.as_deref(),
                                source_label,
                            );
                            let wants_idle_pcm = cur_stt_cfg.data_collection.mode
                                == VoiceDataCollectionMode::LocalOnly
                                || effective_dev_recorder_enabled(&st.settings.read().dev_recorder);
                            let dev_idle_pcm = if wants_idle_pcm { idle_pcm } else { None };
                            let idle_anomalies = ambient_discard
                                .map(|r| vec![r.to_string()])
                                .unwrap_or_default();
                            spawn_dev_utterance_recording(
                                st.clone(),
                                source_label,
                                current_display.clone(),
                                None,
                                typed.clone(),
                                Some(typed.clone()),
                                typed.clone(),
                                cur_stt_cfg.model.clone(),
                                cur_stt_cfg.vad_threshold,
                                Vec::new(),
                                idle_anomalies,
                                dev_idle_pcm.clone(),
                            );
                            if ambient_discard.is_none() {
                                spawn_live_dictation_voice_dataset_recording(
                                    st.clone(),
                                    current_card_id.clone(),
                                    typed,
                                    engine.window_start_sample,
                                    sample_count,
                                    initial_prompt_clone.lock().clone(),
                                    dev_idle_pcm,
                                    engine.last_avg_token_prob,
                                    engine.last_min_token_prob,
                                );
                            }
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

            let mut post_pass_hud_preview: Option<String> = None;
            let mut post_pass_was_pause_polish = false;
            // Pre-compute tail RMS for post-pass keyword / voice-flag quiet-tail checks in O(400ms)
            // BEFORE potentially moving `pcm_slice` zero-copy into Whisper inference.
            let mut post_pass_tail_4000_rms: Option<f32> = None;
            let mut post_pass_tail_6400_rms: Option<f32> = None;
            let window_start_before_slice = engine.window_start_sample;
            let slice_t0 = std::time::Instant::now();
            // Run `slice_window_bounds_from` (which may invoke incremental CPU Silero VAD) on a
            // blocking worker via zero-copy move so Tokio async threads stay responsive AND we
            // avoid cloning the full 4-16s audio window before Whisper inference.
            let (sliced_engine, mut pcm_slice, window_bounds) =
                tokio::task::spawn_blocking(move || {
                    let bounds = engine.slice_window_bounds_from(base_sample, &pcm_slice);
                    (engine, pcm_slice, bounds)
                })
                .await
                .expect("slice_window_from worker panicked");
            engine = sliced_engine;
            tick_timings.slice_vad_ms += slice_t0.elapsed().as_secs_f64() * 1000.0;
            let window_rolled_this_tick = engine.window_start_sample != window_start_before_slice;
            if window_bounds.is_none() {
                // Idle silence parked streaming: clear active-speech gap timer so natural pauses
                // between sentences never false-trigger an inter-pass latency alert.
                last_active_pass_finished_at = None;
                // Idle-pause primary-model polish (dual-model always-on dictation):
                // Once streaming has parked asleep after >=800ms of silence, run a single
                // primary-model (`large-v3-turbo`, greedy beam=1 + context prompt) polish pass
                // ONLY if the primary model is already resident in memory (never cold-loading
                // an ~800 MB model mid-sentence), and abort it within ~30ms if the user resumes
                // speaking, switches focus (Switch-to-Submit), or types/clicks.
                // Never run a blocking primary-model polish pass while a timed Smart Turn
                // countdown ring is already ticking (would stall the loop past `0.0`).
                let timed_countdown_active = auto_fsm.ask_countdown.is_some()
                    || auto_fsm
                        .external_countdown
                        .as_ref()
                        .is_some_and(|cd| !cd.armed_only);
                let polish_candidate = if timed_countdown_active {
                    None
                } else {
                    engine.plan_pause_polish_from(base_sample, &pcm_slice)
                };
                if let Some(polish_slice) = polish_candidate {
                    let primary_cached = is_primary_whisper_model_cached(&stt_cfg);
                    if !primary_cached {
                        tracing::debug!(
                            model = %stt_cfg.model,
                            "skipping mid-utterance pause-polish because primary Whisper model is not cached; scheduling background re-warm"
                        );
                        spawn_primary_whisper_rewarm_if_needed(&stt_cfg);
                    }
                    if primary_cached && !has_user_interacted_since(last_injected_at) {
                        let polish_pcm = polish_slice.to_vec();
                        let active_prompt = initial_prompt_clone.lock().clone();
                        let polish_abort = Arc::new(AtomicBool::new(false));
                        let watch_abort = polish_abort.clone();
                        let watch_stop = stop_clone.clone();
                        let watch_split = split_episode_clone.clone();
                        let watch_send_ask = send_ask_requested_clone.clone();
                        let watch_st = st.clone();
                        let watch_ctx_key = current_context_key.clone();
                        let watch_pid = current_pid;
                        let watch_injected_at = last_injected_at;
                        let watch_speech_probe = Arc::new(engine.clone());
                        let watch_clean_up_to = Arc::new(std::sync::atomic::AtomicUsize::new(sample_count));
                        let watch_clean_for_task = watch_clean_up_to.clone();
                        let watch_probe_for_task = watch_speech_probe.clone();
                        let polish_watch_handle = tokio::spawn(async move {
                            loop {
                                tokio::time::sleep(std::time::Duration::from_millis(30)).await;
                                if watch_stop.load(Ordering::Relaxed)
                                    || watch_split.load(Ordering::SeqCst)
                                    || watch_send_ask.load(Ordering::SeqCst)
                                    || watch_st.hud_focused.load(Ordering::Relaxed)
                                {
                                    watch_abort.store(true, Ordering::Relaxed);
                                    break;
                                }
                                let ctx_still_ok = window_matches_live_context(
                                    watch_st.focused_window.read().as_ref(),
                                    watch_ctx_key.as_deref(),
                                    watch_pid,
                                );
                                if !ctx_still_ok || has_user_interacted_since(watch_injected_at) {
                                    watch_abort.store(true, Ordering::Relaxed);
                                    break;
                                }
                                let audio_chk = watch_st.audio.clone();
                                let probe = watch_probe_for_task.clone();
                                let clean_watermark = watch_clean_for_task.clone();
                                let prev_clean = clean_watermark.load(Ordering::Relaxed);
                                let scan_from = prev_clean.saturating_sub(4_096).max(sample_count);
                                let resumed = tokio::task::spawn_blocking(move || {
                                    match audio_chk.snapshot_pcm_16khz_window_if_ready(
                                        scan_from,
                                        480,
                                        prev_clean,
                                        480,
                                        usize::MAX,
                                    ) {
                                        Ok((polled_len, Some(buf))) => {
                                            if probe.has_speech_in_slice(&buf) {
                                                true
                                            } else {
                                                clean_watermark.store(polled_len, Ordering::Relaxed);
                                                false
                                            }
                                        }
                                        _ => false,
                                    }
                                })
                                .await
                                .unwrap_or(false);
                                if resumed {
                                    watch_abort.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        });

                        let polish_started_at = std::time::Instant::now();
                        let polish_res = run_dictation_whisper_pass(
                            &st,
                            &stt_cfg,
                            polish_pcm,
                            active_prompt.as_deref(),
                            DictationWhisperPassKind::PausePolish,
                            Some(polish_abort.clone()),
                        )
                        .await;
                        polish_watch_handle.abort();

                        if stop_clone.load(Ordering::Relaxed) {
                            *engine_snapshot_clone.lock() = engine.clone();
                            break;
                        }
                        if st.hud_focused.load(Ordering::Relaxed) {
                            hud_was_focused = true;
                            last_active_pass_finished_at = None;
                            *engine_snapshot_clone.lock() = engine.clone();
                            continue;
                        }
                        if polish_abort.load(Ordering::Relaxed) {
                            let polish_total_ms = polish_started_at.elapsed().as_secs_f64() * 1000.0;
                            let (m_id, inf_ms, timings) = match &polish_res {
                                Ok(r) => (r.model_id.as_str(), r.inference_ms, r.timings),
                                Err(_) => (
                                    stt_cfg.model.as_str(),
                                    polish_total_ms,
                                    perception::WhisperStageTimings::default(),
                                ),
                            };
                            let aborted_plan = dictation_core::LivePassPlan {
                                merged_transcript: String::new(),
                                desired: None,
                                delta: None,
                                strategy: None,
                            };
                            let slow_ev = trace_clone.lock().record_pass_with_stages(
                                sample_count,
                                engine.window_start_sample,
                                m_id,
                                inf_ms,
                                "",
                                &aborted_plan,
                                false,
                                engine.typed_text.chars().count(),
                                Some(build_pass_stage_timings(
                                    "polish_aborted",
                                    0.0,
                                    tick_timings,
                                    timings,
                                    0.0,
                                    polish_total_ms,
                                )),
                            );
                            spawn_log_slow_dictation_pass(slow_ev);
                            tracing::debug!(
                                "aborted mid-utterance pause-polish to stay responsive to speech/focus/input"
                            );
                            *engine_snapshot_clone.lock() = engine.clone();
                            continue;
                        }

                        // Verify neither focus, physical keyboard/mouse input, nor resumed speech
                        // invalidated the cursor during the ~400ms primary-model polish pass.
                        let context_still_matches = window_matches_live_context(
                            st.focused_window.read().as_ref(),
                            current_context_key.as_deref(),
                            current_pid,
                        );
                        let user_touched_input = has_user_interacted_since(last_injected_at);
                        let post_polish_t0 = std::time::Instant::now();
                        let resumed_speech = if context_still_matches && !user_touched_input {
                            let audio_chk = st.audio.clone();
                            let probe = watch_speech_probe.clone();
                            let verified_clean = watch_clean_up_to.load(Ordering::Relaxed);
                            let tail_start = verified_clean.saturating_sub(4_096).max(sample_count);
                            tokio::task::spawn_blocking(move || {
                                audio_chk
                                    .snapshot_pcm_16khz_window_if_ready(
                                        tail_start,
                                        320,
                                        verified_clean,
                                        320,
                                        usize::MAX,
                                    )
                                    .ok()
                                    .and_then(|(_, buf)| buf)
                                    .as_deref()
                                    .is_some_and(|t| probe.has_speech_in_slice(t))
                            })
                            .await
                            .unwrap_or(false)
                        } else {
                            false
                        };
                        tick_timings.post_polish_check_ms =
                            post_polish_t0.elapsed().as_secs_f64() * 1000.0;
                        if !resumed_speech {
                            // Advance the recent-speech scan cursor past audio already verified
                            // speech-free during pause-polish so the next tick only scans fresh PCM.
                            last_sample_count =
                                last_sample_count.max(watch_clean_up_to.load(Ordering::Relaxed));
                        }

                        if context_still_matches && !user_touched_input && !resumed_speech {
                            if let Ok(res) = polish_res {
                                *infer_ms_clone.lock() = Some(res.inference_ms);
                                *model_id_clone.lock() = Some(res.model_id.clone());
                                let polished_cleaned = text_pipeline.apply(&res.text);
                                // Suppress speaker-to-mic acoustic bleed (e.g. YouTube/meeting
                                // playback picked up by the mic while system audio is active)
                                // before injecting any words into an empty dictation utterance.
                                let polish_is_sys_echo = engine.typed_text.trim().is_empty()
                                    && st.is_any_system_audio_session_active()
                                    && {
                                        let now_ms =
                                            st.app_boot_instant.elapsed().as_millis() as u64;
                                        let sys_active = st.sys_audio.current_level() >= 0.012;
                                        st.call_echo_dedup.lock().is_mic_echo(
                                            &polished_cleaned,
                                            now_ms,
                                            sys_active,
                                        )
                                    };
                                // Retroactive wake-word hot-pivot on Pause-Polish:
                                // Fast streaming models (small.en/tiny.en) often mishear a rare
                                // wake word like "Bugle" as "Google"/"View" on Pass 1 before
                                // `large-v3-turbo` Pause-Polish corrects it to "Bugle ...".
                                // When the utterance is still a short, unrolled, unedited opening,
                                // cleanly backspace the misheard prefix and hand off the polished
                                // prompt straight to Ask HUD.
                                if !polish_is_sys_echo
                                    && can_retroactively_pivot_wake_word(
                                        current_dictates_to_app,
                                        engine.committed_window_prefix.is_empty()
                                            && engine.user_edit_lock_chars == 0,
                                        user_touched_input
                                            || user_touched_clone.load(Ordering::Relaxed),
                                        &engine.typed_text,
                                    )
                                    && !polished_cleaned.trim().is_empty()
                                {
                                    let (wake_enabled, wake_spec) = {
                                        let s = st.settings.read();
                                        (s.stt.wake_word_enabled, s.stt.wake_word.clone())
                                    };
                                    if wake_enabled && !wake_spec.trim().is_empty() {
                                        if let Some(wake_match) =
                                            dictation_core::match_leading_wake_word(
                                                &polished_cleaned,
                                                &wake_spec,
                                                true,
                                            )
                                        {
                                            let bs_chars = engine.typed_text.chars().count();
                                            if bs_chars > 0 {
                                                let pid_for_bs = current_pid;
                                                let _ = tokio::task::spawn_blocking(move || {
                                                    replace_tail_in_focused_app(
                                                        pid_for_bs,
                                                        bs_chars,
                                                        "",
                                                    )
                                                })
                                                .await;
                                            }
                                            tracing::info!(
                                                wake_phrase = %wake_match.matched_phrase,
                                                prompt = %wake_match.stripped_prompt,
                                                backspaced_chars = bs_chars,
                                                app = %current_display,
                                                "pause-polish corrected wake word — retroactively hot-pivoting live dictation to Ask HUD"
                                            );
                                            let seeded = (!wake_match.stripped_prompt.is_empty())
                                                .then_some(wake_match.stripped_prompt);
                                            hot_pivot_live_dictation_to_wake_word_ask(
                                                &st,
                                                &stop_clone,
                                                &current_card_id,
                                                &mut disarm_ask_hotkey,
                                                Some(current_win.clone()),
                                                wake_match.matched_phrase,
                                                seeded,
                                                true,
                                            );
                                            break;
                                        }
                                    }
                                }
                                if polish_is_sys_echo {
                                    tracing::debug!(
                                        text = %polished_cleaned,
                                        "suppressed system-audio speaker bleed in live dictation pause-polish"
                                    );
                                } else if let Some(plan) =
                                    engine.plan_pause_polish_diff(&polished_cleaned)
                                {
                                    let inject_t0 = std::time::Instant::now();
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
                                            user_touched_clone.store(false, Ordering::Relaxed);
                                        }
                                        ok
                                    } else {
                                        false
                                    };
                                    let inject_ms = if current_dictates_to_app && plan.delta.is_some()
                                    {
                                        inject_t0.elapsed().as_secs_f64() * 1000.0
                                    } else {
                                        0.0
                                    };
                                    let hud_preview = engine.commit_pause_polish(&plan, typed_ok);
                                    let polish_total_ms =
                                        polish_started_at.elapsed().as_secs_f64() * 1000.0;
                                    let polish_stages = build_pass_stage_timings(
                                        "pause_polish",
                                        0.0,
                                        tick_timings,
                                        res.timings,
                                        inject_ms,
                                        polish_total_ms,
                                    );
                                    if res.avg_token_prob.is_some()
                                        && !polished_cleaned.trim().is_empty()
                                    {
                                        auto_fsm.last_avg_token_prob = res.avg_token_prob;
                                        engine.last_avg_token_prob = res.avg_token_prob;
                                        engine.last_min_token_prob = res.min_token_prob;
                                    }
                                    *typed_clone.lock() = engine.typed_text.clone();
                                    *engine_snapshot_clone.lock() = engine.clone();
                                    if current_dictates_to_app {
                                        auto_fsm.external_last_transcribed_samples = auto_fsm
                                            .external_last_transcribed_samples
                                            .max(sample_count);
                                        if !engine.typed_text.trim().is_empty() {
                                            if auto_fsm.external_first_speech_samples.is_none() {
                                                auto_fsm.external_first_speech_samples =
                                                    Some(engine.window_start_sample);
                                            }
                                            if auto_fsm.external_last_speech_at.is_none() {
                                                auto_fsm.external_last_speech_at =
                                                    Some(std::time::Instant::now());
                                            }
                                            if plan.delta.is_some() {
                                                auto_fsm.external_hold_retry_at_ms = None;
                                            }
                                        }
                                    } else {
                                        auto_fsm.ask_last_transcribed_samples =
                                            auto_fsm.ask_last_transcribed_samples.max(sample_count);
                                        if !engine.typed_text.trim().is_empty() {
                                            if auto_fsm.ask_first_speech_samples.is_none() {
                                                auto_fsm.ask_first_speech_samples =
                                                    Some(engine.window_start_sample);
                                            }
                                            if auto_fsm.ask_last_speech_at.is_none() {
                                                auto_fsm.ask_last_speech_at =
                                                    Some(std::time::Instant::now());
                                            }
                                            if plan.delta.is_some() {
                                                auto_fsm.ask_hold_retry_at_ms = None;
                                            }
                                        }
                                    }
                                    let (live_anomalies, slow_ev) = {
                                        let mut trace = trace_clone.lock();
                                        let slow_ev = trace.record_pass_with_stages(
                                            sample_count,
                                            engine.window_start_sample,
                                            &res.model_id,
                                            res.inference_ms,
                                            &res.text,
                                            &plan,
                                            typed_ok,
                                            engine.typed_text.chars().count(),
                                            Some(polish_stages),
                                        );
                                        (trace.live_anomalies(&engine), slow_ev)
                                    };
                                    spawn_log_slow_dictation_pass(slow_ev);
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
                                        let _ =
                                            st.events_tx.send(HudEvent::CardUpserted(Box::new(c)));
                                    }
                                    post_pass_hud_preview = Some(hud_preview);
                                    post_pass_was_pause_polish = true;
                                } else {
                                    let polish_total_ms =
                                        polish_started_at.elapsed().as_secs_f64() * 1000.0;
                                    let rejected_plan = dictation_core::LivePassPlan {
                                        merged_transcript: polished_cleaned.clone(),
                                        desired: None,
                                        delta: None,
                                        strategy: None,
                                    };
                                    let slow_ev = trace_clone.lock().record_pass_with_stages(
                                        sample_count,
                                        engine.window_start_sample,
                                        &res.model_id,
                                        res.inference_ms,
                                        &res.text,
                                        &rejected_plan,
                                        false,
                                        engine.typed_text.chars().count(),
                                        Some(build_pass_stage_timings(
                                            "pause_polish_rejected",
                                            0.0,
                                            tick_timings,
                                            res.timings,
                                            0.0,
                                            polish_total_ms,
                                        )),
                                    );
                                    spawn_log_slow_dictation_pass(slow_ev);
                                }
                            } else if let Err(err) = polish_res {
                                tracing::warn!(%err, "live dictation pause-polish Whisper pass failed");
                            }
                        } else {
                            if let Ok(res) = polish_res {
                                let polish_total_ms =
                                    polish_started_at.elapsed().as_secs_f64() * 1000.0;
                                let slow_ev = trace_clone.lock().record_uncommitted_slow_pass(
                                    sample_count,
                                    engine.window_start_sample,
                                    &res.model_id,
                                    res.inference_ms,
                                    &res.text,
                                    engine.typed_text.chars().count(),
                                    build_pass_stage_timings(
                                        "pause_polish",
                                        0.0,
                                        tick_timings,
                                        res.timings,
                                        0.0,
                                        polish_total_ms,
                                    ),
                                    "polish_discarded_activity",
                                );
                                spawn_log_slow_dictation_pass(slow_ev);
                            }
                            tracing::debug!(
                                context_still_matches,
                                user_touched_input,
                                resumed_speech,
                                "skipped pause-polish OS edit due to concurrent user activity"
                            );
                        }
                    }
                }
                if post_pass_hud_preview.is_none() {
                    let sig = (
                        engine.window_start_sample,
                        engine.last_speech_sample,
                        engine.last_transcribed_samples,
                        engine.typed_text.len(),
                        engine.committed_window_prefix.len(),
                    );
                    if sig != last_engine_snapshot_sig {
                        *engine_snapshot_clone.lock() = engine.clone();
                        last_engine_snapshot_sig = sig;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                    continue;
                }
            }
            if let Some((win_start, win_end)) = window_bounds {
                // Pace back-to-back streaming Whisper passes adaptively while already mid-utterance
                // so fast passes or zero-diff bursts never saturate Metal GPU or starve WindowServer
                // keystroke delivery. Speech onset and rollovers always fire with 0ms added delay.
                if window_rolled_this_tick {
                    consecutive_no_change_passes = 0;
                }
                if should_pace_live_streaming_pass(
                    window_rolled_this_tick,
                    engine.window_start_sample,
                    engine.last_transcribed_samples,
                    sample_count,
                    consecutive_no_change_passes,
                ) {
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                    continue;
                }
                if pcm_slice.len() >= 4_000 {
                    post_pass_tail_4000_rms = Some(dictation_core::compute_rms(
                        &pcm_slice[pcm_slice.len() - 4_000..],
                    ));
                }
                if pcm_slice.len() >= 6_400 {
                    post_pass_tail_6400_rms = Some(dictation_core::compute_rms(
                        &pcm_slice[pcm_slice.len() - 6_400..],
                    ));
                }
                // Move `pcm_slice` zero-copy into Whisper by trimming in place; leave an empty
                // sentinel behind so rare post-pass repro snapshots fall back cleanly to `st.audio`.
                let pcm_window =
                    trim_pcm_vec_in_place(std::mem::take(&mut pcm_slice), win_start, win_end);

                let active_gap_ms = last_active_pass_finished_at
                    .map(|t| tick_started_at.saturating_duration_since(t).as_secs_f64() * 1000.0)
                    .unwrap_or(0.0);

                // Own-Voice Print (Voice Lock) ANE gate (~1.7ms, cached once per utterance):
                // Rejects YouTube/TV/roommate voices BEFORE touching Whisper Metal GPU or typing.
                let (vp_enabled, vp_strict_manual, vp_threshold) = {
                    let s = st.settings.read();
                    (
                        s.stt.owner_voice_lock_enabled,
                        s.stt.owner_voice_lock_strict_manual,
                        s.stt.owner_voice_lock_threshold,
                    )
                };
                let enforce_owner_lock = vp_enabled
                    && st.has_active_owner_voiceprint()
                    && (auto_armed
                        || vp_strict_manual
                        || crate::always_on_voice::is_system_audio_recently_speaking(&st));
                if mid_session_voice_lock_episode_start != episode_start_sample {
                    mid_session_voice_lock_episode_start = episode_start_sample;
                    last_mid_session_voice_lock_sample = episode_start_sample;
                    mid_session_voice_lock_rejects = 0;
                    pending_standalone_wake_word = None;
                }
                let has_typed_text = !engine.typed_text.trim().is_empty();
                // If a background meeting became active before an auto-armed session typed anything,
                // return to Always-On standby instead of transcribing remote call speakers into the
                // focused app. Manual `⌥Space` dictation is never interrupted here.
                if auto_armed
                    && !has_typed_text
                    && crate::always_on_voice::is_active_meeting_for_current_focus(&st)
                {
                    tracing::info!(
                        "returning auto-armed live dictation to standby: active meeting detected before first typed word"
                    );
                    st.dismiss_card(&current_card_id);
                    stop_clone.store(true, Ordering::Relaxed);
                    crate::always_on_voice::spawn_return_auto_armed_to_standby(
                        st.clone(),
                        stop_clone.clone(),
                    );
                    break;
                }
                if enforce_owner_lock
                    && !has_typed_text
                    && verified_owner_window_start != Some(engine.window_start_sample)
                    && pcm_window.len() >= dictation_core::OWNER_VERIFY_MIN_SAMPLES
                {
                    let vp_t0 = std::time::Instant::now();
                    let st_vp = st.clone();
                    let sys_audio_active_for_vp =
                        crate::always_on_voice::is_system_audio_recently_speaking(&st);
                    let entry_vp_threshold = effective_entry_voice_lock_threshold(
                        vp_threshold,
                        st.secs_since_owner_verified(),
                        sys_audio_active_for_vp,
                    );
                    let vp_start = pcm_window
                        .len()
                        .saturating_sub(crate::owner_voice::OWNER_VERIFY_MAX_PROBE_SAMPLES);
                    let pcm_vp = pcm_window[vp_start..].to_vec();
                    let verify_opt = tokio::task::spawn_blocking(move || {
                        crate::owner_voice::verify_owner_pcm(&st_vp, &pcm_vp, entry_vp_threshold)
                    })
                    .await
                    .ok()
                    .flatten();
                    tick_timings.voice_lock_ms = vp_t0.elapsed().as_secs_f64() * 1000.0;
                    if let Some(outcome) = verify_opt {
                        if !outcome.is_accepted() {
                            if should_defer_live_voice_lock_reject(
                                pcm_window.len(),
                                sample_count,
                                engine.last_speech_sample,
                                outcome.rival_similarity(),
                            ) {
                                *engine_snapshot_clone.lock() = engine.clone();
                                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                                continue;
                            }
                            pre_whisper_voice_lock_rejects =
                                pre_whisper_voice_lock_rejects.saturating_add(1);
                            let sys_speaking =
                                crate::always_on_voice::is_system_audio_recently_speaking(&st);
                            let trigger_cooldown = should_trigger_room_conversation_cooldown(
                                outcome.similarity(),
                                vp_threshold,
                                outcome.rival_similarity(),
                                sys_speaking,
                                pre_whisper_voice_lock_rejects,
                            );
                            tracing::info!(
                                similarity = format!("{:.3}", outcome.similarity()),
                                rival = ?outcome.rival_similarity(),
                                threshold = format!("{:.2}", entry_vp_threshold),
                                base_threshold = format!("{:.2}", vp_threshold),
                                window_secs = format!("{:.2}", pcm_window.len() as f32 / 16_000.0),
                                rejects = pre_whisper_voice_lock_rejects,
                                auto_armed,
                                sys_speaking,
                                trigger_cooldown,
                                "owner voice lock rejected non-owner utterance before Whisper"
                            );
                            if auto_armed && trigger_cooldown {
                                crate::always_on_voice::trigger_room_conversation_cooldown(&st);
                                st.dismiss_card(&current_card_id);
                                stop_clone.store(true, Ordering::Relaxed);
                                crate::always_on_voice::spawn_return_auto_armed_to_standby(
                                    st.clone(),
                                    stop_clone.clone(),
                                );
                                break;
                            }
                            engine.reset_for_context_switch(sample_count);
                            episode_start_sample = sample_count;
                            *engine_snapshot_clone.lock() = engine.clone();
                            continue;
                        }
                        if outcome.similarity() >= vp_threshold {
                            st.record_owner_verified_now();
                        }
                        verified_owner_window_start = Some(engine.window_start_sample);
                        last_mid_session_voice_lock_sample = sample_count;
                        mid_session_voice_lock_rejects = 0;
                        pre_whisper_voice_lock_rejects = 0;
                    } else if auto_armed || sys_audio_active_for_vp {
                        let sys_speaking =
                            crate::always_on_voice::is_system_audio_recently_speaking(&st);
                        match evaluate_unverified_voice_lock_action(pcm_window.len(), sys_speaking)
                        {
                            UnverifiedVoiceLockAction::WaitForMoreSpeech => {
                                // Wait for Silero to accumulate >= 0.5 s of voiced speech (past
                                // leading pre-roll) so CAM++ verifies before Whisper types.
                                *engine_snapshot_clone.lock() = engine.clone();
                                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                                continue;
                            }
                            UnverifiedVoiceLockAction::RejectSystemAudioBleed => {
                                tracing::info!(
                                    window_secs = format!("{:.2}", pcm_window.len() as f32 / 16_000.0),
                                    auto_armed,
                                    "owner voice lock dropped unverifiable mic audio during active system audio before Whisper"
                                );
                                engine.reset_for_context_switch(sample_count);
                                episode_start_sample = sample_count;
                                *engine_snapshot_clone.lock() = engine.clone();
                                continue;
                            }
                            UnverifiedVoiceLockAction::AllowFallback => {}
                        }
                    }
                } else if should_run_mid_session_voice_lock(
                    enforce_owner_lock,
                    auto_armed,
                    has_typed_text,
                    sample_count,
                    last_mid_session_voice_lock_sample,
                    pcm_window.len(),
                ) {
                    let vp_t0 = std::time::Instant::now();
                    let st_vp = st.clone();
                    let typed_words = engine.typed_text.split_whitespace().count();
                    let mid_vp_threshold =
                        mid_session_voice_lock_threshold(vp_threshold, typed_words);
                    let probe_len = mid_session_voice_lock_probe_len(
                        pcm_window.len(),
                        sample_count,
                        last_mid_session_voice_lock_sample,
                        mid_session_voice_lock_rejects,
                        crate::owner_voice::OWNER_VERIFY_MAX_PROBE_SAMPLES,
                    );
                    let vp_start = pcm_window.len().saturating_sub(probe_len);
                    let pcm_vp = pcm_window[vp_start..].to_vec();
                    let verify_opt = tokio::task::spawn_blocking(move || {
                        crate::owner_voice::verify_owner_pcm_with_min_voiced(
                            &st_vp,
                            &pcm_vp,
                            mid_vp_threshold,
                            MID_SESSION_VOICE_LOCK_MIN_VOICED_SAMPLES,
                        )
                    })
                    .await
                    .ok()
                    .flatten();
                    tick_timings.voice_lock_ms = vp_t0.elapsed().as_secs_f64() * 1000.0;
                    last_mid_session_voice_lock_sample = sample_count;
                    if let Some(outcome) = verify_opt {
                        if outcome.is_accepted() {
                            mid_session_voice_lock_rejects = 0;
                            if outcome.similarity() >= vp_threshold {
                                st.record_owner_verified_now();
                            }
                        } else {
                            mid_session_voice_lock_rejects =
                                mid_session_voice_lock_rejects.saturating_add(1);
                            if should_hard_reject_mid_session_voice_lock(
                                outcome.similarity(),
                                mid_vp_threshold,
                                outcome.rival_similarity(),
                                mid_session_voice_lock_rejects,
                                typed_words,
                            ) {
                                let sys_speaking =
                                    crate::always_on_voice::is_system_audio_recently_speaking(&st);
                                let trigger_cooldown = should_trigger_room_conversation_cooldown(
                                    outcome.similarity(),
                                    vp_threshold,
                                    outcome.rival_similarity(),
                                    sys_speaking,
                                    mid_session_voice_lock_rejects,
                                );
                                tracing::info!(
                                    similarity = format!("{:.3}", outcome.similarity()),
                                    rival = ?outcome.rival_similarity(),
                                    threshold = format!("{:.2}", mid_vp_threshold),
                                    base_threshold = format!("{:.2}", vp_threshold),
                                    rejects = mid_session_voice_lock_rejects,
                                    typed_words,
                                    sys_speaking,
                                    trigger_cooldown,
                                    "mid-session owner voice lock rejected non-owner speech"
                                );
                                let typed_trim = engine.typed_text.trim().to_string();
                                let can_clear_short_opener =
                                    should_auto_clear_short_accidental_prefix_on_voice_lock(
                                        &typed_trim,
                                    ) && current_dictates_to_app
                                        && window_matches_live_context(
                                            st.focused_window.read().as_ref(),
                                            current_context_key.as_deref(),
                                            current_pid,
                                        )
                                        && !has_user_interacted_since(last_injected_at)
                                        && !user_touched_clone.load(Ordering::Relaxed);
                                if can_clear_short_opener {
                                    let backspaces = engine.typed_text.chars().count();
                                    let pid_for_clear = current_pid;
                                    let _ = tokio::task::spawn_blocking(move || {
                                        replace_tail_in_focused_app(pid_for_clear, backspaces, "")
                                    })
                                    .await;
                                    st.dismiss_card(&current_card_id);
                                } else if typed_trim.is_empty() {
                                    st.dismiss_card(&current_card_id);
                                } else {
                                    let pause_pcm = Some(
                                        snapshot_episode_repro_pcm(
                                            &st.audio,
                                            base_sample,
                                            &pcm_slice,
                                            episode_start_sample,
                                            engine.window_start_sample,
                                            sample_count,
                                        )
                                        .await,
                                    );
                                    cache_recent_dictation_repro(
                                        &st,
                                        &current_card_id,
                                        &trace_clone,
                                        &engine,
                                        &typed_trim,
                                        pause_pcm.as_deref(),
                                        "mid_session_voice_lock_pause",
                                    );
                                    {
                                        let mut guard = st.cards.write();
                                        if let Some(c) =
                                            guard.iter_mut().find(|c| c.id == current_card_id)
                                        {
                                            c.subtitle = Some(format!(
                                                "Paused · Room voice detected ({current_display})"
                                            ));
                                        }
                                    }
                                    st.finish_card_if_streaming(
                                        &current_card_id,
                                        HudCardStatus::Done,
                                        Some(typed_trim.clone()),
                                    );
                                    let (model_name, vad_threshold) = {
                                        let s = st.settings.read();
                                        (s.stt.model.clone(), s.stt.vad_threshold)
                                    };
                                    let rival_str = outcome
                                        .rival_similarity()
                                        .map(|r| format!("{r:.3}"))
                                        .unwrap_or_else(|| "none".to_string());
                                    let anomaly = format!(
                                        "mid_session_voice_lock_reject(sim={:.3},rival={},thr={:.2},base_thr={:.2},rejects={},sys={})",
                                        outcome.similarity(),
                                        rival_str,
                                        mid_vp_threshold,
                                        vp_threshold,
                                        mid_session_voice_lock_rejects,
                                        sys_speaking,
                                    );
                                    spawn_dev_utterance_recording_with_meta(
                                        st.clone(),
                                        "live_dictation_voice_lock_pause",
                                        current_display.clone(),
                                        None,
                                        typed_trim.clone(),
                                        Some(typed_trim.clone()),
                                        typed_trim,
                                        model_name,
                                        vad_threshold,
                                        Vec::new(),
                                        vec![anomaly],
                                        pause_pcm,
                                        Some(DevSubmitDecisionMeta {
                                            episode_id: Some(current_card_id.clone()),
                                            submit_trigger: Some("voice_lock_pause".to_string()),
                                            turn_score: None,
                                            used_smart_turn: None,
                                            countdown_ms: None,
                                            infer_ms: *infer_ms_clone.lock(),
                                        }),
                                    );
                                }
                                if trigger_cooldown {
                                    crate::always_on_voice::trigger_room_conversation_cooldown(&st);
                                }
                                stop_clone.store(true, Ordering::Relaxed);
                                crate::always_on_voice::spawn_return_auto_armed_to_standby(
                                    st.clone(),
                                    stop_clone.clone(),
                                );
                                break;
                            }
                            // Single borderline miss: skip this Whisper pass without aborting
                            // the session yet, waiting for the next 2s ANE check to confirm.
                            *engine_snapshot_clone.lock() = engine.clone();
                            continue;
                        }
                    }
                }
                {
                    let mut trace = trace_clone.lock();
                    if trace.has_new_rollover(&engine) && !is_dictation_privacy_paused(&st) {
                        trace.flush_to_disk("rollover", &engine, None, None);
                    }
                }
                *engine_snapshot_clone.lock() = engine.clone();

            let active_prompt = initial_prompt_clone.lock().clone();
            let pass_started_at = std::time::Instant::now();
            // `LiveDictationEngine::slice_window_from` already ran incremental Silero VAD and
            // trimmed outer silence; `StreamingPreview { speech_preverified: true }` skips
            // redundant eager full-window VAD and automatically omits `initial_prompt` on
            // quantized dual-model streaming passes.
            let stt_res = run_dictation_whisper_pass(
                &st,
                &stt_cfg,
                pcm_window,
                active_prompt.as_deref(),
                DictationWhisperPassKind::StreamingPreview {
                    speech_preverified: true,
                },
                Some(stop_clone.clone()),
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

            match stt_res {
            Err(err) => {
                let err_total_ms = tick_started_at.elapsed().as_secs_f64() * 1000.0;
                let slow_ev = trace_clone.lock().record_uncommitted_slow_pass(
                    sample_count,
                    engine.window_start_sample,
                    &stt_cfg.model,
                    err_total_ms,
                    "",
                    engine.typed_text.chars().count(),
                    build_pass_stage_timings(
                        "streaming",
                        active_gap_ms,
                        tick_timings,
                        perception::WhisperStageTimings::default(),
                        0.0,
                        err_total_ms,
                    ),
                    "whisper_error",
                );
                spawn_log_slow_dictation_pass(slow_ev);
                last_active_pass_finished_at = Some(std::time::Instant::now());
                tracing::warn!(%err, "live dictation streaming Whisper pass failed");
            }
            Ok(stt) => {
                let (
                    transcript,
                    infer_ms,
                    whisper_timings,
                    model_used,
                    pass_avg_token_prob,
                    pass_min_token_prob,
                ) = (
                    stt.text,
                    stt.inference_ms,
                    stt.timings,
                    stt.model_id,
                    stt.avg_token_prob,
                    stt.min_token_prob,
                );
                *infer_ms_clone.lock() = Some(infer_ms);
                *model_id_clone.lock() = Some(model_used.clone());
                let cleaned_transcript = text_pipeline.apply(&transcript);
                // Re-verify focus, active keyboard/mouse input, and episode-split flags right
                // before typing so a window switch or concurrent click never injects into the
                // wrong app or fights the user's fingers. Once manual input settles (>= 400ms ago)
                // in the SAME window, lock the pre-interaction prefix against backspaces and
                // resume 0-backspace appending instead of permanently deadlocking live dictation.
                let context_still_matches = window_matches_live_context(
                    st.focused_window.read().as_ref(),
                    current_context_key.as_deref(),
                    current_pid,
                );
                let user_interacted = has_user_interacted_since(last_injected_at);
                let active_user_input = is_active_user_input_during_pass(
                    user_interacted,
                    seconds_since_last_user_input(),
                    pass_started_at.elapsed().as_secs_f64(),
                );
                if !context_still_matches
                    || active_user_input
                    || split_episode_clone.load(Ordering::SeqCst)
                {
                    let total_pass_ms = tick_started_at.elapsed().as_secs_f64() * 1000.0;
                    let slow_ev = trace_clone.lock().record_uncommitted_slow_pass(
                        sample_count,
                        engine.window_start_sample,
                        &model_used,
                        infer_ms,
                        &transcript,
                        engine.typed_text.chars().count(),
                        build_pass_stage_timings(
                            "uncommitted",
                            active_gap_ms,
                            tick_timings,
                            whisper_timings,
                            0.0,
                            total_pass_ms,
                        ),
                        "discarded_focus_or_input",
                    );
                    spawn_log_slow_dictation_pass(slow_ev);
                    last_active_pass_finished_at = Some(std::time::Instant::now());
                    if active_user_input {
                        engine.lock_typed_prefix_for_user_input();
                    }
                    *engine_snapshot_clone.lock() = engine.clone();
                    continue;
                }
                if user_interacted {
                    engine.lock_typed_prefix_for_user_input();
                }
                // Cross-channel speaker-to-mic echo guard: while system audio (YouTube,
                // meetings, Dashcam) is being captured, suppress mic transcripts on an empty
                // utterance that echo recent system-audio speech so speaker bleed never types
                // into Orca or auto-sends Ask HUD prompts (real user speech with distinct words
                // passes right through).
                if engine.typed_text.trim().is_empty()
                    && st.is_any_system_audio_session_active()
                    && !cleaned_transcript.trim().is_empty()
                {
                    let now_ms = st.app_boot_instant.elapsed().as_millis() as u64;
                    let sys_active = st.sys_audio.current_level() >= 0.012;
                    let is_echo = st.call_echo_dedup.lock().is_mic_echo(
                        &cleaned_transcript,
                        now_ms,
                        sys_active,
                    );
                    if is_echo {
                        tracing::debug!(
                            text = %cleaned_transcript,
                            "suppressed system-audio speaker bleed in live dictation"
                        );
                        engine.reset_for_context_switch(sample_count);
                        episode_start_sample = sample_count;
                        last_active_pass_finished_at = None;
                        *engine_snapshot_clone.lock() = engine.clone();
                        continue;
                    }
                }
                // Configurable Wake-Word Hot-Pivot (zero-keystroke on Pass 1, or clean backspace
                // recovery if Pass 1 misheard "Bugle" as e.g. "Google" and Pass 2 self-corrected):
                // When the user is focused inside an editable input (e.g. Orca, Cursor, Slack)
                // and starts speaking with the wake word (default "Bugle"), redirect straight to
                // Ask HUD.
                // - If words follow ("Bugle, what's this error?"): grammar guard runs immediately
                //   and pivots on vocative/question/imperative matches (keeping declarative
                //   dictation like "Bugle is crashing" in the text input).
                // - If only bare "Bugle" has arrived so far on an empty input: hold back typing
                //   briefly so a fast continuation ("Bugle is crashing") resolves cleanly without
                //   false pivots, while a pause after "Bugle" pivots to Ask HUD after 380 ms.
                if can_retroactively_pivot_wake_word(
                    current_dictates_to_app,
                    engine.committed_window_prefix.is_empty() && engine.user_edit_lock_chars == 0,
                    user_touched_clone.load(Ordering::Relaxed),
                    &engine.typed_text,
                ) && !cleaned_transcript.trim().is_empty()
                {
                    let (wake_enabled, wake_spec) = {
                        let s = st.settings.read();
                        (s.stt.wake_word_enabled, s.stt.wake_word.clone())
                    };
                    if wake_enabled && !wake_spec.trim().is_empty() {
                        if let Some(wake_match) = dictation_core::match_leading_wake_word(
                            &cleaned_transcript,
                            &wake_spec,
                            true,
                        ) {
                            if wake_match.stripped_prompt.is_empty() {
                                if engine.typed_text.trim().is_empty() {
                                    pending_standalone_wake_word.get_or_insert_with(|| {
                                        (
                                            wake_match.matched_phrase.clone(),
                                            std::time::Instant::now(),
                                        )
                                    });
                                    last_active_pass_finished_at = Some(std::time::Instant::now());
                                    *engine_snapshot_clone.lock() = engine.clone();
                                    continue;
                                }
                            } else {
                                let bs_chars = engine.typed_text.chars().count();
                                if bs_chars > 0 {
                                    let pid_for_bs = current_pid;
                                    let _ = tokio::task::spawn_blocking(move || {
                                        replace_tail_in_focused_app(pid_for_bs, bs_chars, "")
                                    })
                                    .await;
                                }
                                tracing::info!(
                                    wake_phrase = %wake_match.matched_phrase,
                                    prompt = %wake_match.stripped_prompt,
                                    backspaced_chars = bs_chars,
                                    app = %current_display,
                                    "wake word detected — hot-pivoting live dictation to Ask HUD"
                                );
                                hot_pivot_live_dictation_to_wake_word_ask(
                                    &st,
                                    &stop_clone,
                                    &current_card_id,
                                    &mut disarm_ask_hotkey,
                                    Some(current_win.clone()),
                                    wake_match.matched_phrase,
                                    Some(wake_match.stripped_prompt),
                                    false,
                                );
                                break;
                            }
                        } else {
                            pending_standalone_wake_word = None;
                        }
                    }
                }
                // Low-confidence / non-directive vocalization empty-start guard: hold back muffled
                // off-mic room fragments or lone vocalizations ("Huh?", "Ahem.") from seeding an
                // Always-On utterance (window stays intact if the user continues into a real prompt).
                if dictation_core::should_suppress_low_confidence_ambient_start(
                    auto_armed,
                    !engine.typed_text.trim().is_empty(),
                    &cleaned_transcript,
                    pass_avg_token_prob,
                ) {
                    tracing::debug!(
                        text = %cleaned_transcript,
                        avg_token_prob = ?pass_avg_token_prob,
                        "suppressed low-confidence or vocalization empty-start ambient pass"
                    );
                    last_active_pass_finished_at = Some(std::time::Instant::now());
                    *engine_snapshot_clone.lock() = engine.clone();
                    continue;
                }
                if let Some(plan) = engine.plan_pass(sample_count, &cleaned_transcript) {
                    let inject_t0 = std::time::Instant::now();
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
                    let inject_ms = if current_dictates_to_app && plan.delta.is_some() {
                        inject_t0.elapsed().as_secs_f64() * 1000.0
                    } else {
                        0.0
                    };

                    let hud_preview = engine.commit_pass(&plan, typed_ok);
                    if plan.delta.is_some() {
                        consecutive_no_change_passes = 0;
                    } else {
                        consecutive_no_change_passes = consecutive_no_change_passes.saturating_add(1);
                    }
                    let total_pass_ms = tick_started_at.elapsed().as_secs_f64() * 1000.0;
                    let pass_stages = build_pass_stage_timings(
                        "streaming",
                        active_gap_ms,
                        tick_timings,
                        whisper_timings,
                        inject_ms,
                        total_pass_ms,
                    );
                    if pass_avg_token_prob.is_some() && !cleaned_transcript.trim().is_empty() {
                        auto_fsm.last_avg_token_prob = pass_avg_token_prob;
                        engine.last_avg_token_prob = pass_avg_token_prob;
                        engine.last_min_token_prob = pass_min_token_prob;
                    }
                    if typed_ok || !cleaned_transcript.trim().is_empty() {
                        auto_armed_last_activity_at = std::time::Instant::now();
                    }
                    *typed_clone.lock() = engine.typed_text.clone();
                    *engine_snapshot_clone.lock() = engine.clone();
                    let (live_anomalies, slow_ev) = {
                        let mut trace = trace_clone.lock();
                        let slow_ev = trace.record_pass_with_stages(
                            sample_count,
                            engine.window_start_sample,
                            &model_used,
                            infer_ms,
                            &transcript,
                            &plan,
                            typed_ok,
                            engine.typed_text.chars().count(),
                            Some(pass_stages),
                        );
                        (trace.live_anomalies(&engine), slow_ev)
                    };
                    spawn_log_slow_dictation_pass(slow_ev);
                    last_active_pass_finished_at = Some(std::time::Instant::now());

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

                    // Update streaming-pass speech/transcription timestamps (pause-polish
                    // updates its own timestamps without resetting Smart Turn silence_ms).
                    if !current_dictates_to_app {
                        auto_fsm.ask_last_transcribed_samples = sample_count;
                    } else {
                        auto_fsm.on_external_transcription_pass(
                            sample_count,
                            engine.last_speech_sample,
                            engine.window_start_sample,
                            !engine.typed_text.trim().is_empty(),
                            std::time::Instant::now(),
                        );
                    }
                    post_pass_hud_preview = Some(hud_preview);
                } else {
                    let total_pass_ms = tick_started_at.elapsed().as_secs_f64() * 1000.0;
                    let slow_ev = trace_clone.lock().record_uncommitted_slow_pass(
                        sample_count,
                        engine.window_start_sample,
                        &model_used,
                        infer_ms,
                        &transcript,
                        engine.typed_text.chars().count(),
                        build_pass_stage_timings(
                            "uncommitted",
                            active_gap_ms,
                            tick_timings,
                            whisper_timings,
                            0.0,
                            total_pass_ms,
                        ),
                        "plan_none",
                    );
                    spawn_log_slow_dictation_pass(slow_ev);
                    last_active_pass_finished_at = Some(std::time::Instant::now());
                    consecutive_no_change_passes = consecutive_no_change_passes.saturating_add(1);
                    *engine_snapshot_clone.lock() = engine.clone();
                }
            }
            }
            }

            // Unified post-pass voice-command & trailing-keyword handling for BOTH streaming
            // passes and dual-model pause-polish passes (e.g. when `small.en-q5_1` misses a
            // trailing `"Submit."` or `"flag bug"` that `large-v3-turbo-q8_0` appends during
            // the idle pause-polish pass).
            if let Some(hud_preview) = post_pass_hud_preview {
                if !current_dictates_to_app {
                    if let Some(ref prefix) = auto_fsm.ask_amend_prefix {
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
                        let tail_is_quiet = is_post_pass_keyword_tail_quiet(
                            post_pass_was_pause_polish,
                            post_pass_tail_4000_rms,
                            speech_gate,
                            sample_count,
                            engine.last_speech_sample,
                            dictation_core::KEYWORD_QUIET_TAIL_SAMPLES,
                        );

                        let mut auto_submit_prompt: Option<String> = None;
                        if let Some(ref kw_spec) = active_ask_send_keyword(&cur_stt_cfg) {
                            if let Some(m) =
                                dictation_core::match_trailing_send_keyword(&hud_preview, kw_spec)
                            {
                                if !m.stripped_prompt.is_empty() {
                                    if tail_is_quiet {
                                        auto_submit_prompt = Some(m.stripped_prompt);
                                    } else {
                                        auto_fsm.arm_pending_ask_keyword(
                                            sample_count,
                                            m.matched_keyword,
                                            m.stripped_prompt,
                                        );
                                    }
                                }
                            } else {
                                auto_fsm.pending_ask_keyword = None;
                            }
                        } else {
                            auto_fsm.pending_ask_keyword = None;
                        }

                        if let Some(prompt) = auto_submit_prompt {
                            let prompt = combine_ask_amend_prompt(
                                auto_fsm.ask_amend_prefix.as_deref(),
                                &prompt,
                            );
                            if auto_fsm.reset_ask_episode() {
                                set_ask_card_countdown_metadata(&st, &current_card_id, None);
                            }
                            auto_fsm.last_auto_sent_ask = None;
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
                            episode_start_sample = sample_count;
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
                        // External app dictation post-pass: detect spoken voice-flag phrases and
                        // trailing spoken submit keywords (works after both streaming & pause-polish).
                        let cur_stt_cfg = st.settings.read().stt.clone();
                        let dev_rec_cfg = st.settings.read().dev_recorder.clone();
                        if effective_dev_recorder_enabled(&dev_rec_cfg)
                            && !dev_rec_cfg.voice_flag_phrases.trim().is_empty()
                        {
                            let flag_speech_gate =
                                (cur_stt_cfg.vad_threshold * 0.6).clamp(0.008, 0.04);
                            let flag_tail_is_quiet = post_pass_was_pause_polish
                                || post_pass_tail_6400_rms.is_some_and(|rms| rms < flag_speech_gate);
                            if flag_tail_is_quiet {
                                if let Some(flag_match) = dictation_core::detect_voice_flag_phrase(
                                    &engine.typed_text,
                                    &dev_rec_cfg.voice_flag_phrases,
                                ) {
                                    cancel_pending_turn_eval(&mut pending_turn_eval);
                                    auto_fsm.pending_external_keyword = None;
                                    if auto_fsm.external_countdown.take().is_some() {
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
                                        disarm_ask_hotkey.preserve_slot_for_handoff();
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
                                        episode_start_sample = sample_count;
                                        *typed_clone.lock() = String::new();
                                        *engine_snapshot_clone.lock() = engine.clone();
                                        auto_fsm.reset_external_episode();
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
                        let submit_res = crate::adapters_ext::resolve_dictation_submit_for_window(
                            &st,
                            &current_win,
                            &cur_stt_cfg,
                        );
                        if submit_res.policy != dictation_core::DictationSubmitPolicy::Disabled {
                            let speech_gate =
                                (cur_stt_cfg.vad_threshold * 0.6).clamp(0.008, 0.04);
                            let tail_is_quiet = is_post_pass_keyword_tail_quiet(
                                post_pass_was_pause_polish,
                                post_pass_tail_4000_rms,
                                speech_gate,
                                sample_count,
                                engine.last_speech_sample,
                                dictation_core::KEYWORD_QUIET_TAIL_SAMPLES,
                            );
                            if let Some(ref kw_spec) = active_ask_send_keyword(&cur_stt_cfg) {
                                if let Some((bs, suffix, cleaned)) =
                                    dictation_core::plan_external_keyword_strip(
                                        &engine.typed_text,
                                        kw_spec,
                                    )
                                {
                                    if tail_is_quiet {
                                        auto_fsm.pending_external_keyword = None;
                                        if auto_fsm.external_countdown.take().is_some() {
                                            set_card_auto_send_countdown_metadata(
                                                &st,
                                                &current_card_id,
                                                None,
                                            );
                                        }
                                        let delivered = execute_external_dictation_submit(
                                            &st,
                                            current_pid,
                                            submit_res.submit_key,
                                            Some((bs, suffix)),
                                        )
                                        .await;
                                        if delivered {
                                            let submitted_card_id = current_card_id.clone();
                                            last_injected_at = Some(std::time::Instant::now());
                                            last_word_injected_at = None;
                                            auto_fsm.reset_external_episode();
                                            let post_kw_pcm = Some(
                                                snapshot_episode_repro_pcm(
                                                    &st.audio,
                                                    base_sample,
                                                    &pcm_slice,
                                                    episode_start_sample,
                                                    engine.window_start_sample,
                                                    sample_count,
                                                )
                                                .await,
                                            );
                                            let post_kw_prompt =
                                                initial_prompt_clone.lock().clone();
                                            let post_kw_meta = Some(DevSubmitDecisionMeta {
                                                episode_id: Some(submitted_card_id.clone()),
                                                submit_trigger: Some("keyword".to_string()),
                                                turn_score: None,
                                                used_smart_turn: None,
                                                countdown_ms: None,
                                                infer_ms: *infer_ms_clone.lock(),
                                            });
                                            if auto_armed {
                                                seal_submitted_dictation_card_only(
                                                    &st,
                                                    &current_card_id,
                                                    &current_display,
                                                    &cleaned,
                                                    "sent",
                                                    format!("✓ Sent to {current_display}"),
                                                    &trace_clone,
                                                    &engine,
                                                    sample_count,
                                                    post_kw_prompt,
                                                    post_kw_pcm,
                                                    post_kw_meta,
                                                );
                                                stop_clone.store(true, Ordering::Relaxed);
                                                crate::always_on_voice::spawn_return_auto_armed_to_standby(
                                                    st.clone(),
                                                    stop_clone.clone(),
                                                );
                                                crate::attention::maybe_auto_advance_within_app_after_submit(
                                                    st.clone(),
                                                    current_win.clone(),
                                                    Some(submitted_card_id),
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
                                                post_kw_meta,
                                            );
                                            crate::attention::maybe_auto_advance_within_app_after_submit(
                                                st.clone(),
                                                current_win.clone(),
                                                Some(submitted_card_id),
                                            );
                                            episode_start_sample = sample_count;
                                        }
                                    } else {
                                        auto_fsm.arm_pending_external_keyword(
                                            sample_count,
                                            bs,
                                            suffix,
                                            cleaned,
                                            submit_res.submit_key,
                                        );
                                    }
                                } else {
                                    auto_fsm.pending_external_keyword = None;
                                }
                            } else {
                                auto_fsm.pending_external_keyword = None;
                            }
                        } else {
                            auto_fsm.pending_external_keyword = None;
                        }
                    }
            }
        }
        cancel_pending_turn_eval(&mut pending_turn_eval);
    });

    *state.live_dictation.lock() = Some(LiveDictationSession {
        auto_armed,
        stop_flag,
        split_episode_requested,
        ask_mode_active,
        send_ask_requested,
        cancel_auto_send_requested,
        active_timed_countdown,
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
    set_ask_send_hotkey_armed(state, true);
    true
}

pub(crate) const ASK_AUTO_SEND_AMEND_WINDOW_MS: u64 = dictation_core::ASK_AUTO_SEND_AMEND_WINDOW_MS;

pub(crate) type AskAutoSendCountdown = dictation_core::AskAutoSendCountdown;

#[derive(Debug, Clone)]
pub(crate) struct ExternalSubmitTarget {
    pub(crate) target_pid: Option<u32>,
    pub(crate) target_display: String,
    pub(crate) orca_pane: Option<(String, Option<String>)>,
}

pub(crate) type DictationAutoSubmitCountdown =
    dictation_core::ExternalAutoSubmitCountdown<ExternalSubmitTarget>;

pub(crate) struct AutoSendCountdownUiMeta<'a> {
    pub(crate) total_ms: u64,
    pub(crate) score: f32,
    pub(crate) used_smart_turn: bool,
    pub(crate) kind: &'a str,
    pub(crate) target_label: &'a str,
    pub(crate) can_accelerate: bool,
    pub(crate) armed_only: bool,
}

pub(crate) type LastAutoSentAsk = dictation_core::AskAmendWindow<std::collections::HashSet<String>>;

pub(crate) fn set_card_auto_send_countdown_metadata(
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
                    let keep_submitted_target = obj
                        .get("autoSendStatus")
                        .and_then(|v| v.as_str())
                        .is_some_and(|s| matches!(s, "sent" | "accelerated" | "kept"));
                    let removed = obj.remove("autoSendTotalMs").is_some()
                        | obj.remove("autoSendStartedAtMs").is_some()
                        | obj.remove("autoSendScore").is_some()
                        | obj.remove("autoSendMode").is_some()
                        | obj.remove("autoSendKind").is_some()
                        | (!keep_submitted_target && obj.remove("autoSendTarget").is_some())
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

pub(crate) fn set_ask_card_countdown_metadata(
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

pub(crate) fn set_dictation_card_countdown_metadata(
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

async fn snapshot_episode_repro_pcm(
    audio: &perception::AudioRecorderHandle,
    base_sample: usize,
    pcm_slice: &[f32],
    episode_start_sample: usize,
    engine_window_start_sample: usize,
    sample_count: usize,
) -> Vec<f32> {
    let target_start = repro_window_start_sample(
        episode_start_sample,
        engine_window_start_sample,
        sample_count,
        dictation_trace::MAX_REPRO_PCM_SAMPLES,
    );
    if !pcm_slice.is_empty() && target_start >= base_sample {
        return slice_live_utterance_pcm(base_sample, pcm_slice, target_start);
    }
    let audio_clone = audio.clone();
    let fetched = tokio::task::spawn_blocking(move || {
        audio_clone
            .snapshot_pcm_16khz_window_if_ready(target_start, 1, 0, 0, usize::MAX)
            .ok()
            .and_then(|(sc, opt)| opt.map(|p| (sc, p)))
    })
    .await
    .ok()
    .flatten();
    if let Some((sc, full_slice)) = fetched {
        let full_base = sc.saturating_sub(full_slice.len());
        return slice_live_utterance_pcm(full_base, &full_slice, target_start);
    }
    slice_live_utterance_pcm(base_sample, pcm_slice, engine_window_start_sample)
}

/// Returns `pcm` unchanged when it fits inside the training-clip ceiling (`max_samples`),
/// or an empty buffer when it exceeds it. Never tail-truncates >30 s audio while keeping a full
/// untruncated transcript, because that creates boundary-misaligned audio/text training pairs.
pub(crate) fn select_untruncated_dataset_pcm(pcm: Vec<f32>, max_samples: usize) -> Vec<f32> {
    if pcm.len() > max_samples {
        Vec::new()
    } else {
        pcm
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_live_dictation_voice_dataset_recording(
    state: AppState,
    card_id: String,
    final_text: String,
    window_start_sample: usize,
    sample_count: usize,
    initial_prompt_used: Option<String>,
    pcm_override: Option<Vec<f32>>,
    avg_token_prob: Option<f32>,
    min_token_prob: Option<f32>,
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
            avg_token_prob,
            min_token_prob,
            initial_prompt_used,
        );
        return;
    }

    if let Some(pcm) = pcm_override {
        let pcm = select_untruncated_dataset_pcm(pcm, dictation_trace::MAX_REPRO_PCM_SAMPLES);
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
            avg_token_prob,
            min_token_prob,
            initial_prompt_used,
        );
        return;
    }

    let raw_span_samples = sample_count.saturating_sub(window_start_sample);
    if raw_span_samples > dictation_trace::MAX_REPRO_PCM_SAMPLES {
        // Utterance exceeded 30 s: skip saving a truncated tail WAV against the full transcript
        // (auto-learn vocabulary still runs cleanly with empty PCM).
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
            avg_token_prob,
            min_token_prob,
            initial_prompt_used,
        );
        return;
    }

    tauri::async_runtime::spawn(async move {
        let audio = state.audio.clone();
        let wanted_len = raw_span_samples.clamp(8_000, dictation_trace::MAX_REPRO_PCM_SAMPLES);
        let pcm = tokio::task::spawn_blocking(move || {
            let slice = audio
                .snapshot_pcm_16khz_window_if_ready(
                    window_start_sample,
                    0,
                    window_start_sample,
                    0,
                    dictation_trace::MAX_REPRO_PCM_SAMPLES.saturating_add(1),
                )
                .ok()
                .and_then(|(_, opt)| opt)
                .unwrap_or_default();
            let out = if slice.len() >= 8_000 {
                slice
            } else {
                audio
                    .snapshot_pcm_16khz_tail(wanted_len)
                    .unwrap_or_default()
            };
            select_untruncated_dataset_pcm(out, dictation_trace::MAX_REPRO_PCM_SAMPLES)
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
            avg_token_prob,
            min_token_prob,
            initial_prompt_used,
        );
    });
}

pub(crate) fn is_dictation_privacy_paused(state: &AppState) -> bool {
    state.audio.is_dev_ring_privacy_paused()
        || state.focused_window_redaction.read().is_some()
        || perception::is_secure_event_input_enabled()
}

pub(crate) fn any_mic_consumer_active(state: &AppState) -> bool {
    state.live_dictation.lock().is_some()
        || state.anchor_pill_dictation.lock().is_some()
        || state.prompt_bar_dictation.lock().is_some()
        || state.ask_keyword_listener.lock().is_some()
        || state.voice_flag.lock().is_some()
        || state.owner_enroll_capture_active.load(Ordering::SeqCst)
}

fn cache_recent_dictation_repro(
    state: &AppState,
    card_id: &str,
    trace_shared: &Arc<Mutex<DictationTraceRecorder>>,
    engine: &LiveDictationEngine,
    submitted_text: &str,
    utterance_pcm: Option<&[f32]>,
    reason: &str,
) {
    if is_dictation_privacy_paused(state) {
        return;
    }
    let Some(pcm) = utterance_pcm.filter(|p| !p.is_empty()) else {
        return;
    };
    let rec = trace_shared
        .lock()
        .snapshot_record(reason, engine, Some(submitted_text), None);
    let mut cache = state.recent_dictation_repros.lock();
    cache.retain(|r| r.card_id != card_id);
    cache.push(RecentDictationRepro {
        card_id: card_id.to_string(),
        pcm_16k: tail_repro_pcm(pcm),
        trace: rec,
    });
    if cache.len() > 5 {
        cache.remove(0);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn seal_submitted_dictation_card_only(
    state: &AppState,
    current_card_id: &str,
    current_display: &str,
    submitted_text: &str,
    status_tag: &str,
    subtitle_label: String,
    trace_shared: &Arc<Mutex<DictationTraceRecorder>>,
    engine: &LiveDictationEngine,
    sample_count: usize,
    initial_prompt_used: Option<String>,
    utterance_pcm: Option<Vec<f32>>,
    submit_meta: Option<DevSubmitDecisionMeta>,
) {
    let window_start_sample = engine.window_start_sample;
    cache_recent_dictation_repro(
        state,
        current_card_id,
        trace_shared,
        engine,
        submitted_text,
        utterance_pcm.as_deref(),
        "auto_submit_sealed",
    );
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
    if !submitted_text.trim().is_empty() {
        let (model_name, vad_threshold) = {
            let s = state.settings.read();
            (s.stt.model.clone(), s.stt.vad_threshold)
        };
        let cleaned = submitted_text.trim().to_string();
        spawn_dev_utterance_recording_with_meta(
            state.clone(),
            "live_dictation_auto_submit",
            current_display.to_string(),
            None,
            cleaned.clone(),
            Some(cleaned.clone()),
            cleaned,
            model_name,
            vad_threshold,
            Vec::new(),
            Vec::new(),
            utterance_pcm.clone(),
            submit_meta,
        );
    }
    spawn_live_dictation_voice_dataset_recording(
        state.clone(),
        current_card_id.to_string(),
        submitted_text.to_string(),
        window_start_sample,
        sample_count,
        initial_prompt_used,
        utterance_pcm,
        engine.last_avg_token_prob,
        engine.last_min_token_prob,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn seal_submitted_dictation_and_open_next(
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
    submit_meta: Option<DevSubmitDecisionMeta>,
) {
    let sealed_card_id = current_card_id.clone();
    let sealed_window_start = engine.window_start_sample;
    cache_recent_dictation_repro(
        state,
        &sealed_card_id,
        trace_shared,
        engine,
        submitted_text,
        utterance_pcm.as_deref(),
        "submit_sealed",
    );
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
    if !submitted_text.trim().is_empty() {
        let (model_name, vad_threshold) = {
            let s = state.settings.read();
            (s.stt.model.clone(), s.stt.vad_threshold)
        };
        let cleaned = submitted_text.trim().to_string();
        spawn_dev_utterance_recording_with_meta(
            state.clone(),
            "live_dictation_submit",
            current_display.to_string(),
            None,
            cleaned.clone(),
            Some(cleaned.clone()),
            cleaned,
            model_name,
            vad_threshold,
            Vec::new(),
            Vec::new(),
            utterance_pcm.clone(),
            submit_meta,
        );
    }
    spawn_live_dictation_voice_dataset_recording(
        state.clone(),
        sealed_card_id,
        submitted_text.to_string(),
        sealed_window_start,
        reset_sample_count,
        initial_prompt_used,
        utterance_pcm,
        engine.last_avg_token_prob,
        engine.last_min_token_prob,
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
    if let Some(sess) = state.live_dictation.lock().as_ref() {
        sess.user_touched_after_inject.store(false, Ordering::Relaxed);
    }
}

pub(crate) async fn execute_external_dictation_submit(
    state: &AppState,
    target_pid: Option<u32>,
    submit_key: dictation_core::SubmitKeyKind,
    keyword_strip: Option<(usize, String)>,
) -> bool {
    let _send_guard = state.enter_outbound_send();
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

pub(crate) fn abort_recent_auto_sent_ask(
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

pub(crate) async fn evaluate_ask_auto_send_turn(
    state: &AppState,
    pcm_tail_8s: Vec<f32>,
    transcript: String,
    target_pid: Option<u32>,
    focused_editable: bool,
    speech_duration_secs: f32,
    last_injected_at: Option<std::time::Instant>,
) -> dictation_core::TurnEvaluation {
    // Only suppress Smart Turn auto-send during an actual live meeting/call (call mic capturing
    // user speech into the transcript, or a Zoom/Meet/Teams window focused). Passive Transcript
    // mode watching system audio (e.g. YouTube) should auto-send spoken Ask HUD questions normally.
    let call_mic_active = state.call_mic_active.load(Ordering::Relaxed);
    let focused_is_meeting = state
        .focused_window
        .read()
        .as_ref()
        .is_some_and(context_engine::is_meeting_window);
    let computer_meeting_active =
        context_engine::detect_active_meeting_from_activity(&state.computer_activity.read())
            .is_some();
    let in_active_call =
        is_live_call_suppressing_auto_send(call_mic_active, focused_is_meeting || computer_meeting_active);
    tokio::task::spawn_blocking(move || {
        // `pcm_tail_8s` is sliced from `snapshot_pcm_16khz_window_if_ready`, which already ran
        // `process_mic_pcm_with_tracker` (HPF + soft noise gate + AGC) — do not double-DSP it.
        let p_eou = predict_smart_turn_eou(&pcm_tail_8s);
        let has_selected_text = target_pid.and_then(inspect_selected_text).is_some();
        let idle_keyboard_secs = effective_human_idle_secs(
            last_injected_at.map(|t| t.elapsed().as_secs_f64()),
            seconds_since_last_user_input(),
        );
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

pub(crate) fn is_ask_voice_listening_active(state: &AppState) -> bool {
    if state.ask_keyword_listener.lock().is_some() {
        return true;
    }
    state
        .live_dictation
        .lock()
        .as_ref()
        .is_some_and(|s| s.ask_mode_active.load(Ordering::SeqCst))
}

pub(crate) fn is_voice_send_shortcut_needed(state: &AppState) -> bool {
    state.live_dictation.lock().is_some() || state.ask_keyword_listener.lock().is_some()
}

pub(crate) fn set_ask_send_hotkey_armed(state: &AppState, armed: bool) {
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

pub(crate) fn set_cancel_auto_send_hotkey_armed(state: &AppState, armed: bool) {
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

#[derive(Clone, Copy)]
pub(crate) enum VoiceSendSessionSlot {
    LiveDictation,
    AskKeywordListener,
}

pub(crate) struct DisarmAskSendHotkeyGuard {
    state: AppState,
    slot: VoiceSendSessionSlot,
    stop_flag: Arc<AtomicBool>,
    clear_slot_on_drop: bool,
}

impl DisarmAskSendHotkeyGuard {
    pub(crate) fn new(
        state: AppState,
        slot: VoiceSendSessionSlot,
        stop_flag: Arc<AtomicBool>,
    ) -> Self {
        Self {
            state,
            slot,
            stop_flag,
            clear_slot_on_drop: true,
        }
    }

    /// Defers slot cleanup to a spawned handoff task (e.g. `spawn_stop_voice_and_route` or
    /// `toggle_voice_flag_capture`) that needs to inspect the active session slot on startup.
    pub(crate) fn preserve_slot_for_handoff(&mut self) {
        self.clear_slot_on_drop = false;
    }
}

impl Drop for DisarmAskSendHotkeyGuard {
    fn drop(&mut self) {
        // Clear our own session slot if this task self-terminated without an external stopper
        // taking it first, so `is_voice_send_shortcut_needed` sees the live slot gone before
        // deciding whether to disarm the contextual send/cancel hotkeys.
        if self.clear_slot_on_drop {
            match self.slot {
                VoiceSendSessionSlot::LiveDictation => {
                    let mut guard = self.state.live_dictation.lock();
                    if guard
                        .as_ref()
                        .is_some_and(|s| Arc::ptr_eq(&s.stop_flag, &self.stop_flag))
                    {
                        let _ = guard.take();
                    }
                }
                VoiceSendSessionSlot::AskKeywordListener => {
                    let cleared = {
                        let mut guard = self.state.ask_keyword_listener.lock();
                        if guard
                            .as_ref()
                            .is_some_and(|s| Arc::ptr_eq(&s.stop_flag, &self.stop_flag))
                        {
                            guard.take()
                        } else {
                            None
                        }
                    };
                    if let Some(prev) = cleared {
                        self.state.dismiss_card(&prev.card_id);
                    }
                }
            }
        }
        if !is_voice_send_shortcut_needed(&self.state) {
            set_cancel_auto_send_hotkey_armed(&self.state, false);
            set_ask_send_hotkey_armed(&self.state, false);
        }
    }
}

pub(crate) fn trigger_send_active_voice(state: &AppState) -> bool {
    if let Some(session) = state.live_dictation.lock().as_ref() {
        session.send_ask_requested.store(true, Ordering::SeqCst);
        return true;
    }
    trigger_send_active_ask_voice(state)
}

pub(crate) fn trigger_cancel_active_auto_send(state: &AppState) -> bool {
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

pub(crate) fn trigger_send_active_ask_voice(state: &AppState) -> bool {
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
        request_ptt_stop_or_defer(state);
        return true;
    }
    false
}

pub(crate) fn abort_ask_keyword_listener(state: &AppState) {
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

/// Maximum number of already-typed characters in an unrolled opening dictation episode that we
/// will safely backspace and hot-pivot into Ask HUD if a later streaming pass or Pause-Polish
/// (`large-v3-turbo`) corrects a misheard opening word (e.g. `"Google ..."` -> `"Bugle ..."`).
pub(crate) const WAKE_WORD_RETROACTIVE_PIVOT_MAX_CHARS: usize = 80;

pub(crate) fn can_retroactively_pivot_wake_word(
    current_dictates_to_app: bool,
    locked_prefix_empty: bool,
    user_touched_input: bool,
    typed_text: &str,
) -> bool {
    current_dictates_to_app
        && locked_prefix_empty
        && !user_touched_input
        && typed_text.chars().count() <= WAKE_WORD_RETROACTIVE_PIVOT_MAX_CHARS
}

#[derive(Debug, Clone, Default)]
pub(crate) struct AskListenerOptions {
    /// Strip the configured leading wake word (default `"bugle"`) from live previews & final sends.
    pub strip_wake_word: bool,
    /// Optional idle timeout (ms) when opened via standalone wake word with no follow-up question.
    pub wake_word_idle_timeout_ms: Option<u64>,
    /// Display label for the matched wake phrase shown in the Ask HUD card subtitle.
    pub wake_phrase_label: Option<String>,
    /// Optional prompt already stripped from the wake-word detection pass so the Ask HUD card
    /// displays it immediately (zero blank flash).
    pub seeded_prompt: Option<String>,
    /// True when `seeded_prompt` came from high-accuracy `large-v3-turbo` Pause-Polish so the
    /// initial streaming pass doesn't overwrite it with a lower-accuracy streaming model pass.
    pub seed_is_final_polish: bool,
    /// When set, atomically transfers ownership out of `state.live_dictation` (matching this
    /// `stop_flag`) into `state.ask_keyword_listener` under the canonical `(live_dictation,
    /// ask_keyword_listener)` lock order so `spawn_stop_voice_and_route` can never observe a
    /// zero-slot gap between the two.
    pub handoff_from_live_stop_flag: Option<Arc<AtomicBool>>,
}

/// Atomically hands an active Live Dictation session off to a wake-word Ask HUD session.
/// If the Ask listener cannot start (e.g. non-LocalWhisper STT), releases the session cleanly
/// back to standby instead of leaking the open microphone stream. If `spawn_stop_voice_and_route`
/// is already stopping or claimed `live_dictation`, aborts cleanly without stealing ownership or
/// leaving an orphaned Ask HUD card.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hot_pivot_live_dictation_to_wake_word_ask(
    st: &AppState,
    stop_clone: &Arc<AtomicBool>,
    current_card_id: &str,
    disarm_ask_hotkey: &mut DisarmAskSendHotkeyGuard,
    captured_win: Option<shared_types::ActiveWindowInfo>,
    matched_phrase: String,
    seeded_prompt: Option<String>,
    seed_is_final_polish: bool,
) -> bool {
    let session_gen = st.voice_session_gen.load(Ordering::SeqCst);
    let still_owner = !st.is_voice_stopping_for_gen(session_gen)
        && st
            .live_dictation
            .lock()
            .as_ref()
            .is_some_and(|s| Arc::ptr_eq(&s.stop_flag, stop_clone));
    if !still_owner {
        // Another stopper (`spawn_stop_voice_and_route`) is already stopping or claimed
        // `live_dictation` — preserve the slot for it and exit without spawning a zombie Ask task.
        disarm_ask_hotkey.preserve_slot_for_handoff();
        stop_clone.store(true, Ordering::Relaxed);
        return false;
    }
    let pivoted = start_wake_word_ask_session_with_seed(
        st,
        session_gen,
        captured_win,
        matched_phrase,
        seeded_prompt,
        seed_is_final_polish,
        Some(stop_clone.clone()),
    );
    stop_clone.store(true, Ordering::Relaxed);
    disarm_ask_hotkey.preserve_slot_for_handoff();
    if pivoted {
        st.dismiss_card(current_card_id);
    } else {
        // Only release to standby if no stop is in flight for this generation and we still own
        // `live_dictation` (e.g. non-LocalWhisper STT prevented starting the Ask listener). If a
        // concurrent `spawn_stop_voice_and_route` won the atomic lock pair, leave ownership with it.
        let took_for_standby = {
            let mut guard = st.live_dictation.lock();
            if !st.is_voice_stopping_for_gen(session_gen)
                && guard
                    .as_ref()
                    .is_some_and(|s| Arc::ptr_eq(&s.stop_flag, stop_clone))
            {
                guard.take().is_some()
            } else {
                false
            }
        };
        if took_for_standby {
            st.dismiss_card(current_card_id);
            crate::always_on_voice::spawn_release_taken_session_to_standby(st.clone(), session_gen);
        }
    }
    pivoted
}

/// Strips the configured leading wake word on wake-word-triggered Ask completions, returning
/// `None` when nothing remains after stripping so callers dismiss quietly instead of sending
/// an empty prompt.
pub(crate) fn finalize_wake_word_ask_transcript(
    final_text: String,
    was_wake_word_ask: bool,
    wake_word: &str,
) -> Option<String> {
    if !was_wake_word_ask {
        return Some(final_text);
    }
    let stripped = dictation_core::strip_leading_wake_word(&final_text, wake_word);
    if stripped.trim().is_empty() {
        None
    } else {
        Some(stripped)
    }
}

/// Starts a hands-free Ask HUD session woken by the user's configured wake word (either promoted
/// from standby VAD outside text inputs or hot-pivoted from live dictation).
pub(crate) fn start_wake_word_ask_session(
    state: &AppState,
    session_gen: u64,
    captured_win: Option<shared_types::ActiveWindowInfo>,
    matched_phrase: String,
) -> bool {
    start_wake_word_ask_session_with_seed(
        state,
        session_gen,
        captured_win,
        matched_phrase,
        None,
        false,
        None,
    )
}

pub(crate) fn start_wake_word_ask_session_with_seed(
    state: &AppState,
    session_gen: u64,
    captured_win: Option<shared_types::ActiveWindowInfo>,
    matched_phrase: String,
    seeded_prompt: Option<String>,
    seed_is_final_polish: bool,
    handoff_from_live_stop_flag: Option<Arc<AtomicBool>>,
) -> bool {
    let started = maybe_start_ask_keyword_listener_with_options(
        state,
        session_gen,
        captured_win,
        AskListenerOptions {
            strip_wake_word: true,
            wake_word_idle_timeout_ms: Some(6_500),
            wake_phrase_label: Some(matched_phrase.clone()),
            seeded_prompt,
            seed_is_final_polish,
            handoff_from_live_stop_flag,
        },
    );
    if started {
        crate::work_context::dismiss_reentry_card(state);
        if !state.is_voice_stopping_for_gen(session_gen)
            && state.ask_keyword_listener.lock().is_some()
        {
            let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                state: VoiceState::Listening,
                level: 0.0,
                message: Some(format!(
                    "Ask HUD · Listening (woke on “{}”)",
                    matched_phrase
                )),
            });
            crate::always_on_voice::emit_always_on_voice_status(state);
        }
    }
    started
}

/// Spawns a live streaming voice preview & optional send-keyword listener while recording in Ask
/// mode so the user sees every word they are sending to Ask HUD in real time (e.g. while focused
/// on Google Chrome on another screen) and can say their configured trailing keyword to submit.
pub(crate) fn maybe_start_ask_keyword_listener(
    state: &AppState,
    session_gen: u64,
    captured_win: Option<shared_types::ActiveWindowInfo>,
) -> bool {
    maybe_start_ask_keyword_listener_with_options(
        state,
        session_gen,
        captured_win,
        AskListenerOptions::default(),
    )
}

/// Determines whether the focused background window's editable text box should suppress
/// Ask HUD Smart Auto-Send.
///
/// When the user explicitly addressed Ask HUD via the wake word (`strip_wake_word == true`),
/// or when the HUD itself is already focused, the speech is unambiguously directed at Ask HUD
/// rather than the background app's caret — so an editable input must never suppress Auto-Send.
pub(crate) fn ask_listener_target_is_editable(
    hud_focused_at_start: bool,
    strip_wake_word: bool,
    focused_element_editable: Option<bool>,
) -> bool {
    if hud_focused_at_start || strip_wake_word {
        false
    } else {
        focused_element_editable.unwrap_or(false)
    }
}

pub(crate) fn maybe_start_ask_keyword_listener_with_options(
    state: &AppState,
    session_gen: u64,
    captured_win: Option<shared_types::ActiveWindowInfo>,
    options: AskListenerOptions,
) -> bool {
    if options.handoff_from_live_stop_flag.is_none() {
        abort_ask_keyword_listener(state);
    }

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
    if stt_cfg.provider != SttProviderKind::LocalWhisper
        || state.is_voice_stopping_for_gen(session_gen)
        || state.voice_session_gen.load(Ordering::SeqCst) != session_gen
    {
        return false;
    }
    state.claim_dictation_priority_burst();
    crate::prompt_routing::spawn_speculative_ask_prewarm(state);
    let keyword_spec = active_ask_send_keyword(&stt_cfg);

    let self_pid = std::process::id();
    let raw_target_win = captured_win
        .or_else(|| state.focused_window.read().clone())
        .unwrap_or_else(inspect_focused_window_basic);
    let raw_was_self_hud = is_self_hud_window(&raw_target_win, self_pid);
    let mut target_win = if raw_was_self_hud {
        state
            .focused_window
            .read()
            .clone()
            .filter(|w| !is_self_hud_window(w, self_pid))
            .unwrap_or(raw_target_win)
    } else {
        raw_target_win
    };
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
    let hud_focused_at_start = raw_was_self_hud || state.hud_focused.load(Ordering::Relaxed);
    let target_editable = ask_listener_target_is_editable(
        hud_focused_at_start,
        options.strip_wake_word,
        target_win.focused_element_editable,
    );
    let ask_display = format_window_context_display(&target_win);
    let base_hint = format_ask_card_hint(&stt_cfg, &hotkeys, &ask_display);
    let hint_subtitle = match options.wake_phrase_label.as_deref() {
        Some(lbl) if !lbl.trim().is_empty() => {
            format!("Wake word “{}” · {}", lbl.trim(), base_hint)
        }
        _ => base_hint,
    };
    let hint_subtitle_clone = hint_subtitle.clone();
    let strip_wake_word = options.strip_wake_word;
    let wake_word_idle_timeout_ms = options.wake_word_idle_timeout_ms;
    let initial_seeded_prompt = options
        .seeded_prompt
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let seed_is_final_polish = options.seed_is_final_polish && initial_seeded_prompt.is_some();

    let mut preview_card = HudCard::new(
        "Ask HUD",
        Some(hint_subtitle),
        initial_seeded_prompt.clone().unwrap_or_default(),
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

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_clone = stop_flag.clone();
    let cancel_auto_send_requested = Arc::new(AtomicBool::new(false));
    let cancel_auto_send_clone = cancel_auto_send_requested.clone();
    let initial_context_key = target_win.context_key.clone();
    let st = state.clone();

    let handle = tauri::async_runtime::spawn(async move {
        let mut disarm_ask_hotkey = DisarmAskSendHotkeyGuard::new(
            st.clone(),
            VoiceSendSessionSlot::AskKeywordListener,
            stop_clone.clone(),
        );
        // Scan up to Whisper's 30s single-window cap so the user sees their full live spoken
        // question in real time while still detecting trailing send keywords cleanly.
        const MIN_TOTAL_SAMPLES: usize = 6_400; // 0.4s
        const TAIL_QUIET_SAMPLES: usize = 4_000; // 250ms post-keyword pause guard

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
        let mut last_eval_text = String::new();
        let mut hold_retry_at_ms: Option<u64> = None;
        let mut had_prior_speech = seed_is_final_polish;
        let mut last_preview_text = initial_seeded_prompt.clone().unwrap_or_default();
        let mut last_clean_transcript = initial_seeded_prompt.unwrap_or_default();
        let mut pending_keyword_confirm: Option<(usize, String)> = None;
        let mut auto_countdown: Option<AskAutoSendCountdown> = None;
        let mut auto_send_suppressed_until_speech = false;
        let mut amend_prefix: Option<String> = None;
        let mut amend_pcm_offset: usize = 0;
        let mut pending_amend_window: Option<LastAutoSentAsk> = None;
        let started_at = std::time::Instant::now();
        let mut seed_pass_pending = strip_wake_word && !seed_is_final_polish;
        let mut init_final_polish_seed = seed_is_final_polish;

        tokio::time::sleep(std::time::Duration::from_millis(if strip_wake_word { 40 } else { 100 }))
            .await;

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
                hold_retry_at_ms = None;
                auto_send_suppressed_until_speech = true;
            }

            let audio = st.audio.clone();
            let prev_samples = last_seen_samples;
            let req_start = last_seen_samples
                .saturating_sub(PREVIEW_WINDOW_SAMPLES)
                .max(amend_pcm_offset);
            let max_snap_samples = PREVIEW_WINDOW_SAMPLES + 16_000 * 4;
            let snap = tokio::task::spawn_blocking(move || {
                audio.snapshot_pcm_16khz_window_if_ready(
                    req_start,
                    MIN_TOTAL_SAMPLES,
                    prev_samples,
                    PREVIEW_MIN_POLL_DELTA_SAMPLES,
                    max_snap_samples,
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
                            crate::always_on_voice::emit_always_on_voice_status(&st);
                            break;
                        }
                    }
                    if let Some(timeout_ms) = wake_word_idle_timeout_ms {
                        if pending_amend_window.is_none()
                            && last_clean_transcript.trim().is_empty()
                            && started_at.elapsed().as_millis() >= timeout_ms as u128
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
                            crate::always_on_voice::emit_always_on_voice_status(&st);
                            break;
                        }
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                    continue;
                }
            };

            let new_len = sample_count
                .saturating_sub(prev_samples)
                .min(pcm_slice.len());
            let recent_is_speech = if init_final_polish_seed {
                init_final_polish_seed = false;
                // Pause-Polish already transcribed the completed opening with `large-v3-turbo`;
                // seed speech bounds from the captured window and check only the quiet tail so
                // Smart Auto-Send fires cleanly without `small.en` overwriting the polished prompt.
                first_speech_samples = Some(sample_count.saturating_sub(pcm_slice.len()));
                last_speech_samples = sample_count;
                last_whisper_speech_samples = sample_count;
                last_speech_at = Some(std::time::Instant::now());
                let tail_check = new_len.min(TAIL_QUIET_SAMPLES);
                detect_recent_dictation_speech(&pcm_slice, tail_check, stt_cfg.vad_threshold)
            } else {
                detect_recent_dictation_speech(&pcm_slice, new_len, stt_cfg.vad_threshold)
            };
            last_seen_samples = sample_count;

            if recent_is_speech {
                had_prior_speech = true;
                auto_send_suppressed_until_speech = false;
                hold_retry_at_ms = None;
                if first_speech_samples.is_none() {
                    first_speech_samples = Some(sample_count.saturating_sub(new_len));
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
                        prev_prompt_len = prev_sent.prompt.len(),
                        "standalone Ask Continue-to-Amend triggered — aborting partial stream"
                    );
                    abort_recent_auto_sent_ask(&st, &prev_sent.meta);
                    amend_prefix = Some(prev_sent.prompt.clone());
                    amend_pcm_offset = sample_count.saturating_sub(3_200);
                    last_clean_transcript.clear();
                    last_eval_speech_samples = 0;
                    last_eval_text.clear();
                    hold_retry_at_ms = None;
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
                    crate::always_on_voice::emit_always_on_voice_status(&st);
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                continue;
            }

            let tail_is_quiet = pcm_slice.len() >= TAIL_QUIET_SAMPLES
                && !detect_recent_dictation_speech(
                    &pcm_slice,
                    TAIL_QUIET_SAMPLES,
                    stt_cfg.vad_threshold,
                );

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
                    disarm_ask_hotkey.preserve_slot_for_handoff();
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
                        prompt_len = fired.prompt.len(),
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
                    if context_switched {
                        // User switched to another app/context to "Fire & Walk Away": stop the Ask
                        // mic cleanly instead of entering Continue-to-Amend (where speaking in the
                        // new app would mistakenly abort the Ask query we just sent!).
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
                        crate::always_on_voice::emit_always_on_voice_status(&st);
                        break;
                    }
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
                        meta: pre_send_card_ids,
                    });
                    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                    continue;
                }
            }

            // Skip Whisper completely while idle/silent with no new speech since the last check,
            // and evaluate Smart Auto-Send once 380ms of quiet has settled after the latest pass.
            if !seed_pass_pending && last_speech_samples <= last_whisper_speech_samples {
                if let Some(timeout_ms) = wake_word_idle_timeout_ms {
                    let idle_since = last_speech_at.unwrap_or(started_at);
                    if last_clean_transcript.trim().is_empty()
                        && !recent_is_speech
                        && auto_countdown.is_none()
                        && idle_since.elapsed().as_millis() >= timeout_ms as u128
                    {
                        tracing::info!(
                            timeout_ms,
                            "wake-word Ask HUD timed out with no follow-up question — returning to standby"
                        );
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
                        crate::always_on_voice::emit_always_on_voice_status(&st);
                        break;
                    }
                }
                let cur_auto_send = st.settings.read().stt.ask_auto_send_enabled;
                if cur_auto_send
                    && !auto_send_suppressed_until_speech
                    && auto_countdown.is_none()
                    && last_speech_samples > 0
                {
                    let silence_ms = last_speech_at
                        .map(|t| t.elapsed().as_millis() as u64)
                        .unwrap_or(0);
                    let candidate = combine_ask_amend_prompt(
                        amend_prefix.as_deref(),
                        &last_clean_transcript,
                    );
                    let has_unevaluated = !candidate.trim().is_empty()
                        && (candidate != last_eval_text
                            || last_eval_speech_samples < last_speech_samples);
                    let due_hold_retry = hold_retry_at_ms
                        .is_some_and(|target_ms| silence_ms >= target_ms)
                        && !candidate.trim().is_empty();
                    if (has_unevaluated && silence_ms >= 380) || due_hold_retry {
                        last_eval_speech_samples = last_speech_samples.max(sample_count);
                        last_eval_text = candidate.clone();
                        hold_retry_at_ms = None;
                        let base_sample = sample_count.saturating_sub(pcm_slice.len());
                        let tail_8s = dictation_core::slice_smart_turn_audio_window(
                            &pcm_slice,
                            base_sample,
                            last_speech_samples,
                        );
                        let speech_secs = first_speech_samples
                            .map(|s| sample_count.saturating_sub(s) as f32 / 16_000.0)
                            .unwrap_or(0.0);
                        let raw_eval = evaluate_ask_auto_send_turn(
                            &st,
                            tail_8s,
                            candidate.clone(),
                            target_pid,
                            target_editable,
                            speech_secs,
                            None,
                        )
                        .await;
                        let cancelled_during_eval =
                            cancel_auto_send_clone.swap(false, Ordering::SeqCst);
                        if cancelled_during_eval {
                            auto_send_suppressed_until_speech = true;
                        }
                        // Check if fresh speech arrived while Smart Turn inference was running so
                        // we never arm a stale countdown over an active continuation.
                        let fresh_speech_during_eval =
                            if !cancelled_during_eval && !stop_clone.load(Ordering::Relaxed) {
                                let audio_check = st.audio.clone();
                                let prev_s = sample_count;
                                let vad_t = stt_cfg.vad_threshold;
                                tokio::task::spawn_blocking(move || {
                                    audio_check
                                        .snapshot_pcm_16khz_window_if_ready(
                                            prev_s,
                                            0,
                                            prev_s,
                                            1_280,
                                            16_000 * 2,
                                        )
                                        .ok()
                                        .and_then(|(_, buf)| buf)
                                        .is_some_and(|new_pcm| {
                                            detect_recent_dictation_speech(
                                                &new_pcm,
                                                new_pcm.len(),
                                                vad_t,
                                            )
                                        })
                                })
                                .await
                                .unwrap_or(false)
                            } else {
                                false
                            };
                        if !cancelled_during_eval
                            && !fresh_speech_during_eval
                            && !stop_clone.load(Ordering::Relaxed)
                            && st.voice_session_gen.load(Ordering::SeqCst) == session_gen
                        {
                            let post_eval_silence_ms = last_speech_at
                                .map(|t| t.elapsed().as_millis() as u64)
                                .unwrap_or(silence_ms);
                            let eval = dictation_core::apply_sustained_silence_override(
                                raw_eval,
                                post_eval_silence_ms,
                            );
                            tracing::info!(
                                decision = ?eval.decision,
                                combined = format!("{:.2}", eval.combined_score),
                                syntactic = format!("{:.2}", eval.syntactic_score),
                                acoustic_eou = ?eval.acoustic_eou,
                                suppressed = ?eval.suppressed_reason,
                                silence_ms = post_eval_silence_ms,
                                due_hold_retry,
                                wake_word = strip_wake_word,
                                "standalone Ask Smart Turn evaluated"
                            );
                            if let dictation_core::TurnDecision::WaitMs(target_wait_ms) =
                                eval.decision
                            {
                                let remaining_ms =
                                    target_wait_ms.saturating_sub(post_eval_silence_ms).max(450);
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
                            } else {
                                hold_retry_at_ms = dictation_core::next_hold_retry_silence_ms(
                                    &eval,
                                    post_eval_silence_ms,
                                );
                            }
                        }
                    }
                }
                tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                continue;
            }

            let base_sample = sample_count.saturating_sub(pcm_slice.len());
            let effective_start = amend_pcm_offset
                .saturating_sub(base_sample)
                .min(pcm_slice.len());
            let active_slice = &pcm_slice[effective_start..];
            let whisper_start = active_slice.len().saturating_sub(PREVIEW_WINDOW_SAMPLES);
            let clipped_prefix = base_sample.saturating_add(effective_start) > amend_pcm_offset
                || whisper_start > 0;
            let pcm_window = active_slice[whisper_start..].to_vec();
            let was_seed_pass = seed_pass_pending;
            seed_pass_pending = false;
            last_whisper_speech_samples = last_speech_samples;

            let stt_res = if strip_wake_word {
                // Bias the streaming decoder with the user's configured wake word (e.g. "Bugle.")
                // so fast streaming models spell it consistently for `strip_leading_wake_word`.
                let wake_prompt = dictation_core::build_wake_word_whisper_prompt(&stt_cfg.wake_word);
                let policy = dictation_whisper_pass_policy(
                    DictationWhisperPassKind::StreamingPreview {
                        speech_preverified: true,
                    },
                    &stt_cfg,
                );
                let progress_tx = st.events_tx.clone();
                let _prio = st.enter_dictation_priority(policy.extend_priority_grace);
                transcribe_embedded_whisper_pcm_configured(
                    &stt_cfg,
                    pcm_window,
                    wake_prompt.as_deref(),
                    policy.options,
                    Some(stop_clone.clone()),
                    move |p| {
                        emit_whisper_download_progress(&progress_tx, p, true);
                    },
                )
                .await
            } else {
                run_dictation_whisper_pass(
                    &st,
                    &stt_cfg,
                    pcm_window,
                    None,
                    DictationWhisperPassKind::StreamingPreview {
                        speech_preverified: true,
                    },
                    Some(stop_clone.clone()),
                )
                .await
            };

            if stop_clone.load(Ordering::Relaxed)
                || st.voice_session_gen.load(Ordering::SeqCst) != session_gen
                || !st.audio.is_recording()
            {
                break;
            }

            if let Ok(stt) = stt_res {
                let transcript = stt.text;
                let raw_cleaned = text_pipeline.apply(transcript.trim());
                let cleaned = if strip_wake_word && amend_prefix.is_none() {
                    dictation_core::strip_leading_wake_word(&raw_cleaned, &stt_cfg.wake_word)
                } else {
                    raw_cleaned
                };
                if was_seed_pass && !cleaned.is_empty() {
                    // Ensure Smart Auto-Send evaluates promptly even when the user finished a
                    // fast one-breath wake question ("Bugle, what's this?") before handoff.
                    had_prior_speech = true;
                    if first_speech_samples.is_none() {
                        first_speech_samples =
                            Some(sample_count.saturating_sub(active_slice.len()));
                    }
                    if last_speech_samples == 0 {
                        last_speech_samples = sample_count;
                        last_whisper_speech_samples = sample_count;
                    }
                    if last_speech_at.is_none() {
                        last_speech_at = Some(std::time::Instant::now());
                    }
                }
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
                            disarm_ask_hotkey.preserve_slot_for_handoff();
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

    // Atomically install `ask_keyword_listener` (and clear `live_dictation` when hot-pivoting)
    // using the canonical lock order `(live_dictation, ask_keyword_listener)` shared with
    // `spawn_stop_voice_and_route` so a concurrent stop can never observe a zero-slot gap.
    let prev_ask_to_abort = if let Some(ref live_stop_flag) = options.handoff_from_live_stop_flag {
        let swap_result = {
            let mut live_guard = state.live_dictation.lock();
            let mut ask_guard = state.ask_keyword_listener.lock();
            if !state.is_voice_stopping_for_gen(session_gen)
                && state.voice_session_gen.load(Ordering::SeqCst) == session_gen
                && live_guard
                    .as_ref()
                    .is_some_and(|s| Arc::ptr_eq(&s.stop_flag, live_stop_flag))
            {
                let _ = live_guard.take();
                Ok(ask_guard.replace(AskKeywordListenerSession {
                    stop_flag: stop_flag.clone(),
                    cancel_auto_send_requested,
                    card_id: card_id.clone(),
                    wake_word_triggered: strip_wake_word,
                    handle,
                }))
            } else {
                Err(handle)
            }
        };
        match swap_result {
            Ok(prev) => prev,
            Err(aborted_handle) => {
                stop_flag.store(true, Ordering::Relaxed);
                aborted_handle.abort();
                state.dismiss_card(&card_id);
                return false;
            }
        }
    } else {
        let install_result = {
            let mut ask_guard = state.ask_keyword_listener.lock();
            if !state.is_voice_stopping_for_gen(session_gen)
                && state.voice_session_gen.load(Ordering::SeqCst) == session_gen
            {
                Ok(ask_guard.replace(AskKeywordListenerSession {
                    stop_flag: stop_flag.clone(),
                    cancel_auto_send_requested,
                    card_id: card_id.clone(),
                    wake_word_triggered: strip_wake_word,
                    handle,
                }))
            } else {
                Err(handle)
            }
        };
        match install_result {
            Ok(prev) => prev,
            Err(aborted_handle) => {
                stop_flag.store(true, Ordering::Relaxed);
                aborted_handle.abort();
                state.dismiss_card(&card_id);
                return false;
            }
        }
    };
    if let Some(prev) = prev_ask_to_abort {
        prev.stop_flag.store(true, Ordering::Relaxed);
        prev.handle.abort();
        state.dismiss_card(&prev.card_id);
    }
    if !state.is_voice_stopping_for_gen(session_gen)
        && state
            .ask_keyword_listener
            .lock()
            .as_ref()
            .is_some_and(|l| Arc::ptr_eq(&l.stop_flag, &stop_flag))
    {
        set_ask_send_hotkey_armed(state, true);
    }
    true
}

pub(crate) struct DismissCardGuard {
    pub(crate) state: AppState,
    pub(crate) card_id: Option<String>,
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

pub(crate) struct AtomicBoolResetGuard(pub(crate) Arc<AtomicBool>);

/// Starts a live voice dictation session targeted exclusively at the Anchor Pill's follow-up
/// text box. Never creates main HUD cards, never injects OS keystrokes into background apps,
/// and emits all voice state / streaming partials directly to the `anchor-pill` window.
pub(crate) fn start_anchor_pill_dictation(
    state: &AppState,
    app: &AppHandle,
    session_gen: u64,
    start_sample_offset: usize,
    toggled: bool,
) {
    state.claim_dictation_priority_burst();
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
        let streaming_prompt = if dictation_whisper_pass_policy(
            DictationWhisperPassKind::StreamingPreview {
                speech_preverified: true,
            },
            &stt_cfg,
        )
        .use_initial_prompt
        {
            build_active_whisper_prompt(state, &stt_cfg).0
        } else {
            None
        };

        Some(tauri::async_runtime::spawn(async move {
            let text_pipeline = dictation_core::DictationTextPipeline::new(
                stt_cfg.remove_filler_words,
                &stt_cfg.custom_vocabulary,
            );
            let mut poller = StreamingPreviewPoller::new(start_sample_offset);
            let mut last_emitted = String::new();

            tokio::time::sleep(std::time::Duration::from_millis(80)).await;

            while !stop_clone.load(Ordering::Relaxed)
                && st.voice_session_gen.load(Ordering::SeqCst) == session_gen
                && st.audio.is_recording()
            {
                let Some(pcm_window) = poll_streaming_preview_window(
                    &mut poller,
                    st.audio.clone(),
                    stt_cfg.vad_threshold,
                    false,
                )
                .await
                .and_then(|p| p.whisper_pcm)
                else {
                    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                    continue;
                };

                let stt_res = run_dictation_whisper_pass(
                    &st,
                    &stt_cfg,
                    pcm_window,
                    streaming_prompt.as_deref(),
                    DictationWhisperPassKind::StreamingPreview {
                        speech_preverified: true,
                    },
                    Some(stop_clone.clone()),
                )
                .await;

                if stop_clone.load(Ordering::Relaxed)
                    || st.voice_session_gen.load(Ordering::SeqCst) != session_gen
                    || !st.audio.is_recording()
                {
                    break;
                }

                if let Ok(stt) = stt_res {
                    let cleaned = text_pipeline.apply(stt.text.trim());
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
            // Defense-in-depth: if this loop self-terminated (e.g. session generation bumped or
            // audio stopped externally) without an explicit stopper taking `anchor_pill_dictation`,
            // clear our own slot so `is_whisper_metal_busy` and future presses aren't stuck.
            let cleared_self = {
                let mut guard = st.anchor_pill_dictation.lock();
                if guard
                    .as_ref()
                    .is_some_and(|s| Arc::ptr_eq(&s.stop_flag, &stop_clone))
                {
                    let _ = guard.take();
                    true
                } else {
                    false
                }
            };
            if cleared_self {
                crate::anchor_pill::emit_anchor_voice(
                    &app_bg,
                    &crate::anchor_pill::AnchorPillVoicePayload {
                        state: "idle".to_string(),
                        level: Some(0.0),
                        partial_text: None,
                        final_text: None,
                        message: None,
                    },
                );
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

pub(crate) fn is_prompt_bar_dictation_target_active(state: &AppState) -> bool {
    state.hud_focused.load(Ordering::Relaxed) && state.prompt_bar_focused.load(Ordering::Relaxed)
}

/// Unified recent-speech detector for Standalone Ask HUD, PromptBar, and Anchor Pill dictation.
///
/// Combines 100 ms peak-frame RMS, trailing-window DSP leveling (for low-gain USB/XLR mics at
/// ~0.001–0.007 raw RMS), and Silero VAD confirmation (so steady noisy-room fan/AC hum above
/// `0.008` RMS never stalls silence/auto-submit timers).
pub(crate) fn detect_recent_dictation_speech(
    pcm_slice: &[f32],
    recent_len: usize,
    vad_threshold: f32,
) -> bool {
    if perception::is_silero_vad_available() {
        detect_recent_dictation_speech_with_vad(
            pcm_slice,
            recent_len,
            vad_threshold,
            Some(|scan: &[f32]| {
                perception::silero_has_human_speech(
                    scan,
                    perception::DEFAULT_SILERO_SPEECH_THRESHOLD,
                    1,
                )
                .unwrap_or(true)
            }),
        )
    } else {
        detect_recent_dictation_speech_with_vad::<fn(&[f32]) -> bool>(
            pcm_slice,
            recent_len,
            vad_threshold,
            None,
        )
    }
}

pub(crate) fn emit_prompt_bar_voice(state: &AppState, payload: &PromptBarVoicePayload) {
    if let Some(app) = state.app_handle.lock().clone() {
        let _ = app.emit_to("main", "prompt-bar-voice", payload);
    }
}

/// Starts a live voice dictation session targeted exclusively at the main HUD's bottom
/// `PromptBar` chat input. Streams Whisper partials directly into the input box over Tauri IPC,
/// never injects OS keystrokes into background apps, and never steals focus back to another app.
pub(crate) fn start_prompt_bar_dictation(
    state: &AppState,
    session_gen: u64,
    start_sample_offset: usize,
    toggled: bool,
    auto_armed: bool,
) {
    state.claim_dictation_priority_burst();
    crate::prompt_routing::spawn_speculative_ask_prewarm(state);
    state
        .last_prompt_bar_session_gen
        .store(session_gen, Ordering::SeqCst);
    if let Some(prev) = state.prompt_bar_dictation.lock().take() {
        prev.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = prev.handle {
            h.abort();
        }
    }

    let stt_cfg = state.settings.read().stt.clone();
    let stop_flag = Arc::new(AtomicBool::new(false));
    let last_preview = Arc::new(Mutex::new(String::new()));
    let auto_submit_on_finish = Arc::new(AtomicBool::new(false));

    let listen_msg = if auto_armed {
        "Listening · Ask HUD (pause to send or tap ⌥Space)".to_string()
    } else if toggled {
        "Listening · Ask HUD — tap ⌥Space, click mic, or press Enter".to_string()
    } else {
        "Listening · Ask HUD — release ⌥Space or tap again to stop".to_string()
    };

    emit_prompt_bar_voice(
        state,
        &PromptBarVoicePayload {
            session_gen,
            state: "listening".to_string(),
            partial_text: None,
            final_text: None,
            auto_submit: false,
            message: Some(listen_msg.clone()),
        },
    );
    crate::work_context::dismiss_reentry_card(state);
    let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
        state: VoiceState::Listening,
        level: 0.0,
        message: Some(listen_msg),
    });

    let handle = if stt_cfg.provider == SttProviderKind::LocalWhisper {
        let stop_clone = stop_flag.clone();
        let last_preview_clone = last_preview.clone();
        let auto_submit_clone = auto_submit_on_finish.clone();
        let st = state.clone();
        let streaming_prompt = if dictation_whisper_pass_policy(
            DictationWhisperPassKind::StreamingPreview {
                speech_preverified: true,
            },
            &stt_cfg,
        )
        .use_initial_prompt
        {
            build_active_whisper_prompt(state, &stt_cfg).0
        } else {
            None
        };

        Some(tauri::async_runtime::spawn(async move {
            const AUTO_ARMED_PAUSE_MS: u64 = 1_550;
            const AUTO_ARMED_EMPTY_TIMEOUT_MS: u64 = 4_000;

            let text_pipeline = dictation_core::DictationTextPipeline::new(
                stt_cfg.remove_filler_words,
                &stt_cfg.custom_vocabulary,
            );
            let started_at = std::time::Instant::now();
            let mut poller = StreamingPreviewPoller::new(start_sample_offset);
            let mut last_speech_at = std::time::Instant::now();
            let mut last_emitted = String::new();
            let mut seed_transcribe_pending = auto_armed;
            let mut handoff_to_stop = false;

            tokio::time::sleep(std::time::Duration::from_millis(80)).await;

            while !stop_clone.load(Ordering::Relaxed)
                && st.voice_session_gen.load(Ordering::SeqCst) == session_gen
                && st.audio.is_recording()
            {
                // Always transcribe the initial VAD-promoted seed buffer once for auto-armed
                // sessions (already verified by Silero VAD + wake gate + Owner Voiceprint) so
                // soft or short utterances are never dropped before the first Whisper pass.
                let force_seed_pass = seed_transcribe_pending;
                if let Some(poll) = poll_streaming_preview_window(
                    &mut poller,
                    st.audio.clone(),
                    stt_cfg.vad_threshold,
                    force_seed_pass,
                )
                .await
                {
                    if poll.saw_speech {
                        last_speech_at = std::time::Instant::now();
                    }
                    if force_seed_pass {
                        seed_transcribe_pending = false;
                    }

                    if let Some(pcm_window) = poll.whisper_pcm {

                        let stt_res = run_dictation_whisper_pass(
                            &st,
                            &stt_cfg,
                            pcm_window,
                            streaming_prompt.as_deref(),
                            DictationWhisperPassKind::StreamingPreview {
                                speech_preverified: true,
                            },
                            Some(stop_clone.clone()),
                        )
                        .await;

                        if stop_clone.load(Ordering::Relaxed)
                            || st.voice_session_gen.load(Ordering::SeqCst) != session_gen
                            || !st.audio.is_recording()
                        {
                            break;
                        }

                        if let Ok(stt) = stt_res {
                            let cleaned = text_pipeline.apply(stt.text.trim());
                            if !is_ptt_noise(&cleaned) {
                                // Check explicit spoken send keyword (e.g., "... send it" / "... submit").
                                if let AskKeywordStripOutcome::Stripped { prompt, .. } =
                                    apply_ask_send_keyword_strip(&cleaned, &stt_cfg)
                                {
                                    if !prompt.trim().is_empty() {
                                        *last_preview_clone.lock() = prompt.clone();
                                        emit_prompt_bar_voice(
                                            &st,
                                            &PromptBarVoicePayload {
                                                session_gen,
                                                state: "listening".to_string(),
                                                partial_text: Some(prompt),
                                                final_text: None,
                                                auto_submit: false,
                                                message: Some("Sending…".to_string()),
                                            },
                                        );
                                        auto_submit_clone.store(true, Ordering::SeqCst);
                                        handoff_to_stop = true;
                                        spawn_stop_voice_and_route(st.clone());
                                        break;
                                    }
                                }

                                if cleaned != last_emitted {
                                    last_emitted = cleaned.clone();
                                    *last_preview_clone.lock() = cleaned.clone();
                                    emit_prompt_bar_voice(
                                        &st,
                                        &PromptBarVoicePayload {
                                            session_gen,
                                            state: "listening".to_string(),
                                            partial_text: Some(cleaned),
                                            final_text: None,
                                            auto_submit: false,
                                            message: None,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }

                // For hands-free Always-On sessions, auto-finalize after a natural silence pause
                // (or return silently to standby if no speech materialized).
                if auto_armed {
                    if !last_emitted.is_empty() {
                        if last_speech_at.elapsed()
                            >= std::time::Duration::from_millis(AUTO_ARMED_PAUSE_MS)
                        {
                            let should_auto_send = st.settings.read().stt.dictation_auto_submit_enabled
                                && is_prompt_bar_dictation_target_active(&st);
                            auto_submit_clone.store(should_auto_send, Ordering::SeqCst);
                            handoff_to_stop = true;
                            spawn_stop_voice_and_route(st.clone());
                            break;
                        }
                    } else if (!is_prompt_bar_dictation_target_active(&st)
                        && started_at.elapsed() >= std::time::Duration::from_millis(350))
                        || (started_at.elapsed()
                            >= std::time::Duration::from_millis(AUTO_ARMED_EMPTY_TIMEOUT_MS)
                            && last_speech_at.elapsed() >= std::time::Duration::from_millis(1_800))
                    {
                        cancel_prompt_bar_dictation(&st, true);
                        break;
                    }
                }

                tokio::time::sleep(std::time::Duration::from_millis(90)).await;
            }

            // Defense-in-depth self-cleanup ONLY when terminated without handing off to
            // `spawn_stop_voice_and_route`; otherwise clearing `prompt_bar_dictation` here
            // races the newly spawned stop task and drops it into legacy `push_to_talk`
            // (which submits directly on the backend without clearing the PromptBar input).
            let cleared_self = if handoff_to_stop {
                false
            } else {
                let mut guard = st.prompt_bar_dictation.lock();
                if guard
                    .as_ref()
                    .is_some_and(|s| Arc::ptr_eq(&s.stop_flag, &stop_clone))
                {
                    let _ = guard.take();
                    true
                } else {
                    false
                }
            };
            if cleared_self {
                emit_prompt_bar_voice(
                    &st,
                    &PromptBarVoicePayload {
                        session_gen,
                        state: "idle".to_string(),
                        partial_text: None,
                        final_text: None,
                        auto_submit: false,
                        message: None,
                    },
                );
                if st.voice_session_gen.load(Ordering::SeqCst) == session_gen {
                    let _ = st.events_tx.send(HudEvent::VoiceStateChanged {
                        state: VoiceState::Idle,
                        level: 0.0,
                        message: None,
                    });
                }
                let _ = crate::always_on_voice::emit_always_on_voice_status(&st);
            }
        }))
    } else {
        None
    };

    *state.prompt_bar_dictation.lock() = Some(PromptBarDictationSession {
        auto_armed,
        stop_flag,
        start_sample_offset,
        last_preview,
        auto_submit_on_finish,
        handle,
    });
}

/// Immediately cancels an active HUD PromptBar dictation session without submitting or writing
/// any final transcript into the chat box.
pub(crate) fn cancel_prompt_bar_dictation(state: &AppState, stop_audio: bool) {
    let session = state.prompt_bar_dictation.lock().take();
    let Some(session) = session else {
        // Even if `spawn_stop_voice_and_route` already took the session for its final Whisper
        // pass, an explicit PromptBar cancel/submit must supersede that in-flight pass so it
        // never emits a stale `finalText` back into the freshly cleared chat box.
        if stop_audio {
            let last_pb_gen = state.last_prompt_bar_session_gen.load(Ordering::SeqCst);
            if last_pb_gen > 0 && state.voice_session_gen.load(Ordering::SeqCst) == last_pb_gen {
                state.voice_session_gen.fetch_add(1, Ordering::SeqCst);
                let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                    state: VoiceState::Idle,
                    level: 0.0,
                    message: None,
                });
                let _ = crate::always_on_voice::emit_always_on_voice_status(state);
            }
        }
        return;
    };
    let cancelled_gen = state.last_prompt_bar_session_gen.load(Ordering::SeqCst);
    session.stop_flag.store(true, Ordering::Relaxed);
    if let Some(h) = session.handle {
        h.abort();
    }
    state.ptt_toggle_active.store(false, Ordering::Relaxed);
    *state.ptt_pressed_at.lock() = None;
    state.release_dictation_priority_grace();
    state.ptt_release_pending.store(false, Ordering::SeqCst);
    if stop_audio {
        let stop_gen = state.voice_session_gen.fetch_add(1, Ordering::SeqCst) + 1;
        if state.audio.is_recording() && !any_mic_consumer_active(state) {
            let st_stop = state.clone();
            tauri::async_runtime::spawn(async move {
                if st_stop.voice_session_gen.load(Ordering::SeqCst) != stop_gen
                    || any_mic_consumer_active(&st_stop)
                {
                    return;
                }
                let audio = st_stop.audio.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    let _ = audio.stop_and_take_pcm_16khz();
                })
                .await;
            });
        }
    }
    emit_prompt_bar_voice(
        state,
        &PromptBarVoicePayload {
            session_gen: cancelled_gen,
            state: "idle".to_string(),
            partial_text: None,
            final_text: None,
            auto_submit: false,
            message: None,
        },
    );
    let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
        state: VoiceState::Idle,
        level: 0.0,
        message: None,
    });
    let _ = crate::always_on_voice::emit_always_on_voice_status(state);
}

/// Returns `true` while Whisper Metal inference (mic recording, live dictation, or call mode)
/// is active so speculative Anchor Pill background LLM pre-answering yields GPU priority.
pub(crate) fn is_whisper_metal_busy(state: &AppState) -> bool {
    crate::anchor_pill::should_defer_ambient_llm_for_audio(
        state.audio.is_recording(),
        state.live_dictation.lock().is_some()
            || state.anchor_pill_dictation.lock().is_some()
            || state.prompt_bar_dictation.lock().is_some(),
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
    state.release_dictation_priority_grace();
    state.ptt_release_pending.store(false, Ordering::SeqCst);
    if stop_audio && state.audio.is_recording() {
        let stop_gen = state.voice_session_gen.fetch_add(1, Ordering::SeqCst) + 1;
        if !any_mic_consumer_active(state) {
            let st_stop = state.clone();
            tauri::async_runtime::spawn(async move {
                if st_stop.voice_session_gen.load(Ordering::SeqCst) != stop_gen
                    || any_mic_consumer_active(&st_stop)
                {
                    return;
                }
                let audio = st_stop.audio.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    let _ = audio.stop_and_take_pcm_16khz();
                })
                .await;
            });
        }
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
        || state.is_current_voice_session_stopping()
        || state.ptt_start_in_flight.load(Ordering::SeqCst)
        || state.anchor_pill_dictation.lock().is_some()
        || state.voice_flag.lock().is_some()
        || state.owner_enroll_capture_active.load(Ordering::SeqCst)
    {
        return;
    }
    let Some(app) = state.app_handle.lock().clone() else {
        return;
    };

    // Cleanly close any main HUD Ask or Live Dictation session before taking over the mic.
    abort_ask_keyword_listener(state);
    let mut was_auto_armed = false;
    if let Some(prev) = state.live_dictation.lock().take() {
        was_auto_armed = prev.auto_armed;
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

    // If the handed-off recording came from auto-armed Always-On Voice or had no active PTT
    // hold, mark it toggle-active so `⌥Space` can stop it cleanly.
    if was_auto_armed || state.ptt_pressed_at.lock().is_none() {
        state.ptt_toggle_active.store(true, Ordering::Relaxed);
    }

    // Bump generation synchronously so any duplicate focus/input-focus handoff task supersedes
    // the earlier one instead of racing on `start_anchor_pill_dictation` or orphan cleanup.
    let session_gen = state.voice_session_gen.fetch_add(1, Ordering::SeqCst) + 1;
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
            && !st.is_voice_stopping_for_gen(session_gen)
            && st.voice_session_gen.load(Ordering::SeqCst) == session_gen
            && st.anchor_pill_dictation.lock().is_none()
        {
            if crate::anchor_pill::is_dictation_target_active(&st, Some(&app)) {
                start_anchor_pill_dictation(&st, &app, session_gen, offset, toggled);
            } else {
                // Anchor Pill lost focus while snapshotting; stop the now-orphaned mic stream
                // instead of leaving CoreAudio recording with no active consumer.
                st.ptt_toggle_active.store(false, Ordering::Relaxed);
                *st.ptt_pressed_at.lock() = None;
                if st.voice_flag.lock().is_none()
                    && !st.owner_enroll_capture_active.load(Ordering::SeqCst)
                {
                    let audio = st.audio.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        let _ = audio.stop_and_take_pcm_16khz();
                    })
                    .await;
                }
                let _ = st.events_tx.send(HudEvent::VoiceStateChanged {
                    state: VoiceState::Idle,
                    level: 0.0,
                    message: None,
                });
            }
        }
    });
}

/// Starts or stops voice dictation directly from the Anchor Pill's inline Mic button.
pub(crate) async fn toggle_anchor_pill_dictation(
    state: &AppState,
    app: &AppHandle,
) -> Result<bool, String> {
    if state.voice_flag.lock().is_some()
        || state.owner_enroll_capture_active.load(Ordering::SeqCst)
    {
        return Ok(false);
    }
    // If already dictating into the Anchor Pill, stop and finalize into its text box.
    if state.anchor_pill_dictation.lock().is_some() {
        state.ptt_toggle_active.store(false, Ordering::Relaxed);
        *state.ptt_pressed_at.lock() = None;
        request_ptt_stop_or_defer(state);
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

    if state.voice_session_gen.load(Ordering::SeqCst) != my_gen {
        if !any_mic_consumer_active(state) {
            let audio = state.audio.clone();
            let _ = tokio::task::spawn_blocking(move || {
                let _ = audio.stop_and_take_pcm_16khz();
            })
            .await;
        }
        return Ok(false);
    }

    state.ptt_toggle_active.store(true, Ordering::Relaxed);
    *state.ptt_pressed_at.lock() = None;
    start_anchor_pill_dictation(state, app, my_gen, 0, true);
    Ok(!finish_ptt_start_and_check_release(state, _start_guard))
}

/// Race-free Dekker stop side paired with `finish_ptt_start_and_check_release`.
/// Guarantees that a stop arriving concurrently with `ptt_start_in_flight` clearing
/// can never be lost: either this caller triggers `spawn_stop_voice_and_route` or the
/// completing starter observes `ptt_release_pending == true` after clearing `in_flight`.
pub(crate) fn request_ptt_stop_or_defer(state: &AppState) {
    state.ptt_release_pending.store(true, Ordering::SeqCst);
    if state.ptt_start_in_flight.load(Ordering::SeqCst) {
        return;
    }
    if state.ptt_release_pending.swap(false, Ordering::SeqCst) {
        spawn_stop_voice_and_route(state.clone());
    }
}

/// Race-free Dekker starter-completion side paired with `request_ptt_stop_or_defer`.
/// Clears `ptt_start_in_flight` (`SeqCst`) BEFORE checking `ptt_release_pending`, then
/// triggers `spawn_stop_voice_and_route` if a stop was queued while start was in flight.
pub(crate) fn finish_ptt_start_and_check_release(
    state: &AppState,
    start_guard: AtomicBoolResetGuard,
) -> bool {
    drop(start_guard);
    if state.ptt_release_pending.swap(false, Ordering::SeqCst) {
        spawn_stop_voice_and_route(state.clone());
        true
    } else {
        false
    }
}

impl Drop for AtomicBoolResetGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

pub(crate) struct VoiceStoppingGuard {
    stopping_gen: Arc<AtomicU64>,
    expected_gen: u64,
}

impl VoiceStoppingGuard {
    pub(crate) fn new(stopping_gen: Arc<AtomicU64>, expected_gen: u64) -> Self {
        Self {
            stopping_gen,
            expected_gen,
        }
    }
}

impl Drop for VoiceStoppingGuard {
    fn drop(&mut self) {
        let _ = self.stopping_gen.compare_exchange(
            self.expected_gen,
            crate::VOICE_STOPPING_GEN_IDLE,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
    }
}

pub(crate) fn spawn_stop_voice_and_route(state: AppState) {
    if (state.voice_flag.lock().is_some()
        || state.owner_enroll_capture_active.load(Ordering::SeqCst))
        && state.live_dictation.lock().is_none()
        && state.anchor_pill_dictation.lock().is_none()
        && state.prompt_bar_dictation.lock().is_none()
        && state.ask_keyword_listener.lock().is_none()
    {
        return;
    }
    let session_gen = state.voice_session_gen.load(Ordering::SeqCst);
    // Deduplicate stops for the same generation (and reject stale older generations), while
    // allowing a newer rapid follow-up generation `N+1` to stop cleanly even if an older
    // generation `N` is still draining its background task handles.
    loop {
        let cur = state.voice_stopping_gen.load(Ordering::SeqCst);
        if cur == session_gen || (cur != crate::VOICE_STOPPING_GEN_IDLE && cur > session_gen) {
            return;
        }
        if state
            .voice_stopping_gen
            .compare_exchange(cur, session_gen, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            break;
        }
    }
    let stopping_guard = VoiceStoppingGuard::new(state.voice_stopping_gen.clone(), session_gen);
    let stop_triggered_at = std::time::Instant::now();
    // Take active voice session slots and signal their abort flags synchronously *before* spawning
    // so concurrent self-handoffs (e.g. wake-word hot-pivot or `DisarmAskSendHotkeyGuard::drop`)
    // cannot race in the async scheduling window and steal or strand the active session.
    // Lock `live_dictation` before `ask_keyword_listener` (matching the atomic hot-pivot swap) so
    // `spawn_stop_voice_and_route` always observes either the pre-pivot live session or the
    // post-pivot wake-word Ask listener, never a zero-slot gap.
    let (live_session, ask_listener) = {
        let mut live_guard = state.live_dictation.lock();
        let mut ask_guard = state.ask_keyword_listener.lock();
        (live_guard.take(), ask_guard.take())
    };
    let live_was_ask_mode = live_session
        .as_ref()
        .is_some_and(|s| s.ask_mode_active.load(Ordering::SeqCst));
    let live_was_auto_armed = live_session.as_ref().is_some_and(|s| s.auto_armed);
    if let Some(ref session) = live_session {
        // Immediately triggers the whisper.cpp abort callback so stale passes stop in milliseconds.
        session.stop_flag.store(true, Ordering::Relaxed);
    }
    let anchor_session = state.anchor_pill_dictation.lock().take();
    let is_anchor_session = anchor_session.is_some();
    if let Some(ref anchor) = anchor_session {
        anchor.stop_flag.store(true, Ordering::Relaxed);
    }
    let prompt_bar_session = state.prompt_bar_dictation.lock().take();
    let is_prompt_bar_session = prompt_bar_session.is_some();
    if let Some(ref pb) = prompt_bar_session {
        pb.stop_flag.store(true, Ordering::Relaxed);
    }
    let was_ask_listener = ask_listener.is_some();
    let was_wake_word_ask = ask_listener
        .as_ref()
        .is_some_and(|l| l.wake_word_triggered);
    if let Some(ref listener) = ask_listener {
        listener.stop_flag.store(true, Ordering::Relaxed);
    }
    tauri::async_runtime::spawn(async move {
        let _stopping_guard = stopping_guard;
        set_ask_send_hotkey_armed(&state, false);
        let mut ask_preview_guard = DismissCardGuard::new(
            state.clone(),
            ask_listener.as_ref().map(|l| l.card_id.clone()),
        );
        if let Some(ref listener) = ask_listener {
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
            if let Some(pb) = prompt_bar_session {
                if let Some(h) = pb.handle {
                    let _ = h.await;
                }
                emit_prompt_bar_voice(
                    &state,
                    &PromptBarVoicePayload {
                        session_gen,
                        state: "idle".to_string(),
                        partial_text: None,
                        final_text: None,
                        auto_submit: false,
                        message: None,
                    },
                );
                if state.voice_session_gen.load(Ordering::SeqCst) == session_gen {
                    let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                        state: VoiceState::Idle,
                        level: 0.0,
                        message: None,
                    });
                }
                let _ = crate::always_on_voice::emit_always_on_voice_status(&state);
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
        } else if is_prompt_bar_session {
            emit_prompt_bar_voice(
                &state,
                &PromptBarVoicePayload {
                    session_gen,
                    state: "transcribing".to_string(),
                    partial_text: None,
                    final_text: None,
                    auto_submit: false,
                    message: Some("Finishing…".to_string()),
                },
            );
            let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                state: VoiceState::Transcribing,
                level: 0.0,
                message: Some("Finishing…".to_string()),
            });
        } else {
            let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                state: VoiceState::Transcribing,
                level: 0.0,
                message: Some("Finishing transcription...".to_string()),
            });
        }

        let stt_cfg = state.settings.read().stt.clone();
        let is_local_whisper = stt_cfg.provider == SttProviderKind::LocalWhisper;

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

        // If a Voice Flag, Owner Enrollment, or newer dictation session preempted us during
        // the stop-tail sleep, never stop/steal their freshly opened microphone stream.
        if state.voice_session_gen.load(Ordering::SeqCst) != session_gen
            || state.voice_flag.lock().is_some()
            || state.owner_enroll_capture_active.load(Ordering::SeqCst)
        {
            if let Some(session) = live_session {
                let _ = session.handle.await;
                let cid = session.card_id.lock().clone();
                let typed = session.typed_text.lock().clone();
                if typed.trim().is_empty() {
                    state.dismiss_card(&cid);
                } else {
                    state.finish_card_if_streaming(&cid, HudCardStatus::Done, Some(typed));
                }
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
            }
            if let Some(pb) = prompt_bar_session {
                if let Some(h) = pb.handle {
                    let _ = h.await;
                }
                emit_prompt_bar_voice(
                    &state,
                    &PromptBarVoicePayload {
                        session_gen,
                        state: "idle".to_string(),
                        partial_text: None,
                        final_text: None,
                        auto_submit: false,
                        message: None,
                    },
                );
                let _ = crate::always_on_voice::emit_always_on_voice_status(&state);
            }
            if let Some(listener) = ask_listener {
                let _ = listener.handle.await;
            }
            return;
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
        let finished_prompt_bar = if let Some(pb) = prompt_bar_session {
            if let Some(h) = pb.handle {
                let _ = h.await;
            }
            let preview = pb.last_preview.lock().clone();
            let auto_submit = pb.auto_submit_on_finish.load(Ordering::SeqCst);
            Some((pb.start_sample_offset, preview, auto_submit))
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
                    if finished_prompt_bar.is_some() {
                        emit_prompt_bar_voice(
                            &state,
                            &PromptBarVoicePayload {
                                session_gen,
                                state: "error".to_string(),
                                partial_text: None,
                                final_text: None,
                                auto_submit: false,
                                message: Some(format!("Audio capture error: {err}")),
                            },
                        );
                        let _ = crate::always_on_voice::emit_always_on_voice_status(&state);
                    }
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
                    if finished_prompt_bar.is_some() {
                        emit_prompt_bar_voice(
                            &state,
                            &PromptBarVoicePayload {
                                session_gen,
                                state: "error".to_string(),
                                partial_text: None,
                                final_text: None,
                                auto_submit: false,
                                message: Some(format!("Audio thread error: {err}")),
                            },
                        );
                        let _ = crate::always_on_voice::emit_always_on_voice_status(&state);
                    }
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
        let text_pipeline = build_active_text_pipeline(&state, &stt_cfg, &screen_terms);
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

        struct FinalSttOutcome {
            text: String,
            ms: Option<f64>,
            timings: Option<perception::WhisperStageTimings>,
            audio_samples: usize,
            model: Option<String>,
            avg_prob: Option<f32>,
            min_prob: Option<f32>,
        }
        impl FinalSttOutcome {
            fn empty() -> Self {
                Self {
                    text: String::new(),
                    ms: None,
                    timings: None,
                    audio_samples: 0,
                    model: None,
                    avg_prob: None,
                    min_prob: None,
                }
            }

            fn from_whisper(
                text: String,
                audio_samples: usize,
                res: perception::WhisperTranscriptionResult,
            ) -> Self {
                Self {
                    text,
                    ms: Some(res.inference_ms),
                    timings: Some(res.timings),
                    audio_samples,
                    model: Some(res.model_id),
                    avg_prob: res.avg_token_prob,
                    min_prob: res.min_token_prob,
                }
            }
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
                            ..FinalSttOutcome::empty()
                        })
                    }
                    FinalAudioPlan::RunWhisper { prefix, pcm_slice } => {
                        let final_pcm = pcm_slice.to_vec();
                        let final_pcm_len = final_pcm.len();
                        if should_capture_pcm {
                            recorded_pcm = final_pcm.clone();
                        }
                        run_dictation_whisper_pass(
                            &state,
                            &stt_cfg,
                            final_pcm,
                            active_initial_prompt.as_deref(),
                            DictationWhisperPassKind::FinalStop {
                                speech_preverified: true,
                            },
                            None,
                        )
                        .await
                        .map(|res| {
                            let merged = match prefix {
                                Some(ref p) if !is_ptt_noise(&res.text) => {
                                    engine_state.merge_prefix_with_window(p, res.text.trim())
                                }
                                Some(ref p) => p.clone(),
                                None => res.text.clone(),
                            };
                            FinalSttOutcome::from_whisper(merged, final_pcm_len, res)
                        })
                    }
                }
            } else if let Some(start_offset) = finished_anchor
                .as_ref()
                .map(|(off, _)| *off)
                .or_else(|| finished_prompt_bar.as_ref().map(|(off, _, _)| *off))
            {
                let rel_start = start_offset
                    .saturating_sub(pcm_base)
                    .min(pcm_16k.len());
                let anchor_pcm = pcm_16k[rel_start..].to_vec();
                let anchor_pcm_len = anchor_pcm.len();
                if anchor_pcm.len() >= 4_000 {
                    if should_capture_pcm {
                        recorded_pcm =
                            crate::live_dictation::trim_outer_silence_slice(&anchor_pcm).to_vec();
                    }
                    run_dictation_whisper_pass(
                        &state,
                        &stt_cfg,
                        anchor_pcm,
                        active_initial_prompt.as_deref(),
                        DictationWhisperPassKind::FinalStop {
                            speech_preverified: false,
                        },
                        None,
                    )
                    .await
                    .map(|res| {
                        let text = res.text.clone();
                        FinalSttOutcome::from_whisper(text, anchor_pcm_len, res)
                    })
                } else {
                    Ok(FinalSttOutcome::empty())
                }
            } else if pcm_16k.len() >= 4_000 {
                let pcm_len = pcm_16k.len();
                if should_capture_pcm {
                    recorded_pcm =
                        crate::live_dictation::trim_outer_silence_slice(&pcm_16k).to_vec();
                }
                run_dictation_whisper_pass(
                    &state,
                    &stt_cfg,
                    pcm_16k,
                    active_initial_prompt.as_deref(),
                    DictationWhisperPassKind::FinalStop {
                        speech_preverified: false,
                    },
                    None,
                )
                .await
                .map(|res| {
                    let text = res.text.clone();
                    FinalSttOutcome::from_whisper(text, pcm_len, res)
                })
            } else {
                Ok(FinalSttOutcome::empty())
            }
        } else {
            let progress_tx = state.events_tx.clone();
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
                ..FinalSttOutcome::empty()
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
                        dictation_core::DictationStyle::Standard,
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

        // If this dictation was targeted at the main HUD's bottom PromptBar chat box, deliver the
        // final transcript straight into PromptBar over Tauri IPC (with optional auto-submit) and
        // NEVER inject OS keystrokes or steal focus back to another app.
        if let Some((_, last_preview, auto_submit_requested)) = finished_prompt_bar {
            let superseded = state.voice_session_gen.load(Ordering::SeqCst) != session_gen;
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
                            emit_prompt_bar_voice(
                                &state,
                                &PromptBarVoicePayload {
                                    session_gen,
                                    state: "idle".to_string(),
                                    partial_text: None,
                                    final_text: fallback.clone(),
                                    auto_submit: auto_submit_requested && fallback.is_some(),
                                    message: if fallback.is_none() {
                                        Some("No speech detected".to_string())
                                    } else {
                                        None
                                    },
                                },
                            );
                            let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                                state: VoiceState::Idle,
                                level: 0.0,
                                message: None,
                            });
                            let _ = crate::always_on_voice::emit_always_on_voice_status(&state);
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
                        dictation_core::DictationStyle::Standard,
                    )
                    .await
                    .map(|p| text_pipeline.apply(&p));
                    let pre_strip_text = polished_text
                        .clone()
                        .unwrap_or_else(|| cleaned_final_text.clone());

                    let (final_text, keyword_triggered) =
                        match apply_ask_send_keyword_strip(&pre_strip_text, &stt_cfg) {
                            AskKeywordStripOutcome::Stripped { prompt, .. } => (prompt, true),
                            AskKeywordStripOutcome::EmptyAfterStrip { .. } => (String::new(), false),
                            AskKeywordStripOutcome::Unchanged(t) => (t, false),
                        };
                    let should_auto_submit =
                        (auto_submit_requested || keyword_triggered) && !final_text.trim().is_empty();

                    if !superseded {
                        emit_prompt_bar_voice(
                            &state,
                            &PromptBarVoicePayload {
                                session_gen,
                                state: "idle".to_string(),
                                partial_text: None,
                                final_text: if final_text.trim().is_empty() {
                                    None
                                } else {
                                    Some(final_text.clone())
                                },
                                auto_submit: should_auto_submit,
                                message: None,
                            },
                        );
                        let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                            state: VoiceState::Idle,
                            level: 0.0,
                            message: None,
                        });
                        let _ = crate::always_on_voice::emit_always_on_voice_status(&state);
                    }

                    let dev_cfg = state.settings.read().dev_recorder.clone();
                    if effective_dev_recorder_enabled(&dev_cfg) && !final_text.trim().is_empty() {
                        let win_snap = state.focused_window.read().clone();
                        spawn_dev_utterance_recording(
                            state.clone(),
                            "prompt_bar_dictation",
                            win_snap
                                .as_ref()
                                .map(|w| w.app_name.clone())
                                .unwrap_or_else(|| shared_types::brand::APP_NAME.to_string()),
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
                        emit_prompt_bar_voice(
                            &state,
                            &PromptBarVoicePayload {
                                session_gen,
                                state: "error".to_string(),
                                partial_text: None,
                                final_text: None,
                                auto_submit: false,
                                message: Some(format!("STT failed: {err}")),
                            },
                        );
                        let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                            state: VoiceState::Error,
                            level: 0.0,
                            message: Some(format!("STT failed: {err}")),
                        });
                        let _ = crate::always_on_voice::emit_always_on_voice_status(&state);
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
                        if is_ptt_noise(&cleaned_final_text)
                            || dictation_core::should_suppress_low_confidence_ambient_start(
                                live_was_auto_armed,
                                !already_typed.trim().is_empty(),
                                &cleaned_final_text,
                                outcome.avg_prob,
                            )
                        {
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
                            dictation_core::DictationStyle::Standard,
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
                    let cleaned_final_text = text_pipeline.apply_final(&raw_final_text);
                    if is_ptt_noise(&cleaned_final_text)
                        || dictation_core::should_suppress_low_confidence_ambient_start(
                            live_was_auto_armed,
                            !already_typed.trim().is_empty(),
                            &cleaned_final_text,
                            outcome.avg_prob,
                        )
                    {
                        if !is_dictation_privacy_paused(&state) {
                            trace_recorder.lock().flush_to_disk(
                                "stop_noise",
                                &engine_state,
                                None,
                                None,
                            );
                        }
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
                        text_pipeline.style,
                    )
                    .await
                    .map(|p| text_pipeline.apply_final(&p));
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
                    let context_still_matches = window_matches_live_context(
                        state.focused_window.read().as_ref(),
                        target_context_key.as_deref(),
                        target_pid,
                    );
                    let user_interacted_during_stop =
                        has_user_interacted_since(Some(stop_triggered_at));
                    let safe_to_inject = !superseded
                        && !hud_focused_now
                        && context_still_matches
                        && !user_interacted_during_stop;

                    if safe_to_inject {
                        if let Some((backspaces, insert)) =
                            compute_safe_tail_diff(&already_typed, &final_text, MAX_FINAL_BACKSPACES)
                        {
                            let lock_chars = engine_state
                                .committed_window_prefix
                                .trim()
                                .chars()
                                .count()
                                .max(engine_state.user_edit_lock_chars);
                            let crosses_lock = lock_chars > 0
                                && backspaces > 0
                                && already_typed.chars().count().saturating_sub(backspaces)
                                    < lock_chars;
                            if (user_touched_before_stop && !already_typed.is_empty() && backspaces > 0)
                                || crosses_lock
                            {
                                tracing::debug!(
                                    backspaces,
                                    lock_chars,
                                    "skipped destructive stop-reconciliation backspaces across manual edit or committed prefix"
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

                    if let Some(final_timings) = outcome.timings {
                        let slow_final = trace_recorder.lock().record_uncommitted_slow_pass(
                            engine_state
                                .window_start_sample
                                .saturating_add(outcome.audio_samples),
                            engine_state.window_start_sample,
                            shown_model.as_deref().unwrap_or(&stt_cfg.model),
                            outcome.ms.unwrap_or(final_timings.total_ms),
                            &raw_final_text,
                            display_text.chars().count(),
                            build_pass_stage_timings(
                                "final",
                                0.0,
                                TickStageTimings::default(),
                                final_timings,
                                0.0,
                                final_timings.total_ms,
                            ),
                            "stop_final",
                        );
                        spawn_log_slow_dictation_pass(slow_final);
                    }

                    let privacy_paused_stop = is_dictation_privacy_paused(&state);
                    let flushed_stop = if privacy_paused_stop {
                        None
                    } else {
                        trace_recorder.lock().flush_to_disk(
                            "stop",
                            &engine_state,
                            Some(&final_text),
                            Some(&display_text),
                        )
                    };

                    tracing::info!(
                        app = %app_name,
                        text_len = display_text.len(),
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
                        crate::transcript_sessions::record_live_transcript_segment(&state, seg);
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
                    if !is_dictation_privacy_paused(&state) {
                        trace_recorder
                            .lock()
                            .flush_to_disk("stop_error", &engine_state, None, None);
                    }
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
                        dictation_core::DictationStyle::Standard,
                    )
                    .await
                    .map(|p| text_pipeline.apply(&p));
                    let raw_or_polished_text = polished_text
                        .clone()
                        .unwrap_or_else(|| cleaned_final_text.clone());
                    let Some(final_text) = finalize_wake_word_ask_transcript(
                        raw_or_polished_text,
                        was_wake_word_ask,
                        &stt_cfg.wake_word,
                    ) else {
                        ask_preview_guard.dismiss_now();
                        let _ = state.events_tx.send(HudEvent::VoiceStateChanged {
                            state: VoiceState::Idle,
                            level: 0.0,
                            message: None,
                        });
                        return;
                    };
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
                    let force_direct_vlm =
                        was_ask_listener || state.hud_focused.load(Ordering::Relaxed);
                    handle_completed_transcript(
                        &state,
                        final_text,
                        TranscriptSource::PushToTalk,
                        force_direct_vlm,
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

// Pure-Rust dictation policy, pacing, speech-gating, and preview-poller unit tests live in
// `crates/desktop-core/src/dictation_policy.rs` (`./scripts/cargo-fast.sh dictation`, ~1s warm).
#[cfg(test)]
mod speech_gate_tests {
    use super::{
        ask_listener_target_is_editable, can_retroactively_pivot_wake_word,
        dictation_whisper_pass_policy, finalize_wake_word_ask_transcript,
        select_untruncated_dataset_pcm, DictationWhisperPassKind, SttConfig,
        WAKE_WORD_RETROACTIVE_PIVOT_MAX_CHARS,
    };

    #[test]
    fn retroactive_wake_word_pivot_allows_short_unrolled_corrections_and_blocks_unsafe_edits() {
        // Empty input (zero-keystroke Pass 1) and short misheard opening ("Google Watch Settings").
        assert!(can_retroactively_pivot_wake_word(true, true, false, ""));
        assert!(can_retroactively_pivot_wake_word(
            true,
            true,
            false,
            "Google Watch Settings"
        ));
        // Blocked once a sentence rolls over, user edits manually, app doesn't dictate, or text is long.
        assert!(!can_retroactively_pivot_wake_word(false, true, false, "Google"));
        assert!(!can_retroactively_pivot_wake_word(true, false, false, "Google"));
        assert!(!can_retroactively_pivot_wake_word(true, true, true, "Google"));
        let too_long = "a".repeat(WAKE_WORD_RETROACTIVE_PIVOT_MAX_CHARS + 1);
        assert!(!can_retroactively_pivot_wake_word(true, true, false, &too_long));
    }

    #[test]
    fn wake_word_ask_never_suppresses_auto_send_for_editable_caret() {
        // Hot-pivoting via "Bugle, ..." while focused inside an editable input (Orca, Cursor,
        // Slack) must never pass `focused_element_editable = true` to Smart Turn auto-send.
        assert!(!ask_listener_target_is_editable(false, true, Some(true)));
        assert!(!ask_listener_target_is_editable(false, true, Some(false)));
        assert!(!ask_listener_target_is_editable(false, true, None));
        // Manual non-wake-word Ask preserves existing editable-caret suppression unless HUD is focused.
        assert!(ask_listener_target_is_editable(false, false, Some(true)));
        assert!(!ask_listener_target_is_editable(true, false, Some(true)));
        assert!(!ask_listener_target_is_editable(false, false, Some(false)));
    }

    #[test]
    fn whisper_pass_policy_desktop_adapter_honors_dual_model_detection() {
        let mut cfg = SttConfig {
            model: "large-v3-turbo-q8_0".to_string(),
            streaming_model: Some("small.en-q5_1".to_string()),
            ..SttConfig::default()
        };
        let dual = dictation_whisper_pass_policy(
            DictationWhisperPassKind::StreamingPreview {
                speech_preverified: true,
            },
            &cfg,
        );
        assert!(dual.options.use_streaming_model);
        assert!(dual.options.skip_eager_vad);
        assert!(!dual.use_initial_prompt);

        cfg.streaming_model = Some("same".to_string());
        let single = dictation_whisper_pass_policy(
            DictationWhisperPassKind::StreamingPreview {
                speech_preverified: false,
            },
            &cfg,
        );
        assert!(!single.options.skip_eager_vad);
        assert!(single.use_initial_prompt);
    }

    #[test]
    fn select_untruncated_dataset_pcm_drops_over_cap_audio_instead_of_tail_cropping() {
        let exact = vec![0.1_f32; 480_000];
        assert_eq!(
            select_untruncated_dataset_pcm(exact, 480_000).len(),
            480_000
        );

        let short = vec![0.1_f32; 16_000];
        assert_eq!(select_untruncated_dataset_pcm(short, 480_000).len(), 16_000);

        let over = vec![0.1_f32; 480_001];
        assert!(select_untruncated_dataset_pcm(over, 480_000).is_empty());
    }

    #[test]
    fn finalize_wake_word_ask_transcript_strips_prefix_and_drops_bare_wake_word() {
        assert_eq!(
            finalize_wake_word_ask_transcript(
                "Bugle, what is on my screen?".to_string(),
                true,
                "bugle",
            ),
            Some("What is on my screen?".to_string())
        );
        assert_eq!(
            finalize_wake_word_ask_transcript("Hey Bugle.".to_string(), true, "bugle"),
            None
        );
        // Non-wake-word Ask / PTT sessions keep the text untouched even if it starts with the word.
        assert_eq!(
            finalize_wake_word_ask_transcript(
                "Bugle, check this log".to_string(),
                false,
                "bugle",
            ),
            Some("Bugle, check this log".to_string())
        );
    }
}
