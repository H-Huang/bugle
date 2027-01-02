pub mod auto_submit;
pub mod context_bias;
pub mod dsp;
pub mod engine;
pub mod hallucination;
pub mod nemo_mel;
pub mod session;
pub mod text_pipeline;
pub mod turn_detector;
pub mod voiceprint;
pub mod wake_word;

pub use auto_submit::{
    default_auto_submit_apps, detect_voice_flag_phrase, plan_external_keyword_strip,
    plan_switch_submit_dispatch, resolve_dictation_submit_policy,
    resolve_dictation_submit_policy_with_adapter, AdapterSubmitHint, DictationSubmitPolicy,
    DictationSubmitResolution, SubmitKeyKind, SwitchSubmitDispatch, VoiceFlagPhraseMatch,
};
pub use context_bias::{
    extract_context_bias_terms, BpeTokenizer, ContextBiasConfig, ContextBiasTrie,
    DEFAULT_MAX_BIAS_TERMS,
};
pub use dsp::{
    compute_rms, dedup_overlap_prefix, finish_process_mic_pcm_from_hpf, process_mic_pcm,
    process_mic_pcm_with_tracker, sanitize_pcm_in_place, sanitize_sample, CachedHpfSnapshot,
    HighPass16k, MicLevelTracker, StreamingHpfWindowCache,
};
pub use engine::*;
pub use hallucination::{
    active_speech_frame_stats, dedup_whisper_repetitions,
    dedup_whisper_repetitions_for_confidence, extract_prompt_term_set, is_hallucinated_blank,
    is_gibberish_syllable_token, is_known_silence_outro_hallucination,
    is_non_speech_vocalization_token, is_prompt_echo_hallucination, is_repetition_hallucination,
    is_short_noise_filler_hallucination, is_stt_noise_with_profile,
    is_unambiguous_youtube_outro_hallucination, sanitize_timed_segments_for_repetitions,
    sanitize_timed_segments_for_repetitions_with_confidence, should_drop_decode_loop_segment,
    should_drop_decode_loop_segment_with_speech_confirmation,
    should_drop_low_confidence_hallucination, should_drop_standalone_outro_segment,
    strip_trailing_hallucinated_outro, text_compression_ratio, SttNoiseProfile,
};
pub use nemo_mel::{
    argmax_f32, extract_nemo_128_mel_features, softmax_prob_at_with_boost,
    transpose_encoder_frames_into, NEMO_FRAME_MS, NEMO_HOP_LENGTH, NEMO_N_MELS,
    NEMO_SUBSAMPLING_FACTOR,
};
pub use session::{
    AskAmendWindow, AskAutoSendCountdown, AutoSubmitStateMachine, ClearedCountdowns,
    ExternalAutoSubmitCountdown, HudFocusedExternalAction, PendingAskKeywordConfirm,
    PendingExternalKeywordConfirm, ASK_AUTO_SEND_AMEND_WINDOW_MS,
    COUNTDOWN_CANCEL_IMMEDIATE_SAMPLES, COUNTDOWN_CANCEL_SPEECH_TICKS, KEYWORD_QUIET_TAIL_SAMPLES,
    SWITCH_GESTURE_GRACE_MS,
};
pub use text_pipeline::{
    apply_dictation_style, collapse_spoken_disfluencies, extract_canonical_terms,
    extract_focused_correction_window, extract_safe_correction_aliases,
    format_send_keyword_options, is_common_english_word, is_missing_space_edit_typo,
    is_safe_learned_alias, match_trailing_send_keyword, parse_vocabulary_entry,
    primary_send_keyword, remove_filler_words, DictationStyle, DictationTextPipeline,
    TrailingKeywordMatch, VocabEntry,
};
pub use turn_detector::{
    ambient_idle_standby_discard_reason, apply_sustained_silence_override,
    auto_submit_accidental_guard_reason, compute_adaptive_turn_score,
    external_dictation_countdown_ms, external_dictation_remaining_ms,
    external_dictation_remaining_ms_with_bias,
    extract_smart_turn_mel_features, has_mid_sentence_restart, is_filler_or_empty,
    next_hold_retry_silence_ms, plan_streaming_terminal_punct_flush,
    plan_streaming_terminal_punct_flush_for_style,
    should_suppress_low_confidence_ambient_start, slice_smart_turn_audio_window,
    streaming_terminal_punct_suffix, switch_submit_fallback_score, syntactic_closure_score,
    transcript_with_streaming_terminal_punct, TurnContextSignals, TurnDecision, TurnEvaluation,
    AUTO_ARMED_EMPTY_START_MIN_TOKEN_PROB, AUTO_ARMED_MIN_TOKEN_PROB, BREATHING_ROOM_WAIT_MS,
    EXTERNAL_BREATHING_ROOM_WAIT_MS, EXTERNAL_FAST_SEND_WAIT_MS, EXTERNAL_MIN_COUNTDOWN_MS,
    FALLBACK_BREATHING_ROOM_WAIT_MS, FALLBACK_FAST_SEND_WAIT_MS, FAST_SEND_WAIT_MS,
    SMART_TURN_N_FRAMES, SMART_TURN_N_MELS, SMART_TURN_SAMPLE_RATE,
    SMART_TURN_TRAILING_SILENCE_SAMPLES, SMART_TURN_WINDOW_SAMPLES,
    SUSTAINED_SILENCE_DECLARATIVE_MIN_SYNTACTIC, SUSTAINED_SILENCE_DECLARATIVE_OVERRIDE_MS,
    SUSTAINED_SILENCE_MIN_SYNTACTIC, SUSTAINED_SILENCE_OVERRIDE_MS,
};
pub use voiceprint::{
    compute_kaldi_fbank_80, cosine_similarity, estimate_active_speech_secs, l2_normalize,
    merge_voiceprint_centroid, verify_owner_embedding, AcousticVoiceprintEmbedder,
    OwnerVerifyOutcome, SavedVoiceprint, SpeakerEmbedder, ACOUSTIC_EMBEDDING_DIM,
    DEFAULT_OWNER_VOICE_LOCK_THRESHOLD, KALDI_FBANK_BINS, OWNER_VERIFY_MIN_SAMPLES,
    OWNER_VOICEPRINT_ID, OWNER_VOICEPRINT_NAME,
};
pub use wake_word::{
    build_wake_word_whisper_prompt, match_leading_wake_word, parse_wake_word_variants,
    strip_leading_wake_word, WakeWordMatch, DEFAULT_WAKE_WORD,
};
