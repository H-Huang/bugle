pub mod auto_submit;
pub mod diarization;
pub mod dsp;
pub mod engine;
pub mod record;
pub mod text_pipeline;
pub mod turn_detector;

pub use auto_submit::{
    default_auto_submit_apps, detect_voice_flag_phrase, plan_external_keyword_strip,
    resolve_dictation_submit_policy, resolve_dictation_submit_policy_with_adapter,
    AdapterSubmitHint, DictationSubmitPolicy, DictationSubmitResolution, SubmitKeyKind,
    VoiceFlagPhraseMatch,
};

pub use turn_detector::{
    apply_sustained_silence_override, auto_submit_accidental_guard_reason,
    compute_adaptive_turn_score, external_dictation_countdown_ms, external_dictation_remaining_ms,
    extract_smart_turn_mel_features, has_mid_sentence_restart, is_filler_or_empty,
    next_hold_retry_silence_ms, slice_smart_turn_audio_window, syntactic_closure_score,
    TurnContextSignals, TurnDecision, TurnEvaluation, AUTO_ARMED_MIN_TOKEN_PROB,
    BREATHING_ROOM_WAIT_MS, EXTERNAL_BREATHING_ROOM_WAIT_MS, EXTERNAL_FAST_SEND_WAIT_MS,
    EXTERNAL_MIN_COUNTDOWN_MS, FALLBACK_BREATHING_ROOM_WAIT_MS, FALLBACK_FAST_SEND_WAIT_MS,
    FAST_SEND_WAIT_MS, SMART_TURN_N_FRAMES, SMART_TURN_N_MELS, SMART_TURN_SAMPLE_RATE,
    SMART_TURN_TRAILING_SILENCE_SAMPLES, SMART_TURN_WINDOW_SAMPLES,
    SUSTAINED_SILENCE_DECLARATIVE_MIN_SYNTACTIC, SUSTAINED_SILENCE_DECLARATIVE_OVERRIDE_MS,
    SUSTAINED_SILENCE_MIN_SYNTACTIC, SUSTAINED_SILENCE_OVERRIDE_MS,
};

pub use text_pipeline::{
    extract_canonical_terms, match_trailing_send_keyword, parse_vocabulary_entry,
    primary_send_keyword, remove_filler_words, DictationTextPipeline, TrailingKeywordMatch,
    VocabEntry,
};

pub use diarization::{
    compute_kaldi_fbank_80, cosine_similarity, diarize_timed_turns, estimate_active_speech_secs,
    l2_normalize, merge_voiceprint_centroid, verify_owner_embedding, AcousticVoiceprintEmbedder,
    DiarizedTurn, OwnerVerifyOutcome, SavedVoiceprint, SpeakerAssignment, SpeakerCluster,
    SpeakerClusterer, SpeakerEmbedder, SpeakerTalkStat, TimedTextSegment, ACOUSTIC_EMBEDDING_DIM,
    DEFAULT_OWNER_VOICE_LOCK_THRESHOLD, KALDI_FBANK_BINS, OWNER_VERIFY_MIN_SAMPLES,
    OWNER_VOICEPRINT_ID, OWNER_VOICEPRINT_NAME,
};
pub use dsp::{
    compute_rms, dedup_overlap_prefix, process_mic_pcm, process_mic_pcm_with_tracker, HighPass16k,
    MicLevelTracker,
};
pub use engine::*;
pub use record::{
    effective_mic_vad_threshold, is_record_stt_noise, normalize_record_tokens,
    sanitize_pcm_in_place, sanitize_sample, CallInterimStabilizer, CallSessionState,
    CallSessionTracker, EchoDeduplicator, RecordAudioChunker, RecordVadEvent,
    RecordVadStateMachine, RecoveryAction, SegmentDisposition, StreamRecoveryPolicy,
};
