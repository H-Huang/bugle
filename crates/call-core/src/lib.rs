//! Pure-Rust call-recording and multi-speaker diarization primitives.
//!
//! Separated from [`dictation_core`] so live dictation stays strictly focused on
//! voice typing, while Record Mode / Call Copilot audio chunking, echo
//! deduplication, stream recovery, interim stabilization, and multi-speaker
//! clustering live in their own zero-third-party-dependency crate.

pub mod diarization;
pub mod record;

pub use diarization::{
    diarize_timed_turns, DiarizedTurn, SpeakerAssignment, SpeakerCluster, SpeakerClusterer,
    SpeakerTalkStat, TimedTextSegment,
};
pub use dictation_core::dsp::{sanitize_pcm_in_place, sanitize_sample};
pub use dictation_core::voiceprint::{
    compute_kaldi_fbank_80, cosine_similarity, estimate_active_speech_secs, l2_normalize,
    merge_voiceprint_centroid, verify_owner_embedding, AcousticVoiceprintEmbedder,
    OwnerVerifyOutcome, SavedVoiceprint, SpeakerEmbedder, ACOUSTIC_EMBEDDING_DIM,
    DEFAULT_OWNER_VOICE_LOCK_THRESHOLD, KALDI_FBANK_BINS, OWNER_VERIFY_MIN_SAMPLES,
    OWNER_VOICEPRINT_ID, OWNER_VOICEPRINT_NAME,
};
pub use record::{
    effective_mic_vad_threshold, is_record_stt_noise, normalize_record_tokens,
    CallInterimStabilizer, CallSessionState, CallSessionTracker, EchoDeduplicator,
    RecordAudioChunker, RecordVadEvent, RecordVadStateMachine, RecoveryAction, SegmentDisposition,
    StreamRecoveryPolicy,
};
