pub mod diarization;
pub mod dsp;
pub mod engine;
pub mod record;
pub mod text_pipeline;

pub use text_pipeline::{
    extract_canonical_terms, match_trailing_send_keyword, parse_vocabulary_entry,
    primary_send_keyword, remove_filler_words, DictationTextPipeline, TrailingKeywordMatch,
    VocabEntry,
};

pub use diarization::{
    compute_kaldi_fbank_80, cosine_similarity, diarize_timed_turns, estimate_active_speech_secs,
    l2_normalize, AcousticVoiceprintEmbedder, DiarizedTurn, SavedVoiceprint, SpeakerAssignment,
    SpeakerCluster, SpeakerClusterer, SpeakerEmbedder, SpeakerTalkStat, TimedTextSegment,
    ACOUSTIC_EMBEDDING_DIM, KALDI_FBANK_BINS,
};
pub use dsp::{compute_rms, dedup_overlap_prefix, process_mic_pcm, HighPass16k};
pub use engine::*;
pub use record::{
    effective_mic_vad_threshold, is_record_stt_noise, normalize_record_tokens,
    sanitize_pcm_in_place, sanitize_sample, CallSessionState, CallSessionTracker,
    EchoDeduplicator, RecordAudioChunker, RecordVadEvent, RecordVadStateMachine, RecoveryAction,
    SegmentDisposition, StreamRecoveryPolicy,
};
