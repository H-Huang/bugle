//! Thin host adapter around the zero-dependency `dictation-core` crate, wiring `perception`'s
//! neural Silero VAD backend into `LiveDictationEngine` while keeping inner-loop unit tests in
//! `dictation-core` fast (<0.5 s rebuild + run).

pub use dictation_core::engine::*;

fn perception_silero_bounds(
    pcm: &[f32],
    min_rel_sample: usize,
    min_frames: usize,
) -> Option<Option<(usize, usize)>> {
    let analysis = perception::analyze_silero_vad_speech(pcm)?;
    Some(analysis.speech_sample_bounds_from(
        min_rel_sample,
        perception::DEFAULT_SILERO_SPEECH_THRESHOLD,
        min_frames,
    ))
}

fn perception_silero_has_speech(pcm: &[f32], min_frames: usize) -> Option<bool> {
    perception::silero_has_human_speech(
        pcm,
        perception::DEFAULT_SILERO_SPEECH_THRESHOLD,
        min_frames,
    )
}

/// Returns the Silero VAD backend backed by `perception`.
pub fn perception_vad_backend() -> VadBackend {
    VadBackend {
        is_available: perception::is_silero_vad_available,
        speech_sample_bounds_from: perception_silero_bounds,
        has_human_speech: perception_silero_has_speech,
    }
}

/// Registers `perception`'s Silero VAD backend as the process-wide default for `LiveDictationEngine`.
pub fn register_perception_vad() {
    register_default_vad_backend(perception_vad_backend());
}
