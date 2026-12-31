use crate::dsp::dedup_overlap_prefix;

/// Function signature for neural VAD speech-bound detection:
/// `Ok/Some(Some((start, end)))` = speech detected, `Some(None)` = no speech, `None` = backend unavailable.
pub type SpeechSampleBoundsFn =
    fn(pcm: &[f32], min_rel_sample: usize, min_frames: usize) -> Option<Option<(usize, usize)>>;

/// Optional neural VAD backend (e.g. Silero VAD) injected by host crates so `dictation-core`
/// stays zero-dependency for sub-second inner-loop unit-test rebuilds.
#[derive(Debug, Clone, Copy)]
pub struct VadBackend {
    pub is_available: fn() -> bool,
    pub speech_sample_bounds_from: SpeechSampleBoundsFn,
    pub has_human_speech: fn(pcm: &[f32], min_frames: usize) -> Option<bool>,
}

static DEFAULT_VAD_BACKEND: std::sync::OnceLock<VadBackend> = std::sync::OnceLock::new();

pub fn register_default_vad_backend(backend: VadBackend) {
    let _ = DEFAULT_VAD_BACKEND.set(backend);
}

pub fn default_vad_backend() -> Option<VadBackend> {
    DEFAULT_VAD_BACKEND.get().copied()
}

pub const LIVE_WINDOW_ROLLOVER_SAMPLES: usize = 16_000 * 16; // 16s per Whisper window (keeps autoregressive decode fast & well under 30s ctx)
pub const LIVE_WINDOW_OVERLAP_SAMPLES: usize = 16_000 * 5; // 5s overlap so fast speech never drops uncommitted words
pub const MAX_ROLLOVER_CARRYOVER_SAMPLES: usize = 16_000 * 10; // cap carry-over when lagged typing pulls overlap earlier
pub const MIN_LIVE_WINDOW_SAMPLES: usize = 4_000; // 250ms minimum speech window
pub const MAX_LIVE_BACKSPACES: usize = 20;
pub const MAX_LIVE_SINGLE_WORD_BACKSPACES: usize = 40;
/// Minimum live backspace span that counts as a deep interior rewrite (past the active trailing
/// word) and arms `live_rewrite_lock_chars` over the rewritten word so an oscillating ASR pair
/// (e.g. `"LM"` <-> `"LLM"`, `"kinda"` <-> `"kind of"`, `"APIG"` <-> `"APIQ"`) can be repaired
/// at most once during live streaming rather than thrashing back and forth on every pass.
pub const LIVE_REWRITE_LOCK_MIN_BACKSPACES: usize = 8;
pub const MAX_FINAL_BACKSPACES: usize = 40;
pub const MAX_FINAL_SINGLE_WORD_BACKSPACES: usize = 48;
/// Upper bound for primary-model (`pause_polish` / final stop) in-clause repair when streaming
/// `small.en` misheard a multi-word opening span (`>= 2` words) or interior word inside an
/// uncompleted clause while `>= 4` words and `>= 50%` of the clause still match in order.
/// Still strictly bounded by `locked_prefix_chars` so completed sentences (`. `, `? `, `! `)
/// are never crossed.
pub const MAX_FINAL_CLAUSE_BACKSPACES: usize = 140;

/// Minimum audio after speech onset before firing Pass #1 (350ms), preventing wasted GPU passes
/// on 50ms keypress/breath plosives (e.g. "10.", "you", "").
pub const MIN_SPEECH_AFTER_ONSET_SAMPLES: usize = 5_600;
/// Pre-roll preserved before speech onset when trimming dead leading silence (200ms).
pub const LEADING_SILENCE_PREROLL_SAMPLES: usize = 3_200;
/// Leading LSTM warmup context (256ms = 8 Silero frames) before speech onset, when ambient
/// room audio gives Silero's cold-started LSTM clean silence-to-speech contrast.
pub const SILERO_PRE_ONSET_WARMUP_SAMPLES: usize = 4_096;
/// Leading LSTM warmup context (4.096s = 128 Silero frames) once speech onset is active.
/// `whisper_vad_detect_speech` resets Silero's LSTM hidden/cell state on every call; a 256ms
/// cold-start slice inside a sustained vowel/continuant or quiet close-mic phrase collapses
/// probabilities (~0.98 -> 0.00–0.15), freezing `last_speech_sample` early and causing false
/// mid-word pause-boundary rollovers. 4.096s restores full-stream accuracy (~9ms on 1 CPU
/// thread, fused to 1 call/tick via `cached_tail_silero` and skipped on dead silence).
pub const SILERO_ACTIVE_WARMUP_SAMPLES: usize = 65_536;
/// Trim leading silence only when >= 600ms of silence precedes speech onset.
pub const MIN_TRIM_LEADING_SILENCE_SAMPLES: usize = 9_600;
/// Post-roll preserved after the last active speech frame when trimming dead trailing silence (450ms).
pub const TRAILING_SILENCE_POSTROLL_SAMPLES: usize = 7_200;
/// Trim trailing silence on final polish only when >= 600ms of silence trails the last speech frame
/// (prevents `large-v3-turbo` from hallucinating "Thank you." on 2-4s of dead post-speech room noise).
pub const MIN_TRIM_TRAILING_SILENCE_SAMPLES: usize = 9_600;
/// Newly arrived audio below this peak + RMS after the transcript has stabilized is treated as an
/// idle silent pause, skipping redundant Whisper GPU passes so speech resume wakes up immediately.
pub const IDLE_SILENCE_PEAK: f32 = 0.015;
pub const IDLE_SILENCE_RMS: f32 = 0.005;
/// 20ms frame thresholds used to distinguish real human speech frames from keyboard/mouse clicks,
/// desk thumps, breaths, or room-fan noise when dictation is left always on.
pub const SPEECH_FRAME_SAMPLES: usize = 320; // 20ms at 16kHz
pub const SPEECH_FRAME_PEAK: f32 = 0.024;
pub const SPEECH_FRAME_RMS: f32 = 0.008;
/// Minimum consecutive active 20ms frames (60ms) required to treat audio as sustained human speech
/// rather than a 20–40ms keyboard keypress, mouse click, or desk bump.
pub const MIN_SUSTAINED_SPEECH_FRAMES: usize = 3;
/// Minimum total active 20ms speech frames (80ms) required inside an onset or post-pause resume
/// window before rolling and waking Whisper.
pub const MIN_WINDOW_SPEECH_FRAMES: usize = 4;
/// Silent pause duration (3.0s) after which resuming speech rolls to a fresh Whisper window
/// when the active window is still short (< 12s), keeping natural 1.5–2.8s mid-sentence thinking
/// pauses inside one continuous Whisper context (preventing random mid-sentence capitals and
/// clipped words like "c-o-l-i | M-A | Off | So").
pub const PAUSE_ROLLOVER_SILENCE_SAMPLES: usize = 48_000;
/// Shorter pause rollover threshold (2.0s) once the active window is already >= 10s long,
/// so long dictations roll cleanly at natural sentence breaks before hitting the 16s continuous limit.
pub const LONG_WINDOW_PAUSE_ROLLOVER_SAMPLES: usize = 32_000;
pub const PAUSE_ROLLOVER_LONG_WINDOW_THRESHOLD: usize = 16_000 * 10;
/// Fast sentence-boundary pause rollover threshold (1.2s) once the active window is >= 8s long
/// AND the committed transcript already ends on terminal punctuation (`.`, `?`, `!`). Rolling
/// right after a completed sentence keeps the active Whisper window short (fast ~100–200ms passes)
/// without ever splitting a mid-sentence thinking pause.
pub const SENTENCE_PAUSE_ROLLOVER_SILENCE_SAMPLES: usize = 19_200;
pub const SENTENCE_PAUSE_ROLLOVER_MIN_WINDOW_SAMPLES: usize = 16_000 * 8;
/// Active mid-sentence continuation window (2.5s after last speech) during which softer spoken
/// syllables (e.g. close-mic soft speakers at peak 0.015–0.022, RMS 0.005–0.009) keep the window
/// awake and update `last_speech_sample` so soft words are never cut off mid-sentence.
pub const MID_SENTENCE_CONTINUATION_SAMPLES: usize = 40_000;
/// Minimum audio after speech resumes post-pause before firing the first pass on the new window (250ms).
pub const MIN_SPEECH_AFTER_RESUME_SAMPLES: usize = 4_000;
/// Idle silence duration (800ms after last speech frame) after which always-on dual-model
/// dictation runs a single primary-model (`large-v3-turbo`, beam=3) pause-polish pass while the
/// streaming model is parked asleep.
pub const PAUSE_POLISH_SILENCE_SAMPLES: usize = 12_800;
/// Maximum silence after `last_speech_sample` (1.8 s at 16 kHz) during which Smart Turn defers
/// starting a timed auto-submit countdown while waiting for an eligible dual-model `pause_polish`
/// pass to finish. Bounds deferral so a noisy room that prevents streaming from parking can never
/// stall auto-submit indefinitely.
pub const PAUSE_POLISH_DEFER_MAX_SILENCE_SAMPLES: usize = PAUSE_POLISH_SILENCE_SAMPLES + 16_000;

/// Computes `(peak, rms)` amplitude of a 16kHz mono PCM slice.
pub fn pcm_peak_and_rms(pcm: &[f32]) -> (f32, f32) {
    if pcm.is_empty() {
        return (0.0, 0.0);
    }
    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    for &s in pcm {
        let s = if s.is_finite() { s } else { 0.0 };
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += (s as f64) * (s as f64);
    }
    let rms = (sum_sq / pcm.len() as f64).sqrt() as f32;
    (peak, rms)
}

/// Counts total 20ms frames in `pcm` that cross the speech energy threshold.
pub fn count_active_speech_frames(pcm: &[f32]) -> usize {
    let mut count = 0usize;
    let mut offset = 0usize;
    while offset < pcm.len() {
        let end = (offset + SPEECH_FRAME_SAMPLES).min(pcm.len());
        let (peak, rms) = pcm_peak_and_rms(&pcm[offset..end]);
        if peak >= SPEECH_FRAME_PEAK && rms >= SPEECH_FRAME_RMS {
            count += 1;
        }
        offset = end;
    }
    count
}

fn scan_consecutive_speech_bounds(
    pcm: &[f32],
    base_offset: usize,
    peak_thold: f32,
    rms_thold: f32,
    min_consecutive: usize,
) -> Option<(usize, usize)> {
    let mut first: Option<usize> = None;
    let mut last: usize = 0;
    let mut run_len = 0usize;
    let mut run_start = 0usize;
    let mut offset = 0usize;
    while offset < pcm.len() {
        let end = (offset + SPEECH_FRAME_SAMPLES).min(pcm.len());
        let (peak, rms) = pcm_peak_and_rms(&pcm[offset..end]);
        if peak >= peak_thold && rms >= rms_thold {
            if run_len == 0 {
                run_start = base_offset + offset;
            }
            run_len += 1;
            if run_len >= min_consecutive {
                if first.is_none() {
                    first = Some(run_start);
                }
                last = base_offset + end;
            }
        } else {
            run_len = 0;
        }
        offset = end;
    }
    first.map(|f| (f, last))
}

/// Returns the first sample index where sustained 20ms-frame speech onset begins
/// (requiring >= 60ms of consecutive active speech frames so isolated keyboard/mouse clicks,
/// breaths, and room-fan noise never wake up Whisper during always-on dictation).
pub fn find_speech_onset_sample(pcm_16k: &[f32]) -> Option<usize> {
    if let Some((first, _)) = scan_consecutive_speech_bounds(
        pcm_16k,
        0,
        SPEECH_FRAME_PEAK,
        SPEECH_FRAME_RMS,
        MIN_SUSTAINED_SPEECH_FRAMES,
    ) {
        return Some(first);
    }
    // Gentle fallback for unusually quiet microphones: requires >= 100ms (5 consecutive frames)
    // so room noise and impulses still never trigger.
    if pcm_16k.len() >= 16_000 {
        if let Some((first, _)) = scan_consecutive_speech_bounds(pcm_16k, 0, 0.016, 0.005, 5) {
            return Some(first);
        }
    }
    None
}

/// Trims dead leading silence (>= 600ms) while preserving 200ms pre-roll before speech onset.
pub fn trim_leading_silence_slice(pcm_16k: &[f32]) -> &[f32] {
    if let Some(onset) = find_speech_onset_sample(pcm_16k) {
        if onset >= MIN_TRIM_LEADING_SILENCE_SAMPLES {
            let start = onset.saturating_sub(LEADING_SILENCE_PREROLL_SAMPLES);
            return &pcm_16k[start..];
        }
    }
    pcm_16k
}

/// Trims dead trailing silence (>= 600ms after the last active 20ms speech frame) while keeping
/// 350ms of natural decay post-roll so final Whisper passes don't hallucinate "Thank you." on
/// long pauses before the user taps `⌥Space` to stop.
pub fn trim_trailing_silence_slice(pcm_16k: &[f32]) -> &[f32] {
    if let Some((_, last_speech)) = scan_speech_frame_bounds(pcm_16k, 0) {
        if pcm_16k.len().saturating_sub(last_speech) >= MIN_TRIM_TRAILING_SILENCE_SAMPLES {
            let end = (last_speech + TRAILING_SILENCE_POSTROLL_SAMPLES).min(pcm_16k.len());
            if end >= MIN_LIVE_WINDOW_SAMPLES {
                return &pcm_16k[..end];
            }
        }
    }
    pcm_16k
}

/// Trims both dead leading and dead trailing silence for final-pass Whisper polishing.
pub fn trim_outer_silence_slice(pcm_16k: &[f32]) -> &[f32] {
    trim_trailing_silence_slice(trim_leading_silence_slice(pcm_16k))
}

pub fn is_ptt_noise(text: &str) -> bool {
    crate::hallucination::is_stt_noise_with_profile(
        text,
        crate::hallucination::SttNoiseProfile::LiveDictation,
    )
}

pub fn normalize_stream_word(word: &str) -> String {
    word.trim_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '"' | '\''))
        .to_lowercase()
}

/// Rejects backward anchors (`candidate_end < target_end`) whose proposed suffix
/// `proposed_norm[candidate_end..]` repeats words already typed inside the skipped region
/// `already_norm[candidate_end..target_end]`. Legitimate backward anchors occur when an
/// earlier section shrank (e.g. filler removal), leaving genuinely new words after the anchor;
/// false matches on an earlier occurrence of a repeated phrase (e.g. `"you know"`, `"and then"`,
/// `"what do"`) immediately echo the skipped clause.
fn would_rewind_duplicate_skipped_words(
    already_norm: &[String],
    proposed_norm: &[String],
    candidate_end: usize,
    target_end: usize,
) -> bool {
    if candidate_end >= target_end || candidate_end >= proposed_norm.len() {
        return false;
    }
    let skipped = &already_norm[candidate_end..target_end.min(already_norm.len())];
    let proposed = &proposed_norm[candidate_end..];
    if skipped.is_empty() || proposed.is_empty() {
        return false;
    }
    // 1. Immediate continuation echo: first appended word matches first skipped word.
    if skipped.len() >= 2 && !skipped[0].is_empty() && proposed[0] == skipped[0] {
        return true;
    }
    let lookahead_len = proposed.len().min(skipped.len() + 4);
    let proposed_window = &proposed[..lookahead_len];
    // 2. Shared consecutive 2-word bigram between skipped span and proposed suffix.
    if skipped.len() >= 2 && proposed_window.len() >= 2 {
        for sw in skipped.windows(2) {
            if sw[0].is_empty() || sw[1].is_empty() {
                continue;
            }
            if proposed_window.windows(2).any(|pw| pw == sw) {
                return true;
            }
        }
    }
    // 3. >= 50% ordered word overlap across >= 3 skipped words.
    if skipped.len() >= 3 {
        let mut matched = 0usize;
        let mut non_empty = 0usize;
        let mut p_idx = 0usize;
        for sw in skipped {
            if sw.is_empty() {
                continue;
            }
            non_empty += 1;
            if let Some(rel) = proposed_window[p_idx..].iter().position(|pw| pw == sw) {
                matched += 1;
                p_idx += rel + 1;
            }
        }
        if non_empty >= 3 && matched * 2 >= non_empty {
            return true;
        }
    }
    false
}

/// Computes the stabilized target string that should currently be present in the focused app's
/// text box during live streaming dictation.
///
/// - Only advances or revises across words that agreed across two consecutive Whisper passes.
/// - Holds back 1 trailing word while actively speaking (`!allow_pause_commit`) so half-heard words don't flicker.
/// - Never shrinks below `already_typed`'s word count on a momentary mid-sentence disagreement (waits 1 pass
///   for agreement to catch up instead of erasing prematurely), unless the entire utterance stabilized shorter on a pause.
pub fn compute_live_target_text(
    prev_text: &str,
    curr_text: &str,
    already_typed: &str,
    allow_pause_commit: bool,
) -> Option<String> {
    let prev_words: Vec<&str> = prev_text.split_whitespace().collect();
    let curr_words: Vec<&str> = curr_text.split_whitespace().collect();
    if prev_words.is_empty() || curr_words.is_empty() {
        return None;
    }

    let prev_norm: Vec<String> = prev_words.iter().map(|w| normalize_stream_word(w)).collect();
    let curr_norm: Vec<String> = curr_words.iter().map(|w| normalize_stream_word(w)).collect();

    let mut agreed = 0usize;
    let max_cmp = prev_norm.len().min(curr_norm.len());
    while agreed < max_cmp {
        let same_word = if !prev_norm[agreed].is_empty() {
            prev_norm[agreed] == curr_norm[agreed]
        } else {
            // Standalone punctuation tokens (e.g. "—", "...") normalize to ""; compare raw text
            // so a mid-sentence punctuation token never freezes prefix agreement.
            curr_norm[agreed].is_empty() && prev_words[agreed] == curr_words[agreed]
        };
        if same_word {
            agreed += 1;
        } else {
            break;
        }
    }

    let pause_commit = agreed == curr_words.len();
    let limit = if pause_commit && !allow_pause_commit {
        // Hold back the final word while still actively speaking so half-heard words aren't typed early.
        agreed.saturating_sub(1)
    } else {
        agreed
    };
    let already_words: Vec<&str> = already_typed.split_whitespace().collect();
    let already_word_count = already_words.len();
    if limit == 0 && already_word_count == 0 {
        return None;
    }
    let already_norm: Vec<String> = already_words
        .iter()
        .map(|w| normalize_stream_word(w))
        .collect();
    let allow_compound_contraction = pause_commit
        && allow_pause_commit
        && limit + 1 == already_word_count
        && limit > 0
        && !already_norm[limit - 1].is_empty()
        && !already_norm[limit].is_empty()
        && curr_norm[limit - 1].len() > already_norm[limit - 1].len()
        && (curr_norm[limit - 1].starts_with(&already_norm[limit - 1])
            || curr_norm[limit - 1].ends_with(&already_norm[limit]));
    // Allow a 2-pass-agreed 1-word contraction inside the unlocked opening editable window
    // (e.g. "and the other" [3w, 13 chars] -> "any other" [2w, 9 chars] before subsequent words
    // lock it) ONLY when the entire typed prefix is unlocked, the agreed prefix ends on the exact
    // same trailing word ("other"), and it is a real rewrite rather than a dropped opening or
    // interior word (e.g. "cat and the" -> "and the" or "and the other" -> "and other").
    let allow_anchored_contraction = limit >= 2
        && limit + 1 == already_word_count
        && locked_prefix_chars(already_typed, MAX_LIVE_BACKSPACES) == 0
        && !curr_norm[limit - 1].is_empty()
        && curr_norm[limit - 1] == already_norm[already_word_count - 1]
        && !(0..already_word_count).any(|skip| {
            already_norm[..skip]
                .iter()
                .chain(already_norm[skip + 1..].iter())
                .eq(curr_norm[..limit].iter())
        });
    // Allow a full-window 2-pass-agreed contraction (e.g. "What does this work for you" [6w] ->
    // "What does this worktree add" [5w]) when:
    // - It is a genuine rewrite rather than a pure subsequence word drop,
    // - The diverged tail shares a >= 3-char leading/trailing stem with the replaced tail AND
    //   preserves at least as many alphanumeric characters (proving the extra word was absorbed
    //   into a compound/boundary rewrite rather than an unrelated trailing-word truncation like
    //   "I want to go home" -> "I want to stay"), and
    // - The exact character diff stays strictly inside the live editable tail (<= MAX_LIVE_BACKSPACES,
    //   never crossing a completed sentence boundary).
    let allow_in_tail_rewrite_contraction = pause_commit
        && allow_pause_commit
        && limit >= 1
        && limit < already_word_count
        && limit + 2 >= already_word_count
        && {
            let is_subsequence = {
                let mut ci = 0usize;
                for aw in &already_norm {
                    if ci < limit && aw == &curr_norm[ci] {
                        ci += 1;
                    }
                }
                ci == limit
            };
            let div_idx = already_norm
                .iter()
                .zip(curr_norm[..limit].iter())
                .take_while(|(a, b)| a == b)
                .count();
            let already_tail = &already_norm[div_idx..];
            let curr_tail = &curr_norm[div_idx..limit];
            let already_tail_chars: usize = already_tail.iter().map(|w| w.chars().count()).sum();
            let curr_tail_chars: usize = curr_tail.iter().map(|w| w.chars().count()).sum();
            let shared_edge_stem = matches!(
                (already_tail.first(), curr_tail.first()),
                (Some(a), Some(c))
                    if a.chars().zip(c.chars()).take_while(|(x, y)| x == y).count() >= 3
            ) || matches!(
                (already_tail.last(), curr_tail.last()),
                (Some(a), Some(c))
                    if a.chars()
                        .rev()
                        .zip(c.chars().rev())
                        .take_while(|(x, y)| x == y)
                        .count()
                        >= 3
            );
            if is_subsequence
                || curr_tail.is_empty()
                || !shared_edge_stem
                || curr_tail_chars < already_tail_chars
            {
                false
            } else {
                let mut candidate_words: Vec<String> = curr_words[..limit]
                    .iter()
                    .map(|w| (*w).to_string())
                    .collect();
                if let Some(last) = candidate_words.last_mut() {
                    let trimmed = last.trim_end_matches(['.', ',', ';', '?', '!']);
                    if !trimmed.is_empty() {
                        *last = trimmed.to_string();
                    }
                }
                let candidate = candidate_words.join(" ");
                let desired_stable = stabilize_prefix_words(already_typed, &candidate);
                let total_chars = already_typed.chars().count();
                let allowed_bs = total_chars
                    .saturating_sub(locked_prefix_chars(already_typed, MAX_LIVE_BACKSPACES));
                compute_text_replace_diff(already_typed, &desired_stable).is_some_and(
                    |(bs, ins)| bs <= allowed_bs && ins.chars().any(|c| c.is_alphanumeric()),
                )
            }
        };
    // Allow a 2-pass-agreed contraction when `already_typed` ended with a partially-typed
    // multi-word phrase restart (e.g. `"What do you what do"` -> `"What do you think?"` or
    // `"Yeah, check the check"` -> `"Yeah, check the"`) that collapsed once the repeated phrase
    // completed and `collapse_spoken_disfluencies` removed the restart. Strictly requires:
    // - 2 agreeing passes (`pause_commit && allow_pause_commit`),
    // - 1–2 trailing words in `already_typed` that form a prefix of the immediately preceding
    //   2–3 word distinct-word phrase, and
    // - an in-tail edit strictly within `MAX_LIVE_BACKSPACES` (never crossing sentence boundaries).
    let allow_disfluency_collapse_contraction = pause_commit
        && allow_pause_commit
        && limit >= 2
        && limit < already_word_count
        && limit + 2 >= already_word_count
        && {
            let div_idx = already_norm
                .iter()
                .zip(curr_norm[..limit].iter())
                .take_while(|(a, b)| a == b)
                .count();
            let already_tail = &already_norm[div_idx..];
            let is_partial_phrase_restart = div_idx >= 2
                && !already_tail.is_empty()
                && already_tail.len() <= 2
                && already_tail.iter().all(|w| !w.is_empty())
                && (2..=3usize).any(|phrase_len| {
                    div_idx >= phrase_len && {
                        let prev_phrase = &already_norm[div_idx - phrase_len..div_idx];
                        let has_distinct_words =
                            prev_phrase.iter().any(|w| w != &prev_phrase[0]);
                        has_distinct_words && prev_phrase.starts_with(already_tail)
                    }
                });
            if !is_partial_phrase_restart {
                false
            } else {
                let mut candidate_words: Vec<String> = curr_words[..limit]
                    .iter()
                    .map(|w| (*w).to_string())
                    .collect();
                if let Some(last) = candidate_words.last_mut() {
                    let trimmed = last.trim_end_matches(['.', ',', ';', '?', '!']);
                    if !trimmed.is_empty() {
                        *last = trimmed.to_string();
                    }
                }
                let candidate = candidate_words.join(" ");
                let desired_stable = stabilize_prefix_words(already_typed, &candidate);
                let total_chars = already_typed.chars().count();
                let allowed_bs = total_chars
                    .saturating_sub(locked_prefix_chars(already_typed, MAX_LIVE_BACKSPACES));
                compute_text_replace_diff(already_typed, &desired_stable)
                    .is_some_and(|(bs, _)| bs <= allowed_bs)
            }
        };
    if limit < already_word_count
        && !allow_compound_contraction
        && !allow_anchored_contraction
        && !allow_in_tail_rewrite_contraction
        && !allow_disfluency_collapse_contraction
    {
        // An earlier locked word wobbled (e.g. "always on" <-> "always-on", "safe" <-> "saved",
        // "lock" <-> "locked") or `already_typed` has more words than `curr` after an earlier
        // transient insertion. Do NOT freeze live streaming while the user keeps speaking quickly:
        // 1. Try anchoring `already_typed`'s trailing 1-3 words in BOTH `prev` and `curr`, and
        //    append any newly agreed suffix directly onto `already_typed` (0 backspaces; never
        //    adopts an unconfirmed 1-pass flip earlier in the sentence).
        // 2. If the very last typed word itself was misheard (e.g. "...past the end" -> "...past
        //    the held backward"), anchor on the 2-3 words immediately BEFORE the last word in
        //    both `prev` and `curr` and replace ONLY that single trailing word once agreed.

        let find_anchor_end =
            |haystack: &[String], anchor: &[String], anchor_target_end: usize| -> Option<usize> {
                let anchor_len = anchor.len();
                if haystack.len() < anchor_len {
                    return None;
                }
                let target_end = anchor_target_end.min(haystack.len());
                // Keep anchor alignment strictly local to the active cursor so common 2-3 word
                // phrases (like "look at") can NEVER jump back to an earlier sentence from minutes
                // ago and re-paste hundreds of characters of prior text!
                let max_dist = if anchor_len == 1 { 4usize } else { 18usize };
                let max_tail_offset = if anchor_len == 1 { 12usize } else { 24usize };
                let mut best: Option<(usize, usize)> = None;
                for start in 0..=haystack.len() - anchor_len {
                    if &haystack[start..start + anchor_len] == anchor {
                        let end = start + anchor_len;
                        if haystack.len().saturating_sub(end) > max_tail_offset {
                            continue;
                        }
                        if would_rewind_duplicate_skipped_words(
                            &already_norm,
                            haystack,
                            end,
                            anchor_target_end,
                        ) {
                            continue;
                        }
                        let dist = end.abs_diff(target_end);
                        if dist <= max_dist && best.map(|(_, d)| dist < d).unwrap_or(true) {
                            best = Some((end, dist));
                        }
                    }
                }
                best.map(|(end, _)| end)
            };

        let agreed_suffix_after = |p_end: usize, c_end: usize| -> usize {
            let mut suffix_agreed = 0usize;
            let max_suffix = (prev_norm.len() - p_end).min(curr_norm.len() - c_end);
            while suffix_agreed < max_suffix {
                let pn = &prev_norm[p_end + suffix_agreed];
                let cn = &curr_norm[c_end + suffix_agreed];
                let same = if !pn.is_empty() {
                    pn == cn
                } else {
                    cn.is_empty()
                        && prev_words[p_end + suffix_agreed] == curr_words[c_end + suffix_agreed]
                };
                if same {
                    suffix_agreed += 1;
                } else {
                    break;
                }
            }
            let suffix_at_end =
                c_end + suffix_agreed == curr_norm.len() && p_end + suffix_agreed == prev_norm.len();
            if suffix_at_end && !allow_pause_commit {
                suffix_agreed.saturating_sub(1)
            } else {
                suffix_agreed
            }
        };

        let strip_live_end_punct = |words: &mut Vec<String>, at_curr_end: bool| {
            if at_curr_end {
                if let Some(last) = words.last_mut() {
                    let trimmed = last.trim_end_matches(['.', ',', ';', '?', '!']);
                    if !trimmed.is_empty() {
                        *last = trimmed.to_string();
                    }
                }
            }
        };

        // 1. Exact tail-anchor append onto `already_typed` (0 backspaces).
        for anchor_len in [3usize, 2, 1] {
            if already_norm.len() < anchor_len {
                continue;
            }
            let anchor = &already_norm[already_norm.len() - anchor_len..];
            if anchor.iter().any(|w| w.is_empty()) {
                continue;
            }
            if anchor_len == 1 && anchor[0].chars().count() < 4 {
                continue;
            }
            if let (Some(p_end), Some(c_end)) = (
                find_anchor_end(&prev_norm, anchor, already_word_count),
                find_anchor_end(&curr_norm, anchor, already_word_count),
            ) {
                let suffix_limit = agreed_suffix_after(p_end, c_end);
                if suffix_limit > 0 {
                    let mut out: Vec<String> =
                        already_words.iter().map(|w| (*w).to_string()).collect();
                    // Preserve newly added sentence-ending punctuation on the anchor word itself
                    // (e.g. "...overlap" -> "...overlap. Otherwise").
                    if let (Some(typed_last), Some(curr_anchor_last)) =
                        (out.last_mut(), curr_words.get(c_end - 1))
                    {
                        if !typed_last.ends_with(['.', ',', ';', ':', '!', '?']) {
                            let punct: String = curr_anchor_last
                                .chars()
                                .rev()
                                .take_while(|c| matches!(c, '.' | ',' | ';' | ':' | '!' | '?'))
                                .collect::<String>()
                                .chars()
                                .rev()
                                .collect();
                            if !punct.is_empty() {
                                typed_last.push_str(&punct);
                            }
                        } else if typed_last.ends_with(['.', '!', '?'])
                            && !curr_anchor_last.ends_with(['.', ',', ';', ':', '!', '?'])
                            && curr_words.get(c_end).is_some_and(|next_w| {
                                next_w.chars().next().is_some_and(|c| c.is_lowercase())
                            })
                        {
                            // If provisional terminal punctuation was flushed on a pause/countdown
                            // arm and the speaker resumed continuing the same sentence in lowercase
                            // ("Any other changes I need to add?" -> "...add right now"), strip the
                            // stale `?`/`.` so live diff cleanly replaces it with 1 backspace.
                            let stripped = typed_last.trim_end_matches(['.', '!', '?']);
                            if !stripped.is_empty() {
                                *typed_last = stripped.to_string();
                            }
                        }
                    }
                    for w in &curr_words[c_end..c_end + suffix_limit] {
                        out.push((*w).to_string());
                    }
                    strip_live_end_punct(&mut out, c_end + suffix_limit == curr_words.len());
                    return Some(out.join(" "));
                }
                return None;
            }
        }

        // 2. Penultimate 2-3 word anchor replacement when the single trailing typed word was
        //    misheard AND an earlier word also wobbled (e.g. "...past the end" -> "...past the
        //    held backward"). Replaces ONLY the single trailing word within MAX_LIVE_BACKSPACES.
        if already_words.len() >= 3 {
            let last_raw = already_words[already_words.len() - 1];
            if !last_raw.ends_with(['.', '?', '!'])
                && last_raw.chars().count() <= MAX_LIVE_BACKSPACES
            {
                let penult_end = already_norm.len() - 1;
                for anchor_len in [3usize, 2] {
                    if penult_end < anchor_len {
                        continue;
                    }
                    let anchor = &already_norm[penult_end - anchor_len..penult_end];
                    if anchor.iter().any(|w| w.is_empty()) {
                        continue;
                    }
                    if let (Some(p_end), Some(c_end)) = (
                        find_anchor_end(&prev_norm, anchor, penult_end),
                        find_anchor_end(&curr_norm, anchor, penult_end),
                    ) {
                        let suffix_limit = agreed_suffix_after(p_end, c_end);
                        if suffix_limit > 0
                            && curr_norm.get(c_end) != already_norm.last()
                        {
                            let mut out: Vec<String> = already_words[..already_words.len() - 1]
                                .iter()
                                .map(|w| (*w).to_string())
                                .collect();
                            for w in &curr_words[c_end..c_end + suffix_limit] {
                                out.push((*w).to_string());
                            }
                            strip_live_end_punct(
                                &mut out,
                                c_end + suffix_limit == curr_words.len(),
                            );
                            return Some(out.join(" "));
                        }
                        break;
                    }
                }
            }
        }

        return None;
    }

    let mut slice: Vec<String> = curr_words[..limit]
        .iter()
        .map(|w| (*w).to_string())
        .collect();

    // While still speaking, avoid committing premature terminal punctuation (including `?`/`!`)
    // on a brief mid-sentence breath (which would otherwise leave `"integration? test?"`);
    // the final pass on stop restores exact terminal punctuation cleanly with 0 backspaces.
    if limit == curr_words.len() {
        if let Some(last) = slice.last_mut() {
            let trimmed = last.trim_end_matches(['.', ',', ';', '?', '!']);
            if !trimmed.is_empty() {
                *last = trimmed.to_string();
            }
        }
    }

    let joined = slice.join(" ");
    if joined.is_empty() {
        None
    } else {
        Some(joined)
    }
}

/// Computes the minimal `(backspace_count, insert_text)` edit to transform `already_typed`
/// into `desired` in-place via common Unicode character prefix diffing.
///
/// Returns `None` if `desired` is empty or already identical to `already_typed`.
pub fn compute_text_replace_diff(already_typed: &str, desired: &str) -> Option<(usize, String)> {
    if desired.is_empty() || already_typed == desired {
        return None;
    }

    let mut common_chars = 0usize;
    let mut common_byte_idx = 0usize;
    for (a, b) in already_typed.chars().zip(desired.chars()) {
        if a == b {
            common_chars += 1;
            common_byte_idx += b.len_utf8();
        } else {
            break;
        }
    }

    let backspaces = already_typed.chars().count().saturating_sub(common_chars);
    let insert = &desired[common_byte_idx..];
    if backspaces == 0 && insert.is_empty() {
        None
    } else {
        Some((backspaces, insert.to_string()))
    }
}

/// Stabilizes casing of `desired` against `already_typed` when both share the same characters
/// case-insensitively on a prefix (e.g. "Just test" vs "just test now" -> "Just test now"),
/// preventing live streaming from firing backspaces solely to flip capitalization.
pub fn stabilize_prefix_casing(already_typed: &str, desired: &str) -> String {
    let a_chars: Vec<char> = already_typed.chars().collect();
    let d_chars: Vec<char> = desired.chars().collect();
    let min_len = a_chars.len().min(d_chars.len());
    let mut match_len = 0usize;
    while match_len < min_len
        && a_chars[match_len].eq_ignore_ascii_case(&d_chars[match_len])
    {
        match_len += 1;
    }
    // Only preserve case up to a word boundary (or full match) so partial word diffs stay exact.
    let at_boundary = match_len == d_chars.len()
        || d_chars[match_len].is_whitespace()
        || matches!(d_chars[match_len], '.' | ',' | ';' | ':' | '!' | '?');
    if match_len == 0 || !at_boundary {
        return desired.to_string();
    }
    let mut out: String = a_chars[..match_len].iter().collect();
    out.extend(&d_chars[match_len..]);
    out
}

/// Returns the character offset in `already_typed` up to which text is permanently locked and
/// must NEVER be backspaced:
/// 1. Everything up to and including the end of any completed sentence (`. `, `? `, `! `)
///    that already has subsequent text typed after it.
/// 2. Everything more than `max_backspaces` characters behind the live cursor.
pub fn locked_prefix_chars(already_typed: &str, max_backspaces: usize) -> usize {
    let total = already_typed.chars().count();
    let distance_lock = total.saturating_sub(max_backspaces);
    if max_backspaces == 0 {
        return distance_lock;
    }

    let mut seen_non_ws = false;
    let mut prev_is_ws = false;
    for (rev_idx, ch) in already_typed.chars().rev().enumerate() {
        if rev_idx >= max_backspaces {
            break;
        }
        if matches!(ch, '.' | '?' | '!') && prev_is_ws && seen_non_ws {
            return total - rev_idx;
        }
        if ch.is_whitespace() {
            prev_is_ws = true;
        } else {
            prev_is_ws = false;
            seen_non_ws = true;
        }
    }

    distance_lock
}

/// Applies `(backspaces, insert)` to `already_typed` so our local shadow buffer always matches
/// the exact characters inside the focused app.
pub fn apply_tail_edit(already_typed: &str, backspaces: usize, insert: &str) -> String {
    let keep_chars = already_typed.chars().count().saturating_sub(backspaces);
    let mut out: String = already_typed.chars().take(keep_chars).collect();
    out.push_str(insert);
    out
}

/// Maps common cardinal/ordinal number spellings (`"two"` <-> `"2"`, `"first"` <-> `"1st"`) to
/// a canonical token so `stabilize_prefix_words` prevents live streaming from thrashing backspaces
/// solely when ASR alternates between spelled-out and digit representations of the same number.
fn canonical_number_token(norm: &str) -> Option<&'static str> {
    match norm {
        "0" | "zero" => Some("0"),
        "1" | "one" => Some("1"),
        "2" | "two" => Some("2"),
        "3" | "three" => Some("3"),
        "4" | "four" => Some("4"),
        "5" | "five" => Some("5"),
        "6" | "six" => Some("6"),
        "7" | "seven" => Some("7"),
        "8" | "eight" => Some("8"),
        "9" | "nine" => Some("9"),
        "10" | "ten" => Some("10"),
        "11" | "eleven" => Some("11"),
        "12" | "twelve" => Some("12"),
        "13" | "thirteen" => Some("13"),
        "14" | "fourteen" => Some("14"),
        "15" | "fifteen" => Some("15"),
        "16" | "sixteen" => Some("16"),
        "17" | "seventeen" => Some("17"),
        "18" | "eighteen" => Some("18"),
        "19" | "nineteen" => Some("19"),
        "20" | "twenty" => Some("20"),
        "1st" | "first" => Some("1st"),
        "2nd" | "second" => Some("2nd"),
        "3rd" | "third" => Some("3rd"),
        "4th" | "fourth" => Some("4th"),
        "5th" | "fifth" => Some("5th"),
        "6th" | "sixth" => Some("6th"),
        "7th" | "seventh" => Some("7th"),
        "8th" | "eighth" => Some("8th"),
        "9th" | "ninth" => Some("9th"),
        "10th" | "tenth" => Some("10th"),
        _ => None,
    }
}

/// Stabilizes casing AND intermediate punctuation of `desired` against `already_typed`
/// wherever the leading normalized words are identical (e.g. `"Hello world!"` vs
/// `"Hello, world. Can you hear"` -> `"Hello world! Can you hear"`), preventing live streaming
/// from firing 7-23 Backspaces solely to retroactively insert a comma/period or flip case.
///
/// Only the very last word of `already_typed` may receive newly-added terminal punctuation
/// (e.g. `"Hello world"` -> `"Hello world?"` with 0 backspaces).
pub fn stabilize_prefix_words(already_typed: &str, desired: &str) -> String {
    let a_words: Vec<&str> = already_typed.split_whitespace().collect();
    let d_words: Vec<&str> = desired.split_whitespace().collect();
    if a_words.is_empty() || d_words.is_empty() {
        return desired.to_string();
    }

    let a_norm: Vec<String> = a_words.iter().map(|w| normalize_stream_word(w)).collect();
    let d_norm: Vec<String> = d_words.iter().map(|w| normalize_stream_word(w)).collect();

    let mut out_words: Vec<String> = Vec::with_capacity(d_words.len() + 2);
    let mut ai = 0usize;
    let mut di = 0usize;

    while ai < a_words.len() && di < d_words.len() {
        let same = if !a_norm[ai].is_empty() {
            a_norm[ai] == d_norm[di]
                || canonical_number_token(&a_norm[ai])
                    .zip(canonical_number_token(&d_norm[di]))
                    .is_some_and(|(a, b)| a == b)
        } else {
            d_norm[di].is_empty() && a_words[ai] == d_words[di]
        };
        if same {
            // Preserve exact already-typed spelling/casing/punctuation for all matched words, EXCEPT:
            // 1. If the final matched word is also the last word of `already_typed` and `desired`
            //    purely appends terminal punctuation to it (e.g. "world" -> "world?" is a 0-backspace append!).
            // 2. If the final matched word of `already_typed` ends with provisional terminal
            //    punctuation (`?`, `!`, `.`) that `desired` dropped because the speaker continued
            //    the same sentence in lowercase (e.g. "add?" -> "add right now" is a 1-backspace strip!).
            let strips_provisional_end_punct = ai + 1 == a_words.len()
                && a_words[ai].ends_with(['.', '!', '?'])
                && a_words[ai].trim_end_matches(['.', '!', '?']) == d_words[di]
                && d_words
                    .get(di + 1)
                    .is_some_and(|next_w| next_w.chars().next().is_some_and(|c| c.is_lowercase()));
            if (ai + 1 == a_words.len() && d_words[di].starts_with(a_words[ai]))
                || strips_provisional_end_punct
            {
                out_words.push(d_words[di].to_string());
            } else {
                out_words.push(a_words[ai].to_string());
            }
            ai += 1;
            di += 1;
            continue;
        }
        // Stabilize pure space-join/split wobbles on identical characters (e.g. "16 kHz" <-> "16kHz",
        // "real time" <-> "realtime") so live streaming doesn't fire 10+ backspaces just to move a space.
        if ai + 1 < a_words.len()
            && !a_norm[ai].is_empty()
            && !a_norm[ai + 1].is_empty()
            && a_norm[ai].len() + a_norm[ai + 1].len() == d_norm[di].len()
            && d_norm[di].starts_with(&a_norm[ai])
            && d_norm[di].ends_with(&a_norm[ai + 1])
        {
            out_words.push(a_words[ai].to_string());
            out_words.push(a_words[ai + 1].to_string());
            ai += 2;
            di += 1;
            continue;
        }
        if di + 1 < d_words.len()
            && !d_norm[di].is_empty()
            && !d_norm[di + 1].is_empty()
            && d_norm[di].len() + d_norm[di + 1].len() == a_norm[ai].len()
            && a_norm[ai].starts_with(&d_norm[di])
            && a_norm[ai].ends_with(&d_norm[di + 1])
        {
            out_words.push(a_words[ai].to_string());
            ai += 1;
            di += 2;
            continue;
        }
        break;
    }

    if ai == 0 {
        return stabilize_prefix_casing(already_typed, desired);
    }

    for d in &d_words[di..] {
        out_words.push((*d).to_string());
    }
    out_words.join(" ")
}

/// Strategy used by `compute_safe_tail_diff_detailed` — surfaced in dictation diagnostic traces
/// so any locked-prefix fallback or word-drop anomaly can be inspected and turned into a test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffStrategy {
    ExactTail,
    LockedPrefixAnchorAppend,
    StemExtension,
    PenultimateTailReplace,
}

impl DiffStrategy {
    pub fn as_str(&self) -> &'static str {
        match self {
            DiffStrategy::ExactTail => "exact_tail",
            DiffStrategy::LockedPrefixAnchorAppend => "locked_prefix_anchor_append",
            DiffStrategy::StemExtension => "stem_extension",
            DiffStrategy::PenultimateTailReplace => "penultimate_tail_replace",
        }
    }
}

/// Detailed tail-edit result including the strategy used to compute it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TailDiff {
    pub backspaces: usize,
    pub insert: String,
    pub strategy: DiffStrategy,
}

/// Computes a safe `(backspace_count, insert_text)` edit that NEVER blasts large backspaces
/// across locked prefixes or completed sentences (which scrambles Chromium/Electron inputs
/// like Orca when a competing speaker causes Whisper to revise earlier words).
///
/// - Preserves already-typed prefix casing & intermediate punctuation when normalized words match.
/// - Within the editable tail (`<= max_backspaces` and after any locked sentence boundary),
///   returns the minimal exact common-prefix diff.
/// - If `desired` diverges BEFORE the locked prefix, refuses to delete locked text and instead
///   anchor-aligns the last 1–3 words of `already_typed` into `desired` to append only genuinely
///   new suffix words/punctuation with 0 backspaces.
pub fn compute_safe_tail_diff(
    already_typed: &str,
    desired: &str,
    max_backspaces: usize,
) -> Option<(usize, String)> {
    compute_safe_tail_diff_detailed(already_typed, desired, max_backspaces)
        .map(|d| (d.backspaces, d.insert))
}

/// Same as `compute_safe_tail_diff`, also returning the `DiffStrategy` for diagnostic tracing.
pub fn compute_safe_tail_diff_detailed(
    already_typed: &str,
    desired: &str,
    max_backspaces: usize,
) -> Option<TailDiff> {
    let desired_stable = stabilize_prefix_words(already_typed, desired);
    let desired = desired_stable.as_str();
    let (backspaces, insert) = compute_text_replace_diff(already_typed, desired)?;
    let total_chars = already_typed.chars().count();
    let locked_chars = locked_prefix_chars(already_typed, max_backspaces);
    let allowed_backspaces = total_chars.saturating_sub(locked_chars);

    if backspaces <= allowed_backspaces {
        return Some(TailDiff {
            backspaces,
            insert,
            strategy: DiffStrategy::ExactTail,
        });
    }

    // Divergence is inside the locked prefix: first check whether it is an unambiguous
    // single-word in-clause self-correction just past `max_backspaces` (e.g. "I think the anchor
    // pillow is the only one that" -> "I think the anchor pill is the only one that" at 23 chars
    // vs MAX_LIVE_BACKSPACES=20), where every preceding word and all >= 2 trailing words of
    // `already_typed` match 1-for-1 and no completed sentence boundary is crossed.
    let already_words: Vec<&str> = already_typed.split_whitespace().collect();
    let desired_words: Vec<&str> = desired.split_whitespace().collect();
    if already_words.is_empty() || desired_words.is_empty() {
        return None;
    }

    let already_norm: Vec<String> = already_words.iter().map(|w| normalize_stream_word(w)).collect();
    let desired_norm: Vec<String> = desired_words.iter().map(|w| normalize_stream_word(w)).collect();

    let mut diff_idx = 0usize;
    while diff_idx < already_norm.len()
        && diff_idx < desired_norm.len()
        && already_norm[diff_idx] == desired_norm[diff_idx]
    {
        diff_idx += 1;
    }
    let single_word_max_bs = if max_backspaces >= MAX_FINAL_BACKSPACES {
        if diff_idx > 0 {
            // Interior single-word repair (matching prefix AND >= 2 matching trailing words)
            // shares the in-clause final budget; word-0 flips ("The" <-> "A") stay capped at 48.
            max_backspaces.max(MAX_FINAL_CLAUSE_BACKSPACES)
        } else {
            max_backspaces.max(MAX_FINAL_SINGLE_WORD_BACKSPACES)
        }
    } else {
        max_backspaces.max(MAX_LIVE_SINGLE_WORD_BACKSPACES)
    };
    let single_word_allowed =
        total_chars.saturating_sub(locked_prefix_chars(already_typed, single_word_max_bs));
    if backspaces <= single_word_allowed && desired_norm.len() >= already_norm.len() {
        let trailing_len = already_norm.len().saturating_sub(diff_idx + 1);
        if diff_idx < already_norm.len()
            && trailing_len >= 2
            && !already_norm[diff_idx].is_empty()
            && !desired_norm[diff_idx].is_empty()
            && already_norm[diff_idx + 1..]
                == desired_norm[diff_idx + 1..diff_idx + 1 + trailing_len]
        {
            return Some(TailDiff {
                backspaces,
                insert,
                strategy: DiffStrategy::ExactTail,
            });
        }
    }

    // During primary-model polish (`pause_polish` / final stop reconciliation), if streaming
    // `small.en` misheard a multi-word opening span inside an uncompleted clause (e.g.
    // "That's gonna make a lot of changes right now" [44 chars] -> "Let's commit a lot of our
    // changes right now."), allow an in-clause ExactTail replacement up to
    // `MAX_FINAL_CLAUSE_BACKSPACES` without crossing any completed sentence boundary, provided:
    // - At least 2 words diverged before the first shared >= 2-word anchor (so benign 1-word
    //   prefix wobbles like "The" <-> "A" or "Before" <-> "For" stay locked),
    // - At least 4 words and >= 50% of the active clause's words match in order (proving it is
    //   the same utterance rather than a competing speaker or hallucination), and
    // - No severe truncation occurred (`desired` keeps >= 60% of the active clause's word count).
    if max_backspaces >= MAX_FINAL_BACKSPACES {
        let clause_max_bs = max_backspaces.max(MAX_FINAL_CLAUSE_BACKSPACES);
        let clause_allowed =
            total_chars.saturating_sub(locked_prefix_chars(already_typed, clause_max_bs));
        if backspaces <= clause_allowed && backspaces > allowed_backspaces {
            let mut prefix_eq = 0usize;
            while prefix_eq < already_norm.len()
                && prefix_eq < desired_norm.len()
                && !already_norm[prefix_eq].is_empty()
                && already_norm[prefix_eq] == desired_norm[prefix_eq]
            {
                prefix_eq += 1;
            }
            let rem_a = &already_norm[prefix_eq..];
            let rem_d = &desired_norm[prefix_eq..];
            let mut first_anchor: Option<(usize, usize)> = None;
            'anchor_search: for ai in 0..rem_a.len().saturating_sub(1) {
                if ai > 6 {
                    break;
                }
                if rem_a[ai].is_empty() || rem_a[ai + 1].is_empty() {
                    continue;
                }
                for di in 0..rem_d.len().saturating_sub(1) {
                    if di > 6 {
                        break;
                    }
                    if rem_a[ai] == rem_d[di] && rem_a[ai + 1] == rem_d[di + 1] {
                        first_anchor = Some((ai, di));
                        break 'anchor_search;
                    }
                }
            }
            if let Some((a_diff, d_diff)) = first_anchor {
                let is_multi_word_mishearing = (a_diff >= 2 || d_diff >= 2)
                    && (a_diff > 0 || d_diff > 0)
                    && a_diff <= 6
                    && d_diff <= 6;
                if is_multi_word_mishearing {
                    let mut matched_tail = 0usize;
                    let mut dj = d_diff;
                    for aw in &rem_a[a_diff..] {
                        if aw.is_empty() {
                            continue;
                        }
                        if let Some(rel) = rem_d[dj..].iter().position(|dw| dw == aw) {
                            matched_tail += 1;
                            dj += rel + 1;
                        }
                    }
                    let active_a_words = rem_a.len();
                    let active_d_words = rem_d.len();
                    let not_truncated = active_d_words * 10 >= active_a_words * 6;
                    if matched_tail >= 4
                        && matched_tail * 2 >= active_a_words
                        && not_truncated
                    {
                        return Some(TailDiff {
                            backspaces,
                            insert,
                            strategy: DiffStrategy::ExactTail,
                        });
                    }
                }
            }
        }
    }

    // Otherwise fall back to locked-prefix anchor-aligned suffix append / tail repair.

    let build_anchor_append = |end: usize| -> Option<TailDiff> {
        let mut append = String::new();

        // Preserve any newly-added terminal punctuation on the anchor word itself (e.g. "HUD" -> "HUD?").
        if let (Some(typed_last), Some(desired_anchor_last)) =
            (already_words.last(), desired_words.get(end - 1))
        {
            let typed_punct = typed_last
                .chars()
                .rev()
                .take_while(|c| matches!(c, '.' | ',' | ';' | ':' | '!' | '?'))
                .count();
            let desired_punct_str: String = desired_anchor_last
                .chars()
                .rev()
                .take_while(|c| matches!(c, '.' | ',' | ';' | ':' | '!' | '?'))
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            if typed_punct == 0 && !desired_punct_str.is_empty() {
                append.push_str(&desired_punct_str);
            }
        }

        if end < desired_words.len() {
            let needs_space = !already_typed.ends_with(char::is_whitespace);
            if needs_space {
                append.push(' ');
            }
            append.push_str(&desired_words[end..].join(" "));
        }

        if append.is_empty() {
            None
        } else {
            Some(TailDiff {
                backspaces: 0,
                insert: append,
                strategy: DiffStrategy::LockedPrefixAnchorAppend,
            })
        }
    };

    let find_tail_anchor = |anchor_lens: &[usize]| -> Option<usize> {
        for &anchor_len in anchor_lens {
            if already_norm.len() < anchor_len || desired_norm.len() < anchor_len {
                continue;
            }
            let anchor = &already_norm[already_norm.len() - anchor_len..];
            if anchor.iter().any(|w| w.is_empty()) {
                continue;
            }
            // Require a 1-word anchor to be a distinctive non-stopword (>= 4 Unicode chars) and close
            // to the current cursor so short common words ("the"/"and"/"a"/"to") never false-match
            // an earlier clause and duplicate text.
            if anchor_len == 1 && (anchor[0].chars().count() < 4 && already_norm.len() > 1) {
                continue;
            }
            let max_dist = if anchor_len == 1 { 2usize } else { 24usize };

            // Pick the match that maximizes the contiguous trailing suffix shared with
            // `already_norm` (up to 8 words) so a repeated 2–3 word tail (e.g. `"what do you
            // what do you"`, `"I don't know. I don't know"`) always aligns at the TRUE end even
            // when an earlier locked section grew by 1–2 words; break ties by smallest `dist`.
            let target_end = already_words.len();
            let mut best: Option<(usize, usize, usize)> = None;
            for start in 0..=desired_norm.len() - anchor_len {
                if &desired_norm[start..start + anchor_len] == anchor {
                    let end = start + anchor_len;
                    let dist = end.abs_diff(target_end);
                    if dist <= max_dist
                        && !would_rewind_duplicate_skipped_words(
                            &already_norm,
                            &desired_norm,
                            end,
                            target_end,
                        )
                    {
                        let max_ext = end.min(already_norm.len()).min(8);
                        let mut matched_len = anchor_len;
                        while matched_len < max_ext
                            && !already_norm[already_norm.len() - 1 - matched_len].is_empty()
                            && already_norm[already_norm.len() - 1 - matched_len]
                                == desired_norm[end - 1 - matched_len]
                        {
                            matched_len += 1;
                        }
                        let better = match best {
                            None => true,
                            Some((_, best_len, best_dist)) => {
                                matched_len > best_len
                                    || (matched_len == best_len && dist < best_dist)
                            }
                        };
                        if better {
                            best = Some((end, matched_len, dist));
                        }
                    }
                }
            }
            if let Some((end, _, _)) = best {
                return Some(end);
            }
        }
        None
    };

    let find_penultimate_tail_replace = |require_word_change: bool| -> Option<TailDiff> {
        if already_words.len() < 3 {
            return None;
        }
        let mut word_byte_starts: Vec<usize> = Vec::with_capacity(already_words.len());
        let mut search_from = 0usize;
        for w in &already_words {
            if let Some(rel) = already_typed[search_from..].find(w) {
                let pos = search_from + rel;
                word_byte_starts.push(pos);
                search_from = pos + w.len();
            }
        }
        if word_byte_starts.len() != already_words.len() {
            return None;
        }
        let max_drop_tail = already_words.len().saturating_sub(2);
        for drop_tail in 1..=max_drop_tail {
            let penult_end = already_norm.len() - drop_tail;
            let tail_slice = &already_words[penult_end..];
            if drop_tail > 1
                && tail_slice[..tail_slice.len().saturating_sub(1)]
                    .iter()
                    .any(|w| w.ends_with(['.', '?', '!']))
            {
                break;
            }
            let tail_start_byte = word_byte_starts[penult_end];
            let tail_raw = &already_typed[tail_start_byte..];
            let tail_chars = tail_raw.chars().count();
            if tail_chars == 0 {
                break;
            }
            let first_tail_word_chars = already_words[penult_end].chars().count();
            if tail_chars.saturating_sub(first_tail_word_chars) > allowed_backspaces {
                break;
            }

            let mut matched_prev_end: Option<usize> = None;
            for anchor_len in [3usize, 2] {
                if penult_end < anchor_len || desired_norm.len() < anchor_len {
                    continue;
                }
                let anchor = &already_norm[penult_end - anchor_len..penult_end];
                if anchor.iter().any(|w| w.is_empty()) {
                    continue;
                }
                let mut best: Option<(usize, usize)> = None;
                let max_penult_dist = if anchor_len >= 3 { 18usize } else { 12usize };
                for start in 0..=desired_norm.len() - anchor_len {
                    if &desired_norm[start..start + anchor_len] == anchor {
                        let end = start + anchor_len;
                        let dist = end.abs_diff(penult_end);
                        if dist <= max_penult_dist
                            && !would_rewind_duplicate_skipped_words(
                                &already_norm,
                                &desired_norm,
                                end,
                                penult_end,
                            )
                            && best.map(|(_, d)| dist < d).unwrap_or(true)
                        {
                            best = Some((end, dist));
                        }
                    }
                }
                if let Some((end, _)) = best {
                    matched_prev_end = Some(end);
                    break;
                }
            }
            if let Some(prev_end) = matched_prev_end {
                let replacement_word_count = desired_words.len().saturating_sub(prev_end);
                let length_ok = if max_backspaces >= MAX_FINAL_BACKSPACES {
                    drop_tail == 1 || replacement_word_count + 1 >= drop_tail
                } else {
                    drop_tail == 1 || replacement_word_count >= drop_tail
                };
                if prev_end < desired_words.len() && length_ok {
                    if require_word_change
                        && desired_norm[prev_end..].starts_with(&already_norm[penult_end..])
                    {
                        continue;
                    }
                    let replacement = desired_words[prev_end..].join(" ");
                    if drop_tail <= 3 && tail_chars <= allowed_backspaces && !require_word_change {
                        if replacement != tail_raw {
                            return Some(TailDiff {
                                backspaces: tail_chars,
                                insert: replacement,
                                strategy: DiffStrategy::PenultimateTailReplace,
                            });
                        }
                    } else {
                        let stabilized = stabilize_prefix_words(tail_raw, &replacement);
                        if let Some((bs, ins)) = compute_text_replace_diff(tail_raw, &stabilized) {
                            if bs <= allowed_backspaces
                                && (!require_word_change || bs > 0)
                                && (!ins.is_empty() || replacement_word_count + 1 >= drop_tail)
                            {
                                return Some(TailDiff {
                                    backspaces: bs,
                                    insert: ins,
                                    strategy: DiffStrategy::PenultimateTailReplace,
                                });
                            }
                        }
                    }
                }
            }
        }
        None
    };

    // 1. High-confidence 2–3 word exact tail anchor (0 backspaces).
    if let Some(end) = find_tail_anchor(&[3, 2]) {
        // During primary-model polish (`max_backspaces >= MAX_FINAL_BACKSPACES`), don't let a
        // matching trailing suffix (e.g. "...Is there any way to") mask a misheard earlier clause
        // ("work from along" -> "works well.") that is still within `allowed_backspaces` and
        // cleanly anchored after a locked-prefix word flip ("Before" <-> "For").
        if max_backspaces >= MAX_FINAL_BACKSPACES {
            if let Some(repair) = find_penultimate_tail_replace(true) {
                return Some(repair);
            }
        }
        return build_anchor_append(end);
    }

    // 2. Secondary 0-backspace anchor fallback: when an earlier locked word mutated AND the final
    //    typed word itself extended into its full form (e.g. "complete" -> "completed", "mic" ->
    //    "microphone"), extend the final word in-place so live typing never freezes mid-sentence.
    if let (Some(last_raw), Some(last_norm)) = (already_words.last(), already_norm.last()) {
        if last_norm.chars().count() >= 4
            && !last_raw.ends_with(['.', ',', ';', ':', '!', '?'])
        {
            let target_idx = already_words.len() - 1;
            let mut best_ext: Option<(usize, usize)> = None;
            for (idx, dn) in desired_norm.iter().enumerate() {
                if dn.len() > last_norm.len() && dn.starts_with(last_norm.as_str()) {
                    let dist = idx.abs_diff(target_idx);
                    if dist <= 2 && best_ext.map(|(_, d)| dist < d).unwrap_or(true) {
                        best_ext = Some((idx, dist));
                    }
                }
            }
            if let Some((idx, _)) = best_ext {
                let d_word = desired_words[idx];
                let last_len = last_raw.chars().count();
                let d_chars: Vec<char> = d_word.chars().collect();
                if d_chars.len() > last_len
                    && d_chars[..last_len]
                        .iter()
                        .zip(last_raw.chars())
                        .all(|(a, b)| a.eq_ignore_ascii_case(&b))
                {
                    let mut append: String = d_chars[last_len..].iter().collect();
                    if idx + 1 < desired_words.len() {
                        append.push(' ');
                        append.push_str(&desired_words[idx + 1..].join(" "));
                    }
                    if !append.is_empty() {
                        return Some(TailDiff {
                            backspaces: 0,
                            insert: append,
                            strategy: DiffStrategy::StemExtension,
                        });
                    }
                }
            }
        }
    }

    // 3. Tertiary tail-clause replacement fallback (run BEFORE weak 1-word tail anchor so a
    //    matching final word like "performance" never masks a penultimate correction like
    //    "precision of performance" -> "precision or performance?"): when an earlier locked word
    //    mutated AND the trailing typed words were misheard, anchor on the 2–3 words immediately
    //    BEFORE that misheard tail and replace ONLY that divergent suffix (strictly within
    //    `allowed_backspaces`, never crossing locked text or interior sentence boundaries).
    if let Some(repair) = find_penultimate_tail_replace(false) {
        return Some(repair);
    }

    // 4. Last-resort 1-word distinctive tail anchor (0 backspaces) when neither multi-word tail
    //    anchor, stem extension, nor penultimate tail repair matched.
    if let Some(end) = find_tail_anchor(&[1]) {
        return build_anchor_append(end);
    }

    None
}

pub fn merge_windowed_live_transcript(committed_prefix: &str, window_text: &str) -> String {
    let prefix = committed_prefix.trim();
    let window = window_text.trim();
    if prefix.is_empty() {
        return window.to_string();
    }
    if window.is_empty() {
        return prefix.to_string();
    }

    let p_words: Vec<&str> = prefix.split_whitespace().collect();
    let w_words: Vec<&str> = window.split_whitespace().collect();
    let p_tail_start = p_words.len().saturating_sub(48);
    let p_norm: Vec<String> = p_words[p_tail_start..]
        .iter()
        .map(|w| normalize_stream_word(w))
        .collect();
    let w_norm: Vec<String> = w_words.iter().map(|w| normalize_stream_word(w)).collect();

    // 1. Exact suffix-of-prefix == prefix-of-window overlap (up to 32 words so generous 5s–10s
    //    fast-speech rollover overlaps deduplicate cleanly even beyond `dedup_overlap_prefix`'s 8-word cap).
    let max_k = p_norm.len().min(w_norm.len()).min(32);
    for k in (1..=max_k).rev() {
        let p_tail = &p_norm[p_norm.len() - k..];
        let w_head = &w_norm[..k];
        if p_tail.iter().any(|w| w.is_empty()) {
            continue;
        }
        if p_tail == w_head {
            let rest = w_words[k..].join(" ");
            return if rest.is_empty() {
                prefix.to_string()
            } else {
                format!("{prefix} {rest}")
            };
        }
    }

    // 2. Exact tail of `prefix` (2–4 words) appearing inside the overlap region of `window`:
    //    handles long 5s–10s rollovers where `window` starts 10–30 words earlier than the end of `prefix`
    //    and an earlier word in the overlap changed formatting (e.g. "5" vs "five").
    //    When `j > 0`, require that at least half of `w_norm[..j]` also appear in the tail of `prefix`
    //    so a brand-new post-pause sentence reusing 2 words (e.g. "thought after") is NEVER eaten.
    let p_tail_slice = &p_norm[p_norm.len().saturating_sub(40)..];
    let prefix_overlaps_window_head = |j: usize| -> bool {
        if j == 0 {
            return true;
        }
        let matching = w_norm[..j]
            .iter()
            .filter(|w| !w.is_empty() && p_tail_slice.contains(w))
            .count();
        matching * 2 >= j.max(1)
    };
    let w_search_limit = w_norm.len().min(48);
    for anchor_len in [4usize, 3, 2] {
        if p_norm.len() < anchor_len || w_search_limit < anchor_len {
            continue;
        }
        let anchor = &p_norm[p_norm.len() - anchor_len..];
        if anchor.iter().any(|w| w.is_empty()) {
            continue;
        }
        for j in (0..=w_search_limit - anchor_len).rev() {
            if &w_norm[j..j + anchor_len] == anchor && prefix_overlaps_window_head(j) {
                let after = j + anchor_len;
                let rest = w_words[after..].join(" ");
                return if rest.is_empty() {
                    prefix.to_string()
                } else {
                    format!("{prefix} {rest}")
                };
            }
        }
    }

    // 3. Penultimate tail of `prefix` (allowing 1–2 misheard/partial trailing words at the rollover
    //    edge, e.g. prefix ends with "...overlap and preserving the" while the overlapped window has
    //    "...overlap and preserving held backwards guarantees"): replace ONLY those 1–2 trailing words
    //    while keeping the entire locked prefix untouched.
    for drop_tail in [1usize, 2] {
        for anchor_len in [4usize, 3, 2] {
            if p_norm.len() < drop_tail + anchor_len || w_search_limit < anchor_len {
                continue;
            }
            let anchor_end = p_norm.len() - drop_tail;
            let anchor = &p_norm[anchor_end - anchor_len..anchor_end];
            if anchor.iter().any(|w| w.is_empty()) {
                continue;
            }
            for j in (0..=w_search_limit - anchor_len).rev() {
                if &w_norm[j..j + anchor_len] == anchor && prefix_overlaps_window_head(j) {
                    let kept_prefix = p_words[..p_tail_start + anchor_end].join(" ");
                    let after = j + anchor_len;
                    let rest = w_words[after..].join(" ");
                    return match (kept_prefix.is_empty(), rest.is_empty()) {
                        (true, true) => String::new(),
                        (true, false) => rest,
                        (false, true) => kept_prefix,
                        (false, false) => format!("{kept_prefix} {rest}"),
                    };
                }
            }
        }
    }

    // 4. Head of `window` appearing inside the last 40 words of `prefix`:
    //    - If `window` has not yet advanced past `prefix`, return `prefix` unchanged (no duplication).
    //    - If the rollover cut across 1–2 half-spoken trailing words, splice cleanly at the anchor.
    //    - Otherwise append only the words in `window` past the overlap length.
    let p_search_start = p_norm.len().saturating_sub(40);
    for anchor_len in [4usize, 3, 2, 1] {
        if w_norm.len() < anchor_len || p_norm.len() < anchor_len {
            continue;
        }
        let head = &w_norm[..anchor_len];
        if head.iter().any(|w| w.is_empty()) {
            continue;
        }
        if anchor_len == 1 && head[0].chars().count() < 4 {
            continue;
        }
        for idx in (p_search_start..=p_norm.len() - anchor_len).rev() {
            if &p_norm[idx..idx + anchor_len] == head {
                let overlap_in_prefix = p_norm.len() - idx;
                if anchor_len == 1 && overlap_in_prefix > 3 {
                    continue;
                }
                let trailing_after_anchor = p_norm.len() - (idx + anchor_len);
                if trailing_after_anchor > 2 {
                    let verify_len = overlap_in_prefix
                        .min(w_norm.len())
                        .saturating_sub(anchor_len);
                    if verify_len > 0 {
                        let verified = w_norm[anchor_len..anchor_len + verify_len]
                            .iter()
                            .zip(&p_norm[idx + anchor_len..idx + anchor_len + verify_len])
                            .filter(|(a, b)| !a.is_empty() && a == b)
                            .count();
                        if verified * 2 < verify_len {
                            continue;
                        }
                    } else if anchor_len <= 2 {
                        continue;
                    }
                }
                if w_norm.len() <= overlap_in_prefix {
                    return prefix.to_string();
                }
                if trailing_after_anchor <= 2 {
                    let kept_prefix = p_words[..p_tail_start + idx].join(" ");
                    return if kept_prefix.is_empty() {
                        window.to_string()
                    } else {
                        format!("{kept_prefix} {window}")
                    };
                }
                let rest = w_words[overlap_in_prefix..].join(" ");
                return if rest.is_empty() {
                    prefix.to_string()
                } else {
                    format!("{prefix} {rest}")
                };
            }
        }
    }

    let suffix = dedup_overlap_prefix(prefix, window);
    if suffix.is_empty() {
        prefix.to_string()
    } else {
        format!("{prefix} {suffix}")
    }
}

/// Returns `(first_speech_sample, last_speech_sample)` across sustained 20ms speech bursts
/// (>= 60ms consecutive active frames) in `pcm` starting at `base_offset`, ignoring keyboard
/// clicks, mouse clicks, desk thumps, and MacBook room-fan noise.
pub fn scan_speech_frame_bounds(pcm: &[f32], base_offset: usize) -> Option<(usize, usize)> {
    scan_consecutive_speech_bounds(
        pcm,
        base_offset,
        SPEECH_FRAME_PEAK,
        SPEECH_FRAME_RMS,
        MIN_SUSTAINED_SPEECH_FRAMES,
    )
}

/// Final audio transcription strategy when live dictation stops.
#[derive(Debug, Clone, PartialEq)]
pub enum FinalAudioPlan<'a> {
    /// Reuse already-transcribed text in 0ms (no final GPU pass needed).
    ReuseText(String),
    /// Run one final primary-model Whisper pass on `pcm_slice`, merging with `prefix` if present.
    RunWhisper {
        prefix: Option<String>,
        pcm_slice: &'a [f32],
    },
}

/// Kind of rolling-window boundary triggered during live dictation (for diagnostic tracing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RolloverKind {
    PauseBoundary,
    ContinuousWindow,
}

impl RolloverKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            RolloverKind::PauseBoundary => "pause_boundary",
            RolloverKind::ContinuousWindow => "continuous_window",
        }
    }
}

/// Diagnostic record of a window rollover event so dropped-word bugs across rollovers
/// can be tracked and reproduced from trace logs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RolloverEvent {
    pub kind: RolloverKind,
    pub sample_count: usize,
    pub prev_window_start: usize,
    pub new_window_start: usize,
    pub typed_words: usize,
    pub preserved_held_back_words: usize,
}

/// Returns normalized words present in `reference` that appear to be missing from `actual`
/// (multiset difference preserving reference order), useful for tracking dropped words in
/// diagnostic traces when comparing final primary-model text against live typed text.
pub fn detect_dropped_words(reference: &str, actual: &str) -> Vec<String> {
    let mut actual_counts = std::collections::HashMap::<String, usize>::new();
    for w in actual.split_whitespace().map(normalize_stream_word) {
        if !w.is_empty() {
            *actual_counts.entry(w).or_insert(0) += 1;
        }
    }
    let mut dropped = Vec::new();
    for w in reference.split_whitespace().map(normalize_stream_word) {
        if w.is_empty() {
            continue;
        }
        if let Some(cnt) = actual_counts.get_mut(&w) {
            if *cnt > 0 {
                *cnt -= 1;
                continue;
            }
        }
        dropped.push(w);
    }
    dropped
}

/// Output of planning a single live Whisper streaming pass before OS keystroke injection.
#[derive(Debug, Clone)]
pub struct LivePassPlan {
    pub merged_transcript: String,
    pub desired: Option<String>,
    pub delta: Option<(usize, String)>,
    pub strategy: Option<DiffStrategy>,
}

/// Output of planning the final stop reconciliation pass.
#[derive(Debug, Clone)]
pub struct FinalDictationPlan {
    pub final_text: String,
    pub delta: Option<(usize, String)>,
    pub strategy: Option<DiffStrategy>,
}

/// Single-tick cache of an incremental tail Silero VAD scan so `detect_recent_speech` and
/// `slice_window_from` share ONE O(delta) Silero call on the same tick instead of scanning the
/// same newly arrived tail twice. Always cleared at the start of `slice_window_from` and on
/// context/mute resets so it can never go stale across ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CachedTailSileroScan {
    sample_count: usize,
    target_start_abs: usize,
    bounds: Option<(usize, usize)>,
}

/// Exact production state machine driving live streaming dictation, rolling 23s windows,
/// prefix-locked target-app typing deltas, HUD preview synchronization, and final stop polish.
///
/// Used directly by both the live Tauri app and the E2E integration test suite.
#[derive(Debug, Clone)]
pub struct LiveDictationEngine {
    pub dual_model: bool,
    pub use_silero_vad: bool,
    pub vad_backend: Option<VadBackend>,
    pub vad_threshold: f32,
    pub speech_frame_peak: f32,
    pub speech_frame_rms: f32,
    pub idle_silence_peak: f32,
    pub idle_silence_rms: f32,
    pub speech_onset_detected: bool,
    pub onset_scan_cursor: usize,
    pub last_speech_sample: usize,
    pub speech_scan_cursor: usize,
    pub pending_resume_onset: Option<usize>,
    pub context_start_sample: usize,
    pub window_start_sample: usize,
    pub committed_window_prefix: String,
    /// Terminal sentence punctuation (`.`, `?`, `!`) held back from live streaming right before a
    /// `PauseBoundary` rollover so it is cleanly restored when the next utterance opens a new
    /// capitalized sentence (or when the session stops during post-rollover silence), without
    /// inserting a bogus period before a lowercase mid-sentence continuation.
    pub pending_pause_terminal_punct: Option<char>,
    pub last_rollover_had_overlap: bool,
    pub prev_transcript: String,
    pub stable_same_passes: usize,
    pub typed_text: String,
    pub last_transcript: String,
    pub last_avg_token_prob: Option<f32>,
    pub last_min_token_prob: Option<f32>,
    pub last_transcribed_samples: usize,
    pub last_typed_advance_samples: usize,
    pub idle_silence_checked_samples: usize,
    pub skipped_idle_passes: usize,
    pub locked_anchor_fallbacks: usize,
    pub stalled_new_word_passes: usize,
    pub stalled_unagreed_passes: usize,
    pub confirmed_sentence_lock_chars: usize,
    pub pause_polished_lock_chars: usize,
    /// Normalized words of the streaming (`small.en`) transcript immediately before the most recent
    /// `commit_pause_polish`, used as a shadow alignment anchor when `small.en` continues decoding
    /// past a pause-polished span whose final word(s) disagreed with `large-v3-turbo` (e.g.
    /// `small.en` "I just ran in" vs `large-v3-turbo` "I just read it.", or "the quen" vs "the Quan").
    pub pause_polish_streaming_anchor: Vec<String>,
    pub user_edit_lock_chars: usize,
    /// Monotonic prefix offset locked after a deep interior live rewrite (`backspaces >= 8`) so
    /// oscillating ASR word pairs can be fixed at most once during live streaming instead of
    /// repeatedly backspacing and retyping the same clause.
    pub live_rewrite_lock_chars: usize,
    pub last_pause_polish_attempted_speech_sample: usize,
    pub last_pause_polished_speech_sample: usize,
    pub rollover_events: Vec<RolloverEvent>,
    cached_tail_silero: Option<CachedTailSileroScan>,
}

impl LiveDictationEngine {
    pub fn new(dual_model: bool) -> Self {
        Self {
            dual_model,
            use_silero_vad: false,
            vad_backend: default_vad_backend(),
            vad_threshold: 0.025,
            speech_frame_peak: SPEECH_FRAME_PEAK,
            speech_frame_rms: SPEECH_FRAME_RMS,
            idle_silence_peak: IDLE_SILENCE_PEAK,
            idle_silence_rms: IDLE_SILENCE_RMS,
            speech_onset_detected: false,
            onset_scan_cursor: 0,
            last_speech_sample: 0,
            speech_scan_cursor: 0,
            pending_resume_onset: None,
            context_start_sample: 0,
            window_start_sample: 0,
            committed_window_prefix: String::new(),
            pending_pause_terminal_punct: None,
            last_rollover_had_overlap: false,
            prev_transcript: String::new(),
            stable_same_passes: 0,
            typed_text: String::new(),
            last_transcript: String::new(),
            last_avg_token_prob: None,
            last_min_token_prob: None,
            last_transcribed_samples: 0,
            last_typed_advance_samples: 0,
            idle_silence_checked_samples: 0,
            skipped_idle_passes: 0,
            locked_anchor_fallbacks: 0,
            stalled_new_word_passes: 0,
            stalled_unagreed_passes: 0,
            confirmed_sentence_lock_chars: 0,
            pause_polished_lock_chars: 0,
            pause_polish_streaming_anchor: Vec::new(),
            user_edit_lock_chars: 0,
            live_rewrite_lock_chars: 0,
            last_pause_polish_attempted_speech_sample: 0,
            last_pause_polished_speech_sample: 0,
            rollover_events: Vec::new(),
            cached_tail_silero: None,
        }
    }

    /// Resets per-conversation typing & transcript state when the user switches to a different
    /// app, worktree, tab, or channel while keeping live dictation running.
    /// Anchors future Whisper windows and final stop reconciliation at `sample_count` so
    /// backspaces and audio from the previous context can never leak into the new context.
    pub fn reset_for_context_switch(&mut self, sample_count: usize) {
        self.speech_onset_detected = false;
        self.onset_scan_cursor = sample_count;
        self.last_speech_sample = sample_count;
        self.speech_scan_cursor = sample_count;
        self.pending_resume_onset = None;
        self.context_start_sample = sample_count;
        self.window_start_sample = sample_count;
        self.committed_window_prefix.clear();
        self.pending_pause_terminal_punct = None;
        self.last_rollover_had_overlap = false;
        self.prev_transcript.clear();
        self.stable_same_passes = 0;
        self.typed_text.clear();
        self.last_transcript.clear();
        self.last_avg_token_prob = None;
        self.last_min_token_prob = None;
        self.last_transcribed_samples = sample_count;
        self.last_typed_advance_samples = sample_count;
        self.idle_silence_checked_samples = sample_count;
        self.stalled_new_word_passes = 0;
        self.stalled_unagreed_passes = 0;
        self.confirmed_sentence_lock_chars = 0;
        self.pause_polished_lock_chars = 0;
        self.pause_polish_streaming_anchor.clear();
        self.user_edit_lock_chars = 0;
        self.live_rewrite_lock_chars = 0;
        self.last_pause_polish_attempted_speech_sample = sample_count;
        self.last_pause_polished_speech_sample = sample_count;
        self.rollover_events.clear();
        self.cached_tail_silero = None;
    }

    /// Cleanly skips audio recorded while live dictation was paused (e.g., while the user focused
    /// the HUD itself to type a Flag note, edit a transcript, or adjust Settings) without losing
    /// already-typed text in the target app.
    pub fn skip_muted_audio(&mut self, sample_count: usize) {
        if !self.typed_text.trim().is_empty() {
            self.committed_window_prefix = self.typed_text.trim().to_string();
        } else {
            // Never promote an unconfirmed, never-typed `last_transcript` (e.g. a 1-pass breath
            // or noise hallucination like "Heh.") into `committed_window_prefix` across a mute.
            self.committed_window_prefix.clear();
            self.last_transcript.clear();
        }
        self.speech_onset_detected = false;
        self.onset_scan_cursor = sample_count;
        self.last_speech_sample = sample_count;
        self.speech_scan_cursor = sample_count;
        self.pending_resume_onset = None;
        self.window_start_sample = sample_count;
        self.pending_pause_terminal_punct = None;
        self.last_rollover_had_overlap = false;
        self.prev_transcript = self.committed_window_prefix.clone();
        self.stable_same_passes = 0;
        self.last_transcribed_samples = sample_count;
        self.last_avg_token_prob = None;
        self.last_min_token_prob = None;
        self.idle_silence_checked_samples = sample_count;
        self.stalled_new_word_passes = 0;
        self.stalled_unagreed_passes = 0;
        self.confirmed_sentence_lock_chars = self.typed_text.chars().count();
        self.pause_polished_lock_chars = self
            .typed_text
            .trim_end_matches(['.', ',', ';', '?', '!'])
            .chars()
            .count();
        self.pause_polish_streaming_anchor.clear();
        self.last_pause_polish_attempted_speech_sample = sample_count;
        self.last_pause_polished_speech_sample = sample_count;
        self.rollover_events.clear();
        self.cached_tail_silero = None;
    }

    /// Returns the absolute sample index from which `slice_window_from` will run its next
    /// incremental Silero VAD scan on a snapshot ending at `sample_count`, if applicable.
    pub fn next_incremental_silero_target(
        &self,
        base_sample: usize,
        sample_count: usize,
    ) -> Option<usize> {
        if !self.speech_onset_detected {
            let search_start_abs = self.window_start_sample.max(base_sample).min(sample_count);
            Some(
                self.onset_scan_cursor
                    .saturating_sub(1_024)
                    .max(search_start_abs)
                    .min(sample_count),
            )
        } else if sample_count > self.speech_scan_cursor {
            let frame_overlap = (MIN_SUSTAINED_SPEECH_FRAMES - 1) * SPEECH_FRAME_SAMPLES;
            let scan_from = self
                .speech_scan_cursor
                .saturating_sub(frame_overlap)
                .max(base_sample);
            const MIN_POST_SPEECH_SLEEP_SILENCE_SAMPLES: usize = 16_000 / 4; // 250ms
            let last_pass_saw_post_speech_silence = self.last_transcribed_samples
                >= self
                    .last_speech_sample
                    .saturating_add(MIN_POST_SPEECH_SLEEP_SILENCE_SAMPLES);
            let is_currently_idle = self.stable_same_passes >= 1
                && self.last_transcribed_samples > 0
                && last_pass_saw_post_speech_silence;
            let target = if is_currently_idle {
                scan_from
                    .saturating_sub(1_024)
                    .max(self.last_transcribed_samples)
                    .max(base_sample)
            } else {
                scan_from.saturating_sub(1_024).max(base_sample)
            };
            Some(target.min(sample_count))
        } else {
            None
        }
    }

    /// Scales speech-frame and idle-silence thresholds from the user's configured
    /// `stt.vad_threshold` (default `0.025`, range `0.008..=0.120`) so noisy rooms
    /// reject distant background chatter while quiet rooms stay responsive.
    pub fn with_noise_gate(mut self, vad_threshold: f32) -> Self {
        let t = if vad_threshold.is_finite() {
            vad_threshold.clamp(0.008, 0.12)
        } else {
            0.025
        };
        self.vad_threshold = t;
        self.speech_frame_rms = (t * 0.36).clamp(0.006, 0.055);
        self.speech_frame_peak = (self.speech_frame_rms * 2.6).clamp(0.020, 0.16);
        self.idle_silence_rms = (self.speech_frame_rms * 0.6).clamp(0.004, 0.030);
        self.idle_silence_peak = (self.speech_frame_peak * 0.6).clamp(0.012, 0.090);
        self
    }

    /// Enables neural Silero VAD confirmation inside `slice_window_from` (onset, pause-boundary
    /// resume rollover, and idle-silence wakeups), gracefully falling back to energy-only when
    /// the Silero GGML model is not cached on disk yet.
    pub fn with_silero_vad(mut self, enabled: bool) -> Self {
        self.use_silero_vad = enabled;
        if enabled && self.vad_backend.is_none() {
            self.vad_backend = default_vad_backend();
        }
        self
    }

    pub fn with_vad_backend(mut self, backend: VadBackend) -> Self {
        self.vad_backend = Some(backend);
        self
    }

    /// Returns the leading PCM warmup window (in 16 kHz samples) required by incremental Silero
    /// VAD scans for the current engine phase (`256ms` pre-onset; `4.096s` once actively speaking
    /// so stateless `whisper_vad_detect_speech` calls warm up Silero's LSTM reliably).
    pub fn silero_warmup_samples(&self) -> usize {
        if self.speech_onset_detected {
            SILERO_ACTIVE_WARMUP_SAMPLES
        } else {
            SILERO_PRE_ONSET_WARMUP_SAMPLES
        }
    }

    fn silero_available(&self) -> bool {
        self.use_silero_vad
            && self
                .vad_backend
                .or_else(default_vad_backend)
                .is_some_and(|b| (b.is_available)())
    }

    /// Cheap O(delta) pre-floor before running Silero VAD:
    /// - In quiet/normal rooms (`vad_threshold <= 0.035`): skips only literal digital dead-silence
    ///   (< -52 dBFS peak / -62 dBFS RMS) so Silero sees soft close-mic speech on low-gain mics
    ///   directly without double-gating on raw energy.
    /// - In strict noisy rooms (`vad_threshold > 0.035`): requires energy above ducked distant
    ///   background chatter so far-away human voices don't wake Silero.
    fn silero_prefloor_met(&self, pcm: &[f32]) -> bool {
        if pcm.is_empty() {
            return false;
        }
        let (min_peak, min_rms) = if self.vad_threshold > 0.035 {
            (
                (self.speech_frame_peak * 0.55).max(0.014),
                (self.speech_frame_rms * 0.50).max(0.004),
            )
        } else {
            (0.0025, 0.0008)
        };
        let mut offset = 0usize;
        while offset < pcm.len() {
            let end = (offset + SPEECH_FRAME_SAMPLES).min(pcm.len());
            let (peak, rms) = pcm_peak_and_rms(&pcm[offset..end]);
            if peak >= min_peak && rms >= min_rms {
                return true;
            }
            offset = end;
        }
        false
    }

    fn silero_has_human_speech(&self, pcm: &[f32], min_frames: usize) -> Option<bool> {
        let backend = self.vad_backend.or_else(default_vad_backend)?;
        (backend.has_human_speech)(pcm, min_frames)
    }

    fn count_frames_above(&self, pcm: &[f32], min_peak: f32, min_rms: f32) -> usize {
        let mut count = 0usize;
        let mut offset = 0usize;
        while offset < pcm.len() {
            let end = (offset + SPEECH_FRAME_SAMPLES).min(pcm.len());
            let (peak, rms) = pcm_peak_and_rms(&pcm[offset..end]);
            if peak >= min_peak && rms >= min_rms {
                count += 1;
            }
            offset = end;
        }
        count
    }

    fn count_active_frames(&self, pcm: &[f32]) -> usize {
        self.count_frames_above(pcm, self.speech_frame_peak, self.speech_frame_rms)
    }

    fn scan_speech_bounds(&self, pcm: &[f32], base_offset: usize) -> Option<(usize, usize)> {
        scan_consecutive_speech_bounds(
            pcm,
            base_offset,
            self.speech_frame_peak,
            self.speech_frame_rms,
            MIN_SUSTAINED_SPEECH_FRAMES,
        )
    }

    /// Gentler mid-sentence continuation scan (60ms = 3 consecutive 20ms frames at 0.65x threshold)
    /// used ONLY while the user is already actively speaking (< 2.5s since last speech), so soft
    /// close-mic words ("off", "and", "colima" — 100–300ms) never look like silence while 20–40ms
    /// keyboard/mouse clicks stay completely rejected.
    fn scan_continuation_bounds(&self, pcm: &[f32], base_offset: usize) -> Option<(usize, usize)> {
        let cont_peak = (self.speech_frame_peak * 0.65).max(0.014);
        let cont_rms = (self.speech_frame_rms * 0.62).max(0.005);
        scan_consecutive_speech_bounds(
            pcm,
            base_offset,
            cont_peak,
            cont_rms,
            MIN_SUSTAINED_SPEECH_FRAMES,
        )
    }

    /// Scans `pcm` for a genuine speech burst while rejecting completed brief impulses (e.g. a
    /// 60ms desk thump already followed by >= 200ms of silence with < 80ms of total speech).
    /// Ongoing live-edge speech (>= 60ms, < 200ms trailing silence) still wakes immediately.
    fn scan_non_impulse_speech_bounds(
        &self,
        pcm: &[f32],
        base_offset: usize,
        allow_continuation: bool,
    ) -> Option<(usize, usize)> {
        let sample_end = base_offset.saturating_add(pcm.len());
        let is_genuine_burst = |first: usize, last: usize, peak_th: f32, rms_th: f32| -> bool {
            if sample_end.saturating_sub(last) < 16_000 / 5 {
                return true;
            }
            let rel_first = first.saturating_sub(base_offset).min(pcm.len());
            self.count_frames_above(&pcm[rel_first..], peak_th, rms_th) >= MIN_WINDOW_SPEECH_FRAMES
        };

        if let Some((first, last)) = self.scan_speech_bounds(pcm, base_offset) {
            if is_genuine_burst(first, last, self.speech_frame_peak, self.speech_frame_rms) {
                return Some((first, last));
            }
        }
        if allow_continuation {
            let cont_peak = (self.speech_frame_peak * 0.65).max(0.014);
            let cont_rms = (self.speech_frame_rms * 0.62).max(0.005);
            if let Some((first, last)) = self.scan_continuation_bounds(pcm, base_offset) {
                if is_genuine_burst(first, last, cont_peak, cont_rms) {
                    return Some((first, last));
                }
            }
        }
        None
    }

    fn find_onset(&self, pcm: &[f32]) -> Option<usize> {
        if let Some((first, _)) = self.scan_speech_bounds(pcm, 0) {
            return Some(first);
        }
        if pcm.len() >= 16_000 {
            let fallback_peak = (self.speech_frame_peak * 0.72).max(0.016);
            let fallback_rms = (self.speech_frame_rms * 0.72).max(0.005);
            if let Some((first, _)) =
                scan_consecutive_speech_bounds(pcm, 0, fallback_peak, fallback_rms, 5)
            {
                return Some(first);
            }
        }
        None
    }

    /// Runs Silero VAD on `pcm_slice` covering `[target_start_abs..sample_count]` with up to
    /// 256ms of leading context purely to warm up Silero's LSTM.
    ///
    /// Returns:
    /// - `None` if Silero VAD is disabled or not cached on disk (caller falls back to energy).
    /// - `Some(Some((abs_first, abs_last)))` if sustained human speech (>= 64ms) is detected at or
    ///   after `target_start_abs`.
    /// - `Some(None)` if Silero confirms only non-speech (silence, keyboard typing, mouse clicks).
    fn silero_speech_bounds_in_range(
        &self,
        pcm_slice: &[f32],
        base_sample: usize,
        target_start_abs: usize,
    ) -> Option<Option<(usize, usize)>> {
        self.silero_speech_bounds_in_range_cached(pcm_slice, base_sample, target_start_abs, None)
    }

    fn silero_speech_bounds_in_range_cached(
        &self,
        pcm_slice: &[f32],
        base_sample: usize,
        target_start_abs: usize,
        cached: Option<CachedTailSileroScan>,
    ) -> Option<Option<(usize, usize)>> {
        if !self.use_silero_vad {
            return None;
        }
        let sample_count = base_sample.saturating_add(pcm_slice.len());
        let clamped_target = target_start_abs.max(base_sample).min(sample_count);
        if clamped_target >= sample_count {
            return Some(None);
        }
        if let Some(hit) = cached {
            if hit.sample_count == sample_count && hit.target_start_abs == clamped_target {
                return Some(hit.bounds);
            }
        }
        // Prepend leading context for Silero LSTM warmup only (256ms pre-onset; 4.096s once
        // speech onset is active so sustained vowels and quiet close-mic phrases never collapse
        // under cold-start LSTM reset).
        let warmup = self.silero_warmup_samples();
        let ctx_start_abs = clamped_target.saturating_sub(warmup).max(base_sample);
        let rel_ctx = ctx_start_abs - base_sample;
        let min_rel_sample = clamped_target - ctx_start_abs;
        let backend = self.vad_backend.or_else(default_vad_backend)?;
        let bounds = (backend.speech_sample_bounds_from)(&pcm_slice[rel_ctx..], min_rel_sample, 2)?
            .map(|(f, l)| {
                (
                    ctx_start_abs.saturating_add(f).min(sample_count),
                    ctx_start_abs.saturating_add(l).min(sample_count),
                )
            });
        Some(bounds)
    }

    fn has_speech(&self, pcm: &[f32]) -> bool {
        if self.use_silero_vad {
            if !self.silero_prefloor_met(pcm) {
                return false;
            }
            if let Some(is_speech) = self.silero_has_human_speech(pcm, 2) {
                return is_speech;
            }
        }
        self.scan_speech_bounds(pcm, 0).is_some()
    }

    fn is_idle_silence(&self, pcm: &[f32]) -> bool {
        if pcm.is_empty() {
            return true;
        }
        let (peak, rms) = pcm_peak_and_rms(pcm);
        peak < self.idle_silence_peak && rms < self.idle_silence_rms
    }

    fn trim_trailing_silence<'a>(&self, pcm: &'a [f32]) -> &'a [f32] {
        self.trim_trailing_silence_with_known_silero(pcm, None)
    }

    fn trim_trailing_silence_with_known_silero<'a>(
        &self,
        pcm: &'a [f32],
        known_silero_last_speech_rel: Option<usize>,
    ) -> &'a [f32] {
        // Inside an already-active speech window, use a gentler 2-frame (40ms) tail scan at
        // 0.70x threshold + 450ms post-roll so fast, soft unstressed word endings (e.g. "capture")
        // are never clipped while dead 1–4s post-speech room noise is still trimmed cleanly.
        let tail_peak = (self.speech_frame_peak * 0.70).max(0.016);
        let tail_rms = (self.speech_frame_rms * 0.70).max(0.005);
        let energy_last = scan_consecutive_speech_bounds(pcm, 0, tail_peak, tail_rms, 2)
            .map(|(_, last)| last);
        let last_speech = match (energy_last, known_silero_last_speech_rel) {
            (Some(e), Some(s)) => Some(e.max(s.min(pcm.len()))),
            (Some(e), None) => Some(e),
            (None, Some(s)) => Some(s.min(pcm.len())),
            (None, None) => None,
        };
        if let Some(mut last_speech) = last_speech {
            if known_silero_last_speech_rel.is_none()
                && pcm.len().saturating_sub(last_speech) >= MIN_TRIM_TRAILING_SILENCE_SAMPLES
            {
                // Before slicing off trailing audio on energy alone, check Silero VAD (when
                // enabled) so soft trailing words (e.g. "cuts off" tapering at sentence end)
                // confirmed as human speech are never clipped before Whisper sees them.
                if let Some(Some((_, vad_last))) =
                    self.silero_speech_bounds_in_range(pcm, 0, last_speech)
                {
                    last_speech = last_speech.max(vad_last);
                }
            }
            if pcm.len().saturating_sub(last_speech) >= MIN_TRIM_TRAILING_SILENCE_SAMPLES {
                let end = (last_speech + TRAILING_SILENCE_POSTROLL_SAMPLES).min(pcm.len());
                if end >= MIN_LIVE_WINDOW_SAMPLES {
                    return &pcm[..end];
                }
            }
        }
        pcm
    }

    fn trim_outer_silence<'a>(&self, pcm: &'a [f32]) -> &'a [f32] {
        let trimmed_leading = if let Some(mut onset) = self.find_onset(pcm) {
            if onset >= MIN_TRIM_LEADING_SILENCE_SAMPLES {
                if let Some(Some((vad_first, _))) =
                    self.silero_speech_bounds_in_range(&pcm[..onset], 0, 0)
                {
                    onset = onset.min(vad_first);
                }
            }
            if onset >= MIN_TRIM_LEADING_SILENCE_SAMPLES {
                let start = onset.saturating_sub(LEADING_SILENCE_PREROLL_SAMPLES);
                &pcm[start..]
            } else {
                pcm
            }
        } else {
            pcm
        };
        self.trim_trailing_silence(trimmed_leading)
    }

    /// Walks `final_onset` backward across any immediately preceding soft speech frames (up to
    /// 500ms, never crossing `floor_abs`) and subtracts `LEADING_SILENCE_PREROLL_SAMPLES`, so a
    /// pause-boundary rollover window always lands in the silence valley before the resumed clause
    /// rather than slicing mid-word through a soft opening syllable.
    fn align_rollover_window_start_to_silence_valley(
        &self,
        pcm_slice: &[f32],
        base_sample: usize,
        final_onset: usize,
        floor_abs: usize,
    ) -> usize {
        const MAX_PRE_ONSET_WALKBACK_SAMPLES: usize = 8_000; // 500ms
        let soft_peak = (self.speech_frame_peak * 0.35).max(0.006);
        let soft_rms = (self.speech_frame_rms * 0.30).max(0.002);

        let min_walk_abs = final_onset
            .saturating_sub(MAX_PRE_ONSET_WALKBACK_SAMPLES)
            .max(floor_abs)
            .max(base_sample);
        let mut cursor = final_onset.max(min_walk_abs);
        let mut true_onset = cursor;
        let mut quiet_streak = 0usize;
        while cursor > min_walk_abs {
            let prev = cursor
                .saturating_sub(SPEECH_FRAME_SAMPLES)
                .max(min_walk_abs);
            let rel_s = prev - base_sample;
            let rel_e = cursor.saturating_sub(base_sample).min(pcm_slice.len());
            if rel_s >= rel_e {
                break;
            }
            let (peak, rms) = pcm_peak_and_rms(&pcm_slice[rel_s..rel_e]);
            if peak >= soft_peak && rms >= soft_rms {
                true_onset = prev;
                quiet_streak = 0;
            } else {
                quiet_streak += 1;
                if quiet_streak >= 3 {
                    break;
                }
            }
            cursor = prev;
        }
        true_onset
            .saturating_sub(LEADING_SILENCE_PREROLL_SAMPLES)
            .max(floor_abs)
    }

    fn commit_prefix_and_roll_window(
        &mut self,
        new_window_start: usize,
        kind: RolloverKind,
        sample_count: usize,
    ) {
        let typed = self.typed_text.trim();
        let typed_words = typed.split_whitespace().count();
        let mut preserved_held_back_words = 0usize;

        let anchor = if !typed.is_empty() {
            let last = self.last_transcript.trim();
            // On a pause-boundary rollover (no audio overlap with the new window), preserve any
            // held-back uncommitted trailing words already transcribed by Whisper before the pause
            // (e.g. a fast trailing word like "capture" held back by the 1-word stability window).
            // On a continuous rollover, the new window carries 5s–10s of audio overlap so we anchor
            // strictly on confirmed `typed_text` (never freezing an unconfirmed 1-pass tail).
            if kind == RolloverKind::PauseBoundary && !last.is_empty() {
                if let Some(diff) =
                    compute_safe_tail_diff_detailed(typed, last, MAX_LIVE_BACKSPACES)
                {
                    let merged = apply_tail_edit(typed, diff.backspaces, &diff.insert);
                    let merged_words = merged.split_whitespace().count();
                    let added = merged_words.saturating_sub(typed_words);
                    if added > 0 && added <= 4 {
                        preserved_held_back_words = added;
                        merged
                    } else {
                        typed.to_string()
                    }
                } else {
                    typed.to_string()
                }
            } else {
                typed.to_string()
            }
        } else {
            // Nothing was ever confirmed or typed into the focused app (e.g. a single unconfirmed
            // opening breath/sigh pass like "Heh." that was held back by 2-pass confirmation).
            // Never promote an unconfirmed, never-typed `last_transcript` into
            // `committed_window_prefix` — discard it cleanly as we roll past the silence.
            String::new()
        };
        let prev_window_start = self.window_start_sample;
        let pending_punct = if kind == RolloverKind::PauseBoundary
            && !anchor.is_empty()
            && !anchor.ends_with(['.', '?', '!', ':', ';', ','])
        {
            let last = self.last_transcript.trim();
            let last_punct = last.chars().last().filter(|c| matches!(c, '.' | '?' | '!'));
            let anchor_last_word = anchor
                .split_whitespace()
                .last()
                .map(normalize_stream_word)
                .unwrap_or_default();
            let last_word = last
                .split_whitespace()
                .last()
                .map(normalize_stream_word)
                .unwrap_or_default();
            if !anchor_last_word.is_empty() && anchor_last_word == last_word {
                last_punct
            } else {
                None
            }
        } else {
            None
        };
        if !anchor.is_empty() {
            self.committed_window_prefix = anchor;
            self.pending_pause_terminal_punct = pending_punct;
        } else {
            self.committed_window_prefix.clear();
            self.pending_pause_terminal_punct = None;
            self.last_transcript.clear();
        }
        self.window_start_sample = new_window_start;
        self.last_rollover_had_overlap = kind == RolloverKind::ContinuousWindow;
        self.prev_transcript = self.committed_window_prefix.clone();
        self.stable_same_passes = 0;
        self.stalled_new_word_passes = 0;
        self.stalled_unagreed_passes = 0;
        self.pause_polish_streaming_anchor.clear();
        if kind == RolloverKind::PauseBoundary {
            self.confirmed_sentence_lock_chars = self
                .confirmed_sentence_lock_chars
                .max(self.typed_text.chars().count());
        }
        self.idle_silence_checked_samples = new_window_start;
        if kind == RolloverKind::PauseBoundary {
            self.last_pause_polish_attempted_speech_sample = new_window_start;
            self.last_pause_polished_speech_sample = new_window_start;
        }
        if self.rollover_events.len() >= 64 {
            self.rollover_events.remove(0);
        }
        self.rollover_events.push(RolloverEvent {
            kind,
            sample_count,
            prev_window_start,
            new_window_start,
            typed_words,
            preserved_held_back_words,
        });
    }

    /// Applies speech-onset pre-gating, pause-boundary utterance rollover, idle-silence pause
    /// skipping, and 25s rolling-window rollover on a suffix slice starting at `base_sample`
    /// (avoiding O(N²) full-recording clones on long dictations), returning the active PCM slice
    /// to feed Whisper (or `None` when no GPU pass is needed).
    pub fn slice_window_from<'a>(
        &mut self,
        base_sample: usize,
        pcm_slice: &'a [f32],
    ) -> Option<&'a [f32]> {
        let cached_tail = self.cached_tail_silero.take();
        let sample_count = base_sample.saturating_add(pcm_slice.len());

        let frame_overlap = (MIN_SUSTAINED_SPEECH_FRAMES - 1) * SPEECH_FRAME_SAMPLES;

        const MIN_POST_SPEECH_SLEEP_SILENCE_SAMPLES: usize = 16_000 / 4; // 250ms
        let last_pass_saw_post_speech_silence = self.last_transcribed_samples
            >= self
                .last_speech_sample
                .saturating_add(MIN_POST_SPEECH_SLEEP_SILENCE_SAMPLES);
        let is_currently_idle = self.stable_same_passes >= 1
            && self.last_transcribed_samples > 0
            && last_pass_saw_post_speech_silence;

        // 1. Speech-onset pre-gate: require sustained human speech across 350ms so keypresses,
        //    sustained mechanical typing, mouse clicks, and sighs never wake Whisper during
        //    always-on dictation.
        //    When Silero VAD is available, run it directly and incrementally (O(delta) + 256ms
        //    warmup) without double-gating on raw energy so soft low-gain microphones wake on the
        //    very first syllable while digital dead-silence costs 0 ms.
        let mut step2_scanned_silero = false;
        if !self.speech_onset_detected {
            let search_start_abs = self.window_start_sample.max(base_sample).min(sample_count);
            if self.silero_available() {
                let scan_target = self
                    .onset_scan_cursor
                    .saturating_sub(1_024)
                    .max(search_start_abs)
                    .min(sample_count);
                let rel_scan = scan_target - base_sample;
                let has_exact_cache = cached_tail.is_some_and(|hit| {
                    hit.sample_count == sample_count && hit.target_start_abs == scan_target
                });
                if !has_exact_cache && !self.silero_prefloor_met(&pcm_slice[rel_scan..]) {
                    self.onset_scan_cursor = sample_count;
                    if sample_count.saturating_sub(self.window_start_sample) >= 16_000 * 2 {
                        self.window_start_sample = sample_count
                            .saturating_sub(6_400)
                            .max(self.window_start_sample);
                    }
                    return None;
                }
                match self.silero_speech_bounds_in_range_cached(
                    pcm_slice,
                    base_sample,
                    scan_target,
                    cached_tail,
                ) {
                    Some(Some((vad_first, vad_last))) => {
                        if sample_count.saturating_sub(vad_first) < MIN_SPEECH_AFTER_ONSET_SAMPLES {
                            // Keep `vad_first` anchored for the next poll without rescanning
                            // earlier silence.
                            self.onset_scan_cursor = vad_first;
                            return None;
                        }
                        self.speech_onset_detected = true;
                        if vad_first.saturating_sub(self.window_start_sample)
                            >= MIN_TRIM_LEADING_SILENCE_SAMPLES
                        {
                            self.window_start_sample = vad_first
                                .saturating_sub(LEADING_SILENCE_PREROLL_SAMPLES)
                                .max(self.context_start_sample);
                        }
                        self.last_speech_sample = vad_last.min(sample_count);
                        self.speech_scan_cursor = sample_count;
                        self.onset_scan_cursor = sample_count;
                    }
                    Some(None) => {
                        // Signal crossed dead-silence pre-floor (e.g. loud mechanical keyboard
                        // typing), but Silero VAD confirmed zero human speech. Keep onset
                        // unlatched and trim stale noise while retaining 400ms of trailing context.
                        self.onset_scan_cursor = sample_count;
                        self.skipped_idle_passes += 1;
                        if sample_count.saturating_sub(self.window_start_sample) >= 8_000 {
                            self.window_start_sample = sample_count
                                .saturating_sub(6_400)
                                .max(self.window_start_sample);
                        }
                        return None;
                    }
                    None => {
                        // Backend unexpectedly returned unavailable; fall back to energy onset.
                        let rel_search = search_start_abs - base_sample;
                        let rel_onset = self.find_onset(&pcm_slice[rel_search..])?;
                        let onset = search_start_abs + rel_onset;
                        if sample_count.saturating_sub(onset) < MIN_SPEECH_AFTER_ONSET_SAMPLES
                            || self.count_active_frames(&pcm_slice[rel_search + rel_onset..])
                                < MIN_WINDOW_SPEECH_FRAMES
                        {
                            return None;
                        }
                        self.speech_onset_detected = true;
                        if onset.saturating_sub(self.window_start_sample)
                            >= MIN_TRIM_LEADING_SILENCE_SAMPLES
                        {
                            self.window_start_sample = onset
                                .saturating_sub(LEADING_SILENCE_PREROLL_SAMPLES)
                                .max(self.context_start_sample);
                        }
                        self.last_speech_sample = self
                            .scan_speech_bounds(&pcm_slice[rel_search..], search_start_abs)
                            .map(|(_, last)| last)
                            .unwrap_or(sample_count);
                        self.speech_scan_cursor = sample_count;
                        self.onset_scan_cursor = sample_count;
                    }
                }
            } else {
                let rel_search = search_start_abs - base_sample;
                let Some(rel_onset) = self.find_onset(&pcm_slice[rel_search..]) else {
                    self.onset_scan_cursor = sample_count;
                    if sample_count.saturating_sub(self.window_start_sample) >= 16_000 * 2 {
                        self.window_start_sample = sample_count
                            .saturating_sub(6_400)
                            .max(self.window_start_sample);
                    }
                    return None;
                };
                let onset = search_start_abs + rel_onset;
                if sample_count.saturating_sub(onset) < MIN_SPEECH_AFTER_ONSET_SAMPLES
                    || self.count_active_frames(&pcm_slice[rel_search + rel_onset..])
                        < MIN_WINDOW_SPEECH_FRAMES
                {
                    return None;
                }
                self.speech_onset_detected = true;
                if onset.saturating_sub(self.window_start_sample)
                    >= MIN_TRIM_LEADING_SILENCE_SAMPLES
                {
                    self.window_start_sample = onset
                        .saturating_sub(LEADING_SILENCE_PREROLL_SAMPLES)
                        .max(self.context_start_sample);
                }
                self.last_speech_sample = self
                    .scan_speech_bounds(&pcm_slice[rel_search..], search_start_abs)
                    .map(|(_, last)| last)
                    .unwrap_or(sample_count);
                self.speech_scan_cursor = sample_count;
                self.onset_scan_cursor = sample_count;
            }
        } else if sample_count > self.speech_scan_cursor {
            // 2. Incremental sustained-speech/pause tracker (O(delta)):
            //    - When Silero VAD is active, run it directly on the newly arrived delta (+256ms
            //      warmup) whenever the delta rises above dead silence. Soft trailing words and
            //      quiet resumed speech are tracked cleanly across any mic sensitivity, while
            //      mechanical typing and clicks are rejected without touching `last_speech_sample`.
            //    - When Silero is unavailable, fall back to energy-based sustained-frame scanning.
            let scan_from = self
                .speech_scan_cursor
                .saturating_sub(frame_overlap)
                .max(base_sample);
            self.speech_scan_cursor = sample_count;
            let rel_scan = scan_from - base_sample;
            let active_window_len =
                self.last_speech_sample.saturating_sub(self.window_start_sample);
            let ended_with_sentence_punct = self
                .typed_text
                .trim_end()
                .ends_with(['.', '?', '!'])
                || (self.stable_same_passes >= 1
                    && self
                        .last_transcript
                        .trim_end()
                        .ends_with(['.', '?', '!']));
            let rollover_pause_threshold = if active_window_len
                >= SENTENCE_PAUSE_ROLLOVER_MIN_WINDOW_SAMPLES
                && ended_with_sentence_punct
                && (!self.dual_model
                    || self.last_pause_polished_speech_sample >= self.last_speech_sample)
            {
                SENTENCE_PAUSE_ROLLOVER_SILENCE_SAMPLES
            } else if active_window_len >= PAUSE_ROLLOVER_LONG_WINDOW_THRESHOLD {
                LONG_WINDOW_PAUSE_ROLLOVER_SAMPLES
            } else {
                PAUSE_ROLLOVER_SILENCE_SAMPLES
            };

            let confirmed = if self.silero_available() {
                let silero_target = if is_currently_idle {
                    scan_from
                        .saturating_sub(1_024)
                        .max(self.last_transcribed_samples)
                        .max(base_sample)
                } else {
                    scan_from.saturating_sub(1_024).max(base_sample)
                };
                let has_exact_cache = cached_tail.is_some_and(|hit| {
                    hit.sample_count == sample_count && hit.target_start_abs == silero_target
                });
                if has_exact_cache || self.silero_prefloor_met(&pcm_slice[rel_scan..]) {
                    match self.silero_speech_bounds_in_range_cached(
                        pcm_slice,
                        base_sample,
                        silero_target,
                        cached_tail,
                    ) {
                        Some(bounds) => {
                            step2_scanned_silero = true;
                            bounds
                        }
                        None => {
                            let in_mid_sentence = sample_count
                                .saturating_sub(self.last_speech_sample)
                                < MID_SENTENCE_CONTINUATION_SAMPLES;
                            self.scan_non_impulse_speech_bounds(
                                &pcm_slice[rel_scan..],
                                scan_from,
                                in_mid_sentence,
                            )
                        }
                    }
                } else {
                    None
                }
            } else {
                let in_mid_sentence = sample_count.saturating_sub(self.last_speech_sample)
                    < MID_SENTENCE_CONTINUATION_SAMPLES;
                self.scan_non_impulse_speech_bounds(
                    &pcm_slice[rel_scan..],
                    scan_from,
                    in_mid_sentence,
                )
            };

            if let Some((conf_first, conf_last)) = confirmed {
                let conf_gap = conf_first.saturating_sub(self.last_speech_sample);
                let has_committed_speech = !self.typed_text.trim().is_empty()
                    || !self.last_transcript.trim().is_empty();
                if conf_gap >= rollover_pause_threshold
                    && self.pending_resume_onset.is_none()
                    && has_committed_speech
                {
                    self.pending_resume_onset = Some(conf_first);
                }
                // Never advance `last_speech_sample` from an unverified post-pause candidate:
                // if Step 3 rejects it as a cough/click false start, `last_speech_sample` must
                // remain at the prior real speech end so idle-silence sleep & rollover stay intact.
                if self.pending_resume_onset.is_none() && conf_last > self.last_speech_sample {
                    self.last_speech_sample = conf_last;
                }
            }
        }

        // 3. Complete pause-boundary rollover once >=250ms of genuinely sustained resumed speech
        //    has arrived; discard brief cough/sigh/click/typing false starts.
        if let Some(resume_onset) = self.pending_resume_onset {
            if sample_count.saturating_sub(resume_onset) < MIN_SPEECH_AFTER_RESUME_SAMPLES {
                return None;
            }
            self.pending_resume_onset = None;
            let prev_last_speech = self.last_speech_sample;
            let roll_floor = prev_last_speech
                .saturating_add(3_200)
                .max(self.window_start_sample)
                .max(self.context_start_sample);
            // Look back up to 500ms before `resume_onset` (while staying past the prior utterance's
            // end) so a resumed clause opening with a soft syllable never gets sliced mid-word.
            let resume_search_start = resume_onset
                .saturating_sub(8_000)
                .max(roll_floor)
                .max(base_sample)
                .min(resume_onset);
            let rel_resume = resume_onset.saturating_sub(base_sample).min(pcm_slice.len());
            let verified_onset = match self.silero_speech_bounds_in_range(
                pcm_slice,
                base_sample,
                resume_search_start,
            ) {
                Some(Some((vad_first, vad_last))) => {
                    if vad_last > self.last_speech_sample {
                        self.last_speech_sample = vad_last.min(sample_count);
                    }
                    Some(vad_first.min(resume_onset))
                }
                Some(None) => None,
                None => {
                    if self.count_active_frames(&pcm_slice[rel_resume..])
                        >= MIN_WINDOW_SPEECH_FRAMES
                    {
                        let detected_last = self
                            .scan_speech_bounds(&pcm_slice[rel_resume..], resume_onset)
                            .map(|(_, last)| last)
                            .unwrap_or(sample_count);
                        if detected_last > self.last_speech_sample {
                            self.last_speech_sample = detected_last.min(sample_count);
                        }
                        Some(resume_onset)
                    } else {
                        None
                    }
                }
            };
            let Some(final_onset) = verified_onset else {
                self.idle_silence_checked_samples = sample_count;
                self.skipped_idle_passes += 1;
                return None;
            };
            let new_start = self.align_rollover_window_start_to_silence_valley(
                pcm_slice,
                base_sample,
                final_onset,
                roll_floor,
            );
            self.commit_prefix_and_roll_window(new_start, RolloverKind::PauseBoundary, sample_count);
        }

        // 4. Idle-silence pause skip: once the trailing word has stabilized and been pause-committed,
        //    keep Whisper completely asleep during room noise, typing, mouse clicks, and sighs until
        //    sustained human speech arrives.
        let last_pass_saw_post_speech_silence = self.last_transcribed_samples
            >= self
                .last_speech_sample
                .saturating_add(MIN_POST_SPEECH_SLEEP_SILENCE_SAMPLES);
        if self.stable_same_passes >= 1
            && self.last_transcribed_samples > 0
            && last_pass_saw_post_speech_silence
            && sample_count > self.last_transcribed_samples
        {
            let check_from = self
                .idle_silence_checked_samples
                .saturating_sub(frame_overlap)
                .max(self.last_transcribed_samples)
                .max(base_sample)
                .min(sample_count);
            let rel_check = check_from - base_sample;
            let has_new_speech = if self.silero_available() {
                if step2_scanned_silero {
                    // Step 2 already ran incremental Silero over the new delta up to
                    // `sample_count`; any confirmed human speech already updated
                    // `last_speech_sample` (clearing `last_pass_saw_post_speech_silence`).
                    false
                } else if self.silero_prefloor_met(&pcm_slice[rel_check..]) {
                    let silero_target = check_from
                        .saturating_sub(1_024)
                        .max(self.last_transcribed_samples);
                    matches!(
                        self.silero_speech_bounds_in_range(pcm_slice, base_sample, silero_target),
                        Some(Some(_))
                    )
                } else {
                    false
                }
            } else {
                let in_mid_sentence = sample_count.saturating_sub(self.last_speech_sample)
                    < MID_SENTENCE_CONTINUATION_SAMPLES;
                self.scan_non_impulse_speech_bounds(
                    &pcm_slice[rel_check..],
                    check_from,
                    in_mid_sentence,
                )
                .is_some()
            };
            if check_from < sample_count && !has_new_speech {
                self.idle_silence_checked_samples = sample_count;
                self.skipped_idle_passes += 1;

                // Keep `window_start_sample` bounded during long Always-On idle pauses so
                // `audio.rs` compacts the rolling 16 kHz PCM buffer (preventing ~230 MB/hr
                // unbounded RAM growth and escalating 25 Hz clone+DSP cost).
                let idle_window_len = sample_count.saturating_sub(self.window_start_sample);
                if self.window_start_sample > self.last_speech_sample {
                    // Already rolled past the previous utterance: slide the silent tail cheaply
                    // just like pre-onset Step 1 so snapshots stay <= 2s (~128 KB).
                    if idle_window_len >= 16_000 * 2 {
                        self.window_start_sample = sample_count
                            .saturating_sub(6_400)
                            .max(self.window_start_sample)
                            .max(self.context_start_sample);
                    }
                } else {
                    let pause_polish_done_or_expired = !self.dual_model
                        || self.last_speech_sample <= self.last_pause_polish_attempted_speech_sample
                        || idle_window_len > 16_000 * 24;
                    if idle_window_len >= LIVE_WINDOW_ROLLOVER_SAMPLES
                        && pause_polish_done_or_expired
                    {
                        let new_start = sample_count
                            .saturating_sub(6_400)
                            .max(self.window_start_sample)
                            .max(self.context_start_sample);
                        self.commit_prefix_and_roll_window(
                            new_start,
                            RolloverKind::PauseBoundary,
                            sample_count,
                        );
                        // Stay asleep in Step 4 until sustained new speech arrives.
                        self.stable_same_passes = 1;
                        self.last_transcribed_samples = sample_count;
                        self.idle_silence_checked_samples = sample_count;
                    }
                }
                return None;
            }
        }

        // 5. Rolling 16s window rollover for long continuous dictation without pauses.
        //    Keep a generous 5s overlap — and pull even earlier (up to 10s carry-over) if
        //    `typed_text` lagged behind fast speech — so uncommitted words are NEVER chopped off.
        if sample_count.saturating_sub(self.window_start_sample) >= LIVE_WINDOW_ROLLOVER_SAMPLES {
            let default_start = sample_count.saturating_sub(LIVE_WINDOW_OVERLAP_SAMPLES);
            let lagged_start = if self.last_typed_advance_samples > self.window_start_sample {
                self.last_typed_advance_samples
                    .saturating_sub(16_000 * 2)
                    .max(sample_count.saturating_sub(MAX_ROLLOVER_CARRYOVER_SAMPLES))
            } else {
                default_start
            };
            let new_start = default_start
                .min(lagged_start)
                .max(self.context_start_sample)
                .max(self.window_start_sample);
            self.commit_prefix_and_roll_window(
                new_start,
                RolloverKind::ContinuousWindow,
                sample_count,
            );
        }

        // 5b. Mid-utterance stall recovery:
        //     - If Whisper produced 2 consecutive AGREED passes with new words
        //       (`stalled_new_word_passes >= 2`) that could not safely diff onto the locked prefix
        //       (e.g. an earlier locked sentence mutated while the trailing words were short
        //       stopwords), commit `typed_text` and roll forward so live tracking never freezes.
        //     - If consecutive passes haven't even agreed with each other
        //       (`stalled_unagreed_passes`, e.g. fast streaming model oscillating "works more well"
        //       <-> "works my mom" across 300ms), wait for >= 5 consecutive unagreed passes on a
        //       >= 5s window before rolling so we never prematurely lock unpolished fast-model
        //       garbage out of `large-v3-turbo`'s pause/final polish audio window.
        let active_window_len = sample_count.saturating_sub(self.window_start_sample);
        if !self.typed_text.trim().is_empty()
            && ((self.stalled_new_word_passes >= 2 && active_window_len >= 16_000 * 3)
                || (self.stalled_unagreed_passes >= 5 && active_window_len >= 16_000 * 5))
        {
            let new_start = sample_count
                .saturating_sub(16_000 * 2)
                .max(self.context_start_sample)
                .max(self.window_start_sample);
            if new_start > self.window_start_sample {
                self.commit_prefix_and_roll_window(
                    new_start,
                    RolloverKind::ContinuousWindow,
                    sample_count,
                );
            }
        }

        let start = self.window_start_sample.max(base_sample).min(sample_count);
        let rel_start = start - base_sample;
        // When Steps 1-3 already ran incremental Silero up to `sample_count` and confirmed speech
        // inside this window, pass `last_speech_sample` directly to `trim_trailing_silence` so
        // quiet mics never re-run Silero on 1-10s of trailing audio on every streaming pass.
        let known_silero_last_speech_rel = if self.silero_available()
            && self.speech_onset_detected
            && self.speech_scan_cursor >= sample_count
            && self.pending_resume_onset.is_none()
            && self.last_speech_sample >= start
        {
            Some(self.last_speech_sample - start)
        } else {
            None
        };
        // Trim dead trailing silence (>= 600ms after the last active speech frame) on LIVE passes
        // too — not only on final stop — so pausing during always-on dictation never feeds 1–3s of
        // quiet room noise to Whisper and triggers trailing "Thank you." / "Thanks for watching!".
        let window = self.trim_trailing_silence_with_known_silero(
            &pcm_slice[rel_start..],
            known_silero_last_speech_rel,
        );
        if window.len() < MIN_LIVE_WINDOW_SAMPLES {
            return None;
        }
        // Never run Whisper on a window that contains only room silence / single-sample clicks
        // (prevents both opening and post-rollover "Thank you." / "Thanks for watching!" hallucinations).
        // When Steps 1-3 ALREADY confirmed sustained speech strictly inside `[start..window_end]`
        // (at least 64ms / 2 Silero frames after `start`) and the window passes the cheap dead-silence
        // prefloor, skip the redundant full-window 4-16s Silero LSTM rescan (saves 15-230ms/pass).
        let window_end = start.saturating_add(window.len());
        let window_speech_already_confirmed = self.speech_onset_detected
            && self.last_speech_sample >= start.saturating_add(1_024)
            && self.last_speech_sample <= window_end
            && self.silero_prefloor_met(window);
        if !window_speech_already_confirmed && !self.has_speech(window) {
            self.skipped_idle_passes += 1;
            return None;
        }
        Some(window)
    }

    /// Same as [`Self::slice_window_from`], returning relative `(start, end)` bounds into
    /// `pcm_slice` so callers can trim an owned `Vec<f32>` in place without cloning the full
    /// audio window before Whisper inference.
    pub fn slice_window_bounds_from(
        &mut self,
        base_sample: usize,
        pcm_slice: &[f32],
    ) -> Option<(usize, usize)> {
        let win = self.slice_window_from(base_sample, pcm_slice)?;
        let sample_count = base_sample.saturating_add(pcm_slice.len());
        let rel_start = self
            .window_start_sample
            .max(base_sample)
            .min(sample_count)
            - base_sample;
        let rel_end = rel_start.saturating_add(win.len()).min(pcm_slice.len());
        debug_assert_eq!(win.len(), rel_end - rel_start);
        Some((rel_start, rel_end))
    }

    /// Convenience wrapper over `slice_window_from(0, pcm_16k)` when the full recording slice is available.
    pub fn slice_window<'a>(&mut self, pcm_16k: &'a [f32]) -> Option<&'a [f32]> {
        self.slice_window_from(0, pcm_16k)
    }

    /// Returns true if `pcm` contains sustained human speech frames above this engine's noise gate.
    pub fn has_speech_in_slice(&self, pcm: &[f32]) -> bool {
        self.has_speech(pcm)
    }

    /// Returns `true` when Silero VAD is enabled on this engine and a VAD backend is registered.
    pub fn uses_silero_vad(&self) -> bool {
        self.use_silero_vad && self.vad_backend.or_else(default_vad_backend).is_some()
    }

    /// Returns `true` if `pcm_with_context[target_offset..]` contains sustained human speech,
    /// using `pcm_with_context[..target_offset]` strictly as Silero LSTM warmup context so
    /// speech from earlier in the buffer never leaks into a quiet recent poll tick.
    pub fn has_speech_in_tail(&self, pcm_with_context: &[f32], target_offset: usize) -> bool {
        let target = target_offset.min(pcm_with_context.len());
        let tail = &pcm_with_context[target..];
        if tail.is_empty() {
            return false;
        }
        if self.use_silero_vad {
            if !self.silero_prefloor_met(tail) {
                return false;
            }
            if let Some(bounds) = self.silero_speech_bounds_in_range(pcm_with_context, 0, target) {
                return bounds.is_some();
            }
        }
        self.scan_speech_bounds(tail, 0).is_some()
    }

    /// Checks whether the trailing `target_len` samples of `pcm_slice` (starting at `base_sample`)
    /// contain sustained human speech AND primes the single-tick incremental Silero cache so the
    /// subsequent `slice_window_from` / `slice_window_bounds_from` call on the same snapshot reuses
    /// the exact same O(delta) Silero scan with zero redundant VAD work.
    pub fn probe_recent_speech_tail_and_prime_cache(
        &mut self,
        base_sample: usize,
        pcm_slice: &[f32],
        target_len: usize,
    ) -> bool {
        let sample_count = base_sample.saturating_add(pcm_slice.len());
        let clamped_target_len = target_len.min(pcm_slice.len());
        if clamped_target_len == 0 {
            return false;
        }
        let recent_target_abs = sample_count.saturating_sub(clamped_target_len);
        let rel_recent = recent_target_abs - base_sample;

        if self.use_silero_vad {
            if !self.silero_prefloor_met(&pcm_slice[rel_recent..]) {
                return false;
            }
            // When `slice_window_from` will scan from an `engine_target` slightly earlier than
            // (or equal to) `recent_target_abs` (within 0.5s), run ONE Silero scan from
            // `engine_target`, cache it for `slice_window_from`, and derive `recent_is_speech`
            // directly from the returned bounds.
            const MAX_FUSE_LOOKBACK_SAMPLES: usize = 8_000;
            if let Some(engine_target) =
                self.next_incremental_silero_target(base_sample, sample_count)
            {
                if engine_target <= recent_target_abs
                    && recent_target_abs.saturating_sub(engine_target) <= MAX_FUSE_LOOKBACK_SAMPLES
                {
                    if let Some(bounds) =
                        self.silero_speech_bounds_in_range(pcm_slice, base_sample, engine_target)
                    {
                        self.cached_tail_silero = Some(CachedTailSileroScan {
                            sample_count,
                            target_start_abs: engine_target,
                            bounds,
                        });
                        return match bounds {
                            None => false,
                            Some((first, last)) => {
                                if first >= recent_target_abs
                                    || last >= recent_target_abs.saturating_add(1_024)
                                {
                                    true
                                } else if last <= recent_target_abs {
                                    false
                                } else {
                                    // Rare 1-frame boundary straddle (`recent_target_abs < last < recent_target_abs + 1_024`):
                                    // verify directly on the exact recent tail.
                                    matches!(
                                        self.silero_speech_bounds_in_range(
                                            pcm_slice,
                                            base_sample,
                                            recent_target_abs,
                                        ),
                                        Some(Some(_))
                                    )
                                }
                            }
                        };
                    }
                }
            }
            if let Some(bounds) =
                self.silero_speech_bounds_in_range(pcm_slice, base_sample, recent_target_abs)
            {
                if Some(recent_target_abs)
                    == self.next_incremental_silero_target(base_sample, sample_count)
                {
                    self.cached_tail_silero = Some(CachedTailSileroScan {
                        sample_count,
                        target_start_abs: recent_target_abs,
                        bounds,
                    });
                }
                return bounds.is_some();
            }
        }
        self.scan_speech_bounds(&pcm_slice[rel_recent..], 0).is_some()
    }

    /// Returns `true` when this engine still has an unattempted dual-model `pause_polish` pass
    /// pending for the current utterance (within the 24s polish window cap and bounded deferral
    /// ceiling). Callers use this to defer timed Smart Turn countdowns until after polish runs
    /// so the visible countdown ring never stalls at `0.0` while Whisper decodes synchronously.
    pub fn has_pending_pause_polish(&self, sample_count: usize) -> bool {
        if !self.dual_model
            || !self.speech_onset_detected
            || self.pending_resume_onset.is_some()
        {
            return false;
        }
        let typed = self.typed_text.trim();
        if typed.is_empty() {
            return false;
        }
        let prefix = self.committed_window_prefix.trim();
        if !prefix.is_empty() && typed == prefix {
            return false;
        }
        if self.last_speech_sample == 0
            || self.last_speech_sample <= self.last_pause_polish_attempted_speech_sample
        {
            return false;
        }
        if sample_count.saturating_sub(self.window_start_sample) > 16_000 * 24 {
            return false;
        }
        sample_count.saturating_sub(self.last_speech_sample)
            < PAUSE_POLISH_DEFER_MAX_SILENCE_SAMPLES
    }

    /// Cheap O(N) energy pre-filter checking whether `pcm` rises above the dead-silence floor
    /// required before invoking Silero VAD (`peak >= 0.0018`, `rms >= 0.0007`). Callers scanning
    /// a padded tail slice can gate on the brand-new delta chunk first to avoid redundant Silero
    /// calls on silent ticks.
    pub fn meets_silero_prefloor(&self, pcm: &[f32]) -> bool {
        self.silero_prefloor_met(pcm)
    }

    /// Locks everything currently in `typed_text` against future backspaces after manual user
    /// keyboard/mouse interaction in the same window so continued speech appends cleanly with
    /// 0 backspaces instead of either clobbering manual edits or freezing live dictation.
    pub fn lock_typed_prefix_for_user_input(&mut self) {
        self.user_edit_lock_chars = self
            .user_edit_lock_chars
            .max(self.typed_text.chars().count());
    }

    /// Plans a single primary-model (`large-v3-turbo`) pause-polish pass during always-on
    /// dual-model dictation once the active utterance has stabilized and been silent for
    /// `PAUSE_POLISH_SILENCE_SAMPLES` (800ms) while streaming passes are parked asleep.
    pub fn plan_pause_polish_from<'a>(
        &mut self,
        base_sample: usize,
        pcm_slice: &'a [f32],
    ) -> Option<&'a [f32]> {
        if !self.dual_model
            || !self.speech_onset_detected
            || self.stable_same_passes < 1
            || self.last_transcribed_samples == 0
            || self.pending_resume_onset.is_some()
        {
            return None;
        }
        let typed = self.typed_text.trim();
        if typed.is_empty() {
            return None;
        }
        let prefix = self.committed_window_prefix.trim();
        if !prefix.is_empty() && typed == prefix {
            return None;
        }
        if self.last_speech_sample == 0
            || self.last_speech_sample <= self.last_pause_polish_attempted_speech_sample
        {
            return None;
        }

        let sample_count = base_sample.saturating_add(pcm_slice.len());
        const MIN_POST_SPEECH_SLEEP_SILENCE_SAMPLES: usize = 16_000 / 4; // 250ms
        if self.last_transcribed_samples
            < self
                .last_speech_sample
                .saturating_add(MIN_POST_SPEECH_SLEEP_SILENCE_SAMPLES)
        {
            return None;
        }
        if sample_count.saturating_sub(self.last_speech_sample) < PAUSE_POLISH_SILENCE_SAMPLES {
            return None;
        }
        if sample_count.saturating_sub(self.window_start_sample) > 16_000 * 24 {
            return None;
        }

        let start = self.window_start_sample.max(base_sample).min(sample_count);
        let rel_start = start - base_sample;
        let window = self.trim_outer_silence(&pcm_slice[rel_start..]);
        if window.len() < MIN_LIVE_WINDOW_SAMPLES || !self.has_speech(window) {
            self.last_pause_polish_attempted_speech_sample = self.last_speech_sample;
            return None;
        }

        self.last_pause_polish_attempted_speech_sample = self.last_speech_sample;
        Some(window)
    }

    /// Merges a committed pre-rollover prefix with a fresh active-window transcript, running
    /// overlap deduplication ONLY when the last rollover actually carried overlapping audio
    /// (`RolloverKind::ContinuousWindow`) so deliberately repeated words after a silent
    /// `PauseBoundary` rollover are never eaten.
    pub fn merge_prefix_with_window(&self, prefix: &str, raw_window: &str) -> String {
        let p = prefix.trim();
        let w = raw_window.trim();
        if p.is_empty() {
            w.to_string()
        } else if w.is_empty() {
            p.to_string()
        } else if self.last_rollover_had_overlap {
            merge_windowed_live_transcript(p, w)
        } else if let Some(punct) = self.pending_pause_terminal_punct {
            if !p.ends_with(['.', '?', '!', ':', ';', ','])
                && w.chars().next().is_some_and(|c| c.is_uppercase())
            {
                format!("{p}{punct} {w}")
            } else {
                format!("{p} {w}")
            }
        } else {
            format!("{p} {w}")
        }
    }

    /// Computes a safe in-place replacement delta for a dual-model pause-polish pass.
    /// Never backspaces across `committed_window_prefix` and rejects unexpected truncations.
    pub fn plan_pause_polish_diff(&self, raw_polish: &str) -> Option<LivePassPlan> {
        let normalized_raw = raw_polish.replace("\r\n", "\n");
        let raw_window = normalized_raw.trim();
        if is_ptt_noise(raw_window) {
            return None;
        }
        let merged_owned = self.merge_prefix_with_window(&self.committed_window_prefix, raw_window);
        let curr = merged_owned.trim();
        if is_ptt_noise(curr) {
            return None;
        }

        // Guard against primary-model truncation dropping substantial already-typed speech while
        // still allowing valid split-word repairs (e.g. small.en "How did this come in for me"
        // [7 words, 27 chars] -> large-v3-turbo "Run this command for me." [5 words, 24 chars]).
        let typed_words = self.typed_text.split_whitespace().count();
        let curr_words = curr.split_whitespace().count();
        if typed_words >= 3 && curr_words + 1 < typed_words {
            let prefix = self.committed_window_prefix.trim();
            let active_typed = if !prefix.is_empty() {
                self.typed_text
                    .trim()
                    .strip_prefix(prefix)
                    .unwrap_or(self.typed_text.trim())
                    .trim()
            } else {
                self.typed_text.trim()
            };
            let active_typed_words = active_typed.split_whitespace().count();
            let active_curr_words = raw_window.split_whitespace().count();
            let active_typed_chars = active_typed.chars().count();
            let active_curr_chars = raw_window.chars().count();
            let collapsed_to_single_word = active_typed_words >= 3 && active_curr_words < 2;
            let dropped_too_many_words = active_curr_words * 10 < active_typed_words * 6;
            let dropped_too_many_chars = active_curr_chars * 10 < active_typed_chars * 6;
            if collapsed_to_single_word || dropped_too_many_words || dropped_too_many_chars {
                return None;
            }
        }

        let detailed =
            compute_safe_tail_diff_detailed(&self.typed_text, curr, MAX_FINAL_BACKSPACES);
        if let Some(ref diff) = detailed {
            let lock_chars = self
                .committed_window_prefix
                .trim()
                .chars()
                .count()
                .max(self.user_edit_lock_chars);
            if lock_chars > 0 && diff.backspaces > 0 {
                let typed_chars = self.typed_text.chars().count();
                if typed_chars.saturating_sub(diff.backspaces) < lock_chars {
                    return None;
                }
            }
            if diff.backspaces > 0 {
                let typed_chars_vec: Vec<char> = self.typed_text.chars().collect();
                let keep_chars = typed_chars_vec.len().saturating_sub(diff.backspaces);
                let deleted_tail: String = typed_chars_vec[keep_chars..].iter().collect();
                // Never allow pause-polish to purely delete already-typed words at the tail
                // (e.g. "work for me." -> "work..."). Punctuation-only trims remain allowed.
                let deleted_has_word = deleted_tail.chars().any(|c| c.is_alphanumeric());
                let insert_has_word = diff.insert.chars().any(|c| c.is_alphanumeric());
                if deleted_has_word && !insert_has_word {
                    return None;
                }
                // Guard against distilled primary-model pause-polish (`large-v3-turbo-q8_0`
                // greedy beam=1) overwriting a valid mid-sentence lowercase word from streaming
                // with a different TitleCase phonetic proper-noun hallucination (e.g.
                // "I said ablations" -> "I said Appalations."). Same-word capitalization
                // ("orca" -> "Orca"), acronyms ("gpus" -> "GPUs"), and lowercase repairs
                // ("find" -> "flag") remain allowed.
                if is_mid_sentence_proper_noun_hallucination(
                    &typed_chars_vec,
                    keep_chars,
                    &deleted_tail,
                    &diff.insert,
                ) {
                    return None;
                }
            }
        }
        let strategy = detailed.as_ref().map(|d| d.strategy);
        let delta = detailed.map(|d| (d.backspaces, d.insert));
        Some(LivePassPlan {
            merged_transcript: curr.to_string(),
            desired: Some(curr.to_string()),
            delta,
            strategy,
        })
    }

    /// Commits a pause-polish pass outcome (whether 0 keystrokes or an in-place edit) and marks
    /// the current speech span as primary-model polished so stopping later can reuse it in 0ms.
    pub fn commit_pause_polish(&mut self, plan: &LivePassPlan, typed_ok: bool) -> String {
        if typed_ok {
            if let Some((backspaces, ref insert)) = plan.delta {
                let prev_len = self.typed_text.chars().count();
                self.typed_text = apply_tail_edit(&self.typed_text, backspaces, insert);
                self.last_typed_advance_samples = self.last_transcribed_samples;
                if backspaces >= LIVE_REWRITE_LOCK_MIN_BACKSPACES {
                    let keep = prev_len.saturating_sub(backspaces);
                    let rewritten_word_chars = insert
                        .chars()
                        .skip_while(|c| c.is_whitespace())
                        .take_while(|c| !c.is_whitespace())
                        .count()
                        .max(1);
                    let leading_ws = insert.chars().take_while(|c| c.is_whitespace()).count();
                    let new_len = self.typed_text.chars().count();
                    let lock_to = (keep + leading_ws + rewritten_word_chars).min(new_len);
                    self.live_rewrite_lock_chars = self.live_rewrite_lock_chars.max(lock_to);
                }
            }
        }
        if plan.delta.is_none() || typed_ok {
            let pre_polish_words: Vec<String> = self
                .last_transcript
                .split_whitespace()
                .map(normalize_stream_word)
                .filter(|w| !w.is_empty())
                .collect();
            if !pre_polish_words.is_empty() {
                self.pause_polish_streaming_anchor = pre_polish_words;
            }
            self.last_transcript = plan.merged_transcript.clone();
            self.prev_transcript = plan.merged_transcript.clone();
            self.stable_same_passes = self.stable_same_passes.max(1);
            self.last_pause_polished_speech_sample = self.last_speech_sample;
            let typed_len = self.typed_text.chars().count();
            self.confirmed_sentence_lock_chars =
                self.confirmed_sentence_lock_chars.min(typed_len);
            self.live_rewrite_lock_chars = self.live_rewrite_lock_chars.min(typed_len);
            self.pause_polished_lock_chars = self
                .pause_polished_lock_chars
                .min(typed_len)
                .max(
                    self.typed_text
                        .trim_end_matches(['.', ',', ';', '?', '!'])
                        .chars()
                        .count(),
                );
        }
        if !self.typed_text.is_empty() {
            self.typed_text.clone()
        } else {
            plan.merged_transcript.clone()
        }
    }

    /// Processes a raw Whisper streaming pass output and returns the planned keystroke delta.
    pub fn plan_pass(&mut self, sample_count: usize, raw_transcript: &str) -> Option<LivePassPlan> {
        let normalized_raw = raw_transcript.replace("\r\n", "\n");
        let raw_window = normalized_raw.trim();
        if is_ptt_noise(raw_window) {
            const MIN_POST_SPEECH_SLEEP_SILENCE_SAMPLES: usize = 16_000 / 4; // 250ms
            let settled_empty = self.typed_text.trim().is_empty()
                && sample_count
                    >= self
                        .last_speech_sample
                        .saturating_add(MIN_POST_SPEECH_SLEEP_SILENCE_SAMPLES);
            // If a brief click/cough triggered a post-pause rollover or initial wake and Whisper
            // confirmed there is no speech yet, mark the empty pass checked so the idle-silence
            // guard puts the GPU right back to sleep until real speech arrives.
            if (!self.committed_window_prefix.is_empty()
                && self.typed_text.trim() == self.committed_window_prefix.trim())
                || settled_empty
            {
                self.last_transcribed_samples = sample_count;
                self.idle_silence_checked_samples = sample_count;
                self.stable_same_passes = self.stable_same_passes.max(1);
            }
            return None;
        }
        let merged_owned = self.merge_prefix_with_window(&self.committed_window_prefix, raw_window);
        let curr = merged_owned.trim();
        if is_ptt_noise(curr) {
            return None;
        }

        self.last_transcript = curr.to_string();
        self.last_transcribed_samples = sample_count;
        self.last_avg_token_prob = None;
        self.last_min_token_prob = None;
        self.idle_silence_checked_samples = sample_count;

        let same_as_prev = {
            let mut prev_it = self.prev_transcript.split_whitespace().map(normalize_stream_word);
            let mut curr_it = curr.split_whitespace().map(normalize_stream_word);
            let mut any_non_empty = false;
            loop {
                match (prev_it.next(), curr_it.next()) {
                    (Some(pw), Some(cw)) => {
                        if pw != cw {
                            break false;
                        }
                        if !cw.is_empty() {
                            any_non_empty = true;
                        }
                    }
                    (None, None) => break any_non_empty,
                    _ => break false,
                }
            }
        };
        if same_as_prev {
            self.stable_same_passes += 1;
        } else {
            self.stable_same_passes = 0;
        }
        let allow_pause_commit = self.stable_same_passes >= 1;

        // Once a sentence ending with terminal punctuation ('.', '?', '!') has remained stable
        // across >= 3 consecutive passes and is already typed, lock its span against wholesale
        // multi-word erasure if Whisper briefly drops that short sentence when the next sentence
        // begins (e.g., "As well." confirmed 8x then briefly dropped when "It just missed..." starts).
        if self.stable_same_passes >= 2
            && curr.trim_end().ends_with(['.', '?', '!'])
            && !self.typed_text.trim().is_empty()
        {
            let typed_last = self
                .typed_text
                .split_whitespace()
                .last()
                .map(normalize_stream_word)
                .unwrap_or_default();
            let curr_last = curr
                .split_whitespace()
                .last()
                .map(normalize_stream_word)
                .unwrap_or_default();
            if !typed_last.is_empty() && typed_last == curr_last {
                self.confirmed_sentence_lock_chars = self
                    .confirmed_sentence_lock_chars
                    .max(self.typed_text.chars().count());
            }
        }

        // In single-model mode, commit completed words on Pass 1 once we have 3+ words or have
        // already started typing; for a very short 1-2 word opening pass (before anything is typed),
        // require 2-pass agreement so fleeting opening room-noise hallucinations ("Thank you.", "15.")
        // are NEVER typed into the focused app.
        let curr_word_count = curr.split_whitespace().count();
        let prev_for_target = if !self.dual_model && (!self.typed_text.is_empty() || curr_word_count >= 3) {
            curr
        } else {
            &self.prev_transcript
        };

        let desired = compute_live_target_text(
            prev_for_target,
            curr,
            &self.typed_text,
            allow_pause_commit,
        );
        let detailed_diff = desired.as_deref().and_then(|d| {
            compute_safe_tail_diff_detailed(&self.typed_text, d, MAX_LIVE_BACKSPACES)
        });
        let raw_diff_was_none = detailed_diff.is_none();
        // Guard primary-model pause-polished words, pre-user-interaction text, and previously
        // deep-rewritten interior words from ever being backspaced again by subsequent streaming
        // passes, while still allowing 0-backspace suffix appends when the user continues speaking.
        let detailed_diff = detailed_diff.and_then(|diff| {
            let effective_lock_chars = if self.dual_model {
                self.pause_polished_lock_chars
                    .max(self.user_edit_lock_chars)
                    .max(self.live_rewrite_lock_chars)
            } else {
                self.user_edit_lock_chars.max(self.live_rewrite_lock_chars)
            };
            if effective_lock_chars > 0 && diff.backspaces > 0 {
                let typed_chars: Vec<char> = self.typed_text.chars().collect();
                let keep = typed_chars.len().saturating_sub(diff.backspaces);
                if keep < effective_lock_chars {
                    let deleted: String = typed_chars[keep..].iter().collect();
                    let deleted_words: Vec<String> = deleted
                        .split_whitespace()
                        .map(normalize_stream_word)
                        .filter(|w| !w.is_empty())
                        .collect();
                    let inserted_raw: Vec<&str> = diff.insert.split_whitespace().collect();
                    let inserted_words: Vec<String> = inserted_raw
                        .iter()
                        .map(|w| normalize_stream_word(w))
                        .collect();
                    let last_del = deleted_words.last().map(String::as_str).unwrap_or("");
                    if !last_del.is_empty() {
                        let search_limit = (deleted_words.len() + 1).min(inserted_words.len());
                        if let Some(pos) = inserted_words[..search_limit]
                            .iter()
                            .position(|w| w == last_del)
                        {
                            let suffix = &inserted_raw[pos + 1..];
                            if suffix.is_empty() {
                                return None;
                            }
                            let mut append = String::new();
                            if !self.typed_text.ends_with(char::is_whitespace) {
                                append.push(' ');
                            }
                            append.push_str(&suffix.join(" "));
                            return Some(TailDiff {
                                backspaces: 0,
                                insert: append,
                                strategy: DiffStrategy::LockedPrefixAnchorAppend,
                            });
                        }
                    }
                    // Handle partial-word tail edits (e.g. `typed_text` ends with `"or"` and the
                    // diff deleted `"r"` to insert `"r, is this..."`): anchor on the full trailing
                    // typed word inside `desired` and append strictly the newly spoken words.
                    if let Some(desired_str) = desired.as_deref() {
                        let typed_last = self
                            .typed_text
                            .split_whitespace()
                            .last()
                            .map(normalize_stream_word)
                            .unwrap_or_default();
                        if !typed_last.is_empty() {
                            let desired_raw: Vec<&str> = desired_str.split_whitespace().collect();
                            let desired_norm: Vec<String> = desired_raw
                                .iter()
                                .map(|w| normalize_stream_word(w))
                                .collect();
                            let typed_wc = self.typed_text.split_whitespace().count();
                            let start_idx = typed_wc.saturating_sub(3).min(desired_norm.len());
                            let end_idx = (typed_wc + 2).min(desired_norm.len());
                            if let Some(rel) = desired_norm[start_idx..end_idx]
                                .iter()
                                .position(|w| w == &typed_last)
                            {
                                let suffix = &desired_raw[start_idx + rel + 1..];
                                if !suffix.is_empty() {
                                    let mut append = String::new();
                                    if !self.typed_text.ends_with(char::is_whitespace) {
                                        append.push(' ');
                                    }
                                    append.push_str(&suffix.join(" "));
                                    return Some(TailDiff {
                                        backspaces: 0,
                                        insert: append,
                                        strategy: DiffStrategy::LockedPrefixAnchorAppend,
                                    });
                                }
                            }
                        }
                    }
                    return self.anchor_append_via_pause_polish_stream(desired.as_deref());
                }
            }
            Some(diff)
        });
        // Also cover the case where `compute_safe_tail_diff_detailed` itself returned `None`
        // (e.g. `pause_polish` diverged from `small.en` across > `MAX_LIVE_BACKSPACES` or before
        // a sentence boundary AND replaced the trailing word so `typed_text`'s own tail cannot
        // anchor in `desired`).
        let detailed_diff = detailed_diff.or_else(|| {
            if raw_diff_was_none {
                self.anchor_append_via_pause_polish_stream(desired.as_deref())
            } else {
                None
            }
        });
        // Guard pause-confirmed completed sentences from wholesale multi-word erasure (e.g. bs=7
        // erasing "As well" when Whisper briefly drops it at the start of "It just missed..."),
        // while keeping single-word stem self-corrections (e.g. "flied" -> "flagged", bs=3) intact
        // and never duplicating an in-place wobble ("existing task" -> "X16 task").
        let detailed_diff = detailed_diff.and_then(|diff| {
            if matches!(
                diff.strategy,
                DiffStrategy::ExactTail | DiffStrategy::PenultimateTailReplace
            ) && diff.backspaces > 0
                && self.confirmed_sentence_lock_chars > 0
            {
                let typed_chars: Vec<char> = self.typed_text.chars().collect();
                let keep = typed_chars.len().saturating_sub(diff.backspaces);
                if keep < self.confirmed_sentence_lock_chars {
                    let deleted: String = typed_chars[keep..].iter().collect();
                    let deleted_words: Vec<String> = deleted
                        .split_whitespace()
                        .map(normalize_stream_word)
                        .filter(|w| !w.is_empty())
                        .collect();
                    let inserted_raw: Vec<&str> = diff.insert.split_whitespace().collect();
                    let inserted_words: Vec<String> = inserted_raw
                        .iter()
                        .map(|w| normalize_stream_word(w))
                        .collect();
                    let inserted_first = inserted_words.first().cloned().unwrap_or_default();
                    let mid_word_stem_extension = keep > 0
                        && typed_chars[keep - 1].is_alphanumeric()
                        && diff
                            .insert
                            .chars()
                            .next()
                            .is_some_and(|c| c.is_alphanumeric())
                        && typed_chars[..keep]
                            .iter()
                            .rev()
                            .take_while(|c| c.is_alphanumeric())
                            .count()
                            >= 3;
                    // Detect an in-place phonetic / word-boundary re-segmentation of the same
                    // spoken tail (e.g. "on the NCI" -> "only in CI", "in the API" -> "only in API")
                    // where the word-aligned replaced span and replacement share BOTH a >= 2-char
                    // leading stem and a >= 2-char trailing stem within `MAX_LIVE_BACKSPACES`.
                    // Unrelated sentence drops ("As well" -> "It just missed") and clause restarts
                    // ("What do you think" -> "Um what do you") fail both edge-stem checks.
                    let is_boundary_resplit = diff.backspaces <= MAX_LIVE_BACKSPACES && {
                        let mut word_start = keep;
                        while word_start > 0 && !typed_chars[word_start - 1].is_whitespace() {
                            word_start -= 1;
                        }
                        let old_letters: Vec<char> = typed_chars[word_start..]
                            .iter()
                            .filter(|c| c.is_alphanumeric())
                            .flat_map(|c| c.to_lowercase())
                            .collect();
                        let new_letters: Vec<char> = typed_chars[word_start..keep]
                            .iter()
                            .chain(diff.insert.chars().collect::<Vec<_>>().iter())
                            .filter(|c| c.is_alphanumeric())
                            .flat_map(|c| c.to_lowercase())
                            .collect();
                        let leading_match = old_letters
                            .iter()
                            .zip(new_letters.iter())
                            .take_while(|(a, b)| a == b)
                            .count();
                        let trailing_match = old_letters
                            .iter()
                            .rev()
                            .zip(new_letters.iter().rev())
                            .take_while(|(a, b)| a == b)
                            .count();
                        old_letters.len() >= 5
                            && new_letters.len() >= 5
                            && leading_match >= 2
                            && trailing_match >= 2
                            && old_letters.len().abs_diff(new_letters.len()) <= 4
                    };
                    let shares_leading_stem = mid_word_stem_extension
                        || is_boundary_resplit
                        || deleted_words
                            .first()
                            .map(|dw| {
                                dw.chars()
                                    .zip(inserted_first.chars())
                                    .take_while(|(a, b)| a == b)
                                    .count()
                                    >= 2
                            })
                            .unwrap_or(false);
                    if deleted_words.len() >= 2 && !shares_leading_stem {
                        // If the replacement is an in-place wobble over the same confirmed span
                        // (e.g. "existing task" -> "X16 task" or "X16 task and rerun..."), align on
                        // the confirmed last word ("task") near the front of `inserted_words` and
                        // append ONLY genuinely new suffix words — never duplicating "X16 task"!
                        let last_del = deleted_words.last().map(String::as_str).unwrap_or("");
                        let search_limit = (deleted_words.len() + 1).min(inserted_words.len());
                        if !last_del.is_empty() {
                            if let Some(pos) = inserted_words[..search_limit]
                                .iter()
                                .position(|w| w == last_del)
                            {
                                let suffix = &inserted_raw[pos + 1..];
                                if suffix.is_empty() {
                                    return None;
                                }
                                let mut append = String::new();
                                if !self.typed_text.ends_with(char::is_whitespace) {
                                    append.push(' ');
                                }
                                append.push_str(&suffix.join(" "));
                                return Some(TailDiff {
                                    backspaces: 0,
                                    insert: append,
                                    strategy: DiffStrategy::LockedPrefixAnchorAppend,
                                });
                            }
                        }
                        // Reject equal-length or shorter in-place wobbles without new words,
                        // mid-word fragments (e.g. `keep` cutting inside a word), and in-place
                        // clause rewrites/restarts that echo `deleted_words` near the front of
                        // `inserted_words` (e.g. `"What do you think"` -> `"Um what do you what do
                        // you"` when `"think"` is held back or mutated). Without this echo guard,
                        // a 0-backspace fallback would append the rewritten clause directly after
                        // the locked sentence and duplicate it.
                        let starts_mid_word = keep > 0
                            && !typed_chars[keep - 1].is_whitespace()
                            && !diff.insert.starts_with(char::is_whitespace);
                        let echo_window_len = (deleted_words.len() + 2).min(inserted_words.len());
                        let echo_window = &inserted_words[..echo_window_len];
                        let echoes_deleted_bigram = deleted_words.windows(2).any(|dw| {
                            !dw[0].is_empty()
                                && !dw[1].is_empty()
                                && echo_window.windows(2).any(|iw| iw == dw)
                        });
                        let echoes_deleted_majority = {
                            let mut matched = 0usize;
                            let mut non_empty = 0usize;
                            let mut idx = 0usize;
                            for dw in &deleted_words {
                                if dw.is_empty() {
                                    continue;
                                }
                                non_empty += 1;
                                if let Some(rel) = echo_window[idx..].iter().position(|iw| iw == dw)
                                {
                                    matched += 1;
                                    idx += rel + 1;
                                }
                            }
                            matched >= 2 && matched * 2 >= non_empty
                        };
                        if inserted_words.len() <= deleted_words.len()
                            || starts_mid_word
                            || echoes_deleted_bigram
                            || echoes_deleted_majority
                        {
                            return None;
                        }
                        let mut append = String::new();
                        if !self.typed_text.ends_with(char::is_whitespace)
                            && !diff.insert.starts_with(char::is_whitespace)
                        {
                            append.push(' ');
                        }
                        append.push_str(diff.insert.trim_start());
                        return Some(TailDiff {
                            backspaces: 0,
                            insert: append,
                            strategy: DiffStrategy::LockedPrefixAnchorAppend,
                        });
                    }
                }
            }
            Some(diff)
        });
        // Single-model Pass-1 commits keep 0-ms append latency (`backspaces == 0`), including
        // 0-backspace `LockedPrefixAnchorAppend` fallbacks above. Whenever a single-model pass
        // still wants to fire backspaces into already-typed text (other than stripping a single
        // provisional trailing `.`/`?`/`!` at the cursor), require 2-pass agreement
        // (`prev_transcript` vs `curr`) so 1-pass ASR flickers ("noticed" <-> "notice",
        // "site" <-> "size", "LM" <-> "LLM") never thrash backspaces across the editor.
        let is_trailing_punct_strip = detailed_diff.as_ref().is_some_and(|d| {
            d.backspaces == 1 && self.typed_text.ends_with(['.', '?', '!'])
        });
        let (desired, detailed_diff) = if !self.dual_model
            && !self.prev_transcript.is_empty()
            && detailed_diff.as_ref().is_some_and(|d| d.backspaces > 0)
            && !is_trailing_punct_strip
        {
            let confirmed_desired = compute_live_target_text(
                &self.prev_transcript,
                curr,
                &self.typed_text,
                allow_pause_commit,
            );
            let confirmed_diff = confirmed_desired.as_deref().and_then(|d| {
                compute_safe_tail_diff_detailed(&self.typed_text, d, MAX_LIVE_BACKSPACES)
            });
            let confirmed_diff = confirmed_diff.and_then(|diff| {
                let effective_lock_chars =
                    self.user_edit_lock_chars.max(self.live_rewrite_lock_chars);
                if effective_lock_chars > 0 && diff.backspaces > 0 {
                    let keep = self.typed_text.chars().count().saturating_sub(diff.backspaces);
                    if keep < effective_lock_chars {
                        return None;
                    }
                }
                Some(diff)
            });
            (confirmed_desired, confirmed_diff)
        } else {
            (desired, detailed_diff)
        };
        let strategy = detailed_diff.as_ref().map(|d| d.strategy);
        if matches!(strategy, Some(DiffStrategy::LockedPrefixAnchorAppend)) {
            self.locked_anchor_fallbacks += 1;
        }
        let delta = detailed_diff.map(|d| (d.backspaces, d.insert));

        if delta.is_some() {
            self.stalled_new_word_passes = 0;
            self.stalled_unagreed_passes = 0;
        } else {
            let typed_words = self.typed_text.split_whitespace().count();
            let desired_has_new = desired
                .as_deref()
                .map(|d| d.split_whitespace().count() > typed_words)
                .unwrap_or(false);
            let transcript_far_ahead = curr_word_count >= typed_words + 3;
            if typed_words >= 3 && desired_has_new {
                self.stalled_new_word_passes = self.stalled_new_word_passes.saturating_add(1);
                self.stalled_unagreed_passes = 0;
            } else if typed_words >= 3 && transcript_far_ahead {
                self.stalled_new_word_passes = 0;
                self.stalled_unagreed_passes = self.stalled_unagreed_passes.saturating_add(1);
            } else {
                self.stalled_new_word_passes = 0;
                self.stalled_unagreed_passes = 0;
            }
        }

        Some(LivePassPlan {
            merged_transcript: curr.to_string(),
            desired,
            delta,
            strategy,
        })
    }

    /// Dual-model shadow anchor fallback: when `pause_polish` (`large-v3-turbo`) replaced the
    /// final word(s) of a paused clause with text that streaming `small.en` continues to hear
    /// differently (e.g. `large-v3-turbo` `"I just read it."` vs `small.en` `"I just ran in. Did I
    /// do anything?"`, or `"the Quan..."` vs `"the quen... 2.5"`), align `desired` against
    /// `small.en`'s own pre-polish anchor words (2-word/1-word exact tail, or penultimate 2-word
    /// anchor + 1 substituted trailing word) so newly spoken words append immediately with 0
    /// backspaces instead of stalling into a premature rollover.
    fn anchor_append_via_pause_polish_stream(&self, desired: Option<&str>) -> Option<TailDiff> {
        if !self.dual_model || self.pause_polish_streaming_anchor.is_empty() {
            return None;
        }
        let at_polish_boundary = self
            .typed_text
            .trim_end_matches(['.', ',', ';', '?', '!'])
            .chars()
            .count()
            <= self.pause_polished_lock_chars;
        if !at_polish_boundary {
            return None;
        }
        let desired_str = desired?;
        let desired_raw: Vec<&str> = desired_str.split_whitespace().collect();
        let desired_norm: Vec<String> = desired_raw
            .iter()
            .map(|w| normalize_stream_word(w))
            .collect();
        let typed_wc = self.typed_text.split_whitespace().count();
        let typed_last = self
            .typed_text
            .split_whitespace()
            .last()
            .map(normalize_stream_word)
            .unwrap_or_default();
        // If `desired` already ends on the same trailing word as `typed_text` at the same word
        // count, there are no new words past the pause-polished clause.
        if desired_norm.len() <= typed_wc
            && !typed_last.is_empty()
            && desired_norm.last().map(String::as_str) == Some(typed_last.as_str())
        {
            return None;
        }

        let anchor = &self.pause_polish_streaming_anchor;
        let anchor_len = anchor.len();
        let has_new_words_past = |end: usize| {
            end < desired_raw.len()
                && (anchor_len >= typed_wc || desired_raw.len() > typed_wc)
        };
        let mut append_from: Option<usize> = None;

        // 1. Exact tail match on `small.en`'s pre-polish words (2-word tail, then 1-word tail
        //    >= 3 chars near `anchor_len`).
        for tail_len in [2usize, 1] {
            if anchor_len < tail_len {
                continue;
            }
            let tail = &anchor[anchor_len - tail_len..];
            if tail_len == 1 && tail[0].chars().count() < 3 {
                continue;
            }
            let win_start = anchor_len
                .saturating_sub(tail_len + 3)
                .min(desired_norm.len());
            let win_end = (anchor_len + 3).min(desired_norm.len());
            if win_end >= win_start + tail_len {
                if let Some(rel) = desired_norm[win_start..win_end]
                    .windows(tail_len)
                    .position(|w| w == tail)
                {
                    let end = win_start + rel + tail_len;
                    if has_new_words_past(end) {
                        append_from = Some(end);
                        break;
                    }
                }
            }
        }

        // 2. Penultimate 2-word anchor + 1 substituted trailing word (handles `small.en`
        //    oscillating its own final pre-polish word like "about the quen" <->
        //    "about the Kwen 2.5" <-> "about the coin 2.5").
        if append_from.is_none() && anchor_len >= 3 {
            let penult = &anchor[anchor_len - 3..anchor_len - 1];
            let win_start = anchor_len.saturating_sub(6).min(desired_norm.len());
            let win_end = (anchor_len + 2).min(desired_norm.len());
            if win_end >= win_start + 2 {
                if let Some(rel) = desired_norm[win_start..win_end]
                    .windows(2)
                    .position(|w| w == penult)
                {
                    let end_after_sub = win_start + rel + 3;
                    if has_new_words_past(end_after_sub) {
                        append_from = Some(end_after_sub);
                    }
                }
            }
        }

        let start_idx = append_from?;
        let suffix = &desired_raw[start_idx..];
        if suffix.is_empty() {
            return None;
        }
        let mut append = String::new();
        if !self.typed_text.ends_with(char::is_whitespace) {
            append.push(' ');
        }
        append.push_str(&suffix.join(" "));
        Some(TailDiff {
            backspaces: 0,
            insert: append,
            strategy: DiffStrategy::LockedPrefixAnchorAppend,
        })
    }

    /// Records whether the planned keystroke delta succeeded in the focused app and returns the
    /// synchronized HUD preview string (exact 1:1 lockstep with what is typed in the focused app,
    /// avoiding speculative 1-3 word HUD lead/lag or unconfirmed opening hallucinations).
    pub fn commit_pass(&mut self, plan: &LivePassPlan, typed_ok: bool) -> String {
        if typed_ok {
            if let Some((backspaces, ref insert)) = plan.delta {
                let prev_len = self.typed_text.chars().count();
                self.typed_text = apply_tail_edit(&self.typed_text, backspaces, insert);
                self.last_typed_advance_samples = self.last_transcribed_samples;
                if backspaces >= LIVE_REWRITE_LOCK_MIN_BACKSPACES {
                    let keep = prev_len.saturating_sub(backspaces);
                    let rewritten_word_chars = insert
                        .chars()
                        .skip_while(|c| c.is_whitespace())
                        .take_while(|c| !c.is_whitespace())
                        .count()
                        .max(1);
                    let leading_ws = insert.chars().take_while(|c| c.is_whitespace()).count();
                    let new_len = self.typed_text.chars().count();
                    let lock_to = (keep + leading_ws + rewritten_word_chars).min(new_len);
                    self.live_rewrite_lock_chars = self.live_rewrite_lock_chars.max(lock_to);
                }
            }
        }

        let hud_preview = if !self.typed_text.is_empty() {
            self.typed_text.clone()
        } else if plan.delta.is_some() && !typed_ok {
            // Accessibility permission missing (live typing failed): still surface the confirmed
            // target text in the HUD card so the user sees what was heard.
            plan.desired
                .clone()
                .unwrap_or_else(|| plan.merged_transcript.clone())
        } else {
            String::new()
        };

        self.prev_transcript = plan.merged_transcript.clone();
        hud_preview
    }

    /// Returns true if the final stop pass can reuse the last live streaming transcript in 0ms.
    pub fn can_reuse_last_pass(&self, final_pcm: &[f32]) -> bool {
        self.can_reuse_last_pass_from(0, final_pcm)
    }

    /// Offset-aware variant of `can_reuse_last_pass` for compacted rolling audio buffers whose
    /// slice starts at monotonic `base_sample`.
    pub fn can_reuse_last_pass_from(&self, base_sample: usize, final_pcm: &[f32]) -> bool {
        let total_samples = base_sample.saturating_add(final_pcm.len());
        let active_window_len = total_samples.saturating_sub(self.window_start_sample);
        let dual_already_polished = self.dual_model
            && self.last_pause_polished_speech_sample > 0
            && self.last_pause_polished_speech_sample >= self.last_speech_sample;
        if (self.dual_model && !dual_already_polished)
            || self.last_transcript.is_empty()
            || active_window_len > 16_000 * 24
        {
            return false;
        }
        let trailing = total_samples.saturating_sub(self.last_transcribed_samples);
        if trailing <= 3_200 {
            return true;
        }
        let rel_last = self
            .last_transcribed_samples
            .saturating_sub(base_sample)
            .min(final_pcm.len());
        let tail = &final_pcm[rel_last..];
        if self.stable_same_passes < 1 || !self.is_idle_silence(tail) {
            return false;
        }
        if self.silero_available()
            && self.silero_prefloor_met(tail)
            && self.silero_has_human_speech(tail, 2) == Some(true)
        {
            return false;
        }
        true
    }

    /// Plans the final primary-model audio pass on stop (`⌥Space`).
    ///
    /// - When a pause-boundary or 25s rollover occurred, polishes ONLY the active final utterance
    ///   window and merges it with `committed_window_prefix` (or reuses `typed_text` in 0ms if the
    ///   tail after the rollover is pure silence).
    /// - Otherwise polishes the leading-silence-trimmed full recording (or reuses `last_transcript`
    ///   in 0ms in single-model mode when already up to date).
    pub fn plan_final_audio<'a>(&self, final_pcm: &'a [f32]) -> FinalAudioPlan<'a> {
        self.plan_final_audio_from(0, final_pcm)
    }

    /// Offset-aware variant of `plan_final_audio` for compacted rolling audio buffers whose
    /// slice starts at monotonic `base_sample`.
    pub fn plan_final_audio_from<'a>(
        &self,
        base_sample: usize,
        final_pcm: &'a [f32],
    ) -> FinalAudioPlan<'a> {
        if !self.committed_window_prefix.is_empty() {
            let start = self
                .window_start_sample
                .saturating_sub(base_sample)
                .min(final_pcm.len());
            let tail = &final_pcm[start..];
            if tail.len() < MIN_LIVE_WINDOW_SAMPLES
                || (!self.silero_available() && self.is_idle_silence(tail))
                || !self.has_speech(tail)
            {
                let prefix_words = self.committed_window_prefix.split_whitespace().count();
                let typed_words = self.typed_text.split_whitespace().count();
                let mut fallback = if prefix_words > typed_words {
                    self.committed_window_prefix.clone()
                } else if !self.typed_text.trim().is_empty() {
                    self.typed_text.clone()
                } else {
                    self.committed_window_prefix.clone()
                };
                if let Some(punct) = self.pending_pause_terminal_punct {
                    let trimmed = fallback.trim_end();
                    if !trimmed.is_empty() && !trimmed.ends_with(['.', '?', '!', ':', ';', ',']) {
                        fallback = format!("{trimmed}{punct}");
                    }
                }
                return FinalAudioPlan::ReuseText(fallback);
            }
            if self.can_reuse_last_pass_from(base_sample, final_pcm) {
                return FinalAudioPlan::ReuseText(self.last_transcript.clone());
            }
            return FinalAudioPlan::RunWhisper {
                prefix: Some(self.committed_window_prefix.clone()),
                pcm_slice: self.trim_trailing_silence(tail),
            };
        }

        if self.can_reuse_last_pass_from(base_sample, final_pcm) {
            return FinalAudioPlan::ReuseText(self.last_transcript.clone());
        }
        let active_start_abs = self.window_start_sample.max(self.context_start_sample);
        let active_start = active_start_abs
            .saturating_sub(base_sample)
            .min(final_pcm.len());
        let active_pcm = &final_pcm[active_start..];
        let has_no_speech_in_active = active_pcm.len() < MIN_LIVE_WINDOW_SAMPLES
            || (!self.silero_available() && self.is_idle_silence(active_pcm))
            || !self.has_speech(active_pcm)
            || (self.use_silero_vad
                && !self.speech_onset_detected
                && self.silero_has_human_speech(active_pcm, 2) == Some(false));
        if (self.context_start_sample > 0
            || (!self.speech_onset_detected && self.typed_text.trim().is_empty()))
            && has_no_speech_in_active
        {
            return FinalAudioPlan::ReuseText(self.typed_text.clone());
        }
        if active_pcm.len() >= MIN_LIVE_WINDOW_SAMPLES {
            return FinalAudioPlan::RunWhisper {
                prefix: None,
                pcm_slice: self.trim_outer_silence(active_pcm),
            };
        }
        FinalAudioPlan::ReuseText(String::new())
    }

    /// Plans the final reconciliation edit when dictation stops.
    pub fn plan_final_diff(&self, final_raw: &str) -> Option<FinalDictationPlan> {
        if is_ptt_noise(final_raw) {
            return None;
        }
        let final_text = final_raw.replace("\r\n", "\n").trim().to_string();
        let mut detailed =
            compute_safe_tail_diff_detailed(&self.typed_text, &final_text, MAX_FINAL_BACKSPACES);
        // Never backspace across rolled-over committed prefixes or manual user edits.
        if let Some(ref diff) = detailed {
            let lock_chars = self
                .committed_window_prefix
                .trim()
                .chars()
                .count()
                .max(self.user_edit_lock_chars);
            if lock_chars > 0 && diff.backspaces > 0 {
                let typed_chars = self.typed_text.chars().count();
                if typed_chars.saturating_sub(diff.backspaces) < lock_chars {
                    detailed = None;
                }
            }
        }
        let strategy = detailed.as_ref().map(|d| d.strategy);
        let delta = detailed.map(|d| (d.backspaces, d.insert));
        Some(FinalDictationPlan {
            final_text,
            delta,
            strategy,
        })
    }
}

fn is_mid_sentence_proper_noun_hallucination(
    typed_chars: &[char],
    keep_chars: usize,
    deleted_tail: &str,
    insert: &str,
) -> bool {
    let kept_prefix: String = typed_chars[..keep_chars].iter().collect();
    if !kept_prefix.ends_with(char::is_whitespace) {
        return false;
    }
    let Some(prev_ch) = kept_prefix.trim_end().chars().last() else {
        return false;
    };
    if matches!(prev_ch, '.' | '?' | '!' | '\n' | ':' | ';' | '—' | '-') {
        return false;
    }
    let old_words: Vec<&str> = deleted_tail.split_whitespace().collect();
    let new_words: Vec<&str> = insert.split_whitespace().collect();
    if old_words.len() != 1 || new_words.len() != 1 {
        return false;
    }
    fn strip_punct(w: &str) -> &str {
        w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-')
    }
    let old_w = strip_punct(old_words[0]);
    let new_w = strip_punct(new_words[0]);
    if old_w.len() < 3 || new_w.len() < 3 {
        return false;
    }
    if old_w.eq_ignore_ascii_case(new_w) {
        return false;
    }
    let old_all_lower = old_w.chars().all(|c| c.is_alphabetic() && c.is_lowercase());
    let mut new_chars = new_w.chars();
    let new_title_case = new_chars
        .next()
        .is_some_and(|c| c.is_alphabetic() && c.is_uppercase())
        && new_chars.all(|c| c.is_alphabetic() && c.is_lowercase());
    old_all_lower && new_title_case
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn can_reuse_last_pass_after_rollover_checks_active_window_not_total_len() {
        let mut engine = LiveDictationEngine::new(false);
        // Simulate a 32-second recording that rolled over at 25s (active tail is only 7s).
        engine.window_start_sample = 16_000 * 25;
        engine.committed_window_prefix = "First long paragraph.".to_string();
        engine.last_transcript = "First long paragraph. Second sentence.".to_string();
        engine.last_transcribed_samples = 16_000 * 32 - 1_000;
        engine.stable_same_passes = 1;

        let pcm = vec![0.05f32; 16_000 * 32];
        assert!(
            engine.can_reuse_last_pass(&pcm),
            "0ms reuse must check active window length (7s), not total recording length (32s)"
        );
        assert_eq!(
            engine.plan_final_audio(&pcm),
            FinalAudioPlan::ReuseText("First long paragraph. Second sentence.".to_string())
        );
    }

    #[test]
    fn slice_window_from_matches_full_slice_window_across_rollover() {
        let mut full_engine = LiveDictationEngine::new(false);
        let mut suffix_engine = LiveDictationEngine::new(false);
        let mut bounds_engine = LiveDictationEngine::new(false);

        // Build 26 seconds of synthetic active speech with leading + trailing silence.
        let total = 16_000 * 26;
        let pcm: Vec<f32> = (0..total)
            .map(|i| {
                if i < 12_000 || i > total - 16_000 {
                    0.0
                } else {
                    ((i as f32) * 0.1).sin() * 0.25
                }
            })
            .collect();

        for step in (8_000..=total).step_by(32_000) {
            let w_full = full_engine.slice_window(&pcm[..step]).map(|s| s.to_vec());
            let base = suffix_engine.window_start_sample.min(step);
            let slice = &pcm[base..step];
            let w_suffix = suffix_engine
                .slice_window_from(base, slice)
                .map(|s| s.to_vec());
            let w_bounds = bounds_engine
                .slice_window_bounds_from(base, slice)
                .map(|(s, e)| slice[s..e].to_vec());
            assert_eq!(w_full, w_suffix, "mismatch at step {step}");
            assert_eq!(w_full, w_bounds, "bounds mismatch at step {step}");
            assert_eq!(
                full_engine.window_start_sample,
                suffix_engine.window_start_sample
            );
            assert_eq!(
                full_engine.window_start_sample,
                bounds_engine.window_start_sample
            );
            if w_full.is_some() {
                full_engine.typed_text = format!("spoken at {step}");
                suffix_engine.typed_text = format!("spoken at {step}");
                bounds_engine.typed_text = format!("spoken at {step}");
                full_engine.last_transcribed_samples = step;
                suffix_engine.last_transcribed_samples = step;
                bounds_engine.last_transcribed_samples = step;
            }
        }
    }

    #[test]
    fn noise_gate_rejects_background_chatter_while_passing_close_speech() {
        let mut engine = LiveDictationEngine::new(false).with_noise_gate(0.055);
        // 1.2s of moderate background chatter (peak 0.028, rms ~0.020) — below 0.055 gate.
        let bg: Vec<f32> = (0..19_200)
            .map(|i| (2.0 * std::f32::consts::PI * 450.0 * i as f32 / 16_000.0).sin() * 0.028)
            .collect();
        assert!(
            engine.slice_window(&bg).is_none(),
            "noisy-room gate must keep Whisper asleep during moderate background chatter"
        );

        // 1.0s of clear close-mic speech (peak 0.18, rms ~0.127) — well above gate.
        let speech: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 450.0 * i as f32 / 16_000.0).sin() * 0.18)
            .collect();
        assert!(
            engine.slice_window(&speech).is_some(),
            "noisy-room gate must still wake immediately for close-mic speech"
        );
    }

    #[test]
    fn reset_for_context_switch_isolates_new_context_audio_and_typing_buffer() {
        let mut engine = LiveDictationEngine::new(true);
        // Context A: 2s of speech
        let mut pcm: Vec<f32> = (0..32_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.2)
            .collect();
        assert!(engine.slice_window(&pcm).is_some());
        engine.typed_text = "Worktree A prompt".to_string();
        engine.last_transcript = "Worktree A prompt".to_string();
        engine.last_transcribed_samples = 32_000;

        // Switch to Context B at sample 32_000, followed by 1s of silence (user hasn't spoken yet).
        engine.reset_for_context_switch(32_000);
        pcm.extend(vec![0.001f32; 16_000]);
        assert!(engine.typed_text.is_empty());
        assert_eq!(engine.window_start_sample, 32_000);
        assert_eq!(engine.context_start_sample, 32_000);
        assert!(
            engine.slice_window_from(32_000, &pcm[32_000..]).is_none(),
            "silence in Context B must not wake Whisper"
        );
        assert_eq!(
            engine.plan_final_audio(&pcm),
            FinalAudioPlan::ReuseText(String::new()),
            "stopping in Context B with no speech must NOT re-transcribe Context A audio"
        );

        // Now user speaks in Context B (1s of speech after sample 48_000).
        pcm.extend(
            (0..16_000)
                .map(|i| (2.0 * std::f32::consts::PI * 520.0 * i as f32 / 16_000.0).sin() * 0.2),
        );
        let win = engine
            .slice_window_from(32_000, &pcm[32_000..])
            .expect("speech in Context B should wake Whisper");
        assert!(
            win.len() <= 32_000,
            "Context B window must exclude Context A audio (len={})",
            win.len()
        );
        match engine.plan_final_audio(&pcm) {
            FinalAudioPlan::RunWhisper { prefix, pcm_slice } => {
                assert!(prefix.is_none());
                assert!(pcm_slice.len() <= 32_000);
            }
            other => panic!("expected RunWhisper for Context B speech, got {other:?}"),
        }
    }

    #[test]
    fn earlier_word_wobble_does_not_freeze_or_fire_spurious_backspaces() {
        let already = "There still seems to be some issue with how things are safe because I talk";
        // 1-pass wobble earlier in the sentence ("safe" -> "saved") while new words keep arriving:
        // must NOT freeze live typing AND must NOT fire spurious backspaces on an unconfirmed flip.
        let prev = "There still seems to be some issue with how things are safe because I talk very fast";
        let curr = "There still seems to be some issue with how things are saved because I talk very quickly";

        let target = compute_live_target_text(prev, curr, already, false)
            .expect("earlier word wobble must not freeze live typing");
        assert!(
            target.ends_with("talk very"),
            "must advance agreed word 'very' after tail anchor, got {target:?}"
        );
        let diff = compute_safe_tail_diff_detailed(already, &target, MAX_LIVE_BACKSPACES)
            .expect("must emit append delta");
        assert_eq!(
            diff.backspaces, 0,
            "1-pass earlier word flip must cost 0 backspaces, got {diff:?}"
        );
        assert_eq!(diff.insert, " very");
    }

    #[test]
    fn penultimate_tail_anchor_recovers_misheard_last_word_despite_earlier_wobble() {
        let already = "When I talk quickly during always on dictation the cursor moves forward past the end";
        let prev = "When I talk quickly during always-on dictation the cursor moves forward past the held backward and the wrong";
        let curr = "When I talk quickly during always-on dictation the cursor moves forward past the held backward and the rest";

        let target = compute_live_target_text(prev, curr, already, false)
            .expect("penultimate anchor must recover misheard trailing word 'end'");
        let diff = compute_safe_tail_diff_detailed(already, &target, MAX_LIVE_BACKSPACES)
            .expect("must produce minimal tail replacement");
        assert_eq!(diff.backspaces, 3, "should only backspace 'end', got {diff:?}");
        assert_eq!(diff.insert, "held backward and the");
    }

    #[test]
    fn pause_rollover_preserves_held_back_capture_word() {
        let mut engine = LiveDictationEngine::new(true);
        // 1.5s speech -> 1.8s silence -> 0.5s resumed speech
        let mut pcm: Vec<f32> = (0..24_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.2)
            .collect();
        assert!(engine.slice_window(&pcm).is_some());
        let p1 = engine
            .plan_pass(pcm.len(), "I just tried to say capture")
            .expect("pass 1");
        engine.commit_pass(&p1, true);
        // Simulate stability window holding back trailing word "capture".
        engine.typed_text = "I just tried to say".to_string();
        engine.last_transcript = "I just tried to say capture".to_string();
        engine.prev_transcript = "I just tried to say capture".to_string();
        engine.stable_same_passes = 1;

        // 3.3s silent pause + 0.5s resumed speech triggers pause-boundary rollover.
        pcm.extend(vec![0.001f32; 52_800]);
        let _ = engine.slice_window(&pcm);
        pcm.extend(
            (0..8_000)
                .map(|i| (2.0 * std::f32::consts::PI * 500.0 * i as f32 / 16_000.0).sin() * 0.2),
        );
        assert!(engine.slice_window(&pcm).is_some());

        assert_eq!(
            engine.committed_window_prefix, "I just tried to say capture",
            "pause rollover must preserve held-back word 'capture'"
        );
        assert_eq!(engine.rollover_events.len(), 1);
        assert_eq!(engine.rollover_events[0].kind, RolloverKind::PauseBoundary);
        assert_eq!(engine.rollover_events[0].preserved_held_back_words, 1);
    }

    #[test]
    fn continuous_rollover_merge_handles_five_second_overlap_and_trailing_word_fix() {
        let prefix = "Otherwise the cursor moves forward past the held backward and the rest of the paragraph loses context and starts capitalizing words randomly right in the middle. Adding a generous 5 second overlap and preserving the";
        let window = "capitalizing words randomly right in the middle, adding a generous five second overlap and preserving held backwards guarantees continuous fast speech";

        let merged = merge_windowed_live_transcript(prefix, window);
        assert!(
            merged.ends_with("Adding a generous 5 second overlap and preserving held backwards guarantees continuous fast speech"),
            "must splice cleanly at penultimate tail anchor without duplicating 5s overlap, got: {merged}"
        );
        assert_eq!(
            merged.matches("Adding a generous").count(),
            1,
            "must never duplicate the overlapped sentence: {merged}"
        );
    }

    #[test]
    fn stopword_one_word_anchor_never_duplicates_earlier_clause() {
        let already = "When I talk quickly during always on dictation right in the middle adding a generous 5 second overlap and preserving the";
        let desired = "When I talk quickly during always-on dictation right in the middle adding a generous 5 second overlap and preserving held backwards is good";

        let diff = compute_safe_tail_diff_detailed(already, desired, MAX_LIVE_BACKSPACES);
        if let Some(ref d) = diff {
            let applied = apply_tail_edit(already, d.backspaces, &d.insert);
            assert_eq!(
                applied.matches("middle").count(),
                1,
                "trailing stopword 'the' must NEVER match earlier 'the' in 'in the middle': {d:?}"
            );
        }
    }

    #[test]
    fn post_pause_sentence_reusing_phrase_is_never_eaten_by_overlap_merge() {
        let prefix = "First thought. Second thought after pausing.";
        let window = "And final thought after a long break.";
        assert_eq!(
            merge_windowed_live_transcript(prefix, window),
            "First thought. Second thought after pausing. And final thought after a long break."
        );
    }

    #[test]
    fn soft_mid_sentence_syllables_and_short_thinking_pause_do_not_trigger_rollover() {
        let mut engine = LiveDictationEngine::new(true).with_noise_gate(0.025);
        // 1.0s close-mic speech (peak 0.045), mimicking user's real flagged mic level.
        let mut pcm: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 320.0 * i as f32 / 16_000.0).sin() * 0.045)
            .collect();
        assert!(engine.slice_window(&pcm).is_some());
        let p1 = engine
            .plan_pass(pcm.len(), "It sometimes cuts things")
            .expect("pass 1");
        engine.commit_pass(&p1, true);
        engine.typed_text = "It sometimes cuts things".to_string();
        engine.last_transcript = "It sometimes cuts things".to_string();
        engine.stable_same_passes = 1;

        // 1.9s thinking pause followed by a soft word ("off", peak 0.019, rms ~0.013 — below strict 0.0234 onset!).
        pcm.extend(vec![0.0004f32; 30_400]);
        let _ = engine.slice_window(&pcm);
        pcm.extend(
            (0..6_400)
                .map(|i| (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin() * 0.019),
        );
        assert!(
            engine.slice_window(&pcm).is_some(),
            "soft mid-sentence word ('off' at peak 0.019) must wake Whisper instead of being cut off"
        );
        assert!(
            engine.rollover_events.is_empty(),
            "1.9s thinking pause on a short window must NOT roll over and capitalize mid-sentence"
        );
    }

    #[test]
    fn stalled_locked_prefix_divergence_auto_recovers_via_window_rollover() {
        let mut engine = LiveDictationEngine::new(true);
        // 5 seconds of active speech so window_start=0 and sample_count=80_000 (>= 3s).
        let pcm = vec![0.10f32; 80_000];
        assert!(engine.slice_window(&pcm).is_some());

        // Simulate a locked completed sentence followed by a short stopword ("of") where Whisper
        // mutates both the earlier locked sentence AND the trailing clause so tail-diff returns None.
        engine.typed_text =
            "First sentence is completely locked. And we ended on a short word of".to_string();
        engine.prev_transcript =
            "First sentence was totally rewritten. Plus different phrasing now continuing with several brand new words".to_string();
        let mutated_pass =
            "First sentence was totally rewritten. Plus different phrasing now continuing with several brand new words right now";

        let p1 = engine
            .plan_pass(72_000, mutated_pass)
            .expect("pass 1 returns plan");
        assert!(p1.delta.is_none(), "locked-prefix divergence should safely skip destructive backspaces");
        assert_eq!(engine.stalled_new_word_passes, 1);

        let p2 = engine
            .plan_pass(80_000, mutated_pass)
            .expect("pass 2 returns plan");
        assert!(p2.delta.is_none());
        assert_eq!(engine.stalled_new_word_passes, 2);

        // Next slice_window call must auto-roll forward and commit `typed_text` so tracking resumes!
        let next_window = engine.slice_window(&pcm);
        assert!(next_window.is_some(), "stall recovery must produce a fresh active window");
        assert_eq!(engine.stalled_new_word_passes, 0);
        assert!(
            engine.window_start_sample > 0,
            "window_start_sample must advance on stall recovery"
        );
        assert_eq!(engine.committed_window_prefix, engine.typed_text);
    }

    #[test]
    fn plan_final_audio_from_handles_compacted_long_session_offsets() {
        let mut engine = LiveDictationEngine::new(false);
        // Simulate 15 minutes (14_400_000 samples) into an always-on session where the audio
        // buffer compacted up to base_sample = 14_000_000 and active window starts at 14_240_000.
        let base_sample = 14_000_000usize;
        engine.context_start_sample = 14_200_000;
        engine.window_start_sample = 14_240_000;
        engine.committed_window_prefix = "Earlier paragraph from long session.".to_string();
        engine.typed_text = "Earlier paragraph from long session.".to_string();
        engine.last_transcript = "Earlier paragraph from long session.".to_string();

        // 20 seconds remaining in compacted buffer (14_000_000 .. 14_320_000), with active speech
        // in the last 5 seconds (14_240_000 .. 14_320_000).
        let mut compacted_pcm = vec![0.001f32; 320_000];
        for s in &mut compacted_pcm[240_000..] {
            *s = 0.08;
        }
        match engine.plan_final_audio_from(base_sample, &compacted_pcm) {
            FinalAudioPlan::RunWhisper { prefix, pcm_slice } => {
                assert_eq!(prefix.as_deref(), Some("Earlier paragraph from long session."));
                assert_eq!(pcm_slice.len(), 80_000);
            }
            other => panic!("expected RunWhisper on compacted final tail, got {other:?}"),
        }
    }

    #[test]
    fn detect_dropped_words_flags_missing_words_case_and_punct_insensitively() {
        assert_eq!(
            detect_dropped_words(
                "I just tried to say capture, and it did not capture!",
                "I just tried to say and it did not capture."
            ),
            vec!["capture".to_string()]
        );
        assert!(detect_dropped_words("Hello, world!", "hello world").is_empty());
    }

    #[test]
    fn penultimate_anchor_never_jumps_back_to_earlier_sentence_and_duplicates_text() {
        // Repro from live trace #51: already_typed ended with "...look at the" while an earlier
        // sentence 100+ words back contained "...automatically look at what I flagged...".
        // When Whisper later revised the tail to a different phrase, penultimate anchoring on
        // ["look", "at"] must NOT match the earlier occurrence and re-paste 570 chars.
        let earlier = "As I'm developing, basically when I flag something, I want you to automatically look at what I flagged, and the comments I left on why I flagged it, and then try to figure out a fix. So that is what I'm adding for now Okay, what we have right now seems to work pretty well. I'm just wondering if the performance can be improved sometimes because sometimes there are edge cases where I am saying something and they didn't catch it but so far it works. Seems to be working pretty well. If we can use a stronger model to maybe do post processing after the live, if not, then it's okay. I just want to confirm that this is okay The LLMs are more polished than on";
        let already_typed = format!("{earlier} And now, we're going to do a little bit of a quick look at the");
        let prev = format!("{earlier} And that's it.");
        let curr = format!("{earlier} www.larryweaver.com");

        let target = compute_live_target_text(&prev, &curr, &already_typed, false);
        assert!(
            target.is_none(),
            "anchor search must not jump back 100+ words to duplicate earlier text, got: {target:?}"
        );
    }

    #[test]
    fn skip_muted_audio_advances_past_hud_typing_without_losing_prefix() {
        let mut engine = LiveDictationEngine::new(true);
        let mut pcm = vec![0.12f32; 16_000]; // 1s real speech
        assert!(engine.slice_window(&pcm).is_some());
        let p1 = engine.plan_pass(pcm.len(), "Hello world").unwrap();
        engine.commit_pass(&p1, true);
        let p2 = engine.plan_pass(pcm.len(), "Hello world").unwrap();
        engine.commit_pass(&p2, true);
        assert_eq!(engine.typed_text, "Hello world");

        // 5s of loud keyboard typing while the user focused the HUD Flag comment box.
        pcm.extend(vec![0.20f32; 16_000 * 5]);
        engine.skip_muted_audio(pcm.len());
        assert_eq!(engine.committed_window_prefix, "Hello world");
        assert_eq!(engine.typed_text, "Hello world");
        assert_eq!(engine.window_start_sample, pcm.len());
        assert!(!engine.speech_onset_detected);

        // Immediately after leaving the HUD (silence), Whisper must stay asleep and NOT transcribe
        // the skipped keyboard clicks.
        pcm.extend(vec![0.001f32; 8_000]);
        assert!(engine.slice_window(&pcm).is_none());

        // New speech after leaving the HUD wakes cleanly and appends onto "Hello world".
        pcm.extend(vec![0.12f32; 16_000]);
        let win = engine.slice_window(&pcm).expect("new speech after HUD focus must wake");
        assert!(win.len() <= 16_000 + 8_000, "window must exclude skipped HUD-typing audio");
    }

    #[test]
    fn idle_sleep_waits_for_post_speech_silence_to_catch_trailing_as_well() {
        let mut engine = LiveDictationEngine::new(true);
        // 1.5s active speech ending right at the live edge (0ms post-speech silence).
        let mut pcm = vec![0.10f32; 24_000];
        assert!(engine.slice_window(&pcm).is_some());
        let p1 = engine
            .plan_pass(pcm.len(), "Because we use this in other workflows.")
            .unwrap();
        engine.commit_pass(&p1, true);

        // 100ms later while trailing speech ("as well") is still finishing — Whisper repeats
        // the prior text before decoding the tail, setting stable_same_passes = 1.
        pcm.extend(vec![0.045f32; 1_600]);
        assert!(engine.slice_window(&pcm).is_some());
        let p2 = engine
            .plan_pass(pcm.len(), "Because we use this in other workflows.")
            .unwrap();
        engine.commit_pass(&p2, p2.delta.is_some());
        assert_eq!(engine.stable_same_passes, 1);

        // 300ms of trailing post-speech silence arrives: engine MUST run one post-speech
        // confirmation pass (NOT sleep immediately!) so Whisper can decode "as well".
        pcm.extend(vec![0.0005f32; 4_800]);
        assert!(
            engine.slice_window(&pcm).is_some(),
            "must run a post-speech confirmation pass before idling so trailing words aren't dropped"
        );
        let p3 = engine
            .plan_pass(pcm.len(), "Because we use this in other workflows as well.")
            .unwrap();
        engine.commit_pass(&p3, p3.delta.is_some());
        // After a final confirmation pass that saw >= 250ms post-speech silence, idle sleep activates.
        pcm.extend(vec![0.0005f32; 4_800]);
        assert!(engine.slice_window(&pcm).is_some());
        let p4 = engine
            .plan_pass(pcm.len(), "Because we use this in other workflows as well.")
            .unwrap();
        engine.commit_pass(&p4, p4.delta.is_some());
        assert!(engine.typed_text.ends_with("as well"));
        pcm.extend(vec![0.0005f32; 8_000]);
        assert!(engine.slice_window(&pcm).is_none());
    }

    #[test]
    fn confirmed_sentence_is_not_erased_when_next_sentence_briefly_drops_it() {
        let mut engine = LiveDictationEngine::new(true);
        engine.committed_window_prefix = "Because we would use this in other workflows".to_string();
        engine.typed_text = engine.committed_window_prefix.clone();
        engine.prev_transcript = engine.committed_window_prefix.clone();

        // User says "As well." and it stabilizes across 4 consecutive passes.
        for i in 0..4 {
            let p = engine.plan_pass(16_000 * (i + 1), "As well.").unwrap();
            engine.commit_pass(&p, p.delta.is_some());
        }
        assert_eq!(
            engine.typed_text,
            "Because we would use this in other workflows As well"
        );

        // User starts the next sentence; Whisper briefly drops the leading "As well." on two passes.
        let p_a = engine.plan_pass(80_000, "It just missed me as well.").unwrap();
        engine.commit_pass(&p_a, p_a.delta.is_some());
        let p_b = engine.plan_pass(84_000, "It just missed me as well.").unwrap();
        if let Some((bs, _)) = p_b.delta {
            assert_eq!(bs, 0, "must never backspace and erase confirmed 'As well'");
        }
        engine.commit_pass(&p_b, p_b.delta.is_some());
        assert!(
            engine.typed_text.contains("workflows As well It just missed me as well"),
            "confirmed 'As well' must be preserved, got: {:?}",
            engine.typed_text
        );

        // Single-word stem self-correction ("flied" -> "flagged") MUST still work even after 4 passes!
        let mut e2 = LiveDictationEngine::new(true);
        for i in 0..4 {
            let p = e2.plan_pass(16_000 * (i + 1), "I just flied.").unwrap();
            e2.commit_pass(&p, p.delta.is_some());
        }
        assert_eq!(e2.typed_text, "I just flied");
        let pf1 = e2.plan_pass(80_000, "I just flagged the conversation.").unwrap();
        e2.commit_pass(&pf1, pf1.delta.is_some());
        let pf2 = e2.plan_pass(84_000, "I just flagged the conversation.").unwrap();
        e2.commit_pass(&pf2, pf2.delta.is_some());
        assert_eq!(e2.typed_text, "I just flagged the conversation");

        // Repro from drop-20261224-194336: an in-place wobble ("existing task" -> "X16 task")
        // after 3 stable passes must NEVER duplicate "X16 task" onto "existing task", and must
        // cleanly append the rest of the sentence once speech continues.
        let mut e3 = LiveDictationEngine::new(true);
        for i in 0..3 {
            let p = e3
                .plan_pass(16_000 * (i + 1), "Should I turn off the existing task?")
                .unwrap();
            e3.commit_pass(&p, p.delta.is_some());
        }
        assert_eq!(e3.typed_text, "Should I turn off the existing task");
        for i in 3..5 {
            let p = e3
                .plan_pass(16_000 * (i + 1), "Should I turn off the X16 task?")
                .unwrap();
            assert!(
                p.delta.is_none(),
                "in-place wobble 'existing task' -> 'X16 task' must not duplicate, got: {:?}",
                p.delta
            );
            e3.commit_pass(&p, p.delta.is_some());
        }
        let p_cont1 = e3
            .plan_pass(
                96_000,
                "Should I turn off the X16 task and rerun with the reusable skill?",
            )
            .unwrap();
        e3.commit_pass(&p_cont1, p_cont1.delta.is_some());
        let p_cont2 = e3
            .plan_pass(
                104_000,
                "Should I turn off the X16 task and rerun with the reusable skill?",
            )
            .unwrap();
        e3.commit_pass(&p_cont2, p_cont2.delta.is_some());
        assert_eq!(
            e3.typed_text,
            "Should I turn off the existing task and rerun with the reusable skill"
        );
    }

    #[test]
    fn flag_episode_split_isolates_next_utterance_and_empty_stop() {
        let mut engine = LiveDictationEngine::new(true);
        let mut pcm = vec![0.12f32; 16_000 * 2]; // 2s speech in episode 1
        assert!(engine.slice_window(&pcm).is_some());
        let p1 = engine
            .plan_pass(pcm.len(), "First episode dictated sentence")
            .unwrap();
        engine.commit_pass(&p1, p1.delta.is_some());
        let p2 = engine
            .plan_pass(pcm.len() + 3_200, "First episode dictated sentence")
            .unwrap();
        engine.commit_pass(&p2, p2.delta.is_some());
        assert_eq!(engine.typed_text, "First episode dictated sentence");

        // Flagging splits into a fresh episode anchored at the current sample count.
        let split_at = pcm.len();
        engine.reset_for_context_switch(split_at);
        assert!(engine.typed_text.is_empty());
        assert_eq!(engine.context_start_sample, split_at);
        assert_eq!(engine.window_start_sample, split_at);

        // If user stops immediately after flagging (only silence arrived), final plan returns
        // empty ReuseText so the empty fresh card is dismissed without re-transcribing episode 1.
        pcm.extend(std::iter::repeat_n(0.0f32, 16_000));
        assert!(engine.slice_window(&pcm).is_none());
        match engine.plan_final_audio(&pcm) {
            FinalAudioPlan::ReuseText(txt) => assert!(txt.is_empty()),
            other => panic!("expected empty ReuseText on silent stop after flag split, got {other:?}"),
        }

        // If user speaks again in episode 2, Whisper only sees episode 2's audio and types fresh text
        // with zero backspaces into episode 1.
        pcm.extend(std::iter::repeat_n(0.12f32, 16_000));
        let win = engine
            .slice_window(&pcm)
            .expect("episode 2 speech must wake Whisper");
        // Only episode 2's speech (+ 200ms leading-silence pre-roll), never episode 1's 2s.
        assert!(
            win.len() >= 16_000 && win.len() <= 32_000,
            "expected episode 2 window in 16000..=32000 samples, got {}",
            win.len()
        );
        let p3 = engine.plan_pass(pcm.len(), "Second episode text").unwrap();
        engine.commit_pass(&p3, p3.delta.is_some());
        let p4 = engine
            .plan_pass(pcm.len() + 3_200, "Second episode text")
            .unwrap();
        assert_eq!(p4.delta, Some((0, "Second episode text".to_string())));
        engine.commit_pass(&p4, true);
        assert_eq!(engine.typed_text, "Second episode text");
    }

    #[test]
    fn dual_model_pause_polish_fires_once_after_idle_silence_and_fixes_streaming_slip() {
        let mut engine = LiveDictationEngine::new(true);
        // 1.5s of speech ("Was this updated?") followed by 0.3s trailing silence.
        let mut pcm = vec![0.10f32; 24_000];
        pcm.extend(std::iter::repeat_n(0.0f32, 4_800));
        assert!(engine.slice_window(&pcm).is_some());

        // Simulate small.en-q5_1 stabilizing on the misheard phrase "What's this updated?".
        let p1 = engine.plan_pass(pcm.len(), "What's this updated?").unwrap();
        engine.commit_pass(&p1, p1.delta.is_some());
        let p2 = engine.plan_pass(pcm.len(), "What's this updated?").unwrap();
        engine.commit_pass(&p2, p2.delta.is_some());
        assert_eq!(engine.typed_text, "What's this updated");

        // At 0.4s total silence (< 0.8s threshold), pause-polish must NOT fire yet.
        pcm.extend(std::iter::repeat_n(0.0f32, 1_600));
        assert!(engine.slice_window(&pcm).is_none());
        assert!(engine.plan_pause_polish_from(0, &pcm).is_none());

        // Once >= 0.8s of silence has elapsed since last_speech_sample, pause-polish fires ONCE.
        pcm.extend(std::iter::repeat_n(0.0f32, 8_000));
        assert!(engine.slice_window(&pcm).is_none());
        let polish_win = engine
            .plan_pause_polish_from(0, &pcm)
            .expect("pause polish should trigger after 800ms idle silence");
        assert!(polish_win.len() >= MIN_LIVE_WINDOW_SAMPLES);

        // Must NOT trigger a second time on the same speech span.
        pcm.extend(std::iter::repeat_n(0.0f32, 3_200));
        assert!(engine.plan_pause_polish_from(0, &pcm).is_none());

        // Apply primary-model (`large-v3-turbo`) polish result.
        let polish_plan = engine
            .plan_pause_polish_diff("Was this updated?")
            .expect("polish diff should produce replacement plan");
        assert_eq!(
            polish_plan.delta,
            Some((18, "as this updated?".to_string())),
            "should share leading 'W' and replace only the divergent suffix"
        );
        let hud = engine.commit_pause_polish(&polish_plan, true);
        assert_eq!(engine.typed_text, "Was this updated?");
        assert_eq!(hud, "Was this updated?");

        // Stopping later with no additional speech reuses the already-polished text in 0ms.
        match engine.plan_final_audio(&pcm) {
            FinalAudioPlan::ReuseText(txt) => assert_eq!(txt, "Was this updated?"),
            other => panic!("expected 0ms ReuseText after pause polish, got {other:?}"),
        }
    }

    #[test]
    fn pause_polish_never_erases_committed_prefix_or_truncates_active_sentence() {
        let mut engine = LiveDictationEngine::new(true);
        engine.speech_onset_detected = true;
        engine.committed_window_prefix = "First sentence.".to_string();
        engine.last_rollover_had_overlap = false;
        engine.typed_text = "First sentence. What's this updated".to_string();
        engine.last_transcript = engine.typed_text.clone();
        engine.prev_transcript = engine.typed_text.clone();
        engine.stable_same_passes = 1;
        engine.last_speech_sample = 80_000;
        engine.last_transcribed_samples = 86_000;

        // Clean active-window polish preserves "First sentence." untouched.
        let ok_plan = engine
            .plan_pause_polish_diff("Was this updated?")
            .expect("active window polish should succeed");
        let (bs, insert) = ok_plan.delta.clone().expect("expected non-empty delta");
        assert!(
            engine.typed_text.chars().count() - bs >= engine.committed_window_prefix.chars().count(),
            "pause polish must never backspace into committed_window_prefix"
        );
        assert_eq!(
            apply_tail_edit(&engine.typed_text, bs, &insert),
            "First sentence. Was this updated?"
        );

        // Truncated hallucination dropping >=2 words from active window is rejected.
        assert!(engine.plan_pause_polish_diff("Updated.").is_none());
        // Blank/noise hallucination is rejected.
        assert!(engine.plan_pause_polish_diff("[BLANK_AUDIO]").is_none());
    }

    #[test]
    fn pause_polish_allows_split_word_merges_while_blocking_truncations() {
        let mut engine = LiveDictationEngine::new(true);
        engine.speech_onset_detected = true;
        engine.typed_text = "How did this come in for me".to_string();
        engine.last_transcript = engine.typed_text.clone();
        engine.prev_transcript = engine.typed_text.clone();
        engine.stable_same_passes = 1;
        engine.last_speech_sample = 24_000;
        engine.last_transcribed_samples = 30_699;

        // Repro #5: small.en split "Run" -> "How did" and "command" -> "come in" (7 words ->
        // 5 words, 27 -> 24 chars = 89% char retention). Primary-model polish MUST apply!
        let plan = engine
            .plan_pause_polish_diff("Run this command for me.")
            .expect("split-word repair by primary model must not be rejected as truncation");
        let (bs, insert) = plan.delta.expect("expected in-place repair delta");
        assert_eq!(
            apply_tail_edit(&engine.typed_text, bs, &insert),
            "Run this command for me."
        );

        // Multi-word semantic split repair ("park tree" -> "worktree", "clip it" -> "clippy")
        // drops 2 words while retaining >85% of characters -> accepted cleanly.
        engine.typed_text = "check the park tree and run cargo clip it".to_string();
        let repair_plan = engine
            .plan_pause_polish_diff("check the worktree and run cargo clippy")
            .expect("semantic split-word repair should be accepted");
        let (bs, insert) = repair_plan.delta.expect("expected split-word repair delta");
        assert_eq!(
            apply_tail_edit(&engine.typed_text, bs, &insert),
            "check the worktree and run cargo clippy"
        );

        // Genuine truncation (>40% of active words/chars dropped) is still rejected!
        engine.typed_text = "I want to check the whole repo and run all tests".to_string();
        assert!(engine.plan_pause_polish_diff("I want to check").is_none());
    }

    #[test]
    fn pause_polish_blocks_word_deleting_truncation_and_proper_noun_hallucination() {
        let mut engine = LiveDictationEngine::new(true);

        // Repro (2026-12-27 drop-230740-398): small.en-q5_1 typed "I said ablations" cleanly,
        // then large-v3-turbo-q8_0 pause-polish tried to backspace 9 chars and overwrite it with
        // the TitleCase phonetic hallucination "Appalations.".
        engine.typed_text = "It looks like we have extra GPUs, can you create a subagent to check the number of GPUs and then I want to run applications with that? I said ablations".to_string();
        assert!(
            engine
                .plan_pause_polish_diff(
                    "It looks like we have extra GPUs. Can you create a sub-agent to check the number of GPUs and then I want to run Appalations with that? I said Appalations."
                )
                .is_none(),
            "pause-polish must not overwrite a mid-sentence lowercase word with a different TitleCase proper-noun hallucination"
        );

        // Repro (2026-12-27 06:00:33 trace): pause-polish truncated "work for me." -> "work..."
        // with backspaces=7 and no alphanumeric replacement.
        engine.typed_text = "I want you to do an exercise and work for me.".to_string();
        assert!(
            engine
                .plan_pause_polish_diff("I want you to do an exercise and work...")
                .is_none(),
            "pause-polish must not purely delete already-typed tail words"
        );

        // Positive controls: same-word capitalization, acronyms, lowercase repairs, sentence-start
        // edits, and punctuation-only polish MUST still be accepted.
        engine.typed_text = "I use orca".to_string();
        assert!(
            engine.plan_pause_polish_diff("I use Orca.").is_some(),
            "same-word capitalization should not be rejected"
        );

        engine.typed_text = "switch to llama CBP".to_string();
        let acro = engine
            .plan_pause_polish_diff("switch to llama cpp")
            .expect("acronym repair should be allowed");
        let (bs, ins) = acro.delta.expect("expected acronym delta");
        assert_eq!(
            apply_tail_edit(&engine.typed_text, bs, &ins),
            "switch to llama cpp"
        );

        engine.typed_text = "check the mpc".to_string();
        let all_caps = engine
            .plan_pause_polish_diff("check the MCP")
            .expect("ALL-CAPS acronym repair should be allowed");
        let (bs, ins) = all_caps.delta.expect("expected ALL-CAPS acronym delta");
        assert_eq!(
            apply_tail_edit(&engine.typed_text, bs, &ins),
            "check the MCP"
        );

        engine.typed_text = "you should be able to find".to_string();
        let repair = engine
            .plan_pause_polish_diff("you should be able to flag")
            .expect("lowercase word repair should be allowed");
        let (bs, ins) = repair.delta.expect("expected word repair delta");
        assert_eq!(
            apply_tail_edit(&engine.typed_text, bs, &ins),
            "you should be able to flag"
        );

        engine.typed_text = "run ablations.".to_string();
        let punct = engine
            .plan_pause_polish_diff("run ablations?")
            .expect("punctuation-only edit should be allowed");
        assert!(punct.delta.is_none() || matches!(punct.delta, Some((1, ref ins)) if ins == "?"));

        engine.typed_text = "run ablations".to_string();
        let punct_add = engine
            .plan_pause_polish_diff("run ablations?")
            .expect("terminal punctuation append should be allowed");
        let (bs, ins) = punct_add.delta.expect("expected punctuation delta");
        assert_eq!(
            apply_tail_edit(&engine.typed_text, bs, &ins),
            "run ablations?"
        );
    }

    #[test]
    fn has_speech_in_slice_trusts_silero_over_loud_non_speech_breaths_and_clicks() {
        // Repro #6: post-sentence sigh/exhale/desk-bump (`peak=0.450, rms=0.080, vad=0.091`)
        // exceeded raw energy thresholds and falsely triggered `polish_watch_handle` to abort
        // `large-v3-turbo` pause-polish mid-encode (`whisper_full_with_state: failed to encode`).
        fn mock_available() -> bool {
            true
        }
        fn mock_no_bounds(
            _slice: &[f32],
            _min_rel: usize,
            _min_frames: usize,
        ) -> Option<Option<(usize, usize)>> {
            Some(None)
        }
        fn mock_full_bounds(
            slice: &[f32],
            min_rel: usize,
            _min_frames: usize,
        ) -> Option<Option<(usize, usize)>> {
            Some(Some((min_rel, slice.len())))
        }
        fn mock_silero_rejects_breath(_slice: &[f32], _min_frames: usize) -> Option<bool> {
            Some(false)
        }
        fn mock_silero_accepts_speech(_slice: &[f32], _min_frames: usize) -> Option<bool> {
            Some(true)
        }

        let loud_sigh = vec![0.12f32; 4_096];
        let quiet_speech = vec![0.004f32; 4_096];
        let dead_silence = vec![0.0001f32; 4_096];

        // With Silero VAD enabled, loud non-speech breath/sigh/bump must NOT report speech!
        let engine_non_speech = LiveDictationEngine::new(true)
            .with_silero_vad(true)
            .with_vad_backend(VadBackend {
                is_available: mock_available,
                speech_sample_bounds_from: mock_no_bounds,
                has_human_speech: mock_silero_rejects_breath,
            });
        assert!(
            !engine_non_speech.has_speech_in_slice(&loud_sigh),
            "Silero non-speech decision must override raw energy so breaths never abort pause-polish"
        );

        // Real speech (even quiet USB-mic speech below raw energy threshold) still triggers immediately.
        let engine_speech = LiveDictationEngine::new(true)
            .with_silero_vad(true)
            .with_vad_backend(VadBackend {
                is_available: mock_available,
                speech_sample_bounds_from: mock_full_bounds,
                has_human_speech: mock_silero_accepts_speech,
            });
        assert!(engine_speech.has_speech_in_slice(&quiet_speech));
        // Dead silence short-circuits before Silero.
        assert!(!engine_speech.has_speech_in_slice(&dead_silence));

        // Without Silero VAD, energy fallback still detects loud speech cleanly.
        let engine_energy_only = LiveDictationEngine::new(true).with_silero_vad(false);
        assert!(engine_energy_only.has_speech_in_slice(&loud_sigh));
    }

    #[test]
    fn has_speech_in_tail_scopes_silero_to_target_tail_and_rejects_breaths() {
        fn mock_available() -> bool {
            true
        }
        fn mock_speech_only_in_warmup(
            slice: &[f32],
            min_rel: usize,
            _min_frames: usize,
        ) -> Option<Option<(usize, usize)>> {
            // Simulate speech in `[0..4096]` (warmup) and non-speech room tone in `[4096..]`.
            let speech_end = 4_096.min(slice.len());
            if min_rel < speech_end {
                Some(Some((min_rel, speech_end)))
            } else {
                Some(None)
            }
        }
        fn mock_speech_in_tail(
            slice: &[f32],
            min_rel: usize,
            _min_frames: usize,
        ) -> Option<Option<(usize, usize)>> {
            if slice.len().saturating_sub(min_rel) >= 1_024 {
                Some(Some((min_rel, slice.len())))
            } else {
                Some(None)
            }
        }
        fn mock_silero_true(_slice: &[f32], _min_frames: usize) -> Option<bool> {
            Some(true)
        }

        // Buffer: 256 ms prior speech warmup + 96 ms loud non-speech exhale/room-tone tail.
        let mut buf = vec![0.10f32; 4_096];
        buf.extend(std::iter::repeat_n(0.03f32, 1_536));

        let engine_warmup_only = LiveDictationEngine::new(true)
            .with_silero_vad(true)
            .with_vad_backend(VadBackend {
                is_available: mock_available,
                speech_sample_bounds_from: mock_speech_only_in_warmup,
                has_human_speech: mock_silero_true,
            });
        assert!(engine_warmup_only.uses_silero_vad());
        assert!(
            !engine_warmup_only.has_speech_in_tail(&buf, 4_096),
            "speech inside leading warmup context must not trigger on a non-speech recent tail"
        );

        let engine_real_tail = LiveDictationEngine::new(true)
            .with_silero_vad(true)
            .with_vad_backend(VadBackend {
                is_available: mock_available,
                speech_sample_bounds_from: mock_speech_in_tail,
                has_human_speech: mock_silero_true,
            });
        assert!(engine_real_tail.has_speech_in_tail(&buf, 4_096));

        // Dead silence tail short-circuits without calling Silero.
        let mut silent_tail = vec![0.10f32; 4_096];
        silent_tail.extend(std::iter::repeat_n(0.0001f32, 1_536));
        assert!(!engine_real_tail.has_speech_in_tail(&silent_tail, 4_096));
    }

    #[test]
    fn has_pending_pause_polish_defers_smart_turn_until_polish_attempted_and_respects_cap() {
        let mut engine = LiveDictationEngine::new(true).with_silero_vad(false);
        let mut pcm = vec![0.10f32; 24_000];
        pcm.extend(std::iter::repeat_n(0.0f32, 6_400)); // 400 ms silence
        assert!(engine.slice_window(&pcm).is_some());
        let p1 = engine.plan_pass(pcm.len(), "Run this command for me").unwrap();
        engine.commit_pass(&p1, p1.delta.is_some());
        let p2 = engine.plan_pass(pcm.len(), "Run this command for me").unwrap();
        engine.commit_pass(&p2, p2.delta.is_some());

        // At 400 ms silence before pause-polish has run, dual-model polish is pending.
        assert!(engine.has_pending_pause_polish(pcm.len()));

        // Bounded deferral safety cap: past `PAUSE_POLISH_DEFER_MAX_SILENCE_SAMPLES`, never stall.
        assert!(
            !engine.has_pending_pause_polish(
                engine.last_speech_sample + PAUSE_POLISH_DEFER_MAX_SILENCE_SAMPLES
            )
        );

        // Once pause-polish runs at >= 800 ms silence, deferral clears immediately.
        pcm.extend(std::iter::repeat_n(0.0f32, 9_600)); // total 1000 ms silence
        assert!(engine.slice_window(&pcm).is_none());
        assert!(engine.plan_pause_polish_from(0, &pcm).is_some());
        assert!(!engine.has_pending_pause_polish(pcm.len()));

        // Single-model engines never defer for pause-polish.
        let mut single = LiveDictationEngine::new(false).with_silero_vad(false);
        single.speech_onset_detected = true;
        single.typed_text = "Run this command for me".to_string();
        single.last_speech_sample = 24_000;
        assert!(!single.has_pending_pause_polish(30_400));
    }

    #[test]
    fn single_model_skips_pause_polish() {
        let mut engine = LiveDictationEngine::new(false);
        let mut pcm = vec![0.10f32; 24_000];
        pcm.extend(std::iter::repeat_n(0.0f32, 4_800));
        assert!(engine.slice_window(&pcm).is_some());
        let p = engine.plan_pass(pcm.len(), "Was this updated?").unwrap();
        engine.commit_pass(&p, p.delta.is_some());
        let p2 = engine.plan_pass(pcm.len(), "Was this updated?").unwrap();
        engine.commit_pass(&p2, p2.delta.is_some());

        pcm.extend(std::iter::repeat_n(0.0f32, 16_000));
        assert!(engine.slice_window(&pcm).is_none());
        assert!(engine.plan_pause_polish_from(0, &pcm).is_none());
    }

    #[test]
    fn merge_prefix_with_window_respects_pause_vs_continuous_overlap() {
        let mut engine = LiveDictationEngine::new(true);

        // Non-overlapping PauseBoundary rollover: intentionally repeated words MUST be preserved.
        engine.last_rollover_had_overlap = false;
        assert_eq!(
            engine.merge_prefix_with_window("Okay let's test this", "test this again"),
            "Okay let's test this test this again"
        );

        // Overlapping ContinuousWindow rollover: shared 5s overlap MUST be deduplicated.
        engine.last_rollover_had_overlap = true;
        assert_eq!(
            engine.merge_prefix_with_window("Okay let's test this", "test this again"),
            "Okay let's test this again"
        );
    }

    #[test]
    fn plan_final_audio_respects_window_start_and_skips_silent_pre_onset_stop() {
        let mut engine = LiveDictationEngine::new(true);

        // 1. Pre-onset pure silence -> stop returns empty ReuseText without invoking Whisper.
        let silent_pcm = vec![0.0f32; 16_000 * 3];
        assert!(engine.slice_window(&silent_pcm).is_none());
        match engine.plan_final_audio(&silent_pcm) {
            FinalAudioPlan::ReuseText(txt) => assert!(txt.is_empty()),
            other => panic!("expected empty ReuseText on silent pre-onset stop, got {other:?}"),
        }

        // 2. Pre-onset noise skipped by advancing `window_start_sample` to 4.5s (72_000) before
        //    real 1.0s speech at 5.0s..6.0s -> stop must NOT re-feed the earlier 4.5s of noise!
        let mut pcm = vec![0.12f32; 16_000 * 4]; // simulated earlier rejected noise
        pcm.extend(std::iter::repeat_n(0.0f32, 16_000)); // 1.0s gap
        pcm.extend(std::iter::repeat_n(0.12f32, 16_000)); // 1.0s real speech at 5.0s..6.0s
        engine.window_start_sample = 72_000;
        engine.speech_onset_detected = true;
        match engine.plan_final_audio(&pcm) {
            FinalAudioPlan::RunWhisper { prefix, pcm_slice } => {
                assert!(prefix.is_none());
                assert!(
                    pcm_slice.len() <= 24_000,
                    "expected stop slice trimmed to window_start_sample (<= 1.5s), got {:.2}s",
                    pcm_slice.len() as f64 / 16_000.0
                );
                assert!(pcm_slice.len() >= 16_000);
            }
            other => panic!("expected RunWhisper on active speech window, got {other:?}"),
        }
    }

    #[test]
    fn pause_polish_recovers_multi_word_misheard_tail_despite_earlier_locked_sentence_diff() {
        // Repro from drop-20261224-201629: small.en-q5_1 typed "them out " before the period AND
        // misheard the last 2 words "into how to optimize this?" as "at that". When large-v3-turbo
        // pause polish fixed both, the earlier diff before '.' used to block the entire polish and
        // drop "into how to optimize this?". Anchoring on ["can", "we", "look"] must cleanly
        // replace "at that" (7 backspaces) with "into how to optimize this?".
        let mut engine = LiveDictationEngine::new(true);
        engine.typed_text =
            "Cargo check is also taking them out a good amount of time. Can we look at that"
                .to_string();
        engine.last_transcript =
            "Cargo check is also taking them out a good amount of time. Can we look at that?"
                .to_string();
        engine.prev_transcript = engine.last_transcript.clone();

        let plan = engine
            .plan_pause_polish_diff(
                "Cargo check is also taking a good amount of time. Can we look into how to optimize this?",
            )
            .expect("pause polish must plan a tail repair");
        assert_eq!(
            plan.delta,
            Some((7, "into how to optimize this?".to_string()))
        );
        assert_eq!(plan.strategy, Some(DiffStrategy::PenultimateTailReplace));
        engine.commit_pause_polish(&plan, true);
        assert_eq!(
            engine.typed_text,
            "Cargo check is also taking them out a good amount of time. Can we look into how to optimize this?"
        );
    }

    #[test]
    fn pause_rollover_never_promotes_unconfirmed_never_typed_opening_noise() {
        // Repro from drop-20261224-223312: a fleeting breath/sigh triggered 1 unconfirmed pass
        // ("Heh.") that 2-pass confirmation correctly refused to type (`typed_text == ""`).
        // After a >2s silent pause, the user spoke "for this recording." and a PauseBoundary
        // rollover fired. Previously `commit_prefix_and_roll_window` fell back to `last_transcript`
        // and froze "Heh." in `committed_window_prefix`, prepending "Heh. " to the real sentence
        // and blocking pause-polish from erasing it.
        let mut engine = LiveDictationEngine::new(true);
        let mut pcm: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 340.0 * i as f32 / 16_000.0).sin() * 0.15)
            .collect();
        assert!(engine.slice_window(&pcm).is_some());

        let p1 = engine
            .plan_pass(pcm.len(), "Heh.")
            .expect("single unconfirmed noise pass");
        assert!(p1.delta.is_none(), "unconfirmed 1-word pass must not type");
        engine.commit_pass(&p1, false);
        assert!(engine.typed_text.is_empty());
        assert_eq!(engine.last_transcript, "Heh.");

        // >2s silent pause + real speech triggers PauseBoundary rollover.
        pcm.extend(vec![0.0005f32; 48_000]);
        let _ = engine.slice_window(&pcm);
        pcm.extend(
            (0..12_000)
                .map(|i| (2.0 * std::f32::consts::PI * 420.0 * i as f32 / 16_000.0).sin() * 0.18),
        );
        assert!(engine.slice_window(&pcm).is_some());
        assert_eq!(engine.rollover_events.len(), 1);
        assert_eq!(engine.rollover_events[0].kind, RolloverKind::PauseBoundary);
        assert!(
            engine.committed_window_prefix.is_empty(),
            "unconfirmed never-typed 'Heh.' must NEVER be promoted into committed_window_prefix, got: {:?}",
            engine.committed_window_prefix
        );
        assert!(engine.last_transcript.is_empty());
        assert!(engine.prev_transcript.is_empty());

        // Subsequent passes of the real utterance must type ONLY "for this recording".
        let r1 = engine
            .plan_pass(pcm.len(), "for this recording.")
            .expect("real pass 1");
        assert_eq!(r1.merged_transcript, "for this recording.");
        assert!(r1.delta.is_none(), "pass 1 waits for 2-pass confirmation");
        engine.commit_pass(&r1, false);

        let r2 = engine
            .plan_pass(pcm.len() + 1_600, "for this recording.")
            .expect("real pass 2");
        assert_eq!(r2.merged_transcript, "for this recording.");
        assert!(r2.delta.is_some());
        engine.commit_pass(&r2, true);
        assert_eq!(engine.typed_text, "for this recording");
    }

    #[test]
    fn skip_muted_audio_never_promotes_unconfirmed_never_typed_opening_noise() {
        let mut engine = LiveDictationEngine::new(true);
        let mut pcm = vec![0.12f32; 16_000];
        assert!(engine.slice_window(&pcm).is_some());

        let p1 = engine.plan_pass(pcm.len(), "Heh.").expect("pass 1");
        assert!(p1.delta.is_none());
        engine.commit_pass(&p1, false);
        assert!(engine.typed_text.is_empty());

        pcm.extend(vec![0.15f32; 16_000 * 3]);
        engine.skip_muted_audio(pcm.len());
        assert!(engine.committed_window_prefix.is_empty());
        assert!(engine.last_transcript.is_empty());
        assert!(engine.prev_transcript.is_empty());
    }

    #[test]
    fn anchored_contraction_fixes_misheard_opening_and_rejects_dropped_first_word() {
        // Repro from drop-20261225-000542 ("should be any other"):
        // P01-P02 typed "and the other" (3 words, 13 chars <= MAX_LIVE_BACKSPACES).
        // P05-P06 agreed on "any other" (2 words, anchored on trailing "other") while the 3rd word
        // wobbled ("optimization" -> "optimizations"). Previously `limit (2) < already_word_count (3)`
        // rejected the contraction, locking "and the other" permanently once "optimizations" appended.
        let mut engine = LiveDictationEngine::new(true);
        let p1 = engine.plan_pass(52_565, "and the other").expect("p1");
        engine.commit_pass(&p1, false);
        let p2 = engine.plan_pass(53_589, "and the other").expect("p2");
        assert!(p2.delta.is_some());
        engine.commit_pass(&p2, true);
        assert_eq!(engine.typed_text, "and the other");

        let p5 = engine
            .plan_pass(64_000, "any other optimization")
            .expect("p5");
        engine.commit_pass(&p5, false);
        let p6 = engine
            .plan_pass(66_048, "any other optimizations")
            .expect("p6");
        assert_eq!(
            p6.delta,
            Some((11, "y other".to_string())),
            "2-pass agreed 'any other' anchored on 'other' must contract 'and the other' -> 'any other'"
        );
        engine.commit_pass(&p6, true);
        assert_eq!(engine.typed_text, "any other");

        // Subsequent transient wobble ("having other optimizations") must advance "optimizations"
        // onto "any other" without reverting "any" back to "having".
        let p7 = engine
            .plan_pass(68_096, "having other optimizations there")
            .expect("p7");
        engine.commit_pass(&p7, p7.delta.is_some());
        assert_eq!(engine.typed_text, "any other optimizations");

        let p8 = engine
            .plan_pass(70_485, "having other optimizations")
            .expect("p8");
        engine.commit_pass(&p8, p8.delta.is_some());
        assert_eq!(engine.typed_text, "any other optimizations");

        // Adversarial guards: a dropped opening word ("cat and the" -> "and the") OR dropped
        // interior word ("and the other" -> "and other") is a pure word drop, NOT a rewrite
        // contraction, and MUST NOT erase typed words.
        let dropped = compute_live_target_text("and the dog", "and the dogs", "cat and the", false);
        assert!(
            dropped.is_none(),
            "pure suffix drop must never erase opening word 'cat', got {dropped:?}"
        );
        let dropped_mid =
            compute_live_target_text("and other dog", "and other dogs", "and the other", false);
        assert!(
            dropped_mid.is_none(),
            "pure interior word drop must never erase middle word 'the', got {dropped_mid:?}"
        );
    }

    #[test]
    fn pause_polish_fixes_penultimate_word_when_final_word_matches_and_locks_against_streaming_revert() {
        // Repro from drop-20261225-000639 ("this should have said 'or performance'"):
        // small.en-q5_1 typed "... Is- was there any change in the precision of performance".
        // large-v3-turbo pause polish heard "... Was there any change in the precision or performance?"
        // (with an earlier locked diff before "correctly." AND matching final word "performance").
        // Previously the 1-word tail anchor on "performance" matched first and emitted only (0, "?"),
        // discarding "or performance?" and never running PenultimateTailReplace.
        let mut engine = LiveDictationEngine::new(true);
        engine.typed_text = "There seem to be some issues with dictation now and it seems like it doesn't capture things correctly. Is- was there any change in the precision of performance".to_string();
        engine.last_transcript = "There seem to be some issues with dictation now and it seems like it doesn't capture things correctly. Was there any change in the precision of performance?".to_string();
        engine.prev_transcript = engine.last_transcript.clone();

        let polish = engine
            .plan_pause_polish_diff(
                "There seem to be some issues with dictation now? And it seems like it doesn't capture things correctly? Was there any change in the precision or performance?",
            )
            .expect("pause polish must plan penultimate tail repair");
        assert_eq!(
            polish.delta,
            Some((14, "or performance?".to_string())),
            "must repair 'of performance' -> 'or performance?' despite matching final word 'performance'"
        );
        assert_eq!(polish.strategy, Some(DiffStrategy::PenultimateTailReplace));
        engine.commit_pause_polish(&polish, true);
        assert_eq!(
            engine.typed_text,
            "There seem to be some issues with dictation now and it seems like it doesn't capture things correctly. Is- was there any change in the precision or performance?"
        );

        // Even if '?' was already typed on the final word, pause polish must still repair "of" -> "or".
        let mut engine_with_q = LiveDictationEngine::new(true);
        engine_with_q.typed_text = "There seem to be some issues with dictation now and it seems like it doesn't capture things correctly. Is- was there any change in the precision of performance?".to_string();
        let polish_q = engine_with_q
            .plan_pause_polish_diff(
                "There seem to be some issues with dictation now? And it seems like it doesn't capture things correctly? Was there any change in the precision or performance?",
            )
            .expect("pause polish must also repair when terminal '?' is already typed");
        assert_eq!(polish_q.delta, Some((15, "or performance?".to_string())));

        // Subsequent weaker streaming passes (`small.en-q5_1` waking on room noise and hearing
        // "of performance?" twice) MUST NEVER revert large-v3-turbo's polished "or performance?".
        let p55 = engine
            .plan_pass(
                346_965,
                "There seem to be some issues with dictation now and it seems like it doesn't capture things correctly. Was there any change in the precision of performance?",
            )
            .expect("p55");
        assert!(p55.delta.is_none());
        engine.commit_pass(&p55, false);

        let p56 = engine
            .plan_pass(
                350_549,
                "There seem to be some issues with dictation now and it seems like it doesn't capture things correctly. Was there any change in the precision of performance?",
            )
            .expect("p56");
        assert!(
            p56.delta.is_none(),
            "streaming small.en-q5_1 must NEVER revert large-v3-turbo's pause-polished 'or performance?': {:?}",
            p56.delta
        );
        engine.commit_pass(&p56, false);
        assert!(engine.typed_text.ends_with("precision or performance?"));

        // If the user genuinely speaks more after pause polish, new suffix words still append
        // cleanly with 0 backspaces without clobbering "or performance?".
        let p57 = engine
            .plan_pass(
                354_000,
                "There seem to be some issues with dictation now and it seems like it doesn't capture things correctly. Was there any change in the precision of performance on macOS right",
            )
            .expect("p57");
        engine.commit_pass(&p57, p57.delta.is_some());
        let p58 = engine
            .plan_pass(
                357_000,
                "There seem to be some issues with dictation now and it seems like it doesn't capture things correctly. Was there any change in the precision of performance on macOS right now",
            )
            .expect("p58");
        assert_eq!(
            p58.delta,
            Some((0, " on macOS right".to_string())),
            "must append new suffix with 0 backspaces without reverting 'or performance?'"
        );
        engine.commit_pass(&p58, true);
        assert!(engine
            .typed_text
            .ends_with("precision or performance? on macOS right"));
    }

    #[test]
    fn unagreed_fast_model_oscillation_does_not_prematurely_rollover_and_final_polish_fixes_work_from_along() {
        // Repro from drop-20261225-224909-855-4822f022-a30 ("work from along" -> "works well."):
        // 1. Streaming small.en-q5_1 typed "Before my current use cases work from along" (43 chars)
        //    and then produced 2 unagreed oscillating passes while "Is there any way to..." began.
        //    Previously `transcript_far_ahead` incremented `stalled_new_word_passes` to 2 after
        //    300ms and fired a ContinuousWindow rollover at 3.7s, permanently locking
        //    "work from along" in `committed_window_prefix` and slicing its audio out of
        //    large-v3-turbo's final polish window.
        let mut engine = LiveDictationEngine::new(true);
        let mut pcm = vec![0.0005f32; 56_362]; // leading silence before onset
        pcm.extend(vec![0.10f32; 55_936]); // ~3.5s active speech -> total 112_298 samples (winStart ~53_162)
        assert!(engine.slice_window(&pcm[..91_477]).is_some());

        let passes = [
            (62_464, "before my"),
            (63_829, "Before my current"),
            (65_194, "Before my current"),
            (68_266, "before my current use."),
            (69_290, "before my current use case."),
            (70_656, "before my current use case."),
            (74_922, "before my current use cases."),
            (76_458, "before my current use cases were."),
            (86_698, "Before my current use cases work so long."),
            (88_917, "before my current use cases work from along."),
            (91_477, "before my current use cases work from along."),
        ];
        for (samples, raw) in passes {
            let plan = engine.plan_pass(samples, raw).expect("streaming pass");
            let ok = plan.delta.is_some();
            engine.commit_pass(&plan, ok);
        }
        assert_eq!(engine.typed_text, "Before my current use cases work from along");

        // Two unagreed oscillating passes when the next clause starts: MUST NOT trigger rollover.
        let p17 = engine
            .plan_pass(
                106_496,
                "For my current use case this works more well. Is there-",
            )
            .expect("p17");
        engine.commit_pass(&p17, p17.delta.is_some());
        let p18 = engine
            .plan_pass(
                109_568,
                "Before my current use case this works my mom Is there any-",
            )
            .expect("p18");
        engine.commit_pass(&p18, p18.delta.is_some());
        assert_eq!(engine.stalled_new_word_passes, 0);
        assert_eq!(engine.stalled_unagreed_passes, 2);

        // Next window slice at 112_298 samples (~3.7s into window) MUST NOT roll over!
        assert!(engine.slice_window(&pcm).is_some());
        assert!(
            engine.rollover_events.is_empty(),
            "2 unagreed oscillating passes must NOT trigger premature ContinuousWindow rollover: {:?}",
            engine.rollover_events
        );
        assert!(engine.committed_window_prefix.is_empty());

        // Final audio plan MUST still include the full utterance audio for large-v3-turbo!
        match engine.plan_final_audio(&pcm) {
            FinalAudioPlan::RunWhisper { prefix, pcm_slice } => {
                assert!(prefix.is_none());
                assert!(
                    pcm_slice.len() >= 55_000,
                    "large-v3-turbo must receive full unrolled utterance audio, got {} samples",
                    pcm_slice.len()
                );
            }
            other => panic!("expected RunWhisper on full unrolled utterance, got {other:?}"),
        }

        // 2a. Final primary-model polish while typed_text ends at "work from along" (even with a
        //     locked-prefix word-0 flip "Before" -> "For"): must cleanly fix "work from along"!
        let final_a = engine
            .plan_final_diff("For my current use case this works well. Is there any way to...")
            .expect("final diff while stalled at 'work from along'");
        let (bs_a, ins_a) = final_a.delta.expect("must emit tail repair delta");
        assert!(bs_a <= MAX_FINAL_BACKSPACES);
        assert_eq!(
            apply_tail_edit(&engine.typed_text, bs_a, &ins_a),
            "Before my current use case this works well. Is there any way to..."
        );

        // 2b. Final primary-model polish when "Is there any way to" was ALSO already typed:
        //     matching trailing suffix ["any", "way", "to"] MUST NOT mask "work from along" -> "works well."!
        engine.typed_text =
            "Before my current use cases work from along Is there any way to".to_string();
        let final_b = engine
            .plan_final_diff("For my current use case this works well. Is there any way to...")
            .expect("final diff when 'Is there any way to' is already typed");
        let (bs_b, ins_b) = final_b.delta.expect("must repair interior editable tail");
        assert!(bs_b <= MAX_FINAL_BACKSPACES);
        assert_eq!(
            apply_tail_edit(&engine.typed_text, bs_b, &ins_b),
            "Before my current use case this works well. Is there any way to..."
        );

        // 2c. 1-word contraction ("work from along" [3w] -> "works well." [2w]) despite word-0 flip:
        let final_c = engine
            .plan_final_diff("For my current use cases works well. Is there any way to...")
            .expect("final diff with 1-word contraction");
        let (bs_c, ins_c) = final_c.delta.expect("must allow 1-word contraction in final polish");
        assert!(bs_c <= MAX_FINAL_BACKSPACES);
        assert_eq!(
            apply_tail_edit(&engine.typed_text, bs_c, &ins_c),
            "Before my current use cases works well. Is there any way to..."
        );

        // 3. Safety invariant: when an earlier locked word flips ("The" -> "A") but NO words in
        //    the editable tail changed, final polish still appends with 0 backspaces.
        let benign = compute_safe_tail_diff_detailed(
            "The quick brown fox jumped over the lazy dog today",
            "A quick brown fox jumped over the lazy dog today tomorrow",
            MAX_FINAL_BACKSPACES,
        )
        .expect("benign tail append");
        assert_eq!(benign.backspaces, 0);
        assert_eq!(benign.insert, " tomorrow");
        assert_eq!(benign.strategy, DiffStrategy::LockedPrefixAnchorAppend);
    }

    #[test]
    fn single_word_in_clause_self_correction_fixes_pillow_to_pill_just_past_live_window() {
        // Repro from drop-20261225-225739-846-471ec40d-ba7 ("anchor pillow" -> "anchor pill"):
        // small.en-q5_1 typed "I think the anchor pillow is the only one that" (46 chars), then
        // corrected "pillow" -> "pill" on 4 consecutive passes. At 23 chars back (3 chars past
        // MAX_LIVE_BACKSPACES=20), every word before and all 5 words after "pillow" matched 1-for-1
        // with no sentence boundary in between — live streaming must fix "pillow" -> "pill" in place.
        let mut engine = LiveDictationEngine::new(true);
        let passes = [
            (7_060_309, "I think that."),
            (7_062_016, "I think they're in."),
            (7_063_381, "I think the anchor."),
            (7_067_306, "I think the anchor..."),
            (7_069_184, "I think the anchor pill."),
            (7_071_573, "I think the anchor pillow."),
            (7_074_133, "I think the anchor pillow is..."),
            (7_076_864, "I think the anchor pillow is the..."),
            (7_079_765, "I think the anchor pillow is the..."),
            (7_083_008, "I think the anchor pillow is the only one."),
            (7_085_909, "I think the anchor pillow is the only one that..."),
            (7_088_640, "I think the anchor pillow is the only one that has"),
        ];
        for (samples, raw) in passes {
            let plan = engine.plan_pass(samples, raw).expect("streaming pass");
            let ok = plan.delta.is_some();
            engine.commit_pass(&plan, ok);
        }
        assert_eq!(
            engine.typed_text,
            "I think the anchor pillow is the only one that"
        );

        // Next 2 passes agree on "pill" instead of "pillow" (23 backspaces <= 32 single-word allowance).
        let p13 = engine
            .plan_pass(
                7_091_541,
                "I think the anchor pill is the only one that is genuine.",
            )
            .expect("p13");
        engine.commit_pass(&p13, p13.delta.is_some());

        let p14 = engine
            .plan_pass(
                7_095_125,
                "I think the anchor pill is the only one that has generalized",
            )
            .expect("p14");
        assert_eq!(
            p14.delta,
            Some((23, " is the only one that".to_string())),
            "2-pass agreed single-word fix 'pillow' -> 'pill' must repair at 23 backspaces"
        );
        engine.commit_pass(&p14, true);
        assert_eq!(
            engine.typed_text,
            "I think the anchor pill is the only one that"
        );
        assert_eq!(engine.locked_anchor_fallbacks, 0);

        // Safety guards:
        // 1. Multi-word rewrite past MAX_LIVE_BACKSPACES (2 words changed) MUST still be blocked.
        let multi = compute_safe_tail_diff_detailed(
            "I think the red pillow is the only one that",
            "I think the blue pill is the only one that works",
            MAX_LIVE_BACKSPACES,
        )
        .expect("multi-word rewrite falls back to 0-bs anchor append");
        assert_eq!(multi.backspaces, 0);
        assert_eq!(multi.insert, " works");

        // 2. Single-word change across a completed sentence boundary MUST still stay locked.
        let cross_sentence = compute_safe_tail_diff_detailed(
            "Anchor pillow. Is the only one",
            "Anchor pill. Is the only one left",
            MAX_LIVE_BACKSPACES,
        )
        .expect("sentence boundary stays locked");
        assert_eq!(cross_sentence.backspaces, 0);
        assert_eq!(cross_sentence.insert, " left");
    }

    #[test]
    fn trim_trailing_silence_preserves_silero_detected_soft_trailing_speech() {
        // Reproduces drop-20261225-233045-948-454e1bd3-738:
        // Opening speech ("Dictation sometimes") at 0.0s..1.5s has normal energy, followed by
        // soft trailing speech ("cuts off") at 2.0s..3.0s below the energy tail threshold
        // (peak 0.008, rms 0.003), then 2.0s of dead silence (3.0s..5.0s).
        let total = 16_000 * 5;
        let mut pcm = vec![0.0f32; total];
        for (i, s) in pcm.iter_mut().enumerate() {
            let t = i as f32 / 16_000.0;
            if i < 24_000 {
                *s = (2.0 * std::f32::consts::PI * 350.0 * t).sin() * 0.06;
            } else if (32_000..48_000).contains(&i) {
                *s = (2.0 * std::f32::consts::PI * 350.0 * t).sin() * 0.008;
            }
        }

        // Mock Silero backend that detects any 32ms frame with peak >= 0.005 (soft speech).
        fn mock_soft_vad_bounds(
            slice: &[f32],
            min_rel: usize,
            _min_frames: usize,
        ) -> Option<Option<(usize, usize)>> {
            let mut first = None;
            let mut last = 0usize;
            for (idx, chunk) in slice.chunks(512).enumerate() {
                let start = idx * 512;
                let end = (start + chunk.len()).min(slice.len());
                if end <= min_rel {
                    continue;
                }
                let peak = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                if peak >= 0.005 {
                    if first.is_none() {
                        first = Some(start.max(min_rel));
                    }
                    last = end;
                }
            }
            Some(first.map(|f| (f, last)))
        }
        fn mock_available() -> bool {
            true
        }
        fn mock_has_speech(slice: &[f32], min_frames: usize) -> Option<bool> {
            mock_soft_vad_bounds(slice, 0, min_frames).map(|b| b.is_some())
        }

        // Without Silero, energy-only trimming slices off at ~1.5s + postroll (~31_200), losing
        // the soft trailing words at 2.0s..3.0s.
        let energy_only = LiveDictationEngine::new(true)
            .with_noise_gate(0.025)
            .with_silero_vad(false);
        let energy_trimmed = energy_only.trim_trailing_silence(&pcm);
        assert!(
            energy_trimmed.len() < 34_000,
            "energy-only baseline should trim after opening speech: len={}",
            energy_trimmed.len()
        );

        // With Silero active, trim_trailing_silence extends past the soft trailing words (48_000)
        // + 450ms post-roll (55_200), while still trimming the trailing dead silence (to 80_000).
        let silero_engine = LiveDictationEngine::new(true)
            .with_noise_gate(0.025)
            .with_silero_vad(true)
            .with_vad_backend(VadBackend {
                is_available: mock_available,
                speech_sample_bounds_from: mock_soft_vad_bounds,
                has_human_speech: mock_has_speech,
            });
        let silero_trimmed = silero_engine.trim_trailing_silence(&pcm);
        assert!(
            silero_trimmed.len() >= 48_000,
            "Silero-aware trim must preserve soft trailing speech up to 48_000: len={}",
            silero_trimmed.len()
        );
        assert!(
            silero_trimmed.len() < total - 16_000,
            "dead post-speech silence after Silero's end bound should still be trimmed: len={}",
            silero_trimmed.len()
        );
    }

    #[test]
    fn silero_first_wakes_on_ultra_soft_speech_incrementally_with_zero_idle_vad_calls() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static VAD_CALLS: AtomicUsize = AtomicUsize::new(0);
        static MAX_VAD_SLICE_SAMPLES: AtomicUsize = AtomicUsize::new(0);
        VAD_CALLS.store(0, Ordering::SeqCst);
        MAX_VAD_SLICE_SAMPLES.store(0, Ordering::SeqCst);

        fn mock_available() -> bool {
            true
        }
        fn mock_bounds(
            slice: &[f32],
            min_rel: usize,
            _min_frames: usize,
        ) -> Option<Option<(usize, usize)>> {
            VAD_CALLS.fetch_add(1, Ordering::SeqCst);
            MAX_VAD_SLICE_SAMPLES.fetch_max(slice.len(), Ordering::SeqCst);
            let mut first = None;
            let mut last = 0usize;
            for (idx, chunk) in slice.chunks(512).enumerate() {
                let start = idx * 512;
                let end = (start + chunk.len()).min(slice.len());
                if end <= min_rel {
                    continue;
                }
                let peak = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                if peak >= 0.004 {
                    if first.is_none() {
                        first = Some(start.max(min_rel));
                    }
                    last = end;
                }
            }
            Some(first.map(|f| (f, last)))
        }
        fn mock_has_speech(slice: &[f32], min_frames: usize) -> Option<bool> {
            mock_bounds(slice, 0, min_frames).map(|b| b.is_some())
        }

        let mut engine = LiveDictationEngine::new(true)
            .with_noise_gate(0.025)
            .with_silero_vad(true)
            .with_vad_backend(VadBackend {
                is_available: mock_available,
                speech_sample_bounds_from: mock_bounds,
                has_human_speech: mock_has_speech,
            });

        // 1. 3 seconds of quiet room dead silence (~0.0003 RMS) polled every 200ms:
        //    must NEVER wake and must invoke Silero 0 times!
        let mut pcm = Vec::new();
        for _ in 0..15 {
            for i in 0..3_200 {
                let t = (pcm.len() + i) as f32 / 16_000.0;
                pcm.push((2.0 * std::f32::consts::PI * 200.0 * t).sin() * 0.0004);
            }
            assert!(engine.slice_window(&pcm).is_none());
        }
        assert_eq!(
            VAD_CALLS.load(Ordering::SeqCst),
            0,
            "dead silence must short-circuit before calling Silero"
        );
        assert!(!engine.speech_onset_detected);

        // 2. Ultra-soft close-mic speech (peak 0.006, rms ~0.0042 — well below old 0.012 peak
        //    energy pre-trigger!) arrives in 200ms chunks: Silero-first must wake immediately!
        let mut woke = false;
        for _ in 0..5 {
            for i in 0..3_200 {
                let t = (pcm.len() + i) as f32 / 16_000.0;
                pcm.push((2.0 * std::f32::consts::PI * 350.0 * t).sin() * 0.006);
            }
            if engine.slice_window(&pcm).is_some() {
                woke = true;
                break;
            }
        }
        assert!(woke, "Silero-first must wake on ultra-soft speech without raw-energy blocking");
        assert!(engine.speech_onset_detected);

        // 3. Verify incremental O(delta) slice size: Silero never scanned the full multi-second
        //    recording (bounded to chunk delta + 256ms warmup + 64ms overlap <= 16_000 samples).
        let max_slice = MAX_VAD_SLICE_SAMPLES.load(Ordering::SeqCst);
        assert!(
            max_slice <= 16_000,
            "incremental Silero scan must stay O(delta), not full recording: max_slice={max_slice}"
        );
    }

    #[test]
    fn pause_polish_appended_submit_keyword_plans_clean_external_strip() {
        // Regression from drop-20261226-054710-295-cad15f4e-231:
        // Streaming `small.en-q5_1` typed `"Is this pretty robust? question"` and dropped the
        // trailing `"submit"` before it stabilized. During the idle pause, `large-v3-turbo-q8_0`
        // pause-polish appended `" Submit."`. Post-pass keyword strip must strip `" Submit."`
        // (8 backspaces) and submit `"Is this pretty robust? question"`.
        let mut engine = LiveDictationEngine::new(true);
        engine.typed_text = "Is this pretty robust? question".to_string();
        engine.last_transcript = "Is this pretty robust? Question?".to_string();
        engine.prev_transcript = engine.last_transcript.clone();

        let plan = engine
            .plan_pause_polish_diff("Is this pretty robust? Question? Submit.")
            .expect("pause-polish should produce a diff appending Submit.");
        assert_eq!(plan.delta, Some((0, " Submit.".to_string())));

        let hud = engine.commit_pause_polish(&plan, true);
        assert_eq!(engine.typed_text, "Is this pretty robust? question Submit.");
        assert_eq!(hud, "Is this pretty robust? question Submit.");

        let strip = crate::plan_external_keyword_strip(&engine.typed_text, "submit, send it");
        assert_eq!(
            strip,
            Some((
                8,
                String::new(),
                "Is this pretty robust? question".to_string()
            ))
        );
    }

    #[test]
    fn extended_idle_silence_rolls_window_forward_without_waking_whisper_and_resumes_cleanly() {
        let mut engine = LiveDictationEngine::new(false);
        engine.vad_threshold = 0.015;

        // 1. Speak for 1.5s, stabilize with 250ms+ post-speech silence.
        let mut pcm = Vec::new();
        for i in 0..(16_000 * 3 / 2) {
            let t = i as f32 / 16_000.0;
            pcm.push((2.0 * std::f32::consts::PI * 320.0 * t).sin() * 0.12);
        }
        pcm.extend(std::iter::repeat_n(0.0f32, 16_000 / 2)); // 0.5s trailing silence
        let win1 = engine
            .slice_window(&pcm)
            .expect("initial utterance must wake Whisper");
        assert!(!win1.is_empty());
        let plan1 = engine
            .plan_pass(pcm.len(), "Hello world.")
            .expect("pass 1");
        engine.commit_pass(&plan1, true);
        let plan2 = engine
            .plan_pass(pcm.len(), "Hello world.")
            .expect("pass 2");
        engine.commit_pass(&plan2, true);
        assert_eq!(engine.typed_text, "Hello world");
        assert!(engine.stable_same_passes >= 1);

        // 2. Simulate 40 seconds of idle silence at 100ms chunks using windowed `slice_window_from`.
        //    Whisper must stay completely asleep, `committed_window_prefix` must lock "Hello world",
        //    and `window_start_sample` must roll forward and stay bounded within <= 2s of total length.
        for _ in 0..400 {
            pcm.extend(std::iter::repeat_n(0.0f32, 1_600));
            let base = engine.window_start_sample;
            let res = engine.slice_window_from(base, &pcm[base..]);
            assert!(
                res.is_none(),
                "extended idle silence must never wake Whisper"
            );
        }
        assert_eq!(engine.committed_window_prefix, "Hello world");
        assert!(
            pcm.len().saturating_sub(engine.window_start_sample) <= 16_000 * 2,
            "idle window must stay bounded <= 2s, got {} samples",
            pcm.len().saturating_sub(engine.window_start_sample)
        );
        assert!(engine.window_start_sample > engine.last_speech_sample);

        // 3. Resume speaking after the long idle gap: Whisper must wake cleanly on the new phrase.
        let resume_start = pcm.len();
        for i in 0..16_000 {
            let t = i as f32 / 16_000.0;
            pcm.push((2.0 * std::f32::consts::PI * 360.0 * t).sin() * 0.12);
        }
        let base = engine.window_start_sample;
        let resumed = engine
            .slice_window_from(base, &pcm[base..])
            .expect("resumed speech after long idle silence must wake Whisper");
        assert!(
            resumed.len() <= 16_000 * 2,
            "resumed window should contain only the fresh phrase, got {} samples",
            resumed.len()
        );
        assert!(engine.window_start_sample >= resume_start.saturating_sub(6_400));
    }

    #[test]
    fn plan_final_audio_preserves_held_back_word_from_pause_boundary_rollover() {
        let mut engine = LiveDictationEngine::new(true);
        engine.typed_text = "check the new".to_string();
        engine.last_transcript = "check the new capture".to_string();
        engine.commit_prefix_and_roll_window(48_000, RolloverKind::PauseBoundary, 48_000);
        assert_eq!(engine.committed_window_prefix, "check the new capture");

        // User stops during silent post-rollover tail: must reuse `committed_window_prefix`
        // (preserving "capture") instead of returning shorter `typed_text`.
        let silent_tail = vec![0.0f32; 8_000];
        match engine.plan_final_audio_from(48_000, &silent_tail) {
            FinalAudioPlan::ReuseText(text) => {
                assert_eq!(text, "check the new capture");
            }
            other => panic!("expected ReuseText preserving held-back word, got {other:?}"),
        }
    }

    #[test]
    fn false_start_resume_click_does_not_advance_last_speech_sample() {
        let mut engine = LiveDictationEngine::new(true);
        // 1.5s speech + 3.125s silence (> PAUSE_ROLLOVER_SILENCE_SAMPLES = 48_000)
        // -> stabilized utterance ending around 1.5s
        let mut pcm: Vec<f32> = (0..24_000)
            .map(|i| (2.0 * std::f32::consts::PI * 300.0 * (i as f32 / 16_000.0)).sin() * 0.14)
            .collect();
        pcm.extend(std::iter::repeat_n(0.0f32, 50_000));
        let _ = engine.slice_window_from(0, &pcm);
        let plan1 = engine.plan_pass(pcm.len(), "Hello world").expect("pass 1");
        engine.commit_pass(&plan1, true);
        let plan2 = engine.plan_pass(pcm.len(), "Hello world").expect("pass 2");
        engine.commit_pass(&plan2, true);
        let speech_end_before = engine.last_speech_sample;

        // Inject a brief 60ms (3-frame = MIN_SUSTAINED_SPEECH_FRAMES) cough/click burst:
        // Step 2 sets `pending_resume_onset`, then after >250ms silence Step 3 rejects it
        // because total active frames (3) < MIN_WINDOW_SPEECH_FRAMES (4).
        pcm.extend(
            (0..960).map(|i| {
                (2.0 * std::f32::consts::PI * 400.0 * (i as f32 / 16_000.0)).sin() * 0.15
            }),
        );
        let _ = engine.slice_window_from(0, &pcm);
        assert!(
            engine.pending_resume_onset.is_some(),
            "post-pause burst should enter pending_resume_onset verification"
        );
        assert_eq!(
            engine.last_speech_sample, speech_end_before,
            "unverified resume candidate must not advance last_speech_sample"
        );
        pcm.extend(std::iter::repeat_n(0.0f32, 5_000));
        let res = engine.slice_window_from(0, &pcm);
        assert!(res.is_none());
        assert!(engine.pending_resume_onset.is_none());
        assert_eq!(
            engine.last_speech_sample, speech_end_before,
            "rejected false start must leave last_speech_sample unchanged"
        );
    }

    #[test]
    fn blank_audio_after_false_wake_sleeps_gpu_instead_of_spinning() {
        let mut engine = LiveDictationEngine::new(true);
        // 0.6s burst triggers onset, followed by 0.5s silence.
        let mut pcm: Vec<f32> = (0..9_600)
            .map(|i| (2.0 * std::f32::consts::PI * 300.0 * (i as f32 / 16_000.0)).sin() * 0.14)
            .collect();
        pcm.extend(std::iter::repeat_n(0.0f32, 8_000));
        assert!(engine.slice_window_from(0, &pcm).is_some());

        // Whisper returns [BLANK_AUDIO] once speech has settled into silence.
        assert!(engine.plan_pass(pcm.len(), "[BLANK_AUDIO]").is_none());
        assert!(engine.stable_same_passes >= 1);

        // Next silent poll must park Whisper asleep (None) instead of spinning for 23s.
        pcm.extend(std::iter::repeat_n(0.0f32, 4_000));
        assert!(
            engine.slice_window_from(0, &pcm).is_none(),
            "engine must sleep after settled [BLANK_AUDIO] pass"
        );
    }

    #[test]
    fn merge_windowed_step4_does_not_swallow_new_sentence_reusing_common_two_word_phrase() {
        let prefix = "I think we should refactor the audio pipeline carefully and then run tests.";
        let new_short = "I think it works.";
        assert_eq!(
            merge_windowed_live_transcript(prefix, new_short),
            format!("{prefix} {new_short}")
        );
        let new_long = "I think we can ship this change right now after checking clippy and running the entire desktop suite.";
        assert_eq!(
            merge_windowed_live_transcript(prefix, new_long),
            format!("{prefix} {new_long}")
        );
    }

    #[test]
    fn silero_prefloor_met_detects_short_soft_speech_after_long_silence() {
        let engine = LiveDictationEngine::new(true).with_noise_gate(0.025);
        // 1.5s digital silence + 120ms soft speech (peak 0.005, rms ~0.0035):
        // whole-slice RMS would be ~0.0009, or even lower after 3s silence (~0.0006 < 0.0008),
        // but per-20ms-frame scan must immediately detect the soft speech frame.
        let mut pcm = vec![0.0f32; 48_000];
        for i in 0..1_920 {
            let t = i as f32 / 16_000.0;
            pcm.push((2.0 * std::f32::consts::PI * 300.0 * t).sin() * 0.005);
        }
        assert!(engine.silero_prefloor_met(&pcm));
        assert!(!engine.silero_prefloor_met(&vec![0.0f32; 48_000]));
    }

    #[test]
    fn energy_only_pre_onset_slides_window_start_to_bound_buffer() {
        let mut engine = LiveDictationEngine::new(true).with_silero_vad(false);
        let silence = vec![0.0f32; 16_000 * 4]; // 4s silence
        assert!(engine.slice_window_from(0, &silence).is_none());
        assert!(
            engine.window_start_sample >= 16_000 * 3,
            "energy-only pre-onset silence must advance window_start_sample, got {}",
            engine.window_start_sample
        );
    }

    #[test]
    fn compound_contraction_does_not_drop_unrelated_trailing_word() {
        let target = compute_live_target_text(
            "I want to stay",
            "I want to stay",
            "I want to go home",
            true,
        );
        // "stay" neither starts with "go" nor ends with "home", so it must not contract & drop "home".
        assert!(
            target.as_deref() != Some("I want to stay"),
            "unrelated 1-word rewrite must not drop trailing word 'home', got {target:?}"
        );
        // Genuine compound ("air plane" -> "airplane") still contracts cleanly on pause commit.
        let compound = compute_live_target_text(
            "take the airplane",
            "take the airplane",
            "take the air plane",
            true,
        );
        assert_eq!(compound.as_deref(), Some("take the airplane"));
    }

    #[test]
    fn locked_prefix_chars_handles_sentence_boundaries_and_max_backspaces() {
        assert_eq!(locked_prefix_chars("Hello. World", 50), 6);
        assert_eq!(locked_prefix_chars("Hello. World", 3), 9);
        assert_eq!(locked_prefix_chars("Hello. ", 50), 0);
        assert_eq!(locked_prefix_chars("v1.2 test", 50), 0);
        assert_eq!(locked_prefix_chars("One? Two! Three", 50), 9);
        assert_eq!(locked_prefix_chars("One? Two! Three", 0), 15);
    }

    #[test]
    fn nan_pcm_and_nan_vad_threshold_do_not_poison_engine() {
        let engine = LiveDictationEngine::new(true).with_noise_gate(f32::NAN);
        assert!(engine.vad_threshold.is_finite());
        let pcm = [0.0, f32::NAN, 0.1, f32::INFINITY, -0.1];
        let (peak, rms) = pcm_peak_and_rms(&pcm);
        assert!(peak.is_finite() && (peak - 0.1).abs() < 1e-6);
        assert!(rms.is_finite() && rms > 0.0);
    }

    #[test]
    fn user_edit_prefix_lock_blocks_backspaces_but_continues_appending_new_speech() {
        let mut engine = LiveDictationEngine::new(true);
        let p1 = engine
            .plan_pass(
                16_000 * 3,
                "Are these changes that were added generalizable or",
            )
            .expect("initial pass");
        engine.commit_pass(&p1, true);
        let p2 = engine
            .plan_pass(
                16_000 * 4,
                "Are these changes that were added generalizable or",
            )
            .expect("confirmed pass");
        engine.commit_pass(&p2, true);
        assert_eq!(
            engine.typed_text,
            "Are these changes that were added generalizable or"
        );

        // User clicks or touches a key mid-sentence -> lock the pre-click prefix.
        engine.lock_typed_prefix_for_user_input();

        // Pure rewrite inside the locked prefix must not backspace.
        let rewrite = engine
            .plan_pass(
                16_000 * 5,
                "Are these changes that were added generalizable of",
            )
            .expect("rewrite pass");
        assert!(
            rewrite.delta.is_none(),
            "must not backspace across user-edit lock: {:?}",
            rewrite.delta
        );
        engine.commit_pass(&rewrite, false);

        // Continued speech (even with a comma inserted on the locked trailing word "or,")
        // must append cleanly with 0 backspaces instead of freezing.
        let cont1 = engine
            .plan_pass(
                16_000 * 6,
                "Are these changes that were added generalizable or, is this just gonna be too geared towards my speech?",
            )
            .expect("continuation pass 1");
        engine.commit_pass(&cont1, cont1.delta.is_some());
        let cont2 = engine
            .plan_pass(
                16_000 * 7,
                "Are these changes that were added generalizable or, is this just gonna be too geared towards my speech?",
            )
            .expect("continuation pass 2");
        let (bs, ins) = cont2
            .delta
            .clone()
            .expect("expected 0-backspace continuation append");
        assert_eq!(bs, 0, "must never backspace across user-edit lock");
        assert!(
            ins.contains("is this just gonna be too geared towards my speech"),
            "expected continued speech suffix, got {ins:?}"
        );
        engine.commit_pass(&cont2, true);
        assert!(engine
            .typed_text
            .ends_with("is this just gonna be too geared towards my speech"));

        // Pause polish must also refuse to backspace across `user_edit_lock_chars`.
        let polish = engine.plan_pause_polish_diff(
            "Are these changes that were added generalizable of is this just gonna be too geared towards my speech?",
        );
        assert!(
            polish.as_ref().and_then(|p| p.delta.as_ref()).map(|(b, _)| *b).unwrap_or(0) == 0,
            "pause polish must not backspace across user-edit lock: {polish:?}"
        );
    }

    #[test]
    fn sentence_boundary_fast_pause_rollover_rolls_completed_sentence_at_1_2s_but_holds_mid_sentence()
    {
        let speech_wave = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    (2.0 * std::f32::consts::PI * 360.0 * (i as f32 / 16_000.0)).sin() * 0.16
                })
                .collect()
        };

        // Case A: >= 8s active window ending with terminal punctuation '.' rolls cleanly on a 1.3s
        // pause once dual-model pause-polish has finished (so fast rollover never freezes raw
        // unpolished `small.en` text before `large-v3-turbo` runs).
        let mut completed = LiveDictationEngine::new(true);
        let mut pcm = speech_wave(16_000 * 9);
        assert!(completed.slice_window_from(0, &pcm).is_some());
        let p1 = completed
            .plan_pass(pcm.len(), "This is a completed first sentence.")
            .expect("pass 1");
        completed.commit_pass(&p1, true);
        let p2 = completed
            .plan_pass(pcm.len(), "This is a completed first sentence.")
            .expect("pass 2");
        completed.commit_pass(&p2, true);
        let polish = completed
            .plan_pause_polish_diff("This is a completed first sentence.")
            .expect("pause polish");
        completed.commit_pause_polish(&polish, true);
        assert!(completed.last_transcript.ends_with('.'));
        assert!(!completed.typed_text.trim().is_empty());

        // 1.3s pause (> 1.2s sentence-boundary threshold, < 3.0s default threshold), then resumed speech.
        pcm.extend(std::iter::repeat_n(0.0f32, 20_800));
        let _ = completed.slice_window_from(0, &pcm);
        let before_roll = completed.window_start_sample;
        pcm.extend(speech_wave(6_400));
        let _ = completed.slice_window_from(0, &pcm);
        pcm.extend(speech_wave(4_800));
        assert!(completed.slice_window_from(0, &pcm).is_some());
        assert!(
            completed.window_start_sample > before_roll,
            "completed sentence >= 8s must roll cleanly after 1.3s pause"
        );
        assert_eq!(
            completed.rollover_events.last().map(|r| r.kind),
            Some(RolloverKind::PauseBoundary)
        );

        // Case B: >= 8s active window WITHOUT terminal punctuation must NOT roll on a 1.3s thinking pause.
        let mut mid_sentence = LiveDictationEngine::new(true);
        let mut pcm_mid = speech_wave(16_000 * 9);
        assert!(mid_sentence.slice_window_from(0, &pcm_mid).is_some());
        let m1 = mid_sentence
            .plan_pass(pcm_mid.len(), "This is still mid sentence because")
            .expect("mid pass 1");
        mid_sentence.commit_pass(&m1, true);
        let m2 = mid_sentence
            .plan_pass(pcm_mid.len(), "This is still mid sentence because")
            .expect("mid pass 2");
        mid_sentence.commit_pass(&m2, true);

        pcm_mid.extend(std::iter::repeat_n(0.0f32, 20_800));
        let _ = mid_sentence.slice_window_from(0, &pcm_mid);
        let before_mid = mid_sentence.window_start_sample;
        pcm_mid.extend(speech_wave(11_200));
        assert!(mid_sentence.slice_window_from(0, &pcm_mid).is_some());
        assert_eq!(
            mid_sentence.window_start_sample, before_mid,
            "mid-sentence 1.3s thinking pause must stay inside one continuous window"
        );
    }

    #[test]
    fn continuous_window_rolls_at_16s_keeping_active_slice_fast() {
        let mut engine = LiveDictationEngine::new(false);
        let total = 16_000 * 17;
        let pcm: Vec<f32> = (0..total)
            .map(|i| (2.0 * std::f32::consts::PI * 340.0 * (i as f32 / 16_000.0)).sin() * 0.18)
            .collect();

        // 15.5s continuous speech stays unrolled.
        let win_before = engine
            .slice_window_from(0, &pcm[..16_000 * 15 + 8_000])
            .expect("active window at 15.5s");
        assert_eq!(engine.window_start_sample, 0);
        assert_eq!(win_before.len(), 16_000 * 15 + 8_000);
        engine.typed_text = "long continuous dictation".to_string();
        engine.last_transcribed_samples = 16_000 * 15 + 8_000;
        engine.last_typed_advance_samples = 16_000 * 15 + 8_000;

        // Crossing 16s triggers continuous rollover with 5s overlap.
        let win_after = engine
            .slice_window_from(0, &pcm[..16_000 * 16 + 1_600])
            .expect("rolled window after 16s");
        assert!(
            engine.window_start_sample > 0,
            "continuous speech >= 16s must roll window forward"
        );
        assert!(
            win_after.len() <= LIVE_WINDOW_OVERLAP_SAMPLES + 16_000 * 2,
            "post-rollover slice should stay compact, got {} samples",
            win_after.len()
        );
    }

    #[test]
    fn meets_silero_prefloor_skips_dead_silence_and_passes_soft_usb_mic_speech() {
        let engine = LiveDictationEngine::new(true);
        let dead_silence = vec![0.0003f32; 640];
        assert!(!engine.meets_silero_prefloor(&dead_silence));
        let soft_speech: Vec<f32> = (0..640)
            .map(|i| (2.0 * std::f32::consts::PI * 300.0 * (i as f32 / 16_000.0)).sin() * 0.004)
            .collect();
        assert!(engine.meets_silero_prefloor(&soft_speech));
    }

    #[test]
    fn fused_tail_silero_probe_and_active_slice_runs_silero_once_with_zero_full_window_rescans() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static BOUNDS_CALLS: AtomicUsize = AtomicUsize::new(0);
        static HAS_SPEECH_CALLS: AtomicUsize = AtomicUsize::new(0);
        BOUNDS_CALLS.store(0, Ordering::SeqCst);
        HAS_SPEECH_CALLS.store(0, Ordering::SeqCst);

        fn mock_available() -> bool {
            true
        }
        fn mock_speech_bounds(
            slice: &[f32],
            min_rel: usize,
            _min_frames: usize,
        ) -> Option<Option<(usize, usize)>> {
            BOUNDS_CALLS.fetch_add(1, Ordering::SeqCst);
            if slice.len().saturating_sub(min_rel) >= 1_024 {
                Some(Some((min_rel, slice.len())))
            } else {
                Some(None)
            }
        }
        fn mock_has_speech(_slice: &[f32], _min_frames: usize) -> Option<bool> {
            HAS_SPEECH_CALLS.fetch_add(1, Ordering::SeqCst);
            Some(true)
        }

        let mut engine = LiveDictationEngine::new(true)
            .with_silero_vad(true)
            .with_vad_backend(VadBackend {
                is_available: mock_available,
                speech_sample_bounds_from: mock_speech_bounds,
                has_human_speech: mock_has_speech,
            });

        // Soft USB-mic speech (~0.008 amplitude, below raw energy tail threshold so
        // `trim_trailing_silence` would previously re-run Silero without `known_silero_last_speech_rel`).
        let soft_wave = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (2.0 * std::f32::consts::PI * 300.0 * (i as f32 / 16_000.0)).sin() * 0.008)
                .collect()
        };

        // Initial 6s speech establishes onset and advances cursors.
        let mut pcm = soft_wave(16_000 * 6);
        assert!(engine.slice_window_bounds_from(0, &pcm).is_some());
        assert!(engine.speech_onset_detected);
        engine.last_transcribed_samples = pcm.len();

        // Reset counters before simulating the next active streaming tick (+300 ms new audio).
        BOUNDS_CALLS.store(0, Ordering::SeqCst);
        HAS_SPEECH_CALLS.store(0, Ordering::SeqCst);
        pcm.extend(soft_wave(4_800));
        let sample_count = pcm.len();

        // Mirror `detect_live_engine_recent_speech_async`: slice only the tiny tail needed for
        // `next_incremental_silero_target` + 256ms LSTM warmup, then call
        // `probe_recent_speech_tail_and_prime_cache`.
        let recent_target_len = 16_000 / 4; // 250ms
        let recent_target_abs = sample_count.saturating_sub(recent_target_len);
        let engine_target = engine.next_incremental_silero_target(0, sample_count);
        assert!(engine_target.is_some());
        let earliest_target = engine_target
            .filter(|&t| recent_target_abs.saturating_sub(t) <= 8_000)
            .map(|t| t.min(recent_target_abs))
            .unwrap_or(recent_target_abs);
        let sub_base = earliest_target.saturating_sub(4_096);
        let recent = engine.probe_recent_speech_tail_and_prime_cache(
            sub_base,
            &pcm[sub_base..],
            recent_target_len,
        );
        assert!(recent, "active speech tail must report recent speech");
        assert!(
            engine.cached_tail_silero.is_some(),
            "probe must prime single-tick tail cache for slice_window_from"
        );
        assert_eq!(BOUNDS_CALLS.load(Ordering::SeqCst), 1);

        // Now run `slice_window_bounds_from` on the full 6.3s window:
        // - Step 2 must hit `cached_tail_silero` (0 additional bounds calls)
        // - `trim_trailing_silence` must reuse `known_silero_last_speech_rel` (0 bounds calls)
        // - Final `has_speech(window)` must be skipped since speech is confirmed inside window (0 calls)
        let bounds = engine
            .slice_window_bounds_from(0, &pcm)
            .expect("active window should slice cleanly");
        assert_eq!(bounds, (0, sample_count));
        assert_eq!(
            BOUNDS_CALLS.load(Ordering::SeqCst),
            1,
            "entire streaming tick (recent_speech + slice_window) must invoke Silero tail scan at most ONCE"
        );
        assert_eq!(
            HAS_SPEECH_CALLS.load(Ordering::SeqCst),
            0,
            "active confirmed window must skip redundant full-window Silero has_human_speech rescan"
        );
        assert!(
            engine.cached_tail_silero.is_none(),
            "single-tick tail cache must be consumed by slice_window_from"
        );
    }

    #[test]
    fn post_rollover_silent_window_still_invokes_has_speech_and_rejects_silence() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static HAS_SPEECH_CALLS: AtomicUsize = AtomicUsize::new(0);
        HAS_SPEECH_CALLS.store(0, Ordering::SeqCst);

        fn mock_available() -> bool {
            true
        }
        fn mock_no_speech_bounds(
            _slice: &[f32],
            _min_rel: usize,
            _min_frames: usize,
        ) -> Option<Option<(usize, usize)>> {
            Some(None)
        }
        fn mock_no_speech(_slice: &[f32], _min_frames: usize) -> Option<bool> {
            HAS_SPEECH_CALLS.fetch_add(1, Ordering::SeqCst);
            Some(false)
        }

        let mut engine = LiveDictationEngine::new(true)
            .with_silero_vad(true)
            .with_vad_backend(VadBackend {
                is_available: mock_available,
                speech_sample_bounds_from: mock_no_speech_bounds,
                has_human_speech: mock_no_speech,
            });

        // Simulate post-rollover state where `window_start_sample` has already advanced past
        // `last_speech_sample`, and the remaining window contains loud room noise (above prefloor)
        // with no human speech.
        engine.speech_onset_detected = true;
        engine.last_speech_sample = 16_000;
        engine.window_start_sample = 32_000;
        engine.speech_scan_cursor = 48_000;
        let noise_pcm = vec![0.02f32; 48_000];

        assert!(
            engine.slice_window_bounds_from(0, &noise_pcm).is_none(),
            "post-rollover non-speech window must be rejected so Whisper never hallucinates"
        );
        assert_eq!(
            HAS_SPEECH_CALLS.load(Ordering::SeqCst),
            1,
            "when last_speech_sample is behind window_start_sample, full-window has_speech guard must still run"
        );
    }

    #[test]
    fn probe_recent_speech_tail_handles_silent_tail_straddle_and_reset_clears_cache() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static BOUNDS_CALLS: AtomicUsize = AtomicUsize::new(0);
        BOUNDS_CALLS.store(0, Ordering::SeqCst);

        fn mock_available() -> bool {
            true
        }
        // Speech ends 1 frame (512 samples) past `recent_target_abs` to exercise the straddle
        // fallback when `first < recent_target_abs < last < recent_target_abs + 1_024`.
        fn mock_straddle_bounds(
            slice: &[f32],
            min_rel: usize,
            _min_frames: usize,
        ) -> Option<Option<(usize, usize)>> {
            BOUNDS_CALLS.fetch_add(1, Ordering::SeqCst);
            // Speech occupies `[0..slice.len() - 3_584]` (so 512 samples inside a 4_096 tail).
            let speech_end = slice.len().saturating_sub(3_584);
            if speech_end.saturating_sub(min_rel) >= 1_024 {
                Some(Some((min_rel, speech_end)))
            } else {
                Some(None)
            }
        }
        fn mock_has_speech(_slice: &[f32], _min_frames: usize) -> Option<bool> {
            Some(true)
        }

        let mut engine = LiveDictationEngine::new(true)
            .with_silero_vad(true)
            .with_vad_backend(VadBackend {
                is_available: mock_available,
                speech_sample_bounds_from: mock_straddle_bounds,
                has_human_speech: mock_has_speech,
            });
        engine.speech_onset_detected = true;
        engine.speech_scan_cursor = 16_000;
        engine.last_speech_sample = 15_000;

        // `sample_count = 22_000`, `recent_target_len = 4_096` -> `recent_target_abs = 17_904`.
        // `engine_target` is ~14_336 (within 8_000 of `recent_target_abs`).
        // Speech ends at `22_000 - 3_584 = 18_416`, which is `recent_target_abs + 512` (1 frame
        // straddle): first fused scan returns `Some((14_336, 18_416))`, straddle check runs
        // fallback at `recent_target_abs = 17_904` which returns `None` (< 2 speech frames in tail).
        let pcm = vec![0.05f32; 22_000];
        let recent = engine.probe_recent_speech_tail_and_prime_cache(10_000, &pcm[10_000..], 4_096);
        assert!(
            !recent,
            "1-frame boundary straddle (< 2 frames inside recent tail) must return false"
        );
        assert_eq!(
            BOUNDS_CALLS.load(Ordering::SeqCst),
            2,
            "straddle edge case should run fused scan + exact tail fallback"
        );
        assert!(
            engine.cached_tail_silero.is_some(),
            "fused scan result remains cached for Step 2 even when tail fallback returned false"
        );

        // `reset_for_context_switch` and `skip_muted_audio` must both clear any cached tail scan.
        engine.reset_for_context_switch(22_000);
        assert!(engine.cached_tail_silero.is_none());

        engine.cached_tail_silero = Some(CachedTailSileroScan {
            sample_count: 22_000,
            target_start_abs: 17_904,
            bounds: None,
        });
        engine.skip_muted_audio(24_000);
        assert!(engine.cached_tail_silero.is_none());
    }

    #[test]
    fn pause_polish_repairs_multi_word_opening_mishearing_past_40_chars_in_uncompleted_clause() {
        // Repro from drop-20261227-070811-467-1eb6c866-2dd:
        // small.en-q5_1 misheard "Let's commit" as "That's gonna make" and typed a 44-char single
        // clause ("That's gonna make a lot of changes right now", 4 chars past MAX_FINAL_BACKSPACES).
        // large-v3-turbo pause_polish decoded "Let's commit a lot of our changes right now." — it
        // must replace the full uncompleted clause via ExactTail rather than anchoring on "a lot of"
        // and stranding "That's gonna make" in place.
        let mut engine = LiveDictationEngine::new(true);
        let passes = [
            (13_461, "Let's commit"),
            (16_704, "Let's come in a while."),
            (19_093, "Let's commit a large"),
            (22_507, "Let's commit a large angle."),
            (24_725, "Let's commit a lot of changes."),
            (28_139, "Let's commit all our changes right now."),
            (31_381, "That's gonna make a lot of changes right now."),
            (34_624, "That's gonna make a lot of changes right now."),
            (39_573, "That's gonna make a lot of changes right now."),
        ];
        for (samples, raw) in passes {
            if let Some(plan) = engine.plan_pass(samples, raw) {
                let ok = plan.delta.is_some();
                engine.commit_pass(&plan, ok);
            }
        }
        assert_eq!(
            engine.typed_text,
            "That's gonna make a lot of changes right now"
        );

        let polish = engine
            .plan_pause_polish_diff("Let's commit a lot of our changes right now.")
            .expect("pause polish plan");
        assert_eq!(polish.strategy, Some(DiffStrategy::ExactTail));
        let (bs, ins) = polish.delta.clone().expect("must emit full-clause repair");
        assert_eq!(bs, 44);
        assert_eq!(ins, "Let's commit a lot of our changes right now.");
        engine.commit_pause_polish(&polish, true);
        assert_eq!(
            engine.typed_text,
            "Let's commit a lot of our changes right now."
        );

        // Multi-sentence safety: completed prior sentence must stay untouched while the active
        // uncompleted second clause is cleanly repaired.
        let two_sent = compute_safe_tail_diff_detailed(
            "We fixed the bug. That's gonna make a lot of changes right now",
            "We fixed the bug. Let's commit a lot of our changes right now.",
            MAX_FINAL_BACKSPACES,
        )
        .expect("second clause repair");
        assert_eq!(two_sent.strategy, DiffStrategy::ExactTail);
        assert_eq!(two_sent.backspaces, 44);
        assert_eq!(
            apply_tail_edit(
                "We fixed the bug. That's gonna make a lot of changes right now",
                two_sent.backspaces,
                &two_sent.insert,
            ),
            "We fixed the bug. Let's commit a lot of our changes right now."
        );

        // Completed sentence boundary must NEVER be crossed even if the earlier sentence wobbled.
        let cross_sent = compute_safe_tail_diff_detailed(
            "We fixed the bugs. That's gonna make a lot of changes right now",
            "We fixed the bug. Let's commit a lot of our changes right now.",
            MAX_FINAL_BACKSPACES,
        );
        if let Some(ref d) = cross_sent {
            assert!(
                d.backspaces <= 44,
                "must never backspace across completed sentence boundary: {d:?}"
            );
        }

        // Competing speaker / unrelated hallucination must still be rejected.
        let unrelated = compute_safe_tail_diff_detailed(
            "That's gonna make a lot of changes right now",
            "Thank you for watching please subscribe to my channel",
            MAX_FINAL_BACKSPACES,
        );
        assert!(
            unrelated.is_none(),
            "unrelated hallucination must never overwrite active clause: {unrelated:?}"
        );

        // Live streaming (`MAX_LIVE_BACKSPACES`) must NOT use the 80-char final clause cap.
        let live = compute_safe_tail_diff_detailed(
            "That's gonna make a lot of changes right now",
            "Let's commit a lot of our changes right now",
            MAX_LIVE_BACKSPACES,
        );
        if let Some(ref d) = live {
            assert!(
                d.backspaces <= MAX_LIVE_BACKSPACES,
                "live streaming must remain bounded by MAX_LIVE_BACKSPACES: {d:?}"
            );
        }
    }

    #[test]
    fn plan_final_diff_respects_user_edit_lock_and_committed_prefix() {
        let mut engine = LiveDictationEngine::new(false);
        engine.typed_text = "User edited prefix and spoken tail".to_string();
        engine.user_edit_lock_chars = "User edited prefix".chars().count();

        // Final diff that attempts to backspace into the locked prefix must suppress the delta.
        let plan = engine
            .plan_final_diff("User rewrote prefix and spoken tail")
            .expect("plan should still return final_text");
        assert!(
            plan.delta.is_none(),
            "plan_final_diff must never backspace across user_edit_lock_chars: {:?}",
            plan.delta
        );

        // Tail-only refinement AFTER the lock boundary is still allowed.
        let tail_plan = engine
            .plan_final_diff("User edited prefix and spoken tail.")
            .expect("plan should succeed");
        assert_eq!(tail_plan.delta, Some((0, ".".to_string())));

        // Same invariant holds for rolled-over committed_window_prefix.
        let mut rolled = LiveDictationEngine::new(false);
        rolled.committed_window_prefix = "First rolled sentence.".to_string();
        rolled.typed_text = "First rolled sentence. Second bit".to_string();
        let rolled_plan = rolled
            .plan_final_diff("First changed sentence. Second bit")
            .expect("plan should still return final_text");
        assert!(
            rolled_plan.delta.is_none(),
            "plan_final_diff must never backspace across committed_window_prefix: {:?}",
            rolled_plan.delta
        );
    }

    #[test]
    fn in_tail_rewrite_contraction_fixes_work_for_you_to_worktree_add_even_after_confirmed_lock() {
        let mut engine = LiveDictationEngine::new(true);
        // Passes 1-4 confirm "What does this work for you?" and set confirmed_sentence_lock_chars.
        for i in 1..=4usize {
            let plan = engine
                .plan_pass(i * 4_000, "What does this work for you?")
                .expect("pass should plan");
            engine.commit_pass(&plan, true);
        }
        assert_eq!(engine.typed_text, "What does this work for you");
        assert!(
            engine.confirmed_sentence_lock_chars > 0,
            "confirmed sentence lock should be armed after 3+ identical passes"
        );

        // Whisper re-decodes the compound + final word ("worktree add?") across 2 agreeing passes.
        let p5 = engine
            .plan_pass(20_000, "What does this worktree add?")
            .expect("pass 5 should plan");
        engine.commit_pass(&p5, true);
        let p6 = engine
            .plan_pass(24_000, "What does this worktree add?")
            .expect("pass 6 should plan");
        assert_eq!(
            p6.delta,
            Some((8, "tree add".to_string())),
            "2-pass agreed compound stem rewrite must fix 'work for you' -> 'worktree add' cleanly"
        );
        engine.commit_pass(&p6, true);
        assert_eq!(engine.typed_text, "What does this worktree add");
        assert_eq!(engine.stalled_new_word_passes, 0);
        assert!(engine.rollover_events.is_empty());

        // Negative guard 1: pure subsequence trailing word drop must still be rejected.
        assert_eq!(
            compute_live_target_text(
                "What does this work",
                "What does this work",
                "What does this work for",
                true,
            ),
            None
        );

        // Negative guard 2: shrinking tail that drops a trailing word must still be rejected.
        assert_eq!(
            compute_live_target_text(
                "What does this worktree",
                "What does this worktree",
                "What does this work for you",
                true,
            ),
            None
        );

        // Negative guard 3: rewrite crossing a completed sentence boundary must still be rejected.
        assert_eq!(
            compute_live_target_text(
                "Hello earth. What does this worktree add?",
                "Hello earth. What does this worktree add?",
                "Hello world. What does this work for you",
                true,
            ),
            None
        );
    }

    #[test]
    fn pause_polish_streaming_anchor_appends_continued_speech_without_stall_or_word_drop() {
        // Case A: exact pre-polish tail match ("I just ran in" polished to "I just read it.",
        // then user continues "Did I do anything?").
        let mut engine = LiveDictationEngine::new(true);
        for i in 1..=2usize {
            let p = engine
                .plan_pass(i * 4_000, "I just ran in.")
                .expect("pass");
            engine.commit_pass(&p, true);
        }
        assert_eq!(engine.typed_text, "I just ran in");

        let polish = engine
            .plan_pause_polish_diff("I just read it.")
            .expect("pause polish should plan");
        engine.commit_pause_polish(&polish, true);
        assert_eq!(engine.typed_text, "I just read it.");
        assert_eq!(
            engine.pause_polish_streaming_anchor,
            vec!["i", "just", "ran", "in"]
        );

        // Continued streaming where small.en still hears "I just ran in" before the next sentence.
        let c1 = engine
            .plan_pass(16_000, "I just ran in. Did I do anything?")
            .expect("c1");
        engine.commit_pass(&c1, true);
        let c2 = engine
            .plan_pass(20_000, "I just ran in. Did I do anything?")
            .expect("c2");
        assert_eq!(
            c2.strategy,
            Some(DiffStrategy::LockedPrefixAnchorAppend),
            "should shadow-anchor on small.en's pre-polish words with 0 backspaces"
        );
        assert_eq!(c2.delta, Some((0, " Did I do anything".to_string())));
        engine.commit_pass(&c2, true);
        assert_eq!(engine.typed_text, "I just read it. Did I do anything");
        assert_eq!(engine.stalled_new_word_passes, 0);

        // Next streaming pass chains cleanly via normal anchor append without re-triggering.
        let c3 = engine
            .plan_pass(24_000, "I just ran in. Did I do anything wrong today?")
            .expect("c3");
        engine.commit_pass(&c3, true);
        let c4 = engine
            .plan_pass(28_000, "I just ran in. Did I do anything wrong today?")
            .expect("c4");
        engine.commit_pass(&c4, true);
        assert_eq!(
            engine.typed_text,
            "I just read it. Did I do anything wrong today"
        );

        // Case B: penultimate 2-word shadow anchor when small.en also wobbles its own final
        // pre-polish word ("about the quen" -> pause polish "about the coin..." -> "about the
        // Kwen... 2.5. I think it's 1.5 B parameters").
        let mut engine_b = LiveDictationEngine::new(true);
        for i in 1..=2usize {
            let p = engine_b
                .plan_pass(i * 4_000, "I'm talking about the quen.")
                .expect("pass");
            engine_b.commit_pass(&p, true);
        }
        let polish_b = engine_b
            .plan_pause_polish_diff("I'm talking about the coin...")
            .expect("pause polish b");
        engine_b.commit_pause_polish(&polish_b, true);
        assert_eq!(engine_b.typed_text, "I'm talking about the coin...");

        let b1 = engine_b
            .plan_pass(
                16_000,
                "I'm talking about the Kwen... 2.5. I think it's 1.5 B parameters.",
            )
            .expect("b1");
        engine_b.commit_pass(&b1, true);
        let b2 = engine_b
            .plan_pass(
                20_000,
                "I'm talking about the Kwen... 2.5. I think it's 1.5 B parameters.",
            )
            .expect("b2");
        assert_eq!(b2.strategy, Some(DiffStrategy::LockedPrefixAnchorAppend));
        assert_eq!(
            b2.delta,
            Some((0, " 2.5. I think it's 1.5 B parameters".to_string())),
            "continued clause starting with '2.5.' must append immediately without dropping '2.5'"
        );
        engine_b.commit_pass(&b2, true);
        assert_eq!(
            engine_b.typed_text,
            "I'm talking about the coin... 2.5. I think it's 1.5 B parameters"
        );
        assert_eq!(engine_b.stalled_new_word_passes, 0);

        // Case C (negative guard): if pause_polish expanded a missing trailing word ("I just ran"
        // -> "I just read it.") and small.en merely catches up to "I just ran it." with no new
        // speech, shadow anchor must NOT duplicate "it".
        let mut engine_c = LiveDictationEngine::new(true);
        for i in 1..=2usize {
            let p = engine_c
                .plan_pass(i * 4_000, "I just ran.")
                .expect("pass");
            engine_c.commit_pass(&p, true);
        }
        let polish_c = engine_c
            .plan_pause_polish_diff("I just read it.")
            .expect("pause polish c");
        engine_c.commit_pause_polish(&polish_c, true);
        assert_eq!(engine_c.typed_text, "I just read it.");
        for i in 3..=4usize {
            let p = engine_c
                .plan_pass(i * 4_000, "I just ran it.")
                .expect("catchup");
            assert_eq!(
                p.delta, None,
                "catchup to same pause-polished word must not duplicate 'it'"
            );
            engine_c.commit_pass(&p, true);
        }
        assert_eq!(engine_c.typed_text, "I just read it.");
    }

    #[test]
    fn single_word_in_clause_repair_fixes_late_self_correction_live_and_final() {
        // Live streaming: "HN" -> "agent" at 35 chars back with 5 matching trailing words
        // ("workflow then let's use whatever") and no completed sentence boundary crossed.
        let live = compute_safe_tail_diff_detailed(
            "Okay, let's use the HN workflow then let's use whatever",
            "Okay, let's use the agent workflow then. Let's use whatever is already",
            MAX_LIVE_BACKSPACES,
        )
        .expect("live single-word repair should plan");
        assert_eq!(live.strategy, DiffStrategy::ExactTail);
        assert_eq!(
            apply_tail_edit(
                "Okay, let's use the HN workflow then let's use whatever",
                live.backspaces,
                &live.insert,
            ),
            "Okay, let's use the agent workflow then. Let's use whatever is already"
        );

        // Final / pause-polish pass: single-word repair at 54 chars back inside an uncompleted
        // clause matches the 80-char in-clause budget (still never crossing a completed sentence).
        let final_diff = compute_safe_tail_diff_detailed(
            "Okay, let's use the HN workflow then let's use whatever is already in main",
            "Okay, let's use the agent workflow then. Let's use whatever is already in main.",
            MAX_FINAL_BACKSPACES,
        )
        .expect("final single-word repair should plan");
        assert_eq!(final_diff.strategy, DiffStrategy::ExactTail);
        assert_eq!(
            apply_tail_edit(
                "Okay, let's use the HN workflow then let's use whatever is already in main",
                final_diff.backspaces,
                &final_diff.insert,
            ),
            "Okay, let's use the agent workflow then. Let's use whatever is already in main."
        );
    }

    #[test]
    fn dual_model_pause_polish_repairs_long_unrolled_sentence_and_defers_short_sentence_rollover() {
        let mut engine = LiveDictationEngine::new(true);
        let speech_10s = vec![0.05f32; 16_000 * 10];
        assert!(engine.slice_window(&speech_10s).is_some());
        let streamed = "Those are auto next feature also work on different IDs and agent workloads, like Antigravity and Glod and End?";
        for i in 1..=2usize {
            let p = engine
                .plan_pass(16_000 * 10 + i * 2_000, streamed)
                .expect("streaming pass");
            engine.commit_pass(&p, true);
        }
        assert!(engine.typed_text.starts_with("Those are auto next"));

        // Before `large-v3-turbo` pause-polish has run, a 1.3s pause + resume must NOT trigger
        // `SENTENCE_PAUSE_ROLLOVER_SILENCE_SAMPLES` (1.2s) and freeze raw `small.en` mistakes.
        let mut pcm_short_pause = speech_10s.clone();
        pcm_short_pause.extend(vec![0.0f32; 20_800]); // 1.3s pause (> 1.2s, < 2.0s)
        pcm_short_pause.extend(vec![0.05f32; 8_000]); // 0.5s resumed speech
        assert!(engine.slice_window(&pcm_short_pause).is_some());
        assert!(
            engine.rollover_events.is_empty(),
            "dual-model unpolished sentence must not roll over at 1.2s before pause-polish runs"
        );

        // When `large-v3-turbo` pause-polish runs on the 110-char sentence, it repairs both
        // the opening ("Those are" -> "Does our") and tail ("Glod and End?" -> "Claude and...").
        let polished = "Does our auto-next feature also work on different IDs and agent workloads, like Antigravity and Claude and ChatGPT?";
        let polish_plan = engine
            .plan_pause_polish_diff(polished)
            .expect("pause-polish should plan long single-sentence repair");
        assert!(
            polish_plan.delta.is_some(),
            "110-char single-clause polish must not be blocked by backspace cap"
        );
        engine.commit_pause_polish(&polish_plan, true);
        assert_eq!(engine.typed_text, polished);
    }

    #[test]
    fn tail_anchor_rejects_backward_rewind_into_earlier_repeated_bigram_clause() {
        // Real live Parakeet trace scenario: user repeats a conversational bigram ("you know"),
        // then the next pass drops the trailing filler while revising an earlier contraction
        // ("wanna" -> "want to") beyond the live backspace budget. `find_tail_anchor` MUST NOT
        // rewind 16 words to the earlier "You know" and re-type the entire intermediate clause.
        let already = "I want you to work overnight and optimize these two things and see how those work over time. You know, try it with different test cases and stuff like that. I wanna actually nail down you know";
        let desired_dropped = "I want you to work overnight and optimize these two things and see how those work over time. You know, try it with different test cases and stuff like that. I want to actually nail down";

        let diff_dropped = compute_safe_tail_diff_detailed(already, desired_dropped, MAX_LIVE_BACKSPACES);
        if let Some(d) = diff_dropped {
            let result = apply_tail_edit(already, d.backspaces, &d.insert);
            assert_eq!(
                result.matches("different test cases").count(),
                1,
                "must never duplicate earlier clause when trailing repeated bigram drops: {result}"
            );
        }

        // Next pass adds new words after the dropped trailing bigram: penultimate tail replace
        // should cleanly swap "you know" -> "how much memory we use" with zero duplication.
        let desired_continued = "I want you to work overnight and optimize these two things and see how those work over time. You know, try it with different test cases and stuff like that. I want to actually nail down how much memory we use.";
        let diff_cont = compute_safe_tail_diff_detailed(already, desired_continued, MAX_LIVE_BACKSPACES)
            .expect("should advance cleanly once new words arrive");
        let after = apply_tail_edit(already, diff_cont.backspaces, &diff_cont.insert);
        assert_eq!(
            after.matches("different test cases").count(),
            1,
            "must never re-insert intermediate clause: {after}"
        );
        assert!(
            after.ends_with("nail down how much memory we use."),
            "expected clean tail replacement after 'nail down', got: {after}"
        );

        // Neighboring repeated-bigram case ("and then") with locked earlier edit:
        // - Live mode with 1 new word ("cleanly.") must NEVER rewind and duplicate the earlier clause.
        let already_neighbor = "First we compile the crate and then we run the benchmark suite and then";
        let desired_neighbor_short =
            "First we compile the workspace crate and then we run the benchmark suite cleanly.";
        if let Some(d) = compute_safe_tail_diff_detailed(
            already_neighbor,
            desired_neighbor_short,
            MAX_LIVE_BACKSPACES,
        ) {
            let after_short = apply_tail_edit(already_neighbor, d.backspaces, &d.insert);
            assert_eq!(after_short.matches("benchmark suite").count(), 1);
        }
        // - Final mode (or live mode once >= 2 new words arrive) cleanly replaces "and then" with
        //   zero duplication.
        let desired_neighbor_cont = "First we compile the workspace crate and then we run the benchmark suite cleanly right now.";
        let diff_neighbor = compute_safe_tail_diff_detailed(
            already_neighbor,
            desired_neighbor_cont,
            MAX_LIVE_BACKSPACES,
        )
        .expect("should replace trailing repeated bigram cleanly once new words arrive");
        let after_neighbor =
            apply_tail_edit(already_neighbor, diff_neighbor.backspaces, &diff_neighbor.insert);
        assert_eq!(
            after_neighbor.matches("benchmark suite").count(),
            1,
            "neighbor repeated bigram must not duplicate clause: {after_neighbor}"
        );
        assert!(
            after_neighbor.ends_with("benchmark suite cleanly right now."),
            "expected clean tail replacement, got: {after_neighbor}"
        );
    }

    #[test]
    fn tail_anchor_preserves_legitimate_backward_shift_when_earlier_fillers_shrink() {
        // Negative guard: when earlier filler words are removed (shrinking `desired` by 3 words),
        // the true tail anchor shifts backward (`end < target_end`), and the proposed append has
        // genuinely NEW words (zero overlap with the skipped region). Anchor append MUST still fire.
        let already = "So um like I uh really want to check the latency benchmark";
        let desired = "So I really want to check the latency benchmark right now.";
        let diff = compute_safe_tail_diff_detailed(already, desired, MAX_LIVE_BACKSPACES)
            .expect("legitimate backward anchor after filler removal must still append");
        assert_eq!(diff.backspaces, 0);
        assert_eq!(diff.strategy, DiffStrategy::LockedPrefixAnchorAppend);
        assert_eq!(
            apply_tail_edit(already, diff.backspaces, &diff.insert),
            "So um like I uh really want to check the latency benchmark right now."
        );
    }

    #[test]
    fn confirmed_sentence_lock_never_echo_appends_rewritten_clause() {
        // Real streaming repro (Parakeet TDT single-model mode):
        // After 3 identical passes confirm "What do you think?" and arm confirmed_sentence_lock_chars,
        // a pass that rewrites the front of that locked clause while holding back or mutating the
        // final word ("Um what do you what do you think?" -> desired "...Um what do you what do you",
        // or "Actually what do you thinking about?") MUST NOT blindly 0-backspace-append the rewritten
        // clause right after "What do you think".
        let mut engine = LiveDictationEngine::new(false);
        let p0 = engine
            .plan_pass(
                16_000,
                "The submission hasn't really been slow, so I'm thinking we should actually remove that. What do you think?",
            )
            .expect("p0");
        engine.commit_pass(&p0, true);
        for i in 2..=4usize {
            let p = engine
                .plan_pass(
                    i * 16_000,
                    "The submission hasn't really been slow, so I'm thinking we should actually remove that. What do you think?",
                )
                .expect("confirm pass");
            engine.commit_pass(&p, true);
        }
        assert!(engine.typed_text.ends_with("remove that. What do you think"));
        assert!(engine.confirmed_sentence_lock_chars > 0);

        // 1. Oscillating pass inserting leading filler + repeated phrase while holding back "think?":
        let osc = engine
            .plan_pass(
                5 * 16_000,
                "The submission hasn't really been slow, so I'm thinking we should actually remove that. Um what do you what do you think?",
            )
            .expect("osc pass");
        assert_eq!(
            osc.delta, None,
            "confirmed-sentence lock must reject echo rewrite instead of appending 'Um what do you what do you': {:?}",
            osc.delta
        );
        engine.commit_pass(&osc, false);

        // 2. Neighboring case: non-filler leading rewrite + mutated final word ("think" -> "thinking"):
        let rewrite = engine
            .plan_pass(
                6 * 16_000,
                "The submission hasn't really been slow, so I'm thinking we should actually remove that. Wait what do you thinking about this?",
            )
            .expect("rewrite pass");
        assert_eq!(
            rewrite.delta, None,
            "confirmed-sentence lock must reject echo rewrite when final word mutates: {:?}",
            rewrite.delta
        );

        // 3. Negative guard: genuinely new sentence replacing a dropped short confirmed sentence
        //    ("Good point." -> "That makes total sense right now.") must STILL append cleanly with 0 backspaces.
        let mut guard_engine = LiveDictationEngine::new(false);
        for i in 1..=4usize {
            let p = guard_engine
                .plan_pass(i * 16_000, "Good point.")
                .expect("guard confirm");
            guard_engine.commit_pass(&p, true);
        }
        assert_eq!(guard_engine.typed_text, "Good point");
        assert!(guard_engine.confirmed_sentence_lock_chars > 0);
        let next = guard_engine
            .plan_pass(5 * 16_000, "That makes total sense right now.")
            .expect("new sentence");
        assert_eq!(next.strategy, Some(DiffStrategy::LockedPrefixAnchorAppend));
        assert_eq!(next.delta, Some((0, " That makes total sense right".to_string())));
    }

    #[test]
    fn partial_phrase_restart_contracts_cleanly_when_disfluency_collapses() {
        // Positive case 1: 3-word phrase restart where 2 words got typed before the 3rd word
        // arrived and `collapse_spoken_disfluencies` collapsed `"What do you what do you think?"`
        // into `"What do you think?"`.
        let desired = compute_live_target_text(
            "What do you think?",
            "What do you think?",
            "What do you what do",
            true,
        );
        assert_eq!(desired.as_deref(), Some("What do you think"));
        let diff = compute_safe_tail_diff_detailed(
            "What do you what do",
            desired.as_deref().unwrap(),
            MAX_LIVE_BACKSPACES,
        )
        .expect("should repair partially typed restart");
        assert_eq!(
            apply_tail_edit("What do you what do", diff.backspaces, &diff.insert),
            "What do you think"
        );

        // Positive case 2: 2-word phrase restart (`"Yeah, check the check"` -> `"Yeah, check the"`).
        let desired2 = compute_live_target_text(
            "Yeah, check the",
            "Yeah, check the",
            "Yeah, check the check",
            true,
        );
        assert_eq!(desired2.as_deref(), Some("Yeah, check the"));

        // Negative guard 1: single-pass oscillation (`allow_pause_commit = false`) must NOT contract.
        assert_eq!(
            compute_live_target_text(
                "What do you think?",
                "What do you think?",
                "What do you what do",
                false,
            ),
            None
        );

        // Negative guard 2: deliberate single-word repetition (`"Hello hello hello"` -> `"Hello hello"`)
        // must NOT be contracted.
        assert_eq!(
            compute_live_target_text("Hello hello", "Hello hello", "Hello hello hello", true),
            None
        );

        // Negative guard 3: non-restart trailing word drop (`"What does this work for"` -> `"What does this work"`)
        // must stay rejected.
        assert_eq!(
            compute_live_target_text(
                "What does this work",
                "What does this work",
                "What does this work for",
                true,
            ),
            None
        );
    }

    #[test]
    fn tail_anchor_prefers_longest_matching_suffix_over_closer_repeated_earlier_phrase() {
        // When an earlier locked section grows by 2 words (`"I'm I'm"` + `"Um"`), the earlier copy
        // of a repeated 3-word tail (`"what do you"`) can sit closer to `already_words.len()` than
        // the true end (`"what do you what do you"`). Preferring the longest contiguous matching
        // suffix aligns at the true end and appends only `" think"` instead of a 3rd `"what do you"`.
        let already = "The submission hasn't really been slow, so I'm thinking we should actually remove that. What do you what do you";
        let desired = "The submission hasn't really been slow, so I'm I'm thinking we should actually remove that. Um what do you what do you think";
        let diff = compute_safe_tail_diff_detailed(already, desired, MAX_LIVE_BACKSPACES)
            .expect("should anchor at the true end");
        assert_eq!(diff.backspaces, 0);
        assert_eq!(diff.strategy, DiffStrategy::LockedPrefixAnchorAppend);
        assert_eq!(diff.insert, " think");
    }

    #[test]
    fn provisional_terminal_punct_strips_on_lowercase_continuation_and_stays_on_new_sentence() {
        // After provisional `?` is flushed when Smart Turn arms a countdown, if the user resumes
        // speaking the SAME sentence in lowercase, `exact_tail` strips the stale `?` cleanly
        // (1 backspace + continuation) instead of leaving `"add? right now"`.
        let already = "Any other changes I need to add?";
        let same_sentence = compute_live_target_text(
            "Any other changes I need to add right now?",
            "Any other changes I need to add right now?",
            already,
            true,
        )
        .expect("should produce continuation target");
        assert_eq!(same_sentence, "Any other changes I need to add right now");
        let diff = compute_safe_tail_diff_detailed(already, &same_sentence, MAX_LIVE_BACKSPACES)
            .expect("should diff cleanly");
        assert_eq!(diff.backspaces, 1);
        assert_eq!(diff.insert, " right now");

        // If the user starts a NEW capitalized sentence, the `?` stays intact with 0 backspaces.
        let new_sentence = compute_live_target_text(
            "Any other changes I need to add? Also check tests.",
            "Any other changes I need to add? Also check tests.",
            already,
            true,
        )
        .expect("should produce new-sentence target");
        assert_eq!(
            new_sentence,
            "Any other changes I need to add? Also check tests"
        );
        let diff2 = compute_safe_tail_diff_detailed(already, &new_sentence, MAX_LIVE_BACKSPACES)
            .expect("should append new sentence cleanly");
        assert_eq!(diff2.backspaces, 0);
        assert_eq!(diff2.insert, " Also check tests");
    }

    #[test]
    fn pause_rollover_restores_held_back_terminal_punct_before_new_sentence_only() {
        // 1. Completed sentence whose trailing `.` / `?` was held back during streaming, followed
        //    by a PauseBoundary rollover and a new capitalized sentence: must restore `.` / `?`
        //    with 0 backspaces instead of concatenating `"work Things still work."`.
        for (first_raw, first_typed, punct, second_raw, expected_final) in [
            (
                "Run a smoke test to make sure things don't work.",
                "Run a smoke test to make sure things don't work",
                '.',
                "Things still work.",
                "Run a smoke test to make sure things don't work. Things still work.",
            ),
            (
                "Is that right?",
                "Is that right",
                '?',
                "Let's double check.",
                "Is that right? Let's double check.",
            ),
        ] {
            let mut engine = LiveDictationEngine::new(false);
            let p1 = engine.plan_pass(32_000, first_raw).expect("pass 1");
            engine.commit_pass(&p1, true);
            let p2 = engine.plan_pass(36_000, first_raw).expect("pass 2");
            engine.commit_pass(&p2, true);
            assert_eq!(engine.typed_text, first_typed);

            engine.commit_prefix_and_roll_window(80_000, RolloverKind::PauseBoundary, 80_000);
            assert_eq!(engine.pending_pause_terminal_punct, Some(punct));

            // Next capitalized sentence arrives after pause rollover.
            let p3 = engine.plan_pass(96_000, second_raw).expect("pass 3");
            assert_eq!(p3.merged_transcript, expected_final);
            if let Some((bs, _)) = p3.delta {
                assert_eq!(bs, 0, "restoring held-back terminal punct must use 0 backspaces");
            }
            engine.commit_pass(&p3, true);
            let p4 = engine.plan_pass(100_000, second_raw).expect("pass 4");
            engine.commit_pass(&p4, true);

            let final_plan = engine
                .plan_final_diff(&p4.merged_transcript)
                .expect("final plan");
            assert_eq!(final_plan.final_text, expected_final);
            let (bs, ins) = final_plan.delta.expect("final punct delta");
            assert_eq!(bs, 0);
            assert_eq!(ins, ".");
            assert_eq!(
                apply_tail_edit(&engine.typed_text, bs, &ins),
                expected_final
            );
        }

        // 2. Negative guard: if the user resumes in lowercase after a pause rollover, NEVER insert
        //    a bogus period before the lowercase continuation.
        let mut engine = LiveDictationEngine::new(false);
        let p1 = engine
            .plan_pass(32_000, "I think we should.")
            .expect("pass 1");
        engine.commit_pass(&p1, true);
        let p2 = engine
            .plan_pass(36_000, "I think we should.")
            .expect("pass 2");
        engine.commit_pass(&p2, true);
        engine.commit_prefix_and_roll_window(80_000, RolloverKind::PauseBoundary, 80_000);
        let p3 = engine
            .plan_pass(96_000, "update the branch soon.")
            .expect("pass 3");
        assert_eq!(
            p3.merged_transcript,
            "I think we should update the branch soon."
        );

        // 3. Silent post-rollover stop: `plan_final_audio_from` restores held-back terminal punct.
        let mut silent_engine = LiveDictationEngine::new(false);
        let s1 = silent_engine
            .plan_pass(32_000, "Hello world.")
            .expect("pass 1");
        silent_engine.commit_pass(&s1, true);
        let s2 = silent_engine
            .plan_pass(36_000, "Hello world.")
            .expect("pass 2");
        silent_engine.commit_pass(&s2, true);
        silent_engine.commit_prefix_and_roll_window(80_000, RolloverKind::PauseBoundary, 80_000);
        match silent_engine.plan_final_audio_from(80_000, &vec![0.0f32; 8_000]) {
            FinalAudioPlan::ReuseText(text) => assert_eq!(text, "Hello world."),
            other => panic!("expected ReuseText with restored period, got {other:?}"),
        }
    }

    #[test]
    fn active_silero_scans_supply_warm_lstm_context_while_pre_onset_stays_fast() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static LAST_MIN_REL: AtomicUsize = AtomicUsize::new(0);
        LAST_MIN_REL.store(0, Ordering::SeqCst);

        fn mock_available() -> bool {
            true
        }
        // Simulates Silero v6.2.0 LSTM cold-start behavior on sustained vowels / quiet mics:
        // - Before onset (when slice starts from silence), small warmup works fine.
        // - Once inside an active long utterance (`slice.len() > 8_000`), requires >= 32_768
        //   samples (~2s) of leading warmup context (`min_rel >= 32_768`) to detect soft speech;
        //   256ms cold-start (`min_rel == 4_096`) collapses and returns `None`.
        fn mock_cold_start_sensitive_bounds(
            slice: &[f32],
            min_rel: usize,
            _min_frames: usize,
        ) -> Option<Option<(usize, usize)>> {
            LAST_MIN_REL.store(min_rel, Ordering::SeqCst);
            let tail = &slice[min_rel.min(slice.len())..];
            let (pk, rms) = pcm_peak_and_rms(tail);
            if pk < 0.008 || rms < 0.003 {
                return Some(None);
            }
            // Loud crisp onset (>= 0.05) passes even cold-started; soft sustained speech (0.015)
            // requires warm LSTM context (>= 32_768 samples before `min_rel`).
            if pk < 0.03 && min_rel < 32_768 {
                return Some(None);
            }
            Some(Some((min_rel, slice.len())))
        }
        fn mock_has_speech(slice: &[f32], _min_frames: usize) -> Option<bool> {
            let (pk, _) = pcm_peak_and_rms(slice);
            Some(pk >= 0.008)
        }

        let mut engine = LiveDictationEngine::new(false)
            .with_silero_vad(true)
            .with_vad_backend(VadBackend {
                is_available: mock_available,
                speech_sample_bounds_from: mock_cold_start_sensitive_bounds,
                has_human_speech: mock_has_speech,
            });
        assert_eq!(engine.silero_warmup_samples(), SILERO_PRE_ONSET_WARMUP_SAMPLES);

        let sine = |n: usize, amp: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (2.0 * std::f32::consts::PI * 260.0 * (i as f32 / 16_000.0)).sin() * amp)
                .collect()
        };

        // 1. Pre-onset scan uses fast 256ms warmup context.
        let mut pcm = vec![0.0002f32; 16_000]; // 1s silence
        pcm.extend(vec![0.004f32; 3_200]); // quiet non-speech noise (passes prefloor, rejected by VAD)
        assert!(engine.slice_window(&pcm).is_none());
        assert!(
            LAST_MIN_REL.load(Ordering::SeqCst) <= SILERO_PRE_ONSET_WARMUP_SAMPLES,
            "pre-onset Silero scan must keep fast 256ms warmup context"
        );

        // 2. Establish 9s of active speech with a completed sentence.
        pcm.extend(sine(16_000 * 9, 0.06));
        assert!(engine.slice_window(&pcm).is_some());
        assert!(engine.speech_onset_detected);
        assert_eq!(engine.silero_warmup_samples(), SILERO_ACTIVE_WARMUP_SAMPLES);
        let p1 = engine
            .plan_pass(pcm.len(), "This is a completed sentence.")
            .expect("pass 1");
        engine.commit_pass(&p1, true);
        let p2 = engine
            .plan_pass(pcm.len(), "This is a completed sentence.")
            .expect("pass 2");
        engine.commit_pass(&p2, true);

        // 3. Sustained soft vowel continuation (1.0s at 0.015 amp) polled in 80ms steps:
        //    warm 4.096s LSTM context must keep `last_speech_sample` advancing so it never
        //    freezes early and triggers a false PauseBoundary rollover after a short 0.8s pause.
        for _ in 0..12 {
            pcm.extend(sine(1_280, 0.015));
            let _ = engine.slice_window(&pcm);
        }
        assert!(
            LAST_MIN_REL.load(Ordering::SeqCst) >= 32_768,
            "active-utterance Silero scan must supply warm LSTM context, got {}",
            LAST_MIN_REL.load(Ordering::SeqCst)
        );
        let speech_end = pcm.len();
        assert!(
            engine.last_speech_sample + 2_000 >= speech_end,
            "last_speech_sample must track through soft sustained speech (got {}, expected ~{})",
            engine.last_speech_sample,
            speech_end
        );

        // 4. Short 0.75s pause (< 1.2s SENTENCE_PAUSE_ROLLOVER_SILENCE_SAMPLES), then resume:
        //    must NOT trigger a false PauseBoundary rollover!
        pcm.extend(vec![0.0002f32; 12_000]);
        let _ = engine.slice_window(&pcm);
        pcm.extend(sine(6_400, 0.06));
        assert!(engine.slice_window(&pcm).is_some());
        assert!(
            engine.rollover_events.is_empty(),
            "short 0.75s pause after soft sustained speech must NOT false-rollover: {:?}",
            engine.rollover_events
        );
    }

    #[test]
    fn pause_boundary_rollover_aligns_window_start_to_silence_valley_before_soft_opening_syllable()
    {
        fn mock_available() -> bool {
            true
        }
        // Only triggers on louder frames (peak >= 0.025) — misses a soft 0.012 opening syllable
        // ("um") right before a louder word ("yeah"), mimicking real Silero onset lag.
        fn mock_loud_only_bounds(
            slice: &[f32],
            min_rel: usize,
            _min_frames: usize,
        ) -> Option<Option<(usize, usize)>> {
            let mut first: Option<usize> = None;
            let mut last = 0usize;
            let mut pos = min_rel;
            while pos + 512 <= slice.len() {
                let (pk, _) = pcm_peak_and_rms(&slice[pos..pos + 512]);
                if pk >= 0.025 {
                    if first.is_none() {
                        first = Some(pos);
                    }
                    last = pos + 512;
                }
                pos += 512;
            }
            Some(first.map(|f| (f, last)))
        }
        fn mock_has_speech(slice: &[f32], _min_frames: usize) -> Option<bool> {
            let (pk, _) = pcm_peak_and_rms(slice);
            Some(pk >= 0.025)
        }

        let sine = |n: usize, amp: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (2.0 * std::f32::consts::PI * 300.0 * (i as f32 / 16_000.0)).sin() * amp)
                .collect()
        };

        // 1. Genuine 1.5s pause after a 9s completed sentence, then soft opening syllable (240ms
        //    at amp=0.012) followed immediately by loud resumed speech (350ms at amp=0.05).
        let mut engine = LiveDictationEngine::new(false)
            .with_silero_vad(true)
            .with_vad_backend(VadBackend {
                is_available: mock_available,
                speech_sample_bounds_from: mock_loud_only_bounds,
                has_human_speech: mock_has_speech,
            });
        let mut pcm = sine(16_000 * 9, 0.05);
        assert!(engine.slice_window(&pcm).is_some());
        let p1 = engine
            .plan_pass(pcm.len(), "First completed sentence.")
            .expect("p1");
        engine.commit_pass(&p1, true);
        let p2 = engine
            .plan_pass(pcm.len(), "First completed sentence.")
            .expect("p2");
        engine.commit_pass(&p2, true);
        let prev_speech_end = engine.last_speech_sample;

        // 1.5s of clean silence.
        pcm.extend(vec![0.0002f32; 24_000]);
        let _ = engine.slice_window(&pcm);

        // Soft opening syllable ("um": 240ms = 3_840 samples at peak=0.012, rms=0.0085), then
        // loud resumed speech ("yeah": 350ms = 5_600 samples at peak=0.05).
        let soft_start = pcm.len();
        pcm.extend(sine(3_840, 0.012));
        let loud_start = pcm.len();
        pcm.extend(sine(1_600, 0.05));
        let _ = engine.slice_window(&pcm); // arms pending_resume_onset at ~loud_start
        pcm.extend(sine(4_800, 0.05));
        assert!(
            engine.slice_window(&pcm).is_some(),
            "sustained resumed speech must complete pause-boundary rollover"
        );
        assert_eq!(engine.rollover_events.len(), 1);
        assert_eq!(engine.rollover_events[0].kind, RolloverKind::PauseBoundary);
        assert!(
            engine.window_start_sample <= soft_start,
            "new window_start_sample ({}) must back up into silence BEFORE soft opening syllable ({}), not slice at loud_start ({})",
            engine.window_start_sample,
            soft_start,
            loud_start
        );
        assert!(
            engine.window_start_sample >= prev_speech_end + 3_200,
            "walkback must never cross back into the prior utterance ({} < {})",
            engine.window_start_sample,
            prev_speech_end + 3_200
        );

        // 2. Negative guard: crisp resumed speech out of dead silence stays tightly anchored at
        //    `loud_start - LEADING_SILENCE_PREROLL_SAMPLES` (no unnecessary silence bloat).
        let mut crisp_engine = LiveDictationEngine::new(false)
            .with_silero_vad(true)
            .with_vad_backend(VadBackend {
                is_available: mock_available,
                speech_sample_bounds_from: mock_loud_only_bounds,
                has_human_speech: mock_has_speech,
            });
        let mut crisp_pcm = sine(16_000 * 9, 0.05);
        assert!(crisp_engine.slice_window(&crisp_pcm).is_some());
        let cp1 = crisp_engine
            .plan_pass(crisp_pcm.len(), "First completed sentence.")
            .expect("cp1");
        crisp_engine.commit_pass(&cp1, true);
        let cp2 = crisp_engine
            .plan_pass(crisp_pcm.len(), "First completed sentence.")
            .expect("cp2");
        crisp_engine.commit_pass(&cp2, true);
        crisp_pcm.extend(vec![0.0002f32; 24_000]);
        let _ = crisp_engine.slice_window(&crisp_pcm);
        let crisp_resume = crisp_pcm.len();
        crisp_pcm.extend(sine(1_600, 0.05));
        let _ = crisp_engine.slice_window(&crisp_pcm);
        crisp_pcm.extend(sine(4_800, 0.05));
        assert!(crisp_engine.slice_window(&crisp_pcm).is_some());
        let expected_crisp_start = crisp_resume.saturating_sub(LEADING_SILENCE_PREROLL_SAMPLES);
        assert!(
            crisp_engine.window_start_sample.abs_diff(expected_crisp_start) <= 512,
            "crisp onset should preserve ~200ms pre-roll (got {}, expected ~{})",
            crisp_engine.window_start_sample,
            expected_crisp_start
        );
    }

    #[test]
    fn stabilize_prefix_words_preserves_equivalent_digit_and_spelled_numbers() {
        // Equivalent cardinal and ordinal surface forms must not trigger live backspaces.
        let d1 = compute_safe_tail_diff_detailed(
            "Select tier 2 and continue",
            "Select tier two and continue with the setup",
            MAX_LIVE_BACKSPACES,
        )
        .expect("append without rewriting '2' -> 'two'");
        assert_eq!(d1.backspaces, 0);
        assert_eq!(d1.insert, " with the setup");

        let d2 = compute_safe_tail_diff_detailed(
            "The first step takes five seconds",
            "The 1st step takes 5 seconds total",
            MAX_LIVE_BACKSPACES,
        )
        .expect("append without rewriting ordinals/cardinals");
        assert_eq!(d2.backspaces, 0);
        assert_eq!(d2.insert, " total");

        // Negative guard: genuinely different numbers MUST still diff normally.
        let d3 = compute_safe_tail_diff_detailed(
            "Select tier 2 now",
            "Select tier 3 now",
            MAX_LIVE_BACKSPACES,
        )
        .expect("different number must still update");
        assert!(d3.backspaces > 0);
        assert_eq!(
            apply_tail_edit("Select tier 2 now", d3.backspaces, &d3.insert),
            "Select tier 3 now"
        );
    }

    #[test]
    fn single_model_requires_two_pass_agreement_for_rewrites_while_keeping_pass_one_appends() {
        let mut engine = LiveDictationEngine::new(false);

        // Pass 1 (3+ words) commits immediately with 0-pass latency.
        let p1 = engine
            .plan_pass(16_000, "I noticed the audio is available")
            .expect("p1");
        assert_eq!(
            p1.delta,
            Some((0, "I noticed the audio is".to_string())),
            "Pass 1 forward append must stay instant"
        );
        engine.commit_pass(&p1, true);

        // Pass 2: 1-pass flicker ("noticed" -> "notice") while continuing forward ("available now").
        // Must NOT fire ~20 backspaces on an unconfirmed 1-pass flicker; still appends forward with 0 bs!
        let p2 = engine
            .plan_pass(24_000, "I notice the audio is available now")
            .expect("p2");
        assert_eq!(
            p2.delta,
            Some((0, " available".to_string())),
            "1-pass flicker must not backspace; should anchor-append with 0 backspaces"
        );
        engine.commit_pass(&p2, true);
        assert_eq!(engine.typed_text, "I noticed the audio is available");

        // Pass 3: model reverts back to "noticed" and keeps speaking -> still 0 backspaces!
        let p3 = engine
            .plan_pass(32_000, "I noticed the audio is available now for everyone")
            .expect("p3");
        assert_eq!(p3.delta, Some((0, " now for".to_string())));
        engine.commit_pass(&p3, true);
        assert_eq!(engine.typed_text, "I noticed the audio is available now for");
    }

    #[test]
    fn live_rewrite_lock_prevents_oscillating_deep_rewrites_while_allowing_one_repair() {
        let mut engine = LiveDictationEngine::new(false);

        let p1 = engine
            .plan_pass(16_000, "Local model should be off by default")
            .expect("p1");
        engine.commit_pass(&p1, true);
        assert_eq!(engine.typed_text, "Local model should be off by");

        // 2 consecutive passes agree on repairing "model" -> "mode" (deep rewrite, bs >= 8).
        let p2 = engine
            .plan_pass(24_000, "Local mode should be off by default for")
            .expect("p2");
        engine.commit_pass(&p2, p2.delta.is_some());
        let p3 = engine
            .plan_pass(32_000, "Local mode should be off by default for teams")
            .expect("p3");
        assert!(
            p3.delta.as_ref().is_some_and(|(bs, _)| *bs >= LIVE_REWRITE_LOCK_MIN_BACKSPACES),
            "first 2-pass-agreed deep repair should apply once: {:?}",
            p3.delta
        );
        engine.commit_pass(&p3, true);
        assert_eq!(engine.typed_text, "Local mode should be off by default for");
        assert!(engine.live_rewrite_lock_chars > 0);

        // Now ASR oscillates back to "model" for 2 consecutive passes while continuing forward.
        // The oscillation lock must refuse to backspace over "mode" again and instead append with 0 bs.
        let p4 = engine
            .plan_pass(40_000, "Local model should be off by default for teams today")
            .expect("p4");
        engine.commit_pass(&p4, p4.delta.is_some());
        let p5 = engine
            .plan_pass(48_000, "Local model should be off by default for teams today please")
            .expect("p5");
        assert_eq!(
            p5.delta.as_ref().map(|(bs, _)| *bs).unwrap_or(0),
            0,
            "oscillating back over a previously deep-rewritten word must fire 0 backspaces: {:?}",
            p5.delta
        );
        engine.commit_pass(&p5, p5.delta.is_some());
        assert!(engine.typed_text.starts_with("Local mode should be off by default for"));
        assert!(engine.typed_text.contains("teams"));

        // Negative guard: short cursor-local tail edits (backspaces < 8) must NOT arm the deep lock.
        let mut tail_engine = LiveDictationEngine::new(false);
        let t1 = tail_engine.plan_pass(16_000, "Testing one two").expect("t1");
        tail_engine.commit_pass(&t1, true);
        let t2 = tail_engine.plan_pass(20_000, "Testing one too fast").expect("t2");
        tail_engine.commit_pass(&t2, t2.delta.is_some());
        let t3 = tail_engine.plan_pass(24_000, "Testing one too fast now").expect("t3");
        tail_engine.commit_pass(&t3, t3.delta.is_some());
        assert_eq!(tail_engine.live_rewrite_lock_chars, 0);
    }

    #[test]
    fn confirmed_sentence_lock_allows_two_pass_phonetic_boundary_resplit_without_stalling() {
        // Real single-model Parakeet TDT failure class:
        // 3 rapid passes (~90ms each) provisionally end with "." and arm confirmed_sentence_lock_chars
        // on a mis-segmented tail ("on the NCI." / "on the API."). On the very next 2 passes, ASR
        // re-segments the exact same spoken sound ("only in CI." / "only in API.").
        // Because the word-aligned replaced span and replacement share both leading ("on") and
        // trailing ("nci"/"ci" or "api") stems within MAX_LIVE_BACKSPACES, the 2-pass-agreed
        // repair MUST apply cleanly and subsequent spoken words MUST append with 0 stalls.
        for (wrong, fixed, continuation) in [
            (
                "We can add a warning on the NCI.",
                "We can add a warning only in CI.",
                "We can add a warning only in CI and audit the rules.",
            ),
            (
                "We can add a check on the API.",
                "We can add a check only in API.",
                "We can add a check only in API and log the result.",
            ),
        ] {
            let mut engine = LiveDictationEngine::new(false);
            for i in 1..=3usize {
                let p = engine.plan_pass(i * 4_000, wrong).expect("confirm pass");
                engine.commit_pass(&p, p.delta.is_some());
            }
            assert!(
                engine.confirmed_sentence_lock_chars > 0,
                "expected confirmed_sentence_lock_chars armed for `{wrong}`"
            );

            // Pass 4: first sighting of the corrected segmentation (single-model backspaces wait
            // for 2-pass agreement).
            let p4 = engine.plan_pass(16_000, fixed).expect("p4");
            engine.commit_pass(&p4, p4.delta.is_some());

            // Pass 5: 2nd agreeing pass MUST repair the mis-segmented tail in-place!
            let p5 = engine.plan_pass(20_000, fixed).expect("p5");
            assert!(
                p5.delta.is_some(),
                "2-pass-agreed boundary resplit `{wrong}` -> `{fixed}` must repair instead of stalling"
            );
            engine.commit_pass(&p5, true);
            assert_eq!(
                engine.typed_text,
                fixed.trim_end_matches('.'),
                "expected repaired tail for `{fixed}`"
            );

            // Pass 6: continuing speech appends smoothly with 0 backspaces and 0 stalled passes.
            let p6 = engine.plan_pass(24_000, continuation).expect("p6");
            engine.commit_pass(&p6, p6.delta.is_some());
            assert_eq!(engine.stalled_new_word_passes, 0);
            assert!(
                engine.typed_text.contains("and"),
                "continuation words should stream smoothly after repair, got `{}`",
                engine.typed_text
            );
        }

        // Negative guard: an unrelated sentence replacement after confirmed lock ("As well." ->
        // "It just missed.") shares neither leading nor trailing stem and MUST NOT backspace.
        let mut guard = LiveDictationEngine::new(false);
        for i in 1..=3usize {
            let p = guard.plan_pass(i * 4_000, "As well.").expect("guard confirm");
            guard.commit_pass(&p, p.delta.is_some());
        }
        assert_eq!(guard.typed_text, "As well");
        let g4 = guard.plan_pass(16_000, "It just missed that.").expect("g4");
        guard.commit_pass(&g4, g4.delta.is_some());
        let g5 = guard.plan_pass(20_000, "It just missed that.").expect("g5");
        assert_eq!(
            g5.delta.as_ref().map(|(bs, _)| *bs).unwrap_or(0),
            0,
            "unrelated sentence change must never backspace over confirmed sentence: {:?}",
            g5.delta
        );
    }
}
