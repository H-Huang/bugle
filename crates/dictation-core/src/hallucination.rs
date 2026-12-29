//! Pure-Rust Whisper hallucination, repetition-loop, outro, prompt-echo, and unified STT noise
//! filters.
//!
//! Zero external dependencies — shared by live dictation, Whisper inference (`perception`),
//! desktop text helpers (`desktop-core`), and call recording (`call-core`).

use std::collections::HashSet;

use crate::engine::pcm_peak_and_rms;

/// Selects the exact noise/hallucination rejection policy for a given STT surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SttNoiseProfile {
    /// Raw Whisper segment blank/repetition filter (`is_hallucinated_blank`):
    /// drops empty/symbol-only text, repetition loops, and exact bracketed blank markers,
    /// while preserving short real replies like `"ok"` or `"you"`.
    WhisperBlank,
    /// Live dictation / PTT noise gate (`is_ptt_noise`):
    /// drops empty/symbol-only text, blank markers, and short bracketed stage directions (`< 28` chars).
    LiveDictation,
    /// General desktop STT gate (`desktop_core::text_helpers::is_stt_noise`):
    /// drops `< 3`-byte noise, blank markers, short bracketed stage directions, and standalone
    /// `"thank you."` / `"thanks for watching."` / `"you"`.
    DesktopGeneral,
    /// Call / Record Mode caption & segment gate (`is_record_stt_noise`):
    /// drops `< 2` alnum chars, music-note lines, short `[...]`/`(...)` stage directions (`< 32` chars),
    /// and known silence/filler hallucinations (`"thank you"`, `"subscribe"`, `"hmm"`, `"uh"`, etc.).
    CallRecord,
}

fn is_exact_blank_marker(lower: &str) -> bool {
    matches!(
        lower,
        "[blank_audio]"
            | "(blank audio)"
            | "[silence]"
            | "(silence)"
            | "[inaudible]"
            | "(inaudible)"
            | "[no speech]"
            | "(no speech)"
            | "[music]"
            | "(music)"
            | "[applause]"
    )
}

/// Unified STT noise/blank classifier parameterized by [`SttNoiseProfile`].
pub fn is_stt_noise_with_profile(text: &str, profile: SttNoiseProfile) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }

    match profile {
        SttNoiseProfile::WhisperBlank => {
            if !trimmed.chars().any(|c| c.is_alphanumeric())
                || is_repetition_hallucination(trimmed)
            {
                return true;
            }
            let lower = trimmed.to_ascii_lowercase();
            matches!(
                lower.as_str(),
                "[blank_audio]"
                    | "(blank audio)"
                    | "[silence]"
                    | "(silence)"
                    | "[inaudible]"
                    | "(inaudible)"
                    | "[no speech]"
                    | "(no speech)"
                    | "[music]"
                    | "(music)"
            )
        }
        SttNoiseProfile::LiveDictation => {
            if !trimmed.chars().any(|c| c.is_alphanumeric()) {
                return true;
            }
            let lower = trimmed.to_lowercase();
            is_exact_blank_marker(&lower)
                || (trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.len() < 28)
        }
        SttNoiseProfile::DesktopGeneral => {
            if trimmed.len() < 3 || !trimmed.chars().any(|c| c.is_alphanumeric()) {
                return true;
            }
            let lower = trimmed.to_lowercase();
            is_exact_blank_marker(&lower)
                || matches!(lower.as_str(), "thank you." | "thanks for watching." | "you")
                || (trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.len() < 28)
        }
        SttNoiseProfile::CallRecord => {
            let alnum_count = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
            if alnum_count < 2 {
                return true;
            }
            if trimmed.chars().any(|c| matches!(c, '♪' | '♫' | '🎵' | '🎶')) && alnum_count < 8 {
                return true;
            }
            if ((trimmed.starts_with('[') && trimmed.ends_with(']'))
                || (trimmed.starts_with('(') && trimmed.ends_with(')')))
                && trimmed.len() < 32
            {
                return true;
            }
            let lower = trimmed
                .trim_matches(|c: char| !c.is_alphanumeric() && !c.is_whitespace())
                .to_lowercase();
            matches!(
                lower.as_str(),
                "blank_audio"
                    | "blank audio"
                    | "silence"
                    | "music"
                    | "applause"
                    | "laughter"
                    | "thank you"
                    | "thanks for watching"
                    | "thank you for watching"
                    | "subscribe"
                    | "you"
                    | "hmm"
                    | "hm"
                    | "uh"
                    | "um"
                    | "mm"
            )
        }
    }
}

pub fn is_gibberish_syllable_token(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    // 1. Runaway single-letter hallucination loop (e.g. "Brrrrrrrrrrrr...", "Shhhhhhh...",
    //    "Mmmmmm..."). Only alphabetic characters so numeric literals like "1000000" or
    //    punctuation/ASCII dividers ("------", "______") are never dropped.
    let mut prev_alpha: Option<char> = None;
    let mut alpha_run = 0usize;
    for ch in lower.chars() {
        if ch.is_alphabetic() {
            if prev_alpha == Some(ch) {
                alpha_run += 1;
                if alpha_run >= 6 {
                    return true;
                }
            } else {
                prev_alpha = Some(ch);
                alpha_run = 1;
            }
        } else {
            prev_alpha = None;
            alpha_run = 0;
        }
    }

    // 2. Long single-token repeating 2..=4-byte syllable loop (e.g. "Tustustustustu...",
    //    "Bahahahahahaha..."), allowing a short non-repeating onset prefix (0..=4 bytes).
    let bytes = lower.as_bytes();
    if bytes.len() >= 14 {
        for offset in 0..=4.min(bytes.len()) {
            let tail = &bytes[offset..];
            for pat_len in 2..=4 {
                if tail.len() >= pat_len * 5 {
                    let pat = &tail[..pat_len];
                    if !pat.iter().any(|b| b.is_ascii_alphabetic()) {
                        continue;
                    }
                    let repeats = tail
                        .chunks(pat_len)
                        .take_while(|chunk| *chunk == pat)
                        .count();
                    if repeats >= 5 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn normalize_rep_word(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase()
}

/// Pure non-speech vocalization / sound-effect tokens frequently hallucinated by quantized
/// Whisper models over speaker bleed, sighs, coughs, grunts, backchannels, or room noise.
///
/// Normalizes internal hyphens (`"mm-hmm"` -> `"mmhmm"`, `"uh-huh"` -> `"uhhuh"`) and
/// repeated letter runs (`"hmmmm"`, `"uhhhh"`, `"mmmm"`) so elongated variants are caught
/// structurally without ever colliding with real short English words (`"of"`, `"ok"`, `"yes"`, `"m"`).
pub fn is_non_speech_vocalization_token(norm: &str) -> bool {
    let stripped: String = norm
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if stripped.is_empty() {
        return false;
    }

    // Collapse runs of 3+ identical characters down to 2 (keeps `"mm"` distinct from `"m"`,
    // `"oof"` distinct from `"of"`, `"grr"` distinct from `"gr"`).
    let mut triple_collapsed = String::with_capacity(stripped.len());
    let mut prev: Option<char> = None;
    let mut run = 0usize;
    for ch in stripped.chars() {
        if prev == Some(ch) {
            run += 1;
            if run <= 2 {
                triple_collapsed.push(ch);
            }
        } else {
            prev = Some(ch);
            run = 1;
            triple_collapsed.push(ch);
        }
    }

    if matches!(
        triple_collapsed.as_str(),
        "bleh"
            | "ugh"
            | "uh"
            | "uhh"
            | "um"
            | "umm"
            | "hm"
            | "hmm"
            | "huh"
            | "mm"
            | "mmhmm"
            | "mhm"
            | "uhhuh"
            | "uhuh"
            | "nuhuh"
            | "hmph"
            | "ah"
            | "ahh"
            | "eh"
            | "ehh"
            | "oh"
            | "ohh"
            | "shh"
            | "pff"
            | "tsk"
            | "grr"
            | "brr"
            | "beep"
            | "boop"
            | "bark"
    ) {
        return true;
    }

    // Collapse all runs of 2+ identical characters to 1 ONLY for unambiguous non-word patterns
    // (none of these can match a real English word or coding identifier).
    let mut single_collapsed = String::with_capacity(stripped.len());
    let mut last: Option<char> = None;
    for ch in stripped.chars() {
        if last != Some(ch) {
            single_collapsed.push(ch);
            last = Some(ch);
        }
    }
    matches!(
        single_collapsed.as_str(),
        "hm" | "mhm"
            | "uh"
            | "um"
            | "uhuh"
            | "nuhuh"
            | "ah"
            | "eh"
            | "oh"
            | "ugh"
            | "argh"
            | "huh"
            | "hmph"
            | "tsk"
            | "bleh"
    )
}

pub fn is_repetition_hallucination(text: &str) -> bool {
    // 1. Single ultra-long garbled token with repeating 2..=4-char syllable (e.g. "Tustustustustustu...")
    for word in text.split_whitespace() {
        if is_gibberish_syllable_token(word) {
            return true;
        }
    }
    let words: Vec<String> = text
        .split_whitespace()
        .map(normalize_rep_word)
        .filter(|w| !w.is_empty())
        .collect();
    // 2. Repeated non-speech vocalization / sound-effect burst (e.g. "BLEH BLEH BLEH",
    //    "MMM MMM MMM", "BEEP BEEP BEEP") — 3+ consecutive identical non-speech tokens.
    if words.len() >= 3 {
        let mut run = 1usize;
        for pair in words.windows(2) {
            if pair[0] == pair[1] && is_non_speech_vocalization_token(&pair[0]) {
                run += 1;
                if run >= 3 {
                    return true;
                }
            } else {
                run = 1;
            }
        }
    }
    // 3. Same word repeated 8+ times in a row (e.g. runaway Whisper hallucination burst).
    //    Keep threshold >= 8 so intentional human repetitions during testing ("test" x6-7)
    //    are never truncated or discarded as blank audio.
    if words.len() >= 8 {
        let mut run = 1usize;
        for pair in words.windows(2) {
            if pair[0] == pair[1] {
                run += 1;
                if run >= 8 {
                    return true;
                }
            } else {
                run = 1;
            }
        }
    }
    // 4. Multi-word phrase (2..=6 words) repeated 3+ times consecutively
    //    (e.g. "a little bit of a little bit of a little bit of").
    for gram in 2..=6 {
        if words.len() < gram * 3 {
            continue;
        }
        let max_start = words.len() - gram * 3;
        for start in 0..=max_start {
            let pat = &words[start..start + gram];
            if pat.iter().all(|w| w == &pat[0]) {
                continue;
            }
            let mut repeats = 1usize;
            let mut pos = start + gram;
            while pos + gram <= words.len() && &words[pos..pos + gram] == pat {
                repeats += 1;
                if repeats >= 3 {
                    return true;
                }
                pos += gram;
            }
        }
    }
    false
}

/// Cleans cross-segment Whisper repetition loops while preserving any valid spoken prefix:
/// - Strips gibberish single-token syllable loops (e.g. "Tustustustustu...").
/// - Collapses single words repeated 8+ times consecutively (e.g. "HUD? HUD HUD..." -> "HUD?"),
///   leaving natural 2–7x repetitions like "Test. Test. Test." completely untouched.
///   If the entire transcript was an extreme single-word hallucination burst (12+ repeats with nothing else),
///   returns an empty string so blank/noise loops are dropped completely.
/// - Collapses consecutive repeated multi-word clauses:
///   - 2..=3 words repeated 3+ times in a row -> single copy.
///   - 4..=24 words repeated 2+ times in a row -> single copy (catches long competing-speaker loops).
pub fn dedup_whisper_repetitions(text: &str) -> String {
    dedup_whisper_repetitions_for_confidence(text, false)
}

/// Confidence-aware variant of [`dedup_whisper_repetitions`]:
/// - When `high_confidence_speech` is `false` (default), enforces the strict anti-hallucination
///   policy (12+ standalone identical words -> `""`, 8+ consecutive identical words -> 1 copy).
/// - When `high_confidence_speech` is `true` (active VAD speech with high Whisper token confidence
///   and normal speaking rate, e.g. a user deliberately testing dictation with "hello, hello...
///   no, no, no..."), still strips gibberish syllable loops and non-speech vocalizations
///   unconditionally, but caps 8+ consecutive real words to 6 clean copies (trimming any dangling
///   comma) instead of crushing them to 1 copy or dropping the segment completely.
pub fn dedup_whisper_repetitions_for_confidence(
    text: &str,
    high_confidence_speech: bool,
) -> String {
    let raw_tokens: Vec<&str> = text
        .split_whitespace()
        .filter(|tok| !is_gibberish_syllable_token(tok))
        .collect();
    if raw_tokens.is_empty() {
        return String::new();
    }

    // Normalize and intern every token ONCE into a compact `u32` ID (0 = empty).
    // This eliminates repeated `normalize_rep_word` calls and `Vec<String>` allocations
    // across the standalone-runaway check, Pass 1, and Pass 2.
    let mut intern: std::collections::HashMap<String, u32> =
        std::collections::HashMap::with_capacity(raw_tokens.len().min(64));
    let mut next_id = 1u32;
    let mut raw_norm_ids: Vec<u32> = Vec::with_capacity(raw_tokens.len());
    let mut non_empty_count = 0usize;
    let mut first_non_empty_id = 0u32;
    let mut all_same_non_empty = true;
    for &tok in &raw_tokens {
        let norm = normalize_rep_word(tok);
        if norm.is_empty() {
            raw_norm_ids.push(0);
        } else {
            let id = if let Some(&existing) = intern.get(&norm) {
                existing
            } else {
                let assigned = next_id;
                next_id += 1;
                intern.insert(norm, assigned);
                assigned
            };
            raw_norm_ids.push(id);
            if non_empty_count == 0 {
                first_non_empty_id = id;
            } else if id != first_non_empty_id {
                all_same_non_empty = false;
            }
            non_empty_count += 1;
        }
    }

    // If the entire transcript is an extreme runaway single repeated word:
    // - Strict mode: 12+ identical words -> drop as pure hallucination.
    // - High-confidence speech mode: 36+ identical words -> still drop as a runaway decoder loop
    //   (self-reinforcing greedy loops hit max_tokens with 40-200+ repeats at >= 0.95 token prob),
    //   while rapid-fire deliberate user tests ("nonononono..." ~12-35 syllables) cap cleanly to 6.
    let standalone_drop_min = if high_confidence_speech { 36 } else { 12 };
    if non_empty_count >= standalone_drop_min && all_same_non_empty {
        return String::new();
    }

    // Pass 1: Handle consecutive identical words repeated >= 8 times.
    // - Strict mode or runaway 36+ token loop: keep only 1 copy (greedy loops can self-reinforce
    //   past 0.95 token prob, so >= 36 consecutive repeats are always treated as decoder crashes).
    // - High-confidence speech mode (8..=35 copies): cap cleanly to 6 copies (< 8 so downstream
    //   blank check passes) so deliberate user tests ("hello, hello... nononono...") surface
    //   clearly without ever allowing an unbounded loop to flood the editor.
    let mut tokens: Vec<&str> = Vec::with_capacity(raw_tokens.len());
    let mut norm_ids: Vec<u32> = Vec::with_capacity(raw_tokens.len());
    let mut i = 0usize;
    while i < raw_tokens.len() {
        let id = raw_norm_ids[i];
        if id == 0 {
            tokens.push(raw_tokens[i]);
            norm_ids.push(0);
            i += 1;
            continue;
        }
        let mut run_end = i + 1;
        while run_end < raw_tokens.len() && raw_norm_ids[run_end] == id {
            run_end += 1;
        }
        let run_len = run_end - i;
        if run_len >= 3 && is_non_speech_vocalization_token(&normalize_rep_word(raw_tokens[i])) {
            // Strip repeated non-speech vocalization bursts completely (e.g. "BLEH BLEH BLEH"),
            // preserving any valid spoken prefix in the same segment.
        } else if run_len >= 8 {
            let keep = if high_confidence_speech && run_len < 36 {
                6
            } else {
                1
            };
            let capped_end = (i + keep).min(run_end);
            tokens.extend_from_slice(&raw_tokens[i..capped_end]);
            norm_ids.extend_from_slice(&raw_norm_ids[i..capped_end]);
            // If we truncated the tail of a comma-separated run at the end of the segment
            // (e.g. "no, no, no, ..."), strip the dangling trailing comma from the last kept copy.
            if run_end == raw_tokens.len() {
                if let Some(last_tok) = tokens.last_mut() {
                    let trimmed_comma = last_tok.trim_end_matches(',');
                    if !trimmed_comma.is_empty() {
                        *last_tok = trimmed_comma;
                    }
                }
            }
        } else {
            tokens.extend_from_slice(&raw_tokens[i..run_end]);
            norm_ids.extend_from_slice(&raw_norm_ids[i..run_end]);
        }
        i = run_end;
    }

    // Pass 2: Collapse consecutive repeated multi-word clauses (longest-first, iterating until stable).
    loop {
        let n = tokens.len();
        let mut removed_range: Option<(usize, usize)> = None;

        'outer: for gram in (2..=24.min(n / 2)).rev() {
            let min_repeats = if gram >= 4 { 2 } else { 3 };
            if n < gram * min_repeats {
                continue;
            }
            for start in 0..=n - gram * min_repeats {
                let pat = &norm_ids[start..start + gram];
                let first = pat[0];
                if pat.iter().all(|&id| id == 0) || pat.iter().all(|&id| id == first) {
                    continue;
                }
                let mut repeats = 1usize;
                let mut pos = start + gram;
                while pos + gram <= n && &norm_ids[pos..pos + gram] == pat {
                    repeats += 1;
                    pos += gram;
                }
                if repeats >= min_repeats {
                    // Keep the first occurrence [start..start+gram], drop the duplicate tail [start+gram..pos].
                    removed_range = Some((start + gram, pos));
                    break 'outer;
                }
            }
        }

        if let Some((drop_start, drop_end)) = removed_range {
            tokens.drain(drop_start..drop_end);
            norm_ids.drain(drop_start..drop_end);
        } else {
            break;
        }
    }

    tokens.join(" ").trim().to_string()
}

pub fn is_unambiguous_youtube_outro_hallucination(segment: &str) -> bool {
    let norm = segment
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | '"' | '\'' | ' ' | '…'))
        .to_ascii_lowercase();
    matches!(
        norm.as_str(),
        "thanks for watching"
            | "thank you for watching"
            | "thanks for listening"
            | "thank you for listening"
            | "please subscribe"
            | "like and subscribe"
            | "subtitles by the amara.org community"
    )
}

pub fn is_known_silence_outro_hallucination(segment: &str) -> bool {
    if is_unambiguous_youtube_outro_hallucination(segment) {
        return true;
    }
    let norm = segment
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | '"' | '\'' | ' ' | '…'))
        .to_ascii_lowercase();
    matches!(
        norm.as_str(),
        "thank you" | "thank you very much" | "thanks" | "bye" | "bye-bye" | "goodbye" | "you"
    )
}

pub fn is_short_noise_filler_hallucination(segment: &str) -> bool {
    let norm = segment
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | '"' | '\'' | ' ' | '…'))
        .to_ascii_lowercase();
    if norm == "i'm sorry" {
        return true;
    }
    let tokens: Vec<String> = norm
        .split_whitespace()
        .map(normalize_rep_word)
        .filter(|w| !w.is_empty())
        .collect();
    !tokens.is_empty()
        && tokens.len() <= 3
        && tokens.iter().all(|t| is_non_speech_vocalization_token(t))
}

/// Counts `(total_active_frames, max_consecutive_active_frames)` across 20ms (320-sample) frames
/// above room/keyclick noise floor (`peak >= 0.020 && rms >= 0.006`).
/// A single mouse/keyboard click spikes `peak` for 1 frame (<20ms), whereas real spoken words
/// span >= 2–3+ consecutive frames (>= 40–60ms) and multi-syllable words like "Thank you" span
/// 10–25+ active frames (200–500ms).
pub fn active_speech_frame_stats(slice: &[f32]) -> (usize, usize) {
    const FRAME_LEN: usize = 320;
    let mut active = 0usize;
    let mut run = 0usize;
    let mut max_run = 0usize;
    let mut offset = 0usize;
    while offset < slice.len() {
        let end = (offset + FRAME_LEN).min(slice.len());
        let (peak, rms) = pcm_peak_and_rms(&slice[offset..end]);
        if peak >= 0.020 && rms >= 0.006 {
            active += 1;
            run += 1;
            if run > max_run {
                max_run = run;
            }
        } else {
            run = 0;
        }
        offset = end;
    }
    (active, max_run)
}

/// Strips a hallucinated trailing outro clause appended inside a single merged Whisper segment:
/// - Always strips unambiguous YouTube outros after punctuation (e.g. `", Thanks for watching!"`).
/// - Strips trailing `"Thank you."` / `"Thank you very much."` after sentence-ending punctuation
///   (`.` / `?` / `!` / `…`) ONLY when `tail_is_silent` confirms the final ~350ms of the segment
///   has no active speech (preserving genuine spoken "Thank you.").
pub fn strip_trailing_hallucinated_outro(cleaned: &str, tail_is_silent: bool) -> String {
    let trimmed = cleaned.trim();
    let mut split_idx: Option<(usize, char)> = None;
    for (idx, ch) in trimmed.char_indices().rev() {
        if matches!(ch, '.' | '?' | '!' | '…' | ',') {
            let after = trimmed[idx + ch.len_utf8()..].trim();
            if !after.is_empty() {
                split_idx = Some((idx, ch));
                break;
            }
        }
    }
    let Some((idx, delim)) = split_idx else {
        return trimmed.to_string();
    };
    let tail = trimmed[idx + delim.len_utf8()..].trim();
    let strip = if is_unambiguous_youtube_outro_hallucination(tail) {
        true
    } else if tail_is_silent && matches!(delim, '.' | '?' | '!' | '…') {
        let tail_norm = tail
            .trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | '"' | '\'' | ' ' | '…'))
            .to_ascii_lowercase();
        matches!(
            tail_norm.as_str(),
            "thank you" | "thank you very much" | "thanks" | "bye" | "bye-bye" | "goodbye"
        )
    } else {
        false
    };
    if !strip {
        return trimmed.to_string();
    }
    let kept = if delim == ',' {
        trimmed[..idx].trim_end()
    } else {
        trimmed[..idx + delim.len_utf8()].trim_end()
    };
    kept.to_string()
}

pub fn should_drop_standalone_outro_segment(
    cleaned: &str,
    no_speech_prob: f32,
    seg_peak: f32,
    seg_rms: f32,
    seg_speech_frames: usize,
    clip_rms: f32,
    extends_past_audio: bool,
) -> bool {
    if is_unambiguous_youtube_outro_hallucination(cleaned)
        && (no_speech_prob >= 0.15
            || seg_rms < 0.015
            || seg_peak < 0.030
            || seg_speech_frames < 4
            || extends_past_audio)
    {
        return true;
    }
    if is_known_silence_outro_hallucination(cleaned)
        && (no_speech_prob >= 0.35
            || seg_speech_frames < 3
            || seg_rms < 0.012
            || (extends_past_audio && (no_speech_prob >= 0.15 || seg_rms < clip_rms * 0.50))
            || (clip_rms >= 0.020 && seg_rms < clip_rms * 0.25))
    {
        return true;
    }
    false
}

pub fn is_hallucinated_blank(segment: &str) -> bool {
    is_stt_noise_with_profile(segment, SttNoiseProfile::WhisperBlank)
}

/// Extracts normalized domain terms from a Whisper `initial_prompt` so segments that merely echo
/// prompt words over non-speech can be detected and dropped.
pub fn extract_prompt_term_set(prompt: Option<&str>) -> HashSet<String> {
    let mut set = HashSet::new();
    let Some(raw) = prompt else {
        return set;
    };
    for tok in raw.split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ':' | '.' | '(' | ')'))
    {
        let norm = tok
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
            .to_ascii_lowercase();
        if norm.len() >= 2 && norm != "context" && norm != "terms" {
            set.insert(norm);
        }
    }
    set
}

/// Drops short segments that merely echo terms verbatim from `initial_prompt` (e.g.
/// `"C-O-L-I, Signify, c-o-l-i."` over keyboard clicks or silence).
pub fn is_prompt_echo_hallucination(
    cleaned: &str,
    prompt_terms: &HashSet<String>,
    no_speech_prob: f32,
    seg_avg_prob: Option<f32>,
) -> bool {
    if prompt_terms.is_empty() {
        return false;
    }
    let words: Vec<String> = cleaned
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ':'))
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
                .to_ascii_lowercase()
        })
        .filter(|w| w.len() >= 2)
        .collect();
    if words.is_empty() || words.len() > 8 {
        return false;
    }
    let matched = words.iter().filter(|w| prompt_terms.contains(*w)).count();
    let mostly_prompt = matched >= 2 && matched * 10 >= words.len() * 6;
    mostly_prompt && (no_speech_prob >= 0.20 || seg_avg_prob.unwrap_or(0.0) < 0.80)
}

/// Drops Whisper segments whose mean token confidence is so low that they represent prompt-primed
/// hallucinations over non-speech (e.g. keyboard typing, mouse clicks, room noise).
pub fn should_drop_low_confidence_hallucination(
    seg_avg_prob: f32,
    seg_token_count: usize,
    no_speech_prob: f32,
) -> bool {
    if seg_token_count >= 2 && seg_avg_prob < 0.34 {
        return true;
    }
    if seg_token_count >= 1 && no_speech_prob >= 0.45 && seg_avg_prob < 0.48 {
        return true;
    }
    false
}

/// Computes an LZ77 byte-level compression ratio (`raw_bytes / compressed_bytes`) in <10 µs
/// with zero external dependencies, mirroring OpenAI Whisper's `compression_ratio_threshold = 2.4`.
/// Normal English prose scores ~1.0–1.6; runaway character/syllable/phrase loops score >= 2.4.
pub fn text_compression_ratio(text: &str) -> f32 {
    let bytes = text.trim().as_bytes();
    let n = bytes.len();
    if n == 0 {
        return 1.0;
    }
    const HASH_BITS: usize = 9;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    const HASH_MASK: usize = HASH_SIZE - 1;
    const NONE: u32 = u32::MAX;

    #[inline]
    fn hash3(b: &[u8], pos: usize) -> usize {
        (((b[pos] as usize) * 257) ^ ((b[pos + 1] as usize) * 131) ^ ((b[pos + 2] as usize) * 17))
            & HASH_MASK
    }

    let mut head = [NONE; HASH_SIZE];
    let mut prev = [NONE; 256];
    let mut compressed_len = 0usize;
    let mut i = 0usize;
    while i < n {
        let mut best_len = 0usize;
        if i + 3 <= n {
            let win_start = i.saturating_sub(255);
            let h = hash3(bytes, i);
            let b0 = bytes[i];
            let b1 = bytes[i + 1];
            let b2 = bytes[i + 2];
            let max_len = (n - i).min(64);
            let mut cand = head[h];
            while cand != NONE {
                let c = cand as usize;
                if c < win_start {
                    break;
                }
                if bytes[c] == b0 && bytes[c + 1] == b1 && bytes[c + 2] == b2 {
                    let mut len = 3usize;
                    while len < max_len && bytes[c + len] == bytes[i + len] {
                        len += 1;
                    }
                    if len > best_len {
                        best_len = len;
                        if best_len == max_len {
                            break;
                        }
                    }
                }
                cand = prev[c & 255];
            }
        }
        let step = if best_len >= 3 {
            compressed_len += 2;
            best_len
        } else {
            compressed_len += 1;
            1
        };
        let insert_end = (i + step).min(n.saturating_sub(2));
        for pos in i..insert_end {
            let h = hash3(bytes, pos);
            prev[pos & 255] = head[h];
            head[h] = pos as u32;
        }
        i += step;
    }
    n as f32 / compressed_len.max(1) as f32
}

/// Collapses consecutive identical alphanumeric real words to 1 copy and returns
/// `(collapsed_text, max_single_word_run)`. Used to verify whether a high compression ratio
/// in an acoustically confirmed high-confidence segment is strictly due to a bounded real-word
/// repeat (e.g. `"hello, hello, hello, hello, hello, hello"`) rather than an alternating,
/// punctuation, or multi-token decode loop.
fn collapse_single_word_runs_for_ratio(text: &str) -> (String, usize) {
    let raw_tokens: Vec<&str> = text.split_whitespace().collect();
    let mut out: Vec<&str> = Vec::with_capacity(raw_tokens.len());
    let mut max_run = 0usize;
    let mut i = 0usize;
    while i < raw_tokens.len() {
        let norm = normalize_rep_word(raw_tokens[i]);
        if norm.is_empty() {
            out.push(raw_tokens[i]);
            i += 1;
            continue;
        }
        let mut run_end = i + 1;
        while run_end < raw_tokens.len() && normalize_rep_word(raw_tokens[run_end]) == norm {
            run_end += 1;
        }
        max_run = max_run.max(run_end - i);
        out.push(raw_tokens[i]);
        i = run_end;
    }
    (out.join(" "), max_run)
}

/// Information-theoretic Whisper hallucination / decode-loop guard:
/// Because deterministic streaming uses `temperature_inc = 0.0`, whisper.cpp skips its built-in
/// `entropy_thold` (`compression_ratio > 2.4`) fallback. Checking byte compression ratio and
/// physically impossible token-per-second bursts catches arbitrary repetition/gibberish loops
/// mathematically without needing per-word blacklists.
pub fn should_drop_decode_loop_segment(
    text: &str,
    seg_token_count: usize,
    seg_dur_ms: u32,
    no_speech_prob: f32,
    seg_avg_prob: Option<f32>,
) -> bool {
    should_drop_decode_loop_segment_with_speech_confirmation(
        text,
        seg_token_count,
        seg_dur_ms,
        no_speech_prob,
        seg_avg_prob,
        true,
    )
}

/// Acoustic-aware variant of [`should_drop_decode_loop_segment`].
/// Keeps the strict `2.4` compression-ratio drop for all silence, low/medium confidence,
/// unconfirmed PCM windows, punctuation loops, and alternating/multi-token loops. Only exempts
/// bounded real-word single-word runs (`<= 7` consecutive copies, total ratio `< 5.5`) when
/// Whisper confidence is high AND the segment's PCM window has confirmed sustained speech.
pub fn should_drop_decode_loop_segment_with_speech_confirmation(
    text: &str,
    seg_token_count: usize,
    seg_dur_ms: u32,
    no_speech_prob: f32,
    seg_avg_prob: Option<f32>,
    acoustic_speech_confirmed: bool,
) -> bool {
    let trimmed = text.trim();
    let tokens_per_sec = if seg_dur_ms >= 500 {
        seg_token_count as f32 / (seg_dur_ms as f32 / 1000.0)
    } else {
        0.0
    };
    let high_conf_clean_speech = acoustic_speech_confirmed
        && no_speech_prob < 0.15
        && seg_avg_prob.is_some_and(|p| p >= 0.85)
        && tokens_per_sec < 16.0;
    if trimmed.len() >= 24 {
        let ratio = text_compression_ratio(trimmed);
        if ratio >= 2.4 {
            let allow_bounded_real_word_repeat = if high_conf_clean_speech && ratio < 5.5 {
                let (collapsed, max_run) = collapse_single_word_runs_for_ratio(trimmed);
                let collapsed_is_loop =
                    collapsed.len() >= 24 && text_compression_ratio(&collapsed) >= 2.4;
                (2..=7).contains(&max_run) && !collapsed_is_loop
            } else {
                false
            };
            if !allow_bounded_real_word_repeat {
                return true;
            }
        }
        if ratio >= 2.1 && (no_speech_prob >= 0.35 || seg_avg_prob.unwrap_or(1.0) < 0.55) {
            return true;
        }
    }
    seg_token_count >= 20
        && seg_dur_ms >= 500
        && tokens_per_sec >= 28.0
        && seg_avg_prob.unwrap_or(0.0) < 0.72
}

fn normalize_segment_key(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

/// Deduplicates repetition loops across timed STT segments, clearing the list if cross-segment
/// repetition stripping removed words that couldn't be localized to individual segments.
pub fn sanitize_timed_segments_for_repetitions<T>(
    segments: Vec<T>,
    joined: &str,
    deduped: &str,
    text_mut: impl Fn(&mut T) -> &mut String,
) -> Vec<T> {
    sanitize_timed_segments_for_repetitions_with_confidence(
        segments,
        joined,
        deduped,
        false,
        text_mut,
    )
}

pub fn sanitize_timed_segments_for_repetitions_with_confidence<T>(
    segments: Vec<T>,
    joined: &str,
    deduped: &str,
    high_confidence_speech: bool,
    text_mut: impl Fn(&mut T) -> &mut String,
) -> Vec<T> {
    if deduped.is_empty() {
        return Vec::new();
    }
    let mut cleaned: Vec<T> = Vec::with_capacity(segments.len());
    let mut prev_norm = String::new();
    for mut seg in segments {
        let text = text_mut(&mut seg);
        *text = dedup_whisper_repetitions_for_confidence(text, high_confidence_speech);
        if text.trim().is_empty() {
            continue;
        }
        let norm = normalize_segment_key(text);
        if !norm.is_empty() && norm == prev_norm {
            continue;
        }
        prev_norm = norm;
        cleaned.push(seg);
    }
    let cleaned_words: usize = cleaned
        .iter_mut()
        .map(|s| text_mut(s).split_whitespace().count())
        .sum();
    let deduped_words = deduped.split_whitespace().count();
    let joined_words = joined.split_whitespace().count();
    if deduped_words < joined_words && cleaned_words > deduped_words {
        return Vec::new();
    }
    cleaned
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_repetition_hallucinations() {
        assert!(is_hallucinated_blank("Tustustustustustustustustustustu"));
        assert!(is_hallucinated_blank(
            "Brrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrr"
        ));
        assert!(is_hallucinated_blank("Shhhhhhhhhhhhhhhh"));
        assert!(is_hallucinated_blank("Bahahahahahahaha"));
        assert!(is_hallucinated_blank(
            "toss, toss, toss, toss, toss, toss, toss, toss"
        ));
        assert!(is_hallucinated_blank(
            "ahead and make a little bit of a little bit of a little bit of a little bit of"
        ));
        assert!(is_hallucinated_blank("BLEH BLEH BLEH"));
        assert_eq!(dedup_whisper_repetitions("BLEH BLEH BLEH"), "");
        assert_eq!(
            dedup_whisper_repetitions("Check this BLEH BLEH BLEH"),
            "Check this"
        );
        assert!(is_hallucinated_blank("mmm mmm mmm"));
        assert!(is_short_noise_filler_hallucination("Oh Ugh."));
        assert!(is_short_noise_filler_hallucination("Ugh."));
        assert!(is_short_noise_filler_hallucination("Mmm."));
        assert!(is_short_noise_filler_hallucination("Mm-hmm."));
        assert!(is_short_noise_filler_hallucination("Mm hmm."));
        assert!(is_short_noise_filler_hallucination("Uh-huh."));
        assert!(is_short_noise_filler_hallucination("Hmmmm..."));
        assert!(is_short_noise_filler_hallucination("Grrrr."));
        // Negative guards: real short words must never be misclassified as vocalizations.
        assert!(!is_non_speech_vocalization_token("of"));
        assert!(!is_non_speech_vocalization_token("ok"));
        assert!(!is_non_speech_vocalization_token("yes"));
        assert!(!is_non_speech_vocalization_token("no"));
        assert!(!is_non_speech_vocalization_token("m"));
        assert!(!is_non_speech_vocalization_token("run"));
        assert!(!is_non_speech_vocalization_token("fix"));
        assert!(!is_hallucinated_blank("test test one two three"));
        assert!(!is_hallucinated_blank("NO NO NO"));
        assert!(!is_hallucinated_blank("GO GO GO"));
        assert!(!is_hallucinated_blank("1000000"));
        assert!(!is_hallucinated_blank("bookkeeper"));
        assert!(!is_hallucinated_blank("Brrr"));
    }

    #[test]
    fn compression_ratio_and_token_rate_guard_catches_arbitrary_decode_loops() {
        let normal = "Can you check why the staging deploy timed out after we added voice lock?";
        assert!(text_compression_ratio(normal) < 1.8);
        assert!(!should_drop_decode_loop_segment(
            normal,
            16,
            3_200,
            0.05,
            Some(0.88)
        ));
        assert!(should_drop_decode_loop_segment(
            "zork zork zork zork zork zork zork zork zork",
            18,
            2_000,
            0.10,
            Some(0.80)
        ));
        assert!(should_drop_decode_loop_segment(
            "Brrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrr",
            25,
            1_500,
            0.10,
            Some(0.80)
        ));
        assert!(should_drop_decode_loop_segment(
            "one two three four five six",
            36,
            1_000,
            0.10,
            Some(0.58)
        ));
        assert!(!should_drop_decode_loop_segment(
            "Test. Test. Test.",
            6,
            1_500,
            0.05,
            Some(0.90)
        ));
    }

    #[test]
    fn confidence_aware_repetition_surfaces_deliberate_tests_while_blocking_hallucinations() {
        let hello_no = "I notice if I repeat a lot of words like hello, hello, hello, hello, hello, hello, hello, no, no, no, no, no, no, no, no, no";
        // Strict / low-confidence mode still collapses 8+ consecutive words to 1 copy.
        assert_eq!(
            dedup_whisper_repetitions_for_confidence(hello_no, false),
            "I notice if I repeat a lot of words like hello, hello, hello, hello, hello, hello, hello, no"
        );
        // High-confidence clean speech caps cleanly at 6 copies (no dangling comma) instead of hiding "no".
        assert_eq!(
            dedup_whisper_repetitions_for_confidence(hello_no, true),
            "I notice if I repeat a lot of words like hello, hello, hello, hello, hello, hello, hello, no, no, no, no, no, no"
        );

        // Standalone 12x user mic test ("test, test, ...") drops in strict mode but caps to 6 in high-conf mode.
        let twelve_tests = "test, test, test, test, test, test, test, test, test, test, test, test";
        assert_eq!(dedup_whisper_repetitions_for_confidence(twelve_tests, false), "");
        assert_eq!(
            dedup_whisper_repetitions_for_confidence(twelve_tests, true),
            "test, test, test, test, test, test"
        );

        // High-confidence capped speech passes decode-loop guard; moderate/low-conf loop still drops.
        let capped = dedup_whisper_repetitions_for_confidence(hello_no, true);
        let capped_standalone = dedup_whisper_repetitions_for_confidence(twelve_tests, true);
        assert!(!should_drop_decode_loop_segment(
            &capped,
            24,
            7_500,
            0.02,
            Some(0.93)
        ));
        assert!(!should_drop_decode_loop_segment(
            &capped_standalone,
            12,
            3_500,
            0.02,
            Some(0.93)
        ));
        assert!(should_drop_decode_loop_segment(
            &capped_standalone,
            12,
            3_500,
            0.30,
            Some(0.75)
        ));

        // Gibberish syllable loops and non-speech vocalizations remain stripped even at high confidence.
        assert_eq!(
            dedup_whisper_repetitions_for_confidence("Check this BLEH BLEH BLEH Tustustustustustustu", true),
            "Check this"
        );

        // Extreme runaway single-word loops (>= 36 copies) still drop/collapse even at high confidence
        // so self-reinforcing greedy Whisper attractors cannot leak 6 copies.
        let runaway_standalone = vec!["the,"; 36].join(" ");
        assert_eq!(
            dedup_whisper_repetitions_for_confidence(&runaway_standalone, true),
            ""
        );
        let runaway_mid = format!("Start {}", vec!["you"; 40].join(" "));
        assert_eq!(
            dedup_whisper_repetitions_for_confidence(&runaway_mid, true),
            "Start you"
        );

        // Six-word human mic tests pass with acoustic speech confirmation, but drop without it.
        let six_hellos = "hello, hello, hello, hello, hello, hello";
        assert!(!should_drop_decode_loop_segment_with_speech_confirmation(
            six_hellos,
            12,
            3_500,
            0.02,
            Some(0.93),
            true,
        ));
        assert!(should_drop_decode_loop_segment_with_speech_confirmation(
            six_hellos,
            12,
            3_500,
            0.02,
            Some(0.93),
            false,
        ));

        // Alternating / punctuation decode loops remain blocked at the strict 2.4 ratio even at
        // 0.98 confidence with acoustic speech confirmation.
        assert!(should_drop_decode_loop_segment_with_speech_confirmation(
            "a b a b a b a b a b a b a b a b",
            16,
            4_000,
            0.01,
            Some(0.98),
            true,
        ));
        assert!(should_drop_decode_loop_segment_with_speech_confirmation(
            "- - - - - - - - - - - - - - - -",
            16,
            4_000,
            0.01,
            Some(0.98),
            true,
        ));
    }

    #[test]
    fn unified_noise_profiles_preserve_surface_contracts() {
        assert!(is_stt_noise_with_profile(
            "[BLANK_AUDIO]",
            SttNoiseProfile::WhisperBlank
        ));
        assert!(is_stt_noise_with_profile(
            "[BLANK_AUDIO]",
            SttNoiseProfile::LiveDictation
        ));
        assert!(is_stt_noise_with_profile(
            "Thank you.",
            SttNoiseProfile::DesktopGeneral
        ));
        assert!(!is_stt_noise_with_profile(
            "Thank you.",
            SttNoiseProfile::LiveDictation
        ));
        assert!(is_stt_noise_with_profile(
            "♪",
            SttNoiseProfile::CallRecord
        ));
        assert!(!is_stt_noise_with_profile(
            "ok",
            SttNoiseProfile::WhisperBlank
        ));
        assert!(!is_stt_noise_with_profile(
            "yes",
            SttNoiseProfile::CallRecord
        ));
    }

    #[test]
    fn hashed_text_compression_ratio_matches_brute_force_reference() {
        fn brute_force_ratio(text: &str) -> f32 {
            let bytes = text.trim().as_bytes();
            if bytes.is_empty() {
                return 1.0;
            }
            let mut compressed_len = 0usize;
            let mut i = 0usize;
            while i < bytes.len() {
                let win_start = i.saturating_sub(255);
                let mut best_len = 0usize;
                for cand in win_start..i {
                    let mut len = 0usize;
                    while i + len < bytes.len() && len < 64 && bytes[cand + len] == bytes[i + len] {
                        len += 1;
                    }
                    if len > best_len {
                        best_len = len;
                    }
                }
                if best_len >= 3 {
                    compressed_len += 2;
                    i += best_len;
                } else {
                    compressed_len += 1;
                    i += 1;
                }
            }
            bytes.len() as f32 / compressed_len.max(1) as f32
        }

        let cases = [
            "",
            "a",
            "ab",
            "abc",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "abababababababababababababababab",
            "Normal English sentence with varied vocabulary and punctuation.",
            &"hello world check the build status ".repeat(20),
            &format!("{}{}", "x".repeat(300), "y".repeat(300)),
        ];
        for case in cases {
            assert_eq!(
                text_compression_ratio(case).to_bits(),
                brute_force_ratio(case).to_bits(),
                "compression ratio mismatch for case len={}",
                case.len()
            );
        }
    }
}
