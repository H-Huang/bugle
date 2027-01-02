//! Adaptive End-of-Turn detection and Whisper 80-mel feature extraction for Smart Auto-Send.
//!
//! Combines:
//! 1. Exact 8-second Whisper log-mel spectrogram extraction (`[80, 800]`, left-zero-padded,
//!    zero-mean/unit-variance normalized per Smart Turn's
//!    `WhisperFeatureExtractor(chunk_length=8, do_normalize=True)` contract).
//! 2. Fast pure-Rust syntactic closure scoring (questions, imperatives, setup statements,
//!    incomplete trailing clauses, and filler/backchannel filtering).
//! 3. Adaptive score fusion combining acoustic/prosodic `p_eou` (from Smart Turn ONNX),
//!    linguistic completeness, and desktop interaction cues (selected text, idle keyboard,
//!    editable-caret / active-call suppression).

use std::f32::consts::PI;

pub const SMART_TURN_SAMPLE_RATE: usize = 16_000;
pub const SMART_TURN_WINDOW_SECS: usize = 8;
pub const SMART_TURN_WINDOW_SAMPLES: usize = SMART_TURN_SAMPLE_RATE * SMART_TURN_WINDOW_SECS; // 128_000
pub const SMART_TURN_N_FFT: usize = 400;
pub const SMART_TURN_HOP_LENGTH: usize = 160;
pub const SMART_TURN_N_MELS: usize = 80;
pub const SMART_TURN_N_FRAMES: usize = SMART_TURN_WINDOW_SAMPLES / SMART_TURN_HOP_LENGTH; // 800
pub const SMART_TURN_FREQ_BINS: usize = SMART_TURN_N_FFT / 2 + 1; // 201

/// Wait duration (ms) when turn completion confidence is high (`score >= 0.82`).
pub const FAST_SEND_WAIT_MS: u64 = 900;
/// Wait duration (ms) when turn completion confidence is moderate (`0.55 <= score < 0.82`).
pub const BREATHING_ROOM_WAIT_MS: u64 = 1_900;
/// Slightly more conservative wait durations when running without ONNX `p_eou` fallback.
pub const FALLBACK_FAST_SEND_WAIT_MS: u64 = 1_100;
pub const FALLBACK_BREATHING_ROOM_WAIT_MS: u64 = 2_100;
/// Snappy passive countdown windows (ms) for external app submits (Orca, Claude, etc.).
/// Context-switch acceleration still fires in 0ms on pane/app switch, and speaking or pressing
/// Esc cancels immediately.
pub const EXTERNAL_FAST_SEND_WAIT_MS: u64 = 1_500;
pub const EXTERNAL_BREATHING_ROOM_WAIT_MS: u64 = 2_400;
/// Minimum visible cancellable countdown window (ms) for external app submits even when
/// substantial speech silence has already elapsed (e.g. during pause-polish or hold-retry).
/// Kept near 1.0s so the countdown ring never flashes a jarring sub-second spinner.
pub const EXTERNAL_MIN_COUNTDOWN_MS: u64 = 950;

/// Minimum sustained unbroken silence (ms) before a high-confidence syntactically complete
/// question/imperative (`syntactic >= 0.82`) may overcome a hesitant acoustic `p_eou` Hold.
pub const SUSTAINED_SILENCE_OVERRIDE_MS: u64 = 2_200;
/// Minimum sustained unbroken silence (ms) before a complete punctuated multi-word declarative
/// request or bug report (`syntactic >= 0.68`, strictly excluding setup declaratives at `0.48`,
/// mid-sentence restarts at `0.50`, and incomplete clauses `<= 0.25`) may overcome a hesitant
/// acoustic `p_eou` Hold.
pub const SUSTAINED_SILENCE_DECLARATIVE_OVERRIDE_MS: u64 = 2_400;
/// Minimum sustained unbroken silence (ms) before a complete unpunctuated multi-word declarative
/// (`syntactic >= 0.60`, still strictly excluding setup declaratives at `0.48`, mid-sentence
/// restarts at `0.50`, short fragments at `0.42`, and incomplete clauses `<= 0.25`) may overcome
/// a hesitant acoustic `p_eou` Hold when Whisper omits trailing punctuation.
pub const SUSTAINED_SILENCE_UNPUNCT_DECLARATIVE_OVERRIDE_MS: u64 = 2_600;
/// Minimum syntactic closure score eligible for fast 2.2s sustained-silence completion override.
pub const SUSTAINED_SILENCE_MIN_SYNTACTIC: f32 = 0.82;
/// Minimum syntactic closure score for complete punctuated multi-word declaratives (2.4s override).
pub const SUSTAINED_SILENCE_DECLARATIVE_MIN_SYNTACTIC: f32 = 0.68;
/// Minimum syntactic closure score for complete unpunctuated multi-word declaratives (2.6s override).
pub const SUSTAINED_SILENCE_UNPUNCT_DECLARATIVE_MIN_SYNTACTIC: f32 = 0.60;
/// Post-speech trailing silence kept at the right edge of Smart Turn's 8s audio window (~400ms),
/// matching Smart Turn's training distribution so long pauses (2-3s) don't push the
/// speaker's final syllables away from the right edge or feed AGC-boosted room tone into ONNX.
pub const SMART_TURN_TRAILING_SILENCE_SAMPLES: usize = 6_400;

/// Slices up to 8 seconds of 16 kHz PCM for Smart Turn aligned shortly after the
/// last detected speech sample (`+400ms` trailing silence) rather than including multiple seconds
/// of trailing dead silence during hold-retries.
pub fn slice_smart_turn_audio_window(
    pcm_slice: &[f32],
    base_sample: usize,
    last_speech_sample: usize,
) -> Vec<f32> {
    if pcm_slice.is_empty() {
        return Vec::new();
    }
    let tail_end = if last_speech_sample > base_sample {
        let speech_end_idx = last_speech_sample.saturating_sub(base_sample);
        let aligned = speech_end_idx
            .saturating_add(SMART_TURN_TRAILING_SILENCE_SAMPLES)
            .min(pcm_slice.len());
        if aligned >= 1_600 {
            aligned
        } else {
            pcm_slice.len()
        }
    } else {
        pcm_slice.len()
    };
    let tail_start = tail_end.saturating_sub(SMART_TURN_WINDOW_SAMPLES);
    pcm_slice[tail_start..tail_end].to_vec()
}

/// Computes the next `silence_ms` threshold at which a `TurnDecision::Hold` should be re-evaluated
/// so early acoustic Holds or mid-silence pause-polish updates never burn their retry 80ms later
/// and stall a finished utterance indefinitely.
pub fn next_hold_retry_silence_ms(eval: &TurnEvaluation, silence_ms: u64) -> Option<u64> {
    if eval.decision != TurnDecision::Hold || eval.suppressed_reason.is_some() {
        return None;
    }
    if silence_ms < 1_250 {
        Some(1_400)
    } else if silence_ms < 2_500 {
        Some((silence_ms + 900).max(2_400))
    } else if silence_ms < SUSTAINED_SILENCE_UNPUNCT_DECLARATIVE_OVERRIDE_MS
        && eval.syntactic_score >= SUSTAINED_SILENCE_UNPUNCT_DECLARATIVE_MIN_SYNTACTIC
    {
        Some(SUSTAINED_SILENCE_UNPUNCT_DECLARATIVE_OVERRIDE_MS + 50)
    } else {
        None
    }
}

/// Applies a sustained-silence completion override when a syntactically complete question,
/// imperative (`syntactic >= 0.82`, `>= 2.2s` silence), punctuated multi-word declarative
/// (`syntactic >= 0.68`, `>= 2.4s` silence), or unpunctuated multi-word declarative
/// (`syntactic >= 0.60`, `>= 2.6s` silence) has been followed by unbroken silence despite a
/// hesitant prosodic `p_eou`.
pub fn apply_sustained_silence_override(
    mut eval: TurnEvaluation,
    silence_ms: u64,
) -> TurnEvaluation {
    let eligible = eval.decision == TurnDecision::Hold
        && eval.suppressed_reason.is_none()
        && ((silence_ms >= SUSTAINED_SILENCE_OVERRIDE_MS
            && eval.syntactic_score >= SUSTAINED_SILENCE_MIN_SYNTACTIC)
            || (silence_ms >= SUSTAINED_SILENCE_DECLARATIVE_OVERRIDE_MS
                && eval.syntactic_score >= SUSTAINED_SILENCE_DECLARATIVE_MIN_SYNTACTIC)
            || (silence_ms >= SUSTAINED_SILENCE_UNPUNCT_DECLARATIVE_OVERRIDE_MS
                && eval.syntactic_score >= SUSTAINED_SILENCE_UNPUNCT_DECLARATIVE_MIN_SYNTACTIC));
    if eligible {
        let eou = eval.acoustic_eou.unwrap_or(0.5).clamp(0.0, 1.0);
        let boosted =
            (0.78 * eval.syntactic_score + 0.12 * eou.max(0.50) + 0.10 * eval.context_score)
                .clamp(0.0, 1.0);
        if boosted >= 0.55 {
            eval.decision = TurnDecision::WaitMs(BREATHING_ROOM_WAIT_MS);
            eval.combined_score = eval.combined_score.max(boosted);
        }
    }
    eval
}

/// Maps an adaptive turn decision into a calm passive countdown window for irreversible external
/// app submission (Orca, Claude, ChatGPT, Cursor), smoothly interpolating between
/// `EXTERNAL_BREATHING_ROOM_WAIT_MS` (at `combined_score <= 0.55`) and
/// `EXTERNAL_FAST_SEND_WAIT_MS` (at `combined_score >= 0.82`) so confident turns (`0.70..0.81`)
/// don't hit a jarring 900 ms binary cliff while hesitant turns (`~0.55`) retain full safety.
pub fn external_dictation_countdown_ms(decision: TurnDecision, combined_score: f32) -> Option<u64> {
    match decision {
        TurnDecision::Hold => None,
        TurnDecision::WaitMs(_) => {
            const LOW_SCORE: f32 = 0.55;
            const HIGH_SCORE: f32 = 0.82;
            let t = ((combined_score - LOW_SCORE) / (HIGH_SCORE - LOW_SCORE)).clamp(0.0, 1.0);
            let span = (EXTERNAL_BREATHING_ROOM_WAIT_MS - EXTERNAL_FAST_SEND_WAIT_MS) as f32;
            let wait_ms = (EXTERNAL_BREATHING_ROOM_WAIT_MS as f32 - t * span).round() as u64;
            Some(wait_ms.clamp(EXTERNAL_FAST_SEND_WAIT_MS, EXTERNAL_BREATHING_ROOM_WAIT_MS))
        }
    }
}

/// Computes the remaining visible countdown duration (ms) for external app auto-submit after
/// subtracting already-elapsed speech silence, while preserving at least
/// `EXTERNAL_MIN_COUNTDOWN_MS` so the user can still cancel by speaking or pressing Esc.
pub fn external_dictation_remaining_ms(
    decision: TurnDecision,
    combined_score: f32,
    elapsed_silence_ms: u64,
) -> Option<u64> {
    external_dictation_remaining_ms_with_bias(decision, combined_score, elapsed_silence_ms, 0)
}

/// Computes the remaining visible countdown duration (ms) for external app auto-submit with an
/// optional adaptive cadence bias (clamped to `[-250, +450]` ms), while still preserving at least
/// `EXTERNAL_MIN_COUNTDOWN_MS` so the user can always cancel by speaking or pressing Esc.
pub fn external_dictation_remaining_ms_with_bias(
    decision: TurnDecision,
    combined_score: f32,
    elapsed_silence_ms: u64,
    countdown_bias_ms: i64,
) -> Option<u64> {
    let base_target = external_dictation_countdown_ms(decision, combined_score)?;
    let clamped_bias = countdown_bias_ms.clamp(-250, 450);
    let adjusted_target = if clamped_bias >= 0 {
        base_target.saturating_add(clamped_bias as u64)
    } else {
        base_target.saturating_sub(clamped_bias.unsigned_abs())
    };
    Some(
        adjusted_target
            .saturating_sub(elapsed_silence_ms)
            .max(EXTERNAL_MIN_COUNTDOWN_MS),
    )
}

/// Context signals gathered from the user's desktop interaction and audio session.
#[derive(Debug, Clone, Copy, Default)]
pub struct TurnContextSignals {
    /// Whether the user has non-empty highlighted text in the active window.
    pub has_selected_text: bool,
    /// Seconds elapsed since the last keyboard or mouse interaction.
    pub idle_keyboard_secs: f32,
    /// Whether the currently focused UI element is an editable text input.
    pub focused_element_editable: bool,
    /// Whether an active call/meeting is in progress (suppresses Ask auto-send).
    pub in_active_call: bool,
    /// Total duration of spoken audio accumulated in the current Ask utterance.
    pub speech_duration_secs: f32,
}

/// Adaptive End-of-Turn decision returned for the current silence pause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnDecision {
    /// Keep listening — the user appears to be mid-thought, in a call, or only uttered filler.
    Hold,
    /// Auto-send after `ms` milliseconds of continuous silence (unless user resumes speaking).
    WaitMs(u64),
}

/// Full breakdown of an End-of-Turn evaluation for logging, UI progress, and debugging.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurnEvaluation {
    pub decision: TurnDecision,
    pub combined_score: f32,
    pub syntactic_score: f32,
    pub acoustic_eou: Option<f32>,
    pub context_score: f32,
    pub suppressed_reason: Option<&'static str>,
}

const PURE_FILLER_PHRASES: &[&str] = &[
    "um",
    "uh",
    "umm",
    "uhh",
    "hmm",
    "hm",
    "mm",
    "mhm",
    "ah",
    "oh",
    "er",
    "err",
    "wait",
    "wait a second",
    "wait a sec",
    "hold on",
    "one second",
    "one sec",
    "let me see",
    "let me think",
    "never mind",
    "nevermind",
    "cancel",
    "stop",
    "okay",
    "ok",
    "alright",
    "all right",
    "yeah",
    "yes",
    "no",
    "nope",
    "so",
    "well",
    "actually",
    "hey",
    "hello",
    "hi",
    "thanks",
    "thank you",
];

/// Minimum average Whisper token probability required before an Always-On (`auto_armed`) wake
/// can automatically press Enter. Off-mic/room/hallucinated utterances ("Oi, oh shonada",
/// "BLEH BLEH BLEH") typically have low token probabilities; close-mic English speech sits
/// comfortably above 0.70.
pub const AUTO_ARMED_MIN_TOKEN_PROB: f32 = 0.52;

/// Conversational exclamations / throat-clears / laugh tokens (in addition to the canonical
/// `hallucination::is_non_speech_vocalization_token` backchannel/grunt/filler set) that should
/// never seed an Always-On utterance or trigger Auto-Submit on their own.
const EXTRA_NON_DIRECTIVE_VOCALIZATIONS: &[&str] = &[
    "ahem", "hem", "cough", "blah", "oof", "oops", "whoa", "woah", "ouch", "ow", "argh", "yikes",
    "haha", "hahaha", "hehe", "lol", "phew", "psst", "oi", "yo",
];

fn is_non_directive_vocalization_word(word: &str) -> bool {
    crate::hallucination::is_non_speech_vocalization_token(word)
        || EXTRA_NON_DIRECTIVE_VOCALIZATIONS.contains(&word)
}

/// Short conversational / room-transition self-talk phrases that frequently trigger accidental
/// Always-On auto-submits ("There we go.", "Here we go.", "Oh boy", etc.) when spoken aloud at
/// a desk rather than directed as a prompt to a coding agent.
const AUTO_ARMED_EXCLAMATION_PHRASES: &[&str] = &[
    "there we go",
    "here we go",
    "there you go",
    "here you go",
    "all set",
    "oh boy",
    "oh man",
    "oh god",
    "oh no",
    "oh well",
    "oh shoot",
    "oh snap",
    "oh yeah",
    "my bad",
    "excuse me",
    "bless you",
    "good boy",
    "good girl",
    "come here",
    "stop it",
    "hey stop",
    "what the",
    "no way",
];

/// Guards external Auto-Submit against accidental room speech, throat clears, speaker bleed,
/// and low-confidence off-mic hallucinations. Returns `Some(reason)` when Auto-Submit should be
/// suppressed (keeping the text typed-only without pressing Enter).
pub fn auto_submit_accidental_guard_reason(
    transcript: &str,
    auto_armed: bool,
    avg_token_prob: Option<f32>,
) -> Option<&'static str> {
    let trimmed = transcript.trim();
    if trimmed.is_empty() {
        return Some("empty");
    }

    if auto_armed && avg_token_prob.is_some_and(|p| p < AUTO_ARMED_MIN_TOKEN_PROB) {
        return Some("low_confidence_auto_armed");
    }

    let words: Vec<String> = trimmed
        .split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        return Some("empty");
    }

    let joined = words.join(" ");

    // Reject pure vocalizations / backchannels / grunts ("Mm-hmm.", "Hmm.", "Ahem.", "BLEH BLEH BLEH").
    if words
        .iter()
        .all(|w| is_non_directive_vocalization_word(w))
    {
        return Some("non_directive_vocalization");
    }

    if auto_armed {
        if AUTO_ARMED_EXCLAMATION_PHRASES.contains(&joined.as_str()) {
            return Some("room_exclamation_auto_armed");
        }
        // Repeated identical short word 3+ times ("blah blah blah", "walk walk walk").
        if words.len() >= 3
            && words.iter().all(|w| w == &words[0] && w.len() <= 6)
        {
            return Some("repeated_noise_auto_armed");
        }
    }

    None
}

/// Minimum average Whisper token probability required for an Always-On (`auto_armed`) wake to
/// inject the very first words into an empty target input. Filters distant/muffled room chatter
/// before it seeds an utterance while staying well below close-mic speech (~0.70–0.98).
pub const AUTO_ARMED_EMPTY_START_MIN_TOKEN_PROB: f32 = 0.42;

/// Returns `true` when an Always-On (`auto_armed`) streaming pass on an empty utterance should be
/// held back from typing because it looks like distant/muffled background noise or a lone
/// non-directive vocalization ("Huh?", "Ahem.", "Haha").
///
/// The audio window is intentionally kept intact so if the user continues speaking a real sentence
/// ("Huh? What happened to the build?"), the next streaming pass types the full sentence cleanly.
pub fn should_suppress_low_confidence_ambient_start(
    auto_armed: bool,
    has_typed_text: bool,
    transcript: &str,
    avg_token_prob: Option<f32>,
) -> bool {
    if !auto_armed || has_typed_text {
        return false;
    }
    let trimmed = transcript.trim();
    if trimmed.is_empty() {
        return false;
    }
    let words: Vec<String> = trimmed
        .split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        return false;
    }
    if let Some(p) = avg_token_prob {
        let min_prob = if words.len() <= 3 {
            AUTO_ARMED_EMPTY_START_MIN_TOKEN_PROB
        } else {
            0.35
        };
        if p < min_prob {
            return true;
        }
    }
    // Never seed an Always-On session with a lone vocalization / grunt / backchannel
    // ("Mm-hmm.", "Mm hmm", "Uh-huh", "Hmm...", "Huh?", "Ahem.", "Ugh", "Haha").
    words.len() <= 3
        && words
            .iter()
            .all(|w| is_non_directive_vocalization_word(w))
}

/// Detects Whisper's off-mic stitching glitch where terminal punctuation is immediately followed
/// by a lowercase word (e.g. `"eat. it. too"`), which almost never appears in clean close-mic
/// English dictation.
fn has_lowercase_after_terminal_punct(text: &str) -> bool {
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if matches!(c, '.' | '?' | '!') {
            let mut saw_space = false;
            while matches!(chars.peek(), Some(ch) if ch.is_whitespace()) {
                saw_space = true;
                chars.next();
            }
            if saw_space && matches!(chars.peek(), Some(ch) if ch.is_ascii_lowercase()) {
                return true;
            }
        }
    }
    false
}

/// Evaluates an unsubmitted Always-On (`auto_armed`) dictation that timed out to
/// `always_on_idle_standby` (meaning Smart Turn never saw a complete prompt and the user never
/// submitted, switched away, or edited the input).
///
/// Returns `Some(reason)` only when multiple signals confirm an accidental background/room capture
/// (e.g., 30 s of sparse audio yielding 16 fragmented words like `"Huh? ... eat. it. too ..."`),
/// allowing the runtime to safely clear the stray text from the target input while preserving a
/// copy on the HUD card. Deliberate slow prompts never trigger this guard.
pub fn ambient_idle_standby_discard_reason(
    transcript: &str,
    audio_secs: f32,
    avg_token_prob: Option<f32>,
) -> Option<&'static str> {
    let trimmed = transcript.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(guard_reason) = auto_submit_accidental_guard_reason(trimmed, true, avg_token_prob) {
        if matches!(
            guard_reason,
            "non_directive_vocalization" | "repeated_noise_auto_armed"
        ) {
            return Some(guard_reason);
        }
    }
    if audio_secs >= 6.0 && avg_token_prob.is_some_and(|p| p < AUTO_ARMED_MIN_TOKEN_PROB) {
        return Some("low_confidence_idle_ambient");
    }

    let word_count = trimmed
        .split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .count();
    if word_count == 0 {
        return None;
    }

    let words_per_sec = word_count as f32 / audio_secs.max(0.1);
    if audio_secs >= 12.0 && words_per_sec < 0.75 {
        let clauses: Vec<usize> = trimmed
            .split(['.', '?', '!'])
            .map(|seg| {
                seg.split_whitespace()
                    .map(normalize_word)
                    .filter(|w| !w.is_empty())
                    .count()
            })
            .filter(|&n| n > 0)
            .collect();
        let clause_count = clauses.len();
        let short_fragment_count = clauses.iter().filter(|&&n| n <= 3).count();
        let lowercase_post_punct = has_lowercase_after_terminal_punct(trimmed);

        let fragmented = (clause_count >= 3 && short_fragment_count >= 2)
            || lowercase_post_punct
            || avg_token_prob.is_some_and(|p| p < 0.65)
            || (audio_secs >= 20.0 && words_per_sec < 0.60);
        if fragmented {
            return Some("sparse_fragmented_ambient");
        }
    }

    None
}

/// Trailing words that virtually never end a grammatical English clause without a following head
/// or complement (articles, possessives, pure conjunctions, pre-modifiers, hesitations).
/// These always apply a hard syntactic Hold (`<= 0.25`) so prosody alone never cuts off mid-clause.
const HARD_TRAILING_INCOMPLETE_WORDS: &[&str] = &[
    "and",
    "or",
    "but",
    "because",
    "since",
    "although",
    "while",
    "if",
    "when",
    "where",
    "whether",
    "unless",
    "until",
    "which",
    "who",
    "whom",
    "whose",
    "the",
    "a",
    "an",
    "my",
    "your",
    "our",
    "their",
    "his",
    "her",
    "into",
    "onto",
    "by",
    "as",
    "than",
    "just",
    "very",
    "um",
    "uh",
    "hmm",
];

/// Trailing words that often signal an incomplete clause mid-speech ("I want to", "This is"),
/// but are completely grammatical endings in embedded wh-clauses ("what the flow looks like",
/// "where the bug is", "what it does"), phrasal verbs ("turn it on", "sign in"), elliptical
/// confirmations ("I think so", "why not", "yes we can"), or punctuated turns with high acoustic
/// end-of-turn probability.
const AMBIGUOUS_TRAILING_WORDS: &[&str] = &[
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "with",
    "from",
    "about",
    "like",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "can",
    "could",
    "will",
    "would",
    "should",
    "may",
    "might",
    "must",
    "not",
    "so",
    "also",
    "before",
    "after",
    "still",
    "really",
    "that",
];

const DISCOURSE_PREFIXES: &[&str] = &[
    "yeah", "yes", "yep", "ok", "okay", "alright", "sure", "so", "well", "hey", "actually",
    "great", "nice", "cool", "right", "now", "then", "also", "oh",
];

fn effective_clause_starter(words: &[String]) -> &str {
    let mut idx = 0usize;
    while idx < 2
        && words.len().saturating_sub(idx) >= 3
        && DISCOURSE_PREFIXES.contains(&words[idx].as_str())
    {
        idx += 1;
    }
    words.get(idx).map(String::as_str).unwrap_or("")
}

fn is_wh_word(word: &str) -> bool {
    matches!(
        word,
        "what"
            | "what's"
            | "whats"
            | "who"
            | "who's"
            | "whos"
            | "whom"
            | "where"
            | "where's"
            | "wheres"
            | "which"
            | "how"
            | "how's"
            | "hows"
            | "when"
            | "why"
    )
}

fn is_ascii_consonant(b: u8) -> bool {
    b.is_ascii_lowercase() && !matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

/// Checks whether a normalized lowercase English word matches a base verb lemma predicate,
/// handling common irregular past/participle forms and regular inflections (`-s`/`-es`/`-ies`,
/// `-ed`/`-d`/`-ied`, `-ing`/`-e`, doubled final consonants) without heap allocation.
fn matches_verb_lemma(word: &str, pred: impl Fn(&str) -> bool) -> bool {
    if pred(word) {
        return true;
    }
    let irregular = match word {
        "spoke" | "spoken" => Some("speak"),
        "thought" => Some("think"),
        "heard" => Some("hear"),
        "knew" | "known" => Some("know"),
        "dealt" => Some("deal"),
        "came" => Some("come"),
        "went" | "gone" => Some("go"),
        "paid" => Some("pay"),
        "built" => Some("build"),
        "met" => Some("meet"),
        "stood" => Some("stand"),
        "fought" => Some("fight"),
        "ran" => Some("run"),
        "sat" => Some("sit"),
        "stuck" => Some("stick"),
        "hung" => Some("hang"),
        "wrote" | "written" => Some("write"),
        "got" | "gotten" => Some("get"),
        "led" => Some("lead"),
        "fell" | "fallen" => Some("fall"),
        "sent" => Some("send"),
        "kept" => Some("keep"),
        "left" => Some("leave"),
        "held" => Some("hold"),
        "felt" => Some("feel"),
        "told" => Some("tell"),
        "said" => Some("say"),
        "made" => Some("make"),
        "chose" | "chosen" => Some("choose"),
        "forgot" | "forgotten" => Some("forget"),
        "took" | "taken" => Some("take"),
        "gave" | "given" => Some("give"),
        "saw" | "seen" => Some("see"),
        "found" => Some("find"),
        "brought" => Some("bring"),
        "bought" => Some("buy"),
        "caught" => Some("catch"),
        "taught" => Some("teach"),
        "spent" => Some("spend"),
        "slept" => Some("sleep"),
        "broke" | "broken" => Some("break"),
        "drew" | "drawn" => Some("draw"),
        "drove" | "driven" => Some("drive"),
        "grew" | "grown" => Some("grow"),
        "threw" | "thrown" => Some("throw"),
        "meant" => Some("mean"),
        "learnt" => Some("learn"),
        "dreamt" => Some("dream"),
        "wore" | "worn" => Some("wear"),
        "stole" | "stolen" => Some("steal"),
        "woke" | "woken" => Some("wake"),
        "hid" | "hidden" => Some("hide"),
        _ => None,
    };
    if let Some(base) = irregular {
        return pred(base);
    }
    if !word.is_ascii() || word.len() < 4 {
        return false;
    }

    let pred_with_suffix = |stem: &str, suffix: &str| -> bool {
        let total = stem.len() + suffix.len();
        if total > 48 {
            return false;
        }
        let mut buf = [0u8; 48];
        buf[..stem.len()].copy_from_slice(stem.as_bytes());
        buf[stem.len()..total].copy_from_slice(suffix.as_bytes());
        std::str::from_utf8(&buf[..total]).is_ok_and(&pred)
    };

    if let Some(stem) = word.strip_suffix("ies") {
        if stem.len() >= 2 && pred_with_suffix(stem, "y") {
            return true;
        }
    }
    if let Some(stem) = word.strip_suffix("ied") {
        if stem.len() >= 2 && pred_with_suffix(stem, "y") {
            return true;
        }
    }
    if let Some(stem) = word.strip_suffix("ing") {
        if stem.len() >= 2 {
            if pred(stem) || pred_with_suffix(stem, "e") {
                return true;
            }
            let b = stem.as_bytes();
            if b.len() >= 3
                && b[b.len() - 1] == b[b.len() - 2]
                && is_ascii_consonant(b[b.len() - 1])
                && pred(&stem[..stem.len() - 1])
            {
                return true;
            }
            if let Some(y_stem) = stem.strip_suffix('y') {
                if !y_stem.is_empty() && pred_with_suffix(y_stem, "ie") {
                    return true;
                }
            }
        }
    }
    if let Some(stem) = word.strip_suffix("ed") {
        if stem.len() >= 2 {
            if pred(stem) || pred_with_suffix(stem, "e") {
                return true;
            }
            let b = stem.as_bytes();
            if b.len() >= 3
                && b[b.len() - 1] == b[b.len() - 2]
                && is_ascii_consonant(b[b.len() - 1])
                && pred(&stem[..stem.len() - 1])
            {
                return true;
            }
        }
    }
    if let Some(stem) = word.strip_suffix("es") {
        if stem.len() >= 2 && pred(stem) {
            return true;
        }
    }
    if let Some(stem) = word.strip_suffix('s') {
        if stem.len() >= 2 && !stem.ends_with('s') && pred(stem) {
            return true;
        }
    }
    false
}

const PREP_TO_VERBS: &[&str] = &[
    "adapt", "adhere", "appeal", "append", "apply", "belong", "cater", "commit", "compare",
    "conform", "connect", "contribute", "correspond", "default", "deploy", "link", "listen",
    "migrate", "object", "point", "push", "react", "refer", "relate", "reply", "respond", "revert",
    "speak", "stick", "subscribe", "switch", "talk", "upgrade",
];

const PREP_OF_HEADS: &[&str] = &[
    "afraid", "approve", "aware", "boast", "brag", "capable", "complain", "consist", "dispose",
    "dream", "fond", "full", "hear", "know", "make", "out", "proud", "remind", "rid", "short",
    "speak", "sure", "talk", "think", "tired",
];

const PREP_WITH_VERBS: &[&str] = &[
    "agree", "align", "build", "chat", "check", "collaborate", "collide", "come", "compare",
    "comply", "conflict", "connect", "cope", "correspond", "deal", "disagree", "end", "experiment",
    "fight", "go", "help", "integrate", "interact", "live", "meet", "mess", "negotiate", "overlap",
    "pair", "partner", "play", "run", "ship", "side", "speak", "start", "stick", "struggle",
    "sync", "talk", "test", "tinker", "work",
];

const PREP_ABOUT_VERBS: &[&str] = &[
    "agree", "argue", "ask", "brag", "care", "chat", "complain", "debate", "disagree", "dream",
    "email", "forget", "hear", "joke", "know", "learn", "lie", "message", "note", "post", "read",
    "speak", "talk", "think", "wonder", "worry", "write",
];

const PREP_FOR_VERBS: &[&str] = &[
    "account", "aim", "apply", "ask", "build", "call", "care", "check", "come", "design", "fall",
    "fight", "go", "hope", "look", "optimize", "pay", "plan", "prepare", "register", "root", "run",
    "search", "settle", "sign", "solve", "stand", "test", "vote", "wait", "watch", "wish", "work",
];

const PREP_AT_VERBS: &[&str] = &[
    "aim", "arrive", "eat", "glance", "guess", "hint", "laugh", "live", "look", "point", "shoot",
    "shop", "smile", "stare", "stay", "stop", "work",
];

const PREP_FROM_VERBS: &[&str] = &[
    "benefit", "borrow", "branch", "clone", "come", "copy", "derive", "detach", "differ",
    "disconnect", "diverge", "escape", "fetch", "fork", "hear", "import", "inherit", "learn",
    "load", "merge", "migrate", "originate", "pull", "read", "recover", "start", "steal", "stem",
    "switch", "unsubscribe",
];

const PREP_ON_VERBS: &[&str] = &[
    "act", "agree", "align", "bank", "base", "bet", "build", "call", "capitalize", "carry",
    "check", "click", "comment", "count", "crash", "decide", "depend", "deploy", "draw",
    "elaborate", "expand", "fail", "feed", "focus", "go", "hang", "hold", "hook", "insist",
    "iterate", "keep", "land", "live", "log", "move", "operate", "pass", "plan", "reflect", "rely",
    "run", "settle", "sign", "sit", "sleep", "stand", "stay", "switch", "test", "touch", "train",
    "turn", "work",
];

const PREP_IN_VERBS: &[&str] = &[
    "believe", "belong", "chat", "check", "come", "contain", "deploy", "drop", "embed", "engage",
    "fill", "fit", "go", "include", "install", "invest", "jump", "land", "live", "log", "meet",
    "merge", "move", "opt", "participate", "plug", "put", "read", "result", "run", "save", "ship",
    "sign", "sit", "sleep", "specialize", "stand", "stay", "step", "store", "succeed", "talk",
    "tap", "test", "tune", "work", "wrap", "write",
];

fn is_prepositional_to_verb(word: &str) -> bool {
    matches_verb_lemma(word, |w| PREP_TO_VERBS.contains(&w))
}

fn is_prepositional_of_head(word: &str) -> bool {
    matches_verb_lemma(word, |w| PREP_OF_HEADS.contains(&w))
}

fn is_relative_clause_stranded_prep_verb(word: &str, prep: &str) -> bool {
    let table = match prep {
        "to" => PREP_TO_VERBS,
        "of" => PREP_OF_HEADS,
        "with" => PREP_WITH_VERBS,
        "about" => PREP_ABOUT_VERBS,
        "for" => PREP_FOR_VERBS,
        "at" => PREP_AT_VERBS,
        "from" => PREP_FROM_VERBS,
        "on" => PREP_ON_VERBS,
        "in" => PREP_IN_VERBS,
        _ => return false,
    };
    matches_verb_lemma(word, |w| table.contains(&w))
}

fn is_subject_copula_contraction(word: &str) -> bool {
    matches!(
        word,
        "i'm" | "im" | "we're" | "you're" | "youre" | "they're" | "theyre" | "it's" | "he's"
            | "she's" | "that's" | "there's"
    )
}

fn is_copula_or_contraction(word: &str) -> bool {
    is_subject_copula_contraction(word)
        || matches!(word, "is" | "are" | "was" | "were" | "be" | "been" | "being" | "its")
}

fn is_determiner(word: &str) -> bool {
    matches!(
        word,
        "a" | "an" | "the" | "this" | "that" | "these" | "those" | "some" | "any" | "no"
            | "every" | "each" | "my" | "your" | "our" | "their" | "his" | "her" | "its"
            | "another" | "other" | "such" | "many" | "few" | "several" | "more" | "most" | "all"
            | "both"
    )
}

fn is_dangling_func_word(word: &str) -> bool {
    matches!(
        word,
        "the" | "a" | "an" | "my" | "your" | "our" | "their" | "his" | "her" | "to" | "and"
            | "or" | "but" | "if" | "of" | "for" | "with" | "in" | "on" | "at" | "from" | "about"
            | "can" | "could" | "would" | "should" | "will" | "may" | "might" | "must" | "do"
            | "does" | "did" | "not" | "just" | "very"
    )
}

fn is_relative_subject_starter(word: &str) -> bool {
    is_subject_copula_contraction(word)
        || matches!(
            word,
            "i" | "we" | "you" | "they" | "he" | "she" | "it" | "this" | "i've" | "we've"
                | "you've" | "they've" | "i'd" | "we'd" | "you'd" | "they'd" | "i'll" | "we'll"
                | "you'll" | "they'll" | "people" | "users" | "others" | "anyone" | "someone"
                | "everyone" | "nobody" | "devs" | "developers" | "folks" | "teams" | "clients"
                | "apps" | "agents"
        )
}

/// Checks that the tokens between an explicit relativizer (`that`/`which`/`who`) and a trailing
/// preposition form an object-relative or passive-relative body (e.g. `we're`, `we talked`,
/// `our app relies`, `was talked`, `other people can work on and contribute`), rather than an
/// active subject-relative (`crashes`, `logged in`) or demonstrative determiner (`file`).
fn is_object_or_passive_relative_body(rel_body: &[String]) -> bool {
    match rel_body {
        [] => false,
        [only] => is_subject_copula_contraction(only.as_str()) || only == "were",
        [first, ..] => {
            let f = first.as_str();
            is_relative_subject_starter(f)
                || is_determiner(f)
                || matches!(
                    f,
                    "is" | "are" | "was" | "were" | "be" | "been" | "being" | "get" | "gets" | "got"
                )
        }
    }
}

fn is_complementizer_trigger(word: &str) -> bool {
    const COMP_ADJS_AND_PARTICLES: &[&str] = &[
        "sure", "clear", "true", "possible", "likely", "aware", "certain", "glad", "sorry",
        "afraid", "so", "such", "now", "given", "except", "order",
    ];
    const COMP_VERBS: &[&str] = &[
        "ask", "assume", "believe", "check", "confirm", "ensure", "feel", "guarantee", "guess",
        "hope", "know", "mean", "notice", "provide", "realize", "say", "see", "tell", "think",
        "verify", "worry",
    ];
    COMP_ADJS_AND_PARTICLES.contains(&word) || matches_verb_lemma(word, |w| COMP_VERBS.contains(&w))
}

fn is_non_antecedent_word(word: &str) -> bool {
    is_complementizer_trigger(word)
        || matches!(
            word,
            "want"
                | "need"
                | "try"
                | "trying"
                | "make"
                | "if"
                | "whether"
                | "that"
                | "because"
                | "since"
                | "although"
                | "while"
                | "when"
                | "where"
                | "how"
                | "why"
                | "unless"
                | "until"
                | "and"
                | "or"
                | "but"
                | "to"
                | "for"
                | "of"
                | "in"
                | "on"
                | "at"
                | "with"
                | "from"
                | "about"
                | "into"
                | "onto"
                | "by"
                | "as"
                | "like"
                | "than"
                | "the"
                | "a"
                | "an"
                | "my"
                | "your"
                | "our"
                | "their"
                | "his"
                | "her"
                | "its"
                | "me"
                | "you"
                | "us"
                | "him"
                | "them"
                | "is"
                | "are"
                | "was"
                | "were"
                | "be"
                | "been"
                | "being"
                | "have"
                | "has"
                | "had"
                | "do"
                | "does"
                | "did"
                | "can"
                | "could"
                | "would"
                | "should"
                | "will"
                | "may"
                | "might"
                | "must"
                | "just"
                | "very"
                | "really"
                | "also"
                | "still"
                | "not"
                | "don't"
                | "doesn't"
                | "didn't"
                | "can't"
                | "won't"
                | "going"
                | "supposed"
                | "able"
                | "ready"
                | "easy"
                | "hard"
                | "good"
                | "bad"
                | "show"
                | "give"
                | "let"
                | "let's"
                | "lets"
                | "please"
        )
}

fn has_contact_relative_antecedent(final_sentence: &[String], rel_start: usize) -> bool {
    if rel_start == 0 {
        return false;
    }
    let head = final_sentence[rel_start - 1].as_str();
    if is_non_antecedent_word(head) {
        return false;
    }
    if matches!(
        head,
        "something"
            | "anything"
            | "everything"
            | "nothing"
            | "someone"
            | "anyone"
            | "everyone"
            | "one"
            | "ones"
            | "stuff"
            | "things"
            | "people"
    ) {
        return true;
    }
    let search_start = rel_start.saturating_sub(4);
    final_sentence[search_start..(rel_start - 1)]
        .iter()
        .any(|w| is_determiner(w.as_str()))
}

fn is_vp_ellipsis_to_ending(final_sentence: &[String]) -> bool {
    let n = final_sentence.len();
    if n < 6 {
        return false;
    }
    let last = final_sentence[n - 1].as_str();
    let prev = final_sentence[n - 2].as_str();
    if last != "to" {
        return false;
    }
    let is_vp_head = matches!(
        prev,
        "have"
            | "has"
            | "had"
            | "able"
            | "ready"
            | "supposed"
            | "allowed"
            | "meant"
            | "expected"
            | "used"
    ) || matches_verb_lemma(prev, |w| {
        matches!(
            w,
            "want" | "need" | "like" | "try" | "decide" | "choose" | "plan"
        )
    });
    if !is_vp_head {
        return false;
    }
    let min_sub = n.saturating_sub(6).max(3);
    let max_sub = n.saturating_sub(3);
    (min_sub..=max_sub).any(|sub_pos| {
        let sub = final_sentence[sub_pos].as_str();
        // Interrogative/epistemic complement "if" ("Can you check if we need to...",
        // "Let's see if we have to...", "Figure out if we're supposed to...") is typically
        // an incomplete infinitive awaiting its complement verb, NOT VP-ellipsis.
        if sub == "if"
            && sub_pos > 0
            && (final_sentence[sub_pos - 1] == "out"
                || matches_verb_lemma(final_sentence[sub_pos - 1].as_str(), |w| {
                    matches!(
                        w,
                        "check"
                            | "see"
                            | "know"
                            | "ask"
                            | "wonder"
                            | "verify"
                            | "test"
                            | "confirm"
                            | "determine"
                    )
                }))
        {
            return false;
        }
        matches!(
            sub,
            "when"
                | "whenever"
                | "if"
                | "unless"
                | "until"
                | "because"
                | "before"
                | "after"
                | "as"
                | "than"
                | "wherever"
        )
    })
}

fn is_clause_introducer_before_subject(word: &str) -> bool {
    DISCOURSE_PREFIXES.contains(&word)
        || is_complementizer_trigger(word)
        || matches!(
            word,
            "can" | "could"
                | "would"
                | "will"
                | "should"
                | "may"
                | "might"
                | "must"
                | "do"
                | "does"
                | "did"
                | "is"
                | "are"
                | "was"
                | "were"
                | "has"
                | "have"
                | "had"
                | "don't"
                | "doesn't"
                | "didn't"
                | "can't"
                | "won't"
                | "wouldn't"
                | "shouldn't"
                | "couldn't"
                | "isn't"
                | "aren't"
                | "wasn't"
                | "weren't"
                | "hasn't"
                | "haven't"
                | "if"
                | "whether"
                | "because"
                | "since"
                | "although"
                | "though"
                | "while"
                | "when"
                | "where"
                | "unless"
                | "until"
                | "before"
                | "after"
                | "that"
                | "and"
                | "or"
                | "but"
                | "no"
                | "wait"
                | "maybe"
                | "perhaps"
                | "probably"
                | "ideally"
                | "otherwise"
                | "basically"
                | "honestly"
                | "usually"
                | "normally"
                | "sometimes"
                | "always"
                | "never"
        )
        || matches_verb_lemma(word, |w| {
            matches!(w, "let" | "make" | "help" | "watch" | "hear")
        })
}

/// Returns `true` when an epistemic/propositional verb immediately before trailing `"that"`
/// takes `"that"` as a complete demonstrative-pronoun direct object rather than introducing
/// an unfinished clausal complement (`V + CP["that" ...]`).
///
/// Dual-subcategorization verbs (`know`, `believe`, `mean`, `notice`, `realize`, `feel`,
/// `guarantee`) take bare demonstrative `"that"` as a complete object in four structural
/// environments:
/// 1. Explicit question termination (`?`): `"Should the AGENTS.md file know that?"`,
///    `"Did you know that?"`, `"Can you believe that?"`.
/// 2. Direct negation or retrospective `"already"` governing `V`: `"I didn't know that"`,
///    `"It doesn't know that"`, `"I didn't mean that"`, `"You already know that"`.
/// 3. Wh-questions (`how`/`why`/`who`) governing `V`: `"How would the agent know that"`,
///    `"Why would anyone believe that"`, `"Who knew that"`.
/// 4. Subject-auxiliary inversion (`[aux] + [subject NP] + ... + V + "that"`):
///    `"Should the AGENTS.md file know that"`, `"Does the config know that"`,
///    `"Can we guarantee that"`, `"Should Claude know that"`.
///
/// Predominantly clausal verbs (`think`, `guess`) stay guarded except in `"why"`/`"who"`
/// questions or emphatic `?` questions (`"Do you really think that?"`), and inanimate
/// `"this/that/it mean that"` entailment frames (`"Does that mean that..."`) stay incomplete.
/// Noun-homonym NP antecedents (`"the notice that"`, `"a guarantee that"`) are filtered by
/// Section 4 of `is_incomplete_trailing_that` when this function lets execution fall through.
fn is_complete_epistemic_demonstrative_that(
    clause: &[String],
    prev: &str,
    ends_question: bool,
) -> bool {
    let n = clause.len();
    if n < 3 {
        return false;
    }
    let prefix = &clause[..n - 2];

    let is_strong_np_verb = matches_verb_lemma(prev, |w| {
        matches!(
            w,
            "know" | "believe" | "mean" | "notice" | "realize" | "feel" | "guarantee"
        )
    });
    let is_weak_epistemic_verb = matches_verb_lemma(prev, |w| matches!(w, "think" | "guess"));
    if !is_strong_np_verb && !is_weak_epistemic_verb {
        return false;
    }

    // Search a bounded local window before `V` so unpunctuated multi-sentence streaming
    // transcripts (e.g. "...picked up Should the AGENTS.md file know that") still recognize
    // the governing clause structure of the final sentence.
    let local_start = prefix.len().saturating_sub(7);
    let local = &prefix[local_start..];
    let last_prefix = local.last().map(|s| s.as_str()).unwrap_or("");

    // Guard against noun homonyms (`guarantee`, `notice`, `feel`, `mean`/`means`/`meaning`)
    // functioning as the head of a determiner-headed object NP before relativizer `"that"`
    // (e.g. "Is there a guarantee that", "Did you see the notice that",
    // "Does it have a strong guarantee that?").
    let is_noun_homonym_epistemic = matches_verb_lemma(prev, |w| {
        matches!(w, "guarantee" | "notice" | "feel" | "mean")
    });
    if is_noun_homonym_epistemic {
        if is_determiner(last_prefix) {
            return false;
        }
        if local.len() >= 2 && is_determiner(local[local.len() - 2].as_str()) {
            let before_det = local
                .len()
                .checked_sub(3)
                .map(|idx| local[idx].as_str());
            let det_starts_subject_after_aux = match before_det {
                None => true,
                Some("have" | "has" | "had") => {
                    // Clause-initial "Have the users ..." is an auxiliary; after a subject
                    // ("Does it have a strong guarantee that") it is a transitive main verb.
                    local.len() == 3 && local_start == 0
                }
                Some(w) => is_clause_introducer_before_subject(w),
            };
            if !det_starts_subject_after_aux {
                return false;
            }
        }
    }

    // Inanimate/propositional subject + "mean that" ("Does that mean that...",
    // "Does this mean that...", "Would it mean that...") is an entailment complementizer,
    // never a demonstrative pronoun object.
    if matches_verb_lemma(prev, |w| w == "mean")
        && matches!(last_prefix, "this" | "that" | "it")
    {
        return false;
    }

    let is_clause_boundary = |w: &str| {
        matches!(
            w,
            "because"
                | "since"
                | "so"
                | "and"
                | "but"
                | "or"
                | "although"
                | "though"
                | "while"
                | "when"
                | "where"
                | "unless"
                | "until"
                | "that"
                | "if"
                | "whether"
                | "then"
        )
    };

    // 1. Explicit terminal `?`.
    if ends_question {
        if is_strong_np_verb {
            return true;
        }
        if is_weak_epistemic_verb
            && local.iter().any(|w| {
                matches!(
                    w.as_str(),
                    "really" | "actually" | "seriously" | "honestly" | "truly" | "ever"
                )
            })
        {
            return true;
        }
    }

    // 2. Direct negation or retrospective `"already"` immediately governing a strong NP-object verb.
    if is_strong_np_verb {
        let is_neg_or_already = |w: &str| {
            matches!(
                w,
                "not"
                    | "never"
                    | "don't"
                    | "doesn't"
                    | "didn't"
                    | "can't"
                    | "cannot"
                    | "couldn't"
                    | "won't"
                    | "wouldn't"
                    | "shouldn't"
                    | "haven't"
                    | "hasn't"
                    | "hadn't"
                    | "nobody"
                    | "already"
            )
        };
        let prev_prefix = local
            .len()
            .checked_sub(2)
            .map(|i| local[i].as_str())
            .unwrap_or("");
        if is_neg_or_already(last_prefix)
            || (is_neg_or_already(prev_prefix)
                && matches!(
                    last_prefix,
                    "even"
                        | "really"
                        | "actually"
                        | "fully"
                        | "truly"
                        | "quite"
                        | "necessarily"
                        | "already"
                        | "still"
                        | "ever"
                        | "to"
                ))
        {
            return true;
        }
    }

    // 3. Wh-question (`how`/`why`/`who`) governing `V` without an intervening clause boundary.
    if let Some(wh_pos) = local
        .iter()
        .rposition(|w| matches!(w.as_str(), "how" | "why" | "who"))
    {
        let wh = local[wh_pos].as_str();
        let span = &local[wh_pos + 1..];
        if !span.iter().any(|w| is_clause_boundary(w.as_str())) {
            if is_strong_np_verb {
                return true;
            }
            if is_weak_epistemic_verb && matches!(wh, "why" | "who") {
                return true;
            }
        }
    }

    // 4. Subject-auxiliary inversion (`[aux] + [subject NP] + ... + V + "that"`) governing a
    //    strong NP-object verb. In English SVO order, a subject pronoun or determiner-headed NP
    //    between an auxiliary and its base verb is unambiguously an inverted question, whereas
    //    declarative modals ("We should probably know that", "We will need to know that") place
    //    only adverbs or auxiliary/infinitive verbs between `aux` and `V`.
    if is_strong_np_verb {
        for (i, tok) in local.iter().enumerate() {
            let is_inv_aux = matches!(
                tok.as_str(),
                "should"
                    | "shouldn't"
                    | "does"
                    | "doesn't"
                    | "did"
                    | "didn't"
                    | "do"
                    | "don't"
                    | "can"
                    | "can't"
                    | "could"
                    | "couldn't"
                    | "would"
                    | "wouldn't"
                    | "will"
                    | "won't"
            );
            if !is_inv_aux {
                continue;
            }
            let between = &local[i + 1..];
            if between.is_empty() || between.len() > 5 {
                continue;
            }
            if between.iter().any(|w| is_clause_boundary(w.as_str())) {
                continue;
            }
            // Reject run-on finite clauses after transitive main-verb `do`/`did`
            // (e.g. "I did this I know that") where a fresh nominative pronoun starts a new clause,
            // and reject a second determiner-headed NP between `aux` and `V` (e.g. "Does it have
            // a strong guarantee that" where `V` is actually the head noun of an object NP).
            if between[1..].iter().any(|w| {
                matches!(w.as_str(), "i" | "we" | "he" | "she" | "they")
                    || is_determiner(w.as_str())
            }) {
                continue;
            }
            let after_tok = between[0].as_str();
            let after_is_subject_pronoun_or_det = matches!(
                after_tok,
                "i" | "we"
                    | "you"
                    | "they"
                    | "he"
                    | "she"
                    | "it"
                    | "this"
                    | "that"
                    | "these"
                    | "those"
                    | "anyone"
                    | "anybody"
                    | "everyone"
                    | "everybody"
                    | "someone"
                    | "somebody"
                    | "people"
                    | "users"
                    | "agents"
                    | "the"
                    | "a"
                    | "an"
                    | "my"
                    | "your"
                    | "our"
                    | "their"
                    | "his"
                    | "her"
                    | "its"
                    | "each"
                    | "every"
                    | "both"
                    | "all"
                    | "other"
            );
            let aux_at_clause_start = (local_start + i) == 0
                || local
                    .get(i.wrapping_sub(1))
                    .is_some_and(|prev_w| DISCOURSE_PREFIXES.contains(&prev_w.as_str()));
            let after_is_non_subject_modifier = matches!(
                after_tok,
                "not"
                    | "never"
                    | "probably"
                    | "possibly"
                    | "definitely"
                    | "certainly"
                    | "likely"
                    | "maybe"
                    | "perhaps"
                    | "also"
                    | "still"
                    | "just"
                    | "only"
                    | "even"
                    | "really"
                    | "actually"
                    | "always"
                    | "usually"
                    | "normally"
                    | "sometimes"
                    | "barely"
                    | "hardly"
                    | "easily"
                    | "clearly"
                    | "obviously"
                    | "simply"
                    | "honestly"
                    | "be"
                    | "have"
                    | "need"
                    | "want"
                    | "try"
                    | "go"
                    | "going"
                    | "get"
                    | "to"
            );
            if after_is_subject_pronoun_or_det
                || (aux_at_clause_start && !after_is_non_subject_modifier)
            {
                return true;
            }
        }
    }

    false
}

/// Structurally distinguishes incomplete trailing `"that"` (subordinator, complementizer,
/// phrasal-particle determiner, or relativizer after an NP antecedent) from complete
/// demonstrative-pronoun `"that"` (e.g. `"Can we change that?"`, `"Explain that"`,
/// `"Is there a shortcut for that?"`, `"Does the button change that?"`,
/// `"Should the AGENTS.md file know that?"`).
fn is_incomplete_trailing_that(clause: &[String], ends_question: bool) -> bool {
    let n = clause.len();
    if n < 2 {
        return true;
    }
    let prev = clause[n - 2].as_str();

    // 1. Subordinators: "so that", "such that", "now that", "given that", "in order that", etc.
    if matches!(
        prev,
        "so" | "such" | "now" | "given" | "assuming" | "provided" | "except"
    ) || (prev == "order" && n >= 3 && clause[n - 3] == "in")
    {
        return true;
    }

    // 2. Complementizer adjectives and epistemic/propositional verbs (across all inflections).
    //    Complementizer adjectives and clausal-only verbs ("hope", "wish", "ensure") never take
    //    bare demonstrative `"that"` as a direct object. Dual-subcategorization verbs (`know`,
    //    `believe`, `mean`, `notice`, `realize`, `feel`, `guarantee`, and narrower `think`/`guess`)
    //    are allowed to fall through to Section 4's NP-antecedent guard when used in an
    //    interrogative, negated, or retrospective demonstrative-object frame.
    let is_complementizer_adj = matches!(
        prev,
        "sure" | "clear"
            | "true"
            | "possible"
            | "likely"
            | "aware"
            | "certain"
            | "glad"
            | "sorry"
            | "afraid"
            | "worried"
    );
    let is_strict_complementizer_verb =
        matches_verb_lemma(prev, |w| matches!(w, "hope" | "wish" | "ensure"));
    let is_dual_epistemic_verb = matches_verb_lemma(prev, |w| {
        matches!(
            w,
            "think"
                | "know"
                | "believe"
                | "feel"
                | "guess"
                | "realize"
                | "notice"
                | "mean"
                | "guarantee"
        )
    });
    if is_complementizer_adj
        || is_strict_complementizer_verb
        || (is_dual_epistemic_verb
            && !is_complete_epistemic_demonstrative_that(clause, prev, ends_question))
    {
        return true;
    }

    // 3. Phrasal-verb particle before demonstrative determiner ("Check out that", "Pick up that").
    if matches!(prev, "out" | "up" | "down" | "off" | "away" | "back") {
        return true;
    }

    // 4. Relativizer "that" after an NP antecedent: never fires when `prev` is a preposition,
    //    conjunction, negation, or copula ("shortcut for that", "point of that", "not that").
    let prev_is_preposition_or_func = matches!(
        prev,
        "to" | "of"
            | "for"
            | "with"
            | "in"
            | "on"
            | "at"
            | "about"
            | "from"
            | "by"
            | "into"
            | "onto"
            | "like"
            | "as"
            | "than"
            | "before"
            | "after"
            | "over"
            | "under"
            | "through"
            | "against"
            | "without"
            | "around"
            | "between"
            | "behind"
            | "beyond"
            | "near"
            | "past"
            | "since"
            | "until"
            | "toward"
            | "towards"
            | "across"
            | "along"
            | "among"
            | "despite"
            | "during"
            | "inside"
            | "outside"
            | "within"
            | "and"
            | "or"
            | "but"
            | "not"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
    );
    if prev_is_preposition_or_func {
        return false;
    }

    // 4a. Bare indefinite/antecedent pronouns (cannot act as transitive verbs before "that").
    if matches!(
        prev,
        "something" | "anything" | "everything" | "nothing" | "one" | "ones" | "stuff" | "things"
    ) {
        return true;
    }
    if matches!(
        prev,
        "someone" | "anyone" | "everyone" | "somebody" | "anybody" | "everybody" | "nobody"
            | "people"
    ) {
        let preceded_by_ditransitive = n >= 3
            && matches_verb_lemma(clause[n - 3].as_str(), |w| {
                matches!(
                    w,
                    "tell" | "ask" | "give" | "send" | "show" | "teach" | "offer" | "hand"
                        | "pass" | "owe"
                )
            });
        return !preceded_by_ditransitive;
    }

    // 4b. Determiner-headed 2-word NP antecedent `[det, noun, "that"]` ("the parser that",
    //     "a change that", "my code that", "this bug that").
    //     Strict non-pronominal determiners cannot be bare pronoun subjects before a verb,
    //     while pronominal determiners ("this"/"that"/"these"/...) are only NP heads when not
    //     in subject position (so "This fixes that" / "Does this change that?" stay complete).
    if n >= 3 {
        let det = clause[n - 3].as_str();
        let is_strict_det = matches!(
            det,
            "a" | "an" | "the" | "my" | "your" | "our" | "their" | "his" | "its" | "every"
        ) || (det == "no" && n >= 4);
        if is_strict_det {
            return true;
        }
        let is_pronominal_det = matches!(
            det,
            "this" | "that" | "these" | "those" | "some" | "any" | "each" | "another" | "other"
                | "her"
        );
        if is_pronominal_det && n >= 4 && !is_clause_introducer_before_subject(clause[n - 4].as_str())
        {
            return true;
        }
    }

    // 4c. Determiner-headed 3-word NP antecedent `[det, adj, noun, "that"]` in object/PP position
    //     ("Let's fix the custom parser that", "We need a better way that").
    //     Requires `n >= 5` and a non-clause-introducer before `det` so subject-NP clauses
    //     ("The button changes that", "Does the button change that?", "Actually the script fixes
    //     that", "Let the user change that") remain complete.
    if n >= 5 {
        let det = clause[n - 4].as_str();
        let is_strict_det = matches!(
            det,
            "a" | "an" | "the" | "my" | "your" | "our" | "their" | "his" | "its" | "every" | "no"
        );
        if is_strict_det && !is_clause_introducer_before_subject(clause[n - 5].as_str()) {
            return true;
        }
    }

    false
}

/// Returns `true` when trailing `"before"` functions as a complete retrospective temporal
/// adverb (or comparative/prepositional closure) rather than a hanging temporal subordinator
/// or preposition awaiting an event/NP (`"Let's run the tests before"`, `"We should check
/// the logs before"`, `"It crashed right before"`).
///
/// English `"before"` is a complete sentence-final adverb in two structural environments:
/// 1. **Comparative / prepositional closure**: immediately preceded by `"than"`, `"like"`,
///    `"as"`, `"from"`, or `[compared|comparing|compare|prior|relative|similar|back|close, "to"]`
///    (e.g. `"faster than before."`, `"just like before."`, `"compared to before."`).
/// 2. **Retrospective / experiential clause**: the clause establishes past, perfect, or
///    experiential temporal reference (finite past auxiliary/copula, experiential adverb,
///    unambiguous irregular past/participle verb, or regular `-ed` past/participle verb)
///    without a degree/measure modifier directly preceding `"before"` (`"right before"`,
///    `"minutes before"`), without a prenominal determiner turning the participle into an
///    NP adjective (`"the updated config before"`, `"the broken test before"`), and without
///    a prospective/irrealis modal appearing after the last past marker (`"I said we should
///    check the logs before"`).
fn is_complete_adverbial_before(clause: &[String]) -> bool {
    let n = clause.len();
    if n < 2 {
        return false;
    }

    let prev = clause[n - 2].as_str();

    // 1. Direct degree or temporal-measure modifiers immediately preceding "before"
    //    strongly project a following event/NP ("It crashed right before [the release]",
    //    "It failed minutes before [launch]", "not long before [that]").
    if matches!(
        prev,
        "right"
            | "just"
            | "shortly"
            | "immediately"
            | "long"
            | "soon"
            | "seconds"
            | "minutes"
            | "hours"
            | "days"
            | "weeks"
            | "months"
            | "years"
            | "even"
            | "well"
    ) {
        return false;
    }

    // 2. Comparative & prepositional nominalizations of "before":
    //    "faster than before", "just like before", "same as before", "from before",
    //    "compared to before", "go back to before".
    if matches!(prev, "than" | "like" | "as" | "from") {
        return true;
    }
    if n >= 3
        && prev == "to"
        && matches!(
            clause[n - 3].as_str(),
            "compared"
                | "comparing"
                | "compare"
                | "prior"
                | "relative"
                | "similar"
                | "back"
                | "close"
        )
    {
        return true;
    }

    // 3. Retrospective / experiential clause tense check across words preceding "before".
    let prefix = &clause[..n - 1];
    let mut last_past_idx: Option<usize> = None;

    for (i, token) in prefix.iter().enumerate() {
        let w = token.as_str();
        let next = prefix.get(i + 1).map(|s| s.as_str());
        let preceded_by_det = i > 0
            && matches!(
                prefix[i - 1].as_str(),
                "a" | "an"
                    | "the"
                    | "my"
                    | "your"
                    | "our"
                    | "their"
                    | "his"
                    | "her"
                    | "its"
                    | "every"
                    | "each"
                    | "some"
                    | "any"
                    | "no"
            );

        // Past-tense auxiliaries/copulas & experiential adverbs.
        // Exclude bare "have"/"has" (possessive "We have a meeting before" and deontic
        // "We have to test this before") — genuine present-perfect clauses carry a past
        // participle or experiential adverb ("Have we seen this before?", "I've never...").
        // Exclude deontic "had to" ("We had to stop before [merging]").
        let is_past_aux_or_adv = matches!(
            w,
            "was"
                | "were"
                | "wasn't"
                | "weren't"
                | "did"
                | "didn't"
                | "hadn't"
                | "never"
                | "ever"
                | "already"
                | "previously"
                | "earlier"
                | "formerly"
                | "once"
        ) || (w == "had" && next != Some("to"));

        if is_past_aux_or_adv {
            last_past_idx = Some(i);
            continue;
        }

        // Prenominal determiner + participle ("the broken test", "the updated config",
        // "my approved PR") is an NP modifier rather than a past-tense clause predicate.
        if preceded_by_det {
            continue;
        }

        // Prospective / deontic past verbs taking an infinitive complement ("I wanted to
        // verify this before", "We needed to check this before", "I forgot to save before")
        // frequently introduce a hanging temporal subordinator.
        if next == Some("to")
            && matches!(
                w,
                "wanted"
                    | "needed"
                    | "planned"
                    | "expected"
                    | "supposed"
                    | "intended"
                    | "meant"
                    | "forgot"
            )
        {
            continue;
        }

        // Unambiguous irregular past-tense & past-participle verbs (omitting base/imperative
        // homographs like "let", "set", "put", "read", "cut", "hit", "run", "come").
        let is_irregular_past = matches!(
            w,
            "been"
                | "done"
                | "seen"
                | "saw"
                | "heard"
                | "said"
                | "told"
                | "made"
                | "built"
                | "wrote"
                | "written"
                | "ran"
                | "went"
                | "gone"
                | "came"
                | "got"
                | "gotten"
                | "took"
                | "taken"
                | "gave"
                | "given"
                | "found"
                | "known"
                | "knew"
                | "thought"
                | "felt"
                | "kept"
                | "left"
                | "met"
                | "paid"
                | "sent"
                | "shown"
                | "spoke"
                | "spoken"
                | "spent"
                | "stood"
                | "understood"
                | "won"
                | "lost"
                | "broke"
                | "broken"
                | "chosen"
                | "chose"
                | "driven"
                | "drove"
                | "eaten"
                | "ate"
                | "fallen"
                | "fell"
                | "forgotten"
                | "forgot"
                | "held"
                | "led"
                | "meant"
                | "proven"
                | "shook"
                | "shaken"
                | "slept"
                | "sold"
                | "taught"
                | "thrown"
                | "threw"
                | "worn"
                | "wore"
                | "caught"
                | "brought"
                | "bought"
                | "fought"
                | "stuck"
                | "struck"
                | "began"
                | "begun"
                | "flew"
                | "flown"
                | "grew"
                | "grown"
                | "drew"
                | "drawn"
        );

        let is_regular_past = w.len() >= 4
            && w.ends_with("ed")
            && !matches!(
                w,
                "need"
                    | "feed"
                    | "seed"
                    | "speed"
                    | "bleed"
                    | "breed"
                    | "heed"
                    | "weed"
                    | "steed"
                    | "creed"
                    | "greed"
                    | "proceed"
                    | "succeed"
                    | "exceed"
                    | "indeed"
                    | "shed"
                    | "sled"
                    | "embed"
                    | "hundred"
                    | "naked"
                    | "wicked"
                    | "sacred"
                    | "beloved"
                    | "hatred"
                    | "kindred"
            );

        if is_irregular_past || is_regular_past {
            last_past_idx = Some(i);
        }
    }

    let Some(past_idx) = last_past_idx else {
        return false;
    };

    // If a future/irrealis/deontic modal appears *after* the last past marker (e.g.,
    // "I said we should check the logs before", "He told me we need to test this before"),
    // the trailing clause is prospective rather than retrospective.
    let trailing = &prefix[past_idx + 1..];
    for (j, token) in trailing.iter().enumerate() {
        let w = token.as_str();
        let next = trailing.get(j + 1).map(|s| s.as_str());
        if matches!(
            w,
            "will"
                | "won't"
                | "would"
                | "wouldn't"
                | "should"
                | "shouldn't"
                | "must"
                | "shall"
                | "can"
                | "can't"
                | "cannot"
                | "could"
                | "couldn't"
                | "let's"
                | "need"
                | "needs"
                | "want"
                | "wants"
                | "wanna"
                | "going"
                | "gonna"
                | "plan"
                | "planning"
                | "gotta"
        ) || (matches!(w, "have" | "has") && next == Some("to"))
        {
            return false;
        }
    }

    true
}

fn is_valid_base_verb_predecessor(prev: &str, last: &str) -> bool {
    if !is_dangling_func_word(prev) {
        return true;
    }
    match last {
        "have" | "do" => matches!(
            prev,
            "can"
                | "could"
                | "would"
                | "should"
                | "will"
                | "may"
                | "might"
                | "must"
                | "do"
                | "does"
                | "did"
                | "to"
                | "not"
                | "just"
        ),
        "be" => matches!(
            prev,
            "can"
                | "could"
                | "would"
                | "should"
                | "will"
                | "may"
                | "might"
                | "must"
                | "to"
                | "not"
                | "just"
        ),
        "has" | "had" | "does" | "did" => prev == "just",
        _ => false,
    }
}

/// Checks that a nominal wh-clause ending in `[modal/aux/to/not] + [have|do|be]` has an explicit
/// grammatical subject (or valid bare wh-infinitive `"what to do"` / `"what to have"`), so
/// complete object/complement wh-clauses (`"what we can have"`, `"what are we going to do?"`,
/// `"what the options will be"`, `"what are some different tierings that we can have?"`) submit
/// cleanly while incomplete subject-wh clauses (`"what can have"`, `"which option can have"`,
/// `"what would be"`, `"what is going to be"`, `"what might not be"`) continue to Hold.
fn wh_clause_has_explicit_subject_before_aux(
    final_sentence: &[String],
    wh_pos: usize,
    aux_pos: usize,
    last: &str,
) -> bool {
    if aux_pos <= wh_pos || aux_pos >= final_sentence.len() {
        return false;
    }
    let prev = final_sentence[aux_pos].as_str();
    if !is_valid_base_verb_predecessor(prev, last) {
        return false;
    }
    if !is_dangling_func_word(prev) {
        return true;
    }
    let between = &final_sentence[(wh_pos + 1)..aux_pos];
    if prev == "to" {
        if between.is_empty() {
            return matches!(last, "do" | "have");
        }
        if matches!(
            between[0].as_str(),
            "is" | "are" | "was" | "were" | "seems" | "appears"
        ) && between.get(1).is_some_and(|w| {
            matches!(
                w.as_str(),
                "going"
                    | "supposed"
                    | "about"
                    | "likely"
                    | "able"
                    | "meant"
                    | "expected"
                    | "trying"
                    | "bound"
            )
        }) {
            return false;
        }
        return between
            .iter()
            .any(|w| is_relative_subject_starter(w.as_str()) || is_determiner(w.as_str()));
    }
    if between.is_empty() {
        return false;
    }
    if prev == "not" && between.len() < 2 {
        return false;
    }
    between
        .iter()
        .any(|w| is_relative_subject_starter(w.as_str()) || is_determiner(w.as_str()))
}

fn is_valid_relative_clause_opener(final_sentence: &[String], rel_pos: usize) -> bool {
    if rel_pos == 0 || rel_pos >= final_sentence.len() {
        return false;
    }
    if final_sentence[rel_pos] == "that" {
        let ant_head = final_sentence[rel_pos - 1].as_str();
        let nominalized_by_det = rel_pos >= 2
            && is_determiner(final_sentence[rel_pos - 2].as_str())
            && !matches!(ant_head, "so" | "now" | "such" | "except");
        nominalized_by_det || !is_non_antecedent_word(ant_head)
    } else {
        true
    }
}

fn is_active_object_relative_body(rel_body: &[String]) -> bool {
    match rel_body.first().map(|s| s.as_str()) {
        Some(f) => is_relative_subject_starter(f) || is_determiner(f),
        None => false,
    }
}

fn is_clause_initial_preposition_prefix(prefix: &[String]) -> bool {
    let mut i = 0usize;
    while i < prefix.len() && i < 2 && DISCOURSE_PREFIXES.contains(&prefix[i].as_str()) {
        i += 1;
    }
    let Some(first) = prefix.get(i).map(|s| s.as_str()) else {
        return false;
    };
    matches!(
        first,
        "in" | "on"
            | "at"
            | "for"
            | "with"
            | "from"
            | "to"
            | "by"
            | "of"
            | "during"
            | "after"
            | "before"
            | "under"
            | "over"
            | "into"
            | "onto"
            | "around"
            | "about"
            | "between"
            | "through"
            | "without"
    )
}

/// Returns true when `final_sentence[wh_pos..]` is a complete English degree wh-clause of the
/// form `"how" + <fronted degree adj/adv> + <subject NP> + <copula>` (e.g. `"how fast the local
/// server is"`, `"how many active workers there are"`, `"how accurate the new model was"`).
/// Rejects auxiliary-inverted `"how do/can/did ... is"` questions and nested complementizers
/// (`"how fast can we check if the build is"`) where the trailing copula still awaits a predicate.
fn is_degree_how_copula_clause(final_sentence: &[String], wh_pos: usize) -> bool {
    let n = final_sentence.len();
    let span = n.saturating_sub(wh_pos);
    if !(4..=10).contains(&span) {
        return false;
    }
    let degree_word = final_sentence[wh_pos + 1].as_str();
    if matches!(
        degree_word,
        "do" | "does"
            | "did"
            | "can"
            | "could"
            | "will"
            | "would"
            | "should"
            | "may"
            | "might"
            | "must"
            | "to"
            | "i"
            | "we"
            | "you"
            | "they"
            | "he"
            | "she"
            | "it"
            | "there"
            | "is"
            | "are"
            | "was"
            | "were"
            | "have"
            | "has"
            | "had"
            | "not"
            | "about"
    ) {
        return false;
    }
    // Subject NP between `"how <degree>"` and the trailing copula must contain no nested
    // finite auxiliary/modal or subordinator/complementizer.
    let subject_span = &final_sentence[(wh_pos + 2)..(n - 1)];
    !subject_span.is_empty()
        && !subject_span.iter().any(|w| {
            matches!(
                w.as_str(),
                "that"
                    | "if"
                    | "whether"
                    | "when"
                    | "while"
                    | "because"
                    | "before"
                    | "after"
                    | "until"
                    | "unless"
                    | "do"
                    | "does"
                    | "did"
                    | "can"
                    | "could"
                    | "will"
                    | "would"
                    | "should"
                    | "may"
                    | "might"
                    | "must"
                    | "is"
                    | "are"
                    | "was"
                    | "were"
                    | "have"
                    | "has"
                    | "had"
            )
        })
}

/// Detects a trailing determiner + bare prenominal modifier where the speaker paused before
/// naming the head noun (e.g. `"Do an analysis of the latest"`, `"Check the previous"`).
fn trailing_bare_modifier_score(
    final_sentence: &[String],
    ends_terminal_punct: bool,
) -> Option<f32> {
    let n = final_sentence.len();
    if n < 2 {
        return None;
    }
    let last = final_sentence[n - 1].as_str();
    let prev = final_sentence[n - 2].as_str();
    let is_det = matches!(
        prev,
        "the" | "a" | "an" | "this" | "that" | "these" | "those" | "my" | "your" | "our"
            | "their" | "its" | "each" | "every" | "some" | "any"
    );
    if !is_det {
        return None;
    }
    // Strictly prenominal adjectives that never stand alone as a finished NP after a determiner.
    if matches!(
        last,
        "current"
            | "existing"
            | "previous"
            | "recent"
            | "upcoming"
            | "new"
            | "old"
            | "main"
            | "entire"
            | "whole"
            | "full"
    ) {
        return Some(0.18);
    }
    // Genitive/locative bare superlatives & ordinals ("of the latest", "in the next",
    // "from the other"): hold cleanly when unpunctuated, give breathing room when punctuated,
    // while leaving nominalized "upgrade to the latest", "pull the latest", and "is this the latest?"
    // unaffected.
    if n >= 3
        && matches!(last, "latest" | "newest" | "oldest" | "next" | "other")
        && matches!(
            final_sentence[n - 3].as_str(),
            "of" | "in" | "on" | "from" | "for" | "about" | "with"
        )
    {
        return Some(if ends_terminal_punct { 0.42 } else { 0.18 });
    }
    None
}

/// Checks whether a trailing word from `AMBIGUOUS_TRAILING_WORDS` forms a genuinely complete
/// English clause ending (embedded/direct wh-clause stranding, phrasal verb particle, preference
/// predicate, or elliptical pro-form).
fn is_valid_ambiguous_ending(
    final_sentence: &[String],
    final_comma_clause: &[String],
    ends_question: bool,
    ends_terminal_punct: bool,
) -> bool {
    let n = final_sentence.len();
    if n < 2 {
        return false;
    }
    let last = final_sentence[n - 1].as_str();
    let prev = final_sentence[n - 2].as_str();

    // 1. Direct or embedded wh-clause stranding & predicate closure:
    //    e.g. "What am I looking at?", "...to see what the flow looks like.",
    //    "Can we envision what it would look like", "Check what the options are.",
    //    "See what it does.", "Tell me what this is about."
    let wh_match = final_sentence
        .iter()
        .rposition(|w| is_wh_word(w.as_str()))
        .map(|pos| (pos, final_sentence[pos].as_str(), n - pos));
    if let Some((wh_pos, wh_word, span)) = wh_match {
        // Conditional "what if ..." hypotheses ("What if the user is", "What if the server will")
        // are NEVER complete wh-predicate closures.
        let is_what_if = wh_word == "what"
            && wh_pos + 1 < n
            && final_sentence[wh_pos + 1].as_str() == "if";
        if !is_what_if && (3..=14).contains(&span) {
            let is_nominal_wh = matches!(
                wh_word,
                "what" | "who" | "whom" | "which" | "whatever" | "whoever" | "whichever"
            );
            if last == "to" {
                // Allow stranded "to" in nominal wh-questions ("Who are you talking to?"), never
                // infinitive tails ("What is the best way to", "Tell me how to").
                let is_infinitive_head = matches!(
                    prev,
                    "way"
                        | "able"
                        | "ready"
                        | "time"
                        | "plan"
                        | "have"
                        | "has"
                        | "had"
                        | "want"
                        | "need"
                        | "going"
                        | "trying"
                        | "used"
                        | "supposed"
                        | "likely"
                        | "ought"
                        | "how"
                        | "me"
                        | "you"
                        | "us"
                        | "him"
                        | "her"
                        | "them"
                );
                if is_nominal_wh
                    && !is_infinitive_head
                    && (ends_question || is_prepositional_to_verb(prev))
                {
                    return true;
                }
            } else if last == "of" {
                // "of" is only validly stranded in nominal wh-clauses after verb/adj heads
                // ("What are you thinking of?", "What is it made of?"), never after nouns like
                // "Where is the list of" or "When we deploy a new version of".
                if is_nominal_wh && is_prepositional_of_head(prev) {
                    return true;
                }
            } else if matches!(
                last,
                "at" | "for" | "about" | "with" | "from" | "in" | "on" | "like"
            ) {
                // Only nominal wh-words (and "where" with "from"/"at"/"in") can strand prepositions;
                // adverbial "how"/"why"/"when" cannot ("How do I fix the bug in", "Why is this failing with").
                // When "who"/"which" follows a noun antecedent ("The user who logged in with"),
                // defer to the relative-clause validator (1b) so active subject-relatives still Hold.
                let is_post_np_relativizer = matches!(wh_word, "who" | "which")
                    && wh_pos > 0
                    && !is_non_antecedent_word(final_sentence[wh_pos - 1].as_str());
                let where_ok = wh_word == "where" && matches!(last, "from" | "at" | "in");
                if !is_post_np_relativizer && (is_nominal_wh || where_ok) {
                    return true;
                }
            } else if matches!(
                last,
                "is" | "are"
                    | "was"
                    | "were"
                    | "be"
                    | "been"
                    | "do"
                    | "does"
                    | "did"
                    | "have"
                    | "has"
                    | "had"
                    | "can"
                    | "could"
                    | "will"
                    | "would"
                    | "should"
            ) {
                let is_copula = matches!(last, "is" | "are" | "was" | "were");
                // Nominal wh-clauses & "where" + copula ("Tell me where the bug is") close cleanly;
                // degree "how" + adj/adv + subject NP + copula ("benchmark how fast the local MCP
                // server is", "check how many active workers there are") also closes cleanly because
                // the predicate adjective/adverb is already fronted right after "how".
                // Other "how"/"why"/"when" clauses only close on short copula clauses ("Tell me
                // how it is"), never on long trailing modals ("How do we make sure the server will").
                let wh_aux_ok = is_nominal_wh
                    || (wh_word == "where" && is_copula)
                    || (is_copula && span <= 5)
                    || (wh_word == "how"
                        && is_copula
                        && is_degree_how_copula_clause(final_sentence, wh_pos));
                if wh_aux_ok
                    && (!is_dangling_func_word(prev)
                        || (is_nominal_wh
                            && matches!(last, "have" | "do" | "be")
                            && wh_clause_has_explicit_subject_before_aux(
                                final_sentence,
                                wh_pos,
                                n - 2,
                                last,
                            )))
                {
                    return true;
                }
            }
        }
    }

    let is_object_pronoun = matches!(
        prev,
        "it" | "that" | "this" | "them" | "me" | "us" | "him" | "her" | "one" | "ones"
    );

    // 1b. Relative clause with explicit relativizer ("that"/"which"/"who") + stranded preposition:
    //     e.g. "...only just the current page that we're on",
    //     "...some of these things that we talked about?",
    //     "...a project that people can contribute to",
    //     "...the file that I put it in",
    //     "...the issue that we opened a PR for?".
    //     Requires an object- or passive-relative clause body after a true NP relativizer so
    //     complementizers ("I think that we should talk about"), demonstratives ("check that file
    //     for"), active subject-relatives ("a bug that crashes on"), and infinitives of purpose
    //     ("a tool that people can use to") still Hold.
    if matches!(
        last,
        "to" | "of" | "at" | "for" | "about" | "with" | "from" | "in" | "on"
    ) {
        if let Some(rel_pos) = final_sentence
            .iter()
            .rposition(|w| matches!(w.as_str(), "that" | "which" | "who"))
        {
            let span = n - rel_pos;
            let rel_body = &final_sentence[(rel_pos + 1)..(n - 1)];
            let valid_relativizer = is_valid_relative_clause_opener(final_sentence, rel_pos);
            if (3..=10).contains(&span)
                && valid_relativizer
                && is_object_or_passive_relative_body(rel_body)
            {
                let stranded_ok = match last {
                    "to" => is_prepositional_to_verb(prev),
                    "of" => is_prepositional_of_head(prev),
                    _ => {
                        is_relative_clause_stranded_prep_verb(prev, last)
                            || is_copula_or_contraction(prev)
                            || (rel_body.len() >= 3 && is_object_pronoun)
                            || (last == "about"
                                && rel_body.len() >= 2
                                && !is_dangling_func_word(prev))
                            || (ends_terminal_punct
                                && rel_body.len() >= 2
                                && !is_dangling_func_word(prev))
                    }
                };
                if stranded_ok {
                    return true;
                }
            }
        }
    }

    // 1b-ii. Explicit object-relative clause ("that"/"which"/"who") closing on transitive
    //        `have`/`has`/`had` or `do`/`does`/`did`:
    //        e.g. "...what are some different tierings that we can have?",
    //        "Show me the options that we have", "List the tasks that we need to do".
    //        Requires a valid NP antecedent (rejecting complementizers like "I think that we can
    //        have") and an active subject body (rejecting subject-relatives like "a feature that
    //        can have").
    if matches!(last, "have" | "has" | "had" | "do" | "does" | "did") {
        if let Some(rel_pos) = final_sentence
            .iter()
            .rposition(|w| matches!(w.as_str(), "that" | "which" | "who"))
        {
            let span = n - rel_pos;
            let rel_body = &final_sentence[(rel_pos + 1)..(n - 1)];
            if (3..=10).contains(&span)
                && is_valid_relative_clause_opener(final_sentence, rel_pos)
                && is_active_object_relative_body(rel_body)
                && is_valid_base_verb_predecessor(prev, last)
            {
                return true;
            }
        }
    }

    // 1c-ii. Contact (zero-relative) object-relative clause closing on transitive
    //        `have`/`has`/`had` or `do`/`does`/`did`:
    //        e.g. "Show me the different tierings we can have", "List the tasks we need to do",
    //        "Check the tools we have".
    //        Excludes comma-separated or clause-initial fronted prepositional phrases
    //        ("In this file we have", "In this file, we can do").
    if n >= 5 && matches!(last, "have" | "has" | "had" | "do" | "does" | "did") {
        let min_start = n.saturating_sub(8).max(2);
        let max_start = n - 2;
        for rel_start in min_start..=max_start {
            let tok = final_sentence[rel_start].as_str();
            if !is_relative_subject_starter(tok) {
                continue;
            }
            if !final_comma_clause.is_empty() && final_comma_clause.len() <= n - rel_start {
                continue;
            }
            if is_clause_initial_preposition_prefix(&final_sentence[..rel_start]) {
                continue;
            }
            if has_contact_relative_antecedent(final_sentence, rel_start)
                && is_valid_base_verb_predecessor(prev, last)
            {
                return true;
            }
        }
    }

    // 1c. Contact (zero-relative) or infinitival relative clause + stranded preposition:
    //     e.g. "...an open source project other people can work on and contribute to",
    //     "...some of these things we talked about?", "Is this the page we're on?",
    //     "Is there a repo we can push to", "We need to find a server to connect to",
    //     "Is this the file I put it in?".
    //     Requires an antecedent NP before the relative subject/infinitive so direct incomplete
    //     clauses ("I want to contribute to", "How do we migrate to",
    //     "We need to make sure the app can connect to") still Hold.
    if n >= 5
        && matches!(
            last,
            "to" | "of" | "at" | "for" | "about" | "with" | "from" | "in" | "on"
        )
    {
        let min_start = n.saturating_sub(9).max(2);
        let max_start = n - 2;
        for rel_start in min_start..=max_start {
            let tok = final_sentence[rel_start].as_str();
            let body_len = (n - 1).saturating_sub(rel_start);
            let is_rel_starter = if rel_start == n - 2 {
                // Single-token subject+copula contraction before a pure preposition ("the page we're on").
                !matches!(last, "to" | "of") && is_subject_copula_contraction(tok)
            } else if tok == "to" {
                rel_start == n - 3 && is_relative_clause_stranded_prep_verb(prev, last)
            } else if tok == "other" {
                rel_start + 1 < n - 2
                    && matches!(
                        final_sentence[rel_start + 1].as_str(),
                        "people"
                            | "users"
                            | "devs"
                            | "developers"
                            | "folks"
                            | "teams"
                            | "agents"
                            | "apps"
                            | "ones"
                    )
            } else {
                is_relative_subject_starter(tok)
            };
            if !is_rel_starter {
                continue;
            }
            let tail_ok = match last {
                "to" => is_prepositional_to_verb(prev),
                "of" => is_prepositional_of_head(prev),
                _ => {
                    is_relative_clause_stranded_prep_verb(prev, last)
                        || is_copula_or_contraction(prev)
                        || (body_len >= 3 && is_object_pronoun)
                }
            };
            if tail_ok && has_contact_relative_antecedent(final_sentence, rel_start) {
                return true;
            }
        }
    }

    // 1d. Complete English VP-ellipsis ending in "to" inside a subordinate clause after an
    //     established main clause:
    //     e.g. "...so I can turn it off when I want to?", "You can skip that step if you want to",
    //     "Let's run it whenever we need to".
    if is_vp_ellipsis_to_ending(final_sentence) {
        return true;
    }

    // 2. Fronted-object preference verb + "like" ("whichever you like", "anything you'd like").
    if last == "like"
        && n >= 3
        && matches!(
            prev,
            "i" | "we"
                | "you"
                | "they"
                | "he"
                | "she"
                | "i'd"
                | "we'd"
                | "you'd"
                | "they'd"
                | "would"
                | "don't"
                | "doesn't"
                | "didn't"
        )
    {
        return true;
    }

    // 3. Intransitive & separable phrasal verb particles ("Sign in.", "Move on.", "Turn it on.",
    //    "What's going on?"). Transitive prepositional verbs ("focus on", "rely on", "depend on")
    //    require a wh-/relative gap above and intentionally Hold in bare clauses.
    if matches!(last, "in" | "on") {
        const PHRASAL_IN_VERBS: &[&str] = &[
            "blend", "cave", "check", "chime", "chip", "come", "dial", "dig", "dive", "drop",
            "fill", "fit", "give", "go", "jump", "kick", "listen", "lock", "log", "move", "opt",
            "pitch", "plug", "set", "settle", "sign", "sleep", "stay", "step", "tap", "tune",
            "walk", "weigh", "zero", "zoom",
        ];
        const PHRASAL_ON_VERBS: &[&str] = &[
            "add", "boot", "carry", "catch", "come", "drag", "go", "hang", "hold", "keep", "live",
            "log", "move", "pass", "power", "press", "push", "read", "roll", "sign", "stay",
            "switch", "tag", "turn",
        ];
        const SEPARABLE_IN_VERBS: &[&str] = &[
            "bake", "bring", "check", "dial", "factor", "fill", "fit", "fold", "hand", "hook",
            "keep", "leave", "let", "link", "lock", "log", "merge", "mix", "pass", "patch",
            "pipe", "plug", "sign", "slot", "splice", "swap", "tie", "turn", "wire",
        ];
        const SEPARABLE_ON_VERBS: &[&str] = &[
            "bolt", "bring", "clip", "hook", "keep", "layer", "leave", "log", "pass", "power",
            "sign", "snap", "strap", "switch", "tack", "try", "turn",
        ];
        let phrasal_table = if last == "in" {
            PHRASAL_IN_VERBS
        } else {
            PHRASAL_ON_VERBS
        };
        if matches_verb_lemma(prev, |w| phrasal_table.contains(&w)) {
            return true;
        }
        let separable_table = if last == "in" {
            SEPARABLE_IN_VERBS
        } else {
            SEPARABLE_ON_VERBS
        };
        // Separable phrasal verb with personal or indefinite pronoun object:
        // "turn it on", "turned that on", "logged me in", "checked something in", "link it in".
        if n >= 3
            && matches!(
                prev,
                "it" | "that"
                    | "this"
                    | "them"
                    | "me"
                    | "us"
                    | "him"
                    | "her"
                    | "something"
                    | "anything"
                    | "everything"
                    | "nothing"
                    | "someone"
                    | "anyone"
                    | "everyone"
                    | "one"
                    | "all"
                    | "both"
                    | "some"
                    | "mine"
                    | "yours"
                    | "ours"
                    | "theirs"
            )
            && matches_verb_lemma(final_sentence[n - 3].as_str(), |w| {
                separable_table.contains(&w)
            })
        {
            return true;
        }
    }

    // 4. Elliptical pro-forms & short auxiliary closures:
    //    "Why not?", "Should we do this or not?", "I think so.", "Not really.", "Yes, we can."
    if last == "not"
        && matches!(
            prev,
            "why"
                | "or"
                | "probably"
                | "guess"
                | "suppose"
                | "hope"
                | "think"
                | "better"
                | "rather"
                | "maybe"
                | "definitely"
                | "certainly"
        )
    {
        return true;
    }
    if last == "so"
        && matches!(
            prev,
            "think"
                | "hope"
                | "guess"
                | "suppose"
                | "believe"
                | "seems"
                | "looks"
                | "do"
                | "doing"
                | "did"
                | "make"
                | "made"
                | "assume"
                | "say"
                | "said"
                | "told"
                | "not"
                | "even"
        )
    {
        return true;
    }
    if last == "really" && prev == "not" {
        return true;
    }
    // Comparative / manner pro-verb "do"/"does"/"did" closure:
    // e.g. "...like a lot of websites do", "...the way other tools do", "...as most teams do",
    // "...faster than older apps do", "...like it used to do".
    // Rejects transitive/infinitival frames ("I would like to do", "like we need to do",
    // "as soon as we do", "as we should do").
    if matches!(last, "do" | "does" | "did")
        && is_comparative_manner_pro_verb_ending(final_sentence)
    {
        return true;
    }
    if ends_terminal_punct
        && matches!(
            last,
            "do" | "does"
                | "did"
                | "can"
                | "could"
                | "will"
                | "would"
                | "should"
                | "have"
                | "has"
                | "had"
                | "is"
                | "are"
                | "was"
                | "were"
        )
        && matches!(
            prev,
            "i" | "we" | "you" | "they" | "it" | "he" | "she" | "that" | "there"
        )
        && n >= 3
    {
        return true;
    }

    // 5. Demonstrative pronoun "that" as a complete object/complement:
    //    e.g. "Can we change that?", "Can we support that", "Explain that", "Fix that",
    //    "What is that?", "How about that".
    //    Still hold when "that" functions as a complementizer, subordinator, phrasal-particle
    //    determiner, or relativizer following an NP antecedent ("I think that", "make sure that",
    //    "so that", "the file that", "check out that").
    if last == "that" {
        let that_clause = if final_comma_clause.len() >= 2 {
            final_comma_clause
        } else {
            final_sentence
        };
        if !is_incomplete_trailing_that(that_clause, ends_question) {
            return true;
        }
    }

    // 6. Temporal adverb / comparative closure "before":
    //    e.g. "...how this compares with the other things that we were using before.",
    //    "Have we seen this before?", "It worked fine before.", "This is faster than before.",
    //    "Do it just like before."
    //    Still hold when "before" is a hanging subordinator/preposition in prospective,
    //    imperative, deontic, or degree-modified clauses ("Let's run the tests before",
    //    "We should check the logs before", "We have to test this before", "It crashed right before").
    if last == "before" {
        let before_clause = if final_comma_clause.len() >= 2 {
            final_comma_clause
        } else {
            final_sentence
        };
        if is_complete_adverbial_before(before_clause) {
            return true;
        }
    }

    false
}

/// Returns `true` when a trailing pro-verb `"do"` / `"does"` / `"did"` closes a comparative or
/// manner clause introduced by `"like"`, `"as"`, `"than"`, or `"[the|this|that|same] way"` plus
/// an explicit subject NP (e.g., `"like a lot of websites do"`, `"as most teams do"`,
/// `"faster than other tools do"`, `"the way Chrome does"`, `"like it used to do"`).
///
/// Rejects verb-headed `"would like to do"`, temporal/conditional `"as soon as we do"` /
/// `"as long as they do"`, and modal/infinitival transitive tails (`"like we need to do"`,
/// `"as we should do"`).
fn is_comparative_manner_pro_verb_ending(clause: &[String]) -> bool {
    let n = clause.len();
    if n < 3 {
        return false;
    }
    let last = clause[n - 1].as_str();
    let prev = clause[n - 2].as_str();
    if !matches!(last, "do" | "does" | "did") {
        return false;
    }
    // Allow `"used to do"`, otherwise reject any dangling function word directly before `"do"`.
    let is_used_to_tail = last == "do" && n >= 4 && prev == "to" && clause[n - 3] == "used";
    if is_dangling_func_word(prev) && !is_used_to_tail {
        return false;
    }

    let search_start = n.saturating_sub(8);
    for idx in (search_start..(n - 1)).rev() {
        let tok = clause[idx].as_str();
        let is_introducer = match tok {
            "like" => {
                // Exclude verbal `"would like"` / `"I'd like"` / `"don't like"` / `"to like"`.
                let prev_w = idx.checked_sub(1).map(|i| clause[i].as_str());
                !matches!(
                    prev_w,
                    Some(
                        "would"
                            | "i'd"
                            | "we'd"
                            | "you'd"
                            | "they'd"
                            | "he'd"
                            | "she'd"
                            | "to"
                            | "don't"
                            | "doesn't"
                            | "didn't"
                            | "really"
                            | "might"
                            | "could"
                    )
                )
            }
            "than" => true,
            "as" => {
                // Exclude temporal/conditional `"as soon as"` / `"as long as"` / `"as far as"` /
                // `"as well as"` / `"as if"` / `"as though"`.
                let prev_w = idx.checked_sub(1).map(|i| clause[i].as_str());
                let next_w = clause.get(idx + 1).map(|s| s.as_str());
                !matches!(prev_w, Some("soon" | "long" | "far" | "well" | "much"))
                    && !matches!(
                        next_w,
                        Some("soon" | "long" | "far" | "well" | "if" | "though")
                    )
            }
            "way" => {
                let prev_w = idx.checked_sub(1).map(|i| clause[i].as_str());
                matches!(prev_w, Some("the" | "this" | "that" | "same"))
            }
            _ => false,
        };
        if !is_introducer {
            continue;
        }

        let subj_end = if is_used_to_tail { n - 3 } else { n - 1 };
        let subject_span = &clause[(idx + 1)..subj_end];
        if subject_span.is_empty() || subject_span.len() > 6 {
            continue;
        }
        // Reject `"like to ..."` or nested finite/modal/infinitive verbs in the subject span
        // (`"like we need to do"`, `"as we should do"`, `"like if they do"`).
        let has_blocking_token = subject_span.iter().any(|w| {
            matches!(
                w.as_str(),
                "to" | "if"
                    | "whether"
                    | "when"
                    | "while"
                    | "because"
                    | "before"
                    | "after"
                    | "until"
                    | "unless"
                    | "and"
                    | "or"
                    | "but"
                    | "want"
                    | "wants"
                    | "wanted"
                    | "need"
                    | "needs"
                    | "needed"
                    | "try"
                    | "trying"
                    | "plan"
                    | "planning"
                    | "going"
                    | "gonna"
                    | "can"
                    | "could"
                    | "will"
                    | "would"
                    | "should"
                    | "must"
                    | "may"
                    | "might"
                    | "have"
                    | "has"
                    | "had"
                    | "do"
                    | "does"
                    | "did"
            )
        });
        if !has_blocking_token {
            return true;
        }
    }

    false
}

const TRAILING_INCOMPLETE_BIGRAMS: &[&str] = &[
    "let me",
    "i want",
    "i need",
    "can you",
    "could you",
    "would you",
    "will you",
    "how do",
    "how can",
    "how to",
    "what is",
    "what are",
    "why is",
    "why are",
    "why does",
    "where is",
    "where are",
    "tell me",
    "show me",
    "give me",
    "help me",
    "look at",
    "check if",
    "check why",
    "see if",
    "see why",
    "going to",
    "trying to",
    "want to",
    "need to",
    "kind of",
    "sort of",
];

const INTERROGATIVE_STARTERS: &[&str] = &[
    "what", "what's", "whats", "why", "why's", "whys", "how", "how's", "hows", "where", "where's",
    "when", "when's", "who", "who's", "whose", "which", "can", "could", "would", "will", "should",
    "do", "does", "did", "is", "are", "was", "were", "has", "have",
];

const IMPERATIVE_STARTERS: &[&str] = &[
    "explain",
    "summarize",
    "summarise",
    "translate",
    "compare",
    "check",
    "find",
    "show",
    "tell",
    "describe",
    "review",
    "debug",
    "fix",
    "draft",
    "write",
    "rewrite",
    "rephrase",
    "convert",
    "calculate",
    "list",
    "extract",
    "outline",
    "break",
    "simplify",
    "define",
    "help",
    "give",
    "verify",
    "audit",
    "analyze",
    "analyse",
    "implement",
    "build",
    "run",
    "test",
    "deploy",
    "commit",
    "push",
    "merge",
    "refactor",
    "update",
    "add",
    "remove",
    "delete",
    "create",
    "make",
    "open",
    "close",
    "start",
    "restart",
    "ship",
    "try",
    "use",
    "switch",
    "continue",
    "proceed",
    "apply",
    "install",
    "revert",
    "rollback",
    "search",
    "inspect",
    "read",
    "edit",
    "change",
    "move",
    "rename",
    "clean",
    "prune",
    "format",
    "lint",
    "go",
    "do",
    "let's",
    "lets",
    "please",
];

/// Short complete confirmations / directives frequently spoken to AI coding agents (Orca, Claude, Cursor).
const COMPLETE_SHORT_DIRECTIVES: &[&str] = &[
    "yes go ahead",
    "yeah go ahead",
    "ok go ahead",
    "okay go ahead",
    "alright go ahead",
    "all right go ahead",
    "go ahead",
    "go for it",
    "sounds good",
    "looks good",
    "looks great",
    "do it",
    "ship it",
    "yes please",
    "yes do it",
    "yeah do it",
    "works for me",
    "that works",
    "all good",
    "lgtm",
];

const SETUP_DECLARATIVE_STARTERS: &[&str] = &[
    "i'm looking at",
    "im looking at",
    "i am looking at",
    "i'm reading",
    "im reading",
    "so this is",
    "so here is",
    "here is",
    "here's",
    "so basically",
    "basically",
    "right now i'm",
    "i see",
];

const REQUEST_CUE_SUBSTRINGS: &[&str] = &[
    "need help",
    "help me",
    "trying to figure out",
    "wondering",
    "don't understand",
    "do not understand",
    "doesn't work",
    "does not work",
    "not working",
    "why this",
    "what this",
    "tell me",
    "explain",
    "summarize",
    "please",
];

fn normalize_word(raw: &str) -> String {
    raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '\u{2019}')
        .replace('\u{2019}', "'")
        .to_ascii_lowercase()
}

/// Detects mid-sentence restarts or abrupt pauses where an unfinished clause is immediately
/// followed by a fresh capitalized sentence starter without terminal punctuation
/// (e.g. `"for auto-submit, can we What do they say?"`).
pub fn has_mid_sentence_restart(transcript: &str) -> bool {
    let raw_tokens: Vec<&str> = transcript.split_whitespace().collect();
    if raw_tokens.len() < 4 {
        return false;
    }
    const HANGING_PREV: &[&str] = &[
        "we", "you", "they", "can", "could", "should", "would", "will", "to", "for", "and",
        "but", "or", "if", "when", "because", "that", "the", "a", "an", "with", "about",
    ];
    const FRESH_RESTART: &[&str] = &[
        "what", "how", "why", "where", "when", "who", "wait", "actually", "never", "hold",
        "sorry", "can", "could", "do", "does", "is", "are",
    ];
    for pair in raw_tokens.windows(2) {
        let prev = pair[0];
        let next = pair[1];
        if prev.ends_with('.') || prev.ends_with('?') || prev.ends_with('!') {
            continue;
        }
        let next_first_alpha = next.chars().find(|c| c.is_alphabetic());
        if !next_first_alpha.is_some_and(|c| c.is_ascii_uppercase()) {
            continue;
        }
        let prev_norm = normalize_word(prev);
        let next_norm = normalize_word(next);
        if HANGING_PREV.contains(&prev_norm.as_str())
            && FRESH_RESTART.contains(&next_norm.as_str())
        {
            return true;
        }
    }
    false
}

/// Returns `true` when `transcript` is empty or consists solely of filler/hesitation/backchannel
/// speech that should never trigger an automatic Ask HUD send.
pub fn is_filler_or_empty(transcript: &str) -> bool {
    let trimmed = transcript.trim();
    if trimmed.is_empty() {
        return true;
    }
    let cleaned: Vec<String> = trimmed
        .split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .collect();
    if cleaned.is_empty() {
        return true;
    }
    let joined = cleaned.join(" ");
    if PURE_FILLER_PHRASES.contains(&joined.as_str()) {
        return true;
    }
    // All tokens are single hesitation words ("um uh hmm").
    cleaned.iter().all(|w| {
        matches!(
            w.as_str(),
            "um" | "uh"
                | "umm"
                | "ummm"
                | "uhh"
                | "uhhh"
                | "hmm"
                | "hm"
                | "mm"
                | "ah"
                | "ahh"
                | "oh"
                | "er"
                | "err"
                | "erm"
        )
    })
}

/// Extracts the normalized words of the final sentence in a multi-sentence transcript
/// (splitting on single `.`, `!`, `?`, or newline, while keeping `...` ellipses intact).
fn last_sentence_words(trimmed: &str) -> Vec<String> {
    let bytes = trimmed.as_bytes();
    let mut last_boundary = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            last_boundary = i + 1;
            i += 1;
            continue;
        }
        if b == b'.' || b == b'!' || b == b'?' {
            // Skip runs of `...` ellipses so mid-sentence hesitation doesn't split a clause.
            if b == b'.' && i + 1 < bytes.len() && bytes[i + 1] == b'.' {
                while i < bytes.len() && bytes[i] == b'.' {
                    i += 1;
                }
                continue;
            }
            if i + 1 < bytes.len() && bytes[i + 1].is_ascii_whitespace() {
                last_boundary = i + 1;
            }
        }
        i += 1;
    }
    trimmed[last_boundary..]
        .split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .collect()
}

/// Extracts the normalized words after the last comma in the final sentence (when present),
/// used to detect main imperative/question clauses preceded by a fronted topic or conditional
/// phrase (e.g., `"Yeah, for these low-risk things, then let's add them"`,
/// `"If that passes, push the changes"`, `"For the desktop app, can we fix that"`).
fn last_comma_clause_words(trimmed: &str) -> Vec<String> {
    let bytes = trimmed.as_bytes();
    let mut last_sentence_start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            last_sentence_start = i + 1;
            i += 1;
            continue;
        }
        if b == b'.' || b == b'!' || b == b'?' {
            if b == b'.' && i + 1 < bytes.len() && bytes[i + 1] == b'.' {
                while i < bytes.len() && bytes[i] == b'.' {
                    i += 1;
                }
                continue;
            }
            if i + 1 < bytes.len() && bytes[i + 1].is_ascii_whitespace() {
                last_sentence_start = i + 1;
            }
        }
        i += 1;
    }
    let final_slice = &trimmed[last_sentence_start..];
    let Some(comma_idx) = final_slice.rfind(',') else {
        return Vec::new();
    };
    final_slice[comma_idx + 1..]
        .split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .collect()
}

fn comma_clause_is_direct_question(clause: &[String]) -> bool {
    if clause.len() < 3 {
        return false;
    }
    let mut start_idx = 0usize;
    while start_idx < 2
        && clause.len().saturating_sub(start_idx) >= 3
        && DISCOURSE_PREFIXES.contains(&clause[start_idx].as_str())
    {
        start_idx += 1;
    }
    if clause.len() - start_idx < 3 {
        return false;
    }
    let first = clause[start_idx].as_str();
    let second = clause[start_idx + 1].as_str();
    let is_aux = matches!(
        first,
        "can"
            | "could"
            | "would"
            | "will"
            | "should"
            | "do"
            | "does"
            | "did"
            | "is"
            | "are"
            | "was"
            | "were"
            | "has"
            | "have"
    );
    let is_subject = matches!(
        second,
        "i" | "we"
            | "you"
            | "they"
            | "he"
            | "she"
            | "it"
            | "this"
            | "that"
            | "these"
            | "those"
            | "there"
    );
    if is_aux && is_subject {
        return true;
    }
    let is_wh_q = matches!(
        first,
        "what" | "what's" | "whats" | "why" | "why's" | "how" | "how's" | "where" | "where's"
            | "when" | "who" | "who's"
    );
    let second_is_aux = matches!(
        second,
        "do" | "does"
            | "did"
            | "can"
            | "could"
            | "would"
            | "will"
            | "should"
            | "is"
            | "are"
            | "was"
            | "were"
            | "has"
            | "have"
            | "shouldn't"
            | "don't"
            | "doesn't"
            | "isn't"
            | "aren't"
    );
    is_wh_q && second_is_aux
}

fn is_main_clause_declarative_predicate(word: &str) -> bool {
    matches!(
        word,
        "is" | "are"
            | "was"
            | "were"
            | "will"
            | "would"
            | "should"
            | "can"
            | "could"
            | "must"
            | "may"
            | "might"
            | "has"
            | "have"
            | "had"
            | "does"
            | "do"
            | "did"
            | "works"
            | "work"
            | "looks"
            | "look"
            | "seems"
            | "seem"
            | "sounds"
            | "sound"
            | "feels"
            | "feel"
            | "makes"
            | "make"
            | "needs"
            | "need"
            | "means"
            | "mean"
            | "helps"
            | "help"
            | "goes"
            | "go"
            | "comes"
            | "come"
            | "gets"
            | "get"
            | "stays"
            | "stay"
            | "becomes"
            | "become"
            | "remains"
            | "remain"
    )
}

/// Detects spoken elliptical polar questions that omit `"Are there"` / `"Is there"` / `"Does"`
/// and lose their trailing `?` in streaming STT (e.g., `"Any other improvements we can make..."`,
/// `"Any updates on the PR"`, `"Anything else we should check"`, `"Anyone know why this fails"`),
/// while rejecting declarative subject uses (`"Any other option is fine"`, `"Anyone can run this"`,
/// `"Anything works for me"`).
fn is_elliptical_polar_question(clause: &[String]) -> bool {
    let mut start_idx = 0usize;
    while start_idx < 2
        && clause.len().saturating_sub(start_idx) >= 2
        && DISCOURSE_PREFIXES.contains(&clause[start_idx].as_str())
    {
        start_idx += 1;
    }
    let rest = &clause[start_idx..];
    if rest.len() < 2 {
        return false;
    }
    let first = rest[0].as_str();
    let second = rest[1].as_str();
    match first {
        "anyone" | "anybody" => {
            let question_cue = matches!(
                second,
                "know"
                    | "else"
                    | "have"
                    | "see"
                    | "seeing"
                    | "want"
                    | "need"
                    | "remember"
                    | "got"
                    | "here"
                    | "around"
                    | "up"
                    | "familiar"
                    | "aware"
                    | "interested"
                    | "free"
                    | "available"
            );
            if !question_cue {
                return false;
            }
            // Reject `"Anyone else is welcome"` / `"Anyone else can run this"`.
            if second == "else"
                && rest
                    .get(2)
                    .is_some_and(|w| is_main_clause_declarative_predicate(w.as_str()))
            {
                return false;
            }
            true
        }
        "anything" => {
            if is_main_clause_declarative_predicate(second) {
                return false;
            }
            let question_cue = matches!(
                second,
                "else"
                    | "new"
                    | "wrong"
                    | "missing"
                    | "left"
                    | "standing"
                    | "blocking"
                    | "urgent"
                    | "specific"
                    | "particular"
                    | "special"
                    | "interesting"
                    | "worth"
                    | "we"
                    | "i"
                    | "you"
                    | "to"
                    | "on"
                    | "for"
                    | "about"
                    | "in"
            );
            if !question_cue {
                return false;
            }
            // Reject `"Anything else is fine"` / `"Anything new works"`.
            if rest
                .get(2)
                .is_some_and(|w| is_main_clause_declarative_predicate(w.as_str()))
            {
                return false;
            }
            true
        }
        "any" => {
            if matches!(second, "other" | "more") {
                // Require at least `"any other <head>"` so bare `"any other"` stays incomplete.
                if rest.len() < 3 {
                    return false;
                }
                // Reject declarative `"Any other option is fine"` / `"Any more work looks good"`.
                if rest
                    .get(3)
                    .is_some_and(|w| is_main_clause_declarative_predicate(w.as_str()))
                {
                    return false;
                }
                return true;
            }
            let inquiry_head = matches!(
                second,
                "idea"
                    | "ideas"
                    | "thought"
                    | "thoughts"
                    | "update"
                    | "updates"
                    | "news"
                    | "word"
                    | "luck"
                    | "chance"
                    | "reason"
                    | "reasons"
                    | "blocker"
                    | "blockers"
                    | "issue"
                    | "issues"
                    | "question"
                    | "questions"
                    | "suggestion"
                    | "suggestions"
                    | "feedback"
                    | "improvement"
                    | "improvements"
                    | "recommendation"
                    | "recommendations"
                    | "concern"
                    | "concerns"
                    | "progress"
                    | "way"
                    | "ways"
                    | "clue"
                    | "clues"
                    | "preference"
                    | "preferences"
                    | "objection"
                    | "objections"
                    | "caveat"
                    | "caveats"
                    | "tip"
                    | "tips"
                    | "hint"
                    | "hints"
                    | "sign"
                    | "signs"
                    | "plan"
                    | "plans"
                    | "eta"
            );
            if !inquiry_head {
                return false;
            }
            // Reject declarative `"Any feedback is welcome"` / `"Any ideas work for me"`.
            if rest
                .get(2)
                .is_some_and(|w| is_main_clause_declarative_predicate(w.as_str()))
            {
                return false;
            }
            true
        }
        _ => false,
    }
}

/// Returns the single trailing terminal punctuation (`"?"`, `"!"`, or `"."`) that live streaming
/// stripped from `typed_text` while speaking (`strip_live_end_punct`), when `last_transcript`
/// ends with that punctuation on the exact same final normalized word.
///
/// Never returns punctuation if `typed_text` already ends in terminal/continuation punctuation,
/// if `last_transcript` ends in an ellipsis (`...` / `…`), or if the final words differ.
pub fn streaming_terminal_punct_suffix(
    typed_text: &str,
    last_transcript: &str,
) -> Option<&'static str> {
    let typed = typed_text.trim();
    if typed.is_empty() {
        return None;
    }
    if typed.ends_with('?')
        || typed.ends_with('!')
        || typed.ends_with('.')
        || typed.ends_with("...")
        || typed.ends_with('…')
        || typed.ends_with(',')
        || typed.ends_with(':')
        || typed.ends_with(';')
        || typed.ends_with('-')
        || typed.ends_with('—')
    {
        return None;
    }
    let last = last_transcript.trim();
    if last.ends_with("...") || last.ends_with('…') {
        return None;
    }
    let term_punct = match last.chars().last()? {
        '?' => "?",
        '!' => "!",
        '.' => ".",
        _ => return None,
    };
    let typed_last_word = typed
        .split_whitespace()
        .rev()
        .map(normalize_word)
        .find(|w| !w.is_empty());
    let raw_last_word = last
        .split_whitespace()
        .rev()
        .map(normalize_word)
        .find(|w| !w.is_empty());
    if typed_last_word.is_some() && typed_last_word == raw_last_word {
        Some(term_punct)
    } else {
        None
    }
}

/// Plans a minimal keystroke tail edit `(backspaces, suffix_insert, updated_typed_text)` to
/// restore stripped trailing terminal punctuation (`?`, `!`, `.`) from `last_transcript` onto
/// `typed_text` before sealing or auto-submitting an utterance.
pub fn plan_streaming_terminal_punct_flush(
    typed_text: &str,
    last_transcript: &str,
) -> Option<(usize, String, String)> {
    let punct = streaming_terminal_punct_suffix(typed_text, last_transcript)?;
    let trimmed_end = typed_text.trim_end();
    let backspaces = typed_text[trimmed_end.len()..].chars().count();
    let mut updated = String::with_capacity(trimmed_end.len() + punct.len());
    updated.push_str(trimmed_end);
    updated.push_str(punct);
    Some((backspaces, punct.to_string(), updated))
}

/// Style-aware wrapper around [`plan_streaming_terminal_punct_flush`].
///
/// In [`crate::DictationStyle::Casual`], suppresses re-attaching a stripped trailing `.` on short
/// single-sentence messages (`<= 14` words, no internal sentence breaks) so Slack/Messages drafts
/// stay natural and period-free while preserving `?`, `!`, and multi-sentence punctuation.
pub fn plan_streaming_terminal_punct_flush_for_style(
    typed_text: &str,
    last_transcript: &str,
    style: crate::DictationStyle,
) -> Option<(usize, String, String)> {
    let (bs, suffix, updated) = plan_streaming_terminal_punct_flush(typed_text, last_transcript)?;
    if style == crate::DictationStyle::Casual && suffix == "." {
        let styled = crate::apply_dictation_style(&updated, style, true);
        if styled.trim_end() == typed_text.trim_end() {
            return None;
        }
    }
    Some((bs, suffix, updated))
}

/// Evaluates whether an external dictation draft qualifies for Switch-to-Submit ("Fire & Walk Away")
/// fallback when the user switches panes/windows before the Smart Turn silence timer fires.
///
/// Reattaches streaming-stripped terminal punctuation from `last_transcript` before computing
/// [`syntactic_closure_score`] (so concise punctuated sentences like `"That works for me."` or
/// `"Did it pass?"` are not falsely dropped below `0.55`), while still enforcing
/// [`auto_submit_accidental_guard_reason`] to block off-mic grunts or low-confidence noise.
pub fn switch_submit_fallback_score(
    typed_text: &str,
    last_transcript: &str,
    auto_armed: bool,
    avg_token_prob: Option<f32>,
) -> Option<f32> {
    let candidate = transcript_with_streaming_terminal_punct(typed_text, last_transcript);
    if candidate.is_empty() {
        return None;
    }
    if auto_submit_accidental_guard_reason(&candidate, auto_armed, avg_token_prob).is_some() {
        return None;
    }
    let syn = syntactic_closure_score(&candidate);
    if syn >= 0.55 {
        Some(syn)
    } else {
        None
    }
}

/// Reattaches Whisper/Parakeet's trailing terminal punctuation (`?`, `!`, `.`) from
/// `last_transcript` onto `typed_text` when live streaming stripped trailing punctuation
/// (`strip_live_end_punct`) and `pause_polish` has not yet run (e.g. when the primary model was
/// idle-evicted or in single-model mode).
pub fn transcript_with_streaming_terminal_punct(
    typed_text: &str,
    last_transcript: &str,
) -> String {
    let typed = typed_text.trim();
    if typed.is_empty() {
        return String::new();
    }
    if let Some(punct) = streaming_terminal_punct_suffix(typed, last_transcript) {
        let mut out = String::with_capacity(typed.len() + punct.len());
        out.push_str(typed);
        out.push_str(punct);
        out
    } else {
        typed.to_string()
    }
}

/// Returns true when a trailing `"a"` token functions as an enumerated label, grade, or letter
/// identifier (`"option A"`, `"plan A"`, `"let's do A"`, `"I got an A"`) rather than an
/// incomplete pre-nominal indefinite article (`"give me a"`, `"let's test a"`, `"this is a"`).
fn is_enumerated_letter_a(final_sentence: &[String], trimmed: &str) -> bool {
    let n = final_sentence.len();
    if n < 2 || final_sentence[n - 1].as_str() != "a" {
        return false;
    }
    let prev = final_sentence[n - 2].as_str();

    // Unambiguous post-nominal classifiers (non-transitive-verb nouns + `"an"` as in
    // `"got an A"`), which recognize enumerated `"option a"` even if STT lowercases the letter.
    const UNAMBIGUOUS_ENUMERATED_A_PREDECESSORS: &[&str] = &[
        "an",
        "option",
        "section",
        "tier",
        "phase",
        "version",
        "variant",
        "choice",
        "approach",
        "appendix",
        "column",
        "row",
        "item",
        "category",
        "priority",
        "module",
        "panel",
        "scenario",
        "proposal",
        "strategy",
        "solution",
        "candidate",
        "method",
        "letter",
        "side",
        "zone",
        "lane",
        "slot",
        "node",
        "path",
        "team",
        "class",
        "level",
        "mode",
        "part",
        "step",
        "case",
        "room",
        "figure",
        "card",
        "tab",
        "window",
        "button",
        "gate",
        "example",
        "problem",
        "task",
        "goal",
        "band",
        "line",
    ];
    if UNAMBIGUOUS_ENUMERATED_A_PREDECESSORS.contains(&prev) {
        return true;
    }

    // Case-preserved standalone uppercase `"A"` inside a mixed-case sentence (handles verb/noun-
    // ambiguous classifiers like `"plan A"`, `"test A"`, `"grade A"` as well as direct choices
    // like `"let's do A"`, `"go with A"`, `"pick A"`). Excludes all-caps transcripts (`"THIS IS A"`)
    // and bare determiners (`"the A"`, `"my A"`) that may precede an unfinished noun/acronym.
    if matches!(
        prev,
        "the" | "a" | "my" | "your" | "our" | "their" | "his" | "her"
    ) {
        return false;
    }
    if !trimmed.chars().any(|c| c.is_ascii_lowercase()) {
        return false;
    }
    let raw_last = trimmed
        .split_whitespace()
        .last()
        .map(|tok| tok.trim_matches(|c: char| !c.is_alphanumeric()))
        .unwrap_or("");
    raw_last == "A"
}

/// Estimates linguistic completeness of an Ask HUD utterance in `[0.0, 1.0]`.
///
/// - `0.0`: empty or pure filler/backchannel
/// - `0.10..0.25`: clearly incomplete clause (trailing conjunction, preposition, ellipsis, comma)
/// - `0.45..0.62`: declarative setup statement (deserves breathing room before assuming done)
/// - `0.76..0.95`: complete question or clear imperative request
pub fn syntactic_closure_score(transcript: &str) -> f32 {
    let trimmed = transcript.trim();
    if is_filler_or_empty(trimmed) {
        return 0.0;
    }

    // Trailing punctuation indicating continuation.
    if trimmed.ends_with("...")
        || trimmed.ends_with('…')
        || trimmed.ends_with(',')
        || trimmed.ends_with(':')
        || trimmed.ends_with(';')
        || trimmed.ends_with('-')
        || trimmed.ends_with('—')
    {
        return 0.14;
    }

    let words: Vec<String> = trimmed
        .split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        return 0.0;
    }

    let n = words.len();
    let first = words[0].as_str();
    let effective_first = effective_clause_starter(&words);
    let last = words[n - 1].as_str();
    let joined = words.join(" ");
    let final_sentence = last_sentence_words(trimmed);
    let final_n = final_sentence.len();
    let final_first = effective_clause_starter(&final_sentence);
    let final_comma_clause = last_comma_clause_words(trimmed);
    let final_comma_first = effective_clause_starter(&final_comma_clause);

    // Check incomplete trailing bigrams first ("can you", "what is", "let me", etc.),
    // while allowing complete subordinate VP-ellipsis ("...when I want to?", "...whenever we need to").
    if n >= 2 {
        let last_two = format!("{} {}", words[n - 2], last);
        if TRAILING_INCOMPLETE_BIGRAMS.contains(&last_two.as_str())
            && !is_vp_ellipsis_to_ending(&final_sentence)
        {
            return 0.16;
        }
    }

    let ends_question = trimmed.ends_with('?');
    let ends_terminal_punct =
        ends_question || trimmed.ends_with('.') || trimmed.ends_with('!');
    let starts_interrogative = INTERROGATIVE_STARTERS.contains(&effective_first)
        || (final_n >= 3 && INTERROGATIVE_STARTERS.contains(&final_first))
        || comma_clause_is_direct_question(&final_comma_clause)
        || is_elliptical_polar_question(&words)
        || (final_n >= 3 && is_elliptical_polar_question(&final_sentence))
        || (final_comma_clause.len() >= 3 && is_elliptical_polar_question(&final_comma_clause));
    let starts_imperative = IMPERATIVE_STARTERS.contains(&effective_first)
        || (final_n >= 3 && IMPERATIVE_STARTERS.contains(&final_first))
        || (final_comma_clause.len() >= 3 && IMPERATIVE_STARTERS.contains(&final_comma_first));

    // Hard incomplete trailing word (articles, possessives, pure conjunctions, hesitations):
    // never let acoustic prosody alone cut off a speaker mid-clause, except when trailing `"A"`
    // is an enumerated label/identifier (`"option A"`, `"plan A"`, `"let's do A"`).
    if HARD_TRAILING_INCOMPLETE_WORDS.contains(&last)
        && !(last == "a" && is_enumerated_letter_a(&final_sentence, trimmed))
    {
        return 0.18;
    }

    // Trailing determiner + bare prenominal modifier waiting for its head noun:
    // - Strictly prenominal adjectives ("the current", "the previous", "the existing", "the recent",
    //   "the entire", "the whole") always hold as an incomplete clause (0.18).
    // - Genitive/locative bare superlatives/ordinals ("of the latest", "in the next", "of the other")
    //   hold when unpunctuated (0.18) and slow down with breathing room when punctuated (0.42),
    //   while leaving nominalized forms ("upgrade to the latest", "pull the latest", "is this the latest?")
    //   completely unaffected.
    if let Some(score) = trailing_bare_modifier_score(&final_sentence, ends_terminal_punct) {
        return score;
    }

    // Ambiguous trailing word (prepositions, auxiliaries, "like", temporal adverbs):
    // - Allow genuinely complete English constructions (embedded/direct wh-clauses, phrasal verbs,
    //   elliptical confirmations) to score normally.
    // - When punctuated at the end of a multi-word sentence (excluding bare infinitive "to"), apply
    //   a soft penalty (0.42) so Smart Turn prosody (`p_eou`) breaks the tie instead of
    //   permanently deadlocking auto-submit.
    // - When unpunctuated or bare infinitive "to", hold cleanly (`0.18`).
    if AMBIGUOUS_TRAILING_WORDS.contains(&last)
        && !is_valid_ambiguous_ending(
            &final_sentence,
            &final_comma_clause,
            ends_question,
            ends_terminal_punct,
        )
    {
        if ends_terminal_punct && final_n >= 4 && last != "to" {
            return 0.42;
        }
        return 0.18;
    }

    // Very short 1-word utterances: only high if clearly a standalone imperative ("Summarize", "Explain").
    if n == 1 {
        if IMPERATIVE_STARTERS.contains(&first) {
            return 0.62;
        }
        return 0.22;
    }

    // Mid-sentence restart guard (e.g. "for auto-submit, can we What do they say?"):
    // never treat a broken/restarted clause as high-confidence fast-send.
    if has_mid_sentence_restart(trimmed) {
        return 0.50;
    }

    // Complete short directives & confirmations ("Yes, go ahead.", "Sounds good", "Ship it").
    if COMPLETE_SHORT_DIRECTIVES.contains(&joined.as_str()) {
        return 0.88;
    }

    // Trailing question mark with complete clause -> strong completion!
    if ends_question {
        if n >= 3 || starts_interrogative {
            return 0.93;
        }
        return 0.78;
    }

    // Clear imperative command ("Explain this", "Summarize this page", "The build failed. Fix the import").
    if starts_imperative {
        if n >= 3 {
            return 0.90;
        }
        // 2-word imperative like "Explain this" / "Summarize that" / "Translate it".
        if matches!(
            last,
            "this" | "that" | "it" | "these" | "those" | "here" | "above" | "below"
        ) {
            return 0.88;
        }
        return 0.78;
    }

    // Interrogative question without Whisper question mark ("What am I looking at right now").
    if starts_interrogative {
        if n >= 4 {
            return 0.88;
        }
        if n == 3 {
            return 0.80;
        }
        // 2 words like "What's this" / "Who's that"
        if matches!(last, "this" | "that" | "it" | "here") {
            return 0.84;
        }
        return 0.45;
    }

    // Setup declarative ("I'm looking at this GitHub repo.") — frequently followed by the real question.
    if SETUP_DECLARATIVE_STARTERS
        .iter()
        .any(|prefix| joined.starts_with(prefix))
    {
        if REQUEST_CUE_SUBSTRINGS.iter().any(|cue| joined.contains(cue)) {
            return 0.76;
        }
        return 0.48;
    }

    // Declarative sentence containing an explicit help/request cue.
    if REQUEST_CUE_SUBSTRINGS.iter().any(|cue| joined.contains(cue)) && n >= 4 {
        return 0.82;
    }

    // General declarative utterance ending on sentence punctuation or >= 5 words.
    if trimmed.ends_with('.') || trimmed.ends_with('!') {
        if n >= 5 {
            return 0.70;
        }
        if n >= 3 {
            return 0.64;
        }
        return 0.54;
    }

    if n >= 6 {
        0.60
    } else {
        0.42
    }
}

/// Fuses Smart Turn `p_eou`, syntactic closure, and desktop interaction cues into an
/// adaptive wait decision (`Hold` vs `WaitMs(fast)` vs `WaitMs(breathing_room)`).
pub fn compute_adaptive_turn_score(
    p_eou: Option<f32>,
    transcript: &str,
    signals: &TurnContextSignals,
) -> TurnEvaluation {
    if signals.in_active_call {
        return TurnEvaluation {
            decision: TurnDecision::Hold,
            combined_score: 0.0,
            syntactic_score: 0.0,
            acoustic_eou: p_eou,
            context_score: 0.0,
            suppressed_reason: Some("active_call"),
        };
    }
    if signals.focused_element_editable {
        return TurnEvaluation {
            decision: TurnDecision::Hold,
            combined_score: 0.0,
            syntactic_score: 0.0,
            acoustic_eou: p_eou,
            context_score: 0.0,
            suppressed_reason: Some("editable_caret"),
        };
    }

    let syntactic = syntactic_closure_score(transcript);
    if syntactic <= 0.01 {
        return TurnEvaluation {
            decision: TurnDecision::Hold,
            combined_score: 0.0,
            syntactic_score: syntactic,
            acoustic_eou: p_eou,
            context_score: 0.0,
            suppressed_reason: Some("filler_or_empty"),
        };
    }

    let mut context_score: f32 = if signals.has_selected_text { 0.65 } else { 0.25 };
    if signals.idle_keyboard_secs >= 1.5 {
        context_score += 0.35;
    } else if signals.idle_keyboard_secs >= 0.6 {
        context_score += 0.15;
    }
    context_score = context_score.clamp(0.0, 1.0);

    // Hard syntactic guard: if the transcript ends mid-clause (e.g. "...and", "...because",
    // "Can you..."), never allow acoustic prosody alone to cut off the user.
    if syntactic <= 0.25 {
        let capped = (0.45 * syntactic + 0.15 * context_score).min(0.45);
        return TurnEvaluation {
            decision: TurnDecision::Hold,
            combined_score: capped,
            syntactic_score: syntactic,
            acoustic_eou: p_eou,
            context_score,
            suppressed_reason: Some("incomplete_clause"),
        };
    }

    // Tiny sub-350ms speech blip shouldn't fast-fire unless user selected text with a valid command.
    let short_speech_penalty = if signals.speech_duration_secs > 0.0
        && signals.speech_duration_secs < 0.35
        && !signals.has_selected_text
    {
        0.15
    } else {
        0.0
    };

    let (combined, fast_ms, slow_ms, min_send_threshold) = match p_eou.filter(|v| v.is_finite()) {
        Some(eou) => {
            let eou_clamped = eou.clamp(0.0, 1.0);
            let raw = (0.55 * eou_clamped + 0.35 * syntactic + 0.10 * context_score
                - short_speech_penalty)
                .clamp(0.0, 1.0);
            (raw, FAST_SEND_WAIT_MS, BREATHING_ROOM_WAIT_MS, 0.55)
        }
        None => {
            // Pure linguistic + interaction cue fallback while Smart Turn model is unavailable.
            let raw = (0.82 * syntactic + 0.18 * context_score - short_speech_penalty)
                .clamp(0.0, 1.0);
            (
                raw,
                FALLBACK_FAST_SEND_WAIT_MS,
                FALLBACK_BREATHING_ROOM_WAIT_MS,
                0.58,
            )
        }
    };

    let decision = if combined >= 0.82 {
        TurnDecision::WaitMs(fast_ms)
    } else if combined >= min_send_threshold {
        TurnDecision::WaitMs(slow_ms)
    } else {
        TurnDecision::Hold
    };

    TurnEvaluation {
        decision,
        combined_score: combined,
        syntactic_score: syntactic,
        acoustic_eou: p_eou,
        context_score,
        suppressed_reason: None,
    }
}

// ============================================================================
// Whisper 80-Mel Log-Mel Feature Extraction for Smart Turn ONNX
// Matches Hugging Face `WhisperFeatureExtractor(chunk_length=8, do_normalize=True)`
// + `truncate_audio_to_last_n_seconds(audio, n_seconds=8, sample_rate=16000)`.
// ============================================================================

fn hz_to_mel_slaney(freq: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0
    if freq >= MIN_LOG_HZ {
        let logstep = 6.4_f64.ln() / 27.0;
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() / logstep
    } else {
        freq / F_SP
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0
    if mel >= MIN_LOG_MEL {
        let logstep = 6.4_f64.ln() / 27.0;
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        mel * F_SP
    }
}

/// Precomputed Slaney-normalized 80-band Whisper mel filterbank (`[80][201]`),
/// periodic 400-sample Hann window, and twiddle tables for fast 400-point mixed-radix FFT.
struct WhisperMelTables {
    hann: [f32; SMART_TURN_N_FFT],
    /// Flat `[SMART_TURN_N_MELS * SMART_TURN_FREQ_BINS]` Slaney mel filter weights.
    mel_filters: Vec<f32>,
    /// Per-mel non-zero bin range `(start_k, end_k_exclusive)` for sparse dot products (~10x faster).
    mel_ranges: Vec<(usize, usize)>,
    /// Twiddle factors for 5-point DFT (`cos` / `sin` of `-2*pi*m*n/5`).
    dft5_re: [[f32; 5]; 5],
    dft5_im: [[f32; 5]; 5],
    /// Twiddle factors between 5×5 radix-5 stages of 25-point FFT (`W_25^(r * c)`).
    tw25_re: [[f32; 5]; 5],
    tw25_im: [[f32; 5]; 5],
    /// Twiddle factors for 16-point radix-2 FFT (`W_16^k` for `k = 0..8`).
    fft16_re: [f32; 8],
    fft16_im: [f32; 8],
    /// Twiddle factors between 16×25 Cooley-Tukey stages (`W_400^(r * c)` for `r=0..16, c=0..25`).
    tw400_re: [[f32; 25]; 16],
    tw400_im: [[f32; 25]; 16],
}

fn whisper_mel_tables() -> &'static WhisperMelTables {
    static TABLES: std::sync::OnceLock<WhisperMelTables> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        // 1. Periodic Hann window of length 400 (matches `torch.hann_window(400, periodic=True)`).
        let mut hann = [0.0_f32; SMART_TURN_N_FFT];
        for (i, w) in hann.iter_mut().enumerate() {
            let phase = (2.0 * PI * i as f32) / SMART_TURN_N_FFT as f32;
            *w = 0.5 - 0.5 * phase.cos();
        }

        // 2. Slaney 80-mel filterbank (matches HF `mel_filter_bank(..., norm="slaney", mel_scale="slaney")`).
        let min_mel = hz_to_mel_slaney(0.0);
        let max_mel = hz_to_mel_slaney(8000.0);
        let mut filter_freqs = Vec::with_capacity(SMART_TURN_N_MELS + 2);
        for i in 0..(SMART_TURN_N_MELS + 2) {
            let mel = min_mel + (max_mel - min_mel) * (i as f64) / ((SMART_TURN_N_MELS + 1) as f64);
            filter_freqs.push(mel_to_hz_slaney(mel));
        }
        let mut fft_freqs = [0.0_f64; SMART_TURN_FREQ_BINS];
        for (k, f) in fft_freqs.iter_mut().enumerate() {
            *f = (k as f64) * (SMART_TURN_SAMPLE_RATE as f64) / (SMART_TURN_N_FFT as f64);
        }

        let mut mel_filters = vec![0.0_f32; SMART_TURN_N_MELS * SMART_TURN_FREQ_BINS];
        let mut mel_ranges = Vec::with_capacity(SMART_TURN_N_MELS);
        for m in 0..SMART_TURN_N_MELS {
            let f_left = filter_freqs[m];
            let f_center = filter_freqs[m + 1];
            let f_right = filter_freqs[m + 2];
            let enorm = 2.0 / (f_right - f_left);
            let mut start_k = SMART_TURN_FREQ_BINS;
            let mut end_k = 0usize;
            for (k, &f) in fft_freqs.iter().enumerate() {
                let lower = (f - f_left) / (f_center - f_left);
                let upper = (f_right - f) / (f_right - f_center);
                let weight = lower.min(upper).max(0.0) * enorm;
                if weight > 0.0 {
                    mel_filters[m * SMART_TURN_FREQ_BINS + k] = weight as f32;
                    if start_k == SMART_TURN_FREQ_BINS {
                        start_k = k;
                    }
                    end_k = k + 1;
                }
            }
            if start_k >= end_k {
                mel_ranges.push((0, 0));
            } else {
                mel_ranges.push((start_k, end_k));
            }
        }

        // 3. Mixed-radix 400-point FFT tables (N = 16 * 25, with 25 = 5 * 5).
        let mut dft5_re = [[0.0_f32; 5]; 5];
        let mut dft5_im = [[0.0_f32; 5]; 5];
        let mut tw25_re = [[0.0_f32; 5]; 5];
        let mut tw25_im = [[0.0_f32; 5]; 5];
        for k in 0..5 {
            for n in 0..5 {
                let a5 = -2.0 * std::f64::consts::PI * (k * n) as f64 / 5.0;
                dft5_re[k][n] = a5.cos() as f32;
                dft5_im[k][n] = a5.sin() as f32;
                let a25 = -2.0 * std::f64::consts::PI * (k * n) as f64 / 25.0;
                tw25_re[k][n] = a25.cos() as f32;
                tw25_im[k][n] = a25.sin() as f32;
            }
        }

        let mut fft16_re = [0.0_f32; 8];
        let mut fft16_im = [0.0_f32; 8];
        for k in 0..8 {
            let angle = -2.0 * std::f64::consts::PI * (k as f64) / 16.0;
            fft16_re[k] = angle.cos() as f32;
            fft16_im[k] = angle.sin() as f32;
        }

        let mut tw400_re = [[0.0_f32; 25]; 16];
        let mut tw400_im = [[0.0_f32; 25]; 16];
        for r in 0..16 {
            for c in 0..25 {
                let angle = -2.0 * std::f64::consts::PI * (r * c) as f64 / 400.0;
                tw400_re[r][c] = angle.cos() as f32;
                tw400_im[r][c] = angle.sin() as f32;
            }
        }

        WhisperMelTables {
            hann,
            mel_filters,
            mel_ranges,
            dft5_re,
            dft5_im,
            tw25_re,
            tw25_im,
            fft16_re,
            fft16_im,
            tw400_re,
            tw400_im,
        }
    })
}

/// In-place 16-point radix-2 complex FFT.
#[inline]
fn fft16_in_place(re: &mut [f32; 16], im: &mut [f32; 16], w_re: &[f32; 8], w_im: &[f32; 8]) {
    // Bit-reversal permutation for N = 16.
    const BITREV: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
    let mut tr = [0.0_f32; 16];
    let mut ti = [0.0_f32; 16];
    for i in 0..16 {
        tr[i] = re[BITREV[i]];
        ti[i] = im[BITREV[i]];
    }
    *re = tr;
    *im = ti;

    // 4 butterfly stages (len = 2, 4, 8, 16).
    let mut half = 1usize;
    let mut step = 8usize;
    while half < 16 {
        let len = half * 2;
        let mut base = 0usize;
        while base < 16 {
            for j in 0..half {
                let tw_idx = j * step;
                let wr = w_re[tw_idx];
                let wi = w_im[tw_idx];
                let u_re = re[base + j];
                let u_im = im[base + j];
                let vr = re[base + j + half];
                let vi = im[base + j + half];
                let t_re = vr * wr - vi * wi;
                let t_im = vr * wi + vi * wr;
                re[base + j] = u_re + t_re;
                im[base + j] = u_im + t_im;
                re[base + j + half] = u_re - t_re;
                im[base + j + half] = u_im - t_im;
            }
            base += len;
        }
        half = len;
        step >>= 1;
    }
}

/// Exact 5-point complex DFT (`exp(-j * 2*pi*k*m / 5)`) using Winograd's 8-real-multiply
/// register formulation instead of 25 complex multiplies (100 real multiplies).
#[inline(always)]
fn dft5(xr: [f32; 5], xi: [f32; 5]) -> ([f32; 5], [f32; 5]) {
    const C1: f32 = 0.309_017;       // cos(2*pi/5)
    const C2: f32 = -0.809_017;      // cos(4*pi/5)
    const S1: f32 = 0.951_056_54;    // sin(2*pi/5)
    const S2: f32 = 0.587_785_24;    // sin(4*pi/5)

    let t1r = xr[1] + xr[4];
    let t1i = xi[1] + xi[4];
    let t2r = xr[2] + xr[3];
    let t2i = xi[2] + xi[3];
    let t3r = xr[1] - xr[4];
    let t3i = xi[1] - xi[4];
    let t4r = xr[2] - xr[3];
    let t4i = xi[2] - xi[3];

    let y0r = xr[0] + t1r + t2r;
    let y0i = xi[0] + t1i + t2i;

    let m1r = xr[0] + C1 * t1r + C2 * t2r;
    let m1i = xi[0] + C1 * t1i + C2 * t2i;
    let m2r = xr[0] + C2 * t1r + C1 * t2r;
    let m2i = xi[0] + C2 * t1i + C1 * t2i;

    let s1r = S1 * t3r + S2 * t4r;
    let s1i = S1 * t3i + S2 * t4i;
    let s2r = S2 * t3r - S1 * t4r;
    let s2i = S2 * t3i - S1 * t4i;

    let re = [y0r, m1r + s1i, m2r + s2i, m2r - s2i, m1r - s1i];
    let im = [y0i, m1i - s1r, m2i - s2r, m2i + s2r, m1i + s1r];
    (re, im)
}

/// Computes the 201-bin power spectra `|A[k]|^2` and `|B[k]|^2` for TWO real 400-sample windowed
/// frames simultaneously using ONE 16×25 mixed-radix complex FFT (`z[n] = a[n] + j*b[n]`),
/// Winograd 5-point DFTs, and Hermitian symmetry unpacking.
fn power_spectrum_400_pair(
    frame_a: &[f32; SMART_TURN_N_FFT],
    frame_b: &[f32; SMART_TURN_N_FFT],
    tables: &WhisperMelTables,
    out_a: &mut [f32; SMART_TURN_FREQ_BINS],
    out_b: &mut [f32; SMART_TURN_FREQ_BINS],
) {
    // Stage 1: For each column n2 in 0..25, take 16-point complex FFT of a[n] + j*b[n],
    // then multiply by twiddle W_400^(k1 * n2).
    let mut mid_re = [[0.0_f32; 25]; 16];
    let mut mid_im = [[0.0_f32; 25]; 16];

    for n2 in 0..25 {
        let mut col_re = [0.0_f32; 16];
        let mut col_im = [0.0_f32; 16];
        for n1 in 0..16 {
            let idx = n1 * 25 + n2;
            col_re[n1] = frame_a[idx];
            col_im[n1] = frame_b[idx];
        }
        fft16_in_place(&mut col_re, &mut col_im, &tables.fft16_re, &tables.fft16_im);
        for k1 in 0..16 {
            let wr = tables.tw400_re[k1][n2];
            let wi = tables.tw400_im[k1][n2];
            let vr = col_re[k1];
            let vi = col_im[k1];
            mid_re[k1][n2] = vr * wr - vi * wi;
            mid_im[k1][n2] = vr * wi + vi * wr;
        }
    }

    // Stage 2: For each row k1 in 0..16, compute 25-point FFT via 5×5 Winograd radix-5 -> Z[0..400].
    let mut z_re = [0.0_f32; SMART_TURN_N_FFT];
    let mut z_im = [0.0_f32; SMART_TURN_N_FFT];
    for k1 in 0..16 {
        let r = &mid_re[k1];
        let im = &mid_im[k1];
        let mut sub_re = [[0.0_f32; 5]; 5];
        let mut sub_im = [[0.0_f32; 5]; 5];
        for c in 0..5 {
            let (yr, yi) = dft5(
                [r[c], r[5 + c], r[10 + c], r[15 + c], r[20 + c]],
                [im[c], im[5 + c], im[10 + c], im[15 + c], im[20 + c]],
            );
            for r1 in 0..5 {
                let tr = tables.tw25_re[r1][c];
                let ti = tables.tw25_im[r1][c];
                sub_re[r1][c] = yr[r1] * tr - yi[r1] * ti;
                sub_im[r1][c] = yr[r1] * ti + yi[r1] * tr;
            }
        }
        for r1 in 0..5 {
            let (yr, yi) = dft5(sub_re[r1], sub_im[r1]);
            for r2 in 0..5 {
                let bin = k1 + 16 * (r1 + 5 * r2);
                z_re[bin] = yr[r2];
                z_im[bin] = yi[r2];
            }
        }
    }

    // Unpack real spectra A[0..=200] and B[0..=200] from Z[0..400].
    out_a[0] = z_re[0] * z_re[0];
    out_b[0] = z_im[0] * z_im[0];
    let nyq = SMART_TURN_N_FFT / 2; // 200
    out_a[nyq] = z_re[nyq] * z_re[nyq];
    out_b[nyq] = z_im[nyq] * z_im[nyq];
    for k in 1..nyq {
        let nk = SMART_TURN_N_FFT - k;
        let zr_k = z_re[k];
        let zi_k = z_im[k];
        let zr_nk = z_re[nk];
        let zi_nk = z_im[nk];
        let ar = 0.5 * (zr_k + zr_nk);
        let ai = 0.5 * (zi_k - zi_nk);
        let br = 0.5 * (zi_k + zi_nk);
        let bi = 0.5 * (zr_nk - zr_k);
        out_a[k] = ar * ar + ai * ai;
        out_b[k] = br * br + bi * bi;
    }
}

/// Computes the 201-bin power spectrum `|X[k]|^2` of a real 400-sample windowed frame
/// using a Cooley-Tukey 16×25 mixed-radix FFT (`N = 400 = N1 * N2`, `N1 = 16, N2 = 25`).
fn power_spectrum_400(frame: &[f32; SMART_TURN_N_FFT], tables: &WhisperMelTables, out_power: &mut [f32; SMART_TURN_FREQ_BINS]) {
    // Stage 1: For each column n2 in 0..25, take 16-point FFT of x[n1 * 25 + n2] (real input),
    // then multiply by twiddle W_400^(k1 * n2).
    let mut mid_re = [[0.0_f32; 25]; 16];
    let mut mid_im = [[0.0_f32; 25]; 16];

    for n2 in 0..25 {
        let mut col_re = [0.0_f32; 16];
        let mut col_im = [0.0_f32; 16];
        for n1 in 0..16 {
            col_re[n1] = frame[n1 * 25 + n2];
        }
        fft16_in_place(&mut col_re, &mut col_im, &tables.fft16_re, &tables.fft16_im);
        for k1 in 0..16 {
            let wr = tables.tw400_re[k1][n2];
            let wi = tables.tw400_im[k1][n2];
            let vr = col_re[k1];
            let vi = col_im[k1];
            mid_re[k1][n2] = vr * wr - vi * wi;
            mid_im[k1][n2] = vr * wi + vi * wr;
        }
    }

    // Stage 2: For each row k1 in 0..16, compute 25-point FFT via 5×5 radix-5 Cooley-Tukey
    // -> frequency bin k = k1 + 16 * (r1 + 5 * r2). Only bins k < 201 are needed.
    for k1 in 0..16 {
        let row_re = &mid_re[k1];
        let row_im = &mid_im[k1];
        let mut sub_re = [[0.0_f32; 5]; 5];
        let mut sub_im = [[0.0_f32; 5]; 5];
        for c in 0..5 {
            for r1 in 0..5 {
                let w_re = &tables.dft5_re[r1];
                let w_im = &tables.dft5_im[r1];
                let mut sr = 0.0_f32;
                let mut si = 0.0_f32;
                for m in 0..5 {
                    let idx = m * 5 + c;
                    let ar = row_re[idx];
                    let ai = row_im[idx];
                    let br = w_re[m];
                    let bi = w_im[m];
                    sr += ar * br - ai * bi;
                    si += ar * bi + ai * br;
                }
                let tr = tables.tw25_re[r1][c];
                let ti = tables.tw25_im[r1][c];
                sub_re[r1][c] = sr * tr - si * ti;
                sub_im[r1][c] = sr * ti + si * tr;
            }
        }
        for r1 in 0..5 {
            let sr_row = &sub_re[r1];
            let si_row = &sub_im[r1];
            for r2 in 0..5 {
                let k2 = r1 + 5 * r2;
                let bin = k1 + 16 * k2;
                if bin >= SMART_TURN_FREQ_BINS {
                    break;
                }
                let w_re = &tables.dft5_re[r2];
                let w_im = &tables.dft5_im[r2];
                let mut sum_re = 0.0_f32;
                let mut sum_im = 0.0_f32;
                for c in 0..5 {
                    let ar = sr_row[c];
                    let ai = si_row[c];
                    let br = w_re[c];
                    let bi = w_im[c];
                    sum_re += ar * br - ai * bi;
                    sum_im += ar * bi + ai * br;
                }
                out_power[bin] = sum_re * sum_re + sum_im * sum_im;
            }
        }
    }
}

/// Extracts the exact `[80, 800]` (64,000 float32) log-mel spectrogram expected by the
/// Smart Turn ONNX model (input `"input_features"` of shape `[1, 80, 800]`).
///
/// Steps (matching `pipecat-ai/smart-turn/inference.py` + `WhisperFeatureExtractor(chunk_length=8, do_normalize=True)`):
/// 1. Truncate to last 8 seconds (128,000 samples) or left-pad with zeros so speech ends at right edge.
/// 2. Zero-mean / unit-variance normalize across the 128,000-sample waveform (`(x - mean) / sqrt(var + 1e-7)`).
/// 3. Center reflect-pad by 200 samples (`n_fft / 2`), compute 800 STFT frames (`n_fft=400, hop=160`, periodic Hann).
/// 4. Multiply power spectrum by 80-band Slaney mel filterbank (`0..8000 Hz`).
/// 5. Apply Whisper log10 dynamic-range clamping (`max(log10(max(x, 1e-10)), global_max - 8.0)`) and `(x + 4.0) / 4.0`.
pub fn extract_smart_turn_mel_features(pcm_16k: &[f32]) -> Vec<f32> {
    let tables = whisper_mel_tables();

    // 1. Build 8-second window directly inside the reflect-padded buffer (single ~514 KB alloc
    //    instead of allocating two separate 512 KB buffers and copying between them).
    let pad = SMART_TURN_N_FFT / 2;
    let mut padded = vec![0.0_f32; SMART_TURN_WINDOW_SAMPLES + 2 * pad];
    let left_zero_offset = if pcm_16k.len() >= SMART_TURN_WINDOW_SAMPLES {
        let start = pcm_16k.len() - SMART_TURN_WINDOW_SAMPLES;
        for (dst, &s) in padded[pad..pad + SMART_TURN_WINDOW_SAMPLES]
            .iter_mut()
            .zip(&pcm_16k[start..])
        {
            *dst = if s.is_finite() { s } else { 0.0 };
        }
        0usize
    } else if !pcm_16k.is_empty() {
        let offset = SMART_TURN_WINDOW_SAMPLES - pcm_16k.len();
        for (dst, &s) in padded[pad + offset..pad + SMART_TURN_WINDOW_SAMPLES]
            .iter_mut()
            .zip(pcm_16k.iter())
        {
            *dst = if s.is_finite() { s } else { 0.0 };
        }
        offset
    } else {
        SMART_TURN_WINDOW_SAMPLES
    };

    // 2. Zero-mean / unit-variance waveform normalization (`do_normalize=True`).
    let window = &mut padded[pad..pad + SMART_TURN_WINDOW_SAMPLES];
    let n_f64 = SMART_TURN_WINDOW_SAMPLES as f64;
    let sum: f64 = window.iter().map(|&x| x as f64).sum();
    let mean = sum / n_f64;
    let var: f64 = window
        .iter()
        .map(|&x| {
            let d = x as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n_f64;
    if var > 1e-12 {
        let inv_std = (1.0 / (var + 1e-7).sqrt()) as f32;
        let mean_f32 = mean as f32;
        for x in window.iter_mut() {
            *x = (*x - mean_f32) * inv_std;
        }
    } else {
        window.fill(0.0);
    }

    // 3. Reflect-pad by pad = n_fft / 2 = 200 samples on both sides (matches PyTorch/numpy reflect pad).
    for i in 0..pad {
        padded[i] = padded[pad + (pad - i)];
    }
    let last_idx = pad + SMART_TURN_WINDOW_SAMPLES - 1;
    for i in 0..pad {
        padded[pad + SMART_TURN_WINDOW_SAMPLES + i] = padded[last_idx - 1 - i];
    }

    // 4. Compute 800 frames of 80-bin log10 mel spectrogram stored in row-major `[80, 800]`.
    //    When the utterance is shorter than 8s, the entire left-padded prefix (including its
    //    reflect pad when `left_zero_offset > pad`) is bit-for-bit constant, so every leading
    //    frame fully inside `padded[0..pad + left_zero_offset]` produces the exact same mel
    //    column as frame 0. Computing it once skips 50-75% of STFT work on typical 1-4s turns.
    let const_prefix_frames = if left_zero_offset > pad {
        let const_end = pad + left_zero_offset;
        if const_end >= SMART_TURN_N_FFT {
            (((const_end - SMART_TURN_N_FFT) / SMART_TURN_HOP_LENGTH) + 1)
                .min(SMART_TURN_N_FRAMES)
        } else {
            0
        }
    } else {
        0
    };

    let mut features = vec![0.0_f32; SMART_TURN_N_MELS * SMART_TURN_N_FRAMES];
    let mut frame_a = [0.0_f32; SMART_TURN_N_FFT];
    let mut frame_b = [0.0_f32; SMART_TURN_N_FFT];
    let mut power_a = [0.0_f32; SMART_TURN_FREQ_BINS];
    let mut power_b = [0.0_f32; SMART_TURN_FREQ_BINS];
    let mut global_max = f32::NEG_INFINITY;

    let write_mel_column = |t: usize,
                            power: &[f32; SMART_TURN_FREQ_BINS],
                            features: &mut [f32],
                            global_max: &mut f32| {
        for m in 0..SMART_TURN_N_MELS {
            let (k_start, k_end) = tables.mel_ranges[m];
            let mut acc = 0.0_f32;
            let row_offset = m * SMART_TURN_FREQ_BINS;
            let row = &tables.mel_filters[row_offset + k_start..row_offset + k_end];
            for (&w, &p) in row.iter().zip(&power[k_start..k_end]) {
                acc += w * p;
            }
            let log_val = acc.max(1e-10).log10();
            if log_val > *global_max {
                *global_max = log_val;
            }
            features[m * SMART_TURN_N_FRAMES + t] = log_val;
        }
    };

    let compute_single_frame = |t: usize,
                                frame_buf: &mut [f32; SMART_TURN_N_FFT],
                                power: &mut [f32; SMART_TURN_FREQ_BINS],
                                features: &mut [f32],
                                global_max: &mut f32| {
        let start = t * SMART_TURN_HOP_LENGTH;
        let slice = &padded[start..start + SMART_TURN_N_FFT];
        for i in 0..SMART_TURN_N_FFT {
            frame_buf[i] = slice[i] * tables.hann[i];
        }
        power_spectrum_400(frame_buf, tables, power);
        write_mel_column(t, power, features, global_max);
    };

    let start_t = if const_prefix_frames > 1 {
        compute_single_frame(0, &mut frame_a, &mut power_a, &mut features, &mut global_max);
        for m in 0..SMART_TURN_N_MELS {
            let row_base = m * SMART_TURN_N_FRAMES;
            let val = features[row_base];
            features[row_base + 1..row_base + const_prefix_frames].fill(val);
        }
        const_prefix_frames
    } else {
        0
    };

    let mut t = start_t;
    while t + 1 < SMART_TURN_N_FRAMES {
        let start_a = t * SMART_TURN_HOP_LENGTH;
        let start_b = (t + 1) * SMART_TURN_HOP_LENGTH;
        let slice_a = &padded[start_a..start_a + SMART_TURN_N_FFT];
        let slice_b = &padded[start_b..start_b + SMART_TURN_N_FFT];
        for i in 0..SMART_TURN_N_FFT {
            let w = tables.hann[i];
            frame_a[i] = slice_a[i] * w;
            frame_b[i] = slice_b[i] * w;
        }
        power_spectrum_400_pair(&frame_a, &frame_b, tables, &mut power_a, &mut power_b);
        write_mel_column(t, &power_a, &mut features, &mut global_max);
        write_mel_column(t + 1, &power_b, &mut features, &mut global_max);
        t += 2;
    }
    if t < SMART_TURN_N_FRAMES {
        compute_single_frame(t, &mut frame_a, &mut power_a, &mut features, &mut global_max);
    }

    // 5. Dynamic range clamp & Whisper scaling: `max(x, global_max - 8.0)`, then `(x + 4.0) / 4.0`.
    let floor = global_max - 8.0;
    for v in features.iter_mut() {
        *v = (v.max(floor) + 4.0) * 0.25;
    }

    features
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_questions_and_imperatives_score_fast_send() {
        let signals = TurnContextSignals {
            has_selected_text: false,
            idle_keyboard_secs: 2.5,
            focused_element_editable: false,
            in_active_call: false,
            speech_duration_secs: 1.8,
        };

        let eval_q = compute_adaptive_turn_score(
            Some(0.92),
            "What am I looking at right now?",
            &signals,
        );
        assert_eq!(eval_q.decision, TurnDecision::WaitMs(FAST_SEND_WAIT_MS));
        assert!(eval_q.combined_score >= 0.85, "got {}", eval_q.combined_score);

        // Even without Whisper punctuation, preposition-stranding questions ("looking at") are complete!
        let eval_no_punct = compute_adaptive_turn_score(
            Some(0.90),
            "What am I looking at",
            &signals,
        );
        assert_eq!(
            eval_no_punct.decision,
            TurnDecision::WaitMs(FAST_SEND_WAIT_MS)
        );

        let eval_imp = compute_adaptive_turn_score(
            Some(0.88),
            "Explain this",
            &TurnContextSignals {
                has_selected_text: true,
                idle_keyboard_secs: 2.0,
                speech_duration_secs: 0.9,
                ..Default::default()
            },
        );
        assert_eq!(eval_imp.decision, TurnDecision::WaitMs(FAST_SEND_WAIT_MS));
    }

    #[test]
    fn incomplete_clauses_and_trailing_conjunctions_hold_even_with_high_eou() {
        let signals = TurnContextSignals {
            idle_keyboard_secs: 3.0,
            speech_duration_secs: 1.5,
            ..Default::default()
        };

        for phrase in [
            "Can you check why this...",
            "What is the error and",
            "Tell me about the",
            "Can you",
            "Explain how to",
            "I think the bug is because",
            "Wait let me see,",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), phrase, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "expected Hold for incomplete phrase `{phrase}`, got {eval:?}"
            );
        }
    }

    #[test]
    fn setup_declarative_gets_breathing_room_not_premature_fast_send() {
        let signals = TurnContextSignals {
            idle_keyboard_secs: 2.0,
            speech_duration_secs: 2.1,
            ..Default::default()
        };
        let eval = compute_adaptive_turn_score(
            Some(0.68),
            "I'm looking at this GitHub repo.",
            &signals,
        );
        assert_eq!(
            eval.decision,
            TurnDecision::WaitMs(BREATHING_ROOM_WAIT_MS),
            "setup statement should wait breathing room, got {eval:?}"
        );
    }

    #[test]
    fn filler_active_call_and_editable_caret_always_suppress_auto_send() {
        let signals = TurnContextSignals {
            idle_keyboard_secs: 5.0,
            speech_duration_secs: 1.0,
            ..Default::default()
        };

        for filler in ["", "   ", "um", "uh hmm", "wait a second", "hold on", "okay"] {
            let eval = compute_adaptive_turn_score(Some(0.99), filler, &signals);
            assert_eq!(eval.decision, TurnDecision::Hold, "filler `{filler}` must Hold");
        }

        let call_eval = compute_adaptive_turn_score(
            Some(0.99),
            "What am I looking at right now?",
            &TurnContextSignals {
                in_active_call: true,
                ..signals
            },
        );
        assert_eq!(call_eval.decision, TurnDecision::Hold);
        assert_eq!(call_eval.suppressed_reason, Some("active_call"));

        let caret_eval = compute_adaptive_turn_score(
            Some(0.99),
            "What am I looking at right now?",
            &TurnContextSignals {
                focused_element_editable: true,
                ..signals
            },
        );
        assert_eq!(caret_eval.decision, TurnDecision::Hold);
        assert_eq!(caret_eval.suppressed_reason, Some("editable_caret"));
    }

    #[test]
    fn pure_linguistic_fallback_works_without_onnx_model() {
        let signals = TurnContextSignals {
            has_selected_text: true,
            idle_keyboard_secs: 2.0,
            speech_duration_secs: 1.4,
            ..Default::default()
        };
        let eval = compute_adaptive_turn_score(None, "Summarize this section?", &signals);
        assert_eq!(
            eval.decision,
            TurnDecision::WaitMs(FALLBACK_FAST_SEND_WAIT_MS)
        );
        let incomplete = compute_adaptive_turn_score(None, "Summarize this and", &signals);
        assert_eq!(incomplete.decision, TurnDecision::Hold);
    }

    #[test]
    fn short_ai_agent_directives_and_confirmations_trigger_auto_submit() {
        let signals = TurnContextSignals {
            idle_keyboard_secs: 2.0,
            speech_duration_secs: 1.0,
            ..Default::default()
        };
        for phrase in [
            "Yes, go ahead.",
            "Implement this.",
            "Run the tests",
            "Commit and push",
            "Sounds good.",
            "Go ahead",
        ] {
            let eval_onnx = compute_adaptive_turn_score(Some(0.85), phrase, &signals);
            assert!(
                matches!(eval_onnx.decision, TurnDecision::WaitMs(_)),
                "expected WaitMs for AI agent directive `{phrase}` with ONNX, got {eval_onnx:?}"
            );
            let eval_fallback = compute_adaptive_turn_score(None, phrase, &signals);
            assert!(
                matches!(eval_fallback.decision, TurnDecision::WaitMs(_)),
                "expected WaitMs for AI agent directive `{phrase}` in fallback mode, got {eval_fallback:?}"
            );
        }
    }

    #[test]
    fn multi_sentence_questions_and_imperatives_score_complete_even_before_terminal_question_mark() {
        let signals = TurnContextSignals {
            idle_keyboard_secs: 2.0,
            speech_duration_secs: 5.0,
            ..Default::default()
        };
        // Exact repro from session 00d6aa2b: streaming held back `?` after a multi-sentence prompt.
        let unpunctuated = "the... pill for... summarization on Chrome is not very good right now. Is there any way to improve this";
        assert!(
            syntactic_closure_score(unpunctuated) >= 0.85,
            "expected trailing interrogative sentence to score >= 0.85, got {}",
            syntactic_closure_score(unpunctuated)
        );
        let eval_q = compute_adaptive_turn_score(Some(0.60), unpunctuated, &signals);
        assert!(
            matches!(eval_q.decision, TurnDecision::WaitMs(_)),
            "expected WaitMs for multi-sentence question without `?`, got {eval_q:?}"
        );

        let imperative_tail = "The build failed on CI. Fix the unused import in lib.rs";
        assert!(syntactic_closure_score(imperative_tail) >= 0.85);

        // Incomplete trailing sentence must still Hold.
        let incomplete_tail = "The pill on Chrome is slow. Is there any way to";
        let eval_inc = compute_adaptive_turn_score(Some(0.95), incomplete_tail, &signals);
        assert_eq!(eval_inc.decision, TurnDecision::Hold);
    }

    #[test]
    fn mid_sentence_restart_never_fast_fires_and_external_timing_is_calm() {
        let signals = TurnContextSignals {
            idle_keyboard_secs: 2.0,
            speech_duration_secs: 2.0,
            ..Default::default()
        };
        assert!(has_mid_sentence_restart(
            "for auto-submit, can we What do they say?"
        ));
        let eval = compute_adaptive_turn_score(
            Some(0.70),
            "for auto-submit, can we What do they say?",
            &signals,
        );
        assert_ne!(
            eval.decision,
            TurnDecision::WaitMs(FAST_SEND_WAIT_MS),
            "mid-sentence restart must never fast-fire: {eval:?}"
        );
        assert_eq!(
            external_dictation_countdown_ms(TurnDecision::WaitMs(FAST_SEND_WAIT_MS), 0.90),
            Some(EXTERNAL_FAST_SEND_WAIT_MS)
        );
        assert_eq!(
            external_dictation_countdown_ms(TurnDecision::WaitMs(FAST_SEND_WAIT_MS), 0.82),
            Some(EXTERNAL_FAST_SEND_WAIT_MS)
        );
        // Smooth linear interpolation across [0.55, 0.82]: floor at 0.55, midpoint at 0.685,
        // confident turn at 0.71 (~1867 ms) avoids the jarring 900 ms binary cliff.
        assert_eq!(
            external_dictation_countdown_ms(TurnDecision::WaitMs(BREATHING_ROOM_WAIT_MS), 0.55),
            Some(EXTERNAL_BREATHING_ROOM_WAIT_MS)
        );
        assert_eq!(
            external_dictation_countdown_ms(TurnDecision::WaitMs(BREATHING_ROOM_WAIT_MS), 0.685),
            Some((EXTERNAL_BREATHING_ROOM_WAIT_MS + EXTERNAL_FAST_SEND_WAIT_MS) / 2)
        );
        let mid_71 =
            external_dictation_countdown_ms(TurnDecision::WaitMs(BREATHING_ROOM_WAIT_MS), 0.71)
                .unwrap();
        assert!(
            (1_800..=1_920).contains(&mid_71),
            "expected smooth mid-confidence countdown around 1867ms, got {mid_71}ms"
        );
        assert_eq!(external_dictation_countdown_ms(TurnDecision::Hold, 0.3), None);
        assert_eq!(
            external_dictation_remaining_ms(TurnDecision::WaitMs(FAST_SEND_WAIT_MS), 0.90, 400),
            Some(EXTERNAL_FAST_SEND_WAIT_MS - 400)
        );
        assert_eq!(
            external_dictation_remaining_ms(TurnDecision::WaitMs(FAST_SEND_WAIT_MS), 0.90, 1_800),
            Some(EXTERNAL_MIN_COUNTDOWN_MS)
        );
        assert_eq!(
            external_dictation_remaining_ms(
                TurnDecision::WaitMs(BREATHING_ROOM_WAIT_MS),
                0.55,
                1_200
            ),
            Some(EXTERNAL_BREATHING_ROOM_WAIT_MS - 1_200)
        );
        assert_eq!(
            external_dictation_remaining_ms(
                TurnDecision::WaitMs(BREATHING_ROOM_WAIT_MS),
                0.55,
                1_650
            ),
            Some(EXTERNAL_MIN_COUNTDOWN_MS)
        );
        assert_eq!(
            external_dictation_remaining_ms(TurnDecision::Hold, 0.3, 1_000),
            None
        );

        // Adaptive speech cadence bias adjusts external countdown cleanly within [-250, +450] ms
        // and always preserves `EXTERNAL_MIN_COUNTDOWN_MS`.
        assert_eq!(
            external_dictation_remaining_ms_with_bias(
                TurnDecision::WaitMs(FAST_SEND_WAIT_MS),
                0.90,
                400,
                200,
            ),
            Some(EXTERNAL_FAST_SEND_WAIT_MS + 200 - 400)
        );
        assert_eq!(
            external_dictation_remaining_ms_with_bias(
                TurnDecision::WaitMs(FAST_SEND_WAIT_MS),
                0.90,
                200,
                -200,
            ),
            Some(EXTERNAL_FAST_SEND_WAIT_MS - 200 - 200)
        );
        // Extreme biases are clamped to [-250, +450] ms.
        assert_eq!(
            external_dictation_remaining_ms_with_bias(
                TurnDecision::WaitMs(FAST_SEND_WAIT_MS),
                0.90,
                400,
                2_000,
            ),
            Some(EXTERNAL_FAST_SEND_WAIT_MS + 450 - 400)
        );
        assert_eq!(
            external_dictation_remaining_ms_with_bias(
                TurnDecision::WaitMs(BREATHING_ROOM_WAIT_MS),
                0.55,
                400,
                -2_000,
            ),
            Some(EXTERNAL_BREATHING_ROOM_WAIT_MS - 250 - 400)
        );
        // Negative bias never drops below EXTERNAL_MIN_COUNTDOWN_MS.
        assert_eq!(
            external_dictation_remaining_ms_with_bias(
                TurnDecision::WaitMs(FAST_SEND_WAIT_MS),
                0.90,
                1_800,
                -250,
            ),
            Some(EXTERNAL_MIN_COUNTDOWN_MS)
        );
        assert_eq!(
            external_dictation_remaining_ms_with_bias(TurnDecision::Hold, 0.3, 1_000, 250),
            None
        );
    }

    #[test]
    fn generalized_wh_clauses_phrasal_verbs_and_terminal_adverbs_submit_cleanly() {
        let signals = TurnContextSignals {
            idle_keyboard_secs: 2.0,
            speech_duration_secs: 3.0,
            ..Default::default()
        };

        // Real-world utterances with embedded wh-clauses, phrasal verbs, elliptical closures,
        // and valid terminal adverbs that previously deadlocked on TRAILING_INCOMPLETE_WORDS.
        for complete in [
            "Yeah, let's make this and let me try it out also to see what the flow looks like.",
            "Can we kind of envision this workflow and what it would look like",
            "Check what the options are.",
            "See what it does.",
            "Tell me what this is about.",
            "Tell me where the bug is.",
            "Show me what we have.",
            "Looks good though.",
            "We fixed that already.",
            "Turn it on.",
            "Sign in.",
            "What's going on?",
            "Should we do this or not?",
            "I think so.",
            "Yes, we can.",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.86), complete, &signals);
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "expected WaitMs for complete utterance `{complete}`, got {eval:?}"
            );
        }

        // Genuinely incomplete clauses MUST still Hold even with high acoustic p_eou.
        for incomplete in [
            "Yeah, let's make this and",
            "It looks like",
            "Let's run the tests before",
            "Tell me about",
            "What is the best way to",
            "Can you help me to",
            "I think we should",
            "Check the",
            "Put this in",
            "How do I fix the bug in",
            "Why is this failing with",
            "When we deploy a new version of",
            "Where is the list of",
            "What if the user is",
            "How do we make sure the server will",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), incomplete, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "expected Hold for incomplete utterance `{incomplete}`, got {eval:?}"
            );
        }

        // NaN acoustic p_eou must fall back cleanly instead of producing NaN combined_score.
        let nan_eval = compute_adaptive_turn_score(Some(f32::NAN), "Explain this error?", &signals);
        assert!(nan_eval.combined_score.is_finite());
        assert!(matches!(nan_eval.decision, TurnDecision::WaitMs(_)));

        // Soft-ambiguous punctuated sentence: acoustic prosody breaks the tie!
        // High p_eou -> calm breathing-room countdown; low p_eou -> Hold.
        let punctuated_ambiguous = "We tried that approach before.";
        let high_eou = compute_adaptive_turn_score(Some(0.92), punctuated_ambiguous, &signals);
        assert_eq!(
            high_eou.decision,
            TurnDecision::WaitMs(BREATHING_ROOM_WAIT_MS),
            "high p_eou should allow breathing-room send for `{punctuated_ambiguous}`, got {high_eou:?}"
        );
        let low_eou = compute_adaptive_turn_score(Some(0.35), punctuated_ambiguous, &signals);
        assert_eq!(
            low_eou.decision,
            TurnDecision::Hold,
            "low p_eou should Hold for `{punctuated_ambiguous}`, got {low_eou:?}"
        );
    }

    #[test]
    fn mixed_radix_400_fft_matches_direct_dft_to_1e_4() {
        let tables = whisper_mel_tables();
        let mut frame = [0.0_f32; SMART_TURN_N_FFT];
        for (i, sample) in frame.iter_mut().enumerate() {
            let t = i as f32 / SMART_TURN_SAMPLE_RATE as f32;
            *sample = ((2.0 * PI * 440.0 * t).sin() + 0.5 * (2.0 * PI * 1320.0 * t).cos())
                * tables.hann[i];
        }
        let mut fast_power = [0.0_f32; SMART_TURN_FREQ_BINS];
        power_spectrum_400(&frame, tables, &mut fast_power);

        for k in [0, 1, 11, 33, 100, 199, 200] {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (n, &x) in frame.iter().enumerate() {
                let angle = -2.0 * std::f64::consts::PI * (k * n) as f64 / 400.0;
                re += x as f64 * angle.cos();
                im += x as f64 * angle.sin();
            }
            let expected = (re * re + im * im) as f32;
            let diff = (fast_power[k] - expected).abs();
            assert!(
                diff < 1e-2 * expected.max(1.0),
                "bin {k}: fast={} expected={} diff={diff}",
                fast_power[k],
                expected
            );
        }
    }

    #[test]
    fn extract_smart_turn_mel_features_shape_range_and_left_padding() {
        // 1 second of 440 Hz tone -> should be left-padded into frames 700..800, silent in 0..690.
        let n = SMART_TURN_SAMPLE_RATE;
        let pcm: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 440.0 * i as f32 / SMART_TURN_SAMPLE_RATE as f32).sin() * 0.5)
            .collect();
        let mel = extract_smart_turn_mel_features(&pcm);
        assert_eq!(mel.len(), SMART_TURN_N_MELS * SMART_TURN_N_FRAMES);
        assert!(mel.iter().all(|v| v.is_finite()));

        // Energy in right-edge frames (speech end) must be strictly higher than left-padded frames,
        // especially at the 440 Hz peak mel bin.
        let left_max = (0..SMART_TURN_N_MELS)
            .map(|m| mel[m * SMART_TURN_N_FRAMES + 50])
            .fold(f32::NEG_INFINITY, f32::max);
        let right_max = (0..SMART_TURN_N_MELS)
            .map(|m| mel[m * SMART_TURN_N_FRAMES + 750])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            right_max > left_max + 0.5,
            "expected right-aligned speech peak > left pad: left_max={left_max} right_max={right_max}"
        );
    }

    #[test]
    fn hold_retry_schedule_avoids_immediate_recheck_and_sustained_silence_unblocks_complete_questions() {
        let signals = TurnContextSignals {
            has_selected_text: false,
            idle_keyboard_secs: 2.0,
            focused_element_editable: false,
            in_active_call: false,
            speech_duration_secs: 12.0,
        };
        // Exact repro from flag-20261226-052516: complete question (`syntactic = 0.93`) with
        // low early acoustic `p_eou = 0.05` after pause-polish at 1526ms silence.
        let q = "So yeah, can we figure out a good structure for this?";
        let eval_1526 = compute_adaptive_turn_score(Some(0.05), q, &signals);
        assert_eq!(eval_1526.decision, TurnDecision::Hold);
        assert!(eval_1526.syntactic_score >= 0.85);

        // Must schedule retry ~900ms later (~2426ms), NOT immediately at 1250ms (81ms later).
        let retry_at = next_hold_retry_silence_ms(&eval_1526, 1_526).expect("should schedule retry");
        assert_eq!(retry_at, 2_426);

        // Still Hold before 2.2s sustained silence threshold.
        let before_override = apply_sustained_silence_override(eval_1526, 1_611);
        assert_eq!(before_override.decision, TurnDecision::Hold);

        // Once unbroken silence reaches 2.4s, complete question upgrades cleanly to breathing-room WaitMs.
        let after_override = apply_sustained_silence_override(eval_1526, 2_426);
        assert_eq!(
            after_override.decision,
            TurnDecision::WaitMs(BREATHING_ROOM_WAIT_MS)
        );
        assert!(after_override.combined_score >= 0.55);
        assert_eq!(next_hold_retry_silence_ms(&after_override, 2_426), None);

        // Safety guards: incomplete clauses and setup declaratives must NEVER be overridden or retried.
        let incomplete = compute_adaptive_turn_score(Some(0.05), "I want to check because", &signals);
        assert_eq!(incomplete.decision, TurnDecision::Hold);
        assert_eq!(next_hold_retry_silence_ms(&incomplete, 500), None);
        assert_eq!(
            apply_sustained_silence_override(incomplete, 3_000).decision,
            TurnDecision::Hold
        );

        let setup = compute_adaptive_turn_score(Some(0.05), "I'm looking at this repo.", &signals);
        assert_eq!(setup.decision, TurnDecision::Hold);
        assert_eq!(
            apply_sustained_silence_override(setup, 3_000).decision,
            TurnDecision::Hold
        );
    }

    #[test]
    fn demonstrative_that_relative_prepositions_and_declarative_sustained_silence_auto_submit() {
        let signals = TurnContextSignals {
            has_selected_text: false,
            idle_keyboard_secs: 2.0,
            focused_element_editable: false,
            in_active_call: false,
            speech_duration_secs: 10.0,
        };

        // Real Trace 5 repro: "Can we support that" must score as a complete question, NOT incomplete_clause!
        let can_support_that = "I want to have it be both send or submit. Can we support that";
        let eval_that = compute_adaptive_turn_score(Some(0.687), can_support_that, &signals);
        assert_eq!(eval_that.suppressed_reason, None);
        assert!(
            eval_that.syntactic_score >= 0.85,
            "expected complete question score for demonstrative 'that', got {}",
            eval_that.syntactic_score
        );
        assert!(matches!(eval_that.decision, TurnDecision::WaitMs(_)));

        // Short imperatives/questions ending with demonstrative "that"
        assert!(syntactic_closure_score("Explain that") >= 0.85);
        assert!(syntactic_closure_score("Can you fix that") >= 0.85);

        // Complementizer / subordinator / relative-clause "that" MUST remain hard incomplete_clause!
        for incomplete_that in [
            "I think that",
            "Make sure that",
            "Let's fix the file that",
            "We should do this so that",
            "Check out that",
        ] {
            let ev = compute_adaptive_turn_score(Some(0.95), incomplete_that, &signals);
            assert_eq!(
                ev.suppressed_reason,
                Some("incomplete_clause"),
                "expected incomplete_clause for `{incomplete_that}`"
            );
        }

        // Real Trace 0 repro: relative clause with "that" + stranded preposition ("page that we're on")
        let rel_prep = "Are we able to detect all the different things? Or is it only just the current page that we're on";
        let eval_rel = compute_adaptive_turn_score(Some(0.85), rel_prep, &signals);
        assert_eq!(eval_rel.suppressed_reason, None);
        assert!(matches!(eval_rel.decision, TurnDecision::WaitMs(_)));

        // Real Trace 1 repro: complete punctuated multi-word declarative bug report to Orca
        let bug_report = "It feels like the quick turn is not really working anymore. It's not able to auto submit even though I'm sending requests to Orca.";
        let eval_decl = compute_adaptive_turn_score(Some(0.034), bug_report, &signals);
        assert_eq!(eval_decl.decision, TurnDecision::Hold);
        assert!(eval_decl.syntactic_score >= 0.68);
        // Still holds before 2.4s sustained silence
        assert_eq!(
            apply_sustained_silence_override(eval_decl, 1_831).decision,
            TurnDecision::Hold
        );
        // Unblocks cleanly after >= 2.4s unbroken silence
        let overridden = apply_sustained_silence_override(eval_decl, 2_450);
        assert_eq!(
            overridden.decision,
            TurnDecision::WaitMs(BREATHING_ROOM_WAIT_MS)
        );
        assert!(overridden.combined_score >= 0.55);

        // Smart Turn audio window alignment trims multi-second trailing silence to +400ms after speech
        let mut pcm = vec![0.0_f32; 160_000]; // 10s
        for s in pcm[20_000..100_000].iter_mut() {
            *s = 0.25;
        }
        // Speech ended at global sample 100_000 (base_sample = 0); 3.75s of trailing silence follows.
        let aligned = slice_smart_turn_audio_window(&pcm, 0, 100_000);
        assert_eq!(aligned.len(), 100_000 + SMART_TURN_TRAILING_SILENCE_SAMPLES);
        assert!(aligned[aligned.len() - SMART_TURN_TRAILING_SILENCE_SAMPLES - 1] > 0.2);
    }

    #[test]
    fn accidental_auto_submit_guard_blocks_vocalizations_exclamations_and_low_conf_without_hurting_prompts() {
        // Real misfires from 2026-12-26 activity log & YouTube bleed flag
        assert_eq!(
            auto_submit_accidental_guard_reason("Ahem.", true, Some(0.82)),
            Some("non_directive_vocalization")
        );
        assert_eq!(
            auto_submit_accidental_guard_reason("BLEH BLEH BLEH", true, Some(0.65)),
            Some("non_directive_vocalization")
        );
        assert_eq!(
            auto_submit_accidental_guard_reason("There we go.", true, Some(0.91)),
            Some("room_exclamation_auto_armed")
        );
        assert_eq!(
            auto_submit_accidental_guard_reason("Oi, oh shonada", true, Some(0.39)),
            Some("low_confidence_auto_armed")
        );
        assert_eq!(
            auto_submit_accidental_guard_reason("ha ha ha", true, Some(0.75)),
            Some("repeated_noise_auto_armed")
        );

        // Legitimate AI directives & prompts remain completely unaffected!
        for valid in [
            "Yes, go ahead.",
            "Yes, implement these.",
            "Does this work very well?",
            "Fix the bug in useState and run tests.",
            "Can we commit and push these changes?",
            "Looks good",
            "Do it",
        ] {
            assert_eq!(
                auto_submit_accidental_guard_reason(valid, true, Some(0.88)),
                None,
                "valid prompt `{valid}` should not be suppressed"
            );
        }
        // Manual Push-to-Talk allows "There we go." if the user explicitly invoked PTT
        assert_eq!(
            auto_submit_accidental_guard_reason("There we go.", false, Some(0.91)),
            None
        );
    }

    #[test]
    fn ambient_guards_suppress_side_conversation_and_preserve_slow_prompts() {
        // 1. Empty-start guard holds back lone vocalizations ("Huh?", "Ahem.") and low-confidence
        // off-mic noise on Always-On wakes without blocking continued sentences or manual PTT.
        assert!(should_suppress_low_confidence_ambient_start(
            true,
            false,
            "Huh?",
            Some(0.84)
        ));
        assert!(should_suppress_low_confidence_ambient_start(
            true,
            false,
            "Ahem.",
            Some(0.90)
        ));
        assert!(should_suppress_low_confidence_ambient_start(
            true,
            false,
            "Mm-hmm.",
            Some(0.92)
        ));
        assert!(should_suppress_low_confidence_ambient_start(
            true,
            false,
            "Mm hmm.",
            Some(0.88)
        ));
        assert!(should_suppress_low_confidence_ambient_start(
            true,
            false,
            "Uh-huh.",
            Some(0.90)
        ));
        assert!(should_suppress_low_confidence_ambient_start(
            true,
            false,
            "Hmmmm...",
            Some(0.86)
        ));
        assert!(should_suppress_low_confidence_ambient_start(
            true,
            false,
            "so kind of",
            Some(0.38)
        ));
        // Once the speaker continues into a real prompt, the held window types cleanly.
        assert!(!should_suppress_low_confidence_ambient_start(
            true,
            false,
            "Huh? What happened to the build?",
            Some(0.86)
        ));
        assert!(!should_suppress_low_confidence_ambient_start(
            true,
            false,
            "Mm-hmm, go ahead and merge that PR.",
            Some(0.91)
        ));
        // Real short directives ("Yes.", "Ok.", "Run.") are never suppressed.
        assert!(!should_suppress_low_confidence_ambient_start(
            true,
            false,
            "Yes.",
            Some(0.92)
        ));
        assert!(!should_suppress_low_confidence_ambient_start(
            true,
            false,
            "Ok.",
            Some(0.90)
        ));
        // Idle standby also auto-discards stray vocalizations if any ever slip through.
        assert_eq!(
            ambient_idle_standby_discard_reason("Mm-hmm.", 8.8, Some(0.90)),
            Some("non_directive_vocalization")
        );
        // Manual Push-to-Talk (auto_armed=false) and non-empty utterances are never suppressed.
        assert!(!should_suppress_low_confidence_ambient_start(
            false,
            false,
            "Huh?",
            Some(0.84)
        ));
        assert!(!should_suppress_low_confidence_ambient_start(
            true,
            true,
            "Huh?",
            Some(0.30)
        ));

        // 2. Idle-standby ambient guard catches the exact real-world side-conversation repro
        // (`20261227-231150-460-4d8a0b`: 30.0 s -> 16 fragmented words with ". it. too").
        let side_convo =
            "Huh? I'm going to love it. I'm going to eat. it. too It's so kind of not";
        assert_eq!(
            ambient_idle_standby_discard_reason(side_convo, 30.0, Some(0.72)),
            Some("sparse_fragmented_ambient")
        );
        // Low-confidence 8 s muffled room capture also discards cleanly on idle standby.
        assert_eq!(
            ambient_idle_standby_discard_reason(
                "maybe over there near the door",
                8.5,
                Some(0.44)
            ),
            Some("low_confidence_idle_ambient")
        );

        // 3. Deliberate slow coding prompts must NEVER be discarded.
        assert_eq!(
            ambient_idle_standby_discard_reason(
                "Please check the failing tests in the auth module.",
                13.0,
                Some(0.88)
            ),
            None
        );
        assert_eq!(
            ambient_idle_standby_discard_reason(
                "Refactor the database pool to retry transient connection errors with exponential backoff.",
                14.0,
                Some(0.91)
            ),
            None
        );
        assert_eq!(
            ambient_idle_standby_discard_reason(
                "Pull the current changes and merge them into main.",
                9.5,
                Some(0.85)
            ),
            None
        );
    }

    #[test]
    fn contact_and_explicit_relative_stranded_prepositions_submit_while_incomplete_to_clauses_hold() {
        let signals = TurnContextSignals {
            has_selected_text: false,
            idle_keyboard_secs: 1.0,
            focused_element_editable: false,
            in_active_call: false,
            speech_duration_secs: 6.5,
        };

        // Exact repro from drop-20261227-042706 (both unpunctuated streaming typed_text and with `?`).
        let repro_unpunct = "How realistic is it for this to become an open source project other people can work on and contribute to";
        let repro_raw = "How realistic is it for this to become an open source project other people can work on and contribute to?";
        assert_eq!(
            transcript_with_streaming_terminal_punct(repro_unpunct, repro_raw),
            repro_raw
        );
        // Never graft punctuation when typed_text lags behind last_transcript or on `...` ellipses.
        assert_eq!(
            transcript_with_streaming_terminal_punct(
                "How realistic is it",
                "How realistic is it for this?"
            ),
            "How realistic is it"
        );
        assert_eq!(
            transcript_with_streaming_terminal_punct(
                "Can you check why this",
                "Can you check why this..."
            ),
            "Can you check why this"
        );

        for candidate in [repro_unpunct, repro_raw] {
            let eval = compute_adaptive_turn_score(Some(0.422), candidate, &signals);
            assert_eq!(
                eval.suppressed_reason, None,
                "expected no incomplete_clause suppression for `{candidate}`, got {eval:?}"
            );
            assert!(
                eval.syntactic_score >= 0.85,
                "expected high syntactic score for `{candidate}`, got {}",
                eval.syntactic_score
            );
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "expected WaitMs for `{candidate}` at acoustic_eou=0.422, got {eval:?}"
            );
        }

        // Generalizable complete utterances with stranded prepositional verbs (contact relative,
        // explicit relative, infinitival relative, and unpunctuated nominal wh-questions).
        for complete in [
            "Is there a project that other people can work on and contribute to",
            "Is there a repo we can push to",
            "Is there someone I can talk to",
            "This is the API we connect to.",
            "Can we build a plugin users can contribute to",
            "We need to find a server to connect to.",
            "Is this a pattern we should stick with",
            "Is this something people care about",
            "Who are you talking to",
            "What does this point to",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.75), complete, &signals);
            assert_eq!(
                eval.suppressed_reason, None,
                "complete utterance `{complete}` must not be suppressed, got {eval:?}"
            );
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "expected WaitMs for `{complete}`, got {eval:?}"
            );
        }

        // Genuinely incomplete trailing prepositional/infinitive clauses MUST still Hold even at p_eou=0.95.
        for incomplete in [
            "I want to contribute to",
            "I want to work on and contribute to",
            "How do we migrate to",
            "We should migrate to",
            "Please contribute to",
            "We need to make sure the app can connect to",
            "We need to make sure people can connect to",
            "Can we make sure that we can switch to",
            "I think we should migrate to",
            "We should check if it connects to",
            "Can you tell me how to contribute to",
            "A tool that people can use to",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), incomplete, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "incomplete utterance `{incomplete}` must Hold, got {eval:?}"
            );
            assert_eq!(
                eval.suppressed_reason,
                Some("incomplete_clause"),
                "expected incomplete_clause for `{incomplete}`, got {eval:?}"
            );
        }
    }

    #[test]
    fn fronted_comma_clauses_vp_ellipsis_to_and_unpunctuated_declaratives_auto_submit_safely() {
        let signals = TurnContextSignals {
            has_selected_text: false,
            idle_keyboard_secs: 2.0,
            focused_element_editable: false,
            in_active_call: false,
            speech_duration_secs: 8.0,
        };

        // 1. Real 2026-12-27 04:32:41 stall: fronted prepositional phrase + comma + main imperative.
        for fronted in [
            "Yeah, for these low-risk things, then let's add them",
            "For these two files, let's commit them",
            "If the tests pass, push the changes",
            "For the desktop app, can we fix that",
            "Okay, on this screen, how do we simplify it",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.65), fronted, &signals);
            assert!(
                eval.syntactic_score >= 0.85,
                "fronted main clause `{fronted}` should score >= 0.85, got {}",
                eval.syntactic_score
            );
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "fronted main clause `{fronted}` should submit, got {eval:?}"
            );
        }
        // Non-restrictive relative clause after comma must NOT falsely score as a question (0.88).
        let non_restrictive = syntactic_closure_score("I checked the log, which shows an error");
        assert!(
            non_restrictive < 0.70,
            "non-restrictive relative clause should stay declarative, got {non_restrictive}"
        );

        // 2. Real 2026-12-27 01:50:25 stall: complete English VP-ellipsis ending in "to".
        for vp_ellipsis in [
            "Okay, is the command running right now? Also, how do I know if the command is running so I can turn it off when I want to?",
            "You can skip that step if you want to",
            "Let's run it whenever we need to",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.70), vp_ellipsis, &signals);
            assert_eq!(
                eval.suppressed_reason, None,
                "complete VP-ellipsis `{vp_ellipsis}` must not be suppressed, got {eval:?}"
            );
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "complete VP-ellipsis `{vp_ellipsis}` should submit, got {eval:?}"
            );
        }
        // Standalone incomplete infinitives MUST still Hold.
        for incomplete_inf in [
            "I want to",
            "When I want to",
            "We really need to",
            "If you want to",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), incomplete_inf, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "incomplete infinitive `{incomplete_inf}` must Hold, got {eval:?}"
            );
        }

        // 3. Real 2026-12-27 01:01:00 stall: unpunctuated 6+ word complete declarative with hesitant p_eou.
        let unpunct_decl = "That's the timing breakdown cause any slowness? It seems like it's a little bit slower now";
        let eval_decl = compute_adaptive_turn_score(Some(0.15), unpunct_decl, &signals);
        assert_eq!(eval_decl.decision, TurnDecision::Hold);
        assert!(eval_decl.syntactic_score >= 0.60);
        // Still holds before 2.6s sustained silence
        assert_eq!(
            apply_sustained_silence_override(eval_decl, 2_450).decision,
            TurnDecision::Hold
        );
        // Schedules a retry past 2.6s and unblocks cleanly once unbroken silence >= 2.6s
        assert!(next_hold_retry_silence_ms(&eval_decl, 2_500).is_some());
        let unblocked = apply_sustained_silence_override(eval_decl, 2_650);
        assert_eq!(
            unblocked.decision,
            TurnDecision::WaitMs(BREATHING_ROOM_WAIT_MS)
        );
        assert!(unblocked.combined_score >= 0.55);

        // Setup declaratives (0.48) and mid-sentence restarts (0.50) remain strictly excluded.
        let setup = compute_adaptive_turn_score(Some(0.10), "I'm looking at this repo right now", &signals);
        assert_eq!(
            apply_sustained_silence_override(setup, 3_500).decision,
            TurnDecision::Hold
        );
        let restart = compute_adaptive_turn_score(Some(0.10), "for auto-submit, can we What do they say?", &signals);
        assert_eq!(
            apply_sustained_silence_override(restart, 3_500).decision,
            TurnDecision::Hold
        );

        // 4. Stacked discourse prefixes ("then yes let's ...", "Yeah, so let's ...") still recognize
        //    the main imperative/question clause without breaking epistemic "check if we need to" holds.
        for stacked in [
            "If these are low risk edge cases, then yes let's add support for these",
            "Yeah, so let's add support for these",
            "Okay, now check the logs for errors",
            "If this works, then yeah can we ship it",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.65), stacked, &signals);
            assert!(
                eval.syntactic_score >= 0.85,
                "stacked discourse prefix `{stacked}` should score >= 0.85, got {}",
                eval.syntactic_score
            );
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "stacked discourse prefix `{stacked}` should submit, got {eval:?}"
            );
        }

        for epistemic_incomplete in [
            "Can you check if we need to",
            "Let's see if we have to",
            "Can you figure out if we need to",
            "Can you verify if we're supposed to",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), epistemic_incomplete, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "epistemic complement `{epistemic_incomplete}` must Hold, got {eval:?}"
            );
            assert_eq!(
                eval.suppressed_reason,
                Some("incomplete_clause"),
                "expected incomplete_clause for `{epistemic_incomplete}`, got {eval:?}"
            );
        }
    }

    #[test]
    fn power_spectrum_400_pair_matches_single_frame_fft() {
        let tables = whisper_mel_tables();
        let mut frame_a = [0.0_f32; SMART_TURN_N_FFT];
        let mut frame_b = [0.0_f32; SMART_TURN_N_FFT];
        for i in 0..SMART_TURN_N_FFT {
            let t = i as f32 / SMART_TURN_SAMPLE_RATE as f32;
            frame_a[i] = ((2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.5 * (2.0 * std::f32::consts::PI * 880.0 * t).cos())
                * tables.hann[i];
            frame_b[i] = ((2.0 * std::f32::consts::PI * 330.0 * t).cos()
                - 0.3 * (2.0 * std::f32::consts::PI * 1320.0 * t).sin())
                * tables.hann[i];
        }
        let mut single_a = [0.0_f32; SMART_TURN_FREQ_BINS];
        let mut single_b = [0.0_f32; SMART_TURN_FREQ_BINS];
        power_spectrum_400(&frame_a, tables, &mut single_a);
        power_spectrum_400(&frame_b, tables, &mut single_b);

        let mut pair_a = [0.0_f32; SMART_TURN_FREQ_BINS];
        let mut pair_b = [0.0_f32; SMART_TURN_FREQ_BINS];
        power_spectrum_400_pair(&frame_a, &frame_b, tables, &mut pair_a, &mut pair_b);

        for k in 0..SMART_TURN_FREQ_BINS {
            assert!(
                (single_a[k] - pair_a[k]).abs() < 1e-2,
                "bin {k} mismatch on frame A: single={} pair={}",
                single_a[k],
                pair_a[k]
            );
            assert!(
                (single_b[k] - pair_b[k]).abs() < 1e-2,
                "bin {k} mismatch on frame B: single={} pair={}",
                single_b[k],
                pair_b[k]
            );
        }
    }

    #[test]
    fn relative_clause_stranded_prepositions_generalize_across_tenses_and_guard_incomplete_clauses() {
        let signals = TurnContextSignals {
            has_selected_text: false,
            idle_keyboard_secs: 1.0,
            focused_element_editable: false,
            in_active_call: false,
            speech_duration_secs: 6.0,
        };

        // 1. Exact flag-20261228-184742 repro: explicit relative clause with past-tense verb
        //    ("things that we talked about?") and low acoustic_eou (0.092) must score as a
        //    complete question and unblock on the sustained-silence hold retry.
        let flagged = "Can we double check our changes right now and do they respect some of these things that we talked about?";
        let eval_early = compute_adaptive_turn_score(Some(0.092), flagged, &signals);
        assert_eq!(eval_early.suppressed_reason, None);
        assert!(
            eval_early.syntactic_score >= 0.90,
            "expected complete question score >= 0.90, got {}",
            eval_early.syntactic_score
        );
        assert_eq!(eval_early.decision, TurnDecision::Hold);
        assert!(next_hold_retry_silence_ms(&eval_early, 1_571).is_some());
        let eval_retry = apply_sustained_silence_override(eval_early, 2_569);
        assert_eq!(
            eval_retry.decision,
            TurnDecision::WaitMs(BREATHING_ROOM_WAIT_MS),
            "sustained-silence override must unblock complete relative-clause question, got {eval_retry:?}"
        );

        // 2. Generalizable coverage across verb inflections (past, irregular, 3sg, progressive),
        //    passive relatives, overt-object relatives, contact relatives, and phrasal particles.
        for complete in [
            "Can we double check our changes right now and do they respect some of these things that we talked about",
            "Can we double check the things we talked about?",
            "Is this the PR that you commented on?",
            "Is that the branch that we merged from?",
            "What about the feature that was talked about?",
            "Can you check the file that I put it in?",
            "Is that the issue that we opened a PR for?",
            "Is this the vendor that we negotiated with?",
            "Is that the idea that you thought of?",
            "Are these the things that it relies on?",
            "Is this the repo that they contributed to?",
            "Can we review the check that we ran on?",
            "Is this the page we're on?",
            "Is this the file I put it in?",
            "Is that the API our code depends on?",
            "Is this something you thought of?",
            "Is there a branch we merged from?",
            "I logged in.",
            "We turned it on.",
            "He switched that on.",
            "She moved on.",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.75), complete, &signals);
            assert_eq!(
                eval.suppressed_reason, None,
                "complete utterance `{complete}` must not be suppressed, got {eval:?}"
            );
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "expected WaitMs for `{complete}`, got {eval:?}"
            );
        }

        // 3. Negative guards: complementizers, demonstratives, active subject-relatives,
        //    infinitives of purpose, bare transitive prepositional verbs, and unpunctuated
        //    dangling adjuncts must all Hold even at high acoustic p_eou.
        for incomplete in [
            "I think that we should talk about",
            "I told you that we should talk about",
            "He said that we need to look at",
            "Make sure that the server runs on",
            "Can we make sure that we can switch to",
            "Can you check that file for",
            "Can you fix that bug in",
            "Can you move that branch to",
            "There's a bug that crashes on",
            "Find the function that fails with",
            "Show me the script that pulls from",
            "The user who logged in with",
            "A tool that people can use to",
            "The script that we run to",
            "The code that I wrote to",
            "Let's focus on",
            "It depends on",
            "We rely on",
            "Let's check on",
            "We should work on",
            "Can you check the bug that we fixed in",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), incomplete, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "incomplete utterance `{incomplete}` must Hold, got {eval:?}"
            );
            assert_eq!(
                eval.suppressed_reason,
                Some("incomplete_clause"),
                "expected incomplete_clause for `{incomplete}`, got {eval:?}"
            );
        }
    }

    #[test]
    fn trailing_that_distinguishes_demonstrative_pronoun_from_relativizer_and_complementizer() {
        let signals = TurnContextSignals {
            has_selected_text: false,
            idle_keyboard_secs: 1.0,
            focused_element_editable: false,
            in_active_call: false,
            speech_duration_secs: 4.0,
        };

        // 1. Exact flag-20261228-192146 repro: noun-verb homograph "change" followed by
        //    demonstrative pronoun "that" must score as a complete question (>= 0.90) and
        //    trigger WaitMs immediately on Pass 1 even at acoustic_eou = 0.49.
        let flagged = "The shortcut for next is to complicated. Can we change that?";
        let eval_flagged = compute_adaptive_turn_score(Some(0.49), flagged, &signals);
        assert_eq!(eval_flagged.suppressed_reason, None);
        assert!(
            eval_flagged.syntactic_score >= 0.90,
            "expected complete question score >= 0.90 for `{flagged}`, got {}",
            eval_flagged.syntactic_score
        );
        assert!(
            matches!(eval_flagged.decision, TurnDecision::WaitMs(_)),
            "expected immediate WaitMs for `{flagged}`, got {eval_flagged:?}"
        );

        // 2. Generalizable demonstrative-pronoun "that" completions: noun-verb homographs,
        //    subject-NP clauses, fronted-topic clauses, causatives, prepositional objects,
        //    pronominal subjects, ditransitives, and discourse negation.
        for complete in [
            "Can we change that?",
            "Can we file that?",
            "Let's code that",
            "Can you time that?",
            "Can you order that?",
            "Can we message that?",
            "Can we model that?",
            "Can we issue that?",
            "Can we feature that?",
            "Can we place that?",
            "Does the button change that?",
            "Can this script fix that?",
            "The button changes that.",
            "This script changes that.",
            "Actually, the script fixes that.",
            "On macOS, the system blocks that.",
            "Actually the script fixes that.",
            "Let the user change that.",
            "Make the script fix that.",
            "Is there a shortcut for that?",
            "What's the point of that?",
            "Compare the output with that.",
            "Tell her about that.",
            "Replace this with that.",
            "This fixes that.",
            "Does this change that?",
            "I think this fixes that.",
            "Don't tell anyone that.",
            "Did you ask someone that?",
            "No, change that.",
            "No change that.",
            "After all that.",
            "Something like that.",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.75), complete, &signals);
            assert_eq!(
                eval.suppressed_reason, None,
                "complete utterance `{complete}` must not be suppressed, got {eval:?}"
            );
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "expected WaitMs for `{complete}`, got {eval:?}"
            );
        }

        // 3. Negative guards: subordinators, complementizer adjectives & inflected verbs,
        //    phrasal particles, indefinite antecedents, and determiner-headed NP antecedents
        //    (including arbitrary nouns outside any hardcoded list) must all Hold.
        for incomplete in [
            "We should do this so that",
            "We did it in order that",
            "Given that",
            "Make sure that",
            "It's clear that",
            "I think that",
            "She thinks that",
            "He realized that",
            "We should ensure that",
            "Check out that",
            "Pick up that",
            "Let's fix the file that",
            "Can you fix a change that",
            "Open the parser that",
            "Delete the shortcut that",
            "Update the button that",
            "Find a test that",
            "Let's fix the custom parser that",
            "We need a better way that",
            "There's no bug that",
            "Can we fix this bug that",
            "Open that file that",
            "Is there something that",
            "I need one that",
            "Show me things that",
            "Find someone that",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), incomplete, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "incomplete utterance `{incomplete}` must Hold, got {eval:?}"
            );
            assert_eq!(
                eval.suppressed_reason,
                Some("incomplete_clause"),
                "expected incomplete_clause for `{incomplete}`, got {eval:?}"
            );
        }
    }

    #[test]
    fn trailing_before_distinguishes_temporal_adverb_from_incomplete_subordinator() {
        let signals = TurnContextSignals {
            has_selected_text: false,
            idle_keyboard_secs: 1.5,
            focused_element_editable: false,
            in_active_call: false,
            speech_duration_secs: 5.0,
        };

        // 1. Exact flag-20261229-075452 repro + generalizable retrospective / comparative
        //    temporal-adverb "before" endings: must score as complete clauses (>= 0.70 when
        //    punctuated, >= 0.60 when unpunctuated) and unblock under sustained silence even
        //    when Smart Turn acoustic p_eou is hesitant.
        let flagged = "how this compares with the other things that we were using before.";
        let eval_flagged_low = compute_adaptive_turn_score(Some(0.05), flagged, &signals);
        assert_eq!(eval_flagged_low.suppressed_reason, None);
        assert!(
            eval_flagged_low.syntactic_score >= 0.70,
            "expected complete punctuated score >= 0.70 for `{flagged}`, got {}",
            eval_flagged_low.syntactic_score
        );
        let unblocked = apply_sustained_silence_override(eval_flagged_low, 2_450);
        assert!(
            matches!(unblocked.decision, TurnDecision::WaitMs(_)),
            "expected sustained silence to unblock `{flagged}`, got {unblocked:?}"
        );

        for complete in [
            flagged,
            "Have we seen this before?",
            "I've never tried that before.",
            "It worked fine before.",
            "This is much faster than before.",
            "Do it just like before.",
            "Use the config from before.",
            "This is way better compared to before.",
            "What did we use before?",
            "We should have caught this before.",
        ] {
            let eval_high = compute_adaptive_turn_score(Some(0.85), complete, &signals);
            assert_eq!(
                eval_high.suppressed_reason, None,
                "complete utterance `{complete}` must not be suppressed, got {eval_high:?}"
            );
            assert!(
                eval_high.syntactic_score >= 0.64,
                "expected syntactic >= 0.64 for `{complete}`, got {}",
                eval_high.syntactic_score
            );
            assert!(
                matches!(eval_high.decision, TurnDecision::WaitMs(_)),
                "expected WaitMs for `{complete}`, got {eval_high:?}"
            );

            let eval_low = compute_adaptive_turn_score(Some(0.05), complete, &signals);
            let override_eval = apply_sustained_silence_override(eval_low, 2_650);
            assert!(
                matches!(override_eval.decision, TurnDecision::WaitMs(_)),
                "sustained silence must unblock `{complete}`, got {override_eval:?}"
            );
        }

        // Unpunctuated long retrospective clause ending in "before" must also score >= 0.60
        // and unblock after sustained unpunctuated declarative silence.
        let unpunct_flagged = "how this compares with the other things that we were using before";
        let eval_unpunct = compute_adaptive_turn_score(Some(0.05), unpunct_flagged, &signals);
        assert!(
            eval_unpunct.syntactic_score >= 0.60,
            "expected unpunctuated syntactic >= 0.60 for `{unpunct_flagged}`, got {}",
            eval_unpunct.syntactic_score
        );
        let unpunct_override = apply_sustained_silence_override(eval_unpunct, 2_650);
        assert!(
            matches!(unpunct_override.decision, TurnDecision::WaitMs(_)),
            "sustained silence must unblock unpunctuated `{unpunct_flagged}`, got {unpunct_override:?}"
        );

        // 2. Negative guards: prospective, imperative, deontic, possessive, prenominal-participle,
        //    embedded-modal, and degree-modified clauses ending in "before" must still Hold even
        //    at high acoustic p_eou.
        for incomplete in [
            "Let's run the tests before",
            "We should check the logs before",
            "Make sure you commit before",
            "We have to test this before",
            "We have a meeting before",
            "We had to stop before",
            "I wanted to verify this before",
            "I forgot to save before",
            "I said we should check the logs before",
            "We need to check the updated config before",
            "Let's fix the broken test before",
            "Can we embed this before",
            "Set the flag before",
            "It crashed right before",
            "It failed minutes before",
            "Can we check before",
            "Before",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), incomplete, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "incomplete utterance `{incomplete}` must Hold, got {eval:?}"
            );
            assert_eq!(
                eval.suppressed_reason,
                Some("incomplete_clause"),
                "expected incomplete_clause for `{incomplete}`, got {eval:?}"
            );
        }
    }

    #[test]
    fn elliptical_polar_questions_score_high_while_declaratives_stay_guarded() {
        // Real-world spoken elliptical polar questions whose trailing `?` is dropped by STT
        // (e.g., flag-20261229-163429: "Any other improvements we can make...").
        for question in [
            "Any other improvements we can make to the MCP and the data that we're surfacing.",
            "Any other thoughts on the design",
            "Any updates on the release PR.",
            "Any chance we can ship this today",
            "Anything else we should check before merging",
            "Anyone know why this test failed",
            "Anyone else seeing that timeout.",
            "Okay, any ideas on how to simplify this",
            "Looks good. Any other blockers on this branch.",
        ] {
            let score = syntactic_closure_score(question);
            assert!(
                score >= 0.85,
                "elliptical polar question `{question}` should score >= 0.85, got {score}"
            );
        }

        // Negative guards: declarative statements starting with "Any..." / "Anyone..." / "Anything..."
        // must NOT be promoted to interrogative closure (`0.88`).
        for declarative in [
            "Any other option is fine.",
            "Anyone can run this script.",
            "Anyone else is welcome to join.",
            "Anything works for me.",
            "Anything else is fine.",
            "Any feedback is always appreciated.",
            "Any ideas work for me.",
        ] {
            let score = syntactic_closure_score(declarative);
            assert!(
                score < 0.80,
                "declarative statement `{declarative}` must not score as a question, got {score}"
            );
        }

        // Incomplete 2-word fragment must not score as a complete question.
        assert!(syntactic_closure_score("Any other") < 0.65);

        // End-to-end verification of flag-20261229-163429: with elliptical question scoring,
        // unpoisoned idle keyboard (`2.0s`), and smooth countdown curve, remaining countdown
        // drops from ~2001ms to ~1428ms (calm, visible, cancellable, ~570ms snappier).
        let signals = TurnContextSignals {
            idle_keyboard_secs: 2.0,
            speech_duration_secs: 4.5,
            ..Default::default()
        };
        let eval = compute_adaptive_turn_score(
            Some(0.616),
            "Any other improvements we can make to the MCP and the data that we're surfacing.",
            &signals,
        );
        assert!(
            eval.combined_score >= 0.70,
            "expected combined_score >= 0.70, got {eval:?}"
        );
        let rem = external_dictation_remaining_ms(eval.decision, eval.combined_score, 449)
            .expect("should arm countdown");
        assert!(
            (1_300..=1_550).contains(&rem),
            "expected calm ~1.43s remaining countdown (not 2.0s cliff), got {rem}ms ({eval:?})"
        );

        // Regression (`flag-20261229-165048`): live streaming strips `?` via `strip_live_end_punct`,
        // so single-model auto-submit MUST restore it via `plan_streaming_terminal_punct_flush`.
        assert_eq!(
            plan_streaming_terminal_punct_flush(
                "Any other changes I need to add",
                "Any other changes I need to add?"
            ),
            Some((
                0,
                "?".to_string(),
                "Any other changes I need to add?".to_string()
            ))
        );
        assert_eq!(
            plan_streaming_terminal_punct_flush(
                "Any other changes I need to add ",
                "Any other changes I need to add?"
            ),
            Some((
                1,
                "?".to_string(),
                "Any other changes I need to add?".to_string()
            ))
        );
        assert_eq!(
            plan_streaming_terminal_punct_flush(
                "Any other changes I need to add?",
                "Any other changes I need to add?"
            ),
            None
        );
        assert_eq!(
            plan_streaming_terminal_punct_flush(
                "Any other changes I need to",
                "Any other changes I need to add?"
            ),
            None
        );
        assert_eq!(
            plan_streaming_terminal_punct_flush(
                "Wait a second",
                "Wait a second..."
            ),
            None
        );
    }

    #[test]
    fn trailing_that_epistemic_demonstrative_object_vs_complementizer() {
        let signals = TurnContextSignals {
            has_selected_text: false,
            idle_keyboard_secs: 1.5,
            focused_element_editable: false,
            in_active_call: false,
            speech_duration_secs: 7.0,
        };

        // 1. Exact `flag-20261230-011328` repro across all 3 streaming punctuation states
        //    (full punctuation, missing internal `.` with reattached `?`, and unpunctuated).
        //    Acoustic Smart Turn reported `p_eou = 0.5588`, which previously deadlocked at
        //    `syntactic = 0.42` / `combined = 0.514` (`Hold`).
        for variant in [
            "I thought that it's already automatically picked up. Should the AGENTS.md file know that?",
            "I thought that it's already automatically picked up Should the AGENTS.md file know that?",
            "I thought that it's already automatically picked up Should the AGENTS.md file know that",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.5588), variant, &signals);
            assert_eq!(
                eval.suppressed_reason, None,
                "flagged variant `{variant}` must not be suppressed, got {eval:?}"
            );
            assert!(
                eval.syntactic_score >= 0.60,
                "expected syntactic >= 0.60 for `{variant}`, got {}",
                eval.syntactic_score
            );
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "expected WaitMs for `{variant}` at p_eou=0.5588, got {eval:?}"
            );
        }

        // 2. Generalizable positive cases: inverted modal/aux questions, wh-questions,
        //    negated / retrospective epistemic closures, and emphatic `?` questions.
        for complete in [
            "Should the AGENTS.md file know that?",
            "Should the AGENTS.md file know that",
            "Should Claude know that",
            "Does the config know that?",
            "Does the config know that",
            "Does the agent need to know that",
            "Did you know that?",
            "Did you know that",
            "Can you believe that?",
            "Can you believe that",
            "Did you mean that?",
            "Did you mean that",
            "Did you notice that?",
            "Did anyone notice that",
            "Did you realize that?",
            "Can we guarantee that?",
            "Can we guarantee that",
            "How would the agent know that?",
            "How does it know that",
            "Why would anyone believe that?",
            "Why would you think that?",
            "Who knew that?",
            "Do you really think that?",
            "I didn't know that.",
            "I didn't know that",
            "It doesn't know that.",
            "I didn't mean that.",
            "I can't believe that.",
            "We can't guarantee that.",
            "You already know that.",
            "The model should already know that.",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.75), complete, &signals);
            assert_eq!(
                eval.suppressed_reason, None,
                "complete epistemic demonstrative `{complete}` must not be suppressed, got {eval:?}"
            );
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "expected WaitMs for `{complete}`, got {eval:?}"
            );
        }

        // 3. Negative guards: hanging complementizers, declarative modals, inanimate
        //    entailment "mean that", noun-homonym NP antecedents, and clause-split run-ons
        //    must still Hold even at high acoustic p_eou.
        for incomplete in [
            "I think that",
            "I thought that",
            "I know that",
            "We know that",
            "I believe that",
            "I feel that",
            "I guess that",
            "I hope that",
            "I wish that",
            "I mean that",
            "He realized that",
            "We noticed that",
            "I don't think that",
            "We don't think that",
            "Do you think that",
            "Did you think that",
            "How do you think that",
            "We should know that",
            "We should probably know that",
            "We will need to know that",
            "Should we make sure that",
            "Should we ensure that",
            "Do you hope that",
            "Does that mean that",
            "Does this mean that",
            "Does it mean that",
            "Would that mean that",
            "Is there a guarantee that",
            "Does it have a strong guarantee that",
            "Did you see the notice that",
            "What is the meaning that",
            "Can you fix the bug because I know that",
            "I did this I know that",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), incomplete, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "incomplete utterance `{incomplete}` must Hold, got {eval:?}"
            );
            assert_eq!(
                eval.suppressed_reason,
                Some("incomplete_clause"),
                "expected incomplete_clause for `{incomplete}`, got {eval:?}"
            );
        }
    }

    #[test]
    fn wh_and_object_relative_clauses_ending_in_modal_have_do_be_complete_while_incomplete_guards_hold() {
        let signals = TurnContextSignals {
            idle_keyboard_secs: 2.0,
            speech_duration_secs: 8.0,
            ..Default::default()
        };

        // 1. Complete nominal wh-clauses and explicit/contact object-relative clauses ending in
        //    modal/infinitive/auxiliary + `have` / `do` / `be` must score syntactically complete
        //    (both punctuated and unpunctuated) instead of dropping to 0.42/0.18 and deadlocking.
        for complete in [
            "So yeah, let's figure out what are some minimums and then what are some different tierings that we can have?",
            "So yeah, let's figure out what are some minimums and then what are some different tierings that we can have",
            "Tell me what we can do",
            "Tell me what we should do?",
            "What are we going to do?",
            "Tell me what to do",
            "I wonder what it would be",
            "Tell me what the options will be.",
            "What is it supposed to be?",
            "What is the best thing to have?",
            "What can we not do?",
            "Show me the different tierings that we can have",
            "Let's list the options that we have.",
            "Check the tasks that we need to do",
            "Show me the different tierings we can have",
            "List the tasks we need to do",
            "Check the tools we have",
        ] {
            let synth = syntactic_closure_score(complete);
            assert!(
                synth >= 0.60,
                "expected complete syntactic score (>= 0.60) for `{complete}`, got {synth:.2}"
            );
            let eval = compute_adaptive_turn_score(Some(0.58), complete, &signals);
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "expected WaitMs for `{complete}` at moderate p_eou=0.58, got {eval:?}"
            );
            // Even under low acoustic p_eou, sustained unbroken silence must override cleanly.
            let low_eou = compute_adaptive_turn_score(Some(0.10), complete, &signals);
            let overridden = apply_sustained_silence_override(low_eou, 2_700);
            assert!(
                matches!(overridden.decision, TurnDecision::WaitMs(_)),
                "expected sustained-silence WaitMs for `{complete}`, got {overridden:?}"
            );
        }

        // 2. Negative guards: subject-wh incomplete clauses, complementizers, fronted PPs,
        //    bare transitive predicates, and dangling infinitive `to` MUST still Hold.
        for incomplete in [
            "We can have",
            "I should do",
            "It will be",
            "What can have",
            "Which option can have",
            "What model should have",
            "What would be",
            "What will be",
            "What might not be",
            "What is going to be",
            "What if we can have",
            "How can we have",
            "Why would we do",
            "I think that we can have",
            "Let's make sure that we have",
            "A feature that can have",
            "A tiering that has",
            "In this file we have",
            "In this file, we can do",
            "So for this project we should do",
            "What are some options that we have to",
            "Let's figure out what we have to",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), incomplete, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "incomplete utterance `{incomplete}` must Hold, got {eval:?}"
            );
            assert_eq!(
                apply_sustained_silence_override(eval, 3_500).decision,
                TurnDecision::Hold,
                "incomplete utterance `{incomplete}` must NOT be overridden by sustained silence"
            );
        }
    }

    #[test]
    fn degree_how_copula_clauses_complete_even_past_five_words_while_guarding_incomplete_how_clauses()
    {
        let signals = TurnContextSignals {
            idle_keyboard_secs: 2.0,
            speech_duration_secs: 4.5,
            ..Default::default()
        };

        // 1. Complete degree "how <adj/adv> <NP> <copula>" clauses (span 6-9) must NOT stall
        //    into `always_on_idle_standby` even when Smart Turn's acoustic `p_eou` is very low!
        for complete in [
            "Do our tests allow us to benchmark how fast the local server is?",
            "Do our tests allow us to benchmark how fast the local server is",
            "Check how accurate the new streaming speech model is",
            "Tell me how many active background workers there are?",
            "Show how much larger the debug binary bundle was",
            "Can we measure how slow the cold cache warmup is?",
        ] {
            let syn = syntactic_closure_score(complete);
            assert!(
                syn >= 0.85,
                "expected complete degree how-copula clause `{complete}` to score >= 0.85, got {syn}"
            );
            let eval = compute_adaptive_turn_score(Some(0.01), complete, &signals);
            assert_eq!(
                eval.suppressed_reason, None,
                "complete degree clause `{complete}` must not be suppressed, got {eval:?}"
            );
            let overridden = apply_sustained_silence_override(eval, 2_500);
            assert!(
                matches!(overridden.decision, TurnDecision::WaitMs(_)),
                "complete degree clause `{complete}` must submit via sustained silence, got {overridden:?}"
            );
        }

        // 2. Negative guards: auxiliary-inverted "how do/can/did..." or nested complementizer
        //    clauses ending in a bare copula MUST still Hold!
        for incomplete in [
            "How do we make sure the server is",
            "How can we verify the worker pool is",
            "How fast can we check if the build is",
            "How quickly did the team notice that the queue is",
            "How well does the parser know whether the input is",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), incomplete, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "incomplete how-clause `{incomplete}` must Hold, got {eval:?}"
            );
            assert_eq!(
                eval.suppressed_reason,
                Some("incomplete_clause"),
                "expected incomplete_clause for `{incomplete}`, got {eval:?}"
            );
        }
    }

    #[test]
    fn trailing_bare_prenominal_modifiers_hold_during_thinking_pause_without_blocking_nominalized_uses()
    {
        let signals = TurnContextSignals {
            idle_keyboard_secs: 2.0,
            speech_duration_secs: 2.5,
            ..Default::default()
        };

        // 1. Unpunctuated trailing bare modifiers waiting for their head noun MUST Hold even with
        //    high acoustic `p_eou` during a thinking pause.
        for incomplete in [
            "Do an analysis of the latest",
            "Give me a summary of the newest",
            "Look at the logs from the next",
            "Compare the metrics with the other",
            "Check the current",
            "Review the previous",
            "Fix the existing",
            "Inspect the recent",
            "Open the main",
            "Read the entire",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), incomplete, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "bare modifier `{incomplete}` must Hold, got {eval:?}"
            );
            assert_eq!(
                eval.suppressed_reason,
                Some("incomplete_clause"),
                "expected incomplete_clause for `{incomplete}`, got {eval:?}"
            );
        }

        // 2. Punctuated genitive superlative ("Do an analysis of the latest.") gets breathing room
        //    (0.42 syntactic) rather than fast-sending at 0.90+, while still never hard-deadlocking
        //    when prosody is very confident.
        let punct_syn = syntactic_closure_score("Do an analysis of the latest.");
        assert!(
            (0.35..=0.50).contains(&punct_syn),
            "punctuated genitive superlative should get soft breathing-room score, got {punct_syn}"
        );

        // 3. Negative guards: genuinely complete nominalized / predicative / headed utterances
        //    MUST keep high syntactic scores and submit cleanly!
        for complete in [
            "Can we upgrade to the latest?",
            "Can we switch to the latest",
            "Show me the latest",
            "Is this the latest?",
            "Are they the same?",
            "Do an analysis of the latest speeches",
            "Check the current test results",
            "Check if we can keep it current",
        ] {
            let syn = syntactic_closure_score(complete);
            assert!(
                syn >= 0.78,
                "complete utterance `{complete}` must stay >= 0.78, got {syn}"
            );
            let eval = compute_adaptive_turn_score(Some(0.85), complete, &signals);
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "complete utterance `{complete}` should WaitMs, got {eval:?}"
            );
        }
    }

    #[test]
    fn enumerated_letter_a_submits_without_weakening_indefinite_article_hold() {
        let signals = TurnContextSignals {
            idle_keyboard_secs: 2.0,
            speech_duration_secs: 2.5,
            ..Default::default()
        };

        // 1. Complete utterances ending on enumerated/letter identifier "A" MUST submit cleanly.
        for complete in [
            "Okay, let's see option A.",
            "Okay, let's see option A",
            "Okay, let's see option a",
            "Let's go with plan A.",
            "Let's go with plan A",
            "Let's do A.",
            "Can we pick A?",
            "Run test A.",
            "Check section A",
            "Move to tier A",
            "I got an A.",
        ] {
            let syn = syntactic_closure_score(complete);
            assert!(
                syn >= 0.60,
                "enumerated letter-A utterance `{complete}` must not be treated as article `a`, got {syn}"
            );
            let eval = compute_adaptive_turn_score(Some(0.70), complete, &signals);
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "enumerated letter-A utterance `{complete}` should WaitMs, got {eval:?}"
            );
            assert_eq!(eval.suppressed_reason, None);
        }

        // 2. Negative guards: trailing indefinite article "a" (including after verb/noun-ambiguous
        //    words when lowercase, all-caps transcripts, sentence-initial "A", and bare determiners)
        //    MUST still hard-Hold as `incomplete_clause`.
        for incomplete in [
            "Give me a",
            "This is a",
            "We need a",
            "Let's plan a",
            "Let's test a",
            "Let's file a",
            "Let's draft a",
            "THIS IS A",
            "Done. A",
            "Look at the A",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), incomplete, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "trailing article `{incomplete}` must Hold, got {eval:?}"
            );
            assert_eq!(
                eval.suppressed_reason,
                Some("incomplete_clause"),
                "expected incomplete_clause for `{incomplete}`, got {eval:?}"
            );
        }
    }

    #[test]
    fn separable_phrasal_in_on_verbs_accept_indefinite_pronouns_and_particle_specific_verbs() {
        let signals = TurnContextSignals {
            idle_keyboard_secs: 2.0,
            speech_duration_secs: 2.5,
            ..Default::default()
        };

        // 1. Complete separable phrasal verbs with personal or indefinite pronoun objects MUST
        //    score high and submit cleanly (both directly and via sustained-silence override when
        //    acoustic prosody is flat).
        for complete in [
            "Did we fix this already or because we just checked something in?",
            "Did we fix this already or because we just checked something in",
            "I'll make it on my own account and then help figure out how to link it in",
            "Can we wire that in?",
            "Let's merge everything in",
            "We should factor something in.",
            "Can we lock everyone in?",
            "Let's try something on",
            "Can you bolt that on?",
        ] {
            let syn = syntactic_closure_score(complete);
            assert!(
                syn >= 0.60,
                "complete separable phrasal verb `{complete}` must score >= 0.60, got {syn}"
            );
            let eval = compute_adaptive_turn_score(Some(0.75), complete, &signals);
            assert!(
                matches!(eval.decision, TurnDecision::WaitMs(_)),
                "complete separable phrasal verb `{complete}` should WaitMs, got {eval:?}"
            );
            let low_eou = compute_adaptive_turn_score(Some(0.26), complete, &signals);
            let overridden = apply_sustained_silence_override(low_eou, 2_700);
            assert!(
                matches!(overridden.decision, TurnDecision::WaitMs(_)),
                "complete separable phrasal verb `{complete}` must submit via sustained silence, got {overridden:?}"
            );
        }

        // 2. Negative guards: locative placement verbs, full lexical NP objects that can take a
        //    post-modifying locative PP, and mismatched verb/particle pairs MUST still Hold.
        for incomplete in [
            "Put this in",
            "Write this in",
            "Copy something in",
            "Check it on",
            "Plug something on",
            "Check the bug in",
            "Keep the helper in",
            "Let's focus on",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), incomplete, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "incomplete phrase `{incomplete}` must Hold, got {eval:?}"
            );
            assert_eq!(
                eval.suppressed_reason,
                Some("incomplete_clause"),
                "expected incomplete_clause for `{incomplete}`, got {eval:?}"
            );
        }
    }

    #[test]
    fn comparative_manner_pro_verb_do_clauses_submit_while_transitive_and_temporal_clauses_hold() {
        let signals = TurnContextSignals {
            idle_keyboard_secs: 2.0,
            speech_duration_secs: 2.5,
            ..Default::default()
        };

        for complete in [
            "Can we have the installer pull the release binary directly? Like a lot of websites do",
            "Let's format the output the way other tools do",
            "This runs faster than most cloud services do",
            "Handle the retry logic just as most clients do",
            "It renders smoothly like the browser does",
            "Make it behave like it used to do",
        ] {
            let syn = syntactic_closure_score(complete);
            assert!(
                syn >= 0.60,
                "complete comparative pro-verb clause `{complete}` must score >= 0.60, got {syn}"
            );
            let low_eou = compute_adaptive_turn_score(Some(0.30), complete, &signals);
            let overridden = apply_sustained_silence_override(low_eou, 2_700);
            assert!(
                matches!(overridden.decision, TurnDecision::WaitMs(_)),
                "complete comparative pro-verb clause `{complete}` must submit via sustained silence, got {overridden:?}"
            );
        }

        for incomplete in [
            "I would like to do",
            "We should check as soon as we do",
            "Let's wait as long as they do",
            "This looks like we need to do",
            "That is as we should do",
            "Let's see if they want to do",
        ] {
            let eval = compute_adaptive_turn_score(Some(0.95), incomplete, &signals);
            assert_eq!(
                eval.decision,
                TurnDecision::Hold,
                "incomplete phrase `{incomplete}` must Hold, got {eval:?}"
            );
        }
    }

    #[test]
    fn switch_submit_fallback_restores_stripped_punct_and_blocks_accidental_or_incomplete() {
        assert!(
            switch_submit_fallback_score(
                "Option B works",
                "Option B works.",
                true,
                Some(0.88),
            )
            .is_some_and(|s| s >= 0.60),
            "concise 3-word punctuated declarative should qualify on switch"
        );
        assert!(
            switch_submit_fallback_score(
                "That works for me",
                "That works for me.",
                true,
                Some(0.91),
            )
            .is_some_and(|s| s >= 0.64),
            "4-word punctuated declarative should qualify on switch"
        );
        assert_eq!(
            switch_submit_fallback_score(
                "Can you check the",
                "Can you check the",
                true,
                Some(0.92),
            ),
            None
        );
        assert_eq!(
            switch_submit_fallback_score(
                "Ship the fix now",
                "Ship the fix now.",
                true,
                Some(0.30),
            ),
            None
        );
    }

    #[test]
    fn casual_style_suppresses_trailing_period_flush_but_preserves_questions_and_multi_sentence() {
        assert_eq!(
            plan_streaming_terminal_punct_flush_for_style(
                "Sounds good to me",
                "Sounds good to me.",
                crate::DictationStyle::Casual,
            ),
            None,
            "Casual style should not re-attach a stiff trailing period on short single-sentence text"
        );
        assert_eq!(
            plan_streaming_terminal_punct_flush_for_style(
                "Are you free at 3",
                "Are you free at 3?",
                crate::DictationStyle::Casual,
            ),
            Some((0, "?".to_string(), "Are you free at 3?".to_string())),
            "Casual style must preserve question marks"
        );
        assert_eq!(
            plan_streaming_terminal_punct_flush_for_style(
                "Sounds good. Let's ship it",
                "Sounds good. Let's ship it.",
                crate::DictationStyle::Casual,
            ),
            Some((0, ".".to_string(), "Sounds good. Let's ship it.".to_string())),
            "Casual style preserves punctuation on multi-sentence messages"
        );
        assert_eq!(
            plan_streaming_terminal_punct_flush_for_style(
                "Sounds good to me",
                "Sounds good to me.",
                crate::DictationStyle::Structured,
            ),
            Some((0, ".".to_string(), "Sounds good to me.".to_string())),
            "Structured style keeps trailing period flush"
        );
    }
}
