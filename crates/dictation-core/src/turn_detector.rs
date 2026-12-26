//! Adaptive End-of-Turn detection and Whisper 80-mel feature extraction for Smart Auto-Send.
//!
//! Combines:
//! 1. Exact 8-second Whisper log-mel spectrogram extraction (`[80, 800]`, left-zero-padded,
//!    zero-mean/unit-variance normalized per `pipecat-ai/smart-turn-v3`'s
//!    `WhisperFeatureExtractor(chunk_length=8, do_normalize=True)` contract).
//! 2. Fast pure-Rust syntactic closure scoring (questions, imperatives, setup statements,
//!    incomplete trailing clauses, and filler/backchannel filtering).
//! 3. Adaptive score fusion combining acoustic/prosodic `p_eou` (from Smart Turn v3 ONNX),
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
pub const FAST_SEND_WAIT_MS: u64 = 1_150;
/// Wait duration (ms) when turn completion confidence is moderate (`0.55 <= score < 0.82`).
pub const BREATHING_ROOM_WAIT_MS: u64 = 2_600;
/// Slightly more conservative wait durations when running without ONNX `p_eou` fallback.
pub const FALLBACK_FAST_SEND_WAIT_MS: u64 = 1_350;
pub const FALLBACK_BREATHING_ROOM_WAIT_MS: u64 = 2_800;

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

/// Trailing words that almost always indicate an unfinished clause in English speech.
const TRAILING_INCOMPLETE_WORDS: &[&str] = &[
    "and",
    "or",
    "but",
    "so",
    "because",
    "since",
    "although",
    "though",
    "while",
    "if",
    "when",
    "where",
    "whether",
    "unless",
    "until",
    "before",
    "after",
    "that",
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
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "with",
    "from",
    "about",
    "into",
    "onto",
    "by",
    "as",
    "like",
    "than",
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
    "just",
    "really",
    "very",
    "also",
    "still",
    "already",
    "um",
    "uh",
    "hmm",
];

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
    raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
        .to_ascii_lowercase()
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
            "um" | "uh" | "umm" | "uhh" | "hmm" | "hm" | "mm" | "ah" | "oh" | "er" | "err"
        )
    })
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
    let last = words[n - 1].as_str();
    let joined = words.join(" ");

    // Check incomplete trailing bigrams first ("can you", "what is", "let me", etc.).
    if n >= 2 {
        let last_two = format!("{} {}", words[n - 2], last);
        if TRAILING_INCOMPLETE_BIGRAMS.contains(&last_two.as_str()) {
            return 0.16;
        }
    }

    // Single-word trailing incomplete function word ("...and", "...because", "...the", "...to").
    // Exception: questions ending in a preposition after >= 4 words ("What am I looking at?",
    // "What is this about?", "Who is this for?", "Where does this come from?") ARE syntactically
    // complete in natural spoken English!
    let is_stranding_prep = matches!(
        last,
        "at" | "for" | "about" | "with" | "from" | "in" | "on" | "to" | "of"
    );
    let ends_question = trimmed.ends_with('?');
    let starts_interrogative = INTERROGATIVE_STARTERS.contains(&first);
    let valid_preposition_stranding =
        is_stranding_prep && n >= 4 && (ends_question || starts_interrogative);

    if TRAILING_INCOMPLETE_WORDS.contains(&last) && !valid_preposition_stranding {
        return 0.18;
    }

    // Very short 1-word utterances: only high if clearly a standalone imperative ("Summarize", "Explain").
    if n == 1 {
        if IMPERATIVE_STARTERS.contains(&first) {
            return 0.62;
        }
        return 0.22;
    }

    // Trailing question mark with complete clause -> strong completion!
    if ends_question {
        if n >= 3 || starts_interrogative {
            return 0.93;
        }
        return 0.78;
    }

    // Clear imperative command ("Explain this", "Summarize this page", "Compare these two options").
    if IMPERATIVE_STARTERS.contains(&first) {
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
            return 0.66;
        }
        return 0.54;
    }

    if n >= 6 {
        0.60
    } else {
        0.42
    }
}

/// Fuses Smart Turn v3 `p_eou`, syntactic closure, and desktop interaction cues into an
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

    let (combined, fast_ms, slow_ms, min_send_threshold) = match p_eou {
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
// Whisper 80-Mel Log-Mel Feature Extraction for Pipecat Smart Turn v3 ONNX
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
    /// Twiddle factors for 25-point DFT (`cos` / `sin` of `-2*pi*m*n/25`).
    dft25_re: [[f32; 25]; 25],
    dft25_im: [[f32; 25]; 25],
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

        // 3. Mixed-radix 400-point FFT tables (N = 16 * 25).
        let mut dft25_re = [[0.0_f32; 25]; 25];
        let mut dft25_im = [[0.0_f32; 25]; 25];
        for k in 0..25 {
            for n in 0..25 {
                let angle = -2.0 * std::f64::consts::PI * (k * n) as f64 / 25.0;
                dft25_re[k][n] = angle.cos() as f32;
                dft25_im[k][n] = angle.sin() as f32;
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
            dft25_re,
            dft25_im,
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

    // Stage 2: For each row k1 in 0..16, compute 25-point DFT -> frequency bin k = k1 + 16 * k2.
    // Only bins k <= 200 are needed for the real power spectrum!
    for k1 in 0..16 {
        let row_re = &mid_re[k1];
        let row_im = &mid_im[k1];
        for k2 in 0..25 {
            let bin = k1 + 16 * k2;
            if bin >= SMART_TURN_FREQ_BINS {
                break;
            }
            let w_re = &tables.dft25_re[k2];
            let w_im = &tables.dft25_im[k2];
            let mut sum_re = 0.0_f32;
            let mut sum_im = 0.0_f32;
            for n2 in 0..25 {
                let ar = row_re[n2];
                let ai = row_im[n2];
                let br = w_re[n2];
                let bi = w_im[n2];
                sum_re += ar * br - ai * bi;
                sum_im += ar * bi + ai * br;
            }
            out_power[bin] = sum_re * sum_re + sum_im * sum_im;
        }
    }
}

/// Extracts the exact `[80, 800]` (64,000 float32) log-mel spectrogram expected by
/// `pipecat-ai/smart-turn-v3` (`smart-turn-v3.2-cpu.onnx` input `"input_features"` of shape `[1, 80, 800]`).
///
/// Steps (matching `pipecat-ai/smart-turn/inference.py` + `WhisperFeatureExtractor(chunk_length=8, do_normalize=True)`):
/// 1. Truncate to last 8 seconds (128,000 samples) or left-pad with zeros so speech ends at right edge.
/// 2. Zero-mean / unit-variance normalize across the 128,000-sample waveform (`(x - mean) / sqrt(var + 1e-7)`).
/// 3. Center reflect-pad by 200 samples (`n_fft / 2`), compute 800 STFT frames (`n_fft=400, hop=160`, periodic Hann).
/// 4. Multiply power spectrum by 80-band Slaney mel filterbank (`0..8000 Hz`).
/// 5. Apply Whisper log10 dynamic-range clamping (`max(log10(max(x, 1e-10)), global_max - 8.0)`) and `(x + 4.0) / 4.0`.
pub fn extract_smart_turn_mel_features(pcm_16k: &[f32]) -> Vec<f32> {
    let tables = whisper_mel_tables();

    // 1. Build 8-second window (left-zero-padded if shorter, trailing 8s if longer).
    let mut window = vec![0.0_f32; SMART_TURN_WINDOW_SAMPLES];
    if pcm_16k.len() >= SMART_TURN_WINDOW_SAMPLES {
        let start = pcm_16k.len() - SMART_TURN_WINDOW_SAMPLES;
        for (dst, &s) in window.iter_mut().zip(&pcm_16k[start..]) {
            *dst = if s.is_finite() { s } else { 0.0 };
        }
    } else if !pcm_16k.is_empty() {
        let offset = SMART_TURN_WINDOW_SAMPLES - pcm_16k.len();
        for (dst, &s) in window[offset..].iter_mut().zip(pcm_16k.iter()) {
            *dst = if s.is_finite() { s } else { 0.0 };
        }
    }

    // 2. Zero-mean / unit-variance waveform normalization (`do_normalize=True`).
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
    let pad = SMART_TURN_N_FFT / 2;
    let mut padded = vec![0.0_f32; SMART_TURN_WINDOW_SAMPLES + 2 * pad];
    for i in 0..pad {
        padded[i] = window[pad - i];
    }
    padded[pad..pad + SMART_TURN_WINDOW_SAMPLES].copy_from_slice(&window);
    let last_idx = SMART_TURN_WINDOW_SAMPLES - 1;
    for i in 0..pad {
        padded[pad + SMART_TURN_WINDOW_SAMPLES + i] = window[last_idx - 1 - i];
    }

    // 4. Compute 800 frames of 80-bin log10 mel spectrogram stored in row-major `[80, 800]`.
    let mut features = vec![0.0_f32; SMART_TURN_N_MELS * SMART_TURN_N_FRAMES];
    let mut frame_buf = [0.0_f32; SMART_TURN_N_FFT];
    let mut power = [0.0_f32; SMART_TURN_FREQ_BINS];
    let mut global_max = f32::NEG_INFINITY;

    for t in 0..SMART_TURN_N_FRAMES {
        let start = t * SMART_TURN_HOP_LENGTH;
        let slice = &padded[start..start + SMART_TURN_N_FFT];
        for i in 0..SMART_TURN_N_FFT {
            frame_buf[i] = slice[i] * tables.hann[i];
        }
        power_spectrum_400(&frame_buf, tables, &mut power);

        for m in 0..SMART_TURN_N_MELS {
            let (k_start, k_end) = tables.mel_ranges[m];
            let mut acc = 0.0_f32;
            let row_offset = m * SMART_TURN_FREQ_BINS;
            let row = &tables.mel_filters[row_offset + k_start..row_offset + k_end];
            for (&w, &p) in row.iter().zip(&power[k_start..k_end]) {
                acc += w * p;
            }
            let log_val = acc.max(1e-10).log10();
            if log_val > global_max {
                global_max = log_val;
            }
            features[m * SMART_TURN_N_FRAMES + t] = log_val;
        }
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
}
