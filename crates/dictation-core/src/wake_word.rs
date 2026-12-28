//! Configurable leading wake-word detection (default `"bugle"`) for hands-free Ask HUD routing.
//!
//! Pure, deterministic, zero-allocation-friendly matching used by:
//! 1. Standby wake spotting (outside text inputs: Chrome, PDFs, Desktop, Ask-routed apps).
//! 2. Zero-keystroke hot-pivot (inside editable inputs: Orca, Cursor, Slack — redirects to Ask HUD
//!    before typing a single character when you address Bugle directly).
//! 3. Ask HUD transcript stripping (cleanly removes the leading wake word before sending to the LLM).

/// Default wake word that addresses Bugle directly (case-insensitive, comma-separated aliases supported).
pub const DEFAULT_WAKE_WORD: &str = "bugle";

/// Result of matching a configured wake word at the start of an utterance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WakeWordMatch {
    /// Canonical matched phrase (e.g. `"bugle"` or `"hey bugle"`).
    pub matched_phrase: String,
    /// Remaining utterance text after removing the wake word and leading punctuation/whitespace.
    /// Empty when the user spoke only the wake word (pause-after-wake flow).
    pub stripped_prompt: String,
    /// True when the wake word was framed vocatively (preceded by `"hey"`/`"ok"`/`"yo"`, followed
    /// by punctuation like `,`/`?`/`!`, or spoken standalone).
    pub had_vocative_pause: bool,
}

/// Optional polite lead-ins that naturally precede a single-word wake word ("Hey Bugle, ...").
const VOCATIVE_LEAD_INS: &[&str] = &["hey", "ok", "okay", "yo", "hi"];

/// Safe phonetic near-misses that fast streaming Whisper (`tiny.en`/`base.en`) frequently emits
/// for the default wake word `"bugle"`. Deliberately excludes `"google"` to avoid false wakes.
const BUGLE_PHONETIC_ALIASES: &[&str] = &[
    "beagle", "buggle", "buegle", "boogle", "beugle", "byugle", "bjugle", "bugel", "bugal",
];

/// Verbs/auxiliaries that strongly signal the wake word is the grammatical **subject** of a
/// declarative sentence (`"Bugle is crashing"`, `"Bugle should use 30s"`, `"Bugle needs tests"`)
/// rather than a vocative address to the assistant, when there is no vocative pause/comma and
/// no interrogative inversion.
const DECLARATIVE_SUBJECT_FOLLOWERS: &[&str] = &[
    "is",
    "was",
    "has",
    "had",
    "does",
    "did",
    "isn't",
    "wasn't",
    "hasn't",
    "hadn't",
    "doesn't",
    "didn't",
    "can't",
    "won't",
    "shouldn't",
    "wouldn't",
    "couldn't",
    "will",
    "would",
    "should",
    "could",
    "might",
    "must",
    "needs",
    "uses",
    "runs",
    "keeps",
    "makes",
    "takes",
    "gives",
    "works",
    "fails",
    "crashes",
    "starts",
    "stops",
    "sends",
    "types",
    "opens",
    "closes",
    "stores",
    "loads",
    "saves",
    "handles",
    "supports",
    "checks",
    "reads",
    "writes",
    "listens",
    "captures",
    "detects",
    "thinks",
    "says",
    "shows",
    "hides",
    "already",
    "still",
    "also",
    "never",
    "always",
    "currently",
];

/// Auxiliaries that can introduce a direct question when immediately followed by a 2nd-person or
/// demonstrative subject (`"Bugle is this right?"`, `"Bugle can you explain this?"`, `"Bugle does
/// that work?"`).
const INTERROGATIVE_AUXILIARIES: &[&str] = &[
    "is", "was", "has", "does", "did", "can", "could", "would", "will", "should",
];

const INTERROGATIVE_SUBJECTS: &[&str] = &[
    "you", "this", "that", "there", "it", "i", "we", "they", "he", "she", "my", "our", "the",
];

/// Common noun compounds where the wake word modifies a technical noun (`"Bugle docs"`,
/// `"Bugle app"`, `"Bugle settings"`, `"Bugle pipeline"`) rather than addressing the assistant.
const NOUN_COMPOUND_FOLLOWERS: &[&str] = &[
    "app",
    "binary",
    "branch",
    "build",
    "card",
    "cards",
    "cli",
    "code",
    "codebase",
    "config",
    "debug",
    "doc",
    "docs",
    "documentation",
    "error",
    "errors",
    "feature",
    "features",
    "hud",
    "issue",
    "issues",
    "log",
    "logs",
    "mode",
    "model",
    "models",
    "pill",
    "pipeline",
    "pr",
    "prompt",
    "release",
    "repo",
    "repository",
    "server",
    "setting",
    "settings",
    "test",
    "tests",
    "ui",
    "version",
    "voice",
    "window",
];

#[derive(Debug, Clone)]
struct RawToken<'a> {
    raw: &'a str,
    norm: String,
    start: usize,
    end: usize,
    /// True if trailing punctuation (`,` `.` `?` `!` `:` `;` `—` `-`) immediately follows the token.
    has_trailing_pause_punct: bool,
    /// True if the raw token looks like a possessive (`Bugle's` / `Bugle’s`).
    is_possessive: bool,
}

fn tokenize_with_spans(text: &str) -> Vec<RawToken<'_>> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let end = i;
        let raw = &text[start..end];
        let trimmed_lead =
            raw.trim_start_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’');
        let trimmed =
            trimmed_lead.trim_end_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’');
        let trailing = &trimmed_lead[trimmed.len()..];
        let has_trailing_pause_punct = trailing
            .chars()
            .any(|c| matches!(c, ',' | '.' | '?' | '!' | ':' | ';' | '-' | '—' | '–'));
        let lower = trimmed.to_ascii_lowercase().replace('’', "'");
        let is_possessive = lower.ends_with("'s") && lower.len() > 2;
        let norm = lower
            .trim_matches('\'')
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '\'')
            .collect::<String>();
        if !norm.is_empty() {
            out.push(RawToken {
                raw,
                norm,
                start,
                end,
                has_trailing_pause_punct,
                is_possessive,
            });
        }
    }
    out
}

/// Parses a user-configured wake-word specification (comma/semicolon/newline-separated aliases)
/// into normalized word sequences, expanding safe phonetic aliases for `"bugle"`.
pub fn parse_wake_word_variants(spec: &str) -> Vec<Vec<String>> {
    let mut variants: Vec<Vec<String>> = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for entry in spec.split([',', ';', '\n']) {
        let words: Vec<String> = entry
            .split_whitespace()
            .map(|w| {
                w.to_ascii_lowercase()
                    .replace('’', "'")
                    .chars()
                    .filter(|c| c.is_alphanumeric() || *c == '\'')
                    .collect::<String>()
            })
            .filter(|w| !w.is_empty())
            .collect();
        if words.is_empty() {
            continue;
        }
        let key = words.join(" ");
        if seen.insert(key) {
            variants.push(words.clone());
        }
        // Automatically attach safe phonetic near-misses when "bugle" is the target word
        // (either standalone `"bugle"` or `"<lead> bugle"`).
        if words.last().is_some_and(|w| w == "bugle") {
            for alias in BUGLE_PHONETIC_ALIASES {
                let mut alt = words.clone();
                if let Some(last) = alt.last_mut() {
                    *last = (*alias).to_string();
                }
                let alt_key = alt.join(" ");
                if seen.insert(alt_key) {
                    variants.push(alt);
                }
            }
        }
    }

    // Longest-first so `"hey bugle"` matches before `"bugle"` when both are configured.
    variants.sort_by_key(|a| std::cmp::Reverse(a.len()));
    variants
}

/// Returns the primary display wake word (e.g. `"Bugle"`) for UI hints and Whisper probe prompts.
pub fn primary_wake_word(spec: &str) -> Option<String> {
    spec.split([',', ';', '\n'])
        .map(str::trim)
        .find(|s| !s.is_empty())
        .map(|s| s.to_string())
}

/// Builds a tiny 1–3 word Whisper `initial_prompt` hint (e.g. `"Bugle."`) used strictly by the
/// standby wake-word probe so fast streaming models spell custom wake words reliably.
pub fn build_wake_word_whisper_prompt(spec: &str) -> Option<String> {
    let mut terms = Vec::new();
    for entry in spec.split([',', ';', '\n']) {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut chars = trimmed.chars();
        let cap = match chars.next() {
            Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
            None => continue,
        };
        if !terms.iter().any(|t: &String| t.eq_ignore_ascii_case(&cap)) {
            terms.push(cap);
        }
        if terms.len() >= 3 {
            break;
        }
    }
    if terms.is_empty() {
        None
    } else {
        Some(format!("{}.", terms.join(", ")))
    }
}

fn capitalize_prompt_start(s: &str) -> String {
    let trimmed = s
        .trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, ',' | '.' | '?' | '!' | ':' | ';' | '-' | '—' | '–')
        })
        .trim_end();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut chars = trimmed.chars();
    match chars.next() {
        Some(first) if first.is_ascii_lowercase() => {
            format!("{}{}", first.to_ascii_uppercase(), chars.as_str())
        }
        _ => trimmed.to_string(),
    }
}

fn looks_like_interrogative_request(rest_tokens: &[RawToken<'_>], full_rest: &str) -> bool {
    let Some(first) = rest_tokens.first() else {
        return false;
    };
    if !INTERROGATIVE_AUXILIARIES.contains(&first.norm.as_str()) {
        return false;
    }
    let second_is_subject = rest_tokens
        .get(1)
        .is_some_and(|t| INTERROGATIVE_SUBJECTS.contains(&t.norm.as_str()));
    if second_is_subject {
        return true;
    }
    full_rest.trim_end().ends_with('?')
}

/// Matches a configured wake word at the start of `transcript`.
///
/// When `apply_grammar_guard` is `true`, rejects non-vocative declarative sentences where the
/// wake word is clearly the grammatical subject or a noun modifier (e.g. `"Bugle is crashing in
/// production"`, `"Bugle's docs need updating"`, `"Bugle pipeline tests failed"`), while keeping
/// vocative addresses (`"Bugle, is this right?"`, `"Bugle what's on my screen?"`, `"Bugle
/// summarize this"`, `"Hey Bugle ..."`, and standalone `"Bugle"`).
pub fn match_leading_wake_word(
    transcript: &str,
    wake_word_spec: &str,
    apply_grammar_guard: bool,
) -> Option<WakeWordMatch> {
    let trimmed = transcript.trim();
    if trimmed.is_empty() {
        return None;
    }
    let variants = parse_wake_word_variants(wake_word_spec);
    if variants.is_empty() {
        return None;
    }
    let tokens = tokenize_with_spans(trimmed);
    if tokens.is_empty() {
        return None;
    }

    // Check both direct start (`token[0..]`) and optional polite lead-in (`"hey"` + `token[1..]`).
    let mut matched: Option<(usize, String, bool)> = None;

    for variant in &variants {
        if tokens.len() >= variant.len()
            && variant
                .iter()
                .enumerate()
                .all(|(idx, w)| !tokens[idx].is_possessive && tokens[idx].norm == *w)
        {
            let consumed = variant.len();
            let last_tok = &tokens[consumed - 1];
            let has_lead_in = variant.len() >= 2
                && VOCATIVE_LEAD_INS.contains(&variant[0].as_str());
            let had_vocative_pause =
                has_lead_in || last_tok.has_trailing_pause_punct || consumed == tokens.len();
            matched = Some((consumed, variant.join(" "), had_vocative_pause));
            break;
        }
    }

    if matched.is_none()
        && tokens.len() >= 2
        && VOCATIVE_LEAD_INS.contains(&tokens[0].norm.as_str())
    {
        for variant in &variants {
            if tokens.len() > variant.len()
                && variant
                    .iter()
                    .enumerate()
                    .all(|(idx, w)| !tokens[1 + idx].is_possessive && tokens[1 + idx].norm == *w)
            {
                let consumed = 1 + variant.len();
                matched = Some((
                    consumed,
                    format!("{} {}", tokens[0].norm, variant.join(" ")),
                    true,
                ));
                break;
            }
        }
    }

    let (consumed_tokens, matched_phrase, had_vocative_pause) = matched?;
    let cut_byte = tokens[consumed_tokens - 1].end;
    let raw_rest = &trimmed[cut_byte..];
    let rest_tokens = &tokens[consumed_tokens..];

    if apply_grammar_guard && !had_vocative_pause && !rest_tokens.is_empty() {
        let next_word = rest_tokens[0].norm.as_str();
        // Reject noun compounds like "Bugle docs are..." or "Bugle settings..."
        if NOUN_COMPOUND_FOLLOWERS.contains(&next_word) {
            return None;
        }
        // Reject declarative subject-verb statements like "Bugle is crashing" or "Bugle should use 30s",
        // while still allowing direct questions like "Bugle is this right?" or "Bugle can you help?".
        if DECLARATIVE_SUBJECT_FOLLOWERS.contains(&next_word)
            && !looks_like_interrogative_request(rest_tokens, raw_rest)
        {
            return None;
        }
    }

    // Preserve raw casing if it wasn't lowercased by punctuation, otherwise sentence-case cleanly.
    let _ = tokens[0].raw;
    let _ = tokens[0].start;
    let stripped_prompt = capitalize_prompt_start(raw_rest);

    Some(WakeWordMatch {
        matched_phrase,
        stripped_prompt,
        had_vocative_pause,
    })
}

/// Convenience helper for stripping a confirmed leading wake word inside an already-woken Ask HUD
/// session (never suppresses via grammar guard because the user already woke Ask HUD).
pub fn strip_leading_wake_word(transcript: &str, wake_word_spec: &str) -> String {
    match match_leading_wake_word(transcript, wake_word_spec, false) {
        Some(m) => m.stripped_prompt,
        None => transcript.trim().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_default_bugle_wake_word_variants_and_strips_cleanly() {
        let m = match_leading_wake_word("Bugle, what's on my screen?", DEFAULT_WAKE_WORD, true)
            .expect("comma-delimited wake word should match");
        assert_eq!(m.stripped_prompt, "What's on my screen?");
        assert!(m.had_vocative_pause);

        let m = match_leading_wake_word("Bugle summarize this page", DEFAULT_WAKE_WORD, true)
            .expect("imperative wake word should match");
        assert_eq!(m.stripped_prompt, "Summarize this page");

        let m = match_leading_wake_word("Hey Bugle what did Sarah say?", DEFAULT_WAKE_WORD, true)
            .expect("polite lead-in should match");
        assert_eq!(m.stripped_prompt, "What did Sarah say?");
        assert!(m.had_vocative_pause);

        // Standalone pause-after-wake ("Bugle")
        let m = match_leading_wake_word("Bugle.", DEFAULT_WAKE_WORD, true)
            .expect("standalone wake word should match");
        assert_eq!(m.stripped_prompt, "");
        assert!(m.had_vocative_pause);

        // Phonetic near-miss from fast streaming Whisper ("Beagle, summarize this")
        let m = match_leading_wake_word("Beagle, summarize this tab", DEFAULT_WAKE_WORD, true)
            .expect("phonetic near-miss should match for bugle");
        assert_eq!(m.stripped_prompt, "Summarize this tab");

        // Never false-trigger on "Google"!
        assert!(match_leading_wake_word("Google what's the weather", DEFAULT_WAKE_WORD, true).is_none());

        // Never trigger when "Bugle" appears mid-sentence.
        assert!(
            match_leading_wake_word("Update the Bugle docs to mention wake words", DEFAULT_WAKE_WORD, true)
                .is_none()
        );
    }

    #[test]
    fn grammar_guard_preserves_declarative_dictation_while_catching_direct_questions() {
        // Declarative subject-verb statements stay as dictation inside text inputs!
        for dictation in [
            "Bugle is crashing in production right now",
            "Bugle was supposed to disarm after 30 seconds",
            "Bugle should use Apple Neural Engine for voice lock",
            "Bugle does not build on Linux without dbus",
            "Bugle's docs need updating for the new map",
            "Bugle docs are located in apps/docs",
            "Bugle settings drawer has a toggle for this",
        ] {
            assert!(
                match_leading_wake_word(dictation, DEFAULT_WAKE_WORD, true).is_none(),
                "declarative dictation `{dictation}` should NOT trigger Ask HUD"
            );
        }

        // Direct questions & vocative pauses still trigger Ask HUD reliably!
        for ask in [
            ("Bugle, is this a bug?", "Is this a bug?"),
            ("Bugle is this right?", "Is this right?"),
            ("Bugle can you explain this stack trace?", "Can you explain this stack trace?"),
            ("Bugle does this look safe?", "Does this look safe?"),
            ("Bugle what's causing this test failure?", "What's causing this test failure?"),
            ("Bugle explain this error", "Explain this error"),
            ("Hey Bugle is the build green", "Is the build green"),
        ] {
            let m = match_leading_wake_word(ask.0, DEFAULT_WAKE_WORD, true)
                .unwrap_or_else(|| panic!("expected `{}` to trigger Ask HUD", ask.0));
            assert_eq!(m.stripped_prompt, ask.1);
        }
    }

    #[test]
    fn supports_custom_user_configured_wake_words_and_aliases() {
        let spec = "jarvis, hey atlas";
        let m = match_leading_wake_word("Jarvis, run a quick summary", spec, true)
            .expect("custom wake word should match");
        assert_eq!(m.stripped_prompt, "Run a quick summary");

        let m = match_leading_wake_word("Hey Atlas what is on my screen?", spec, true)
            .expect("multi-word alias should match");
        assert_eq!(m.stripped_prompt, "What is on my screen?");

        // Old default "bugle" should NOT match once user changes wake word to "jarvis".
        assert!(match_leading_wake_word("Bugle, summarize this", spec, true).is_none());

        assert_eq!(
            build_wake_word_whisper_prompt(spec).as_deref(),
            Some("Jarvis, Hey atlas.")
        );
    }
}
