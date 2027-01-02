//! Zero-latency (<1 ms) deterministic text post-processing for live & finalized dictation:
//!
//! 1. Smart filler-word removal (`um`, `uh`, `er`, `erm`, `ah`, `hmm`, etc.) that preserves
//!    sentence capitalization, trailing punctuation, and ALL-CAPS acronyms (`ER`, `UM`).
//! 2. Personal dictionary spelling normalization with:
//!    - explicit `"heard as"` aliases (`Antigravity = anti gravity | anti-gravity`)
//!    - exact case-insensitive canonical casing (`tauri` -> `Tauri`, `whisper.cpp` -> `whisper.cpp`)
//!    - exact two-word compound joins (`type script` -> `TypeScript` when `TypeScript` is in the dictionary)
//!    - conservative phonetic + edit-distance near-miss matching (terms >= 5 ASCII letters,
//!      guarded by a common-English-word protection filter so ordinary words are never rewritten).

use std::collections::{HashMap, HashSet};

/// Parsed personal vocabulary entry (`"Term"` or `"Term = alias 1 | alias 2"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VocabEntry {
    pub term: String,
    pub heard_as: Vec<String>,
}

/// Parses a single user vocabulary string.
///
/// Supported formats:
/// - `"Tauri"` -> `VocabEntry { term: "Tauri", heard_as: [] }`
/// - `"Tauri = Tory | Towery"` -> `VocabEntry { term: "Tauri", heard_as: ["Tory", "Towery"] }`
pub fn parse_vocabulary_entry(raw: &str) -> Option<VocabEntry> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((left, right)) = trimmed.split_once('=') {
        let term = left.trim();
        if term.chars().count() < 2 {
            return None;
        }
        let heard_as: Vec<String> = right
            .split('|')
            .map(|s| s.trim())
            .filter(|s| s.chars().count() >= 2 && !s.eq_ignore_ascii_case(term))
            .map(ToString::to_string)
            .collect();
        Some(VocabEntry {
            term: term.to_string(),
            heard_as,
        })
    } else if trimmed.chars().count() >= 2 {
        Some(VocabEntry {
            term: trimmed.to_string(),
            heard_as: Vec::new(),
        })
    } else {
        None
    }
}

/// Extracts clean canonical terms (stripping any `= alias1 | alias2` suffix) for Whisper's `initial_prompt`.
pub fn extract_canonical_terms(raw_entries: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw in raw_entries {
        if let Some(entry) = parse_vocabulary_entry(raw) {
            if seen.insert(entry.term.to_lowercase()) {
                out.push(entry.term);
            }
        }
    }
    out
}

/// Zero-latency deterministic dictation tone and formatting style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DictationStyle {
    /// Standard passthrough (filler cleanup + vocabulary normalization, no tone styling).
    #[default]
    Standard,
    /// Conversational chat style (Slack, Messages, Discord): drops stiff trailing period on
    /// short single-sentence utterances while preserving `?`, `!`, `...`, and abbreviations.
    Casual,
    /// Structured prose style (Email, Docs, Notion, Linear): crisp capitalization, explicit
    /// spoken paragraph breaks (`new paragraph`), and sequential spoken list formatting on final pass.
    Structured,
    /// Code-literal style (IDEs, Terminals, Coding Agents): preserves technical tokens and
    /// converts unambiguous spoken `<ident> dot <ext>` filenames (`main dot rs` -> `main.rs`).
    CodeLiteral,
}

/// Configuration for the deterministic dictation text pipeline.
#[derive(Debug, Clone)]
pub struct DictationTextPipeline {
    pub remove_fillers: bool,
    pub collapse_disfluencies: bool,
    pub style: DictationStyle,
    entries: Vec<CompiledEntry>,
    aliases: Vec<CompiledAlias>,
    single_word_terms: Vec<CompiledNearMissTerm>,
    hyphen_near_miss_by_first: HashMap<String, Vec<CompiledHyphenNearMiss>>,
    entries_by_first: HashMap<String, Vec<usize>>,
    aliases_by_first: HashMap<String, Vec<usize>>,
    compound_by_joined: HashMap<String, usize>,
    exact_single_words: HashSet<String>,
}

#[derive(Debug, Clone)]
struct CompiledEntry {
    term: String,
    lower_tokens: Vec<String>,
    lower_joined: String,
}

#[derive(Debug, Clone)]
struct CompiledAlias {
    alias_tokens: Vec<String>,
    term: String,
}

/// Unambiguous modern developer & AI proper nouns that Whisper's pre-2023 tokenizer routinely
/// splits, lowercases, or voices-assimilates (`"chat gpt"` / `"ChadGBT"` -> `"ChatGPT"`,
/// `"anti-gravity"` -> `"Antigravity"`, `"gitlab"` -> `"GitLab"`, `"claude"` -> `"Claude"`).
///
/// Every entry MUST be a genuine non-common technical identifier (never an everyday English
/// word like `"whisper"` or `"agent"`) so default normalization carries zero prose-rewrite risk.
pub const BUILTIN_TECH_VOCABULARY: &[&str] = &[
    "Anthropic",
    "Antigravity",
    "ChatGPT",
    "Claude",
    "Codex",
    "CoreML",
    "Datadog",
    "FastAPI",
    "GitHub",
    "GitLab",
    "GraphQL",
    "iOS",
    "JavaScript",
    "Kubernetes",
    "macOS",
    "Next.js",
    "Node.js",
    "NumPy",
    "OAuth",
    "ONNX",
    "OpenAI",
    "PostgreSQL",
    "pytest",
    "PyTorch",
    "Qwen",
    "SciPy",
    "SQLite",
    "Tauri",
    "TypeScript",
    "VSCode",
    "WebSocket",
    "Xcode",
];

/// Returns `true` when `term` is unmistakably a structural technical identifier — CamelCase /
/// internal uppercase (`GitLab`, `ChatGPT`, `macOS`), a non-common all-caps acronym (`GPU`,
/// `ONNX`, `MCP`), or an identifier with digits/code punctuation (`Next.js`, `computer-hud`).
///
/// Used to filter noisy window/screen terms so ordinary TitleCase prose words in window titles
/// (e.g. `"Debugging"`, `"Improving"`, `"Submission"`) never force mid-sentence capitalization.
pub fn is_structural_tech_identifier(term: &str) -> bool {
    let trimmed = term.trim();
    if trimmed.len() < 2 || trimmed.len() > 40 {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let is_all_caps_acronym = trimmed.len() >= 2
        && trimmed.len() <= 6
        && trimmed.bytes().all(|b| b.is_ascii_uppercase());
    if is_all_caps_acronym {
        return !is_common_english_word(&lower);
    }
    let has_internal_upper = trimmed.chars().skip(1).any(|c| c.is_ascii_uppercase());
    let has_tech_punct_or_digit = trimmed
        .chars()
        .any(|c| c.is_ascii_digit() || matches!(c, '.' | '_' | '-' | '+' | '/'));
    has_internal_upper || has_tech_punct_or_digit
}

/// Returns `true` when a user-learned term (from explicit corrections in `learned-vocab.json`)
/// is safe to include in `DictationTextPipeline` without capitalizing common English words.
pub fn is_safe_auto_pipeline_term(term: &str) -> bool {
    let trimmed = term.trim();
    if is_structural_tech_identifier(trimmed) {
        return true;
    }
    if trimmed.len() < 4 || trimmed.len() > 40 {
        return false;
    }
    !is_common_english_word(&trimmed.to_ascii_lowercase())
}

#[derive(Debug, Clone)]
struct CompiledNearMissTerm {
    term: String,
    lower: String,
    sound: String,
    voiced_sound: String,
}

#[derive(Debug, Clone)]
struct CompiledHyphenNearMiss {
    term: String,
    second_lower: String,
    second_sound: String,
    second_reduced_sound: String,
}

/// Strips a single word-final alveolar stop (`t`/`d`) after a consonant (`s`/`k`/`p`/`n`/`f`/`l`)
/// from a [`sound_key`] to model standard English word-final consonant-cluster reduction
/// (e.g. `"next"` -> `"nakst"` -> `"naks"`, matching `"necks"` -> `"naks"`).
fn strip_final_stop_cluster(sound: &str) -> &str {
    let bytes = sound.as_bytes();
    if bytes.len() >= 4
        && matches!(bytes[bytes.len() - 1], b't' | b'd')
        && matches!(
            bytes[bytes.len() - 2],
            b's' | b'k' | b'p' | b'n' | b'f' | b'l'
        )
    {
        &sound[..bytes.len() - 1]
    } else {
        sound
    }
}

fn trim_alias_outer_punct(s: &str) -> &str {
    s.trim().trim_matches(|c: char| {
        matches!(
            c,
            '.' | ','
                | '!'
                | '?'
                | ';'
                | ':'
                | '"'
                | '\''
                | '`'
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | '<'
                | '>'
                | '…'
                | '“'
                | '”'
                | '‘'
                | '’'
        )
    })
}

/// Returns `true` when `candidate` is a plain all-lowercase missing-space typo created by
/// accidentally deleting a space next to an adjacent clause/determiner glue word during a manual
/// edit (e.g. `"come in and"` -> `"commitand"`, `"push the"` -> `"pushthe"`, `"the changes"` ->
/// `"thechanges"`). Genuine technical compounds (`"worktree"`, `"TypeScript"`, `"plugin"`,
/// `"auto-next"`, `"GitLab"`) and common English words are never flagged.
pub fn is_missing_space_edit_typo(candidate: &str, raw_text: &str, corrected_text: &str) -> bool {
    const NON_COMPOUND_GLUE_WORDS: &[&str] = &[
        "and", "are", "could", "from", "have", "our", "should", "that", "the", "them", "they",
        "this", "was", "were", "will", "with", "would", "your",
    ];

    let trimmed = trim_alias_outer_punct(candidate);
    if trimmed.len() < 6
        || !trimmed.bytes().all(|b| b.is_ascii_lowercase())
        || is_common_english_word(trimmed)
    {
        return false;
    }

    let raw_tokens = split_match_tokens(raw_text);
    let corr_tokens = split_match_tokens(corrected_text);
    if raw_tokens.len() <= corr_tokens.len() {
        return false;
    }

    for &glue in NON_COMPOUND_GLUE_WORDS {
        let matches_boundary = trimmed
            .strip_suffix(glue)
            .is_some_and(|rest| rest.len() >= 3)
            || trimmed
                .strip_prefix(glue)
                .is_some_and(|rest| rest.len() >= 3);
        if !matches_boundary {
            continue;
        }
        let raw_n = raw_tokens.iter().filter(|t| t.as_str() == glue).count();
        let corr_n = corr_tokens.iter().filter(|t| t.as_str() == glue).count();
        if raw_n > corr_n {
            return true;
        }
    }
    false
}

/// Returns `true` when `(heard -> intended)` learned from an explicit user edit is safe to run
/// deterministically in [`DictationTextPipeline`] without risking false rewrites on ordinary
/// English prose.
pub fn is_safe_learned_alias(heard: &str, intended: &str) -> bool {
    let heard = trim_alias_outer_punct(heard);
    let intended = trim_alias_outer_punct(intended);
    if heard.is_empty()
        || intended.is_empty()
        || heard.len() > 40
        || intended.len() > 40
        || heard.eq_ignore_ascii_case(intended)
        || heard.contains('=')
        || heard.contains('|')
        || intended.contains('=')
        || intended.contains('|')
        || !heard.bytes().any(|b| b.is_ascii_alphabetic())
        || !intended.bytes().any(|b| b.is_ascii_alphabetic())
    {
        return false;
    }

    let heard_tokens = split_match_tokens(heard);
    let intended_tokens = split_match_tokens(intended);
    if heard_tokens.is_empty()
        || heard_tokens.len() > 4
        || intended_tokens.is_empty()
        || intended_tokens.len() > 4
    {
        return false;
    }

    // Never turn a missing-space typo from a manual edit (e.g. `"come in and"` -> `"commitand"`,
    // `"push the"` -> `"pushthe"`) into a deterministic rewrite alias.
    if intended_tokens
        .iter()
        .any(|t| is_missing_space_edit_typo(t, heard, intended))
    {
        return false;
    }

    // Target must be a distinctive/technical term (never rewrite into ordinary everyday prose
    // like `"read" -> "ran"`, `"more" -> "for"`, or `"pillow" -> "pill"`).
    let intended_distinctive = is_structural_tech_identifier(intended)
        || intended_tokens
            .iter()
            .any(|t| t.len() >= 5 && !is_common_english_word(t));
    if !intended_distinctive {
        return false;
    }

    // Require acoustic/phonetic plausibility so semantic rephrases (e.g. `"the app"` ->
    // `"Antigravity"`, `"auto-save"` -> `"auto-next"`) never become deterministic aliases while
    // genuine Whisper mishearings (`"auto-necks"` -> `"auto-next"`, `"Goodlam"` -> `"GitLab"`,
    // `"ParcTree"` -> `"worktree"`, `"work for you Triad"` -> `"worktree add"`) always qualify.
    let heard_joined = heard_tokens.concat();
    let intended_joined = intended_tokens.concat();
    let hs_raw = sound_key(&heard_joined);
    let is_raw = sound_key(&intended_joined);
    let hs = voiced_folded_sound_key(strip_final_stop_cluster(&hs_raw));
    let is = voiced_folded_sound_key(strip_final_stop_cluster(&is_raw));
    let max_sound_len = hs.len().max(is.len());
    if max_sound_len == 0 || levenshtein_ascii(&hs, &is) * 100 > max_sound_len * 50 {
        return false;
    }

    if heard_tokens.len() == 1 {
        return heard.len() >= 4 && !is_common_english_word(&heard_tokens[0]);
    }

    if heard.len() < 5 {
        return false;
    }

    // Never turn an article-headed noun phrase (`"the app"`, `"a tool"`) into a global alias
    // unless the intended target shares that leading article.
    if matches!(heard_tokens[0].as_str(), "the" | "a" | "an")
        && intended_tokens.first() != heard_tokens.first()
    {
        return false;
    }

    // Multi-token / hyphenated heard form: safe when it contains a non-common token (e.g.
    // `"auto-necks"`, `"work for you Triad"`, `"chat gpt"`), OR when its joined sound matches the
    // joined intended sound (e.g. `"type script"` -> `"TypeScript"`, `"work-tree"` -> `"worktree"`).
    let has_non_common_heard = heard_tokens
        .iter()
        .any(|t| t.len() >= 3 && !is_common_english_word(t));
    if has_non_common_heard {
        return true;
    }

    hs == is
}

/// Extracts safe `(heard, intended)` deterministic alias pairs from an explicit user edit
/// (`raw_text` -> `corrected_text`) using word-level LCS diffing, so edits anywhere in a long
/// utterance are captured and ordinary prose edits are filtered out.
pub fn extract_safe_correction_aliases(raw_text: &str, corrected_text: &str) -> Vec<(String, String)> {
    let a: Vec<&str> = raw_text.split_whitespace().collect();
    let b: Vec<&str> = corrected_text.split_whitespace().collect();
    let n = a.len();
    let m = b.len();
    if n == 0 || m == 0 || n.saturating_mul(m) > 250_000 {
        return Vec::new();
    }

    let mut dp = vec![vec![0u32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if a[i] == b[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }

    let mut out: Vec<(String, String)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut del: Vec<&str> = Vec::new();
    let mut ins: Vec<&str> = Vec::new();

    let flush = |del: &mut Vec<&str>,
                 ins: &mut Vec<&str>,
                 out: &mut Vec<(String, String)>,
                 seen: &mut HashSet<String>| {
        if !del.is_empty() && !ins.is_empty() && del.len() <= 4 && ins.len() <= 4 {
            let heard_joined = del.join(" ");
            let intended_joined = ins.join(" ");
            let heard = trim_alias_outer_punct(&heard_joined);
            let intended = trim_alias_outer_punct(&intended_joined);
            if is_safe_learned_alias(heard, intended) {
                let key = heard.to_ascii_lowercase();
                if seen.insert(key) {
                    out.push((heard.to_string(), intended.to_string()));
                }
            }
        }
        del.clear();
        ins.clear();
    };

    let (mut i, mut j) = (0usize, 0usize);
    while i < n && j < m {
        if a[i] == b[j] {
            flush(&mut del, &mut ins, &mut out, &mut seen);
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            del.push(a[i]);
            i += 1;
        } else {
            ins.push(b[j]);
            j += 1;
        }
    }
    while i < n {
        del.push(a[i]);
        i += 1;
    }
    while j < m {
        ins.push(b[j]);
        j += 1;
    }
    flush(&mut del, &mut ins, &mut out, &mut seen);

    out
}

/// Extracts a focused `(heard, intended)` window of at most `max_chars` centered around the first
/// differing word between `raw_text` and `corrected_text`, avoiding blind 0..160 truncation that
/// drops edits occurring later in multi-sentence utterances.
pub fn extract_focused_correction_window(
    raw_text: &str,
    corrected_text: &str,
    max_chars: usize,
) -> (String, String) {
    let raw = raw_text.trim();
    let corr = corrected_text.trim();
    if max_chars == 0 || (raw.chars().count() <= max_chars && corr.chars().count() <= max_chars) {
        return (raw.to_string(), corr.to_string());
    }
    let a: Vec<&str> = raw.split_whitespace().collect();
    let b: Vec<&str> = corr.split_whitespace().collect();
    let mut diff_idx = 0usize;
    while diff_idx < a.len() && diff_idx < b.len() && a[diff_idx] == b[diff_idx] {
        diff_idx += 1;
    }
    let slice_window = |words: &[&str], center: usize| -> String {
        if words.is_empty() {
            return String::new();
        }
        let start = center.min(words.len() - 1).saturating_sub(6);
        let mut out = String::new();
        for &w in &words[start..] {
            let extra = if out.is_empty() {
                w.chars().count()
            } else {
                w.chars().count() + 1
            };
            if out.chars().count() + extra > max_chars {
                if out.is_empty() {
                    return w.chars().take(max_chars).collect();
                }
                break;
            }
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(w);
        }
        out
    };
    (slice_window(&a, diff_idx), slice_window(&b, diff_idx))
}

impl DictationTextPipeline {
    /// Builds a text pipeline that layers user-pinned vocabulary (`custom_vocabulary`) first,
    /// followed by safe auto-learned terms (and safe `"Term = alias1 | alias2"` learned aliases),
    /// structural screen/window identifiers, and [`BUILTIN_TECH_VOCABULARY`], deduplicated
    /// case-insensitively so user preferences always win.
    pub fn with_context_vocabulary(
        remove_fillers: bool,
        user_vocabulary: &[String],
        learned_terms: &[String],
        screen_terms: &[String],
    ) -> Self {
        Self::with_adaptive_vocabulary(remove_fillers, user_vocabulary, learned_terms, &[], screen_terms)
    }

    /// Builds a text pipeline layered with adaptive user-profile vocabulary (`profile_terms` —
    /// active workspace/project terms + active inferred domain packs) between user-learned terms
    /// and structural screen identifiers.
    pub fn with_adaptive_vocabulary(
        remove_fillers: bool,
        user_vocabulary: &[String],
        learned_terms: &[String],
        profile_terms: &[String],
        screen_terms: &[String],
    ) -> Self {
        let mut merged_entries: Vec<VocabEntry> = Vec::with_capacity(
            user_vocabulary.len()
                + learned_terms.len()
                + profile_terms.len()
                + screen_terms.len()
                + BUILTIN_TECH_VOCABULARY.len(),
        );
        let mut idx_by_lower: HashMap<String, usize> = HashMap::new();

        for raw in user_vocabulary {
            if let Some(parsed) = parse_vocabulary_entry(raw) {
                let key = parsed.term.to_ascii_lowercase();
                if let Some(&idx) = idx_by_lower.get(&key) {
                    for alias in parsed.heard_as {
                        if !merged_entries[idx]
                            .heard_as
                            .iter()
                            .any(|a| a.eq_ignore_ascii_case(&alias))
                        {
                            merged_entries[idx].heard_as.push(alias);
                        }
                    }
                } else {
                    idx_by_lower.insert(key, merged_entries.len());
                    merged_entries.push(parsed);
                }
            }
        }
        for raw in learned_terms {
            let Some(mut parsed) = parse_vocabulary_entry(raw) else {
                continue;
            };
            if !is_safe_auto_pipeline_term(&parsed.term) {
                continue;
            }
            // Prefer richer canonical builtin casing when an auto-learned term matches a builtin
            // proper noun (e.g. learned "Gitlab = Goodlam" -> canonical "GitLab = Goodlam")
            // unless user_vocabulary already pinned its own casing.
            let key = parsed.term.to_ascii_lowercase();
            if !idx_by_lower.contains_key(&key) {
                if let Some(&builtin) = BUILTIN_TECH_VOCABULARY
                    .iter()
                    .find(|b| b.eq_ignore_ascii_case(&parsed.term))
                {
                    let builtin_up = builtin.chars().filter(|c| c.is_ascii_uppercase()).count();
                    let learned_up = parsed
                        .term
                        .chars()
                        .filter(|c| c.is_ascii_uppercase())
                        .count();
                    if builtin_up > learned_up {
                        parsed.term = builtin.to_string();
                    }
                }
            }
            let safe_aliases: Vec<String> = parsed
                .heard_as
                .into_iter()
                .filter(|alias| is_safe_learned_alias(alias, &parsed.term))
                .collect();
            if let Some(&idx) = idx_by_lower.get(&key) {
                for alias in safe_aliases {
                    if !merged_entries[idx]
                        .heard_as
                        .iter()
                        .any(|a| a.eq_ignore_ascii_case(&alias))
                    {
                        merged_entries[idx].heard_as.push(alias);
                    }
                }
            } else {
                idx_by_lower.insert(key, merged_entries.len());
                merged_entries.push(VocabEntry {
                    term: parsed.term,
                    heard_as: safe_aliases,
                });
            }
        }
        for term in profile_terms {
            let trimmed = term.trim();
            if is_safe_auto_pipeline_term(trimmed) {
                let key = trimmed.to_ascii_lowercase();
                if let std::collections::hash_map::Entry::Vacant(slot) = idx_by_lower.entry(key) {
                    slot.insert(merged_entries.len());
                    merged_entries.push(VocabEntry {
                        term: trimmed.to_string(),
                        heard_as: Vec::new(),
                    });
                }
            }
        }
        for term in screen_terms {
            let trimmed = term.trim();
            if is_structural_tech_identifier(trimmed) {
                let key = trimmed.to_ascii_lowercase();
                if let std::collections::hash_map::Entry::Vacant(slot) = idx_by_lower.entry(key) {
                    slot.insert(merged_entries.len());
                    merged_entries.push(VocabEntry {
                        term: trimmed.to_string(),
                        heard_as: Vec::new(),
                    });
                }
            }
        }
        for &builtin in BUILTIN_TECH_VOCABULARY {
            let key = builtin.to_ascii_lowercase();
            if let std::collections::hash_map::Entry::Vacant(slot) = idx_by_lower.entry(key) {
                slot.insert(merged_entries.len());
                merged_entries.push(VocabEntry {
                    term: builtin.to_string(),
                    heard_as: Vec::new(),
                });
            }
        }

        let merged: Vec<String> = merged_entries
            .into_iter()
            .map(|entry| {
                if entry.heard_as.is_empty() {
                    entry.term
                } else {
                    format!("{} = {}", entry.term, entry.heard_as.join(" | "))
                }
            })
            .collect();

        Self::new(remove_fillers, &merged)
    }

    pub fn new(remove_fillers: bool, raw_vocabulary: &[String]) -> Self {
        let mut entries = Vec::new();
        let mut aliases = Vec::new();
        let mut single_word_terms = Vec::new();
        let mut hyphen_near_miss_by_first: HashMap<String, Vec<CompiledHyphenNearMiss>> =
            HashMap::new();

        for raw in raw_vocabulary {
            let Some(parsed) = parse_vocabulary_entry(raw) else {
                continue;
            };
            let lower_tokens = split_match_tokens(&parsed.term);
            if lower_tokens.is_empty() {
                continue;
            }
            let lower_joined = lower_tokens.concat();

            for alias in &parsed.heard_as {
                let alias_tokens = split_match_tokens(alias);
                if !alias_tokens.is_empty() {
                    aliases.push(CompiledAlias {
                        alias_tokens,
                        term: parsed.term.clone(),
                    });
                }
            }

            if lower_tokens.len() == 1
                && parsed.term.len() >= 5
                && parsed.term.bytes().all(|b| b.is_ascii_alphabetic())
            {
                let lower = parsed.term.to_ascii_lowercase();
                if !is_common_english_word(&lower) {
                    let sound = sound_key(&lower);
                    let voiced_sound = voiced_folded_sound_key(&sound);
                    single_word_terms.push(CompiledNearMissTerm {
                        term: parsed.term.clone(),
                        lower,
                        sound,
                        voiced_sound,
                    });
                }
            } else if parsed.term.contains('-')
                && lower_tokens.len() == 2
                && lower_tokens[1].len() >= 4
                && lower_tokens[1].bytes().all(|b| b.is_ascii_alphabetic())
            {
                let second_sound = sound_key(&lower_tokens[1]);
                let second_reduced_sound = strip_final_stop_cluster(&second_sound).to_string();
                hyphen_near_miss_by_first
                    .entry(lower_tokens[0].clone())
                    .or_default()
                    .push(CompiledHyphenNearMiss {
                        term: parsed.term.clone(),
                        second_lower: lower_tokens[1].clone(),
                        second_sound,
                        second_reduced_sound,
                    });
            }

            entries.push(CompiledEntry {
                term: parsed.term,
                lower_tokens,
                lower_joined,
            });
        }

        // Longest multi-word aliases and terms first so multi-word matches win over sub-words.
        aliases.sort_by(|a, b| {
            b.alias_tokens
                .len()
                .cmp(&a.alias_tokens.len())
                .then_with(|| b.term.len().cmp(&a.term.len()))
        });
        entries.sort_by(|a, b| {
            b.lower_tokens
                .len()
                .cmp(&a.lower_tokens.len())
                .then_with(|| b.term.len().cmp(&a.term.len()))
        });

        let mut aliases_by_first: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, alias) in aliases.iter().enumerate() {
            if let Some(first) = alias.alias_tokens.first() {
                aliases_by_first.entry(first.clone()).or_default().push(idx);
            }
        }
        let mut entries_by_first: HashMap<String, Vec<usize>> = HashMap::new();
        let mut compound_by_joined: HashMap<String, usize> = HashMap::new();
        let mut exact_single_words: HashSet<String> = HashSet::new();
        for (idx, entry) in entries.iter().enumerate() {
            if let Some(first) = entry.lower_tokens.first() {
                entries_by_first.entry(first.clone()).or_default().push(idx);
            }
            if entry.lower_tokens.len() == 1 {
                exact_single_words.insert(entry.lower_tokens[0].clone());
                if entry.lower_joined.len() >= 6 {
                    compound_by_joined
                        .entry(entry.lower_joined.clone())
                        .or_insert(idx);
                }
            }
        }

        Self {
            remove_fillers,
            collapse_disfluencies: remove_fillers,
            style: DictationStyle::Standard,
            entries,
            aliases,
            single_word_terms,
            hyphen_near_miss_by_first,
            entries_by_first,
            aliases_by_first,
            compound_by_joined,
            exact_single_words,
        }
    }

    /// Explicitly enables or disables consecutive spoken disfluency collapse
    /// (`let's let's` -> `let's`, `check the check the` -> `check the`) independently of
    /// filler-word removal.
    pub fn with_disfluency_collapse(mut self, enabled: bool) -> Self {
        self.collapse_disfluencies = enabled;
        self
    }

    /// Configures the deterministic per-app tone & formatting style (`Standard`, `Casual`,
    /// `Structured`, or `CodeLiteral`).
    pub fn with_style(mut self, style: DictationStyle) -> Self {
        self.style = style;
        self
    }

    pub fn style(&self) -> DictationStyle {
        self.style
    }

    /// Applies filler removal, consecutive spoken disfluency cleanup (`let's let's` -> `let's`,
    /// `check the check the` -> `check the`), unambiguous built-in compound joins
    /// (`work tree` -> `worktree`), personal dictionary normalization, and streaming-safe
    /// style formatting in <1 ms.
    pub fn apply(&self, text: &str) -> String {
        let normalized = self.apply_core(text);
        if normalized.trim().is_empty() {
            return normalized;
        }
        apply_dictation_style(&normalized, self.style, false)
    }

    /// Final-pass variant of [`Self::apply`] that additionally applies end-of-utterance
    /// structural formatting (such as sequential spoken numbered lists and terminal
    /// punctuation in [`DictationStyle::Structured`]) in <1 ms without mid-stream churn.
    pub fn apply_final(&self, text: &str) -> String {
        let normalized = self.apply_core(text);
        if normalized.trim().is_empty() {
            return normalized;
        }
        apply_dictation_style(&normalized, self.style, true)
    }

    fn apply_core(&self, text: &str) -> String {
        if text.trim().is_empty() {
            return text.to_string();
        }
        let without_fillers = if self.remove_fillers {
            remove_filler_words(text)
        } else {
            text.to_string()
        };
        let step1 = if self.collapse_disfluencies {
            collapse_spoken_disfluencies(&without_fillers)
        } else {
            without_fillers
        };
        if step1.trim().is_empty() {
            return step1;
        }
        let step2 = normalize_builtin_compounds(&step1);
        if self.entries.is_empty() {
            return step2;
        }
        self.apply_dictionary(&step2)
    }

    fn apply_dictionary(&self, text: &str) -> String {
        let spans = scan_word_spans(text);
        if spans.is_empty() {
            return text.to_string();
        }

        let mut out = String::with_capacity(text.len() + 16);
        let mut byte_cursor = 0usize;
        let mut i = 0usize;

        while i < spans.len() {
            // 1. Explicit `heard_as` aliases (longest token sequence first)
            if let Some((consumed, replacement)) = self.match_alias_at(text, &spans, i) {
                let start = spans[i].start;
                let end = spans[i + consumed - 1].end;
                out.push_str(&text[byte_cursor..start]);
                out.push_str(replacement);
                byte_cursor = end;
                i += consumed;
                continue;
            }

            // 2. Exact case-insensitive canonical term (multi-word or single-word, including `whisper.cpp`)
            if let Some((consumed, replacement)) = self.match_exact_term_at(text, &spans, i) {
                let start = spans[i].start;
                let end = spans[i + consumed - 1].end;
                out.push_str(&text[byte_cursor..start]);
                out.push_str(replacement);
                byte_cursor = end;
                i += consumed;
                continue;
            }

            // 3. Exact 2-word compound join for single-word terms len >= 6 (e.g. "type script" -> "TypeScript")
            if !self.compound_by_joined.is_empty()
                && i + 1 < spans.len()
                && spans[i].lower.len() + spans[i + 1].lower.len() >= 6
                && is_simple_word_gap(&text[spans[i].end..spans[i + 1].start])
            {
                let mut joined =
                    String::with_capacity(spans[i].lower.len() + spans[i + 1].lower.len());
                joined.push_str(&spans[i].lower);
                joined.push_str(&spans[i + 1].lower);
                if let Some(&entry_idx) = self.compound_by_joined.get(&joined) {
                    out.push_str(&text[byte_cursor..spans[i].start]);
                    out.push_str(&self.entries[entry_idx].term);
                    byte_cursor = spans[i + 1].end;
                    i += 2;
                    continue;
                }
            }

            // 3b. Conservative phonetic near-miss for hyphenated 2-token technical terms
            //     (e.g. `"auto-necks"` -> `"auto-next"` when `"auto-next"` is in context/vocab).
            if !self.hyphen_near_miss_by_first.is_empty()
                && i + 1 < spans.len()
                && &text[spans[i].end..spans[i + 1].start] == "-"
            {
                if let Some(replacement) =
                    self.match_hyphen_near_miss(&spans[i].lower, &spans[i + 1].lower)
                {
                    out.push_str(&text[byte_cursor..spans[i].start]);
                    out.push_str(replacement);
                    byte_cursor = spans[i + 1].end;
                    i += 2;
                    continue;
                }
            }

            // 4. Conservative phonetic near-miss matching for single ASCII words >= 4 chars
            if let Some(replacement) = self.match_near_miss(&spans[i].lower) {
                out.push_str(&text[byte_cursor..spans[i].start]);
                out.push_str(replacement);
                byte_cursor = spans[i].end;
                i += 1;
                continue;
            }

            i += 1;
        }

        out.push_str(&text[byte_cursor..]);
        out
    }

    fn match_alias_at<'a>(
        &'a self,
        text: &str,
        spans: &[WordSpan],
        idx: usize,
    ) -> Option<(usize, &'a str)> {
        let indices = self.aliases_by_first.get(&spans[idx].lower)?;
        for &alias_idx in indices {
            let alias = &self.aliases[alias_idx];
            let n = alias.alias_tokens.len();
            if idx + n > spans.len() {
                continue;
            }
            let mut matched = true;
            for k in 1..n {
                if spans[idx + k].lower != alias.alias_tokens[k] {
                    matched = false;
                    break;
                }
            }
            if matched {
                for k in 0..n.saturating_sub(1) {
                    if !is_simple_word_gap(&text[spans[idx + k].end..spans[idx + k + 1].start]) {
                        matched = false;
                        break;
                    }
                }
            }
            if matched {
                return Some((n, &alias.term));
            }
        }
        None
    }

    fn match_exact_term_at<'a>(
        &'a self,
        text: &str,
        spans: &[WordSpan],
        idx: usize,
    ) -> Option<(usize, &'a str)> {
        let indices = self.entries_by_first.get(&spans[idx].lower)?;
        for &entry_idx in indices {
            let entry = &self.entries[entry_idx];
            let n = entry.lower_tokens.len();
            if idx + n > spans.len() {
                continue;
            }
            let mut matched = true;
            for k in 1..n {
                if spans[idx + k].lower != entry.lower_tokens[k] {
                    matched = false;
                    break;
                }
            }
            if matched {
                for k in 0..n.saturating_sub(1) {
                    if !is_simple_word_gap(&text[spans[idx + k].end..spans[idx + k + 1].start]) {
                        matched = false;
                        break;
                    }
                }
            }
            if matched {
                return Some((n, &entry.term));
            }
        }
        None
    }

    fn match_near_miss(&self, word_lower: &str) -> Option<&str> {
        if self.single_word_terms.is_empty()
            || word_lower.len() < 4
            || !word_lower.bytes().all(|b| b.is_ascii_alphabetic())
            || is_common_english_word(word_lower)
            || self.exact_single_words.contains(word_lower)
        {
            return None;
        }

        let word_sound = sound_key(word_lower);
        let word_voiced_sound = voiced_folded_sound_key(&word_sound);
        let mut best: Option<(&str, usize)> = None;

        for candidate in &self.single_word_terms {
            let len_diff = word_lower.len().abs_diff(candidate.lower.len());
            if len_diff > 2 {
                continue;
            }
            let sound_eq = !word_sound.is_empty() && word_sound == candidate.sound;
            let same_first = word_lower.as_bytes().first() == candidate.lower.as_bytes().first();
            // Long distinctive non-common terms (>=7 letters): also match voiced/unvoiced stop
            // assimilation in fast speech (t<->d, p<->b, k<->g, e.g. "ChadGBT" -> "ChatGPT").
            let voiced_stop_eq = candidate.lower.len() >= 7
                && word_lower.len() >= 7
                && same_first
                && !word_voiced_sound.is_empty()
                && word_voiced_sound == candidate.voiced_sound;
            let can_be_strict_typo =
                candidate.lower.len() >= 7 && len_diff <= 1 && same_first;
            if !sound_eq && !voiced_stop_eq && !can_be_strict_typo {
                continue;
            }
            let dist = levenshtein_ascii(word_lower, &candidate.lower);
            // Require tighter edit distance on short (5-letter) terms so sound_key vowel collapse
            // cannot rewrite unrelated 5-letter words at 40% edit distance (e.g. "makes" -> "macOS").
            let max_phonetic_dist = if candidate.lower.len() >= 8 {
                3
            } else if candidate.lower.len() >= 6 {
                2
            } else {
                1
            };
            let phonetic_match = sound_eq && dist <= max_phonetic_dist;
            let voiced_match = voiced_stop_eq && dist <= 2;
            let strict_typo_match = can_be_strict_typo && dist == 1;

            if phonetic_match || voiced_match || strict_typo_match {
                match best {
                    None => best = Some((&candidate.term, dist)),
                    Some((_, prev_dist)) if dist < prev_dist => {
                        best = Some((&candidate.term, dist));
                    }
                    _ => {}
                }
            }
        }

        best.map(|(term, _)| term)
    }

    fn match_hyphen_near_miss(&self, first_lower: &str, second_lower: &str) -> Option<&str> {
        if second_lower.len() < 4
            || !second_lower.bytes().all(|b| b.is_ascii_alphabetic())
            || is_common_english_word(second_lower)
        {
            return None;
        }
        let candidates = self.hyphen_near_miss_by_first.get(first_lower)?;
        let word_sound = sound_key(second_lower);
        let word_reduced = strip_final_stop_cluster(&word_sound);
        let mut best: Option<(&str, usize)> = None;

        for candidate in candidates {
            if second_lower == candidate.second_lower
                || second_lower.as_bytes().first() != candidate.second_lower.as_bytes().first()
                || second_lower.len().abs_diff(candidate.second_lower.len()) > 1
            {
                continue;
            }
            let exact_sound = !word_sound.is_empty() && word_sound == candidate.second_sound;
            let reduced_sound =
                !word_reduced.is_empty() && word_reduced == candidate.second_reduced_sound;
            if !exact_sound && !reduced_sound {
                continue;
            }
            let dist = levenshtein_ascii(second_lower, &candidate.second_lower);
            let matched = (exact_sound && dist <= 2) || (reduced_sound && dist <= 3);
            if matched {
                match best {
                    None => best = Some((&candidate.term, dist)),
                    Some((_, prev_dist)) if dist < prev_dist => {
                        best = Some((&candidate.term, dist));
                    }
                    _ => {}
                }
            }
        }
        best.map(|(term, _)| term)
    }
}

/// Drops standalone non-lexical filler sounds (`um`, `uh`, `er`, `erm`, `ah`, `hmm`, etc.)
/// while preserving sentence capitalization, trailing periods/question marks, and ALL-CAPS acronyms.
pub fn remove_filler_words(text: &str) -> String {
    if text.trim().is_empty() {
        return text.to_string();
    }

    let spans = scan_word_spans(text);
    if spans.is_empty() {
        return text.to_string();
    }

    let caseless = !text.chars().any(|c| c.is_lowercase());
    let mut has_any_filler = false;
    let mut is_filler_span = vec![false; spans.len()];

    for (idx, span) in spans.iter().enumerate() {
        let raw = &text[span.start..span.end];
        if is_filler_token(&span.lower) {
            // Preserve ALL-CAPS acronyms like "ER" or "UM" (including standalone `"ER"` or all-caps
            // sentences like `"GO TO THE ER NOW."`, where 2-letter acronyms stay intact).
            let is_all_caps = raw.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
            if is_all_caps && raw.len() >= 2 && (!caseless || raw.len() == 2) {
                continue;
            }
            // Don't strip if glued to a hyphenated compound (e.g. "um-hmm" or "er-diagram").
            let prev_char = text[..span.start].chars().next_back();
            let next_char = text[span.end..].chars().next();
            if matches!(prev_char, Some('-' | '_' | '/' | '.'))
                || matches!(next_char, Some('-' | '_' | '/'))
            {
                continue;
            }
            is_filler_span[idx] = true;
            has_any_filler = true;
        }
    }

    if !has_any_filler {
        return text.to_string();
    }

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    let mut capitalize_next = false;

    for (idx, span) in spans.iter().enumerate() {
        if !is_filler_span[idx] {
            continue;
        }

        // Append everything before this filler span.
        let before_chunk = &text[cursor..span.start];
        append_with_optional_cap(&mut out, before_chunk, &mut capitalize_next);

        // Determine if we are at the start of the whole string or right after sentence-ending punctuation.
        let trimmed_before = out.trim_end();
        let at_sentence_start = trimmed_before.is_empty()
            || matches!(trimmed_before.chars().last(), Some('.' | '?' | '!' | '\n'));

        // Inspect punctuation immediately following the filler (e.g. ", " or "... " or ".").
        let rest = &text[span.end..];
        let (after_len, trailing_ends_sentence) =
            consume_filler_trailing_punct(rest, at_sentence_start);
        let trailing = &rest[..after_len];

        // Clean up leading pause punctuation right before the filler (e.g. "we should, um, check" -> "we should check",
        // "we should, um." -> "we should.").
        if !at_sentence_start {
            let trimmed_len = out.trim_end().len();
            if trimmed_len > 0 && out[..trimmed_len].ends_with(',') {
                out.truncate(trimmed_len - 1);
            }
        }

        // Preserve sentence-ending punctuation when mid-sentence ("we should, um." -> "we should.").
        if !at_sentence_start && trailing_ends_sentence {
            let trimmed_len = out.trim_end().len();
            out.truncate(trimmed_len);
            if let Some(end_ch) = trailing.chars().find(|c| matches!(c, '.' | '?' | '!')) {
                out.push(end_ch);
            }
            capitalize_next = true;
        } else if at_sentence_start {
            capitalize_next = true;
        }

        // Advance cursor past the filler + its consumed trailing punctuation + horizontal spaces.
        let mut next_cursor = span.end + after_len;
        while next_cursor < text.len() {
            let ch = text[next_cursor..].chars().next().unwrap();
            if ch == ' ' || ch == '\t' {
                next_cursor += ch.len_utf8();
            } else {
                break;
            }
        }

        // Ensure a single space remains when joining two words across a mid-sentence removed filler,
        // without injecting a spurious space right after an opening bracket/quote (`(um, check)` -> `(check)`).
        if next_cursor < text.len() {
            let next_ch = text[next_cursor..].chars().next().unwrap();
            if !out.is_empty()
                && !out.ends_with(|c: char| {
                    c.is_whitespace() || matches!(c, '(' | '[' | '{' | '"' | '\u{201c}')
                })
                && !matches!(next_ch, '.' | ',' | '?' | '!' | ';' | ':' | ')' | ']')
            {
                out.push(' ');
            }
        }

        cursor = next_cursor;
    }

    if cursor < text.len() {
        append_with_optional_cap(&mut out, &text[cursor..], &mut capitalize_next);
    }

    normalize_cleaned_spacing(&out)
}

fn append_with_optional_cap(out: &mut String, chunk: &str, capitalize_next: &mut bool) {
    if !*capitalize_next {
        out.push_str(chunk);
        return;
    }
    // Find the first alphabetic character in `chunk`; capitalize it if it's lowercase.
    for (byte_idx, ch) in chunk.char_indices() {
        if ch.is_alphabetic() {
            out.push_str(&chunk[..byte_idx]);
            if ch.is_lowercase() {
                for upper in ch.to_uppercase() {
                    out.push(upper);
                }
            } else {
                out.push(ch);
            }
            out.push_str(&chunk[byte_idx + ch.len_utf8()..]);
            *capitalize_next = false;
            return;
        }
    }
    out.push_str(chunk);
}

fn consume_filler_trailing_punct(rest: &str, at_sentence_start: bool) -> (usize, bool) {
    let mut bytes = 0usize;
    let mut saw_sentence_end = false;
    for ch in rest.chars() {
        if ch == ',' || ch == ';' || ch == '—' || ch == '–' {
            if saw_sentence_end {
                break;
            }
            bytes += ch.len_utf8();
        } else if ch == '.' || ch == '?' || ch == '!' {
            saw_sentence_end = true;
            bytes += ch.len_utf8();
            // Consume ellipsis "..." if present, otherwise stop after single terminal punctuation.
            if ch != '.' {
                break;
            }
        } else {
            break;
        }
    }
    // If mid-sentence and followed by "..." (hesitation pause like "we should um... check"),
    // treat ellipsis as pause punctuation rather than sentence termination.
    if !at_sentence_start && rest[..bytes].contains("..") {
        return (bytes, false);
    }
    (bytes, saw_sentence_end)
}

fn normalize_cleaned_spacing(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    let trimmed = s.trim();
    let mut chars = trimmed.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == ' ' || ch == '\t' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            let next_ch = chars.peek().copied();
            // Do NOT collapse the space before dotfiles (`.env`), relative paths (`./foo`),
            // ellipses (`...`), or `:port` tokens (`:8080`). Only remove stray spaces before
            // standalone punctuation (followed by whitespace, closing punct, or end-of-string).
            let should_pull_left = match ch {
                ',' | '?' | '!' | ';' => true,
                '.' | ':' => match next_ch {
                    None => true,
                    Some(nc) => nc.is_whitespace() || matches!(nc, ')' | ']' | '"' | '\u{201d}'),
                },
                _ => false,
            };
            if prev_space && should_pull_left && out.ends_with(' ') {
                out.pop();
            }
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

fn is_filler_token(lower: &str) -> bool {
    matches!(
        lower,
        "um" | "umm" | "ummm" | "uh" | "uhh" | "uhhh" | "er" | "erm" | "ah" | "ahh" | "hmm" | "hm"
    )
}

fn is_pure_horizontal_space(gap: &str) -> bool {
    !gap.is_empty() && gap.bytes().all(|b| b == b' ' || b == b'\t')
}

fn normalize_disfluency_token(lower: &str) -> String {
    if lower.contains('’') {
        lower.replace('’', "'")
    } else {
        lower.to_string()
    }
}

fn is_spoken_number_word(lower: &str) -> bool {
    matches!(
        lower,
        "zero"
            | "oh"
            | "one"
            | "two"
            | "three"
            | "four"
            | "five"
            | "six"
            | "seven"
            | "eight"
            | "nine"
            | "ten"
            | "eleven"
            | "twelve"
            | "thirteen"
            | "fourteen"
            | "fifteen"
            | "sixteen"
            | "seventeen"
            | "eighteen"
            | "nineteen"
            | "twenty"
            | "thirty"
            | "forty"
            | "fifty"
            | "sixty"
            | "seventy"
            | "eighty"
            | "ninety"
            | "hundred"
            | "thousand"
            | "million"
            | "billion"
    )
}

/// Grammatically valid English adjacent doubles, emphatic reduplications, and expressive
/// interjections that must NEVER be collapsed by single-word stutter cleanup.
fn is_preserved_single_word_double(lower: &str) -> bool {
    matches!(
        lower,
        // Grammatically valid English adjacent doubles ("that that", "had had", "is is",
        // "log in in Chrome", "turn it on on Monday") and common clause-boundary pronouns
        // when STT omits a period ("let's add this this sounds good", "send it it works").
        "that"
            | "this"
            | "it"
            | "had"
            | "is"
            | "was"
            | "do"
            | "does"
            | "did"
            | "can"
            | "will"
            | "in"
            | "on"
            | "out"
            | "up"
            | "off"
            // Emphatic degree & evaluative reduplication ("very very", "really really",
            // "tiny tiny", "good good", "great great").
            | "very"
            | "really"
            | "so"
            | "too"
            | "much"
            | "many"
            | "far"
            | "long"
            | "way"
            | "more"
            | "super"
            | "tiny"
            | "big"
            | "small"
            | "little"
            | "huge"
            | "good"
            | "great"
            | "nice"
            | "cool"
            | "fine"
            | "right"
            // Expressive interjections, imperatives, and mic-check words.
            | "no"
            | "yes"
            | "yeah"
            | "yep"
            | "nah"
            | "ha"
            | "haha"
            | "bye"
            | "go"
            | "wait"
            | "stop"
            | "hey"
            | "whoa"
            | "well"
            | "okay"
            | "ok"
            | "sure"
            | "please"
            | "knock"
            | "blah"
            | "yada"
            | "tsk"
            | "tut"
            | "boo"
            | "ta"
            | "choo"
            | "ding"
            | "beep"
            | "bang"
            | "boom"
            | "oop"
            | "oops"
            | "hello"
            | "hi"
            | "test"
    )
}

fn is_eligible_disfluency_token(raw: &str, norm_lower: &str) -> bool {
    if raw.is_empty() || norm_lower.is_empty() {
        return false;
    }
    // Preserve single-quoted tokens (`'foo'`).
    if raw.starts_with(['\'', '’']) || raw.ends_with(['\'', '’']) {
        return false;
    }
    // Preserve numbers, version tags, and spoken number words (`5 5`, `v2 v2`, `one two one two`).
    if raw.chars().any(|c| c.is_ascii_digit()) || is_spoken_number_word(norm_lower) {
        return false;
    }
    // Preserve ALL-CAPS acronyms/codes (`OK OK`, `AI AI`, `AB CD AB CD`).
    if raw.chars().count() >= 2 && raw.chars().all(|c| !c.is_alphabetic() || c.is_uppercase()) {
        return false;
    }
    // Preserve spelled-out single letters (`b b`, `x x`) while allowing article/pronoun (`a a`, `I I`).
    if raw.chars().count() == 1 && !matches!(norm_lower, "a" | "i") {
        return false;
    }
    true
}

fn has_glued_compound_boundary(text: &str, start: usize, end: usize) -> bool {
    let prev_char = text[..start].chars().next_back();
    let next_char = text[end..].chars().next();
    matches!(prev_char, Some('-' | '_' | '/' | '.')) || matches!(next_char, Some('-' | '_' | '/'))
}

fn collapse_spoken_disfluencies_once(text: &str) -> Option<String> {
    let spans = scan_word_spans(text);
    if spans.len() < 2 {
        return None;
    }
    let norm: Vec<String> = spans
        .iter()
        .map(|s| normalize_disfluency_token(&s.lower))
        .collect();
    let n = spans.len();

    // Try longest short-phrase restarts first (3-word, 2-word), then single-word stutters (1-word).
    for gram in [3usize, 2, 1] {
        if n < gram * 2 {
            continue;
        }
        let mut skips: Vec<(usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i + gram * 2 <= n {
            // Check exact normalized match between copy 1 (`i..i+gram`) and copy 2 (`i+gram..i+2*gram`).
            let mut same = true;
            for k in 0..gram {
                if norm[i + k] != norm[i + gram + k] {
                    same = false;
                    break;
                }
            }
            if !same {
                i += 1;
                continue;
            }

            // Require pure horizontal whitespace between every adjacent token inside and between both copies
            // so we never cross commas, sentence boundaries, quotes, hyphens, or newlines.
            let mut pure_spaces = true;
            for k in 0..(gram * 2 - 1) {
                if !is_pure_horizontal_space(&text[spans[i + k].end..spans[i + k + 1].start]) {
                    pure_spaces = false;
                    break;
                }
            }
            if !pure_spaces {
                i += 1;
                continue;
            }

            // Never touch tokens glued to hyphenated/slashed/dotted compounds (`auto-submit submit`, `.env .env`).
            let lhs_start = spans[i].start;
            let lhs_end = spans[i + gram - 1].end;
            let rhs_end = spans[i + gram * 2 - 1].end;
            if has_glued_compound_boundary(text, lhs_start, rhs_end) {
                i += 1;
                continue;
            }

            // Every token in the repeated span must be eligible (no digits, number words, acronyms, etc.).
            let all_eligible = (0..gram).all(|k| {
                let raw1 = &text[spans[i + k].start..spans[i + k].end];
                let raw2 = &text[spans[i + gram + k].start..spans[i + gram + k].end];
                is_eligible_disfluency_token(raw1, &norm[i + k])
                    && is_eligible_disfluency_token(raw2, &norm[i + gram + k])
            });
            if !all_eligible {
                i += 1;
                continue;
            }

            if gram == 1 {
                if is_preserved_single_word_double(&norm[i]) {
                    i += 1;
                    continue;
                }
            } else {
                // Multi-word phrase must contain at least 2 distinct words so `foo foo foo foo`
                // cannot bypass the single-word 3+ repetition guard.
                if (1..gram).all(|k| norm[i + k] == norm[i]) {
                    i += 1;
                    continue;
                }
            }

            // Exact 2x run guard: preserve deliberate 3+ consecutive repetitions (`foo foo foo`).
            let preceded_by_copy = i >= gram
                && (0..gram).all(|k| norm[i - gram + k] == norm[i + k])
                && (0..gram).all(|k| {
                    is_pure_horizontal_space(&text[spans[i - gram + k].end..spans[i - gram + k + 1].start])
                });
            let followed_by_copy = i + gram * 3 <= n
                && (0..gram).all(|k| norm[i + gram * 2 + k] == norm[i + k])
                && (0..gram).all(|k| {
                    is_pure_horizontal_space(
                        &text[spans[i + gram * 2 - 1 + k].end..spans[i + gram * 2 + k].start],
                    )
                });
            if preceded_by_copy || followed_by_copy {
                i += 1;
                continue;
            }

            // Keep copy 1's exact text/casing (preserving sentence-initial capitalization like
            // "Or or" -> "Or" and "What do you what do you" -> "What do you") and drop the gap + copy 2
            // (preserving any trailing punctuation attached after `rhs_end`).
            skips.push((lhs_end, rhs_end));
            i += gram * 2;
        }

        if !skips.is_empty() {
            let mut out = String::with_capacity(text.len());
            let mut cursor = 0usize;
            for (skip_start, skip_end) in skips {
                out.push_str(&text[cursor..skip_start]);
                cursor = skip_end;
            }
            out.push_str(&text[cursor..]);
            return Some(out);
        }
    }

    None
}

/// Collapses verbatim consecutive spoken stutters and short-phrase restarts (`"let's let's"` ->
/// `"let's"`, `"scope scope"` -> `"scope"`, `"check the check the"` -> `"check the"`,
/// `"What do you what do you think?"` -> `"What do you think?"`) that acoustic-faithful STT
/// transducers (such as Parakeet TDT) emit verbatim and that can remain after filler removal
/// (`"let's, um, let's"` -> `"let's"`).
///
/// Strictly preserves grammatically valid English doubles (`"that that"`, `"had had"`, `"is is"`,
/// `"log in in Chrome"`), emphatic reduplications (`"very very"`, `"really really"`, `"tiny tiny"`),
/// interjections (`"no no"`, `"yes yes"`, `"wait wait"`), numbers/digits/acronyms, punctuated
/// boundaries (`"No, no"`, `"Done. Done"`), hyphenated compounds, and deliberate 3+ repetitions.
pub fn collapse_spoken_disfluencies(text: &str) -> String {
    if text.trim().is_empty() {
        return text.to_string();
    }
    let mut current = text.to_string();
    // Bounded multi-pass (at most 4 iterations) handles nested restarts like
    // `"I don't know I don't I don't know"` -> `"I don't know I don't know"` -> `"I don't know"`
    // and sentences with both a phrase restart and a separate single-word stutter.
    for _ in 0..4 {
        let Some(next) = collapse_spoken_disfluencies_once(&current) else {
            break;
        };
        if next == current {
            break;
        }
        current = next;
    }
    current
}

#[derive(Debug, Clone)]
struct WordSpan {
    start: usize,
    end: usize,
    lower: String,
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '\'' || ch == '’'
}

/// Scans word tokens (allowing internal dots/plus like `whisper.cpp` or `c++` when glued).
fn scan_word_spans(text: &str) -> Vec<WordSpan> {
    let mut spans = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut i = 0usize;

    while i < chars.len() {
        if !is_word_char(chars[i].1) {
            i += 1;
            continue;
        }
        let start = chars[i].0;
        let mut end = start + chars[i].1.len_utf8();
        i += 1;
        while i < chars.len() {
            let (b, ch) = chars[i];
            if is_word_char(ch) {
                end = b + ch.len_utf8();
                i += 1;
            } else if ch == '.' && i + 1 < chars.len() && chars[i + 1].1.is_alphanumeric() {
                // Keep dotted technical identifiers together (`whisper.cpp`, `node.js`).
                end = b + ch.len_utf8();
                i += 1;
            } else if ch == '+' && i + 1 < chars.len() && chars[i + 1].1 == '+' {
                // Keep `C++` together.
                end = chars[i + 1].0 + '+'.len_utf8();
                i += 2;
            } else {
                break;
            }
        }
        let raw = &text[start..end];
        spans.push(WordSpan {
            start,
            end,
            lower: raw.to_lowercase(),
        });
    }

    spans
}

fn split_match_tokens(s: &str) -> Vec<String> {
    scan_word_spans(s).into_iter().map(|w| w.lower).collect()
}

fn is_simple_word_gap(gap: &str) -> bool {
    !gap.is_empty() && gap.chars().all(|c| c.is_whitespace() || c == '-')
}

/// Rough English phonetic sound key (inspired by Orca's `dictation-near-miss.ts`):
/// normalizes common equivalent consonant spellings (`ph->f`, `c(e/i/y)->s`, `c/q->k`, `x->ks`,
/// `z->s`, non-rhotic trailing `r`), collapses ASCII vowels to `a`, and deduplicates repeated chars.
/// Unicode-safe on arbitrary UTF-8 input.
pub fn sound_key(input: &str) -> String {
    let lowered = input.to_lowercase();
    let chars: Vec<char> = lowered.chars().collect();
    let mut step1: Vec<char> = Vec::with_capacity(chars.len());
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch == 'p' && i + 1 < chars.len() && chars[i + 1] == 'h' {
            step1.push('f');
            i += 2;
        } else if ch == 'c' {
            if i + 1 < chars.len() && matches!(chars[i + 1], 'e' | 'i' | 'y') {
                step1.push('s');
            } else {
                step1.push('k');
            }
            i += 1;
        } else if ch == 'q' {
            step1.push('k');
            i += 1;
        } else if ch == 'x' {
            step1.push('k');
            step1.push('s');
            i += 1;
        } else if ch == 'z' {
            step1.push('s');
            i += 1;
        } else {
            step1.push(ch);
            i += 1;
        }
    }

    // Drop non-rhotic `r` after ASCII vowel when not followed by another ASCII vowel,
    // collapse ASCII vowel runs to 'a', and deduplicate consecutive characters in one pass.
    let mut out = String::with_capacity(lowered.len());
    let mut prev: Option<char> = None;
    for idx in 0..step1.len() {
        let cur = step1[idx];
        if cur == 'r'
            && idx > 0
            && is_ascii_vowel_char(step1[idx - 1])
            && (idx + 1 >= step1.len() || !is_ascii_vowel_char(step1[idx + 1]))
        {
            continue;
        }
        let mapped = if is_ascii_vowel_char(cur) { 'a' } else { cur };
        if prev != Some(mapped) {
            out.push(mapped);
            prev = Some(mapped);
        }
    }
    out
}

/// Folds English voiced/unvoiced stop consonant pairs (`d->t`, `b->p`, `g->k`) on top of
/// [`sound_key`] so fast-speech stop assimilation on long technical proper nouns (e.g.
/// `"ChadGBT"` -> `"ChatGPT"`) matches cleanly without hardcoded per-word aliases.
fn voiced_folded_sound_key(sound: &str) -> String {
    let mut out = String::with_capacity(sound.len());
    let mut prev: Option<char> = None;
    for ch in sound.chars() {
        let mapped = match ch {
            'd' => 't',
            'b' => 'p',
            'g' => 'k',
            other => other,
        };
        if prev != Some(mapped) {
            out.push(mapped);
            prev = Some(mapped);
        }
    }
    out
}

fn is_ascii_vowel_char(ch: char) -> bool {
    matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

fn levenshtein_ascii(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab == bb {
        return 0;
    }
    if bb.len() < 64 {
        let mut prev = [0usize; 64];
        let mut curr = [0usize; 64];
        for (j, slot) in prev.iter_mut().enumerate().take(bb.len() + 1) {
            *slot = j;
        }
        for (i, &ca) in ab.iter().enumerate() {
            curr[0] = i + 1;
            for (j, &cb) in bb.iter().enumerate() {
                let cost = usize::from(ca != cb);
                curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        return prev[bb.len()];
    }
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0usize; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}

/// Result of matching a configurable trailing spoken send keyword (e.g. `"send it"`, `"over"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrailingKeywordMatch {
    /// Prompt text before the matched keyword, with trailing whitespace and connector punctuation
    /// (`","`, `";"`, `":"`, `"-"`, `"..."`) stripped while preserving terminal `?` / `!` / `.`.
    /// May be empty if the inspected window only contained the keyword itself.
    pub stripped_prompt: String,
    /// The canonical keyword phrase from `keyword_spec` that matched.
    pub matched_keyword: String,
}

/// Returns the first configured spoken send keyword from a comma/pipe-separated spec, if any.
pub fn primary_send_keyword(keyword_spec: &str) -> Option<String> {
    parse_send_keywords(keyword_spec)
        .into_iter()
        .next()
        .map(|(phrase, _)| phrase)
}

/// Formats up to `max_options` distinct configured spoken send keywords for UI hints
/// (e.g. `"\"submit\" or \"send\""` for `"submit, send, send it"` with `max_options = 2`).
pub fn format_send_keyword_options(keyword_spec: &str, max_options: usize) -> Option<String> {
    if max_options == 0 {
        return None;
    }
    let mut seen: Vec<String> = Vec::new();
    let mut phrases: Vec<String> = Vec::new();
    for (phrase, _) in parse_send_keywords(keyword_spec) {
        let lower = phrase.to_ascii_lowercase();
        if seen.contains(&lower) {
            continue;
        }
        seen.push(lower);
        phrases.push(phrase);
        if phrases.len() >= max_options {
            break;
        }
    }
    match phrases.as_slice() {
        [] => None,
        [only] => Some(format!("\"{only}\"")),
        [first, second] => Some(format!("\"{first}\" or \"{second}\"")),
        many => {
            let quoted: Vec<String> = many.iter().map(|p| format!("\"{p}\"")).collect();
            let last = quoted.last().cloned().unwrap_or_default();
            Some(format!("{}, or {last}", quoted[..quoted.len() - 1].join(", ")))
        }
    }
}

fn parse_send_keywords(keyword_spec: &str) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    for raw in keyword_spec.split([',', ';', '|', '\n']) {
        let phrase = raw.trim();
        if phrase.is_empty() {
            continue;
        }
        let tokens = split_match_tokens(phrase);
        if tokens.is_empty() {
            continue;
        }
        out.push((phrase.to_string(), tokens));
    }
    out
}

/// Matches a configurable trailing spoken send keyword at the end of `text` (case-insensitive,
/// punctuation-tolerant, word-boundary safe).
///
/// Supports multiple comma/pipe-separated aliases in `keyword_spec` (e.g. `"send it, over"`).
/// Longest multi-word alias wins when aliases overlap.
pub fn match_trailing_send_keyword(
    text: &str,
    keyword_spec: &str,
) -> Option<TrailingKeywordMatch> {
    let mut candidates = parse_send_keywords(keyword_spec);
    if candidates.is_empty() {
        return None;
    }
    let spans = scan_word_spans(text);
    if spans.is_empty() {
        return None;
    }

    // Longest multi-word alias first so e.g. `"go ahead"` matches before `"go"`.
    candidates.sort_by_key(|a| std::cmp::Reverse(a.1.len()));

    for (phrase, kw_tokens) in candidates {
        let k = kw_tokens.len();
        if spans.len() < k {
            continue;
        }
        let start_idx = spans.len() - k;
        let tokens_match = spans[start_idx..]
            .iter()
            .zip(kw_tokens.iter())
            .all(|(span, tok)| span.lower == *tok);
        if !tokens_match {
            continue;
        }
        // Reject sentence-boundary gaps inside a multi-word keyword (e.g. "Did you send? It...")
        let internal_gaps_ok = (start_idx..spans.len().saturating_sub(1))
            .all(|idx| is_simple_word_gap(&text[spans[idx].end..spans[idx + 1].start]));
        if !internal_gaps_ok {
            continue;
        }

        // Grammar guard for both single-word ("submit", "send") and multi-word ("send it") keywords:
        // Never fire when the keyword is part of a hyphenated compound ("auto-submit"),
        // preceded without a pause/comma by a grammatical connector ("to send it", "don't send it",
        // "we send it", "on submit", "and submit"), or acting as the verb of a question
        // ("Did the form submit?", "Did you send it?").
        if start_idx > 0 {
            let prev_span = &spans[start_idx - 1];
            let gap = &text[prev_span.end..spans[start_idx].start];
            if is_grammatically_attached_keyword(text, &spans, start_idx, spans.len() - 1, gap) {
                continue;
            }
        }

        let prefix = clean_prompt_before_keyword(&text[..spans[start_idx].start]);
        return Some(TrailingKeywordMatch {
            stripped_prompt: prefix,
            matched_keyword: phrase,
        });
    }

    None
}

fn is_grammatically_attached_keyword(
    text: &str,
    spans: &[WordSpan],
    kw_start_idx: usize,
    kw_end_idx: usize,
    gap: &str,
) -> bool {
    // Hyphenated compound word like "auto-submit" or "pre-submit" is never a standalone command.
    if gap.contains('-') && !gap.chars().any(char::is_whitespace) {
        return true;
    }

    // Quoted mention like `say "submit"` or `“submit”` is referencing the word, not invoking it.
    if gap.contains('"') || gap.contains('\u{201c}') {
        return true;
    }

    // Explicit clause/sentence punctuation before the keyword (", ", ". ", "? ", "! ", "; ", "\n")
    // indicates a deliberate command boundary (e.g. "Yes, submit." or "What is this? Submit.").
    let has_boundary_punct = gap.chars().any(|c| {
        matches!(
            c,
            ',' | '.' | '?' | '!' | ';' | ':' | '…' | '\n' | '\r' | '—' | '–'
        )
    });
    if has_boundary_punct {
        return false;
    }

    let prev = spans[kw_start_idx - 1].lower.as_str();
    const GRAMMAR_CONNECTORS: &[&str] = &[
        // Infinitive & prepositions
        "to", "on", "for", "of", "in", "at", "by", "with", "without", "before", "after", "upon",
        "about", "from", "into",
        // Articles, determiners & possessives (omit "this"/"that" because prompts routinely end
        // with demonstrative pronouns like "explain this submit" or "support that send")
        "a", "an", "the", "my", "your", "our", "their", "its", "each", "every",
        "any", "no",
        // UI action verbs ("click send", "hit submit", "press send")
        "click", "clicks", "hit", "hits", "press", "presses", "tap", "taps",
        // Speech, quoting & typing verbs / meta-mention nouns ("say submit", "saying send", "word submit")
        "say", "says", "said", "saying", "speak", "speaks", "spoke", "spoken", "speaking",
        "called", "type", "types", "typed", "typing", "word", "keyword", "keywords", "phrase",
        // Modals, auxiliaries, negators & prefixes
        "can", "cannot", "can't", "cant", "could", "couldn't", "will", "won't", "wont", "would",
        "wouldn't", "should", "shouldn't", "must", "may", "might", "do", "don't", "dont", "does",
        "doesn't", "did", "didn't", "not", "never", "always", "also", "just", "still", "only",
        "even", "auto", "re", "pre",
        // Subject pronouns (verb usage: "when we submit", "before you submit")
        "i", "we", "you", "they", "he", "she",
        // Conjunctions continuing a verb phrase ("fix the PR and submit")
        "and", "or", "but", "then", "if", "when", "while", "until", "unless", "as",
    ];
    if GRAMMAR_CONNECTORS.contains(&prev) {
        return true;
    }

    // Question verb guard: "Did the form submit?", "Did you send it?", "Does Orca submit?"
    // When `?` is attached directly to the keyword with no prior pause/comma and the current
    // clause starts with a question/auxiliary word, the keyword is the sentence's verb.
    let trailing = &text[spans[kw_end_idx].end..];
    if trailing.trim_start().starts_with('?') {
        let mut clause_start = 0usize;
        for idx in (0..kw_start_idx).rev() {
            let g = &text[spans[idx].end..spans[idx + 1].start];
            if g.chars().any(|c| matches!(c, '.' | '?' | '!' | '\n' | '\r')) {
                clause_start = idx + 1;
                break;
            }
        }
        const QUESTION_AUX_STARTERS: &[&str] = &[
            "did", "does", "do", "didn't", "doesn't", "don't", "is", "are", "was", "were", "will",
            "won't", "would", "can", "could", "should", "why", "how", "when", "if", "whether",
        ];
        if QUESTION_AUX_STARTERS.contains(&spans[clause_start].lower.as_str()) {
            return true;
        }
    }

    false
}

fn clean_prompt_before_keyword(raw_prefix: &str) -> String {
    let mut s = raw_prefix.trim_end();
    loop {
        if let Some(without_ellipsis) = s.strip_suffix("...") {
            s = without_ellipsis.trim_end();
            continue;
        }
        if let Some(without_unicode_ellipsis) = s.strip_suffix('…') {
            s = without_unicode_ellipsis.trim_end();
            continue;
        }
        let trimmed = s.trim_end_matches([',', ';', ':', '-', '—', '–']);
        if trimmed.len() != s.len() {
            s = trimmed.trim_end();
            continue;
        }
        break;
    }
    s.trim().to_string()
}

/// Joins a tiny set of unambiguous developer compound terms that Whisper routinely splits into
/// two words even when heard accurately (e.g. `"work tree"` -> `"worktree"`). Preserves initial
/// capitalization (`"Work tree"` -> `"Worktree"`).
const BUILTIN_TWO_WORD_COMPOUNDS: &[(&str, &str, &str)] = &[
    ("work", "tree", "worktree"),
    ("work", "trees", "worktrees"),
];

fn normalize_builtin_compounds(text: &str) -> String {
    // Fast-path ASCII check so ordinary sentences allocate zero extra buffers.
    let lower_bytes = text.as_bytes();
    let has_work = lower_bytes.windows(4).any(|w| w.eq_ignore_ascii_case(b"work"));
    if !has_work {
        return text.to_string();
    }
    let spans = scan_word_spans(text);
    if spans.len() < 2 {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut byte_cursor = 0usize;
    let mut i = 0usize;
    let mut changed = false;
    while i < spans.len() {
        if i + 1 < spans.len() && is_simple_word_gap(&text[spans[i].end..spans[i + 1].start]) {
            if let Some(&(_, _, joined)) = BUILTIN_TWO_WORD_COMPOUNDS
                .iter()
                .find(|&&(a, b, _)| spans[i].lower == a && spans[i + 1].lower == b)
            {
                out.push_str(&text[byte_cursor..spans[i].start]);
                let first_upper = text[spans[i].start..spans[i].end]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_uppercase());
                if first_upper {
                    let mut chars = joined.chars();
                    if let Some(first) = chars.next() {
                        out.push(first.to_ascii_uppercase());
                        out.push_str(chars.as_str());
                    }
                } else {
                    out.push_str(joined);
                }
                byte_cursor = spans[i + 1].end;
                i += 2;
                changed = true;
                continue;
            }
        }
        i += 1;
    }
    if !changed {
        return text.to_string();
    }
    out.push_str(&text[byte_cursor..]);
    out
}

fn in_common_words_table(candidate: &str) -> bool {
    COMMON_ENGLISH_WORDS.binary_search(&candidate).is_ok()
}

fn is_ascii_consonant(b: u8) -> bool {
    b.is_ascii_lowercase() && !matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

fn matches_common_stem_with_e_or_double(stem: &str) -> bool {
    if stem.len() >= 4 && in_common_words_table(stem) {
        return true;
    }
    if stem.len() >= 3 {
        let mut with_e = String::with_capacity(stem.len() + 1);
        with_e.push_str(stem);
        with_e.push('e');
        if in_common_words_table(&with_e) {
            return true;
        }
    }
    let bytes = stem.as_bytes();
    bytes.len() >= 5
        && bytes[bytes.len() - 1] == bytes[bytes.len() - 2]
        && is_ascii_consonant(bytes[bytes.len() - 1])
        && in_common_words_table(&stem[..stem.len() - 1])
}

/// Curated set of common English words (plus their regular English morphological inflections)
/// that phonetic near-miss matching must NEVER rewrite, and that passive vocabulary extraction
/// must not treat as rare jargon.
/// Explicit `heard_as` aliases still override if the user intentionally asks for them.
pub fn is_common_english_word(word: &str) -> bool {
    if in_common_words_table(word) {
        return true;
    }
    if word.len() < 5 || !word.bytes().all(|b| b.is_ascii_lowercase()) {
        return false;
    }

    // Regular plurals & 3rd-person singular verbs (`makes`, `macros`, `codes`, `matches`, `retries`)
    if let Some(stem) = word.strip_suffix("ies") {
        if stem.len() >= 3 {
            let mut with_y = String::with_capacity(stem.len() + 1);
            with_y.push_str(stem);
            with_y.push('y');
            if in_common_words_table(&with_y) {
                return true;
            }
        }
    }
    if let Some(stem) = word.strip_suffix("es") {
        if stem.len() >= 4 && in_common_words_table(stem) {
            return true;
        }
    }
    if !word.ends_with("ss") {
        if let Some(stem) = word.strip_suffix('s') {
            if stem.len() >= 4 && in_common_words_table(stem) {
                return true;
            }
        }
    }

    // Regular past tense & past participles (`checked`, `scoped`, `shipped`, `retried`)
    if let Some(stem) = word.strip_suffix("ied") {
        if stem.len() >= 3 {
            let mut with_y = String::with_capacity(stem.len() + 1);
            with_y.push_str(stem);
            with_y.push('y');
            if in_common_words_table(&with_y) {
                return true;
            }
        }
    }
    if let Some(stem) = word.strip_suffix("ed") {
        if matches_common_stem_with_e_or_double(stem) {
            return true;
        }
    }

    // Regular participles & gerunds (`checking`, `making`, `shipping`)
    if let Some(stem) = word.strip_suffix("ing") {
        if matches_common_stem_with_e_or_double(stem) {
            return true;
        }
    }

    // Regular agent nouns & comparatives/superlatives (`makers`, `coders`, `cleaner`, `heavier`, `tightest`)
    if let Some(stem) = word.strip_suffix("ier") {
        if stem.len() >= 3 {
            let mut with_y = String::with_capacity(stem.len() + 1);
            with_y.push_str(stem);
            with_y.push('y');
            if in_common_words_table(&with_y) {
                return true;
            }
        }
    }
    if let Some(stem) = word.strip_suffix("iest") {
        if stem.len() >= 3 {
            let mut with_y = String::with_capacity(stem.len() + 1);
            with_y.push_str(stem);
            with_y.push('y');
            if in_common_words_table(&with_y) {
                return true;
            }
        }
    }
    if let Some(stem) = word.strip_suffix("ers") {
        if matches_common_stem_with_e_or_double(stem) {
            return true;
        }
    }
    if let Some(stem) = word.strip_suffix("er") {
        if matches_common_stem_with_e_or_double(stem) {
            return true;
        }
    }
    if let Some(stem) = word.strip_suffix("est") {
        if matches_common_stem_with_e_or_double(stem) {
            return true;
        }
    }

    // Regular `-ly` / `-ily` adverbs (`tightly`, `cleanly`, `happily`, `strictly`)
    if let Some(stem) = word.strip_suffix("ily") {
        if stem.len() >= 3 {
            let mut with_y = String::with_capacity(stem.len() + 1);
            with_y.push_str(stem);
            with_y.push('y');
            if in_common_words_table(&with_y) {
                return true;
            }
        }
    }
    if let Some(stem) = word.strip_suffix("ly") {
        if stem.len() >= 4 && in_common_words_table(stem) {
            return true;
        }
    }

    false
}

// Keep strictly sorted for O(log N) binary_search!
const COMMON_ENGLISH_WORDS: &[&str] = &[
    "able", "about", "above", "accept", "access", "account", "across", "action", "active",
    "actual", "actually", "added", "address", "after", "again", "against", "agent", "agree",
    "ahead", "allow", "almost", "alone", "along", "already", "also", "always", "among", "amount",
    "analysis", "another", "answer", "anyone", "anything", "appear", "apple", "apply", "approach",
    "around", "array", "arrive", "article", "asked", "asking", "assert", "asset", "assign",
    "assist", "assume", "async", "attach", "attack", "attempt", "audio", "audit", "author",
    "auto", "available", "average", "avoid", "await", "aware", "back", "backup", "balance",
    "banner", "base", "based", "basic", "batch", "bear", "beat", "became", "because", "become",
    "before", "begin", "behind", "being", "believe", "below", "bench", "berry", "best", "better",
    "between", "beyond", "bill", "binary", "bind", "black", "blank", "block", "blue", "board",
    "body", "book", "boot", "border", "both", "bottom", "bound", "branch", "break", "brief",
    "bring", "broken", "browse", "browser", "budget", "buffer", "build", "built", "bundle",
    "button", "cache", "call", "called", "calling", "came", "cancel", "cannot", "capture", "card",
    "care", "cargo", "carry", "case", "catch", "cause", "center", "certain", "chain", "chance",
    "change", "changed", "channel", "char", "charge", "chart", "chat", "check", "checked",
    "child", "choice", "choose", "chunk", "circle", "claim", "class", "clean", "clear", "click",
    "client", "clip", "clock", "clone", "close", "closed", "cloud", "cluster", "code", "coding",
    "coffee", "cold", "collect", "color", "column", "come", "coming", "command", "comment",
    "commit", "common", "compare", "compile", "complete", "compute", "config", "confirm",
    "connect", "console", "const", "contact", "contain", "content", "context", "continue",
    "control", "convert", "cool", "copy", "core", "corner", "correct", "cost", "could", "count",
    "counter", "country", "couple", "course", "cover", "crash", "create", "created", "credit",
    "cross", "current", "cursor", "custom", "cycle", "daily", "dark", "data", "database", "date",
    "dead", "deal", "debug", "decide", "decode", "default", "define", "delay", "delete",
    "deliver", "delta", "demo", "depend", "deploy", "depth", "derive", "describe", "design",
    "desk", "desktop", "detail", "detect", "device", "dialog", "dictate", "diff", "differ",
    "direct", "dirty", "disable", "disk", "dismiss", "display", "distance", "divide", "docker",
    "docs", "document", "does", "doing", "domain", "done", "door", "double", "doubt", "down",
    "download", "draft", "drag", "draw", "drawer", "drive", "driver", "drop", "dropped", "dual",
    "during", "each", "early", "earth", "easier", "easily", "east", "easy", "echo", "edge",
    "edit", "edited", "editor", "effect", "effort", "eight", "either", "element", "else", "email",
    "embed", "emit", "empty", "enable", "enabled", "encode", "ended", "ending", "energy",
    "engine", "enough", "ensure", "enter", "entire", "entity", "entry", "equal", "error",
    "escape", "even", "event", "ever", "every", "exact", "example", "except", "exec", "execute",
    "exist", "exists", "exit", "expand", "expect", "explain", "export", "expose", "express",
    "extend", "extra", "face", "fact", "factor", "fail", "failed", "failure", "fair", "fall",
    "fallback", "false", "family", "fast", "faster", "feature", "feed", "feedback", "feel",
    "ferry", "fetch", "field", "file", "files", "fill", "filler", "filter", "final", "find",
    "fine", "finish", "finished", "fire", "first", "five", "fixed", "flag", "flash", "flat",
    "float", "floor", "flow", "flush", "focus", "focused", "folder", "follow", "font", "food",
    "foot", "force", "form", "format", "former", "forward", "found", "four", "frame", "free",
    "fresh", "friend", "from", "front", "full", "fully", "function", "future", "gain", "game",
    "gate", "gather", "gave", "general", "generate", "generic", "getting", "give", "given",
    "glass", "global", "goal", "goes", "going", "gold", "gone", "good", "google", "grace",
    "grade", "grant", "graph", "gray", "great", "green", "grid", "group", "grow", "guard",
    "guess", "guest", "guide", "half", "hand", "handle", "handler", "hang", "happen", "happy",
    "hard", "hash", "have", "having", "head", "header", "health", "hear", "heard", "heart",
    "heavy", "height", "held", "hello", "help", "helper", "here", "hidden", "hide", "high",
    "higher", "hint", "history", "hold", "home", "honey", "hook", "hope", "host", "hotkey",
    "hour", "house", "hover", "however", "http", "human", "icon", "idea", "ideal", "idle",
    "ignore", "image", "impact", "import", "improve", "inbox", "include", "index", "info",
    "init", "initial", "inject", "inline", "inner", "input", "insert", "inside", "inspect",
    "install", "instance", "instead", "intent", "internal", "into", "invalid", "invoke", "issue",
    "item", "items", "itself", "join", "joined", "json", "jump", "just", "keep", "keeping",
    "kept", "kernel", "keys", "keyword", "kill", "kind", "knew", "know", "known", "label",
    "lack", "land", "language", "large", "larger", "last", "late", "latency", "later", "latest",
    "launch", "layer", "layout", "lazy", "lead", "leader", "leaf", "leak", "learn", "learned",
    "least", "leave", "left", "length", "less", "letter", "level", "library", "license", "life",
    "lift", "light", "like", "likely", "limit", "line", "linear", "lines", "link", "linked",
    "linux", "list", "listen", "little", "live", "load", "loaded", "loader", "loading", "local",
    "locale", "locate", "location", "lock", "locked", "logger", "logging", "logic", "login",
    "logo", "logs", "long", "longer", "look", "looked", "looking", "lookup", "loop", "lose",
    "loss", "lost", "loud", "love", "lower", "machine", "macro", "made", "mail", "main", "major",
    "make", "making", "manage", "manager", "manual", "many", "mapped", "mapping", "margin",
    "mark", "marker", "market", "marry", "mask", "mass", "master", "match", "matched", "matrix",
    "matter", "maybe", "mean", "meaning", "means", "measure", "media", "medium", "meet",
    "meeting", "member", "memory", "menu", "merge", "merged", "merry", "mesh", "message", "meta",
    "metal", "meter", "method", "metric", "micro", "middle", "might", "migrate", "mild", "mile",
    "mind", "mine", "mini", "minimal", "minimum", "minor", "minus", "minute", "mirror", "miss",
    "missed", "missing", "mixed", "mobile", "mock", "modal", "mode", "model", "models", "modern",
    "modify", "module", "moment", "money", "monitor", "mono", "month", "more", "morning", "most",
    "mostly", "motion", "mount", "mouse", "move", "moved", "moving", "much", "multi", "music",
    "must", "mute", "muted", "name", "named", "names", "narrow", "native", "natural", "nature",
    "near", "nearly", "need", "needed", "needs", "neither", "nested", "network", "neural",
    "never", "newer", "newest", "news", "next", "nice", "night", "nine", "node", "noise",
    "noisy", "none", "normal", "north", "note", "notes", "nothing", "notice", "notify", "null",
    "number", "object", "observe", "obtain", "occur", "offer", "office", "offline", "offset",
    "often", "okay", "older", "oldest", "once", "online", "only", "onto", "open", "opened",
    "opening", "opera", "operate", "option", "options", "orange", "order", "origin", "other",
    "others", "ought", "outer", "output", "outside", "over", "overall", "overlap", "overlay",
    "override", "owner", "pack", "package", "packed", "packet", "padding", "page", "pages",
    "paid", "pain", "paint", "pair", "paired", "pane", "panel", "paper", "param", "params",
    "parent", "parse", "parsed", "parser", "part", "partial", "parts", "party", "pass", "passed",
    "passing", "passive", "past", "paste", "patch", "path", "paths", "pattern", "pause",
    "paused", "payload", "peak", "peer", "pending", "people", "percent", "perfect", "perform",
    "period", "permit", "perry", "persist", "person", "phase", "phone", "photo", "phrase",
    "pick", "picked", "picker", "picture", "piece", "pill", "pilot", "ping", "pinned", "pipe",
    "pipeline", "pitch", "pixel", "place", "placed", "plain", "plan", "plane", "planet",
    "planned", "plant", "plate", "platform", "play", "playback", "player", "playing", "please",
    "plenty", "plot", "plug", "plugin", "plus", "pocket", "point", "pointer", "points", "policy",
    "polish", "poll", "poller", "polling", "pool", "poor", "popup", "port", "portal", "position",
    "positive", "possible", "post", "posted", "power", "practice", "prefer", "prefix", "preload",
    "prepare", "present", "preserve", "preset", "press", "pressed", "pretty", "prevent",
    "preview", "previous", "price", "primary", "prime", "print", "printer", "prior", "priority",
    "privacy", "private", "probably", "probe", "problem", "proceed", "process", "produce",
    "product", "profile", "program", "progress", "project", "promise", "promote", "prompt",
    "proof", "proper", "property", "propose", "protect", "protocol", "provide", "provider",
    "proxy", "prune", "public", "publish", "pull", "pulse", "pure", "purple", "purpose", "push",
    "pushed", "python", "quality", "query", "queue", "queued", "quick", "quickly", "quiet",
    "quit", "quite", "quote", "race", "radio", "radius", "rail", "rain", "raise", "random",
    "range", "rank", "rapid", "rare", "rate", "rather", "ratio", "reach", "react", "read",
    "reader", "reading", "reads", "ready", "real", "really", "reason", "reboot", "rebuild",
    "recall", "receive", "recent", "record", "recorded", "recorder", "recover", "recovery",
    "redirect", "reduce", "refer", "refresh", "refuse", "regex", "region", "register", "regular",
    "reject", "relate", "related", "relative", "relay", "release", "relevant", "reliable",
    "reload", "remain", "remark", "remember", "remind", "remote", "remove", "removed", "rename",
    "render", "renderer", "repair", "repeat", "replace", "replay", "reply", "repo", "report",
    "repro", "request", "require", "required", "rescue", "research", "reserve", "reset",
    "resize", "resolve", "resolved", "resolver", "resource", "respect", "respond", "response",
    "rest", "restart", "restore", "result", "results", "resume", "retain", "retry", "return",
    "returned", "reuse", "reveal", "reverse", "review", "revise", "revised", "revision", "revive",
    "rich", "ride", "right", "ring", "rise", "risk", "road", "rock", "role", "roll", "rollback",
    "rolling", "rollout", "rollover", "room", "root", "roster", "rotate", "rough", "round",
    "route", "router", "routing", "rows", "rule", "rules", "runner", "running", "runtime", "rust",
    "safe", "safely", "safety", "said", "sake", "sale", "same", "sample", "sampled", "samples",
    "sandbox", "save", "saved", "saving", "scale", "scan", "scanner", "scene", "schedule",
    "schema", "scheme", "school", "scope", "scoped", "score", "scored", "scratch", "screen",
    "script", "scroll", "scrub", "search", "season", "seat", "second", "seconds", "secret",
    "section", "sector", "secure", "security", "seed", "seek", "seem", "seems", "seen", "segment",
    "select", "selected", "self", "sell", "semantic", "send", "sender", "sending", "sense",
    "sent", "sentence", "separate", "sequence", "serial", "series", "serious", "serve", "server",
    "service", "session", "setting", "settings", "settle", "seven", "several", "severe",
    "shadow", "shake", "shall", "shape", "share", "shared", "sharp", "sheet", "shell", "shift",
    "ship", "short", "shortcut", "shorter", "shot", "should", "show", "showing", "shown",
    "shrink", "shut", "shutdown", "side", "sidecar", "sign", "signal", "signed", "silence",
    "silent", "silver", "similar", "simple", "simply", "since", "single", "sink", "site", "size",
    "sized", "skill", "skip", "skipped", "slack", "slash", "sleep", "slice", "slide", "slight",
    "slim", "slip", "slot", "slow", "slower", "slowly", "small", "smaller", "smart", "smell",
    "smile", "smoke", "smooth", "snap", "snapshot", "snippet", "snow", "socket", "soft",
    "software", "solid", "solve", "some", "somebody", "somehow", "someone", "somewhat", "song",
    "soon", "sorry", "sort", "sorted", "sound", "sounds", "source", "south", "space", "spaced",
    "spacing", "span", "spans", "spare", "spark", "spawn", "speak", "speaker", "speaking",
    "spec", "special", "specific", "speech", "speed", "spell", "spelling", "spend", "spent",
    "spin", "spinner", "split", "spoke", "spoken", "spot", "spread", "spring", "square",
    "stable", "stack", "stage", "staged", "stale", "stall", "stalled", "stand", "standard",
    "standing", "star", "start", "started", "starter", "starting", "startup", "stat", "state",
    "static", "station", "stats", "status", "stay", "stays", "steady", "steal", "steel", "steer",
    "step", "steps", "stereo", "stick", "sticky", "still", "stock", "stone", "stood", "stop",
    "stopped", "stopping", "storage", "store", "stored", "stories", "storm", "story", "straight",
    "strategy", "stream", "street", "strength", "stress", "stretch", "strict", "stride",
    "strike", "string", "strip", "stripped", "strong", "struck", "struct", "studio", "study",
    "stuff", "style", "styled", "subject", "submit", "subtitle", "subtle", "succeed", "success",
    "such", "sudden", "suffix", "suggest", "suit", "suite", "summary", "summer", "super",
    "supply", "support", "suppose", "suppress", "sure", "surface", "surge", "survive", "suspect",
    "suspend", "swap", "swarm", "sweet", "swift", "swim", "swing", "switch", "switched",
    "symbol", "sync", "synced", "syntax", "system", "table", "tabs", "tabular", "tagged", "tags",
    "tail", "take", "taken", "taking", "talk", "talking", "tall", "tank", "tape", "target",
    "tarry", "task", "tasks", "taste", "taught", "teach", "team", "teammate", "tear", "tech",
    "tell", "telling", "temp", "template", "temporal", "temporary", "tend", "tensor", "term",
    "terminal", "terms", "terry", "test", "tested", "testing", "tests", "text", "than", "thank",
    "thanks", "that", "their", "them", "theme", "then", "theory", "there", "these", "they",
    "thick", "thin", "thing", "things", "think", "thinking", "third", "this", "thorough",
    "those", "though", "thought", "thousand", "thread", "threads", "threat", "three", "thresh",
    "threw", "throat", "throttle", "through", "throw", "thrown", "thumb", "thus", "tick",
    "ticket", "tidy", "tied", "tier", "tight", "tile", "till", "time", "timed", "timeline",
    "timeout", "timer", "times", "timing", "tiny", "tips", "title", "today", "together",
    "toggle", "toggled", "token", "tokens", "told", "tone", "took", "tool", "toolbar", "tools",
    "tooltip", "topic", "total", "touch", "touched", "tough", "tour", "toward", "towards",
    "tower", "town", "trace", "tracer", "traces", "track", "tracker", "tracking", "trade",
    "traffic", "trail", "trailing", "train", "trained", "transfer", "transit", "translate",
    "transmit", "transport", "trap", "trash", "travel", "tray", "treat", "tree", "trend",
    "triage", "trial", "trick", "tricky", "tried", "trigger", "trim", "trimmed", "trip",
    "triple", "trivial", "trouble", "truck", "true", "truly", "truncate", "trust", "truth",
    "trying", "tube", "tuesday", "tune", "tuned", "tuning", "tunnel", "turbo", "turn", "turned",
    "turning", "turns", "twice", "twin", "twist", "type", "typed", "types", "typical", "typing",
    "ugly", "ultimate", "ultra", "unable", "unblock", "unbound", "unclear", "under", "undo",
    "unfold", "unify", "union", "unique", "unit", "units", "unity", "unix", "unknown", "unless",
    "unlike", "unload", "unlock", "unmuted", "unpack", "unplug", "unread", "unsafe", "unset",
    "unsigned", "unstable", "until", "unused", "unwrap", "update", "updated", "updates",
    "updating", "upgrade", "upload", "upon", "upper", "upsert", "upstream", "usage", "used",
    "useful", "user", "users", "uses", "using", "usual", "usually", "utility", "valid",
    "validate", "value", "values", "valve", "vanilla", "variable", "variant", "various", "vary",
    "vast", "vector", "vendor", "verb", "verbose", "verdict", "verify", "version", "versus",
    "vertical", "very", "video", "view", "viewer", "views", "virtual", "visible", "vision",
    "visit", "visitor", "visual", "vital", "vocab", "voice", "void", "volume", "vote", "wait",
    "waited", "waiting", "wake", "wakeup", "walk", "wall", "want", "wanted", "wants", "warm",
    "warmup", "warn", "warning", "warnings", "wash", "waste", "wasted", "watch", "watcher",
    "watching", "water", "wave", "ways", "weak", "wear", "weather", "web", "webhook", "website",
    "webview", "week", "weekend", "weekly", "weight", "weights", "weird", "welcome", "well",
    "went", "were", "west", "what", "whatever", "wheel", "when", "whenever", "where", "whereas",
    "whether", "which", "while", "whisper", "white", "whole", "whom", "whose", "wide", "wider",
    "widget", "width", "wife", "wild", "will", "willing", "wind", "window", "windowed",
    "windows", "wine", "wing", "winner", "winter", "wipe", "wire", "wired", "wireless", "wise",
    "wish", "with", "withdraw", "within", "without", "wizard", "woke", "woman", "women", "wonder",
    "wood", "word", "wording", "words", "work", "worked", "worker", "workers", "working",
    "workload", "works", "workshop", "world", "worry", "worse", "worst", "worth",
    "would", "wrap", "wrapped", "wrapper", "write", "writer", "writes", "writing", "written",
    "wrong", "wrote", "yard", "yeah", "year", "years", "yellow", "yesterday", "yield", "young",
    "your", "yours", "yourself", "youtube", "zero", "zombie", "zone", "zoom",
];

/// Well-known non-ambiguous file extensions for deterministic Code-Literal spoken filename joins
/// (e.g. `"main dot rs"` -> `"main.rs"`, `"cargo dot toml"` -> `"Cargo.toml"`).
/// Deliberately excludes 1-letter extensions (`c`, `h`, `m`, `r`) that collide with normal speech
/// and stays strictly disjoint from `CODE_LITERAL_DOTFILES` so spoken dotfiles preceded by verbs
/// (`"check dot env"`, `"edit dot gitignore"`) are never swallowed into `<verb>.<dotfile>`.
const CODE_LITERAL_FILE_EXTENSIONS: &[&str] = &[
    "astro", "bash", "cc", "cfg", "cjs", "conf", "cpp", "css", "csv", "go", "gql", "graphql",
    "hcl", "hpp", "html", "ini", "java", "js", "json", "jsx", "kt", "kts", "lock", "md", "mdx",
    "mjs", "plist", "proto", "py", "rb", "rs", "scss", "sh", "sql", "svelte", "svg", "swift",
    "tf", "toml", "ts", "tsx", "txt", "vue", "wasm", "xcconfig", "xml", "yaml", "yml", "zsh",
];

/// Common dotfiles recognized in Code-Literal mode when spoken as `"dot env"` / `"dot gitignore"`.
const CODE_LITERAL_DOTFILES: &[&str] = &[
    "cargo",
    "dockerignore",
    "env",
    "eslintrc",
    "gitattributes",
    "gitignore",
    "npmrc",
    "nvmrc",
    "prettierrc",
    "zshrc",
    "bashrc",
];

/// Words that precede `"dot"` in everyday prose and must NEVER be treated as filename stems.
const NON_FILENAME_STEM_WORDS: &[&str] = &[
    "a", "an", "and", "are", "at", "big", "black", "blue", "by", "connect", "each", "every",
    "for", "from", "green", "in", "is", "little", "my", "of", "on", "one", "or", "polka", "red",
    "single", "small", "that", "the", "this", "to", "two", "was", "were", "white", "with", "your",
];

/// Common abbreviations ending with `.` that must never lose their trailing period in Casual style.
const TRAILING_PERIOD_ABBREVS: &[&str] = &[
    "dr.", "e.g.", "etc.", "i.e.", "inc.", "jr.", "ltd.", "mr.", "mrs.", "ms.", "prof.", "sr.",
    "st.", "vs.",
];

/// Applies deterministic, zero-latency (<1 ms) per-app dictation style formatting.
///
/// - `is_final = false`: streaming-safe transforms that avoid mid-utterance backspace churn.
/// - `is_final = true`: end-of-utterance transforms (e.g. sequential spoken numbered lists and
///   clean terminal punctuation in `DictationStyle::Structured`).
pub fn apply_dictation_style(text: &str, style: DictationStyle, is_final: bool) -> String {
    if text.trim().is_empty() {
        return text.to_string();
    }
    match style {
        DictationStyle::Standard => text.to_string(),
        DictationStyle::Casual => apply_casual_style(text),
        DictationStyle::CodeLiteral => apply_code_literal_style(text),
        DictationStyle::Structured => apply_structured_style(text, is_final),
    }
}

/// Casual chat style (Slack / Messages / Discord):
/// strips stiff trailing single `.` on short single-sentence utterances (`<= 14` words) while
/// preserving `?`, `!`, `...`, abbreviations (`e.g.`, `etc.`), and multi-sentence messages.
fn apply_casual_style(text: &str) -> String {
    let trimmed = text.trim();
    if !trimmed.ends_with('.') || trimmed.ends_with("..") {
        return text.to_string();
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.is_empty() || words.len() > 14 {
        return text.to_string();
    }
    let last_lower = words
        .last()
        .map(|w| w.to_ascii_lowercase())
        .unwrap_or_default();
    if TRAILING_PERIOD_ABBREVS.contains(&last_lower.as_str()) {
        return text.to_string();
    }
    // Preserve multi-sentence utterances (e.g. "Sounds good. Let's ship it.") and utterances
    // ending with dotted numbers/versions/filenames (`v1.0.`).
    let without_last_dot = &trimmed[..trimmed.len() - 1];
    if without_last_dot
        .chars()
        .last()
        .is_some_and(|c| !c.is_alphanumeric() && c != ')' && c != '\'' && c != '"')
    {
        return text.to_string();
    }
    let has_internal_sentence_break = without_last_dot.contains(". ")
        || without_last_dot.contains("! ")
        || without_last_dot.contains("? ");
    if has_internal_sentence_break {
        return text.to_string();
    }
    let leading_ws_len = text.len() - text.trim_start().len();
    let trailing_ws_len = text.len() - text.trim_end().len();
    let mut out = String::with_capacity(text.len().saturating_sub(1));
    out.push_str(&text[..leading_ws_len]);
    out.push_str(without_last_dot);
    out.push_str(&text[text.len() - trailing_ws_len..]);
    out
}

/// Code-literal style (IDEs / Terminals / Coding Agents):
/// converts unambiguous spoken `<ident> dot <ext>` filenames (`cargo dot toml` -> `Cargo.toml`,
/// `main dot rs` -> `main.rs`) and leading dotfiles (`dot env` -> `.env`) in <1 ms with zero
/// prose rewriting.
fn apply_code_literal_style(text: &str) -> String {
    let spans = scan_word_spans(text);
    if spans.len() < 2 {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    let mut i = 0usize;

    while i < spans.len() {
        // Case 1: `<stem> dot <ext>` -> `<stem>.<ext>` (with canonical casing for Cargo.toml, README.md, etc.)
        if i + 2 < spans.len()
            && spans[i + 1].lower == "dot"
            && is_simple_word_gap(&text[spans[i].end..spans[i + 1].start])
            && is_simple_word_gap(&text[spans[i + 1].end..spans[i + 2].start])
            && CODE_LITERAL_FILE_EXTENSIONS.contains(&spans[i + 2].lower.as_str())
            && !NON_FILENAME_STEM_WORDS.contains(&spans[i].lower.as_str())
        {
            let raw_stem = &text[spans[i].start..spans[i].end];
            if raw_stem
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                out.push_str(&text[cursor..spans[i].start]);
                let stem = canonical_filename_stem(raw_stem, &spans[i + 2].lower);
                out.push_str(stem);
                out.push('.');
                out.push_str(&spans[i + 2].lower);
                cursor = spans[i + 2].end;
                i += 3;
                continue;
            }
        }

        // Case 2: `dot <dotfile>` -> `.<dotfile>` (e.g. `dot env` -> `.env`, `dot gitignore` -> `.gitignore`)
        if i + 1 < spans.len()
            && spans[i].lower == "dot"
            && is_simple_word_gap(&text[spans[i].end..spans[i + 1].start])
            && CODE_LITERAL_DOTFILES.contains(&spans[i + 1].lower.as_str())
        {
            out.push_str(&text[cursor..spans[i].start]);
            out.push('.');
            out.push_str(&spans[i + 1].lower);
            cursor = spans[i + 1].end;
            i += 2;
            continue;
        }

        i += 1;
    }

    if cursor == 0 {
        return text.to_string();
    }
    out.push_str(&text[cursor..]);
    out
}

fn canonical_filename_stem<'a>(raw_stem: &'a str, ext_lower: &str) -> &'a str {
    match (raw_stem.to_ascii_lowercase().as_str(), ext_lower) {
        ("cargo", "toml") | ("cargo", "lock") => "Cargo",
        ("readme", "md") | ("readme", "mdx") | ("readme", "txt") => "README",
        ("changelog", "md") => "CHANGELOG",
        ("license", "md") | ("license", "txt") => "LICENSE",
        ("package", "json") | ("package-lock", "json") => {
            if raw_stem.eq_ignore_ascii_case("package") {
                "package"
            } else {
                "package-lock"
            }
        }
        ("tsconfig", "json") => "tsconfig",
        ("dockerfile", _) => "Dockerfile",
        _ => raw_stem,
    }
}

/// Structured prose style (Email / Docs / Notion / Linear):
/// - Streaming-safe (`is_final = false`): capitalizes sentence start and expands explicit
///   `"new paragraph"` / `"next paragraph"` directives into `\n\n`.
/// - Final pass (`is_final = true`): additionally formats explicit sequential spoken lists
///   (`first ..., second ...` or `number one ..., number two ...`, requiring >= 2 sequential
///   items) and ensures terminal punctuation on complete clauses (`>= 4` words).
fn apply_structured_style(text: &str, is_final: bool) -> String {
    let with_paragraphs = expand_spoken_paragraphs(text);
    let mut out = capitalize_leading_sentence(&with_paragraphs);
    if is_final {
        out = if out.contains("\n\n") {
            out.split("\n\n")
                .map(format_sequential_spoken_list)
                .collect::<Vec<_>>()
                .join("\n\n")
        } else {
            format_sequential_spoken_list(&out)
        };
        out = ensure_structured_terminal_punctuation(&out);
    }
    out
}

fn capitalize_leading_sentence(text: &str) -> String {
    let trimmed_start = text.trim_start();
    let Some(first_word) = trimmed_start.split_whitespace().next() else {
        return text.to_string();
    };
    // Preserve intentional leading lowercase technical identifiers (macOS, iOS, pytest, e.g., .env)
    let first_clean = first_word.trim_matches(|c: char| !c.is_alphanumeric() && c != '.');
    if first_clean.starts_with('.')
        || first_clean
            .chars()
            .skip(1)
            .any(|c| c.is_ascii_uppercase())
        || first_clean.eq_ignore_ascii_case("e.g.")
        || first_clean.eq_ignore_ascii_case("i.e.")
        || first_clean.eq_ignore_ascii_case("pytest")
        || first_clean.eq_ignore_ascii_case("npm")
        || first_clean.eq_ignore_ascii_case("pnpm")
        || first_clean.eq_ignore_ascii_case("cargo")
    {
        return text.to_string();
    }
    let Some((rel_idx, ch)) = trimmed_start
        .char_indices()
        .find(|(_, c)| c.is_alphabetic())
    else {
        return text.to_string();
    };
    if !ch.is_lowercase() {
        return text.to_string();
    }
    let abs_idx = (text.len() - trimmed_start.len()) + rel_idx;
    let mut out = String::with_capacity(text.len() + 2);
    out.push_str(&text[..abs_idx]);
    for up in ch.to_uppercase() {
        out.push(up);
    }
    out.push_str(&text[abs_idx + ch.len_utf8()..]);
    out
}

fn expand_spoken_paragraphs(text: &str) -> String {
    let spans = scan_word_spans(text);
    if spans.len() < 2 {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() + 8);
    let mut cursor = 0usize;
    let mut i = 0usize;
    let mut changed = false;

    while i + 1 < spans.len() {
        if (spans[i].lower == "new" || spans[i].lower == "next")
            && spans[i + 1].lower == "paragraph"
            && is_simple_word_gap(&text[spans[i].end..spans[i + 1].start])
        {
            let before = text[cursor..spans[i].start].trim_end();
            out.push_str(before);
            if !out.is_empty() {
                if !out.ends_with(['.', '!', '?', ':']) {
                    out.push('.');
                }
                out.push_str("\n\n");
            }
            // Skip trailing punctuation/whitespace immediately after "paragraph"
            let mut next_cursor = spans[i + 1].end;
            let rest = &text[next_cursor..];
            let skip_len: usize = rest
                .chars()
                .take_while(|c| matches!(c, '.' | ',' | ':' | ';' | ' ' | '\t'))
                .map(char::len_utf8)
                .sum();
            next_cursor += skip_len;
            // Capitalize first letter of new paragraph
            if let Some(next_ch) = text[next_cursor..].chars().next() {
                if next_ch.is_lowercase() {
                    for up in next_ch.to_uppercase() {
                        out.push(up);
                    }
                    next_cursor += next_ch.len_utf8();
                }
            }
            cursor = next_cursor;
            changed = true;
            i += 2;
            continue;
        }
        i += 1;
    }

    if !changed {
        return text.to_string();
    }
    out.push_str(&text[cursor..]);
    out
}

/// Formats explicit sequential spoken lists (`first ..., second ...` or `number one ..., number two ...`)
/// into clean numbered lines ONLY when at least 2 consecutive ordinal markers appear, so ordinary
/// prose like `"First let's check the logs."` is never altered.
fn format_sequential_spoken_list(text: &str) -> String {
    if text.contains('\n') {
        return text.to_string();
    }
    const ORDINALS: &[(&str, &str)] = &[
        ("first", "one"),
        ("second", "two"),
        ("third", "three"),
        ("fourth", "four"),
        ("fifth", "five"),
    ];
    let spans = scan_word_spans(text);
    if spans.len() < 4 {
        return text.to_string();
    }

    // Find sequential ordinal markers starting at index 0 (`first` / `number one`),
    // followed by `second` / `number two`, etc.
    let mut markers: Vec<(usize, usize)> = Vec::new(); // (marker_start_byte, body_start_byte)
    let mut expected_idx = 0usize;
    let mut i = 0usize;
    while i < spans.len() && expected_idx < ORDINALS.len() {
        let (ord_word, num_word) = ORDINALS[expected_idx];
        let at_boundary = i == 0
            || text[spans[i - 1].end..spans[i].start]
                .chars()
                .any(|c| matches!(c, '.' | '!' | '?' | ':' | ';' | ','))
            || spans[i - 1].lower == "and";
        let preceded_by_modifier = i > 0
            && matches!(
                spans[i - 1].lower.as_str(),
                "the"
                    | "a"
                    | "an"
                    | "my"
                    | "your"
                    | "our"
                    | "their"
                    | "this"
                    | "that"
                    | "its"
                    | "very"
                    | "at"
                    | "for"
                    | "per"
                    | "every"
                    | "one"
                    | "two"
            );

        if !preceded_by_modifier && spans[i].lower == ord_word {
            let after_end = spans[i].end;
            let after_punct = text[after_end..].starts_with([',', ':', '.']);
            if after_punct || at_boundary {
                let mut body_start = after_end;
                body_start += text[body_start..]
                    .chars()
                    .take_while(|c| matches!(c, ',' | ':' | '.' | ' ' | '\t'))
                    .map(char::len_utf8)
                    .sum::<usize>();
                // Back up marker start to absorb any preceding "and " before the ordinal
                let marker_start = if expected_idx > 0 && i > 0 && spans[i - 1].lower == "and" {
                    spans[i - 1].start
                } else {
                    spans[i].start
                };
                markers.push((marker_start, body_start));
                expected_idx += 1;
                i += 1;
                continue;
            }
        } else if !preceded_by_modifier
            && i + 1 < spans.len()
            && spans[i].lower == "number"
            && spans[i + 1].lower == num_word
            && is_simple_word_gap(&text[spans[i].end..spans[i + 1].start])
        {
            let mut body_start = spans[i + 1].end;
            body_start += text[body_start..]
                .chars()
                .take_while(|c| matches!(c, ',' | ':' | '.' | ' ' | '\t'))
                .map(char::len_utf8)
                .sum::<usize>();
            let marker_start = if expected_idx > 0 && i > 0 && spans[i - 1].lower == "and" {
                spans[i - 1].start
            } else {
                spans[i].start
            };
            markers.push((marker_start, body_start));
            expected_idx += 1;
            i += 2;
            continue;
        }
        i += 1;
    }

    // Require at least 2 sequential items and non-empty bodies for every item.
    if markers.len() < 2 {
        return text.to_string();
    }

    let mut items: Vec<String> = Vec::with_capacity(markers.len());
    for idx in 0..markers.len() {
        let body_start = markers[idx].1;
        let body_end = if idx + 1 < markers.len() {
            markers[idx + 1].0
        } else {
            text.len()
        };
        if body_start >= body_end {
            return text.to_string();
        }
        let raw_item = text[body_start..body_end]
            .trim()
            .trim_end_matches([',', ';'])
            .trim();
        if raw_item.is_empty() {
            return text.to_string();
        }
        let mut item = capitalize_leading_sentence(raw_item);
        if !item.ends_with(['.', '!', '?']) {
            item.push('.');
        }
        items.push(item);
    }

    let preamble = text[..markers[0].0].trim().trim_end_matches(',').trim();
    let mut out = String::with_capacity(text.len() + markers.len() * 4);
    if !preamble.is_empty() {
        out.push_str(preamble);
        if !preamble.ends_with([':', '.', '!', '?']) {
            out.push(':');
        }
        out.push('\n');
    }
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&format!("{}. {item}", idx + 1));
    }
    out
}

fn ensure_structured_terminal_punctuation(text: &str) -> String {
    let trimmed = text.trim_end();
    if trimmed.is_empty() || trimmed.ends_with(['.', '!', '?', ':', ';', '"', '\'', ')']) {
        return text.to_string();
    }
    if trimmed.split_whitespace().count() < 4 {
        return text.to_string();
    }
    let trailing_ws = &text[trimmed.len()..];
    format!("{trimmed}.{trailing_ws}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_english_words_table_is_strictly_sorted() {
        for pair in COMMON_ENGLISH_WORDS.windows(2) {
            assert!(
                pair[0] < pair[1],
                "COMMON_ENGLISH_WORDS out of order: {:?} >= {:?}",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn smart_filler_removal_preserves_capitalization_periods_and_acronyms() {
        assert_eq!(remove_filler_words("Um, we should check."), "We should check.");
        assert_eq!(remove_filler_words("Uh... let's go!"), "Let's go!");
        assert_eq!(remove_filler_words("We should, um, check this."), "We should check this.");
        assert_eq!(remove_filler_words("We should um check this."), "We should check this.");
        assert_eq!(remove_filler_words("We should, um."), "We should.");
        assert_eq!(remove_filler_words("We should uh?"), "We should?");
        assert_eq!(remove_filler_words("Um."), "");
        assert_eq!(remove_filler_words("Uh..."), "");
        assert_eq!(remove_filler_words("Done. Um, next step."), "Done. Next step.");
        // Preserves ALL-CAPS acronyms in mixed-case text
        assert_eq!(remove_filler_words("Go to the ER right now."), "Go to the ER right now.");
        assert_eq!(remove_filler_words("The UM metric spiked."), "The UM metric spiked.");
        // Preserves semantic words ("like", "so", "well", "actually")
        assert_eq!(
            remove_filler_words("I like Rust, so well done actually."),
            "I like Rust, so well done actually."
        );
        // Preserves hyphenated compounds
        assert_eq!(remove_filler_words("Check the er-diagram."), "Check the er-diagram.");
    }

    #[test]
    fn parses_vocabulary_entries_and_extracts_canonical_terms() {
        assert_eq!(
            parse_vocabulary_entry("Antigravity = anti gravity | anti-gravity"),
            Some(VocabEntry {
                term: "Antigravity".into(),
                heard_as: vec!["anti gravity".into(), "anti-gravity".into()],
            })
        );
        assert_eq!(
            parse_vocabulary_entry("  Tauri  "),
            Some(VocabEntry {
                term: "Tauri".into(),
                heard_as: vec![],
            })
        );
        let raw = vec![
            "Antigravity = anti gravity | anti-gravity".to_string(),
            "Tauri = Tory".to_string(),
            "kubectl".to_string(),
        ];
        assert_eq!(
            extract_canonical_terms(&raw),
            vec!["Antigravity", "Tauri", "kubectl"]
        );
    }

    #[test]
    fn dictionary_applies_aliases_casing_compound_joins_and_safe_phonetic_near_misses() {
        let vocab = vec![
            "Antigravity = anti gravity | anti-gravity".to_string(),
            "Tauri = Tory | Towery".to_string(),
            "TypeScript".to_string(),
            "whisper.cpp".to_string(),
            "Vite".to_string(),
            "Kubernetes".to_string(),
        ];
        let pipe = DictationTextPipeline::new(true, &vocab);

        // 1. Filler + explicit multi-word alias + exact dotted casing
        assert_eq!(
            pipe.apply("Um, open anti gravity with whisper.cpp and Tory."),
            "Open Antigravity with whisper.cpp and Tauri."
        );

        // 2. Two-word compound join for single-word dictionary term
        assert_eq!(
            pipe.apply("Check the type script config."),
            "Check the TypeScript config."
        );

        // 3. Phonetic near-miss on non-common word ("Kuberneetees" / "Kubernetis" -> "Kubernetes")
        assert_eq!(
            pipe.apply("Deploy it to Kubernetis today."),
            "Deploy it to Kubernetes today."
        );

        // 4. Common English words are NEVER falsely rewritten ("vote" != "Vite", "story" != "Tauri")
        assert_eq!(
            pipe.apply("We should vote on the story today."),
            "We should vote on the story today."
        );

        // 5. Short term (< 5 chars like "Vite") still gets exact case normalization without fuzzy risk
        assert_eq!(pipe.apply("Start the vite dev server."), "Start the Vite dev server.");
    }

    #[test]
    fn remove_filler_words_treats_mid_sentence_ellipsis_as_pause_not_period() {
        assert_eq!(
            remove_filler_words("we should um... check this"),
            "we should check this"
        );
        assert_eq!(
            remove_filler_words("we should, uh... check this"),
            "we should check this"
        );
        assert_eq!(
            remove_filler_words("we should, um. Next sentence"),
            "we should. Next sentence"
        );
    }

    #[test]
    fn match_trailing_send_keyword_handles_punctuation_casing_aliases_and_boundaries() {
        // Basic trailing match with punctuation and connector comma
        let m = match_trailing_send_keyword("What does this error mean, send it.", "send it")
            .expect("should match trailing keyword");
        assert_eq!(m.stripped_prompt, "What does this error mean");
        assert_eq!(m.matched_keyword, "send it");

        // Preserves question mark before keyword
        let m = match_trailing_send_keyword("Why is this failing? Send it!", "send it")
            .expect("should match case-insensitively");
        assert_eq!(m.stripped_prompt, "Why is this failing?");

        // Strips hesitation ellipsis before keyword
        let m = match_trailing_send_keyword("Explain this function... send it.", "send it")
            .expect("should strip pause ellipsis");
        assert_eq!(m.stripped_prompt, "Explain this function");

        // Does NOT match mid-sentence occurrence
        assert_eq!(
            match_trailing_send_keyword("Can you send it to the server?", "send it"),
            None
        );

        // Does NOT match partial word boundary
        assert_eq!(
            match_trailing_send_keyword("Please resend it.", "send it"),
            None
        );
        assert_eq!(
            match_trailing_send_keyword("I am sending it.", "send it"),
            None
        );

        // Does NOT match across a sentence break inside a multi-word keyword
        assert_eq!(
            match_trailing_send_keyword("Did you send? It failed.", "send it"),
            None
        );

        // Supports comma-separated aliases and prefers longest match
        let m = match_trailing_send_keyword("Summarize this page, go ahead!", "go, go ahead")
            .expect("should match longest alias");
        assert_eq!(m.stripped_prompt, "Summarize this page");
        assert_eq!(m.matched_keyword, "go ahead");

        // Keyword spoken alone produces empty stripped_prompt so callers can guard against empty prompts
        let m = match_trailing_send_keyword("Send it.", "send it")
            .expect("should match standalone keyword");
        assert_eq!(m.stripped_prompt, "");

        // Empty/whitespace keyword spec disables matching
        assert_eq!(match_trailing_send_keyword("Hello send it.", "   "), None);
        assert_eq!(primary_send_keyword("  send it , over "), Some("send it".into()));
        assert_eq!(primary_send_keyword("   "), None);
        assert_eq!(
            format_send_keyword_options("submit, send, send it", 2),
            Some("\"submit\" or \"send\"".into())
        );
        assert_eq!(
            format_send_keyword_options("submit, Submit, send", 2),
            Some("\"submit\" or \"send\"".into())
        );
        assert_eq!(
            format_send_keyword_options("over", 2),
            Some("\"over\"".into())
        );
        assert_eq!(format_send_keyword_options("   ", 2), None);
    }

    #[test]
    fn single_word_submit_grammar_guard_avoids_natural_english_false_triggers() {
        let spec = "submit, send, send it";

        // Natural English sentences ending in "submit" or "send" must NOT false-trigger
        for natural in [
            "Click the button to submit.",
            "What happens on submit?",
            "Turn on auto-submit.",
            "Turn on auto submit.",
            "Check the submit.",
            "Fix the PR and submit.",
            "Wait until we submit.",
            "Did the form submit?",
            "Why didn't it submit?",
            "Does Orca submit?",
            "Please don't submit.",
            "Click the button to send.",
            "What happens on send?",
            "Turn on auto-send.",
            "Turn on auto send.",
            "Check the send.",
            "Press Enter and send.",
            "Wait until we send.",
            "Did the email send?",
            "Why didn't it send?",
            "Does Slack send?",
            "Please don't send.",
            "Wait until I click send.",
            "Don't hit submit.",
            "When I press send.",
            "Before we're about to submit in the auto submission, it says like the way those do submit is say submit",
            "The banner says submit.",
            "She said send.",
            "When saying submit.",
            "Speak submit.",
            "Type send.",
            "The word submit.",
            "The keyword send.",
            "You can say \"submit\".",
        ] {
            assert_eq!(
                match_trailing_send_keyword(natural, spec),
                None,
                "natural sentence `{natural}` should NOT trigger submit/send"
            );
        }

        // Intentional trailing "submit" commands MUST still trigger and strip cleanly
        let m = match_trailing_send_keyword("Run the unit tests submit", spec).unwrap();
        assert_eq!(m.stripped_prompt, "Run the unit tests");
        assert_eq!(m.matched_keyword, "submit");

        let m = match_trailing_send_keyword("Run the unit tests, submit.", spec).unwrap();
        assert_eq!(m.stripped_prompt, "Run the unit tests");

        let m = match_trailing_send_keyword("What is this error? Submit.", spec).unwrap();
        assert_eq!(m.stripped_prompt, "What is this error?");

        let m = match_trailing_send_keyword("What did he say? Submit.", spec).unwrap();
        assert_eq!(m.stripped_prompt, "What did he say?");

        let m = match_trailing_send_keyword("Yes, submit.", spec).unwrap();
        assert_eq!(m.stripped_prompt, "Yes");

        let m = match_trailing_send_keyword("Check it submit.", spec).unwrap();
        assert_eq!(m.stripped_prompt, "Check it");

        // Demonstrative pronouns ("this" / "that") commonly end prompts before the keyword
        let m = match_trailing_send_keyword("Can we support that Submit.", spec).unwrap();
        assert_eq!(m.stripped_prompt, "Can we support that");
        assert_eq!(m.matched_keyword, "submit");

        let m = match_trailing_send_keyword("Fix this send.", spec).unwrap();
        assert_eq!(m.stripped_prompt, "Fix this");
        assert_eq!(m.matched_keyword, "send");

        // Intentional trailing "send" and "send it" commands both trigger and strip cleanly
        let m = match_trailing_send_keyword("Run the unit tests send", spec).unwrap();
        assert_eq!(m.stripped_prompt, "Run the unit tests");
        assert_eq!(m.matched_keyword, "send");

        let m = match_trailing_send_keyword("Run the unit tests, send.", spec).unwrap();
        assert_eq!(m.stripped_prompt, "Run the unit tests");
        assert_eq!(m.matched_keyword, "send");

        let m = match_trailing_send_keyword("What is this error? Send.", spec).unwrap();
        assert_eq!(m.stripped_prompt, "What is this error?");
        assert_eq!(m.matched_keyword, "send");

        // Multi-word "send it" wins over single-word "send" (longest alias first)
        let m = match_trailing_send_keyword("Run the unit tests, send it.", spec).unwrap();
        assert_eq!(m.stripped_prompt, "Run the unit tests");
        assert_eq!(m.matched_keyword, "send it");

        // Multi-word "send it" must ALSO respect the grammar guard in natural prose!
        for natural_multi in [
            "Please don't send it.",
            "Did you send it?",
            "I forgot to send it.",
            "Wait until we send it.",
            "Why didn't you send it?",
        ] {
            assert_eq!(
                match_trailing_send_keyword(natural_multi, spec),
                None,
                "natural sentence `{natural_multi}` must NOT trigger 'send it'"
            );
        }
    }

    #[test]
    fn filler_removal_preserves_dotfiles_paths_ports_acronyms_and_parens_and_sound_key_is_utf8_safe()
    {
        assert_eq!(
            remove_filler_words("Um, edit .env and ./scripts/test.sh"),
            "Edit .env and ./scripts/test.sh"
        );
        assert_eq!(
            remove_filler_words("Um, check :8080 please."),
            "Check :8080 please."
        );
        assert_eq!(remove_filler_words("ER"), "ER");
        assert_eq!(remove_filler_words("GO TO THE ER NOW."), "GO TO THE ER NOW.");
        assert_eq!(
            remove_filler_words("We should (um, check) this."),
            "We should (check) this."
        );
        // UTF-8 safety in sound_key (no mojibake or byte truncation)
        let key = sound_key("Café");
        assert!(key.contains('é'), "expected preserved UTF-8 char in `{key}`");
        assert_eq!(sound_key("PHARMACY"), sound_key("pharmacy"));
    }

    #[test]
    fn normalizes_builtin_worktree_compound_with_and_without_custom_vocab() {
        let pipe = DictationTextPipeline::new(true, &[]);
        assert_eq!(
            pipe.apply("Let's commit all of the current changes in the work tree."),
            "Let's commit all of the current changes in the worktree."
        );
        assert_eq!(
            pipe.apply("Work trees are isolated per branch."),
            "Worktrees are isolated per branch."
        );
        // Must not alter unrelated phrases
        assert_eq!(
            pipe.apply("Let's work on the tree view."),
            "Let's work on the tree view."
        );
        assert!(is_common_english_word("feature"));
        assert!(is_common_english_word("data"));
        assert!(!is_common_english_word("kubernetes"));
        assert!(!is_common_english_word("worktree"));
    }

    #[test]
    fn scan_word_spans_lowercases_unicode_titlecase_letters() {
        let spans = scan_word_spans("ǅezva");
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].lower, "ǆezva");

        let pipe = DictationTextPipeline::new(false, &["ǆezva".to_string()]);
        assert_eq!(pipe.apply("ǅezva"), "ǆezva");
    }

    #[test]
    fn context_vocabulary_normalizes_builtin_ai_tech_terms_and_protects_common_words() {
        let learned = vec!["Orca".to_string(), "GPU".to_string()];
        // Window titles often contain ordinary TitleCase words — even ones outside the small
        // common-word table ("Debugging", "Improving", "Submission") — they must NOT force
        // mid-sentence capitalization in prose, while structural identifiers ("computer-hud",
        // "MyService", "MCP") are preserved.
        let screen = vec![
            "Screen".to_string(),
            "Agent".to_string(),
            "Widget".to_string(),
            "Debugging".to_string(),
            "Improving".to_string(),
            "Submission".to_string(),
            "MyService".to_string(),
            "MCP".to_string(),
            "computer-hud".to_string(),
        ];
        let pipe = DictationTextPipeline::with_context_vocabulary(true, &[], &learned, &screen);

        assert_eq!(
            pipe.apply(
                "Does it work on agent workflows like anti-gravity and claude and ChadGBT?"
            ),
            "Does it work on agent workflows like Antigravity and Claude and ChatGPT?"
        );
        assert_eq!(
            pipe.apply("Test chatgbt, chat gpt, gitlab, and type script on orca gpu."),
            "Test ChatGPT, ChatGPT, GitLab, and TypeScript on Orca GPU."
        );
        // Plain TitleCase window-title words stay lowercase in prose; structural identifiers normalize.
        assert_eq!(
            pipe.apply(
                "debugging and improving submission in myservice over mcp for computer-hud"
            ),
            "debugging and improving submission in MyService over MCP for computer-hud"
        );
    }

    #[test]
    fn extracts_safe_correction_aliases_and_normalizes_hyphenated_near_misses() {
        // 1. Safe correction alias extraction from real user edits (both early and late in long text)
        let aliases = extract_safe_correction_aliases(
            "I think the auto-necks should be pretty conservative",
            "I think the auto-next should be pretty conservative",
        );
        assert_eq!(
            aliases,
            vec![("auto-necks".to_string(), "auto-next".to_string())]
        );

        assert_eq!(
            extract_safe_correction_aliases(
                "So we're able to run a DD Ray job in Goodlam.",
                "So we're able to run a DD Ray job in GitLab."
            ),
            vec![("Goodlam".to_string(), "GitLab".to_string())]
        );
        assert_eq!(
            extract_safe_correction_aliases(
                "What does this work for you Triad? And why did we create it",
                "What does this worktree add? And why did we create it"
            ),
            vec![("work for you Triad".to_string(), "worktree add".to_string())]
        );

        // 2. Negative guards: ordinary English edits MUST NOT become deterministic aliases!
        for (raw, corr) in [
            ("I just read it.", "I just ran it."),
            ("Any other things that we should test more?", "Any other things that we should test for?"),
            ("Okay, let's use the HN workflow", "Okay, let's use the agent workflow"),
            ("I think the anchor pillow is good", "I think the anchor pill is good"),
            ("Use auto-save for drafts", "Use auto-next for drafts"),
            ("Open it in the app", "Open it in Antigravity"),
        ] {
            assert!(
                extract_safe_correction_aliases(raw, corr).is_empty(),
                "ordinary edit `{raw}` -> `{corr}` must not yield a deterministic alias"
            );
        }

        // 3. Focused correction window preserves edits past char 160 (avoiding blind 0..160 truncation)
        let long_prefix = "This is a long opening sentence that goes well past one hundred and sixty characters so any naive prefix truncation would completely drop the actual misheard term at the end of the dictation before ";
        let long_raw = format!("{long_prefix}Goodlam failed.");
        let long_corr = format!("{long_prefix}GitLab failed.");
        let (win_raw, win_corr) = extract_focused_correction_window(&long_raw, &long_corr, 160);
        assert!(win_raw.contains("Goodlam"), "window lost raw edit: {win_raw}");
        assert!(win_corr.contains("GitLab"), "window lost corrected edit: {win_corr}");

        // 4. Learned alias entries flow through `with_context_vocabulary` (with richer builtin casing
        //    and safety filtering against unsafe entries like `"ran = read"`).
        let pipe_with_learned = DictationTextPipeline::with_context_vocabulary(
            true,
            &[],
            &[
                "auto-next = auto-necks".to_string(),
                "Gitlab = Goodlam".to_string(),
                "ran = read".to_string(),
            ],
            &[],
        );
        assert_eq!(
            pipe_with_learned.apply("I think the auto-necks and auto necks in Goodlam should read cleanly."),
            "I think the auto-next and auto-next in GitLab should read cleanly."
        );

        // 5. Hyphenated 2-token compound near-miss works even BEFORE the first user correction
        //    when the canonical hyphenated term is in screen/learned/custom vocabulary, while
        //    protecting common hyphenated words and standalone prose.
        let pipe_screen = DictationTextPipeline::with_context_vocabulary(
            true,
            &[],
            &[],
            &["auto-next".to_string(), "pre-commit".to_string()],
        );
        assert_eq!(
            pipe_screen.apply("I think the auto-necks should be conservative."),
            "I think the auto-next should be conservative."
        );
        assert_eq!(
            pipe_screen.apply("Keep auto-save, auto-test, and long necks untouched."),
            "Keep auto-save, auto-test, and long necks untouched."
        );
    }

    #[test]
    fn adaptive_profile_terms_apply_safely_with_expected_precedence() {
        // Profile terms (domain pack + active project terms) should normalize technical vocabulary
        // and hyphenated compounds while respecting user/learned precedence and rejecting common
        // English prose words.
        let pipe = DictationTextPipeline::with_adaptive_vocabulary(
            true,
            &["CustomBrand".to_string()],
            &[],
            &[
                "Bugle".to_string(),
                "auto-next".to_string(),
                "torchtitan_bump".to_string(),
                "Project".to_string(), // common English word — must not force capitalization
            ],
            &[],
        );
        assert_eq!(
            pipe.apply("Check bugle auto-necks and torchtitan_bump on this project for custombrand."),
            "Check Bugle auto-next and torchtitan_bump on this project for CustomBrand."
        );
    }

    #[test]
    fn collapse_spoken_disfluencies_cleans_stutters_and_restarts_while_preserving_valid_doubles() {
        // 1. Single-word spoken micro-stutters (including contractions, mixed apostrophes,
        //    sentence-initial capitalization, trailing punctuation, and post-filler duplicates).
        assert_eq!(
            collapse_spoken_disfluencies("Yes, let's let's do this"),
            "Yes, let's do this"
        );
        assert_eq!(
            collapse_spoken_disfluencies("Yes, let’s let's do this."),
            "Yes, let’s do this."
        );
        assert_eq!(
            collapse_spoken_disfluencies("Yes, let's let's."),
            "Yes, let's."
        );
        assert_eq!(
            collapse_spoken_disfluencies("Yeah, let's scope scope out a small PR."),
            "Yeah, let's scope out a small PR."
        );
        assert_eq!(
            collapse_spoken_disfluencies("Or or maybe this should be specified or or not."),
            "Or maybe this should be specified or not."
        );
        assert_eq!(
            collapse_spoken_disfluencies("I I think a a quick check helps."),
            "I think a quick check helps."
        );

        // 2. Short-phrase restarts (2-word, 3-word, nested, and combined with single-word stutter).
        assert_eq!(
            collapse_spoken_disfluencies("Yeah, check the check the Bugle app and and see how to fix it"),
            "Yeah, check the Bugle app and see how to fix it"
        );
        assert_eq!(
            collapse_spoken_disfluencies("What do you what do you think? Or or maybe later."),
            "What do you think? Or maybe later."
        );
        assert_eq!(
            collapse_spoken_disfluencies("So I don't know I don't I don't know how much we can tune"),
            "So I don't know how much we can tune"
        );

        // 3. Pipeline integration: filler removal + disfluency collapse composes cleanly,
        //    and opting out (`remove_fillers = false`) preserves verbatim text.
        let pipe_clean = DictationTextPipeline::new(true, &[]);
        assert_eq!(
            pipe_clean.apply("Yes, let's, um, let's do this."),
            "Yes, let's do this."
        );
        assert_eq!(
            pipe_clean.apply("The, uh, the file is ready."),
            "The file is ready."
        );
        let pipe_verbatim = DictationTextPipeline::new(false, &[]);
        assert_eq!(
            pipe_verbatim.apply("Yes, let's let's do this."),
            "Yes, let's let's do this."
        );
        let pipe_fillers_only =
            DictationTextPipeline::new(true, &[]).with_disfluency_collapse(false);
        assert_eq!(
            pipe_fillers_only.apply("Um, yes, let's let's do this."),
            "Yes, let's let's do this."
        );

        // 4. Negative guards — grammatically valid English doubles and unpunctuated
        //    clause-boundary pronouns (`this this`, `it it`) MUST stay intact.
        for valid in [
            "I know that that works.",
            "Let's add this this sounds good.",
            "Send it it kind of works.",
            "She had had enough already.",
            "What it is is clear.",
            "What it was was unexpected.",
            "What we do do is verify it.",
            "Please log in in Chrome first.",
            "Turn it on on Monday morning.",
            "Find out out there.",
            "Bring it up up front.",
        ] {
            assert_eq!(
                collapse_spoken_disfluencies(valid),
                valid,
                "grammatical English double must be preserved: {valid}"
            );
        }

        // 5. Negative guards — emphatic reduplications, interjections, numbers, acronyms,
        //    punctuated boundaries, compounds, and deliberate 3+ repetitions MUST stay intact.
        for preserved in [
            "It is very very fast and really really clean.",
            "A tiny tiny 10 megabyte model.",
            "Good good, great great chatting with you.",
            "No no, wait wait, yes yes!",
            "No, no, I meant the other branch.",
            "Come on, come on!",
            "Done. Done.",
            "I don't know. I don't know how they do it.",
            "The code is five five zero zero and 1 2 1 2.",
            "Press 5 5 then OK OK.",
            "Spell b b and x x carefully.",
            "Check auto-submit submit and .env .env files.",
            "Check 'let's' 'let's' in quotes.",
            "Echo echo echo on the mic.",
            "Echo echo echo echo four times.",
            "Test test right now.",
        ] {
            assert_eq!(
                collapse_spoken_disfluencies(preserved),
                preserved,
                "preserved negative-guard case was modified: {preserved}"
            );
        }
    }

    #[test]
    fn morphological_common_word_protection_and_short_term_near_miss_guard() {
        // Regular English inflections of common roots are protected automatically.
        for common in [
            "makes", "macros", "makers", "takes", "gives", "codes", "clouds", "modes", "matches",
            "retries", "retried", "scoped", "shipped", "checking", "making", "shipping", "cleaner",
            "tightest", "heavier", "tightly", "cleanly", "happily",
        ] {
            assert!(
                is_common_english_word(common),
                "expected regular English inflection `{common}` to be recognized as common"
            );
        }
        // Genuine technical jargon and proper terms remain unprotected so normalization works.
        for jargon in [
            "kubernetes",
            "worktrees",
            "macos",
            "codex",
            "tauri",
            "bugle",
            "postgres",
            "parakeet",
            "silero",
        ] {
            assert!(
                !is_common_english_word(jargon),
                "technical term `{jargon}` must not be misclassified as a common English word"
            );
        }

        // Real regression (`flag-20261229-163531`): "makes" must NEVER rewrite to "macOS",
        // nor "codes"/"clouds"/"macros" to short 5-letter technical terms.
        let pipe = DictationTextPipeline::with_context_vocabulary(
            true,
            &["macOS".to_string(), "Codex".to_string(), "Tauri".to_string()],
            &[],
            &[],
        );
        assert_eq!(
            pipe.apply("I think keeping it scoped tightly makes sense to me."),
            "I think keeping it scoped tightly makes sense to me."
        );
        assert_eq!(
            pipe.apply("Our makers write macros and codes across modes cleanly."),
            "Our makers write macros and codes across modes cleanly."
        );
        // Short 5-letter terms still normalize exact matches and genuine 1-edit phonetic typos,
        // while rejecting distant 2-edit non-common collisions (`mikes` -> not `macOS`).
        assert_eq!(
            pipe.apply("Build on macos with makos, kodex, and touri."),
            "Build on macOS with macOS, Codex, and Tauri."
        );
        assert_eq!(
            pipe.apply("Two mikes on stage."),
            "Two mikes on stage."
        );
    }

    #[test]
    fn missing_space_edit_typos_never_become_learned_aliases_while_real_compounds_stay_allowed() {
        // Real regression (`flag-20261229-212951` / `flag-20261229-220655`):
        // deleting a space next to a glue word during an inline edit must never poison aliases.
        for (heard, intended) in [
            ("come in and", "commitand"),
            ("push the", "pushthe"),
            ("the changes", "thechanges"),
            ("work with", "workwith"),
            ("come from", "comefrom"),
        ] {
            assert!(
                !is_safe_learned_alias(heard, intended),
                "missing-space edit `{heard}` -> `{intended}` must not become a learned alias"
            );
            assert!(
                extract_safe_correction_aliases(
                    &format!("Let's {heard} now."),
                    &format!("Let's {intended} now.")
                )
                .is_empty(),
                "extract_safe_correction_aliases must reject missing-space edit `{heard}` -> `{intended}`"
            );
        }

        // Genuine technical compounds and mishearings remain allowed.
        for (heard, intended) in [
            ("type script", "TypeScript"),
            ("work tree", "worktree"),
            ("work for you Triad", "worktree add"),
            ("code base", "codebase"),
            ("auto-necks", "auto-next"),
            ("Goodlam", "GitLab"),
        ] {
            assert!(
                is_safe_learned_alias(heard, intended),
                "legitimate alias `{heard}` -> `{intended}` must stay allowed"
            );
        }

        // Common compounds (`plugin`, `command`) are never flagged as missing-space typos.
        assert!(!is_missing_space_edit_typo("plugin", "plug in", "plugin"));
        assert!(!is_missing_space_edit_typo(
            "command",
            "run come and push",
            "run command push"
        ));
    }

    #[test]
    fn casual_style_drops_stiff_trailing_period_only_on_short_single_sentences() {
        let pipe = DictationTextPipeline::new(true, &[]).with_style(DictationStyle::Casual);

        // Short single-sentence chat messages lose stiff trailing period.
        assert_eq!(pipe.apply("Sounds good, let's ship it."), "Sounds good, let's ship it");
        assert_eq!(pipe.apply("On my way."), "On my way");

        // Questions, exclamations, ellipses, abbreviations, and multi-sentence messages stay intact.
        assert_eq!(pipe.apply("Are we still meeting at 3?"), "Are we still meeting at 3?");
        assert_eq!(pipe.apply("Awesome!"), "Awesome!");
        assert_eq!(pipe.apply("Hold on..."), "Hold on...");
        assert_eq!(pipe.apply("Use the new flags etc."), "Use the new flags etc.");
        assert_eq!(
            pipe.apply("Sounds good. Let's ship it tomorrow."),
            "Sounds good. Let's ship it tomorrow."
        );
        // Longer messages (>14 words) keep proper punctuation.
        let long = "Let us review the deployment checklist carefully before we roll out the staging migration to production today.";
        assert_eq!(pipe.apply(long), long);
    }

    #[test]
    fn code_literal_style_expands_spoken_filenames_with_strong_prose_guards() {
        let pipe = DictationTextPipeline::new(true, &[]).with_style(DictationStyle::CodeLiteral);

        assert_eq!(
            pipe.apply("Update cargo dot toml and main dot rs please"),
            "Update Cargo.toml and main.rs please"
        );
        assert_eq!(
            pipe.apply("Check package dot json, readme dot md, and dot env"),
            "Check package.json, README.md, and .env"
        );
        assert_eq!(
            pipe.apply("Edit dot gitignore and app dot tsx"),
            "Edit .gitignore and app.tsx"
        );
        // Dotfiles preceded by ordinary action verbs must never merge into `<verb>.<dotfile>`.
        assert_eq!(
            pipe.apply("Open cargo dot toml and main dot rs and check dot env."),
            "Open Cargo.toml and main.rs and check .env."
        );
        assert_eq!(
            pipe.apply("Load dot env and inspect dot zshrc"),
            "Load .env and inspect .zshrc"
        );

        // Structural invariant: file extensions and dotfiles must stay strictly disjoint so Case 1
        // (`<stem> dot <ext>`) can never greedily absorb a word preceding `dot <dotfile>`.
        for dotfile in CODE_LITERAL_DOTFILES {
            assert!(
                !CODE_LITERAL_FILE_EXTENSIONS.contains(dotfile),
                "dotfile `{dotfile}` must not also appear in CODE_LITERAL_FILE_EXTENSIONS"
            );
        }

        // Negative guards: ordinary English uses of "dot" must never be mangled.
        assert_eq!(
            pipe.apply("Connect the dot on the chart"),
            "Connect the dot on the chart"
        );
        assert_eq!(
            pipe.apply("Draw a red dot next to it"),
            "Draw a red dot next to it"
        );
        assert_eq!(
            pipe.apply("This is dot something unknown"),
            "This is dot something unknown"
        );
    }

    #[test]
    fn structured_style_formats_paragraphs_sequential_lists_and_punctuation_without_overfiring() {
        let pipe = DictationTextPipeline::new(true, &[]).with_style(DictationStyle::Structured);

        // Streaming pass capitalizes and expands explicit paragraph breaks without mid-stream list churn.
        assert_eq!(
            pipe.apply("thanks for sending the report new paragraph let's follow up tomorrow"),
            "Thanks for sending the report.\n\nLet's follow up tomorrow"
        );

        // Final pass formats sequential spoken lists cleanly and ensures terminal punctuation.
        assert_eq!(
            pipe.apply_final(
                "Here is the plan first, audit the latency budget second, harden switch to submit and third, run benchmarks"
            ),
            "Here is the plan:\n1. Audit the latency budget.\n2. Harden switch to submit.\n3. Run benchmarks."
        );
        assert_eq!(
            pipe.apply_final(
                "number one check the logs number two restart the worker"
            ),
            "1. Check the logs.\n2. Restart the worker."
        );
        assert_eq!(
            pipe.apply_final("please send the updated timeline before Friday"),
            "Please send the updated timeline before Friday."
        );

        // Multi-paragraph dictation combining sequential lists with "new paragraph" formats each
        // paragraph cleanly instead of letting paragraph breaks disable list formatting.
        assert_eq!(
            pipe.apply_final(
                "First check the logs. Second run the tests. New paragraph looks good to ship."
            ),
            "1. Check the logs.\n2. Run the tests.\n\nLooks good to ship."
        );
        assert_eq!(
            pipe.apply_final(
                "quick status update new paragraph first, audit the latency second, ship the fix"
            ),
            "Quick status update.\n\n1. Audit the latency.\n2. Ship the fix."
        );
        // Negative guard: already-formatted single-newline blocks stay untouched.
        let preformatted = "First line already broken\nSecond line already broken";
        assert_eq!(pipe.apply_final(preformatted), format!("{preformatted}."));

        // Negative guards: single ordinal or possessive "my first ..." must NEVER turn into a list.
        assert_eq!(
            pipe.apply_final("First let's check the deployment logs."),
            "First let's check the deployment logs."
        );
        assert_eq!(
            pipe.apply_final("My first draft took two hours to write."),
            "My first draft took two hours to write."
        );
    }
}
