use std::collections::{HashMap, HashSet};

use shared_types::{ActiveWindowInfo, ContextSnapshot};

const MAX_PROMPT_CHARS: usize = 180;

/// Common English words + UI chrome + programming keywords that should never pollute Whisper's
/// `initial_prompt` or auto-learned personal vocabulary. Kept strictly sorted for `binary_search`.
const STOPWORDS: &[&str] = &[
    "a", "about", "above", "after", "again", "against", "all", "also", "am", "an", "and", "any",
    "are", "as", "async", "at", "await", "back", "be", "because", "been", "before", "being",
    "below", "between", "bool", "both", "break", "but", "by", "can", "cancel", "case", "catch",
    "char", "class", "clear", "click", "close", "come", "const", "continue", "copy", "could",
    "crate", "create", "date", "def", "default", "delete", "did", "do", "does", "doing", "done",
    "down", "during", "each", "edit", "else", "enable", "enabled", "end", "enter", "enum", "error",
    "even", "every", "export", "extends", "false", "few", "file", "files", "final", "find", "first",
    "fn", "for", "from", "full", "func", "function", "further", "get", "give", "go", "good", "got",
    "great", "had", "has", "have", "having", "he", "help", "her", "here", "hers", "herself", "him",
    "himself", "his", "home", "how", "i", "if", "impl", "import", "in", "index", "info", "input",
    "int", "interface", "into", "is", "it", "its", "itself", "just", "keep", "know", "last", "left",
    "let", "like", "line", "list", "little", "live", "load", "local", "log", "long", "look", "made",
    "main", "make", "many", "match", "may", "me", "menu", "message", "might", "mod", "mode",
    "module", "more", "most", "move", "much", "must", "mut", "my", "myself", "name", "need", "new",
    "next", "no", "none", "nor", "not", "note", "now", "null", "of", "off", "ok", "okay", "old",
    "on", "once", "one", "only", "open", "option", "or", "other", "our", "ours", "ourselves", "out",
    "output", "over", "own", "package", "page", "part", "paste", "path", "please", "post",
    "preview", "print", "private", "pub", "public", "put", "read", "ready", "really", "ref",
    "remove", "reply", "reset", "return", "right", "run", "running", "said", "same", "save",
    "saved", "say", "search", "section", "see", "select", "self", "send", "set", "settings", "she",
    "should", "show", "sign", "since", "size", "skip", "so", "some", "something", "sort", "start",
    "state", "static", "status", "still", "stop", "str", "string", "struct", "submit", "such",
    "super", "switch", "system", "tab", "take", "tell", "test", "text", "than", "thank", "thanks",
    "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "thing", "think", "this", "those", "through", "throw", "time", "title", "to", "today", "toggle",
    "too", "top", "trait", "true", "try", "two", "type", "typeof", "under", "undo", "unsafe",
    "until", "up", "update", "use", "used", "user", "using", "value", "var", "very", "view",
    "voice", "void", "want", "was", "watch", "way", "we", "well", "were", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "window", "with", "without", "word", "work",
    "working", "would", "write", "yeah", "yes", "yet", "yield", "you", "your", "yours", "yourself",
    "yourselves",
];

fn is_stopword(lower: &str) -> bool {
    STOPWORDS.binary_search(&lower).is_ok()
}

/// Returns `true` when a term should never be promoted as passive auto-learned jargon
/// (stopwords, common English dictionary words, contractions, spelled-out letters, or hex/numeric noise).
pub fn is_noise_learned_term(term: &str) -> bool {
    let trimmed = term.trim();
    if trimmed.len() < 2 || trimmed.len() > 40 {
        return true;
    }
    if trimmed.contains('\'') || is_spelled_out_letters(trimmed) || looks_like_hex_or_numeric_noise(trimmed) {
        return true;
    }
    // Plain 2-3 letter all-lowercase ASCII words ("ran", "add", "met", "won") are overwhelmingly
    // everyday English words rather than domain jargon; keep acronyms ("GPU", "CLI"), digits
    // ("k8s", "v2"), and capitalized/longer terms ("Qwen", "worktree", "kubectl").
    if trimmed.len() <= 3 && trimmed.chars().all(|c| c.is_ascii_lowercase()) {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    is_stopword(&lower) || dictation_core::is_common_english_word(&lower)
}

fn looks_like_hex_or_numeric_noise(token: &str) -> bool {
    if token.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | ':' | '-' | '_' | '/')) {
        return true;
    }
    // Git SHAs / UUID fragments / long hex strings
    if token.len() >= 7
        && token
            .chars()
            .all(|c| c.is_ascii_hexdigit() || c == '-')
        && token.chars().any(|c| c.is_ascii_digit())
    {
        return true;
    }
    false
}

fn is_spelled_out_letters(token: &str) -> bool {
    if !token.contains('-') {
        return false;
    }
    let parts: Vec<&str> = token.split('-').filter(|p| !p.is_empty()).collect();
    if parts.len() < 2 {
        return false;
    }
    // Reject Whisper spelled-out letters like "c-o-l-i", "M-A", "A-B-C"
    // (every hyphen-separated segment is a single letter).
    parts
        .iter()
        .all(|p| p.len() == 1 && p.chars().all(|c| c.is_ascii_alphabetic()))
}

fn is_code_identifier(token: &str) -> bool {
    if is_spelled_out_letters(token) {
        return false;
    }
    let has_upper_after_first = token
        .chars()
        .skip(1)
        .any(|c| c.is_ascii_uppercase());
    let has_lower = token.chars().any(|c| c.is_ascii_lowercase());
    let has_sep = token.contains('_') || token.contains('-') || token.contains("::");
    (has_upper_after_first && has_lower) || (has_sep && token.chars().any(|c| c.is_alphabetic()))
}

fn is_acronym(token: &str) -> bool {
    let len = token.len();
    (2..=8).contains(&len)
        && token.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        && token.chars().any(|c| c.is_ascii_uppercase())
}

fn clean_candidate_token(raw: &str) -> Option<&str> {
    let trimmed = raw.trim_matches(|c: char| {
        !c.is_alphanumeric() && c != '_' && c != '-' && c != '\'' && c != '.'
    });
    let trimmed = trimmed.trim_matches(|c: char| matches!(c, '.' | '-' | '_' | '\''));
    if trimmed.len() < 2 || trimmed.len() > 32 {
        return None;
    }
    if trimmed.contains("http") || trimmed.contains("www.") || trimmed.contains("://") {
        return None;
    }
    if looks_like_hex_or_numeric_noise(trimmed) || is_spelled_out_letters(trimmed) {
        return None;
    }
    if !trimmed.chars().any(|c| c.is_alphabetic()) {
        return None;
    }
    Some(trimmed)
}

fn ingest_scored_terms(
    scores: &mut HashMap<String, (String, f32)>,
    text: &str,
    source_boost: f32,
) {
    // Bound scan so massive AX dumps stay sub-millisecond.
    let bounded = if text.len() > 6_000 {
        let mut end = 6_000;
        while !text.is_char_boundary(end) && end > 0 {
            end -= 1;
        }
        &text[..end]
    } else {
        text
    };

    for (idx, raw) in bounded
        .split(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';' | '"' | '`' | '|'
                        | '/' | '\\' | '·' | '—'
                )
        })
        .enumerate()
    {
        let Some(tok) = clean_candidate_token(raw) else {
            continue;
        };
        // Skip dotted file extensions / version fragments like "foo.rs" unless stem is useful
        let tok = if let Some((stem, ext)) = tok.rsplit_once('.') {
            if stem.len() >= 3
                && ext.len() <= 4
                && ext.chars().all(|c| c.is_ascii_alphanumeric())
            {
                stem
            } else {
                continue;
            }
        } else {
            tok
        };
        let lower = tok.to_ascii_lowercase();
        if lower.len() < 2 || is_stopword(&lower) {
            continue;
        }

        let base_score = if is_code_identifier(tok) {
            3.2
        } else if is_acronym(tok) {
            2.8
        } else if tok.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && tok.chars().skip(1).any(|c| c.is_ascii_lowercase())
            && tok.len() >= 3
            && !dictation_core::is_common_english_word(&lower)
        {
            // Proper noun / capitalized brand (never plain Title-Case English words from tab titles)
            if idx == 0 { 1.4 } else { 2.0 }
        } else {
            // Skip plain lowercase common words from screen dumps to keep signal crisp.
            continue;
        };

        let add = base_score * source_boost;
        scores
            .entry(lower)
            .and_modify(|(display, s)| {
                *s += add.min(2.0);
                // Prefer CamelCase / acronym casing over all-lowercase
                if is_code_identifier(tok) && !is_code_identifier(display) {
                    *display = tok.to_string();
                }
            })
            .or_insert_with(|| (tok.to_string(), add));
    }
}

fn finalize_scored_terms(scores: HashMap<String, (String, f32)>, max_terms: usize) -> Vec<String> {
    let mut ranked: Vec<(String, f32)> = scores.into_values().collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked.into_iter().take(max_terms).map(|(t, _)| t).collect()
}

/// Extracts high-signal domain terms (code identifiers, acronyms, product/proper names) from the
/// active `ContextSnapshot`. Returns an empty list if no snapshot is available or it is redacted.
pub fn extract_screen_terms(snapshot: Option<&ContextSnapshot>, max_terms: usize) -> Vec<String> {
    let Some(snap) = snapshot else {
        return Vec::new();
    };
    if snap.redacted || max_terms == 0 {
        return Vec::new();
    }

    let mut scores: HashMap<String, (String, f32)> = HashMap::new();
    if let Some(label) = snap.window.context_label.as_deref() {
        if !label.trim().is_empty() {
            ingest_scored_terms(&mut scores, label, 1.6);
        }
    }
    if !snap.window.window_title.trim().is_empty() {
        ingest_scored_terms(&mut scores, &snap.window.window_title, 1.5);
    }
    if !snap.combined_text.trim().is_empty() {
        ingest_scored_terms(&mut scores, &snap.combined_text, 1.0);
    }

    finalize_scored_terms(scores, max_terms)
}

/// Extracts high-signal workspace/repo/thread/file terms from the live focused window metadata
/// (`context_label` and `window_title`) so `use_screen_context_prompt` still feeds domain terms
/// into Whisper even when periodic screen Watching is turned off.
pub fn extract_window_terms(window: Option<&ActiveWindowInfo>, max_terms: usize) -> Vec<String> {
    let Some(win) = window else {
        return Vec::new();
    };
    if max_terms == 0 {
        return Vec::new();
    }
    let app_lower = win.app_name.to_ascii_lowercase();
    if ["1password", "keychain", "bitwarden", "lastpass", "dashlane", "keepass"]
        .iter()
        .any(|s| app_lower.contains(s))
    {
        return Vec::new();
    }

    let mut scores: HashMap<String, (String, f32)> = HashMap::new();
    if let Some(label) = win.context_label.as_deref() {
        if !label.trim().is_empty() {
            ingest_scored_terms(&mut scores, label, 1.6);
        }
    }
    if !win.window_title.trim().is_empty() {
        ingest_scored_terms(&mut scores, &win.window_title, 1.3);
    }
    finalize_scored_terms(scores, max_terms)
}

/// Extracts uncommon/technical/proper terms from a finalized high-confidence transcript
/// so the user's personal vocabulary grows automatically with usage.
pub fn extract_rare_spoken_terms(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    let mut prev_ended_sentence = true;
    for raw in text.split_whitespace() {
        let is_sentence_start = prev_ended_sentence;
        prev_ended_sentence = raw.ends_with(['.', '?', '!']);
        let Some(tok) = clean_candidate_token(raw) else {
            continue;
        };
        if tok.contains('.') || tok.contains('\'') {
            continue;
        }
        let lower = tok.to_ascii_lowercase();
        if lower.len() < 3 || is_stopword(&lower) {
            continue;
        }

        let is_interesting = is_code_identifier(tok)
            || is_acronym(tok)
            || (!is_sentence_start
                && !dictation_core::is_common_english_word(&lower)
                && tok.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                && tok.chars().skip(1).any(|c| c.is_ascii_lowercase()));

        if is_interesting && seen.insert(lower) {
            out.push(tok.to_string());
        }
    }

    out
}

/// Extracts words introduced or corrected when a user manually edits a dictated transcript
/// via the inline Fix control, so those target terms are immediately added to personal vocabulary.
///
/// Compares token **frequencies** (not just set membership) so fixing one misheard occurrence of
/// a term that already appeared correctly elsewhere in the same utterance (e.g. `"Goodlam ...
/// GitLab"` -> `"Gitlab ... GitLab"`) still promotes the term — preferring the richest casing
/// present in `corrected_text` (`"GitLab"`). Also captures explicit CamelCase/acronym casing
/// fixes (`"gitlab"` -> `"GitLab"`, `"gpu"` -> `"GPU"`).
pub fn extract_correction_new_terms(raw_text: &str, corrected_text: &str) -> Vec<String> {
    let mut raw_counts: HashMap<String, usize> = HashMap::new();
    let mut raw_exact: HashSet<&str> = HashSet::new();
    for raw in raw_text.split_whitespace() {
        if let Some(tok) = clean_candidate_token(raw) {
            *raw_counts.entry(tok.to_ascii_lowercase()).or_insert(0) += 1;
            raw_exact.insert(tok);
        }
    }

    let mut corrected_counts: HashMap<String, usize> = HashMap::new();
    let mut best_form: HashMap<String, &str> = HashMap::new();
    let mut ordered_lowers: Vec<String> = Vec::new();
    for raw in corrected_text.split_whitespace() {
        let Some(tok) = clean_candidate_token(raw) else {
            continue;
        };
        let lower = tok.to_ascii_lowercase();
        let entry = corrected_counts.entry(lower.clone()).or_insert(0);
        if *entry == 0 {
            ordered_lowers.push(lower.clone());
        }
        *entry += 1;
        best_form
            .entry(lower)
            .and_modify(|prev| {
                let prev_up = prev.chars().filter(|c| c.is_ascii_uppercase()).count();
                let curr_up = tok.chars().filter(|c| c.is_ascii_uppercase()).count();
                if curr_up > prev_up {
                    *prev = tok;
                }
            })
            .or_insert(tok);
    }

    let mut added = Vec::new();
    for lower in ordered_lowers {
        if lower.len() < 2 {
            continue;
        }
        let tok = best_form[&lower];
        if is_noise_learned_term(tok)
            || dictation_core::is_missing_space_edit_typo(tok, raw_text, corrected_text)
        {
            continue;
        }
        let raw_n = raw_counts.get(&lower).copied().unwrap_or(0);
        let corr_n = corrected_counts.get(&lower).copied().unwrap_or(0);
        let has_distinctive_casing = tok.chars().skip(1).any(|c| c.is_ascii_uppercase());
        let casing_upgraded = has_distinctive_casing && !raw_exact.contains(tok);
        if corr_n > raw_n || casing_upgraded {
            added.push(tok.to_string());
        }
    }
    added
}

/// Extracts words that existed in `raw_text` but were removed in `corrected_text` so misheard
/// hallucinations (e.g. `"ParcTree"` -> `"worktree"`) can be purged from auto-learned vocabulary.
pub fn extract_removed_misheard_terms(raw_text: &str, corrected_text: &str) -> Vec<String> {
    let corrected_words: HashSet<String> = corrected_text
        .split_whitespace()
        .filter_map(clean_candidate_token)
        .map(|w| w.to_ascii_lowercase())
        .collect();

    let mut removed = Vec::new();
    let mut seen = HashSet::new();
    for raw in raw_text.split_whitespace() {
        let Some(tok) = clean_candidate_token(raw) else {
            continue;
        };
        let lower = tok.to_ascii_lowercase();
        if lower.len() < 2 || is_stopword(&lower) || corrected_words.contains(&lower) {
            continue;
        }
        if seen.insert(lower) {
            removed.push(tok.to_string());
        }
    }
    removed
}

/// Builds a concise (<= 180-char) natural-style `initial_prompt` for Whisper combining:
/// 1. User-pinned personal vocabulary (`custom_vocabulary`)
/// 2. Active on-screen domain terms (`screen_terms`)
/// 3. Top auto-learned terms from past high-confidence dictations (`learned_vocab`)
///
/// Returns `None` when no terms are available so Whisper runs with `no_context = true`.
pub fn build_whisper_initial_prompt(
    pinned_vocab: &[String],
    learned_vocab: &[String],
    screen_terms: &[String],
) -> Option<String> {
    let mut chosen: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    // Interleave priority: pinned user words -> active screen terms -> auto-learned history.
    let mut push_terms = |items: &[String], limit: usize, allow_raw: bool| {
        let mut count = 0usize;
        for raw in items {
            if count >= limit {
                break;
            }
            let trimmed = raw.trim();
            if trimmed.len() < 2 || trimmed.len() > 40 {
                continue;
            }
            if !allow_raw && (is_spelled_out_letters(trimmed) || trimmed.contains('\'')) {
                continue;
            }
            let key = trimmed.to_ascii_lowercase();
            if seen.insert(key) {
                chosen.push(trimmed.to_string());
                count += 1;
            }
        }
    };

    push_terms(pinned_vocab, 8, true);
    push_terms(screen_terms, 8, false);
    push_terms(learned_vocab, 6, false);

    if chosen.is_empty() {
        return None;
    }

    // Natural prose framing reduces Whisper's tendency to echo a raw keyword list on silent clips.
    let prefix = "Context terms: ";
    let mut prompt = String::with_capacity(MAX_PROMPT_CHARS);
    prompt.push_str(prefix);

    let mut added_any = false;
    for term in chosen {
        let sep = if added_any { ", " } else { "" };
        // Leave 1 char for trailing period.
        if prompt.chars().count() + sep.len() + term.chars().count() + 1 > MAX_PROMPT_CHARS {
            break;
        }
        prompt.push_str(sep);
        prompt.push_str(&term);
        added_any = true;
    }

    if !added_any {
        return None;
    }
    prompt.push('.');
    Some(prompt)
}

/// Maps an application name / bundle ID into a privacy-safe coarse domain category
/// so `manifest.jsonl` retains useful domain metadata without storing sensitive titles or URLs.
pub fn classify_app_category(app_name: &str, bundle_id: Option<&str>) -> &'static str {
    let app = app_name.to_ascii_lowercase();
    let bundle = bundle_id.unwrap_or("").to_ascii_lowercase();
    let combined = format!("{app} {bundle}");

    if [
        "code", "cursor", "zed", "xcode", "intellij", "pycharm", "webstorm", "goland", "clion",
        "rustrover", "neovim", "vim", "sublime", "antigravity", "orca",
    ]
    .iter()
    .any(|k| combined.contains(k))
    {
        return "code";
    }
    if ["terminal", "iterm", "warp", "alacritty", "kitty", "ghostty", "wezterm"]
        .iter()
        .any(|k| combined.contains(k))
    {
        return "terminal";
    }
    if ["slack", "discord", "messages", "teams", "zoom", "telegram", "whatsapp", "signal"]
        .iter()
        .any(|k| combined.contains(k))
    {
        return "chat";
    }
    if ["mail", "outlook", "superhuman", "spark", "mimestream"]
        .iter()
        .any(|k| combined.contains(k))
    {
        return "email";
    }
    if ["chrome", "safari", "firefox", "arc", "brave", "edge", "dia", "zen"]
        .iter()
        .any(|k| combined.contains(k))
    {
        return "browser";
    }
    if ["notion", "obsidian", "notes", "linear", "figma", "pages", "word", "docs"]
        .iter()
        .any(|k| combined.contains(k))
    {
        return "docs";
    }
    "other"
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use shared_types::ActiveWindowInfo;
    use uuid::Uuid;

    fn make_snapshot(title: &str, body: &str, redacted: bool) -> ContextSnapshot {
        ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: Utc::now(),
            window: ActiveWindowInfo {
                app_name: "VS Code".to_string(),
                window_title: title.to_string(),
                ..Default::default()
            },
            ax_text: None,
            ocr_text: None,
            combined_text: body.to_string(),
            image_hash: None,
            screenshot_path: None,
            screenshot_thumb_base64: None,
            screenshot_mime: None,
            screenshot_width: None,
            screenshot_height: None,
            recent_transcripts: Vec::new(),
            redacted,
            redaction_reason: None,
            watcher_summary: None,
        }
    }

    #[test]
    fn screen_term_extraction_picks_code_acronyms_and_skips_redacted() {
        let snap = make_snapshot(
            "live_dictation.rs — computer-hud",
            "fn run() { LiveDictationEngine uses whisper_rs and Tauri IPC with HUD https://example.com/a1b2c3d4 }",
            false,
        );
        let terms = extract_screen_terms(Some(&snap), 8);
        assert!(terms.iter().any(|t| t == "LiveDictationEngine"));
        assert!(terms.iter().any(|t| t == "whisper_rs"));
        assert!(terms.iter().any(|t| t == "Tauri"));
        assert!(!terms.iter().any(|t| t.contains("http") || t == "a1b2c3d4"));

        let redacted = make_snapshot("1Password", "SecretVaultToken", true);
        assert!(extract_screen_terms(Some(&redacted), 8).is_empty());
    }

    #[test]
    fn rare_spoken_terms_capture_jargon_and_skip_sentence_initial_common_words() {
        let terms = extract_rare_spoken_terms(
            "Today we deployed Kubernetes and LiveDictationEngine with Tauri, spelled c-o-l-i M-A.",
        );
        assert!(terms.iter().any(|t| t == "Kubernetes"));
        assert!(terms.iter().any(|t| t == "LiveDictationEngine"));
        assert!(terms.iter().any(|t| t == "Tauri"));
        assert!(!terms.iter().any(|t| t == "Today"));
        assert!(!terms.iter().any(|t| t == "c-o-l-i" || t == "M-A"));
    }

    #[test]
    fn correction_new_terms_extracts_only_newly_introduced_words() {
        let added = extract_correction_new_terms(
            "update the cube cuddle config",
            "update the kubectl config",
        );
        assert_eq!(added, vec!["kubectl".to_string()]);

        // Common everyday English typo fixes must never pollute learned-vocab.json.
        assert!(extract_correction_new_terms(
            "I just read it. Did I do anything?",
            "I just ran it. Did I do anything?",
        )
        .is_empty());

        // Mixed edit keeps rare/domain terms ("worktree", "Qwen") while skipping common words ("add").
        assert_eq!(
            extract_correction_new_terms(
                "What does this work for you?",
                "What does this worktree add?",
            ),
            vec!["worktree".to_string()]
        );
        assert_eq!(
            extract_correction_new_terms(
                "I'm talking about the Quan 2.5.",
                "I'm talking about the Qwen 2.5.",
            ),
            vec!["Qwen".to_string()]
        );
        // Uppercase acronyms and alphanumeric short tokens still pass.
        assert_eq!(
            extract_correction_new_terms("check the cpu on kate", "check the GPU on k8s"),
            vec!["GPU".to_string(), "k8s".to_string()]
        );
        // Fixing one misheard occurrence of a term that already appeared correctly in another
        // sentence of the same utterance still promotes the term (preferring CamelCase "GitLab").
        assert_eq!(
            extract_correction_new_terms(
                "So we're able to run a DD Ray job in Goodlam. I thought this didn't work in GitLab.",
                "So we're able to run a DD Ray job in Gitlab. I thought this didn't work in GitLab.",
            ),
            vec!["GitLab".to_string()]
        );
        // Explicit CamelCase / acronym casing upgrade is also learned.
        assert_eq!(
            extract_correction_new_terms("deploy to gitlab", "deploy to GitLab"),
            vec!["GitLab".to_string()]
        );
    }

    #[test]
    fn initial_prompt_respects_char_budget_and_deduplicates() {
        let pinned = vec!["kubectl".to_string(), "Tauri".to_string()];
        let screen = vec!["tauri".to_string(), "LiveDictationEngine".to_string()];
        let learned = vec!["Antigravity".to_string(), "WhisperState".to_string()];

        let prompt = build_whisper_initial_prompt(&pinned, &learned, &screen).unwrap();
        assert!(prompt.len() <= MAX_PROMPT_CHARS);
        assert!(prompt.contains("kubectl"));
        assert!(prompt.contains("LiveDictationEngine"));
        assert!(prompt.contains("Antigravity"));
        assert_eq!(prompt.to_ascii_lowercase().matches("tauri").count(), 1);
    }

    #[test]
    fn window_terms_extract_live_context_label_without_watching_and_skip_password_managers() {
        let win = ActiveWindowInfo {
            app_name: "Orca".to_string(),
            window_title: "● Orca".to_string(),
            context_label: Some(
                "computer-hud / main · ContextRouter & Voice-to-Text".to_string(),
            ),
            ..Default::default()
        };
        let terms = extract_window_terms(Some(&win), 8);
        assert!(terms.iter().any(|t| t == "computer-hud"));
        assert!(terms.iter().any(|t| t == "ContextRouter"));
        assert!(terms.iter().any(|t| t == "Voice-to-Text"));

        let blocked = ActiveWindowInfo {
            app_name: "1Password".to_string(),
            window_title: "VaultSecretToken".to_string(),
            ..Default::default()
        };
        assert!(extract_window_terms(Some(&blocked), 8).is_empty());
    }

    #[test]
    fn app_category_maps_known_apps_without_leaking_titles() {
        assert_eq!(classify_app_category("Visual Studio Code", None), "code");
        assert_eq!(classify_app_category("Slack", Some("com.tinyspeck.slackmacgap")), "chat");
        assert_eq!(classify_app_category("Ghostty", None), "terminal");
        assert_eq!(classify_app_category("Google Chrome", None), "browser");
        assert_eq!(classify_app_category("Unknown App", None), "other");
    }

    #[test]
    fn stopwords_table_is_strictly_sorted() {
        for pair in STOPWORDS.windows(2) {
            assert!(
                pair[0] < pair[1],
                "STOPWORDS out of order or duplicate: {:?} >= {:?}",
                pair[0],
                pair[1]
            );
        }
        assert!(is_stopword("async"));
        assert!(is_stopword("yield"));
        assert!(!is_stopword("kubernetes"));
    }

    #[test]
    fn common_title_case_english_words_are_excluded_and_misheard_terms_detected() {
        let win = ActiveWindowInfo {
            app_name: "Orca".to_string(),
            window_title: "● Orca".to_string(),
            context_label: Some("computer-hud / main · Mobile Voice Feature Audit".to_string()),
            ..Default::default()
        };
        let terms = extract_window_terms(Some(&win), 8);
        assert!(terms.iter().any(|t| t == "computer-hud"));
        assert!(!terms.iter().any(|t| t == "Mobile"));
        assert!(!terms.iter().any(|t| t == "Feature"));
        assert!(!terms.iter().any(|t| t == "Audit"));

        let rare = extract_rare_spoken_terms("We checked Data, Maybe, Sorry, and Kubernetes.");
        assert!(rare.iter().any(|t| t == "Kubernetes"));
        assert!(!rare.iter().any(|t| matches!(t.as_str(), "Data" | "Maybe" | "Sorry")));

        assert!(is_noise_learned_term("data"));
        assert!(is_noise_learned_term("works"));
        assert!(is_noise_learned_term("c-o-l-i"));
        assert!(is_noise_learned_term("I'm"));
        assert!(!is_noise_learned_term("Kubernetes"));
        assert!(!is_noise_learned_term("Orca"));

        let removed = extract_removed_misheard_terms(
            "Let's commit all of the current changes in the ParcTree.",
            "Let's commit all of the current changes in the worktree.",
        );
        assert_eq!(removed, vec!["ParcTree".to_string()]);

        // Missing-space typos from inline card edits must never enter auto-learned vocabulary,
        // while real technical compounds introduced by edits still promote immediately.
        let typo_terms = extract_correction_new_terms(
            "Let's come in and push the current changes.",
            "Let's commitand push the current changes.",
        );
        assert!(!typo_terms.iter().any(|t| t.eq_ignore_ascii_case("commitand")));

        let real_terms = extract_correction_new_terms(
            "Open the work tree in Type Script.",
            "Open the worktree in TypeScript.",
        );
        assert!(real_terms.iter().any(|t| t == "worktree"));
        assert!(real_terms.iter().any(|t| t == "TypeScript"));
    }
}
