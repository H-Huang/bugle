//! Pure-Rust decoder-level phrase/hotword biasing (shallow fusion) for BPE TDT/RNN-T models
//! such as NVIDIA Parakeet TDT.
//!
//! # Architecture
//! - **Shortest-path BPE encoding** ([`BpeTokenizer`]): converts canonical hotwords (user-pinned
//!   custom vocabulary, auto-learned personal terms, Adaptive User Profile terms, and active
//!   window/screen terms) into exact model BPE token sequences once per hotword-list change.
//! - **Aho-Corasick prefix trie** ([`ContextBiasTrie`]): compiles those token sequences into a
//!   flat, allocation-free state machine with failure links so overlapping prefixes and partial
//!   false starts transition cleanly in nanoseconds per emitted token.
//! - **Acoustically-gated depth-scaled biasing**:
//!   1. **Blank non-override invariant**: if the raw acoustic argmax is `<blk>`, biasing is skipped
//!      entirely. This guarantees zero silence hallucinations and preserves TDT frame durations.
//!   2. **Conservative depth-0 gating**: 1-character lowercase word-initial pieces (e.g. `" m"`,
//!      `" b"`, `" s"`) receive `0.0` root boost so normal English words are never distorted; once
//!      emitted, their depth `>= 1` continuation pieces (e.g. `"ug"` -> `"le"`, `"C"` -> `"P"`)
//!      receive stronger conditional boosts.
//!   3. **Acoustic margin ceiling**: any candidate whose raw logit trails the raw best non-blank
//!      logit by more than `max_acoustic_gap` is ignored, preventing unrelated speech from being
//!      forced into a hotword.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::text_pipeline::{extract_canonical_terms, is_common_english_word};

/// Default upper bound on distinct hotwords compiled into the trie to keep per-frame biasing
/// negligible (~nanoseconds) and avoid diluting precision across hundreds of unrelated words.
pub const DEFAULT_MAX_BIAS_TERMS: usize = 48;

/// Tunable shallow-fusion biasing weights and acoustic safety margins.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContextBiasConfig {
    /// Small depth-0 boost for 1-character uppercase word-initial pieces (e.g. `" M"` in `"MCP"`).
    /// Lowercase 1-character prefixes always receive `0.0` at depth 0.
    pub root_upper_1char_boost: f32,
    /// Minimum depth-0 boost for multi-character word-initial pieces (`>= 2` non-space chars).
    pub root_multi_min_boost: f32,
    /// Maximum depth-0 boost for long/distinctive multi-character word-initial pieces (`>= 4` chars)
    /// or complete single-token technical words.
    pub root_multi_max_boost: f32,
    /// Depth-1 continuation boost (first subword after matching a word-initial prefix,
    /// e.g. `"C"` after `" M"` in `"MCP"` or `"ug"` after `" B"` in `"Bugle"`).
    pub continuation_boost: f32,
    /// Depth `>= 2` continuation boost (deep inside a multi-subword hotword,
    /// e.g. `"P"` after `" M","C"` or `"le"` after `" B","ug"`).
    pub deep_continuation_boost: f32,
    /// Small preference for canonical casing over auto-generated lowercase/sentence-case variants.
    pub canonical_case_bonus: f32,
    /// Maximum allowed raw logit deficit (`raw_best_non_blank - raw_candidate`) for a candidate
    /// to be eligible for biasing.
    pub max_acoustic_gap: f32,
}

impl Default for ContextBiasConfig {
    fn default() -> Self {
        // Calibrated to Parakeet TDT's empirical logit scale (~50-85 logit range):
        // confident everyday words lead runner-ups by ~7.5-12.0+ logits, whereas acoustically
        // confused hotword continuations typically trail by ~0.5-5.8 logits.
        Self {
            root_upper_1char_boost: 0.85,
            root_multi_min_boost: 0.90,
            root_multi_max_boost: 1.80,
            continuation_boost: 4.50,
            deep_continuation_boost: 5.75,
            canonical_case_bonus: 0.35,
            max_acoustic_gap: 6.50,
        }
    }
}

/// Shortest-path BPE tokenizer built directly from a model's decoded `vocab.txt` pieces
/// (where SentencePiece `\u{2581}` has already been normalized to `" "`).
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab_size: usize,
    blank_idx: usize,
    tokens: Vec<String>,
    piece_to_id: HashMap<String, usize>,
    max_piece_bytes: usize,
}

impl BpeTokenizer {
    /// Builds a BPE tokenizer from the decoded vocabulary table and `<blk>` index.
    pub fn new(tokens: Vec<String>, blank_idx: usize) -> Self {
        let vocab_size = tokens.len();
        let mut piece_to_id = HashMap::with_capacity(vocab_size);
        let mut max_piece_bytes = 0usize;

        for (id, piece) in tokens.iter().enumerate() {
            if id == blank_idx || piece.is_empty() || is_special_vocab_token(piece) {
                continue;
            }
            max_piece_bytes = max_piece_bytes.max(piece.len());
            // Keep lowest token ID when duplicate strings exist (higher BPE merge frequency).
            piece_to_id.entry(piece.clone()).or_insert(id);
        }

        Self {
            vocab_size,
            blank_idx,
            tokens,
            piece_to_id,
            max_piece_bytes,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn blank_idx(&self) -> usize {
        self.blank_idx
    }

    pub fn token_str(&self, id: usize) -> &str {
        self.tokens.get(id).map(String::as_str).unwrap_or("")
    }

    /// Encodes `text` into the shortest BPE token sequence (tie-breaking by lowest sum of token
    /// IDs, which favors earlier/more-frequent BPE merges). Returns `None` if any character span
    /// cannot be covered by the vocabulary.
    pub fn encode(&self, text: &str) -> Option<Vec<usize>> {
        if text.is_empty() {
            return Some(Vec::new());
        }
        let n = text.len();
        // dp[pos] = Some((token_count, id_sum, prev_pos, token_id))
        let mut dp: Vec<Option<(usize, usize, usize, usize)>> = vec![None; n + 1];
        dp[0] = Some((0, 0, 0, 0));

        for start in 0..n {
            if !text.is_char_boundary(start) {
                continue;
            }
            let Some((cur_cnt, cur_sum, _, _)) = dp[start] else {
                continue;
            };
            let max_end = (start + self.max_piece_bytes).min(n);
            for end in (start + 1)..=max_end {
                if !text.is_char_boundary(end) {
                    continue;
                }
                let slice = &text[start..end];
                if let Some(&tok_id) = self.piece_to_id.get(slice) {
                    let cand = (cur_cnt + 1, cur_sum + tok_id, start, tok_id);
                    let better = match dp[end] {
                        None => true,
                        Some((best_cnt, best_sum, _, _)) => {
                            (cand.0, cand.1) < (best_cnt, best_sum)
                        }
                    };
                    if better {
                        dp[end] = Some(cand);
                    }
                }
            }
        }

        dp[n]?;
        let mut out = Vec::new();
        let mut pos = n;
        while pos > 0 {
            let (_, _, prev, tok_id) = dp[pos]?;
            out.push(tok_id);
            pos = prev;
        }
        out.reverse();
        Some(out)
    }

    /// Greedy left-to-right longest-piece BPE tokenization.
    /// Used alongside shortest-path [`Self::encode`] when equal-length BPE segmentations exist
    /// (e.g. `[" an", "t", ...]` vs `[" a", "nt", ...]`) so the trie covers both natural model
    /// paths without hardcoding any word-specific rules.
    pub fn encode_greedy_longest(&self, text: &str) -> Option<Vec<usize>> {
        if text.is_empty() {
            return Some(Vec::new());
        }
        let n = text.len();
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < n {
            let max_end = (pos + self.max_piece_bytes).min(n);
            let mut matched = None;
            for end in ((pos + 1)..=max_end).rev() {
                if !text.is_char_boundary(end) {
                    continue;
                }
                if let Some(&tok_id) = self.piece_to_id.get(&text[pos..end]) {
                    matched = Some((end, tok_id));
                    break;
                }
            }
            let (next_pos, tok_id) = matched?;
            out.push(tok_id);
            pos = next_pos;
        }
        Some(out)
    }

    /// Returns 1 or 2 natural BPE tokenizations for `text`: shortest-path DP first, plus greedy
    /// longest-prefix if it produces a distinct sequence of comparable length (`<= dp.len() + 1`).
    pub fn encode_variants(&self, text: &str) -> Vec<Vec<usize>> {
        let mut out = Vec::with_capacity(2);
        let Some(dp) = self.encode(text) else {
            return out;
        };
        let dp_len = dp.len();
        out.push(dp);
        if let Some(greedy) = self.encode_greedy_longest(text) {
            if !greedy.is_empty() && greedy.len() <= dp_len + 1 && greedy != out[0] {
                out.push(greedy);
            }
        }
        out
    }
}

fn is_special_vocab_token(piece: &str) -> bool {
    piece.starts_with('<') && piece.ends_with('>') && piece.len() >= 3
}

/// Extracts clean, deduplicated hotword terms from an optional `initial_prompt` (e.g.
/// `"Context terms: Bugle, Orca, MCP."`) and explicit `custom_vocabulary` entries (`Term = alias`
/// or `Term`).
///
/// Safeguards:
/// - Rejects long conversational sentences (`> 3` words or `> 36` chars) so rolling call-transcript
///   prompts are never treated as single hotwords.
/// - Filters out common English words (unless ALL-CAPS acronym like `PR`/`AI`/`MCP` or CamelCase
///   like `macOS`/`LoRA`) and `< 3`-char lowercase fragments.
pub fn extract_context_bias_terms(
    initial_prompt: Option<&str>,
    custom_vocabulary: &[String],
    max_terms: usize,
) -> Vec<String> {
    if max_terms == 0 {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let mut push_term = |raw: &str| {
        if out.len() >= max_terms {
            return;
        }
        let cleaned = clean_bias_term(raw);
        if cleaned.is_empty() || !is_eligible_bias_term(&cleaned) {
            return;
        }
        let key = cleaned.to_ascii_lowercase();
        if seen.insert(key) {
            out.push(cleaned);
        }
    };

    // 1. User-pinned custom vocabulary takes highest priority.
    for term in extract_canonical_terms(custom_vocabulary) {
        push_term(&term);
    }

    // 2. Structured prompt terms (e.g. "Context terms: Term1, Term2, Term3.") or explicit
    //    comma-separated hotword lists. Rolling conversational prose prompts (e.g. call
    //    transcription's previous transcript sentences without a "Context terms:" header) are
    //    ignored so random comma clauses (", yeah totally,") never pollute the trie or thrash
    //    `cached_bias`.
    if let Some(prompt) = initial_prompt {
        let trimmed = prompt.trim();
        if !trimmed.is_empty() {
            let (body, has_explicit_prefix) = strip_context_terms_prefix(trimmed);
            if has_explicit_prefix || !looks_like_conversational_prose(body) {
                for segment in body.split([',', ';', '\n']) {
                    push_term(segment);
                }
            }
        }
    }

    out
}

fn strip_context_terms_prefix(s: &str) -> (&str, bool) {
    const PREFIX: &str = "context terms:";
    if s.len() >= PREFIX.len()
        && s.is_char_boundary(PREFIX.len())
        && s[..PREFIX.len()].eq_ignore_ascii_case(PREFIX)
    {
        (s[PREFIX.len()..].trim_start(), true)
    } else {
        (s, false)
    }
}

/// Detects free-form conversational prose (such as a rolling call transcript passed as
/// `initial_prompt`) so unprefixed prose sentences are never split on commas into bogus hotwords.
fn looks_like_conversational_prose(body: &str) -> bool {
    if body.contains(". ") || body.contains("? ") || body.contains("! ") {
        return true;
    }
    body.split([',', ';', '\n'])
        .any(|seg| seg.split_whitespace().count() >= 5)
}

fn clean_bias_term(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_matches(['"', '\'', '`', '(', ')', '[', ']'])
        .trim_end_matches(['.', '!', '?', ':', ';', ',']);
    // Collapse internal whitespace runs to a single ASCII space.
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_all_caps_acronym(term: &str) -> bool {
    let mut upper_alpha = 0usize;
    for ch in term.chars() {
        if ch.is_ascii_lowercase() {
            return false;
        }
        if ch.is_ascii_uppercase() {
            upper_alpha += 1;
        } else if !ch.is_ascii_digit() {
            return false;
        }
    }
    (2..=8).contains(&upper_alpha)
}

fn has_internal_uppercase(term: &str) -> bool {
    let mut chars = term.chars();
    let Some(_) = chars.next() else {
        return false;
    };
    chars.any(|c| c.is_ascii_uppercase()) && term.chars().any(|c| c.is_ascii_lowercase())
}

fn is_eligible_bias_term(term: &str) -> bool {
    if term.is_empty() || term.len() > 36 {
        return false;
    }
    if !term.chars().any(|c| c.is_ascii_alphanumeric()) {
        return false;
    }
    let words: Vec<&str> = term.split_whitespace().collect();
    if words.is_empty() || words.len() > 3 {
        return false;
    }
    if words.len() == 1 {
        let w = words[0];
        let is_acronym = is_all_caps_acronym(w);
        let is_camel = has_internal_uppercase(w);
        if is_acronym || is_camel {
            return true;
        }
        let alpha_len = w.chars().filter(|c| c.is_ascii_alphanumeric()).count();
        if alpha_len < 3 {
            return false;
        }
        let lower = w.to_ascii_lowercase();
        if is_common_english_word(&lower) {
            return false;
        }
        true
    } else {
        // Multi-word phrase (2-3 words): accept Title-Case proper noun phrases (e.g. "Smart Turn",
        // "Ghost Cursor", "Voice Type") or phrases containing at least one acronym, CamelCase, or
        // non-common word so plain conversational snippets ("and then we") are never added.
        let all_title_case = words
            .iter()
            .all(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()));
        all_title_case
            || words.iter().any(|w| {
                is_all_caps_acronym(w)
                    || has_internal_uppercase(w)
                    || (w.len() >= 4 && !is_common_english_word(&w.to_ascii_lowercase()))
            })
    }
}

#[derive(Debug, Clone)]
struct TrieNode {
    /// Outgoing `(token_id, next_node_idx, edge_boost)` sorted by `token_id`.
    edges: Vec<(usize, usize, f32)>,
    /// Aho-Corasick failure link.
    fail: usize,
    is_terminal: bool,
}

impl TrieNode {
    fn new() -> Self {
        Self {
            edges: Vec::new(),
            fail: 0,
            is_terminal: false,
        }
    }

    fn find_edge(&self, token_id: usize) -> Option<(usize, f32)> {
        self.edges
            .binary_search_by_key(&token_id, |&(tok, _, _)| tok)
            .ok()
            .map(|idx| {
                let (_, next, boost) = self.edges[idx];
                (next, boost)
            })
    }
}

/// Compiled Aho-Corasick token prefix trie for allocation-free TDT shallow-fusion biasing.
#[derive(Debug, Clone)]
pub struct ContextBiasTrie {
    nodes: Vec<TrieNode>,
    blank_idx: usize,
    config: ContextBiasConfig,
    term_count: usize,
}

impl ContextBiasTrie {
    /// Compiles `terms` into a prefix trie with Aho-Corasick failure links using `tokenizer`.
    pub fn build(
        tokenizer: &BpeTokenizer,
        terms: &[String],
        config: ContextBiasConfig,
    ) -> Self {
        let mut trie = Self {
            nodes: vec![TrieNode::new()],
            blank_idx: tokenizer.blank_idx(),
            config,
            term_count: 0,
        };

        for term in terms {
            let mut inserted_any = false;
            for (surface, is_canonical) in surface_variants_for_term(term) {
                for tok_ids in tokenizer.encode_variants(&surface) {
                    if !tok_ids.is_empty() {
                        trie.insert_sequence(tokenizer, &tok_ids, is_canonical);
                        inserted_any = true;
                    }
                }
            }
            if inserted_any {
                trie.term_count += 1;
            }
        }

        trie.build_failure_links();
        trie
    }

    pub fn is_empty(&self) -> bool {
        self.term_count == 0 || self.nodes[0].edges.is_empty()
    }

    pub fn term_count(&self) -> usize {
        self.term_count
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    fn insert_sequence(&mut self, tokenizer: &BpeTokenizer, seq: &[usize], is_canonical: bool) {
        let seq_len = seq.len();
        let mut cur = 0usize;
        for (depth, &tok_id) in seq.iter().enumerate() {
            let boost = edge_boost_for(
                tokenizer.token_str(tok_id),
                depth,
                seq_len,
                is_canonical,
                &self.config,
            );
            let next_node = match self.nodes[cur]
                .edges
                .binary_search_by_key(&tok_id, |&(t, _, _)| t)
            {
                Ok(idx) => {
                    let (_, next, existing_boost) = self.nodes[cur].edges[idx];
                    if boost > existing_boost {
                        self.nodes[cur].edges[idx].2 = boost;
                    }
                    next
                }
                Err(insert_pos) => {
                    let next = self.nodes.len();
                    self.nodes.push(TrieNode::new());
                    self.nodes[cur]
                        .edges
                        .insert(insert_pos, (tok_id, next, boost));
                    next
                }
            };
            cur = next_node;
        }
        self.nodes[cur].is_terminal = true;
    }

    fn build_failure_links(&mut self) {
        let mut queue = VecDeque::new();
        // Depth-1 nodes always fail back to root (0).
        let root_children: Vec<usize> = self.nodes[0].edges.iter().map(|&(_, next, _)| next).collect();
        for child in root_children {
            self.nodes[child].fail = 0;
            queue.push_back(child);
        }

        while let Some(u) = queue.pop_front() {
            let edges = self.nodes[u].edges.clone();
            for (tok_id, v, _) in edges {
                let mut f = self.nodes[u].fail;
                while f != 0 && self.nodes[f].find_edge(tok_id).is_none() {
                    f = self.nodes[f].fail;
                }
                let fail_target = self.nodes[f]
                    .find_edge(tok_id)
                    .map(|(next, _)| next)
                    .unwrap_or(0);
                self.nodes[v].fail = if fail_target == v { 0 } else { fail_target };
                queue.push_back(v);
            }
        }
    }

    /// Returns the maximum boost applicable to `token_id` from `state` (walking failure links up
    /// to root so overlapping prefixes and fresh word starts are both covered).
    #[inline]
    pub fn boost_for(&self, state: usize, token_id: usize) -> f32 {
        if token_id == self.blank_idx || self.is_empty() {
            return 0.0;
        }
        let mut best = 0.0f32;
        let mut cur = state.min(self.nodes.len() - 1);
        loop {
            if let Some((_, b)) = self.nodes[cur].find_edge(token_id) {
                if b > best {
                    best = b;
                }
            }
            if cur == 0 {
                break;
            }
            cur = self.nodes[cur].fail;
        }
        best
    }

    /// Advances the Aho-Corasick state after emitting `token_id`.
    #[inline]
    pub fn next_state(&self, state: usize, token_id: usize) -> usize {
        if token_id == self.blank_idx || self.is_empty() {
            return state;
        }
        let mut cur = state.min(self.nodes.len() - 1);
        loop {
            if let Some((next, _)) = self.nodes[cur].find_edge(token_id) {
                return next;
            }
            if cur == 0 {
                return 0;
            }
            cur = self.nodes[cur].fail;
        }
    }

    /// Selects the (potentially context-biased) token index for a single TDT decoding step and
    /// returns `(selected_token_idx, next_trie_state)`.
    ///
    /// Guarantees:
    /// - If `raw_best_idx == blank_idx`, returns `(blank_idx, state)` immediately (never overrides
    ///   `<blk>` on silence/sustain frames).
    /// - Never considers candidates trailing `raw_best_logit` by more than `config.max_acoustic_gap`.
    /// - Compares `raw_best_idx` fairly with its own trie boost (if any).
    #[inline]
    pub fn select_token(
        &self,
        token_logits: &[f32],
        raw_best_idx: usize,
        raw_best_logit: f32,
        state: usize,
    ) -> (usize, usize) {
        if raw_best_idx == self.blank_idx || self.is_empty() {
            return (raw_best_idx, state);
        }

        let mut best_idx = raw_best_idx;
        let mut best_score = raw_best_logit + self.boost_for(state, raw_best_idx);
        let min_allowed_raw = raw_best_logit - self.config.max_acoustic_gap;

        let mut cur = state.min(self.nodes.len() - 1);
        loop {
            for &(tok_id, _, boost) in &self.nodes[cur].edges {
                if boost <= 0.0 || tok_id == self.blank_idx || tok_id >= token_logits.len() {
                    continue;
                }
                let raw = token_logits[tok_id];
                if raw < min_allowed_raw {
                    continue;
                }
                let scored = raw + boost;
                if scored > best_score {
                    best_score = scored;
                    best_idx = tok_id;
                }
            }
            if cur == 0 {
                break;
            }
            cur = self.nodes[cur].fail;
        }

        let next_state = self.next_state(state, best_idx);
        (best_idx, next_state)
    }
}

/// Generates SentencePiece word-boundary (`" "`-prefixed) surface variants for a canonical term:
/// - Always includes canonical `" " + term` (`is_canonical = true`).
/// - For non-acronym terms, also includes `" " + lowercase` so mid-sentence lowercase prefixes
///   still enter the trie (e.g. `" bugle"` -> `[" b", "ug", "le"]`, `" lora"` -> `[" lo", "ra"]`),
///   and `" " + Capitalized` for lowercase-initial terms (e.g. `" Worktree"` at sentence start).
fn surface_variants_for_term(term: &str) -> Vec<(String, bool)> {
    let mut variants = Vec::with_capacity(3);
    let canonical = format!(" {term}");
    variants.push((canonical.clone(), true));

    let is_single_all_caps = !term.contains(' ') && is_all_caps_acronym(term);
    if !is_single_all_caps {
        let lower = format!(" {}", term.to_ascii_lowercase());
        if lower != canonical {
            variants.push((lower, false));
        }
        // Sentence-initial capitalization for lowercase-leading terms (`worktree` -> `Worktree`,
        // `macOS` -> `MacOS`, `kubectl` -> `Kubectl`).
        let mut chars = term.chars();
        if let Some(first) = chars.next() {
            if first.is_ascii_lowercase() {
                let mut cap = String::with_capacity(term.len() + 1);
                cap.push(' ');
                cap.push(first.to_ascii_uppercase());
                cap.push_str(chars.as_str());
                if cap != canonical {
                    variants.push((cap, false));
                }
            }
        }
    }

    variants
}

fn edge_boost_for(
    piece: &str,
    depth: usize,
    seq_len: usize,
    is_canonical: bool,
    cfg: &ContextBiasConfig,
) -> f32 {
    let case_bonus = if is_canonical {
        cfg.canonical_case_bonus
    } else {
        0.0
    };

    if depth == 0 {
        let trimmed = piece.trim_start_matches(' ');
        let char_count = trimmed.chars().count();
        if char_count == 0 {
            // Bare SentencePiece word-boundary space (" ", e.g. prefix of "Zoom" -> [" ", "Z", "o", "om"]).
            // Never boost bare spaces at root (guard against vacuous `"".chars().all(...) == true`).
            0.0
        } else if char_count == 1 {
            // Never boost 1-char lowercase root tokens (" m", " b", " s", " a") — they prefix
            // thousands of everyday English words. Give only a tiny tie-breaker to 1-char
            // uppercase prefixes (" M", " B", " L") on canonical terms.
            let is_upper = trimmed.chars().all(|c| c.is_ascii_uppercase());
            if is_upper && is_canonical {
                cfg.root_upper_1char_boost
            } else {
                0.0
            }
        } else if seq_len == 1 {
            // Complete single-token rare word (e.g. a dedicated multi-char technical piece).
            cfg.root_multi_max_boost + case_bonus
        } else {
            // Multi-token root prefix (depth 0, seq_len > 1):
            // Single-path greedy TDT decoding cannot backtrack, so boosting a common English word
            // (" work" in "worktree", " smart" in "Smart Turn") or a 2-char lowercase BPE prefix
            // (" or" in "orca", " in" in "inngest", " lo" in "lora") at root hijacks everyday
            // speech (e.g. "for everything" -> "or everything"). Keep the edge with 0.0 boost so
            // natural emission still enters the trie and depth >= 1 rescues the continuation.
            let is_short_lower_prefix =
                char_count <= 2 && trimmed.chars().all(|c| c.is_ascii_lowercase());
            let is_common_prefix = is_common_english_word(&trimmed.to_ascii_lowercase());
            if is_short_lower_prefix || is_common_prefix {
                0.0
            } else {
                // Smoothly scale root boost with prefix specificity: 2 chars -> min, 4+ chars -> max.
                let t = ((char_count.saturating_sub(2)) as f32 / 2.0).clamp(0.0, 1.0);
                let base = cfg.root_multi_min_boost
                    + t * (cfg.root_multi_max_boost - cfg.root_multi_min_boost);
                base + case_bonus * 0.5
            }
        }
    } else if depth == 1 {
        cfg.continuation_boost + case_bonus
    } else {
        cfg.deep_continuation_boost + case_bonus
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tokenizer() -> BpeTokenizer {
        // Minimal realistic SentencePiece-style BPE subset modeled after Parakeet TDT v2.
        let pieces: Vec<String> = vec![
            "<unk>", // 0
            " B",    // 1
            " b",    // 2
            "ug",    // 3
            "le",    // 4
            " M",    // 5
            " m",    // 6
            "C",     // 7
            " C",    // 8
            "P",     // 9
            "T",     // 10
            "V",     // 11
            "y",     // 12
            " work", // 13
            " W",    // 14
            "ork",   // 15
            "t",     // 16
            "ree",   // 17
            " tree", // 18
            "ac",    // 19
            "O",     // 20
            "S",     // 21
            "os",    // 22
            " L",    // 23
            "o",     // 24
            "R",     // 25
            "A",     // 26
            " lo",   // 27
            "ra",    // 28
            " a",    // 29
            "ke",    // 30
            "el",    // 31
            "<blk>", // 32
        ]
        .into_iter()
        .map(String::from)
        .collect();
        BpeTokenizer::new(pieces, 32)
    }

    #[test]
    fn bpe_tokenizer_prefers_shortest_piece_sequence() {
        let tok = sample_tokenizer();
        assert_eq!(tok.encode(" Bugle"), Some(vec![1, 3, 4]));
        assert_eq!(tok.encode(" bugle"), Some(vec![2, 3, 4]));
        assert_eq!(tok.encode(" MCP"), Some(vec![5, 7, 9]));
        assert_eq!(tok.encode(" worktree"), Some(vec![13, 16, 17]));
        assert_eq!(tok.encode(" macOS"), Some(vec![6, 19, 20, 21]));
        assert_eq!(tok.encode(" LoRA"), Some(vec![23, 24, 25, 26]));
        assert_eq!(tok.encode(" lora"), Some(vec![27, 28]));
        // Unrepresentable character gracefully returns None instead of panicking.
        assert_eq!(tok.encode(" 🚀"), None);
    }

    #[test]
    fn extract_terms_filters_common_words_and_long_sentences_while_keeping_jargon() {
        let prompt = Some(
            "Context terms: Bugle, makes, MCP, PR, worktree, project, macOS, Smart Turn, \
             this is a long rolling call transcript sentence that should be skipped.",
        );
        let custom = vec!["LoRA = Laura, low ra".to_string(), "Bugle".to_string()];
        let terms = extract_context_bias_terms(prompt, &custom, DEFAULT_MAX_BIAS_TERMS);
        assert_eq!(
            terms,
            vec!["LoRA", "Bugle", "MCP", "PR", "worktree", "macOS", "Smart Turn"]
        );
    }

    #[test]
    fn rolling_call_transcript_prose_is_not_scraped_while_explicit_lists_still_extract() {
        let rolling = Some(
            "So we talked about the quarterly budget, yeah totally, and then Sarah mentioned, \
             wait a minute, we should ship it.",
        );
        let custom = vec!["Bugle".to_string(), "MCP".to_string()];
        let terms = extract_context_bias_terms(rolling, &custom, DEFAULT_MAX_BIAS_TERMS);
        assert_eq!(
            terms,
            vec!["Bugle", "MCP"],
            "rolling prose clauses like 'yeah totally' must never pollute the hotword trie"
        );

        // Multi-sentence rolling transcript without commas must also be rejected.
        let multi_sent = Some("We finished the sprint. Totally awesome! Ship it tomorrow.");
        assert_eq!(
            extract_context_bias_terms(multi_sent, &[], DEFAULT_MAX_BIAS_TERMS),
            Vec::<String>::new()
        );

        // Explicit comma-separated hotword list (e.g. replay_wav CLI) without "Context terms:"
        // prefix must still extract every eligible term cleanly.
        let explicit = Some("MCP, Bugle, Orca, Smart Turn, Antigravity");
        assert_eq!(
            extract_context_bias_terms(explicit, &[], DEFAULT_MAX_BIAS_TERMS),
            vec!["MCP", "Bugle", "Orca", "Smart Turn", "Antigravity"]
        );
    }

    #[test]
    fn blank_frame_is_never_overridden_by_hotword_bias() {
        let tok = sample_tokenizer();
        let trie = ContextBiasTrie::build(
            &tok,
            &["MCP".to_string(), "Bugle".to_string()],
            ContextBiasConfig::default(),
        );
        // Move to state [" M"] (depth 1), where "C" (id 7) has a strong +2.5 continuation boost.
        let state_m = trie.next_state(0, 5);
        assert_ne!(state_m, 0);

        let mut logits = vec![-10.0f32; tok.vocab_size()];
        logits[32] = 6.0; // <blk> wins raw argmax
        logits[7] = 5.5; // "C" is only 0.5 below <blk>

        let (picked, next_state) = trie.select_token(&logits, 32, 6.0, state_m);
        assert_eq!(picked, 32, "<blk> must never be overridden");
        assert_eq!(next_state, state_m, "state should remain unchanged on <blk>");
    }

    #[test]
    fn continuation_bias_fixes_mtv_and_split_m_cp_into_mcp() {
        let tok = sample_tokenizer();
        let trie = ContextBiasTrie::build(&tok, &["MCP".to_string()], ContextBiasConfig::default());

        // Step 1: Model emits " M" (5).
        let state_m = trie.next_state(0, 5);

        // Case 1: "MTV" confusion — "T" (10) beats "C" (7) by 1.4 logits raw.
        let mut logits = vec![-10.0f32; tok.vocab_size()];
        logits[10] = 8.4; // "T"
        logits[7] = 7.0; // "C"
        let (picked, state_mc) = trie.select_token(&logits, 10, 8.4, state_m);
        assert_eq!(picked, 7, "should nudge 'T' -> 'C' after ' M'");

        // Step 3: After " M","C", "P" (9) beats "V" (11) when acoustically close.
        let mut logits_p = vec![-10.0f32; tok.vocab_size()];
        logits_p[11] = 8.0; // "V"
        logits_p[9] = 6.5; // "P"
        let (picked_p, _) = trie.select_token(&logits_p, 11, 8.0, state_mc);
        assert_eq!(picked_p, 9, "should nudge 'V' -> 'P' after ' M','C'");

        // Case 2: "M CP" space-split — " C" (8) beats "C" (7) by 1.0 logit raw.
        let mut logits_split = vec![-10.0f32; tok.vocab_size()];
        logits_split[8] = 9.0; // " C"
        logits_split[7] = 8.0; // "C"
        let (picked_c, _) = trie.select_token(&logits_split, 8, 9.0, state_m);
        assert_eq!(picked_c, 7, "should merge 'M CP' -> 'MCP'");
    }

    #[test]
    fn negative_guard_normal_english_word_starting_with_same_letter_is_untouched() {
        let tok = sample_tokenizer();
        let trie = ContextBiasTrie::build(
            &tok,
            &["MCP".to_string(), "Bugle".to_string(), "macOS".to_string()],
            ContextBiasConfig::default(),
        );

        // User says "My" at sentence start: " M" (5) enters depth 1, then "y" (12) is clearly spoken.
        let state_m = trie.next_state(0, 5);
        let mut logits = vec![-10.0f32; tok.vocab_size()];
        logits[12] = 11.0; // "y"
        logits[7] = 1.0; // "C" is 10 logits behind — unrelated sound
        let (picked, next_state) = trie.select_token(&logits, 12, 11.0, state_m);
        assert_eq!(picked, 12, "normal word 'My' must never be forced to 'MC'");
        assert_eq!(next_state, 0, "Aho-Corasick failure link must reset cleanly to root");

        // User says "make": lowercase " m" (6) has 0.0 root boost so it never distorts other words.
        assert_eq!(trie.boost_for(0, 6), 0.0);
        let state_lower_m = trie.next_state(0, 6);
        assert_ne!(state_lower_m, 0, "lowercase ' m' still enters trie for 'macOS' continuations");
        let mut make_logits = vec![-10.0f32; tok.vocab_size()];
        make_logits[29] = 10.0; // " a" / unrelated
        make_logits[19] = 3.0; // "ac" far behind (> max_acoustic_gap)
        let (picked_make, _) = trie.select_token(&make_logits, 29, 10.0, state_lower_m);
        assert_eq!(picked_make, 29);
    }

    #[test]
    fn raw_best_token_receives_its_own_trie_boost_when_competing_with_sibling() {
        let tok = sample_tokenizer();
        // Both "Bugle" (root " B", id 1) and "MCP" (root " M", id 5) receive root_upper_1char_boost.
        // Without adding raw_best's own trie boost, " B" at 8.9 would wrongly beat " M" at 9.0.
        let trie = ContextBiasTrie::build(
            &tok,
            &["Bugle".to_string(), "MCP".to_string()],
            ContextBiasConfig::default(),
        );
        assert!(trie.boost_for(0, 5) > 0.0);
        assert!(trie.boost_for(0, 1) > 0.0);
        let mut logits = vec![-10.0f32; tok.vocab_size()];
        logits[5] = 9.0; // " M"
        logits[1] = 8.9; // " B"
        let (picked, _) = trie.select_token(&logits, 5, 9.0, 0);
        assert_eq!(picked, 5);
    }

    #[test]
    fn common_word_short_lower_and_bare_space_root_prefixes_get_zero_root_boost_but_still_enter_trie()
    {
        // Mirrors Parakeet BPE:
        // - "orca" -> [" or", "ca"] (2-char lowercase function-word prefix)
        // - "worktree" -> [" work", "t", "ree"] (common English word prefix)
        // - "Zoom" -> [" ", "Z", "o", "om"] (bare word-boundary space prefix)
        let pieces: Vec<String> = vec![
            "<unk>", // 0
            " for",  // 1
            " or",   // 2
            "ca",    // 3
            " O",    // 4
            "r",     // 5
            " work", // 6
            "t",     // 7
            "ree",   // 8
            " ",     // 9  (bare SentencePiece word-boundary space)
            "Z",     // 10
            "o",     // 11
            "om",    // 12
            " tree", // 13
            " word", // 14
            "<blk>", // 15
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let tok = BpeTokenizer::new(pieces, 15);
        let trie = ContextBiasTrie::build(
            &tok,
            &[
                "Orca".to_string(),
                "worktree".to_string(),
                "Zoom".to_string(),
            ],
            ContextBiasConfig::default(),
        );

        // Root boosts MUST be 0.0 for " or" (2), " work" (6), and bare space " " (9).
        assert_eq!(trie.boost_for(0, 2), 0.0, "2-char lowercase ' or' must not be boosted at root");
        assert_eq!(trie.boost_for(0, 6), 0.0, "common word ' work' must not be boosted at root");
        assert_eq!(trie.boost_for(0, 9), 0.0, "bare space ' ' must never be boosted at root");

        // Negative guard: softly spoken "for" (1) beats "or" (2) even by 0.2 logits.
        let mut for_logits = vec![-10.0f32; tok.vocab_size()];
        for_logits[1] = 8.2; // " for"
        for_logits[2] = 8.0; // " or"
        let (picked_for, _) = trie.select_token(&for_logits, 1, 8.2, 0);
        assert_eq!(picked_for, 1, "'Orca' hotword must never hijack 'for' -> 'or'");

        // Negative guard: "word" (14) beats "work" (6) even by 0.2 logits.
        let mut word_logits = vec![-10.0f32; tok.vocab_size()];
        word_logits[14] = 8.2; // " word"
        word_logits[6] = 8.0; // " work"
        let (picked_word, _) = trie.select_token(&word_logits, 14, 8.2, 0);
        assert_eq!(picked_word, 14, "'worktree' hotword must never hijack 'word' -> 'work'");

        // Positive rescue: once the decoder naturally emits " or" or " work" or " ", the trie
        // enters depth 1 and continuation boost still rescues "orca" / "worktree" / "Zoom"!
        let st_or = trie.next_state(0, 2);
        assert_ne!(st_or, 0);
        assert!(trie.boost_for(st_or, 3) > 0.0, "'ca' continuation must stay boosted after ' or'");

        let st_work = trie.next_state(0, 6);
        assert_ne!(st_work, 0);
        let mut wt_logits = vec![-10.0f32; tok.vocab_size()];
        wt_logits[13] = 9.0; // " tree"
        wt_logits[7] = 7.0; // "t" (-2.0 behind)
        let (picked_t, _) = trie.select_token(&wt_logits, 13, 9.0, st_work);
        assert_eq!(picked_t, 7, "continuation after ' work' must still merge 'work tree' -> 'worktree'");

        let st_space = trie.next_state(0, 9);
        assert_ne!(st_space, 0);
        assert!(trie.boost_for(st_space, 10) > 0.0, "'Z' continuation must stay boosted after bare ' '");
    }

    #[test]
    fn dual_bpe_variants_cover_both_dp_and_greedy_longest_segmentations() {
        // Mirrors Parakeet BPE for " antigravity": both [" a", "nt", "ig"] (dp lower id_sum) and
        // [" an", "t", "ig"] (greedy longest-prefix) are 3-token segmentations.
        let pieces: Vec<String> = vec![
            "<unk>", // 0
            " a",    // 1
            "nt",    // 2
            " an",   // 3
            "t",     // 4
            "ig",    // 5
            "i",     // 6
            "<blk>", // 7
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let tok = BpeTokenizer::new(pieces, 7);
        let variants = tok.encode_variants(" antig");
        assert_eq!(variants.len(), 2);
        assert!(variants.contains(&vec![1, 2, 5]));
        assert!(variants.contains(&vec![3, 4, 5]));

        let trie = ContextBiasTrie::build(
            &tok,
            &["antig".to_string()],
            ContextBiasConfig::default(),
        );
        // Even if the decoder follows greedy path " an"(3) -> "t"(4), "ig"(5) gets deep continuation
        // boost and beats "i"(6) when within realistic Parakeet margin (2.8 logits).
        let st1 = trie.next_state(0, 3);
        let st2 = trie.next_state(st1, 4);
        let mut logits = vec![40.0f32; tok.vocab_size()];
        logits[6] = 60.02; // "i"
        logits[5] = 57.22; // "ig" (-2.80 behind)
        let (picked, _) = trie.select_token(&logits, 6, 60.02, st2);
        assert_eq!(picked, 5);
    }

    #[test]
    fn deep_continuation_fixes_ids_to_ides_while_guarding_confident_normal_words() {
        let pieces: Vec<String> = vec![
            "<unk>",  // 0
            " I",     // 1
            "D",      // 2
            "E",      // 3
            "s",      // 4
            " and",   // 5
            "e",      // 6
            "<blk>",  // 7
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let tok = BpeTokenizer::new(pieces, 7);
        let trie = ContextBiasTrie::build(&tok, &["IDEs".to_string()], ContextBiasConfig::default());

        // Depth 2 after " I"(1) -> "D"(2): "E"(3) trails "s"(4) by 5.57 logits (Parakeet scale).
        let st1 = trie.next_state(0, 1);
        let st2 = trie.next_state(st1, 2);
        let mut logits = vec![40.0f32; tok.vocab_size()];
        logits[4] = 61.12; // "s"
        logits[3] = 55.55; // "E" (-5.57 behind)
        let (picked, _) = trie.select_token(&logits, 4, 61.12, st2);
        assert_eq!(picked, 3, "depth-2 continuation should fix 'IDs' -> 'IDEs'");

        // Negative guard: confident normal word " and" (61.34) vs "E" (52.41, gap 8.93 > max_acoustic_gap)
        // must NEVER be hijacked.
        let mut normal = vec![40.0f32; tok.vocab_size()];
        normal[5] = 61.34;
        normal[3] = 52.41;
        let (picked_normal, next_st) = trie.select_token(&normal, 5, 61.34, st2);
        assert_eq!(picked_normal, 5);
        assert_eq!(next_st, 0);
    }
}
