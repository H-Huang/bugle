use crate::memory::store::ContextStore;
use chrono::Local;
use regex::Regex;
use shared_types::{MemorySearchHit, TimelineItem};
use std::sync::OnceLock;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedMemoryQuery {
    pub search_terms: String,
    pub since_minutes: Option<u64>,
    pub app_hint: Option<String>,
    pub wants_history: bool,
}

#[derive(Debug, Clone, Default)]
pub struct RetrievedMemoryContext {
    pub formatted_block: Option<String>,
    pub hit_count: usize,
    pub since_minutes: Option<u64>,
}

const STOPWORDS: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "can", "could", "will", "would", "should",
    "what", "which", "who", "whom", "where", "when", "why", "how", "this", "that", "these",
    "those", "it", "its", "my", "me", "i", "we", "our", "you", "your", "they", "them", "their",
    "in", "on", "at", "to", "for", "of", "with", "about", "from", "by", "as", "into", "over",
    "before", "after", "earlier", "ago", "last", "past", "recent", "recently", "just", "now",
    "minute", "minutes", "min", "mins", "hour", "hours", "hr", "hrs", "today", "please",
    "help", "explain", "answer", "summarize", "tell", "show", "find", "check", "look",
    "remember", "mentioned", "said", "saw", "screen", "happened", "thing", "stuff",
];

const RECALL_CUES: &[&str] = &[
    "ago",
    "earlier",
    "before",
    "previous",
    "previously",
    "remember",
    "what did",
    "what was",
    "did they",
    "did we",
    "mentioned",
    "saw in",
    "from earlier",
    "last ",
    "past ",
    "history",
    "timeline",
];

const KNOWN_APPS: &[(&str, &str)] = &[
    ("chrome", "Chrome"),
    ("safari", "Safari"),
    ("arc", "Arc"),
    ("firefox", "Firefox"),
    ("orca", "Orca"),
    ("cursor", "Cursor"),
    ("vs code", "Code"),
    ("vscode", "Code"),
    ("terminal", "Terminal"),
    ("iterm", "iTerm"),
    ("ghostty", "Ghostty"),
    ("slack", "Slack"),
    ("zoom", "Zoom"),
    ("figma", "Figma"),
    ("linear", "Linear"),
    ("notion", "Notion"),
];

fn minutes_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:last|past|about)?\s*(\d{1,3})\s*(?:minutes?|mins?|m)\b(?:\s+ago)?")
            .unwrap()
    })
}

fn hours_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:last|past|about)?\s*(\d{1,2})\s*(?:hours?|hrs?|h)\b(?:\s+ago)?")
            .unwrap()
    })
}

/// Fast (<1 ms) deterministic parser extracting time bounds, app filters, and FTS5 keywords.
pub fn parse_memory_query(prompt: &str) -> ParsedMemoryQuery {
    let lower = prompt.to_ascii_lowercase();

    let mut since_minutes: Option<u64> = None;
    if let Some(caps) = minutes_re().captures(&lower) {
        if let Ok(m) = caps[1].parse::<u64>() {
            // Pad slightly so "10 minutes ago" searches the last ~15 minutes reliably.
            since_minutes = Some((m + (m / 2).max(3)).clamp(2, 24 * 60));
        }
    } else if let Some(caps) = hours_re().captures(&lower) {
        if let Ok(h) = caps[1].parse::<u64>() {
            since_minutes = Some((h.saturating_mul(60) + 15).clamp(15, 24 * 60));
        }
    } else if lower.contains("just now") {
        since_minutes = Some(5);
    } else if lower.contains("last hour") || lower.contains("an hour ago") {
        since_minutes = Some(75);
    } else if lower.contains("earlier") || lower.contains("today") {
        since_minutes = Some(240);
    }

    let app_hint = KNOWN_APPS
        .iter()
        .find(|(needle, _)| contains_whole_phrase(&lower, needle))
        .map(|(_, canonical)| (*canonical).to_string());

    let mut terms: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in prompt.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            let tok = std::mem::take(&mut cur);
            let tl = tok.to_ascii_lowercase();
            if tok.len() >= 2 && !STOPWORDS.contains(&tl.as_str()) && !tok.chars().all(|c| c.is_ascii_digit()) {
                terms.push(tok);
            }
        }
    }
    if !cur.is_empty() {
        let tl = cur.to_ascii_lowercase();
        if cur.len() >= 2 && !STOPWORDS.contains(&tl.as_str()) && !cur.chars().all(|c| c.is_ascii_digit()) {
            terms.push(cur);
        }
    }

    let has_recall_cue = since_minutes.is_some()
        || RECALL_CUES.iter().any(|cue| lower.contains(cue));
    let wants_history = has_recall_cue || !terms.is_empty();

    ParsedMemoryQuery {
        search_terms: terms.into_iter().take(8).collect::<Vec<_>>().join(" "),
        since_minutes,
        app_hint,
        wants_history,
    }
}

/// Retrieves a compact, deduplicated, token-budgeted `[Relevant Dashcam Memory]` block
/// in <5 ms using local SQLite FTS5 + temporal fallback.
pub fn retrieve_dashcam_context(
    store: &ContextStore,
    prompt: &str,
    max_chars: usize,
) -> RetrievedMemoryContext {
    let parsed = parse_memory_query(prompt);
    if !parsed.wants_history || max_chars < 120 {
        return RetrievedMemoryContext::default();
    }

    let hits: Vec<MemorySearchHit> = if !parsed.search_terms.is_empty() {
        let mut primary = store.search_memory(
            &parsed.search_terms,
            None,
            parsed.since_minutes,
            parsed.app_hint.as_deref(),
            12,
        );
        // If an app filter was too narrow (e.g. spoken transcript has no app_name), retry without app filter
        if primary.is_empty() && parsed.app_hint.is_some() {
            primary = store.search_memory(&parsed.search_terms, None, parsed.since_minutes, None, 12);
        }
        primary
    } else {
        Vec::new()
    };

    // Deduplicate near-identical snippets using sorted 64-bit FNV-1a token-hash sets so each
    // snippet is tokenized once with zero per-word `String` heap allocations and O(M + N) merge.
    let mut deduped_lines: Vec<String> = Vec::new();
    let mut seen_token_hashes: Vec<Vec<u64>> = Vec::new();
    let hash_tokens = |text: &str| -> Vec<u64> {
        let mut hashes: Vec<u64> = text
            .split_whitespace()
            .map(|tok| {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for &b in tok.as_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
                h
            })
            .collect();
        hashes.sort_unstable();
        hashes.dedup();
        hashes
    };
    let sorted_hash_diff = |a: &[u64], b: &[u64]| -> f32 {
        if a.is_empty() && b.is_empty() {
            return 0.0;
        }
        if a.is_empty() || b.is_empty() {
            return 1.0;
        }
        let mut i = 0usize;
        let mut j = 0usize;
        let mut intersection = 0usize;
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                std::cmp::Ordering::Equal => {
                    intersection += 1;
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        let union = a.len() + b.len() - intersection;
        1.0 - (intersection as f32 / union as f32)
    };

    if !hits.is_empty() {
        for h in &hits {
            if deduped_lines.len() >= 8 {
                break;
            }
            let clean = h.snippet.trim().replace('\n', " ");
            if clean.is_empty() {
                continue;
            }
            let cand_hashes = hash_tokens(&clean);
            if seen_token_hashes
                .iter()
                .any(|prev| sorted_hash_diff(prev, &cand_hashes) < 0.25)
            {
                continue;
            }
            seen_token_hashes.push(cand_hashes);
            let ts = h.timestamp.with_timezone(&Local).format("%H:%M:%S");
            let label = if h.kind == "transcript" {
                format!(
                    "Transcript · {}",
                    h.speaker_label.as_deref().unwrap_or("Speaker")
                )
            } else {
                match (h.app_name.as_deref(), h.window_title.as_deref()) {
                    (Some(a), Some(t)) if !t.is_empty() => format!("Screen · {a} — {t}"),
                    (Some(a), _) => format!("Screen · {a}"),
                    _ => "Screen".to_string(),
                }
            };
            let clipped: String = clean.chars().take(300).collect();
            deduped_lines.push(format!("- [{ts}] ({label}) {clipped}"));
        }
    } else if let Some(mins) = parsed.since_minutes {
        // Pure temporal recall query (e.g. "what happened 10 minutes ago?") -> timeline slice
        let timeline = store.get_timeline(Some(mins), None, None, 10);
        for item in timeline {
            match item {
                TimelineItem::Screen {
                    timestamp,
                    app_name,
                    window_title,
                    excerpt,
                    redacted,
                    ..
                } if !redacted => {
                    let ts = timestamp.with_timezone(&Local).format("%H:%M:%S");
                    let clean: String = excerpt.trim().replace('\n', " ").chars().take(240).collect();
                    let cand_hashes = hash_tokens(&clean);
                    if seen_token_hashes
                        .iter()
                        .any(|prev| sorted_hash_diff(prev, &cand_hashes) < 0.25)
                    {
                        continue;
                    }
                    seen_token_hashes.push(cand_hashes);
                    deduped_lines.push(format!(
                        "- [{ts}] (Screen · {app_name} — {window_title}) {clean}"
                    ));
                }
                TimelineItem::Transcript {
                    timestamp,
                    speaker_label,
                    text,
                    ..
                } => {
                    let ts = timestamp.with_timezone(&Local).format("%H:%M:%S");
                    let clean: String = text.trim().chars().take(240).collect();
                    deduped_lines.push(format!("- [{ts}] (Transcript · {speaker_label}) {clean}"));
                }
                _ => {}
            }
        }
    }

    if deduped_lines.is_empty() {
        return RetrievedMemoryContext::default();
    }

    let mut block = String::from("[Relevant Dashcam Memory]\n");
    let mut included = 0usize;
    for line in deduped_lines {
        if block.len() + line.len() + 1 > max_chars {
            break;
        }
        block.push_str(&line);
        block.push('\n');
        included += 1;
    }

    if included == 0 {
        return RetrievedMemoryContext::default();
    }

    RetrievedMemoryContext {
        formatted_block: Some(block.trim_end().to_string()),
        hit_count: included,
        since_minutes: parsed.since_minutes,
    }
}

fn contains_whole_phrase(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut offset = 0usize;
    while let Some(pos) = haystack[offset..].find(needle) {
        let start = offset + pos;
        let end = start + needle.len();
        let before_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let after_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        offset = start + 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{Duration, Utc};
    use shared_types::{ActiveWindowInfo, ContextSnapshot, TranscriptSegment, TranscriptSource, TranscriptSpeaker};
    use uuid::Uuid;

    #[test]
    fn parses_time_hints_app_hints_and_salient_keywords() {
        let q = parse_memory_query("What was that ECONNRESET Redis error I saw in Chrome 10 minutes ago?");
        assert!(q.wants_history);
        assert_eq!(q.since_minutes, Some(15));
        assert_eq!(q.app_hint.as_deref(), Some("Chrome"));
        assert!(q.search_terms.contains("ECONNRESET"));
        assert!(q.search_terms.contains("Redis"));
    }

    #[test]
    fn retrieves_and_budgets_relevant_screen_and_transcript_memory() {
        let tmp = std::env::temp_dir().join(format!("hud-ret-{}.json", Uuid::new_v4()));
        let store = ContextStore::new(16, 32, tmp.clone());

        store.push_snapshot(ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: Utc::now() - Duration::minutes(9),
            window: ActiveWindowInfo {
                app_name: "Google Chrome".to_string(),
                window_title: "Grafana Traces".to_string(),
                ..Default::default()
            },
            ax_text: Some("Checkout worker threw ECONNRESET talking to Redis primary".into()),
            ocr_text: None,
            combined_text: "Checkout worker threw ECONNRESET talking to Redis primary".into(),
            image_hash: Some(10),
            screenshot_path: None,
            screenshot_thumb_base64: None,
            screenshot_mime: None,
            screenshot_width: None,
            screenshot_height: None,
            recent_transcripts: Vec::new(),
            redacted: false,
            redaction_reason: None,
            watcher_summary: None,
        });
        store.push_transcript(
            TranscriptSegment::new(
                TranscriptSpeaker::System,
                TranscriptSource::SystemAudio,
                "We should add connection pooling to stop Redis ECONNRESET.",
            )
            .with_speaker_identity("spk_1", "Sarah", Some(0)),
        );

        let res = retrieve_dashcam_context(
            &store,
            "What was that Redis ECONNRESET error 10 minutes ago?",
            1500,
        );
        assert_eq!(res.hit_count, 2);
        let block = res.formatted_block.expect("memory block returned");
        assert!(block.contains("[Relevant Dashcam Memory]"));
        assert!(block.contains("Grafana Traces"));
        assert!(block.contains("Sarah"));
        assert!(block.len() <= 1500);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn temporal_only_query_falls_back_to_timeline() {
        let tmp = std::env::temp_dir().join(format!("hud-ret-time-{}.json", Uuid::new_v4()));
        let store = ContextStore::new(16, 32, tmp.clone());
        store.push_transcript(TranscriptSegment::new(
            TranscriptSpeaker::System,
            TranscriptSource::SystemAudio,
            "Let's ship the release tomorrow morning.",
        ));

        let res = retrieve_dashcam_context(&store, "What happened 5 minutes ago?", 1000);
        assert!(res.hit_count >= 1);
        assert!(res
            .formatted_block
            .unwrap()
            .contains("release tomorrow morning"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn parse_memory_query_uses_word_boundaries_for_known_apps() {
        let q1 = parse_memory_query("What did we decide about the search architecture earlier?");
        assert_eq!(q1.app_hint, None, "must not false-match Arc inside architecture/search");

        let q2 = parse_memory_query("What was that tab in Arc 10 minutes ago?");
        assert_eq!(q2.app_hint.as_deref(), Some("Arc"));

        let q3 = parse_memory_query("Check what I saw in VS Code earlier");
        assert_eq!(q3.app_hint.as_deref(), Some("Code"));
    }

    #[test]
    fn retriever_deduplicates_before_capping_at_eight_unique_hits() {
        let tmp = std::env::temp_dir().join(format!("hud-ret-dedup-{}.json", Uuid::new_v4()));
        let store = ContextStore::new(32, 32, tmp.clone());
        // Push 6 near-duplicate Redis error transcripts followed by 4 distinct Redis error transcripts.
        for _ in 0..6 {
            store.push_transcript(TranscriptSegment::new(
                TranscriptSpeaker::System,
                TranscriptSource::SystemAudio,
                "Redis cluster shard alpha threw timeout error during checkout retry",
            ));
        }
        for topic in [
            "Redis billing cache failover finished cleanly on eu-west",
            "Redis session eviction policy switched to volatile-lru for auth",
            "Redis pubsub fanout latency dropped after pipelining notifications",
            "Redis snapshot persistence moved off primary analytics replica",
        ] {
            store.push_transcript(TranscriptSegment::new(
                TranscriptSpeaker::System,
                TranscriptSource::SystemAudio,
                topic,
            ));
        }
        let res = retrieve_dashcam_context(&store, "What happened with Redis earlier?", 4000);
        assert_eq!(
            res.hit_count, 5,
            "dedup before cap must retain all 5 unique Redis hits instead of truncating to duplicates"
        );
        let _ = std::fs::remove_file(&tmp);
    }
}
