use crate::memory::store::ContextStore;
use chrono::{DateTime, Local, Utc};
use regex::Regex;
use shared_types::{MemorySearchHit, TimelineItem, TranscriptSpeaker};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryQueryIntent {
    /// General FTS5 keyword search (with optional time/app filters).
    KeywordSearch,
    /// Broad activity / work recap ("what have I been working on recently?").
    ActivityRecap,
    /// Short-horizon transient UI recall ("what was that popup 30 seconds ago?").
    RecentMoment,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedMemoryQuery {
    pub search_terms: String,
    pub since_minutes: Option<u64>,
    pub since_seconds: Option<u64>,
    pub app_hint: Option<String>,
    pub wants_history: bool,
    pub intent: MemoryQueryIntent,
}

#[derive(Debug, Clone, Default)]
pub struct RetrievedMemoryContext {
    pub formatted_block: Option<String>,
    pub hit_count: usize,
    pub since_minutes: Option<u64>,
    pub intent: Option<MemoryQueryIntent>,
}

const MAX_RETRIEVER_WINDOW_MINUTES: u64 = 30 * 24 * 60;

const STOPWORDS: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "can", "could", "will", "would", "should",
    "what", "which", "who", "whom", "where", "when", "why", "how", "this", "that", "these",
    "those", "it", "its", "my", "me", "i", "we", "our", "you", "your", "they", "them", "their",
    "in", "on", "at", "to", "for", "of", "with", "about", "from", "by", "as", "into", "over",
    "before", "after", "earlier", "ago", "last", "past", "recent", "recently", "lately", "just",
    "now", "second", "seconds", "sec", "secs", "minute", "minutes", "min", "mins", "hour",
    "hours", "hr", "hrs", "day", "days", "week", "today", "yesterday", "morning", "afternoon",
    "evening", "please", "help", "explain", "answer", "summarize", "tell", "show", "find",
    "check", "look", "remember", "mentioned", "said", "saw", "screen", "happened", "thing",
    "stuff", "moment",
];

const RECAP_META_WORDS: &[&str] = &[
    "work",
    "worked",
    "working",
    "doing",
    "done",
    "activity",
    "activities",
    "project",
    "projects",
    "recap",
    "summary",
    "catch",
    "up",
    "accomplish",
    "accomplished",
    "focus",
    "focused",
    "focusing",
    "spent",
    "time",
    "tasks",
    "task",
    "priority",
    "priorities",
    "top",
    "brief",
    "overview",
    "status",
    "should",
    "threads",
    "thread",
];

const MOMENT_META_WORDS: &[&str] = &[
    "popup",
    "pop",
    "toast",
    "modal",
    "dialog",
    "banner",
    "notification",
    "dropdown",
    "tooltip",
    "flashed",
    "flash",
    "disappeared",
    "vanished",
    "clicked",
    "click",
    "closed",
    "popped",
    "ui",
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
    "what have i",
    "did they",
    "did we",
    "mentioned",
    "saw in",
    "from earlier",
    "last ",
    "past ",
    "history",
    "timeline",
    "recently",
    "lately",
    "yesterday",
    "this week",
    "this morning",
    "today",
];

const ACTIVITY_RECAP_CUES: &[&str] = &[
    "working on",
    "worked on",
    "been doing",
    "was i doing",
    "have i done",
    "did i do",
    "did i work",
    "what am i working",
    "what have i been",
    "what was i working",
    "catch me up",
    "recap my",
    "summarize my",
    "my recent work",
    "recent work",
    "recent activity",
    "my activity",
    "what projects",
    "what did i accomplish",
    "summary of my",
    "top priorities",
    "my priorities",
    "what are my priorities",
    "what should i focus",
    "work brief",
    "status of my projects",
];

const MOMENT_CUES: &[&str] = &[
    "popup",
    "pop-up",
    "toast",
    "modal",
    "dialog",
    "banner",
    "notification",
    "dropdown",
    "tooltip",
    "just flashed",
    "flashed",
    "disappeared",
    "vanished",
    "just clicked",
    "just closed",
    "just saw",
    "just popped",
    "a second ago",
    "few seconds ago",
    "a moment ago",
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

fn seconds_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:last|past|about)?\s*(\d{1,3})\s*(?:seconds?|secs?|s)\b(?:\s+ago)?")
            .unwrap()
    })
}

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

fn days_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:last|past|about)?\s*(\d{1,2})\s*(?:days?|d)\b(?:\s+ago)?").unwrap()
    })
}

/// Fast (<1 ms) deterministic parser extracting intent, time bounds, app filters, and FTS5 keywords.
pub fn parse_memory_query(prompt: &str) -> ParsedMemoryQuery {
    let lower = prompt.to_ascii_lowercase();

    let mut since_minutes: Option<u64> = None;
    let mut since_seconds: Option<u64> = None;
    if let Some(caps) = seconds_re().captures(&lower) {
        if let Ok(s) = caps[1].parse::<u64>() {
            let padded = (s + (s / 2).max(15)).clamp(15, 180);
            since_seconds = Some(padded);
            since_minutes = Some(padded.div_ceil(60).max(2));
        }
    } else if let Some(caps) = minutes_re().captures(&lower) {
        if let Ok(m) = caps[1].parse::<u64>() {
            // Pad slightly so "10 minutes ago" searches the last ~15 minutes reliably.
            let padded_m = (m + (m / 2).max(3)).clamp(2, MAX_RETRIEVER_WINDOW_MINUTES);
            since_minutes = Some(padded_m);
            if m <= 2 {
                since_seconds = Some((m.max(1) * 60 + 30).min(180));
            }
        }
    } else if let Some(caps) = hours_re().captures(&lower) {
        if let Ok(h) = caps[1].parse::<u64>() {
            since_minutes = Some(
                (h.saturating_mul(60) + 15).clamp(15, MAX_RETRIEVER_WINDOW_MINUTES),
            );
        }
    } else if let Some(caps) = days_re().captures(&lower) {
        if let Ok(d) = caps[1].parse::<u64>() {
            since_minutes = Some(
                d.saturating_mul(24 * 60)
                    .clamp(24 * 60, MAX_RETRIEVER_WINDOW_MINUTES),
            );
        }
    } else if lower.contains("just now")
        || lower.contains("a second ago")
        || lower.contains("few seconds ago")
        || lower.contains("a moment ago")
    {
        since_seconds = Some(90);
        since_minutes = Some(5);
    } else if lower.contains("last hour") || lower.contains("an hour ago") {
        since_minutes = Some(75);
    } else if lower.contains("this morning") {
        since_minutes = Some(8 * 60);
    } else if lower.contains("earlier") {
        since_minutes = Some(240);
    } else if lower.contains("today") {
        since_minutes = Some(16 * 60);
    } else if lower.contains("yesterday") {
        since_minutes = Some(48 * 60);
    } else if lower.contains("this week")
        || lower.contains("past week")
        || lower.contains("last week")
    {
        since_minutes = Some(7 * 24 * 60);
    } else if lower.contains("recently") || lower.contains("lately") {
        since_minutes = Some(72 * 60);
    }

    let is_recap = ACTIVITY_RECAP_CUES.iter().any(|cue| lower.contains(cue));
    let is_moment = !is_recap
        && (since_seconds.is_some() || MOMENT_CUES.iter().any(|cue| lower.contains(cue)));

    let intent = if is_recap {
        if since_minutes.is_none() {
            since_minutes = Some(72 * 60);
        }
        MemoryQueryIntent::ActivityRecap
    } else if is_moment {
        if since_seconds.is_none() {
            since_seconds = Some(120);
        }
        if since_minutes.is_none() {
            since_minutes = Some(5);
        }
        MemoryQueryIntent::RecentMoment
    } else {
        MemoryQueryIntent::KeywordSearch
    };

    let app_hint = KNOWN_APPS
        .iter()
        .find(|(needle, _)| contains_whole_phrase(&lower, needle))
        .map(|(_, canonical)| (*canonical).to_string());

    let mut terms: Vec<String> = Vec::new();
    let mut cur = String::new();
    let push_tok = |tok: String, terms: &mut Vec<String>| {
        let tl = tok.to_ascii_lowercase();
        let skip_intent_word = match intent {
            MemoryQueryIntent::ActivityRecap => RECAP_META_WORDS.contains(&tl.as_str()),
            MemoryQueryIntent::RecentMoment => MOMENT_META_WORDS.contains(&tl.as_str()),
            MemoryQueryIntent::KeywordSearch => false,
        };
        if tok.len() >= 2
            && !STOPWORDS.contains(&tl.as_str())
            && !skip_intent_word
            && !tok.chars().all(|c| c.is_ascii_digit())
        {
            terms.push(tok);
        }
    };
    for ch in prompt.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            push_tok(std::mem::take(&mut cur), &mut terms);
        }
    }
    if !cur.is_empty() {
        push_tok(cur, &mut terms);
    }

    let has_recall_cue = since_minutes.is_some()
        || since_seconds.is_some()
        || intent != MemoryQueryIntent::KeywordSearch
        || RECALL_CUES.iter().any(|cue| lower.contains(cue));
    let wants_history = has_recall_cue || !terms.is_empty();

    ParsedMemoryQuery {
        search_terms: terms.into_iter().take(8).collect::<Vec<_>>().join(" "),
        since_minutes,
        since_seconds,
        app_hint,
        wants_history,
        intent,
    }
}

fn format_episode_duration(started_at_ms: i64, ended_at_ms: i64) -> String {
    let secs = ((ended_at_ms - started_at_ms).max(0) / 1000) as u64;
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m", secs.div_ceil(60))
    } else {
        format!("{}h{}m", secs / 3600, (secs % 3600) / 60)
    }
}

fn format_ms_local(ts_ms: i64) -> String {
    DateTime::<Utc>::from_timestamp_millis(ts_ms)
        .map(|dt| dt.with_timezone(&Local).format("%m-%d %H:%M").to_string())
        .unwrap_or_else(|| "recent".to_string())
}

/// Retrieves a compact, deduplicated, token-budgeted `[Relevant Dashcam Memory]` block
/// in <5 ms using local SQLite FTS5, Multi-Day Work Brief, Work Episodes, Tier-1 RAM Hot UI
/// Moments, and Timeline fallback.
pub fn retrieve_dashcam_context(
    store: &ContextStore,
    prompt: &str,
    max_chars: usize,
) -> RetrievedMemoryContext {
    retrieve_dashcam_context_with_options(store, prompt, max_chars, true, &[])
}

/// Same as `retrieve_dashcam_context`, allowing callers to toggle Multi-Day Work Brief injection
/// and pass user-defined workspace -> canonical project aliases.
pub fn retrieve_dashcam_context_with_options(
    store: &ContextStore,
    prompt: &str,
    max_chars: usize,
    include_work_brief: bool,
    project_aliases: &[shared_types::ProjectAlias],
) -> RetrievedMemoryContext {
    let parsed = parse_memory_query(prompt);
    if !parsed.wants_history || max_chars < 120 {
        return RetrievedMemoryContext::default();
    }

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

    let mut push_deduped =
        |lines: &mut Vec<String>, line: String, dedup_key: &str| -> bool {
            let clean = dedup_key.trim();
            if clean.is_empty() {
                return false;
            }
            let cand_hashes = hash_tokens(clean);
            if seen_token_hashes
                .iter()
                .any(|prev| sorted_hash_diff(prev, &cand_hashes) < 0.25)
            {
                return false;
            }
            seen_token_hashes.push(cand_hashes);
            lines.push(line);
            true
        };

    // 1. Short-horizon fleeting UI moments (Tier-1 RAM ring: last <= 3 min).
    if parsed.intent == MemoryQueryIntent::RecentMoment {
        let secs = parsed.since_seconds.unwrap_or(120).clamp(15, 180) as i64;
        let now_ms = Utc::now().timestamp_millis();
        let start_ms = now_ms.saturating_sub(secs * 1_000);
        let moments = store.query_hot_moments(
            start_ms,
            now_ms,
            parsed.app_hint.as_deref(),
            false,
            8,
        );
        for m in moments {
            let ts = m.timestamp.with_timezone(&Local).format("%H:%M:%S");
            let body = if !m.added_text.trim().is_empty() {
                format!("new text: {}", m.added_text.trim().replace('\n', " "))
            } else {
                m.excerpt.trim().replace('\n', " ")
            };
            let clipped: String = body.chars().take(260).collect();
            let clicked = m
                .trigger_label
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .map(|s| format!(" · clicked: {}", s.trim()))
                .unwrap_or_default();
            let title_part = if m.window_title.trim().is_empty() {
                m.app_name.clone()
            } else {
                format!("{} — {}", m.app_name, m.window_title)
            };
            let line = format!(
                "- [{ts}] (UI Moment · {} · {title_part}{clicked}) {clipped}",
                m.trigger.as_str()
            );
            push_deduped(&mut deduped_lines, line, &format!("{title_part} {clipped}"));
        }
    }

    // 2. Work-recap intent ("what have I been working on recently?" / "what are my top priorities?"):
    //    Prepend the persisted multi-day Work Brief (LLM-compiled `Projects -> Themes` when fresh,
    //    or 0-ms deterministic 14-day brief with verbatim snippets) so Ask HUD isn't blind beyond
    //    the last 6 episodes, then supplement with the newest concrete episodes & timeline.
    if parsed.intent == MemoryQueryIntent::ActivityRecap {
        let mut injected_brief = false;
        if include_work_brief && parsed.search_terms.is_empty() && parsed.app_hint.is_none() {
            let now_ms = Utc::now().timestamp_millis();
            let wanted_fp = super::work_brief::alias_fingerprint(project_aliases);
            let brief_budget = (max_chars * 6 / 10).clamp(600, 1800);
            let allow_cached_llm = parsed.since_minutes.map(|m| m >= 24 * 60).unwrap_or(true);
            let cached_fresh = if allow_cached_llm {
                store
                    .load_cached_work_brief()
                    .ok()
                    .flatten()
                    .filter(|b| {
                        b.is_llm_compiled
                            && b.alias_fingerprint == wanted_fp
                            && now_ms.saturating_sub(b.generated_at_ms) <= 4 * 3600 * 1000
                            && !b.brief_markdown.trim().is_empty()
                    })
                    .map(|b| b.brief_markdown)
            } else {
                None
            };
            let brief_text = cached_fresh.or_else(|| {
                let lookback_mins = if allow_cached_llm {
                    None
                } else {
                    parsed.since_minutes.map(|m| m.min(u32::MAX as u64) as u32)
                };
                store
                    .build_work_brief_data(project_aliases, lookback_mins, now_ms)
                    .ok()
                    .and_then(|d| {
                        super::work_brief::render_deterministic_work_brief(&d, now_ms, brief_budget)
                    })
            });
            if let Some(brief) = brief_text {
                deduped_lines.push(brief);
                injected_brief = true;
            }
        }
        let topic_filter = if !parsed.search_terms.is_empty() {
            Some(parsed.search_terms.as_str())
        } else {
            parsed.app_hint.as_deref()
        };
        if let Ok(mut episodes) = store.list_work_episodes(None, topic_filter, 14) {
            if let Some(mins) = parsed.since_minutes {
                let cutoff_ms = Utc::now()
                    .timestamp_millis()
                    .saturating_sub((mins as i64).saturating_mul(60_000));
                let in_window: Vec<_> = episodes
                    .iter()
                    .filter(|e| e.ended_at_ms >= cutoff_ms)
                    .cloned()
                    .collect();
                if !in_window.is_empty() {
                    episodes = in_window;
                }
            }
            let ep_take = if injected_brief { 3 } else { 6 };
            for (idx, ep) in episodes.into_iter().take(ep_take).enumerate() {
                let started = format_ms_local(ep.started_at_ms);
                let dur = format_episode_duration(ep.started_at_ms, ep.ended_at_ms);
                let proj = ep
                    .workspace_project
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(|p| format!("{p} · "))
                    .unwrap_or_default();
                let apps = if ep.apps.is_empty() {
                    ep.primary_app.clone()
                } else {
                    ep.apps.iter().take(4).cloned().collect::<Vec<_>>().join(", ")
                };
                let mut stats = vec![format!("{} steps", ep.event_count)];
                if ep.dictation_count > 0 {
                    stats.push(format!("{} dictations", ep.dictation_count));
                }
                if ep.ask_count > 0 {
                    stats.push(format!("{} asks", ep.ask_count));
                }
                let ep_line = format!(
                    "- [{started} · {dur}] (Work Episode · {proj}{apps}) {} ({})",
                    ep.title.trim(),
                    stats.join(", ")
                );
                deduped_lines.push(ep_line);

                // Include up to 2 concrete non-trivial step summaries from the 3 newest episodes
                // so the model knows what specifically changed, not just app titles.
                // Skip `other` (e.g. prior Ask HUD AI replies) to avoid self-feedback loops, and
                // prioritize user dictations/asks before raw app switches.
                if idx < 3 {
                    if let Ok(Some(detail)) = store.get_work_episode_detail(&ep.id) {
                        let mut candidate_events: Vec<&crate::memory::work_traces::WorkEventRow> =
                            detail
                                .events
                                .iter()
                                .rev()
                                .filter(|ev| ev.kind != "other")
                                .collect();
                        candidate_events.sort_by_key(|ev| match ev.kind.as_str() {
                            "dictation" => 0u8,
                            "ask" | "anchor_qa" => 1u8,
                            "call" => 2u8,
                            "app_switch" => 3u8,
                            _ => 4u8,
                        });
                        let mut added_steps = 0usize;
                        for ev in candidate_events {
                            if added_steps >= 2 {
                                break;
                            }
                            let summary = ev.summary.trim().replace('\n', " ");
                            if summary.is_empty() || summary == ep.title.trim() {
                                continue;
                            }
                            let clipped: String = summary.chars().take(180).collect();
                            let ev_ts = DateTime::<Utc>::from_timestamp_millis(ev.ts_ms)
                                .map(|dt| dt.with_timezone(&Local).format("%H:%M").to_string())
                                .unwrap_or_default();
                            let action_label = match ev.kind.as_str() {
                                "dictation" => format!("User dictated in {}", ev.app_name),
                                "ask" | "anchor_qa" => format!("User asked in {}", ev.app_name),
                                "call" => format!("Call in {}", ev.app_name),
                                "app_switch" => format!("Visited {}", ev.app_name),
                                other => format!("{other} · {}", ev.app_name),
                            };
                            let step_line = format!("  • [{ev_ts}] ({action_label}) {clipped}");
                            if push_deduped(&mut deduped_lines, step_line, &clipped) {
                                added_steps += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. FTS5 keyword retrieval when salient search terms are present.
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

    if !hits.is_empty() {
        let mut added_fts = 0usize;
        for h in &hits {
            if added_fts >= 8 {
                break;
            }
            let clean = h.snippet.trim().replace('\n', " ");
            if clean.is_empty() {
                continue;
            }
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
            if push_deduped(
                &mut deduped_lines,
                format!("- [{ts}] ({label}) {clipped}"),
                &clean,
            ) {
                added_fts += 1;
            }
        }
    }

    // 4. Timeline fallback / supplement:
    //    - Pure temporal queries ("what happened 5 minutes ago?")
    //    - Activity recap queries (adds concrete recent screens & transcripts alongside episodes)
    //    - Recent moment queries when RAM ring has few/no entries yet
    let want_timeline = (hits.is_empty() && parsed.since_minutes.is_some())
        || parsed.intent == MemoryQueryIntent::ActivityRecap
        || (parsed.intent == MemoryQueryIntent::RecentMoment && deduped_lines.is_empty());

    if want_timeline {
        let mins = parsed.since_minutes.unwrap_or(24 * 60);
        let timeline_limit = if parsed.intent == MemoryQueryIntent::ActivityRecap {
            8
        } else {
            10
        };
        let timeline = store.get_timeline_filtered(
            Some(mins),
            None,
            None,
            parsed.app_hint.as_deref(),
            None,
            timeline_limit,
        );
        for item in timeline {
            match item {
                TimelineItem::Screen {
                    timestamp,
                    app_name,
                    window_title,
                    context_label,
                    excerpt,
                    redacted,
                    ..
                } if !redacted => {
                    let ts = timestamp.with_timezone(&Local).format("%H:%M:%S");
                    let max_excerpt = if parsed.intent == MemoryQueryIntent::ActivityRecap {
                        120
                    } else {
                        240
                    };
                    let clean: String = excerpt
                        .trim()
                        .replace('\n', " ")
                        .chars()
                        .take(max_excerpt)
                        .collect();
                    let label = context_label
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or(&window_title);
                    let dedup_src = if clean.is_empty() {
                        format!("{app_name} {label}")
                    } else {
                        clean.clone()
                    };
                    push_deduped(
                        &mut deduped_lines,
                        format!("- [{ts}] (Screen · {app_name} — {label}) {clean}"),
                        &dedup_src,
                    );
                }
                TimelineItem::Transcript {
                    timestamp,
                    speaker,
                    speaker_label,
                    text,
                    ..
                } => {
                    // During broad activity recaps, omit background system/media audio unless
                    // the user asked about a specific topic so random video audio doesn't pollute recaps.
                    if parsed.intent == MemoryQueryIntent::ActivityRecap
                        && speaker == TranscriptSpeaker::System
                        && parsed.search_terms.is_empty()
                    {
                        continue;
                    }
                    let ts = timestamp.with_timezone(&Local).format("%H:%M:%S");
                    let clean: String = text.trim().chars().take(240).collect();
                    let role = match speaker {
                        TranscriptSpeaker::User => format!("User mic · {speaker_label}"),
                        TranscriptSpeaker::System => format!("Computer audio · {speaker_label}"),
                    };
                    push_deduped(
                        &mut deduped_lines,
                        format!("- [{ts}] ({role}) {clean}"),
                        &clean,
                    );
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
        intent: Some(parsed.intent),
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

    #[test]
    fn activity_recap_query_retrieves_work_episodes_and_timeline_for_recently() {
        let parsed = parse_memory_query("What have I been working on recently?");
        assert_eq!(parsed.intent, MemoryQueryIntent::ActivityRecap);
        assert_eq!(parsed.search_terms, "");
        assert_eq!(parsed.since_minutes, Some(72 * 60));

        let topic = parse_memory_query("What did I work on with Redis yesterday?");
        assert_eq!(topic.intent, MemoryQueryIntent::ActivityRecap);
        assert_eq!(topic.search_terms, "Redis");
        assert_eq!(topic.since_minutes, Some(48 * 60));

        let tmp = std::env::temp_dir().join(format!("hud-ret-recap-{}.json", Uuid::new_v4()));
        let store = ContextStore::new(16, 32, tmp.clone());
        let now_ms = Utc::now().timestamp_millis();
        store
            .record_work_event(&crate::memory::work_traces::WorkEventInput {
                ts_ms: now_ms - 60_000,
                kind: "dictation".to_string(),
                source: "dictation".to_string(),
                app_name: "Orca".to_string(),
                window_title: Some("computer-hud — Orca".to_string()),
                context_label: Some("computer-hud".to_string()),
                url: None,
                workspace_project: Some("computer-hud".to_string()),
                trigger_action: Some("auto_submit".to_string()),
                summary: "Add tiered retention and MCP v2 contact sheet tool".to_string(),
                ref_table: None,
                ref_id: None,
                metadata: serde_json::json!({}),
            })
            .expect("record work event");
        store
            .record_work_event(&crate::memory::work_traces::WorkEventInput {
                ts_ms: now_ms - 30_000,
                kind: "other".to_string(),
                source: "manual".to_string(),
                app_name: "Orca".to_string(),
                window_title: Some("computer-hud — Orca".to_string()),
                context_label: Some("computer-hud".to_string()),
                url: None,
                workspace_project: Some("computer-hud".to_string()),
                trigger_action: None,
                summary: "STALE_SELF_REPLY_SHOULD_BE_SKIPPED".to_string(),
                ref_table: None,
                ref_id: None,
                metadata: serde_json::json!({}),
            })
            .expect("record self reply event");
        store.push_transcript(
            TranscriptSegment::new(
                TranscriptSpeaker::System,
                TranscriptSource::SystemAudio,
                "It's very cold, it's too cold from background video",
            )
            .with_speaker_identity("spk_2", "Speaker 2", Some(0)),
        );
        store.push_snapshot(ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: Utc::now() - Duration::minutes(2),
            window: ActiveWindowInfo {
                app_name: "Google Chrome".to_string(),
                window_title: "GitHub PR #42 — Dashcam v2".to_string(),
                ..Default::default()
            },
            ax_text: Some("Reviewing MCP contact sheet tests".into()),
            ocr_text: None,
            combined_text: "Reviewing MCP contact sheet tests".into(),
            image_hash: Some(42),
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

        let res = retrieve_dashcam_context(&store, "What have I been working on recently?", 2800);
        assert_eq!(res.intent, Some(MemoryQueryIntent::ActivityRecap));
        let block = res
            .formatted_block
            .expect("activity recap must return dashcam memory block");
        assert!(block.contains("Work Episode"));
        assert!(block.contains("computer-hud"));
        assert!(block.contains("User dictated in Orca"));
        assert!(block.contains("GitHub PR #42"));
        assert!(!block.contains("STALE_SELF_REPLY_SHOULD_BE_SKIPPED"));
        assert!(!block.contains("It's very cold"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn recent_moment_query_retrieves_tier1_ram_hot_moments() {
        let parsed = parse_memory_query("What was that error popup 30 seconds ago?");
        assert_eq!(parsed.intent, MemoryQueryIntent::RecentMoment);
        assert_eq!(parsed.since_seconds, Some(45));

        let tmp = std::env::temp_dir().join(format!("hud-ret-moment-{}.json", Uuid::new_v4()));
        let store = ContextStore::new(16, 32, tmp.clone());
        store.push_hot_moment(crate::memory::moments::HotUiMoment {
            id: "hot-1".to_string(),
            timestamp: Utc::now() - Duration::seconds(20),
            trigger: "click".to_string(),
            trigger_label: Some("Deploy to Prod".to_string()),
            app_name: "Google Chrome".to_string(),
            window_title: "Deploy Dashboard".to_string(),
            url: Some("https://dash.example.com".to_string()),
            context_label: None,
            added_text: "Toast: Rate limit exceeded (429)".to_string(),
            excerpt: "Deploy Dashboard".to_string(),
            image_hash: Some(99),
            image_mime: "image/jpeg".to_string(),
            width: 100,
            height: 100,
            image_bytes: std::sync::Arc::new(vec![0xFF, 0xD8, 0xFF]),
        });

        let res = retrieve_dashcam_context(
            &store,
            "What was that error popup 30 seconds ago?",
            2000,
        );
        let block = res
            .formatted_block
            .expect("recent moment query must surface Tier-1 RAM hot moments");
        assert!(block.contains("UI Moment"));
        assert!(block.contains("Deploy to Prod"));
        assert!(block.contains("Rate limit exceeded (429)"));
        let _ = std::fs::remove_file(&tmp);
    }
}
