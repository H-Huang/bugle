use chrono::{DateTime, Duration, Utc};
use regex::{Regex, RegexBuilder};
use shared_types::{ContextSnapshot, TriggerRule};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct TriggerMatch {
    pub rule: TriggerRule,
    pub reason: String,
    pub needs_watcher_llm: bool,
}

#[derive(Default)]
pub struct TriggerEngine {
    last_fired: HashMap<String, DateTime<Utc>>,
    /// Per-engine cache of compiled case-insensitive trigger regexes (zero locks, zero clones on hit).
    regex_cache: HashMap<String, Option<Regex>>,
}

impl TriggerEngine {
    pub fn evaluate(
        &mut self,
        snapshot: &ContextSnapshot,
        rules: &[TriggerRule],
        now: DateTime<Utc>,
    ) -> Vec<TriggerMatch> {
        if snapshot.redacted {
            return Vec::new();
        }

        let mut matches = Vec::new();
        for rule in rules {
            if !rule.enabled {
                continue;
            }

            if let Some(prev) = self.last_fired.get(&rule.id) {
                let cooldown = Duration::seconds(rule.cooldown_secs.min(86_400 * 365) as i64);
                if now.signed_duration_since(*prev) < cooldown {
                    continue;
                }
            }

            let app_pat = rule.app_pattern.as_deref().filter(|s| !s.trim().is_empty());
            if let Some(pat) = app_pat {
                if !self.matches_regex_or_substr(&snapshot.window.app_name, pat) {
                    continue;
                }
            }

            let title_pat = rule
                .title_pattern
                .as_deref()
                .filter(|s| !s.trim().is_empty());
            if let Some(pat) = title_pat {
                if !self.matches_regex_or_substr(&snapshot.window.window_title, pat) {
                    continue;
                }
            }

            let url_pat = rule.url_pattern.as_deref().filter(|s| !s.trim().is_empty());
            if let Some(pat) = url_pat {
                let url = snapshot.window.url.as_deref().unwrap_or("");
                if !self.matches_regex_or_substr(url, pat)
                    && !self.matches_regex_or_substr(&snapshot.window.window_title, pat)
                {
                    continue;
                }
            }

            let text_pat = rule.text_regex.as_deref().filter(|s| !s.trim().is_empty());
            if let Some(pat) = text_pat {
                if !self.matches_regex_or_substr(&snapshot.combined_text, pat) {
                    continue;
                }
            }

            // Require at least one matcher or watcher LLM enabled
            let any_matcher =
                app_pat.is_some() || title_pat.is_some() || url_pat.is_some() || text_pat.is_some();
            if !any_matcher && !rule.use_watcher_llm {
                continue;
            }

            let mut reason = String::new();
            let mut push_reason = |prefix: &str, val: &str| {
                if !reason.is_empty() {
                    reason.push_str(", ");
                }
                reason.push_str(prefix);
                reason.push_str(val);
            };
            if let Some(pat) = app_pat {
                push_reason("app~=", pat);
            }
            if let Some(pat) = title_pat {
                push_reason("title~=", pat);
            }
            if let Some(pat) = url_pat {
                push_reason("url~=", pat);
            }
            if text_pat.is_some() {
                push_reason("", "text regex matched");
            }
            if reason.is_empty() {
                reason.push_str("watcher LLM evaluation");
            }

            matches.push(TriggerMatch {
                rule: rule.clone(),
                reason,
                needs_watcher_llm: rule.use_watcher_llm,
            });
        }

        matches
    }

    pub fn mark_fired(&mut self, rule_id: &str, now: DateTime<Utc>) {
        self.last_fired.insert(rule_id.to_string(), now);
    }

    fn matches_regex_or_substr(&mut self, haystack: &str, pattern: &str) -> bool {
        if haystack.is_empty() {
            return false;
        }
        if let Some(cached) = self.regex_cache.get(pattern) {
            return match cached {
                Some(re) => re.is_match(haystack),
                None => crate::privacy::contains_ignore_ascii_case(haystack, pattern),
            };
        }
        let compiled = RegexBuilder::new(pattern)
            .case_insensitive(true)
            .size_limit(1 << 20)
            .build()
            .ok();
        let matched = match compiled.as_ref() {
            Some(re) => re.is_match(haystack),
            None => crate::privacy::contains_ignore_ascii_case(haystack, pattern),
        };
        if self.regex_cache.len() >= 256 {
            self.regex_cache.clear();
        }
        self.regex_cache.insert(pattern.to_string(), compiled);
        matched
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shared_types::ActiveWindowInfo;
    use uuid::Uuid;

    #[test]
    fn matches_error_regex_and_enforces_cooldown() {
        let mut engine = TriggerEngine::default();
        let now = Utc::now();
        let rule = TriggerRule {
            id: "err".to_string(),
            name: "Errors".to_string(),
            enabled: true,
            app_pattern: None,
            title_pattern: None,
            url_pattern: None,
            text_regex: Some(r"TypeError:".to_string()),
            use_watcher_llm: false,
            watcher_prompt: None,
            action_prompt: "Fix it".to_string(),
            preset_id: None,
            target_override: None,
            webhook_url: None,
            cooldown_secs: 60,
        };
        let snap = ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: now,
            window: ActiveWindowInfo::default(),
            ax_text: None,
            ocr_text: None,
            combined_text: "Uncaught TypeError: Cannot read properties of undefined".to_string(),
            image_hash: None,
            screenshot_path: None,
            screenshot_thumb_base64: None,
            screenshot_mime: None,
            screenshot_width: None,
            screenshot_height: None,
            recent_transcripts: Vec::new(),
            redacted: false,
            redaction_reason: None,
            watcher_summary: None,
        };

        let first = engine.evaluate(&snap, std::slice::from_ref(&rule), now);
        assert_eq!(first.len(), 1);
        engine.mark_fired("err", now);

        // Within cooldown -> skipped
        let second = engine.evaluate(
            &snap,
            std::slice::from_ref(&rule),
            now + Duration::seconds(10),
        );
        assert!(second.is_empty());

        // After cooldown -> fires again
        let third = engine.evaluate(
            &snap,
            std::slice::from_ref(&rule),
            now + Duration::seconds(65),
        );
        assert_eq!(third.len(), 1);
    }

    #[test]
    fn matches_case_insensitively_and_clamps_huge_cooldown() {
        let mut engine = TriggerEngine::default();
        let now = Utc::now();
        let rule = TriggerRule {
            id: "interview".to_string(),
            name: "Interview".to_string(),
            enabled: true,
            app_pattern: None,
            title_pattern: None,
            url_pattern: Some("leetcode|zoom".to_string()),
            text_regex: None,
            use_watcher_llm: true,
            watcher_prompt: None,
            action_prompt: "Help".to_string(),
            preset_id: None,
            target_override: None,
            webhook_url: None,
            cooldown_secs: u64::MAX,
        };
        let snap = ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: now,
            window: ActiveWindowInfo {
                app_name: "Chrome".to_string(),
                window_title: "LeetCode - Two Sum".to_string(),
                ..Default::default()
            },
            ax_text: None,
            ocr_text: None,
            combined_text: String::new(),
            image_hash: None,
            screenshot_path: None,
            screenshot_thumb_base64: None,
            screenshot_mime: None,
            screenshot_width: None,
            screenshot_height: None,
            recent_transcripts: Vec::new(),
            redacted: false,
            redaction_reason: None,
            watcher_summary: None,
        };

        let first = engine.evaluate(&snap, std::slice::from_ref(&rule), now);
        assert_eq!(first.len(), 1);
        engine.mark_fired("interview", now);
        // Should not panic on huge cooldown_secs
        let second = engine.evaluate(&snap, std::slice::from_ref(&rule), now + Duration::seconds(60));
        assert!(second.is_empty());
    }

    #[test]
    #[ignore = "release performance benchmark"]
    fn bench_trigger_engine_cached_vs_uncached() {
        use std::hint::black_box;
        use std::time::Instant;

        let now = Utc::now();
        let rules: Vec<TriggerRule> = (0..8)
            .map(|i| TriggerRule {
                id: format!("r-{i}"),
                name: format!("Rule {i}"),
                enabled: true,
                app_pattern: Some("Chrome|Arc|Code|Terminal".to_string()),
                title_pattern: Some("Error|Build|Interview|LeetCode|PR".to_string()),
                url_pattern: Some("github\\.com|leetcode\\.com|localhost".to_string()),
                text_regex: Some(
                    r"(TypeError|ReferenceError|panic at|FAILED|Segmentation fault)".to_string(),
                ),
                use_watcher_llm: false,
                watcher_prompt: None,
                action_prompt: "Analyze".to_string(),
                preset_id: None,
                target_override: None,
                webhook_url: None,
                cooldown_secs: 60,
            })
            .collect();

        let snap = ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: now,
            window: ActiveWindowInfo {
                app_name: "Code".to_string(),
                window_title: "Build output — main.rs".to_string(),
                url: Some("https://github.com/org/repo".to_string()),
                ..Default::default()
            },
            ax_text: None,
            ocr_text: None,
            combined_text:
                "Compiling workspace... thread 'main' panicked: TypeError in handler".to_string(),
            image_hash: None,
            screenshot_path: None,
            screenshot_thumb_base64: None,
            screenshot_mime: None,
            screenshot_width: None,
            screenshot_height: None,
            recent_transcripts: Vec::new(),
            redacted: false,
            redaction_reason: None,
            watcher_summary: None,
        };

        let old_iters = 500u32;
        let t0 = Instant::now();
        let mut hits_old = 0usize;
        for _ in 0..old_iters {
            for r in &rules {
                let mut ok = true;
                for (pat, hay) in [
                    (r.app_pattern.as_deref(), snap.window.app_name.as_str()),
                    (r.title_pattern.as_deref(), snap.window.window_title.as_str()),
                    (r.url_pattern.as_deref(), snap.window.url.as_deref().unwrap_or("")),
                    (r.text_regex.as_deref(), snap.combined_text.as_str()),
                ] {
                    if let Some(p) = pat {
                        let re = regex::RegexBuilder::new(p)
                            .case_insensitive(true)
                            .build()
                            .unwrap();
                        if !re.is_match(hay) {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    hits_old += 1;
                }
            }
        }
        let old_us = t0.elapsed().as_secs_f64() * 1e6 / old_iters as f64;

        let mut engine = TriggerEngine::default();
        let _ = engine.evaluate(&snap, &rules, now);
        let new_iters = 20_000u32;
        let t1 = Instant::now();
        let mut hits_new = 0usize;
        for _ in 0..new_iters {
            hits_new += black_box(engine.evaluate(&snap, &rules, now).len());
        }
        let new_us = t1.elapsed().as_secs_f64() * 1e6 / new_iters as f64;
        println!(
            "BENCH TriggerEngine (8 rules x 4 regexes): old={old_us:.1}us new={new_us:.3}us speedup={:.1}x (hits={hits_old}/{hits_new})",
            old_us / new_us.max(1e-6)
        );
    }
}
