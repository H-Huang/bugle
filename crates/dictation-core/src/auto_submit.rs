/// Per-app submit policy and submit-key resolution for hands-free voice dictation.
///
/// Separates low-blast-radius AI agent / prompt apps (Orca, Claude, ChatGPT, Cursor, Raycast)
/// from higher-blast-radius human chat / shell apps (Slack, Discord, Terminal) and long-form
/// editors (VS Code, Notion, Docs, Mail) so Smart Turn auto-submit never fires in the wrong place.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictationSubmitPolicy {
    /// Smart Turn countdown + spoken keyword (`"send it"`) + explicit Send Now shortcut.
    AutoSubmit,
    /// Spoken keyword (`"send it"`) + explicit Send Now shortcut only; never auto-submits on silence.
    KeywordOnly,
    /// Never auto-submit (code editors, docs, mail, password managers).
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitKeyKind {
    /// Standard Return / Enter key.
    Return,
    /// Command+Return (macOS) / Ctrl+Return (Windows/Linux) for apps where plain Enter inserts a newline.
    CmdReturn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DictationSubmitResolution {
    pub policy: DictationSubmitPolicy,
    pub submit_key: SubmitKeyKind,
    /// Whether this target is safe for background/pane-targeted submit when the user switches contexts
    /// during an active Smart Turn countdown.
    pub can_accelerate_on_switch: bool,
}

/// Optional adapter-derived submit policy passed from `AdapterRegistry::resolve` so a single
/// manifest controls both built-in and third-party app submission behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdapterSubmitHint {
    pub policy: DictationSubmitPolicy,
    pub submit_key: SubmitKeyKind,
    pub accelerate_on_switch: bool,
}

/// Default allowlist of AI agent, chat prompt, and launcher apps eligible for Smart Turn auto-submit.
pub fn default_auto_submit_apps() -> Vec<String> {
    [
        "Orca",
        "Claude",
        "ChatGPT",
        "Cursor",
        "Antigravity",
        "Windsurf",
        "Perplexity",
        "Raycast",
        "Spotlight",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect()
}

/// Resolves the submit policy and submit key for a focused external application, honoring a
/// matched `AdapterSubmitHint` from `AdapterRegistry` when available while preserving hard
/// password-manager blocks and user Settings allowlist overrides.
pub fn resolve_dictation_submit_policy_with_adapter(
    app_name: &str,
    window_title: &str,
    url: Option<&str>,
    allowlist: &[String],
    auto_submit_enabled: bool,
    keyword_enabled: bool,
    adapter_hint: Option<AdapterSubmitHint>,
) -> DictationSubmitResolution {
    let app = app_name.trim().to_lowercase();
    const PASSWORD_MANAGERS: &[&str] = &["1password", "bitwarden", "keychain access", "passwords"];
    if PASSWORD_MANAGERS.iter().any(|s| app == *s) {
        return DictationSubmitResolution {
            policy: DictationSubmitPolicy::Disabled,
            submit_key: SubmitKeyKind::Return,
            can_accelerate_on_switch: false,
        };
    }

    let Some(hint) = adapter_hint else {
        return resolve_dictation_submit_policy(
            app_name,
            window_title,
            url,
            allowlist,
            auto_submit_enabled,
            keyword_enabled,
        );
    };

    let title = window_title.trim().to_lowercase();
    let url_l = url.unwrap_or("").trim().to_lowercase();
    let matches_allowlist = allowlist.iter().any(|entry| {
        let needle = entry.trim().to_lowercase();
        !needle.is_empty()
            && (app.contains(&needle) || url_l.contains(&needle) || title.contains(&needle))
    });

    let effective_policy = match hint.policy {
        DictationSubmitPolicy::AutoSubmit => {
            if auto_submit_enabled {
                DictationSubmitPolicy::AutoSubmit
            } else if keyword_enabled {
                DictationSubmitPolicy::KeywordOnly
            } else {
                DictationSubmitPolicy::Disabled
            }
        }
        DictationSubmitPolicy::KeywordOnly => {
            if matches_allowlist && auto_submit_enabled {
                DictationSubmitPolicy::AutoSubmit
            } else if keyword_enabled {
                DictationSubmitPolicy::KeywordOnly
            } else {
                DictationSubmitPolicy::Disabled
            }
        }
        DictationSubmitPolicy::Disabled => DictationSubmitPolicy::Disabled,
    };

    DictationSubmitResolution {
        policy: effective_policy,
        submit_key: hint.submit_key,
        can_accelerate_on_switch: effective_policy == DictationSubmitPolicy::AutoSubmit
            && hint.accelerate_on_switch,
    }
}

/// Resolves the submit policy and submit key for a focused external application.
pub fn resolve_dictation_submit_policy(
    app_name: &str,
    window_title: &str,
    url: Option<&str>,
    allowlist: &[String],
    auto_submit_enabled: bool,
    keyword_enabled: bool,
) -> DictationSubmitResolution {
    let app = app_name.trim().to_lowercase();
    let title = window_title.trim().to_lowercase();
    let url_l = url.unwrap_or("").trim().to_lowercase();

    // Never auto-submit in password managers, mail clients, or long-form document/code editors.
    const NEVER_APPS: &[&str] = &[
        "1password",
        "bitwarden",
        "keychain access",
        "passwords",
        "mail",
        "superhuman",
        "outlook",
        "spark",
        "notion",
        "obsidian",
        "notes",
        "pages",
        "microsoft word",
        "xcode",
        "intellij",
        "goland",
        "pycharm",
        "rustrover",
        "zed",
        "sublime text",
        "visual studio code",
        "code",
    ];
    if NEVER_APPS.iter().any(|s| app == *s) {
        return DictationSubmitResolution {
            policy: DictationSubmitPolicy::Disabled,
            submit_key: SubmitKeyKind::Return,
            can_accelerate_on_switch: false,
        };
    }

    // Check web apps that use Cmd+Return for submitting comments (GitHub PR/Issues, Linear, Jira).
    let is_cmd_enter_web = url_l.contains("github.com")
        || url_l.contains("linear.app")
        || url_l.contains("atlassian.net");
    let submit_key = if is_cmd_enter_web || app == "linear" {
        SubmitKeyKind::CmdReturn
    } else {
        SubmitKeyKind::Return
    };

    // Check browser AI chat URLs (ChatGPT, Claude.ai, Perplexity, Gemini) even when app_name is Chrome/Arc/Safari.
    const BROWSER_APPS: &[&str] = &[
        "google chrome",
        "chrome",
        "arc",
        "safari",
        "firefox",
        "brave browser",
        "microsoft edge",
        "dia",
        "comet",
    ];
    let is_browser = BROWSER_APPS.iter().any(|b| app == *b);

    let matches_allowlist = allowlist.iter().any(|entry| {
        let needle = entry.trim().to_lowercase();
        if needle.is_empty() {
            return false;
        }
        if app.contains(&needle) {
            return true;
        }
        if is_browser && (url_l.contains(&needle) || title.contains(&needle)) {
            return true;
        }
        false
    });

    if matches_allowlist {
        let policy = if auto_submit_enabled {
            DictationSubmitPolicy::AutoSubmit
        } else if keyword_enabled {
            DictationSubmitPolicy::KeywordOnly
        } else {
            DictationSubmitPolicy::Disabled
        };
        return DictationSubmitResolution {
            policy,
            submit_key,
            can_accelerate_on_switch: policy == DictationSubmitPolicy::AutoSubmit,
        };
    }

    // Human chat apps & terminals: keyword-only (never auto-submit on silence!).
    const KEYWORD_ONLY_APPS: &[&str] = &[
        "slack",
        "discord",
        "messages",
        "telegram",
        "whatsapp",
        "signal",
        "microsoft teams",
        "zoom",
        "terminal",
        "iterm",
        "iterm2",
        "warp",
        "alacritty",
        "kitty",
        "ghostty",
        "wezterm",
        "linear",
    ];
    let is_keyword_only_web = is_browser
        && (url_l.contains("slack.com")
            || url_l.contains("discord.com")
            || url_l.contains("github.com")
            || url_l.contains("linear.app"));

    if KEYWORD_ONLY_APPS.iter().any(|k| app.contains(k)) || is_keyword_only_web {
        return DictationSubmitResolution {
            policy: if keyword_enabled {
                DictationSubmitPolicy::KeywordOnly
            } else {
                DictationSubmitPolicy::Disabled
            },
            submit_key,
            can_accelerate_on_switch: false,
        };
    }

    DictationSubmitResolution {
        policy: DictationSubmitPolicy::Disabled,
        submit_key,
        can_accelerate_on_switch: false,
    }
}

/// Computes the number of UTF-16 code units / characters to backspace when stripping a trailing
/// spoken submit keyword from live-typed text in an external app.
///
/// Returns `Some((backspace_count, replacement_suffix, cleaned_text))` when `typed_text` ends
/// with a configured keyword and stripping it leaves non-empty text to submit.
pub fn plan_external_keyword_strip(
    typed_text: &str,
    keyword_spec: &str,
) -> Option<(usize, String, String)> {
    let matched = crate::match_trailing_send_keyword(typed_text, keyword_spec)?;
    let cleaned = matched.stripped_prompt.trim().to_string();
    if cleaned.is_empty() {
        return None;
    }
    let old_chars: Vec<char> = typed_text.chars().collect();
    let new_chars: Vec<char> = cleaned.chars().collect();
    let mut common = 0usize;
    while common < old_chars.len()
        && common < new_chars.len()
        && old_chars[common] == new_chars[common]
    {
        common += 1;
    }
    let backspaces = old_chars.len().saturating_sub(common);
    let suffix: String = new_chars[common..].iter().collect();
    Some((backspaces, suffix, cleaned))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceFlagPhraseMatch {
    /// Exact Unicode char count to backspace from `typed_text` so the spoken flag command
    /// (and its spoken bug commentary) never stays typed in the target app.
    pub backspaces: usize,
    /// Optional suffix to re-type after backspacing (typically empty).
    pub suffix: String,
    /// Remaining dictated text before the flag command (empty if standalone).
    pub cleaned_prefix: String,
    /// Spoken bug commentary that followed the trigger phrase (empty if only the phrase was said).
    pub spoken_note: String,
    /// The configured phrase that matched (normalized lowercase).
    pub matched_phrase: String,
}

/// Detects an easy-to-say spoken flag command (e.g., `"flag bug, it dropped kubernetes"` or
/// `"flag issue"`) inside live dictation text, returning exact backspace counts to erase the
/// command from the target app plus the extracted spoken note.
pub fn detect_voice_flag_phrase(
    typed_text: &str,
    phrases_spec: &str,
) -> Option<VoiceFlagPhraseMatch> {
    let mut phrases: Vec<(String, Vec<String>)> = phrases_spec
        .split([',', '\n', ';', '|'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|raw| {
            let words: Vec<String> = raw
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .map(|w| w.to_ascii_lowercase())
                .collect();
            (words.join(" "), words)
        })
        .filter(|(_, words)| !words.is_empty())
        .collect();
    if phrases.is_empty() {
        return None;
    }
    // Prefer longer phrases first when overlapping at the same start word.
    phrases.sort_by_key(|a| std::cmp::Reverse(a.1.len()));

    // Extract `(start_byte, end_byte, lowercase_word)` spans from `typed_text`.
    let mut tokens: Vec<(usize, usize, String)> = Vec::new();
    let mut cur_start: Option<usize> = None;
    for (idx, ch) in typed_text.char_indices() {
        if ch.is_alphanumeric() {
            if cur_start.is_none() {
                cur_start = Some(idx);
            }
        } else if let Some(start) = cur_start.take() {
            tokens.push((start, idx, typed_text[start..idx].to_ascii_lowercase()));
        }
    }
    if let Some(start) = cur_start {
        tokens.push((
            start,
            typed_text.len(),
            typed_text[start..].to_ascii_lowercase(),
        ));
    }
    if tokens.is_empty() {
        return None;
    }

    const CODE_PREFIX_GUARDS: &[&str] = &[
        "feature", "boolean", "cli", "debug", "launch", "experiment", "rollout", "config",
    ];

    // Scan right-to-left so the latest spoken flag command in an utterance wins.
    let mut found: Option<(usize, usize, String)> = None;
    'outer: for i in (0..tokens.len()).rev() {
        for (phrase_str, phrase_words) in &phrases {
            if i + phrase_words.len() > tokens.len() {
                continue;
            }
            let matches = phrase_words
                .iter()
                .enumerate()
                .all(|(k, w)| tokens[i + k].2 == *w);
            if !matches {
                continue;
            }
            // Guard against technical phrases like "fix the feature flag bug".
            if phrase_words[0] == "flag"
                && i > 0
                && CODE_PREFIX_GUARDS.contains(&tokens[i - 1].2.as_str())
            {
                continue;
            }
            let start_byte = tokens[i].0;
            let end_byte = tokens[i + phrase_words.len() - 1].1;
            found = Some((start_byte, end_byte, phrase_str.clone()));
            break 'outer;
        }
    }

    let (start_byte, end_byte, matched_phrase) = found?;

    let cleaned_prefix = typed_text[..start_byte]
        .trim_end_matches(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ':' | '-' | '—'))
        .trim_end()
        .to_string();

    let spoken_note = typed_text[end_byte..]
        .trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, ',' | ':' | ';' | '-' | '—' | '.' | '!' | '?')
        })
        .trim()
        .to_string();

    let old_chars: Vec<char> = typed_text.chars().collect();
    let new_chars: Vec<char> = cleaned_prefix.chars().collect();
    let mut common = 0usize;
    while common < old_chars.len()
        && common < new_chars.len()
        && old_chars[common] == new_chars[common]
    {
        common += 1;
    }
    let backspaces = old_chars.len().saturating_sub(common);
    let suffix: String = new_chars[common..].iter().collect();

    Some(VoiceFlagPhraseMatch {
        backspaces,
        suffix,
        cleaned_prefix,
        spoken_note,
        matched_phrase,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_orca_and_browser_ai_chats_as_auto_submit() {
        let allow = default_auto_submit_apps();
        let orca = resolve_dictation_submit_policy("Orca", "computer-hud", None, &allow, true, true);
        assert_eq!(orca.policy, DictationSubmitPolicy::AutoSubmit);
        assert_eq!(orca.submit_key, SubmitKeyKind::Return);
        assert!(orca.can_accelerate_on_switch);

        let claude_web = resolve_dictation_submit_policy(
            "Google Chrome",
            "Claude",
            Some("https://claude.ai/chat/123"),
            &allow,
            true,
            true,
        );
        assert_eq!(claude_web.policy, DictationSubmitPolicy::AutoSubmit);
        assert!(claude_web.can_accelerate_on_switch);
    }

    #[test]
    fn keeps_slack_terminals_and_github_keyword_only_and_disables_editors() {
        let allow = default_auto_submit_apps();

        let slack = resolve_dictation_submit_policy("Slack", "#eng", None, &allow, true, true);
        assert_eq!(slack.policy, DictationSubmitPolicy::KeywordOnly);
        assert!(!slack.can_accelerate_on_switch);

        let term = resolve_dictation_submit_policy("Ghostty", "zsh", None, &allow, true, true);
        assert_eq!(term.policy, DictationSubmitPolicy::KeywordOnly);

        let gh = resolve_dictation_submit_policy(
            "Arc",
            "PR #42",
            Some("https://github.com/H-Huang/computer-hud/pull/42"),
            &allow,
            true,
            true,
        );
        assert_eq!(gh.policy, DictationSubmitPolicy::KeywordOnly);
        assert_eq!(gh.submit_key, SubmitKeyKind::CmdReturn);

        let vscode = resolve_dictation_submit_policy(
            "Visual Studio Code",
            "lib.rs",
            None,
            &allow,
            true,
            true,
        );
        assert_eq!(vscode.policy, DictationSubmitPolicy::Disabled);

        let pw = resolve_dictation_submit_policy("1Password", "Vault", None, &allow, true, true);
        assert_eq!(pw.policy, DictationSubmitPolicy::Disabled);
    }

    #[test]
    fn respects_auto_submit_disabled_flag_by_falling_back_to_keyword_only() {
        let allow = default_auto_submit_apps();
        let orca =
            resolve_dictation_submit_policy("Orca", "computer-hud", None, &allow, false, true);
        assert_eq!(orca.policy, DictationSubmitPolicy::KeywordOnly);
        assert!(!orca.can_accelerate_on_switch);
    }

    #[test]
    fn plans_exact_backspace_strip_for_trailing_send_keyword() {
        let (bs, suffix, cleaned) =
            plan_external_keyword_strip("Run cargo tests, send it.", "send it").unwrap();
        assert_eq!(cleaned, "Run cargo tests");
        assert_eq!(suffix, "");
        assert_eq!(bs, ", send it.".chars().count());
    }

    #[test]
    fn detects_voice_flag_phrases_with_and_without_note_and_guards_code_terms() {
        let spec = "flag bug, flag issue";

        let m1 = detect_voice_flag_phrase(
            "Deploy the cluster, flag bug: it dropped kubernetes.",
            spec,
        )
        .expect("should match trailing flag bug with note");
        assert_eq!(m1.cleaned_prefix, "Deploy the cluster");
        assert_eq!(m1.spoken_note, "it dropped kubernetes.");
        assert_eq!(m1.matched_phrase, "flag bug");
        assert_eq!(
            m1.backspaces,
            ", flag bug: it dropped kubernetes.".chars().count()
        );

        let m2 = detect_voice_flag_phrase("Flag issue!", spec).expect("standalone phrase");
        assert_eq!(m2.cleaned_prefix, "");
        assert_eq!(m2.spoken_note, "");
        assert_eq!(m2.backspaces, "Flag issue!".chars().count());

        let m3 = detect_voice_flag_phrase(
            "Let's fix the feature flag bug in settings before release.",
            spec,
        );
        assert!(
            m3.is_none(),
            "technical 'feature flag bug' must not false-trigger voice flagging"
        );
    }
}
