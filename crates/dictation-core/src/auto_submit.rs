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
    /// True when the adapter matched a specific AI prompt surface inside a host app (e.g.
    /// `code-editor-chat` in VS Code Copilot Chat or `terminal-agent` running `aider` in Ghostty),
    /// so it does not require the host app name itself to appear in `dictation_auto_submit_apps`.
    pub is_surface_specific: bool,
}

/// Default allowlist of AI agent, chat prompt, and launcher apps eligible for Smart Turn auto-submit.
/// Kept in sync with `crates/adapters/src/builtin_manifests.rs` (`orca`, `antigravity`, `ai-chat-agent`).
/// Note: `Spotlight` is intentionally excluded because `system-utility` disables auto-submit there.
pub fn default_auto_submit_apps() -> Vec<String> {
    [
        "Orca",
        "Claude",
        "Codex",
        "ChatGPT",
        "Cursor",
        "Antigravity",
        "Windsurf",
        "Perplexity",
        "Gemini",
        "Raycast",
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
    const PASSWORD_MANAGERS: &[&str] = &[
        "1password",
        "bitwarden",
        "keychain access",
        "passwords",
        "keepass",
        "lastpass",
        "dashlane",
    ];
    if PASSWORD_MANAGERS.iter().any(|s| app == *s || app.starts_with(s)) {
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
    let title = window_title.trim().to_lowercase();
    let url_l = url.unwrap_or("").trim().to_lowercase();
    let is_keyword_only_web = is_browser
        && (url_l.contains("slack.com")
            || url_l.contains("discord.com")
            || url_l.contains("github.com")
            || url_l.contains("linear.app"));

    // For `KeywordOnly` adapters (Slack, Terminals, GitHub/Linear web), never upgrade via window
    // `title` substring — otherwise Slack `#claude-code` or a shell titled `~/mycode/claude`
    // would silently auto-submit! Only match `app_name`, or browser `url` when not on a
    // keyword-only web domain.
    // For `AutoSubmit` adapters (e.g. Orca, Cursor, Ghostty running Claude Code), honor user
    // opt-out when `allowlist` is non-empty (an empty allowlist trusts the adapter hint directly).
    let matches_allowlist_for_upgrade = allowlist.iter().any(|entry| {
        let needle = entry.trim().to_lowercase();
        if needle.is_empty() {
            return false;
        }
        if app.contains(&needle) {
            return true;
        }
        if is_browser && !is_keyword_only_web && url_l.contains(&needle) {
            return true;
        }
        false
    });
    let matches_allowlist_for_opt_in = hint.is_surface_specific
        || allowlist.is_empty()
        || allowlist.iter().any(|entry| {
            let needle = entry.trim().to_lowercase();
            !needle.is_empty()
                && (app.contains(&needle)
                    || url_l.contains(&needle)
                    || title.contains(&needle))
        });

    let effective_policy = match hint.policy {
        DictationSubmitPolicy::AutoSubmit => {
            if auto_submit_enabled && matches_allowlist_for_opt_in {
                DictationSubmitPolicy::AutoSubmit
            } else if keyword_enabled {
                DictationSubmitPolicy::KeywordOnly
            } else {
                DictationSubmitPolicy::Disabled
            }
        }
        DictationSubmitPolicy::KeywordOnly => {
            if matches_allowlist_for_upgrade && auto_submit_enabled {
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
    const NEVER_EXACT_APPS: &[&str] = &[
        "passwords",
        "spotlight",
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
        "goland",
        "pycharm",
        "rustrover",
        "code",
    ];
    const NEVER_PREFIX_APPS: &[&str] = &[
        "1password",
        "bitwarden",
        "keychain access",
        "keepass",
        "lastpass",
        "dashlane",
        "intellij",
        "zed",
        "sublime text",
        "visual studio code",
    ];
    if NEVER_EXACT_APPS.iter().any(|s| app == *s)
        || NEVER_PREFIX_APPS
            .iter()
            .any(|s| app == *s || app.starts_with(s))
    {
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

    // Keyword-only web domains (GitHub PRs, Slack web, Discord web, Linear web) must NOT be
    // upgraded to AutoSubmit merely because a PR or channel title mentions "Claude" or "Orca".
    let is_keyword_only_web = is_browser
        && (url_l.contains("slack.com")
            || url_l.contains("discord.com")
            || url_l.contains("github.com")
            || url_l.contains("linear.app"));

    let matches_allowlist = !is_keyword_only_web
        && allowlist.iter().any(|entry| {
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

/// Computes the number of Unicode characters to backspace when stripping a trailing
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
    // Preserve any leading whitespace that was already typed into the target app so we only
    // backspace the trailing keyword instead of backspacing & retyping the entire prompt.
    let leading_ws_len = typed_text.len() - typed_text.trim_start().len();
    let target_in_app = if leading_ws_len > 0 {
        format!("{}{}", &typed_text[..leading_ws_len], cleaned)
    } else {
        cleaned.clone()
    };
    let old_chars: Vec<char> = typed_text.chars().collect();
    let new_chars: Vec<char> = target_in_app.chars().collect();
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
                .map(|w| w.to_lowercase())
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
            tokens.push((start, idx, typed_text[start..idx].to_lowercase()));
        }
    }
    if let Some(start) = cur_start {
        tokens.push((start, typed_text.len(), typed_text[start..].to_lowercase()));
    }
    if tokens.is_empty() {
        return None;
    }

    const CODE_PREFIX_GUARDS: &[&str] = &[
        "feature", "boolean", "cli", "debug", "launch", "experiment", "rollout", "config", "a",
        "the", "this", "that",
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
            // Require strictly horizontal whitespace between words of a multi-word flag phrase so
            // sentence boundaries ("Look at that flag. Bug is...") or identifiers ("flag-bug",
            // "flag/bug") never false-trigger and delete user text.
            let internal_gaps_ok = (0..phrase_words.len().saturating_sub(1)).all(|k| {
                let gap = &typed_text[tokens[i + k].1..tokens[i + k + 1].0];
                !gap.is_empty() && gap.chars().all(|c| c == ' ' || c == '\t')
            });
            if !internal_gaps_ok {
                continue;
            }
            // Guard against technical phrases like "fix the feature flag bug" or "we have a flag bug".
            if phrase_words[0] == "flag" && i > 0 {
                let prev_gap = &typed_text[tokens[i - 1].1..tokens[i].0];
                let separated_by_boundary = prev_gap.chars().any(|c| {
                    matches!(c, ',' | '.' | '?' | '!' | ';' | ':' | '\n' | '\r' | '—' | '–')
                });
                if !separated_by_boundary
                    && CODE_PREFIX_GUARDS.contains(&tokens[i - 1].2.as_str())
                {
                    continue;
                }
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

        // Sentence boundaries, hyphenated/slashed tokens, and prose ("a flag bug") must not false-trigger.
        for benign in [
            "Look at that flag. Bug is in parser.",
            "Fix the flag-bug handler.",
            "Open flag/bug in the repo.",
            "We have a flag bug in prod.",
        ] {
            assert!(
                detect_voice_flag_phrase(benign, spec).is_none(),
                "benign prose `{benign}` must not false-trigger voice flagging"
            );
        }
    }

    #[test]
    fn slack_terminal_and_github_titles_never_upgrade_to_auto_submit_and_opt_out_works() {
        let allow = default_auto_submit_apps();

        // Slack channel `#claude-code` with KeywordOnly adapter hint must stay KeywordOnly!
        let slack_claude = resolve_dictation_submit_policy_with_adapter(
            "Slack",
            "#claude-code",
            None,
            &allow,
            true,
            true,
            Some(AdapterSubmitHint {
                policy: DictationSubmitPolicy::KeywordOnly,
                submit_key: SubmitKeyKind::Return,
                accelerate_on_switch: false,
                is_surface_specific: false,
            }),
        );
        assert_eq!(slack_claude.policy, DictationSubmitPolicy::KeywordOnly);

        // Terminal titled `~/mycode/orca` with KeywordOnly adapter hint must stay KeywordOnly!
        let term_orca = resolve_dictation_submit_policy_with_adapter(
            "Ghostty",
            "~/mycode/orca",
            None,
            &allow,
            true,
            true,
            Some(AdapterSubmitHint {
                policy: DictationSubmitPolicy::KeywordOnly,
                submit_key: SubmitKeyKind::Return,
                accelerate_on_switch: false,
                is_surface_specific: false,
            }),
        );
        assert_eq!(term_orca.policy, DictationSubmitPolicy::KeywordOnly);

        // GitHub PR in Chrome titled "Fix Claude bug" must stay KeywordOnly!
        let gh_claude = resolve_dictation_submit_policy(
            "Google Chrome",
            "Fix Claude bug · Pull Request #42",
            Some("https://github.com/acme/repo/pull/42"),
            &allow,
            true,
            true,
        );
        assert_eq!(gh_claude.policy, DictationSubmitPolicy::KeywordOnly);
        assert_eq!(gh_claude.submit_key, SubmitKeyKind::CmdReturn);

        // Removing an app from a non-empty Settings allowlist opts it out even with an AutoSubmit adapter.
        let without_cursor: Vec<String> = allow
            .iter()
            .filter(|a| !a.eq_ignore_ascii_case("Cursor"))
            .cloned()
            .collect();
        let cursor_opt_out = resolve_dictation_submit_policy_with_adapter(
            "Cursor",
            "main.rs",
            None,
            &without_cursor,
            true,
            true,
            Some(AdapterSubmitHint {
                policy: DictationSubmitPolicy::AutoSubmit,
                submit_key: SubmitKeyKind::Return,
                accelerate_on_switch: true,
                is_surface_specific: false,
            }),
        );
        assert_eq!(cursor_opt_out.policy, DictationSubmitPolicy::KeywordOnly);

        // Surface-specific adapter (e.g. VS Code Copilot Chat) honors AutoSubmit without
        // requiring "Visual Studio Code" to be allowlisted.
        let vscode_chat = resolve_dictation_submit_policy_with_adapter(
            "Visual Studio Code",
            "app.rs — computer-hud",
            None,
            &allow,
            true,
            true,
            Some(AdapterSubmitHint {
                policy: DictationSubmitPolicy::AutoSubmit,
                submit_key: SubmitKeyKind::Return,
                accelerate_on_switch: true,
                is_surface_specific: true,
            }),
        );
        assert_eq!(vscode_chat.policy, DictationSubmitPolicy::AutoSubmit);

        // Spotlight is excluded from default allowlist and disabled (matching `system-utility`).
        assert!(!allow.iter().any(|a| a.eq_ignore_ascii_case("Spotlight")));
        let spotlight =
            resolve_dictation_submit_policy("Spotlight", "", None, &allow, true, true);
        assert_eq!(spotlight.policy, DictationSubmitPolicy::Disabled);

        // Leading space in `typed_text` must only backspace the trailing keyword, not the entire prompt.
        let (bs, suffix, cleaned) =
            plan_external_keyword_strip(" Run cargo tests, send it.", "send it").unwrap();
        assert_eq!(cleaned, "Run cargo tests");
        assert_eq!(suffix, "");
        assert_eq!(bs, ", send it.".chars().count());
    }
}
