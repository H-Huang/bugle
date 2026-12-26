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
}
