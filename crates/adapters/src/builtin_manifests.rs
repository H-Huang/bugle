//! Bundled built-in `AdapterManifest` definitions — single source of truth for per-app policies.
//!
//! Key distinction:
//! - **Natural-language agent surfaces** (`orca`, `antigravity`, `terminal-agent`, `ai-chat-agent`)
//!   use `AdapterSpeechMode::NaturalLanguage` and allow Smart Turn auto-submit.
//! - **Raw shell terminals** (`terminal`: Ghostty, iTerm2, Warp, Terminal, etc. when not running
//!   an interactive agent) use `AdapterSpeechMode::CommandTranslate` and route voice to Ask HUD
//!   by default so spoken English is never dumped raw into bash/zsh.
//! - **Code editors** (`code-editor`: VS Code, Xcode, Zed, JetBrains) allow natural-language
//!   dictation when focused in chat/inputs, with `submit_mode: Disabled` so code never auto-submits.
//!
//! Users can override any built-in by placing an `adapter.json` with the same `id` in
//! `<config>/bugle/adapters/`, or add brand-new adapters for any third-party app.

use hud_sdk::{
    AdapterActionSpec, AdapterBriefFormat, AdapterCapability, AdapterCategory, AdapterContextPolicy,
    AdapterHudPolicy, AdapterManifest, AdapterMatchRule, AdapterPromptStyle, AdapterRuntime,
    AdapterSpeechMode, AdapterSubmitKey, AdapterSubmitMode, AdapterSubmitPolicy,
    AdapterVoicePolicy, AdapterVoiceRoute,
};

fn vec_s(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// Returns the ordered set of built-in adapter manifests registered at startup.
pub fn builtin_adapter_manifests() -> Vec<AdapterManifest> {
    vec![
        orca_manifest(),
        antigravity_manifest(),
        terminal_agent_manifest(),
        meeting_manifest(),
        slack_manifest(),
        video_learning_manifest(),
        code_editor_chat_manifest(),
        ai_chat_agent_manifest(),
        code_editor_manifest(),
        terminal_manifest(),
        code_review_manifest(),
        messaging_manifest(),
        system_utility_manifest(),
        browser_manifest(),
        generic_manifest(),
    ]
}

const TERMINAL_APP_NAMES: &[&str] = &[
    "Ghostty",
    "iTerm2",
    "iTerm",
    "Warp",
    "Terminal",
    "Alacritty",
    "kitty",
    "WezTerm",
    "Hyper",
    "Rio",
    "Tabby",
];

const TERMINAL_BUNDLE_IDS: &[&str] = &[
    "com.mitchellh.ghostty",
    "com.googlecode.iterm2",
    "dev.warp.Warp-Stable",
    "com.apple.Terminal",
    "org.alacritty",
    "net.kovidgoyal.kitty",
    "com.github.wez.wezterm",
];

pub fn orca_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "orca".to_string(),
        name: "Orca".to_string(),
        version: "1.0.0".to_string(),
        description: "Multi-worktree coding agent workspace with native CLI pane context, live session discovery, natural-language voice, and targeted pane submission.".to_string(),
        category: AdapterCategory::CodingAgent,
        capabilities: vec![
            AdapterCapability::ContextEnrich,
            AdapterCapability::SessionDiscover,
            AdapterCapability::InputSubmit,
            AdapterCapability::PromptDispatch,
        ],
        runtime: AdapterRuntime::Builtin,
        match_rule: AdapterMatchRule {
            bundle_ids: vec_s(&["com.orca.desktop", "sh.orca.app"]),
            app_names: vec_s(&["Orca"]),
            priority: 40,
            ..Default::default()
        },
        context: AdapterContextPolicy::default(),
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::Type,
            speech_mode: AdapterSpeechMode::NaturalLanguage,
            always_on_eligible: true,
            prompt_style: AdapterPromptStyle::CodeTechnical,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: true,
            submit_mode: Some(AdapterSubmitMode::AutoSubmit),
            submit_key: AdapterSubmitKey::AdapterCustom,
            accelerate_on_switch: true,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: false,
            prefer_collapsed: false,
            brief_format: AdapterBriefFormat::PointerSlim,
            ..Default::default()
        },
        actions: vec![
            AdapterActionSpec {
                id: "explain-diff".to_string(),
                label: "Explain diff".to_string(),
                prompt: "Explain the changes currently visible in this worktree and flag any edge cases.".to_string(),
                icon: Some("git-compare".to_string()),
            },
            AdapterActionSpec {
                id: "review-risks".to_string(),
                label: "Review risks".to_string(),
                prompt: "Review the active coding agent output for bugs, regressions, or missing tests.".to_string(),
                icon: Some("shield-alert".to_string()),
            },
        ],
    }
}

pub fn antigravity_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "antigravity".to_string(),
        name: "Antigravity".to_string(),
        version: "1.0.0".to_string(),
        description: "Antigravity coding agent IDE and CLI with natural-language voice, auto-submit, and slim coding briefs.".to_string(),
        category: AdapterCategory::CodingAgent,
        capabilities: vec![
            AdapterCapability::SessionDiscover,
            AdapterCapability::PromptDispatch,
        ],
        runtime: AdapterRuntime::Builtin,
        match_rule: AdapterMatchRule {
            bundle_ids: vec_s(&["com.google.antigravity", "com.antigravity.app"]),
            app_names: vec_s(&["Antigravity"]),
            priority: 35,
            ..Default::default()
        },
        context: AdapterContextPolicy::default(),
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::Type,
            speech_mode: AdapterSpeechMode::NaturalLanguage,
            always_on_eligible: true,
            prompt_style: AdapterPromptStyle::CodeTechnical,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: true,
            submit_mode: Some(AdapterSubmitMode::AutoSubmit),
            submit_key: AdapterSubmitKey::Enter,
            accelerate_on_switch: true,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: false,
            prefer_collapsed: false,
            brief_format: AdapterBriefFormat::PointerSlim,
            ..Default::default()
        },
        actions: Vec::new(),
    }
}

/// Terminal window actively running an interactive natural-language coding agent
/// (Claude Code, Codex, Aider, Amp, OpenCode, Antigravity, Gemini CLI, Goose, Cline).
pub fn terminal_agent_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "terminal-agent".to_string(),
        name: "Terminal Coding Agent".to_string(),
        version: "1.0.0".to_string(),
        description: "Terminal tabs running natural-language coding agents (Claude Code, Codex, Aider, Amp, OpenCode, Gemini CLI). Enables natural-language voice dictation and auto-submit.".to_string(),
        category: AdapterCategory::CodingAgent,
        capabilities: vec![
            AdapterCapability::SessionDiscover,
            AdapterCapability::PromptDispatch,
        ],
        runtime: AdapterRuntime::Builtin,
        match_rule: AdapterMatchRule {
            bundle_ids: vec_s(TERMINAL_BUNDLE_IDS),
            app_names: vec_s(TERMINAL_APP_NAMES),
            title_regex: Some(
                r"(?i)\b(claude|codex|aider|opencode|antigravity|agy|gemini|goose|cline|copilot)\b"
                    .to_string(),
            ),
            child_process_regex: Some(
                r"(?i)\b(claude|claude-code|codex|aider|opencode|antigravity|agy|gemini|goose|cline|copilot)\b"
                    .to_string(),
            ),
            require_title_match: true,
            priority: 30,
            ..Default::default()
        },
        context: AdapterContextPolicy::default(),
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::Type,
            speech_mode: AdapterSpeechMode::NaturalLanguage,
            always_on_eligible: true,
            prompt_style: AdapterPromptStyle::CodeTechnical,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: true,
            submit_mode: Some(AdapterSubmitMode::AutoSubmit),
            submit_key: AdapterSubmitKey::Enter,
            accelerate_on_switch: true,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: false,
            prefer_collapsed: false,
            brief_format: AdapterBriefFormat::PointerSlim,
            ..Default::default()
        },
        actions: vec![AdapterActionSpec {
            id: "explain-agent-output".to_string(),
            label: "Explain output".to_string(),
            prompt: "Explain the coding agent output currently visible in this terminal and highlight next steps or risks.".to_string(),
            icon: Some("terminal".to_string()),
        }],
    }
}

pub fn meeting_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "meeting".to_string(),
        name: "Meetings & Calls".to_string(),
        version: "1.0.0".to_string(),
        description: "Video calls and huddles (Zoom, Google Meet, Teams, Webex, FaceTime, Tuple, Gather). Routes voice to Meeting Mic and disables dictation.".to_string(),
        category: AdapterCategory::Meeting,
        capabilities: Vec::new(),
        runtime: AdapterRuntime::Declarative,
        match_rule: AdapterMatchRule {
            bundle_ids: vec_s(&["us.zoom.xos", "com.apple.FaceTime", "com.microsoft.teams2"]),
            app_names: vec_s(&[
                "zoom.us",
                "Zoom",
                "Microsoft Teams",
                "Webex",
                "FaceTime",
                "Around",
                "Tuple",
                "Whereby",
                "Chime",
                "BlueJeans",
                "GoToMeeting",
            ]),
            url_patterns: vec_s(&[
                "meet.google.com/*",
                "*.zoom.us/*",
                "teams.microsoft.com/*",
                "teams.live.com/*",
                "*.webex.com/*",
                "whereby.com/*",
                "app.gather.town/*",
            ]),
            title_regex: Some(r"(?i)\b(zoom meeting|google meet|slack huddle)\b".to_string()),
            require_title_match: false,
            priority: 30,
            ..Default::default()
        },
        context: AdapterContextPolicy::default(),
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::MeetingMic,
            speech_mode: AdapterSpeechMode::Disabled,
            always_on_eligible: false,
            prompt_style: AdapterPromptStyle::CasualChat,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: false,
            submit_mode: Some(AdapterSubmitMode::Disabled),
            submit_key: AdapterSubmitKey::Enter,
            accelerate_on_switch: false,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: false,
            prefer_collapsed: false,
            brief_format: AdapterBriefFormat::RichText,
            ..Default::default()
        },
        actions: vec![AdapterActionSpec {
            id: "meeting-recap".to_string(),
            label: "Recap last 2m".to_string(),
            prompt: "Summarize the key points, decisions, and action items from the last 2 minutes of this meeting.".to_string(),
            icon: Some("sparkles".to_string()),
        }],
    }
}

pub fn slack_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "slack".to_string(),
        name: "Slack".to_string(),
        version: "1.0.0".to_string(),
        description: "Slack desktop and web app. Extracts channel/workspace context, uses natural-language chat dictation, and restricts submit to spoken keyword only.".to_string(),
        category: AdapterCategory::Messaging,
        capabilities: vec![AdapterCapability::ContextEnrich],
        runtime: AdapterRuntime::Declarative,
        match_rule: AdapterMatchRule {
            bundle_ids: vec_s(&["com.tinyspeck.slackmacgap"]),
            app_names: vec_s(&["Slack"]),
            url_patterns: vec_s(&["app.slack.com/*"]),
            priority: 25,
            ..Default::default()
        },
        context: AdapterContextPolicy {
            title_regex: Some(
                r"^(?P<channel>.+?)\s+[-–|]\s+(?P<workspace>.+?)\s+[-–|]\s+Slack$".to_string(),
            ),
            context_key_template: Some("slack:{{workspace}}:{{channel}}".to_string()),
            context_label_template: Some("{{workspace}} / {{channel}}".to_string()),
            prefer_ocr_over_ax: false,
            ignore_audio_capture: false,
        },
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::Auto,
            speech_mode: AdapterSpeechMode::NaturalLanguage,
            always_on_eligible: false,
            prompt_style: AdapterPromptStyle::CasualChat,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: false,
            submit_mode: Some(AdapterSubmitMode::KeywordOnly),
            submit_key: AdapterSubmitKey::Enter,
            accelerate_on_switch: false,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: true,
            prefer_collapsed: false,
            brief_format: AdapterBriefFormat::RichText,
            ..Default::default()
        },
        actions: vec![
            AdapterActionSpec {
                id: "draft-reply".to_string(),
                label: "Draft reply".to_string(),
                prompt: "Draft a concise, helpful reply to the visible Slack conversation.".to_string(),
                icon: Some("reply".to_string()),
            },
            AdapterActionSpec {
                id: "summarize-thread".to_string(),
                label: "Summarize thread".to_string(),
                prompt: "Summarize the visible Slack thread with open questions and next steps.".to_string(),
                icon: Some("list".to_string()),
            },
        ],
    }
}

/// Video, lecture, and podcast learning surfaces (YouTube, Coursera, Udemy, Vimeo, Twitch, etc.).
/// Recommends the Live Transcript drawer for real-time captions & inspection without misclassifying
/// media playback as an active live meeting or interview.
pub fn video_learning_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "video-learning".to_string(),
        name: "Video & Learning".to_string(),
        version: "1.0.0".to_string(),
        description: "YouTube, Coursera, Udemy, Vimeo, Twitch, Khan Academy, and podcast web players. Recommends the live Transcript drawer for system-audio captions while keeping voice routed to Ask HUD.".to_string(),
        category: AdapterCategory::Media,
        capabilities: Vec::new(),
        runtime: AdapterRuntime::Declarative,
        match_rule: AdapterMatchRule {
            url_patterns: vec_s(&[
                "youtube.com/*",
                "youtu.be/*",
                "coursera.org/*",
                "udemy.com/*",
                "vimeo.com/*",
                "twitch.tv/*",
                "edx.org/*",
                "khanacademy.org/*",
                "pluralsight.com/*",
                "frontendmasters.com/*",
                "podcasts.apple.com/*",
                "open.spotify.com/episode/*",
            ]),
            priority: 24,
            ..Default::default()
        },
        context: AdapterContextPolicy {
            prefer_ocr_over_ax: true,
            ..Default::default()
        },
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::Ask,
            speech_mode: AdapterSpeechMode::NaturalLanguage,
            always_on_eligible: false,
            prompt_style: AdapterPromptStyle::Default,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: false,
            submit_mode: Some(AdapterSubmitMode::Disabled),
            submit_key: AdapterSubmitKey::Enter,
            accelerate_on_switch: false,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: true,
            prefer_collapsed: false,
            prefer_transcript_drawer: true,
            brief_format: AdapterBriefFormat::RichText,
        },
        actions: vec![
            AdapterActionSpec {
                id: "summarize-video".to_string(),
                label: "Summarize video".to_string(),
                prompt: "Summarize the key points from the video and live transcript so far.".to_string(),
                icon: Some("sparkles".to_string()),
            },
            AdapterActionSpec {
                id: "key-concepts".to_string(),
                label: "Key concepts".to_string(),
                prompt: "Explain the technical concepts, terms, or equations currently shown on screen.".to_string(),
                icon: Some("book-open".to_string()),
            },
        ],
    }
}

/// Focus-aware AI chat / assistant panels inside traditional code editors (VS Code Copilot Chat,
/// Zed Assistant, Xcode / JetBrains AI panels). Uses live OS Accessibility focus metadata so
/// speaking inside the AI chat box routes to natural-language voice + Smart Turn auto-submit,
/// while returning focus to a code buffer falls back safely to `code-editor` (`Disabled`).
pub fn code_editor_chat_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "code-editor-chat".to_string(),
        name: "IDE AI Chat & Assistant".to_string(),
        version: "1.0.0".to_string(),
        description: "Focus-aware AI chat/composer panels inside VS Code, Zed, Xcode, and JetBrains IDEs. Enables natural-language voice and Smart Turn auto-submit only when the AI chat box has OS focus.".to_string(),
        category: AdapterCategory::CodingAgent,
        capabilities: Vec::new(),
        runtime: AdapterRuntime::Declarative,
        match_rule: AdapterMatchRule {
            bundle_ids: vec_s(&[
                "com.microsoft.VSCode",
                "com.microsoft.VSCodeInsiders",
                "dev.zed.Zed",
                "com.apple.dt.Xcode",
            ]),
            app_names: vec_s(&[
                "Visual Studio Code",
                "Code",
                "Code - Insiders",
                "Zed",
                "Xcode",
                "IntelliJ IDEA",
                "WebStorm",
                "PyCharm",
                "CLion",
                "RustRover",
                "GoLand",
                "Android Studio",
                "Sublime Text",
            ]),
            focused_element_regex: Some(
                r"(?i)(?:\b(?:copilot|composer|assistant)\b|(?:chat|inline|agent|ai|prompt|claude|codex)[-_ ](?:input|chat|panel|box|prompt|assistant|composer)|ask[-_ ](?:copilot|claude|codex|ai|anything|a[-_ ]question)|(?:^|[\s·:/])(?:chat|agent|prompt)(?:$|[\s·:/]))"
                    .to_string(),
            ),
            require_focused_element_match: true,
            priority: 24,
            ..Default::default()
        },
        context: AdapterContextPolicy::default(),
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::Type,
            speech_mode: AdapterSpeechMode::NaturalLanguage,
            always_on_eligible: true,
            prompt_style: AdapterPromptStyle::CodeTechnical,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: true,
            submit_mode: Some(AdapterSubmitMode::AutoSubmit),
            submit_key: AdapterSubmitKey::Enter,
            accelerate_on_switch: true,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: false,
            prefer_collapsed: false,
            prefer_transcript_drawer: false,
            brief_format: AdapterBriefFormat::PointerSlim,
        },
        actions: vec![AdapterActionSpec {
            id: "explain-code".to_string(),
            label: "Explain code".to_string(),
            prompt: "Explain what this code does and flag any edge cases or bugs.".to_string(),
            icon: Some("code".to_string()),
        }],
    }
}

/// Natural-language AI coding / chat agent apps eligible for Smart Turn auto-submit.
pub fn ai_chat_agent_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "ai-chat-agent".to_string(),
        name: "AI Chat & Coding Agents".to_string(),
        version: "1.0.0".to_string(),
        description: "Cursor, Windsurf, Claude, ChatGPT, Perplexity, Gemini, and Raycast. Natural-language prompt surfaces with Smart Turn auto-submit and slim briefs.".to_string(),
        category: AdapterCategory::CodingAgent,
        capabilities: Vec::new(),
        runtime: AdapterRuntime::Declarative,
        match_rule: AdapterMatchRule {
            bundle_ids: vec_s(&[
                "com.todesktop.230313mzl4w4u92",
                "com.anthropic.claudefordesktop",
                "com.openai.chat",
                "com.openai.codex",
                "com.raycast.macos",
            ]),
            app_names: vec_s(&[
                "Cursor",
                "Windsurf",
                "Claude",
                "Codex",
                "ChatGPT",
                "Perplexity",
                "Raycast",
            ]),
            url_patterns: vec_s(&[
                "claude.ai/*",
                "chatgpt.com/*",
                "chat.openai.com/*",
                "perplexity.ai/*",
                "gemini.google.com/*",
            ]),
            priority: 22,
            ..Default::default()
        },
        context: AdapterContextPolicy::default(),
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::Type,
            speech_mode: AdapterSpeechMode::NaturalLanguage,
            always_on_eligible: true,
            prompt_style: AdapterPromptStyle::CodeTechnical,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: true,
            submit_mode: Some(AdapterSubmitMode::AutoSubmit),
            submit_key: AdapterSubmitKey::Enter,
            accelerate_on_switch: true,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: false,
            prefer_collapsed: false,
            brief_format: AdapterBriefFormat::PointerSlim,
            ..Default::default()
        },
        actions: Vec::new(),
    }
}

/// Traditional code editors where auto-submit must stay OFF so code buffers aren't submitted.
pub fn code_editor_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "code-editor".to_string(),
        name: "Code Editors & IDEs".to_string(),
        version: "1.0.0".to_string(),
        description: "VS Code, Xcode, Zed, JetBrains IDEs, and Sublime Text. Allows natural-language voice in chat/prompt boxes while disabling auto-submit in code buffers.".to_string(),
        category: AdapterCategory::CodingAgent,
        capabilities: Vec::new(),
        runtime: AdapterRuntime::Declarative,
        match_rule: AdapterMatchRule {
            bundle_ids: vec_s(&[
                "com.microsoft.VSCode",
                "com.microsoft.VSCodeInsiders",
                "dev.zed.Zed",
                "com.apple.dt.Xcode",
            ]),
            app_names: vec_s(&[
                "Visual Studio Code",
                "Code",
                "Code - Insiders",
                "Zed",
                "Xcode",
                "IntelliJ IDEA",
                "WebStorm",
                "PyCharm",
                "CLion",
                "RustRover",
                "GoLand",
                "Android Studio",
                "Sublime Text",
            ]),
            priority: 18,
            ..Default::default()
        },
        context: AdapterContextPolicy::default(),
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::Auto,
            speech_mode: AdapterSpeechMode::NaturalLanguage,
            always_on_eligible: true,
            prompt_style: AdapterPromptStyle::CodeTechnical,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: false,
            submit_mode: Some(AdapterSubmitMode::Disabled),
            submit_key: AdapterSubmitKey::Enter,
            accelerate_on_switch: false,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: false,
            prefer_collapsed: false,
            brief_format: AdapterBriefFormat::PointerSlim,
            ..Default::default()
        },
        actions: vec![AdapterActionSpec {
            id: "explain-code".to_string(),
            label: "Explain code".to_string(),
            prompt: "Explain what this code does and flag any edge cases or bugs.".to_string(),
            icon: Some("code".to_string()),
        }],
    }
}

/// Raw shell terminals (bash/zsh/fish). Requires an NL-to-command translation layer rather than
/// raw English dictation, so voice defaults to Ask HUD and never wakes always-on typing.
pub fn terminal_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "terminal".to_string(),
        name: "Shell Terminals & tmux".to_string(),
        version: "1.0.0".to_string(),
        description: "Raw shell terminals (Ghostty, iTerm2, Warp, Terminal, Alacritty, Kitty, WezTerm). Uses Command Translate mode (asks HUD instead of typing raw English into bash/zsh) and keeps auto-submit off. Tabs running Claude/Codex/Aider automatically switch to Terminal Coding Agent.".to_string(),
        category: AdapterCategory::Terminal,
        capabilities: vec![
            AdapterCapability::SessionDiscover,
            AdapterCapability::PromptDispatch,
        ],
        runtime: AdapterRuntime::Builtin,
        match_rule: AdapterMatchRule {
            bundle_ids: vec_s(TERMINAL_BUNDLE_IDS),
            app_names: vec_s(TERMINAL_APP_NAMES),
            priority: 15,
            ..Default::default()
        },
        context: AdapterContextPolicy::default(),
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::Ask,
            speech_mode: AdapterSpeechMode::CommandTranslate,
            always_on_eligible: false,
            prompt_style: AdapterPromptStyle::CodeTechnical,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: false,
            submit_mode: Some(AdapterSubmitMode::Disabled),
            submit_key: AdapterSubmitKey::Enter,
            accelerate_on_switch: false,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: false,
            prefer_collapsed: false,
            brief_format: AdapterBriefFormat::PointerSlim,
            ..Default::default()
        },
        actions: vec![AdapterActionSpec {
            id: "explain-error".to_string(),
            label: "Explain error".to_string(),
            prompt: "Explain the terminal error or stack trace currently on screen and suggest the exact shell command to fix it.".to_string(),
            icon: Some("terminal".to_string()),
        }],
    }
}

/// Code review & issue trackers using Cmd+Enter for submitting comments.
pub fn code_review_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "code-review".to_string(),
        name: "GitHub, Linear & Jira".to_string(),
        version: "1.0.0".to_string(),
        description: "Pull requests and issue trackers (GitHub, GitLab, Linear, Jira). Submits comments via Cmd+Enter on spoken keyword only and offers PR/issue quick actions.".to_string(),
        category: AdapterCategory::Messaging,
        capabilities: Vec::new(),
        runtime: AdapterRuntime::Declarative,
        match_rule: AdapterMatchRule {
            bundle_ids: vec_s(&["com.linear"]),
            app_names: vec_s(&["Linear"]),
            url_patterns: vec_s(&[
                "github.com/*",
                "gitlab.com/*",
                "linear.app/*",
                "*.atlassian.net/*",
            ]),
            priority: 20,
            ..Default::default()
        },
        context: AdapterContextPolicy {
            prefer_ocr_over_ax: true,
            ..Default::default()
        },
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::Auto,
            speech_mode: AdapterSpeechMode::NaturalLanguage,
            always_on_eligible: false,
            prompt_style: AdapterPromptStyle::CodeTechnical,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: false,
            submit_mode: Some(AdapterSubmitMode::KeywordOnly),
            submit_key: AdapterSubmitKey::CmdEnter,
            accelerate_on_switch: false,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: true,
            prefer_collapsed: false,
            brief_format: AdapterBriefFormat::RichText,
            ..Default::default()
        },
        actions: vec![
            AdapterActionSpec {
                id: "summarize-pr".to_string(),
                label: "Summarize PR / Issue".to_string(),
                prompt: "Summarize this pull request or issue, highlight risky changes, and list open questions.".to_string(),
                icon: Some("git-pull-request".to_string()),
            },
            AdapterActionSpec {
                id: "draft-review".to_string(),
                label: "Draft review comment".to_string(),
                prompt: "Draft concise, constructive review comments for the visible diff or discussion.".to_string(),
                icon: Some("message-square".to_string()),
            },
        ],
    }
}

pub fn messaging_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "messaging".to_string(),
        name: "Messaging, Mail & Docs".to_string(),
        version: "1.0.0".to_string(),
        description: "Discord, Messages, Mail, Superhuman, Notion, Obsidian, and Notes. Natural-language prose with keyword-only or manual submit.".to_string(),
        category: AdapterCategory::Messaging,
        capabilities: Vec::new(),
        runtime: AdapterRuntime::Declarative,
        match_rule: AdapterMatchRule {
            bundle_ids: vec_s(&[
                "com.hnc.Discord",
                "com.apple.MobileSMS",
                "com.apple.mail",
                "com.superhuman.Electron",
                "notion.id",
                "md.obsidian",
            ]),
            app_names: vec_s(&[
                "Discord",
                "Messages",
                "Mail",
                "Superhuman",
                "Outlook",
                "Spark",
                "Telegram",
                "WhatsApp",
                "Signal",
                "Notion",
                "Obsidian",
                "Notes",
                "Pages",
                "Microsoft Word",
            ]),
            url_patterns: vec_s(&[
                "mail.google.com/*",
                "discord.com/*",
                "www.notion.so/*",
            ]),
            priority: 10,
            ..Default::default()
        },
        context: AdapterContextPolicy::default(),
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::Auto,
            speech_mode: AdapterSpeechMode::NaturalLanguage,
            always_on_eligible: false,
            prompt_style: AdapterPromptStyle::CasualChat,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: false,
            submit_mode: Some(AdapterSubmitMode::KeywordOnly),
            submit_key: AdapterSubmitKey::Enter,
            accelerate_on_switch: false,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: true,
            prefer_collapsed: false,
            brief_format: AdapterBriefFormat::RichText,
            ..Default::default()
        },
        actions: Vec::new(),
    }
}

/// System utilities, media players, and password managers where HUD suggestions and voice typing stay quiet.
pub fn system_utility_manifest() -> AdapterManifest {
    let mut app_names = vec_s(&[
        "Finder",
        "Dock",
        "WindowManager",
        "Window Server",
        "Control Center",
        "Notification Center",
        "Spotlight",
        "System Settings",
        "System Preferences",
        "Activity Monitor",
        "Music",
        "Apple Music",
        "Spotify",
        "Tidal",
        "Podcasts",
        "Photos",
        "Clock",
        "Calculator",
        "Voice Memos",
        "Screenshot",
        shared_types::brand::APP_NAME,
    ]);
    for blocked in shared_types::PrivacyConfig::default().blocked_apps {
        if !app_names
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(&blocked))
        {
            app_names.push(blocked);
        }
    }

    AdapterManifest {
        schema_version: 1,
        id: "system-utility".to_string(),
        name: "System Utilities & Media".to_string(),
        version: "1.0.0".to_string(),
        description: "Finder, System Settings, Spotlight, media players (Spotify, Music), and password managers (1Password, Keychain). Suppresses ambient pills, auto-submit, and always-on dictation.".to_string(),
        category: AdapterCategory::General,
        capabilities: Vec::new(),
        runtime: AdapterRuntime::Declarative,
        match_rule: AdapterMatchRule {
            bundle_ids: vec_s(&[
                "com.apple.finder",
                "com.apple.systempreferences",
                "com.spotify.client",
                "com.apple.Music",
                "com.1password.1password",
                "com.bitwarden.desktop",
            ]),
            app_names,
            priority: 15,
            ..Default::default()
        },
        context: AdapterContextPolicy {
            ignore_audio_capture: true,
            ..Default::default()
        },
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::Ask,
            speech_mode: AdapterSpeechMode::Disabled,
            always_on_eligible: false,
            prompt_style: AdapterPromptStyle::Default,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: false,
            submit_mode: Some(AdapterSubmitMode::Disabled),
            submit_key: AdapterSubmitKey::Enter,
            accelerate_on_switch: false,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: false,
            prefer_collapsed: true,
            brief_format: AdapterBriefFormat::RichText,
            ..Default::default()
        },
        actions: Vec::new(),
    }
}

pub fn browser_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "browser".to_string(),
        name: "Web Browsers".to_string(),
        version: "1.0.0".to_string(),
        description: "Unified fallback for Chrome, Arc, Safari, Firefox, Brave, Edge, Dia, Comet, Vivaldi, Zen, Orion, and Opera when no site-specific adapter matches.".to_string(),
        category: AdapterCategory::Browser,
        capabilities: Vec::new(),
        runtime: AdapterRuntime::Declarative,
        match_rule: AdapterMatchRule {
            bundle_ids: vec_s(&[
                "com.google.Chrome",
                "com.google.Chrome.canary",
                "company.thebrowser.Browser",
                "com.apple.Safari",
                "org.mozilla.firefox",
                "com.brave.Browser",
                "com.microsoft.edgemac",
            ]),
            app_names: vec_s(&[
                "Google Chrome",
                "Google Chrome Canary",
                "Chrome",
                "Chromium",
                "Arc",
                "Safari",
                "Safari Technology Preview",
                "Firefox",
                "Firefox Developer Edition",
                "Brave Browser",
                "Brave",
                "Microsoft Edge",
                "Edge",
                "Dia",
                "Comet",
                "Vivaldi",
                "Opera",
                "Zen",
                "Zen Browser",
                "Orion",
            ]),
            priority: -10,
            ..Default::default()
        },
        context: AdapterContextPolicy {
            title_regex: None,
            context_key_template: None,
            context_label_template: None,
            prefer_ocr_over_ax: true,
            ignore_audio_capture: false,
        },
        voice: AdapterVoicePolicy {
            default_route: AdapterVoiceRoute::Auto,
            speech_mode: AdapterSpeechMode::NaturalLanguage,
            always_on_eligible: false,
            prompt_style: AdapterPromptStyle::Default,
        },
        submit: AdapterSubmitPolicy {
            auto_submit_allowed: false,
            submit_mode: Some(AdapterSubmitMode::Disabled),
            submit_key: AdapterSubmitKey::Enter,
            accelerate_on_switch: false,
        },
        hud: AdapterHudPolicy {
            ambient_suggestions: true,
            prefer_collapsed: false,
            brief_format: AdapterBriefFormat::RichText,
            ..Default::default()
        },
        actions: Vec::new(),
    }
}

pub fn generic_manifest() -> AdapterManifest {
    AdapterManifest {
        schema_version: 1,
        id: "generic".to_string(),
        name: "Generic Desktop App".to_string(),
        version: "1.0.0".to_string(),
        description: "Fallback behavior for any desktop application without a dedicated adapter.".to_string(),
        category: AdapterCategory::General,
        capabilities: Vec::new(),
        runtime: AdapterRuntime::Builtin,
        match_rule: AdapterMatchRule {
            priority: -50,
            ..Default::default()
        },
        context: AdapterContextPolicy::default(),
        voice: AdapterVoicePolicy::default(),
        submit: AdapterSubmitPolicy::default(),
        hud: AdapterHudPolicy::default(),
        actions: Vec::new(),
    }
}
