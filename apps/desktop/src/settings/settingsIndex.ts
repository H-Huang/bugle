import { BRAND } from "../lib/brand";

export type SettingsTabKey =
  | "dashcam"
  | "voice"
  | "agents"
  | "tools"
  | "models"
  | "shortcuts"
  | "data"
  | "privacy"
  | "updates"
  | "developer";

/**
 * Single source of truth for visible Settings tab button labels across Compact mode,
 * Expanded sidebar, Settings Search, and Ask HUD's Settings Assistant.
 */
export const SETTINGS_TAB_LABELS: Record<SettingsTabKey, string> = {
  dashcam: "Dashcam",
  voice: "Voice",
  data: "My Data",
  agents: "Agents & MCP",
  tools: "Tools",
  models: "Models & Keys",
  shortcuts: "Shortcuts",
  privacy: "Privacy",
  updates: "Updates",
  developer: "Developer",
};

export interface SettingsSearchEntry {
  id: string;
  tab: SettingsTabKey;
  tabLabel: string;
  /** Exact visible card/section heading inside the tab (used for exact click paths in Search & Ask HUD). */
  section?: string;
  title: string;
  description: string;
  keywords: string[];
}

export function formatSettingClickPath(
  entry: Pick<SettingsSearchEntry, "tab" | "tabLabel" | "section" | "title">
): string {
  const tabLabel = SETTINGS_TAB_LABELS[entry.tab] ?? entry.tabLabel;
  const parts = ["Settings", tabLabel];
  const section = entry.section?.trim();
  const title = entry.title.trim();
  if (section && section.toLowerCase() !== title.toLowerCase()) {
    parts.push(section);
  }
  if (title) {
    parts.push(title);
  }
  return parts.join(" → ");
}

export const SETTINGS_SEARCH_INDEX: SettingsSearchEntry[] = [
  // Dashcam
  {
    id: "dashcam-enabled",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Always-on screen & context history",
    description: "Continuously index screen changes and window activity locally",
    keywords: ["dashcam", "ring", "buffer", "recording", "screen", "memory", "sqlite"],
  },
  {
    id: "dashcam-auto-audio",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Auto-capture system audio",
    description: "Speech-gated local transcription without OS mic indicator",
    keywords: ["system audio", "calls", "speech", "auto", "transcription", "record"],
  },
  {
    id: "dashcam-retention",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Retention & disk cap",
    description: "Control history retention hours and maximum local storage MB",
    keywords: ["retention", "hours", "disk", "storage", "cap", "mb", "cleanup"],
  },
  {
    id: "dashcam-ignored-apps",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Ignored audio apps",
    description: "Skip auto-transcription for music or media apps",
    keywords: ["ignored", "spotify", "music", "apple music", "tidal", "podcasts", "apps", "audio"],
  },
  {
    id: "dashcam-clips-dir",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Saved clips folder",
    description: "Choose where exported Dashcam clips and raw audio are saved",
    keywords: ["clips", "folder", "export", "directory", "path", "raw audio"],
  },
  {
    id: "hud-window-size",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "HUD Window Size",
    description: "Choose a default expanded HUD size preset (Compact, Standard, Large, or Extra Large)",
    keywords: [
      "window",
      "size",
      "width",
      "height",
      "compact",
      "standard",
      "large",
      "extra large",
      "resize",
      "dimensions",
      "layout",
      "hud",
      "bigger",
      "smaller",
    ],
  },
  {
    id: "anchor-pill-enabled",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "On-page Anchor Pill (Highlight-to-Ask & Ambient Pill)",
    description: "Show a quiet floating pill on active windows and highlighted text for instant contextual explanations",
    keywords: ["anchor", "pill", "highlight", "explain", "ambient", "proactive", "floating", "popover", "contextual"],
  },
  // Voice
  {
    id: "voice-mic",
    tab: "voice",
    tabLabel: "Voice",
    section: "Microphone & Speech-to-Text",
    title: "Microphone input",
    description: "Select input device for dictation, Always-On Voice, and Record Mode",
    keywords: ["mic", "microphone", "input", "device", "airpods", "audio"],
  },
  {
    id: "voice-stt-provider",
    tab: "voice",
    tabLabel: "Voice",
    section: "Microphone & Speech-to-Text",
    title: "Speech-to-Text provider, language & Whisper models",
    description: "Default language and local embedded Whisper, Deepgram, OpenAI, or Apple Speech",
    keywords: [
      "whisper",
      "stt",
      "model",
      "language",
      "default language",
      "english",
      "multilingual",
      "locale",
      "download",
      "streaming",
      "dual",
      "deepgram",
      "speech",
    ],
  },
  {
    id: "voice-noise-gate",
    tab: "voice",
    tabLabel: "Voice",
    section: "Noise Gate & Hands-Free Voice",
    title: "Mic noise gate & hands-free voice",
    description: "Background noise rejection threshold and continuous listening",
    keywords: ["noise", "gate", "vad", "threshold", "quiet", "noisy", "hands-free", "fan"],
  },
  {
    id: "voice-speak-replies",
    tab: "voice",
    tabLabel: "Voice",
    section: "Noise Gate & Hands-Free Voice",
    title: "Speak Ask HUD Replies Aloud",
    description: "Stream Ask HUD answers directly to local macOS speech so you can listen without reading",
    keywords: ["tts", "speak", "speech", "audio", "reply", "replies", "read aloud", "listen", "voice", "ask"],
  },
  {
    id: "voice-ask-auto-send",
    tab: "voice",
    tabLabel: "Voice",
    section: "Noise Gate & Hands-Free Voice",
    title: "Smart Auto-Send (Ask Mode)",
    description: "Automatically detect when you finish speaking with on-device Smart Turn",
    keywords: ["auto", "send", "turn", "smart", "prosody", "pause", "ask", "hands-free", "countdown"],
  },
  {
    id: "voice-dictation-auto-submit",
    tab: "voice",
    tabLabel: "Voice",
    section: "Noise Gate & Hands-Free Voice",
    title: "Smart Auto-Submit & Switch-to-Submit",
    description: "Press Enter automatically in allowlisted AI apps with Smart Turn, or submit immediately when switching context",
    keywords: [
      "auto-submit",
      "submit",
      "switch-to-submit",
      "context switch",
      "fire and walk away",
      "smart turn",
      "orca",
      "claude",
      "chatgpt",
      "countdown",
    ],
  },
  {
    id: "voice-auto-next-mode",
    tab: "voice",
    tabLabel: "Voice",
    section: "Noise Gate & Hands-Free Voice",
    title: "Auto-next after submit",
    description:
      "Choose whether within-app Auto-next jumps only to approvals, errors & follow-up questions or to all waiting tabs including Ready turns",
    keywords: [
      "auto-next",
      "auto next",
      "flow",
      "queue",
      "attention",
      "follow-up",
      "ready",
      "orca",
      "tabs",
      "waiting",
    ],
  },
  {
    id: "voice-wake-word",
    tab: "voice",
    tabLabel: "Voice",
    section: "Noise Gate & Hands-Free Voice",
    title: "Ask HUD wake word",
    description: "Say a configurable wake word (default “Bugle”) from any app to ask Bugle directly without typing into text boxes",
    keywords: ["wake", "wake word", "hotword", "bugle", "hey bugle", "alexa", "jarvis", "ask", "hands-free", "voice", "trigger"],
  },
  {
    id: "voice-ask-send-keyword",
    tab: "voice",
    tabLabel: "Voice",
    section: "Noise Gate & Hands-Free Voice",
    title: "Ask mode voice send keyword",
    description: "Say a configurable keyword (e.g. “submit” or “send”) in Ask mode to submit hands-free",
    keywords: ["keyword", "send", "submit", "over", "ask", "hands-free", "voice", "trigger", "phrase"],
  },
  {
    id: "voice-dictionary",
    tab: "voice",
    tabLabel: "Voice",
    section: "Personalization & Accent Accuracy",
    title: "Personal dictionary & accent accuracy",
    description: "Custom terms, heard-as aliases, accent accuracy, filler removal",
    keywords: ["dictionary", "vocabulary", "alias", "accent", "filler", "um", "polish", "beam"],
  },
  {
    id: "voice-always-on",
    tab: "voice",
    tabLabel: "Voice",
    section: "Noise Gate & Hands-Free Voice",
    title: "Focus-Armed Always-On Voice Type",
    description: "Speak into any focused text input with zero hotkey; silent local standby + 1-click Mute / ⌥Space",
    keywords: ["always on", "always-on", "voice type", "hands-free", "focus", "mute", "unmute", "mic", "vad", "standby", "dictation"],
  },
  {
    id: "voice-owner-lock",
    tab: "voice",
    tabLabel: "Voice",
    section: "Noise Gate & Hands-Free Voice",
    title: "My Voiceprint (Voice Lock)",
    description: "Create your unique on-device voiceprint to recognize only your voice and filter out background voices",
    keywords: ["voiceprint", "voice print", "voice lock", "speaker", "enroll", "my voice", "youtube", "bleed", "ane", "fine-tuning", "lora"],
  },
  {
    id: "voice-app-routing",
    tab: "voice",
    tabLabel: "Voice",
    section: "Per-App Voice Routing (Type vs Ask HUD)",
    title: "Default voice action",
    description: "Auto-type in coding apps like Orca and ask HUD with page context in Chrome",
    keywords: ["apps", "routing", "chrome", "orca", "type", "ask", "browser", "coding", "voice"],
  },
  {
    id: "voice-app-style",
    tab: "voice",
    tabLabel: "Voice",
    section: "Dictation Style & Formatting",
    title: "Default dictation style",
    description:
      "Auto-adapt tone & formatting per app (Casual, Structured, Code-Literal), or set Off for pure dictation",
    keywords: [
      "style",
      "tone",
      "off",
      "pure",
      "pure dictation",
      "raw",
      "formatting",
      "preset",
      "casual",
      "structured",
      "code-literal",
      "slack",
      "email",
      "gmail",
      "docs",
      "notion",
      "cursor",
      "orca",
    ],
  },
  {
    id: "voice-style-playground",
    tab: "voice",
    tabLabel: "Voice",
    section: "Dictation Style & Formatting",
    title: "Test style playground",
    description:
      "Simulate any app, type or speak a phrase, and preview every dictation style preset versus pure dictation",
    keywords: [
      "playground",
      "test style",
      "test dictation",
      "preview",
      "simulate",
      "style",
      "pure dictation",
      "casual",
      "structured",
      "code-literal",
      "slack",
      "mail",
      "orca",
    ],
  },
  // Agents & MCP
  {
    id: "agents-mcp",
    tab: "agents",
    tabLabel: "Agents & MCP",
    title: "Coding agent integrations (MCP + Auto-Rule)",
    description: `Toggle ${BRAND.name} MCP and auto-context rules for Antigravity, Claude Code, Codex, Cursor`,
    keywords: ["mcp", "antigravity", "claude", "codex", "cursor", "vscode", "windsurf", "zed", "opencode", "rule", "orca", "agent", "wire"],
  },
  {
    id: "agents-routing",
    tab: "agents",
    tabLabel: "Agents & MCP",
    title: "Live agent target routing",
    description: "Choose where dictation and Ask outputs route (Focused input, Orca terminal, tmux)",
    keywords: ["target", "routing", "orca", "tmux", "terminal", "paste", "auto-submit"],
  },
  {
    id: "agents-input-context",
    tab: "agents",
    tabLabel: "Agents & MCP",
    title: "Automatic post-dictation context",
    description: "Attach smart HUD context trailer after dictation in coding apps",
    keywords: ["post-dictation", "context", "trailer", "coding apps", "screenshot", "auto"],
  },
  {
    id: "agents-ghost-cursor",
    tab: "agents",
    tabLabel: "Agents & MCP",
    title: "Ghost Cursor (Beta)",
    description: "Visual cursor glide, anticipation pacing, dry-run preview mode, and app allowlist for desktop UI actions",
    keywords: [
      "ghost cursor",
      "cursor",
      "computer use",
      "axpress",
      "pacing",
      "cautious",
      "balanced",
      "fast",
      "preview",
      "dry-run",
      "allowlist",
      "sidecar",
    ],
  },
  // Models & Keys
  {
    id: "models-hardware-tier",
    tab: "models",
    tabLabel: "Models & Keys",
    title: "System & hardware tier",
    description: "Automatic hardware detection for speech-to-text, local AI defaults, and Dashcam limits",
    keywords: [
      "hardware",
      "tier",
      "system",
      "resources",
      "ram",
      "apple silicon",
      "gpu",
      "recommended",
      "defaults",
      "minimum",
      "local llm",
      "api key",
    ],
  },
  {
    id: "models-resource-usage",
    tab: "models",
    tabLabel: "Models & Keys",
    title: "Memory & CPU usage",
    description: "View live RAM and processor usage for the app and built-in local AI worker",
    keywords: [
      "cpu",
      "memory",
      "ram",
      "usage",
      "performance",
      "process",
      "unload",
      "local ai",
    ],
  },
  {
    id: "models-local-chatbot",
    tab: "models",
    tabLabel: "Models & Keys",
    title: "Built-in local AI assistant",
    description: "Pause or resume the on-device local AI assistant to hold local AI memory at 0 MB without deleting models",
    keywords: [
      "chatbot",
      "assistant",
      "local ai",
      "memory",
      "ram",
      "pause",
      "resume",
      "unload",
      "disable",
      "turn off",
      "ask hud",
      "anchor pill",
    ],
  },
  {
    id: "models-primary",
    tab: "models",
    tabLabel: "Models & Keys",
    title: "Primary AI model",
    description: "Main AI model used for Ask HUD and Record Mode",
    keywords: ["openai", "anthropic", "claude", "gemini", "ollama", "gpt", "model", "llm", "vlm"],
  },
  {
    id: "models-watcher",
    tab: "models",
    tabLabel: "Models & Keys",
    title: "Proactive screen watcher model",
    description: "Optional lightweight model for proactive screen trigger classification",
    keywords: ["watcher", "tier 1", "classifier", "ollama", "local"],
  },
  {
    id: "models-keys",
    tab: "models",
    tabLabel: "Models & Keys",
    title: "API keys (OS Keychain)",
    description: "Store OpenAI, Anthropic, Gemini, and Deepgram keys securely",
    keywords: ["api", "key", "secret", "keychain", "token", "openai", "anthropic", "gemini", "deepgram"],
  },
  // Shortcuts
  {
    id: "shortcuts-global",
    tab: "shortcuts",
    tabLabel: "Shortcuts",
    title: "Global keyboard shortcuts",
    description: "Record custom hotkeys for Voice Type, Send Spoken Ask (⌥↩), Show Shortcuts (⌥S), Capture & Ask, Stealth, Flag",
    keywords: ["hotkey", "shortcut", "keybinding", "voice type", "dictate", "send", "enter", "ask", "stealth", "toggle", "show", "hide", "flag"],
  },
  // My Data & Local Model Personalization
  {
    id: "data-personalization",
    tab: "data",
    tabLabel: "My Data",
    title: "Local speech & model personalization",
    description: "Control learned vocabulary, manual corrections, and local voice training clips",
    keywords: [
      "data",
      "my data",
      "personalize",
      "personalization",
      "training",
      "fine-tune",
      "local model",
      "speech model",
      "vocabulary",
      "vocab",
      "corrections",
      "dataset",
      "wav",
    ],
  },
  {
    id: "cloud-consent",
    tab: "data",
    tabLabel: "My Data",
    title: "Account & granular cloud consent",
    description:
      "Separate default-off opt-in toggles for Cloud Sync, Product Analytics, and Model Training with versioned consent stamps; voiceprints stay strictly on-device",
    keywords: [
      "cloud sync",
      "product analytics",
      "model training",
      "cloud consent",
      "trace sharing",
      "consent stamp",
      "policy version",
      "biometric",
      "voiceprints local",
    ],
  },
  {
    id: "data-storage",
    tab: "data",
    tabLabel: "My Data",
    title: "Local data stores & storage control",
    description: "Inspect disk usage for Dashcam, Activity Log, Voice Dataset, and corrections, and delete any store",
    keywords: [
      "data",
      "storage",
      "disk",
      "delete",
      "clear",
      "footprint",
      "history",
      "activity",
      "dashcam",
      "privacy",
      "folder",
    ],
  },
  {
    id: "data-timeline",
    tab: "data",
    tabLabel: "My Data",
    title: "Searchable interaction & data timeline",
    description: "Browse and filter recorded dictations, Ask HUD prompts, transcripts, screen snapshots, and app switches",
    keywords: [
      "timeline",
      "history",
      "interactions",
      "activity",
      "log",
      "search",
      "transcript",
      "dictation",
      "snapshots",
    ],
  },
  // Privacy & Triggers
  {
    id: "privacy-stealth",
    tab: "privacy",
    tabLabel: "Privacy",
    title: "Stealth mode & verification",
    description: "Hide HUD, popups, Dock, and tray icon from screen sharing",
    keywords: ["stealth", "screen share", "hide", "zoom", "meet", "verify", "ghost", "capture"],
  },
  {
    id: "privacy-blocked-apps",
    tab: "privacy",
    tabLabel: "Privacy",
    title: "Blocked apps (Privacy Guard)",
    description: "Automatically redact and pause capture in sensitive apps",
    keywords: ["blocked", "1password", "bitwarden", "keychain", "incognito", "private", "redact", "ocr"],
  },
  {
    id: "privacy-recording-consent",
    tab: "privacy",
    tabLabel: "Privacy",
    title: "Call recording consent responsibility",
    description: "Review or revoke acknowledgment of two-party/all-party call recording laws",
    keywords: ["consent", "recording", "call", "two-party", "all-party", "wiretapping", "legal", "terms"],
  },
  {
    id: "privacy-legal-docs",
    tab: "privacy",
    tabLabel: "Privacy",
    title: "Privacy Policy, Terms & Open-Source Licenses",
    description: "MIT License, third-party model attributions, biometric notice, and privacy policy",
    keywords: ["privacy policy", "terms", "license", "mit", "notices", "attribution", "biometric", "legal"],
  },
  {
    id: "privacy-triggers",
    tab: "privacy",
    tabLabel: "Privacy",
    title: "Proactive screen trigger rules",
    description: "Run automated prompts when URLs or on-screen text match a regex",
    keywords: ["trigger", "rule", "regex", "url", "proactive", "automation"],
  },
  {
    id: "privacy-permissions",
    tab: "privacy",
    tabLabel: "Privacy",
    title: "macOS permissions",
    description: "Screen Recording, Microphone, Accessibility, and Speech Recognition",
    keywords: ["permission", "macos", "screen recording", "accessibility", "microphone"],
  },
  // Developer
  ...(import.meta.env?.DEV
    ? [
        {
          id: "dev-preview-triggers",
          tab: "developer" as const,
          tabLabel: "Developer",
          section: "Visual Preview Triggers",
          title: "One-click feature preview triggers",
          description:
            "Trigger live dictation countdowns, attention queue items, anchor pill popovers, call transcripts, and Ask HUD cards on demand for visual inspection",
          keywords: [
            "preview",
            "triggers",
            "visual",
            "demo",
            "simulate",
            "playground",
            "test",
            "inspect",
            "smart turn",
            "attention queue",
            "anchor pill",
            "call transcript",
            "ask hud",
          ],
        },
      ]
    : []),
  {
    id: "dev-dataset",
    tab: "developer",
    tabLabel: "Developer",
    title: "Local voice dataset collection",
    description: "Save short voice clips on-device for personalizing speech recognition",
    keywords: ["dataset", "wav", "manifest", "fine-tune", "ml", "training"],
  },
  {
    id: "dev-personal-lora",
    tab: "developer",
    tabLabel: "Developer",
    title: "Personal voice model",
    description: "Train and benchmark a personalized local speech model on your own voice clips",
    keywords: [
      "lora",
      "parakeet",
      "whisper",
      "personal",
      "adapter",
      "voice model",
      "wer",
      "eval",
      "benchmark",
      "canary",
      "accuracy",
      "retrain",
      "fine-tune",
    ],
  },
  {
    id: "dev-flight-recorder",
    tab: "developer",
    tabLabel: "Developer",
    title: "Dev flight recorder",
    description: "5-min audio buffer, recent voice clips, and 60s issue flag bundles for troubleshooting",
    keywords: ["flight", "recorder", "flag", "debug", "repro", "dev", "dsp", "logs"],
  },
  // Tools & Extensions
  {
    id: "adapters-installed",
    tab: "tools",
    tabLabel: "Tools",
    title: "App adapters (coding, terminal, Slack & custom)",
    description: "Customize per-app behavior via built-in adapters, zero-code adapter.json files, or CLI hooks",
    keywords: [
      "adapter",
      "adapters",
      "app",
      "integration",
      "orca",
      "slack",
      "terminal",
      "cursor",
      "linear",
      "adapter.json",
      "plugin",
    ],
  },
  {
    id: "tools-installed",
    tab: "tools",
    tabLabel: "Tools",
    title: "Installed tools & extensions",
    description: "Enable custom prompt tools and local or remote plugins",
    keywords: ["tools", "plugins", "extensions", "sdk", "custom", "tool.json", "starter", "api"],
  },
  // Updates
  {
    id: "updates-check",
    tab: "updates",
    tabLabel: "Updates",
    title: "Check for updates & install in-place",
    description: "Download cryptographically signed app updates without redownloading local AI models",
    keywords: ["update", "updates", "upgrade", "version", "release", "latest", "download", "check"],
  },
  {
    id: "updates-channel",
    tab: "updates",
    tabLabel: "Updates",
    title: "Release channel & version rollback",
    description: "Switch between Stable, Beta, and Nightly channels or roll back to an earlier signed release",
    keywords: ["channel", "stable", "beta", "nightly", "prerelease", "rollback", "downgrade", "switch version"],
  },
];

export function searchSettingsIndex(query: string): SettingsSearchEntry[] {
  const tokens = query
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  if (tokens.length === 0) return [];

  return SETTINGS_SEARCH_INDEX.filter((entry) => {
    const haystack = [
      entry.title,
      entry.section ?? "",
      entry.description,
      entry.tabLabel,
      ...entry.keywords,
    ]
      .join(" ")
      .toLowerCase();
    return tokens.every((tok) => haystack.includes(tok));
  });
}
