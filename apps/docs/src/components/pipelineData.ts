export const DOCS_BASE = "/bugle/guide";

export type PipelineNodeId =
  | "capture"
  | "wake"
  | "context"
  | "stt"
  | "submit"
  | "ask"
  | "record"
  | "mcp";

export type ComponentGroupId = "all" | "voice" | "context" | "ai" | "agent";

export interface TechItem {
  name: string;
  runtime: string;
  role: string;
}

export interface ComponentDocLink {
  title: string;
  tag: string;
  href: string;
  summary: string;
}

export interface ComponentGroup {
  id: ComponentGroupId;
  label: string;
  shortLabel: string;
  headline: string;
  summary: string;
  activeNodes: PipelineNodeId[];
  activeEdges: string[];
  pulsePaths: { id: string; d: string; dur: string; begin: string }[];
  defaultSelected: string;
  technologies: TechItem[];
  docs: ComponentDocLink[];
}

interface SubPart {
  id: string;
  label: string;
  tag: string;
  what: string;
  why: string;
  inputLabel: string;
  before: string;
  outputLabel: string;
  after: string;
  settingKey: string;
}

export interface PipelineNode {
  id: PipelineNodeId;
  componentId: Exclude<ComponentGroupId, "all">;
  kind: "stage" | "surface";
  badge: string;
  shortLabel: string;
  microRole: string;
  techTag: string;
  title: string;
  sidebarTitle: string;
  href: string;
  summary: string;
  source: string;
  subParts: SubPart[];
}

export const PIPELINE_STAGES: PipelineNode[] = [
  {
    id: "capture",
    componentId: "voice",
    kind: "stage",
    badge: "01",
    shortLabel: "Mic",
    microRole: "Audio · Cleanup",
    techTag: "Device Hot-Swap · Noise Filter · Auto-Leveling",
    title: "Mic & Audio Cleanup",
    sidebarTitle: "Mic & Audio Cleanup",
    href: `${DOCS_BASE}/architecture/capture-and-dsp/`,
    summary:
      "Captures any built-in, Bluetooth, or USB/XLR microphone, cleans background rumble, levels quiet speech automatically, and releases the OS mic completely when muted.",
    source: "crates/perception/src/audio.rs · crates/dictation-core/src/dsp.rs",
    subParts: [
      {
        id: "capture-swap",
        label: "Capture & Hot-Swap",
        tag: "Cross-Platform Audio",
        what: "Normalizes incoming microphone audio into a consistent local stream, recovers dropped Bluetooth links, and follows OS default device changes automatically while idle.",
        why: "Closing the OS audio handle when muted keeps system mic indicators off and returns Bluetooth headphones to full-quality stereo instead of headset mode.",
        inputLabel: "Raw device",
        before: "Bluetooth headphones or newly plugged USB mic",
        outputLabel: "Normalized feed",
        after: "Clean local audio stream (auto-switched)",
        settingKey: "stt.inputDevice",
      },
      {
        id: "capture-dsp",
        label: "Adaptive Noise & Leveling",
        tag: "Room Floor · AGC",
        what: "Filters low-frequency room rumble, learns each microphone's ambient noise floor continuously, gates silence cleanly, and boosts quiet speech smoothly.",
        why: "Running our own lightweight leveling stage avoids aggressive OS voice-processing modes that crush laptop array mics or distort soft speech.",
        inputLabel: "Quiet mic",
        before: "Soft speech + steady AC/fan background hum",
        outputLabel: "Leveled speech",
        after: "Consistent speech level with silent gaps clamped",
        settingKey: "stt.vadThreshold",
      },
    ],
  },
  {
    id: "wake",
    componentId: "voice",
    kind: "stage",
    badge: "02",
    shortLabel: "Guard",
    microRole: "VAD · Voice Lock",
    techTag: "Speech Gate · Speaker Lock · Privacy Guard",
    title: "Wake Gates & Voice Lock",
    sidebarTitle: "Wake Gates & Voice Lock",
    href: `${DOCS_BASE}/architecture/wake-gates-and-voice-lock/`,
    summary:
      "Keeps transcription asleep at near-zero overhead until cursor focus, proximity, neural speech detection, optional Owner Voice Lock, and privacy rules all pass.",
    source: "apps/desktop/src-tauri/src/always_on_voice.rs · crates/perception/src/privacy.rs",
    subParts: [
      {
        id: "wake-funnel",
        label: "Multi-Layer Wake Funnel",
        tag: "Focus · Proximity · Voice Lock",
        what: "Checks that your cursor is inside a real editable text field, verifies near-field voice proximity before leveling, confirms sustained speech with a local voice-activity gate, and optionally checks your enrolled Owner Voice Lock.",
        why: "Measuring proximity before leveling and verifying your voice locally keeps distant coworkers, TVs, and laptop speakers from waking dictation.",
        inputLabel: "Room audio",
        before: "Coworker talking across the room or laptop video",
        outputLabel: "Wake gate",
        after: "Rejected before STT; pre-roll buffered for your voice",
        settingKey: "stt.ownerVoiceLockEnabled · stt.ownerVoiceLockThreshold",
      },
      {
        id: "wake-privacy",
        label: "Privacy Guard & Secure Input",
        tag: "Passwords · Private Windows",
        what: "Disarms dictation inside password fields, excludes sensitive apps and private browser windows at the OS capture layer, and scrubs secret tokens before anything reaches local AI or disk.",
        why: "Filtering private windows at the capture boundary guarantees sensitive frames never touch memory, OCR, Dashcam storage, or prompts.",
        inputLabel: "Sensitive window",
        before: "Password manager, login field, or Private browser tab",
        outputLabel: "Safety rule",
        after: "Mic disarmed + window excluded from capture",
        settingKey: "privacy.excludedApps",
      },
    ],
  },
  {
    id: "context",
    componentId: "context",
    kind: "stage",
    badge: "03",
    shortLabel: "Context",
    microRole: "UI · Screen OCR",
    techTag: "Tiered Capture · Local Memory · App Adapters",
    title: "Context & Target Routing",
    sidebarTitle: "Context & Target Routing",
    href: `${DOCS_BASE}/guides/voice-typing/`,
    summary:
      "Uses a lazy, tiered capture and memory hierarchy plus App Adapters to understand your active desktop with minimal overhead and route speech without stealing focus.",
    source: "crates/context-engine/src/ · crates/perception/src/fast_action.rs",
    subParts: [
      {
        id: "ctx-capture-tiers",
        label: "Tiered Context Capture",
        tag: "Lazy Escalation (T0 → T2)",
        what: "Starts with cheap window-change checks to skip idle screens, reads native OS UI and accessibility text when available, and runs on-device OCR only when UI text is sparse (like terminals or canvas apps).",
        why: "Escalating lazily from cheapest to richest signal keeps background awareness lightweight while still reading every desktop surface.",
        inputLabel: "Desktop poll",
        before: "Unchanged window vs. sparse terminal or canvas UI",
        outputLabel: "Escalated tier",
        after: "Skipped when idle, read via UI tree, or OCR'd locally",
        settingKey: "stt.useScreenContextPrompt",
      },
      {
        id: "ctx-memory-tiers",
        label: "Tiered Local Memory",
        tag: "RAM · Snapshots · Search",
        what: "Keeps recent hot UI moments in RAM, short-lived visual snapshots on disk, and a bounded local full-text index for fast multi-day recall of screens and transcripts.",
        why: "Expiring bulky images early while retaining compact indexed text gives instant recall of past errors without bloating disk space.",
        inputLabel: "Captured activity",
        before: "Rolling screen snapshots + audio transcripts",
        outputLabel: "Tiered retention",
        after: "Hot RAM ring + auto-pruned snapshots + fast local search",
        settingKey: "dashcam.retentionHours",
      },
      {
        id: "ctx-adapters",
        label: "App Adapters & Target Router",
        tag: "5 Voice Modes",
        what: "Matches focused windows against built-in and custom adapters (coding agents, IDEs, browsers, terminals) and routes speech to External Typing, HUD chat, Anchor Pill, Ask HUD, or Record.",
        why: "Tracking exact workspace/pane handles and routing HUD inputs internally eliminates focus stealing and ensures background submissions land in the right target.",
        inputLabel: "Focused target",
        before: "Agent split pane, Highlight Pill, or static webpage",
        outputLabel: "Active route",
        after: "Exact pane or overlay channel selected (0 focus steal)",
        settingKey: "stt.alwaysOnVoiceScope · stt.alwaysOnIdleStandbySecs",
      },
    ],
  },
  {
    id: "stt",
    componentId: "voice",
    kind: "stage",
    badge: "04",
    shortLabel: "Speech",
    microRole: "Streaming STT",
    techTag: "Swappable Local STT · Live Diff · Cleanup",
    title: "Speech, Diff & Polish",
    sidebarTitle: "Speech, Diff & Polish",
    href: `${DOCS_BASE}/architecture/streaming-stt-and-text/`,
    summary:
      "Runs swappable on-device speech recognition models with custom vocabulary biasing, prefix-locked live diffing, and instant deterministic cleanup.",
    source: "crates/dictation-core/src/engine.rs · crates/dictation-core/src/text_pipeline.rs",
    subParts: [
      {
        id: "stt-dual",
        label: "Swappable Local Speech Engines",
        tag: "On-Device · Modular",
        what: "Abstracts local speech recognition behind a modular engine interface so fast English and multilingual models can run fully on-device with custom vocabulary biasing — and upgrade smoothly as better models arrive.",
        why: "Decoupling the dictation pipeline from any single speech model lets Bugle adapt across platforms, languages, and future open-weight releases.",
        inputLabel: "Live audio",
        before: "Continuous spoken sentence with technical jargon",
        outputLabel: "Biased STT",
        after: "Low-latency streaming + accurate custom terms",
        settingKey: "stt.engine · stt.model · stt.finalPassBeamSize",
      },
      {
        id: "stt-diff",
        label: "Prefix-Locked Diff & Rollover",
        tag: "Stable Streaming",
        what: "Locks confirmed earlier words in place while only revising the trailing unstable tail, and rolls smoothly past long utterance windows with overlap merging.",
        why: "Without prefix locking, minor decoder jitter on earlier words would trigger jarring runaway backspaces across your prompt.",
        inputLabel: "New partial",
        before: "Decoder revises a trailing phrase in a long prompt",
        outputLabel: "Minimal edit",
        after: "Confirmed prefix locked; only trailing delta updated",
        settingKey: "stt.language",
      },
      {
        id: "stt-cleanup",
        label: "Instant Cleanup & Smart Polish",
        tag: "Deterministic + Opt-In AI",
        what: "Strips standalone filler words ('um/uh') and applies custom vocabulary aliases deterministically with virtually zero latency; optional AI Smart Polish triggers only when confidence is low.",
        why: "Keeping cleanup deterministic by default adds no delay and never hallucinates rewrites, reserving LLM polish strictly for low-confidence rescues.",
        inputLabel: "Raw transcript",
        before: '"Um, check the, uh, orka clippy build"',
        outputLabel: "Cleaned text",
        after: '"Check the Orca clippy build"',
        settingKey: "stt.removeFillerWords · stt.customVocabulary · stt.smartPolish",
      },
    ],
  },
  {
    id: "submit",
    componentId: "voice",
    kind: "stage",
    badge: "05",
    shortLabel: "Turn",
    microRole: "Smart Turn",
    techTag: "End-of-Turn · Safety Tiers · Background Send",
    title: "Turn Detection & Auto-Submit",
    sidebarTitle: "Turn Detection & Auto-Submit",
    href: `${DOCS_BASE}/guides/auto-submit-and-keywords/`,
    summary:
      "Detects when you're done speaking safely using per-app policy tiers, on-device end-of-turn prosody, Switch-to-Submit, and grammar-guarded spoken keywords.",
    source: "crates/dictation-core/src/turn_detector.rs · crates/dictation-core/src/auto_submit.rs",
    subParts: [
      {
        id: "sub-tiers",
        label: "App Safety Tiers",
        tag: "3 Policy Levels",
        what: "Full Auto-Submit for allowlisted AI tools (Orca, Claude, Cursor, Codex, ChatGPT); Keyword-Only for Slack, Discord, Messages & terminals; Manual-Only for code editors and docs.",
        why: "An accidental Enter in chat or a shell hurts far more than in an AI prompt, so passive countdowns are strictly scoped to AI agent surfaces.",
        inputLabel: "Active app",
        before: "AI agent pane vs. Slack DM vs. source code file",
        outputLabel: "Submit policy",
        after: "Full ring+switch · Keyword only · Manual only",
        settingKey: "stt.dictationAutoSubmitApps",
      },
      {
        id: "sub-turn",
        label: "Smart Turn & Switch-to-Submit",
        tag: "Prosody · Background ⏎",
        what: "Combines local intonation and syntactic-closure scoring into a calm countdown ring (or disables timers completely in switch-only mode); clicking away dispatches Enter to your previous target in the background.",
        why: "Pure silence timers cut you off mid-thought — scoring end-of-turn cues and letting a window switch act as an explicit 'send' removes rushed pauses.",
        inputLabel: "Pause or click away",
        before: "Finished prompt + switch to browser or another pane",
        outputLabel: "Targeted send",
        after: "Enter dispatched cleanly to previous target in background",
        settingKey: "stt.dictationAutoSubmitMode · stt.autoSubmitAccelerateOnSwitch",
      },
      {
        id: "sub-keywords",
        label: "Grammar-Guarded Keywords",
        tag: "Tail Verification",
        what: "Matches trailing spoken commands like 'submit', 'send', or 'send it', waits briefly to confirm silence, strips the keyword, and presses Enter — while ignoring literal phrases like 'click to submit'.",
        why: "Checking the preceding grammar prevents normal technical speech about submit buttons from misfiring.",
        inputLabel: "Trailing phrase",
        before: '"Run tests, submit" vs. "click the button to submit"',
        outputLabel: "Keyword verdict",
        after: "Stripped + Enter  |  Kept as literal text",
        settingKey: "stt.askSendKeywordEnabled · stt.askSendKeyword",
      },
    ],
  },
];

export const ACTION_SURFACES: PipelineNode[] = [
  {
    id: "submit",
    componentId: "voice",
    kind: "surface",
    badge: "Voice",
    shortLabel: "Type & Submit",
    microRole: "Targeted Enter",
    techTag: "Live Keystrokes · Background Send",
    title: "Type & Auto-Submit",
    sidebarTitle: "Turn Detection & Auto-Submit",
    href: `${DOCS_BASE}/guides/auto-submit-and-keywords/`,
    summary:
      "The primary hands-free coding loop: stream polished speech directly into any editable app and dispatch Enter cleanly even after you switch away.",
    source: "apps/desktop/src-tauri/src/dictation.rs · crates/adapters/src/orca.rs",
    subParts: [
      {
        id: "surf-type-delivery",
        label: "Targeted Delivery",
        tag: "Pane & Background Enter",
        what: "Streams live keystrokes into the active text box and delivers Enter either through the app adapter's pane handle or directly to the previous window in the background.",
        why: "Standard synthetic Return keys only hit whichever window is frontmost; target-aware delivery makes 'Fire & Walk Away' reliable while multitasking.",
        inputLabel: "Dictate + switch",
        before: "Speak prompt in agent pane A, click pane B",
        outputLabel: "Delivered to A",
        after: "Pane A submits cleanly while you work in B",
        settingKey: "stt.autoSubmitAccelerateOnSwitch",
      },
      {
        id: "surf-type-modes",
        label: "Timed vs. Switch-Only",
        tag: "Zero-Timer Option",
        what: "Choose 'timed' (calm Smart Turn ring + Switch-to-Submit + keywords) or 'switchOnly' (removes passive countdown timers completely while keeping switch and spoken submit).",
        why: "Slower, deliberate thinkers can turn off timers entirely without giving up hands-free submission.",
        inputLabel: "Auto-submit mode",
        before: "Prefer no countdown rings while thinking",
        outputLabel: "switchOnly",
        after: "Sends only on context switch, keyword, or ⌥↩",
        settingKey: "stt.dictationAutoSubmitMode",
      },
    ],
  },
  {
    id: "ask",
    componentId: "ai",
    kind: "surface",
    badge: "Local AI",
    shortLabel: "Ask HUD & Pill",
    microRole: "Local AI Overlay",
    techTag: "Swappable LLM · Floating Overlay · Prompt Fencing",
    title: "Ask HUD & Anchor Pill",
    sidebarTitle: "Ask HUD & Anchor Pill",
    href: `${DOCS_BASE}/surfaces/ask-hud-and-anchor-pill/`,
    summary:
      "Ask about whatever is on your screen or highlighted in any app without switching windows, backed by swappable local or BYO models with prompt-injection isolation.",
    source: "crates/embedded-llm/ · apps/desktop/src-tauri/src/dictation.rs",
    subParts: [
      {
        id: "surf-ask-pill",
        label: "Ask HUD Wake Word & Anchor Pill",
        tag: '"Bugle" · Zero Focus Steal',
        what: "Say your configurable Ask HUD Wake Word (default 'Bugle') from any app — pivoting cleanly away from text boxes with zero leaked keystrokes — or highlight text for the floating ✨ Explain Anchor Pill.",
        why: "Separating wake-word Q&A from always-on voice typing lets you ask questions mid-workflow without switching windows or polluting your editor.",
        inputLabel: "Wake word or selection",
        before: '"Bugle, why did this panic?" while cursor is in an editor',
        outputLabel: "Floating card",
        after: "0 chars typed in editor; grounded Ask HUD answer",
        settingKey: "stt.wakeWordEnabled · stt.wakeWord · stt.askAutoSendEnabled",
      },
      {
        id: "surf-ask-llm",
        label: "Swappable Local & BYO LLM",
        tag: "Bundled Local · Fenced Context",
        what: "Ships with a verified bundled local language model for zero-setup offline reasoning, or connects to your chosen local server or cloud provider — scrubbing secrets and wrapping screen text as untrusted data.",
        why: "Webpages and logs can contain hidden prompt injections or API keys — fencing screen data as untrusted and redacting secrets prevents hijacking or leaks.",
        inputLabel: "Captured screen",
        before: "Browser page containing untrusted text + env vars",
        outputLabel: "Hardened prompt",
        after: "Secrets redacted + fenced as untrusted data",
        settingKey: "llm.provider",
      },
    ],
  },
  {
    id: "record",
    componentId: "context",
    kind: "surface",
    badge: "Memory",
    shortLabel: "Record & Dashcam",
    microRole: "Calls · Memory",
    techTag: "Dual-Stream Audio · Local Speaker Labels · Dashcam",
    title: "Record, Diarization & Dashcam",
    sidebarTitle: "Record, Diarization & Dashcam",
    href: `${DOCS_BASE}/surfaces/record-and-dashcam/`,
    summary:
      "Bot-free dual-stream meeting transcription with on-device speaker labeling plus a strictly local, tiered Dashcam timeline.",
    source: "crates/context-engine/ · crates/dictation-core/src/diarization.rs",
    subParts: [
      {
        id: "surf-rec-diarize",
        label: "Dual-Stream + Speaker Labels",
        tag: "Mic + System · On-Device",
        what: "Captures your microphone ('Me') and remote system audio on separate channels, clustering remote voices locally with on-device speaker embeddings without joining calls as a bot.",
        why: "Separating your mic from system output guarantees your voice is never mislabeled, and keeping diarization on-device avoids third-party meeting bots.",
        inputLabel: "Meeting audio",
        before: "Your mic + Zoom/Meet multi-speaker call output",
        outputLabel: "Labeled transcript",
        after: "Me / Speaker 1 / Speaker 2 timeline",
        settingKey: "stt.callMicDefaultOn",
      },
      {
        id: "surf-rec-dashcam",
        label: "Local Dashcam & Egress Guard",
        tag: "Bounded Local DB · No Cloud",
        what: "Indexes non-excluded screens in an owner-only local database with tiered retention (RAM hot moments → auto-pruned snapshots → multi-day text) and supports retroactive clip saving.",
        why: "Passive Dashcam audio is hard-blocked from cloud STT providers even if you opt into cloud dictation, so background audio never uploads silently.",
        inputLabel: "Rolling history",
        before: "Screens + calls across the workday",
        outputLabel: "Instant recall",
        after: "Fast local search + saved repro clips",
        settingKey: "dashcam.enabled · dashcam.retentionHours",
      },
    ],
  },
  {
    id: "mcp",
    componentId: "agent",
    kind: "surface",
    badge: "Agent",
    shortLabel: "Agent MCP",
    microRole: "Local MCP · Tools",
    techTag: "Loopback MCP · Attention Queue · Scoped Auth",
    title: "Coding Agent MCP & Extensibility",
    sidebarTitle: "Coding Agent MCP & Extensibility",
    href: `${DOCS_BASE}/surfaces/mcp-and-extensibility/`,
    summary:
      "Connects external coding agents to Bugle's live screen, timeline, transcripts, and Attention Queue over local MCP — plus hash-verified JSON tools and adapters.",
    source: "crates/mcp-server/ · apps/desktop/src-tauri/src/http_server.rs",
    subParts: [
      {
        id: "surf-mcp-tools",
        label: "Local MCP Tools & Attention Queue",
        tag: "Desktop Eyes & Ears · Auto-Next",
        what: "One-click setup for coding agents exposes live screen capture, active window context, local memory search, timelines, transcript windows, clip saving, and the multi-agent Attention Queue.",
        why: "Agents get fresh, non-focus-stealing desktop context locally without uploading continuous screenshots to third-party services.",
        inputLabel: "Agent request",
        before: "capture_screen or search_memory('build error')",
        outputLabel: "Grounded context",
        after: "Fresh frame / local matches + live HUD card",
        settingKey: "mcp.enabled",
      },
      {
        id: "surf-mcp-sec",
        label: "Scoped Auth & Manifest Pinning",
        tag: "Loopback Only · Hash-Verified",
        what: "Authenticates MCP with a dedicated rotatable local token separate from privileged host-control routes, and pins custom JSON tool and adapter manifests by cryptographic hash.",
        why: "Splitting tokens prevents an untrusted agent prompt from calling host control APIs, and hash pinning blocks silent tampering of custom extensions.",
        inputLabel: "External extension",
        before: "MCP client or custom adapter manifest on disk",
        outputLabel: "Verified boundary",
        after: "Scoped loopback access + hash approval required",
        settingKey: "mcp.rotateToken",
      },
    ],
  },
];

// Full continuous flow paths for crisp animated signal packets
const PATH_TYPE =
  "M 20 148 H 636 Q 646 148 646 138 V 56 Q 646 46 656 46 H 682";
const PATH_ASK =
  "M 20 148 H 636 Q 646 148 646 138 V 124 Q 646 114 656 114 H 682";
const PATH_RECORD_BUS =
  "M 20 148 H 636 Q 646 148 646 158 V 172 Q 646 182 656 182 H 682";
const PATH_RECORD_DIRECT =
  "M 20 148 H 436 V 204 Q 436 214 446 214 H 636 Q 646 214 646 204 V 192 Q 646 182 656 182 H 682";
const PATH_MCP_DIRECT =
  "M 142 148 H 314 V 240 Q 314 250 324 250 H 682";

export const COMPONENT_GROUPS: ComponentGroup[] = [
  {
    id: "all",
    label: "All Components",
    shortLabel: "All",
    headline: "End-to-End Local Architecture",
    summary:
      "Every stage runs locally on your device through a modular native pipeline — designed so speech, vision, and language models can evolve independently across platforms. Pick a component tab above to isolate its path, capabilities, and docs.",
    activeNodes: [
      "capture",
      "wake",
      "context",
      "stt",
      "submit",
      "ask",
      "record",
      "mcp",
    ],
    activeEdges: [
      "s12",
      "s23",
      "s34",
      "s45",
      "bType",
      "bAsk",
      "bRecord",
      "bMcp",
    ],
    pulsePaths: [
      { id: "p-type", d: PATH_TYPE, dur: "3.8s", begin: "0s" },
      { id: "p-ask", d: PATH_ASK, dur: "3.8s", begin: "1.9s" },
      { id: "p-rec", d: PATH_RECORD_BUS, dur: "4.2s", begin: "0.95s" },
    ],
    defaultSelected: "stage:stt",
    technologies: [
      { name: "Audio Capture & Cleanup", runtime: "Real-Time DSP", role: "Mic hot-swap, noise gating & auto-leveling" },
      { name: "Wake Gates & Voice Lock", runtime: "Always-On Gate", role: "Focus, proximity, speech & speaker checks" },
      { name: "Streaming Speech Engine", runtime: "Swappable Local STT", role: "Low-latency dictation & custom vocabulary" },
      { name: "Smart Turn & Auto-Submit", runtime: "End-of-Turn Logic", role: "Prosody countdowns & background Enter" },
      { name: "Tiered Screen Context", runtime: "OS UI · Local OCR", role: "Lazy capture & focus-safe target routing" },
      { name: "Call & Dashcam Memory", runtime: "Bounded Local DB", role: "Bot-free diarized calls & fast local search" },
      { name: "Embedded AI & Overlays", runtime: "Local or BYO LLM", role: "Screen-grounded Q&A & Highlight-to-Explain" },
      { name: "Agent Bridge & SDK", runtime: "Local MCP · JSON", role: "Desktop context & tools for coding agents" },
    ],
    docs: [
      {
        title: "Voice & Speech Engine",
        tag: "6 guides",
        href: `${DOCS_BASE}/architecture/streaming-stt-and-text/`,
        summary: "Audio cleanup, wake gates, Owner Voice Lock, streaming local speech, Smart Turn, and mic recipes.",
      },
      {
        title: "Context & Screen Memory",
        tag: "2 guides",
        href: `${DOCS_BASE}/guides/voice-typing/`,
        summary: "Tiered UI/OCR capture, App Adapters, bot-free meeting diarization, and bounded local Dashcam search.",
      },
      {
        title: "Local AI & HUD Surfaces",
        tag: "1 guide",
        href: `${DOCS_BASE}/surfaces/ask-hud-and-anchor-pill/`,
        summary: "Bundled or BYO language models, floating ✨ Explain Anchor Pill, Ask HUD wake word, and prompt fencing.",
      },
      {
        title: "Agent Bridge & Platform",
        tag: "2 guides",
        href: `${DOCS_BASE}/surfaces/mcp-and-extensibility/`,
        summary: "Local MCP bridge for coding agents, Attention Queue & Auto-Next, JSON extensibility, and security reference.",
      },
    ],
  },
  {
    id: "voice",
    label: "Voice & Speech Engine",
    shortLabel: "Voice & Speech",
    headline: "Voice & Speech Engine",
    summary:
      "Low-latency, always-on voice pipeline from raw microphone capture to safe hands-free submission — staying asleep until you actually speak into a valid target.",
    activeNodes: ["capture", "wake", "stt", "submit"],
    activeEdges: ["s12", "s23", "s34", "s45", "bType"],
    pulsePaths: [
      { id: "p-v1", d: PATH_TYPE, dur: "3.1s", begin: "0s" },
      { id: "p-v2", d: PATH_TYPE, dur: "3.1s", begin: "1.55s" },
    ],
    defaultSelected: "stage:stt",
    technologies: [
      { name: "Audio Capture & Cleanup", runtime: "Real-Time DSP", role: "Hot-swap mics, ambient floor & auto-leveling" },
      { name: "Acoustic Wake Funnel", runtime: "Low-Power Gate", role: "Cursor, proximity & neural speech detection" },
      { name: "Owner Voice Lock", runtime: "On-Device Biometrics", role: "Opt-in speaker gate & password-field guard" },
      { name: "Streaming Speech Engine", runtime: "Swappable Local STT", role: "Fast English & multilingual local models" },
      { name: "Live Diff & Text Cleanup", runtime: "Deterministic Pipeline", role: "Prefix-locked typing, filler removal & aliases" },
      { name: "Smart Turn & Submission", runtime: "End-of-Turn Logic", role: "Prosody rings, Switch-to-Submit & keywords" },
    ],
    docs: [
      {
        title: "Mic & Audio Cleanup",
        tag: "Stage 01",
        href: `${DOCS_BASE}/architecture/capture-and-dsp/`,
        summary: "Hot-swap capture, Bluetooth stereo recovery, noise filtering, and adaptive leveling.",
      },
      {
        title: "Wake Gates & Voice Lock",
        tag: "Stage 02",
        href: `${DOCS_BASE}/architecture/wake-gates-and-voice-lock/`,
        summary: "Multi-layer acoustic funnel, Owner Voice Lock, and password/privacy blocks.",
      },
      {
        title: "Speech, Diff & Polish",
        tag: "Stage 04",
        href: `${DOCS_BASE}/architecture/streaming-stt-and-text/`,
        summary: "Swappable local speech models, prefix-locked diffing, and instant cleanup.",
      },
      {
        title: "Turn Detection & Auto-Submit",
        tag: "Stage 05",
        href: `${DOCS_BASE}/guides/auto-submit-and-keywords/`,
        summary: "Smart Turn rings, Switch-to-Submit, app safety tiers, and guarded spoken keywords.",
      },
      {
        title: "Environments & Mic Recipes",
        tag: "Recipes",
        href: `${DOCS_BASE}/guides/environments-and-mics/`,
        summary: "Copy-paste presets for quiet desks, open offices, Bluetooth earbuds, and USB/XLR mics.",
      },
      {
        title: "Interactive Pipeline Simulator",
        tag: "Simulator",
        href: `${DOCS_BASE}/architecture/voice-pipeline/`,
        summary: "Step through quiet mics, coworkers, and quoted keywords across every gate.",
      },
    ],
  },
  {
    id: "context",
    label: "Context & Screen Memory",
    shortLabel: "Context & Memory",
    headline: "Context & Screen Memory",
    summary:
      "Lazy desktop awareness and strictly local rolling memory — escalating from idle checks to native UI trees and local OCR, paired with bot-free call transcription.",
    activeNodes: ["wake", "context", "record"],
    activeEdges: ["s23", "s34", "bRecordDirect"],
    pulsePaths: [
      { id: "p-c1", d: PATH_RECORD_DIRECT, dur: "3.4s", begin: "0s" },
      { id: "p-c2", d: PATH_RECORD_DIRECT, dur: "3.4s", begin: "1.7s" },
    ],
    defaultSelected: "stage:context",
    technologies: [
      { name: "Tiered Capture (T0→T2)", runtime: "Lazy Escalation", role: "Skip idle frames → OS UI tree → local OCR" },
      { name: "Privacy Exclusion Layer", runtime: "OS Capture Guard", role: "Drops password & private windows pre-capture" },
      { name: "Bot-Free Call Diarization", runtime: "Dual-Stream Audio", role: "Separates your mic from labeled remote speakers" },
      { name: "Tiered Local Memory", runtime: "Bounded Local Index", role: "Hot RAM moments → pruned snapshots → fast search" },
    ],
    docs: [
      {
        title: "Context & Target Routing",
        tag: "Stage 03",
        href: `${DOCS_BASE}/guides/voice-typing/`,
        summary: "Tiered UI/OCR capture, App Adapters, and 5 non-focus-stealing voice routes.",
      },
      {
        title: "Record, Diarization & Dashcam",
        tag: "Surface",
        href: `${DOCS_BASE}/surfaces/record-and-dashcam/`,
        summary: "Bot-free call transcription, local speaker labels, and rolling Dashcam clips.",
      },
    ],
  },
  {
    id: "ai",
    label: "Local AI & HUD Surfaces",
    shortLabel: "Local AI & HUD",
    headline: "Local AI & HUD Surfaces",
    summary:
      "On-device reasoning anchored directly to what you're viewing or highlighting — backed by a swappable embedded or BYO model runtime with secret scrubbing and prompt fencing.",
    activeNodes: ["context", "ask"],
    activeEdges: ["s34", "s45", "bAsk"],
    pulsePaths: [
      { id: "p-a1", d: PATH_ASK, dur: "3.2s", begin: "0s" },
      { id: "p-a2", d: PATH_ASK, dur: "3.2s", begin: "1.6s" },
    ],
    defaultSelected: "surface:ask",
    technologies: [
      { name: "Embedded Local LLM", runtime: "Swappable Runtime", role: "Bundled offline model or BYO local/cloud provider" },
      { name: "Highlight-to-Explain Pill", runtime: "Floating Overlay", role: "Instant inline explanations with zero focus steal" },
      { name: "Ask HUD Wake Word", runtime: "Hot-Pivot Guard", role: "Say 'Bugle' from any app without typing noise" },
      { name: "Prompt & Privacy Fencing", runtime: "Security Boundary", role: "Secret redaction & untrusted-context isolation" },
    ],
    docs: [
      {
        title: "Ask HUD & Anchor Pill",
        tag: "Surface",
        href: `${DOCS_BASE}/surfaces/ask-hud-and-anchor-pill/`,
        summary: "Screen-grounded Q&A, floating ✨ Explain pill, local AI runtime, and BYO providers.",
      },
    ],
  },
  {
    id: "agent",
    label: "Agent Bridge & Platform",
    shortLabel: "Agent Bridge",
    headline: "Agent Bridge & Platform",
    summary:
      "Connects external coding agents to Bugle's live screen and memory over scoped local MCP, with Attention Queue triage and hash-verified extensibility.",
    activeNodes: ["wake", "context", "mcp"],
    activeEdges: ["s23", "bMcpDirect"],
    pulsePaths: [
      { id: "p-m1", d: PATH_MCP_DIRECT, dur: "2.8s", begin: "0s" },
      { id: "p-m2", d: PATH_MCP_DIRECT, dur: "2.8s", begin: "1.4s" },
    ],
    defaultSelected: "surface:mcp",
    technologies: [
      { name: "Local MCP Server", runtime: "Loopback Bridge", role: "Live screen, memory & transcript tools for agents" },
      { name: "Attention Queue", runtime: "Multi-Agent Triage", role: "Surface approvals & errors with Auto-Next jump" },
      { name: "Scoped Local Auth", runtime: "Isolated Tokens", role: "Separates agent read tools from host controls" },
      { name: "Extensible Tools SDK", runtime: "JSON · WS · Native", role: "Hash-verified custom actions, prompts & adapters" },
    ],
    docs: [
      {
        title: "Coding Agent MCP & Extensibility",
        tag: "Surface",
        href: `${DOCS_BASE}/surfaces/mcp-and-extensibility/`,
        summary: "1-click MCP setup, agent desktop tools, Attention Queue, and custom JSON adapters.",
      },
      {
        title: "Settings & Security Reference",
        tag: "Reference",
        href: `${DOCS_BASE}/architecture/end-of-turn-and-settings/`,
        summary: "Every setting in plain English plus local-first privacy, hashing, and permission guarantees.",
      },
    ],
  },
];

export const MINI_NAV_STAGES = [
  { id: "capture", label: "Mic DSP", href: `${DOCS_BASE}/architecture/capture-and-dsp/`, color: "#38bdf8" },
  { id: "wake", label: "Wake & Lock", href: `${DOCS_BASE}/architecture/wake-gates-and-voice-lock/`, color: "#38bdf8" },
  { id: "context", label: "Context", href: `${DOCS_BASE}/guides/voice-typing/`, color: "#38bdf8" },
  { id: "stt", label: "Speech STT", href: `${DOCS_BASE}/architecture/streaming-stt-and-text/`, color: "#38bdf8" },
  { id: "submit", label: "Auto-Submit", href: `${DOCS_BASE}/guides/auto-submit-and-keywords/`, color: "#38bdf8" },
] as const;

export const MINI_NAV_SURFACES = [
  { id: "ask", label: "Ask HUD & Pill", href: `${DOCS_BASE}/surfaces/ask-hud-and-anchor-pill/`, color: "#38bdf8" },
  { id: "record", label: "Record & Dashcam", href: `${DOCS_BASE}/surfaces/record-and-dashcam/`, color: "#38bdf8" },
  { id: "mcp", label: "Agent MCP", href: `${DOCS_BASE}/surfaces/mcp-and-extensibility/`, color: "#38bdf8" },
] as const;
