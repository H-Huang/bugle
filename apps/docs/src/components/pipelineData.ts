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

export type JourneyId = "all" | "typing" | "ask" | "record" | "mcp";

export interface SubPart {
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
  kind: "stage" | "surface";
  badge: string;
  shortLabel: string;
  microRole: string;
  title: string;
  sidebarTitle: string;
  href: string;
  summary: string;
  source: string;
  subParts: SubPart[];
}

export interface JourneyMode {
  id: JourneyId;
  label: string;
  activeNodes: PipelineNodeId[];
  activeEdges: string[];
  pulsePaths: { id: string; d: string; dur: string; begin: string }[];
  defaultSelected: string;
}

export const PIPELINE_STAGES: PipelineNode[] = [
  {
    id: "capture",
    kind: "stage",
    badge: "01",
    shortLabel: "Mic",
    microRole: "Level & denoise",
    title: "1. Mic & Audio Cleanup",
    sidebarTitle: "1. Mic & Audio Cleanup",
    href: `${DOCS_BASE}/architecture/capture-and-dsp/`,
    summary:
      "Captures any laptop, Bluetooth, or USB/XLR mic at 16 kHz mono, removes room rumble, levels quiet microphones, and releases the OS mic completely on mute.",
    source: "crates/perception/src/audio.rs · crates/dictation-core/src/dsp.rs",
    subParts: [
      {
        id: "capture-swap",
        label: "Capture & Hot-Swap",
        tag: "cpal · 16 kHz",
        what: "Resamples 48/44.1/16/8 kHz input to 16 kHz mono f32, recovers dropped Bluetooth HFP/A2DP streams, and probes OS default input every 2 s while idle.",
        why: "Closing the OS audio handle when muted turns off macOS's orange mic dot and returns AirPods to full stereo instead of tinny headset audio.",
        inputLabel: "Raw device",
        before: "48 kHz AirPods or newly plugged USB mic",
        outputLabel: "Normalized feed",
        after: "16 kHz mono PCM (0% cloud, auto-switched)",
        settingKey: "stt.inputDevice",
      },
      {
        id: "capture-dsp",
        label: "Adaptive DSP & AGC",
        tag: "100 Hz HPF · +20 dB",
        what: "Runs a 100 Hz hum filter, tracks each mic's ambient room floor via MicLevelTracker, gates silence to -67 dBFS, and smoothly boosts quiet speech up to +20 dB.",
        why: "We intentionally avoid macOS VoiceProcessingIO because it forces MacBook array mics into a 9-channel aggregate that attenuates speech by ~44 dB.",
        inputLabel: "Quiet USB mic",
        before: "Low speech RMS + steady AC/fan rumble",
        outputLabel: "Leveled speech",
        after: "Steady 0.065 target RMS; silent gaps clamped",
        settingKey: "stt.vadThreshold",
      },
    ],
  },
  {
    id: "wake",
    kind: "stage",
    badge: "02",
    shortLabel: "Guard",
    microRole: "Wake & privacy",
    title: "2. Wake, Privacy & Safety",
    sidebarTitle: "2. Wake, Privacy & Safety",
    href: `${DOCS_BASE}/architecture/wake-gates-and-voice-lock/`,
    summary:
      "Keeps Whisper asleep (~1% CPU, 0% GPU) until focus, proximity, sustained speech, and privacy rules all pass.",
    source: "apps/desktop/src-tauri/src/always_on_voice.rs · crates/perception/src/privacy.rs",
    subParts: [
      {
        id: "wake-funnel",
        label: "4-Layer Acoustic Funnel",
        tag: "<2 ms · ~1% CPU",
        what: "Checks editable cursor + 30 s AFK & 18 s room-conversation cooldown → raw pre-AGC near-field SNR → Silero sustained-speech frames → opt-in Owner Voice Lock on Apple Neural Engine (~1.7 ms, wake + mid-session). Outside text inputs, runs a fast Whisper wake-word probe for 'Bugle' (configurable) after all 0%-GPU guards pass.",
        why: "Measuring proximity *before* AGC prevents distant coworkers or YouTube speakers from getting boosted into waking the GPU.",
        inputLabel: "Room audio",
        before: "Coworker talking 3 m away or laptop video",
        outputLabel: "Wake gate",
        after: "Rejected before GPU; 300 ms pre-roll kept for you",
        settingKey: "stt.ownerVoiceLockEnabled · stt.ownerVoiceLockThreshold",
      },
      {
        id: "wake-privacy",
        label: "Privacy Guard & Secure Input",
        tag: "GPU Exclusion · AX",
        what: "Blocks password boxes (AXSecureTextField + IsSecureEventInputEnabled), excludes sensitive apps & Incognito windows at the ScreenCaptureKit GPU layer, and scrubs secret tokens.",
        why: "Excluding windows at the GPU compositor layer guarantees private frames never touch RAM, OCR, Dashcam disk, or LLM prompts.",
        inputLabel: "Sensitive window",
        before: "1Password, login field, or Private browser tab",
        outputLabel: "Safety rule",
        after: "Mic disarmed + pixels excluded at GPU layer",
        settingKey: "privacy.excludedApps",
      },
    ],
  },
  {
    id: "context",
    kind: "stage",
    badge: "03",
    shortLabel: "Context",
    microRole: "Tiered & routed",
    title: "3. Context & Target Routing",
    sidebarTitle: "3. Context & Target Routing",
    href: `${DOCS_BASE}/guides/voice-typing/`,
    summary:
      "Uses a tiered capture & memory hierarchy plus App Adapters to understand your active desktop with minimal CPU and route speech without stealing focus.",
    source: "crates/context-engine/src/ · crates/perception/src/fast_action.rs",
    subParts: [
      {
        id: "ctx-capture-tiers",
        label: "Capture Tiers (T0 → T2)",
        tag: "<1 ms → 150 ms",
        what: "Tier 0 checks window metadata + dHash diff (<1 ms, skips idle frames). Tier 1 reads the native macOS Accessibility tree (~20–50 ms). Tier 2 runs ScreenCaptureKit + Apple Vision OCR (~80–150 ms) only when AX text is sparse.",
        why: "Escalating lazily from cheapest to richest signal keeps background context near-zero overhead while still reading terminals, Electron apps, and canvas UIs.",
        inputLabel: "Desktop poll",
        before: "Unchanged window vs. sparse Electron/terminal UI",
        outputLabel: "Escalated tier",
        after: "Skipped at T0, read via T1 AX, or OCR'd at T2",
        settingKey: "stt.useScreenContextPrompt",
      },
      {
        id: "ctx-memory-tiers",
        label: "Memory Tiers (RAM → FTS5)",
        tag: "3 min · Hours · Days",
        what: "Tier-1 RAM keeps ~3 min of Hot UI Moments (clicks/switches). Tier-2 Disk holds short-lived JPEG keyframes (hours). Tier-3 SQLite FTS5 indexes OCR, timelines, and transcripts for multi-day <5 ms search.",
        why: "Expiring bulky JPEGs early while keeping lightweight FTS5 text gives instant recall of last week's errors without bloating SSD storage.",
        inputLabel: "Captured frames",
        before: "Continuous screen snapshots + audio transcripts",
        outputLabel: "Tiered retention",
        after: "Hot RAM ring + pruned JPEGs + fast FTS5 text",
        settingKey: "dashcam.retentionHours",
      },
      {
        id: "ctx-adapters",
        label: "App Adapters & Target Router",
        tag: "5 Voice Modes",
        what: "Matches focused windows against built-in adapters (Orca worktree/pane handles, IDEs, browsers, terminals) and routes audio to External Typing, HUD PromptBar, Anchor Pill, Ask HUD, or Record.",
        why: "Tracking Orca's exact pane handle and routing HUD inputs over IPC eliminates focus-stealing and makes Switch-to-Submit land in the right terminal.",
        inputLabel: "Focused target",
        before: "Orca split pane, Highlight Pill, or static webpage",
        outputLabel: "Active route",
        after: "Exact pane/IPC channel selected (0 focus steal)",
        settingKey: "stt.alwaysOnVoiceScope · stt.alwaysOnIdleStandbySecs",
      },
    ],
  },
  {
    id: "stt",
    kind: "stage",
    badge: "04",
    shortLabel: "Speech",
    microRole: "Dual-model STT",
    title: "4. Speech, Diff & Polish",
    sidebarTitle: "4. Speech, Diff & Polish",
    href: `${DOCS_BASE}/architecture/streaming-stt-and-text/`,
    summary:
      "Combines Dual-Model Whisper streaming, prefix-locked diffing, and <1 ms deterministic cleanup so words feel instant yet land accurately.",
    source: "crates/dictation-core/src/engine.rs · crates/dictation-core/src/text_pipeline.rs",
    subParts: [
      {
        id: "stt-dual",
        label: "Dual-Model Whisper",
        tag: "Fast Draft + Heavy Polish",
        what: "Streams greedy live partials on a fast model (base.en / base) while you speak, then runs the primary model (large-v3-turbo-q8_0, beam size 3) on pause & finalization — biased with screen & custom vocab terms.",
        why: "Single heavy models lag behind fast speech while small models botch jargon; Dual-Model delivers snappy live feedback AND high-accuracy final phrasing.",
        inputLabel: "Live audio",
        before: "Fast continuous sentence with technical jargon",
        outputLabel: "Two-pass STT",
        after: "Instant draft live → beam-3 polish on pause",
        settingKey: "stt.model · stt.streamingModel · stt.finalPassBeamSize",
      },
      {
        id: "stt-diff",
        label: "Prefix-Locked Diff & Rollover",
        tag: "LiveDictationEngine",
        what: "Locks confirmed earlier words in place while only revising the trailing unstable tail, and smoothly rolls past Whisper's 30 s window (~25 s overlap merge).",
        why: "Without prefix locking, tiny Whisper punctuation/word jitter on earlier words would trigger jarring runaway backspaces across your prompt.",
        inputLabel: "New partial",
        before: "Whisper revises word #12 in a 20-word prompt",
        outputLabel: "Minimal edit",
        after: "Prefix locked; only trailing delta backspaced",
        settingKey: "stt.language",
      },
      {
        id: "stt-cleanup",
        label: "<1 ms Cleanup & Smart Polish",
        tag: "Deterministic + Opt-In LLM",
        what: "DictationTextPipeline strips standalone fillers ('um/uh') and rewrites custom vocabulary aliases in <1 ms; optional Smart Polish LLM triggers *only* when Whisper confidence is low.",
        why: "Keeping cleanup deterministic by default adds zero latency and never hallucinates rewrites, reserving LLM polish strictly for low-confidence rescues.",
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
    kind: "stage",
    badge: "05",
    shortLabel: "Turn",
    microRole: "Safe auto-send",
    title: "5. Turn Detection & Auto-Submit",
    sidebarTitle: "5. Turn Detection & Auto-Submit",
    href: `${DOCS_BASE}/guides/auto-submit-and-keywords/`,
    summary:
      "Detects end-of-turn safely using per-app policy tiers, acoustic Smart Turn prosody, Switch-to-Submit, and grammar-guarded spoken keywords.",
    source: "crates/dictation-core/src/turn_detector.rs · crates/dictation-core/src/auto_submit.rs",
    subParts: [
      {
        id: "sub-tiers",
        label: "App Safety Tiers",
        tag: "3 Policy Levels",
        what: "Full Auto-Submit for allowlisted AI tools (Orca, Claude, Cursor, Codex, ChatGPT); Keyword-Only for Slack, Discord, iMessage & terminals; Manual-Only for code editors and docs.",
        why: "An accidental Enter in Slack or a shell hurts way more than in an AI chat, so passive timers are strictly limited to AI agent surfaces.",
        inputLabel: "Active app",
        before: "Orca agent pane vs. Slack DM vs. Rust file",
        outputLabel: "Submit policy",
        after: "Full ring+switch · Keyword only · Manual only",
        settingKey: "stt.dictationAutoSubmitApps",
      },
      {
        id: "sub-turn",
        label: "Smart Turn & Switch-to-Submit",
        tag: "ONNX Prosody · Background ⏎",
        what: "Combines on-device Smart Turn ONNX prosody + syntactic closure into a calm 2.5–3.8 s ring (or zero timers in switchOnly); clicking away sends Enter to the *previous* pane/PID.",
        why: "Pure silence timers cut you off mid-thought — scoring intonation + clause closure and letting focus-switch act as an explicit 'send' eliminates rushed pauses.",
        inputLabel: "Pause or click away",
        before: "Finished prompt + switch to browser/other pane",
        outputLabel: "Targeted send",
        after: "Enter dispatched to previous pane in background",
        settingKey: "stt.dictationAutoSubmitMode · stt.autoSubmitAccelerateOnSwitch",
      },
      {
        id: "sub-keywords",
        label: "Grammar-Guarded Keywords",
        tag: "250 ms Tail Check",
        what: "Matches trailing 'submit', 'send', or 'send it', waits 250 ms for silence, strips the word, and presses Enter — while ignoring phrases like 'to submit', 'auto-submit', or 'says submit'.",
        why: "Checking the preceding connector/quoting word prevents normal technical speech about submit buttons from misfiring.",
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
    kind: "surface",
    badge: "Surface",
    shortLabel: "Type & Submit",
    microRole: "AI tools & chat",
    title: "Type & Auto-Submit",
    sidebarTitle: "5. Turn Detection & Auto-Submit",
    href: `${DOCS_BASE}/guides/auto-submit-and-keywords/`,
    summary:
      "The primary hands-free coding loop: stream polished speech directly into any editable app and dispatch Enter cleanly even after you walk away.",
    source: "apps/desktop/src-tauri/src/dictation.rs · crates/adapters/src/orca.rs",
    subParts: [
      {
        id: "surf-type-delivery",
        label: "Targeted Pane Delivery",
        tag: "Orca CLI · CGEventPostToPid",
        what: "Injects live keystrokes into the active text box and delivers Enter either to the cached Orca pane handle or directly to the previous app PID in the background.",
        why: "Standard synthetic Return keys only hit whichever window is frontmost; PID and pane-handle targeting makes 'Fire & Walk Away' reliable while multitasking.",
        inputLabel: "Dictate + switch",
        before: "Speak prompt in Orca pane A, click pane B",
        outputLabel: "Delivered to A",
        after: "Pane A submits cleanly while you work in B",
        settingKey: "stt.autoSubmitAccelerateOnSwitch",
      },
      {
        id: "surf-type-modes",
        label: "Timed vs. Switch-Only",
        tag: "Zero-Timer Option",
        what: "Choose 'timed' (calm Smart Turn ring + Switch-to-Submit + keywords) or 'switchOnly' (removes passive countdown timers entirely while keeping switch & spoken submit).",
        why: "Slower, deliberate thinkers can turn off timers completely without losing hands-free submission.",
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
    kind: "surface",
    badge: "Surface",
    shortLabel: "Ask HUD & Pill",
    microRole: "Screen & highlight Q&A",
    title: "Ask HUD & Anchor Pill",
    sidebarTitle: "Ask HUD & Anchor Pill",
    href: `${DOCS_BASE}/surfaces/ask-hud-and-anchor-pill/`,
    summary:
      "Ask about whatever is on your screen or highlighted in any app without switching windows, backed by local Metal LLMs and prompt-injection isolation.",
    source: "crates/embedded-llm/ · apps/desktop/src-tauri/src/dictation.rs",
    subParts: [
      {
        id: "surf-ask-pill",
        label: "Ask HUD Wake Word & Anchor Pill",
        tag: '"Bugle" · Zero Focus Steal',
        what: "Say your configurable Ask HUD Wake Word (default 'Bugle') from any app — hot-pivoting away from text boxes with 0 leaked keystrokes and a grammar guard — or press ⌥Space / highlight text for the floating Anchor Pill with 1.8 s Continue-to-Amend.",
        why: "Separating wake-word Q&A from Focus-Armed typing lets you ask Bugle a question mid-workflow without switching windows or polluting your editor input.",
        inputLabel: "Wake word or selection",
        before: '"Bugle, why did this panic?" while cursor is in Orca',
        outputLabel: "Floating card",
        after: "0 chars typed in Orca; grounded Ask HUD answer",
        settingKey: "stt.wakeWordEnabled · stt.wakeWord · stt.askAutoSendEnabled",
      },
      {
        id: "surf-ask-llm",
        label: "Local Metal LLM & Isolation",
        tag: "Qwen3.5 · <untrusted_context>",
        what: "Runs local SHA-256-verified Qwen3.5 Metal GGUF out of the box (or BYO OpenAI/Anthropic/Gemini/Ollama), scrubbing secrets and wrapping screen text in <untrusted_context> tags.",
        why: "Webpages and logs can contain hidden prompt injections or API keys — framing screen data as untrusted and redacting secrets prevents hijacking or leaks.",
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
    kind: "surface",
    badge: "Surface",
    shortLabel: "Record & Dashcam",
    microRole: "Calls & local memory",
    title: "Record, Diarization & Dashcam",
    sidebarTitle: "Record, Diarization & Dashcam",
    href: `${DOCS_BASE}/surfaces/record-and-dashcam/`,
    summary:
      "Dual-stream meeting transcription with Apple Neural Engine speaker labels plus a strictly local, tiered Dashcam timeline.",
    source: "crates/context-engine/ · crates/dictation-core/src/diarization.rs",
    subParts: [
      {
        id: "surf-rec-diarize",
        label: "Dual-Stream + ANE Diarization",
        tag: "Mic + System · CAM++",
        what: "Captures your mic ('Me') and remote system audio on separate channels, clustering remote voices with CAM++ 192-D CoreML embeddings on the Apple Neural Engine.",
        why: "Separating mic from system output guarantees your voice is never mislabeled, and running CAM++ on ANE leaves Metal GPU free for Whisper.",
        inputLabel: "Meeting audio",
        before: "Your mic + Zoom/Meet multi-speaker output",
        outputLabel: "Labeled transcript",
        after: "Me / Speaker 1 / Speaker 2 timeline",
        settingKey: "stt.callMicDefaultOn",
      },
      {
        id: "surf-rec-dashcam",
        label: "Local Dashcam & Egress Guard",
        tag: "0600 SQLite · No Cloud",
        what: "Indexes non-excluded screens in local 0600 SQLite FTS5 with tiered retention (RAM hot moments → hourly JPEGs → multi-day text) and supports retroactive clip saving.",
        why: "Passive Dashcam audio is hard-blocked from cloud STT providers even if you use cloud STT for dictation, so background audio never uploads silently.",
        inputLabel: "Rolling history",
        before: "Screens + calls across the workday",
        outputLabel: "Instant recall",
        after: "<5 ms local search + saved repro clips",
        settingKey: "dashcam.enabled · dashcam.retentionHours",
      },
    ],
  },
  {
    id: "mcp",
    kind: "surface",
    badge: "Surface",
    shortLabel: "Agent MCP",
    microRole: "12 local agent tools",
    title: "Coding Agent MCP & Extensibility",
    sidebarTitle: "Coding Agent MCP & Extensibility",
    href: `${DOCS_BASE}/surfaces/mcp-and-extensibility/`,
    summary:
      "Connects external coding agents to Bugle's live screen, timeline, transcripts, and HUD cards over local stdio MCP — plus JSON-extensible tools and adapters.",
    source: "crates/mcp-server/ · apps/desktop/src-tauri/src/http_server.rs",
    subParts: [
      {
        id: "surf-mcp-tools",
        label: "12 Local MCP Tools",
        tag: "bugle-mcp",
        what: "One-click setup for Claude Code, Cursor, Antigravity, and Orca exposes capture_screen, get_current_context, search_memory, get_timeline, get_transcript_window, save_clip, and push_hud_card.",
        why: "Agents get fresh, non-focus-stealing desktop eyes and ears locally without uploading continuous screenshots to third-party services.",
        inputLabel: "Agent request",
        before: "capture_screen or search_memory('clippy error')",
        outputLabel: "Grounded context",
        after: "Fresh frame / FTS5 matches + live HUD card",
        settingKey: "mcp.enabled",
      },
      {
        id: "surf-mcp-sec",
        label: "Scoped Token & Manifest Pinning",
        tag: "mcp-token · SHA-256",
        what: "Authenticates MCP with a dedicated rotatable mcp-token (0600) separate from privileged /api/v1/* host-control routes; pins custom tool.json / adapter.json scripts by SHA-256.",
        why: "Splitting tokens prevents an untrusted agent prompt from calling host control APIs, and hash pinning blocks silent tampering of custom JSON tools.",
        inputLabel: "External extension",
        before: "MCP client or custom adapter.json on disk",
        outputLabel: "Verified boundary",
        after: "Scoped access + SHA-256 approval required",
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

export const JOURNEY_MODES: JourneyMode[] = [
  {
    id: "all",
    label: "All Flows",
    activeNodes: ["capture", "wake", "context", "stt", "submit", "ask", "record", "mcp"],
    activeEdges: ["s12", "s23", "s34", "s45", "bType", "bAsk", "bRecord", "bMcp"],
    pulsePaths: [
      { id: "p-type", d: PATH_TYPE, dur: "3.8s", begin: "0s" },
      { id: "p-ask", d: PATH_ASK, dur: "3.8s", begin: "1.9s" },
      { id: "p-rec", d: PATH_RECORD_BUS, dur: "4.2s", begin: "0.95s" },
    ],
    defaultSelected: "stage:context",
  },
  {
    id: "typing",
    label: "Voice Type",
    activeNodes: ["capture", "wake", "context", "stt", "submit"],
    activeEdges: ["s12", "s23", "s34", "s45", "bType"],
    pulsePaths: [
      { id: "p-t1", d: PATH_TYPE, dur: "3.2s", begin: "0s" },
      { id: "p-t2", d: PATH_TYPE, dur: "3.2s", begin: "1.6s" },
    ],
    defaultSelected: "stage:stt",
  },
  {
    id: "ask",
    label: "Ask Screen",
    activeNodes: ["capture", "wake", "context", "stt", "submit", "ask"],
    activeEdges: ["s12", "s23", "s34", "s45", "bAsk"],
    pulsePaths: [
      { id: "p-a1", d: PATH_ASK, dur: "3.2s", begin: "0s" },
      { id: "p-a2", d: PATH_ASK, dur: "3.2s", begin: "1.6s" },
    ],
    defaultSelected: "surface:ask",
  },
  {
    id: "record",
    label: "Call & Dashcam",
    activeNodes: ["capture", "wake", "context", "stt", "record"],
    activeEdges: ["s12", "s23", "s34", "bRecordDirect"],
    pulsePaths: [
      { id: "p-r1", d: PATH_RECORD_DIRECT, dur: "3.4s", begin: "0s" },
      { id: "p-r2", d: PATH_RECORD_DIRECT, dur: "3.4s", begin: "1.7s" },
    ],
    defaultSelected: "surface:record",
  },
  {
    id: "mcp",
    label: "Agent MCP",
    activeNodes: ["wake", "context", "mcp"],
    activeEdges: ["s23", "bMcpDirect"],
    pulsePaths: [
      { id: "p-m1", d: PATH_MCP_DIRECT, dur: "2.8s", begin: "0s" },
      { id: "p-m2", d: PATH_MCP_DIRECT, dur: "2.8s", begin: "1.4s" },
    ],
    defaultSelected: "surface:mcp",
  },
];

export const MINI_NAV_STAGES = [
  { id: "capture", label: "1. Mic", href: `${DOCS_BASE}/architecture/capture-and-dsp/`, color: "#38bdf8" },
  { id: "wake", label: "2. Wake & Privacy", href: `${DOCS_BASE}/architecture/wake-gates-and-voice-lock/`, color: "#38bdf8" },
  { id: "context", label: "3. Context", href: `${DOCS_BASE}/guides/voice-typing/`, color: "#38bdf8" },
  { id: "stt", label: "4. Speech", href: `${DOCS_BASE}/architecture/streaming-stt-and-text/`, color: "#38bdf8" },
  { id: "submit", label: "5. Submit", href: `${DOCS_BASE}/guides/auto-submit-and-keywords/`, color: "#38bdf8" },
] as const;

export const MINI_NAV_SURFACES = [
  { id: "ask", label: "Ask HUD", href: `${DOCS_BASE}/surfaces/ask-hud-and-anchor-pill/`, color: "#38bdf8" },
  { id: "record", label: "Record & Dashcam", href: `${DOCS_BASE}/surfaces/record-and-dashcam/`, color: "#38bdf8" },
  { id: "mcp", label: "Agent MCP", href: `${DOCS_BASE}/surfaces/mcp-and-extensibility/`, color: "#38bdf8" },
] as const;
