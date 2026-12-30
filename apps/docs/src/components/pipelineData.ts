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
    microRole: "cpal · DSP",
    techTag: "cpal · 100 Hz HPF · +20 dB AGC",
    title: "Mic & Audio Cleanup",
    sidebarTitle: "Mic & Audio Cleanup",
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
    componentId: "voice",
    kind: "stage",
    badge: "02",
    shortLabel: "Guard",
    microRole: "Silero · ANE",
    techTag: "Silero VAD ONNX · CoreML ANE · AX",
    title: "Wake Gates & Voice Lock",
    sidebarTitle: "Wake Gates & Voice Lock",
    href: `${DOCS_BASE}/architecture/wake-gates-and-voice-lock/`,
    summary:
      "Keeps STT asleep (~1% CPU, 0% GPU) until focus, proximity, Silero VAD sustained speech, Owner Voice Lock, and privacy rules all pass.",
    source: "apps/desktop/src-tauri/src/always_on_voice.rs · crates/perception/src/privacy.rs",
    subParts: [
      {
        id: "wake-funnel",
        label: "4-Layer Acoustic Funnel",
        tag: "Silero ONNX · CoreML ANE",
        what: "Checks editable cursor + 30 s AFK & 18 s room-conversation cooldown → raw pre-AGC near-field SNR → Silero VAD ONNX sustained-speech frames → opt-in Owner Voice Lock on Apple Neural Engine (~1.7 ms, wake + mid-session).",
        why: "Measuring proximity *before* AGC prevents distant coworkers or laptop speakers from getting boosted into waking STT.",
        inputLabel: "Room audio",
        before: "Coworker talking 3 m away or laptop video",
        outputLabel: "Wake gate",
        after: "Rejected before STT; 300 ms pre-roll kept for you",
        settingKey: "stt.ownerVoiceLockEnabled · stt.ownerVoiceLockThreshold",
      },
      {
        id: "wake-privacy",
        label: "Privacy Guard & Secure Input",
        tag: "ScreenCaptureKit · AX",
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
    componentId: "context",
    kind: "stage",
    badge: "03",
    shortLabel: "Context",
    microRole: "AX · Vision OCR",
    techTag: "dHash · macOS AX · Apple Vision OCR",
    title: "Context & Target Routing",
    sidebarTitle: "Context & Target Routing",
    href: `${DOCS_BASE}/guides/voice-typing/`,
    summary:
      "Uses a tiered capture & memory hierarchy plus App Adapters to understand your active desktop with minimal CPU and route speech without stealing focus.",
    source: "crates/context-engine/src/ · crates/perception/src/fast_action.rs",
    subParts: [
      {
        id: "ctx-capture-tiers",
        label: "Capture Tiers (T0 → T2)",
        tag: "dHash · AX · Vision OCR",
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
        tag: "RAM Ring · JPEG · SQLite FTS5",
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
    componentId: "voice",
    kind: "stage",
    badge: "04",
    shortLabel: "Speech",
    microRole: "Parakeet · Whisper",
    techTag: "Parakeet TDT ONNX · Whisper.cpp Metal",
    title: "Speech, Diff & Polish",
    sidebarTitle: "Speech, Diff & Polish",
    href: `${DOCS_BASE}/architecture/streaming-stt-and-text/`,
    summary:
      "Runs Parakeet TDT 0.6B v2 INT8 ONNX (default for English) or Whisper.cpp Metal (multilingual & fallback) with prefix-locked diffing and <1 ms deterministic cleanup.",
    source: "crates/dictation-core/src/engine.rs · crates/dictation-core/src/text_pipeline.rs",
    subParts: [
      {
        id: "stt-dual",
        label: "Parakeet TDT & Whisper.cpp",
        tag: "INT8 ONNX · Metal GPU",
        what: "Defaults to NVIDIA Parakeet TDT 0.6B v2 (INT8 ONNX CPU, ~616 MB, shallow-fusion hotword biasing) for ultra-fast English dictation, with dual-model Whisper.cpp Metal (fast draft + beam-3 polish) for multilingual speech.",
        why: "Parakeet TDT runs fast on P-core CPU without GPU contention or dual-model downloads, while Whisper.cpp covers 90+ languages with screen-context prompting.",
        inputLabel: "Live audio",
        before: "Fast continuous sentence with technical jargon",
        outputLabel: "Biased STT",
        after: "Low-latency streaming + accurate custom terms",
        settingKey: "stt.engine · stt.model · stt.finalPassBeamSize",
      },
      {
        id: "stt-diff",
        label: "Prefix-Locked Diff & Rollover",
        tag: "LiveDictationEngine",
        what: "Locks confirmed earlier words in place while only revising the trailing unstable tail, and smoothly rolls past long utterance windows with overlap merging.",
        why: "Without prefix locking, tiny punctuation or word jitter on earlier words would trigger jarring runaway backspaces across your prompt.",
        inputLabel: "New partial",
        before: "Decoder revises word #12 in a 20-word prompt",
        outputLabel: "Minimal edit",
        after: "Prefix locked; only trailing delta backspaced",
        settingKey: "stt.language",
      },
      {
        id: "stt-cleanup",
        label: "<1 ms Cleanup & Smart Polish",
        tag: "Deterministic + Opt-In LLM",
        what: "DictationTextPipeline strips standalone fillers ('um/uh') and rewrites custom vocabulary aliases in <1 ms; optional Smart Polish LLM triggers *only* when transcription confidence is low.",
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
    componentId: "voice",
    kind: "stage",
    badge: "05",
    shortLabel: "Turn",
    microRole: "Smart Turn ONNX",
    techTag: "Smart Turn ONNX · CGEventPostToPid",
    title: "Turn Detection & Auto-Submit",
    sidebarTitle: "Turn Detection & Auto-Submit",
    href: `${DOCS_BASE}/guides/auto-submit-and-keywords/`,
    summary:
      "Detects end-of-turn safely using per-app policy tiers, Smart Turn ONNX prosody, Switch-to-Submit, and grammar-guarded spoken keywords.",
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
    componentId: "voice",
    kind: "surface",
    badge: "Voice",
    shortLabel: "Type & Submit",
    microRole: "Pane & PID Enter",
    techTag: "Orca CLI · CGEventPostToPid",
    title: "Type & Auto-Submit",
    sidebarTitle: "Turn Detection & Auto-Submit",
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
    componentId: "ai",
    kind: "surface",
    badge: "Local AI",
    shortLabel: "Ask HUD & Pill",
    microRole: "Qwen3.5 Metal GGUF",
    techTag: "Qwen3.5 GGUF · llama.cpp Metal · Tauri Overlay",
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
        what: "Say your configurable Ask HUD Wake Word (default 'Bugle') from any app — hot-pivoting away from text boxes with 0 leaked keystrokes — or highlight text for the floating ✨ Explain Anchor Pill.",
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
        tag: "Qwen3.5 GGUF · <untrusted_context>",
        what: "Runs local SHA-256-verified Qwen3.5 Metal GGUF out of the box via llama.cpp (or BYO OpenAI/Anthropic/Gemini/Ollama), scrubbing secrets and wrapping screen text in <untrusted_context> tags.",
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
    componentId: "context",
    kind: "surface",
    badge: "Memory",
    shortLabel: "Record & Dashcam",
    microRole: "CAM++ ANE · FTS5",
    techTag: "ScreenCaptureKit · CAM++ CoreML ANE · SQLite FTS5",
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
        tag: "Mic + System · CAM++ 192-D",
        what: "Captures your mic ('Me') and remote system audio on separate channels via ScreenCaptureKit, clustering remote voices with CAM++ 192-D CoreML embeddings on the Apple Neural Engine.",
        why: "Separating mic from system output guarantees your voice is never mislabeled, and running CAM++ on ANE leaves Metal GPU free for inference.",
        inputLabel: "Meeting audio",
        before: "Your mic + Zoom/Meet multi-speaker output",
        outputLabel: "Labeled transcript",
        after: "Me / Speaker 1 / Speaker 2 timeline",
        settingKey: "stt.callMicDefaultOn",
      },
      {
        id: "surf-rec-dashcam",
        label: "Local Dashcam & Egress Guard",
        tag: "0600 SQLite FTS5 · No Cloud",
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
    componentId: "agent",
    kind: "surface",
    badge: "Agent",
    shortLabel: "Agent MCP",
    microRole: "Stdio MCP · 12 tools",
    techTag: "bugle-mcp Stdio · Attention Queue · 0600 Token",
    title: "Coding Agent MCP & Extensibility",
    sidebarTitle: "Coding Agent MCP & Extensibility",
    href: `${DOCS_BASE}/surfaces/mcp-and-extensibility/`,
    summary:
      "Connects external coding agents to Bugle's live screen, timeline, transcripts, and Attention Queue over local stdio MCP — plus SHA-256-pinned JSON tools and adapters.",
    source: "crates/mcp-server/ · apps/desktop/src-tauri/src/http_server.rs",
    subParts: [
      {
        id: "surf-mcp-tools",
        label: "12 Local MCP Tools & Attention Queue",
        tag: "bugle-mcp · Auto-Next",
        what: "One-click setup for Claude Code, Cursor, Antigravity, Codex, and Orca exposes capture_screen, get_current_context, search_memory, get_timeline, get_transcript_window, save_clip, and push_attention_item.",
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

export const COMPONENT_GROUPS: ComponentGroup[] = [
  {
    id: "all",
    label: "All Components",
    shortLabel: "All",
    headline: "End-to-End Local Architecture",
    summary:
      "Every stage runs 100% locally in Rust + Tauri v2 across CPU, Metal GPU, and Apple Neural Engine. Pick a component tab above to isolate its pipeline path, tech stack, and dedicated docs.",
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
      { name: "Parakeet TDT 0.6B v2", runtime: "INT8 ONNX · CPU", role: "Default English STT" },
      { name: "Whisper.cpp", runtime: "Metal GPU", role: "Multilingual & fallback STT" },
      { name: "Silero VAD + Voice Lock", runtime: "ONNX · CoreML ANE", role: "0%-GPU wake gating" },
      { name: "Smart Turn", runtime: "ONNX Prosody", role: "End-of-turn auto-submit" },
      { name: "Qwen3.5 GGUF", runtime: "llama.cpp · Metal", role: "Local Ask & Explain LLM" },
      { name: "CAM++ 192-D", runtime: "CoreML ANE", role: "Meeting speaker diarization" },
      { name: "SQLite FTS5", runtime: "0600 Local DB", role: "Tiered Dashcam search" },
      { name: "bugle-mcp", runtime: "Stdio MCP", role: "12 local coding-agent tools" },
    ],
    docs: [
      {
        title: "Voice & Speech Engine",
        tag: "6 guides",
        href: `${DOCS_BASE}/architecture/streaming-stt-and-text/`,
        summary: "Mic DSP, Silero VAD, Owner Voice Lock, Parakeet TDT / Whisper, Smart Turn, and mic recipes.",
      },
      {
        title: "Context & Screen Memory",
        tag: "2 guides",
        href: `${DOCS_BASE}/guides/voice-typing/`,
        summary: "Tiered T0→T2 AX/OCR capture, App Adapters, CAM++ meeting diarization, and local SQLite FTS5 Dashcam.",
      },
      {
        title: "Local AI & HUD Surfaces",
        tag: "1 guide",
        href: `${DOCS_BASE}/surfaces/ask-hud-and-anchor-pill/`,
        summary: "Embedded Qwen3.5 Metal GGUF, floating ✨ Explain Anchor Pill, Ask HUD wake word, and prompt fencing.",
      },
      {
        title: "Agent Bridge & Platform",
        tag: "2 guides",
        href: `${DOCS_BASE}/surfaces/mcp-and-extensibility/`,
        summary: "12 stdio MCP tools, Attention Queue & Auto-Next, JSON extensibility, and security/settings reference.",
      },
    ],
  },
  {
    id: "voice",
    label: "Voice & Speech Engine",
    shortLabel: "Voice & Speech",
    headline: "Voice & Speech Engine",
    summary:
      "Low-latency, always-on voice pipeline from raw mic capture to safe hands-free submission — staying at ~1% CPU until you actually speak into a valid target.",
    activeNodes: ["capture", "wake", "stt", "submit"],
    activeEdges: ["s12", "s23", "s34", "s45", "bType"],
    pulsePaths: [
      { id: "p-v1", d: PATH_TYPE, dur: "3.1s", begin: "0s" },
      { id: "p-v2", d: PATH_TYPE, dur: "3.1s", begin: "1.55s" },
    ],
    defaultSelected: "stage:stt",
    technologies: [
      { name: "cpal + Rust DSP", runtime: "16 kHz · 100 Hz HPF", role: "Adaptive room floor & +20 dB AGC" },
      { name: "Silero VAD", runtime: "ONNX · <2 ms", role: "Sustained speech detection" },
      { name: "Owner Voice Lock", runtime: "CoreML · ANE (~1.7 ms)", role: "Speaker verification gate" },
      { name: "Parakeet TDT 0.6B v2", runtime: "INT8 ONNX · CPU", role: "Default English STT (~616 MB)" },
      { name: "Whisper.cpp", runtime: "Metal GPU", role: "Multilingual & fallback STT" },
      { name: "Smart Turn", runtime: "ONNX Prosody", role: "End-of-turn + Switch-to-Submit" },
    ],
    docs: [
      {
        title: "Mic & Audio Cleanup",
        tag: "Stage 01",
        href: `${DOCS_BASE}/architecture/capture-and-dsp/`,
        summary: "Hot-swap capture, AirPods stereo recovery, 100 Hz HPF, and adaptive AGC.",
      },
      {
        title: "Wake Gates & Voice Lock",
        tag: "Stage 02",
        href: `${DOCS_BASE}/architecture/wake-gates-and-voice-lock/`,
        summary: "4-layer acoustic funnel, Owner Voice Lock on ANE, and password/privacy blocks.",
      },
      {
        title: "Speech, Diff & Polish",
        tag: "Stage 04",
        href: `${DOCS_BASE}/architecture/streaming-stt-and-text/`,
        summary: "Parakeet TDT, Whisper.cpp, prefix-locked diffing, and <1 ms cleanup.",
      },
      {
        title: "Turn Detection & Auto-Submit",
        tag: "Stage 05",
        href: `${DOCS_BASE}/guides/auto-submit-and-keywords/`,
        summary: "Smart Turn rings, Switch-to-Submit, app tiers, and guarded spoken keywords.",
      },
      {
        title: "Environments & Mic Recipes",
        tag: "Recipes",
        href: `${DOCS_BASE}/guides/environments-and-mics/`,
        summary: "Copy-paste presets for quiet desks, open offices, AirPods, and USB/XLR mics.",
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
      "Lazy desktop awareness and strictly local rolling memory — escalating from <1 ms dHash checks to macOS Accessibility and Vision OCR, paired with dual-stream meeting diarization.",
    activeNodes: ["wake", "context", "record"],
    activeEdges: ["s23", "s34", "bRecordDirect"],
    pulsePaths: [
      { id: "p-c1", d: PATH_RECORD_DIRECT, dur: "3.4s", begin: "0s" },
      { id: "p-c2", d: PATH_RECORD_DIRECT, dur: "3.4s", begin: "1.7s" },
    ],
    defaultSelected: "stage:context",
    technologies: [
      { name: "Tiered Capture (T0→T2)", runtime: "dHash · AX · Vision OCR", role: "Lazy <1 ms → 150 ms context" },
      { name: "ScreenCaptureKit", runtime: "macOS GPU Layer", role: "Privacy-excluded screen & call audio" },
      { name: "CAM++ 192-D", runtime: "CoreML · ANE", role: "Remote call speaker diarization" },
      { name: "SQLite FTS5", runtime: "0600 Local DB · <5 ms", role: "RAM → JPEG → multi-day search" },
    ],
    docs: [
      {
        title: "Context & Target Routing",
        tag: "Stage 03",
        href: `${DOCS_BASE}/guides/voice-typing/`,
        summary: "Tiered AX/OCR capture, App Adapters, and 5 non-focus-stealing voice routes.",
      },
      {
        title: "Record, Diarization & Dashcam",
        tag: "Surface",
        href: `${DOCS_BASE}/surfaces/record-and-dashcam/`,
        summary: "Bot-free call transcription, CAM++ ANE speaker labels, and local Dashcam clips.",
      },
    ],
  },
  {
    id: "ai",
    label: "Local AI & HUD Surfaces",
    shortLabel: "Local AI & HUD",
    headline: "Local AI & HUD Surfaces",
    summary:
      "On-device reasoning anchored directly to what you're looking at or highlighting — powered by an embedded Metal GGUF runtime with secret scrubbing and prompt-injection fencing.",
    activeNodes: ["context", "ask"],
    activeEdges: ["s34", "s45", "bAsk"],
    pulsePaths: [
      { id: "p-a1", d: PATH_ASK, dur: "3.2s", begin: "0s" },
      { id: "p-a2", d: PATH_ASK, dur: "3.2s", begin: "1.6s" },
    ],
    defaultSelected: "surface:ask",
    technologies: [
      { name: "Qwen3.5 GGUF", runtime: "llama.cpp · Metal GPU", role: "SHA-256-verified embedded LLM" },
      { name: "Anchor Pill Overlay", runtime: "Tauri v2 · Zero Focus Steal", role: "Highlight-to-Explain popover" },
      { name: "Ask HUD Wake Word", runtime: "Hot-Pivot Guard", role: "Say 'Bugle' from any app" },
      { name: "Prompt Fencing", runtime: "<untrusted_context>", role: "Secret redaction & injection barrier" },
    ],
    docs: [
      {
        title: "Ask HUD & Anchor Pill",
        tag: "Surface",
        href: `${DOCS_BASE}/surfaces/ask-hud-and-anchor-pill/`,
        summary: "Screen-grounded Q&A, floating ✨ Explain pill, local Qwen3.5 runtime, and BYO providers.",
      },
    ],
  },
  {
    id: "agent",
    label: "Agent Bridge & Platform",
    shortLabel: "Agent Bridge",
    headline: "Agent Bridge & Platform",
    summary:
      "Connects Claude Code, Cursor, Codex, Antigravity, and Orca to Bugle's live screen & memory over scoped local stdio MCP, with Attention Queue triage and SHA-256-pinned extensibility.",
    activeNodes: ["wake", "context", "mcp"],
    activeEdges: ["s23", "bMcpDirect"],
    pulsePaths: [
      { id: "p-m1", d: PATH_MCP_DIRECT, dur: "2.8s", begin: "0s" },
      { id: "p-m2", d: PATH_MCP_DIRECT, dur: "2.8s", begin: "1.4s" },
    ],
    defaultSelected: "surface:mcp",
    technologies: [
      { name: "bugle-mcp", runtime: "Stdio MCP · 12 Tools", role: "Live screen, memory & HUD bridge" },
      { name: "Attention Queue", runtime: "Auto-Next · Orca CLI", role: "Multi-agent approval & error triage" },
      { name: "Scoped mcp-token", runtime: "0600 Rotatable Auth", role: "Isolated from host-control routes" },
      { name: "Manifest Pinning", runtime: "SHA-256 JSON Tools", role: "Tamper-proof custom tools & adapters" },
    ],
    docs: [
      {
        title: "Coding Agent MCP & Extensibility",
        tag: "Surface",
        href: `${DOCS_BASE}/surfaces/mcp-and-extensibility/`,
        summary: "1-click MCP setup, 12 agent tools, Attention Queue, and custom JSON adapters.",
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
