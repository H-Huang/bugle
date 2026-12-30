export type TourTargetId =
  | "rail-mic"
  | "prompt-box"
  | "autosend-stage"
  | "mcp-stage"
  | "rail-queue"
  | "attention-strip"
  | "explain-pill"
  | "explain-popover"
  | "hud-call";

export type CalloutSide = "left" | "right" | "top" | "bottom";

export interface WalkthroughStep {
  id:
    | "intro"
    | "armed"
    | "speaking"
    | "autosubmit"
    | "mcp"
    | "sent"
    | "attention"
    | "explain-pill"
    | "explain-popover"
    | "call";
  target: TourTargetId | null;
  side: CalloutSide;
  accent: "emerald" | "rose" | "sky" | "amber" | "indigo" | "purple";
  title: string;
  body: string;
}

export const WALKTHROUGH_STEPS: WalkthroughStep[] = [
  {
    id: "intro",
    target: null,
    side: "bottom",
    accent: "sky",
    title: "See how Bugle works beside your apps",
    body: "Take a quick walkthrough of always-on voice typing, auto-submit, local MCP context, Attention Queue, and Ghost mode.",
  },
  {
    id: "armed",
    target: "rail-mic",
    side: "left",
    accent: "emerald",
    title: "Always-on mic, ready beside any app",
    body: "Bugle floats on the side with its detached tool rail. Green means it's armed for your voice.",
  },
  {
    id: "speaking",
    target: "prompt-box",
    side: "bottom",
    accent: "rose",
    title: "Speak naturally — words stream live",
    body: "Your voice types straight into the focused input as you talk, with zero copy-paste.",
  },
  {
    id: "autosubmit",
    target: "autosend-stage",
    side: "top",
    accent: "sky",
    title: "Auto-submits with ↵ Enter on pause",
    body: "When you finish a thought, Smart Turn winds down and presses Enter for you automatically.",
  },
  {
    id: "mcp",
    target: "mcp-stage",
    side: "top",
    accent: "indigo",
    title: "Agents pull your screen & memory via MCP",
    body: "Claude Code calls Bugle's local MCP server to grab your open windows, recent moments, and transcripts automatically.",
  },
  {
    id: "sent",
    target: "rail-queue",
    side: "left",
    accent: "amber",
    title: "Parallel agents surface when blocked",
    body: "Keep moving while agents run — waiting threads light up on your rail the moment they need you.",
  },
  {
    id: "attention",
    target: "attention-strip",
    side: "left",
    accent: "amber",
    title: "Triage hands-free with Attention Queue",
    body: "Jump right to the blocked tab, reply by voice, and let Auto-next hop to the next waiting thread.",
  },
  {
    id: "explain-pill",
    target: "explain-pill",
    side: "bottom",
    accent: "indigo",
    title: "Highlight code → floating ✨ Explain pill",
    body: "Select text in any editor or browser and a lightweight Explain pill appears right beside your cursor — click it or press Next.",
  },
  {
    id: "explain-popover",
    target: "explain-popover",
    side: "left",
    accent: "indigo",
    title: "Instant local explanation & follow-ups",
    body: "Get a fast on-device breakdown right over your code with one-tap follow-up chips — no tab switching or copy-paste.",
  },
  {
    id: "call",
    target: "hud-call",
    side: "left",
    accent: "purple",
    title: "Live call copilot in Ghost mode",
    body: "Diarized speakers and private AI prompts — invisible to screen share with zero meeting bots.",
  },
];

export const DICTATION_WORDS = [
  "Run",
  "the",
  "parser",
  "tests",
  "and",
  "fix",
  "the",
  "empty",
  "input",
  "edge",
  "case",
];

export const AGENT_RUN_LINES = [
  "$ pnpm test src/parser.test.ts",
  "Patched src/parser.ts — guard empty trim() before tokenization",
  "✓ 24/24 tests passing (0.31s)",
];

export interface DemoMcpCall {
  tool: string;
  args: string;
  result: string;
}

export const MCP_TOOL_CALLS: DemoMcpCall[] = [
  {
    tool: "bugle.get_current_context",
    args: "",
    result: "VS Code (parser.ts:42) · Chrome (ENG-335 spec)",
  },
  {
    tool: "bugle.search_memory",
    args: '"empty input edge case"',
    result: "2 hits · Arch Sync transcript + 4m ago screenshot",
  },
];

export const MCP_CONTEXT_PILLS = [
  "Active windows",
  "Recent moments",
  "Transcripts",
];

export interface DemoAttentionItem {
  id: string;
  priority: "blocked" | "urgent" | "ready";
  source: string;
  age: string;
  title: string;
  repo: string;
  terminalLines: { kind: "info" | "warn" | "err" | "ok"; text: string }[];
  actionLabel: string;
  resolvedLine: string;
}

export const ATTENTION_QUEUE: DemoAttentionItem[] = [
  {
    id: "wt-api",
    priority: "blocked",
    source: "Orca",
    age: "18s",
    title: "Approve migration dry-run?",
    repo: "acme-web",
    terminalLines: [
      { kind: "info", text: "Updated token rotation query in src/db/tokens.ts" },
      { kind: "warn", text: "Allow `psql --dry-run -f 014_tokens.sql`?" },
    ],
    actionLabel: "Approve dry-run",
    resolvedLine: "✓ Dry-run passed (0 locks, 14ms)",
  },
  {
    id: "wt-cli",
    priority: "ready",
    source: "Orca",
    age: "2m",
    title: "Draft PR ready for ENG-335",
    repo: "acme-cli",
    terminalLines: [
      { kind: "ok", text: "✓ 42/42 tests passing (+118 / -27)" },
      { kind: "info", text: "Draft PR description ready for review." },
    ],
    actionLabel: "Mark reviewed",
    resolvedLine: "✓ Marked reviewed",
  },
];

export const EXPLAIN_CODE_LINES = [
  "export async function ensureFreshToken(s: Session) {",
  "  if (Date.now() < s.expiresAt - 15_000) {",
  "    return s.accessToken;",
  "  }",
  "  const res = await fetch('/api/auth/refresh', {",
  "    method: 'POST', credentials: 'include',",
  "  });",
  "  const { token, ttlSec } = await res.json();",
  "  s.accessToken = token;",
  "  s.expiresAt = Date.now() + ttlSec * 1000;",
  "  return s.accessToken;",
  "}",
];

export const EXPLAIN_ANSWER =
  "Refreshes the access token in place with two subtle risks:\n• **Race condition:** concurrent calls both hit `/refresh`.\n• **No `res.ok` guard:** a 401 still parses JSON and writes `undefined`.";

export const EXPLAIN_FOLLOWUPS = [
  {
    q: "How to deduplicate?",
    a: "Cache an in-flight `refreshPromise` on `s` and clear it in `finally` so concurrent callers share one request.",
  },
  {
    q: "Why subtract 15_000ms?",
    a: "A 15-second skew buffer refreshes early so an in-flight request never arrives right after expiry.",
  },
];

export const CALL_TURNS = [
  {
    id: "c1",
    speaker: "Alice",
    self: false,
    time: "10:14",
    text: "Cold starts hit 4s in staging from unprimed tenant cache.",
  },
  {
    id: "c2",
    speaker: "Sam",
    self: false,
    time: "10:14",
    text: "Preloading the top 50 tenants at boot drops p95 under 180ms.",
  },
  {
    id: "c3",
    speaker: "You",
    self: true,
    time: "10:15",
    text: "Let's gate it behind a flag so ENG-335 can roll out safely.",
  },
];

export const CALL_AI_CARDS = {
  ask: {
    title: "What to Ask",
    body: "• If top-50 preload times out at startup, do we fail open?\n• Is the 50-tenant cap bounded by memory size too?",
  },
  recap: {
    title: "Summary",
    body: "• **Cause:** 4s staging cold starts from cold tenant cache.\n• **Plan:** Flagged top-50 preload (p95 < 180ms) for `ENG-335`.",
  },
};
