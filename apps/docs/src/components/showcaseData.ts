export type ShowcaseScenarioId =
  | "dictation"
  | "attention"
  | "explain"
  | "meeting";

export interface ShowcaseScenarioMeta {
  id: ShowcaseScenarioId;
  badge: string;
  label: string;
  shortDesc: string;
  docHref: string;
  docLabel: string;
}

export const SHOWCASE_SCENARIOS: ShowcaseScenarioMeta[] = [
  {
    id: "dictation",
    badge: "01",
    label: "Voice Type + Smart Auto-Submit",
    shortDesc:
      "Stream words directly into any app with Smart Turn countdown & Switch-to-Submit.",
    docHref: "/bugle/guide/guides/auto-submit-and-keywords/",
    docLabel: "Read Auto-Submit Guide →",
  },
  {
    id: "attention",
    badge: "02",
    label: "Attention Queue & Auto-Next",
    shortDesc:
      "Triage parallel coding agents and hop to the next blocked thread hands-free.",
    docHref: "/bugle/guide/surfaces/mcp-and-extensibility/",
    docLabel: "Read Agent Workflows →",
  },
  {
    id: "explain",
    badge: "03",
    label: "Highlight → ✨ Explain",
    shortDesc:
      "Highlight code or text anywhere to spawn an instant local Qwen3.5 explainer.",
    docHref: "/bugle/guide/surfaces/ask-hud-and-anchor-pill/",
    docLabel: "Read Anchor Pill Guide →",
  },
  {
    id: "meeting",
    badge: "04",
    label: "Live Call Copilot (No Bot)",
    shortDesc:
      "Local system-audio diarization, private stealth HUD, and one-click call recaps.",
    docHref: "/bugle/guide/surfaces/record-and-dashcam/",
    docLabel: "Read Record & Diarization →",
  },
];

/* -------------------------------------------------------------------------- */
/* Scenario 1: Voice Type + Smart Auto-Submit                                 */
/* -------------------------------------------------------------------------- */

export const DICTATION_SCRIPT_WORDS = [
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
  "in",
  "parser.ts",
];

export const DICTATION_AGENT_REPLY = [
  "Running `pnpm test src/parser.test.ts`…",
  "✗ parsePayload(\"\") threw TypeError: Cannot read properties of undefined",
  "Patched `src/parser.ts` (line 42): guard empty trim() before tokenization.",
  "✓ 24/24 tests passing in 0.38s",
];

/* -------------------------------------------------------------------------- */
/* Scenario 2: Attention Queue & Auto-Next                                    */
/* -------------------------------------------------------------------------- */

export type DemoAttentionPriority = "blocked" | "urgent" | "ready";

export interface DemoAttentionItem {
  id: string;
  priority: DemoAttentionPriority;
  sourceLabel: string;
  reason: string;
  title: string;
  subtitle: string;
  preview: string;
  appName: string;
  contextPrimary: string;
  contextSecondary: string;
  terminalLines: { kind: "cmd" | "info" | "warn" | "err" | "ok"; text: string }[];
  actionPrompt: string;
  resolvedLine: string;
}

export const ATTENTION_ITEMS: DemoAttentionItem[] = [
  {
    id: "att-1",
    priority: "blocked",
    sourceLabel: "Orca",
    reason: "Needs approval · 18s ago",
    title: "Run schema migration dry-run?",
    subtitle: "acme-api · fix-auth-refresh",
    preview:
      "Agent wants to execute `psql --dry-run -f migrations/014_tokens.sql` against local dev DB.",
    appName: "Orca",
    contextPrimary: "acme-api",
    contextSecondary: "fix-auth-refresh",
    terminalLines: [
      { kind: "info", text: "● Claude Code · acme-api (fix-auth-refresh)" },
      { kind: "info", text: "Updated token rotation query in src/db/tokens.ts." },
      {
        kind: "warn",
        text: "⚠ Permission required: run `psql --dry-run -f migrations/014_tokens.sql`",
      },
    ],
    actionPrompt: "Approve dry-run & continue",
    resolvedLine: "✓ Approved via voice — dry-run passed (0 locks, 14ms).",
  },
  {
    id: "att-2",
    priority: "urgent",
    sourceLabel: "Orca",
    reason: "Test failure · 1m ago",
    title: "2 assertions failed in cache.test.ts",
    subtitle: "acme-web · table-perf",
    preview:
      "Expected TTL eviction to drop stale rows after 300ms, received 2 retained entries.",
    appName: "Orca",
    contextPrimary: "acme-web",
    contextSecondary: "table-perf",
    terminalLines: [
      { kind: "info", text: "● Codex · acme-web (table-perf)" },
      { kind: "cmd", text: "$ pnpm vitest run src/cache.test.ts" },
      {
        kind: "err",
        text: "✗ FAIL src/cache.test.ts — expected 0 retained entries, got 2",
      },
    ],
    actionPrompt: "Tell agent: flush timer on key reset",
    resolvedLine:
      "✓ Voice prompt sent — agent patching LRU reset & re-running vitest…",
  },
  {
    id: "att-3",
    priority: "ready",
    sourceLabel: "Orca",
    reason: "Completed · 2m ago",
    title: "PR summary drafted for ENG-335",
    subtitle: "acme-cli · release-notes",
    preview:
      "All 42 unit tests green. Ready for your quick review before opening draft PR.",
    appName: "Orca",
    contextPrimary: "acme-cli",
    contextSecondary: "release-notes",
    terminalLines: [
      { kind: "info", text: "● Claude Code · acme-cli (release-notes)" },
      { kind: "ok", text: "✓ 42/42 tests passing · 4 files changed (+118 / -27)" },
      { kind: "info", text: "Draft PR description ready for ENG-335." },
    ],
    actionPrompt: "Mark reviewed",
    resolvedLine: "✓ Marked reviewed and cleared from Attention Queue.",
  },
];

/* -------------------------------------------------------------------------- */
/* Scenario 3: Highlight → ✨ Explain                                          */
/* -------------------------------------------------------------------------- */

export interface ExplainSnippet {
  id: string;
  label: string;
  lineStart: number;
  lineEnd: number;
  selectedText: string;
  question: string;
  answer: string;
  followups: {
    question: string;
    answer: string;
  }[];
}

export const EXPLAIN_CODE_LINES = [
  "export async function ensureFreshToken(session: Session) {",
  "  if (Date.now() < session.expiresAt - 15_000) {",
  "    return session.accessToken;",
  "  }",
  "  const res = await fetch('/api/auth/refresh', {",
  "    method: 'POST',",
  "    credentials: 'include',",
  "  });",
  "  const data = await res.json();",
  "  session.accessToken = data.token;",
  "  session.expiresAt = Date.now() + data.ttlSec * 1000;",
  "  return session.accessToken;",
  "}",
];

export const EXPLAIN_SNIPPETS: ExplainSnippet[] = [
  {
    id: "refresh-race",
    label: "Lines 5–11 · Token refresh block",
    lineStart: 5,
    lineEnd: 11,
    selectedText:
      "const res = await fetch('/api/auth/refresh', ...) → session.accessToken = data.token",
    question: "What does this block do, and is anything risky?",
    answer:
      "It refreshes an expiring access token 15 seconds ahead of expiry and mutates `session` in place.\n\n**Two subtle issues:**\n• **Concurrent storm:** If two API calls hit expiry together, both fire `/api/auth/refresh` at once — rotating servers may invalidate the first token.\n• **Missing `res.ok` check:** A `401` or `502` response still runs `res.json()`, writing `undefined` into `session.accessToken`.",
    followups: [
      {
        question: "How do I deduplicate concurrent refreshes?",
        answer:
          "Store an in-flight `refreshPromise: Promise<string> | null` on `session`. If already set, `return session.refreshPromise`; clear it inside a `finally` block so subsequent expiries refresh cleanly.",
      },
      {
        question: "Why subtract 15_000 ms?",
        answer:
          "That's a **15-second skew buffer** — it refreshes slightly before the server's hard expiry so an in-flight HTTP request doesn't arrive 200ms late with a rejected JWT.",
      },
    ],
  },
  {
    id: "expiry-guard",
    label: "Lines 2–4 · Early return guard",
    lineStart: 2,
    lineEnd: 4,
    selectedText:
      "if (Date.now() < session.expiresAt - 15_000) return session.accessToken;",
    question: "Explain this early-return expiry check",
    answer:
      "Fast path that avoids network calls whenever the cached JWT still has more than **15 seconds** of lifetime left.\n\nNote that it compares against client `Date.now()`, so if a laptop wakes from sleep with drifted clock skew, the first request may still see a `401` unless you handle retry-on-401.",
    followups: [
      {
        question: "Should we use server time instead?",
        answer:
          "Compute `expiresAt` from `Date.now() + data.ttlSec * 1000` (relative TTL) rather than an absolute server timestamp — which this snippet already does on line 11, protecting against clock offset.",
      },
    ],
  },
];

/* -------------------------------------------------------------------------- */
/* Scenario 4: Live Call Copilot (No Bot)                                     */
/* -------------------------------------------------------------------------- */

export interface DemoTranscriptTurn {
  id: string;
  speaker: "Alice Chen" | "Sam Taylor" | "You";
  role: "remote" | "self";
  time: string;
  text: string;
}

export const MEETING_TURNS: DemoTranscriptTurn[] = [
  {
    id: "t-1",
    speaker: "Alice Chen",
    role: "remote",
    time: "10:14:08",
    text: "Our main latency spike was on cold starts — cache warmup took almost 4 seconds in staging.",
  },
  {
    id: "t-2",
    speaker: "Sam Taylor",
    role: "remote",
    time: "10:14:21",
    text: "If we preload the top 50 tenant configs at boot, we cut p95 down below 180ms without extra memory.",
  },
  {
    id: "t-3",
    speaker: "You",
    role: "self",
    time: "10:14:35",
    text: "Sounds good — can we gate the preload behind a flag so ENG-335 can roll out incrementally?",
  },
  {
    id: "t-4",
    speaker: "Alice Chen",
    role: "remote",
    time: "10:14:49",
    text: "Yes, I'll own the feature flag and canary dashboard before Thursday's release cut.",
  },
];

export const MEETING_AI_CARDS: Record<
  "ask" | "recap",
  { title: string; body: string }
> = {
  ask: {
    title: "What to Ask",
    body: "• **Fallback path:** What happens if the top-50 preload fails or times out during pod startup — fail open or block readiness?\n• **Memory ceiling:** Is the 50-tenant cap bounded by payload size as well as count?",
  },
  recap: {
    title: "Summary",
    body: "• **Root cause:** 4s staging cold-start latency traced to unprimed tenant cache.\n• **Decision:** Preload top 50 tenant configs at boot (target p95 < 180ms), gated behind a rollout flag for `ENG-335`.\n• **Owner:** Alice Chen owns flag + canary dashboard before Thursday.",
  },
};
