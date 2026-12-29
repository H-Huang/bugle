import type {
  ActiveWindowInfo,
  AnchorPillPayload,
  HudCard,
  HudCardContextMetadata,
  HudScenario,
  HudWindowSizePreset,
  VoiceAppRoutingConfig,
} from "../types";

export type HudContextScope = "workspace" | "reading";

export interface HudScopeInputs {
  scenario?: HudScenario | null;
  dictateArmed: boolean;
  callActive: boolean;
  focusedAppName?: string | null;
  redacted?: boolean;
  voiceAppRouting?: VoiceAppRoutingConfig | null;
}

const READING_APP_KEYWORDS = [
  "google chrome",
  "chrome",
  "safari",
  "arc",
  "firefox",
  "brave",
  "microsoft edge",
  "edge",
  "vivaldi",
  "opera",
  "zen",
  "orion",
  "comet",
  "dia",
  "atlas",
  "preview",
  "books",
  "kindle",
  "skim",
  "pdf expert",
  "reeder",
  "netnewswire",
  "readwise",
] as const;

function appMatchesList(appName: string, list?: string[] | null): boolean {
  if (!list || list.length === 0) return false;
  const lower = appName.trim().toLowerCase();
  if (!lower) return false;
  return list.some((entry) => {
    const e = entry.trim().toLowerCase();
    return e.length > 0 && (lower === e || lower.includes(e));
  });
}

export function isReadingAppName(appName?: string | null): boolean {
  const lower = (appName ?? "").trim().toLowerCase();
  if (!lower) return false;
  return READING_APP_KEYWORDS.some((kw) => lower === kw || lower.includes(kw));
}

/**
 * Classifies the active desktop context into one of two HUD surface scopes:
 * - `"workspace"`: coding, agent, dictation, call/meeting, or privacy-redacted
 *   contexts where the Full HUD is the primary surface.
 * - `"reading"`: browsing/reading contexts (e.g. Chrome, Safari, Preview) where
 *   the HUD morphs into a compact pill with inline ambient page suggestions.
 */
export function resolveHudContextScope(
  inputs: HudScopeInputs
): HudContextScope {
  if (inputs.callActive) return "workspace";
  if (inputs.scenario && inputs.scenario !== "general") return "workspace";
  const appName = inputs.focusedAppName?.trim() || "";
  if (!appName) return "workspace";
  if (inputs.redacted) return "workspace";

  const routing = inputs.voiceAppRouting;
  if (routing) {
    if (appMatchesList(appName, routing.askApps)) return "reading";
    if (appMatchesList(appName, routing.typeApps)) return "workspace";
    if (routing.mode === "allApps") return "workspace";
  }

  // Browsers & document readers stay in `"reading"` even when the cursor briefly
  // focuses an editable element (like Chrome's address bar or a search box).
  if (isReadingAppName(appName)) {
    return "reading";
  }

  if (inputs.dictateArmed) return "workspace";
  return "reading";
}

export interface AutoMorphTransitionInput {
  autoMorphEnabled: boolean;
  prevScope: HudContextScope | null;
  nextScope: HudContextScope;
  manualOverrideScope: HudContextScope | null;
  isCompact: boolean;
  showSettings: boolean;
  isStreaming: boolean;
  ambientStreaming: boolean;
  ambientExpanded: boolean;
}

export interface AutoMorphTransitionResult {
  /** Target compact boolean, or `null` when the HUD should keep its current size. */
  nextCompact: boolean | null;
  /** Whether a scope transition occurred and any prior per-scope manual override should clear. */
  clearManualOverride: boolean;
  /** Whether the transition was deferred due to active UI work (settings/streaming/insight). */
  deferred: boolean;
}

/**
 * Pure state-transition rule for Single Morphing HUD auto-morphing.
 *
 * - Morphs on `workspace <-> reading` transitions AND on initial hydration when
 *   already focused on a `"reading"` app (`prevScope === null`).
 * - Never collapses while the user is editing Settings, streaming a HUD answer,
 *   or actively viewing/streaming an expanded Page Insight card (marks `deferred: true`).
 * - Clears any manual override when leaving the scope where the user toggled it.
 */
export function computeAutoMorphCompact(
  input: AutoMorphTransitionInput
): AutoMorphTransitionResult {
  if (!input.autoMorphEnabled) {
    return { nextCompact: null, clearManualOverride: false, deferred: false };
  }

  const isInitialReading =
    input.prevScope === null && input.nextScope === "reading";
  const scopeChanged =
    input.prevScope !== null && input.prevScope !== input.nextScope;

  if (!isInitialReading && !scopeChanged) {
    return { nextCompact: null, clearManualOverride: false, deferred: false };
  }

  const clearManualOverride = scopeChanged && input.manualOverrideScope !== null;

  if (input.nextScope === "reading") {
    if (
      !clearManualOverride &&
      input.manualOverrideScope === "reading"
    ) {
      return { nextCompact: null, clearManualOverride: false, deferred: false };
    }
    if (
      input.showSettings ||
      input.isStreaming ||
      input.ambientStreaming ||
      input.ambientExpanded
    ) {
      return { nextCompact: null, clearManualOverride, deferred: true };
    }
    return {
      nextCompact: input.isCompact ? null : true,
      clearManualOverride,
      deferred: false,
    };
  }

  // Transitioned into `"workspace"` (e.g., Orca, Cursor, Terminal, Zoom/Meet).
  return {
    nextCompact: input.isCompact ? false : null,
    clearManualOverride,
    deferred: false,
  };
}

/**
 * Returns deduplicated, non-empty suggested follow-up chip questions excluding the currently active question.
 */
export function getFollowupQuestions(
  payload: Pick<
    AnchorPillPayload,
    "primaryQuestion" | "secondaryQuestions" | "activeQuestion"
  >
): string[] {
  const activeLower = payload.activeQuestion.trim().toLowerCase();
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of [payload.primaryQuestion, ...payload.secondaryQuestions]) {
    const q = raw.trim();
    if (!q) continue;
    const lower = q.toLowerCase();
    if (lower === activeLower || seen.has(lower)) continue;
    seen.add(lower);
    out.push(q);
  }
  return out;
}

export interface HudWindowSizeOption {
  id: HudWindowSizePreset;
  label: string;
  hint: string;
  width: number;
  height: number;
}

export const HUD_WINDOW_SIZE_PRESETS: readonly HudWindowSizeOption[] = [
  {
    id: "compact",
    label: "Compact",
    hint: "Slim floating overlay",
    width: 488,
    height: 620,
  },
  {
    id: "standard",
    label: "Standard",
    hint: "Balanced log & transcript",
    width: 560,
    height: 720,
  },
  {
    id: "large",
    label: "Large",
    hint: "Roomy transcript & replies",
    width: 660,
    height: 820,
  },
  {
    id: "extraLarge",
    label: "Extra Large",
    hint: "Spacious monitor view",
    width: 760,
    height: 860,
  },
] as const;

export function getHudWindowSizeDimensions(
  preset?: HudWindowSizePreset | null
): { width: number; height: number } {
  const found = HUD_WINDOW_SIZE_PRESETS.find((p) => p.id === preset);
  const resolved = found ?? HUD_WINDOW_SIZE_PRESETS[1];
  return { width: resolved.width, height: resolved.height };
}

export interface CompactHudLayoutInput {
  showDictationStrip: boolean;
  dictationHasQuickActions: boolean;
  dictationHasAlert?: boolean;
  showAmbientStrip: boolean;
  showVoiceFlagStrip: boolean;
  voiceFlagTranscribing: boolean;
  showSubmitFeedbackStrip?: boolean;
  submitFeedbackExpanded?: boolean;
  showAutoNextToast?: boolean;
  showBannerStrip: boolean;
  showClickThroughStrip?: boolean;
  showAttentionBadge?: boolean;
  pinnedSessionActive: boolean;
}

export interface CompactHudMetrics {
  hasBody: boolean;
  width: number;
  height: number;
}

/**
 * Computes exact window dimensions for the collapsed HUD pill so the window
 * hugs its rendered header and active compact strip(s) without empty bottom
 * gaps or clipped controls.
 *
 * Chrome budget: outer `p-1` (8px) + card `border` (2px) = 10px vertical.
 * Header: 34px when standalone (`h-[34px]`), 32px (`h-8`) when stacked with body strips.
 */
export function computeCompactHudMetrics(
  input: CompactHudLayoutInput
): CompactHudMetrics {
  const showAutoNextToast = Boolean(input.showAutoNextToast);
  const showClickThroughStrip = Boolean(input.showClickThroughStrip);
  const hasBody = Boolean(
    input.showDictationStrip ||
      input.showAmbientStrip ||
      input.showVoiceFlagStrip ||
      input.showSubmitFeedbackStrip ||
      showAutoNextToast ||
      input.showBannerStrip ||
      showClickThroughStrip
  );
  const headerHeight = hasBody ? 32 : 34;
  const bodyHeight =
    (input.showDictationStrip ? 52 : 0) +
    (input.showAmbientStrip ? 34 : 0) +
    (input.showVoiceFlagStrip ? (input.voiceFlagTranscribing ? 34 : 36) : 0) +
    (input.showSubmitFeedbackStrip ? 30 : 0) +
    (showAutoNextToast ? 28 : 0) +
    (input.showBannerStrip ? 28 : 0) +
    (showClickThroughStrip ? 24 : 0);

  let width =
    (input.pinnedSessionActive ? 288 : 248) +
    (input.showAttentionBadge ? 84 : 0);
  if (showClickThroughStrip) {
    width = Math.max(width, 280);
  }
  if (input.showBannerStrip) {
    width = Math.max(width, 300);
  }
  if (input.showAmbientStrip) {
    width = Math.max(width, 340);
  }
  if (input.showSubmitFeedbackStrip) {
    width = Math.max(width, input.submitFeedbackExpanded ? 430 : 360);
  }
  if (showAutoNextToast) {
    width = Math.max(width, 380);
  }
  if (input.showVoiceFlagStrip) {
    width = Math.max(width, input.voiceFlagTranscribing ? 340 : 380);
  }
  if (input.showDictationStrip) {
    const dictationMinWidth = input.dictationHasQuickActions
      ? input.dictationHasAlert
        ? 460
        : 400
      : input.dictationHasAlert
        ? 410
        : 360;
    width = Math.max(width, dictationMinWidth);
  }

  return {
    hasBody,
    width,
    height: 10 + headerHeight + bodyHeight,
  };
}

/**
 * Strips leading decorative status glyphs (e.g. Orca's `"● Orca"`, Slack's
 * `"• Slack"`, or unread counts like `"(3) Messages"`) and collapses whitespace
 * so we can detect when a window title or context label merely repeats the app name.
 */
const LEADING_TITLE_DECORATION_RE =
  /^(?:[\s●•◉○◌◎◐◑◒◓◆◇■□▪▫▸▹►▻★☆✦✧🔴🟠🟡🟢🔵🟣⚫⚪🔔]+|\(\d+\+?\)\s*)+/gu;

export function stripLeadingTitleDecoration(value?: string | null): string {
  return (value ?? "")
    .replace(LEADING_TITLE_DECORATION_RE, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function isRedundantAppSubContext(
  appName?: string | null,
  candidate?: string | null
): boolean {
  const cleanCandidate = stripLeadingTitleDecoration(candidate).toLowerCase();
  if (!cleanCandidate) return true;
  const cleanApp = stripLeadingTitleDecoration(appName).toLowerCase();
  if (!cleanApp) return false;
  return cleanCandidate === cleanApp;
}

/**
 * Picks the most informative distinct sub-context label (preferring structured
 * `contextLabel` over raw `windowTitle`), returning `""` when it only repeats
 * `appName` (e.g. `appName: "Orca"` with `windowTitle: "● Orca"`).
 */
export function resolveDistinctSubContext(
  appName?: string | null,
  contextLabel?: string | null,
  windowTitle?: string | null
): { label: string; isStructured: boolean } {
  const cleanCtx = stripLeadingTitleDecoration(contextLabel);
  if (cleanCtx && !isRedundantAppSubContext(appName, cleanCtx)) {
    return { label: cleanCtx, isStructured: true };
  }
  const cleanWin = stripLeadingTitleDecoration(windowTitle);
  if (cleanWin && !isRedundantAppSubContext(appName, cleanWin)) {
    return { label: cleanWin, isStructured: false };
  }
  return { label: "", isStructured: false };
}

const SHORT_APP_DISPLAY_NAMES: Record<string, string> = {
  "google chrome": "Chrome",
  "visual studio code": "VS Code",
  "microsoft edge": "Edge",
  "microsoft teams": "Teams",
};

function shortenAppDisplayName(appName?: string | null): string {
  const trimmed = (appName ?? "").trim();
  if (!trimmed) return "";
  return SHORT_APP_DISPLAY_NAMES[trimmed.toLowerCase()] ?? trimmed;
}

function compactWorktreeBase(raw: string): string {
  const slashIdx = raw.indexOf("/");
  if (slashIdx < 0) return raw.trim();
  const repo = raw.slice(0, slashIdx).trim();
  const branch = raw.slice(slashIdx + 1).trim();
  if (!repo) return branch;
  if (!branch) return repo;
  const branchLow = branch.toLowerCase();
  if (branchLow === "main" || branchLow === "master") {
    return repo;
  }
  return `${repo}/${branch}`;
}

export interface FormattedContextChip {
  /** Primary scannable label (e.g. agent tab title, channel, or page title). */
  primary: string;
  /** Optional subtle muted suffix (e.g. repo or short app name). */
  secondary?: string;
  /** Complete un-abbreviated label for tooltips and exact metadata comparisons. */
  full: string;
}

/**
 * Formats an app + granular `contextLabel` into a concise, scannable descriptor
 * chip. Strips repetitive boilerplate (e.g. `Orca · … / main · `) so the
 * distinctive tab/agent title leads cleanly while keeping repo/branch or app
 * as a subtle muted secondary tag and preserving the full path for tooltips.
 */
export function formatContextChipParts(
  appName?: string | null,
  contextLabel?: string | null,
  options?: { includeApp?: boolean }
): FormattedContextChip {
  const includeApp = options?.includeApp ?? true;
  const cleanApp = (appName ?? "").trim();
  const shortApp = shortenAppDisplayName(cleanApp);
  const cleanCtx = stripLeadingTitleDecoration(contextLabel);
  const full = cleanCtx
    ? cleanApp
      ? `${cleanApp} · ${cleanCtx}`
      : cleanCtx
    : cleanApp;

  if (!cleanCtx) {
    return {
      primary: includeApp ? shortApp : "",
      full,
    };
  }

  if (cleanApp.toLowerCase() === "orca") {
    const segments = cleanCtx
      .split(/\s*·\s*/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (segments.length >= 2) {
      const workspace = compactWorktreeBase(segments[0]);
      const tabTitle = segments.slice(1).join(" · ");
      return {
        primary: tabTitle,
        secondary: workspace && workspace !== tabTitle ? workspace : undefined,
        full,
      };
    }
    const workspace = compactWorktreeBase(cleanCtx);
    return {
      primary: workspace,
      secondary: includeApp && shortApp ? shortApp : undefined,
      full,
    };
  }

  return {
    primary: cleanCtx,
    secondary:
      includeApp &&
      shortApp &&
      shortApp.toLowerCase() !== cleanCtx.toLowerCase()
        ? shortApp
        : undefined,
    full,
  };
}

/**
 * Merges a newly received `ActiveWindowInfo` into the previously known focused
 * window without letting an un-enriched snapshot (e.g. a periodic `contextChanged`
 * capture) wipe out an already-resolved granular `contextLabel` / `contextKey`
 * for the exact same window.
 */
export function mergeFocusedWindowUpdate(
  prev: ActiveWindowInfo | null,
  next: ActiveWindowInfo
): ActiveWindowInfo {
  if (!prev) return next;
  const nextHasGranular = Boolean(
    next.contextKey?.trim() || next.contextLabel?.trim()
  );
  const prevHasGranular = Boolean(
    prev.contextKey?.trim() || prev.contextLabel?.trim()
  );
  if (nextHasGranular || !prevHasGranular) {
    return next;
  }
  const samePid =
    prev.pid == null || next.pid == null || prev.pid === next.pid;
  const sameApp =
    prev.appName.trim().toLowerCase() === next.appName.trim().toLowerCase();
  const sameTitle =
    (prev.windowTitle ?? "").trim() === (next.windowTitle ?? "").trim();
  const sameUrl = (prev.url ?? "").trim() === (next.url ?? "").trim();
  if (!samePid || !sameApp || !sameTitle || !sameUrl) {
    return next;
  }
  return {
    ...next,
    contextLabel: prev.contextLabel ?? next.contextLabel,
    contextKey: prev.contextKey ?? next.contextKey,
    focusedElementEditable:
      next.focusedElementEditable ?? prev.focusedElementEditable,
    focusedElementLabel: next.focusedElementLabel ?? prev.focusedElementLabel,
    activeChildProcess: next.activeChildProcess ?? prev.activeChildProcess,
  };
}

/**
 * Strict match check between a card's context metadata and the currently
 * focused window. When either side carries a granular `contextKey` or
 * `contextLabel`, both sides must match at that granular level — never falling
 * back to bare app-name equality (which would falsely conflate distinct tabs,
 * channels, or Orca agent panes).
 */
export function cardMatchesFocusedContext(
  cardMeta: HudCardContextMetadata | null | undefined,
  focusedWindow: ActiveWindowInfo | null | undefined,
  focusedWindowRedacted: boolean
): boolean {
  const focusedAppName = focusedWindow?.appName?.trim() || "";
  if (!focusedAppName || focusedWindowRedacted) {
    return false;
  }
  const focusedKey = focusedWindow?.contextKey?.trim() || "";
  const focusedLabel = focusedWindow?.contextLabel?.trim() || "";
  const cardKey = cardMeta?.contextKey?.trim() || "";
  const cardLabel = cardMeta?.contextLabel?.trim() || "";
  const cardApp = cardMeta?.appName?.trim() || "";

  if (focusedKey || cardKey) {
    return Boolean(focusedKey && cardKey && cardKey === focusedKey);
  }
  if (focusedLabel || cardLabel) {
    return Boolean(
      focusedLabel &&
        cardLabel &&
        cardLabel.toLowerCase() === focusedLabel.toLowerCase() &&
        (!cardApp || cardApp.toLowerCase() === focusedAppName.toLowerCase())
    );
  }
  return Boolean(
    cardApp && cardApp.toLowerCase() === focusedAppName.toLowerCase()
  );
}

export function isDictationCard(
  card: Pick<HudCard, "source" | "metadata">
): boolean {
  return (
    card.source === "live-dictation" ||
    card.metadata?.targetMode === "focusedAppPaste"
  );
}

/**
 * Decides whether a card's Row 2 context pill should be omitted to avoid
 * duplicating the HUD header. Dictation cards always keep their target context
 * visible so the user can always verify which app/tab/agent pane a prompt was
 * submitted to without the badge disappearing when that context is focused.
 */
export function shouldHideCardContextBadge(
  card: Pick<HudCard, "source" | "metadata">,
  opts: {
    transcriptOpen: boolean;
    feedContextFilter: "all" | "current";
    focusedWindow: ActiveWindowInfo | null | undefined;
    focusedWindowRedacted: boolean;
  }
): boolean {
  if (isDictationCard(card)) {
    return false;
  }
  if (!opts.transcriptOpen && opts.feedContextFilter === "current") {
    return true;
  }
  return cardMatchesFocusedContext(
    card.metadata,
    opts.focusedWindow,
    opts.focusedWindowRedacted
  );
}

