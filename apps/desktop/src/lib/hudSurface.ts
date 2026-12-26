import type {
  AnchorPillPayload,
  HudScenario,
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
