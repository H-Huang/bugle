import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "./ipc";
import {
  computeAutoMorphCompact,
  resolveHudContextScope,
  type HudContextScope,
} from "./hudSurface";
import type {
  ActiveWindowInfo,
  AnchorPillPayload,
  AppSettings,
  HudScenario,
} from "../types";

export type AmbientAskLens = "explain" | "inContext" | "custom" | "ambient";

export interface UseAmbientMorphingHudOptions {
  settings: AppSettings | null;
  focusedWindow: ActiveWindowInfo | null;
  focusedAppName: string;
  focusedWindowRedacted: boolean;
  scenario: HudScenario | null;
  dictateArmed: boolean;
  callActive: boolean;
  compact: boolean;
  compactRef: React.MutableRefObject<boolean>;
  setCompact: React.Dispatch<React.SetStateAction<boolean>>;
  showSettings: boolean;
  setShowSettings: React.Dispatch<React.SetStateAction<boolean>>;
  isStreaming: boolean;
  showCompactDictationStrip: boolean;
  notify: (msg: string) => void;
}

export interface UseAmbientMorphingHudResult {
  hudScope: HudContextScope;
  ambientSuggestion: AnchorPillPayload | null;
  showCompactAmbientStrip: boolean;
  showExpandedAmbientInsight: boolean;
  showExpandedAmbientBanner: boolean;
  markManualCompactOverride: () => void;
  handleOpenAmbientSuggestion: () => Promise<void>;
  handleAskAmbientInsight: (
    question: string,
    lens?: AmbientAskLens
  ) => Promise<void>;
  handleCollapseAmbientInsight: () => Promise<void>;
  handleDismissAmbientInsight: () => void;
  handleSendAmbientToHud: (question: string) => Promise<void>;
}

/**
 * Owns the Single Morphing HUD lifecycle and inline Ambient Page Insight state:
 * - Classifies desktop context into `"workspace"` (Full HUD) vs `"reading"` (Compact Pill).
 * - Auto-morphs the Main HUD on scope transitions while respecting manual overrides,
 *   onboarding, Settings, and active streaming.
 * - Subscribes to `anchor-pill-state` / `anchor-pill-delta` IPC events for ambient suggestions.
 */
export function useAmbientMorphingHud({
  settings,
  focusedWindow,
  focusedAppName,
  focusedWindowRedacted,
  scenario,
  dictateArmed,
  callActive,
  compact,
  compactRef,
  setCompact,
  showSettings,
  setShowSettings,
  isStreaming,
  showCompactDictationStrip,
  notify,
}: UseAmbientMorphingHudOptions): UseAmbientMorphingHudResult {
  const [ambientSuggestion, setAmbientSuggestion] =
    useState<AnchorPillPayload | null>(null);
  const lastAutoScopeRef = useRef<HudContextScope | null>(null);
  const manualCompactScopeRef = useRef<HudContextScope | null>(null);
  const hudScopeRef = useRef<HudContextScope>("workspace");

  const hudScope = useMemo<HudContextScope>(
    () =>
      resolveHudContextScope({
        scenario,
        dictateArmed,
        callActive,
        focusedAppName,
        redacted: focusedWindowRedacted,
        voiceAppRouting: settings?.voiceAppRouting ?? null,
      }),
    [
      scenario,
      dictateArmed,
      callActive,
      focusedAppName,
      focusedWindowRedacted,
      settings?.voiceAppRouting,
    ]
  );
  hudScopeRef.current = hudScope;

  const autoMorphEnabled = Boolean(
    settings?.anchorPill?.enabled && settings?.anchorPill?.ambientPill
  );

  const markManualCompactOverride = useCallback(() => {
    manualCompactScopeRef.current = hudScopeRef.current;
  }, []);

  // Subscribe to backend ambient suggestion state & streaming deltas.
  useEffect(() => {
    let active = true;
    let unlistenState: (() => void) | null = null;
    let unlistenDelta: (() => void) | null = null;

    api
      .getAnchorPillState?.()
      ?.then((st) => {
        if (!active) return;
        setAmbientSuggestion(st && st.mode === "ambient" ? st : null);
      })
      .catch(() => {});

    api
      .onAnchorPillState?.((next) => {
        if (!active) return;
        if (next.mode === "ambient") {
          setAmbientSuggestion(next);
        } else if (next.mode === "hidden") {
          setAmbientSuggestion(null);
        }
      })
      ?.then((fn) => {
        if (!active) {
          fn();
        } else {
          unlistenState = fn;
        }
      })
      .catch(() => {});

    let pendingDeltaId: string | null = null;
    let pendingDeltaBuf = "";
    let deltaRafId: number | null = null;

    const flushPendingDelta = () => {
      deltaRafId = null;
      if (!active || !pendingDeltaId || !pendingDeltaBuf) return;
      const targetId = pendingDeltaId;
      const chunk = pendingDeltaBuf;
      pendingDeltaBuf = "";
      setAmbientSuggestion((prev) => {
        if (!prev || prev.mode !== "ambient" || prev.id !== targetId) {
          return prev;
        }
        return {
          ...prev,
          streaming: true,
          answerMarkdown: prev.answerMarkdown + chunk,
        };
      });
    };

    api
      .onAnchorPillDelta?.(({ id, delta }) => {
        if (!active || !delta) return;
        if (pendingDeltaId !== null && pendingDeltaId !== id && pendingDeltaBuf) {
          flushPendingDelta();
        }
        pendingDeltaId = id;
        pendingDeltaBuf += delta;
        if (deltaRafId === null) {
          deltaRafId = window.requestAnimationFrame(flushPendingDelta);
        }
      })
      ?.then((fn) => {
        if (!active) {
          fn();
        } else {
          unlistenDelta = fn;
        }
      })
      .catch(() => {});

    return () => {
      active = false;
      if (deltaRafId !== null) {
        window.cancelAnimationFrame(deltaRafId);
        deltaRafId = null;
      }
      pendingDeltaId = null;
      pendingDeltaBuf = "";
      unlistenState?.();
      unlistenDelta?.();
    };
  }, []);

  // Auto-morph between Full HUD (workspace) and Compact Pill (reading).
  useEffect(() => {
    if (!settings || !focusedWindow) return;
    if (settings.onboardingCompleted === false) return;

    const decision = computeAutoMorphCompact({
      autoMorphEnabled,
      prevScope: lastAutoScopeRef.current,
      nextScope: hudScope,
      manualOverrideScope: manualCompactScopeRef.current,
      isCompact: compactRef.current,
      showSettings,
      isStreaming,
      ambientStreaming: Boolean(
        ambientSuggestion?.mode === "ambient" && ambientSuggestion.streaming
      ),
      ambientExpanded: Boolean(
        ambientSuggestion?.mode === "ambient" && ambientSuggestion.expanded
      ),
    });

    if (!decision.deferred) {
      lastAutoScopeRef.current = hudScope;
    }
    if (decision.clearManualOverride) {
      manualCompactScopeRef.current = null;
    }
    if (decision.nextCompact !== null) {
      setCompact(decision.nextCompact);
      if (!decision.nextCompact) {
        void api.setCompactMode(false);
      }
    }
  }, [
    settings,
    focusedWindow,
    hudScope,
    autoMorphEnabled,
    showSettings,
    isStreaming,
    compactRef,
    setCompact,
    ambientSuggestion?.mode,
    ambientSuggestion?.streaming,
    ambientSuggestion?.expanded,
  ]);

  const isAmbientActive =
    !focusedWindowRedacted && ambientSuggestion?.mode === "ambient";
  const hasPrimaryQuestion = Boolean(
    ambientSuggestion?.primaryQuestion.trim().length
  );

  const showCompactAmbientStrip = Boolean(
    compact &&
      hudScope === "reading" &&
      !showCompactDictationStrip &&
      isAmbientActive &&
      hasPrimaryQuestion
  );

  const showExpandedAmbientInsight = Boolean(
    !compact && !showSettings && isAmbientActive && ambientSuggestion?.expanded
  );

  const showExpandedAmbientBanner = Boolean(
    !compact &&
      !showSettings &&
      hudScope === "reading" &&
      isAmbientActive &&
      !ambientSuggestion?.expanded &&
      hasPrimaryQuestion
  );

  const handleOpenAmbientSuggestion = useCallback(async () => {
    if (!ambientSuggestion || ambientSuggestion.mode !== "ambient") return;
    const question =
      ambientSuggestion.primaryQuestion.trim() || "Summarize this page";
    manualCompactScopeRef.current = hudScopeRef.current;
    if (compactRef.current) {
      setCompact(false);
      await api.setCompactMode(false);
    }
    setAmbientSuggestion((prev) =>
      prev && prev.mode === "ambient"
        ? { ...prev, expanded: true, activeQuestion: question }
        : prev
    );
    try {
      const updated = await api.anchorPillAsk({ question, lens: "ambient" });
      if (updated && updated.mode === "ambient") {
        setAmbientSuggestion(updated);
      }
    } catch (err) {
      notify(`Page insight failed: ${String(err)}`);
    }
  }, [ambientSuggestion, compactRef, notify, setCompact]);

  const handleAskAmbientInsight = useCallback(
    async (question: string, lens: AmbientAskLens = "custom") => {
      const trimmed = question.trim();
      if (!trimmed) return;
      setAmbientSuggestion((prev) =>
        prev && prev.mode === "ambient"
          ? {
              ...prev,
              expanded: true,
              activeQuestion: trimmed,
              streaming: true,
              error: null,
            }
          : prev
      );
      try {
        const updated = await api.anchorPillAsk({ question: trimmed, lens });
        if (updated && updated.mode === "ambient") {
          setAmbientSuggestion(updated);
        }
      } catch (err) {
        notify(`Page insight failed: ${String(err)}`);
      }
    },
    [notify]
  );

  const handleCollapseAmbientInsight = useCallback(async () => {
    setAmbientSuggestion((prev) =>
      prev && prev.mode === "ambient" ? { ...prev, expanded: false } : prev
    );
    void api.anchorPillSetExpanded(false, false).catch(() => {});
    if (hudScopeRef.current === "reading") {
      manualCompactScopeRef.current = hudScopeRef.current;
      setShowSettings(false);
      setCompact(true);
    }
  }, [setCompact, setShowSettings]);

  const handleDismissAmbientInsight = useCallback(() => {
    setAmbientSuggestion(null);
    void api.anchorPillDismiss().catch(() => {});
  }, []);

  const handleSendAmbientToHud = useCallback(
    async (question: string) => {
      const trimmed = question.trim();
      if (!trimmed) return;
      setAmbientSuggestion(null);
      try {
        await api.anchorPillSendToHud(trimmed);
      } catch (err) {
        notify(`Ask in HUD failed: ${String(err)}`);
      }
    },
    [notify]
  );

  return {
    hudScope,
    ambientSuggestion,
    showCompactAmbientStrip,
    showExpandedAmbientInsight,
    showExpandedAmbientBanner,
    markManualCompactOverride,
    handleOpenAmbientSuggestion,
    handleAskAmbientInsight,
    handleCollapseAmbientInsight,
    handleDismissAmbientInsight,
    handleSendAmbientToHud,
  };
}
