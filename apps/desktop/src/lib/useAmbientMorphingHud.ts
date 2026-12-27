import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "./ipc";
import {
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
 * Owns inline Ambient Page Insight state and context scope classification:
 * - Classifies desktop context into `"workspace"` vs `"reading"` for ambient banners/strips.
 * - Preserves whatever expanded or collapsed state the user chose across app switches
 *   (never auto-collapses on Chrome/browsers or auto-expands on workspace apps).
 * - Subscribes to `anchor-pill-state` / `anchor-pill-delta` IPC events for ambient suggestions.
 */
export function useAmbientMorphingHud({
  settings,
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
  showCompactDictationStrip,
  notify,
}: UseAmbientMorphingHudOptions): UseAmbientMorphingHudResult {
  const [ambientSuggestion, setAmbientSuggestion] =
    useState<AnchorPillPayload | null>(null);
  const expandedFromCompactRef = useRef(false);
  const stateEpochRef = useRef(0);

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

  const markManualCompactOverride = useCallback(() => {
    expandedFromCompactRef.current = false;
  }, []);

  // Subscribe to backend ambient suggestion state & streaming deltas.
  useEffect(() => {
    let active = true;
    let unlistenState: (() => void) | null = null;
    let unlistenDelta: (() => void) | null = null;

    const initEpoch = ++stateEpochRef.current;
    api
      .getAnchorPillState?.()
      ?.then((st) => {
        if (!active || stateEpochRef.current !== initEpoch) return;
        setAmbientSuggestion(st && st.mode === "ambient" ? st : null);
      })
      .catch(() => {});

    let pendingDeltaId: string | null = null;
    let pendingDeltaBuf = "";
    let deltaRafId: number | null = null;

    const clearPendingDelta = () => {
      pendingDeltaId = null;
      pendingDeltaBuf = "";
      if (deltaRafId !== null) {
        window.cancelAnimationFrame(deltaRafId);
        deltaRafId = null;
      }
    };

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
      .onAnchorPillState?.((next) => {
        if (!active) return;
        stateEpochRef.current += 1;
        // Clear any buffered delta tokens before applying an authoritative state snapshot
        // so a late rAF flush cannot duplicate tokens or flip `streaming` back to `true`.
        clearPendingDelta();
        if (next.mode === "ambient") {
          setAmbientSuggestion(next);
        } else {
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

    api
      .onAnchorPillDelta?.(({ id, delta }) => {
        if (!active || !delta) return;
        stateEpochRef.current += 1;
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

  const askReqSeqRef = useRef(0);

  const handleOpenAmbientSuggestion = useCallback(async () => {
    if (!ambientSuggestion || ambientSuggestion.mode !== "ambient") return;
    const question =
      ambientSuggestion.primaryQuestion.trim() || "Summarize this page";
    expandedFromCompactRef.current = compactRef.current;
    if (compactRef.current) {
      setCompact(false);
      await api.setCompactMode(false);
    }
    setAmbientSuggestion((prev) =>
      prev && prev.mode === "ambient"
        ? { ...prev, expanded: true, activeQuestion: question }
        : prev
    );
    const askReq = ++askReqSeqRef.current;
    const reqEpoch = ++stateEpochRef.current;
    try {
      const updated = await api.anchorPillAsk({ question, lens: "ambient" });
      if (stateEpochRef.current === reqEpoch) {
        if (updated && updated.mode === "ambient") {
          setAmbientSuggestion(updated);
        } else {
          setAmbientSuggestion(null);
        }
      } else if (askReqSeqRef.current === askReq && !updated) {
        setAmbientSuggestion((prev) =>
          prev && prev.mode === "ambient" && prev.streaming
            ? { ...prev, streaming: false }
            : prev
        );
      }
    } catch (err) {
      if (askReqSeqRef.current === askReq) {
        setAmbientSuggestion((prev) =>
          prev && prev.mode === "ambient"
            ? { ...prev, streaming: false, error: String(err) }
            : prev
        );
      }
      notify(`Page insight failed: ${String(err)}`);
    }
  }, [ambientSuggestion, compactRef, notify, setCompact]);

  const handleAskAmbientInsight = useCallback(
    async (question: string, lens: AmbientAskLens = "custom") => {
      const trimmed = question.trim();
      if (!trimmed) return;
      const askReq = ++askReqSeqRef.current;
      const reqEpoch = ++stateEpochRef.current;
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
        if (stateEpochRef.current === reqEpoch) {
          if (updated && updated.mode === "ambient") {
            setAmbientSuggestion(updated);
          } else {
            setAmbientSuggestion(null);
          }
        } else if (askReqSeqRef.current === askReq && !updated) {
          setAmbientSuggestion((prev) =>
            prev && prev.mode === "ambient" && prev.streaming
              ? { ...prev, streaming: false }
              : prev
          );
        }
      } catch (err) {
        if (askReqSeqRef.current === askReq) {
          setAmbientSuggestion((prev) =>
            prev && prev.mode === "ambient"
              ? { ...prev, streaming: false, error: String(err) }
              : prev
          );
        }
        notify(`Page insight failed: ${String(err)}`);
      }
    },
    [notify]
  );

  const handleCollapseAmbientInsight = useCallback(async () => {
    askReqSeqRef.current += 1;
    stateEpochRef.current += 1;
    setAmbientSuggestion((prev) =>
      prev && prev.mode === "ambient" ? { ...prev, expanded: false } : prev
    );
    void api.anchorPillSetExpanded(false, false).catch(() => {});
    if (expandedFromCompactRef.current) {
      expandedFromCompactRef.current = false;
      setShowSettings(false);
      setCompact(true);
    }
  }, [setCompact, setShowSettings]);

  const handleDismissAmbientInsight = useCallback(() => {
    askReqSeqRef.current += 1;
    stateEpochRef.current += 1;
    setAmbientSuggestion(null);
    void api.anchorPillDismiss().catch(() => {});
  }, []);

  const handleSendAmbientToHud = useCallback(
    async (question: string) => {
      const trimmed = question.trim();
      if (!trimmed) return;
      askReqSeqRef.current += 1;
      stateEpochRef.current += 1;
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
