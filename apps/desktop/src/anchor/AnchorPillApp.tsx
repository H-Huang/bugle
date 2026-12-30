import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowUpRight,
  Check,
  Copy,
  GripVertical,
  Loader2,
  Mic,
  Minimize2,
  Send,
  Sparkles,
  Square,
  Volume2,
  X,
} from "lucide-react";
import { getFollowupQuestions } from "../lib/hudSurface";
import { api } from "../lib/ipc";
import type { AnchorPillPayload, AnchorPillVoiceEvent } from "../types";

const LazyMarkdownContent = lazy(() => import("../cards/MarkdownContent"));

function mergeDictatedText(base: string, spoken: string): string {
  const trimmed = spoken.trim();
  if (!trimmed) return base;
  if (!base.trim()) return trimmed;
  return /\s$/.test(base) ? `${base}${trimmed}` : `${base} ${trimmed}`;
}

export interface AnchorPillAppProps {
  /** Optional initial state for deterministic testing or previewing without Tauri IPC. */
  initialPayload?: AnchorPillPayload | null;
}

export default function AnchorPillApp({
  initialPayload = null,
}: AnchorPillAppProps) {
  const [payload, setPayload] = useState<AnchorPillPayload | null>(
    initialPayload
  );
  const [customInput, setCustomInput] = useState("");
  const [copied, setCopied] = useState(false);
  const [ttsSpeakingId, setTtsSpeakingId] = useState<string | null>(null);
  const [voiceState, setVoiceState] = useState<AnchorPillVoiceEvent["state"]>("idle");
  const [voiceMessage, setVoiceMessage] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const micBtnRef = useRef<HTMLButtonElement | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const voiceMsgTimerRef = useRef<number | null>(null);
  const dictationBaseRef = useRef<string | null>(null);
  const customInputRef = useRef("");
  customInputRef.current = customInput;

  const updateMicGlow = useCallback((level: number) => {
    const btn = micBtnRef.current;
    if (!btn) return;
    if (level > 0) {
      btn.style.boxShadow = `0 0 ${Math.round(6 + Math.min(level * 60, 14))}px rgba(244, 63, 94, 0.55)`;
    } else {
      btn.style.boxShadow = "";
    }
  }, []);
  const stateEpochRef = useRef(0);
  // Suppress late `transcribing`/`idle` events from a voice session the user cancelled by typing
  // or dismissing the pill.
  const ignoreCancelledVoiceRef = useRef(false);
  const voiceStateRef = useRef(voiceState);
  voiceStateRef.current = voiceState;

  const resetVoiceUiOnHide = useCallback(() => {
    if (voiceMsgTimerRef.current !== null) {
      window.clearTimeout(voiceMsgTimerRef.current);
      voiceMsgTimerRef.current = null;
    }
    if (
      voiceStateRef.current === "listening" ||
      voiceStateRef.current === "transcribing"
    ) {
      ignoreCancelledVoiceRef.current = true;
    }
    dictationBaseRef.current = null;
    setVoiceState("idle");
    updateMicGlow(0);
    setVoiceMessage(null);
    setTtsSpeakingId(null);
  }, [updateMicGlow]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
        copyTimerRef.current = null;
      }
      if (voiceMsgTimerRef.current !== null) {
        window.clearTimeout(voiceMsgTimerRef.current);
        voiceMsgTimerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (initialPayload !== null) {
      setPayload(initialPayload);
      return;
    }

    let active = true;
    let unlistenState: (() => void) | null = null;
    let unlistenDelta: (() => void) | null = null;
    let unlistenHud: (() => void) | null = null;

    const initEpoch = ++stateEpochRef.current;
    api
      .getAnchorPillState()
      .then((st) => {
        if (
          active &&
          stateEpochRef.current === initEpoch &&
          st &&
          st.mode !== "hidden"
        ) {
          setPayload(st);
        }
      })
      .catch(() => {
        // Ignore in non-Tauri preview
      });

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
      setPayload((prev) => {
        if (!prev || prev.id !== targetId) return prev;
        return {
          ...prev,
          streaming: true,
          answerMarkdown: prev.answerMarkdown + chunk,
        };
      });
    };

    api
      .onAnchorPillState((next) => {
        if (!active) return;
        stateEpochRef.current += 1;
        // Drop any queued rAF delta chunks so an authoritative snapshot (especially a
        // final `streaming: false` state) is never overwritten or duplicated by stale deltas.
        clearPendingDelta();
        if (next.mode === "hidden") {
          resetVoiceUiOnHide();
          setPayload(null);
          setCustomInput("");
        } else {
          setPayload(next);
        }
      })
      .then((fn) => {
        if (!active) {
          fn();
        } else {
          unlistenState = fn;
        }
      })
      .catch(() => {});

    api
      .onAnchorPillDelta(({ id, delta }) => {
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
      .then((fn) => {
        if (!active) {
          fn();
        } else {
          unlistenDelta = fn;
        }
      })
      .catch(() => {});

    api
      .onHudEvent?.((evt) => {
        if (!active || evt.type !== "ttsSpeakingChanged") return;
        setTtsSpeakingId(evt.data.speaking ? (evt.data.cardId ?? "__tts__") : null);
      })
      ?.then((fn) => {
        if (!active) {
          fn();
        } else {
          unlistenHud = fn;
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
      unlistenHud?.();
    };
  }, [initialPayload, resetVoiceUiOnHide]);

  // Listen to targeted Anchor Pill voice dictation events (streams straight into the pill's text box).
  useEffect(() => {
    let active = true;
    let unlistenVoice: (() => void) | null = null;
    let scrollRafId: number | null = null;

    const scrollInputToEnd = () => {
      if (scrollRafId !== null) return;
      scrollRafId = window.requestAnimationFrame(() => {
        scrollRafId = null;
        const el = inputRef.current;
        if (!el) return;
        if (document.activeElement !== el) {
          el.focus();
        }
        el.scrollLeft = el.scrollWidth;
      });
    };

    const scheduleClearVoiceMessage = (ms: number) => {
      if (voiceMsgTimerRef.current !== null) {
        window.clearTimeout(voiceMsgTimerRef.current);
      }
      voiceMsgTimerRef.current = window.setTimeout(() => {
        setVoiceMessage(null);
      }, ms);
    };

    api
      .onAnchorPillVoice((evt) => {
        if (!active) return;
        if (voiceMsgTimerRef.current !== null) {
          window.clearTimeout(voiceMsgTimerRef.current);
          voiceMsgTimerRef.current = null;
        }
        if (evt.state === "listening") {
          // Only a fresh listening start (non-empty start message without a late partial) re-arms voice;
          // in-flight 15 Hz level ticks (`message: null, partialText: null`) and late partials are ignored.
          if (ignoreCancelledVoiceRef.current) {
            const isFreshStart =
              typeof evt.message === "string" &&
              evt.message.trim().length > 0 &&
              !(typeof evt.partialText === "string" && evt.partialText.trim());
            if (!isFreshStart) {
              return;
            }
            ignoreCancelledVoiceRef.current = false;
          }
          if (dictationBaseRef.current === null) {
            dictationBaseRef.current = customInputRef.current;
          }
          setVoiceState("listening");
          if (typeof evt.level === "number") {
            updateMicGlow(evt.level);
          }
          if (evt.message !== undefined) {
            setVoiceMessage(evt.message ?? null);
          }
          if (typeof evt.partialText === "string" && evt.partialText.trim()) {
            const next = mergeDictatedText(
              dictationBaseRef.current,
              evt.partialText
            );
            setCustomInput(next);
            scrollInputToEnd();
          }
        } else if (evt.state === "transcribing") {
          if (ignoreCancelledVoiceRef.current) return;
          setVoiceState("transcribing");
          updateMicGlow(0);
          setVoiceMessage(evt.message ?? "Finishing…");
        } else if (evt.state === "idle") {
          if (ignoreCancelledVoiceRef.current) {
            ignoreCancelledVoiceRef.current = false;
            dictationBaseRef.current = null;
            setVoiceState("idle");
            updateMicGlow(0);
            return;
          }
          const base = dictationBaseRef.current ?? customInputRef.current;
          if (typeof evt.finalText === "string" && evt.finalText.trim()) {
            const next = mergeDictatedText(base, evt.finalText);
            setCustomInput(next);
            scrollInputToEnd();
          }
          dictationBaseRef.current = null;
          setVoiceState("idle");
          updateMicGlow(0);
          const msg = evt.message ?? null;
          setVoiceMessage(msg);
          if (msg) {
            scheduleClearVoiceMessage(2400);
          }
        } else if (evt.state === "error") {
          ignoreCancelledVoiceRef.current = false;
          dictationBaseRef.current = null;
          setVoiceState("error");
          updateMicGlow(0);
          setVoiceMessage(evt.message ?? "Dictation failed");
          scheduleClearVoiceMessage(3600);
        }
      })
      .then((fn) => {
        if (!active) {
          fn();
        } else {
          unlistenVoice = fn;
        }
      })
      .catch(() => {});

    return () => {
      active = false;
      if (scrollRafId !== null) {
        window.cancelAnimationFrame(scrollRafId);
        scrollRafId = null;
      }
      unlistenVoice?.();
    };
  }, [updateMicGlow]);

  const handleDismiss = useCallback(() => {
    stateEpochRef.current += 1;
    resetVoiceUiOnHide();
    setPayload(null);
    setCustomInput("");
    void api.anchorPillDismiss().catch(() => {});
  }, [resetVoiceUiOnHide]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        handleDismiss();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleDismiss]);

  const handleExpandAmbient = useCallback(async () => {
    if (!payload) return;
    const reqEpoch = ++stateEpochRef.current;
    try {
      if (payload.answerMarkdown.trim().length > 0 && payload.cached) {
        const next = await api.anchorPillSetExpanded(true, false);
        if (next && stateEpochRef.current === reqEpoch) setPayload(next);
      } else {
        const next = await api.anchorPillAsk({
          question: payload.primaryQuestion,
          lens: "ambient",
        });
        if (next && stateEpochRef.current === reqEpoch) setPayload(next);
      }
    } catch {
      // Ignore transient IPC error if the pill was dismissed mid-request.
    }
  }, [payload]);

  const handleCollapse = useCallback(async () => {
    const reqEpoch = ++stateEpochRef.current;
    try {
      const next = await api.anchorPillSetExpanded(false, false);
      if (next && stateEpochRef.current === reqEpoch) setPayload(next);
    } catch {
      // Ignore transient IPC error.
    }
  }, []);

  const handleExplainSelection = useCallback(async () => {
    if (!payload) return;
    const reqEpoch = ++stateEpochRef.current;
    const sel = payload.selectedText?.trim() || "";
    const question =
      payload.primaryQuestion.trim() ||
      (sel ? `Explain "${sel}"` : "Explain this");
    try {
      const next = await api.anchorPillAsk({ question, lens: "explain" });
      if (next && stateEpochRef.current === reqEpoch) setPayload(next);
    } catch {
      // Ignore transient IPC error.
    }
  }, [payload]);

  const handleAskQuestion = useCallback(
    async (question: string, lens: "ambient" | "custom" = "custom") => {
      const trimmed = question.trim();
      if (!trimmed) return;
      setCustomInput("");
      const reqEpoch = ++stateEpochRef.current;
      try {
        const next = await api.anchorPillAsk({ question: trimmed, lens });
        if (next && stateEpochRef.current === reqEpoch) setPayload(next);
      } catch {
        // Ignore transient IPC error.
      }
    },
    []
  );

  const handleSubmitFollowup = useCallback(
    (e: React.FormEvent) => {
      e.preventDefault();
      if (payload?.streaming) return;
      if (voiceState === "listening" || voiceState === "transcribing") {
        ignoreCancelledVoiceRef.current = true;
        dictationBaseRef.current = null;
        setVoiceState("idle");
        updateMicGlow(0);
        setVoiceMessage(null);
        void api.anchorPillCancelDictation().catch(() => {});
      }
      void handleAskQuestion(customInput, "custom");
    },
    [customInput, handleAskQuestion, payload?.streaming, updateMicGlow, voiceState]
  );

  const handleFocusInput = useCallback(() => {
    void api.anchorPillSetInputFocused(true).catch(() => {});
  }, []);

  const handleBlurInput = useCallback(() => {
    void api.anchorPillSetInputFocused(false).catch(() => {});
  }, []);

  const handleInputChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      if (voiceState === "listening" || voiceState === "transcribing") {
        ignoreCancelledVoiceRef.current = true;
        dictationBaseRef.current = null;
        setVoiceState("idle");
        updateMicGlow(0);
        setVoiceMessage(null);
        void api.anchorPillCancelDictation().catch(() => {});
      }
      setCustomInput(e.target.value);
    },
    [updateMicGlow, voiceState]
  );

  const handleToggleDictation = useCallback(() => {
    ignoreCancelledVoiceRef.current = false;
    inputRef.current?.focus();
    void api.anchorPillToggleDictation().catch(() => {});
  }, []);

  const handleCopy = useCallback(async () => {
    if (!payload?.answerMarkdown.trim()) return;
    try {
      await api.copyToClipboard(payload.answerMarkdown);
      setCopied(true);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Ignore clipboard failures
    }
  }, [payload]);

  const handleSendToHud = useCallback(() => {
    if (!payload) return;
    const q =
      customInput.trim() ||
      payload.activeQuestion.trim() ||
      payload.primaryQuestion.trim();
    void api.anchorPillSendToHud(q).catch(() => {});
  }, [customInput, payload]);

  const handleSpeakAnswer = useCallback(() => {
    if (!payload?.answerMarkdown.trim()) return;
    void api.speakCardReply?.(payload.id, payload.answerMarkdown)?.catch(() => {});
  }, [payload]);

  const handleStopSpeaking = useCallback(() => {
    setTtsSpeakingId(null);
    void api.stopTtsSpeech?.()?.catch(() => {});
  }, []);

  if (!payload || payload.mode === "hidden") {
    return null;
  }

  // 1. Collapsed Highlight / Right-Click Explain floating pill
  if (!payload.expanded && payload.mode === "highlight") {
    const snippetPreview = payload.selectedText?.trim() || "";
    return (
      <div
        data-tauri-drag-region="deep"
        className="flex h-full w-full items-center justify-center p-1 select-none"
      >
        <div className="inline-flex items-center rounded-full border border-indigo-400/40 bg-[#0c0f16]/[0.96] p-0.5 text-[12px] font-medium text-slate-100 shadow-[0_6px_18px_rgba(2,6,23,0.58)] transition hover:border-indigo-400/70">
          <button
            type="button"
            data-testid="anchor-highlight-pill"
            onClick={() => void handleExplainSelection()}
            title={
              snippetPreview
                ? `Explain "${snippetPreview}"`
                : "Explain selection"
            }
            className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-full py-1 pl-2.5 pr-2 text-slate-100 transition hover:bg-indigo-950/90 hover:text-white active:scale-[0.98]"
          >
            <Sparkles className="h-3.5 w-3.5 shrink-0 text-indigo-400" />
            <span>Explain</span>
          </button>
          <button
            type="button"
            onClick={handleDismiss}
            aria-label="Dismiss explain pill"
            title="Dismiss"
            className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-slate-400 transition hover:bg-slate-800/80 hover:text-slate-100"
          >
            <X className="h-3 w-3" />
          </button>
        </div>
      </div>
    );
  }

  // 2. Collapsed Ambient bottom-right pill
  if (!payload.expanded && payload.mode === "ambient") {
    const extraCount = payload.secondaryQuestions.length;
    return (
      <div
        data-tauri-drag-region="deep"
        className="flex h-full w-full items-center justify-end p-1 select-none"
      >
        <div
          data-testid="anchor-ambient-pill"
          data-tauri-drag-region="deep"
          className="inline-flex max-w-full cursor-grab items-center gap-1.5 rounded-full border border-indigo-400/30 bg-[#0c0f16]/[0.96] py-1 pl-2 pr-1.5 text-[12px] text-slate-100 shadow-[0_10px_28px_rgba(2,6,23,0.58)] transition hover:border-indigo-400/55 active:cursor-grabbing"
        >
          <div
            data-tauri-drag-region="deep"
            title="Drag to move pill"
            className="flex shrink-0 cursor-grab items-center text-slate-500 hover:text-slate-300 active:cursor-grabbing"
          >
            <GripVertical className="pointer-events-none h-3 w-3" />
          </div>
          <button
            type="button"
            onClick={() => void handleExpandAmbient()}
            className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
          >
            <Sparkles className="h-3.5 w-3.5 shrink-0 text-indigo-400" />
            <span className="truncate font-medium text-slate-100">
              {payload.primaryQuestion}
            </span>
            {extraCount > 0 && (
              <span className="shrink-0 rounded-full border border-slate-700/80 bg-slate-800/90 px-1.5 py-0.5 text-[10px] font-medium text-slate-300">
                +{extraCount}
              </span>
            )}
          </button>
          <button
            type="button"
            onClick={handleDismiss}
            aria-label="Dismiss ambient pill"
            className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-slate-400 transition hover:bg-slate-800/80 hover:text-slate-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    );
  }

  // 3. Expanded Popover (shared by both Ambient and Highlight modes)
  const chipQuestions = getFollowupQuestions(payload);

  return (
    <div className="flex h-full w-full flex-col p-1.5 select-none">
      <div
        data-testid="anchor-popover"
        className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-2xl border border-indigo-400/30 bg-[#0c0f16]/[0.97] text-slate-100 shadow-[0_18px_48px_rgba(2,6,23,0.72)]"
      >
        {/* Top bar */}
        <div
          data-tauri-drag-region="deep"
          title="Drag to move"
          className="flex shrink-0 cursor-grab items-center justify-between gap-2 border-b border-slate-800/80 px-3 py-2.5 active:cursor-grabbing"
        >
          <div className="pointer-events-none flex min-w-0 items-center gap-1.5">
            <GripVertical className="h-3.5 w-3.5 shrink-0 text-slate-500" />
            <Sparkles className="h-3.5 w-3.5 shrink-0 text-indigo-400" />
            <span className="truncate text-[11px] font-medium text-slate-300">
              {payload.contextBadge || payload.appName}
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            {payload.streaming ? (
              <span className="inline-flex items-center gap-1 rounded-full border border-indigo-400/30 bg-indigo-500/15 px-2 py-0.5 text-[10px] font-medium text-indigo-200">
                <Loader2 className="h-2.5 w-2.5 animate-spin" />
                Thinking
              </span>
            ) : payload.cached && payload.answerMarkdown.trim().length > 0 ? (
              <span className="rounded-full border border-emerald-400/30 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                0ms · cached
              </span>
            ) : null}
            <button
              type="button"
              onClick={() => void handleCollapse()}
              aria-label="Collapse anchor popover"
              title="Collapse to pill"
              className="inline-flex h-6 w-6 items-center justify-center rounded-lg text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
            >
              <Minimize2 className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={handleDismiss}
              aria-label="Dismiss anchor popover"
              title="Dismiss (Esc)"
              className="inline-flex h-6 w-6 items-center justify-center rounded-lg text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Body */}
        <div className="hud-scroll min-h-0 flex-1 overflow-y-auto px-3.5 py-3 select-text">
          {payload.selectedText && (
            <div className="mb-2 line-clamp-3 rounded-lg border border-indigo-400/20 bg-indigo-500/10 px-2.5 py-1.5 font-mono text-[11px] text-indigo-200">
              “{payload.selectedText}”
            </div>
          )}

          {payload.activeQuestion && (
            <div className="mb-2 text-[13px] font-semibold leading-snug text-white">
              {payload.activeQuestion}
            </div>
          )}

          {payload.answerMarkdown.trim().length > 0 ? (
            <div className="hud-markdown text-[12.5px] leading-relaxed text-slate-200">
              <Suspense
                fallback={
                  <p className="whitespace-pre-wrap">{payload.answerMarkdown}</p>
                }
              >
                <LazyMarkdownContent
                  markdown={payload.answerMarkdown}
                  streaming={payload.streaming}
                />
              </Suspense>
            </div>
          ) : payload.streaming ? (
            <div className="flex items-center gap-2 py-2 text-[12px] text-slate-400">
              <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-400" />
              <span>Reading page context…</span>
            </div>
          ) : (
            <p className="text-[12px] text-slate-400">
              {payload.mode === "highlight"
                ? "Ask about this selection or pick a quick prompt."
                : "Pick a quick question below or ask anything about what’s on screen."}
            </p>
          )}

          {/* Suggested follow-up chips */}
          {chipQuestions.length > 0 && (
            <div className="mt-3 flex flex-wrap gap-1.5">
              {chipQuestions.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => void handleAskQuestion(q, "ambient")}
                  className="rounded-full border border-slate-700/80 bg-slate-900/90 px-2.5 py-1 text-left text-[11px] text-slate-300 transition hover:border-indigo-400/50 hover:bg-indigo-500/15 hover:text-white"
                >
                  {q}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Inline follow-up input + footer actions */}
        <div className="shrink-0 border-t border-slate-800/80 bg-slate-950/80 px-3 py-2.5">
          <form
            onSubmit={handleSubmitFollowup}
            className="flex items-center gap-1.5"
          >
            <input
              ref={inputRef}
              type="text"
              value={customInput}
              onFocus={handleFocusInput}
              onBlur={handleBlurInput}
              onChange={handleInputChange}
              placeholder={
                payload.mode === "highlight" && !payload.answerMarkdown.trim()
                  ? "Ask about this selection…"
                  : "Ask a follow-up about this page…"
              }
              className={`min-w-0 flex-1 rounded-xl border bg-slate-900/90 px-2.5 py-1.5 text-[12px] text-slate-100 placeholder-slate-500 outline-none transition ${
                voiceState === "listening"
                  ? "border-rose-400/70 ring-1 ring-rose-400/35"
                  : voiceState === "transcribing"
                    ? "border-indigo-400/60"
                    : "border-slate-700/80 focus:border-indigo-400/60"
              }`}
            />
            <button
              ref={micBtnRef}
              type="button"
              onClick={handleToggleDictation}
              disabled={voiceState === "transcribing"}
              aria-label={
                voiceState === "listening"
                  ? "Stop dictating into pill"
                  : "Dictate into pill"
              }
              title={
                voiceState === "listening"
                  ? "Stop dictating (⌥Space)"
                  : "Dictate into this box (⌥Space)"
              }
              data-testid="anchor-mic-btn"
              className={`inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-xl transition ${
                voiceState === "listening"
                  ? "bg-rose-500 text-white hover:bg-rose-400"
                  : voiceState === "transcribing"
                    ? "bg-indigo-500/30 text-indigo-200 cursor-wait"
                    : "border border-slate-700/80 bg-slate-900/90 text-slate-300 hover:border-indigo-400/50 hover:bg-indigo-500/15 hover:text-white"
              }`}
            >
              {voiceState === "listening" ? (
                <Square className="h-3 w-3 fill-current" />
              ) : voiceState === "transcribing" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Mic className="h-3.5 w-3.5" />
              )}
            </button>
            <button
              type="submit"
              disabled={!customInput.trim() || payload.streaming}
              aria-label="Send follow-up question"
              className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-xl bg-indigo-500/90 text-white transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Send className="h-3.5 w-3.5" />
            </button>
          </form>

          {(voiceState === "listening" ||
            voiceState === "transcribing" ||
            voiceMessage) && (
            <div
              data-testid="anchor-voice-status"
              className={`mt-1.5 flex items-center gap-1.5 text-[10.5px] ${
                voiceState === "error"
                  ? "text-rose-300"
                  : voiceState === "listening"
                    ? "text-rose-300"
                    : "text-indigo-300"
              }`}
            >
              {voiceState === "listening" && (
                <span className="inline-block h-1.5 w-1.5 animate-pulse rounded-full bg-rose-400" />
              )}
              <span className="truncate">
                {voiceMessage ||
                  (voiceState === "listening"
                    ? "Listening — speak now, press Enter to send"
                    : "Finishing…")}
              </span>
            </div>
          )}

          <div className="mt-2 flex items-center justify-between text-[10.5px] text-slate-400">
            <div className="flex items-center gap-2">
              {payload.answerMarkdown.trim().length > 0 &&
                (ttsSpeakingId === payload.id ? (
                  <button
                    type="button"
                    onClick={handleStopSpeaking}
                    aria-label="Stop speaking"
                    className="inline-flex items-center gap-1 rounded-md border border-emerald-400/40 bg-emerald-500/20 px-1.5 py-0.5 font-medium text-emerald-100 transition hover:bg-emerald-500/35"
                  >
                    <Volume2 className="h-3 w-3 animate-pulse text-emerald-300" />
                    <span>Stop</span>
                    <Square className="h-2 w-2 fill-current" />
                  </button>
                ) : !payload.streaming ? (
                  <button
                    type="button"
                    onClick={handleSpeakAnswer}
                    aria-label="Listen to explanation"
                    className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 transition hover:bg-sky-500/20 hover:text-sky-200"
                  >
                    <Volume2 className="h-3 w-3" />
                    <span>Listen</span>
                  </button>
                ) : null)}
              {payload.answerMarkdown.trim().length > 0 && (
                <button
                  type="button"
                  onClick={() => void handleCopy()}
                  className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 transition hover:bg-slate-800/80 hover:text-slate-100"
                >
                  {copied ? (
                    <>
                      <Check className="h-3 w-3 text-emerald-400" />
                      <span className="text-emerald-300">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" />
                      <span>Copy</span>
                    </>
                  )}
                </button>
              )}
              <button
                type="button"
                onClick={handleSendToHud}
                className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 transition hover:bg-slate-800/80 hover:text-indigo-200"
              >
                <span>Open in HUD</span>
                <ArrowUpRight className="h-3 w-3" />
              </button>
            </div>
            <span className="text-slate-500">Esc to dismiss</span>
          </div>
        </div>
      </div>
    </div>
  );
}
