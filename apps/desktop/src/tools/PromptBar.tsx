import { memo, useEffect, useRef, useState } from "react";
import {
  Camera,
  Check,
  ClipboardCopy,
  Eye,
  Flag,
  Loader2,
  Mic,
  MicOff,
  MousePointerClick,
  Send,
  Sparkles,
  Square,
  X,
  Zap,
} from "lucide-react";
import { AudioLevelBars } from "./AudioLevelBars";
import { Keycap } from "../components/Keycap";
import { api } from "../lib/ipc";
import type { AgentTargetKind, PromptPreset, VoiceState } from "../types";

const PROMPT_VOICE_SCALES = [0.5, 1.0, 0.7] as const;

function mergeDictatedText(base: string, spoken: string): string {
  const trimmed = spoken.trim();
  if (!trimmed) return base;
  if (!base.trim()) return trimmed;
  return /\s$/.test(base) ? `${base}${trimmed}` : `${base} ${trimmed}`;
}

interface Props {
  voiceState: VoiceState;
  callActive: boolean;
  flaggedCount?: number;
  activeTargetKind?: AgentTargetKind;
  isStreaming: boolean;
  pttHotkeyLabel: string;
  sendAskHotkeyLabel?: string;
  captureAskHotkeyLabel: string;
  copyBriefHotkeyLabel?: string;
  shortcutBadgesVisible?: boolean;
  askSendKeyword?: string | null;
  codePresets: PromptPreset[];
  activePresetId?: string;
  placeholderOverride?: string;
  focusedAppName?: string;
  onToggleVoice: () => void;
  onSubmitPrompt: (text?: string) => Promise<void>;
  onRunFastAction?: (input: string, dryRun: boolean) => Promise<void>;
  onCopyAgentBrief?: (text?: string) => Promise<void>;
  onCancelStream: () => void;
  onSelectPreset: (presetId: string) => void;
  onClearFlags?: () => void;
}

/**
 * Isolated bottom prompt composer so keystrokes never re-render App or the card feed.
 */
export const PromptBar = memo(function PromptBar({
  voiceState,
  callActive,
  flaggedCount = 0,
  activeTargetKind,
  isStreaming,
  pttHotkeyLabel,
  sendAskHotkeyLabel,
  captureAskHotkeyLabel,
  copyBriefHotkeyLabel,
  shortcutBadgesVisible = false,
  askSendKeyword,
  codePresets,
  activePresetId,
  placeholderOverride,
  focusedAppName,
  onToggleVoice,
  onSubmitPrompt,
  onRunFastAction,
  onCopyAgentBrief,
  onCancelStream,
  onSelectPreset,
  onClearFlags,
}: Props) {
  const [promptInput, setPromptInput] = useState("");
  const [composerMode, setComposerMode] = useState<"ask" | "act">("ask");
  const [actDryRun, setActDryRun] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [copyingBrief, setCopyingBrief] = useState(false);
  const [copiedBrief, setCopiedBrief] = useState(false);
  const copiedBriefTimerRef = useRef<number | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const promptInputRef = useRef(promptInput);
  promptInputRef.current = promptInput;
  const composerModeRef = useRef(composerMode);
  composerModeRef.current = composerMode;
  const actDryRunRef = useRef(actDryRun);
  actDryRunRef.current = actDryRun;
  const submittingRef = useRef(submitting);
  submittingRef.current = submitting;
  const onSubmitPromptRef = useRef(onSubmitPrompt);
  onSubmitPromptRef.current = onSubmitPrompt;
  const onRunFastActionRef = useRef(onRunFastAction);
  onRunFastActionRef.current = onRunFastAction;
  const dictationBaseRef = useRef<string | null>(null);
  const promptVoiceActiveRef = useRef(false);
  const lastSessionGenRef = useRef(0);
  const dismissedSessionGenRef = useRef(0);

  const dismissActivePromptVoice = (cancelBackend: boolean) => {
    if (lastSessionGenRef.current > dismissedSessionGenRef.current) {
      dismissedSessionGenRef.current = lastSessionGenRef.current;
    }
    const wasActive = promptVoiceActiveRef.current;
    promptVoiceActiveRef.current = false;
    dictationBaseRef.current = null;
    if (cancelBackend && (wasActive || lastSessionGenRef.current > 0)) {
      void api.cancelPromptBarDictation?.().catch(() => {});
    }
  };

  const submitPromptText = async (rawText?: string, fromVoiceAutoSubmit = false) => {
    if (submittingRef.current) return;
    dismissActivePromptVoice(!fromVoiceAutoSubmit);
    const text = (rawText ?? promptInputRef.current).trim();
    const isAct = composerModeRef.current === "act";
    if (isAct && !text) {
      return;
    }
    promptInputRef.current = "";
    setPromptInput("");
    submittingRef.current = true;
    setSubmitting(true);
    try {
      if (isAct && onRunFastActionRef.current) {
        await onRunFastActionRef.current(text, actDryRunRef.current);
      } else {
        await onSubmitPromptRef.current(text || undefined);
      }
    } catch {
      // Restore draft if IPC request fails
      if (text) {
        promptInputRef.current = text;
        setPromptInput(text);
      }
    } finally {
      submittingRef.current = false;
      setSubmitting(false);
    }
  };

  useEffect(() => {
    return () => {
      if (copiedBriefTimerRef.current !== null) {
        window.clearTimeout(copiedBriefTimerRef.current);
      }
      void api.setPromptBarFocused?.(false).catch(() => {});
    };
  }, []);

  // Stream focus-targeted HUD chat box dictation directly into this input without re-rendering App.
  useEffect(() => {
    let active = true;
    let unlisten: (() => void) | null = null;
    let scrollRafId: number | null = null;

    const scrollInputToEnd = () => {
      if (scrollRafId !== null) return;
      scrollRafId = window.requestAnimationFrame(() => {
        scrollRafId = null;
        const el = inputRef.current;
        if (!el) return;
        el.scrollLeft = el.scrollWidth;
      });
    };

    const maybePromise = api.onPromptBarVoice?.((evt) => {
      if (!active) return;
      if (typeof evt.sessionGen === "number") {
        if (evt.sessionGen <= dismissedSessionGenRef.current) {
          return;
        }
        if (evt.sessionGen > lastSessionGenRef.current) {
          lastSessionGenRef.current = evt.sessionGen;
        }
      }
      if (evt.state === "listening") {
        promptVoiceActiveRef.current = true;
        if (dictationBaseRef.current === null) {
          dictationBaseRef.current = promptInputRef.current;
        }
        if (typeof evt.partialText === "string" && evt.partialText.trim()) {
          const next = mergeDictatedText(dictationBaseRef.current, evt.partialText);
          promptInputRef.current = next;
          setPromptInput(next);
          scrollInputToEnd();
        }
      } else if (evt.state === "transcribing") {
        promptVoiceActiveRef.current = true;
      } else if (evt.state === "idle") {
        const base = dictationBaseRef.current ?? promptInputRef.current;
        let merged = promptInputRef.current;
        if (typeof evt.finalText === "string" && evt.finalText.trim()) {
          merged = mergeDictatedText(base, evt.finalText);
        }
        dictationBaseRef.current = null;
        promptVoiceActiveRef.current = false;
        if (evt.autoSubmit && merged.trim()) {
          void submitPromptText(merged, true);
        } else if (typeof evt.finalText === "string" && evt.finalText.trim()) {
          promptInputRef.current = merged;
          setPromptInput(merged);
          scrollInputToEnd();
        }
      } else if (evt.state === "error") {
        dictationBaseRef.current = null;
        promptVoiceActiveRef.current = false;
      }
    });

    maybePromise
      ?.then((fn) => {
        if (!active) {
          fn();
        } else {
          unlisten = fn;
        }
      })
      .catch(() => {});

    return () => {
      active = false;
      if (scrollRafId !== null) {
        window.cancelAnimationFrame(scrollRafId);
        scrollRafId = null;
      }
      unlisten?.();
    };
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await submitPromptText();
  };

  const handleCopyBrief = async () => {
    if (!onCopyAgentBrief || copyingBrief) return;
    setCopyingBrief(true);
    try {
      await onCopyAgentBrief(promptInput.trim() || undefined);
      setCopiedBrief(true);
      if (copiedBriefTimerRef.current !== null) {
        window.clearTimeout(copiedBriefTimerRef.current);
      }
      copiedBriefTimerRef.current = window.setTimeout(() => {
        copiedBriefTimerRef.current = null;
        setCopiedBrief(false);
      }, 1600);
    } finally {
      setCopyingBrief(false);
    }
  };

  const selectedPresetId = codePresets.some((p) => p.id === activePresetId)
    ? activePresetId
    : codePresets[0]?.id ?? "";

  const isActMode = composerMode === "act";

  return (
    <div className="shrink-0 border-t border-white/10 bg-[#10141e] px-3 py-2">
      {flaggedCount > 0 && !isActMode && (
        <div className="mb-1.5 flex items-center justify-between gap-2 rounded-lg border border-amber-400/25 bg-amber-500/[0.08] px-2 py-1 text-[10px] text-amber-100/90">
          <span className="inline-flex items-center gap-1.5 truncate">
            <Flag className="h-2.5 w-2.5 shrink-0 fill-amber-400/35 text-amber-300" />
            <span className="truncate">
              {flaggedCount} flagged{" "}
              {flaggedCount === 1 ? "excerpt" : "excerpts"} attached to your
              next question
            </span>
          </span>
          {onClearFlags && (
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={onClearFlags}
              aria-label="Clear flagged excerpts"
              title="Clear flagged excerpts"
              className="rounded p-0.5 text-amber-200/70 transition hover:bg-white/10 hover:text-white"
            >
              <X className="h-3 w-3" />
            </button>
          )}
        </div>
      )}

      {/* Clear Ask vs Act Mode Switcher */}
      {onRunFastAction && (
        <div className="mb-1.5 flex items-center justify-between gap-2">
          <div
            role="tablist"
            aria-label="Prompt bar mode"
            className="inline-flex items-center rounded-lg border border-white/10 bg-[#0b0f17] p-0.5"
          >
            <button
              type="button"
              role="tab"
              aria-selected={!isActMode}
              data-testid="composer-mode-ask"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => {
                setComposerMode("ask");
                inputRef.current?.focus();
              }}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10.5px] font-medium transition ${
                !isActMode
                  ? "bg-sky-500/25 text-sky-100 shadow-sm ring-1 ring-sky-400/35"
                  : "text-slate-400 hover:text-slate-200"
              }`}
              title="Ask AI about your screen, transcript, or memory (never clicks anything)"
            >
              <Sparkles className="h-2.5 w-2.5" />
              <span>Ask</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={isActMode}
              data-testid="composer-mode-act"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => {
                setComposerMode("act");
                inputRef.current?.focus();
              }}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10.5px] font-medium transition ${
                isActMode
                  ? "bg-emerald-500/25 text-emerald-100 shadow-sm ring-1 ring-emerald-400/40"
                  : "text-slate-400 hover:text-slate-200"
              }`}
              title="Single-step visual click or scroll in the focused app (no 'click' prefix needed)"
            >
              <MousePointerClick className="h-2.5 w-2.5" />
              <span>Act</span>
            </button>
          </div>

          {isActMode && (
            <div className="flex min-w-0 items-center gap-1.5">
              {focusedAppName && (
                <span className="max-w-[110px] truncate text-[10px] text-emerald-200/80">
                  → {focusedAppName}
                </span>
              )}
              <button
                type="button"
                data-testid="act-dry-run-toggle"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => setActDryRun((v) => !v)}
                aria-pressed={!actDryRun}
                title={
                  actDryRun
                    ? "Preview mode: locates the target and shows a Click Now card without moving your mouse. Click to switch to Instant click."
                    : "Instant mode: clicks high-confidence targets immediately. Click to switch back to Preview mode."
                }
                className={`inline-flex shrink-0 items-center gap-1 rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition ${
                  actDryRun
                    ? "border-amber-400/35 bg-amber-500/15 text-amber-100 hover:bg-amber-500/25"
                    : "border-emerald-400/40 bg-emerald-500/20 text-emerald-100 hover:bg-emerald-500/30"
                }`}
              >
                {actDryRun ? (
                  <>
                    <Eye className="h-2.5 w-2.5" />
                    <span>Preview</span>
                  </>
                ) : (
                  <>
                    <Zap className="h-2.5 w-2.5" />
                    <span>Instant</span>
                  </>
                )}
              </button>
            </div>
          )}
        </div>
      )}

      <form
        onSubmit={handleSubmit}
        className={`flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 transition ${
          voiceState === "listening"
            ? "border-rose-400/55 bg-[#161c28]"
            : isActMode
              ? "border-emerald-400/35 bg-[#101c19] focus-within:border-emerald-400/70"
              : "border-white/12 bg-[#161c28] focus-within:border-sky-400/50"
        }`}
      >
        <button
          type="button"
          onMouseDown={(e) => e.preventDefault()}
          onClick={onToggleVoice}
          disabled={voiceState === "transcribing"}
          aria-label={
            voiceState === "listening"
              ? "Stop recording and send"
              : "Speak to HUD"
          }
          title={`Speak (${pttHotkeyLabel})`}
          className={`relative inline-flex shrink-0 items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium transition disabled:opacity-60 ${
            voiceState === "listening"
              ? "bg-rose-500/25 text-rose-100"
              : voiceState === "transcribing"
                ? "bg-amber-500/20 text-amber-200"
                : "text-slate-300 hover:bg-white/10 hover:text-white"
          }`}
        >
          {voiceState === "listening" ? (
            <>
              <MicOff className="h-3.5 w-3.5 text-rose-300" />
              <AudioLevelBars
                channel="voice"
                scales={PROMPT_VOICE_SCALES}
                gain={3.2}
                minRatio={0.22}
                className="flex h-3 items-end gap-[2px]"
                barClassName="w-[2px] rounded-full bg-rose-300 transition-transform duration-75"
              />
            </>
          ) : voiceState === "transcribing" ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Mic className="h-3.5 w-3.5 text-rose-300/90" />
          )}
          {shortcutBadgesVisible && (
            <Keycap label={pttHotkeyLabel} size="xs" tone="rose" />
          )}
        </button>

        <input
          ref={inputRef}
          aria-label="Prompt input"
          className="min-w-0 flex-1 bg-transparent px-1 text-[12.5px] text-slate-100 placeholder-slate-400 focus:outline-none select-text"
          onFocus={() => {
            void api.setPromptBarFocused?.(true).catch(() => {});
          }}
          onBlur={() => {
            void api.setPromptBarFocused?.(false).catch(() => {});
          }}
          onKeyDown={(e) => {
            if (e.key === "Tab" && !e.shiftKey && !promptInputRef.current && onRunFastAction) {
              e.preventDefault();
              setComposerMode((m) => (m === "ask" ? "act" : "ask"));
              return;
            }
            if (e.key === "Escape" && promptVoiceActiveRef.current) {
              e.preventDefault();
              dismissActivePromptVoice(true);
            }
          }}
          placeholder={
            isActMode
              ? voiceState === "listening"
                ? `Speak target to ${actDryRun ? "locate" : "click"} in ${focusedAppName || "focused app"}...`
                : `${actDryRun ? "Find" : "Click"} in ${focusedAppName || "focused app"} (e.g. Toggle sidebar, scroll down)...`
              : voiceState === "listening"
                ? askSendKeyword
                  ? sendAskHotkeyLabel
                    ? `Listening... press ${sendAskHotkeyLabel} or say "${askSendKeyword}" to send`
                    : `Listening... say "${askSendKeyword}" or tap ${pttHotkeyLabel} to send`
                  : sendAskHotkeyLabel
                    ? `Listening... press ${sendAskHotkeyLabel} to send (${pttHotkeyLabel} to stop)`
                    : `Listening... tap ${pttHotkeyLabel} to stop`
                : placeholderOverride
                  ? placeholderOverride
                  : flaggedCount > 0
                    ? "Ask about your flagged phrases or transcript..."
                    : callActive
                      ? "Ask a question against the transcript or Dashcam memory..."
                      : activeTargetKind === "focusedAppAiDraft"
                        ? "Describe what AI should draft & paste..."
                        : "Ask about your screen or Dashcam memory..."
          }
          value={promptInput}
          onChange={(e) => {
            if (promptVoiceActiveRef.current) {
              dismissActivePromptVoice(true);
            }
            promptInputRef.current = e.target.value;
            setPromptInput(e.target.value);
          }}
        />

        {onCopyAgentBrief && !isStreaming && !isActMode && (
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => void handleCopyBrief()}
            disabled={copyingBrief}
            aria-label="Copy agent brief"
            title={
              copyBriefHotkeyLabel
                ? `Copy slim agent brief + screenshot path to clipboard (${copyBriefHotkeyLabel})`
                : "Copy slim agent brief + screenshot path to clipboard"
            }
            className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] p-1.5 text-slate-300 transition hover:bg-white/10 hover:text-white disabled:opacity-50"
          >
            {copyingBrief ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : copiedBrief ? (
              <Check className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <ClipboardCopy className="h-3.5 w-3.5" />
            )}
            {shortcutBadgesVisible && copyBriefHotkeyLabel && (
              <Keycap label={copyBriefHotkeyLabel} size="xs" />
            )}
          </button>
        )}

        {isStreaming ? (
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={onCancelStream}
            aria-label="Stop streaming"
            className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-rose-500/20 p-1.5 text-rose-200 hover:bg-rose-500/30"
            title="Stop (Esc)"
          >
            <Square className="h-3.5 w-3.5 fill-current" />
            {shortcutBadgesVisible && (
              <Keycap label="Esc" size="xs" tone="rose" />
            )}
          </button>
        ) : isActMode ? (
          <button
            type="submit"
            disabled={submitting || !promptInput.trim()}
            aria-label={actDryRun ? "Preview action target" : "Run visual action"}
            className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-emerald-500/25 px-2 py-1.5 text-[11px] font-medium text-emerald-100 transition hover:bg-emerald-500/35 disabled:opacity-40"
            title={
              actDryRun
                ? "Locate target on screen without clicking (⏎)"
                : "Execute visual action immediately (⏎)"
            }
          >
            {submitting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : actDryRun ? (
              <Eye className="h-3.5 w-3.5" />
            ) : (
              <MousePointerClick className="h-3.5 w-3.5" />
            )}
            <span>{actDryRun ? "Find" : "Act"}</span>
          </button>
        ) : (
          <button
            type="submit"
            disabled={submitting}
            aria-label="Send prompt with screen"
            className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-sky-500/25 p-1.5 text-sky-100 transition hover:bg-sky-500/35 disabled:opacity-50"
            title={
              promptInput.trim()
                ? "Send prompt (⏎)"
                : `Capture screen & ask (${captureAskHotkeyLabel})`
            }
          >
            {promptInput.trim() ? (
              <Send className="h-3.5 w-3.5" />
            ) : (
              <Camera className="h-3.5 w-3.5" />
            )}
            {shortcutBadgesVisible && (
              <Keycap
                label={promptInput.trim() ? "⏎" : captureAskHotkeyLabel}
                size="xs"
                tone="sky"
              />
            )}
          </button>
        )}
      </form>

      {!isActMode &&
        !callActive &&
        codePresets.length > 0 &&
        activeTargetKind === "directVlm" && (
          <div className="mt-1.5 flex items-center justify-between px-0.5 text-[10.5px] text-slate-400">
            <span>Style</span>
            <select
              aria-label="Assistant style"
              value={selectedPresetId}
              onChange={(e) => onSelectPreset(e.target.value)}
              className="shrink-0 rounded-md bg-transparent px-1 py-0.5 text-right text-[10.5px] text-slate-300 transition hover:bg-white/8 hover:text-white focus:outline-none"
            >
              {codePresets.map((p) => (
                <option
                  key={p.id}
                  value={p.id}
                  className="bg-slate-900 text-slate-100"
                >
                  {p.name}
                </option>
              ))}
            </select>
          </div>
        )}
    </div>
  );
});
