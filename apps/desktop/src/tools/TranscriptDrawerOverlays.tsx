import {
  memo,
  useContext,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type RefObject,
} from "react";
import {
  BookOpen,
  Bug,
  Check,
  Copy,
  Flag,
  Globe,
  HelpCircle,
  MessageSquareText,
  Mic,
  Puzzle,
  Scale,
  Send,
  ShieldAlert,
  Sparkles,
  Square,
  Timer,
  X,
  Zap,
} from "lucide-react";
import { useTransientFlag } from "../lib/hooks";
import { api } from "../lib/ipc";
import type { CallInspectLens } from "../types";
import {
  CustomTranscriptActionsContext,
  formatCountdown,
  remoteBadgeClasses,
  type PresetInspectLens,
  type RemoteSpeakerSummary,
  type WordFixTarget,
} from "./transcriptDrawerShared";

const TIMED_RECORD_PRESETS_MIN = [1, 5, 10, 15, 30] as const;

const EXCERPT_LENS_ACTIONS: Array<{
  id: PresetInspectLens;
  label: string;
  shortcut: string;
  hint: string;
  icon: typeof BookOpen;
  accentClass: string;
}> = [
  {
    id: "define",
    label: "Define",
    shortcut: "1",
    hint: "Fast 3-bullet lookup: what it is, why it matters here & natural follow-up (press 1)",
    icon: Zap,
    accentClass:
      "border-cyan-400/40 bg-cyan-500/15 text-cyan-100 hover:border-cyan-300/60 hover:bg-cyan-500/25",
  },
  {
    id: "critique",
    label: "Critique",
    shortcut: "2",
    hint: "Stress-test logic, gaps & counterarguments (press 2)",
    icon: Scale,
    accentClass:
      "border-violet-400/35 bg-violet-500/15 text-violet-100 hover:border-violet-300/55 hover:bg-violet-500/25",
  },
  {
    id: "explain",
    label: "Explain",
    shortcut: "3",
    hint: "Plain-English breakdown with transcript & screen context (press 3)",
    icon: BookOpen,
    accentClass:
      "border-sky-400/35 bg-sky-500/15 text-sky-100 hover:border-sky-300/55 hover:bg-sky-500/25",
  },
  {
    id: "reply",
    label: "Reply",
    shortcut: "4",
    hint: "Draft concise talking points to say next (press 4)",
    icon: MessageSquareText,
    accentClass:
      "border-emerald-400/35 bg-emerald-500/15 text-emerald-100 hover:border-emerald-300/55 hover:bg-emerald-500/25",
  },
  {
    id: "questions",
    label: "Questions",
    shortcut: "5",
    hint: "Sharp follow-up questions to ask right now (press 5)",
    icon: HelpCircle,
    accentClass:
      "border-amber-400/35 bg-amber-500/15 text-amber-100 hover:border-amber-300/55 hover:bg-amber-500/25",
  },
  {
    id: "risks",
    label: "Risks",
    shortcut: "6",
    hint: "Hidden assumptions, edge cases & claims to verify (press 6)",
    icon: ShieldAlert,
    accentClass:
      "border-rose-400/30 bg-rose-500/12 text-rose-100 hover:border-rose-300/50 hover:bg-rose-500/22",
  },
];

export interface InlineExcerptActionsProps {
  excerpt: string;
  autoFocus?: boolean;
  placeholder?: string;
  cachedLenses?: Set<CallInspectLens>;
  isFlagged?: boolean;
  showCloseButton?: boolean;
  onSelectLens: (lens: PresetInspectLens) => void;
  onAskCustom: (question: string) => void;
  onToggleFlag?: () => void;
  onReportMishear?: () => void;
  onClose: () => void;
}

export const InlineExcerptActions = memo(function InlineExcerptActions({
  excerpt,
  autoFocus = true,
  placeholder = "Ask, critique, or type an instruction...",
  cachedLenses,
  isFlagged = false,
  showCloseButton = true,
  onSelectLens,
  onAskCustom,
  onToggleFlag,
  onReportMishear,
  onClose,
}: InlineExcerptActionsProps) {
  const [draft, setDraft] = useState("");
  const [copiedExcerpt, triggerCopiedExcerpt] = useTransientFlag(1300);
  const trayRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const customTools = useContext(CustomTranscriptActionsContext);

  useEffect(() => {
    if (!autoFocus) return;
    const trayEl = trayRef.current;
    if (trayEl && typeof trayEl.scrollIntoView === "function") {
      trayEl.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
    inputRef.current?.focus({ preventScroll: true });
  }, [autoFocus]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const q = draft.trim();
    if (!q) return;
    setDraft("");
    onAskCustom(q);
  };

  const handleCopyExcerpt = async () => {
    const clean = excerpt.trim();
    if (!clean) return;
    let ok = false;
    try {
      await api.copyToClipboard(clean);
      ok = true;
    } catch {
      try {
        if (navigator.clipboard?.writeText) {
          await navigator.clipboard.writeText(clean);
          ok = true;
        }
      } catch {
        // Ignore clipboard failure
      }
    }
    if (ok) {
      triggerCopiedExcerpt();
    }
  };

  return (
    <div
      ref={trayRef}
      data-action-tray="true"
      aria-label="Transcript text actions"
      onClick={(e) => e.stopPropagation()}
      onKeyDown={(e) => e.stopPropagation()}
      className="mt-1.5 select-none rounded-lg border border-sky-400/30 bg-slate-950/92 p-1.5 shadow-[0_6px_20px_rgba(2,6,23,0.55)]"
    >
      {/* Inline custom question / instruction input */}
      <form onSubmit={handleSubmit} className="flex items-center gap-1">
        <div className="flex min-w-0 flex-1 items-center gap-1 rounded-md border border-white/12 bg-slate-900/90 px-2 py-1 focus-within:border-sky-400/55">
          <Sparkles className="h-3 w-3 shrink-0 text-sky-400/85" />
          <input
            ref={inputRef}
            type="text"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                e.preventDefault();
                e.stopPropagation();
                onClose();
                return;
              }
              if (
                !draft &&
                !e.metaKey &&
                !e.ctrlKey &&
                !e.altKey &&
                e.key >= "1" &&
                e.key <= String(EXCERPT_LENS_ACTIONS.length)
              ) {
                const action = EXCERPT_LENS_ACTIONS[Number(e.key) - 1];
                if (action) {
                  e.preventDefault();
                  e.stopPropagation();
                  onSelectLens(action.id);
                }
              }
            }}
            placeholder={placeholder}
            aria-label="Ask or instruct about this excerpt"
            className="min-w-0 flex-1 select-text bg-transparent text-[10.5px] text-slate-100 placeholder:text-slate-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={!draft.trim()}
            onMouseDown={(e) => e.preventDefault()}
            aria-label="Run custom question"
            title="Ask about this text (Enter)"
            className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded bg-sky-500/25 text-sky-200 transition hover:bg-sky-500/40 disabled:opacity-35"
          >
            <Send className="h-2.5 w-2.5" />
          </button>
        </div>

        {showCloseButton && (
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={onClose}
            aria-label="Close text actions"
            title="Close actions (Esc)"
            className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-slate-400 transition hover:bg-white/10 hover:text-white"
          >
            <X className="h-3 w-3" />
          </button>
        )}
      </form>

      {/* Preset intent chips + lightweight utilities */}
      <div className="mt-1.5 flex flex-wrap items-center justify-between gap-1">
        <div className="flex flex-wrap items-center gap-1">
          {EXCERPT_LENS_ACTIONS.map((action) => {
            const Icon = action.icon;
            const isCached = Boolean(cachedLenses?.has(action.id));
            return (
              <button
                key={action.id}
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => onSelectLens(action.id)}
                title={
                  isCached ? `${action.hint} · Ready instantly` : action.hint
                }
                className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition ${action.accentClass}`}
              >
                <Icon className="h-2.5 w-2.5 shrink-0" />
                <span>{action.label}</span>
                {isCached && (
                  <span
                    className="h-1.5 w-1.5 shrink-0 rounded-full bg-sky-300"
                    aria-hidden="true"
                  />
                )}
              </button>
            );
          })}
          {customTools.actions.map((toolAction) => (
            <button
              key={`${toolAction.toolId}:${toolAction.actionId}`}
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => {
                customTools.onRun(
                  toolAction.toolId,
                  toolAction.actionId,
                  excerpt
                );
                onClose();
              }}
              title={
                toolAction.hint
                  ? `${toolAction.hint} (${toolAction.toolName})`
                  : `Run ${toolAction.toolName}`
              }
              className="inline-flex items-center gap-1 rounded-md border border-fuchsia-400/35 bg-fuchsia-500/15 px-1.5 py-0.5 text-[10px] font-medium text-fuchsia-100 transition hover:border-fuchsia-300/55 hover:bg-fuchsia-500/25"
            >
              <Puzzle className="h-2.5 w-2.5 shrink-0 text-fuchsia-300" />
              <span>{toolAction.label}</span>
            </button>
          ))}
        </div>

        <div className="flex items-center gap-0.5">
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={handleCopyExcerpt}
            aria-label="Copy excerpt"
            title={copiedExcerpt ? "Copied!" : "Copy text"}
            className="inline-flex h-5 w-5 items-center justify-center rounded text-slate-400 transition hover:bg-white/10 hover:text-white"
          >
            {copiedExcerpt ? (
              <Check className="h-2.5 w-2.5 text-emerald-400" />
            ) : (
              <Copy className="h-2.5 w-2.5" />
            )}
          </button>
          {onToggleFlag && (
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={onToggleFlag}
              aria-label={isFlagged ? "Remove flag" : "Flag excerpt"}
              title={isFlagged ? "Remove flag" : "Flag for later (no AI call)"}
              className={`inline-flex h-5 w-5 items-center justify-center rounded transition ${
                isFlagged
                  ? "bg-amber-500/20 text-amber-300 hover:bg-amber-500/30"
                  : "text-slate-400 hover:bg-white/10 hover:text-amber-200"
              }`}
            >
              <Flag
                className={`h-2.5 w-2.5 ${isFlagged ? "fill-amber-400/35" : ""}`}
              />
            </button>
          )}
          {onReportMishear && (
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={onReportMishear}
              aria-label="Report excerpt as misheard"
              title="Report as misheard"
              className="inline-flex h-5 w-5 items-center justify-center rounded text-slate-400 transition hover:bg-rose-500/20 hover:text-rose-200"
            >
              <Bug className="h-2.5 w-2.5" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
});

const LiveCountdownText = memo(function LiveCountdownText({
  endsAtMs,
}: {
  endsAtMs: number;
}) {
  const [remSecs, setRemSecs] = useState(() =>
    Math.max(0, Math.ceil((endsAtMs - Date.now()) / 1000))
  );

  useEffect(() => {
    const update = () =>
      setRemSecs(Math.max(0, Math.ceil((endsAtMs - Date.now()) / 1000)));
    update();
    const id = window.setInterval(update, 1000);
    return () => window.clearInterval(id);
  }, [endsAtMs]);

  return <>{formatCountdown(remSecs)}</>;
});

export interface TimedRecordingPopoverProps {
  timerEndsAtMs: number | null;
  pausedRemainingMs?: number | null;
  includePageContext: boolean;
  capturedContextsCount: number;
  savingTranscript: boolean;
  customMinutesDraft: string;
  onCustomMinutesDraftChange: (v: string) => void;
  onToggleIncludePageContext: () => void;
  onStartTimedRecording: (minutes: number) => void;
  onFinishTimedRecording: () => void;
  onCancelTimedRecording: () => void;
}

export const TimedRecordingPopover = memo(function TimedRecordingPopover({
  timerEndsAtMs,
  pausedRemainingMs = null,
  includePageContext,
  capturedContextsCount,
  savingTranscript,
  customMinutesDraft,
  onCustomMinutesDraftChange,
  onToggleIncludePageContext,
  onStartTimedRecording,
  onFinishTimedRecording,
  onCancelTimedRecording,
}: TimedRecordingPopoverProps) {
  return (
    <div className="mt-1.5 space-y-1.5 rounded-lg border border-sky-400/30 bg-slate-900/90 px-2 py-1.5 text-[10px]">
      {timerEndsAtMs !== null || pausedRemainingMs !== null ? (
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-1.5 text-amber-100">
            <Timer className="h-3 w-3 shrink-0 text-amber-300" />
            <span className="truncate">
              {timerEndsAtMs !== null ? (
                <>
                  Auto-saves in{" "}
                  <strong className="font-mono tabular-nums">
                    <LiveCountdownText endsAtMs={timerEndsAtMs} />
                  </strong>
                </>
              ) : (
                <>
                  Paused ·{" "}
                  <strong className="font-mono tabular-nums">
                    {formatCountdown(Math.ceil((pausedRemainingMs ?? 0) / 1000))}
                  </strong>{" "}
                  left
                </>
              )}
              {includePageContext && (
                <span className="text-slate-400">
                  {" "}
                  · {capturedContextsCount}{" "}
                  {capturedContextsCount === 1 ? "page" : "pages"}
                </span>
              )}
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-1">
            <button
              type="button"
              disabled={savingTranscript}
              onMouseDown={(e) => e.preventDefault()}
              onClick={onFinishTimedRecording}
              className="inline-flex items-center gap-1 rounded border border-emerald-400/45 bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-medium text-emerald-100 transition hover:bg-emerald-500/30 disabled:opacity-50"
            >
              <Square className="h-2 w-2 fill-current" />
              <span>Save &amp; Stop</span>
            </button>
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={onCancelTimedRecording}
              className="rounded px-1.5 py-0.5 text-[10px] text-slate-400 transition hover:bg-white/10 hover:text-slate-200"
            >
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <>
          <div className="flex items-center justify-between gap-2">
            <span className="font-medium text-slate-200">
              Timed recording &amp; auto-save
            </span>
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={onToggleIncludePageContext}
              aria-pressed={includePageContext}
              className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[9.5px] font-medium transition ${
                includePageContext
                  ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-200"
                  : "border-white/10 bg-white/[0.04] text-slate-400 hover:text-slate-200"
              }`}
              title="Capture active page URL, title, and on-screen text snapshots alongside the transcript"
            >
              <Globe className="h-2.5 w-2.5" />
              <span>Page context {includePageContext ? "ON" : "OFF"}</span>
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-1">
            {TIMED_RECORD_PRESETS_MIN.map((mins) => (
              <button
                key={mins}
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => onStartTimedRecording(mins)}
                className="rounded border border-white/12 bg-white/[0.05] px-1.5 py-0.5 font-mono text-[10px] font-medium text-slate-200 transition hover:border-sky-400/45 hover:bg-sky-500/20 hover:text-sky-100"
              >
                {mins}m
              </button>
            ))}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                const parsed = Number(customMinutesDraft);
                if (Number.isFinite(parsed) && parsed > 0) {
                  onStartTimedRecording(parsed);
                }
              }}
              className="ml-auto flex items-center gap-1"
            >
              <input
                type="number"
                min={0.5}
                max={180}
                step="any"
                value={customMinutesDraft}
                onChange={(e) => onCustomMinutesDraftChange(e.target.value)}
                placeholder="min"
                aria-label="Custom recording duration in minutes"
                className="w-12 rounded border border-white/12 bg-slate-950/90 px-1.5 py-0.5 font-mono text-[10px] text-slate-100 placeholder:text-slate-500 focus:border-sky-400/50 focus:outline-none"
              />
              <button
                type="submit"
                disabled={
                  !customMinutesDraft.trim() ||
                  !(Number(customMinutesDraft) > 0)
                }
                className="rounded border border-sky-400/40 bg-sky-500/18 px-1.5 py-0.5 text-[10px] font-medium text-sky-100 transition hover:bg-sky-500/30 disabled:opacity-40"
              >
                Start
              </button>
            </form>
          </div>
        </>
      )}
    </div>
  );
});

export interface WordFixComposerProps {
  target: WordFixTarget;
  draft: string;
  saving: boolean;
  inputRef: RefObject<HTMLInputElement | null>;
  onDraftChange: (v: string) => void;
  onCancel: () => void;
  onSubmit: (flagOnly: boolean) => void;
}

export const WordFixComposer = memo(function WordFixComposer({
  target,
  draft,
  saving,
  inputRef,
  onDraftChange,
  onCancel,
  onSubmit,
}: WordFixComposerProps) {
  useEffect(() => {
    inputRef.current?.focus();
    inputRef.current?.select();
  }, [inputRef, target]);

  return (
    <div
      data-testid="record-word-fix-composer"
      className={`mt-1.5 space-y-1 rounded-lg border px-2 py-1.5 ${
        target.mode === "flag"
          ? "border-amber-400/35 bg-amber-500/[0.08]"
          : "border-emerald-400/35 bg-emerald-500/[0.08]"
      }`}
    >
      <div
        className={`flex items-center justify-between gap-1.5 text-[10px] ${
          target.mode === "flag" ? "text-amber-200/90" : "text-emerald-200/90"
        }`}
      >
        <span className="truncate">
          {target.mode === "flag"
            ? `Heard: “${target.excerpt}” → what word was actually said?`
            : `Heard: “${target.excerpt}” → fix & save audio clip`}
        </span>
        <button
          type="button"
          onMouseDown={(e) => e.preventDefault()}
          onClick={onCancel}
          aria-label="Cancel word fix"
          className="rounded p-0.5 text-slate-400 hover:bg-white/10 hover:text-slate-100"
        >
          <X className="h-3 w-3" />
        </button>
      </div>
      <div className="flex items-center gap-1.5">
        <input
          ref={inputRef}
          type="text"
          value={draft}
          disabled={saving}
          aria-label="Corrected word or phrase"
          placeholder={
            target.mode === "flag"
              ? "Type what was actually said (optional — Enter to save)..."
              : "Type correct word or phrase..."
          }
          onChange={(e) => onDraftChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              onSubmit(false);
            } else if (e.key === "Escape") {
              e.preventDefault();
              e.stopPropagation();
              onCancel();
            }
          }}
          className="min-w-0 flex-1 rounded border border-white/12 bg-slate-950/90 px-2 py-0.5 text-[11px] text-slate-100 placeholder:text-slate-500 focus:border-emerald-400/55 focus:outline-none"
        />
        <button
          type="button"
          disabled={saving}
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => onSubmit(true)}
          title="Bookmark & save audio clip now without editing text yet"
          className="shrink-0 rounded border border-amber-400/40 bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-100 hover:bg-amber-500/25 disabled:opacity-50"
        >
          Flag Only
        </button>
        <button
          type="button"
          disabled={saving || (target.mode === "fix" && !draft.trim())}
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => onSubmit(false)}
          className="shrink-0 rounded border border-emerald-400/45 bg-emerald-500/22 px-2 py-0.5 text-[10px] font-medium text-emerald-100 hover:bg-emerald-500/32 disabled:opacity-50"
        >
          {saving ? "Saving..." : draft.trim() ? "Save Fix" : "Save Flag"}
        </button>
      </div>
    </div>
  );
});

export interface MishearReportComposerProps {
  excerpt: string | null;
  note: string;
  saving: boolean;
  error: string | null;
  excerptInputRef: RefObject<HTMLInputElement | null>;
  noteInputRef: RefObject<HTMLInputElement | null>;
  onExcerptChange: (v: string) => void;
  onNoteChange: (v: string) => void;
  onCancel: () => void;
  onSubmit: () => void;
  onSpeakNote: () => void;
}

export const MishearReportComposer = memo(function MishearReportComposer({
  excerpt,
  note,
  saving,
  error,
  excerptInputRef,
  noteInputRef,
  onExcerptChange,
  onNoteChange,
  onCancel,
  onSubmit,
  onSpeakNote,
}: MishearReportComposerProps) {
  // Focus on mount so first lazy <Suspense> load still focuses the right input
  // and keeps Enter/Escape keyboard shortcuts working immediately.
  useEffect(() => {
    if (excerpt && excerpt.trim().length > 0) {
      noteInputRef.current?.focus();
    } else {
      excerptInputRef.current?.focus();
    }
    // Only focus when the composer opens, not on every keystroke in excerpt.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div
      data-testid="record-mishear-composer"
      className="mt-1.5 space-y-1 rounded-lg border border-amber-400/35 bg-amber-500/[0.08] px-2 py-1.5"
    >
      <div className="flex items-center gap-1.5">
        <span className="shrink-0 text-[10px] font-medium text-amber-200/85">
          Misheard:
        </span>
        <input
          ref={excerptInputRef}
          type="text"
          value={excerpt ?? ""}
          disabled={saving}
          aria-label="Misheard word or phrase"
          onChange={(e) => onExcerptChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              onSubmit();
            } else if (e.key === "Escape") {
              e.preventDefault();
              e.stopPropagation();
              onCancel();
            }
          }}
          placeholder="Word or phrase that was misheard (optional)"
          className="min-w-0 flex-1 rounded border border-white/10 bg-slate-950/75 px-1.5 py-0.5 text-[11px] text-amber-100 placeholder:text-slate-500 focus:border-amber-400/50 focus:outline-none"
        />
      </div>
      <div className="flex items-center gap-1.5">
        <input
          ref={noteInputRef}
          type="text"
          value={note}
          disabled={saving}
          aria-label="What was actually said"
          onChange={(e) => onNoteChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              onSubmit();
            } else if (e.key === "Escape") {
              e.preventDefault();
              e.stopPropagation();
              onCancel();
            }
          }}
          placeholder="What was actually said? (optional — Enter to save)"
          className="min-w-0 flex-1 bg-transparent text-[11px] text-white placeholder:text-slate-400 focus:outline-none"
        />
        <button
          type="button"
          disabled={saving}
          onMouseDown={(e) => e.preventDefault()}
          onClick={onSpeakNote}
          aria-label="Speak mishear note"
          title="Tap to speak your mishear note (auto-stops when you finish talking)"
          className="inline-flex items-center gap-0.5 rounded border border-amber-400/35 bg-amber-500/12 px-1.5 py-0.5 text-[10px] font-medium text-amber-100 transition hover:bg-amber-500/25 disabled:opacity-50"
        >
          <Mic className="h-2.5 w-2.5" />
          <span>Speak</span>
        </button>
        <button
          type="button"
          onMouseDown={(e) => e.preventDefault()}
          onClick={onCancel}
          className="rounded px-1.5 py-0.5 text-[10px] text-slate-400 hover:bg-white/10 hover:text-slate-200"
        >
          Cancel
        </button>
        <button
          type="button"
          disabled={saving}
          onMouseDown={(e) => e.preventDefault()}
          onClick={onSubmit}
          className="rounded border border-amber-400/45 bg-amber-500/20 px-2 py-0.5 text-[10px] font-medium text-amber-100 hover:bg-amber-500/30 disabled:opacity-50"
        >
          {saving ? "Saving..." : "Save"}
        </button>
      </div>
      {error && (
        <div className="truncate text-[10px] text-rose-300" title={error}>
          {error}
        </div>
      )}
    </div>
  );
});

export interface SpeakerRenameMergeEditorProps {
  editingSpeaker: RemoteSpeakerSummary;
  remoteSpeakers: RemoteSpeakerSummary[];
  speakerNameDraft: string;
  speakerSaving: boolean;
  speakerError: string | null;
  onNameDraftChange: (v: string) => void;
  onSubmit: (e: FormEvent) => void;
  onMergeInto: (targetId: string) => void;
  onClose: () => void;
}

export const SpeakerRenameMergeEditor = memo(function SpeakerRenameMergeEditor({
  editingSpeaker,
  remoteSpeakers,
  speakerNameDraft,
  speakerSaving,
  speakerError,
  onNameDraftChange,
  onSubmit,
  onMergeInto,
  onClose,
}: SpeakerRenameMergeEditorProps) {
  const otherSpeakers = remoteSpeakers.filter((s) => s.id !== editingSpeaker.id);
  return (
    <div className="mt-1.5 rounded-lg border border-sky-400/35 bg-slate-900/95 p-1.5 text-[10.5px]">
      <form onSubmit={onSubmit} className="flex items-center gap-1.5">
        <span
          className={`shrink-0 rounded px-1 py-[1px] text-[9px] font-semibold ${remoteBadgeClasses(
            editingSpeaker.color
          )}`}
        >
          {editingSpeaker.label}
        </span>
        <input
          type="text"
          autoFocus
          maxLength={40}
          value={speakerNameDraft}
          onChange={(e) => onNameDraftChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Escape") {
              e.stopPropagation();
              onClose();
            }
          }}
          placeholder="Name speaker (saved for future calls)…"
          className="min-w-0 flex-1 rounded border border-white/15 bg-slate-950/90 px-1.5 py-0.5 text-[10.5px] text-slate-100 placeholder-slate-500 outline-none focus:border-sky-400/60"
        />
        <button
          type="submit"
          disabled={speakerSaving || !speakerNameDraft.trim()}
          className="shrink-0 rounded border border-sky-400/45 bg-sky-500/20 px-1.5 py-0.5 text-[10px] font-medium text-sky-100 transition hover:bg-sky-500/30 disabled:opacity-40"
        >
          Save
        </button>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close speaker editor"
          className="rounded p-0.5 text-slate-400 transition hover:bg-white/10 hover:text-white"
        >
          <X className="h-3 w-3" />
        </button>
      </form>
      {speakerError && (
        <div
          className="mt-1 truncate text-[9.5px] text-rose-300"
          title={speakerError}
        >
          {speakerError}
        </div>
      )}
      {otherSpeakers.length > 0 && (
        <div className="mt-1.5 flex flex-wrap items-center gap-1 border-t border-white/10 pt-1 text-[9.5px] text-slate-400">
          <span>Merge into:</span>
          {otherSpeakers.map((other) => (
            <button
              key={other.id}
              type="button"
              disabled={speakerSaving}
              onClick={() => onMergeInto(other.id)}
              className={`rounded px-1.5 py-[1px] font-semibold transition ${remoteBadgeClasses(
                other.color
              )}`}
              title={`Combine ${editingSpeaker.label} into ${other.label}`}
            >
              {other.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
});
