import { lazy, memo, Suspense, useEffect, useRef, useState } from "react";
import {
  ArrowUpRight,
  Check,
  Copy,
  Loader2,
  Minimize2,
  Send,
  Sparkles,
  X,
} from "lucide-react";
import { getFollowupQuestions } from "../lib/hudSurface";
import type { AnchorPillPayload } from "../types";

const LazyMarkdownContent = lazy(() => import("../cards/MarkdownContent"));

export interface AmbientSuggestionStripProps {
  variant: "compact" | "banner";
  payload: AnchorPillPayload;
  onOpen: () => void | Promise<void>;
  onDismiss: () => void;
}

/**
 * Shared clickable ambient page-suggestion bar rendered either attached to the
 * bottom of the Compact Pill (`variant="compact"`) or inline inside the
 * expanded HUD body (`variant="banner"`).
 */
export const AmbientSuggestionStrip = memo(function AmbientSuggestionStrip({
  variant,
  payload,
  onOpen,
  onDismiss,
}: AmbientSuggestionStripProps) {
  const hasCachedAnswer =
    payload.cached && payload.answerMarkdown.trim().length > 0;
  const isCompact = variant === "compact";

  return (
    <div
      data-testid={isCompact ? "compact-ambient-strip" : "expanded-ambient-banner"}
      className={
        isCompact
          ? "flex min-h-[34px] flex-1 items-center justify-between gap-2 border-t border-indigo-400/20 bg-indigo-950/35 px-2.5 py-1.5"
          : "flex items-center justify-between gap-2 rounded-xl border border-indigo-400/25 bg-indigo-500/10 px-3 py-2"
      }
    >
      <button
        type="button"
        onMouseDown={(e) => e.preventDefault()}
        onClick={() => void onOpen()}
        className={`flex min-w-0 flex-1 items-center text-left text-[11.5px] font-medium text-indigo-100 transition hover:text-white ${
          isCompact ? "gap-1.5" : "gap-2"
        }`}
        title={payload.primaryQuestion}
      >
        <Sparkles className="h-3.5 w-3.5 shrink-0 text-indigo-300" />
        <span className="truncate">{payload.primaryQuestion}</span>
        {hasCachedAnswer ? (
          <span className="shrink-0 rounded-full border border-emerald-400/35 bg-emerald-500/15 px-1.5 py-0.5 text-[9.5px] font-medium text-emerald-300">
            Ready
          </span>
        ) : isCompact && payload.secondaryQuestions.length > 0 ? (
          <span className="shrink-0 rounded-full bg-indigo-500/20 px-1.5 py-0.5 text-[9.5px] font-medium text-indigo-200">
            +{payload.secondaryQuestions.length}
          </span>
        ) : null}
      </button>
      <button
        type="button"
        onMouseDown={(e) => e.preventDefault()}
        onClick={onDismiss}
        aria-label="Dismiss page suggestion"
        className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md text-slate-400 transition hover:bg-white/10 hover:text-slate-100"
      >
        <X className="h-3 w-3" />
      </button>
    </div>
  );
});

export interface AmbientInsightCardProps {
  payload: AnchorPillPayload;
  onAsk: (
    question: string,
    lens?: "explain" | "inContext" | "custom" | "ambient"
  ) => void | Promise<void>;
  onCollapseToPill: () => void;
  onDismiss: () => void;
  onSendToHud: (question: string) => void | Promise<void>;
  onCopy?: (text: string) => void | Promise<void>;
}

export const AmbientInsightCard = memo(function AmbientInsightCard({
  payload,
  onAsk,
  onCollapseToPill,
  onDismiss,
  onSendToHud,
  onCopy,
}: AmbientInsightCardProps) {
  const [followUp, setFollowUp] = useState("");
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const chipQuestions = getFollowupQuestions(payload);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const q = followUp.trim();
    if (!q || payload.streaming) return;
    setFollowUp("");
    void onAsk(q, "custom");
  };

  const handleCopy = async () => {
    const text = payload.answerMarkdown.trim();
    if (!text) return;
    try {
      if (onCopy) {
        await onCopy(text);
      } else {
        await navigator.clipboard.writeText(text);
      }
      setCopied(true);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Ignore clipboard failures
    }
  };

  const escalationQuestion =
    followUp.trim() ||
    payload.activeQuestion.trim() ||
    payload.primaryQuestion.trim() ||
    "Explain what is on this page";

  return (
    <div
      data-testid="ambient-insight-card"
      className="rounded-2xl border border-indigo-400/30 bg-[#111625]/95 text-slate-100 shadow-lg"
    >
      {/* Header */}
      <div className="flex items-center justify-between gap-2 border-b border-indigo-400/15 px-3 py-2">
        <div className="flex min-w-0 items-center gap-1.5">
          <Sparkles className="h-3.5 w-3.5 shrink-0 text-indigo-300" />
          <span className="truncate text-[11px] font-semibold text-indigo-100">
            Page Insight
          </span>
          <span className="truncate text-[10.5px] text-slate-400">
            · {payload.contextBadge || payload.appName}
          </span>
        </div>
        <div className="flex shrink-0 items-center gap-1">
          {payload.streaming ? (
            <span className="inline-flex items-center gap-1 rounded-full border border-indigo-400/30 bg-indigo-500/15 px-1.5 py-0.5 text-[9.5px] font-medium text-indigo-200">
              <Loader2 className="h-2.5 w-2.5 animate-spin" />
              <span>Streaming</span>
            </span>
          ) : payload.cached && payload.answerMarkdown.trim().length > 0 ? (
            <span className="rounded-full border border-emerald-400/30 bg-emerald-500/15 px-1.5 py-0.5 text-[9.5px] font-medium text-emerald-300">
              Instant
            </span>
          ) : null}
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={onCollapseToPill}
            aria-label="Collapse to pill"
            title="Collapse to compact pill"
            className="inline-flex h-5 w-5 items-center justify-center rounded-md text-slate-400 transition hover:bg-white/10 hover:text-slate-100"
          >
            <Minimize2 className="h-3 w-3" />
          </button>
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={onDismiss}
            aria-label="Dismiss page insight"
            title="Dismiss"
            className="inline-flex h-5 w-5 items-center justify-center rounded-md text-slate-400 transition hover:bg-white/10 hover:text-slate-100"
          >
            <X className="h-3 w-3" />
          </button>
        </div>
      </div>

      {/* Body */}
      <div className="space-y-2 px-3 py-2.5">
        {payload.activeQuestion && (
          <div className="text-[12px] font-semibold leading-snug text-white">
            {payload.activeQuestion}
          </div>
        )}

        {payload.error ? (
          <p className="text-[11.5px] leading-relaxed text-rose-300">
            {payload.error}
          </p>
        ) : payload.answerMarkdown.trim().length > 0 ? (
          <div className="hud-markdown max-h-56 overflow-y-auto pr-1 text-[12px] leading-relaxed text-slate-200">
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
          <div className="flex items-center gap-2 py-1 text-[11.5px] text-slate-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-400" />
            <span>Reading page context…</span>
          </div>
        ) : (
          <p className="text-[11.5px] text-slate-400">
            Pick a quick question below or ask a follow-up about this page.
          </p>
        )}

        {chipQuestions.length > 0 && (
          <div className="flex flex-wrap gap-1.5 pt-0.5">
            {chipQuestions.map((q) => (
              <button
                key={q}
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => void onAsk(q, "ambient")}
                className="rounded-full border border-indigo-400/25 bg-indigo-500/10 px-2.5 py-0.5 text-left text-[10.5px] text-indigo-100 transition hover:border-indigo-400/50 hover:bg-indigo-500/20 hover:text-white"
              >
                {q}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Follow-up & Actions */}
      <div className="border-t border-white/8 px-3 py-2">
        <form onSubmit={handleSubmit} className="flex items-center gap-1.5">
          <input
            type="text"
            value={followUp}
            onChange={(e) => setFollowUp(e.target.value)}
            placeholder="Ask a follow-up about this page…"
            className="min-w-0 flex-1 rounded-lg border border-white/10 bg-slate-950/70 px-2.5 py-1 text-[11.5px] text-slate-100 placeholder-slate-500 outline-none transition focus:border-indigo-400/60"
          />
          <button
            type="submit"
            disabled={!followUp.trim() || payload.streaming}
            aria-label="Send page follow-up"
            className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-indigo-500/90 text-white transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Send className="h-3 w-3" />
          </button>
        </form>

        <div className="mt-1.5 flex items-center justify-between gap-2 text-[10.5px]">
          <div className="flex items-center gap-1.5">
            {payload.answerMarkdown.trim().length > 0 && (
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => void handleCopy()}
                className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-slate-300 transition hover:bg-white/10 hover:text-white"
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
          </div>
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => void onSendToHud(escalationQuestion)}
            className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 font-medium text-indigo-300 transition hover:bg-indigo-500/15 hover:text-indigo-200"
          >
            <span>Ask in HUD</span>
            <ArrowUpRight className="h-3 w-3" />
          </button>
        </div>
      </div>
    </div>
  );
});
