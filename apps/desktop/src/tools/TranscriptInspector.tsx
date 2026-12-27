import { lazy, memo, Suspense, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  BookOpen,
  Check,
  Copy,
  HelpCircle,
  Loader2,
  MessageSquareText,
  RefreshCw,
  Scale,
  Send,
  ShieldAlert,
  Sparkles,
  Square,
  X,
  Zap,
} from "lucide-react";
import { AudioLevelBars } from "./AudioLevelBars";
import { formatShortTime, useTransientFlag } from "../lib/hooks";
import type { CallInspectLens, HudCard } from "../types";

const LazyMarkdownContent = lazy(() => import("../cards/MarkdownContent"));

const INSPECTOR_CALL_SCALES = [0.5, 1.0, 0.7] as const;

export interface ActiveTranscriptInspect {
  segmentId: string;
  excerpt: string;
  speaker: "user" | "system";
  speakerId?: string | null;
  speakerLabel?: string | null;
  speakerColor?: number | null;
  timestamp?: string;
  isPhrase?: boolean;
  lens: CallInspectLens;
  cardId: string | null;
  customQuestion?: string | null;
  error?: string | null;
}

const REMOTE_BADGE_COLORS = [
  "bg-emerald-500/20 text-emerald-300",
  "bg-amber-500/20 text-amber-300",
  "bg-violet-500/20 text-violet-300",
  "bg-rose-500/20 text-rose-300",
  "bg-cyan-500/20 text-cyan-300",
  "bg-orange-500/20 text-orange-300",
] as const;

interface Props {
  inspect: ActiveTranscriptInspect;
  card: HudCard | null;
  cachedLenses: Set<CallInspectLens>;
  callAgentStreaming: boolean;
  latestLiveLine: string | null;
  onSelectLens: (lens: CallInspectLens) => void;
  onRegenerate: () => void;
  onAskCustom: (question: string) => void;
  onCancelStream: () => void;
  onCopy: (text: string) => void | boolean | Promise<void | boolean>;
  onClose: () => void;
}

const LENS_TABS: Array<{
  id: Exclude<CallInspectLens, "custom">;
  label: string;
  icon: typeof BookOpen;
}> = [
  { id: "define", label: "Define", icon: Zap },
  { id: "explain", label: "Explain", icon: BookOpen },
  { id: "critique", label: "Critique", icon: Scale },
  { id: "reply", label: "Reply", icon: MessageSquareText },
  { id: "questions", label: "Questions", icon: HelpCircle },
  { id: "risks", label: "Risks", icon: ShieldAlert },
];

function loadingLabelForLens(lens: CallInspectLens): string {
  switch (lens) {
    case "define":
      return "Quick-defining term in conversation context...";
    case "critique":
      return "Critiquing this part with transcript & screen context...";
    case "reply":
      return "Drafting response options with transcript & screen context...";
    case "questions":
      return "Generating sharp follow-up questions...";
    case "risks":
      return "Checking assumptions, risks & edge cases...";
    case "custom":
      return "Answering your question with transcript & screen context...";
    default:
      return "Reading transcript context & screen to explain this part...";
  }
}

export const TranscriptInspector = memo(function TranscriptInspector({
  inspect,
  card,
  cachedLenses,
  callAgentStreaming,
  latestLiveLine,
  onSelectLens,
  onRegenerate,
  onAskCustom,
  onCancelStream,
  onCopy,
  onClose,
}: Props) {
  const [copied, triggerCopied, clearCopied] = useTransientFlag(1400);
  const [followUp, setFollowUp] = useState("");
  const bodyRef = useRef<HTMLDivElement | null>(null);

  const isPending = !card && !inspect.error;
  const isStreaming = card?.status === "streaming";
  const isWorking = isPending || isStreaming;
  const isThem = inspect.speaker === "system";
  const timeLabel = formatShortTime(inspect.timestamp);

  // Reset scroll, follow-up draft, and copied badge when switching segment or lens
  useEffect(() => {
    if (bodyRef.current) {
      bodyRef.current.scrollTop = 0;
    }
    clearCopied();
  }, [inspect.segmentId, inspect.lens, inspect.cardId, clearCopied]);

  useEffect(() => {
    setFollowUp("");
  }, [inspect.segmentId]);

  const handleCopy = async () => {
    if (!card?.markdown) return;
    try {
      const result = await onCopy(card.markdown);
      if (result === false) return;
      triggerCopied();
    } catch {
      // Caller notifies on error; avoid flashing a false-positive copied checkmark.
    }
  };

  const handleSubmitFollowUp = (e: React.FormEvent) => {
    e.preventDefault();
    const q = followUp.trim();
    if (!q) return;
    setFollowUp("");
    onAskCustom(q);
  };

  return (
    <section
      aria-label="Transcript Deep-Dive Reader"
      className="absolute inset-0 z-30 flex flex-col bg-[#0b1019]"
    >
      {/* Slim Live-Call Status Strip so user never loses sight of the ongoing call */}
      <div className="flex items-center justify-between gap-2 border-b border-emerald-400/15 bg-emerald-950/30 px-3 py-1.5">
        <button
          type="button"
          onClick={onClose}
          className="inline-flex shrink-0 items-center gap-1 rounded-md border border-white/10 bg-white/[0.05] px-2 py-0.5 text-[10.5px] font-medium text-slate-200 transition hover:bg-white/10 hover:text-white"
          title="Back to Record Feed (Esc)"
        >
          <ArrowLeft className="h-3 w-3" />
          <span>Back to recording</span>
        </button>

        <div className="flex min-w-0 flex-1 items-center gap-1.5">
          <span className="h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-emerald-400 shadow-[0_0_6px_#34d399]" />
          <AudioLevelBars
            channel="call"
            scales={INSPECTOR_CALL_SCALES}
            gain={4.6}
            minRatio={0.22}
            className="flex h-2.5 shrink-0 items-end gap-[1.5px]"
            barClassName="w-[1.5px] rounded-full bg-emerald-300/80 transition-transform duration-100"
          />
          <span className="truncate text-[10px] text-emerald-100/80">
            {latestLiveLine ? latestLiveLine : "Listening in background"}
          </span>
        </div>

        {callAgentStreaming && (
          <span className="inline-flex shrink-0 items-center gap-1 rounded-full border border-sky-400/30 bg-sky-500/15 px-1.5 py-[1px] text-[9.5px] font-medium text-sky-200">
            <Loader2 className="h-2.5 w-2.5 animate-spin" />
            <span>Agent</span>
          </span>
        )}
      </div>

      {/* Pop-Up Header & Quoted Transcript Excerpt */}
      <div className="border-b border-white/10 bg-[#101725] px-3.5 py-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Sparkles className="h-3.5 w-3.5 text-sky-400" />
            <span className="text-[11.5px] font-semibold tracking-tight text-slate-100">
              Deep-Dive Reader
            </span>
            <span
              className={`rounded px-1.5 py-[1px] text-[9.5px] font-semibold ${
                isThem
                  ? REMOTE_BADGE_COLORS[
                      Math.abs(inspect.speakerColor ?? 0) %
                        REMOTE_BADGE_COLORS.length
                    ]
                  : "bg-sky-500/20 text-sky-300"
              }`}
            >
              {inspect.speakerLabel?.trim() || (isThem ? "Them" : "You")}
            </span>
            {inspect.isPhrase && (
              <span className="rounded bg-violet-500/20 px-1.5 py-[1px] text-[9.5px] font-medium text-violet-200">
                Phrase
              </span>
            )}
            {timeLabel && (
              <span className="font-mono text-[10px] text-slate-500">
                {timeLabel}
              </span>
            )}
          </div>

          <div className="flex items-center gap-0.5">
            {card?.markdown && !isWorking && (
              <button
                type="button"
                onClick={handleCopy}
                aria-label="Copy deep dive"
                title="Copy deep dive"
                className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-white"
              >
                {copied ? (
                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
              </button>
            )}
            {isWorking ? (
              <button
                type="button"
                onClick={onCancelStream}
                aria-label="Stop generating"
                title="Stop generating"
                className="rounded-md p-1 text-rose-300 transition hover:bg-rose-500/20"
              >
                <Square className="h-3 w-3 fill-current" />
              </button>
            ) : (
              <button
                type="button"
                onClick={onRegenerate}
                aria-label="Regenerate deep dive"
                title="Regenerate with fresh screen & transcript context"
                className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-white"
              >
                <RefreshCw className="h-3.5 w-3.5" />
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close deep-dive reader"
              title="Close (Esc)"
              className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-white"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Highlighted Transcript Excerpt */}
        <blockquote
          className={`mt-2 rounded-lg border-l-2 px-2.5 py-1.5 text-[11.5px] leading-snug text-slate-200 select-text ${
            isThem
              ? "border-emerald-400/70 bg-emerald-500/[0.06]"
              : "border-sky-400/70 bg-sky-500/[0.06]"
          }`}
        >
          “{inspect.excerpt}”
        </blockquote>

        {/* Lens Tabs */}
        <div className="mt-2.5 grid grid-cols-6 gap-1">
          {LENS_TABS.map((tab) => {
            const Icon = tab.icon;
            const active = inspect.lens === tab.id;
            const isCached = cachedLenses.has(tab.id);
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onSelectLens(tab.id)}
                className={`relative inline-flex items-center justify-center gap-1 rounded-lg border px-1 py-1 text-[10px] font-medium transition ${
                  active
                    ? "border-sky-400/50 bg-sky-500/20 text-sky-100 shadow-[0_0_12px_rgba(56,189,248,0.12)]"
                    : "border-white/8 bg-white/[0.03] text-slate-300 hover:border-white/15 hover:bg-white/[0.07] hover:text-white"
                }`}
              >
                <Icon className="h-3 w-3 shrink-0" />
                <span className="truncate">{tab.label}</span>
                {isCached && !active && (
                  <span
                    className="h-1.5 w-1.5 shrink-0 rounded-full bg-sky-400/75"
                    title="Ready instantly"
                  />
                )}
              </button>
            );
          })}
        </div>

        {inspect.lens === "custom" && inspect.customQuestion && (
          <div className="mt-2 flex items-center gap-1.5 rounded-lg border border-violet-400/30 bg-violet-500/12 px-2.5 py-1 text-[10.5px] text-violet-100">
            <Sparkles className="h-3 w-3 shrink-0 text-violet-300" />
            <span className="truncate font-medium">
              {inspect.customQuestion}
            </span>
          </div>
        )}
      </div>

      {/* Scrollable Deep-Dive Markdown Content */}
      <div
        ref={bodyRef}
        className="hud-scroll flex-1 overflow-y-auto px-4 py-3 select-text"
      >
        {inspect.error || card?.status === "error" ? (
          <div className="space-y-2.5 rounded-xl border border-rose-500/35 bg-rose-950/35 p-3 text-[12px] text-rose-100">
            <div className="flex items-center gap-1.5 font-medium text-rose-200">
              <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
              <span>Could not load deep dive</span>
            </div>
            <p className="text-[11.5px] leading-relaxed text-rose-200/85 break-words">
              {inspect.error || card?.markdown || "Request failed."}
            </p>
            <button
              type="button"
              onClick={onRegenerate}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-400/40 bg-rose-500/20 px-2.5 py-1 text-[11px] font-medium text-rose-100 transition hover:bg-rose-500/30"
            >
              <RefreshCw className="h-3 w-3" />
              <span>Retry</span>
            </button>
          </div>
        ) : !card || (isStreaming && !card.markdown.trim()) ? (
          <div className="flex items-center gap-2 py-4 text-[12px] text-sky-200/90">
            <Loader2 className="h-4 w-4 animate-spin text-sky-400" />
            <span>{loadingLabelForLens(inspect.lens)}</span>
          </div>
        ) : !card.markdown.trim() ? (
          <div className="space-y-2.5 rounded-xl border border-white/10 bg-white/[0.03] p-3 text-[12px] text-slate-300">
            <p className="text-[11.5px] leading-relaxed text-slate-400">
              Generation stopped before any response was produced.
            </p>
            <button
              type="button"
              onClick={onRegenerate}
              className="inline-flex items-center gap-1.5 rounded-lg border border-sky-400/35 bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-100 transition hover:bg-sky-500/25"
            >
              <RefreshCw className="h-3 w-3" />
              <span>Retry</span>
            </button>
          </div>
        ) : (
          <div className="hud-markdown text-[12.5px] leading-relaxed text-slate-100">
            <Suspense
              fallback={<p className="whitespace-pre-wrap">{card.markdown}</p>}
            >
              <LazyMarkdownContent
                markdown={card.markdown}
                streaming={Boolean(isStreaming)}
              />
            </Suspense>
            {isStreaming && (
              <span className="inline-block h-3.5 w-1.5 animate-pulse rounded-sm bg-sky-400 align-middle" />
            )}
          </div>
        )}
      </div>

      {/* Follow-Up Question Input */}
      <form
        onSubmit={handleSubmitFollowUp}
        className="border-t border-white/10 bg-[#0f1522] px-3 py-2"
      >
        <div className="flex items-center gap-1.5 rounded-xl border border-white/12 bg-slate-950/75 px-2.5 py-1.5 focus-within:border-sky-400/50">
          <input
            type="text"
            value={followUp}
            onChange={(e) => setFollowUp(e.target.value)}
            placeholder="Ask more about this part of the recording..."
            className="min-w-0 flex-1 select-text bg-transparent text-[11.5px] text-slate-100 placeholder:text-slate-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={!followUp.trim()}
            aria-label="Ask about this excerpt"
            className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-sky-500/20 text-sky-200 transition hover:bg-sky-500/35 disabled:opacity-35"
          >
            <Send className="h-3 w-3" />
          </button>
        </div>
      </form>
    </section>
  );
});

export default TranscriptInspector;
