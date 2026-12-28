import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  Eye,
  FastForward,
  Flame,
  Info,
  MessageSquare,
  Send,
  X,
} from "lucide-react";
import type {
  AttentionPriority,
  AttentionQueueSnapshot,
  AttentionReplyResult,
} from "../types";

interface AttentionQueueStripProps {
  snapshot: AttentionQueueSnapshot;
  isFocusedOnOrca?: boolean;
  onToggleFlowAutoAdvance?: (enabled: boolean) => Promise<void> | void;
  onWatchOrca?: () => Promise<void> | void;
  onOpenQueue?: () => void;
  onFocusItem: (id: string) => Promise<void> | void;
  onReplyItem: (
    id: string,
    text: string
  ) => Promise<AttentionReplyResult | void>;
  onSnoozeItem: (id: string) => Promise<void> | void;
  onDismissItem: (id: string) => Promise<void> | void;
}

const PRIORITY_META: Record<
  AttentionPriority,
  {
    label: string;
    badgeClass: string;
    borderClass: string;
    Icon: React.ComponentType<{ className?: string }>;
  }
> = {
  blocked: {
    label: "Blocked",
    badgeClass: "bg-amber-500/20 text-amber-200 border-amber-400/35",
    borderClass: "border-amber-400/35 bg-amber-500/[0.06]",
    Icon: AlertTriangle,
  },
  urgent: {
    label: "Urgent",
    badgeClass: "bg-rose-500/20 text-rose-200 border-rose-400/35",
    borderClass: "border-rose-400/35 bg-rose-500/[0.06]",
    Icon: Flame,
  },
  ready: {
    label: "Ready",
    badgeClass: "bg-emerald-500/20 text-emerald-200 border-emerald-400/35",
    borderClass: "border-emerald-400/30 bg-emerald-500/[0.05]",
    Icon: CheckCircle2,
  },
  info: {
    label: "Info",
    badgeClass: "bg-sky-500/15 text-sky-200 border-sky-400/30",
    borderClass: "border-white/15 bg-white/[0.04]",
    Icon: Info,
  },
};

export const AttentionQueueStrip: React.FC<AttentionQueueStripProps> = ({
  snapshot,
  isFocusedOnOrca = false,
  onToggleFlowAutoAdvance,
  onWatchOrca,
  onOpenQueue,
  onFocusItem,
  onReplyItem,
  onSnoozeItem,
  onDismissItem,
}) => {
  const { items, activeWatches } = snapshot;
  const flowEnabled = snapshot.flowAutoAdvance ?? true;
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [replyOpen, setReplyOpen] = useState(false);
  const [replyText, setReplyText] = useState("");
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);

  const clampedIndex =
    items.length === 0 ? 0 : Math.min(selectedIndex, items.length - 1);
  const current = items[clampedIndex] ?? null;

  useEffect(() => {
    if (selectedIndex >= items.length && items.length > 0) {
      setSelectedIndex(items.length - 1);
    }
  }, [items.length, selectedIndex]);

  useEffect(() => {
    setReplyOpen(false);
    setReplyText("");
    setFeedback(null);
  }, [current?.id]);

  if (items.length === 0 && activeWatches === 0 && !isFocusedOnOrca) {
    return null;
  }

  const handleWatch = async () => {
    if (!onWatchOrca || busyAction) return;
    setBusyAction("watch");
    setFeedback(null);
    try {
      await onWatchOrca();
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  if (!current) {
    return (
      <div
        data-testid="attention-watch-bar"
        className="mx-3 mt-1.5 mb-0.5 flex items-center justify-between gap-2 rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-1.5 text-[11px] text-zinc-300"
      >
        <div className="flex min-w-0 items-center gap-1.5">
          <Eye className="h-3.5 w-3.5 shrink-0 text-emerald-300/80" />
          <span className="truncate">
            {activeWatches > 0
              ? `Watching ${activeWatches} ${activeWatches === 1 ? "thread" : "threads"} for completion…`
              : "Orca thread active"}
          </span>
        </div>
        {isFocusedOnOrca && onWatchOrca && (
          <button
            type="button"
            disabled={busyAction !== null}
            onClick={handleWatch}
            className="shrink-0 rounded-md border border-white/15 bg-white/[0.07] px-2 py-0.5 text-[10px] font-medium text-zinc-100 transition hover:bg-white/[0.14] disabled:opacity-50"
          >
            {busyAction === "watch" ? "Arming…" : "Watch thread"}
          </button>
        )}
        {feedback && (
          <span className="truncate text-[10px] text-rose-300">{feedback}</span>
        )}
      </div>
    );
  }

  const meta = PRIORITY_META[current.priority] ?? PRIORITY_META.ready;
  const PriorityIcon = meta.Icon;

  const handleJump = async () => {
    if (busyAction) return;
    setBusyAction("focus");
    setFeedback(null);
    try {
      await onFocusItem(current.id);
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleSendReply = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const trimmed = replyText.trim();
    if (!trimmed || busyAction) return;
    setBusyAction("reply");
    setFeedback(null);
    try {
      const res = await onReplyItem(current.id, trimmed);
      if (res && res.blocked) {
        setFeedback(res.message);
        setReplyOpen(false);
      } else {
        setReplyText("");
        setReplyOpen(false);
      }
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleSnooze = async () => {
    if (busyAction) return;
    setBusyAction("snooze");
    try {
      await onSnoozeItem(current.id);
    } finally {
      setBusyAction(null);
    }
  };

  const handleDismiss = async () => {
    if (busyAction) return;
    setBusyAction("dismiss");
    try {
      await onDismissItem(current.id);
    } finally {
      setBusyAction(null);
    }
  };

  return (
    <section
      data-testid="attention-queue-strip"
      aria-label="Attention Queue"
      className={`mx-3 mt-1.5 mb-0.5 rounded-xl border px-3 py-2 shadow-sm backdrop-blur-md transition-colors ${meta.borderClass}`}
    >
      {/* Header row */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          <span
            className={`inline-flex items-center gap-1 rounded-full border px-1.5 py-0.5 text-[10px] font-semibold leading-none ${meta.badgeClass}`}
          >
            <PriorityIcon className="h-2.5 w-2.5" />
            {meta.label}
          </span>
          <span className="inline-flex items-center rounded-full border border-white/12 bg-white/[0.06] px-1.5 py-0.5 text-[10px] font-medium leading-none text-zinc-200">
            {current.sourceLabel}
          </span>
          <span className="truncate text-[10px] text-zinc-400">
            {current.reason}
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          {activeWatches > 0 && (
            <span
              title={`Watching ${activeWatches} background thread(s)`}
              className="inline-flex items-center gap-0.5 rounded-full bg-white/[0.06] px-1.5 py-0.5 text-[10px] text-zinc-300"
            >
              <Eye className="h-2.5 w-2.5 text-emerald-300" />
              {activeWatches}
            </span>
          )}
          {isFocusedOnOrca && onWatchOrca && (
            <button
              type="button"
              onClick={handleWatch}
              disabled={busyAction !== null}
              title="Watch current Orca thread"
              className="rounded-md border border-white/10 bg-white/[0.05] px-1.5 py-0.5 text-[10px] text-zinc-200 hover:bg-white/[0.12] disabled:opacity-50"
            >
              Watch
            </button>
          )}
          {items.length > 1 && (
            <div className="inline-flex items-center gap-0.5 rounded-md border border-white/10 bg-black/20 px-1 py-0.5 text-[10px] text-zinc-300">
              <button
                type="button"
                aria-label="Previous attention item"
                onClick={() =>
                  setSelectedIndex((idx) => (idx - 1 + items.length) % items.length)
                }
                className="rounded p-0.5 hover:bg-white/10"
              >
                <ChevronLeft className="h-2.5 w-2.5" />
              </button>
              <span className="tabular-nums px-0.5">
                {clampedIndex + 1}/{items.length}
              </span>
              <button
                type="button"
                aria-label="Next attention item"
                onClick={() => setSelectedIndex((idx) => (idx + 1) % items.length)}
                className="rounded p-0.5 hover:bg-white/10"
              >
                <ChevronRight className="h-2.5 w-2.5" />
              </button>
            </div>
          )}
          {onToggleFlowAutoAdvance && (
            <button
              type="button"
              data-testid="attention-strip-flow-toggle"
              aria-pressed={flowEnabled}
              disabled={busyAction !== null}
              onClick={async () => {
                setBusyAction("flow");
                try {
                  await onToggleFlowAutoAdvance(!flowEnabled);
                } finally {
                  setBusyAction(null);
                }
              }}
              title="Flow Mode: auto-advance Orca to the next queued thread after you submit"
              className={`inline-flex items-center gap-0.5 rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition disabled:opacity-50 ${
                flowEnabled
                  ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-100 hover:bg-emerald-500/25"
                  : "border-white/10 bg-white/[0.04] text-zinc-400 hover:bg-white/[0.1] hover:text-zinc-200"
              }`}
            >
              <FastForward className="h-2.5 w-2.5" />
              Auto-next
            </button>
          )}
          {onOpenQueue && (
            <button
              type="button"
              onClick={onOpenQueue}
              title="Open full Attention Queue backlog"
              className="rounded-md border border-white/10 bg-white/[0.05] px-1.5 py-0.5 text-[10px] font-medium text-zinc-200 transition hover:bg-white/[0.12]"
            >
              Queue
            </button>
          )}
          <button
            type="button"
            aria-label="Dismiss attention item"
            disabled={busyAction !== null}
            onClick={handleDismiss}
            className="rounded p-0.5 text-zinc-400 transition hover:bg-white/10 hover:text-zinc-100 disabled:opacity-50"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Content */}
      <div className="mt-1.5">
        <div className="flex items-baseline gap-1.5">
          <p className="truncate text-[12px] font-semibold text-zinc-100">
            {current.title}
          </p>
          {current.subtitle && (
            <span className="truncate text-[10px] text-zinc-400">
              {current.subtitle}
            </span>
          )}
        </div>
        {current.preview && (
          <p className="mt-0.5 line-clamp-3 whitespace-pre-wrap text-[11px] leading-snug text-zinc-300/95">
            {current.preview}
          </p>
        )}
      </div>

      {feedback && (
        <p className="mt-1.5 rounded-md border border-amber-400/25 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-200">
          {feedback}
        </p>
      )}

      {/* Optional inline reply */}
      {replyOpen && current.replyTarget && (
        <form onSubmit={handleSendReply} className="mt-2 flex items-center gap-1.5">
          <input
            type="text"
            value={replyText}
            onChange={(e) => setReplyText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                setReplyOpen(false);
              }
            }}
            placeholder="Send quick follow-up…"
            autoFocus
            className="min-w-0 flex-1 rounded-md border border-white/15 bg-black/35 px-2 py-1 text-[11px] text-zinc-100 placeholder:text-zinc-500 focus:border-emerald-400/50 focus:outline-none"
          />
          <button
            type="submit"
            disabled={!replyText.trim() || busyAction !== null}
            className="inline-flex items-center gap-1 rounded-md bg-emerald-500/80 px-2 py-1 text-[11px] font-medium text-zinc-950 transition hover:bg-emerald-400 disabled:opacity-40"
          >
            <Send className="h-3 w-3" />
            Send
          </button>
        </form>
      )}

      {/* Action row */}
      <div className="mt-2 flex items-center gap-1.5">
        <button
          type="button"
          disabled={busyAction !== null}
          onClick={handleJump}
          className="inline-flex items-center gap-1 rounded-md bg-white/90 px-2.5 py-1 text-[11px] font-semibold text-zinc-950 transition hover:bg-white disabled:opacity-50"
        >
          <ArrowUpRight className="h-3 w-3" />
          {busyAction === "focus" ? "Jumping…" : "Jump & Talk"}
        </button>

        {current.replyTarget && (
          <button
            type="button"
            disabled={busyAction !== null}
            onClick={() => setReplyOpen((prev) => !prev)}
            className="inline-flex items-center gap-1 rounded-md border border-white/15 bg-white/[0.06] px-2 py-1 text-[11px] font-medium text-zinc-200 transition hover:bg-white/[0.14] disabled:opacity-50"
          >
            <MessageSquare className="h-3 w-3" />
            Reply
          </button>
        )}

        <button
          type="button"
          disabled={busyAction !== null}
          onClick={handleSnooze}
          title="Snooze for 15 minutes"
          className="ml-auto inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] font-medium text-zinc-300 transition hover:bg-white/[0.1] disabled:opacity-50"
        >
          <Clock className="h-3 w-3" />
          15m
        </button>
      </div>
    </section>
  );
};
