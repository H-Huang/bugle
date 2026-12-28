import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  Clock,
  Eye,
  FastForward,
  Flame,
  Inbox,
  Info,
  MessageSquare,
  Send,
  X,
} from "lucide-react";
import type {
  AttentionItem,
  AttentionPriority,
  AttentionQueueSnapshot,
  AttentionReplyResult,
} from "../types";

export interface AttentionQueueDrawerProps {
  snapshot: AttentionQueueSnapshot;
  isFocusedOnOrca?: boolean;
  onToggleFlowAutoAdvance?: (enabled: boolean) => Promise<void> | void;
  onWatchOrca?: () => Promise<void> | void;
  onFocusItem: (id: string) => Promise<void> | void;
  onReplyItem: (
    id: string,
    text: string
  ) => Promise<AttentionReplyResult | void>;
  onSnoozeItem: (id: string) => Promise<void> | void;
  onDismissItem: (id: string) => Promise<void> | void;
  onClose: () => void;
}

const PRIORITY_STYLE: Record<
  AttentionPriority,
  {
    label: string;
    badgeClass: string;
    cardClass: string;
    Icon: React.ComponentType<{ className?: string }>;
  }
> = {
  blocked: {
    label: "Blocked",
    badgeClass: "bg-amber-500/20 text-amber-200 border-amber-400/35",
    cardClass: "border-amber-400/30 bg-amber-500/[0.06]",
    Icon: AlertTriangle,
  },
  urgent: {
    label: "Urgent",
    badgeClass: "bg-rose-500/20 text-rose-200 border-rose-400/35",
    cardClass: "border-rose-400/30 bg-rose-500/[0.06]",
    Icon: Flame,
  },
  ready: {
    label: "Ready",
    badgeClass: "bg-emerald-500/20 text-emerald-200 border-emerald-400/35",
    cardClass: "border-emerald-400/25 bg-emerald-500/[0.05]",
    Icon: CheckCircle2,
  },
  info: {
    label: "Info",
    badgeClass: "bg-sky-500/15 text-sky-200 border-sky-400/30",
    cardClass: "border-white/12 bg-white/[0.03]",
    Icon: Info,
  },
};

function formatRelativeAge(iso?: string | null): string {
  if (!iso) return "";
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return "";
  const secs = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (secs < 45) return "just now";
  const mins = Math.floor(secs / 60);
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return `${Math.floor(hrs / 24)}d ago`;
}

const QueueItemCard: React.FC<{
  item: AttentionItem;
  onFocusItem: (id: string) => Promise<void> | void;
  onReplyItem: (
    id: string,
    text: string
  ) => Promise<AttentionReplyResult | void>;
  onSnoozeItem: (id: string) => Promise<void> | void;
  onDismissItem: (id: string) => Promise<void> | void;
}> = ({ item, onFocusItem, onReplyItem, onSnoozeItem, onDismissItem }) => {
  const [replyOpen, setReplyOpen] = useState(false);
  const [replyText, setReplyText] = useState("");
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);

  const meta = PRIORITY_STYLE[item.priority] ?? PRIORITY_STYLE.ready;
  const PriorityIcon = meta.Icon;
  const ageLabel = formatRelativeAge(item.updatedAt);

  const handleJump = async () => {
    if (busyAction) return;
    setBusyAction("focus");
    setFeedback(null);
    try {
      await onFocusItem(item.id);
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
      const res = await onReplyItem(item.id, trimmed);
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
      await onSnoozeItem(item.id);
    } finally {
      setBusyAction(null);
    }
  };

  const handleDismiss = async () => {
    if (busyAction) return;
    setBusyAction("dismiss");
    try {
      await onDismissItem(item.id);
    } finally {
      setBusyAction(null);
    }
  };

  return (
    <article
      data-testid={`attention-drawer-item-${item.id}`}
      className={`rounded-xl border px-3 py-2.5 transition-colors ${meta.cardClass}`}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          <span
            className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-1.5 py-0.5 text-[10px] font-semibold leading-none ${meta.badgeClass}`}
          >
            <PriorityIcon className="h-2.5 w-2.5" />
            {meta.label}
          </span>
          <span className="inline-flex shrink-0 items-center rounded-full border border-white/12 bg-white/[0.06] px-1.5 py-0.5 text-[10px] font-medium leading-none text-zinc-200">
            {item.sourceLabel}
          </span>
          <span className="truncate text-[10px] text-zinc-400">
            {item.reason}
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          {ageLabel && (
            <span className="text-[10px] tabular-nums text-zinc-500">
              {ageLabel}
            </span>
          )}
          <button
            type="button"
            aria-label={`Dismiss ${item.title}`}
            disabled={busyAction !== null}
            onClick={handleDismiss}
            className="rounded p-0.5 text-zinc-400 transition hover:bg-white/10 hover:text-zinc-100 disabled:opacity-50"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div className="mt-1.5">
        <div className="flex items-baseline gap-1.5">
          <p className="truncate text-[12px] font-semibold text-zinc-100">
            {item.title}
          </p>
          {item.subtitle && (
            <span className="truncate text-[10.5px] text-zinc-400">
              {item.subtitle}
            </span>
          )}
        </div>
        {item.preview && (
          <p className="mt-1 line-clamp-4 whitespace-pre-wrap text-[11px] leading-snug text-zinc-300/95">
            {item.preview}
          </p>
        )}
      </div>

      {feedback && (
        <p className="mt-1.5 rounded-md border border-amber-400/25 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-200">
          {feedback}
        </p>
      )}

      {replyOpen && item.replyTarget && (
        <form
          onSubmit={handleSendReply}
          className="mt-2 flex items-center gap-1.5"
        >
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

        {item.replyTarget && (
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
    </article>
  );
};

export const AttentionQueueDrawer: React.FC<AttentionQueueDrawerProps> = ({
  snapshot,
  isFocusedOnOrca = false,
  onToggleFlowAutoAdvance,
  onWatchOrca,
  onFocusItem,
  onReplyItem,
  onSnoozeItem,
  onDismissItem,
  onClose,
}) => {
  const { items, activeWatches, snoozedCount } = snapshot;
  const flowEnabled = snapshot.flowAutoAdvance ?? true;
  const [sourceFilter, setSourceFilter] = useState<string>("all");
  const [watchingBusy, setWatchingBusy] = useState(false);
  const [flowBusy, setFlowBusy] = useState(false);
  const [watchError, setWatchError] = useState<string | null>(null);

  const sources = useMemo(() => {
    const seen = new Map<string, string>();
    for (const item of items) {
      if (!seen.has(item.sourceId)) {
        seen.set(item.sourceId, item.sourceLabel);
      }
    }
    return Array.from(seen.entries());
  }, [items]);

  const effectiveSourceFilter =
    sourceFilter === "all" || sources.some(([id]) => id === sourceFilter)
      ? sourceFilter
      : "all";

  const visibleItems = useMemo(() => {
    if (effectiveSourceFilter === "all") return items;
    return items.filter((i) => i.sourceId === effectiveSourceFilter);
  }, [effectiveSourceFilter, items]);

  const handleWatch = async () => {
    if (!onWatchOrca || watchingBusy) return;
    setWatchingBusy(true);
    setWatchError(null);
    try {
      await onWatchOrca();
    } catch (err) {
      setWatchError(err instanceof Error ? err.message : String(err));
    } finally {
      setWatchingBusy(false);
    }
  };

  const handleToggleFlow = async () => {
    if (!onToggleFlowAutoAdvance || flowBusy) return;
    setFlowBusy(true);
    try {
      await onToggleFlowAutoAdvance(!flowEnabled);
    } finally {
      setFlowBusy(false);
    }
  };

  return (
    <section
      data-testid="attention-queue-drawer"
      aria-label="Attention Queue backlog"
      className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden"
    >
      {/* Drawer Header */}
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-white/10 bg-[#101520] px-3 py-2">
        <div className="flex min-w-0 items-center gap-2">
          <Inbox className="h-3.5 w-3.5 shrink-0 text-amber-300" />
          <span className="text-[12px] font-semibold text-zinc-100">
            Attention Queue
          </span>
          <span className="rounded-full border border-white/12 bg-white/[0.06] px-1.5 py-0.5 text-[10px] font-medium tabular-nums text-zinc-300">
            {items.length}
          </span>
          {activeWatches > 0 && (
            <span
              data-testid="drawer-active-watches"
              className="inline-flex items-center gap-1 rounded-full border border-emerald-400/30 bg-emerald-500/12 px-1.5 py-0.5 text-[10px] font-medium text-emerald-200"
            >
              <Eye className="h-2.5 w-2.5" />
              {activeWatches} watching
            </span>
          )}
          {snoozedCount > 0 && (
            <span className="text-[10px] text-zinc-400">
              {snoozedCount} snoozed
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          {onToggleFlowAutoAdvance && (
            <button
              type="button"
              data-testid="attention-flow-toggle"
              aria-pressed={flowEnabled}
              disabled={flowBusy}
              onClick={handleToggleFlow}
              title="Flow Mode: automatically jump Orca to the next queued thread right after you send a reply"
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[10.5px] font-medium transition disabled:opacity-50 ${
                flowEnabled
                  ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-100 hover:bg-emerald-500/25"
                  : "border-white/12 bg-white/[0.04] text-zinc-400 hover:bg-white/[0.1] hover:text-zinc-200"
              }`}
            >
              <FastForward className="h-3 w-3" />
              Auto-next
            </button>
          )}
          {onWatchOrca && (
            <button
              type="button"
              disabled={watchingBusy}
              onClick={handleWatch}
              title={
                isFocusedOnOrca
                  ? "Watch the currently focused Orca terminal for completion"
                  : "Watch the active Orca terminal for completion"
              }
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[10.5px] font-medium transition disabled:opacity-50 ${
                isFocusedOnOrca
                  ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-100 hover:bg-emerald-500/25"
                  : "border-white/12 bg-white/[0.05] text-zinc-200 hover:bg-white/[0.12]"
              }`}
            >
              <Eye className="h-3 w-3" />
              {watchingBusy ? "Arming…" : "Watch Orca"}
            </button>
          )}
          <button
            type="button"
            aria-label="Close Attention Queue"
            onClick={onClose}
            className="rounded-md p-1 text-zinc-400 transition hover:bg-white/10 hover:text-zinc-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Optional source filter strip when multiple producers are queued */}
      {sources.length > 1 && (
        <div className="flex shrink-0 items-center gap-1 overflow-x-auto border-b border-white/8 bg-[#0e121c] px-3 py-1.5">
          <button
            type="button"
            onClick={() => setSourceFilter("all")}
            className={`rounded-full border px-2 py-0.5 text-[10px] font-medium transition ${
              effectiveSourceFilter === "all"
                ? "border-white/25 bg-white/15 text-white"
                : "border-white/10 bg-white/[0.03] text-zinc-400 hover:text-zinc-200"
            }`}
          >
            All ({items.length})
          </button>
          {sources.map(([id, label]) => {
            const count = items.filter((i) => i.sourceId === id).length;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setSourceFilter(id)}
                className={`rounded-full border px-2 py-0.5 text-[10px] font-medium transition ${
                  effectiveSourceFilter === id
                    ? "border-white/25 bg-white/15 text-white"
                    : "border-white/10 bg-white/[0.03] text-zinc-400 hover:text-zinc-200"
                }`}
              >
                {label} ({count})
              </button>
            );
          })}
        </div>
      )}

      {watchError && (
        <div className="mx-3 mt-2 rounded-lg border border-rose-400/30 bg-rose-500/10 px-2.5 py-1.5 text-[10.5px] text-rose-200">
          {watchError}
        </div>
      )}

      {/* Scrollable Backlog List */}
      <div className="hud-scroll min-h-0 flex-1 space-y-2 overflow-y-auto px-3 py-3 select-text">
        {visibleItems.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center px-4 text-center">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/10 bg-white/[0.04] text-zinc-400">
              <Inbox className="h-4 w-4" />
            </div>
            <p className="mt-2.5 text-[12.5px] font-semibold text-zinc-200">
              {activeWatches > 0
                ? `Watching ${activeWatches} ${activeWatches === 1 ? "thread" : "threads"}…`
                : "Queue is clear"}
            </p>
            <p className="mt-1 max-w-[260px] text-[11px] leading-relaxed text-zinc-400">
              Finished Orca threads, approval prompts, and items pushed by
              agents or scripts will appear here ordered by priority.
            </p>
            {onWatchOrca && (
              <button
                type="button"
                disabled={watchingBusy}
                onClick={handleWatch}
                className="mt-3 inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/35 bg-emerald-500/15 px-3 py-1.5 text-[11px] font-medium text-emerald-100 transition hover:bg-emerald-500/25 disabled:opacity-50"
              >
                <Eye className="h-3.5 w-3.5" />
                {watchingBusy ? "Arming…" : "Watch active Orca thread"}
              </button>
            )}
          </div>
        ) : (
          visibleItems.map((item) => (
            <QueueItemCard
              key={item.id}
              item={item}
              onFocusItem={onFocusItem}
              onReplyItem={onReplyItem}
              onSnoozeItem={onSnoozeItem}
              onDismissItem={onDismissItem}
            />
          ))
        )}
      </div>
    </section>
  );
};
