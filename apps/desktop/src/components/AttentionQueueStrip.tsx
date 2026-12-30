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
  X,
} from "lucide-react";
import type {
  AttentionItem,
  AttentionPriority,
  AttentionQueueSnapshot,
} from "../types";

interface AttentionQueueStripProps {
  snapshot: AttentionQueueSnapshot;
  isFocusedOnOrca?: boolean;
  nextHotkeyLabel?: string;
  toggleAutoNextHotkeyLabel?: string;
  onToggleFlowAutoAdvance?: (enabled: boolean) => Promise<void> | void;
  onWatchOrca?: () => Promise<void> | void;
  onOpenQueue?: () => void;
  onFocusItem: (id: string) => Promise<void> | void;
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

export function canDirectlyFocusAttentionItem(item: AttentionItem): boolean {
  if (
    item.focusTarget.kind === "adapterTarget" &&
    item.focusTarget.adapterId.toLowerCase() === "orca"
  ) {
    const payload = item.focusTarget.payload ?? {};
    if (typeof payload.canCliFocus === "boolean") {
      return payload.canCliFocus;
    }
    const handle =
      typeof payload.handle === "string" ? payload.handle.trim() : "";
    if (handle.length > 0) return true;
    const wt =
      typeof payload.worktreeId === "string"
        ? payload.worktreeId.trim().toLowerCase()
        : "";
    return wt.length > 0 && !wt.startsWith("folder:");
  }
  return true;
}

export const AttentionQueueStrip: React.FC<AttentionQueueStripProps> = ({
  snapshot,
  isFocusedOnOrca = false,
  nextHotkeyLabel,
  toggleAutoNextHotkeyLabel,
  onToggleFlowAutoAdvance,
  onWatchOrca,
  onOpenQueue,
  onFocusItem,
  onSnoozeItem,
  onDismissItem,
}) => {
  const { items, activeWatches } = snapshot;
  const flowEnabled = snapshot.flowAutoAdvance ?? true;
  const flowAppLabel = snapshot.flowAutoAdvanceApp?.trim() || null;
  const flowModeSummary =
    (snapshot.flowAutoAdvanceMode ?? "needsInput") === "allWaiting"
      ? "jumps to any waiting tab including Ready turns"
      : "jumps to approvals, errors, questions & follow-up proposals";
  const shortcutHint = toggleAutoNextHotkeyLabel
    ? ` (${toggleAutoNextHotkeyLabel})`
    : "";
  const flowTooltip = flowAppLabel
    ? flowEnabled
      ? `Auto-next is ON for ${flowAppLabel} (${flowModeSummary}) — click or press${shortcutHint || " shortcut"} to turn off`
      : `Auto-next is OFF for ${flowAppLabel} — click or press${shortcutHint || " shortcut"} to auto-advance within ${flowAppLabel} after submitting`
    : flowEnabled
      ? `Auto-next is ON for the current app (${flowModeSummary}) — click or press${shortcutHint || " shortcut"} to turn off`
      : `Auto-next is OFF for the current app — click or press${shortcutHint || " shortcut"} to enable`;
  const [selectedIndex, setSelectedIndex] = useState(0);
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
        className="mx-3 mt-1.5 mb-0.5 flex flex-wrap items-center justify-between gap-x-2 gap-y-1 rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-1.5 text-[11px] text-zinc-300"
      >
        <div className="flex min-w-0 flex-1 items-center gap-1.5">
          <Eye className="h-3.5 w-3.5 shrink-0 text-emerald-300/80" />
          <span className="truncate">
            {activeWatches > 0
              ? `Watching ${activeWatches} ${activeWatches === 1 ? "thread" : "threads"} for completion…`
              : "Orca thread active"}
          </span>
        </div>
        <div className="flex min-w-0 max-w-full flex-wrap items-center justify-end gap-1">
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
              title={flowTooltip}
              className={`inline-flex min-w-0 max-w-full shrink-0 items-center gap-0.5 whitespace-nowrap rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition disabled:opacity-50 ${
                flowEnabled
                  ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-100 hover:bg-emerald-500/25"
                  : "border-white/10 bg-white/[0.04] text-zinc-400 hover:bg-white/[0.1] hover:text-zinc-200"
              }`}
            >
              <FastForward className="h-2.5 w-2.5 shrink-0" />
              <span className="max-w-[140px] truncate">
                {flowAppLabel ? `Auto-next · ${flowAppLabel}` : "Auto-next"}
              </span>
            </button>
          )}
          {isFocusedOnOrca && onWatchOrca && (
            <button
              type="button"
              disabled={busyAction !== null}
              onClick={handleWatch}
              className="shrink-0 whitespace-nowrap rounded-md border border-white/15 bg-white/[0.07] px-2 py-0.5 text-[10px] font-medium text-zinc-100 transition hover:bg-white/[0.14] disabled:opacity-50"
            >
              {busyAction === "watch" ? "Arming…" : "Watch thread"}
            </button>
          )}
        </div>
        {feedback && (
          <span className="truncate text-[10px] text-rose-300">{feedback}</span>
        )}
      </div>
    );
  }

  const meta = PRIORITY_META[current.priority] ?? PRIORITY_META.ready;
  const PriorityIcon = meta.Icon;
  const canDirectFocus = canDirectlyFocusAttentionItem(current);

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
      {/* Header row — compact badges on left, pager + Queue + Dismiss on right */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          <span
            className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full border px-1.5 py-0.5 text-[10px] font-semibold leading-none ${meta.badgeClass}`}
          >
            <PriorityIcon className="h-2.5 w-2.5 shrink-0" />
            {meta.label}
          </span>
          <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full border border-white/12 bg-white/[0.06] px-1.5 py-0.5 text-[10px] font-medium leading-none text-zinc-200">
            {current.sourceLabel}
          </span>
          <span className="min-w-0 truncate text-[10px] text-zinc-400">
            {current.reason}
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-1">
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
          {onOpenQueue && (
            <button
              type="button"
              onClick={onOpenQueue}
              title="Open full Attention Queue backlog"
              className="whitespace-nowrap rounded-md border border-white/10 bg-white/[0.05] px-1.5 py-0.5 text-[10px] font-medium text-zinc-200 transition hover:bg-white/[0.12]"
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
      <div className="mt-1.5 min-w-0">
        <p className="truncate text-[12px] font-semibold leading-snug text-zinc-100">
          {current.title}
        </p>
        {current.subtitle && (
          <p className="mt-0.5 truncate text-[10px] leading-tight text-zinc-400">
            {current.subtitle}
          </p>
        )}
        {current.preview && (
          <p className="mt-1 line-clamp-2 whitespace-pre-wrap break-words text-[11px] leading-snug text-zinc-300/95">
            {current.preview}
          </p>
        )}
      </div>

      {feedback && (
        <p className="mt-1.5 rounded-md border border-amber-400/25 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-200">
          {feedback}
        </p>
      )}

      {/* Action row */}
      <div
        data-testid="attention-strip-actions"
        className="mt-2 flex flex-wrap items-center gap-1.5"
      >
        <button
          type="button"
          disabled={busyAction !== null}
          onClick={handleJump}
          title={
            !canDirectFocus
              ? "Folder workspace chats can't be auto-focused via Orca CLI yet — brings Orca forward so you can select it in the sidebar"
              : nextHotkeyLabel
                ? `Jump & Talk (global Next shortcut: ${nextHotkeyLabel})`
                : "Jump & Talk"
          }
          className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md bg-white/90 px-2.5 py-1 text-[11px] font-semibold text-zinc-950 transition hover:bg-white disabled:opacity-50"
        >
          <ArrowUpRight className="h-3 w-3 shrink-0" />
          {busyAction === "focus"
            ? canDirectFocus
              ? "Jumping…"
              : "Opening…"
            : canDirectFocus
              ? "Jump & Talk"
              : "Open Orca"}
          {canDirectFocus && nextHotkeyLabel && clampedIndex === 0 && (
            <kbd className="rounded bg-black/15 px-1 py-[1px] font-mono text-[9px] font-semibold text-zinc-800">
              {nextHotkeyLabel}
            </kbd>
          )}
        </button>

        <div className="ml-auto flex min-w-0 max-w-full flex-wrap items-center justify-end gap-1">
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
              title={flowTooltip}
              className={`inline-flex min-w-0 max-w-full shrink-0 items-center gap-0.5 whitespace-nowrap rounded-md border px-1.5 py-1 text-[10px] font-medium transition disabled:opacity-50 ${
                flowEnabled
                  ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-100 hover:bg-emerald-500/25"
                  : "border-white/10 bg-white/[0.04] text-zinc-400 hover:bg-white/[0.1] hover:text-zinc-200"
              }`}
            >
              <FastForward className="h-2.5 w-2.5 shrink-0" />
              <span className="max-w-[140px] truncate">
                {flowAppLabel ? `Auto-next · ${flowAppLabel}` : "Auto-next"}
              </span>
            </button>
          )}
          <button
            type="button"
            disabled={busyAction !== null}
            onClick={handleSnooze}
            title="Snooze for 15 minutes"
            className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] font-medium text-zinc-300 transition hover:bg-white/[0.1] disabled:opacity-50"
          >
            <Clock className="h-3 w-3 shrink-0" />
            Snooze 15m
          </button>
        </div>
      </div>
    </section>
  );
};
