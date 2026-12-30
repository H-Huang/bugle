import React, { useEffect, useMemo, useRef, useState } from "react";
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
  X,
} from "lucide-react";
import type {
  AttentionAutoNextMode,
  AttentionItem,
  AttentionPriority,
  AttentionQueueSnapshot,
} from "../types";
import { canDirectlyFocusAttentionItem } from "../components/AttentionQueueStrip";

export interface AttentionQueueDrawerProps {
  snapshot: AttentionQueueSnapshot;
  isFocusedOnOrca?: boolean;
  isHudFocused?: boolean;
  nextHotkeyLabel?: string;
  toggleAutoNextHotkeyLabel?: string;
  onFocusNext?: () => Promise<void> | void;
  onToggleFlowAutoAdvance?: (enabled: boolean) => Promise<void> | void;
  onChangeFlowAutoAdvanceMode?: (mode: AttentionAutoNextMode) => Promise<void> | void;
  onWatchOrca?: () => Promise<void> | void;
  onFocusItem: (id: string) => Promise<void> | void;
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
  isSelected?: boolean;
  showFocusRing?: boolean;
  onSelect?: () => void;
  onFocusItem: (id: string) => Promise<void> | void;
  onSnoozeItem: (id: string) => Promise<void> | void;
  onDismissItem: (id: string) => Promise<void> | void;
}> = ({
  item,
  isSelected = false,
  showFocusRing = false,
  onSelect,
  onFocusItem,
  onSnoozeItem,
  onDismissItem,
}) => {
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);
  const cardRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (isSelected && showFocusRing) {
      cardRef.current?.scrollIntoView?.({ block: "nearest" });
    }
  }, [isSelected, showFocusRing]);

  const meta = PRIORITY_STYLE[item.priority] ?? PRIORITY_STYLE.ready;
  const PriorityIcon = meta.Icon;
  const ageLabel = formatRelativeAge(item.updatedAt);
  const canDirectFocus = canDirectlyFocusAttentionItem(item);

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
      ref={cardRef}
      data-testid={`attention-drawer-item-${item.id}`}
      data-selected={isSelected ? "true" : "false"}
      aria-selected={isSelected}
      onMouseDown={onSelect}
      className={`rounded-xl border px-3 py-2.5 transition-colors ${meta.cardClass} ${
        isSelected && showFocusRing
          ? "ring-1 ring-amber-300/70 border-amber-300/60"
          : ""
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          <span
            className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full border px-1.5 py-0.5 text-[10px] font-semibold leading-none ${meta.badgeClass}`}
          >
            <PriorityIcon className="h-2.5 w-2.5 shrink-0" />
            {meta.label}
          </span>
          <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full border border-white/12 bg-white/[0.06] px-1.5 py-0.5 text-[10px] font-medium leading-none text-zinc-200">
            {item.sourceLabel}
          </span>
          <span className="min-w-0 truncate text-[10px] text-zinc-400">
            {item.reason}
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          {ageLabel && (
            <span className="whitespace-nowrap text-[10px] tabular-nums text-zinc-500">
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

      <div className="mt-1.5 min-w-0">
        <p className="truncate text-[12px] font-semibold leading-snug text-zinc-100">
          {item.title}
        </p>
        {item.subtitle && (
          <p className="mt-0.5 truncate text-[10.5px] leading-tight text-zinc-400">
            {item.subtitle}
          </p>
        )}
        {item.preview && (
          <p className="mt-1.5 line-clamp-3 whitespace-pre-wrap break-words text-[11px] leading-relaxed text-zinc-300/95">
            {item.preview}
          </p>
        )}
      </div>

      {feedback && (
        <p className="mt-1.5 rounded-md border border-amber-400/25 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-200">
          {feedback}
        </p>
      )}

      <div className="mt-2.5 flex items-center gap-1.5">
        <button
          type="button"
          disabled={busyAction !== null}
          onClick={handleJump}
          title={
            !canDirectFocus
              ? "Folder workspace chats can't be auto-focused via Orca CLI yet — brings Orca forward so you can select it in the sidebar"
              : undefined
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
        </button>

        <button
          type="button"
          disabled={busyAction !== null}
          onClick={handleSnooze}
          title="Snooze for 15 minutes"
          className="ml-auto inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] font-medium text-zinc-300 transition hover:bg-white/[0.1] disabled:opacity-50"
        >
          <Clock className="h-3 w-3 shrink-0" />
          Snooze 15m
        </button>
      </div>
    </article>
  );
};

export const AttentionQueueDrawer: React.FC<AttentionQueueDrawerProps> = ({
  snapshot,
  isFocusedOnOrca = false,
  isHudFocused = true,
  nextHotkeyLabel,
  toggleAutoNextHotkeyLabel,
  onFocusNext,
  onToggleFlowAutoAdvance,
  onChangeFlowAutoAdvanceMode,
  onWatchOrca,
  onFocusItem,
  onSnoozeItem,
  onDismissItem,
  onClose,
}) => {
  const { items, activeWatches, snoozedCount } = snapshot;
  const flowEnabled = snapshot.flowAutoAdvance ?? true;
  const flowAppLabel = snapshot.flowAutoAdvanceApp?.trim() || null;
  const flowMode: AttentionAutoNextMode =
    snapshot.flowAutoAdvanceMode ?? "needsInput";
  const flowModeSummary =
    flowMode === "allWaiting"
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
  const [sourceFilter, setSourceFilter] = useState<string>("all");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [watchingBusy, setWatchingBusy] = useState(false);
  const [flowBusy, setFlowBusy] = useState(false);
  const [nextBusy, setNextBusy] = useState(false);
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

  const effectiveSelectedIndex = useMemo(() => {
    if (visibleItems.length === 0) return -1;
    if (selectedId) {
      const idx = visibleItems.findIndex((i) => i.id === selectedId);
      if (idx >= 0) return idx;
    }
    return 0;
  }, [selectedId, visibleItems]);
  const effectiveSelectedItem =
    effectiveSelectedIndex >= 0 ? visibleItems[effectiveSelectedIndex] : null;

  useEffect(() => {
    if (visibleItems.length === 0) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.altKey || e.metaKey || e.ctrlKey) return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      const isEditable =
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        Boolean(target?.isContentEditable);
      if (isEditable) return;

      if (e.key === "ArrowDown" || e.key === "j") {
        e.preventDefault();
        const nextIdx =
          effectiveSelectedIndex < 0
            ? 0
            : (effectiveSelectedIndex + 1) % visibleItems.length;
        setSelectedId(visibleItems[nextIdx].id);
        return;
      }
      if (e.key === "ArrowUp" || e.key === "k") {
        e.preventDefault();
        const prevIdx =
          effectiveSelectedIndex <= 0
            ? visibleItems.length - 1
            : effectiveSelectedIndex - 1;
        setSelectedId(visibleItems[prevIdx].id);
        return;
      }
      if (!effectiveSelectedItem) return;

      if (e.key === "Enter" && tag !== "BUTTON" && tag !== "A") {
        e.preventDefault();
        void onFocusItem(effectiveSelectedItem.id);
        return;
      }
      if (e.key === "s" || e.key === "S") {
        e.preventDefault();
        void onSnoozeItem(effectiveSelectedItem.id);
        return;
      }
      if (e.key === "d" || e.key === "D" || e.key === "Backspace" || e.key === "Delete") {
        e.preventDefault();
        void onDismissItem(effectiveSelectedItem.id);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    effectiveSelectedIndex,
    effectiveSelectedItem,
    onDismissItem,
    onFocusItem,
    onSnoozeItem,
    visibleItems,
  ]);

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

  const handleFocusNext = async () => {
    if (!onFocusNext || nextBusy || items.length === 0) return;
    setNextBusy(true);
    setWatchError(null);
    try {
      await onFocusNext();
    } catch (err) {
      setWatchError(err instanceof Error ? err.message : String(err));
    } finally {
      setNextBusy(false);
    }
  };

  return (
    <section
      data-testid="attention-queue-drawer"
      aria-label="Attention Queue backlog"
      tabIndex={-1}
      className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden focus:outline-none"
    >
      {/* Drawer Header — Row 1: Title & status, Row 2: Action toolbar (fits narrow HUD widths cleanly) */}
      <div className="shrink-0 border-b border-white/10 bg-[#101520] px-3 py-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-1.5">
            <Inbox className="h-3.5 w-3.5 shrink-0 text-amber-300" />
            <span className="truncate whitespace-nowrap text-[12px] font-semibold text-zinc-100">
              Attention Queue
            </span>
            <span className="shrink-0 rounded-full border border-white/12 bg-white/[0.06] px-1.5 py-0.5 text-[10px] font-medium leading-none tabular-nums text-zinc-300">
              {items.length}
            </span>
            {activeWatches > 0 && (
              <span
                data-testid="drawer-active-watches"
                className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full border border-emerald-400/30 bg-emerald-500/12 px-1.5 py-0.5 text-[10px] font-medium leading-none text-emerald-200"
              >
                <Eye className="h-2.5 w-2.5 shrink-0" />
                {activeWatches} watching
              </span>
            )}
          </div>

          <button
            type="button"
            aria-label="Close Attention Queue"
            onClick={onClose}
            className="shrink-0 rounded-md p-1 text-zinc-400 transition hover:bg-white/10 hover:text-zinc-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

        {(onFocusNext || onToggleFlowAutoAdvance || onWatchOrca || snoozedCount > 0) && (
          <div className="mt-2 flex flex-wrap items-center gap-1.5">
            {onFocusNext && items.length > 0 && (() => {
              const hasFocusable = items.some(canDirectlyFocusAttentionItem);
              return (
                <button
                  type="button"
                  data-testid="attention-next-btn"
                  disabled={nextBusy || !hasFocusable}
                  onClick={handleFocusNext}
                  title={
                    hasFocusable
                      ? `Jump to the next highest-priority item${nextHotkeyLabel ? ` (${nextHotkeyLabel})` : ""}`
                      : "Folder workspace chats can't be auto-focused via Orca CLI yet — click Open Orca to switch in the sidebar"
                  }
                  className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md bg-white/90 px-2 py-1 text-[10.5px] font-semibold text-zinc-950 transition hover:bg-white disabled:opacity-50"
                >
                  <ArrowUpRight className="h-3 w-3 shrink-0" />
                  <span>{nextBusy ? "Jumping…" : "Next"}</span>
                  {hasFocusable && nextHotkeyLabel && (
                    <kbd className="rounded bg-black/15 px-1 py-[1px] font-mono text-[9px] font-semibold text-zinc-800">
                      {nextHotkeyLabel}
                    </kbd>
                  )}
                </button>
              );
            })()}
            {onToggleFlowAutoAdvance && (
              <button
                type="button"
                data-testid="attention-flow-toggle"
                aria-pressed={flowEnabled}
                disabled={flowBusy}
                onClick={handleToggleFlow}
                title={flowTooltip}
                className={`inline-flex min-w-0 max-w-full shrink-0 items-center gap-1 whitespace-nowrap rounded-md border px-2 py-1 text-[10.5px] font-medium transition disabled:opacity-50 ${
                  flowEnabled
                    ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-100 hover:bg-emerald-500/25"
                    : "border-white/12 bg-white/[0.04] text-zinc-400 hover:bg-white/[0.1] hover:text-zinc-200"
                }`}
              >
                <FastForward className="h-3 w-3 shrink-0" />
                <span className="max-w-[160px] truncate">
                  {flowAppLabel ? `Auto-next · ${flowAppLabel}` : "Auto-next"}
                </span>
              </button>
            )}
            {flowEnabled && onChangeFlowAutoAdvanceMode && (
              <button
                type="button"
                data-testid="attention-flow-mode-toggle"
                disabled={flowBusy}
                onClick={async () => {
                  if (flowBusy) return;
                  setFlowBusy(true);
                  try {
                    const nextMode: AttentionAutoNextMode =
                      flowMode === "allWaiting" ? "needsInput" : "allWaiting";
                    await onChangeFlowAutoAdvanceMode(nextMode);
                  } finally {
                    setFlowBusy(false);
                  }
                }}
                title={
                  flowMode === "allWaiting"
                    ? "Auto-next mode: All waiting tabs (includes Ready turns). Click to switch to Needs input & follow-ups only."
                    : "Auto-next mode: Needs input & follow-ups (approvals, errors, questions & next-step proposals). Click to also include Ready turns."
                }
                className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border px-2 py-1 text-[10.5px] font-medium transition disabled:opacity-50 ${
                  flowMode === "allWaiting"
                    ? "border-sky-400/40 bg-sky-500/15 text-sky-100 hover:bg-sky-500/25"
                    : "border-white/12 bg-white/[0.04] text-zinc-300 hover:bg-white/[0.1] hover:text-zinc-100"
                }`}
              >
                <span>
                  {flowMode === "allWaiting" ? "All waiting" : "Follow-ups"}
                </span>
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
                className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border px-2 py-1 text-[10.5px] font-medium transition disabled:opacity-50 ${
                  isFocusedOnOrca
                    ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-100 hover:bg-emerald-500/25"
                    : "border-white/12 bg-white/[0.05] text-zinc-200 hover:bg-white/[0.12]"
                }`}
              >
                <Eye className="h-3 w-3 shrink-0" />
                <span>{watchingBusy ? "Arming…" : "Watch Orca"}</span>
              </button>
            )}
            {snoozedCount > 0 && (
              <span className="ml-auto whitespace-nowrap text-[10px] text-zinc-400">
                {snoozedCount} snoozed
              </span>
            )}
          </div>
        )}
      </div>

      {/* Optional source filter strip when multiple producers are queued */}
      {sources.length > 1 && (
        <div
          data-testid="attention-source-filters"
          className="flex shrink-0 items-center gap-1 overflow-x-auto border-b border-white/8 bg-[#0e121c] px-3 py-1.5"
        >
          <button
            type="button"
            onClick={() => setSourceFilter("all")}
            className={`shrink-0 whitespace-nowrap rounded-full border px-2 py-0.5 text-[10px] font-medium transition ${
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
                className={`shrink-0 whitespace-nowrap rounded-full border px-2 py-0.5 text-[10px] font-medium transition ${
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
              {nextHotkeyLabel
                ? ` Press ${nextHotkeyLabel} anytime to jump to the next item.`
                : ""}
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
              isSelected={effectiveSelectedItem?.id === item.id}
              showFocusRing={isHudFocused}
              onSelect={() => setSelectedId(item.id)}
              onFocusItem={onFocusItem}
              onSnoozeItem={onSnoozeItem}
              onDismissItem={onDismissItem}
            />
          ))
        )}
      </div>

      {isHudFocused && visibleItems.length > 0 && (
        <div
          data-testid="attention-queue-kbd-hints"
          className="flex shrink-0 flex-wrap items-center gap-x-2.5 gap-y-1 border-t border-white/8 bg-[#0e121c] px-3 py-1.5 text-[10px] text-zinc-400"
        >
          <span>
            <kbd className="rounded border border-white/15 bg-white/[0.06] px-1 py-[1px] font-mono text-[9px] text-zinc-200">
              ↑↓
            </kbd>{" "}
            select
          </span>
          <span>
            <kbd className="rounded border border-white/15 bg-white/[0.06] px-1 py-[1px] font-mono text-[9px] text-zinc-200">
              ↵
            </kbd>{" "}
            jump
          </span>
          <span>
            <kbd className="rounded border border-white/15 bg-white/[0.06] px-1 py-[1px] font-mono text-[9px] text-zinc-200">
              s
            </kbd>{" "}
            snooze
          </span>
          <span>
            <kbd className="rounded border border-white/15 bg-white/[0.06] px-1 py-[1px] font-mono text-[9px] text-zinc-200">
              d
            </kbd>{" "}
            dismiss
          </span>
          <span className="ml-auto">
            <kbd className="rounded border border-white/15 bg-white/[0.06] px-1 py-[1px] font-mono text-[9px] text-zinc-200">
              Esc
            </kbd>{" "}
            back
          </span>
        </div>
      )}
    </section>
  );
};
