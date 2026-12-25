import { lazy, memo, Suspense, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  Check,
  ClipboardPaste,
  Copy,
  Flag,
  FolderOpen,
  Loader2,
  Mic,
  Pencil,
  Send,
  Sparkles,
  Webhook,
  X,
} from "lucide-react";
import { getContextPalette } from "../lib/contextColor";
import { formatShortTime, useTransientFlag } from "../lib/hooks";
import { detectIsMac, pasteShortcutLabel } from "../lib/platform";
import type { AgentTargetKind, HudCard, HudCardAction } from "../types";

const LazyMarkdownContent = lazy(() => import("./MarkdownContent"));

interface Props {
  card: HudCard;
  activeTargetKind?: AgentTargetKind;
  hideContextBadge?: boolean;
  onDismiss: (cardId: string) => void;
  onCopy: (text: string) => void;
  onAction: (card: HudCard, action: HudCardAction) => void;
  onFixTranscript?: (args: {
    cardId: string;
    clipId?: string | null;
    rawText: string;
    correctedText: string;
  }) => Promise<void>;
  onFlagDrop?: (args: {
    cardId: string;
    expectedNote?: string | null;
  }) => Promise<void>;
  onOpenReprosFolder?: () => void;
  autoEdit?: boolean;
  onAutoEditConsumed?: () => void;
}

function summarizeDictationAlert(
  droppedWords?: string[] | null,
  anomalies?: string[] | null
): { label: string; detail: string } | null {
  const dropped = (droppedWords ?? []).filter(Boolean);
  const list = (anomalies ?? []).filter(Boolean);
  if (dropped.length > 0) {
    const shown = dropped.slice(0, 4).map((w) => `"${w}"`).join(", ");
    const extra = dropped.length > 4 ? ` +${dropped.length - 4}` : "";
    return {
      label: `Possible missed word${dropped.length === 1 ? "" : "s"}: ${shown}${extra}`,
      detail: list.join(" · "),
    };
  }
  const hasInjectionFail = list.find((a) => a.startsWith("failed_injections:"));
  if (hasInjectionFail) {
    const count = hasInjectionFail.split(":")[1] || "1";
    return {
      label: `Couldn't type into app (${count}×)`,
      detail: list.join(" · "),
    };
  }
  return null;
}

function classifyCard(card: HudCard): "dictation" | "screenshot" | "paste" | "ai" {
  const t = card.title.toLowerCase();
  const s = card.source.toLowerCase();
  if (t.includes("screenshot") || s.includes("screenshot")) return "screenshot";
  if (s.startsWith("context:") || t === "context") return "paste";
  if (
    s === "live-dictation" ||
    t === "live dictation" ||
    t === "dictated to app" ||
    card.metadata?.targetMode === "focusedAppPaste"
  ) {
    return "dictation";
  }
  if (t.includes("paste") || s.includes("paste")) return "paste";
  return "ai";
}

function extractCompactMeta(subtitle?: string | null): {
  target?: string;
  speed?: string;
  note?: string;
} {
  if (!subtitle) return {};
  const parts = subtitle
    .split("·")
    .map((p) => p.trim())
    .filter(Boolean);
  let target: string | undefined;
  let speed: string | undefined;
  let note: string | undefined;

  for (const part of parts) {
    if (/\d+\s*ms/i.test(part)) {
      speed = part.replace(/\/pass/i, "").trim();
      continue;
    }
    const intoMatch = part.match(
      /^(?:pasted|typed|dictated|streaming|sent|drafted|copied)\s+(?:into|to)\s+(.+)$/i
    );
    if (intoMatch && !part.toLowerCase().includes("clipboard")) {
      target = intoMatch[1].trim();
      continue;
    }
    if (!note && !part.toLowerCase().startsWith("streaming")) {
      note = part;
    }
  }
  return { target, speed, note };
}

export const HudCardItem = memo(function HudCardItem({
  card,
  activeTargetKind,
  hideContextBadge = false,
  onDismiss,
  onCopy,
  onAction,
  onFixTranscript,
  onFlagDrop,
  onOpenReprosFolder,
  autoEdit,
  onAutoEditConsumed,
}: Props) {
  const [copied, triggerCopied] = useTransientFlag(1400);
  const [editing, setEditing] = useState(false);
  const [editDraft, setEditDraft] = useState("");
  const [savingFix, setSavingFix] = useState(false);
  const editInputRef = useRef<HTMLTextAreaElement | null>(null);
  const [flagging, setFlagging] = useState(false);
  const [flagNote, setFlagNote] = useState("");
  const [savingFlag, setSavingFlag] = useState(false);
  const flagInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (flagging && flagInputRef.current) {
      flagInputRef.current.focus();
    }
  }, [flagging]);

  const submitFlagDrop = async (overrideNote?: string) => {
    if (!onFlagDrop || savingFlag) return;
    setSavingFlag(true);
    try {
      const note = (overrideNote ?? flagNote).trim();
      await onFlagDrop({
        cardId: card.id,
        expectedNote: note || null,
      });
      setFlagging(false);
      setFlagNote("");
    } finally {
      setSavingFlag(false);
    }
  };

  useEffect(() => {
    if (autoEdit && !editing && card.markdown.trim()) {
      setEditDraft(card.markdown);
      setEditing(true);
      onAutoEditConsumed?.();
    }
  }, [autoEdit, editing, card.markdown, onAutoEditConsumed]);

  useEffect(() => {
    if (editing && editInputRef.current) {
      editInputRef.current.focus();
      editInputRef.current.setSelectionRange(
        editInputRef.current.value.length,
        editInputRef.current.value.length
      );
    }
  }, [editing]);

  const startEditing = () => {
    setEditDraft(card.markdown);
    setEditing(true);
  };

  const cancelEditing = () => {
    setEditing(false);
    setEditDraft("");
  };

  const submitFix = async () => {
    if (!onFixTranscript || savingFix) return;
    const cleaned = editDraft.trim();
    if (!cleaned || cleaned === card.markdown.trim()) {
      setEditing(false);
      return;
    }
    setSavingFix(true);
    try {
      await onFixTranscript({
        cardId: card.id,
        clipId: card.metadata?.clipId ?? null,
        rawText: card.metadata?.rawTranscript || card.markdown,
        correctedText: cleaned,
      });
      setEditing(false);
    } finally {
      setSavingFix(false);
    }
  };

  const handleCopy = (text: string, action?: HudCardAction) => {
    onCopy(text);
    triggerCopied();
    if (action) {
      onAction(card, action);
    }
  };

  const kind = classifyCard(card);
  const isRecordCard =
    !card.source.startsWith("call-inspect:") &&
    (card.source.startsWith("call:") || card.metadata?.targetMode === "call");
  const isRecordAutoAction =
    card.source === "call:auto" ||
    card.source === "call:answer" ||
    card.source === "call:questions" ||
    card.source === "call:summary" ||
    card.source === "call:flagged";
  const recordPromptSubtitle =
    isRecordCard &&
    card.subtitle?.trim() &&
    card.subtitle.trim() !== "Using visible screen context"
      ? card.subtitle.trim()
      : null;
  const isLogEntry = kind === "dictation" || kind === "screenshot" || kind === "paste";
  const isPlainTextBody =
    isLogEntry &&
    kind !== "screenshot" &&
    card.status !== "error" &&
    card.status !== "info";
  const meta = extractCompactMeta(card.subtitle);
  const ctxMeta = card.metadata ?? undefined;
  const dictationAlert =
    kind === "dictation"
      ? summarizeDictationAlert(
          ctxMeta?.dictationDroppedWords,
          ctxMeta?.dictationAnomalies
        )
      : null;
  const flaggedReproPath = ctxMeta?.dictationFlaggedPath ?? null;
  const flaggedAudioSecs = ctxMeta?.dictationFlaggedAudioSecs ?? null;
  const appBadge = ctxMeta?.appName || meta.target;
  const contextLabel =
    ctxMeta?.contextLabel &&
    ctxMeta.contextLabel.trim() &&
    ctxMeta.contextLabel.trim() !== appBadge
      ? ctxMeta.contextLabel.trim()
      : undefined;
  const contextPalette = getContextPalette(
    ctxMeta?.contextKey || contextLabel || appBadge
  );
  const windowSnippet =
    !contextLabel &&
    ctxMeta?.windowTitle &&
    ctxMeta.windowTitle.trim() &&
    ctxMeta.windowTitle.trim() !== appBadge
      ? ctxMeta.windowTitle.trim()
      : undefined;
  const talkingTo =
    ctxMeta?.talkingTo &&
    ctxMeta.talkingTo.trim() &&
    ctxMeta.talkingTo.trim() !== appBadge &&
    ctxMeta.talkingTo.trim() !== `${appBadge} — ${windowSnippet}` &&
    ctxMeta.talkingTo.trim() !== `${appBadge} · ${contextLabel}`
      ? ctxMeta.talkingTo.trim()
      : undefined;
  const timeLabel = formatShortTime(card.createdAt);

  if (card.source === "context-switch") {
    const switchTarget = contextLabel
      ? appBadge
        ? `${appBadge} · ${contextLabel}`
        : contextLabel
      : appBadge || card.markdown.replace(/^Switched to\s+/i, "");
    const triggerDetail =
      ctxMeta?.clickedElement
        ? `Clicked "${ctxMeta.clickedElement}"`
        : card.subtitle?.trim() || "";

    return (
      <article
        className="group flex items-center justify-between gap-2 rounded-lg border border-white/[0.06] bg-white/[0.025] px-2.5 py-1.5 text-[11px] text-slate-300 transition hover:border-white/[0.12] hover:bg-white/[0.045]"
        title={[switchTarget, triggerDetail, ctxMeta?.url].filter(Boolean).join(" — ")}
      >
        <div className="flex min-w-0 items-center gap-1.5">
          <span
            className={`h-2 w-2 shrink-0 rounded-full ${contextPalette.dot}`}
            aria-hidden="true"
          />
          <span className="truncate font-medium text-slate-100">
            {switchTarget}
          </span>
          {triggerDetail && (
            <span className="truncate text-[10px] text-slate-400">
              · {triggerDetail}
            </span>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-1">
          <span className="font-mono text-[9.5px] text-slate-500">
            {timeLabel}
          </span>
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => onDismiss(card.id)}
            aria-label="Dismiss context switch"
            className="rounded p-0.5 text-slate-500 opacity-0 transition hover:bg-white/10 hover:text-slate-200 group-hover:opacity-100"
          >
            <X className="h-3 w-3" />
          </button>
        </div>
      </article>
    );
  }

  const isPasteTarget =
    activeTargetKind === "focusedAppPaste" ||
    activeTargetKind === "focusedAppAiDraft";

  const copyAction = card.actions.find((a) => a.kind === "copy");
  const pasteAction = card.actions.find(
    (a) =>
      a.kind === "sendToAgent" &&
      activeTargetKind !== undefined &&
      activeTargetKind !== "directVlm"
  );
  const extraActions = card.actions.filter(
    (a) =>
      a.kind !== "copy" && a.kind !== "sendToAgent" && a.kind !== "dismiss"
  );

  const accentBorder =
    card.status === "error"
      ? "border-l-rose-400 border-rose-500/35 bg-rose-950/35"
      : card.status === "streaming"
        ? kind === "dictation"
          ? "border-l-rose-400 border-rose-400/35 bg-[#19141d]"
          : "border-l-sky-400 border-sky-400/35 bg-[#121a28]"
        : kind === "dictation"
          ? "border-l-emerald-400/80 border-white/[0.09] bg-[#141923]"
          : kind === "screenshot"
            ? "border-l-amber-400/80 border-white/[0.09] bg-[#141923]"
            : kind === "paste"
              ? "border-l-violet-400/80 border-white/[0.09] bg-[#141923]"
              : "border-l-sky-400/80 border-white/[0.09] bg-[#141923]";

  const kindIcon =
    card.status === "error" ? (
      <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-rose-400" />
    ) : card.status === "streaming" ? (
      <Loader2
        className={`h-3.5 w-3.5 shrink-0 animate-spin ${
          kind === "dictation" ? "text-rose-400" : "text-sky-400"
        }`}
      />
    ) : kind === "dictation" ? (
      <Mic className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
    ) : kind === "screenshot" ? (
      <Camera className="h-3.5 w-3.5 shrink-0 text-amber-400" />
    ) : kind === "paste" ? (
      <ClipboardPaste className="h-3.5 w-3.5 shrink-0 text-violet-300" />
    ) : (
      <Sparkles className="h-3.5 w-3.5 shrink-0 text-sky-400" />
    );

  const labelText = isRecordCard
    ? card.source === "call:questions"
      ? "What to Ask"
      : card.source === "call:summary"
        ? "Summary"
        : card.source === "call:flagged"
          ? "Flagged Recap"
          : isRecordAutoAction
            ? "Live Answer"
            : "Answer"
    : kind === "dictation"
      ? card.status === "streaming"
        ? "Live Dictation"
        : "Dictation"
      : kind === "screenshot"
        ? "Screenshot"
        : card.title;

  return (
    <article
      className={`group rounded-xl border border-l-[3px] px-3.5 py-2.5 transition-colors ${accentBorder} ${
        card.status !== "streaming" ? "hud-card-idle" : ""
      }`}
    >
      {/* Compact Single-Line Header: Icon + Label + Target/Speed + Timestamp + Quiet Inline Actions */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 flex-1 items-center gap-1.5">
          {kindIcon}
          <span className="shrink-0 text-[11.5px] font-semibold tracking-tight text-slate-200">
            {labelText}
          </span>
          {!isRecordCard && !hideContextBadge && (appBadge || contextLabel) && (
            <span
              className={`inline-flex max-w-[200px] items-center gap-1 truncate rounded-md border px-1.5 py-0.5 text-[10px] font-medium ${
                contextLabel
                  ? contextPalette.pill
                  : "border-white/10 bg-white/[0.08] text-slate-200"
              }`}
              title={[appBadge, contextLabel, windowSnippet, ctxMeta?.url]
                .filter(Boolean)
                .join(" · ")}
            >
              {contextLabel && (
                <span
                  className={`h-1.5 w-1.5 shrink-0 rounded-full ${contextPalette.dot}`}
                />
              )}
              <span className="truncate">
                {contextLabel
                  ? appBadge
                    ? `${appBadge} · ${contextLabel}`
                    : contextLabel
                  : appBadge}
              </span>
            </span>
          )}
          {!isRecordCard && meta.speed && (
            <span className="shrink-0 font-mono text-[10px] text-slate-400">
              {meta.speed}
            </span>
          )}
          {ctxMeta?.corrected && (
            <span
              title="Correction learned for future voice passes"
              className="shrink-0 rounded border border-emerald-400/30 bg-emerald-500/15 px-1.5 py-0.2 text-[9.5px] font-medium text-emerald-300"
            >
              Learned
            </span>
          )}
          {flaggedReproPath && (
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => onOpenReprosFolder?.()}
              title={`Saved audio clip & log: ${flaggedReproPath}${ctxMeta?.dictationFlaggedNote ? ` · Note: "${ctxMeta.dictationFlaggedNote}"` : ""} (click to open folder)`}
              className="inline-flex shrink-0 items-center gap-1 rounded border border-amber-400/35 bg-amber-500/15 px-1.5 py-0.2 text-[9.5px] font-medium text-amber-200 transition hover:bg-amber-500/25"
            >
              <FolderOpen className="h-2.5 w-2.5" />
              <span>
                Clip saved
                {flaggedAudioSecs && flaggedAudioSecs > 0
                  ? ` · ${flaggedAudioSecs.toFixed(1)}s`
                  : ""}
              </span>
            </button>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-0.5">
          {timeLabel && (
            <span className="mr-1 font-mono text-[10px] text-slate-500">
              {timeLabel}
            </span>
          )}

          {kind === "dictation" &&
            card.status !== "error" &&
            onFlagDrop &&
            !editing && (
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => {
                  setFlagging((prev) => !prev);
                }}
                aria-label="Report dictation issue and save audio clip"
                title="Report missed or misheard word (saves last 15s audio + log)"
                className={`rounded-md p-1 transition ${
                  flagging || flaggedReproPath
                    ? "bg-amber-500/20 text-amber-300"
                    : "text-slate-400 hover:bg-amber-500/20 hover:text-amber-200"
                }`}
              >
                <Flag className="h-3.5 w-3.5" />
              </button>
            )}

          {kind === "dictation" &&
            card.status !== "streaming" &&
            card.status !== "error" &&
            !!card.markdown.trim() &&
            onFixTranscript &&
            !editing && (
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={startEditing}
                aria-label="Fix transcript to teach voice profile"
                title="Fix misheard word (teaches your voice profile)"
                className="rounded-md p-1 text-slate-400 transition hover:bg-emerald-500/20 hover:text-emerald-200"
              >
                <Pencil className="h-3.5 w-3.5" />
              </button>
            )}

          {card.status !== "streaming" && copyAction && (
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() =>
                handleCopy(copyAction.payload || card.markdown, copyAction)
              }
              aria-label="Copy entry"
              title="Copy"
              className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-white"
            >
              {copied ? (
                <Check className="h-3.5 w-3.5 text-emerald-400" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
            </button>
          )}

          {card.status !== "streaming" && pasteAction && (
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => onAction(card, pasteAction)}
              aria-label={isPasteTarget ? "Paste into focused app" : pasteAction.label}
              title={
                isPasteTarget
                  ? `Re-paste into focused app (${pasteShortcutLabel(detectIsMac())})`
                  : pasteAction.label
              }
              className="rounded-md p-1 text-slate-400 transition hover:bg-sky-500/20 hover:text-sky-200"
            >
              {isPasteTarget ? (
                <ClipboardPaste className="h-3.5 w-3.5" />
              ) : (
                <Send className="h-3.5 w-3.5" />
              )}
            </button>
          )}

          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => onDismiss(card.id)}
            aria-label="Remove log entry"
            title="Remove"
            className="rounded-md p-1 text-slate-500 transition hover:bg-white/10 hover:text-slate-200"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Subtle App Window / Talking-To Context Line */}
      {!isRecordCard && (windowSnippet || talkingTo) && (
        <div
          className="mt-1 flex items-center gap-1.5 truncate text-[10.5px] text-slate-400"
          title={[appBadge, windowSnippet, talkingTo, ctxMeta?.url]
            .filter(Boolean)
            .join(" · ")}
        >
          {windowSnippet && <span className="truncate">{windowSnippet}</span>}
          {windowSnippet && talkingTo && (
            <span className="shrink-0 text-slate-600">→</span>
          )}
          {talkingTo && (
            <span className="truncate text-slate-300">{talkingTo}</span>
          )}
        </div>
      )}

      {/* Automatic Dropped-Word / Dictation Anomaly Alert Pill */}
      {dictationAlert && (
        <div
          className="mt-1.5 flex items-center justify-between gap-2 rounded-lg border border-amber-400/30 bg-amber-500/10 px-2 py-1 text-[10.5px] text-amber-200"
          title={dictationAlert.detail}
        >
          <span className="flex min-w-0 items-center gap-1.5 truncate">
            <AlertTriangle className="h-3 w-3 shrink-0 text-amber-300" />
            <span className="truncate font-medium">{dictationAlert.label}</span>
          </span>
          {onFlagDrop && !flaggedReproPath && !flagging && (
            <button
              type="button"
              disabled={savingFlag}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => void submitFlagDrop("")}
              className="shrink-0 rounded border border-amber-400/35 bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-medium text-amber-100 transition hover:bg-amber-500/30 disabled:opacity-50"
            >
              {savingFlag ? "Saving..." : "Save clip"}
            </button>
          )}
        </div>
      )}

      {/* Inline Issue Report Composer (saves last 15s audio + pass-by-pass log) */}
      {flagging && (
        <div className="mt-1.5 flex items-center gap-1.5 rounded-lg border border-amber-400/35 bg-slate-950/85 px-2 py-1.5">
          <Flag className="h-3 w-3 shrink-0 text-amber-300" />
          <input
            ref={flagInputRef}
            type="text"
            value={flagNote}
            onChange={(e) => setFlagNote(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                void submitFlagDrop();
              } else if (e.key === "Escape") {
                e.preventDefault();
                setFlagging(false);
                setFlagNote("");
              }
            }}
            placeholder="What was missed or misheard? (optional — Enter to save)"
            className="min-w-0 flex-1 bg-transparent text-[11px] text-white placeholder:text-slate-500 focus:outline-none"
          />
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => {
              setFlagging(false);
              setFlagNote("");
            }}
            className="rounded px-1.5 py-0.5 text-[10px] text-slate-400 hover:bg-white/10 hover:text-slate-200"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={savingFlag}
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => void submitFlagDrop()}
            className="rounded border border-amber-400/40 bg-amber-500/20 px-2 py-0.5 text-[10px] font-medium text-amber-100 hover:bg-amber-500/30 disabled:opacity-50"
          >
            {savingFlag ? "Saving..." : "Save Clip"}
          </button>
        </div>
      )}

      {/* Clean Question / Triggering Transcript Quote for Record Conversation Cards */}
      {recordPromptSubtitle && (
        <div
          className={`mt-1.5 rounded-lg border px-2.5 py-1.5 text-[11.5px] leading-snug ${
            isRecordAutoAction
              ? "border-emerald-400/20 bg-emerald-500/[0.06] text-emerald-100/90"
              : "border-sky-400/25 bg-sky-500/[0.08] text-sky-100"
          }`}
        >
          <span
            className={`mr-1.5 text-[10px] font-semibold uppercase tracking-wide ${
              isRecordAutoAction ? "text-emerald-300/85" : "text-sky-300/90"
            }`}
          >
            {isRecordAutoAction ? "On" : "You"}
          </span>
          <span>
            {isRecordAutoAction
              ? `“${recordPromptSubtitle}”`
              : recordPromptSubtitle}
          </span>
        </div>
      )}

      {/* Warning/Info Note only when relevant (e.g. clipboard fallback) */}
      {meta.note &&
        card.status === "info" &&
        !meta.target && (
          <p className="mt-1 text-[11px] leading-snug text-amber-200/85">
            {meta.note}
          </p>
        )}

      {/* High-Contrast, Generously Spaced Body */}
      <div
        className={`mt-1.5 break-words [overflow-wrap:anywhere] ${
          isPlainTextBody
            ? card.status === "streaming"
              ? "text-[13.5px] font-normal leading-[1.6] text-white"
              : "text-[13px] font-normal leading-[1.6] text-slate-100"
            : "hud-markdown text-[13px] leading-[1.6] text-slate-100"
        }`}
      >
        {editing ? (
          <div className="space-y-1.5">
            <textarea
              ref={editInputRef}
              rows={2}
              value={editDraft}
              onChange={(e) => setEditDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void submitFix();
                } else if (e.key === "Escape") {
                  e.preventDefault();
                  cancelEditing();
                }
              }}
              className="w-full resize-none rounded-lg border border-emerald-400/40 bg-slate-950/90 px-2.5 py-1.5 text-[13px] leading-snug text-white focus:border-emerald-400 focus:outline-none"
            />
            <div className="flex items-center justify-between gap-2 text-[10.5px]">
              <span className="text-slate-400">
                Enter to save & teach voice profile · Esc to cancel
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={cancelEditing}
                  className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-0.5 text-slate-300 hover:bg-white/10"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={savingFix}
                  onClick={() => void submitFix()}
                  className="rounded-md border border-emerald-400/40 bg-emerald-500/20 px-2 py-0.5 font-medium text-emerald-200 hover:bg-emerald-500/30 disabled:opacity-50"
                >
                  {savingFix ? "Saving..." : "Save Fix"}
                </button>
              </div>
            </div>
          </div>
        ) : card.markdown ? (
          isPlainTextBody ? (
            <p className="whitespace-pre-wrap">{card.markdown}</p>
          ) : (
            <Suspense
              fallback={<p className="whitespace-pre-wrap">{card.markdown}</p>}
            >
              <LazyMarkdownContent
                markdown={card.markdown}
                streaming={card.status === "streaming"}
              />
            </Suspense>
          )
        ) : (
          <span className="italic text-slate-400">
            {card.status === "streaming"
              ? kind === "dictation"
                ? "Listening..."
                : "Thinking..."
              : "No content."}
          </span>
        )}
      </div>

      {/* Extra non-standard actions (Webhooks, Reply by Voice) */}
      {extraActions.length > 0 && card.status !== "streaming" && (
        <div className="mt-2 flex flex-wrap items-center gap-1.5">
          {extraActions.map((action) => (
            <button
              type="button"
              key={action.id}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => onAction(card, action)}
              className="inline-flex items-center gap-1 rounded-lg border border-white/12 bg-white/[0.05] px-2 py-1 text-[11px] font-medium text-slate-200 transition hover:bg-white/12 hover:text-white"
            >
              {action.kind === "runWebhook" && <Webhook className="h-3 w-3" />}
              {action.kind === "replyByVoice" && <Mic className="h-3 w-3" />}
              {action.label}
            </button>
          ))}
        </div>
      )}
    </article>
  );
});
