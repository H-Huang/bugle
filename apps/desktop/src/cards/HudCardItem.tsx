import { lazy, memo, Suspense, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  Check,
  ClipboardPaste,
  Copy,
  ExternalLink,
  FolderOpen,
  Loader2,
  Mic,
  MousePointerClick,
  Send,
  Sparkles,
  Square,
  ThumbsDown,
  ThumbsUp,
  Volume2,
  Webhook,
  X,
} from "lucide-react";
import { AutoSendRing } from "../components/AutoSendRing";
import { Keycap } from "../components/Keycap";
import { getContextPalette } from "../lib/contextColor";
import { formatShortTime, useTransientFlag } from "../lib/hooks";
import {
  formatContextChipParts,
  isRedundantAppSubContext,
  resolveDistinctSubContext,
} from "../lib/hudSurface";
import { detectIsMac, pasteShortcutLabel } from "../lib/platform";
import {
  DEFAULT_ASK_SEND_KEYWORD,
  formatSaySendKeywords,
  parseSendKeywordOptions,
} from "../lib/sendKeywords";
import {
  DICTATION_FEEDBACK_OPTIONS,
  POSITIVE_FEEDBACK_TAG,
  formatFeedbackTagLabel,
  type DictationFeedbackTag,
} from "../lib/dictationFeedback";
import { api } from "../lib/ipc";
import type { AgentTargetKind, HudCard, HudCardAction } from "../types";

const LazyMarkdownContent = lazy(() => import("./MarkdownContent"));

interface Props {
  card: HudCard;
  activeTargetKind?: AgentTargetKind;
  hideContextBadge?: boolean;
  onDismiss: (cardId: string) => void;
  onCopy: (text: string) => void | boolean | Promise<void | boolean>;
  onAction: (card: HudCard, action: HudCardAction) => void;
  onFlagDrop?: (args: {
    cardId: string;
    expectedNote?: string | null;
    correctedText?: string | null;
    feedbackTags?: string[] | null;
  }) => Promise<boolean | void> | boolean | void;
  onOpenReprosFolder?: () => void;
  sendAskHotkeyLabel?: string;
  cancelAutoSendHotkeyLabel?: string;
  sendKeywords?: string[];
  onSendAskVoice?: () => void;
  onCancelAutoSend?: () => void;
  onAskDraft?: (prompt: string) => void;
  isSpeaking?: boolean;
  onSpeak?: (cardId: string, text: string) => void;
  onStopSpeaking?: () => void;
  onReopenExplain?: (cardId: string) => void;
  autoFlag?: boolean;
  onAutoFlagConsumed?: () => void;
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
  onFlagDrop,
  onOpenReprosFolder,
  sendAskHotkeyLabel,
  cancelAutoSendHotkeyLabel,
  sendKeywords,
  onSendAskVoice,
  onCancelAutoSend,
  onAskDraft,
  isSpeaking = false,
  onSpeak,
  onStopSpeaking,
  onReopenExplain,
  autoFlag,
  onAutoFlagConsumed,
}: Props) {
  const [copied, triggerCopied] = useTransientFlag(1400);
  const [flagging, setFlagging] = useState(false);
  const [flagOriginalText, setFlagOriginalText] = useState("");
  const [editDraft, setEditDraft] = useState("");
  const [flagNote, setFlagNote] = useState("");
  const [selectedFeedbackTags, setSelectedFeedbackTags] = useState<
    DictationFeedbackTag[]
  >([]);
  const [savingFlag, setSavingFlag] = useState(false);
  const editInputRef = useRef<HTMLTextAreaElement | null>(null);
  const flagInputRef = useRef<HTMLInputElement | null>(null);

  const canEditTranscript = card.status !== "error";

  const openFlagComposer = () => {
    setFlagOriginalText(card.markdown);
    setEditDraft(card.markdown);
    setFlagNote("");
    setSelectedFeedbackTags([]);
    setFlagging(true);
  };

  const closeFlagComposer = () => {
    setFlagging(false);
    setFlagOriginalText("");
    setEditDraft("");
    setFlagNote("");
    setSelectedFeedbackTags([]);
  };

  const toggleFeedbackTag = (tag: DictationFeedbackTag) => {
    setSelectedFeedbackTags((prev) =>
      prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag]
    );
  };

  useEffect(() => {
    if (autoFlag && !flagging) {
      setFlagOriginalText(card.markdown);
      setEditDraft(card.markdown);
      setFlagNote("");
      setSelectedFeedbackTags([]);
      setFlagging(true);
      onAutoFlagConsumed?.();
    }
  }, [autoFlag, flagging, card.markdown, onAutoFlagConsumed]);

  useEffect(() => {
    if (!flagging) return;
    if (canEditTranscript && editInputRef.current) {
      editInputRef.current.focus();
      editInputRef.current.setSelectionRange(
        editInputRef.current.value.length,
        editInputRef.current.value.length
      );
    } else if (flagInputRef.current) {
      flagInputRef.current.focus();
    }
  }, [flagging, canEditTranscript]);

  const hasTranscriptEdit =
    canEditTranscript &&
    Boolean(editDraft.trim()) &&
    editDraft.trim() !== flagOriginalText.trim();

  const submitFlagDrop = async (opts?: {
    overrideNote?: string;
    overrideTags?: string[];
    skipEdit?: boolean;
  }) => {
    if (!onFlagDrop || savingFlag) return;
    setSavingFlag(true);
    try {
      const note = (opts?.overrideNote ?? flagNote).trim();
      const tags = opts?.overrideTags ?? selectedFeedbackTags;
      const edited =
        !opts?.skipEdit && hasTranscriptEdit ? editDraft.trim() : null;
      const ok = await onFlagDrop({
        cardId: card.id,
        expectedNote: note || null,
        correctedText: edited,
        ...(tags.length > 0 ? { feedbackTags: tags } : {}),
      });
      if (ok !== false) {
        closeFlagComposer();
      }
    } finally {
      setSavingFlag(false);
    }
  };

  const handleCopy = async (text: string, action?: HudCardAction) => {
    try {
      const result = await onCopy(text);
      if (result === false) return;
      triggerCopied();
      if (action) {
        onAction(card, action);
      }
    } catch {
      // Caller notifies on error; avoid flashing a false-positive copied checkmark.
    }
  };

  const kind = classifyCard(card);
  const isAskListeningCard = card.source === "ask-listening";
  const isAskDraftCard = card.source === "ask-draft";
  const isRecordCard =
    !card.source.startsWith("call-inspect:") &&
    (card.source.startsWith("call:") || card.metadata?.targetMode === "call");
  const isRecordAutoAction =
    card.source === "call:auto" ||
    card.source === "call:answer" ||
    card.source === "call:questions" ||
    card.source === "call:summary" ||
    card.source === "call:flagged";
  const rawSubtitle = card.subtitle?.trim() || "";
  const isGenericStatusSubtitle =
    !rawSubtitle ||
    rawSubtitle === "Using visible screen context" ||
    rawSubtitle === "Finalizing question..." ||
    rawSubtitle.startsWith("Listening about ") ||
    rawSubtitle.startsWith("Draft from ");
  const promptSubtitle =
    !isAskListeningCard &&
    !isAskDraftCard &&
    kind === "ai" &&
    !isGenericStatusSubtitle
      ? rawSubtitle
      : null;
  const isLogEntry = kind === "dictation" || kind === "screenshot" || kind === "paste";
  const isPlainTextBody =
    isAskListeningCard ||
    isAskDraftCard ||
    (isLogEntry &&
      kind !== "screenshot" &&
      card.status !== "error" &&
      card.status !== "info");
  const meta = extractCompactMeta(card.subtitle);
  const ctxMeta = card.metadata ?? undefined;
  const fastAction = ctxMeta?.fastAction ?? null;
  const [clickingFastAction, setClickingFastAction] = useState(false);
  const [fastActionError, setFastActionError] = useState<string | null>(null);
  useEffect(() => {
    setFastActionError(null);
  }, [card.id, fastAction?.executed]);
  const autoSendArmedOnly = Boolean(
    (isAskListeningCard || card.source === "live-dictation") &&
      card.status === "streaming" &&
      ctxMeta?.autoSendArmedOnly
  );
  const autoSendTotalMs =
    (isAskListeningCard || card.source === "live-dictation") &&
    card.status === "streaming" &&
    !autoSendArmedOnly &&
    typeof ctxMeta?.autoSendTotalMs === "number" &&
    ctxMeta.autoSendTotalMs > 0 &&
    typeof ctxMeta?.autoSendStartedAtMs === "number"
      ? ctxMeta.autoSendTotalMs
      : null;
  const autoSendStartedAtMs =
    autoSendTotalMs !== null && typeof ctxMeta?.autoSendStartedAtMs === "number"
      ? ctxMeta.autoSendStartedAtMs
      : null;
  const hasTimedAutoSend =
    autoSendTotalMs !== null && autoSendStartedAtMs !== null;
  const resolvedSendKeywords =
    sendKeywords ?? parseSendKeywordOptions(DEFAULT_ASK_SEND_KEYWORD, 2);
  const saySendKeywordHint = formatSaySendKeywords(resolvedSendKeywords);
  const dictationAlert =
    kind === "dictation"
      ? summarizeDictationAlert(
          ctxMeta?.dictationDroppedWords,
          ctxMeta?.dictationAnomalies
        )
      : null;
  const flaggedReproPath = ctxMeta?.dictationFlaggedPath ?? null;
  const flaggedAudioSecs = ctxMeta?.dictationFlaggedAudioSecs ?? null;
  const feedbackSentiment: "up" | "down" | null =
    ctxMeta?.dictationFeedbackSentiment ??
    (ctxMeta?.dictationFlaggedTags?.length === 1 &&
    ctxMeta.dictationFlaggedTags[0] === POSITIVE_FEEDBACK_TAG
      ? "up"
      : flaggedReproPath
        ? "down"
        : null);
  const appBadge = ctxMeta?.appName?.trim() || meta.target;
  const distinctSubContext = resolveDistinctSubContext(
    appBadge,
    ctxMeta?.contextLabel,
    ctxMeta?.windowTitle
  );
  const contextLabel = distinctSubContext.isStructured
    ? distinctSubContext.label
    : undefined;
  const contextPalette = getContextPalette(
    ctxMeta?.contextKey || contextLabel || appBadge
  );
  const windowSnippet =
    !distinctSubContext.isStructured && distinctSubContext.label
      ? distinctSubContext.label
      : undefined;
  const rawTalkingTo = ctxMeta?.talkingTo?.trim();
  const rawWindowTitle = ctxMeta?.windowTitle?.trim();
  const talkingTo =
    rawTalkingTo &&
    !isRedundantAppSubContext(appBadge, rawTalkingTo) &&
    rawTalkingTo !== `${appBadge} — ${rawWindowTitle ?? ""}` &&
    rawTalkingTo !== `${appBadge} · ${rawWindowTitle ?? ""}` &&
    rawTalkingTo !== `${appBadge} — ${windowSnippet ?? ""}` &&
    rawTalkingTo !== `${appBadge} · ${contextLabel ?? ""}`
      ? rawTalkingTo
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
        className="group flex min-w-0 items-center justify-between gap-2 overflow-hidden rounded-lg border border-white/[0.06] bg-white/[0.025] px-2.5 py-1.5 text-[11px] text-slate-300 transition hover:border-white/[0.12] hover:bg-white/[0.045]"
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

  const labelText = isAskListeningCard
    ? "Ask HUD · Listening"
    : isRecordCard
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

  const showContextPill =
    !isRecordCard && !hideContextBadge && Boolean(appBadge || contextLabel);
  const contextChip = formatContextChipParts(appBadge, contextLabel, {
    includeApp: true,
  });
  const contextPillText = contextChip.full;
  const showAutoSendStatusPill =
    !hasTimedAutoSend &&
    !autoSendArmedOnly &&
    (ctxMeta?.autoSendStatus === "sent" ||
      ctxMeta?.autoSendStatus === "accelerated");
  const autoSendTargetRepeatsContext = Boolean(
    showContextPill &&
      ctxMeta?.autoSendTarget &&
      contextPillText &&
      ctxMeta.autoSendTarget.trim().toLowerCase() ===
        contextPillText.trim().toLowerCase()
  );
  const showMetaChipRow = Boolean(showContextPill || ctxMeta?.corrected);
  const showDictationFeedbackFooter = Boolean(
    (kind === "dictation" && card.status !== "error" && onFlagDrop) ||
      flaggedReproPath
  );

  return (
    <article
      className={`group min-w-0 overflow-hidden rounded-xl border border-l-[3px] px-3 py-2.5 transition-colors ${accentBorder} ${
        card.status !== "streaming" ? "hud-card-idle" : ""
      }`}
    >
      {/* Row 1: Single-line Header — Icon + Label + Status/Speed on left, Timestamp + Compact Actions on right */}
      <div className="flex min-w-0 items-center justify-between gap-2">
        <div className="flex min-w-0 flex-1 items-center gap-1.5 overflow-hidden">
          {kindIcon}
          <span className="min-w-0 truncate text-[11.5px] font-semibold tracking-tight text-slate-200">
            {labelText}
          </span>
          {showAutoSendStatusPill && (
            <span
              data-testid="auto-send-status-pill"
              title={
                ctxMeta?.autoSendStatus === "accelerated"
                  ? `Sent to ${ctxMeta.autoSendTarget || contextPillText || "previous context"} on switch`
                  : `Submitted to ${ctxMeta?.autoSendTarget || contextPillText || "app"}`
              }
              className="inline-flex shrink-0 items-center gap-0.5 rounded border border-emerald-400/25 bg-emerald-500/10 px-1.5 py-[1px] text-[9.5px] font-medium text-emerald-200"
            >
              <Check className="h-2.5 w-2.5 shrink-0" />
              <span>
                {ctxMeta?.autoSendStatus === "accelerated"
                  ? "Sent on switch"
                  : "Sent"}
              </span>
            </span>
          )}
          {!isRecordCard && meta.speed && (
            <span className="shrink-0 font-mono text-[10px] text-slate-500">
              {meta.speed}
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-0.5">
          {isAskListeningCard && onSendAskVoice && (
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={onSendAskVoice}
              aria-label={`Send spoken question${sendAskHotkeyLabel ? ` (${sendAskHotkeyLabel})` : ""}`}
              title={`Send spoken question to Ask HUD${sendAskHotkeyLabel ? ` (${sendAskHotkeyLabel})` : ""}`}
              className="mr-1 inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-sky-400/40 bg-sky-500/20 px-2 py-0.5 text-[10px] font-medium text-sky-100 transition hover:bg-sky-500/35"
            >
              <Send className="h-2.5 w-2.5 shrink-0" />
              <span>Send</span>
              {sendAskHotkeyLabel && (
                <Keycap label={sendAskHotkeyLabel} size="xs" tone="sky" />
              )}
            </button>
          )}

          {isAskDraftCard && onAskDraft && card.markdown.trim() && (
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => onAskDraft(card.markdown.trim())}
              aria-label="Send draft to Ask HUD"
              title="Send this unsent draft to Ask HUD with current screen context"
              className="mr-1 inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-sky-400/35 bg-sky-500/18 px-2 py-0.5 text-[10px] font-medium text-sky-100 transition hover:bg-sky-500/30"
            >
              <Send className="h-2.5 w-2.5 shrink-0" />
              <span>Ask HUD</span>
            </button>
          )}

          {card.source === "anchor-pill" &&
            card.status !== "streaming" &&
            onReopenExplain &&
            card.markdown.trim() && (
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => onReopenExplain(card.id)}
                aria-label="Open in Explain window"
                title="Reopen in floating Explain window"
                className="mr-1 inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-indigo-400/35 bg-indigo-500/18 px-2 py-0.5 text-[10px] font-medium text-indigo-100 transition hover:bg-indigo-500/30"
              >
                <ExternalLink className="h-2.5 w-2.5 shrink-0" />
                <span>Reopen</span>
              </button>
            )}

          {timeLabel && (
            <span className="mr-0.5 shrink-0 whitespace-nowrap font-mono text-[10px] text-slate-500">
              {timeLabel}
            </span>
          )}

          {kind === "ai" &&
            !isAskListeningCard &&
            !isAskDraftCard &&
            card.markdown.trim() &&
            (isSpeaking && onStopSpeaking ? (
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={onStopSpeaking}
                aria-label="Stop speaking reply"
                title="Stop spoken reply"
                className="mr-0.5 inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-emerald-400/40 bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-medium text-emerald-100 transition hover:bg-emerald-500/35"
              >
                <Volume2 className="h-3 w-3 shrink-0 animate-pulse text-emerald-300" />
                <span>Stop</span>
                <Square className="h-2 w-2 shrink-0 fill-current" />
              </button>
            ) : card.status !== "streaming" && onSpeak ? (
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => onSpeak(card.id, card.markdown)}
                aria-label="Read reply aloud"
                title="Listen to reply"
                className="rounded-md p-1 text-slate-500 transition hover:bg-sky-500/20 hover:text-sky-200 group-hover:text-slate-300"
              >
                <Volume2 className="h-3 w-3" />
              </button>
            ) : null)}

          {card.status !== "streaming" && copyAction && (
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() =>
                handleCopy(copyAction.payload || card.markdown, copyAction)
              }
              aria-label="Copy entry"
              title="Copy"
              className="rounded-md p-1 text-slate-500 transition hover:bg-white/10 hover:text-white group-hover:text-slate-300"
            >
              {copied ? (
                <Check className="h-3 w-3 text-emerald-400" />
              ) : (
                <Copy className="h-3 w-3" />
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
              className="rounded-md p-1 text-slate-500 transition hover:bg-sky-500/20 hover:text-sky-200 group-hover:text-slate-300"
            >
              {isPasteTarget ? (
                <ClipboardPaste className="h-3 w-3" />
              ) : (
                <Send className="h-3 w-3" />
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
            <X className="h-3 w-3" />
          </button>
        </div>
      </div>

      {/* Row 2: Context Badge + Edited/Flagged Chips (full card width so long workspace titles never collide with actions) */}
      {showMetaChipRow && (
        <div className="mt-1 flex min-w-0 flex-wrap items-center gap-1.5">
          {showContextPill && (
            <span
              className={`inline-flex min-w-0 max-w-full items-center gap-1 rounded-md border px-1.5 py-[1px] text-[10px] font-medium ${
                contextLabel
                  ? contextPalette.pill
                  : "border-white/10 bg-white/[0.06] text-slate-300"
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
              <span className="min-w-0 truncate">{contextChip.primary}</span>
              {contextChip.secondary && (
                <span className="shrink-0 max-w-[36%] truncate text-[9.5px] opacity-60">
                  {contextChip.secondary}
                </span>
              )}
            </span>
          )}
          {ctxMeta?.corrected && (
            <span
              title="Transcript edit & diff saved for offline personalization"
              className="shrink-0 rounded border border-emerald-400/30 bg-emerald-500/15 px-1.5 py-[1px] text-[9.5px] font-medium text-emerald-300"
            >
              Edited
            </span>
          )}
        </div>
      )}

      {/* Subtle App Window / Talking-To Context Line (only when genuinely distinct from appBadge/title) */}
      {(() => {
        const visibleTalkingTo =
          talkingTo &&
          kind === "ai" &&
          talkingTo.toLowerCase().startsWith("ask hud")
            ? null
            : talkingTo;
        if (isRecordCard || (!windowSnippet && !visibleTalkingTo)) return null;
        return (
          <div
            className="mt-1 flex min-w-0 items-center gap-1.5 overflow-hidden text-[10.5px] text-slate-400"
            title={[appBadge, windowSnippet, visibleTalkingTo, ctxMeta?.url]
              .filter(Boolean)
              .join(" · ")}
          >
            {windowSnippet && (
              <span className="min-w-0 truncate">{windowSnippet}</span>
            )}
            {windowSnippet && visibleTalkingTo && (
              <span className="shrink-0 text-slate-600">→</span>
            )}
            {visibleTalkingTo && (
              <span className="min-w-0 truncate text-slate-300">
                {visibleTalkingTo}
              </span>
            )}
          </div>
        );
      })()}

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
              onClick={() => void submitFlagDrop({ overrideNote: "", skipEdit: true })}
              className="shrink-0 rounded border border-amber-400/35 bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-medium text-amber-100 transition hover:bg-amber-500/30 disabled:opacity-50"
            >
              {savingFlag ? "Saving..." : "Save clip"}
            </button>
          )}
        </div>
      )}

      {/* Clean User Question / Triggering Transcript Quote for Ask HUD & Record Cards */}
      {promptSubtitle && (
        <div
          className={`mt-1.5 min-w-0 break-words [overflow-wrap:anywhere] rounded-lg border px-2.5 py-1.5 text-[11.5px] leading-snug ${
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
          <span className="whitespace-pre-wrap">
            {isRecordAutoAction ? `“${promptSubtitle}”` : promptSubtitle}
          </span>
        </div>
      )}

      {/* Subtle status hint while live-previewing spoken Ask HUD question or unsent draft */}
      {(isAskListeningCard || isAskDraftCard) && rawSubtitle && (
        <p className="mt-1 text-[10.5px] text-sky-200/80">{rawSubtitle}</p>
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
        {flagging ? (
          <div
            data-testid="dictation-flag-composer"
            className="space-y-2 rounded-lg border border-amber-400/35 bg-slate-950/90 p-2"
          >
            {canEditTranscript && (
              <div className="space-y-1">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[10px]">
                  <span className="font-medium text-slate-300">
                    Edit transcript (optional)
                  </span>
                  {hasTranscriptEdit && (
                    <span className="rounded bg-emerald-500/20 px-1.5 py-[1px] font-medium text-emerald-300">
                      Diff ready
                    </span>
                  )}
                </div>
                <textarea
                  ref={editInputRef}
                  aria-label="Edit transcript"
                  rows={2}
                  value={editDraft}
                  placeholder="Type what you meant to say..."
                  onChange={(e) => setEditDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                      e.preventDefault();
                      void submitFlagDrop();
                    } else if (e.key === "Escape") {
                      e.preventDefault();
                      closeFlagComposer();
                    }
                  }}
                  className="w-full resize-none rounded-md border border-white/12 bg-black/40 px-2 py-1.5 text-[12.5px] leading-snug text-white focus:border-amber-400/60 focus:outline-none"
                />
              </div>
            )}

            <div
              data-testid="dictation-feedback-chips"
              className="flex flex-wrap items-center gap-1"
            >
              {DICTATION_FEEDBACK_OPTIONS.map((opt) => {
                const selected = selectedFeedbackTags.includes(opt.id);
                return (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={selected}
                    title={opt.hint}
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => toggleFeedbackTag(opt.id)}
                    className={`rounded-full border px-2 py-0.5 text-[10px] font-medium transition ${
                      selected
                        ? "border-amber-400/60 bg-amber-500/25 text-amber-100"
                        : "border-white/12 bg-white/[0.04] text-slate-300 hover:border-amber-400/35 hover:bg-amber-500/10 hover:text-amber-100"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>

            <div className="flex items-center gap-1.5 rounded-md border border-white/10 bg-black/35 px-2 py-1">
              <ThumbsDown className="h-3 w-3 shrink-0 text-amber-300" />
              <input
                ref={flagInputRef}
                type="text"
                aria-label="Describe what went wrong"
                value={flagNote}
                onChange={(e) => setFlagNote(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void submitFlagDrop();
                  } else if (e.key === "Escape") {
                    e.preventDefault();
                    closeFlagComposer();
                  }
                }}
                placeholder="Describe what went wrong? (optional)"
                className="min-w-0 flex-1 bg-transparent text-[11px] text-white placeholder:text-slate-500 focus:outline-none"
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-[10px]">
              <span className="text-slate-400">
                Saves audio, transcript{hasTranscriptEdit ? " + edit diff" : ""} &amp; note for offline learning
              </span>
              <div className="flex shrink-0 items-center gap-1.5">
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={closeFlagComposer}
                  className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-0.5 text-slate-300 hover:bg-white/10"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={savingFlag}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => void submitFlagDrop()}
                  className="rounded-md border border-amber-400/45 bg-amber-500/20 px-2 py-0.5 font-medium text-amber-100 hover:bg-amber-500/30 disabled:opacity-50"
                >
                  {savingFlag
                    ? "Saving..."
                    : hasTranscriptEdit
                      ? "Save Feedback & Diff"
                      : "Save Feedback"}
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
              ? isAskListeningCard
                ? "Listening... speak your question"
                : kind === "dictation"
                  ? "Listening..."
                  : "Thinking..."
              : "No content."}
          </span>
        )}
      </div>

      {/* Bottom Thumbs Up / Thumbs Down Feedback Row underneath the transcript text */}
      {showDictationFeedbackFooter && (
        <div
          data-testid="dictation-feedback-footer"
          className="mt-1.5 flex flex-wrap items-center gap-1"
        >
          {kind === "dictation" && card.status !== "error" && onFlagDrop && (
            <>
              <button
                type="button"
                disabled={savingFlag}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => {
                  if (flagging) closeFlagComposer();
                  void submitFlagDrop({
                    overrideTags: [POSITIVE_FEEDBACK_TAG],
                    overrideNote: "",
                    skipEdit: true,
                  });
                }}
                aria-label="Thumbs up dictation"
                aria-pressed={feedbackSentiment === "up"}
                title="Good dictation & timing (saves positive example)"
                className={`rounded-md border p-1 transition disabled:opacity-50 ${
                  feedbackSentiment === "up"
                    ? "border-emerald-400/40 bg-emerald-500/20 text-emerald-300"
                    : "border-transparent text-slate-500 hover:border-emerald-400/30 hover:bg-emerald-500/15 hover:text-emerald-200 group-hover:text-slate-400"
                }`}
              >
                <ThumbsUp className="h-3 w-3" />
              </button>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => {
                  if (flagging) {
                    closeFlagComposer();
                  } else {
                    openFlagComposer();
                  }
                }}
                aria-label="Thumbs down or edit dictation"
                aria-pressed={flagging || feedbackSentiment === "down"}
                title="Thumbs down — pick quick tags, edit transcript, or note what went wrong"
                className={`rounded-md border p-1 transition ${
                  flagging || feedbackSentiment === "down" || ctxMeta?.corrected
                    ? "border-amber-400/40 bg-amber-500/20 text-amber-300"
                    : "border-transparent text-slate-500 hover:border-amber-400/30 hover:bg-amber-500/15 hover:text-amber-200 group-hover:text-slate-400"
                }`}
              >
                <ThumbsDown className="h-3 w-3" />
              </button>
            </>
          )}
          {flaggedReproPath && (
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => onOpenReprosFolder?.()}
              title={
                feedbackSentiment === "up"
                  ? `Saved positive example: ${flaggedReproPath} (click to open folder)`
                  : `Saved audio clip, diff & log: ${flaggedReproPath}${ctxMeta?.dictationFlaggedTags?.length ? ` · Tags: ${ctxMeta.dictationFlaggedTags.map(formatFeedbackTagLabel).join(", ")}` : ""}${ctxMeta?.dictationFlaggedNote ? ` · Note: "${ctxMeta.dictationFlaggedNote}"` : ""} (click to open folder)`
              }
              className={`ml-0.5 inline-flex shrink-0 items-center gap-1 rounded border px-1.5 py-[1px] text-[9.5px] font-medium transition ${
                feedbackSentiment === "up"
                  ? "border-emerald-400/35 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25"
                  : "border-amber-400/35 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25"
              }`}
            >
              {feedbackSentiment === "up" ? (
                <ThumbsUp className="h-2.5 w-2.5 shrink-0" />
              ) : (
                <FolderOpen className="h-2.5 w-2.5 shrink-0" />
              )}
              <span>
                {feedbackSentiment === "up" ? (
                  "Good"
                ) : (
                  <>
                    Reported
                    {ctxMeta?.dictationFlaggedTags?.length
                      ? ` · ${ctxMeta.dictationFlaggedTags.map(formatFeedbackTagLabel).join(", ")}`
                      : ""}
                    {flaggedAudioSecs && flaggedAudioSecs > 0
                      ? ` · ${flaggedAudioSecs.toFixed(1)}s`
                      : ""}
                  </>
                )}
              </span>
            </button>
          )}
        </div>
      )}

      {/* Smart Auto-Send / Auto-Submit Circular Countdown Ring */}
      {(hasTimedAutoSend || autoSendArmedOnly) && (
        <div
          data-testid="ask-auto-send-countdown"
          className={`mt-2 flex flex-wrap items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 ${
            autoSendArmedOnly
              ? "border-emerald-400/30 bg-emerald-500/[0.08]"
              : "border-sky-400/30 bg-sky-500/[0.10]"
          }`}
        >
          <div className="flex min-w-0 items-center gap-2">
            <AutoSendRing
              startedAtMs={autoSendStartedAtMs}
              totalMs={autoSendTotalMs}
              armedOnly={autoSendArmedOnly}
              size={28}
            />
            <div className="min-w-0 leading-tight">
              <div className="flex flex-wrap items-center gap-1.5 text-[10.5px]">
                <span
                  className={`truncate font-medium ${
                    autoSendArmedOnly ? "text-emerald-100" : "text-sky-100"
                  }`}
                >
                  {autoSendArmedOnly
                    ? ctxMeta?.autoSendTarget && !autoSendTargetRepeatsContext
                      ? `Ready to send to ${ctxMeta.autoSendTarget}`
                      : "Ready to send"
                    : ctxMeta?.autoSendTarget && !autoSendTargetRepeatsContext
                      ? `Auto-sending to ${ctxMeta.autoSendTarget}…`
                      : "Auto-sending…"}
                </span>
              </div>
              <span
                className={`block text-[9.5px] ${
                  autoSendArmedOnly ? "text-emerald-200/80" : "text-sky-200/80"
                }`}
              >
                {autoSendArmedOnly
                  ? saySendKeywordHint
                    ? `Switch context · ${saySendKeywordHint} · or send now`
                    : "Switch context or send now"
                  : ctxMeta?.autoSendCanAccelerate
                    ? saySendKeywordHint
                      ? `Speak to pause · switch context · ${saySendKeywordHint}`
                      : "Speak to pause · or switch context"
                    : saySendKeywordHint
                      ? `Keep speaking to pause · ${saySendKeywordHint}`
                      : "Keep speaking to pause"}
              </span>
            </div>
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            {onSendAskVoice && (
              <button
                type="button"
                data-testid="auto-send-now-btn"
                onMouseDown={(e) => e.preventDefault()}
                onClick={onSendAskVoice}
                aria-label={`Send now${sendAskHotkeyLabel ? ` (${sendAskHotkeyLabel})` : ""}`}
                className="inline-flex items-center gap-1 rounded-md border border-sky-400/40 bg-sky-500/25 px-2 py-0.5 text-[10px] font-medium text-sky-50 transition hover:bg-sky-500/40"
              >
                <Send className="h-2.5 w-2.5" />
                <span>Send now</span>
                {sendAskHotkeyLabel && (
                  <Keycap label={sendAskHotkeyLabel} size="xs" tone="sky" />
                )}
              </button>
            )}
            {onCancelAutoSend && (
              <button
                type="button"
                data-testid="auto-send-cancel-btn"
                onMouseDown={(e) => e.preventDefault()}
                onClick={onCancelAutoSend}
                aria-label={`Cancel auto-send${!autoSendArmedOnly && cancelAutoSendHotkeyLabel ? ` (${cancelAutoSendHotkeyLabel})` : ""}`}
                className="inline-flex items-center gap-1 rounded-md border border-white/15 bg-white/[0.06] px-2 py-0.5 text-[10px] font-medium text-slate-200 transition hover:bg-white/15 hover:text-white"
              >
                <X className="h-2.5 w-2.5" />
                <span>Cancel</span>
                {!autoSendArmedOnly && cancelAutoSendHotkeyLabel && (
                  <Keycap label={cancelAutoSendHotkeyLabel} size="xs" />
                )}
              </button>
            )}
          </div>
        </div>
      )}

      {/* Fast Visual Action execution & confirmation bar (AX / Vision OCR / VLM) */}
      {fastAction && (
        <div
          data-testid="fast-action-bar"
          className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-sky-400/25 bg-sky-500/[0.08] px-2.5 py-1.5"
        >
          <div className="flex min-w-0 flex-wrap items-center gap-1.5 text-[10.5px] text-slate-200">
            <span className="rounded border border-sky-400/35 bg-sky-500/20 px-1.5 py-0.5 font-semibold uppercase tracking-wide text-sky-100">
              {fastAction.tier === "ax"
                ? "UI Element"
                : fastAction.tier === "ocr"
                  ? "Screen Text"
                  : "Visual AI"}
            </span>
            <span className="font-mono text-slate-300">
              {Math.round(fastAction.confidence * 100)}%
            </span>
            <span className="font-mono text-slate-400">
              ({Math.round(fastAction.x)}, {Math.round(fastAction.y)})
            </span>
            <span className="font-mono text-slate-400">
              {fastAction.elapsedMs} ms
            </span>
          </div>
          {fastAction.kind === "click" &&
            (fastAction.executed ? (
              <span
                data-testid="fast-action-clicked-badge"
                className="inline-flex shrink-0 items-center gap-1 rounded-md border border-emerald-400/25 bg-emerald-500/10 px-2 py-0.5 text-[10.5px] font-medium text-emerald-200"
              >
                <Check className="h-3 w-3" />
                <span>Clicked</span>
              </span>
            ) : (
              <button
                type="button"
                data-testid="fast-action-click-btn"
                disabled={clickingFastAction}
                onMouseDown={(e) => e.preventDefault()}
                onClick={async () => {
                  setClickingFastAction(true);
                  setFastActionError(null);
                  try {
                    const ok = await api.executeFastActionClick({
                      cardId: card.id,
                      targetPid: fastAction.targetPid ?? null,
                      x: fastAction.x,
                      y: fastAction.y,
                      button: fastAction.button ?? "left",
                      clickCount: fastAction.clickCount ?? 1,
                      label: fastAction.label,
                    });
                    if (ok === false) {
                      setFastActionError(
                        "Click could not be delivered (check Accessibility permission or target window)."
                      );
                    }
                  } catch (err) {
                    setFastActionError(
                      err instanceof Error ? err.message : String(err)
                    );
                  } finally {
                    setClickingFastAction(false);
                  }
                }}
                className="inline-flex shrink-0 items-center gap-1 rounded-md border border-emerald-400/45 bg-emerald-500/25 px-2 py-0.5 text-[10.5px] font-medium text-emerald-50 transition hover:bg-emerald-500/40 disabled:opacity-50"
              >
                {clickingFastAction ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <MousePointerClick className="h-3 w-3" />
                )}
                <span>Click Now</span>
              </button>
            ))}
        </div>
      )}
      {fastAction && fastActionError && !fastAction.executed && (
        <div
          data-testid="fast-action-error"
          role="alert"
          className="mt-1 rounded-md border border-rose-400/30 bg-rose-500/10 px-2 py-1 text-[10.5px] text-rose-200"
        >
          Click failed: {fastActionError}
        </div>
      )}

      {/* Extra non-standard actions (Webhooks, Reply by Voice) */}
      {extraActions.length > 0 && card.status !== "streaming" && (
        <div className="mt-2 flex flex-wrap items-center gap-1.5">
          {extraActions.map((action) => {
            let webhookHost: string | null = null;
            if (action.kind === "runWebhook" && action.payload) {
              try {
                webhookHost = new URL(action.payload).host || null;
              } catch {
                webhookHost = null;
              }
            }
            return (
              <button
                type="button"
                key={action.id}
                title={
                  action.kind === "runWebhook" && action.payload
                    ? `POST webhook to ${action.payload}`
                    : action.label
                }
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => onAction(card, action)}
                className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                  action.style === "primary"
                    ? "border-sky-400/40 bg-sky-500/20 text-sky-100 hover:bg-sky-500/30 hover:text-white"
                    : "border-white/12 bg-white/[0.05] text-slate-200 hover:bg-white/12 hover:text-white"
                }`}
              >
                {action.kind === "runWebhook" && <Webhook className="h-3 w-3" />}
                {action.kind === "replyByVoice" && <Mic className="h-3 w-3" />}
                <span>{action.label}</span>
                {webhookHost && (
                  <span className="font-mono text-[10px] opacity-65">
                    ({webhookHost})
                  </span>
                )}
              </button>
            );
          })}
        </div>
      )}
    </article>
  );
});
