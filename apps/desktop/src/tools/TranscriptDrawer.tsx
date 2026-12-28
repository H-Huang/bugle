import {
  createContext,
  memo,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  BookOpen,
  Bug,
  Check,
  ChevronRight,
  Copy,
  ExternalLink,
  Flag,
  FolderOpen,
  Globe,
  HelpCircle,
  Loader2,
  MessageSquareText,
  Mic,
  MicOff,
  Pencil,
  Puzzle,
  Save,
  Scale,
  Send,
  ShieldAlert,
  Sparkles,
  Square,
  Timer,
  Trash2,
  X,
  Zap,
} from "lucide-react";
import { AudioLevelBars } from "./AudioLevelBars";
import { formatShortTime, useTransientFlag } from "../lib/hooks";
import { api } from "../lib/ipc";
import {
  buildTranscriptSections,
  canAttachInlineInterim,
  dedupInlineInterim,
  extractClarifiablePhrases,
  sliceDialInPhrase,
  tokenizeDialInWords,
  type TranscriptSection,
  type TranscriptSectionsSnapshot,
} from "../lib/transcriptSections";
import type {
  CallInspectLens,
  CustomTranscriptAction,
  FlaggedExcerpt,
  InstalledTool,
  RecordAssistMode,
  SavedTranscriptSummary,
  SaveTranscriptContextInput,
  TranscriptSegment,
} from "../types";

const TIMED_RECORD_PRESETS_MIN = [1, 5, 10, 15, 30] as const;
const CONTEXT_CAPTURE_INTERVAL_MS = 20_000;

function formatCountdown(totalSecs: number): string {
  const safe = Math.max(0, Math.floor(totalSecs));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function contextFingerprint(ctx: SaveTranscriptContextInput): string {
  const words = ctx.text
    .trim()
    .split(/\s+/)
    .slice(0, 40)
    .join(" ")
    .toLowerCase();
  return `${ctx.appName.trim().toLowerCase()}|${ctx.windowTitle.trim()}|${(ctx.url ?? "").trim()}|${words}`;
}

function appendUniqueContext(
  list: SaveTranscriptContextInput[],
  next: SaveTranscriptContextInput | null | undefined
): SaveTranscriptContextInput[] {
  if (!next) return list;
  const hasContent =
    Boolean(next.appName.trim()) ||
    Boolean(next.windowTitle.trim()) ||
    Boolean(next.url?.trim()) ||
    Boolean(next.text.trim());
  if (!hasContent) return list;
  if (list.length > 0) {
    const prev = list[list.length - 1];
    if (contextFingerprint(prev) === contextFingerprint(next)) {
      return list;
    }
  }
  if (list.length >= 24) return list;
  return [...list, next];
}

const CALL_BAR_SCALES = [0.45, 0.85, 1.0, 0.7, 0.4] as const;

const REMOTE_SPEAKER_BADGES = [
  "bg-emerald-500/20 text-emerald-300 hover:bg-emerald-500/35",
  "bg-amber-500/20 text-amber-300 hover:bg-amber-500/35",
  "bg-violet-500/20 text-violet-300 hover:bg-violet-500/35",
  "bg-rose-500/20 text-rose-300 hover:bg-rose-500/35",
  "bg-cyan-500/20 text-cyan-300 hover:bg-cyan-500/35",
  "bg-orange-500/20 text-orange-300 hover:bg-orange-500/35",
] as const;

function remoteBadgeClasses(colorIdx?: number | null): string {
  const idx =
    typeof colorIdx === "number" && Number.isFinite(colorIdx)
      ? Math.abs(Math.trunc(colorIdx)) % REMOTE_SPEAKER_BADGES.length
      : 0;
  return REMOTE_SPEAKER_BADGES[idx];
}

function segmentSpeakerLabel(seg: TranscriptSegment): string {
  const custom = seg.speakerLabel?.trim();
  if (custom) return custom;
  return seg.speaker === "system" ? "Them" : "You";
}

interface RemoteSpeakerSummary {
  id: string;
  label: string;
  color?: number | null;
}

interface Props {
  active: boolean;
  /** When true (no answer cards below), expands the transcript viewport to fill the main HUD area. */
  expandToFill?: boolean;
  micActive: boolean;
  autoAnswer: boolean;
  message: string | null;
  recordingContext?: string | null;
  transcripts: TranscriptSegment[];
  interimSystem: string;
  interimSystemAt?: number;
  interimUser: string;
  interimUserAt?: number;
  latencyMs: number | null;
  isStreaming: boolean;
  activeInspectSegmentId?: string | null;
  exploredSegmentIds: Set<string>;
  cachedLensesBySegment?: Map<string, Set<CallInspectLens>>;
  flaggedExcerpts: FlaggedExcerpt[];
  onToggleMic: () => void;
  onToggleAutoAnswer: () => void;
  onAsk: (mode: RecordAssistMode) => void;
  onInspectSegment: (
    seg: TranscriptSegment,
    opts?: {
      lens?: CallInspectLens;
      customQuestion?: string | null;
      force?: boolean;
    }
  ) => void;
  onInspectPhrase: (args: {
    segmentId: string;
    excerpt: string;
    speaker: "user" | "system";
    speakerId?: string | null;
    speakerLabel?: string | null;
    speakerColor?: number | null;
    timestamp?: string;
    isPhrase?: boolean;
    force?: boolean;
    lens?: CallInspectLens;
    customQuestion?: string | null;
  }) => void;
  onToggleFlagSegment: (seg: TranscriptSegment) => void;
  onFlagPhrase: (args: {
    segmentId: string;
    text: string;
    speaker: "user" | "system";
    speakerId?: string | null;
    speakerLabel?: string | null;
    speakerColor?: number | null;
    timestamp?: string;
  }) => void;
  onRemoveFlag: (id: string) => void;
  onClearFlags: () => void;
  onClearTranscripts: () => void;
  onTimedRecordingSaved?: (summary: SavedTranscriptSummary | null) => void;
}

function shortPhraseHash(text: string): string {
  let h = 2166136261;
  const normalized = text.trim().toLowerCase();
  for (let i = 0; i < normalized.length; i++) {
    h ^= normalized.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(36);
}

interface HighlightedSelection {
  text: string;
  segmentId: string;
  speaker: "user" | "system";
  speakerId?: string | null;
  speakerLabel?: string | null;
  speakerColor?: number | null;
  timestamp?: string;
}

function computeFlaggedSpans(
  text: string,
  phrases: string[]
): Array<{ start: number; end: number }> {
  if (phrases.length === 0) return [];
  const lowerText = text.toLowerCase();
  const spans: Array<{ start: number; end: number }> = [];

  for (const phrase of phrases) {
    const clean = phrase.trim();
    if (!clean) continue;
    const needle = clean.toLowerCase();
    let idx = lowerText.indexOf(needle);
    while (idx !== -1) {
      spans.push({ start: idx, end: idx + clean.length });
      idx = lowerText.indexOf(needle, idx + clean.length);
    }
  }
  if (spans.length === 0) return [];

  spans.sort((a, b) => a.start - b.start || b.end - a.end);
  const merged: Array<{ start: number; end: number }> = [];
  for (const span of spans) {
    const last = merged[merged.length - 1];
    if (!last || span.start > last.end) {
      merged.push({ ...span });
    } else if (span.end > last.end) {
      last.end = span.end;
    }
  }
  return merged;
}

function renderTextWithFlaggedPhrases(text: string, phrases: string[]) {
  const merged = computeFlaggedSpans(text, phrases);
  if (merged.length === 0) return text;

  const parts: Array<string | { mark: string; key: number }> = [];
  let cursor = 0;
  for (const span of merged) {
    if (span.start > cursor) {
      parts.push(text.slice(cursor, span.start));
    }
    parts.push({ mark: text.slice(span.start, span.end), key: span.start });
    cursor = span.end;
  }
  if (cursor < text.length) {
    parts.push(text.slice(cursor));
  }

  return parts.map((part, idx) =>
    typeof part === "string" ? (
      <span key={idx}>{part}</span>
    ) : (
      <mark
        key={`m-${part.key}`}
        className="rounded-[2px] bg-amber-400/25 text-amber-100 shadow-[0_0_0_1.5px_rgba(251,191,36,0.25)]"
      >
        {part.mark}
      </mark>
    )
  );
}

type PresetInspectLens = Exclude<CallInspectLens, "custom">;

const CustomTranscriptActionsContext = createContext<{
  actions: CustomTranscriptAction[];
  onRun: (toolId: string, actionId: string, excerpt: string) => void;
}>({
  actions: [],
  onRun: () => {},
});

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

interface InlineExcerptActionsProps {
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

const InlineExcerptActions = memo(function InlineExcerptActions({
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

  const handleSubmit = (e: React.FormEvent) => {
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
                title={isCached ? `${action.hint} · Ready instantly` : action.hint}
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
                customTools.onRun(toolAction.toolId, toolAction.actionId, excerpt);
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

interface TranscriptRowProps {
  section: TranscriptSection;
  isOpen: boolean;
  isExpanded: boolean;
  isExplored: boolean;
  cachedLenses?: Set<CallInspectLens>;
  cachedLensesBySegment?: Map<string, Set<CallInspectLens>>;
  isLineFlagged: boolean;
  flaggedPhrases: string[];
  inlineInterim?: string;
  onRowClick: (seg: TranscriptSegment) => void;
  onSelectAction: (
    seg: TranscriptSegment,
    opts: { lens?: PresetInspectLens; customQuestion?: string }
  ) => void;
  onSelectPhraseAction: (
    seg: TranscriptSegment,
    phrase: string,
    opts: { lens?: PresetInspectLens; customQuestion?: string }
  ) => void;
  onReportMishear: (excerpt: string) => void;
  onQuickFlagMishear?: (section: TranscriptSection, phrase: string) => void;
  onStartWordFix?: (section: TranscriptSection, phrase: string) => void;
  onCloseActions: () => void;
  onToggleFlag: (seg: TranscriptSegment) => void;
  onFlagPhraseText: (seg: TranscriptSegment, phrase: string) => void;
  onEditSpeaker: (speaker: RemoteSpeakerSummary) => void;
}

const TranscriptRow = memo(function TranscriptRow({
  section,
  isOpen,
  isExpanded,
  isExplored,
  cachedLenses,
  cachedLensesBySegment,
  isLineFlagged,
  flaggedPhrases,
  inlineInterim,
  onRowClick,
  onSelectAction,
  onSelectPhraseAction,
  onReportMishear,
  onQuickFlagMishear,
  onStartWordFix,
  onCloseActions,
  onToggleFlag,
  onFlagPhraseText,
  onEditSpeaker,
}: TranscriptRowProps) {
  const seg = section.mergedSegment;
  const isThem = section.speaker === "system";
  const hasAnyFlag = isLineFlagged || flaggedPhrases.length > 0;
  const label = segmentSpeakerLabel(seg);
  const canRename = isThem && Boolean(seg.speakerId);
  const isLive = Boolean(inlineInterim);
  const timeLabel = formatShortTime(section.timestamp);
  const [dialRange, setDialRange] = useState<{
    start: number;
    end: number;
  } | null>(null);

  useEffect(() => {
    if (!isExpanded) {
      setDialRange(null);
    }
  }, [isExpanded]);

  const dialTokens = useMemo(
    () => (isExpanded ? tokenizeDialInWords(section.text) : null),
    [isExpanded, section.text]
  );

  const expandedFlaggedSpans = useMemo(
    () =>
      isExpanded ? computeFlaggedSpans(section.text, flaggedPhrases) : [],
    [isExpanded, section.text, flaggedPhrases]
  );

  const dialedPhrase = useMemo(() => {
    if (!dialTokens || !dialRange) return "";
    return sliceDialInPhrase(dialTokens, dialRange.start, dialRange.end);
  }, [dialTokens, dialRange]);

  const clarifiablePhrases = useMemo(
    () => (isExpanded ? extractClarifiablePhrases(section.text, 5) : []),
    [isExpanded, section.text]
  );

  const handleDialWordClick = (
    e: React.MouseEvent<HTMLSpanElement>,
    wordIdx: number
  ) => {
    // Let native drag-selection work undisturbed
    const sel = window.getSelection()?.toString().trim();
    if (sel) return;
    e.stopPropagation();

    if (!dialRange) {
      setDialRange({ start: wordIdx, end: wordIdx });
      return;
    }
    const lo = Math.min(dialRange.start, dialRange.end);
    const hi = Math.max(dialRange.start, dialRange.end);
    if (wordIdx >= lo && wordIdx <= hi) {
      // Clicking the already dialed-in term/phrase immediately clarifies it!
      if (dialedPhrase) {
        onSelectPhraseAction(seg, dialedPhrase, { lens: "define" });
      }
      return;
    }
    // Clicking a nearby word (within 8 words) dials in the full phrase span between them
    if (wordIdx >= lo - 8 && wordIdx <= hi + 8) {
      setDialRange({
        start: Math.min(lo, wordIdx),
        end: Math.max(hi, wordIdx),
      });
      return;
    }
    setDialRange({ start: wordIdx, end: wordIdx });
  };

  return (
    <div
      role="button"
      tabIndex={0}
      aria-expanded={isExpanded}
      data-segment-id={section.id}
      data-speaker={section.speaker}
      data-speaker-id={seg.speakerId ?? ""}
      data-speaker-label={seg.speakerLabel ?? ""}
      data-speaker-color={
        typeof seg.speakerColor === "number" ? String(seg.speakerColor) : ""
      }
      data-timestamp={section.timestamp}
      onClick={() => onRowClick(seg)}
      onKeyDown={(e) => {
        if (e.target !== e.currentTarget) return;
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onRowClick(seg);
        }
      }}
      title={
        isExpanded
          ? "Click to hide actions"
          : "Click for options (ask, critique, explain, reply), or highlight a phrase"
      }
      className={`group cursor-pointer rounded-lg border px-2.5 py-2 transition-colors ${
        isOpen || isExpanded
          ? "border-sky-400/45 bg-sky-500/12"
          : hasAnyFlag
            ? "border-amber-400/35 bg-amber-500/[0.08] hover:border-amber-300/50"
            : "border-transparent hover:border-white/10 hover:bg-white/[0.04]"
      }`}
    >
      <div className="flex min-h-[18px] select-none items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          {canRename ? (
            <button
              type="button"
              onMouseDown={(e) => {
                e.preventDefault();
                e.stopPropagation();
              }}
              onClick={(e) => {
                e.stopPropagation();
                if (seg.speakerId) {
                  onEditSpeaker({
                    id: seg.speakerId,
                    label,
                    color: seg.speakerColor,
                  });
                }
              }}
              title="Click to rename speaker or merge duplicate speaker"
              className={`inline-flex max-w-[116px] shrink-0 items-center truncate rounded px-1.5 py-[1px] text-[9.5px] font-semibold transition ${remoteBadgeClasses(
                seg.speakerColor
              )}`}
            >
              <span className="truncate">{label}</span>
            </button>
          ) : (
            <span
              className={`inline-flex max-w-[116px] shrink-0 items-center truncate rounded px-1.5 py-[1px] text-[9.5px] font-semibold ${
                isThem
                  ? remoteBadgeClasses(seg.speakerColor)
                  : "bg-sky-500/20 text-sky-300"
              }`}
            >
              <span className="truncate">{label}</span>
            </span>
          )}
          {timeLabel && (
            <span className="font-mono text-[9.5px] text-slate-500 tabular-nums">
              {timeLabel}
            </span>
          )}
          {isLive && (
            <span
              className="h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-slate-400/80"
              aria-hidden="true"
            />
          )}
        </div>

        <span className="flex shrink-0 items-center gap-0.5">
          <button
            type="button"
            onMouseDown={(e) => {
              e.preventDefault();
              e.stopPropagation();
            }}
            onClick={(e) => {
              e.stopPropagation();
              onToggleFlag(seg);
            }}
            aria-label={isLineFlagged ? "Unflag section" : "Flag section"}
            title={
              isLineFlagged
                ? "Remove flag"
                : "Flag this section for Q&A or review"
            }
            className={`rounded p-0.5 transition ${
              isLineFlagged
                ? "text-amber-300 hover:bg-amber-500/20"
                : "text-slate-500 opacity-0 hover:bg-white/10 hover:text-amber-200 group-hover:opacity-100"
            }`}
          >
            <Flag
              className={`h-2.5 w-2.5 ${isLineFlagged ? "fill-amber-400/35" : ""}`}
            />
          </button>
          {isExplored && (
            <span
              className="h-1.5 w-1.5 rounded-full bg-sky-400"
              title="Analysis cached — click for instant access"
            />
          )}
          <ChevronRight
            className={`h-3 w-3 transition ${
              isExpanded
                ? "rotate-90 text-sky-300 opacity-100"
                : "text-slate-500 opacity-0 group-hover:translate-x-[1px] group-hover:text-sky-300 group-hover:opacity-100"
            }`}
          />
        </span>
      </div>

      <p className="mt-1 text-[12.5px] leading-[1.55] text-slate-200 group-hover:text-slate-100">
        {isExpanded && dialTokens ? (
          <span data-testid="dial-in-text">
            {(() => {
              let offset = 0;
              return dialTokens.map((tok, idx) => {
                const tokenStart = offset;
                offset += tok.raw.length;
                if (tok.wordIndex === null) {
                  return <span key={idx}>{tok.raw}</span>;
                }
                const wordIdx = tok.wordIndex;
                const wordStart = tokenStart + tok.prefix.length;
                const wordEnd = wordStart + tok.word.length;
                const inDial =
                  dialRange !== null &&
                  wordIdx >= Math.min(dialRange.start, dialRange.end) &&
                  wordIdx <= Math.max(dialRange.start, dialRange.end);
                const isFlaggedWord =
                  expandedFlaggedSpans.length > 0 &&
                  expandedFlaggedSpans.some(
                    (s) => s.start < wordEnd && s.end > wordStart
                  );
                return (
                  <span key={idx}>
                    {tok.prefix}
                    <span
                      data-dial-word-index={wordIdx}
                      onClick={(e) => handleDialWordClick(e, wordIdx)}
                      title={
                        inDial
                          ? `Click to clarify “${dialedPhrase}”`
                          : dialRange
                            ? "Click to extend phrase · click highlighted phrase to clarify"
                            : "Click to dial in on this term (click another word to extend phrase)"
                      }
                      className={`cursor-pointer rounded-[2px] transition-colors ${
                        inDial
                          ? "bg-cyan-400/30 text-cyan-50 shadow-[0_0_0_2px_rgba(34,211,238,0.3)] underline decoration-cyan-300/80 underline-offset-2"
                          : isFlaggedWord
                            ? "bg-amber-400/25 text-amber-100 shadow-[0_0_0_1.5px_rgba(251,191,36,0.25)] hover:bg-cyan-400/20 hover:text-cyan-100 hover:shadow-[0_0_0_2px_rgba(34,211,238,0.2)]"
                            : "hover:bg-cyan-400/20 hover:text-cyan-100 hover:shadow-[0_0_0_2px_rgba(34,211,238,0.2)]"
                      }`}
                    >
                      {tok.word}
                    </span>
                    {tok.suffix}
                  </span>
                );
              });
            })()}
          </span>
        ) : (
          <span>{renderTextWithFlaggedPhrases(section.text, flaggedPhrases)}</span>
        )}
        {inlineInterim && (
          <span className="text-slate-400">
            {" "}
            {inlineInterim}
          </span>
        )}
      </p>

      {isExpanded && (
        <div
          onClick={(e) => e.stopPropagation()}
          className="mt-1.5 space-y-1.5 select-none"
        >
          {dialedPhrase ? (
            <div
              data-testid="dial-in-phrase-bar"
              className="flex flex-wrap items-center justify-between gap-1.5 rounded-lg border border-cyan-400/40 bg-cyan-500/12 px-2 py-1 text-[10.5px]"
            >
              <div className="flex min-w-0 flex-1 items-center gap-1.5">
                <Zap className="h-3 w-3 shrink-0 text-cyan-300" />
                <span
                  className="truncate font-medium text-cyan-50"
                  title={dialedPhrase}
                >
                  “{dialedPhrase}”
                </span>
                <span className="hidden shrink-0 text-[9.5px] text-cyan-200/70 sm:inline">
                  · click another word to extend
                </span>
              </div>
              <div className="flex shrink-0 items-center gap-1">
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() =>
                    onSelectPhraseAction(seg, dialedPhrase, { lens: "define" })
                  }
                  className="inline-flex items-center gap-1 rounded-md border border-cyan-300/55 bg-cyan-400/25 px-2 py-0.5 text-[10px] font-semibold text-cyan-50 transition hover:bg-cyan-400/35"
                  title={`Clarify “${dialedPhrase}” (fast 3-bullet lookup)`}
                >
                  <Zap className="h-2.5 w-2.5" />
                  <span>Clarify</span>
                </button>
                {onQuickFlagMishear && (
                  <button
                    type="button"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => {
                      const target = dialedPhrase;
                      setDialRange(null);
                      onQuickFlagMishear(section, target);
                    }}
                    className="inline-flex items-center gap-1 rounded-md border border-amber-400/45 bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-medium text-amber-100 transition hover:bg-amber-500/30"
                    title={`Flag “${dialedPhrase}” as misheard and save its audio clip`}
                  >
                    <Flag className="h-2.5 w-2.5" />
                    <span>Flag Mishear</span>
                  </button>
                )}
                {onStartWordFix && (
                  <button
                    type="button"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => {
                      const target = dialedPhrase;
                      setDialRange(null);
                      onStartWordFix(section, target);
                    }}
                    className="inline-flex items-center gap-1 rounded-md border border-emerald-400/45 bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-medium text-emerald-100 transition hover:bg-emerald-500/30"
                    title={`Edit “${dialedPhrase}” and save correction for training`}
                  >
                    <Pencil className="h-2.5 w-2.5" />
                    <span>Fix</span>
                  </button>
                )}
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => setDialRange(null)}
                  aria-label="Clear dialed-in phrase"
                  title="Clear phrase selection (back to whole section)"
                  className="rounded p-0.5 text-cyan-200/70 transition hover:bg-white/10 hover:text-white"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
            </div>
          ) : (
            <div className="flex flex-wrap items-center gap-1 text-[10px]">
              <span className="text-[9.5px] font-medium text-slate-400">
                Clarify term:
              </span>
              {clarifiablePhrases.map((phrase) => (
                <button
                  key={phrase}
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() =>
                    onSelectPhraseAction(seg, phrase, { lens: "define" })
                  }
                  title={`Click to clarify “${phrase}” in context`}
                  className="inline-flex items-center gap-0.5 rounded-md border border-cyan-400/30 bg-cyan-500/10 px-1.5 py-0.5 text-[10px] font-medium text-cyan-100 transition hover:border-cyan-300/60 hover:bg-cyan-500/22"
                >
                  <Zap className="h-2.5 w-2.5 shrink-0 text-cyan-300" />
                  <span>{phrase}</span>
                </button>
              ))}
              <span className="text-[9.5px] text-slate-500">
                or click words above
              </span>
            </div>
          )}

          <InlineExcerptActions
            excerpt={dialedPhrase || section.text}
            placeholder={
              dialedPhrase
                ? `Ask about “${dialedPhrase}”...`
                : "Ask, critique, or type an instruction..."
            }
            cachedLenses={
              dialedPhrase
                ? cachedLensesBySegment?.get(
                    `${seg.id}:phrase:${shortPhraseHash(dialedPhrase)}`
                  )
                : cachedLenses
            }
            isFlagged={
              dialedPhrase
                ? flaggedPhrases.some(
                    (p) =>
                      p.trim().toLowerCase() ===
                      dialedPhrase.trim().toLowerCase()
                  )
                : isLineFlagged
            }
            onSelectLens={(lens) =>
              dialedPhrase
                ? onSelectPhraseAction(seg, dialedPhrase, { lens })
                : onSelectAction(seg, { lens })
            }
            onAskCustom={(customQuestion) =>
              dialedPhrase
                ? onSelectPhraseAction(seg, dialedPhrase, { customQuestion })
                : onSelectAction(seg, { customQuestion })
            }
            onToggleFlag={() =>
              dialedPhrase
                ? onFlagPhraseText(seg, dialedPhrase)
                : onToggleFlag(seg)
            }
            onReportMishear={() =>
              onReportMishear(dialedPhrase || section.text)
            }
            onClose={onCloseActions}
          />
        </div>
      )}
    </div>
  );
});

const EMPTY_PHRASES: string[] = [];

const FinalizedTranscriptList = memo(function FinalizedTranscriptList({
  sections,
  activeInspectSegmentId,
  expandedRowKey,
  exploredSegmentIds,
  cachedLensesBySegment,
  flaggedLineIds,
  flaggedPhrasesBySegment,
  inlineInterimForLast,
  onRowClick,
  onSelectAction,
  onSelectPhraseAction,
  onReportMishear,
  onQuickFlagMishear,
  onStartWordFix,
  onCloseActions,
  onToggleFlag,
  onFlagPhraseText,
  onEditSpeaker,
}: {
  sections: TranscriptSection[];
  activeInspectSegmentId?: string | null;
  expandedRowKey?: string | null;
  exploredSegmentIds: Set<string>;
  cachedLensesBySegment?: Map<string, Set<CallInspectLens>>;
  flaggedLineIds: Set<string>;
  flaggedPhrasesBySegment: Map<string, string[]>;
  inlineInterimForLast?: string;
  onRowClick: (seg: TranscriptSegment) => void;
  onSelectAction: (
    seg: TranscriptSegment,
    opts: { lens?: PresetInspectLens; customQuestion?: string }
  ) => void;
  onSelectPhraseAction: (
    seg: TranscriptSegment,
    phrase: string,
    opts: { lens?: PresetInspectLens; customQuestion?: string }
  ) => void;
  onReportMishear: (excerpt: string) => void;
  onQuickFlagMishear?: (section: TranscriptSection, phrase: string) => void;
  onStartWordFix?: (section: TranscriptSection, phrase: string) => void;
  onCloseActions: () => void;
  onToggleFlag: (seg: TranscriptSegment) => void;
  onFlagPhraseText: (seg: TranscriptSegment, phrase: string) => void;
  onEditSpeaker: (speaker: RemoteSpeakerSummary) => void;
}) {
  const sectionCachedLenses = useMemo(() => {
    const map = new Map<string, Set<CallInspectLens>>();
    if (!cachedLensesBySegment || cachedLensesBySegment.size === 0) return map;
    for (const section of sections) {
      let merged: Set<CallInspectLens> | undefined;
      for (const segId of section.segmentIds) {
        const lensesForSeg = cachedLensesBySegment.get(segId);
        if (lensesForSeg && lensesForSeg.size > 0) {
          if (!merged) {
            merged = new Set(lensesForSeg);
          } else {
            for (const l of lensesForSeg) merged.add(l);
          }
        }
      }
      if (merged) map.set(section.id, merged);
    }
    return map;
  }, [sections, cachedLensesBySegment]);

  const sectionFlaggedPhrases = useMemo(() => {
    const map = new Map<string, string[]>();
    if (flaggedPhrasesBySegment.size === 0) return map;
    for (const section of sections) {
      let phrases: string[] | undefined;
      for (const segId of section.segmentIds) {
        const segPhrases = flaggedPhrasesBySegment.get(segId);
        if (segPhrases && segPhrases.length > 0) {
          if (!phrases) phrases = [];
          for (const p of segPhrases) phrases.push(p);
        }
      }
      if (phrases) map.set(section.id, phrases);
    }
    return map;
  }, [sections, flaggedPhrasesBySegment]);

  return (
    <>
      {sections.map((section, idx) => {
        const isLast = idx === sections.length - 1;
        let isLineFlagged = false;
        let isOpen = false;
        let isExplored = false;

        for (const segId of section.segmentIds) {
          if (flaggedLineIds.has(segId)) isLineFlagged = true;
          if (activeInspectSegmentId === segId) isOpen = true;
          if (exploredSegmentIds.has(segId)) isExplored = true;
        }

        return (
          <TranscriptRow
            key={section.id}
            section={section}
            isOpen={isOpen}
            isExpanded={expandedRowKey === section.id}
            isExplored={isExplored}
            cachedLenses={sectionCachedLenses.get(section.id)}
            cachedLensesBySegment={cachedLensesBySegment}
            isLineFlagged={isLineFlagged}
            flaggedPhrases={
              sectionFlaggedPhrases.get(section.id) ?? EMPTY_PHRASES
            }
            inlineInterim={isLast ? inlineInterimForLast : undefined}
            onRowClick={onRowClick}
            onSelectAction={onSelectAction}
            onSelectPhraseAction={onSelectPhraseAction}
            onReportMishear={onReportMishear}
            onQuickFlagMishear={onQuickFlagMishear}
            onStartWordFix={onStartWordFix}
            onCloseActions={onCloseActions}
            onToggleFlag={onToggleFlag}
            onFlagPhraseText={onFlagPhraseText}
            onEditSpeaker={onEditSpeaker}
          />
        );
      })}
    </>
  );
});

export const TranscriptDrawer = memo(function TranscriptDrawer({
  active,
  expandToFill = false,
  micActive,
  autoAnswer,
  message,
  recordingContext,
  transcripts,
  interimSystem,
  interimSystemAt,
  interimUser,
  interimUserAt,
  latencyMs,
  isStreaming,
  activeInspectSegmentId,
  exploredSegmentIds,
  cachedLensesBySegment,
  flaggedExcerpts,
  onToggleMic,
  onToggleAutoAnswer,
  onAsk,
  onInspectSegment,
  onInspectPhrase,
  onToggleFlagSegment,
  onFlagPhrase,
  onRemoveFlag,
  onClearFlags,
  onClearTranscripts,
  onTimedRecordingSaved,
}: Props) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const phraseBarRef = useRef<HTMLDivElement | null>(null);
  const stickToBottomRef = useRef(true);
  const pointerDownRef = useRef(false);
  const [expandedRowKey, setExpandedRowKey] = useState<string | null>(null);
  const [copied, triggerCopied] = useTransientFlag(1500);
  const [savedFlash, triggerSavedFlash] = useTransientFlag(1800);
  const [savingTranscript, setSavingTranscript] = useState(false);
  const [savedTranscript, setSavedTranscript] =
    useState<SavedTranscriptSummary | null>(null);
  const [saveTranscriptError, setSaveTranscriptError] = useState<string | null>(
    null
  );
  const [savedNoticeVisible, setSavedNoticeVisible] = useState(false);
  const [timerMenuOpen, setTimerMenuOpen] = useState(false);
  const [customMinutesDraft, setCustomMinutesDraft] = useState("");
  const [includePageContext, setIncludePageContext] = useState(true);
  const [timerEndsAtMs, setTimerEndsAtMs] = useState<number | null>(null);
  const [timerStartedAtMs, setTimerStartedAtMs] = useState<number | null>(null);
  const [timerRemainingSecs, setTimerRemainingSecs] = useState<number | null>(
    null
  );
  const [capturedContexts, setCapturedContexts] = useState<
    SaveTranscriptContextInput[]
  >([]);
  const capturedContextsRef = useRef<SaveTranscriptContextInput[]>([]);
  capturedContextsRef.current = capturedContexts;
  const finishingTimerRef = useRef(false);
  const inFlightSaveRef = useRef<Promise<SavedTranscriptSummary | null> | null>(
    null
  );
  const recordingStartedAtRef = useRef<number>(Date.now());
  const [selection, setSelection] = useState<HighlightedSelection | null>(null);
  const [viewFilter, setViewFilter] = useState<"all" | "flagged">("all");
  const [editingSpeaker, setEditingSpeaker] =
    useState<RemoteSpeakerSummary | null>(null);
  const [speakerNameDraft, setSpeakerNameDraft] = useState("");
  const [speakerSaving, setSpeakerSaving] = useState(false);
  const [speakerError, setSpeakerError] = useState<string | null>(null);
  const [installedTools, setInstalledTools] = useState<InstalledTool[]>([]);
  const activeRef = useRef(active);
  activeRef.current = active;
  useEffect(() => {
    activeRef.current = active;
    return () => {
      activeRef.current = false;
    };
  }, [active]);

  useEffect(() => {
    let disposed = false;
    const loadTools = () => {
      const fn = api.listInstalledTools;
      if (typeof fn !== "function") return;
      Promise.resolve(fn())
        .then((tools) => {
          if (!disposed && Array.isArray(tools)) {
            setInstalledTools(tools);
          }
        })
        .catch(() => {});
    };
    loadTools();
    let unlisten: (() => void) | undefined;
    if (typeof api.onHudEvent === "function") {
      Promise.resolve(
        api.onHudEvent((evt) => {
          if (evt.type === "toolsUpdated") {
            loadTools();
          }
        })
      )
        .then((fn) => {
          if (typeof fn !== "function") return;
          if (disposed) {
            fn();
          } else {
            unlisten = fn;
          }
        })
        .catch(() => {});
    }
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  const customTranscriptActions = useMemo<CustomTranscriptAction[]>(() => {
    const out: CustomTranscriptAction[] = [];
    for (const tool of installedTools) {
      if (!tool.enabled) continue;
      for (const slot of tool.manifest.slots) {
        if (slot.type === "transcriptAction") {
          out.push({
            toolId: tool.manifest.id,
            toolName: tool.manifest.name,
            actionId: slot.id,
            label: slot.label,
            hint: slot.hint ?? tool.manifest.description,
          });
        }
      }
    }
    return out;
  }, [installedTools]);

  const handleRunCustomToolAction = useCallback(
    (toolId: string, actionId: string, excerpt: string) => {
      if (typeof api.invokeCustomToolAction !== "function") return;
      void api
        .invokeCustomToolAction({
          toolId,
          actionId,
          selectedText: excerpt,
        })
        .catch(() => {});
    },
    []
  );

  const customToolsContextValue = useMemo(
    () => ({
      actions: customTranscriptActions,
      onRun: handleRunCustomToolAction,
    }),
    [customTranscriptActions, handleRunCustomToolAction]
  );

  const [wordReplacements, setWordReplacements] = useState<
    Array<{ sectionId: string; from: string; to: string }>
  >([]);
  const [wordFixTarget, setWordFixTarget] = useState<{
    sectionId: string;
    segmentIds: string[];
    speaker: "user" | "system";
    speakerId?: string | null;
    speakerLabel?: string | null;
    speakerColor?: number | null;
    timestamp?: string;
    excerpt: string;
    fullSegmentText: string;
    mode: "flag" | "fix";
  } | null>(null);
  const [wordFixDraft, setWordFixDraft] = useState("");
  const [savingWordFix, setSavingWordFix] = useState(false);
  const wordFixInputRef = useRef<HTMLInputElement | null>(null);
  // Latch inline vs standalone placement per active interim utterance so fluctuating
  // word counts never teleport live text back and forth between cards mid-sentence.
  const interimPlacementRef = useRef<{
    system: { anchorKey: string; inline: boolean } | null;
    user: { anchorKey: string; inline: boolean } | null;
  }>({ system: null, user: null });
  // Frontend monotonic anti-collapse guard per active interim utterance (defends against
  // mid-syllable tail shrinkage or overlap shifts without waiting on backend restarts).
  const interimStableTextRef = useRef<{
    system: { anchorKey: string; text: string } | null;
    user: { anchorKey: string; text: string } | null;
  }>({ system: null, user: null });
  // Monotonic bottom-spacer high-water mark so even a 1-line tail wrap/unwrap while
  // speaking never reduces scrollHeight or bounces finalized paragraphs downward.
  const liveFloorSpacerRef = useRef<HTMLDivElement | null>(null);
  const liveFloorRef = useRef<{
    anchorKey: string;
    maxContentHeight: number;
    padPx: number;
  }>({ anchorKey: "", maxContentHeight: 0, padPx: 0 });

  const prevSectionsSnapRef = useRef<TranscriptSectionsSnapshot | null>(null);
  const sections = useMemo(() => {
    const base = buildTranscriptSections(transcripts, prevSectionsSnapRef.current);
    prevSectionsSnapRef.current = { transcripts, sections: base };
    if (wordReplacements.length === 0) return base;
    const editsBySection = new Map<string, typeof wordReplacements>();
    for (const edit of wordReplacements) {
      const list = editsBySection.get(edit.sectionId);
      if (list) list.push(edit);
      else editsBySection.set(edit.sectionId, [edit]);
    }
    return base.map((sec) => {
      const edits = editsBySection.get(sec.id);
      if (!edits || edits.length === 0) return sec;
      let nextText = sec.text;
      for (const edit of edits) {
        const idx = nextText.toLowerCase().indexOf(edit.from.toLowerCase());
        if (idx >= 0) {
          nextText =
            nextText.slice(0, idx) +
            edit.to +
            nextText.slice(idx + edit.from.length);
        }
      }
      return nextText === sec.text
        ? sec
        : {
            ...sec,
            text: nextText,
            mergedSegment: { ...sec.mergedSegment, text: nextText },
          };
    });
  }, [transcripts, wordReplacements]);

  const remoteSpeakers = useMemo<RemoteSpeakerSummary[]>(() => {
    const map = new Map<string, RemoteSpeakerSummary>();
    for (const seg of transcripts) {
      if (seg.speaker === "system" && seg.speakerId) {
        map.set(seg.speakerId, {
          id: seg.speakerId,
          label: segmentSpeakerLabel(seg),
          color: seg.speakerColor,
        });
      }
    }
    return Array.from(map.values());
  }, [transcripts]);

  const handleOpenSpeakerEditor = useCallback(
    (spk: RemoteSpeakerSummary) => {
      if (speakerSaving) return;
      setEditingSpeaker(spk);
      setSpeakerNameDraft(spk.label);
      setSpeakerError(null);
    },
    [speakerSaving]
  );

  const handleSaveSpeakerName = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!editingSpeaker || speakerSaving) return;
    const clean = speakerNameDraft.trim();
    if (!clean) return;
    const targetId = editingSpeaker.id;
    setSpeakerSaving(true);
    setSpeakerError(null);
    try {
      await api.renameCallSpeaker(targetId, clean);
      setEditingSpeaker((prev) => (prev?.id === targetId ? null : prev));
    } catch (err) {
      console.error("Failed to rename speaker:", err);
      setSpeakerError(`Rename failed: ${String(err)}`);
    } finally {
      setSpeakerSaving(false);
    }
  };

  const handleMergeSpeakerInto = async (targetId: string) => {
    if (!editingSpeaker || speakerSaving || editingSpeaker.id === targetId) {
      return;
    }
    const sourceId = editingSpeaker.id;
    setSpeakerSaving(true);
    setSpeakerError(null);
    try {
      await api.mergeCallSpeakers(sourceId, targetId);
      setEditingSpeaker((prev) => (prev?.id === sourceId ? null : prev));
    } catch (err) {
      console.error("Failed to merge speakers:", err);
      setSpeakerError(`Merge failed: ${String(err)}`);
    } finally {
      setSpeakerSaving(false);
    }
  };

  const flaggedLineIds = useMemo(() => {
    const set = new Set<string>();
    for (const item of flaggedExcerpts) {
      if (!item.isPhrase) {
        set.add(item.segmentId);
      }
    }
    return set;
  }, [flaggedExcerpts]);

  const flaggedPhrasesBySegment = useMemo(() => {
    const map = new Map<string, string[]>();
    for (const item of flaggedExcerpts) {
      if (!item.isPhrase) continue;
      const list = map.get(item.segmentId);
      if (list) {
        list.push(item.text);
      } else {
        map.set(item.segmentId, [item.text]);
      }
    }
    return map;
  }, [flaggedExcerpts]);

  // Fall back to All view automatically if the last flag is cleared
  useEffect(() => {
    if (viewFilter === "flagged" && flaggedExcerpts.length === 0) {
      setViewFilter("all");
    }
  }, [viewFilter, flaggedExcerpts.length]);

  const [reportingMishear, setReportingMishear] = useState(false);
  const [mishearNote, setMishearNote] = useState("");
  const [mishearExcerpt, setMishearExcerpt] = useState<string | null>(null);
  const [savingMishear, setSavingMishear] = useState(false);
  const [savedMishearLabel, setSavedMishearLabel] = useState<string | null>(null);
  const [mishearError, setMishearError] = useState<string | null>(null);
  const mishearInputRef = useRef<HTMLInputElement | null>(null);
  const mishearExcerptInputRef = useRef<HTMLInputElement | null>(null);
  const mishearTimerRef = useRef<number | null>(null);

  useEffect(() => {
    if (reportingMishear) {
      if (mishearExcerpt && mishearExcerpt.trim().length > 0) {
        mishearInputRef.current?.focus();
      } else {
        mishearExcerptInputRef.current?.focus();
      }
    }
    // Only focus when the composer opens, not on every keystroke in mishearExcerpt.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reportingMishear]);

  useEffect(() => {
    if (wordFixTarget) {
      wordFixInputRef.current?.focus();
      wordFixInputRef.current?.select();
    }
  }, [wordFixTarget]);

  const showMishearNotice = useCallback((label: string) => {
    if (mishearTimerRef.current !== null) {
      window.clearTimeout(mishearTimerRef.current);
      mishearTimerRef.current = null;
    }
    setMishearError(null);
    setSavedMishearLabel(label);
    mishearTimerRef.current = window.setTimeout(() => {
      mishearTimerRef.current = null;
      setSavedMishearLabel(null);
    }, 4500);
  }, []);

  const findSectionById = useCallback(
    (sectionId: string): TranscriptSection | undefined =>
      sections.find(
        (s) => s.id === sectionId || s.segmentIds.includes(sectionId)
      ),
    [sections]
  );

  const handleQuickFlagWordMishear = useCallback(
    async (args: {
      sectionId: string;
      segmentIds: string[];
      speaker: "user" | "system";
      speakerId?: string | null;
      speakerLabel?: string | null;
      speakerColor?: number | null;
      timestamp?: string;
      excerpt: string;
      fullSegmentText: string;
    }) => {
      const clean = args.excerpt.trim();
      if (!clean || savingWordFix) return;
      // Bookmark the highlighted word immediately so it stands out on screen & in Flagged filter.
      onFlagPhrase({
        segmentId: args.sectionId,
        text: clean,
        speaker: args.speaker,
        speakerId: args.speakerId ?? null,
        speakerLabel: args.speakerLabel ?? null,
        speakerColor: args.speakerColor ?? null,
        timestamp: args.timestamp,
      });
      setSavingWordFix(true);
      setMishearError(null);
      try {
        if (typeof api.flagRecordWordCorrection === "function") {
          const res = await api.flagRecordWordCorrection({
            segmentIds: args.segmentIds,
            speaker: args.speaker,
            excerpt: clean,
            fullSegmentText: args.fullSegmentText,
            correctedExcerpt: null,
            sourceContext: recordingContext ?? null,
          });
          if (!activeRef.current) return;
          const secs =
            res.audioSeconds > 0 ? ` (${res.audioSeconds.toFixed(1)}s clip)` : "";
          showMishearNotice(`Flagged “${clean}” for training${secs}`);
        } else {
          showMishearNotice(`Flagged “${clean}”`);
        }
      } catch (err) {
        if (!activeRef.current) return;
        setMishearError(`Save mishear failed: ${String(err)}`);
      } finally {
        setSavingWordFix(false);
      }
    },
    [onFlagPhrase, recordingContext, savingWordFix, showMishearNotice]
  );

  const handleOpenWordFix = useCallback(
    (
      args: {
        sectionId: string;
        segmentIds: string[];
        speaker: "user" | "system";
        speakerId?: string | null;
        speakerLabel?: string | null;
        speakerColor?: number | null;
        timestamp?: string;
        excerpt: string;
        fullSegmentText: string;
      },
      mode: "flag" | "fix" = "fix"
    ) => {
      setExpandedRowKey(null);
      setSelection(null);
      window.getSelection()?.removeAllRanges();
      setReportingMishear(false);
      setMishearError(null);
      setWordFixTarget({ ...args, mode });
      setWordFixDraft(mode === "fix" ? args.excerpt : "");
    },
    []
  );

  const handleSubmitWordFix = async (flagOnly = false) => {
    if (!wordFixTarget || savingWordFix) return;
    const target = wordFixTarget;
    const cleanCorr = flagOnly ? "" : wordFixDraft.trim();
    const isRealEdit =
      cleanCorr.length > 0 &&
      cleanCorr.toLowerCase() !== target.excerpt.trim().toLowerCase();

    if (!isRealEdit) {
      setWordFixTarget(null);
      setWordFixDraft("");
      await handleQuickFlagWordMishear(target);
      return;
    }

    setSavingWordFix(true);
    setMishearError(null);
    try {
      let secs = "";
      if (typeof api.flagRecordWordCorrection === "function") {
        const res = await api.flagRecordWordCorrection({
          segmentIds: target.segmentIds,
          speaker: target.speaker,
          excerpt: target.excerpt,
          fullSegmentText: target.fullSegmentText,
          correctedExcerpt: cleanCorr,
          sourceContext: recordingContext ?? null,
        });
        if (!activeRef.current) return;
        if (res.audioSeconds > 0) {
          secs = ` (${res.audioSeconds.toFixed(1)}s clip · learned)`;
        }
      }
      setWordReplacements((prev) => [
        ...prev,
        { sectionId: target.sectionId, from: target.excerpt, to: cleanCorr },
      ]);
      onFlagPhrase({
        segmentId: target.sectionId,
        text: cleanCorr,
        speaker: target.speaker,
        speakerId: target.speakerId ?? null,
        speakerLabel: target.speakerLabel ?? null,
        speakerColor: target.speakerColor ?? null,
        timestamp: target.timestamp,
      });
      setWordFixTarget(null);
      setWordFixDraft("");
      showMishearNotice(`Fixed “${target.excerpt}” → “${cleanCorr}”${secs}`);
    } catch (err) {
      if (!activeRef.current) return;
      setMishearError(`Save correction failed: ${String(err)}`);
    } finally {
      setSavingWordFix(false);
    }
  };

  useEffect(() => {
    return () => {
      if (mishearTimerRef.current !== null) {
        window.clearTimeout(mishearTimerRef.current);
      }
    };
  }, []);

  const submitMishearReport = async (noteOverride?: string) => {
    if (savingMishear) return;
    setSavingMishear(true);
    setMishearError(null);
    if (mishearTimerRef.current !== null) {
      window.clearTimeout(mishearTimerRef.current);
      mishearTimerRef.current = null;
    }
    try {
      const note = (noteOverride ?? mishearNote).trim() || null;
      const excerpt = (mishearExcerpt ?? "").trim() || null;
      const summary = await api.flagRecordMishear({
        expectedNote: note,
        excerpt,
      });
      if (!activeRef.current) return;
      setReportingMishear(false);
      setMishearNote("");
      setMishearExcerpt(null);
      const secs =
        summary.audioSeconds > 0 ? ` (${summary.audioSeconds.toFixed(1)}s)` : "";
      setSavedMishearLabel(`Issue flagged${secs}`);
      mishearTimerRef.current = window.setTimeout(() => {
        mishearTimerRef.current = null;
        setSavedMishearLabel(null);
      }, 4000);
    } catch (err) {
      if (!activeRef.current) return;
      setSavedMishearLabel(null);
      setMishearError(`Flag failed: ${String(err)}`);
    } finally {
      setSavingMishear(false);
    }
  };

  const captureOneContext = useCallback(async () => {
    try {
      const snap = await api.captureRecordingContextSnapshot();
      if (!activeRef.current || !snap) return null;
      setCapturedContexts((prev) => {
        const next = appendUniqueContext(prev, snap);
        capturedContextsRef.current = next;
        return next;
      });
      return snap;
    } catch {
      return null;
    }
  }, []);

  type SaveTranscriptOutcome =
    | { status: "saved"; summary: SavedTranscriptSummary }
    | { status: "empty" }
    | { status: "error" }
    | { status: "busy" };

  const handleSaveTranscript = useCallback(
    async (opts?: {
      stopAfterSave?: boolean;
      overrideDurationSecs?: number;
      overrideContexts?: SaveTranscriptContextInput[];
    }): Promise<SaveTranscriptOutcome> => {
      const contexts = opts?.overrideContexts ?? capturedContextsRef.current;
      if (sections.length === 0 && contexts.length === 0) {
        return { status: "empty" };
      }
      let awaitedFileName: string | null = null;
      if (inFlightSaveRef.current) {
        if (!opts?.stopAfterSave) {
          return { status: "busy" };
        }
        // Wait for an in-flight manual save to finish so the final timed-recording save
        // never returns `empty` and reuses any filename created by the earlier save.
        const prevSummary = await inFlightSaveRef.current.catch(() => null);
        awaitedFileName = prevSummary?.fileName ?? null;
      }
      setSavingTranscript(true);
      setSaveTranscriptError(null);
      let savePromise: Promise<SavedTranscriptSummary | null> | null = null;
      let outcome: SaveTranscriptOutcome = { status: "error" };
      savePromise = (async () => {
        try {
          const elapsedSecs =
            opts?.overrideDurationSecs ??
            Math.max(
              1,
              Math.round((Date.now() - recordingStartedAtRef.current) / 1000)
            );
          const summary = await api.saveCallTranscript({
            title: recordingContext ?? null,
            context: recordingContext ?? null,
            sections: sections.map((sec) => ({
              speakerLabel: segmentSpeakerLabel(sec.mergedSegment),
              timestamp: sec.timestamp,
              text: sec.text,
            })),
            flaggedExcerpts: flaggedExcerpts.map((item) => ({
              speakerLabel:
                item.speakerLabel?.trim() ||
                (item.speaker === "system" ? "Them" : "You"),
              text: item.text,
              isPhrase: Boolean(item.isPhrase),
            })),
            pageContexts: includePageContext ? contexts : null,
            includePageContext,
            durationSecs: elapsedSecs,
            existingFileName: awaitedFileName ?? savedTranscript?.fileName ?? null,
          });
          outcome = { status: "saved", summary };
          if (!activeRef.current) return summary;
          setSavedTranscript(summary);
          setSavedNoticeVisible(true);
          triggerSavedFlash();
          if (opts?.stopAfterSave) {
            onTimedRecordingSaved?.(summary);
          }
          return summary;
        } catch (err) {
          outcome = { status: "error" };
          if (!activeRef.current) return null;
          setSaveTranscriptError(`Save failed: ${String(err)}`);
          return null;
        } finally {
          if (inFlightSaveRef.current === savePromise) {
            inFlightSaveRef.current = null;
          }
          setSavingTranscript(false);
        }
      })();
      inFlightSaveRef.current = savePromise;
      await savePromise;
      return outcome;
    },
    [
      flaggedExcerpts,
      includePageContext,
      onTimedRecordingSaved,
      recordingContext,
      savedTranscript?.fileName,
      sections,
      triggerSavedFlash,
    ]
  );

  const finishTimedRecording = useCallback(async () => {
    if (finishingTimerRef.current) return;
    finishingTimerRef.current = true;
    const startedAt = timerStartedAtMs ?? recordingStartedAtRef.current;
    const durationSecs = Math.max(
      1,
      Math.round((Date.now() - startedAt) / 1000)
    );
    setTimerEndsAtMs(null);
    setTimerStartedAtMs(null);
    setTimerRemainingSecs(null);
    setTimerMenuOpen(false);
    try {
      let contexts = capturedContextsRef.current;
      if (includePageContext) {
        const finalSnap = await captureOneContext();
        contexts = appendUniqueContext(contexts, finalSnap);
      }
      const result = await handleSaveTranscript({
        stopAfterSave: true,
        overrideDurationSecs: durationSecs,
        overrideContexts: contexts,
      });
      if (result.status === "empty") {
        // Timed recording expired with zero captured sections/contexts — still stop cleanly!
        onTimedRecordingSaved?.(null);
      }
    } finally {
      finishingTimerRef.current = false;
    }
  }, [
    captureOneContext,
    handleSaveTranscript,
    includePageContext,
    onTimedRecordingSaved,
    timerStartedAtMs,
  ]);

  const finishTimedRecordingRef = useRef(finishTimedRecording);
  finishTimedRecordingRef.current = finishTimedRecording;

  const startTimedRecording = useCallback(
    (minutes: number) => {
      if (!Number.isFinite(minutes) || minutes <= 0) return;
      const clampedMins = Math.min(180, Math.max(0.25, minutes));
      const now = Date.now();
      const totalSecs = Math.round(clampedMins * 60);
      finishingTimerRef.current = false;
      setSaveTranscriptError(null);
      setTimerStartedAtMs(now);
      setTimerEndsAtMs(now + totalSecs * 1000);
      setTimerRemainingSecs(totalSecs);
      setTimerMenuOpen(false);
      setCustomMinutesDraft("");
      if (includePageContext) {
        void captureOneContext();
      }
    },
    [captureOneContext, includePageContext]
  );

  const cancelTimedRecording = useCallback(() => {
    finishingTimerRef.current = false;
    setTimerEndsAtMs(null);
    setTimerStartedAtMs(null);
    setTimerRemainingSecs(null);
    setTimerMenuOpen(false);
  }, []);

  // Countdown tick + periodic page-context capture while a timed recording is active
  useEffect(() => {
    if (!active || timerEndsAtMs === null) return;
    const tick = () => {
      const rem = Math.max(0, Math.ceil((timerEndsAtMs - Date.now()) / 1000));
      setTimerRemainingSecs(rem);
      if (rem <= 0) {
        void finishTimedRecordingRef.current();
      }
    };
    tick();
    const countdownId = window.setInterval(tick, 1000);
    const contextId = includePageContext
      ? window.setInterval(() => {
          void captureOneContext();
        }, CONTEXT_CAPTURE_INTERVAL_MS)
      : null;
    return () => {
      window.clearInterval(countdownId);
      if (contextId !== null) {
        window.clearInterval(contextId);
      }
    };
  }, [active, timerEndsAtMs, includePageContext, captureOneContext]);

  const handleOpenSavedTranscript = async (reveal: boolean) => {
    try {
      await api.openSavedTranscript({
        fileName: savedTranscript?.fileName ?? null,
        reveal,
      });
    } catch (err) {
      if (!activeRef.current) return;
      setSaveTranscriptError(`Open failed: ${String(err)}`);
    }
  };

  const handleCopyTranscript = async () => {
    if (sections.length === 0) return;
    const text =
      viewFilter === "flagged" && flaggedExcerpts.length > 0
        ? flaggedExcerpts
            .map(
              (item) =>
                `${
                  item.speakerLabel?.trim() ||
                  (item.speaker === "system" ? "Them" : "You")
                }: ${item.text}`
            )
            .join("\n")
        : sections
            .map(
              (sec) =>
                `${segmentSpeakerLabel(sec.mergedSegment)}: ${sec.text}`
            )
            .join("\n\n");
    try {
      await api.copyToClipboard(text);
      triggerCopied();
    } catch {
      // Clipboard may be temporarily unavailable
    }
  };

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    stickToBottomRef.current = distanceFromBottom < 42;
  };

  // Reset scroll stickiness, timer & phrase highlight when Record Mode opens/closes
  useEffect(() => {
    if (active) {
      recordingStartedAtRef.current = Date.now();
      return;
    }
    stickToBottomRef.current = true;
    finishingTimerRef.current = false;
    interimPlacementRef.current = { system: null, user: null };
    interimStableTextRef.current = { system: null, user: null };
    liveFloorRef.current = { anchorKey: "", maxContentHeight: 0, padPx: 0 };
    if (liveFloorSpacerRef.current) {
      liveFloorSpacerRef.current.style.height = "0px";
    }
    setSelection(null);
    setExpandedRowKey(null);
    setViewFilter("all");
    setEditingSpeaker(null);
    setSpeakerError(null);
    setReportingMishear(false);
    setSavingWordFix(false);
    setWordFixTarget(null);
    setWordFixDraft("");
    setWordReplacements([]);
    setMishearNote("");
    setMishearExcerpt(null);
    setSavedMishearLabel(null);
    setMishearError(null);
    setSavedTranscript(null);
    setSavedNoticeVisible(false);
    setSaveTranscriptError(null);
    setTimerMenuOpen(false);
    setCustomMinutesDraft("");
    setTimerEndsAtMs(null);
    setTimerStartedAtMs(null);
    setTimerRemainingSecs(null);
    setCapturedContexts([]);
    capturedContextsRef.current = [];
    if (mishearTimerRef.current !== null) {
      window.clearTimeout(mishearTimerRef.current);
      mishearTimerRef.current = null;
    }
  }, [active]);

  // Keep live scrollHeight monotonically non-decreasing during an active interim utterance
  // (preventing finalized paragraphs above from bouncing down/up on 1-line tail wrap changes)
  // and scroll synchronously before paint so new lines never flash un-scrolled for a frame.
  useLayoutEffect(() => {
    const el = scrollRef.current;
    const spacer = liveFloorSpacerRef.current;
    const lastSec = sections[sections.length - 1];
    const floorAnchorKey = lastSec
      ? `${lastSec.id}:${lastSec.segmentIds.length}`
      : "none";
    const hasLive = Boolean(interimSystem.trim() || interimUser.trim());

    if (spacer) {
      if (
        !active ||
        viewFilter !== "all" ||
        Boolean(expandedRowKey) ||
        !hasLive ||
        liveFloorRef.current.anchorKey !== floorAnchorKey
      ) {
        liveFloorRef.current = {
          anchorKey: floorAnchorKey,
          maxContentHeight: 0,
          padPx: 0,
        };
        spacer.style.height = "0px";
      } else if (el) {
        const currentSpacerPx = spacer.offsetHeight;
        const contentHeight = Math.max(0, el.scrollHeight - currentSpacerPx);
        if (contentHeight >= liveFloorRef.current.maxContentHeight) {
          liveFloorRef.current.maxContentHeight = contentHeight;
          liveFloorRef.current.padPx = 0;
          spacer.style.height = "0px";
        } else {
          const pad = Math.min(
            120,
            liveFloorRef.current.maxContentHeight - contentHeight
          );
          liveFloorRef.current.padPx = pad;
          spacer.style.height = `${pad}px`;
        }
      }
    }

    if (
      active &&
      viewFilter === "all" &&
      !selection &&
      !expandedRowKey &&
      el &&
      stickToBottomRef.current
    ) {
      el.scrollTop = el.scrollHeight;
    }
  }, [
    active,
    viewFilter,
    selection,
    expandedRowKey,
    sections,
    interimSystem,
    interimUser,
  ]);

  // Collapse inline action tray whenever Deep-Dive Reader opens or filter switches
  useEffect(() => {
    if (activeInspectSegmentId) {
      setExpandedRowKey(null);
    }
  }, [activeInspectSegmentId]);

  useEffect(() => {
    setExpandedRowKey(null);
  }, [viewFilter]);

  // Clear stale interim expandedRowKey once the interim row finalizes and unmounts so auto-scroll resumes
  useEffect(() => {
    if (expandedRowKey === "interim-system" && !interimSystem.trim()) {
      setExpandedRowKey(null);
    } else if (expandedRowKey === "interim-user" && !interimUser.trim()) {
      setExpandedRowKey(null);
    }
  }, [expandedRowKey, interimSystem, interimUser]);

  // Dismiss inline action tray or phrase selection on Escape (capture phase so App.tsx doesn't also dismiss another surface)
  useEffect(() => {
    if (
      !active ||
      activeInspectSegmentId ||
      reportingMishear ||
      (!expandedRowKey && !selection)
    ) {
      return;
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopPropagation();
      setExpandedRowKey(null);
      if (selection) {
        setSelection(null);
        window.getSelection()?.removeAllRanges();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [active, activeInspectSegmentId, reportingMishear, expandedRowKey, selection]);

  // Clear phrase highlight & stale speaker editor when transcripts are cleared or speaker disappears
  useEffect(() => {
    if (transcripts.length === 0) {
      setSelection(null);
      setExpandedRowKey(null);
      setEditingSpeaker(null);
      setSpeakerError(null);
      setSavedTranscript(null);
      setSavedNoticeVisible(false);
      setSaveTranscriptError(null);
      setWordReplacements([]);
      setWordFixTarget(null);
      setWordFixDraft("");
      setCapturedContexts([]);
      capturedContextsRef.current = [];
    } else if (
      editingSpeaker &&
      !remoteSpeakers.some((s) => s.id === editingSpeaker.id)
    ) {
      setEditingSpeaker(null);
      setSpeakerError(null);
    }
  }, [transcripts.length, editingSpeaker, remoteSpeakers]);

  const readValidSelection = useCallback((): HighlightedSelection | null => {
    const sel = window.getSelection();
    const raw = sel?.toString().trim() ?? "";
    if (raw.length < 2 || raw.length > 180) {
      return null;
    }
    const toRow = (node: Node | null | undefined): HTMLElement | null => {
      if (!node) return null;
      const el = node instanceof Element ? node : node.parentElement;
      if (el?.closest("[data-action-tray]")) return null;
      return (el?.closest("[data-segment-id]") as HTMLElement | null) ?? null;
    };
    const anchorRow = toRow(sel?.anchorNode);
    const focusRow = toRow(sel?.focusNode);
    // Require both ends of the highlight to reside inside the exact same transcript row
    if (
      !anchorRow ||
      !focusRow ||
      anchorRow !== focusRow ||
      !scrollRef.current?.contains(anchorRow)
    ) {
      return null;
    }
    const segmentId = anchorRow.dataset.segmentId || `phrase-${Date.now()}`;
    const speaker = anchorRow.dataset.speaker === "user" ? "user" : "system";
    const speakerId = anchorRow.dataset.speakerId || null;
    const speakerLabel = anchorRow.dataset.speakerLabel || null;
    const rawColor = anchorRow.dataset.speakerColor;
    const parsedColor =
      rawColor !== undefined && rawColor !== "" ? Number(rawColor) : null;
    const speakerColor =
      parsedColor !== null && Number.isFinite(parsedColor) ? parsedColor : null;
    const timestamp = anchorRow.dataset.timestamp || undefined;
    return {
      text: raw,
      segmentId,
      speaker,
      speakerId,
      speakerLabel,
      speakerColor,
      timestamp,
    };
  }, []);

  // Track document-level selection updates while Record Mode is active.
  // Defer setting a new selection until `mouseup` so dragging across characters never
  // triggers mid-drag re-renders or shifts layout under the user's cursor.
  useEffect(() => {
    if (!active) return;
    const syncSelection = () => {
      if (
        phraseBarRef.current &&
        document.activeElement &&
        phraseBarRef.current.contains(document.activeElement)
      ) {
        return;
      }
      const next = readValidSelection();
      setSelection((prev) => {
        if (
          prev?.text === next?.text &&
          prev?.segmentId === next?.segmentId &&
          prev?.speaker === next?.speaker
        ) {
          return prev;
        }
        return next;
      });
    };
    const onMouseDown = () => {
      pointerDownRef.current = true;
    };
    const onPointerRelease = () => {
      if (!pointerDownRef.current) return;
      pointerDownRef.current = false;
      syncSelection();
    };
    const onSelectionChange = () => {
      if (pointerDownRef.current) return;
      syncSelection();
    };
    document.addEventListener("mousedown", onMouseDown);
    document.addEventListener("mouseup", onPointerRelease);
    document.addEventListener("pointercancel", onPointerRelease);
    window.addEventListener("blur", onPointerRelease);
    document.addEventListener("selectionchange", onSelectionChange);
    return () => {
      pointerDownRef.current = false;
      document.removeEventListener("mousedown", onMouseDown);
      document.removeEventListener("mouseup", onPointerRelease);
      document.removeEventListener("pointercancel", onPointerRelease);
      window.removeEventListener("blur", onPointerRelease);
      document.removeEventListener("selectionchange", onSelectionChange);
    };
  }, [active, readValidSelection]);

  const handleRowClick = useCallback(
    (seg: TranscriptSegment) => {
      if (readValidSelection()) return;
      setSelection(null);
      setExpandedRowKey((prev) => (prev === seg.id ? null : seg.id));
    },
    [readValidSelection]
  );

  const handleSelectRowAction = useCallback(
    (
      seg: TranscriptSegment,
      opts: { lens?: PresetInspectLens; customQuestion?: string }
    ) => {
      setExpandedRowKey(null);
      setSelection(null);
      onInspectSegment(seg, opts);
    },
    [onInspectSegment]
  );

  const handleSelectPhraseAction = useCallback(
    (
      seg: TranscriptSegment,
      phrase: string,
      opts: { lens?: PresetInspectLens; customQuestion?: string }
    ) => {
      const clean = phrase.trim();
      if (!clean) return;
      setExpandedRowKey(null);
      setSelection(null);
      window.getSelection()?.removeAllRanges();
      onInspectPhrase({
        segmentId: `${seg.id}:phrase:${shortPhraseHash(clean)}`,
        excerpt: clean,
        speaker: seg.speaker === "user" ? "user" : "system",
        speakerId: seg.speakerId ?? null,
        speakerLabel: seg.speakerLabel ?? null,
        speakerColor: seg.speakerColor ?? null,
        timestamp: seg.timestamp,
        isPhrase: true,
        force: true,
        lens: opts.customQuestion ? "custom" : (opts.lens ?? "define"),
        customQuestion: opts.customQuestion ?? null,
      });
    },
    [onInspectPhrase]
  );

  const handleFlagPhraseText = useCallback(
    (seg: TranscriptSegment, phrase: string) => {
      const clean = phrase.trim();
      if (!clean) return;
      onFlagPhrase({
        segmentId: seg.id,
        text: clean,
        speaker: seg.speaker === "user" ? "user" : "system",
        speakerId: seg.speakerId ?? null,
        speakerLabel: seg.speakerLabel ?? null,
        speakerColor: seg.speakerColor ?? null,
        timestamp: seg.timestamp,
      });
    },
    [onFlagPhrase]
  );

  const handleReportExcerptMishear = useCallback((excerpt: string) => {
    setExpandedRowKey(null);
    setSelection(null);
    window.getSelection()?.removeAllRanges();
    setMishearExcerpt(excerpt);
    setReportingMishear(true);
  }, []);

  const handleQuickFlagMishear = useCallback(
    (sec: TranscriptSection, phrase: string) => {
      handleOpenWordFix(
        {
          sectionId: sec.id,
          segmentIds: sec.segmentIds,
          speaker: sec.speaker,
          speakerId: sec.speakerId ?? null,
          speakerLabel: sec.speakerLabel ?? null,
          speakerColor: sec.speakerColor ?? null,
          timestamp: sec.timestamp,
          excerpt: phrase,
          fullSegmentText: sec.text,
        },
        "flag"
      );
    },
    [handleOpenWordFix]
  );

  const handleStartWordFix = useCallback(
    (sec: TranscriptSection, phrase: string) => {
      handleOpenWordFix({
        sectionId: sec.id,
        segmentIds: sec.segmentIds,
        speaker: sec.speaker,
        speakerId: sec.speakerId ?? null,
        speakerLabel: sec.speakerLabel ?? null,
        speakerColor: sec.speakerColor ?? null,
        timestamp: sec.timestamp,
        excerpt: phrase,
        fullSegmentText: sec.text,
      });
    },
    [handleOpenWordFix]
  );

  const handleCloseExpandedActions = useCallback(() => {
    setExpandedRowKey(null);
  }, []);

  const handleInterimClick = (speaker: "user" | "system", text: string) => {
    const clean = text.trim();
    if (clean.split(/\s+/).length < 2) return;
    if (readValidSelection()) return;
    setSelection(null);
    const key = `interim-${speaker}`;
    setExpandedRowKey((prev) => (prev === key ? null : key));
  };

  const handleRunInterimAction = (
    speaker: "user" | "system",
    text: string,
    opts: { lens?: PresetInspectLens; customQuestion?: string }
  ) => {
    const clean = text.trim();
    if (!clean) return;
    setExpandedRowKey(null);
    setSelection(null);
    onInspectPhrase({
      segmentId: `interim-${speaker}-${Date.now()}`,
      excerpt: clean,
      speaker,
      isPhrase: false,
      force: true,
      lens: opts.lens,
      customQuestion: opts.customQuestion,
    });
  };

  if (!active) return null;

  const hasTranscriptContent =
    sections.length > 0 || Boolean(interimSystem) || Boolean(interimUser);
  const flagCount = flaggedExcerpts.length;

  const lastSection = sections[sections.length - 1];
  const interimAnchorKey = lastSection
    ? `${lastSection.id}:${lastSection.segmentIds.length}`
    : "none";
  const systemNowMs =
    interimSystemAt && interimSystemAt > 0 ? interimSystemAt : Date.now();
  const userNowMs =
    interimUserAt && interimUserAt > 0 ? interimUserAt : Date.now();

  let attachSystemInline = false;
  if (!interimSystem.trim()) {
    interimPlacementRef.current.system = null;
  } else if (
    interimPlacementRef.current.system &&
    interimPlacementRef.current.system.anchorKey === interimAnchorKey
  ) {
    attachSystemInline = interimPlacementRef.current.system.inline;
  } else {
    attachSystemInline = canAttachInlineInterim(
      lastSection,
      "system",
      interimSystem,
      systemNowMs
    );
    interimPlacementRef.current.system = {
      anchorKey: interimAnchorKey,
      inline: attachSystemInline,
    };
  }

  let attachUserInline = false;
  if (!interimUser.trim()) {
    interimPlacementRef.current.user = null;
  } else if (
    !attachSystemInline &&
    interimPlacementRef.current.user &&
    interimPlacementRef.current.user.anchorKey === interimAnchorKey
  ) {
    attachUserInline = interimPlacementRef.current.user.inline;
  } else if (!attachSystemInline) {
    attachUserInline = canAttachInlineInterim(
      lastSection,
      "user",
      interimUser,
      userNowMs
    );
    interimPlacementRef.current.user = {
      anchorKey: interimAnchorKey,
      inline: attachUserInline,
    };
  }

  const stabilizeUiInterim = (
    channel: "system" | "user",
    raw: string
  ): string => {
    const clean = raw.trim();
    if (!clean) {
      interimStableTextRef.current[channel] = null;
      return "";
    }
    const prev = interimStableTextRef.current[channel];
    if (prev && prev.anchorKey === interimAnchorKey) {
      const prevWords = prev.text.split(/\s+/).filter(Boolean).length;
      const nextWords = clean.split(/\s+/).filter(Boolean).length;
      // Guard against mid-utterance collapse glitches (shrinking by >=3 words or >40%)
      if (
        (prevWords >= 4 && nextWords * 10 < prevWords * 6) ||
        nextWords + 2 < prevWords
      ) {
        return prev.text;
      }
    }
    interimStableTextRef.current[channel] = {
      anchorKey: interimAnchorKey,
      text: clean,
    };
    return clean;
  };

  const dedupedSystemInterim = stabilizeUiInterim(
    "system",
    lastSection && lastSection.speaker === "system"
      ? dedupInlineInterim(lastSection.text, interimSystem)
      : interimSystem
  );
  const dedupedUserInterim = stabilizeUiInterim(
    "user",
    lastSection && lastSection.speaker === "user"
      ? dedupInlineInterim(lastSection.text, interimUser)
      : interimUser
  );

  const inlineInterimForLast = attachSystemInline
    ? dedupedSystemInterim
    : attachUserInline
      ? dedupedUserInterim
      : undefined;
  const showStandaloneSystemInterim =
    Boolean(dedupedSystemInterim) && !attachSystemInline;
  const showStandaloneUserInterim =
    Boolean(dedupedUserInterim) && !attachUserInline;

  return (
    <CustomTranscriptActionsContext.Provider value={customToolsContextValue}>
    <div
      className={`flex min-h-0 flex-col border-b border-white/10 bg-emerald-950/20 px-3 py-2 ${
        expandToFill ? "flex-1" : "max-h-[48%] shrink-0"
      }`}
    >
      {/* Compact Live Transcript Header */}
      <div
        data-testid="transcript-drawer-header"
        className="flex shrink-0 items-center justify-between gap-2"
      >
        <div className="flex min-w-0 items-center gap-1.5">
          <AudioLevelBars
            channel="call"
            scales={CALL_BAR_SCALES}
            gain={4.8}
            minRatio={0.18}
            className="flex h-3 items-end gap-[2px]"
            barClassName="w-[2px] rounded-full bg-emerald-300/85 transition-transform duration-100"
            title="Live audio level"
          />
          {latencyMs !== null && (
            <span
              className="min-w-[38px] shrink-0 rounded-full border border-emerald-400/25 bg-emerald-500/10 px-1.5 py-[1px] text-center text-[9px] font-medium text-emerald-300/90 tabular-nums"
              title="Local speech recognition latency per pass"
            >
              {latencyMs}ms
            </span>
          )}

          {isStreaming && (
            <span
              className="ml-0.5 inline-flex shrink-0 items-center gap-1 rounded-full border border-sky-400/40 bg-sky-500/20 px-1.5 py-[1px] text-[9.5px] font-medium text-sky-200"
              title="Generating answer from your recording transcript"
            >
              <Loader2 className="h-2.5 w-2.5 animate-spin text-sky-300" />
              <span>Thinking</span>
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => setTimerMenuOpen((prev) => !prev)}
            aria-label="Timed recording and page context capture"
            className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition ${
              timerRemainingSecs !== null
                ? "border-amber-400/50 bg-amber-500/18 text-amber-100"
                : timerMenuOpen
                  ? "border-sky-400/40 bg-sky-500/15 text-sky-200"
                  : "border-white/10 bg-white/[0.04] text-slate-400 hover:text-slate-200"
            }`}
            title={
              timerRemainingSecs !== null
                ? `Timed capture active (${formatCountdown(timerRemainingSecs)} left) — click to Save & Stop or cancel`
                : "Record transcript + page context for a set duration and auto-save"
            }
          >
            <Timer className="h-2.5 w-2.5" />
            <span
              className={
                timerRemainingSecs !== null ? "font-mono tabular-nums" : ""
              }
            >
              {timerRemainingSecs !== null
                ? formatCountdown(timerRemainingSecs)
                : "Timer"}
            </span>
          </button>

          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={onToggleAutoAnswer}
            aria-label="Toggle automatic question answering"
            className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition ${
              autoAnswer
                ? "border-sky-400/40 bg-sky-500/15 text-sky-200"
                : "border-white/10 bg-white/[0.04] text-slate-400 hover:text-slate-200"
            }`}
            title={
              autoAnswer
                ? "Auto-assist ON: automatically answers detected questions (click to turn off)"
                : "Auto-assist OFF (recommended): only calls AI when you ask or click an action"
            }
          >
            <Zap className="h-2.5 w-2.5" />
            <span>Auto</span>
          </button>

          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={onToggleMic}
            aria-label="Toggle transcribing your microphone while recording"
            className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition ${
              micActive
                ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-200"
                : "border-white/10 bg-white/[0.04] text-slate-400 hover:text-slate-200"
            }`}
            title={
              micActive
                ? "Transcribing your mic too"
                : "Also transcribe your mic"
            }
          >
            {micActive ? (
              <Mic className="h-2.5 w-2.5" />
            ) : (
              <MicOff className="h-2.5 w-2.5" />
            )}
            <span>Mic</span>
          </button>

          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => {
              setMishearExcerpt(null);
              setReportingMishear((prev) => !prev);
            }}
            aria-label="Report misheard audio to watcher"
            className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition ${
              reportingMishear
                ? "border-amber-400/50 bg-amber-500/20 text-amber-100"
                : "border-white/10 bg-white/[0.04] text-slate-400 hover:border-amber-400/35 hover:text-amber-200"
            }`}
            title="Flag misheard audio (saves last 60s of audio & transcript · or press ⌘⌥⇧F)"
          >
            <Bug className="h-2.5 w-2.5" />
          </button>

          <button
            type="button"
            disabled={
              (sections.length === 0 && capturedContexts.length === 0) ||
              savingTranscript
            }
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => void handleSaveTranscript()}
            aria-label="Save transcript"
            className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-slate-100 disabled:pointer-events-none disabled:opacity-35"
            title={
              savedTranscript
                ? `Update saved transcript (${savedTranscript.fileName})`
                : "Save transcript & current page context as Markdown (.md)"
            }
          >
            {savingTranscript ? (
              <Loader2 className="h-3 w-3 animate-spin text-emerald-300" />
            ) : savedFlash ? (
              <Check className="h-3 w-3 text-emerald-400" />
            ) : (
              <Save className="h-3 w-3" />
            )}
          </button>

          <button
            type="button"
            disabled={sections.length === 0 && flagCount === 0}
            onMouseDown={(e) => e.preventDefault()}
            onClick={handleCopyTranscript}
            aria-label={
              viewFilter === "flagged"
                ? "Copy flagged excerpts"
                : "Copy full transcript"
            }
            className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-slate-100 disabled:pointer-events-none disabled:opacity-35"
            title={
              viewFilter === "flagged"
                ? "Copy flagged excerpts"
                : "Copy full transcript"
            }
          >
            {copied ? (
              <Check className="h-3 w-3 text-emerald-400" />
            ) : (
              <Copy className="h-3 w-3" />
            )}
          </button>
          <button
            type="button"
            disabled={transcripts.length === 0 && flagCount === 0}
            onMouseDown={(e) => e.preventDefault()}
            onClick={onClearTranscripts}
            aria-label="Clear transcript"
            className="rounded-md p-1 text-slate-500 transition hover:bg-white/10 hover:text-slate-200 disabled:pointer-events-none disabled:opacity-35"
            title="Clear transcript & flags"
          >
            <Trash2 className="h-3 w-3" />
          </button>
        </div>
      </div>

      {message && /warn|fail|error|stop/i.test(message) && (
        <div
          className="mt-1 truncate text-[10px] text-amber-300/90"
          title={message}
        >
          {message}
        </div>
      )}

      {/* Inline Timed Recording & Page Context Capture Strip */}
      {timerMenuOpen && (
        <div className="mt-1.5 space-y-1.5 rounded-lg border border-sky-400/30 bg-slate-900/90 px-2 py-1.5 text-[10px]">
          {timerRemainingSecs !== null ? (
            <div className="flex items-center justify-between gap-2">
              <div className="flex min-w-0 items-center gap-1.5 text-amber-100">
                <Timer className="h-3 w-3 shrink-0 text-amber-300" />
                <span className="truncate">
                  Auto-saves in{" "}
                  <strong className="font-mono tabular-nums">
                    {formatCountdown(timerRemainingSecs)}
                  </strong>
                  {includePageContext && (
                    <span className="text-slate-400">
                      {" "}
                      · {capturedContexts.length}{" "}
                      {capturedContexts.length === 1 ? "page" : "pages"}
                    </span>
                  )}
                </span>
              </div>
              <div className="flex shrink-0 items-center gap-1">
                <button
                  type="button"
                  disabled={savingTranscript}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => void finishTimedRecording()}
                  className="inline-flex items-center gap-1 rounded border border-emerald-400/45 bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-medium text-emerald-100 transition hover:bg-emerald-500/30 disabled:opacity-50"
                >
                  <Square className="h-2 w-2 fill-current" />
                  <span>Save &amp; Stop</span>
                </button>
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={cancelTimedRecording}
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
                  onClick={() => setIncludePageContext((prev) => !prev)}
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
                    onClick={() => startTimedRecording(mins)}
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
                      startTimedRecording(parsed);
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
                    onChange={(e) => setCustomMinutesDraft(e.target.value)}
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
      )}

      {/* Inline Highlighted-Word Fix & Training Clip Composer */}
      {wordFixTarget && (
        <div
          data-testid="record-word-fix-composer"
          className={`mt-1.5 space-y-1 rounded-lg border px-2 py-1.5 ${
            wordFixTarget.mode === "flag"
              ? "border-amber-400/35 bg-amber-500/[0.08]"
              : "border-emerald-400/35 bg-emerald-500/[0.08]"
          }`}
        >
          <div
            className={`flex items-center justify-between gap-1.5 text-[10px] ${
              wordFixTarget.mode === "flag"
                ? "text-amber-200/90"
                : "text-emerald-200/90"
            }`}
          >
            <span className="truncate">
              {wordFixTarget.mode === "flag"
                ? `Heard: “${wordFixTarget.excerpt}” → what word was actually said?`
                : `Heard: “${wordFixTarget.excerpt}” → fix & save audio clip`}
            </span>
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => {
                setWordFixTarget(null);
                setWordFixDraft("");
              }}
              aria-label="Cancel word fix"
              className="rounded p-0.5 text-slate-400 hover:bg-white/10 hover:text-slate-100"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
          <div className="flex items-center gap-1.5">
            <input
              ref={wordFixInputRef}
              type="text"
              value={wordFixDraft}
              disabled={savingWordFix}
              aria-label="Corrected word or phrase"
              placeholder={
                wordFixTarget.mode === "flag"
                  ? "Type what was actually said (optional — Enter to save)..."
                  : "Type correct word or phrase..."
              }
              onChange={(e) => setWordFixDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  void handleSubmitWordFix(false);
                } else if (e.key === "Escape") {
                  e.preventDefault();
                  e.stopPropagation();
                  setWordFixTarget(null);
                  setWordFixDraft("");
                }
              }}
              className="min-w-0 flex-1 rounded border border-white/12 bg-slate-950/90 px-2 py-0.5 text-[11px] text-slate-100 placeholder:text-slate-500 focus:border-emerald-400/55 focus:outline-none"
            />
            <button
              type="button"
              disabled={savingWordFix}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => void handleSubmitWordFix(true)}
              title="Bookmark & save audio clip now without editing text yet"
              className="shrink-0 rounded border border-amber-400/40 bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-100 hover:bg-amber-500/25 disabled:opacity-50"
            >
              Flag Only
            </button>
            <button
              type="button"
              disabled={
                savingWordFix ||
                (wordFixTarget.mode === "fix" && !wordFixDraft.trim())
              }
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => void handleSubmitWordFix(false)}
              className="shrink-0 rounded border border-emerald-400/45 bg-emerald-500/22 px-2 py-0.5 text-[10px] font-medium text-emerald-100 hover:bg-emerald-500/32 disabled:opacity-50"
            >
              {savingWordFix
                ? "Saving..."
                : wordFixDraft.trim()
                  ? "Save Fix"
                  : "Save Flag"}
            </button>
          </div>
        </div>
      )}

      {/* Inline Record Mishear Bug Report Composer (writes drop-*-record.json to watcher inbox) */}
      {reportingMishear && (
        <div
          data-testid="record-mishear-composer"
          className="mt-1.5 space-y-1 rounded-lg border border-amber-400/35 bg-amber-500/[0.08] px-2 py-1.5"
        >
          <div className="flex items-center gap-1.5">
            <span className="shrink-0 text-[10px] font-medium text-amber-200/85">
              Misheard:
            </span>
            <input
              ref={mishearExcerptInputRef}
              type="text"
              value={mishearExcerpt ?? ""}
              disabled={savingMishear}
              aria-label="Misheard word or phrase"
              onChange={(e) => setMishearExcerpt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  void submitMishearReport();
                } else if (e.key === "Escape") {
                  e.preventDefault();
                  e.stopPropagation();
                  setReportingMishear(false);
                  setMishearNote("");
                  setMishearExcerpt(null);
                  setMishearError(null);
                }
              }}
              placeholder="Word or phrase that was misheard (optional)"
              className="min-w-0 flex-1 rounded border border-white/10 bg-slate-950/75 px-1.5 py-0.5 text-[11px] text-amber-100 placeholder:text-slate-500 focus:border-amber-400/50 focus:outline-none"
            />
          </div>
          <div className="flex items-center gap-1.5">
            <input
              ref={mishearInputRef}
              type="text"
              value={mishearNote}
              disabled={savingMishear}
              aria-label="What was actually said"
              onChange={(e) => setMishearNote(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  void submitMishearReport();
                } else if (e.key === "Escape") {
                  e.preventDefault();
                  e.stopPropagation();
                  setReportingMishear(false);
                  setMishearNote("");
                  setMishearExcerpt(null);
                  setMishearError(null);
                }
              }}
              placeholder="What was actually said? (optional — Enter to save)"
              className="min-w-0 flex-1 bg-transparent text-[11px] text-white placeholder:text-slate-400 focus:outline-none"
            />
            <button
              type="button"
              disabled={savingMishear}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => {
                const excerpt = (mishearExcerpt ?? "").trim() || null;
                setReportingMishear(false);
                setMishearNote("");
                setMishearExcerpt(null);
                setMishearError(null);
                void api.toggleVoiceFlag({ excerpt }).catch(() => {});
              }}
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
              onClick={() => {
                setReportingMishear(false);
                setMishearNote("");
                setMishearExcerpt(null);
                setMishearError(null);
              }}
              className="rounded px-1.5 py-0.5 text-[10px] text-slate-400 hover:bg-white/10 hover:text-slate-200"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={savingMishear}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => void submitMishearReport()}
              className="rounded border border-amber-400/45 bg-amber-500/20 px-2 py-0.5 text-[10px] font-medium text-amber-100 hover:bg-amber-500/30 disabled:opacity-50"
            >
              {savingMishear ? "Saving..." : "Save"}
            </button>
          </div>
          {mishearError && (
            <div className="truncate text-[10px] text-rose-300" title={mishearError}>
              {mishearError}
            </div>
          )}
        </div>
      )}

      {mishearError && !reportingMishear && (
        <div className="mt-1 flex items-center justify-between gap-2 rounded-md border border-rose-400/35 bg-rose-500/12 px-2 py-1 text-[10px] text-rose-200">
          <span className="truncate">{mishearError}</span>
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => setMishearError(null)}
            aria-label="Dismiss mishear error"
            className="rounded p-0.5 text-rose-200/70 hover:bg-white/10 hover:text-white"
          >
            <X className="h-2.5 w-2.5" />
          </button>
        </div>
      )}

      {saveTranscriptError && (
        <div className="mt-1 flex items-center justify-between gap-2 rounded-md border border-rose-400/35 bg-rose-500/12 px-2 py-1 text-[10px] text-rose-200">
          <span className="truncate">{saveTranscriptError}</span>
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => setSaveTranscriptError(null)}
            aria-label="Dismiss save transcript error"
            className="rounded p-0.5 text-rose-200/70 hover:bg-white/10 hover:text-white"
          >
            <X className="h-2.5 w-2.5" />
          </button>
        </div>
      )}

      {savedTranscript && savedNoticeVisible && !saveTranscriptError && (
        <div className="mt-1 flex items-center justify-between gap-1.5 rounded-md border border-emerald-400/30 bg-emerald-500/10 px-2 py-1 text-[10px] text-emerald-200">
          <span className="min-w-0 flex-1 truncate" title={savedTranscript.path}>
            Saved {savedTranscript.fileName}
          </span>
          <div className="flex shrink-0 items-center gap-1">
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => void handleOpenSavedTranscript(false)}
              className="inline-flex items-center gap-0.5 rounded px-1 py-0.5 text-[9.5px] font-medium text-emerald-100 transition hover:bg-white/10"
              title="Open saved Markdown transcript"
            >
              <ExternalLink className="h-2.5 w-2.5" />
              <span>Open</span>
            </button>
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => void handleOpenSavedTranscript(true)}
              className="inline-flex items-center gap-0.5 rounded px-1 py-0.5 text-[9.5px] font-medium text-emerald-100 transition hover:bg-white/10"
              title="Show saved transcript in folder"
            >
              <FolderOpen className="h-2.5 w-2.5" />
              <span>Folder</span>
            </button>
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => setSavedNoticeVisible(false)}
              aria-label="Dismiss saved transcript notice"
              className="rounded p-0.5 text-emerald-200/70 hover:bg-white/10 hover:text-white"
            >
              <X className="h-2.5 w-2.5" />
            </button>
          </div>
        </div>
      )}

      {savedMishearLabel && !reportingMishear && !mishearError && (
        <div className="mt-1 flex items-center justify-between gap-2 rounded-md border border-emerald-400/30 bg-emerald-500/12 px-2 py-1 text-[10px] text-emerald-200">
          <span className="truncate">{savedMishearLabel}</span>
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => setSavedMishearLabel(null)}
            aria-label="Dismiss saved clip notice"
            className="rounded p-0.5 text-emerald-200/70 hover:bg-white/10 hover:text-white"
          >
            <X className="h-2.5 w-2.5" />
          </button>
        </div>
      )}

      {/* Selection / Filter / Hint Strip (fixed h-7 when idle = zero vertical jump; expands cleanly when a phrase is highlighted) */}
      <div
        ref={phraseBarRef}
        className={`mt-1.5 flex shrink-0 items-center ${selection ? "" : "h-7"}`}
      >
          {selection ? (
            <div className="w-full rounded-lg border border-amber-400/35 bg-slate-900/95 p-1.5">
              <div className="flex items-center justify-between gap-1.5">
                <span className="min-w-0 flex-1 truncate text-[10.5px] font-medium text-amber-100">
                  “{selection.text}”
                </span>
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => {
                    const target = selection;
                    const sec = findSectionById(target.segmentId);
                    handleOpenWordFix(
                      {
                        sectionId: sec?.id ?? target.segmentId,
                        segmentIds: sec?.segmentIds ?? [target.segmentId],
                        speaker: target.speaker,
                        speakerId: target.speakerId ?? null,
                        speakerLabel: target.speakerLabel ?? null,
                        speakerColor: target.speakerColor ?? null,
                        timestamp: target.timestamp,
                        excerpt: target.text,
                        fullSegmentText: sec?.text ?? target.text,
                      },
                      "flag"
                    );
                  }}
                  className="inline-flex shrink-0 items-center gap-1 rounded-md border border-rose-400/45 bg-rose-500/20 px-1.5 py-0.5 text-[10px] font-medium text-rose-100 transition hover:bg-rose-500/30"
                  title="Flag as misheard and save exact audio clip for training"
                >
                  <Flag className="h-2.5 w-2.5" />
                  <span>Flag Mishear</span>
                </button>
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => {
                    const target = selection;
                    const sec = findSectionById(target.segmentId);
                    handleOpenWordFix({
                      sectionId: sec?.id ?? target.segmentId,
                      segmentIds: sec?.segmentIds ?? [target.segmentId],
                      speaker: target.speaker,
                      speakerId: target.speakerId ?? null,
                      speakerLabel: target.speakerLabel ?? null,
                      speakerColor: target.speakerColor ?? null,
                      timestamp: target.timestamp,
                      excerpt: target.text,
                      fullSegmentText: sec?.text ?? target.text,
                    });
                  }}
                  className="inline-flex shrink-0 items-center gap-1 rounded-md border border-emerald-400/45 bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-medium text-emerald-100 transition hover:bg-emerald-500/30"
                  title="Edit highlighted word & save correction clip for training"
                >
                  <Pencil className="h-2.5 w-2.5" />
                  <span>Fix</span>
                </button>
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => {
                    const target = selection;
                    setSelection(null);
                    window.getSelection()?.removeAllRanges();
                    onFlagPhrase({
                      segmentId: target.segmentId,
                      text: target.text,
                      speaker: target.speaker,
                      speakerId: target.speakerId ?? null,
                      speakerLabel: target.speakerLabel ?? null,
                      speakerColor: target.speakerColor ?? null,
                      timestamp: target.timestamp,
                    });
                  }}
                  className="inline-flex shrink-0 items-center gap-1 rounded-md border border-amber-400/45 bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-medium text-amber-100 transition hover:bg-amber-500/30"
                  title="Bookmark this phrase (no AI call yet)"
                >
                  <Flag className="h-2.5 w-2.5" />
                  <span>Flag</span>
                </button>
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => {
                    setSelection(null);
                    window.getSelection()?.removeAllRanges();
                  }}
                  aria-label="Dismiss phrase selection"
                  className="rounded p-0.5 text-slate-400 transition hover:bg-white/10 hover:text-white"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
              <InlineExcerptActions
                excerpt={selection.text}
                autoFocus={false}
                showCloseButton={false}
                placeholder="Ask or instruct about this phrase..."
                onSelectLens={(lens) => {
                  const target = selection;
                  setSelection(null);
                  window.getSelection()?.removeAllRanges();
                  onInspectPhrase({
                    segmentId: `${target.segmentId}:phrase:${shortPhraseHash(target.text)}`,
                    excerpt: target.text,
                    speaker: target.speaker,
                    speakerId: target.speakerId ?? null,
                    speakerLabel: target.speakerLabel ?? null,
                    speakerColor: target.speakerColor ?? null,
                    timestamp: target.timestamp,
                    isPhrase: true,
                    force: true,
                    lens,
                  });
                }}
                onAskCustom={(customQuestion) => {
                  const target = selection;
                  setSelection(null);
                  window.getSelection()?.removeAllRanges();
                  onInspectPhrase({
                    segmentId: `${target.segmentId}:phrase:${shortPhraseHash(target.text)}`,
                    excerpt: target.text,
                    speaker: target.speaker,
                    speakerId: target.speakerId ?? null,
                    speakerLabel: target.speakerLabel ?? null,
                    speakerColor: target.speakerColor ?? null,
                    timestamp: target.timestamp,
                    isPhrase: true,
                    force: true,
                    lens: "custom",
                    customQuestion,
                  });
                }}
                onReportMishear={() => handleReportExcerptMishear(selection.text)}
                onClose={() => {
                  setSelection(null);
                  window.getSelection()?.removeAllRanges();
                }}
              />
            </div>
          ) : flagCount > 0 ? (
            <div className="flex w-full items-center justify-between gap-2 text-[10px]">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => setViewFilter("all")}
                  className={`rounded-md px-1.5 py-0.5 font-medium transition ${
                    viewFilter === "all"
                      ? "bg-white/12 text-slate-100"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  All ({sections.length})
                </button>
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => setViewFilter("flagged")}
                  className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 font-medium transition ${
                    viewFilter === "flagged"
                      ? "border-amber-400/50 bg-amber-500/20 text-amber-100"
                      : "border-amber-400/25 bg-amber-500/10 text-amber-200/90 hover:bg-amber-500/18"
                  }`}
                >
                  <Flag className="h-2.5 w-2.5 fill-amber-400/35" />
                  <span>Flagged ({flagCount})</span>
                </button>
              </div>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={onClearFlags}
                className="text-[9.5px] text-slate-400 transition hover:text-slate-200"
                title="Clear all flagged lines and phrases"
              >
                Clear flags
              </button>
            </div>
          ) : (
            <div className="flex w-full items-center justify-between gap-1.5 text-[9.5px] text-slate-400/85">
              <span className="inline-flex min-w-0 items-center gap-1 truncate">
                <Flag className="h-2.5 w-2.5 shrink-0 text-amber-400/80" />
                <span className="truncate">
                  {remoteSpeakers.length > 0
                    ? `${remoteSpeakers.length} remote ${
                        remoteSpeakers.length === 1 ? "speaker" : "speakers"
                      } · click badge to name or merge`
                    : "Click any line to ask, critique, or explain · highlight a phrase"}
                </span>
              </span>
              {sections.length > 0 && (
                <span className="shrink-0 font-mono text-[9px] text-slate-500 tabular-nums">
                  {sections.length}{" "}
                  {sections.length === 1 ? "section" : "sections"}
                </span>
              )}
            </div>
          )}
      </div>

      {/* Inline Speaker Rename & Merge Editor (opens on clicking any remote speaker badge) */}
      {editingSpeaker && (
        <div className="mt-1.5 rounded-lg border border-sky-400/35 bg-slate-900/95 p-1.5 text-[10.5px]">
          <form
            onSubmit={handleSaveSpeakerName}
            className="flex items-center gap-1.5"
          >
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
              onChange={(e) => setSpeakerNameDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  e.stopPropagation();
                  setEditingSpeaker(null);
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
              onClick={() => setEditingSpeaker(null)}
              aria-label="Close speaker editor"
              className="rounded p-0.5 text-slate-400 transition hover:bg-white/10 hover:text-white"
            >
              <X className="h-3 w-3" />
            </button>
          </form>
          {speakerError && (
            <div className="mt-1 truncate text-[9.5px] text-rose-300" title={speakerError}>
              {speakerError}
            </div>
          )}
          {remoteSpeakers.filter((s) => s.id !== editingSpeaker.id).length >
            0 && (
            <div className="mt-1.5 flex flex-wrap items-center gap-1 border-t border-white/10 pt-1 text-[9.5px] text-slate-400">
              <span>Merge into:</span>
              {remoteSpeakers
                .filter((s) => s.id !== editingSpeaker.id)
                .map((other) => (
                  <button
                    key={other.id}
                    type="button"
                    disabled={speakerSaving}
                    onClick={() => void handleMergeSpeakerInto(other.id)}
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
      )}

      {/* Live Clickable Transcript OR Flagged View (fills available height without ever clipping PromptBar or chat feed below) */}
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        data-testid="record-transcript-viewport"
        className={`hud-scroll hud-scroll-stable mt-1.5 space-y-1.5 overflow-y-auto rounded-xl border border-white/8 bg-slate-950/65 px-2.5 py-2 select-text ${
          expandToFill ? "min-h-0 flex-1" : "h-[220px] min-h-[100px] flex-1"
        }`}
      >
        {viewFilter === "flagged" && flagCount > 0 ? (
          flaggedExcerpts.map((item) => {
            const isThem = item.speaker === "system";
            const speakerBadgeLabel =
              item.speakerLabel?.trim() || (isThem ? "Them" : "You");
            const flagRowKey = `flag:${item.id}`;
            const isFlagExpanded = expandedRowKey === flagRowKey;
            const runFlaggedAction = (opts: {
              lens?: PresetInspectLens;
              customQuestion?: string;
            }) => {
              setExpandedRowKey(null);
              if (!item.isPhrase) {
                const liveSection = sections.find((s) => s.id === item.segmentId);
                if (liveSection) {
                  onInspectSegment(liveSection.mergedSegment, opts);
                  return;
                }
                const liveSeg = transcripts.find((t) => t.id === item.segmentId);
                if (liveSeg) {
                  onInspectSegment(liveSeg, opts);
                  return;
                }
              }
              onInspectPhrase({
                segmentId: item.isPhrase
                  ? `${item.segmentId}:phrase:${shortPhraseHash(item.text)}`
                  : item.segmentId,
                excerpt: item.text,
                speaker: item.speaker,
                speakerId: item.speakerId ?? null,
                speakerLabel: item.speakerLabel ?? null,
                speakerColor: item.speakerColor ?? null,
                timestamp: item.timestamp,
                isPhrase: item.isPhrase,
                force: item.isPhrase || Boolean(opts.customQuestion),
                lens: opts.lens,
                customQuestion: opts.customQuestion,
              });
            };
            const toggleFlagExpanded = () => {
              setExpandedRowKey((prev) =>
                prev === flagRowKey ? null : flagRowKey
              );
            };
            return (
              <div
                key={item.id}
                role="button"
                tabIndex={0}
                aria-expanded={isFlagExpanded}
                onClick={toggleFlagExpanded}
                onKeyDown={(e) => {
                  if (e.target !== e.currentTarget) return;
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    toggleFlagExpanded();
                  }
                }}
                title={
                  isFlagExpanded
                    ? "Click to hide actions"
                    : "Click for options (ask, critique, explain, reply)"
                }
                className={`group cursor-pointer rounded-lg border px-2 py-1.5 transition-colors ${
                  isFlagExpanded
                    ? "border-sky-400/45 bg-sky-500/12"
                    : "border-amber-400/30 bg-amber-500/[0.08] hover:border-amber-300/50 hover:bg-amber-500/[0.14]"
                }`}
              >
                <div className="flex min-h-[18px] select-none items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <span
                      className={`inline-flex max-w-[116px] shrink-0 items-center truncate rounded px-1.5 py-[1px] text-[9.5px] font-semibold ${
                        isThem
                          ? remoteBadgeClasses(item.speakerColor)
                          : "bg-sky-500/20 text-sky-300"
                      }`}
                    >
                      {speakerBadgeLabel}
                    </span>
                    {item.isPhrase && (
                      <span className="shrink-0 rounded bg-amber-500/25 px-1 py-[1px] text-[9px] font-medium text-amber-200">
                        Phrase
                      </span>
                    )}
                    {formatShortTime(item.timestamp) && (
                      <span className="font-mono text-[9.5px] text-amber-200/55 tabular-nums">
                        {formatShortTime(item.timestamp)}
                      </span>
                    )}
                  </div>
                  <button
                    type="button"
                    onMouseDown={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                    }}
                    onClick={(e) => {
                      e.stopPropagation();
                      onRemoveFlag(item.id);
                    }}
                    aria-label="Remove flag"
                    title="Remove flag"
                    className="shrink-0 rounded p-0.5 text-amber-200/70 transition hover:bg-white/10 hover:text-white"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
                <p className="mt-0.5 text-[11.5px] leading-[1.5] text-amber-50/95">
                  {item.isPhrase ? `“${item.text}”` : item.text}
                </p>
                {isFlagExpanded && (
                  <InlineExcerptActions
                    excerpt={item.text}
                    cachedLenses={cachedLensesBySegment?.get(
                      item.isPhrase
                        ? `${item.segmentId}:phrase:${shortPhraseHash(item.text)}`
                        : item.segmentId
                    )}
                    isFlagged
                    onSelectLens={(lens) => runFlaggedAction({ lens })}
                    onAskCustom={(customQuestion) =>
                      runFlaggedAction({ customQuestion })
                    }
                    onToggleFlag={() => {
                      setExpandedRowKey(null);
                      onRemoveFlag(item.id);
                    }}
                    onReportMishear={() => handleReportExcerptMishear(item.text)}
                    onClose={handleCloseExpandedActions}
                  />
                )}
              </div>
            );
          })
        ) : !hasTranscriptContent ? (
          <p className="px-1 py-0.5 text-[11px] text-slate-400">
            Waiting for speech...
          </p>
        ) : (
          <>
            <FinalizedTranscriptList
              sections={sections}
              activeInspectSegmentId={activeInspectSegmentId}
              expandedRowKey={expandedRowKey}
              exploredSegmentIds={exploredSegmentIds}
              cachedLensesBySegment={cachedLensesBySegment}
              flaggedLineIds={flaggedLineIds}
              flaggedPhrasesBySegment={flaggedPhrasesBySegment}
              inlineInterimForLast={inlineInterimForLast || undefined}
              onRowClick={handleRowClick}
              onSelectAction={handleSelectRowAction}
              onSelectPhraseAction={handleSelectPhraseAction}
              onReportMishear={handleReportExcerptMishear}
              onQuickFlagMishear={handleQuickFlagMishear}
              onStartWordFix={handleStartWordFix}
              onCloseActions={handleCloseExpandedActions}
              onToggleFlag={onToggleFlagSegment}
              onFlagPhraseText={handleFlagPhraseText}
              onEditSpeaker={handleOpenSpeakerEditor}
            />
            {showStandaloneSystemInterim && (
              <div
                role="button"
                tabIndex={0}
                aria-expanded={expandedRowKey === "interim-system"}
                data-segment-id="interim-system"
                data-speaker="system"
                onClick={() => handleInterimClick("system", dedupedSystemInterim)}
                onKeyDown={(e) => {
                  if (e.target !== e.currentTarget) return;
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    handleInterimClick("system", dedupedSystemInterim);
                  }
                }}
                title="Live caption — click for options"
                className={`group cursor-pointer rounded-lg border px-2.5 py-2 transition-colors ${
                  expandedRowKey === "interim-system"
                    ? "border-sky-400/45 bg-sky-500/12"
                    : "border-transparent hover:border-white/10 hover:bg-white/[0.04]"
                }`}
              >
                <div className="flex min-h-[18px] select-none items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <span className="inline-flex max-w-[116px] shrink-0 items-center truncate rounded bg-white/[0.08] px-1.5 py-[1px] text-[9.5px] font-semibold text-slate-300">
                      Them
                    </span>
                    <span
                      className="h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-slate-400/80"
                      aria-hidden="true"
                    />
                  </div>
                  <ChevronRight
                    className={`h-3 w-3 shrink-0 transition ${
                      expandedRowKey === "interim-system"
                        ? "rotate-90 text-sky-300 opacity-100"
                        : "text-slate-500 opacity-0 group-hover:text-sky-300 group-hover:opacity-100"
                    }`}
                  />
                </div>
                <p className="mt-1 text-[12.5px] leading-[1.55] text-slate-400">
                  {dedupedSystemInterim}
                </p>
                {expandedRowKey === "interim-system" && (
                  <InlineExcerptActions
                    excerpt={dedupedSystemInterim}
                    onSelectLens={(lens) =>
                      handleRunInterimAction("system", dedupedSystemInterim, { lens })
                    }
                    onAskCustom={(customQuestion) =>
                      handleRunInterimAction("system", dedupedSystemInterim, {
                        customQuestion,
                      })
                    }
                    onReportMishear={() =>
                      handleReportExcerptMishear(dedupedSystemInterim)
                    }
                    onClose={handleCloseExpandedActions}
                  />
                )}
              </div>
            )}
            {showStandaloneUserInterim && (
              <div
                role="button"
                tabIndex={0}
                aria-expanded={expandedRowKey === "interim-user"}
                data-segment-id="interim-user"
                data-speaker="user"
                onClick={() => handleInterimClick("user", dedupedUserInterim)}
                onKeyDown={(e) => {
                  if (e.target !== e.currentTarget) return;
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    handleInterimClick("user", dedupedUserInterim);
                  }
                }}
                title="Live caption — click for options"
                className={`group cursor-pointer rounded-lg border px-2.5 py-2 transition-colors ${
                  expandedRowKey === "interim-user"
                    ? "border-sky-400/45 bg-sky-500/12"
                    : "border-transparent hover:border-white/10 hover:bg-white/[0.04]"
                }`}
              >
                <div className="flex min-h-[18px] select-none items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <span className="inline-flex max-w-[116px] shrink-0 items-center truncate rounded bg-sky-500/20 px-1.5 py-[1px] text-[9.5px] font-semibold text-sky-300">
                      You
                    </span>
                    <span
                      className="h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-slate-400/80"
                      aria-hidden="true"
                    />
                  </div>
                  <ChevronRight
                    className={`h-3 w-3 shrink-0 transition ${
                      expandedRowKey === "interim-user"
                        ? "rotate-90 text-sky-300 opacity-100"
                        : "text-slate-500 opacity-0 group-hover:text-sky-300 group-hover:opacity-100"
                    }`}
                  />
                </div>
                <p className="mt-1 text-[12.5px] leading-[1.55] text-slate-400">
                  {dedupedUserInterim}
                </p>
                {expandedRowKey === "interim-user" && (
                  <InlineExcerptActions
                    excerpt={dedupedUserInterim}
                    onSelectLens={(lens) =>
                      handleRunInterimAction("user", dedupedUserInterim, { lens })
                    }
                    onAskCustom={(customQuestion) =>
                      handleRunInterimAction("user", dedupedUserInterim, {
                        customQuestion,
                      })
                    }
                    onReportMishear={() =>
                      handleReportExcerptMishear(dedupedUserInterim)
                    }
                    onClose={handleCloseExpandedActions}
                  />
                )}
              </div>
            )}
            <div
              ref={liveFloorSpacerRef}
              aria-hidden="true"
              className="!mt-0 shrink-0"
            />
          </>
        )}
      </div>

      {/* Contextual flagged-excerpts breakdown button (only shown when excerpts are flagged) */}
      {flagCount > 0 && (
        <div className="mt-2 flex shrink-0">
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => onAsk("flagged")}
            disabled={isStreaming}
            className="inline-flex w-full items-center justify-center gap-1 rounded-lg border border-amber-400/45 bg-amber-500/18 px-2 py-1.5 text-[11px] font-medium text-amber-100 transition hover:bg-amber-500/28 disabled:opacity-50"
            title="Break down all flagged lines and phrases in context"
          >
            <Flag className="h-3 w-3 fill-amber-400/35 text-amber-300" />
            <span className="truncate">Flagged ({flagCount})</span>
          </button>
        </div>
      )}
    </div>
    </CustomTranscriptActionsContext.Provider>
  );
});
