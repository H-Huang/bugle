import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  Check,
  Clock,
  Copy,
  Download,
  ExternalLink,
  FileText,
  Flag,
  FolderOpen,
  GitMerge,
  Headphones,
  Loader2,
  Pencil,
  PlayCircle,
  Search,
  Trash2,
  Users,
  X,
} from "lucide-react";
import { formatShortTime, useTransientFlag } from "../lib/hooks";
import { api } from "../lib/ipc";
import { buildTranscriptSections } from "../lib/transcriptSections";
import { remoteBadgeClasses } from "./transcriptDrawerShared";
import type {
  TranscriptSessionCutoffReason,
  TranscriptSessionDetail,
  TranscriptSessionSourceKind,
  TranscriptSessionSummary,
} from "../types";

interface Props {
  sessionVersion: number;
  onCountChange?: (count: number) => void;
  onCloseHistory: () => void;
}

function formatDuration(secs: number): string {
  if (!secs || secs <= 0) return "<1m";
  if (secs < 60) return `${secs}s`;
  if (secs < 3600) {
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return s > 0 ? `${m}m ${s}s` : `${m}m`;
  }
  const h = Math.floor(secs / 3600);
  const m = Math.floor((secs % 3600) / 60);
  return m > 0 ? `${h}h ${m}m` : `${h}h`;
}

function formatClockMs(ms: number): string {
  try {
    return new Date(ms).toLocaleTimeString([], {
      hour: "numeric",
      minute: "2-digit",
    });
  } catch {
    return "";
  }
}

function formatDateTimeMs(ms: number): string {
  try {
    return new Date(ms).toLocaleString([], {
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
    });
  } catch {
    return "";
  }
}

function dayBucketLabel(ms: number, nowMs: number): "Today" | "Yesterday" | "Earlier" {
  const d = new Date(ms);
  const now = new Date(nowMs);
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startOfYesterday = startOfToday - 24 * 60 * 60 * 1000;
  const t = d.getTime();
  if (t >= startOfToday) return "Today";
  if (t >= startOfYesterday) return "Yesterday";
  return "Earlier";
}

function cutoffLabel(reason: TranscriptSessionCutoffReason): string | null {
  switch (reason) {
    case "mediaSwitch":
      return "Switched source";
    case "meetingEnded":
      return "Meeting ended";
    case "silenceGap":
      return "Idle gap";
    case "stopped":
      return "Stopped";
    case "manual":
      return "Saved";
    default:
      return null;
  }
}

function SourceKindBadge({ kind }: { kind: TranscriptSessionSourceKind }) {
  switch (kind) {
    case "meeting":
      return (
        <span className="inline-flex shrink-0 items-center gap-1 rounded bg-sky-500/20 px-1.5 py-[1px] text-[9px] font-semibold text-sky-200">
          <Users className="h-2.5 w-2.5" />
          Meeting
        </span>
      );
    case "video":
      return (
        <span className="inline-flex shrink-0 items-center gap-1 rounded bg-rose-500/20 px-1.5 py-[1px] text-[9px] font-semibold text-rose-200">
          <PlayCircle className="h-2.5 w-2.5" />
          Video
        </span>
      );
    case "media":
      return (
        <span className="inline-flex shrink-0 items-center gap-1 rounded bg-violet-500/20 px-1.5 py-[1px] text-[9px] font-semibold text-violet-200">
          <Headphones className="h-2.5 w-2.5" />
          Media
        </span>
      );
    default:
      return (
        <span className="inline-flex shrink-0 items-center gap-1 rounded bg-emerald-500/20 px-1.5 py-[1px] text-[9px] font-semibold text-emerald-200">
          <FileText className="h-2.5 w-2.5" />
          Recording
        </span>
      );
  }
}

export function TranscriptHistoryPanel({
  sessionVersion,
  onCountChange,
  onCloseHistory,
}: Props) {
  const [sessions, setSessions] = useState<TranscriptSessionSummary[]>([]);
  const [loadingList, setLoadingList] = useState(true);
  const [query, setQuery] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<TranscriptSessionDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [editingTitle, setEditingTitle] = useState(false);
  const [titleDraft, setTitleDraft] = useState("");
  const [busyAction, setBusyAction] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copied, flashCopied] = useTransientFlag(1400);
  const [exported, flashExported] = useTransientFlag(1800);

  useEffect(() => {
    const id = window.setTimeout(() => setDebouncedQuery(query.trim()), 150);
    return () => window.clearTimeout(id);
  }, [query]);

  const sessionsReqIdRef = useRef(0);
  const detailReqIdRef = useRef(0);
  const loadedDetailIdRef = useRef<string | null>(null);

  const fetchSessions = useCallback(
    async (search: string) => {
      const reqId = ++sessionsReqIdRef.current;
      setLoadingList(true);
      setErrorMsg(null);
      try {
        const list = await api.listTranscriptSessions({
          limit: 100,
          query: search || null,
        });
        if (sessionsReqIdRef.current !== reqId) return;
        const items = Array.isArray(list) ? list : [];
        setSessions(items);
        if (!search) {
          onCountChange?.(items.length);
        }
      } catch (err) {
        if (sessionsReqIdRef.current !== reqId) return;
        setErrorMsg(`Failed to load history: ${String(err)}`);
      } finally {
        if (sessionsReqIdRef.current === reqId) {
          setLoadingList(false);
        }
      }
    },
    [onCountChange]
  );

  useEffect(() => {
    void fetchSessions(debouncedQuery);
  }, [debouncedQuery, sessionVersion, fetchSessions]);

  const loadDetail = useCallback((sessionId: string) => {
    if (loadedDetailIdRef.current !== sessionId) {
      loadedDetailIdRef.current = null;
      setDetail(null);
      setLoadingDetail(true);
    }
    setSelectedId(sessionId);
    setEditingTitle(false);
    setConfirmDeleteId(null);
    setErrorMsg(null);
  }, []);

  // Single source of truth for loading and refreshing the selected session detail,
  // guarded by both a monotonic request ID and effect cancellation.
  useEffect(() => {
    if (!selectedId) {
      detailReqIdRef.current += 1;
      loadedDetailIdRef.current = null;
      setLoadingDetail(false);
      return;
    }
    const reqId = ++detailReqIdRef.current;
    let cancelled = false;
    const isInitialLoadForSelection = loadedDetailIdRef.current !== selectedId;
    if (isInitialLoadForSelection) {
      setLoadingDetail(true);
      setErrorMsg(null);
    }
    api
      .getTranscriptSession(selectedId)
      .then((res) => {
        if (cancelled || detailReqIdRef.current !== reqId) return;
        if (res) {
          loadedDetailIdRef.current = selectedId;
          setDetail(res);
        } else {
          loadedDetailIdRef.current = null;
          setSelectedId(null);
          setDetail(null);
        }
      })
      .catch((err) => {
        if (cancelled || detailReqIdRef.current !== reqId) return;
        if (isInitialLoadForSelection) {
          loadedDetailIdRef.current = null;
          setErrorMsg(`Failed to load session: ${String(err)}`);
          setDetail(null);
        }
      })
      .finally(() => {
        if (!cancelled && detailReqIdRef.current === reqId) {
          setLoadingDetail(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId, sessionVersion]);

  const groupedSessions = useMemo(() => {
    const nowMs = Date.now();
    const groups: Array<{
      label: "Today" | "Yesterday" | "Earlier";
      items: TranscriptSessionSummary[];
    }> = [
      { label: "Today", items: [] },
      { label: "Yesterday", items: [] },
      { label: "Earlier", items: [] },
    ];
    for (const s of sessions) {
      const bucket = dayBucketLabel(s.endedAtMs, nowMs);
      const target = groups.find((g) => g.label === bucket);
      target?.items.push(s);
    }
    return groups.filter((g) => g.items.length > 0);
  }, [sessions]);

  const olderNeighbor = useMemo(() => {
    if (!detail) return null;
    const idx = sessions.findIndex((s) => s.id === detail.summary.id);
    if (idx < 0 || idx + 1 >= sessions.length) return null;
    return sessions[idx + 1];
  }, [detail, sessions]);

  const detailSections = useMemo(() => {
    if (!detail) return [];
    return buildTranscriptSections(detail.segments);
  }, [detail]);

  const handleCopyDetail = async () => {
    if (!detail) return;
    const lines = detailSections.map((sec) => {
      const clock = formatShortTime(sec.timestamp);
      const prefix = clock ? `[${clock}] ${sec.speakerLabel}` : sec.speakerLabel;
      return `${prefix}: ${sec.text}`;
    });
    const text = `# ${detail.summary.title}\n\n${lines.join("\n\n")}`;
    try {
      await api.copyToClipboard(text);
      flashCopied();
    } catch {
      try {
        await navigator.clipboard.writeText(text);
        flashCopied();
      } catch {
        // ignore
      }
    }
  };

  const handleSaveRename = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!detail || busyAction) return;
    const clean = titleDraft.trim();
    if (!clean) return;
    setBusyAction(true);
    setErrorMsg(null);
    try {
      const updated = await api.renameTranscriptSession(detail.summary.id, clean);
      setDetail((prev) => (prev ? { ...prev, summary: updated } : prev));
      setSessions((prev) =>
        prev.map((s) => (s.id === updated.id ? updated : s))
      );
      setEditingTitle(false);
    } catch (err) {
      setErrorMsg(`Rename failed: ${String(err)}`);
    } finally {
      setBusyAction(false);
    }
  };

  const handleDelete = async (sessionId: string) => {
    if (busyAction) return;
    setBusyAction(true);
    setErrorMsg(null);
    try {
      await api.deleteTranscriptSession(sessionId);
      setSessions((prev) => {
        const next = prev.filter((s) => s.id !== sessionId);
        if (!debouncedQuery) onCountChange?.(next.length);
        return next;
      });
      if (selectedId === sessionId) {
        setSelectedId(null);
        setDetail(null);
      }
      setConfirmDeleteId(null);
    } catch (err) {
      setErrorMsg(`Delete failed: ${String(err)}`);
    } finally {
      setBusyAction(false);
    }
  };

  const handleMergeWithOlder = async () => {
    if (!detail || !olderNeighbor || busyAction) return;
    setBusyAction(true);
    setErrorMsg(null);
    try {
      const merged = await api.mergeTranscriptSessions(
        olderNeighbor.id,
        detail.summary.id
      );
      if (merged) {
        setSelectedId(merged.summary.id);
        setDetail(merged);
      }
      await fetchSessions(debouncedQuery);
    } catch (err) {
      setErrorMsg(`Merge failed: ${String(err)}`);
    } finally {
      setBusyAction(false);
    }
  };

  const handleExportMarkdown = async () => {
    if (!detail || busyAction) return;
    setBusyAction(true);
    setErrorMsg(null);
    try {
      const saved = await api.exportTranscriptSessionMarkdown(detail.summary.id);
      if (saved) {
        setDetail((prev) =>
          prev
            ? {
                ...prev,
                summary: {
                  ...prev.summary,
                  markdownFileName: saved.fileName,
                  markdownPath: saved.path,
                },
              }
            : prev
        );
        setSessions((prev) =>
          prev.map((s) =>
            s.id === detail.summary.id
              ? {
                  ...s,
                  markdownFileName: saved.fileName,
                  markdownPath: saved.path,
                }
              : s
          )
        );
        flashExported();
      }
    } catch (err) {
      setErrorMsg(`Export failed: ${String(err)}`);
    } finally {
      setBusyAction(false);
    }
  };

  // Detail View for a selected saved transcript session
  if (selectedId) {
    const summary = detail?.summary;
    const markers = detail?.resumeMarkersMs ?? [];

    return (
      <div
        data-testid="transcript-history-detail"
        className="mt-1.5 flex min-h-0 flex-1 flex-col"
      >
        {/* Top bar */}
        <div className="flex shrink-0 items-center justify-between gap-1.5 border-b border-white/10 pb-1.5">
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => {
              setSelectedId(null);
              setDetail(null);
              setEditingTitle(false);
              setConfirmDeleteId(null);
            }}
            className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[10px] font-medium text-slate-300 transition hover:bg-white/10 hover:text-white"
          >
            <ArrowLeft className="h-2.5 w-2.5" />
            <span>History</span>
          </button>

          {summary && (
            <div className="flex items-center gap-1">
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => {
                  setTitleDraft(summary.title);
                  setEditingTitle(true);
                }}
                aria-label="Rename session"
                title="Rename session"
                className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-slate-100"
              >
                <Pencil className="h-3 w-3" />
              </button>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => void handleCopyDetail()}
                aria-label="Copy saved transcript"
                title="Copy full transcript"
                className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-slate-100"
              >
                {copied ? (
                  <Check className="h-3 w-3 text-emerald-400" />
                ) : (
                  <Copy className="h-3 w-3" />
                )}
              </button>
              <button
                type="button"
                disabled={busyAction}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => void handleExportMarkdown()}
                aria-label="Export session to Markdown"
                title={
                  summary.markdownFileName
                    ? `Update exported Markdown (${summary.markdownFileName})`
                    : "Export this session as a Markdown (.md) file"
                }
                className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[10px] font-medium text-slate-300 transition hover:border-emerald-400/40 hover:bg-emerald-500/15 hover:text-emerald-100 disabled:opacity-40"
              >
                {exported ? (
                  <Check className="h-2.5 w-2.5 text-emerald-400" />
                ) : (
                  <Download className="h-2.5 w-2.5" />
                )}
                <span>{exported ? "Exported" : "Export .md"}</span>
              </button>
              {summary.markdownFileName && (
                <>
                  <button
                    type="button"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() =>
                      void api.openSavedTranscript({
                        fileName: summary.markdownFileName,
                        reveal: false,
                      })
                    }
                    aria-label="Open Markdown file"
                    title={`Open ${summary.markdownFileName}`}
                    className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-slate-100"
                  >
                    <ExternalLink className="h-3 w-3" />
                  </button>
                  <button
                    type="button"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() =>
                      void api.openSavedTranscript({
                        fileName: summary.markdownFileName,
                        reveal: true,
                      })
                    }
                    aria-label="Reveal in folder"
                    title="Reveal Markdown file in folder"
                    className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-slate-100"
                  >
                    <FolderOpen className="h-3 w-3" />
                  </button>
                </>
              )}
              {olderNeighbor && (
                <button
                  type="button"
                  disabled={busyAction}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => void handleMergeWithOlder()}
                  aria-label="Merge with previous session"
                  title={`Merge into previous session ("${olderNeighbor.title}")`}
                  className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[10px] font-medium text-slate-300 transition hover:border-sky-400/40 hover:bg-sky-500/15 hover:text-sky-100 disabled:opacity-40"
                >
                  <GitMerge className="h-2.5 w-2.5" />
                  <span>Merge prev</span>
                </button>
              )}
              {confirmDeleteId === summary.id ? (
                <span className="inline-flex items-center gap-1 rounded-md border border-rose-400/40 bg-rose-500/15 px-1.5 py-0.5 text-[10px]">
                  <button
                    type="button"
                    disabled={busyAction}
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => void handleDelete(summary.id)}
                    className="font-semibold text-rose-200 hover:text-white"
                  >
                    Delete
                  </button>
                  <button
                    type="button"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => setConfirmDeleteId(null)}
                    className="text-slate-400 hover:text-white"
                    aria-label="Cancel delete"
                  >
                    <X className="h-2.5 w-2.5" />
                  </button>
                </span>
              ) : (
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => setConfirmDeleteId(summary.id)}
                  aria-label="Delete session"
                  title="Delete saved session"
                  className="rounded-md p-1 text-slate-500 transition hover:bg-rose-500/15 hover:text-rose-300"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              )}
            </div>
          )}
        </div>

        {errorMsg && (
          <div className="mt-1.5 rounded-md border border-rose-400/35 bg-rose-500/15 px-2 py-1 text-[10.5px] text-rose-200">
            {errorMsg}
          </div>
        )}

        {loadingDetail ? (
          <div className="flex flex-1 items-center justify-center py-6 text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin" />
          </div>
        ) : !detail || !summary ? (
          <p className="py-4 text-center text-[11px] text-slate-400">
            Session not found.
          </p>
        ) : (
          <>
            {/* Session Title & Meta */}
            <div className="mt-1.5 shrink-0 space-y-1">
              {editingTitle ? (
                <form
                  onSubmit={(e) => void handleSaveRename(e)}
                  className="flex items-center gap-1"
                >
                  <input
                    type="text"
                    value={titleDraft}
                    onChange={(e) => setTitleDraft(e.target.value)}
                    autoFocus
                    onKeyDown={(e) => {
                      if (e.key === "Escape") {
                        setEditingTitle(false);
                      }
                    }}
                    aria-label="Session title"
                    className="min-w-0 flex-1 rounded-md border border-sky-400/45 bg-slate-900/90 px-2 py-0.5 text-[11.5px] text-slate-100 outline-none"
                  />
                  <button
                    type="submit"
                    disabled={busyAction || !titleDraft.trim()}
                    className="rounded-md border border-emerald-400/40 bg-emerald-500/20 px-2 py-0.5 text-[10px] font-medium text-emerald-100 hover:bg-emerald-500/30 disabled:opacity-40"
                  >
                    Save
                  </button>
                  <button
                    type="button"
                    onClick={() => setEditingTitle(false)}
                    className="rounded-md p-1 text-slate-400 hover:text-white"
                    aria-label="Cancel rename"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </form>
              ) : (
                <div className="flex items-center gap-1.5">
                  <SourceKindBadge kind={summary.sourceKind} />
                  <h3 className="min-w-0 flex-1 truncate text-[12px] font-semibold text-slate-100">
                    {summary.title}
                  </h3>
                  {summary.isActive && (
                    <span className="shrink-0 rounded-full border border-emerald-400/40 bg-emerald-500/15 px-1.5 py-[1px] text-[9px] font-semibold text-emerald-200">
                      Live
                    </span>
                  )}
                </div>
              )}

              <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[10px] text-slate-400">
                <span>{formatDateTimeMs(summary.startedAtMs)}</span>
                <span>·</span>
                <span>{formatDuration(summary.durationSecs)}</span>
                <span>·</span>
                <span>{summary.wordCount} words</span>
                {summary.resumedCount > 0 && (
                  <>
                    <span>·</span>
                    <span className="text-emerald-300/90">
                      Resumed ×{summary.resumedCount}
                    </span>
                  </>
                )}
                {cutoffLabel(summary.cutoffReason) && (
                  <>
                    <span>·</span>
                    <span className="text-slate-500">
                      {cutoffLabel(summary.cutoffReason)}
                    </span>
                  </>
                )}
              </div>
              {summary.speakers.length > 0 && (
                <div className="flex flex-wrap items-center gap-1">
                  {summary.speakers.map((spk, i) => (
                    <span
                      key={`${spk}-${i}`}
                      className="rounded bg-white/[0.07] px-1.5 py-[1px] text-[9.5px] text-slate-300"
                    >
                      {spk}
                    </span>
                  ))}
                </div>
              )}
            </div>

            {/* Flagged Moments if present */}
            {detail.flaggedExcerpts.length > 0 && (
              <div className="mt-2 shrink-0 rounded-lg border border-amber-400/25 bg-amber-500/[0.07] px-2 py-1.5">
                <div className="flex items-center gap-1 text-[10px] font-semibold text-amber-200">
                  <Flag className="h-2.5 w-2.5" />
                  <span>Flagged ({detail.flaggedExcerpts.length})</span>
                </div>
                <ul className="mt-1 space-y-0.5 text-[10.5px] text-amber-100/90">
                  {detail.flaggedExcerpts.slice(0, 6).map((f, idx) => (
                    <li key={idx} className="truncate">
                      <span className="font-medium text-amber-200">
                        {f.speakerLabel}:
                      </span>{" "}
                      {f.text}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {/* Transcript Body */}
            <div className="hud-scroll mt-2 min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-1 select-text">
              {detailSections.length === 0 ? (
                <p className="px-1 py-2 text-[11px] text-slate-400">
                  No spoken segments recorded in this session.
                </p>
              ) : (
                detailSections.map((sec, idx) => {
                  const secMs = Date.parse(sec.timestamp);
                  const prevMs =
                    idx > 0 ? Date.parse(detailSections[idx - 1].timestamp) : -Infinity;
                  const markerMs =
                    Number.isFinite(secMs) && markers.length > 0
                      ? markers.find((m) => m > prevMs && m <= secMs)
                      : undefined;
                  const isThem = sec.speaker === "system";
                  return (
                    <div key={sec.id}>
                      {markerMs !== undefined && (
                        <div className="my-1.5 flex items-center gap-2 text-[9.5px] font-medium text-emerald-300/80">
                          <span className="h-px flex-1 bg-emerald-400/25" />
                          <span>Resumed · {formatClockMs(markerMs)}</span>
                          <span className="h-px flex-1 bg-emerald-400/25" />
                        </div>
                      )}
                      <div className="rounded-lg border border-transparent px-2 py-1.5 hover:border-white/10 hover:bg-white/[0.03]">
                        <div className="flex items-center gap-1.5 select-none">
                          <span
                            className={`inline-flex max-w-[116px] shrink-0 items-center truncate rounded px-1.5 py-[1px] text-[9.5px] font-semibold ${
                              isThem
                                ? remoteBadgeClasses(sec.speakerColor)
                                : "bg-sky-500/20 text-sky-300"
                            }`}
                          >
                            {sec.speakerLabel}
                          </span>
                          {formatShortTime(sec.timestamp) && (
                            <span className="font-mono text-[9.5px] text-slate-500 tabular-nums">
                              {formatShortTime(sec.timestamp)}
                            </span>
                          )}
                        </div>
                        <p className="mt-1 text-[12px] leading-[1.55] text-slate-200">
                          {sec.text}
                        </p>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </>
        )}
      </div>
    );
  }

  // List View
  return (
    <div
      data-testid="transcript-history-list"
      className="mt-1.5 flex min-h-0 flex-1 flex-col"
    >
      {/* Search & Back to Live bar */}
      <div className="flex shrink-0 items-center gap-1.5">
        <div className="relative min-w-0 flex-1">
          <Search className="pointer-events-none absolute top-1/2 left-2 h-3 w-3 -translate-y-1/2 text-slate-500" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search past meetings, videos, or text…"
            aria-label="Search saved transcripts"
            className="w-full rounded-md border border-white/10 bg-slate-900/70 py-1 pr-6 pl-6.5 text-[11px] text-slate-100 placeholder:text-slate-500 outline-none focus:border-emerald-400/40"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              aria-label="Clear search"
              className="absolute top-1/2 right-1.5 -translate-y-1/2 text-slate-500 hover:text-slate-200"
            >
              <X className="h-3 w-3" />
            </button>
          )}
        </div>
        <button
          type="button"
          onMouseDown={(e) => e.preventDefault()}
          onClick={onCloseHistory}
          className="shrink-0 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] font-medium text-slate-300 transition hover:bg-white/10 hover:text-white"
        >
          Live
        </button>
      </div>

      {errorMsg && (
        <div className="mt-1.5 rounded-md border border-rose-400/35 bg-rose-500/15 px-2 py-1 text-[10.5px] text-rose-200">
          {errorMsg}
        </div>
      )}

      <div className="hud-scroll mt-2 min-h-0 flex-1 space-y-2.5 overflow-y-auto pr-1">
        {loadingList ? (
          <div className="flex items-center justify-center py-6 text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin" />
          </div>
        ) : groupedSessions.length === 0 ? (
          <div className="rounded-lg border border-white/10 bg-white/[0.02] px-3 py-5 text-center">
            <Clock className="mx-auto h-4 w-4 text-slate-500" />
            <p className="mt-1.5 text-[11.5px] font-medium text-slate-300">
              {debouncedQuery
                ? "No matching transcripts"
                : "No saved transcripts yet"}
            </p>
            <p className="mt-0.5 text-[10.5px] text-slate-500">
              {debouncedQuery
                ? "Try a different title, speaker, or phrase."
                : "Bugle automatically saves sessions inside app data as you record."}
            </p>
          </div>
        ) : (
          groupedSessions.map((group) => (
            <div key={group.label} className="space-y-1">
              <div className="px-1 text-[9.5px] font-semibold tracking-wide text-slate-500 uppercase">
                {group.label}
              </div>
              {group.items.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => void loadDetail(item.id)}
                  className="group w-full rounded-lg border border-white/[0.07] bg-white/[0.025] px-2.5 py-2 text-left transition hover:border-emerald-400/35 hover:bg-white/[0.06]"
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <div className="flex min-w-0 items-center gap-1.5">
                      <SourceKindBadge kind={item.sourceKind} />
                      <span className="min-w-0 truncate text-[11.5px] font-medium text-slate-100 group-hover:text-white">
                        {item.title}
                      </span>
                    </div>
                    <div className="flex shrink-0 items-center gap-1">
                      {item.isActive && (
                        <span className="rounded-full border border-emerald-400/40 bg-emerald-500/15 px-1.5 py-[1px] text-[9px] font-semibold text-emerald-200">
                          Live
                        </span>
                      )}
                      {item.resumedCount > 0 && (
                        <span className="rounded bg-emerald-500/10 px-1 py-[1px] text-[9px] text-emerald-300/90">
                          ×{item.resumedCount + 1}
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="mt-1 flex items-center gap-1.5 text-[10px] text-slate-400">
                    <span className="tabular-nums">
                      {group.label === "Earlier"
                        ? formatDateTimeMs(item.endedAtMs)
                        : formatClockMs(item.endedAtMs)}
                    </span>
                    <span>·</span>
                    <span>{formatDuration(item.durationSecs)}</span>
                    <span>·</span>
                    <span>{item.wordCount}w</span>
                    {item.speakers.length > 0 && (
                      <>
                        <span>·</span>
                        <span className="truncate">
                          {item.speakers.slice(0, 3).join(", ")}
                        </span>
                      </>
                    )}
                  </div>
                  {item.previewText && (
                    <p className="mt-1 line-clamp-1 text-[10.5px] text-slate-400/90">
                      {item.previewText}
                    </p>
                  )}
                </button>
              ))}
            </div>
          ))
        )}
      </div>
    </div>
  );
}
