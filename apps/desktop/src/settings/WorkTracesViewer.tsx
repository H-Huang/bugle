import { useCallback, useEffect, useRef, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  EyeOff,
  FolderGit2,
  GitBranch,
  Loader2,
  RotateCcw,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import { api } from "../lib/ipc";
import { formatDateTime, formatFullDateTime } from "../lib/hooks";
import type {
  WorkEpisodeDetail,
  WorkEpisodeRow,
  WorkEpisodeShareState,
} from "../types";
import { SettingCard } from "./controls";

interface WorkTracesViewerProps {
  refreshSignal: number;
  onShareStateChanged?: () => void;
}

const SHARE_FILTERS: Array<{ id: "all" | WorkEpisodeShareState; label: string }> =
  [
    { id: "all", label: "All" },
    { id: "local", label: "Local" },
    { id: "approved", label: "Approved" },
    { id: "excluded", label: "Excluded" },
  ];

function formatTime(tsMs: number): string {
  return formatDateTime(tsMs);
}

function formatStepTime(tsMs: number): string {
  if (!Number.isFinite(tsMs) || tsMs <= 0) return "";
  try {
    return new Date(tsMs).toLocaleTimeString(undefined, {
      hour: "numeric",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return String(tsMs);
  }
}

function formatDuration(startedAtMs: number, endedAtMs: number): string {
  const secs = Math.max(0, Math.round((endedAtMs - startedAtMs) / 1000));
  if (secs < 60) return `${secs}s`;
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  if (mins < 60) return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`;
  const hrs = Math.floor(mins / 60);
  const remMins = mins % 60;
  return remMins > 0 ? `${hrs}h ${remMins}m` : `${hrs}h`;
}

function shareStateClass(state: string): string {
  switch (state) {
    case "approved":
      return "border-emerald-400/40 bg-emerald-500/15 text-emerald-200";
    case "excluded":
      return "border-white/10 bg-white/[0.04] text-slate-400";
    default:
      return "border-sky-400/30 bg-sky-500/10 text-sky-200";
  }
}

function eventKindClass(kind: string): string {
  switch (kind) {
    case "dictation":
      return "border-emerald-400/35 bg-emerald-500/15 text-emerald-200";
    case "ask":
    case "anchor_qa":
      return "border-sky-400/35 bg-sky-500/15 text-sky-200";
    case "call":
      return "border-purple-400/35 bg-purple-500/15 text-purple-200";
    case "friction":
      return "border-amber-400/40 bg-amber-500/15 text-amber-200";
    case "flag":
      return "border-fuchsia-400/40 bg-fuchsia-500/15 text-fuchsia-200";
    case "app_switch":
      return "border-white/15 bg-white/[0.06] text-slate-300";
    default:
      return "border-white/15 bg-white/[0.05] text-slate-300";
  }
}

export function WorkTracesViewer({
  refreshSignal,
  onShareStateChanged,
}: WorkTracesViewerProps) {
  const [shareFilter, setShareFilter] = useState<"all" | WorkEpisodeShareState>(
    "all"
  );
  const [searchText, setSearchText] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useState("");
  const [episodes, setEpisodes] = useState<WorkEpisodeRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [detailsById, setDetailsById] = useState<
    Record<string, WorkEpisodeDetail | null>
  >({});
  const [loadingDetailId, setLoadingDetailId] = useState<string | null>(null);
  const [updatingId, setUpdatingId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const reqIdRef = useRef(0);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    const t = window.setTimeout(() => {
      setDebouncedSearch(searchText.trim());
    }, 180);
    return () => window.clearTimeout(t);
  }, [searchText]);

  const loadEpisodes = useCallback(
    async (filter: "all" | WorkEpisodeShareState, query: string) => {
      const reqId = ++reqIdRef.current;
      if (typeof api.listMyDataWorkEpisodes !== "function") {
        setLoading(false);
        return;
      }
      setLoading(true);
      setError(null);
      try {
        const rows = await api.listMyDataWorkEpisodes({
          shareState: filter === "all" ? null : filter,
          query: query || null,
          limit: 40,
        });
        if (reqId !== reqIdRef.current) return;
        setEpisodes(rows);
      } catch (err) {
        if (reqId !== reqIdRef.current) return;
        setError(
          err instanceof Error
            ? err.message
            : String(err ?? "Failed to load work episodes")
        );
      } finally {
        if (reqId === reqIdRef.current) {
          setLoading(false);
        }
      }
    },
    []
  );

  const fetchEpisodeDetail = useCallback(async (episodeId: string) => {
    if (typeof api.getMyDataWorkEpisode !== "function") return;
    setLoadingDetailId(episodeId);
    setError(null);
    try {
      const detail = await api.getMyDataWorkEpisode(episodeId);
      setDetailsById((prev) => ({ ...prev, [episodeId]: detail }));
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : String(err ?? "Failed to load work episode detail")
      );
    } finally {
      setLoadingDetailId((prev) => (prev === episodeId ? null : prev));
    }
  }, []);

  useEffect(() => {
    void loadEpisodes(shareFilter, debouncedSearch);
  }, [loadEpisodes, shareFilter, debouncedSearch, refreshSignal]);

  const handleToggleEpisode = useCallback(
    (episodeId: string) => {
      const next = expandedId === episodeId ? null : episodeId;
      setExpandedId(next);
      if (next && !(next in detailsById)) {
        void fetchEpisodeDetail(next);
      }
    },
    [detailsById, expandedId, fetchEpisodeDetail]
  );

  const handleSetShareState = useCallback(
    async (episodeId: string, nextState: WorkEpisodeShareState) => {
      if (typeof api.setWorkEpisodeShareState !== "function") return;
      setUpdatingId(episodeId);
      setError(null);
      try {
        await api.setWorkEpisodeShareState(episodeId, nextState);
        await loadEpisodes(shareFilter, debouncedSearch);
        if (episodeId in detailsById) {
          await fetchEpisodeDetail(episodeId);
        }
        onShareStateChanged?.();
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : String(err ?? "Failed to update episode share state")
        );
      } finally {
        setUpdatingId(null);
      }
    },
    [
      debouncedSearch,
      detailsById,
      fetchEpisodeDetail,
      loadEpisodes,
      onShareStateChanged,
      shareFilter,
    ]
  );

  const handleCopyEpisodeJson = useCallback(
    async (episode: WorkEpisodeRow) => {
      let detail = detailsById[episode.id];
      if (!detail && typeof api.getMyDataWorkEpisode === "function") {
        try {
          detail = await api.getMyDataWorkEpisode(episode.id);
          setDetailsById((prev) => ({ ...prev, [episode.id]: detail ?? null }));
        } catch {
          // Fall back to copying episode summary row below.
        }
      }
      const payload = detail ?? {
        schemaVersion: 1,
        episode,
        events: [],
      };
      try {
        await api.copyToClipboard(JSON.stringify(payload, null, 2));
        setCopiedId(episode.id);
        if (copyTimerRef.current !== null) {
          window.clearTimeout(copyTimerRef.current);
        }
        copyTimerRef.current = window.setTimeout(() => {
          copyTimerRef.current = null;
          setCopiedId((prev) => (prev === episode.id ? null : prev));
        }, 1600);
      } catch {
        // Clipboard may be unavailable in headless tests.
      }
    },
    [detailsById]
  );

  if (typeof api.listMyDataWorkEpisodes !== "function") {
    return null;
  }

  return (
    <div data-testid="work-traces-viewer">
      <SettingCard
        title="Work Traces (Episodes)"
        description="Ordered multi-app work episodes in memory.db — inspect step-by-step traces and mark episodes Approved or Excluded for future workflow mining and opt-in training."
        icon={<GitBranch className="h-3.5 w-3.5 text-emerald-300" />}
        right={
          <span className="font-mono text-[9.5px] text-slate-400">
            {episodes.length} {episodes.length === 1 ? "episode" : "episodes"}
          </span>
        }
      >
        <div className="space-y-2.5 py-2.5">
          {/* Search + share_state filters */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative min-w-[160px] flex-1">
              <Search className="pointer-events-none absolute left-2 top-1/2 h-3 w-3 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
                placeholder="Search episodes by project, app, or title…"
                aria-label="Filter work episodes"
                className="w-full rounded-lg border border-white/10 bg-slate-950/80 py-1 pl-7 pr-6 text-[10.5px] text-slate-100 placeholder:text-slate-500 focus:border-emerald-400/50 focus:outline-none"
              />
              {searchText && (
                <button
                  type="button"
                  onClick={() => setSearchText("")}
                  aria-label="Clear work episode filter"
                  className="absolute right-1.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-200"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-1">
              {SHARE_FILTERS.map((sf) => (
                <button
                  key={sf.id}
                  type="button"
                  onClick={() => setShareFilter(sf.id)}
                  className={`rounded-md border px-1.5 py-0.5 text-[9.5px] transition ${
                    shareFilter === sf.id
                      ? "border-emerald-400/45 bg-emerald-500/20 font-medium text-emerald-100"
                      : "border-white/10 bg-white/[0.03] text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {sf.label}
                </button>
              ))}
            </div>
          </div>

          {error && (
            <div className="rounded-lg border border-rose-400/30 bg-rose-500/10 px-2.5 py-1.5 text-[10px] text-rose-200">
              {error}
            </div>
          )}

          {/* Episode list */}
          <div className="max-h-[380px] space-y-1.5 overflow-y-auto pr-0.5">
            {loading ? (
              <div className="flex items-center gap-2 py-4 text-[10.5px] text-slate-400">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Loading work episodes…
              </div>
            ) : episodes.length === 0 ? (
              <div className="rounded-lg border border-dashed border-white/10 bg-slate-950/40 px-3 py-4 text-center text-[10.5px] text-slate-400">
                No work episodes recorded yet. Switch apps, dictate, or ask the
                HUD to start capturing structured work traces.
              </div>
            ) : (
              episodes.map((ep) => {
                const expanded = expandedId === ep.id;
                const detail = detailsById[ep.id];
                const isLoadingDetail = loadingDetailId === ep.id;
                const isUpdating = updatingId === ep.id;

                return (
                  <div
                    key={ep.id}
                    data-testid="work-episode-item"
                    className="rounded-lg border border-white/[0.06] bg-slate-950/55"
                  >
                    <button
                      type="button"
                      onClick={() => handleToggleEpisode(ep.id)}
                      className="w-full px-2.5 py-2 text-left transition hover:bg-white/[0.03]"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-1.5">
                        <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                          {expanded ? (
                            <ChevronDown className="h-3 w-3 shrink-0 text-slate-400" />
                          ) : (
                            <ChevronRight className="h-3 w-3 shrink-0 text-slate-400" />
                          )}
                          <span className="truncate text-[10.5px] font-medium text-slate-100">
                            {ep.title || ep.primaryApp}
                          </span>
                          <span
                            className={`rounded-full border px-1.5 py-0.5 text-[8.5px] uppercase tracking-wide ${shareStateClass(
                              ep.shareState
                            )}`}
                          >
                            {ep.shareState}
                          </span>
                          {ep.workspaceProject && (
                            <span className="inline-flex items-center gap-1 rounded border border-indigo-400/30 bg-indigo-500/10 px-1.5 py-0.5 font-mono text-[8.5px] text-indigo-200">
                              <FolderGit2 className="h-2.5 w-2.5" />
                              {ep.workspaceProject}
                            </span>
                          )}
                        </div>
                        <span
                          title={`${formatFullDateTime(ep.startedAtMs)} → ${formatFullDateTime(ep.endedAtMs)}`}
                          className="shrink-0 font-mono text-[9px] text-slate-500 tabular-nums"
                        >
                          {formatTime(ep.endedAtMs)} ·{" "}
                          {formatDuration(ep.startedAtMs, ep.endedAtMs)}
                        </span>
                      </div>

                      <div className="mt-1 flex flex-wrap items-center gap-1.5 pl-4">
                        <span className="font-mono text-[9px] text-slate-300">
                          {ep.apps.length > 0
                            ? ep.apps.join(" → ")
                            : ep.primaryApp}
                        </span>
                        <span className="rounded border border-white/[0.07] bg-white/[0.03] px-1.5 py-0.5 font-mono text-[8.5px] text-slate-400">
                          {ep.eventCount} steps
                        </span>
                        {ep.dictationCount > 0 && (
                          <span className="rounded border border-emerald-400/25 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[8.5px] text-emerald-200">
                            {ep.dictationCount} dict
                          </span>
                        )}
                        {ep.askCount > 0 && (
                          <span className="rounded border border-sky-400/25 bg-sky-500/10 px-1.5 py-0.5 font-mono text-[8.5px] text-sky-200">
                            {ep.askCount} ask
                          </span>
                        )}
                        {ep.frictionCount > 0 && (
                          <span className="rounded border border-amber-400/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[8.5px] text-amber-200">
                            {ep.frictionCount} friction
                          </span>
                        )}
                        {ep.flagCount > 0 && (
                          <span className="rounded border border-fuchsia-400/30 bg-fuchsia-500/10 px-1.5 py-0.5 font-mono text-[8.5px] text-fuchsia-200">
                            {ep.flagCount} flag
                          </span>
                        )}
                      </div>
                    </button>

                    {expanded && (
                      <div
                        data-testid="work-episode-detail"
                        className="space-y-2 border-t border-white/[0.06] bg-black/25 px-3 py-2"
                      >
                        {/* Triage & Export toolbar */}
                        <div className="flex flex-wrap items-center justify-between gap-1.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <button
                              type="button"
                              disabled={
                                isUpdating || ep.shareState === "approved"
                              }
                              onClick={() =>
                                void handleSetShareState(ep.id, "approved")
                              }
                              className="inline-flex items-center gap-1 rounded border border-emerald-400/35 bg-emerald-500/15 px-2 py-0.5 text-[9.5px] text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-40"
                            >
                              <Sparkles className="h-2.5 w-2.5" />
                              Approve
                            </button>
                            <button
                              type="button"
                              disabled={
                                isUpdating || ep.shareState === "excluded"
                              }
                              onClick={() =>
                                void handleSetShareState(ep.id, "excluded")
                              }
                              className="inline-flex items-center gap-1 rounded border border-white/15 bg-white/[0.05] px-2 py-0.5 text-[9.5px] text-slate-300 transition hover:bg-white/10 disabled:opacity-40"
                            >
                              <EyeOff className="h-2.5 w-2.5" />
                              Exclude
                            </button>
                            {ep.shareState !== "local" && (
                              <button
                                type="button"
                                disabled={isUpdating}
                                onClick={() =>
                                  void handleSetShareState(ep.id, "local")
                                }
                                className="inline-flex items-center gap-1 rounded border border-sky-400/30 bg-sky-500/10 px-2 py-0.5 text-[9.5px] text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-40"
                              >
                                <RotateCcw className="h-2.5 w-2.5" />
                                Keep Local
                              </button>
                            )}
                          </div>

                          <button
                            type="button"
                            onClick={() => void handleCopyEpisodeJson(ep)}
                            className="inline-flex items-center gap-1 rounded border border-white/10 bg-white/[0.04] px-2 py-0.5 text-[9.5px] text-slate-300 transition hover:bg-white/10"
                          >
                            {copiedId === ep.id ? (
                              <>
                                <Check className="h-2.5 w-2.5 text-emerald-300" />
                                Copied JSON
                              </>
                            ) : (
                              <>
                                <Copy className="h-2.5 w-2.5" />
                                Copy Episode JSON
                              </>
                            )}
                          </button>
                        </div>

                        <div className="font-mono text-[9px] text-slate-400 tabular-nums select-text">
                          {formatFullDateTime(ep.startedAtMs)} →{" "}
                          {formatFullDateTime(ep.endedAtMs)}
                        </div>
                        {/* Ordered step-by-step trace */}
                        {isLoadingDetail ? (
                          <div className="flex items-center gap-1.5 py-2 text-[10px] text-slate-400">
                            <Loader2 className="h-3 w-3 animate-spin" />
                            Loading trace steps…
                          </div>
                        ) : !detail || detail.events.length === 0 ? (
                          <div className="py-2 text-[10px] text-slate-400">
                            No trace steps recorded in this episode.
                          </div>
                        ) : (
                          <ol className="max-h-[240px] space-y-1 overflow-y-auto pr-0.5">
                            {detail.events.map((ev) => (
                              <li
                                key={ev.id}
                                data-testid="work-event-step"
                                className="rounded border border-white/[0.05] bg-slate-950/75 px-2 py-1.5"
                              >
                                <div className="flex flex-wrap items-center justify-between gap-1.5">
                                  <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                                    <span className="font-mono text-[8.5px] text-slate-500">
                                      #{ev.seq}
                                    </span>
                                    <span
                                      className={`rounded-full border px-1.5 py-0.5 font-mono text-[8.5px] ${eventKindClass(
                                        ev.kind
                                      )}`}
                                    >
                                      {ev.kind}
                                    </span>
                                    <span className="truncate text-[10px] font-medium text-slate-200">
                                      {ev.appName}
                                    </span>
                                    {ev.contextLabel && (
                                      <span className="truncate text-[9px] text-slate-400">
                                        · {ev.contextLabel}
                                      </span>
                                    )}
                                    {ev.urlDomain && (
                                      <span className="rounded border border-white/[0.07] bg-white/[0.03] px-1 py-0.5 font-mono text-[8.5px] text-slate-400">
                                        {ev.urlDomain}
                                      </span>
                                    )}
                                    {ev.triggerAction && (
                                      <span className="rounded border border-white/[0.07] bg-white/[0.03] px-1 py-0.5 font-mono text-[8.5px] text-slate-400">
                                        {ev.triggerAction}
                                      </span>
                                    )}
                                  </div>
                                  <span
                                    title={formatFullDateTime(ev.tsMs)}
                                    className="shrink-0 font-mono text-[8.5px] text-slate-500 tabular-nums"
                                  >
                                    {formatStepTime(ev.tsMs)}
                                  </span>
                                </div>
                                {ev.summary && (
                                  <p className="mt-1 select-text pl-4 text-[10px] leading-relaxed text-slate-300 break-words">
                                    {ev.summary}
                                  </p>
                                )}
                              </li>
                            ))}
                          </ol>
                        )}
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>
      </SettingCard>
    </div>
  );
}
