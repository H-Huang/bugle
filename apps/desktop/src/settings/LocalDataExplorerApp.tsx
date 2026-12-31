import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import {
  Activity,
  Brain,
  Check,
  Copy,
  Database,
  FolderGit2,
  FolderOpen,
  HardDrive,
  Loader2,
  MessageSquare,
  Mic,
  Monitor,
  Phone,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  Volume2,
} from "lucide-react";
import { api } from "../lib/ipc";
import { formatDateTime, formatFullDateTime } from "../lib/hooks";
import type { MyDataOverview, MyDataTimelineItem } from "../types";
import { MemoryDbInspector } from "./MemoryDbInspector";
import VoiceDatasetInspectorApp from "./VoiceDatasetInspectorApp";
import { WorkTracesViewer } from "./WorkTracesViewer";
import {
  normalizeExplorerSection,
  storeIdToExplorerSection,
  type DataExplorerSection,
} from "./dataExplorerSections";

export { storeIdToExplorerSection, type DataExplorerSection };

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value >= 10 || unit === 0 ? value.toFixed(0) : value.toFixed(1)} ${units[unit]}`;
}

function timelineKindMeta(kind: string): {
  label: string;
  badgeClass: string;
} {
  switch (kind) {
    case "voice":
      return {
        label: "Voice",
        badgeClass: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
      };
    case "ask":
      return {
        label: "Ask HUD",
        badgeClass: "bg-sky-500/15 text-sky-300 border-sky-500/30",
      };
    case "call":
    case "transcript":
      return {
        label: "Transcript",
        badgeClass: "bg-violet-500/15 text-violet-300 border-violet-500/30",
      };
    case "snapshot":
      return {
        label: "Screen",
        badgeClass: "bg-amber-500/15 text-amber-200 border-amber-500/30",
      };
    default:
      return {
        label: kind || "Event",
        badgeClass: "bg-zinc-800 text-zinc-300 border-zinc-700",
      };
  }
}

function initialSectionFromLocation(): DataExplorerSection {
  const params = new URLSearchParams(window.location.search);
  if (params.get("view") === "voice-inspector") {
    return "voice";
  }
  return normalizeExplorerSection(params.get("section"));
}

export interface LocalDataExplorerAppProps {
  initialSection?: DataExplorerSection;
}

export default function LocalDataExplorerApp({
  initialSection,
}: LocalDataExplorerAppProps = {}) {
  const [section, setSection] = useState<DataExplorerSection>(
    () => initialSection ?? initialSectionFromLocation()
  );
  const [overview, setOverview] = useState<MyDataOverview | null>(null);
  const [overviewLoading, setOverviewLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [banner, setBanner] = useState<string | null>(null);
  const [confirmClearId, setConfirmClearId] = useState<string | null>(null);
  const [clearingId, setClearingId] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);

  // Activity & Timeline two-pane state
  const [timelineFilter, setTimelineFilter] = useState("all");
  const [timelineQuery, setTimelineQuery] = useState("");
  const [timelineItems, setTimelineItems] = useState<MyDataTimelineItem[]>([]);
  const [timelineLoading, setTimelineLoading] = useState(false);
  const [selectedTimelineId, setSelectedTimelineId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const loadOverview = useCallback(async () => {
    setOverviewLoading(true);
    setError(null);
    try {
      const next = await api.getMyDataOverview();
      setOverview(next);
    } catch (err) {
      setError(String(err));
    } finally {
      setOverviewLoading(false);
    }
  }, []);

  const loadTimeline = useCallback(async (filter: string, query: string) => {
    setTimelineLoading(true);
    try {
      const items = await api.queryMyDataTimeline({
        filter,
        query: query.trim() || undefined,
        limit: 150,
      });
      setTimelineItems(items);
    } catch (err) {
      setError(String(err));
    } finally {
      setTimelineLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadOverview();
  }, [loadOverview]);

  useEffect(() => {
    if (section === "timeline") {
      void loadTimeline(timelineFilter, timelineQuery);
    }
  }, [section, timelineFilter, timelineQuery, loadTimeline]);

  // Listen for live section navigation when Settings clicks another store while this window is open.
  useEffect(() => {
    if (typeof api.onDataExplorerSection !== "function") return;
    let active = true;
    let unlisten: (() => void) | undefined;
    void api
      .onDataExplorerSection((nextSec) => {
        if (active) {
          setSection(normalizeExplorerSection(nextSec));
        }
      })
      .then((fn) => {
        if (!active) {
          fn();
        } else {
          unlisten = fn;
        }
      })
      .catch(() => {
        // Ignore in headless/non-Tauri test environments
      });
    return () => {
      active = false;
      unlisten?.();
    };
  }, []);

  const handleRevealInFinder = useCallback(async (path: string) => {
    if (!path || typeof api.openMyDataPath !== "function") return;
    try {
      await api.openMyDataPath(path);
    } catch (err) {
      setError(String(err));
    }
  }, []);

  const handleClearStore = useCallback(
    async (storeId: string, label: string) => {
      if (confirmClearId !== storeId) {
        setConfirmClearId(storeId);
        return;
      }
      setConfirmClearId(null);
      setClearingId(storeId);
      setError(null);
      setBanner(null);
      try {
        const updated = await api.clearMyDataStore(storeId);
        setOverview(updated);
        setRefreshTick((n) => n + 1);
        setBanner(`Cleared ${label}.`);
      } catch (err) {
        setError(String(err));
      } finally {
        setClearingId(null);
      }
    },
    [confirmClearId]
  );

  const selectedTimelineItem = useMemo(() => {
    if (timelineItems.length === 0) return null;
    return (
      timelineItems.find((i) => i.id === selectedTimelineId) ?? timelineItems[0]
    );
  }, [timelineItems, selectedTimelineId]);

  const handleCopyTimelineText = useCallback(async (item: MyDataTimelineItem) => {
    try {
      await navigator.clipboard.writeText(item.text);
      setCopiedId(item.id);
      window.setTimeout(() => setCopiedId((prev) => (prev === item.id ? null : prev)), 1500);
    } catch {
      // Ignore clipboard failures in restricted environments
    }
  }, []);

  const navItems: Array<{
    id: DataExplorerSection;
    label: string;
    subtitle: string;
    icon: ReactNode;
    badge?: string;
  }> = [
    {
      id: "overview",
      label: "Overview & Stores",
      subtitle: overview ? formatBytes(overview.totalBytes) : "On-device footprint",
      icon: <HardDrive className="w-4 h-4" />,
    },
    {
      id: "voice",
      label: "Voice Training Samples",
      subtitle: "Audio, diffs & labels",
      icon: <Volume2 className="w-4 h-4" />,
      badge:
        overview?.personalization.clipCount != null
          ? String(overview.personalization.clipCount)
          : undefined,
    },
    {
      id: "timeline",
      label: "Activity & Timeline",
      subtitle: "Voice, Ask & Screen",
      icon: <Activity className="w-4 h-4" />,
    },
    {
      id: "database",
      label: "Memory Database",
      subtitle: "SQLite tables & signals",
      icon: <Database className="w-4 h-4" />,
    },
    {
      id: "episodes",
      label: "Work Episodes",
      subtitle: "Local workflow traces",
      icon: <FolderGit2 className="w-4 h-4" />,
    },
  ];

  return (
    <div className="h-screen w-screen flex bg-zinc-950 text-zinc-100 select-none overflow-hidden font-sans">
      {/* Left Navigation Rail */}
      <aside className="w-[232px] shrink-0 border-r border-zinc-800/90 bg-zinc-900/50 flex flex-col">
        <div className="px-4 py-3.5 border-b border-zinc-800/80">
          <div className="flex items-center gap-2.5">
            <div className="h-8 w-8 rounded-lg bg-sky-500/15 border border-sky-500/30 flex items-center justify-center text-sky-300 shrink-0">
              <HardDrive className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <h1 className="text-xs font-semibold text-zinc-100 truncate">
                Local Personal Data
              </h1>
              <p className="text-[10px] text-zinc-400 truncate">
                100% on-device · Private
              </p>
            </div>
          </div>
        </div>

        <nav className="flex-1 p-2.5 space-y-1 overflow-y-auto" aria-label="Local personal data sections">
          {navItems.map((item) => {
            const active = section === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setSection(item.id)}
                aria-current={active ? "page" : undefined}
                className={`w-full text-left px-3 py-2 rounded-lg border transition-colors flex items-center gap-2.5 ${
                  active
                    ? "bg-sky-500/15 text-sky-100 border-sky-500/35"
                    : "bg-transparent text-zinc-300 border-transparent hover:bg-zinc-800/60 hover:text-zinc-100"
                }`}
              >
                <span className={active ? "text-sky-300" : "text-zinc-400"}>
                  {item.icon}
                </span>
                <div className="min-w-0 flex-1">
                  <div className="text-xs font-medium truncate">{item.label}</div>
                  <div className="text-[10px] text-zinc-500 truncate">
                    {item.subtitle}
                  </div>
                </div>
                {item.badge && (
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-300 tabular-nums">
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Subtle Secondary Escape Hatch to Raw Disk Folder */}
        <div className="p-3 border-t border-zinc-800/80 space-y-2">
          <div className="flex items-center justify-between text-[11px] text-zinc-400">
            <span>On-Device Footprint</span>
            <span className="font-mono text-zinc-200">
              {overview ? formatBytes(overview.totalBytes) : "…"}
            </span>
          </div>
          {overview?.dataRootDir && (
            <button
              type="button"
              onClick={() => void handleRevealInFinder(overview.dataRootDir)}
              className="w-full inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg text-[11px] text-zinc-400 bg-zinc-900/80 border border-zinc-800 hover:text-zinc-200 hover:border-zinc-700 transition-colors"
              title={`Reveal raw directory in OS file manager (${overview.dataRootDir})`}
            >
              <FolderOpen className="w-3.5 h-3.5" />
              Reveal Raw Folder
            </button>
          )}
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 flex flex-col overflow-hidden">
        {section === "voice" ? (
          <VoiceDatasetInspectorApp embedded />
        ) : section === "overview" ? (
          <main className="flex-1 overflow-y-auto p-6">
            <div className="max-w-4xl mx-auto space-y-5">
              <div className="flex items-center justify-between gap-4">
                <div>
                  <h2 className="text-base font-semibold text-zinc-100">
                    Overview &amp; Local Data Stores
                  </h2>
                  <p className="text-xs text-zinc-400 mt-0.5">
                    Inspect, browse, or clear any local Bugle store directly inside this window.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    void loadOverview();
                    setRefreshTick((n) => n + 1);
                  }}
                  disabled={overviewLoading}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-zinc-900 border border-zinc-800 text-zinc-200 hover:bg-zinc-800 disabled:opacity-50"
                >
                  <RefreshCw
                    className={`w-3.5 h-3.5 ${overviewLoading ? "animate-spin" : ""}`}
                  />
                  Refresh
                </button>
              </div>

              {error && (
                <div className="px-3 py-2 rounded-lg bg-red-500/15 border border-red-500/30 text-xs text-red-200">
                  {error}
                </div>
              )}
              {banner && (
                <div className="px-3 py-2 rounded-lg bg-emerald-500/10 border border-emerald-500/30 text-xs text-emerald-200 flex items-center justify-between">
                  <span>{banner}</span>
                  <button
                    type="button"
                    onClick={() => setBanner(null)}
                    className="text-emerald-300 hover:text-white"
                  >
                    Dismiss
                  </button>
                </div>
              )}

              {/* Quick Summary KPI Row */}
              {overview && (
                <div className="grid grid-cols-4 gap-3">
                  <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-3.5">
                    <div className="text-[11px] text-zinc-400">Total On-Device</div>
                    <div className="text-lg font-semibold font-mono text-zinc-100 mt-1">
                      {formatBytes(overview.totalBytes)}
                    </div>
                  </div>
                  <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-3.5">
                    <div className="text-[11px] text-zinc-400">Voice Clips</div>
                    <div className="text-lg font-semibold font-mono text-amber-200 mt-1">
                      {overview.personalization.clipCount}
                      <span className="text-xs font-normal text-zinc-400 ml-1.5">
                        ({overview.personalization.goldCount} gold)
                      </span>
                    </div>
                  </div>
                  <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-3.5">
                    <div className="text-[11px] text-zinc-400">Speech Audio</div>
                    <div className="text-lg font-semibold font-mono text-zinc-100 mt-1">
                      {(overview.personalization.totalDurationSecs / 60).toFixed(1)}m
                    </div>
                  </div>
                  <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-3.5">
                    <div className="text-[11px] text-zinc-400">Learned Terms</div>
                    <div className="text-lg font-semibold font-mono text-sky-300 mt-1">
                      {overview.personalization.learnedVocabCount}
                    </div>
                  </div>
                </div>
              )}

              {/* Local Data Stores List */}
              <section className="rounded-xl border border-zinc-800 bg-zinc-900/40 divide-y divide-zinc-800/80">
                {overviewLoading && !overview ? (
                  <div className="p-8 flex items-center justify-center gap-2 text-xs text-zinc-400">
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Loading local data stores…
                  </div>
                ) : (
                  (overview?.stores ?? []).map((store) => {
                    const targetSec = storeIdToExplorerSection(store.id);
                    const isConfirming = confirmClearId === store.id;
                    const isClearing = clearingId === store.id;
                    return (
                      <div
                        key={store.id}
                        className="p-4 flex items-center justify-between gap-4 hover:bg-zinc-900/60 transition-colors"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-sm font-medium text-zinc-100">
                              {store.label}
                            </span>
                            {store.usedForLocalTraining && (
                              <span className="text-[10px] px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                                Local Training
                              </span>
                            )}
                            <span className="text-[10px] px-2 py-0.5 rounded-full bg-zinc-800 text-zinc-400 border border-zinc-700/80">
                              {store.retentionNote}
                            </span>
                          </div>
                          <p className="text-xs text-zinc-400 mt-1 leading-relaxed">
                            {store.description}
                          </p>
                          <div className="flex flex-wrap items-center gap-2 text-[11px] text-zinc-500 mt-1.5 font-mono">
                            <span className="text-zinc-300">
                              {formatBytes(store.sizeBytes)}
                            </span>
                            <span>·</span>
                            <span>
                              {store.itemCount.toLocaleString()}{" "}
                              {store.itemCount === 1 ? "item" : "items"}
                            </span>
                            {store.lastUpdatedAt && (
                              <>
                                <span>·</span>
                                <span
                                  data-testid={`explorer-store-updated-${store.id}`}
                                  title={formatFullDateTime(store.lastUpdatedAt)}
                                  className="text-zinc-400"
                                >
                                  Updated {formatDateTime(store.lastUpdatedAt)}
                                </span>
                              </>
                            )}
                          </div>
                        </div>

                        <div className="flex items-center gap-2 shrink-0">
                          <button
                            type="button"
                            onClick={() => setSection(targetSec)}
                            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-sky-500/15 text-sky-200 border border-sky-500/35 hover:bg-sky-500/25 transition-colors"
                          >
                            <Search className="w-3.5 h-3.5" />
                            Inspect
                          </button>
                          <button
                            type="button"
                            onClick={() => void handleRevealInFinder(store.path)}
                            title={`Reveal raw folder: ${store.path}`}
                            aria-label={`Reveal ${store.label} folder`}
                            className="p-1.5 rounded-lg bg-zinc-900 border border-zinc-800 text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800 transition-colors"
                          >
                            <FolderOpen className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            disabled={clearingId !== null}
                            onClick={() => void handleClearStore(store.id, store.label)}
                            className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs border transition-colors disabled:opacity-50 ${
                              isConfirming
                                ? "bg-red-600 text-white border-red-500 font-medium"
                                : "bg-zinc-900 text-zinc-300 border-zinc-800 hover:border-red-500/40 hover:text-red-200"
                            }`}
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                            {isClearing
                              ? "Clearing…"
                              : isConfirming
                                ? "Confirm Clear"
                                : "Clear"}
                          </button>
                        </div>
                      </div>
                    );
                  })
                )}
              </section>

              {/* Learned Vocabulary Preview */}
              {overview && overview.personalization.topLearnedTerms.length > 0 && (
                <section className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4 space-y-2.5">
                  <div className="flex items-center gap-2 text-xs font-semibold text-zinc-200">
                    <Sparkles className="w-3.5 h-3.5 text-sky-300" />
                    Top Learned Vocabulary
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {overview.personalization.topLearnedTerms.map((term) => (
                      <span
                        key={term}
                        className="px-2 py-0.5 rounded-md bg-sky-500/10 border border-sky-500/25 text-xs font-mono text-sky-200"
                      >
                        {term}
                      </span>
                    ))}
                  </div>
                </section>
              )}
            </div>
          </main>
        ) : section === "timeline" ? (
          <div className="flex-1 min-h-0 flex">
            {/* Left Pane: Search + Filter + Chronological Feed */}
            <div className="w-[380px] shrink-0 border-r border-zinc-800/90 flex flex-col bg-zinc-900/30">
              <div className="p-3 border-b border-zinc-800/80 space-y-2.5">
                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-zinc-500 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    type="text"
                    value={timelineQuery}
                    onChange={(e) => setTimelineQuery(e.target.value)}
                    placeholder="Search activity, dictated text, apps…"
                    aria-label="Search local activity timeline"
                    className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-zinc-950 border border-zinc-800 text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-sky-500/50"
                  />
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {[
                    { id: "all", label: "All", icon: null },
                    { id: "voice", label: "Voice", icon: <Mic className="w-3 h-3" /> },
                    { id: "ask", label: "Ask", icon: <MessageSquare className="w-3 h-3" /> },
                    { id: "screen", label: "Screen", icon: <Monitor className="w-3 h-3" /> },
                    { id: "call", label: "Call", icon: <Phone className="w-3 h-3" /> },
                  ].map((f) => {
                    const active = timelineFilter === f.id;
                    return (
                      <button
                        key={f.id}
                        type="button"
                        onClick={() => setTimelineFilter(f.id)}
                        className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-medium border transition-colors ${
                          active
                            ? "bg-sky-500/20 text-sky-200 border-sky-500/40"
                            : "bg-zinc-900/70 text-zinc-400 border-zinc-800 hover:text-zinc-200"
                        }`}
                      >
                        {f.icon}
                        {f.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="flex-1 overflow-y-auto divide-y divide-zinc-800/60">
                {timelineLoading ? (
                  <div className="p-8 flex items-center justify-center gap-2 text-xs text-zinc-400">
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Loading activity timeline…
                  </div>
                ) : timelineItems.length === 0 ? (
                  <div className="p-8 text-center text-xs text-zinc-500">
                    No activity entries match this filter.
                  </div>
                ) : (
                  timelineItems.map((item) => {
                    const active = selectedTimelineItem?.id === item.id;
                    const km = timelineKindMeta(item.kind);
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => setSelectedTimelineId(item.id)}
                        className={`w-full text-left px-3.5 py-2.5 transition-colors ${
                          active
                            ? "bg-sky-500/10 border-l-2 border-l-sky-400"
                            : "hover:bg-zinc-800/40 border-l-2 border-l-transparent"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2 mb-1">
                          <span
                            className={`text-[10px] px-1.5 py-0.5 rounded border font-medium ${km.badgeClass}`}
                          >
                            {km.label}
                          </span>
                          <span className="text-[10px] text-zinc-500 truncate">
                            {item.appName || item.source}
                          </span>
                        </div>
                        <p className="text-xs text-zinc-200 line-clamp-2 leading-relaxed">
                          {item.text}
                        </p>
                        <div
                          title={formatFullDateTime(item.timestamp)}
                          className="text-[10px] font-mono text-zinc-500 mt-1 tabular-nums"
                        >
                          {formatDateTime(item.timestamp) || new Date(item.timestamp).toLocaleString()}
                        </div>
                      </button>
                    );
                  })
                )}
              </div>
            </div>

            {/* Right Pane: Timeline Item Reader */}
            <main className="flex-1 min-w-0 overflow-y-auto p-6">
              {!selectedTimelineItem ? (
                <div className="h-full flex flex-col items-center justify-center text-zinc-500 gap-2">
                  <Brain className="w-8 h-8 opacity-40" />
                  <p className="text-xs">Select an activity item on the left to inspect it.</p>
                </div>
              ) : (
                <div className="max-w-3xl mx-auto space-y-4">
                  <div className="flex items-start justify-between gap-4">
                    <div className="space-y-1">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span
                          className={`text-xs px-2 py-0.5 rounded-md border font-medium ${
                            timelineKindMeta(selectedTimelineItem.kind).badgeClass
                          }`}
                        >
                          {timelineKindMeta(selectedTimelineItem.kind).label}
                        </span>
                        <span className="text-xs text-zinc-300 font-medium">
                          {selectedTimelineItem.appName || selectedTimelineItem.source}
                        </span>
                        {selectedTimelineItem.trainingEligible && (
                          <span className="text-[10px] px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                            Used for Local Personalization
                          </span>
                        )}
                      </div>
                      {selectedTimelineItem.subtitle && (
                        <p className="text-xs text-zinc-400">
                          {selectedTimelineItem.subtitle}
                        </p>
                      )}
                      <p
                        title={selectedTimelineItem.timestamp}
                        className="text-[11px] text-zinc-500 tabular-nums"
                      >
                        {formatFullDateTime(selectedTimelineItem.timestamp) ||
                          new Date(selectedTimelineItem.timestamp).toLocaleString()}{" "}
                        · source:{" "}
                        <span className="font-mono">{selectedTimelineItem.source}</span>
                      </p>
                    </div>

                    <button
                      type="button"
                      onClick={() => void handleCopyTimelineText(selectedTimelineItem)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs bg-zinc-900 border border-zinc-800 text-zinc-200 hover:bg-zinc-800 shrink-0"
                    >
                      {copiedId === selectedTimelineItem.id ? (
                        <>
                          <Check className="w-3.5 h-3.5 text-emerald-400" />
                          Copied
                        </>
                      ) : (
                        <>
                          <Copy className="w-3.5 h-3.5" />
                          Copy Text
                        </>
                      )}
                    </button>
                  </div>

                  <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-4 select-text">
                    <pre className="whitespace-pre-wrap font-sans text-sm text-zinc-100 leading-relaxed">
                      {selectedTimelineItem.text}
                    </pre>
                  </div>
                </div>
              )}
            </main>
          </div>
        ) : section === "database" ? (
          <main className="flex-1 overflow-y-auto p-6">
            <div className="max-w-5xl mx-auto">
              <MemoryDbInspector
                onOpenPath={(p) => void handleRevealInFinder(p)}
                refreshSignal={refreshTick}
              />
            </div>
          </main>
        ) : (
          <main className="flex-1 overflow-y-auto p-6">
            <div className="max-w-5xl mx-auto">
              <WorkTracesViewer refreshSignal={refreshTick} />
            </div>
          </main>
        )}
      </div>
    </div>
  );
}
