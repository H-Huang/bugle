import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Database,
  EyeOff,
  Flag,
  FolderOpen,
  Keyboard,
  Loader2,
  RotateCcw,
  Search,
  Table2,
  X,
} from "lucide-react";
import { api } from "../lib/ipc";
import { formatDateTime, formatFullDateTime } from "../lib/hooks";
import type {
  MemoryDbTableCounts,
  MyDataDbTableName,
  MyDataTablePage,
  MyDataTableRow,
  MyDataTelemetryAnalytics,
} from "../types";
import { SettingCard } from "./controls";

interface MemoryDbInspectorProps {
  onOpenPath: (path: string) => void;
  refreshSignal: number;
}

const TABLE_TABS: Array<{
  id: MyDataDbTableName;
  label: string;
  countKey: keyof MemoryDbTableCounts;
}> = [
  { id: "work_episodes", label: "Work Episodes", countKey: "workEpisodes" },
  { id: "work_events", label: "Work Events", countKey: "workEvents" },
  {
    id: "dev_friction_signals",
    label: "Friction Signals",
    countKey: "devFrictionSignals",
  },
  { id: "dev_utterances", label: "Utterances", countKey: "devUtterances" },
  { id: "dev_flags", label: "Flags", countKey: "devFlags" },
  { id: "dev_crashes", label: "Crashes", countKey: "devCrashes" },
  {
    id: "shortcut_usage_events",
    label: "Shortcut Usage",
    countKey: "shortcutUsageEvents",
  },
  { id: "snapshots", label: "Snapshots", countKey: "snapshots" },
  { id: "transcripts", label: "Transcripts", countKey: "transcripts" },
  {
    id: "transcript_sessions",
    label: "Saved Transcripts",
    countKey: "transcriptSessions",
  },
  { id: "clips", label: "Clips", countKey: "clips" },
];

const SIGNAL_STATUS_FILTERS = [
  { id: "all", label: "All" },
  { id: "open", label: "Open" },
  { id: "promoted", label: "Promoted" },
  { id: "ignored", label: "Ignored" },
] as const;

const CRASH_STATUS_FILTERS = [
  { id: "all", label: "All" },
  { id: "open", label: "Open" },
  { id: "resolved", label: "Resolved" },
  { id: "ignored", label: "Ignored" },
] as const;

const WINDOW_OPTIONS = [7, 30, 90] as const;

function formatRowTime(tsMs: number): string {
  return formatDateTime(tsMs);
}

function formatRate(rate: number): string {
  if (!Number.isFinite(rate) || rate <= 0) return "0.0%";
  return `${(rate * 100).toFixed(1)}%`;
}

function badgeClass(badge: string): string {
  switch (badge) {
    case "auto_missed_submit":
      return "border-amber-400/35 bg-amber-500/15 text-amber-200";
    case "auto_heavy_backspace":
    case "rust_panic":
    case "frontend_error":
      return "border-rose-400/35 bg-rose-500/15 text-rose-200";
    case "unclean_exit":
    case "frontend_rejection":
      return "border-amber-400/35 bg-amber-500/15 text-amber-200";
    case "hotkey":
    case "voice_flag":
    case "card_flag":
      return "border-fuchsia-400/35 bg-fuchsia-500/15 text-fuchsia-200";
    case "live_dictation_auto_submit":
    case "live_dictation_submit":
      return "border-emerald-400/35 bg-emerald-500/15 text-emerald-200";
    case "always_on_idle_standby":
    case "leader_key":
      return "border-sky-400/35 bg-sky-500/15 text-sky-200";
    case "global_hotkey":
      return "border-emerald-400/35 bg-emerald-500/15 text-emerald-200";
    case "hud_local":
      return "border-violet-400/35 bg-violet-500/15 text-violet-200";
    default:
      return "border-white/15 bg-white/[0.06] text-slate-300";
  }
}

function statusClass(status: string): string {
  switch (status) {
    case "promoted":
    case "approved":
    case "resolved":
      return "border-emerald-400/35 bg-emerald-500/15 text-emerald-200";
    case "ignored":
    case "excluded":
      return "border-white/10 bg-white/[0.04] text-slate-400";
    default:
      return "border-sky-400/30 bg-sky-500/10 text-sky-200";
  }
}

export function MemoryDbInspector({
  onOpenPath,
  refreshSignal,
}: MemoryDbInspectorProps) {
  const [sinceDays, setSinceDays] = useState<(typeof WINDOW_OPTIONS)[number]>(30);
  const [cohortMode, setCohortMode] = useState<"app" | "commit">("app");
  const [telemetry, setTelemetry] = useState<MyDataTelemetryAnalytics | null>(
    null
  );
  const [analyticsLoading, setAnalyticsLoading] = useState(true);

  const [activeTable, setActiveTable] = useState<MyDataDbTableName>(
    "dev_friction_signals"
  );
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [searchText, setSearchText] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useState("");
  const [page, setPage] = useState<MyDataTablePage | null>(null);
  const [tableLoading, setTableLoading] = useState(true);
  const [expandedRowId, setExpandedRowId] = useState<string | null>(null);
  const [copiedRowId, setCopiedRowId] = useState<string | null>(null);
  const [updatingSignalId, setUpdatingSignalId] = useState<string | null>(null);
  const [inspectorError, setInspectorError] = useState<string | null>(null);

  const tableReqRef = useRef(0);
  const analyticsReqRef = useRef(0);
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

  const loadAnalytics = useCallback(async (days: number) => {
    const reqId = ++analyticsReqRef.current;
    if (typeof api.getMyDataFrictionAnalytics !== "function") {
      if (reqId === analyticsReqRef.current) {
        setAnalyticsLoading(false);
      }
      return;
    }
    setAnalyticsLoading(true);
    try {
      const next = await api.getMyDataFrictionAnalytics({
        sinceDays: days,
        recentLimit: 10,
      });
      if (reqId === analyticsReqRef.current) {
        setTelemetry(next);
      }
    } catch (err) {
      if (reqId === analyticsReqRef.current) {
        setInspectorError(
          err instanceof Error ? err.message : String(err ?? "Failed to load DB analytics")
        );
      }
    } finally {
      if (reqId === analyticsReqRef.current) {
        setAnalyticsLoading(false);
      }
    }
  }, []);

  const loadTable = useCallback(
    async (table: MyDataDbTableName, query: string, status: string) => {
      const reqId = ++tableReqRef.current;
      if (typeof api.queryMyDataDbTable !== "function") {
        setTableLoading(false);
        return;
      }
      setTableLoading(true);
      setInspectorError(null);
      try {
        const next = await api.queryMyDataDbTable({
          table,
          query: query || null,
          status:
            (table === "dev_friction_signals" || table === "dev_crashes") &&
            status !== "all"
              ? status
              : null,
          limit: 60,
        });
        if (reqId !== tableReqRef.current) return;
        setPage(next);
      } catch (err) {
        if (reqId !== tableReqRef.current) return;
        setInspectorError(
          err instanceof Error ? err.message : String(err ?? "Failed to query table")
        );
        setPage(null);
      } finally {
        if (reqId === tableReqRef.current) {
          setTableLoading(false);
        }
      }
    },
    []
  );

  useEffect(() => {
    void loadAnalytics(sinceDays);
  }, [loadAnalytics, sinceDays, refreshSignal]);

  useEffect(() => {
    void loadTable(activeTable, debouncedSearch, statusFilter);
  }, [loadTable, activeTable, debouncedSearch, statusFilter, refreshSignal]);

  const handleSetSignalStatus = useCallback(
    async (row: MyDataTableRow, nextStatus: "open" | "ignored" | "promoted") => {
      if (typeof api.setFrictionSignalStatus !== "function") return;
      setUpdatingSignalId(row.id);
      setInspectorError(null);
      try {
        await api.setFrictionSignalStatus(row.id, nextStatus);
        await loadTable(activeTable, debouncedSearch, statusFilter);
      } catch (err) {
        setInspectorError(
          err instanceof Error ? err.message : String(err ?? "Failed to update status")
        );
      } finally {
        setUpdatingSignalId(null);
      }
    },
    [activeTable, debouncedSearch, loadTable, statusFilter]
  );

  const handleSetCrashStatus = useCallback(
    async (row: MyDataTableRow, nextStatus: "open" | "resolved" | "ignored") => {
      if (typeof api.setCrashStatus !== "function") return;
      setUpdatingSignalId(row.id);
      setInspectorError(null);
      try {
        await api.setCrashStatus(row.id, nextStatus);
        await Promise.all([
          loadTable(activeTable, debouncedSearch, statusFilter),
          loadAnalytics(sinceDays),
        ]);
      } catch (err) {
        setInspectorError(
          err instanceof Error ? err.message : String(err ?? "Failed to update crash status")
        );
      } finally {
        setUpdatingSignalId(null);
      }
    },
    [activeTable, debouncedSearch, loadAnalytics, loadTable, sinceDays, statusFilter]
  );

  const handleCopyJson = useCallback(async (row: MyDataTableRow) => {
    try {
      await api.copyToClipboard(
        JSON.stringify(row.rawJson ?? row, null, 2)
      );
      setCopiedRowId(row.id);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        copyTimerRef.current = null;
        setCopiedRowId((prev) => (prev === row.id ? null : prev));
      }, 1600);
    } catch {
      // Clipboard may be unavailable in headless tests.
    }
  }, []);

  if (
    typeof api.getMyDataFrictionAnalytics !== "function" &&
    typeof api.queryMyDataDbTable !== "function"
  ) {
    return null;
  }

  const counts = telemetry?.tableCounts;
  const analytics = telemetry?.analytics;
  const shortcutUsage = telemetry?.shortcutUsage;
  const crashAnalytics = telemetry?.crashAnalytics;
  const cohorts =
    cohortMode === "app" ? analytics?.byApp ?? [] : analytics?.byCommit ?? [];

  return (
    <div className="space-y-3" data-testid="memory-db-inspector">
      {/* Unified memory.db Telemetry & Friction Health */}
      <SettingCard
        title="Unified Database & Dictation Friction Analytics"
        description="Live cohort metrics from memory.db — compare friction rates across apps and commits before acting on individual signals."
        icon={<Activity className="h-3.5 w-3.5 text-amber-300" />}
        right={
          <div className="flex items-center gap-1">
            {WINDOW_OPTIONS.map((days) => (
              <button
                key={days}
                type="button"
                onClick={() => setSinceDays(days)}
                className={`rounded-md border px-1.5 py-0.5 text-[9.5px] transition ${
                  sinceDays === days
                    ? "border-amber-400/45 bg-amber-500/20 font-medium text-amber-100"
                    : "border-white/10 bg-white/[0.03] text-slate-400 hover:bg-white/[0.08] hover:text-slate-200"
                }`}
              >
                {days}d
              </button>
            ))}
            {telemetry?.dbPath && (
              <button
                type="button"
                onClick={() => onOpenPath(telemetry.dbPath)}
                className="ml-1 inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-0.5 text-[9.5px] text-slate-200 transition hover:bg-white/10"
                title={`Reveal ${telemetry.dbPath}`}
              >
                <Database className="h-2.5 w-2.5" />
                memory.db
              </button>
            )}
          </div>
        }
      >
        <div className="space-y-2.5 py-2.5">
          {analyticsLoading && !analytics ? (
            <div className="flex items-center gap-2 text-[10.5px] text-slate-400">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Loading memory.db analytics…
            </div>
          ) : (
            <>
              <div className="grid grid-cols-4 gap-2">
                <div className="rounded-lg border border-white/[0.06] bg-slate-950/60 px-2 py-1.5">
                  <div className="text-[9px] uppercase tracking-wider text-slate-400">
                    Utterances
                  </div>
                  <div
                    data-testid="friction-total-utterances"
                    className="mt-0.5 font-mono text-[13px] font-semibold text-slate-100"
                  >
                    {(analytics?.totalUtterances ?? 0).toLocaleString()}
                  </div>
                </div>
                <div className="rounded-lg border border-white/[0.06] bg-slate-950/60 px-2 py-1.5">
                  <div className="text-[9px] uppercase tracking-wider text-slate-400">
                    Signals
                  </div>
                  <div
                    data-testid="friction-total-signals"
                    className="mt-0.5 font-mono text-[13px] font-semibold text-amber-200"
                  >
                    {(analytics?.totalSignals ?? 0).toLocaleString()}
                  </div>
                </div>
                <div className="rounded-lg border border-white/[0.06] bg-slate-950/60 px-2 py-1.5">
                  <div className="text-[9px] uppercase tracking-wider text-slate-400">
                    Friction Rate
                  </div>
                  <div
                    data-testid="friction-overall-rate"
                    className="mt-0.5 font-mono text-[13px] font-semibold text-rose-200"
                  >
                    {formatRate(analytics?.overallFrictionRate ?? 0)}
                  </div>
                </div>
                <div className="rounded-lg border border-white/[0.06] bg-slate-950/60 px-2 py-1.5">
                  <div className="text-[9px] uppercase tracking-wider text-slate-400">
                    Manual Flags
                  </div>
                  <div
                    data-testid="friction-total-flags"
                    className="mt-0.5 font-mono text-[13px] font-semibold text-fuchsia-200"
                  >
                    {(analytics?.totalFlags ?? 0).toLocaleString()}
                  </div>
                </div>
              </div>

              {/* Cohort breakdown: By App vs By Git Commit */}
              <div className="rounded-lg border border-white/[0.06] bg-slate-950/45 p-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[10px] font-medium text-slate-300">
                    Friction Breakdown (last {analytics?.sinceDays ?? sinceDays}d)
                  </span>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => setCohortMode("app")}
                      className={`rounded border px-1.5 py-0.5 text-[9px] transition ${
                        cohortMode === "app"
                          ? "border-sky-400/40 bg-sky-500/20 text-sky-100"
                          : "border-white/10 bg-white/[0.03] text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      By App
                    </button>
                    <button
                      type="button"
                      onClick={() => setCohortMode("commit")}
                      className={`rounded border px-1.5 py-0.5 text-[9px] transition ${
                        cohortMode === "commit"
                          ? "border-sky-400/40 bg-sky-500/20 text-sky-100"
                          : "border-white/10 bg-white/[0.03] text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      By Commit
                    </button>
                  </div>
                </div>

                {cohorts.length === 0 ? (
                  <p className="mt-1.5 text-[10px] text-slate-500">
                    No utterances logged in memory.db yet. Dictate a few phrases to
                    populate baseline rates.
                  </p>
                ) : (
                  <div className="mt-2 space-y-1.5">
                    {cohorts.slice(0, 6).map((bucket) => {
                      const pct = Math.min(100, Math.round(bucket.frictionRate * 100));
                      return (
                        <div key={bucket.key} className="space-y-0.5">
                          <div className="flex items-center justify-between gap-2 text-[10px]">
                            <span className="truncate font-medium text-slate-200">
                              {cohortMode === "commit"
                                ? `@${bucket.key}`
                                : bucket.key}
                            </span>
                            <span className="shrink-0 font-mono text-[9.5px] text-slate-400">
                              {bucket.totalSignals}/{bucket.utterances} ·{" "}
                              <span className="text-amber-200">
                                {formatRate(bucket.frictionRate)}
                              </span>
                              {(bucket.heavyBackspaces > 0 ||
                                bucket.missedSubmits > 0) && (
                                <span className="ml-1 text-slate-500">
                                  ({bucket.heavyBackspaces} bs,{" "}
                                  {bucket.missedSubmits} miss)
                                </span>
                              )}
                            </span>
                          </div>
                          <div className="h-1 w-full overflow-hidden rounded-full bg-white/[0.06]">
                            <div
                              className="h-full rounded-full bg-gradient-to-r from-amber-400/80 to-rose-400/80"
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Keyboard Shortcut Frequency & Key-Count Ergonomics */}
              <div
                data-testid="shortcut-usage-analytics"
                className="rounded-lg border border-white/[0.06] bg-slate-950/45 p-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-[10px] font-medium text-slate-300">
                    <Keyboard className="h-3 w-3 text-sky-300" />
                    Shortcut Usage (last {shortcutUsage?.sinceDays ?? sinceDays}d)
                  </span>
                  <span className="font-mono text-[9.5px] text-slate-400">
                    {(shortcutUsage?.totalEvents ?? 0).toLocaleString()} triggers
                  </span>
                </div>

                {!shortcutUsage || shortcutUsage.byAction.length === 0 ? (
                  <p className="mt-1.5 text-[10px] text-slate-500">
                    No shortcut triggers logged yet. Use global hotkeys or the Leader Key palette to rank your most frequent actions.
                  </p>
                ) : (
                  <div className="mt-2 space-y-1.5">
                    {shortcutUsage.byAction.slice(0, 8).map((bucket) => {
                      const pct = Math.min(100, Math.round(bucket.share * 100));
                      return (
                        <div
                          key={`${bucket.actionId}:${bucket.triggerKind}:${bucket.shortcut}`}
                          className="space-y-0.5"
                        >
                          <div className="flex items-center justify-between gap-2 text-[10px]">
                            <div className="flex min-w-0 items-center gap-1.5">
                              <span className="truncate font-medium text-slate-200">
                                {bucket.actionId.replace(/_/g, " ")}
                              </span>
                              <kbd className="shrink-0 rounded border border-white/12 bg-white/[0.05] px-1 py-[0.5px] font-mono text-[9px] text-slate-200">
                                {bucket.shortcut}
                              </kbd>
                              <span
                                className={`shrink-0 rounded border px-1 py-[0.5px] text-[8.5px] ${badgeClass(
                                  bucket.triggerKind
                                )}`}
                              >
                                {bucket.triggerKind === "leader_key"
                                  ? "leader"
                                  : bucket.triggerKind === "hud_local"
                                    ? "HUD"
                                    : "global"}
                              </span>
                              {bucket.highKeyCountCandidate && (
                                <span
                                  title="Frequently used action taking 3+ keys — good candidate for a 2-key shortcut"
                                  className="shrink-0 rounded border border-amber-400/40 bg-amber-500/18 px-1 py-[0.5px] text-[8.5px] font-medium text-amber-200"
                                >
                                  Shorten? ({bucket.keyCount} keys)
                                </span>
                              )}
                            </div>
                            <span className="shrink-0 font-mono text-[9.5px] text-slate-400">
                              {bucket.count}× ·{" "}
                              <span className="text-sky-200">
                                {formatRate(bucket.share)}
                              </span>
                            </span>
                          </div>
                          <div className="h-1 w-full overflow-hidden rounded-full bg-white/[0.06]">
                            <div
                              className="h-full rounded-full bg-gradient-to-r from-sky-400/80 to-emerald-400/80"
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
              {/* Local Crash Flight Recorder Health */}
              <div
                data-testid="crash-flight-recorder-analytics"
                className="rounded-lg border border-white/[0.06] bg-slate-950/45 p-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-[10px] font-medium text-slate-300">
                    <AlertTriangle
                      className={`h-3 w-3 ${
                        (crashAnalytics?.openCrashes ?? 0) > 0
                          ? "text-rose-300"
                          : "text-emerald-300"
                      }`}
                    />
                    Crash Flight Recorder (last {crashAnalytics?.sinceDays ?? sinceDays}d)
                  </span>
                  <div className="flex items-center gap-2 font-mono text-[9.5px] text-slate-400">
                    <span data-testid="crash-free-rate" className="text-emerald-200">
                      {crashAnalytics && crashAnalytics.totalSessions > 0
                        ? `${formatRate(crashAnalytics.crashFreeSessionRate)} crash-free`
                        : "100.0% crash-free"}
                    </span>
                    <span className="text-slate-600">·</span>
                    <span data-testid="crash-total-count">
                      {(crashAnalytics?.totalCrashes ?? 0).toLocaleString()} crashes
                      {(crashAnalytics?.openCrashes ?? 0) > 0 && (
                        <span className="ml-1 text-rose-300">
                          ({crashAnalytics?.openCrashes} open)
                        </span>
                      )}
                    </span>
                  </div>
                </div>

                {!crashAnalytics || crashAnalytics.bySignature.length === 0 ? (
                  <p className="mt-1.5 text-[10px] text-slate-500">
                    No crashes recorded in the last {crashAnalytics?.sinceDays ?? sinceDays}d.
                    Rust panics, frontend exceptions, and unclean exits are saved locally under{" "}
                    <span className="font-mono text-slate-400">dev-recorder/crashes/</span> with
                    redacted <span className="font-mono text-slate-400">github-issue.md</span>{" "}
                    templates.
                  </p>
                ) : (
                  <div className="mt-2 space-y-1">
                    {crashAnalytics.bySignature.slice(0, 5).map((sig) => (
                      <button
                        key={sig.signature}
                        type="button"
                        onClick={() => {
                          setActiveTable("dev_crashes");
                          setStatusFilter("all");
                          setSearchText(sig.signature);
                          setExpandedRowId(null);
                        }}
                        className="flex w-full items-center justify-between gap-2 rounded border border-white/[0.06] bg-white/[0.02] px-2 py-1 text-left transition hover:border-rose-400/35 hover:bg-rose-500/10"
                        title="Click to filter Crashes table by this signature"
                      >
                        <div className="flex min-w-0 items-center gap-1.5">
                          <span
                            className={`shrink-0 rounded-full border px-1.5 py-[1px] font-mono text-[8.5px] ${badgeClass(
                              sig.kind
                            )}`}
                          >
                            {sig.kind}
                          </span>
                          <span className="truncate font-mono text-[9.5px] text-slate-200">
                            {sig.signature}
                          </span>
                        </div>
                        <span
                          title={formatFullDateTime(sig.lastSeenMs)}
                          className="shrink-0 font-mono text-[9px] text-slate-400 tabular-nums"
                        >
                          {sig.count}× · {formatRowTime(sig.lastSeenMs)}
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </SettingCard>

      {/* Live SQLite Table Inspector */}
      <SettingCard
        title="SQLite Table Explorer (memory.db)"
        description="Inspect stored rows across every table, triage friction signals, open audio/frame artifacts, or copy raw JSON schemas."
        icon={<Table2 className="h-3.5 w-3.5 text-sky-300" />}
      >
        <div className="space-y-2 py-2.5">
          {/* Table tabs */}
          <div className="flex flex-wrap items-center gap-1">
            {TABLE_TABS.map((tab) => {
              const active = activeTable === tab.id;
              const rowCount = counts ? counts[tab.countKey] : null;
              return (
                <button
                  key={tab.id}
                  type="button"
                  data-testid={`db-tab-${tab.id}`}
                  onClick={() => {
                    setActiveTable(tab.id);
                    setStatusFilter("all");
                    setExpandedRowId(null);
                  }}
                  className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[10px] transition ${
                    active
                      ? "border-sky-400/45 bg-sky-500/20 font-medium text-sky-100"
                      : "border-white/10 bg-white/[0.03] text-slate-300 hover:bg-white/[0.08]"
                  }`}
                >
                  <span>{tab.label}</span>
                  {rowCount !== null && rowCount !== undefined && (
                    <span className="rounded bg-black/25 px-1 font-mono text-[9px] text-slate-300">
                      {rowCount}
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          {/* Search & optional status filter */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative min-w-[160px] flex-1">
              <Search className="pointer-events-none absolute left-2 top-1/2 h-3 w-3 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
                placeholder={`Filter ${activeTable} rows…`}
                aria-label="Filter memory.db table rows"
                className="w-full rounded-lg border border-white/10 bg-slate-950/80 py-1 pl-7 pr-6 text-[10.5px] text-slate-100 placeholder:text-slate-500 focus:border-sky-400/50 focus:outline-none"
              />
              {searchText && (
                <button
                  type="button"
                  onClick={() => setSearchText("")}
                  aria-label="Clear table filter"
                  className="absolute right-1.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-200"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>

            {(activeTable === "dev_friction_signals" ||
              activeTable === "dev_crashes") && (
              <div className="flex items-center gap-1">
                {(activeTable === "dev_crashes"
                  ? CRASH_STATUS_FILTERS
                  : SIGNAL_STATUS_FILTERS
                ).map((sf) => (
                  <button
                    key={sf.id}
                    type="button"
                    onClick={() => setStatusFilter(sf.id)}
                    className={`rounded-md border px-1.5 py-0.5 text-[9.5px] transition ${
                      statusFilter === sf.id
                        ? "border-amber-400/45 bg-amber-500/20 font-medium text-amber-100"
                        : "border-white/10 bg-white/[0.03] text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {sf.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          {inspectorError && (
            <div className="rounded-lg border border-rose-400/30 bg-rose-500/10 px-2.5 py-1.5 text-[10px] text-rose-200">
              {inspectorError}
            </div>
          )}

          {/* Rows */}
          <div className="max-h-[340px] space-y-1.5 overflow-y-auto pr-0.5">
            {tableLoading ? (
              <div className="flex items-center gap-2 py-4 text-[10.5px] text-slate-400">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Querying {activeTable}…
              </div>
            ) : !page || page.rows.length === 0 ? (
              <div className="rounded-lg border border-dashed border-white/10 bg-slate-950/40 px-3 py-4 text-center text-[10.5px] text-slate-400">
                No rows in <span className="font-mono">{activeTable}</span>{" "}
                matching the current filter.
              </div>
            ) : (
              page.rows.map((row) => {
                const expanded = expandedRowId === row.id;
                const isUpdating = updatingSignalId === row.id;
                return (
                  <div
                    key={row.id}
                    data-testid="db-table-row"
                    className="rounded-lg border border-white/[0.06] bg-slate-950/55"
                  >
                    <button
                      type="button"
                      onClick={() =>
                        setExpandedRowId((prev) =>
                          prev === row.id ? null : row.id
                        )
                      }
                      className="w-full px-2.5 py-2 text-left transition hover:bg-white/[0.03]"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-1.5">
                        <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                          {expanded ? (
                            <ChevronDown className="h-3 w-3 shrink-0 text-slate-400" />
                          ) : (
                            <ChevronRight className="h-3 w-3 shrink-0 text-slate-400" />
                          )}
                          <span
                            className={`rounded-full border px-1.5 py-0.5 font-mono text-[8.5px] font-medium ${badgeClass(
                              row.badge
                            )}`}
                          >
                            {row.badge}
                          </span>
                          <span className="truncate text-[10.5px] font-medium text-slate-200">
                            {row.primaryLabel || "(unknown)"}
                          </span>
                          {row.status && (
                            <span
                              className={`rounded-full border px-1.5 py-0.5 text-[8.5px] uppercase tracking-wide ${statusClass(
                                row.status
                              )}`}
                            >
                              {row.status}
                            </span>
                          )}
                        </div>
                        <span
                          title={formatFullDateTime(row.tsMs)}
                          className="shrink-0 font-mono text-[9px] text-slate-500 tabular-nums"
                        >
                          {formatRowTime(row.tsMs)}
                        </span>
                      </div>

                      {row.summary && (
                        <p className="mt-1 line-clamp-2 pl-4 text-[10.5px] leading-relaxed text-slate-300">
                          {row.summary}
                        </p>
                      )}

                      {row.meta.length > 0 && (
                        <div className="mt-1 flex flex-wrap items-center gap-1 pl-4">
                          {row.meta.map((chip, idx) => (
                            <span
                              key={`${row.id}-m-${idx}`}
                              className="rounded border border-white/[0.07] bg-white/[0.03] px-1.5 py-0.5 font-mono text-[8.5px] text-slate-400"
                            >
                              {chip}
                            </span>
                          ))}
                        </div>
                      )}
                    </button>

                    {expanded && (
                      <div
                        data-testid="db-row-details"
                        className="border-t border-white/[0.06] bg-black/25 px-3 py-2 space-y-2"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-1.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            {activeTable === "dev_friction_signals" && (
                              <>
                                <button
                                  type="button"
                                  disabled={isUpdating || row.status === "promoted"}
                                  onClick={() =>
                                    void handleSetSignalStatus(row, "promoted")
                                  }
                                  className="inline-flex items-center gap-1 rounded border border-emerald-400/35 bg-emerald-500/15 px-2 py-0.5 text-[9.5px] text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-40"
                                >
                                  <Flag className="h-2.5 w-2.5" />
                                  Promote
                                </button>
                                <button
                                  type="button"
                                  disabled={isUpdating || row.status === "ignored"}
                                  onClick={() =>
                                    void handleSetSignalStatus(row, "ignored")
                                  }
                                  className="inline-flex items-center gap-1 rounded border border-white/15 bg-white/[0.05] px-2 py-0.5 text-[9.5px] text-slate-300 transition hover:bg-white/10 disabled:opacity-40"
                                >
                                  <EyeOff className="h-2.5 w-2.5" />
                                  Ignore
                                </button>
                                {row.status !== "open" && (
                                  <button
                                    type="button"
                                    disabled={isUpdating}
                                    onClick={() =>
                                      void handleSetSignalStatus(row, "open")
                                    }
                                    className="inline-flex items-center gap-1 rounded border border-sky-400/30 bg-sky-500/10 px-2 py-0.5 text-[9.5px] text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-40"
                                  >
                                    <RotateCcw className="h-2.5 w-2.5" />
                                    Reopen
                                  </button>
                                )}
                              </>
                            )}
                            {activeTable === "dev_crashes" && (
                              <>
                                <button
                                  type="button"
                                  disabled={isUpdating || row.status === "resolved"}
                                  onClick={() =>
                                    void handleSetCrashStatus(row, "resolved")
                                  }
                                  className="inline-flex items-center gap-1 rounded border border-emerald-400/35 bg-emerald-500/15 px-2 py-0.5 text-[9.5px] text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-40"
                                >
                                  <CheckCircle2 className="h-2.5 w-2.5" />
                                  Resolve
                                </button>
                                <button
                                  type="button"
                                  disabled={isUpdating || row.status === "ignored"}
                                  onClick={() =>
                                    void handleSetCrashStatus(row, "ignored")
                                  }
                                  className="inline-flex items-center gap-1 rounded border border-white/15 bg-white/[0.05] px-2 py-0.5 text-[9.5px] text-slate-300 transition hover:bg-white/10 disabled:opacity-40"
                                >
                                  <EyeOff className="h-2.5 w-2.5" />
                                  Ignore
                                </button>
                                {row.status !== "open" && (
                                  <button
                                    type="button"
                                    disabled={isUpdating}
                                    onClick={() =>
                                      void handleSetCrashStatus(row, "open")
                                    }
                                    className="inline-flex items-center gap-1 rounded border border-sky-400/30 bg-sky-500/10 px-2 py-0.5 text-[9.5px] text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-40"
                                  >
                                    <RotateCcw className="h-2.5 w-2.5" />
                                    Reopen
                                  </button>
                                )}
                              </>
                            )}
                            {row.artifactPath && (
                              <button
                                type="button"
                                onClick={() => onOpenPath(row.artifactPath!)}
                                className="inline-flex items-center gap-1 rounded border border-white/10 bg-white/[0.05] px-2 py-0.5 text-[9.5px] text-slate-200 transition hover:bg-white/10"
                              >
                                <FolderOpen className="h-2.5 w-2.5" />
                                Open Artifact
                              </button>
                            )}
                          </div>

                          <button
                            type="button"
                            onClick={() => void handleCopyJson(row)}
                            className="inline-flex items-center gap-1 rounded border border-white/10 bg-white/[0.04] px-2 py-0.5 text-[9.5px] text-slate-300 transition hover:bg-white/10"
                          >
                            {copiedRowId === row.id ? (
                              <>
                                <Check className="h-2.5 w-2.5 text-emerald-300" />
                                Copied
                              </>
                            ) : (
                              <>
                                <Copy className="h-2.5 w-2.5" />
                                Copy JSON
                              </>
                            )}
                          </button>
                        </div>

                        {row.tsMs > 0 && (
                          <div className="font-mono text-[9px] text-slate-400 tabular-nums select-text">
                            Recorded {formatFullDateTime(row.tsMs)}
                          </div>
                        )}
                        <pre className="max-h-[180px] overflow-auto rounded-md border border-white/[0.06] bg-slate-950/90 p-2 font-mono text-[9.5px] leading-relaxed text-slate-300 select-text">
                          {JSON.stringify(row.rawJson ?? row, null, 2)}
                        </pre>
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
