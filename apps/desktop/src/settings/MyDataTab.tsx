import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  ArrowRight,
  Brain,
  Check,
  Database,
  FolderOpen,
  HardDrive,
  Loader2,
  Lock,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { api } from "../lib/ipc";
import { BRAND } from "../lib/brand";
import { formatDateTime, formatFullDateTime } from "../lib/hooks";
import {
  storeIdToExplorerSection,
  type DataExplorerSection,
} from "./dataExplorerSections";
import type {
  AdaptiveUserProfile,
  AppSettings,
  InferredDomainProfile,
  MyDataOverview,
  MyDataTimelineItem,
  UserProfileOverrides,
} from "../types";
import { SettingCard, SettingRow, ToggleSwitch } from "./controls";

const LazyAccountOptInCard = lazy(() =>
  import("./AccountOptInCard").then((m) => ({ default: m.AccountOptInCard }))
);
const LazyMemoryDbInspector = lazy(() =>
  import("./MemoryDbInspector").then((m) => ({ default: m.MemoryDbInspector }))
);
const LazyWorkTracesViewer = lazy(() =>
  import("./WorkTracesViewer").then((m) => ({ default: m.WorkTracesViewer }))
);

function LazySettled({
  onSettled,
  children,
}: {
  onSettled: () => void;
  children: ReactNode;
}) {
  useEffect(() => {
    onSettled();
  }, [onSettled]);
  return <>{children}</>;
}

type TimelineFilter = "all" | "voice" | "training" | "screen" | "activity";

const TIMELINE_FILTERS: Array<{ id: TimelineFilter; label: string }> = [
  { id: "all", label: "All" },
  { id: "voice", label: "Voice" },
  { id: "training", label: "Training-Ready" },
  { id: "screen", label: "Screen" },
  { id: "activity", label: "App Switches" },
];

const KIND_BADGES: Record<string, { label: string; cls: string }> = {
  dictation: {
    label: "Dictation",
    cls: "border-emerald-400/30 bg-emerald-500/15 text-emerald-200",
  },
  ask: {
    label: "Ask HUD",
    cls: "border-sky-400/30 bg-sky-500/15 text-sky-200",
  },
  call: {
    label: "Call",
    cls: "border-purple-400/30 bg-purple-500/15 text-purple-200",
  },
  transcript: {
    label: "Transcript",
    cls: "border-indigo-400/30 bg-indigo-500/15 text-indigo-200",
  },
  snapshot: {
    label: "Screen",
    cls: "border-amber-400/30 bg-amber-500/15 text-amber-200",
  },
  contextSwitch: {
    label: "App Switch",
    cls: "border-white/15 bg-white/[0.06] text-slate-300",
  },
  other: {
    label: "Event",
    cls: "border-white/15 bg-white/[0.06] text-slate-300",
  },
};

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(kb < 10 ? 1 : 0)} KB`;
  const mb = kb / 1024;
  if (mb < 1024) return `${mb.toFixed(mb < 10 ? 1 : 1)} MB`;
  const gb = mb / 1024;
  return `${gb.toFixed(2)} GB`;
}

function formatTimelineTime(iso: string): string {
  return formatDateTime(iso) || iso;
}

interface MyDataTabProps {
  draft: AppSettings;
  commitDraft: (updater: (prev: AppSettings) => AppSettings) => void;
  highlightedSettingId: string | null;
}

export function MyDataTab({
  draft,
  commitDraft,
  highlightedSettingId,
}: MyDataTabProps) {
  const [overview, setOverview] = useState<MyDataOverview | null>(null);
  const [overviewLoading, setOverviewLoading] = useState(true);
  const [overviewError, setOverviewError] = useState<string | null>(null);

  const [timeline, setTimeline] = useState<MyDataTimelineItem[]>([]);
  const [timelineLoading, setTimelineLoading] = useState(true);
  const [timelineFilter, setTimelineFilter] = useState<TimelineFilter>("all");
  const [timelineQuery, setTimelineQuery] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");

  const [confirmClearId, setConfirmClearId] = useState<string | null>(null);
  const [clearingId, setClearingId] = useState<string | null>(null);
  const [profileBusy, setProfileBusy] = useState(false);
  const [actionBanner, setActionBanner] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);
  const [accountPreviewTick, setAccountPreviewTick] = useState(0);
  const confirmTimerRef = useRef<number | null>(null);
  const overviewReqIdRef = useRef(0);
  const timelineReqIdRef = useRef(0);
  const mountedRef = useRef(true);

  useEffect(() => {
    const t = window.setTimeout(() => {
      setDebouncedQuery(timelineQuery.trim());
    }, 180);
    return () => window.clearTimeout(t);
  }, [timelineQuery]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (confirmTimerRef.current !== null) {
        window.clearTimeout(confirmTimerRef.current);
      }
    };
  }, []);

  // Ensure Settings Search / Ask HUD Quick-Jump scrolls to sections inside this
  // lazy-loaded tab even on the very first open when Suspense resolves after rAF
  // (including when lazy sub-viewers above `data-timeline` mount afterward).
  const scrollRafRef = useRef<number | null>(null);
  const scrollToHighlightedSetting = useCallback(() => {
    if (!highlightedSettingId) return;
    if (scrollRafRef.current !== null) {
      window.cancelAnimationFrame(scrollRafRef.current);
    }
    scrollRafRef.current = window.requestAnimationFrame(() => {
      scrollRafRef.current = null;
      const escaped =
        typeof CSS !== "undefined" && typeof CSS.escape === "function"
          ? CSS.escape(highlightedSettingId)
          : highlightedSettingId;
      const target = document.querySelector<HTMLElement>(
        `[data-setting-id="${escaped}"]`
      );
      if (target && typeof target.scrollIntoView === "function") {
        target.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    });
  }, [highlightedSettingId]);

  useEffect(() => {
    scrollToHighlightedSetting();
    return () => {
      if (scrollRafRef.current !== null) {
        window.cancelAnimationFrame(scrollRafRef.current);
        scrollRafRef.current = null;
      }
    };
  }, [scrollToHighlightedSetting]);

  const loadOverview = useCallback(async () => {
    const reqId = ++overviewReqIdRef.current;
    if (typeof api.getMyDataOverview !== "function") {
      setOverviewLoading(false);
      return;
    }
    setOverviewLoading(true);
    setOverviewError(null);
    try {
      const next = await api.getMyDataOverview();
      if (!mountedRef.current || reqId !== overviewReqIdRef.current) return;
      setOverview(next);
    } catch (err) {
      if (!mountedRef.current || reqId !== overviewReqIdRef.current) return;
      setOverviewError(
        err instanceof Error ? err.message : String(err ?? "Failed to load data overview")
      );
    } finally {
      if (mountedRef.current && reqId === overviewReqIdRef.current) {
        setOverviewLoading(false);
      }
    }
  }, []);

  const loadTimeline = useCallback(
    async (filter: TimelineFilter, query: string) => {
      const reqId = ++timelineReqIdRef.current;
      if (typeof api.queryMyDataTimeline !== "function") {
        setTimelineLoading(false);
        return;
      }
      setTimelineLoading(true);
      try {
        const items = await api.queryMyDataTimeline({
          filter,
          query: query || null,
          limit: 80,
        });
        if (reqId !== timelineReqIdRef.current) return;
        setTimeline(Array.isArray(items) ? items : []);
      } catch {
        if (reqId !== timelineReqIdRef.current) return;
        setTimeline([]);
      } finally {
        if (reqId === timelineReqIdRef.current) {
          setTimelineLoading(false);
        }
      }
    },
    []
  );

  useEffect(() => {
    void loadOverview();
  }, [loadOverview]);

  useEffect(() => {
    void loadTimeline(timelineFilter, debouncedQuery);
  }, [loadTimeline, timelineFilter, debouncedQuery]);

  const handleRefreshAll = useCallback(() => {
    setActionBanner(null);
    setRefreshTick((n) => n + 1);
    void loadOverview();
    void loadTimeline(timelineFilter, debouncedQuery);
  }, [loadOverview, loadTimeline, timelineFilter, debouncedQuery]);

  const handleOpenDataExplorer = useCallback(
    async (section: DataExplorerSection = "overview") => {
      if (typeof api.openLocalDataExplorer !== "function") return;
      try {
        await api.openLocalDataExplorer(section);
      } catch (err) {
        setOverviewError(
          err instanceof Error
            ? err.message
            : String(err ?? "Failed to open Local Data Explorer")
        );
      }
    },
    []
  );

  const handleOpenPath = useCallback(async (path: string) => {
    if (!path || typeof api.openMyDataPath !== "function") return;
    try {
      await api.openMyDataPath(path);
    } catch (err) {
      setOverviewError(
        err instanceof Error ? err.message : String(err ?? "Failed to open folder")
      );
    }
  }, []);

  const handleClearStore = useCallback(
    async (storeId: string, label: string) => {
      if (clearingId !== null) return;
      if (confirmClearId !== storeId) {
        setConfirmClearId(storeId);
        if (confirmTimerRef.current !== null) {
          window.clearTimeout(confirmTimerRef.current);
        }
        confirmTimerRef.current = window.setTimeout(() => {
          setConfirmClearId(null);
        }, 4500);
        return;
      }

      if (confirmTimerRef.current !== null) {
        window.clearTimeout(confirmTimerRef.current);
        confirmTimerRef.current = null;
      }
      setConfirmClearId(null);
      setClearingId(storeId);
      setOverviewError(null);
      try {
        const updated = await api.clearMyDataStore(storeId);
        if (!mountedRef.current) return;
        overviewReqIdRef.current += 1;
        setOverview(updated);
        setOverviewLoading(false);
        setActionBanner(`Cleared ${label}.`);
        setRefreshTick((n) => n + 1);
        setAccountPreviewTick((n) => n + 1);
        void loadTimeline(timelineFilter, debouncedQuery);
      } catch (err) {
        if (!mountedRef.current) return;
        setOverviewError(
          err instanceof Error ? err.message : String(err ?? "Failed to clear store")
        );
      } finally {
        if (mountedRef.current) {
          setClearingId(null);
        }
      }
    },
    [clearingId, confirmClearId, loadTimeline, timelineFilter, debouncedQuery]
  );

  const applyAdaptiveProfileUpdate = useCallback(
    (nextProfile: AdaptiveUserProfile, banner?: string) => {
      setOverview((prev) =>
        prev ? { ...prev, adaptiveProfile: nextProfile } : prev
      );
      if (banner) {
        setActionBanner(banner);
      }
    },
    []
  );

  const handleRefreshAdaptiveProfile = useCallback(async () => {
    if (profileBusy || typeof api.refreshAdaptiveProfile !== "function") return;
    setProfileBusy(true);
    setOverviewError(null);
    try {
      const next = await api.refreshAdaptiveProfile();
      if (!mountedRef.current) return;
      applyAdaptiveProfileUpdate(next, "Updated your Adaptive Profile from local history.");
    } catch (err) {
      if (!mountedRef.current) return;
      setOverviewError(
        err instanceof Error ? err.message : String(err ?? "Failed to update Adaptive Profile")
      );
    } finally {
      if (mountedRef.current) {
        setProfileBusy(false);
      }
    }
  }, [applyAdaptiveProfileUpdate, profileBusy]);

  const handleUpdateAdaptiveOverrides = useCallback(
    async (nextOverrides: UserProfileOverrides, banner?: string) => {
      if (profileBusy || typeof api.updateAdaptiveProfileOverrides !== "function") return;
      setProfileBusy(true);
      setOverviewError(null);
      try {
        const next = await api.updateAdaptiveProfileOverrides(nextOverrides);
        if (!mountedRef.current) return;
        applyAdaptiveProfileUpdate(next, banner);
      } catch (err) {
        if (!mountedRef.current) return;
        setOverviewError(
          err instanceof Error ? err.message : String(err ?? "Failed to save Adaptive Profile")
        );
      } finally {
        if (mountedRef.current) {
          setProfileBusy(false);
        }
      }
    },
    [applyAdaptiveProfileUpdate, profileBusy]
  );

  const handleResetAdaptiveProfile = useCallback(async () => {
    if (profileBusy || typeof api.resetAdaptiveProfile !== "function") return;
    setProfileBusy(true);
    setOverviewError(null);
    try {
      const next = await api.resetAdaptiveProfile();
      if (!mountedRef.current) return;
      applyAdaptiveProfileUpdate(next, "Reset Adaptive Profile overrides.");
    } catch (err) {
      if (!mountedRef.current) return;
      setOverviewError(
        err instanceof Error ? err.message : String(err ?? "Failed to reset Adaptive Profile")
      );
    } finally {
      if (mountedRef.current) {
        setProfileBusy(false);
      }
    }
  }, [applyAdaptiveProfileUpdate, profileBusy]);

  const handleToggleDomainPack = useCallback(
    (domain: InferredDomainProfile, current: AdaptiveUserProfile) => {
      const pinned = new Set(current.overrides.pinnedDomains);
      const muted = new Set(current.overrides.mutedDomains);
      if (domain.active && !domain.muted) {
        // Mute an active domain pack so its vocabulary stays off.
        pinned.delete(domain.id);
        muted.add(domain.id);
      } else {
        // Re-enable or pin an inactive/muted domain pack.
        muted.delete(domain.id);
        if (domain.confidence < 0.25) {
          pinned.add(domain.id);
        }
      }
      void handleUpdateAdaptiveOverrides({
        ...current.overrides,
        pinnedDomains: Array.from(pinned),
        mutedDomains: Array.from(muted),
      });
    },
    [handleUpdateAdaptiveOverrides]
  );

  const autoLearnVocab = draft.stt.autoLearnVocabulary ?? true;
  const voiceCollectionOn =
    (draft.stt.dataCollection?.mode ?? "localOnly") === "localOnly";
  const maxStorageMb = draft.stt.dataCollection?.maxStorageMb ?? 500;
  const personalization = overview?.personalization;
  const adaptiveProfile = overview?.adaptiveProfile ?? null;

  return (
    <div className="space-y-3">
      {/* Header / Local Footprint Summary */}
      <section className="rounded-xl border border-emerald-400/20 bg-gradient-to-br from-emerald-500/[0.08] via-slate-900/60 to-sky-500/[0.05] p-3">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5">
              <HardDrive className="h-3.5 w-3.5 text-emerald-300" />
              <h3 className="text-[12px] font-semibold text-slate-100">
                My Local Data &amp; Personal Model Hub
              </h3>
              <span className="inline-flex items-center gap-1 rounded-full border border-emerald-400/30 bg-emerald-500/15 px-1.5 py-0.5 text-[9.5px] font-medium text-emerald-200">
                <Lock className="h-2.5 w-2.5" />
                100% Local · Never Uploaded
              </span>
            </div>
            <p className="mt-1 text-[10px] leading-relaxed text-slate-300">
              Everything {BRAND.name} records stays strictly on your device. Inspect, search,
              or wipe any store below — and choose what trains your personal on-device
              speech &amp; vocabulary models.
            </p>
            {overview?.dataRootDir && (
              <p className="mt-1 truncate font-mono text-[9.5px] text-slate-400">
                {overview.dataRootDir}
              </p>
            )}
          </div>
          <div className="flex shrink-0 flex-col items-end gap-1.5">
            <div className="text-right">
              <div className="text-[9.5px] uppercase tracking-wider text-slate-400">
                Total On-Device
              </div>
              <div
                data-testid="mydata-total-footprint"
                className="font-mono text-[15px] font-semibold text-slate-100"
              >
                {overviewLoading && !overview
                  ? "…"
                  : formatBytes(overview?.totalBytes ?? 0)}
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                data-testid="mydata-open-data-explorer"
                onClick={() => void handleOpenDataExplorer("overview")}
                className="inline-flex items-center gap-1 rounded-md border border-sky-400/35 bg-sky-500/15 px-2.5 py-1 text-[10px] font-medium text-sky-100 transition hover:bg-sky-500/25"
              >
                <Database className="h-3 w-3" />
                Open Data Explorer
              </button>
              <button
                type="button"
                onClick={handleRefreshAll}
                disabled={overviewLoading}
                className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.05] px-2 py-1 text-[10px] text-slate-200 transition hover:bg-white/10 disabled:opacity-50"
                title="Refresh local storage stats and timeline"
              >
                <RefreshCw
                  className={`h-3 w-3 ${overviewLoading ? "animate-spin" : ""}`}
                />
                Refresh
              </button>
            </div>
          </div>
        </div>

        {actionBanner && (
          <div className="mt-2 flex items-center justify-between gap-2 rounded-lg border border-emerald-400/25 bg-emerald-500/10 px-2.5 py-1.5 text-[10px] text-emerald-200">
            <span className="inline-flex items-center gap-1.5">
              <Check className="h-3 w-3" />
              {actionBanner}
            </span>
            <button
              type="button"
              onClick={() => setActionBanner(null)}
              className="text-emerald-200/70 hover:text-emerald-100"
              aria-label="Dismiss message"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        )}

        {overviewError && (
          <div className="mt-2 rounded-lg border border-rose-400/30 bg-rose-500/10 px-2.5 py-1.5 text-[10px] text-rose-200">
            {overviewError}
          </div>
        )}
      </section>

      {/* Adaptive User Profile */}
      {adaptiveProfile && (
        <SettingCard
          title="Adaptive Profile"
          description="Learns your work domains, active projects, and speaking pace on-device so dictation vocabulary and turn timing fit how you work."
          icon={<Sparkles className="h-3.5 w-3.5 text-sky-300" />}
          right={
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={profileBusy}
                onClick={() => void handleRefreshAdaptiveProfile()}
                className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-200 transition hover:bg-white/10 disabled:opacity-50"
                title="Re-analyze local history to update your Adaptive Profile"
              >
                <RefreshCw
                  className={`h-3 w-3 ${profileBusy ? "animate-spin" : ""}`}
                />
                Re-analyze
              </button>
              <button
                type="button"
                disabled={profileBusy}
                onClick={() => void handleResetAdaptiveProfile()}
                className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-300 transition hover:border-rose-400/35 hover:text-rose-200 disabled:opacity-50"
                title="Reset custom domain overrides and re-analyze"
              >
                Reset
              </button>
            </div>
          }
        >
          <SettingRow
            settingId="data-adaptive-profile"
            highlighted={highlightedSettingId === "data-adaptive-profile"}
            title="Adapt vocabulary and turn timing from local history"
            description="Automatically activate matching domain vocabulary, project terms, and speaking pace adjustments."
            badge={
              adaptiveProfile.overrides.enabled ? (
                <span className="rounded-full border border-sky-400/30 bg-sky-500/15 px-1.5 py-0.5 text-[9px] font-medium text-sky-200">
                  Adaptive On
                </span>
              ) : (
                <span className="rounded-full border border-white/10 bg-white/[0.05] px-1.5 py-0.5 text-[9px] text-slate-400">
                  Paused
                </span>
              )
            }
          >
            <ToggleSwitch
              tone="sky"
              checked={adaptiveProfile.overrides.enabled}
              ariaLabel="Enable Adaptive Profile"
              onChange={(checked) =>
                void handleUpdateAdaptiveOverrides({
                  ...adaptiveProfile.overrides,
                  enabled: checked,
                })
              }
            />
          </SettingRow>

          <div data-testid="adaptive-profile-panel" className="space-y-2.5 py-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[9.5px] text-slate-400">
              <span>
                Analyzed {adaptiveProfile.analyzedUtterances.toLocaleString()} utterances ·{" "}
                {adaptiveProfile.analyzedActivities.toLocaleString()} activities ·{" "}
                {adaptiveProfile.analyzedFlags.toLocaleString()} flags
              </span>
              {adaptiveProfile.generatedAt && (
                <span title={formatFullDateTime(adaptiveProfile.generatedAt)}>
                  Updated {formatTimelineTime(adaptiveProfile.generatedAt)}
                </span>
              )}
            </div>

            {/* Inferred Domain Packs */}
            <div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] font-medium text-slate-300">
                  Inferred Work Domains
                </span>
                <span className="text-[9px] text-slate-500">
                  Click any domain to toggle its vocabulary pack
                </span>
              </div>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {adaptiveProfile.domains.map((domain) => {
                  const pct = Math.round(domain.confidence * 100);
                  const chipStyle = domain.muted
                    ? "border-white/10 bg-white/[0.02] text-slate-500 line-through"
                    : domain.active
                      ? "border-emerald-400/35 bg-emerald-500/15 text-emerald-100"
                      : "border-white/10 bg-white/[0.04] text-slate-300 hover:border-sky-400/30";
                  return (
                    <button
                      key={domain.id}
                      type="button"
                      disabled={profileBusy}
                      data-testid={`adaptive-domain-${domain.id}`}
                      onClick={() => handleToggleDomainPack(domain, adaptiveProfile)}
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-2 py-1 text-[10px] transition disabled:opacity-50 ${chipStyle}`}
                      title={
                        domain.evidence.length > 0
                          ? `Signals: ${domain.evidence.join(", ")}`
                          : `${domain.packTermCount} vocabulary terms`
                      }
                    >
                      <span className="font-medium">{domain.label}</span>
                      <span className="font-mono text-[9px] opacity-80">
                        {domain.pinned ? "Pinned" : `${pct}%`}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Active Workspace Projects & Scoped Vocabulary */}
            {adaptiveProfile.projects.length > 0 && (
              <div className="border-t border-white/[0.05] pt-2">
                <div className="text-[10px] font-medium text-slate-300">
                  Active Projects &amp; Scoped Vocabulary
                </div>
                <div className="mt-1.5 space-y-1.5">
                  {adaptiveProfile.projects.slice(0, 4).map((proj) => (
                    <div
                      key={proj.project}
                      className="rounded-lg border border-white/[0.06] bg-slate-950/55 px-2 py-1.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-[10px] font-medium text-slate-100">
                          {proj.project}
                        </span>
                        <span className="text-[9px] text-slate-400">
                          {proj.utteranceCount} voice · {proj.activityCount} views
                        </span>
                      </div>
                      {proj.topTerms.length > 0 && (
                        <div className="mt-1 flex flex-wrap gap-1">
                          {proj.topTerms.slice(0, 6).map((term) => (
                            <span
                              key={term}
                              className="rounded border border-sky-400/20 bg-sky-500/10 px-1.5 py-0.5 font-mono text-[9px] text-sky-200"
                            >
                              {term}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Speaking Cadence & App Workflow Habits */}
            <div className="grid grid-cols-1 gap-2 border-t border-white/[0.05] pt-2 sm:grid-cols-2">
              <div className="rounded-lg border border-white/[0.06] bg-slate-950/55 px-2.5 py-2">
                <div className="text-[9.5px] font-medium text-slate-400">
                  Speaking Pace &amp; Turn Timing
                </div>
                <div className="mt-1 flex items-baseline justify-between gap-2">
                  <span className="text-[11px] font-semibold text-slate-100">
                    {adaptiveProfile.cadence.styleLabel}
                  </span>
                  {adaptiveProfile.cadence.sampleCount > 0 && (
                    <span className="font-mono text-[10px] text-sky-300">
                      {Math.round(adaptiveProfile.cadence.estimatedWpm)} WPM
                    </span>
                  )}
                </div>
                <div className="mt-1 text-[9.5px] text-slate-400">
                  {adaptiveProfile.cadence.countdownBiasMs > 0
                    ? `+${adaptiveProfile.cadence.countdownBiasMs} ms extra pause room before auto-submit`
                    : adaptiveProfile.cadence.countdownBiasMs < 0
                      ? `${adaptiveProfile.cadence.countdownBiasMs} ms snappier auto-submit timing`
                      : "Standard auto-submit timing"}
                </div>
              </div>

              <div className="rounded-lg border border-white/[0.06] bg-slate-950/55 px-2.5 py-2">
                <div className="text-[9.5px] font-medium text-slate-400">
                  Top App Workflows
                </div>
                {adaptiveProfile.apps.length > 0 ? (
                  <div className="mt-1 space-y-1">
                    {adaptiveProfile.apps.slice(0, 3).map((app) => (
                      <div
                        key={app.appName}
                        className="flex items-center justify-between gap-2 text-[9.5px]"
                      >
                        <span className="truncate font-medium text-slate-200">
                          {app.appName}
                        </span>
                        <span className="shrink-0 rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[8.5px] text-slate-300">
                          {app.primaryMode}
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="mt-1 text-[9.5px] text-slate-500">
                    App habits appear after a few sessions.
                  </p>
                )}
              </div>
            </div>
          </div>
        </SettingCard>
      )}

      {/* Local Speech & Model Personalization */}
      <SettingCard
        title="Local Speech & Model Personalization"
        description="Use your own voice clips, terms, and transcript edits to personalize local speech recognition — zero cloud upload."
        icon={<Brain className="h-3.5 w-3.5 text-emerald-300" />}
        right={
          personalization?.datasetDir ? (
            <button
              type="button"
              onClick={() => void handleOpenDataExplorer("voice")}
              className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-200 transition hover:bg-white/10"
              title="Inspect local voice training dataset"
            >
              <Search className="h-3 w-3" />
              Dataset
            </button>
          ) : null
        }
      >
        <SettingRow
          settingId="data-personalization"
          highlighted={highlightedSettingId === "data-personalization"}
          title="Auto-learn personal vocabulary & corrections"
          description="Automatically adapt local speech recognition to your project terms, names, and manual fixes."
          badge={
            <span className="rounded-full border border-emerald-400/30 bg-emerald-500/15 px-1.5 py-0.5 text-[9px] font-medium text-emerald-200">
              Active
            </span>
          }
        >
          <ToggleSwitch
            tone="emerald"
            checked={autoLearnVocab}
            ariaLabel="Auto-learn personal vocabulary and corrections"
            onChange={(checked) =>
              commitDraft((prev) => ({
                ...prev,
                stt: {
                  ...prev.stt,
                  autoLearnVocabulary: checked,
                },
              }))
            }
          />
        </SettingRow>

        <SettingRow
          title="Save local voice clips for voice model personalization"
          description="Opt in to collect paired audio + transcripts locally so you can fine-tune a personal speech model on your own voice."
          badge={
            voiceCollectionOn ? (
              <span className="rounded-full border border-sky-400/30 bg-sky-500/15 px-1.5 py-0.5 text-[9px] font-medium text-sky-200">
                Collecting Locally
              </span>
            ) : (
              <span className="rounded-full border border-white/10 bg-white/[0.05] px-1.5 py-0.5 text-[9px] text-slate-400">
                Off
              </span>
            )
          }
        >
          <div className="flex items-center gap-2">
            <select
              title="Max local voice training dataset storage"
              aria-label="Max local voice training dataset storage"
              className="rounded-md border border-white/10 bg-slate-900 px-1.5 py-1 text-[10px] text-slate-300 focus:outline-none"
              value={String(maxStorageMb)}
              onChange={(e) =>
                commitDraft((prev) => ({
                  ...prev,
                  stt: {
                    ...prev.stt,
                    dataCollection: {
                      mode: prev.stt.dataCollection?.mode ?? "localOnly",
                      maxStorageMb: parseInt(e.target.value, 10) || 500,
                      speakerId: prev.stt.dataCollection?.speakerId ?? "",
                    },
                  },
                }))
              }
            >
              <option value="250">Cap 250 MB</option>
              <option value="500">Cap 500 MB</option>
              <option value="1000">Cap 1 GB</option>
            </select>
            <ToggleSwitch
              tone="sky"
              checked={voiceCollectionOn}
              ariaLabel="Save local voice training clips"
              onChange={(checked) =>
                commitDraft((prev) => ({
                  ...prev,
                  stt: {
                    ...prev.stt,
                    dataCollection: {
                      mode: checked ? "localOnly" : "off",
                      maxStorageMb: prev.stt.dataCollection?.maxStorageMb ?? 500,
                      speakerId: prev.stt.dataCollection?.speakerId ?? "",
                    },
                  },
                }))
              }
            />
          </div>
        </SettingRow>

        {/* Personalization Readiness Stats */}
        <div className="py-2.5">
          <div className="grid grid-cols-4 gap-1.5">
            <div className="rounded-lg border border-white/[0.07] bg-slate-950/60 px-2 py-1.5">
              <div className="text-[9px] text-slate-400">Voice Clips</div>
              <div
                data-testid="mydata-clip-count"
                className="font-mono text-[12px] font-semibold text-slate-100"
              >
                {personalization?.clipCount ?? 0}
              </div>
            </div>
            <div className="rounded-lg border border-white/[0.07] bg-slate-950/60 px-2 py-1.5">
              <div className="text-[9px] text-slate-400">Gold Fixes</div>
              <div
                data-testid="mydata-gold-count"
                className="font-mono text-[12px] font-semibold text-emerald-300"
              >
                {personalization?.goldCount ?? 0}
              </div>
            </div>
            <div className="rounded-lg border border-white/[0.07] bg-slate-950/60 px-2 py-1.5">
              <div className="text-[9px] text-slate-400">Speech Audio</div>
              <div className="font-mono text-[12px] font-semibold text-slate-100">
                {((personalization?.totalDurationSecs ?? 0) / 60).toFixed(1)}m
              </div>
            </div>
            <div className="rounded-lg border border-white/[0.07] bg-slate-950/60 px-2 py-1.5">
              <div className="text-[9px] text-slate-400">Learned Terms</div>
              <div
                data-testid="mydata-vocab-count"
                className="font-mono text-[12px] font-semibold text-sky-300"
              >
                {personalization?.learnedVocabCount ?? 0}
              </div>
            </div>
          </div>

          {/* Dedicated Sample-by-Sample Voice Training Inspector */}
          <div className="mt-2.5 flex items-center justify-between gap-2 rounded-lg border border-amber-400/20 bg-amber-500/[0.06] px-2.5 py-2">
            <div className="min-w-0">
              <div className="text-[10.5px] font-medium text-amber-100">
                Sample-by-Sample Training Audit
              </div>
              <div className="text-[9.5px] text-slate-400">
                Play back clips, inspect Parakeet word diffs, fix typos, or exclude noisy recordings before training.
              </div>
            </div>
            <button
              type="button"
              data-testid="mydata-open-voice-inspector"
              onClick={() => void handleOpenDataExplorer("voice")}
              className="shrink-0 inline-flex items-center gap-1.5 rounded-md border border-amber-400/40 bg-amber-500/20 px-2.5 py-1 text-[10px] font-medium text-amber-100 transition hover:bg-amber-500/30"
            >
              <Search className="h-3 w-3" />
              Inspect Samples
            </button>
          </div>

          {/* Learned Vocabulary Preview */}
          <div className="mt-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1 text-[10px] font-medium text-slate-300">
                <Sparkles className="h-3 w-3 text-sky-300" />
                Top Learned Vocabulary
              </span>
              {(personalization?.learnedVocabCount ?? 0) > 0 && (
                <button
                  type="button"
                  disabled={clearingId !== null}
                  onClick={() =>
                    void handleClearStore("learnedVocab", "learned vocabulary profile")
                  }
                  className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[9.5px] transition disabled:opacity-50 ${
                    confirmClearId === "learnedVocab"
                      ? "border-rose-400/50 bg-rose-500/25 text-rose-100"
                      : "border-white/10 bg-white/[0.04] text-slate-300 hover:border-rose-400/35 hover:text-rose-200"
                  }`}
                >
                  <Trash2 className="h-2.5 w-2.5" />
                  {clearingId === "learnedVocab"
                    ? "Clearing…"
                    : confirmClearId === "learnedVocab"
                      ? "Confirm Reset?"
                      : "Reset Learned Profile"}
                </button>
              )}
            </div>
            {personalization && personalization.topLearnedTerms.length > 0 ? (
              <div className="mt-1.5 flex flex-wrap gap-1">
                {personalization.topLearnedTerms.map((term) => (
                  <span
                    key={term}
                    className="rounded-md border border-sky-400/20 bg-sky-500/10 px-1.5 py-0.5 font-mono text-[9.5px] text-sky-200"
                  >
                    {term}
                  </span>
                ))}
              </div>
            ) : (
              <p className="mt-1 text-[10px] text-slate-500">
                No learned terms yet — rare names, code identifiers, and transcript edits
                appear here automatically.
              </p>
            )}
          </div>

          {/* Recent Corrections */}
          {personalization && personalization.recentCorrections.length > 0 && (
            <div className="mt-2.5 border-t border-white/[0.05] pt-2">
              <div className="text-[10px] font-medium text-slate-300">
                Recent Voice Corrections ({personalization.correctionCount})
              </div>
              <div className="mt-1 space-y-1">
                {personalization.recentCorrections.slice(0, 5).map((pair, idx) => (
                  <div
                    key={`${pair.timestamp}-${idx}`}
                    className="flex items-center justify-between gap-2 rounded-md border border-white/[0.06] bg-slate-950/50 px-2 py-1 text-[10px]"
                  >
                    <div className="flex min-w-0 items-center gap-1.5">
                      <span className="truncate text-slate-400 line-through">
                        {pair.heard}
                      </span>
                      <ArrowRight className="h-3 w-3 shrink-0 text-emerald-400" />
                      <span className="truncate font-medium text-emerald-200">
                        {pair.intended}
                      </span>
                    </div>
                    {pair.timestamp && (
                      <span
                        data-testid="mydata-correction-time"
                        title={formatFullDateTime(pair.timestamp)}
                        className="shrink-0 font-mono text-[9px] text-slate-500 tabular-nums"
                      >
                        {formatTimelineTime(pair.timestamp)}
                      </span>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </SettingCard>

      {/* Local Data Stores Breakdown */}
      <SettingCard
        title="Local Data Stores & Storage Control"
        description="Inspect exact disk usage for each store on this Mac and clear anything individually."
        icon={<Database className="h-3.5 w-3.5 text-sky-300" />}
      >
        <div
          data-setting-id="data-storage"
          className={
            highlightedSettingId === "data-storage"
              ? "-mx-2 rounded-lg bg-sky-500/12 px-2 ring-1 ring-sky-400/55"
              : ""
          }
        >
          {overviewLoading && !overview ? (
            <div className="flex items-center gap-2 py-4 text-[10.5px] text-slate-400">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Scanning local data stores…
            </div>
          ) : (
            (overview?.stores ?? []).map((store) => {
              const isConfirming = confirmClearId === store.id;
              const isClearing = clearingId === store.id;
              return (
                <div
                  key={store.id}
                  data-testid={`mydata-store-${store.id}`}
                  className="flex items-start justify-between gap-3 border-b border-white/[0.05] py-2.5 last:border-b-0"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-[11px] font-medium text-slate-100">
                        {store.label}
                      </span>
                      {store.usedForLocalTraining && (
                        <span className="rounded-full border border-emerald-400/30 bg-emerald-500/15 px-1.5 py-0.5 text-[9px] font-medium text-emerald-200">
                          Local Training
                        </span>
                      )}
                      <span className="rounded-full border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[9px] text-slate-400">
                        {store.retentionNote}
                      </span>
                    </div>
                    <p className="mt-0.5 text-[10px] leading-relaxed text-slate-400">
                      {store.description}
                    </p>
                    <div className="mt-1 flex flex-wrap items-center gap-2 text-[9.5px] text-slate-400">
                      <span className="font-mono text-slate-200">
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
                            data-testid={`mydata-store-updated-${store.id}`}
                            title={formatFullDateTime(store.lastUpdatedAt)}
                            className="font-mono text-slate-400 tabular-nums"
                          >
                            Updated {formatTimelineTime(store.lastUpdatedAt)}
                          </span>
                        </>
                      )}
                    </div>
                  </div>
                  <div className="flex shrink-0 items-center gap-1">
                    <button
                      type="button"
                      onClick={() =>
                        void handleOpenDataExplorer(
                          storeIdToExplorerSection(store.id)
                        )
                      }
                      className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-200 transition hover:bg-white/10"
                      title={`Inspect ${store.label} in Local Data Explorer`}
                    >
                      <Search className="h-3 w-3" />
                      Inspect
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleOpenPath(store.path)}
                      className="inline-flex items-center justify-center rounded-md border border-white/10 bg-white/[0.03] p-1 text-slate-400 transition hover:bg-white/10 hover:text-slate-200"
                      title={`Reveal raw folder: ${store.path}`}
                      aria-label={`Reveal ${store.label} folder`}
                    >
                      <FolderOpen className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      disabled={clearingId !== null}
                      onClick={() => void handleClearStore(store.id, store.label)}
                      className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[10px] transition disabled:opacity-50 ${
                        isConfirming
                          ? "border-rose-400/60 bg-rose-500/25 font-medium text-rose-100"
                          : "border-white/10 bg-white/[0.04] text-slate-300 hover:border-rose-400/35 hover:bg-rose-500/10 hover:text-rose-200"
                      }`}
                    >
                      <Trash2 className="h-3 w-3" />
                      {isClearing ? "Clearing…" : isConfirming ? "Confirm?" : "Clear"}
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </SettingCard>

      {/* Account-Gated Opt-In Trace Sharing & Scrubbed Export */}
      <Suspense fallback={null}>
        <LazySettled onSettled={scrollToHighlightedSetting}>
          <LazyAccountOptInCard
            draft={draft}
            commitDraft={commitDraft}
            onOpenPath={(p) => void handleOpenPath(p)}
            refreshSignal={refreshTick + accountPreviewTick}
          />
        </LazySettled>
      </Suspense>

      {/* Structured Work Episodes & Ordered Event Traces */}
      <Suspense fallback={null}>
        <LazySettled onSettled={scrollToHighlightedSetting}>
          <LazyWorkTracesViewer
            refreshSignal={refreshTick}
            onShareStateChanged={() => setAccountPreviewTick((t) => t + 1)}
          />
        </LazySettled>
      </Suspense>

      {/* Unified memory.db Friction Analytics & Table Explorer */}
      <Suspense fallback={null}>
        <LazySettled onSettled={scrollToHighlightedSetting}>
          <LazyMemoryDbInspector
            onOpenPath={(p) => void handleOpenPath(p)}
            refreshSignal={refreshTick}
          />
        </LazySettled>
      </Suspense>

      {/* Searchable Interaction & Data Timeline */}
      <SettingCard
        title="Interaction & Data Timeline"
        description="Browse and search recent dictations, Ask HUD prompts, transcripts, screen snapshots, and app switches stored on this Mac."
        icon={<Search className="h-3.5 w-3.5 text-sky-300" />}
      >
        <div
          data-setting-id="data-timeline"
          className={`space-y-2 py-2.5 ${
            highlightedSettingId === "data-timeline"
              ? "-mx-2 rounded-lg bg-sky-500/12 px-2 ring-1 ring-sky-400/55"
              : ""
          }`}
        >
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative min-w-[180px] flex-1">
              <Search className="pointer-events-none absolute left-2 top-1/2 h-3 w-3 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={timelineQuery}
                onChange={(e) => setTimelineQuery(e.target.value)}
                placeholder="Search local dictations, apps, transcripts…"
                aria-label="Search local data timeline"
                className="w-full rounded-lg border border-white/10 bg-slate-950/80 py-1 pl-7 pr-6 text-[10.5px] text-slate-100 placeholder:text-slate-500 focus:border-sky-400/50 focus:outline-none"
              />
              {timelineQuery && (
                <button
                  type="button"
                  onClick={() => setTimelineQuery("")}
                  aria-label="Clear timeline search"
                  className="absolute right-1.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-200"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-1">
              {TIMELINE_FILTERS.map((f) => {
                const active = timelineFilter === f.id;
                return (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setTimelineFilter(f.id)}
                    className={`rounded-md border px-2 py-0.5 text-[10px] transition ${
                      active
                        ? "border-sky-400/45 bg-sky-500/20 font-medium text-sky-100"
                        : "border-white/10 bg-white/[0.03] text-slate-300 hover:bg-white/[0.08]"
                    }`}
                  >
                    {f.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="max-h-[320px] space-y-1.5 overflow-y-auto pr-0.5">
            {timelineLoading ? (
              <div className="flex items-center gap-2 py-4 text-[10.5px] text-slate-400">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Loading local timeline…
              </div>
            ) : timeline.length === 0 ? (
              <div className="rounded-lg border border-dashed border-white/10 bg-slate-950/40 px-3 py-4 text-center text-[10.5px] text-slate-400">
                No matching local records found.
              </div>
            ) : (
              timeline.map((item) => {
                const badge = KIND_BADGES[item.kind] ?? KIND_BADGES.other;
                return (
                  <div
                    key={item.id}
                    data-testid="mydata-timeline-item"
                    className="rounded-lg border border-white/[0.06] bg-slate-950/55 px-2.5 py-2"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                        <span
                          className={`rounded-full border px-1.5 py-0.5 text-[9px] font-medium ${badge.cls}`}
                        >
                          {badge.label}
                        </span>
                        <span className="truncate text-[10.5px] font-medium text-slate-200">
                          {item.appName}
                        </span>
                        {item.subtitle && (
                          <span className="truncate text-[9.5px] text-slate-400">
                            · {item.subtitle}
                          </span>
                        )}
                        {item.trainingEligible && (
                          <span className="rounded-full border border-emerald-400/25 bg-emerald-500/10 px-1.5 py-0.5 text-[8.5px] text-emerald-300">
                            Training
                          </span>
                        )}
                      </div>
                      <span
                        title={formatFullDateTime(item.timestamp)}
                        className="shrink-0 font-mono text-[9px] text-slate-500 tabular-nums"
                      >
                        {formatTimelineTime(item.timestamp)}
                      </span>
                    </div>
                    {item.text && (
                      <p className="mt-1 select-text text-[10.5px] leading-relaxed text-slate-300 break-words">
                        {item.text}
                      </p>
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
