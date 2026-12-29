import { useCallback, useEffect, useRef, useState } from "react";
import { FolderOpen, Loader2, MousePointer2, Trash2 } from "lucide-react";
import { api } from "../lib/ipc";
import type {
  TrajectoryOutcome,
  TrajectoryRecorderStats,
  TrajectorySource,
} from "../types";
import { SettingCard } from "./controls";
import { formatBytes } from "./MyDataTab";

const OUTCOME_BADGES: Record<TrajectoryOutcome, { label: string; cls: string }> =
  {
    confirmed_success: {
      label: "Success",
      cls: "border-emerald-400/30 bg-emerald-500/15 text-emerald-200",
    },
    no_op: {
      label: "No-op",
      cls: "border-white/15 bg-white/[0.06] text-slate-300",
    },
    human_abort: {
      label: "Human abort",
      cls: "border-amber-400/35 bg-amber-500/15 text-amber-200",
    },
    human_correction: {
      label: "Corrected",
      cls: "border-sky-400/30 bg-sky-500/15 text-sky-200",
    },
    target_missing: {
      label: "Target missing",
      cls: "border-rose-400/30 bg-rose-500/15 text-rose-200",
    },
    ax_error: {
      label: "AX error",
      cls: "border-rose-400/35 bg-rose-500/15 text-rose-200",
    },
  };

const SOURCE_LABELS: Record<TrajectorySource, string> = {
  ghost_cursor_voice: "Voice",
  ghost_cursor_mcp: "MCP",
  passive_human: "Passive",
};

function formatEpisodeTime(iso: string): string {
  const parsed = Date.parse(iso);
  if (Number.isNaN(parsed)) return iso;
  try {
    return new Date(parsed).toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export interface TrajectoryAuditCardProps {
  highlighted?: boolean;
  refreshSignal: number;
  onOpenPath: (path: string) => void;
  onCleared?: () => void;
}

export function TrajectoryAuditCard({
  highlighted = false,
  refreshSignal,
  onOpenPath,
  onCleared,
}: TrajectoryAuditCardProps) {
  const [stats, setStats] = useState<TrajectoryRecorderStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [wiping, setWiping] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const reqIdRef = useRef(0);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const loadStats = useCallback(async () => {
    const reqId = ++reqIdRef.current;
    if (typeof api.getTrajectoryRecorderStats !== "function") {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const next = await api.getTrajectoryRecorderStats({ limit: 25 });
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setStats(next);
    } catch (err) {
      if (!mountedRef.current || reqId !== reqIdRef.current) return;
      setError(
        err instanceof Error
          ? err.message
          : String(err ?? "Failed to load trajectory stats")
      );
    } finally {
      if (mountedRef.current && reqId === reqIdRef.current) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadStats();
  }, [loadStats, refreshSignal]);

  const handleWipeAll = useCallback(async () => {
    if (wiping || typeof api.clearTrajectoryEpisodes !== "function") return;
    setWiping(true);
    setError(null);
    try {
      const next = await api.clearTrajectoryEpisodes();
      if (!mountedRef.current) return;
      reqIdRef.current += 1;
      setStats(next);
      onCleared?.();
    } catch (err) {
      if (!mountedRef.current) return;
      setError(
        err instanceof Error
          ? err.message
          : String(err ?? "Failed to wipe trajectories")
      );
    } finally {
      if (mountedRef.current) {
        setWiping(false);
      }
    }
  }, [wiping, onCleared]);

  if (
    typeof api.getTrajectoryRecorderStats !== "function" &&
    typeof api.clearTrajectoryEpisodes !== "function"
  ) {
    return null;
  }

  return (
    <SettingCard
      title="Ghost Cursor Trajectories"
      description="Privacy-gated local v1 action bundles (scrubbed AX snapshots, diffs, and optional window crops) stored strictly on this Mac."
      icon={<MousePointer2 className="h-3.5 w-3.5 text-emerald-300" />}
      right={
        <div className="flex items-center gap-1.5">
          <span className="rounded-full border border-emerald-400/25 bg-emerald-500/10 px-2 py-0.5 text-[9.5px] font-medium text-emerald-200">
            {stats?.enabled
              ? stats.axOnly
                ? "AX-only"
                : "AX + PNG"
              : "Off"}
          </span>
          {stats?.storageDir && (
            <button
              type="button"
              onClick={() => onOpenPath(stats.storageDir)}
              className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-200 transition hover:bg-white/10"
              title={`Open ${stats.storageDir}`}
            >
              <FolderOpen className="h-3 w-3" />
              Folder
            </button>
          )}
          <button
            type="button"
            disabled={wiping || (stats?.episodeCount ?? 0) === 0}
            onClick={() => void handleWipeAll()}
            aria-label="Wipe all trajectory episodes"
            className="inline-flex items-center gap-1 rounded-md border border-rose-400/35 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-40"
          >
            <Trash2 className="h-3 w-3" />
            {wiping ? "Wiping…" : "Wipe All"}
          </button>
        </div>
      }
    >
      <div
        data-setting-id="data-trajectories"
        data-testid="mydata-trajectories-section"
        className={`space-y-2.5 py-2.5 ${
          highlighted ? "-mx-2 rounded-lg bg-sky-500/12 px-2 ring-1 ring-sky-400/55" : ""
        }`}
      >
        {error && (
          <div className="rounded-lg border border-rose-400/30 bg-rose-500/10 px-2.5 py-1.5 text-[10px] text-rose-200">
            {error}
          </div>
        )}

        {loading && !stats ? (
          <div className="flex items-center gap-2 py-2 text-[10.5px] text-slate-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            Loading local trajectory stats…
          </div>
        ) : (
          <>
            <div className="grid grid-cols-4 gap-1.5">
              <div className="rounded-lg border border-white/[0.07] bg-slate-950/60 px-2 py-1.5">
                <div className="text-[9px] text-slate-400">Episodes</div>
                <div
                  data-testid="trajectory-episode-count"
                  className="font-mono text-[12px] font-semibold text-slate-100"
                >
                  {stats?.episodeCount ?? 0}
                </div>
              </div>
              <div className="rounded-lg border border-white/[0.07] bg-slate-950/60 px-2 py-1.5">
                <div className="text-[9px] text-slate-400">Disk Used</div>
                <div
                  data-testid="trajectory-total-bytes"
                  className="font-mono text-[12px] font-semibold text-slate-100"
                >
                  {formatBytes(stats?.totalBytes ?? 0)}
                </div>
              </div>
              <div className="rounded-lg border border-white/[0.07] bg-slate-950/60 px-2 py-1.5">
                <div className="text-[9px] text-slate-400">Success / Abort</div>
                <div className="font-mono text-[12px] font-semibold text-emerald-300">
                  {stats?.outcomes.confirmedSuccess ?? 0}
                  <span className="text-slate-500"> / </span>
                  <span className="text-amber-300">
                    {stats?.outcomes.humanAbort ?? 0}
                  </span>
                </div>
              </div>
              <div className="rounded-lg border border-white/[0.07] bg-slate-950/60 px-2 py-1.5">
                <div className="text-[9px] text-slate-400">PNG Crops</div>
                <div className="font-mono text-[12px] font-semibold text-sky-300">
                  {stats?.screenshotCount ?? 0}
                </div>
              </div>
            </div>

            {stats && stats.recentEpisodes.length > 0 ? (
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[10px] font-medium text-slate-300">
                  <span>Recent Episodes ({stats.recentEpisodes.length})</span>
                  <span className="font-mono text-[9.5px] text-slate-500">
                    {stats.retentionDays}d TTL · {stats.maxStorageMb} MB cap
                  </span>
                </div>
                <div className="max-h-56 space-y-1 overflow-y-auto pr-0.5">
                  {stats.recentEpisodes.map((ep) => {
                    const badge =
                      OUTCOME_BADGES[ep.outcome] ?? OUTCOME_BADGES.no_op;
                    return (
                      <div
                        key={ep.episodeId}
                        data-testid={`trajectory-episode-${ep.episodeId}`}
                        className="flex items-start justify-between gap-2 rounded-lg border border-white/[0.06] bg-slate-950/55 px-2.5 py-1.5"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="text-[10.5px] font-medium text-slate-100">
                              {ep.app}
                            </span>
                            <span
                              className={`rounded-full border px-1.5 py-0.5 text-[8.5px] font-medium ${badge.cls}`}
                            >
                              {badge.label}
                            </span>
                            <span className="rounded border border-white/10 bg-white/[0.04] px-1 py-0.5 text-[8.5px] text-slate-400">
                              {SOURCE_LABELS[ep.source] ?? ep.source}
                            </span>
                            <span className="text-[9px] text-slate-500">
                              {formatEpisodeTime(ep.ts)}
                            </span>
                          </div>
                          <p className="mt-0.5 truncate text-[10px] text-slate-300">
                            {ep.intent || ep.windowTitle || ep.episodeId}
                          </p>
                          <div className="mt-0.5 flex items-center gap-2 font-mono text-[9px] text-slate-500">
                            <span>
                              {ep.stepCount}{" "}
                              {ep.stepCount === 1 ? "step" : "steps"}
                            </span>
                            <span>·</span>
                            <span>{formatBytes(ep.sizeBytes)}</span>
                            <span>·</span>
                            <span>
                              {ep.hasScreenshots ? "AX + PNG" : "AX-only"}
                            </span>
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => onOpenPath(ep.bundleDir)}
                          className="inline-flex shrink-0 items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-1.5 py-1 text-[9.5px] text-slate-300 transition hover:bg-white/10"
                          title={`Open bundle ${ep.episodeId}`}
                        >
                          <FolderOpen className="h-3 w-3" />
                          Inspect
                        </button>
                      </div>
                    );
                  })}
                </div>
              </div>
            ) : (
              <p className="text-[10px] text-slate-500">
                No Ghost Cursor trajectories recorded yet. Enable Ghost Cursor
                and local trajectory recording under Agents &amp; MCP to capture
                clean v1 action bundles.
              </p>
            )}
          </>
        )}
      </div>
    </SettingCard>
  );
}
