import { useCallback, useEffect, useRef, useState } from "react";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  AlertTriangle,
  ArrowDownCircle,
  Check,
  ExternalLink,
  History,
  Loader2,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
} from "lucide-react";
import { api } from "../lib/ipc";
import type {
  AppReleaseInfo,
  AppSettings,
  UpdateChannel,
  UpdateCheckResult,
  UpdateProgressEvent,
  UpdaterSettings,
  UpdaterStatus,
} from "../types";
import {
  SegmentedControl,
  SettingCard,
  SettingRow,
  ToggleSwitch,
} from "./controls";

const DEFAULT_UPDATER_SETTINGS: UpdaterSettings = {
  channel: "stable",
  autoCheck: true,
  autoDownload: false,
  checkIntervalHours: 6,
  customEndpoint: null,
};

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const mb = bytes / (1024 * 1024);
  if (mb >= 1) return `${mb.toFixed(1)} MB`;
  const kb = bytes / 1024;
  return `${kb.toFixed(0)} KB`;
}

function formatDateShort(raw?: string | null): string | null {
  if (!raw) return null;
  const d = new Date(raw);
  if (Number.isNaN(d.getTime())) return raw;
  return d.toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

function channelBadgeStyle(channel: UpdateChannel): string {
  switch (channel) {
    case "nightly":
      return "border-purple-400/35 bg-purple-500/15 text-purple-200";
    case "beta":
      return "border-amber-400/35 bg-amber-500/15 text-amber-200";
    default:
      return "border-emerald-400/35 bg-emerald-500/15 text-emerald-200";
  }
}

interface UpdatesPanelProps {
  settings: AppSettings;
  onUpdateSettings: (patch: Partial<UpdaterSettings>) => void;
  autoCheckOnMount?: boolean;
}

export function UpdatesPanel({
  settings,
  onUpdateSettings,
  autoCheckOnMount = false,
}: UpdatesPanelProps) {
  const updaterCfg: UpdaterSettings = {
    ...DEFAULT_UPDATER_SETTINGS,
    ...(settings.updater ?? {}),
  };

  const [status, setStatus] = useState<UpdaterStatus | null>(null);
  const [checkResult, setCheckResult] = useState<UpdateCheckResult | null>(null);
  const [checking, setChecking] = useState(false);
  const [installingTag, setInstallingTag] = useState<string | null>(null);
  const [progress, setProgress] = useState<UpdateProgressEvent | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [releases, setReleases] = useState<AppReleaseInfo[]>([]);
  const [loadingReleases, setLoadingReleases] = useState(false);
  const [releasesError, setReleasesError] = useState<string | null>(null);
  const [includePrereleases, setIncludePrereleases] = useState(true);
  const [confirmTag, setConfirmTag] = useState<string | null>(null);
  const releasesReqRef = useRef(0);
  const statusReqRef = useRef(0);
  const checkReqRef = useRef(0);
  const mountedRef = useRef(true);
  const didMountInitRef = useRef(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const loadStatus = useCallback(async () => {
    const statusReq = ++statusReqRef.current;
    const checkReq = ++checkReqRef.current;
    try {
      const s = await api.getUpdaterStatus();
      if (!mountedRef.current) return;
      // Always apply the latest status response independently of concurrent checkForUpdates
      // calls so installed version, signing configuration, and restartRequired are never lost.
      if (statusReq === statusReqRef.current) {
        setStatus(s);
      }
      if (checkReq === checkReqRef.current && s.lastCheck) {
        setCheckResult(s.lastCheck);
      }
    } catch (err) {
      if (!mountedRef.current || checkReq !== checkReqRef.current) return;
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleCheck = useCallback(
    async (channelOverride?: UpdateChannel) => {
      const reqId = ++checkReqRef.current;
      setChecking(true);
      setError(null);
      try {
        const res = await api.checkForUpdates(
          channelOverride ?? updaterCfg.channel
        );
        if (!mountedRef.current || reqId !== checkReqRef.current) return;
        setCheckResult(res);
        const statusReq = ++statusReqRef.current;
        const latestStatus = await api.getUpdaterStatus();
        if (!mountedRef.current || statusReq !== statusReqRef.current) return;
        setStatus(latestStatus);
      } catch (err) {
        if (!mountedRef.current || reqId !== checkReqRef.current) return;
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (mountedRef.current && reqId === checkReqRef.current) {
          setChecking(false);
        }
      }
    },
    [updaterCfg.channel]
  );

  const loadReleases = useCallback(async (withPrereleases: boolean) => {
    const reqId = ++releasesReqRef.current;
    setLoadingReleases(true);
    setReleasesError(null);
    try {
      const list = await api.listAvailableReleases(withPrereleases);
      if (mountedRef.current && reqId === releasesReqRef.current) {
        setReleases(list);
      }
    } catch (err) {
      if (mountedRef.current && reqId === releasesReqRef.current) {
        setReleasesError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (mountedRef.current && reqId === releasesReqRef.current) {
        setLoadingReleases(false);
      }
    }
  }, []);

  useEffect(() => {
    if (didMountInitRef.current) return;
    didMountInitRef.current = true;
    void loadStatus();
    void loadReleases(includePrereleases);
    if (autoCheckOnMount) {
      void handleCheck();
    }
    // Intentionally run once on mount so toggling prereleases or switching channels
    // does not overwrite the checkbox filter or trigger duplicate update checks.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    let unlisten: (() => void) | null = null;
    let active = true;
    void api
      .onUpdateProgress((evt) => {
        if (!active) return;
        setProgress(evt);
        if (evt.phase === "error" && evt.message) {
          setError(evt.message);
        }
      })
      .then((fn) => {
        if (!active) {
          fn();
        } else {
          unlisten = fn;
        }
      })
      .catch(() => {});
    return () => {
      active = false;
      unlisten?.();
    };
  }, []);

  const handleInstall = async (targetTag?: string | null) => {
    setError(null);
    setConfirmTag(null);
    setProgress(null);
    setInstallingTag(targetTag ?? "latest");
    try {
      const nextStatus = await api.installUpdate({
        targetTag: targetTag ?? null,
        channel: updaterCfg.channel,
        restartAfter: true,
      });
      if (mountedRef.current) {
        setStatus(nextStatus);
      }
    } catch (err) {
      if (mountedRef.current) {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (mountedRef.current) {
        setInstallingTag(null);
        setProgress(null);
      }
    }
  };

  const handleChannelChange = (nextChannel: UpdateChannel) => {
    onUpdateSettings({ channel: nextChannel });
    void handleCheck(nextChannel);
  };

  const configured = status?.configured ?? checkResult?.configured ?? false;
  const currentVersion = status?.currentVersion ?? checkResult?.currentVersion ?? "0.1.0";
  const pct =
    progress?.totalBytes && progress.totalBytes > 0
      ? Math.min(100, Math.round((progress.downloadedBytes / progress.totalBytes) * 100))
      : null;

  return (
    <div className="space-y-3" data-testid="updates-panel">
      <SettingCard
        title="App Updates"
        description="Signed in-app updates via GitHub Releases. Local speech and AI models live outside the app bundle and are never redownloaded."
      >
        <SettingRow
          settingId="updates-check"
          title={`Installed Version: v${currentVersion}`}
          description={
            configured
              ? "Ed25519 signature verification active."
              : "Signing key not configured yet — run `pnpm updater:keygen` to enable signed updates."
          }
        >
          <div className="flex items-center gap-1.5">
            <span
              className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                configured
                  ? "border-emerald-400/35 bg-emerald-500/15 text-emerald-200"
                  : "border-amber-400/35 bg-amber-500/15 text-amber-200"
              }`}
            >
              {configured ? (
                <>
                  <ShieldCheck className="h-3 w-3" />
                  Signed
                </>
              ) : (
                <>
                  <AlertTriangle className="h-3 w-3" />
                  Key Unset
                </>
              )}
            </span>
            <button
              type="button"
              disabled={checking || installingTag !== null}
              onClick={() => void handleCheck()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-sky-400/35 bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-100 transition hover:bg-sky-500/25 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3 w-3 ${checking ? "animate-spin" : ""}`}
              />
              {checking ? "Checking…" : "Check for Updates"}
            </button>
          </div>
        </SettingRow>

        {checkResult?.updateAvailable && checkResult.latestVersion && (
          <div className="rounded-lg border border-emerald-400/30 bg-emerald-500/10 p-2.5 text-[11px]">
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="flex items-center gap-1.5 font-semibold text-emerald-100">
                  <ArrowDownCircle className="h-3.5 w-3.5 shrink-0 text-emerald-300" />
                  <span>
                    v{checkResult.latestVersion} is ready ({checkResult.channel})
                  </span>
                </div>
                {checkResult.publishedAt && (
                  <p className="mt-0.5 text-[10px] text-emerald-200/75">
                    Published {formatDateShort(checkResult.publishedAt)}
                  </p>
                )}
              </div>
              <button
                type="button"
                disabled={installingTag !== null || !configured}
                onClick={() => void handleInstall(null)}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-emerald-400/45 bg-emerald-500/25 px-3 py-1 text-[11px] font-semibold text-emerald-50 transition hover:bg-emerald-500/35 disabled:opacity-50"
              >
                {installingTag === "latest" ? (
                  <>
                    <Loader2 className="h-3 w-3 animate-spin" />
                    Installing…
                  </>
                ) : (
                  <>
                    <ArrowDownCircle className="h-3 w-3" />
                    Install &amp; Restart
                  </>
                )}
              </button>
            </div>
            {checkResult.releaseNotes && (
              <pre className="mt-2 max-h-28 overflow-y-auto whitespace-pre-wrap rounded border border-white/10 bg-black/25 p-2 font-sans text-[10.5px] leading-relaxed text-slate-200">
                {checkResult.releaseNotes}
              </pre>
            )}
          </div>
        )}

        {checkResult && !checkResult.updateAvailable && checkResult.statusMessage && (
          <div className="flex items-center gap-1.5 rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-2 text-[10.5px] text-slate-300">
            <Check className="h-3.5 w-3.5 shrink-0 text-emerald-300" />
            <span>{checkResult.statusMessage}</span>
          </div>
        )}

        {installingTag !== null && progress && (
          <div className="space-y-1 rounded-lg border border-sky-400/25 bg-sky-500/10 p-2.5 text-[10.5px] text-sky-100">
            <div className="flex items-center justify-between gap-2">
              <span className="capitalize">
                {progress.message ||
                  `${progress.phase}${progress.targetVersion ? ` v${progress.targetVersion}` : ""}…`}
              </span>
              {progress.phase === "downloading" && (
                <span className="font-mono text-[10px] text-sky-200">
                  {formatBytes(progress.downloadedBytes)}
                  {progress.totalBytes
                    ? ` / ${formatBytes(progress.totalBytes)}${pct !== null ? ` (${pct}%)` : ""}`
                    : ""}
                </span>
              )}
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full rounded-full bg-sky-400 transition-all"
                style={{ width: `${pct ?? (progress.phase === "ready" ? 100 : 35)}%` }}
              />
            </div>
          </div>
        )}

        {status?.restartRequired && (
          <div className="flex items-center justify-between gap-2 rounded-lg border border-amber-400/35 bg-amber-500/10 px-2.5 py-2 text-[11px] text-amber-100">
            <span>
              Update {status.pendingVersion ? `v${status.pendingVersion} ` : ""}installed.
              Restart to launch the new version.
            </span>
            <button
              type="button"
              onClick={() => void api.restartApp()}
              className="rounded-md border border-amber-400/45 bg-amber-500/25 px-2.5 py-1 text-[10.5px] font-semibold text-amber-50 hover:bg-amber-500/35"
            >
              Restart Now
            </button>
          </div>
        )}

        {error && (
          <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-2 text-[10.5px] text-rose-200 break-words">
            {error}
          </div>
        )}
      </SettingCard>

      <SettingCard
        title="Release Channel & Cadence"
        description="Choose how early you receive updates. Switching channels checks immediately."
      >
        <SettingRow
          settingId="updates-channel"
          title="Update Channel"
          description="Stable for tested releases, Beta for prereleases, Nightly for latest main builds."
        >
          <SegmentedControl<UpdateChannel>
            value={updaterCfg.channel}
            onChange={handleChannelChange}
            options={[
              { value: "stable", label: "Stable" },
              { value: "beta", label: "Beta" },
              { value: "nightly", label: "Nightly" },
            ]}
          />
        </SettingRow>

        <SettingRow
          settingId="updates-auto-check"
          title="Automatic Update Checks"
          description={`Quietly check for updates every ${updaterCfg.checkIntervalHours} hours (never interrupts active dictation or calls).`}
        >
          <ToggleSwitch
            checked={updaterCfg.autoCheck}
            onChange={(checked) => onUpdateSettings({ autoCheck: checked })}
            ariaLabel="Automatic update checks"
          />
        </SettingRow>
      </SettingCard>

      <SettingCard
        title="Switch Version / Rollback"
        description="Install any signed GitHub Release directly — try a newer beta or roll back to an earlier release in one click."
      >
        <div className="flex items-center justify-between gap-2">
          <label className="inline-flex items-center gap-2 text-[10.5px] text-slate-300">
            <input
              type="checkbox"
              checked={includePrereleases}
              onChange={(e) => {
                const next = e.target.checked;
                setIncludePrereleases(next);
                void loadReleases(next);
              }}
              className="rounded border-white/20 bg-white/5 accent-sky-400"
            />
            Show Beta &amp; Nightly prereleases
          </label>
          <button
            type="button"
            disabled={loadingReleases}
            onClick={() => void loadReleases(includePrereleases)}
            className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-300 transition hover:bg-white/10 disabled:opacity-50"
          >
            <RefreshCw
              className={`h-3 w-3 ${loadingReleases ? "animate-spin" : ""}`}
            />
            Refresh
          </button>
        </div>

        {releasesError && (
          <div className="rounded-lg border border-rose-500/25 bg-rose-500/10 px-2.5 py-2 text-[10.5px] text-rose-200">
            {releasesError}
          </div>
        )}

        {!loadingReleases && !releasesError && releases.length === 0 && (
          <div className="flex items-center gap-2 rounded-lg border border-white/10 bg-white/[0.02] px-3 py-2.5 text-[10.5px] text-slate-400">
            <History className="h-3.5 w-3.5 shrink-0 text-slate-500" />
            <span>
              No published GitHub Releases found yet. Push a git tag (e.g.{" "}
              <code className="text-slate-200">v0.2.0</code>) to publish your first signed release.
            </span>
          </div>
        )}

        {releases.length > 0 && (
          <div className="max-h-64 space-y-1.5 overflow-y-auto pr-0.5">
            {releases.map((rel) => {
              const isBusy = installingTag === rel.tag;
              const confirming = confirmTag === rel.tag;
              return (
                <div
                  key={rel.tag}
                  className={`rounded-lg border px-2.5 py-2 text-[11px] transition ${
                    rel.isCurrent
                      ? "border-sky-400/35 bg-sky-500/10"
                      : "border-white/10 bg-white/[0.025]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                      <span className="font-mono font-semibold text-slate-100">
                        {rel.tag}
                      </span>
                      <span
                        className={`rounded-full border px-1.5 py-0.5 text-[9.5px] font-medium capitalize ${channelBadgeStyle(rel.channel)}`}
                      >
                        {rel.channel}
                      </span>
                      {rel.isCurrent && (
                        <span className="rounded-full border border-sky-400/40 bg-sky-500/20 px-1.5 py-0.5 text-[9.5px] font-semibold text-sky-100">
                          Current
                        </span>
                      )}
                      {rel.publishedAt && (
                        <span className="text-[10px] text-slate-400">
                          {formatDateShort(rel.publishedAt)}
                        </span>
                      )}
                    </div>

                    <div className="flex shrink-0 items-center gap-1.5">
                      {!rel.isCurrent && rel.hasUpdaterManifest && configured && (
                        confirming ? (
                          <div className="flex items-center gap-1">
                            <button
                              type="button"
                              disabled={installingTag !== null}
                              onClick={() => void handleInstall(rel.tag)}
                              className="rounded-md border border-emerald-400/45 bg-emerald-500/25 px-2 py-0.5 text-[10px] font-semibold text-emerald-50 hover:bg-emerald-500/35"
                            >
                              Confirm &amp; Restart
                            </button>
                            <button
                              type="button"
                              onClick={() => setConfirmTag(null)}
                              className="rounded-md border border-white/10 bg-white/5 px-1.5 py-0.5 text-[10px] text-slate-300 hover:bg-white/10"
                            >
                              Cancel
                            </button>
                          </div>
                        ) : (
                          <button
                            type="button"
                            disabled={installingTag !== null}
                            onClick={() => setConfirmTag(rel.tag)}
                            className="inline-flex items-center gap-1 rounded-md border border-white/15 bg-white/[0.06] px-2 py-0.5 text-[10px] font-medium text-slate-100 transition hover:border-sky-400/40 hover:bg-sky-500/15 disabled:opacity-50"
                          >
                            {isBusy ? (
                              <>
                                <Loader2 className="h-2.5 w-2.5 animate-spin" />
                                Switching…
                              </>
                            ) : (
                              <>
                                <RotateCcw className="h-2.5 w-2.5" />
                                Switch
                              </>
                            )}
                          </button>
                        )
                      )}
                      {!rel.isCurrent && !rel.hasUpdaterManifest && (
                        <span className="text-[9.5px] text-slate-500">
                          No signed bundle
                        </span>
                      )}
                      {rel.htmlUrl && rel.htmlUrl.startsWith("https://") && (
                        <a
                          href={rel.htmlUrl}
                          rel="noopener noreferrer"
                          title="View release notes on GitHub"
                          onClick={(e) => {
                            e.preventDefault();
                            try {
                              const parsed = new URL(rel.htmlUrl!);
                              if (parsed.protocol === "https:") {
                                void openUrl(parsed.toString()).catch(() => {});
                              }
                            } catch {
                              // Ignore malformed external URL
                            }
                          }}
                          className="rounded p-1 text-slate-400 transition hover:bg-white/10 hover:text-slate-100"
                        >
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                    </div>
                  </div>
                  {rel.notes && (
                    <p className="mt-1 line-clamp-2 text-[10px] leading-snug text-slate-400">
                      {rel.notes}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </SettingCard>
    </div>
  );
}
