import { useCallback, useEffect, useRef, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Download,
  FolderOpen,
  Loader2,
  Lock,
  LogOut,
  ShieldCheck,
  UserCheck,
  UserPlus,
} from "lucide-react";
import { DEFAULT_TRACE_SHARING } from "../lib/defaultSettings";
import { api } from "../lib/ipc";
import type {
  AccountAuthProvider,
  AppSettings,
  CloudConsentPurpose,
  TraceExportPreview,
  TraceExportResult,
  TraceSharingConfig,
} from "../types";
import { SettingCard, SettingRow, ToggleSwitch } from "./controls";

interface AccountOptInCardProps {
  draft: AppSettings;
  commitDraft: (updater: (prev: AppSettings) => AppSettings) => void;
  onOpenPath: (path: string) => void;
  refreshSignal: number;
}

const PROVIDER_LABELS: Record<AccountAuthProvider, string> = {
  google: "Google",
  github: "GitHub",
  custom: "Custom",
};

const PURPOSE_LABELS: Record<CloudConsentPurpose, string> = {
  cloudSync: "Cloud Sync",
  productAnalytics: "Product Analytics",
  modelTraining: "Model Training",
};

function activePurposesFor(
  cfg: TraceSharingConfig,
  isSignedIn: boolean
): CloudConsentPurpose[] {
  if (!isSignedIn) return [];
  const purposes: CloudConsentPurpose[] = [];
  if (cfg.cloudSync) purposes.push("cloudSync");
  if (cfg.productAnalytics) purposes.push("productAnalytics");
  if (cfg.modelTraining) purposes.push("modelTraining");
  return purposes;
}

export function AccountOptInCard({
  draft,
  commitDraft,
  onOpenPath,
  refreshSignal,
}: AccountOptInCardProps) {
  const account = draft.account ?? null;
  const isSignedIn = Boolean(account?.userId?.trim());
  const traceSharing: TraceSharingConfig = {
    ...DEFAULT_TRACE_SHARING,
    ...(draft.traceSharing ?? {}),
  };
  const activePurposes = activePurposesFor(traceSharing, isSignedIn);
  const effectiveOptIn = isSignedIn && activePurposes.length > 0;

  const [provider, setProvider] = useState<AccountAuthProvider>("google");
  const [emailInput, setEmailInput] = useState("");
  const [nameInput, setNameInput] = useState("");
  const [authBusy, setAuthBusy] = useState(false);
  const [configBusy, setConfigBusy] = useState(false);
  const [exportBusy, setExportBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [preview, setPreview] = useState<TraceExportPreview | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [showPreviewDrawer, setShowPreviewDrawer] = useState(false);
  const [lastExportResult, setLastExportResult] =
    useState<TraceExportResult | null>(null);
  const previewReqRef = useRef(0);

  const loadPreview = useCallback(async () => {
    if (typeof api.previewMyDataTraceExport !== "function") return;
    const reqId = ++previewReqRef.current;
    setPreviewLoading(true);
    try {
      const next = await api.previewMyDataTraceExport();
      if (reqId === previewReqRef.current) {
        setPreview(next);
      }
    } catch (err) {
      if (reqId === previewReqRef.current) {
        setError(
          err instanceof Error
            ? err.message
            : String(err ?? "Failed to preview trace export")
        );
      }
    } finally {
      if (reqId === previewReqRef.current) {
        setPreviewLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadPreview();
  }, [
    loadPreview,
    refreshSignal,
    account?.userId,
    traceSharing.optInEnabled,
    traceSharing.cloudSync,
    traceSharing.productAnalytics,
    traceSharing.modelTraining,
    traceSharing.policyVersion,
    traceSharing.consentedAt,
    traceSharing.includeDictationText,
    traceSharing.scrubPiiAndPaths,
  ]);

  const handleConnect = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault();
      if (typeof api.connectTraceAccount !== "function") return;
      setAuthBusy(true);
      setError(null);
      try {
        const updated = await api.connectTraceAccount({
          provider,
          email: emailInput.trim() || null,
          displayName: nameInput.trim() || null,
        });
        commitDraft((prev) => ({
          ...prev,
          account: updated.account ?? prev.account,
          traceSharing: updated.traceSharing ?? prev.traceSharing,
        }));
        setEmailInput("");
        setNameInput("");
        await loadPreview();
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : String(err ?? "Failed to connect account")
        );
      } finally {
        setAuthBusy(false);
      }
    },
    [commitDraft, emailInput, loadPreview, nameInput, provider]
  );

  const handleDisconnect = useCallback(async () => {
    if (typeof api.disconnectTraceAccount !== "function") return;
    setAuthBusy(true);
    setError(null);
    try {
      const updated = await api.disconnectTraceAccount();
      commitDraft((prev) => ({
        ...prev,
        account: null,
        traceSharing: updated.traceSharing ?? {
          ...traceSharing,
          optInEnabled: false,
          cloudSync: false,
          productAnalytics: false,
          modelTraining: false,
          policyVersion: null,
          consentedAt: null,
          consentedAtMs: null,
        },
      }));
      setLastExportResult(null);
      await loadPreview();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : String(err ?? "Failed to disconnect account")
      );
    } finally {
      setAuthBusy(false);
    }
  }, [commitDraft, loadPreview, traceSharing]);

  const updateTraceSharing = useCallback(
    async (patch: Partial<TraceSharingConfig>) => {
      if (typeof api.setTraceSharingConfig !== "function") return;
      const merged: TraceSharingConfig = {
        ...traceSharing,
        ...patch,
      };
      const hasAnyPurpose =
        merged.cloudSync || merged.productAnalytics || merged.modelTraining;
      const next: TraceSharingConfig = {
        ...merged,
        optInEnabled: hasAnyPurpose,
      };
      setConfigBusy(true);
      setError(null);
      try {
        const updated = await api.setTraceSharingConfig(next);
        commitDraft((prev) => ({
          ...prev,
          traceSharing: updated.traceSharing ?? next,
        }));
        await loadPreview();
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : String(err ?? "Failed to update trace sharing preferences")
        );
      } finally {
        setConfigBusy(false);
      }
    },
    [commitDraft, loadPreview, traceSharing]
  );

  const handleExport = useCallback(async () => {
    if (typeof api.exportMyDataWorkTraces !== "function") return;
    setExportBusy(true);
    setError(null);
    try {
      const res = await api.exportMyDataWorkTraces();
      setLastExportResult(res);
      commitDraft((prev) => ({
        ...prev,
        traceSharing: {
          ...DEFAULT_TRACE_SHARING,
          ...(prev.traceSharing ?? {}),
          lastExportedAtMs: res.manifest.exportedAtMs,
        },
      }));
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : String(err ?? "Failed to export work traces")
      );
    } finally {
      setExportBusy(false);
    }
  }, [commitDraft]);

  if (
    typeof api.connectTraceAccount !== "function" &&
    typeof api.previewMyDataTraceExport !== "function"
  ) {
    return null;
  }

  const approvedCount = preview?.approvedEpisodeCount ?? 0;
  const totalEvents = preview?.totalEventCount ?? 0;
  const redactionCount = preview?.redactionCount ?? 0;
  const canExport = effectiveOptIn && approvedCount > 0 && !exportBusy;

  return (
    <div data-testid="account-opt-in-card" data-setting-id="cloud-consent">
      <SettingCard
        title="Account & Granular Cloud Consent"
        description="Every purpose is default-off and strictly gated behind a connected account userId. Exported records stamp { policyVersion, consentedPurposes, consentedAt } so sync-only data is never used for training."
        icon={<ShieldCheck className="h-3.5 w-3.5 text-emerald-300" />}
        right={
          isSignedIn ? (
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-400/35 bg-emerald-500/15 px-2 py-0.5 text-[9.5px] font-medium text-emerald-200">
              <UserCheck className="h-2.5 w-2.5" />
              {PROVIDER_LABELS[account!.provider] ?? account!.provider}
            </span>
          ) : (
            <span className="rounded-full border border-white/10 bg-white/[0.04] px-2 py-0.5 text-[9.5px] text-slate-400">
              Not signed in
            </span>
          )
        }
      >
        <div className="space-y-3 py-2.5">
          {/* Account connection / identity strip */}
          {isSignedIn && account ? (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-emerald-400/25 bg-emerald-500/[0.06] px-2.5 py-2">
              <div className="min-w-0 space-y-0.5">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] font-medium text-slate-100">
                    {account.displayName || account.email || "Connected Account"}
                  </span>
                  {account.displayName && account.email && (
                    <span className="text-[10px] text-slate-400">
                      ({account.email})
                    </span>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-1.5 text-[9.5px] text-slate-400">
                  <span>Trace User ID:</span>
                  <code
                    data-testid="connected-user-id"
                    className="rounded border border-white/10 bg-black/30 px-1.5 py-0.5 font-mono text-[9.5px] text-emerald-200 select-text"
                  >
                    {account.userId}
                  </code>
                </div>
              </div>
              <button
                type="button"
                disabled={authBusy}
                onClick={() => void handleDisconnect()}
                className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.05] px-2 py-1 text-[10px] text-slate-300 transition hover:border-rose-400/35 hover:bg-rose-500/15 hover:text-rose-200 disabled:opacity-40"
              >
                <LogOut className="h-3 w-3" />
                Sign Out
              </button>
            </div>
          ) : (
            <form
              onSubmit={(e) => void handleConnect(e)}
              className="space-y-2 rounded-lg border border-white/[0.07] bg-slate-950/60 p-2.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                <span className="text-[10.5px] font-medium text-slate-200">
                  Connect an account to unlock opt-in sharing
                </span>
                <div className="flex items-center gap-1">
                  {(["google", "github", "custom"] as const).map((p) => (
                    <button
                      key={p}
                      type="button"
                      onClick={() => setProvider(p)}
                      className={`rounded border px-1.5 py-0.5 text-[9px] transition ${
                        provider === p
                          ? "border-sky-400/45 bg-sky-500/20 font-medium text-sky-100"
                          : "border-white/10 bg-white/[0.03] text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {PROVIDER_LABELS[p]}
                    </button>
                  ))}
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <input
                  type="email"
                  required
                  value={emailInput}
                  onChange={(e) => setEmailInput(e.target.value)}
                  placeholder="you@gmail.com"
                  aria-label="Account email"
                  className="min-w-[170px] flex-1 rounded-md border border-white/10 bg-slate-900/90 px-2.5 py-1 text-[10.5px] text-slate-100 placeholder:text-slate-500 focus:border-emerald-400/50 focus:outline-none"
                />
                <input
                  type="text"
                  value={nameInput}
                  onChange={(e) => setNameInput(e.target.value)}
                  placeholder="Name (optional)"
                  aria-label="Account display name"
                  className="w-[130px] rounded-md border border-white/10 bg-slate-900/90 px-2.5 py-1 text-[10.5px] text-slate-100 placeholder:text-slate-500 focus:border-emerald-400/50 focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={authBusy || !emailInput.trim()}
                  className="inline-flex items-center gap-1 rounded-md border border-emerald-400/40 bg-emerald-500/20 px-2.5 py-1 text-[10px] font-medium text-emerald-100 transition hover:bg-emerald-500/30 disabled:opacity-40"
                >
                  {authBusy ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <UserPlus className="h-3 w-3" />
                  )}
                  Connect {PROVIDER_LABELS[provider]}
                </button>
              </div>
              <p className="text-[9.5px] leading-relaxed text-slate-400">
                Generates a deterministic opaque <code className="font-mono text-slate-300">userId</code>{" "}
                for your account (compatible with Google OAuth{" "}
                <code className="font-mono text-slate-300">sub</code> once cloud sync is enabled).
                Your email stays local and is never written into exported trace rows.
              </p>
            </form>
          )}

          {/* Granular, default-off purpose consent switches */}
          <div className="divide-y divide-white/[0.06] rounded-lg border border-white/[0.06] bg-slate-950/45 px-2.5">
            <SettingRow
              title="Cloud Sync (non-biometric data only)"
              description={
                isSignedIn
                  ? "Opt in to sync settings, notes, and approved traces across devices. Sync-only data is never eligible for model training."
                  : "Requires a connected account above before Cloud Sync can be enabled."
              }
            >
              <ToggleSwitch
                checked={isSignedIn && traceSharing.cloudSync}
                disabled={!isSignedIn || configBusy}
                tone="emerald"
                ariaLabel="Opt in to Cloud Sync"
                onChange={(next) =>
                  void updateTraceSharing({ cloudSync: next })
                }
              />
            </SettingRow>

            <SettingRow
              title="Product Analytics"
              description={
                isSignedIn
                  ? "Opt in to share scrubbed usage, workflow, and time-spent analytics to help understand how people work and improve Bugle."
                  : "Requires a connected account above before Product Analytics can be enabled."
              }
            >
              <ToggleSwitch
                checked={isSignedIn && traceSharing.productAnalytics}
                disabled={!isSignedIn || configBusy}
                tone="emerald"
                ariaLabel="Opt in to Product Analytics"
                onChange={(next) =>
                  void updateTraceSharing({ productAnalytics: next })
                }
              />
            </SettingRow>

            <SettingRow
              title="Model Training"
              description={
                isSignedIn
                  ? "Opt in to contribute scrubbed, explicitly approved work traces to train & evaluate models."
                  : "Requires a connected account above before Model Training can be enabled."
              }
            >
              <ToggleSwitch
                checked={isSignedIn && traceSharing.modelTraining}
                disabled={!isSignedIn || configBusy}
                tone="emerald"
                ariaLabel="Opt in to Model Training"
                onChange={(next) =>
                  void updateTraceSharing({ modelTraining: next })
                }
              />
            </SettingRow>

            <SettingRow
              title="Scrub secrets, emails, IPs & home paths"
              description="Redacts API keys, tokens, emails, IPs, and replaces /Users/<name> with ~ before export."
            >
              <ToggleSwitch
                checked={traceSharing.scrubPiiAndPaths}
                disabled={configBusy}
                tone="sky"
                ariaLabel="Scrub secrets, emails, IPs and home paths"
                onChange={(next) =>
                  void updateTraceSharing({ scrubPiiAndPaths: next })
                }
              />
            </SettingRow>

            <SettingRow
              title="Include scrubbed dictation & Ask text"
              description="Turn off to export structure-only workflow traces (app sequence, project, timing, URL domains)."
            >
              <ToggleSwitch
                checked={traceSharing.includeDictationText}
                disabled={configBusy}
                tone="sky"
                ariaLabel="Include scrubbed dictation and Ask text"
                onChange={(next) =>
                  void updateTraceSharing({ includeDictationText: next })
                }
              />
            </SettingRow>
          </div>

          {/* Active versioned consent stamp summary */}
          {effectiveOptIn && (
            <div
              data-testid="consent-stamp-summary"
              className="flex flex-wrap items-center gap-1.5 rounded-lg border border-emerald-400/20 bg-emerald-500/[0.05] px-2.5 py-1.5 text-[9.5px] text-slate-300"
            >
              <span className="font-medium text-emerald-200">
                Consent Stamp:
              </span>
              <code className="rounded border border-white/10 bg-black/30 px-1.5 py-0.5 font-mono text-[9px] text-slate-200">
                policy {traceSharing.policyVersion ?? preview?.consent?.policyVersion ?? "2026-12-30"}
              </code>
              {activePurposes.map((purpose) => (
                <span
                  key={purpose}
                  className="rounded border border-emerald-400/30 bg-emerald-500/15 px-1.5 py-0.5 text-[9px] font-medium text-emerald-100"
                >
                  {PURPOSE_LABELS[purpose]}
                </span>
              ))}
              {(traceSharing.consentedAt ?? preview?.consent?.consentedAt) && (
                <span className="text-slate-400">
                  · granted{" "}
                  <code className="font-mono text-[9px] text-slate-300">
                    {traceSharing.consentedAt ?? preview?.consent?.consentedAt}
                  </code>
                </span>
              )}
            </div>
          )}

          {/* Hard local-only biometric guarantee */}
          <div
            data-testid="biometric-local-only-badge"
            className="flex items-start gap-2 rounded-lg border border-sky-400/20 bg-sky-500/[0.05] px-2.5 py-2 text-[9.5px] leading-relaxed text-slate-300"
          >
            <Lock className="mt-0.5 h-3.5 w-3.5 shrink-0 text-sky-300" />
            <div>
              <span className="font-medium text-sky-200">
                Voiceprints stay strictly on-device — even with Cloud Sync enabled.
              </span>{" "}
              Your Owner Voice Lock 192-D speaker embedding (
              <code className="font-mono text-slate-200">voiceprints.json</code>) is permanently
              excluded from trace exports and any cloud sync tier.
            </div>
          </div>

          {error && (
            <div className="rounded-lg border border-rose-400/30 bg-rose-500/10 px-2.5 py-1.5 text-[10px] text-rose-200">
              {error}
            </div>
          )}

          {/* Live approved trace readiness & export controls */}
          <div className="space-y-2 rounded-lg border border-white/[0.06] bg-slate-950/55 p-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2 text-[10px]">
                <span className="text-slate-400">Ready to export:</span>
                <span
                  data-testid="export-approved-count"
                  className="rounded border border-emerald-400/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9.5px] text-emerald-200"
                >
                  {approvedCount}{" "}
                  {approvedCount === 1 ? "approved episode" : "approved episodes"}
                </span>
                <span className="rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 font-mono text-[9.5px] text-slate-300">
                  {totalEvents} steps
                </span>
                <span
                  data-testid="export-redaction-count"
                  className="rounded border border-amber-400/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[9.5px] text-amber-200"
                >
                  {redactionCount} redactions
                </span>
                {previewLoading && (
                  <Loader2 className="h-3 w-3 animate-spin text-slate-400" />
                )}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setShowPreviewDrawer((v) => !v)}
                  className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-200 transition hover:bg-white/10"
                >
                  {showPreviewDrawer ? (
                    <ChevronDown className="h-3 w-3" />
                  ) : (
                    <ChevronRight className="h-3 w-3" />
                  )}
                  Preview Redactions
                </button>
                <button
                  type="button"
                  disabled={!canExport}
                  onClick={() => void handleExport()}
                  className="inline-flex items-center gap-1 rounded-md border border-emerald-400/40 bg-emerald-500/20 px-2.5 py-1 text-[10px] font-medium text-emerald-100 transition hover:bg-emerald-500/30 disabled:opacity-40"
                  title={
                    !isSignedIn
                      ? "Connect an account first"
                      : !effectiveOptIn
                        ? "Enable at least one consent purpose (Cloud Sync, Product Analytics, or Model Training) first"
                        : approvedCount === 0
                          ? "Approve at least one episode in Work Traces below"
                          : "Export scrubbed approved episodes as a consent-stamped JSONL bundle"
                  }
                >
                  {exportBusy ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <Download className="h-3 w-3" />
                  )}
                  Export Scrubbed Bundle
                </button>
              </div>
            </div>

            {lastExportResult && (
              <div
                data-testid="export-success-banner"
                className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-emerald-400/30 bg-emerald-500/10 px-2.5 py-1.5 text-[10px] text-emerald-100"
              >
                <div className="flex items-center gap-1.5">
                  <Check className="h-3.5 w-3.5 shrink-0 text-emerald-300" />
                  <span>
                    Exported{" "}
                    <strong>{lastExportResult.manifest.episodeCount}</strong>{" "}
                    episode(s) ({lastExportResult.manifest.redactionCount}{" "}
                    redactions) for{" "}
                    <code className="font-mono">
                      {lastExportResult.manifest.userId}
                    </code>
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => onOpenPath(lastExportResult.exportDir)}
                  className="inline-flex items-center gap-1 rounded border border-emerald-400/40 bg-emerald-500/20 px-2 py-0.5 text-[9.5px] font-medium text-emerald-100 transition hover:bg-emerald-500/30"
                >
                  <FolderOpen className="h-2.5 w-2.5" />
                  Open Export
                </button>
              </div>
            )}

            {showPreviewDrawer && (
              <div
                data-testid="export-redaction-preview"
                className="space-y-2 border-t border-white/[0.06] pt-2"
              >
                {preview?.redactionSamples &&
                preview.redactionSamples.length > 0 ? (
                  <div className="space-y-1">
                    <div className="text-[9.5px] font-medium text-slate-300">
                      Sample Redactions (before → after)
                    </div>
                    {preview.redactionSamples.map((s, idx) => (
                      <div
                        key={`${s.episodeId}-${idx}`}
                        className="rounded border border-white/[0.06] bg-black/30 px-2 py-1 font-mono text-[9px] space-y-0.5"
                      >
                        <div className="text-slate-400">
                          {s.field}
                          {s.eventSeq ? ` (#${s.eventSeq})` : ""}
                        </div>
                        <div className="text-rose-300/80 line-through break-all">
                          {s.before}
                        </div>
                        <div className="text-emerald-200 break-all">
                          {s.after}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-[10px] text-slate-400">
                    {approvedCount === 0
                      ? "Approve an episode in Work Traces below to preview scrubbed export output."
                      : "No sensitive tokens, emails, or home paths detected in your approved episodes."}
                  </div>
                )}

                {preview?.sampleJsonlLine && (
                  <div className="space-y-1">
                    <div className="text-[9.5px] font-medium text-slate-300">
                      Sample Export Record (episodes.jsonl · schemaVersion 2)
                    </div>
                    <pre className="max-h-[150px] overflow-auto rounded-md border border-white/[0.06] bg-slate-950/90 p-2 font-mono text-[9px] leading-relaxed text-slate-300 select-text">
                      {preview.sampleJsonlLine}
                    </pre>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </SettingCard>
    </div>
  );
}
