import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  Check,
  CheckCircle2,
  Circle,
  Download,
  KeyRound,
  Loader2,
  MessageSquare,
  RotateCcw,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import type {
  EmbeddedLlmModelInfo,
  OwnerVoiceprintStatus,
  PermissionStatus,
  WhisperModelInfo,
} from "../types";
import { api } from "../lib/ipc";
import { BRAND } from "../lib/brand";
import { LEGAL_DOC_URLS, openLegalUrl } from "./RecordingConsentModal";
import { OwnerVoiceEnrollment } from "./OwnerVoiceEnrollment";

const DEFAULT_PRIMARY_STT_ID = "parakeet-tdt-0.6b-v2";
const DEFAULT_STREAMING_WHISPER_EN_ID = "small.en-q5_1";
const DEFAULT_STREAMING_WHISPER_MULTI_ID = "small-q5_1";
const DEFAULT_EMBEDDED_LLM_ID = "qwen3.5-4b-q4";

interface WelcomeFlowProps {
  permissions: PermissionStatus | null;
  primaryNeedsApiKey: boolean;
  localChatbotEnabled?: boolean;
  sttLanguage?: string;
  sttModelId?: string;
  sttStreamingModelId?: string | null;
  embeddedLlmModelId?: string | null;
  onChangeSpeechLanguageMode?: (mode: "english" | "multilingual") => void;
  onRequestPermission: (kind: string) => void;
  onRestartApp: () => void;
  onOpenModelSettings: () => void;
  onComplete: () => void;
}

interface ModelDownloadProgress {
  downloadedBytes: number;
  totalBytes: number | null;
  done: boolean;
  error: string | null;
}

interface ChecklistModelItem {
  id: string;
  kind: "whisper" | "embeddedLlm";
  title: string;
  subtitle: string;
  sizeMb: number | null;
  downloaded: boolean;
  required: boolean;
}

function formatDownloadMb(bytes: number): string {
  const mb = bytes / (1024 * 1024);
  return mb >= 100 ? `${Math.round(mb)} MB` : `${mb.toFixed(1)} MB`;
}

function formatSizeMb(sizeMb: number | null): string {
  if (!sizeMb || sizeMb <= 0) return "";
  if (sizeMb >= 1000) {
    return `~${(sizeMb / 1024).toFixed(1)} GB`;
  }
  return `~${Math.round(sizeMb)} MB`;
}

function isEnglishSpeechLanguage(language: string | null | undefined): boolean {
  const trimmed = language?.trim();
  if (!trimmed) return true;
  const base = trimmed.split(/[-_]/)[0] ?? trimmed;
  return base.toLowerCase() === "en";
}

function resolveStreamingWhisperId(
  primaryId: string,
  streamingSetting: string | null | undefined,
  sttLanguage: string | null | undefined
): string | null {
  const trimmed = streamingSetting?.trim();
  if (!trimmed || trimmed.toLowerCase() === "auto") {
    const defaultStreamingId = isEnglishSpeechLanguage(sttLanguage)
      ? DEFAULT_STREAMING_WHISPER_EN_ID
      : DEFAULT_STREAMING_WHISPER_MULTI_ID;
    return primaryId === defaultStreamingId ||
      primaryId.toLowerCase().startsWith("parakeet")
      ? null
      : defaultStreamingId;
  }
  if (
    trimmed.toLowerCase() === "same" ||
    trimmed.toLowerCase() === "primary" ||
    trimmed === primaryId
  ) {
    return null;
  }
  return trimmed;
}

export const WelcomeFlow = memo(function WelcomeFlow({
  permissions,
  primaryNeedsApiKey,
  localChatbotEnabled,
  sttLanguage,
  sttModelId,
  sttStreamingModelId,
  embeddedLlmModelId,
  onChangeSpeechLanguageMode,
  onRequestPermission,
  onRestartApp,
  onOpenModelSettings,
  onComplete,
}: WelcomeFlowProps) {
  const [whisperModels, setWhisperModels] = useState<WhisperModelInfo[]>([]);
  const [embeddedModels, setEmbeddedModels] = useState<EmbeddedLlmModelInfo[]>([]);
  const [downloads, setDownloads] = useState<Record<string, ModelDownloadProgress>>(
    {}
  );
  const [ownerVoiceStatus, setOwnerVoiceStatus] =
    useState<OwnerVoiceprintStatus | null>(null);
  const [showVoiceEnroll, setShowVoiceEnroll] = useState(false);
  const activeDownloadsRef = useRef<Set<string>>(new Set());

  const refreshModels = useCallback(async () => {
    try {
      const [wList, llmList] = await Promise.all([
        typeof api.listWhisperModels === "function"
          ? Promise.resolve(api.listWhisperModels()).catch(() => [])
          : Promise.resolve([]),
        typeof api.listEmbeddedLlmModels === "function"
          ? Promise.resolve(api.listEmbeddedLlmModels()).catch(() => [])
          : Promise.resolve([]),
      ]);
      if (Array.isArray(wList)) {
        setWhisperModels(wList);
      }
      if (Array.isArray(llmList)) {
        setEmbeddedModels(llmList);
      }
    } catch {
      // Ignore outside Tauri runtime
    }
  }, []);

  useEffect(() => {
    void refreshModels();
    let disposed = false;
    if (typeof api.getOwnerVoiceprintStatus === "function") {
      Promise.resolve(api.getOwnerVoiceprintStatus())
        .then((status) => {
          if (!disposed && status) setOwnerVoiceStatus(status);
        })
        .catch(() => {});
    }
    return () => {
      disposed = true;
    };
  }, [refreshModels]);

  // Track live model download progress emitted by startup pre-downloads or manual clicks.
  useEffect(() => {
    if (typeof api.onHudEvent !== "function") return;
    let disposed = false;
    let unlistenFn: (() => void) | null = null;
    Promise.resolve(
      api.onHudEvent((evt) => {
        if (disposed) return;
        if (
          evt.type === "whisperDownloadProgress" ||
          evt.type === "embeddedLlmDownloadProgress"
        ) {
          const { modelId, downloadedBytes, totalBytes, done, error } = evt.data;
          setDownloads((prev) => ({
            ...prev,
            [modelId]: {
              downloadedBytes,
              totalBytes: totalBytes ?? null,
              done,
              error: error ?? null,
            },
          }));
          if (done) {
            activeDownloadsRef.current.delete(modelId);
            if (!error) {
              if (evt.type === "whisperDownloadProgress") {
                setWhisperModels((prev) =>
                  prev.map((m) =>
                    m.id === modelId ? { ...m, downloaded: true } : m
                  )
                );
              } else {
                setEmbeddedModels((prev) =>
                  prev.map((m) =>
                    m.id === modelId ? { ...m, downloaded: true } : m
                  )
                );
              }
              void refreshModels();
            }
          }
        }
      })
    )
      .then((fn) => {
        if (disposed) {
          fn?.();
        } else {
          unlistenFn = fn ?? null;
        }
      })
      .catch(() => {});
    return () => {
      disposed = true;
      unlistenFn?.();
    };
  }, [refreshModels]);

  const isNonEnglish = !isEnglishSpeechLanguage(sttLanguage);

  const modelItems = useMemo<ChecklistModelItem[]>(() => {
    const primaryId =
      sttModelId?.trim() && sttModelId.trim() !== "on-device"
        ? sttModelId.trim()
        : DEFAULT_PRIMARY_STT_ID;
    const streamingId = resolveStreamingWhisperId(
      primaryId,
      sttStreamingModelId,
      sttLanguage
    );

    const findWhisper = (id: string) => whisperModels.find((m) => m.id === id);
    const items: ChecklistModelItem[] = [];

    if (streamingId) {
      const info = findWhisper(streamingId);
      const dl = downloads[streamingId];
      items.push({
        id: streamingId,
        kind: "whisper",
        title: "Live Speech",
        subtitle: isNonEnglish
          ? "Fast multilingual streaming voice typing"
          : "Fast streaming voice typing",
        sizeMb: info?.sizeMb ?? 181,
        downloaded: Boolean(info?.downloaded || (dl?.done && !dl.error)),
        required: true,
      });
    }

    const primaryInfo = findWhisper(primaryId);
    const primaryDl = downloads[primaryId];
    items.push({
      id: primaryId,
      kind: "whisper",
      title: streamingId ? "Accurate Speech" : "Speech Recognition",
      subtitle: isNonEnglish
        ? "High-accuracy multilingual dictation & call captions"
        : "Fast, accurate English dictation & call captions",
      sizeMb:
        primaryInfo?.sizeMb ??
        (primaryId.toLowerCase().startsWith("parakeet") ? 616 : 834),
      downloaded: Boolean(
        primaryInfo?.downloaded || (primaryDl?.done && !primaryDl.error)
      ),
      required: true,
    });

    const configuredLlmId = embeddedLlmModelId?.trim();
    const llmInfo =
      (configuredLlmId
        ? embeddedModels.find((m) => m.id === configuredLlmId)
        : undefined) ??
      embeddedModels.find((m) => m.recommended) ??
      embeddedModels[0];
    const llmId = llmInfo?.id ?? configuredLlmId ?? DEFAULT_EMBEDDED_LLM_ID;
    const llmDl = downloads[llmId];
    const localAiRequired =
      localChatbotEnabled !== false && primaryNeedsApiKey;
    items.push({
      id: llmId,
      kind: "embeddedLlm",
      title: "Local AI",
      subtitle:
        localChatbotEnabled === false
          ? "Optional — off by default for your hardware tier (frontier API key recommended)"
          : primaryNeedsApiKey
            ? "On-device answers & Anchor Pill (no API key needed)"
            : "Optional — cloud API key already configured",
      sizeMb: llmInfo?.sizeMb ?? 1120,
      downloaded: Boolean(
        llmInfo?.downloaded || (llmDl?.done && !llmDl.error)
      ),
      required: localAiRequired,
    });

    return items;
  }, [
    downloads,
    embeddedLlmModelId,
    embeddedModels,
    isNonEnglish,
    localChatbotEnabled,
    primaryNeedsApiKey,
    sttLanguage,
    sttModelId,
    sttStreamingModelId,
    whisperModels,
  ]);

  const anyRequiredModelMissing = modelItems.some(
    (m) => m.required && !m.downloaded
  );

  // Fallback refresh in case a startup download completed before our event listener attached.
  useEffect(() => {
    if (!anyRequiredModelMissing) return;
    const id = window.setInterval(() => {
      void refreshModels();
    }, 4000);
    return () => window.clearInterval(id);
  }, [anyRequiredModelMissing, refreshModels]);

  const handleDownloadModel = useCallback(
    async (item: ChecklistModelItem) => {
      if (item.downloaded || activeDownloadsRef.current.has(item.id)) return;
      activeDownloadsRef.current.add(item.id);
      setDownloads((prev) => ({
        ...prev,
        [item.id]: {
          downloadedBytes: prev[item.id]?.downloadedBytes ?? 0,
          totalBytes:
            prev[item.id]?.totalBytes ??
            (item.sizeMb ? item.sizeMb * 1024 * 1024 : null),
          done: false,
          error: null,
        },
      }));
      try {
        if (item.kind === "whisper") {
          await api.downloadWhisperModel(item.id);
        } else {
          await api.downloadEmbeddedLlmModel(item.id);
        }
        await refreshModels();
      } catch (err) {
        setDownloads((prev) => ({
          ...prev,
          [item.id]: {
            downloadedBytes: 0,
            totalBytes: null,
            done: true,
            error: err instanceof Error ? err.message : String(err),
          },
        }));
      } finally {
        activeDownloadsRef.current.delete(item.id);
      }
    },
    [refreshModels]
  );

  const isMac = permissions?.platform === "macos";
  const permissionItems = useMemo(
    () =>
      isMac
        ? [
            {
              kind: "microphone" as const,
              label: "Microphone",
              subtitle: "Voice typing, Voice Lock & call audio",
              granted: Boolean(permissions?.microphone),
            },
            {
              kind: "accessibility" as const,
              label: "Accessibility",
              subtitle: "Type into apps & detect active input",
              granted: Boolean(permissions?.accessibility),
            },
            {
              kind: "screenRecording" as const,
              label: "Screen Recording",
              subtitle: "Ask about your screen, Dashcam & call audio",
              granted: Boolean(permissions?.screenRecording),
            },
          ]
        : [],
    [
      isMac,
      permissions?.accessibility,
      permissions?.microphone,
      permissions?.screenRecording,
    ]
  );

  const requiredModels = modelItems.filter((m) => m.required);
  const permsReadyCount = permissionItems.filter((p) => p.granted).length;
  const modelsReadyCount = requiredModels.filter((m) => m.downloaded).length;
  const totalRequired = permissionItems.length + requiredModels.length;
  const readyRequired = permsReadyCount + modelsReadyCount;
  const remainingCount = Math.max(0, totalRequired - readyRequired);
  const allRequiredReady = remainingCount === 0;
  const progressPct =
    totalRequired > 0 ? Math.round((readyRequired / totalRequired) * 100) : 100;

  const downloadableMissingModels = useMemo(
    () =>
      requiredModels.filter((item) => {
        if (item.downloaded) return false;
        const dl = downloads[item.id];
        return !dl || dl.done;
      }),
    [downloads, requiredModels]
  );

  const handleDownloadAllMissing = useCallback(() => {
    for (const item of downloadableMissingModels) {
      void handleDownloadModel(item);
    }
  }, [downloadableMissingModels, handleDownloadModel]);

  return (
    <div
      data-testid="welcome-flow"
      className="mx-auto flex w-full max-w-[420px] flex-col gap-3 pb-2"
    >
      {/* Header & overall progress */}
      <div className="rounded-2xl border border-white/10 bg-[#141923] p-3.5 text-left shadow-sm">
        <div className="flex items-center justify-between gap-2">
          <div className="inline-flex items-center gap-1.5 text-[12px] font-semibold text-white">
            <Sparkles className="h-3.5 w-3.5 text-sky-300" />
            <span>Set up {BRAND.name}</span>
          </div>
          <div className="flex items-center gap-2">
            <span
              data-testid="setup-progress-pill"
              className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold tabular-nums ${
                allRequiredReady
                  ? "border-emerald-400/35 bg-emerald-500/15 text-emerald-200"
                  : "border-white/15 bg-white/[0.06] text-slate-200"
              }`}
            >
              {readyRequired} / {totalRequired} ready
            </span>
            <button
              type="button"
              onClick={onComplete}
              className="text-[10.5px] font-medium text-slate-400 transition hover:text-slate-200"
            >
              Skip
            </button>
          </div>
        </div>
        <p className="mt-1.5 text-[11px] leading-snug text-slate-300">
          {allRequiredReady
            ? "All required permissions and local models are ready."
            : "Enable system permissions and download the local models below before getting started."}
        </p>
        <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
          <div
            className={`h-full rounded-full transition-all duration-300 ${
              allRequiredReady ? "bg-emerald-400" : "bg-sky-400"
            }`}
            style={{ width: `${progressPct}%` }}
          />
        </div>
      </div>

      {/* Discoverability callout: conversational chat for everything including settings & how-to */}
      <div
        data-testid="welcome-chat-capabilities"
        className="rounded-2xl border border-sky-400/20 bg-sky-500/[0.06] p-3 text-left"
      >
        <div className="flex items-start gap-2">
          <MessageSquare className="mt-0.5 h-3.5 w-3.5 shrink-0 text-sky-300" />
          <div className="min-w-0">
            <div className="text-[11.5px] font-semibold text-sky-100">
              Talk or chat with {BRAND.name} about anything — including settings
            </div>
            <p className="mt-0.5 text-[10.5px] leading-snug text-slate-300">
              No need to hunt through menus. Ask about your screen, check what{" "}
              {BRAND.name} supports, or describe what you want changed in plain
              English (with preview &amp; 1-click Undo):
            </p>
            <div className="mt-1.5 flex flex-wrap gap-1">
              {[
                "“Turn off the floating pill”",
                "“Can Bugle ignore Spotify?”",
                "“Stop auto-submitting on a timer”",
                "“How does Voice Lock work?”",
              ].map((example) => (
                <span
                  key={example}
                  className="rounded-full border border-sky-300/20 bg-slate-950/45 px-2 py-0.5 text-[9.5px] text-sky-100/90"
                >
                  {example}
                </span>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Section 1: Permissions (macOS) */}
      {permissionItems.length > 0 && (
        <div
          data-testid="setup-permissions-section"
          className="rounded-2xl border border-white/10 bg-[#141923] p-3 text-left"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-300">
              <span>1. Permissions</span>
              <span className="font-normal text-slate-500">
                ({permsReadyCount}/{permissionItems.length})
              </span>
            </div>
            {!permissions?.screenRecording && (
              <button
                type="button"
                onClick={onRestartApp}
                title="Restart HUD after enabling Screen Recording in System Settings"
                className="inline-flex items-center gap-1 rounded-md border border-white/12 bg-white/[0.06] px-2 py-0.5 text-[10px] font-medium text-slate-200 transition hover:bg-white/15"
              >
                <RotateCcw className="h-2.5 w-2.5" />
                <span>Restart HUD</span>
              </button>
            )}
          </div>

          <div className="mt-2 flex flex-col gap-1.5">
            {permissionItems.map((perm) => (
              <div
                key={perm.kind}
                data-testid={`setup-perm-${perm.kind}`}
                className="flex items-center justify-between gap-2 rounded-xl border border-white/[0.07] bg-white/[0.025] px-2.5 py-2"
              >
                <div className="flex min-w-0 items-start gap-2">
                  {perm.granted ? (
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                  ) : (
                    <Circle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400/80" />
                  )}
                  <div className="min-w-0">
                    <div className="text-[11.5px] font-medium text-slate-100">
                      {perm.label}
                    </div>
                    <div className="text-[10px] leading-snug text-slate-400">
                      {perm.subtitle}
                    </div>
                  </div>
                </div>
                {perm.granted ? (
                  <span className="inline-flex shrink-0 items-center gap-1 rounded-md border border-emerald-400/25 bg-emerald-500/12 px-2 py-0.5 text-[10px] font-medium text-emerald-200">
                    <Check className="h-2.5 w-2.5" />
                    <span>Ready</span>
                  </span>
                ) : (
                  <button
                    type="button"
                    onClick={() => onRequestPermission(perm.kind)}
                    className="shrink-0 rounded-md border border-amber-400/35 bg-amber-500/18 px-2.5 py-1 text-[10.5px] font-medium text-amber-100 transition hover:bg-amber-500/30"
                  >
                    Enable
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Section 2: Local Models */}
      <div
        data-testid="setup-models-section"
        className="rounded-2xl border border-white/10 bg-[#141923] p-3 text-left"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-300">
            <span>
              {permissionItems.length > 0 ? "2. Local Models" : "1. Local Models"}
            </span>
            <span className="font-normal text-slate-500">
              ({modelsReadyCount}/{requiredModels.length})
            </span>
          </div>
          {downloadableMissingModels.length > 0 && (
            <button
              type="button"
              data-testid="setup-download-all"
              onClick={handleDownloadAllMissing}
              className="inline-flex items-center gap-1 rounded-md border border-sky-400/35 bg-sky-500/18 px-2 py-0.5 text-[10px] font-medium text-sky-100 transition hover:bg-sky-500/30"
            >
              <Download className="h-2.5 w-2.5" />
              <span>
                {downloadableMissingModels.length > 1
                  ? "Download all"
                  : "Download"}
              </span>
            </button>
          )}
        </div>

        <div className="mt-2 flex items-center justify-between gap-2 rounded-lg border border-white/[0.06] bg-white/[0.02] px-2.5 py-1.5">
          <span className="text-[10.5px] font-medium text-slate-300">
            Speech language
          </span>
          <div
            role="group"
            aria-label="Speech language"
            className="inline-flex items-center rounded-md border border-white/10 bg-[#0d1118] p-0.5"
          >
            <button
              type="button"
              data-testid="setup-lang-english"
              aria-pressed={!isNonEnglish}
              onClick={() => onChangeSpeechLanguageMode?.("english")}
              className={`rounded px-2 py-0.5 text-[10px] font-medium transition ${
                !isNonEnglish
                  ? "bg-white/14 text-white shadow-sm"
                  : "text-slate-500 hover:text-slate-300"
              }`}
            >
              English
            </button>
            <button
              type="button"
              data-testid="setup-lang-non-english"
              aria-pressed={isNonEnglish}
              onClick={() => onChangeSpeechLanguageMode?.("multilingual")}
              className={`rounded px-2 py-0.5 text-[10px] font-medium transition ${
                isNonEnglish
                  ? "bg-white/14 text-white shadow-sm"
                  : "text-slate-500 hover:text-slate-300"
              }`}
            >
              Non-English
            </button>
          </div>
        </div>

        <div className="mt-2 flex flex-col gap-1.5">
          {modelItems.map((item) => {
            const dl = downloads[item.id];
            const isDownloading = Boolean(dl && !dl.done && !dl.error);
            const hasError = Boolean(dl?.error && !item.downloaded);
            const total = dl?.totalBytes ?? 0;
            const pct =
              isDownloading && total > 0
                ? Math.min(100, Math.round((dl.downloadedBytes / total) * 100))
                : null;
            const sizeLabel = formatSizeMb(item.sizeMb);

            return (
              <div
                key={item.id}
                data-testid={`setup-model-${item.id}`}
                className="rounded-xl border border-white/[0.07] bg-white/[0.025] px-2.5 py-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-start gap-2">
                    {item.downloaded ? (
                      <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                    ) : isDownloading ? (
                      <Loader2 className="mt-0.5 h-3.5 w-3.5 shrink-0 animate-spin text-sky-400" />
                    ) : (
                      <Circle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-500" />
                    )}
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5 text-[11.5px] font-medium text-slate-100">
                        <span>{item.title}</span>
                        {sizeLabel && (
                          <span className="text-[10px] font-normal text-slate-400">
                            {sizeLabel}
                          </span>
                        )}
                        {!item.required && (
                          <span className="rounded bg-white/10 px-1 py-0 text-[9px] font-medium text-slate-300">
                            Optional
                          </span>
                        )}
                      </div>
                      <div className="text-[10px] leading-snug text-slate-400">
                        {item.subtitle}
                      </div>
                    </div>
                  </div>

                  {item.downloaded ? (
                    <span className="inline-flex shrink-0 items-center gap-1 rounded-md border border-emerald-400/25 bg-emerald-500/12 px-2 py-0.5 text-[10px] font-medium text-emerald-200">
                      <Check className="h-2.5 w-2.5" />
                      <span>Ready</span>
                    </span>
                  ) : isDownloading ? (
                    <span className="shrink-0 tabular-nums text-[10px] font-medium text-sky-200">
                      {pct !== null
                        ? `${pct}%`
                        : dl?.downloadedBytes
                          ? formatDownloadMb(dl.downloadedBytes)
                          : "Starting…"}
                    </span>
                  ) : (
                    <button
                      type="button"
                      onClick={() => void handleDownloadModel(item)}
                      className="inline-flex shrink-0 items-center gap-1 rounded-md border border-sky-400/35 bg-sky-500/18 px-2 py-1 text-[10px] font-medium text-sky-100 transition hover:bg-sky-500/30"
                    >
                      <Download className="h-2.5 w-2.5" />
                      <span>{hasError ? "Retry" : "Download"}</span>
                    </button>
                  )}
                </div>

                {isDownloading && (
                  <div className="mt-1.5 pl-5.5">
                    <div className="h-1 w-full overflow-hidden rounded-full bg-white/10">
                      <div
                        className="h-full rounded-full bg-sky-400 transition-all duration-200"
                        style={{ width: `${pct ?? 12}%` }}
                      />
                    </div>
                    {total > 0 && (
                      <div className="mt-0.5 text-[9.5px] tabular-nums text-slate-400">
                        {formatDownloadMb(dl.downloadedBytes)} /{" "}
                        {formatDownloadMb(total)}
                      </div>
                    )}
                  </div>
                )}

                {hasError && (
                  <div className="mt-1 pl-5.5 text-[10px] text-rose-300">
                    Download failed — click Retry to try again.
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Section 3: Optional extras (never block finishing) */}
      <div className="rounded-2xl border border-white/10 bg-[#141923] p-3 text-left">
        <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
          Optional
        </div>
        <div className="mt-2 flex flex-col gap-1.5">
          <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] px-2.5 py-2">
            <div className="flex items-center justify-between gap-2">
              <div className="flex min-w-0 items-start gap-2">
                <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-teal-300" />
                <div className="min-w-0">
                  <div className="text-[11.5px] font-medium text-slate-100">
                    Voice Lock (Voiceprint)
                  </div>
                  <div className="text-[10px] text-slate-400">
                    Create your unique voiceprint to filter out background voices (~10s)
                  </div>
                </div>
              </div>
              {ownerVoiceStatus?.enrolled ? (
                <button
                  type="button"
                  data-testid="setup-voice-lock-toggle"
                  onClick={() => setShowVoiceEnroll((v) => !v)}
                  className="inline-flex shrink-0 items-center gap-1 rounded-md border border-emerald-400/25 bg-emerald-500/12 px-2 py-0.5 text-[10px] font-medium text-emerald-200 transition hover:bg-emerald-500/22"
                >
                  <Check className="h-2.5 w-2.5" />
                  <span>
                    {ownerVoiceStatus.sampleCount >= 3
                      ? "Ready"
                      : `${ownerVoiceStatus.sampleCount}/3`}
                  </span>
                  {showVoiceEnroll && (
                    <span className="text-emerald-300/80">· Hide</span>
                  )}
                </button>
              ) : (
                <button
                  type="button"
                  data-testid="setup-voice-lock-toggle"
                  onClick={() => setShowVoiceEnroll((v) => !v)}
                  className="shrink-0 rounded-md border border-teal-400/30 bg-teal-500/15 px-2 py-1 text-[10px] font-medium text-teal-100 transition hover:bg-teal-500/25"
                >
                  {showVoiceEnroll ? "Hide" : "Set up"}
                </button>
              )}
            </div>
            {showVoiceEnroll && (
              <div className="mt-2">
                <OwnerVoiceEnrollment
                  compact
                  micGranted={Boolean(permissions?.microphone)}
                  onRequestMicPermission={() => onRequestPermission("microphone")}
                  onStatusChange={setOwnerVoiceStatus}
                />
              </div>
            )}
          </div>

          <div className="flex items-center justify-between gap-2 rounded-xl border border-white/[0.07] bg-white/[0.02] px-2.5 py-2">
            <div className="flex min-w-0 items-start gap-2">
              <KeyRound className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-300" />
              <div className="min-w-0">
                <div className="text-[11.5px] font-medium text-slate-100">
                  Cloud AI API Key
                </div>
                <div className="text-[10px] text-slate-400">
                  {primaryNeedsApiKey
                    ? "Optional OpenAI, Anthropic, or Gemini upgrade"
                    : "Configured in Settings"}
                </div>
              </div>
            </div>
            <button
              type="button"
              data-testid="setup-open-model-settings"
              onClick={onOpenModelSettings}
              className="shrink-0 rounded-md border border-white/12 bg-white/[0.06] px-2 py-1 text-[10px] font-medium text-slate-200 transition hover:bg-white/15"
            >
              Configure
            </button>
          </div>
        </div>
      </div>

      {/* Local Data & Legal Summary */}
      <div
        data-testid="welcome-legal-disclosure"
        className="rounded-xl border border-white/[0.08] bg-white/[0.02] px-2.5 py-2 text-[9.5px] leading-relaxed text-slate-400"
      >
        <p>
          <strong className="text-slate-200">100% local by default:</strong> Screen memory,
          voice clips, and transcripts stay on your device (with Privacy Guard blocking
          password managers &amp; Incognito). Local ML models download from HuggingFace and
          optional updates check GitHub Releases. Auto call-recording stays off until you opt
          in and acknowledge local recording laws.
        </p>
        <div className="mt-1 flex flex-wrap items-center gap-2 text-sky-300/90">
          <button
            type="button"
            onClick={() => openLegalUrl(LEGAL_DOC_URLS.privacy)}
            className="hover:underline"
          >
            Privacy Policy
          </button>
          <span className="text-slate-600">·</span>
          <button
            type="button"
            onClick={() => openLegalUrl(LEGAL_DOC_URLS.terms)}
            className="hover:underline"
          >
            Terms of Use
          </button>
          <span className="text-slate-600">·</span>
          <button
            type="button"
            onClick={() => openLegalUrl(LEGAL_DOC_URLS.notices)}
            className="hover:underline"
          >
            Open-Source Notices
          </button>
          <span className="text-slate-600">·</span>
          <button
            type="button"
            onClick={() => openLegalUrl(LEGAL_DOC_URLS.license)}
            className="hover:underline"
          >
            MIT License
          </button>
        </div>
      </div>

      {/* Primary Continue CTA */}
      <div className="pt-0.5">
        <button
          type="button"
          data-testid="welcome-continue-btn"
          disabled={!allRequiredReady}
          onClick={onComplete}
          className={`flex w-full items-center justify-center gap-1.5 rounded-xl border px-3.5 py-2.5 text-[12px] font-semibold transition ${
            allRequiredReady
              ? "border-emerald-400/45 bg-emerald-500/25 text-emerald-50 shadow-sm hover:bg-emerald-500/35"
              : "cursor-not-allowed border-white/10 bg-white/[0.04] text-slate-400"
          }`}
        >
          {allRequiredReady ? (
            <>
              <span>Continue to {BRAND.name}</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </>
          ) : (
            <span>
              Complete {remainingCount}{" "}
              {remainingCount === 1 ? "remaining item" : "remaining items"} to
              continue
            </span>
          )}
        </button>
      </div>
    </div>
  );
});
