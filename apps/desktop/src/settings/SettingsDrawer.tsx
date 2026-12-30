import {
  lazy,
  memo,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { BRAND, isSelfAppName } from "../lib/brand";
import {
  BarChart3,
  Check,
  Copy,
  Cpu,
  Database,
  Download,
  ExternalLink,
  Flag,
  FolderOpen,
  HardDrive,
  KeyRound,
  Keyboard,
  Loader2,
  Maximize2,
  Mic,
  MicOff,
  Minimize2,
  Plus,
  Puzzle,
  RefreshCw,
  Search,
  Shield,
  Sparkles,
  Square,
  Terminal,
  Trash2,
  Volume2,
  Wrench,
  X,
} from "lucide-react";
import { useWavPlayback } from "../lib/audioPlayback";
import { useTransientFlag } from "../lib/hooks";
import { HUD_WINDOW_SIZE_PRESETS } from "../lib/hudSurface";
import { api } from "../lib/ipc";
import { EnrolledVoiceClipsList } from "../components/EnrolledVoiceClipsList";
import { LiveVoiceWaveform } from "../components/LiveVoiceWaveform";
import {
  LEGAL_DOC_URLS,
  RecordingConsentModal,
  openLegalUrl,
} from "../components/RecordingConsentModal";
import { detectIsMac, formatHotkey, pasteShortcutLabel } from "../lib/platform";
import type {
  AgentTargetKind,
  AlwaysOnVoiceStatus,
  AnchorLocalModelStatus,
  AnchorPillSettings,
  AppResourceUsage,
  AppSettings,
  AudioInputDeviceInfo,
  CachedWorkBrief,
  DashcamSettings,
  DashcamStatus,
  DevRecorderStats,
  DiscoveredSession,
  EmbeddedLlmModelInfo,
  HotkeyConfig,
  InstalledAdapter,
  InstalledTool,
  McpClientStatus,
  McpToolUsageAnalyticsSummary,
  McpUsageStats,
  OwnerVoiceprintStatus,
  OwnerVoiceTestResult,
  PermissionStatus,
  PersonalLoraStatus,
  PipelinePerfReport,
  ProviderKind,
  ResolvedAdapter,
  SecretKeyStatus,
  StealthVerification,
  SttProviderKind,
  ToolCapability,
  TriggerRule,
  VoiceDataCollectionMode,
  VoiceDatasetStats,
  WhisperModelInfo,
  WorkContextSettings,
} from "../types";
import {
  ChipInput,
  CollapsibleSection,
  PathPickerRow,
  PersonalDictionaryInput,
  SegmentedControl,
  SettingCard,
  SettingRow,
  ShortcutRecorder,
  ToggleSwitch,
} from "./controls";
import {
  GhostCursorPanel,
  normalizeGhostCursorSettings,
} from "./GhostCursorPanel";
import {
  SETTINGS_SEARCH_INDEX,
  searchSettingsIndex,
  type SettingsSearchEntry,
  type SettingsTabKey,
} from "./settingsIndex";
const LazyMyDataTab = lazy(() =>
  import("./MyDataTab").then((m) => ({ default: m.MyDataTab }))
);
const LazyUpdatesPanel = lazy(() =>
  import("./UpdatesPanel").then((m) => ({ default: m.UpdatesPanel }))
);
import { OWNER_VOICE_PROMPTS } from "../components/OwnerVoiceEnrollment";

const STT_LANGUAGE_PRESETS: ReadonlyArray<{ code: string; label: string }> = [
  { code: "en", label: "English (en)" },
  { code: "auto", label: "Auto-detect (multilingual)" },
  { code: "es", label: "Spanish (es)" },
  { code: "fr", label: "French (fr)" },
  { code: "de", label: "German (de)" },
  { code: "zh", label: "Chinese (zh)" },
  { code: "ja", label: "Japanese (ja)" },
  { code: "ko", label: "Korean (ko)" },
  { code: "pt", label: "Portuguese (pt)" },
  { code: "it", label: "Italian (it)" },
  { code: "nl", label: "Dutch (nl)" },
  { code: "pl", label: "Polish (pl)" },
  { code: "ru", label: "Russian (ru)" },
  { code: "hi", label: "Hindi (hi)" },
  { code: "ar", label: "Arabic (ar)" },
];

function resolveSttLanguageSelectValue(raw: string): string {
  const trimmed = raw.trim().toLowerCase();
  if (!trimmed || trimmed === "auto") return "auto";
  const base = trimmed.split(/[-_]/)[0] ?? trimmed;
  if (STT_LANGUAGE_PRESETS.some((p) => p.code === base)) {
    return base;
  }
  return "custom";
}

function formatResourceBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
  const mb = bytes / (1024 * 1024);
  if (mb >= 1024) {
    return `${(mb / 1024).toFixed(2)} GB`;
  }
  if (mb >= 100) {
    return `${Math.round(mb)} MB`;
  }
  if (mb >= 1) {
    return `${mb.toFixed(1)} MB`;
  }
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

const DEFAULT_DASHCAM_SETTINGS: DashcamSettings = {
  enabled: true,
  paused: false,
  autoSystemAudio: false,
  recordingConsentAcknowledged: false,
  recordingConsentAcknowledgedAt: null,
  retentionHours: 8,
  textRetentionDays: 14,
  maxDiskMb: 2048,
  ignoredAudioApps: ["Spotify", "Music", "Apple Music", "Tidal"],
  clipsDir: null,
  saveRawAudioInClips: false,
};

const DEFAULT_WORK_CONTEXT_SETTINGS: WorkContextSettings = {
  workBriefEnabled: true,
  threadReentryCardEnabled: true,
  reentryAwayMins: 3,
  autoRenameAgentThreads: false,
  projectAliases: [],
};

const DEFAULT_ANCHOR_LOCAL_MODEL = {
  provider: "embedded" as ProviderKind,
  model: "qwen3.5-4b-q4",
  baseUrl: null as string | null,
  temperature: 0.2,
  maxTokens: 480,
};

const ANCHOR_LOCAL_MODEL_PRESETS = [
  "qwen3.5:4b",
  "qwen3.5:2b",
  "qwen3-vl:4b",
  "qwen3:4b",
  "gemma3:4b",
];

const DEFAULT_ANCHOR_PILL_SETTINGS: AnchorPillSettings = {
  enabled: true,
  highlightToAsk: true,
  rightClickToAsk: false,
  ambientPill: true,
  dwellMs: 1800,
  preAnswer: true,
  localModel: DEFAULT_ANCHOR_LOCAL_MODEL,
};

const DEFAULT_AUDIO_APP_SUGGESTIONS = [
  "Spotify",
  "Music",
  "Apple Music",
  "Tidal",
  "Podcasts",
  "VLC",
  "QuickTime Player",
  "YouTube Music",
];

const DEFAULT_BLOCKED_APP_SUGGESTIONS = [
  "1Password",
  "Keychain Access",
  "Bitwarden",
  "Passwords",
  "Signal",
  "Messages",
  "Proton Pass",
];

const PRIMARY_MODEL_PRESETS: Record<ProviderKind, string[]> = {
  openAi: ["gpt-5", "gpt-5-mini", "gpt-4.1", "gpt-4o", "o4-mini"],
  anthropic: ["claude-sonnet-4-20250514", "claude-3-5-haiku-latest"],
  gemini: ["gemini-2.5-flash", "gemini-2.5-pro"],
  ollama: ["qwen3.5:4b", "qwen3.5:2b", "qwen3-vl:4b", "qwen3:4b", "llama3.2-vision:11b"],
  openAiCompatible: ["gpt-4o"],
  embedded: ["qwen3.5-4b-q4", "qwen3.5-2b-q4", "qwen3.5-0.8b-q4"],
};

const SHORTCUT_DEFINITIONS: Array<{
  key: keyof HotkeyConfig;
  label: string;
  description: string;
  defaultValue: string;
}> = [
  {
    key: "pushToTalk",
    label: "Mute / Unmute Voice (or Push-to-Talk)",
    description:
      "Toggle Always-On Voice mute/unmute (or tap/hold to dictate when Always-On is off)",
    defaultValue: "Alt+Space",
  },
  {
    key: "toggleVoiceMute",
    label: "Secondary Mute / Unmute",
    description:
      "Optional alternate shortcut to close or reopen the always-on dictation microphone",
    defaultValue: "Alt+Shift+M",
  },
  {
    key: "sendAsk",
    label: "Send Now (Voice / Auto-Submit)",
    description:
      "Immediately submit your spoken Ask HUD question or live-dictated prompt without waiting for the Smart Turn countdown",
    defaultValue: "Alt+Enter",
  },
  {
    key: "cancelAutoSend",
    label: "Cancel Smart Auto-Send",
    description:
      "Abort an active Smart Turn countdown and keep your draft untouched (armed ONLY while a countdown is ticking)",
    defaultValue: "Escape",
  },
  {
    key: "nextAttentionItem",
    label: "Next in Queue (Jump & Talk)",
    description:
      "Jump straight to the highest-priority focusable item in the Attention Queue from any app",
    defaultValue: "Alt+N",
  },
  {
    key: "toggleAutoNext",
    label: "Toggle Auto-next (Current App)",
    description:
      "Turn within-app Auto-next ON or OFF for the currently focused app or website",
    defaultValue: "Alt+A",
  },
  {
    key: "captureAndAsk",
    label: "Capture & Ask",
    description: "Capture active screen and prompt the HUD assistant",
    defaultValue: "CommandOrControl+Shift+A",
  },
  {
    key: "toggleHud",
    label: "Toggle HUD",
    description: `Show or hide the floating ${BRAND.name} window`,
    defaultValue: "CommandOrControl+Shift+Space",
  },
  {
    key: "focusHud",
    label: "Focus HUD",
    description: `Focus ${BRAND.name} for keyboard control (↑↓ / Enter / type), or press again / Esc to return to your previous app`,
    defaultValue: "Alt+H",
  },
  {
    key: "toggleStealth",
    label: "Toggle Stealth Mode",
    description: "Hide HUD, popups, Dock, and tray from screen share",
    defaultValue: "CommandOrControl+Alt+Shift+G",
  },
  {
    key: "flagIssue",
    label: "Flag Issue (Last 60s)",
    description: "Freeze last 60s of raw + processed audio & logs",
    defaultValue: "CommandOrControl+Alt+Shift+F",
  },
  {
    key: "modeInput",
    label: "Input Mode",
    description: "Focus dictation & context attachment",
    defaultValue: "Alt+1",
  },
  {
    key: "modeAsk",
    label: "Ask Mode",
    description: "Focus screen Q&A prompt",
    defaultValue: "Alt+2",
  },
  {
    key: "modeCall",
    label: "Record Mode",
    description: "Toggle live call/meeting transcript drawer",
    defaultValue: "Alt+3",
  },
  {
    key: "toggleQueue",
    label: "Attention Queue",
    description: "Toggle the Attention Queue backlog drawer",
    defaultValue: "Alt+Q",
  },
  {
    key: "toggleShortcutHints",
    label: "Leader Key / Shortcut Palette",
    description:
      "Open the Quick Actions overlay so you can press a single letter (N, A, M, Q, T, P, G…) without a multi-key chord",
    defaultValue: "Alt+S",
  },
];

const NAV_ITEMS: Array<{
  id: SettingsTabKey;
  label: string;
  shortLabel: string;
  icon: typeof Database;
}> = [
  { id: "dashcam", label: "Dashcam", shortLabel: "Dashcam", icon: Database },
  { id: "voice", label: "Voice & Dictation", shortLabel: "Voice", icon: Mic },
  { id: "data", label: "My Data", shortLabel: "My Data", icon: HardDrive },
  { id: "agents", label: "Agents & MCP", shortLabel: "Agents", icon: Terminal },
  { id: "tools", label: "Tools & Extensions", shortLabel: "Tools", icon: Puzzle },
  { id: "models", label: "Models & Keys", shortLabel: "Models", icon: Cpu },
  { id: "shortcuts", label: "Shortcuts", shortLabel: "Shortcuts", icon: Keyboard },
  { id: "privacy", label: "Privacy & Rules", shortLabel: "Privacy", icon: Shield },
  { id: "updates", label: "Updates & Versions", shortLabel: "Updates", icon: Download },
  { id: "developer", label: "Developer", shortLabel: "Dev", icon: Wrench },
];

const API_KEY_PROVIDERS = [
  { id: "openai", name: "OpenAI", placeholder: "sk-..." },
  { id: "anthropic", name: "Anthropic", placeholder: "sk-ant-..." },
  { id: "gemini", name: "Google Gemini", placeholder: "AIza..." },
  { id: "deepgram", name: "Deepgram", placeholder: "Token..." },
  { id: "openai_compatible", name: "OpenAI-Compatible", placeholder: "Bearer key..." },
] as const;

interface Props {
  settings: AppSettings;
  initialTab?: SettingsTabKey;
  initialSettingId?: string | null;
  initialSettingNonce?: number;
  dashcamStatus?: DashcamStatus | null;
  alwaysOnVoice?: AlwaysOnVoiceStatus | null;
  permissions: PermissionStatus | null;
  secretStatus: SecretKeyStatus;
  sessions: DiscoveredSession[];
  mcpEndpoint: string;
  mcpTokenPath: string;
  systemAudioBackend: string;
  onToggleAlwaysOnMute?: () => void;
  onSaveSettings: (
    next: AppSettings,
    opts?: { close?: boolean; silent?: boolean }
  ) => Promise<void>;
  onSaveSecret: (provider: string, key: string) => Promise<void>;
  onRefreshSessions: () => Promise<void>;
  onRequestPermission: (kind: string) => Promise<void>;
  onReplayWelcome?: () => void;
  onClose: () => void;
}

export const SettingsDrawer = memo(function SettingsDrawer({
  settings,
  initialTab = "dashcam",
  initialSettingId = null,
  initialSettingNonce = 0,
  dashcamStatus,
  alwaysOnVoice,
  permissions,
  secretStatus,
  sessions,
  mcpEndpoint,
  mcpTokenPath,
  systemAudioBackend,
  onToggleAlwaysOnMute,
  onSaveSettings,
  onSaveSecret,
  onRefreshSessions,
  onRequestPermission,
  onReplayWelcome,
  onClose,
}: Props) {
  const [tab, setTab] = useState<SettingsTabKey>(initialTab);
  useEffect(() => {
    setTab(initialTab);
  }, [initialTab]);
  const [searchQuery, setSearchQuery] = useState("");
  const [highlightedSettingId, setHighlightedSettingId] = useState<string | null>(
    null
  );
  const [expandedWindow, setExpandedWindow] = useState(false);
  const [isWideLayout, setIsWideLayout] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const scrollPaneRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const highlightTimerRef = useRef<number | null>(null);

  const [draft, setDraft] = useState<AppSettings>(() => ({
    ...settings,
    dashcam: {
      ...DEFAULT_DASHCAM_SETTINGS,
      ...(settings.dashcam ?? {}),
    },
    workContext: {
      ...DEFAULT_WORK_CONTEXT_SETTINGS,
      ...(settings.workContext ?? {}),
    },
  }));
  const [newAliasSlug, setNewAliasSlug] = useState("");
  const [newAliasName, setNewAliasName] = useState("");
  const [newAliasMission, setNewAliasMission] = useState("");
  const [workBriefPreview, setWorkBriefPreview] = useState<CachedWorkBrief | null>(null);
  const [workBriefLoading, setWorkBriefLoading] = useState(false);
  const [retentionHoursText, setRetentionHoursText] = useState(
    String(
      settings.dashcam?.retentionHours ?? DEFAULT_DASHCAM_SETTINGS.retentionHours
    )
  );
  const [textRetentionDaysText, setTextRetentionDaysText] = useState(
    String(
      settings.dashcam?.textRetentionDays ??
        DEFAULT_DASHCAM_SETTINGS.textRetentionDays ??
        14
    )
  );
  const [maxDiskMbText, setMaxDiskMbText] = useState(
    String(settings.dashcam?.maxDiskMb ?? DEFAULT_DASHCAM_SETTINGS.maxDiskMb)
  );

  // Auto-save state
  const [saveState, setSaveState] = useState<"idle" | "saving" | "saved" | "error">(
    "idle"
  );
  const [saveError, setSaveError] = useState<string | null>(null);
  const latestDraftRef = useRef<AppSettings>(draft);
  const latestSettingsRef = useRef<AppSettings>(settings);
  const saveTimerRef = useRef<number | null>(null);
  const savedBadgeTimerRef = useRef<number | null>(null);
  const saveSeqRef = useRef(0);
  const saveInFlightRef = useRef(false);
  const queuedSaveRef = useRef(false);
  const pendingDebouncedRef = useRef(false);
  const dirtyExternalRef = useRef({
    excludeFromCapture: 0,
    voiceAppRouting: 0,
    anchorPillEnabled: 0,
  });

  // Auxiliary data
  const [recentAppNames, setRecentAppNames] = useState<string[]>([]);
  const [anchorLocalStatus, setAnchorLocalStatus] =
    useState<AnchorLocalModelStatus | null>(null);
  const [anchorProbeLoading, setAnchorProbeLoading] = useState(false);
  const [embeddedLlmModels, setEmbeddedLlmModels] = useState<
    EmbeddedLlmModelInfo[]
  >([]);
  const [downloadingEmbeddedLlmId, setDownloadingEmbeddedLlmId] = useState<
    string | null
  >(null);
  const [embeddedLlmProgress, setEmbeddedLlmProgress] = useState<{
    modelId: string;
    downloadedBytes: number;
    totalBytes?: number | null;
  } | null>(null);
  const [embeddedLlmError, setEmbeddedLlmError] = useState<string | null>(null);
  const [liveProviderModels, setLiveProviderModels] = useState<string[]>([]);
  const [liveModelsLoading, setLiveModelsLoading] = useState(false);
  const [liveModelsError, setLiveModelsError] = useState<string | null>(null);
  const [liveModelsFilter, setLiveModelsFilter] = useState("");
  const liveModelsReqIdRef = useRef(0);

  const fetchLiveProviderModels = useCallback(
    async (
      provider: ProviderKind,
      baseUrl?: string | null,
      forceRefresh = false
    ) => {
      if (
        provider === "embedded" ||
        typeof api.listProviderModels !== "function"
      ) {
        setLiveProviderModels([]);
        setLiveModelsError(null);
        setLiveModelsLoading(false);
        return;
      }
      const reqId = ++liveModelsReqIdRef.current;
      setLiveModelsLoading(true);
      setLiveModelsError(null);
      try {
        const models = await api.listProviderModels(
          provider,
          baseUrl ?? null,
          forceRefresh
        );
        if (liveModelsReqIdRef.current !== reqId) return;
        setLiveProviderModels(Array.isArray(models) ? models : []);
      } catch (err) {
        if (liveModelsReqIdRef.current !== reqId) return;
        setLiveProviderModels([]);
        setLiveModelsError(err instanceof Error ? err.message : String(err));
      } finally {
        if (liveModelsReqIdRef.current === reqId) {
          setLiveModelsLoading(false);
        }
      }
    },
    []
  );

  const probeAnchorLocal = useCallback(async () => {
    setAnchorProbeLoading(true);
    try {
      const st = await api.probeAnchorLocalModel();
      setAnchorLocalStatus(st);
    } catch {
      setAnchorLocalStatus(null);
    } finally {
      setAnchorProbeLoading(false);
    }
  }, []);

  const refreshEmbeddedLlmModels = useCallback(async () => {
    if (typeof api.listEmbeddedLlmModels !== "function") return;
    try {
      const models = await api.listEmbeddedLlmModels();
      if (Array.isArray(models)) {
        setEmbeddedLlmModels(models);
      }
    } catch {
      // Ignore outside Tauri
    }
  }, []);

  const handleDownloadEmbeddedLlm = useCallback(
    async (modelId: string) => {
      setEmbeddedLlmError(null);
      setDownloadingEmbeddedLlmId(modelId);
      setEmbeddedLlmProgress({
        modelId,
        downloadedBytes: 0,
        totalBytes: null,
      });
      try {
        await api.downloadEmbeddedLlmModel(modelId);
        await refreshEmbeddedLlmModels();
        await probeAnchorLocal();
      } catch (err) {
        setEmbeddedLlmError(
          err instanceof Error ? err.message : String(err)
        );
      } finally {
        setDownloadingEmbeddedLlmId(null);
        setEmbeddedLlmProgress(null);
      }
    },
    [probeAnchorLocal, refreshEmbeddedLlmModels]
  );

  const handleDeleteEmbeddedLlm = useCallback(
    async (modelId: string) => {
      setEmbeddedLlmError(null);
      try {
        const models = await api.deleteEmbeddedLlmModel(modelId);
        if (Array.isArray(models)) {
          setEmbeddedLlmModels(models);
        }
        await probeAnchorLocal();
      } catch (err) {
        setEmbeddedLlmError(
          err instanceof Error ? err.message : String(err)
        );
      }
    },
    [probeAnchorLocal]
  );
  const [voiceDatasetStats, setVoiceDatasetStats] =
    useState<VoiceDatasetStats | null>(null);
  const [ownerVoiceStatus, setOwnerVoiceStatus] =
    useState<OwnerVoiceprintStatus | null>(null);
  const [ownerCaptureMode, setOwnerCaptureMode] = useState<
    "idle" | "enroll" | "test" | "saving"
  >("idle");
  const ownerCaptureModeRef = useRef(ownerCaptureMode);
  ownerCaptureModeRef.current = ownerCaptureMode;
  const [ownerPromptIdx, setOwnerPromptIdx] = useState(0);
  const [ownerVoiceFeedback, setOwnerVoiceFeedback] = useState<{
    text: string;
    tone: "ok" | "warn" | "err";
  } | null>(null);
  const [ownerTestResult, setOwnerTestResult] =
    useState<OwnerVoiceTestResult | null>(null);
  const [ownerLastSampleWav, setOwnerLastSampleWav] = useState<string | null>(
    null
  );
  const [ownerPreloadedClipWavs, setOwnerPreloadedClipWavs] = useState<
    Record<string, string>
  >({});
  const [ownerTestCountdownSecs, setOwnerTestCountdownSecs] = useState(4);
  const ownerWavPlayback = useWavPlayback();
  const playOwnerWav = ownerWavPlayback.play;
  const handleFinishOwnerVoiceTest = useCallback(async () => {
    if (ownerCaptureModeRef.current !== "test") return;
    ownerCaptureModeRef.current = "saving";
    setOwnerCaptureMode("saving");
    setOwnerVoiceFeedback(null);
    try {
      const res = await api.testOwnerVoiceMatch();
      setOwnerTestResult(res);
      if (res.playbackWavBase64) {
        playOwnerWav(res.playbackWavBase64, "test");
      }
    } catch (err) {
      setOwnerVoiceFeedback({
        text: err instanceof Error ? err.message : String(err),
        tone: "err",
      });
    } finally {
      ownerCaptureModeRef.current = "idle";
      setOwnerCaptureMode("idle");
    }
  }, [playOwnerWav]);
  useEffect(() => {
    if (ownerCaptureMode !== "test") {
      setOwnerTestCountdownSecs(4);
      return;
    }
    setOwnerTestCountdownSecs(4);
    let remaining = 4;
    const timer = window.setInterval(() => {
      remaining -= 1;
      setOwnerTestCountdownSecs(Math.max(0, remaining));
      if (remaining <= 0) {
        window.clearInterval(timer);
        void handleFinishOwnerVoiceTest();
      }
    }, 1000);
    return () => {
      window.clearInterval(timer);
    };
  }, [ownerCaptureMode, handleFinishOwnerVoiceTest]);
  const [personalLoraStatus, setPersonalLoraStatus] =
    useState<PersonalLoraStatus | null>(null);
  const [personalLoraBusy, setPersonalLoraBusy] = useState(false);
  const [personalLoraFeedback, setPersonalLoraFeedback] = useState<string | null>(
    null
  );
  const [consentModalMode, setConsentModalMode] = useState<
    null | "autoSystemAudio" | "acknowledgeOnly"
  >(null);
  const [clearingDataset, setClearingDataset] = useState(false);
  const [clearingLearnedVocab, setClearingLearnedVocab] = useState(false);
  const [devRecorderStats, setDevRecorderStats] =
    useState<DevRecorderStats | null>(null);
  const [flaggingDevIssue, setFlaggingDevIssue] = useState(false);
  const [clearingDevClips, setClearingDevClips] = useState(false);
  const [devFlagFeedback, setDevFlagFeedback] = useState<string | null>(null);
  const [mcpClients, setMcpClients] = useState<McpClientStatus[]>([]);
  const [mcpUsage, setMcpUsage] = useState<McpUsageStats | null>(null);
  const [mcpAnalytics, setMcpAnalytics] =
    useState<McpToolUsageAnalyticsSummary | null>(null);
  const [mcpAnalyticsDays, setMcpAnalyticsDays] = useState<number>(30);
  const [pipelinePerf, setPipelinePerf] = useState<PipelinePerfReport | null>(
    null
  );
  const [refreshingPerf, setRefreshingPerf] = useState(false);
  const [resourceUsage, setResourceUsage] = useState<AppResourceUsage | null>(
    null
  );
  const [refreshingResources, setRefreshingResources] = useState(false);
  const [unloadingLocalAi, setUnloadingLocalAi] = useState(false);

  const refreshResourceUsage = useCallback(async () => {
    if (typeof api.getAppResourceUsage !== "function") return;
    setRefreshingResources(true);
    try {
      const stats = await api.getAppResourceUsage();
      if (stats) setResourceUsage(stats);
    } catch {
      // Ignore transient telemetry errors
    } finally {
      setRefreshingResources(false);
    }
  }, []);

  const handleUnloadLocalAi = useCallback(async () => {
    if (typeof api.unloadLocalAiWorker !== "function") return;
    setUnloadingLocalAi(true);
    try {
      const stats = await api.unloadLocalAiWorker();
      if (stats) setResourceUsage(stats);
    } catch {
      await refreshResourceUsage();
    } finally {
      setUnloadingLocalAi(false);
    }
  }, [refreshResourceUsage]);
  const [wiringClientId, setWiringClientId] = useState<string | null>(null);
  const [mcpWireFeedback, setMcpWireFeedback] = useState<string | null>(null);
  const [installedTools, setInstalledTools] = useState<InstalledTool[]>([]);
  const [toolsBusy, setToolsBusy] = useState(false);
  const [toolsFeedback, setToolsFeedback] = useState<string | null>(null);
  const [installedAdapters, setInstalledAdapters] = useState<InstalledAdapter[]>([]);
  const [activeAdapter, setActiveAdapter] = useState<ResolvedAdapter | null>(null);
  const [adaptersBusy, setAdaptersBusy] = useState(false);
  const [adaptersFeedback, setAdaptersFeedback] = useState<string | null>(null);
  const [copiedToolApiUrl, triggerCopiedToolApiUrl] = useTransientFlag(1600);
  const [editingKeyProvider, setEditingKeyProvider] = useState<string | null>(
    null
  );
  const [keyInput, setKeyInput] = useState("");
  const [savingKey, setSavingKey] = useState(false);
  const [keySavedToast, setKeySavedToast] = useState<{
    text: string;
    isError: boolean;
  } | null>(null);
  const keyToastTimerRef = useRef<number | null>(null);
  const [mcpSnippet, setMcpSnippet] = useState("");
  const [copiedSnippet, triggerCopiedSnippet] = useTransientFlag(1600);
  const [rotatedMcpToken, triggerRotatedMcpToken] = useTransientFlag(2400);
  const [rotatingMcpToken, setRotatingMcpToken] = useState(false);
  const [whisperModels, setWhisperModels] = useState<WhisperModelInfo[]>([]);
  const [smartTurnStatus, setSmartTurnStatus] = useState<{
    available: boolean;
    filename: string;
  } | null>(null);
  const [audioInputDevices, setAudioInputDevices] = useState<
    AudioInputDeviceInfo[]
  >([]);
  const [refreshingMics, setRefreshingMics] = useState(false);
  const [downloadingModelId, setDownloadingModelId] = useState<string | null>(
    null
  );
  const [downloadProgress, setDownloadProgress] = useState<{
    modelId: string;
    downloadedBytes: number;
    totalBytes?: number | null;
  } | null>(null);
  const [whisperError, setWhisperError] = useState<string | null>(null);
  const [stealthCheck, setStealthCheck] = useState<StealthVerification | null>(
    null
  );
  const [verifyingStealth, setVerifyingStealth] = useState(false);
  const refreshedModelDoneRef = useRef<string | null>(null);
  const lastWhisperModelRef = useRef<string | null>(null);
  const lastWhisperStreamingModelRef = useRef<string | null | undefined>(
    undefined
  );

  const isMac = detectIsMac(permissions?.platform);
  const pasteKey = pasteShortcutLabel(isMac);

  useEffect(() => {
    latestSettingsRef.current = settings;
  }, [settings]);

  useEffect(() => {
    latestDraftRef.current = draft;
  }, [draft]);

  // Responsive sidebar layout when window width >= 620px
  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const updateWidth = () => {
      setIsWideLayout(el.clientWidth >= 620);
    };
    updateWidth();
    const ro = new ResizeObserver(updateWidth);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Fetch recent app names once for chip suggestions
  useEffect(() => {
    let disposed = false;
    api
      .getRecentWindows()
      .then((wins) => {
        if (disposed || !Array.isArray(wins)) return;
        const unique = Array.from(
          new Set(
            wins
              .map((w) => w.window?.appName?.trim())
              .filter(
                (name): name is string =>
                  Boolean(name) && !isSelfAppName(name)
              )
          )
        );
        setRecentAppNames(unique);
      })
      .catch(() => {});
    return () => {
      disposed = true;
    };
  }, []);

  // Keep toolbar-toggled Stealth flag synced in draft if changed externally
  useEffect(() => {
    if (dirtyExternalRef.current.excludeFromCapture > 0) return;
    setDraft((prev) => {
      if (prev.excludeFromCapture === settings.excludeFromCapture) return prev;
      const next = { ...prev, excludeFromCapture: settings.excludeFromCapture };
      latestDraftRef.current = next;
      return next;
    });
    setStealthCheck(null);
  }, [settings.excludeFromCapture]);

  // Keep Focused App Band voice-routing toggles and tray/hotkey Anchor Pill toggle synced
  // when changed externally while Settings is open so unrelated saves never revert them.
  useEffect(() => {
    const syncRouting = dirtyExternalRef.current.voiceAppRouting === 0;
    const syncAnchor = dirtyExternalRef.current.anchorPillEnabled === 0;
    if (!syncRouting && !syncAnchor) return;
    setDraft((prev) => {
      const nextRouting = syncRouting
        ? settings.voiceAppRouting
        : prev.voiceAppRouting;
      const sameRouting =
        prev.voiceAppRouting === nextRouting ||
        JSON.stringify(prev.voiceAppRouting) === JSON.stringify(nextRouting);
      const nextAnchorEnabled = syncAnchor
        ? settings.anchorPill?.enabled
        : prev.anchorPill?.enabled;
      const sameAnchor =
        nextAnchorEnabled === undefined ||
        prev.anchorPill?.enabled === nextAnchorEnabled;
      if (sameRouting && sameAnchor) return prev;
      const anchorBase = prev.anchorPill ?? settings.anchorPill;
      const next: AppSettings = {
        ...prev,
        voiceAppRouting: nextRouting,
        ...(nextAnchorEnabled !== undefined && anchorBase
          ? { anchorPill: { ...anchorBase, enabled: nextAnchorEnabled } }
          : {}),
      };
      latestDraftRef.current = next;
      return next;
    });
  }, [settings.voiceAppRouting, settings.anchorPill?.enabled]);

  const persistNormalized = useCallback(
    async (candidate: AppSettings) => {
      pendingDebouncedRef.current = false;
      if (saveInFlightRef.current) {
        queuedSaveRef.current = true;
        setSaveState("saving");
        setSaveError(null);
        return;
      }
      const seq = ++saveSeqRef.current;
      saveInFlightRef.current = true;
      queuedSaveRef.current = false;
      const dirtySnap = { ...dirtyExternalRef.current };
      setSaveState("saving");
      setSaveError(null);
      const live = latestSettingsRef.current;
      const payload: AppSettings = {
        ...candidate,
        watchingEnabled: live.watchingEnabled,
        clickThrough: live.clickThrough,
        mcpEnabled: live.mcpEnabled,
        enabledTools: live.enabledTools,
        enabledAdapters: live.enabledAdapters,
        disabledAdapters: live.disabledAdapters,
        excludeFromCapture:
          dirtySnap.excludeFromCapture > 0
            ? candidate.excludeFromCapture
            : live.excludeFromCapture,
        voiceAppRouting:
          dirtySnap.voiceAppRouting > 0
            ? candidate.voiceAppRouting
            : live.voiceAppRouting,
        ...(candidate.anchorPill
          ? {
              anchorPill: {
                ...candidate.anchorPill,
                enabled:
                  dirtySnap.anchorPillEnabled > 0
                    ? candidate.anchorPill.enabled
                    : (live.anchorPill?.enabled ?? candidate.anchorPill.enabled),
              },
            }
          : {}),
        dashcam: {
          ...DEFAULT_DASHCAM_SETTINGS,
          ...(candidate.dashcam ?? {}),
          paused: live.dashcam?.paused ?? candidate.dashcam?.paused ?? false,
          retentionHours: Math.max(
            1,
            Math.min(
              48,
              Math.round(
                candidate.dashcam?.retentionHours ||
                  DEFAULT_DASHCAM_SETTINGS.retentionHours
              )
            )
          ),
          textRetentionDays: Math.max(
            1,
            Math.min(
              365,
              Math.round(
                candidate.dashcam?.textRetentionDays ||
                  DEFAULT_DASHCAM_SETTINGS.textRetentionDays ||
                  14
              )
            )
          ),
          maxDiskMb: Math.max(
            50,
            Math.min(
              8192,
              Math.round(
                candidate.dashcam?.maxDiskMb ||
                  DEFAULT_DASHCAM_SETTINGS.maxDiskMb
              )
            )
          ),
          clipsDir: candidate.dashcam?.clipsDir?.trim() || null,
        },
      };
      let saveSucceeded = false;
      try {
        await onSaveSettings(payload, { close: false, silent: true });
        saveSucceeded = true;
        // Advance `latestSettingsRef.current` synchronously for locally saved fields that were
        // not superseded by an external prop render during Save #1, so a queued Save #2 draining
        // in `finally` (before React flushes `setSettings(saved)`) never reverts them.
        const curLive = latestSettingsRef.current;
        let updatedLive = curLive;
        if (
          dirtySnap.excludeFromCapture > 0 &&
          curLive.excludeFromCapture === live.excludeFromCapture
        ) {
          updatedLive = {
            ...updatedLive,
            excludeFromCapture: payload.excludeFromCapture,
          };
        }
        if (
          dirtySnap.voiceAppRouting > 0 &&
          (curLive.voiceAppRouting === live.voiceAppRouting ||
            JSON.stringify(curLive.voiceAppRouting) ===
              JSON.stringify(live.voiceAppRouting))
        ) {
          updatedLive = {
            ...updatedLive,
            voiceAppRouting: payload.voiceAppRouting,
          };
        }
        if (
          dirtySnap.anchorPillEnabled > 0 &&
          payload.anchorPill &&
          curLive.anchorPill?.enabled === live.anchorPill?.enabled
        ) {
          updatedLive = {
            ...updatedLive,
            anchorPill: curLive.anchorPill
              ? { ...curLive.anchorPill, enabled: payload.anchorPill.enabled }
              : payload.anchorPill,
          };
        }
        latestSettingsRef.current = updatedLive;
        if (!queuedSaveRef.current && seq === saveSeqRef.current) {
          setSaveState("saved");
          if (savedBadgeTimerRef.current !== null) {
            window.clearTimeout(savedBadgeTimerRef.current);
          }
          savedBadgeTimerRef.current = window.setTimeout(() => {
            savedBadgeTimerRef.current = null;
            setSaveState((cur) => (cur === "saved" ? "idle" : cur));
          }, 1800);
        }
      } catch (err) {
        if (!queuedSaveRef.current && seq === saveSeqRef.current) {
          setSaveState("error");
          setSaveError(String(err));
        }
      } finally {
        if (saveSucceeded) {
          dirtyExternalRef.current.excludeFromCapture = Math.max(
            0,
            dirtyExternalRef.current.excludeFromCapture -
              dirtySnap.excludeFromCapture
          );
          dirtyExternalRef.current.voiceAppRouting = Math.max(
            0,
            dirtyExternalRef.current.voiceAppRouting - dirtySnap.voiceAppRouting
          );
          dirtyExternalRef.current.anchorPillEnabled = Math.max(
            0,
            dirtyExternalRef.current.anchorPillEnabled -
              dirtySnap.anchorPillEnabled
          );
        }
        saveInFlightRef.current = false;
        if (queuedSaveRef.current) {
          queuedSaveRef.current = false;
          void persistNormalized(latestDraftRef.current);
        } else {
          // Reconcile any of the 3 externally-syncable fields whose local dirty count just
          // cleared against `latestSettingsRef.current` (handles failed saves or external
          // toggles that arrived while `dirty > 0`).
          const latestLive = latestSettingsRef.current;
          const syncStealth = dirtyExternalRef.current.excludeFromCapture === 0;
          const syncRouting = dirtyExternalRef.current.voiceAppRouting === 0;
          const syncAnchor = dirtyExternalRef.current.anchorPillEnabled === 0;
          if (syncStealth || syncRouting || syncAnchor) {
            setDraft((prev) => {
              const nextStealth = syncStealth
                ? latestLive.excludeFromCapture
                : prev.excludeFromCapture;
              const nextRouting = syncRouting
                ? latestLive.voiceAppRouting
                : prev.voiceAppRouting;
              const nextAnchorEnabled = syncAnchor
                ? latestLive.anchorPill?.enabled
                : prev.anchorPill?.enabled;
              const sameStealth = prev.excludeFromCapture === nextStealth;
              const sameRouting =
                prev.voiceAppRouting === nextRouting ||
                JSON.stringify(prev.voiceAppRouting) ===
                  JSON.stringify(nextRouting);
              const sameAnchor =
                nextAnchorEnabled === undefined ||
                prev.anchorPill?.enabled === nextAnchorEnabled;
              if (sameStealth && sameRouting && sameAnchor) return prev;
              const anchorBase = prev.anchorPill ?? latestLive.anchorPill;
              const reconciled: AppSettings = {
                ...prev,
                excludeFromCapture: nextStealth,
                voiceAppRouting: nextRouting,
                ...(nextAnchorEnabled !== undefined && anchorBase
                  ? {
                      anchorPill: {
                        ...anchorBase,
                        enabled: nextAnchorEnabled,
                      },
                    }
                  : {}),
              };
              latestDraftRef.current = reconciled;
              return reconciled;
            });
          }
        }
      }
    },
    [onSaveSettings]
  );

  const commitDraft = useCallback(
    (
      updater: (prev: AppSettings) => AppSettings,
      mode: "immediate" | "debounced" = "immediate"
    ) => {
      const prev = latestDraftRef.current;
      const next = updater(prev);
      if (next.excludeFromCapture !== prev.excludeFromCapture) {
        dirtyExternalRef.current.excludeFromCapture += 1;
      }
      if (
        next.voiceAppRouting !== prev.voiceAppRouting &&
        JSON.stringify(next.voiceAppRouting) !==
          JSON.stringify(prev.voiceAppRouting)
      ) {
        dirtyExternalRef.current.voiceAppRouting += 1;
      }
      if (next.anchorPill?.enabled !== prev.anchorPill?.enabled) {
        dirtyExternalRef.current.anchorPillEnabled += 1;
      }
      latestDraftRef.current = next;
      setDraft(next);
      if (saveTimerRef.current !== null) {
        window.clearTimeout(saveTimerRef.current);
        saveTimerRef.current = null;
      }
      if (mode === "immediate") {
        void persistNormalized(next);
      } else {
        pendingDebouncedRef.current = true;
        saveTimerRef.current = window.setTimeout(() => {
          saveTimerRef.current = null;
          void persistNormalized(latestDraftRef.current);
        }, 420);
      }
    },
    [persistNormalized]
  );

  const flushPendingSave = useCallback(() => {
    if (saveTimerRef.current !== null) {
      window.clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    if (pendingDebouncedRef.current) {
      void persistNormalized(latestDraftRef.current);
    }
  }, [persistNormalized]);

  // Cleanup timers + restore expanded window size on unmount
  useEffect(() => {
    return () => {
      if (keyToastTimerRef.current !== null) {
        window.clearTimeout(keyToastTimerRef.current);
      }
      if (highlightTimerRef.current !== null) {
        window.clearTimeout(highlightTimerRef.current);
      }
      if (savedBadgeTimerRef.current !== null) {
        window.clearTimeout(savedBadgeTimerRef.current);
      }
      if (saveTimerRef.current !== null) {
        window.clearTimeout(saveTimerRef.current);
        saveTimerRef.current = null;
      }
      if (pendingDebouncedRef.current) {
        void persistNormalized(latestDraftRef.current);
      }
      void api.setSettingsWindowExpanded(false);
    };
  }, [persistNormalized]);

  // Lazy-fetch tab-specific backend data
  useEffect(() => {
    let disposed = false;
    if (tab === "dashcam" || tab === "models") {
      void refreshEmbeddedLlmModels();
    }
    if (tab === "models") {
      void refreshResourceUsage();
      const pollId = window.setInterval(() => {
        if (!disposed) {
          void refreshResourceUsage();
        }
      }, 3000);
      return () => {
        disposed = true;
        window.clearInterval(pollId);
      };
    }
    if (tab === "dashcam") {
      void probeAnchorLocal();
    }
    if (tab === "agents" || tab === "developer") {
      api
        .getMcpConfigSnippet()
        .then((snippet) => {
          if (!disposed) setMcpSnippet(snippet);
        })
        .catch(() => {});
      api
        .getMcpClientsStatus()
        .then((clients) => {
          if (!disposed && Array.isArray(clients)) setMcpClients(clients);
        })
        .catch(() => {});
      if (typeof api.getMcpUsageStats === "function") {
        api
          .getMcpUsageStats()
          .then((stats) => {
            if (!disposed && stats) setMcpUsage(stats);
          })
          .catch(() => {});
      }
      if (tab === "developer" && typeof api.getPipelinePerfStats === "function") {
        api
          .getPipelinePerfStats()
          .then((report) => {
            if (!disposed && report) setPipelinePerf(report);
          })
          .catch(() => {});
      }
      if (tab === "developer" && typeof api.getMcpUsageAnalytics === "function") {
        api
          .getMcpUsageAnalytics(mcpAnalyticsDays)
          .then((summary) => {
            if (!disposed && summary) setMcpAnalytics(summary);
          })
          .catch(() => {});
      }
    }
    if (tab === "tools") {
      const listFn = api.listInstalledTools;
      if (typeof listFn === "function") {
        Promise.resolve(listFn())
          .then((tools) => {
            if (!disposed && Array.isArray(tools)) setInstalledTools(tools);
          })
          .catch(() => {});
      }
      const listAdaptersFn = api.listInstalledAdapters;
      if (typeof listAdaptersFn === "function") {
        Promise.resolve(listAdaptersFn())
          .then((adapters) => {
            if (!disposed && Array.isArray(adapters)) setInstalledAdapters(adapters);
          })
          .catch(() => {});
      }
      const resolveAdapterFn = api.resolveActiveAdapter;
      if (typeof resolveAdapterFn === "function") {
        Promise.resolve(resolveAdapterFn())
          .then((resolved) => {
            if (!disposed && resolved && typeof resolved.adapterId === "string") {
              setActiveAdapter(resolved);
            }
          })
          .catch(() => {});
      }
      if (typeof api.onHudEvent === "function") {
        let unlisten: (() => void) | null = null;
        void Promise.resolve(
          api.onHudEvent((evt) => {
            if (disposed) return;
            if (
              evt.type === "focusedWindowChanged" &&
              typeof api.resolveActiveAdapter === "function"
            ) {
              Promise.resolve(api.resolveActiveAdapter())
                .then((resolved) => {
                  if (!disposed && resolved && typeof resolved.adapterId === "string") {
                    setActiveAdapter(resolved);
                  }
                })
                .catch(() => {});
            } else if (
              evt.type === "adaptersUpdated" &&
              typeof api.listInstalledAdapters === "function"
            ) {
              Promise.resolve(api.listInstalledAdapters())
                .then((adapters) => {
                  if (!disposed && Array.isArray(adapters)) {
                    setInstalledAdapters(adapters);
                  }
                })
                .catch(() => {});
            }
          })
        )
          .then((fn) => {
            if (disposed) {
              fn?.();
            } else {
              unlisten = fn ?? null;
            }
          })
          .catch(() => {});
        return () => {
          disposed = true;
          unlisten?.();
        };
      }
    }
    if (tab === "voice" || tab === "developer") {
      api
        .listWhisperModels()
        .then((models) => {
          if (!disposed) setWhisperModels(models);
        })
        .catch(() => {});
      if (typeof api.getSmartTurnStatus === "function") {
        Promise.resolve(api.getSmartTurnStatus())
          .then((status) => {
            if (!disposed && status && typeof status.available === "boolean") {
              setSmartTurnStatus(status);
            }
          })
          .catch(() => {});
      }
      api
        .listAudioInputDevices()
        .then((devices) => {
          if (!disposed) setAudioInputDevices(devices);
        })
        .catch(() => {});
      api
        .getVoiceDatasetStats()
        .then((stats) => {
          if (!disposed) setVoiceDatasetStats(stats);
        })
        .catch(() => {});
      if (typeof api.getOwnerVoiceprintStatus === "function") {
        Promise.resolve(api.getOwnerVoiceprintStatus())
          .then((status) => {
            if (!disposed && status) setOwnerVoiceStatus(status);
          })
          .catch(() => {});
      }
      if (typeof api.getPersonalLoraStatus === "function") {
        Promise.resolve(api.getPersonalLoraStatus())
          .then((status) => {
            if (!disposed && status) setPersonalLoraStatus(status);
          })
          .catch(() => {});
      }
      api
        .getDevRecorderStats()
        .then((stats) => {
          if (!disposed) setDevRecorderStats(stats);
        })
        .catch(() => {});
    }
    return () => {
      disposed = true;
      if (
        ownerCaptureModeRef.current === "enroll" ||
        ownerCaptureModeRef.current === "test"
      ) {
        setOwnerCaptureMode("idle");
        if (typeof api.cancelOwnerVoiceCapture === "function") {
          void Promise.resolve(api.cancelOwnerVoiceCapture()).catch(() => {});
        }
      }
    };
  }, [tab, probeAnchorLocal, refreshEmbeddedLlmModels, refreshResourceUsage]);

  const primaryBaseUrlRef = useRef<string | null>(
    draft.primaryModel.baseUrl ?? null
  );
  primaryBaseUrlRef.current = draft.primaryModel.baseUrl ?? null;

  useEffect(() => {
    if (tab !== "models" || draft.primaryModel.provider === "embedded") {
      return;
    }
    setLiveModelsFilter("");
    void fetchLiveProviderModels(
      draft.primaryModel.provider,
      primaryBaseUrlRef.current,
      false
    );
  }, [
    tab,
    draft.primaryModel.provider,
    secretStatus.openai,
    secretStatus.anthropic,
    secretStatus.gemini,
    secretStatus.openaiCompatible,
    fetchLiveProviderModels,
  ]);

  // Whisper download progress events
  useEffect(() => {
    if (typeof api.onPersonalLoraStatus !== "function") return;
    let disposed = false;
    let unlistenLora: (() => void) | null = null;
    api
      .onPersonalLoraStatus((status) => {
        if (!disposed && status) setPersonalLoraStatus(status);
      })
      .then((fn) => {
        if (disposed) fn();
        else unlistenLora = fn;
      })
      .catch(() => {});
    return () => {
      disposed = true;
      unlistenLora?.();
    };
  }, []);

  // Whisper download progress events
  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | null = null;
    api
      .onHudEvent((evt) => {
        if (disposed) return;
        if (evt.type === "embeddedLlmDownloadProgress") {
          const d = evt.data;
          if (d.error) {
            setEmbeddedLlmError(d.error);
            setDownloadingEmbeddedLlmId(null);
            setEmbeddedLlmProgress(null);
          } else if (d.done) {
            setDownloadingEmbeddedLlmId(null);
            setEmbeddedLlmProgress(null);
            void refreshEmbeddedLlmModels();
            void probeAnchorLocal();
          } else {
            setEmbeddedLlmError(null);
            setDownloadingEmbeddedLlmId(d.modelId);
            setEmbeddedLlmProgress({
              modelId: d.modelId,
              downloadedBytes: d.downloadedBytes,
              totalBytes: d.totalBytes,
            });
          }
        }
        if (evt.type === "whisperDownloadProgress") {
          const d = evt.data;
          if (d.error) {
            setWhisperError(d.error);
            setDownloadingModelId(null);
            setDownloadProgress(null);
          } else if (d.done) {
            setDownloadingModelId(null);
            setDownloadProgress(null);
            refreshedModelDoneRef.current = d.modelId;
            api.listWhisperModels().then(setWhisperModels).catch(() => {});
          } else {
            setDownloadingModelId(d.modelId);
            setDownloadProgress({
              modelId: d.modelId,
              downloadedBytes: d.downloadedBytes,
              totalBytes: d.totalBytes,
            });
          }
        }
      })
      .then((fn) => {
        if (disposed) fn();
        else unlisten = fn;
      })
      .catch(() => {});
    return () => {
      disposed = true;
      if (unlisten) unlisten();
    };
  }, []);

  const handleToggleExpand = async () => {
    const next = !expandedWindow;
    setExpandedWindow(next);
    await api.setSettingsWindowExpanded(next);
  };

  const handleClose = () => {
    flushPendingSave();
    onClose();
  };

  const searchResults = useMemo(
    () => searchSettingsIndex(searchQuery),
    [searchQuery]
  );

  const jumpToSearchResult = useCallback((entry: SettingsSearchEntry) => {
    setTab(entry.tab);
    setHighlightedSettingId(entry.id);
    if (highlightTimerRef.current !== null) {
      window.clearTimeout(highlightTimerRef.current);
    }
    highlightTimerRef.current = window.setTimeout(() => {
      highlightTimerRef.current = null;
      setHighlightedSettingId(null);
    }, 2000);
    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        const target = scrollPaneRef.current?.querySelector(
          `[data-setting-id="${entry.id}"]`
        );
        if (target && typeof target.scrollIntoView === "function") {
          target.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      });
    });
  }, []);

  useEffect(() => {
    if (!initialSettingId) return;
    const entry = SETTINGS_SEARCH_INDEX.find((e) => e.id === initialSettingId);
    if (entry) {
      jumpToSearchResult(entry);
    }
  }, [initialSettingId, initialSettingNonce, jumpToSearchResult]);

  // Shortcut duplicate conflict map
  const shortcutConflicts = useMemo(() => {
    const seen = new Map<string, string[]>();
    for (const def of SHORTCUT_DEFINITIONS) {
      const raw = (draft.hotkeys[def.key] || def.defaultValue).trim().toLowerCase();
      if (!raw) continue;
      const list = seen.get(raw) ?? [];
      list.push(def.label);
      seen.set(raw, list);
    }
    const conflicts: Partial<Record<keyof HotkeyConfig, string>> = {};
    for (const def of SHORTCUT_DEFINITIONS) {
      const raw = (draft.hotkeys[def.key] || def.defaultValue).trim().toLowerCase();
      const labels = seen.get(raw);
      if (labels && labels.length > 1) {
        const other = labels.find((l) => l !== def.label);
        if (other) conflicts[def.key] = other;
      }
    }
    return conflicts;
  }, [draft.hotkeys]);

  const audioAppSuggestions = useMemo(
    () => [...DEFAULT_AUDIO_APP_SUGGESTIONS, ...recentAppNames],
    [recentAppNames]
  );

  const blockedAppSuggestions = useMemo(
    () => [...DEFAULT_BLOCKED_APP_SUGGESTIONS, ...recentAppNames],
    [recentAppNames]
  );

  const handleVerifyStealth = async () => {
    setVerifyingStealth(true);
    try {
      const res = await api.verifyStealth();
      setStealthCheck(res);
    } catch (err) {
      setStealthCheck({
        enabled: draft.excludeFromCapture,
        verified: false,
        windowServerHidden: false,
        screenCaptureKitChecked: false,
        screenCaptureKitHidden: false,
        dockAndMenuHidden: false,
        trayHidden: false,
        unprotectedWindowCount: 1,
        summary: `Verification failed: ${String(err)}`,
      });
    } finally {
      setVerifyingStealth(false);
    }
  };

  const handleRefreshAudioDevices = async () => {
    setRefreshingMics(true);
    try {
      const devices = await api.listAudioInputDevices();
      setAudioInputDevices(devices);
    } catch {
      // Ignore transient audio device enumeration errors
    } finally {
      setRefreshingMics(false);
    }
  };

  const handleDownloadWhisperModel = async (modelId: string) => {
    setWhisperError(null);
    setDownloadingModelId(modelId);
    refreshedModelDoneRef.current = null;
    try {
      await api.downloadWhisperModel(modelId);
      if (refreshedModelDoneRef.current !== modelId) {
        const updated = await api.listWhisperModels();
        setWhisperModels(updated);
      }
    } catch (err) {
      setWhisperError(String(err));
    } finally {
      setDownloadingModelId(null);
      setDownloadProgress(null);
    }
  };

  const handleDeleteWhisperModel = async (modelId: string) => {
    setWhisperError(null);
    try {
      const updated = await api.deleteWhisperModel(modelId);
      setWhisperModels(updated);
    } catch (err) {
      setWhisperError(String(err));
    }
  };

  const handleDeleteWhisperModelsBatch = async (modelIds: string[]) => {
    if (modelIds.length === 0) return;
    setWhisperError(null);
    try {
      let latest: WhisperModelInfo[] | null = null;
      for (const modelId of modelIds) {
        latest = await api.deleteWhisperModel(modelId);
      }
      if (latest) {
        setWhisperModels(latest);
      }
    } catch (err) {
      setWhisperError(String(err));
    }
  };

  const handleClearVoiceDataset = async () => {
    setClearingDataset(true);
    try {
      const stats = await api.clearVoiceDataset();
      setVoiceDatasetStats(stats);
      if (typeof api.getPersonalLoraStatus === "function") {
        api
          .getPersonalLoraStatus()
          .then((s) => setPersonalLoraStatus(s))
          .catch(() => {});
      }
    } catch (err) {
      setWhisperError(String(err));
    } finally {
      setClearingDataset(false);
    }
  };

  const handleRefreshPersonalLora = async () => {
    if (typeof api.getPersonalLoraStatus !== "function") return;
    setPersonalLoraBusy(true);
    try {
      const status = await api.getPersonalLoraStatus();
      setPersonalLoraStatus(status);
    } catch (err) {
      setPersonalLoraFeedback(String(err));
    } finally {
      setPersonalLoraBusy(false);
    }
  };

  const handleStartPersonalLora = async () => {
    if (typeof api.startPersonalLoraTraining !== "function") return;
    setPersonalLoraBusy(true);
    setPersonalLoraFeedback(null);
    try {
      const status = await api.startPersonalLoraTraining({
        allowBattery: true,
        force: false,
      });
      setPersonalLoraStatus(status);
    } catch (err) {
      setPersonalLoraFeedback(String(err));
    } finally {
      setPersonalLoraBusy(false);
    }
  };

  const handleRunPersonalLoraEval = async () => {
    if (typeof api.runPersonalLoraEval !== "function") return;
    setPersonalLoraBusy(true);
    setPersonalLoraFeedback(null);
    try {
      const status = await api.runPersonalLoraEval();
      setPersonalLoraStatus(status);
    } catch (err) {
      setPersonalLoraFeedback(String(err));
    } finally {
      setPersonalLoraBusy(false);
    }
  };

  const handleCancelPersonalLora = async () => {
    if (typeof api.cancelPersonalLoraTraining !== "function") return;
    setPersonalLoraBusy(true);
    try {
      const status = await api.cancelPersonalLoraTraining();
      setPersonalLoraStatus(status);
    } catch (err) {
      setPersonalLoraFeedback(String(err));
    } finally {
      setPersonalLoraBusy(false);
    }
  };

  const handleTogglePersonalLoraSchedule = async (enabled: boolean) => {
    if (typeof api.setPersonalLoraSchedule !== "function") return;
    setPersonalLoraBusy(true);
    setPersonalLoraFeedback(null);
    try {
      const status = await api.setPersonalLoraSchedule(enabled, false);
      setPersonalLoraStatus(status);
      setPersonalLoraFeedback(
        enabled
          ? "Background schedule enabled (checks every 2h when plugged in & idle)."
          : "Background schedule removed."
      );
    } catch (err) {
      setPersonalLoraFeedback(String(err));
    } finally {
      setPersonalLoraBusy(false);
    }
  };

  const handleToggleUsePersonalLoraModel = async (usePersonal: boolean) => {
    if (personalLoraStatus?.backendKind === "parakeet") {
      if (!usePersonal && typeof api.revertPersonalParakeetModel === "function") {
        setPersonalLoraBusy(true);
        setPersonalLoraFeedback(null);
        try {
          const status = await api.revertPersonalParakeetModel();
          setPersonalLoraStatus(status);
          setPersonalLoraFeedback("Reverted to stock Parakeet model.");
        } catch (err) {
          setPersonalLoraFeedback(String(err));
        } finally {
          setPersonalLoraBusy(false);
        }
      }
      return;
    }
    const targetPath = usePersonal
      ? personalLoraStatus?.promotedModelPath ?? null
      : null;
    commitDraft((prev) => ({
      ...prev,
      stt: {
        ...prev.stt,
        whisperModelPath: targetPath,
      },
    }));
    setPersonalLoraStatus((prev) =>
      prev ? { ...prev, usingPersonalModel: Boolean(targetPath) } : prev
    );
  };

  const handleClearLearnedVocab = async () => {
    setClearingLearnedVocab(true);
    try {
      const stats = await api.clearLearnedVocabulary();
      setVoiceDatasetStats(stats);
    } catch (err) {
      setWhisperError(String(err));
    } finally {
      setClearingLearnedVocab(false);
    }
  };

  const handleFlagDevIssue = async () => {
    setFlaggingDevIssue(true);
    setDevFlagFeedback(null);
    try {
      const res = await api.flagDevIssue({ seconds: 60 });
      setDevFlagFeedback(
        `Saved ${res.id} (${res.audioSeconds.toFixed(1)}s audio bundle)`
      );
      api.getDevRecorderStats().then(setDevRecorderStats).catch(() => {});
    } catch (err) {
      setWhisperError(String(err));
    } finally {
      setFlaggingDevIssue(false);
    }
  };

  const handleClearDevRecorderClips = async () => {
    setClearingDevClips(true);
    try {
      const stats = await api.clearDevRecorderClips();
      setDevRecorderStats(stats);
    } catch (err) {
      setWhisperError(String(err));
    } finally {
      setClearingDevClips(false);
    }
  };

  const showKeyToast = (text: string, isError: boolean, durationMs: number) => {
    if (keyToastTimerRef.current !== null) {
      window.clearTimeout(keyToastTimerRef.current);
    }
    setKeySavedToast({ text, isError });
    keyToastTimerRef.current = window.setTimeout(() => {
      keyToastTimerRef.current = null;
      setKeySavedToast(null);
    }, durationMs);
  };

  const handleSaveKeyForProvider = async (providerId: string) => {
    const trimmed = keyInput.trim();
    if (!trimmed || savingKey) return;
    setSavingKey(true);
    try {
      await onSaveSecret(providerId, trimmed);
      setKeyInput("");
      setEditingKeyProvider(null);
      showKeyToast(`Stored ${providerId} API key in OS Keychain`, false, 2600);
    } catch (err) {
      showKeyToast(`Failed to store key: ${String(err)}`, true, 4000);
    } finally {
      setSavingKey(false);
    }
  };

  const handleCopySnippet = async () => {
    if (!mcpSnippet) return;
    try {
      await api.copyToClipboard(mcpSnippet);
      triggerCopiedSnippet();
    } catch {
      // Clipboard write can fail outside native runtime
    }
  };

  const handleRotateMcpToken = async () => {
    if (rotatingMcpToken) return;
    setRotatingMcpToken(true);
    try {
      await api.rotateMcpToken();
      triggerRotatedMcpToken();
    } catch {
      // Best-effort UI feedback; error surfaced in backend logs
    } finally {
      setRotatingMcpToken(false);
    }
  };

  const addTriggerRule = () => {
    const id =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? `rule-${crypto.randomUUID()}`
        : `rule-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    commitDraft((prev) => {
      const newRule: TriggerRule = {
        id,
        name: "Custom Screen Trigger",
        enabled: true,
        appPattern: null,
        titlePattern: null,
        urlPattern: null,
        textRegex: "",
        useWatcherLlm: false,
        watcherPrompt: null,
        actionPrompt: "Summarize what just popped up and suggest the next step.",
        presetId: prev.activePresetId,
        targetOverride: null,
        webhookUrl: null,
        cooldownSecs: 45,
      };
      return { ...prev, triggerRules: [...prev.triggerRules, newRule] };
    }, "immediate");
  };

  const inputClass =
    "w-full select-text rounded-lg border border-white/12 bg-slate-950/80 px-2.5 py-1.5 text-[11px] text-slate-100 placeholder-slate-500 focus:border-sky-400/60 focus:outline-none";
  const labelClass =
    "block text-[10px] font-medium uppercase tracking-wider text-slate-400 mb-1";

  const showSidebar = isWideLayout || expandedWindow;

  const secretPresentMap: Record<string, boolean> = {
    openai: secretStatus.openai,
    anthropic: secretStatus.anthropic,
    gemini: secretStatus.gemini,
    deepgram: secretStatus.deepgram,
    openai_compatible: secretStatus.openaiCompatible,
  };

  const renderSearchBox = (compact?: boolean) => (
    <div className="relative">
      <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3 w-3 -translate-y-1/2 text-slate-500" />
      <input
        ref={searchInputRef}
        type="text"
        aria-label="Search settings"
        value={searchQuery}
        onChange={(e) => setSearchQuery(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Escape" && searchQuery) {
            e.preventDefault();
            e.stopPropagation();
            setSearchQuery("");
          } else if (e.key === "Enter" && searchResults.length > 0) {
            e.preventDefault();
            jumpToSearchResult(searchResults[0]);
          }
        }}
        placeholder="Search settings…"
        className={`w-full select-text rounded-lg border border-white/10 bg-slate-900/80 pl-7 pr-6 text-[11px] text-slate-100 placeholder-slate-500 focus:border-sky-400/55 focus:outline-none ${
          compact ? "py-1" : "py-1.5"
        }`}
      />
      {searchQuery && (
        <button
          type="button"
          aria-label="Clear settings search"
          onClick={() => setSearchQuery("")}
          className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded p-0.5 text-slate-400 hover:bg-white/10 hover:text-slate-100"
        >
          <X className="h-3 w-3" />
        </button>
      )}
    </div>
  );

  const renderSearchResultsList = () => {
    if (!searchQuery.trim()) return null;
    return (
      <div className="space-y-1">
        {searchResults.length === 0 ? (
          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-2.5 py-2 text-[10.5px] text-slate-500">
            No settings match &ldquo;{searchQuery.trim()}&rdquo;
          </div>
        ) : (
          searchResults.map((entry) => (
            <button
              key={entry.id}
              type="button"
              onClick={() => jumpToSearchResult(entry)}
              className={`flex w-full flex-col rounded-lg border px-2.5 py-1.5 text-left transition ${
                highlightedSettingId === entry.id
                  ? "border-sky-400/45 bg-sky-500/15"
                  : "border-white/[0.06] bg-white/[0.025] hover:border-white/15 hover:bg-white/[0.05]"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="truncate text-[11px] font-medium text-slate-100">
                  {entry.title}
                </span>
                <span className="shrink-0 rounded bg-white/[0.06] px-1.5 py-0.5 text-[9px] text-slate-400">
                  {entry.tabLabel}
                </span>
              </div>
              <span className="truncate text-[9.5px] text-slate-400">
                {entry.description}
              </span>
            </button>
          ))
        )}
      </div>
    );
  };

  return (
    <div
      ref={containerRef}
      className="flex flex-1 flex-col overflow-hidden border-t border-white/10 bg-slate-950/94"
    >
      {/* Top Settings Header */}
      <div className="flex items-center justify-between gap-2 border-b border-white/[0.08] px-3 py-2">
        <div className="flex min-w-0 items-center gap-2">
          <span className="text-[12px] font-semibold tracking-tight text-slate-100">
            Settings
          </span>
          {saveState === "saving" && (
            <span className="inline-flex items-center gap-1 rounded-full border border-white/10 bg-white/[0.05] px-2 py-0.5 text-[9.5px] text-slate-300">
              <Loader2 className="h-2.5 w-2.5 animate-spin text-sky-400" />
              Saving…
            </span>
          )}
          {saveState === "saved" && (
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-400/35 bg-emerald-500/15 px-2 py-0.5 text-[9.5px] font-medium text-emerald-200">
              <Check className="h-2.5 w-2.5" />
              Saved
            </span>
          )}
          {saveState === "error" && (
            <span className="inline-flex items-center gap-1 rounded-full border border-rose-400/35 bg-rose-500/15 px-2 py-0.5 text-[9.5px] font-medium text-rose-200">
              Save failed
            </span>
          )}
        </div>

        <div className="flex items-center gap-1">
          {onReplayWelcome && (
            <button
              type="button"
              onClick={onReplayWelcome}
              title="Open the first-run setup checklist (permissions & local models)"
              className="inline-flex items-center gap-1 rounded-md border border-sky-400/25 bg-sky-500/10 px-2 py-1 text-[10px] font-medium text-sky-200 transition hover:bg-sky-500/20 hover:text-white"
            >
              <Sparkles className="h-3 w-3 text-sky-300" />
              <span>Setup Checklist</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => void handleToggleExpand()}
            title={
              expandedWindow
                ? "Restore compact HUD size"
                : "Expand into spacious Preferences layout"
            }
            aria-label={
              expandedWindow ? "Compact settings view" : "Expand settings view"
            }
            className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.03] px-2 py-1 text-[10px] text-slate-300 transition hover:bg-white/10 hover:text-slate-100"
          >
            {expandedWindow ? (
              <>
                <Minimize2 className="h-3 w-3" />
                <span>Compact</span>
              </>
            ) : (
              <>
                <Maximize2 className="h-3 w-3" />
                <span>Expand</span>
              </>
            )}
          </button>
          <button
            type="button"
            onClick={handleClose}
            aria-label="Close settings"
            className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-slate-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Compact Top Navigation (when HUD width < 620px) */}
      {!showSidebar && (
        <div className="space-y-2 border-b border-white/[0.08] px-3 py-2">
          {renderSearchBox(true)}
          {searchQuery.trim() ? (
            <div className="max-h-40 overflow-y-auto pr-0.5">
              {renderSearchResultsList()}
            </div>
          ) : (
            <div className="flex flex-wrap items-center gap-1 pb-0.5">
              {NAV_ITEMS.map(({ id, shortLabel, icon: Icon }) => {
                const active = tab === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setTab(id)}
                    className={`inline-flex shrink-0 items-center gap-1 rounded-md px-2 py-1 text-[10.5px] font-medium transition ${
                      active
                        ? "border border-sky-400/35 bg-sky-500/20 text-sky-100"
                        : "border border-transparent text-slate-400 hover:bg-white/[0.05] hover:text-slate-200"
                    }`}
                  >
                    <Icon className="h-3 w-3" />
                    <span>{shortLabel}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Main Split Body */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        {/* Orca-Style Left Sidebar (when expanded / wide) */}
        {showSidebar && (
          <aside className="flex w-[184px] shrink-0 flex-col gap-2 border-r border-white/[0.08] bg-slate-950/60 p-2.5">
            {renderSearchBox(false)}
            <div className="hud-scroll flex-1 space-y-0.5 overflow-y-auto">
              {searchQuery.trim() ? (
                renderSearchResultsList()
              ) : (
                NAV_ITEMS.map(({ id, label, icon: Icon }) => {
                  const active = tab === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setTab(id)}
                      className={`flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[11px] font-medium transition ${
                        active
                          ? "bg-sky-500/18 text-sky-100 ring-1 ring-sky-400/35"
                          : "text-slate-400 hover:bg-white/[0.05] hover:text-slate-100"
                      }`}
                    >
                      <Icon
                        className={`h-3.5 w-3.5 shrink-0 ${
                          active ? "text-sky-300" : "text-slate-500"
                        }`}
                      />
                      <span className="truncate">{label}</span>
                    </button>
                  );
                })
              )}
            </div>
          </aside>
        )}

        {/* Right Scrollable Settings Content */}
        <div
          ref={scrollPaneRef}
          className="hud-scroll flex-1 space-y-3 overflow-y-auto p-3 text-[11px]"
        >
          {/* ===================== DASHCAM ===================== */}
          {tab === "dashcam" && (
            <>
              <SettingCard
                title="Always-On Dashcam Memory"
                description="Continuously indexes screen changes, active windows, and spoken system audio into a private, auto-pruning local history."
                icon={<Database className="h-3.5 w-3.5 text-emerald-400" />}
                right={
                  <span
                    className={`rounded-full border px-2 py-0.5 text-[9.5px] font-medium ${
                      dashcamStatus?.paused
                        ? "border-amber-400/35 bg-amber-500/15 text-amber-200"
                        : "border-emerald-400/35 bg-emerald-500/15 text-emerald-200"
                    }`}
                  >
                    {dashcamStatus?.paused ? "Paused" : "Live"}
                  </span>
                }
              >
                {dashcamStatus && (
                  <div className="py-2.5">
                    <div className="grid grid-cols-3 gap-1.5 rounded-lg border border-white/[0.07] bg-slate-950/60 p-2 text-[10px]">
                      <div>
                        <div className="text-slate-500">Snapshots</div>
                        <div className="font-mono font-semibold text-slate-100">
                          {dashcamStatus.snapshotCount}
                        </div>
                      </div>
                      <div>
                        <div className="text-slate-500">Transcript lines</div>
                        <div className="font-mono font-semibold text-slate-100">
                          {dashcamStatus.transcriptCount}
                        </div>
                      </div>
                      <div>
                        <div className="text-slate-500">Disk used</div>
                        <div className="font-mono font-semibold text-slate-100">
                          {(dashcamStatus.diskBytes / (1024 * 1024)).toFixed(1)}{" "}
                          / {dashcamStatus.maxDiskMb} MB
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                <SettingRow
                  settingId="dashcam-enabled"
                  highlighted={highlightedSettingId === "dashcam-enabled"}
                  title="Enable always-on screen & context history"
                  description="Powers instant HUD Ask recall and MCP timeline queries."
                >
                  <ToggleSwitch
                    tone="emerald"
                    ariaLabel="Enable always-on screen & context history"
                    checked={draft.dashcam?.enabled ?? true}
                    onChange={(enabled) =>
                      commitDraft((prev) => ({
                        ...prev,
                        dashcam: {
                          ...DEFAULT_DASHCAM_SETTINGS,
                          ...(prev.dashcam ?? {}),
                          enabled,
                        },
                      }))
                    }
                  />
                </SettingRow>

                <SettingRow
                  settingId="dashcam-auto-audio"
                  highlighted={highlightedSettingId === "dashcam-auto-audio"}
                  title="Auto-capture system audio when speech plays"
                  description="Off by default. Speech-gated locally; requires acknowledging local call-recording consent laws before enabling."
                >
                  <ToggleSwitch
                    tone="emerald"
                    ariaLabel="Auto-capture system audio when speech plays"
                    checked={draft.dashcam?.autoSystemAudio ?? false}
                    onChange={(autoSystemAudio) => {
                      if (
                        autoSystemAudio &&
                        !draft.dashcam?.recordingConsentAcknowledged
                      ) {
                        setConsentModalMode("autoSystemAudio");
                        return;
                      }
                      commitDraft((prev) => ({
                        ...prev,
                        dashcam: {
                          ...DEFAULT_DASHCAM_SETTINGS,
                          ...(prev.dashcam ?? {}),
                          autoSystemAudio,
                        },
                      }));
                    }}
                  />
                </SettingRow>
              </SettingCard>

              <SettingCard
                title="HUD Window Size"
                description="Choose the default expanded size for the HUD so your Activity Log and live Transcript are comfortable to read."
                icon={<Maximize2 className="h-3.5 w-3.5 text-sky-400" />}
              >
                <SettingRow
                  settingId="hud-window-size"
                  highlighted={highlightedSettingId === "hud-window-size"}
                  title="Default window size"
                  description="Applies immediately and whenever you expand the HUD. You can still drag the edges to resize anytime."
                  vertical
                >
                  <div
                    role="radiogroup"
                    aria-label="Default HUD window size"
                    className="grid grid-cols-2 gap-1.5"
                  >
                    {HUD_WINDOW_SIZE_PRESETS.map((preset) => {
                      const active =
                        (draft.hudWindowSize ?? "standard") === preset.id;
                      return (
                        <button
                          key={preset.id}
                          type="button"
                          role="radio"
                          aria-checked={active}
                          data-testid={`hud-window-size-${preset.id}`}
                          onClick={() => {
                            commitDraft((prev) => ({
                              ...prev,
                              hudWindowSize: preset.id,
                            }));
                            void api.applyHudWindowSizePreset?.(preset.id);
                          }}
                          className={`flex flex-col items-start rounded-lg border px-2.5 py-2 text-left transition ${
                            active
                              ? "border-sky-400/55 bg-sky-500/18 text-sky-50 ring-1 ring-sky-400/30"
                              : "border-white/10 bg-white/[0.03] text-slate-300 hover:border-white/20 hover:bg-white/[0.06] hover:text-white"
                          }`}
                        >
                          <div className="flex w-full items-center justify-between gap-1.5">
                            <span className="text-[11px] font-semibold">
                              {preset.label}
                            </span>
                            <span
                              className={`font-mono text-[9.5px] ${
                                active ? "text-sky-200" : "text-slate-400"
                              }`}
                            >
                              {preset.width}×{preset.height}
                            </span>
                          </div>
                          <span
                            className={`mt-0.5 text-[9.5px] leading-snug ${
                              active ? "text-sky-200/85" : "text-slate-500"
                            }`}
                          >
                            {preset.hint}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </SettingRow>
              </SettingCard>

              <SettingCard
                title="On-Page Anchor Pill"
                description="A quiet floating pill anchored to your active app—highlight any term to explain it, or glance at one tailored question in the bottom-right corner."
              >
                <SettingRow
                  settingId="anchor-pill-enabled"
                  highlighted={highlightedSettingId === "anchor-pill-enabled"}
                  title="Enable floating Anchor Pill"
                  description="Respects Stealth mode and Privacy Guard; dismisses with Esc or ×."
                >
                  <ToggleSwitch
                    tone="purple"
                    ariaLabel="Enable floating Anchor Pill"
                    checked={draft.anchorPill?.enabled ?? true}
                    onChange={(enabled) =>
                      commitDraft((prev) => ({
                        ...prev,
                        anchorPill: {
                          ...DEFAULT_ANCHOR_PILL_SETTINGS,
                          ...(prev.anchorPill ?? {}),
                          enabled,
                        },
                      }))
                    }
                  />
                </SettingRow>

                {(draft.anchorPill?.enabled ?? true) && (
                  <>
                    <SettingRow
                      title="Highlight-to-Ask (Smart Reading Mode)"
                      description="Float a compact Explain pill above read-only text and terminal output you highlight (articles, docs, messages, terminals) — automatically skips text inputs, code editors, and quick copy-paste, and fades away if untouched."
                    >
                      <ToggleSwitch
                        tone="purple"
                        ariaLabel="Highlight-to-Ask"
                        checked={draft.anchorPill?.highlightToAsk ?? true}
                        onChange={(highlightToAsk) =>
                          commitDraft((prev) => ({
                            ...prev,
                            anchorPill: {
                              ...DEFAULT_ANCHOR_PILL_SETTINGS,
                              ...(prev.anchorPill ?? {}),
                              highlightToAsk,
                            },
                          }))
                        }
                      />
                    </SettingRow>

                    <SettingRow
                      title="Right-click to Explain"
                      description="Also float the Explain pill above the native context menu when you right-click a word or element."
                    >
                      <ToggleSwitch
                        tone="purple"
                        ariaLabel="Right-click to Explain"
                        checked={draft.anchorPill?.rightClickToAsk ?? false}
                        onChange={(rightClickToAsk) =>
                          commitDraft((prev) => ({
                            ...prev,
                            anchorPill: {
                              ...DEFAULT_ANCHOR_PILL_SETTINGS,
                              ...(prev.anchorPill ?? {}),
                              rightClickToAsk,
                            },
                          }))
                        }
                      />
                    </SettingRow>

                    <SettingRow
                      title="Ambient corner pill"
                      description="After dwelling ~1.8 s on code, an article, or a thread, show one concrete question at the bottom-right."
                    >
                      <ToggleSwitch
                        tone="purple"
                        ariaLabel="Ambient corner pill"
                        checked={draft.anchorPill?.ambientPill ?? true}
                        onChange={(ambientPill) =>
                          commitDraft((prev) => ({
                            ...prev,
                            anchorPill: {
                              ...DEFAULT_ANCHOR_PILL_SETTINGS,
                              ...(prev.anchorPill ?? {}),
                              ambientPill,
                            },
                          }))
                        }
                      />
                    </SettingRow>

                    {(draft.anchorPill?.ambientPill ?? true) && (
                      <SettingRow
                        title="Pre-answer top question in background"
                        description="Runs strictly on your local open-source model so clicking the corner pill opens an instant 0 ms answer with zero cloud API cost."
                      >
                        <ToggleSwitch
                          tone="purple"
                          ariaLabel="Pre-answer top question in background"
                          checked={draft.anchorPill?.preAnswer ?? true}
                          onChange={(preAnswer) =>
                            commitDraft((prev) => ({
                              ...prev,
                              anchorPill: {
                                ...DEFAULT_ANCHOR_PILL_SETTINGS,
                                ...(prev.anchorPill ?? {}),
                                preAnswer,
                              },
                            }))
                          }
                        />
                      </SettingRow>
                    )}

                    <SettingRow
                      title="Bundled Local Open-Source Model"
                      description="Built-in on-device AI engine — runs locally on your GPU with no Ollama or cloud API keys required."
                      vertical
                    >
                      {(() => {
                        const localModel = {
                          ...DEFAULT_ANCHOR_LOCAL_MODEL,
                          ...(draft.anchorPill?.localModel ?? {}),
                        };
                        const providerVal: "embedded" | "ollama" | "openAiCompatible" =
                          localModel.provider === "ollama"
                            ? "ollama"
                            : localModel.provider === "openAiCompatible"
                              ? "openAiCompatible"
                              : "embedded";
                        const updateLocalModel = (
                          patch: Partial<typeof localModel>
                        ) =>
                          commitDraft((prev) => ({
                            ...prev,
                            anchorPill: {
                              ...DEFAULT_ANCHOR_PILL_SETTINGS,
                              ...(prev.anchorPill ?? {}),
                              localModel: {
                                ...DEFAULT_ANCHOR_LOCAL_MODEL,
                                ...(prev.anchorPill?.localModel ?? {}),
                                ...patch,
                              },
                            },
                          }));
                        const presetChips = Array.from(
                          new Set([
                            ...(anchorLocalStatus?.availableModels ?? []),
                            ...ANCHOR_LOCAL_MODEL_PRESETS,
                          ])
                        ).slice(0, 7);

                        return (
                          <div className="space-y-2.5">
                            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/10 bg-black/25 px-2.5 py-2">
                              <div className="min-w-0 text-[11px]">
                                {anchorLocalStatus?.reachable ? (
                                  <span className="font-medium text-emerald-300">
                                    {providerVal === "embedded"
                                      ? "Ready locally"
                                      : "Connected"}{" "}
                                    ·{" "}
                                    {anchorLocalStatus.resolvedModel ??
                                      localModel.model}
                                  </span>
                                ) : anchorLocalStatus ? (
                                  <span className="text-amber-300">
                                    {anchorLocalStatus.error ??
                                      "Local runtime not ready"}
                                  </span>
                                ) : (
                                  <span className="text-slate-400">
                                    100% on-device · zero external dependencies
                                  </span>
                                )}
                              </div>
                              <button
                                type="button"
                                onClick={() => {
                                  void refreshEmbeddedLlmModels();
                                  void probeAnchorLocal();
                                }}
                                disabled={anchorProbeLoading}
                                className="inline-flex items-center gap-1 rounded-md border border-white/15 bg-white/[0.06] px-2 py-1 text-[10.5px] font-medium text-slate-200 transition hover:bg-white/[0.12] disabled:opacity-50"
                              >
                                <RefreshCw
                                  className={`h-3 w-3 ${
                                    anchorProbeLoading ? "animate-spin" : ""
                                  }`}
                                />
                                <span>Check</span>
                              </button>
                            </div>

                            <div
                              className={
                                providerVal === "embedded"
                                  ? "space-y-1"
                                  : "grid grid-cols-2 gap-2"
                              }
                            >
                              <div className="space-y-1">
                                <label className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
                                  Local Runtime
                                </label>
                                <select
                                  value={providerVal}
                                  onChange={(e) => {
                                    const nextProvider = e.target
                                      .value as ProviderKind;
                                    if (nextProvider === "embedded") {
                                      updateLocalModel({
                                        provider: "embedded",
                                        model: "qwen3.5-4b-q4",
                                        baseUrl: null,
                                      });
                                    } else {
                                      updateLocalModel({
                                        provider: nextProvider,
                                        model:
                                          localModel.model.endsWith("-q4") ||
                                          !localModel.model.trim()
                                            ? "qwen3.5:4b"
                                            : localModel.model,
                                        baseUrl:
                                          nextProvider === "ollama"
                                            ? "http://127.0.0.1:11434"
                                            : "http://127.0.0.1:1234/v1",
                                      });
                                    }
                                  }}
                                  className="w-full rounded-lg border border-white/10 bg-black/35 px-2.5 py-1.5 text-[11.5px] text-slate-100 outline-none focus:border-purple-400/60"
                                >
                                  <option value="embedded">
                                    Built-in (On-device — Zero Setup)
                                  </option>
                                  <option value="ollama">
                                    Ollama (external local server)
                                  </option>
                                  <option value="openAiCompatible">
                                    LM Studio / llama.cpp / MLX (localhost)
                                  </option>
                                </select>
                              </div>

                              {providerVal !== "embedded" && (
                                <div className="space-y-1">
                                  <label className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
                                    Localhost Base URL
                                  </label>
                                  <input
                                    type="text"
                                    value={localModel.baseUrl ?? ""}
                                    onChange={(e) =>
                                      updateLocalModel({
                                        baseUrl: e.target.value,
                                      })
                                    }
                                    placeholder={
                                      providerVal === "ollama"
                                        ? "http://127.0.0.1:11434"
                                        : "http://127.0.0.1:1234/v1"
                                    }
                                    className="w-full rounded-lg border border-white/10 bg-black/35 px-2.5 py-1.5 font-mono text-[11px] text-slate-100 placeholder-slate-500 outline-none focus:border-purple-400/60"
                                  />
                                </div>
                              )}
                            </div>

                            {providerVal === "embedded" ? (
                              <div className="space-y-1.5">
                                <label className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
                                  Built-in Open-Weight Models (Apache-2.0)
                                </label>
                                {embeddedLlmError && (
                                  <div className="rounded-lg border border-rose-500/35 bg-rose-500/10 px-2.5 py-1.5 text-[10.5px] text-rose-200">
                                    {embeddedLlmError}
                                  </div>
                                )}
                                <div className="space-y-1.5">
                                  {(embeddedLlmModels.length > 0
                                    ? embeddedLlmModels
                                    : [
                                        {
                                          id: "qwen3.5-0.8b-q4",
                                          label:
                                            "Qwen3.5 0.8B (Ultra-Light, ~508 MB)",
                                          filename:
                                            "Qwen3.5-0.8B-Q4_K_M.gguf",
                                          sizeMb: 508,
                                          recommended: false,
                                          downloaded: false,
                                          path: "",
                                        },
                                        {
                                          id: "qwen3.5-2b-q4",
                                          label:
                                            "Qwen3.5 2B (Compact, ~1.2 GB)",
                                          filename:
                                            "Qwen3.5-2B-Q4_K_M.gguf",
                                          sizeMb: 1222,
                                          recommended: false,
                                          downloaded: false,
                                          path: "",
                                        },
                                        {
                                          id: "qwen3.5-4b-q4",
                                          label:
                                            "Qwen3.5 4B (Recommended, ~2.6 GB)",
                                          filename:
                                            "Qwen3.5-4B-Q4_K_M.gguf",
                                          sizeMb: 2614,
                                          recommended: true,
                                          downloaded: false,
                                          path: "",
                                        },
                                      ]
                                  ).map((m) => {
                                    const isSelected = localModel.model === m.id;
                                    const isDownloading =
                                      downloadingEmbeddedLlmId === m.id;
                                    const pct =
                                      isDownloading &&
                                      embeddedLlmProgress?.totalBytes
                                        ? Math.min(
                                            100,
                                            Math.round(
                                              (embeddedLlmProgress.downloadedBytes /
                                                embeddedLlmProgress.totalBytes) *
                                                100
                                            )
                                          )
                                        : null;
                                    return (
                                      <div
                                        key={m.id}
                                        className={`rounded-lg border px-2.5 py-2 transition ${
                                          isSelected
                                            ? "border-purple-400/50 bg-purple-500/10"
                                            : "border-white/10 bg-black/25 hover:border-white/20"
                                        }`}
                                      >
                                        <div className="flex items-center justify-between gap-2">
                                          <button
                                            type="button"
                                            onClick={() =>
                                              updateLocalModel({
                                                provider: "embedded",
                                                model: m.id,
                                                baseUrl: null,
                                              })
                                            }
                                            className="flex min-w-0 flex-1 items-center gap-2 text-left"
                                          >
                                            <span
                                              className={`h-2.5 w-2.5 shrink-0 rounded-full border ${
                                                isSelected
                                                  ? "border-purple-300 bg-purple-400"
                                                  : "border-slate-500 bg-transparent"
                                              }`}
                                            />
                                            <div className="min-w-0">
                                              <div className="truncate text-[11px] font-medium text-slate-100">
                                                {m.label}
                                              </div>
                                              <div className="font-mono text-[9.5px] text-slate-400">
                                                {m.id} · {m.sizeMb} MB
                                              </div>
                                            </div>
                                          </button>

                                          <div className="flex shrink-0 items-center gap-1.5">
                                            {m.downloaded ? (
                                              <>
                                                <span className="rounded-full border border-emerald-400/35 bg-emerald-500/15 px-1.5 py-0.5 text-[9.5px] font-medium text-emerald-200">
                                                  Ready
                                                </span>
                                                <button
                                                  type="button"
                                                  onClick={() =>
                                                    void handleDeleteEmbeddedLlm(
                                                      m.id
                                                    )
                                                  }
                                                  title="Delete downloaded weights"
                                                  className="rounded-md p-1 text-slate-400 transition hover:bg-rose-500/15 hover:text-rose-300"
                                                >
                                                  <Trash2 className="h-3 w-3" />
                                                </button>
                                              </>
                                            ) : isDownloading ? (
                                              <span className="inline-flex items-center gap-1 text-[10px] font-medium text-purple-200">
                                                <Loader2 className="h-3 w-3 animate-spin" />
                                                {pct !== null
                                                  ? `${pct}%`
                                                  : "Downloading…"}
                                              </span>
                                            ) : (
                                              <button
                                                type="button"
                                                onClick={() =>
                                                  void handleDownloadEmbeddedLlm(
                                                    m.id
                                                  )
                                                }
                                                disabled={
                                                  downloadingEmbeddedLlmId !==
                                                  null
                                                }
                                                className="inline-flex items-center gap-1 rounded-md border border-purple-400/35 bg-purple-500/15 px-2 py-1 text-[10px] font-medium text-purple-100 transition hover:bg-purple-500/25 disabled:opacity-50"
                                              >
                                                <Download className="h-3 w-3" />
                                                <span>Download</span>
                                              </button>
                                            )}
                                          </div>
                                        </div>
                                        {isDownloading && (
                                          <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                                            <div
                                              className="h-full rounded-full bg-purple-400 transition-all duration-200"
                                              style={{
                                                width: `${pct ?? 12}%`,
                                              }}
                                            />
                                          </div>
                                        )}
                                      </div>
                                    );
                                  })}
                                </div>
                              </div>
                            ) : (
                              <div className="space-y-1.5">
                                <label className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
                                  Model ID
                                </label>
                                <input
                                  type="text"
                                  value={localModel.model}
                                  onChange={(e) =>
                                    updateLocalModel({ model: e.target.value })
                                  }
                                  placeholder="qwen3.5:4b"
                                  className="w-full rounded-lg border border-white/10 bg-black/35 px-2.5 py-1.5 font-mono text-[11.5px] text-slate-100 placeholder-slate-500 outline-none focus:border-purple-400/60"
                                />
                                <div className="flex flex-wrap gap-1.5">
                                  {presetChips.map((m) => {
                                    const active = localModel.model === m;
                                    return (
                                      <button
                                        key={m}
                                        type="button"
                                        onClick={() =>
                                          updateLocalModel({ model: m })
                                        }
                                        className={`rounded-full border px-2 py-0.5 font-mono text-[10px] transition ${
                                          active
                                            ? "border-purple-400/60 bg-purple-500/20 text-purple-200"
                                            : "border-white/10 bg-white/[0.04] text-slate-300 hover:border-white/20 hover:text-white"
                                        }`}
                                      >
                                        {m}
                                      </button>
                                    );
                                  })}
                                </div>
                              </div>
                            )}
                          </div>
                        );
                      })()}
                    </SettingRow>
                  </>
                )}
              </SettingCard>

              <SettingCard
                title="Retention, Ignored Apps & Clips"
                description="Control rolling storage limits and exclude music or media players from auto-transcription."
              >
                <SettingRow
                  settingId="dashcam-retention"
                  highlighted={highlightedSettingId === "dashcam-retention"}
                  title="Retention & Disk Cap"
                  description="Pick a preset or enter a custom limit."
                  vertical
                >
                  <div className="grid grid-cols-2 gap-2.5">
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between">
                        <label
                          htmlFor="dashcam-retention-hours"
                          className="text-[10px] font-medium uppercase tracking-wider text-slate-400"
                        >
                          Frame retention (hours)
                        </label>
                        <div className="flex gap-1">
                          {[2, 4, 8, 24].map((hrs) => {
                            const active =
                              (draft.dashcam?.retentionHours ?? 8) === hrs;
                            return (
                              <button
                                key={hrs}
                                type="button"
                                onClick={() => {
                                  setRetentionHoursText(String(hrs));
                                  commitDraft((prev) => ({
                                    ...prev,
                                    dashcam: {
                                      ...DEFAULT_DASHCAM_SETTINGS,
                                      ...(prev.dashcam ?? {}),
                                      retentionHours: hrs,
                                    },
                                  }));
                                }}
                                className={`rounded px-1.5 py-0.5 text-[9.5px] font-medium transition ${
                                  active
                                    ? "bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/40"
                                    : "bg-white/[0.04] text-slate-400 hover:bg-white/[0.08] hover:text-slate-200"
                                }`}
                              >
                                {hrs}h
                              </button>
                            );
                          })}
                        </div>
                      </div>
                      <input
                        id="dashcam-retention-hours"
                        type="number"
                        min={1}
                        max={48}
                        value={retentionHoursText}
                        onChange={(e) => {
                          const raw = e.target.value;
                          setRetentionHoursText(raw);
                          const parsed = Number(raw);
                          if (Number.isFinite(parsed) && parsed >= 1) {
                            commitDraft(
                              (prev) => ({
                                ...prev,
                                dashcam: {
                                  ...DEFAULT_DASHCAM_SETTINGS,
                                  ...(prev.dashcam ?? {}),
                                  retentionHours: Math.max(
                                    1,
                                    Math.min(48, Math.round(parsed))
                                  ),
                                },
                              }),
                              "debounced"
                            );
                          }
                        }}
                        onBlur={flushPendingSave}
                        className={inputClass}
                      />
                    </div>

                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between">
                        <label
                          htmlFor="dashcam-max-disk-mb"
                          className="text-[10px] font-medium uppercase tracking-wider text-slate-400"
                        >
                          Disk cap (MB)
                        </label>
                        <div className="flex gap-1">
                          {[500, 1024, 2048, 4096].map((mb) => {
                            const active =
                              (draft.dashcam?.maxDiskMb ?? 2048) === mb;
                            return (
                              <button
                                key={mb}
                                type="button"
                                onClick={() => {
                                  setMaxDiskMbText(String(mb));
                                  commitDraft((prev) => ({
                                    ...prev,
                                    dashcam: {
                                      ...DEFAULT_DASHCAM_SETTINGS,
                                      ...(prev.dashcam ?? {}),
                                      maxDiskMb: mb,
                                    },
                                  }));
                                }}
                                className={`rounded px-1.5 py-0.5 text-[9.5px] font-medium transition ${
                                  active
                                    ? "bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/40"
                                    : "bg-white/[0.04] text-slate-400 hover:bg-white/[0.08] hover:text-slate-200"
                                }`}
                              >
                                {mb >= 1024 ? `${mb / 1024} GB` : `${mb}`}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                      <input
                        id="dashcam-max-disk-mb"
                        type="number"
                        min={50}
                        max={8192}
                        step={50}
                        value={maxDiskMbText}
                        onChange={(e) => {
                          const raw = e.target.value;
                          setMaxDiskMbText(raw);
                          const parsed = Number(raw);
                          if (Number.isFinite(parsed) && parsed >= 50) {
                            commitDraft(
                              (prev) => ({
                                ...prev,
                                dashcam: {
                                  ...DEFAULT_DASHCAM_SETTINGS,
                                  ...(prev.dashcam ?? {}),
                                  maxDiskMb: Math.max(
                                    50,
                                    Math.min(8192, Math.round(parsed))
                                  ),
                                },
                              }),
                              "debounced"
                            );
                          }
                        }}
                        onBlur={flushPendingSave}
                        className={inputClass}
                      />
                    </div>

                    <div className="col-span-2 space-y-1.5">
                      <div className="flex items-center justify-between">
                        <label
                          htmlFor="dashcam-text-retention-days"
                          className="text-[10px] font-medium uppercase tracking-wider text-slate-400"
                        >
                          Text &amp; OCR retention (days)
                        </label>
                        <div className="flex gap-1">
                          {[3, 7, 14, 30].map((days) => {
                            const active =
                              (draft.dashcam?.textRetentionDays ?? 14) === days;
                            return (
                              <button
                                key={days}
                                type="button"
                                onClick={() => {
                                  setTextRetentionDaysText(String(days));
                                  commitDraft((prev) => ({
                                    ...prev,
                                    dashcam: {
                                      ...DEFAULT_DASHCAM_SETTINGS,
                                      ...(prev.dashcam ?? {}),
                                      textRetentionDays: days,
                                    },
                                  }));
                                }}
                                className={`rounded px-1.5 py-0.5 text-[9.5px] font-medium transition ${
                                  active
                                    ? "bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/40"
                                    : "bg-white/[0.04] text-slate-400 hover:bg-white/[0.08] hover:text-slate-200"
                                }`}
                              >
                                {days}d
                              </button>
                            );
                          })}
                        </div>
                      </div>
                      <input
                        id="dashcam-text-retention-days"
                        type="number"
                        min={1}
                        max={365}
                        value={textRetentionDaysText}
                        onChange={(e) => {
                          const raw = e.target.value;
                          setTextRetentionDaysText(raw);
                          const parsed = Number(raw);
                          if (Number.isFinite(parsed) && parsed >= 1) {
                            commitDraft(
                              (prev) => ({
                                ...prev,
                                dashcam: {
                                  ...DEFAULT_DASHCAM_SETTINGS,
                                  ...(prev.dashcam ?? {}),
                                  textRetentionDays: Math.max(
                                    1,
                                    Math.min(365, Math.round(parsed))
                                  ),
                                },
                              }),
                              "debounced"
                            );
                          }
                        }}
                        onBlur={flushPendingSave}
                        className={inputClass}
                      />
                    </div>
                  </div>
                </SettingRow>

                <SettingRow
                  settingId="dashcam-ignored-apps"
                  highlighted={highlightedSettingId === "dashcam-ignored-apps"}
                  htmlFor="dashcam-ignored-apps"
                  title="Ignored audio apps"
                  description="Skip automatic system-audio transcription when these apps are active. Press Enter or comma to add."
                  vertical
                >
                  <ChipInput
                    id="dashcam-ignored-apps"
                    ariaLabel="Ignored audio apps"
                    values={
                      draft.dashcam?.ignoredAudioApps ??
                      DEFAULT_DASHCAM_SETTINGS.ignoredAudioApps
                    }
                    onChange={(ignoredAudioApps) =>
                      commitDraft((prev) => ({
                        ...prev,
                        dashcam: {
                          ...DEFAULT_DASHCAM_SETTINGS,
                          ...(prev.dashcam ?? {}),
                          ignoredAudioApps,
                        },
                      }))
                    }
                    placeholder="Type app name (e.g. Spotify, Podcasts)…"
                    suggestions={audioAppSuggestions}
                    suggestionsLabel="Quick add"
                    emptyHint="No ignored audio apps — all system speech will be captured."
                  />
                </SettingRow>

                <SettingRow
                  settingId="dashcam-clips-dir"
                  highlighted={highlightedSettingId === "dashcam-clips-dir"}
                  htmlFor="dashcam-clips-dir"
                  title="Saved clips folder"
                  description={`Leave blank for default: ~/Documents/${BRAND.clipsFolderName}/Clips`}
                  vertical
                >
                  <PathPickerRow
                    id="dashcam-clips-dir"
                    kind="directory"
                    prompt="Choose folder for exported Dashcam clips"
                    value={draft.dashcam?.clipsDir ?? ""}
                    placeholder={`~/Documents/${BRAND.clipsFolderName}/Clips (default)`}
                    onChange={(nextPath) =>
                      commitDraft(
                        (prev) => ({
                          ...prev,
                          dashcam: {
                            ...DEFAULT_DASHCAM_SETTINGS,
                            ...(prev.dashcam ?? {}),
                            clipsDir: nextPath.trim() || null,
                          },
                        }),
                        "immediate"
                      )
                    }
                    onPick={api.pickLocalPath}
                    onReveal={api.revealLocalPath}
                  />
                </SettingRow>
              </SettingCard>
            </>
          )}

          {/* ===================== VOICE & DICTATION ===================== */}
          {tab === "voice" && (
            <>
              <SettingCard
                title="Microphone & Speech-to-Text"
                description={`Push-to-Talk hotkey: ${formatHotkey(
                  draft.hotkeys.pushToTalk,
                  "Alt+Space",
                  isMac
                )}`}
                icon={<Mic className="h-3.5 w-3.5 text-sky-300" />}
                right={
                  <button
                    type="button"
                    onClick={handleRefreshAudioDevices}
                    disabled={refreshingMics}
                    className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-0.5 text-[10px] text-slate-300 transition hover:bg-white/10 disabled:opacity-50"
                  >
                    <RefreshCw
                      className={`h-2.5 w-2.5 ${refreshingMics ? "animate-spin" : ""}`}
                    />
                    Refresh Mics
                  </button>
                }
              >
                <SettingRow
                  settingId="voice-mic"
                  highlighted={highlightedSettingId === "voice-mic"}
                  title="Microphone Input"
                  description="Used for Push-to-Talk, Always-On Voice, and your voice in Record Mode."
                  vertical
                >
                  {(() => {
                    const defaultMic = audioInputDevices.find((d) => d.isDefault);
                    const selectedMic = draft.stt.inputDevice || "";
                    const selectedMissing =
                      selectedMic !== "" &&
                      !audioInputDevices.some((d) => d.name === selectedMic);
                    return (
                      <select
                        aria-label="Microphone Input"
                        className={inputClass}
                        value={selectedMic}
                        onChange={(e) =>
                          commitDraft((prev) => ({
                            ...prev,
                            stt: {
                              ...prev.stt,
                              inputDevice: e.target.value || null,
                            },
                          }))
                        }
                      >
                        <option value="">
                          {defaultMic
                            ? `System Default (${defaultMic.name})`
                            : "System Default"}
                        </option>
                        {selectedMissing && (
                          <option value={selectedMic}>
                            {selectedMic} (Disconnected — uses System Default)
                          </option>
                        )}
                        {audioInputDevices.map((dev) => (
                          <option key={dev.name} value={dev.name}>
                            {dev.name}
                            {dev.isDefault ? " (System Default)" : ""}
                          </option>
                        ))}
                      </select>
                    );
                  })()}
                </SettingRow>

                <SettingRow
                  settingId="voice-stt-provider"
                  highlighted={highlightedSettingId === "voice-stt-provider"}
                  title="Speech-to-Text Engine"
                  description="Runs 100% locally on your device with no API key (Parakeet TDT by default, or Whisper for multilingual)."
                  vertical
                >
                  <div className="space-y-2.5">
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className={labelClass}>Provider</label>
                        <select
                          className={inputClass}
                          value={draft.stt.provider}
                          onChange={(e) => {
                            const provider = e.target.value as SttProviderKind;
                            commitDraft((prev) => ({
                              ...prev,
                              stt: {
                                ...prev.stt,
                                provider,
                                model:
                                  provider === "localWhisper"
                                    ? "parakeet-tdt-0.6b-v2"
                                    : provider === "appleSpeech"
                                      ? "on-device"
                                      : provider === "deepgram"
                                        ? "nova-2"
                                        : provider === "localWhisperCli"
                                          ? "ggml-base.en"
                                          : "whisper-1",
                                streamingModel:
                                  provider === "localWhisper"
                                    ? null
                                    : prev.stt.streamingModel,
                              },
                            }));
                          }}
                        >
                          <option value="localWhisper">
                            Built-in Local (Offline — Parakeet / Whisper)
                          </option>
                          <option value="openAiCompatible">
                            OpenAI / Groq / Whisper HTTP
                          </option>
                          <option value="deepgram">Deepgram Nova</option>
                          <option value="localWhisperCli">
                            External whisper-cli
                          </option>
                          <option value="appleSpeech">
                            Apple Speech (macOS Dictation)
                          </option>
                        </select>
                      </div>
                      <div>
                        <label className={labelClass}>
                          {draft.stt.provider === "appleSpeech"
                            ? "Default Locale"
                            : draft.stt.provider === "localWhisper"
                              ? "Default Language"
                              : "Model / Language"}
                        </label>
                        <div className="flex gap-1.5">
                          {draft.stt.provider !== "appleSpeech" &&
                            draft.stt.provider !== "localWhisper" && (
                              <input
                                className={inputClass}
                                value={draft.stt.model}
                                onChange={(e) =>
                                  commitDraft(
                                    (prev) => ({
                                      ...prev,
                                      stt: { ...prev.stt, model: e.target.value },
                                    }),
                                    "debounced"
                                  )
                                }
                                onBlur={flushPendingSave}
                              />
                            )}
                          {draft.stt.provider === "appleSpeech" ? (
                            <input
                              aria-label="Default dictation language"
                              className={inputClass}
                              value={draft.stt.language}
                              placeholder="en-US"
                              onChange={(e) =>
                                commitDraft(
                                  (prev) => ({
                                    ...prev,
                                    stt: { ...prev.stt, language: e.target.value },
                                  }),
                                  "debounced"
                                )
                              }
                              onBlur={flushPendingSave}
                            />
                          ) : (
                            (() => {
                              const selectVal = resolveSttLanguageSelectValue(
                                draft.stt.language
                              );
                              return (
                                <>
                                  <select
                                    aria-label="Default dictation language"
                                    className={
                                      draft.stt.provider === "localWhisper"
                                        ? inputClass
                                        : "w-36 rounded-lg border border-white/12 bg-slate-950/80 px-2 py-1.5 text-[11px] text-slate-100"
                                    }
                                    value={selectVal}
                                    onChange={(e) => {
                                      const next = e.target.value;
                                      if (next === "custom") {
                                        commitDraft(
                                          (prev) => ({
                                            ...prev,
                                            stt: { ...prev.stt, language: "sv" },
                                          }),
                                          "immediate"
                                        );
                                        return;
                                      }
                                      commitDraft(
                                        (prev) => ({
                                          ...prev,
                                          stt: { ...prev.stt, language: next },
                                        }),
                                        "immediate"
                                      );
                                    }}
                                  >
                                    {STT_LANGUAGE_PRESETS.map((lang) => (
                                      <option key={lang.code} value={lang.code}>
                                        {lang.label}
                                      </option>
                                    ))}
                                    <option value="custom">Custom code…</option>
                                  </select>
                                  {selectVal === "custom" && (
                                    <input
                                      aria-label="Custom language code"
                                      className="w-20 rounded-lg border border-white/12 bg-slate-950/80 px-2 py-1.5 text-[11px] text-slate-100"
                                      value={draft.stt.language}
                                      placeholder="e.g. sv"
                                      onChange={(e) =>
                                        commitDraft(
                                          (prev) => ({
                                            ...prev,
                                            stt: {
                                              ...prev.stt,
                                              language: e.target.value,
                                            },
                                          }),
                                          "debounced"
                                        )
                                      }
                                      onBlur={flushPendingSave}
                                    />
                                  )}
                                </>
                              );
                            })()
                          )}
                        </div>
                      </div>
                    </div>

                    {draft.stt.provider === "localWhisper" ? (
                      (() => {
                        const PARAKEET_TDT_V2_ID = "parakeet-tdt-0.6b-v2";
                        const isParakeetId = (id?: string | null) =>
                          Boolean(
                            id && id.trim().toLowerCase().startsWith("parakeet")
                          );
                        const usingParakeet = isParakeetId(draft.stt.model);
                        const visibleModels = whisperModels.filter((m) =>
                          usingParakeet ? isParakeetId(m.id) : !isParakeetId(m.id)
                        );
                        const activeStreamingId = draft.stt.streamingModel?.trim() || "";
                        const unusedOtherEngineModels = whisperModels.filter(
                          (m) =>
                            m.downloaded &&
                            (usingParakeet ? !isParakeetId(m.id) : isParakeetId(m.id)) &&
                            m.id !== activeStreamingId
                        );
                        const unusedOtherEngineMb = unusedOtherEngineModels.reduce(
                          (sum, m) => sum + (m.sizeMb || 0),
                          0
                        );
                        const rawLang = (draft.stt.language || "en").trim().toLowerCase();
                        const isEnglishLang =
                          !rawLang ||
                          rawLang === "en" ||
                          rawLang.startsWith("en-") ||
                          rawLang.startsWith("en_");
                        const handleSwitchLocalEngine = (nextEngine: string) => {
                          if (nextEngine === "parakeet") {
                            if (!isParakeetId(draft.stt.model) && draft.stt.model) {
                              lastWhisperModelRef.current = draft.stt.model;
                              lastWhisperStreamingModelRef.current =
                                draft.stt.streamingModel ?? null;
                            }
                            commitDraft((prev) => ({
                              ...prev,
                              stt: {
                                ...prev.stt,
                                model: PARAKEET_TDT_V2_ID,
                                whisperModelPath: null,
                                streamingModel: "same",
                              },
                            }));
                          } else {
                            const nonParakeet = whisperModels.filter(
                              (m) => !isParakeetId(m.id)
                            );
                            const preferredDownloaded =
                              nonParakeet.find(
                                (m) =>
                                  m.downloaded && m.id === "large-v3-turbo-q8_0"
                              ) ??
                              nonParakeet.find((m) => m.downloaded);
                            const fallbackWhisperModel =
                              lastWhisperModelRef.current ||
                              preferredDownloaded?.id ||
                              "large-v3-turbo-q8_0";
                            const restoredStreaming =
                              lastWhisperStreamingModelRef.current !== undefined
                                ? lastWhisperStreamingModelRef.current
                                : draft.stt.streamingModel === "same"
                                  ? null
                                  : (draft.stt.streamingModel ?? null);
                            commitDraft((prev) => ({
                              ...prev,
                              stt: {
                                ...prev.stt,
                                model: fallbackWhisperModel,
                                streamingModel: restoredStreaming,
                              },
                            }));
                          }
                        };
                        return (
                      <div className="space-y-2">
                        <div className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.08] bg-slate-950/60 px-2.5 py-2">
                          <div className="min-w-0">
                            <div className="text-[11px] font-medium text-slate-100">
                              Local Speech Engine
                            </div>
                            <div className="text-[10px] text-slate-400">
                              {usingParakeet
                                ? "NVIDIA Parakeet TDT (default — fast local CPU, single-model)"
                                : "Built-in Whisper (local GPU, multilingual)"}
                            </div>
                          </div>
                          <SegmentedControl
                            size="xs"
                            ariaLabel="Local Speech Engine"
                            value={usingParakeet ? "parakeet" : "whisper"}
                            options={[
                              { value: "parakeet", label: "Parakeet TDT" },
                              { value: "whisper", label: "Whisper" },
                            ]}
                            onChange={handleSwitchLocalEngine}
                          />
                        </div>

                        {usingParakeet && !isEnglishLang && (
                          <div className="flex items-center justify-between gap-2 rounded-lg border border-amber-400/30 bg-amber-500/10 px-2.5 py-1.5 text-[10px] text-amber-100">
                            <span>
                              Parakeet TDT is English-only. Switch to Whisper for non-English dictation.
                            </span>
                            <button
                              type="button"
                              onClick={() => handleSwitchLocalEngine("whisper")}
                              className="shrink-0 rounded-md border border-amber-300/35 bg-amber-400/15 px-2 py-0.5 text-[10px] font-medium text-amber-100 hover:bg-amber-400/25"
                            >
                              Switch to Whisper
                            </button>
                          </div>
                        )}

                        {usingParakeet && (
                          <div className="rounded-lg border border-sky-400/25 bg-sky-500/[0.08] px-2.5 py-1.5 text-[10px] leading-relaxed text-sky-100/90">
                            100% local on CPU (English, automatic punctuation &amp;
                            casing). Handles both live streaming and final polish in a
                            single ~616 MB model with zero GPU contention.
                          </div>
                        )}

                        <div className="flex items-center justify-between">
                          <span className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
                            {usingParakeet
                              ? "Built-in Parakeet Model"
                              : "Built-in Whisper Models"}
                          </span>
                          <button
                            type="button"
                            onClick={() =>
                              api
                                .listWhisperModels()
                                .then(setWhisperModels)
                                .catch(() => {})
                            }
                            className="inline-flex items-center gap-1 text-[10px] text-slate-400 hover:text-slate-200"
                          >
                            <RefreshCw className="h-2.5 w-2.5" />
                            Refresh
                          </button>
                        </div>

                        <div className="space-y-1">
                          {visibleModels.map((m) => {
                            const isSelected = draft.stt.model === m.id;
                            const isDownloading = downloadingModelId === m.id;
                            const pct =
                              isDownloading &&
                              downloadProgress?.modelId === m.id &&
                              downloadProgress.totalBytes &&
                              downloadProgress.totalBytes > 0
                                ? Math.min(
                                    100,
                                    Math.round(
                                      (downloadProgress.downloadedBytes /
                                        downloadProgress.totalBytes) *
                                        100
                                    )
                                  )
                                : null;
                            return (
                              <div
                                key={m.id}
                                className={`rounded-lg border px-2.5 py-1.5 text-[10.5px] transition ${
                                  isSelected
                                    ? "border-sky-400/45 bg-sky-500/12"
                                    : "border-white/[0.07] bg-slate-950/60 hover:border-white/15"
                                }`}
                              >
                                <div className="flex items-center justify-between gap-2">
                                  <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2">
                                    <input
                                      type="radio"
                                      name="whisperModel"
                                      checked={isSelected}
                                      onChange={() =>
                                        commitDraft((prev) => ({
                                          ...prev,
                                          stt: {
                                            ...prev.stt,
                                            model: m.id,
                                            whisperModelPath: null,
                                          },
                                        }))
                                      }
                                      className="accent-sky-400"
                                    />
                                    <span className="truncate font-medium text-slate-100">
                                      {m.label}
                                    </span>
                                    <span className="shrink-0 text-[10px] text-slate-400">
                                      {m.sizeMb} MB
                                    </span>
                                  </label>
                                  <div className="flex shrink-0 items-center gap-1">
                                    {m.downloaded ? (
                                      <>
                                        <span className="inline-flex items-center gap-0.5 rounded-full border border-emerald-400/35 bg-emerald-500/15 px-1.5 py-0.5 text-[9px] text-emerald-200">
                                          <Check className="h-2.5 w-2.5" />
                                          Ready
                                        </span>
                                        <button
                                          type="button"
                                          onClick={() =>
                                            handleDeleteWhisperModel(m.id)
                                          }
                                          title="Delete downloaded model"
                                          className="rounded p-0.5 text-slate-400 hover:bg-rose-500/20 hover:text-rose-200"
                                        >
                                          <Trash2 className="h-3 w-3" />
                                        </button>
                                      </>
                                    ) : (
                                      <button
                                        type="button"
                                        disabled={downloadingModelId !== null}
                                        onClick={() =>
                                          handleDownloadWhisperModel(m.id)
                                        }
                                        className="inline-flex items-center gap-1 rounded-md border border-sky-400/35 bg-sky-500/15 px-2 py-0.5 text-[10px] font-medium text-sky-100 hover:bg-sky-500/25 disabled:opacity-50"
                                      >
                                        <Download className="h-2.5 w-2.5" />
                                        {isDownloading
                                          ? pct !== null
                                            ? `${pct}%`
                                            : "…"
                                          : "Download"}
                                      </button>
                                    )}
                                  </div>
                                </div>
                                {isDownloading && (
                                  <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-white/10">
                                    <div
                                      className="h-full bg-sky-400 transition-all"
                                      style={{ width: `${pct ?? 15}%` }}
                                    />
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </div>

                        {unusedOtherEngineModels.length > 0 && (
                          <div className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.08] bg-slate-950/50 px-2.5 py-1.5 text-[10px] text-slate-300">
                            <span>
                              {unusedOtherEngineModels.length} unused{" "}
                              {usingParakeet ? "Whisper" : "Parakeet"}{" "}
                              {unusedOtherEngineModels.length === 1 ? "model" : "models"} on
                              disk (~
                              {unusedOtherEngineMb >= 1000
                                ? `${(unusedOtherEngineMb / 1024).toFixed(1)} GB`
                                : `${Math.round(unusedOtherEngineMb)} MB`}
                              )
                            </span>
                            <button
                              type="button"
                              disabled={downloadingModelId !== null}
                              onClick={() =>
                                void handleDeleteWhisperModelsBatch(
                                  unusedOtherEngineModels.map((m) => m.id)
                                )
                              }
                              className="inline-flex shrink-0 items-center gap-1 rounded-md border border-rose-400/30 bg-rose-500/12 px-2 py-0.5 text-[10px] font-medium text-rose-200 hover:bg-rose-500/22 disabled:opacity-50"
                            >
                              <Trash2 className="h-2.5 w-2.5" />
                              Remove unused
                            </button>
                          </div>
                        )}

                        {whisperError && (
                          <div className="rounded-lg border border-rose-400/30 bg-rose-500/15 p-1.5 text-[10px] text-rose-200">
                            {whisperError}
                          </div>
                        )}

                        <div className="space-y-1 rounded-lg border border-sky-400/20 bg-sky-500/[0.06] p-2">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-[10.5px] font-medium text-sky-100">
                              Live Streaming Model
                            </span>
                            <span className="rounded-full border border-sky-400/30 bg-sky-500/15 px-1.5 py-[1px] text-[9px] text-sky-200">
                              Low Latency
                            </span>
                          </div>
                          <select
                            className={inputClass}
                            value={draft.stt.streamingModel || "auto"}
                            onChange={(e) => {
                              const val = e.target.value;
                              commitDraft((prev) => ({
                                ...prev,
                                stt: {
                                  ...prev.stt,
                                  streamingModel: val === "auto" ? null : val,
                                },
                              }));
                            }}
                          >
                            {usingParakeet ? (
                              <>
                                <option value="same">
                                  Same as Parakeet TDT (Recommended — Single Model)
                                </option>
                                <option value="auto">
                                  Auto (Single-model Parakeet TDT)
                                </option>
                                <option value="small.en-q5_1">
                                  Small Compact English (181 MB) — Whisper Live → Parakeet Final
                                </option>
                              </>
                            ) : (
                              <>
                                <option value="auto">
                                  Auto (Fast live model → Primary final model)
                                </option>
                                <option value="small.en-q5_1">
                                  Small Compact English (181 MB) — Recommended Live
                                </option>
                                <option value="small-q5_1">
                                  Small Compact Multilingual (181 MB) — Multilingual Live
                                </option>
                                <option value="base.en-q5_1">
                                  Base Compact English (57 MB) — Fast & Light
                                </option>
                                <option value="base-q5_1">
                                  Base Compact Multilingual (57 MB) — Compact Multilingual
                                </option>
                                <option value="tiny.en-q5_1">
                                  Tiny Compact English (31 MB) — Ultra-Light Live
                                </option>
                                <option value="tiny.en">
                                  Tiny Standard English (75 MB)
                                </option>
                                <option value="base.en">
                                  Base Standard English (142 MB)
                                </option>
                                <option value="base">
                                  Base Standard Multilingual (142 MB)
                                </option>
                                <option value="same">
                                  Same as Primary Model
                                </option>
                              </>
                            )}
                          </select>
                        </div>

                        {!usingParakeet && (
                          <CollapsibleSection
                            title="Custom Local Model File"
                            badge={
                              draft.stt.whisperModelPath ? (
                                <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-[9px] text-sky-200">
                                  Custom
                                </span>
                              ) : (
                                <span className="text-[9.5px] text-slate-500">
                                  Optional
                                </span>
                              )
                            }
                          >
                            <PathPickerRow
                              kind="file"
                              prompt="Select custom Whisper model file (.bin)"
                              value={draft.stt.whisperModelPath || ""}
                              placeholder="Leave blank to use selected built-in model"
                              onChange={(nextPath) =>
                                commitDraft((prev) => ({
                                  ...prev,
                                  stt: {
                                    ...prev.stt,
                                    whisperModelPath: nextPath.trim() || null,
                                  },
                                }))
                              }
                              onPick={api.pickLocalPath}
                              onReveal={api.revealLocalPath}
                            />
                          </CollapsibleSection>
                        )}
                      </div>
                        );
                      })()
                    ) : draft.stt.provider === "appleSpeech" ? (
                      <div className="rounded-lg border border-amber-400/20 bg-amber-500/10 p-2 text-[10px] text-amber-200">
                        Uses macOS Speech Recognition. Enable Dictation or Siri in
                        System Settings → Keyboard → Dictation.
                      </div>
                    ) : draft.stt.provider === "localWhisperCli" ? (
                      <div className="space-y-2">
                        <div>
                          <label className={labelClass}>
                            whisper-cli Binary Path
                          </label>
                          <PathPickerRow
                            kind="file"
                            prompt="Select whisper-cli binary"
                            value={draft.stt.whisperBinPath || ""}
                            placeholder="/opt/homebrew/bin/whisper-cli"
                            onChange={(nextPath) =>
                              commitDraft((prev) => ({
                                ...prev,
                                stt: {
                                  ...prev.stt,
                                  whisperBinPath: nextPath.trim() || null,
                                },
                              }))
                            }
                            onPick={api.pickLocalPath}
                            onReveal={api.revealLocalPath}
                          />
                        </div>
                        <div>
                          <label className={labelClass}>Model File Path</label>
                          <PathPickerRow
                            kind="file"
                            prompt="Select model file"
                            value={draft.stt.whisperModelPath || ""}
                            placeholder={`~/.cache/${BRAND.slug}/models/ggml-base.en.bin`}
                            onChange={(nextPath) =>
                              commitDraft((prev) => ({
                                ...prev,
                                stt: {
                                  ...prev.stt,
                                  whisperModelPath: nextPath.trim() || null,
                                },
                              }))
                            }
                            onPick={api.pickLocalPath}
                            onReveal={api.revealLocalPath}
                          />
                        </div>
                      </div>
                    ) : (
                      <div>
                        <label className={labelClass}>Speech API Base URL</label>
                        <input
                          className={inputClass}
                          placeholder="https://api.openai.com/v1"
                          value={draft.stt.baseUrl || ""}
                          onChange={(e) =>
                            commitDraft(
                              (prev) => ({
                                ...prev,
                                stt: {
                                  ...prev.stt,
                                  baseUrl: e.target.value || null,
                                },
                              }),
                              "debounced"
                            )
                          }
                          onBlur={flushPendingSave}
                        />
                      </div>
                    )}
                  </div>
                </SettingRow>
              </SettingCard>

              <SettingCard
                title="Noise Gate & Hands-Free Voice"
                description="Filter out fan/AC hum and background room noise below the gate threshold."
              >
                <SettingRow
                  settingId="voice-noise-gate"
                  highlighted={highlightedSettingId === "voice-noise-gate"}
                  title="Mic Noise Gate Threshold"
                  badge={
                    <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-slate-200">
                      {draft.stt.vadThreshold.toFixed(3)}
                    </span>
                  }
                  vertical
                >
                  <div className="space-y-2">
                    <input
                      type="range"
                      min={0.008}
                      max={0.12}
                      step={0.002}
                      value={draft.stt.vadThreshold}
                      onChange={(e) =>
                        commitDraft(
                          (prev) => ({
                            ...prev,
                            stt: {
                              ...prev.stt,
                              vadThreshold: parseFloat(e.target.value),
                            },
                          }),
                          "debounced"
                        )
                      }
                      onMouseUp={flushPendingSave}
                      className="w-full accent-rose-400"
                    />
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        {[
                          { label: "Quiet room", value: 0.015 },
                          { label: "Balanced", value: 0.028 },
                          { label: "Noisy room", value: 0.05 },
                        ].map((preset) => {
                          const active =
                            Math.abs(draft.stt.vadThreshold - preset.value) <
                            0.003;
                          return (
                            <button
                              key={preset.label}
                              type="button"
                              onClick={() =>
                                commitDraft((prev) => ({
                                  ...prev,
                                  stt: { ...prev.stt, vadThreshold: preset.value },
                                }))
                              }
                              className={`rounded-md border px-2 py-0.5 text-[10px] transition ${
                                active
                                  ? "border-rose-400/50 bg-rose-500/20 text-rose-200"
                                  : "border-white/10 bg-white/[0.03] text-slate-300 hover:bg-white/[0.08]"
                              }`}
                            >
                              {preset.label}
                            </button>
                          );
                        })}
                      </div>
                      <span className="text-[9.5px] text-slate-500">
                        Tip: macOS Menu Bar → Voice Isolation
                      </span>
                    </div>
                  </div>
                </SettingRow>

                <SettingRow
                  settingId="voice-always-on"
                  highlighted={highlightedSettingId === "voice-always-on"}
                  title="Focus-Armed Always-On Voice Type"
                  description={
                    <span>
                      Always on by default in silent local standby (0% GPU) — automatically dictates and Smart Auto-Submits whenever you speak inside an editable text field. Never types on reading pages, password fields, or during Call Mode. Mute or unmute anytime from the HUD, tray, or{" "}
                      <kbd className="rounded bg-white/10 px-1 py-0.2 font-mono text-[9.5px] text-emerald-200">
                        {formatHotkey(draft.hotkeys.pushToTalk, "Alt+Space", isMac)}
                      </kbd>{" "}
                      (closes mic completely; turns back into Push-to-Talk if Always-On is turned off).
                    </span>
                  }
                  vertical
                  badge={
                    <ToggleSwitch
                      tone="emerald"
                      ariaLabel="Focus-Armed Always-On Voice Type"
                      checked={draft.stt.alwaysOnVoiceType ?? true}
                      onChange={(alwaysOnVoiceType) =>
                        commitDraft((prev) => ({
                          ...prev,
                          stt: { ...prev.stt, alwaysOnVoiceType },
                        }))
                      }
                    />
                  }
                >
                  {(draft.stt.alwaysOnVoiceType ?? true) && (
                    <div className="space-y-2.5 pt-1">
                      {onToggleAlwaysOnMute && (
                        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/8 bg-white/[0.03] px-2.5 py-2">
                          <div className="min-w-0">
                            <div className="text-[11px] font-medium text-slate-200">
                              Dictation microphone
                            </div>
                            <div className="truncate text-[9.5px] text-slate-400">
                              {alwaysOnVoice?.muted
                                ? "Muted — dictation mic stream is closed"
                                : alwaysOnVoice?.reason ||
                                  "Always on — ready whenever you focus a text input"}
                            </div>
                          </div>
                          <button
                            type="button"
                            data-testid="settings-always-on-mute-btn"
                            onClick={onToggleAlwaysOnMute}
                            aria-pressed={Boolean(alwaysOnVoice?.muted)}
                            className={`inline-flex shrink-0 items-center gap-1.5 rounded-md border px-2.5 py-1 text-[10.5px] font-semibold transition ${
                              alwaysOnVoice?.muted
                                ? "border-emerald-400/45 bg-emerald-500/15 text-emerald-100 hover:bg-emerald-500/25"
                                : "border-rose-400/35 bg-rose-500/15 text-rose-100 hover:bg-rose-500/25"
                            }`}
                          >
                            {alwaysOnVoice?.muted ? (
                              <>
                                <Mic className="h-3 w-3" />
                                Unmute Dictation
                              </>
                            ) : (
                              <>
                                <MicOff className="h-3 w-3" />
                                Mute Dictation
                              </>
                            )}
                          </button>
                        </div>
                      )}

                      <div className="rounded-lg border border-white/8 bg-white/[0.03] p-2">
                        <div className="mb-1.5 text-[11px] font-medium text-slate-200">
                          Auto-arm scope
                        </div>
                        <div className="grid grid-cols-2 gap-1.5">
                          {(
                            [
                              {
                                value: "allEditableInputs" as const,
                                label: "All editable inputs",
                                desc: "Any non-password text field in apps routed to Type",
                              },
                              {
                                value: "aiAndCodingAppsOnly" as const,
                                label: "AI & coding apps only",
                                desc: "Orca, Claude, ChatGPT, Cursor, VS Code, Terminal",
                              },
                            ] as const
                          ).map((opt) => {
                            const selected =
                              (draft.stt.alwaysOnVoiceScope ?? "allEditableInputs") ===
                              opt.value;
                            return (
                              <button
                                key={opt.value}
                                type="button"
                                onClick={() =>
                                  commitDraft((prev) => ({
                                    ...prev,
                                    stt: {
                                      ...prev.stt,
                                      alwaysOnVoiceScope: opt.value,
                                    },
                                  }))
                                }
                                className={`rounded-md border px-2 py-1.5 text-left transition ${
                                  selected
                                    ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-100"
                                    : "border-white/10 bg-black/20 text-slate-300 hover:bg-white/[0.06]"
                                }`}
                              >
                                <div className="text-[11px] font-semibold">
                                  {opt.label}
                                </div>
                                <div className="mt-0.5 text-[9.5px] leading-snug text-slate-400">
                                  {opt.desc}
                                </div>
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/8 bg-white/[0.03] px-2.5 py-2">
                        <div>
                          <div className="text-[11px] font-medium text-slate-200">
                            Return to silent standby after pause
                          </div>
                          <div className="text-[9.5px] text-slate-400">
                            Frees GPU memory immediately after auto-submit or quiet pauses
                          </div>
                        </div>
                        <div className="flex items-center gap-1">
                          {[3, 5, 8, 12].map((secs) => {
                            const active =
                              (draft.stt.alwaysOnIdleStandbySecs ?? 5) === secs;
                            return (
                              <button
                                key={secs}
                                type="button"
                                onClick={() =>
                                  commitDraft((prev) => ({
                                    ...prev,
                                    stt: {
                                      ...prev.stt,
                                      alwaysOnIdleStandbySecs: secs,
                                    },
                                  }))
                                }
                                className={`rounded-md border px-2 py-0.5 font-mono text-[10px] transition ${
                                  active
                                    ? "border-emerald-400/50 bg-emerald-500/20 text-emerald-100"
                                    : "border-white/10 bg-black/25 text-slate-400 hover:text-slate-200"
                                }`}
                              >
                                {secs}s
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      <div className="text-[10px] leading-relaxed text-slate-400">
                        Tip: Using your MacBook&apos;s built-in mic (or a USB mic) keeps AirPods/Bluetooth headphones in full-quality stereo while Always-On standby is running.
                      </div>
                    </div>
                  )}
                </SettingRow>

                <SettingRow
                  settingId="voice-owner-lock"
                  highlighted={highlightedSettingId === "voice-owner-lock"}
                  title="My Voiceprint (Voice Lock)"
                  description={
                    <span>
                      Create a unique on-device voiceprint for your voice so Always-On dictation recognizes only you and filters out background voices.
                    </span>
                  }
                  vertical
                  badge={
                    <ToggleSwitch
                      tone="emerald"
                      ariaLabel="My Voiceprint (Voice Lock)"
                      checked={Boolean(
                        ownerVoiceStatus?.enrolled &&
                          (draft.stt.ownerVoiceLockEnabled ?? false)
                      )}
                      disabled={!ownerVoiceStatus?.enrolled}
                      onChange={(ownerVoiceLockEnabled) =>
                        commitDraft((prev) => ({
                          ...prev,
                          stt: { ...prev.stt, ownerVoiceLockEnabled },
                        }))
                      }
                    />
                  }
                >
                  <div className="space-y-2.5 pt-1">
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/8 bg-white/[0.03] px-2.5 py-2">
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-medium text-slate-200">
                          <span
                            className={`inline-block h-2 w-2 rounded-full ${
                              ownerVoiceStatus?.enrolled
                                ? "bg-emerald-400"
                                : ownerVoiceStatus?.needsReEnroll
                                  ? "bg-amber-400"
                                  : "bg-slate-500"
                            }`}
                          />
                          {ownerVoiceStatus?.enrolled
                            ? `Enrolled · ${ownerVoiceStatus.sampleCount} ${
                                ownerVoiceStatus.sampleCount === 1
                                  ? "sample"
                                  : "samples"
                              }`
                            : ownerVoiceStatus?.needsReEnroll
                              ? "Re-enrollment recommended (upgraded to Neural Engine)"
                              : "Not enrolled yet (record 3 short sentences)"}
                        </div>
                        <div className="mt-0.5 text-[9.5px] text-slate-400">
                          {ownerVoiceStatus?.neuralAneReady
                            ? "Apple Neural Engine 192-D CAM++ ready (~1.7 ms)"
                            : `Active backend: ${
                                ownerVoiceStatus?.activeBackendId ?? "initializing…"
                              }`}
                        </div>
                      </div>
                      {ownerVoiceStatus?.enrolled && (
                        <button
                          type="button"
                          disabled={ownerCaptureMode !== "idle"}
                          onClick={async () => {
                            ownerWavPlayback.stop();
                            setOwnerVoiceFeedback(null);
                            setOwnerTestResult(null);
                            setOwnerLastSampleWav(null);
                            try {
                              const next = await api.clearOwnerVoiceprint();
                              setOwnerVoiceStatus(next);
                              setOwnerPromptIdx(0);
                              commitDraft((prev) => ({
                                ...prev,
                                stt: {
                                  ...prev.stt,
                                  ownerVoiceLockEnabled: false,
                                },
                              }));
                              setOwnerVoiceFeedback({
                                text: "Voiceprint cleared.",
                                tone: "ok",
                              });
                            } catch (err) {
                              setOwnerVoiceFeedback({
                                text:
                                  err instanceof Error
                                    ? err.message
                                    : String(err),
                                tone: "err",
                              });
                            }
                          }}
                          className="inline-flex shrink-0 items-center gap-1 rounded-md border border-rose-400/30 bg-rose-500/10 px-2 py-1 text-[10px] font-medium text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-40"
                        >
                          <Trash2 className="h-3 w-3" />
                          Clear
                        </button>
                      )}
                    </div>

                    {/* Guided 3-sentence enrollment recorder */}
                    <div className="rounded-lg border border-white/8 bg-white/[0.03] p-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <div className="text-[10.5px] font-semibold text-slate-200">
                          {ownerVoiceStatus?.enrolled
                            ? `Add another sample (prompt ${ownerPromptIdx + 1}/${OWNER_VOICE_PROMPTS.length})`
                            : `Enrollment prompt ${ownerPromptIdx + 1} of ${OWNER_VOICE_PROMPTS.length}`}
                        </div>
                        <button
                          type="button"
                          disabled={ownerCaptureMode !== "idle"}
                          onClick={() =>
                            setOwnerPromptIdx(
                              (idx) => (idx + 1) % OWNER_VOICE_PROMPTS.length
                            )
                          }
                          className="text-[9.5px] text-slate-400 underline-offset-2 hover:text-slate-200 hover:underline disabled:opacity-40"
                        >
                          Next sentence
                        </button>
                      </div>
                      <div className="mt-1.5 rounded-md border border-white/8 bg-black/25 px-2.5 py-2 text-[11px] leading-relaxed text-slate-100">
                        &ldquo;{OWNER_VOICE_PROMPTS[ownerPromptIdx]}&rdquo;
                      </div>

                      {(ownerCaptureMode === "enroll" ||
                        ownerCaptureMode === "test") && (
                        <div className="mt-2">
                          <LiveVoiceWaveform
                            tone={ownerCaptureMode}
                            idleLabel={
                              ownerCaptureMode === "test"
                                ? `Speak now… auto-playing back in ${ownerTestCountdownSecs}s`
                                : "Recording… read the sentence above"
                            }
                            activeLabel={
                              ownerCaptureMode === "test"
                                ? `Hearing audio… playing back in ${ownerTestCountdownSecs}s`
                                : "Hearing your voice — keep reading"
                            }
                          />
                        </div>
                      )}

                      <div className="mt-2 flex flex-wrap items-center gap-2">
                        {ownerCaptureMode === "enroll" ? (
                          <>
                            <button
                              type="button"
                              onClick={async () => {
                                setOwnerCaptureMode("saving");
                                setOwnerVoiceFeedback(null);
                                try {
                                  const res = await api.finishOwnerVoiceSample(
                                    OWNER_VOICE_PROMPTS[ownerPromptIdx],
                                    true
                                  );
                                  setOwnerVoiceStatus(res.status);
                                  setOwnerPromptIdx(
                                    (idx) =>
                                      (idx + 1) % OWNER_VOICE_PROMPTS.length
                                  );
                                  if (res.status.enabled) {
                                    commitDraft((prev) => ({
                                      ...prev,
                                      stt: {
                                        ...prev.stt,
                                        ownerVoiceLockEnabled: true,
                                      },
                                    }));
                                  }
                                  if (typeof api.getVoiceDatasetStats === "function") {
                                    api
                                      .getVoiceDatasetStats()
                                      .then((stats) => setVoiceDatasetStats(stats))
                                      .catch(() => {});
                                  }
                                  const simText =
                                    typeof res.similarityToExisting === "number"
                                      ? ` · ${Math.round(
                                          res.similarityToExisting * 100
                                        )}% match to existing voiceprint`
                                      : "";
                                  setOwnerLastSampleWav(
                                    res.playbackWavBase64 ?? null
                                  );
                                  if (res.clipId && res.playbackWavBase64) {
                                    const clipId = res.clipId;
                                    const wavB64 = res.playbackWavBase64;
                                    setOwnerPreloadedClipWavs((prev) => ({
                                      ...prev,
                                      [clipId]: wavB64,
                                    }));
                                  }
                                  setOwnerVoiceFeedback({
                                    text: `Sample #${res.status.sampleCount} saved (${res.durationSecs.toFixed(1)}s${simText}).`,
                                    tone: "ok",
                                  });
                                } catch (err) {
                                  setOwnerVoiceFeedback({
                                    text:
                                      err instanceof Error
                                        ? err.message
                                        : String(err),
                                    tone: "err",
                                  });
                                } finally {
                                  setOwnerCaptureMode("idle");
                                }
                              }}
                              className="inline-flex items-center gap-1.5 rounded-md border border-emerald-400/50 bg-emerald-500/20 px-2.5 py-1 text-[10.5px] font-semibold text-emerald-100 transition hover:bg-emerald-500/30"
                            >
                              <Check className="h-3 w-3" />
                              Stop &amp; Save Sample
                            </button>
                            <button
                              type="button"
                              onClick={async () => {
                                setOwnerCaptureMode("idle");
                                try {
                                  await api.cancelOwnerVoiceCapture();
                                } catch {
                                  // ignore cancel errors
                                }
                              }}
                              className="inline-flex items-center gap-1 rounded-md border border-white/15 bg-white/5 px-2 py-1 text-[10.5px] text-slate-300 hover:bg-white/10"
                            >
                              <X className="h-3 w-3" />
                              Cancel
                            </button>
                          </>
                        ) : ownerCaptureMode === "test" ? (
                          <>
                            <button
                              type="button"
                              onClick={() => void handleFinishOwnerVoiceTest()}
                              className="inline-flex items-center gap-1.5 rounded-md border border-sky-400/50 bg-sky-500/20 px-2.5 py-1 text-[10.5px] font-semibold text-sky-100 transition hover:bg-sky-500/30"
                            >
                              <Check className="h-3 w-3" />
                              Stop &amp; Play Now
                            </button>
                            <button
                              type="button"
                              onClick={async () => {
                                setOwnerCaptureMode("idle");
                                try {
                                  await api.cancelOwnerVoiceCapture();
                                } catch {
                                  // ignore cancel errors
                                }
                              }}
                              className="inline-flex items-center gap-1 rounded-md border border-white/15 bg-white/5 px-2 py-1 text-[10.5px] text-slate-300 hover:bg-white/10"
                            >
                              <X className="h-3 w-3" />
                              Cancel
                            </button>
                          </>
                        ) : (
                          <>
                            <button
                              type="button"
                              disabled={ownerCaptureMode === "saving"}
                              onClick={async () => {
                                ownerWavPlayback.stop();
                                setOwnerVoiceFeedback(null);
                                setOwnerTestResult(null);
                                setOwnerLastSampleWav(null);
                                try {
                                  await api.startOwnerVoiceCapture();
                                  setOwnerCaptureMode("enroll");
                                } catch (err) {
                                  setOwnerVoiceFeedback({
                                    text:
                                      err instanceof Error
                                        ? err.message
                                        : String(err),
                                    tone: "err",
                                  });
                                }
                              }}
                              className="inline-flex items-center gap-1.5 rounded-md border border-emerald-400/45 bg-emerald-500/15 px-2.5 py-1 text-[10.5px] font-semibold text-emerald-100 transition hover:bg-emerald-500/25 disabled:opacity-40"
                            >
                              {ownerCaptureMode === "saving" ? (
                                <Loader2 className="h-3 w-3 animate-spin" />
                              ) : (
                                <Mic className="h-3 w-3" />
                              )}
                              {ownerCaptureMode === "saving"
                                ? "Saving voiceprint…"
                                : ownerVoiceStatus?.enrolled
                                  ? "Record Extra Sample"
                                  : `Record Sample ${Math.min(
                                      (ownerVoiceStatus?.sampleCount ?? 0) + 1,
                                      3
                                    )}/3`}
                            </button>

                            {ownerVoiceStatus?.enrolled && (
                              <button
                                type="button"
                                disabled={ownerCaptureMode === "saving"}
                                onClick={async () => {
                                  ownerWavPlayback.stop();
                                  setOwnerVoiceFeedback(null);
                                  setOwnerTestResult(null);
                                  try {
                                    await api.startOwnerVoiceCapture();
                                    setOwnerCaptureMode("test");
                                  } catch (err) {
                                    setOwnerVoiceFeedback({
                                      text:
                                        err instanceof Error
                                          ? err.message
                                          : String(err),
                                      tone: "err",
                                    });
                                  }
                                }}
                                className="inline-flex items-center gap-1.5 rounded-md border border-white/15 bg-white/[0.05] px-2.5 py-1 text-[10.5px] font-medium text-slate-200 transition hover:bg-white/10 disabled:opacity-40"
                              >
                                <Shield className="h-3 w-3" />
                                Test My Voice
                              </button>
                            )}
                          </>
                        )}
                      </div>

                      {ownerVoiceFeedback && (
                        <div
                          className={`mt-2 flex items-center justify-between gap-2 rounded-md border px-2 py-1 text-[10px] ${
                            ownerVoiceFeedback.tone === "ok"
                              ? "border-emerald-400/30 bg-emerald-500/10 text-emerald-200"
                              : ownerVoiceFeedback.tone === "warn"
                                ? "border-amber-400/30 bg-amber-500/10 text-amber-200"
                                : "border-rose-400/30 bg-rose-500/10 text-rose-200"
                          }`}
                        >
                          <span className="min-w-0">{ownerVoiceFeedback.text}</span>
                          {ownerVoiceFeedback.tone === "ok" &&
                            ownerLastSampleWav && (
                              <button
                                type="button"
                                onClick={() =>
                                  ownerWavPlayback.toggle(
                                    ownerLastSampleWav,
                                    "sample"
                                  )
                                }
                                className="inline-flex shrink-0 items-center gap-1 rounded border border-emerald-300/35 bg-emerald-500/15 px-1.5 py-0.5 text-[9.5px] font-medium text-emerald-100 transition hover:bg-emerald-500/25"
                              >
                                {ownerWavPlayback.playingKey === "sample" ? (
                                  <>
                                    <Square className="h-2.5 w-2.5 fill-current" />
                                    Stop
                                  </>
                                ) : (
                                  <>
                                    <Volume2 className="h-2.5 w-2.5" />
                                    Play
                                  </>
                                )}
                              </button>
                            )}
                        </div>
                      )}

                      {ownerTestResult && (
                        <div
                          className={`mt-2 flex items-center justify-between gap-2 rounded-md border px-2 py-1.5 text-[10px] ${
                            ownerTestResult.matched
                              ? "border-emerald-400/35 bg-emerald-500/15 text-emerald-100"
                              : "border-amber-400/35 bg-amber-500/15 text-amber-100"
                          }`}
                        >
                          <span className="min-w-0">
                            <span className="font-semibold">
                              {ownerTestResult.matched
                                ? "Matched your voice"
                                : "Did not match your voice"}
                            </span>{" "}
                            · similarity{" "}
                            <span className="font-mono">
                              {Math.round(ownerTestResult.similarity * 100)}%
                            </span>{" "}
                            (threshold{" "}
                            <span className="font-mono">
                              {Math.round(ownerTestResult.threshold * 100)}%
                            </span>
                            , {ownerTestResult.durationSecs.toFixed(1)}s)
                          </span>
                          {ownerTestResult.playbackWavBase64 && (
                            <button
                              type="button"
                              onClick={() =>
                                ownerWavPlayback.toggle(
                                  ownerTestResult.playbackWavBase64!,
                                  "test"
                                )
                              }
                              className="inline-flex shrink-0 items-center gap-1 rounded border border-white/20 bg-white/10 px-2 py-0.5 text-[10px] font-medium text-white transition hover:bg-white/20"
                            >
                              {ownerWavPlayback.playingKey === "test" ? (
                                <>
                                  <Square className="h-2.5 w-2.5 fill-current" />
                                  Stop
                                </>
                              ) : (
                                <>
                                  <Volume2 className="h-2.5 w-2.5" />
                                  Replay
                                </>
                              )}
                            </button>
                          )}
                        </div>
                      )}
                    </div>

                    {ownerVoiceStatus?.enrollmentClips &&
                      ownerVoiceStatus.enrollmentClips.length > 0 && (
                        <EnrolledVoiceClipsList
                          clips={ownerVoiceStatus.enrollmentClips}
                          playback={ownerWavPlayback}
                          preloadedWavs={ownerPreloadedClipWavs}
                          disabled={ownerCaptureMode !== "idle"}
                        />
                      )}

                    {ownerVoiceStatus?.enrolled && (
                      <div className="space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/8 bg-white/[0.03] px-2.5 py-2">
                          <div>
                            <div className="text-[11px] font-medium text-slate-200">
                              Match strictness
                            </div>
                            <div className="text-[9.5px] text-slate-400">
                              Balanced (38%) filters out background voices while still recognizing you clearly
                            </div>
                          </div>
                          <div className="flex items-center gap-1">
                            {[
                              { label: "Relaxed", value: 0.32 },
                              { label: "Balanced", value: 0.38 },
                              { label: "Strict", value: 0.46 },
                            ].map((opt) => {
                              const current =
                                draft.stt.ownerVoiceLockThreshold ?? 0.38;
                              const active = Math.abs(current - opt.value) < 0.025;
                              return (
                                <button
                                  key={opt.label}
                                  type="button"
                                  onClick={() =>
                                    commitDraft((prev) => ({
                                      ...prev,
                                      stt: {
                                        ...prev.stt,
                                        ownerVoiceLockThreshold: opt.value,
                                      },
                                    }))
                                  }
                                  className={`rounded-md border px-2 py-0.5 text-[10px] transition ${
                                    active
                                      ? "border-emerald-400/50 bg-emerald-500/20 text-emerald-100"
                                      : "border-white/10 bg-black/25 text-slate-400 hover:text-slate-200"
                                  }`}
                                >
                                  {opt.label} ({Math.round(opt.value * 100)}%)
                                </button>
                              );
                            })}
                          </div>
                        </div>

                        <div className="flex items-center justify-between gap-2 rounded-lg border border-white/8 bg-white/[0.03] px-2.5 py-2">
                          <div className="min-w-0">
                            <div className="text-[11px] font-medium text-slate-200">
                              Also lock manual push-to-talk ({formatHotkey(draft.hotkeys.pushToTalk, "Alt+Space", isMac)})
                            </div>
                            <div className="text-[9.5px] text-slate-400">
                              Off by default so manual hotkey stays an instant escape hatch if your voice is hoarse
                            </div>
                          </div>
                          <ToggleSwitch
                            tone="emerald"
                            ariaLabel="Also lock manual push-to-talk"
                            checked={Boolean(
                              draft.stt.ownerVoiceLockStrictManual ?? false
                            )}
                            onChange={(ownerVoiceLockStrictManual) =>
                              commitDraft((prev) => ({
                                ...prev,
                                stt: { ...prev.stt, ownerVoiceLockStrictManual },
                              }))
                            }
                          />
                        </div>
                      </div>
                    )}
                  </div>
                </SettingRow>

                <SettingRow
                  title="Legacy Hands-Free Auto-Listen"
                  description="Listen continuously and auto-transcribe completed speech without waiting for a focused text field."
                >
                  <ToggleSwitch
                    tone="rose"
                    ariaLabel="Legacy Hands-Free Auto-Listen"
                    checked={draft.stt.enableVad}
                    onChange={(enableVad) =>
                      commitDraft((prev) => ({
                        ...prev,
                        stt: { ...prev.stt, enableVad },
                      }))
                    }
                  />
                </SettingRow>

                <SettingRow
                  settingId="voice-speak-replies"
                  highlighted={highlightedSettingId === "voice-speak-replies"}
                  title="Speak Ask HUD Replies Aloud"
                  description="Streams Ask HUD answers sentence-by-sentence to local speech so you can listen without reading the screen. Automatically muted during active meetings, and stops instantly when you start speaking."
                >
                  <ToggleSwitch
                    tone="emerald"
                    ariaLabel="Speak Ask HUD Replies Aloud"
                    checked={draft.speakAgentReplies ?? false}
                    onChange={(speakAgentReplies) =>
                      commitDraft((prev) => ({
                        ...prev,
                        speakAgentReplies,
                      }))
                    }
                  />
                </SettingRow>

                <SettingRow
                  settingId="voice-ask-auto-send"
                  highlighted={highlightedSettingId === "voice-ask-auto-send"}
                  title="Smart Auto-Send (Ask Mode)"
                  description="Automatically sends your question in Ask mode once you finish speaking using on-device Smart Turn detection, with a cancellable countdown. Keep speaking to cancel or add more."
                  vertical
                  badge={
                    <ToggleSwitch
                      tone="sky"
                      ariaLabel="Smart Auto-Send (Ask Mode)"
                      checked={draft.stt.askAutoSendEnabled ?? true}
                      onChange={(askAutoSendEnabled) =>
                        commitDraft((prev) => ({
                          ...prev,
                          stt: { ...prev.stt, askAutoSendEnabled },
                        }))
                      }
                    />
                  }
                >
                  {(draft.stt.askAutoSendEnabled ?? true) && (
                    <div className="flex flex-wrap items-center gap-2 text-[10px]">
                      <span
                        className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-medium ${
                          smartTurnStatus?.available
                            ? "border-emerald-400/35 bg-emerald-500/15 text-emerald-200"
                            : "border-sky-400/30 bg-sky-500/12 text-sky-200"
                        }`}
                      >
                        <span
                          className={`h-1.5 w-1.5 rounded-full ${
                            smartTurnStatus?.available
                              ? "bg-emerald-400"
                              : "bg-sky-400"
                          }`}
                        />
                        {smartTurnStatus?.available
                          ? "Smart Turn ready · On-device"
                          : "Downloading Smart Turn… (text turn detection active)"}
                      </span>
                    </div>
                  )}
                </SettingRow>

                <SettingRow
                  settingId="voice-dictation-auto-submit"
                  highlighted={highlightedSettingId === "voice-dictation-auto-submit"}
                  title="Smart Auto-Submit in AI Apps (Orca, Claude, ChatGPT)"
                  description="Uses Smart Turn end-of-turn detection to press Enter automatically in allowlisted AI/agent apps with a cancellable countdown. Slack & terminals stay keyword-only; code editors never auto-submit."
                  vertical
                  badge={
                    <ToggleSwitch
                      tone="sky"
                      ariaLabel="Smart Auto-Submit in AI Apps"
                      checked={draft.stt.dictationAutoSubmitEnabled ?? true}
                      onChange={(dictationAutoSubmitEnabled) =>
                        commitDraft((prev) => ({
                          ...prev,
                          stt: { ...prev.stt, dictationAutoSubmitEnabled },
                        }))
                      }
                    />
                  }
                >
                  {(draft.stt.dictationAutoSubmitEnabled ?? true) && (
                    <div className="space-y-2.5 pt-1">
                      <div className="rounded-lg border border-white/8 bg-white/[0.03] p-2">
                        <div className="mb-1.5 text-[11px] font-medium text-slate-200">
                          Trigger mode
                        </div>
                        <div className="grid grid-cols-2 gap-1.5">
                          {(
                            [
                              {
                                value: "timed" as const,
                                label: "Slow ring + switch",
                                hint: "2.5–3.8s ring, instant on switch",
                              },
                              {
                                value: "switchOnly" as const,
                                label: "Switch / keyword only",
                                hint: "No passive timer (0% cutoffs)",
                              },
                            ] as const
                          ).map((opt) => {
                            const active =
                              (draft.stt.dictationAutoSubmitMode ?? "timed") ===
                              opt.value;
                            return (
                              <button
                                key={opt.value}
                                type="button"
                                onClick={() =>
                                  commitDraft((prev) => ({
                                    ...prev,
                                    stt: {
                                      ...prev.stt,
                                      dictationAutoSubmitMode: opt.value,
                                    },
                                  }))
                                }
                                className={`rounded-md border px-2 py-1.5 text-left transition ${
                                  active
                                    ? "border-sky-400/50 bg-sky-500/20 text-sky-100"
                                    : "border-white/10 bg-black/20 text-slate-300 hover:bg-white/[0.06]"
                                }`}
                              >
                                <div className="text-[10.5px] font-medium">
                                  {opt.label}
                                </div>
                                <div className="text-[9.5px] text-slate-400">
                                  {opt.hint}
                                </div>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                      <label className="flex items-center justify-between gap-3 rounded-lg border border-white/8 bg-white/[0.03] px-2.5 py-2">
                        <div className="min-w-0">
                          <div className="text-[11px] font-medium text-slate-200">
                            Switch-to-Submit (Accelerate on context switch)
                          </div>
                          <div className="text-[10px] text-slate-400">
                            Fire &amp; Walk Away: switching to another Orca pane/worktree or app while armed submits the previous prompt immediately without stealing focus.
                          </div>
                        </div>
                        <ToggleSwitch
                          tone="sky"
                          ariaLabel="Switch-to-Submit (Accelerate on context switch)"
                          checked={draft.stt.autoSubmitAccelerateOnSwitch ?? true}
                          onChange={(autoSubmitAccelerateOnSwitch) =>
                            commitDraft((prev) => ({
                              ...prev,
                              stt: { ...prev.stt, autoSubmitAccelerateOnSwitch },
                            }))
                          }
                        />
                      </label>
                      <div>
                        <label className="mb-1 block text-[10px] font-medium text-slate-400">
                          Allowlisted AI / prompt apps
                        </label>
                        <ChipInput
                          ariaLabel="Allowlisted AI / prompt apps"
                          tone="slate"
                          values={
                            draft.stt.dictationAutoSubmitApps ?? [
                              "Orca",
                              "Claude",
                              "Codex",
                              "ChatGPT",
                              "Cursor",
                              "Antigravity",
                              "Windsurf",
                              "Perplexity",
                              "Gemini",
                              "Raycast",
                            ]
                          }
                          placeholder="Add app name (e.g. Orca, Claude, Cursor)…"
                          suggestions={[
                            "Orca",
                            "Claude",
                            "Codex",
                            "ChatGPT",
                            "Cursor",
                            "Antigravity",
                            "Windsurf",
                            "Perplexity",
                            "Gemini",
                            "Raycast",
                          ]}
                          emptyHint="No allowlisted apps — auto-submit is inactive until at least one app is added."
                          onChange={(dictationAutoSubmitApps) =>
                            commitDraft((prev) => ({
                              ...prev,
                              stt: { ...prev.stt, dictationAutoSubmitApps },
                            }))
                          }
                        />
                      </div>
                    </div>
                  )}
                </SettingRow>

                <SettingRow
                  settingId="voice-auto-next-mode"
                  highlighted={highlightedSettingId === "voice-auto-next-mode"}
                  title="Auto-next After Submit"
                  description="Controls which waiting threads in the same app Auto-next jumps to after you submit a voice prompt. Blocked approvals, errors, and questions always jump first."
                  vertical
                >
                  <div className="grid grid-cols-2 gap-1.5 pt-1">
                    {(
                      [
                        {
                          value: "needsInput" as const,
                          label: "Needs input & follow-ups",
                          hint: "Approvals, errors, questions & next-step proposals",
                        },
                        {
                          value: "allWaiting" as const,
                          label: "All waiting tabs",
                          hint: "Also jumps to completed Ready turns in the same app",
                        },
                      ] as const
                    ).map((opt) => {
                      const active =
                        (draft.attentionAutoNextMode ?? "needsInput") ===
                        opt.value;
                      return (
                        <button
                          key={opt.value}
                          type="button"
                          data-testid={`settings-auto-next-mode-${opt.value}`}
                          onClick={() =>
                            commitDraft((prev) => ({
                              ...prev,
                              attentionAutoNextMode: opt.value,
                            }))
                          }
                          className={`rounded-md border px-2 py-1.5 text-left transition ${
                            active
                              ? "border-emerald-400/50 bg-emerald-500/20 text-emerald-100"
                              : "border-white/10 bg-black/20 text-slate-300 hover:bg-white/[0.06]"
                          }`}
                        >
                          <div className="text-[10.5px] font-medium">
                            {opt.label}
                          </div>
                          <div className="text-[9.5px] text-slate-400">
                            {opt.hint}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </SettingRow>

                <SettingRow
                  settingId="work-brief-enabled"
                  highlighted={highlightedSettingId === "work-brief-enabled"}
                  title="Multi-Day Work Brief (Ask HUD)"
                  description='Maintains a compact Projects → Themes brief across days so asking "What am I working on?" or "What are my top priorities?" sees beyond your last few episodes.'
                  vertical
                  badge={
                    <ToggleSwitch
                      tone="sky"
                      ariaLabel="Multi-Day Work Brief"
                      checked={
                        draft.workContext?.workBriefEnabled ??
                        DEFAULT_WORK_CONTEXT_SETTINGS.workBriefEnabled
                      }
                      onChange={(workBriefEnabled) =>
                        commitDraft((prev) => ({
                          ...prev,
                          workContext: {
                            ...DEFAULT_WORK_CONTEXT_SETTINGS,
                            ...(prev.workContext ?? {}),
                            workBriefEnabled,
                          },
                        }))
                      }
                    />
                  }
                >
                  <div className="space-y-2 pt-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[10px] text-slate-400">
                        Project Aliases (map old folder slugs to canonical names)
                      </span>
                      <button
                        type="button"
                        disabled={workBriefLoading}
                        onClick={async () => {
                          setWorkBriefLoading(true);
                          try {
                            const brief = await api.refreshWorkBrief();
                            setWorkBriefPreview(brief);
                          } catch {
                            // Ignore transient refresh errors in UI
                          } finally {
                            setWorkBriefLoading(false);
                          }
                        }}
                        className="inline-flex items-center gap-1 rounded border border-white/10 bg-white/[0.05] px-2 py-0.5 text-[10px] text-slate-200 hover:bg-white/10 disabled:opacity-50"
                      >
                        {workBriefLoading ? (
                          <Loader2 className="h-3 w-3 animate-spin" />
                        ) : (
                          <RefreshCw className="h-3 w-3" />
                        )}
                        Refresh Brief
                      </button>
                    </div>
                    {(draft.workContext?.projectAliases ?? []).length > 0 && (
                      <div className="space-y-1">
                        {(draft.workContext?.projectAliases ?? []).map((item, idx) => (
                          <div
                            key={`${item.alias}-${idx}`}
                            className="flex items-center justify-between gap-2 rounded border border-white/10 bg-black/25 px-2 py-1 text-[10.5px]"
                          >
                            <div className="min-w-0 truncate text-slate-200">
                              <span className="font-mono text-slate-400">
                                {item.alias}
                              </span>
                              <span className="mx-1.5 text-slate-500">→</span>
                              <span className="font-medium text-sky-200">
                                {item.name}
                              </span>
                              {item.mission ? (
                                <span className="ml-1.5 text-slate-400">
                                  · {item.mission}
                                </span>
                              ) : null}
                            </div>
                            <button
                              type="button"
                              aria-label={`Remove alias ${item.alias}`}
                              onClick={() =>
                                commitDraft((prev) => {
                                  const wc = {
                                    ...DEFAULT_WORK_CONTEXT_SETTINGS,
                                    ...(prev.workContext ?? {}),
                                  };
                                  return {
                                    ...prev,
                                    workContext: {
                                      ...wc,
                                      projectAliases: wc.projectAliases.filter(
                                        (_, i) => i !== idx
                                      ),
                                    },
                                  };
                                })
                              }
                              className="text-slate-400 hover:text-rose-300"
                            >
                              <Trash2 className="h-3 w-3" />
                            </button>
                          </div>
                        ))}
                      </div>
                    )}
                    <div className="grid grid-cols-12 gap-1.5">
                      <input
                        type="text"
                        value={newAliasSlug}
                        onChange={(e) => setNewAliasSlug(e.target.value)}
                        placeholder="Folder slug (e.g. old-repo)"
                        className="col-span-4 rounded border border-white/10 bg-black/30 px-2 py-1 text-[10.5px] text-slate-100 placeholder:text-slate-500 focus:border-sky-400/50 focus:outline-none"
                      />
                      <input
                        type="text"
                        value={newAliasName}
                        onChange={(e) => setNewAliasName(e.target.value)}
                        placeholder="Project name"
                        className="col-span-3 rounded border border-white/10 bg-black/30 px-2 py-1 text-[10.5px] text-slate-100 placeholder:text-slate-500 focus:border-sky-400/50 focus:outline-none"
                      />
                      <input
                        type="text"
                        value={newAliasMission}
                        onChange={(e) => setNewAliasMission(e.target.value)}
                        placeholder="1-line mission (optional)"
                        className="col-span-4 rounded border border-white/10 bg-black/30 px-2 py-1 text-[10.5px] text-slate-100 placeholder:text-slate-500 focus:border-sky-400/50 focus:outline-none"
                      />
                      <button
                        type="button"
                        disabled={!newAliasSlug.trim() || !newAliasName.trim()}
                        onClick={() => {
                          const alias = newAliasSlug.trim();
                          const name = newAliasName.trim();
                          const mission = newAliasMission.trim();
                          if (!alias || !name) return;
                          commitDraft((prev) => {
                            const wc = {
                              ...DEFAULT_WORK_CONTEXT_SETTINGS,
                              ...(prev.workContext ?? {}),
                            };
                            const filtered = wc.projectAliases.filter(
                              (a) =>
                                a.alias.toLowerCase() !== alias.toLowerCase()
                            );
                            return {
                              ...prev,
                              workContext: {
                                ...wc,
                                projectAliases: [
                                  ...filtered,
                                  { alias, name, mission },
                                ],
                              },
                            };
                          });
                          setNewAliasSlug("");
                          setNewAliasName("");
                          setNewAliasMission("");
                        }}
                        className="col-span-1 flex items-center justify-center rounded border border-sky-400/40 bg-sky-500/20 text-sky-100 hover:bg-sky-500/30 disabled:opacity-40"
                        title="Add project alias"
                      >
                        <Plus className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    {workBriefPreview?.briefMarkdown && (
                      <pre className="max-h-36 overflow-y-auto whitespace-pre-wrap rounded border border-white/10 bg-black/35 p-2 text-[10px] leading-relaxed text-slate-300">
                        {workBriefPreview.briefMarkdown}
                      </pre>
                    )}
                  </div>
                </SettingRow>

                <SettingRow
                  settingId="thread-reentry-catchup"
                  highlighted={highlightedSettingId === "thread-reentry-catchup"}
                  title="Thread Re-Entry Catch-Up Card"
                  description="When switching back to a parallel agent thread you've been away from, flashes a compact 2-line catch-up card that auto-dismisses when you speak or after 12s."
                  vertical
                  badge={
                    <ToggleSwitch
                      tone="emerald"
                      ariaLabel="Thread Re-Entry Catch-Up Card"
                      checked={
                        draft.workContext?.threadReentryCardEnabled ??
                        DEFAULT_WORK_CONTEXT_SETTINGS.threadReentryCardEnabled
                      }
                      onChange={(threadReentryCardEnabled) =>
                        commitDraft((prev) => ({
                          ...prev,
                          workContext: {
                            ...DEFAULT_WORK_CONTEXT_SETTINGS,
                            ...(prev.workContext ?? {}),
                            threadReentryCardEnabled,
                          },
                        }))
                      }
                    />
                  }
                >
                  {(draft.workContext?.threadReentryCardEnabled ?? true) && (
                    <div className="flex items-center gap-1.5 pt-1">
                      <span className="text-[10px] text-slate-400">
                        Show after away for:
                      </span>
                      {[1, 3, 5, 10].map((mins) => {
                        const active =
                          (draft.workContext?.reentryAwayMins ?? 3) === mins;
                        return (
                          <button
                            key={mins}
                            type="button"
                            onClick={() =>
                              commitDraft((prev) => ({
                                ...prev,
                                workContext: {
                                  ...DEFAULT_WORK_CONTEXT_SETTINGS,
                                  ...(prev.workContext ?? {}),
                                  reentryAwayMins: mins,
                                },
                              }))
                            }
                            className={`rounded border px-2 py-0.5 text-[10px] transition ${
                              active
                                ? "border-emerald-400/50 bg-emerald-500/20 text-emerald-100"
                                : "border-white/10 bg-black/20 text-slate-300 hover:bg-white/[0.06]"
                            }`}
                          >
                            {mins}m
                          </button>
                        );
                      })}
                    </div>
                  )}
                </SettingRow>

                <SettingRow
                  settingId="auto-rename-agent-threads"
                  highlighted={
                    highlightedSettingId === "auto-rename-agent-threads"
                  }
                  title="Auto-Rename Drifted Agent Threads"
                  description="Opt-in: updates stale Orca tabs/panes and Antigravity thread titles to match their live topic after a turn finishes. Never overwrites titles you manually edited."
                >
                  <ToggleSwitch
                    tone="amber"
                    ariaLabel="Auto-Rename Drifted Agent Threads"
                    checked={
                      draft.workContext?.autoRenameAgentThreads ??
                      DEFAULT_WORK_CONTEXT_SETTINGS.autoRenameAgentThreads
                    }
                    onChange={(autoRenameAgentThreads) =>
                      commitDraft((prev) => ({
                        ...prev,
                        workContext: {
                          ...DEFAULT_WORK_CONTEXT_SETTINGS,
                          ...(prev.workContext ?? {}),
                          autoRenameAgentThreads,
                        },
                      }))
                    }
                  />
                </SettingRow>

                <SettingRow
                  settingId="voice-wake-word"
                  highlighted={highlightedSettingId === "voice-wake-word"}
                  title="Ask HUD Wake Word"
                  description='Start speaking with this word (e.g. "Bugle, what’s on my screen?") from any app to ask Bugle directly—even if your cursor is inside a text box, without typing into it.'
                  vertical
                  badge={
                    <ToggleSwitch
                      tone="sky"
                      ariaLabel="Ask HUD Wake Word"
                      checked={draft.stt.wakeWordEnabled ?? true}
                      onChange={(wakeWordEnabled) =>
                        commitDraft((prev) => ({
                          ...prev,
                          stt: { ...prev.stt, wakeWordEnabled },
                        }))
                      }
                    />
                  }
                >
                  {(draft.stt.wakeWordEnabled ?? true) && (
                    <div className="space-y-2">
                      <input
                        type="text"
                        aria-label="Ask HUD wake word"
                        className={inputClass}
                        placeholder="e.g. bugle"
                        value={draft.stt.wakeWord ?? "bugle"}
                        onChange={(e) =>
                          commitDraft(
                            (prev) => ({
                              ...prev,
                              stt: {
                                ...prev.stt,
                                wakeWord: e.target.value,
                              },
                            }),
                            "debounced"
                          )
                        }
                        onBlur={flushPendingSave}
                      />
                      <div className="flex flex-wrap items-center gap-1.5">
                        {[
                          "bugle",
                          "hey bugle",
                          "jarvis",
                          "computer",
                          "assistant",
                        ].map((preset) => {
                          const current = (draft.stt.wakeWord ?? "bugle")
                            .trim()
                            .toLowerCase();
                          const active = current === preset;
                          return (
                            <button
                              key={preset}
                              type="button"
                              onClick={() =>
                                commitDraft((prev) => ({
                                  ...prev,
                                  stt: {
                                    ...prev.stt,
                                    wakeWord: preset,
                                  },
                                }))
                              }
                              className={`rounded-md border px-2 py-0.5 text-[10px] transition ${
                                active
                                  ? "border-sky-400/50 bg-sky-500/20 text-sky-100"
                                  : "border-white/10 bg-white/[0.03] text-slate-300 hover:bg-white/[0.08]"
                              }`}
                            >
                              &ldquo;{preset}&rdquo;
                            </button>
                          );
                        })}
                      </div>
                      <p className="text-[9.5px] leading-snug text-slate-500">
                        Comma-separated aliases supported (e.g.{" "}
                        <code className="text-slate-300">bugle, hey bugle</code>
                        ). Say it alone and pause, or in one breath. Normal
                        sentences like &ldquo;Bugle is crashing&rdquo; stay as
                        dictation inside text boxes.
                      </p>
                      {draft.stt.provider !== "localWhisper" && (
                        <p className="text-[9.5px] leading-snug text-amber-300/90">
                          Hands-free wake word requires Local Whisper with
                          Always-On Voice enabled.
                        </p>
                      )}
                    </div>
                  )}
                </SettingRow>

                <SettingRow
                  settingId="voice-ask-send-keyword"
                  highlighted={highlightedSettingId === "voice-ask-send-keyword"}
                  title="Voice Submit Keyword"
                  description='Say this word or phrase at the end of a prompt (e.g. "submit" or "send") to strip it and press Enter in Orca, Claude, Slack, terminals, or Ask HUD without touching the keyboard.'
                  vertical
                  badge={
                    <ToggleSwitch
                      tone="sky"
                      ariaLabel="Voice Submit Keyword"
                      checked={draft.stt.askSendKeywordEnabled ?? true}
                      onChange={(askSendKeywordEnabled) =>
                        commitDraft((prev) => ({
                          ...prev,
                          stt: { ...prev.stt, askSendKeywordEnabled },
                        }))
                      }
                    />
                  }
                >
                  {(draft.stt.askSendKeywordEnabled ?? true) && (
                    <div className="space-y-2">
                      <input
                        type="text"
                        aria-label="Ask send keyword"
                        className={inputClass}
                        placeholder="e.g. submit, send, send it"
                        value={draft.stt.askSendKeyword ?? "submit, send, send it"}
                        onChange={(e) =>
                          commitDraft(
                            (prev) => ({
                              ...prev,
                              stt: {
                                ...prev.stt,
                                askSendKeyword: e.target.value,
                              },
                            }),
                            "debounced"
                          )
                        }
                        onBlur={flushPendingSave}
                      />
                      <div className="flex flex-wrap items-center gap-1.5">
                        {[
                          "submit, send, send it",
                          "submit, send",
                          "submit",
                          "send",
                          "over",
                          "go ahead",
                        ].map((preset) => {
                          const current = (
                            draft.stt.askSendKeyword ?? "submit, send, send it"
                          )
                            .trim()
                            .toLowerCase();
                          const active = current === preset;
                          return (
                            <button
                              key={preset}
                              type="button"
                              onClick={() =>
                                commitDraft((prev) => ({
                                  ...prev,
                                  stt: {
                                    ...prev.stt,
                                    askSendKeyword: preset,
                                  },
                                }))
                              }
                              className={`rounded-md border px-2 py-0.5 text-[10px] transition ${
                                active
                                  ? "border-sky-400/50 bg-sky-500/20 text-sky-100"
                                  : "border-white/10 bg-white/[0.03] text-slate-300 hover:bg-white/[0.08]"
                              }`}
                            >
                              &ldquo;{preset}&rdquo;
                            </button>
                          );
                        })}
                      </div>
                      <p className="text-[9.5px] leading-snug text-slate-500">
                        Comma-separated aliases supported (e.g.{" "}
                        <code className="text-slate-300">submit, send, send it</code>
                        ). Stripped cleanly before hitting Enter or sending.
                      </p>
                      {draft.stt.provider !== "localWhisper" && (
                        <p className="text-[9.5px] leading-snug text-amber-300/90">
                          Hands-free auto-stop requires Local Whisper; with cloud
                          speech recognition the trailing keyword is stripped when you stop.
                        </p>
                      )}
                    </div>
                  )}
                </SettingRow>
              </SettingCard>

              <SettingCard
                title="Personalization & Accent Accuracy"
                description="Teach custom spelling, heard-as aliases, and recognition accuracy."
                icon={<Sparkles className="h-3.5 w-3.5 text-sky-300" />}
              >
                <SettingRow
                  settingId="voice-dictionary"
                  highlighted={highlightedSettingId === "voice-dictionary"}
                  title="Personal Dictionary"
                  description="Fixes spelling & aliases instantly as you speak and guides speech recognition."
                  vertical
                >
                  <PersonalDictionaryInput
                    values={draft.stt.customVocabulary ?? []}
                    onChange={(customVocabulary) =>
                      commitDraft((prev) => ({
                        ...prev,
                        stt: { ...prev.stt, customVocabulary },
                      }))
                    }
                  />
                </SettingRow>

                <SettingRow
                  title="Final Polish Accuracy"
                  description="Higher accuracy improves accent recognition on final polish."
                >
                  <SegmentedControl
                    size="xs"
                    ariaLabel="Final Polish Accuracy"
                    value={String(draft.stt.finalPassBeamSize ?? 3)}
                    options={[
                      { value: "1", label: "Fast" },
                      { value: "3", label: "Balanced" },
                      { value: "5", label: "Max" },
                    ]}
                    onChange={(val) =>
                      commitDraft((prev) => ({
                        ...prev,
                        stt: {
                          ...prev.stt,
                          finalPassBeamSize: parseInt(val, 10) || 3,
                        },
                      }))
                    }
                  />
                </SettingRow>

                <SettingRow
                  title="Remove filler words"
                  description="Instantly strips “um”, “uh”, and “er” while preserving acronyms & punctuation."
                >
                  <ToggleSwitch
                    ariaLabel="Remove filler words"
                    checked={draft.stt.removeFillerWords ?? true}
                    onChange={(removeFillerWords) =>
                      commitDraft((prev) => ({
                        ...prev,
                        stt: { ...prev.stt, removeFillerWords },
                      }))
                    }
                  />
                </SettingRow>

                <SettingRow
                  title="Use on-screen terms for better spelling"
                  description="Reads visible code symbols and window titles to improve proper nouns."
                >
                  <ToggleSwitch
                    ariaLabel="Use on-screen terms for better spelling"
                    checked={draft.stt.useScreenContextPrompt ?? true}
                    onChange={(useScreenContextPrompt) =>
                      commitDraft((prev) => ({
                        ...prev,
                        stt: { ...prev.stt, useScreenContextPrompt },
                      }))
                    }
                  />
                </SettingRow>

                <SettingRow
                  title="Auto-learn frequent vocabulary"
                  description={
                    <span>
                      Learns technical terms as you dictate ·{" "}
                      <strong className="text-slate-200">
                        {voiceDatasetStats?.learnedVocabCount ?? 0}
                      </strong>{" "}
                      terms,{" "}
                      <strong className="text-slate-200">
                        {voiceDatasetStats?.correctionExampleCount ?? 0}
                      </strong>{" "}
                      fixes
                      {((voiceDatasetStats?.learnedVocabCount ?? 0) > 0 ||
                        (voiceDatasetStats?.correctionExampleCount ?? 0) > 0) && (
                        <button
                          type="button"
                          disabled={clearingLearnedVocab}
                          onClick={handleClearLearnedVocab}
                          className="ml-2 text-rose-300 underline-offset-2 hover:text-rose-200 hover:underline disabled:opacity-50"
                        >
                          Clear learned
                        </button>
                      )}
                    </span>
                  }
                >
                  <ToggleSwitch
                    ariaLabel="Auto-learn frequent vocabulary"
                    checked={draft.stt.autoLearnVocabulary ?? true}
                    onChange={(autoLearnVocabulary) =>
                      commitDraft((prev) => ({
                        ...prev,
                        stt: { ...prev.stt, autoLearnVocabulary },
                      }))
                    }
                  />
                </SettingRow>

                <SettingRow
                  title="Smart Accent Polish"
                  description="Only runs on uncertain transcriptions using screen context & past edits via your configured AI model."
                >
                  <ToggleSwitch
                    ariaLabel="Smart Accent Polish"
                    checked={draft.stt.smartPolish ?? false}
                    onChange={(smartPolish) =>
                      commitDraft((prev) => ({
                        ...prev,
                        stt: { ...prev.stt, smartPolish },
                      }))
                    }
                  />
                </SettingRow>
              </SettingCard>

              <SettingCard
                title="Per-App Voice Routing (Type vs Ask HUD)"
                description="Choose which apps receive live voice typing and which apps route your voice to Ask HUD with automatic screenshot & page context."
                icon={<Keyboard className="h-3.5 w-3.5 text-amber-300" />}
              >
                <SettingRow
                  settingId="voice-app-routing"
                  highlighted={highlightedSettingId === "voice-app-routing"}
                  title="Default voice action"
                  description="Coding apps types into Orca, editors, & terminals while asking HUD about Chrome/web pages."
                >
                  <SegmentedControl
                    size="xs"
                    ariaLabel="Default voice action"
                    value={draft.voiceAppRouting?.mode ?? "codingApps"}
                    options={[
                      { value: "codingApps", label: "Coding apps" },
                      { value: "allApps", label: "All apps" },
                      { value: "selectedAppsOnly", label: "Selected only" },
                    ]}
                    onChange={(mode) =>
                      commitDraft((prev) => ({
                        ...prev,
                        voiceAppRouting: {
                          mode,
                          typeApps: prev.voiceAppRouting?.typeApps ?? [],
                          askApps: prev.voiceAppRouting?.askApps ?? [],
                        },
                      }))
                    }
                  />
                </SettingRow>

                <SettingRow
                  vertical
                  title="Always Type into these apps"
                  description="Voice live-types straight into the focused input in these apps (overrides default)."
                >
                  <ChipInput
                    ariaLabel="Always Type into these apps"
                    tone="emerald"
                    values={draft.voiceAppRouting?.typeApps ?? []}
                    placeholder="Add app name (e.g. Orca, Slack, Notion)…"
                    suggestions={[
                      "Orca",
                      "Cursor",
                      "Visual Studio Code",
                      "Ghostty",
                      "Warp",
                      "Slack",
                      "Notion",
                    ]}
                    emptyHint="No custom Type overrides yet — Coding apps auto-type into Orca, IDEs, and terminals."
                    onChange={(typeApps) => {
                      const lowerSet = new Set(
                        typeApps.map((a) => a.trim().toLowerCase())
                      );
                      commitDraft((prev) => ({
                        ...prev,
                        voiceAppRouting: {
                          mode: prev.voiceAppRouting?.mode ?? "codingApps",
                          typeApps,
                          askApps: (prev.voiceAppRouting?.askApps ?? []).filter(
                            (a) => !lowerSet.has(a.trim().toLowerCase())
                          ),
                        },
                      }));
                    }}
                  />
                </SettingRow>

                <SettingRow
                  vertical
                  title="Always Ask HUD in these apps"
                  description="Voice asks the HUD AI using a fresh screenshot, URL, and on-screen text instead of typing."
                >
                  <ChipInput
                    ariaLabel="Always Ask HUD in these apps"
                    tone="slate"
                    values={draft.voiceAppRouting?.askApps ?? []}
                    placeholder="Add app name (e.g. Google Chrome, Safari, Preview)…"
                    suggestions={[
                      "Google Chrome",
                      "Safari",
                      "Arc",
                      "Firefox",
                      "Preview",
                      "Finder",
                    ]}
                    emptyHint="No custom Ask overrides yet — under Coding apps default, browsers & readers already Ask HUD."
                    onChange={(askApps) => {
                      const lowerSet = new Set(
                        askApps.map((a) => a.trim().toLowerCase())
                      );
                      commitDraft((prev) => ({
                        ...prev,
                        voiceAppRouting: {
                          mode: prev.voiceAppRouting?.mode ?? "codingApps",
                          typeApps: (prev.voiceAppRouting?.typeApps ?? []).filter(
                            (a) => !lowerSet.has(a.trim().toLowerCase())
                          ),
                          askApps,
                        },
                      }));
                    }}
                  />
                </SettingRow>
              </SettingCard>
            </>
          )}

          {/* ===================== AGENTS & MCP ===================== */}
          {tab === "agents" && (
            <>
              <SettingCard
                title="Coding Agent Integrations (MCP + Auto-Rule)"
                description={`Enable MCP to wire ${BRAND.name}’s live screen & memory tools into an agent, and Auto-Rule so it proactively checks what you’re seeing.`}
                icon={<Terminal className="h-3.5 w-3.5 text-sky-400" />}
              >
                <div
                  data-setting-id="agents-mcp"
                  className={`space-y-2 py-2.5 transition-all duration-300 ${
                    highlightedSettingId === "agents-mcp"
                      ? "-mx-2 rounded-lg bg-sky-500/12 px-2 ring-1 ring-sky-400/55"
                      : ""
                  }`}
                >
                  {mcpUsage && (
                    <div className="flex flex-wrap items-center justify-between gap-1.5 rounded-lg border border-white/[0.06] bg-white/[0.025] px-2.5 py-1.5 text-[10px] text-slate-300">
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`h-1.5 w-1.5 rounded-full ${
                            mcpUsage.totalCalls > 0
                              ? "bg-emerald-400"
                              : mcpUsage.connectedClients.length > 0
                                ? "bg-sky-400"
                                : "bg-slate-500"
                          }`}
                        />
                        {mcpUsage.totalCalls > 0 ? (
                          <span>
                            Session activity:{" "}
                            <strong className="font-semibold text-slate-100">
                              {mcpUsage.totalCalls}{" "}
                              {mcpUsage.totalCalls === 1 ? "call" : "calls"}
                            </strong>
                            {mcpUsage.lastTool ? (
                              <>
                                {" "}
                                · last{" "}
                                <code className="rounded bg-white/[0.06] px-1 py-0.5 font-mono text-[9.5px] text-sky-200">
                                  {mcpUsage.lastTool}
                                </code>
                                {mcpUsage.toolLatencies?.[mcpUsage.lastTool] ? (
                                  <span className="ml-1 font-mono text-[9.5px] text-slate-400">
                                    (
                                    {mcpUsage.toolLatencies[
                                      mcpUsage.lastTool
                                    ].lastMs.toFixed(0)}
                                    ms · avg{" "}
                                    {mcpUsage.toolLatencies[
                                      mcpUsage.lastTool
                                    ].avgMs.toFixed(0)}
                                    ms)
                                  </span>
                                ) : null}
                              </>
                            ) : null}
                          </span>
                        ) : mcpUsage.connectedClients.length > 0 ? (
                          <span>
                            MCP connected ({mcpUsage.connectedClients.join(", ")}) · 0 calls this session
                          </span>
                        ) : (
                          <span className="text-slate-400">
                            No MCP tool calls yet this session — enable Rule/Skill below so agents query {BRAND.name} proactively.
                          </span>
                        )}
                      </div>
                      {mcpUsage.totalCalls > 0 && mcpUsage.connectedClients.length > 0 && (
                        <span className="text-[9.5px] text-slate-400">
                          Clients: {mcpUsage.connectedClients.join(", ")}
                        </span>
                      )}
                    </div>
                  )}

                  {mcpClients.length === 0 ? (
                    <div className="text-[10.5px] text-slate-400">
                      Detecting installed coding agents…
                    </div>
                  ) : (
                    <div className="space-y-1.5">
                      {mcpClients.map((client) => {
                        const busy = wiringClientId === client.id;
                        return (
                          <div
                            key={client.id}
                            className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.07] bg-slate-950/60 px-2.5 py-2"
                          >
                            <div className="min-w-0">
                              <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-100">
                                <span>{client.name}</span>
                                {client.configured && !client.needsUpdate ? (
                                  <span className="rounded-full border border-emerald-400/30 bg-emerald-500/15 px-1.5 py-0.2 text-[9px] text-emerald-200">
                                    Connected
                                  </span>
                                ) : client.needsUpdate ? (
                                  <span
                                    className="rounded-full border border-amber-400/35 bg-amber-500/15 px-1.5 py-0.2 text-[9px] text-amber-200"
                                    title={
                                      client.ruleNeedsUpdate
                                        ? "Auto-context rule/skill is outdated — click Update to refresh"
                                        : "MCP config needs an update"
                                    }
                                  >
                                    {client.ruleNeedsUpdate
                                      ? "Rule update"
                                      : "Update needed"}
                                  </span>
                                ) : client.detected ? (
                                  <span className="rounded-full border border-white/10 bg-white/[0.06] px-1.5 py-0.2 text-[9px] text-slate-300">
                                    Detected
                                  </span>
                                ) : (
                                  <span className="rounded-full border border-white/5 bg-white/[0.03] px-1.5 py-0.2 text-[9px] text-slate-500">
                                    Not detected
                                  </span>
                                )}
                              </div>
                              <div
                                className="truncate font-mono text-[9.5px] text-slate-500"
                                title={client.configPath}
                              >
                                {client.configPath}
                              </div>
                            </div>

                            <div className="flex shrink-0 items-center gap-2">
                              {client.rulePath && (
                                <div
                                  className="flex items-center gap-1.5"
                                  title={
                                    client.ruleInstalled
                                      ? `Auto-context rule active at ${client.rulePath}`
                                      : `Install always-on auto-context rule at ${client.rulePath}`
                                  }
                                >
                                  <span className="text-[9.5px] text-slate-400">
                                    {client.id === "antigravity" ? "Skill" : "Rule"}
                                  </span>
                                  <ToggleSwitch
                                    tone="emerald"
                                    disabled={busy}
                                    ariaLabel={`Toggle auto-context rule for ${client.name}`}
                                    checked={client.ruleInstalled}
                                    onChange={async (nextEnabled) => {
                                      setWiringClientId(client.id);
                                      setMcpWireFeedback(null);
                                      try {
                                        const res =
                                          await api.setMcpRuleEnabled(
                                            client.id,
                                            nextEnabled
                                          );
                                        setMcpClients((prev) =>
                                          prev.map((c) =>
                                            c.id === res.client.id
                                              ? res.client
                                              : c
                                          )
                                        );
                                        setMcpWireFeedback(res.message);
                                      } catch (err) {
                                        setMcpWireFeedback(
                                          `Failed to toggle rule for ${client.name}: ${String(err)}`
                                        );
                                      } finally {
                                        setWiringClientId(null);
                                      }
                                    }}
                                  />
                                </div>
                              )}

                              {client.needsUpdate ? (
                                <button
                                  type="button"
                                  disabled={busy}
                                  onClick={async () => {
                                    setWiringClientId(client.id);
                                    setMcpWireFeedback(null);
                                    try {
                                      const res = await api.installMcpClient(
                                        client.id,
                                        client.ruleInstalled
                                      );
                                      setMcpClients((prev) =>
                                        prev.map((c) =>
                                          c.id === res.client.id
                                            ? res.client
                                            : c
                                        )
                                      );
                                      setMcpWireFeedback(res.message);
                                    } catch (err) {
                                      setMcpWireFeedback(
                                        `Failed to update ${client.name}: ${String(err)}`
                                      );
                                    } finally {
                                      setWiringClientId(null);
                                    }
                                  }}
                                  className="rounded-md border border-amber-400/45 bg-amber-500/20 px-2 py-0.5 text-[10px] font-medium text-amber-100 hover:bg-amber-500/30 disabled:opacity-50"
                                >
                                  {busy
                                    ? "Updating…"
                                    : client.ruleNeedsUpdate
                                      ? "Update"
                                      : "Update MCP"}
                                </button>
                              ) : (
                                <div className="flex items-center gap-1.5">
                                  <span className="text-[9.5px] text-slate-400">
                                    MCP
                                  </span>
                                  <ToggleSwitch
                                    tone="sky"
                                    disabled={busy}
                                    ariaLabel={`Toggle MCP for ${client.name}`}
                                    checked={client.configured}
                                    onChange={async (enable) => {
                                      setWiringClientId(client.id);
                                      setMcpWireFeedback(null);
                                      try {
                                        const res = enable
                                          ? await api.installMcpClient(
                                              client.id,
                                              Boolean(client.rulePath)
                                            )
                                          : await api.uninstallMcpClient(
                                              client.id
                                            );
                                        setMcpClients((prev) =>
                                          prev.map((c) =>
                                            c.id === res.client.id
                                              ? res.client
                                              : c
                                          )
                                        );
                                        setMcpWireFeedback(res.message);
                                      } catch (err) {
                                        setMcpWireFeedback(
                                          `Failed to update ${client.name}: ${String(err)}`
                                        );
                                      } finally {
                                        setWiringClientId(null);
                                      }
                                    }}
                                  />
                                </div>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {mcpWireFeedback && (
                    <p className="text-[10px] text-emerald-300">
                      {mcpWireFeedback}
                    </p>
                  )}
                </div>

                <SettingRow
                  settingId="agents-input-context"
                  highlighted={highlightedSettingId === "agents-input-context"}
                  title="Automatic Post-Dictation Context"
                  description="Append smart [HUD Context | …] trailer when dictating into coding apps."
                >
                  <SegmentedControl
                    size="xs"
                    ariaLabel="Automatic Post-Dictation Context"
                    value={draft.inputContextMode ?? "codingApps"}
                    options={[
                      { value: "codingApps", label: "Coding apps" },
                      { value: "always", label: "All apps" },
                      { value: "off", label: "Off" },
                    ]}
                    onChange={(inputContextMode) =>
                      commitDraft((prev) => ({ ...prev, inputContextMode }))
                    }
                  />
                </SettingRow>
              </SettingCard>

              <SettingCard
                title="Live Agent Target Routing"
                description="Choose how dictation and Ask actions deliver output."
                right={
                  <button
                    type="button"
                    onClick={onRefreshSessions}
                    className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-0.5 text-[10px] text-slate-300 hover:bg-white/10"
                  >
                    <RefreshCw className="h-2.5 w-2.5" />
                    Refresh Sessions
                  </button>
                }
              >
                <SettingRow
                  settingId="agents-routing"
                  highlighted={highlightedSettingId === "agents-routing"}
                  title="Target Mode"
                  vertical
                >
                  <div className="space-y-2">
                    <select
                      className={inputClass}
                      value={draft.activeTarget.kind}
                      onChange={(e) =>
                        commitDraft((prev) => ({
                          ...prev,
                          activeTarget: {
                            ...prev.activeTarget,
                            kind: e.target.value as AgentTargetKind,
                          },
                        }))
                      }
                    >
                      <option value="directVlm">
                        HUD Assistant (Screen Q&amp;A)
                      </option>
                      <option value="focusedAppPaste">
                        Focused Input — Live Dictation (
                        {isMac ? "⌥Space" : "Alt+Space"})
                      </option>
                      <option value="focusedAppAiDraft">
                        Focused Input — AI Draft → Paste (AI → {pasteKey})
                      </option>
                      <option value="orcaTerminal">
                        Live Orca Agent Terminal (agy / Claude / Codex)
                      </option>
                      <option value="tmuxPane">Live tmux Pane</option>
                      <option value="activeTerminal">
                        {isMac
                          ? "macOS Terminal App Paste"
                          : "Active Terminal App Paste"}
                      </option>
                      <option value="managedAntigravity">
                        Managed Antigravity Agent (SDK)
                      </option>
                    </select>

                    {draft.activeTarget.kind === "orcaTerminal" &&
                      (() => {
                        const orcaOnly = sessions.filter(
                          (s) => s.kind === "orcaTerminal"
                        );
                        const selectedHandle =
                          draft.activeTarget.orcaTerminalHandle || "";
                        const selectedMissing =
                          selectedHandle !== "" &&
                          !orcaOnly.some((s) => s.id === selectedHandle);
                        return (
                          <div>
                            <label className={labelClass}>
                              Live Orca Terminal
                            </label>
                            <select
                              className={inputClass}
                              value={selectedHandle}
                              onChange={(e) => {
                                const handle = e.target.value;
                                const match = orcaOnly.find(
                                  (s) => s.id === handle
                                );
                                commitDraft((prev) => ({
                                  ...prev,
                                  activeTarget: {
                                    ...prev.activeTarget,
                                    orcaTerminalHandle: handle || null,
                                    orcaTerminalLabel:
                                      match?.label ||
                                      (handle === selectedHandle
                                        ? prev.activeTarget.orcaTerminalLabel
                                        : null),
                                  },
                                }));
                              }}
                            >
                              <option value="">
                                -- Choose an Orca terminal --
                              </option>
                              {selectedMissing && (
                                <option value={selectedHandle}>
                                  {draft.activeTarget.orcaTerminalLabel ||
                                    selectedHandle}{" "}
                                  (Disconnected)
                                </option>
                              )}
                              {orcaOnly.map((s) => (
                                <option key={s.id} value={s.id}>
                                  {s.label}
                                </option>
                              ))}
                            </select>
                          </div>
                        );
                      })()}

                    {draft.activeTarget.kind === "tmuxPane" && (
                      <div>
                        <label className={labelClass}>tmux Target Pane</label>
                        <input
                          className={inputClass}
                          placeholder="main:0.0"
                          value={draft.activeTarget.tmuxTarget || ""}
                          onChange={(e) =>
                            commitDraft(
                              (prev) => ({
                                ...prev,
                                activeTarget: {
                                  ...prev.activeTarget,
                                  tmuxTarget: e.target.value || null,
                                },
                              }),
                              "debounced"
                            )
                          }
                          onBlur={flushPendingSave}
                        />
                      </div>
                    )}
                  </div>
                </SettingRow>

                <SettingRow
                  title="Attach screenshot path"
                  description="Include the saved screenshot path when sending to a terminal or agent."
                >
                  <ToggleSwitch
                    ariaLabel="Attach screenshot path"
                    checked={draft.activeTarget.includeScreenshotPath}
                    onChange={(includeScreenshotPath) =>
                      commitDraft((prev) => ({
                        ...prev,
                        activeTarget: {
                          ...prev.activeTarget,
                          includeScreenshotPath,
                        },
                      }))
                    }
                  />
                </SettingRow>

                <SettingRow
                  title="Auto-submit (Enter)"
                  description="Press Enter automatically after pasting into a target agent."
                >
                  <ToggleSwitch
                    ariaLabel="Auto-submit Enter"
                    checked={draft.activeTarget.autoSubmit}
                    onChange={(autoSubmit) =>
                      commitDraft((prev) => ({
                        ...prev,
                        activeTarget: { ...prev.activeTarget, autoSubmit },
                      }))
                    }
                  />
                </SettingRow>
              </SettingCard>

              <GhostCursorPanel
                value={draft.ghostCursor}
                highlightedSettingId={highlightedSettingId}
                onChange={(patch) =>
                  commitDraft((prev) => ({
                    ...prev,
                    ghostCursor: {
                      ...normalizeGhostCursorSettings(prev.ghostCursor),
                      ...patch,
                    },
                  }))
                }
              />

              <CollapsibleSection
                title="Manual MCP JSON & Endpoint Details"
                badge={
                  <span className="font-mono text-[9.5px] text-sky-300/80">
                    {mcpEndpoint}
                  </span>
                }
              >
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <p className="select-text truncate text-[10px] text-slate-400">
                      Token: <code className="text-slate-300">{mcpTokenPath}</code>
                    </p>
                    <div className="flex shrink-0 items-center gap-1.5">
                      <button
                        type="button"
                        onClick={handleRotateMcpToken}
                        disabled={rotatingMcpToken}
                        title="Generate a fresh 256-bit MCP bearer token immediately (connected MCP bridges auto-reload without restarting)"
                        className="inline-flex shrink-0 items-center gap-1 rounded-md border border-amber-400/35 bg-amber-500/15 px-2 py-0.5 text-[10px] text-amber-200 hover:bg-amber-500/25 disabled:opacity-50"
                      >
                        {rotatedMcpToken ? (
                          <>
                            <Check className="h-3 w-3 text-emerald-400" />
                            Rotated
                          </>
                        ) : (
                          <>
                            <RefreshCw className={`h-3 w-3 ${rotatingMcpToken ? "animate-spin" : ""}`} />
                            Rotate Token
                          </>
                        )}
                      </button>
                      <button
                        type="button"
                        onClick={handleCopySnippet}
                        disabled={!mcpSnippet}
                        className="inline-flex shrink-0 items-center gap-1 rounded-md border border-sky-400/35 bg-sky-500/15 px-2 py-0.5 text-[10px] text-sky-200 hover:bg-sky-500/25 disabled:opacity-50"
                      >
                        {copiedSnippet ? (
                          <>
                            <Check className="h-3 w-3 text-emerald-400" />
                            Copied
                          </>
                        ) : (
                          <>
                            <Copy className="h-3 w-3" />
                            Copy JSON
                          </>
                        )}
                      </button>
                    </div>
                  </div>
                  <pre className="max-h-36 select-text overflow-auto rounded-lg border border-white/10 bg-slate-950 p-2 font-mono text-[10px] text-sky-200">
                    {mcpSnippet || "Loading MCP config…"}
                  </pre>
                </div>
              </CollapsibleSection>
            </>
          )}

          {/* ===================== MODELS & KEYS ===================== */}
          {tab === "models" && (
            <>
              <SettingCard
                title="Memory & CPU Usage"
                description="Live process memory and processor usage for this app and the built-in local AI worker."
                icon={<HardDrive className="h-3.5 w-3.5 text-emerald-400" />}
              >
                <SettingRow
                  settingId="models-resource-usage"
                  highlighted={highlightedSettingId === "models-resource-usage"}
                  title="Live Process Telemetry"
                  description="Updates every 3 seconds while this tab is open."
                  vertical
                >
                  <div className="space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/[0.08] bg-white/[0.03] px-3 py-2">
                      <div className="flex flex-wrap items-center gap-4">
                        <div>
                          <div className="text-[10px] uppercase tracking-wider text-slate-400">
                            Total Memory
                          </div>
                          <div
                            className="font-mono text-sm font-semibold text-slate-100"
                            data-testid="resource-total-ram"
                          >
                            {resourceUsage
                              ? formatResourceBytes(resourceUsage.totalRssBytes)
                              : "—"}
                          </div>
                        </div>
                        <div className="h-6 w-px bg-white/[0.08]" />
                        <div>
                          <div className="text-[10px] uppercase tracking-wider text-slate-400">
                            Total CPU
                          </div>
                          <div
                            className="font-mono text-sm font-semibold text-slate-100"
                            data-testid="resource-total-cpu"
                          >
                            {resourceUsage
                              ? `${resourceUsage.totalCpuPercent.toFixed(1)}%`
                              : "—"}
                          </div>
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => void refreshResourceUsage()}
                        disabled={refreshingResources}
                        className="inline-flex items-center gap-1 rounded-md border border-white/[0.1] bg-white/[0.04] px-2 py-1 text-[10.5px] text-slate-300 transition hover:bg-white/[0.08] disabled:opacity-50"
                      >
                        <RefreshCw
                          className={`h-3 w-3 ${refreshingResources ? "animate-spin" : ""}`}
                        />
                        Refresh
                      </button>
                    </div>

                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                      <div className="rounded-lg border border-white/[0.08] bg-white/[0.02] p-2.5">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[11px] font-medium text-slate-200">
                            {BRAND.name} App
                          </span>
                          <span className="font-mono text-[11px] text-slate-300">
                            {resourceUsage
                              ? `${formatResourceBytes(resourceUsage.mainRssBytes)} · ${resourceUsage.mainCpuPercent.toFixed(1)}%`
                              : "Loading…"}
                          </span>
                        </div>
                        <div className="mt-1.5 space-y-1 text-[10px] text-slate-400">
                          <div>
                            Speech models:{" "}
                            <span className="font-mono text-slate-300">
                              {resourceUsage &&
                              resourceUsage.loadedWhisperModels.length > 0
                                ? resourceUsage.loadedWhisperModels.join(", ")
                                : "None loaded"}
                            </span>
                          </div>
                          {resourceUsage && resourceUsage.hotMomentCount > 0 && (
                            <div>
                              Recent UI moments:{" "}
                              <span className="font-mono text-slate-300">
                                {resourceUsage.hotMomentCount} (
                                {formatResourceBytes(
                                  resourceUsage.hotMomentBytes
                                )}
                                )
                              </span>
                            </div>
                          )}
                        </div>
                      </div>

                      <div className="rounded-lg border border-white/[0.08] bg-white/[0.02] p-2.5">
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-1.5">
                            <span className="text-[11px] font-medium text-slate-200">
                              Built-in Local AI
                            </span>
                            <span
                              className={`rounded-full px-1.5 py-0.5 text-[9.5px] font-medium ${
                                draft.localChatbotEnabled === false
                                  ? "bg-slate-500/20 text-slate-300"
                                  : resourceUsage?.llmWorkerRunning
                                    ? "bg-amber-500/15 text-amber-300"
                                    : "bg-emerald-500/15 text-emerald-300"
                              }`}
                            >
                              {draft.localChatbotEnabled === false
                                ? "Paused"
                                : resourceUsage?.llmWorkerRunning
                                  ? "Running"
                                  : "Idle"}
                            </span>
                          </div>
                          <span className="font-mono text-[11px] text-slate-300">
                            {resourceUsage
                              ? `${formatResourceBytes(resourceUsage.llmRssBytes)} · ${resourceUsage.llmCpuPercent.toFixed(1)}%`
                              : "Loading…"}
                          </span>
                        </div>
                        <div className="mt-1.5 flex items-center justify-between gap-2 text-[10px] text-slate-400">
                          <div className="truncate">
                            {draft.localChatbotEnabled === false ? (
                              "Paused (0 MB) — models kept on disk"
                            ) : resourceUsage?.llmWorkerRunning ? (
                              <>
                                Model:{" "}
                                <span className="font-mono text-slate-300">
                                  {resourceUsage.llmLoadedModel ?? "Warming…"}
                                </span>
                                {typeof resourceUsage.llmIdleSecs === "number" && (
                                  <span className="ml-1.5 text-slate-500">
                                    · idle {resourceUsage.llmIdleSecs}s
                                  </span>
                                )}
                              </>
                            ) : (
                              "0 MB used — wakes on demand"
                            )}
                          </div>
                          <div className="flex shrink-0 items-center gap-1.5">
                            {draft.localChatbotEnabled === false ? (
                              <button
                                type="button"
                                onClick={() => {
                                  commitDraft((prev) => ({
                                    ...prev,
                                    localChatbotEnabled: true,
                                  }));
                                  window.setTimeout(() => {
                                    void refreshResourceUsage();
                                  }, 250);
                                }}
                                className="rounded-md border border-emerald-400/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-200 transition hover:bg-emerald-500/20"
                              >
                                Resume
                              </button>
                            ) : (
                              <>
                                {resourceUsage?.llmWorkerRunning && (
                                  <button
                                    type="button"
                                    onClick={() => void handleUnloadLocalAi()}
                                    disabled={unloadingLocalAi}
                                    className="rounded-md border border-white/[0.12] bg-white/[0.04] px-2 py-0.5 text-[10px] font-medium text-slate-200 transition hover:bg-white/[0.08] disabled:opacity-50"
                                  >
                                    {unloadingLocalAi ? "Unloading…" : "Unload"}
                                  </button>
                                )}
                                <button
                                  type="button"
                                  onClick={() => {
                                    commitDraft((prev) => ({
                                      ...prev,
                                      localChatbotEnabled: false,
                                    }));
                                    window.setTimeout(() => {
                                      void refreshResourceUsage();
                                    }, 250);
                                  }}
                                  className="rounded-md border border-amber-400/30 bg-amber-500/10 px-2 py-0.5 text-[10px] font-medium text-amber-200 transition hover:bg-amber-500/20"
                                >
                                  Pause
                                </button>
                              </>
                            )}
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </SettingRow>

                <SettingRow
                  settingId="models-local-chatbot"
                  highlighted={highlightedSettingId === "models-local-chatbot"}
                  title="Built-in Local AI Assistant"
                  description="Keep on-device local chat ready for Ask HUD and the On-Page Anchor Pill. Pause it anytime to hold local AI memory at 0 MB without deleting downloaded models — Voice Type, Dashcam, Transcripts, and MCP keep running."
                >
                  <ToggleSwitch
                    checked={draft.localChatbotEnabled ?? true}
                    ariaLabel="Built-in Local AI Assistant"
                    onChange={(enabled) => {
                      commitDraft((prev) => ({
                        ...prev,
                        localChatbotEnabled: enabled,
                      }));
                      window.setTimeout(() => {
                        void refreshResourceUsage();
                      }, 250);
                    }}
                  />
                </SettingRow>
              </SettingCard>

              <SettingCard
                title="Primary AI Model"
                description="Used for Ask HUD, Record answers, and Smart Accent Polish."
                icon={<Cpu className="h-3.5 w-3.5 text-sky-400" />}
              >
                <SettingRow
                  settingId="models-primary"
                  highlighted={highlightedSettingId === "models-primary"}
                  title="Provider & Model"
                  vertical
                >
                  <div className="space-y-2">
                    <div
                      className={
                        draft.primaryModel.provider === "embedded"
                          ? "grid grid-cols-1 gap-2"
                          : "grid grid-cols-2 gap-2"
                      }
                    >
                      <div>
                        <label className={labelClass}>Provider</label>
                        <select
                          className={inputClass}
                          value={draft.primaryModel.provider}
                          onChange={(e) => {
                            const provider = e.target.value as ProviderKind;
                            const defaultModel =
                              PRIMARY_MODEL_PRESETS[provider][0];
                            const defaultBase =
                              provider === "ollama"
                                ? "http://127.0.0.1:11434"
                                : null;
                            commitDraft((prev) => ({
                              ...prev,
                              primaryModel: {
                                ...prev.primaryModel,
                                provider,
                                model: defaultModel,
                                baseUrl: defaultBase,
                              },
                            }));
                            if (provider === "embedded") {
                              void refreshEmbeddedLlmModels();
                            }
                          }}
                        >
                          <option value="embedded">
                            Built-in Local (Offline · Free)
                          </option>
                          <option value="openAi">OpenAI</option>
                          <option value="anthropic">Anthropic</option>
                          <option value="gemini">Google Gemini</option>
                          <option value="ollama">Ollama (Local)</option>
                          <option value="openAiCompatible">
                            OpenAI-Compatible
                          </option>
                        </select>
                      </div>
                      {draft.primaryModel.provider !== "embedded" && (
                        <div>
                          <label className={labelClass}>Model ID</label>
                          <input
                            className={inputClass}
                            value={draft.primaryModel.model}
                            onChange={(e) =>
                              commitDraft(
                                (prev) => ({
                                  ...prev,
                                  primaryModel: {
                                    ...prev.primaryModel,
                                    model: e.target.value,
                                  },
                                }),
                                "debounced"
                              )
                            }
                            onBlur={flushPendingSave}
                          />
                        </div>
                      )}
                    </div>

                    {draft.primaryModel.provider === "embedded" ? (
                      <div className="space-y-1.5">
                        {draft.localChatbotEnabled === false && (
                          <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1.5 text-[10.5px] text-amber-200">
                            Built-in Local AI Assistant is paused above to save
                            memory (downloaded models stay on disk). Resume it
                            anytime or pick a cloud / Ollama provider to use Ask
                            HUD.
                          </div>
                        )}
                        <div className="flex items-center justify-between gap-2">
                          <label className={labelClass}>
                            Built-in Open-Weight Models (Apache-2.0 · Text-Only)
                          </label>
                        </div>
                        <p className="text-[10px] leading-relaxed text-slate-400">
                          Runs 100% locally via the bundled{" "}
                          <code className="font-mono text-slate-300">
                            llama.cpp
                          </code>{" "}
                          Metal worker (0 MB idle RAM). Uses extracted screen
                          text (OCR/AX/URL) + Dashcam memory instead of raw
                          screenshots.
                        </p>
                        {embeddedLlmError && (
                          <div className="rounded-lg border border-rose-500/35 bg-rose-500/10 px-2.5 py-1.5 text-[10.5px] text-rose-200">
                            {embeddedLlmError}
                          </div>
                        )}
                        <div className="space-y-1.5">
                          {(embeddedLlmModels.length > 0
                            ? embeddedLlmModels
                            : [
                                {
                                  id: "qwen3.5-0.8b-q4",
                                  label: "Qwen3.5 0.8B (Ultra-Light, ~508 MB)",
                                  filename: "Qwen3.5-0.8B-Q4_K_M.gguf",
                                  sizeMb: 508,
                                  recommended: false,
                                  downloaded: false,
                                  path: "",
                                },
                                {
                                  id: "qwen3.5-2b-q4",
                                  label: "Qwen3.5 2B (Compact, ~1.2 GB)",
                                  filename: "Qwen3.5-2B-Q4_K_M.gguf",
                                  sizeMb: 1222,
                                  recommended: false,
                                  downloaded: false,
                                  path: "",
                                },
                                {
                                  id: "qwen3.5-4b-q4",
                                  label: "Qwen3.5 4B (Recommended, ~2.6 GB)",
                                  filename: "Qwen3.5-4B-Q4_K_M.gguf",
                                  sizeMb: 2614,
                                  recommended: true,
                                  downloaded: false,
                                  path: "",
                                },
                              ]
                          ).map((m) => {
                            const isSelected = draft.primaryModel.model === m.id;
                            const isDownloading =
                              downloadingEmbeddedLlmId === m.id;
                            const pct =
                              isDownloading && embeddedLlmProgress?.totalBytes
                                ? Math.min(
                                    100,
                                    Math.round(
                                      (embeddedLlmProgress.downloadedBytes /
                                        embeddedLlmProgress.totalBytes) *
                                        100
                                    )
                                  )
                                : null;
                            return (
                              <div
                                key={m.id}
                                className={`rounded-lg border px-2.5 py-2 transition ${
                                  isSelected
                                    ? "border-sky-400/50 bg-sky-500/10"
                                    : "border-white/10 bg-black/25 hover:border-white/20"
                                }`}
                              >
                                <div className="flex items-center justify-between gap-2">
                                  <button
                                    type="button"
                                    onClick={() =>
                                      commitDraft((prev) => ({
                                        ...prev,
                                        primaryModel: {
                                          ...prev.primaryModel,
                                          provider: "embedded",
                                          model: m.id,
                                          baseUrl: null,
                                        },
                                      }))
                                    }
                                    className="flex min-w-0 flex-1 items-center gap-2 text-left"
                                  >
                                    <span
                                      className={`h-2.5 w-2.5 shrink-0 rounded-full border ${
                                        isSelected
                                          ? "border-sky-300 bg-sky-400"
                                          : "border-slate-500 bg-transparent"
                                      }`}
                                    />
                                    <div className="min-w-0">
                                      <div className="truncate text-[11px] font-medium text-slate-100">
                                        {m.label}
                                      </div>
                                      <div className="font-mono text-[9.5px] text-slate-400">
                                        {m.id} · {m.sizeMb} MB
                                      </div>
                                    </div>
                                  </button>

                                  <div className="flex shrink-0 items-center gap-1.5">
                                    {m.downloaded ? (
                                      <>
                                        <span className="rounded-full border border-emerald-400/35 bg-emerald-500/15 px-1.5 py-0.5 text-[9.5px] font-medium text-emerald-200">
                                          Ready
                                        </span>
                                        <button
                                          type="button"
                                          onClick={() =>
                                            void handleDeleteEmbeddedLlm(m.id)
                                          }
                                          title="Delete downloaded weights"
                                          className="rounded-md p-1 text-slate-400 transition hover:bg-rose-500/15 hover:text-rose-300"
                                        >
                                          <Trash2 className="h-3 w-3" />
                                        </button>
                                      </>
                                    ) : isDownloading ? (
                                      <span className="inline-flex items-center gap-1 text-[10px] font-medium text-sky-200">
                                        <Loader2 className="h-3 w-3 animate-spin" />
                                        {pct !== null
                                          ? `${pct}%`
                                          : "Downloading…"}
                                      </span>
                                    ) : (
                                      <button
                                        type="button"
                                        onClick={() =>
                                          void handleDownloadEmbeddedLlm(m.id)
                                        }
                                        disabled={
                                          downloadingEmbeddedLlmId !== null
                                        }
                                        className="inline-flex items-center gap-1 rounded-md border border-sky-400/35 bg-sky-500/15 px-2 py-1 text-[10px] font-medium text-sky-100 transition hover:bg-sky-500/25 disabled:opacity-50"
                                      >
                                        <Download className="h-3 w-3" />
                                        <span>Download</span>
                                      </button>
                                    )}
                                  </div>
                                </div>
                                {isDownloading && (
                                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                                    <div
                                      className="h-full rounded-full bg-sky-400 transition-all duration-200"
                                      style={{
                                        width: `${pct ?? 12}%`,
                                      }}
                                    />
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    ) : (
                      <>
                        {(() => {
                          const hasLive = liveProviderModels.length > 0;
                          const allChoices = hasLive
                            ? liveProviderModels
                            : PRIMARY_MODEL_PRESETS[
                                draft.primaryModel.provider
                              ];
                          const q = liveModelsFilter.trim().toLowerCase();
                          const visibleChoices = q
                            ? allChoices.filter((m) =>
                                m.toLowerCase().includes(q)
                              )
                            : allChoices;
                          return (
                            <div className="space-y-1.5">
                              <div className="flex items-center justify-between gap-2">
                                <div className="flex items-center gap-1.5">
                                  <span className="text-[9.5px] font-medium text-slate-400">
                                    {hasLive
                                      ? `Available from API (${liveProviderModels.length})`
                                      : "Presets"}
                                  </span>
                                  {hasLive && (
                                    <span className="rounded-full border border-emerald-400/30 bg-emerald-500/15 px-1.5 py-0.2 text-[8.5px] font-medium text-emerald-200">
                                      Live
                                    </span>
                                  )}
                                </div>
                                <button
                                  type="button"
                                  onClick={() =>
                                    void fetchLiveProviderModels(
                                      draft.primaryModel.provider,
                                      draft.primaryModel.baseUrl,
                                      true
                                    )
                                  }
                                  disabled={liveModelsLoading}
                                  title="Fetch available models from provider API"
                                  className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[9.5px] text-slate-300 transition hover:bg-white/[0.09] disabled:opacity-50"
                                >
                                  <RefreshCw
                                    className={`h-2.5 w-2.5 ${
                                      liveModelsLoading ? "animate-spin" : ""
                                    }`}
                                  />
                                  <span>
                                    {liveModelsLoading ? "Loading…" : "Refresh"}
                                  </span>
                                </button>
                              </div>

                              {liveModelsError && !hasLive && (
                                <p className="text-[9.5px] leading-snug text-slate-400">
                                  {liveModelsError}
                                </p>
                              )}

                              {allChoices.length > 8 && (
                                <input
                                  type="text"
                                  className={inputClass}
                                  placeholder="Filter available models…"
                                  value={liveModelsFilter}
                                  onChange={(e) =>
                                    setLiveModelsFilter(e.target.value)
                                  }
                                />
                              )}

                              <div className="flex max-h-36 flex-wrap items-center gap-1 overflow-y-auto pr-0.5">
                                {visibleChoices.length > 0 ? (
                                  visibleChoices.map((preset) => {
                                    const active =
                                      draft.primaryModel.model === preset;
                                    return (
                                      <button
                                        key={preset}
                                        type="button"
                                        onClick={() =>
                                          commitDraft((prev) => ({
                                            ...prev,
                                            primaryModel: {
                                              ...prev.primaryModel,
                                              model: preset,
                                            },
                                          }))
                                        }
                                        className={`rounded-md border px-1.5 py-0.5 font-mono text-[9.5px] transition ${
                                          active
                                            ? "border-sky-400/45 bg-sky-500/20 text-sky-100"
                                            : "border-white/10 bg-white/[0.03] text-slate-400 hover:bg-white/[0.08] hover:text-slate-200"
                                        }`}
                                      >
                                        {preset}
                                      </button>
                                    );
                                  })
                                ) : (
                                  <span className="text-[9.5px] text-slate-500">
                                    No matching models — you can still enter any
                                    Model ID above.
                                  </span>
                                )}
                              </div>
                            </div>
                          );
                        })()}

                        <div>
                          <label className={labelClass}>
                            Custom Base URL (optional)
                          </label>
                          <input
                            className={inputClass}
                            placeholder="http://127.0.0.1:11434 or https://api.openai.com/v1"
                            value={draft.primaryModel.baseUrl || ""}
                            onChange={(e) =>
                              commitDraft(
                                (prev) => ({
                                  ...prev,
                                  primaryModel: {
                                    ...prev.primaryModel,
                                    baseUrl: e.target.value || null,
                                  },
                                }),
                                "debounced"
                              )
                            }
                            onBlur={() => {
                              flushPendingSave();
                              void fetchLiveProviderModels(
                                draft.primaryModel.provider,
                                draft.primaryModel.baseUrl,
                                false
                              );
                            }}
                          />
                        </div>
                      </>
                    )}
                  </div>
                </SettingRow>
              </SettingCard>

              <SettingCard
                title="API Keys (OS Keychain / Env Fallback)"
                description="Stored encrypted in your OS Keychain. Never written to settings.json."
                icon={<KeyRound className="h-3.5 w-3.5 text-sky-400" />}
              >
                <div
                  data-setting-id="models-keys"
                  className={`space-y-1.5 py-2.5 transition-all duration-300 ${
                    highlightedSettingId === "models-keys"
                      ? "-mx-2 rounded-lg bg-sky-500/12 px-2 ring-1 ring-sky-400/55"
                      : ""
                  }`}
                >
                  {API_KEY_PROVIDERS.map((prov) => {
                    const configured = Boolean(secretPresentMap[prov.id]);
                    const isEditing = editingKeyProvider === prov.id;
                    return (
                      <div
                        key={prov.id}
                        className="rounded-lg border border-white/[0.07] bg-slate-950/60 px-2.5 py-2"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="text-[11px] font-medium text-slate-100">
                              {prov.name}
                            </span>
                            <span
                              className={`rounded-full border px-1.5 py-0.2 text-[9px] ${
                                configured
                                  ? "border-emerald-400/35 bg-emerald-500/15 text-emerald-200"
                                  : "border-white/10 bg-white/[0.04] text-slate-500"
                              }`}
                            >
                              {configured ? "Configured" : "Not set"}
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => {
                              if (isEditing) {
                                setEditingKeyProvider(null);
                                setKeyInput("");
                              } else {
                                setEditingKeyProvider(prov.id);
                                setKeyInput("");
                              }
                            }}
                            className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-0.5 text-[10px] font-medium text-slate-200 transition hover:bg-white/10"
                          >
                            {isEditing
                              ? "Cancel"
                              : configured
                                ? "Update"
                                : "Set Key"}
                          </button>
                        </div>

                        {isEditing && (
                          <div className="mt-2 flex items-center gap-1.5">
                            <input
                              type="password"
                              autoFocus
                              aria-label={`${prov.name} API key`}
                              className={inputClass}
                              placeholder={prov.placeholder}
                              value={keyInput}
                              onChange={(e) => setKeyInput(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === "Enter") {
                                  e.preventDefault();
                                  void handleSaveKeyForProvider(prov.id);
                                }
                              }}
                            />
                            <button
                              type="button"
                              disabled={savingKey || !keyInput.trim()}
                              onClick={() =>
                                void handleSaveKeyForProvider(prov.id)
                              }
                              className="shrink-0 rounded-lg border border-sky-400/40 bg-sky-500/20 px-2.5 py-1.5 text-[10.5px] font-medium text-sky-100 hover:bg-sky-500/30 disabled:opacity-45"
                            >
                              {savingKey ? "Saving…" : "Store"}
                            </button>
                          </div>
                        )}
                      </div>
                    );
                  })}

                  {keySavedToast && (
                    <p
                      className={`pt-0.5 text-[10px] break-words ${
                        keySavedToast.isError
                          ? "text-rose-300"
                          : "text-emerald-300"
                      }`}
                    >
                      {keySavedToast.text}
                    </p>
                  )}
                </div>
              </SettingCard>

              <SettingCard
                title="Proactive Screen Watcher Model"
                description="Optional lightweight model for proactive screen trigger classification."
                right={
                  <ToggleSwitch
                    ariaLabel="Enable Proactive Screen Watcher"
                    checked={draft.useWatcherModel}
                    onChange={(useWatcherModel) =>
                      commitDraft((prev) => ({ ...prev, useWatcherModel }))
                    }
                  />
                }
              >
                {draft.useWatcherModel && (
                  <SettingRow
                    settingId="models-watcher"
                    highlighted={highlightedSettingId === "models-watcher"}
                    title="Watcher Configuration"
                    vertical
                  >
                    <div className="space-y-2">
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <label className={labelClass}>Watcher Provider</label>
                          <select
                            className={inputClass}
                            value={draft.watcherModel.provider}
                            onChange={(e) => {
                              const provider = e.target.value as ProviderKind;
                              const defaultModel =
                                provider === "anthropic"
                                  ? "claude-3-5-haiku-latest"
                                  : provider === "gemini"
                                    ? "gemini-2.5-flash"
                                    : provider === "ollama"
                                      ? "qwen3.5:4b"
                                      : "gpt-4o-mini";
                              const defaultBase =
                                provider === "ollama"
                                  ? "http://127.0.0.1:11434"
                                  : null;
                              commitDraft((prev) => ({
                                ...prev,
                                watcherModel: {
                                  ...prev.watcherModel,
                                  provider,
                                  model: defaultModel,
                                  baseUrl: defaultBase,
                                },
                              }));
                            }}
                          >
                            <option value="ollama">Ollama (Local)</option>
                            <option value="gemini">Google Gemini</option>
                            <option value="openAi">OpenAI</option>
                            <option value="anthropic">Anthropic</option>
                            <option value="openAiCompatible">
                              OpenAI-Compatible
                            </option>
                          </select>
                        </div>
                        <div>
                          <label className={labelClass}>Watcher Model</label>
                          <input
                            className={inputClass}
                            value={draft.watcherModel.model}
                            onChange={(e) =>
                              commitDraft(
                                (prev) => ({
                                  ...prev,
                                  watcherModel: {
                                    ...prev.watcherModel,
                                    model: e.target.value,
                                  },
                                }),
                                "debounced"
                              )
                            }
                            onBlur={flushPendingSave}
                          />
                        </div>
                      </div>
                      <div>
                        <label className={labelClass}>Watcher Base URL</label>
                        <input
                          className={inputClass}
                          placeholder="http://127.0.0.1:11434"
                          value={draft.watcherModel.baseUrl || ""}
                          onChange={(e) =>
                            commitDraft(
                              (prev) => ({
                                ...prev,
                                watcherModel: {
                                  ...prev.watcherModel,
                                  baseUrl: e.target.value || null,
                                },
                              }),
                              "debounced"
                            )
                          }
                          onBlur={flushPendingSave}
                        />
                      </div>
                    </div>
                  </SettingRow>
                )}
              </SettingCard>
            </>
          )}

          {/* ===================== SHORTCUTS ===================== */}
          {tab === "shortcuts" && (
            <SettingCard
              title="Global Keyboard Shortcuts"
              description="Click any keycap to record a new shortcut (Esc to cancel). Changes apply immediately."
              icon={<Keyboard className="h-3.5 w-3.5 text-sky-300" />}
            >
              <div
                data-setting-id="shortcuts-global"
                className={`divide-y divide-white/[0.05] transition-all duration-300 ${
                  highlightedSettingId === "shortcuts-global"
                    ? "-mx-2 rounded-lg bg-sky-500/12 px-2 ring-1 ring-sky-400/55"
                    : ""
                }`}
              >
                {SHORTCUT_DEFINITIONS.map((def) => (
                  <SettingRow
                    key={def.key}
                    title={def.label}
                    description={def.description}
                  >
                    <ShortcutRecorder
                      label={def.label}
                      value={draft.hotkeys[def.key] ?? def.defaultValue}
                      defaultValue={def.defaultValue}
                      isMac={isMac}
                      conflictWith={shortcutConflicts[def.key]}
                      onChange={(nextCombo) =>
                        commitDraft((prev) => ({
                          ...prev,
                          hotkeys: {
                            ...prev.hotkeys,
                            [def.key]: nextCombo,
                          },
                        }))
                      }
                    />
                  </SettingRow>
                ))}
              </div>
            </SettingCard>
          )}

          {/* ===================== PRIVACY & RULES ===================== */}
          {tab === "data" && (
            <Suspense fallback={null}>
              <LazyMyDataTab
                draft={draft}
                commitDraft={commitDraft}
                highlightedSettingId={highlightedSettingId}
              />
            </Suspense>
          )}

          {tab === "privacy" && (
            <>
              <SettingCard
                title="Stealth Mode & Privacy Guard"
                description="Control screen-share invisibility and apps that are never captured or indexed."
                icon={<Shield className="h-3.5 w-3.5 text-emerald-400" />}
                right={
                  <button
                    type="button"
                    onClick={handleVerifyStealth}
                    disabled={verifyingStealth}
                    className="inline-flex items-center gap-1 rounded-md border border-purple-400/30 bg-purple-500/15 px-2 py-0.5 text-[10px] font-medium text-purple-200 transition hover:bg-purple-500/25 disabled:opacity-50"
                  >
                    <RefreshCw
                      className={`h-2.5 w-2.5 ${verifyingStealth ? "animate-spin" : ""}`}
                    />
                    {verifyingStealth ? "Verifying…" : "Verify Stealth"}
                  </button>
                }
              >
                <SettingRow
                  settingId="privacy-stealth"
                  highlighted={highlightedSettingId === "privacy-stealth"}
                  title="Stealth Mode (Hide from Screen Share)"
                  description={
                    <span>
                      Hides HUD, popups, Dock &amp; menu bar icon. Toggle anytime
                      with{" "}
                      <kbd className="rounded bg-white/10 px-1 py-0.2 font-mono text-[9.5px] text-purple-200">
                        {formatHotkey(
                          draft.hotkeys.toggleStealth,
                          "CommandOrControl+Alt+Shift+G",
                          isMac
                        )}
                      </kbd>
                      .
                    </span>
                  }
                >
                  <ToggleSwitch
                    tone="purple"
                    ariaLabel="Stealth Mode"
                    checked={draft.excludeFromCapture}
                    onChange={(excludeFromCapture) =>
                      commitDraft((prev) => ({ ...prev, excludeFromCapture }))
                    }
                  />
                </SettingRow>

                {stealthCheck && (
                  <div className="py-2">
                    <div
                      className={`rounded-lg border px-2.5 py-2 text-[10px] leading-relaxed ${
                        stealthCheck.verified
                          ? "border-emerald-400/25 bg-emerald-500/10 text-emerald-200"
                          : stealthCheck.enabled
                            ? "border-amber-400/30 bg-amber-500/10 text-amber-200"
                            : "border-white/10 bg-white/[0.03] text-slate-300"
                      }`}
                    >
                      <div className="font-medium">{stealthCheck.summary}</div>
                      {stealthCheck.enabled && (
                        <div className="mt-1 flex flex-wrap gap-2 text-[9.5px] opacity-90">
                          <span>
                            WindowServer:{" "}
                            {stealthCheck.windowServerHidden
                              ? "✓ hidden"
                              : "✗ visible"}
                          </span>
                          <span>
                            ScreenCaptureKit:{" "}
                            {!stealthCheck.screenCaptureKitChecked
                              ? "— unchecked"
                              : stealthCheck.screenCaptureKitHidden
                                ? "✓ hidden"
                                : "✗ visible"}
                          </span>
                          <span>
                            Dock/Menu:{" "}
                            {stealthCheck.dockAndMenuHidden
                              ? "✓ hidden"
                              : "✗ visible"}
                          </span>
                          <span>
                            Tray:{" "}
                            {stealthCheck.trayHidden ? "✓ hidden" : "✗ visible"}
                          </span>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                <SettingRow
                  settingId="privacy-blocked-apps"
                  highlighted={highlightedSettingId === "privacy-blocked-apps"}
                  htmlFor="privacy-blocked-apps-input"
                  title="Blocked Apps"
                  description="Screen capture, text reading, and diagnostics pause automatically whenever these apps are focused."
                  vertical
                >
                  <ChipInput
                    id="privacy-blocked-apps-input"
                    ariaLabel="Blocked Apps"
                    tone="rose"
                    values={draft.privacy.blockedApps}
                    onChange={(blockedApps) =>
                      commitDraft((prev) => ({
                        ...prev,
                        privacy: { ...prev.privacy, blockedApps },
                      }))
                    }
                    placeholder="Add sensitive app (e.g. 1Password, Keychain Access)…"
                    suggestions={blockedAppSuggestions}
                    suggestionsLabel="Presets & recent"
                    emptyHint="No blocked apps configured."
                  />
                </SettingRow>

                <SettingRow
                  title="Pause on Incognito / Private windows"
                  description="Automatically redact browser windows in Private or Incognito mode."
                >
                  <ToggleSwitch
                    tone="emerald"
                    ariaLabel="Pause on Incognito or Private windows"
                    checked={draft.privacy.pauseOnIncognito}
                    onChange={(pauseOnIncognito) =>
                      commitDraft((prev) => ({
                        ...prev,
                        privacy: { ...prev.privacy, pauseOnIncognito },
                      }))
                    }
                  />
                </SettingRow>

                <SettingRow
                  title={
                    isMac
                      ? "On-device Screen Text Reading (Apple Vision)"
                      : "On-device Screen Text Reading (Tesseract)"
                  }
                  description="Extracts searchable screen text locally without sending images to the cloud."
                >
                  <ToggleSwitch
                    ariaLabel="On-device Screen Text Reading"
                    checked={draft.enableOcr}
                    onChange={(enableOcr) =>
                      commitDraft((prev) => ({ ...prev, enableOcr }))
                    }
                  />
                </SettingRow>

                <SettingRow
                  title="Show window switches in Activity Log"
                  description="Switches are still saved to local history even when hidden from the HUD list."
                >
                  <ToggleSwitch
                    ariaLabel="Show window switches in Activity Log"
                    checked={Boolean(draft.showContextSwitchesInActivityLog)}
                    onChange={(showContextSwitchesInActivityLog) =>
                      commitDraft((prev) => ({
                        ...prev,
                        showContextSwitchesInActivityLog,
                      }))
                    }
                  />
                </SettingRow>
              </SettingCard>

              <SettingCard
                title="Legal, Privacy Policy & Open-Source Licenses"
                description="Recording consent responsibility, local-only data guarantees, and third-party model & library attributions."
                icon={<Shield className="h-3.5 w-3.5 text-sky-400" />}
              >
                <SettingRow
                  settingId="privacy-recording-consent"
                  highlighted={highlightedSettingId === "privacy-recording-consent"}
                  title="Call Recording Consent Responsibility"
                  description={
                    draft.dashcam?.recordingConsentAcknowledged
                      ? `Acknowledged${draft.dashcam.recordingConsentAcknowledgedAt ? ` on ${new Date(draft.dashcam.recordingConsentAcknowledgedAt).toLocaleDateString()}` : ""}. Remember to inform call participants where required by law.`
                      : "Not yet acknowledged. Required once before Record Mode or Auto System Audio can run."
                  }
                >
                  {draft.dashcam?.recordingConsentAcknowledged ? (
                    <button
                      type="button"
                      data-testid="revoke-recording-consent-btn"
                      onClick={() =>
                        commitDraft((prev) => ({
                          ...prev,
                          dashcam: {
                            ...DEFAULT_DASHCAM_SETTINGS,
                            ...(prev.dashcam ?? {}),
                            autoSystemAudio: false,
                            recordingConsentAcknowledged: false,
                            recordingConsentAcknowledgedAt: null,
                          },
                        }))
                      }
                      className="rounded-md border border-amber-400/35 bg-amber-500/15 px-2 py-1 text-[10px] font-medium text-amber-200 transition hover:bg-amber-500/25"
                    >
                      Revoke
                    </button>
                  ) : (
                    <button
                      type="button"
                      data-testid="review-recording-consent-btn"
                      onClick={() => setConsentModalMode("acknowledgeOnly")}
                      className="rounded-md border border-emerald-400/35 bg-emerald-500/15 px-2 py-1 text-[10px] font-medium text-emerald-200 transition hover:bg-emerald-500/25"
                    >
                      Review &amp; Acknowledge
                    </button>
                  )}
                </SettingRow>

                <SettingRow
                  settingId="privacy-legal-docs"
                  highlighted={highlightedSettingId === "privacy-legal-docs"}
                  title="Policies & Open-Source Attributions"
                  description={`${BRAND.name} is MIT-licensed with zero user-data telemetry. Review the Privacy Policy, Terms of Use, MIT License, and full third-party model & library attributions.`}
                  vertical
                >
                  <div
                    data-testid="legal-docs-links"
                    className="flex flex-wrap items-center gap-1.5"
                  >
                    <button
                      type="button"
                      onClick={() => openLegalUrl(LEGAL_DOC_URLS.privacy)}
                      className="inline-flex items-center gap-1 rounded-md border border-white/12 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-200 transition hover:bg-white/10"
                    >
                      <span>Privacy Policy</span>
                      <ExternalLink className="h-2.5 w-2.5 text-slate-400" />
                    </button>
                    <button
                      type="button"
                      onClick={() => openLegalUrl(LEGAL_DOC_URLS.terms)}
                      className="inline-flex items-center gap-1 rounded-md border border-white/12 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-200 transition hover:bg-white/10"
                    >
                      <span>Terms of Use</span>
                      <ExternalLink className="h-2.5 w-2.5 text-slate-400" />
                    </button>
                    <button
                      type="button"
                      onClick={() => openLegalUrl(LEGAL_DOC_URLS.notices)}
                      className="inline-flex items-center gap-1 rounded-md border border-white/12 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-200 transition hover:bg-white/10"
                    >
                      <span>Third-Party Notices</span>
                      <ExternalLink className="h-2.5 w-2.5 text-slate-400" />
                    </button>
                    <button
                      type="button"
                      onClick={() => openLegalUrl(LEGAL_DOC_URLS.license)}
                      className="inline-flex items-center gap-1 rounded-md border border-white/12 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-200 transition hover:bg-white/10"
                    >
                      <span>MIT License</span>
                      <ExternalLink className="h-2.5 w-2.5 text-slate-400" />
                    </button>
                  </div>
                </SettingRow>
              </SettingCard>

              <SettingCard
                title="Proactive Screen Trigger Rules"
                description="Run automated prompts whenever an active URL or on-screen text matches a pattern."
                right={
                  <button
                    type="button"
                    onClick={addTriggerRule}
                    className="inline-flex items-center gap-1 rounded-md border border-sky-400/35 bg-sky-500/15 px-2 py-0.5 text-[10px] font-medium text-sky-200 hover:bg-sky-500/25"
                  >
                    <Plus className="h-3 w-3" />
                    Add Rule
                  </button>
                }
              >
                <div
                  data-setting-id="privacy-triggers"
                  className={`space-y-2 py-2.5 transition-all duration-300 ${
                    highlightedSettingId === "privacy-triggers"
                      ? "-mx-2 rounded-lg bg-sky-500/12 px-2 ring-1 ring-sky-400/55"
                      : ""
                  }`}
                >
                  {draft.triggerRules.length === 0 ? (
                    <div className="text-[10.5px] text-slate-500">
                      No screen trigger rules configured.
                    </div>
                  ) : (
                    draft.triggerRules.map((rule) => (
                      <div
                        key={rule.id}
                        className="space-y-1.5 rounded-lg border border-white/[0.08] bg-slate-950/60 p-2.5"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex min-w-0 flex-1 items-center gap-2">
                            <ToggleSwitch
                              tone="emerald"
                              ariaLabel={`Toggle rule ${rule.name}`}
                              checked={rule.enabled}
                              onChange={(enabled) =>
                                commitDraft((prev) => ({
                                  ...prev,
                                  triggerRules: prev.triggerRules.map((r) =>
                                    r.id === rule.id ? { ...r, enabled } : r
                                  ),
                                }))
                              }
                            />
                            <input
                              className="min-w-0 flex-1 select-text bg-transparent text-[11px] font-medium text-slate-100 focus:outline-none"
                              value={rule.name}
                              onChange={(e) => {
                                const val = e.target.value;
                                commitDraft(
                                  (prev) => ({
                                    ...prev,
                                    triggerRules: prev.triggerRules.map((r) =>
                                      r.id === rule.id ? { ...r, name: val } : r
                                    ),
                                  }),
                                  "debounced"
                                );
                              }}
                              onBlur={flushPendingSave}
                            />
                          </div>
                          <button
                            type="button"
                            aria-label={`Delete rule ${rule.name}`}
                            onClick={() =>
                              commitDraft((prev) => ({
                                ...prev,
                                triggerRules: prev.triggerRules.filter(
                                  (r) => r.id !== rule.id
                                ),
                              }))
                            }
                            className="rounded p-1 text-slate-500 transition hover:bg-rose-500/15 hover:text-rose-300"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                        <div className="grid grid-cols-2 gap-1.5">
                          <input
                            className={inputClass}
                            placeholder="URL pattern (regex)"
                            value={rule.urlPattern || ""}
                            onChange={(e) => {
                              const val = e.target.value || null;
                              commitDraft(
                                (prev) => ({
                                  ...prev,
                                  triggerRules: prev.triggerRules.map((r) =>
                                    r.id === rule.id
                                      ? { ...r, urlPattern: val }
                                      : r
                                  ),
                                }),
                                "debounced"
                              );
                            }}
                            onBlur={flushPendingSave}
                          />
                          <input
                            className={inputClass}
                            placeholder="Text regex"
                            value={rule.textRegex || ""}
                            onChange={(e) => {
                              const val = e.target.value || null;
                              commitDraft(
                                (prev) => ({
                                  ...prev,
                                  triggerRules: prev.triggerRules.map((r) =>
                                    r.id === rule.id
                                      ? { ...r, textRegex: val }
                                      : r
                                  ),
                                }),
                                "debounced"
                              );
                            }}
                            onBlur={flushPendingSave}
                          />
                        </div>
                        <input
                          className={inputClass}
                          placeholder="Prompt sent when triggered"
                          value={rule.actionPrompt}
                          onChange={(e) => {
                            const val = e.target.value;
                            commitDraft(
                              (prev) => ({
                                ...prev,
                                triggerRules: prev.triggerRules.map((r) =>
                                  r.id === rule.id
                                    ? { ...r, actionPrompt: val }
                                    : r
                                ),
                              }),
                              "debounced"
                            );
                          }}
                          onBlur={flushPendingSave}
                        />
                      </div>
                    ))
                  )}
                </div>
              </SettingCard>

              {permissions && permissions.platform === "macos" && (
                <SettingCard title="macOS Permissions">
                  <div
                    data-setting-id="privacy-permissions"
                    className={`space-y-1.5 py-2.5 text-[10.5px] transition-all duration-300 ${
                      highlightedSettingId === "privacy-permissions"
                        ? "-mx-2 rounded-lg bg-sky-500/12 px-2 ring-1 ring-sky-400/55"
                        : ""
                    }`}
                  >
                    {[
                      {
                        key: "screenRecording",
                        label: "Screen Recording (Required for screen view)",
                        granted: permissions.screenRecording,
                      },
                      {
                        key: "microphone",
                        label: "Microphone (Required for voice)",
                        granted: permissions.microphone,
                      },
                      {
                        key: "accessibility",
                        label: "Accessibility (Deeper window text & typing)",
                        granted: permissions.accessibility,
                      },
                    ].map((item) => (
                      <div
                        key={item.key}
                        className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.07] bg-slate-950/60 px-2.5 py-1.5"
                      >
                        <span className="text-slate-300">{item.label}</span>
                        {item.granted ? (
                          <span className="rounded-full border border-emerald-400/35 bg-emerald-500/15 px-2 py-0.5 text-[9.5px] text-emerald-200">
                            Granted
                          </span>
                        ) : (
                          <button
                            type="button"
                            onClick={() => onRequestPermission(item.key)}
                            className="rounded-md border border-amber-400/35 bg-amber-500/15 px-2 py-0.5 text-[10px] font-medium text-amber-100 hover:bg-amber-500/25"
                          >
                            Open Settings
                          </button>
                        )}
                      </div>
                    ))}
                    {draft.stt.provider === "appleSpeech" && (
                      <div className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.07] bg-slate-950/60 px-2.5 py-1.5">
                        <span className="text-slate-300">
                          Speech Recognition (Apple Speech)
                        </span>
                        <button
                          type="button"
                          onClick={() => onRequestPermission("speechRecognition")}
                          className="rounded-md border border-white/15 bg-white/5 px-2 py-0.5 text-[10px] font-medium text-slate-200 hover:bg-white/10"
                        >
                          Open Settings
                        </button>
                      </div>
                    )}
                  </div>
                </SettingCard>
              )}

              {permissions && permissions.platform === "linux" && (
                <SettingCard title="Linux Voice & Input Diagnostics">
                  <div
                    data-setting-id="privacy-permissions"
                    className={`space-y-1.5 py-2.5 text-[10.5px] transition-all duration-300 ${
                      highlightedSettingId === "privacy-permissions"
                        ? "-mx-2 rounded-lg bg-sky-500/12 px-2 ring-1 ring-sky-400/55"
                        : ""
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.07] bg-slate-950/60 px-2.5 py-1.5">
                      <span className="text-slate-300">
                        Live Keystroke Injection (wtype / ydotool / xdotool)
                      </span>
                      {permissions.accessibility ? (
                        <span className="rounded-full border border-emerald-400/35 bg-emerald-500/15 px-2 py-0.5 text-[9.5px] text-emerald-200">
                          Ready
                        </span>
                      ) : (
                        <span className="rounded-full border border-amber-400/35 bg-amber-500/15 px-2 py-0.5 text-[9.5px] text-amber-200">
                          Missing Tool
                        </span>
                      )}
                    </div>
                    {permissions.details && (
                      <div className="rounded-lg border border-white/[0.06] bg-slate-950/45 px-2.5 py-1.5 font-mono text-[10px] text-slate-300">
                        {permissions.details}
                      </div>
                    )}
                    <div className="flex justify-end">
                      <button
                        type="button"
                        onClick={() => onRequestPermission("accessibility")}
                        className="rounded-md border border-white/15 bg-white/5 px-2 py-0.5 text-[10px] font-medium text-slate-200 hover:bg-white/10"
                      >
                        Re-check Tools
                      </button>
                    </div>
                  </div>
                </SettingCard>
              )}
            </>
          )}

          {/* ===================== TOOLS & EXTENSIONS ===================== */}
          {tab === "tools" && (
            <>
              <SettingCard
                title="App Adapters"
                description="Per-app integration policies for Coding Agents, Terminals, Slack, Meetings, Browsers, and any third-party app. Drop a zero-code adapter.json or CLI hook into your adapters folder to customize or add apps."
                icon={<Cpu className="h-3.5 w-3.5 text-sky-300" />}
                right={
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      disabled={adaptersBusy}
                      onClick={() => {
                        if (typeof api.createStarterAdapter !== "function") return;
                        setAdaptersBusy(true);
                        setAdaptersFeedback(null);
                        void api
                          .createStarterAdapter()
                          .then((list) => {
                            setInstalledAdapters(list);
                            setAdaptersFeedback(
                              "Created starter Linear adapter (starter-linear/adapter.json) in your adapters folder."
                            );
                          })
                          .catch((err) => setAdaptersFeedback(String(err)))
                          .finally(() => setAdaptersBusy(false));
                      }}
                      className="inline-flex items-center gap-1 rounded-md border border-sky-400/35 bg-sky-500/15 px-2 py-1 text-[10px] font-medium text-sky-100 transition hover:bg-sky-500/25 disabled:opacity-50"
                    >
                      <Plus className="h-2.5 w-2.5" />
                      <span>Starter Adapter</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        void api.openAdaptersFolder?.().catch(() => {});
                      }}
                      className="inline-flex items-center gap-1 rounded-md border border-white/12 bg-white/[0.04] px-2 py-1 text-[10px] font-medium text-slate-200 transition hover:bg-white/[0.09]"
                    >
                      <FolderOpen className="h-2.5 w-2.5" />
                      <span>Folder</span>
                    </button>
                    <button
                      type="button"
                      disabled={adaptersBusy}
                      onClick={() => {
                        if (typeof api.reloadInstalledAdapters !== "function") return;
                        setAdaptersBusy(true);
                        void api
                          .reloadInstalledAdapters()
                          .then((list) => {
                            setInstalledAdapters(list);
                            setAdaptersFeedback(
                              `Reloaded ${list.length} adapter(s).`
                            );
                          })
                          .catch((err) => setAdaptersFeedback(String(err)))
                          .finally(() => setAdaptersBusy(false));
                      }}
                      aria-label="Reload installed adapters"
                      className="inline-flex items-center gap-1 rounded-md border border-white/12 bg-white/[0.04] px-2 py-1 text-[10px] font-medium text-slate-200 transition hover:bg-white/[0.09] disabled:opacity-50"
                    >
                      <RefreshCw
                        className={`h-2.5 w-2.5 ${adaptersBusy ? "animate-spin" : ""}`}
                      />
                    </button>
                  </div>
                }
              >
                <div
                  data-setting-id="adapters-installed"
                  className={`py-2.5 ${
                    highlightedSettingId === "adapters-installed"
                      ? "rounded-lg ring-1 ring-sky-400/60"
                      : ""
                  }`}
                >
                  {activeAdapter && (
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-sky-400/20 bg-sky-500/8 px-2.5 py-1.5 text-[10.5px]">
                      <div className="flex items-center gap-1.5 text-slate-200">
                        <span className="h-1.5 w-1.5 rounded-full bg-sky-400" />
                        <span className="text-slate-400">Active window matched:</span>
                        <span className="font-semibold text-white">
                          {activeAdapter.adapterName}
                        </span>
                        {activeAdapter.matchedContextLabel && (
                          <span className="rounded bg-white/[0.06] px-1.5 py-[1px] font-mono text-[9.5px] text-sky-200">
                            {activeAdapter.matchedContextLabel}
                          </span>
                        )}
                      </div>
                      <span className="font-mono text-[9.5px] text-slate-400">
                        {activeAdapter.voice.speechMode === "commandTranslate"
                          ? "shell · command translate"
                          : activeAdapter.voice.speechMode === "disabled"
                            ? "voice off"
                            : "natural language"}
                        {" · "}
                        {(activeAdapter.submit.submitMode ??
                          (activeAdapter.submit.autoSubmitAllowed
                            ? "autoSubmit"
                            : "disabled")) === "autoSubmit"
                          ? "auto-submit"
                          : activeAdapter.submit.submitMode === "keywordOnly"
                            ? "keyword submit"
                            : "manual submit"}
                        {activeAdapter.submit.submitKey === "cmdEnter"
                          ? " (⌘↩)"
                          : ""}
                      </span>
                    </div>
                  )}

                  {adaptersFeedback && (
                    <div className="mb-2 rounded-lg border border-sky-400/25 bg-sky-500/10 px-2.5 py-1.5 text-[10.5px] text-sky-100">
                      {adaptersFeedback}
                    </div>
                  )}

                  {installedAdapters.length === 0 ? (
                    <div className="rounded-lg border border-dashed border-white/10 bg-white/[0.02] px-3 py-3 text-center">
                      <p className="text-[11px] font-medium text-slate-200">
                        No adapters loaded yet
                      </p>
                      <p className="mt-1 text-[10px] text-slate-400">
                        Click <span className="text-sky-200">Starter Adapter</span> to
                        generate an editable{" "}
                        <code className="text-slate-300">adapter.json</code> example.
                      </p>
                    </div>
                  ) : (
                    <div className="space-y-1.5">
                      {installedAdapters.map((adapter) => {
                        const runtimeLabel =
                          adapter.manifest.runtime.type === "declarative"
                            ? "adapter.json"
                            : adapter.manifest.runtime.type === "process"
                              ? "CLI hook"
                              : adapter.manifest.runtime.type === "external"
                                ? "External bus"
                                : "Built-in";
                        const categoryLabel =
                          adapter.manifest.category === "codingAgent"
                            ? "Coding Agent"
                            : adapter.manifest.category === "terminal"
                              ? "Terminal"
                              : adapter.manifest.category === "messaging"
                                ? "Messaging"
                                : adapter.manifest.category === "browser"
                                  ? "Browser"
                                  : adapter.manifest.category === "meeting"
                                    ? "Meeting"
                                    : adapter.manifest.category === "media"
                                      ? "Media"
                                      : "General";
                        const isFallback = adapter.manifest.id === "generic";
                        return (
                          <div
                            key={adapter.manifest.id}
                            className="rounded-lg border border-white/10 bg-slate-950/60 p-2.5"
                          >
                            <div className="flex items-start justify-between gap-2">
                              <div className="min-w-0 flex-1">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <span className="text-[11.5px] font-semibold text-white">
                                    {adapter.manifest.name}
                                  </span>
                                  <span className="rounded border border-white/10 bg-white/[0.05] px-1.5 py-[1px] text-[9px] font-medium text-slate-300">
                                    {categoryLabel}
                                  </span>
                                  <span className="rounded border border-sky-400/25 bg-sky-500/10 px-1.5 py-[1px] text-[9px] font-medium text-sky-200">
                                    {runtimeLabel}
                                  </span>
                                  {adapter.source === "disk" && (
                                    <span className="rounded border border-fuchsia-400/25 bg-fuchsia-500/10 px-1.5 py-[1px] text-[9px] font-medium text-fuchsia-200">
                                      Custom
                                    </span>
                                  )}
                                  {adapter.manifest.voice.speechMode === "commandTranslate" && (
                                    <span className="rounded border border-amber-400/25 bg-amber-500/10 px-1.5 py-[1px] text-[9px] font-medium text-amber-200">
                                      Command translate
                                    </span>
                                  )}
                                  {adapter.manifest.voice.speechMode === "disabled" && (
                                    <span className="rounded border border-white/10 bg-white/[0.04] px-1.5 py-[1px] text-[9px] font-medium text-slate-400">
                                      Voice off
                                    </span>
                                  )}
                                  {(adapter.manifest.submit.submitMode ??
                                    (adapter.manifest.submit.autoSubmitAllowed
                                      ? "autoSubmit"
                                      : "disabled")) === "autoSubmit" && (
                                    <span className="rounded border border-emerald-400/25 bg-emerald-500/10 px-1.5 py-[1px] text-[9px] font-medium text-emerald-200">
                                      Auto-submit
                                    </span>
                                  )}
                                  {adapter.manifest.submit.submitMode === "keywordOnly" && (
                                    <span className="rounded border border-indigo-400/25 bg-indigo-500/10 px-1.5 py-[1px] text-[9px] font-medium text-indigo-200">
                                      Keyword submit
                                      {adapter.manifest.submit.submitKey === "cmdEnter"
                                        ? " · ⌘↩"
                                        : ""}
                                    </span>
                                  )}
                                </div>
                                {adapter.manifest.description && (
                                  <p className="mt-0.5 text-[10.5px] text-slate-400">
                                    {adapter.manifest.description}
                                  </p>
                                )}
                                {adapter.lastError && (
                                  <p className="mt-1 rounded border border-rose-400/25 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">
                                    {adapter.lastError}
                                  </p>
                                )}
                              </div>

                              <ToggleSwitch
                                tone="emerald"
                                ariaLabel={`Enable ${adapter.manifest.name} adapter`}
                                checked={adapter.enabled}
                                disabled={
                                  adaptersBusy ||
                                  isFallback ||
                                  adapter.manifest.runtime.type === "external"
                                }
                                onChange={(next) => {
                                  if (typeof api.setAdapterEnabled !== "function") return;
                                  setAdaptersBusy(true);
                                  void api
                                    .setAdapterEnabled(adapter.manifest.id, next)
                                    .then((list) => setInstalledAdapters(list))
                                    .catch((err) => setAdaptersFeedback(String(err)))
                                    .finally(() => setAdaptersBusy(false));
                                }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </SettingCard>

              <SettingCard
                title="Installed Tools & Extensions"
                description="Drop zero-code tool.json prompt tools or local process plugins into your tools folder. Third-party tools stay disabled until you approve their capabilities."
                icon={<Puzzle className="h-3.5 w-3.5 text-fuchsia-300" />}
                right={
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      disabled={toolsBusy}
                      onClick={() => {
                        if (typeof api.createStarterTool !== "function") return;
                        setToolsBusy(true);
                        setToolsFeedback(null);
                        void api
                          .createStarterTool()
                          .then((list) => {
                            setInstalledTools(list);
                            setToolsFeedback(
                              "Created & enabled starter Action Items tool (available when clicking any transcript excerpt)."
                            );
                          })
                          .catch((err) => {
                            setToolsFeedback(String(err));
                          })
                          .finally(() => setToolsBusy(false));
                      }}
                      className="inline-flex items-center gap-1 rounded-md border border-fuchsia-400/35 bg-fuchsia-500/15 px-2 py-1 text-[10px] font-medium text-fuchsia-100 transition hover:bg-fuchsia-500/25 disabled:opacity-50"
                    >
                      <Plus className="h-2.5 w-2.5" />
                      <span>Starter Tool</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        void api.openToolsFolder?.().catch(() => {});
                      }}
                      className="inline-flex items-center gap-1 rounded-md border border-white/12 bg-white/[0.04] px-2 py-1 text-[10px] font-medium text-slate-200 transition hover:bg-white/[0.09]"
                    >
                      <FolderOpen className="h-2.5 w-2.5" />
                      <span>Folder</span>
                    </button>
                    <button
                      type="button"
                      disabled={toolsBusy}
                      onClick={() => {
                        if (typeof api.reloadInstalledTools !== "function") return;
                        setToolsBusy(true);
                        void api
                          .reloadInstalledTools()
                          .then((list) => {
                            setInstalledTools(list);
                            setToolsFeedback(`Reloaded ${list.length} tool(s) from disk.`);
                          })
                          .catch((err) => setToolsFeedback(String(err)))
                          .finally(() => setToolsBusy(false));
                      }}
                      aria-label="Reload installed tools"
                      className="inline-flex items-center gap-1 rounded-md border border-white/12 bg-white/[0.04] px-2 py-1 text-[10px] font-medium text-slate-200 transition hover:bg-white/[0.09] disabled:opacity-50"
                    >
                      <RefreshCw
                        className={`h-2.5 w-2.5 ${toolsBusy ? "animate-spin" : ""}`}
                      />
                    </button>
                  </div>
                }
              >
                <div
                  data-setting-id="tools-installed"
                  className={`py-2.5 ${
                    highlightedSettingId === "tools-installed"
                      ? "rounded-lg ring-1 ring-sky-400/60"
                      : ""
                  }`}
                >
                  {toolsFeedback && (
                    <div className="mb-2 rounded-lg border border-fuchsia-400/25 bg-fuchsia-500/10 px-2.5 py-1.5 text-[10.5px] text-fuchsia-100">
                      {toolsFeedback}
                    </div>
                  )}

                  {installedTools.length === 0 ? (
                    <div className="rounded-lg border border-dashed border-white/10 bg-white/[0.02] px-3 py-4 text-center">
                      <p className="text-[11px] font-medium text-slate-200">
                        No custom tools installed yet
                      </p>
                      <p className="mt-1 text-[10px] text-slate-400">
                        Click <span className="text-fuchsia-200">Starter Tool</span> to
                        generate an editable{" "}
                        <code className="text-slate-300">tool.json</code> example, or
                        connect a Node/Python/Rust tool over the local{" "}
                        <code className="text-slate-300">agent-bus</code> API.
                      </p>
                    </div>
                  ) : (
                    <div className="space-y-2">
                      {installedTools.map((tool) => {
                        const sensitiveCaps = new Set<ToolCapability>([
                          "screen_capture",
                          "input_type",
                          "transcription_lease",
                          "agent_dispatch",
                        ]);
                        const runtimeLabel =
                          tool.manifest.runtime.type === "declarative"
                            ? "Declarative tool.json"
                            : tool.manifest.runtime.type === "process"
                              ? "Process plugin"
                              : tool.manifest.runtime.type === "external"
                                ? "External agent-bus"
                                : "Built-in";
                        return (
                          <div
                            key={tool.manifest.id}
                            className="rounded-lg border border-white/10 bg-slate-950/60 p-2.5"
                          >
                            <div className="flex items-start justify-between gap-2">
                              <div className="min-w-0 flex-1">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <span className="text-[11.5px] font-semibold text-white">
                                    {tool.manifest.name}
                                  </span>
                                  <span className="rounded bg-white/[0.06] px-1.5 py-[1px] font-mono text-[9px] text-slate-400">
                                    v{tool.manifest.version}
                                  </span>
                                  <span className="rounded border border-sky-400/25 bg-sky-500/10 px-1.5 py-[1px] text-[9px] font-medium text-sky-200">
                                    {runtimeLabel}
                                  </span>
                                  {tool.running && (
                                    <span className="inline-flex items-center gap-1 rounded border border-emerald-400/30 bg-emerald-500/12 px-1.5 py-[1px] text-[9px] font-medium text-emerald-200">
                                      <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                                      Running
                                    </span>
                                  )}
                                </div>
                                {tool.manifest.description && (
                                  <p className="mt-0.5 text-[10.5px] text-slate-400">
                                    {tool.manifest.description}
                                  </p>
                                )}
                                <div className="mt-1.5 flex flex-wrap items-center gap-1">
                                  {tool.manifest.capabilities.map((cap) => {
                                    const sensitive = sensitiveCaps.has(cap);
                                    return (
                                      <span
                                        key={cap}
                                        className={`rounded border px-1.5 py-[1px] font-mono text-[9px] ${
                                          sensitive
                                            ? "border-amber-400/30 bg-amber-500/12 text-amber-200"
                                            : "border-white/10 bg-white/[0.04] text-slate-300"
                                        }`}
                                      >
                                        {cap}
                                      </span>
                                    );
                                  })}
                                </div>
                                {tool.lastError && (
                                  <p className="mt-1.5 rounded border border-rose-400/25 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">
                                    {tool.lastError}
                                  </p>
                                )}
                              </div>

                              <ToggleSwitch
                                tone="emerald"
                                ariaLabel={`Enable ${tool.manifest.name}`}
                                checked={tool.enabled}
                                disabled={
                                  toolsBusy ||
                                  tool.manifest.runtime.type === "external"
                                }
                                onChange={(next) => {
                                  if (typeof api.setToolEnabled !== "function") return;
                                  setToolsBusy(true);
                                  void api
                                    .setToolEnabled(tool.manifest.id, next)
                                    .then((list) => setInstalledTools(list))
                                    .catch((err) => setToolsFeedback(String(err)))
                                    .finally(() => setToolsBusy(false));
                                }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </SettingCard>

              <SettingCard
                title="Local Tool Platform API (agent-bus)"
                description="Process and external tools connect over 127.0.0.1 HTTP + WebSocket using per-tool scoped bearer tokens and ref-counted live transcription leases."
                icon={<Terminal className="h-3.5 w-3.5 text-sky-300" />}
              >
                <SettingRow
                  title="Base API Endpoint"
                  description="POST /leases/transcription, GET /tools/events (WS), POST /llm/complete, POST /cards"
                >
                  <button
                    type="button"
                    onClick={() => {
                      const url = `http://127.0.0.1:${draft.mcpPort}/api/v1`;
                      void api.copyToClipboard(url).catch(() => {});
                      triggerCopiedToolApiUrl();
                    }}
                    className="inline-flex items-center gap-1 rounded-md border border-white/12 bg-slate-950/70 px-2 py-1 font-mono text-[10px] text-slate-200 transition hover:border-sky-400/40"
                  >
                    <span>http://127.0.0.1:{draft.mcpPort}/api/v1</span>
                    {copiedToolApiUrl ? (
                      <Check className="h-2.5 w-2.5 text-emerald-400" />
                    ) : (
                      <Copy className="h-2.5 w-2.5 text-slate-400" />
                    )}
                  </button>
                </SettingRow>
              </SettingCard>
            </>
          )}

          {/* ===================== DEVELOPER ===================== */}
          {tab === "developer" && (
            <>
              <SettingCard
                title="Dev Flight Recorder"
                description="Keeps the last 5 minutes of audio in memory plus recent voice clips and diagnostic logs for troubleshooting dictation issues."
                icon={<Flag className="h-3.5 w-3.5 text-amber-300" />}
                right={
                  <ToggleSwitch
                    tone="amber"
                    ariaLabel="Enable Dev Flight Recorder"
                    checked={draft.devRecorder?.enabled ?? false}
                    onChange={(enabled) =>
                      commitDraft((prev) => ({
                        ...prev,
                        devRecorder: {
                          ...prev.devRecorder,
                          enabled,
                          clipRetentionMins:
                            prev.devRecorder?.clipRetentionMins ?? 30,
                          maxClipStorageMb:
                            prev.devRecorder?.maxClipStorageMb ?? 120,
                        },
                      }))
                    }
                  />
                }
              >
                <SettingRow
                  settingId="dev-flight-recorder"
                  highlighted={highlightedSettingId === "dev-flight-recorder"}
                  title="Recorder Status & Actions"
                  description={
                    devRecorderStats ? (
                      <span>
                        Ring:{" "}
                        <strong className="text-slate-200">
                          {devRecorderStats.ringActive
                            ? `${devRecorderStats.ringSeconds.toFixed(0)}s`
                            : "off"}
                        </strong>
                        {devRecorderStats.privacyPaused && " (privacy paused)"}
                        {" · "}Clips:{" "}
                        <strong className="text-slate-200">
                          {devRecorderStats.clipCount}
                        </strong>{" "}
                        (
                        {(
                          devRecorderStats.totalClipBytes /
                          (1024 * 1024)
                        ).toFixed(1)}{" "}
                        MB) · Flags:{" "}
                        <strong className="text-amber-200">
                          {devRecorderStats.flagCount}
                        </strong>
                      </span>
                    ) : (
                      "Loading recorder stats…"
                    )
                  }
                  vertical
                >
                  <div className="flex flex-wrap items-center gap-1.5">
                    <select
                      className="rounded-md border border-white/10 bg-slate-900/90 px-2 py-1 text-[10px] text-slate-200 outline-none"
                      value={String(draft.devRecorder?.clipRetentionMins ?? 30)}
                      onChange={(e) =>
                        commitDraft((prev) => ({
                          ...prev,
                          devRecorder: {
                            ...prev.devRecorder,
                            enabled: prev.devRecorder?.enabled ?? false,
                            clipRetentionMins: Number(e.target.value),
                            maxClipStorageMb:
                              prev.devRecorder?.maxClipStorageMb ?? 120,
                          },
                        }))
                      }
                    >
                      <option value="15">Keep: 15 min</option>
                      <option value="30">Keep: 30 min</option>
                      <option value="60">Keep: 60 min</option>
                      <option value="120">Keep: 2 hr</option>
                    </select>
                    <select
                      className="rounded-md border border-white/10 bg-slate-900/90 px-2 py-1 text-[10px] text-slate-200 outline-none"
                      value={String(draft.devRecorder?.maxClipStorageMb ?? 120)}
                      onChange={(e) =>
                        commitDraft((prev) => ({
                          ...prev,
                          devRecorder: {
                            ...prev.devRecorder,
                            enabled: prev.devRecorder?.enabled ?? false,
                            clipRetentionMins:
                              prev.devRecorder?.clipRetentionMins ?? 30,
                            maxClipStorageMb: Number(e.target.value),
                          },
                        }))
                      }
                    >
                      <option value="60">Cap: 60 MB</option>
                      <option value="120">Cap: 120 MB</option>
                      <option value="250">Cap: 250 MB</option>
                    </select>
                    <button
                      type="button"
                      disabled={flaggingDevIssue}
                      onClick={() => void api.toggleVoiceFlag({ seconds: 60 })}
                      className="inline-flex items-center gap-1 rounded-md border border-emerald-400/30 bg-emerald-500/15 px-2 py-1 text-[10px] font-medium text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-50"
                      title="Freezes last 60s and listens for your spoken bug note (or tap ⌘⌥⇧F)"
                    >
                      <Mic className="h-3 w-3" />
                      Voice Flag
                    </button>
                    <button
                      type="button"
                      disabled={flaggingDevIssue}
                      onClick={handleFlagDevIssue}
                      className="inline-flex items-center gap-1 rounded-md border border-amber-400/30 bg-amber-500/15 px-2 py-1 text-[10px] font-medium text-amber-200 transition hover:bg-amber-500/25 disabled:opacity-50"
                    >
                      <Flag className="h-3 w-3" />
                      {flaggingDevIssue ? "Saving…" : "Flag Last 60s"}
                    </button>
                    <button
                      type="button"
                      onClick={() => void api.openLocalDataExplorer("database")}
                      className="inline-flex items-center gap-1 rounded-md border border-sky-400/30 bg-sky-500/15 px-2 py-1 text-[10px] font-medium text-sky-200 transition hover:bg-sky-500/25"
                      title="Browse Dev Flight Recorder tables and friction signals in Local Data Explorer"
                    >
                      <Search className="h-3 w-3" />
                      Inspect Data
                    </button>
                    <button
                      type="button"
                      onClick={() => void api.openDevRecorderFolder()}
                      className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-200 transition hover:bg-white/10"
                      title="Reveal raw dev-recorder folder in OS file manager"
                    >
                      <FolderOpen className="h-3 w-3" />
                      Folder
                    </button>
                    {(devRecorderStats?.clipCount ?? 0) > 0 && (
                      <button
                        type="button"
                        disabled={clearingDevClips}
                        onClick={handleClearDevRecorderClips}
                        className="inline-flex items-center gap-1 rounded-md border border-rose-400/30 bg-rose-500/15 px-2 py-1 text-[10px] text-rose-200 transition hover:bg-rose-500/25 disabled:opacity-50"
                      >
                        <Trash2 className="h-3 w-3" />
                        {clearingDevClips ? "Clearing…" : "Clear Clips"}
                      </button>
                    )}
                  </div>
                  {devFlagFeedback && (
                    <div className="mt-1.5 text-[10px] text-emerald-300">
                      {devFlagFeedback}
                    </div>
                  )}
                </SettingRow>
                <SettingRow
                  title="Spoken Flag Phrases"
                  description="Say one of these during dictation (e.g. “flag bug, dropped kubernetes”) to erase the command and save a flag with your note. Leave blank to disable."
                  vertical
                >
                  <input
                    type="text"
                    aria-label="Spoken flag phrases"
                    value={
                      draft.devRecorder?.voiceFlagPhrases ??
                      "flag bug, flag issue"
                    }
                    onChange={(e) => {
                      const val = e.target.value;
                      commitDraft(
                        (prev) => ({
                          ...prev,
                          devRecorder: {
                            ...prev.devRecorder,
                            enabled: prev.devRecorder?.enabled ?? false,
                            clipRetentionMins:
                              prev.devRecorder?.clipRetentionMins ?? 30,
                            maxClipStorageMb:
                              prev.devRecorder?.maxClipStorageMb ?? 120,
                            voiceFlagPhrases: val,
                          },
                        }),
                        "debounced"
                      );
                    }}
                    onBlur={flushPendingSave}
                    placeholder="flag bug, flag issue"
                    className="w-full select-text rounded-md border border-white/10 bg-slate-900/90 px-2.5 py-1.5 text-[11px] text-slate-100 placeholder:text-slate-500 focus:border-amber-400/50 focus:outline-none"
                  />
                </SettingRow>
                <SettingRow
                  title="Flag Audio Chimes"
                  description="Play subtle native macOS sounds when voice-flag capture starts, saves, or cancels."
                >
                  <ToggleSwitch
                    tone="amber"
                    ariaLabel="Flag Audio Chimes"
                    checked={draft.devRecorder?.flagAudioChimes ?? true}
                    onChange={(flagAudioChimes) =>
                      commitDraft((prev) => ({
                        ...prev,
                        devRecorder: {
                          ...prev.devRecorder,
                          enabled: prev.devRecorder?.enabled ?? false,
                          clipRetentionMins:
                            prev.devRecorder?.clipRetentionMins ?? 30,
                          maxClipStorageMb:
                            prev.devRecorder?.maxClipStorageMb ?? 120,
                          flagAudioChimes,
                        },
                      }))
                    }
                  />
                </SettingRow>
              </SettingCard>

              <SettingCard
                title="Pipeline Profiler & Latency"
                description="Live per-stage timings for background Dashcam capture ticks and MCP tool calls (rolling 60-tick window; slow threshold ≥ 500 ms)."
                icon={<Cpu className="h-3.5 w-3.5 text-sky-300" />}
                right={
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      disabled={refreshingPerf}
                      onClick={() => {
                        if (typeof api.getPipelinePerfStats !== "function") return;
                        setRefreshingPerf(true);
                        void api
                          .getPipelinePerfStats()
                          .then((report) => {
                            if (report) setPipelinePerf(report);
                          })
                          .catch(() => {})
                          .finally(() => setRefreshingPerf(false));
                        if (typeof api.getMcpUsageAnalytics === "function") {
                          void api
                            .getMcpUsageAnalytics(mcpAnalyticsDays)
                            .then((summary) => {
                              if (summary) setMcpAnalytics(summary);
                            })
                            .catch(() => {});
                        }
                      }}
                      className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-200 transition hover:bg-white/10 disabled:opacity-50"
                    >
                      <RefreshCw
                        className={`h-3 w-3 ${refreshingPerf ? "animate-spin" : ""}`}
                      />
                      Refresh
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        if (typeof api.resetPipelinePerfStats !== "function") return;
                        void api
                          .resetPipelinePerfStats()
                          .then(() =>
                            typeof api.getPipelinePerfStats === "function"
                              ? api.getPipelinePerfStats()
                              : null
                          )
                          .then((report) => {
                            if (report) setPipelinePerf(report);
                          })
                          .catch(() => {});
                      }}
                      className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-300 transition hover:bg-white/10"
                    >
                      Reset
                    </button>
                  </div>
                }
              >
                {pipelinePerf ? (
                  <div className="space-y-2.5 text-[10.5px]">
                    <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-slate-300">
                      <span className="rounded bg-white/[0.05] px-1.5 py-0.5">
                        Ticks:{" "}
                        <strong className="text-slate-100">
                          {pipelinePerf.contextPipeline.totalTicks}
                        </strong>
                      </span>
                      <span className="rounded bg-white/[0.05] px-1.5 py-0.5">
                        Skipped unchanged:{" "}
                        <strong className="text-emerald-300">
                          {pipelinePerf.contextPipeline.unchangedSkips}
                          {pipelinePerf.contextPipeline.totalTicks > 0
                            ? ` (${Math.round(
                                (pipelinePerf.contextPipeline.unchangedSkips /
                                  pipelinePerf.contextPipeline.totalTicks) *
                                  100
                              )}%)`
                            : ""}
                        </strong>
                      </span>
                      <span className="rounded bg-white/[0.05] px-1.5 py-0.5">
                        Saved:{" "}
                        <strong className="text-sky-200">
                          {pipelinePerf.contextPipeline.changedSnapshots}
                        </strong>
                      </span>
                      <span className="rounded bg-white/[0.05] px-1.5 py-0.5">
                        OCR:{" "}
                        <strong className="text-slate-100">
                          {pipelinePerf.contextPipeline.ocrRuns}
                        </strong>{" "}
                        run /{" "}
                        <strong className="text-slate-200">
                          {pipelinePerf.contextPipeline.ocrReused}
                        </strong>{" "}
                        reused
                      </span>
                      <span
                        className={`rounded px-1.5 py-0.5 ${
                          pipelinePerf.contextPipeline.slowTicks > 0
                            ? "bg-amber-500/15 text-amber-200"
                            : "bg-white/[0.05] text-slate-300"
                        }`}
                      >
                        Slow (≥500ms):{" "}
                        <strong>{pipelinePerf.contextPipeline.slowTicks}</strong>
                      </span>
                      {pipelinePerf.contextPipeline.dictationYields > 0 && (
                        <span className="rounded bg-white/[0.05] px-1.5 py-0.5">
                          Dictation yields:{" "}
                          <strong className="text-slate-100">
                            {pipelinePerf.contextPipeline.dictationYields}
                          </strong>
                        </span>
                      )}
                    </div>

                    <div className="overflow-hidden rounded-lg border border-white/[0.07] bg-slate-950/60">
                      <table className="w-full border-collapse text-left font-mono text-[10px]">
                        <thead>
                          <tr className="border-b border-white/[0.07] text-slate-400">
                            <th className="px-2 py-1 font-sans font-medium">
                              Dashcam Stage
                            </th>
                            <th className="px-2 py-1 text-right font-medium">avg</th>
                            <th className="px-2 py-1 text-right font-medium">p95</th>
                            <th className="px-2 py-1 text-right font-medium">max</th>
                            <th className="px-2 py-1 text-right font-medium">last</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(
                            [
                              ["Total tick", pipelinePerf.contextPipeline.stages.total],
                              ["Window + AX", pipelinePerf.contextPipeline.stages.inspect],
                              [
                                "Privacy scan",
                                pipelinePerf.contextPipeline.stages.excludeWindows,
                              ],
                              ["Capture / dHash", pipelinePerf.contextPipeline.stages.capture],
                              ["Vision OCR", pipelinePerf.contextPipeline.stages.ocr],
                              ["Secret redact", pipelinePerf.contextPipeline.stages.redact],
                              ["SQLite write", pipelinePerf.contextPipeline.stages.store],
                            ] as const
                          ).map(([label, st]) => {
                            const tone =
                              st.p95Ms >= 500
                                ? "text-rose-300"
                                : st.p95Ms >= 100
                                  ? "text-amber-300"
                                  : "text-emerald-300";
                            return (
                              <tr
                                key={label}
                                className="border-b border-white/[0.04] last:border-b-0"
                              >
                                <td className="px-2 py-1 font-sans text-slate-200">
                                  {label}
                                  {st.samples > 0 ? (
                                    <span className="ml-1 text-[9px] text-slate-500">
                                      (n={st.samples})
                                    </span>
                                  ) : null}
                                </td>
                                <td className="px-2 py-1 text-right text-slate-200">
                                  {st.samples > 0 ? `${st.avgMs.toFixed(1)}ms` : "—"}
                                </td>
                                <td className={`px-2 py-1 text-right ${st.samples > 0 ? tone : "text-slate-500"}`}>
                                  {st.samples > 0 ? `${st.p95Ms.toFixed(1)}ms` : "—"}
                                </td>
                                <td className="px-2 py-1 text-right text-slate-300">
                                  {st.samples > 0 ? `${st.maxMs.toFixed(1)}ms` : "—"}
                                </td>
                                <td className="px-2 py-1 text-right text-slate-400">
                                  {st.samples > 0 ? `${st.lastMs.toFixed(1)}ms` : "—"}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>

                    {Object.keys(pipelinePerf.mcp.toolLatencies ?? {}).length > 0 && (
                      <div className="overflow-hidden rounded-lg border border-white/[0.07] bg-slate-950/60">
                        <table className="w-full border-collapse text-left font-mono text-[10px]">
                          <thead>
                            <tr className="border-b border-white/[0.07] text-slate-400">
                              <th className="px-2 py-1 font-sans font-medium">
                                MCP Tool
                              </th>
                              <th className="px-2 py-1 text-right font-medium">calls</th>
                              <th className="px-2 py-1 text-right font-medium">avg</th>
                              <th className="px-2 py-1 text-right font-medium">p95</th>
                              <th className="px-2 py-1 text-right font-medium">last KB</th>
                            </tr>
                          </thead>
                          <tbody>
                            {Object.entries(pipelinePerf.mcp.toolLatencies ?? {}).map(
                              ([tool, st]) => (
                                <tr
                                  key={tool}
                                  className="border-b border-white/[0.04] last:border-b-0"
                                >
                                  <td className="px-2 py-1 text-sky-200">{tool}</td>
                                  <td className="px-2 py-1 text-right text-slate-300">
                                    {st.calls}
                                  </td>
                                  <td className="px-2 py-1 text-right text-slate-200">
                                    {st.avgMs.toFixed(1)}ms
                                  </td>
                                  <td
                                    className={`px-2 py-1 text-right ${
                                      st.p95Ms >= 500
                                        ? "text-rose-300"
                                        : st.p95Ms >= 100
                                          ? "text-amber-300"
                                          : "text-emerald-300"
                                    }`}
                                  >
                                    {st.p95Ms.toFixed(1)}ms
                                  </td>
                                  <td className="px-2 py-1 text-right text-slate-400">
                                    {(st.lastPayloadBytes / 1024).toFixed(1)} KB
                                  </td>
                                </tr>
                              )
                            )}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {mcpAnalytics && (
                      <div className="space-y-2 rounded-lg border border-white/[0.07] bg-slate-950/60 p-2.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="text-[10.5px] font-medium text-slate-200">
                            Persistent MCP Usage ({mcpAnalytics.sinceDays}d)
                          </div>
                          <div className="flex items-center gap-1">
                            {[7, 30, 90].map((d) => (
                              <button
                                key={d}
                                type="button"
                                onClick={() => {
                                  setMcpAnalyticsDays(d);
                                  if (typeof api.getMcpUsageAnalytics === "function") {
                                    void api
                                      .getMcpUsageAnalytics(d)
                                      .then((summary) => {
                                        if (summary) setMcpAnalytics(summary);
                                      })
                                      .catch(() => {});
                                  }
                                }}
                                className={`rounded px-1.5 py-0.5 text-[9.5px] font-medium transition ${
                                  mcpAnalyticsDays === d
                                    ? "bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/40"
                                    : "bg-white/[0.04] text-slate-400 hover:bg-white/[0.08] hover:text-slate-200"
                                }`}
                              >
                                {d}d
                              </button>
                            ))}
                          </div>
                        </div>
                        <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-slate-300">
                          <span className="rounded bg-white/[0.05] px-1.5 py-0.5">
                            Calls:{" "}
                            <strong className="text-slate-100">
                              {mcpAnalytics.totalCalls}
                            </strong>
                          </span>
                          <span className="rounded bg-white/[0.05] px-1.5 py-0.5">
                            Tools used:{" "}
                            <strong className="text-slate-100">
                              {mcpAnalytics.uniqueToolsUsed}/{mcpAnalytics.registeredToolCount}
                            </strong>
                          </span>
                          <span className="rounded bg-white/[0.05] px-1.5 py-0.5">
                            Errors:{" "}
                            <strong
                              className={
                                mcpAnalytics.errorCalls > 0
                                  ? "text-rose-300"
                                  : "text-emerald-300"
                              }
                            >
                              {mcpAnalytics.errorCalls} (
                              {(mcpAnalytics.errorRate * 100).toFixed(1)}%)
                            </strong>
                          </span>
                          <span className="rounded bg-white/[0.05] px-1.5 py-0.5">
                            Total payload:{" "}
                            <strong className="text-slate-100">
                              {(mcpAnalytics.totalPayloadBytes / 1024).toFixed(1)} KB
                            </strong>
                          </span>
                        </div>
                        {mcpAnalytics.byClient.length > 0 && (
                          <div className="flex flex-wrap items-center gap-1 text-[9.5px] text-slate-400">
                            <span>Clients:</span>
                            {mcpAnalytics.byClient.map((c) => (
                              <span
                                key={c.clientName}
                                className="rounded bg-white/[0.04] px-1.5 py-0.5 font-mono text-slate-300"
                              >
                                {c.clientName}: {c.calls}
                              </span>
                            ))}
                          </div>
                        )}
                        {mcpAnalytics.byTool.length > 0 ? (
                          <div className="overflow-hidden rounded border border-white/[0.06] bg-slate-950/70">
                            <table className="w-full border-collapse text-left font-mono text-[10px]">
                              <thead>
                                <tr className="border-b border-white/[0.07] text-slate-400">
                                  <th className="px-2 py-1 font-sans font-medium">Tool</th>
                                  <th className="px-2 py-1 text-right font-medium">calls</th>
                                  <th className="px-2 py-1 text-right font-medium">share</th>
                                  <th className="px-2 py-1 text-right font-medium">err</th>
                                  <th className="px-2 py-1 text-right font-medium">p95</th>
                                  <th className="px-2 py-1 text-right font-medium">avg KB</th>
                                </tr>
                              </thead>
                              <tbody>
                                {mcpAnalytics.byTool.slice(0, 12).map((row) => (
                                  <tr
                                    key={row.toolName}
                                    className="border-b border-white/[0.04] last:border-b-0"
                                  >
                                    <td className="px-2 py-1 text-sky-200">{row.toolName}</td>
                                    <td className="px-2 py-1 text-right text-slate-200">
                                      {row.calls}
                                    </td>
                                    <td className="px-2 py-1 text-right text-slate-400">
                                      {(row.share * 100).toFixed(0)}%
                                    </td>
                                    <td
                                      className={`px-2 py-1 text-right ${
                                        row.errorCalls > 0
                                          ? "text-rose-300"
                                          : "text-slate-500"
                                      }`}
                                    >
                                      {row.errorCalls}
                                    </td>
                                    <td className="px-2 py-1 text-right text-slate-300">
                                      {row.p95Ms.toFixed(1)}ms
                                    </td>
                                    <td className="px-2 py-1 text-right text-slate-400">
                                      {(row.avgPayloadBytes / 1024).toFixed(1)}
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        ) : (
                          <div className="text-[10px] text-slate-400">
                            No persistent MCP tool calls logged in this window yet.
                          </div>
                        )}
                        {mcpAnalytics.unusedTools.length > 0 && (
                          <div className="text-[9.5px] leading-relaxed text-slate-400">
                            <span className="font-medium text-slate-300">
                              Unused ({mcpAnalytics.unusedTools.length}):
                            </span>{" "}
                            <span className="font-mono">
                              {mcpAnalytics.unusedTools.join(", ")}
                            </span>
                          </div>
                        )}
                      </div>
                    )}

                    {pipelinePerf.contextPipeline.recentSlowTicks.length > 0 && (
                      <div className="rounded-lg border border-amber-400/20 bg-amber-500/[0.06] px-2.5 py-1.5 text-[10px] text-amber-100/90">
                        <div className="mb-1 font-medium text-amber-200">
                          Recent slow ticks (≥500ms)
                        </div>
                        {pipelinePerf.contextPipeline.recentSlowTicks
                          .slice(-3)
                          .reverse()
                          .map((t, idx) => (
                            <div
                              key={`${t.tsMs}-${idx}`}
                              className="flex items-center justify-between gap-2 font-mono text-[9.5px]"
                            >
                              <span className="truncate font-sans">
                                {t.appName || "Display"} ({t.outcome})
                              </span>
                              <span className="shrink-0 text-amber-200">
                                {t.totalMs.toFixed(0)}ms [ax:{t.inspectMs.toFixed(0)} priv:
                                {t.excludeWindowsMs.toFixed(0)} cap:{t.captureMs.toFixed(0)} ocr:
                                {t.ocrMs.toFixed(0)}]
                              </span>
                            </div>
                          ))}
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="text-[10.5px] text-slate-400">
                    Loading pipeline profiler metrics…
                  </div>
                )}
              </SettingCard>

              <SettingCard
                title="Local Voice Dataset (Model Improvement)"
                description="Saves short voice clips strictly on this device so you can train a personalized voice model. Blocked & private apps are always skipped."
                icon={<Database className="h-3.5 w-3.5 text-emerald-300" />}
                right={
                  <SegmentedControl
                    size="xs"
                    ariaLabel="Local Voice Dataset Mode"
                    value={draft.stt.dataCollection?.mode ?? "localOnly"}
                    options={[
                      { value: "off", label: "Off" },
                      { value: "localOnly", label: "Save Locally" },
                    ]}
                    onChange={(mode: VoiceDataCollectionMode) =>
                      commitDraft((prev) => ({
                        ...prev,
                        stt: {
                          ...prev.stt,
                          dataCollection: {
                            mode,
                            maxStorageMb:
                              prev.stt.dataCollection?.maxStorageMb ?? 500,
                            speakerId: prev.stt.dataCollection?.speakerId ?? "",
                          },
                        },
                      }))
                    }
                  />
                }
              >
                <SettingRow
                  settingId="dev-dataset"
                  highlighted={highlightedSettingId === "dev-dataset"}
                  title="Dataset Storage"
                  description={
                    <span>
                      <strong className="text-slate-100">
                        {voiceDatasetStats?.clipCount ?? 0}
                      </strong>{" "}
                      clips ·{" "}
                      <strong className="text-slate-100">
                        {((voiceDatasetStats?.totalDurationSecs ?? 0) / 60).toFixed(
                          1
                        )}
                      </strong>{" "}
                      min ·{" "}
                      <strong className="text-slate-100">
                        {(
                          (voiceDatasetStats?.totalBytes ?? 0) /
                          (1024 * 1024)
                        ).toFixed(1)}
                      </strong>{" "}
                      MB
                      {(voiceDatasetStats?.goldCount ?? 0) > 0 && (
                        <>
                          {" · "}
                          <strong className="text-emerald-300">
                            {voiceDatasetStats?.goldCount} fixed
                          </strong>
                        </>
                      )}
                    </span>
                  }
                  vertical
                >
                  <div className="flex flex-wrap items-center gap-1.5">
                    <select
                      title="Max local dataset storage"
                      className="rounded-md border border-white/10 bg-slate-900 px-2 py-1 text-[10px] text-slate-300 focus:outline-none"
                      value={String(draft.stt.dataCollection?.maxStorageMb ?? 500)}
                      onChange={(e) =>
                        commitDraft((prev) => ({
                          ...prev,
                          stt: {
                            ...prev.stt,
                            dataCollection: {
                              mode: prev.stt.dataCollection?.mode ?? "localOnly",
                              maxStorageMb: parseInt(e.target.value, 10) || 500,
                              speakerId:
                                prev.stt.dataCollection?.speakerId ?? "",
                            },
                          },
                        }))
                      }
                    >
                      <option value="250">Cap: 250 MB</option>
                      <option value="500">Cap: 500 MB</option>
                      <option value="1000">Cap: 1 GB</option>
                    </select>
                    <button
                      type="button"
                      onClick={() => void api.openVoiceDatasetInspector()}
                      data-testid="settings-open-voice-inspector"
                      className="inline-flex items-center gap-1 rounded-md border border-amber-400/35 bg-amber-500/15 px-2.5 py-1 text-[10px] font-medium text-amber-200 transition hover:bg-amber-500/25"
                    >
                      <Search className="h-3 w-3" />
                      Inspect Samples
                    </button>
                    <button
                      type="button"
                      onClick={() => void api.openVoiceDatasetFolder()}
                      className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-200 transition hover:bg-white/10"
                    >
                      <FolderOpen className="h-3 w-3" />
                      Folder
                    </button>
                      {(voiceDatasetStats?.clipCount ?? 0) > 0 && (
                        <button
                          type="button"
                          disabled={clearingDataset}
                          onClick={handleClearVoiceDataset}
                          className="inline-flex items-center gap-1 rounded-md border border-rose-400/30 bg-rose-500/15 px-2 py-1 text-[10px] text-rose-200 transition hover:bg-rose-500/25 disabled:opacity-50"
                        >
                          <Trash2 className="h-3 w-3" />
                          {clearingDataset ? "Deleting…" : "Delete All"}
                        </button>
                      )}
                  </div>
                </SettingRow>

                <SettingRow
                  settingId="dev-personal-lora"
                  highlighted={highlightedSettingId === "dev-personal-lora"}
                  title="Personal Voice Model"
                  description={
                    personalLoraStatus ? (
                      (() => {
                        const isParakeetBackend =
                          personalLoraStatus.backendKind === "parakeet";
                        const minClipsTarget = isParakeetBackend ? 15 : 50;
                        const isEvalJob =
                          personalLoraStatus.activeJob === "eval";
                        const livePct = Math.max(
                          0,
                          Math.min(100, personalLoraStatus.progressPercent ?? 0)
                        );
                        const evalReport = personalLoraStatus.evalReport;
                        const evalBuckets = evalReport
                          ? [
                              {
                                key: "gold",
                                label: "Personal Fixes",
                                bucket: evalReport.gold,
                              },
                              {
                                key: "clean",
                                label: "Clean Speech",
                                bucket: evalReport.clean,
                              },
                              {
                                key: "canary",
                                label: "General Canary",
                                bucket: evalReport.canary,
                              },
                            ]
                          : [];

                        return (
                          <div className="space-y-1.5">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span
                                className={`inline-flex items-center rounded px-1.5 py-0.5 text-[9px] font-medium ${
                                  personalLoraStatus.trainable
                                    ? "bg-emerald-500/15 text-emerald-300 border border-emerald-400/25"
                                    : "bg-white/[0.06] text-slate-300 border border-white/10"
                                }`}
                              >
                                {personalLoraStatus.tier === "vocab_only"
                                  ? isParakeetBackend
                                    ? `Vocab Only (${personalLoraStatus.clipCount}/${minClipsTarget} clips · ${personalLoraStatus.goldCount}/3 fixes)`
                                    : `Vocab Only (${personalLoraStatus.clipCount}/${minClipsTarget} clips)`
                                  : personalLoraStatus.tier ===
                                      "small_conservative"
                                    ? "Starter Ready"
                                    : personalLoraStatus.tier ===
                                        "small_standard"
                                      ? "Standard Ready"
                                      : "Full Model Ready"}
                              </span>
                              {!personalLoraStatus.toolAvailable && (
                                <span className="text-[9px] text-amber-300/90">
                                  Trainer CLI not detected
                                </span>
                              )}
                            </div>

                            {personalLoraStatus.running && (
                              <div
                                className="space-y-1 rounded-md border border-white/10 bg-white/[0.03] px-2.5 py-2"
                                data-testid="personal-lora-progress"
                              >
                                <div className="flex items-center justify-between gap-2 text-[10px]">
                                  <span className="inline-flex items-center gap-1.5 font-medium text-slate-200">
                                    <Loader2 className="h-3 w-3 animate-spin text-emerald-300" />
                                    {personalLoraStatus.progressPhase ??
                                      (isEvalJob
                                        ? "Running accuracy benchmark…"
                                        : "Updating personal model…")}
                                  </span>
                                  <span className="font-mono text-[10px] tabular-nums text-slate-300">
                                    {livePct}%
                                  </span>
                                </div>
                                <div
                                  role="progressbar"
                                  aria-label={
                                    isEvalJob
                                      ? "Voice benchmark progress"
                                      : "Personal model update progress"
                                  }
                                  aria-valuemin={0}
                                  aria-valuemax={100}
                                  aria-valuenow={livePct}
                                  className="h-1.5 w-full overflow-hidden rounded-full bg-white/10"
                                >
                                  <div
                                    className={`h-full rounded-full transition-all duration-300 ease-out ${
                                      isEvalJob
                                        ? "bg-gradient-to-r from-cyan-400 to-sky-300"
                                        : "bg-gradient-to-r from-emerald-500 to-teal-300"
                                    } ${livePct < 100 ? "animate-pulse" : ""}`}
                                    style={{ width: `${Math.max(4, livePct)}%` }}
                                  />
                                </div>
                                {personalLoraStatus.progressMessage && (
                                  <p className="text-[10px] text-slate-400">
                                    {personalLoraStatus.progressMessage}
                                  </p>
                                )}
                              </div>
                            )}

                            {!personalLoraStatus.running &&
                              !personalLoraStatus.trainable && (
                                <div className="h-1 w-full max-w-[220px] overflow-hidden rounded-full bg-white/10">
                                  <div
                                    className="h-full rounded-full bg-emerald-400/70 transition-all"
                                    style={{
                                      width: `${Math.min(
                                        100,
                                        Math.round(
                                          (personalLoraStatus.clipCount /
                                            minClipsTarget) *
                                            100
                                        )
                                      )}%`,
                                    }}
                                  />
                                </div>
                              )}
                            <p className="text-[10px] text-slate-400">
                              {personalLoraStatus.tierReason}
                            </p>
                            {personalLoraStatus.promotedModelPath && (
                              <p className="text-[10px] text-emerald-300/90">
                                Personal model ready
                                {personalLoraStatus.personalBaseWer != null &&
                                personalLoraStatus.personalLoraWer != null
                                  ? ` · Error rate ${(personalLoraStatus.personalBaseWer * 100).toFixed(1)}% → ${(personalLoraStatus.personalLoraWer * 100).toFixed(1)}%`
                                  : ""}
                                {personalLoraStatus.usingPersonalModel
                                  ? " (Active)"
                                  : ""}
                              </p>
                            )}
                            {(personalLoraFeedback ||
                              personalLoraStatus.lastMessage) && (
                              <p className="text-[10px] text-slate-300/90">
                                {personalLoraFeedback ??
                                  personalLoraStatus.lastMessage}
                              </p>
                            )}

                            {evalReport && (
                              <div
                                className="rounded-md border border-white/10 bg-white/[0.025] p-2 space-y-1.5"
                                data-testid="personal-lora-eval-report"
                              >
                                <div className="flex items-center justify-between gap-2 text-[9px] text-slate-400">
                                  <span className="font-medium uppercase tracking-wider text-slate-300">
                                    3-Bucket Accuracy Benchmark (WER ↓)
                                  </span>
                                  <span>
                                    {evalReport.hasPersonalModel
                                      ? "Base → Personal"
                                      : "Stock Baseline"}{" "}
                                    · {evalReport.elapsedSecs.toFixed(1)}s
                                  </span>
                                </div>
                                <div className="grid grid-cols-3 gap-1.5">
                                  {evalBuckets.map(({ key, label, bucket }) => {
                                    const basePct =
                                      bucket.baseWer != null
                                        ? `${(bucket.baseWer * 100).toFixed(1)}%`
                                        : "—";
                                    const persPct =
                                      bucket.personalWer != null
                                        ? `${(bucket.personalWer * 100).toFixed(1)}%`
                                        : null;
                                    const delta = bucket.deltaWer;
                                    const deltaText =
                                      delta != null
                                        ? `${delta > 0 ? "+" : ""}${(delta * 100).toFixed(1)}%`
                                        : null;
                                    const deltaTone =
                                      delta == null
                                        ? "text-slate-400"
                                        : delta < -0.001
                                          ? "text-emerald-300"
                                          : delta > 0.005
                                            ? "text-amber-300"
                                            : "text-slate-300";
                                    return (
                                      <div
                                        key={key}
                                        className="rounded border border-white/[0.07] bg-black/20 px-2 py-1.5"
                                      >
                                        <div className="flex items-center justify-between gap-1 text-[9px] text-slate-400">
                                          <span className="truncate font-medium text-slate-300">
                                            {label}
                                          </span>
                                          <span className="tabular-nums">
                                            {bucket.count}
                                          </span>
                                        </div>
                                        {bucket.count === 0 ? (
                                          <div className="mt-0.5 text-[10px] text-slate-500">
                                            No clips
                                          </div>
                                        ) : persPct ? (
                                          <div className="mt-0.5 flex items-baseline justify-between gap-1">
                                            <span className="font-mono text-[10px] tabular-nums text-slate-200">
                                              {basePct} → {persPct}
                                            </span>
                                            {deltaText && (
                                              <span
                                                className={`font-mono text-[9px] tabular-nums ${deltaTone}`}
                                              >
                                                {deltaText}
                                              </span>
                                            )}
                                          </div>
                                        ) : (
                                          <div className="mt-0.5 font-mono text-[10px] tabular-nums text-slate-200">
                                            {basePct} WER
                                          </div>
                                        )}
                                      </div>
                                    );
                                  })}
                                </div>
                              </div>
                            )}
                          </div>
                        );
                      })()
                    ) : (
                      "Trains and benchmarks a personalized local voice model on demand and activates it only if accuracy improves."
                    )
                  }
                  vertical
                >
                  <div className="flex flex-wrap items-center gap-1.5">
                    {personalLoraStatus?.running ? (
                      <button
                        type="button"
                        disabled={personalLoraBusy}
                        onClick={() => void handleCancelPersonalLora()}
                        className="inline-flex items-center gap-1 rounded-md border border-rose-400/30 bg-rose-500/15 px-2 py-1 text-[10px] text-rose-200 transition hover:bg-rose-500/25 disabled:opacity-50"
                      >
                        <Loader2 className="h-3 w-3 animate-spin" />
                        {personalLoraStatus.activeJob === "eval"
                          ? "Cancel Eval"
                          : "Cancel Training"}
                      </button>
                    ) : (
                      <>
                        <button
                          type="button"
                          disabled={
                            personalLoraBusy ||
                            !personalLoraStatus?.toolAvailable ||
                            !personalLoraStatus?.trainable
                          }
                          title={
                            !personalLoraStatus?.toolAvailable
                              ? "Requires tools/voice-lora + uv (or voice-lora on PATH)"
                              : !personalLoraStatus?.trainable
                                ? personalLoraStatus?.tierReason
                                : "Train a personalized local voice model now"
                          }
                          onClick={() => void handleStartPersonalLora()}
                          className="inline-flex items-center gap-1 rounded-md border border-emerald-400/30 bg-emerald-500/15 px-2 py-1 text-[10px] text-emerald-200 transition hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-45"
                        >
                          <Sparkles className="h-3 w-3" />
                          Train Personal Model
                        </button>

                        <button
                          type="button"
                          disabled={
                            personalLoraBusy ||
                            !personalLoraStatus?.toolAvailable
                          }
                          title={
                            !personalLoraStatus?.toolAvailable
                              ? "Requires tools/voice-lora + uv (or voice-lora on PATH)"
                              : "Benchmark accuracy across personal fixes, clean speech, and the general-English canary set"
                          }
                          onClick={() => void handleRunPersonalLoraEval()}
                          className="inline-flex items-center gap-1 rounded-md border border-cyan-400/30 bg-cyan-500/15 px-2 py-1 text-[10px] text-cyan-200 transition hover:bg-cyan-500/25 disabled:cursor-not-allowed disabled:opacity-45"
                        >
                          <BarChart3 className="h-3 w-3" />
                          Run Eval
                        </button>
                      </>
                    )}

                    {personalLoraStatus?.promotedModelPath && (
                      <button
                        type="button"
                        disabled={personalLoraBusy || personalLoraStatus.running}
                        onClick={() =>
                          void handleToggleUsePersonalLoraModel(
                            !personalLoraStatus.usingPersonalModel
                          )
                        }
                        className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[10px] transition disabled:opacity-45 ${
                          personalLoraStatus.usingPersonalModel
                            ? "border-amber-400/30 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25"
                            : "border-cyan-400/30 bg-cyan-500/15 text-cyan-200 hover:bg-cyan-500/25"
                        }`}
                      >
                        {personalLoraStatus.usingPersonalModel ? (
                          <>
                            <X className="h-3 w-3" />
                            Revert to Default
                          </>
                        ) : (
                          <>
                            <Check className="h-3 w-3" />
                            Use Personal Model
                          </>
                        )}
                      </button>
                    )}

                    <button
                      type="button"
                      disabled={personalLoraBusy}
                      onClick={() => void handleRefreshPersonalLora()}
                      title="Refresh personal voice model status"
                      className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10px] text-slate-300 transition hover:bg-white/10 disabled:opacity-50"
                    >
                      <RefreshCw
                        className={`h-3 w-3 ${personalLoraBusy ? "animate-spin" : ""}`}
                      />
                    </button>
                  </div>
                </SettingRow>

                {isMac && personalLoraStatus?.toolAvailable && (
                  <SettingRow
                    title="Auto-Retrain While Idle (Opt-In)"
                    description="Off by default. Schedules background retraining only while plugged in and idle, and pauses immediately if you start speaking."
                  >
                    <ToggleSwitch
                      checked={Boolean(personalLoraStatus.scheduleInstalled)}
                      disabled={personalLoraBusy}
                      onChange={(checked) =>
                        void handleTogglePersonalLoraSchedule(checked)
                      }
                      ariaLabel="Auto-retrain personal voice model while idle"
                    />
                  </SettingRow>
                )}
              </SettingCard>

              <SettingCard title="Runtime Diagnostics">
                <SettingRow title="System Audio Backend">
                  <span className="font-mono text-[10px] text-slate-300">
                    {systemAudioBackend}
                  </span>
                </SettingRow>
                <SettingRow title="Local MCP Endpoint">
                  <span className="select-text font-mono text-[10px] text-sky-300">
                    {mcpEndpoint}
                  </span>
                </SettingRow>
              </SettingCard>
            </>
          )}

          {tab === "updates" && (
            <Suspense fallback={null}>
              <LazyUpdatesPanel
                settings={draft}
                onUpdateSettings={(patch) =>
                  commitDraft((prev) => ({
                    ...prev,
                    updater: {
                      channel: prev.updater?.channel ?? "stable",
                      autoCheck: prev.updater?.autoCheck ?? true,
                      autoDownload: prev.updater?.autoDownload ?? false,
                      checkIntervalHours: prev.updater?.checkIntervalHours ?? 6,
                      customEndpoint: prev.updater?.customEndpoint ?? null,
                      ...patch,
                    },
                  }))
                }
              />
            </Suspense>
          )}
        </div>
      </div>

      {saveError && (
        <div className="border-t border-rose-500/25 bg-rose-500/10 px-3 py-1.5 text-[10px] text-rose-200 break-words">
          Failed to save settings: {saveError}
        </div>
      )}

      <RecordingConsentModal
        open={consentModalMode !== null}
        actionLabel={
          consentModalMode === "autoSystemAudio"
            ? "Enable Auto System Audio"
            : "Acknowledge Call Recording Responsibility"
        }
        onCancel={() => setConsentModalMode(null)}
        onConfirm={() => {
          const mode = consentModalMode;
          setConsentModalMode(null);
          commitDraft((prev) => ({
            ...prev,
            dashcam: {
              ...DEFAULT_DASHCAM_SETTINGS,
              ...(prev.dashcam ?? {}),
              recordingConsentAcknowledged: true,
              recordingConsentAcknowledgedAt: new Date().toISOString(),
              ...(mode === "autoSystemAudio" ? { autoSystemAudio: true } : {}),
            },
          }));
        }}
      />
    </div>
  );
});

export default SettingsDrawer;
