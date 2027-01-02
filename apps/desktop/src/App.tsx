import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { BRAND } from "./lib/brand";
import {
  AlertTriangle,
  AppWindow,
  Bookmark,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  ExternalLink,
  FastForward,
  FolderOpen,
  Headphones,
  KeyRound,
  Loader2,
  Maximize2,
  MessageSquare,
  Mic,
  Minimize2,
  RotateCcw,
  Send,
  ShieldAlert,
  Sparkles,
  Square,
  Terminal,
  ThumbsDown,
  ThumbsUp,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { HudCardItem } from "./cards/HudCardItem";
import { AutoSendRing } from "./components/AutoSendRing";
import { DevPreviewStrip } from "./components/DevPreviewTriggers";
import { AttentionQueueDrawer } from "./tools/AttentionQueueDrawer";
import { DashcamHeader, DashcamToolRail } from "./dashcam/DashcamHeader";
import { setAudioLevel } from "./lib/audioLevelStore";
import { getContextPalette } from "./lib/contextColor";
import { formatShortTime, useTransientFlag } from "./lib/hooks";
import {
  DEFAULT_ASK_SEND_KEYWORD,
  formatQuotedKeywordOptions,
  parseSendKeywordOptions,
} from "./lib/sendKeywords";
import {
  cardMatchesFocusedContext,
  computeCompactHudMetrics,
  formatContextChipParts,
  isReadingAppName,
  mergeFocusedWindowUpdate,
  resolveDistinctSubContext,
  shouldHideCardContextBadge,
} from "./lib/hudSurface";
import {
  POSITIVE_FEEDBACK_TAG,
  POST_SUBMIT_QUICK_FEEDBACK_OPTIONS,
  formatFeedbackTagLabel,
  type DictationFeedbackTag,
} from "./lib/dictationFeedback";
import { DEFAULT_DASHCAM_SETTINGS } from "./lib/defaultSettings";
import { api } from "./lib/ipc";
import { getMcpAwarenessSuggestion } from "./lib/mcpDetection";
import { useAmbientMorphingHud } from "./lib/useAmbientMorphingHud";
import type { SettingsTabKey } from "./settings/settingsIndex";
import { detectIsMac, formatHotkey } from "./lib/platform";
import { PermissionsBanner } from "./settings/PermissionsBanner";
import { PromptBar } from "./tools/PromptBar";
import { Keycap } from "./components/Keycap";
import { RecordingConsentModal } from "./components/RecordingConsentModal";
import type { ActiveTranscriptInspect } from "./tools/TranscriptInspector";
import type {
  ActiveWindowInfo,
  AgentTargetKind,
  AlwaysOnVoiceStatus,
  AppSettings,
  AttentionQueueSnapshot,
  CallInspectLens,
  ContextOverride,
  ContextSnapshot,
  DashcamStatus,
  DevFlagCaptureState,
  DevPreviewScenario,
  DiscoveredSession,
  FlaggedExcerpt,
  HudCard,
  HudCardAction,
  HudWindowSizePreset,
  McpClientStatus,
  PermissionStatus,
  RecordAssistMode,
  SavedDashcamClip,
  SavedTranscriptSummary,
  SecretKeyStatus,
  ToolOverrides,
  ToolRouteState,
  TranscriptSegment,
  TranscriptSessionSummary,
  VoiceState,
} from "./types";

const LazySettingsDrawer = lazy(() => import("./settings/SettingsDrawer"));
const LazyTranscriptDrawer = lazy(() =>
  import("./tools/TranscriptDrawer").then((m) => ({
    default: m.TranscriptDrawer,
  }))
);
const LazyWelcomeFlow = lazy(() =>
  import("./components/WelcomeFlow").then((m) => ({
    default: m.WelcomeFlow,
  }))
);
const LazyAmbientInsightCard = lazy(() =>
  import("./components/AmbientInsightCard").then((m) => ({
    default: m.AmbientInsightCard,
  }))
);
const LazyAmbientSuggestionStrip = lazy(() =>
  import("./components/AmbientInsightCard").then((m) => ({
    default: m.AmbientSuggestionStrip,
  }))
);
const LazyTranscriptInspector = lazy(
  () => import("./tools/TranscriptInspector")
);
const LazyScreenPreviewPanel = lazy(
  () => import("./dashcam/ScreenPreviewPanel")
);

function isSameToolRoute(
  a: ToolRouteState | null,
  b: ToolRouteState | null
): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.scenario === b.scenario &&
    a.dictateReady === b.dictateReady &&
    a.transcriptRecommended === b.transcriptRecommended &&
    a.meetingMicRecommended === b.meetingMicRecommended &&
    a.briefReady === b.briefReady &&
    a.voiceHotkeyAction === b.voiceHotkeyAction &&
    a.reason === b.reason
  );
}

const PAGE_LOOKING_AT_PROMPT = "What am I looking at on this page?";
const QUICK_PROMPTS = [
  "Explain screen",
  "Spot bugs",
  "Summarize",
  "What can Bugle do?",
] as const;
const READING_QUICK_PROMPTS = [
  PAGE_LOOKING_AT_PROMPT,
  "Summarize this page",
  "Key takeaways",
] as const;
const MAX_INSPECT_CARDS = 50;

function isErrorMessage(text?: string | null): boolean {
  if (!text) return false;
  return /^(failed|error|call audio failed|deep dive failed|mic unavailable|preview failed|screenshot failed|ask failed)/i.test(
    text
  );
}

export default function App() {
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [permissions, setPermissions] = useState<PermissionStatus | null>(null);
  const [permissionsDismissed, setPermissionsDismissed] = useState(false);
  const [secretStatus, setSecretStatus] = useState<SecretKeyStatus>({
    openai: false,
    anthropic: false,
    gemini: false,
    deepgram: false,
    openaiCompatible: false,
  });
  const [cards, setCards] = useState<HudCard[]>([]);
  const [latestSnapshot, setLatestSnapshot] = useState<ContextSnapshot | null>(
    null
  );
  const [focusedWindow, setFocusedWindow] = useState<ActiveWindowInfo | null>(
    null
  );
  const [focusedWindowRedacted, setFocusedWindowRedacted] = useState(false);
  const [focusedWindowRedactionReason, setFocusedWindowRedactionReason] =
    useState<string | null>(null);
  const [feedContextFilter, setFeedContextFilter] = useState<"all" | "current">(
    "all"
  );
  const [sessions, setSessions] = useState<DiscoveredSession[]>([]);
  const [mcpEndpoint, setMcpEndpoint] = useState("http://127.0.0.1:38421/mcp");
  const [mcpTokenPath, setMcpTokenPath] = useState("");
  const [systemAudioBackend, setSystemAudioBackend] = useState("");

  const [voiceState, setVoiceState] = useState<VoiceState>("idle");
  const [voiceMessage, setVoiceMessage] = useState<string | null>(null);
  const [alwaysOnVoice, setAlwaysOnVoice] = useState<AlwaysOnVoiceStatus | null>(
    null
  );
  const [attentionQueue, setAttentionQueue] = useState<AttentionQueueSnapshot>({
    items: [],
    totalCount: 0,
    snoozedCount: 0,
    activeWatches: 0,
    flowAutoAdvance: true,
  });
  const [attentionOpen, setAttentionOpen] = useState(false);
  const attentionOpenRef = useRef(attentionOpen);
  attentionOpenRef.current = attentionOpen;
  const [hudWindowFocused, setHudWindowFocused] = useState(() =>
    typeof document !== "undefined" ? document.hasFocus() : false
  );
  useEffect(() => {
    const onFocus = () => setHudWindowFocused(true);
    const onBlur = () => setHudWindowFocused(false);
    window.addEventListener("focus", onFocus);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("focus", onFocus);
      window.removeEventListener("blur", onBlur);
    };
  }, []);
  const [pausedForPrivacy, setPausedForPrivacy] = useState(false);

  const [callActive, setCallActive] = useState(false);
  const [callPaused, setCallPaused] = useState(false);
  const [callMicActive, setCallMicActive] = useState(false);
  const [callAutoAnswer, setCallAutoAnswer] = useState(false);
  const [callMessage, setCallMessage] = useState<string | null>(null);
  const [dashcamStatus, setDashcamStatus] = useState<DashcamStatus | null>(null);
  const [toolRoute, setToolRoute] = useState<ToolRouteState | null>(null);
  const [toolOverrides, setToolOverrides] = useState<ToolOverrides>({});
  const toolOverridesRef = useRef<ToolOverrides>(toolOverrides);
  toolOverridesRef.current = toolOverrides;
  const [lastSavedClip, setLastSavedClip] = useState<SavedDashcamClip | null>(
    null
  );
  const [transcripts, setTranscripts] = useState<TranscriptSegment[]>([]);
  const [activeTranscriptSession, setActiveTranscriptSession] =
    useState<TranscriptSessionSummary | null>(null);
  const [activeResumeMarkersMs, setActiveResumeMarkersMs] = useState<number[]>(
    []
  );
  const [transcriptSessionVersion, setTranscriptSessionVersion] = useState(0);
  const [flaggedExcerpts, setFlaggedExcerpts] = useState<FlaggedExcerpt[]>([]);
  const flaggedExcerptsRef = useRef<FlaggedExcerpt[]>([]);
  useEffect(() => {
    flaggedExcerptsRef.current = flaggedExcerpts;
  }, [flaggedExcerpts]);
  const [callInterim, setCallInterim] = useState<{
    system: string;
    systemAt: number;
    user: string;
    userAt: number;
  }>({ system: "", systemAt: 0, user: "", userAt: 0 });
  const [callLatencyMs, setCallLatencyMs] = useState<number | null>(null);
  const [lastSavedRecording, setLastSavedRecording] =
    useState<SavedTranscriptSummary | null>(null);
  const [inspectCards, setInspectCards] = useState<Record<string, HudCard>>({});
  const [validInspectCardIds, setValidInspectCardIds] = useState<Set<string>>(
    () => new Set()
  );
  const [inspectCache, setInspectCache] = useState<Record<string, string>>({});
  const [activeInspect, setActiveInspect] =
    useState<ActiveTranscriptInspect | null>(null);

  const [compact, setCompact] = useState(false);
  const compactRef = useRef(false);
  compactRef.current = compact;
  const markManualCompactOverrideRef = useRef<() => void>(() => {});
  const [autoFlagCardId, setAutoFlagCardId] = useState<string | null>(null);
  const [compactLiveText, setCompactLiveText] = useState("");
  const [compactDictationLinger, setCompactDictationLinger] = useState<
    string | null
  >(null);
  const [recentSubmittedFeedback, setRecentSubmittedFeedback] = useState<{
    cardId: string;
    expandedDown?: boolean;
    savedTag?: string | null;
  } | null>(null);
  const [showSettings, setShowSettings] = useState(false);
  const [settingsInitialTab, setSettingsInitialTab] =
    useState<SettingsTabKey>("dashcam");
  const [settingsInitialSettingId, setSettingsInitialSettingId] = useState<
    string | null
  >(null);
  const [settingsJumpNonce, setSettingsJumpNonce] = useState(0);
  const [activeDevPreview, setActiveDevPreview] =
    useState<DevPreviewScenario | null>(null);
  const activeDevPreviewRef = useRef<DevPreviewScenario | null>(null);
  activeDevPreviewRef.current = activeDevPreview;
  const [showPreview, setShowPreview] = useState(false);
  const [showShortcutHints, setShowShortcutHints] = useState(false);
  const [mcpClients, setMcpClients] = useState<McpClientStatus[]>([]);
  const [wiringMcpClientId, setWiringMcpClientId] = useState<string | null>(null);
  const [dismissedMcpIds, setDismissedMcpIds] = useState<Set<string>>(() => {
    try {
      const raw = window.localStorage.getItem("computerHud.dismissedMcpBannerIds");
      if (!raw) return new Set();
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed)
        ? new Set(parsed.filter((v): v is string => typeof v === "string"))
        : new Set();
    } catch {
      return new Set();
    }
  });
  const [altHeld, setAltHeld] = useState(false);
  const [refreshingPreview, setRefreshingPreview] = useState(false);
  const [copiedAll, triggerCopiedAll] = useTransientFlag(1600);
  const [ttsSpeakingCardId, setTtsSpeakingCardId] = useState<string | null>(null);
  const [compactFlagSaved, triggerCompactFlagSaved] = useTransientFlag(1600);
  const [toast, setToast] = useState<string | null>(null);
  const [autoNextToast, setAutoNextToast] = useState<{
    title: string;
    appLabel: string | null;
  } | null>(null);
  const [availableUpdate, setAvailableUpdate] = useState<{
    version: string;
    channel: string;
  } | null>(null);
  const [dismissedUpdateVersion, setDismissedUpdateVersion] = useState<string | null>(null);
  const [devFlagCapture, setDevFlagCapture] =
    useState<DevFlagCaptureState | null>(null);
  const [voiceFlagTypedNote, setVoiceFlagTypedNote] = useState("");

  const toastTimer = useRef<number | null>(null);
  const autoNextToastTimer = useRef<number | null>(null);
  const compactLingerTimerRef = useRef<number | null>(null);
  const compactLastLiveTextRef = useRef<string>("");
  const compactLiveScrollRef = useRef<HTMLDivElement | null>(null);
  const prevVoiceEventStateRef = useRef<VoiceState>("idle");
  const voiceStateRef = useRef<VoiceState>("idle");
  const voiceBusyRef = useRef(false);
  const callActiveRef = useRef(false);
  const callPausedRef = useRef(false);
  const callToggleReqIdRef = useRef(0);
  const callToggleInFlightRef = useRef(false);
  const lastVoiceListenEndRef = useRef<number>(0);
  const modeReqIdRef = useRef(0);
  const inspectReqIdRef = useRef(0);
  const settingsRef = useRef<AppSettings | null>(null);
  const focusedWindowRef = useRef<ActiveWindowInfo | null>(null);
  focusedWindowRef.current = focusedWindow;
  const isMacPlatform = detectIsMac(permissions?.platform);
  const isMacPlatformRef = useRef<boolean>(isMacPlatform);
  const focusedWindowRedactedRef = useRef(false);
  const activeInspectRef = useRef<ActiveTranscriptInspect | null>(null);
  const inspectCardsRef = useRef<Record<string, HudCard>>({});
  const inspectCardOrderRef = useRef<string[]>([]);
  const inspectCacheRef = useRef<Record<string, string>>({});
  const showShortcutHintsRef = useRef(false);
  showShortcutHintsRef.current = showShortcutHints;
  const showSettingsRef = useRef(false);
  showSettingsRef.current = showSettings;
  const prevShowSettingsRef = useRef(false);
  const showPreviewRef = useRef(false);
  showPreviewRef.current = showPreview;
  const shortcutsExpandedFromCompactRef = useRef(false);
  const toggleShortcutHintsRef = useRef<() => void>(() => {});
  const toggleTranscriptToolRef = useRef<() => void>(() => {});
  const toggleAttentionToolRef = useRef<() => void>(() => {});
  const hudLocalShortcutsRef = useRef<{
    isStreaming: boolean;
    hasVisibleCards: boolean;
    canToggleVoiceAction: boolean;
    leaderRawShortcut: string;
    onCancelStream: () => void;
    onToggleDashcamPause: () => void;
    onSaveClip: () => void;
    onTogglePreview: () => void;
    onToggleCompact: () => void;
    onToggleVoiceAction: () => void;
    onCopyBrief: () => void;
    onCopyLogs: () => void;
    onClearLogs: () => void;
    onNextAttentionItem: () => void;
    onToggleAutoNext: () => void;
    onToggleVoiceMuteOrPtt: () => void;
    onToggleAttentionQueue: () => void;
    onToggleTranscript: () => void;
    onToggleStealth: () => void;
  } | null>(null);

  // Batch high-frequency `cardTokenDelta` IPC events into one React commit per animation frame.
  const pendingDeltasRef = useRef<Map<string, string>>(new Map());
  const deltaRafRef = useRef<number | null>(null);

  useEffect(() => {
    settingsRef.current = settings;
  }, [settings]);

  useEffect(() => {
    return api.initWindowPositionPersistence?.(() => compactRef.current);
  }, []);

  useEffect(() => {
    isMacPlatformRef.current = isMacPlatform;
  }, [isMacPlatform]);

  useEffect(() => {
    focusedWindowRedactedRef.current = focusedWindowRedacted;
  }, [focusedWindowRedacted]);

  useEffect(() => {
    callActiveRef.current = callActive;
  }, [callActive]);

  useEffect(() => {
    callPausedRef.current = callPaused;
  }, [callPaused]);

  useEffect(() => {
    activeInspectRef.current = activeInspect;
  }, [activeInspect]);

  useEffect(() => {
    inspectCardsRef.current = inspectCards;
  }, [inspectCards]);

  useEffect(() => {
    inspectCacheRef.current = inspectCache;
  }, [inspectCache]);

  useEffect(() => {
    const wasOpen = prevShowSettingsRef.current;
    prevShowSettingsRef.current = showSettings;
    if (wasOpen && !showSettings) {
      setSettingsInitialTab(
        activeDevPreviewRef.current ? "developer" : "dashcam"
      );
      void api
        .getMcpClientsStatus()
        .then((clients) => {
          if (Array.isArray(clients)) {
            setMcpClients(clients);
          }
        })
        .catch(() => {});
    }
  }, [showSettings]);

  useEffect(() => {
    if (voiceState === "listening" || voiceStateRef.current === "listening") {
      lastVoiceListenEndRef.current = Date.now();
    }
    voiceStateRef.current = voiceState;
    if (voiceState === "listening") {
      // Avoid layout shift from Alt-held shortcut strip while PTT (⌥Space) is held.
      setAltHeld(false);
    }
  }, [voiceState]);

  useEffect(() => {
    return () => {
      if (toastTimer.current !== null) {
        window.clearTimeout(toastTimer.current);
      }
      if (autoNextToastTimer.current !== null) {
        window.clearTimeout(autoNextToastTimer.current);
      }
      if (compactLingerTimerRef.current !== null) {
        window.clearTimeout(compactLingerTimerRef.current);
      }
      if (deltaRafRef.current !== null) {
        window.cancelAnimationFrame(deltaRafRef.current);
      }
    };
  }, []);

  // Prevent leaked Space keydown/keyup from Push-to-Talk (⌥Space) from accidentally
  // clicking a focused toolbar button (like Code/Call) when Alt is released before Space.
  useEffect(() => {
    const swallowLeakedPttSpace = (e: KeyboardEvent) => {
      if (e.code !== "Space") return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      const isTextInput =
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        Boolean(target?.isContentEditable);
      if (isTextInput) return;

      const recentlyListening =
        voiceStateRef.current === "listening" ||
        Date.now() - lastVoiceListenEndRef.current < 500;
      if (e.altKey || recentlyListening) {
        e.preventDefault();
        e.stopPropagation();
      }
    };

    window.addEventListener("keydown", swallowLeakedPttSpace, true);
    window.addEventListener("keyup", swallowLeakedPttSpace, true);
    return () => {
      window.removeEventListener("keydown", swallowLeakedPttSpace, true);
      window.removeEventListener("keyup", swallowLeakedPttSpace, true);
    };
  }, []);

  const notify = useCallback((msg: string, durationMs = 2600) => {
    setToast(msg);
    if (toastTimer.current !== null) {
      window.clearTimeout(toastTimer.current);
    }
    toastTimer.current = window.setTimeout(() => {
      toastTimer.current = null;
      setToast(null);
    }, durationMs);
  }, []);

  const dismissAutoNextToast = useCallback(() => {
    if (autoNextToastTimer.current !== null) {
      window.clearTimeout(autoNextToastTimer.current);
      autoNextToastTimer.current = null;
    }
    setAutoNextToast(null);
  }, []);

  const showAutoNextToast = useCallback(
    (title: string, appLabel: string | null, durationMs = 7000) => {
      setAutoNextToast({ title, appLabel });
      if (autoNextToastTimer.current !== null) {
        window.clearTimeout(autoNextToastTimer.current);
      }
      autoNextToastTimer.current = window.setTimeout(() => {
        autoNextToastTimer.current = null;
        setAutoNextToast(null);
      }, durationMs);
    },
    []
  );

  const updateToolRoute = useCallback((route: ToolRouteState | null) => {
    setToolRoute((prev) => (isSameToolRoute(prev, route) ? prev : route));
  }, []);

  const refreshToolRoute = useCallback(async () => {
    try {
      const route = await api.getToolRouteState();
      if (route) {
        updateToolRoute(route);
      }
    } catch {
      // Ignore outside Tauri runtime or when mocked tests omit getToolRouteState
    }
  }, [updateToolRoute]);

  const refreshSessions = useCallback(async () => {
    try {
      const list = await api.discoverSessions();
      setSessions(list);
    } catch {
      // Ignore outside Tauri runtime
    }
  }, []);

  const refreshPermissions = useCallback(async () => {
    try {
      const perms = await api.getPermissions();
      setPermissions((prev) =>
        prev &&
        prev.screenRecording === perms.screenRecording &&
        prev.accessibility === perms.accessibility &&
        prev.microphone === perms.microphone &&
        prev.platform === perms.platform
          ? prev
          : perms
      );
    } catch {
      // Ignore outside Tauri runtime
    }
  }, []);

  const handleCapturePreview = useCallback(
    async (expandPanel = true) => {
      setRefreshingPreview(true);
      try {
        const snap = await api.capturePreviewNow();
        setLatestSnapshot(snap);
        setPausedForPrivacy(snap.redacted);
        if (expandPanel) {
          setShowPreview(true);
        }
      } catch (err) {
        notify(`Preview failed: ${String(err)}`);
      } finally {
        setRefreshingPreview(false);
      }
    },
    [notify]
  );

  const handleCloseInspect = useCallback(() => {
    const current = activeInspectRef.current;
    const cardStatus = current?.cardId
      ? inspectCardsRef.current[current.cardId]?.status
      : undefined;
    if (
      current &&
      !current.error &&
      (!current.cardId || !cardStatus || cardStatus === "streaming")
    ) {
      void api.cancelCallInspect().catch(() => {});
    }
    inspectReqIdRef.current += 1;
    setActiveInspect(null);
  }, []);

  // Centralized Escape priority (Shortcut Hints > Settings > Deep-Dive Inspector > Screen Preview)
  // and peek Orca-style shortcut badges while holding Option (Alt) outside PTT.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && e.key === ",") {
        e.preventDefault();
        const nextOpen = !showSettingsRef.current;
        if (nextOpen) {
          shortcutsExpandedFromCompactRef.current = false;
          showShortcutHintsRef.current = false;
          setShowShortcutHints(false);
          if (activeDevPreviewRef.current) {
            setSettingsInitialTab("developer");
            setSettingsInitialSettingId("dev-preview-triggers");
            setSettingsJumpNonce((n) => n + 1);
          }
          if (compactRef.current) {
            markManualCompactOverrideRef.current();
            compactRef.current = false;
            setCompact(false);
            void api.setCompactMode(false).catch(() => {});
          }
        }
        showSettingsRef.current = nextOpen;
        setShowSettings(nextOpen);
        return;
      }
      if (e.key === "Escape" && !e.defaultPrevented) {
        if (showShortcutHintsRef.current) {
          e.preventDefault();
          showShortcutHintsRef.current = false;
          setShowShortcutHints(false);
          if (shortcutsExpandedFromCompactRef.current) {
            shortcutsExpandedFromCompactRef.current = false;
            compactRef.current = true;
            setCompact(true);
          }
        } else if (showSettingsRef.current) {
          e.preventDefault();
          setShowSettings(false);
        } else if (activeInspectRef.current) {
          e.preventDefault();
          handleCloseInspect();
        } else if (showPreviewRef.current) {
          e.preventDefault();
          setShowPreview(false);
        } else if (hudLocalShortcutsRef.current?.isStreaming) {
          e.preventDefault();
          hudLocalShortcutsRef.current.onCancelStream();
        } else {
          e.preventDefault();
          const active = document.activeElement as HTMLElement | null;
          if (
            active &&
            active !== document.body &&
            typeof active.blur === "function"
          ) {
            active.blur();
          }
          void api.returnFocusToPreviousApp().catch(() => {});
        }
        return;
      }
      // Leader-Key single-letter mode: while the Shortcut Palette (⌥S) is open, pressing a bare
      // letter runs the action immediately and dismisses the palette cleanly.
      if (
        showShortcutHintsRef.current &&
        !showSettingsRef.current &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey &&
        !e.shiftKey &&
        !e.repeat
      ) {
        const target = e.target as HTMLElement | null;
        const tag = target?.tagName;
        const isEditable =
          tag === "INPUT" ||
          tag === "TEXTAREA" ||
          tag === "SELECT" ||
          Boolean(target?.isContentEditable);
        const actions = hudLocalShortcutsRef.current;
        if (!isEditable && actions) {
          const closeLeader = (restoreCompactIfExpanded: boolean) => {
            showShortcutHintsRef.current = false;
            setShowShortcutHints(false);
            if (
              restoreCompactIfExpanded &&
              shortcutsExpandedFromCompactRef.current
            ) {
              shortcutsExpandedFromCompactRef.current = false;
              compactRef.current = true;
              setCompact(true);
            } else {
              shortcutsExpandedFromCompactRef.current = false;
            }
          };
          const recordLeader = (actionId: string, keyLabel: string) => {
            const leaderPrefix = actions.leaderRawShortcut || "Alt+S";
            void api
              .recordShortcutUsage?.(
                actionId,
                "leader_key",
                `${leaderPrefix} -> ${keyLabel}`
              )
              ?.catch(() => {});
          };
          switch (e.code) {
            case "KeyN":
              e.preventDefault();
              recordLeader("next_attention_item", "N");
              closeLeader(true);
              actions.onNextAttentionItem();
              return;
            case "KeyA":
              e.preventDefault();
              recordLeader("toggle_auto_next", "A");
              closeLeader(true);
              actions.onToggleAutoNext();
              return;
            case "KeyM":
              e.preventDefault();
              recordLeader("voice_mute_or_ptt", "M");
              closeLeader(true);
              actions.onToggleVoiceMuteOrPtt();
              return;
            case "KeyQ":
              e.preventDefault();
              recordLeader("toggle_queue", "Q");
              closeLeader(false);
              actions.onToggleAttentionQueue();
              return;
            case "KeyT":
              e.preventDefault();
              recordLeader("mode_call", "T");
              closeLeader(false);
              actions.onToggleTranscript();
              return;
            case "KeyP":
              e.preventDefault();
              recordLeader("pause_dashcam", "P");
              closeLeader(true);
              actions.onToggleDashcamPause();
              return;
            case "KeyB":
              e.preventDefault();
              recordLeader("save_clip", "B");
              closeLeader(true);
              actions.onSaveClip();
              return;
            case "KeyV":
              e.preventDefault();
              recordLeader("toggle_preview", "V");
              closeLeader(false);
              actions.onTogglePreview();
              return;
            case "KeyG":
              e.preventDefault();
              recordLeader("toggle_stealth", "G");
              closeLeader(true);
              actions.onToggleStealth();
              return;
            case "KeyC":
              e.preventDefault();
              recordLeader("toggle_compact", "C");
              closeLeader(false);
              actions.onToggleCompact();
              return;
            case "KeyL":
              e.preventDefault();
              recordLeader("copy_brief", "L");
              closeLeader(true);
              actions.onCopyBrief();
              return;
          }
        }
      }
      // Window-local Option/Alt+<letter> HUD action shortcuts (uses e.code so macOS Option symbols work).
      if (
        e.altKey &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.shiftKey &&
        !e.repeat &&
        !showSettingsRef.current
      ) {
        const target = e.target as HTMLElement | null;
        const tag = target?.tagName;
        const isEditable =
          tag === "INPUT" ||
          tag === "TEXTAREA" ||
          tag === "SELECT" ||
          Boolean(target?.isContentEditable);
        const actions = hudLocalShortcutsRef.current;
        if (!isEditable && actions) {
          const recordLocal = (actionId: string, keyLabel: string) => {
            void api
              .recordShortcutUsage?.(actionId, "hud_local", `Alt+${keyLabel}`)
              ?.catch(() => {});
          };
          switch (e.code) {
            case "KeyP":
              e.preventDefault();
              recordLocal("pause_dashcam", "P");
              actions.onToggleDashcamPause();
              return;
            case "KeyB":
              e.preventDefault();
              recordLocal("save_clip", "B");
              actions.onSaveClip();
              return;
            case "KeyV":
              e.preventDefault();
              recordLocal("toggle_preview", "V");
              actions.onTogglePreview();
              return;
            case "KeyC":
              e.preventDefault();
              recordLocal("toggle_compact", "C");
              actions.onToggleCompact();
              return;
            case "KeyT":
              if (actions.canToggleVoiceAction) {
                e.preventDefault();
                recordLocal("toggle_voice_action", "T");
                actions.onToggleVoiceAction();
                return;
              }
              break;
            case "KeyL":
              e.preventDefault();
              recordLocal("copy_brief", "L");
              actions.onCopyBrief();
              return;
            case "KeyY":
              if (actions.hasVisibleCards) {
                e.preventDefault();
                recordLocal("copy_logs", "Y");
                actions.onCopyLogs();
                return;
              }
              break;
            case "KeyK":
              if (actions.hasVisibleCards) {
                e.preventDefault();
                recordLocal("clear_logs", "K");
                actions.onClearLogs();
                return;
              }
              break;
          }
        }
      }
      if (
        e.key === "Alt" &&
        !e.repeat &&
        !showSettingsRef.current &&
        voiceStateRef.current !== "listening"
      ) {
        const target = e.target as HTMLElement | null;
        const tag = target?.tagName;
        const isEditable =
          tag === "INPUT" ||
          tag === "TEXTAREA" ||
          tag === "SELECT" ||
          Boolean(target?.isContentEditable);
        if (!isEditable) {
          setAltHeld(true);
        }
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === "Alt") {
        setAltHeld(false);
      }
    };
    const onBlur = () => setAltHeld(false);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [handleCloseInspect]);

  // Re-check macOS permissions whenever returning to HUD (only if a permission is still missing)
  const permissionsRef = useRef(permissions);
  permissionsRef.current = permissions;
  useEffect(() => {
    const onFocus = () => {
      const p = permissionsRef.current;
      if (
        !p ||
        !p.accessibility ||
        !p.screenRecording ||
        !p.microphone
      ) {
        void refreshPermissions();
      }
    };
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [refreshPermissions]);

  // Gently poll permissions while any required macOS permission is missing so toggles in
  // System Settings update the banner (and resume deferred mic streams) automatically.
  const needsMacPermissions = Boolean(
    permissions &&
      permissions.platform === "macos" &&
      (!permissions.screenRecording ||
        !permissions.microphone ||
        !permissions.accessibility)
  );
  useEffect(() => {
    if (!needsMacPermissions) {
      return;
    }
    const id = window.setInterval(() => {
      void refreshPermissions();
    }, 2500);
    return () => window.clearInterval(id);
  }, [needsMacPermissions, refreshPermissions]);

  // Attach HUD event listener BEFORE fetching bootstrap state so zero startup events are lost.
  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;

    const flushPendingDeltas = () => {
      deltaRafRef.current = null;
      if (disposed || pendingDeltasRef.current.size === 0) return;
      const batch = pendingDeltasRef.current;
      pendingDeltasRef.current = new Map();

      setInspectCards((prev) => {
        let changed = false;
        let next = prev;
        for (const [cardId, delta] of batch) {
          const existing = prev[cardId];
          if (!existing) continue;
          if (!changed) {
            next = { ...prev };
            changed = true;
          }
          next[cardId] = { ...existing, markdown: existing.markdown + delta };
        }
        return changed ? next : prev;
      });

      setCards((prev) => {
        let changed = false;
        const next = prev.map((c) => {
          const delta = batch.get(c.id);
          if (!delta) return c;
          changed = true;
          return { ...c, markdown: c.markdown + delta };
        });
        return changed ? next : prev;
      });
    };

    const scheduleDeltaFlush = (cardId: string, delta: string) => {
      const prev = pendingDeltasRef.current.get(cardId);
      pendingDeltasRef.current.set(cardId, prev ? prev + delta : delta);
      if (deltaRafRef.current === null) {
        deltaRafRef.current = window.requestAnimationFrame(flushPendingDeltas);
      }
    };

    const init = async () => {
      try {
        const fn = await api.onHudEvent((evt) => {
          if (disposed) return;
          switch (evt.type) {
            case "contextChanged":
              setLatestSnapshot(evt.data);
              setPausedForPrivacy(evt.data.redacted);
              if (evt.data.window.appName || evt.data.window.windowTitle) {
                focusedWindowRedactedRef.current = evt.data.redacted;
                setFocusedWindow((prev) =>
                  evt.data.redacted
                    ? evt.data.window
                    : mergeFocusedWindowUpdate(prev, evt.data.window)
                );
                setFocusedWindowRedacted(evt.data.redacted);
                setFocusedWindowRedactionReason(
                  evt.data.redactionReason ?? null
                );
              }
              break;
            case "focusedWindowChanged":
              focusedWindowRedactedRef.current = evt.data.redacted;
              setFocusedWindow((prev) =>
                evt.data.redacted
                  ? evt.data.window
                  : mergeFocusedWindowUpdate(prev, evt.data.window)
              );
              setFocusedWindowRedacted(evt.data.redacted);
              setFocusedWindowRedactionReason(evt.data.redactionReason ?? null);
              setPausedForPrivacy(evt.data.redacted);
              void refreshToolRoute();
              break;
            case "voiceStateChanged": {
              const prevState = prevVoiceEventStateRef.current;
              prevVoiceEventStateRef.current = evt.data.state;
              setVoiceState(evt.data.state);
              setAudioLevel("voice", evt.data.level);
              if (evt.data.state === "listening" && prevState !== "listening") {
                if (compactLingerTimerRef.current !== null) {
                  window.clearTimeout(compactLingerTimerRef.current);
                  compactLingerTimerRef.current = null;
                }
                setCompactDictationLinger(null);
                compactLastLiveTextRef.current = "";
                setCompactLiveText("");
              } else if (
                evt.data.state === "idle" &&
                (prevState === "listening" || prevState === "transcribing")
              ) {
                const finalText = compactLastLiveTextRef.current.trim();
                if (finalText) {
                  setCompactDictationLinger(finalText);
                  if (compactLingerTimerRef.current !== null) {
                    window.clearTimeout(compactLingerTimerRef.current);
                  }
                  compactLingerTimerRef.current = window.setTimeout(() => {
                    compactLingerTimerRef.current = null;
                    setCompactDictationLinger(null);
                  }, 4500);
                }
              }
              if (typeof evt.data.message === "string") {
                setVoiceMessage(evt.data.message);
              } else if (evt.data.state === "idle") {
                setVoiceMessage(null);
              }
              break;
            }
            case "voiceTranscribed":
              if (evt.data.source === "pushToTalk" && evt.data.text.trim()) {
                const heard = evt.data.text.trim();
                compactLastLiveTextRef.current = heard;
                setCompactLiveText(heard);
                if (prevVoiceEventStateRef.current !== "listening") {
                  setCompactDictationLinger(heard);
                  if (compactLingerTimerRef.current !== null) {
                    window.clearTimeout(compactLingerTimerRef.current);
                  }
                  compactLingerTimerRef.current = window.setTimeout(() => {
                    compactLingerTimerRef.current = null;
                    setCompactDictationLinger(null);
                  }, 4500);
                }
              }
              if (evt.data.source !== "pushToTalk") {
                setTranscripts((prev) => {
                  if (prev.some((seg) => seg.id === evt.data.id)) {
                    return prev;
                  }
                  const combined = [...prev, evt.data];
                  return combined.length > 200 ? combined.slice(-200) : combined;
                });
              }
              setCallInterim((prev) =>
                evt.data.speaker === "system"
                  ? prev.system
                    ? { ...prev, system: "", systemAt: 0 }
                    : prev
                  : prev.user
                    ? { ...prev, user: "", userAt: 0 }
                    : prev
              );
              if (!callActiveRef.current && evt.data.source !== "systemAudio") {
                notify(`Heard: "${evt.data.text}"`);
              }
              break;
            case "callTranscriptInterim": {
              const now = Date.now();
              setCallInterim((prev) =>
                evt.data.speaker === "system"
                  ? prev.system === evt.data.text
                    ? prev
                    : {
                        ...prev,
                        system: evt.data.text,
                        systemAt: evt.data.text ? now : 0,
                      }
                  : prev.user === evt.data.text
                    ? prev
                    : {
                        ...prev,
                        user: evt.data.text,
                        userAt: evt.data.text ? now : 0,
                      }
              );
              if (
                evt.data.latencyMs !== undefined &&
                evt.data.latencyMs !== null
              ) {
                setCallLatencyMs(evt.data.latencyMs);
              }
              break;
            }
            case "speakerRenamed": {
              const { speakerId, label } = evt.data;
              setTranscripts((prev) =>
                prev.map((seg) =>
                  seg.speakerId === speakerId
                    ? { ...seg, speakerLabel: label }
                    : seg
                )
              );
              setFlaggedExcerpts((prev) =>
                prev.map((item) =>
                  item.speakerId === speakerId
                    ? { ...item, speakerLabel: label }
                    : item
                )
              );
              setActiveInspect((prev) =>
                prev && prev.speakerId === speakerId
                  ? { ...prev, speakerLabel: label }
                  : prev
              );
              break;
            }
            case "speakersMerged": {
              const { sourceId, targetId, targetLabel, targetColor } = evt.data;
              setTranscripts((prev) =>
                prev.map((seg) =>
                  seg.speakerId === sourceId
                    ? {
                        ...seg,
                        speakerId: targetId,
                        speakerLabel: targetLabel,
                        speakerColor: targetColor ?? seg.speakerColor,
                      }
                    : seg
                )
              );
              setFlaggedExcerpts((prev) =>
                prev.map((item) =>
                  item.speakerId === sourceId
                    ? {
                        ...item,
                        speakerId: targetId,
                        speakerLabel: targetLabel,
                        speakerColor: targetColor ?? item.speakerColor,
                      }
                    : item
                )
              );
              setActiveInspect((prev) =>
                prev && prev.speakerId === sourceId
                  ? {
                      ...prev,
                      speakerId: targetId,
                      speakerLabel: targetLabel,
                      speakerColor: targetColor ?? prev.speakerColor,
                    }
                  : prev
              );
              break;
            }
            case "transcriptSessionChanged": {
              const {
                kind,
                activeSession,
                sealedSession,
                liveSegments,
                resumeMarkersMs,
              } = evt.data;
              setTranscriptSessionVersion((v) => v + 1);
              if (activeSession !== undefined) {
                setActiveTranscriptSession(activeSession ?? null);
              }
              if (resumeMarkersMs !== undefined && resumeMarkersMs !== null) {
                setActiveResumeMarkersMs(resumeMarkersMs);
              }
              if (liveSegments !== undefined && liveSegments !== null) {
                setTranscripts(liveSegments.slice(-200));
                if (kind === "started" || kind === "sealed") {
                  setFlaggedExcerpts([]);
                  setActiveInspect(null);
                  setInspectCache({});
                }
              }
              if (kind === "resumed" && activeSession && liveSegments) {
                notify(`Resumed "${activeSession.title}"`);
              } else if (kind === "started" && sealedSession && activeSession) {
                notify(
                  `Saved "${sealedSession.title}" · Started "${activeSession.title}"`
                );
              }
              break;
            }
            case "callStateChanged": {
              const wasActive = callActiveRef.current;
              const wasPaused = callPausedRef.current;
              const nextPaused = Boolean(evt.data.paused);
              callActiveRef.current = evt.data.active;
              callPausedRef.current = nextPaused;
              setCallActive(evt.data.active);
              setCallPaused(nextPaused);
              setCallMicActive(evt.data.micActive);
              setCallAutoAnswer(evt.data.autoAnswer);
              setAudioLevel("call", nextPaused ? 0 : evt.data.level);
              if (nextPaused && !wasPaused) {
                setCallInterim((prev) =>
                  prev.system || prev.user
                    ? { system: "", systemAt: 0, user: "", userAt: 0 }
                    : prev
                );
                setCallLatencyMs(null);
              }
              if (!evt.data.active) {
                // Only clear live interim/latency/inspector on an actual active->inactive
                // transition. When Dashcam background system audio is streaming while
                // `call_mode_active` is false, the 100ms audio-level poller emits
                // `callStateChanged { active: false, level }` continuously; clearing
                // `callInterim` on those ticks wiped the live caption 5-10x/sec and
                // bounced the transcript viewport up and down.
                if (wasActive) {
                  inspectReqIdRef.current += 1;
                  setCallInterim((prev) =>
                    prev.system || prev.user
                      ? { system: "", systemAt: 0, user: "", userAt: 0 }
                      : prev
                  );
                  setCallLatencyMs(null);
                  setActiveInspect(null);
                }
                if (
                  typeof evt.data.message === "string" &&
                  /fail|error|denied|permission/i.test(evt.data.message)
                ) {
                  notify(evt.data.message, 7000);
                }
              } else if (!evt.data.micActive) {
                setCallInterim((prev) =>
                  prev.user ? { ...prev, user: "", userAt: 0 } : prev
                );
              }
              if (typeof evt.data.message === "string") {
                setCallMessage(evt.data.message);
              } else if (!evt.data.active && wasActive) {
                setCallMessage(null);
              }
              break;
            }
            case "triggerFired":
              notify(`Trigger: ${evt.data.ruleName}`);
              break;
            case "cardUpserted":
              // Drop any stale buffered token deltas for this card since upsert carries authoritative markdown.
              pendingDeltasRef.current.delete(evt.data.id);
              if (evt.data.source.startsWith("call-inspect:")) {
                const order = inspectCardOrderRef.current;
                if (!order.includes(evt.data.id)) {
                  order.push(evt.data.id);
                }
                const evictedIds = new Set<string>();
                if (order.length > MAX_INSPECT_CARDS) {
                  const keepId = activeInspectRef.current?.cardId;
                  for (
                    let i = 0;
                    i < order.length &&
                    order.length - evictedIds.size > MAX_INSPECT_CARDS;
                    i++
                  ) {
                    const k = order[i];
                    if (k !== evt.data.id && k !== keepId) {
                      evictedIds.add(k);
                    }
                  }
                  if (evictedIds.size > 0) {
                    inspectCardOrderRef.current = order.filter(
                      (k) => !evictedIds.has(k)
                    );
                  }
                }
                const isDoneNonEmpty =
                  evt.data.status === "done" &&
                  evt.data.markdown.trim().length > 0;
                setInspectCards((prev) => {
                  const next = { ...prev, [evt.data.id]: evt.data };
                  for (const k of evictedIds) {
                    delete next[k];
                  }
                  return next;
                });
                setValidInspectCardIds((prev) => {
                  let changed = false;
                  const hasSelf = prev.has(evt.data.id);
                  if (isDoneNonEmpty !== hasSelf) {
                    changed = true;
                  }
                  if (!changed && evictedIds.size > 0) {
                    for (const k of evictedIds) {
                      if (prev.has(k)) {
                        changed = true;
                        break;
                      }
                    }
                  }
                  if (!changed) return prev;
                  const next = new Set(prev);
                  for (const k of evictedIds) {
                    next.delete(k);
                  }
                  if (isDoneNonEmpty) {
                    next.add(evt.data.id);
                  } else {
                    next.delete(evt.data.id);
                  }
                  return next;
                });
                if (evictedIds.size > 0) {
                  setInspectCache((prev) => {
                    let changed = false;
                    const next: Record<string, string> = {};
                    for (const [k, cid] of Object.entries(prev)) {
                      if (evictedIds.has(cid)) {
                        changed = true;
                      } else {
                        next[k] = cid;
                      }
                    }
                    return changed ? next : prev;
                  });
                }
              } else {
                if (
                  evt.data.source === "live-dictation" ||
                  evt.data.source === "ask-listening"
                ) {
                  const liveText = evt.data.markdown.trim();
                  const isListening = prevVoiceEventStateRef.current === "listening";
                  if (!isListening || evt.data.status === "streaming") {
                    compactLastLiveTextRef.current = liveText;
                    setCompactLiveText(liveText);
                  }
                  if (
                    evt.data.source === "live-dictation" &&
                    evt.data.status === "done" &&
                    liveText &&
                    !isListening
                  ) {
                    setCompactDictationLinger(liveText);
                    if (compactLingerTimerRef.current !== null) {
                      window.clearTimeout(compactLingerTimerRef.current);
                    }
                    compactLingerTimerRef.current = window.setTimeout(() => {
                      compactLingerTimerRef.current = null;
                      setCompactDictationLinger(null);
                    }, 2500);
                  }
                  const submitStatus = evt.data.metadata?.autoSendStatus;
                  const wasSubmitted =
                    submitStatus === "sent" || submitStatus === "accelerated";
                  if (
                    evt.data.source === "live-dictation" &&
                    evt.data.status === "done" &&
                    wasSubmitted &&
                    liveText &&
                    !evt.data.metadata?.dictationFlaggedPath
                  ) {
                    setRecentSubmittedFeedback((prev) =>
                      prev?.cardId === evt.data.id && prev.savedTag
                        ? prev
                        : { cardId: evt.data.id, savedTag: null }
                    );
                  } else if (
                    evt.data.status === "streaming" &&
                    liveText.length > 0
                  ) {
                    setRecentSubmittedFeedback((prev) => {
                      if (!prev || prev.cardId === evt.data.id) return prev;
                      return null;
                    });
                  }
                }
                setCards((prev) => {
                  const idx = prev.findIndex((c) => c.id === evt.data.id);
                  if (idx >= 0) {
                    const next = [...prev];
                    next[idx] = evt.data;
                    return next;
                  }
                  if (
                    evt.data.source === "context-switch" &&
                    prev.length > 0 &&
                    (prev[0].source === "live-dictation" ||
                      prev[0].source === "ask-listening") &&
                    prev[0].status === "streaming" &&
                    prev[0].metadata?.contextKey === evt.data.metadata?.contextKey
                  ) {
                    return [prev[0], evt.data, ...prev.slice(1)].slice(0, 40);
                  }
                  return [evt.data, ...prev].slice(0, 40);
                });
              }
              break;
            case "cardTokenDelta":
              scheduleDeltaFlush(evt.data.cardId, evt.data.delta);
              break;
            case "cardDismissed":
              pendingDeltasRef.current.delete(evt.data.cardId);
              inspectCardOrderRef.current = inspectCardOrderRef.current.filter(
                (id) => id !== evt.data.cardId
              );
              setInspectCards((prev) => {
                if (!prev[evt.data.cardId]) return prev;
                const next = { ...prev };
                delete next[evt.data.cardId];
                return next;
              });
              setValidInspectCardIds((prev) => {
                if (!prev.has(evt.data.cardId)) return prev;
                const next = new Set(prev);
                next.delete(evt.data.cardId);
                return next;
              });
              setInspectCache((prev) => {
                let changed = false;
                const next: Record<string, string> = {};
                for (const [k, cid] of Object.entries(prev)) {
                  if (cid === evt.data.cardId) {
                    changed = true;
                  } else {
                    next[k] = cid;
                  }
                }
                return changed ? next : prev;
              });
              setActiveInspect((prev) =>
                prev && prev.cardId === evt.data.cardId ? null : prev
              );
              setCards((prev) => {
                if (!prev.some((c) => c.id === evt.data.cardId)) return prev;
                return prev.filter((c) => c.id !== evt.data.cardId);
              });
              break;
            case "watcherStateChanged":
              setPausedForPrivacy(
                evt.data.pausedForPrivacy || focusedWindowRedactedRef.current
              );
              setSettings((prev) => {
                if (!prev) return prev;
                if (
                  prev.watchingEnabled === evt.data.watching &&
                  prev.clickThrough === evt.data.clickThrough
                ) {
                  return prev;
                }
                saveSettingsSeqRef.current += 1;
                return {
                  ...prev,
                  watchingEnabled: evt.data.watching,
                  clickThrough: evt.data.clickThrough,
                };
              });
              break;
            case "settingsUpdated":
              saveSettingsSeqRef.current += 1;
              setSettings(evt.data);
              void refreshToolRoute();
              break;
            case "devFlagSaved": {
              const notePreview = evt.data.note?.trim();
              const clippedNote =
                notePreview && notePreview.length > 64
                  ? `${notePreview.slice(0, 64)}…`
                  : notePreview;
              const secsLabel =
                evt.data.audioSeconds > 0
                  ? ` (${evt.data.audioSeconds.toFixed(0)}s)`
                  : "";
              notify(
                clippedNote
                  ? `Flagged · “${clippedNote}”${secsLabel}`
                  : evt.data.audioSeconds > 0
                    ? `Flagged ${evt.data.audioSeconds.toFixed(0)}s (${evt.data.id})`
                    : `Saved flag (${evt.data.id})`,
                3800
              );
              break;
            }
            case "devFlagCaptureStateChanged":
              if (evt.data.active) {
                setDevFlagCapture(evt.data);
              } else {
                setDevFlagCapture(null);
                setVoiceFlagTypedNote("");
              }
              break;
            case "dashcamStatusChanged":
              setDashcamStatus(evt.data);
              if (!evt.data.systemAudioActive && !callActiveRef.current) {
                setCallInterim((prev) =>
                  prev.system || prev.user
                    ? { system: "", systemAt: 0, user: "", userAt: 0 }
                    : prev
                );
                setCallLatencyMs(null);
              }
              void refreshToolRoute();
              break;
            case "dashcamClipSaved":
              setLastSavedClip(evt.data);
              notify(
                `Saved Dashcam clip: ${evt.data.title} (${evt.data.snapshotCount} snaps · ${evt.data.transcriptCount} lines)`
              );
              break;
            case "modeSwitched": {
              saveSettingsSeqRef.current += 1;
              setSettings(evt.data.settings);
              const nextCall = evt.data.mode === "call";
              callActiveRef.current = nextCall;
              setCallActive(nextCall);
              transcriptOpenRef.current = nextCall;
              showSettingsRef.current = false;
              setShowSettings(false);
              if (nextCall) {
                attentionOpenRef.current = false;
                setAttentionOpen(false);
                const nextOverrides: ToolOverrides = {
                  ...toolOverridesRef.current,
                  transcriptDrawer: true,
                };
                toolOverridesRef.current = nextOverrides;
                setToolOverrides(nextOverrides);
                void api.setToolOverrides(nextOverrides).catch(() => {});
                setShowPreview(false);
              } else {
                const nextOverrides: ToolOverrides = {
                  ...toolOverridesRef.current,
                  dictate: evt.data.mode === "input",
                  transcriptDrawer: false,
                };
                toolOverridesRef.current = nextOverrides;
                setToolOverrides(nextOverrides);
                void api.setToolOverrides(nextOverrides).catch(() => {});
              }
              void refreshToolRoute();
              const isMac = isMacPlatformRef.current;
              const label =
                evt.data.mode === "input"
                  ? `Voice Type (${formatHotkey(evt.data.settings.hotkeys.modeInput, "Alt+1", isMac)})`
                  : evt.data.mode === "ask"
                    ? `Ask (${formatHotkey(evt.data.settings.hotkeys.modeAsk, "Alt+2", isMac)})`
                    : `Transcript (${formatHotkey(evt.data.settings.hotkeys.modeCall, "Alt+3", isMac)})`;
              notify(`Tool: ${label}`);
              break;
            }
            case "shortcutHintsToggled":
              toggleShortcutHintsRef.current();
              break;
            case "transcriptToggled":
              toggleTranscriptToolRef.current();
              break;
            case "attentionQueueToggled":
              toggleAttentionToolRef.current();
              break;
            case "hudFocused": {
              setHudWindowFocused(true);
              if (compactRef.current) {
                shortcutsExpandedFromCompactRef.current = false;
                markManualCompactOverrideRef.current();
                compactRef.current = false;
                setCompact(false);
                void api.setCompactMode(false).catch(() => {});
              }
              window.requestAnimationFrame(() => {
                if (showSettingsRef.current) return;
                if (attentionOpenRef.current) {
                  const drawer = document.querySelector<HTMLElement>(
                    '[data-testid="attention-queue-drawer"]'
                  );
                  if (drawer) {
                    drawer.focus();
                    return;
                  }
                }
                const active = document.activeElement as HTMLElement | null;
                const tag = active?.tagName;
                if (
                  tag === "INPUT" ||
                  tag === "TEXTAREA" ||
                  active?.isContentEditable
                ) {
                  return;
                }
                const promptInput = document.querySelector<HTMLInputElement>(
                  'input[aria-label="Prompt input"]'
                );
                promptInput?.focus();
              });
              break;
            }
            case "alwaysOnVoiceStatusChanged":
              setAlwaysOnVoice(evt.data);
              break;
            case "ttsSpeakingChanged":
              setTtsSpeakingCardId(
                evt.data.speaking ? (evt.data.cardId ?? "__tts__") : null
              );
              break;
            case "attentionQueueUpdated":
              setAttentionQueue(evt.data);
              if (evt.data.lastFlowToggleNotice) {
                dismissAutoNextToast();
                notify(evt.data.lastFlowToggleNotice, 3000);
              } else if (
                evt.data.lastAutoAdvancedTitle &&
                evt.data.lastAutoAdvanceWasAutomatic
              ) {
                showAutoNextToast(
                  evt.data.lastAutoAdvancedTitle,
                  evt.data.flowAutoAdvanceApp ?? null
                );
              } else if (evt.data.lastAutoAdvancedTitle) {
                notify(`Jumped → ${evt.data.lastAutoAdvancedTitle}`);
              }
              break;
            default:
              break;
          }
        });
        if (disposed) {
          fn();
          return;
        }
        unlisten = fn;
      } catch {
        // Ignore outside Tauri runtime
      }

      // Kick off independent startup IPCs in parallel with bootstrap state.
      void refreshSessions();
      void api
        .getMcpClientsStatus()
        .then((clients) => {
          if (!disposed && Array.isArray(clients)) {
            setMcpClients(clients);
          }
        })
        .catch(() => {});

      try {
        const boot = await api.getBootstrapState();
        if (disposed) return;
        setSettings(boot.settings);
        setPermissions(boot.permissions);
        setSecretStatus(boot.secretStatus);
        const feedCards: HudCard[] = [];
        const deepDiveCards: Record<string, HudCard> = {};
        for (const c of boot.cards) {
          if (c.source.startsWith("call-inspect:")) {
            deepDiveCards[c.id] = c;
          } else {
            feedCards.push(c);
          }
        }
        setCards((prev) => {
          if (prev.length === 0) return feedCards.slice(0, 30);
          const seen = new Set(prev.map((c) => c.id));
          return [...prev, ...feedCards.filter((c) => !seen.has(c.id))].slice(
            0,
            30
          );
        });
        setInspectCards((prev) => ({ ...deepDiveCards, ...prev }));
        const bootDeepDiveEntries = Object.values(deepDiveCards);
        if (bootDeepDiveEntries.length > 0) {
          for (const c of bootDeepDiveEntries) {
            if (!inspectCardOrderRef.current.includes(c.id)) {
              inspectCardOrderRef.current.push(c.id);
            }
          }
          const validBootIds = bootDeepDiveEntries
            .filter((c) => c.status === "done" && c.markdown.trim().length > 0)
            .map((c) => c.id);
          if (validBootIds.length > 0) {
            setValidInspectCardIds((prev) => {
              const next = new Set(prev);
              for (const id of validBootIds) {
                next.add(id);
              }
              return next;
            });
          }
        }
        setLatestSnapshot(boot.latestSnapshot ?? null);
        setPausedForPrivacy(
          Boolean(
            boot.focusedWindowRedacted ?? boot.latestSnapshot?.redacted ?? false
          )
        );
        if (boot.focusedWindow) {
          focusedWindowRedactedRef.current = Boolean(
            boot.focusedWindowRedacted
          );
          setFocusedWindow(boot.focusedWindow);
          setFocusedWindowRedacted(Boolean(boot.focusedWindowRedacted));
          setFocusedWindowRedactionReason(
            boot.focusedWindowRedactionReason ?? null
          );
        } else if (boot.latestSnapshot?.window) {
          setFocusedWindow(boot.latestSnapshot.window);
        }
        const bootTranscripts = (boot.recentTranscripts ?? []).filter(
          (seg) => seg.source !== "pushToTalk"
        );
        setTranscripts((prev) => {
          if (prev.length === 0) return bootTranscripts.slice(-200);
          const seen = new Set(bootTranscripts.map((s) => s.id));
          return [...bootTranscripts, ...prev.filter((s) => !seen.has(s.id))].slice(
            -200
          );
        });
        const restoredCall = Boolean(boot.callActive);
        const restoredCallPaused = Boolean(boot.callPaused);
        setActiveTranscriptSession(boot.activeTranscriptSession ?? null);
        setActiveResumeMarkersMs(boot.activeResumeMarkersMs ?? []);
        callActiveRef.current = restoredCall;
        callPausedRef.current = restoredCallPaused;
        setCallActive(restoredCall);
        setCallPaused(restoredCallPaused);
        setCallMicActive(Boolean(boot.callMicActive));
        setCallAutoAnswer(boot.callAutoAnswer ?? false);
        setMcpEndpoint(boot.mcpEndpoint);
        setMcpTokenPath(boot.mcpTokenPath);
        setSystemAudioBackend(boot.systemAudioBackend);
        if (boot.dashcamStatus) {
          setDashcamStatus(boot.dashcamStatus);
        }
        if (boot.toolRoute) {
          updateToolRoute(boot.toolRoute);
        }
        if (boot.alwaysOnVoice) {
          setAlwaysOnVoice(boot.alwaysOnVoice);
        }
        if (boot.attentionQueue) {
          setAttentionQueue(boot.attentionQueue);
        }
      } catch (err) {
        console.error("Bootstrap failed:", err);
      }
    };

    void init();

    return () => {
      disposed = true;
      if (unlisten) unlisten();
      if (deltaRafRef.current !== null) {
        window.cancelAnimationFrame(deltaRafRef.current);
        deltaRafRef.current = null;
      }
      pendingDeltasRef.current.clear();
    };
  }, [notify, refreshSessions, refreshToolRoute]);

  const isStreaming = useMemo(
    () =>
      cards.some(
        (c) =>
          c.status === "streaming" &&
          c.source !== "live-dictation" &&
          c.source !== "ask-listening" &&
          !c.source.startsWith("screenshot:")
      ),
    [cards]
  );

  // Whether the selected primary LLM provider is missing an API key (independent of current target)
  const primaryModelNeedsApiKey = useMemo(() => {
    if (!settings) return false;
    switch (settings.primaryModel.provider) {
      case "openAi":
        return !secretStatus.openai;
      case "anthropic":
        return !secretStatus.anthropic;
      case "gemini":
        return !secretStatus.gemini;
      default:
        return false;
    }
  }, [settings, secretStatus]);

  const primaryNeedsApiKey = useMemo(() => {
    if (!settings || !primaryModelNeedsApiKey) return false;
    return (
      callActive ||
      settings.activeTarget.kind === "directVlm" ||
      settings.activeTarget.kind === "focusedAppAiDraft"
    );
  }, [settings, primaryModelNeedsApiKey, callActive]);

  const orcaSessions = useMemo(() => {
    const agentSessions = sessions.filter((s) => Boolean(s.agentIdentity));
    return agentSessions.length > 0
      ? agentSessions
      : sessions.filter((s) => s.kind === "orcaTerminal");
  }, [sessions]);

  const isBackgroundTerminalTarget =
    settings?.activeTarget.kind === "orcaTerminal" ||
    settings?.activeTarget.kind === "tmuxPane" ||
    settings?.activeTarget.kind === "activeTerminal" ||
    settings?.activeTarget.kind === "managedAntigravity";

  const activeTargetBadge = useMemo(() => {
    if (!settings) return "Ask HUD";
    const t = settings.activeTarget;
    switch (t.kind) {
      case "directVlm":
        return "Ask HUD";
      case "focusedAppPaste":
        return "Paste to App";
      case "focusedAppAiDraft":
        return "AI Draft to App";
      case "orcaTerminal":
        return t.orcaTerminalLabel || "Background Agent";
      case "tmuxPane":
        return `tmux: ${t.tmuxTarget || "unset"}`;
      case "activeTerminal":
        return t.terminalAppName || "Terminal";
      case "managedAntigravity":
        return "Antigravity SDK";
    }
  }, [settings]);

  const codePresets = useMemo(
    () =>
      (settings?.presets ?? []).filter(
        (p) => p.id !== "call-copilot" && p.id !== "debugger"
      ),
    [settings?.presets]
  );

  const hotkeyLabels = useMemo(() => {
    const hk = settings?.hotkeys;
    return {
      ptt: formatHotkey(hk?.pushToTalk, "Alt+Space", isMacPlatform),
      sendAsk: formatHotkey(hk?.sendAsk, "Alt+Enter", isMacPlatform),
      cancelAutoSend: formatHotkey(hk?.cancelAutoSend, "Escape", isMacPlatform),
      modeInput: formatHotkey(hk?.modeInput, "Alt+1", isMacPlatform),
      modeAsk: formatHotkey(hk?.modeAsk, "Alt+2", isMacPlatform),
      modeCall: formatHotkey(hk?.modeCall, "Alt+3", isMacPlatform),
      shortcutHints: formatHotkey(
        hk?.toggleShortcutHints,
        "Alt+S",
        isMacPlatform
      ),
      captureAsk: formatHotkey(
        hk?.captureAndAsk,
        "CommandOrControl+Shift+A",
        isMacPlatform
      ),
      toggleHud: formatHotkey(
        hk?.toggleHud,
        "CommandOrControl+Shift+Space",
        isMacPlatform
      ),
      clickThrough: formatHotkey(
        hk?.toggleClickThrough,
        "CommandOrControl+Alt+Shift+T",
        isMacPlatform
      ),
      toggleStealth: formatHotkey(
        hk?.toggleStealth,
        "CommandOrControl+Alt+Shift+G",
        isMacPlatform
      ),
      toggleVoiceMute: formatHotkey(
        hk?.toggleVoiceMute,
        "Alt+Shift+M",
        isMacPlatform
      ),
      nextAttentionItem: formatHotkey(
        hk?.nextAttentionItem,
        "Alt+N",
        isMacPlatform
      ),
      toggleAutoNext: formatHotkey(
        hk?.toggleAutoNext,
        "Alt+A",
        isMacPlatform
      ),
      flagIssue: formatHotkey(
        hk?.flagIssue,
        "CommandOrControl+Alt+Shift+F",
        isMacPlatform
      ),
      pauseDashcam: formatHotkey("Alt+P", "Alt+P", isMacPlatform),
      toggleQueue: formatHotkey(hk?.toggleQueue, "Alt+Q", isMacPlatform),
      focusHud: formatHotkey(hk?.focusHud, "Alt+H", isMacPlatform),
      saveClip: formatHotkey("Alt+B", "Alt+B", isMacPlatform),
      togglePreview: formatHotkey("Alt+V", "Alt+V", isMacPlatform),
      toggleSettings: formatHotkey(
        "CommandOrControl+Comma",
        "CommandOrControl+Comma",
        isMacPlatform
      ),
      toggleCompact: formatHotkey("Alt+C", "Alt+C", isMacPlatform),
      toggleVoiceAction: formatHotkey("Alt+T", "Alt+T", isMacPlatform),
      copyBrief: formatHotkey("Alt+L", "Alt+L", isMacPlatform),
      copyLogs: formatHotkey("Alt+Y", "Alt+Y", isMacPlatform),
      clearLogs: formatHotkey("Alt+K", "Alt+K", isMacPlatform),
    };
  }, [settings?.hotkeys, isMacPlatform]);

  const handleSetAutoNextForApp = useCallback(
    async (enabled: boolean, appScope?: string | null) => {
      try {
        const next = await api.setAttentionFlowMode(enabled, appScope);
        setAttentionQueue(next);
        dismissAutoNextToast();
        const appLabel = next.flowAutoAdvanceApp ?? appScope ?? "current app";
        notify(
          enabled
            ? `Auto-next on for ${appLabel} (${hotkeyLabels.toggleAutoNext})`
            : `Auto-next off for ${appLabel} · ${hotkeyLabels.toggleAutoNext} to re-enable`,
          3400
        );
      } catch (err) {
        notify(`Auto-next toggle failed: ${String(err)}`);
      }
    },
    [dismissAutoNextToast, hotkeyLabels.toggleAutoNext, notify]
  );

  const saveSettingsSeqRef = useRef(0);
  const settingsAssistantCardsRef = useRef<
    Map<
      string,
      {
        state: import("./lib/settingsAssistant").SettingsAssistantCardState;
        prevSettings: AppSettings | null;
      }
    >
  >(new Map());
  const settingsAssistantHistoryRef = useRef<
    Array<import("./lib/settingsAssistant").SettingsAssistantTurn & { ts: number }>
  >([]);
  const handleSaveSettings = useCallback(
    async (
      next: AppSettings,
      opts?: { close?: boolean; silent?: boolean }
    ) => {
      const seq = ++saveSettingsSeqRef.current;
      try {
        const saved = await api.updateSettings(next);
        if (seq === saveSettingsSeqRef.current) {
          setSettings(saved);
        }
        if (opts?.close !== false) {
          setShowSettings(false);
        }
        if (!opts?.silent) {
          notify("Settings saved");
        }
      } catch (err) {
        notify(`Failed to save settings: ${String(err)}`, 6000);
        throw err;
      }
    },
    [notify]
  );

  const handleSaveSecret = useCallback(async (provider: string, key: string) => {
    const updated = await api.setSecretKey(provider, key);
    setSecretStatus(updated);
  }, []);

  const handleToggleVoice = useCallback(async () => {
    if (voiceBusyRef.current) return;
    const state = voiceStateRef.current;
    if (state === "transcribing") return;
    voiceBusyRef.current = true;
    try {
      if (state === "listening") {
        await api.stopVoiceAndSubmit();
      } else {
        await api.startVoiceRecording();
      }
    } catch (err) {
      setVoiceState("error");
      notify(String(err));
    } finally {
      voiceBusyRef.current = false;
    }
  }, [notify]);

  const handleToggleStealth = useCallback(async () => {
    try {
      const enabled = await api.toggleStealth();
      saveSettingsSeqRef.current += 1;
      setSettings((prev) =>
        prev ? { ...prev, excludeFromCapture: enabled } : prev
      );
      if (enabled) {
        try {
          const check = await api.verifyStealth();
          const showKey = formatHotkey(
            settingsRef.current?.hotkeys.toggleHud,
            "CommandOrControl+Shift+Space",
            isMacPlatform
          );
          if (check.verified) {
            notify(
              `Stealth ON (verified hidden: WindowServer${
                check.screenCaptureKitChecked ? " + ScreenCaptureKit" : ""
              }, Dock & Tray) · ${showKey} to show/hide`
            );
          } else {
            notify(check.summary);
          }
        } catch {
          const showKey = formatHotkey(
            settingsRef.current?.hotkeys.toggleHud,
            "CommandOrControl+Shift+Space",
            isMacPlatform
          );
          notify(`Stealth ON — hidden from screen share (${showKey} to show/hide)`);
        }
      } else {
        notify("Stealth OFF — HUD, Dock & menu bar icon visible");
      }
    } catch (err) {
      notify(String(err));
    }
  }, [isMacPlatform, notify]);

  const handleToggleCallPaused = useCallback(async () => {
    const nextPaused = !callPausedRef.current;
    try {
      const actual = await api.setCallPaused(nextPaused);
      callPausedRef.current = Boolean(actual);
      setCallPaused(Boolean(actual));
      if (actual) {
        setAudioLevel("call", 0);
        setCallInterim((prev) =>
          prev.system || prev.user
            ? { system: "", systemAt: 0, user: "", userAt: 0 }
            : prev
        );
        setCallLatencyMs(null);
      }
    } catch (err) {
      notify(String(err));
    }
  }, [notify]);

  const handleToggleCallMic = useCallback(async () => {
    try {
      const next = await api.toggleCallMic();
      setCallMicActive(next);
    } catch (err) {
      notify(String(err));
    }
  }, [notify]);

  const handleToggleCallAutoAnswer = useCallback(async () => {
    try {
      const next = await api.setCallAutoAnswer(!callAutoAnswer);
      setCallAutoAnswer(next);
    } catch (err) {
      notify(String(err));
    }
  }, [callAutoAnswer, notify]);

  const handleTimedRecordingSaved = useCallback(
    (summary: SavedTranscriptSummary | null) => {
      if (summary) {
        setLastSavedRecording(summary);
      }
      const nextOverrides: ToolOverrides = {
        ...toolOverridesRef.current,
        transcriptDrawer: false,
      };
      setToolOverrides(nextOverrides);
      void api
        .setToolOverrides(nextOverrides)
        .then((route) => {
          if (route) updateToolRoute(route);
        })
        .catch(() => {});
      void api.setCallMode(false).catch(() => {});
    },
    []
  );

  const handleClearTranscripts = useCallback(async () => {
    try {
      inspectReqIdRef.current += 1;
      await api.clearTranscripts();
      setTranscripts([]);
      setActiveTranscriptSession(null);
      setActiveResumeMarkersMs([]);
      setFlaggedExcerpts([]);
      setCallInterim({ system: "", systemAt: 0, user: "", userAt: 0 });
      setActiveInspect(null);
      setInspectCache({});
    } catch (err) {
      notify(`Failed to clear transcripts: ${String(err)}`);
    }
  }, [notify]);

  const handleStartNewTranscriptSession = useCallback(async () => {
    try {
      inspectReqIdRef.current += 1;
      const archived = await api.startNewTranscriptSession();
      setTranscripts([]);
      setActiveTranscriptSession(null);
      setActiveResumeMarkersMs([]);
      setFlaggedExcerpts([]);
      setCallInterim({ system: "", systemAt: 0, user: "", userAt: 0 });
      setActiveInspect(null);
      setInspectCache({});
      setTranscriptSessionVersion((v) => v + 1);
      if (archived) {
        notify(`Saved "${archived.title}" to History`);
      }
    } catch (err) {
      notify(`Failed to start new session: ${String(err)}`);
    }
  }, [notify]);

  const handleToggleFlagSegment = useCallback((seg: TranscriptSegment) => {
    const clean = seg.text.trim();
    if (!clean) return;
    const lineFlagId = `line:${seg.id}`;
    setFlaggedExcerpts((prev) => {
      if (prev.some((item) => item.id === lineFlagId)) {
        return prev.filter((item) => item.id !== lineFlagId);
      }
      return [
        ...prev,
        {
          id: lineFlagId,
          segmentId: seg.id,
          text: clean,
          speaker: seg.speaker === "user" ? "user" : "system",
          speakerId: seg.speakerId ?? null,
          speakerLabel: seg.speakerLabel ?? null,
          speakerColor: seg.speakerColor ?? null,
          timestamp: seg.timestamp,
          isPhrase: false,
        },
      ];
    });
  }, []);

  const handleFlagPhrase = useCallback(
    (args: {
      segmentId: string;
      text: string;
      speaker: "user" | "system";
      speakerId?: string | null;
      speakerLabel?: string | null;
      speakerColor?: number | null;
      timestamp?: string;
    }) => {
      const clean = args.text.trim();
      if (!clean) return;
      const normalized = clean.toLowerCase();
      setFlaggedExcerpts((prev) => {
        if (
          prev.some(
            (item) =>
              item.isPhrase &&
              item.segmentId === args.segmentId &&
              item.text.toLowerCase() === normalized
          )
        ) {
          return prev.filter(
            (item) =>
              !(
                item.isPhrase &&
                item.segmentId === args.segmentId &&
                item.text.toLowerCase() === normalized
              )
          );
        }
        return [
          ...prev,
          {
            id: `phrase:${args.segmentId}:${Date.now()}:${Math.random().toString(36).slice(2, 6)}`,
            segmentId: args.segmentId,
            text: clean,
            speaker: args.speaker,
            speakerId: args.speakerId ?? null,
            speakerLabel: args.speakerLabel ?? null,
            speakerColor: args.speakerColor ?? null,
            timestamp: args.timestamp,
            isPhrase: true,
          },
        ];
      });
    },
    []
  );

  const handleRemoveFlag = useCallback((id: string) => {
    setFlaggedExcerpts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const handleClearFlags = useCallback(() => {
    setFlaggedExcerpts([]);
  }, []);

  const formatFlaggedContext = useCallback(() => {
    return flaggedExcerptsRef.current.map(
      (item) =>
        `${
          item.speakerLabel?.trim() ||
          (item.speaker === "system" ? "Them" : "You")
        }: ${item.text}`
    );
  }, []);

  const handleAskCallCopilot = useCallback(
    (mode: RecordAssistMode) => {
      setTranscriptFeedMode((prev) =>
        prev === "collapsed" ? "compact" : prev
      );
      const flagged = formatFlaggedContext();
      void api.askCallCopilot(mode, flagged).catch((err) => {
        notify(`Ask failed: ${String(err)}`);
      });
    },
    [formatFlaggedContext, notify]
  );

  const mcpSuggestion = useMemo(
    () =>
      getMcpAwarenessSuggestion(focusedWindow, mcpClients, dismissedMcpIds),
    [focusedWindow, mcpClients, dismissedMcpIds]
  );

  const handleOpenAgentsSettings = useCallback(() => {
    setSettingsInitialTab("agents");
    setShowSettings(true);
  }, []);

  const handleOpenModelSettings = useCallback(() => {
    setSettingsInitialTab("models");
    setShowSettings(true);
  }, []);

  const handleOpenUpdatesSettings = useCallback(() => {
    markManualCompactOverrideRef.current();
    setCompact(false);
    void api.setCompactMode(false).catch(() => {});
    setSettingsInitialTab("updates");
    setShowSettings(true);
  }, []);

  // Keep flagged excerpts pruned to transcripts still present in the rolling 200-item window
  // (pure effect outside setTranscripts updater so React StrictMode stays side-effect free).
  // Preserve synthetic live-interim / phrase IDs ("interim-system", "interim-user", "phrase-*")
  // which never appear in `transcripts` until explicitly cleared.
  useEffect(() => {
    setFlaggedExcerpts((prevFlags) => {
      if (prevFlags.length === 0) return prevFlags;
      const keptIds = new Set(transcripts.map((s) => s.id));
      const nextFlags = prevFlags.filter(
        (f) =>
          f.segmentId.startsWith("interim-") ||
          f.segmentId.startsWith("phrase-") ||
          keptIds.has(f.segmentId)
      );
      return nextFlags.length === prevFlags.length ? prevFlags : nextFlags;
    });
  }, [transcripts]);

  useEffect(() => {
    let active = true;
    const unlisteners: Array<() => void> = [];
    void api
      .onUpdateAvailable((res) => {
        if (!active || !res.updateAvailable || !res.latestVersion) return;
        setAvailableUpdate({
          version: res.latestVersion,
          channel: res.channel,
        });
      })
      .then((fn) => {
        if (active) unlisteners.push(fn);
        else fn();
      })
      .catch(() => {});
    void api
      .onOpenUpdatesSettings(() => {
        if (!active) return;
        handleOpenUpdatesSettings();
      })
      .then((fn) => {
        if (active) unlisteners.push(fn);
        else fn();
      })
      .catch(() => {});
    return () => {
      active = false;
      for (const fn of unlisteners) fn();
    };
  }, [handleOpenUpdatesSettings]);

  const onboardingActive = Boolean(
    settings && settings.onboardingCompleted === false && !showSettings
  );

  const handleCompleteOnboarding = useCallback(() => {
    const current = settingsRef.current;
    if (!current || current.onboardingCompleted === true) return;
    const updated: AppSettings = { ...current, onboardingCompleted: true };
    setSettings(updated);
    void handleSaveSettings(updated, { close: false, silent: true }).catch(
      () => {}
    );
  }, [handleSaveSettings]);

  const handleChangeOnboardingSpeechLanguage = useCallback(
    (mode: "english" | "multilingual") => {
      const current = settingsRef.current;
      if (!current) return;
      const nextStt =
        mode === "english"
          ? {
              ...current.stt,
              language: "en",
              model: "parakeet-tdt-0.6b-v2",
              streamingModel: null,
            }
          : {
              ...current.stt,
              language: "auto",
              model: "large-v3-turbo-q8_0",
              streamingModel: null,
            };
      const updated: AppSettings = { ...current, stt: nextStt };
      setSettings(updated);
      void handleSaveSettings(updated, { close: false, silent: true }).catch(
        () => {}
      );
    },
    [handleSaveSettings]
  );

  const handleReplayWelcome = useCallback(() => {
    const current = settingsRef.current;
    setShowSettings(false);
    if (compactRef.current) {
      setCompact(false);
      void api.setCompactMode(false).catch(() => {});
    }
    if (!current) return;
    const updated: AppSettings = { ...current, onboardingCompleted: false };
    setSettings(updated);
    void handleSaveSettings(updated, { close: false, silent: true }).catch(
      () => {}
    );
  }, [handleSaveSettings]);

  const handleInstallMcpClient = useCallback(
    async (clientId: string) => {
      if (wiringMcpClientId) return;
      setWiringMcpClientId(clientId);
      try {
        const res = await api.installMcpClient(clientId, true);
        setMcpClients((prev) =>
          prev.some((c) => c.id === res.client.id)
            ? prev.map((c) => (c.id === res.client.id ? res.client : c))
            : [...prev, res.client]
        );
        notify(res.message);
      } catch (err) {
        notify(`MCP setup failed: ${String(err)}`);
      } finally {
        setWiringMcpClientId(null);
      }
    },
    [notify, wiringMcpClientId]
  );

  const handleDismissMcpBanner = useCallback((clientId: string) => {
    setDismissedMcpIds((prev) => {
      const next = new Set(prev);
      next.add(clientId);
      try {
        window.localStorage.setItem(
          "computerHud.dismissedMcpBannerIds",
          JSON.stringify(Array.from(next))
        );
      } catch {
        // Ignore storage errors
      }
      return next;
    });
  }, []);

  const handleSubmitPrompt = useCallback(
    async (
      text?: string,
      contextOverride?: ContextOverride | null,
      opts?: { bypassHudHelp?: boolean }
    ) => {
      try {
        setTranscriptFeedMode((prev) =>
          prev === "collapsed" ? "compact" : prev
        );
        if (!opts?.bypassHudHelp && !contextOverride && text?.trim()) {
          const [hudHelpMod, settingsAssistMod] = await Promise.all([
            import("./lib/hudFeatureHelp"),
            import("./lib/settingsAssistant"),
          ]);
          const curSettings = settingsRef.current;
          const activeApp = focusedWindowRef.current?.appName;
          const nowMs = Date.now();
          // Only treat recent turns within 3 minutes as active follow-up context.
          const recentTurns = settingsAssistantHistoryRef.current
            .filter((t) => nowMs - t.ts <= 3 * 60 * 1000)
            .slice(-3)
            .map(({ prompt, answer, appliedSummary, relatedSettingIds }) => ({
              prompt,
              answer,
              appliedSummary,
              relatedSettingIds,
            }));

          const pushHistory = (
            turn: import("./lib/settingsAssistant").SettingsAssistantTurn
          ) => {
            settingsAssistantHistoryRef.current = [
              ...settingsAssistantHistoryRef.current.slice(-5),
              { ...turn, ts: Date.now() },
            ];
          };

          const storeCardState = (
            cardId: string,
            state: import("./lib/settingsAssistant").SettingsAssistantCardState,
            prevSettings: AppSettings | null = null
          ) => {
            const map = settingsAssistantCardsRef.current;
            map.set(cardId, { state, prevSettings });
            if (map.size > 20) {
              const oldestKey = map.keys().next().value;
              if (oldestKey) map.delete(oldestKey);
            }
          };

          const decision = settingsAssistMod.classifySettingsAssistantPrompt(
            text,
            curSettings,
            activeApp,
            recentTurns
          );

          if (decision.shouldHandle && decision.strategy === "llm_assisted") {
            const cardId = `hud-help-${Date.now()}-${Math.random()
              .toString(36)
              .slice(2, 7)}`;
            const loadingState: import("./lib/settingsAssistant").SettingsAssistantCardState =
              {
                prompt: text.trim(),
                supportStatus: "info",
                answer: "",
                proposedOps: [],
                diffs: [],
                relatedSettingIds: [],
                applied: false,
                undone: false,
              };
            const loadingCard = settingsAssistMod.buildSettingsAssistantCard(
              cardId,
              loadingState,
              curSettings,
              "streaming"
            );
            setCards((prev) => [loadingCard, ...prev].slice(0, 40));

            let llmRes: import("./lib/settingsAssistant").SettingsAssistantResponsePayload | null =
              null;
            try {
              if (typeof api.askSettingsAssistant === "function") {
                llmRes = await api.askSettingsAssistant({
                  prompt: text.trim(),
                  catalogJson: settingsAssistMod.buildSettingsCatalogForLlm(
                    curSettings,
                    text.trim(),
                    recentTurns
                  ),
                  history: recentTurns,
                });
              }
            } catch {
              llmRes = null;
            }

            const liveSettings = settingsRef.current ?? curSettings;
            if (llmRes && llmRes.llmUsed && llmRes.answer.trim()) {
              const validated =
                liveSettings && llmRes.proposedChanges.length > 0
                  ? settingsAssistMod.validateAndApplySettingsPatch(
                      liveSettings,
                      llmRes.proposedChanges
                    )
                  : null;
              const resolvedState: import("./lib/settingsAssistant").SettingsAssistantCardState =
                {
                  prompt: text.trim(),
                  supportStatus: llmRes.supportStatus,
                  answer: llmRes.answer.trim(),
                  proposedOps: llmRes.proposedChanges,
                  diffs: validated?.diffs ?? [],
                  relatedSettingIds: llmRes.relatedSettingIds ?? [],
                  followUpHint: llmRes.followUpHint ?? null,
                  modelLabel: llmRes.modelLabel ?? null,
                  applied: false,
                  undone: false,
                };
              storeCardState(cardId, resolvedState);
              const doneCard = settingsAssistMod.buildSettingsAssistantCard(
                cardId,
                resolvedState,
                liveSettings,
                "done"
              );
              setCards((prev) =>
                prev.map((c) => (c.id === cardId ? doneCard : c))
              );
              pushHistory({
                prompt: text.trim(),
                answer: resolvedState.answer,
                relatedSettingIds: resolvedState.relatedSettingIds,
              });
              return;
            }

            // Graceful offline fallback when no LLM is configured or available.
            const legacyHelp =
              !decision.unsupportedMatch && !decision.isFollowUp
                ? hudHelpMod.matchHudFeatureHelp(text, liveSettings, activeApp)
                : null;
            if (legacyHelp) {
              const replacementCard = { ...legacyHelp.card, id: cardId };
              setCards((prev) =>
                prev.map((c) => (c.id === cardId ? replacementCard : c))
              );
              pushHistory({
                prompt: text.trim(),
                answer: replacementCard.markdown,
                relatedSettingIds: legacyHelp.matches.map((m) => m.entry.id),
              });
              return;
            }

            const offlineState = settingsAssistMod.buildOfflineSettingsFallback(
              text.trim(),
              liveSettings,
              decision.unsupportedMatch
            );
            storeCardState(cardId, offlineState);
            const doneCard = settingsAssistMod.buildSettingsAssistantCard(
              cardId,
              offlineState,
              liveSettings,
              "done"
            );
            setCards((prev) =>
              prev.map((c) => (c.id === cardId ? doneCard : c))
            );
            pushHistory({
              prompt: text.trim(),
              answer: offlineState.answer,
              relatedSettingIds: offlineState.relatedSettingIds,
            });
            return;
          }

          // Fast 0 ms deterministic match for direct single-setting queries.
          const help = hudHelpMod.matchHudFeatureHelp(
            text,
            curSettings,
            activeApp
          );
          if (help) {
            setCards((prev) => [help.card, ...prev].slice(0, 40));
            pushHistory({
              prompt: text.trim(),
              answer: help.card.markdown,
              relatedSettingIds: help.matches.map((m) => m.entry.id),
            });
            return;
          }
        }
        const flagged =
          flaggedExcerptsRef.current.length > 0 || callActiveRef.current
            ? formatFlaggedContext()
            : undefined;
        if (contextOverride) {
          await api.captureAndAsk(text, flagged, contextOverride);
        } else {
          await api.captureAndAsk(text, flagged);
        }
      } catch (err) {
        notify(`Ask failed: ${String(err)}`);
        throw err;
      }
    },
    [formatFlaggedContext, notify]
  );

  const handleQuickPrompt = useCallback(
    (prompt?: string) => {
      if (prompt && /\b(bugle|settings?)\b/i.test(prompt)) {
        void handleSubmitPrompt(prompt);
        return;
      }
      const flagged =
        flaggedExcerptsRef.current.length > 0 || callActiveRef.current
          ? formatFlaggedContext()
          : undefined;
      void api.captureAndAsk(prompt, flagged).catch((err) => {
        notify(`Ask failed: ${String(err)}`);
      });
    },
    [formatFlaggedContext, handleSubmitPrompt, notify]
  );

  const handleCopyAgentBrief = useCallback(
    async (text?: string, contextOverride?: ContextOverride | null) => {
      try {
        const flagged =
          flaggedExcerptsRef.current.length > 0 || callActiveRef.current
            ? formatFlaggedContext()
            : undefined;
        const summary = await api.copyAgentBrief({
          prompt: text,
          flaggedExcerpts: flagged,
          contextOverride: contextOverride ?? null,
        });
        const parts: string[] = [];
        if (summary?.decision?.windowLabel) {
          parts.push(summary.decision.windowLabel);
        }
        if (summary?.screenshotPath) {
          parts.push("Snap");
        }
        if (summary?.decision?.transcript === "flagged") {
          parts.push("Flagged");
        } else if (
          summary?.decision?.transcript === "recent" ||
          summary?.decision?.transcript === "full"
        ) {
          parts.push("Transcript");
        }
        notify(
          parts.length > 0
            ? `Copied agent brief (${parts.join(" · ")})`
            : "Copied agent brief to clipboard"
        );
      } catch (err) {
        notify(`Copy brief failed: ${String(err)}`);
      }
    },
    [formatFlaggedContext, notify]
  );

  const handleCancelStream = useCallback(() => {
    void api.cancelActiveStream().catch((err) => {
      notify(`Failed to stop stream: ${String(err)}`);
    });
  }, [notify]);

  const handleReopenExplainCard = useCallback((cardId: string) => {
    void api.anchorPillReopenCard(cardId).catch(() => {});
  }, []);

  const handleDismissCard = useCallback(
    (id: string) => {
      if (id.startsWith("hud-help-")) {
        settingsAssistantCardsRef.current.delete(id);
        setCards((prev) => prev.filter((c) => c.id !== id));
        return;
      }
      void api.dismissCard(id).catch((err) => {
        notify(`Failed to remove entry: ${String(err)}`);
      });
    },
    [notify]
  );

  const compactFlagInFlightRef = useRef(false);

  const handleFlagDictationDrop = useCallback(
    async (args: {
      cardId: string;
      expectedNote?: string | null;
      correctedText?: string | null;
      feedbackTags?: string[] | null;
    }): Promise<boolean> => {
      if (compactFlagInFlightRef.current) return false;
      compactFlagInFlightRef.current = true;
      try {
        const res = await api.flagDictationDrop(args);
        triggerCompactFlagSaved();
        const savedTags =
          res.feedbackTags && res.feedbackTags.length > 0
            ? res.feedbackTags
            : args.feedbackTags ?? [];
        const audioLabel =
          res.audioSeconds > 0
            ? ` (${res.audioSeconds.toFixed(1)}s audio + log)`
            : " (log)";
        const edited = Boolean(res.edited || args.correctedText?.trim());
        const tagSummary =
          savedTags.length > 0
            ? savedTags.map(formatFeedbackTagLabel).join(", ")
            : "";
        setRecentSubmittedFeedback((prev) => {
          if (!prev || prev.cardId !== args.cardId) return prev;
          return {
            cardId: prev.cardId,
            savedTag: tagSummary || "Saved",
          };
        });
        notify(
          tagSummary
            ? `Feedback "${tagSummary}" saved${audioLabel}`
            : voiceStateRef.current === "listening"
              ? `Flagged clip${audioLabel} — started fresh episode`
              : edited
                ? `Flagged & saved edit diff${audioLabel}`
                : `Flagged dictation${audioLabel}`
        );
        return true;
      } catch (err) {
        notify(`Failed to save flag: ${String(err)}`);
        return false;
      } finally {
        compactFlagInFlightRef.current = false;
      }
    },
    [notify, triggerCompactFlagSaved]
  );

  useEffect(() => {
    if (!recentSubmittedFeedback) return;
    const delayMs = recentSubmittedFeedback.savedTag
      ? 1500
      : recentSubmittedFeedback.expandedDown
        ? 10000
        : 8000;
    const timer = window.setTimeout(() => {
      setRecentSubmittedFeedback(null);
    }, delayMs);
    return () => window.clearTimeout(timer);
  }, [recentSubmittedFeedback]);

  const dismissSubmitFeedback = useCallback(() => {
    setRecentSubmittedFeedback(null);
  }, []);

  const handleQuickSubmitFeedback = useCallback(
    async (tag: DictationFeedbackTag | typeof POSITIVE_FEEDBACK_TAG) => {
      if (!recentSubmittedFeedback || recentSubmittedFeedback.savedTag) return;
      await handleFlagDictationDrop({
        cardId: recentSubmittedFeedback.cardId,
        expectedNote: null,
        correctedText: null,
        feedbackTags: [tag],
      });
    },
    [handleFlagDictationDrop, recentSubmittedFeedback]
  );

  const handleExpandCompactDownFeedback = useCallback(() => {
    setRecentSubmittedFeedback((prev) =>
      prev ? { ...prev, expandedDown: true } : prev
    );
  }, []);

  const handleOpenDictationReprosFolder = useCallback(() => {
    void api.openDictationReprosFolder().catch((err) => {
      notify(`Failed to open repros folder: ${String(err)}`);
    });
  }, [notify]);

  const handleClearCards = useCallback(() => {
    settingsAssistantCardsRef.current.clear();
    setCards((prev) => prev.filter((c) => !c.id.startsWith("hud-help-")));
    void api.clearCards("all").catch((err) => {
      notify(`Failed to clear log: ${String(err)}`);
    });
  }, [notify]);

  const handleCopyText = useCallback(
    async (txt: string): Promise<boolean> => {
      try {
        await api.copyToClipboard(txt);
        return true;
      } catch (err) {
        notify(`Copy failed: ${String(err)}`);
        return false;
      }
    },
    [notify]
  );

  const handleRequestPermission = useCallback(
    async (kind: string) => {
      try {
        const updated = await api.requestPermission(kind);
        setPermissions(updated);
      } catch (err) {
        notify(`Permission check failed: ${String(err)}`);
      }
    },
    [notify]
  );

  const handleRestartApp = useCallback(() => {
    void api.restartApp().catch((err) => {
      notify(`Restart failed: ${String(err)}`);
    });
  }, [notify]);

  const handleSelectPreset = useCallback(
    async (presetId: string) => {
      const current = settingsRef.current;
      if (!current) return;
      const seq = ++saveSettingsSeqRef.current;
      try {
        const saved = await api.updateSettings({
          ...current,
          activePresetId: presetId,
        });
        if (seq === saveSettingsSeqRef.current) {
          setSettings(saved);
        }
      } catch (err) {
        notify(`Failed to update style: ${String(err)}`);
      }
    },
    [notify]
  );

  const handlePrivacyChange = useCallback((redacted: boolean) => {
    setPausedForPrivacy((prev) => (prev === redacted ? prev : redacted));
  }, []);

  const handleTogglePreview = useCallback(() => {
    setShowPreview((v) => !v);
  }, []);

  const handleRefreshOcr = useCallback(() => {
    void handleCapturePreview(true);
  }, [handleCapturePreview]);

  const cachedLensesBySegment = useMemo(() => {
    const map = new Map<string, Set<CallInspectLens>>();
    for (const [key, cid] of Object.entries(inspectCache)) {
      if (!validInspectCardIds.has(cid)) continue;
      const splitIdx = key.lastIndexOf(":");
      if (splitIdx > 0) {
        const segId = key.slice(0, splitIdx);
        const lens = key.slice(splitIdx + 1) as CallInspectLens;
        const existing = map.get(segId);
        if (existing) {
          existing.add(lens);
        } else {
          map.set(segId, new Set([lens]));
        }
      }
    }
    return map;
  }, [inspectCache, validInspectCardIds]);

  const exploredSegmentIds = useMemo(() => {
    return new Set<string>(cachedLensesBySegment.keys());
  }, [cachedLensesBySegment]);

  const activeInspectCachedLenses = useMemo(() => {
    const lenses = new Set<CallInspectLens>();
    if (!activeInspect) return lenses;
    const prefix = `${activeInspect.segmentId}:`;
    for (const [key, cid] of Object.entries(inspectCache)) {
      if (key.startsWith(prefix) && validInspectCardIds.has(cid)) {
        const lens = key.slice(prefix.length) as CallInspectLens;
        lenses.add(lens);
      }
    }
    return lenses;
  }, [activeInspect, inspectCache, validInspectCardIds]);

  const runTranscriptInspect = useCallback(
    async (
      target: {
        segmentId: string;
        excerpt: string;
        speaker: "user" | "system";
        speakerId?: string | null;
        speakerLabel?: string | null;
        speakerColor?: number | null;
        timestamp?: string;
        isPhrase?: boolean;
      },
      lens: CallInspectLens,
      opts?: { force?: boolean; customQuestion?: string | null }
    ) => {
      const isInterim = target.segmentId.startsWith("interim-");
      const cacheKey = `${target.segmentId}:${lens}`;
      if (!opts?.force && lens !== "custom" && !isInterim) {
        const cachedCardId = inspectCacheRef.current[cacheKey];
        const cachedCard = cachedCardId
          ? inspectCardsRef.current[cachedCardId]
          : undefined;
        if (
          cachedCard &&
          cachedCard.status === "done" &&
          cachedCard.markdown.trim().length > 0
        ) {
          inspectReqIdRef.current += 1;
          void api.cancelCallInspect().catch(() => {});
          setActiveInspect({
            ...target,
            lens,
            cardId: cachedCardId,
            customQuestion: null,
            error: null,
          });
          return;
        }
      }

      const reqId = ++inspectReqIdRef.current;
      setActiveInspect({
        ...target,
        lens,
        cardId: null,
        customQuestion: opts?.customQuestion ?? null,
        error: null,
      });

      try {
        const cardId = await api.inspectCallTranscript({
          segmentId: target.segmentId,
          excerpt: target.excerpt,
          speaker: target.speakerLabel?.trim() || target.speaker,
          lens,
          customQuestion: opts?.customQuestion ?? null,
        });
        if (reqId !== inspectReqIdRef.current) {
          return;
        }
        if (lens !== "custom" && !isInterim) {
          setInspectCache((prev) => ({ ...prev, [cacheKey]: cardId }));
        }
        setActiveInspect((prev) => {
          if (
            !prev ||
            prev.segmentId !== target.segmentId ||
            prev.lens !== lens
          ) {
            return prev;
          }
          return { ...prev, cardId, error: null };
        });
      } catch (err) {
        if (reqId !== inspectReqIdRef.current) {
          return;
        }
        const msg = String(err);
        setActiveInspect((prev) => {
          if (
            !prev ||
            prev.segmentId !== target.segmentId ||
            prev.lens !== lens
          ) {
            return prev;
          }
          return { ...prev, cardId: null, error: msg };
        });
        notify(`Deep dive failed: ${msg}`);
      }
    },
    [notify]
  );

  const handleDismissPermissions = useCallback(() => {
    setPermissionsDismissed(true);
  }, []);

  const handleCloseSettings = useCallback(() => {
    setShowSettings(false);
  }, []);

  const handleSelectInspectLens = useCallback(
    (lens: CallInspectLens) => {
      const current = activeInspectRef.current;
      if (!current) return;
      void runTranscriptInspect(current, lens);
    },
    [runTranscriptInspect]
  );

  const handleRegenerateInspect = useCallback(() => {
    const current = activeInspectRef.current;
    if (!current) return;
    void runTranscriptInspect(current, current.lens, {
      force: true,
      customQuestion: current.customQuestion ?? null,
    });
  }, [runTranscriptInspect]);

  const handleAskCustomInspect = useCallback(
    (question: string) => {
      const current = activeInspectRef.current;
      if (!current) return;
      void runTranscriptInspect(current, "custom", {
        force: true,
        customQuestion: question,
      });
    },
    [runTranscriptInspect]
  );

  const handleCancelInspectStream = useCallback(() => {
    void api.cancelCallInspect().catch(() => {});
  }, []);

  const handleInspectSegment = useCallback(
    (
      seg: TranscriptSegment,
      opts?: {
        lens?: CallInspectLens;
        customQuestion?: string | null;
        force?: boolean;
      }
    ) => {
      const customQuestion = opts?.customQuestion?.trim() || null;
      const lens: CallInspectLens = customQuestion
        ? "custom"
        : (opts?.lens ?? "explain");
      const force = opts?.force ?? Boolean(customQuestion);
      void runTranscriptInspect(
        {
          segmentId: seg.id,
          excerpt: seg.text,
          speaker: seg.speaker,
          speakerId: seg.speakerId ?? null,
          speakerLabel: seg.speakerLabel ?? null,
          speakerColor: seg.speakerColor ?? null,
          timestamp: seg.timestamp,
          isPhrase: false,
        },
        lens,
        { force, customQuestion }
      );
    },
    [runTranscriptInspect]
  );

  const handleInspectPhrase = useCallback(
    (args: {
      segmentId: string;
      excerpt: string;
      speaker: "user" | "system";
      speakerId?: string | null;
      speakerLabel?: string | null;
      speakerColor?: number | null;
      timestamp?: string;
      isPhrase?: boolean;
      force?: boolean;
      lens?: CallInspectLens;
      customQuestion?: string | null;
    }) => {
      const isPhrase = args.isPhrase ?? true;
      const customQuestion = args.customQuestion?.trim() || null;
      const lens: CallInspectLens = customQuestion
        ? "custom"
        : (args.lens ?? "explain");
      const force = args.force ?? (isPhrase || Boolean(customQuestion));
      void runTranscriptInspect(
        {
          segmentId: args.segmentId,
          excerpt: args.excerpt,
          speaker: args.speaker,
          speakerId: args.speakerId ?? null,
          speakerLabel: args.speakerLabel ?? null,
          speakerColor: args.speakerColor ?? null,
          timestamp: args.timestamp,
          isPhrase,
        },
        lens,
        { force, customQuestion }
      );
    },
    [runTranscriptInspect]
  );

  const handleSelectTarget = useCallback(
    async (kind: AgentTargetKind, session?: DiscoveredSession) => {
      if (!settings) return;
      const reqId = ++modeReqIdRef.current;
      const seq = ++saveSettingsSeqRef.current;
      const prevSettings = settings;
      const nextTarget = {
        ...settings.activeTarget,
        kind,
        orcaTerminalHandle:
          kind === "orcaTerminal"
            ? session?.id || settings.activeTarget.orcaTerminalHandle
            : settings.activeTarget.orcaTerminalHandle,
        orcaTerminalLabel:
          kind === "orcaTerminal"
            ? session?.label || settings.activeTarget.orcaTerminalLabel
            : settings.activeTarget.orcaTerminalLabel,
        tmuxTarget:
          kind === "tmuxPane"
            ? session?.id || settings.activeTarget.tmuxTarget
            : settings.activeTarget.tmuxTarget,
        terminalAppName:
          kind === "activeTerminal"
            ? session?.id || settings.activeTarget.terminalAppName
            : settings.activeTarget.terminalAppName,
      };

      const nextSettings: AppSettings = {
        ...settings,
        activeTarget: nextTarget,
      };
      setSettings(nextSettings);
      const targetLabel =
        session?.label ||
        (kind === "directVlm"
          ? `Ask (${settings.primaryModel.model})`
          : kind === "focusedAppPaste"
            ? "Voice Type & Screenshot"
            : kind === "focusedAppAiDraft"
              ? "AI Draft to App"
              : kind);
      try {
        const saved = await api.updateSettings(nextSettings);
        if (reqId !== modeReqIdRef.current || seq !== saveSettingsSeqRef.current) return;
        setSettings(saved);
        notify(`Mode: ${targetLabel}`);
      } catch (err) {
        if (reqId !== modeReqIdRef.current || seq !== saveSettingsSeqRef.current) return;
        console.error("[handleSelectTarget] updateSettings failed:", err);
        setSettings(prevSettings);
        api
          .getBootstrapState()
          .then((boot) => {
            if (reqId !== modeReqIdRef.current || seq !== saveSettingsSeqRef.current) return;
            setSettings(boot.settings);
            callActiveRef.current = Boolean(boot.callActive);
            callPausedRef.current = Boolean(boot.callPaused);
            setCallActive(Boolean(boot.callActive));
            setCallPaused(Boolean(boot.callPaused));
          })
          .catch(() => {});
        notify(`Failed to save mode: ${String(err)}`, 7000);
      }
    },
    [settings, notify]
  );

  const handleCardAction = useCallback(
    async (card: HudCard, action: HudCardAction) => {
      if (action.payload?.startsWith("hud-help:")) {
        const hudHelpMod = await import("./lib/hudFeatureHelp");
        const helpAction = hudHelpMod.parseHudHelpActionPayload(action.payload);
        if (helpAction) {
          if (helpAction.kind === "open") {
            setSettingsInitialTab(helpAction.tab);
            setSettingsInitialSettingId(helpAction.settingId);
            setSettingsJumpNonce((n) => n + 1);
            setShowSettings(true);
            return;
          }
          if (helpAction.kind === "toggle") {
            const currentSettings = settingsRef.current;
            if (!currentSettings) return;
            const spec = hudHelpMod.getHudQuickToggleSpec(helpAction.settingId);
            if (!spec) return;
            const prevSettings = currentSettings;
            const updated = spec.apply(prevSettings, helpAction.nextValue);
            const seq = ++saveSettingsSeqRef.current;
            setSettings(updated);
            try {
              const saved = await api.updateSettings(updated);
              if (seq === saveSettingsSeqRef.current) {
                setSettings(saved);
              }
              const { SETTINGS_SEARCH_INDEX } = await import(
                "./settings/settingsIndex"
              );
              const matchIds = Array.isArray(card.metadata?.hudHelpMatchIds)
                ? (card.metadata?.hudHelpMatchIds as string[])
                : [helpAction.settingId];
              const rebuiltMatches = matchIds
                .map((id) => SETTINGS_SEARCH_INDEX.find((e) => e.id === id))
                .filter((e): e is (typeof SETTINGS_SEARCH_INDEX)[number] =>
                  Boolean(e)
                )
                .map((entry) => ({
                  entry,
                  score: 10,
                  currentValueLabel: null,
                  toggleSpec: hudHelpMod.getHudQuickToggleSpec(entry.id),
                }));
              const origPrompt =
                typeof card.metadata?.hudHelpPrompt === "string"
                  ? card.metadata.hudHelpPrompt
                  : "";
              if (rebuiltMatches.length > 0) {
                setCards((prev) =>
                  prev.map((c) =>
                    c.id === card.id
                      ? {
                          ...c,
                          markdown: hudHelpMod.buildHudHelpCardMarkdown(
                            rebuiltMatches,
                            saved
                          ),
                          actions: hudHelpMod.buildHudHelpCardActions(
                            rebuiltMatches[0],
                            null,
                            origPrompt,
                            saved
                          ),
                          updatedAt: new Date().toISOString(),
                        }
                      : c
                  )
                );
              }
              notify(
                `${spec.label} turned ${helpAction.nextValue ? "on" : "off"}`
              );
            } catch (err) {
              if (seq === saveSettingsSeqRef.current) {
                setSettings(prevSettings);
              }
              notify(`Failed to update ${spec.label}: ${String(err)}`);
            }
            return;
          }
          if (helpAction.kind === "applyPatch") {
            const settingsAssistMod = await import("./lib/settingsAssistant");
            const stored = settingsAssistantCardsRef.current.get(
              helpAction.cardId
            );
            const currentSettings = settingsRef.current;
            if (!stored || !currentSettings) return;
            const validated = settingsAssistMod.validateAndApplySettingsPatch(
              currentSettings,
              stored.state.proposedOps
            );
            if (validated.diffs.length === 0) {
              const nextState = {
                ...stored.state,
                applied: true,
                undone: false,
              };
              settingsAssistantCardsRef.current.set(helpAction.cardId, {
                state: nextState,
                prevSettings: stored.prevSettings,
              });
              const updatedCard = settingsAssistMod.buildSettingsAssistantCard(
                helpAction.cardId,
                nextState,
                currentSettings,
                "done"
              );
              setCards((prev) =>
                prev.map((c) => (c.id === helpAction.cardId ? updatedCard : c))
              );
              notify("Settings are already up to date");
              return;
            }
            const prevSettings = currentSettings;
            const seq = ++saveSettingsSeqRef.current;
            setSettings(validated.nextSettings);
            try {
              const saved = await api.updateSettings(validated.nextSettings);
              if (seq === saveSettingsSeqRef.current) {
                setSettings(saved);
              }
              const nextState = {
                ...stored.state,
                diffs: validated.diffs,
                applied: true,
                undone: false,
              };
              settingsAssistantCardsRef.current.set(helpAction.cardId, {
                state: nextState,
                prevSettings,
              });
              const updatedCard = settingsAssistMod.buildSettingsAssistantCard(
                helpAction.cardId,
                nextState,
                saved,
                "done"
              );
              setCards((prev) =>
                prev.map((c) => (c.id === helpAction.cardId ? updatedCard : c))
              );
              const appliedSummary = validated.diffs
                .map((d) => `${d.title}: ${d.afterLabel}`)
                .join("; ");
              settingsAssistantHistoryRef.current = [
                ...settingsAssistantHistoryRef.current.slice(-5),
                {
                  prompt: stored.state.prompt,
                  answer: stored.state.answer,
                  appliedSummary,
                  relatedSettingIds: stored.state.relatedSettingIds,
                  ts: Date.now(),
                },
              ];
              notify(
                validated.diffs.length === 1
                  ? `Updated ${validated.diffs[0].title}`
                  : `Updated ${validated.diffs.length} settings`
              );
            } catch (err) {
              if (seq === saveSettingsSeqRef.current) {
                setSettings(prevSettings);
              }
              notify(`Failed to apply settings: ${String(err)}`);
            }
            return;
          }
          if (helpAction.kind === "undoPatch") {
            const settingsAssistMod = await import("./lib/settingsAssistant");
            const stored = settingsAssistantCardsRef.current.get(
              helpAction.cardId
            );
            const currentSettings = settingsRef.current;
            if (!stored?.prevSettings || !currentSettings) return;
            const restoreTarget = settingsAssistMod.revertSettingsPatch(
              currentSettings,
              stored.prevSettings,
              stored.state.diffs
            );
            const seq = ++saveSettingsSeqRef.current;
            setSettings(restoreTarget);
            try {
              const saved = await api.updateSettings(restoreTarget);
              if (seq === saveSettingsSeqRef.current) {
                setSettings(saved);
              }
              const nextState = {
                ...stored.state,
                applied: false,
                undone: true,
              };
              settingsAssistantCardsRef.current.set(helpAction.cardId, {
                state: nextState,
                prevSettings: null,
              });
              const updatedCard = settingsAssistMod.buildSettingsAssistantCard(
                helpAction.cardId,
                nextState,
                saved,
                "done"
              );
              setCards((prev) =>
                prev.map((c) => (c.id === helpAction.cardId ? updatedCard : c))
              );
              notify("Restored previous settings");
            } catch (err) {
              if (seq === saveSettingsSeqRef.current) {
                setSettings(currentSettings);
              }
              notify(`Failed to undo settings: ${String(err)}`);
            }
            return;
          }
          if (helpAction.kind === "askScreen") {
            setCards((prev) => prev.filter((c) => c.id !== card.id));
            await handleSubmitPrompt(helpAction.prompt, null, {
              bypassHudHelp: true,
            });
            return;
          }
        }
      }
      if (action.kind === "copy") {
        // Clipboard write already ran in HudCardItem; notify backend/MCP listeners silently.
        void api.triggerCardAction(card.id, action.id).catch(() => {});
        return;
      }
      if (action.kind === "replyByVoice") {
        void api.triggerCardAction(card.id, action.id).catch(() => {});
        await handleToggleVoice();
        return;
      }
      try {
        const msg = await api.triggerCardAction(card.id, action.id);
        if (msg && msg !== "Handled in UI") {
          notify(msg);
        }
      } catch (err) {
        notify(String(err));
      }
    },
    [handleSubmitPrompt, handleToggleVoice, notify]
  );

  const handleSpeakCard = useCallback(
    async (cardId: string, text: string) => {
      try {
        await api.speakCardReply(cardId, text);
      } catch (err) {
        notify(`Speech playback failed: ${String(err)}`);
      }
    },
    [notify]
  );

  const handleStopSpeaking = useCallback(() => {
    setTtsSpeakingCardId(null);
    void api.stopTtsSpeech().catch(() => {});
  }, []);

  const handleToggleSpeakAgentReplies = useCallback(async () => {
    if (!settings) return;
    const prevSettings = settings;
    const next = !(prevSettings.speakAgentReplies ?? false);
    const updated: AppSettings = { ...prevSettings, speakAgentReplies: next };
    const seq = ++saveSettingsSeqRef.current;
    setSettings(updated);
    if (!next) {
      setTtsSpeakingCardId(null);
    }
    try {
      const saved = await api.updateSettings(updated);
      if (seq === saveSettingsSeqRef.current) {
        setSettings(saved);
      }
      notify(
        next
          ? "Voice replies ON — Ask HUD answers will be spoken aloud"
          : "Voice replies muted"
      );
    } catch (err) {
      if (seq === saveSettingsSeqRef.current) {
        setSettings(prevSettings);
      }
      notify(`Failed to update voice reply setting: ${String(err)}`);
    }
  }, [settings, notify]);

  const handleCopyAllLogs = async () => {
    if (visibleCards.length === 0) return;
    const formatted = [...visibleCards]
      .reverse()
      .map((c) => {
        const ts = formatShortTime(c.createdAt);
        const meta = c.metadata;
        if (callActive) {
          const question = c.subtitle?.trim();
          const qLine =
            question && question !== "Using visible screen context"
              ? `Q: ${question}\n`
              : "";
          return `[${ts}] ${c.title}\n${qLine}${c.markdown.trim()}`;
        }
        if (c.source === "context-switch") {
          const detail = meta?.clickedElement
            ? ` (Clicked "${meta.clickedElement}")`
            : c.subtitle
              ? ` (${c.subtitle})`
              : "";
          return `[${ts}] ${c.markdown.trim()}${detail}`;
        }
        const subCtx = meta?.contextLabel || meta?.windowTitle;
        const appPart = meta?.appName
          ? subCtx && subCtx !== meta.appName
            ? `${meta.appName} · ${subCtx}`
            : meta.appName
          : null;
        const toPart =
          meta?.talkingTo &&
          meta.talkingTo !== meta.appName &&
          meta.talkingTo !== `${meta.appName} — ${meta.windowTitle}` &&
          meta.talkingTo !== `${meta.appName} · ${meta.contextLabel}`
            ? `→ ${meta.talkingTo}`
            : null;
        const contextStr = [appPart, toPart].filter(Boolean).join(" ");
        return `[${ts}] ${c.title}${contextStr ? ` · ${contextStr}` : ""}\n${c.markdown.trim()}`;
      })
      .join("\n\n---\n\n");
    try {
      await api.copyToClipboard(formatted);
      triggerCopiedAll();
      notify(
        `Copied ${visibleCards.length} log ${visibleCards.length === 1 ? "entry" : "entries"}`
      );
    } catch (err) {
      notify(`Copy failed: ${String(err)}`);
    }
  };

  const livePreviewActive = Boolean(
    showPreview && !compact && !showSettings && permissions?.screenRecording
  );

  const dictateArmed = useMemo(() => {
    if (
      toolOverrides.dictate !== undefined &&
      toolOverrides.dictate !== null
    ) {
      return toolOverrides.dictate;
    }
    if (toolRoute) {
      return toolRoute.dictateReady;
    }
    return !callActive && settings?.activeTarget.kind === "focusedAppPaste";
  }, [toolOverrides.dictate, toolRoute, callActive, settings?.activeTarget.kind]);

  const transcriptOpen = useMemo(() => {
    // Transcript and Queue panes are mutually exclusive; never report both active.
    if (attentionOpen) {
      return false;
    }
    if (
      toolOverrides.transcriptDrawer !== undefined &&
      toolOverrides.transcriptDrawer !== null
    ) {
      return toolOverrides.transcriptDrawer;
    }
    if (callActive) {
      return true;
    }
    if (toolRoute) {
      return toolRoute.transcriptRecommended;
    }
    return false;
  }, [attentionOpen, toolOverrides.transcriptDrawer, toolRoute, callActive]);
  const transcriptOpenRef = useRef(transcriptOpen);
  transcriptOpenRef.current = transcriptOpen;

  // In Transcript and Queue modes, the primary tool owns the full HUD height while
  // Activity Log / Conversation history stays auto-collapsed at the bottom (expandable on demand).
  // Actively streaming live dictation is pinned above the collapsed bar so you never lose sight of it.
  const [transcriptFeedMode, setTranscriptFeedMode] = useState<
    "compact" | "collapsed" | "expanded"
  >("collapsed");
  const [queueFeedMode, setQueueFeedMode] = useState<
    "compact" | "collapsed" | "expanded"
  >("collapsed");

  const hasStreamingAnswerCard = useMemo(
    () =>
      cards.some(
        (c) =>
          c.status === "streaming" &&
          c.source !== "live-dictation" &&
          c.source !== "ask-listening"
      ),
    [cards]
  );

  useEffect(() => {
    if (transcriptOpen && hasStreamingAnswerCard) {
      setTranscriptFeedMode((prev) =>
        prev === "collapsed" ? "compact" : prev
      );
    }
  }, [transcriptOpen, hasStreamingAnswerCard]);

  useEffect(() => {
    if (!transcriptOpen) {
      setTranscriptFeedMode("collapsed");
    }
  }, [transcriptOpen]);

  useEffect(() => {
    if (!attentionOpen) {
      setQueueFeedMode("collapsed");
    }
  }, [attentionOpen]);

  const shortcutBadgesVisible = showShortcutHints || altHeld;

  const handleToggleDashcamPause = useCallback(async () => {
    const currentlyPaused = Boolean(
      dashcamStatus?.paused ?? settingsRef.current?.dashcam?.paused ?? false
    );
    try {
      const nextStatus = await api.setDashcamPaused(!currentlyPaused);
      if (nextStatus) {
        setDashcamStatus(nextStatus);
      }
      saveSettingsSeqRef.current += 1;
      setSettings((prev) =>
        prev
          ? {
              ...prev,
              dashcam: {
                ...DEFAULT_DASHCAM_SETTINGS,
                ...(prev.dashcam ?? {}),
                paused: !currentlyPaused,
              },
            }
          : prev
      );
      notify(
        !currentlyPaused
          ? "Dashcam paused — screen & audio memory halted"
          : "Dashcam resumed — rolling memory live"
      );
    } catch (err) {
      notify(`Failed to toggle Dashcam: ${String(err)}`);
    }
  }, [dashcamStatus?.paused, notify]);

  const handleToggleAlwaysOnMute = useCallback(async () => {
    try {
      const next = await api.toggleAlwaysOnVoiceMute();
      setAlwaysOnVoice(next);
      notify(
        next.muted
          ? "Always-On Voice Type muted — microphone closed"
          : next.armed
            ? `Always-On Voice Type live (${next.reason})`
            : "Always-On Voice Type live — focus any text box to speak"
      );
    } catch (err) {
      notify(`Failed to toggle Always-On Voice: ${String(err)}`);
    }
  }, [notify]);

  const handleToggleDictateVoice = useCallback(async () => {
    setShowSettings(false);
    if (voiceStateRef.current === "listening") {
      await handleToggleVoice();
      return;
    }
    if (toolOverridesRef.current.dictate === false) {
      const nextOverrides: ToolOverrides = {
        ...toolOverridesRef.current,
        dictate: null,
      };
      setToolOverrides(nextOverrides);
      try {
        const route = await api.setToolOverrides(nextOverrides);
        if (route) updateToolRoute(route);
      } catch {
        // best-effort; backend start_voice_recording also clears dictate pause
      }
    }
    await handleToggleVoice();
  }, [handleToggleVoice]);

  const handleToggleFocusedAppVoiceAction = useCallback(async () => {
    const appName = focusedWindow?.appName?.trim();
    if (!appName) return;
    const nextAction: "type" | "ask" = dictateArmed ? "ask" : "type";
    const clearedOverrides: ToolOverrides = {
      ...toolOverridesRef.current,
      dictate: null,
    };
    setToolOverrides(clearedOverrides);
    try {
      const route = await api.setVoiceAppAction(appName, nextAction);
      if (route) {
        updateToolRoute(route);
      }
      notify(
        nextAction === "type"
          ? `${appName} → Voice will type into app`
          : `${appName} → Voice will ask HUD with live page context`
      );
    } catch (err) {
      notify(String(err));
    }
  }, [dictateArmed, focusedWindow?.appName, notify]);

  const handleToggleDictateTool = useCallback(() => {
    const next = !dictateArmed;
    setShowSettings(false);
    const nextOverrides: ToolOverrides = {
      ...toolOverridesRef.current,
      dictate: next,
    };
    setToolOverrides(nextOverrides);
    void api
      .setToolOverrides(nextOverrides)
      .then((route) => {
        if (route) updateToolRoute(route);
      })
      .catch(() => {});
    const current = settingsRef.current;
    if (current) {
      const desiredTarget: AgentTargetKind = next
        ? "focusedAppPaste"
        : current.activeTarget.kind === "focusedAppPaste"
          ? "directVlm"
          : current.activeTarget.kind;
      if (desiredTarget !== current.activeTarget.kind) {
        modeReqIdRef.current += 1;
        const seq = ++saveSettingsSeqRef.current;
        const updated: AppSettings = {
          ...current,
          activeTarget: { ...current.activeTarget, kind: desiredTarget },
        };
        setSettings(updated);
        void api
          .updateSettings(updated)
          .then((saved) => {
            if (seq === saveSettingsSeqRef.current) {
              setSettings(saved);
            }
          })
          .catch(() => {});
      }
    }
  }, [dictateArmed]);

  const handleSetAttentionOpen = useCallback(
    (next: boolean) => {
      if (next) {
        showSettingsRef.current = false;
        setShowSettings(false);
        if (compactRef.current) {
          shortcutsExpandedFromCompactRef.current = false;
          markManualCompactOverrideRef.current();
          compactRef.current = false;
          setCompact(false);
          void api.setCompactMode(false).catch(() => {});
        }
        transcriptOpenRef.current = false;
        // Transcript and Queue panes are mutually exclusive: turning Queue on
        // turns the Transcript pane off so turning Queue off reveals the Activity Log.
        if (toolOverridesRef.current.transcriptDrawer !== false) {
          handleCloseInspect();
          const nextOverrides: ToolOverrides = {
            ...toolOverridesRef.current,
            transcriptDrawer: false,
          };
          toolOverridesRef.current = nextOverrides;
          setToolOverrides(nextOverrides);
          void api
            .setToolOverrides(nextOverrides)
            .then((route) => {
              if (route) updateToolRoute(route);
            })
            .catch(() => {});
        }
      }
      attentionOpenRef.current = next;
      setAttentionOpen(next);
    },
    [handleCloseInspect]
  );

  const handleToggleAttentionTool = useCallback(() => {
    const next =
      compactRef.current || showSettingsRef.current
        ? true
        : !attentionOpenRef.current;
    handleSetAttentionOpen(next);
  }, [handleSetAttentionOpen]);
  toggleAttentionToolRef.current = handleToggleAttentionTool;

  const [recordingConsentOpen, setRecordingConsentOpen] = useState(false);

  const applyToggleTranscriptTool = useCallback((next: boolean) => {
    const reqId = ++callToggleReqIdRef.current;
    showSettingsRef.current = false;
    setShowSettings(false);
    transcriptOpenRef.current = next;
    if (next) {
      if (compactRef.current) {
        shortcutsExpandedFromCompactRef.current = false;
        markManualCompactOverrideRef.current();
        compactRef.current = false;
        setCompact(false);
        void api.setCompactMode(false).catch(() => {});
      }
      attentionOpenRef.current = false;
      setAttentionOpen(false);
    }
    const nextOverrides: ToolOverrides = {
      ...toolOverridesRef.current,
      transcriptDrawer: next,
    };
    toolOverridesRef.current = nextOverrides;
    setToolOverrides(nextOverrides);
    void api
      .setToolOverrides(nextOverrides)
      .then((route) => {
        if (reqId === callToggleReqIdRef.current && route) updateToolRoute(route);
      })
      .catch(() => {});
    if (next) {
      setShowPreview(false);
      if (!callActiveRef.current || callToggleInFlightRef.current) {
        callToggleInFlightRef.current = true;
        void api
          .setCallMode(true)
          .then((active) => {
            if (reqId !== callToggleReqIdRef.current) return;
            callToggleInFlightRef.current = false;
            callActiveRef.current = Boolean(active);
            setCallActive(Boolean(active));
          })
          .catch((err) => {
            if (reqId !== callToggleReqIdRef.current) return;
            callToggleInFlightRef.current = false;
            const reverted: ToolOverrides = {
              ...toolOverridesRef.current,
              transcriptDrawer: false,
            };
            toolOverridesRef.current = reverted;
            transcriptOpenRef.current = false;
            setToolOverrides(reverted);
            void api.setToolOverrides(reverted).catch(() => {});
            notify(
              `Record Mode failed to start: ${err instanceof Error ? err.message : String(err)}`
            );
          });
      }
    } else {
      handleCloseInspect();
      if (callActiveRef.current || callToggleInFlightRef.current) {
        callToggleInFlightRef.current = true;
        void api
          .setCallMode(false)
          .then((active) => {
            if (reqId !== callToggleReqIdRef.current) return;
            callToggleInFlightRef.current = false;
            callActiveRef.current = Boolean(active);
            setCallActive(Boolean(active));
          })
          .catch((err) => {
            if (reqId !== callToggleReqIdRef.current) return;
            callToggleInFlightRef.current = false;
            const reverted: ToolOverrides = {
              ...toolOverridesRef.current,
              transcriptDrawer: true,
            };
            toolOverridesRef.current = reverted;
            transcriptOpenRef.current = true;
            setToolOverrides(reverted);
            void api.setToolOverrides(reverted).catch(() => {});
            notify(
              `Record Mode failed to stop: ${err instanceof Error ? err.message : String(err)}`
            );
          });
      }
    }
  }, [handleCloseInspect, notify]);

  const handleToggleTranscriptTool = useCallback(() => {
    const next =
      compactRef.current || showSettingsRef.current
        ? true
        : !transcriptOpenRef.current;
    if (
      next &&
      settingsRef.current &&
      !settingsRef.current.dashcam?.recordingConsentAcknowledged
    ) {
      if (compactRef.current) {
        shortcutsExpandedFromCompactRef.current = false;
        markManualCompactOverrideRef.current();
        compactRef.current = false;
        setCompact(false);
        void api.setCompactMode(false).catch(() => {});
      }
      setRecordingConsentOpen(true);
      return;
    }
    applyToggleTranscriptTool(next);
  }, [applyToggleTranscriptTool]);

  const handleConfirmRecordingConsent = useCallback(() => {
    setRecordingConsentOpen(false);
    const cur = settingsRef.current;
    if (cur) {
      const acknowledgedAt = new Date().toISOString();
      const nextSettings: AppSettings = {
        ...cur,
        dashcam: {
          ...DEFAULT_DASHCAM_SETTINGS,
          ...(cur.dashcam ?? {}),
          recordingConsentAcknowledged: true,
          recordingConsentAcknowledgedAt: acknowledgedAt,
        },
      };
      settingsRef.current = nextSettings;
      setSettings(nextSettings);
      saveSettingsSeqRef.current += 1;
      void api.updateSettings(nextSettings).catch(() => {});
    }
    applyToggleTranscriptTool(true);
  }, [applyToggleTranscriptTool]);
  toggleTranscriptToolRef.current = handleToggleTranscriptTool;

  const handleSaveRetroactiveClip = useCallback(
    async (lastMinutes: number) => {
      try {
        const flagged = formatFlaggedContext();
        const clip = await api.saveDashcamClip({
          lastMinutes,
          title: focusedWindow?.appName
            ? `${focusedWindow.appName} (last ${lastMinutes}m)`
            : `Dashcam Clip (last ${lastMinutes}m)`,
          flaggedExcerpts: flagged.length > 0 ? flagged : null,
        });
        if (clip) {
          setLastSavedClip(clip);
          notify(
            `Saved last ${lastMinutes}m (${clip.snapshotCount} snaps · ${clip.transcriptCount} lines)`
          );
        }
      } catch (err) {
        notify(`Save clip failed: ${String(err)}`);
      }
    },
    [focusedWindow?.appName, formatFlaggedContext, notify]
  );

  const errorToastActive = isErrorMessage(toast);
  const bannerMessage = errorToastActive ? toast : voiceMessage || toast;

  const focusedAppName = focusedWindow?.appName?.trim() || "";
  const focusedWindowTitle = focusedWindow?.windowTitle?.trim() || "";
  const focusedContextLabel = focusedWindow?.contextLabel?.trim() || "";
  const focusedContextKey = focusedWindow?.contextKey?.trim() || "";
  const focusedContextPalette = getContextPalette(
    focusedContextKey || focusedContextLabel || focusedAppName
  );
  const focusedSubContextInfo = resolveDistinctSubContext(
    focusedAppName,
    focusedContextLabel,
    focusedWindowTitle
  );
  const focusedSubContext = focusedSubContextInfo.label;
  const focusedSubContextIsStructured = focusedSubContextInfo.isStructured;
  const focusedSubContextChip = focusedSubContext
    ? formatContextChipParts(focusedAppName, focusedSubContext, {
        includeApp: false,
      })
    : null;
  const showContextSwitchesInActivityLog = Boolean(
    settings?.showContextSwitchesInActivityLog
  );

  // Unified HUD feed: all conversation, Ask, and dictation cards live together
  // without mode walls (only optional context-switch noise stays gated by setting).
  const modeCards = useMemo(
    () =>
      cards.filter(
        (card) =>
          showContextSwitchesInActivityLog || card.source !== "context-switch"
      ),
    [cards, showContextSwitchesInActivityLog]
  );

  const visibleCards = useMemo(() => {
    if (
      transcriptOpen ||
      feedContextFilter !== "current" ||
      (!focusedContextKey && !focusedAppName)
    ) {
      return modeCards;
    }
    return modeCards.filter((card) => {
      if (card.source === "hud-help") {
        return true;
      }
      if (
        card.status === "streaming" &&
        (card.source === "ask-listening" || card.source === "live-dictation")
      ) {
        return true;
      }
      return cardMatchesFocusedContext(
        card.metadata,
        focusedWindow,
        focusedWindowRedacted
      );
    });
  }, [
    modeCards,
    transcriptOpen,
    feedContextFilter,
    focusedContextKey,
    focusedAppName,
    focusedWindow,
    focusedWindowRedacted,
  ]);

  const latestDictationCard = useMemo(
    () =>
      cards.find(
        (c) =>
          c.source === "live-dictation" ||
          c.title.toLowerCase().includes("dictat") ||
          c.metadata?.targetMode === "focusedAppPaste"
      ) ?? null,
    [cards]
  );

  const compactDictationHasAlert = Boolean(
    latestDictationCard?.metadata?.dictationDroppedWords?.length ||
      latestDictationCard?.metadata?.dictationAnomalies?.some((a) =>
        a.startsWith("failed_injections:")
      )
  );

  const activeAskListeningCard = useMemo(
    () =>
      cards.find(
        (c) => c.source === "ask-listening" && c.status === "streaming"
      ) ?? null,
    [cards]
  );

  const activeLiveVoiceCard = useMemo(
    () =>
      cards.find(
        (c) =>
          c.status === "streaming" &&
          (c.source === "live-dictation" || c.source === "ask-listening")
      ) ?? null,
    [cards]
  );

  const activeAutoSendCard = useMemo(
    () =>
      cards.find(
        (c) =>
          c.status === "streaming" &&
          (Boolean(c.metadata?.autoSendArmedOnly) ||
            (typeof c.metadata?.autoSendTotalMs === "number" &&
              c.metadata.autoSendTotalMs > 0))
      ) ?? null,
    [cards]
  );

  const activeAutoSendArmedOnly = Boolean(
    activeAutoSendCard?.metadata?.autoSendArmedOnly
  );
  const activeAutoSendTotalMs =
    !activeAutoSendArmedOnly &&
    typeof activeAutoSendCard?.metadata?.autoSendTotalMs === "number" &&
    activeAutoSendCard.metadata.autoSendTotalMs > 0 &&
    typeof activeAutoSendCard?.metadata?.autoSendStartedAtMs === "number"
      ? activeAutoSendCard.metadata.autoSendTotalMs
      : null;
  const activeAutoSendStartedAtMs =
    activeAutoSendTotalMs !== null &&
    typeof activeAutoSendCard?.metadata?.autoSendStartedAtMs === "number"
      ? activeAutoSendCard.metadata.autoSendStartedAtMs
      : null;

  const handleToggleDictateToolClick = useCallback(() => {
    void handleToggleDictateVoice();
  }, [handleToggleDictateVoice]);

  const handleToggleAlwaysOnMuteClick = useCallback(() => {
    void handleToggleAlwaysOnMute();
  }, [handleToggleAlwaysOnMute]);

  const isReadingAppFocused = useMemo(
    () => isReadingAppName(focusedAppName),
    [focusedAppName]
  );

  const handleAskAboutPage = useCallback(() => {
    handleQuickPrompt(PAGE_LOOKING_AT_PROMPT);
  }, [handleQuickPrompt]);

  const handleCompactPrimaryAction = useCallback(() => {
    if (isReadingAppName(focusedWindow?.appName)) {
      handleQuickPrompt(PAGE_LOOKING_AT_PROMPT);
      return;
    }
    void handleQuickPrompt();
  }, [focusedWindow?.appName, handleQuickPrompt]);

  const handleToggleShortcutHints = useCallback(() => {
    const currentlyVisible =
      showShortcutHintsRef.current &&
      !compactRef.current &&
      !showSettingsRef.current;
    if (currentlyVisible) {
      showShortcutHintsRef.current = false;
      setShowShortcutHints(false);
      if (shortcutsExpandedFromCompactRef.current) {
        shortcutsExpandedFromCompactRef.current = false;
        compactRef.current = true;
        setCompact(true);
      }
      return;
    }
    if (compactRef.current) {
      shortcutsExpandedFromCompactRef.current = true;
      markManualCompactOverrideRef.current();
      compactRef.current = false;
      setCompact(false);
      void api.setCompactMode(false).catch(() => {});
    }
    if (showSettingsRef.current) {
      showSettingsRef.current = false;
      setShowSettings(false);
    }
    showShortcutHintsRef.current = true;
    setShowShortcutHints(true);
  }, []);
  toggleShortcutHintsRef.current = handleToggleShortcutHints;

  const handleToggleSettings = useCallback(() => {
    const next = !showSettingsRef.current;
    if (next) {
      shortcutsExpandedFromCompactRef.current = false;
      showShortcutHintsRef.current = false;
      setShowShortcutHints(false);
      if (activeDevPreviewRef.current) {
        setSettingsInitialTab("developer");
        setSettingsInitialSettingId("dev-preview-triggers");
        setSettingsJumpNonce((n) => n + 1);
      }
    }
    showSettingsRef.current = next;
    setShowSettings(next);
  }, []);

  const handleOpenDevPreviewSettings = useCallback(() => {
    if (compactRef.current) {
      markManualCompactOverrideRef.current();
      compactRef.current = false;
      setCompact(false);
      void api.setCompactMode(false).catch(() => {});
    }
    shortcutsExpandedFromCompactRef.current = false;
    showShortcutHintsRef.current = false;
    setShowShortcutHints(false);
    setSettingsInitialTab("developer");
    setSettingsInitialSettingId("dev-preview-triggers");
    setSettingsJumpNonce((n) => n + 1);
    showSettingsRef.current = true;
    setShowSettings(true);
  }, []);

  const handleTriggerDevPreview = useCallback(
    async (scenario: DevPreviewScenario, closeSettings: boolean) => {
      const msg = await api.triggerDevPreview(scenario);
      activeDevPreviewRef.current = scenario;
      setActiveDevPreview(scenario);
      if (closeSettings) {
        if (compactRef.current) {
          shortcutsExpandedFromCompactRef.current = false;
          markManualCompactOverrideRef.current();
          compactRef.current = false;
          setCompact(false);
          void api.setCompactMode(false).catch(() => {});
        }
        showSettingsRef.current = false;
        setShowSettings(false);
        if (scenario === "attention_queue") {
          handleSetAttentionOpen(true);
        } else if (scenario === "call_transcript") {
          attentionOpenRef.current = false;
          setAttentionOpen(false);
          transcriptOpenRef.current = true;
          const nextOverrides: ToolOverrides = {
            ...toolOverridesRef.current,
            transcriptDrawer: true,
          };
          toolOverridesRef.current = nextOverrides;
          setToolOverrides(nextOverrides);
        } else if (scenario !== "anchor_pill") {
          attentionOpenRef.current = false;
          setAttentionOpen(false);
          setFeedContextFilter("all");
          if (transcriptOpenRef.current && !callActiveRef.current) {
            transcriptOpenRef.current = false;
            const nextOverrides: ToolOverrides = {
              ...toolOverridesRef.current,
              transcriptDrawer: false,
            };
            toolOverridesRef.current = nextOverrides;
            setToolOverrides(nextOverrides);
          }
        }
      }
      return msg;
    },
    [handleSetAttentionOpen]
  );

  const handleClearDevPreviews = useCallback(async () => {
    const count = await api.clearDevPreviews();
    activeDevPreviewRef.current = null;
    setActiveDevPreview(null);
    setTranscripts((prev) =>
      prev.filter((seg) => !seg.id.startsWith("dev-preview-"))
    );
    if (!callActiveRef.current) {
      setCallInterim({ system: "", systemAt: 0, user: "", userAt: 0 });
      if (toolOverridesRef.current.transcriptDrawer === true) {
        transcriptOpenRef.current = false;
        const nextOverrides: ToolOverrides = {
          ...toolOverridesRef.current,
          transcriptDrawer: false,
        };
        toolOverridesRef.current = nextOverrides;
        setToolOverrides(nextOverrides);
      }
    }
    if (attentionOpenRef.current) {
      handleSetAttentionOpen(false);
    }
    return count;
  }, [handleSetAttentionOpen]);

  const handleAskDraft = useCallback(
    (draft: string) => {
      void handleSubmitPrompt(draft).catch(() => {});
    },
    [handleSubmitPrompt]
  );

  const handleClearAutoFlag = useCallback(() => {
    setAutoFlagCardId(null);
  }, []);

  const activeSendKeywords = useMemo(() => {
    if (
      settings?.stt.provider !== "localWhisper" ||
      !(settings?.stt.askSendKeywordEnabled ?? true)
    ) {
      return [];
    }
    return parseSendKeywordOptions(
      settings?.stt.askSendKeyword ?? DEFAULT_ASK_SEND_KEYWORD,
      2
    );
  }, [
    settings?.stt.provider,
    settings?.stt.askSendKeywordEnabled,
    settings?.stt.askSendKeyword,
  ]);
  const activeSendKeywordOptions = useMemo(
    () => formatQuotedKeywordOptions(activeSendKeywords),
    [activeSendKeywords]
  );

  const handleSendActiveAskVoice = useCallback(() => {
    void api.sendActiveAskVoice().catch((err) => {
      notify(`Failed to send spoken prompt: ${String(err)}`);
    });
  }, [notify]);

  const handleCancelActiveAutoSend = useCallback(() => {
    void api.cancelActiveAutoSend().catch((err) => {
      notify(`Failed to cancel auto-send: ${String(err)}`);
    });
  }, [notify]);

  const compactDisplayText =
    voiceState === "listening" || voiceState === "transcribing"
      ? compactLiveText
      : compactDictationLinger || "";

  const showCompactDictationStrip = Boolean(
    compact &&
      (voiceState === "listening" ||
        voiceState === "transcribing" ||
        Boolean(compactDictationLinger))
  );

  const {
    ambientSuggestion,
    showCompactAmbientStrip,
    showExpandedAmbientInsight,
    showExpandedAmbientBanner,
    markManualCompactOverride,
    handleOpenAmbientSuggestion,
    handleAskAmbientInsight,
    handleCollapseAmbientInsight,
    handleDismissAmbientInsight,
    handleSendAmbientToHud,
  } = useAmbientMorphingHud({
    settings,
    focusedWindow,
    focusedAppName,
    focusedWindowRedacted,
    scenario: toolRoute?.scenario ?? null,
    dictateArmed,
    callActive,
    compact,
    compactRef,
    setCompact,
    showSettings,
    setShowSettings,
    isStreaming,
    showCompactDictationStrip,
    notify,
  });
  markManualCompactOverrideRef.current = markManualCompactOverride;

  const handleOpenManualFeedbackFromCompact = useCallback(async () => {
    if (!recentSubmittedFeedback) return;
    const cardId = recentSubmittedFeedback.cardId;
    dismissSubmitFeedback();
    showSettingsRef.current = false;
    setShowSettings(false);
    if (!visibleCards.some((c) => c.id === cardId)) {
      setFeedContextFilter("all");
    }
    setAutoFlagCardId(cardId);
    if (compact) {
      markManualCompactOverride();
      setCompact(false);
      await api.setCompactMode(false);
    }
  }, [
    compact,
    dismissSubmitFeedback,
    markManualCompactOverride,
    recentSubmittedFeedback,
    visibleCards,
  ]);

  const handleThumbsUpFromCompact = useCallback(async () => {
    if (!latestDictationCard) return;
    await handleFlagDictationDrop({
      cardId: latestDictationCard.id,
      expectedNote: null,
      correctedText: null,
      feedbackTags: [POSITIVE_FEEDBACK_TAG],
    });
  }, [handleFlagDictationDrop, latestDictationCard]);

  const handleToggleCompact = useCallback(async () => {
    const next = !compactRef.current;
    shortcutsExpandedFromCompactRef.current = false;
    markManualCompactOverride();
    compactRef.current = next;
    setCompact(next);
    if (next) {
      showSettingsRef.current = false;
      setShowSettings(false);
      showShortcutHintsRef.current = false;
      setShowShortcutHints(false);
      return;
    }
    await api.setCompactMode(false);
  }, [markManualCompactOverride]);

  const handleFlagFromCompact = useCallback(async () => {
    if (!latestDictationCard) return;
    if (voiceStateRef.current !== "idle") {
      await handleFlagDictationDrop({
        cardId: latestDictationCard.id,
        expectedNote: null,
        correctedText: null,
      });
      return;
    }
    showSettingsRef.current = false;
    setShowSettings(false);
    if (!visibleCards.some((c) => c.id === latestDictationCard.id)) {
      setFeedContextFilter("all");
    }
    setAutoFlagCardId(latestDictationCard.id);
    if (compact) {
      markManualCompactOverride();
      setCompact(false);
      await api.setCompactMode(false);
    }
  }, [
    compact,
    handleFlagDictationDrop,
    latestDictationCard,
    markManualCompactOverride,
    visibleCards,
  ]);

  const compactBannerMessage =
    errorToastActive
      ? toast
      : voiceState === "error"
        ? voiceMessage || toast
        : toast;

  const showCompactVoiceFlagStrip = Boolean(compact && devFlagCapture?.active);
  const showCompactSubmitFeedbackStrip = Boolean(
    compact &&
      recentSubmittedFeedback &&
      !showCompactVoiceFlagStrip &&
      !activeAskListeningCard &&
      !activeAutoSendCard
  );
  const showCompactAutoNextToast = Boolean(
    compact &&
      autoNextToast &&
      !showCompactDictationStrip &&
      !showCompactVoiceFlagStrip &&
      !showCompactSubmitFeedbackStrip
  );
  const showCompactBannerStrip = Boolean(
    compact &&
      compactBannerMessage &&
      !showCompactDictationStrip &&
      !showCompactVoiceFlagStrip &&
      !showCompactSubmitFeedbackStrip &&
      !showCompactAutoNextToast
  );
  const compactDictationHasQuickActions = Boolean(
    showCompactDictationStrip &&
      voiceState === "listening" &&
      (activeAskListeningCard || activeAutoSendCard)
  );
  const compactPinnedSessionActive = Boolean(dashcamStatus?.activeSessionId);
  const compactShowClickThroughStrip = Boolean(
    compact && settings?.clickThrough
  );
  const compactShowAttentionBadge = Boolean(
    compact && attentionQueue.totalCount > 0
  );

  const compactMetrics = computeCompactHudMetrics({
    showDictationStrip: showCompactDictationStrip,
    dictationHasQuickActions: compactDictationHasQuickActions,
    dictationHasAlert: Boolean(
      showCompactDictationStrip &&
        !activeAskListeningCard &&
        latestDictationCard &&
        compactDictationHasAlert &&
        !(compactFlagSaved || latestDictationCard.metadata?.dictationFlaggedPath)
    ),
    showAmbientStrip: showCompactAmbientStrip,
    showVoiceFlagStrip: showCompactVoiceFlagStrip,
    voiceFlagTranscribing: devFlagCapture?.phase === "transcribing",
    showSubmitFeedbackStrip: showCompactSubmitFeedbackStrip,
    submitFeedbackExpanded: Boolean(recentSubmittedFeedback?.expandedDown),
    showAutoNextToast: showCompactAutoNextToast,
    showBannerStrip: showCompactBannerStrip,
    showClickThroughStrip: compactShowClickThroughStrip,
    showAttentionBadge: compactShowAttentionBadge,
    pinnedSessionActive: compactPinnedSessionActive,
  });
  const compactHasBody = compactMetrics.hasBody;

  useEffect(() => {
    if (!compact) return;
    void api.setCompactMode(true, compactMetrics.height, compactMetrics.width);
  }, [compact, compactMetrics.height, compactMetrics.width]);

  const lastHudWindowSizeRef = useRef<HudWindowSizePreset | null>(null);
  useEffect(() => {
    if (!settings) return;
    const preset: HudWindowSizePreset = settings.hudWindowSize ?? "standard";
    const prev = lastHudWindowSizeRef.current;
    if (prev === preset) return;
    lastHudWindowSizeRef.current = preset;
    // `tauri.conf.json` already launches at `"standard"` (560x720), so only
    // resize on first hydration when a non-standard preset is saved; always
    // resize immediately whenever the user switches presets during the session.
    const shouldResizeNow = !compact && (prev !== null || preset !== "standard");
    void api.applyHudWindowSizePreset?.(preset, {
      applyImmediately: shouldResizeNow,
    });
  }, [settings, settings?.hudWindowSize, compact]);

  useLayoutEffect(() => {
    if (!showCompactDictationStrip) return;
    const el = compactLiveScrollRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [
    showCompactDictationStrip,
    compactDisplayText,
    voiceState,
    showCompactSubmitFeedbackStrip,
  ]);

  hudLocalShortcutsRef.current = {
    isStreaming,
    hasVisibleCards: visibleCards.length > 0 && !compact,
    canToggleVoiceAction: Boolean(
      !focusedWindowRedacted && focusedAppName && !isBackgroundTerminalTarget
    ),
    leaderRawShortcut: settings?.hotkeys?.toggleShortcutHints || "Alt+S",
    onCancelStream: () => void handleCancelStream(),
    onToggleDashcamPause: () => void handleToggleDashcamPause(),
    onSaveClip: () => void handleSaveRetroactiveClip(5),
    onTogglePreview: () => void handleTogglePreview(),
    onToggleCompact: () => void handleToggleCompact(),
    onToggleVoiceAction: () => void handleToggleFocusedAppVoiceAction(),
    onCopyBrief: () => void handleCopyAgentBrief(),
    onCopyLogs: () => void handleCopyAllLogs(),
    onClearLogs: () => void handleClearCards(),
    onNextAttentionItem: () => void api.focusNextAttentionItem(),
    onToggleAutoNext: () =>
      void handleSetAutoNextForApp(!(attentionQueue.flowAutoAdvance ?? true)),
    onToggleVoiceMuteOrPtt: () =>
      alwaysOnVoice?.enabled
        ? void handleToggleAlwaysOnMute()
        : void handleToggleVoice(),
    onToggleAttentionQueue: () => handleToggleAttentionTool(),
    onToggleTranscript: () => handleToggleTranscriptTool(),
    onToggleStealth: () => void handleToggleStealth(),
  };

  return (
    <div
      data-tauri-drag-region={compact ? "deep" : undefined}
      className={`flex h-full w-full select-none ${
        compact
          ? "flex-col justify-start p-1 cursor-grab active:cursor-grabbing"
          : "flex-row gap-1.5 p-1.5"
      }`}
    >
      {/* Floating Vertical Tool Boxes on the left of the entire HUD box */}
      {!compact && (
        <DashcamToolRail
          dashcamStatus={dashcamStatus}
          toolRoute={toolRoute}
          alwaysOnVoice={alwaysOnVoice}
          voiceState={voiceState}
          dictateArmed={dictateArmed}
          transcriptOpen={transcriptOpen}
          callPaused={callPaused}
          attentionOpen={attentionOpen}
          attentionCount={attentionQueue.totalCount}
          attentionActiveWatches={attentionQueue.activeWatches}
          attentionTopPriority={attentionQueue.items[0]?.priority ?? null}
          callSpeechActive={Boolean(
            callInterim.system.trim() || callInterim.user.trim()
          )}
          shortcutBadgesVisible={shortcutBadgesVisible}
          hotkeyLabels={hotkeyLabels}
          onToggleDictateTool={handleToggleDictateToolClick}
          onToggleAlwaysOnMute={handleToggleAlwaysOnMuteClick}
          onToggleTranscriptTool={handleToggleTranscriptTool}
          onToggleAttentionTool={handleToggleAttentionTool}
        />
      )}

      <div
        className={`relative flex min-w-0 flex-col overflow-hidden border bg-[#0c0f16]/[0.97] transition-colors ${
          compact
            ? "flex-none rounded-xl shadow-[0_2px_6px_rgba(0,0,0,0.42)]"
            : "flex-1 rounded-2xl shadow-2xl"
        } ${
          voiceState === "listening"
            ? "border-rose-400/55"
            : settings?.excludeFromCapture
              ? "border-purple-400/40"
              : transcriptOpen
                ? callPaused
                  ? "border-amber-400/35"
                  : "border-emerald-400/35"
                : attentionOpen
                  ? "border-amber-400/30"
                  : "border-white/14"
        }`}
      >
        {/* Slim Uncluttered Top Bar (Dashcam status + Ghost mode + Utilities) */}
        <DashcamHeader
          settings={settings}
          dashcamStatus={dashcamStatus}
          alwaysOnVoice={alwaysOnVoice}
          voiceState={voiceState}
          dictateArmed={dictateArmed}
          compact={compact}
          compactHasBody={compactHasBody}
          focusedAppName={focusedAppName}
          focusedWindowRedacted={focusedWindowRedacted}
          showPreview={showPreview}
          showSettings={showSettings}
          shortcutBadgesVisible={shortcutBadgesVisible}
          attentionCount={attentionQueue.totalCount}
          attentionTopPriority={attentionQueue.items[0]?.priority ?? null}
          onOpenAttention={() => {
            handleSetAttentionOpen(true);
            if (compact) {
              void handleToggleCompact();
            }
          }}
          hotkeyLabels={hotkeyLabels}
          onToggleDashcamPause={handleToggleDashcamPause}
          onToggleAlwaysOnMute={handleToggleAlwaysOnMuteClick}
          onToggleVoice={handleToggleVoice}
          onCompactPrimaryAction={handleCompactPrimaryAction}
          onToggleShortcutHints={handleToggleShortcutHints}
          onTogglePreview={handleTogglePreview}
          onToggleStealth={handleToggleStealth}
          onToggleSettings={handleToggleSettings}
          onToggleCompact={handleToggleCompact}
        />

        {/* Focused App Band — shown when expanded; collapsed HUD merges app indicator into the single mini bar */}
        {!compact && (
          <div
            className={`flex min-w-0 shrink-0 items-center justify-between gap-2 border-b px-2.5 py-1.5 text-[11px] transition-colors ${
            focusedWindowRedacted
              ? "border-amber-400/25 bg-amber-950/35 text-amber-100"
              : dictateArmed
                ? "border-amber-400/15 bg-amber-500/[0.06] text-slate-200"
                : transcriptOpen
                  ? "border-emerald-400/15 bg-emerald-500/[0.05] text-slate-200"
                  : "border-white/8 bg-[#111622] text-slate-200"
          }`}
          title={
            focusedWindow
              ? [focusedAppName, focusedSubContext, focusedWindow.url]
                  .filter(Boolean)
                  .join(" · ")
              : "Detecting focused app..."
          }
        >
          <div className="flex min-w-0 flex-1 items-center gap-1.5 overflow-hidden">
            {!focusedWindowRedacted &&
            focusedAppName &&
            !isBackgroundTerminalTarget ? (
              <button
                type="button"
                data-testid="voice-app-action-toggle"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => void handleToggleFocusedAppVoiceAction()}
                title={
                  dictateArmed
                    ? `Voice types into ${focusedAppName}. Click or press ${hotkeyLabels.toggleVoiceAction} to switch ${focusedAppName} to Ask HUD (with live page context).`
                    : `Voice asks HUD about ${focusedAppName} using live page context. Click or press ${hotkeyLabels.toggleVoiceAction} to switch ${focusedAppName} to Type.`
                }
                className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border px-1.5 py-[1px] text-[10px] font-semibold tracking-tight transition ${
                  dictateArmed
                    ? "border-amber-400/35 bg-amber-500/15 text-amber-100 hover:border-amber-400/55 hover:bg-amber-500/25"
                    : "border-sky-400/35 bg-sky-500/15 text-sky-100 hover:border-sky-400/55 hover:bg-sky-500/25"
                }`}
              >
                <span>{dictateArmed ? "⌨ Typing into" : "✦ Ask about"}</span>
                {shortcutBadgesVisible && (
                  <Keycap
                    label={hotkeyLabels.toggleVoiceAction}
                    size="xs"
                    tone={dictateArmed ? "amber" : "sky"}
                  />
                )}
              </button>
            ) : (
              <>
                {focusedWindowRedacted ? (
                  <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-amber-300" />
                ) : (
                  <AppWindow
                    className={`h-3.5 w-3.5 shrink-0 ${
                      dictateArmed
                        ? "text-amber-300"
                        : transcriptOpen
                          ? "text-emerald-300"
                          : "text-sky-300"
                    }`}
                  />
                )}
                <span
                  className={`shrink-0 whitespace-nowrap text-[10px] font-medium uppercase tracking-wide ${
                    focusedWindowRedacted
                      ? "text-amber-300"
                      : dictateArmed
                        ? "text-amber-200/90"
                        : transcriptOpen
                          ? "text-emerald-200/85"
                          : "text-slate-400"
                  }`}
                >
                  {focusedWindowRedacted
                    ? "Private"
                    : dictateArmed
                      ? "Typing into"
                      : settings?.activeTarget.kind === "focusedAppAiDraft"
                        ? "Drafting to"
                        : !transcriptOpen && focusedAppName
                          ? "Ask about"
                          : "Focused"}
                </span>
              </>
            )}

            <span
              className={`truncate font-semibold text-white ${
                focusedSubContext ? "max-w-[45%] shrink-0" : "min-w-0"
              }`}
            >
              {focusedAppName || "No app detected"}
            </span>

            {focusedSubContext && focusedSubContextChip && (
              <>
                <span className="shrink-0 text-slate-600">·</span>
                <span
                  className={`inline-flex min-w-0 flex-1 items-center gap-1.5 overflow-hidden rounded px-1.5 py-[1px] text-[10.5px] font-medium ${
                    focusedSubContextIsStructured
                      ? `border ${focusedContextPalette.pill}`
                      : "text-slate-300"
                  }`}
                >
                  {focusedSubContextIsStructured && (
                    <span
                      className={`h-1.5 w-1.5 shrink-0 rounded-full ${focusedContextPalette.dot}`}
                      aria-hidden="true"
                    />
                  )}
                  <span className="min-w-0 truncate">
                    {focusedSubContextChip.primary}
                  </span>
                  {focusedSubContextChip.secondary && (
                    <span className="shrink-0 max-w-[34%] truncate text-[9.5px] opacity-60">
                      {focusedSubContextChip.secondary}
                    </span>
                  )}
                </span>
              </>
            )}
          </div>

          <div className="flex shrink-0 items-center gap-1">
            {toolRoute &&
              toolRoute.scenario !== "general" &&
              !focusedWindowRedacted && (
                <span
                  data-testid="scenario-badge"
                  title={toolRoute.reason}
                  className={`shrink-0 rounded-full border px-1.5 py-[1px] text-[9.5px] font-medium capitalize ${
                    toolRoute.scenario === "meeting"
                      ? "border-emerald-400/35 bg-emerald-500/15 text-emerald-200"
                      : "border-amber-400/35 bg-amber-500/15 text-amber-200"
                  }`}
                >
                  {toolRoute.scenario}
                </span>
              )}

            {focusedWindowRedacted ? (
              <span
                className="shrink-0 rounded-full border border-amber-400/35 bg-amber-500/15 px-1.5 py-[1px] text-[9.5px] font-medium text-amber-200"
                title={
                  focusedWindowRedactionReason || "Capture paused for privacy"
                }
              >
                Paused
              </span>
            ) : (
              isBackgroundTerminalTarget &&
              !(
                focusedAppName &&
                (activeTargetBadge
                  .toLowerCase()
                  .includes(focusedAppName.toLowerCase()) ||
                  (focusedSubContext &&
                    activeTargetBadge
                      .toLowerCase()
                      .includes(focusedSubContext.toLowerCase())))
              ) && (
                <span
                  className="max-w-[115px] shrink-0 truncate rounded-full border border-emerald-400/30 bg-emerald-500/12 px-1.5 py-[1px] text-[9.5px] font-medium text-emerald-200"
                  title={`Routing output to ${activeTargetBadge}`}
                >
                  → {activeTargetBadge}
                </span>
              )
            )}
          </div>
        </div>
        )}

        {/* 1-Click Browser Page Shortcut Bar — always reachable on Chrome / browsers */}
        {!compact &&
          !showSettings &&
          !focusedWindowRedacted &&
          isReadingAppFocused && (
            <div
              data-testid="browser-page-shortcut-bar"
              className="flex shrink-0 items-center gap-1.5 border-b border-white/8 bg-sky-500/[0.06] px-2.5 py-1"
            >
              <button
                type="button"
                data-testid="ask-page-shortcut-btn"
                onMouseDown={(e) => e.preventDefault()}
                onClick={handleAskAboutPage}
                disabled={isStreaming}
                title={`Ask what you're looking at on this page (${hotkeyLabels.captureAsk})`}
                className="inline-flex min-w-0 flex-1 items-center justify-between gap-1.5 rounded-lg border border-sky-400/30 bg-sky-500/15 px-2 py-1 text-left text-[11px] font-medium text-sky-100 transition hover:border-sky-400/50 hover:bg-sky-500/25 hover:text-white disabled:opacity-50"
              >
                <span className="inline-flex min-w-0 items-center gap-1.5">
                  <Sparkles className="h-3 w-3 shrink-0 text-sky-300" />
                  <span className="truncate">{PAGE_LOOKING_AT_PROMPT}</span>
                </span>
                <Keycap
                  label={hotkeyLabels.captureAsk}
                  size="xs"
                  tone="sky"
                  className="shrink-0"
                />
              </button>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => handleQuickPrompt("Summarize this page")}
                disabled={isStreaming}
                title="Summarize this page"
                className="inline-flex shrink-0 items-center rounded-lg border border-white/10 bg-white/[0.04] px-2 py-1 text-[10.5px] font-medium text-slate-300 transition hover:border-sky-400/35 hover:bg-sky-500/15 hover:text-sky-100 disabled:opacity-50"
              >
                Summarize
              </button>
            </div>
          )}

        {/* Compact Live Dictation / Ask HUD Strip — shows live speech when HUD is collapsed */}
        {showCompactDictationStrip &&
          (() => {
            const showCompactSendBtn = Boolean(
              (activeAskListeningCard || activeAutoSendCard) &&
                voiceState === "listening"
            );
            const showCompactCancelBtn = Boolean(
              activeAutoSendCard && voiceState === "listening"
            );
            const compactCardFlagged = Boolean(
              compactFlagSaved ||
                latestDictationCard?.metadata?.dictationFlaggedPath
            );
            const suppressDuplicateSubmitFeedback = Boolean(
              showCompactSubmitFeedbackStrip && voiceState === "idle"
            );
            const showCompactThumbsUpBtn = Boolean(
              !activeAskListeningCard &&
                latestDictationCard &&
                voiceState === "idle" &&
                !latestDictationCard.metadata?.dictationFlaggedPath &&
                !suppressDuplicateSubmitFeedback
            );
            const showCompactFlagBtn = Boolean(
              !activeAskListeningCard &&
                latestDictationCard &&
                (!suppressDuplicateSubmitFeedback ||
                  (compactDictationHasAlert && !compactCardFlagged))
            );
            const showCompactStopBtn = voiceState === "listening";
            const hasCompactActions =
              showCompactSendBtn ||
              showCompactCancelBtn ||
              showCompactThumbsUpBtn ||
              showCompactFlagBtn ||
              showCompactStopBtn;

            return (
              <div
                data-testid="compact-dictation-strip"
                className={`relative flex h-[52px] shrink-0 items-center gap-2 border-t px-2.5 py-1.5 transition-colors ${
                  voiceState === "listening"
                    ? activeAskListeningCard
                      ? "border-sky-400/30 bg-sky-950/45 text-sky-50"
                      : "border-rose-400/25 bg-rose-950/35 text-rose-50"
                    : voiceState === "transcribing"
                      ? "border-amber-400/25 bg-amber-950/30 text-amber-50"
                      : "border-emerald-400/25 bg-emerald-950/25 text-emerald-50"
                }`}
              >
                <div className="shrink-0">
                  {activeAutoSendCard && voiceState === "listening" ? (
                    <AutoSendRing
                      startedAtMs={activeAutoSendStartedAtMs}
                      totalMs={activeAutoSendTotalMs}
                      armedOnly={activeAutoSendArmedOnly}
                      size={24}
                    />
                  ) : voiceState === "listening" ? (
                    <span
                      className={`inline-flex h-5 w-5 items-center justify-center rounded-full ${
                        activeAskListeningCard
                          ? "bg-sky-500/25 text-sky-300"
                          : "bg-rose-500/20 text-rose-300"
                      }`}
                    >
                      <Mic className="h-3 w-3 animate-pulse" />
                    </span>
                  ) : voiceState === "transcribing" ? (
                    <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-amber-500/20 text-amber-300">
                      <Loader2 className="h-3 w-3 animate-spin" />
                    </span>
                  ) : (
                    <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-emerald-500/20 text-emerald-300">
                      <Check className="h-3 w-3" />
                    </span>
                  )}
                </div>
                <div
                  ref={compactLiveScrollRef}
                  data-testid="compact-dictation-text"
                  className="hud-scroll-hidden max-h-[36px] min-w-0 flex-1 overflow-y-auto text-[12px] leading-[18px] select-text"
                >
                  {compactDisplayText ? (
                    <span className="block whitespace-pre-wrap break-words font-medium leading-[18px] text-white">
                      {compactDisplayText}
                    </span>
                  ) : (
                    <span className="block italic leading-[18px] text-slate-400">
                      {voiceState === "listening"
                        ? activeAskListeningCard
                          ? activeSendKeywordOptions
                            ? `Ask HUD · press ${hotkeyLabels.sendAsk} or say ${activeSendKeywordOptions} to send`
                            : `Ask HUD · press ${hotkeyLabels.sendAsk} to send`
                          : "Listening…"
                        : voiceState === "transcribing"
                          ? "Finishing…"
                          : ""}
                    </span>
                  )}
                </div>
                {hasCompactActions && (
                  <div className="flex shrink-0 items-center gap-1">
                    {showCompactSendBtn && (
                      <button
                        type="button"
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={handleSendActiveAskVoice}
                        aria-label={`Send now (${hotkeyLabels.sendAsk})`}
                        title={`Send now (${hotkeyLabels.sendAsk})`}
                        className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-sky-400/40 bg-sky-500/25 px-1.5 py-0.5 text-[10px] font-medium text-sky-50 transition hover:bg-sky-500/40"
                      >
                        <Send className="h-2.5 w-2.5" />
                        <span>Send</span>
                        <Keycap label={hotkeyLabels.sendAsk} size="xs" tone="sky" />
                      </button>
                    )}
                    {showCompactCancelBtn && (
                      <button
                        type="button"
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={handleCancelActiveAutoSend}
                        aria-label={`Cancel auto-send${!activeAutoSendArmedOnly ? ` (${hotkeyLabels.cancelAutoSend})` : ""}`}
                        title={`Cancel auto-send${!activeAutoSendArmedOnly ? ` (${hotkeyLabels.cancelAutoSend})` : ""}`}
                        className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-white/15 bg-white/[0.08] px-1.5 py-0.5 text-[10px] font-medium text-slate-100 transition hover:bg-white/15"
                      >
                        <X className="h-2.5 w-2.5" />
                        <span>Cancel</span>
                        {!activeAutoSendArmedOnly && (
                          <Keycap label={hotkeyLabels.cancelAutoSend} size="xs" />
                        )}
                      </button>
                    )}
                    {showCompactThumbsUpBtn && (
                      <button
                        type="button"
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() => void handleThumbsUpFromCompact()}
                        aria-label="Thumbs up dictation"
                        title="Good dictation & timing (saves positive example)"
                        className="inline-flex shrink-0 items-center rounded-md border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[10px] font-medium text-slate-300 transition hover:border-emerald-400/40 hover:bg-emerald-500/15 hover:text-emerald-100"
                      >
                        <ThumbsUp className="h-2.5 w-2.5" />
                      </button>
                    )}
                    {showCompactFlagBtn && (
                      <button
                        type="button"
                        disabled={compactFlagSaved && voiceState !== "idle"}
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() => void handleFlagFromCompact()}
                        aria-label="Thumbs down or edit dictation"
                        className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition ${
                          compactCardFlagged
                            ? "border-emerald-400/40 bg-emerald-500/20 text-emerald-100 hover:bg-emerald-500/30"
                            : compactDictationHasAlert
                              ? "border-amber-400/40 bg-amber-500/20 text-amber-100 hover:bg-amber-500/30"
                              : "border-white/10 bg-white/[0.04] text-slate-300 hover:border-amber-400/35 hover:bg-amber-500/15 hover:text-amber-100"
                        }`}
                        title={
                          voiceState !== "idle"
                            ? compactFlagSaved
                              ? "Feedback saved — ready for next dictation episode"
                              : "Thumbs down (saves clip & starts fresh episode)"
                            : "Thumbs down — pick quick tags, edit transcript, or note what went wrong"
                        }
                      >
                        {compactCardFlagged ? (
                          <>
                            <Check className="h-2.5 w-2.5" />
                            <span>Saved</span>
                          </>
                        ) : compactDictationHasAlert ? (
                          <>
                            <AlertTriangle className="h-2.5 w-2.5" />
                            <span>Missed word?</span>
                          </>
                        ) : (
                          <ThumbsDown className="h-2.5 w-2.5" />
                        )}
                      </button>
                    )}
                    {showCompactStopBtn && (
                      <button
                        type="button"
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={handleToggleVoice}
                        className="shrink-0 whitespace-nowrap rounded-md border border-rose-400/35 bg-rose-500/20 px-1.5 py-0.5 text-[10px] font-medium text-rose-100 transition hover:bg-rose-500/35"
                        title="Stop dictation"
                      >
                        Stop
                      </button>
                    )}
                  </div>
                )}
              </div>
            );
          })()}

        {/* Brief Post-Submit Thumbs Up / Thumbs Down Feedback Strip in Compact HUD */}
        {showCompactSubmitFeedbackStrip && recentSubmittedFeedback && (
          <div
            data-testid="compact-submit-feedback-strip"
            className="flex h-[30px] shrink-0 items-center justify-between gap-1.5 border-t border-white/10 bg-slate-950/65 px-2.5 text-[10px]"
          >
            {recentSubmittedFeedback.savedTag ? (
              <div className="flex min-w-0 items-center gap-1.5 font-medium text-emerald-200">
                <Check className="h-3 w-3 shrink-0 text-emerald-300" />
                <span className="truncate">
                  Saved: {recentSubmittedFeedback.savedTag}
                </span>
              </div>
            ) : recentSubmittedFeedback.expandedDown ? (
              <div className="hud-scroll-hidden flex min-w-0 flex-1 items-center gap-1 overflow-x-auto">
                {POST_SUBMIT_QUICK_FEEDBACK_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    title={opt.hint}
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => void handleQuickSubmitFeedback(opt.id)}
                    className="shrink-0 whitespace-nowrap rounded-full border border-white/12 bg-white/[0.05] px-2 py-[1px] font-medium text-slate-200 transition hover:border-amber-400/50 hover:bg-amber-500/20 hover:text-amber-100"
                  >
                    {opt.label}
                  </button>
                ))}
                <button
                  type="button"
                  title="Edit transcript, pick more tags, or add a manual note"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => void handleOpenManualFeedbackFromCompact()}
                  className="shrink-0 whitespace-nowrap rounded-full border border-white/12 bg-white/[0.04] px-2 py-[1px] font-medium text-slate-300 transition hover:border-white/25 hover:bg-white/10 hover:text-white"
                >
                  More…
                </button>
              </div>
            ) : (
              <div className="flex min-w-0 flex-1 items-center gap-2">
                <span className="shrink-0 font-medium text-emerald-300/90">
                  Sent
                </span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    aria-label="Thumbs up submission"
                    title="Good dictation & timing"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() =>
                      void handleQuickSubmitFeedback(POSITIVE_FEEDBACK_TAG)
                    }
                    className="inline-flex items-center gap-1 rounded-full border border-white/12 bg-white/[0.05] px-2 py-[1px] font-medium text-slate-200 transition hover:border-emerald-400/50 hover:bg-emerald-500/20 hover:text-emerald-100"
                  >
                    <ThumbsUp className="h-2.5 w-2.5" />
                  </button>
                  <button
                    type="button"
                    aria-label="Thumbs down submission"
                    title="Report timing or transcription issue"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={handleExpandCompactDownFeedback}
                    className="inline-flex items-center gap-1 rounded-full border border-white/12 bg-white/[0.05] px-2 py-[1px] font-medium text-slate-200 transition hover:border-amber-400/50 hover:bg-amber-500/20 hover:text-amber-100"
                  >
                    <ThumbsDown className="h-2.5 w-2.5" />
                  </button>
                </div>
              </div>
            )}
            <button
              type="button"
              aria-label="Dismiss feedback"
              onMouseDown={(e) => e.preventDefault()}
              onClick={dismissSubmitFeedback}
              className="shrink-0 rounded p-0.5 text-slate-400 transition hover:bg-white/10 hover:text-white"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        )}

        {/* Compact Ambient Pill Strip — unified reading-context suggestion inside Main HUD */}
        {showCompactAmbientStrip && ambientSuggestion && (
          <Suspense fallback={null}>
            <LazyAmbientSuggestionStrip
              variant="compact"
              payload={ambientSuggestion}
              onOpen={handleOpenAmbientSuggestion}
              onDismiss={handleDismissAmbientInsight}
            />
          </Suspense>
        )}

        {/* High-Contrast Responsive Keyboard Shortcuts Panel (toggled by ⌥/ or holding ⌥) */}
        {shortcutBadgesVisible && !compact && !showSettings && (
          <div
            data-testid="shortcut-legend-strip"
            className="hud-scroll max-h-[45vh] shrink-0 overflow-y-auto border-b border-white/15 bg-[#0f1522] px-3 py-2.5"
          >
            <div className="mb-2 flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5">
              <span className="shrink-0 text-[11px] font-semibold uppercase tracking-wider text-slate-200">
                Keyboard Shortcuts
              </span>
              <span className="text-[11px] text-slate-300">
                {showShortcutHints ? "Press a letter or click" : "Click any row"} ·{" "}
                <span className="font-medium text-white">
                  {hotkeyLabels.shortcutHints}
                </span>{" "}
                or Esc to close
              </span>
            </div>
            <div className="grid grid-cols-[repeat(auto-fit,minmax(170px,1fr))] gap-2">
              {(
                [
                  ...(alwaysOnVoice?.enabled
                    ? [
                        {
                          label: alwaysOnVoice.muted
                            ? "Unmute Always-On"
                            : "Mute Always-On",
                          leaderKey: "M",
                          hotkey: hotkeyLabels.ptt,
                          tone: alwaysOnVoice.muted
                            ? ("emerald" as const)
                            : ("rose" as const),
                          onClick: () => void handleToggleAlwaysOnMute(),
                        },
                      ]
                    : [
                        {
                          label: "Voice Type",
                          hotkey: hotkeyLabels.modeInput,
                          tone: "amber" as const,
                          onClick: handleToggleDictateTool,
                        },
                        {
                          label: "Push-to-Talk",
                          leaderKey: "M",
                          hotkey: hotkeyLabels.ptt,
                          tone: "rose" as const,
                          onClick: () => void handleToggleVoice(),
                        },
                      ]),
                  {
                    label: "Transcript",
                    leaderKey: "T",
                    hotkey: hotkeyLabels.modeCall,
                    tone: "emerald" as const,
                    onClick: handleToggleTranscriptTool,
                  },
                  {
                    label: "Attention Queue",
                    leaderKey: "Q",
                    hotkey: hotkeyLabels.toggleQueue,
                    tone: "amber" as const,
                    onClick: handleToggleAttentionTool,
                  },
                  {
                    label: "Return to App",
                    leaderKey: "H",
                    hotkey: hotkeyLabels.focusHud,
                    tone: "neutral" as const,
                    onClick: () => void api.returnFocusToPreviousApp(),
                  },
                  {
                    label: "Next in Queue",
                    leaderKey: "N",
                    hotkey: hotkeyLabels.nextAttentionItem,
                    tone: "emerald" as const,
                    onClick: () => void api.focusNextAttentionItem(),
                  },
                  {
                    label:
                      (attentionQueue.flowAutoAdvance ?? true)
                        ? "Auto-next Off"
                        : "Auto-next On",
                    leaderKey: "A",
                    hotkey: hotkeyLabels.toggleAutoNext,
                    tone: "emerald" as const,
                    onClick: () =>
                      void handleSetAutoNextForApp(
                        !(attentionQueue.flowAutoAdvance ?? true)
                      ),
                  },
                  {
                    label: "Save Clip",
                    leaderKey: "B",
                    hotkey: hotkeyLabels.saveClip,
                    tone: "sky" as const,
                    onClick: () => void handleSaveRetroactiveClip(5),
                  },
                  {
                    label: dashcamStatus?.paused ? "Resume Dashcam" : "Pause Dashcam",
                    leaderKey: "P",
                    hotkey: hotkeyLabels.pauseDashcam,
                    tone: "amber" as const,
                    onClick: () => void handleToggleDashcamPause(),
                  },
                  {
                    label: "Type / Ask App",
                    hotkey: hotkeyLabels.toggleVoiceAction,
                    tone: "sky" as const,
                    onClick: () => void handleToggleFocusedAppVoiceAction(),
                  },
                  {
                    label: "Ghost Mode",
                    leaderKey: "G",
                    hotkey: hotkeyLabels.toggleStealth,
                    tone: "purple" as const,
                    onClick: () => void handleToggleStealth(),
                  },
                  {
                    label: "Screen Preview",
                    leaderKey: "V",
                    hotkey: hotkeyLabels.togglePreview,
                    tone: "sky" as const,
                    onClick: () => void handleTogglePreview(),
                  },
                  {
                    label: "Settings",
                    hotkey: hotkeyLabels.toggleSettings,
                    tone: "neutral" as const,
                    onClick: handleToggleSettings,
                  },
                  {
                    label: "Collapse HUD",
                    leaderKey: "C",
                    hotkey: hotkeyLabels.toggleCompact,
                    tone: "neutral" as const,
                    onClick: () => void handleToggleCompact(),
                  },
                  {
                    label: isReadingAppFocused
                      ? "What am I looking at?"
                      : "Ask Screen",
                    hotkey: hotkeyLabels.captureAsk,
                    tone: "sky" as const,
                    onClick: () =>
                      isReadingAppFocused
                        ? handleAskAboutPage()
                        : void handleQuickPrompt(),
                  },
                  {
                    label: "Show / Hide HUD",
                    hotkey: hotkeyLabels.toggleHud,
                    tone: "neutral" as const,
                  },
                  {
                    label: "Flag Last 60s",
                    hotkey: hotkeyLabels.flagIssue,
                    tone: "amber" as const,
                  },
                ] as Array<{
                  label: string;
                  leaderKey?: string;
                  hotkey: string;
                  tone: "neutral" | "amber" | "emerald" | "rose" | "sky" | "purple";
                  onClick?: () => void;
                }>
              ).map((item) =>
                item.onClick ? (
                  <button
                    key={item.label}
                    type="button"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={item.onClick}
                    className="flex min-w-0 items-center justify-between gap-2 rounded-lg border border-white/12 bg-[#161e2e] px-2.5 py-2 text-left transition hover:border-white/30 hover:bg-[#1e2940]"
                  >
                    <span className="flex min-w-0 items-center gap-1.5">
                      {showShortcutHints && item.leaderKey && (
                        <kbd
                          data-testid={`leader-key-${item.leaderKey}`}
                          className="inline-flex h-4 min-w-[16px] shrink-0 items-center justify-center rounded border border-sky-400/40 bg-sky-500/20 px-1 font-mono text-[10px] font-semibold text-sky-100"
                        >
                          {item.leaderKey}
                        </kbd>
                      )}
                      <span className="truncate text-[12px] font-medium text-white">
                        {item.label}
                      </span>
                    </span>
                    <Keycap
                      label={item.hotkey}
                      size="sm"
                      tone={item.tone}
                      className="shrink-0"
                    />
                  </button>
                ) : (
                  <div
                    key={item.label}
                    className="flex min-w-0 items-center justify-between gap-2 rounded-lg border border-white/10 bg-[#141b29] px-2.5 py-2"
                  >
                    <span className="truncate text-[12px] font-medium text-slate-100">
                      {item.label}
                    </span>
                    <Keycap
                      label={item.hotkey}
                      size="sm"
                      tone={item.tone}
                      className="shrink-0"
                    />
                  </div>
                )
              )}
            </div>
          </div>
        )}

        {/* Click-through hint */}
        {settings?.clickThrough && (
          <div
            data-testid="click-through-strip"
            className={
              compact
                ? "flex h-[24px] shrink-0 items-center justify-center border-t border-purple-400/25 bg-purple-500/20 px-2.5 text-[10px] font-medium text-purple-200"
                : "shrink-0 bg-purple-500/20 px-3 py-1 text-center text-[10px] font-medium text-purple-200"
            }
          >
            <span className="truncate">
              Click-through active · {hotkeyLabels.clickThrough}
            </span>
          </div>
        )}

        {/* Saved Dashcam Clip Banner */}
        {lastSavedClip && !compact && (
          <div
            data-testid="saved-dashcam-clip-banner"
            className="flex items-center justify-between gap-2 border-b border-sky-400/25 bg-sky-950/45 px-3 py-1.5 text-[10.5px] text-sky-100"
          >
            <span
              className="inline-flex min-w-0 flex-1 items-center gap-1.5 truncate"
              title={lastSavedClip.markdownPath}
            >
              <Bookmark className="h-3 w-3 shrink-0 text-sky-300" />
              <span className="truncate font-medium">
                Saved clip: {lastSavedClip.title}
              </span>
              <span className="shrink-0 text-sky-300/80">
                · {lastSavedClip.snapshotCount} snaps ·{" "}
                {lastSavedClip.transcriptCount} lines
              </span>
            </span>
            <div className="flex shrink-0 items-center gap-1">
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() =>
                  void api.openDashcamClip(lastSavedClip.markdownPath, false)
                }
                className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] font-medium text-sky-100 transition hover:bg-white/10"
              >
                <ExternalLink className="h-2.5 w-2.5" />
                <span>Open Clip</span>
              </button>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() =>
                  void api.openDashcamClip(lastSavedClip.folderPath, true)
                }
                className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] font-medium text-sky-100 transition hover:bg-white/10"
              >
                <FolderOpen className="h-2.5 w-2.5" />
                <span>Reveal</span>
              </button>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => setLastSavedClip(null)}
                aria-label="Dismiss saved clip banner"
                className="rounded p-0.5 text-sky-200/70 hover:bg-white/10 hover:text-white"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          </div>
        )}

        {/* Quiet Toast / Voice Error Strip (prioritizes errors over transient voice status) */}
        {lastSavedRecording && !callActive && !compact && (
          <div className="flex items-center justify-between gap-2 border-b border-emerald-400/25 bg-emerald-950/45 px-3 py-1.5 text-[10.5px] text-emerald-100">
            <span
              className="min-w-0 flex-1 truncate"
              title={lastSavedRecording.path}
            >
              Saved {lastSavedRecording.fileName}
              {lastSavedRecording.pageContextCount > 0 && (
                <span className="text-emerald-300/80">
                  {" "}
                  · {lastSavedRecording.pageContextCount}{" "}
                  {lastSavedRecording.pageContextCount === 1 ? "page" : "pages"}
                </span>
              )}
            </span>
            <div className="flex shrink-0 items-center gap-1">
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() =>
                  void api.openSavedTranscript({
                    fileName: lastSavedRecording.fileName,
                    reveal: false,
                  })
                }
                className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] font-medium text-emerald-100 transition hover:bg-white/10"
              >
                <ExternalLink className="h-2.5 w-2.5" />
                <span>Open</span>
              </button>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() =>
                  void api.openSavedTranscript({
                    fileName: lastSavedRecording.fileName,
                    reveal: true,
                  })
                }
                className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] font-medium text-emerald-100 transition hover:bg-white/10"
              >
                <FolderOpen className="h-2.5 w-2.5" />
                <span>Folder</span>
              </button>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => setLastSavedRecording(null)}
                aria-label="Dismiss saved recording banner"
                className="rounded p-0.5 text-emerald-200/70 hover:bg-white/10 hover:text-white"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          </div>
        )}

        {showCompactAutoNextToast && autoNextToast && (
          <div
            data-testid="auto-next-toast"
            className="flex h-[28px] shrink-0 items-center justify-between gap-1.5 border-t border-emerald-400/25 bg-emerald-500/14 px-2.5 py-1 text-[10.5px] text-emerald-100"
          >
            <div
              className="flex min-w-0 flex-1 items-center gap-1.5"
              title={`Auto-next automatically switched to "${autoNextToast.title}"${autoNextToast.appLabel ? ` in ${autoNextToast.appLabel}` : ""}. Press ${hotkeyLabels.toggleAutoNext} to turn it off.`}
            >
              <FastForward className="h-3 w-3 shrink-0 text-emerald-300" />
              <span className="truncate leading-snug">
                <span className="font-medium text-emerald-200">Auto-next</span>
                {" → "}
                {autoNextToast.title}
              </span>
            </div>
            <button
              type="button"
              data-testid="auto-next-toast-turn-off"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() =>
                void handleSetAutoNextForApp(false, autoNextToast.appLabel)
              }
              title={`Turn off Auto-next${autoNextToast.appLabel ? ` for ${autoNextToast.appLabel}` : ""} (${hotkeyLabels.toggleAutoNext})`}
              className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded border border-emerald-300/35 bg-emerald-500/20 px-1.5 py-[1px] text-[9.5px] font-medium text-emerald-50 transition hover:bg-emerald-500/35"
            >
              <span>Turn off</span>
              <kbd className="rounded bg-black/30 px-1 font-mono text-[9px] text-emerald-200">
                {hotkeyLabels.toggleAutoNext}
              </kbd>
            </button>
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={dismissAutoNextToast}
              aria-label="Dismiss Auto-next notification"
              className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded text-emerald-200/80 hover:bg-white/10 hover:text-white"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        )}

        {showCompactBannerStrip && compactBannerMessage && (
          <div
            data-testid="compact-banner-strip"
            className={`flex h-[28px] shrink-0 items-center justify-between gap-2 border-t px-2.5 py-1 text-[10.5px] ${
              errorToastActive || voiceState === "error"
                ? "border-rose-400/25 bg-rose-500/18 text-rose-100"
                : "border-sky-400/20 bg-sky-500/12 text-sky-100"
            }`}
          >
            <span
              className="min-w-0 flex-1 truncate leading-snug"
              title={compactBannerMessage}
            >
              {compactBannerMessage}
            </span>
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => {
                setToast(null);
                if (voiceMessage && voiceState === "error") {
                  setVoiceMessage(null);
                  setVoiceState("idle");
                }
              }}
              aria-label="Clear status message"
              className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded hover:bg-white/10"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        )}

        {autoNextToast && !compact && (
          <div
            data-testid="auto-next-toast"
            className="flex items-start justify-between gap-2 border-b border-emerald-400/25 bg-emerald-500/12 px-3 py-1.5 text-[11px] text-emerald-100"
          >
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5 font-medium text-emerald-100">
                <FastForward className="h-3.5 w-3.5 shrink-0 text-emerald-300" />
                <span className="truncate">
                  Auto-next → {autoNextToast.title}
                </span>
              </div>
              <p className="mt-0.5 text-[10px] leading-snug text-emerald-200/85">
                Auto-switched to the next ready item
                {autoNextToast.appLabel ? ` in ${autoNextToast.appLabel}` : ""}.
                Press{" "}
                <kbd className="rounded border border-emerald-300/30 bg-black/25 px-1 py-[0.5px] font-mono text-[9.5px] text-emerald-100">
                  {hotkeyLabels.toggleAutoNext}
                </kbd>{" "}
                anytime to toggle.
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-1 pt-0.5">
              <button
                type="button"
                data-testid="auto-next-toast-turn-off"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() =>
                  void handleSetAutoNextForApp(false, autoNextToast.appLabel)
                }
                title={`Turn off Auto-next${autoNextToast.appLabel ? ` for ${autoNextToast.appLabel}` : ""} (${hotkeyLabels.toggleAutoNext})`}
                className="inline-flex items-center gap-1 rounded border border-emerald-300/35 bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-medium text-emerald-50 transition hover:bg-emerald-500/35"
              >
                <span>Turn off</span>
                <kbd className="rounded bg-black/30 px-1 font-mono text-[9px] text-emerald-200">
                  {hotkeyLabels.toggleAutoNext}
                </kbd>
              </button>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={dismissAutoNextToast}
                aria-label="Dismiss Auto-next notification"
                className="rounded p-0.5 text-emerald-200/80 hover:bg-white/10 hover:text-white"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          </div>
        )}

        {bannerMessage && !compact && (
          <div
            className={`flex items-start justify-between gap-2 border-b border-white/8 px-3 py-1.5 text-[11px] ${
              errorToastActive || voiceState === "error"
                ? "bg-rose-500/18 text-rose-100"
                : voiceState === "listening"
                  ? "bg-rose-500/15 text-rose-100"
                  : "bg-sky-500/10 text-sky-200"
            }`}
          >
            <span className="min-w-0 flex-1 break-words leading-snug">
              {bannerMessage}
            </span>
            {(toast || (voiceMessage && voiceState !== "listening")) && (
              <button
                type="button"
                onClick={() => {
                  setToast(null);
                  if (voiceMessage && voiceState !== "listening") {
                    setVoiceMessage(null);
                    if (voiceState === "error") {
                      setVoiceState("idle");
                    }
                  }
                }}
                aria-label="Clear status message"
                className="shrink-0 rounded p-0.5 hover:bg-white/10"
              >
                <X className="h-3 w-3" />
              </button>
            )}
          </div>
        )}

        {devFlagCapture?.active && (
          <div
            data-testid="voice-flag-capture-pill"
            className={`flex items-center gap-1.5 bg-amber-500/[0.12] text-amber-100 ${
              compact
                ? `${
                    devFlagCapture.phase === "transcribing"
                      ? "h-[34px]"
                      : "h-[36px]"
                  } shrink-0 flex-nowrap border-t border-amber-400/30 px-2.5 py-1.5 text-[10.5px]`
                : "flex-wrap border-b border-amber-400/30 px-3 py-1.5 text-[11px]"
            }`}
          >
            {devFlagCapture.phase === "transcribing" ? (
              <>
                <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-amber-300" />
                <span className="truncate font-medium text-amber-100">
                  Transcribing flag note…
                </span>
              </>
            ) : (
              <>
                <span
                  className={`inline-flex h-2 w-2 shrink-0 rounded-full ${
                    devFlagCapture.speechDetected
                      ? "animate-pulse bg-emerald-400"
                      : "animate-pulse bg-amber-400"
                  }`}
                />
                <span className="shrink-0 font-medium text-amber-100">
                  {compact ? "Flag" : "Flag note"} ·{" "}
                  {(devFlagCapture.elapsedMs / 1000).toFixed(1)}s
                </span>
                <input
                  type="text"
                  aria-label="Flag note override"
                  value={voiceFlagTypedNote}
                  onChange={(e) => setVoiceFlagTypedNote(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      const typed = voiceFlagTypedNote.trim() || null;
                      void api.finishVoiceFlag(typed);
                    } else if (e.key === "Escape") {
                      e.preventDefault();
                      e.stopPropagation();
                      void api.cancelVoiceFlag();
                    }
                  }}
                  placeholder={
                    compact
                      ? "Speak or type note…"
                      : "Speak what happened, or type & Enter…"
                  }
                  className={`${
                    compact ? "min-w-0" : "min-w-[120px]"
                  } flex-1 select-text rounded border border-amber-400/25 bg-slate-950/60 px-2 py-0.5 text-[10.5px] text-white placeholder:text-amber-200/55 focus:border-amber-300/60 focus:outline-none`}
                />
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => {
                    const typed = voiceFlagTypedNote.trim() || null;
                    void api.finishVoiceFlag(typed);
                  }}
                  className="shrink-0 rounded border border-amber-300/45 bg-amber-500/25 px-2 py-0.5 text-[10px] font-medium text-amber-50 transition hover:bg-amber-500/35"
                >
                  Save
                </button>
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => void api.cancelVoiceFlag()}
                  aria-label="Cancel voice flag"
                  className="shrink-0 rounded px-1.5 py-0.5 text-[10px] text-amber-200/80 transition hover:bg-white/10 hover:text-white"
                >
                  Cancel
                </button>
              </>
            )}
          </div>
        )}

        {!compact && (
          <>
            {permissions && !onboardingActive && (
              <PermissionsBanner
                permissions={permissions}
                dismissed={permissionsDismissed}
                onDismiss={handleDismissPermissions}
                onRequest={handleRequestPermission}
                onRestart={handleRestartApp}
              />
            )}

            {!showSettings && !onboardingActive && mcpSuggestion && (
              <div
                data-testid="mcp-setup-banner"
                className="flex items-center justify-between gap-2 border-b border-sky-400/20 bg-sky-500/[0.08] px-3 py-2 text-[11px]"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5 font-semibold text-sky-100">
                    <Sparkles className="h-3.5 w-3.5 shrink-0 text-sky-300" />
                    <span className="truncate">
                      {mcpSuggestion.kind === "update"
                        ? `Update ${BRAND.name} MCP for ${mcpSuggestion.client.name}`
                        : "Connect your coding agents via MCP"}
                    </span>
                  </div>
                  <p className="truncate text-[10px] text-slate-300">
                    {mcpSuggestion.kind === "update"
                      ? `Refresh ${mcpSuggestion.client.name}’s MCP binary path & port`
                      : `Let your agents pull live screen & timeline context · Detected: ${mcpSuggestion.detectedClients
                          .map((c) => c.name)
                          .join(", ")}`}
                  </p>
                </div>
                <div className="flex shrink-0 items-center gap-1">
                  {mcpSuggestion.kind === "update" ? (
                    <button
                      type="button"
                      onMouseDown={(e) => e.preventDefault()}
                      disabled={wiringMcpClientId === mcpSuggestion.client.id}
                      onClick={() =>
                        void handleInstallMcpClient(mcpSuggestion.client.id)
                      }
                      className="inline-flex items-center gap-1 rounded-lg border border-sky-400/45 bg-sky-500/25 px-2.5 py-1 text-[10.5px] font-semibold text-sky-50 transition hover:bg-sky-500/35 disabled:opacity-60"
                    >
                      {wiringMcpClientId === mcpSuggestion.client.id ? (
                        <>
                          <Loader2 className="h-3 w-3 animate-spin" />
                          <span>Updating...</span>
                        </>
                      ) : (
                        <span>Update MCP</span>
                      )}
                    </button>
                  ) : (
                    <button
                      type="button"
                      onMouseDown={(e) => e.preventDefault()}
                      onClick={handleOpenAgentsSettings}
                      className="inline-flex items-center gap-1 rounded-lg border border-sky-400/45 bg-sky-500/25 px-2.5 py-1 text-[10.5px] font-semibold text-sky-50 transition hover:bg-sky-500/35"
                    >
                      <span>Configure Agents</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() =>
                      handleDismissMcpBanner(mcpSuggestion.dismissKey)
                    }
                    aria-label="Dismiss MCP awareness banner"
                    className="rounded p-1 text-slate-400 transition hover:bg-white/10 hover:text-slate-100"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
              </div>
            )}

            {!showSettings &&
              availableUpdate &&
              dismissedUpdateVersion !== availableUpdate.version && (
                <div
                  data-testid="update-available-banner"
                  className="flex items-center justify-between gap-2 border-b border-emerald-400/20 bg-emerald-500/10 px-3 py-1.5 text-[11px] text-emerald-100"
                >
                  <span className="truncate">
                    Update <strong className="font-mono">v{availableUpdate.version}</strong>{" "}
                    ({availableUpdate.channel}) is available
                  </span>
                  <div className="flex shrink-0 items-center gap-1">
                    <button
                      type="button"
                      onMouseDown={(e) => e.preventDefault()}
                      onClick={handleOpenUpdatesSettings}
                      className="rounded-md border border-emerald-400/40 bg-emerald-500/25 px-2 py-0.5 text-[10.5px] font-semibold text-emerald-50 transition hover:bg-emerald-500/35"
                    >
                      View &amp; Install
                    </button>
                    <button
                      type="button"
                      onMouseDown={(e) => e.preventDefault()}
                      onClick={() =>
                        setDismissedUpdateVersion(availableUpdate.version)
                      }
                      aria-label="Dismiss update notification"
                      className="rounded p-1 text-emerald-200/70 transition hover:bg-white/10 hover:text-emerald-50"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              )}

            {import.meta.env?.DEV && !showSettings && activeDevPreview && (
              <DevPreviewStrip
                activeScenario={activeDevPreview}
                onSelectScenario={async (scenario) => {
                  try {
                    await handleTriggerDevPreview(scenario, true);
                  } catch (err) {
                    notify(`Preview failed: ${String(err)}`);
                  }
                }}
                onBackToSettings={handleOpenDevPreviewSettings}
                onClearAndExit={async () => {
                  try {
                    await handleClearDevPreviews();
                  } catch (err) {
                    notify(`Clear previews failed: ${String(err)}`);
                  }
                }}
              />
            )}

            {showSettings && settings ? (
              <Suspense
                fallback={
                  <div className="flex flex-1 items-center justify-center gap-2 text-[11px] text-slate-400">
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-400" />
                    <span>Loading settings...</span>
                  </div>
                }
              >
                <LazySettingsDrawer
                  settings={settings}
                  initialTab={settingsInitialTab}
                  initialSettingId={settingsInitialSettingId}
                  initialSettingNonce={settingsJumpNonce}
                  dashcamStatus={dashcamStatus}
                  alwaysOnVoice={alwaysOnVoice}
                  permissions={permissions}
                  secretStatus={secretStatus}
                  sessions={sessions}
                  mcpEndpoint={mcpEndpoint}
                  mcpTokenPath={mcpTokenPath}
                  systemAudioBackend={systemAudioBackend}
                  onToggleAlwaysOnMute={() => void handleToggleAlwaysOnMute()}
                  onSaveSettings={handleSaveSettings}
                  onSaveSecret={handleSaveSecret}
                  onRefreshSessions={refreshSessions}
                  onRequestPermission={handleRequestPermission}
                  onReplayWelcome={handleReplayWelcome}
                  onTriggerDevPreview={handleTriggerDevPreview}
                  onClearDevPreviews={handleClearDevPreviews}
                  onClose={handleCloseSettings}
                />
              </Suspense>
            ) : attentionOpen ? (
              <div className="relative flex min-h-0 flex-1 flex-col">
                <AttentionQueueDrawer
                  snapshot={attentionQueue}
                  isHudFocused={hudWindowFocused}
                  isFocusedOnOrca={Boolean(
                    !focusedWindowRedacted &&
                      focusedAppName &&
                      focusedAppName.toLowerCase().includes("orca")
                  )}
                  nextHotkeyLabel={hotkeyLabels.nextAttentionItem}
                  toggleAutoNextHotkeyLabel={hotkeyLabels.toggleAutoNext}
                  onFocusNext={async () => {
                    const item = await api.focusNextAttentionItem();
                    if (!item) {
                      notify("No focusable items left in queue");
                    }
                  }}
                  onToggleFlowAutoAdvance={async (enabled) => {
                    await handleSetAutoNextForApp(enabled);
                  }}
                  onChangeFlowAutoAdvanceMode={async (mode) => {
                    if (!settings) return;
                    await handleSaveSettings(
                      { ...settings, attentionAutoNextMode: mode },
                      { close: false, silent: true }
                    );
                    setAttentionQueue((prev) => ({
                      ...prev,
                      flowAutoAdvanceMode: mode,
                    }));
                    notify(
                      mode === "allWaiting"
                        ? "Auto-next: all waiting tabs (including Ready)"
                        : "Auto-next: approvals, errors & follow-ups only"
                    );
                  }}
                  onWatchOrca={async () => {
                    const next = await api.watchCurrentOrcaThread();
                    setAttentionQueue(next);
                    notify("Watching Orca thread for completion");
                  }}
                  onFocusItem={async (id) => {
                    await api.focusAttentionItem(id);
                  }}
                  onDismissItem={async (id) => {
                    await api.dismissAttentionItem(id);
                  }}
                  onClose={() => handleSetAttentionOpen(false)}
                />

                {/* Always show active live dictation while triaging the Queue */}
                {queueFeedMode === "collapsed" && activeLiveVoiceCard && (
                  <div
                    data-testid="docked-live-dictation-pane"
                    className="shrink-0 border-t border-white/[0.08] bg-slate-950/65 px-2.5 py-2 select-text"
                  >
                    <HudCardItem
                      card={activeLiveVoiceCard}
                      activeTargetKind={
                        callActive ? "directVlm" : settings?.activeTarget.kind
                      }
                      hideContextBadge={shouldHideCardContextBadge(
                        activeLiveVoiceCard,
                        {
                          transcriptOpen: false,
                          feedContextFilter,
                          focusedWindow,
                          focusedWindowRedacted,
                        }
                      )}
                      onDismiss={handleDismissCard}
                      onCopy={handleCopyText}
                      onAction={handleCardAction}
                      onFlagDrop={handleFlagDictationDrop}
                      onOpenReprosFolder={handleOpenDictationReprosFolder}
                      sendAskHotkeyLabel={hotkeyLabels.sendAsk}
                      cancelAutoSendHotkeyLabel={hotkeyLabels.cancelAutoSend}
                      sendKeywords={activeSendKeywords}
                      onSendAskVoice={handleSendActiveAskVoice}
                      onCancelAutoSend={handleCancelActiveAutoSend}
                      onAskDraft={handleAskDraft}
                      isSpeaking={ttsSpeakingCardId === activeLiveVoiceCard.id}
                      onSpeak={handleSpeakCard}
                      onStopSpeaking={handleStopSpeaking}
                      autoFlag={autoFlagCardId === activeLiveVoiceCard.id}
                      onAutoFlagConsumed={handleClearAutoFlag}
                    />
                  </div>
                )}

                {/* Auto-collapsed Activity Log history bar in Queue mode */}
                {(queueFeedMode !== "collapsed" ||
                  modeCards.some((c) => c.id !== activeLiveVoiceCard?.id)) && (
                  <div
                    data-testid="queue-activity-pane"
                    className={`flex min-h-0 min-w-0 shrink-0 flex-col border-t border-white/[0.06] bg-slate-950/55 ${
                      queueFeedMode === "collapsed"
                        ? ""
                        : queueFeedMode === "expanded"
                          ? "max-h-[48%]"
                          : "max-h-[26%]"
                    }`}
                  >
                    <div
                      data-testid="activity-log-toolbar"
                      className={`flex min-w-0 shrink-0 items-center justify-between gap-2 px-2.5 py-1.5 ${
                        queueFeedMode !== "collapsed"
                          ? "border-b border-white/[0.06]"
                          : ""
                      }`}
                    >
                      <button
                        type="button"
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() =>
                          setQueueFeedMode((prev) =>
                            prev === "collapsed" ? "compact" : "collapsed"
                          )
                        }
                        aria-expanded={queueFeedMode !== "collapsed"}
                        aria-label={
                          queueFeedMode === "collapsed"
                            ? "Show activity log"
                            : "Collapse activity log"
                        }
                        title={
                          queueFeedMode === "collapsed"
                            ? "Show activity log history"
                            : "Collapse activity log to maximize queue"
                        }
                        className="flex min-w-0 items-center gap-1.5 rounded-md py-0.5 pr-1 text-left transition hover:text-slate-100"
                      >
                        {queueFeedMode === "collapsed" ? (
                          <ChevronUp className="h-3 w-3 shrink-0 text-slate-400" />
                        ) : (
                          <ChevronDown className="h-3 w-3 shrink-0 text-slate-400" />
                        )}
                        <span className="shrink-0 whitespace-nowrap text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                          Activity Log
                        </span>
                        <span className="shrink-0 rounded-full bg-white/[0.07] px-1.5 py-0.5 font-mono text-[9.5px] leading-none text-slate-300">
                          {modeCards.length}
                        </span>
                      </button>
                      <div className="flex shrink-0 items-center gap-0.5">
                        {queueFeedMode !== "collapsed" && (
                          <button
                            type="button"
                            onMouseDown={(e) => e.preventDefault()}
                            onClick={() =>
                              setQueueFeedMode((prev) =>
                                prev === "expanded" ? "compact" : "expanded"
                              )
                            }
                            aria-label={
                              queueFeedMode === "expanded"
                                ? "Compact activity log"
                                : "Expand activity log"
                            }
                            className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md text-slate-400 transition hover:bg-white/8 hover:text-slate-100"
                          >
                            {queueFeedMode === "expanded" ? (
                              <Minimize2 className="h-3 w-3" />
                            ) : (
                              <Maximize2 className="h-3 w-3" />
                            )}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={handleClearCards}
                          aria-label="Clear log"
                          title={`Clear feed (${hotkeyLabels.clearLogs}) — hides cards here without deleting saved history`}
                          className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md text-[10px] text-slate-400 transition hover:bg-white/8 hover:text-slate-100"
                        >
                          <RotateCcw className="h-3 w-3 shrink-0" />
                        </button>
                      </div>
                    </div>
                    {queueFeedMode !== "collapsed" && (
                      <div className="hud-scroll min-h-0 min-w-0 flex-1 space-y-1.5 overflow-x-hidden overflow-y-auto px-2.5 py-2 select-text">
                        {visibleCards.map((card) => (
                          <HudCardItem
                            key={card.id}
                            card={card}
                            activeTargetKind={
                              callActive
                                ? "directVlm"
                                : settings?.activeTarget.kind
                            }
                            hideContextBadge={shouldHideCardContextBadge(card, {
                              transcriptOpen: false,
                              feedContextFilter,
                              focusedWindow,
                              focusedWindowRedacted,
                            })}
                            onDismiss={handleDismissCard}
                            onCopy={handleCopyText}
                            onAction={handleCardAction}
                            onFlagDrop={handleFlagDictationDrop}
                            onOpenReprosFolder={handleOpenDictationReprosFolder}
                            sendAskHotkeyLabel={hotkeyLabels.sendAsk}
                            cancelAutoSendHotkeyLabel={
                              hotkeyLabels.cancelAutoSend
                            }
                            sendKeywords={activeSendKeywords}
                            onSendAskVoice={handleSendActiveAskVoice}
                            onCancelAutoSend={handleCancelActiveAutoSend}
                            onAskDraft={handleAskDraft}
                            isSpeaking={ttsSpeakingCardId === card.id}
                            onSpeak={handleSpeakCard}
                            onStopSpeaking={handleStopSpeaking}
                            onReopenExplain={handleReopenExplainCard}
                            autoFlag={autoFlagCardId === card.id}
                            onAutoFlagConsumed={handleClearAutoFlag}
                          />
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <div className="relative flex min-h-0 flex-1 flex-col">
                {/* Optional Slide-Down Live Screen Preview (toggled by Monitor icon) */}
                {showPreview && (
                  <Suspense fallback={null}>
                    <LazyScreenPreviewPanel
                      snapshot={latestSnapshot}
                      isLive={livePreviewActive}
                      pausedForPrivacy={
                        pausedForPrivacy || focusedWindowRedacted
                      }
                      expanded={showPreview}
                      refreshingOcr={refreshingPreview}
                      onPrivacyChange={handlePrivacyChange}
                      onToggleExpand={handleTogglePreview}
                      onRefreshOcr={handleRefreshOcr}
                    />
                  </Suspense>
                )}

                {/* Live Transcript Drawer (composable tool, toggled via Tool Dock or auto-opened in Meeting/Call) */}
                {transcriptOpen && (
                  <Suspense fallback={null}>
                    <LazyTranscriptDrawer
                      active={transcriptOpen}
                      paused={callPaused}
                      expandToFill={transcriptOpen && !onboardingActive}
                      micActive={callMicActive}
                      autoAnswer={callAutoAnswer}
                      message={callMessage}
                      recordingContext={
                        focusedWindow && !focusedWindowRedacted
                          ? [focusedWindow.appName, focusedWindow.windowTitle]
                              .map((part) => part?.trim())
                              .filter(Boolean)
                              .join(" — ") || null
                          : null
                      }
                      transcripts={transcripts}
                      activeSession={activeTranscriptSession}
                      resumeMarkersMs={activeResumeMarkersMs}
                      sessionVersion={transcriptSessionVersion}
                      interimSystem={callInterim.system}
                      interimSystemAt={callInterim.systemAt}
                      interimUser={callInterim.user}
                      interimUserAt={callInterim.userAt}
                      latencyMs={callLatencyMs}
                      isStreaming={isStreaming}
                      activeInspectSegmentId={activeInspect?.segmentId ?? null}
                      exploredSegmentIds={exploredSegmentIds}
                      cachedLensesBySegment={cachedLensesBySegment}
                      flaggedExcerpts={flaggedExcerpts}
                      onTogglePause={handleToggleCallPaused}
                      onToggleMic={handleToggleCallMic}
                      onToggleAutoAnswer={handleToggleCallAutoAnswer}
                      onAsk={handleAskCallCopilot}
                      onInspectSegment={handleInspectSegment}
                      onInspectPhrase={handleInspectPhrase}
                      onToggleFlagSegment={handleToggleFlagSegment}
                      onFlagPhrase={handleFlagPhrase}
                      onRemoveFlag={handleRemoveFlag}
                      onClearFlags={handleClearFlags}
                      onClearTranscripts={handleClearTranscripts}
                      onStartNewSession={handleStartNewTranscriptSession}
                      onTimedRecordingSaved={handleTimedRecordingSaved}
                    />
                  </Suspense>
                )}

                {/* Always show active live dictation in Transcript mode even while Conversation history stays collapsed */}
                {transcriptOpen &&
                  !onboardingActive &&
                  transcriptFeedMode === "collapsed" &&
                  !showExpandedAmbientInsight &&
                  activeLiveVoiceCard && (
                    <div
                      data-testid="docked-live-dictation-pane"
                      className="shrink-0 border-t border-white/[0.08] bg-slate-950/65 px-2.5 py-2 select-text"
                    >
                      <HudCardItem
                        card={activeLiveVoiceCard}
                        activeTargetKind={
                          callActive ? "directVlm" : settings?.activeTarget.kind
                        }
                        hideContextBadge={shouldHideCardContextBadge(
                          activeLiveVoiceCard,
                          {
                            transcriptOpen,
                            feedContextFilter,
                            focusedWindow,
                            focusedWindowRedacted,
                          }
                        )}
                        onDismiss={handleDismissCard}
                        onCopy={handleCopyText}
                        onAction={handleCardAction}
                        onFlagDrop={handleFlagDictationDrop}
                        onOpenReprosFolder={handleOpenDictationReprosFolder}
                        sendAskHotkeyLabel={hotkeyLabels.sendAsk}
                        cancelAutoSendHotkeyLabel={hotkeyLabels.cancelAutoSend}
                        sendKeywords={activeSendKeywords}
                        onSendAskVoice={handleSendActiveAskVoice}
                        onCancelAutoSend={handleCancelActiveAutoSend}
                        onAskDraft={handleAskDraft}
                        isSpeaking={ttsSpeakingCardId === activeLiveVoiceCard.id}
                        onSpeak={handleSpeakCard}
                        onStopSpeaking={handleStopSpeaking}
                        autoFlag={autoFlagCardId === activeLiveVoiceCard.id}
                        onAutoFlagConsumed={handleClearAutoFlag}
                      />
                    </div>
                  )}

                {/* Main Activity Log / Answer Feed (auto-collapsed in Transcript mode so Transcript gets full space) */}
                {!(
                  transcriptOpen &&
                  !onboardingActive &&
                  !primaryNeedsApiKey &&
                  !showExpandedAmbientInsight &&
                  (modeCards.length === 0 ||
                    (transcriptFeedMode === "collapsed" &&
                      !modeCards.some((c) => c.id !== activeLiveVoiceCard?.id)))
                ) &&
                  (transcriptOpen && !onboardingActive ? (
                    <div
                      data-testid="transcript-conversation-pane"
                      className={`flex min-h-0 min-w-0 shrink-0 flex-col bg-slate-950/55 ${
                        modeCards.length > 0 &&
                        !showExpandedAmbientInsight &&
                        transcriptFeedMode === "collapsed"
                          ? ""
                          : transcriptFeedMode === "expanded"
                            ? "max-h-[48%]"
                            : "max-h-[26%]"
                      }`}
                    >
                      {modeCards.length > 0 && (
                        <div
                          data-testid="activity-log-toolbar"
                          className={`flex min-w-0 shrink-0 items-center justify-between gap-2 px-2.5 py-1.5 ${
                            transcriptFeedMode !== "collapsed" ||
                            showExpandedAmbientInsight
                              ? "border-b border-white/[0.06]"
                              : ""
                          } ${shortcutBadgesVisible ? "flex-wrap gap-y-1" : ""}`}
                        >
                          <button
                            type="button"
                            onMouseDown={(e) => e.preventDefault()}
                            onClick={() =>
                              setTranscriptFeedMode((prev) =>
                                prev === "collapsed" ? "compact" : "collapsed"
                              )
                            }
                            aria-expanded={transcriptFeedMode !== "collapsed"}
                            aria-label={
                              transcriptFeedMode === "collapsed"
                                ? "Show conversation pane"
                                : "Collapse conversation pane"
                            }
                            title={
                              transcriptFeedMode === "collapsed"
                                ? "Show conversation"
                                : "Collapse conversation to maximize transcript"
                            }
                            className="flex min-w-0 items-center gap-1.5 rounded-md py-0.5 pr-1 text-left transition hover:text-slate-100"
                          >
                            {transcriptFeedMode === "collapsed" ? (
                              <ChevronUp className="h-3 w-3 shrink-0 text-slate-400" />
                            ) : (
                              <ChevronDown className="h-3 w-3 shrink-0 text-slate-400" />
                            )}
                            <span className="shrink-0 whitespace-nowrap text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                              Conversation
                            </span>
                            <span className="shrink-0 rounded-full bg-white/[0.07] px-1.5 py-0.5 font-mono text-[9.5px] leading-none text-slate-300">
                              {modeCards.length}
                            </span>
                            {transcriptFeedMode === "collapsed" &&
                              visibleCards[0] && (
                                <span className="min-w-0 truncate text-[10.5px] font-normal text-slate-400">
                                  · {visibleCards[0].title}
                                </span>
                              )}
                          </button>
                          <div className="flex shrink-0 items-center gap-0.5">
                            {ttsSpeakingCardId && (
                              <button
                                type="button"
                                onMouseDown={(e) => e.preventDefault()}
                                onClick={handleStopSpeaking}
                                aria-label="Stop spoken reply"
                                title="Stop spoken reply"
                                className="inline-flex h-5 shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-emerald-400/40 bg-emerald-500/20 px-1.5 text-[10px] font-medium text-emerald-100 transition hover:bg-emerald-500/35"
                              >
                                <Volume2 className="h-3 w-3 shrink-0 animate-pulse text-emerald-300" />
                                <span>Stop</span>
                                <Square className="h-2 w-2 shrink-0 fill-current" />
                              </button>
                            )}
                            {transcriptFeedMode !== "collapsed" && (
                              <button
                                type="button"
                                onMouseDown={(e) => e.preventDefault()}
                                onClick={() =>
                                  setTranscriptFeedMode((prev) =>
                                    prev === "expanded" ? "compact" : "expanded"
                                  )
                                }
                                aria-label={
                                  transcriptFeedMode === "expanded"
                                    ? "Compact conversation pane"
                                    : "Expand conversation pane"
                                }
                                title={
                                  transcriptFeedMode === "expanded"
                                    ? "Shrink conversation pane"
                                    : "Expand conversation pane"
                                }
                                className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md text-slate-400 transition hover:bg-white/8 hover:text-slate-100"
                              >
                                {transcriptFeedMode === "expanded" ? (
                                  <Minimize2 className="h-3 w-3" />
                                ) : (
                                  <Maximize2 className="h-3 w-3" />
                                )}
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={handleCopyAllLogs}
                              aria-label="Copy all log entries"
                              className={`inline-flex h-5 shrink-0 items-center justify-center gap-1 rounded-md text-[10px] transition ${
                                copiedAll || shortcutBadgesVisible
                                  ? "px-1.5"
                                  : "w-5"
                              } ${
                                copiedAll
                                  ? "bg-emerald-500/15 text-emerald-300"
                                  : "text-slate-400 hover:bg-white/8 hover:text-slate-100"
                              }`}
                              title={`Copy entire log to clipboard (${hotkeyLabels.copyLogs})`}
                            >
                              {copiedAll ? (
                                <>
                                  <Check className="h-3 w-3 shrink-0 text-emerald-400" />
                                  <span className="whitespace-nowrap font-medium">
                                    Copied
                                  </span>
                                </>
                              ) : (
                                <Copy className="h-3 w-3 shrink-0" />
                              )}
                              {shortcutBadgesVisible && (
                                <Keycap
                                  label={hotkeyLabels.copyLogs}
                                  size="xs"
                                />
                              )}
                            </button>
                            <button
                              type="button"
                              onClick={handleClearCards}
                              aria-label="Clear log"
                              title={`Clear feed (${hotkeyLabels.clearLogs}) — hides cards here without deleting saved history`}
                              className={`inline-flex h-5 shrink-0 items-center justify-center gap-1 rounded-md text-[10px] text-slate-400 transition hover:bg-white/8 hover:text-slate-100 ${
                                shortcutBadgesVisible ? "px-1.5" : "w-5"
                              }`}
                            >
                              <RotateCcw className="h-3 w-3 shrink-0" />
                              {shortcutBadgesVisible && (
                                <Keycap
                                  label={hotkeyLabels.clearLogs}
                                  size="xs"
                                />
                              )}
                            </button>
                          </div>
                        </div>
                      )}
                      {(transcriptFeedMode !== "collapsed" ||
                        modeCards.length === 0 ||
                        showExpandedAmbientInsight) && (
                        <div className="hud-scroll min-h-0 min-w-0 flex-1 space-y-1.5 overflow-x-hidden overflow-y-auto px-2.5 py-2 select-text">
                          {showExpandedAmbientInsight && ambientSuggestion && (
                            <Suspense fallback={null}>
                              <LazyAmbientInsightCard
                                payload={ambientSuggestion}
                                onAsk={handleAskAmbientInsight}
                                onCollapseToPill={() =>
                                  void handleCollapseAmbientInsight()
                                }
                                onDismiss={handleDismissAmbientInsight}
                                onSendToHud={handleSendAmbientToHud}
                                onCopy={(text) => api.copyToClipboard(text)}
                              />
                            </Suspense>
                          )}
                          {showExpandedAmbientBanner && ambientSuggestion && (
                            <Suspense fallback={null}>
                              <LazyAmbientSuggestionStrip
                                variant="banner"
                                payload={ambientSuggestion}
                                onOpen={handleOpenAmbientSuggestion}
                                onDismiss={handleDismissAmbientInsight}
                              />
                            </Suspense>
                          )}
                          {modeCards.length === 0 &&
                          !showExpandedAmbientInsight ? (
                            primaryNeedsApiKey ? (
                              <div className="w-full rounded-xl border border-white/10 bg-[#141923] p-3 text-left">
                                <div className="flex items-center justify-between gap-2 text-xs font-semibold text-slate-100">
                                  <span className="flex items-center gap-1.5">
                                    <Sparkles className="h-3.5 w-3.5 text-sky-400" />
                                    <span>Built-in local AI ready</span>
                                  </span>
                                  <button
                                    type="button"
                                    onClick={() => setShowSettings(true)}
                                    className="inline-flex items-center gap-1 rounded-lg border border-white/12 bg-white/5 px-2 py-1 text-[10.5px] font-medium text-slate-200 hover:bg-white/10"
                                  >
                                    <KeyRound className="h-3 w-3 text-sky-300" />
                                    <span>API Key</span>
                                  </button>
                                </div>
                                <p className="mt-1 text-[11px] leading-snug text-slate-400">
                                  Ask anything below using on-device AI, or
                                  connect a cloud key for deeper vision answers.
                                </p>
                              </div>
                            ) : null
                          ) : (
                            visibleCards.map((card) => (
                              <HudCardItem
                                key={card.id}
                                card={card}
                                activeTargetKind={
                                  callActive
                                    ? "directVlm"
                                    : settings?.activeTarget.kind
                                }
                                hideContextBadge={shouldHideCardContextBadge(
                                  card,
                                  {
                                    transcriptOpen,
                                    feedContextFilter,
                                    focusedWindow,
                                    focusedWindowRedacted,
                                  }
                                )}
                                onDismiss={handleDismissCard}
                                onCopy={handleCopyText}
                                onAction={handleCardAction}
                                onFlagDrop={handleFlagDictationDrop}
                                onOpenReprosFolder={
                                  handleOpenDictationReprosFolder
                                }
                                sendAskHotkeyLabel={hotkeyLabels.sendAsk}
                                cancelAutoSendHotkeyLabel={
                                  hotkeyLabels.cancelAutoSend
                                }
                                sendKeywords={activeSendKeywords}
                                onSendAskVoice={handleSendActiveAskVoice}
                                onCancelAutoSend={handleCancelActiveAutoSend}
                                onAskDraft={handleAskDraft}
                                isSpeaking={ttsSpeakingCardId === card.id}
                                onSpeak={handleSpeakCard}
                                onStopSpeaking={handleStopSpeaking}
                                onReopenExplain={handleReopenExplainCard}
                                autoFlag={autoFlagCardId === card.id}
                                onAutoFlagConsumed={handleClearAutoFlag}
                              />
                            ))
                          )}
                        </div>
                      )}
                    </div>
                  ) : (
                  <div className="hud-scroll min-h-0 min-w-0 flex-1 space-y-2.5 overflow-x-hidden overflow-y-auto px-3 py-3 select-text">
                  {onboardingActive ? (
                    <Suspense fallback={null}>
                      <LazyWelcomeFlow
                        permissions={permissions}
                        primaryNeedsApiKey={primaryNeedsApiKey}
                        localChatbotEnabled={settings?.localChatbotEnabled}
                        sttLanguage={settings?.stt.language}
                        sttModelId={settings?.stt.model}
                        sttStreamingModelId={settings?.stt.streamingModel}
                        embeddedLlmModelId={settings?.anchorPill?.localModel?.model}
                        onChangeSpeechLanguageMode={
                          handleChangeOnboardingSpeechLanguage
                        }
                        onRequestPermission={handleRequestPermission}
                        onRestartApp={handleRestartApp}
                        onOpenModelSettings={handleOpenModelSettings}
                        onComplete={handleCompleteOnboarding}
                      />
                    </Suspense>
                  ) : (
                    <>
                  {showExpandedAmbientInsight && ambientSuggestion && (
                    <Suspense fallback={null}>
                      <LazyAmbientInsightCard
                        payload={ambientSuggestion}
                        onAsk={handleAskAmbientInsight}
                        onCollapseToPill={() => void handleCollapseAmbientInsight()}
                        onDismiss={handleDismissAmbientInsight}
                        onSendToHud={handleSendAmbientToHud}
                        onCopy={(text) => api.copyToClipboard(text)}
                      />
                    </Suspense>
                  )}
                  {showExpandedAmbientBanner && ambientSuggestion && (
                    <Suspense fallback={null}>
                      <LazyAmbientSuggestionStrip
                        variant="banner"
                        payload={ambientSuggestion}
                        onOpen={handleOpenAmbientSuggestion}
                        onDismiss={handleDismissAmbientInsight}
                      />
                    </Suspense>
                  )}
                  {modeCards.length === 0 && !showExpandedAmbientInsight ? (
                    <div className="flex h-full flex-col items-center justify-center px-4 text-center">
                      {primaryNeedsApiKey ? (
                        <div className="w-full rounded-2xl border border-white/10 bg-[#141923] p-4 text-left">
                          <div className="flex items-center gap-2 text-xs font-semibold text-slate-100">
                            <Sparkles className="h-4 w-4 text-sky-400" />
                            <span>Built-in local AI ready</span>
                          </div>
                          <p className="mt-1.5 text-[12px] leading-relaxed text-slate-300">
                            Ask anything about your screen below using on-device
                            AI, or connect a cloud API key anytime for deeper
                            vision answers.
                          </p>
                          <div className="mt-3 flex flex-col gap-1.5">
                            {!callActive && orcaSessions.length > 0 && (
                              <button
                                type="button"
                                onClick={() =>
                                  handleSelectTarget(
                                    "orcaTerminal",
                                    orcaSessions[0]
                                  )
                                }
                                className="flex items-center justify-center gap-1.5 rounded-xl border border-emerald-400/35 bg-emerald-500/15 px-3 py-2 text-[11.5px] font-medium text-emerald-100 hover:bg-emerald-500/25"
                              >
                                <Terminal className="h-3.5 w-3.5" />
                                <span className="truncate">
                                  Use {orcaSessions[0].label}
                                </span>
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={() => setShowSettings(true)}
                              className="flex items-center justify-center gap-1.5 rounded-xl border border-white/12 bg-white/5 px-3 py-1.5 text-[11.5px] font-medium text-slate-200 hover:bg-white/10"
                            >
                              <KeyRound className="h-3.5 w-3.5 text-sky-300" />
                              <span>Add Cloud API Key (Optional)</span>
                            </button>
                          </div>
                        </div>
                      ) : transcriptOpen ? (
                        <div className="max-w-[290px] space-y-1.5">
                          <Headphones className="mx-auto h-6 w-6 text-emerald-400/80" />
                          <p className="text-[13px] font-medium text-slate-100">
                            Recording transcript is live
                          </p>
                          <p className="text-[12px] leading-relaxed text-slate-400">
                            AI stays quiet until you ask. Flag lines or
                            highlight phrases above, or ask any question below
                            against the transcript and Dashcam memory.
                          </p>
                        </div>
                      ) : dictateArmed ? (
                        <div className="max-w-[290px] space-y-1.5">
                          <p className="text-[13px] font-medium text-slate-200">
                            {alwaysOnVoice?.enabled && alwaysOnVoice.muted
                              ? "Dictation muted"
                              : alwaysOnVoice?.enabled
                                ? "Always-on dictation ready"
                                : "Dashcam & Voice Type ready"}
                          </p>
                          <p className="text-[12px] leading-relaxed text-slate-400">
                            {alwaysOnVoice?.enabled && alwaysOnVoice.muted
                              ? `Microphone is closed. Press ${hotkeyLabels.ptt} to unmute Always-On dictation.`
                              : "Everything you say types straight into your focused app, while Dashcam remembers your screen & audio for queries below."}
                          </p>
                        </div>
                      ) : (
                        <div className="max-w-[300px] space-y-3">
                          <div className="space-y-1">
                            <MessageSquare className="mx-auto h-5 w-5 text-sky-400/85" />
                            <p className="text-[13px] font-medium text-slate-100">
                              Ask about your screen, Dashcam, or {BRAND.name} settings
                            </p>
                            <p className="text-[11px] leading-snug text-slate-400">
                              Ask how features work, check what&apos;s supported, or say what to change in plain English.
                            </p>
                            <p className="text-[11.5px] text-slate-400">
                              <kbd className="rounded border border-white/15 bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-slate-200">
                                {hotkeyLabels.ptt}
                              </kbd>{" "}
                              speak ·{" "}
                              <kbd className="rounded border border-white/15 bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-slate-200">
                                {hotkeyLabels.shortcutHints}
                              </kbd>{" "}
                              shortcuts
                            </p>
                          </div>
                          <div className="flex flex-wrap justify-center gap-1.5">
                            {(isReadingAppFocused
                              ? READING_QUICK_PROMPTS
                              : QUICK_PROMPTS
                            ).map((q) => (
                              <button
                                type="button"
                                key={q}
                                onClick={() => handleQuickPrompt(q)}
                                className="rounded-full border border-white/12 bg-white/[0.05] px-3 py-1 text-[11px] text-slate-200 transition hover:border-sky-400/40 hover:bg-sky-500/15 hover:text-sky-100"
                              >
                                {q}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  ) : (
                    <>
                      <div
                        data-testid="activity-log-toolbar"
                        className={`flex min-w-0 items-center justify-between gap-2 px-0.5 ${
                          shortcutBadgesVisible ? "flex-wrap gap-y-1" : ""
                        }`}
                      >
                        <div className="flex min-w-0 items-center gap-1.5">
                          <span className="shrink-0 whitespace-nowrap text-[10.5px] font-semibold uppercase tracking-wider text-slate-400">
                            {transcriptOpen
                              ? "Conversation"
                              : dictateArmed
                                ? "Activity Log"
                                : "Feed"}
                          </span>
                          <span className="shrink-0 rounded-full bg-white/[0.07] px-1.5 py-0.5 font-mono text-[10px] leading-none text-slate-300">
                            {!transcriptOpen && feedContextFilter === "current"
                              ? `${visibleCards.length}/${modeCards.length}`
                              : modeCards.length}
                          </span>
                          {!transcriptOpen && focusedAppName && !focusedWindowRedacted && (
                            <div className="inline-flex shrink-0 items-center rounded-md border border-white/10 bg-white/[0.03] p-0.5 text-[10px]">
                              <button
                                type="button"
                                onMouseDown={(e) => e.preventDefault()}
                                onClick={() => setFeedContextFilter("all")}
                                className={`whitespace-nowrap rounded px-1.5 py-0.5 font-medium leading-none transition ${
                                  feedContextFilter === "all"
                                    ? "bg-white/12 text-white"
                                    : "text-slate-400 hover:text-slate-200"
                                }`}
                              >
                                All
                              </button>
                              <button
                                type="button"
                                onMouseDown={(e) => e.preventDefault()}
                                onClick={() => setFeedContextFilter("current")}
                                title={`Show only entries for ${
                                  focusedSubContext
                                    ? `${focusedAppName} · ${focusedSubContext}`
                                    : focusedAppName
                                }`}
                                className={`inline-flex items-center gap-1 whitespace-nowrap rounded px-1.5 py-0.5 font-medium leading-none transition ${
                                  feedContextFilter === "current"
                                    ? "bg-white/12 text-white"
                                    : "text-slate-400 hover:text-slate-200"
                                }`}
                              >
                                <span
                                  className={`h-1.5 w-1.5 shrink-0 rounded-full ${focusedContextPalette.dot}`}
                                />
                                <span>Current</span>
                              </button>
                            </div>
                          )}
                        </div>
                        <div className="flex shrink-0 items-center gap-0.5">
                          {ttsSpeakingCardId ? (
                            <button
                              type="button"
                              onMouseDown={(e) => e.preventDefault()}
                              onClick={handleStopSpeaking}
                              aria-label="Stop spoken reply"
                              title="Stop spoken reply"
                              className="inline-flex h-6 shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-emerald-400/40 bg-emerald-500/20 px-1.5 text-[10px] font-medium text-emerald-100 transition hover:bg-emerald-500/35"
                            >
                              <Volume2 className="h-3 w-3 shrink-0 animate-pulse text-emerald-300" />
                              <span>Stop</span>
                              <Square className="h-2 w-2 shrink-0 fill-current" />
                            </button>
                          ) : !transcriptOpen ? (
                            <button
                              type="button"
                              onMouseDown={(e) => e.preventDefault()}
                              onClick={() => void handleToggleSpeakAgentReplies()}
                              aria-label={
                                (settings?.speakAgentReplies ?? false)
                                  ? "Mute spoken Ask replies"
                                  : "Enable spoken Ask replies"
                              }
                              title={
                                (settings?.speakAgentReplies ?? false)
                                  ? "Voice replies ON — Ask HUD answers speak aloud automatically (muted in meetings). Click to mute."
                                  : "Voice replies OFF — click to automatically hear Ask HUD answers spoken aloud."
                              }
                              className={`inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md transition ${
                                (settings?.speakAgentReplies ?? false)
                                  ? "bg-sky-500/15 text-sky-300 hover:bg-sky-500/25 hover:text-sky-100"
                                  : "text-slate-500 hover:bg-white/8 hover:text-slate-200"
                              }`}
                            >
                              {(settings?.speakAgentReplies ?? false) ? (
                                <Volume2 className="h-3.5 w-3.5" />
                              ) : (
                                <VolumeX className="h-3.5 w-3.5" />
                              )}
                            </button>
                          ) : null}
                          <button
                            type="button"
                            onClick={handleCopyAllLogs}
                            aria-label="Copy all log entries"
                            className={`inline-flex h-6 shrink-0 items-center justify-center gap-1 rounded-md text-[10px] transition ${
                              copiedAll || shortcutBadgesVisible
                                ? "px-1.5"
                                : "w-6"
                            } ${
                              copiedAll
                                ? "bg-emerald-500/15 text-emerald-300"
                                : "text-slate-400 hover:bg-white/8 hover:text-slate-100"
                            }`}
                            title={`Copy entire log to clipboard (${hotkeyLabels.copyLogs})`}
                          >
                            {copiedAll ? (
                              <>
                                <Check className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                                <span className="whitespace-nowrap font-medium">
                                  Copied
                                </span>
                              </>
                            ) : (
                              <Copy className="h-3.5 w-3.5 shrink-0" />
                            )}
                            {shortcutBadgesVisible && (
                              <Keycap label={hotkeyLabels.copyLogs} size="xs" />
                            )}
                          </button>
                          <button
                            type="button"
                            onClick={handleClearCards}
                            aria-label="Clear log"
                            title={`Clear feed (${hotkeyLabels.clearLogs}) — hides cards here without deleting saved history`}
                            className={`inline-flex h-6 shrink-0 items-center justify-center gap-1 rounded-md text-[10px] text-slate-400 transition hover:bg-white/8 hover:text-slate-100 ${
                              shortcutBadgesVisible ? "px-1.5" : "w-6"
                            }`}
                          >
                            <RotateCcw className="h-3.5 w-3.5 shrink-0" />
                            {shortcutBadgesVisible && (
                              <Keycap label={hotkeyLabels.clearLogs} size="xs" />
                            )}
                          </button>
                        </div>
                      </div>
                      {visibleCards.length === 0 ? (
                        <div className="rounded-xl border border-dashed border-white/10 bg-white/[0.02] px-3 py-5 text-center">
                          <p className="text-[11.5px] font-medium text-slate-300">
                            No entries in{" "}
                            <span className="text-white">
                              {focusedSubContext || focusedAppName}
                            </span>{" "}
                            yet
                          </p>
                          <p className="mt-1 text-[10.5px] text-slate-500">
                            Dictate here to start a new thread, or{" "}
                            <button
                              type="button"
                              onClick={() => setFeedContextFilter("all")}
                              className="text-sky-300 underline-offset-2 hover:underline"
                            >
                              view all {modeCards.length} entries
                            </button>
                            .
                          </p>
                        </div>
                      ) : (
                        visibleCards.map((card) => (
                            <HudCardItem
                              key={card.id}
                              card={card}
                              activeTargetKind={
                                callActive ? "directVlm" : settings?.activeTarget.kind
                              }
                              hideContextBadge={shouldHideCardContextBadge(card, {
                                transcriptOpen,
                                feedContextFilter,
                                focusedWindow,
                                focusedWindowRedacted,
                              })}
                              onDismiss={handleDismissCard}
                              onCopy={handleCopyText}
                              onAction={handleCardAction}
                              onFlagDrop={handleFlagDictationDrop}
                              onOpenReprosFolder={handleOpenDictationReprosFolder}
                              sendAskHotkeyLabel={hotkeyLabels.sendAsk}
                              cancelAutoSendHotkeyLabel={hotkeyLabels.cancelAutoSend}
                              sendKeywords={activeSendKeywords}
                              onSendAskVoice={handleSendActiveAskVoice}
                              onCancelAutoSend={handleCancelActiveAutoSend}
                              onAskDraft={handleAskDraft}
                              isSpeaking={ttsSpeakingCardId === card.id}
                              onSpeak={handleSpeakCard}
                              onStopSpeaking={handleStopSpeaking}
                              onReopenExplain={handleReopenExplainCard}
                              autoFlag={autoFlagCardId === card.id}
                              onAutoFlagConsumed={handleClearAutoFlag}
                            />
                        ))
                      )}
                    </>
                  )}
                    </>
                  )}
                </div>
                  ))}

                {/* Universal Bottom Prompt Bar — hidden during Setup Checklist onboarding */}
                {!onboardingActive && (
                  <PromptBar
                    voiceState={voiceState}
                    callActive={transcriptOpen}
                    flaggedCount={flaggedExcerpts.length}
                    activeTargetKind={settings?.activeTarget.kind}
                    isStreaming={isStreaming}
                    pttHotkeyLabel={hotkeyLabels.ptt}
                    sendAskHotkeyLabel={
                      activeAskListeningCard || !dictateArmed
                        ? hotkeyLabels.sendAsk
                        : undefined
                    }
                    captureAskHotkeyLabel={hotkeyLabels.captureAsk}
                    copyBriefHotkeyLabel={hotkeyLabels.copyBrief}
                    shortcutBadgesVisible={shortcutBadgesVisible}
                    askSendKeyword={
                      activeAskListeningCard || !dictateArmed
                        ? activeSendKeywords.join(", ") || null
                        : null
                    }
                    codePresets={codePresets}
                    activePresetId={settings?.activePresetId}
                    onToggleVoice={handleToggleVoice}
                    onSubmitPrompt={handleSubmitPrompt}
                    onCopyAgentBrief={handleCopyAgentBrief}
                    onCancelStream={handleCancelStream}
                    onSelectPreset={handleSelectPreset}
                    onClearFlags={handleClearFlags}
                  />
                )}

                {/* Dedicated Deep-Dive Reader Pop-Up Section for Clicked Transcript Parts */}
                {activeInspect && (
                  <Suspense fallback={null}>
                    <LazyTranscriptInspector
                      inspect={activeInspect}
                      card={
                        activeInspect.cardId
                          ? inspectCards[activeInspect.cardId] ?? null
                          : null
                      }
                      cachedLenses={activeInspectCachedLenses}
                      callAgentStreaming={isStreaming}
                      latestLiveLine={
                        callInterim.system ||
                        callInterim.user ||
                        (transcripts.length > 0
                          ? transcripts[transcripts.length - 1].text
                          : null)
                      }
                      onSelectLens={handleSelectInspectLens}
                      onRegenerate={handleRegenerateInspect}
                      onAskCustom={handleAskCustomInspect}
                      onCancelStream={handleCancelInspectStream}
                      onCopy={handleCopyText}
                      onClose={handleCloseInspect}
                    />
                  </Suspense>
                )}
              </div>
            )}
          </>
        )}
      </div>
      <RecordingConsentModal
        open={recordingConsentOpen}
        actionLabel="Start Record Mode"
        onConfirm={handleConfirmRecordingConsent}
        onCancel={() => setRecordingConsentOpen(false)}
      />
    </div>
  );
}
