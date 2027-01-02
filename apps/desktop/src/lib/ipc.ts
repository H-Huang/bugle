import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import {
  availableMonitors,
  currentMonitor,
  getCurrentWindow,
  LogicalSize,
  PhysicalPosition,
  type Monitor,
} from "@tauri-apps/api/window";
import { writeText } from "@tauri-apps/plugin-clipboard-manager";
import { getHudWindowSizeDimensions } from "./hudSurface";
import {
  buildSavedWindowPosition,
  clampWindowToMonitor,
  COMPACT_WINDOW_MIN_SIZE,
  computeResizedWindowGeometry,
  computeTargetWindowPosition,
  EXPANDED_WINDOW_MIN_SIZE,
  isWindowSizeValidForSlot,
  loadSavedWindowPosition,
  pickMonitorForPoint,
  resolveTargetMonitor,
  saveWindowPosition,
  type PhysicalMonitorBounds,
  type SavedWindowPosition,
} from "./hudWindowPosition";
import type {
  AccountAuthProvider,
  AgentBriefSummary,
  AlwaysOnVoiceStatus,
  AnchorLocalModelStatus,
  AnchorPillPayload,
  AnchorPillVoiceEvent,
  AppReleaseInfo,
  AppResourceUsage,
  HardwareTierReport,
  AppSettings,
  AttentionItem,
  AttentionQueueSnapshot,
  AudioInputDeviceInfo,
  BootstrapState,
  CachedWorkBrief,
  CallInspectLens,
  ContextOverride,
  ContextSnapshot,
  DashcamStatus,
  DevFlagSummary,
  DevRecorderStats,
  DictationReproSummary,
  DevPreviewScenario,
  DictationStylePreset,
  DictationStylePreviewRequest,
  DictationStylePreviewResponse,
  PlaygroundVoiceCaptureResult,
  PlaygroundVoicePollResult,
  DiscoveredSession,
  EmbeddedLlmModelInfo,
  FastPreviewFrame,
  FrontendCrashReportResult,
  HudEvent,
  HudWindowSizePreset,
  InstalledAdapter,
  InstalledTool,
  ResolvedAdapter,
  ThreadCatchupCard,
  McpClientStatus,
  McpInstallResult,
  McpToolUsageAnalyticsSummary,
  McpUsageStats,
  PipelinePerfReport,
  AdaptiveUserProfile,
  MyDataDbTableName,
  MyDataOverview,
  MyDataTablePage,
  MyDataTelemetryAnalytics,
  MyDataTimelineItem,
  UserProfileOverrides,
  TraceExportPreview,
  TraceExportResult,
  TraceSharingConfig,
  WorkEpisodeDetail,
  WorkEpisodeRow,
  WorkEpisodeShareState,
  OwnerVoiceprintStatus,
  OwnerVoiceSampleResult,
  OwnerVoiceTestResult,
  PermissionStatus,
  PersonalLoraStatus,
  PromptBarVoiceEvent,
  ProviderKind,
  RecentWindowEntry,
  RecordAssistMode,
  RecordWordCorrectionResult,
  SavedDashcamClip,
  SavedTranscriptSummary,
  SaveTranscriptContextInput,
  SaveTranscriptFlagInput,
  SaveTranscriptSectionInput,
  SecretKeyStatus,
  StealthVerification,
  ToolOverrides,
  ToolRouteState,
  TranscriptSessionDetail,
  TranscriptSessionSummary,
  UpdateChannel,
  UpdateCheckResult,
  UpdateProgressEvent,
  UpdaterStatus,
  VoiceDatasetStats,
  VoiceInspectorState,
  WhisperModelInfo,
} from "../types";

// Multiplex all frontend subscribers onto a single Tauri IPC event listener so
// opening drawers/panels never duplicates JSON deserialization across the bridge.
type HudEventCallback = (evt: HudEvent) => void;
const hudSubscribers = new Set<HudEventCallback>();
let sharedUnlisten: UnlistenFn | null = null;
let sharedListenPromise: Promise<void> | null = null;

async function ensureSharedHudListener(): Promise<void> {
  if (sharedUnlisten) return;
  if (!sharedListenPromise) {
    sharedListenPromise = listen<HudEvent>("hud-event", (event) => {
      const payload = event.payload;
      for (const cb of hudSubscribers) {
        try {
          cb(payload);
        } catch (err) {
          console.error("HUD event subscriber error:", err);
        }
      }
    })
      .then((unlisten) => {
        if (hudSubscribers.size === 0) {
          unlisten();
        } else {
          sharedUnlisten = unlisten;
        }
      })
      .finally(() => {
        sharedListenPromise = null;
      });
  }
  await sharedListenPromise;
}

// Scope window-targeted events to the current webview label (`EventTarget::AnyLabel`) so
// backend `app.emit_to(label, ...)` calls only reach their intended window while global
// `app.emit(...)` broadcasts still deliver once per subscribed window.
function listenCurrentWindow<T>(
  event: string,
  cb: (payload: T) => void
): Promise<UnlistenFn> {
  let target: string | undefined;
  try {
    const label = getCurrentWindow().label;
    if (typeof label === "string" && label.length > 0) {
      target = label;
    }
  } catch {
    // Non-Tauri preview/test fallback: subscribe without an explicit target.
  }
  return target
    ? listen<T>(event, (e) => cb(e.payload), { target })
    : listen<T>(event, (e) => cb(e.payload));
}

let defaultExpandedSize: { width: number; height: number } =
  getHudWindowSizeDimensions("standard");
let savedExpandedSize: { width: number; height: number } | null = null;
let savedPreSettingsSize: { width: number; height: number } | null = null;
let savedPreSettingsPos: { x: number; y: number } | null = null;
let expandedSettingsPos: { x: number; y: number } | null = null;
let settingsExpandPending = false;
let windowGeomSeq = 0;
let savedCompactPosition: SavedWindowPosition | null =
  loadSavedWindowPosition("compact");
let savedExpandedPosition: SavedWindowPosition | null =
  loadSavedWindowPosition("expanded");
let programmaticMoveDepth = 0;
let programmaticMoveIgnoreUntilMs = 0;
let lastKnownCompactMode = false;

interface CachedMonitorLayout {
  fetchedAt: number;
  scale: number;
  monitors: PhysicalMonitorBounds[];
  currentMonitor: PhysicalMonitorBounds | null;
}

const MONITOR_LAYOUT_CACHE_TTL_MS = 5000;
let cachedMonitorLayout: CachedMonitorLayout | null = null;
if (typeof window !== "undefined") {
  window.addEventListener("resize", () => {
    cachedMonitorLayout = null;
  });
}

async function getMonitorLayout(
  win: ReturnType<typeof getCurrentWindow>
): Promise<{
  scale: number;
  monitors: PhysicalMonitorBounds[];
  fallbackMon: PhysicalMonitorBounds | null;
}> {
  const now = Date.now();
  if (
    cachedMonitorLayout &&
    now - cachedMonitorLayout.fetchedAt < MONITOR_LAYOUT_CACHE_TTL_MS
  ) {
    return {
      scale: cachedMonitorLayout.scale,
      monitors: cachedMonitorLayout.monitors,
      fallbackMon: cachedMonitorLayout.currentMonitor,
    };
  }
  const [scale, curMon, allMons] = await Promise.all([
    win.scaleFactor(),
    currentMonitor().catch(() => null),
    availableMonitors().catch(() => [] as Monitor[]),
  ]);
  const monitors = allMons
    .map(toMonitorBounds)
    .filter((m): m is PhysicalMonitorBounds => m !== null);
  const fallbackMon = toMonitorBounds(curMon);
  cachedMonitorLayout = {
    fetchedAt: now,
    scale,
    monitors,
    currentMonitor: fallbackMon,
  };
  return { scale, monitors, fallbackMon };
}

function toMonitorBounds(mon: Monitor | null): PhysicalMonitorBounds | null {
  if (!mon) return null;
  const rawScale = (mon as { scaleFactor?: unknown }).scaleFactor;
  return {
    x: mon.position.x,
    y: mon.position.y,
    width: mon.size.width,
    height: mon.size.height,
    scaleFactor:
      typeof rawScale === "number" && Number.isFinite(rawScale) && rawScale > 0
        ? rawScale
        : undefined,
  };
}

function beginProgrammaticMove(): void {
  programmaticMoveDepth += 1;
  programmaticMoveIgnoreUntilMs = Date.now() + 360;
}

function endProgrammaticMove(): void {
  programmaticMoveDepth = Math.max(0, programmaticMoveDepth - 1);
  programmaticMoveIgnoreUntilMs = Date.now() + 360;
}

function isProgrammaticMoveActive(): boolean {
  return programmaticMoveDepth > 0 || Date.now() < programmaticMoveIgnoreUntilMs;
}

export const api = {
  getBootstrapState: () => invoke<BootstrapState>("get_bootstrap_state"),
  updateSettings: (settings: AppSettings) =>
    invoke<AppSettings>("update_settings", { settings }),
  setSecretKey: (provider: string, key: string) =>
    invoke<SecretKeyStatus>("set_secret_key", { provider, key }),
  listWhisperModels: () => invoke<WhisperModelInfo[]>("list_whisper_models"),
  listAudioInputDevices: () =>
    invoke<AudioInputDeviceInfo[]>("list_audio_input_devices"),
  downloadWhisperModel: (modelId: string) =>
    invoke<WhisperModelInfo>("download_whisper_model", { modelId }),
  deleteWhisperModel: (modelId: string) =>
    invoke<WhisperModelInfo[]>("delete_whisper_model", { modelId }),
  getVoiceDatasetStats: () =>
    invoke<VoiceDatasetStats>("get_voice_dataset_stats"),
  getOwnerVoiceprintStatus: () =>
    invoke<OwnerVoiceprintStatus>("get_owner_voiceprint_status"),
  startOwnerVoiceCapture: () => invoke<void>("start_owner_voice_capture"),
  cancelOwnerVoiceCapture: () => invoke<void>("cancel_owner_voice_capture"),
  finishOwnerVoiceSample: (
    promptText: string,
    saveForTraining = true,
    replaceClipId?: string | null
  ) =>
    invoke<OwnerVoiceSampleResult>("finish_owner_voice_sample", {
      promptText,
      saveForTraining,
      replaceClipId: replaceClipId ?? null,
    }),
  testOwnerVoiceMatch: () =>
    invoke<OwnerVoiceTestResult>("test_owner_voice_match"),
  getOwnerVoiceEnrollmentClipWav: (clipId: string) =>
    invoke<string>("get_owner_voice_enrollment_clip_wav", { clipId }),
  deleteOwnerVoiceSample: (clipId: string) =>
    invoke<OwnerVoiceprintStatus>("delete_owner_voice_sample", { clipId }),
  clearOwnerVoiceprint: () =>
    invoke<OwnerVoiceprintStatus>("clear_owner_voiceprint"),
  getPersonalLoraStatus: () =>
    invoke<PersonalLoraStatus>("get_personal_lora_status"),
  startPersonalLoraTraining: (args?: {
    includeDevRecorder?: boolean;
    allowBattery?: boolean;
    force?: boolean;
  }) =>
    invoke<PersonalLoraStatus>("start_personal_lora_training", {
      includeDevRecorder: args?.includeDevRecorder,
      allowBattery: args?.allowBattery ?? true,
      force: args?.force ?? false,
    }),
  runPersonalLoraEval: (args?: { includeDevRecorder?: boolean }) =>
    invoke<PersonalLoraStatus>("run_personal_lora_eval", {
      includeDevRecorder: args?.includeDevRecorder,
    }),
  revertPersonalParakeetModel: () =>
    invoke<PersonalLoraStatus>("revert_personal_parakeet_model"),
  cancelPersonalLoraTraining: () =>
    invoke<PersonalLoraStatus>("cancel_personal_lora_training"),
  setPersonalLoraSchedule: (enabled: boolean, includeDevRecorder = false) =>
    invoke<PersonalLoraStatus>("set_personal_lora_schedule", {
      enabled,
      includeDevRecorder,
    }),
  onPersonalLoraStatus: (
    cb: (status: PersonalLoraStatus) => void
  ): Promise<UnlistenFn> =>
    listen<PersonalLoraStatus>("personal-lora-status", (e) => cb(e.payload)),
  openVoiceDatasetFolder: () => invoke<void>("open_voice_dataset_folder"),
  openLocalDataExplorer: (section?: string) =>
    invoke<void>("open_local_data_explorer", { section: section ?? null }),
  onDataExplorerSection: (cb: (section: string) => void): Promise<UnlistenFn> =>
    listen<string>("data-explorer-section", (e) => cb(e.payload)),
  openVoiceDatasetInspector: () => invoke<void>("open_voice_dataset_inspector"),
  getVoiceDatasetInspectorState: (includeDevRecorder?: boolean) =>
    invoke<VoiceInspectorState>("get_voice_dataset_inspector_state", {
      includeDevRecorder: includeDevRecorder ?? null,
    }),
  runVoiceDatasetAudit: (includeDevRecorder?: boolean) =>
    invoke<VoiceInspectorState>("run_voice_dataset_audit", {
      includeDevRecorder: includeDevRecorder ?? null,
    }),
  readVoiceInspectorWav: (audioPath: string) =>
    invoke<string>("read_voice_inspector_wav", { audioPath }),
  updateVoiceInspectorClip: (args: {
    clipId: string;
    source: string;
    audioPath: string;
    correctedText?: string | null;
    excludedFromTraining?: boolean | null;
    exclusionReason?: string | null;
    includeDevRecorder?: boolean | null;
  }) => invoke<VoiceInspectorState>("update_voice_inspector_clip", args),
  deleteVoiceInspectorClip: (args: {
    clipId: string;
    source: string;
    audioPath: string;
    includeDevRecorder?: boolean | null;
  }) => invoke<VoiceInspectorState>("delete_voice_inspector_clip", args),
  bulkExcludeQuarantinedClips: (includeDevRecorder?: boolean) =>
    invoke<VoiceInspectorState>("bulk_exclude_quarantined_clips", {
      includeDevRecorder: includeDevRecorder ?? null,
    }),
  clearVoiceDataset: () => invoke<VoiceDatasetStats>("clear_voice_dataset"),
  clearLearnedVocabulary: () =>
    invoke<VoiceDatasetStats>("clear_learned_vocabulary"),
  flagDictationDrop: (args: {
    cardId: string;
    expectedNote?: string | null;
    correctedText?: string | null;
    feedbackTags?: string[] | null;
  }) =>
    invoke<DictationReproSummary>("flag_dictation_drop", {
      cardId: args.cardId,
      expectedNote: args.expectedNote ?? null,
      correctedText: args.correctedText ?? null,
      feedbackTags: args.feedbackTags?.length ? args.feedbackTags : null,
    }),
  flagRecordMishear: (args?: {
    expectedNote?: string | null;
    excerpt?: string | null;
    seconds?: number | null;
  }) =>
    invoke<DictationReproSummary>("flag_record_mishear", {
      expectedNote: args?.expectedNote ?? null,
      excerpt: args?.excerpt ?? null,
      seconds: args?.seconds ?? null,
    }),
  flagRecordWordCorrection: (args: {
    segmentIds: string[];
    speaker: "user" | "system";
    excerpt: string;
    fullSegmentText?: string | null;
    correctedExcerpt?: string | null;
    sourceContext?: string | null;
  }) =>
    invoke<RecordWordCorrectionResult>("flag_record_word_correction", {
      segmentIds: args.segmentIds,
      speaker: args.speaker,
      excerpt: args.excerpt,
      fullSegmentText: args.fullSegmentText ?? null,
      correctedExcerpt: args.correctedExcerpt ?? null,
      sourceContext: args.sourceContext ?? null,
    }),
  openDictationReprosFolder: () =>
    invoke<void>("open_dictation_repros_folder"),
  flagDevIssue: (args?: { note?: string | null; seconds?: number | null }) =>
    invoke<DevFlagSummary>("flag_dev_issue", {
      note: args?.note ?? null,
      seconds: args?.seconds ?? null,
    }),
  toggleVoiceFlag: (args?: {
    excerpt?: string | null;
    seconds?: number | null;
  }) =>
    invoke<boolean>("toggle_voice_flag", {
      excerpt: args?.excerpt ?? null,
      seconds: args?.seconds ?? null,
    }),
  finishVoiceFlag: (noteOverride?: string | null) =>
    invoke<boolean>("finish_voice_flag", {
      noteOverride: noteOverride ?? null,
    }),
  cancelVoiceFlag: () => invoke<boolean>("cancel_voice_flag"),
  getDevRecorderStats: () =>
    invoke<DevRecorderStats>("get_dev_recorder_stats"),
  openDevRecorderFolder: () => invoke<void>("open_dev_recorder_folder"),
  clearDevRecorderClips: () =>
    invoke<DevRecorderStats>("clear_dev_recorder_clips"),
  getMyDataOverview: () => invoke<MyDataOverview>("get_my_data_overview"),
  refreshAdaptiveProfile: () =>
    invoke<AdaptiveUserProfile>("refresh_adaptive_profile"),
  updateAdaptiveProfileOverrides: (overrides: UserProfileOverrides) =>
    invoke<AdaptiveUserProfile>("update_adaptive_profile_overrides", {
      overrides,
    }),
  resetAdaptiveProfile: () =>
    invoke<AdaptiveUserProfile>("reset_adaptive_profile"),
  queryMyDataTimeline: (args?: {
    filter?: string | null;
    query?: string | null;
    limit?: number | null;
  }) =>
    invoke<MyDataTimelineItem[]>("query_my_data_timeline", {
      filter: args?.filter ?? null,
      query: args?.query ?? null,
      limit: args?.limit ?? null,
    }),
  clearMyDataStore: (storeId: string) =>
    invoke<MyDataOverview>("clear_my_data_store", { storeId }),
  openMyDataPath: (path: string) => invoke<void>("open_my_data_path", { path }),
  getMyDataFrictionAnalytics: (args?: {
    sinceDays?: number | null;
    recentLimit?: number | null;
  }) =>
    invoke<MyDataTelemetryAnalytics>("get_my_data_friction_analytics", {
      sinceDays: args?.sinceDays ?? null,
      recentLimit: args?.recentLimit ?? null,
    }),
  recordShortcutUsage: (
    actionId: string,
    triggerKind: "global_hotkey" | "leader_key" | "hud_local",
    shortcut: string
  ) =>
    invoke<void>("record_shortcut_usage", {
      actionId,
      triggerKind,
      shortcut,
    }),
  queryMyDataDbTable: (args: {
    table: MyDataDbTableName;
    query?: string | null;
    status?: string | null;
    limit?: number | null;
  }) =>
    invoke<MyDataTablePage>("query_my_data_db_table", {
      table: args.table,
      query: args.query ?? null,
      status: args.status ?? null,
      limit: args.limit ?? null,
    }),
  setFrictionSignalStatus: (
    id: string,
    status: "open" | "ignored" | "promoted"
  ) => invoke<boolean>("set_friction_signal_status", { id, status }),
  setCrashStatus: (id: string, status: "open" | "resolved" | "ignored") =>
    invoke<boolean>("set_crash_status", { id, status }),
  reportFrontendCrash: (args: {
    kind: "frontend_error" | "frontend_rejection";
    message: string;
    stack?: string | null;
    componentStack?: string | null;
    location?: string | null;
  }) =>
    invoke<FrontendCrashReportResult>("report_frontend_crash", {
      kind: args.kind,
      message: args.message,
      stack: args.stack ?? null,
      componentStack: args.componentStack ?? null,
      location: args.location ?? null,
    }),
  listMyDataWorkEpisodes: (args?: {
    shareState?: string | null;
    query?: string | null;
    limit?: number | null;
  }) =>
    invoke<WorkEpisodeRow[]>("list_my_data_work_episodes", {
      shareState: args?.shareState ?? null,
      query: args?.query ?? null,
      limit: args?.limit ?? null,
    }),
  getMyDataWorkEpisode: (episodeId: string) =>
    invoke<WorkEpisodeDetail | null>("get_my_data_work_episode", {
      episodeId,
    }),
  setWorkEpisodeShareState: (
    episodeId: string,
    shareState: WorkEpisodeShareState
  ) =>
    invoke<boolean>("set_work_episode_share_state", {
      episodeId,
      shareState,
    }),
  connectTraceAccount: (args: {
    provider?: AccountAuthProvider;
    email?: string | null;
    displayName?: string | null;
    userId?: string | null;
  }) =>
    invoke<AppSettings>("connect_trace_account", {
      provider: args.provider ?? "google",
      email: args.email ?? null,
      displayName: args.displayName ?? null,
      userId: args.userId ?? null,
    }),
  disconnectTraceAccount: () =>
    invoke<AppSettings>("disconnect_trace_account"),
  setTraceSharingConfig: (config: TraceSharingConfig) =>
    invoke<AppSettings>("set_trace_sharing_config", { config }),
  previewMyDataTraceExport: () =>
    invoke<TraceExportPreview>("preview_my_data_trace_export"),
  exportMyDataWorkTraces: () =>
    invoke<TraceExportResult>("export_my_data_work_traces"),
  getPermissions: () => invoke<PermissionStatus>("get_permissions"),
  requestPermission: (kind: string) =>
    invoke<PermissionStatus>("request_os_permission", { kind }),
  restartApp: () => invoke<void>("restart_app"),
  toggleStealth: () => invoke<boolean>("toggle_stealth"),
  verifyStealth: () => invoke<StealthVerification>("verify_stealth"),
  getDashcamStatus: () => invoke<DashcamStatus>("get_dashcam_status"),
  setDashcamPaused: (paused: boolean) =>
    invoke<DashcamStatus>("set_dashcam_paused", { paused }),
  saveDashcamClip: (args: {
    lastMinutes: number;
    title?: string | null;
    flaggedExcerpts?: string[] | null;
  }) =>
    invoke<SavedDashcamClip>("save_dashcam_clip", {
      lastMinutes: args.lastMinutes,
      title: args.title ?? null,
      flaggedExcerpts:
        args.flaggedExcerpts && args.flaggedExcerpts.length > 0
          ? args.flaggedExcerpts
          : null,
    }),
  startDashcamSession: (title?: string | null) =>
    invoke<DashcamStatus>("start_dashcam_session", { title: title ?? null }),
  stopDashcamSession: (flaggedExcerpts?: string[] | null) =>
    invoke<SavedDashcamClip | null>("stop_dashcam_session", {
      flaggedExcerpts:
        flaggedExcerpts && flaggedExcerpts.length > 0 ? flaggedExcerpts : null,
    }),
  openDashcamClip: (path: string, revealInFolder = false) =>
    invoke<void>("open_dashcam_clip", { path, revealInFolder }),
  getToolRouteState: () => invoke<ToolRouteState>("get_tool_route_state"),
  setToolOverrides: (overrides: ToolOverrides) =>
    invoke<ToolRouteState>("set_tool_overrides", { overrides }),
  setVoiceAppAction: (appName: string, action: "type" | "ask" | "auto") =>
    invoke<ToolRouteState>("set_voice_app_action", { appName, action }),
  setVoiceAppStyle: (appName: string, style: DictationStylePreset) =>
    invoke<ToolRouteState>("set_voice_app_style", { appName, style }),
  previewDictationStyle: (request: DictationStylePreviewRequest) =>
    invoke<DictationStylePreviewResponse>("preview_dictation_style", { request }),
  pollStylePlaygroundVoiceCapture: (prevSamples?: number | null) =>
    invoke<PlaygroundVoicePollResult>("poll_style_playground_voice_capture", {
      prevSamples: prevSamples ?? null,
    }),
  finishStylePlaygroundVoiceCapture: () =>
    invoke<PlaygroundVoiceCaptureResult>("finish_style_playground_voice_capture"),
  triggerDevPreview: (scenario: DevPreviewScenario) =>
    invoke<string>("trigger_dev_preview", { scenario }),
  clearDevPreviews: () => invoke<number>("clear_dev_previews"),
  toggleAlwaysOnVoiceMute: () =>
    invoke<AlwaysOnVoiceStatus>("toggle_always_on_voice_mute"),
  listInstalledTools: () => invoke<InstalledTool[]>("list_installed_tools"),
  reloadInstalledTools: () => invoke<InstalledTool[]>("reload_installed_tools"),
  setToolEnabled: (toolId: string, enabled: boolean) =>
    invoke<InstalledTool[]>("set_tool_enabled", { toolId, enabled }),
  invokeCustomToolAction: (args: {
    toolId: string;
    actionId: string;
    selectedText?: string | null;
    customPrompt?: string | null;
  }) =>
    invoke<void>("invoke_custom_tool_action", {
      toolId: args.toolId,
      actionId: args.actionId,
      selectedText: args.selectedText ?? null,
      customPrompt: args.customPrompt ?? null,
    }),
  openToolsFolder: () => invoke<void>("open_tools_folder"),
  createStarterTool: () => invoke<InstalledTool[]>("create_starter_tool"),
  listInstalledAdapters: () =>
    invoke<InstalledAdapter[]>("list_installed_adapters"),
  resolveActiveAdapter: () =>
    invoke<ResolvedAdapter>("resolve_active_adapter"),
  reloadInstalledAdapters: () =>
    invoke<InstalledAdapter[]>("reload_installed_adapters"),
  setAdapterEnabled: (adapterId: string, enabled: boolean) =>
    invoke<InstalledAdapter[]>("set_adapter_enabled", { adapterId, enabled }),
  openAdaptersFolder: () => invoke<void>("open_adapters_folder"),
  createStarterAdapter: () =>
    invoke<InstalledAdapter[]>("create_starter_adapter"),
  setCallMode: (enabled: boolean) => invoke<boolean>("set_call_mode", { enabled }),
  setCallPaused: (paused: boolean) => invoke<boolean>("set_call_paused", { paused }),
  toggleCallMic: () => invoke<boolean>("toggle_call_mic"),
  setCallAutoAnswer: (enabled: boolean) =>
    invoke<boolean>("set_call_auto_answer", { enabled }),
  askCallCopilot: (mode: RecordAssistMode, flaggedExcerpts?: string[]) =>
    invoke<void>("ask_call_copilot", {
      mode,
      flaggedExcerpts:
        flaggedExcerpts && flaggedExcerpts.length > 0 ? flaggedExcerpts : null,
    }),
  inspectCallTranscript: (args: {
    segmentId: string;
    excerpt: string;
    speaker: string;
    lens: CallInspectLens;
    customQuestion?: string | null;
  }) => invoke<string>("inspect_call_transcript", args),
  cancelCallInspect: () => invoke<void>("cancel_call_inspect"),
  captureRecordingContextSnapshot: () =>
    invoke<SaveTranscriptContextInput | null>(
      "capture_recording_context_snapshot"
    ),
  saveCallTranscript: (args: {
    title?: string | null;
    context?: string | null;
    sections: SaveTranscriptSectionInput[];
    flaggedExcerpts?: SaveTranscriptFlagInput[] | null;
    pageContexts?: SaveTranscriptContextInput[] | null;
    includePageContext?: boolean;
    durationSecs?: number | null;
    existingFileName?: string | null;
  }) =>
    invoke<SavedTranscriptSummary>("save_call_transcript", {
      title: args.title ?? null,
      context: args.context ?? null,
      sections: args.sections,
      flaggedExcerpts:
        args.flaggedExcerpts && args.flaggedExcerpts.length > 0
          ? args.flaggedExcerpts
          : null,
      pageContexts:
        args.pageContexts && args.pageContexts.length > 0
          ? args.pageContexts
          : null,
      includePageContext: args.includePageContext ?? true,
      durationSecs: args.durationSecs ?? null,
      existingFileName: args.existingFileName ?? null,
    }),
  openSavedTranscript: (args?: {
    fileName?: string | null;
    reveal?: boolean;
  }) =>
    invoke<void>("open_saved_transcript", {
      fileName: args?.fileName ?? null,
      reveal: args?.reveal ?? false,
    }),
  listTranscriptSessions: (args?: { limit?: number; query?: string | null }) =>
    invoke<TranscriptSessionSummary[]>("list_transcript_sessions", {
      limit: args?.limit ?? 100,
      query: args?.query?.trim() ? args.query.trim() : null,
    }),
  getTranscriptSession: (sessionId: string) =>
    invoke<TranscriptSessionDetail | null>("get_transcript_session", {
      sessionId,
    }),
  renameTranscriptSession: (sessionId: string, title: string) =>
    invoke<TranscriptSessionSummary>("rename_transcript_session", {
      sessionId,
      title,
    }),
  deleteTranscriptSession: (sessionId: string) =>
    invoke<boolean>("delete_transcript_session", { sessionId }),
  mergeTranscriptSessions: (olderSessionId: string, newerSessionId: string) =>
    invoke<TranscriptSessionDetail>("merge_transcript_sessions", {
      olderSessionId,
      newerSessionId,
    }),
  exportTranscriptSessionMarkdown: (sessionId: string) =>
    invoke<SavedTranscriptSummary>("export_transcript_session_markdown", {
      sessionId,
    }),
  startNewTranscriptSession: () =>
    invoke<TranscriptSessionSummary | null>("start_new_transcript_session"),
  clearTranscripts: () => invoke<void>("clear_transcripts"),
  renameCallSpeaker: (speakerId: string, label: string) =>
    invoke<string>("rename_call_speaker", { speakerId, label }),
  mergeCallSpeakers: (sourceId: string, targetId: string) =>
    invoke<string>("merge_call_speakers", { sourceId, targetId }),
  discoverSessions: () => invoke<DiscoveredSession[]>("discover_sessions"),
  captureFastPreview: () =>
    invoke<FastPreviewFrame>("capture_fast_preview_frame"),
  capturePreviewNow: () => invoke<ContextSnapshot>("capture_preview_now"),
  captureAndAsk: (
    prompt?: string,
    flaggedExcerpts?: string[],
    contextOverride?: ContextOverride | null
  ) =>
    invoke<void>("capture_and_ask", {
      prompt: prompt || null,
      flaggedExcerpts:
        flaggedExcerpts && flaggedExcerpts.length > 0 ? flaggedExcerpts : null,
      contextOverride: contextOverride ?? null,
    }),
  getRecentWindows: () => invoke<RecentWindowEntry[]>("get_recent_windows"),
  copyAgentBrief: (args?: {
    prompt?: string | null;
    flaggedExcerpts?: string[] | null;
    contextOverride?: ContextOverride | null;
  }) =>
    invoke<AgentBriefSummary>("copy_agent_brief", {
      prompt: args?.prompt || null,
      flaggedExcerpts:
        args?.flaggedExcerpts && args.flaggedExcerpts.length > 0
          ? args.flaggedExcerpts
          : null,
      contextOverride: args?.contextOverride ?? null,
    }),
  startVoiceRecording: () => invoke<void>("start_voice_recording"),
  stopVoiceAndSubmit: () => invoke<void>("stop_voice_and_submit"),
  setPromptBarFocused: (focused: boolean) =>
    invoke<void>("set_prompt_bar_focused", { focused }),
  cancelPromptBarDictation: () => invoke<void>("cancel_prompt_bar_dictation"),
  sendActiveAskVoice: () => invoke<boolean>("send_active_ask_voice"),
  cancelActiveAutoSend: () => invoke<boolean>("cancel_active_auto_send"),
  getSmartTurnStatus: () =>
    invoke<{ available: boolean; filename: string }>("get_smart_turn_status"),
  cancelActiveStream: () => invoke<void>("cancel_active_stream"),
  stopTtsSpeech: () => invoke<void>("stop_tts_speech"),
  speakCardReply: (cardId: string, text: string) =>
    invoke<boolean>("speak_card_reply", { cardId, text }),
  dismissCard: (cardId: string) => invoke<boolean>("dismiss_card", { cardId }),
  clearCards: (scope?: "all" | "call" | "activity") =>
    invoke<void>("clear_cards", { scope: scope ?? null }),
  triggerCardAction: (cardId: string, actionId: string) =>
    invoke<string>("trigger_card_action", { cardId, actionId }),
  getMcpConfigSnippet: () => invoke<string>("get_mcp_config_snippet"),
  rotateMcpToken: () => invoke<string>("rotate_mcp_token"),
  getMcpClientsStatus: () => invoke<McpClientStatus[]>("get_mcp_clients_status"),
  getMcpUsageStats: () => invoke<McpUsageStats>("get_mcp_usage_stats"),
  getMcpUsageAnalytics: (days = 30) =>
    invoke<McpToolUsageAnalyticsSummary>("get_mcp_usage_analytics", { days }),
  getPipelinePerfStats: () =>
    invoke<PipelinePerfReport>("get_pipeline_perf_stats"),
  resetPipelinePerfStats: () => invoke<void>("reset_pipeline_perf_stats"),
  getAppResourceUsage: () =>
    invoke<AppResourceUsage>("get_app_resource_usage"),
  getHardwareTier: () => invoke<HardwareTierReport>("get_hardware_tier"),
  applyHardwareTierDefaults: () =>
    invoke<AppSettings>("apply_hardware_tier_defaults"),
  unloadLocalAiWorker: () =>
    invoke<AppResourceUsage>("unload_local_ai_worker"),
  installMcpClient: (clientId: string, includeRule = false) =>
    invoke<McpInstallResult>("install_mcp_client", { clientId, includeRule }),
  uninstallMcpClient: (clientId: string) =>
    invoke<McpInstallResult>("uninstall_mcp_client", { clientId }),
  setMcpRuleEnabled: (clientId: string, enabled: boolean) =>
    invoke<McpInstallResult>("set_mcp_rule_enabled", { clientId, enabled }),
  pickLocalPath: (kind: "directory" | "file", prompt?: string) =>
    invoke<string | null>("pick_local_path", {
      kind,
      prompt: prompt ?? null,
    }),
  revealLocalPath: (path: string) => invoke<void>("reveal_local_path", { path }),
  getUpdaterStatus: () => invoke<UpdaterStatus>("get_updater_status"),
  checkForUpdates: (channel?: UpdateChannel) =>
    invoke<UpdateCheckResult>("check_for_updates", {
      channel: channel ?? null,
    }),
  listAvailableReleases: (includePrereleases = true) =>
    invoke<AppReleaseInfo[]>("list_available_releases", {
      includePrereleases,
    }),
  installUpdate: (args?: {
    targetTag?: string | null;
    channel?: UpdateChannel | null;
    restartAfter?: boolean;
  }) =>
    invoke<UpdaterStatus>("install_update", {
      targetTag: args?.targetTag ?? null,
      channel: args?.channel ?? null,
      restartAfter: args?.restartAfter ?? true,
    }),
  setAttentionFlowMode: (enabled: boolean, appScope?: string | null) =>
    invoke<AttentionQueueSnapshot>("set_attention_flow_mode", {
      enabled,
      appScope: appScope ?? null,
    }),
  watchCurrentOrcaThread: () =>
    invoke<AttentionQueueSnapshot>("watch_current_orca_thread"),
  focusAttentionItem: (id: string) =>
    invoke<boolean>("focus_attention_item", { id }),
  focusNextAttentionItem: () =>
    invoke<AttentionItem | null>("focus_next_attention_item"),
  snoozeAttentionItem: (id: string, durationSecs?: number) =>
    invoke<boolean>("snooze_attention_item", {
      id,
      durationSecs: durationSecs ?? null,
    }),
  dismissAttentionItem: (id: string) =>
    invoke<boolean>("dismiss_attention_item", { id }),
  returnFocusToPreviousApp: () =>
    invoke<boolean>("return_focus_to_previous_app"),
  onUpdateProgress: (
    cb: (evt: UpdateProgressEvent) => void
  ): Promise<UnlistenFn> =>
    listen<UpdateProgressEvent>("app-update-progress", (e) => cb(e.payload)),
  onUpdateAvailable: (
    cb: (res: UpdateCheckResult) => void
  ): Promise<UnlistenFn> =>
    listen<UpdateCheckResult>("app-update-available", (e) => cb(e.payload)),
  onOpenUpdatesSettings: (cb: () => void): Promise<UnlistenFn> =>
    listen<void>("open-updates-settings", () => cb()),
  copyToClipboard: async (text: string) => {
    try {
      await invoke<void>("copy_to_clipboard", { text });
      return;
    } catch {
      // Fall back to plugin/Web Clipboard API (e.g. browser preview or mocked environments).
    }
    try {
      await writeText(text);
    } catch {
      await navigator.clipboard.writeText(text);
    }
  },
  initWindowPositionPersistence: (
    isCompactGetter: () => boolean
  ): (() => void) => {
    let disposed = false;
    let unlistenMoved: UnlistenFn | null = null;
    let moveSaveTimer: number | null = null;

    const persistMovedPosition = (pos: { x: number; y: number }) => {
      if (disposed || isProgrammaticMoveActive()) return;
      if (moveSaveTimer !== null) {
        window.clearTimeout(moveSaveTimer);
      }
      moveSaveTimer = window.setTimeout(async () => {
        moveSaveTimer = null;
        if (disposed || isProgrammaticMoveActive()) return;
        try {
          const win = getCurrentWindow();
          const [physSize, scale, curMon, allMons] = await Promise.all([
            win.innerSize(),
            win.scaleFactor().catch(() => 1),
            currentMonitor().catch(() => null),
            availableMonitors().catch(() => [] as Monitor[]),
          ]);
          if (disposed || isProgrammaticMoveActive()) return;
          const slot = isCompactGetter() ? "compact" : "expanded";
          const safeScale =
            typeof scale === "number" && Number.isFinite(scale) && scale > 0
              ? scale
              : 1;
          if (!isWindowSizeValidForSlot(slot, physSize.height / safeScale)) {
            return;
          }
          const monitors = allMons
            .map(toMonitorBounds)
            .filter((m): m is PhysicalMonitorBounds => m !== null);
          const fallback = toMonitorBounds(curMon);
          const saved = buildSavedWindowPosition(
            pos,
            physSize.width,
            monitors,
            fallback
          );
          if (slot === "compact") {
            savedCompactPosition = saved;
          } else {
            savedExpandedPosition = saved;
          }
          saveWindowPosition(slot, saved);
        } catch {
          // Ignore in non-Tauri browser preview
        }
      }, 120);
    };

    try {
      const win = getCurrentWindow();
      void win
        .onMoved(({ payload }) => {
          // Dragging across displays can change DPI scaleFactor and monitor bounds without
          // triggering window.resize; invalidate the 5s layout cache immediately.
          cachedMonitorLayout = null;
          persistMovedPosition({ x: payload.x, y: payload.y });
        })
        .then((fn) => {
          if (disposed) {
            fn();
          } else {
            unlistenMoved = fn;
          }
        })
        .catch(() => {});

      // Rust restores the authoritative saved position from `window-state.json`
      // synchronously during `.setup()`. Sync our in-memory slot with the actual
      // restored bounds instead of issuing a competing `setPosition` from stale
      // `localStorage`, so compact/expanded morphing stays anchored to it.
      if (windowGeomSeq === 0) {
        void (async () => {
          try {
            const [physPos, physSize, curMon, allMons] = await Promise.all([
              win.outerPosition(),
              win.innerSize(),
              currentMonitor().catch(() => null),
              availableMonitors().catch(() => [] as Monitor[]),
            ]);
            if (disposed || windowGeomSeq > 0) return;
            const monitors = allMons
              .map(toMonitorBounds)
              .filter((m): m is PhysicalMonitorBounds => m !== null);
            const fallback = toMonitorBounds(curMon);
            const slot = isCompactGetter() ? "compact" : "expanded";
            const synced = buildSavedWindowPosition(
              { x: physPos.x, y: physPos.y },
              physSize.width,
              monitors,
              fallback
            );
            if (slot === "compact") {
              savedCompactPosition = synced;
            } else {
              savedExpandedPosition = synced;
            }
            saveWindowPosition(slot, synced);
          } catch {
            // Ignore in non-Tauri browser preview
          }
        })();
      }
    } catch {
      // Ignore in non-Tauri browser preview
    }

    return () => {
      disposed = true;
      if (moveSaveTimer !== null) {
        window.clearTimeout(moveSaveTimer);
        moveSaveTimer = null;
      }
      unlistenMoved?.();
    };
  },
  setCompactMode: async (
    compact: boolean,
    compactHeight = 44,
    compactWidth = 248
  ) => {
    const reqId = ++windowGeomSeq;
    settingsExpandPending = false;
    lastKnownCompactMode = compact;
    const preSettingsSize = compact ? savedPreSettingsSize : null;
    if (compact) {
      savedPreSettingsSize = null;
      savedPreSettingsPos = null;
      expandedSettingsPos = null;
    }
    try {
      const win = getCurrentWindow();
      const [physSize, physPos, layout] = await Promise.all([
        win.innerSize(),
        win.outerPosition().catch(() => null),
        getMonitorLayout(win),
      ]);
      if (reqId !== windowGeomSeq) return;
      const { scale, monitors, fallbackMon } = layout;
      const logicalWidth = Math.max(220, Math.round(physSize.width / scale));
      const logicalHeight = Math.round(physSize.height / scale);

      beginProgrammaticMove();
      try {
        const destMon = resolveTargetMonitor({
          compact,
          currentPos: physPos ? { x: physPos.x, y: physPos.y } : null,
          currentSize: { width: physSize.width, height: physSize.height },
          savedCompact: savedCompactPosition,
          savedExpanded: savedExpandedPosition,
          monitors,
          currentMonitor: fallbackMon,
        });
        const destScale =
          destMon?.scaleFactor && destMon.scaleFactor > 0
            ? destMon.scaleFactor
            : scale;
        const crossingMonitorOrDpi = Boolean(
          destMon &&
            fallbackMon &&
            (destMon.x !== fallbackMon.x ||
              destMon.y !== fallbackMon.y ||
              destScale !== scale)
        );
        const setWindowConstraintsSafe = async (
          resizable: boolean,
          minSize?: { width: number; height: number }
        ) => {
          try {
            await invoke<void>("set_main_window_resizable", {
              resizable,
              ...(minSize
                ? { minWidth: minSize.width, minHeight: minSize.height }
                : {}),
            });
          } catch {
            // Ignore in non-Tauri browser preview or mocked unit tests.
          }
        };

        if (compact) {
          if (preSettingsSize) {
            savedExpandedSize = preSettingsSize;
          } else if (logicalHeight > 220) {
            savedExpandedSize = { width: logicalWidth, height: logicalHeight };
          }
          const targetWidth = Math.max(
            COMPACT_WINDOW_MIN_SIZE.width,
            Math.round(compactWidth)
          );
          const targetHeight = Math.max(
            COMPACT_WINDOW_MIN_SIZE.height,
            Math.round(compactHeight)
          );
          const targetPhysSize = {
            width: Math.round(targetWidth * destScale),
            height: Math.round(targetHeight * destScale),
          };
          const targetPos = computeTargetWindowPosition({
            compact: true,
            currentPos: physPos ? { x: physPos.x, y: physPos.y } : null,
            currentSize: { width: physSize.width, height: physSize.height },
            targetSize: targetPhysSize,
            savedCompact: savedCompactPosition,
            savedExpanded: savedExpandedPosition,
            monitors,
            currentMonitor: fallbackMon,
          });
          const needsMove = Boolean(
            targetPos &&
              (!physPos ||
                targetPos.x !== physPos.x ||
                targetPos.y !== physPos.y)
          );
          const growing =
            targetPhysSize.width > physSize.width ||
            targetPhysSize.height > physSize.height;

          // Relax min-size to compact bounds before shrinking, and lock
          // borderless resize handles while collapsed so dragging near the
          // edge of the 44px mini bar can never accidentally stretch it.
          await setWindowConstraintsSafe(false, COMPACT_WINDOW_MIN_SIZE);
          if (reqId !== windowGeomSeq) return;

          if (needsMove && targetPos && (growing || crossingMonitorOrDpi)) {
            await win.setPosition(
              new PhysicalPosition(targetPos.x, targetPos.y)
            );
            if (crossingMonitorOrDpi) {
              cachedMonitorLayout = null;
            }
            if (reqId !== windowGeomSeq) return;
            await win.setSize(new LogicalSize(targetWidth, targetHeight));
          } else {
            await win.setSize(new LogicalSize(targetWidth, targetHeight));
            if (reqId !== windowGeomSeq) return;
            if (needsMove && targetPos) {
              await win.setPosition(
                new PhysicalPosition(targetPos.x, targetPos.y)
              );
              if (crossingMonitorOrDpi) {
                cachedMonitorLayout = null;
              }
            }
          }
        } else {
          const targetWidth = Math.max(
            EXPANDED_WINDOW_MIN_SIZE.width,
            savedExpandedSize?.width ??
              Math.max(logicalWidth, defaultExpandedSize.width)
          );
          const targetHeight = Math.max(
            EXPANDED_WINDOW_MIN_SIZE.height,
            savedExpandedSize?.height ?? defaultExpandedSize.height
          );
          const targetPhysSize = {
            width: Math.round(targetWidth * destScale),
            height: Math.round(targetHeight * destScale),
          };
          const targetPos = computeTargetWindowPosition({
            compact: false,
            currentPos: physPos ? { x: physPos.x, y: physPos.y } : null,
            currentSize: { width: physSize.width, height: physSize.height },
            targetSize: targetPhysSize,
            savedCompact: savedCompactPosition,
            savedExpanded: savedExpandedPosition,
            monitors,
            currentMonitor: fallbackMon,
          });
          await setWindowConstraintsSafe(true);
          if (reqId !== windowGeomSeq) return;
          if (
            targetPos &&
            (!physPos ||
              targetPos.x !== physPos.x ||
              targetPos.y !== physPos.y)
          ) {
            await win.setPosition(
              new PhysicalPosition(targetPos.x, targetPos.y)
            );
            if (crossingMonitorOrDpi) {
              cachedMonitorLayout = null;
            }
            if (reqId !== windowGeomSeq) return;
          }
          await win.setSize(new LogicalSize(targetWidth, targetHeight));
          if (reqId !== windowGeomSeq) return;
          await setWindowConstraintsSafe(true, EXPANDED_WINDOW_MIN_SIZE);
        }
      } finally {
        endProgrammaticMove();
      }
    } catch {
      // Ignore in non-Tauri browser preview
    }
    void lastKnownCompactMode;
  },
  setSettingsWindowExpanded: async (expanded: boolean) => {
    if (!expanded) {
      if (
        lastKnownCompactMode ||
        (!savedPreSettingsSize && !settingsExpandPending)
      ) {
        savedPreSettingsSize = null;
        savedPreSettingsPos = null;
        expandedSettingsPos = null;
        settingsExpandPending = false;
        return;
      }
      if (!savedPreSettingsSize) {
        // Cancel an in-flight expand before it finishes awaiting window metrics.
        ++windowGeomSeq;
        savedPreSettingsPos = null;
        expandedSettingsPos = null;
        settingsExpandPending = false;
        return;
      }
    }
    const reqId = ++windowGeomSeq;
    settingsExpandPending = expanded;
    try {
      const win = getCurrentWindow();
      const [physSize, physPos, layout] = await Promise.all([
        win.innerSize(),
        win.outerPosition().catch(() => null),
        getMonitorLayout(win),
      ]);
      if (reqId !== windowGeomSeq) return;
      if (!expanded && lastKnownCompactMode) {
        savedPreSettingsSize = null;
        savedPreSettingsPos = null;
        expandedSettingsPos = null;
        return;
      }
      const { scale, monitors, fallbackMon } = layout;
      const logicalWidth = Math.max(
        EXPANDED_WINDOW_MIN_SIZE.width,
        Math.round(physSize.width / scale)
      );
      const logicalHeight = Math.max(
        EXPANDED_WINDOW_MIN_SIZE.height,
        Math.round(physSize.height / scale)
      );
      beginProgrammaticMove();
      try {
        if (expanded) {
          if (!savedPreSettingsSize) {
            savedPreSettingsSize = { width: logicalWidth, height: logicalHeight };
            savedPreSettingsPos = physPos ? { x: physPos.x, y: physPos.y } : null;
          }
          const geom = computeResizedWindowGeometry({
            currentPos: physPos ? { x: physPos.x, y: physPos.y } : null,
            currentSize: { width: physSize.width, height: physSize.height },
            desiredLogicalSize: {
              width: Math.max(logicalWidth, 740),
              height: Math.max(logicalHeight, 640),
            },
            scale,
            monitors,
            currentMonitor: fallbackMon,
          });
          expandedSettingsPos = geom.targetPos
            ? { ...geom.targetPos }
            : physPos
              ? { x: physPos.x, y: physPos.y }
              : null;
          if (geom.targetPos) {
            await win.setPosition(
              new PhysicalPosition(geom.targetPos.x, geom.targetPos.y)
            );
            if (reqId !== windowGeomSeq) return;
          }
          await win.setSize(
            new LogicalSize(geom.logicalSize.width, geom.logicalSize.height)
          );
        } else if (savedPreSettingsSize) {
          const restore = savedPreSettingsSize;
          const prevPos = savedPreSettingsPos;
          const expectedExpandedPos = expandedSettingsPos;
          savedPreSettingsSize = null;
          savedPreSettingsPos = null;
          expandedSettingsPos = null;

          const geom = computeResizedWindowGeometry({
            currentPos: physPos ? { x: physPos.x, y: physPos.y } : null,
            currentSize: { width: physSize.width, height: physSize.height },
            desiredLogicalSize: restore,
            scale,
            monitors,
            currentMonitor: fallbackMon,
          });
          // If the user didn't drag the expanded Settings window elsewhere,
          // restore the exact pre-Settings anchor position (clamped to monitor).
          const userDraggedWhileExpanded = Boolean(
            physPos &&
              expectedExpandedPos &&
              (Math.abs(physPos.x - expectedExpandedPos.x) > 8 ||
                Math.abs(physPos.y - expectedExpandedPos.y) > 8)
          );
          let restorePos = geom.targetPos;
          if (prevPos && !userDraggedWhileExpanded) {
            const restorePhysW = Math.round(geom.logicalSize.width * scale);
            const restorePhysH = Math.round(geom.logicalSize.height * scale);
            const mon = pickMonitorForPoint(
              prevPos.x + restorePhysW / 2,
              prevPos.y + 20,
              monitors,
              fallbackMon
            );
            const clamped = clampWindowToMonitor(
              prevPos.x,
              prevPos.y,
              restorePhysW,
              restorePhysH,
              mon
            );
            restorePos =
              !physPos || clamped.x !== physPos.x || clamped.y !== physPos.y
                ? clamped
                : null;
          }

          await win.setSize(
            new LogicalSize(geom.logicalSize.width, geom.logicalSize.height)
          );
          if (reqId !== windowGeomSeq) return;
          if (restorePos) {
            await win.setPosition(
              new PhysicalPosition(restorePos.x, restorePos.y)
            );
          }
        }
      } finally {
        endProgrammaticMove();
      }
    } catch {
      // Ignore in non-Tauri browser preview
    } finally {
      if (reqId === windowGeomSeq) {
        settingsExpandPending = false;
      }
    }
  },
  applyHudWindowSizePreset: async (
    preset: HudWindowSizePreset,
    opts?: { applyImmediately?: boolean }
  ) => {
    const dims = getHudWindowSizeDimensions(preset);
    defaultExpandedSize = { ...dims };
    savedExpandedSize = { ...dims };
    if (savedPreSettingsSize) {
      savedPreSettingsSize = { ...dims };
    }
    if (
      opts?.applyImmediately === false ||
      lastKnownCompactMode ||
      savedPreSettingsSize
    ) {
      return;
    }
    const reqId = ++windowGeomSeq;
    settingsExpandPending = false;
    try {
      const win = getCurrentWindow();
      const [physPos, layout] = await Promise.all([
        win.outerPosition().catch(() => null),
        getMonitorLayout(win),
      ]);
      if (reqId !== windowGeomSeq || lastKnownCompactMode) return;
      const { scale, monitors, fallbackMon } = layout;
      const targetPhysSize = {
        width: Math.round(dims.width * scale),
        height: Math.round(dims.height * scale),
      };
      beginProgrammaticMove();
      try {
        if (physPos) {
          const mon = pickMonitorForPoint(
            physPos.x + targetPhysSize.width / 2,
            physPos.y + 20,
            monitors,
            fallbackMon
          );
          const clamped = clampWindowToMonitor(
            physPos.x,
            physPos.y,
            targetPhysSize.width,
            targetPhysSize.height,
            mon
          );
          if (clamped.x !== physPos.x || clamped.y !== physPos.y) {
            await win.setPosition(new PhysicalPosition(clamped.x, clamped.y));
            if (reqId !== windowGeomSeq || lastKnownCompactMode) return;
          }
        }
        await win.setSize(new LogicalSize(dims.width, dims.height));
      } finally {
        endProgrammaticMove();
      }
    } catch {
      // Ignore in non-Tauri browser preview
    }
  },
  getAnchorPillState: () => invoke<AnchorPillPayload | null>("get_anchor_pill_state"),
  probeAnchorLocalModel: () =>
    invoke<AnchorLocalModelStatus>("probe_anchor_local_model"),
  listEmbeddedLlmModels: () =>
    invoke<EmbeddedLlmModelInfo[]>("list_embedded_llm_models"),
  listProviderModels: (
    provider: ProviderKind,
    baseUrl?: string | null,
    forceRefresh = false
  ) =>
    invoke<string[]>("list_provider_models", {
      provider,
      baseUrl: baseUrl ?? null,
      forceRefresh,
    }),
  downloadEmbeddedLlmModel: (modelId: string) =>
    invoke<EmbeddedLlmModelInfo>("download_embedded_llm_model", { modelId }),
  deleteEmbeddedLlmModel: (modelId: string) =>
    invoke<EmbeddedLlmModelInfo[]>("delete_embedded_llm_model", { modelId }),
  anchorPillSetExpanded: (expanded: boolean, focusInput = false) =>
    invoke<AnchorPillPayload | null>("anchor_pill_set_expanded", {
      expanded,
      focusInput,
    }),
  anchorPillSetInputFocused: (focused: boolean) =>
    invoke<void>("anchor_pill_set_input_focused", { focused }),
  anchorPillToggleDictation: () =>
    invoke<boolean>("anchor_pill_toggle_dictation"),
  anchorPillCancelDictation: () =>
    invoke<void>("anchor_pill_cancel_dictation"),
  anchorPillAsk: (args: {
    question: string;
    lens?: "explain" | "inContext" | "custom" | "ambient";
  }) =>
    invoke<AnchorPillPayload | null>("anchor_pill_ask", {
      question: args.question,
      lens: args.lens ?? "custom",
    }),
  anchorPillDismiss: () => invoke<void>("anchor_pill_dismiss"),
  anchorPillReopenCard: (cardId: string) =>
    invoke<AnchorPillPayload | null>("anchor_pill_reopen_card", { cardId }),
  anchorPillSendToHud: (question: string) =>
    invoke<void>("anchor_pill_send_to_hud", { question }),
  executeFastActionClick: (args: {
    cardId: string;
    targetPid?: number | null;
    x: number;
    y: number;
    button?: "left" | "right" | null;
    clickCount?: number | null;
    label?: string | null;
  }) =>
    invoke<boolean>("execute_fast_action_click", {
      cardId: args.cardId,
      targetPid: args.targetPid ?? null,
      x: args.x,
      y: args.y,
      button: args.button ?? "left",
      clickCount: args.clickCount ?? 1,
      label: args.label ?? null,
    }),
  getWorkBrief: () => invoke<CachedWorkBrief | null>("get_work_brief"),
  refreshWorkBrief: () => invoke<CachedWorkBrief | null>("refresh_work_brief"),
  listThreadCatchupCards: (limit?: number) =>
    invoke<ThreadCatchupCard[]>("list_thread_catchup_cards", {
      limit: limit ?? 20,
    }),
  revertThreadAutoRename: (threadKey: string) =>
    invoke<ThreadCatchupCard | null>("revert_thread_auto_rename", {
      threadKey,
    }),
  askSettingsAssistant: (request: {
    prompt: string;
    catalogJson: string;
    history?: Array<{
      prompt: string;
      answer: string;
      appliedSummary?: string | null;
      relatedSettingIds?: string[];
    }>;
  }) =>
    invoke<{
      llmUsed: boolean;
      modelLabel?: string | null;
      supportStatus: "supported" | "partiallySupported" | "notSupported" | "info";
      answer: string;
      proposedChanges: Array<{
        capabilityId: string;
        op: "set" | "add" | "remove";
        value: boolean | string | number;
        reason?: string;
      }>;
      relatedSettingIds: string[];
      followUpHint?: string | null;
    }>("ask_settings_assistant", { request }),
  onAnchorPillState: (
    cb: (payload: AnchorPillPayload) => void
  ): Promise<UnlistenFn> => listenCurrentWindow("anchor-pill-state", cb),
  onAnchorPillDelta: (
    cb: (evt: { id: string; delta: string }) => void
  ): Promise<UnlistenFn> => listenCurrentWindow("anchor-pill-delta", cb),
  onAnchorPillVoice: (
    cb: (evt: AnchorPillVoiceEvent) => void
  ): Promise<UnlistenFn> => listenCurrentWindow("anchor-pill-voice", cb),
  onPromptBarVoice: (
    cb: (evt: PromptBarVoiceEvent) => void
  ): Promise<UnlistenFn> => listenCurrentWindow("prompt-bar-voice", cb),
  onOwnerVoiceLevel: (cb: (level: number) => void): Promise<UnlistenFn> =>
    listen<number>("owner-voice-level", (e) => cb(e.payload)),
  onHudEvent: async (cb: HudEventCallback): Promise<UnlistenFn> => {
    hudSubscribers.add(cb);
    try {
      await ensureSharedHudListener();
    } catch (err) {
      hudSubscribers.delete(cb);
      throw err;
    }
    return () => {
      hudSubscribers.delete(cb);
      if (hudSubscribers.size === 0 && sharedUnlisten) {
        const fn = sharedUnlisten;
        sharedUnlisten = null;
        fn();
      }
    };
  },
};
