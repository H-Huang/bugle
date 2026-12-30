import type {
  AnchorPillSettings,
  DashcamSettings,
  GhostCursorSettings,
  ProviderKind,
  TraceSharingConfig,
  UpdaterSettings,
  WorkContextSettings,
} from "../types";

export const DEFAULT_DASHCAM_SETTINGS: DashcamSettings = {
  enabled: true,
  paused: false,
  autoSystemAudio: false,
  recordingConsentAcknowledged: false,
  recordingConsentAcknowledgedAt: null,
  retentionHours: 8,
  textRetentionDays: 14,
  maxDiskMb: 2048,
  ignoredAudioApps: ["Spotify", "Music", "Apple Music", "Tidal", "Sonos"],
  clipsDir: null,
};

export const DEFAULT_WORK_CONTEXT_SETTINGS: WorkContextSettings = {
  workBriefEnabled: true,
  threadReentryCardEnabled: true,
  reentryAwayMins: 3,
  autoRenameAgentThreads: true,
  projectAliases: [],
};

export const DEFAULT_ANCHOR_LOCAL_MODEL = {
  provider: "embedded" as ProviderKind,
  model: "qwen3.5-4b-q4",
  baseUrl: null as string | null,
  temperature: 0.2,
  maxTokens: 480,
};

export const DEFAULT_ANCHOR_PILL_SETTINGS: AnchorPillSettings = {
  enabled: true,
  highlightToAsk: true,
  rightClickToAsk: false,
  ambientPill: true,
  dwellMs: 1800,
  preAnswer: true,
  localModel: DEFAULT_ANCHOR_LOCAL_MODEL,
};

export const DEFAULT_UPDATER_SETTINGS: UpdaterSettings = {
  channel: "stable",
  autoCheck: true,
  checkIntervalHours: 6,
  customEndpoint: null,
};

export const DEFAULT_GHOST_CURSOR_SETTINGS: GhostCursorSettings = {
  enabled: false,
  pacing: "balanced",
  previewOnly: false,
  allowlistOnly: true,
  allowedApps: ["Orca", "Visual Studio Code", "Terminal"],
};

export const DEFAULT_TRACE_SHARING: TraceSharingConfig = {
  optInEnabled: false,
  cloudSync: false,
  productAnalytics: false,
  modelTraining: false,
  policyVersion: null,
  consentedAt: null,
  consentedAtMs: null,
  includeDictationText: true,
  scrubPiiAndPaths: true,
  lastExportedAtMs: null,
};
