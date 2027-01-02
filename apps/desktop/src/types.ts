export type ProviderKind =
  | "openAi"
  | "anthropic"
  | "gemini"
  | "ollama"
  | "openAiCompatible"
  | "embedded";

export type SttProviderKind =
  | "localWhisper"
  | "appleSpeech"
  | "localWhisperCli"
  | "openAiCompatible"
  | "deepgram";

export interface WhisperModelInfo {
  id: string;
  label: string;
  filename: string;
  sizeMb: number;
  multilingual: boolean;
  recommended: boolean;
  downloaded: boolean;
  path: string;
}

export interface EmbeddedLlmModelInfo {
  id: string;
  label: string;
  filename: string;
  sizeMb: number;
  recommended: boolean;
  downloaded: boolean;
  path: string;
}

export type AgentTargetKind =
  | "directVlm"
  | "focusedAppPaste"
  | "focusedAppAiDraft"
  | "orcaTerminal"
  | "tmuxPane"
  | "activeTerminal"
  | "managedAntigravity";

export type HudCardStatus = "streaming" | "done" | "error" | "info";
export type HudActionStyle = "primary" | "secondary" | "danger";
export type HudActionKind =
  | "copy"
  | "sendToAgent"
  | "runWebhook"
  | "replyByVoice"
  | "dismiss"
  | "custom";

export type VoiceState = "idle" | "listening" | "transcribing" | "error";

export interface PermissionStatus {
  screenRecording: boolean;
  accessibility: boolean;
  microphone: boolean;
  platform: string;
  details?: string | null;
}

export interface ActiveWindowInfo {
  appName: string;
  bundleId?: string | null;
  windowTitle: string;
  url?: string | null;
  pid?: number | null;
  x: number;
  y: number;
  width: number;
  height: number;
  contextLabel?: string | null;
  contextKey?: string | null;
  focusedElementEditable?: boolean | null;
  focusedElementRole?: string | null;
  focusedElementLabel?: string | null;
  activeChildProcess?: string | null;
}

export interface TranscriptSegment {
  id: string;
  timestamp: string;
  speaker: "user" | "system";
  source: "pushToTalk" | "vad" | "systemAudio";
  text: string;
  speakerId?: string | null;
  speakerLabel?: string | null;
  speakerColor?: number | null;
}

export interface ContextSnapshot {
  id: string;
  timestamp: string;
  window: ActiveWindowInfo;
  axText?: string | null;
  ocrText?: string | null;
  combinedText: string;
  imageHash?: number | null;
  screenshotPath?: string | null;
  screenshotThumbBase64?: string | null;
  screenshotMime?: string | null;
  screenshotWidth?: number | null;
  screenshotHeight?: number | null;
  recentTranscripts: TranscriptSegment[];
  redacted: boolean;
  redactionReason?: string | null;
  watcherSummary?: string | null;
}

export interface ModelConfig {
  provider: ProviderKind;
  model: string;
  baseUrl?: string | null;
  temperature: number;
  maxTokens: number;
}

export interface AudioInputDeviceInfo {
  name: string;
  isDefault: boolean;
}

export type VoiceDataCollectionMode = "off" | "localOnly";

export interface VoiceDataCollectionConfig {
  mode: VoiceDataCollectionMode;
  maxStorageMb: number;
  speakerId: string;
}

export interface VoiceDatasetStats {
  clipCount: number;
  goldCount: number;
  totalDurationSecs: number;
  totalBytes: number;
  datasetDir: string;
  learnedVocabCount: number;
  correctionExampleCount: number;
}

export interface OwnerVoiceEnrollmentClip {
  id: string;
  promptText: string;
  durationSecs: number;
  createdAt: string;
}

export interface OwnerVoiceprintStatus {
  enrolled: boolean;
  sampleCount: number;
  backendId: string;
  activeBackendId: string;
  needsReEnroll: boolean;
  neuralAneReady: boolean;
  threshold: number;
  enabled: boolean;
  strictManual: boolean;
  enrollmentClipsSaved: number;
  datasetDir: string;
  enrollmentClips?: OwnerVoiceEnrollmentClip[];
}

export interface OwnerVoiceSampleResult {
  status: OwnerVoiceprintStatus;
  similarityToExisting?: number | null;
  durationSecs: number;
  clipId?: string | null;
  playbackWavBase64?: string | null;
}

export interface OwnerVoiceTestResult {
  matched: boolean;
  similarity: number;
  threshold: number;
  durationSecs: number;
  backendId: string;
  playbackWavBase64?: string | null;
}

export interface RecordWordCorrectionResult {
  clipId?: string | null;
  audioSeconds: number;
  corrected: boolean;
  learnedTerms: string[];
  correctedSegmentText?: string | null;
  speakerId: string;
  datasetStats: VoiceDatasetStats;
}

export type PersonalLoraTier =
  | "vocab_only"
  | "small_conservative"
  | "small_standard"
  | "full_personal";

export interface PersonalEvalBucket {
  count: number;
  baseWer?: number | null;
  personalWer?: number | null;
  deltaWer?: number | null;
}

export interface PersonalEvalReport {
  evaluatedAt: string;
  modelId: string;
  hasPersonalModel: boolean;
  elapsedSecs: number;
  gold: PersonalEvalBucket;
  clean: PersonalEvalBucket;
  canary: PersonalEvalBucket;
}

export interface PersonalLoraStatus {
  toolAvailable: boolean;
  toolSource?: string | null;
  running: boolean;
  scheduleInstalled: boolean;
  workDir: string;
  tier: PersonalLoraTier;
  trainable: boolean;
  tierReason: string;
  clipCount: number;
  goldCount: number;
  totalDurationSecs: number;
  lastTrainedAt?: string | null;
  lastStatus?: string | null;
  lastMessage?: string | null;
  promotedModelPath?: string | null;
  promotedBaseModel?: string | null;
  promotedAt?: string | null;
  personalBaseWer?: number | null;
  personalLoraWer?: number | null;
  usingPersonalModel: boolean;
  backendKind?: "parakeet" | "whisper" | string;
  activeJob?: "train" | "eval" | string | null;
  progressPercent?: number | null;
  progressPhase?: string | null;
  progressMessage?: string | null;
  evalReport?: PersonalEvalReport | null;
}

export type DictationAutoSubmitMode = "timed" | "switchOnly";

export type AlwaysOnVoiceScope = "allEditableInputs" | "aiAndCodingAppsOnly";

export interface AlwaysOnVoiceStatus {
  enabled: boolean;
  muted: boolean;
  armed: boolean;
  active: boolean;
  reason: string;
}

export interface SttConfig {
  provider: SttProviderKind;
  model: string;
  streamingModel?: string | null;
  baseUrl?: string | null;
  whisperBinPath?: string | null;
  whisperModelPath?: string | null;
  language: string;
  inputDevice?: string | null;
  enableVad: boolean;
  vadThreshold: number;
  customVocabulary?: string[];
  removeFillerWords?: boolean;
  useScreenContextPrompt?: boolean;
  autoLearnVocabulary?: boolean;
  finalPassBeamSize?: number;
  smartPolish?: boolean;
  callMicDefaultOn?: boolean;
  wakeWordEnabled?: boolean;
  wakeWord?: string;
  askSendKeywordEnabled?: boolean;
  askSendKeyword?: string;
  askAutoSendEnabled?: boolean;
  dictationAutoSubmitEnabled?: boolean;
  dictationAutoSubmitMode?: DictationAutoSubmitMode;
  autoSubmitAccelerateOnSwitch?: boolean;
  dictationAutoSubmitApps?: string[];
  alwaysOnVoiceType?: boolean;
  alwaysOnVoiceScope?: AlwaysOnVoiceScope;
  alwaysOnIdleStandbySecs?: number;
  ownerVoiceLockEnabled?: boolean;
  ownerVoiceLockStrictManual?: boolean;
  ownerVoiceLockThreshold?: number;
  dataCollection?: VoiceDataCollectionConfig;
}

export interface AgentTargetConfig {
  kind: AgentTargetKind;
  orcaTerminalHandle?: string | null;
  orcaTerminalLabel?: string | null;
  tmuxTarget?: string | null;
  terminalAppName?: string | null;
  antigravityProjectId?: string | null;
  includeScreenshotPath: boolean;
  autoSubmit: boolean;
}

export interface DiscoveredSession {
  id: string;
  kind: AgentTargetKind;
  label: string;
  worktreePath?: string | null;
  branch?: string | null;
  agentIdentity?: string | null;
  connected: boolean;
}

export interface PromptPreset {
  id: string;
  name: string;
  systemPrompt: string;
  defaultUserPrompt: string;
}

export interface TriggerRule {
  id: string;
  name: string;
  enabled: boolean;
  appPattern?: string | null;
  titlePattern?: string | null;
  urlPattern?: string | null;
  textRegex?: string | null;
  useWatcherLlm: boolean;
  watcherPrompt?: string | null;
  actionPrompt: string;
  presetId?: string | null;
  targetOverride?: AgentTargetKind | null;
  webhookUrl?: string | null;
  cooldownSecs: number;
}

export interface PrivacyConfig {
  blockedApps: string[];
  blockedUrlPatterns: string[];
  pauseOnIncognito: boolean;
}

export interface DevRecorderConfig {
  enabled: boolean;
  clipRetentionMins: number;
  maxClipStorageMb: number;
  voiceFlagPhrases?: string;
  flagAudioChimes?: boolean;
}

export interface DashcamSettings {
  enabled: boolean;
  paused: boolean;
  autoSystemAudio: boolean;
  recordingConsentAcknowledged?: boolean;
  recordingConsentAcknowledgedAt?: string | null;
  retentionHours: number;
  textRetentionDays?: number;
  maxDiskMb: number;
  ignoredAudioApps: string[];
  clipsDir?: string | null;
}

export interface DashcamStatus {
  enabled: boolean;
  paused: boolean;
  autoSystemAudio: boolean;
  systemAudioActive: boolean;
  activeSessionId?: string | null;
  activeSessionTitle?: string | null;
  activeSessionStartedAt?: string | null;
  snapshotCount: number;
  transcriptCount: number;
  oldestTs?: string | null;
  newestTs?: string | null;
  diskBytes: number;
  retentionHours: number;
  textRetentionDays?: number;
  maxDiskMb: number;
  hotMomentCount?: number;
  hotMomentBytes?: number;
}

export interface SavedDashcamClip {
  id: string;
  title: string;
  kind: string;
  startedAt: string;
  endedAt: string;
  folderPath: string;
  markdownPath: string;
  snapshotCount: number;
  transcriptCount: number;
  frameCount: number;
}

export type TranscriptSessionSourceKind =
  | "meeting"
  | "video"
  | "media"
  | "recording";

export type TranscriptSessionCutoffReason =
  | "active"
  | "mediaSwitch"
  | "meetingEnded"
  | "silenceGap"
  | "stopped"
  | "manual";

export type TranscriptSessionChangeKind =
  | "started"
  | "resumed"
  | "sealed"
  | "updated"
  | "renamed"
  | "merged"
  | "deleted";

export interface TranscriptSessionFlag {
  speakerLabel: string;
  text: string;
  isPhrase?: boolean;
  timestampMs?: number | null;
}

export interface TranscriptSessionPageContext {
  appName: string;
  windowTitle: string;
  url?: string | null;
  capturedAt?: string | null;
  text: string;
}

export interface TranscriptSessionSummary {
  id: string;
  title: string;
  sourceKind: TranscriptSessionSourceKind;
  sourceKey?: string | null;
  sourceUrl?: string | null;
  contextLabel?: string | null;
  startedAtMs: number;
  endedAtMs: number;
  durationSecs: number;
  segmentCount: number;
  wordCount: number;
  speakers: string[];
  previewText: string;
  cutoffReason: TranscriptSessionCutoffReason;
  isActive: boolean;
  resumedCount: number;
  markdownFileName?: string | null;
  markdownPath?: string | null;
}

export interface TranscriptSessionDetail {
  summary: TranscriptSessionSummary;
  segments: TranscriptSegment[];
  resumeMarkersMs: number[];
  flaggedExcerpts: TranscriptSessionFlag[];
  pageContexts: TranscriptSessionPageContext[];
}

export type HudScenario = "general" | "coding" | "meeting";

export type VoiceHotkeyAction =
  | "dictateApp"
  | "dictateHud"
  | "toggleMeetingMic";

export interface ToolOverrides {
  dictate?: boolean | null;
  transcriptDrawer?: boolean | null;
  meetingMic?: boolean | null;
}

export interface ToolRouteState {
  scenario: HudScenario;
  dictateReady: boolean;
  transcriptRecommended: boolean;
  meetingMicRecommended: boolean;
  briefReady: boolean;
  voiceHotkeyAction: VoiceHotkeyAction;
  dictationStyle?: DictationStylePreset;
  reason: string;
}

export interface DevRecorderStats {
  enabled: boolean;
  envOverride: boolean;
  ringActive: boolean;
  ringSeconds: number;
  privacyPaused: boolean;
  clipCount: number;
  flagCount: number;
  totalClipBytes: number;
  recorderDir: string;
  todayTimelinePath: string;
}

export interface DevFlagSummary {
  id: string;
  flagDir: string;
  manifestPath: string;
  rawWavPath?: string | null;
  processedWavPath?: string | null;
  voiceNoteWavPath?: string | null;
  note?: string | null;
  audioSeconds: number;
  timelinePath: string;
}

export interface DevFlagCaptureState {
  active: boolean;
  phase: "idle" | "listening" | "transcribing";
  trigger?: string | null;
  elapsedMs: number;
  speechDetected: boolean;
  frozenAudioSeconds: number;
  excerpt?: string | null;
}

export interface HotkeyConfig {
  toggleHud: string;
  captureAndAsk: string;
  pushToTalk: string;
  sendAsk?: string;
  cancelAutoSend?: string;
  pasteScreenshot: string;
  modeInput: string;
  modeAsk: string;
  modeCall: string;
  toggleShortcutHints: string;
  toggleClickThrough: string;
  toggleWatching: string;
  flagIssue?: string;
  toggleStealth?: string;
  toggleVoiceMute?: string;
  nextAttentionItem?: string;
  toggleAutoNext?: string;
  toggleQueue?: string;
  focusHud?: string;
}

export interface StealthVerification {
  enabled: boolean;
  verified: boolean;
  windowServerHidden: boolean;
  screenCaptureKitChecked: boolean;
  screenCaptureKitHidden: boolean;
  dockAndMenuHidden: boolean;
  trayHidden: boolean;
  unprotectedWindowCount: number;
  summary: string;
}

export interface HudCardAction {
  id: string;
  label: string;
  style: HudActionStyle;
  kind: HudActionKind;
  payload?: string | null;
}

export interface FastActionCardMetadata {
  kind: "click" | "scroll";
  query?: string | null;
  label: string;
  role?: string | null;
  tier: "ax" | "ocr" | "vlm";
  confidence: number;
  x: number;
  y: number;
  targetPid?: number | null;
  appName?: string | null;
  button?: "left" | "right" | null;
  clickCount?: number | null;
  executed: boolean;
  dryRun?: boolean | null;
  elapsedMs: number;
  axCount?: number | null;
  ocrCount?: number | null;
}

export interface HudCardContextMetadata {
  appName?: string | null;
  windowTitle?: string | null;
  contextLabel?: string | null;
  contextKey?: string | null;
  triggerAction?: string | null;
  clickedElement?: string | null;
  previousContext?: string | null;
  bundleId?: string | null;
  url?: string | null;
  pid?: number | null;
  targetMode?: string | null;
  talkingTo?: string | null;
  clipId?: string | null;
  rawTranscript?: string | null;
  corrected?: boolean | null;
  dictationAnomalies?: string[] | null;
  dictationDroppedWords?: string[] | null;
  dictationFlaggedPath?: string | null;
  dictationFlaggedNote?: string | null;
  dictationFlaggedTags?: string[] | null;
  dictationFeedbackSentiment?: "up" | "down" | null;
  dictationFlaggedAudioSecs?: number | null;
  autoSendTotalMs?: number | null;
  autoSendStartedAtMs?: number | null;
  autoSendScore?: number | null;
  autoSendMode?: string | null;
  autoSendKind?: string | null;
  autoSendTarget?: string | null;
  autoSendCanAccelerate?: boolean | null;
  autoSendArmedOnly?: boolean | null;
  autoSendStatus?: string | null;
  fastAction?: FastActionCardMetadata | null;
  hudHelpSettingId?: string | null;
  hudHelpTab?: string | null;
  hudHelpPrompt?: string | null;
  hudHelpMatchIds?: string[] | null;
}

export interface DictationReproSummary {
  jsonPath: string;
  wavPath?: string | null;
  audioSeconds: number;
  passCount: number;
  reprosDir: string;
  edited?: boolean;
  feedbackTags?: string[];
}

export interface HudCard {
  id: string;
  title: string;
  subtitle?: string | null;
  markdown: string;
  source: string;
  status: HudCardStatus;
  createdAt: string;
  updatedAt: string;
  actions: HudCardAction[];
  metadata?: HudCardContextMetadata | null;
}

export type InputContextMode = "codingApps" | "always" | "off";

export type VoiceRoutingMode = "codingApps" | "allApps" | "selectedAppsOnly";

export type DictationStylePreset =
  | "auto"
  | "off"
  | "casual"
  | "structured"
  | "codeLiteral";

export interface DictationStylePreviewRequest {
  appName: string;
  text: string;
  defaultStyle?: DictationStylePreset;
  appStyles?: Record<string, DictationStylePreset>;
}

export interface DictationStylePreviewVariants {
  off: string;
  casual: string;
  structured: string;
  codeLiteral: string;
}

export interface DictationStylePreviewResponse {
  appName: string;
  resolvedStyle: DictationStylePreset;
  resolutionSource: "appOverride" | "defaultStyle" | "autoDetected";
  baselineOutput: string;
  streamingOutput: string;
  finalOutput: string;
  styleChanged: boolean;
  allStyles: DictationStylePreviewVariants;
}

export interface PlaygroundVoiceCaptureResult {
  rawText: string;
  durationSecs: number;
  decodeMs: number;
}

export interface PlaygroundVoicePollResult {
  recording: boolean;
  totalSamples: number;
  durationSecs: number;
  level: number;
  rawText: string | null;
  decodeMs: number | null;
  liveStreaming: boolean;
}

export type DevPreviewScenario =
  | "dictation_smart_turn"
  | "dictation_styles_compare"
  | "attention_queue"
  | "anchor_pill"
  | "call_transcript"
  | "ask_hud_card";

export interface VoiceAppRoutingConfig {
  mode: VoiceRoutingMode;
  typeApps: string[];
  askApps: string[];
  defaultStyle?: DictationStylePreset;
  appStyles?: Record<string, DictationStylePreset>;
}

export interface AnchorPillSettings {
  enabled: boolean;
  highlightToAsk: boolean;
  rightClickToAsk?: boolean;
  ambientPill: boolean;
  dwellMs: number;
  preAnswer: boolean;
  localModel?: ModelConfig;
}

export interface AnchorLocalModelStatus {
  reachable: boolean;
  endpoint: string;
  configuredModel: string;
  resolvedModel?: string | null;
  availableModels: string[];
  error?: string | null;
}

export type AnchorPillMode = "hidden" | "ambient" | "highlight";

export interface AnchorPillPayload {
  id: string;
  mode: AnchorPillMode;
  contextKey: string;
  appName: string;
  contextBadge: string;
  windowTitle: string;
  selectedText?: string | null;
  primaryQuestion: string;
  secondaryQuestions: string[];
  activeQuestion: string;
  answerMarkdown: string;
  cached: boolean;
  streaming: boolean;
  expanded: boolean;
  apiKeyConfigured: boolean;
  error?: string | null;
}

export interface AnchorPillVoiceEvent {
  state: "listening" | "transcribing" | "idle" | "error";
  level?: number | null;
  partialText?: string | null;
  finalText?: string | null;
  message?: string | null;
}

export interface PromptBarVoiceEvent {
  sessionGen?: number;
  state: "listening" | "transcribing" | "idle" | "error";
  partialText?: string | null;
  finalText?: string | null;
  autoSubmit?: boolean;
  message?: string | null;
}

export type HudWindowSizePreset =
  | "compact"
  | "standard"
  | "large"
  | "extraLarge";

export interface AppSettings {
  settingsVersion?: number;
  primaryModel: ModelConfig;
  watcherModel: ModelConfig;
  useWatcherModel: boolean;
  stt: SttConfig;
  activeTarget: AgentTargetConfig;
  privacy: PrivacyConfig;
  presets: PromptPreset[];
  activePresetId: string;
  triggerRules: TriggerRule[];
  watchIntervalMs: number;
  watchingEnabled: boolean;
  enableOcr: boolean;
  excludeFromCapture: boolean;
  clickThrough: boolean;
  mcpPort: number;
  mcpEnabled: boolean;
  hotkeys: HotkeyConfig;
  devRecorder?: DevRecorderConfig;
  dashcam?: DashcamSettings;
  voiceAppRouting?: VoiceAppRoutingConfig;
  anchorPill?: AnchorPillSettings;
  enabledTools?: string[];
  approvedToolHashes?: Record<string, string>;
  enabledAdapters?: string[];
  approvedAdapterHashes?: Record<string, string>;
  disabledAdapters?: string[];
  attentionAutoNextDisabledApps?: string[];
  attentionAutoNextMode?: AttentionAutoNextMode;
  inputContextMode?: InputContextMode;
  showContextSwitchesInActivityLog?: boolean;
  localChatbotEnabled?: boolean;
  lastHudMode?: "input" | "ask" | "call" | null;
  onboardingCompleted?: boolean;
  speakAgentReplies?: boolean;
  hudWindowSize?: HudWindowSizePreset;
  account?: AccountProfile | null;
  traceSharing?: TraceSharingConfig;
  updater?: UpdaterSettings;
  ghostCursor?: GhostCursorSettings;
  workContext?: WorkContextSettings;
}

export interface ProjectAlias {
  alias: string;
  name: string;
  mission: string;
}

export interface WorkContextSettings {
  workBriefEnabled: boolean;
  threadReentryCardEnabled: boolean;
  reentryAwayMins: number;
  autoRenameAgentThreads: boolean;
  projectAliases: ProjectAlias[];
}

export interface CachedWorkBrief {
  generatedAtMs: number;
  sourceMaxEpisodeMs: number;
  briefMarkdown: string;
  aliasFingerprint: string;
  isLlmCompiled: boolean;
}

export interface ThreadCatchupCard {
  threadKey: string;
  contextKey?: string | null;
  sourceKind: string;
  displaySource: string;
  initialTitle: string;
  observedTitle: string;
  liveTitle: string;
  whatHappened: string;
  nextStep: string;
  lastUserMessage?: string | null;
  lastTurnHash: string;
  isLlmRefined: boolean;
  lastAutoRenamedTitle?: string | null;
  lastAutoRenamedAtMs?: number | null;
  previousTitleBeforeRename?: string | null;
  userTitleLocked: boolean;
  updatedAtMs: number;
}

export type GhostCursorPacing = "cautious" | "balanced" | "fast";

export interface GhostCursorSettings {
  enabled: boolean;
  pacing: GhostCursorPacing;
  previewOnly: boolean;
  allowlistOnly: boolean;
  allowedApps: string[];
}

export interface AppResourceUsage {
  mainPid: number;
  mainCpuPercent: number;
  mainRssBytes: number;
  llmWorkerRunning: boolean;
  llmWorkerPid?: number | null;
  llmLoadedModel?: string | null;
  llmCpuPercent: number;
  llmRssBytes: number;
  llmIdleSecs?: number | null;
  loadedWhisperModels: string[];
  hotMomentCount: number;
  hotMomentBytes: number;
  totalCpuPercent: number;
  totalRssBytes: number;
}

export type HardwareTierId = "voiceLite" | "voiceCore" | "balanced" | "pro";

export type GpuAccelerationClass =
  | "appleSiliconUnified"
  | "discreteGpu"
  | "cpuOnly";

export interface HardwareProfile {
  os: string;
  arch: string;
  totalRamBytes: number;
  totalRamGb: number;
  logicalCores: number;
  physicalCores: number;
  gpuClass: GpuAccelerationClass;
  appleSilicon: boolean;
  freeDiskBytes: number;
  freeDiskGb: number;
  chipName?: string | null;
}

export interface HardwareFeatureRecommendation {
  sttModelId: string;
  sttLabel: string;
  sttStreamingModelId: string;
  localLlmDefaultEnabled: boolean;
  localLlmOptInSupported: boolean;
  recommendedLocalLlmId: string;
  localLlmGuidance: string;
  watchingDefaultEnabled: boolean;
  ocrDefaultEnabled: boolean;
  watchIntervalMs: number;
  dashcamMaxStorageMb: number;
  sttIdleEvictSecs: number;
  voiceLoraSupported: boolean;
}

export interface HardwareTierReport {
  tier: HardwareTierId;
  tierNumber: number;
  tierLabel: string;
  summary: string;
  profile: HardwareProfile;
  recommendation: HardwareFeatureRecommendation;
  warnings: string[];
}

export type UpdateChannel = "stable" | "beta" | "nightly";

export interface UpdaterSettings {
  channel: UpdateChannel;
  autoCheck: boolean;
  checkIntervalHours: number;
  customEndpoint?: string | null;
}

export interface AppReleaseInfo {
  tag: string;
  version: string;
  name: string;
  notes: string;
  publishedAt?: string | null;
  prerelease: boolean;
  isCurrent: boolean;
  channel: UpdateChannel;
  hasUpdaterManifest: boolean;
  manifestUrl?: string | null;
  htmlUrl: string;
}

export interface UpdateCheckResult {
  currentVersion: string;
  channel: UpdateChannel;
  configured: boolean;
  updateAvailable: boolean;
  latestVersion?: string | null;
  releaseNotes?: string | null;
  publishedAt?: string | null;
  targetTag?: string | null;
  manifestUrl: string;
  isDowngrade: boolean;
  checkedAt: string;
  statusMessage?: string | null;
}

export interface UpdaterStatus {
  currentVersion: string;
  channel: UpdateChannel;
  configured: boolean;
  autoCheck: boolean;
  manifestUrl: string;
  repoUrl: string;
  installing: boolean;
  restartRequired: boolean;
  pendingVersion?: string | null;
  lastCheck?: UpdateCheckResult | null;
}

export interface UpdateProgressEvent {
  phase: "checking" | "downloading" | "verifying" | "installing" | "ready" | "error";
  targetVersion?: string | null;
  downloadedBytes: number;
  totalBytes?: number | null;
  message?: string | null;
}

export type AccountAuthProvider = "google" | "github" | "custom";

export interface AccountProfile {
  userId: string;
  provider: AccountAuthProvider;
  email?: string | null;
  displayName?: string | null;
  connectedAtMs: number;
}

export type CloudConsentPurpose =
  | "cloudSync"
  | "productAnalytics"
  | "modelTraining";

export interface ConsentStamp {
  policyVersion: string;
  consentedPurposes: CloudConsentPurpose[];
  consentedAt?: string | null;
}

export interface TraceSharingConfig {
  /** Derived summary (`cloudSync || productAnalytics || modelTraining`). */
  optInEnabled: boolean;
  /** Separate default-off opt-in for non-biometric cloud sync (never grants training). */
  cloudSync: boolean;
  /** Separate default-off opt-in for scrubbed aggregate product/friction analytics. */
  productAnalytics: boolean;
  /** Separate default-off opt-in for model training on scrubbed approved traces. */
  modelTraining: boolean;
  policyVersion?: string | null;
  consentedAt?: string | null;
  consentedAtMs?: number | null;
  includeDictationText: boolean;
  scrubPiiAndPaths: boolean;
  lastExportedAtMs?: number | null;
}

export interface SecretKeyStatus {
  openai: boolean;
  anthropic: boolean;
  gemini: boolean;
  deepgram: boolean;
  openaiCompatible: boolean;
}

export interface FastPreviewFrame {
  window: ActiveWindowInfo;
  thumbBase64?: string | null;
  width?: number | null;
  height?: number | null;
  redacted: boolean;
  redactionReason?: string | null;
}

export type CallInspectLens =
  | "define"
  | "explain"
  | "critique"
  | "reply"
  | "questions"
  | "risks"
  | "custom";

export type RecordAssistMode = "answer" | "questions" | "summary" | "flagged";

export interface FlaggedExcerpt {
  id: string;
  segmentId: string;
  text: string;
  speaker: "user" | "system";
  speakerId?: string | null;
  speakerLabel?: string | null;
  speakerColor?: number | null;
  timestamp?: string;
  isPhrase: boolean;
}

export interface RecentWindowEntry {
  id: string;
  key: string;
  label: string;
  window: ActiveWindowInfo;
  lastSeenMs: number;
}

export type ContextWindowChoice =
  | { kind: "none" }
  | { kind: "focused" }
  | { kind: "hud" }
  | { kind: "recent"; windowId: string };

export type TranscriptAttachment = "none" | "flagged" | "recent" | "full";

export type ContextRoutingSource = "userOverride" | "localRules" | "localOllama";

export interface ContextOverride {
  mode: string;
  forceScreenshot?: boolean | null;
}

export interface ContextDecision {
  window: ContextWindowChoice;
  windowLabel?: string | null;
  attachPageHeader: boolean;
  attachScreenshot: boolean;
  attachContextJson: boolean;
  transcript: TranscriptAttachment;
  suggestedSession?: string | null;
  confidence: number;
  ambiguous: boolean;
  reason: string;
  source: ContextRoutingSource;
}

export interface AgentBriefSummary {
  brief: string;
  decision: ContextDecision;
  screenshotPath?: string | null;
}

export type AttentionPriority = "blocked" | "urgent" | "ready" | "info";

export type AttentionFocusTarget =
  | { kind: "openUrl"; url: string }
  | {
      kind: "focusWindow";
      appName: string;
      pid?: number | null;
      windowTitleContains?: string | null;
    }
  | {
      kind: "adapterTarget";
      adapterId: string;
      payload?: Record<string, unknown>;
    };

export interface AttentionAutoResolve {
  contextKeyPrefix?: string | null;
  urlPrefix?: string | null;
  appName?: string | null;
  windowTitleContains?: string | null;
}

export interface AttentionItem {
  id: string;
  dedupeKey: string;
  sourceId: string;
  sourceLabel: string;
  priority: AttentionPriority;
  reason: string;
  title: string;
  subtitle?: string | null;
  preview: string;
  focusTarget: AttentionFocusTarget;
  autoResolve?: AttentionAutoResolve | null;
  snoozedUntil?: string | null;
  createdAt: string;
  updatedAt: string;
  expiresAt?: string | null;
}

export type AttentionAutoNextMode = "needsInput" | "allWaiting";

export interface AttentionQueueSnapshot {
  items: AttentionItem[];
  totalCount: number;
  snoozedCount: number;
  activeWatches: number;
  flowAutoAdvance?: boolean;
  flowAutoAdvanceApp?: string | null;
  flowAutoAdvanceDisabledApps?: string[];
  flowAutoAdvanceMode?: AttentionAutoNextMode;
  lastAutoAdvancedTitle?: string | null;
  lastAutoAdvanceWasAutomatic?: boolean;
  lastFlowToggleNotice?: string | null;
}

export interface BootstrapState {
  settings: AppSettings;
  permissions: PermissionStatus;
  secretStatus: SecretKeyStatus;
  cards: HudCard[];
  latestSnapshot?: ContextSnapshot | null;
  focusedWindow?: ActiveWindowInfo | null;
  focusedWindowRedacted?: boolean;
  focusedWindowRedactionReason?: string | null;
  recentTranscripts: TranscriptSegment[];
  activeTranscriptSession?: TranscriptSessionSummary | null;
  activeResumeMarkersMs?: number[];
  callActive: boolean;
  callPaused?: boolean;
  callMicActive: boolean;
  callAutoAnswer: boolean;
  mcpEndpoint: string;
  mcpTokenPath: string;
  systemAudioBackend: string;
  systemAudioSupported: boolean;
  dashcamStatus?: DashcamStatus | null;
  toolRoute?: ToolRouteState | null;
  alwaysOnVoice?: AlwaysOnVoiceStatus | null;
  attentionQueue?: AttentionQueueSnapshot | null;
  hardwareTier?: HardwareTierReport | null;
}

export interface SaveTranscriptSectionInput {
  speakerLabel: string;
  timestamp?: string | null;
  text: string;
}

export interface SaveTranscriptFlagInput {
  speakerLabel: string;
  text: string;
  isPhrase?: boolean;
}

export interface SaveTranscriptContextInput {
  appName: string;
  windowTitle: string;
  url?: string | null;
  capturedAt?: string | null;
  text: string;
}

export interface SavedTranscriptSummary {
  fileName: string;
  path: string;
  sectionCount: number;
  flagCount: number;
  pageContextCount: number;
}

export interface McpClientStatus {
  id: string;
  name: string;
  configPath: string;
  detected: boolean;
  configured: boolean;
  needsUpdate: boolean;
  rulePath?: string | null;
  ruleInstalled: boolean;
  ruleNeedsUpdate?: boolean;
  binaryPath: string;
  binaryAvailable: boolean;
  restartHint: string;
}

export interface McpToolLatencyStats {
  calls: number;
  errorCalls?: number;
  avgMs: number;
  p95Ms: number;
  maxMs: number;
  lastMs: number;
  lastPayloadBytes: number;
  slowCalls: number;
}

export interface McpSlowCall {
  tsMs: number;
  tool: string;
  durationMs: number;
  payloadBytes: number;
}

export interface McpUsageStats {
  totalCalls: number;
  errorCalls?: number;
  lastCalledAt?: string | null;
  lastTool?: string | null;
  toolCounts: Record<string, number>;
  connectedClients: string[];
  slowCalls?: number;
  toolLatencies?: Record<string, McpToolLatencyStats>;
  recentSlowCalls?: McpSlowCall[];
}

export interface McpToolUsageBucketStats {
  toolName: string;
  calls: number;
  share: number;
  errorCalls: number;
  errorRate: number;
  slowCalls: number;
  avgMs: number;
  p95Ms: number;
  maxMs: number;
  avgPayloadBytes: number;
  maxPayloadBytes: number;
  lastUsedMs: number;
}

export interface McpClientUsageStats {
  clientName: string;
  calls: number;
  share: number;
  errorCalls: number;
  lastUsedMs: number;
}

export interface McpDailyUsageBucket {
  day: string;
  calls: number;
  errorCalls: number;
}

export interface McpToolUsageAnalyticsSummary {
  sinceDays: number;
  totalCalls: number;
  errorCalls: number;
  errorRate: number;
  slowCalls: number;
  totalPayloadBytes: number;
  uniqueToolsUsed: number;
  registeredToolCount: number;
  byTool: McpToolUsageBucketStats[];
  unusedTools: string[];
  byClient: McpClientUsageStats[];
  byDay: McpDailyUsageBucket[];
}

export interface StageLatencySummary {
  avgMs: number;
  p95Ms: number;
  maxMs: number;
  lastMs: number;
  samples: number;
}

export interface PipelineTickSample {
  tsMs: number;
  forceCapture: boolean;
  outcome: string;
  appName: string;
  totalMs: number;
  inspectMs: number;
  excludeWindowsMs: number;
  captureMs: number;
  ocrMs: number;
  redactMs: number;
  storeMs: number;
}

export interface PipelineStageStats {
  total: StageLatencySummary;
  inspect: StageLatencySummary;
  excludeWindows: StageLatencySummary;
  capture: StageLatencySummary;
  ocr: StageLatencySummary;
  redact: StageLatencySummary;
  store: StageLatencySummary;
}

export interface PipelinePerfSnapshot {
  totalTicks: number;
  unchangedSkips: number;
  changedSnapshots: number;
  redactedTicks: number;
  ocrRuns: number;
  ocrReused: number;
  slowTicks: number;
  dictationYields: number;
  windowSize: number;
  stages: PipelineStageStats;
  lastTick?: PipelineTickSample | null;
  recentSlowTicks: PipelineTickSample[];
}

export interface PipelinePerfReport {
  contextPipeline: PipelinePerfSnapshot;
  mcp: McpUsageStats;
}

export interface McpInstallResult {
  client: McpClientStatus;
  message: string;
}

export type HudEvent =
  | { type: "contextChanged"; data: ContextSnapshot }
  | {
      type: "voiceStateChanged";
      data: { state: VoiceState; level: number; message?: string | null };
    }
  | { type: "voiceTranscribed"; data: TranscriptSegment }
  | {
      type: "triggerFired";
      data: {
        ruleId: string;
        ruleName: string;
        snapshotId: string;
        reason: string;
      };
    }
  | { type: "cardUpserted"; data: HudCard }
  | { type: "cardTokenDelta"; data: { cardId: string; delta: string } }
  | { type: "cardDismissed"; data: { cardId: string } }
  | {
      type: "cardActionClicked";
      data: {
        cardId: string;
        actionId: string;
        actionKind: HudActionKind;
        payload?: string | null;
      };
    }
  | {
      type: "watcherStateChanged";
      data: {
        watching: boolean;
        clickThrough: boolean;
        pausedForPrivacy: boolean;
      };
    }
  | {
      type: "callStateChanged";
      data: {
        active: boolean;
        paused?: boolean;
        micActive: boolean;
        autoAnswer: boolean;
        level: number;
        message?: string | null;
      };
    }
  | {
      type: "callTranscriptInterim";
      data: {
        speaker: "user" | "system";
        text: string;
        latencyMs?: number | null;
      };
    }
  | {
      type: "speakerRenamed";
      data: {
        speakerId: string;
        label: string;
      };
    }
  | {
      type: "speakersMerged";
      data: {
        sourceId: string;
        targetId: string;
        targetLabel: string;
        targetColor?: number | null;
      };
    }
  | {
      type: "whisperDownloadProgress";
      data: {
        modelId: string;
        downloadedBytes: number;
        totalBytes?: number | null;
        done: boolean;
        error?: string | null;
      };
    }
  | {
      type: "embeddedLlmDownloadProgress";
      data: {
        modelId: string;
        downloadedBytes: number;
        totalBytes?: number | null;
        done: boolean;
        error?: string | null;
      };
    }
  | {
      type: "modeSwitched";
      data: {
        mode: "input" | "ask" | "call";
        settings: AppSettings;
      };
    }
  | {
      type: "shortcutHintsToggled";
    }
  | {
      type: "transcriptToggled";
    }
  | {
      type: "attentionQueueToggled";
    }
  | {
      type: "hudFocused";
    }
  | {
      type: "focusedWindowChanged";
      data: {
        window: ActiveWindowInfo;
        redacted: boolean;
        redactionReason?: string | null;
      };
    }
  | {
      type: "settingsUpdated";
      data: AppSettings;
    }
  | {
      type: "devFlagSaved";
      data: DevFlagSummary;
    }
  | {
      type: "devFlagCaptureStateChanged";
      data: DevFlagCaptureState;
    }
  | {
      type: "dashcamStatusChanged";
      data: DashcamStatus;
    }
  | {
      type: "dashcamClipSaved";
      data: SavedDashcamClip;
    }
  | {
      type: "alwaysOnVoiceStatusChanged";
      data: AlwaysOnVoiceStatus;
    }
  | {
      type: "toolActionInvoked";
      data: {
        toolId: string;
        actionId: string;
        selectedText?: string | null;
        customPrompt?: string | null;
        cardId?: string | null;
      };
    }
  | {
      type: "toolsUpdated";
    }
  | {
      type: "adaptersUpdated";
    }
  | {
      type: "ttsSpeakingChanged";
      data: {
        speaking: boolean;
        cardId?: string | null;
      };
    }
  | {
      type: "attentionQueueUpdated";
      data: AttentionQueueSnapshot;
    }
  | {
      type: "transcriptSessionChanged";
      data: {
        kind: TranscriptSessionChangeKind;
        activeSession?: TranscriptSessionSummary | null;
        sealedSession?: TranscriptSessionSummary | null;
        liveSegments?: TranscriptSegment[] | null;
        resumeMarkersMs?: number[] | null;
      };
    };

export type ToolCapability =
  | "transcript_read"
  | "transcription_lease"
  | "screen_ocr"
  | "screen_capture"
  | "memory_search"
  | "llm_stream"
  | "input_type"
  | "ui_cards";

export type ToolUiSlot =
  | {
      type: "transcriptAction";
      id: string;
      label: string;
      icon?: string | null;
      hint?: string | null;
    }
  | {
      type: "unsupported";
    };

export type ToolRuntime =
  | { type: "builtin" }
  | { type: "declarative" }
  | {
      type: "process";
      command: string;
      args: string[];
      env: Record<string, string>;
    }
  | { type: "external" };

export interface ToolManifest {
  schemaVersion: number;
  id: string;
  name: string;
  version: string;
  description: string;
  capabilities: ToolCapability[];
  slots: ToolUiSlot[];
  runtime: ToolRuntime;
}

export interface InstalledTool {
  manifest: ToolManifest;
  enabled: boolean;
  running: boolean;
  sourceDir?: string | null;
  lastError?: string | null;
}

export type AdapterCapability =
  | "context_enrich"
  | "session_discover"
  | "input_submit"
  | "prompt_dispatch";

export type AdapterCategory =
  | "codingAgent"
  | "terminal"
  | "messaging"
  | "browser"
  | "meeting"
  | "media"
  | "general";

export type AdapterRuntime =
  | { type: "builtin" }
  | { type: "declarative" }
  | {
      type: "process";
      command: string;
      args: string[];
      env: Record<string, string>;
      timeoutMs?: number;
    }
  | { type: "external" };

export interface AdapterMatchRule {
  bundleIds: string[];
  appNames: string[];
  urlPatterns: string[];
  titleRegex?: string | null;
  childProcessRegex?: string | null;
  focusedElementRegex?: string | null;
  requireTitleMatch?: boolean;
  requireFocusedElementMatch?: boolean;
  priority: number;
}

export interface AdapterContextPolicy {
  titleRegex?: string | null;
  contextKeyTemplate?: string | null;
  contextLabelTemplate?: string | null;
  preferOcrOverAx: boolean;
  ignoreAudioCapture: boolean;
}

export type AdapterVoiceRoute = "auto" | "type" | "ask" | "meetingMic";
export type AdapterSpeechMode = "naturalLanguage" | "commandTranslate" | "disabled";
export type AdapterPromptStyle = "default" | "codeTechnical" | "casualChat" | "prose";

export interface AdapterVoicePolicy {
  defaultRoute: AdapterVoiceRoute;
  speechMode?: AdapterSpeechMode;
  alwaysOnEligible: boolean;
  promptStyle: AdapterPromptStyle;
}

export type AdapterSubmitKey = "enter" | "cmdEnter" | "adapterCustom";
export type AdapterSubmitMode = "autoSubmit" | "keywordOnly" | "disabled";

export interface AdapterSubmitPolicy {
  autoSubmitAllowed: boolean;
  submitMode?: AdapterSubmitMode | null;
  submitKey: AdapterSubmitKey;
  accelerateOnSwitch: boolean;
}

export type AdapterBriefFormat = "richText" | "pointerSlim";

export interface AdapterHudPolicy {
  ambientSuggestions: boolean;
  preferCollapsed: boolean;
  preferTranscriptDrawer?: boolean;
  briefFormat: AdapterBriefFormat;
}

export interface AdapterActionSpec {
  id: string;
  label: string;
  prompt: string;
  icon?: string | null;
}

export interface AdapterManifest {
  schemaVersion: number;
  id: string;
  name: string;
  version: string;
  description: string;
  category: AdapterCategory;
  capabilities: AdapterCapability[];
  runtime: AdapterRuntime;
  match: AdapterMatchRule;
  context: AdapterContextPolicy;
  voice: AdapterVoicePolicy;
  submit: AdapterSubmitPolicy;
  hud: AdapterHudPolicy;
  actions: AdapterActionSpec[];
}

export type AdapterSource = "builtin" | "disk" | "external";

export interface InstalledAdapter {
  manifest: AdapterManifest;
  enabled: boolean;
  source: AdapterSource;
  sourceDir?: string | null;
  lastError?: string | null;
}

export interface ResolvedAdapter {
  adapterId: string;
  adapterName: string;
  category: AdapterCategory;
  score: number;
  runtime: AdapterRuntime;
  capabilities: AdapterCapability[];
  sourceDir?: string | null;
  context: AdapterContextPolicy;
  voice: AdapterVoicePolicy;
  submit: AdapterSubmitPolicy;
  hud: AdapterHudPolicy;
  actions: AdapterActionSpec[];
  matchedContextKey?: string | null;
  matchedContextLabel?: string | null;
}

export interface CustomTranscriptAction {
  toolId: string;
  toolName: string;
  actionId: string;
  label: string;
  hint?: string | null;
}

export interface DataStoreSummary {
  id: string;
  label: string;
  description: string;
  itemCount: number;
  sizeBytes: number;
  path: string;
  usedForLocalTraining: boolean;
  retentionNote: string;
  lastUpdatedAt?: string | null;
}

export interface LearnedCorrectionSummary {
  heard: string;
  intended: string;
  timestamp: string;
}

export interface PersonalizationProfileSummary {
  voiceCollectionEnabled: boolean;
  autoLearnVocabulary: boolean;
  clipCount: number;
  goldCount: number;
  totalDurationSecs: number;
  totalBytes: number;
  learnedVocabCount: number;
  correctionCount: number;
  topLearnedTerms: string[];
  recentCorrections: LearnedCorrectionSummary[];
  datasetDir: string;
}

export type DomainPackId =
  | "softwareEngineering"
  | "mlAiResearch"
  | "productWriting"
  | "dataAnalytics";

export interface InferredDomainProfile {
  id: DomainPackId;
  label: string;
  confidence: number;
  active: boolean;
  muted: boolean;
  pinned: boolean;
  evidence: string[];
  packTermCount: number;
}

export interface WorkspaceProjectProfile {
  project: string;
  utteranceCount: number;
  activityCount: number;
  topTerms: string[];
  lastSeenAt?: string | null;
}

export interface AppWorkflowProfile {
  appName: string;
  eventCount: number;
  dictationUtterances: number;
  callUtterances: number;
  primaryMode: string;
}

export interface SpeechCadenceProfile {
  sampleCount: number;
  avgWordsPerUtterance: number;
  avgAudioSecs: number;
  estimatedWpm: number;
  shortUtteranceRatio: number;
  longUtteranceRatio: number;
  missedSubmitCount: number;
  heavyBackspaceCount: number;
  countdownBiasMs: number;
  styleLabel: string;
}

export interface UserProfileOverrides {
  enabled: boolean;
  pinnedDomains: DomainPackId[];
  mutedDomains: DomainPackId[];
  mutedTerms: string[];
}

export interface AdaptiveUserProfile {
  schemaVersion: number;
  generatedAt: string;
  analyzedActivities: number;
  analyzedUtterances: number;
  analyzedFlags: number;
  domains: InferredDomainProfile[];
  projects: WorkspaceProjectProfile[];
  apps: AppWorkflowProfile[];
  cadence: SpeechCadenceProfile;
  overrides: UserProfileOverrides;
}

export interface MyDataOverview {
  dataRootDir: string;
  totalBytes: number;
  stores: DataStoreSummary[];
  personalization: PersonalizationProfileSummary;
  adaptiveProfile?: AdaptiveUserProfile | null;
}

export interface MyDataTimelineItem {
  id: string;
  timestamp: string;
  kind: string;
  appName: string;
  subtitle?: string | null;
  text: string;
  source: string;
  trainingEligible: boolean;
}

export interface MemoryDbTableCounts {
  snapshots: number;
  transcripts: number;
  transcriptSessions?: number;
  clips: number;
  devUtterances: number;
  devFrictionSignals: number;
  devFlags: number;
  devCrashes?: number;
  shortcutUsageEvents?: number;
  mcpToolEvents?: number;
  workEpisodes: number;
  workEvents: number;
}

export interface ShortcutUsageBucketStats {
  actionId: string;
  shortcut: string;
  triggerKind: "global_hotkey" | "leader_key" | "hud_local" | string;
  keyCount: number;
  count: number;
  share: number;
  lastUsedMs: number;
  highKeyCountCandidate: boolean;
}

export interface ShortcutUsageAnalyticsSummary {
  sinceDays: number;
  totalEvents: number;
  byAction: ShortcutUsageBucketStats[];
}

export interface DevFrictionBucketStats {
  key: string;
  utterances: number;
  totalSignals: number;
  heavyBackspaces: number;
  missedSubmits: number;
  frictionRate: number;
}

export interface DevFrictionSignalRow {
  id: string;
  tsMs: number;
  trigger: string;
  utteranceId?: string | null;
  appName: string;
  contextLabel?: string | null;
  source?: string | null;
  typedText: string;
  typedChars: number;
  delayMs: number;
  backspaces: number;
  wordDeletes: number;
  undos: number;
  sttModel: string;
  vadThreshold: number;
  rawRms?: number | null;
  processedRms?: number | null;
  audioSecs: number;
  signalDir?: string | null;
  note?: string | null;
  gitHead?: string | null;
  status: string;
}

export interface DevFrictionAnalyticsSummary {
  sinceDays: number;
  totalUtterances: number;
  totalSignals: number;
  totalFlags: number;
  overallFrictionRate: number;
  byApp: DevFrictionBucketStats[];
  byCommit: DevFrictionBucketStats[];
  recentSignals: DevFrictionSignalRow[];
}

export interface DevCrashRow {
  id: string;
  tsMs: number;
  kind: string;
  signature: string;
  message: string;
  location?: string | null;
  thread?: string | null;
  appVersion: string;
  gitHead?: string | null;
  os: string;
  sessionId?: string | null;
  bundleDir: string;
  osCrashPath?: string | null;
  status: string;
}

export interface DevCrashSignatureBucket {
  signature: string;
  kind: string;
  count: number;
  lastSeenMs: number;
  sampleMessage: string;
  sampleLocation?: string | null;
}

export interface DevCrashCommitBucket {
  gitHead: string;
  sessions: number;
  crashes: number;
  crashFreeRate: number;
}

export interface DevCrashAnalyticsSummary {
  sinceDays: number;
  totalSessions: number;
  crashedSessions: number;
  crashFreeSessionRate: number;
  totalCrashes: number;
  openCrashes: number;
  bySignature: DevCrashSignatureBucket[];
  byCommit: DevCrashCommitBucket[];
  recentCrashes: DevCrashRow[];
}

export interface FrontendCrashReportResult {
  id: string;
  signature: string;
  bundleDir: string;
  issueMarkdown: string;
}

export interface MyDataTelemetryAnalytics {
  dbPath: string;
  tableCounts: MemoryDbTableCounts;
  analytics: DevFrictionAnalyticsSummary;
  shortcutUsage?: ShortcutUsageAnalyticsSummary;
  crashAnalytics?: DevCrashAnalyticsSummary;
}

export type MyDataDbTableName =
  | "dev_friction_signals"
  | "dev_utterances"
  | "dev_flags"
  | "dev_crashes"
  | "shortcut_usage_events"
  | "work_episodes"
  | "work_events"
  | "snapshots"
  | "transcripts"
  | "transcript_sessions"
  | "clips";

export interface MyDataTableRow {
  id: string;
  tsMs: number;
  primaryLabel: string;
  badge: string;
  status?: string | null;
  summary: string;
  meta: string[];
  artifactPath?: string | null;
  rawJson: Record<string, unknown> | null;
}

export interface MyDataTablePage {
  table: MyDataDbTableName | string;
  totalCount: number;
  rows: MyDataTableRow[];
}

export type WorkEpisodeShareState = "local" | "approved" | "excluded";

export interface WorkEpisodeRow {
  id: string;
  startedAtMs: number;
  endedAtMs: number;
  workspaceProject?: string | null;
  primaryApp: string;
  apps: string[];
  title: string;
  eventCount: number;
  dictationCount: number;
  askCount: number;
  frictionCount: number;
  flagCount: number;
  shareState: WorkEpisodeShareState | string;
  userId?: string | null;
}

export interface WorkEventRow {
  id: string;
  episodeId: string;
  seq: number;
  tsMs: number;
  kind: string;
  source: string;
  appName: string;
  windowTitle?: string | null;
  contextLabel?: string | null;
  urlDomain?: string | null;
  triggerAction?: string | null;
  summary: string;
  refTable?: string | null;
  refId?: string | null;
  metadata: Record<string, unknown>;
}

export interface WorkEpisodeDetail {
  schemaVersion: number;
  episode: WorkEpisodeRow;
  events: WorkEventRow[];
}

export interface TraceRedactionSample {
  episodeId: string;
  eventSeq?: number | null;
  field: string;
  before: string;
  after: string;
}

export interface TraceExportPreview {
  userId?: string | null;
  optInEnabled: boolean;
  consent: ConsentStamp;
  approvedEpisodeCount: number;
  totalEventCount: number;
  redactionCount: number;
  redactionSamples: TraceRedactionSample[];
  sampleJsonlLine?: string | null;
}

export interface TraceExportManifest {
  schemaVersion: number;
  exportedAtMs: number;
  userId: string;
  authProvider: string;
  consent: ConsentStamp;
  biometricVoiceprintsExcluded: boolean;
  excludedLocalOnlyFiles: string[];
  episodeCount: number;
  eventCount: number;
  redactionCount: number;
  includeDictationText: boolean;
  scrubPiiAndPaths: boolean;
  episodesJsonlSha256: string;
}

export interface TraceExportResult {
  exportDir: string;
  manifestPath: string;
  jsonlPath: string;
  manifest: TraceExportManifest;
}

export type VoiceInspectorClipStatus =
  | "clean"
  | "needs_review"
  | "quarantined"
  | "duplicate"
  | "excluded"
  | "unaudited";

export interface VoiceInspectorHygiene {
  status: string;
  reasons: string[];
  warnings: string[];
  rawDurationSecs: number;
  trimmedDurationSecs: number;
  speechRms: number;
  peakRms: number;
  wordCount: number;
  wordsPerSec: number;
}

export interface VoiceInspectorClip {
  clipId: string;
  source: "voice_dataset" | "dev_recorder_clip" | "dev_recorder_flag" | string;
  audioPath: string;
  quality: "gold_user_edit" | "silver_llm_polish" | "pseudo_large_model" | string;
  status: VoiceInspectorClipStatus;
  duplicateOf?: string | null;
  timestamp?: string | null;
  appCategory?: string | null;
  durationSecs: number;
  rawText?: string | null;
  referenceText: string;
  baseHypothesis?: string | null;
  wer?: number | null;
  cer?: number | null;
  excludedFromTraining: boolean;
  excludedFromPseudo: boolean;
  exclusionReason?: string | null;
  reasons: string[];
  warnings: string[];
  hygiene?: VoiceInspectorHygiene | null;
}

export interface VoiceInspectorCounts {
  total: number;
  ready: number;
  gold: number;
  needsReview: number;
  quarantined: number;
  excluded: number;
  duplicates: number;
}

export interface VoiceInspectorState {
  auditedAt?: string | null;
  auditModel?: string | null;
  trainerAvailable: boolean;
  includeDevRecorder: boolean;
  counts: VoiceInspectorCounts;
  clips: VoiceInspectorClip[];
}
