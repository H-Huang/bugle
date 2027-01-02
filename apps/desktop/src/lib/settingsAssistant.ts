import { BRAND, isSelfAppName } from "./brand";
import {
  SETTINGS_SEARCH_INDEX,
  SETTINGS_TAB_LABELS,
  formatSettingClickPath,
  type SettingsTabKey,
} from "../settings/settingsIndex";
import type {
  AlwaysOnVoiceScope,
  AppSettings,
  AttentionAutoNextMode,
  DictationAutoSubmitMode,
  DictationStylePreset,
  GhostCursorPacing,
  HudCard,
  HudCardAction,
  HudWindowSizePreset,
  InputContextMode,
  UpdateChannel,
  VoiceRoutingMode,
} from "../types";

export type SettingsCapabilityKind =
  | "boolean"
  | "enum"
  | "number"
  | "stringList"
  | "info";

export type SettingsRiskTier =
  | "safe_apply"
  | "confirm_first"
  | "never_via_chat";

export type SettingsSupportStatus =
  | "supported"
  | "partiallySupported"
  | "notSupported"
  | "info";

export interface SettingsEnumOption {
  value: string;
  label: string;
  description?: string;
}

export interface SettingsCapability {
  id: string;
  /** Deep-link target ID in SETTINGS_SEARCH_INDEX / SettingsDrawer. */
  settingId: string;
  /** Serialized camelCase path in AppSettings (e.g. "stt.dictationAutoSubmitEnabled") for schema drift tests. */
  settingsPath?: string;
  tab: SettingsTabKey;
  tabLabel: string;
  title: string;
  kind: SettingsCapabilityKind;
  risk: SettingsRiskTier;
  summary: string;
  /** Plain-English symptom phrasing users say when looking for this setting. */
  symptoms: string[];
  enumOptions?: SettingsEnumOption[];
  min?: number;
  max?: number;
  step?: number;
  unit?: string;
  getValue: (settings: AppSettings) => boolean | string | number | string[] | null;
  formatValue: (settings: AppSettings) => string;
  applySet?: (
    settings: AppSettings,
    value: boolean | string | number
  ) => AppSettings;
  applyListChange?: (
    settings: AppSettings,
    op: "add" | "remove",
    item: string
  ) => AppSettings;
}

export interface UnsupportedCapabilityNote {
  id: string;
  topic: string;
  keywords: string[];
  answer: string;
  closestSettingIds: string[];
}

export interface SettingsPatchOp {
  capabilityId: string;
  op: "set" | "add" | "remove";
  value: boolean | string | number;
  reason?: string;
}

export interface SettingsPatchDiff {
  capabilityId: string;
  settingId: string;
  tab: SettingsTabKey;
  tabLabel: string;
  title: string;
  op: "set" | "add" | "remove";
  value: boolean | string | number;
  beforeLabel: string;
  afterLabel: string;
  risk: SettingsRiskTier;
  reason?: string;
}

export interface ValidatedSettingsPatch {
  nextSettings: AppSettings;
  diffs: SettingsPatchDiff[];
  skipped: string[];
  rejected: string[];
  requiresConfirm: boolean;
}

export interface SettingsAssistantTurn {
  prompt: string;
  answer: string;
  appliedSummary?: string | null;
  relatedSettingIds?: string[];
}

export interface SettingsAssistantResponsePayload {
  llmUsed: boolean;
  modelLabel?: string | null;
  supportStatus: SettingsSupportStatus;
  answer: string;
  proposedChanges: SettingsPatchOp[];
  relatedSettingIds: string[];
  followUpHint?: string | null;
}

export interface SettingsAssistantCardState {
  prompt: string;
  supportStatus: SettingsSupportStatus;
  answer: string;
  proposedOps: SettingsPatchOp[];
  diffs: SettingsPatchDiff[];
  relatedSettingIds: string[];
  followUpHint?: string | null;
  modelLabel?: string | null;
  applied: boolean;
  undone: boolean;
}

export interface SettingsIntentDecision {
  /** Whether to route this prompt to the conversational settings assistant. */
  shouldHandle: boolean;
  /** "local_fast" can answer in 0ms without an LLM; "llm_assisted" benefits from grounded LLM reasoning. */
  strategy: "local_fast" | "llm_assisted";
  /** True when the prompt looks like a follow-up to a recent hud-help card. */
  isFollowUp: boolean;
  /** Optional unsupported capability matched deterministically offline. */
  unsupportedMatch: UnsupportedCapabilityNote | null;
}

const DEFAULT_DASHCAM = {
  enabled: true,
  paused: false,
  autoSystemAudio: false,
  retentionHours: 4,
  maxDiskMb: 500,
  ignoredAudioApps: [] as string[],
  clipsDir: null as string | null,
};

const DEFAULT_ANCHOR_PILL = {
  enabled: true,
  highlightToAsk: true,
  ambientPill: true,
  dwellMs: 1200,
  preAnswer: false,
};

const DEFAULT_DEV_RECORDER = {
  enabled: false,
  clipRetentionMins: 30,
  maxClipStorageMb: 120,
};

const DEFAULT_VOICE_ROUTING = {
  mode: "codingApps" as VoiceRoutingMode,
  typeApps: [] as string[],
  askApps: [] as string[],
  defaultStyle: "auto" as DictationStylePreset,
  appStyles: {} as Record<string, DictationStylePreset>,
};

function formatDictationStylePreset(style?: DictationStylePreset | null): string {
  switch (style) {
    case "off":
      return "Off (Pure dictation)";
    case "casual":
      return "Casual";
    case "structured":
      return "Structured";
    case "codeLiteral":
      return "Code-Literal";
    case "auto":
    default:
      return "Auto (per app)";
  }
}

const DEFAULT_WORK_CONTEXT = {
  workBriefEnabled: true,
  threadReentryCardEnabled: true,
  reentryAwayMins: 2,
  autoRenameAgentThreads: true,
  projectAliases: [],
};

const DEFAULT_UPDATER = {
  channel: "stable" as UpdateChannel,
  autoCheck: true,
  checkIntervalHours: 6,
  customEndpoint: null as string | null,
};

const DEFAULT_GHOST_CURSOR = {
  enabled: false,
  pacing: "balanced" as GhostCursorPacing,
  previewOnly: true,
  allowlistOnly: true,
  allowedApps: [] as string[],
};

function updateStringList(
  current: string[] | undefined,
  op: "add" | "remove",
  rawItem: string
): string[] {
  const item = rawItem.trim();
  const list = Array.isArray(current) ? [...current] : [];
  if (!item) return list;
  const itemLow = item.toLowerCase();
  if (op === "add") {
    if (list.some((x) => x.trim().toLowerCase() === itemLow)) {
      return list;
    }
    return [...list, item];
  }
  return list.filter((x) => x.trim().toLowerCase() !== itemLow);
}

function formatListValue(list: string[] | undefined, emptyLabel = "None"): string {
  const clean = (list ?? []).map((x) => x.trim()).filter(Boolean);
  if (clean.length === 0) return emptyLabel;
  if (clean.length <= 5) return clean.join(", ");
  return `${clean.slice(0, 5).join(", ")} (+${clean.length - 5} more)`;
}

function formatOnOff(val: boolean): string {
  return val ? "On" : "Off";
}

function formatAutoSubmitMode(mode?: DictationAutoSubmitMode | null): string {
  return mode === "switchOnly"
    ? "Switch / keyword only"
    : "Timed countdown + switch";
}

function formatAlwaysOnScope(scope?: AlwaysOnVoiceScope | null): string {
  return scope === "aiAndCodingAppsOnly"
    ? "AI & coding apps only"
    : "All editable text inputs";
}

function formatAutoNextMode(mode?: AttentionAutoNextMode | null): string {
  return mode === "allWaiting"
    ? "All waiting tabs (including Ready)"
    : "Needs input only (approvals, errors & questions)";
}

function formatHudWindowSize(size?: HudWindowSizePreset | null): string {
  switch (size) {
    case "compact":
      return "Compact";
    case "large":
      return "Large";
    case "extraLarge":
      return "Extra Large";
    default:
      return "Standard";
  }
}

function formatInputContextMode(mode?: InputContextMode | null): string {
  switch (mode) {
    case "off":
      return "Off";
    case "always":
      return "Always";
    default:
      return "Coding & AI apps";
  }
}

function formatVoiceRoutingMode(mode?: VoiceRoutingMode | null): string {
  switch (mode) {
    case "allApps":
      return "All apps";
    case "selectedAppsOnly":
      return "Selected apps only";
    default:
      return "Coding apps";
  }
}

/**
 * Typed registry of Bugle settings that can be explained, inspected, and
 * (when safe) updated conversationally in Ask HUD chat with validation and 1-click Undo.
 */
export const SETTINGS_CAPABILITIES: SettingsCapability[] = [
  // ── Voice & Dictation ────────────────────────────────────────────────────────
  {
    id: "voice-dictation-auto-submit",
    settingId: "voice-dictation-auto-submit",
    settingsPath: "stt.dictationAutoSubmitEnabled",
    tab: "voice",
    tabLabel: "Voice",
    title: "Smart Auto-Submit",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Automatically press Enter after voice dictation finishes in allowlisted AI/agent apps.",
    symptoms: [
      "keeps pressing enter",
      "sends my message too early",
      "submits before i finish",
      "auto submit",
      "auto-submit",
      "auto submission",
      "auto cement",
      "press enter automatically",
    ],
    getValue: (s) => s.stt.dictationAutoSubmitEnabled ?? true,
    formatValue: (s) => {
      const on = s.stt.dictationAutoSubmitEnabled ?? true;
      return on
        ? `On (${formatAutoSubmitMode(s.stt.dictationAutoSubmitMode)})`
        : "Off";
    },
    applySet: (s, v) => ({
      ...s,
      stt: { ...s.stt, dictationAutoSubmitEnabled: Boolean(v) },
    }),
  },
  {
    id: "voice-dictation-auto-submit-mode",
    settingId: "voice-dictation-auto-submit",
    settingsPath: "stt.dictationAutoSubmitMode",
    tab: "voice",
    tabLabel: "Voice",
    title: "Smart Auto-Submit Mode",
    kind: "enum",
    risk: "safe_apply",
    summary:
      "Choose between timed Smart Turn countdown + switch-to-submit, or submitting only when you switch apps or say the send keyword.",
    symptoms: [
      "countdown too fast",
      "only submit when i switch",
      "switch only mode",
      "slow ring",
      "no timer auto submit",
    ],
    enumOptions: [
      {
        value: "timed",
        label: "Timed countdown + switch",
        description: "Submit after Smart Turn pause countdown or on context switch",
      },
      {
        value: "switchOnly",
        label: "Switch / keyword only",
        description: "Never auto-submit on pause; submit only on app switch or keyword",
      },
    ],
    getValue: (s) => s.stt.dictationAutoSubmitMode ?? "timed",
    formatValue: (s) => formatAutoSubmitMode(s.stt.dictationAutoSubmitMode),
    applySet: (s, v) => ({
      ...s,
      stt: {
        ...s.stt,
        dictationAutoSubmitMode: v as DictationAutoSubmitMode,
      },
    }),
  },
  {
    id: "voice-switch-to-submit",
    settingId: "voice-dictation-auto-submit",
    settingsPath: "stt.autoSubmitAccelerateOnSwitch",
    tab: "voice",
    tabLabel: "Voice",
    title: "Switch-to-Submit (Fire & Walk Away)",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Immediately submit dictated text in the previous app when you click or switch to another window/tab.",
    symptoms: [
      "submits when i switch windows",
      "fire and walk away",
      "switch to submit",
      "accelerate on switch",
    ],
    getValue: (s) => s.stt.autoSubmitAccelerateOnSwitch ?? true,
    formatValue: (s) => formatOnOff(s.stt.autoSubmitAccelerateOnSwitch ?? true),
    applySet: (s, v) => ({
      ...s,
      stt: { ...s.stt, autoSubmitAccelerateOnSwitch: Boolean(v) },
    }),
  },
  {
    id: "voice-auto-submit-apps",
    settingId: "voice-dictation-auto-submit",
    settingsPath: "stt.dictationAutoSubmitApps",
    tab: "voice",
    tabLabel: "Voice",
    title: "Smart Auto-Submit Allowlisted Apps",
    kind: "stringList",
    risk: "safe_apply",
    summary:
      "Apps where Smart Auto-Submit is allowed to press Enter automatically after dictation (add or remove app names like Orca, Claude, Slack, Cursor).",
    symptoms: [
      "auto submit apps",
      "stop auto submitting in",
      "allowlist auto submit",
      "enable auto submit for",
    ],
    getValue: (s) => s.stt.dictationAutoSubmitApps ?? [],
    formatValue: (s) =>
      formatListValue(s.stt.dictationAutoSubmitApps, "Built-in AI app defaults"),
    applyListChange: (s, op, item) => ({
      ...s,
      stt: {
        ...s.stt,
        dictationAutoSubmitApps: updateStringList(
          s.stt.dictationAutoSubmitApps,
          op,
          item
        ),
      },
    }),
  },
  {
    id: "voice-ask-auto-send",
    settingId: "voice-ask-auto-send",
    settingsPath: "stt.askAutoSendEnabled",
    tab: "voice",
    tabLabel: "Voice",
    title: "Smart Auto-Send (Ask Mode)",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Automatically send spoken Ask HUD questions when Smart Turn detects you finished speaking.",
    symptoms: [
      "ask mode sends too fast",
      "auto send ask",
      "smart auto send",
      "ask countdown",
    ],
    getValue: (s) => s.stt.askAutoSendEnabled ?? true,
    formatValue: (s) => formatOnOff(s.stt.askAutoSendEnabled ?? true),
    applySet: (s, v) => ({
      ...s,
      stt: { ...s.stt, askAutoSendEnabled: Boolean(v) },
    }),
  },
  {
    id: "voice-ask-send-keyword",
    settingId: "voice-ask-send-keyword",
    settingsPath: "stt.askSendKeywordEnabled",
    tab: "voice",
    tabLabel: "Voice",
    title: "Ask Mode Voice Send Keyword",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Allow saying a trigger keyword (like 'submit' or 'send') in Ask mode to submit hands-free.",
    symptoms: ["send keyword", "say submit to send", "voice keyword"],
    getValue: (s) => s.stt.askSendKeywordEnabled ?? true,
    formatValue: (s) => {
      const on = s.stt.askSendKeywordEnabled ?? true;
      const kw = s.stt.askSendKeyword?.trim();
      return on ? (kw ? `On ("${kw}")` : "On") : "Off";
    },
    applySet: (s, v) => ({
      ...s,
      stt: { ...s.stt, askSendKeywordEnabled: Boolean(v) },
    }),
  },
  {
    id: "voice-wake-word",
    settingId: "voice-wake-word",
    settingsPath: "stt.wakeWordEnabled",
    tab: "voice",
    tabLabel: "Voice",
    title: "Ask HUD Wake Word",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Say the wake word (default 'Bugle') from any app to ask Bugle directly without typing into text boxes.",
    symptoms: [
      "wake word",
      "hey bugle",
      "hotword",
      "activates when i say bugle",
    ],
    getValue: (s) => s.stt.wakeWordEnabled ?? false,
    formatValue: (s) => {
      const on = s.stt.wakeWordEnabled ?? false;
      const word = s.stt.wakeWord?.trim() || "Bugle";
      return on ? `On ("${word}")` : "Off";
    },
    applySet: (s, v) => ({
      ...s,
      stt: { ...s.stt, wakeWordEnabled: Boolean(v) },
    }),
  },
  {
    id: "voice-always-on",
    settingId: "voice-always-on",
    settingsPath: "stt.alwaysOnVoiceType",
    tab: "voice",
    tabLabel: "Voice",
    title: "Always-On Voice Type",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Speak into focused text inputs hands-free without holding a hotkey, with local standby and 1-click mute.",
    symptoms: [
      "always listening",
      "always on voice",
      "hands free dictation",
      "typing whenever i talk",
      "push to talk only",
    ],
    getValue: (s) => s.stt.alwaysOnVoiceType ?? false,
    formatValue: (s) => {
      const on = s.stt.alwaysOnVoiceType ?? false;
      return on
        ? `On (${formatAlwaysOnScope(s.stt.alwaysOnVoiceScope)})`
        : "Off";
    },
    applySet: (s, v) => ({
      ...s,
      stt: { ...s.stt, alwaysOnVoiceType: Boolean(v) },
    }),
  },
  {
    id: "voice-always-on-scope",
    settingId: "voice-always-on",
    settingsPath: "stt.alwaysOnVoiceScope",
    tab: "voice",
    tabLabel: "Voice",
    title: "Always-On Voice Scope",
    kind: "enum",
    risk: "safe_apply",
    summary:
      "Choose whether Always-On Voice arms in all editable text inputs or only in AI and coding apps.",
    symptoms: [
      "only dictate in coding apps",
      "always on scope",
      "only listen in ai apps",
    ],
    enumOptions: [
      { value: "allEditableInputs", label: "All editable text inputs" },
      { value: "aiAndCodingAppsOnly", label: "AI & coding apps only" },
    ],
    getValue: (s) => s.stt.alwaysOnVoiceScope ?? "allEditableInputs",
    formatValue: (s) => formatAlwaysOnScope(s.stt.alwaysOnVoiceScope),
    applySet: (s, v) => ({
      ...s,
      stt: { ...s.stt, alwaysOnVoiceScope: v as AlwaysOnVoiceScope },
    }),
  },
  {
    id: "voice-always-on-standby",
    settingId: "voice-always-on",
    settingsPath: "stt.alwaysOnIdleStandbySecs",
    tab: "voice",
    tabLabel: "Voice",
    title: "Always-On Idle Standby Timeout",
    kind: "number",
    risk: "safe_apply",
    summary:
      "Seconds of silence before Always-On Voice drops into low-power local standby.",
    symptoms: ["idle standby", "always on timeout", "standby seconds"],
    min: 15,
    max: 3600,
    step: 15,
    unit: "s",
    getValue: (s) => s.stt.alwaysOnIdleStandbySecs ?? 180,
    formatValue: (s) => `${s.stt.alwaysOnIdleStandbySecs ?? 180}s`,
    applySet: (s, v) => ({
      ...s,
      stt: { ...s.stt, alwaysOnIdleStandbySecs: Math.round(Number(v)) },
    }),
  },
  {
    id: "voice-noise-gate-threshold",
    settingId: "voice-noise-gate",
    settingsPath: "stt.vadThreshold",
    tab: "voice",
    tabLabel: "Voice",
    title: "Mic Noise Gate (VAD Threshold)",
    kind: "number",
    risk: "safe_apply",
    summary:
      "Background noise rejection threshold (0.005 = very sensitive for quiet voice, 0.08+ = strong fan/room noise rejection).",
    symptoms: [
      "picks up background noise",
      "fan noise",
      "cuts off my quiet voice",
      "mic too sensitive",
      "noise gate",
      "vad threshold",
    ],
    min: 0.005,
    max: 0.15,
    step: 0.005,
    getValue: (s) => s.stt.vadThreshold ?? 0.025,
    formatValue: (s) => `${(s.stt.vadThreshold ?? 0.025).toFixed(3)}`,
    applySet: (s, v) => ({
      ...s,
      stt: {
        ...s.stt,
        vadThreshold: Number(Number(v).toFixed(4)),
      },
    }),
  },
  {
    id: "voice-speak-replies",
    settingId: "voice-speak-replies",
    settingsPath: "speakAgentReplies",
    tab: "voice",
    tabLabel: "Voice",
    title: "Speak Ask HUD Replies Aloud",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Read Ask HUD and Anchor Pill answers aloud using local text-to-speech.",
    symptoms: [
      "stop talking",
      "talking back",
      "read aloud",
      "speak aloud",
      "text to speech",
      "tts",
      "spoken replies",
    ],
    getValue: (s) => s.speakAgentReplies ?? false,
    formatValue: (s) => formatOnOff(s.speakAgentReplies ?? false),
    applySet: (s, v) => ({ ...s, speakAgentReplies: Boolean(v) }),
  },
  {
    id: "voice-owner-lock",
    settingId: "voice-owner-lock",
    settingsPath: "stt.ownerVoiceLockEnabled",
    tab: "voice",
    tabLabel: "Voice",
    title: "Voice Lock (My Voiceprint)",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Use your on-device voiceprint to recognize only your voice and ignore TV, YouTube, or nearby people.",
    symptoms: [
      "voice lock",
      "voiceprint",
      "picks up other people",
      "youtube triggers dictation",
      "only my voice",
    ],
    getValue: (s) => s.stt.ownerVoiceLockEnabled ?? false,
    formatValue: (s) => formatOnOff(s.stt.ownerVoiceLockEnabled ?? false),
    applySet: (s, v) => ({
      ...s,
      stt: { ...s.stt, ownerVoiceLockEnabled: Boolean(v) },
    }),
  },
  {
    id: "voice-filler-removal",
    settingId: "voice-dictionary",
    settingsPath: "stt.removeFillerWords",
    tab: "voice",
    tabLabel: "Voice",
    title: "Remove Filler Words",
    kind: "boolean",
    risk: "safe_apply",
    summary: "Automatically strip filler words like 'um' and 'uh' from dictated text.",
    symptoms: ["remove um and uh", "filler words", "clean up ums"],
    getValue: (s) => s.stt.removeFillerWords ?? true,
    formatValue: (s) => formatOnOff(s.stt.removeFillerWords ?? true),
    applySet: (s, v) => ({
      ...s,
      stt: { ...s.stt, removeFillerWords: Boolean(v) },
    }),
  },
  {
    id: "voice-smart-polish",
    settingId: "voice-dictionary",
    settingsPath: "stt.smartPolish",
    tab: "voice",
    tabLabel: "Voice",
    title: "Smart Dictation Polish",
    kind: "boolean",
    risk: "safe_apply",
    summary: "Lightly clean up punctuation and formatting on dictated speech.",
    symptoms: ["smart polish", "clean up punctuation", "dictation formatting"],
    getValue: (s) => s.stt.smartPolish ?? false,
    formatValue: (s) => formatOnOff(s.stt.smartPolish ?? false),
    applySet: (s, v) => ({
      ...s,
      stt: { ...s.stt, smartPolish: Boolean(v) },
    }),
  },
  {
    id: "voice-dictionary-words",
    settingId: "voice-dictionary",
    settingsPath: "stt.customVocabulary",
    tab: "voice",
    tabLabel: "Voice",
    title: "Personal Dictionary Terms",
    kind: "stringList",
    risk: "safe_apply",
    summary:
      "Custom vocabulary words, names, or technical terms to bias local speech recognition toward.",
    symptoms: [
      "mishears my word",
      "add word to dictionary",
      "custom vocabulary",
      "personal dictionary",
    ],
    getValue: (s) => s.stt.customVocabulary ?? [],
    formatValue: (s) => formatListValue(s.stt.customVocabulary, "Empty"),
    applyListChange: (s, op, item) => ({
      ...s,
      stt: {
        ...s.stt,
        customVocabulary: updateStringList(s.stt.customVocabulary, op, item),
      },
    }),
  },
  {
    id: "voice-auto-next-mode",
    settingId: "voice-auto-next-mode",
    settingsPath: "attentionAutoNextMode",
    tab: "voice",
    tabLabel: "Voice",
    title: "Auto-Next After Submit",
    kind: "enum",
    risk: "safe_apply",
    summary:
      "Choose whether Auto-next jumps only to tabs needing input (approvals/errors/questions) or also to completed Ready tabs.",
    symptoms: [
      "auto next",
      "jump to next tab",
      "skip ready tabs",
      "attention queue auto next",
    ],
    enumOptions: [
      { value: "needsInput", label: "Needs input only" },
      { value: "allWaiting", label: "All waiting tabs (including Ready)" },
    ],
    getValue: (s) => s.attentionAutoNextMode ?? "needsInput",
    formatValue: (s) => formatAutoNextMode(s.attentionAutoNextMode),
    applySet: (s, v) => ({
      ...s,
      attentionAutoNextMode: v as AttentionAutoNextMode,
    }),
  },
  {
    id: "voice-app-routing-mode",
    settingId: "voice-app-routing",
    settingsPath: "voiceAppRouting.mode",
    tab: "voice",
    tabLabel: "Voice",
    title: "Per-App Voice Routing Mode",
    kind: "enum",
    risk: "safe_apply",
    summary:
      "Control whether Voice defaults to typing in coding apps, all apps, or only explicitly selected apps.",
    symptoms: ["per app voice routing", "type vs ask mode", "voice routing"],
    enumOptions: [
      { value: "codingApps", label: "Coding apps" },
      { value: "allApps", label: "All apps" },
      { value: "selectedAppsOnly", label: "Selected apps only" },
    ],
    getValue: (s) => s.voiceAppRouting?.mode ?? "codingApps",
    formatValue: (s) => formatVoiceRoutingMode(s.voiceAppRouting?.mode),
    applySet: (s, v) => ({
      ...s,
      voiceAppRouting: {
        ...DEFAULT_VOICE_ROUTING,
        ...(s.voiceAppRouting ?? {}),
        mode: v as VoiceRoutingMode,
      },
    }),
  },
  {
    id: "voice-app-style-default",
    settingId: "voice-app-style",
    settingsPath: "voiceAppRouting.defaultStyle",
    tab: "voice",
    tabLabel: "Voice",
    title: "Default Dictation Style Preset",
    kind: "enum",
    risk: "safe_apply",
    summary:
      "Choose how Bugle formats dictated text by default: Auto (per app category), Casual (chat), Structured (email/docs), or Code-Literal (IDEs/terminals).",
    symptoms: [
      "dictation style",
      "tone preset",
      "casual style",
      "structured style",
      "code literal style",
      "slack formatting",
      "email formatting",
      "turn off style formatting",
      "disable dictation style",
      "pure dictation",
      "raw dictation",
    ],
    enumOptions: [
      { value: "auto", label: "Auto (per app)" },
      { value: "off", label: "Off (Pure dictation)" },
      { value: "casual", label: "Casual" },
      { value: "structured", label: "Structured" },
      { value: "codeLiteral", label: "Code-Literal" },
    ],
    getValue: (s) => s.voiceAppRouting?.defaultStyle ?? "auto",
    formatValue: (s) =>
      formatDictationStylePreset(s.voiceAppRouting?.defaultStyle),
    applySet: (s, v) => ({
      ...s,
      voiceAppRouting: {
        ...DEFAULT_VOICE_ROUTING,
        ...(s.voiceAppRouting ?? {}),
        defaultStyle: v as DictationStylePreset,
      },
    }),
  },

  // ── Dashcam, Anchor Pill & HUD Layout ────────────────────────────────────────
  {
    id: "anchor-pill-enabled",
    settingId: "anchor-pill-enabled",
    settingsPath: "anchorPill.enabled",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "On-page Anchor Pill",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Show the floating pill on active windows and highlighted text for instant explanations.",
    symptoms: [
      "floating pill",
      "floating bubble",
      "popup pill",
      "anchor pill",
      "annoying floating button",
      "highlight popup",
    ],
    getValue: (s) => s.anchorPill?.enabled ?? true,
    formatValue: (s) => formatOnOff(s.anchorPill?.enabled ?? true),
    applySet: (s, v) => ({
      ...s,
      anchorPill: {
        ...DEFAULT_ANCHOR_PILL,
        ...(s.anchorPill ?? {}),
        enabled: Boolean(v),
      },
    }),
  },
  {
    id: "anchor-pill-highlight",
    settingId: "anchor-pill-enabled",
    settingsPath: "anchorPill.highlightToAsk",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Highlight-to-Ask Pill",
    kind: "boolean",
    risk: "safe_apply",
    summary: "Pop up the Anchor Pill when you highlight text in another app.",
    symptoms: [
      "pops up when i select text",
      "highlight to ask",
      "selection popup",
    ],
    getValue: (s) => s.anchorPill?.highlightToAsk ?? true,
    formatValue: (s) => formatOnOff(s.anchorPill?.highlightToAsk ?? true),
    applySet: (s, v) => ({
      ...s,
      anchorPill: {
        ...DEFAULT_ANCHOR_PILL,
        ...(s.anchorPill ?? {}),
        highlightToAsk: Boolean(v),
      },
    }),
  },
  {
    id: "anchor-pill-ambient",
    settingId: "anchor-pill-enabled",
    settingsPath: "anchorPill.ambientPill",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Ambient Anchor Pill",
    kind: "boolean",
    risk: "safe_apply",
    summary: "Show a quiet ambient pill when dwelling on windows without highlighting text.",
    symptoms: ["ambient pill", "pill appears on windows"],
    getValue: (s) => s.anchorPill?.ambientPill ?? true,
    formatValue: (s) => formatOnOff(s.anchorPill?.ambientPill ?? true),
    applySet: (s, v) => ({
      ...s,
      anchorPill: {
        ...DEFAULT_ANCHOR_PILL,
        ...(s.anchorPill ?? {}),
        ambientPill: Boolean(v),
      },
    }),
  },
  {
    id: "hud-window-size",
    settingId: "hud-window-size",
    settingsPath: "hudWindowSize",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "HUD Window Size",
    kind: "enum",
    risk: "safe_apply",
    summary: "Default expanded window size preset for the main Bugle HUD.",
    symptoms: [
      "make hud bigger",
      "make hud smaller",
      "window size",
      "hud too big",
      "hud too small",
      "compact mode",
    ],
    enumOptions: [
      { value: "compact", label: "Compact" },
      { value: "standard", label: "Standard" },
      { value: "large", label: "Large" },
      { value: "extraLarge", label: "Extra Large" },
    ],
    getValue: (s) => s.hudWindowSize ?? "standard",
    formatValue: (s) => formatHudWindowSize(s.hudWindowSize),
    applySet: (s, v) => ({
      ...s,
      hudWindowSize: v as HudWindowSizePreset,
    }),
  },
  {
    id: "dashcam-enabled",
    settingId: "dashcam-enabled",
    settingsPath: "dashcam.enabled",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Always-On Screen & Context History (Dashcam)",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Continuously index local screen changes and window activity so you can ask what you saw earlier.",
    symptoms: [
      "turn off dashcam",
      "screen recording history",
      "stop capturing my screen",
      "dashcam memory",
    ],
    getValue: (s) => s.dashcam?.enabled ?? true,
    formatValue: (s) => formatOnOff(s.dashcam?.enabled ?? true),
    applySet: (s, v) => ({
      ...s,
      dashcam: {
        ...DEFAULT_DASHCAM,
        ...(s.dashcam ?? {}),
        enabled: Boolean(v),
      },
    }),
  },
  {
    id: "dashcam-auto-audio",
    settingId: "dashcam-auto-audio",
    settingsPath: "dashcam.autoSystemAudio",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Auto-Capture System Audio",
    kind: "boolean",
    risk: "confirm_first",
    summary:
      "Speech-gated local transcription of system audio (calls/videos). Note: requires acknowledging applicable call-recording laws.",
    symptoms: [
      "record system audio",
      "transcribe calls automatically",
      "auto capture audio",
      "transcribing my calls",
    ],
    getValue: (s) => s.dashcam?.autoSystemAudio ?? false,
    formatValue: (s) => formatOnOff(s.dashcam?.autoSystemAudio ?? false),
    applySet: (s, v) => ({
      ...s,
      dashcam: {
        ...DEFAULT_DASHCAM,
        ...(s.dashcam ?? {}),
        autoSystemAudio: Boolean(v),
      },
    }),
  },
  {
    id: "dashcam-ignored-apps",
    settingId: "dashcam-ignored-apps",
    settingsPath: "dashcam.ignoredAudioApps",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Ignored Audio Apps",
    kind: "stringList",
    risk: "safe_apply",
    summary:
      "Apps skipped by automatic system audio transcription (e.g. Spotify, Apple Music, Tidal, Podcasts).",
    symptoms: [
      "transcribing spotify",
      "ignore spotify",
      "ignore music",
      "skip apple music",
      "ignored audio apps",
    ],
    getValue: (s) => s.dashcam?.ignoredAudioApps ?? [],
    formatValue: (s) => formatListValue(s.dashcam?.ignoredAudioApps),
    applyListChange: (s, op, item) => ({
      ...s,
      dashcam: {
        ...DEFAULT_DASHCAM,
        ...(s.dashcam ?? {}),
        ignoredAudioApps: updateStringList(
          s.dashcam?.ignoredAudioApps,
          op,
          item
        ),
      },
    }),
  },
  {
    id: "dashcam-retention-hours",
    settingId: "dashcam-retention",
    settingsPath: "dashcam.retentionHours",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Dashcam Retention Hours",
    kind: "number",
    risk: "safe_apply",
    summary: "How many hours of local Dashcam screen history to keep (1–168 hours).",
    symptoms: ["retention hours", "how long dashcam keeps", "keep history longer"],
    min: 1,
    max: 168,
    step: 1,
    unit: "h",
    getValue: (s) => s.dashcam?.retentionHours ?? 4,
    formatValue: (s) => `${s.dashcam?.retentionHours ?? 4}h`,
    applySet: (s, v) => ({
      ...s,
      dashcam: {
        ...DEFAULT_DASHCAM,
        ...(s.dashcam ?? {}),
        retentionHours: Math.round(Number(v)),
      },
    }),
  },
  {
    id: "dashcam-max-disk-mb",
    settingId: "dashcam-retention",
    settingsPath: "dashcam.maxDiskMb",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Dashcam Max Storage (MB)",
    kind: "number",
    risk: "safe_apply",
    summary: "Maximum local disk space allowed for the Dashcam buffer (100–10000 MB).",
    symptoms: ["dashcam disk cap", "using too much disk", "storage limit"],
    min: 100,
    max: 10000,
    step: 50,
    unit: "MB",
    getValue: (s) => s.dashcam?.maxDiskMb ?? 500,
    formatValue: (s) => `${s.dashcam?.maxDiskMb ?? 500} MB`,
    applySet: (s, v) => ({
      ...s,
      dashcam: {
        ...DEFAULT_DASHCAM,
        ...(s.dashcam ?? {}),
        maxDiskMb: Math.round(Number(v)),
      },
    }),
  },

  // ── Privacy & Screen Sharing ─────────────────────────────────────────────────
  {
    id: "privacy-stealth",
    settingId: "privacy-stealth",
    settingsPath: "excludeFromCapture",
    tab: "privacy",
    tabLabel: "Privacy",
    title: "Stealth Mode (Hide from Screen Share)",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Hide the Bugle HUD, popups, Dock, and tray icon from screen sharing and screen recordings (Zoom, Meet, Loom).",
    symptoms: [
      "screen share mode",
      "hide from screen share",
      "invisible on zoom",
      "stealth mode",
      "people can see bugle on screen share",
    ],
    getValue: (s) => s.excludeFromCapture ?? false,
    formatValue: (s) => formatOnOff(s.excludeFromCapture ?? false),
    applySet: (s, v) => ({ ...s, excludeFromCapture: Boolean(v) }),
  },
  {
    id: "privacy-blocked-apps",
    settingId: "privacy-blocked-apps",
    settingsPath: "privacy.blockedApps",
    tab: "privacy",
    tabLabel: "Privacy",
    title: "Blocked Apps (Privacy Guard)",
    kind: "stringList",
    risk: "safe_apply",
    summary:
      "Apps where Bugle automatically redacts and pauses screen capture (e.g. 1Password, Bitwarden, Keychain).",
    symptoms: [
      "block app from capture",
      "privacy guard",
      "dont capture 1password",
      "redact app",
      "sensitive apps",
    ],
    getValue: (s) => s.privacy?.blockedApps ?? [],
    formatValue: (s) => formatListValue(s.privacy?.blockedApps),
    applyListChange: (s, op, item) => ({
      ...s,
      privacy: {
        ...s.privacy,
        blockedApps: updateStringList(s.privacy?.blockedApps, op, item),
      },
    }),
  },
  {
    id: "privacy-pause-incognito",
    settingId: "privacy-blocked-apps",
    settingsPath: "privacy.pauseOnIncognito",
    tab: "privacy",
    tabLabel: "Privacy",
    title: "Pause on Incognito / Private Windows",
    kind: "boolean",
    risk: "safe_apply",
    summary: "Automatically pause screen capture when viewing private or incognito browser windows.",
    symptoms: ["incognito", "private browsing", "pause in incognito"],
    getValue: (s) => s.privacy?.pauseOnIncognito ?? true,
    formatValue: (s) => formatOnOff(s.privacy?.pauseOnIncognito ?? true),
    applySet: (s, v) => ({
      ...s,
      privacy: { ...s.privacy, pauseOnIncognito: Boolean(v) },
    }),
  },

  // ── Agents & Work Context ────────────────────────────────────────────────────
  {
    id: "agents-input-context",
    settingId: "agents-input-context",
    settingsPath: "inputContextMode",
    tab: "agents",
    tabLabel: "Agents & MCP",
    title: "Automatic Post-Dictation Context Trailer",
    kind: "enum",
    risk: "safe_apply",
    summary:
      "Attach a compact HUD context trailer after dictation so coding agents know what window/app you referred to.",
    symptoms: [
      "hud context trailer",
      "appends hud context",
      "post dictation context",
    ],
    enumOptions: [
      { value: "codingApps", label: "Coding & AI apps" },
      { value: "always", label: "Always" },
      { value: "off", label: "Off" },
    ],
    getValue: (s) => s.inputContextMode ?? "codingApps",
    formatValue: (s) => formatInputContextMode(s.inputContextMode),
    applySet: (s, v) => ({
      ...s,
      inputContextMode: v as InputContextMode,
    }),
  },
  {
    id: "work-thread-reentry",
    settingId: "agents-input-context",
    settingsPath: "workContext.threadReentryCardEnabled",
    tab: "agents",
    tabLabel: "Agents & MCP",
    title: "Return Recap Cards",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Flash a compact Return Recap card in the HUD across all apps (AI & agent chats, Slack/messaging, and active PRs, docs, or code) when returning after switching to other work (~20s for chats, 2m for deep work) or jumping from the Attention Queue.",
    symptoms: [
      "return recap",
      "re-entry card",
      "catch up card",
      "thread catchup",
      "what did I ask",
      "last message",
      "where did I leave off",
    ],
    getValue: (s) => s.workContext?.threadReentryCardEnabled ?? true,
    formatValue: (s) =>
      formatOnOff(s.workContext?.threadReentryCardEnabled ?? true),
    applySet: (s, v) => ({
      ...s,
      workContext: {
        ...DEFAULT_WORK_CONTEXT,
        ...(s.workContext ?? {}),
        threadReentryCardEnabled: Boolean(v),
      },
    }),
  },
  {
    id: "work-auto-rename-threads",
    settingId: "agents-input-context",
    settingsPath: "workContext.autoRenameAgentThreads",
    tab: "agents",
    tabLabel: "Agents & MCP",
    title: "Auto-Rename Agent Threads",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Automatically replace generic or drifted Orca / Antigravity thread titles with a fresh topic summary.",
    symptoms: ["renaming my threads", "auto rename threads", "thread titles"],
    getValue: (s) => s.workContext?.autoRenameAgentThreads ?? true,
    formatValue: (s) =>
      formatOnOff(s.workContext?.autoRenameAgentThreads ?? true),
    applySet: (s, v) => ({
      ...s,
      workContext: {
        ...DEFAULT_WORK_CONTEXT,
        ...(s.workContext ?? {}),
        autoRenameAgentThreads: Boolean(v),
      },
    }),
  },
  {
    id: "work-brief-enabled",
    settingId: "agents-input-context",
    settingsPath: "workContext.workBriefEnabled",
    tab: "agents",
    tabLabel: "Agents & MCP",
    title: "Multi-Day Work Brief",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Compile a local multi-day Work Brief (Projects → Themes → Active Threads) for Ask HUD recap questions.",
    symptoms: ["work brief", "daily summary", "what am i working on"],
    getValue: (s) => s.workContext?.workBriefEnabled ?? true,
    formatValue: (s) => formatOnOff(s.workContext?.workBriefEnabled ?? true),
    applySet: (s, v) => ({
      ...s,
      workContext: {
        ...DEFAULT_WORK_CONTEXT,
        ...(s.workContext ?? {}),
        workBriefEnabled: Boolean(v),
      },
    }),
  },
  {
    id: "agents-ghost-cursor",
    settingId: "agents-ghost-cursor",
    settingsPath: "ghostCursor.enabled",
    tab: "agents",
    tabLabel: "Agents & MCP",
    title: "Ghost Cursor (Beta)",
    kind: "boolean",
    risk: "confirm_first",
    summary:
      "Enable visual cursor glide and desktop UI action assistance for supported apps.",
    symptoms: ["ghost cursor", "visual cursor", "computer use cursor"],
    getValue: (s) => s.ghostCursor?.enabled ?? false,
    formatValue: (s) => formatOnOff(s.ghostCursor?.enabled ?? false),
    applySet: (s, v) => ({
      ...s,
      ghostCursor: {
        ...DEFAULT_GHOST_CURSOR,
        ...(s.ghostCursor ?? {}),
        enabled: Boolean(v),
      },
    }),
  },
  {
    id: "agents-ghost-cursor-pacing",
    settingId: "agents-ghost-cursor",
    settingsPath: "ghostCursor.pacing",
    tab: "agents",
    tabLabel: "Agents & MCP",
    title: "Ghost Cursor Pacing",
    kind: "enum",
    risk: "safe_apply",
    summary: "Control how quickly Ghost Cursor moves and pauses before actions.",
    symptoms: ["ghost cursor speed", "ghost cursor pacing"],
    enumOptions: [
      { value: "cautious", label: "Cautious" },
      { value: "balanced", label: "Balanced" },
      { value: "fast", label: "Fast" },
    ],
    getValue: (s) => s.ghostCursor?.pacing ?? "balanced",
    formatValue: (s) => {
      const p = s.ghostCursor?.pacing ?? "balanced";
      return p.charAt(0).toUpperCase() + p.slice(1);
    },
    applySet: (s, v) => ({
      ...s,
      ghostCursor: {
        ...DEFAULT_GHOST_CURSOR,
        ...(s.ghostCursor ?? {}),
        pacing: v as GhostCursorPacing,
      },
    }),
  },
  {
    id: "agents-ghost-cursor-preview",
    settingId: "agents-ghost-cursor",
    settingsPath: "ghostCursor.previewOnly",
    tab: "agents",
    tabLabel: "Agents & MCP",
    title: "Ghost Cursor Dry-Run Preview Mode",
    kind: "boolean",
    risk: "safe_apply",
    summary: "Preview Ghost Cursor targets without actually clicking UI elements.",
    symptoms: ["ghost cursor dry run", "ghost cursor preview"],
    getValue: (s) => s.ghostCursor?.previewOnly ?? true,
    formatValue: (s) => formatOnOff(s.ghostCursor?.previewOnly ?? true),
    applySet: (s, v) => ({
      ...s,
      ghostCursor: {
        ...DEFAULT_GHOST_CURSOR,
        ...(s.ghostCursor ?? {}),
        previewOnly: Boolean(v),
      },
    }),
  },
  {
    id: "dashcam-paused",
    settingId: "dashcam-enabled",
    settingsPath: "dashcam.paused",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Pause Dashcam Capture",
    kind: "boolean",
    risk: "safe_apply",
    summary: "Temporarily pause Dashcam screen and audio buffering without disabling Dashcam.",
    symptoms: ["pause dashcam", "resume dashcam", "temporarily pause recording"],
    getValue: (s) => s.dashcam?.paused ?? false,
    formatValue: (s) => ((s.dashcam?.paused ?? false) ? "Paused" : "Active"),
    applySet: (s, v) => ({
      ...s,
      dashcam: {
        ...DEFAULT_DASHCAM,
        ...(s.dashcam ?? {}),
        paused: Boolean(v),
      },
    }),
  },
  {
    id: "anchor-pill-right-click",
    settingId: "anchor-pill-enabled",
    settingsPath: "anchorPill.rightClickToAsk",
    tab: "dashcam",
    tabLabel: "Dashcam",
    title: "Right-Click Explain Pill",
    kind: "boolean",
    risk: "safe_apply",
    summary: "Show the Explain Anchor Pill when right-clicking or Control-clicking in other apps.",
    symptoms: ["right click pill", "right click explain", "context menu pill"],
    getValue: (s) => s.anchorPill?.rightClickToAsk ?? false,
    formatValue: (s) => formatOnOff(s.anchorPill?.rightClickToAsk ?? false),
    applySet: (s, v) => ({
      ...s,
      anchorPill: {
        ...DEFAULT_ANCHOR_PILL,
        ...(s.anchorPill ?? {}),
        rightClickToAsk: Boolean(v),
      },
    }),
  },
  {
    id: "voice-auto-learn-vocab",
    settingId: "voice-dictionary",
    settingsPath: "stt.autoLearnVocabulary",
    tab: "voice",
    tabLabel: "Voice",
    title: "Auto-Learn Vocabulary",
    kind: "boolean",
    risk: "safe_apply",
    summary: "Automatically learn technical terms and names from your finalized dictations.",
    symptoms: ["auto learn vocabulary", "learn my words automatically"],
    getValue: (s) => s.stt.autoLearnVocabulary ?? true,
    formatValue: (s) => formatOnOff(s.stt.autoLearnVocabulary ?? true),
    applySet: (s, v) => ({
      ...s,
      stt: { ...s.stt, autoLearnVocabulary: Boolean(v) },
    }),
  },
  {
    id: "voice-screen-context-prompt",
    settingId: "voice-dictionary",
    settingsPath: "stt.useScreenContextPrompt",
    tab: "voice",
    tabLabel: "Voice",
    title: "Use Screen Context for Speech Accuracy",
    kind: "boolean",
    risk: "safe_apply",
    summary: "Bias local speech recognition with terms visible in your active window.",
    symptoms: ["screen context speech", "bias whisper with screen"],
    getValue: (s) => s.stt.useScreenContextPrompt ?? true,
    formatValue: (s) => formatOnOff(s.stt.useScreenContextPrompt ?? true),
    applySet: (s, v) => ({
      ...s,
      stt: { ...s.stt, useScreenContextPrompt: Boolean(v) },
    }),
  },
  {
    id: "voice-routing-type-apps",
    settingId: "voice-app-routing",
    settingsPath: "voiceAppRouting.typeApps",
    tab: "voice",
    tabLabel: "Voice",
    title: "Voice Routing — Always Type Apps",
    kind: "stringList",
    risk: "safe_apply",
    summary: "Apps where voice always live-types into the focused input.",
    symptoms: ["always type in app", "voice type apps"],
    getValue: (s) => s.voiceAppRouting?.typeApps ?? [],
    formatValue: (s) => formatListValue(s.voiceAppRouting?.typeApps),
    applyListChange: (s, op, item) => ({
      ...s,
      voiceAppRouting: {
        ...DEFAULT_VOICE_ROUTING,
        ...(s.voiceAppRouting ?? {}),
        typeApps: updateStringList(s.voiceAppRouting?.typeApps, op, item),
      },
    }),
  },
  {
    id: "voice-routing-ask-apps",
    settingId: "voice-app-routing",
    settingsPath: "voiceAppRouting.askApps",
    tab: "voice",
    tabLabel: "Voice",
    title: "Voice Routing — Always Ask HUD Apps",
    kind: "stringList",
    risk: "safe_apply",
    summary: "Apps where voice always asks Bugle HUD with screen/page context instead of typing.",
    symptoms: ["always ask hud in app", "voice ask apps"],
    getValue: (s) => s.voiceAppRouting?.askApps ?? [],
    formatValue: (s) => formatListValue(s.voiceAppRouting?.askApps),
    applyListChange: (s, op, item) => ({
      ...s,
      voiceAppRouting: {
        ...DEFAULT_VOICE_ROUTING,
        ...(s.voiceAppRouting ?? {}),
        askApps: updateStringList(s.voiceAppRouting?.askApps, op, item),
      },
    }),
  },
  {
    id: "privacy-enable-ocr",
    settingId: "privacy-blocked-apps",
    settingsPath: "enableOcr",
    tab: "privacy",
    tabLabel: "Privacy",
    title: "Local Screen OCR",
    kind: "boolean",
    risk: "safe_apply",
    summary: "Run local on-device text recognition on captured screen frames for search and context.",
    symptoms: ["screen ocr", "turn off ocr", "text recognition"],
    getValue: (s) => s.enableOcr ?? true,
    formatValue: (s) => formatOnOff(s.enableOcr ?? true),
    applySet: (s, v) => ({ ...s, enableOcr: Boolean(v) }),
  },
  {
    id: "dashcam-watching-enabled",
    settingId: "privacy-triggers",
    settingsPath: "watchingEnabled",
    tab: "privacy",
    tabLabel: "Privacy",
    title: "Proactive Screen Watching",
    kind: "boolean",
    risk: "safe_apply",
    summary: "Continuously watch screen context to evaluate proactive trigger rules.",
    symptoms: ["proactive watching", "stop watching screen", "trigger watcher"],
    getValue: (s) => s.watchingEnabled ?? false,
    formatValue: (s) => formatOnOff(s.watchingEnabled ?? false),
    applySet: (s, v) => ({ ...s, watchingEnabled: Boolean(v) }),
  },
  {
    id: "activity-log-context-switches",
    settingId: "data-timeline",
    settingsPath: "showContextSwitchesInActivityLog",
    tab: "data",
    tabLabel: "My Data",
    title: "Show Context Switches in Activity Log",
    kind: "boolean",
    risk: "safe_apply",
    summary: "Display window/click context-switch rows in the HUD Activity Log UI.",
    symptoms: ["context switches in activity log", "hide app switches in feed"],
    getValue: (s) => s.showContextSwitchesInActivityLog ?? false,
    formatValue: (s) => formatOnOff(s.showContextSwitchesInActivityLog ?? false),
    applySet: (s, v) => ({ ...s, showContextSwitchesInActivityLog: Boolean(v) }),
  },

  // ── Models, Updates & Developer ──────────────────────────────────────────────
  {
    id: "models-local-chatbot",
    settingId: "models-local-chatbot",
    settingsPath: "localChatbotEnabled",
    tab: "models",
    tabLabel: "Models & Keys",
    title: "Built-In Local AI Assistant",
    kind: "boolean",
    risk: "confirm_first",
    summary:
      "Keep the on-device local LLM worker enabled for offline Ask HUD and Anchor Pill. Turning it off frees local AI RAM to 0 MB without deleting models.",
    symptoms: [
      "using too much ram",
      "unload local ai",
      "pause local chatbot",
      "free memory",
    ],
    getValue: (s) => s.localChatbotEnabled ?? true,
    formatValue: (s) => formatOnOff(s.localChatbotEnabled ?? true),
    applySet: (s, v) => ({ ...s, localChatbotEnabled: Boolean(v) }),
  },
  {
    id: "updates-channel",
    settingId: "updates-channel",
    settingsPath: "updater.channel",
    tab: "updates",
    tabLabel: "Updates",
    title: "Release Channel",
    kind: "enum",
    risk: "confirm_first",
    summary: "Choose between Stable, Beta, or Nightly app update channels.",
    symptoms: ["beta updates", "nightly channel", "release channel"],
    enumOptions: [
      { value: "stable", label: "Stable" },
      { value: "beta", label: "Beta" },
      { value: "nightly", label: "Nightly" },
    ],
    getValue: (s) => s.updater?.channel ?? "stable",
    formatValue: (s) => {
      const ch = s.updater?.channel ?? "stable";
      return ch.charAt(0).toUpperCase() + ch.slice(1);
    },
    applySet: (s, v) => ({
      ...s,
      updater: {
        ...DEFAULT_UPDATER,
        ...(s.updater ?? {}),
        channel: v as UpdateChannel,
      },
    }),
  },
  {
    id: "dev-flight-recorder",
    settingId: "dev-flight-recorder",
    settingsPath: "devRecorder.enabled",
    tab: "developer",
    tabLabel: "Developer",
    title: "Dev Flight Recorder",
    kind: "boolean",
    risk: "safe_apply",
    summary:
      "Keep a rolling local audio buffer and diagnostic traces so flagging an issue captures a repro bundle.",
    symptoms: ["flight recorder", "debug audio logs", "repro bundle"],
    getValue: (s) => s.devRecorder?.enabled ?? false,
    formatValue: (s) => formatOnOff(s.devRecorder?.enabled ?? false),
    applySet: (s, v) => ({
      ...s,
      devRecorder: {
        ...DEFAULT_DEV_RECORDER,
        ...(s.devRecorder ?? {}),
        enabled: Boolean(v),
      },
    }),
  },

  // ── Guided / Read-Only Settings (never mutated via chat) ─────────────────────
  {
    id: "models-keys",
    settingId: "models-keys",
    tab: "models",
    tabLabel: "Models & Keys",
    title: "API Keys (OS Keychain)",
    kind: "info",
    risk: "never_via_chat",
    summary:
      "Add or manage OpenAI, Anthropic, Gemini, and Deepgram API keys securely in OS Keychain. Never edited via chat.",
    symptoms: ["api key", "openai key", "anthropic key", "gemini key", "deepgram key"],
    getValue: () => null,
    formatValue: () => "Managed securely in Settings → Models & Keys",
  },
  {
    id: "models-primary",
    settingId: "models-primary",
    tab: "models",
    tabLabel: "Models & Keys",
    title: "Primary AI Model",
    kind: "info",
    risk: "never_via_chat",
    summary:
      "Choose your main cloud, Ollama, or built-in embedded AI model for Ask HUD and Record Mode.",
    symptoms: ["switch model", "change ai model", "use claude", "use gpt", "use ollama"],
    getValue: (s) => `${s.primaryModel.provider} · ${s.primaryModel.model}`,
    formatValue: (s) => `${s.primaryModel.provider} · ${s.primaryModel.model}`,
  },
  {
    id: "voice-mic",
    settingId: "voice-mic",
    tab: "voice",
    tabLabel: "Voice",
    title: "Microphone Input Device",
    kind: "info",
    risk: "never_via_chat",
    summary:
      "Pick which physical or Bluetooth microphone (e.g. MacBook Mic, AirPods) Bugle listens to.",
    symptoms: ["wrong mic", "change microphone", "switch mic", "airpods mic"],
    getValue: (s) => s.stt.inputDevice?.trim() || "System default",
    formatValue: (s) => s.stt.inputDevice?.trim() || "System default",
  },
  {
    id: "voice-stt-provider",
    settingId: "voice-stt-provider",
    tab: "voice",
    tabLabel: "Voice",
    title: "Speech Recognition Model & Language",
    kind: "info",
    risk: "never_via_chat",
    summary:
      "Switch speech recognition language (English / Multilingual) or download local Whisper / Parakeet / Deepgram models.",
    symptoms: ["whisper model", "parakeet", "speech language", "spanish", "mandarin", "multilingual"],
    getValue: (s) => `${s.stt.provider} · ${s.stt.model} (${s.stt.language})`,
    formatValue: (s) => `${s.stt.provider} · ${s.stt.model} (${s.stt.language})`,
  },
  {
    id: "shortcuts-global",
    settingId: "shortcuts-global",
    tab: "shortcuts",
    tabLabel: "Shortcuts",
    title: "Global Keyboard Shortcuts",
    kind: "info",
    risk: "never_via_chat",
    summary:
      "Record custom global hotkeys for Voice Type, Capture & Ask, Stealth Mode, Toggle HUD, and Flag Issue.",
    symptoms: ["change hotkey", "keyboard shortcut", "rebind option space", "keybinding"],
    getValue: (s) =>
      `Voice: ${s.hotkeys.pushToTalk}, Ask: ${s.hotkeys.captureAndAsk}, HUD: ${s.hotkeys.toggleHud}`,
    formatValue: (s) =>
      `Voice: ${s.hotkeys.pushToTalk} · Ask: ${s.hotkeys.captureAndAsk}`,
  },
  {
    id: "data-storage",
    settingId: "data-storage",
    tab: "data",
    tabLabel: "My Data",
    title: "Local Data Stores & Storage Control",
    kind: "info",
    risk: "never_via_chat",
    summary:
      "Inspect disk usage and selectively clear Dashcam history, Activity Log, Voice Dataset, or corrections. Destructive deletions are only done in Settings → My Data.",
    symptoms: ["delete my data", "clear history", "wipe dashcam", "how much storage"],
    getValue: () => null,
    formatValue: () => "Managed in Settings → My Data",
  },
  {
    id: "privacy-permissions",
    settingId: "privacy-permissions",
    tab: "privacy",
    tabLabel: "Privacy",
    title: "OS Permissions",
    kind: "info",
    risk: "never_via_chat",
    summary:
      "Check and grant macOS Microphone, Accessibility, and Screen Recording permissions.",
    symptoms: ["accessibility permission", "screen recording permission", "mic permission"],
    getValue: () => null,
    formatValue: () => "Managed in Settings → Privacy",
  },
  {
    id: "agents-mcp",
    settingId: "agents-mcp",
    tab: "agents",
    tabLabel: "Agents & MCP",
    title: "Coding Agent Integrations (MCP + Auto-Rule)",
    kind: "info",
    risk: "never_via_chat",
    summary:
      "Connect Bugle's local MCP server and auto-context rules to Antigravity, Claude Code, Codex, or Cursor.",
    symptoms: ["connect claude code", "setup mcp", "connect cursor", "antigravity mcp"],
    getValue: (s) => (s.mcpEnabled ? `MCP On (port ${s.mcpPort})` : "MCP Off"),
    formatValue: (s) => (s.mcpEnabled ? `MCP On (port ${s.mcpPort})` : "MCP Off"),
  },
  {
    id: "dev-personal-lora",
    settingId: "dev-personal-lora",
    tab: "developer",
    tabLabel: "Developer",
    title: "Personal Voice Model (LoRA Fine-Tuning)",
    kind: "info",
    risk: "never_via_chat",
    summary:
      "Train and benchmark a personalized on-device speech adapter on your own verified voice clips.",
    symptoms: ["train my voice model", "personal lora", "fine tune whisper", "parakeet audit"],
    getValue: () => null,
    formatValue: () => "Managed in Settings → Developer",
  },
];

/**
 * Curated list of capabilities Bugle does NOT currently support so the assistant
 * gives honest, helpful answers instead of hallucinating non-existent settings.
 */
export const UNSUPPORTED_CAPABILITIES: UnsupportedCapabilityNote[] = [
  {
    id: "cloud-sync",
    topic: "Cloud sync across devices",
    keywords: [
      "cloud sync",
      "sync across devices",
      "sync between macs",
      "icloud sync",
      "sync settings",
      "multi device sync",
    ],
    answer:
      `${BRAND.name} is 100% local-first and does **not** currently support automatic cloud sync of settings, Dashcam memory, or transcripts across devices. All data stays on this machine.`,
    closestSettingIds: ["data-storage"],
  },
  {
    id: "mobile-app",
    topic: "iOS / Android mobile app",
    keywords: [
      "ios app",
      "iphone app",
      "android app",
      "mobile app",
      "ipad app",
      "on my phone",
    ],
    answer:
      `${BRAND.name} currently runs on desktop only (macOS, Linux, and Windows) and does **not** have an iOS or Android mobile app yet.`,
    closestSettingIds: ["updates-channel"],
  },
  {
    id: "custom-themes",
    topic: "Light mode & custom UI themes",
    keywords: [
      "light mode",
      "light theme",
      "custom theme",
      "change font",
      "change color",
      "custom colors",
    ],
    answer:
      `${BRAND.name} currently uses a dark HUD theme and does **not** support light mode or custom color themes yet. You can adjust the expanded **HUD Window Size** preset if you want a more compact or larger layout.`,
    closestSettingIds: ["hud-window-size"],
  },
  {
    id: "auto-send-email-slack",
    topic: "Sending emails or Slack messages autonomously in the background",
    keywords: [
      "send emails automatically",
      "auto reply to slack",
      "auto respond to emails",
      "schedule emails",
    ],
    answer:
      `${BRAND.name} does **not** autonomously send emails or reply to Slack threads in the background. You can dictate into Slack/email directly (and optionally configure per-app **Smart Auto-Submit** allowlists or **Ask HUD** drafting).`,
    closestSettingIds: ["voice-dictation-auto-submit", "voice-app-routing"],
  },
  {
    id: "webcam-video-recording",
    topic: "Webcam or full-motion MP4 screen video recording",
    keywords: [
      "record webcam",
      "webcam recording",
      "record mp4",
      "record video",
      "export video",
    ],
    answer:
      `${BRAND.name} does **not** record webcam footage or continuous full-motion MP4 video. **Dashcam** captures lightweight change-driven screen snapshots plus local audio transcripts to keep disk and CPU usage low.`,
    closestSettingIds: ["dashcam-enabled", "dashcam-retention"],
  },
];

const CAPABILITY_BY_ID = new Map<string, SettingsCapability>(
  SETTINGS_CAPABILITIES.map((c) => [c.id, c])
);

/**
 * Explicit accounting of AppSettings fields that are intentionally NOT mutated
 * via chat (internal/runtime state, complex rule arrays, security hashes, model
 * pickers, or OS-level pickers).
 *
 * Enforced by `ipc_contract_tests::app_settings_fields_are_accounted_for_in_settings_assistant_registry`:
 * whenever a new field is added to Rust `AppSettings`, CI requires registering it either
 * as a capability (`settingsPath`) in `SETTINGS_CAPABILITIES` OR here with a clear reason.
 */
export const NON_CHAT_SETTINGS_PATHS: Readonly<Record<string, string>> = {
  // Internal / runtime / migration metadata
  settingsVersion: "internal_migration_version",
  lastHudMode: "runtime_ui_state",
  onboardingCompleted: "runtime_onboarding_state",
  clickThrough: "hotkey_window_state",
  watchIntervalMs: "advanced_polling_interval",
  activePresetId: "prompt_bar_selector",
  presets: "complex_prompt_presets_array",
  triggerRules: "complex_regex_trigger_rules",
  // Models, target routing & security-pinned extensions
  primaryModel: "guided_settings_models_primary",
  watcherModel: "guided_settings_models_watcher",
  useWatcherModel: "guided_settings_models_watcher",
  activeTarget: "complex_agent_target_config",
  hotkeys: "guided_os_shortcut_recorder",
  mcpPort: "guided_mcp_server_config",
  mcpEnabled: "guided_mcp_server_config",
  enabledTools: "security_approved_extensions",
  approvedToolHashes: "security_sha256_fingerprints",
  enabledAdapters: "security_approved_extensions",
  approvedAdapterHashes: "security_sha256_fingerprints",
  disabledAdapters: "guided_adapters_settings",
  attentionAutoNextDisabledApps: "per_app_banner_opt_out",
  "voiceAppRouting.appStyles": "per_app_style_map_editor",
  account: "oauth_account_profile",
  traceSharing: "opt_in_account_gated_export",
  // Nested stt fields handled via dedicated pickers / advanced controls
  "stt.provider": "guided_stt_provider_picker",
  "stt.model": "guided_stt_model_downloader",
  "stt.streamingModel": "guided_stt_model_downloader",
  "stt.baseUrl": "guided_stt_provider_endpoint",
  "stt.whisperBinPath": "local_filesystem_path",
  "stt.whisperModelPath": "local_filesystem_path",
  "stt.language": "guided_stt_language_picker",
  "stt.inputDevice": "guided_os_audio_device_picker",
  "stt.enableVad": "advanced_audio_pipeline",
  "stt.finalPassBeamSize": "advanced_whisper_decoder_tuning",
  "stt.callMicDefaultOn": "record_mode_toggle",
  "stt.wakeWord": "guided_wake_word_editor",
  "stt.askSendKeyword": "guided_send_keyword_editor",
  "stt.ownerVoiceLockStrictManual": "guided_voice_lock_settings",
  "stt.ownerVoiceLockThreshold": "guided_voice_lock_calibration",
  "stt.dataCollection": "guided_local_training_dataset",
  // Nested dashcam / anchorPill / privacy / devRecorder / updater / workContext / ghostCursor fields
  "dashcam.recordingConsentAcknowledged": "legal_consent_modal_only",
  "dashcam.recordingConsentAcknowledgedAt": "legal_consent_audit_timestamp",
  "dashcam.textRetentionDays": "advanced_dashcam_retention",
  "dashcam.clipsDir": "local_filesystem_path",
  "anchorPill.dwellMs": "advanced_anchor_pill_timing",
  "anchorPill.preAnswer": "guided_anchor_pill_settings",
  "anchorPill.localModel": "guided_local_model_selector",
  "privacy.blockedUrlPatterns": "guided_privacy_url_patterns",
  "devRecorder.clipRetentionMins": "developer_debug_tuning",
  "devRecorder.maxClipStorageMb": "developer_debug_tuning",
  "devRecorder.voiceFlagPhrases": "developer_debug_tuning",
  "devRecorder.flagAudioChimes": "developer_debug_tuning",
  "updater.autoCheck": "guided_updater_settings",
  "updater.checkIntervalHours": "guided_updater_settings",
  "updater.customEndpoint": "security_updater_endpoint",
  "workContext.reentryAwayMins": "advanced_reentry_timing",
  "workContext.projectAliases": "complex_project_aliases_array",
  "ghostCursor.allowlistOnly": "security_ghost_cursor_guardrail",
  "ghostCursor.allowedApps": "security_ghost_cursor_allowlist",
};

/**
 * Returns ALL capabilities known to Bugle: explicit typed capabilities PLUS
 * auto-synthesized guided entries for every `SETTINGS_SEARCH_INDEX` entry not yet
 * explicitly registered. Adding a new card to `SETTINGS_SEARCH_INDEX` automatically
 * makes it discoverable and deep-linkable in conversational settings chat.
 */
export function getAllSettingsCapabilities(): SettingsCapability[] {
  const coveredSettingIds = new Set<string>(
    SETTINGS_CAPABILITIES.map((c) => c.settingId)
  );
  const autoEntries: SettingsCapability[] = SETTINGS_SEARCH_INDEX.filter(
    (entry) => !coveredSettingIds.has(entry.id)
  ).map((entry) => ({
    id: entry.id,
    settingId: entry.id,
    tab: entry.tab,
    tabLabel: entry.tabLabel,
    title: entry.title,
    kind: "info",
    risk: "never_via_chat",
    summary: entry.description,
    // Keep only multi-word phrases/titles as symptoms so generic single-word
    // search keywords (e.g. "recording", "screen", "audio") never hijack normal Q&A.
    symptoms: [
      entry.title.toLowerCase(),
      ...entry.keywords
        .map((k) => k.toLowerCase())
        .filter((k) => k.includes(" ") || k.includes("-")),
    ],
    getValue: () => null,
    formatValue: () => `Managed in Settings → ${entry.tabLabel}`,
  }));
  return [...SETTINGS_CAPABILITIES, ...autoEntries];
}

const SENSITIVE_FIELD_RE =
  /(secret|token|key|password|passwd|auth|credential|hash|email|endpoint|url|path|dir|cookie)/i;

/**
 * Runtime safety net: inspects live `AppSettings` for any brand-new primitive
 * field not yet registered in `SETTINGS_CAPABILITIES` or `NON_CHAT_SETTINGS_PATHS`
 * (strictly excluding sensitive/secret/path-like field names) so the assistant can
 * still report accurate live state if a feature ships before its capability entry.
 */
export function collectUncoveredSettingsSnapshot(
  settings: AppSettings | null
): Record<string, boolean | number | string> {
  if (!settings) return {};
  const coveredPaths = new Set<string>(
    SETTINGS_CAPABILITIES.map((c) => c.settingsPath).filter((p): p is string =>
      Boolean(p)
    )
  );
  const accounted = new Set<string>([
    ...coveredPaths,
    ...Object.keys(NON_CHAT_SETTINGS_PATHS),
  ]);
  const detected: Record<string, boolean | number | string> = {};

  const recordIfSafe = (path: string, value: unknown) => {
    if (accounted.has(path) || SENSITIVE_FIELD_RE.test(path)) return;
    if (typeof value === "boolean" || typeof value === "number") {
      detected[path] = value;
    } else if (typeof value === "string" && value.length <= 64) {
      detected[path] = value;
    }
  };

  for (const [key, value] of Object.entries(settings)) {
    if (accounted.has(key) || SENSITIVE_FIELD_RE.test(key)) continue;
    if (value && typeof value === "object" && !Array.isArray(value)) {
      for (const [subKey, subVal] of Object.entries(
        value as Record<string, unknown>
      )) {
        recordIfSafe(`${key}.${subKey}`, subVal);
      }
    } else {
      recordIfSafe(key, value);
    }
  }
  return detected;
}

export function getSettingsCapability(id: string): SettingsCapability | null {
  return CAPABILITY_BY_ID.get(id) ?? null;
}

/**
 * Validates and applies a proposed list of typed settings patch operations.
 * Rejects unknown IDs, `never_via_chat` secrets/destructive settings, out-of-range
 * numbers, invalid enum values, and skips no-op updates.
 */
export function validateAndApplySettingsPatch(
  settings: AppSettings,
  ops: SettingsPatchOp[]
): ValidatedSettingsPatch {
  let working = settings;
  const diffs: SettingsPatchDiff[] = [];
  const skipped: string[] = [];
  const rejected: string[] = [];
  let requiresConfirm = false;

  for (const op of ops) {
    const cap = CAPABILITY_BY_ID.get(op.capabilityId);
    if (!cap) {
      rejected.push(`Unknown setting "${op.capabilityId}"`);
      continue;
    }
    if (cap.risk === "never_via_chat" || cap.kind === "info") {
      rejected.push(`"${cap.title}" cannot be changed via chat (open Settings instead)`);
      continue;
    }

    const beforeLabel = cap.formatValue(working);

    if (cap.kind === "boolean") {
      if (op.op !== "set" || typeof op.value !== "boolean" || !cap.applySet) {
        rejected.push(`"${cap.title}" requires a true/false value`);
        continue;
      }
      const cur = cap.getValue(working);
      if (cur === op.value) {
        skipped.push(`${cap.title} is already ${op.value ? "On" : "Off"}`);
        continue;
      }
      const next = cap.applySet(working, op.value);
      const afterLabel = cap.formatValue(next);
      working = next;
      if (cap.risk === "confirm_first") requiresConfirm = true;
      diffs.push({
        capabilityId: cap.id,
        settingId: cap.settingId,
        tab: cap.tab,
        tabLabel: cap.tabLabel,
        title: cap.title,
        op: "set",
        value: op.value,
        beforeLabel,
        afterLabel,
        risk: cap.risk,
        reason: op.reason,
      });
      continue;
    }

    if (cap.kind === "enum") {
      if (op.op !== "set" || typeof op.value !== "string" || !cap.applySet) {
        rejected.push(`"${cap.title}" requires a valid option string`);
        continue;
      }
      const allowed = cap.enumOptions ?? [];
      if (!allowed.some((opt) => opt.value === op.value)) {
        rejected.push(
          `"${op.value}" is not a valid option for ${cap.title} (${allowed
            .map((o) => o.value)
            .join(", ")})`
        );
        continue;
      }
      if (cap.getValue(working) === op.value) {
        skipped.push(`${cap.title} is already set to ${beforeLabel}`);
        continue;
      }
      const next = cap.applySet(working, op.value);
      const afterLabel = cap.formatValue(next);
      working = next;
      if (cap.risk === "confirm_first") requiresConfirm = true;
      diffs.push({
        capabilityId: cap.id,
        settingId: cap.settingId,
        tab: cap.tab,
        tabLabel: cap.tabLabel,
        title: cap.title,
        op: "set",
        value: op.value,
        beforeLabel,
        afterLabel,
        risk: cap.risk,
        reason: op.reason,
      });
      continue;
    }

    if (cap.kind === "number") {
      const numeric =
        typeof op.value === "number" ? op.value : Number(op.value);
      if (op.op !== "set" || !Number.isFinite(numeric) || !cap.applySet) {
        rejected.push(`"${cap.title}" requires a valid number`);
        continue;
      }
      if (
        (typeof cap.min === "number" && numeric < cap.min) ||
        (typeof cap.max === "number" && numeric > cap.max)
      ) {
        rejected.push(
          `"${cap.title}" value ${numeric} is outside allowed range (${cap.min}–${cap.max})`
        );
        continue;
      }
      const cur = cap.getValue(working);
      if (typeof cur === "number" && Math.abs(cur - numeric) < 1e-6) {
        skipped.push(`${cap.title} is already ${beforeLabel}`);
        continue;
      }
      const next = cap.applySet(working, numeric);
      const afterLabel = cap.formatValue(next);
      working = next;
      if (cap.risk === "confirm_first") requiresConfirm = true;
      diffs.push({
        capabilityId: cap.id,
        settingId: cap.settingId,
        tab: cap.tab,
        tabLabel: cap.tabLabel,
        title: cap.title,
        op: "set",
        value: numeric,
        beforeLabel,
        afterLabel,
        risk: cap.risk,
        reason: op.reason,
      });
      continue;
    }

    if (cap.kind === "stringList") {
      if (
        (op.op !== "add" && op.op !== "remove") ||
        typeof op.value !== "string" ||
        !op.value.trim() ||
        !cap.applyListChange
      ) {
        rejected.push(`"${cap.title}" requires an add/remove item name`);
        continue;
      }
      const item = op.value.trim();
      const curList = (cap.getValue(working) as string[] | null) ?? [];
      const exists = curList.some(
        (x) => x.trim().toLowerCase() === item.toLowerCase()
      );
      if (op.op === "add" && exists) {
        skipped.push(`"${item}" is already in ${cap.title}`);
        continue;
      }
      if (op.op === "remove" && !exists) {
        skipped.push(`"${item}" is not currently in ${cap.title}`);
        continue;
      }
      const next = cap.applyListChange(working, op.op, item);
      const afterLabel = cap.formatValue(next);
      working = next;
      if (cap.risk === "confirm_first") requiresConfirm = true;
      diffs.push({
        capabilityId: cap.id,
        settingId: cap.settingId,
        tab: cap.tab,
        tabLabel: cap.tabLabel,
        title: cap.title,
        op: op.op,
        value: item,
        beforeLabel,
        afterLabel,
        risk: cap.risk,
        reason: op.reason,
      });
    }
  }

  return {
    nextSettings: working,
    diffs,
    skipped,
    rejected,
    requiresConfirm,
  };
}

/**
 * Surgically reverts only the settings touched by `diffs` onto `currentSettings` using values
 * from `prevSettings` (and inverse list ops for string lists), preserving any unrelated user
 * changes made after the patch was applied.
 */
export function revertSettingsPatch(
  currentSettings: AppSettings,
  prevSettings: AppSettings,
  diffs: SettingsPatchDiff[]
): AppSettings {
  let working = currentSettings;
  for (let i = diffs.length - 1; i >= 0; i -= 1) {
    const diff = diffs[i];
    const cap = CAPABILITY_BY_ID.get(diff.capabilityId);
    if (!cap) continue;

    if (
      (cap.kind === "boolean" || cap.kind === "enum" || cap.kind === "number") &&
      cap.applySet
    ) {
      const prevVal = cap.getValue(prevSettings);
      if (
        typeof prevVal === "boolean" ||
        typeof prevVal === "string" ||
        typeof prevVal === "number"
      ) {
        working = cap.applySet(working, prevVal);
      }
      continue;
    }

    if (
      cap.kind === "stringList" &&
      cap.applyListChange &&
      typeof diff.value === "string" &&
      diff.value.trim()
    ) {
      const inverseOp = diff.op === "add" ? "remove" : "add";
      const trimmed = diff.value.trim();
      let restoreItem = trimmed;
      if (inverseOp === "add") {
        const prevList = (cap.getValue(prevSettings) as string[] | null) ?? [];
        const original = prevList.find(
          (x) => x.trim().toLowerCase() === trimmed.toLowerCase()
        );
        if (original) {
          restoreItem = original;
        }
      }
      working = cap.applyListChange(working, inverseOp, restoreItem);
    }
  }
  return working;
}

const COMPACT_CATALOG_CAPABILITY_LIMIT = 20;

const CATALOG_STOP_WORDS = new Set([
  "the",
  "and",
  "for",
  "with",
  "that",
  "this",
  "from",
  "have",
  "what",
  "which",
  "where",
  "when",
  "about",
  "your",
  "can",
  "does",
  "how",
  "are",
  "you",
  "bugle",
  "hud",
  "setting",
  "settings",
  "option",
  "options",
  "preference",
  "preferences",
  "change",
  "changes",
  "supported",
  "support",
]);

function resolveCapabilityClickPath(cap: {
  settingId: string;
  tab: SettingsTabKey;
  tabLabel: string;
  title: string;
}): string {
  const entry = SETTINGS_SEARCH_INDEX.find((e) => e.id === cap.settingId);
  if (entry) {
    return formatSettingClickPath(entry);
  }
  const tabLabel = SETTINGS_TAB_LABELS[cap.tab] ?? cap.tabLabel;
  return `Settings → ${tabLabel} → ${cap.title}`;
}

function serializeCapabilityForLlm(
  cap: SettingsCapability,
  settings: AppSettings | null,
  compact: boolean
): Record<string, unknown> {
  const summary =
    compact && cap.summary.length > 130
      ? `${cap.summary.slice(0, 127).trimEnd()}…`
      : cap.summary;
  const base: Record<string, unknown> = {
    id: cap.id,
    settingId: cap.settingId,
    tab: SETTINGS_TAB_LABELS[cap.tab] ?? cap.tabLabel,
    clickPath: resolveCapabilityClickPath(cap),
    title: cap.title,
    kind: cap.kind,
    editable: cap.risk !== "never_via_chat",
    current: settings ? cap.formatValue(settings) : "unknown",
    summary,
  };
  if (cap.enumOptions) {
    base.options = cap.enumOptions.map((o) => `${o.value} (${o.label})`);
  }
  if (typeof cap.min === "number" || typeof cap.max === "number") {
    base.range = `${cap.min ?? ""}..${cap.max ?? ""}${cap.unit ?? ""}`;
  }
  return base;
}

function scoreCapabilityForCatalog(
  cap: SettingsCapability,
  normQuery: string,
  queryTokens: string[],
  recentSettingIds: Set<string>
): number {
  let score = 0;
  if (recentSettingIds.has(cap.settingId) || recentSettingIds.has(cap.id)) {
    score += 45;
  }
  for (const sym of cap.symptoms) {
    if (sym.length >= 4 && normQuery.includes(sym)) {
      score += 24;
    }
  }
  const haystack = normalizeText(
    `${cap.title} ${cap.tabLabel} ${cap.summary} ${cap.symptoms.join(" ")}`
  );
  const titleNorm = normalizeText(cap.title);
  for (const tok of queryTokens) {
    if (titleNorm.includes(tok)) {
      score += 12;
    } else if (haystack.includes(tok)) {
      score += 5;
    }
  }
  return score;
}

/**
 * Builds a compact, secret-free JSON manifest of Bugle's settings, live values,
 * allowed operations, and known unsupported capabilities for grounded LLM reasoning.
 *
 * When `prompt` is provided, selects the most relevant capabilities (plus a compact
 * tab-level overview of the rest) so on-device local LLMs stay fast and accurate instead
 * of prefilling 5,000+ tokens of unrelated settings JSON.
 */
export function buildSettingsCatalogForLlm(
  settings: AppSettings | null,
  prompt?: string,
  history: SettingsAssistantTurn[] = []
): string {
  const allCaps = getAllSettingsCapabilities();
  const trimmedPrompt = prompt?.trim() ?? "";

  if (!trimmedPrompt) {
    const capabilities = allCaps.map((cap) =>
      serializeCapabilityForLlm(cap, settings, false)
    );
    const unsupported = UNSUPPORTED_CAPABILITIES.map((u) => ({
      topic: u.topic,
      note: u.answer,
      closestSettingIds: u.closestSettingIds,
    }));
    const additionalDetectedSettings = collectUncoveredSettingsSnapshot(settings);
    const payload: Record<string, unknown> = {
      appName: BRAND.name,
      capabilities,
      unsupported,
    };
    if (Object.keys(additionalDetectedSettings).length > 0) {
      payload.additionalDetectedSettings = additionalDetectedSettings;
    }
    return JSON.stringify(payload);
  }

  const combinedText = [
    trimmedPrompt,
    ...history.slice(-2).map((t) => `${t.prompt} ${t.answer}`),
  ].join(" ");
  const normQuery = normalizeText(combinedText);
  const queryTokens = Array.from(
    new Set(
      normQuery
        .split(/\s+/)
        .filter((t) => t.length >= 3 && !CATALOG_STOP_WORDS.has(t))
    )
  );
  const recentSettingIds = new Set<string>();
  for (const turn of history.slice(-2)) {
    for (const sid of turn.relatedSettingIds ?? []) {
      recentSettingIds.add(sid);
    }
  }

  const ranked = allCaps.map((cap, idx) => ({
    cap,
    idx,
    score: scoreCapabilityForCatalog(
      cap,
      normQuery,
      queryTokens,
      recentSettingIds
    ),
  }));
  ranked.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    // Prefer chat-editable capabilities first on broad overview queries so the user sees
    // actionable settings across tabs.
    const aEdit = a.cap.risk !== "never_via_chat" ? 1 : 0;
    const bEdit = b.cap.risk !== "never_via_chat" ? 1 : 0;
    if (bEdit !== aEdit) return bEdit - aEdit;
    return a.idx - b.idx;
  });

  const selected: SettingsCapability[] = [];
  const selectedIds = new Set<string>();

  // Always keep strong query matches first.
  for (const item of ranked) {
    if (selected.length >= COMPACT_CATALOG_CAPABILITY_LIMIT) break;
    if (item.score > 0) {
      selected.push(item.cap);
      selectedIds.add(item.cap.id);
    }
  }

  // Fill remaining slots evenly across tabs (editable first) for broad overview questions.
  if (selected.length < COMPACT_CATALOG_CAPABILITY_LIMIT) {
    const byTab = new Map<string, SettingsCapability[]>();
    for (const item of ranked) {
      if (selectedIds.has(item.cap.id)) continue;
      const list = byTab.get(item.cap.tabLabel) ?? [];
      list.push(item.cap);
      byTab.set(item.cap.tabLabel, list);
    }
    const tabLists = Array.from(byTab.values());
    let round = 0;
    while (selected.length < COMPACT_CATALOG_CAPABILITY_LIMIT) {
      let addedAny = false;
      for (const list of tabLists) {
        const cap = list[round];
        if (!cap) continue;
        selected.push(cap);
        selectedIds.add(cap.id);
        addedAny = true;
        if (selected.length >= COMPACT_CATALOG_CAPABILITY_LIMIT) break;
      }
      if (!addedAny) break;
      round += 1;
    }
  }

  const otherSettingsByTab: Record<string, string[]> = {};
  for (const cap of allCaps) {
    if (selectedIds.has(cap.id)) continue;
    const list = otherSettingsByTab[cap.tabLabel] ?? [];
    list.push(cap.title);
    otherSettingsByTab[cap.tabLabel] = list;
  }

  const matchedUnsupported = UNSUPPORTED_CAPABILITIES.filter(
    (u) =>
      u.keywords.some((kw) => normQuery.includes(kw)) ||
      queryTokens.some((tok) => normalizeText(u.topic).includes(tok))
  );
  const unsupportedSource =
    matchedUnsupported.length > 0
      ? matchedUnsupported
      : UNSUPPORTED_CAPABILITIES.slice(0, 4);
  const unsupported = unsupportedSource.map((u) => ({
    topic: u.topic,
    note: u.answer,
    closestSettingIds: u.closestSettingIds,
  }));

  const payload: Record<string, unknown> = {
    appName: BRAND.name,
    capabilities: selected.map((cap) =>
      serializeCapabilityForLlm(cap, settings, true)
    ),
    unsupported,
  };
  if (Object.keys(otherSettingsByTab).length > 0) {
    payload.otherSettingsByTab = otherSettingsByTab;
  }
  return JSON.stringify(payload);
}

function normalizeText(text: string): string {
  return text
    .toLowerCase()
    .replace(/['’]/g, "")
    .replace(/[^a-z0-9\s-]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

const EXTERNAL_SCREEN_CONTEXT_RE =
  /\b(on (my |the )?screen|in this (file|repo|code|codebase|pr|pull request|diff|page|tab|window|terminal|doc|document|email|form|site|website|component|project|script)|on this (page|site|website|form|screen|tab)|in (my|our) (code|repo|project|react|form|site|website)|this (function|error|form|site|website|component|input|textarea|button|script|project|page|repo|pr|diff)|what am i looking at|summarize (this|the) (page|screen|article|video|call|transcript)|in (chrome|safari|firefox|arc|brave|vscode|vs code|cursor|orca|slack|zoom|figma|notion|linear|github|html|css|javascript|typescript|python|rust|react))\b/i;

const CAPABILITY_QUESTION_RE =
  /\b(can (you|bugle|the hud|this app)|does (bugle|the hud|this app) (support|have|allow|do|let)|is .* supported|do you support|what can (bugle|you) do|what settings|how do i (use|configure|customize|stop|turn|disable|enable|change|set|hide|make|ignore|block|add|remove)|can i (turn|disable|enable|change|stop|hide|ignore|block|sync|use|customize|make)|i (don'?t|do not) like|is annoying|keeps (pressing|sending|submitting|popping|appearing|talking|transcribing|listening|renaming)|stop (it|bugle|the hud|this app) from|screen share mode|presentation mode)\b/i;

const DIRECT_ACTION_RE =
  /\b(turn (off|on)|switch (off|on)|disable|enable|stop|shut off|don'?t want|do not want|configure|change (my |the )?|set up|toggle|open .*settings?|settings? (for|to)|find .*setting|hide (the )?hud|make (the )?hud|ignore .* audio|add .* to (my )?(dictionary|blocked|ignored)|remove .* from)\b/i;

const FOLLOW_UP_RE =
  /^(actually|okay|ok|yes|yeah|yep|sure|go ahead|do it|apply|undo|revert|never mind|turn it|switch it|make it|set it|change it|disable it|enable it|add |remove |what about|and also|also |instead)\b/i;

const CODE_CONFIG_FILE_RE =
  /\b(settings\.json|config\.(json|ya?ml|toml|ts|js)|tsconfig|package\.json|cargo\.toml|\.env\b|config(uration)? file|env(ironment)? var(iable)?s?)\b/i;

const GENERIC_SETTINGS_META_RE =
  /\b(what settings|which settings|supported settings|settings? (changes?|options?)|show (me )?(the |my )?(settings?|preferences?)|open (the |my )?(settings?|preferences?)|list (the |my )?(settings?|preferences?)|tell me about (the |my )?(settings?|preferences?)|about (the |my )?(settings?|preferences?)|can i (change|edit|update|configure|customize|see|view) (the |my )?(settings?|preferences?)|how do i (change|edit|update|configure|open|find) (the |my )?(settings?|preferences?))\b/i;

/**
 * Matches known unsupported feature questions locally so offline users still get
 * an honest "Not supported yet" answer.
 */
export function matchUnsupportedCapability(
  rawPrompt: string
): UnsupportedCapabilityNote | null {
  const norm = normalizeText(rawPrompt);
  for (const item of UNSUPPORTED_CAPABILITIES) {
    if (item.keywords.some((kw) => norm.includes(kw))) {
      return item;
    }
  }
  return null;
}

/**
 * Classifies whether a main-chat prompt should be handled by the conversational
 * Bugle Settings & Help assistant, while keeping a strict guard against hijacking
 * screen/code/external-app questions.
 */
export function classifySettingsAssistantPrompt(
  rawPrompt: string,
  _settings: AppSettings | null,
  activeAppName?: string | null,
  recentTurns: SettingsAssistantTurn[] = []
): SettingsIntentDecision {
  const prompt = rawPrompt.trim();
  const none: SettingsIntentDecision = {
    shouldHandle: false,
    strategy: "local_fast",
    isFollowUp: false,
    unsupportedMatch: null,
  };

  if (prompt.length < 3 || prompt.length > 360) return none;

  const norm = normalizeText(prompt);
  const brandLower = BRAND.name.toLowerCase();
  const mentionsApp =
    norm.includes("hud") ||
    norm.includes("computer hud") ||
    norm.includes("this app") ||
    (brandLower.length >= 3 && new RegExp(`\\b${brandLower}\\b`, "i").test(norm));

  // Hard guard: never hijack screen, code, or external-app questions unless the
  // user explicitly names Bugle AND asks about a Bugle setting/capability
  // (e.g. "Can Bugle stop auto-submitting in Slack?").
  const hitsExternalScreen = EXTERNAL_SCREEN_CONTEXT_RE.test(prompt);
  if (hitsExternalScreen) {
    const explicitBugleSettingAsk =
      mentionsApp &&
      /\b(setting|settings|support|can bugle|does bugle|auto.?submit|ignore|block|stealth|dashcam|anchor pill|voice|dictat|hotkey|shortcut|whisper|parakeet|wake word|mcp)\b/i.test(
        prompt
      );
    if (!explicitBugleSettingAsk) {
      return none;
    }
  }

  // Respect dynamic focused external app names (e.g. "Turn off auto-submit in Obsidian"
  // when Obsidian is focused) unless the user explicitly mentions Bugle/HUD.
  const focusedExternal = activeAppName?.trim();
  if (
    !mentionsApp &&
    focusedExternal &&
    focusedExternal.length >= 3 &&
    !isSelfAppName(focusedExternal)
  ) {
    const extNorm = normalizeText(focusedExternal);
    const extWords = extNorm.split(/\s+/).filter((w) => w.length >= 3);
    if (
      (extNorm.length >= 3 && norm.includes(extNorm)) ||
      extWords.some((w) => new RegExp(`\\b${w}\\b`, "i").test(norm))
    ) {
      return none;
    }
  }

  // Keep open-ended "why..." questions without Bugle mention routed to Ask AI.
  if (!mentionsApp && /^why\b/i.test(prompt)) {
    return none;
  }

  // Short conversational follow-up right after a recent hud-help card.
  if (recentTurns.length > 0 && FOLLOW_UP_RE.test(prompt)) {
    return {
      shouldHandle: true,
      strategy: "llm_assisted",
      isFollowUp: true,
      unsupportedMatch: matchUnsupportedCapability(prompt),
    };
  }

  // Check unsupported capability questions (requires app mention or capability question phrasing).
  const unsupportedMatch = matchUnsupportedCapability(prompt);
  if (
    unsupportedMatch &&
    (mentionsApp || CAPABILITY_QUESTION_RE.test(prompt) || prompt.includes("?"))
  ) {
    return {
      shouldHandle: true,
      strategy: "llm_assisted",
      isFollowUp: false,
      unsupportedMatch,
    };
  }

  // Check if prompt mentions any Bugle-specific concept or symptom (including
  // entries auto-synced from SETTINGS_SEARCH_INDEX).
  const allCapabilities = getAllSettingsCapabilities();
  const hasSymptomHit = allCapabilities.some((cap) =>
    cap.symptoms.some((sym) => sym.length >= 4 && norm.includes(sym))
  );

  // Explicit Bugle meta-question ("What can Bugle do?", "Does Bugle support X?",
  // "Bugle keeps popping up that bubble", "Change Bugle settings...")
  if (
    mentionsApp &&
    (prompt.includes("?") ||
      CAPABILITY_QUESTION_RE.test(prompt) ||
      DIRECT_ACTION_RE.test(prompt) ||
      hasSymptomHit ||
      /\b(settings?|preferences?|options?|feature|features|capabilities|help|customize)\b/i.test(
        prompt
      ))
  ) {
    return {
      shouldHandle: true,
      strategy: "llm_assisted",
      isFollowUp: false,
      unsupportedMatch: null,
    };
  }

  // Symptom-driven or capability-driven request about a Bugle feature without saying "Bugle".
  if (hasSymptomHit && (CAPABILITY_QUESTION_RE.test(prompt) || DIRECT_ACTION_RE.test(prompt))) {
    // Simple 1-setting direct toggle/lookup can still be fast-checked; broader symptom
    // complaints or multi-clause requests go through llm_assisted.
    const isComplex =
      /\b(and|also|instead|only|mode|except|for |in |slack|spotify|zoom|meet|more|less|bigger|smaller|higher|lower|longer|shorter|sensitive|supported|can i|does it|annoying|keeps )\b/i.test(
        prompt
      );
    return {
      shouldHandle: true,
      strategy: isComplex ? "llm_assisted" : "local_fast",
      isFollowUp: false,
      unsupportedMatch: null,
    };
  }

  // General Bugle settings/preferences meta-question without explicitly naming "Bugle"
  // (e.g. "What settings can I change?", "What settings changes are supported?",
  // "Show me the settings"). External-screen, focused-app, and code/config-file guards above
  // prevent hijacking questions about another app or code files like settings.json.
  if (!CODE_CONFIG_FILE_RE.test(prompt) && GENERIC_SETTINGS_META_RE.test(prompt)) {
    return {
      shouldHandle: true,
      strategy: "llm_assisted",
      isFollowUp: false,
      unsupportedMatch: null,
    };
  }

  return none;
}

function supportStatusBadge(status: SettingsSupportStatus): string | null {
  switch (status) {
    case "supported":
      return "**Supported**";
    case "partiallySupported":
      return "**Partially supported**";
    case "notSupported":
      return "**Not supported yet**";
    default:
      return null;
  }
}

/**
 * Renders the markdown body for a conversational Settings Assistant HudCard,
 * including support status, live answer, Before -> After change preview,
 * applied/undone confirmation, and related settings links.
 */
export function buildSettingsAssistantMarkdown(
  state: SettingsAssistantCardState,
  settings: AppSettings | null
): string {
  const lines: string[] = [];
  const badge = supportStatusBadge(state.supportStatus);
  if (badge) {
    lines.push(`${badge} — ${state.answer}`);
  } else {
    lines.push(state.answer);
  }

  if (state.diffs.length > 0) {
    lines.push("");
    if (state.applied && !state.undone) {
      lines.push("**Applied changes:**");
    } else if (state.undone) {
      lines.push("**Undone (restored previous settings):**");
    } else {
      lines.push("**Proposed changes:**");
    }
    for (const d of state.diffs) {
      const arrow = state.undone
        ? `${d.afterLabel} → **${d.beforeLabel}**`
        : `${d.beforeLabel} → **${d.afterLabel}**`;
      const clickPath = resolveCapabilityClickPath({
        settingId: d.settingId,
        tab: d.tab,
        tabLabel: d.tabLabel,
        title: d.title,
      });
      lines.push(`- **${d.title}** *(${clickPath})*: ${arrow}`);
    }
  }

  if (state.relatedSettingIds.length > 0 && state.diffs.length === 0) {
    const entries = state.relatedSettingIds
      .map((id) => SETTINGS_SEARCH_INDEX.find((e) => e.id === id))
      .filter((e): e is NonNullable<typeof e> => Boolean(e))
      .slice(0, 3);
    if (entries.length > 0) {
      lines.push("");
      lines.push("**Where to click:**");
      for (const entry of entries) {
        const cap = SETTINGS_CAPABILITIES.find(
          (c) => c.id === entry.id || c.settingId === entry.id
        );
        const cur = cap && settings ? cap.formatValue(settings) : null;
        lines.push(
          `- **${formatSettingClickPath(entry)}**${
            cur ? ` *(currently ${cur})*` : ""
          }`
        );
      }
    }
  }

  if (state.followUpHint && !state.applied) {
    lines.push("");
    lines.push(`_${state.followUpHint}_`);
  }

  return lines.join("\n");
}

/**
 * Builds interactive HudCardAction buttons for a Settings Assistant card:
 * - Apply Change(s) (or Undo once applied)
 * - Open Settings -> <Tab> deep-link
 * - Ask about my screen instead (escape hatch)
 */
export function buildSettingsAssistantActions(
  cardId: string,
  state: SettingsAssistantCardState
): HudCardAction[] {
  const actions: HudCardAction[] = [];

  if (state.diffs.length > 0) {
    if (state.applied && !state.undone) {
      actions.push({
        id: `undo-patch-${cardId}`,
        label: state.diffs.length === 1 ? "Undo Change" : "Undo Changes",
        style: "secondary",
        kind: "custom",
        payload: `hud-help:undo-patch:${cardId}`,
      });
    } else {
      actions.push({
        id: `apply-patch-${cardId}`,
        label:
          state.diffs.length === 1
            ? `Apply: ${state.diffs[0].title}`
            : `Apply ${state.diffs.length} Changes`,
        style: "primary",
        kind: "custom",
        payload: `hud-help:apply-patch:${cardId}`,
      });
    }
  }

  // Deep-link button for the primary diff or first related setting.
  const primarySettingId =
    state.diffs[0]?.settingId ?? state.relatedSettingIds[0] ?? null;
  const primaryEntry = primarySettingId
    ? SETTINGS_SEARCH_INDEX.find((e) => e.id === primarySettingId)
    : null;
  if (primaryEntry) {
    actions.push({
      id: `open-${primaryEntry.id}`,
      label: `Open Settings → ${primaryEntry.tabLabel}`,
      style: actions.length === 0 ? "primary" : "secondary",
      kind: "custom",
      payload: `hud-help:open:${primaryEntry.tab}:${primaryEntry.id}`,
    });
  }

  actions.push({
    id: "ask-screen-instead",
    label: "Ask about my screen instead",
    style: "secondary",
    kind: "custom",
    payload: `hud-help:ask-screen:${state.prompt}`,
  });

  return actions;
}

/**
 * Builds a complete HudCard for the Settings Assistant (both streaming loading state
 * and resolved state).
 */
export function buildSettingsAssistantCard(
  cardId: string,
  state: SettingsAssistantCardState,
  settings: AppSettings | null,
  status: "streaming" | "done" = "done"
): HudCard {
  const now = new Date().toISOString();
  const primaryTabLabel =
    state.diffs[0]?.tabLabel ??
    (state.relatedSettingIds[0]
      ? SETTINGS_SEARCH_INDEX.find((e) => e.id === state.relatedSettingIds[0])
          ?.tabLabel
      : null);
  const subtitleParts: string[] = [];
  if (primaryTabLabel) subtitleParts.push(`Settings → ${primaryTabLabel}`);
  if (state.modelLabel) subtitleParts.push(state.modelLabel);

  return {
    id: cardId,
    title: `${BRAND.name} Settings & Help`,
    subtitle: subtitleParts.join(" · ") || "Settings & Capabilities",
    markdown:
      status === "streaming"
        ? `Checking ${BRAND.name} settings and capabilities…`
        : buildSettingsAssistantMarkdown(state, settings),
    status,
    source: "hud-help",
    createdAt: now,
    updatedAt: now,
    actions:
      status === "streaming" ? [] : buildSettingsAssistantActions(cardId, state),
    metadata: {
      hudHelpPrompt: state.prompt,
      hudHelpSettingId:
        state.diffs[0]?.settingId ?? state.relatedSettingIds[0] ?? undefined,
      hudHelpTab: state.diffs[0]?.tab ?? undefined,
      hudHelpMatchIds: state.relatedSettingIds,
    },
  };
}

/**
 * Builds a deterministic offline fallback response when no LLM is configured
 * or reachable, covering unsupported capabilities and symptom/keyword matches.
 */
export function buildOfflineSettingsFallback(
  prompt: string,
  settings: AppSettings | null,
  unsupportedMatch: UnsupportedCapabilityNote | null
): SettingsAssistantCardState {
  if (unsupportedMatch) {
    return {
      prompt,
      supportStatus: "notSupported",
      answer: unsupportedMatch.answer,
      proposedOps: [],
      diffs: [],
      relatedSettingIds: unsupportedMatch.closestSettingIds,
      followUpHint:
        "Want to configure one of the related settings instead? Just tell me what you'd like to change.",
      modelLabel: "Built-in guide",
      applied: false,
      undone: false,
    };
  }

  const norm = normalizeText(prompt);
  // Check for "what can Bugle do" / general capabilities overview.
  if (
    /\b(what can (you|bugle) do|what settings|how do i use|help me configure|what features)\b/i.test(
      prompt
    )
  ) {
    return {
      prompt,
      supportStatus: "info",
      answer:
        `You can talk or type here to ask about your screen, Dashcam memory, or change ${BRAND.name} settings in plain English. For example, try:\n\n` +
        `- *"Turn off the floating pill"*\n` +
        `- *"Switch auto-submit to switch-only mode"*\n` +
        `- *"Ignore Spotify in Dashcam audio"*\n` +
        `- *"Turn on stealth mode for screen sharing"*\n` +
        `- *"Does ${BRAND.name} support cloud sync?"*`,
      proposedOps: [],
      diffs: [],
      relatedSettingIds: [
        "voice-dictation-auto-submit",
        "anchor-pill-enabled",
        "privacy-stealth",
      ],
      modelLabel: "Built-in guide",
      applied: false,
      undone: false,
    };
  }

  // Score all capabilities (explicit + auto-synced from SETTINGS_SEARCH_INDEX).
  const tokens = norm.split(/[\s-]+/).filter((t) => t.length >= 3);
  const scored = getAllSettingsCapabilities()
    .map((cap) => {
    let score = 0;
    for (const sym of cap.symptoms) {
      if (norm.includes(sym)) score += sym.includes(" ") ? 14 : 8;
    }
    const hay = `${cap.title} ${cap.summary} ${cap.tabLabel}`.toLowerCase();
    for (const tok of tokens) {
      if (hay.includes(tok)) score += 3;
    }
    return { cap, score };
  })
    .filter((x) => x.score >= 8)
    .sort((a, b) => b.score - a.score);

  if (scored.length === 0) {
    return {
      prompt,
      supportStatus: "info",
      answer:
        `I couldn't match that to a specific ${BRAND.name} setting offline. You can open Settings to browse all options, or configure a local/cloud AI model in **Settings → Models & Keys** for full conversational settings help.`,
      proposedOps: [],
      diffs: [],
      relatedSettingIds: ["models-primary"],
      modelLabel: "Built-in guide",
      applied: false,
      undone: false,
    };
  }

  const top = scored[0].cap;
  const proposedOps: SettingsPatchOp[] = [];
  if (top.kind === "boolean" && top.risk !== "never_via_chat") {
    if (
      /\b(turn off|switch off|disable|stop|shut off|don'?t want|do not want|mute|hide|remove)\b/i.test(
        prompt
      )
    ) {
      proposedOps.push({ capabilityId: top.id, op: "set", value: false });
    } else if (
      /\b(turn on|switch on|enable|activate|show|unmute)\b/i.test(prompt)
    ) {
      proposedOps.push({ capabilityId: top.id, op: "set", value: true });
    }
  }

  const validated =
    settings && proposedOps.length > 0
      ? validateAndApplySettingsPatch(settings, proposedOps)
      : null;

  const currentVal = settings ? top.formatValue(settings) : null;
  const clickPath = resolveCapabilityClickPath(top);
  const answer =
    `**${top.title}** *(click **${clickPath}**)*: ${top.summary}` +
    (currentVal ? ` Currently **${currentVal}**.` : "");

  return {
    prompt,
    supportStatus: "supported",
    answer,
    proposedOps,
    diffs: validated?.diffs ?? [],
    relatedSettingIds: Array.from(
      new Set(scored.slice(0, 3).map((x) => x.cap.settingId))
    ),
    modelLabel: "Built-in guide",
    applied: false,
    undone: false,
  };
}
