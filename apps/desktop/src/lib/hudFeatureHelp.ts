import { BRAND, isSelfAppName } from "./brand";
import {
  SETTINGS_SEARCH_INDEX,
  type SettingsSearchEntry,
  type SettingsTabKey,
} from "../settings/settingsIndex";
import type { AppSettings, HudCard, HudCardAction } from "../types";

export interface HudQuickToggleSpec {
  settingId: string;
  label: string;
  getCurrent: (settings: AppSettings) => boolean;
  apply: (settings: AppSettings, next: boolean) => AppSettings;
}

export interface HudFeatureHelpMatch {
  entry: SettingsSearchEntry;
  score: number;
  currentValueLabel: string | null;
  toggleSpec: HudQuickToggleSpec | null;
}

export interface HudFeatureHelpResult {
  matches: HudFeatureHelpMatch[];
  desiredToggle: boolean | null;
  card: HudCard;
}

export type ParsedHudHelpAction =
  | { kind: "open"; tab: SettingsTabKey; settingId: string }
  | { kind: "toggle"; settingId: string; nextValue: boolean }
  | { kind: "applyPatch"; cardId: string }
  | { kind: "undoPatch"; cardId: string }
  | { kind: "askScreen"; prompt: string };

const QUICK_TOGGLE_SPECS: Record<string, HudQuickToggleSpec> = {
  "voice-dictation-auto-submit": {
    settingId: "voice-dictation-auto-submit",
    label: "Smart Auto-Submit",
    getCurrent: (s) => s.stt.dictationAutoSubmitEnabled ?? true,
    apply: (s, next) => ({
      ...s,
      stt: { ...s.stt, dictationAutoSubmitEnabled: next },
    }),
  },
  "voice-ask-auto-send": {
    settingId: "voice-ask-auto-send",
    label: "Smart Auto-Send (Ask Mode)",
    getCurrent: (s) => s.stt.askAutoSendEnabled ?? true,
    apply: (s, next) => ({
      ...s,
      stt: { ...s.stt, askAutoSendEnabled: next },
    }),
  },
  "voice-ask-send-keyword": {
    settingId: "voice-ask-send-keyword",
    label: "Ask mode voice send keyword",
    getCurrent: (s) => s.stt.askSendKeywordEnabled ?? true,
    apply: (s, next) => ({
      ...s,
      stt: { ...s.stt, askSendKeywordEnabled: next },
    }),
  },
  "voice-always-on": {
    settingId: "voice-always-on",
    label: "Always-On Voice Type",
    getCurrent: (s) => s.stt.alwaysOnVoiceType ?? false,
    apply: (s, next) => ({
      ...s,
      stt: { ...s.stt, alwaysOnVoiceType: next },
    }),
  },
  "voice-speak-replies": {
    settingId: "voice-speak-replies",
    label: "Speak Ask HUD Replies Aloud",
    getCurrent: (s) => s.speakAgentReplies ?? false,
    apply: (s, next) => ({
      ...s,
      speakAgentReplies: next,
    }),
  },
  "voice-owner-lock": {
    settingId: "voice-owner-lock",
    label: "Voice Lock",
    getCurrent: (s) => s.stt.ownerVoiceLockEnabled ?? false,
    apply: (s, next) => ({
      ...s,
      stt: { ...s.stt, ownerVoiceLockEnabled: next },
    }),
  },
  "privacy-stealth": {
    settingId: "privacy-stealth",
    label: "Stealth Mode",
    getCurrent: (s) => s.excludeFromCapture ?? false,
    apply: (s, next) => ({
      ...s,
      excludeFromCapture: next,
    }),
  },
  "anchor-pill-enabled": {
    settingId: "anchor-pill-enabled",
    label: "On-page Anchor Pill",
    getCurrent: (s) => s.anchorPill?.enabled ?? true,
    apply: (s, next) => ({
      ...s,
      anchorPill: { ...(s.anchorPill ?? {}), enabled: next } as AppSettings["anchorPill"],
    }),
  },
  "dashcam-enabled": {
    settingId: "dashcam-enabled",
    label: "Always-on screen & context history",
    getCurrent: (s) => s.dashcam?.enabled ?? true,
    apply: (s, next) => ({
      ...s,
      dashcam: { ...(s.dashcam ?? {}), enabled: next } as AppSettings["dashcam"],
    }),
  },
  "dashcam-auto-audio": {
    settingId: "dashcam-auto-audio",
    label: "Auto-capture system audio",
    getCurrent: (s) => s.dashcam?.autoSystemAudio ?? false,
    apply: (s, next) => ({
      ...s,
      dashcam: {
        ...(s.dashcam ?? {}),
        autoSystemAudio: next,
      } as AppSettings["dashcam"],
    }),
  },
  "dev-flight-recorder": {
    settingId: "dev-flight-recorder",
    label: "Dev Flight Recorder",
    getCurrent: (s) => s.devRecorder?.enabled ?? false,
    apply: (s, next) => ({
      ...s,
      devRecorder: { ...(s.devRecorder ?? {}), enabled: next } as AppSettings["devRecorder"],
    }),
  },
};

export function getHudQuickToggleSpec(settingId: string): HudQuickToggleSpec | null {
  return QUICK_TOGGLE_SPECS[settingId] ?? null;
}

const EXTRA_PHRASE_BOOSTS: Record<string, string[]> = {
  "voice-dictation-auto-submit": [
    "auto submit",
    "auto-submit",
    "autosubmit",
    "auto submission",
    "auto-submission",
    "auto submitting",
    "auto-submitting",
    "auto cement",
    "switch to submit",
    "switch-to-submit",
    "smart turn",
    "press enter automatically",
    "auto pressing enter",
    "sending automatically",
    "auto send in",
  ],
  "voice-ask-auto-send": [
    "auto send",
    "auto-send",
    "autosend",
    "ask auto send",
    "smart auto send",
    "countdown",
  ],
  "voice-always-on": [
    "always on",
    "always-on",
    "hands free",
    "hands-free",
    "listening automatically",
    "auto listen",
    "push to talk",
    "push-to-talk",
  ],
  "voice-speak-replies": [
    "read aloud",
    "speak aloud",
    "spoken replies",
    "voice replies",
    "talk back",
    "talking to me",
    "tts",
    "text to speech",
  ],
  "voice-owner-lock": [
    "voice lock",
    "voiceprint",
    "voice print",
    "my voice only",
    "ignore other voices",
    "ignore youtube",
    "enroll voice",
  ],
  "privacy-stealth": [
    "stealth mode",
    "hide from screen share",
    "screen share",
    "screenshare",
    "hide hud",
    "invisible on zoom",
  ],
  "anchor-pill-enabled": [
    "anchor pill",
    "floating pill",
    "highlight to ask",
    "ambient pill",
    "popup pill",
  ],
  "shortcuts-global": [
    "keyboard shortcut",
    "shortcuts",
    "hotkey",
    "hotkeys",
    "keybinding",
    "option space",
  ],
  "voice-mic": [
    "microphone",
    "input device",
    "change mic",
    "switch mic",
    "wrong mic",
    "airpods",
  ],
  "models-keys": [
    "api key",
    "openai key",
    "anthropic key",
    "gemini key",
    "add key",
  ],
  "models-primary": [
    "change model",
    "switch model",
    "local model",
    "cloud model",
    "ollama",
  ],
  "privacy-blocked-apps": [
    "blocked apps",
    "privacy guard",
    "ignore app",
    "sensitive apps",
    "1password",
  ],
  "hud-window-size": [
    "window size",
    "make hud bigger",
    "make hud smaller",
    "resize hud",
  ],
  "voice-dictionary": [
    "personal dictionary",
    "custom words",
    "mishearing",
    "misheard",
    "vocabulary",
    "filler words",
  ],
};

const STOP_WORDS = new Set([
  "a",
  "an",
  "the",
  "to",
  "of",
  "in",
  "on",
  "for",
  "is",
  "are",
  "do",
  "does",
  "did",
  "can",
  "could",
  "should",
  "would",
  "i",
  "my",
  "me",
  "we",
  "you",
  "it",
  "this",
  "that",
  "how",
  "where",
  "what",
  "why",
  "when",
  "please",
  "just",
  "want",
  "need",
  "like",
  "turn",
  "off",
  "on",
  "disable",
  "enable",
  "stop",
  "start",
  "change",
  "toggle",
  "switch",
  "setting",
  "settings",
  "option",
  "options",
  "feature",
  "find",
  "open",
  "configure",
  "setup",
  "set",
  "up",
  "hud",
  "app",
  "computer",
  "dont",
  "don't",
  "not",
  "no",
]);

const HELP_INTENT_RE =
  /\b(how (do|can) i|where (is|do|can)|is there a (setting|way|option)|what setting|which setting|turn (off|on)|switch (off|on)|disable|enable|stop|shut off|don'?t want|do not want|configure|change (my |the )?|set up|toggle|open .*settings?|settings? (for|to)|find .*setting|hide (the )?hud|make (the )?hud)\b/i;

const EXTERNAL_SCREEN_CONTEXT_RE =
  /\b(on (my |the )?screen|in this (file|repo|code|codebase|pr|pull request|diff|page|tab|window|terminal|doc|document|email|form|site|website|component|project|script)|on this (page|site|website|form|screen|tab)|in (my|our) (code|repo|project|react|form|site|website)|this (function|error|form|site|website|component|input|textarea|button|script|project|page|repo|pr|diff)|what am i looking at|summarize (this|the) (page|screen|article|video|call|transcript)|in (chrome|safari|firefox|arc|brave|vscode|vs code|cursor|orca|slack|zoom|figma|notion|linear|github|html|css|javascript|typescript|python|rust|react))\b/i;

function detectDesiredToggle(prompt: string): boolean | null {
  const lower = prompt.toLowerCase();
  if (
    /\b(turn off|switch off|disable|stop|shut off|don'?t want|do not want|mute|remove|hide)\b/.test(
      lower
    )
  ) {
    return false;
  }
  if (/\b(turn on|switch on|enable|activate|unmute|show)\b/.test(lower)) {
    return true;
  }
  return null;
}

function normalizePrompt(prompt: string): string {
  return prompt
    .toLowerCase()
    .replace(/['’]/g, "")
    .replace(/[^a-z0-9\s-]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function scoreEntry(
  entry: SettingsSearchEntry,
  normalizedPrompt: string,
  tokens: string[]
): number {
  let score = 0;

  const extraPhrases = EXTRA_PHRASE_BOOSTS[entry.id] ?? [];
  for (const phrase of extraPhrases) {
    if (normalizedPrompt.includes(phrase)) {
      score += phrase.includes(" ") || phrase.includes("-") ? 14 : 9;
    }
  }

  const titleLow = entry.title.toLowerCase();
  const descLow = entry.description.toLowerCase();
  const tabLow = entry.tabLabel.toLowerCase();
  const keywordSet = entry.keywords.map((k) => k.toLowerCase());

  if (normalizedPrompt.includes(titleLow)) {
    score += 18;
  }

  for (const kw of keywordSet) {
    if (kw.length >= 4 && normalizedPrompt.includes(kw)) {
      score += kw.includes(" ") || kw.includes("-") ? 10 : 6;
    }
  }

  for (const tok of tokens) {
    if (tok.length < 3 || STOP_WORDS.has(tok)) continue;
    if (keywordSet.some((k) => k === tok || k.split(/[\s-]+/).includes(tok))) {
      score += 5;
    } else if (titleLow.includes(tok)) {
      score += 4;
    } else if (descLow.includes(tok) || tabLow.includes(tok)) {
      score += 2;
    }
  }

  return score;
}

function formatCurrentValue(
  settingId: string,
  settings: AppSettings | null
): string | null {
  if (!settings) return null;
  const spec = QUICK_TOGGLE_SPECS[settingId];
  if (spec) {
    const enabled = spec.getCurrent(settings);
    if (settingId === "voice-dictation-auto-submit" && enabled) {
      const mode =
        settings.stt.dictationAutoSubmitMode === "switchOnly"
          ? "Switch / keyword only"
          : "Timed countdown + switch";
      return `On (${mode})`;
    }
    return enabled ? "On" : "Off";
  }
  if (settingId === "voice-mic") {
    return settings.stt.inputDevice?.trim() || "System default";
  }
  if (settingId === "hud-window-size") {
    return settings.hudWindowSize ?? "standard";
  }
  if (settingId === "agents-input-context") {
    const mode = settings.inputContextMode ?? "codingApps";
    return mode === "off" ? "Off" : mode === "always" ? "Always" : "Coding & AI apps";
  }
  if (settingId === "models-primary") {
    return `${settings.primaryModel.provider} · ${settings.primaryModel.model}`;
  }
  return null;
}

export function buildHudHelpCardMarkdown(
  matches: HudFeatureHelpMatch[],
  settings: AppSettings | null
): string {
  const top = matches[0];
  const lines: string[] = [];
  const current = formatCurrentValue(top.entry.id, settings);
  lines.push(
    `You can change **${top.entry.title}** in **Settings → ${top.entry.tabLabel}**.`
  );
  if (current) {
    lines.push("");
    lines.push(`- **Current state:** ${current}`);
    lines.push(`- **What it does:** ${top.entry.description}`);
  } else {
    lines.push("");
    lines.push(top.entry.description);
  }

  if (matches.length > 1) {
    lines.push("");
    lines.push("**Related settings:**");
    for (const rel of matches.slice(1, 3)) {
      const relState = formatCurrentValue(rel.entry.id, settings);
      lines.push(
        `- **Settings → ${rel.entry.tabLabel} → ${rel.entry.title}**${
          relState ? ` *(currently ${relState})*` : ""
        }`
      );
    }
  }
  return lines.join("\n");
}

export function buildHudHelpCardActions(
  top: HudFeatureHelpMatch,
  desiredToggle: boolean | null,
  originalPrompt: string,
  settings: AppSettings | null
): HudCardAction[] {
  const actions: HudCardAction[] = [
    {
      id: `open-${top.entry.id}`,
      label: `Open Settings → ${top.entry.tabLabel}`,
      style: "primary",
      kind: "custom",
      payload: `hud-help:open:${top.entry.tab}:${top.entry.id}`,
    },
  ];

  if (top.toggleSpec && settings) {
    const current = top.toggleSpec.getCurrent(settings);
    const targetNext =
      desiredToggle !== null && desiredToggle !== current ? desiredToggle : !current;
    actions.push({
      id: `toggle-${top.entry.id}`,
      label: targetNext
        ? `Turn On ${top.toggleSpec.label}`
        : `Turn Off ${top.toggleSpec.label}`,
      style: "secondary",
      kind: "custom",
      payload: `hud-help:toggle:${top.entry.id}:${targetNext ? "true" : "false"}`,
    });
  }

  actions.push({
    id: "ask-screen-instead",
    label: "Ask about my screen instead",
    style: "secondary",
    kind: "custom",
    payload: `hud-help:ask-screen:${originalPrompt}`,
  });

  return actions;
}

export function parseHudHelpActionPayload(
  payload?: string | null
): ParsedHudHelpAction | null {
  if (!payload || !payload.startsWith("hud-help:")) return null;
  if (payload.startsWith("hud-help:open:")) {
    const rest = payload.slice("hud-help:open:".length);
    const sep = rest.indexOf(":");
    if (sep <= 0) return null;
    const tab = rest.slice(0, sep) as SettingsTabKey;
    const settingId = rest.slice(sep + 1);
    return settingId ? { kind: "open", tab, settingId } : null;
  }
  if (payload.startsWith("hud-help:toggle:")) {
    const rest = payload.slice("hud-help:toggle:".length);
    const sep = rest.lastIndexOf(":");
    if (sep <= 0) return null;
    const settingId = rest.slice(0, sep);
    const val = rest.slice(sep + 1);
    if (val !== "true" && val !== "false") return null;
    return { kind: "toggle", settingId, nextValue: val === "true" };
  }
  if (payload.startsWith("hud-help:apply-patch:")) {
    const cardId = payload.slice("hud-help:apply-patch:".length).trim();
    return cardId ? { kind: "applyPatch", cardId } : null;
  }
  if (payload.startsWith("hud-help:undo-patch:")) {
    const cardId = payload.slice("hud-help:undo-patch:".length).trim();
    return cardId ? { kind: "undoPatch", cardId } : null;
  }
  if (payload.startsWith("hud-help:ask-screen:")) {
    return {
      kind: "askScreen",
      prompt: payload.slice("hud-help:ask-screen:".length),
    };
  }
  return null;
}

/**
 * Matches questions about Computer HUD's own settings/features (e.g. "how do I turn off
 * auto-submit?", "where is stealth mode?", "disable always-on voice") and returns an instant,
 * zero-latency local HUD Help card with deep-link + optional 1-click toggle actions.
 */
export function matchHudFeatureHelp(
  rawPrompt: string,
  settings: AppSettings | null,
  activeAppName?: string | null
): HudFeatureHelpResult | null {
  const prompt = rawPrompt.trim();
  if (prompt.length < 4 || prompt.length > 220) return null;
  if (EXTERNAL_SCREEN_CONTEXT_RE.test(prompt)) return null;

  const normalized = normalizePrompt(prompt);
  const brandLower = BRAND.name.toLowerCase();
  const mentionsApp =
    normalized.includes("hud") ||
    normalized.includes("computer hud") ||
    (brandLower.length >= 3 && normalized.includes(brandLower));

  // Be conservative: if the user explicitly names the currently focused external app
  // (e.g. "in Orca", "in Figma") without mentioning Computer HUD, always route to Ask AI.
  const focusedExternal = activeAppName?.trim();
  if (
    !mentionsApp &&
    focusedExternal &&
    focusedExternal.length >= 3 &&
    !isSelfAppName(focusedExternal)
  ) {
    const extNorm = normalizePrompt(focusedExternal);
    const extWords = extNorm.split(/\s+/).filter((w) => w.length >= 3);
    if (
      (extNorm.length >= 3 && normalized.includes(extNorm)) ||
      extWords.some((w) => new RegExp(`\\b${w}\\b`, "i").test(normalized))
    ) {
      return null;
    }
  }

  // Keep open-ended "why..." questions routed to Ask AI so it can inspect both the
  // screen context and live Computer HUD state instead of assuming it's a HUD setting.
  if (!mentionsApp && /^why\b/i.test(prompt)) {
    return null;
  }

  const isAppQuestion =
    mentionsApp &&
    (prompt.includes("?") || /\b(settings?|options?|shortcut|hotkey|feature)\b/i.test(prompt));
  const hasHelpIntent = HELP_INTENT_RE.test(prompt) || isAppQuestion;
  if (!hasHelpIntent) return null;

  const tokens = normalized.split(/[\s-]+/).filter(Boolean);
  const scored: HudFeatureHelpMatch[] = SETTINGS_SEARCH_INDEX.map((entry) => ({
    entry,
    score: scoreEntry(entry, normalized, tokens),
    currentValueLabel: formatCurrentValue(entry.id, settings),
    toggleSpec: QUICK_TOGGLE_SPECS[entry.id] ?? null,
  }))
    .filter((m) => m.score >= 12)
    .sort((a, b) => b.score - a.score);

  if (scored.length === 0) return null;

  const topScore = scored[0].score;
  const matches = scored.filter((m, idx) => idx === 0 || m.score >= Math.max(12, topScore * 0.55)).slice(0, 3);
  const desiredToggle = detectDesiredToggle(prompt);
  const now = new Date().toISOString();
  const cardId = `hud-help-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;

  const card: HudCard = {
    id: cardId,
    title: `${BRAND.name} Settings`,
    subtitle: `Settings → ${matches[0].entry.tabLabel}`,
    markdown: buildHudHelpCardMarkdown(matches, settings),
    status: "done",
    source: "hud-help",
    createdAt: now,
    updatedAt: now,
    actions: buildHudHelpCardActions(matches[0], desiredToggle, prompt, settings),
    metadata: {
      hudHelpSettingId: matches[0].entry.id,
      hudHelpTab: matches[0].entry.tab,
      hudHelpPrompt: prompt,
      hudHelpMatchIds: matches.map((m) => m.entry.id),
    },
  };

  return { matches, desiredToggle, card };
}
