// @vitest-environment node
import { describe, expect, it } from "vitest";
import {
  buildHudHelpCardMarkdown,
  getHudQuickToggleSpec,
  matchHudFeatureHelp,
  parseHudHelpActionPayload,
} from "../lib/hudFeatureHelp";
import type { AppSettings } from "../types";

function createTestSettings(overrides?: Partial<AppSettings>): AppSettings {
  return {
    primaryModel: {
      provider: "openAi",
      model: "gpt-4o",
      baseUrl: null,
      temperature: 0.2,
      maxTokens: 2048,
    },
    watcherModel: {
      provider: "ollama",
      model: "qwen2.5vl:7b",
      baseUrl: "http://127.0.0.1:11434",
      temperature: 0.1,
      maxTokens: 512,
    },
    useWatcherModel: false,
    stt: {
      provider: "localWhisper",
      model: "base.en",
      language: "en",
      inputDevice: "MacBook Pro Microphone",
      enableVad: false,
      vadThreshold: 0.028,
      dictationAutoSubmitEnabled: true,
      dictationAutoSubmitMode: "timed",
      askAutoSendEnabled: true,
      askSendKeywordEnabled: true,
      alwaysOnVoiceType: true,
      ownerVoiceLockEnabled: false,
    },
    hotkeys: {
      captureAndAsk: "CommandOrControl+Shift+A",
      toggleHud: "CommandOrControl+Shift+Space",
      toggleWatching: "CommandOrControl+Shift+W",
      toggleClickThrough: "CommandOrControl+Alt+Shift+T",
      pushToTalk: "Alt+Space",
      pasteScreenshot: "",
      modeInput: "Alt+1",
      modeAsk: "Alt+2",
      modeCall: "Alt+3",
      toggleShortcutHints: "Alt+S",
      flagIssue: "CommandOrControl+Alt+Shift+F",
      toggleStealth: "CommandOrControl+Alt+Shift+G",
    },
    activeTarget: {
      kind: "focusedAppPaste",
      includeScreenshotPath: false,
      autoSubmit: false,
    },
    activePresetId: "default",
    inputContextMode: "codingApps",
    presets: [],
    triggerRules: [],
    privacy: {
      blockedApps: ["1Password"],
      blockedUrlPatterns: [],
      pauseOnIncognito: true,
    },
    dashcam: {
      enabled: true,
      paused: false,
      autoSystemAudio: false,
      retentionHours: 4,
      maxDiskMb: 500,
      ignoredAudioApps: ["Spotify"],
      clipsDir: null,
      saveRawAudioInClips: false,
    },
    anchorPill: {
      enabled: true,
      highlightToAsk: true,
      ambientPill: true,
      dwellMs: 1200,
      preAnswer: false,
    },
    watchingEnabled: true,
    clickThrough: false,
    excludeFromCapture: false,
    enableOcr: true,
    watchIntervalMs: 3000,
    mcpPort: 38421,
    mcpEnabled: true,
    speakAgentReplies: false,
    hudWindowSize: "standard",
    ...overrides,
  };
}

describe("hudFeatureHelp", () => {
  it("matches auto-submit setting questions and offers deep-link, 1-click toggle, and escape hatch", () => {
    const settings = createTestSettings();
    const res = matchHudFeatureHelp("How do I turn off auto-submit?", settings);

    expect(res).not.toBeNull();
    expect(res!.matches[0].entry.id).toBe("voice-dictation-auto-submit");
    expect(res!.matches[0].entry.tab).toBe("voice");
    expect(res!.desiredToggle).toBe(false);
    expect(res!.card.source).toBe("hud-help");
    expect(res!.card.markdown).toContain("Settings → Voice");
    expect(res!.card.markdown).toContain("On (Timed countdown + switch)");

    const labels = res!.card.actions.map((a) => a.label);
    expect(labels).toEqual([
      "Open Settings → Voice",
      "Turn Off Smart Auto-Submit",
      "Ask about my screen instead",
    ]);
    expect(res!.card.actions[0].style).toBe("primary");
  });

  it("handles voice recognition slips and noun forms like 'auto cement' and 'auto-submission'", () => {
    const settings = createTestSettings();
    const slip = matchHudFeatureHelp("I don't want auto cement", settings);
    expect(slip).not.toBeNull();
    expect(slip!.matches[0].entry.id).toBe("voice-dictation-auto-submit");
    expect(slip!.desiredToggle).toBe(false);

    const noun = matchHudFeatureHelp("How do I turn off auto-submission?", settings);
    expect(noun).not.toBeNull();
    expect(noun!.matches[0].entry.id).toBe("voice-dictation-auto-submit");
    expect(noun!.desiredToggle).toBe(false);
  });

  it("matches common settings queries to their exact setting IDs and tabs", () => {
    const settings = createTestSettings();
    const cases: Array<[string, string, string]> = [
      ["Where is stealth mode?", "privacy-stealth", "privacy"],
      ["Disable always-on voice", "voice-always-on", "voice"],
      ["How do I change my microphone?", "voice-mic", "voice"],
      ["How do I add an API key?", "models-keys", "models"],
    ];

    for (const [prompt, expectedId, expectedTab] of cases) {
      const res = matchHudFeatureHelp(prompt, settings);
      expect(res, `Expected match for "${prompt}"`).not.toBeNull();
      expect(res!.matches[0].entry.id).toBe(expectedId);
      expect(res!.matches[0].entry.tab).toBe(expectedTab);
    }
  });

  it("stays conservative and does not hijack open-ended 'why', screen, coding, or external-app prompts", () => {
    const settings = createTestSettings();
    const nonHelpPrompts = [
      "Explain this Rust error",
      "Summarize this page",
      "Fix the auto-submit bug in this file",
      "What am I looking at on my screen?",
      "Write a unit test for this function",
      "in the HUD, the recording is jittery",
      "Why is there auto submission for my text inputs?",
      "How do I disable auto-submit in this form?",
      "Turn off auto-submit in Orca",
      "How do I change shortcuts in VS Code?",
      "How do I disable auto-submit in Chrome?",
    ];

    for (const prompt of nonHelpPrompts) {
      expect(
        matchHudFeatureHelp(prompt, settings, "Orca"),
        `Should NOT hijack "${prompt}"`
      ).toBeNull();
    }

    // Also respects dynamic activeAppName for arbitrary focused apps
    expect(
      matchHudFeatureHelp("Turn off auto-submit in Obsidian", settings, "Obsidian")
    ).toBeNull();
  });

  it("round-trips hud-help action payloads cleanly", () => {
    expect(
      parseHudHelpActionPayload("hud-help:open:voice:voice-dictation-auto-submit")
    ).toEqual({
      kind: "open",
      tab: "voice",
      settingId: "voice-dictation-auto-submit",
    });

    expect(
      parseHudHelpActionPayload("hud-help:toggle:voice-dictation-auto-submit:false")
    ).toEqual({
      kind: "toggle",
      settingId: "voice-dictation-auto-submit",
      nextValue: false,
    });

    expect(
      parseHudHelpActionPayload("hud-help:ask-screen:How do I turn off auto-submit?")
    ).toEqual({
      kind: "askScreen",
      prompt: "How do I turn off auto-submit?",
    });

    expect(parseHudHelpActionPayload(null)).toBeNull();
    expect(parseHudHelpActionPayload("other:payload")).toBeNull();
    expect(parseHudHelpActionPayload("hud-help:toggle:voice-always-on:maybe")).toBeNull();
  });

  it("toggles boolean settings immutably and reflects updated state in rebuilt markdown", () => {
    const original = createTestSettings();
    const spec = getHudQuickToggleSpec("voice-dictation-auto-submit");
    expect(spec).not.toBeNull();
    expect(spec!.getCurrent(original)).toBe(true);

    const updated = spec!.apply(original, false);
    expect(original.stt.dictationAutoSubmitEnabled).toBe(true);
    expect(updated.stt.dictationAutoSubmitEnabled).toBe(false);
    expect(spec!.getCurrent(updated)).toBe(false);

    const initialRes = matchHudFeatureHelp("Turn off auto-submit", original);
    const rebuiltMarkdown = buildHudHelpCardMarkdown(initialRes!.matches, updated);
    expect(rebuiltMarkdown).toContain("**Current state:** Off");
  });
});
