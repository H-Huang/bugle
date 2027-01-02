// @vitest-environment node
import { describe, expect, it } from "vitest";
import {
  SETTINGS_CAPABILITIES,
  buildOfflineSettingsFallback,
  buildSettingsAssistantCard,
  buildSettingsCatalogForLlm,
  classifySettingsAssistantPrompt,
  collectUncoveredSettingsSnapshot,
  getAllSettingsCapabilities,
  matchUnsupportedCapability,
  revertSettingsPatch,
  validateAndApplySettingsPatch,
  type SettingsAssistantCardState,
} from "../lib/settingsAssistant";
import {
  SETTINGS_SEARCH_INDEX,
  SETTINGS_TAB_LABELS,
} from "../settings/settingsIndex";
import { parseHudHelpActionPayload } from "../lib/hudFeatureHelp";
import type { AppSettings } from "../types";

function makeSettings(overrides?: Partial<AppSettings>): AppSettings {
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
      model: "qwen3.5:4b",
      baseUrl: "http://127.0.0.1:11434",
      temperature: 0.1,
      maxTokens: 512,
    },
    useWatcherModel: false,
    stt: {
      provider: "localWhisper",
      model: "parakeet-tdt-0.6b-v2",
      language: "en",
      inputDevice: "MacBook Pro Microphone",
      enableVad: true,
      vadThreshold: 0.025,
      dictationAutoSubmitEnabled: true,
      dictationAutoSubmitMode: "timed",
      autoSubmitAccelerateOnSwitch: true,
      dictationAutoSubmitApps: ["Orca", "Claude"],
      askAutoSendEnabled: true,
      askSendKeywordEnabled: true,
      alwaysOnVoiceType: false,
      alwaysOnVoiceScope: "allEditableInputs",
      alwaysOnIdleStandbySecs: 180,
      ownerVoiceLockEnabled: false,
      customVocabulary: ["Bugle"],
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
    localChatbotEnabled: true,
    ...overrides,
  };
}

describe("settingsAssistant", () => {
  it("validates and applies multi-type settings patches (bool, enum, number, stringList) immutably", () => {
    const original = makeSettings();
    const res = validateAndApplySettingsPatch(original, [
      { capabilityId: "anchor-pill-enabled", op: "set", value: false },
      {
        capabilityId: "voice-dictation-auto-submit-mode",
        op: "set",
        value: "switchOnly",
      },
      { capabilityId: "voice-noise-gate-threshold", op: "set", value: 0.045 },
      { capabilityId: "dashcam-ignored-apps", op: "add", value: "Apple Music" },
      { capabilityId: "voice-auto-submit-apps", op: "remove", value: "Claude" },
    ]);

    expect(res.rejected).toEqual([]);
    expect(res.diffs).toHaveLength(5);
    expect(res.nextSettings.anchorPill?.enabled).toBe(false);
    expect(res.nextSettings.stt.dictationAutoSubmitMode).toBe("switchOnly");
    expect(res.nextSettings.stt.vadThreshold).toBe(0.045);
    expect(res.nextSettings.dashcam?.ignoredAudioApps).toEqual([
      "Spotify",
      "Apple Music",
    ]);
    expect(res.nextSettings.stt.dictationAutoSubmitApps).toEqual(["Orca"]);

    // Original settings snapshot must remain untouched for 1-click Undo.
    expect(original.anchorPill?.enabled).toBe(true);
    expect(original.stt.dictationAutoSubmitMode).toBe("timed");
    expect(original.dashcam?.ignoredAudioApps).toEqual(["Spotify"]);
  });

  it("rejects never_via_chat settings, invalid enums, out-of-range numbers, and skips no-ops", () => {
    const settings = makeSettings();
    const res = validateAndApplySettingsPatch(settings, [
      { capabilityId: "models-keys", op: "set", value: "sk-fake" },
      { capabilityId: "data-storage", op: "set", value: false },
      { capabilityId: "hud-window-size", op: "set", value: "gigantic" },
      { capabilityId: "dashcam-retention-hours", op: "set", value: 999 },
      { capabilityId: "unknown-setting-id", op: "set", value: true },
      // Already enabled -> should be skipped as a no-op
      { capabilityId: "anchor-pill-enabled", op: "set", value: true },
      // Already ignored -> should be skipped as a no-op
      { capabilityId: "dashcam-ignored-apps", op: "add", value: "spotify" },
    ]);

    expect(res.diffs).toEqual([]);
    expect(res.rejected).toHaveLength(5);
    expect(res.skipped).toHaveLength(2);
    expect(res.nextSettings).toBe(settings);
  });

  it("classifies symptom complaints, capability questions, unsupported features, and follow-ups without hijacking screen/external-app prompts", () => {
    const settings = makeSettings();

    // Positive Bugle settings/capability cases
    expect(
      classifySettingsAssistantPrompt(
        "That floating bubble on my screen is annoying, can I turn it off?",
        settings,
        "Chrome"
      ).shouldHandle
    ).toBe(false); // Explicitly mentions "on my screen" without naming Bugle -> stays conservative!

    expect(
      classifySettingsAssistantPrompt(
        "That floating bubble is annoying, turn it off",
        settings,
        "Chrome"
      )
    ).toMatchObject({ shouldHandle: true, strategy: "llm_assisted" });

    expect(
      classifySettingsAssistantPrompt(
        "Does Bugle support cloud sync across Macs?",
        settings,
        "Chrome"
      )
    ).toMatchObject({
      shouldHandle: true,
      strategy: "llm_assisted",
    });

    expect(
      classifySettingsAssistantPrompt(
        "Can Bugle stop auto-submitting in Slack?",
        settings,
        "Slack"
      ).shouldHandle
    ).toBe(true);

    // Follow-up right after a recent hud-help turn
    const followUp = classifySettingsAssistantPrompt(
      "Actually make it switch only",
      settings,
      "Orca",
      [
        {
          prompt: "How do I turn off auto-submit?",
          answer: "Smart Auto-Submit is currently On.",
          relatedSettingIds: ["voice-dictation-auto-submit"],
        },
      ]
    );
    expect(followUp).toMatchObject({
      shouldHandle: true,
      isFollowUp: true,
      strategy: "llm_assisted",
    });

    // Strict negative guards: coding, screen, focused external apps, open-ended "why"
    const mustNotHijack = [
      "Explain this Rust error",
      "Fix the auto-submit bug in this file",
      "What am I looking at on my screen?",
      "Turn off auto-submit in Orca",
      "Turn off auto-submit in Obsidian",
      "Why is there auto submission for my text inputs?",
      "Summarize this page",
    ];
    for (const p of mustNotHijack) {
      expect(
        classifySettingsAssistantPrompt(p, settings, "Obsidian").shouldHandle,
        `Must NOT hijack "${p}"`
      ).toBe(false);
    }
  });

  it("handles offline unsupported capability queries honestly and renders Apply -> Undo cards cleanly", () => {
    const settings = makeSettings();
    const unsupported = matchUnsupportedCapability("Does Bugle have cloud sync?");
    expect(unsupported?.id).toBe("cloud-sync");

    const offline = buildOfflineSettingsFallback(
      "Does Bugle have cloud sync?",
      settings,
      unsupported
    );
    expect(offline.supportStatus).toBe("notSupported");
    expect(offline.diffs).toEqual([]);
    expect(offline.answer).toContain("local-first");

    const validated = validateAndApplySettingsPatch(settings, [
      { capabilityId: "privacy-stealth", op: "set", value: true },
    ]);
    const state: SettingsAssistantCardState = {
      prompt: "Turn on stealth mode",
      supportStatus: "supported",
      answer: "Stealth Mode hides Bugle from screen sharing.",
      proposedOps: [{ capabilityId: "privacy-stealth", op: "set", value: true }],
      diffs: validated.diffs,
      relatedSettingIds: ["privacy-stealth"],
      applied: false,
      undone: false,
    };

    const previewCard = buildSettingsAssistantCard("hud-help-1", state, settings);
    expect(previewCard.markdown).toContain("Off → **On**");
    expect(previewCard.actions[0].payload).toBe("hud-help:apply-patch:hud-help-1");
    expect(parseHudHelpActionPayload(previewCard.actions[0].payload)).toEqual({
      kind: "applyPatch",
      cardId: "hud-help-1",
    });

    const appliedCard = buildSettingsAssistantCard(
      "hud-help-1",
      { ...state, applied: true },
      validated.nextSettings
    );
    expect(appliedCard.markdown).toContain("**Applied changes:**");
    expect(appliedCard.actions[0].label).toBe("Undo Change");
    expect(parseHudHelpActionPayload(appliedCard.actions[0].payload)).toEqual({
      kind: "undoPatch",
      cardId: "hud-help-1",
    });
  });

  it("serializes a compact secret-free LLM catalog covering editable and non-editable settings", () => {
    const settings = makeSettings();
    const raw = buildSettingsCatalogForLlm(settings);
    const parsed = JSON.parse(raw);
    expect(Array.isArray(parsed.capabilities)).toBe(true);
    expect(Array.isArray(parsed.unsupported)).toBe(true);
    const keysEntry = parsed.capabilities.find(
      (c: { id: string }) => c.id === "models-keys"
    );
    expect(keysEntry?.editable).toBe(false);
    expect(keysEntry?.current).toContain("Settings");
    expect(raw).not.toMatch(/\bsk-[a-zA-Z0-9]{10,}/);
  });

  it("auto-covers 100% of SETTINGS_SEARCH_INDEX entries and verifies all settingId deep-links exist", () => {
    const validIndexIds = new Set(SETTINGS_SEARCH_INDEX.map((e) => e.id));
    for (const cap of SETTINGS_CAPABILITIES) {
      expect(
        validIndexIds.has(cap.settingId),
        `Capability "${cap.id}" references unknown settingId "${cap.settingId}"`
      ).toBe(true);
    }

    const allCaps = getAllSettingsCapabilities();
    const coveredSettingIds = new Set(allCaps.map((c) => c.settingId));
    for (const entry of SETTINGS_SEARCH_INDEX) {
      expect(
        coveredSettingIds.has(entry.id),
        `SETTINGS_SEARCH_INDEX entry "${entry.id}" should be auto-covered in getAllSettingsCapabilities()`
      ).toBe(true);
    }

    // Confirm entries not explicitly listed (e.g. tools-installed, adapters-installed)
    // automatically appear in the LLM catalog as guided settings.
    const catalog = JSON.parse(buildSettingsCatalogForLlm(makeSettings()));
    const catalogSettingIds = new Set(
      catalog.capabilities.map((c: { settingId: string }) => c.settingId)
    );
    expect(catalogSettingIds.has("tools-installed")).toBe(true);
    expect(catalogSettingIds.has("adapters-installed")).toBe(true);
    expect(catalogSettingIds.has("agents-ghost-cursor")).toBe(true);
    expect(catalogSettingIds.has("voice-style-playground")).toBe(true);

    // Every index entry and capability must use canonical SETTINGS_TAB_LABELS (no Compact/Expanded drift)
    for (const entry of SETTINGS_SEARCH_INDEX) {
      expect(
        entry.tabLabel,
        `SETTINGS_SEARCH_INDEX entry "${entry.id}" has stale tabLabel "${entry.tabLabel}"`
      ).toBe(SETTINGS_TAB_LABELS[entry.tab]);
    }
    for (const cap of SETTINGS_CAPABILITIES) {
      expect(
        cap.tabLabel,
        `Capability "${cap.id}" has stale tabLabel "${cap.tabLabel}"`
      ).toBe(SETTINGS_TAB_LABELS[cap.tab]);
    }

    // Catalog includes exact clickable UI paths so Ask HUD tells users literally what to click
    const styleCap = catalog.capabilities.find(
      (c: { settingId: string }) => c.settingId === "voice-app-style"
    );
    expect(styleCap?.clickPath).toBe(
      "Settings → Voice → Dictation Style & Formatting → Default dictation style"
    );
    const playgroundCap = catalog.capabilities.find(
      (c: { settingId: string }) => c.settingId === "voice-style-playground"
    );
    expect(playgroundCap?.clickPath).toBe(
      "Settings → Voice → Dictation Style & Formatting → Test style playground"
    );

    // Offline fallback also prints exact clickable path
    const fallback = buildOfflineSettingsFallback(
      "how do I test dictation styles in the playground?",
      makeSettings(),
      null
    );
    const card = buildSettingsAssistantCard("hud-help-style", fallback, makeSettings());
    expect(card.markdown).toContain(
      "Settings → Voice → Dictation Style & Formatting → Test style playground"
    );
  });

  it("auto-detects newly added runtime AppSettings fields while strictly redacting secret-like keys", () => {
    const extended = {
      ...makeSettings(),
      experimentalFocusMode: true,
      customApiToken: "super-secret-value",
      nestedFeature: {
        autoCollapseSidebar: false,
        webhookSecretKey: "do-not-expose",
      },
    } as unknown as AppSettings;

    const detected = collectUncoveredSettingsSnapshot(extended);
    expect(detected).toEqual({
      experimentalFocusMode: true,
      "nestedFeature.autoCollapseSidebar": false,
    });

    const catalog = JSON.parse(buildSettingsCatalogForLlm(extended));
    expect(catalog.additionalDetectedSettings).toEqual({
      experimentalFocusMode: true,
      "nestedFeature.autoCollapseSidebar": false,
    });
    expect(JSON.stringify(catalog)).not.toContain("super-secret-value");
    expect(JSON.stringify(catalog)).not.toContain("do-not-expose");
  });

  it("surgically reverts only patched settings while preserving unrelated changes made after Apply", () => {
    const prev = makeSettings();
    const applied = validateAndApplySettingsPatch(prev, [
      { capabilityId: "privacy-stealth", op: "set", value: true },
      { capabilityId: "privacy-blocked-apps", op: "add", value: "Signal" },
    ]);
    expect(applied.nextSettings.excludeFromCapture).toBe(true);
    expect(applied.nextSettings.privacy.blockedApps).toContain("Signal");

    // Simulate the user making unrelated edits after clicking Apply (including adding another
    // app to the same blockedApps list and toggling unrelated flags).
    const laterLive: AppSettings = {
      ...applied.nextSettings,
      privacy: {
        ...applied.nextSettings.privacy,
        pauseOnIncognito: false,
        blockedApps: [
          ...applied.nextSettings.privacy.blockedApps,
          "Keychain Access",
        ],
      },
      enableOcr: false,
    };

    const reverted = revertSettingsPatch(laterLive, prev, applied.diffs);
    // Patched fields revert cleanly:
    expect(reverted.excludeFromCapture).toBe(prev.excludeFromCapture);
    expect(reverted.privacy.blockedApps).not.toContain("Signal");
    // Unrelated user edits made after Apply MUST be preserved:
    expect(reverted.privacy.pauseOnIncognito).toBe(false);
    expect(reverted.privacy.blockedApps).toContain("Keychain Access");
    expect(reverted.enableOcr).toBe(false);

    // Undoing a case-insensitive stringList removal restores original capitalization from prevSettings.
    const vocabPrev = makeSettings({
      stt: {
        ...makeSettings().stt,
        customVocabulary: ["GraphQL", "macOS"],
      },
    });
    const removed = validateAndApplySettingsPatch(vocabPrev, [
      { capabilityId: "voice-dictionary-words", op: "remove", value: "graphql" },
    ]);
    expect(removed.nextSettings.stt.customVocabulary).toEqual(["macOS"]);
    const restoredVocab = revertSettingsPatch(
      removed.nextSettings,
      vocabPrev,
      removed.diffs
    );
    expect(restoredVocab.stt.customVocabulary).toContain("GraphQL");
    expect(restoredVocab.stt.customVocabulary).not.toContain("graphql");
  });

  it("routes general Bugle settings queries without saying 'Bugle' while guarding code/config-file and external-app prompts", () => {
    const settings = makeSettings();

    const generalSettingsPrompts = [
      "What settings can I change?",
      "What settings changes are supported?",
      "Show me the settings",
      "Tell me about my settings",
      "Open settings",
      "Can I change settings from chat?",
    ];
    for (const p of generalSettingsPrompts) {
      expect(
        classifySettingsAssistantPrompt(p, settings, "Orca"),
        `Should route general settings ask "${p}" to Settings Assistant`
      ).toMatchObject({ shouldHandle: true, strategy: "llm_assisted" });
    }

    const codeAndExternalGuards = [
      "What settings are in settings.json?",
      "Edit my config.yaml settings",
      "Check the environment variables in .env",
      "What settings does Orca have?",
      "Open settings in Chrome",
      "Show settings in this file",
    ];
    for (const p of codeAndExternalGuards) {
      expect(
        classifySettingsAssistantPrompt(p, settings, "Orca").shouldHandle,
        `Must NOT hijack code/external prompt "${p}"`
      ).toBe(false);
    }
  });

  it("compacts buildSettingsCatalogForLlm for a query so local LLMs receive relevant settings instead of a giant full dump", () => {
    const settings = makeSettings();
    const fullJson = buildSettingsCatalogForLlm(settings);
    const targetedJson = buildSettingsCatalogForLlm(
      settings,
      "Turn on stealth mode and hide the floating pill"
    );
    const overviewJson = buildSettingsCatalogForLlm(
      settings,
      "What settings can I change?"
    );

    expect(targetedJson.length).toBeLessThan(fullJson.length * 0.6);
    expect(overviewJson.length).toBeLessThan(fullJson.length * 0.6);

    const targeted = JSON.parse(targetedJson);
    expect(targeted.capabilities.length).toBeLessThanOrEqual(20);
    const ids = targeted.capabilities.map((c: { id: string }) => c.id);
    expect(ids).toContain("privacy-stealth");
    expect(ids).toContain("anchor-pill-enabled");
    expect(targeted.otherSettingsByTab).toBeDefined();
  });
});
