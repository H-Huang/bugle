import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  createBootstrap,
  emitHudEvent,
  mockApi,
  resetHudAppMocks,
  seg,
} from "../test/mockHudApp";

vi.mock("../lib/ipc", async () => {
  const { mockApi } = await import("../test/mockHudApp");
  return { api: mockApi };
});

// Import App after mocking ../lib/ipc
import App from "../App";

describe("Voice, Compact Pill & PromptBar End-to-End UI Workflows", () => {
  beforeEach(() => {
    resetHudAppMocks();
  });

  it("expands from compact mode (or closes Settings) on global shortcutHintsToggled (Option+S) and restores compact on close", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByRole("button", { name: /Collapse HUD/i });

    // Collapse to compact pill first
    await user.click(screen.getByRole("button", { name: /Collapse HUD/i }));
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });
    mockApi.setCompactMode.mockClear();

    // Global ⌥S while compact expands HUD and reveals shortcut legend + badges
    act(() => {
      emitHudEvent({ type: "shortcutHintsToggled" });
    });
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(false);
    });
    expect(await screen.findByTestId("shortcut-legend-strip")).toBeInTheDocument();

    // Pressing ⌥S again hides shortcuts and collapses back to compact pill
    mockApi.setCompactMode.mockClear();
    act(() => {
      emitHudEvent({ type: "shortcutHintsToggled" });
    });
    await waitFor(() => {
      expect(screen.queryByTestId("shortcut-legend-strip")).not.toBeInTheDocument();
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });

    // Expanding via ⌥S from compact and dismissing with Escape also restores compact mode
    mockApi.setCompactMode.mockClear();
    act(() => {
      emitHudEvent({ type: "shortcutHintsToggled" });
    });
    expect(await screen.findByTestId("shortcut-legend-strip")).toBeInTheDocument();
    mockApi.setCompactMode.mockClear();
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByTestId("shortcut-legend-strip")).not.toBeInTheDocument();
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });

    // Expand manually, open Settings, then press ⌥S -> closes Settings & shows shortcuts
    await user.click(screen.getByRole("button", { name: /Expand HUD/i }));
    await user.click(screen.getByRole("button", { name: "Settings" }));
    expect(screen.queryByTestId("shortcut-legend-strip")).not.toBeInTheDocument();
    act(() => {
      emitHudEvent({ type: "shortcutHintsToggled" });
    });
    expect(await screen.findByTestId("shortcut-legend-strip")).toBeInTheDocument();
  });

  it("renders the hybrid Voice Flag capture pill (speak or type override) and shows transcribed note in saved toast", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.finishVoiceFlag.mockResolvedValue(true);
    mockApi.cancelVoiceFlag.mockResolvedValue(true);

    render(<App />);
    await screen.findByLabelText("Transcript tool (⌥3)");

    // Backend emits listening state when user taps ⌘⌥⇧F
    emitHudEvent({
      type: "devFlagCaptureStateChanged",
      data: {
        active: true,
        phase: "listening",
        trigger: "hotkey",
        elapsedMs: 1400,
        speechDetected: true,
        frozenAudioSeconds: 60,
        excerpt: null,
      },
    });

    const flagPill = await screen.findByTestId("voice-flag-capture-pill");
    expect(flagPill).toHaveTextContent("Flag note · 1.4s");

    // User can optionally type a note override and submit with Enter
    const noteInput = screen.getByLabelText("Flag note override");
    await user.type(noteInput, "dropped kubectl{Enter}");
    expect(mockApi.finishVoiceFlag).toHaveBeenCalledWith("dropped kubectl");

    // Transcribing state shows spinner message
    emitHudEvent({
      type: "devFlagCaptureStateChanged",
      data: {
        active: true,
        phase: "transcribing",
        trigger: "hotkey",
        elapsedMs: 2100,
        speechDetected: true,
        frozenAudioSeconds: 60,
        excerpt: null,
      },
    });
    await waitFor(() => {
      expect(screen.getByTestId("voice-flag-capture-pill")).toHaveTextContent(
        "Transcribing flag note…"
      );
    });

    // Idle + DevFlagSaved clears pill and shows note preview in toast
    emitHudEvent({
      type: "devFlagCaptureStateChanged",
      data: {
        active: false,
        phase: "idle",
        trigger: null,
        elapsedMs: 0,
        speechDetected: false,
        frozenAudioSeconds: 0,
        excerpt: null,
      },
    });
    emitHudEvent({
      type: "devFlagSaved",
      data: {
        id: "flag-20261226-123000-abc123",
        flagDir: "/tmp/flags/flag-1",
        manifestPath: "/tmp/flags/flag-1/manifest.json",
        rawWavPath: "/tmp/flags/flag-1/raw.wav",
        processedWavPath: "/tmp/flags/flag-1/processed.wav",
        voiceNoteWavPath: "/tmp/flags/flag-1/voice_note.wav",
        note: "dropped kubectl",
        audioSeconds: 60,
        timelinePath: "/tmp/2026-12-26.jsonl",
      },
    });

    await waitFor(() => {
      expect(screen.queryByTestId("voice-flag-capture-pill")).toBeNull();
    });
    expect(
      await screen.findByText(/Flagged · “dropped kubectl” \(60s\)/)
    ).toBeInTheDocument();
  });

  it("collapses into a single-row mini pill (248x44) and restores expanded size cleanly", async () => {
    const user = userEvent.setup({ delay: null });

    render(<App />);
    const collapseBtn = await screen.findByRole("button", {
      name: "Collapse HUD",
    });

    await user.click(collapseBtn);

    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });
    expect(screen.getByTestId("compact-app-indicator")).toHaveTextContent(
      "Zoom"
    );
    expect(screen.queryByTestId("voice-app-action-toggle")).toBeNull();

    await user.click(screen.getByRole("button", { name: "Expand HUD" }));
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(false);
    });
  });

  it("preserves expanded or collapsed HUD state across Chrome and workspace focus switches without auto-collapsing", async () => {
    const user = userEvent.setup({ delay: null });
    const chromeWindow = {
      appName: "Google Chrome",
      bundleId: "com.google.Chrome",
      windowTitle: "MDN Web Docs",
      url: "https://developer.mozilla.org/",
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };
    const orcaWindow = {
      appName: "Orca",
      bundleId: "com.stablyai.orca",
      windowTitle: "Orca",
      url: null,
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };

    const boot = createBootstrap({ focusedWindow: chromeWindow });
    boot.settings.anchorPill = {
      enabled: true,
      highlightToAsk: true,
      ambientPill: true,
      dwellMs: 1200,
      preAnswer: false,
      ...(boot.settings.anchorPill ?? {}),
    };
    mockApi.getBootstrapState.mockResolvedValue(boot);

    render(<App />);

    // Starts expanded on Chrome — must NOT auto-collapse.
    const collapseBtn = await screen.findByRole("button", {
      name: "Collapse HUD",
    });
    expect(mockApi.setCompactMode).not.toHaveBeenCalled();

    // Switching Orca -> Chrome while expanded stays expanded.
    act(() => {
      emitHudEvent({
        type: "focusedWindowChanged",
        data: { window: orcaWindow, redacted: false, redactionReason: null },
      });
      emitHudEvent({
        type: "focusedWindowChanged",
        data: { window: chromeWindow, redacted: false, redactionReason: null },
      });
    });
    expect(screen.getByRole("button", { name: "Collapse HUD" })).toBeInTheDocument();
    expect(mockApi.setCompactMode).not.toHaveBeenCalled();

    // Manually collapsing stays collapsed even when switching Chrome -> Orca -> Chrome.
    await user.click(collapseBtn);
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });
    mockApi.setCompactMode.mockClear();

    act(() => {
      emitHudEvent({
        type: "focusedWindowChanged",
        data: { window: orcaWindow, redacted: false, redactionReason: null },
      });
      emitHudEvent({
        type: "focusedWindowChanged",
        data: { window: chromeWindow, redacted: false, redactionReason: null },
      });
    });

    expect(screen.getByRole("button", { name: "Expand HUD" })).toBeInTheDocument();
    expect(mockApi.setCompactMode).not.toHaveBeenCalledWith(false);
  });

  it("shows a 1-click 'What am I looking at on this page?' shortcut on Chrome (expanded & compact) and hides it on non-browser apps", async () => {
    const user = userEvent.setup({ delay: null });
    const chromeWindow = {
      appName: "Google Chrome",
      bundleId: "com.google.Chrome",
      windowTitle: "Stripe Billing Docs",
      url: "https://docs.stripe.com/billing",
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };
    const orcaWindow = {
      appName: "Orca",
      bundleId: "com.stablyai.orca",
      windowTitle: "Orca",
      url: null,
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };

    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({ focusedWindow: chromeWindow, callActive: false })
    );

    render(<App />);

    // Expanded on Chrome shows the dedicated 1-click shortcut bar.
    const shortcutBtn = await screen.findByTestId("ask-page-shortcut-btn");
    expect(shortcutBtn).toHaveTextContent("What am I looking at on this page?");

    await user.click(shortcutBtn);
    expect(mockApi.captureAndAsk).toHaveBeenCalledWith(
      "What am I looking at on this page?",
      undefined
    );

    // Collapsing on Chrome still exposes the same page shortcut on the compact Camera button.
    mockApi.captureAndAsk.mockClear();
    await user.click(screen.getByRole("button", { name: "Collapse HUD" }));
    const compactPageBtn = await screen.findByRole("button", {
      name: "What am I looking at on this page?",
    });
    await user.click(compactPageBtn);
    expect(mockApi.captureAndAsk).toHaveBeenCalledWith(
      "What am I looking at on this page?",
      undefined
    );

    // Expanding and switching to Orca hides the browser page shortcut bar.
    await user.click(screen.getByRole("button", { name: "Expand HUD" }));
    act(() => {
      emitHudEvent({
        type: "focusedWindowChanged",
        data: { window: orcaWindow, redacted: false, redactionReason: null },
      });
    });
    await waitFor(() => {
      expect(screen.queryByTestId("browser-page-shortcut-bar")).toBeNull();
    });
  });

  it("does not reserve phantom height for idle voiceMessage in compact mode, and renders compact toast strip when a real toast fires", async () => {
    const user = userEvent.setup({ delay: null });

    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Collapse HUD" }));
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });

    mockApi.setCompactMode.mockClear();

    // Idle voice status message must NOT inflate the compact pill with an empty body
    act(() => {
      emitHudEvent({
        type: "voiceStateChanged",
        data: { state: "idle", level: 0, message: "Auto-submitted to Orca" },
      });
    });

    expect(screen.queryByTestId("compact-banner-strip")).toBeNull();
    expect(mockApi.setCompactMode).not.toHaveBeenCalled();

    // A real transient toast (e.g. devFlagSaved) renders inside compact-banner-strip with matching height
    act(() => {
      emitHudEvent({
        type: "devFlagSaved",
        data: {
          id: "flag-compact-1",
          flagDir: "/tmp/flags/flag-compact-1",
          manifestPath: "/tmp/flags/flag-compact-1/manifest.json",
          voiceNoteWavPath: null,
          note: "clipped pill",
          audioSeconds: 12,
          timelinePath: "/tmp/2026-12-26.jsonl",
        },
      });
    });

    expect(await screen.findByTestId("compact-banner-strip")).toHaveTextContent(
      /Flagged · “clipped pill” \(12s\)/
    );
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 70, 300);
    });

    // Dismissing the compact toast shrinks cleanly back to the 248x44 mini pill
    await user.click(
      screen.getByRole("button", { name: "Clear status message" })
    );
    await waitFor(() => {
      expect(screen.queryByTestId("compact-banner-strip")).toBeNull();
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });

    // When an Attention Queue item arrives while collapsed, the pill widens to fit the badge
    // without crushing the app indicator or clipping right-side icons.
    mockApi.setCompactMode.mockClear();
    act(() => {
      emitHudEvent({
        type: "attentionQueueUpdated",
        data: {
          items: [
            {
              id: "attn-compact-1",
              dedupeKey: "orca:term-compact-1",
              sourceId: "orca",
              sourceLabel: "Orca",
              priority: "blocked",
              reason: "Needs approval",
              title: "Codex needs input",
              subtitle: "computer-hud · main",
              preview: "Approve PR diff",
              focusTarget: {
                kind: "adapterTarget",
                adapterId: "orca",
                payload: { handle: "term-compact-1" },
              },
              autoResolve: { contextKeyPrefix: "orca:wt-1" },
              snoozedUntil: null,
              createdAt: "2026-12-29T00:00:00Z",
              updatedAt: "2026-12-29T00:00:00Z",
              expiresAt: null,
            },
          ],
          totalCount: 1,
          snoozedCount: 0,
          activeWatches: 1,
          flowAutoAdvance: true,
        },
      });
    });

    expect(await screen.findByTestId("compact-attention-badge")).toHaveTextContent(
      /1.*blocked/i
    );
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 332);
    });

    // Enabling click-through while collapsed accounts for the 24px hint strip height.
    mockApi.setCompactMode.mockClear();
    act(() => {
      emitHudEvent({
        type: "settingsUpdated",
        data: {
          ...createBootstrap().settings,
          clickThrough: true,
        },
      });
    });

    expect(await screen.findByTestId("click-through-strip")).toBeInTheDocument();
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 66, 332);
    });
  });

  it("keeps the PromptBar mic button available on the YouTube Transcript page to ask questions by voice", async () => {
    const user = userEvent.setup({ delay: null });
    const youtubeWindow = {
      appName: "Google Chrome",
      windowTitle: "Rust Async Explained - YouTube",
      url: "https://www.youtube.com/watch?v=abc123",
      contextLabel: "YouTube · Rust Async Explained",
      contextKey: "chrome::youtube",
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };

    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({
        focusedWindow: youtubeWindow,
        callActive: true,
        callMicActive: false,
        toolRoute: {
          scenario: "general",
          dictateReady: false,
          transcriptRecommended: true,
          meetingMicRecommended: false,
          briefReady: false,
          voiceHotkeyAction: "dictateHud",
          reason: "YouTube transcript Q&A",
        },
        recentTranscripts: [
          seg("yt-1", -2000, "Tokio schedules async tasks across worker threads."),
        ],
      })
    );

    render(<App />);

    const speakBtn = await screen.findByRole("button", {
      name: "Speak to HUD",
    });
    expect(speakBtn).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Summary" })).toBeNull();
    expect(screen.queryByRole("button", { name: "What to Ask" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Quick Answer" })).toBeNull();

    await user.click(speakBtn);

    await waitFor(() => {
      expect(mockApi.startVoiceRecording).toHaveBeenCalledTimes(1);
    });
  });

  it("lets you highlight/click a misheard YouTube word to 1-click Flag Mishear or Fix inline and save training clip", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.flagRecordWordCorrection.mockResolvedValue({
      clipId: "clip-yt-1",
      audioSeconds: 5.4,
      corrected: true,
      learnedTerms: ["Tauri"],
      correctedSegmentText: "Today we build a Tauri app in Rust.",
      speakerId: "system_audio",
      datasetStats: {
        clipCount: 9,
        goldCount: 3,
        totalDurationSecs: 220,
        totalBytes: 250000,
        datasetDir: "/tmp/dataset",
        learnedVocabCount: 1,
        correctionExampleCount: 1,
      },
    });

    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({
        callActive: true,
        callMicActive: false,
        focusedWindow: {
          appName: "Google Chrome",
          windowTitle: "Build Desktop Apps - YouTube",
          url: "https://www.youtube.com/watch?v=xyz",
          contextLabel: "YouTube · Build Desktop Apps",
          contextKey: "chrome::youtube",
          x: 0,
          y: 0,
          width: 1440,
          height: 900,
        },
        recentTranscripts: [
          seg("yt-seg-1", -1500, "Today we build a Tory app in Rust."),
        ],
      })
    );

    render(<App />);

    // Click the YouTube transcript line to expand word tokens, then click "Tory" to dial it in
    const line = await screen.findByText(/Today we build a Tory app in Rust\./);
    await user.click(line);
    const toryWord = await screen.findByText("Tory");
    // Word spans must not add horizontal padding on expand (keeps text layout rock-steady)
    expect(toryWord.className).not.toMatch(/\bpx-/);
    await user.click(toryWord);

    // Dial-in bar exposes both 1-click Flag Mishear and Fix buttons
    const dialBar = await screen.findByTestId("dial-in-phrase-bar");
    expect(dialBar).toHaveTextContent("Flag Mishear");
    await user.click(screen.getByRole("button", { name: /^Fix$/i }));

    // Inline word fix composer opens pre-filled with "Tory"
    const composer = await screen.findByTestId("record-word-fix-composer");
    expect(composer).toHaveTextContent("Heard: “Tory”");
    const input = screen.getByLabelText("Corrected word or phrase");
    expect(input).toHaveValue("Tory");

    await user.clear(input);
    await user.type(input, "Tauri{Enter}");

    await waitFor(() => {
      expect(mockApi.flagRecordWordCorrection).toHaveBeenCalledWith({
        segmentIds: ["yt-seg-1"],
        speaker: "system",
        excerpt: "Tory",
        fullSegmentText: "Today we build a Tory app in Rust.",
        correctedExcerpt: "Tauri",
        sourceContext: "Google Chrome — Build Desktop Apps - YouTube",
      });
    });

    // Transcript line updates immediately on screen to the corrected word
    expect(
      await screen.findByText(/Today we build a/)
    ).toBeInTheDocument();
    expect(await screen.findByText("Tauri")).toBeInTheDocument();
  });

  it("lets you type the misheard word and correction from both Flag Mishear and the header mishear reporter", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.flagRecordWordCorrection.mockResolvedValue({
      clipId: "clip-flag-1",
      audioSeconds: 3.2,
      corrected: true,
      learnedTerms: ["Colima"],
      correctedSegmentText: "Restart Colima before running Docker.",
      speakerId: "system_audio",
      datasetStats: {
        clipCount: 10,
        goldCount: 4,
        totalDurationSecs: 223,
        totalBytes: 255000,
        datasetDir: "/tmp/dataset",
        learnedVocabCount: 2,
        correctionExampleCount: 2,
      },
    });

    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({
        callActive: true,
        callMicActive: false,
        recentTranscripts: [
          seg("seg-mishear-1", -1500, "Restart Lima before running Docker."),
        ],
      })
    );

    render(<App />);

    // 1. Clicking "Flag Mishear" on a word opens the inline composer so you can type what was actually said
    const line = await screen.findByText(/Restart Lima before running Docker\./);
    await user.click(line);
    await user.click(await screen.findByText("Lima"));
    const dialBar = await screen.findByTestId("dial-in-phrase-bar");
    await user.click(
      within(dialBar).getByRole("button", { name: /Flag Mishear/i })
    );

    const composer = await screen.findByTestId("record-word-fix-composer");
    expect(composer).toHaveTextContent("Heard: “Lima”");
    const corrInput = screen.getByLabelText("Corrected word or phrase");
    expect(corrInput).toHaveValue("");
    await user.type(corrInput, "Colima{Enter}");

    await waitFor(() => {
      expect(mockApi.flagRecordWordCorrection).toHaveBeenCalledWith({
        segmentIds: ["seg-mishear-1"],
        speaker: "system",
        excerpt: "Lima",
        fullSegmentText: "Restart Lima before running Docker.",
        correctedExcerpt: "Colima",
        sourceContext: "Zoom — Weekly Architecture Sync",
      });
    });

    // 2. Header mishear reporter lets you write the misheard word directly alongside what was actually said
    const bugBtns = screen.getAllByRole("button", {
      name: "Report misheard audio to watcher",
    });
    await user.click(bugBtns[0]);

    const mishearComposer = await screen.findByTestId("record-mishear-composer");
    expect(mishearComposer).toBeInTheDocument();
    const misheardWordInput = screen.getByLabelText("Misheard word or phrase");
    const actualWordInput = screen.getByLabelText("What was actually said");
    await user.type(misheardWordInput, "docker");
    await user.type(actualWordInput, "Podman{Enter}");

    await waitFor(() => {
      expect(mockApi.flagRecordMishear).toHaveBeenCalledWith({
        excerpt: "docker",
        expectedNote: "Podman",
      });
    });
  });

  it("latches interim caption placement per utterance so growing words never jump between inline and standalone cards", async () => {
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: true,
        recentTranscripts: [
          // Finalized 4.5s ago -> first short interim starts as a fresh standalone card
          seg("pause-seg-1", -4500, "First section finished cleanly."),
        ],
      })
    );

    render(<App />);
    await screen.findByText(/First section finished cleanly\./);

    // 1. Short interim starts after a >3s pause -> mounts as standalone "interim-system" card
    emitHudEvent({
      type: "callTranscriptInterim",
      data: { speaker: "system", text: "Next topic", latencyMs: 42 },
    });
    const firstDraft = await screen.findByText("Next topic");
    const firstRow = firstDraft.closest("[data-segment-id]") as HTMLElement;
    expect(firstRow.getAttribute("data-segment-id")).toBe("interim-system");
    // Standalone interim typography matches finalized cards 1:1 (no height jump on confirm)
    expect(firstDraft.className).toContain("text-[12px]");
    expect(firstDraft.className).toContain("leading-[1.45]");

    // 2. As the same utterance grows to 10 words (which would lower estimated silence below 3s),
    //    it MUST stay latched in the standalone card instead of teleporting back inline!
    emitHudEvent({
      type: "callTranscriptInterim",
      data: {
        speaker: "system",
        text: "Next topic we want to explore is how SPMD types work across ranks",
        latencyMs: 44,
      },
    });
    const grownDraft = await screen.findByText(
      /Next topic we want to explore is how SPMD types work across ranks/
    );
    const grownRow = grownDraft.closest("[data-segment-id]") as HTMLElement;
    expect(grownRow.getAttribute("data-segment-id")).toBe("interim-system");

    // 3. A sudden mid-utterance collapse glitch (12 words -> 2 words) is suppressed so the
    //    live transcript never shrinks and bounces paragraphs downward.
    emitHudEvent({
      type: "callTranscriptInterim",
      data: { speaker: "system", text: "across ranks", latencyMs: 45 },
    });
    expect(
      screen.getByText(
        /Next topic we want to explore is how SPMD types work across ranks/
      )
    ).toBeInTheDocument();
  });

  it("does not wipe live interim captions or latency badge on Dashcam audio-level callStateChanged ticks", async () => {
    // Reproduces the exact Dashcam always-on TranscriptDrawer state:
    // callActive is false, transcriptDrawer is open via toolRoute/override,
    // and the 100ms audio-level poller emits callStateChanged(active: false, level).
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        recentTranscripts: [
          seg("dashcam-seg-1", -1500, "So Flash Attention is important."),
        ],
        toolRoute: {
          scenario: "coding",
          dictateReady: true,
          transcriptRecommended: true,
          meetingMicRecommended: false,
          briefReady: true,
          voiceHotkeyAction: "dictateApp",
          reason: "Active video audio detected",
        },
      })
    );

    render(<App />);
    await screen.findByText(/So Flash Attention is important\./);

    // 1. Live interim caption + latency badge arrive from Dashcam system audio
    emitHudEvent({
      type: "callTranscriptInterim",
      data: {
        speaker: "system",
        text: "And you can optimize it in the same way you optimize forward code.",
        latencyMs: 282,
      },
    });
    expect(
      await screen.findByText(
        /And you can optimize it in the same way you optimize forward code\./
      )
    ).toBeInTheDocument();
    expect(screen.getByText("282ms")).toBeInTheDocument();

    // 2. Repeated 100ms audio-level ticks with active: false MUST NOT clear interim or latency!
    emitHudEvent({
      type: "callStateChanged",
      data: {
        active: false,
        micActive: false,
        autoAnswer: false,
        level: 0.24,
        message: null,
      },
    });
    emitHudEvent({
      type: "callStateChanged",
      data: {
        active: false,
        micActive: false,
        autoAnswer: false,
        level: 0.11,
        message: null,
      },
    });
    expect(
      screen.getByText(
        /And you can optimize it in the same way you optimize forward code\./
      )
    ).toBeInTheDocument();
    expect(screen.getByText("282ms")).toBeInTheDocument();

    // 3. Stopping Dashcam system audio while callActive is false DOES clear stale interim & latency.
    emitHudEvent({
      type: "dashcamStatusChanged",
      data: {
        enabled: true,
        paused: true,
        autoSystemAudio: true,
        systemAudioActive: false,
        snapshotCount: 0,
        transcriptCount: 1,
        diskBytes: 0,
        retentionHours: 24,
        maxDiskMb: 500,
      },
    });
    await waitFor(() => {
      expect(
        screen.queryByText(
          /And you can optimize it in the same way you optimize forward code\./
        )
      ).not.toBeInTheDocument();
      expect(screen.queryByText("282ms")).not.toBeInTheDocument();
    });
  });

  it("uses a single unified PromptBar without manual Ask/Act mode tabs and routes prompts seamlessly", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        focusedWindow: {
          appName: "Orca",
          windowTitle: "computer-hud",
          x: 0,
          y: 0,
          width: 1440,
          height: 900,
        },
      })
    );

    render(<App />);
    const input = await screen.findByLabelText("Prompt input");

    // No manual Ask / Act mode tabs cluttering the composer
    expect(screen.queryByTestId("composer-mode-ask")).not.toBeInTheDocument();
    expect(screen.queryByTestId("composer-mode-act")).not.toBeInTheDocument();
    expect(screen.queryByTestId("act-dry-run-toggle")).not.toBeInTheDocument();

    // Unified submission routes through captureAndAsk (where Rust runs conservative auto-routing)
    await user.type(input, "Toggle sidebar{enter}");
    await waitFor(() => {
      expect(mockApi.captureAndAsk).toHaveBeenCalledWith("Toggle sidebar", undefined);
    });
  });
});
