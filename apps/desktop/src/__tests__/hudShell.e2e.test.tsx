import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  createBootstrap,
  emitHudEvent,
  isoAt,
  mockApi,
  resetHudAppMocks,
} from "../test/mockHudApp";

vi.mock("../lib/ipc", async () => {
  const { mockApi } = await import("../test/mockHudApp");
  return { api: mockApi };
});

// Import App after mocking ../lib/ipc
import App from "../App";

describe("HUD Shell & Dashcam End-to-End UI Workflows", () => {
  beforeEach(() => {
    resetHudAppMocks();
  });

  it("renders unified Dashcam HUD without legacy mode tabs, supports 1-click Pause/Resume, retroactive clip save, and pinned session", async () => {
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
        dashcamStatus: {
          enabled: true,
          paused: false,
          autoSystemAudio: true,
          systemAudioActive: false,
          activeSessionId: null,
          activeSessionTitle: null,
          activeSessionStartedAt: null,
          snapshotCount: 15,
          transcriptCount: 2,
          oldestTs: isoAt(-120_000),
          newestTs: isoAt(0),
          diskBytes: 3_145_728,
          retentionHours: 4,
          maxDiskMb: 500,
        },
        toolRoute: {
          scenario: "coding",
          dictateReady: true,
          transcriptRecommended: false,
          meetingMicRecommended: false,
          briefReady: true,
          voiceHotkeyAction: "dictateApp",
          reason: "Coding/text workspace active",
        },
      })
    );

    render(<App />);

    // Zero legacy rigid mode tabs exist
    await screen.findByRole("toolbar", { name: "Dashcam tool dock" });
    expect(screen.queryByRole("button", { name: /Input HUD mode/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Ask AI mode/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Record mode/i })).not.toBeInTheDocument();

    // Context-aware Coding scenario badge + universal PromptBar available simultaneously (no Attach Context clutter)
    expect(screen.getByTestId("scenario-badge")).toHaveTextContent("coding");
    expect(screen.getByLabelText("Prompt input")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Attach Context/i })
    ).not.toBeInTheDocument();

    // Clicking the left-rail Voice Type box directly starts live voice typing (instead of disarming it)
    const voiceTypeToolBtn = screen.getByRole("button", { name: /Voice Type tool/i });
    await user.click(voiceTypeToolBtn);
    await waitFor(() => {
      expect(mockApi.startVoiceRecording).toHaveBeenCalledTimes(1);
    });

    // 1-click Pause Dashcam kill-switch
    const pauseBtn = screen.getByRole("button", { name: "Pause Dashcam" });
    await user.click(pauseBtn);
    expect(mockApi.setDashcamPaused).toHaveBeenCalledWith(true);
    await screen.findByRole("button", { name: "Resume Dashcam" });

    // Resume Dashcam
    await user.click(screen.getByRole("button", { name: "Resume Dashcam" }));
    expect(mockApi.setDashcamPaused).toHaveBeenLastCalledWith(false);
    await screen.findByRole("button", { name: "Pause Dashcam" });

    // Open Save popover -> Save last 5 min -> banner appears with Open Clip & Reveal
    const saveMenuBtn = screen.getByRole("button", {
      name: "Save Dashcam clip or session",
    });
    await user.click(saveMenuBtn);
    expect(screen.getByTestId("dashcam-save-popover")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Save last 5 min/i }));

    await waitFor(() => {
      expect(mockApi.saveDashcamClip).toHaveBeenCalledWith(
        expect.objectContaining({ lastMinutes: 5 })
      );
    });
    const banner = await screen.findByTestId("saved-dashcam-clip-banner");
    expect(banner).toHaveTextContent(/8 snaps · 3 lines/i);

    await user.click(screen.getByRole("button", { name: "Open Clip" }));
    expect(mockApi.openDashcamClip).toHaveBeenCalledWith(
      "/Users/test/Documents/Computer HUD/Clips/2026-12-25_clip-1/timeline.md",
      false
    );
    await user.click(screen.getByRole("button", { name: "Reveal" }));
    expect(mockApi.openDashcamClip).toHaveBeenCalledWith(
      "/Users/test/Documents/Computer HUD/Clips/2026-12-25_clip-1",
      true
    );

    // Start explicit pinned session -> Stop & Save Session
    await user.click(saveMenuBtn);
    await user.click(screen.getByRole("button", { name: /Start Session/i }));
    await waitFor(() => {
      expect(mockApi.startDashcamSession).toHaveBeenCalledTimes(1);
    });

    await user.click(saveMenuBtn);
    await user.click(
      screen.getByRole("button", { name: /Stop & Save Session/i })
    );
    await waitFor(() => {
      expect(mockApi.stopDashcamSession).toHaveBeenCalledTimes(1);
    });
    expect(
      await screen.findByTestId("saved-dashcam-clip-banner")
    ).toHaveTextContent(/14 snaps · 6 lines/i);
  });

  it("composes Transcript + Dictate simultaneously in Coding + Call scenario and persists Dashcam Settings", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: true,
        focusedWindow: {
          appName: "Google Chrome",
          windowTitle: "CodeSandbox — Pair Session",
          url: "https://codesandbox.io/s/demo",
          x: 0,
          y: 0,
          width: 1440,
          height: 900,
        },
        toolRoute: {
          scenario: "coding",
          dictateReady: true,
          transcriptRecommended: true,
          meetingMicRecommended: true,
          briefReady: true,
          voiceHotkeyAction: "dictateApp",
          reason: "Active call audio while working in coding workspace",
        },
      })
    );

    render(<App />);

    // Both Coding badge, live Transcript drawer, left-rail Voice Type tool, and PromptBar render together cleanly!
    await screen.findByTestId("record-transcript-viewport");
    expect(screen.getByTestId("scenario-badge")).toHaveTextContent("coding");
    expect(
      screen.getByRole("button", { name: /Voice Type tool/i })
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Attach Context/i })
    ).not.toBeInTheDocument();
    expect(screen.getByLabelText("Prompt input")).toBeInTheDocument();

    // Open Settings -> Dashcam tab -> click 8h retention preset & edit Ignored Audio Apps chips (instant auto-save!)
    await user.click(screen.getByRole("button", { name: "Settings" }));
    const eightHourPreset = await screen.findByRole("button", { name: "8h" });
    await user.click(eightHourPreset);
    await user.click(screen.getByRole("button", { name: "Remove Music" }));
    await user.click(screen.getByRole("button", { name: "Remove Tidal" }));
    const ignoredInput = screen.getByLabelText(/Ignored audio apps/i);
    await user.type(ignoredInput, "Podcasts{Enter}");

    await waitFor(() => {
      expect(mockApi.updateSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          dashcam: expect.objectContaining({
            retentionHours: 8,
            ignoredAudioApps: ["Spotify", "Apple Music", "Podcasts"],
          }),
        })
      );
    });
  });

  it("flags an MCP enable banner when using an unwired coding agent and wires it in 1 click", async () => {
    const user = userEvent.setup({ delay: null });
    window.localStorage.removeItem("computerHud.dismissedMcpBannerIds");

    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        focusedWindow: {
          appName: "Orca",
          windowTitle: "computer-hud",
          contextLabel: "computer-hud / main · Antigravity",
          x: 0,
          y: 0,
          width: 1440,
          height: 900,
        },
      })
    );
    mockApi.getMcpClientsStatus.mockResolvedValue([
      {
        id: "antigravity",
        name: "Antigravity",
        configPath: "/Users/test/.gemini/config/mcp_config.json",
        detected: true,
        configured: false,
        needsUpdate: false,
        rulePath: "/Users/test/.gemini/config/rules/computer-hud.md",
        ruleInstalled: false,
        binaryPath: "/usr/local/bin/computer-hud-mcp",
        binaryAvailable: true,
        restartHint:
          "Start a new chat or reload MCP servers in Antigravity to activate.",
      },
    ]);

    render(<App />);

    const banner = await screen.findByTestId("mcp-setup-banner");
    expect(banner).toHaveTextContent(/Connect your coding agents via MCP/i);
    expect(banner).toHaveTextContent(/Detected: Antigravity/i);

    await user.click(
      screen.getByRole("button", { name: /Configure Agents/i })
    );

    // Opens Settings directly on the Agents & MCP tab where user toggles whichever agent(s) they use
    const mcpSwitch = await screen.findByRole("switch", {
      name: "Toggle MCP for Antigravity",
    });
    await user.click(mcpSwitch);

    await waitFor(() => {
      expect(mockApi.installMcpClient).toHaveBeenCalledWith("antigravity", true);
    });

    // Closing Settings refreshes client statuses and clears the awareness banner
    mockApi.getMcpClientsStatus.mockResolvedValue([
      {
        id: "antigravity",
        name: "Antigravity",
        configPath: "/Users/test/.gemini/config/mcp_config.json",
        detected: true,
        configured: true,
        needsUpdate: false,
        rulePath: "/Users/test/.gemini/config/rules/computer-hud.md",
        ruleInstalled: true,
        binaryPath: "/usr/local/bin/computer-hud-mcp",
        binaryAvailable: true,
        restartHint:
          "Start a new chat or reload MCP servers in Antigravity to activate.",
      },
    ]);
    await user.click(screen.getByRole("button", { name: "Close settings" }));

    await waitFor(() => {
      expect(screen.queryByTestId("mcp-setup-banner")).not.toBeInTheDocument();
    });
  });

  it("lets you click a transcript box, dial in on a phrase by clicking words, and click it to clarify", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: true,
        recentTranscripts: [
          {
            id: "seg-dial-1",
            speaker: "system",
            speakerId: "spk-1",
            speakerLabel: "Speaker 1",
            speakerColor: 0,
            source: "systemAudio",
            text: "We switched to Streamable HTTP with OAuth tokens for security.",
            timestamp: isoAt(-15_000),
          },
        ],
      })
    );

    render(<App />);

    // 1. Click the transcript box to expand it
    const rowText = await screen.findByText(/Streamable HTTP with OAuth tokens/i);
    await user.click(rowText);
    await screen.findByTestId("dial-in-text");

    // 2. Click "Streamable" then "HTTP" to dial in on the phrase "Streamable HTTP"
    await user.click(screen.getByText("Streamable"));
    await user.click(screen.getByText("HTTP"));
    const dialBar = await screen.findByTestId("dial-in-phrase-bar");
    expect(dialBar).toHaveTextContent("“Streamable HTTP”");
    expect(mockApi.inspectCallTranscript).not.toHaveBeenCalled();

    // 3. Click the highlighted dialed-in phrase to clarify the term immediately (Define lens)
    await user.click(screen.getByText("Streamable"));
    await waitFor(() => {
      expect(mockApi.inspectCallTranscript).toHaveBeenCalledWith(
        expect.objectContaining({
          excerpt: "Streamable HTTP",
          lens: "define",
        })
      );
    });
  });

  it("renders exact Rust DashcamStatus fields (activeSessionId, diskBytes) and passes folderPath on Reveal", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        dashcamStatus: {
          enabled: true,
          paused: false,
          autoSystemAudio: true,
          systemAudioActive: true,
          activeSessionId: "sess-live",
          activeSessionTitle: "Architecture Sync",
          activeSessionStartedAt: isoAt(-125_000),
          snapshotCount: 12,
          transcriptCount: 4,
          oldestTs: isoAt(-125_000),
          newestTs: isoAt(0),
          diskBytes: 2_516_582, // ~2.4 MB
          retentionHours: 4,
          maxDiskMb: 500,
        },
      })
    );

    render(<App />);

    const saveBtn = await screen.findByRole("button", {
      name: /Save Dashcam clip or session/i,
    });
    await user.click(saveBtn);

    const popover = await screen.findByTestId("dashcam-save-popover");
    await screen.findByText(/Stop & Save Session/i);
    expect(popover).toHaveTextContent(/2\.4 MB/);
    expect(popover).not.toHaveTextContent(/NaN/);

    await user.click(screen.getByRole("button", { name: /Save last 5 min/i }));
    const revealBtn = await screen.findByRole("button", { name: /^Reveal$/i });
    await user.click(revealBtn);

    await waitFor(() => {
      expect(mockApi.openDashcamClip).toHaveBeenCalledWith(
        "/Users/test/Documents/Computer HUD/Clips/2026-12-25_clip-1",
        true
      );
    });
  });

  it("closing the Transcript tool stops Call Mode and cancels an in-flight transcript inspect", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.inspectCallTranscript.mockResolvedValueOnce("inspect-streaming-1");
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: true,
        recentTranscripts: [
          {
            id: "seg-close-1",
            speaker: "system",
            speakerId: "spk-1",
            speakerLabel: "Speaker 1",
            speakerColor: 0,
            source: "systemAudio",
            text: "Let us double-check the deployment rollback procedure.",
            timestamp: isoAt(-10_000),
          },
        ],
      })
    );

    render(<App />);

    // Open an inspect card on the transcript row (still in-flight / streaming)
    const rowText = await screen.findByText(/deployment rollback procedure/i);
    await user.click(rowText);
    const explainBtn = await screen.findByRole("button", { name: /Explain/i });
    await user.click(explainBtn);
    await waitFor(() => {
      expect(mockApi.inspectCallTranscript).toHaveBeenCalledTimes(1);
    });

    // Toggle the Transcript tool off in the dock
    const transcriptBtn = screen.getByRole("button", {
      name: /Transcript tool/i,
    });
    await user.click(transcriptBtn);

    await waitFor(() => {
      expect(mockApi.setCallMode).toHaveBeenCalledWith(false);
      expect(mockApi.cancelCallInspect).toHaveBeenCalled();
    });
  });

  it("Escape dismisses the Dashcam Save popover without closing Settings underneath", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);

    // Open Settings drawer first
    const settingsBtn = await screen.findByRole("button", {
      name: /^Settings$/i,
    });
    await user.click(settingsBtn);
    await screen.findByRole("button", { name: "8h" });

    // Open the Dashcam Save popover on top of Settings
    await user.click(
      screen.getByRole("button", { name: /Save Dashcam clip or session/i })
    );
    await screen.findByTestId("dashcam-save-popover");

    // Pressing Escape should close only the popover and leave Settings open
    await user.keyboard("{Escape}");
    await waitFor(() => {
      expect(
        screen.queryByTestId("dashcam-save-popover")
      ).not.toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: "8h" })).toBeInTheDocument();
  });

  it("preserves submitted context pills on dictation cards across focus and snapshots while hiding duplicate badges on matching non-dictation cards", async () => {
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        focusedWindow: {
          appName: "Orca",
          windowTitle: "● Orca",
          pid: 9354,
          contextKey: "orca:computer-hud:antigravity",
          contextLabel: "computer-hud / main · Antigravity",
          x: 0,
          y: 0,
          width: 1440,
          height: 900,
        },
        cards: [
          {
            id: "card-dictation-same-ctx",
            title: "Dictation",
            subtitle: "Typed into Orca · 82ms",
            markdown: "Dictation submitted into the focused Orca tab.",
            source: "live-dictation",
            status: "done",
            createdAt: isoAt(-5_000),
            updatedAt: isoAt(-5_000),
            actions: [],
            metadata: {
              appName: "Orca",
              contextKey: "orca:computer-hud:antigravity",
              contextLabel: "computer-hud / main · Antigravity",
              targetMode: "focusedAppPaste",
            },
          },
          {
            id: "card-dictation-other-orca-tab",
            title: "Dictation",
            subtitle: "Typed into Orca · 75ms",
            markdown: "Dictation submitted into another Orca tab earlier.",
            source: "live-dictation",
            status: "done",
            createdAt: isoAt(-15_000),
            updatedAt: isoAt(-15_000),
            actions: [],
            metadata: {
              appName: "Orca",
              contextKey: "orca:computer-hud:audit-loop",
              contextLabel: "computer-hud / main · Audit Loop",
              targetMode: "focusedAppPaste",
            },
          },
          {
            id: "card-ask-same-ctx",
            title: "Ask HUD",
            subtitle: "Explain this tab",
            markdown: "Ask answer matching the focused Orca context.",
            source: "voice",
            status: "done",
            createdAt: isoAt(-20_000),
            updatedAt: isoAt(-20_000),
            actions: [],
            metadata: {
              appName: "Orca",
              contextKey: "orca:computer-hud:antigravity",
              contextLabel: "computer-hud / main · Antigravity",
              targetMode: "directVlm",
            },
          },
          {
            id: "card-other-ctx",
            title: "Ask HUD",
            subtitle: "Check traces",
            markdown: "This came from another app earlier.",
            source: "voice",
            status: "done",
            createdAt: isoAt(-30_000),
            updatedAt: isoAt(-30_000),
            actions: [],
            metadata: {
              appName: "Google Chrome",
              contextKey: "chrome:grafana",
              contextLabel: "Grafana Traces",
              targetMode: "directVlm",
            },
          },
        ],
      })
    );

    render(<App />);

    await screen.findByText("Dictation submitted into the focused Orca tab.");
    // Dictation cards ALWAYS preserve the concise context pill showing where they were
    // submitted, even while that exact Orca tab is focused, whereas the matching Ask HUD
    // card omits the duplicate badge (1 in top bar + 1 on dictation card = 2 "Antigravity").
    expect(screen.getAllByText("Antigravity")).toHaveLength(2);
    expect(screen.getByText("Audit Loop")).toBeInTheDocument();
    expect(screen.getByText("Grafana Traces")).toBeInTheDocument();
    // Transcript drawer no longer renders the always-on "Recording" label
    expect(screen.queryByText("Recording")).not.toBeInTheDocument();

    // A periodic un-enriched contextChanged snapshot for the same Orca window must NOT
    // strip the context pill off any Orca dictation card or wipe the focused sub-context.
    act(() => {
      emitHudEvent({
        type: "contextChanged",
        data: {
          id: "snap-1",
          timestamp: isoAt(-1_000),
          window: {
            appName: "Orca",
            windowTitle: "● Orca",
            pid: 9354,
            contextKey: null,
            contextLabel: null,
            x: 0,
            y: 0,
            width: 1440,
            height: 900,
          },
          combinedText: "",
          recentTranscripts: [],
          redacted: false,
          redactionReason: null,
          axText: null,
          ocrText: null,
          screenshotPath: null,
        },
      });
    });

    expect(screen.getAllByText("Antigravity")).toHaveLength(2);
    expect(screen.getByText("Audit Loop")).toBeInTheDocument();
  });

  it("merges Thumbs Down and Edit on dictation cards into a single composer that saves transcript edits, diff, and note", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.flagDictationDrop.mockResolvedValue({
      jsonPath: "/tmp/drop-card-flag-1.json",
      wavPath: "/tmp/drop-card-flag-1.wav",
      audioSeconds: 4.2,
      passCount: 3,
      reprosDir: "/tmp",
      edited: true,
    });
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        cards: [
          {
            id: "card-flag-1",
            title: "Dictation",
            subtitle: "Typed into Orca · 78ms",
            markdown: "restart call lima for inter gravity",
            source: "live-dictation",
            status: "streaming",
            createdAt: isoAt(-5_000),
            updatedAt: isoAt(-5_000),
            actions: [],
            metadata: {
              appName: "Orca",
              targetMode: "focusedAppPaste",
            },
          },
        ],
      })
    );

    render(<App />);
    await screen.findByText("restart call lima for inter gravity");

    // Thumbs up + Thumbs down buttons exist (no separate Fix/Pencil or Flag button)
    expect(
      screen.getByRole("button", { name: /Thumbs up dictation/i })
    ).toBeInTheDocument();
    const downBtn = screen.getByRole("button", {
      name: /Thumbs down or edit dictation/i,
    });
    expect(
      screen.queryByRole("button", { name: /Fix transcript/i })
    ).not.toBeInTheDocument();

    await user.click(downBtn);
    await screen.findByTestId("dictation-flag-composer");

    // Initially shows "Save Feedback"; editing the transcript switches it to "Save Feedback & Diff"
    expect(
      screen.getByRole("button", { name: /^Save Feedback$/i })
    ).toBeInTheDocument();

    const transcriptBox = screen.getByLabelText("Edit transcript");
    expect(transcriptBox).toHaveValue("restart call lima for inter gravity");
    await user.clear(transcriptBox);
    await user.type(transcriptBox, "restart Colima for Antigravity");

    const noteInput = screen.getByLabelText("Describe what went wrong");
    await user.type(noteInput, "misheard Colima and Antigravity");

    const saveBtn = screen.getByRole("button", {
      name: /Save Feedback & Diff/i,
    });
    await user.click(saveBtn);

    await waitFor(() => {
      expect(mockApi.flagDictationDrop).toHaveBeenCalledWith({
        cardId: "card-flag-1",
        expectedNote: "misheard Colima and Antigravity",
        correctedText: "restart Colima for Antigravity",
      });
    });
  });

  it("renders enabled custom tool transcriptAction chips in the inline excerpt tray and invokes them", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.listInstalledTools.mockResolvedValue([
      {
        manifest: {
          schemaVersion: 1,
          id: "starter.action-items",
          name: "Action Items",
          version: "1.0.0",
          description: "Extract owners and tasks",
          capabilities: ["transcript_read", "llm_stream", "ui_cards"],
          slots: [
            {
              type: "transcriptAction",
              id: "extract",
              label: "Action items",
              hint: "Extract tasks",
            },
          ],
          runtime: { type: "declarative" },
        },
        enabled: true,
        running: false,
      },
    ]);
    mockApi.invokeCustomToolAction.mockResolvedValue(undefined);
    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({
        callActive: true,
        recentTranscripts: [
          {
            id: "seg-tool-1",
            timestamp: isoAt(-10_000),
            speaker: "system",
            source: "systemAudio",
            speakerId: "spk_1",
            speakerLabel: "Alex",
            text: "Let's ship the extensible tool SDK by Friday.",
          },
        ],
      })
    );

    render(<App />);
    const line = await screen.findByText(
      "Let's ship the extensible tool SDK by Friday."
    );
    await user.click(line);

    const customActionBtn = await screen.findByRole("button", {
      name: "Action items",
    });
    await user.click(customActionBtn);

    expect(mockApi.invokeCustomToolAction).toHaveBeenCalledWith({
      toolId: "starter.action-items",
      actionId: "extract",
      selectedText: "Let's ship the extensible tool SDK by Friday.",
    });
  });

  it("shows Focus-Armed Always-On Voice status on the left rail and compact bar without duplicating a header listening chip", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({
        callActive: false,
        alwaysOnVoice: {
          enabled: true,
          muted: false,
          armed: true,
          active: false,
          reason: "Armed · Orca",
        },
      })
    );
    mockApi.toggleAlwaysOnVoiceMute
      .mockResolvedValueOnce({
        enabled: true,
        muted: true,
        armed: false,
        active: false,
        reason: "Muted",
      })
      .mockResolvedValueOnce({
        enabled: true,
        muted: false,
        armed: true,
        active: false,
        reason: "Armed · Orca",
      })
      .mockResolvedValueOnce({
        enabled: true,
        muted: true,
        armed: false,
        active: false,
        reason: "Muted",
      });

    render(<App />);

    // 1. Expanded top header does NOT render the duplicate Always-On listening chip;
    //    the left-rail Voice Type tile owns simple Mic On / Muted / Live state & 1-click mute toggle.
    const railTile = await screen.findByTestId("rail-voice-type-btn");
    expect(screen.queryByTestId("always-on-voice-pill")).not.toBeInTheDocument();
    expect(railTile).toHaveTextContent("Mic On");
    expect(railTile).toHaveAttribute("data-mic-state", "unmuted");

    await user.click(railTile);
    expect(mockApi.toggleAlwaysOnVoiceMute).toHaveBeenCalledTimes(1);
    expect(mockApi.startVoiceRecording).not.toHaveBeenCalled();
    await waitFor(() => {
      const tile = screen.getByTestId("rail-voice-type-btn");
      expect(tile).toHaveTextContent("Muted");
      expect(tile).toHaveAttribute("data-mic-state", "muted");
    });

    // 2. Clicking the left-rail tile again unmutes Always-On Voice
    await user.click(screen.getByTestId("rail-voice-type-btn"));
    expect(mockApi.toggleAlwaysOnVoiceMute).toHaveBeenCalledTimes(2);
    expect(mockApi.startVoiceRecording).not.toHaveBeenCalled();
    await waitFor(() => {
      const tile = screen.getByTestId("rail-voice-type-btn");
      expect(tile).toHaveTextContent("Mic On");
      expect(tile).toHaveAttribute("data-mic-state", "unmuted");
    });

    // 3. Compact Mode still exposes 1-click Mute/Unmute button
    const collapseBtn = screen.getByRole("button", { name: /Collapse HUD/i });
    await user.click(collapseBtn);
    const compactMuteBtn = await screen.findByTestId("compact-always-on-mute-btn");
    expect(compactMuteBtn).toHaveAttribute("aria-label", "Mute Always-On Voice");
    await user.click(compactMuteBtn);
    expect(mockApi.toggleAlwaysOnVoiceMute).toHaveBeenCalledTimes(3);
    await waitFor(() => {
      expect(screen.getByTestId("compact-always-on-mute-btn")).toHaveAttribute(
        "aria-label",
        "Unmute Always-On Voice"
      );
    });

    // 4. Expand back and verify live backend events update the left-rail tile & tooltip reason
    await user.click(screen.getByRole("button", { name: /Expand HUD/i }));
    emitHudEvent({
      type: "alwaysOnVoiceStatusChanged",
      data: {
        enabled: true,
        muted: false,
        armed: false,
        active: false,
        reason: "Standby · Focus a text input",
      },
    });
    await waitFor(() => {
      const tile = screen.getByTestId("rail-voice-type-btn");
      expect(tile).toHaveTextContent("Mic On");
      expect(tile).not.toHaveTextContent("Standby");
      expect(tile).toHaveAttribute("data-mic-state", "unmuted");
      expect(tile).toHaveAttribute(
        "title",
        expect.stringContaining("Standby · Focus a text input")
      );
    });

    emitHudEvent({
      type: "alwaysOnVoiceStatusChanged",
      data: {
        enabled: true,
        muted: false,
        armed: false,
        active: false,
        pauseReason: "activeMeeting",
        reason: "Paused · Active meeting",
      },
    });
    await waitFor(() => {
      const tile = screen.getByTestId("rail-voice-type-btn");
      expect(tile).toHaveAttribute(
        "title",
        expect.stringContaining("Paused · Active meeting")
      );
      expect(tile).toHaveAttribute("data-mic-state", "paused");
      expect(tile).toHaveTextContent("Paused");
    });

    emitHudEvent({
      type: "alwaysOnVoiceStatusChanged",
      data: {
        enabled: true,
        muted: false,
        armed: false,
        active: false,
        pauseReason: "transcriptMic",
        reason: "Paused · Transcript mic active",
      },
    });
    await waitFor(() => {
      const tile = screen.getByTestId("rail-voice-type-btn");
      expect(tile).toHaveAttribute(
        "title",
        expect.stringContaining("Paused · Transcript mic active")
      );
      expect(tile).toHaveAttribute("data-mic-state", "paused");
      expect(tile).toHaveTextContent("Paused");
    });

    // 5. Actively listening shows unmistakable LIVE waveform state (never MicOff)
    emitHudEvent({
      type: "alwaysOnVoiceStatusChanged",
      data: {
        enabled: true,
        muted: false,
        armed: true,
        active: true,
        reason: "Listening · Orca",
      },
    });
    await waitFor(() => {
      const tile = screen.getByTestId("rail-voice-type-btn");
      expect(tile).toHaveAttribute("data-mic-state", "listening");
      expect(tile).toHaveTextContent("Listening");
      expect(tile).toHaveTextContent("Live");
      expect(tile.querySelector('[title="Live microphone input"]')).not.toBeNull();
    });
  });

  it("shows shortcut hints on every HUD action when toggled and fires Option-chord HUD shortcuts", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({
        callActive: false,
        alwaysOnVoice: {
          enabled: true,
          muted: false,
          armed: true,
          active: false,
          reason: "Armed · Orca",
        },
      })
    );

    render(<App />);
    await screen.findByTestId("rail-voice-type-btn");

    // Toggle shortcut hints via header Keyboard button
    await user.click(
      screen.getByRole("button", { name: /Toggle shortcut badges/i })
    );

    const legend = await screen.findByTestId("shortcut-legend-strip");
    expect(legend).toHaveTextContent("Keyboard Shortcuts");
    expect(legend).toHaveTextContent("Mute Always-On");
    expect(legend).toHaveTextContent("⌥Space");
    expect(legend).toHaveTextContent("Pause Dashcam");
    expect(legend).toHaveTextContent("⌥P");
    expect(legend).toHaveTextContent("Save Clip");
    expect(legend).toHaveTextContent("⌥B");
    expect(legend).toHaveTextContent("Ghost Mode");
    expect(legend).toHaveTextContent("⌘⌥⇧G");
    expect(legend).toHaveTextContent("Screen Preview");
    expect(legend).toHaveTextContent("⌥V");
    expect(legend).toHaveTextContent("Settings");
    expect(legend).toHaveTextContent("⌘,");
    expect(legend).toHaveTextContent("Collapse HUD");
    expect(legend).toHaveTextContent("⌥C");

    // Left rail tiles and PromptBar buttons show crisp inline <Keycap> hints without cluttering narrow top-bar icons
    expect(screen.getByTestId("rail-voice-type-btn")).toHaveTextContent("⌥Space");
    expect(
      screen.getByRole("button", { name: "Save Dashcam clip or session" })
    ).toHaveTextContent("⌥B");
    expect(
      screen.getByRole("button", { name: "Speak to HUD" })
    ).toHaveTextContent("⌥Space");
    expect(
      screen.getByRole("button", { name: "Copy agent brief" })
    ).toHaveTextContent("⌥L");
    expect(
      screen.getByRole("button", { name: "Send prompt with screen" })
    ).toHaveTextContent("⌥A");

    // HUD-local Option shortcuts trigger their corresponding actions using e.code
    fireEvent.keyDown(window, { altKey: true, code: "KeyP", key: "π" });
    await waitFor(() => {
      expect(mockApi.setDashcamPaused).toHaveBeenCalledWith(true);
    });

    fireEvent.keyDown(window, { altKey: true, code: "KeyB", key: "∫" });
    expect(await screen.findByTestId("dashcam-save-popover")).toBeInTheDocument();
  });

  it("opens and closes Transcript via rail button and Alt+3 without pausing Always-On Voice Type, and reconciles desynced close", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.setCallMode.mockImplementation(async (enabled: boolean) => enabled);
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        callMicActive: false,
        alwaysOnVoice: {
          enabled: true,
          muted: false,
          armed: true,
          active: false,
          reason: "Armed · Antigravity",
        },
      })
    );

    render(<App />);
    const voiceTile = await screen.findByTestId("rail-voice-type-btn");
    expect(voiceTile).toHaveTextContent("Mic On");
    expect(voiceTile).toHaveAttribute("data-mic-state", "unmuted");

    // 1. Click Transcript rail button -> opens drawer with "You" mic off while Voice Type stays Mic On
    const transcriptBtn = screen.getByTestId("rail-transcript-btn");
    await user.click(transcriptBtn);
    await screen.findByTestId("transcript-drawer-root");
    expect(mockApi.setCallMode).toHaveBeenCalledWith(true);
    expect(screen.getByTestId("transcript-you-mic-btn")).toHaveAttribute(
      "aria-pressed",
      "false"
    );
    expect(
      screen.queryByTestId("transcript-mic-paused-banner")
    ).not.toBeInTheDocument();
    expect(screen.getByTestId("rail-voice-type-btn")).toHaveAttribute(
      "data-mic-state",
      "unmuted"
    );
    expect(screen.getByTestId("rail-voice-type-btn")).toHaveTextContent("Mic On");

    // 2. Toggle off via global ⌥3 (`transcriptToggled`) -> closes drawer and calls setCallMode(false)
    emitHudEvent({ type: "transcriptToggled" });
    await waitFor(() => {
      expect(
        screen.queryByTestId("transcript-drawer-root")
      ).not.toBeInTheDocument();
      expect(mockApi.setCallMode).toHaveBeenCalledWith(false);
    });

    // 3. Open via ⌥3, then simulate backend callActive diverging to false before closing ->
    //    closing must STILL call setCallMode(false) to reconcile backend state cleanly.
    mockApi.setCallMode.mockClear();
    emitHudEvent({ type: "transcriptToggled" });
    await screen.findByTestId("transcript-drawer-root");

    emitHudEvent({
      type: "callStateChanged",
      data: {
        active: false,
        micActive: false,
        autoAnswer: false,
        level: 0,
        message: null,
      },
    });
    emitHudEvent({ type: "transcriptToggled" });
    await waitFor(() => {
      expect(
        screen.queryByTestId("transcript-drawer-root")
      ).not.toBeInTheDocument();
      expect(mockApi.setCallMode).toHaveBeenCalledWith(false);
    });
  });

  it("shows amber Paused state when Transcript You mic is enabled and reclaims mic in 1 click from the Voice rail tile", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.toggleCallMic.mockResolvedValueOnce(true);
    mockApi.setCallMicActive.mockResolvedValueOnce(false);
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: true,
        callMicActive: false,
        alwaysOnVoice: {
          enabled: true,
          muted: false,
          armed: true,
          active: false,
          reason: "Armed · Antigravity",
        },
      })
    );

    render(<App />);
    await screen.findByTestId("transcript-drawer-root");

    // Enable explicit "You" mic inside Transcript drawer
    const youMicBtn = screen.getByTestId("transcript-you-mic-btn");
    await user.click(youMicBtn);
    expect(mockApi.toggleCallMic).toHaveBeenCalledTimes(1);

    // Backend notifies callMicActive=true and Always-On paused for Transcript mic
    emitHudEvent({
      type: "callStateChanged",
      data: {
        active: true,
        micActive: true,
        autoAnswer: false,
        level: 0,
        message: "Also transcribing your mic (You)",
      },
    });
    emitHudEvent({
      type: "alwaysOnVoiceStatusChanged",
      data: {
        enabled: true,
        muted: false,
        armed: false,
        active: false,
        pauseReason: "transcriptMic",
        reason: "Paused · Transcript mic active",
      },
    });

    await waitFor(() => {
      expect(
        screen.getByTestId("transcript-mic-paused-banner")
      ).toHaveTextContent(/Voice Type paused/i);
      const voiceTile = screen.getByTestId("rail-voice-type-btn");
      expect(voiceTile).toHaveTextContent("Paused");
      expect(voiceTile).toHaveAttribute("data-mic-state", "paused");
      expect(voiceTile.className).toContain("border-amber-400");
      expect(voiceTile).toHaveAttribute(
        "title",
        expect.stringContaining("Paused · Transcript mic active")
      );
    });

    // Clicking the amber Paused Voice rail tile reclaims the mic (setCallMicActive(false))
    // instead of muting Always-On Voice Type!
    await user.click(screen.getByTestId("rail-voice-type-btn"));
    expect(mockApi.setCallMicActive).toHaveBeenCalledWith(false);
    expect(mockApi.toggleAlwaysOnVoiceMute).not.toHaveBeenCalled();

    // Backend confirms reclaim -> rail returns to green Mic On while Transcript drawer stays open
    emitHudEvent({
      type: "callStateChanged",
      data: {
        active: true,
        micActive: false,
        autoAnswer: false,
        level: 0,
        message: "Listening to call audio only (Them)",
      },
    });
    emitHudEvent({
      type: "alwaysOnVoiceStatusChanged",
      data: {
        enabled: true,
        muted: false,
        armed: true,
        active: false,
        reason: "Armed · Antigravity",
      },
    });

    await waitFor(() => {
      const voiceTile = screen.getByTestId("rail-voice-type-btn");
      expect(voiceTile).toHaveTextContent("Mic On");
      expect(voiceTile).toHaveAttribute("data-mic-state", "unmuted");
      expect(
        screen.queryByTestId("transcript-mic-paused-banner")
      ).not.toBeInTheDocument();
      expect(screen.getByTestId("transcript-drawer-root")).toBeInTheDocument();
    });
  });
});
