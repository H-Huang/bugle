import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { HudCard } from "../types";
import {
  createBootstrap,
  createDefaultSettings,
  emitHudEvent,
  isoAt,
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

describe("Record Mode End-to-End UI Workflows", () => {
  beforeEach(() => {
    resetHudAppMocks();
  });

  it("starts quiet with Auto OFF and merges same-speaker chunks + inline interim seamlessly", async () => {
    render(<App />);

    await screen.findByTestId("record-transcript-viewport");
    // In Transcript mode with no answer cards below, the transcript expands to fill the HUD body
    // instead of leaving an empty placeholder feed below it.
    expect(screen.queryByText("Recording transcript is live")).not.toBeInTheDocument();

    // Auto button exists and starts OFF (no automatic AI calls even when questions arrive)
    const autoBtn = screen.getByRole("button", {
      name: /Toggle automatic question answering/i,
    });
    expect(autoBtn.title).toMatch(/Auto-assist OFF/i);

    // Layout stability before speech arrives: flexible fill-height viewport (never clips PromptBar) +
    // stable scrollbar gutter, pre-mounted hint strip, and pre-mounted (disabled) Copy/Clear controls.
    const viewport = screen.getByTestId("record-transcript-viewport");
    expect(viewport.className).toContain("min-h-0");
    expect(viewport.className).toContain("flex-1");
    expect(viewport.className).toContain("hud-scroll-stable");
    expect(
      screen.getByText(/Click any line to ask, critique, or explain/i)
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Copy full transcript" })
    ).toBeDisabled();
    expect(
      screen.getByRole("button", { name: "Clear transcript" })
    ).toBeDisabled();

    // Emit two consecutive chunks from Speaker 1 within a continuous turn
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-1", 0, "Can we cut Redis p99 latency"),
    });
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-2", 3_500, "before the Friday release?"),
    });

    // Both chunks merge seamlessly into 1 section and header actions enable without shifting layout
    await screen.findByText(
      "Can we cut Redis p99 latency before the Friday release?"
    );
    expect(screen.getByText("1 section")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Copy full transcript" })
    ).toBeEnabled();
    expect(
      screen.getByRole("button", { name: "Clear transcript" })
    ).toBeEnabled();

    // Zero automatic Copilot calls were triggered
    expect(mockApi.askCallCopilot).not.toHaveBeenCalled();
    expect(mockApi.captureAndAsk).not.toHaveBeenCalled();

    // Live interim caption with rolling overlap appends inline without duplicating "Friday release"
    // and without flashing a highlight border/background on the row.
    emitHudEvent({
      type: "callTranscriptInterim",
      data: {
        speaker: "system",
        text: "Friday release and keep memory flat",
        latencyMs: 38,
      },
    });
    const inlineTail = await screen.findByText("and keep memory flat");
    expect(screen.getByText("38ms")).toBeInTheDocument();
    const liveRow = inlineTail.closest("[data-segment-id]") as HTMLElement;
    expect(liveRow.className).toContain("border-transparent");
    expect(liveRow.className).not.toContain("bg-emerald-500/");
    expect(inlineTail.className).not.toContain("italic");

    // Standalone user interim renders in the exact same unhighlighted chrome as confirmed rows
    emitHudEvent({
      type: "callTranscriptInterim",
      data: {
        speaker: "user",
        text: "Yes, I will benchmark",
        latencyMs: 41,
      },
    });
    const userDraft = await screen.findByText("Yes, I will benchmark");
    const userDraftRow = userDraft.closest("[data-segment-id]") as HTMLElement;
    expect(userDraftRow.className).toContain("border-transparent");
    expect(userDraftRow.className).not.toContain("bg-sky-500/");
    expect(userDraft.className).not.toContain("italic");

    // Different speaker ("You") confirms cleanly in place
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-3", 5_000, "Yes, I will benchmark pipelining today.", {
        speaker: "user",
        source: "vad",
        speakerId: null,
        speakerLabel: null,
        speakerColor: null,
      }),
    });
    await screen.findByText("Yes, I will benchmark pipelining today.");
    expect(screen.getByText("2 sections")).toBeInTheDocument();
  });

  it("supports flagging sections and phrases, filtering Flagged, and passing flags into Q&A", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-1", 0, "We saw a 450ms spike on the checkout Redis shard."),
    });
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-2", 7_000, "Let us review the Q4 hiring budget next."),
    });

    await screen.findByText("We saw a 450ms spike on the checkout Redis shard.");
    await screen.findByText("Let us review the Q4 hiring budget next.");

    // 1. Flag the first section via its row flag button (zero AI calls)
    const flagButtons = screen.getAllByRole("button", { name: "Flag section" });
    await user.click(flagButtons[0]);

    expect(mockApi.askCallCopilot).not.toHaveBeenCalled();
    expect(mockApi.captureAndAsk).not.toHaveBeenCalled();

    // Filter pill, Flagged (1) action button, and PromptBar context banner all appear
    expect(
      screen.getAllByRole("button", { name: "Flagged (1)" })
    ).toHaveLength(2);
    expect(
      screen.getByText(/1 flagged excerpt attached to your next question/i)
    ).toBeInTheDocument();

    // 2. Highlight a specific phrase inside section 2 and click Flag
    const sec2Node = screen.getByText("Let us review the Q4 hiring budget next.");
    const textNode = sec2Node.firstChild!;
    const range = document.createRange();
    range.setStart(textNode, 18); // "Q4 hiring budget"
    range.setEnd(textNode, 34);
    const sel = window.getSelection()!;
    sel.removeAllRanges();
    sel.addRange(range);
    fireEvent.mouseUp(document);

    const phraseFlagBtn = await screen.findByTitle(
      /Bookmark this phrase \(no AI call yet\)/i
    );
    await user.click(phraseFlagBtn);

    // Inline amber <mark> highlights the flagged phrase inside the section
    const marks = document.querySelectorAll("mark");
    expect(marks).toHaveLength(1);
    expect(marks[0].textContent).toBe("Q4 hiring budget");

    // 3. Switch filter to Flagged (2) and verify Copy copies only flagged items
    const flagged2Btns = screen.getAllByRole("button", { name: "Flagged (2)" });
    expect(flagged2Btns).toHaveLength(2);
    const flaggedFilterPill = flagged2Btns.find((b) => !b.title)!;
    await user.click(flaggedFilterPill);
    const copyBtn = screen.getByRole("button", { name: "Copy flagged excerpts" });
    await user.click(copyBtn);
    expect(mockApi.copyToClipboard).toHaveBeenCalledWith(
      expect.stringContaining("Q4 hiring budget")
    );

    // 4. Ask a custom question via PromptBar -> sends both flagged excerpts!
    const input = screen.getByLabelText("Prompt input");
    await user.type(input, "Explain both flagged items{Enter}");
    await waitFor(() => {
      expect(mockApi.captureAndAsk).toHaveBeenCalledWith(
        "Explain both flagged items",
        [
          "Speaker 1: We saw a 450ms spike on the checkout Redis shard.",
          "Speaker 1: Q4 hiring budget",
        ]
      );
    });

    // 5. Click the on-demand Flagged (2) action button -> calls askCallCopilot("flagged", [...])
    const actionButtons = screen.getAllByRole("button", { name: /Flagged \(2\)/i });
    const explainFlaggedBtn = actionButtons.find((b) =>
      b.title.includes("Break down all flagged")
    )!;
    await user.click(explainFlaggedBtn);
    expect(mockApi.askCallCopilot).toHaveBeenCalledWith("flagged", [
      "Speaker 1: We saw a 450ms spike on the checkout Redis shard.",
      "Speaker 1: Q4 hiring budget",
    ]);

    // Simulate streamed Record Q&A card arriving and rendering in the feed
    emitHudEvent({
      type: "cardUpserted",
      data: {
        id: "card-qa-1",
        title: "Record · Flagged Breakdown (gpt-4.1-mini)",
        markdown: "### Flagged Moments Explained\n- Redis shard p99 spike.",
        source: "call:flagged",
        status: "done",
        createdAt: isoAt(9_000),
        updatedAt: isoAt(9_000),
        actions: [],
      },
    });
    await screen.findByText("Flagged Recap");
    await screen.findByText(/Redis shard p99 spike/i);
  });

  it("expands inline action tray on section click (no auto-AI), runs Critique or custom question, switches lenses, and closes on Esc", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-10", 0, "Zero-copy ring buffers avoid GC pauses."),
    });
    const rowText = await screen.findByText(
      "Zero-copy ring buffers avoid GC pauses."
    );

    // 1. Click section -> expands inline action tray with zero AI calls yet
    await user.click(rowText);
    await screen.findByLabelText("Transcript text actions");
    expect(mockApi.inspectCallTranscript).not.toHaveBeenCalled();
    expect(screen.queryByText("Deep-Dive Reader")).not.toBeInTheDocument();

    // 2. Pick "Critique" -> opens Deep-Dive Reader directly on the critique lens
    await user.click(screen.getByRole("button", { name: "Critique" }));
    await screen.findByText("Deep-Dive Reader");
    expect(mockApi.inspectCallTranscript).toHaveBeenCalledWith(
      expect.objectContaining({
        segmentId: "seg-10",
        excerpt: "Zero-copy ring buffers avoid GC pauses.",
        lens: "critique",
      })
    );
    await screen.findByText(/Deep Dive \(critique\)/i);

    // 3. Switch lens to "Risks" inside the Deep-Dive Reader
    await user.click(screen.getByRole("button", { name: "Risks" }));
    expect(mockApi.inspectCallTranscript).toHaveBeenCalledWith(
      expect.objectContaining({
        segmentId: "seg-10",
        lens: "risks",
      })
    );

    // 4. Submit a custom follow-up question inside the Deep-Dive Reader
    const followUp = screen.getByPlaceholderText(
      /Ask more about this part of the recording/i
    );
    await user.type(followUp, "How does this compare to channels?{Enter}");
    await waitFor(() => {
      expect(mockApi.inspectCallTranscript).toHaveBeenCalledWith(
        expect.objectContaining({
          segmentId: "seg-10",
          lens: "custom",
          customQuestion: "How does this compare to channels?",
        })
      );
    });

    // 5. Pressing Escape closes the Deep-Dive Reader cleanly
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByText("Deep-Dive Reader")).not.toBeInTheDocument();
    });

    // 6. Click section again and ask a custom question directly from the inline tray
    await user.click(
      screen.getByText("Zero-copy ring buffers avoid GC pauses.")
    );
    const inlineInput = await screen.findByLabelText(
      "Ask or instruct about this excerpt"
    );
    await user.type(inlineInput, "What is the biggest flaw with this claim?{Enter}");
    await waitFor(() => {
      expect(mockApi.inspectCallTranscript).toHaveBeenCalledWith(
        expect.objectContaining({
          segmentId: "seg-10",
          excerpt: "Zero-copy ring buffers avoid GC pauses.",
          lens: "custom",
          customQuestion: "What is the biggest flaw with this claim?",
        })
      );
    });
    await screen.findByText("Deep-Dive Reader");
  });

  it("renames & merges diarized speakers and re-merges adjacent sections automatically", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("s1", 0, "First part of the thought", {
        speakerId: "spk-1",
        speakerLabel: "Speaker 1",
        speakerColor: 0,
      }),
    });
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("s2", 2_000, "second part misclustered briefly", {
        speakerId: "spk-2",
        speakerLabel: "Speaker 2",
        speakerColor: 1,
      }),
    });

    await screen.findByText("2 sections");

    // Click Speaker 1 badge -> rename to "Alice"
    await user.click(screen.getByRole("button", { name: "Speaker 1" }));
    const nameInput = await screen.findByPlaceholderText(/Name speaker/i);
    await user.clear(nameInput);
    await user.type(nameInput, "Alice");
    await user.click(screen.getByRole("button", { name: "Save" }));
    expect(mockApi.renameCallSpeaker).toHaveBeenCalledWith("spk-1", "Alice");

    emitHudEvent({
      type: "speakerRenamed",
      data: { speakerId: "spk-1", label: "Alice" },
    });
    await screen.findByRole("button", { name: "Alice" });

    // Click Speaker 2 badge -> merge into Alice -> backend emits speakersMerged -> sections collapse to 1!
    await user.click(screen.getByRole("button", { name: "Speaker 2" }));
    const mergeBtn = screen.getByTitle(/Combine Speaker 2 into Alice/i);
    await user.click(mergeBtn);
    expect(mockApi.mergeCallSpeakers).toHaveBeenCalledWith("spk-2", "spk-1");

    emitHudEvent({
      type: "speakersMerged",
      data: {
        sourceId: "spk-2",
        targetId: "spk-1",
        targetLabel: "Alice",
        targetColor: 0,
      },
    });
    await screen.findByText(
      "First part of the thought second part misclustered briefly"
    );
    expect(screen.getByText("1 section")).toBeInTheDocument();
  });

  it("supports reporting misheard audio and clearing transcripts + flags cleanly", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("s1", 0, "Deploy cargo clippy to prod"),
    });
    await screen.findByText("Deploy cargo clippy to prod");

    // Open mishear report composer and submit note
    const bugBtns = screen.getAllByRole("button", {
      name: "Report misheard audio to watcher",
    });
    await user.click(bugBtns[0]);
    const noteInput = await screen.findByPlaceholderText(
      /What was actually said/i
    );
    await user.type(noteInput, "I said cargo check{Enter}");
    await waitFor(() => {
      expect(mockApi.flagRecordMishear).toHaveBeenCalledWith({
        expectedNote: "I said cargo check",
        excerpt: null,
      });
    });
    await screen.findByText(/Issue flagged \(18.4s\)/i);

    // Flag section then click Clear transcript -> clears both transcript and flags
    await user.click(screen.getByRole("button", { name: "Flag section" }));
    expect(
      screen.getAllByRole("button", { name: "Flagged (1)" })
    ).toHaveLength(2);

    await user.click(screen.getByRole("button", { name: "Clear transcript" }));
    expect(mockApi.clearTranscripts).toHaveBeenCalledTimes(1);
    await screen.findByText("Waiting for speech...");
    expect(
      screen.queryByRole("button", { name: /Flagged \(1\)/i })
    ).not.toBeInTheDocument();
  });

  it("copies slim agent briefs from PromptBar without rendering auto-context chip clutter", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    const input = screen.getByLabelText("Prompt input");
    expect(
      screen.queryByRole("button", { name: "Context attachment mode" })
    ).not.toBeInTheDocument();

    await user.type(input, "in the HUD, the recording is jittery");

    // 1-click Copy Brief invokes copyAgentBrief with the current draft and shows confirmation toast
    await user.click(screen.getByRole("button", { name: "Copy agent brief" }));
    await waitFor(() => {
      expect(mockApi.copyAgentBrief).toHaveBeenCalledWith({
        prompt: "in the HUD, the recording is jittery",
        flaggedExcerpts: [],
        contextOverride: null,
      });
    });
    await screen.findByText(/Copied agent brief \(Computer HUD · Snap\)/i);

    await user.type(input, "{Enter}");
    await waitFor(() => {
      expect(mockApi.captureAndAsk).toHaveBeenCalledWith(
        "in the HUD, the recording is jittery",
        []
      );
    });
  });

  it("saves the recording transcript to Markdown, updates the same file on re-save, and opens/reveals it", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    const saveBtn = screen.getByRole("button", { name: "Save transcript" });
    expect(saveBtn).toBeDisabled();

    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("s1", 0, "Let's migrate the cache cluster on Tuesday."),
    });
    await screen.findByText("Let's migrate the cache cluster on Tuesday.");
    expect(saveBtn).toBeEnabled();

    // Flag the section before saving
    await user.click(screen.getByRole("button", { name: "Flag section" }));

    // First save creates a new Markdown file with focused window context & flags
    await user.click(saveBtn);
    await waitFor(() => {
      expect(mockApi.saveCallTranscript).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Zoom — Weekly Architecture Sync",
          context: "Zoom — Weekly Architecture Sync",
          includePageContext: true,
          sections: [
            expect.objectContaining({
              speakerLabel: "Speaker 1",
              text: "Let's migrate the cache cluster on Tuesday.",
            }),
          ],
          flaggedExcerpts: [
            {
              speakerLabel: "Speaker 1",
              text: "Let's migrate the cache cluster on Tuesday.",
              isPhrase: false,
            },
          ],
          existingFileName: null,
        })
      );
    });

    await screen.findByText(
      /Saved 2026-12-25_11-40-00_zoom-weekly-architecture-sync\.md/i
    );

    // Open and Folder buttons invoke openSavedTranscript appropriately
    await user.click(screen.getByRole("button", { name: "Open" }));
    expect(mockApi.openSavedTranscript).toHaveBeenCalledWith({
      fileName: "2026-12-25_11-40-00_zoom-weekly-architecture-sync.md",
      reveal: false,
    });

    await user.click(screen.getByRole("button", { name: "Folder" }));
    expect(mockApi.openSavedTranscript).toHaveBeenCalledWith({
      fileName: "2026-12-25_11-40-00_zoom-weekly-architecture-sync.md",
      reveal: true,
    });

    // Adding more speech and saving again updates the same session file
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("s2", 4_500, "Sounds good, I'll handle the runbook.", {
        speaker: "user",
        source: "vad",
        speakerId: "you",
        speakerLabel: "You",
        speakerColor: null,
      }),
    });
    await screen.findByText("Sounds good, I'll handle the runbook.");

    await user.click(saveBtn);
    await waitFor(() => {
      expect(mockApi.saveCallTranscript).toHaveBeenLastCalledWith(
        expect.objectContaining({
          existingFileName:
            "2026-12-25_11-40-00_zoom-weekly-architecture-sync.md",
          sections: [
            expect.objectContaining({ speakerLabel: "Speaker 1" }),
            expect.objectContaining({
              speakerLabel: "You",
              text: "Sounds good, I'll handle the runbook.",
            }),
          ],
        })
      );
    });
  });

  it("supports timed recording with page context capture and auto-saves + stops on Save & Stop", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    // Open Timer popover and start a 5m timed recording with Page context ON
    const timerBtn = screen.getByRole("button", {
      name: "Timed recording and page context capture",
    });
    await user.click(timerBtn);
    expect(await screen.findByText(/Page context ON/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "5m" }));
    await waitFor(() => {
      expect(mockApi.captureRecordingContextSnapshot).toHaveBeenCalledTimes(1);
    });

    // Live transcript arrives during timed recording
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("t1", 0, "Walk through the Redis cluster diagram on screen."),
    });
    await screen.findByText("Walk through the Redis cluster diagram on screen.");

    // Open timer controls and click Save & Stop -> saves transcript + page contexts and stops Record Mode
    await user.click(timerBtn);
    expect(screen.getByText(/1 page/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Save & Stop/i }));
    await waitFor(() => {
      expect(mockApi.saveCallTranscript).toHaveBeenCalledWith(
        expect.objectContaining({
          includePageContext: true,
          pageContexts: [
            expect.objectContaining({
              appName: "Zoom",
              url: "https://docs.example.com/arch-sync",
              text: "Redis cluster migration plan and p99 target.",
            }),
          ],
          sections: [
            expect.objectContaining({
              text: "Walk through the Redis cluster diagram on screen.",
            }),
          ],
        })
      );
    });
    expect(mockApi.setCallMode).toHaveBeenCalledWith(false);

    // Simulate backend emitting callStateChanged(active: false) -> post-stop banner remains visible!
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
    await screen.findByText(
      /Saved 2026-12-25_11-40-00_zoom-weekly-architecture-sync\.md/i
    );
    await user.click(screen.getByRole("button", { name: "Open" }));
    expect(mockApi.openSavedTranscript).toHaveBeenCalledWith({
      fileName: "2026-12-25_11-40-00_zoom-weekly-architecture-sync.md",
      reveal: false,
    });
  });

  it("hides click/context-switch cards in Input Activity Log by default and shows them when enabled in settings", async () => {
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        cards: [
          {
            id: "dict-1",
            title: "Live Dictation",
            markdown: "Let's ship the release notes today.",
            source: "live-dictation",
            status: "done",
            createdAt: isoAt(0),
            updatedAt: isoAt(0),
            actions: [],
          },
          {
            id: "ctx-1",
            title: "Context Switch",
            subtitle: 'Clicked "Deployments"',
            markdown: "Switched to Chrome · GitHub",
            source: "context-switch",
            status: "done",
            createdAt: isoAt(1_000),
            updatedAt: isoAt(1_000),
            actions: [],
          },
        ],
      })
    );

    render(<App />);
    await screen.findByText("Let's ship the release notes today.");
    expect(screen.queryByText("Chrome · GitHub")).not.toBeInTheDocument();

    // Enabling showContextSwitchesInActivityLog immediately reveals context-switch entries
    emitHudEvent({
      type: "settingsUpdated",
      data: {
        ...createDefaultSettings(),
        showContextSwitchesInActivityLog: true,
      },
    });
    await screen.findByText("Chrome · GitHub");
  });

  it("keeps the HUD body uncluttered without redundant Listening or Attach Context action cards", async () => {
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
      })
    );

    render(<App />);
    await screen.findByRole("toolbar", { name: "Dashcam tool dock" });

    // Voice Type lives in the left tool rail and context flows via MCP — no redundant body cards
    expect(
      screen.getByRole("button", { name: /Voice Type tool/i })
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Attach Context/i })
    ).not.toBeInTheDocument();
    expect(screen.queryByTestId("attach-context-tray")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Prompt input")).toBeInTheDocument();
  });

  it("supports fast 3-bullet Define lookup on highlighted transcript terms and rich code blocks in cards", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.inspectCallTranscript.mockImplementation(
      async (args: { segmentId: string; excerpt: string; lens: string }) => {
        const cardId = `inspect-${args.segmentId}-${args.lens}`;
        const card: HudCard = {
          id: cardId,
          title: `Transcript · Quick Define (gpt-4.1-mini)`,
          markdown: [
            "1. **What it is:** Write amplification is when storage writes more physical bytes than the logical payload requested.",
            "2. **Why it matters here:** LSM-tree compaction spikes SSD wear and p99 tail latency under heavy writes.",
            '3. **Natural follow-up:** "Are we hitting compaction stalls on our write path right now?"',
            "",
            "```rust",
            "fn write_amp(physical: u64, logical: u64) -> f64 {",
            "    physical as f64 / logical.max(1) as f64",
            "}",
            "```",
          ].join("\n"),
          source: `call-inspect:${args.segmentId}:${args.lens}`,
          status: "done",
          createdAt: isoAt(6_000),
          updatedAt: isoAt(6_000),
          actions: [],
        };
        queueMicrotask(() => emitHudEvent({ type: "cardUpserted", data: card }));
        return cardId;
      }
    );

    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-term", 0, "Our LSM storage is suffering from write amplification."),
    });
    const row = await screen.findByText(
      "Our LSM storage is suffering from write amplification."
    );

    // Highlight "write amplification" in the live transcript
    const textNode = row.firstChild!;
    const range = document.createRange();
    range.setStart(textNode, 34);
    range.setEnd(textNode, 53);
    const sel = window.getSelection()!;
    sel.removeAllRanges();
    sel.addRange(range);
    fireEvent.mouseUp(document);

    // Click Define in the phrase popover
    const defineBtn = await screen.findByRole("button", { name: "Define" });
    await user.click(defineBtn);

    await waitFor(() => {
      expect(mockApi.inspectCallTranscript).toHaveBeenCalledWith(
        expect.objectContaining({
          excerpt: "write amplification",
          lens: "define",
        })
      );
    });

    // Verify 3-bullet card and rich Rust code block render + Copy button works
    await screen.findByText(/What it is:/i);
    expect(screen.getByText(/Why it matters here:/i)).toBeInTheDocument();
    expect(screen.getByText(/Natural follow-up:/i)).toBeInTheDocument();
    expect(await screen.findByText("Rust")).toBeInTheDocument();

    const copyCodeBtn = screen.getByRole("button", { name: "Copy Rust code" });
    await user.click(copyCodeBtn);
    expect(mockApi.copyToClipboard).toHaveBeenCalledWith(
      [
        "fn write_amp(physical: u64, logical: u64) -> f64 {",
        "    physical as f64 / logical.max(1) as f64",
        "}",
      ].join("\n")
    );
  });

  it("preserves flagged excerpts on live interim rows when subsequent finalized transcripts arrive", async () => {
    const user = userEvent.setup();
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    // Stream a standalone live interim utterance and highlight a phrase on it
    emitHudEvent({
      type: "callTranscriptInterim",
      data: {
        speaker: "system",
        text: "We need to check the quorum timeout on leader election.",
        latencyMs: 38,
      },
    });
    const interimText = await screen.findByText(
      /quorum timeout on leader election/i
    );
    const textNode = interimText.firstChild!;
    const range = document.createRange();
    range.setStart(textNode, 21);
    range.setEnd(textNode, 35);
    const sel = window.getSelection()!;
    sel.removeAllRanges();
    sel.addRange(range);
    fireEvent.mouseUp(document);

    // Flag the highlighted phrase on the live interim row
    const flagBtn = await screen.findByRole("button", { name: "Flag" });
    await user.click(flagBtn);

    // Verify 1 flag is attached
    expect(
      await screen.findAllByRole("button", { name: "Flagged (1)" })
    ).toHaveLength(2);
    expect(
      screen.getByText(/1 flagged excerpt attached to your next question/i)
    ).toBeInTheDocument();

    // Now a finalized segment arrives — the synthetic interim flag MUST survive!
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-final-1", 2_000, "We need to check the quorum timeout on leader election."),
    });
    await screen.findByText("We need to check the quorum timeout on leader election.");
    expect(
      screen.getAllByRole("button", { name: "Flagged (1)" })
    ).toHaveLength(2);
    expect(
      screen.getByText(/1 flagged excerpt attached to your next question/i)
    ).toBeInTheDocument();
  });

  it("auto-focuses lazy MishearReportComposer on open (closing on Escape) and preserves expanded tail row draft when a new section arrives", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("tail-1", 0, "Initial discussion about raft snapshots.", {
        speakerId: "spk-1",
        speakerLabel: "Speaker 1",
        speakerColor: 0,
      }),
    });
    const firstRow = await screen.findByText("Initial discussion about raft snapshots.");

    // Open MishearReportComposer -> auto-focuses excerpt input on mount and closes on Escape
    const bugBtns = screen.getAllByRole("button", {
      name: "Report misheard audio to watcher",
    });
    await user.click(bugBtns[0]);
    const excerptInput = await screen.findByLabelText("Misheard word or phrase");
    await waitFor(() => {
      expect(excerptInput).toHaveFocus();
    });
    await user.keyboard("{Escape}");
    await waitFor(() => {
      expect(screen.queryByTestId("record-mishear-composer")).not.toBeInTheDocument();
    });

    // Click the tail finalized row to expand InlineExcerptActions and type an unsent draft
    await user.click(firstRow);
    const draftInput = await screen.findByPlaceholderText(
      /Ask, critique, or type an instruction/i
    );
    await user.type(draftInput, "Compare snapshot compaction costs");
    expect(draftInput).toHaveValue("Compare snapshot compaction costs");

    // A new finalized section arrives from another speaker (moving tail-1 out of the last slot):
    // tail-1 MUST stay mounted and keep its local draft intact.
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("tail-2", 6_000, "Follow-up point about WAL replay.", {
        speaker: "user",
        source: "vad",
        speakerId: "you",
        speakerLabel: "You",
        speakerColor: null,
      }),
    });
    await screen.findByText("Follow-up point about WAL replay.");
    expect(
      screen.getByPlaceholderText(/Ask, critique, or type an instruction/i)
    ).toHaveValue("Compare snapshot compaction costs");
  });
});
