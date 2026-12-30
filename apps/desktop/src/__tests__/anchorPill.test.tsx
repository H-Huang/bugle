import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import AnchorPillApp from "../anchor/AnchorPillApp";
import { api } from "../lib/ipc";
import type { AnchorPillPayload, AnchorPillVoiceEvent } from "../types";

vi.mock("../lib/ipc", () => ({
  api: {
    getAnchorPillState: vi.fn().mockResolvedValue(null),
    anchorPillSetExpanded: vi.fn(),
    anchorPillSetInputFocused: vi.fn().mockResolvedValue(undefined),
    anchorPillToggleDictation: vi.fn().mockResolvedValue(true),
    anchorPillCancelDictation: vi.fn().mockResolvedValue(undefined),
    anchorPillAsk: vi.fn(),
    anchorPillDismiss: vi.fn().mockResolvedValue(undefined),
    anchorPillSendToHud: vi.fn().mockResolvedValue(undefined),
    onAnchorPillState: vi.fn().mockResolvedValue(() => {}),
    onAnchorPillDelta: vi.fn().mockResolvedValue(() => {}),
    onAnchorPillVoice: vi.fn().mockResolvedValue(() => {}),
    copyToClipboard: vi.fn().mockResolvedValue(undefined),
  },
}));

const mockedApi = vi.mocked(api);

const AMBIENT_PAYLOAD: AnchorPillPayload = {
  id: "anchor-1",
  mode: "ambient",
  contextKey: "app:vscode:engine.rs",
  appName: "Visual Studio Code",
  contextBadge: "VS Code · engine.rs",
  windowTitle: "engine.rs — computer-hud",
  selectedText: null,
  primaryQuestion: "Why does rollover drop trailing tokens?",
  secondaryQuestions: [
    "How should I test this edge case?",
    "Any lock ordering risk here?",
  ],
  activeQuestion: "Why does rollover drop trailing tokens?",
  answerMarkdown:
    "- **Cause:** prefix dedup stops at punctuation.\n- **Fix:** normalize before matching.",
  cached: true,
  streaming: false,
  expanded: false,
  apiKeyConfigured: true,
  error: null,
};

const HIGHLIGHT_PAYLOAD: AnchorPillPayload = {
  id: "anchor-2",
  mode: "highlight",
  contextKey: "app:chrome:crdt",
  appName: "Google Chrome",
  contextBadge: 'Google Chrome · "Merkle DAG"',
  windowTitle: "Designing Local-First CRDTs",
  selectedText: "Merkle DAG",
  primaryQuestion: 'Explain "Merkle DAG"',
  secondaryQuestions: [
    'How does "Merkle DAG" apply in this context?',
    "Give a quick concrete example",
  ],
  activeQuestion: "",
  answerMarkdown: "",
  cached: false,
  streaming: false,
  expanded: false,
  apiKeyConfigured: true,
  error: null,
};

describe("AnchorPillApp", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders collapsed ambient pill with +N badge and opens cached popover instantly on click", async () => {
    const expandedPayload: AnchorPillPayload = {
      ...AMBIENT_PAYLOAD,
      expanded: true,
    };
    mockedApi.anchorPillSetExpanded.mockResolvedValueOnce(expandedPayload);

    render(<AnchorPillApp initialPayload={AMBIENT_PAYLOAD} />);

    expect(screen.getByTestId("anchor-ambient-pill")).toBeInTheDocument();
    expect(
      screen.getByText("Why does rollover drop trailing tokens?")
    ).toBeInTheDocument();
    expect(screen.getByText("+2")).toBeInTheDocument();

    fireEvent.click(screen.getByText("Why does rollover drop trailing tokens?"));

    await waitFor(() => {
      expect(mockedApi.anchorPillSetExpanded).toHaveBeenCalledWith(true, false);
      expect(screen.getByTestId("anchor-popover")).toBeInTheDocument();
    });
    expect(screen.getByText("0ms · cached")).toBeInTheDocument();
    expect(screen.getByText("VS Code · engine.rs")).toBeInTheDocument();
    expect(
      screen.getByText("How should I test this edge case?")
    ).toBeInTheDocument();
  });

  it("renders compact Highlight-to-Explain pill and invokes explain lens directly", async () => {
    const answered: AnchorPillPayload = {
      ...HIGHLIGHT_PAYLOAD,
      expanded: true,
      activeQuestion: 'Explain "Merkle DAG"',
      answerMarkdown:
        "- **What it is:** A hash-linked directed acyclic graph of edits.",
    };
    mockedApi.anchorPillAsk.mockResolvedValueOnce(answered);

    render(<AnchorPillApp initialPayload={HIGHLIGHT_PAYLOAD} />);

    const pill = screen.getByTestId("anchor-highlight-pill");
    expect(pill).toBeInTheDocument();
    expect(pill).toHaveTextContent("Explain");
    expect(screen.queryByText("In context")).not.toBeInTheDocument();

    fireEvent.click(pill);

    await waitFor(() => {
      expect(mockedApi.anchorPillAsk).toHaveBeenCalledWith({
        question: 'Explain "Merkle DAG"',
        lens: "explain",
      });
      expect(screen.getByTestId("anchor-popover")).toBeInTheDocument();
    });
    expect(screen.getByText("“Merkle DAG”")).toBeInTheDocument();
  });

  it("dismisses collapsed Highlight-to-Explain pill via inline close button", () => {
    render(<AnchorPillApp initialPayload={HIGHLIGHT_PAYLOAD} />);

    fireEvent.click(screen.getByLabelText("Dismiss explain pill"));
    expect(mockedApi.anchorPillDismiss).toHaveBeenCalledTimes(1);
  });

  it("submits inline follow-up questions, sends to HUD, and dismisses on Escape", async () => {
    const expanded: AnchorPillPayload = {
      ...AMBIENT_PAYLOAD,
      expanded: true,
    };
    const followupRes: AnchorPillPayload = {
      ...expanded,
      cached: false,
      activeQuestion: "Show me a minimal unit test",
      answerMarkdown: "- **Test:** assert `dedup_overlap_prefix` handles commas.",
    };
    mockedApi.anchorPillAsk.mockResolvedValueOnce(followupRes);

    render(<AnchorPillApp initialPayload={expanded} />);

    const input = screen.getByPlaceholderText(
      "Ask a follow-up about this page…"
    );
    fireEvent.change(input, {
      target: { value: "Show me a minimal unit test" },
    });
    fireEvent.submit(input.closest("form")!);

    await waitFor(() => {
      expect(mockedApi.anchorPillAsk).toHaveBeenCalledWith({
        question: "Show me a minimal unit test",
        lens: "custom",
      });
    });
    await screen.findByText(/dedup_overlap_prefix/i);

    fireEvent.click(screen.getByText("Open in HUD"));
    expect(mockedApi.anchorPillSendToHud).toHaveBeenCalledWith(
      "Show me a minimal unit test"
    );

    fireEvent.keyDown(window, { key: "Escape" });
    expect(mockedApi.anchorPillDismiss).toHaveBeenCalledTimes(1);
  });

  it("streams voice dictation directly into the open pill text box, preserves prefix text, and submits cleanly", async () => {
    let voiceHandler: ((evt: AnchorPillVoiceEvent) => void) | null = null;
    mockedApi.onAnchorPillVoice.mockImplementationOnce(async (cb) => {
      voiceHandler = cb;
      return () => {};
    });

    const expanded: AnchorPillPayload = {
      ...AMBIENT_PAYLOAD,
      expanded: true,
    };
    const answered: AnchorPillPayload = {
      ...expanded,
      cached: false,
      activeQuestion: "Why does rollover drop commas?",
      answerMarkdown: "- **Fix:** strip punctuation before dedup.",
    };
    mockedApi.anchorPillAsk.mockResolvedValueOnce(answered);

    render(<AnchorPillApp initialPayload={expanded} />);

    const input = screen.getByPlaceholderText(
      "Ask a follow-up about this page…"
    ) as HTMLInputElement;

    fireEvent.focus(input);
    expect(mockedApi.anchorPillSetInputFocused).toHaveBeenCalledWith(true);

    // Pre-typed prefix stays intact when dictation starts.
    fireEvent.change(input, { target: { value: "Why does" } });

    fireEvent.click(screen.getByTestId("anchor-mic-btn"));
    expect(mockedApi.anchorPillToggleDictation).toHaveBeenCalledTimes(1);

    await waitFor(() => {
      expect(voiceHandler).not.toBeNull();
    });

    act(() => {
      voiceHandler?.({
        state: "listening",
        level: 0.2,
        partialText: "rollover drop",
        message: "Listening — tap ⌥Space or mic to stop",
      });
    });

    expect(input.value).toBe("Why does rollover drop");
    expect(screen.getByTestId("anchor-voice-status")).toHaveTextContent(
      "Listening — tap ⌥Space or mic to stop"
    );

    // Final transcript replaces only the active dictation span while keeping the prefix.
    act(() => {
      voiceHandler?.({
        state: "idle",
        level: 0,
        finalText: "rollover drop commas?",
      });
    });

    expect(input.value).toBe("Why does rollover drop commas?");

    // Starting a second dictation and hitting Enter while listening cancels dictation & submits.
    act(() => {
      voiceHandler?.({
        state: "listening",
        level: 0.15,
      });
    });

    fireEvent.submit(input.closest("form")!);

    await waitFor(() => {
      expect(mockedApi.anchorPillCancelDictation).toHaveBeenCalledTimes(1);
      expect(mockedApi.anchorPillAsk).toHaveBeenCalledWith({
        question: "Why does rollover drop commas?",
        lens: "custom",
      });
    });

    fireEvent.blur(input);
    expect(mockedApi.anchorPillSetInputFocused).toHaveBeenCalledWith(false);
  });

  it("drops queued rAF delta chunks when an authoritative final anchor state arrives", async () => {
    let stateHandler: ((payload: AnchorPillPayload) => void) | null = null;
    let deltaHandler: ((evt: { id: string; delta: string }) => void) | null = null;
    mockedApi.onAnchorPillState.mockImplementationOnce(async (cb) => {
      stateHandler = cb;
      return () => {};
    });
    mockedApi.onAnchorPillDelta.mockImplementationOnce(async (cb) => {
      deltaHandler = cb;
      return () => {};
    });

    const rafCallbacks = new Map<number, FrameRequestCallback>();
    let nextRafId = 1;
    const rafSpy = vi
      .spyOn(window, "requestAnimationFrame")
      .mockImplementation((cb) => {
        const id = nextRafId++;
        rafCallbacks.set(id, cb);
        return id;
      });
    const cancelSpy = vi
      .spyOn(window, "cancelAnimationFrame")
      .mockImplementation((id) => {
        rafCallbacks.delete(id);
      });

    try {
      const streamingPayload: AnchorPillPayload = {
        ...AMBIENT_PAYLOAD,
        expanded: true,
        streaming: true,
        answerMarkdown: "Hello ",
      };
      mockedApi.getAnchorPillState.mockResolvedValueOnce(streamingPayload);
      render(<AnchorPillApp />);
      await waitFor(() => {
        expect(stateHandler).not.toBeNull();
        expect(deltaHandler).not.toBeNull();
      });

      // Queue a trailing token delta (buffered for next animation frame).
      act(() => {
        deltaHandler?.({ id: streamingPayload.id, delta: "world!" });
      });
      expect(rafCallbacks.size).toBe(1);

      // Final authoritative state arrives BEFORE the rAF fires.
      act(() => {
        stateHandler?.({
          ...streamingPayload,
          streaming: false,
          answerMarkdown: "Hello world!",
        });
      });

      // Pending rAF was cancelled; even if any remaining callback ran, text is not duplicated.
      expect(cancelSpy).toHaveBeenCalledTimes(1);
      act(() => {
        for (const cb of Array.from(rafCallbacks.values())) {
          cb(performance.now());
        }
      });

      expect(screen.getByText("Hello world!")).toBeInTheDocument();
      expect(screen.queryByText(/Hello world!world!/)).not.toBeInTheDocument();
    } finally {
      rafSpy.mockRestore();
      cancelSpy.mockRestore();
    }
  });

  it("ignores stale anchorPillAsk response if a newer state event or dismiss arrived first", async () => {
    let stateHandler: ((payload: AnchorPillPayload) => void) | null = null;
    mockedApi.onAnchorPillState.mockImplementationOnce(async (cb) => {
      stateHandler = cb;
      return () => {};
    });

    let resolveAsk!: (payload: AnchorPillPayload) => void;
    mockedApi.anchorPillAsk.mockImplementationOnce(
      () =>
        new Promise<AnchorPillPayload>((resolve) => {
          resolveAsk = resolve;
        })
    );

    const uncachedAmbient: AnchorPillPayload = {
      ...AMBIENT_PAYLOAD,
      cached: false,
      answerMarkdown: "",
      expanded: false,
    };
    mockedApi.getAnchorPillState.mockResolvedValueOnce(uncachedAmbient);

    render(<AnchorPillApp />);
    await waitFor(() => {
      expect(screen.getByTestId("anchor-ambient-pill")).toBeInTheDocument();
      expect(stateHandler).not.toBeNull();
    });

    fireEvent.click(screen.getByText(uncachedAmbient.primaryQuestion));
    await waitFor(() => {
      expect(mockedApi.anchorPillAsk).toHaveBeenCalledTimes(1);
    });

    // Authoritative final state arrives before the invoke promise resolves.
    act(() => {
      stateHandler?.({
        ...uncachedAmbient,
        expanded: true,
        streaming: false,
        answerMarkdown: "Authoritative completed answer.",
      });
    });
    expect(
      screen.getByText("Authoritative completed answer.")
    ).toBeInTheDocument();

    // Delayed invoke resolves with the initial streaming snapshot — must NOT overwrite.
    await act(async () => {
      resolveAsk({
        ...uncachedAmbient,
        expanded: true,
        streaming: true,
        answerMarkdown: "",
      });
    });
    expect(
      screen.getByText("Authoritative completed answer.")
    ).toBeInTheDocument();
  });

  it("cancels transcribing voice and ignores late finalText when user types manually", async () => {
    let voiceHandler: ((evt: AnchorPillVoiceEvent) => void) | null = null;
    mockedApi.onAnchorPillVoice.mockImplementationOnce(async (cb) => {
      voiceHandler = cb;
      return () => {};
    });

    const expanded: AnchorPillPayload = {
      ...AMBIENT_PAYLOAD,
      expanded: true,
    };
    render(<AnchorPillApp initialPayload={expanded} />);
    const input = screen.getByPlaceholderText(
      "Ask a follow-up about this page…"
    ) as HTMLInputElement;
    await waitFor(() => {
      expect(voiceHandler).not.toBeNull();
    });

    act(() => {
      voiceHandler?.({
        state: "transcribing",
        level: 0.1,
        partialText: "old voice",
      });
    });

    // User overrides input while Whisper is still transcribing.
    fireEvent.change(input, { target: { value: "My typed question" } });
    expect(mockedApi.anchorPillCancelDictation).toHaveBeenCalledTimes(1);
    expect(input.value).toBe("My typed question");

    // Late idle event with finalText from cancelled transcription must NOT overwrite user text.
    act(() => {
      voiceHandler?.({
        state: "idle",
        level: 0,
        finalText: "old voice finalized",
      });
    });
    expect(input.value).toBe("My typed question");
  });

  it("ignores in-flight 15Hz level ticks and late finalText after manual typing or submit while listening", async () => {
    let voiceHandler: ((evt: AnchorPillVoiceEvent) => void) | null = null;
    mockedApi.onAnchorPillVoice.mockImplementationOnce(async (cb) => {
      voiceHandler = cb;
      return () => {};
    });

    const expanded: AnchorPillPayload = {
      ...AMBIENT_PAYLOAD,
      expanded: true,
    };
    mockedApi.anchorPillAsk.mockResolvedValueOnce({
      ...expanded,
      activeQuestion: "Typed while listening",
      answerMarkdown: "Answered.",
    });

    render(<AnchorPillApp initialPayload={expanded} />);
    const input = screen.getByPlaceholderText(
      "Ask a follow-up about this page…"
    ) as HTMLInputElement;
    await waitFor(() => {
      expect(voiceHandler).not.toBeNull();
    });

    // Start listening
    act(() => {
      voiceHandler?.({
        state: "listening",
        level: 0.1,
        message: "Listening — speak now",
      });
    });

    // User types manually -> cancels dictation
    fireEvent.change(input, { target: { value: "Typed while listening" } });
    expect(mockedApi.anchorPillCancelDictation).toHaveBeenCalledTimes(1);

    // In-flight 15Hz audio meter tick (`message` omitted, `partialText` omitted) must NOT re-arm voice
    act(() => {
      voiceHandler?.({
        state: "listening",
        level: 0.35,
      });
    });
    // Followed by late partialText and late idle finalText from the cancelled session
    act(() => {
      voiceHandler?.({
        state: "listening",
        level: 0.2,
        partialText: "stale mic audio",
      });
      voiceHandler?.({
        state: "idle",
        level: 0,
        finalText: "stale mic final",
      });
    });
    expect(input.value).toBe("Typed while listening");

    // Genuine fresh listening session (`message` present, no partialText) re-arms voice
    act(() => {
      voiceHandler?.({
        state: "listening",
        level: 0.05,
        message: "Listening — tap mic to stop",
      });
    });

    // User hits Enter to submit while listening -> cancels dictation and clears input
    fireEvent.submit(input.closest("form")!);
    await waitFor(() => {
      expect(mockedApi.anchorPillCancelDictation).toHaveBeenCalledTimes(2);
    });
    expect(input.value).toBe("");

    // Late idle finalText after submit must NOT repopulate the cleared input
    act(() => {
      voiceHandler?.({
        state: "idle",
        level: 0,
        finalText: "late trailing words",
      });
    });
    expect(input.value).toBe("");
  });

  it("blocks Enter submission while streaming and suppresses late voice events after dismiss", async () => {
    let stateHandler: ((payload: AnchorPillPayload) => void) | null = null;
    let voiceHandler:
      | ((evt: {
          state: "idle" | "listening" | "transcribing" | "error";
          level?: number;
          partialText?: string | null;
          finalText?: string | null;
          message?: string | null;
        }) => void)
      | null = null;
    mockedApi.onAnchorPillState.mockImplementationOnce(async (cb) => {
      stateHandler = cb;
      return () => {};
    });
    mockedApi.onAnchorPillVoice.mockImplementationOnce(async (cb) => {
      voiceHandler = cb;
      return () => {};
    });
    const streamingPayload: AnchorPillPayload = {
      ...AMBIENT_PAYLOAD,
      expanded: true,
      streaming: true,
      answerMarkdown: "Working...",
    };
    mockedApi.getAnchorPillState.mockResolvedValueOnce(streamingPayload);

    render(<AnchorPillApp />);
    const input = (await screen.findByPlaceholderText(
      "Ask a follow-up about this page…"
    )) as HTMLInputElement;
    fireEvent.change(input, { target: { value: "Concurrent question?" } });

    // Submitting form via Enter while streaming must be ignored.
    fireEvent.submit(input.closest("form")!);
    expect(mockedApi.anchorPillAsk).not.toHaveBeenCalled();
    expect(input.value).toBe("Concurrent question?");

    // Start listening, then dismiss via Escape; late idle finalText must not leak into next open.
    act(() => {
      voiceHandler?.({
        state: "listening",
        level: 0.2,
        message: "Listening",
      });
    });
    fireEvent.keyDown(window, { key: "Escape" });
    expect(mockedApi.anchorPillDismiss).toHaveBeenCalledTimes(1);

    act(() => {
      voiceHandler?.({
        state: "idle",
        level: 0,
        finalText: "stale dictated phrase",
      });
    });

    // Reopen expanded pill -> input must be empty, not polluted by late dismissed voice event.
    act(() => {
      stateHandler?.({
        ...AMBIENT_PAYLOAD,
        expanded: true,
        streaming: false,
      });
    });
    const reopenedInput = (await screen.findByPlaceholderText(
      "Ask a follow-up about this page…"
    )) as HTMLInputElement;
    expect(reopenedInput.value).toBe("");
  });
});
