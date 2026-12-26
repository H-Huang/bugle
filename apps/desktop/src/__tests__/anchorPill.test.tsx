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

  it("renders Highlight-to-Ask pill and invokes explain lens", async () => {
    const answered: AnchorPillPayload = {
      ...HIGHLIGHT_PAYLOAD,
      expanded: true,
      activeQuestion: 'Explain "Merkle DAG"',
      answerMarkdown:
        "- **What it is:** A hash-linked directed acyclic graph of edits.",
    };
    mockedApi.anchorPillAsk.mockResolvedValueOnce(answered);

    render(<AnchorPillApp initialPayload={HIGHLIGHT_PAYLOAD} />);

    expect(screen.getByTestId("anchor-highlight-pill")).toBeInTheDocument();
    expect(screen.getByTestId("anchor-highlight-snippet")).toHaveTextContent(
      "“Merkle DAG”"
    );
    fireEvent.click(screen.getByText("Explain"));

    await waitFor(() => {
      expect(mockedApi.anchorPillAsk).toHaveBeenCalledWith({
        question: 'Explain "Merkle DAG"',
        lens: "explain",
      });
      expect(screen.getByTestId("anchor-popover")).toBeInTheDocument();
    });
    expect(screen.getByText("“Merkle DAG”")).toBeInTheDocument();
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
});
