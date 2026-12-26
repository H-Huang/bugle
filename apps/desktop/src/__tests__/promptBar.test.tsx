import { act, fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { PromptBarVoiceEvent } from "../types";

const voiceListeners = new Set<(evt: PromptBarVoiceEvent) => void>();
const setPromptBarFocusedMock = vi.fn().mockResolvedValue(undefined);
const cancelPromptBarDictationMock = vi.fn().mockResolvedValue(undefined);

vi.mock("../lib/ipc", () => ({
  api: {
    setPromptBarFocused: (...args: unknown[]) =>
      setPromptBarFocusedMock(...args),
    cancelPromptBarDictation: (...args: unknown[]) =>
      cancelPromptBarDictationMock(...args),
    onPromptBarVoice: (cb: (evt: PromptBarVoiceEvent) => void) => {
      voiceListeners.add(cb);
      return Promise.resolve(() => {
        voiceListeners.delete(cb);
      });
    },
  },
}));

import { PromptBar } from "../tools/PromptBar";

function emitVoice(evt: PromptBarVoiceEvent) {
  for (const cb of voiceListeners) {
    cb(evt);
  }
}

describe("PromptBar focus-aware voice dictation", () => {
  beforeEach(() => {
    voiceListeners.clear();
    setPromptBarFocusedMock.mockClear();
    cancelPromptBarDictationMock.mockClear();
  });

  it("notifies backend on input focus/blur and streams dictation with prefix preservation", async () => {
    const onSubmitPrompt = vi.fn().mockResolvedValue(undefined);
    render(
      <PromptBar
        voiceState="idle"
        callActive={false}
        isStreaming={false}
        pttHotkeyLabel="⌥Space"
        captureAskHotkeyLabel="⌘⇧A"
        codePresets={[]}
        onToggleVoice={vi.fn()}
        onSubmitPrompt={onSubmitPrompt}
        onCancelStream={vi.fn()}
        onSelectPreset={vi.fn()}
      />
    );

    const input = screen.getByLabelText("Prompt input") as HTMLInputElement;
    fireEvent.focus(input);
    expect(setPromptBarFocusedMock).toHaveBeenCalledWith(true);

    // Pre-existing typed prefix is preserved as Whisper partials stream in.
    fireEvent.change(input, { target: { value: "Summarize:" } });
    act(() => {
      emitVoice({ state: "listening", partialText: "what have I been" });
    });
    expect(input.value).toBe("Summarize: what have I been");

    act(() => {
      emitVoice({
        state: "idle",
        finalText: "what have I been working on?",
        autoSubmit: false,
      });
    });
    expect(input.value).toBe("Summarize: what have I been working on?");
    expect(onSubmitPrompt).not.toHaveBeenCalled();

    fireEvent.blur(input);
    expect(setPromptBarFocusedMock).toHaveBeenCalledWith(false);
  });

  it("auto-submits finalized Always-On dictation and cancels if user manually edits", async () => {
    const onSubmitPrompt = vi.fn().mockResolvedValue(undefined);
    render(
      <PromptBar
        voiceState="listening"
        callActive={false}
        isStreaming={false}
        pttHotkeyLabel="⌥Space"
        captureAskHotkeyLabel="⌘⇧A"
        codePresets={[]}
        onToggleVoice={vi.fn()}
        onSubmitPrompt={onSubmitPrompt}
        onCancelStream={vi.fn()}
        onSelectPreset={vi.fn()}
      />
    );

    const input = screen.getByLabelText("Prompt input") as HTMLInputElement;

    act(() => {
      emitVoice({ state: "listening", partialText: "What have I been working on?" });
    });
    expect(input.value).toBe("What have I been working on?");

    await act(async () => {
      emitVoice({
        state: "idle",
        finalText: "What have I been working on?",
        autoSubmit: true,
      });
    });
    expect(onSubmitPrompt).toHaveBeenCalledWith("What have I been working on?");
    expect(input.value).toBe("");

    // Manual typing while listening cancels active prompt bar dictation cleanly.
    act(() => {
      emitVoice({ sessionGen: 2, state: "listening", partialText: "Draft" });
    });
    fireEvent.change(input, { target: { value: "Manual override" } });
    expect(cancelPromptBarDictationMock).toHaveBeenCalledTimes(1);
    expect(input.value).toBe("Manual override");
  });

  it("clears input on submit and ignores late partial/final events from the submitted session", async () => {
    const onSubmitPrompt = vi.fn().mockResolvedValue(undefined);
    render(
      <PromptBar
        voiceState="listening"
        callActive={false}
        isStreaming={false}
        pttHotkeyLabel="⌥Space"
        captureAskHotkeyLabel="⌘⇧A"
        codePresets={[]}
        onToggleVoice={vi.fn()}
        onSubmitPrompt={onSubmitPrompt}
        onCancelStream={vi.fn()}
        onSelectPreset={vi.fn()}
      />
    );

    const input = screen.getByLabelText("Prompt input") as HTMLInputElement;
    const form = input.closest("form")!;

    act(() => {
      emitVoice({ sessionGen: 10, state: "listening", partialText: "Toggle sidebar" });
    });
    expect(input.value).toBe("Toggle sidebar");

    // User presses Enter while session 10 is still finalizing in Whisper.
    await act(async () => {
      fireEvent.submit(form);
    });
    expect(onSubmitPrompt).toHaveBeenCalledWith("Toggle sidebar");
    expect(cancelPromptBarDictationMock).toHaveBeenCalled();
    expect(input.value).toBe("");

    // Late in-flight partial and final events from session 10 must NOT re-populate the box.
    act(() => {
      emitVoice({ sessionGen: 10, state: "listening", partialText: "Toggle sidebar." });
      emitVoice({
        sessionGen: 10,
        state: "idle",
        finalText: "Toggle sidebar.",
        autoSubmit: false,
      });
    });
    expect(input.value).toBe("");

    // A brand-new session (gen 11) starts cleanly from an empty input box.
    act(() => {
      emitVoice({ sessionGen: 11, state: "listening", partialText: "Next question" });
    });
    expect(input.value).toBe("Next question");
  });

  it("re-syncs backend prompt focus on window focus and mousedown when input stays activeElement", () => {
    render(
      <PromptBar
        voiceState="idle"
        callActive={false}
        isStreaming={false}
        pttHotkeyLabel="⌥Space"
        captureAskHotkeyLabel="⌘⇧A"
        codePresets={[]}
        onToggleVoice={vi.fn()}
        onSubmitPrompt={vi.fn().mockResolvedValue(undefined)}
        onCancelStream={vi.fn()}
        onSelectPreset={vi.fn()}
      />
    );

    const input = screen.getByLabelText("Prompt input") as HTMLInputElement;
    input.focus();
    setPromptBarFocusedMock.mockClear();

    // Simulate returning to the HUD window in WKWebView where `input` remained `activeElement`
    // (so `<input onFocus>` does NOT re-fire, only `window` focus / mousedown fires).
    act(() => {
      window.dispatchEvent(new Event("focus"));
    });
    expect(setPromptBarFocusedMock).toHaveBeenCalledWith(true);

    setPromptBarFocusedMock.mockClear();
    fireEvent.mouseDown(input);
    expect(setPromptBarFocusedMock).toHaveBeenCalledWith(true);

    // When input is NOT activeElement, window focus reports false.
    input.blur();
    setPromptBarFocusedMock.mockClear();
    act(() => {
      window.dispatchEvent(new Event("focus"));
    });
    expect(setPromptBarFocusedMock).toHaveBeenCalledWith(false);
  });
});
