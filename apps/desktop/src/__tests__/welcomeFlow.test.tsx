import { createRef } from "react";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import {
  classifyWelcomeMessage,
  WelcomeFlow,
  type WelcomeFlowHandle,
} from "../components/WelcomeFlow";
import type { PermissionStatus } from "../types";

const BASE_PERMS: PermissionStatus = {
  screenRecording: false,
  accessibility: false,
  microphone: false,
  platform: "macos",
};

function makeProps(overrides: Partial<Parameters<typeof WelcomeFlow>[0]> = {}) {
  return {
    permissions: BASE_PERMS,
    voiceState: "idle" as const,
    primaryNeedsApiKey: true,
    pttHotkeyLabel: "⌥Space",
    captureAskHotkeyLabel: "⌘⇧A",
    orcaSessionLabel: null,
    detectedMcpClientNames: ["Claude Code"],
    onRequestPermission: vi.fn(),
    onRestartApp: vi.fn(),
    onTryVoice: vi.fn(),
    onTryScreenAsk: vi.fn(),
    onTryCalls: vi.fn(),
    onUseOrcaSession: vi.fn(),
    onOpenModelSettings: vi.fn(),
    onOpenAgentsSettings: vi.fn(),
    onComplete: vi.fn(),
    ...overrides,
  };
}

describe("classifyWelcomeMessage", () => {
  it("routes natural phrases to the right onboarding intent", () => {
    expect(classifyWelcomeMessage("I want to dictate into Orca")).toEqual({
      action: "goal",
      goal: "voice",
    });
    expect(classifyWelcomeMessage("Can you transcribe my Zoom call?")).toEqual({
      action: "goal",
      goal: "calls",
    });
    expect(classifyWelcomeMessage("Explain the error on my screen")).toEqual({
      action: "goal",
      goal: "screen",
    });
    expect(classifyWelcomeMessage("Is my audio sent to the cloud?")).toEqual({
      action: "privacy",
    });
    expect(classifyWelcomeMessage("What are the keyboard shortcuts?")).toEqual({
      action: "hotkeys",
    });
    expect(classifyWelcomeMessage("How do I add an OpenAI API key?")).toEqual({
      action: "models",
    });
    expect(classifyWelcomeMessage("What can you do?")).toEqual({
      action: "capabilities",
    });
    expect(classifyWelcomeMessage("skip")).toEqual({ action: "skip" });
  });
});

describe("WelcomeFlow", () => {
  it("renders the conversational intro, 3 goal choices, and skip button", () => {
    const props = makeProps();
    render(<WelcomeFlow {...props} />);

    expect(screen.getByText(/What would you like to try first\?/i)).toBeInTheDocument();
    expect(screen.getByTestId("welcome-goal-voice")).toBeInTheDocument();
    expect(screen.getByTestId("welcome-goal-screen")).toBeInTheDocument();
    expect(screen.getByTestId("welcome-goal-calls")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Skip setup/i }));
    expect(props.onComplete).toHaveBeenCalledTimes(1);
  });

  it("handles Voice goal with just-in-time permissions and live try action", () => {
    const props = makeProps({
      permissions: { ...BASE_PERMS, microphone: true, accessibility: false },
    });
    render(<WelcomeFlow {...props} />);

    fireEvent.click(screen.getByTestId("welcome-goal-voice"));

    expect(screen.getByTestId("welcome-guide-voice")).toBeInTheDocument();
    expect(screen.getByText(/Microphone ready/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Enable Accessibility/i }));
    expect(props.onRequestPermission).toHaveBeenCalledWith("accessibility");

    fireEvent.click(screen.getByTestId("welcome-try-voice"));
    expect(props.onTryVoice).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/Voice Type is ready/i)).toBeInTheDocument();
  });

  it("guides to model choice when trying Screen Q&A without an API key, and runs directly when ready", () => {
    const noKeyProps = makeProps({ primaryNeedsApiKey: true });
    const { unmount } = render(<WelcomeFlow {...noKeyProps} />);

    fireEvent.click(screen.getByTestId("welcome-goal-screen"));
    fireEvent.click(screen.getByTestId("welcome-try-screen"));

    expect(screen.getByTestId("welcome-wrapup")).toBeInTheDocument();
    expect(noKeyProps.onTryScreenAsk).not.toHaveBeenCalled();

    fireEvent.click(screen.getByTestId("welcome-add-api-key"));
    expect(noKeyProps.onComplete).toHaveBeenCalledTimes(1);
    expect(noKeyProps.onOpenModelSettings).toHaveBeenCalledTimes(1);

    unmount();

    const readyProps = makeProps({ primaryNeedsApiKey: false });
    render(<WelcomeFlow {...readyProps} />);
    fireEvent.click(screen.getByTestId("welcome-goal-screen"));
    fireEvent.click(screen.getByTestId("welcome-try-screen"));

    expect(readyProps.onComplete).toHaveBeenCalledTimes(1);
    expect(readyProps.onTryScreenAsk).toHaveBeenCalledWith(
      "What am I looking at right now?"
    );
  });

  it("handles Calls goal and wrap-up local completion", () => {
    const props = makeProps();
    render(<WelcomeFlow {...props} />);

    fireEvent.click(screen.getByTestId("welcome-goal-calls"));
    expect(screen.getByTestId("welcome-guide-calls")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("welcome-try-calls"));
    expect(props.onTryCalls).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: /^Next$/i }));
    expect(screen.getByTestId("welcome-wrapup")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("welcome-finish-local"));
    expect(props.onComplete).toHaveBeenCalledTimes(1);
  });

  it("responds conversationally to freeform messages submitted via ref", () => {
    const props = makeProps();
    const ref = createRef<WelcomeFlowHandle>();
    render(<WelcomeFlow ref={ref} {...props} />);

    act(() => {
      ref.current?.handleUserMessage("Is my data private?");
    });
    expect(screen.getByText(/Local-first & private by default/i)).toBeInTheDocument();

    act(() => {
      ref.current?.handleUserMessage("I want to dictate into Orca");
    });
    expect(screen.getByTestId("welcome-guide-voice")).toBeInTheDocument();

    act(() => {
      ref.current?.handleUserMessage("skip");
    });
    expect(props.onComplete).toHaveBeenCalledTimes(1);
  });
});
