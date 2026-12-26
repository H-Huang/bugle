import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { HudCardItem } from "../cards/HudCardItem";
import { formatHotkey } from "../lib/platform";
import type { HudCard } from "../types";

function makeCard(overrides: Partial<HudCard> = {}): HudCard {
  return {
    id: "card-1",
    title: "Ask HUD",
    subtitle: null,
    markdown: "",
    status: "done",
    source: "voice",
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    actions: [],
    metadata: {
      appName: "Google Chrome",
      windowTitle: "Docs — Google Chrome",
      contextLabel: "Docs",
      contextKey: "chrome:docs",
      targetMode: "directVlm",
    },
    ...overrides,
  };
}

describe("HudCardItem Ask HUD visibility", () => {
  it("renders the user prompt on non-Record Ask HUD cards", () => {
    render(
      <HudCardItem
        card={makeCard({
          subtitle: "Are you able to see my current page?",
          markdown: "Yes, I can see the Docs page in Google Chrome.",
        })}
        onDismiss={vi.fn()}
        onCopy={vi.fn()}
        onAction={vi.fn()}
      />
    );

    expect(screen.getByText("You")).toBeInTheDocument();
    expect(
      screen.getByText("Are you able to see my current page?")
    ).toBeInTheDocument();
  });

  it("hides generic status subtitles from the user prompt callout", () => {
    render(
      <HudCardItem
        card={makeCard({
          subtitle: "Using visible screen context",
          markdown: "Summary of the page.",
        })}
        onDismiss={vi.fn()}
        onCopy={vi.fn()}
        onAction={vi.fn()}
      />
    );

    expect(screen.queryByText("You")).not.toBeInTheDocument();
    expect(
      screen.queryByText("Using visible screen context")
    ).not.toBeInTheDocument();
  });

  it("renders live Ask HUD listening text and hint while speaking", () => {
    render(
      <HudCardItem
        card={makeCard({
          source: "ask-listening",
          status: "streaming",
          subtitle: 'Listening about Google Chrome · say "send it" to send',
          markdown: "Can you summarize the highlighted paragraph",
        })}
        onDismiss={vi.fn()}
        onCopy={vi.fn()}
        onAction={vi.fn()}
      />
    );

    expect(screen.getByText("Ask HUD · Listening")).toBeInTheDocument();
    expect(
      screen.getByText('Listening about Google Chrome · say "send it" to send')
    ).toBeInTheDocument();
    expect(
      screen.getByText("Can you summarize the highlighted paragraph")
    ).toBeInTheDocument();
    expect(screen.queryByText("You")).not.toBeInTheDocument();
  });

  it("renders an empty listening placeholder before the first spoken word", () => {
    render(
      <HudCardItem
        card={makeCard({
          source: "ask-listening",
          status: "streaming",
          subtitle: "Listening about Google Chrome",
          markdown: "",
        })}
        onDismiss={vi.fn()}
        onCopy={vi.fn()}
        onAction={vi.fn()}
      />
    );

    expect(screen.getByText("Ask HUD · Listening")).toBeInTheDocument();
    expect(
      screen.getByText("Listening... speak your question")
    ).toBeInTheDocument();
  });

  it("renders a clickable Send shortcut button on live Ask listening cards", () => {
    const onSendAskVoice = vi.fn();
    const sendLabel = formatHotkey("Alt+Enter", "", true);
    expect(sendLabel).toBe("⌥↩");
    expect(formatHotkey("Alt+Enter", "", false)).toBe("Alt+Enter");

    render(
      <HudCardItem
        card={makeCard({
          source: "ask-listening",
          status: "streaming",
          subtitle: 'Listening about Google Chrome · press ⌥↩ or say "send it" to send',
          markdown: "What am I looking at right now?",
        })}
        sendAskHotkeyLabel={sendLabel}
        onSendAskVoice={onSendAskVoice}
        onDismiss={vi.fn()}
        onCopy={vi.fn()}
        onAction={vi.fn()}
      />
    );

    const sendBtn = screen.getByRole("button", {
      name: /Send spoken question \(⌥↩\)/i,
    });
    expect(sendBtn).toBeInTheDocument();
    fireEvent.click(sendBtn);
    expect(onSendAskVoice).toHaveBeenCalledTimes(1);
  });

  it("renders a cancellable Smart Auto-Send countdown bar with explicit Send Now and Cancel controls", () => {
    const onSendAskVoice = vi.fn();
    const onCancelAutoSend = vi.fn();
    expect(formatHotkey("Escape", "", true)).toBe("Esc");
    expect(formatHotkey("Alt+Backspace", "", true)).toBe("⌥⌫");

    render(
      <HudCardItem
        card={makeCard({
          source: "live-dictation",
          title: "Live Dictation",
          status: "streaming",
          subtitle: "Streaming into Orca · main...",
          markdown: "Run cargo test and fix any failures",
          metadata: {
            appName: "Orca",
            autoSendTotalMs: 1200,
            autoSendStartedAtMs: Date.now() - 200,
            autoSendScore: 0.91,
            autoSendMode: "smart-turn",
            autoSendKind: "dictation",
            autoSendTarget: "Orca · main",
            autoSendCanAccelerate: true,
          },
        })}
        sendAskHotkeyLabel="⌥↩"
        cancelAutoSendHotkeyLabel="Esc"
        onSendAskVoice={onSendAskVoice}
        onCancelAutoSend={onCancelAutoSend}
        onDismiss={vi.fn()}
        onCopy={vi.fn()}
        onAction={vi.fn()}
      />
    );

    expect(screen.getByTestId("ask-auto-send-countdown")).toBeInTheDocument();
    expect(screen.getByTestId("auto-send-ring")).toBeInTheDocument();
    expect(
      screen.getByText(/Auto-sending to Orca · main…/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Speak to pause · switch context or say "submit"/i)
    ).toBeInTheDocument();
    expect(screen.queryByText(/Smart Turn v3/i)).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("auto-send-now-btn"));
    expect(onSendAskVoice).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByTestId("auto-send-cancel-btn"));
    expect(onCancelAutoSend).toHaveBeenCalledTimes(1);
  });

  it("renders circular armed ring without timer in switch-only mode", () => {
    render(
      <HudCardItem
        card={makeCard({
          source: "live-dictation",
          title: "Live Dictation",
          status: "streaming",
          markdown: "Implement the circular countdown ring",
          metadata: {
            appName: "Orca",
            autoSendArmedOnly: true,
            autoSendKind: "dictation",
            autoSendTarget: "Orca · main",
            autoSendCanAccelerate: true,
          },
        })}
        sendAskHotkeyLabel="⌥↩"
        cancelAutoSendHotkeyLabel="Esc"
        onSendAskVoice={vi.fn()}
        onCancelAutoSend={vi.fn()}
        onDismiss={vi.fn()}
        onCopy={vi.fn()}
        onAction={vi.fn()}
      />
    );

    expect(screen.getByTestId("auto-send-ring")).toHaveAttribute(
      "aria-label",
      "Armed to submit on switch"
    );
    expect(
      screen.getByText(/Ready to send to Orca · main/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Switch context, say "submit", or send now/i)
    ).toBeInTheDocument();
  });

  it("renders a confirmation pill after accelerated context-switch submit", () => {
    render(
      <HudCardItem
        card={makeCard({
          source: "live-dictation",
          title: "Live Dictation",
          status: "done",
          subtitle: "✓ Sent to Orca · main on switch",
          markdown: "Run cargo test",
          metadata: {
            appName: "Orca",
            autoSendStatus: "accelerated",
            autoSendTarget: "Orca · main",
          },
        })}
        onDismiss={vi.fn()}
        onCopy={vi.fn()}
        onAction={vi.fn()}
      />
    );

    expect(screen.getByTestId("auto-send-status-pill")).toHaveTextContent(
      "Sent to Orca · main on switch"
    );
  });

  it("renders a one-click Ask HUD button on unsent ask-draft cards", () => {
    const onAskDraft = vi.fn();
    render(
      <HudCardItem
        card={makeCard({
          title: "Ask HUD · Unsent Draft",
          source: "ask-draft",
          status: "done",
          subtitle: "Draft from Google Chrome · github.com",
          markdown: "What am I looking at right now?",
        })}
        onAskDraft={onAskDraft}
        onDismiss={vi.fn()}
        onCopy={vi.fn()}
        onAction={vi.fn()}
      />
    );

    expect(screen.queryByText("You")).not.toBeInTheDocument();
    const askBtn = screen.getByRole("button", { name: /Send draft to Ask HUD/i });
    fireEvent.click(askBtn);
    expect(onAskDraft).toHaveBeenCalledWith("What am I looking at right now?");
  });
});
