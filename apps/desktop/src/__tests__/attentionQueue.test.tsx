import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AttentionQueueStrip } from "../components/AttentionQueueStrip";
import { DashcamHeader, DashcamToolRail } from "../dashcam/DashcamHeader";
import { AttentionQueueDrawer } from "../tools/AttentionQueueDrawer";
import type { AttentionItem, AttentionQueueSnapshot } from "../types";

afterEach(() => {
  cleanup();
});

function makeItem(overrides: Partial<AttentionItem> = {}): AttentionItem {
  return {
    id: "attn-1",
    dedupeKey: "orca:term-1",
    sourceId: "orca",
    sourceLabel: "Orca",
    priority: "ready",
    reason: "Finished",
    title: "Claude Code",
    subtitle: "computer-hud · main",
    preview: "All 18 unit tests passed.",
    focusTarget: {
      kind: "adapterTarget",
      adapterId: "orca",
      payload: { handle: "term-1" },
    },
    replyTarget: {
      kind: "adapterReply",
      adapterId: "orca",
      payload: { handle: "term-1" },
    },
    autoResolve: { contextKeyPrefix: "orca:wt-1" },
    snoozedUntil: null,
    createdAt: "2026-12-28T15:00:00Z",
    updatedAt: "2026-12-28T15:01:00Z",
    expiresAt: null,
    ...overrides,
  };
}

function makeSnapshot(
  items: AttentionItem[],
  activeWatches = 0
): AttentionQueueSnapshot {
  return {
    items,
    totalCount: items.length,
    snoozedCount: 0,
    activeWatches,
  };
}

describe("AttentionQueueStrip", () => {
  it("renders nothing when empty and no active watches", () => {
    const { container } = render(
      <AttentionQueueStrip
        snapshot={makeSnapshot([], 0)}
        onFocusItem={vi.fn()}
        onReplyItem={vi.fn()}
        onSnoozeItem={vi.fn()}
        onDismissItem={vi.fn()}
      />
    );
    expect(container.firstChild).toBeNull();
  });

  it("shows watch bar when watching threads or focused on Orca", async () => {
    const onWatchOrca = vi.fn().mockResolvedValue(undefined);
    render(
      <AttentionQueueStrip
        snapshot={makeSnapshot([], 2)}
        isFocusedOnOrca={true}
        onWatchOrca={onWatchOrca}
        onFocusItem={vi.fn()}
        onReplyItem={vi.fn()}
        onSnoozeItem={vi.fn()}
        onDismissItem={vi.fn()}
      />
    );
    expect(screen.getByTestId("attention-watch-bar")).toHaveTextContent(
      "Watching 2 threads for completion"
    );
    fireEvent.click(screen.getByRole("button", { name: "Watch thread" }));
    await waitFor(() => expect(onWatchOrca).toHaveBeenCalledTimes(1));
  });

  it("pages through ranked items, jumps, sends inline reply, snoozes, and dismisses", async () => {
    const blocked = makeItem({
      id: "attn-blocked",
      priority: "blocked",
      reason: "Waiting for approval",
      title: "Allow git push?",
      replyTarget: null,
    });
    const ready = makeItem({
      id: "attn-ready",
      priority: "ready",
      sourceLabel: "Orca",
      title: "Refactor audio DSP",
    });

    const onFocusItem = vi.fn().mockResolvedValue(undefined);
    const onReplyItem = vi.fn().mockResolvedValue({
      delivered: true,
      blocked: false,
      message: "Sent",
    });
    const onSnoozeItem = vi.fn().mockResolvedValue(undefined);
    const onDismissItem = vi.fn().mockResolvedValue(undefined);

    render(
      <AttentionQueueStrip
        snapshot={makeSnapshot([blocked, ready], 1)}
        onFocusItem={onFocusItem}
        onReplyItem={onReplyItem}
        onSnoozeItem={onSnoozeItem}
        onDismissItem={onDismissItem}
      />
    );

    // Item 1 is Blocked and hides inline Reply button
    expect(screen.getByText("Blocked")).toBeInTheDocument();
    expect(screen.getByText("Allow git push?")).toBeInTheDocument();
    expect(screen.getByText("1/2")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Reply/i })).toBeNull();

    // Jump & Talk focuses blocked item
    fireEvent.click(screen.getByRole("button", { name: /Jump & Talk/i }));
    await waitFor(() =>
      expect(onFocusItem).toHaveBeenCalledWith("attn-blocked")
    );

    // Page to item 2 (Ready, supports inline Reply)
    fireEvent.click(screen.getByLabelText("Next attention item"));
    expect(screen.getByText("2/2")).toBeInTheDocument();
    expect(screen.getByText("Refactor audio DSP")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Reply/i }));
    const input = screen.getByPlaceholderText(/Send quick follow-up/i);
    fireEvent.change(input, { target: { value: "Looks great, run clippy" } });
    fireEvent.click(screen.getByRole("button", { name: /Send/i }));
    await waitFor(() =>
      expect(onReplyItem).toHaveBeenCalledWith(
        "attn-ready",
        "Looks great, run clippy"
      )
    );

    // Snooze & Dismiss
    fireEvent.click(screen.getByTitle("Snooze for 15 minutes"));
    await waitFor(() => expect(onSnoozeItem).toHaveBeenCalledWith("attn-ready"));

    fireEvent.click(screen.getByLabelText("Dismiss attention item"));
    await waitFor(() =>
      expect(onDismissItem).toHaveBeenCalledWith("attn-ready")
    );
  });
});

describe("DashcamHeader compact attention badge", () => {
  const baseProps = {
    settings: null,
    dashcamStatus: null,
    alwaysOnVoice: null,
    voiceState: "idle" as const,
    dictateArmed: false,
    compact: true,
    focusedAppName: "Google Chrome",
    showPreview: false,
    showSettings: false,
    shortcutBadgesVisible: false,
    hotkeyLabels: {
      ptt: "⌥Space",
      modeInput: "⌥1",
      modeAsk: "⌥2",
      modeCall: "⌥3",
      shortcutHints: "⌘/",
      captureAsk: "⌥⇧A",
      toggleStealth: "⌥⇧G",
      toggleVoiceMute: "⌥⇧M",
      pauseDashcam: "⌥⇧P",
      togglePreview: "⌥⇧V",
      toggleSettings: "⌘,",
      toggleCompact: "⌥⇧C",
    },
    onToggleDashcamPause: vi.fn().mockResolvedValue(undefined),
    onToggleVoice: vi.fn(),
    onCompactPrimaryAction: vi.fn(),
    onToggleShortcutHints: vi.fn(),
    onTogglePreview: vi.fn(),
    onToggleStealth: vi.fn(),
    onToggleSettings: vi.fn(),
    onToggleCompact: vi.fn(),
  };

  it("hides badge when attentionCount is 0 and expands on click when > 0", () => {
    const onOpenAttention = vi.fn();
    const { rerender } = render(
      <DashcamHeader
        {...baseProps}
        attentionCount={0}
        attentionTopPriority={null}
        onOpenAttention={onOpenAttention}
      />
    );
    expect(screen.queryByTestId("compact-attention-badge")).toBeNull();

    rerender(
      <DashcamHeader
        {...baseProps}
        attentionCount={2}
        attentionTopPriority="blocked"
        onOpenAttention={onOpenAttention}
      />
    );
    const badge = screen.getByTestId("compact-attention-badge");
    expect(badge).toHaveTextContent("2");
    expect(badge).toHaveTextContent("blocked");
    fireEvent.click(badge);
    expect(onOpenAttention).toHaveBeenCalledTimes(1);
  });
});

describe("DashcamToolRail Queue tab & AttentionQueueDrawer", () => {
  it("renders left-hand Queue tile with count badge or active watch dot and toggles on click", () => {
    const onToggleAttentionTool = vi.fn();
    const { rerender } = render(
      <DashcamToolRail
        dashcamStatus={null}
        toolRoute={null}
        voiceState="idle"
        dictateArmed={false}
        transcriptOpen={false}
        attentionOpen={false}
        attentionCount={0}
        attentionActiveWatches={2}
        attentionTopPriority={null}
        callSpeechActive={false}
        shortcutBadgesVisible={false}
        hotkeyLabels={{
          ptt: "⌥Space",
          modeInput: "⌥1",
          modeCall: "⌥3",
          toggleVoiceMute: "⌥⇧M",
          saveClip: "⌥⇧S",
        }}
        onToggleDictateTool={vi.fn()}
        onToggleTranscriptTool={vi.fn()}
        onToggleAttentionTool={onToggleAttentionTool}
        onSaveRetroactiveClip={vi.fn().mockResolvedValue(undefined)}
        onStartDashcamSession={vi.fn().mockResolvedValue(undefined)}
        onStopDashcamSession={vi.fn().mockResolvedValue(undefined)}
      />
    );

    const railBtn = screen.getByTestId("rail-attention-queue-btn");
    expect(railBtn).toHaveTextContent("Queue");
    expect(screen.getByTestId("rail-attention-watch-dot")).toBeInTheDocument();
    expect(screen.queryByTestId("rail-attention-count-badge")).toBeNull();
    fireEvent.click(railBtn);
    expect(onToggleAttentionTool).toHaveBeenCalledTimes(1);

    rerender(
      <DashcamToolRail
        dashcamStatus={null}
        toolRoute={null}
        voiceState="idle"
        dictateArmed={false}
        transcriptOpen={false}
        attentionOpen={true}
        attentionCount={3}
        attentionActiveWatches={1}
        attentionTopPriority="blocked"
        callSpeechActive={false}
        shortcutBadgesVisible={false}
        hotkeyLabels={{
          ptt: "⌥Space",
          modeInput: "⌥1",
          modeCall: "⌥3",
          toggleVoiceMute: "⌥⇧M",
          saveClip: "⌥⇧S",
        }}
        onToggleDictateTool={vi.fn()}
        onToggleTranscriptTool={vi.fn()}
        onToggleAttentionTool={onToggleAttentionTool}
        onSaveRetroactiveClip={vi.fn().mockResolvedValue(undefined)}
        onStartDashcamSession={vi.fn().mockResolvedValue(undefined)}
        onStopDashcamSession={vi.fn().mockResolvedValue(undefined)}
      />
    );

    expect(screen.getByTestId("rail-attention-count-badge")).toHaveTextContent(
      "3"
    );
    expect(screen.getByTestId("rail-attention-queue-btn")).toHaveAttribute(
      "aria-pressed",
      "true"
    );
  });

  it("displays full backlog list, filters by source, watches Orca, and closes", async () => {
    const orcaItem = makeItem({
      id: "orca-1",
      sourceId: "orca",
      sourceLabel: "Orca",
      priority: "blocked",
      title: "Approve git push",
      replyTarget: null,
    });
    const slackItem = makeItem({
      id: "slack-1",
      sourceId: "slack",
      sourceLabel: "Slack",
      priority: "urgent",
      title: "#eng-alerts",
      preview: "@howard deploy approval?",
      replyTarget: null,
    });
    const onWatchOrca = vi.fn().mockResolvedValue(undefined);
    const onFocusItem = vi.fn().mockResolvedValue(undefined);
    const onClose = vi.fn();

    render(
      <AttentionQueueDrawer
        snapshot={makeSnapshot([orcaItem, slackItem], 1)}
        isFocusedOnOrca={true}
        onWatchOrca={onWatchOrca}
        onFocusItem={onFocusItem}
        onReplyItem={vi.fn()}
        onSnoozeItem={vi.fn()}
        onDismissItem={vi.fn()}
        onClose={onClose}
      />
    );

    expect(screen.getByTestId("attention-queue-drawer")).toBeInTheDocument();
    expect(screen.getByTestId("drawer-active-watches")).toHaveTextContent(
      "1 watching"
    );
    expect(screen.getByTestId("attention-drawer-item-orca-1")).toBeInTheDocument();
    expect(screen.getByTestId("attention-drawer-item-slack-1")).toBeInTheDocument();

    // Filter to Slack only
    fireEvent.click(screen.getByRole("button", { name: "Slack (1)" }));
    expect(screen.queryByTestId("attention-drawer-item-orca-1")).toBeNull();
    expect(screen.getByTestId("attention-drawer-item-slack-1")).toBeInTheDocument();

    // Trigger Watch Orca & Close
    fireEvent.click(screen.getByRole("button", { name: /Watch Orca/i }));
    await waitFor(() => expect(onWatchOrca).toHaveBeenCalledTimes(1));

    fireEvent.click(screen.getByLabelText("Close Attention Queue"));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("toggles Flow Mode Auto-next from the drawer header", async () => {
    const onToggleFlowAutoAdvance = vi.fn().mockResolvedValue(undefined);
    const { rerender } = render(
      <AttentionQueueDrawer
        snapshot={{ ...makeSnapshot([], 3), flowAutoAdvance: true }}
        onToggleFlowAutoAdvance={onToggleFlowAutoAdvance}
        onFocusItem={vi.fn()}
        onReplyItem={vi.fn()}
        onSnoozeItem={vi.fn()}
        onDismissItem={vi.fn()}
        onClose={vi.fn()}
      />
    );

    const toggle = screen.getByTestId("attention-flow-toggle");
    expect(toggle).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(toggle);
    await waitFor(() =>
      expect(onToggleFlowAutoAdvance).toHaveBeenCalledWith(false)
    );

    rerender(
      <AttentionQueueDrawer
        snapshot={{ ...makeSnapshot([], 3), flowAutoAdvance: false }}
        onToggleFlowAutoAdvance={onToggleFlowAutoAdvance}
        onFocusItem={vi.fn()}
        onReplyItem={vi.fn()}
        onSnoozeItem={vi.fn()}
        onDismissItem={vi.fn()}
        onClose={vi.fn()}
      />
    );
    expect(screen.getByTestId("attention-flow-toggle")).toHaveAttribute(
      "aria-pressed",
      "false"
    );
  });
});
