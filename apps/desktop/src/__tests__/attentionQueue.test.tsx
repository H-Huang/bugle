import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  createBootstrap,
  emitHudEvent,
  mockApi,
  resetHudAppMocks,
} from "../test/mockHudApp";

vi.mock("../lib/ipc", async () => {
  const { mockApi } = await import("../test/mockHudApp");
  return { api: mockApi };
});

import App from "../App";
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
        onDismissItem={vi.fn()}
      />
    );
    expect(screen.getByTestId("attention-watch-bar")).toHaveTextContent(
      "Watching 2 threads for completion"
    );
    fireEvent.click(screen.getByRole("button", { name: "Watch thread" }));
    await waitFor(() => expect(onWatchOrca).toHaveBeenCalledTimes(1));
  });

  it("pages through ranked items, jumps, and dismisses without Snooze or inline reply", async () => {
    const blocked = makeItem({
      id: "attn-blocked",
      priority: "blocked",
      reason: "Waiting for approval",
      title: "Allow git push?",
    });
    const ready = makeItem({
      id: "attn-ready",
      priority: "ready",
      sourceLabel: "Orca",
      title: "Refactor audio DSP",
    });

    const onFocusItem = vi.fn().mockResolvedValue(undefined);
    const onDismissItem = vi.fn().mockResolvedValue(undefined);

    render(
      <AttentionQueueStrip
        snapshot={makeSnapshot([blocked, ready], 1)}
        onFocusItem={onFocusItem}
        onDismissItem={onDismissItem}
      />
    );

    expect(screen.getByText("Blocked")).toBeInTheDocument();
    expect(screen.getByText("Allow git push?")).toBeInTheDocument();
    expect(screen.getByText("1/2")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Reply/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /Snooze/i })).toBeNull();

    // Jump & Talk focuses blocked item
    fireEvent.click(screen.getByRole("button", { name: /Jump & Talk/i }));
    await waitFor(() =>
      expect(onFocusItem).toHaveBeenCalledWith("attn-blocked")
    );

    // Page to item 2 (Ready — jumps into app, no inline Reply or Snooze button)
    fireEvent.click(screen.getByLabelText("Next attention item"));
    expect(screen.getByText("2/2")).toBeInTheDocument();
    expect(screen.getByText("Refactor audio DSP")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Reply/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /Snooze/i })).toBeNull();

    // Dismiss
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
    });
    const slackItem = makeItem({
      id: "slack-1",
      sourceId: "slack",
      sourceLabel: "Slack",
      priority: "urgent",
      title: "#eng-alerts",
      preview: "@alex deploy approval?",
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

  it("defaults Auto-next ON per app, shows shortcut hint, and toggles from the drawer header", async () => {
    const onToggleFlowAutoAdvance = vi.fn().mockResolvedValue(undefined);
    const onFocusNext = vi.fn().mockResolvedValue(undefined);
    const { rerender } = render(
      <AttentionQueueDrawer
        snapshot={makeSnapshot([makeItem()], 3)}
        nextHotkeyLabel="⌥N"
        toggleAutoNextHotkeyLabel="⌥A"
        onFocusNext={onFocusNext}
        onToggleFlowAutoAdvance={onToggleFlowAutoAdvance}
        onFocusItem={vi.fn()}
        onDismissItem={vi.fn()}
        onClose={vi.fn()}
      />
    );

    const nextBtn = screen.getByTestId("attention-next-btn");
    expect(nextBtn).toHaveTextContent("⌥N");
    fireEvent.click(nextBtn);
    await waitFor(() => expect(onFocusNext).toHaveBeenCalledTimes(1));

    const toggle = screen.getByTestId("attention-flow-toggle");
    expect(toggle).toHaveAttribute("aria-pressed", "true");
    expect(toggle.getAttribute("title")).toContain("⌥A");
    fireEvent.click(toggle);
    await waitFor(() =>
      expect(onToggleFlowAutoAdvance).toHaveBeenCalledWith(false)
    );

    rerender(
      <AttentionQueueDrawer
        snapshot={{
          ...makeSnapshot([], 3),
          flowAutoAdvance: false,
          flowAutoAdvanceApp: "Antigravity",
        }}
        nextHotkeyLabel="⌥N"
        toggleAutoNextHotkeyLabel="⌥A"
        onFocusNext={onFocusNext}
        onToggleFlowAutoAdvance={onToggleFlowAutoAdvance}
        onFocusItem={vi.fn()}
        onDismissItem={vi.fn()}
        onClose={vi.fn()}
      />
    );
    expect(screen.queryByTestId("attention-next-btn")).toBeNull();
    const offToggle = screen.getByTestId("attention-flow-toggle");
    expect(offToggle).toHaveAttribute("aria-pressed", "false");
    expect(offToggle).toHaveTextContent("Auto-next · Antigravity");
    expect(offToggle.getAttribute("title")).toContain("⌥A");
    fireEvent.click(offToggle);
    await waitFor(() =>
      expect(onToggleFlowAutoAdvance).toHaveBeenCalledWith(true)
    );
  });

  it("switches Auto-next mode between Follow-ups and All waiting from the drawer header", async () => {
    const onChangeFlowAutoAdvanceMode = vi.fn().mockResolvedValue(undefined);
    const { rerender } = render(
      <AttentionQueueDrawer
        snapshot={{
          ...makeSnapshot([makeItem()], 1),
          flowAutoAdvance: true,
          flowAutoAdvanceApp: "Orca",
          flowAutoAdvanceMode: "needsInput",
        }}
        onToggleFlowAutoAdvance={vi.fn()}
        onChangeFlowAutoAdvanceMode={onChangeFlowAutoAdvanceMode}
        onFocusItem={vi.fn()}
        onDismissItem={vi.fn()}
        onClose={vi.fn()}
      />
    );

    const modeBtn = screen.getByTestId("attention-flow-mode-toggle");
    expect(modeBtn).toHaveTextContent("Follow-ups");
    fireEvent.click(modeBtn);
    await waitFor(() =>
      expect(onChangeFlowAutoAdvanceMode).toHaveBeenCalledWith("allWaiting")
    );

    rerender(
      <AttentionQueueDrawer
        snapshot={{
          ...makeSnapshot([makeItem()], 1),
          flowAutoAdvance: true,
          flowAutoAdvanceApp: "Orca",
          flowAutoAdvanceMode: "allWaiting",
        }}
        onToggleFlowAutoAdvance={vi.fn()}
        onChangeFlowAutoAdvanceMode={onChangeFlowAutoAdvanceMode}
        onFocusItem={vi.fn()}
        onDismissItem={vi.fn()}
        onClose={vi.fn()}
      />
    );

    const allWaitingBtn = screen.getByTestId("attention-flow-mode-toggle");
    expect(allWaitingBtn).toHaveTextContent("All waiting");
    fireEvent.click(allWaitingBtn);
    await waitFor(() =>
      expect(onChangeFlowAutoAdvanceMode).toHaveBeenCalledWith("needsInput")
    );
  });

  it("shows Jump & Talk for Orca bot chats and Open Orca only for unfocusable folder chats", async () => {
    const botChat = makeItem({
      id: "attn-bot-chat",
      title: "PR Reviewer",
      subtitle: "PR Reviewer",
      focusTarget: {
        kind: "adapterTarget",
        adapterId: "orca",
        payload: {
          kind: "chat",
          handle: null,
          orcaSessionId: "sess-bot-1",
          worktreeId: "folder:test-bot-workspace",
          workspace: "PR Reviewer",
          botName: "PR Reviewer",
          canCliFocus: true,
        },
      },
    });
    const folderChat = makeItem({
      id: "attn-folder-chat",
      title: "Scratchpad",
      subtitle: "Scratchpad",
      focusTarget: {
        kind: "adapterTarget",
        adapterId: "orca",
        payload: {
          kind: "chat",
          handle: null,
          worktreeId: "folder:6cefac5e-9b2f-4bc0-b7d6-4d8d91a42d66",
          canCliFocus: false,
        },
      },
    });
    const onFocusItem = vi.fn().mockResolvedValue(undefined);

    const { unmount: unmountBot } = render(
      <AttentionQueueDrawer
        snapshot={makeSnapshot([botChat], 1)}
        nextHotkeyLabel="⌥N"
        onFocusNext={vi.fn()}
        onFocusItem={onFocusItem}
        onDismissItem={vi.fn()}
        onClose={vi.fn()}
      />
    );
    expect(screen.getByTestId("attention-next-btn")).not.toBeDisabled();
    expect(screen.queryByRole("button", { name: /Snooze/i })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /Jump & Talk/i }));
    await waitFor(() =>
      expect(onFocusItem).toHaveBeenCalledWith("attn-bot-chat")
    );
    unmountBot();

    const { unmount } = render(
      <AttentionQueueStrip
        snapshot={makeSnapshot([folderChat], 1)}
        nextHotkeyLabel="⌥N"
        onFocusItem={onFocusItem}
        onDismissItem={vi.fn()}
      />
    );

    expect(screen.queryByRole("button", { name: /Jump & Talk/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /Reply/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /Snooze/i })).toBeNull();
    const openOrca = screen.getByRole("button", { name: /Open Orca/i });
    expect(openOrca).not.toHaveTextContent("⌥N");
    fireEvent.click(openOrca);
    await waitFor(() =>
      expect(onFocusItem).toHaveBeenCalledWith("attn-folder-chat")
    );
    unmount();

    render(
      <AttentionQueueDrawer
        snapshot={makeSnapshot([folderChat], 1)}
        nextHotkeyLabel="⌥N"
        onFocusNext={vi.fn()}
        onFocusItem={onFocusItem}
        onDismissItem={vi.fn()}
        onClose={vi.fn()}
      />
    );
    expect(screen.getByTestId("attention-next-btn")).toBeDisabled();
    expect(screen.queryByRole("button", { name: /Jump & Talk/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /Reply/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /Snooze/i })).toBeNull();
    expect(screen.getByRole("button", { name: /Open Orca/i })).toBeInTheDocument();
  });

  it("supports keyboard navigation (↑↓/jk select, Enter jump, d dismiss) without hijacking focused inputs or buttons", async () => {
    const onFocusItem = vi.fn();
    const onDismissItem = vi.fn();
    const first = makeItem({ id: "attn-k1", title: "First Agent" });
    const second = makeItem({
      id: "attn-k2",
      dedupeKey: "orca:term-2",
      title: "Second Agent",
    });

    render(
      <div>
        <input aria-label="External draft" />
        <AttentionQueueDrawer
          snapshot={makeSnapshot([first, second], 1)}
          isHudFocused={true}
          onFocusItem={onFocusItem}
          onDismissItem={onDismissItem}
          onClose={vi.fn()}
        />
      </div>
    );

    const kbdHints = screen.getByTestId("attention-queue-kbd-hints");
    expect(kbdHints).toBeInTheDocument();
    expect(kbdHints).not.toHaveTextContent(/snooze/i);
    expect(screen.getByTestId("attention-drawer-item-attn-k1")).toHaveAttribute(
      "data-selected",
      "true"
    );

    // ArrowDown selects the second item, Enter jumps to it
    fireEvent.keyDown(window, { key: "ArrowDown" });
    expect(screen.getByTestId("attention-drawer-item-attn-k2")).toHaveAttribute(
      "data-selected",
      "true"
    );
    fireEvent.keyDown(window, { key: "Enter" });
    expect(onFocusItem).toHaveBeenCalledWith("attn-k2");

    // ArrowUp returns to first, d dismisses first
    fireEvent.keyDown(window, { key: "ArrowUp" });
    expect(screen.getByTestId("attention-drawer-item-attn-k1")).toHaveAttribute(
      "data-selected",
      "true"
    );
    fireEvent.keyDown(window, { key: "d" });
    expect(onDismissItem).toHaveBeenCalledWith("attn-k1");

    // Negative guard: typing d/Enter inside an input must not trigger queue actions
    onFocusItem.mockClear();
    onDismissItem.mockClear();
    const input = screen.getByLabelText("External draft");
    input.focus();
    fireEvent.keyDown(input, { key: "d" });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onFocusItem).not.toHaveBeenCalled();
    expect(onDismissItem).not.toHaveBeenCalled();
  });
});

describe("Auto-next toast notification", () => {
  beforeEach(() => {
    resetHudAppMocks();
  });

  it("shows actionable Auto-next toast with Turn off + shortcut on automatic jump, and skips it for manual jumps", async () => {
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        permissions: {
          platform: "macos",
          screenRecording: true,
          accessibility: true,
          microphone: true,
        },
      })
    );

    render(<App />);
    await waitFor(() =>
      expect(mockApi.getBootstrapState).toHaveBeenCalledTimes(1)
    );

    // Manual jump (lastAutoAdvanceWasAutomatic = false) should NOT show the Auto-next explanation toast
    emitHudEvent({
      type: "attentionQueueUpdated",
      data: {
        items: [],
        totalCount: 0,
        snoozedCount: 0,
        activeWatches: 0,
        flowAutoAdvance: true,
        flowAutoAdvanceApp: "Antigravity",
        lastAutoAdvancedTitle: "Manual Target",
        lastAutoAdvanceWasAutomatic: false,
      },
    });
    expect(screen.queryByTestId("auto-next-toast")).toBeNull();
    expect(screen.getByText("Jumped → Manual Target")).toBeInTheDocument();

    // Automatic jump (lastAutoAdvanceWasAutomatic = true) shows actionable toast with shortcut & Turn off button
    emitHudEvent({
      type: "attentionQueueUpdated",
      data: {
        items: [],
        totalCount: 0,
        snoozedCount: 0,
        activeWatches: 0,
        flowAutoAdvance: true,
        flowAutoAdvanceApp: "Antigravity",
        lastAutoAdvancedTitle: "Backend refactor",
        lastAutoAdvanceWasAutomatic: true,
      },
    });

    const toast = screen.getByTestId("auto-next-toast");
    expect(toast).toHaveTextContent("Auto-next → Backend refactor");
    expect(toast).toHaveTextContent("Antigravity");
    expect(toast).toHaveTextContent("⌥A");

    const turnOffBtn = screen.getByTestId("auto-next-toast-turn-off");
    fireEvent.click(turnOffBtn);
    await waitFor(() =>
      expect(mockApi.setAttentionFlowMode).toHaveBeenCalledWith(
        false,
        "Antigravity"
      )
    );
    await waitFor(() =>
      expect(screen.queryByTestId("auto-next-toast")).toBeNull()
    );
  });

  it("dismisses Auto-next toast when global toggle hotkey emits a toggle notice", async () => {
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        permissions: {
          platform: "macos",
          screenRecording: true,
          accessibility: true,
          microphone: true,
        },
      })
    );

    render(<App />);
    await waitFor(() =>
      expect(mockApi.getBootstrapState).toHaveBeenCalledTimes(1)
    );

    emitHudEvent({
      type: "attentionQueueUpdated",
      data: {
        items: [],
        totalCount: 0,
        snoozedCount: 0,
        activeWatches: 0,
        flowAutoAdvance: true,
        flowAutoAdvanceApp: "Orca",
        lastAutoAdvancedTitle: "PR shepherd",
        lastAutoAdvanceWasAutomatic: true,
      },
    });
    expect(screen.getByTestId("auto-next-toast")).toBeInTheDocument();

    emitHudEvent({
      type: "attentionQueueUpdated",
      data: {
        items: [],
        totalCount: 0,
        snoozedCount: 0,
        activeWatches: 0,
        flowAutoAdvance: false,
        flowAutoAdvanceApp: "Orca",
        lastFlowToggleNotice: "Auto-next off for Orca",
      },
    });

    await waitFor(() =>
      expect(screen.queryByTestId("auto-next-toast")).toBeNull()
    );
    expect(screen.getByText("Auto-next off for Orca")).toBeInTheDocument();
  });

  it("supports Leader Key (⌥S) + single bare letter actions and records shortcut usage telemetry", async () => {
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        permissions: {
          platform: "macos",
          screenRecording: true,
          accessibility: true,
          microphone: true,
        },
      })
    );

    render(<App />);
    await waitFor(() =>
      expect(mockApi.getBootstrapState).toHaveBeenCalledTimes(1)
    );

    // Open Leader Key / Shortcut Palette via global event (Alt+S)
    emitHudEvent({ type: "shortcutHintsToggled" });
    const shortcutStrip = await screen.findByTestId("shortcut-legend-strip");
    expect(shortcutStrip).toBeInTheDocument();
    // Must stay vertically bounded & scrollable so short HUD windows never clip the PromptBar
    expect(shortcutStrip.className).toContain("overflow-y-auto");
    expect(shortcutStrip.className).toContain("max-h-[45vh]");
    expect(screen.getByTestId("leader-key-A")).toHaveTextContent("A");
    expect(screen.getByTestId("leader-key-N")).toHaveTextContent("N");

    // Press bare 'A' (no modifiers) -> toggles Auto-next, records leader_key telemetry, and closes palette
    fireEvent.keyDown(window, { code: "KeyA", key: "a" });
    await waitFor(() =>
      expect(mockApi.setAttentionFlowMode).toHaveBeenCalledWith(false, undefined)
    );
    expect(mockApi.recordShortcutUsage).toHaveBeenCalledWith(
      "toggle_auto_next",
      "leader_key",
      "Alt+S -> A"
    );
    await waitFor(() =>
      expect(screen.queryByTestId("shortcut-legend-strip")).toBeNull()
    );

    // Reopen Leader Key palette and press bare 'N' -> jumps to Next in Queue and records telemetry
    emitHudEvent({ type: "shortcutHintsToggled" });
    expect(await screen.findByTestId("shortcut-legend-strip")).toBeInTheDocument();
    fireEvent.keyDown(window, { code: "KeyN", key: "n" });
    await waitFor(() =>
      expect(mockApi.focusNextAttentionItem).toHaveBeenCalledTimes(1)
    );
    await waitFor(() =>
      expect(mockApi.recordShortcutUsage).toHaveBeenCalledWith(
        "next_attention_item",
        "leader_key",
        "Alt+S -> N"
      )
    );
  });

  it("wraps narrow Attention Queue strip rows and keeps drawer filter pills single-line scrollable", () => {
    const { unmount } = render(
      <AttentionQueueStrip
        snapshot={{
          ...makeSnapshot([makeItem()], 2),
          flowAutoAdvance: true,
          flowAutoAdvanceApp: "Visual Studio Code",
        }}
        nextHotkeyLabel="⌥N"
        onToggleFlowAutoAdvance={vi.fn()}
        onFocusItem={vi.fn()}
        onDismissItem={vi.fn()}
      />
    );

    const actionRow = screen.getByTestId("attention-strip-actions");
    expect(actionRow.className).toContain("flex-wrap");
    const flowBtn = screen.getByTestId("attention-strip-flow-toggle");
    expect(flowBtn.querySelector("span")?.className).toContain("truncate");
    unmount();

    render(
      <AttentionQueueDrawer
        snapshot={{
          ...makeSnapshot(
            [
              makeItem({ id: "orca-1", sourceId: "orca", sourceLabel: "Orca" }),
              makeItem({
                id: "slack-1",
                sourceId: "slack",
                sourceLabel: "Slack Direct Messages",
              }),
            ],
            1
          ),
          flowAutoAdvance: true,
          flowAutoAdvanceApp: "Visual Studio Code",
        }}
        onToggleFlowAutoAdvance={vi.fn()}
        onFocusNext={vi.fn()}
        onFocusItem={vi.fn()}
        onDismissItem={vi.fn()}
        onClose={vi.fn()}
      />
    );

    const filterStrip = screen.getByTestId("attention-source-filters");
    const filterButtons = Array.from(filterStrip.querySelectorAll("button"));
    expect(filterButtons.length).toBeGreaterThanOrEqual(3);
    for (const btn of filterButtons) {
      expect(btn.className).toContain("shrink-0");
      expect(btn.className).toContain("whitespace-nowrap");
    }
    const drawerFlowBtn = screen.getByTestId("attention-flow-toggle");
    expect(drawerFlowBtn.querySelector("span")?.className).toContain("truncate");
  });
});
