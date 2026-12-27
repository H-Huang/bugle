import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import {
  AmbientInsightCard,
  AmbientSuggestionStrip,
} from "../components/AmbientInsightCard";
import {
  cardMatchesFocusedContext,
  computeAutoMorphCompact,
  computeCompactHudMetrics,
  formatContextChipParts,
  getFollowupQuestions,
  getHudWindowSizeDimensions,
  isRedundantAppSubContext,
  mergeFocusedWindowUpdate,
  resolveDistinctSubContext,
  resolveHudContextScope,
  shouldHideCardContextBadge,
  stripLeadingTitleDecoration,
} from "../lib/hudSurface";
import type { AnchorPillPayload } from "../types";

const SAMPLE_AMBIENT: AnchorPillPayload = {
  id: "ambient-chrome-1",
  mode: "ambient",
  contextKey: "app:chrome:crdt",
  appName: "Google Chrome",
  contextBadge: "Google Chrome · CRDTs",
  windowTitle: "Designing Local-First CRDTs",
  selectedText: null,
  primaryQuestion: "Summarize this page",
  secondaryQuestions: ["What are the main trade-offs?", "Give a concrete example"],
  activeQuestion: "Summarize this page",
  answerMarkdown: "- **Core idea:** State-based CRDTs converge without coordination.",
  cached: true,
  streaming: false,
  expanded: true,
  apiKeyConfigured: true,
  error: null,
};

describe("hudSurface scope & auto-morphing", () => {
  it("classifies Orca, coding, dictation, calls, and redacted windows as workspace", () => {
    expect(
      resolveHudContextScope({
        scenario: "coding",
        dictateArmed: true,
        callActive: false,
        focusedAppName: "Orca",
        redacted: false,
      })
    ).toBe("workspace");

    expect(
      resolveHudContextScope({
        scenario: "general",
        dictateArmed: true,
        callActive: false,
        focusedAppName: "Orca",
        redacted: false,
      })
    ).toBe("workspace");

    expect(
      resolveHudContextScope({
        scenario: "meeting",
        dictateArmed: false,
        callActive: false,
        focusedAppName: "Google Chrome",
        redacted: false,
      })
    ).toBe("workspace");

    expect(
      resolveHudContextScope({
        scenario: "general",
        dictateArmed: false,
        callActive: true,
        focusedAppName: "Google Chrome",
        redacted: false,
      })
    ).toBe("workspace");

    expect(
      resolveHudContextScope({
        scenario: "general",
        dictateArmed: false,
        callActive: false,
        focusedAppName: "Google Chrome",
        redacted: true,
      })
    ).toBe("workspace");

    expect(
      resolveHudContextScope({
        scenario: "general",
        dictateArmed: false,
        callActive: false,
        focusedAppName: "",
        redacted: false,
      })
    ).toBe("workspace");
  });

  it("keeps Chrome & reading apps in reading scope even when cursor is in a search/URL box, while respecting explicit typeApps", () => {
    expect(
      resolveHudContextScope({
        scenario: "general",
        dictateArmed: true,
        callActive: false,
        focusedAppName: "Google Chrome",
        redacted: false,
        voiceAppRouting: { mode: "codingApps", typeApps: [], askApps: [] },
      })
    ).toBe("reading");

    expect(
      resolveHudContextScope({
        scenario: null,
        dictateArmed: false,
        callActive: false,
        focusedAppName: "Preview",
        redacted: false,
      })
    ).toBe("reading");

    // Explicit typeApps override moves Chrome into workspace scope.
    expect(
      resolveHudContextScope({
        scenario: "general",
        dictateArmed: true,
        callActive: false,
        focusedAppName: "Google Chrome",
        redacted: false,
        voiceAppRouting: {
          mode: "codingApps",
          typeApps: ["Google Chrome"],
          askApps: [],
        },
      })
    ).toBe("workspace");
  });

  it("morphs smoothly on workspace <-> reading transitions and initial reading hydration without fighting user activity", () => {
    // Initial hydration while focused on Chrome morphs to compact pill.
    expect(
      computeAutoMorphCompact({
        autoMorphEnabled: true,
        prevScope: null,
        nextScope: "reading",
        manualOverrideScope: null,
        isCompact: false,
        showSettings: false,
        isStreaming: false,
        ambientStreaming: false,
        ambientExpanded: false,
      })
    ).toEqual({ nextCompact: true, clearManualOverride: false, deferred: false });

    // Switching from Orca (workspace) -> Chrome (reading) collapses to compact pill.
    expect(
      computeAutoMorphCompact({
        autoMorphEnabled: true,
        prevScope: "workspace",
        nextScope: "reading",
        manualOverrideScope: null,
        isCompact: false,
        showSettings: false,
        isStreaming: false,
        ambientStreaming: false,
        ambientExpanded: false,
      })
    ).toEqual({ nextCompact: true, clearManualOverride: false, deferred: false });

    // Switching from Chrome (reading) -> Orca (workspace) expands back to Full HUD and clears manual override.
    expect(
      computeAutoMorphCompact({
        autoMorphEnabled: true,
        prevScope: "reading",
        nextScope: "workspace",
        manualOverrideScope: "reading",
        isCompact: true,
        showSettings: false,
        isStreaming: false,
        ambientStreaming: false,
        ambientExpanded: false,
      })
    ).toEqual({ nextCompact: false, clearManualOverride: true, deferred: false });

    // Never collapses while Settings is open or streaming is active (marks deferred).
    expect(
      computeAutoMorphCompact({
        autoMorphEnabled: true,
        prevScope: "workspace",
        nextScope: "reading",
        manualOverrideScope: null,
        isCompact: false,
        showSettings: true,
        isStreaming: false,
        ambientStreaming: false,
        ambientExpanded: false,
      })
    ).toEqual({ nextCompact: null, clearManualOverride: false, deferred: true });

    expect(
      computeAutoMorphCompact({
        autoMorphEnabled: true,
        prevScope: "workspace",
        nextScope: "reading",
        manualOverrideScope: null,
        isCompact: false,
        showSettings: false,
        isStreaming: true,
        ambientStreaming: false,
        ambientExpanded: false,
      })
    ).toEqual({ nextCompact: null, clearManualOverride: false, deferred: true });

    // Stays put when scope did not transition (manual toggle respected).
    expect(
      computeAutoMorphCompact({
        autoMorphEnabled: true,
        prevScope: "reading",
        nextScope: "reading",
        manualOverrideScope: "reading",
        isCompact: false,
        showSettings: false,
        isStreaming: false,
        ambientStreaming: false,
        ambientExpanded: false,
      })
    ).toEqual({ nextCompact: null, clearManualOverride: false, deferred: false });

    // Disabled auto-morph never changes compact state.
    expect(
      computeAutoMorphCompact({
        autoMorphEnabled: false,
        prevScope: "workspace",
        nextScope: "reading",
        manualOverrideScope: null,
        isCompact: false,
        showSettings: false,
        isStreaming: false,
        ambientStreaming: false,
        ambientExpanded: false,
      })
    ).toEqual({ nextCompact: null, clearManualOverride: false, deferred: false });
  });
});

describe("AmbientInsightCard", () => {
  it("renders inline Page Insight and wires follow-up chips, input, collapse, dismiss, and escalation", () => {
    const onAsk = vi.fn();
    const onCollapseToPill = vi.fn();
    const onDismiss = vi.fn();
    const onSendToHud = vi.fn();
    const onCopy = vi.fn();

    render(
      <AmbientInsightCard
        payload={SAMPLE_AMBIENT}
        onAsk={onAsk}
        onCollapseToPill={onCollapseToPill}
        onDismiss={onDismiss}
        onSendToHud={onSendToHud}
        onCopy={onCopy}
      />
    );

    expect(screen.getByTestId("ambient-insight-card")).toBeInTheDocument();
    expect(screen.getByText("Page Insight")).toBeInTheDocument();
    expect(screen.getByText("Instant")).toBeInTheDocument();
    expect(screen.getByText("Summarize this page")).toBeInTheDocument();
    expect(screen.getByText(/State-based CRDTs converge/)).toBeInTheDocument();

    fireEvent.click(screen.getByText("What are the main trade-offs?"));
    expect(onAsk).toHaveBeenCalledWith("What are the main trade-offs?", "ambient");

    const input = screen.getByPlaceholderText("Ask a follow-up about this page…");
    fireEvent.change(input, { target: { value: "Compare with OT" } });
    fireEvent.submit(input.closest("form")!);
    expect(onAsk).toHaveBeenCalledWith("Compare with OT", "custom");

    fireEvent.click(screen.getByText("Copy"));
    expect(onCopy).toHaveBeenCalledWith(SAMPLE_AMBIENT.answerMarkdown);

    fireEvent.click(screen.getByText("Ask in HUD"));
    expect(onSendToHud).toHaveBeenCalledWith("Summarize this page");

    fireEvent.click(screen.getByLabelText("Collapse to pill"));
    expect(onCollapseToPill).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByLabelText("Dismiss page insight"));
    expect(onDismiss).toHaveBeenCalledTimes(1);
  });
});

describe("getFollowupQuestions & AmbientSuggestionStrip", () => {
  it("deduplicates follow-up questions case-insensitively and omits the active question", () => {
    expect(
      getFollowupQuestions({
        primaryQuestion: "Summarize this page",
        secondaryQuestions: [
          "summarize this page",
          "  ",
          "What are the trade-offs?",
          "what are the trade-offs?",
          "Give an example",
        ],
        activeQuestion: "Summarize this page",
      })
    ).toEqual(["What are the trade-offs?", "Give an example"]);
  });

  it("renders compact and banner AmbientSuggestionStrip variants with Ready/+N badges", () => {
    const onOpen = vi.fn();
    const onDismiss = vi.fn();

    const { rerender } = render(
      <AmbientSuggestionStrip
        variant="compact"
        payload={SAMPLE_AMBIENT}
        onOpen={onOpen}
        onDismiss={onDismiss}
      />
    );

    expect(screen.getByTestId("compact-ambient-strip")).toBeInTheDocument();
    expect(screen.getByText("Ready")).toBeInTheDocument();
    fireEvent.click(screen.getByText("Summarize this page"));
    expect(onOpen).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByLabelText("Dismiss page suggestion"));
    expect(onDismiss).toHaveBeenCalledTimes(1);

    rerender(
      <AmbientSuggestionStrip
        variant="compact"
        payload={{ ...SAMPLE_AMBIENT, cached: false, answerMarkdown: "" }}
        onOpen={onOpen}
        onDismiss={onDismiss}
      />
    );
    expect(screen.getByText("+2")).toBeInTheDocument();

    rerender(
      <AmbientSuggestionStrip
        variant="banner"
        payload={SAMPLE_AMBIENT}
        onOpen={onOpen}
        onDismiss={onDismiss}
      />
    );
    expect(screen.getByTestId("expanded-ambient-banner")).toBeInTheDocument();
    expect(screen.getByText("Ready")).toBeInTheDocument();
  });

  it("computes exact compact HUD pill dimensions for every body combination", () => {
    const base = {
      showDictationStrip: false,
      dictationHasQuickActions: false,
      showAmbientStrip: false,
      showVoiceFlagStrip: false,
      voiceFlagTranscribing: false,
      showBannerStrip: false,
      pinnedSessionActive: false,
    };

    expect(computeCompactHudMetrics(base)).toEqual({
      hasBody: false,
      width: 248,
      height: 44,
    });

    expect(
      computeCompactHudMetrics({ ...base, pinnedSessionActive: true })
    ).toEqual({
      hasBody: false,
      width: 288,
      height: 44,
    });

    expect(
      computeCompactHudMetrics({ ...base, showAmbientStrip: true })
    ).toEqual({
      hasBody: true,
      width: 340,
      height: 76,
    });

    expect(
      computeCompactHudMetrics({ ...base, showDictationStrip: true })
    ).toEqual({
      hasBody: true,
      width: 360,
      height: 90,
    });

    expect(
      computeCompactHudMetrics({
        ...base,
        showDictationStrip: true,
        dictationHasQuickActions: true,
      })
    ).toEqual({
      hasBody: true,
      width: 400,
      height: 90,
    });

    expect(
      computeCompactHudMetrics({ ...base, showVoiceFlagStrip: true })
    ).toEqual({
      hasBody: true,
      width: 380,
      height: 78,
    });

    expect(
      computeCompactHudMetrics({
        ...base,
        showVoiceFlagStrip: true,
        voiceFlagTranscribing: true,
      })
    ).toEqual({
      hasBody: true,
      width: 340,
      height: 76,
    });

    expect(
      computeCompactHudMetrics({ ...base, showBannerStrip: true })
    ).toEqual({
      hasBody: true,
      width: 300,
      height: 70,
    });

    expect(
      computeCompactHudMetrics({
        ...base,
        showAmbientStrip: true,
        showBannerStrip: true,
      })
    ).toEqual({
      hasBody: true,
      width: 340,
      height: 104,
    });
  });

  it("suppresses redundant status-dot window titles like '● Orca' while keeping real sub-contexts", () => {
    expect(stripLeadingTitleDecoration("● Orca")).toBe("Orca");
    expect(stripLeadingTitleDecoration("• Slack")).toBe("Slack");
    expect(stripLeadingTitleDecoration("(3) Messages")).toBe("Messages");

    expect(isRedundantAppSubContext("Orca", "● Orca")).toBe(true);
    expect(isRedundantAppSubContext("Slack", "(12) Slack")).toBe(true);
    expect(
      isRedundantAppSubContext("Orca", "computer-hud / main")
    ).toBe(false);

    expect(resolveDistinctSubContext("Orca", "", "● Orca")).toEqual({
      label: "",
      isStructured: false,
    });
    expect(resolveDistinctSubContext("Orca", "● Orca", "● Orca")).toEqual({
      label: "",
      isStructured: false,
    });
    expect(
      resolveDistinctSubContext(
        "Orca",
        "computer-hud / main · Improving UI",
        "● Orca"
      )
    ).toEqual({
      label: "computer-hud / main · Improving UI",
      isStructured: true,
    });
    expect(
      resolveDistinctSubContext("Slack", "", "• #engineering")
    ).toEqual({
      label: "#engineering",
      isStructured: false,
    });
  });

  it("maps HUD window size presets to expected dimensions with Standard fallback", () => {
    expect(getHudWindowSizeDimensions("compact")).toEqual({
      width: 488,
      height: 620,
    });
    expect(getHudWindowSizeDimensions("standard")).toEqual({
      width: 560,
      height: 720,
    });
    expect(getHudWindowSizeDimensions("large")).toEqual({
      width: 660,
      height: 820,
    });
    expect(getHudWindowSizeDimensions("extraLarge")).toEqual({
      width: 760,
      height: 860,
    });
    expect(getHudWindowSizeDimensions(undefined)).toEqual({
      width: 560,
      height: 720,
    });
  });

  it("preserves enriched focused sub-context when an un-enriched contextChanged snapshot arrives for the same window", () => {
    const enriched = {
      appName: "Orca",
      windowTitle: "● Orca",
      pid: 9354,
      contextLabel: "computer-hud / main · Improving UI",
      contextKey: "orca:wt-1|pane:tab-a",
      focusedElementEditable: true,
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };
    const snapshotWithoutSubContext = {
      appName: "Orca",
      windowTitle: "● Orca",
      pid: 9354,
      contextLabel: null,
      contextKey: null,
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };

    const merged = mergeFocusedWindowUpdate(enriched, snapshotWithoutSubContext);
    expect(merged.contextLabel).toBe("computer-hud / main · Improving UI");
    expect(merged.contextKey).toBe("orca:wt-1|pane:tab-a");
    expect(merged.focusedElementEditable).toBe(true);

    // Switching to another app replaces the context cleanly.
    const chromeWin = {
      appName: "Google Chrome",
      windowTitle: "Docs — Google Chrome",
      pid: 1200,
      url: "https://docs.example.com",
      contextLabel: null,
      contextKey: null,
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };
    const switched = mergeFocusedWindowUpdate(enriched, chromeWin);
    expect(switched.appName).toBe("Google Chrome");
    expect(switched.contextKey).toBeNull();
  });

  it("never conflates distinct tabs of the same app when one side lacks granular context and always keeps dictation context badges", () => {
    const unenrichedOrca = {
      appName: "Orca",
      windowTitle: "● Orca",
      contextLabel: null,
      contextKey: null,
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };
    const tabAMeta = {
      appName: "Orca",
      contextLabel: "computer-hud / main · Tab A",
      contextKey: "orca:wt-1|pane:tab-a",
      targetMode: "focusedAppPaste" as const,
    };

    // Un-enriched focused Orca window must NOT match a card tagged with a specific Orca tab.
    expect(cardMatchesFocusedContext(tabAMeta, unenrichedOrca, false)).toBe(false);

    // Even when focused on the exact same Orca tab, dictation cards must keep their submitted context badge.
    const focusedTabA = {
      ...unenrichedOrca,
      contextLabel: "computer-hud / main · Tab A",
      contextKey: "orca:wt-1|pane:tab-a",
    };
    expect(cardMatchesFocusedContext(tabAMeta, focusedTabA, false)).toBe(true);
    expect(
      shouldHideCardContextBadge(
        { source: "live-dictation", metadata: tabAMeta },
        {
          transcriptOpen: false,
          feedContextFilter: "all",
          focusedWindow: focusedTabA,
          focusedWindowRedacted: false,
        }
      )
    ).toBe(false);
    expect(
      shouldHideCardContextBadge(
        { source: "live-dictation", metadata: tabAMeta },
        {
          transcriptOpen: false,
          feedContextFilter: "current",
          focusedWindow: focusedTabA,
          focusedWindowRedacted: false,
        }
      )
    ).toBe(false);

    // Non-dictation cards matching the exact focused context still hide duplicate header badges.
    expect(
      shouldHideCardContextBadge(
        {
          source: "voice",
          metadata: {
            appName: "Orca",
            contextLabel: "computer-hud / main · Tab A",
            contextKey: "orca:wt-1|pane:tab-a",
            targetMode: "directVlm",
          },
        },
        {
          transcriptOpen: false,
          feedContextFilter: "all",
          focusedWindow: focusedTabA,
          focusedWindowRedacted: false,
        }
      )
    ).toBe(true);
  });

  it("formats concise context descriptor chips for Orca worktrees and other apps while keeping full tooltips", () => {
    // Orca on default branch (main/master): lead with tab title, drop "Orca ·" and "/ main"
    expect(
      formatContextChipParts(
        "Orca",
        "computer-hud / main · Improving Chrome Summarization Pill"
      )
    ).toEqual({
      primary: "Improving Chrome Summarization Pill",
      secondary: "computer-hud",
      full: "Orca · computer-hud / main · Improving Chrome Summarization Pill",
    });

    // Orca on non-default feature branch keeps compact repo/branch secondary tag
    expect(
      formatContextChipParts(
        "Orca",
        "computer-hud / feat-ghost-cursor · Audit Loop"
      )
    ).toEqual({
      primary: "Audit Loop",
      secondary: "computer-hud/feat-ghost-cursor",
      full: "Orca · computer-hud / feat-ghost-cursor · Audit Loop",
    });

    // Orca worktree without tab title
    expect(formatContextChipParts("Orca", "computer-hud / main")).toEqual({
      primary: "computer-hud",
      secondary: "Orca",
      full: "Orca · computer-hud / main",
    });
    expect(
      formatContextChipParts("Orca", "computer-hud / main", {
        includeApp: false,
      })
    ).toEqual({
      primary: "computer-hud",
      secondary: undefined,
      full: "Orca · computer-hud / main",
    });

    // Non-Orca apps shorten verbose app prefixes and lead with the page/channel
    expect(
      formatContextChipParts("Google Chrome", "Grafana Traces")
    ).toEqual({
      primary: "Grafana Traces",
      secondary: "Chrome",
      full: "Google Chrome · Grafana Traces",
    });
    expect(
      formatContextChipParts("Visual Studio Code", "engine.rs", {
        includeApp: false,
      })
    ).toEqual({
      primary: "engine.rs",
      secondary: undefined,
      full: "Visual Studio Code · engine.rs",
    });
  });
});
