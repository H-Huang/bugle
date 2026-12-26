import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { AmbientInsightCard } from "../components/AmbientInsightCard";
import {
  computeAutoMorphCompact,
  resolveHudContextScope,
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
