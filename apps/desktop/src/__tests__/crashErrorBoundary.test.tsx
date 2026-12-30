import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { FrontendCrashReportResult } from "../types";

const mockApi = vi.hoisted(() => ({
  reportFrontendCrash: vi.fn(),
  copyToClipboard: vi.fn(),
  openMyDataPath: vi.fn(),
}));

vi.mock("../lib/ipc", () => ({
  api: mockApi,
}));

import {
  CrashErrorBoundary,
  reportFrontendCrashSafe,
  resetFrontendCrashReporterForTests,
} from "../components/CrashErrorBoundary";

function Boom({ message }: { message: string }): never {
  throw new Error(message);
}

describe("CrashErrorBoundary & frontend crash reporting", () => {
  const sampleReport: FrontendCrashReportResult = {
    id: "crash-test-1",
    signature: "frontend_error:TypeError in HudCard",
    bundleDir: "/Users/dev/Library/Application Support/bugle/dev-recorder/crashes/20261231-frontend_error-crash-test-1",
    issueMarkdown: "# Bugle Crash Report\n\n- Kind: `frontend_error`\n",
  };

  beforeEach(() => {
    vi.clearAllMocks();
    resetFrontendCrashReporterForTests();
    mockApi.reportFrontendCrash.mockResolvedValue(sampleReport);
    mockApi.copyToClipboard.mockResolvedValue(undefined);
    mockApi.openMyDataPath.mockResolvedValue(undefined);
  });

  it("captures React render errors, saves a crash bundle, and supports copying the GitHub issue or revealing the bundle", async () => {
    const user = userEvent.setup();
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      render(
        <CrashErrorBoundary>
          <Boom message="Cannot read properties of undefined (reading 'cards')" />
        </CrashErrorBoundary>
      );

      expect(screen.getByTestId("crash-error-boundary")).toBeInTheDocument();
      expect(
        screen.getByText(/Cannot read properties of undefined/i)
      ).toBeInTheDocument();

      await waitFor(() => {
        expect(mockApi.reportFrontendCrash).toHaveBeenCalledTimes(1);
      });
      expect(mockApi.reportFrontendCrash).toHaveBeenCalledWith(
        expect.objectContaining({
          kind: "frontend_error",
          message: "Cannot read properties of undefined (reading 'cards')",
        })
      );

      const revealBtn = await screen.findByRole("button", {
        name: /Reveal bundle/i,
      });
      await user.click(revealBtn);
      expect(mockApi.openMyDataPath).toHaveBeenCalledWith(
        sampleReport.bundleDir
      );

      const copyBtn = screen.getByRole("button", {
        name: /Copy GitHub Issue/i,
      });
      await user.click(copyBtn);
      await waitFor(() => {
        expect(mockApi.copyToClipboard).toHaveBeenCalledWith(
          sampleReport.issueMarkdown
        );
      });
    } finally {
      errorSpy.mockRestore();
    }
  });

  it("deduplicates identical frontend crash signatures within the cooldown window while allowing distinct errors", async () => {
    const first = await reportFrontendCrashSafe({
      kind: "frontend_rejection",
      message: "IPC timeout on get_bootstrap_state",
    });
    const duplicate = await reportFrontendCrashSafe({
      kind: "frontend_rejection",
      message: "IPC timeout on get_bootstrap_state",
    });
    const distinct = await reportFrontendCrashSafe({
      kind: "frontend_error",
      message: "WebAudio context failed to resume",
    });

    expect(first).toEqual(sampleReport);
    expect(duplicate).toBeNull();
    expect(distinct).toEqual(sampleReport);
    expect(mockApi.reportFrontendCrash).toHaveBeenCalledTimes(2);
  });
});
