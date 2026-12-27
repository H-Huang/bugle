import { describe, it, expect, beforeEach, vi } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import {
  createDefaultSettings,
  mockApi,
  resetHudAppMocks,
} from "../test/mockHudApp";
import { UpdatesPanel } from "../settings/UpdatesPanel";

vi.mock("../lib/ipc", async () => {
  const actual = await vi.importActual<typeof import("../lib/ipc")>(
    "../lib/ipc"
  );
  return {
    ...actual,
    api: mockApi,
  };
});

describe("UpdatesPanel", () => {
  beforeEach(() => {
    resetHudAppMocks();
  });

  it("checks for updates, renders release notes, and installs latest update", async () => {
    mockApi.checkForUpdates.mockResolvedValueOnce({
      currentVersion: "0.1.0",
      channel: "stable",
      configured: true,
      updateAvailable: true,
      latestVersion: "0.2.0",
      releaseNotes: "Added live voice pipeline improvements.",
      publishedAt: "2026-12-26T18:00:00Z",
      targetTag: "v0.2.0",
      manifestUrl:
        "https://github.com/H-Huang/computer-hud/releases/latest/download/latest.json",
      isDowngrade: false,
      checkedAt: "2026-12-26T18:05:00Z",
      statusMessage: null,
    });

    const onUpdateSettings = vi.fn();
    render(
      <UpdatesPanel
        settings={createDefaultSettings()}
        onUpdateSettings={onUpdateSettings}
      />
    );

    await screen.findByText(/Installed Version: v0\.1\.0/);
    fireEvent.click(screen.getByRole("button", { name: /Check for Updates/i }));

    await screen.findByText(/v0\.2\.0 is ready/i);
    expect(
      screen.getByText(/Added live voice pipeline improvements/i)
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Install & Restart/i }));
    await waitFor(() => {
      expect(mockApi.installUpdate).toHaveBeenCalledWith({
        targetTag: null,
        channel: "stable",
        restartAfter: true,
      });
    });
  });

  it("switches release channel and triggers a channel-scoped check", async () => {
    const onUpdateSettings = vi.fn();
    render(
      <UpdatesPanel
        settings={createDefaultSettings()}
        onUpdateSettings={onUpdateSettings}
      />
    );

    await screen.findByText(/Installed Version: v0\.1\.0/);
    fireEvent.click(screen.getByText("Beta"));

    expect(onUpdateSettings).toHaveBeenCalledWith({ channel: "beta" });
    await waitFor(() => {
      expect(mockApi.checkForUpdates).toHaveBeenCalledWith("beta");
    });
  });

  it("supports switching or rolling back to a specific signed release tag", async () => {
    mockApi.listAvailableReleases.mockResolvedValueOnce([
      {
        tag: "v0.2.0-beta.1",
        version: "0.2.0-beta.1",
        name: "Beta 0.2.0",
        notes: "Preview build",
        publishedAt: "2026-12-26T12:00:00Z",
        prerelease: true,
        isCurrent: false,
        channel: "beta",
        hasUpdaterManifest: true,
        manifestUrl: "https://example.com/v0.2.0-beta.1/latest.json",
        htmlUrl: "https://github.com/H-Huang/computer-hud/releases/tag/v0.2.0-beta.1",
      },
      {
        tag: "v0.1.0",
        version: "0.1.0",
        name: "v0.1.0",
        notes: "Current stable",
        publishedAt: "2026-12-20T12:00:00Z",
        prerelease: false,
        isCurrent: true,
        channel: "stable",
        hasUpdaterManifest: true,
        manifestUrl: "https://example.com/v0.1.0/latest.json",
        htmlUrl: "https://github.com/H-Huang/computer-hud/releases/tag/v0.1.0",
      },
      {
        tag: "v0.0.9",
        version: "0.0.9",
        name: "v0.0.9",
        notes: "Previous stable release",
        publishedAt: "2026-12-10T12:00:00Z",
        prerelease: false,
        isCurrent: false,
        channel: "stable",
        hasUpdaterManifest: true,
        manifestUrl: "https://example.com/v0.0.9/latest.json",
        htmlUrl: "https://github.com/H-Huang/computer-hud/releases/tag/v0.0.9",
      },
    ]);

    render(
      <UpdatesPanel
        settings={createDefaultSettings()}
        onUpdateSettings={vi.fn()}
      />
    );

    await screen.findByText("v0.0.9");
    const switchButtons = screen.getAllByRole("button", { name: /Switch/i });
    expect(switchButtons).toHaveLength(2); // v0.2.0-beta.1 and v0.0.9 (not current v0.1.0)

    fireEvent.click(switchButtons[1]);
    fireEvent.click(screen.getByRole("button", { name: /Confirm & Restart/i }));

    await waitFor(() => {
      expect(mockApi.installUpdate).toHaveBeenCalledWith({
        targetTag: "v0.0.9",
        channel: "stable",
        restartAfter: true,
      });
    });
  });

  it("unchecking prereleases fetches stable-only releases without overwriting with prereleases", async () => {
    render(
      <UpdatesPanel
        settings={createDefaultSettings()}
        onUpdateSettings={vi.fn()}
      />
    );

    await screen.findByText(/Installed Version: v0\.1\.0/);
    expect(mockApi.listAvailableReleases).toHaveBeenCalledTimes(1);
    expect(mockApi.listAvailableReleases).toHaveBeenLastCalledWith(true);

    const checkbox = screen.getByRole("checkbox", {
      name: /Show Beta & Nightly prereleases/i,
    });
    fireEvent.click(checkbox);

    await waitFor(() => {
      expect(mockApi.listAvailableReleases).toHaveBeenCalledTimes(2);
    });
    expect(mockApi.listAvailableReleases).toHaveBeenLastCalledWith(false);
  });

  it("ignores out-of-order channel check responses so stale channel results do not overwrite newer ones", async () => {
    let resolveBeta!: (v: unknown) => void;
    let resolveNightly!: (v: unknown) => void;
    mockApi.checkForUpdates.mockImplementation((channel: string) => {
      if (channel === "beta") {
        return new Promise((resolve) => {
          resolveBeta = resolve;
        });
      }
      return new Promise((resolve) => {
        resolveNightly = resolve;
      });
    });

    render(
      <UpdatesPanel
        settings={createDefaultSettings()}
        onUpdateSettings={vi.fn()}
      />
    );

    await screen.findByText(/Installed Version: v0\.1\.0/);

    fireEvent.click(screen.getByText("Beta"));
    fireEvent.click(screen.getByText("Nightly"));

    // Nightly resolves first with 0.3.0-nightly.1, then stale Beta resolves later with 0.2.0-beta.1.
    resolveNightly({
      currentVersion: "0.1.0",
      channel: "nightly",
      configured: true,
      updateAvailable: true,
      latestVersion: "0.3.0-nightly.1",
      releaseNotes: null,
      publishedAt: null,
      checkedAt: "2026-04-20T18:00:00.000Z",
    });

    await screen.findByText(/0\.3\.0-nightly\.1/);

    resolveBeta({
      currentVersion: "0.1.0",
      channel: "beta",
      configured: true,
      updateAvailable: true,
      latestVersion: "0.2.0-beta.1",
      releaseNotes: null,
      publishedAt: null,
      checkedAt: "2026-04-20T17:59:00.000Z",
    });

    await waitFor(() => {
      expect(screen.queryByText(/0\.2\.0-beta\.1/)).not.toBeInTheDocument();
    });
    expect(screen.getByText(/0\.3\.0-nightly\.1/)).toBeInTheDocument();
  });

  it("preserves installed version and configured status when autoCheckOnMount fails concurrently with loadStatus", async () => {
    mockApi.getUpdaterStatus.mockResolvedValue({
      currentVersion: "0.3.2",
      channel: "stable",
      configured: true,
      restartRequired: true,
      lastCheck: null,
    });
    mockApi.checkForUpdates.mockRejectedValue(new Error("offline"));

    render(
      <UpdatesPanel
        settings={createDefaultSettings()}
        onUpdateSettings={vi.fn()}
        autoCheckOnMount
      />
    );

    await screen.findByText(/Installed Version: v0\.3\.2/);
    expect(screen.queryByText(/Key Unset/)).not.toBeInTheDocument();
    expect(screen.getByText(/Restart Now/i)).toBeInTheDocument();
    expect(screen.getByText(/offline/i)).toBeInTheDocument();
  });
});
