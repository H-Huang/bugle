import { beforeEach, describe, expect, it, vi } from "vitest";

const invokeMock = vi.fn();
const listenMock = vi.fn();
const writeTextMock = vi.fn();
const outerPositionMock = vi.fn();
const innerSizeMock = vi.fn();
const scaleFactorMock = vi.fn();
const setPositionMock = vi.fn();
const setSizeMock = vi.fn();
const onMovedMock = vi.fn();

vi.mock("@tauri-apps/api/core", () => ({
  invoke: (...args: unknown[]) => invokeMock(...args),
}));

vi.mock("@tauri-apps/api/event", () => ({
  listen: (...args: unknown[]) => listenMock(...args),
}));

vi.mock("@tauri-apps/plugin-clipboard-manager", () => ({
  writeText: (...args: unknown[]) => writeTextMock(...args),
}));

vi.mock("@tauri-apps/api/window", () => ({
  PhysicalPosition: class PhysicalPosition {
    constructor(
      public x: number,
      public y: number
    ) {}
  },
  LogicalSize: class LogicalSize {
    constructor(
      public width: number,
      public height: number
    ) {}
  },
  availableMonitors: async () => [
    { position: { x: 0, y: 0 }, size: { width: 3024, height: 1964 } },
  ],
  currentMonitor: async () => ({
    position: { x: 0, y: 0 },
    size: { width: 3024, height: 1964 },
  }),
  getCurrentWindow: () => ({
    outerPosition: outerPositionMock,
    innerSize: innerSizeMock,
    scaleFactor: scaleFactorMock,
    setPosition: setPositionMock,
    setSize: setSizeMock,
    onMoved: onMovedMock,
  }),
}));

import { api } from "../lib/ipc";
import { mockApi } from "../test/mockHudApp";

describe("Frontend IPC bridge (`src/lib/ipc.ts`) & `mockHudApp` parity", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    invokeMock.mockResolvedValue(undefined);
    listenMock.mockResolvedValue(() => {});
    writeTextMock.mockResolvedValue(undefined);
    outerPositionMock.mockResolvedValue({ x: 400, y: 120 });
    innerSizeMock.mockResolvedValue({ width: 1120, height: 1440 });
    scaleFactorMock.mockResolvedValue(2);
    setPositionMock.mockResolvedValue(undefined);
    setSizeMock.mockResolvedValue(undefined);
    onMovedMock.mockResolvedValue(() => {});
  });

  it("keeps `mockApi` in 100% method parity with `src/lib/ipc.ts`", () => {
    const realKeys = Object.keys(api).sort();
    const mockKeys = new Set(Object.keys(mockApi));
    const missingFromMock = realKeys.filter((key) => !mockKeys.has(key));
    expect(missingFromMock).toEqual([]);
  });

  it("forwards camelCase arguments cleanly to Tauri `invoke` for key commands", async () => {
    await api.setSecretKey("openai", "sk-test");
    expect(invokeMock).toHaveBeenCalledWith("set_secret_key", {
      provider: "openai",
      key: "sk-test",
    });

    await api.saveDashcamClip({ lastMinutes: 15, title: "Incident repro" });
    expect(invokeMock).toHaveBeenCalledWith("save_dashcam_clip", {
      lastMinutes: 15,
      title: "Incident repro",
      flaggedExcerpts: null,
    });

    await api.clearMyDataStore("dashcam");
    expect(invokeMock).toHaveBeenCalledWith("clear_my_data_store", {
      storeId: "dashcam",
    });

    await api.setAlwaysOnVoiceMuted(true);
    expect(invokeMock).toHaveBeenCalledWith("set_always_on_voice_muted", {
      muted: true,
    });

    await api.restartApp();
    expect(invokeMock).toHaveBeenCalledWith("restart_app");
  });

  it("syncs window position on startup without issuing a competing `setPosition` jump", async () => {
    const dispose = api.initWindowPositionPersistence(() => false);
    await new Promise((r) => setTimeout(r, 20));
    expect(outerPositionMock).toHaveBeenCalled();
    expect(setPositionMock).not.toHaveBeenCalled();
    dispose();
  });

  it("writes clipboard text via native Rust `copy_to_clipboard` command first and falls back cleanly", async () => {
    await api.copyToClipboard("hello from Ask HUD");
    expect(invokeMock).toHaveBeenCalledWith("copy_to_clipboard", {
      text: "hello from Ask HUD",
    });
    expect(writeTextMock).not.toHaveBeenCalled();

    invokeMock.mockRejectedValueOnce(new Error("non-tauri env"));
    await api.copyToClipboard("fallback text");
    expect(writeTextMock).toHaveBeenCalledWith("fallback text");
  });
});
