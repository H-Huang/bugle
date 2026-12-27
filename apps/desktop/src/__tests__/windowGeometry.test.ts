import { beforeEach, describe, expect, it, vi } from "vitest";

function deferred<T>() {
  let resolve!: (val: T) => void;
  const promise = new Promise<T>((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

const mockSetSize = vi.fn().mockResolvedValue(undefined);
const mockSetPosition = vi.fn().mockResolvedValue(undefined);
const mockInnerSize = vi.fn();
const mockOuterPosition = vi.fn();
const mockScaleFactor = vi.fn();
const mockCurrentMonitor = vi.fn();
const mockAvailableMonitors = vi.fn();

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(),
}));
vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn(),
}));
vi.mock("@tauri-apps/api/window", () => ({
  LogicalSize: class LogicalSize {
    width: number;
    height: number;
    constructor(width: number, height: number) {
      this.width = width;
      this.height = height;
    }
  },
  PhysicalPosition: class PhysicalPosition {
    x: number;
    y: number;
    constructor(x: number, y: number) {
      this.x = x;
      this.y = y;
    }
  },
  getCurrentWindow: () => ({
    innerSize: mockInnerSize,
    outerPosition: mockOuterPosition,
    scaleFactor: mockScaleFactor,
    setSize: mockSetSize,
    setPosition: mockSetPosition,
  }),
  currentMonitor: mockCurrentMonitor,
  availableMonitors: mockAvailableMonitors,
}));

describe("window geometry sequencing in ipc.ts", () => {
  beforeEach(() => {
    vi.resetModules();
    mockSetSize.mockReset().mockResolvedValue(undefined);
    mockSetPosition.mockReset().mockResolvedValue(undefined);
    mockInnerSize.mockReset().mockResolvedValue({ width: 420, height: 600 });
    mockOuterPosition.mockReset().mockResolvedValue({ x: 100, y: 100 });
    mockScaleFactor.mockReset().mockResolvedValue(1);
    mockCurrentMonitor.mockReset().mockResolvedValue({
      position: { x: 0, y: 0 },
      size: { width: 1920, height: 1080 },
    });
    mockAvailableMonitors.mockReset().mockResolvedValue([
      {
        position: { x: 0, y: 0 },
        size: { width: 1920, height: 1080 },
      },
    ]);
  });

  it("cancels an in-flight setSettingsWindowExpanded(true) when collapsed before metrics resolve", async () => {
    const sizeDef = deferred<{ width: number; height: number }>();
    mockInnerSize.mockReturnValueOnce(sizeDef.promise);

    const { api } = await import("../lib/ipc");
    const expandPromise = api.setSettingsWindowExpanded(true);

    // User immediately closes Settings while innerSize() is still pending.
    await api.setSettingsWindowExpanded(false);

    // Now the earlier expand metrics resolve — must NOT resize the closed window!
    sizeDef.resolve({ width: 420, height: 600 });
    await expandPromise;

    expect(mockSetSize).not.toHaveBeenCalled();
  });

  it("does not cancel an in-flight setCompactMode(false) on a no-op setSettingsWindowExpanded(false)", async () => {
    const sizeDef = deferred<{ width: number; height: number }>();
    mockInnerSize.mockReturnValueOnce(sizeDef.promise);

    const { api } = await import("../lib/ipc");
    const expandHudPromise = api.setCompactMode(false);

    // Unmounting non-expanded Settings calls setSettingsWindowExpanded(false) as a no-op.
    await api.setSettingsWindowExpanded(false);

    sizeDef.resolve({ width: 248, height: 44 });
    await expandHudPromise;

    expect(mockSetSize).toHaveBeenCalledTimes(1);
  });
});
