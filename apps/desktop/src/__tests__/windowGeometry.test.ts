import { beforeEach, describe, expect, it, vi } from "vitest";

function deferred<T>() {
  let resolve!: (val: T) => void;
  const promise = new Promise<T>((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

const mockInvoke = vi.fn().mockResolvedValue(undefined);
const mockSetSize = vi.fn().mockResolvedValue(undefined);
const mockSetPosition = vi.fn().mockResolvedValue(undefined);
const mockInnerSize = vi.fn();
const mockOuterPosition = vi.fn();
const mockScaleFactor = vi.fn();
const mockCurrentMonitor = vi.fn();
const mockAvailableMonitors = vi.fn();

vi.mock("@tauri-apps/api/core", () => ({
  invoke: mockInvoke,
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
    window.localStorage.clear();
    mockInvoke.mockReset().mockResolvedValue(undefined);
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

  it("locks window resizing while collapsed and restores it on expand", async () => {
    const { api } = await import("../lib/ipc");

    await api.setCompactMode(true, 44, 248);
    expect(mockInvoke).toHaveBeenCalledWith(
      "set_main_window_resizable",
      expect.objectContaining({
        resizable: false,
        minWidth: 220,
        minHeight: 38,
      })
    );

    mockInvoke.mockClear();
    await api.setCompactMode(false);
    expect(mockInvoke).toHaveBeenLastCalledWith(
      "set_main_window_resizable",
      expect.objectContaining({
        resizable: true,
        minWidth: 380,
        minHeight: 360,
      })
    );
  });

  it("moves before resizing when growing a right-anchored compact pill so it never shoots off-edge", async () => {
    const callOrder: string[] = [];
    mockSetPosition.mockImplementation(async () => {
      callOrder.push("setPosition");
    });
    mockSetSize.mockImplementation(async () => {
      callOrder.push("setSize");
    });
    // Currently a right-anchored compact pill on a 1920x1080 @ 1x display.
    mockInnerSize.mockResolvedValue({ width: 248, height: 44 });
    mockOuterPosition.mockResolvedValue({ x: 1640, y: 40 });
    mockScaleFactor.mockResolvedValue(1);

    const { api } = await import("../lib/ipc");
    await api.setCompactMode(true, 90, 400);

    expect(callOrder).toEqual(["setPosition", "setSize"]);
    expect(mockSetPosition).toHaveBeenCalledWith(
      expect.objectContaining({ x: 1488, y: 40 })
    );
    expect(mockSetSize).toHaveBeenCalledWith(
      expect.objectContaining({ width: 400, height: 90 })
    );
  });

  it("uses destination monitor scaleFactor and moves before resizing across mixed-DPI displays", async () => {
    const callOrder: string[] = [];
    mockSetPosition.mockImplementation(async () => {
      callOrder.push("setPosition");
    });
    mockSetSize.mockImplementation(async () => {
      callOrder.push("setSize");
    });

    // Save a right-anchored compact pill on Display 2 (1x external monitor).
    window.localStorage.setItem(
      "computerHud.windowPosition.compact.v1",
      JSON.stringify({ x: 4600, y: 60, width: 248, anchorRight: true })
    );

    const retinaMon = {
      position: { x: 0, y: 0 },
      size: { width: 3024, height: 1746 },
      scaleFactor: 2,
    };
    const externalMon = {
      position: { x: 3024, y: 0 },
      size: { width: 1920, height: 1080 },
      scaleFactor: 1,
    };
    // Expanded HUD starts on Retina Display 1 (scale 2).
    mockInnerSize.mockResolvedValue({ width: 1120, height: 1440 });
    mockOuterPosition.mockResolvedValue({ x: 200, y: 120 });
    mockScaleFactor.mockResolvedValue(2);
    mockCurrentMonitor.mockResolvedValue(retinaMon);
    mockAvailableMonitors.mockResolvedValue([retinaMon, externalMon]);

    const { api } = await import("../lib/ipc");
    await api.setCompactMode(true, 44, 332);

    // Must move onto external 1x monitor FIRST, then apply logical size (332x44),
    // and right-anchor using 1x width (332), not Retina 2x width (664)!
    expect(callOrder).toEqual(["setPosition", "setSize"]);
    expect(mockSetPosition).toHaveBeenCalledWith(
      expect.objectContaining({ x: 4600 + (248 - 332), y: 60 })
    );
    expect(mockSetSize).toHaveBeenCalledWith(
      expect.objectContaining({ width: 332, height: 44 })
    );
  });

  it("rejects cross-slot window heights when persisting compact vs expanded positions", async () => {
    const { isWindowSizeValidForSlot } = await import(
      "../lib/hudWindowPosition"
    );

    expect(isWindowSizeValidForSlot("compact", 44)).toBe(true);
    expect(isWindowSizeValidForSlot("compact", 144)).toBe(true);
    expect(isWindowSizeValidForSlot("compact", 720)).toBe(false);

    expect(isWindowSizeValidForSlot("expanded", 720)).toBe(true);
    expect(isWindowSizeValidForSlot("expanded", 44)).toBe(false);
    expect(isWindowSizeValidForSlot("expanded", 0)).toBe(false);
  });

  it("applies compact min-size before shrinking and expanded min-size after expanding", async () => {
    const mon = {
      position: { x: 0, y: 0 },
      size: { width: 1920, height: 1080 },
      scaleFactor: 1,
    };
    mockInnerSize.mockResolvedValue({ width: 560, height: 720 });
    mockOuterPosition.mockResolvedValue({ x: 100, y: 100 });
    mockScaleFactor.mockResolvedValue(1);
    mockCurrentMonitor.mockResolvedValue(mon);
    mockAvailableMonitors.mockResolvedValue([mon]);

    const { api } = await import("../lib/ipc");
    await api.setCompactMode(true, 44, 248);
    expect(mockInvoke).toHaveBeenCalledWith("set_main_window_resizable", {
      resizable: false,
      minWidth: 220,
      minHeight: 38,
    });

    mockInvoke.mockClear();
    mockInnerSize.mockResolvedValue({ width: 248, height: 44 });
    await api.setCompactMode(false);
    expect(mockInvoke).toHaveBeenLastCalledWith("set_main_window_resizable", {
      resizable: true,
      minWidth: 380,
      minHeight: 360,
    });
  });

  it("clamps Settings -> Expand inside the monitor when docked on the right/bottom edge and restores position on collapse", async () => {
    const callOrder: string[] = [];
    mockSetPosition.mockImplementation(async () => {
      callOrder.push("setPosition");
    });
    mockSetSize.mockImplementation(async () => {
      callOrder.push("setSize");
    });

    const mon = {
      position: { x: 0, y: 0 },
      size: { width: 1920, height: 1080 },
      scaleFactor: 1,
    };
    // HUD docked near bottom-right corner at 420x620 (right edge = 1900, bottom = 1070)
    mockInnerSize.mockResolvedValue({ width: 420, height: 620 });
    mockOuterPosition.mockResolvedValue({ x: 1480, y: 450 });
    mockScaleFactor.mockResolvedValue(1);
    mockCurrentMonitor.mockResolvedValue(mon);
    mockAvailableMonitors.mockResolvedValue([mon]);

    const { api } = await import("../lib/ipc");
    await api.setSettingsWindowExpanded(true);

    // Must move left & up BEFORE growing to 740x640 so the right/bottom edges never spill off-screen
    expect(callOrder).toEqual(["setPosition", "setSize"]);
    expect(mockSetPosition).toHaveBeenCalledWith(
      expect.objectContaining({ x: 1160, y: 440 })
    );
    expect(mockSetSize).toHaveBeenCalledWith(
      expect.objectContaining({ width: 740, height: 640 })
    );

    // Collapsing Settings without dragging restores pre-Settings size and right-edge position
    callOrder.length = 0;
    mockSetPosition.mockClear();
    mockSetSize.mockClear();
    mockInnerSize.mockResolvedValue({ width: 740, height: 640 });
    mockOuterPosition.mockResolvedValue({ x: 1160, y: 440 });

    await api.setSettingsWindowExpanded(false);
    expect(callOrder).toEqual(["setSize", "setPosition"]);
    expect(mockSetSize).toHaveBeenCalledWith(
      expect.objectContaining({ width: 420, height: 620 })
    );
    expect(mockSetPosition).toHaveBeenCalledWith(
      expect.objectContaining({ x: 1480, y: 450 })
    );
  });

  it("caps resized window dimensions to small monitors without unnecessary moves on the left half", async () => {
    const { computeResizedWindowGeometry } = await import(
      "../lib/hudWindowPosition"
    );
    const smallMon = { x: 0, y: 0, width: 1280, height: 600, scaleFactor: 2 };
    const geom = computeResizedWindowGeometry({
      currentPos: { x: 40, y: 40 },
      currentSize: { width: 840, height: 500 },
      desiredLogicalSize: { width: 740, height: 640 },
      scale: 2,
      monitors: [smallMon],
      currentMonitor: smallMon,
    });
    // Monitor is 640x300 logical -> must cap size to fit monitor and clamp to (0, 0)
    expect(geom.logicalSize).toEqual({ width: 640, height: 300 });
    expect(geom.targetPos).toEqual({ x: 0, y: 0 });
  });
});
