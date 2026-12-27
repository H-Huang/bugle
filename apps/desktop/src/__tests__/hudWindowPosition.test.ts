// @vitest-environment node
import { describe, expect, it } from "vitest";
import {
  buildSavedWindowPosition,
  computeTargetWindowPosition,
  loadSavedWindowPosition,
  saveWindowPosition,
  type PhysicalMonitorBounds,
} from "../lib/hudWindowPosition";

const MAIN_MONITOR: PhysicalMonitorBounds = {
  x: 0,
  y: 0,
  width: 2880,
  height: 1800,
};

function createMemoryStorage(): Pick<Storage, "getItem" | "setItem"> {
  const data = new Map<string, string>();
  return {
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => {
      data.set(key, value);
    },
  };
}

describe("hudWindowPosition", () => {
  it("persists and reloads compact and expanded positions independently", () => {
    const store = createMemoryStorage();
    const compactSaved = buildSavedWindowPosition(
      { x: 2240, y: 1620 },
      496,
      [MAIN_MONITOR],
      MAIN_MONITOR
    );
    const expandedSaved = buildSavedWindowPosition(
      { x: 1840, y: 180 },
      976,
      [MAIN_MONITOR],
      MAIN_MONITOR
    );

    saveWindowPosition("compact", compactSaved, store);
    saveWindowPosition("expanded", expandedSaved, store);

    expect(loadSavedWindowPosition("compact", store)).toEqual({
      x: 2240,
      y: 1620,
      width: 496,
      anchorRight: true,
    });
    expect(loadSavedWindowPosition("expanded", store)).toEqual({
      x: 1840,
      y: 180,
      width: 976,
      anchorRight: true,
    });
  });

  it("keeps the dragged compact pill in place across Chrome -> Orca -> Chrome morphs even near bottom edge", () => {
    // User dragged the 248px (496px physical) compact pill to bottom-left of Chrome.
    const savedCompact = buildSavedWindowPosition(
      { x: 180, y: 1680 },
      496,
      [MAIN_MONITOR],
      MAIN_MONITOR
    );
    expect(savedCompact.anchorRight).toBe(false);

    // Switching to Orca expands HUD to 488x620 (976x1240 physical): clamps upward so it fits on screen.
    const expandedPos = computeTargetWindowPosition({
      compact: false,
      currentPos: { x: 180, y: 1680 },
      currentSize: { width: 496, height: 88 },
      targetSize: { width: 976, height: 1240 },
      savedCompact,
      savedExpanded: null,
      monitors: [MAIN_MONITOR],
      currentMonitor: MAIN_MONITOR,
    });
    expect(expandedPos).toEqual({ x: 180, y: 560 });

    // Switching back to Chrome returns the compact pill to the exact user-dragged spot (180, 1680)!
    const returnedCompactPos = computeTargetWindowPosition({
      compact: true,
      currentPos: expandedPos,
      currentSize: { width: 976, height: 1240 },
      targetSize: { width: 496, height: 88 },
      savedCompact,
      savedExpanded: null,
      monitors: [MAIN_MONITOR],
      currentMonitor: MAIN_MONITOR,
    });
    expect(returnedCompactPos).toEqual({ x: 180, y: 1680 });
  });

  it("pins the right edge when a right-side compact pill widens for an ambient strip and returns cleanly", () => {
    // User placed the 496px-wide pill at x=2300 (right edge = 2796).
    const savedCompact = buildSavedWindowPosition(
      { x: 2300, y: 120 },
      496,
      [MAIN_MONITOR],
      MAIN_MONITOR
    );
    expect(savedCompact.anchorRight).toBe(true);

    // Ambient strip widens pill to 680px physical -> grows leftward so right edge stays at 2796.
    const widened = computeTargetWindowPosition({
      compact: true,
      currentPos: { x: 2300, y: 120 },
      currentSize: { width: 496, height: 88 },
      targetSize: { width: 680, height: 168 },
      savedCompact,
      savedExpanded: null,
      monitors: [MAIN_MONITOR],
      currentMonitor: MAIN_MONITOR,
    });
    expect(widened).toEqual({ x: 2116, y: 120 });

    // Strip closes back to 496px -> returns to exact (2300, 120).
    const restored = computeTargetWindowPosition({
      compact: true,
      currentPos: widened,
      currentSize: { width: 680, height: 168 },
      targetSize: { width: 496, height: 88 },
      savedCompact,
      savedExpanded: null,
      monitors: [MAIN_MONITOR],
      currentMonitor: MAIN_MONITOR,
    });
    expect(restored).toEqual({ x: 2300, y: 120 });
  });

  it("clamps a saved position from a disconnected external monitor safely onto the active monitor", () => {
    const savedOnDisconnectedMonitor = {
      x: 4200,
      y: 200,
      width: 496,
      anchorRight: false,
    };
    const clamped = computeTargetWindowPosition({
      compact: true,
      currentPos: { x: 100, y: 100 },
      currentSize: { width: 496, height: 88 },
      targetSize: { width: 496, height: 88 },
      savedCompact: savedOnDisconnectedMonitor,
      savedExpanded: null,
      monitors: [MAIN_MONITOR],
      currentMonitor: MAIN_MONITOR,
    });
    expect(clamped).toEqual({ x: 2880 - 496, y: 200 });
  });
});
