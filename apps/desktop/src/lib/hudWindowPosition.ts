export interface PhysicalMonitorBounds {
  x: number;
  y: number;
  width: number;
  height: number;
  /** Display DPI scale factor (e.g. 2 on Retina, 1 on 1080p external). */
  scaleFactor?: number;
}

export interface SavedWindowPosition {
  x: number;
  y: number;
  /** Physical width of the window when the user dragged it (used to keep right-anchored pills pinned). */
  width?: number;
  /** True when the user dragged the window onto the right half of its monitor. */
  anchorRight?: boolean;
}

export type HudWindowPositionSlot = "compact" | "expanded";

export const COMPACT_WINDOW_MIN_SIZE = { width: 220, height: 38 } as const;
export const EXPANDED_WINDOW_MIN_SIZE = { width: 380, height: 360 } as const;

const STORAGE_KEYS: Record<HudWindowPositionSlot, string> = {
  compact: "computerHud.windowPosition.compact.v1",
  expanded: "computerHud.windowPosition.expanded.v1",
};

export function loadSavedWindowPosition(
  slot: HudWindowPositionSlot,
  storage?: Pick<Storage, "getItem"> | null
): SavedWindowPosition | null {
  const store =
    storage !== undefined
      ? storage
      : typeof window !== "undefined"
        ? window.localStorage
        : null;
  if (!store) return null;
  try {
    const raw = store.getItem(STORAGE_KEYS[slot]);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<SavedWindowPosition>;
    if (
      typeof parsed.x !== "number" ||
      !Number.isFinite(parsed.x) ||
      typeof parsed.y !== "number" ||
      !Number.isFinite(parsed.y)
    ) {
      return null;
    }
    const result: SavedWindowPosition = {
      x: Math.round(parsed.x),
      y: Math.round(parsed.y),
    };
    if (
      typeof parsed.width === "number" &&
      Number.isFinite(parsed.width) &&
      parsed.width > 0
    ) {
      result.width = Math.round(parsed.width);
    }
    if (typeof parsed.anchorRight === "boolean") {
      result.anchorRight = parsed.anchorRight;
    }
    return result;
  } catch {
    return null;
  }
}

export function saveWindowPosition(
  slot: HudWindowPositionSlot,
  pos: SavedWindowPosition,
  storage?: Pick<Storage, "setItem"> | null
): void {
  const store =
    storage !== undefined
      ? storage
      : typeof window !== "undefined"
        ? window.localStorage
        : null;
  if (!store) return;
  try {
    store.setItem(STORAGE_KEYS[slot], JSON.stringify(pos));
  } catch {
    // Ignore quota / sandboxed storage errors
  }
}

/**
 * Picks the monitor containing `(pointX, pointY)` (or nearest to it), falling back to `fallback`.
 */
export function pickMonitorForPoint(
  pointX: number,
  pointY: number,
  monitors: readonly PhysicalMonitorBounds[],
  fallback: PhysicalMonitorBounds | null
): PhysicalMonitorBounds | null {
  for (const mon of monitors) {
    if (
      mon.width > 0 &&
      mon.height > 0 &&
      pointX >= mon.x &&
      pointX < mon.x + mon.width &&
      pointY >= mon.y &&
      pointY < mon.y + mon.height
    ) {
      return mon;
    }
  }
  return fallback ?? monitors.find((m) => m.width > 0 && m.height > 0) ?? null;
}

export function clampWindowToMonitor(
  x: number,
  y: number,
  targetWidth: number,
  targetHeight: number,
  monitor: PhysicalMonitorBounds | null
): { x: number; y: number } {
  if (!monitor || monitor.width <= 0 || monitor.height <= 0) {
    return { x: Math.round(x), y: Math.round(y) };
  }
  const maxX = Math.max(monitor.x, monitor.x + monitor.width - targetWidth);
  const maxY = Math.max(monitor.y, monitor.y + monitor.height - targetHeight);
  return {
    x: Math.max(monitor.x, Math.min(maxX, Math.round(x))),
    y: Math.max(monitor.y, Math.min(maxY, Math.round(y))),
  };
}

export function buildSavedWindowPosition(
  pos: { x: number; y: number },
  windowWidth: number,
  monitors: readonly PhysicalMonitorBounds[],
  fallbackMonitor: PhysicalMonitorBounds | null
): SavedWindowPosition {
  const centerX = pos.x + windowWidth / 2;
  const mon = pickMonitorForPoint(centerX, pos.y + 20, monitors, fallbackMonitor);
  const anchorRight =
    mon !== null && mon.width > 0 && centerX > mon.x + mon.width / 2;
  return {
    x: Math.round(pos.x),
    y: Math.round(pos.y),
    width: Math.max(1, Math.round(windowWidth)),
    anchorRight,
  };
}

export interface ResolveTargetMonitorInput {
  compact: boolean;
  currentPos: { x: number; y: number } | null;
  currentSize: { width: number; height: number };
  savedCompact: SavedWindowPosition | null;
  savedExpanded: SavedWindowPosition | null;
  monitors: readonly PhysicalMonitorBounds[];
  currentMonitor: PhysicalMonitorBounds | null;
}

/**
 * Resolves which monitor the window will occupy after `setCompactMode`, so
 * callers can compute physical dimensions using the destination monitor's DPI
 * scale factor instead of the source monitor's scale factor.
 */
export function resolveTargetMonitor({
  compact,
  currentPos,
  currentSize,
  savedCompact,
  savedExpanded,
  monitors,
  currentMonitor,
}: ResolveTargetMonitorInput): PhysicalMonitorBounds | null {
  if (compact && savedCompact) {
    return pickMonitorForPoint(
      savedCompact.x + (savedCompact.width ?? currentSize.width) / 2,
      savedCompact.y + 20,
      monitors,
      currentMonitor
    );
  }
  if (!compact && savedExpanded) {
    return pickMonitorForPoint(
      savedExpanded.x + (savedExpanded.width ?? currentSize.width) / 2,
      savedExpanded.y + 20,
      monitors,
      currentMonitor
    );
  }
  if (!currentPos) return currentMonitor;
  return pickMonitorForPoint(
    currentPos.x + currentSize.width / 2,
    currentPos.y + 20,
    monitors,
    currentMonitor
  );
}

/**
 * Guards position persistence so transitional mid-resize frames never save an
 * expanded window's width/height into the `"compact"` slot (or vice versa).
 */
export function isWindowSizeValidForSlot(
  slot: HudWindowPositionSlot,
  logicalHeight: number
): boolean {
  if (!Number.isFinite(logicalHeight) || logicalHeight <= 0) return false;
  return slot === "compact" ? logicalHeight <= 220 : logicalHeight > 180;
}

export interface ComputeTargetPositionInput {
  compact: boolean;
  currentPos: { x: number; y: number } | null;
  currentSize: { width: number; height: number };
  targetSize: { width: number; height: number };
  savedCompact: SavedWindowPosition | null;
  savedExpanded: SavedWindowPosition | null;
  monitors: readonly PhysicalMonitorBounds[];
  currentMonitor: PhysicalMonitorBounds | null;
}

/**
 * Computes the target physical `(x, y)` for `setCompactMode`, preserving explicit
 * user-dragged positions for compact pill mode and expanded HUD mode independently.
 */
export function computeTargetWindowPosition({
  compact,
  currentPos,
  currentSize,
  targetSize,
  savedCompact,
  savedExpanded,
  monitors,
  currentMonitor,
}: ComputeTargetPositionInput): { x: number; y: number } | null {
  if (compact && savedCompact) {
    const rawX =
      savedCompact.anchorRight && savedCompact.width
        ? savedCompact.x + (savedCompact.width - targetSize.width)
        : savedCompact.x;
    const mon = pickMonitorForPoint(
      savedCompact.x + (savedCompact.width ?? targetSize.width) / 2,
      savedCompact.y + 20,
      monitors,
      currentMonitor
    );
    return clampWindowToMonitor(
      rawX,
      savedCompact.y,
      targetSize.width,
      targetSize.height,
      mon
    );
  }

  if (!compact && savedExpanded) {
    const mon = pickMonitorForPoint(
      savedExpanded.x + (savedExpanded.width ?? targetSize.width) / 2,
      savedExpanded.y + 20,
      monitors,
      currentMonitor
    );
    return clampWindowToMonitor(
      savedExpanded.x,
      savedExpanded.y,
      targetSize.width,
      targetSize.height,
      mon
    );
  }

  if (!currentPos) return null;

  const mon = pickMonitorForPoint(
    currentPos.x + currentSize.width / 2,
    currentPos.y + 20,
    monitors,
    currentMonitor
  );
  const anchorRight =
    mon !== null &&
    mon.width > 0 &&
    currentPos.x + currentSize.width / 2 > mon.x + mon.width / 2;

  const rawX =
    anchorRight && targetSize.width !== currentSize.width
      ? currentPos.x + (currentSize.width - targetSize.width)
      : currentPos.x;

  const clamped = clampWindowToMonitor(
    rawX,
    currentPos.y,
    targetSize.width,
    targetSize.height,
    mon
  );
  if (clamped.x === currentPos.x && clamped.y === currentPos.y) {
    return null;
  }
  return clamped;
}

export interface ComputeResizedWindowGeometryInput {
  currentPos: { x: number; y: number } | null;
  currentSize: { width: number; height: number };
  desiredLogicalSize: { width: number; height: number };
  scale: number;
  monitors: readonly PhysicalMonitorBounds[];
  currentMonitor: PhysicalMonitorBounds | null;
  minLogicalSize?: { width: number; height: number };
}

/**
 * Computes monitor-safe logical size and physical `(x, y)` position when growing
 * or shrinking the expanded window in-place (e.g., Settings → Expand / Compact),
 * preserving right-edge anchoring and keeping the window inside the monitor work area.
 */
export function computeResizedWindowGeometry({
  currentPos,
  currentSize,
  desiredLogicalSize,
  scale,
  monitors,
  currentMonitor,
  minLogicalSize = EXPANDED_WINDOW_MIN_SIZE,
}: ComputeResizedWindowGeometryInput): {
  logicalSize: { width: number; height: number };
  targetPos: { x: number; y: number } | null;
} {
  const safeScale = Number.isFinite(scale) && scale > 0 ? scale : 1;
  const mon = currentPos
    ? pickMonitorForPoint(
        currentPos.x + currentSize.width / 2,
        currentPos.y + 20,
        monitors,
        currentMonitor
      )
    : currentMonitor;

  let width = Math.max(minLogicalSize.width, Math.round(desiredLogicalSize.width));
  let height = Math.max(
    minLogicalSize.height,
    Math.round(desiredLogicalSize.height)
  );
  if (mon && mon.width > 0 && mon.height > 0) {
    const monLogicalW = Math.floor(mon.width / safeScale);
    const monLogicalH = Math.floor(mon.height / safeScale);
    if (monLogicalW > 0) {
      width = Math.min(width, monLogicalW);
    }
    if (monLogicalH > 0) {
      height = Math.min(height, monLogicalH);
    }
  }

  if (!currentPos) {
    return { logicalSize: { width, height }, targetPos: null };
  }

  const targetPhysWidth = Math.round(width * safeScale);
  const targetPhysHeight = Math.round(height * safeScale);
  const anchorRight =
    mon !== null &&
    mon.width > 0 &&
    currentPos.x + currentSize.width / 2 > mon.x + mon.width / 2;

  const rawX =
    anchorRight && targetPhysWidth !== currentSize.width
      ? currentPos.x + (currentSize.width - targetPhysWidth)
      : currentPos.x;

  const clamped = clampWindowToMonitor(
    rawX,
    currentPos.y,
    targetPhysWidth,
    targetPhysHeight,
    mon
  );
  const targetPos =
    clamped.x === currentPos.x && clamped.y === currentPos.y ? null : clamped;

  return {
    logicalSize: { width, height },
    targetPos,
  };
}
