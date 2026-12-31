import { useCallback, useEffect, useRef, useState } from "react";

const shortTimeFormatter = new Intl.DateTimeFormat(undefined, {
  hour: "numeric",
  minute: "2-digit",
});

const compactDateTimeSameYearFormatter = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
});

const compactDateTimeWithYearFormatter = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  year: "numeric",
  hour: "numeric",
  minute: "2-digit",
});

const fullDateTimeFormatter = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  year: "numeric",
  hour: "numeric",
  minute: "2-digit",
  second: "2-digit",
});

function parseTimestamp(input?: string | number | null): Date | null {
  if (input === null || input === undefined || input === "") return null;
  if (typeof input === "number") {
    if (!Number.isFinite(input) || input <= 0) return null;
    const d = new Date(input);
    return Number.isNaN(d.getTime()) ? null : d;
  }
  const d = new Date(input);
  return Number.isNaN(d.getTime()) ? null : d;
}

export function formatShortTime(iso?: string | null): string {
  const d = parseTimestamp(iso);
  if (!d) return "";
  return shortTimeFormatter.format(d);
}

/**
 * Compact date + time for data-explorer rows (e.g. "Dec 31, 10:15 AM" in the current year,
 * or "Dec 31, 2025, 10:15 AM" for other years). Accepts ISO strings or epoch-ms numbers.
 */
export function formatDateTime(input?: string | number | null): string {
  const d = parseTimestamp(input);
  if (!d) return "";
  try {
    const sameYear = d.getFullYear() === new Date().getFullYear();
    return (sameYear
      ? compactDateTimeSameYearFormatter
      : compactDateTimeWithYearFormatter
    ).format(d);
  } catch {
    return String(input ?? "");
  }
}

/**
 * Full date + time (including year and seconds) for detail headers and hover tooltips.
 */
export function formatFullDateTime(input?: string | number | null): string {
  const d = parseTimestamp(input);
  if (!d) return "";
  try {
    return fullDateTimeFormatter.format(d);
  } catch {
    return String(input ?? "");
  }
}

/**
 * Boolean flag that auto-resets after `durationMs` and cleans up its timeout on unmount.
 */
export function useTransientFlag(
  defaultDurationMs = 1500
): [boolean, (durationMs?: number) => void, () => void] {
  const [active, setActive] = useState(false);
  const timerRef = useRef<number | null>(null);

  const clear = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    setActive(false);
  }, []);

  const trigger = useCallback(
    (durationMs = defaultDurationMs) => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
      setActive(true);
      timerRef.current = window.setTimeout(() => {
        timerRef.current = null;
        setActive(false);
      }, durationMs);
    },
    [defaultDurationMs]
  );

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  return [active, trigger, clear];
}
