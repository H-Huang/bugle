import { useCallback, useEffect, useRef, useState } from "react";

const shortTimeFormatter = new Intl.DateTimeFormat(undefined, {
  hour: "numeric",
  minute: "2-digit",
});

export function formatShortTime(iso?: string | null): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return shortTimeFormatter.format(d);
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
