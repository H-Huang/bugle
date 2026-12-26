export function detectIsMac(platformHint?: string | null): boolean {
  if (platformHint) {
    return platformHint.toLowerCase() === "macos";
  }
  if (typeof navigator !== "undefined") {
    const plat = `${navigator.platform || ""} ${navigator.userAgent || ""}`;
    if (/mac|darwin/i.test(plat)) return true;
    if (/win|linux|x11/i.test(plat)) return false;
  }
  return true;
}

export function pasteShortcutLabel(isMac: boolean): string {
  return isMac ? "⌘V" : "Ctrl+V";
}

export function formatHotkeyTokens(
  spec?: string | null,
  fallback = "",
  isMac = true
): string[] {
  const raw = (spec || fallback).trim();
  if (!raw) return [];
  return raw.split("+").map((part) => {
    const lower = part.trim().toLowerCase();
    if (isMac) {
      switch (lower) {
        case "commandorcontrol":
        case "cmdorctrl":
        case "command":
        case "cmd":
        case "super":
          return "⌘";
        case "control":
        case "ctrl":
          return "⌃";
        case "alt":
        case "option":
          return "⌥";
        case "shift":
          return "⇧";
        case "space":
          return "Space";
        case "enter":
        case "return":
          return "↩";
        case "escape":
        case "esc":
          return "Esc";
        case "backspace":
          return "⌫";
        case "slash":
          return "/";
        case "comma":
          return ",";
        default:
          return part.trim().length === 1
            ? part.trim().toUpperCase()
            : part.trim();
      }
    }
    switch (lower) {
      case "commandorcontrol":
      case "cmdorctrl":
      case "control":
      case "ctrl":
        return "Ctrl";
      case "command":
      case "cmd":
      case "super":
        return "Super";
      case "alt":
      case "option":
        return "Alt";
      case "shift":
        return "Shift";
      case "space":
        return "Space";
      case "enter":
      case "return":
        return "Enter";
      case "escape":
      case "esc":
        return "Esc";
      case "backspace":
        return "Backspace";
      case "slash":
        return "/";
      case "comma":
        return ",";
      default:
        return part.trim().length === 1
          ? part.trim().toUpperCase()
          : part.trim();
    }
  });
}

export function formatHotkey(
  spec?: string | null,
  fallback = "",
  isMac = true
): string {
  const parts = formatHotkeyTokens(spec, fallback, isMac);
  return isMac ? parts.join("") : parts.join("+");
}

/** Splits an already-formatted hotkey string (e.g. "⌥⇧M", "⌘⌥⇧G", "⌥Space", "Ctrl+Shift+M") into crisp visual tokens. */
export function splitFormattedHotkey(label: string): string[] {
  if (!label) return [];
  if (label.includes("+")) {
    return label.split("+").filter(Boolean);
  }
  const tokens: string[] = [];
  let rest = label;
  while (rest.length > 0) {
    const first = rest[0];
    if ("⌘⌥⇧⌃↩⌫⏎".includes(first)) {
      tokens.push(first);
      rest = rest.slice(1);
    } else {
      tokens.push(rest);
      break;
    }
  }
  return tokens;
}
