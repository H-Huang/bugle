import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  FolderOpen,
  Plus,
  RotateCcw,
  X,
} from "lucide-react";
import { formatHotkey } from "../lib/platform";

export type SwitchTone = "sky" | "emerald" | "amber" | "rose" | "purple";

const SWITCH_TONE_CLASSES: Record<SwitchTone, string> = {
  sky: "bg-sky-500 border-sky-400/70",
  emerald: "bg-emerald-500 border-emerald-400/70",
  amber: "bg-amber-500 border-amber-400/70",
  rose: "bg-rose-500 border-rose-400/70",
  purple: "bg-purple-500 border-purple-400/70",
};

export function ToggleSwitch({
  checked,
  onChange,
  disabled,
  tone = "sky",
  ariaLabel,
  id,
}: {
  checked: boolean;
  onChange: (next: boolean) => void;
  disabled?: boolean;
  tone?: SwitchTone;
  ariaLabel?: string;
  id?: string;
}) {
  return (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={ariaLabel}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`relative inline-flex h-[18px] w-[32px] shrink-0 cursor-pointer items-center rounded-full border transition-colors duration-150 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/60 disabled:cursor-not-allowed disabled:opacity-45 ${
        checked
          ? SWITCH_TONE_CLASSES[tone]
          : "border-white/15 bg-white/[0.08] hover:bg-white/[0.12]"
      }`}
    >
      <span
        className={`pointer-events-none inline-block h-[13px] w-[13px] rounded-full bg-white shadow-sm transition-transform duration-150 ${
          checked ? "translate-x-[15px]" : "translate-x-[2px]"
        }`}
      />
    </button>
  );
}

export function SettingCard({
  title,
  description,
  icon,
  right,
  children,
  className = "",
}: {
  title?: string;
  description?: string;
  icon?: ReactNode;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section
      className={`rounded-xl border border-white/[0.08] bg-white/[0.025] ${className}`}
    >
      {(title || right) && (
        <div className="flex items-start justify-between gap-2 border-b border-white/[0.06] px-3 py-2.5">
          <div className="min-w-0">
            {title && (
              <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-slate-100">
                {icon}
                <span>{title}</span>
              </div>
            )}
            {description && (
              <p className="mt-0.5 text-[10px] leading-relaxed text-slate-400">
                {description}
              </p>
            )}
          </div>
          {right && <div className="shrink-0">{right}</div>}
        </div>
      )}
      <div className="divide-y divide-white/[0.05] px-3">{children}</div>
    </section>
  );
}

export function SettingRow({
  settingId,
  highlighted,
  title,
  description,
  badge,
  vertical = false,
  htmlFor,
  children,
}: {
  settingId?: string;
  highlighted?: boolean;
  title: string;
  description?: ReactNode;
  badge?: ReactNode;
  vertical?: boolean;
  htmlFor?: string;
  children: ReactNode;
}) {
  return (
    <div
      data-setting-id={settingId}
      className={`py-2.5 transition-all duration-300 ${
        highlighted
          ? "-mx-2 rounded-lg bg-sky-500/12 px-2 ring-1 ring-sky-400/55"
          : ""
      } ${
        vertical
          ? "space-y-2"
          : "flex items-center justify-between gap-3"
      }`}
    >
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-1.5">
          {htmlFor ? (
            <label
              htmlFor={htmlFor}
              className="cursor-pointer text-[11px] font-medium text-slate-100"
            >
              {title}
            </label>
          ) : (
            <span className="text-[11px] font-medium text-slate-100">
              {title}
            </span>
          )}
          {badge}
        </div>
        {description && (
          <div className="mt-0.5 text-[10px] leading-relaxed text-slate-400">
            {description}
          </div>
        )}
      </div>
      <div className={vertical ? "w-full" : "shrink-0"}>{children}</div>
    </div>
  );
}

export function SegmentedControl<T extends string>({
  value,
  options,
  onChange,
  ariaLabel,
  size = "sm",
}: {
  value: T;
  options: Array<{ value: T; label: string; title?: string }>;
  onChange: (next: T) => void;
  ariaLabel?: string;
  size?: "xs" | "sm";
}) {
  return (
    <div
      role="radiogroup"
      aria-label={ariaLabel}
      className="inline-flex rounded-lg border border-white/10 bg-slate-950/75 p-0.5"
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="radio"
            aria-checked={active}
            title={opt.title}
            onClick={() => onChange(opt.value)}
            className={`rounded-md font-medium transition ${
              size === "xs" ? "px-2 py-0.5 text-[10px]" : "px-2.5 py-1 text-[10.5px]"
            } ${
              active
                ? "bg-sky-500/25 text-sky-100 shadow-sm ring-1 ring-sky-400/40"
                : "text-slate-400 hover:bg-white/[0.04] hover:text-slate-200"
            }`}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}

export function ChipInput({
  id,
  values,
  onChange,
  placeholder = "Add item…",
  ariaLabel,
  suggestions = [],
  suggestionsLabel = "Quick add",
  tone = "slate",
  emptyHint,
}: {
  id?: string;
  values: string[];
  onChange: (next: string[]) => void;
  placeholder?: string;
  ariaLabel?: string;
  suggestions?: string[];
  suggestionsLabel?: string;
  tone?: "slate" | "emerald" | "rose";
  emptyHint?: string;
}) {
  const [inputValue, setInputValue] = useState("");
  const inputRef = useRef<HTMLInputElement | null>(null);

  const normalizeKey = (s: string) => s.trim().toLowerCase();

  const addItems = (raw: string) => {
    const pieces = raw
      .split(/[,\n]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (pieces.length === 0) return;
    const existing = new Set(values.map(normalizeKey));
    const additions: string[] = [];
    for (const piece of pieces) {
      const key = normalizeKey(piece);
      if (!existing.has(key)) {
        existing.add(key);
        additions.push(piece);
      }
    }
    if (additions.length > 0) {
      onChange([...values, ...additions]);
    }
  };

  const removeAt = (index: number) => {
    onChange(values.filter((_, i) => i !== index));
  };

  const commitInput = () => {
    if (!inputValue.trim()) return;
    addItems(inputValue);
    setInputValue("");
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" || e.key === ",") {
      e.preventDefault();
      commitInput();
    } else if (e.key === "Backspace" && inputValue === "" && values.length > 0) {
      e.preventDefault();
      removeAt(values.length - 1);
    }
  };

  const chipStyle =
    tone === "emerald"
      ? "border-emerald-400/30 bg-emerald-500/12 text-emerald-100"
      : tone === "rose"
        ? "border-rose-400/30 bg-rose-500/12 text-rose-100"
        : "border-white/12 bg-white/[0.06] text-slate-100";

  const existingKeys = new Set(values.map(normalizeKey));
  const availableSuggestions = Array.from(new Set(suggestions)).filter(
    (s) => s.trim().length > 0 && !existingKeys.has(normalizeKey(s))
  );

  return (
    <div className="space-y-1.5">
      <div
        onClick={() => inputRef.current?.focus()}
        className="flex min-h-[34px] cursor-text flex-wrap items-center gap-1.5 rounded-lg border border-white/12 bg-slate-950/80 px-2 py-1.5 transition focus-within:border-sky-400/60"
      >
        {values.map((item, idx) => (
          <span
            key={`${item}-${idx}`}
            className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[10.5px] font-medium ${chipStyle}`}
          >
            <span>{item}</span>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                removeAt(idx);
              }}
              aria-label={`Remove ${item}`}
              className="rounded p-0.5 text-slate-400 transition hover:bg-white/10 hover:text-white"
            >
              <X className="h-2.5 w-2.5" />
            </button>
          </span>
        ))}
        <input
          ref={inputRef}
          id={id}
          type="text"
          aria-label={ariaLabel}
          value={inputValue}
          onChange={(e) => {
            const val = e.target.value;
            if (val.includes(",")) {
              addItems(val);
              setInputValue("");
            } else {
              setInputValue(val);
            }
          }}
          onKeyDown={handleKeyDown}
          onBlur={commitInput}
          onPaste={(e) => {
            const pasted = e.clipboardData.getData("text");
            if (pasted.includes(",") || pasted.includes("\n")) {
              e.preventDefault();
              addItems(pasted);
              setInputValue("");
            }
          }}
          placeholder={values.length === 0 ? placeholder : "Add…"}
          className="min-w-[84px] flex-1 select-text bg-transparent text-[11px] text-slate-100 placeholder-slate-500 focus:outline-none"
        />
        {inputValue.trim().length > 0 && (
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={commitInput}
            className="inline-flex items-center gap-0.5 rounded-md border border-sky-400/35 bg-sky-500/18 px-1.5 py-0.5 text-[10px] font-medium text-sky-200 hover:bg-sky-500/28"
          >
            <Plus className="h-2.5 w-2.5" />
            Add
          </button>
        )}
      </div>

      {values.length === 0 && emptyHint && (
        <p className="text-[9.5px] text-slate-500">{emptyHint}</p>
      )}

      {availableSuggestions.length > 0 && (
        <div className="flex flex-wrap items-center gap-1 pt-0.5">
          <span className="text-[9.5px] text-slate-500">{suggestionsLabel}:</span>
          {availableSuggestions.slice(0, 8).map((suggestion) => (
            <button
              key={suggestion}
              type="button"
              onClick={() => addItems(suggestion)}
              className="inline-flex items-center gap-0.5 rounded-md border border-dashed border-white/12 bg-white/[0.02] px-1.5 py-0.5 text-[9.5px] text-slate-400 transition hover:border-sky-400/40 hover:bg-sky-500/10 hover:text-sky-200"
            >
              <Plus className="h-2.5 w-2.5" />
              {suggestion}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

interface ParsedVocabEntry {
  raw: string;
  term: string;
  aliases: string[];
}

function parseVocabEntry(raw: string): ParsedVocabEntry {
  const eqIdx = raw.indexOf("=");
  if (eqIdx === -1) {
    return { raw, term: raw.trim(), aliases: [] };
  }
  const term = raw.slice(0, eqIdx).trim();
  const aliases = raw
    .slice(eqIdx + 1)
    .split("|")
    .map((s) => s.trim())
    .filter(Boolean);
  return { raw, term, aliases };
}

function formatVocabEntry(term: string, aliasesRaw: string): string {
  const cleanTerm = term.trim();
  const aliases = aliasesRaw
    .split(/[|,]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  return aliases.length > 0 ? `${cleanTerm} = ${aliases.join(" | ")}` : cleanTerm;
}

export function PersonalDictionaryInput({
  values,
  onChange,
}: {
  values: string[];
  onChange: (next: string[]) => void;
}) {
  const [term, setTerm] = useState("");
  const [heardAs, setHeardAs] = useState("");

  const addEntry = () => {
    const cleanTerm = term.trim();
    if (cleanTerm.length < 2) return;

    // Also allow pasting comma-separated `"Term = alias"` items directly into Term
    if (cleanTerm.includes(",") && !heardAs.trim()) {
      const pieces = cleanTerm
        .split(/[,\n]+/)
        .map((s) => s.trim())
        .filter((s) => s.length >= 2);
      const existing = new Set(values.map((v) => v.toLowerCase()));
      const additions = pieces.filter((p) => !existing.has(p.toLowerCase()));
      if (additions.length > 0) {
        onChange([...values, ...additions]);
      }
      setTerm("");
      return;
    }

    const formatted = cleanTerm.includes("=")
      ? cleanTerm
      : formatVocabEntry(cleanTerm, heardAs);
    const exists = values.some(
      (v) => v.toLowerCase() === formatted.toLowerCase()
    );
    if (!exists) {
      onChange([...values, formatted]);
    }
    setTerm("");
    setHeardAs("");
  };

  return (
    <div className="space-y-2">
      {values.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {values.map((raw, idx) => {
            const parsed = parseVocabEntry(raw);
            return (
              <span
                key={`${raw}-${idx}`}
                className="inline-flex items-center gap-1 rounded-md border border-sky-400/25 bg-sky-500/10 px-2 py-0.5 text-[10.5px] text-sky-100"
              >
                <span className="font-medium">{parsed.term}</span>
                {parsed.aliases.length > 0 && (
                  <span className="text-[9.5px] text-sky-300/80">
                    ← {parsed.aliases.join(", ")}
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => onChange(values.filter((_, i) => i !== idx))}
                  aria-label={`Remove dictionary entry ${parsed.term}`}
                  className="rounded p-0.5 text-sky-300/70 transition hover:bg-white/10 hover:text-white"
                >
                  <X className="h-2.5 w-2.5" />
                </button>
              </span>
            );
          })}
        </div>
      )}

      <div className="flex items-center gap-1.5">
        <input
          type="text"
          aria-label="Dictionary term"
          value={term}
          onChange={(e) => setTerm(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              addEntry();
            }
          }}
          placeholder="Term (e.g. Antigravity, kubectl)"
          className="min-w-0 flex-1 select-text rounded-lg border border-white/12 bg-slate-950/80 px-2.5 py-1.5 text-[11px] text-slate-100 placeholder-slate-500 focus:border-sky-400/60 focus:outline-none"
        />
        <input
          type="text"
          aria-label="Heard as aliases (optional)"
          value={heardAs}
          onChange={(e) => setHeardAs(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              addEntry();
            }
          }}
          placeholder="Heard as (optional, e.g. anti gravity)"
          className="min-w-0 flex-1 select-text rounded-lg border border-white/12 bg-slate-950/80 px-2.5 py-1.5 text-[11px] text-slate-100 placeholder-slate-500 focus:border-sky-400/60 focus:outline-none"
        />
        <button
          type="button"
          onClick={addEntry}
          disabled={term.trim().length < 2}
          className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-sky-400/35 bg-sky-500/18 px-2.5 py-1.5 text-[10.5px] font-medium text-sky-100 transition hover:bg-sky-500/28 disabled:opacity-45"
        >
          <Plus className="h-3 w-3" />
          Add
        </button>
      </div>
    </div>
  );
}

function keyEventToTauriShortcut(e: globalThis.KeyboardEvent): string | null {
  const ignoredKeys = new Set([
    "Shift",
    "Control",
    "Alt",
    "Meta",
    "CapsLock",
    "Dead",
    "Unidentified",
  ]);
  if (ignoredKeys.has(e.key)) return null;

  const mods: string[] = [];
  if (e.metaKey || e.ctrlKey) mods.push("CommandOrControl");
  if (e.altKey) mods.push("Alt");
  if (e.shiftKey) mods.push("Shift");

  // Map e.code / e.key reliably (macOS Option+letter mangles e.key into symbols like π/ß)
  let mainKey: string | null = null;
  if (e.code === "Space" || e.key === " ") {
    mainKey = "Space";
  } else if (/^Key[A-Z]$/.test(e.code)) {
    mainKey = e.code.slice(3);
  } else if (/^Digit[0-9]$/.test(e.code)) {
    mainKey = e.code.slice(5);
  } else if (/^F([1-9]|1[0-2])$/.test(e.key)) {
    mainKey = e.key;
  } else if (e.code === "Comma") {
    mainKey = ",";
  } else if (e.code === "Period") {
    mainKey = ".";
  } else if (e.code === "Slash") {
    mainKey = "/";
  } else if (e.code === "Backquote") {
    mainKey = "`";
  } else if (e.code === "Minus") {
    mainKey = "-";
  } else if (e.code === "Equal") {
    mainKey = "=";
  } else if (e.code === "BracketLeft") {
    mainKey = "[";
  } else if (e.code === "BracketRight") {
    mainKey = "]";
  } else if (
    ["Enter", "Tab", "Backspace", "Delete", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(
      e.key
    )
  ) {
    mainKey = e.key;
  } else if (e.key.length === 1 && /[a-zA-Z0-9]/.test(e.key)) {
    mainKey = e.key.toUpperCase();
  }

  if (!mainKey) return null;
  const isFnKey = /^F([1-9]|1[0-2])$/.test(mainKey);
  if (mods.length === 0 && !isFnKey) return null;

  return [...mods, mainKey].join("+");
}

export function ShortcutRecorder({
  label,
  value,
  defaultValue,
  isMac,
  conflictWith,
  onChange,
}: {
  label: string;
  value: string;
  defaultValue: string;
  isMac: boolean;
  conflictWith?: string | null;
  onChange: (next: string) => void;
}) {
  const [recording, setRecording] = useState(false);

  useEffect(() => {
    if (!recording) return;
    const handleKey = (e: globalThis.KeyboardEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (e.key === "Escape") {
        setRecording(false);
        return;
      }
      const combo = keyEventToTauriShortcut(e);
      if (combo) {
        onChange(combo);
        setRecording(false);
      }
    };
    window.addEventListener("keydown", handleKey, true);
    return () => window.removeEventListener("keydown", handleKey, true);
  }, [recording, onChange]);

  const effective = value || defaultValue;
  const formatted = formatHotkey(effective, defaultValue, isMac);
  const isCustom = effective.toLowerCase() !== defaultValue.toLowerCase();

  return (
    <div className="flex items-center gap-1.5">
      {conflictWith && (
        <span
          title={`Conflicts with "${conflictWith}"`}
          className="inline-flex items-center gap-1 rounded border border-amber-400/35 bg-amber-500/15 px-1.5 py-0.5 text-[9.5px] text-amber-200"
        >
          <AlertTriangle className="h-2.5 w-2.5" />
          Conflict
        </span>
      )}
      <button
        type="button"
        aria-label={`Record shortcut for ${label}`}
        onClick={() => setRecording((prev) => !prev)}
        onBlur={() => setRecording(false)}
        className={`inline-flex min-w-[78px] items-center justify-center rounded-md border px-2 py-1 font-mono text-[10.5px] font-medium transition ${
          recording
            ? "animate-pulse border-sky-400 bg-sky-500/25 text-sky-100 ring-1 ring-sky-400/40"
            : conflictWith
              ? "border-amber-400/40 bg-amber-500/10 text-amber-100 hover:bg-amber-500/20"
              : "border-white/15 bg-slate-950/90 text-slate-100 hover:border-sky-400/45 hover:bg-white/[0.06]"
        }`}
      >
        {recording ? "Press keys…" : formatted}
      </button>
      {isCustom && (
        <button
          type="button"
          title={`Reset ${label} to default (${formatHotkey(defaultValue, defaultValue, isMac)})`}
          aria-label={`Reset shortcut for ${label}`}
          onClick={() => onChange(defaultValue)}
          className="rounded p-1 text-slate-500 transition hover:bg-white/10 hover:text-slate-200"
        >
          <RotateCcw className="h-3 w-3" />
        </button>
      )}
    </div>
  );
}

export function CollapsibleSection({
  title,
  badge,
  defaultOpen = false,
  forceOpen = false,
  children,
}: {
  title: string;
  badge?: ReactNode;
  defaultOpen?: boolean;
  forceOpen?: boolean;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const isOpen = open || forceOpen;

  return (
    <div className="rounded-xl border border-white/[0.08] bg-white/[0.02]">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left transition hover:bg-white/[0.025]"
      >
        <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-200">
          {isOpen ? (
            <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
          )}
          <span>{title}</span>
        </div>
        {badge && <div className="shrink-0">{badge}</div>}
      </button>
      {isOpen && (
        <div className="border-t border-white/[0.06] px-3 py-2.5">{children}</div>
      )}
    </div>
  );
}

export function PathPickerRow({
  id,
  value,
  placeholder,
  kind,
  prompt,
  onChange,
  onPick,
  onReveal,
}: {
  id?: string;
  value: string;
  placeholder: string;
  kind: "directory" | "file";
  prompt: string;
  onChange: (next: string) => void;
  onPick: (kind: "directory" | "file", prompt: string) => Promise<string | null>;
  onReveal?: (path: string) => Promise<void>;
}) {
  const [picking, setPicking] = useState(false);

  const handleBrowse = async () => {
    setPicking(true);
    try {
      const chosen = await onPick(kind, prompt);
      if (chosen) onChange(chosen);
    } catch {
      // Native picker cancelled or unavailable in browser preview
    } finally {
      setPicking(false);
    }
  };

  return (
    <div className="flex items-center gap-1.5">
      <input
        id={id}
        type="text"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className="min-w-0 flex-1 select-text rounded-lg border border-white/12 bg-slate-950/80 px-2.5 py-1.5 font-mono text-[10.5px] text-slate-100 placeholder-slate-500 focus:border-sky-400/60 focus:outline-none"
      />
      <button
        type="button"
        disabled={picking}
        onClick={handleBrowse}
        className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-white/12 bg-white/[0.04] px-2 py-1.5 text-[10.5px] font-medium text-slate-200 transition hover:bg-white/10 disabled:opacity-50"
      >
        <FolderOpen className="h-3 w-3" />
        {picking ? "…" : "Browse"}
      </button>
      {value.trim() && onReveal && (
        <button
          type="button"
          title="Reveal in Finder"
          onClick={() => void onReveal(value)}
          className="shrink-0 rounded-lg border border-white/10 bg-white/[0.03] px-2 py-1.5 text-[10.5px] text-slate-300 transition hover:bg-white/10 hover:text-slate-100"
        >
          Reveal
        </button>
      )}
      {value.trim() && (
        <button
          type="button"
          title="Reset to default"
          aria-label="Reset path to default"
          onClick={() => onChange("")}
          className="shrink-0 rounded-lg p-1.5 text-slate-400 transition hover:bg-white/10 hover:text-slate-100"
        >
          <X className="h-3 w-3" />
        </button>
      )}
    </div>
  );
}
