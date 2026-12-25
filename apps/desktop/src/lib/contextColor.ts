export interface ContextPalette {
  dot: string;
  pill: string;
}

const PALETTES: ContextPalette[] = [
  {
    dot: "bg-sky-400",
    pill: "border-sky-400/30 bg-sky-500/12 text-sky-200",
  },
  {
    dot: "bg-emerald-400",
    pill: "border-emerald-400/30 bg-emerald-500/12 text-emerald-200",
  },
  {
    dot: "bg-amber-400",
    pill: "border-amber-400/30 bg-amber-500/12 text-amber-200",
  },
  {
    dot: "bg-violet-400",
    pill: "border-violet-400/30 bg-violet-500/12 text-violet-200",
  },
  {
    dot: "bg-cyan-400",
    pill: "border-cyan-400/30 bg-cyan-500/12 text-cyan-200",
  },
  {
    dot: "bg-rose-400",
    pill: "border-rose-400/30 bg-rose-500/12 text-rose-200",
  },
];

export function getContextPalette(key?: string | null): ContextPalette {
  if (!key) return PALETTES[0];
  let hash = 2166136261;
  for (let i = 0; i < key.length; i++) {
    hash ^= key.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return PALETTES[Math.abs(hash) % PALETTES.length];
}
