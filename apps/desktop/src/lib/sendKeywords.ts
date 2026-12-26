export const DEFAULT_ASK_SEND_KEYWORD = "submit, send, send it";

/**
 * Parses up to `maxOptions` distinct configured spoken submit/send keywords
 * from a comma/semicolon/pipe/newline-separated setting string.
 */
export function parseSendKeywordOptions(
  spec: string | null | undefined,
  maxOptions = 2
): string[] {
  if (!spec || maxOptions <= 0) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of spec.split(/[,;|\n]/)) {
    const phrase = raw.trim();
    if (!phrase) continue;
    const key = phrase.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(phrase);
    if (out.length >= maxOptions) break;
  }
  return out;
}

/**
 * Formats configured spoken keywords as separate quoted options, e.g.:
 * - `["submit"]` -> `"submit"`
 * - `["submit", "send"]` -> `"submit" or "send"`
 */
export function formatQuotedKeywordOptions(keywords: string[]): string | null {
  if (keywords.length === 0) return null;
  if (keywords.length === 1) return `"${keywords[0]}"`;
  if (keywords.length === 2) return `"${keywords[0]}" or "${keywords[1]}"`;
  const quoted = keywords.map((k) => `"${k}"`);
  return `${quoted.slice(0, -1).join(", ")}, or ${quoted[quoted.length - 1]}`;
}

export function formatSaySendKeywords(keywords: string[]): string | null {
  const quoted = formatQuotedKeywordOptions(keywords);
  return quoted ? `say ${quoted}` : null;
}
