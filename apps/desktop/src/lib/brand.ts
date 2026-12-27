import brandJson from "../../../../brand.json";

export interface BrandConfig {
  readonly name: string;
  readonly productName?: string;
  readonly slug: string;
  readonly identifier: string;
  readonly anchorWindowTitle: string;
  readonly clipsFolderName: string;
  readonly mcpServerName: string;
  readonly mcpBinaryName: string;
  readonly selfWindowKey: string;
  readonly userAgent: string;
  readonly repoUrl: string;
  readonly homepageUrl: string;
  readonly docsSite: string;
  readonly docsBasePath: string;
  readonly legacyNames: readonly string[];
  readonly legacySlugs: readonly string[];
}

/**
 * Single source of truth for product branding in the desktop frontend.
 * Backed directly by the repository root `brand.json`.
 */
export const BRAND: BrandConfig = brandJson;

const KNOWN_SELF_NAMES_LOWER: ReadonlySet<string> = new Set([
  BRAND.name.toLowerCase(),
  BRAND.slug.toLowerCase(),
  `${BRAND.slug.toLowerCase()}-desktop`,
  `${BRAND.slug.toLowerCase()}_desktop`,
  ...BRAND.legacyNames.map((n) => n.toLowerCase()),
  ...BRAND.legacySlugs.flatMap((s) => {
    const lower = s.toLowerCase();
    return [lower, `${lower}-desktop`, `${lower}_desktop`];
  }),
]);

/** Returns true when `appName` refers to this desktop app (current or legacy brand name/slug). */
export function isSelfAppName(appName: string | null | undefined): boolean {
  const trimmed = appName?.trim().toLowerCase();
  if (!trimmed) return false;
  return KNOWN_SELF_NAMES_LOWER.has(trimmed);
}
