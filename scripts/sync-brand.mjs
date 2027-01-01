#!/usr/bin/env node
/**
 * Syncs static non-JS configuration files from the root `brand.json` single source of truth:
 *   - apps/desktop/src-tauri/tauri.conf.json
 *   - apps/desktop/src-tauri/Info.plist
 *   - apps/desktop/index.html
 *
 * Usage:
 *   node scripts/sync-brand.mjs           # update static files in place
 *   node scripts/sync-brand.mjs --check   # verify all static files match brand.json (CI / pre-commit)
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, "..");

const checkOnly = process.argv.includes("--check");
const brandPath = path.join(ROOT, "brand.json");
const brand = JSON.parse(fs.readFileSync(brandPath, "utf8"));

for (const key of ["name", "slug", "identifier", "anchorWindowTitle"]) {
  if (typeof brand[key] !== "string" || !brand[key].trim()) {
    console.error(`brand.json is missing required non-empty string field "${key}"`);
    process.exit(1);
  }
}

function escapeXml(str) {
  return str
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}

function buildTauriConf(currentRaw) {
  const parsed = JSON.parse(currentRaw);
  parsed.productName = brand.productName || brand.name;
  parsed.identifier = brand.identifier;
  if (parsed.bundle?.macOS) {
    parsed.bundle.macOS.bundleName = brand.name;
  }
  if (Array.isArray(parsed.app?.windows)) {
    for (const win of parsed.app.windows) {
      if (win.label === "main") {
        win.title = brand.name;
      } else if (win.label === "anchor-pill") {
        win.title = brand.anchorWindowTitle;
      }
    }
  }
  const trailingNewline = currentRaw.endsWith("\n") ? "\n" : "";
  return `${JSON.stringify(parsed, null, 2)}${trailingNewline}`;
}

function buildInfoPlist() {
  const app = escapeXml(brand.name);
  return `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDisplayName</key>
  <string>${app}</string>
  <key>NSMicrophoneUsageDescription</key>
  <string>${app} uses your microphone for Push-to-Talk and Hands-Free voice prompts.</string>
  <key>NSSpeechRecognitionUsageDescription</key>
  <string>${app} uses macOS Speech Recognition to transcribe your spoken prompts on-device.</string>
  <key>NSScreenCaptureUsageDescription</key>
  <string>${app} captures your active screen to provide real-time visual context to your AI assistants and agents.</string>
  <key>NSAppleEventsUsageDescription</key>
  <string>${app} uses Apple Events to read the active browser URL and deliver prompts to your selected terminal agent.</string>
  <key>NSAudioCaptureUsageDescription</key>
  <string>${app} captures audio to transcribe voice and meeting context.</string>
  <key>LSEnvironment</key>
  <dict>
    <key>MallocSpaceEfficient</key>
    <string>1</string>
  </dict>
</dict>
</plist>
`;
}

function buildIndexHtml(currentRaw) {
  const titleTag = `<title>${escapeXml(brand.name)}</title>`;
  if (!/<title>[\s\S]*?<\/title>/.test(currentRaw)) {
    throw new Error("apps/desktop/index.html is missing a <title>...</title> tag");
  }
  return currentRaw.replace(/<title>[\s\S]*?<\/title>/, titleTag);
}

const targets = [
  {
    rel: "apps/desktop/src-tauri/tauri.conf.json",
    transform: buildTauriConf,
  },
  {
    rel: "apps/desktop/src-tauri/Info.plist",
    transform: () => buildInfoPlist(),
  },
  {
    rel: "apps/desktop/index.html",
    transform: buildIndexHtml,
  },
];

const drifted = [];
const updated = [];

for (const target of targets) {
  const abs = path.join(ROOT, target.rel);
  const before = fs.readFileSync(abs, "utf8");
  const after = target.transform(before);
  // Preserve whether Info.plist had a trailing newline only if identical except EOF
  const normalizedAfter =
    !before.endsWith("\n") && after.endsWith("\n") && target.rel.endsWith("Info.plist")
      ? after.slice(0, -1)
      : after;

  if (before !== normalizedAfter) {
    if (checkOnly) {
      drifted.push(target.rel);
    } else {
      fs.writeFileSync(abs, normalizedAfter, "utf8");
      updated.push(target.rel);
    }
  }
}

if (checkOnly) {
  if (drifted.length > 0) {
    console.error(
      `Brand sync check failed! The following files are out of sync with brand.json:\n` +
        drifted.map((f) => `  - ${f}`).join("\n") +
        `\nRun \`pnpm brand:sync\` to update them.`
    );
    process.exit(1);
  }
  console.log(`Brand sync check passed (${brand.name} / ${brand.slug} / ${brand.identifier}).`);
} else if (updated.length > 0) {
  console.log(
    `Synced brand "${brand.name}" (${brand.slug}) into:\n` +
      updated.map((f) => `  - ${f}`).join("\n") +
      `\nNote: If the app name, logo, or GitHub org/repo changed, also run \`pnpm brand:social\` and re-upload docs/social-preview.png in GitHub Settings → General → Social preview.`
  );
} else {
  console.log(`All static brand files already up to date (${brand.name} / ${brand.slug}).`);
}
