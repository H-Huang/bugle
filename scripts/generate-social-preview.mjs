#!/usr/bin/env node
/**
 * Generates `docs/social-preview.png` (1280×640) from `brand.json` and `docs/favicon.svg`.
 *
 * Re-run whenever:
 *   - the repository owner / org or repo name changes in `brand.json` (`repoUrl`)
 *   - the product name changes in `brand.json` (`name`)
 *   - the app logo changes in `docs/favicon.svg`
 *
 * After regenerating, also re-upload `docs/social-preview.png` in GitHub:
 *   Settings → General → Social preview → Edit → Upload an image
 * (GitHub does not auto-sync the repo's Social preview image from git.)
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, "..");

const brand = JSON.parse(fs.readFileSync(path.join(ROOT, "brand.json"), "utf8"));
const logoSvgRaw = fs.readFileSync(path.join(ROOT, "docs/favicon.svg"), "utf8");
const outPath = path.join(ROOT, "docs/social-preview.png");

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function repoSlugFromUrl(repoUrl) {
  const m = String(repoUrl || "").match(/github\.com\/([^/]+\/[^/#?]+?)(?:\.git)?$/i);
  if (!m) {
    throw new Error(`Could not extract owner/repo from brand.json repoUrl: ${repoUrl}`);
  }
  return m[1];
}

function findChromeBinary() {
  const candidates = [
    process.env.CHROME_BIN,
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
    "chromium-browser",
  ].filter(Boolean);

  for (const bin of candidates) {
    if (bin.includes("/") && fs.existsSync(bin)) return bin;
    if (!bin.includes("/")) {
      try {
        execFileSync("which", [bin], { stdio: "ignore" });
        return bin;
      } catch {
        // continue
      }
    }
  }
  throw new Error(
    "Chrome/Chromium binary not found. Set CHROME_BIN=/path/to/chrome and re-run."
  );
}

const repoSlug = repoSlugFromUrl(brand.repoUrl);
const brandName = brand.name || "Bugle";
const inlineLogoSvg = logoSvgRaw.replace(
  "<svg ",
  '<svg class="logo" '
);

const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 1280px;
    height: 640px;
    overflow: hidden;
    background: #050912;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Segoe UI", sans-serif;
    color: #f8fafc;
    -webkit-font-smoothing: antialiased;
  }
  .canvas {
    position: relative;
    width: 1280px;
    height: 640px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 36px;
    background:
      radial-gradient(660px 460px at 50% 42%, rgba(56, 189, 248, 0.16), transparent 68%),
      radial-gradient(540px 400px at 66% 64%, rgba(52, 211, 153, 0.14), transparent 66%),
      linear-gradient(155deg, #0d1830 0%, #070d1b 55%, #04070f 100%);
  }
  .grid {
    position: absolute;
    inset: 0;
    background-image: radial-gradient(rgba(148, 163, 184, 0.13) 1px, transparent 1px);
    background-size: 32px 32px;
    mask-image: radial-gradient(ellipse 75% 75% at 50% 50%, black 25%, transparent 100%);
    pointer-events: none;
  }
  .frame-border {
    position: absolute;
    inset: 22px;
    border-radius: 26px;
    border: 1px solid rgba(56, 189, 248, 0.14);
    pointer-events: none;
  }
  .brand {
    position: relative;
    z-index: 2;
    display: flex;
    align-items: center;
    gap: 32px;
  }
  .logo {
    width: 132px;
    height: 132px;
    filter: drop-shadow(0 20px 46px rgba(56, 189, 248, 0.30));
  }
  .wordmark {
    font-size: 112px;
    font-weight: 780;
    letter-spacing: -0.04em;
    line-height: 1;
    color: #f8fafc;
  }
  .meta-row {
    position: relative;
    z-index: 2;
    display: flex;
    align-items: center;
    gap: 18px;
  }
  .gh-chip {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 10px 20px;
    border-radius: 999px;
    font-size: 20px;
    font-weight: 560;
    letter-spacing: -0.01em;
    color: #cbd5e1;
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.22);
  }
  .gh-icon {
    width: 22px;
    height: 22px;
    fill: #e2e8f0;
  }
  .mit-chip {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 10px 20px;
    border-radius: 999px;
    font-size: 20px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: #6ee7b7;
    background: rgba(52, 211, 153, 0.11);
    border: 1px solid rgba(52, 211, 153, 0.30);
  }
</style>
</head>
<body>
  <div class="canvas">
    <div class="grid"></div>
    <div class="frame-border"></div>
    <div class="brand">
      ${inlineLogoSvg}
      <span class="wordmark">${escapeHtml(brandName)}</span>
    </div>
    <div class="meta-row">
      <div class="gh-chip">
        <svg class="gh-icon" viewBox="0 0 24 24" aria-hidden="true">
          <path d="M12 0.5C5.65 0.5 0.5 5.65 0.5 12c0 5.08 3.29 9.39 7.86 10.91 0.58 0.11 0.79-0.25 0.79-0.56 0-0.27-0.01-1.18-0.02-2.14-3.2 0.69-3.88-1.36-3.88-1.36-0.52-1.33-1.28-1.69-1.28-1.69-1.04-0.71 0.08-0.7 0.08-0.7 1.15 0.08 1.76 1.19 1.76 1.19 1.03 1.76 2.69 1.25 3.35 0.96 0.1-0.74 0.4-1.25 0.73-1.54-2.55-0.29-5.24-1.28-5.24-5.68 0-1.26 0.45-2.28 1.18-3.09-0.12-0.29-0.51-1.46 0.11-3.05 0 0 0.97-0.31 3.16 1.18 0.92-0.25 1.9-0.38 2.88-0.39 0.98 0.01 1.96 0.14 2.88 0.39 2.19-1.49 3.16-1.18 3.16-1.18 0.62 1.59 0.23 2.76 0.11 3.05 0.74 0.81 1.18 1.83 1.18 3.09 0 4.41-2.69 5.39-5.26 5.67 0.41 0.36 0.78 1.06 0.78 2.14 0 1.55-0.01 2.79-0.01 3.17 0 0.31 0.21 0.67 0.79 0.56C20.21 21.39 23.5 17.08 23.5 12 23.5 5.65 18.35 0.5 12 0.5z"/>
        </svg>
        ${escapeHtml(repoSlug)}
      </div>
      <div class="mit-chip">MIT Open Source</div>
    </div>
  </div>
</body>
</html>
`;

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "bugle-social-preview-"));
const tmpHtml = path.join(tmpDir, "social-preview.html");
try {
  fs.writeFileSync(tmpHtml, html, "utf8");
  const chrome = findChromeBinary();
  execFileSync(
    chrome,
    [
      "--headless=new",
      "--disable-gpu",
      "--hide-scrollbars",
      "--window-size=1280,640",
      "--force-device-scale-factor=1",
      `--screenshot=${outPath}`,
      `file://${tmpHtml}`,
    ],
    { stdio: "pipe" }
  );
  console.log(`Generated ${path.relative(ROOT, outPath)} (${brandName} · ${repoSlug}).`);
  console.log(
    "Reminder: GitHub's Social preview is not auto-synced from git — upload docs/social-preview.png in Settings → General → Social preview."
  );
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
