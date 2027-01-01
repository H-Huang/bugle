#!/usr/bin/env node
/**
 * Atomically validates per-platform release fragments, builds Tauri v2 `latest.json`,
 * and generates `SHA256SUMS.txt` over all installer and updater artifacts.
 *
 * Also supports `--compare-semver <verA> <verB>` (exits 0 if verA > verB, else 1)
 * for channel-advancement checks (e.g. advancing `beta` when a newer `stable` ships).
 *
 * Usage:
 *   node ./scripts/assemble-release-manifest.mjs \
 *     --assets-dir release-assets \
 *     --repo H-Huang/bugle \
 *     --tag v0.2.0 \
 *     --expected-platforms darwin-aarch64,darwin-x86_64,linux-x86_64,windows-x86_64 \
 *     --notes-file /tmp/release-notes.md \
 *     --clean-fragments
 */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export function parseSemver(raw) {
  const cleaned = String(raw || "")
    .trim()
    .replace(/^v/i, "")
    .split("+")[0];
  const dashIdx = cleaned.indexOf("-");
  const core = dashIdx === -1 ? cleaned : cleaned.slice(0, dashIdx);
  const preStr = dashIdx === -1 ? "" : cleaned.slice(dashIdx + 1);
  const parts = core.split(".").map((n) => Number.parseInt(n, 10));
  if (parts.length !== 3 || parts.some((n) => !Number.isInteger(n) || n < 0)) {
    throw new Error(`Invalid SemVer string: '${raw}'`);
  }
  const pre = preStr
    ? preStr.split(".").map((id) => (/^\d+$/.test(id) ? Number.parseInt(id, 10) : id))
    : [];
  return { major: parts[0], minor: parts[1], patch: parts[2], pre };
}

/** Returns >0 if a > b, <0 if a < b, 0 if equal per SemVer 2.0 precedence. */
export function compareSemver(aRaw, bRaw) {
  const a = parseSemver(aRaw);
  const b = parseSemver(bRaw);
  for (const key of ["major", "minor", "patch"]) {
    if (a[key] !== b[key]) return a[key] - b[key];
  }
  if (a.pre.length === 0 && b.pre.length === 0) return 0;
  if (a.pre.length === 0) return 1;
  if (b.pre.length === 0) return -1;

  const len = Math.max(a.pre.length, b.pre.length);
  for (let i = 0; i < len; i++) {
    if (i >= a.pre.length) return -1;
    if (i >= b.pre.length) return 1;
    const ai = a.pre[i];
    const bi = b.pre[i];
    if (ai === bi) continue;
    const aNum = typeof ai === "number";
    const bNum = typeof bi === "number";
    if (aNum && bNum) return ai - bi;
    if (aNum) return -1;
    if (bNum) return 1;
    return ai < bi ? -1 : 1;
  }
  return 0;
}

function sha256File(filePath) {
  const hash = crypto.createHash("sha256");
  hash.update(fs.readFileSync(filePath));
  return hash.digest("hex");
}

function parseArgs(argv) {
  const opts = {
    assetsDir: null,
    repo: null,
    tag: null,
    expectedPlatforms: [],
    notesFile: null,
    pubDate: new Date().toISOString(),
    outManifest: undefined,
    outChecksums: undefined,
    cleanFragments: false,
    compareSemver: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--compare-semver" && argv[i + 1] && argv[i + 2]) {
      opts.compareSemver = [argv[++i], argv[++i]];
    } else if (arg === "--assets-dir" && argv[i + 1]) {
      opts.assetsDir = path.resolve(argv[++i]);
    } else if (arg === "--repo" && argv[i + 1]) {
      opts.repo = argv[++i].trim();
    } else if (arg === "--tag" && argv[i + 1]) {
      opts.tag = argv[++i].trim();
    } else if (arg === "--expected-platforms" && argv[i + 1]) {
      opts.expectedPlatforms = argv[++i]
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
    } else if (arg === "--notes-file" && argv[i + 1]) {
      opts.notesFile = path.resolve(argv[++i]);
    } else if (arg === "--pub-date" && argv[i + 1]) {
      opts.pubDate = argv[++i].trim();
    } else if (arg === "--out-manifest" && argv[i + 1]) {
      opts.outManifest = path.resolve(argv[++i]);
    } else if (arg === "--out-checksums" && argv[i + 1]) {
      opts.outChecksums = path.resolve(argv[++i]);
    } else if (arg === "--clean-fragments") {
      opts.cleanFragments = true;
    } else if (arg === "-h" || arg === "--help") {
      console.log(
        "Usage: node ./scripts/assemble-release-manifest.mjs --assets-dir <dir> --repo <owner/repo> --tag <vX.Y.Z> --expected-platforms <csv> [--notes-file <path>] [--clean-fragments]"
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  return opts;
}

export function assembleReleaseManifest(opts) {
  const {
    assetsDir,
    repo,
    tag,
    expectedPlatforms,
    notesFile,
    pubDate = new Date().toISOString(),
    outManifest,
    outChecksums,
    cleanFragments = false,
  } = opts;

  if (!assetsDir || !fs.existsSync(assetsDir)) {
    throw new Error(`Assets directory does not exist: ${assetsDir}`);
  }
  const manifestPath = outManifest || path.join(assetsDir, "latest.json");
  const checksumsPath = outChecksums || path.join(assetsDir, "SHA256SUMS.txt");
  if (!repo || !/^[^/\s]+\/[^/\s]+$/.test(repo)) {
    throw new Error(`Invalid --repo '${repo}' (expected owner/repo)`);
  }
  if (!tag || !/^v\d+\.\d+\.\d+/.test(tag)) {
    throw new Error(`Invalid --tag '${tag}' (expected vX.Y.Z)`);
  }

  const expectedVersion = tag.replace(/^v/i, "");
  const entries = fs.readdirSync(assetsDir, { withFileTypes: true });
  const fragmentFiles = entries
    .filter((e) => e.isFile() && e.name.endsWith(".fragment.json"))
    .map((e) => path.join(assetsDir, e.name))
    .sort();

  if (fragmentFiles.length === 0) {
    throw new Error(`No *.fragment.json files found in ${assetsDir}`);
  }

  const platforms = {};
  for (const fragPath of fragmentFiles) {
    const frag = JSON.parse(fs.readFileSync(fragPath, "utf8"));
    const fragVer = String(frag.version || "").replace(/^v/i, "");
    if (fragVer !== expectedVersion) {
      throw new Error(
        `Fragment ${path.basename(fragPath)} version '${fragVer}' does not match tag '${tag}' ('${expectedVersion}')`
      );
    }
    for (const [key, entry] of Object.entries(frag.platforms || {})) {
      if (platforms[key]) {
        throw new Error(`Duplicate updater platform key '${key}' across release fragments`);
      }
      if (!entry || typeof entry.file !== "string" || !entry.file.trim()) {
        throw new Error(`Missing asset filename for platform '${key}'`);
      }
      if (typeof entry.signature !== "string" || entry.signature.trim().length < 16) {
        throw new Error(`Missing or invalid Ed25519 signature for platform '${key}'`);
      }
      const assetPath = path.join(assetsDir, entry.file);
      if (!fs.existsSync(assetPath) || fs.statSync(assetPath).size === 0) {
        throw new Error(`Referenced updater asset missing or empty for '${key}': ${entry.file}`);
      }
      platforms[key] = {
        signature: entry.signature.trim(),
        url: `https://github.com/${repo}/releases/download/${encodeURIComponent(tag)}/${encodeURIComponent(entry.file)}`,
      };
    }
  }

  const missing = expectedPlatforms.filter((p) => !platforms[p]);
  if (missing.length > 0) {
    throw new Error(
      `Incomplete release manifest for ${tag}: missing required platform(s): ${missing.join(", ")} (found: ${Object.keys(platforms).sort().join(", ")})`
    );
  }

  const notes =
    notesFile && fs.existsSync(notesFile)
      ? fs.readFileSync(notesFile, "utf8").trim()
      : `Bugle ${tag}`;

  const sortedPlatforms = {};
  for (const key of Object.keys(platforms).sort()) {
    sortedPlatforms[key] = platforms[key];
  }

  const manifest = {
    version: expectedVersion,
    notes,
    pub_date: pubDate,
    platforms: sortedPlatforms,
  };
  fs.writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");

  if (cleanFragments) {
    for (const fragPath of fragmentFiles) {
      fs.rmSync(fragPath, { force: true });
    }
  }

  const checksumFiles = fs
    .readdirSync(assetsDir, { withFileTypes: true })
    .filter(
      (e) =>
        e.isFile() &&
        !e.name.endsWith(".fragment.json") &&
        e.name !== "latest.json" &&
        e.name !== "SHA256SUMS.txt"
    )
    .map((e) => e.name)
    .sort();

  const checksumLines = checksumFiles.map(
    (name) => `${sha256File(path.join(assetsDir, name))}  ${name}`
  );
  fs.writeFileSync(checksumsPath, `${checksumLines.join("\n")}\n`, "utf8");

  console.log(
    `[assemble-release] Wrote latest.json (${Object.keys(sortedPlatforms).length} platform entries) and SHA256SUMS.txt (${checksumLines.length} files)`
  );
  return { manifest, checksumLines };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    const opts = parseArgs(process.argv.slice(2));
    if (opts.compareSemver) {
      const cmp = compareSemver(opts.compareSemver[0], opts.compareSemver[1]);
      process.exit(cmp > 0 ? 0 : 1);
    }
    assembleReleaseManifest(opts);
  } catch (err) {
    console.error(`[assemble-release] Error: ${err.message}`);
    process.exit(1);
  }
}
