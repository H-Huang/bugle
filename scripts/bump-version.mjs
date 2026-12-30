#!/usr/bin/env node
/**
 * Atomically bumps the app version across Cargo.toml, Cargo.lock, brand.json (userAgent),
 * package.json, apps/desktop/package.json, and apps/desktop/src-tauri/tauri.conf.json.
 *
 * Usage:
 *   pnpm release:bump 0.2.0
 *   pnpm release:bump 0.2.0-rc.1
 */
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");

const rawVersion = (process.argv[2] || "").trim().replace(/^v/i, "");
if (!/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/.test(rawVersion)) {
  console.error("Usage: pnpm release:bump <semver>  (e.g. 0.2.0 or 0.2.0-rc.1)");
  process.exit(1);
}

// 1. Root Cargo.toml ([workspace.package] version)
const cargoPath = path.join(ROOT_DIR, "Cargo.toml");
const cargoText = fs.readFileSync(cargoPath, "utf8");
const nextCargoText = cargoText.replace(
  /(\[workspace\.package\][\s\S]*?^version\s*=\s*")[^"]+(")/m,
  `$1${rawVersion}$2`
);
if (nextCargoText === cargoText) {
  console.error("Failed to update version in Cargo.toml [workspace.package]");
  process.exit(1);
}
fs.writeFileSync(cargoPath, nextCargoText, "utf8");

// 2. JSON files
const jsonFiles = [
  "package.json",
  "apps/desktop/package.json",
  "apps/desktop/src-tauri/tauri.conf.json",
];

let pubkeyConfigured = false;
for (const rel of jsonFiles) {
  const full = path.join(ROOT_DIR, rel);
  const data = JSON.parse(fs.readFileSync(full, "utf8"));
  data.version = rawVersion;
  if (rel.endsWith("tauri.conf.json")) {
    const pubkey = (data.plugins?.updater?.pubkey || "").trim();
    pubkeyConfigured =
      pubkey.length >= 32 &&
      !pubkey.startsWith("REPLACE_") &&
      !pubkey.includes("YOUR_PUBLIC_KEY");
  }
  fs.writeFileSync(full, `${JSON.stringify(data, null, 2)}\n`, "utf8");
}

// 3. brand.json userAgent (<slug>/<major>.<minor>)
const brandPath = path.join(ROOT_DIR, "brand.json");
const brand = JSON.parse(fs.readFileSync(brandPath, "utf8"));
const [major, minor] = rawVersion.split(".");
const expectedUa = `${brand.slug}/${major}.${minor}`;
let brandUpdated = false;
if (brand.userAgent !== expectedUa) {
  brand.userAgent = expectedUa;
  fs.writeFileSync(brandPath, `${JSON.stringify(brand, null, 2)}\n`, "utf8");
  brandUpdated = true;
}

// 4. Sync workspace crate versions in Cargo.lock offline so `--locked` builds stay valid.
let lockUpdated = false;
const lockSync = spawnSync("cargo", ["update", "--workspace", "--offline"], {
  cwd: ROOT_DIR,
  stdio: "pipe",
  encoding: "utf8",
});
if (lockSync.status === 0) {
  lockUpdated = true;
} else {
  console.warn(
    `[release:bump] Warning: could not refresh Cargo.lock offline (${(lockSync.stderr || "").trim() || "cargo unavailable"}). Run \`cargo update --workspace\` manually.`
  );
}

const touchedFiles = [
  "Cargo.toml",
  ...(lockUpdated ? ["Cargo.lock"] : []),
  ...(brandUpdated ? ["brand.json"] : []),
  ...jsonFiles,
];

console.log(`Bumped version to ${rawVersion} across:`);
for (const rel of touchedFiles) console.log(`  - ${rel}`);
if (!pubkeyConfigured) {
  console.log("");
  console.log(
    "Warning: plugins.updater.pubkey in apps/desktop/src-tauri/tauri.conf.json is still empty."
  );
  console.log(
    "Run `pnpm updater:keygen` and configure `release-signing` secrets before tagging a release."
  );
}
console.log("");
console.log("Next steps to cut a release:");
console.log("  pnpm rc:check --fetch");
console.log(`  git add ${touchedFiles.join(" ")}`);
console.log(`  git commit -m "release: v${rawVersion}"`);
console.log(`  git tag -a v${rawVersion} -m "Bugle v${rawVersion}"`);
console.log("  git push origin main --tags");
