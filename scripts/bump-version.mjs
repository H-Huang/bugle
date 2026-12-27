#!/usr/bin/env node
/**
 * Atomically bumps the app version across Cargo.toml, package.json,
 * apps/desktop/package.json, and apps/desktop/src-tauri/tauri.conf.json.
 *
 * Usage:
 *   pnpm release:bump 0.2.0
 *   pnpm release:bump 0.2.0-beta.1
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");

const rawVersion = (process.argv[2] || "").trim().replace(/^v/i, "");
if (!/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/.test(rawVersion)) {
  console.error("Usage: pnpm release:bump <semver>  (e.g. 0.2.0 or 0.2.0-beta.1)");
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

for (const rel of jsonFiles) {
  const full = path.join(ROOT_DIR, rel);
  const data = JSON.parse(fs.readFileSync(full, "utf8"));
  data.version = rawVersion;
  fs.writeFileSync(full, `${JSON.stringify(data, null, 2)}\n`, "utf8");
}

console.log(`Bumped version to ${rawVersion} across:`);
console.log("  - Cargo.toml");
for (const rel of jsonFiles) console.log(`  - ${rel}`);
console.log("");
console.log("Next steps to push an update:");
console.log(`  git add Cargo.toml ${jsonFiles.join(" ")}`);
console.log(`  git commit -m "chore: release v${rawVersion}"`);
console.log(`  git tag v${rawVersion} && git push origin main --tags`);
