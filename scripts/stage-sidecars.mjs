#!/usr/bin/env node
/**
 * Builds and stages Bugle's companion sidecar binaries (`bugle-llm` and `bugle-mcp`)
 * into `apps/desktop/src-tauri/binaries/<name>-<target-triple>(.exe)` so Tauri's
 * `bundle.externalBin` (`tauri.bundle.conf.json`) bundles and code-signs them alongside
 * the desktop executable on macOS, Windows, and Linux.
 *
 * Usage:
 *   node ./scripts/stage-sidecars.mjs --release
 *   node ./scripts/stage-sidecars.mjs --release --target x86_64-apple-darwin
 *   node ./scripts/stage-sidecars.mjs --debug
 *   node ./scripts/stage-sidecars.mjs --clean
 */

import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");
const BINARIES_DIR = path.join(ROOT_DIR, "apps", "desktop", "src-tauri", "binaries");

const SIDECARS = [
  { pkg: "hud-llm-worker", bin: "bugle-llm" },
  { pkg: "bugle-mcp", bin: "bugle-mcp" },
];

function parseArgs(argv) {
  const opts = {
    release: true,
    target: null,
    clean: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--release") {
      opts.release = true;
    } else if (arg === "--debug") {
      opts.release = false;
    } else if (arg === "--clean") {
      opts.clean = true;
    } else if (arg === "--target" && argv[i + 1]) {
      opts.target = argv[++i].trim();
    } else if (arg.startsWith("--target=")) {
      opts.target = arg.slice("--target=".length).trim();
    } else if (arg === "-h" || arg === "--help") {
      console.log(
        "Usage: node ./scripts/stage-sidecars.mjs [--release | --debug] [--target <triple>] [--clean]"
      );
      process.exit(0);
    } else {
      console.error(`[stage-sidecars] Unknown argument: ${arg}`);
      process.exit(1);
    }
  }
  return opts;
}

function detectHostTriple() {
  const out = execFileSync("rustc", ["-vV"], { encoding: "utf8" });
  const match = out.match(/^host:\s*(\S+)/m);
  if (!match) {
    throw new Error("Could not determine rustc host target triple from `rustc -vV`.");
  }
  return match[1];
}

function verifyMacosArch(binaryPath, targetTriple) {
  if (process.platform !== "darwin" || !targetTriple.includes("apple-darwin")) {
    return;
  }
  const expected = targetTriple.startsWith("aarch64-")
    ? "arm64"
    : targetTriple.startsWith("x86_64-")
      ? "x86_64"
      : null;
  if (!expected) return;

  const lipo = spawnSync("lipo", ["-archs", binaryPath], { encoding: "utf8" });
  if (lipo.status !== 0) {
    console.warn(`[stage-sidecars] Warning: could not verify arch via lipo for ${binaryPath}`);
    return;
  }
  const archs = lipo.stdout.trim().split(/\s+/).filter(Boolean);
  if (!archs.includes(expected)) {
    throw new Error(
      `Architecture mismatch for ${binaryPath}: expected ${expected} (${targetTriple}), got [${archs.join(", ")}]`
    );
  }
}

function main() {
  const opts = parseArgs(process.argv.slice(2));

  if (opts.clean) {
    fs.rmSync(BINARIES_DIR, { recursive: true, force: true });
    console.log(`[stage-sidecars] Cleaned ${path.relative(ROOT_DIR, BINARIES_DIR)}`);
    return;
  }

  const hostTriple = detectHostTriple();
  const effectiveTriple = opts.target || hostTriple;
  const isWindowsTarget = effectiveTriple.includes("windows");
  const exeExt = isWindowsTarget ? ".exe" : "";
  const profileDir = opts.release ? "release" : "debug";

  const cargoTargetDir = process.env.CARGO_TARGET_DIR
    ? path.resolve(ROOT_DIR, process.env.CARGO_TARGET_DIR)
    : path.join(ROOT_DIR, "target");

  const cargoArgs = ["build"];
  if (opts.release) cargoArgs.push("--release");
  if (opts.target) cargoArgs.push("--target", opts.target);
  for (const sc of SIDECARS) {
    cargoArgs.push("-p", sc.pkg, "--bin", sc.bin);
  }

  console.log(
    `[stage-sidecars] Building ${SIDECARS.map((s) => s.bin).join(", ")} (${profileDir}, target=${effectiveTriple})...`
  );
  const res = spawnSync("cargo", cargoArgs, {
    cwd: ROOT_DIR,
    stdio: "inherit",
    env: process.env,
  });
  if (res.status !== 0) {
    process.exit(res.status ?? 1);
  }

  fs.mkdirSync(BINARIES_DIR, { recursive: true });

  const builtBinDir = opts.target
    ? path.join(cargoTargetDir, opts.target, profileDir)
    : path.join(cargoTargetDir, profileDir);

  for (const sc of SIDECARS) {
    const srcPath = path.join(builtBinDir, `${sc.bin}${exeExt}`);
    if (!fs.existsSync(srcPath)) {
      throw new Error(`Expected built sidecar binary not found at ${srcPath}`);
    }
    const stat = fs.statSync(srcPath);
    if (stat.size === 0) {
      throw new Error(`Built sidecar binary is empty: ${srcPath}`);
    }
    verifyMacosArch(srcPath, effectiveTriple);

    const destName = `${sc.bin}-${effectiveTriple}${exeExt}`;
    const destPath = path.join(BINARIES_DIR, destName);
    fs.copyFileSync(srcPath, destPath);
    if (!isWindowsTarget) {
      fs.chmodSync(destPath, 0o755);
    }
    const sizeMb = (stat.size / (1024 * 1024)).toFixed(2);
    console.log(
      `[stage-sidecars] Staged ${path.relative(ROOT_DIR, destPath)} (${sizeMb} MB)`
    );
  }
}

main();
