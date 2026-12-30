#!/usr/bin/env node
/**
 * Verifies built Tauri bundles (including bundled `bugle-llm` and `bugle-mcp` sidecars),
 * collects installers + updater bundles + Ed25519 `.sig` files into a flat staging folder
 * with collision-free arch-qualified names, and emits `<platform-key>.fragment.json` for
 * atomic `latest.json` assembly.
 *
 * Usage:
 *   node ./scripts/collect-release-assets.mjs \
 *     --platform-key darwin-aarch64 \
 *     --bundle-dir target/aarch64-apple-darwin/release/bundle \
 *     --version 0.2.0 \
 *     --out-dir release-staging \
 *     --require-updater-sig
 */

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");

const REQUIRED_SIDECARS = ["bugle-llm", "bugle-mcp"];

function parseArgs(argv) {
  const opts = {
    platformKey: null,
    bundleDir: null,
    version: null,
    outDir: null,
    requireUpdaterSig: false,
    skipSidecarVerify: false,
    stagedBinariesDir: path.join(ROOT_DIR, "apps", "desktop", "src-tauri", "binaries"),
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--platform-key" && argv[i + 1]) {
      opts.platformKey = argv[++i].trim();
    } else if (arg === "--bundle-dir" && argv[i + 1]) {
      opts.bundleDir = path.resolve(argv[++i]);
    } else if (arg === "--version" && argv[i + 1]) {
      opts.version = argv[++i].trim().replace(/^v/i, "");
    } else if (arg === "--out-dir" && argv[i + 1]) {
      opts.outDir = path.resolve(argv[++i]);
    } else if (arg === "--staged-binaries-dir" && argv[i + 1]) {
      opts.stagedBinariesDir = path.resolve(argv[++i]);
    } else if (arg === "--require-updater-sig") {
      opts.requireUpdaterSig = true;
    } else if (arg === "--skip-sidecar-verify") {
      opts.skipSidecarVerify = true;
    } else if (arg === "-h" || arg === "--help") {
      console.log(
        "Usage: node ./scripts/collect-release-assets.mjs --platform-key <key> --bundle-dir <dir> --version <semver> --out-dir <dir> [--require-updater-sig]"
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  for (const field of ["platformKey", "bundleDir", "version", "outDir"]) {
    if (!opts[field]) {
      throw new Error(`Missing required argument --${field.replace(/[A-Z]/g, (m) => `-${m.toLowerCase()}`)}`);
    }
  }
  return opts;
}

function listFiles(dir) {
  if (!fs.existsSync(dir)) return [];
  return fs
    .readdirSync(dir, { withFileTypes: true })
    .filter((d) => d.isFile())
    .map((d) => path.join(dir, d.name))
    .sort();
}

function listDirs(dir) {
  if (!fs.existsSync(dir)) return [];
  return fs
    .readdirSync(dir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => path.join(dir, d.name))
    .sort();
}

function copyAsset(srcPath, outDir, destName = path.basename(srcPath)) {
  const destPath = path.join(outDir, destName);
  fs.copyFileSync(srcPath, destPath);
  const sizeMb = (fs.statSync(destPath).size / (1024 * 1024)).toFixed(2);
  console.log(`[collect-release] Collected ${destName} (${sizeMb} MB)`);
  return destName;
}

function readSig(sigPath) {
  if (!fs.existsSync(sigPath)) return null;
  const content = fs.readFileSync(sigPath, "utf8").trim();
  return content.length > 0 ? content : null;
}

function verifyMacosBundle(bundleDir, platformKey) {
  const macosDir = path.join(bundleDir, "macos");
  const appDirs = listDirs(macosDir).filter((d) => d.endsWith(".app"));
  if (appDirs.length === 0) {
    throw new Error(`No .app bundle found under ${macosDir}`);
  }
  const appDir = appDirs[0];
  const expectedArch = platformKey === "darwin-aarch64" ? "arm64" : "x86_64";

  for (const bin of REQUIRED_SIDECARS) {
    const binPath = path.join(appDir, "Contents", "MacOS", bin);
    if (!fs.existsSync(binPath)) {
      throw new Error(`Bundled sidecar missing inside ${path.basename(appDir)}: ${binPath}`);
    }
    const stat = fs.statSync(binPath);
    if (stat.size === 0) {
      throw new Error(`Bundled sidecar is empty: ${binPath}`);
    }
    if (process.platform === "darwin") {
      const lipo = spawnSync("lipo", ["-archs", binPath], { encoding: "utf8" });
      if (lipo.status === 0) {
        const archs = lipo.stdout.trim().split(/\s+/).filter(Boolean);
        if (!archs.includes(expectedArch)) {
          throw new Error(
            `Sidecar ${bin} arch mismatch inside ${path.basename(appDir)}: expected ${expectedArch}, got [${archs.join(", ")}]`
          );
        }
      }
    }
  }

  const licensePath = path.join(appDir, "Contents", "Resources", "legal", "LICENSE");
  if (!fs.existsSync(licensePath)) {
    throw new Error(`Bundled legal resource missing inside ${path.basename(appDir)}: ${licensePath}`);
  }
  console.log(
    `[collect-release] Verified macOS bundle ${path.basename(appDir)} (sidecars: ${REQUIRED_SIDECARS.join(", ")}; arch: ${expectedArch})`
  );
}

function verifyLinuxBundle(bundleDir) {
  const debFiles = listFiles(path.join(bundleDir, "deb")).filter((f) => f.endsWith(".deb"));
  if (debFiles.length === 0) {
    throw new Error(`No .deb package found under ${path.join(bundleDir, "deb")}`);
  }
  const deb = debFiles[0];
  const dpkg = spawnSync("dpkg-deb", ["-c", deb], { encoding: "utf8" });
  if (dpkg.status === 0) {
    for (const bin of REQUIRED_SIDECARS) {
      if (!dpkg.stdout.includes(`/${bin}`)) {
        throw new Error(`Bundled sidecar '${bin}' not found inside ${path.basename(deb)}`);
      }
    }
    console.log(
      `[collect-release] Verified Linux .deb contains sidecars: ${REQUIRED_SIDECARS.join(", ")}`
    );
  } else {
    console.warn("[collect-release] Warning: dpkg-deb unavailable; skipped .deb sidecar inspection.");
  }

  const appImages = listFiles(path.join(bundleDir, "appimage")).filter((f) =>
    f.endsWith(".AppImage")
  );
  if (appImages.length === 0) {
    throw new Error(`No .AppImage found under ${path.join(bundleDir, "appimage")}`);
  }
}

function verifyWindowsBundle(bundleDir, stagedBinariesDir) {
  const nsisExes = listFiles(path.join(bundleDir, "nsis")).filter((f) =>
    f.toLowerCase().endsWith(".exe")
  );
  const msiFiles = listFiles(path.join(bundleDir, "msi")).filter((f) =>
    f.toLowerCase().endsWith(".msi")
  );
  if (nsisExes.length === 0 && msiFiles.length === 0) {
    throw new Error(`No Windows NSIS (.exe) or MSI (.msi) installer found under ${bundleDir}`);
  }
  for (const bin of REQUIRED_SIDECARS) {
    const staged = path.join(stagedBinariesDir, `${bin}-x86_64-pc-windows-msvc.exe`);
    if (!fs.existsSync(staged) || fs.statSync(staged).size === 0) {
      throw new Error(`Expected staged Windows sidecar not found: ${staged}`);
    }
  }
  console.log(
    `[collect-release] Verified Windows installers (${nsisExes.length} NSIS, ${msiFiles.length} MSI) and staged sidecars`
  );
}

export function collectPlatformAssets(opts) {
  const { platformKey, bundleDir, version, outDir, requireUpdaterSig, skipSidecarVerify, stagedBinariesDir } = opts;

  if (!fs.existsSync(bundleDir)) {
    throw new Error(`Bundle directory does not exist: ${bundleDir}`);
  }
  fs.mkdirSync(outDir, { recursive: true });

  const platforms = {};

  if (platformKey === "darwin-aarch64" || platformKey === "darwin-x86_64") {
    if (!skipSidecarVerify) verifyMacosBundle(bundleDir, platformKey);

    const archTag = platformKey === "darwin-aarch64" ? "aarch64" : "x64";

    for (const dmg of listFiles(path.join(bundleDir, "dmg")).filter((f) => f.endsWith(".dmg"))) {
      copyAsset(dmg, outDir);
    }

    const macosFiles = listFiles(path.join(bundleDir, "macos"));
    const tarGz = macosFiles.find((f) => f.endsWith(".app.tar.gz"));
    if (tarGz) {
      const destTarName = `Bugle_${version}_${archTag}.app.tar.gz`;
      copyAsset(tarGz, outDir, destTarName);
      const sigPath = `${tarGz}.sig`;
      const sig = readSig(sigPath);
      if (sig) {
        copyAsset(sigPath, outDir, `${destTarName}.sig`);
        platforms[platformKey] = { file: destTarName, signature: sig };
        platforms[`${platformKey}-app`] = { file: destTarName, signature: sig };
      }
    }
  } else if (platformKey === "linux-x86_64") {
    if (!skipSidecarVerify) verifyLinuxBundle(bundleDir);

    const appImageDir = path.join(bundleDir, "appimage");
    const debDir = path.join(bundleDir, "deb");

    let primaryUpdater = null;
    for (const f of listFiles(appImageDir)) {
      if (f.endsWith(".AppImage") || f.endsWith(".AppImage.tar.gz") || f.endsWith(".sig")) {
        const name = copyAsset(f, outDir);
        if (f.endsWith(".AppImage")) {
          const sig = readSig(`${f}.sig`);
          if (sig) primaryUpdater = { file: name, signature: sig };
        } else if (f.endsWith(".AppImage.tar.gz") && !primaryUpdater) {
          const sig = readSig(`${f}.sig`);
          if (sig) primaryUpdater = { file: name, signature: sig };
        }
      }
    }
    if (primaryUpdater) {
      platforms["linux-x86_64"] = primaryUpdater;
      platforms["linux-x86_64-appimage"] = primaryUpdater;
    }

    for (const f of listFiles(debDir)) {
      if (f.endsWith(".deb") || f.endsWith(".deb.sig")) {
        const name = copyAsset(f, outDir);
        if (f.endsWith(".deb")) {
          const sig = readSig(`${f}.sig`);
          if (sig) {
            platforms["linux-x86_64-deb"] = { file: name, signature: sig };
            if (!platforms["linux-x86_64"]) {
              platforms["linux-x86_64"] = { file: name, signature: sig };
            }
          }
        }
      }
    }
  } else if (platformKey === "windows-x86_64") {
    if (!skipSidecarVerify) verifyWindowsBundle(bundleDir, stagedBinariesDir);

    const nsisDir = path.join(bundleDir, "nsis");
    const msiDir = path.join(bundleDir, "msi");

    let nsisUpdater = null;
    for (const f of listFiles(nsisDir)) {
      const lower = f.toLowerCase();
      if (lower.endsWith(".exe") || lower.endsWith(".nsis.zip") || lower.endsWith(".sig")) {
        const name = copyAsset(f, outDir);
        if (lower.endsWith(".exe")) {
          const sig = readSig(`${f}.sig`);
          if (sig) nsisUpdater = { file: name, signature: sig };
        } else if (lower.endsWith(".nsis.zip") && !nsisUpdater) {
          const sig = readSig(`${f}.sig`);
          if (sig) nsisUpdater = { file: name, signature: sig };
        }
      }
    }

    let msiUpdater = null;
    for (const f of listFiles(msiDir)) {
      const lower = f.toLowerCase();
      if (lower.endsWith(".msi") || lower.endsWith(".msi.zip") || lower.endsWith(".sig")) {
        const name = copyAsset(f, outDir);
        if (lower.endsWith(".msi")) {
          const sig = readSig(`${f}.sig`);
          if (sig) msiUpdater = { file: name, signature: sig };
        } else if (lower.endsWith(".msi.zip") && !msiUpdater) {
          const sig = readSig(`${f}.sig`);
          if (sig) msiUpdater = { file: name, signature: sig };
        }
      }
    }

    if (nsisUpdater) {
      platforms["windows-x86_64"] = nsisUpdater;
      platforms["windows-x86_64-nsis"] = nsisUpdater;
    }
    if (msiUpdater) {
      platforms["windows-x86_64-msi"] = msiUpdater;
      if (!platforms["windows-x86_64"]) {
        platforms["windows-x86_64"] = msiUpdater;
      }
    }
  } else {
    throw new Error(`Unsupported --platform-key: ${platformKey}`);
  }

  if (requireUpdaterSig && !platforms[platformKey]) {
    throw new Error(
      `Missing signed updater bundle (.sig) for '${platformKey}' in ${bundleDir}. Ensure TAURI_SIGNING_PRIVATE_KEY is set and tauri.updater.conf.json is passed.`
    );
  }

  const fragment = {
    platformKey,
    version,
    platforms,
  };
  const fragmentPath = path.join(outDir, `${platformKey}.fragment.json`);
  fs.writeFileSync(fragmentPath, `${JSON.stringify(fragment, null, 2)}\n`, "utf8");
  console.log(
    `[collect-release] Wrote ${path.basename(fragmentPath)} (manifest keys: ${Object.keys(platforms).join(", ") || "none"})`
  );
  return fragment;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    collectPlatformAssets(parseArgs(process.argv.slice(2)));
  } catch (err) {
    console.error(`[collect-release] Error: ${err.message}`);
    process.exit(1);
  }
}
