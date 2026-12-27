#!/usr/bin/env node
/**
 * Generates an Ed25519 signing keypair for Tauri v2 in-app auto-updates,
 * saves the private key to ~/.tauri/computer-hud.key (NEVER committed),
 * writes the public key into apps/desktop/src-tauri/tauri.conf.json, and
 * prints the GitHub Actions secret commands.
 *
 * Usage:
 *   pnpm updater:keygen
 *   pnpm updater:keygen -- --force
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");
const TAURI_CONF_PATH = path.join(
  ROOT_DIR,
  "apps/desktop/src-tauri/tauri.conf.json"
);
const KEY_DIR = path.join(os.homedir(), ".tauri");
const KEY_PATH = path.join(KEY_DIR, "computer-hud.key");
const PUB_PATH = `${KEY_PATH}.pub`;

const force = process.argv.includes("--force");

if (fs.existsSync(KEY_PATH) && !force) {
  console.log(`[updater:keygen] Key already exists at ${KEY_PATH}`);
  console.log("Pass --force to regenerate (warning: rotating keys breaks updates for older installs).");
} else {
  fs.mkdirSync(KEY_DIR, { recursive: true });
  const pnpmCmd = process.platform === "win32" ? "pnpm.cmd" : "pnpm";
  const args = [
    "--filter",
    "desktop",
    "exec",
    "tauri",
    "signer",
    "generate",
    "-w",
    KEY_PATH,
    ...(force ? ["--force"] : []),
  ];
  const res = spawnSync(pnpmCmd, args, {
    cwd: ROOT_DIR,
    stdio: "inherit",
  });
  if (res.status !== 0) {
    process.exit(res.status ?? 1);
  }
}

if (!fs.existsSync(PUB_PATH)) {
  console.error(`[updater:keygen] Expected public key at ${PUB_PATH} but it was not found.`);
  process.exit(1);
}

const pubkey = fs.readFileSync(PUB_PATH, "utf8").trim();
const conf = JSON.parse(fs.readFileSync(TAURI_CONF_PATH, "utf8"));
conf.plugins = conf.plugins || {};
conf.plugins.updater = {
  ...(conf.plugins.updater || {}),
  pubkey,
  requireSignedVersion: true,
  endpoints: [
    "https://github.com/H-Huang/computer-hud/releases/latest/download/latest.json",
  ],
};

fs.writeFileSync(TAURI_CONF_PATH, `${JSON.stringify(conf, null, 2)}\n`, "utf8");
console.log("");
console.log(`[updater:keygen] Updated plugins.updater.pubkey in ${path.relative(ROOT_DIR, TAURI_CONF_PATH)}`);
console.log("");
console.log("Next steps — configure the protected `release-signing` GitHub Environment:");
console.log("  1. In GitHub: Repo Settings → Environments → New environment → name it `release-signing`");
console.log("     • Enable Required reviewers (ideally a second account you control)");
console.log("     • Deployment branches and tags → Selected branches and tags → Add tag rule: `v*`");
console.log("     • Protect your GitHub account with a hardware security key / Passkey 2FA");
console.log("  2. Upload the private key strictly to that Environment (NOT repo-wide secrets):");
console.log(`     gh secret set TAURI_SIGNING_PRIVATE_KEY --env release-signing < "${KEY_PATH}"`);
console.log('     gh secret set TAURI_SIGNING_PRIVATE_KEY_PASSWORD --env release-signing --body "<your-key-password>"');
console.log("");
console.log("Commit apps/desktop/src-tauri/tauri.conf.json (contains ONLY the public key).");
console.log(`NEVER commit ${KEY_PATH}.`);
