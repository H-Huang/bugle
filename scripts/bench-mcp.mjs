#!/usr/bin/env node
/**
 * Release-mode end-to-end MCP benchmark launcher.
 *
 * Builds `bugle-mcp` (stdio proxy) and `agent-bus --example bench_mcp` in `--release`
 * using Bugle's lock-aware target directory, then runs the full benchmark suite
 * (schema footprint, stdio cold start & proxy overhead, 10k-row SQLite FTS5 corpus,
 * and optional `--live` OS window/tab/capture_screen workloads).
 *
 * Usage:
 *   pnpm bench:mcp
 *   pnpm bench:mcp:live
 *   pnpm bench:mcp -- --rows 25000 --save /tmp/mcp-base.json
 *   pnpm bench:mcp -- --compare /tmp/mcp-base.json --fail-on-regression
 *   pnpm bench:mcp -- --json
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const rawArgs = process.argv.slice(2);
const debugMode = rawArgs.includes("--debug");
const passArgs = rawArgs.filter((a) => a !== "--debug" && a !== "--");

const profile = debugMode ? "debug" : "release";
const targetDir = process.env.CARGO_TARGET_DIR || "target-check";
const cargoFlags = debugMode ? [] : ["--release"];
const ext = process.platform === "win32" ? ".exe" : "";

const stdioBin = path.join(rootDir, targetDir, profile, `bugle-mcp${ext}`);
const benchBin = path.join(rootDir, targetDir, profile, "examples", `bench_mcp${ext}`);

const env = { ...process.env, CARGO_TARGET_DIR: targetDir };

if (!passArgs.includes("--help") && !passArgs.includes("-h")) {
  const quiet = passArgs.includes("--json");
  if (!quiet) {
    console.error(`Building bugle-mcp + bench_mcp (${profile}, CARGO_TARGET_DIR=${targetDir})...`);
  }
  execFileSync(
    "cargo",
    [
      "build",
      ...cargoFlags,
      "-p",
      "bugle-mcp",
      "--bin",
      "bugle-mcp",
      "-p",
      "agent-bus",
      "--example",
      "bench_mcp",
    ],
    { cwd: rootDir, env, stdio: quiet ? ["ignore", "ignore", "pipe"] : "inherit" },
  );
} else if (!fs.existsSync(benchBin)) {
  execFileSync(
    "cargo",
    ["build", ...cargoFlags, "-p", "agent-bus", "--example", "bench_mcp"],
    { cwd: rootDir, env, stdio: "inherit" },
  );
}

const finalArgs = [...passArgs];
if (fs.existsSync(stdioBin) && !finalArgs.includes("--stdio-bin")) {
  finalArgs.push("--stdio-bin", stdioBin);
}

try {
  execFileSync(benchBin, finalArgs, { cwd: rootDir, env, stdio: "inherit" });
} catch (err) {
  process.exit(err?.status ?? 1);
}
