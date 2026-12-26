#!/usr/bin/env node
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");
process.chdir(ROOT_DIR);

const AUTOFIX_ENABLED = process.env.DEV_AUTOFIX !== "0";
const MAX_FIX_ATTEMPTS = Number.parseInt(process.env.DEV_MAX_FIX_ATTEMPTS || "3", 10);
const SETTLE_MS = Number.parseInt(process.env.DEV_SETTLE_MS || "10000", 10);
const QUIET_WINDOW_MS = Number.parseInt(process.env.DEV_QUIET_WINDOW_MS || "12000", 10);
const FIX_TIMEOUT_SECS = Number.parseInt(process.env.DEV_FIX_TIMEOUT_SECS || "180", 10);
const PREFERRED_AGENT = (process.env.DEV_FIX_AGENT || "agy").trim();
const PASS_ARGS = process.argv.slice(2);

const MAX_LOG_LINES = 250;
const ANSI_RE = /\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])/g;

let stopping = false;
let currentChild = null;
let currentFixer = null;
let fixerRunning = false;
let fixAttempts = 0;
let backoffSecs = 2;
const MAX_BACKOFF_SECS = 8;

let logLines = [];
let pendingFixTimer = null;
let healthyTimer = null;
let appRunning = false;

function log(msg) {
  process.stderr.write(`\n[dev-watch] ${msg}\n`);
}

function stripAnsi(s) {
  return s.replace(ANSI_RE, "");
}

function pushLogChunk(chunk) {
  const clean = stripAnsi(chunk.toString("utf8"));
  const parts = clean.split(/\r?\n/);
  for (const line of parts) {
    if (!line.trim()) continue;
    logLines.push(line);
    if (logLines.length > MAX_LOG_LINES) {
      logLines.shift();
    }
    inspectLine(line);
  }
}

function inspectLine(line) {
  // Desktop binary launched cleanly -> mark healthy after brief uptime
  if (
    /Running `.*computer-hud-desktop/.test(line) ||
    /Finished `dev` profile/.test(line)
  ) {
    cancelPendingFix();
    if (/Running `.*computer-hud-desktop/.test(line)) {
      appRunning = true;
      if (healthyTimer) clearTimeout(healthyTimer);
      healthyTimer = setTimeout(() => {
        if (appRunning) {
          fixAttempts = 0;
          backoffSecs = 2;
        }
      }, 15000);
    }
    return;
  }

  // A new rebuild started -> cancel any queued stale fix timer
  if (/^\s*Compiling\s+/.test(line) || /File .* changed\. Rebuilding application/.test(line)) {
    cancelPendingFix();
    appRunning = false;
    if (healthyTimer) {
      clearTimeout(healthyTimer);
      healthyTimer = null;
    }
    return;
  }

  // Detect live Rust compile error or runtime panic while tauri dev stays running
  if (
    /error: could not compile `/.test(line) ||
    /error: failed to compile/.test(line) ||
    /thread '.*' panicked at/.test(line)
  ) {
    appRunning = false;
    if (healthyTimer) {
      clearTimeout(healthyTimer);
      healthyTimer = null;
    }
    scheduleLiveAutoFix("live build/runtime error detected");
  }
}

function cancelPendingFix() {
  if (pendingFixTimer) {
    clearTimeout(pendingFixTimer);
    pendingFixTimer = null;
  }
}

function scheduleLiveAutoFix(reason) {
  if (!AUTOFIX_ENABLED || stopping || fixerRunning) return;
  if (fixAttempts >= MAX_FIX_ATTEMPTS) return;
  cancelPendingFix();
  pendingFixTimer = setTimeout(async () => {
    pendingFixTimer = null;
    if (stopping || fixerRunning || appRunning) return;
    await runAutoFix(reason);
  }, SETTLE_MS);
}

function newestSourceMtimeMs() {
  const roots = [
    path.join(ROOT_DIR, "crates"),
    path.join(ROOT_DIR, "apps", "desktop", "src"),
    path.join(ROOT_DIR, "apps", "desktop", "src-tauri", "src"),
  ];
  let newest = 0;

  function walk(dir) {
    let entries;
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const entry of entries) {
      if (entry.name === "node_modules" || entry.name === "target" || entry.name.startsWith(".")) {
        continue;
      }
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (/\.(rs|ts|tsx|toml|json|m|mm)$/.test(entry.name)) {
        try {
          const st = fs.statSync(full);
          if (st.mtimeMs > newest) newest = st.mtimeMs;
        } catch {
          // ignore races
        }
      }
    }
  }

  for (const r of roots) walk(r);
  return newest;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForWorkspaceQuiet(maxWaitMs = 45000) {
  if (QUIET_WINDOW_MS <= 0) return true;
  const start = Date.now();
  while (!stopping && Date.now() - start < maxWaitMs) {
    const age = Date.now() - newestSourceMtimeMs();
    if (age >= QUIET_WINDOW_MS) return true;
    await sleep(Math.min(1500, QUIET_WINDOW_MS - age + 100));
  }
  return Date.now() - newestSourceMtimeMs() >= QUIET_WINDOW_MS;
}

/**
 * Runs a fast non-contending Rust check in `target-check` so we never launch an auto-fixer
 * against a stale mid-edit error log when another agent already finished its edit.
 */
function runFreshRustCheck() {
  const res = spawnSync(
    "cargo",
    ["check", "-p", "computer-hud-desktop", "--bins", "--message-format=short"],
    {
      cwd: ROOT_DIR,
      encoding: "utf8",
      env: { ...process.env, CARGO_TARGET_DIR: "target-check" },
      timeout: 90000,
    }
  );
  const combined = `${res.stdout || ""}\n${res.stderr || ""}`.trim();
  const lines = combined
    .split(/\r?\n/)
    .map(stripAnsi)
    .filter((l) => l.trim().length > 0);
  return {
    ok: res.status === 0,
    tail: lines.slice(-100).join("\n"),
  };
}

function resolveFixAgent() {
  if (process.env.DEV_FIX_CMD) {
    return { name: "custom", customCmd: process.env.DEV_FIX_CMD };
  }
  const candidates = [PREFERRED_AGENT, "agy", "claude", "codex"].filter(
    (v, i, a) => v && a.indexOf(v) === i
  );
  for (const bin of candidates) {
    const res = spawnSync("which", [bin], { stdio: "ignore" });
    if (res.status === 0) return { name: bin };
  }
  return null;
}

function buildFixPrompt(reason, tailText) {
  return [
    `Computer HUD \`pnpm dev\` (${reason}) failed to build or launch.`,
    `Fix ONLY the minimal error(s) shown in the log below so \`computer-hud-desktop\` compiles and starts cleanly.`,
    "",
    "Strict rules:",
    "- Do NOT revert or modify unrelated edits in the working tree (another agent or user may have work in progress).",
    "- Keep the fix minimal, idiomatic, and scoped strictly to the failing build/runtime error.",
    "- Verify your fix using `CARGO_TARGET_DIR=target-check cargo check -p computer-hud-desktop --bins` (for Rust errors) or `pnpm --filter desktop typecheck` (for TypeScript errors) so you do not contend with `tauri dev` on `target/.cargo-lock`.",
    "- Do NOT run `git commit` or `git push`.",
    "",
    "Recent `tauri dev` output:",
    "```",
    tailText,
    "```",
  ].join("\n");
}

function runAutoFix(reason) {
  if (!AUTOFIX_ENABLED || stopping || fixerRunning) return Promise.resolve(false);
  if (fixAttempts >= MAX_FIX_ATTEMPTS) {
    log(
      `Reached max auto-fix attempts (${MAX_FIX_ATTEMPTS}); continuing retry loop without auto-fix until the app starts cleanly.`
    );
    return Promise.resolve(false);
  }

  const agent = resolveFixAgent();
  if (!agent) {
    log("Auto-fix skipped: none of `agy`, `claude`, or `codex` found on PATH.");
    return Promise.resolve(false);
  }

  fixerRunning = true;
  fixAttempts += 1;

  return (async () => {
    try {
      const isQuiet = await waitForWorkspaceQuiet();
      if (stopping || appRunning) return false;
      if (!isQuiet) {
        log(
          "Workspace is still actively changing (another agent is mid-edit) — skipping auto-fix to avoid conflicting edits."
        );
        // Do not burn a fix attempt when we skipped due to active edits.
        fixAttempts = Math.max(0, fixAttempts - 1);
        return false;
      }

      // Re-verify against the latest workspace files before spawning a fixer agent so we never
      // fix a stale mid-edit error or overwrite another agent's completed change.
      let tailText = logLines.slice(-140).join("\n");
      const looksLikeRustBuildErr =
        /error(\[E\d+\])?:|could not compile|failed to compile|exited with code 101/.test(
          `${reason}\n${tailText}`
        );
      if (looksLikeRustBuildErr) {
        const fresh = runFreshRustCheck();
        if (fresh.ok) {
          log("Workspace already compiles cleanly after edits settled — skipping auto-fix.");
          fixAttempts = Math.max(0, fixAttempts - 1);
          return true;
        }
        if (fresh.tail) {
          tailText = fresh.tail;
        }
      }

      const prompt = buildFixPrompt(reason, tailText);

      log(
        `Auto-fix attempt ${fixAttempts}/${MAX_FIX_ATTEMPTS} using \`${agent.name}\` (${reason})...`
      );

      let cmd;
      let args;
      if (agent.customCmd) {
        cmd = "bash";
        args = ["-c", agent.customCmd];
      } else if (agent.name === "agy") {
        cmd = "agy";
        args = [
          "-p",
          prompt,
          "--mode",
          "auto",
          "--dangerously-skip-permissions",
          "--disable-slash-commands",
          "--print-timeout",
          `${FIX_TIMEOUT_SECS}s`,
        ];
      } else if (agent.name === "claude") {
        cmd = "claude";
        args = ["-p", prompt, "--permission-mode", "acceptEdits"];
      } else {
        cmd = "codex";
        args = ["exec", "--full-auto", prompt];
      }

      const exitCode = await new Promise((resolve) => {
        const child = spawn(cmd, args, {
          cwd: ROOT_DIR,
          stdio: "inherit",
          env: {
            ...process.env,
            DEV_WATCH_LOG_TAIL: tailText,
            DEV_WATCH_REASON: reason,
          },
        });
        currentFixer = child;

        const killer = setTimeout(() => {
          if (currentFixer === child) {
            log(`Auto-fix timed out after ${FIX_TIMEOUT_SECS}s; terminating fixer.`);
            child.kill("SIGTERM");
          }
        }, FIX_TIMEOUT_SECS * 1000);

        child.on("close", (code) => {
          clearTimeout(killer);
          if (currentFixer === child) currentFixer = null;
          resolve(code ?? 1);
        });
        child.on("error", (err) => {
          clearTimeout(killer);
          if (currentFixer === child) currentFixer = null;
          log(`Failed to spawn fixer \`${cmd}\`: ${err.message}`);
          resolve(1);
        });
      });

      if (exitCode === 0) {
        log("Auto-fix finished — waiting for rebuild / relaunch.");
        return true;
      }
      log(`Auto-fix exited with code ${exitCode}.`);
      return false;
    } finally {
      fixerRunning = false;
    }
  })();
}

function shutdown(signal) {
  if (stopping) return;
  stopping = true;
  cancelPendingFix();
  if (healthyTimer) clearTimeout(healthyTimer);

  if (currentFixer) {
    try {
      currentFixer.kill(signal);
    } catch {
      // ignore
    }
  }
  if (currentChild) {
    try {
      currentChild.kill(signal);
    } catch {
      // ignore
    }
  }
  process.exit(0);
}

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));

async function runOnce() {
  logLines = [];
  appRunning = false;
  cancelPendingFix();

  const startTs = Date.now();
  const cmd = process.env.DEV_WATCH_CMD ? "bash" : "pnpm";
  const args = process.env.DEV_WATCH_CMD
    ? ["-c", process.env.DEV_WATCH_CMD]
    : ["--filter", "desktop", "tauri", "dev", ...PASS_ARGS];

  return new Promise((resolve) => {
    const child = spawn(cmd, args, {
      cwd: ROOT_DIR,
      stdio: ["inherit", "pipe", "pipe"],
      env: process.env,
    });
    currentChild = child;

    child.stdout.on("data", (chunk) => {
      process.stdout.write(chunk);
      pushLogChunk(chunk);
    });
    child.stderr.on("data", (chunk) => {
      process.stderr.write(chunk);
      pushLogChunk(chunk);
    });

    child.on("close", (code, signal) => {
      if (currentChild === child) currentChild = null;
      cancelPendingFix();
      if (healthyTimer) {
        clearTimeout(healthyTimer);
        healthyTimer = null;
      }
      appRunning = false;
      resolve({
        code: code ?? (signal ? 128 : 1),
        signal,
        elapsedSecs: Math.floor((Date.now() - startTs) / 1000),
      });
    });

    child.on("error", (err) => {
      if (currentChild === child) currentChild = null;
      log(`Failed to start dev process: ${err.message}`);
      resolve({ code: 1, signal: null, elapsedSecs: 0 });
    });
  });
}

function pruneStaleTargetDepsAsync() {
  // Non-blocking cleanup of orphaned split-debuginfo `.rcgu.o` (>30m) and stale artifacts (>24h)
  // so macOS APFS `readdir` stays fast across long dev sessions without touching active builds.
  const dirs = [
    path.join(ROOT_DIR, "target", "debug", "deps"),
    path.join(ROOT_DIR, "target-check", "debug", "deps"),
  ].filter((d) => fs.existsSync(d));
  if (dirs.length === 0) return;

  const now = Date.now();
  const rcguCutoff = now - 30 * 60 * 1000;
  const staleCutoff = now - 24 * 60 * 60 * 1000;
  let removed = 0;

  for (const dir of dirs) {
    let entries;
    try {
      entries = fs.readdirSync(dir);
    } catch {
      continue;
    }
    for (const name of entries) {
      const full = path.join(dir, name);
      try {
        const st = fs.statSync(full);
        if (!st.isFile()) continue;
        if (
          (name.endsWith(".rcgu.o") && st.mtimeMs < rcguCutoff) ||
          st.mtimeMs < staleCutoff
        ) {
          fs.unlinkSync(full);
          removed += 1;
        }
      } catch {
        // Ignore concurrent cargo mutations
      }
    }
  }
  if (removed > 0) {
    log(`Pruned ${removed} stale artifact(s) from target deps for faster APFS scans.`);
  }
}

async function main() {
  const modeLabel = AUTOFIX_ENABLED
    ? `auto-retry + auto-fix (agent=${PREFERRED_AGENT}, max=${MAX_FIX_ATTEMPTS})`
    : "auto-retry only (DEV_AUTOFIX=0)";
  log(`Starting Computer HUD dev supervisor: ${modeLabel}`);
  setImmediate(pruneStaleTargetDepsAsync);

  while (!stopping) {
    const { code, signal, elapsedSecs } = await runOnce();
    if (stopping) break;

    if (code === 0 || signal === "SIGINT" || signal === "SIGTERM" || code === 130 || code === 143) {
      process.exit(code === 0 ? 0 : 0);
    }

    if (elapsedSecs >= 15) {
      backoffSecs = 2;
      fixAttempts = 0;
    }

    log(`tauri dev exited with code ${code} after ${elapsedSecs}s.`);

    if (AUTOFIX_ENABLED && !fixerRunning && fixAttempts < MAX_FIX_ATTEMPTS) {
      await runAutoFix(`process exited with code ${code}`);
    } else if (!stopping) {
      // Even with auto-fix off or exhausted, wait for active multi-agent edits to settle before
      // restarting tauri dev so we don't thrash Vite/Cargo every 2 seconds mid-edit.
      const settled = await waitForWorkspaceQuiet(25000);
      if (!settled) {
        log("Files still changing — delaying relaunch until edits settle...");
      }
    }

    if (stopping) break;

    log(`Retrying tauri dev in ${backoffSecs}s (Ctrl+C to stop)...`);
    await sleep(backoffSecs * 1000);
    backoffSecs = Math.min(MAX_BACKOFF_SECS, backoffSecs * 2);
  }
}

main();
