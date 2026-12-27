#!/usr/bin/env node
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");
const DESKTOP_TAURI_DIR = path.join(ROOT_DIR, "apps", "desktop", "src-tauri");
process.chdir(ROOT_DIR);

const AUTOFIX_ENABLED = process.env.DEV_AUTOFIX !== "0";
const MAX_FIX_ATTEMPTS = Number.parseInt(process.env.DEV_MAX_FIX_ATTEMPTS || "3", 10);
const SETTLE_MS = Number.parseInt(process.env.DEV_SETTLE_MS || "10000", 10);
const QUIET_WINDOW_MS = Number.parseInt(process.env.DEV_QUIET_WINDOW_MS || "12000", 10);
const FIX_TIMEOUT_SECS = Number.parseInt(process.env.DEV_FIX_TIMEOUT_SECS || "180", 10);
const PREFERRED_AGENT = (process.env.DEV_FIX_AGENT || "agy").trim();

const DEV_DYLIB_ENABLED = process.env.DEV_DYLIB !== "0";
const DEBOUNCE_MODE =
  process.env.DEV_DEBOUNCE !== "0" &&
  !process.env.DEV_WATCH_CMD &&
  process.argv.slice(2).length === 0;
const REBUILD_DEBOUNCE_MS = Number.parseInt(
  process.env.DEV_REBUILD_DEBOUNCE_MS || "1800",
  10
);
const VITE_HOST = process.env.DEV_VITE_HOST || "localhost";
const VITE_PORT = Number.parseInt(process.env.DEV_VITE_PORT || "1420", 10);
const PASS_ARGS = process.argv.slice(2);

const TARGET_DIR = process.env.CARGO_TARGET_DIR
  ? path.resolve(ROOT_DIR, process.env.CARGO_TARGET_DIR)
  : path.join(ROOT_DIR, "target");
const DESKTOP_BIN_NAME =
  process.platform === "win32"
    ? "computer-hud-desktop.exe"
    : "computer-hud-desktop";
const DESKTOP_BIN_PATH = path.join(TARGET_DIR, "debug", DESKTOP_BIN_NAME);
const LLM_WORKER_BIN_NAME =
  process.platform === "win32"
    ? "computer-hud-llm.exe"
    : "computer-hud-llm";
const LLM_WORKER_BIN_PATH = path.join(TARGET_DIR, "debug", LLM_WORKER_BIN_NAME);
const DEV_DYLIB_NAME =
  process.platform === "darwin"
    ? "libhud_dev_dylib.dylib"
    : process.platform === "win32"
      ? "hud_dev_dylib.dll"
      : "libhud_dev_dylib.so";

const MAX_LOG_LINES = 250;
const ANSI_RE = /\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])/g;

let stopping = false;
let currentChild = null; // legacy tauri-dev mode child
let viteChild = null; // persistent Vite dev server
let viteReadyPromise = null; // tracks in-flight persistent Vite startup
let viteHealthTimer = null; // detects when an external/reused Vite dies
let appChild = null; // currently running desktop binary
let appStoppingForSwap = false;
let buildChild = null; // currently running cargo build
let currentFixer = null;
let fixerRunning = false;
let fixAttempts = 0;
let backoffSecs = 2;
const MAX_BACKOFF_SECS = 8;

let logLines = [];
let pendingFixTimer = null;
let healthyTimer = null;
let appRunning = false;

let debounceTimer = null;
let rustPollTimer = null;
let lastAttemptedRustMtimeMs = 0;
let buildQueued = false;
let pendingChangedFiles = new Set();
let watchers = [];
const watchedFileSignatures = new Map();
let cachedRustcTargetLibdir = undefined;

function log(msg) {
  process.stderr.write(`\n[dev-watch] ${msg}\n`);
}

function stripAnsi(s) {
  return s.replace(ANSI_RE, "");
}

function pushLogChunk(chunk, inspectForLegacyTauri = false) {
  const clean = stripAnsi(chunk.toString("utf8"));
  const parts = clean.split(/\r?\n/);
  for (const line of parts) {
    if (!line.trim()) continue;
    logLines.push(line);
    if (logLines.length > MAX_LOG_LINES) {
      logLines.shift();
    }
    if (inspectForLegacyTauri) {
      inspectLegacyLine(line);
    }
  }
}

function inspectLegacyLine(line) {
  if (
    /Running `.*computer-hud-desktop/.test(line) ||
    /Finished `dev` profile/.test(line)
  ) {
    cancelPendingFix();
    if (/Running `.*computer-hud-desktop/.test(line)) {
      markAppHealthy();
    }
    return;
  }

  if (
    /^\s*Compiling\s+/.test(line) ||
    /File .* changed\. Rebuilding application/.test(line)
  ) {
    cancelPendingFix();
    clearHealthyTimer();
    appRunning = false;
    return;
  }

  if (
    /error: could not compile `/.test(line) ||
    /error: failed to compile/.test(line) ||
    /thread '.*' panicked at/.test(line)
  ) {
    clearHealthyTimer();
    appRunning = false;
    scheduleLiveAutoFix("live build/runtime error detected");
  }
}

function clearHealthyTimer() {
  if (healthyTimer) {
    clearTimeout(healthyTimer);
    healthyTimer = null;
  }
}

function markAppHealthy() {
  appRunning = true;
  clearHealthyTimer();
  healthyTimer = setTimeout(() => {
    if (appRunning) {
      fixAttempts = 0;
      backoffSecs = 2;
    }
  }, 15000);
}

function cancelPendingFix() {
  if (pendingFixTimer) {
    clearTimeout(pendingFixTimer);
    pendingFixTimer = null;
  }
}

function scheduleLiveAutoFix(reason, { allowWhileAppRunning = false } = {}) {
  if (!AUTOFIX_ENABLED || stopping || fixerRunning) return;
  if (fixAttempts >= MAX_FIX_ATTEMPTS) return;
  cancelPendingFix();
  pendingFixTimer = setTimeout(async () => {
    pendingFixTimer = null;
    if (stopping || fixerRunning) return;
    if (!allowWhileAppRunning && appRunning) return;
    if (buildChild || buildQueued) return;
    const fixed = await runAutoFix(reason, { allowWhileAppRunning });
    if (fixed && DEBOUNCE_MODE && !stopping) {
      scheduleDebouncedBuild("post-autofix", 500);
    }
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
      if (
        entry.name === "node_modules" ||
        entry.name === "target" ||
        entry.name.startsWith("target-") ||
        entry.name.startsWith(".")
      ) {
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
  const args = [
    "check",
    "-p",
    "computer-hud-desktop",
    "--bins",
    "--message-format=short",
  ];
  if (DEV_DYLIB_ENABLED) {
    args.push("--features", "dev-dylib");
  }
  const res = spawnSync("cargo", args, {
    cwd: ROOT_DIR,
    encoding: "utf8",
    env: { ...process.env, CARGO_TARGET_DIR: "target-check" },
    timeout: 90000,
  });
  const combined = `${res.stdout || ""}\n${res.stderr || ""}`.trim();
  const lines = combined
    .split(/\r?\n/)
    .map(stripAnsi)
    .filter((l) => l.trim().length > 0);
  const timedOut =
    res.error?.code === "ETIMEDOUT" ||
    (res.status === null && Boolean(res.signal));
  const tail = lines.slice(-100).join("\n");
  const hasRealRustError =
    /error(\[E\d+\])?:|could not compile|failed to compile/.test(tail);
  return {
    ok: res.status === 0,
    inconclusive: timedOut || (res.status !== 0 && !hasRealRustError),
    tail,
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
    `- Verify your fix using \`./scripts/cargo-fast.sh desktop-check\` (for Rust errors) or \`pnpm --filter desktop typecheck\` (for TypeScript errors) so you pick an unlocked target dir and reuse the \`dev-dylib\` feature cache.`,
    "- Do NOT run `git commit` or `git push`.",
    "",
    "Recent build/runtime output:",
    "```",
    tailText,
    "```",
  ].join("\n");
}

function runAutoFix(reason, { allowWhileAppRunning = false } = {}) {
  if (!AUTOFIX_ENABLED || stopping || fixerRunning) return Promise.resolve(false);
  if (fixAttempts >= MAX_FIX_ATTEMPTS) {
    log(
      `Reached max auto-fix attempts (${MAX_FIX_ATTEMPTS}); continuing without auto-fix until a clean build succeeds.`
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
      if (stopping || (!allowWhileAppRunning && appRunning)) return false;
      if (!isQuiet) {
        log(
          "Workspace is still actively changing (another agent is mid-edit) — skipping auto-fix to avoid conflicting edits."
        );
        fixAttempts = Math.max(0, fixAttempts - 1);
        return false;
      }

      let tailText = logLines.slice(-140).join("\n");
      const looksLikeRustBuildErr =
        /error(\[E\d+\])?:|could not compile|failed to compile|exited with code 101/.test(
          `${reason}\n${tailText}`
        );
      if (looksLikeRustBuildErr) {
        const fresh = runFreshRustCheck();
        if (fresh.ok) {
          log(
            "Workspace already compiles cleanly after edits settled — skipping auto-fix."
          );
          fixAttempts = Math.max(0, fixAttempts - 1);
          return true;
        }
        if (fresh.inconclusive) {
          log(
            "Fresh Rust check timed out or hit a target lock without compiler errors — skipping auto-fix."
          );
          fixAttempts = Math.max(0, fixAttempts - 1);
          return false;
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
            log(
              `Auto-fix timed out after ${FIX_TIMEOUT_SECS}s; terminating fixer.`
            );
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
        log("Auto-fix finished — scheduling rebuild.");
        return true;
      }
      log(`Auto-fix exited with code ${exitCode}.`);
      return false;
    } finally {
      fixerRunning = false;
    }
  })();
}

function killProcessTree(child, signal = "SIGTERM") {
  if (!child || child.killed) return;
  if (process.platform !== "win32" && typeof child.pid === "number") {
    try {
      process.kill(-child.pid, signal);
      return;
    } catch {
      // Fall back to direct child kill if process group already exited
    }
  }
  try {
    child.kill(signal);
  } catch {
    // ignore
  }
}

const DETACHED_OPT = process.platform !== "win32" ? { detached: true } : {};

function pruneStaleTargetDepsAsync() {
  const pruneScript = path.join(ROOT_DIR, "scripts", "prune-target.sh");
  if (!fs.existsSync(pruneScript)) return;
  try {
    const child = spawn(pruneScript, ["--quiet"], {
      cwd: ROOT_DIR,
      stdio: ["ignore", "pipe", "ignore"],
    });
    child.stdout?.on("data", (chunk) => {
      const text = chunk.toString("utf8").trim();
      if (text) log(text);
    });
    child.on("error", () => {});
    child.unref();
  } catch {
    // Non-fatal background cleanup
  }
}

function getRustcTargetLibdir() {
  if (cachedRustcTargetLibdir !== undefined) return cachedRustcTargetLibdir;
  const res = spawnSync("rustc", ["--print", "target-libdir"], {
    encoding: "utf8",
    timeout: 5000,
  });
  cachedRustcTargetLibdir =
    res.status === 0 ? (res.stdout || "").trim() || null : null;
  return cachedRustcTargetLibdir;
}

function buildRuntimeEnvForApp() {
  const env = { ...process.env };
  const depsDir = path.join(TARGET_DIR, "debug", "deps");
  const sysrootLib = getRustcTargetLibdir();
  const extraDirs = [depsDir, sysrootLib].filter(Boolean);
  if (extraDirs.length === 0) return env;

  if (process.platform === "darwin") {
    const key = "DYLD_FALLBACK_LIBRARY_PATH";
    env[key] = [...extraDirs, env[key]].filter(Boolean).join(":");
  } else if (process.platform === "linux") {
    const key = "LD_LIBRARY_PATH";
    env[key] = [...extraDirs, env[key]].filter(Boolean).join(":");
  } else if (process.platform === "win32") {
    const key = "PATH";
    env[key] = [...extraDirs, env[key]].filter(Boolean).join(";");
  }
  return env;
}

function isSingleHostPortListening(host, port) {
  return new Promise((resolve) => {
    const socket = net.createConnection({ host, port });
    const done = (ok) => {
      socket.removeAllListeners();
      try {
        socket.destroy();
      } catch {
        // ignore
      }
      resolve(ok);
    };
    socket.setTimeout(500);
    socket.once("connect", () => done(true));
    socket.once("timeout", () => done(false));
    socket.once("error", () => done(false));
  });
}

async function isPortListening(host, port) {
  // Vite on macOS binds IPv6 `[::1]` by default when `server.host` is unset,
  // while Linux/Windows or explicit configs may bind IPv4 `127.0.0.1`. Probe both
  // for loopback hosts so startup never stalls waiting on the wrong address family.
  const candidates =
    host === "localhost" || host === "127.0.0.1" || host === "::1"
      ? Array.from(new Set([host, "::1", "127.0.0.1"]))
      : [host];
  const results = await Promise.all(
    candidates.map((h) => isSingleHostPortListening(h, port))
  );
  return results.some(Boolean);
}

async function waitForPort(host, port, timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  while (!stopping && Date.now() < deadline) {
    if (await isPortListening(host, port)) return true;
    await sleep(200);
  }
  return false;
}

async function ensurePersistentVite() {
  if (viteReadyPromise) {
    return viteReadyPromise;
  }
  if (await isPortListening(VITE_HOST, VITE_PORT)) {
    if (!viteChild) {
      log(
        `Reusing existing Vite dev server on http://${VITE_HOST}:${VITE_PORT} (HMR stays hot across Rust rebuilds).`
      );
    }
    return;
  }

  const startPromise = (async () => {
    log(`Starting persistent Vite dev server on http://${VITE_HOST}:${VITE_PORT}...`);
    const child = spawn("pnpm", ["--filter", "desktop", "dev"], {
      cwd: ROOT_DIR,
      stdio: ["ignore", "pipe", "pipe"],
      env: process.env,
      ...DETACHED_OPT,
    });
    viteChild = child;

    child.stdout.on("data", (chunk) => process.stdout.write(chunk));
    child.stderr.on("data", (chunk) => process.stderr.write(chunk));
    child.on("close", (code, signal) => {
      if (viteChild === child) viteChild = null;
      if (!stopping) {
        log(
          `Persistent Vite exited unexpectedly (code=${code ?? "null"}, signal=${signal ?? "null"}); restarting in 2s...`
        );
        setTimeout(() => {
          if (!stopping && !viteChild) {
            ensurePersistentVite().catch((err) =>
              log(`Failed to restart Vite: ${err.message}`)
            );
          }
        }, 2000);
      }
    });
    child.on("error", (err) => {
      log(`Failed to start Vite dev server: ${err.message}`);
    });

    const ready = await waitForPort(VITE_HOST, VITE_PORT, 25000);
    if (ready) {
      log(`Vite dev server ready on http://${VITE_HOST}:${VITE_PORT}.`);
    } else {
      log(
        `Warning: Vite did not open port ${VITE_PORT} within 25s — continuing Rust build anyway.`
      );
    }
  })().finally(() => {
    if (viteReadyPromise === startPromise) {
      viteReadyPromise = null;
    }
  });

  viteReadyPromise = startPromise;
  return startPromise;
}

/**
 * Watches port `VITE_PORT` when `dev-watch` reused an externally-started Vite server
 * (so we have no `viteChild.on("close")` listener). If that external Vite disappears,
 * restart a managed Vite server immediately and bounce the desktop binary so its
 * WebView doesn't stay stuck on a blank `Connection refused` page.
 */
function startViteHealthWatchdog() {
  if (viteHealthTimer) return;
  viteHealthTimer = setInterval(async () => {
    if (stopping || viteChild || viteReadyPromise) return;
    if (await isPortListening(VITE_HOST, VITE_PORT)) return;
    log(
      `External Vite dev server on http://${VITE_HOST}:${VITE_PORT} stopped responding — starting managed Vite...`
    );
    try {
      await ensurePersistentVite();
      if (!stopping && appChild && !buildChild && (await isPortListening(VITE_HOST, VITE_PORT))) {
        log("Reloading desktop binary so WebView reconnects to fresh Vite server...");
        await stopAppGracefully();
        if (!stopping && !buildChild) {
          launchDesktopBinary();
        }
      }
    } catch (err) {
      log(`Failed to recover Vite dev server: ${err.message}`);
    }
  }, 4000);
  viteHealthTimer.unref?.();
}

function isIgnoredRustPath(relPath) {
  if (!relPath) return true;
  const norm = relPath.replace(/\\/g, "/");
  const segments = norm.split("/");
  for (const seg of segments) {
    if (
      seg === "target" ||
      seg.startsWith("target-") ||
      seg === "node_modules" ||
      seg === ".git" ||
      seg === "tests" ||
      seg === "examples" ||
      seg === "benches" ||
      seg === "gen" ||
      seg === ".DS_Store"
    ) {
      return true;
    }
  }
  const base = segments[segments.length - 1] || "";
  if (
    !base ||
    base.startsWith(".") ||
    base.endsWith("~") ||
    base.endsWith(".swp") ||
    base.endsWith(".tmp") ||
    /\.(md|txt|log|wav|mp3|m4a|flac|png|jpg|jpeg|webp|svg)$/i.test(base)
  ) {
    return true;
  }
  return !/\.(rs|toml|lock|m|mm|c|cc|cpp|h|hpp|json)$/i.test(base);
}

function getFileSignature(filePath) {
  try {
    const st = fs.statSync(filePath);
    return `${st.ino}:${st.size}:${st.mtimeMs}`;
  } catch {
    return null;
  }
}

/**
 * Returns true only when `filePath`'s `(ino, size, mtimeMs)` actually changed since
 * last observed. Filters out macOS kqueue metadata/lock-only `fs.watch` noise (e.g.
 * `Cargo.lock` advisory locks or `git` status scans).
 */
function hasFileSignatureChanged(filePath) {
  const nextSig = getFileSignature(filePath);
  const prevSig = watchedFileSignatures.get(filePath);
  if (nextSig !== null && prevSig === nextSig) {
    return false;
  }
  if (nextSig !== null) {
    watchedFileSignatures.set(filePath, nextSig);
  } else {
    watchedFileSignatures.delete(filePath);
  }
  return true;
}

function getBuildOutputSignature() {
  const paths = [DESKTOP_BIN_PATH];
  if (DEV_DYLIB_ENABLED) {
    paths.push(
      path.join(TARGET_DIR, "debug", DEV_DYLIB_NAME),
      path.join(TARGET_DIR, "debug", "deps", DEV_DYLIB_NAME)
    );
  }
  return paths.map((p) => `${p}=${getFileSignature(p) ?? "missing"}`).join("|");
}

function scanNewestRustFile() {
  const dirs = [
    path.join(ROOT_DIR, "crates"),
    path.join(ROOT_DIR, "apps", "desktop", "src-tauri"),
  ];
  let newestMtimeMs = 0;
  let newestRelPath = "";

  function walk(dir) {
    let entries;
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const entry of entries) {
      const full = path.join(dir, entry.name);
      const rel = path.relative(ROOT_DIR, full);
      if (entry.isDirectory()) {
        if (
          entry.name === "node_modules" ||
          entry.name === "target" ||
          entry.name.startsWith("target-") ||
          entry.name === "tests" ||
          entry.name === "examples" ||
          entry.name === "benches" ||
          entry.name === "gen" ||
          entry.name.startsWith(".")
        ) {
          continue;
        }
        walk(full);
      } else if (entry.isFile() && !isIgnoredRustPath(rel)) {
        try {
          const st = fs.statSync(full);
          if (st.mtimeMs > newestMtimeMs) {
            newestMtimeMs = st.mtimeMs;
            newestRelPath = rel;
          }
        } catch {
          // ignore transient races
        }
      }
    }
  }

  for (const d of dirs) walk(d);
  for (const rootFile of ["Cargo.toml", "Cargo.lock"]) {
    const full = path.join(ROOT_DIR, rootFile);
    try {
      const st = fs.statSync(full);
      if (st.mtimeMs > newestMtimeMs) {
        newestMtimeMs = st.mtimeMs;
        newestRelPath = rootFile;
      }
    } catch {
      // ignore
    }
  }
  return { mtimeMs: newestMtimeMs, relPath: newestRelPath };
}

function startRustMtimeFallbackPoller() {
  if (rustPollTimer) clearInterval(rustPollTimer);
  const pollMs = Number.parseInt(process.env.DEV_RUST_POLL_MS || "2500", 10);
  if (!(pollMs > 0)) return;
  rustPollTimer = setInterval(() => {
    if (stopping || buildChild || debounceTimer || fixerRunning) return;
    const newest = scanNewestRustFile();
    if (newest.mtimeMs > lastAttemptedRustMtimeMs) {
      if (newest.relPath) {
        pendingChangedFiles.add(newest.relPath);
        const full = path.join(ROOT_DIR, newest.relPath);
        const sig = getFileSignature(full);
        if (sig !== null) watchedFileSignatures.set(full, sig);
      }
      scheduleDebouncedBuild("mtime poll fallback", 400);
    }
  }, pollMs);
}

function startRustWatchers() {
  const dirsToWatch = [
    path.join(ROOT_DIR, "crates"),
    path.join(ROOT_DIR, "apps", "desktop", "src-tauri"),
  ];

  const onFsChange = (rootDir, filename) => {
    if (stopping || !filename) return;
    const full = path.join(rootDir, filename.toString());
    const relFromRoot = path.relative(ROOT_DIR, full);
    if (isIgnoredRustPath(relFromRoot)) return;
    if (!hasFileSignatureChanged(full)) return;
    pendingChangedFiles.add(relFromRoot);
    scheduleDebouncedBuild("file change");
  };

  for (const dir of dirsToWatch) {
    if (!fs.existsSync(dir)) continue;
    try {
      const w = fs.watch(dir, { recursive: true }, (_event, filename) =>
        onFsChange(dir, filename)
      );
      w.on("error", (err) => log(`Watcher warning (${dir}): ${err.message}`));
      watchers.push(w);
    } catch (err) {
      log(`Recursive fs.watch unavailable for ${dir}: ${err.message}`);
    }
  }

  // Watch the workspace root non-recursively for Cargo.toml / Cargo.lock so atomic
  // renames keep working while signature checks filter out spurious lock/stat events.
  const rootManifests = new Set(["Cargo.toml", "Cargo.lock"]);
  for (const rootFile of rootManifests) {
    const full = path.join(ROOT_DIR, rootFile);
    const sig = getFileSignature(full);
    if (sig !== null) {
      watchedFileSignatures.set(full, sig);
    }
  }
  try {
    const w = fs.watch(ROOT_DIR, { recursive: false }, (_event, filename) => {
      if (stopping || !filename) return;
      const name = filename.toString();
      if (!rootManifests.has(name)) return;
      const full = path.join(ROOT_DIR, name);
      if (!hasFileSignatureChanged(full)) return;
      pendingChangedFiles.add(name);
      scheduleDebouncedBuild("manifest change");
    });
    w.on("error", () => {});
    watchers.push(w);
  } catch {
    // ignore
  }
}

function scheduleDebouncedBuild(reason, customDelayMs = REBUILD_DEBOUNCE_MS) {
  if (stopping) return;
  cancelPendingFix();
  if (buildChild) {
    buildQueued = true;
    return;
  }
  if (debounceTimer) clearTimeout(debounceTimer);
  // Keep `rustPollTimer` alive across builds (its tick already no-ops while
  // `buildChild || debounceTimer || fixerRunning`) so missed macOS `fs.watch`
  // events are always caught after the first rebuild too.
  debounceTimer = setTimeout(() => {
    debounceTimer = null;
    runDebouncedBuild(reason);
  }, customDelayMs);
}

async function stopAppGracefully() {
  const child = appChild;
  if (!child) return;
  appStoppingForSwap = true;
  clearHealthyTimer();
  appRunning = false;

  await new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      if (appChild === child) appChild = null;
      appStoppingForSwap = false;
      resolve();
    };
    const killTimer = setTimeout(() => {
      killProcessTree(child, "SIGKILL");
      finish();
    }, 2500);
    child.once("close", () => {
      clearTimeout(killTimer);
      finish();
    });
    killProcessTree(child, "SIGTERM");
  });
}

function launchDesktopBinary() {
  if (stopping) return;
  if (!fs.existsSync(DESKTOP_BIN_PATH)) {
    log(`Expected desktop binary not found at ${DESKTOP_BIN_PATH}.`);
    return;
  }

  const startTs = Date.now();
  log(`Launching ${path.relative(ROOT_DIR, DESKTOP_BIN_PATH)}...`);
  const child = spawn(DESKTOP_BIN_PATH, [], {
    cwd: DESKTOP_TAURI_DIR,
    stdio: ["ignore", "pipe", "pipe"],
    env: buildRuntimeEnvForApp(),
    ...DETACHED_OPT,
  });
  appChild = child;
  markAppHealthy();

  child.stdout.on("data", (chunk) => {
    process.stdout.write(chunk);
    pushLogChunk(chunk, false);
  });
  child.stderr.on("data", (chunk) => {
    process.stderr.write(chunk);
    pushLogChunk(chunk, false);
    const text = stripAnsi(chunk.toString("utf8"));
    if (/thread '.*' panicked at/.test(text)) {
      scheduleLiveAutoFix("runtime panic detected");
    }
  });

  child.on("close", async (code, signal) => {
    const wasSwap = appStoppingForSwap;
    if (appChild === child) appChild = null;
    clearHealthyTimer();
    appRunning = false;

    if (stopping || wasSwap) return;

    const elapsedSecs = Math.floor((Date.now() - startTs) / 1000);
    if (
      code === 0 ||
      signal === "SIGINT" ||
      signal === "SIGTERM" ||
      code === 130 ||
      code === 143
    ) {
      log(
        `Desktop app exited cleanly (code=${code ?? "null"}, signal=${signal ?? "null"}); keeping watcher alive — save any Rust file or press Ctrl+C to quit.`
      );
      return;
    }

    log(
      `Desktop app exited unexpectedly (code=${code ?? "null"}, signal=${signal ?? "null"}) after ${elapsedSecs}s.`
    );
    if (elapsedSecs >= 15) {
      backoffSecs = 2;
      fixAttempts = 0;
    }

    if (AUTOFIX_ENABLED && !fixerRunning && fixAttempts < MAX_FIX_ATTEMPTS) {
      const fixed = await runAutoFix(`desktop app exited with code ${code}`);
      if (fixed && !stopping) {
        scheduleDebouncedBuild("post-crash autofix", 500);
        return;
      }
    }

    if (stopping || buildChild || appChild) return;
    log(`Relaunching desktop binary in ${backoffSecs}s...`);
    await sleep(backoffSecs * 1000);
    backoffSecs = Math.min(MAX_BACKOFF_SECS, backoffSecs * 2);
    if (!stopping && !buildChild && !appChild) {
      launchDesktopBinary();
    }
  });

  child.on("error", (err) => {
    log(`Failed to launch desktop binary: ${err.message}`);
  });
}

function runDebouncedBuild(reason) {
  if (stopping) return;
  if (buildChild) {
    buildQueued = true;
    return;
  }

  const changed = Array.from(pendingChangedFiles);
  pendingChangedFiles.clear();
  buildQueued = false;
  logLines = [];
  cancelPendingFix();

  const summary =
    changed.length === 0
      ? reason
      : changed.length <= 3
        ? changed.join(", ")
        : `${changed.slice(0, 3).join(", ")} +${changed.length - 3} more`;

  const llmWorkerChanged =
    !fs.existsSync(LLM_WORKER_BIN_PATH) ||
    changed.some((p) => p.replace(/\\/g, "/").startsWith("crates/hud-llm-worker/"));

  const cargoArgs = [
    "build",
    "-p",
    "computer-hud-desktop",
    "--bin",
    "computer-hud-desktop",
  ];
  if (llmWorkerChanged) {
    cargoArgs.push("-p", "hud-llm-worker", "--bin", "computer-hud-llm");
  }
  if (DEV_DYLIB_ENABLED) {
    cargoArgs.push("--features", "computer-hud-desktop/dev-dylib");
  }

  const preBuildOutputSig = getBuildOutputSignature();
  const newestAtStart = scanNewestRustFile();
  if (newestAtStart.mtimeMs > lastAttemptedRustMtimeMs) {
    lastAttemptedRustMtimeMs = newestAtStart.mtimeMs;
  }
  const startTs = Date.now();
  log(
    `Building desktop binary (${summary})${appChild ? " [keeping running HUD alive]" : ""}...`
  );

  const child = spawn("cargo", cargoArgs, {
    cwd: ROOT_DIR,
    stdio: ["ignore", "pipe", "pipe"],
    env: process.env,
    ...DETACHED_OPT,
  });
  buildChild = child;

  child.stdout.on("data", (chunk) => {
    process.stdout.write(chunk);
    pushLogChunk(chunk, false);
  });
  child.stderr.on("data", (chunk) => {
    process.stderr.write(chunk);
    pushLogChunk(chunk, false);
  });

  child.on("close", async (code) => {
    if (buildChild === child) buildChild = null;
    if (stopping) return;

    const secs = ((Date.now() - startTs) / 1000).toFixed(2);
    if (code === 0) {
      cancelPendingFix();
      const postBuildOutputSig = getBuildOutputSignature();
      const artifactsChanged = postBuildOutputSig !== preBuildOutputSig;
      if (appChild && !artifactsChanged) {
        log(
          `Build succeeded in ${secs}s (no binary changes) — keeping running HUD alive.`
        );
      } else {
        log(`Build succeeded in ${secs}s — hot-swapping desktop binary.`);
        await ensurePersistentVite();
        await stopAppGracefully();
        if (!stopping) {
          launchDesktopBinary();
        }
      }
      if (buildQueued && !stopping) {
        buildQueued = false;
        scheduleDebouncedBuild("queued edits", REBUILD_DEBOUNCE_MS);
      }
      return;
    }

    log(
      `Build failed in ${secs}s (exit ${code})${appChild ? " — keeping previous HUD running" : ""}.`
    );

    if (buildQueued) {
      buildQueued = false;
      scheduleDebouncedBuild("follow-up edits", REBUILD_DEBOUNCE_MS);
      return;
    }

    if (AUTOFIX_ENABLED && !fixerRunning && fixAttempts < MAX_FIX_ATTEMPTS) {
      scheduleLiveAutoFix(`cargo build exited with code ${code}`, {
        allowWhileAppRunning: true,
      });
    }
  });

  child.on("error", (err) => {
    if (buildChild === child) buildChild = null;
    log(`Failed to spawn cargo build: ${err.message}`);
  });
}

function shutdown(signal) {
  if (stopping) return;
  stopping = true;
  cancelPendingFix();
  clearHealthyTimer();
  if (debounceTimer) clearTimeout(debounceTimer);
  if (rustPollTimer) {
    clearInterval(rustPollTimer);
    rustPollTimer = null;
  }
  if (viteHealthTimer) {
    clearInterval(viteHealthTimer);
    viteHealthTimer = null;
  }

  for (const w of watchers) {
    try {
      w.close();
    } catch {
      // ignore
    }
  }
  watchers = [];

  for (const child of [currentFixer, buildChild, appChild, viteChild, currentChild]) {
    if (!child) continue;
    killProcessTree(child, signal);
  }
  process.exit(0);
}

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));

async function runLegacyTauriOnce() {
  logLines = [];
  appRunning = false;
  cancelPendingFix();

  const startTs = Date.now();
  const cmd = process.env.DEV_WATCH_CMD ? "bash" : "pnpm";
  const extraFeatureArgs =
    !process.env.DEV_WATCH_CMD &&
    DEV_DYLIB_ENABLED &&
    !PASS_ARGS.includes("--features") &&
    !PASS_ARGS.includes("-f")
      ? ["--features", "dev-dylib"]
      : [];
  const args = process.env.DEV_WATCH_CMD
    ? ["-c", process.env.DEV_WATCH_CMD]
    : ["--filter", "desktop", "tauri", "dev", ...extraFeatureArgs, ...PASS_ARGS];

  return new Promise((resolve) => {
    const child = spawn(cmd, args, {
      cwd: ROOT_DIR,
      stdio: ["inherit", "pipe", "pipe"],
      env: process.env,
    });
    currentChild = child;

    child.stdout.on("data", (chunk) => {
      process.stdout.write(chunk);
      pushLogChunk(chunk, true);
    });
    child.stderr.on("data", (chunk) => {
      process.stderr.write(chunk);
      pushLogChunk(chunk, true);
    });

    child.on("close", (code, signal) => {
      if (currentChild === child) currentChild = null;
      cancelPendingFix();
      clearHealthyTimer();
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

async function runLegacyLoop() {
  while (!stopping) {
    const { code, signal, elapsedSecs } = await runLegacyTauriOnce();
    if (stopping) break;

    if (
      code === 0 ||
      signal === "SIGINT" ||
      signal === "SIGTERM" ||
      code === 130 ||
      code === 143
    ) {
      process.exit(0);
    }

    if (elapsedSecs >= 15) {
      backoffSecs = 2;
      fixAttempts = 0;
    }

    log(`tauri dev exited with code ${code} after ${elapsedSecs}s.`);

    if (AUTOFIX_ENABLED && !fixerRunning && fixAttempts < MAX_FIX_ATTEMPTS) {
      await runAutoFix(`process exited with code ${code}`);
    } else if (!stopping) {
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

async function runDebouncedSupervisor() {
  ensurePersistentVite().catch((err) =>
    log(`Initial Vite startup failed: ${err.message}`)
  );
  startViteHealthWatchdog();
  startRustWatchers();
  startRustMtimeFallbackPoller();
  runDebouncedBuild("startup");
  // Keep process alive until SIGINT/SIGTERM
  await new Promise(() => {});
}

async function main() {
  const fixLabel = AUTOFIX_ENABLED
    ? `auto-fix=${PREFERRED_AGENT} (max=${MAX_FIX_ATTEMPTS})`
    : "auto-fix=off";
  const dylibLabel = DEV_DYLIB_ENABLED ? "dev-dylib=on" : "dev-dylib=off";
  const modeLabel = DEBOUNCE_MODE
    ? `debounced build-before-swap (${REBUILD_DEBOUNCE_MS}ms) + persistent Vite`
    : "legacy tauri dev";
  log(
    `Starting Computer HUD dev supervisor: ${modeLabel} | ${dylibLabel} | ${fixLabel}`
  );
  // Defer stale artifact pruning past initial startup so synchronous stat scans
  // never block Vite/Cargo launch.
  setTimeout(pruneStaleTargetDepsAsync, 5000).unref();

  if (DEBOUNCE_MODE) {
    await runDebouncedSupervisor();
  } else {
    await runLegacyLoop();
  }
}

main();
