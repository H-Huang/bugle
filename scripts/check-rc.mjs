#!/usr/bin/env node
/**
 * Release Candidate (RC) & Last-Known-Good (LKG) Commit Evaluator.
 *
 * Combines:
 *   1. Tier 1 (Objective CI Gate): Successful `ci.yml` GitHub Actions runs on `main`
 *      (queried via `gh run list`, keeping git tags strictly for `v*` releases).
 *   2. Tier 2 (Local Dogfooding Telemetry from `memory.db`):
 *      - Utterance soak count on each `git_head`
 *      - Baseline-relative auto-friction regression check (compares commit rate
 *        against your own 30-day rolling baseline so personal typing habits cancel out)
 *      - Manual `dev_flags` veto (explicit flags block RC promotion; zero flags required)
 *
 * Usage:
 *   pnpm rc:check
 *   pnpm rc:check --fetch --limit 25 --min-utterances 15
 *   pnpm rc:check --json
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BRAND = JSON.parse(
  fs.readFileSync(path.resolve(__dirname, "..", "brand.json"), "utf8")
);

function parseBoundedInt(raw, fallback, min, max = Number.POSITIVE_INFINITY) {
  const n = Number.parseInt(raw, 10);
  if (!Number.isInteger(n) || Number.isNaN(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function parseArgs(argv) {
  const opts = {
    fetch: false,
    limit: 20,
    minUtterances: 15,
    baselineDays: 30,
    dbPath: null,
    ref: "HEAD",
    json: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--fetch") {
      opts.fetch = true;
    } else if (arg === "--json") {
      opts.json = true;
    } else if (arg === "--limit" && argv[i + 1]) {
      opts.limit = parseBoundedInt(argv[++i], 20, 1, 100);
    } else if (arg === "--min-utterances" && argv[i + 1]) {
      opts.minUtterances = parseBoundedInt(argv[++i], 15, 0);
    } else if (arg === "--baseline-days" && argv[i + 1]) {
      opts.baselineDays = parseBoundedInt(argv[++i], 30, 1);
    } else if (arg === "--ref" && argv[i + 1]) {
      opts.ref = argv[++i];
    } else if (arg === "--db" && argv[i + 1]) {
      opts.dbPath = argv[++i];
    } else if (arg === "-h" || arg === "--help") {
      console.log(
        "Usage: pnpm rc:check [--fetch] [--ref HEAD] [--limit 20] [--min-utterances 15] [--baseline-days 30] [--db <memory.db>] [--json]"
      );
      process.exit(0);
    }
  }
  return opts;
}

function memoryDbPathForSlug(slug) {
  const home = os.homedir();
  if (process.platform === "darwin") {
    return path.join(home, "Library", "Application Support", slug, "dashcam", "memory.db");
  }
  if (process.platform === "win32") {
    const appData = process.env.LOCALAPPDATA || process.env.APPDATA || home;
    return path.join(appData, slug, "dashcam", "memory.db");
  }
  const xdg = process.env.XDG_DATA_HOME || path.join(home, ".local", "share");
  return path.join(xdg, slug, "dashcam", "memory.db");
}

function defaultMemoryDbPath() {
  const slugs = [BRAND.slug, ...(BRAND.legacySlugs || [])];
  for (const slug of slugs) {
    const candidate = memoryDbPathForSlug(slug);
    if (fs.existsSync(candidate)) return candidate;
  }
  return memoryDbPathForSlug(BRAND.slug);
}

function git(args) {
  return execFileSync("git", args, {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  }).trim();
}

function querySqliteJson(dbPath, sql) {
  if (!fs.existsSync(dbPath)) return null;
  try {
    const raw = execFileSync(
      "sqlite3",
      ["-readonly", "-json", "-cmd", ".timeout 5000", dbPath, sql],
      {
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      }
    ).trim();
    if (!raw) return [];
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

function loadCiGreenRuns(limit) {
  const byFullSha = new Map();
  let latestGreenSha = null;
  let available = false;
  try {
    const fetchLimit = Math.max(limit * 2, 30);
    const raw = execFileSync(
      "gh",
      [
        "run",
        "list",
        "--workflow",
        "ci.yml",
        "--branch",
        "main",
        "--status",
        "success",
        "--limit",
        String(fetchLimit),
        "--json",
        "headSha,url,createdAt",
      ],
      {
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      }
    ).trim();
    available = true;
    const runs = raw ? JSON.parse(raw) : [];
    for (const run of runs) {
      if (!run?.headSha) continue;
      if (!latestGreenSha) latestGreenSha = run.headSha;
      if (!byFullSha.has(run.headSha)) {
        byFullSha.set(run.headSha, run.url || "ci.yml");
      }
    }
  } catch {
    // Offline or `gh` CLI unavailable/unauthenticated; fall back to local telemetry only.
  }
  return { available, byFullSha, latestGreenSha };
}

function loadRecentCommits(limit, ref = "HEAD") {
  const raw = git([
    "log",
    `-${limit}`,
    "--format=%H\t%h\t%cs\t%s",
    ref,
  ]);
  return raw
    .split(/\r?\n/)
    .filter(Boolean)
    .map((line) => {
      const [fullSha, shortSha, date, ...subjParts] = line.split("\t");
      return {
        fullSha,
        shortSha,
        date,
        subject: subjParts.join("\t"),
      };
    });
}

function loadTelemetryByCommit(dbPath, baselineDays) {
  const sinceMs = Date.now() - baselineDays * 24 * 60 * 60 * 1000;
  const baselineRows = querySqliteJson(
    dbPath,
    `SELECT
       (SELECT COUNT(*) FROM dev_utterances WHERE ts_ms >= ${sinceMs}) AS utterances,
       (SELECT COUNT(*) FROM dev_friction_signals WHERE ts_ms >= ${sinceMs} AND status != 'ignored') AS signals;`
  );
  if (!baselineRows) {
    return { available: false, baselineRate: 0, baselineUtterances: 0, byShortSha: new Map() };
  }

  const baseUtt = Number(baselineRows[0]?.utterances || 0);
  const baseSig = Number(baselineRows[0]?.signals || 0);
  const baselineRate = baseUtt > 0 ? baseSig / baseUtt : 0;

  const uttRows = querySqliteJson(
    dbPath,
    `SELECT LOWER(SUBSTR(TRIM(git_head), 1, 7)) AS sha7, COUNT(*) AS utterances
     FROM dev_utterances
     WHERE git_head IS NOT NULL AND TRIM(git_head) != ''
     GROUP BY sha7;`
  );

  const sigRows = querySqliteJson(
    dbPath,
    `SELECT LOWER(SUBSTR(TRIM(git_head), 1, 7)) AS sha7,
            COUNT(*) AS signals,
            SUM(CASE WHEN trigger = 'auto_heavy_backspace' THEN 1 ELSE 0 END) AS heavy_backspaces,
            SUM(CASE WHEN trigger = 'auto_missed_submit' THEN 1 ELSE 0 END) AS missed_submits
     FROM dev_friction_signals
     WHERE git_head IS NOT NULL AND TRIM(git_head) != '' AND status != 'ignored'
     GROUP BY sha7;`
  );

  const flagRows = querySqliteJson(
    dbPath,
    `SELECT LOWER(SUBSTR(TRIM(git_head), 1, 7)) AS sha7, COUNT(*) AS flags
     FROM dev_flags
     WHERE git_head IS NOT NULL
       AND TRIM(git_head) != ''
       AND status NOT IN ('positive', 'ignored', 'resolved')
       AND trigger != 'card_feedback_good'
     GROUP BY sha7;`
  );

  // Gracefully support older memory.db files that predate dev_crashes, while still failing closed
  // on SQLITE_BUSY / read failures when the table exists.
  const crashTableCheck = querySqliteJson(
    dbPath,
    `SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'dev_crashes';`
  );
  const crashRows =
    crashTableCheck === null
      ? null
      : crashTableCheck.length > 0
        ? querySqliteJson(
            dbPath,
            `SELECT LOWER(SUBSTR(TRIM(git_head), 1, 7)) AS sha7, COUNT(*) AS crashes
             FROM dev_crashes
             WHERE git_head IS NOT NULL
               AND TRIM(git_head) != ''
               AND status != 'ignored'
             GROUP BY sha7;`
          )
        : [];

  // Fail closed on any partial SQLite read error (e.g. SQLITE_BUSY) so flagged, crashed, or regressed
  // commits are never silently promoted as RC_READY with zeroed flags/signals/crashes.
  if (!uttRows || !sigRows || !flagRows || !crashRows) {
    console.error(
      `[rc:check] Warning: partial SQLite telemetry read failure at ${dbPath}; withholding local telemetry verdict.`
    );
    return { available: false, baselineRate: 0, baselineUtterances: 0, byShortSha: new Map() };
  }

  const byShortSha = new Map();
  const ensure = (sha7) => {
    let entry = byShortSha.get(sha7);
    if (!entry) {
      entry = {
        utterances: 0,
        signals: 0,
        heavyBackspaces: 0,
        missedSubmits: 0,
        manualFlags: 0,
        crashes: 0,
      };
      byShortSha.set(sha7, entry);
    }
    return entry;
  };

  for (const r of uttRows) {
    if (r.sha7) ensure(r.sha7).utterances = Number(r.utterances || 0);
  }
  for (const r of sigRows) {
    if (!r.sha7) continue;
    const e = ensure(r.sha7);
    e.signals = Number(r.signals || 0);
    e.heavyBackspaces = Number(r.heavy_backspaces || 0);
    e.missedSubmits = Number(r.missed_submits || 0);
  }
  for (const r of flagRows) {
    if (r.sha7) ensure(r.sha7).manualFlags = Number(r.flags || 0);
  }
  for (const r of crashRows) {
    if (r.sha7) ensure(r.sha7).crashes = Number(r.crashes || 0);
  }

  return { available: true, baselineRate, baselineUtterances: baseUtt, byShortSha };
}

function evaluateCommit(commit, ciRuns, telemetry, opts) {
  const sha7 = commit.fullSha.slice(0, 7).toLowerCase();
  const ciRunUrl = ciRuns.byFullSha.get(commit.fullSha) || null;
  const ciGreen = Boolean(ciRunUrl);
  const stats = telemetry.byShortSha.get(sha7) || {
    utterances: 0,
    signals: 0,
    heavyBackspaces: 0,
    missedSubmits: 0,
    manualFlags: 0,
    crashes: 0,
  };
  const frictionRate = stats.utterances > 0 ? stats.signals / stats.utterances : null;
  const regressionThreshold = Math.max(0.1, telemetry.baselineRate * 2.0);
  const frictionSpike =
    stats.utterances >= opts.minUtterances &&
    frictionRate !== null &&
    frictionRate >= regressionThreshold;
  const hasSoak = telemetry.available && stats.utterances >= opts.minUtterances;
  const flagged = stats.manualFlags > 0;
  const crashed = stats.crashes > 0;

  let status = "UNVERIFIED";
  if (crashed) {
    status = "CRASH_VETO";
  } else if (flagged) {
    status = "FLAGGED";
  } else if (frictionSpike) {
    status = "FRICTION_SPIKE";
  } else if (ciGreen && hasSoak) {
    status = "RC_READY";
  } else if (ciGreen) {
    status = "CI_GREEN";
  }

  return {
    fullSha: commit.fullSha,
    shortSha: commit.shortSha,
    date: commit.date,
    subject: commit.subject,
    ciGreen,
    ciRunUrl,
    utterances: stats.utterances,
    signals: stats.signals,
    heavyBackspaces: stats.heavyBackspaces,
    missedSubmits: stats.missedSubmits,
    frictionRate,
    manualFlags: stats.manualFlags,
    crashes: stats.crashes,
    status,
  };
}

function formatPct(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return "   - ";
  return `${(val * 100).toFixed(1).padStart(4)}%`;
}

function clip(str, max) {
  return str.length <= max ? str : `${str.slice(0, max - 1)}…`;
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.fetch) {
    try {
      git(["fetch", "origin", "main"]);
    } catch (err) {
      console.error(`[rc:check] Warning: git fetch origin main failed: ${err.message}`);
    }
  }

  const dbPath = opts.dbPath || defaultMemoryDbPath();
  const ciRuns = loadCiGreenRuns(opts.limit);
  const commits = loadRecentCommits(opts.limit, opts.ref);
  const telemetry = loadTelemetryByCommit(dbPath, opts.baselineDays);
  const evaluated = commits.map((c) => evaluateCommit(c, ciRuns, telemetry, opts));

  const bestRcReady = evaluated.find((e) => e.status === "RC_READY") || null;
  const bestCiGreen =
    evaluated.find(
      (e) =>
        e.ciGreen &&
        e.status !== "CRASH_VETO" &&
        e.status !== "FLAGGED" &&
        e.status !== "FRICTION_SPIKE"
    ) || null;

  if (opts.json) {
    console.log(
      JSON.stringify(
        {
          dbPath,
          telemetryAvailable: telemetry.available,
          baselineDays: opts.baselineDays,
          baselineUtterances: telemetry.baselineUtterances,
          baselineFrictionRate: telemetry.baselineRate,
          ciAvailable: ciRuns.available,
          latestCiGreenSha: ciRuns.latestGreenSha,
          recommendedRc: bestRcReady || bestCiGreen,
          commits: evaluated,
        },
        null,
        2
      )
    );
    return;
  }

  console.log(`${BRAND.name} — Release Candidate & LKG Health Report`);
  console.log("─────────────────────────────────────────────────────────────────────────────────────────");
  if (telemetry.available) {
    const spikeFloor = Math.max(0.1, telemetry.baselineRate * 2.0);
    console.log(
      `Local baseline (${opts.baselineDays}d): ${telemetry.baselineUtterances} utterances | avg auto-friction ${(telemetry.baselineRate * 100).toFixed(1)}% (spike alarm >= ${(spikeFloor * 100).toFixed(1)}% with >= ${opts.minUtterances} utt)`
    );
  } else {
    console.log(`Local telemetry: memory.db not readable at ${dbPath} (showing GitHub Actions CI status only)`);
  }
  console.log(
    `Latest CI-green main: ${
      ciRuns.latestGreenSha
        ? ciRuns.latestGreenSha.slice(0, 7)
        : ciRuns.available
          ? "(no successful ci.yml runs found on main)"
          : "(unavailable — install/authenticate GitHub CLI `gh` to query ci.yml runs)"
    }`
  );
  console.log("");

  console.log(
    "SHA     | Date       | CI OK  |  Utt | Frict | Flags | Crash | Status         | Commit"
  );
  console.log(
    "────────┼────────────┼────────┼──────┼───────┼───────┼───────┼────────────────┼──────────────────────────────"
  );
  for (const row of evaluated) {
    const ciCell = row.ciGreen ? "  yes " : "   -  ";
    const uttCell = String(row.utterances).padStart(4);
    const flagCell = String(row.manualFlags).padStart(5);
    const crashCell = String(row.crashes).padStart(5);
    const statusCell = row.status.padEnd(14);
    console.log(
      `${row.shortSha} | ${row.date} | ${ciCell} | ${uttCell} | ${formatPct(row.frictionRate)} | ${flagCell} | ${crashCell} | ${statusCell} | ${clip(row.subject, 44)}`
    );
  }

  console.log("");
  if (bestRcReady) {
    console.log(
      `Recommended RC (CI green + dogfooded): ${bestRcReady.shortSha} — "${bestRcReady.subject}"`
    );
    console.log(
      `  To promote: pnpm release:bump <X.Y.Z-rc.1> && git commit -am "release: v<X.Y.Z-rc.1>" && git tag v<X.Y.Z-rc.1> && git push origin main --tags`
    );
  } else if (bestCiGreen) {
    console.log(
      `Latest CI-green candidate (needs >= ${opts.minUtterances} local utterances for full soak): ${bestCiGreen.shortSha} — "${bestCiGreen.subject}"`
    );
  } else if (ciRuns.latestGreenSha) {
    console.log(
      `Latest CI-green main (${ciRuns.latestGreenSha.slice(0, 7)}) is older than the last ${opts.limit} commits on ${opts.ref}. Re-run with a larger --limit.`
    );
  } else {
    console.log(
      "No CI-green commits found on main yet (ensure `gh` CLI is authenticated and `ci.yml` has passed on main)."
    );
  }
}

main();
