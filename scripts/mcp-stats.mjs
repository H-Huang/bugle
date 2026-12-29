#!/usr/bin/env node
/**
 * Persistent MCP Tool Usage & Latency Analyzer.
 *
 * Reads `mcp_tool_events` directly from Bugle's local SQLite `memory.db` and compares
 * observed calls against the registered MCP tools in `crates/agent-bus/src/server.rs`
 * so you can inspect frequency, error rate, p95 latency, payload sizes, clients,
 * daily volume, and 0-call (unused) tools from the terminal.
 *
 * Usage:
 *   pnpm mcp:stats
 *   pnpm mcp:stats --days 7
 *   pnpm mcp:stats --days 90 --json
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const BRAND = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "brand.json"), "utf8"));

function parseArgs(argv) {
  const opts = { days: 30, dbPath: null, json: false };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--json") {
      opts.json = true;
    } else if (arg === "--days" && argv[i + 1]) {
      const parsed = Number.parseInt(argv[++i], 10);
      if (Number.isInteger(parsed)) {
        opts.days = Math.max(1, Math.min(365, parsed));
      }
    } else if (arg === "--db" && argv[i + 1]) {
      opts.dbPath = argv[++i];
    } else if (arg === "-h" || arg === "--help") {
      console.log("Usage: pnpm mcp:stats [--days 30] [--db <memory.db>] [--json]");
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

function extractRegisteredTools() {
  const serverRs = path.join(REPO_ROOT, "crates", "agent-bus", "src", "server.rs");
  if (!fs.existsSync(serverRs)) return [];
  const src = fs.readFileSync(serverRs, "utf8");
  const start = src.indexOf("fn mcp_tool_definitions()");
  const end = src.indexOf("pub fn mcp_registered_tool_names()", start);
  if (start === -1 || end === -1) return [];
  const slice = src.slice(start, end);
  const names = [];
  const re = /"name":\s*"([a-z0-9_]+)"/g;
  let m;
  while ((m = re.exec(slice)) !== null) {
    if (!names.includes(m[1])) names.push(m[1]);
  }
  return names;
}

function queryRows(dbPath, sinceMs) {
  if (!fs.existsSync(dbPath)) return { missingDb: true, rows: [] };
  const sql = `SELECT ts_ms, tool_name, COALESCE(client_name, '') AS client_name, ok, error_code, duration_ms, payload_bytes FROM mcp_tool_events WHERE ts_ms >= ${sinceMs} ORDER BY ts_ms ASC;`;
  try {
    const out = execFileSync("sqlite3", ["-readonly", "-json", dbPath, sql], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    }).trim();
    return { missingDb: false, rows: out ? JSON.parse(out) : [] };
  } catch (err) {
    const stderr = err?.stderr ? String(err.stderr) : String(err);
    if (stderr.includes("no such table: mcp_tool_events")) {
      return { missingDb: false, missingTable: true, rows: [] };
    }
    throw err;
  }
}

function roundTenth(n) {
  return Math.round(Math.max(0, n) * 10) / 10;
}

function computeSummary(rows, days, registeredTools) {
  const byToolMap = new Map();
  const byClientMap = new Map();
  const byDayMap = new Map();
  let errorCalls = 0;
  let slowCalls = 0;
  let totalPayloadBytes = 0;

  for (const r of rows) {
    const ok = Number(r.ok) !== 0;
    const dur = Math.max(0, Number(r.duration_ms) || 0);
    const bytes = Math.max(0, Number(r.payload_bytes) || 0);
    const tsMs = Number(r.ts_ms) || 0;
    const isSlow = dur >= 500;
    if (!ok) errorCalls += 1;
    if (isSlow) slowCalls += 1;
    totalPayloadBytes += bytes;

    let t = byToolMap.get(r.tool_name);
    if (!t) {
      t = {
        toolName: r.tool_name,
        calls: 0,
        errorCalls: 0,
        slowCalls: 0,
        durations: [],
        maxMs: 0,
        totalBytes: 0,
        maxBytes: 0,
        lastUsedMs: tsMs,
      };
      byToolMap.set(r.tool_name, t);
    }
    t.calls += 1;
    if (!ok) t.errorCalls += 1;
    if (isSlow) t.slowCalls += 1;
    t.durations.push(dur);
    if (dur > t.maxMs) t.maxMs = dur;
    t.totalBytes += bytes;
    if (bytes > t.maxBytes) t.maxBytes = bytes;
    if (tsMs > t.lastUsedMs) t.lastUsedMs = tsMs;

    const client = (r.client_name || "").trim() || "unknown";
    let c = byClientMap.get(client);
    if (!c) {
      c = { clientName: client, calls: 0, errorCalls: 0, lastUsedMs: tsMs };
      byClientMap.set(client, c);
    }
    c.calls += 1;
    if (!ok) c.errorCalls += 1;
    if (tsMs > c.lastUsedMs) c.lastUsedMs = tsMs;

    const day = new Date(tsMs).toISOString().slice(0, 10);
    let d = byDayMap.get(day);
    if (!d) {
      d = { day, calls: 0, errorCalls: 0 };
      byDayMap.set(day, d);
    }
    d.calls += 1;
    if (!ok) d.errorCalls += 1;
  }

  const totalCalls = rows.length;
  const byTool = [...byToolMap.values()]
    .map((t) => {
      t.durations.sort((a, b) => a - b);
      const sum = t.durations.reduce((acc, v) => acc + v, 0);
      const p95Idx = Math.ceil(Math.max(0, t.durations.length - 1) * 0.95);
      return {
        toolName: t.toolName,
        calls: t.calls,
        share: totalCalls > 0 ? t.calls / totalCalls : 0,
        errorCalls: t.errorCalls,
        errorRate: t.calls > 0 ? t.errorCalls / t.calls : 0,
        slowCalls: t.slowCalls,
        avgMs: roundTenth(sum / Math.max(1, t.durations.length)),
        p95Ms: roundTenth(t.durations[p95Idx] ?? 0),
        maxMs: roundTenth(t.maxMs),
        avgPayloadBytes: Math.round(t.totalBytes / Math.max(1, t.calls)),
        maxPayloadBytes: t.maxBytes,
        lastUsedMs: t.lastUsedMs,
      };
    })
    .sort((a, b) => b.calls - a.calls || b.lastUsedMs - a.lastUsedMs || a.toolName.localeCompare(b.toolName));

  const usedSet = new Set(byTool.map((t) => t.toolName));
  const unusedTools = registeredTools.filter((name) => !usedSet.has(name)).sort();
  const byClient = [...byClientMap.values()]
    .map((c) => ({ ...c, share: totalCalls > 0 ? c.calls / totalCalls : 0 }))
    .sort((a, b) => b.calls - a.calls || a.clientName.localeCompare(b.clientName));
  const byDay = [...byDayMap.values()].sort((a, b) => a.day.localeCompare(b.day));

  return {
    sinceDays: days,
    totalCalls,
    errorCalls,
    errorRate: totalCalls > 0 ? errorCalls / totalCalls : 0,
    slowCalls,
    totalPayloadBytes,
    uniqueToolsUsed: byTool.length,
    registeredToolCount: registeredTools.length,
    byTool,
    unusedTools,
    byClient,
    byDay,
  };
}

function pad(str, len, right = false) {
  const s = String(str);
  return right ? s.padStart(len) : s.padEnd(len);
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  const dbPath = opts.dbPath || defaultMemoryDbPath();
  const sinceMs = Date.now() - opts.days * 86_400_000;
  const registered = extractRegisteredTools();
  const { missingDb, missingTable, rows } = queryRows(dbPath, sinceMs);
  const summary = computeSummary(rows, opts.days, registered);

  if (opts.json) {
    console.log(JSON.stringify({ dbPath, missingDb: !!missingDb, missingTable: !!missingTable, ...summary }, null, 2));
    return;
  }

  console.log(`\nBugle MCP Tool Usage Analytics (last ${summary.sinceDays}d)`);
  console.log(`DB: ${dbPath}`);
  if (missingDb) {
    console.log("memory.db not found yet.");
    return;
  }
  if (missingTable) {
    console.log("mcp_tool_events table not created yet — restart Bugle once to initialize it.");
    return;
  }

  console.log(
    `Total calls: ${summary.totalCalls} | Errors: ${summary.errorCalls} (${(summary.errorRate * 100).toFixed(1)}%) | Slow (>=500ms): ${summary.slowCalls} | Tools used: ${summary.uniqueToolsUsed}/${summary.registeredToolCount} | Total payload: ${(summary.totalPayloadBytes / 1024).toFixed(1)} KB`
  );

  if (summary.byClient.length > 0) {
    console.log(
      "Clients: " +
        summary.byClient
          .map((c) => `${c.clientName}=${c.calls} (${(c.share * 100).toFixed(0)}%)`)
          .join(", ")
    );
  }

  if (summary.byTool.length > 0) {
    console.log("");
    console.log(
      `${pad("TOOL", 30)} ${pad("CALLS", 6, true)} ${pad("SHARE", 6, true)} ${pad("ERR", 4, true)} ${pad("AVG", 8, true)} ${pad("P95", 8, true)} ${pad("AVG_KB", 8, true)} ${pad("MAX_KB", 8, true)}`
    );
    console.log("-".repeat(86));
    for (const row of summary.byTool) {
      console.log(
        `${pad(row.toolName, 30)} ${pad(row.calls, 6, true)} ${pad(`${(row.share * 100).toFixed(0)}%`, 6, true)} ${pad(row.errorCalls, 4, true)} ${pad(`${row.avgMs.toFixed(1)}ms`, 8, true)} ${pad(`${row.p95Ms.toFixed(1)}ms`, 8, true)} ${pad((row.avgPayloadBytes / 1024).toFixed(1), 8, true)} ${pad((row.maxPayloadBytes / 1024).toFixed(1), 8, true)}`
      );
    }
  } else {
    console.log("\nNo MCP tool calls recorded in this window yet.");
  }

  if (summary.unusedTools.length > 0) {
    console.log(`\nUnused tools (${summary.unusedTools.length}): ${summary.unusedTools.join(", ")}`);
  }

  if (summary.byDay.length > 0) {
    console.log("\nDaily volume:");
    for (const d of summary.byDay.slice(-14)) {
      console.log(`  ${d.day}: ${d.calls} calls${d.errorCalls ? ` (${d.errorCalls} err)` : ""}`);
    }
  }
  console.log("");
}

main();
