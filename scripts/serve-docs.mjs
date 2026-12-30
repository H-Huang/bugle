#!/usr/bin/env node
/**
 * Local dev server for the full Bugle public web presence:
 *   - Landing page (`docs/`) at http://127.0.0.1:4173/bugle/ (with live reload)
 *   - Starlight documentation (`apps/docs/`) proxied at http://127.0.0.1:4173/bugle/guide/ (with Vite HMR)
 *
 * Mirrors the exact GitHub Pages path layout (`https://h-huang.github.io/bugle/` + `/guide/`).
 * Usage: pnpm docs:dev (or PORT=4173 ASTRO_PORT=4321 node ./scripts/serve-docs.mjs)
 */
import http from "node:http";
import net from "node:net";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");
const DOCS_DIR = path.resolve(ROOT_DIR, "docs");
const ASTRO_DIR = path.resolve(ROOT_DIR, "apps/docs");
const ASTRO_SRC_DIR = path.resolve(ASTRO_DIR, "src");
const HOST = "127.0.0.1";
const PORT = Number(process.env.PORT || 4173);
const ASTRO_PORT = Number(process.env.ASTRO_PORT || 4321);
const SITE_PREFIX = "/bugle";
const GUIDE_PREFIX = `${SITE_PREFIX}/guide`;
const PNPM_CMD = process.platform === "win32" ? "pnpm.cmd" : "pnpm";

const ASTRO_ROOT_RESTART_FILES = new Set([
  "astro.config.mjs",
  "astro.config.mts",
  "astro.config.ts",
  "astro.config.js",
  "package.json",
  "tsconfig.json",
]);
const ASTRO_SRC_RESTART_FILES = new Set([
  "content.config.ts",
  "content.config.mjs",
  "content.config.js",
]);
const REPO_ROOT_RESTART_FILES = new Set(["brand.json"]);

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".ico": "image/x-icon",
};

const LIVE_RELOAD_SCRIPT = `
<script>
(() => {
  const es = new EventSource("/__reload");
  es.onmessage = () => window.location.reload();
})();
</script>
</body>`;

/** @type {Set<http.ServerResponse>} */
const clients = new Set();
/** @type {fs.FSWatcher[]} */
const watchers = [];
let reloadTimer = null;

watchers.push(
  fs.watch(DOCS_DIR, { recursive: true }, () => {
    if (reloadTimer) clearTimeout(reloadTimer);
    reloadTimer = setTimeout(() => {
      for (const res of clients) {
        try {
          res.write("data: reload\n\n");
        } catch {
          clients.delete(res);
        }
      }
    }, 60);
  })
);

// Managed Starlight Astro dev server lifecycle:
// - Cleanly respawns on config changes (`astro.config.*`, `brand.json`, `content.config.*`)
//   because Astro's in-process config reload can leave Starlight with stale sidebar state.
// - Automatically respawns with bounded backoff if `astro dev` exits unexpectedly.
/** @type {import("node:child_process").ChildProcess | null} */
let astroChild = null;
let astroStartedAt = 0;
let consecutiveCrashes = 0;
let restartInFlight = false;
let pendingRestartReason = null;
let configRestartTimer = null;
let crashRespawnTimer = null;
let shuttingDown = false;
const intentionalStops = new WeakSet();

function killProcessTree(child, signal) {
  if (!child || !child.pid) return;
  try {
    if (process.platform !== "win32") {
      process.kill(-child.pid, signal);
    } else {
      child.kill(signal);
    }
  } catch {
    try {
      child.kill(signal);
    } catch {
      // Process already exited.
    }
  }
}

function stopAstroChild(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null) {
    return Promise.resolve();
  }
  intentionalStops.add(child);
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(killTimer);
      resolve();
    };
    child.once("exit", finish);
    killProcessTree(child, "SIGTERM");
    const killTimer = setTimeout(() => {
      killProcessTree(child, "SIGKILL");
      finish();
    }, 2500);
    killTimer.unref?.();
  });
}

function spawnAstro() {
  if (shuttingDown) return;
  const child = spawn(
    PNPM_CMD,
    [
      "--filter",
      "@bugle/docs",
      "exec",
      "astro",
      "dev",
      "--host",
      HOST,
      "--port",
      String(ASTRO_PORT),
    ],
    {
      cwd: ROOT_DIR,
      stdio: "inherit",
      detached: process.platform !== "win32",
      env: {
        ...process.env,
        NODE_ENV: "development",
        ASTRO_TELEMETRY_DISABLED: "1",
      },
    }
  );
  astroChild = child;
  astroStartedAt = Date.now();

  child.on("exit", (code, signal) => {
    if (astroChild === child) {
      astroChild = null;
    }
    if (shuttingDown || intentionalStops.has(child)) {
      return;
    }
    const uptimeMs = Date.now() - astroStartedAt;
    if (uptimeMs >= 15_000) {
      consecutiveCrashes = 0;
    }
    consecutiveCrashes += 1;
    const delayMs = Math.min(10_000, 1000 * 2 ** (consecutiveCrashes - 1));
    console.error(
      `[docs:dev] Starlight dev server exited unexpectedly (code=${code}, signal=${signal}). Restarting in ${delayMs}ms...`
    );
    if (crashRespawnTimer) clearTimeout(crashRespawnTimer);
    crashRespawnTimer = setTimeout(() => {
      crashRespawnTimer = null;
      if (!shuttingDown && !restartInFlight && !astroChild) {
        spawnAstro();
      }
    }, delayMs);
  });
}

async function restartAstro(reason) {
  if (shuttingDown) return;
  if (restartInFlight) {
    pendingRestartReason = reason;
    return;
  }
  restartInFlight = true;
  if (crashRespawnTimer) {
    clearTimeout(crashRespawnTimer);
    crashRespawnTimer = null;
  }
  try {
    console.log(`[docs:dev] Restarting Starlight dev server (${reason})...`);
    await stopAstroChild(astroChild);
    consecutiveCrashes = 0;
    if (!shuttingDown) {
      spawnAstro();
    }
  } finally {
    restartInFlight = false;
    if (pendingRestartReason && !shuttingDown) {
      const nextReason = pendingRestartReason;
      pendingRestartReason = null;
      void restartAstro(nextReason);
    }
  }
}

function scheduleConfigRestart(fileLabel) {
  if (shuttingDown) return;
  if (configRestartTimer) clearTimeout(configRestartTimer);
  configRestartTimer = setTimeout(() => {
    configRestartTimer = null;
    void restartAstro(`${fileLabel} changed`);
  }, 250);
}

function watchFilesInDir(dirPath, fileSet, prefixLabel) {
  if (!fs.existsSync(dirPath)) return;
  // Watch the parent directory (not individual files) so atomic rename-saves
  // from editors or `git checkout` don't break the watcher on inode swap.
  watchers.push(
    fs.watch(dirPath, (_eventType, filename) => {
      if (!filename) return;
      const name = String(filename);
      if (fileSet.has(name)) {
        scheduleConfigRestart(`${prefixLabel}${name}`);
      }
    })
  );
}

watchFilesInDir(ASTRO_DIR, ASTRO_ROOT_RESTART_FILES, "apps/docs/");
watchFilesInDir(ASTRO_SRC_DIR, ASTRO_SRC_RESTART_FILES, "apps/docs/src/");
watchFilesInDir(ROOT_DIR, REPO_ROOT_RESTART_FILES, "");

spawnAstro();

function isGuidePath(urlPath) {
  return (
    urlPath === GUIDE_PREFIX ||
    urlPath.startsWith(`${GUIDE_PREFIX}/`) ||
    urlPath.startsWith("/@") ||
    urlPath.startsWith("/node_modules/") ||
    urlPath.startsWith("/src/") ||
    urlPath.startsWith("/_astro/") ||
    urlPath.startsWith("/__astro_")
  );
}

function proxyHttpToAstro(req, res) {
  const upstream = http.request(
    {
      hostname: HOST,
      port: ASTRO_PORT,
      path: req.url || `${GUIDE_PREFIX}/`,
      method: req.method,
      headers: {
        ...req.headers,
        host: `${HOST}:${ASTRO_PORT}`,
      },
    },
    (upRes) => {
      res.writeHead(upRes.statusCode || 502, upRes.headers);
      upRes.pipe(res);
    }
  );
  upstream.on("error", () => {
    if (!res.headersSent) {
      res.writeHead(503, { "Content-Type": "text/html; charset=utf-8" });
      res.end(
        `<!doctype html><meta http-equiv="refresh" content="1"><body style="background:#050810;color:#e2e8f0;font-family:system-ui;padding:2rem">Starting Starlight docs server… refreshing in 1s.</body>`
      );
    }
  });
  req.pipe(upstream);
}

const server = http.createServer((req, res) => {
  const rawUrl = req.url || "/";
  const urlPath = rawUrl.split("?")[0];

  if (urlPath === "/__reload") {
    res.writeHead(200, {
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache",
      Connection: "keep-alive",
    });
    res.write(": connected\n\n");
    clients.add(res);
    req.on("close", () => clients.delete(res));
    return;
  }

  // Redirect bare root or `/guide` to the GitHub Pages-matching `/bugle/` prefix.
  if (urlPath === "/" || urlPath === SITE_PREFIX) {
    res.writeHead(302, { Location: `${SITE_PREFIX}/` });
    res.end();
    return;
  }
  if (urlPath === "/guide" || urlPath.startsWith("/guide/")) {
    const suffix = rawUrl.slice("/guide".length);
    res.writeHead(302, { Location: `${GUIDE_PREFIX}${suffix || "/"}` });
    res.end();
    return;
  }

  // Proxy Starlight docs (`/bugle/guide/*`) to Astro dev server.
  if (isGuidePath(urlPath)) {
    proxyHttpToAstro(req, res);
    return;
  }

  // Serve static landing page files from `docs/` under `/bugle/*`.
  const stripped = urlPath.startsWith(`${SITE_PREFIX}/`)
    ? urlPath.slice(`${SITE_PREFIX}/`.length)
    : urlPath.replace(/^\/+/, "");
  const relPath = stripped === "" ? "index.html" : stripped;
  const filePath = path.resolve(DOCS_DIR, relPath);

  if (!filePath.startsWith(DOCS_DIR + path.sep) && filePath !== DOCS_DIR) {
    res.writeHead(403);
    res.end("Forbidden");
    return;
  }

  let target = filePath;
  if (fs.existsSync(target) && fs.statSync(target).isDirectory()) {
    target = path.join(target, "index.html");
  }

  if (!fs.existsSync(target) || !fs.statSync(target).isFile()) {
    res.writeHead(404);
    res.end("Not Found");
    return;
  }

  const ext = path.extname(target).toLowerCase();
  const mime = MIME_TYPES[ext] || "application/octet-stream";
  res.writeHead(200, { "Content-Type": mime, "Cache-Control": "no-store" });

  if (ext === ".html") {
    const html = fs.readFileSync(target, "utf8");
    res.end(html.replace("</body>", LIVE_RELOAD_SCRIPT));
  } else {
    fs.createReadStream(target).pipe(res);
  }
});

// Forward WebSocket upgrades (Vite HMR) to Astro dev server.
server.on("upgrade", (req, socket, head) => {
  const upstream = net.connect(ASTRO_PORT, HOST, () => {
    const headerLines = [
      `${req.method} ${req.url} HTTP/${req.httpVersion}`,
      ...Object.entries(req.headers).map(([k, v]) =>
        k.toLowerCase() === "host" ? `Host: ${HOST}:${ASTRO_PORT}` : `${k}: ${v}`
      ),
      "",
      "",
    ];
    upstream.write(headerLines.join("\r\n"));
    if (head.length > 0) upstream.write(head);
    upstream.pipe(socket);
    socket.pipe(upstream);
  });
  upstream.on("error", () => socket.destroy());
  socket.on("error", () => upstream.destroy());
});

function shutdown() {
  if (shuttingDown) return;
  shuttingDown = true;
  if (reloadTimer) clearTimeout(reloadTimer);
  if (configRestartTimer) clearTimeout(configRestartTimer);
  if (crashRespawnTimer) clearTimeout(crashRespawnTimer);
  for (const w of watchers) {
    try {
      w.close();
    } catch {
      // ignore
    }
  }
  for (const res of clients) {
    try {
      res.end();
    } catch {
      // ignore
    }
  }
  server.close();
  if (astroChild) {
    intentionalStops.add(astroChild);
    killProcessTree(astroChild, "SIGTERM");
  }
  process.exit(0);
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);

server.listen(PORT, HOST, () => {
  console.log(
    `Bugle landing page: http://${HOST}:${PORT}${SITE_PREFIX}/`
  );
  console.log(
    `Bugle docs (Astro): http://${HOST}:${PORT}${GUIDE_PREFIX}/`
  );
  console.log(`Watching ${DOCS_DIR} + apps/docs/ (Ctrl+C to stop both)`);
});
