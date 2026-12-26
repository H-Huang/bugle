#!/usr/bin/env node
/**
 * Local dev server for the full Computer HUD public web presence:
 *   - Landing page (`docs/`) at http://127.0.0.1:4173/computer-hud/ (with live reload)
 *   - Starlight documentation (`apps/docs/`) proxied at http://127.0.0.1:4173/computer-hud/guide/ (with Vite HMR)
 *
 * Mirrors the exact GitHub Pages path layout (`https://h-huang.github.io/computer-hud/` + `/guide/`).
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
const HOST = "127.0.0.1";
const PORT = Number(process.env.PORT || 4173);
const ASTRO_PORT = Number(process.env.ASTRO_PORT || 4321);
const SITE_PREFIX = "/computer-hud";
const GUIDE_PREFIX = `${SITE_PREFIX}/guide`;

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
let reloadTimer = null;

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
});

// Spawn Starlight Astro dev server alongside the static landing page.
const astroChild = spawn(
  "pnpm",
  [
    "--filter",
    "@computer-hud/docs",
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
    env: { ...process.env, ASTRO_TELEMETRY_DISABLED: "1" },
  }
);

astroChild.on("exit", (code, signal) => {
  if (!shuttingDown && code !== 0) {
    console.error(
      `[docs:dev] Starlight dev server exited unexpectedly (code=${code}, signal=${signal})`
    );
  }
});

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

  // Redirect bare root or `/guide` to the GitHub Pages-matching `/computer-hud/` prefix.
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

  // Proxy Starlight docs (`/computer-hud/guide/*`) to Astro dev server.
  if (isGuidePath(urlPath)) {
    proxyHttpToAstro(req, res);
    return;
  }

  // Serve static landing page files from `docs/` under `/computer-hud/*`.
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

let shuttingDown = false;
function shutdown() {
  if (shuttingDown) return;
  shuttingDown = true;
  for (const res of clients) {
    try {
      res.end();
    } catch {
      // ignore
    }
  }
  server.close();
  if (!astroChild.killed) {
    astroChild.kill("SIGTERM");
  }
  process.exit(0);
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);

server.listen(PORT, HOST, () => {
  console.log(
    `Computer HUD landing page: http://${HOST}:${PORT}${SITE_PREFIX}/`
  );
  console.log(
    `Computer HUD docs (Astro): http://${HOST}:${PORT}${GUIDE_PREFIX}/`
  );
  console.log(`Watching ${DOCS_DIR} + apps/docs/ (Ctrl+C to stop both)`);
});
