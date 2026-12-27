#!/usr/bin/env node
/**
 * Share a pure, read-only static build of the Computer HUD landing page +
 * Starlight docs via a temporary Cloudflare Quick Tunnel (`trycloudflare.com`).
 *
 * Security & isolation:
 * - Never exposes Astro/Vite's dev server, HMR WebSockets, `/@fs`, or `/__reload`.
 * - Builds `apps/docs/dist/` (skip with `--skip-build`) and serves ONLY static
 *   files strictly contained inside `docs/` and `apps/docs/dist/` over GET/HEAD.
 * - Binds an ephemeral `127.0.0.1:0` port so it never conflicts with `pnpm docs:dev`.
 *
 * Usage:
 *   pnpm docs:share
 *   pnpm docs:share -- --skip-build
 */
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { Tunnel, bin as managedBin, install, use } from "cloudflared";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");
const DOCS_DIR = fs.realpathSync(path.resolve(ROOT_DIR, "docs"));
const GUIDE_DIST_PATH = path.resolve(ROOT_DIR, "apps/docs/dist");
const HOST = "127.0.0.1";
const SITE_PREFIX = "/computer-hud";
const GUIDE_PREFIX = `${SITE_PREFIX}/guide`;

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".xml": "application/xml; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".ico": "image/x-icon",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
  ".pf_fragment": "application/octet-stream",
  ".pf_index": "application/octet-stream",
  ".pf_meta": "application/octet-stream",
  ".pagefind": "application/octet-stream",
  ".wasm": "application/wasm",
};

function findSystemCloudflared() {
  const cmd = process.platform === "win32" ? "where" : "which";
  const res = spawnSync(cmd, ["cloudflared"], { encoding: "utf8" });
  if (res.status === 0 && res.stdout) {
    const first = res.stdout.trim().split(/\r?\n/)[0];
    if (first && fs.existsSync(first)) return first;
  }
  return null;
}

async function ensureCloudflaredBinary() {
  if (process.env.CLOUDFLARED_BIN && fs.existsSync(process.env.CLOUDFLARED_BIN)) {
    use(process.env.CLOUDFLARED_BIN);
    return process.env.CLOUDFLARED_BIN;
  }

  const systemBin = findSystemCloudflared();
  if (systemBin) {
    use(systemBin);
    return systemBin;
  }

  if (!fs.existsSync(managedBin)) {
    console.log(
      "[docs:share] Downloading cloudflared binary (dev-only, cached in node_modules)..."
    );
    await install(managedBin);
  }
  return managedBin;
}

function buildDocsIfNeeded(skipBuild) {
  if (skipBuild && fs.existsSync(path.join(GUIDE_DIST_PATH, "index.html"))) {
    console.log("[docs:share] Reusing existing static build in apps/docs/dist/");
    return;
  }
  console.log("[docs:share] Building static Starlight docs (apps/docs/dist/)...");
  const pnpmCmd = process.platform === "win32" ? "pnpm.cmd" : "pnpm";
  const res = spawnSync(pnpmCmd, ["--filter", "@computer-hud/docs", "build"], {
    cwd: ROOT_DIR,
    stdio: "inherit",
  });
  if (res.status !== 0) {
    throw new Error(`Docs build failed with exit code ${res.status ?? 1}`);
  }
}

/**
 * Safely resolve a request subpath inside `rootRealDir`, rejecting traversal
 * and symlinks escaping `rootRealDir`.
 */
function resolveContainedFile(rootRealDir, rawSubpath) {
  let decoded;
  try {
    decoded = decodeURIComponent(rawSubpath);
  } catch {
    return null;
  }
  if (decoded.includes("\0")) return null;

  const rel = decoded.replace(/^\/+/, "");
  const candidate = path.resolve(rootRealDir, rel === "" ? "index.html" : rel);
  if (candidate !== rootRealDir && !candidate.startsWith(rootRealDir + path.sep)) {
    return null;
  }

  let target = candidate;
  if (fs.existsSync(target) && fs.statSync(target).isDirectory()) {
    target = path.join(target, "index.html");
  } else if (!fs.existsSync(target) && fs.existsSync(`${target}.html`)) {
    target = `${target}.html`;
  }

  if (!fs.existsSync(target) || !fs.statSync(target).isFile()) {
    return null;
  }

  const realTarget = fs.realpathSync(target);
  if (realTarget !== rootRealDir && !realTarget.startsWith(rootRealDir + path.sep)) {
    return null;
  }
  return realTarget;
}

function createStaticShareServer(guideDistRealDir) {
  return http.createServer((req, res) => {
    const method = req.method || "GET";
    if (method !== "GET" && method !== "HEAD") {
      res.writeHead(405, { Allow: "GET, HEAD" });
      res.end("Method Not Allowed");
      return;
    }

    const rawUrl = req.url || "/";
    const urlPath = rawUrl.split("?")[0];

    // Redirect root / bare prefixes to match GitHub Pages paths.
    if (urlPath === "/" || urlPath === SITE_PREFIX) {
      res.writeHead(302, { Location: `${SITE_PREFIX}/` });
      res.end();
      return;
    }
    if (urlPath === "/guide" || urlPath.startsWith("/guide/")) {
      const suffix = urlPath.slice("/guide".length);
      res.writeHead(302, { Location: `${GUIDE_PREFIX}${suffix || "/"}` });
      res.end();
      return;
    }
    if (urlPath === GUIDE_PREFIX) {
      res.writeHead(302, { Location: `${GUIDE_PREFIX}/` });
      res.end();
      return;
    }

    let filePath = null;
    if (urlPath.startsWith(`${GUIDE_PREFIX}/`)) {
      const sub = urlPath.slice(`${GUIDE_PREFIX}/`.length);
      filePath = resolveContainedFile(guideDistRealDir, sub);
    } else if (urlPath.startsWith(`${SITE_PREFIX}/`)) {
      const sub = urlPath.slice(`${SITE_PREFIX}/`.length);
      filePath = resolveContainedFile(DOCS_DIR, sub);
    }

    if (!filePath) {
      res.writeHead(404, {
        "Content-Type": "text/plain; charset=utf-8",
        "X-Content-Type-Options": "nosniff",
      });
      res.end("Not Found");
      return;
    }

    const ext = path.extname(filePath).toLowerCase();
    const mime = MIME_TYPES[ext] || "application/octet-stream";
    const stat = fs.statSync(filePath);
    res.writeHead(200, {
      "Content-Type": mime,
      "Content-Length": stat.size,
      "Cache-Control": "no-cache",
      "X-Content-Type-Options": "nosniff",
      "Referrer-Policy": "same-origin",
    });

    if (method === "HEAD") {
      res.end();
      return;
    }
    fs.createReadStream(filePath).pipe(res);
  });
}

let staticServer = null;
let activeTunnel = null;
let shuttingDown = false;

function shutdown(exitCode = 0) {
  if (shuttingDown) return;
  shuttingDown = true;
  console.log("\n[docs:share] Closing Cloudflare Quick Tunnel & static server...");
  if (activeTunnel) {
    try {
      activeTunnel.stop();
    } catch {
      // ignore
    }
  }
  if (staticServer) {
    try {
      staticServer.close();
    } catch {
      // ignore
    }
  }
  process.exit(exitCode);
}

process.on("SIGINT", () => shutdown(0));
process.on("SIGTERM", () => shutdown(0));

async function main() {
  const skipBuild = process.argv.includes("--skip-build");
  buildDocsIfNeeded(skipBuild);

  const guideDistRealDir = fs.realpathSync(GUIDE_DIST_PATH);
  staticServer = createStaticShareServer(guideDistRealDir);

  await new Promise((resolve, reject) => {
    staticServer.once("error", reject);
    staticServer.listen(0, HOST, resolve);
  });

  const addr = staticServer.address();
  const port = typeof addr === "object" && addr ? addr.port : 0;
  const localUrl = `http://${HOST}:${port}`;
  console.log(
    `[docs:share] Read-only static server ready on ${localUrl} (no Vite dev server exposed)`
  );

  await ensureCloudflaredBinary();
  console.log(`[docs:share] Opening Cloudflare Quick Tunnel...`);

  let publicUrl = null;
  let printedReady = false;

  const printShareBanner = () => {
    if (!publicUrl || printedReady) return;
    printedReady = true;
    const base = publicUrl.replace(/\/+$/, "");
    console.log("");
    console.log("  Cloudflare Quick Tunnel live — read-only static build (Ctrl+C to stop):");
    console.log(`  Landing page: ${base}${SITE_PREFIX}/`);
    console.log(`  Docs site:    ${base}${GUIDE_PREFIX}/`);
    console.log("");
  };

  activeTunnel = Tunnel.quick(localUrl);

  activeTunnel.on("url", (url) => {
    publicUrl = url;
    console.log(`[docs:share] Assigned URL: ${url} (waiting for edge connection...)`);
  });

  activeTunnel.on("connected", () => {
    printShareBanner();
  });

  activeTunnel.on("error", (err) => {
    console.error("[docs:share] Tunnel error:", err.message || err);
  });

  activeTunnel.on("exit", (code) => {
    if (!shuttingDown) {
      console.error(`[docs:share] cloudflared exited (code=${code})`);
      shutdown(code || 1);
    }
  });
}

main().catch((err) => {
  console.error("[docs:share] Failed:", err);
  shutdown(1);
});
