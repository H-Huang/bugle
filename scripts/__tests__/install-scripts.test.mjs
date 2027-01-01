import test from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const SCRIPTS_DIR = path.join(REPO_ROOT, "scripts");

const MACOS_SCRIPT = path.join(SCRIPTS_DIR, "install-macos.sh");
const LINUX_SCRIPT = path.join(SCRIPTS_DIR, "install-linux.sh");
const WINDOWS_SCRIPT = path.join(SCRIPTS_DIR, "install-windows.ps1");

function sha256Hex(buf) {
  return crypto.createHash("sha256").update(buf).digest("hex");
}

function writeExecutable(filePath, content) {
  fs.writeFileSync(filePath, content, { mode: 0o755 });
  fs.chmodSync(filePath, 0o755);
}

/**
 * Starts a local HTTP server mocking GitHub Releases API, rolling channel
 * `latest.json`, `SHA256SUMS.txt`, and binary asset downloads.
 */
async function startMockReleaseServer({
  repo = "H-Huang/bugle",
  latestTag = "v0.2.0",
  betaTag = "v0.2.1-beta.1",
  corruptChecksum = false,
} = {}) {
  const payloads = {
    [`Bugle_${latestTag.slice(1)}_aarch64.dmg`]: Buffer.from("fake-macos-dmg-stable-payload"),
    [`Bugle_${betaTag.slice(1)}_aarch64.dmg`]: Buffer.from("fake-macos-dmg-beta-payload"),
    [`Bugle_${latestTag.slice(1)}_amd64.AppImage`]: Buffer.from("#!/bin/sh\necho bugle-appimage-stable\n"),
    [`Bugle_${betaTag.slice(1)}_amd64.AppImage`]: Buffer.from("#!/bin/sh\necho bugle-appimage-beta\n"),
    [`Bugle_${latestTag.slice(1)}_amd64.deb`]: Buffer.from("fake-linux-deb-stable-payload"),
    [`Bugle_${latestTag.slice(1)}_x64-setup.exe`]: Buffer.from("fake-windows-nsis-stable-payload"),
    [`Bugle_${betaTag.slice(1)}_x64-setup.exe`]: Buffer.from("fake-windows-nsis-beta-payload"),
  };

  const requests = [];
  let baseUrl = "";

  function makeChecksumText(fileNames) {
    return (
      fileNames
        .map((name) => {
          const hash = corruptChecksum ? "0".repeat(64) : sha256Hex(payloads[name]);
          return `${hash}  ${name}`;
        })
        .join("\n") + "\n"
    );
  }

  function makeReleaseJson(tag, assetNames) {
    return JSON.stringify({
      tag_name: tag,
      name: tag,
      assets: [
        ...assetNames.map((name) => ({
          name,
          browser_download_url: `${baseUrl}/downloads/${tag}/${name}`,
        })),
        {
          name: "SHA256SUMS.txt",
          browser_download_url: `${baseUrl}/downloads/${tag}/SHA256SUMS.txt`,
        },
      ],
    });
  }

  const latestAssets = [
    `Bugle_${latestTag.slice(1)}_aarch64.dmg`,
    `Bugle_${latestTag.slice(1)}_amd64.AppImage`,
    `Bugle_${latestTag.slice(1)}_amd64.deb`,
    `Bugle_${latestTag.slice(1)}_x64-setup.exe`,
  ];
  const betaAssets = [
    `Bugle_${betaTag.slice(1)}_aarch64.dmg`,
    `Bugle_${betaTag.slice(1)}_amd64.AppImage`,
    `Bugle_${betaTag.slice(1)}_x64-setup.exe`,
  ];

  const server = http.createServer((req, res) => {
    requests.push(req.url);

    if (req.url === `/repos/${repo}/releases/latest`) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(makeReleaseJson(latestTag, latestAssets));
      return;
    }

    if (req.url === `/repos/${repo}/releases/tags/${betaTag}`) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(makeReleaseJson(betaTag, betaAssets));
      return;
    }

    if (req.url === `/${repo}/releases/download/beta/latest.json`) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ version: betaTag.slice(1) }));
      return;
    }

    if (req.url === `/downloads/${latestTag}/SHA256SUMS.txt`) {
      res.writeHead(200, { "Content-Type": "text/plain" });
      res.end(makeChecksumText(latestAssets));
      return;
    }

    if (req.url === `/downloads/${betaTag}/SHA256SUMS.txt`) {
      res.writeHead(200, { "Content-Type": "text/plain" });
      res.end(makeChecksumText(betaAssets));
      return;
    }

    const dlMatch = req.url?.match(/^\/downloads\/[^/]+\/([^/]+)$/);
    if (dlMatch && payloads[dlMatch[1]]) {
      res.writeHead(200, { "Content-Type": "application/octet-stream" });
      res.end(payloads[dlMatch[1]]);
      return;
    }

    res.writeHead(404);
    res.end("Not found");
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  baseUrl = `http://127.0.0.1:${addr.port}`;

  return {
    baseUrl,
    payloads,
    requests,
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}

function runAsync(command, args, opts = {}) {
  const { stdinContent, ...spawnOpts } = opts;
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      stdio: [stdinContent !== undefined ? "pipe" : "ignore", "pipe", "pipe"],
      ...spawnOpts,
    });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => {
      stdout += d.toString();
    });
    child.stderr.on("data", (d) => {
      stderr += d.toString();
    });
    child.on("error", reject);
    child.on("close", (code) => resolve({ status: code, stdout, stderr }));
    if (stdinContent !== undefined) {
      child.stdin.end(stdinContent);
    }
  });
}

function findPowerShellBinary() {
  for (const bin of ["pwsh", "powershell"]) {
    const res = spawnSync(bin, ["-NoProfile", "-Command", "Write-Output ok"], {
      encoding: "utf8",
    });
    if (res.status === 0 && res.stdout.trim() === "ok") {
      return bin;
    }
  }
  return null;
}

test("README, Quick Start docs, and release.yml all reference existing installer scripts", () => {
  const docsToCheck = [
    { file: path.join(REPO_ROOT, "README.md"), literalRepo: true },
    { file: path.join(REPO_ROOT, "apps/docs/src/content/docs/index.mdx"), literalRepo: true },
    { file: path.join(REPO_ROOT, ".github/workflows/release.yml"), literalRepo: false },
  ];

  const expectedInstallers = [
    "install-macos.sh",
    "install-linux.sh",
    "install-windows.ps1",
  ];

  for (const { file, literalRepo } of docsToCheck) {
    const content = fs.readFileSync(file, "utf8");
    const urlRegex = literalRepo
      ? /https:\/\/raw\.githubusercontent\.com\/H-Huang\/bugle\/main\/scripts\/([A-Za-z0-9._-]+)/g
      : /https:\/\/raw\.githubusercontent\.com\/\$\{REPO\}\/main\/scripts\/([A-Za-z0-9._-]+)/g;

    const referenced = new Set();
    for (const match of content.matchAll(urlRegex)) {
      referenced.add(match[1]);
      const targetPath = path.join(SCRIPTS_DIR, match[1]);
      assert.ok(fs.existsSync(targetPath), `Missing script referenced in ${file}: ${match[1]}`);
      if (match[1].endsWith(".sh") && process.platform !== "win32") {
        const mode = fs.statSync(targetPath).mode;
        assert.ok((mode & 0o111) !== 0, `Shell script ${match[1]} must be executable`);
      }
    }

    for (const installer of expectedInstallers) {
      assert.ok(
        referenced.has(installer),
        `Expected ${path.relative(REPO_ROOT, file)} to include one-line command for ${installer}`
      );
    }
  }
});

test(
  "install-macos.sh and install-linux.sh pass bash -n syntax validation",
  { skip: process.platform === "win32" },
  () => {
    for (const script of [MACOS_SCRIPT, LINUX_SCRIPT]) {
      const res = spawnSync("bash", ["-n", script], { encoding: "utf8" });
      assert.equal(res.status, 0, `bash -n failed for ${script}:\n${res.stderr}`);
    }
  }
);

test(
  "install-macos.sh downloads, verifies SHA-256, installs Bugle.app, strips quarantine, and resolves --beta",
  { skip: process.platform === "win32" },
  async () => {
    const server = await startMockReleaseServer();
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "bugle-macos-inst-test-"));
    try {
      const shimBin = path.join(tmpRoot, "bin");
      const installDir = path.join(tmpRoot, "Applications");
      const logFile = path.join(tmpRoot, "calls.log");
      fs.mkdirSync(shimBin, { recursive: true });
      fs.mkdirSync(installDir, { recursive: true });

      // Cross-platform shims so install-macos.sh runs deterministically on both macOS and Linux CI.
      writeExecutable(
        path.join(shimBin, "uname"),
        `#!/usr/bin/env bash
if [[ "$1" == "-s" ]]; then echo "\${MOCK_OS:-Darwin}"; exit 0; fi
if [[ "$1" == "-m" ]]; then echo "\${MOCK_ARCH:-arm64}"; exit 0; fi
echo "\${MOCK_OS:-Darwin}"
`
      );
      writeExecutable(
        path.join(shimBin, "sw_vers"),
        `#!/usr/bin/env bash
echo "\${MOCK_MACOS_VER:-14.6.1}"
`
      );
      writeExecutable(
        path.join(shimBin, "hdiutil"),
        `#!/usr/bin/env bash
if [[ "$1" == "attach" ]]; then
  DMG_FILE="$2"
  MOUNT_POINT=""
  while [[ $# -gt 0 ]]; do
    if [[ "$1" == "-mountpoint" ]]; then MOUNT_POINT="$2"; shift 2; continue; fi
    shift
  done
  mkdir -p "$MOUNT_POINT/Bugle.app/Contents/MacOS"
  cp "$DMG_FILE" "$MOUNT_POINT/Bugle.app/Contents/MacOS/bugle-desktop"
  echo "hdiutil attach $DMG_FILE" >> "${logFile}"
elif [[ "$1" == "detach" ]]; then
  echo "hdiutil detach $2" >> "${logFile}"
fi
`
      );
      writeExecutable(
        path.join(shimBin, "ditto"),
        `#!/usr/bin/env bash
cp -R "$1" "$2"
`
      );
      writeExecutable(
        path.join(shimBin, "spctl"),
        `#!/usr/bin/env bash
exit 1
`
      );
      writeExecutable(
        path.join(shimBin, "xattr"),
        `#!/usr/bin/env bash
echo "xattr $*" >> "${logFile}"
`
      );
      writeExecutable(
        path.join(shimBin, "pgrep"),
        `#!/usr/bin/env bash
exit 1
`
      );
      writeExecutable(
        path.join(shimBin, "shasum"),
        `#!/usr/bin/env bash
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "$3"
else
  /usr/bin/shasum "$@"
fi
`
      );

      const baseEnv = {
        ...process.env,
        PATH: `${shimBin}:${process.env.PATH}`,
        HOME: tmpRoot,
        BUGLE_API_BASE: server.baseUrl,
        BUGLE_DOWNLOAD_BASE: server.baseUrl,
        BUGLE_INSTALL_DIR: installDir,
      };

      // 1. Happy path: latest stable via piped `curl ... | bash` stdin
      const stableRes = await runAsync("bash", [], {
        env: baseEnv,
        stdinContent: fs.readFileSync(MACOS_SCRIPT, "utf8"),
      });
      assert.equal(stableRes.status, 0, `stable install failed:\n${stableRes.stdout}\n${stableRes.stderr}`);
      assert.match(stableRes.stdout, /SHA-256 verified/);
      const installedBin = path.join(installDir, "Bugle.app/Contents/MacOS/bugle-desktop");
      assert.deepEqual(
        fs.readFileSync(installedBin),
        server.payloads["Bugle_0.2.0_aarch64.dmg"]
      );
      assert.match(fs.readFileSync(logFile, "utf8"), /xattr -cr/);
      assert.match(
        fs.readFileSync(logFile, "utf8"),
        /hdiutil detach /,
        "install-macos.sh must detach the mounted DMG even when /tmp is a symlink (e.g. /private/tmp on macOS)"
      );

      // 2. --beta channel resolution
      const betaRes = await runAsync("bash", [MACOS_SCRIPT, "--beta"], { env: baseEnv });
      assert.equal(betaRes.status, 0, `beta install failed:\n${betaRes.stdout}\n${betaRes.stderr}`);
      assert.deepEqual(
        fs.readFileSync(installedBin),
        server.payloads["Bugle_0.2.1-beta.1_aarch64.dmg"]
      );
      assert.ok(server.requests.includes("/H-Huang/bugle/releases/download/beta/latest.json"));
      assert.ok(server.requests.includes("/repos/H-Huang/bugle/releases/tags/v0.2.1-beta.1"));

      // 3. Negative guard: Intel Mac rejected
      const intelRes = await runAsync("bash", [MACOS_SCRIPT], {
        env: { ...baseEnv, MOCK_ARCH: "x86_64" },
      });
      assert.notEqual(intelRes.status, 0);
      assert.match(intelRes.stderr, /Apple Silicon/);

      // 4. Negative guard: macOS 12 rejected
      const oldOsRes = await runAsync("bash", [MACOS_SCRIPT], {
        env: { ...baseEnv, MOCK_MACOS_VER: "12.7.5" },
      });
      assert.notEqual(oldOsRes.status, 0);
      assert.match(oldOsRes.stderr, /macOS 13/);
    } finally {
      await server.close();
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  }
);

test(
  "install-macos.sh fails closed on SHA-256 mismatch without installing",
  { skip: process.platform === "win32" },
  async () => {
    const server = await startMockReleaseServer({ corruptChecksum: true });
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "bugle-macos-badsha-test-"));
    try {
      const shimBin = path.join(tmpRoot, "bin");
      const installDir = path.join(tmpRoot, "Applications");
      fs.mkdirSync(shimBin, { recursive: true });
      fs.mkdirSync(installDir, { recursive: true });

      writeExecutable(
        path.join(shimBin, "uname"),
        `#!/usr/bin/env bash
if [[ "$1" == "-s" ]]; then echo "Darwin"; else echo "arm64"; fi
`
      );
      writeExecutable(path.join(shimBin, "sw_vers"), `#!/usr/bin/env bash\necho "14.6"\n`);
      writeExecutable(
        path.join(shimBin, "shasum"),
        `#!/usr/bin/env bash
if command -v sha256sum >/dev/null 2>&1; then sha256sum "$3"; else /usr/bin/shasum "$@"; fi
`
      );

      const res = await runAsync("bash", [MACOS_SCRIPT], {
        env: {
          ...process.env,
          PATH: `${shimBin}:${process.env.PATH}`,
          HOME: tmpRoot,
          BUGLE_API_BASE: server.baseUrl,
          BUGLE_DOWNLOAD_BASE: server.baseUrl,
          BUGLE_INSTALL_DIR: installDir,
        },
      });
      assert.notEqual(res.status, 0);
      assert.match(res.stderr, /SHA-256 checksum mismatch/);
      assert.equal(fs.existsSync(path.join(installDir, "Bugle.app")), false);
    } finally {
      await server.close();
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  }
);

test(
  "install-linux.sh installs AppImage + desktop entry, auto-selects .deb on Debian/Ubuntu, resolves --beta, and enforces guards",
  { skip: process.platform === "win32" },
  async () => {
    const server = await startMockReleaseServer();
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "bugle-linux-inst-test-"));
    try {
      const shimBin = path.join(tmpRoot, "bin");
      const homeDir = path.join(tmpRoot, "home");
      const aptLog = path.join(tmpRoot, "apt.log");
      fs.mkdirSync(shimBin, { recursive: true });
      fs.mkdirSync(homeDir, { recursive: true });

      writeExecutable(
        path.join(shimBin, "uname"),
        `#!/usr/bin/env bash
if [[ "$1" == "-s" ]]; then echo "\${MOCK_OS:-Linux}"; exit 0; fi
if [[ "$1" == "-m" ]]; then echo "\${MOCK_ARCH:-x86_64}"; exit 0; fi
echo "\${MOCK_OS:-Linux}"
`
      );

      const baseEnv = {
        ...process.env,
        PATH: `${shimBin}:${process.env.PATH}`,
        HOME: homeDir,
        XDG_DATA_HOME: path.join(homeDir, ".local/share"),
        BUGLE_API_BASE: server.baseUrl,
        BUGLE_DOWNLOAD_BASE: server.baseUrl,
      };

      // 1. --appimage happy path via piped `curl ... | bash` stdin
      const appImageRes = await runAsync("bash", ["-s", "--", "--appimage"], {
        env: baseEnv,
        stdinContent: fs.readFileSync(LINUX_SCRIPT, "utf8"),
      });
      assert.equal(
        appImageRes.status,
        0,
        `AppImage install failed:\n${appImageRes.stdout}\n${appImageRes.stderr}`
      );
      assert.match(appImageRes.stdout, /SHA-256 verified/);
      const destBin = path.join(homeDir, ".local/bin/bugle");
      assert.ok(fs.existsSync(destBin), "Expected ~/.local/bin/bugle to exist");
      assert.ok((fs.statSync(destBin).mode & 0o111) !== 0, "Installed AppImage must be executable");
      assert.deepEqual(
        fs.readFileSync(destBin),
        server.payloads["Bugle_0.2.0_amd64.AppImage"]
      );
      const desktopFile = path.join(homeDir, ".local/share/applications/bugle.desktop");
      assert.ok(fs.existsSync(desktopFile), "Expected bugle.desktop entry");
      assert.match(fs.readFileSync(desktopFile, "utf8"), new RegExp(`Exec=${destBin.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`));

      // 2. --beta --appimage resolution
      const betaRes = await runAsync("bash", [LINUX_SCRIPT, "--beta", "--appimage"], {
        env: baseEnv,
      });
      assert.equal(betaRes.status, 0, `beta AppImage failed:\n${betaRes.stdout}\n${betaRes.stderr}`);
      assert.deepEqual(
        fs.readFileSync(destBin),
        server.payloads["Bugle_0.2.1-beta.1_amd64.AppImage"]
      );

      // 3. Auto-detect .deb on Debian/Ubuntu (apt-get + dpkg + sudo shims)
      const debShimBin = path.join(tmpRoot, "deb-bin");
      fs.mkdirSync(debShimBin, { recursive: true });
      writeExecutable(path.join(debShimBin, "dpkg"), `#!/usr/bin/env bash\nexit 0\n`);
      writeExecutable(
        path.join(debShimBin, "apt-get"),
        `#!/usr/bin/env bash
echo "apt-get $*" >> "${aptLog}"
exit 0
`
      );
      writeExecutable(
        path.join(debShimBin, "sudo"),
        `#!/usr/bin/env bash
if [[ "$1" == "-n" && "$2" == "true" ]]; then exit 0; fi
if [[ "$1" == "-n" ]]; then shift; fi
exec "$@"
`
      );

      const debRes = await runAsync("bash", [LINUX_SCRIPT], {
        env: {
          ...baseEnv,
          PATH: `${debShimBin}:${shimBin}:${process.env.PATH}`,
        },
      });
      assert.equal(debRes.status, 0, `.deb auto install failed:\n${debRes.stdout}\n${debRes.stderr}`);
      assert.match(debRes.stdout, /SHA-256 verified/);
      assert.match(fs.readFileSync(aptLog, "utf8"), /apt-get install -y .*Bugle_0\.2\.0_amd64\.deb/);

      // 4. Negative guards: unsupported arch & non-Linux OS
      const armRes = await runAsync("bash", [LINUX_SCRIPT, "--appimage"], {
        env: { ...baseEnv, MOCK_ARCH: "aarch64" },
      });
      assert.notEqual(armRes.status, 0);
      assert.match(armRes.stderr, /unsupported Linux architecture/i);

      const darwinRes = await runAsync("bash", [LINUX_SCRIPT], {
        env: { ...baseEnv, MOCK_OS: "Darwin" },
      });
      assert.notEqual(darwinRes.status, 0);
      assert.match(darwinRes.stderr, /Linux only/i);
    } finally {
      await server.close();
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  }
);

test(
  "install-linux.sh fails closed on SHA-256 mismatch without installing",
  { skip: process.platform === "win32" },
  async () => {
    const server = await startMockReleaseServer({ corruptChecksum: true });
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "bugle-linux-badsha-test-"));
    try {
      const shimBin = path.join(tmpRoot, "bin");
      const homeDir = path.join(tmpRoot, "home");
      fs.mkdirSync(shimBin, { recursive: true });
      fs.mkdirSync(homeDir, { recursive: true });

      writeExecutable(
        path.join(shimBin, "uname"),
        `#!/usr/bin/env bash
if [[ "$1" == "-s" ]]; then echo "Linux"; else echo "x86_64"; fi
`
      );

      const res = await runAsync("bash", [LINUX_SCRIPT, "--appimage"], {
        env: {
          ...process.env,
          PATH: `${shimBin}:${process.env.PATH}`,
          HOME: homeDir,
          XDG_DATA_HOME: path.join(homeDir, ".local/share"),
          BUGLE_API_BASE: server.baseUrl,
          BUGLE_DOWNLOAD_BASE: server.baseUrl,
        },
      });
      assert.notEqual(res.status, 0);
      assert.match(res.stderr, /SHA-256 checksum mismatch/);
      assert.equal(fs.existsSync(path.join(homeDir, ".local/bin/bugle")), false);
      assert.equal(
        fs.existsSync(path.join(homeDir, ".local/share/applications/bugle.desktop")),
        false
      );
    } finally {
      await server.close();
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  }
);

test("install-windows.ps1 satisfies structural contract and executes end-to-end when PowerShell is available", async () => {
  const source = fs.readFileSync(WINDOWS_SCRIPT, "utf8");

  // Always run structural contract assertions across all OSes.
  assert.match(source, /\[string\]\$Version\b/);
  assert.match(source, /\[string\]\$Repo\b/);
  assert.match(source, /\[switch\]\$Silent\b/);
  assert.match(source, /SecurityProtocolType\]::Tls12/);
  assert.match(source, /\*-setup\.exe/);
  assert.match(source, /SHA256SUMS\.txt/);
  assert.match(source, /Get-FileHash\s+-Path\s+\$installerPath\s+-Algorithm\s+SHA256/);
  assert.match(source, /Unblock-File/);

  // Check balanced braces/parens on non-comment lines.
  let braceDepth = 0;
  let parenDepth = 0;
  for (const ch of source) {
    if (ch === "{") braceDepth++;
    else if (ch === "}") braceDepth--;
    else if (ch === "(") parenDepth++;
    else if (ch === ")") parenDepth--;
    assert.ok(braceDepth >= 0, "Unbalanced closing brace in install-windows.ps1");
    assert.ok(parenDepth >= 0, "Unbalanced closing paren in install-windows.ps1");
  }
  assert.equal(braceDepth, 0, "Unclosed brace in install-windows.ps1");
  assert.equal(parenDepth, 0, "Unclosed paren in install-windows.ps1");

  const psBin = findPowerShellBinary();
  if (!psBin) {
    // PowerShell not installed locally (e.g. default macOS); runs live on Ubuntu CI (`pwsh`) & Windows.
    return;
  }

  // 1. PowerShell AST syntax validation
  const parseRes = await runAsync(psBin, [
    "-NoProfile",
    "-Command",
    `$tokens = $null; $errors = $null; [System.Management.Automation.Language.Parser]::ParseFile("${WINDOWS_SCRIPT.replace(/\\/g, "\\\\")}", [ref]$tokens, [ref]$errors) | Out-Null; if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_.Message }; exit 1 }`,
  ]);
  assert.equal(parseRes.status, 0, `PowerShell AST parse failed:\n${parseRes.stderr}`);

  // 2. End-to-end execution against local mock HTTP server (happy path, --beta, -Silent, bad SHA-256)
  const server = await startMockReleaseServer();
  const badShaServer = await startMockReleaseServer({ corruptChecksum: true });
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "bugle-win-inst-test-"));
  try {
    const captureFile = path.join(tmpRoot, "captured.bin");
    const argsLogFile = path.join(tmpRoot, "launch.log");
    const harnessScript = path.join(tmpRoot, "harness.ps1");

    fs.writeFileSync(
      harnessScript,
      `
param(
  [string]$ScriptPath,
  [string]$ApiBase,
  [string]$Version,
  [switch]$Silent
)
$ErrorActionPreference = "Stop"
function global:Start-Process {
  param(
    [string]$FilePath,
    [string[]]$ArgumentList,
    [switch]$Wait,
    [switch]$PassThru
  )
  Copy-Item -Path $FilePath -Destination $env:BUGLE_TEST_CAPTURE_FILE -Force
  Set-Content -Path $env:BUGLE_TEST_ARGS_LOG -Value ("$FilePath|" + ($ArgumentList -join ","))
  return [PSCustomObject]@{ ExitCode = 0 }
}
if ($Silent) {
  & $ScriptPath -Version $Version -ApiBase $ApiBase -DownloadBase $ApiBase -Silent
} else {
  & $ScriptPath -Version $Version -ApiBase $ApiBase -DownloadBase $ApiBase
}
`
    );

    const psTestEnv = {
      ...process.env,
      BUGLE_TEST_CAPTURE_FILE: captureFile,
      BUGLE_TEST_ARGS_LOG: argsLogFile,
    };

    // Happy path: latest + -Silent
    const okRes = await runAsync(
      psBin,
      [
        "-NoProfile",
        "-File",
        harnessScript,
        "-ScriptPath",
        WINDOWS_SCRIPT,
        "-ApiBase",
        server.baseUrl,
        "-Version",
        "latest",
        "-Silent",
      ],
      { env: psTestEnv }
    );
    assert.equal(okRes.status, 0, `Windows PS install failed:\n${okRes.stdout}\n${okRes.stderr}`);
    assert.match(okRes.stdout, /SHA-256 verified/);
    assert.match(okRes.stdout, /Bugle installation complete/);
    assert.ok(
      fs.existsSync(captureFile),
      `Expected Start-Process shim to capture installer:\nstdout:\n${okRes.stdout}\nstderr:\n${okRes.stderr}`
    );
    assert.deepEqual(
      fs.readFileSync(captureFile),
      server.payloads["Bugle_0.2.0_x64-setup.exe"]
    );
    assert.match(fs.readFileSync(argsLogFile, "utf8"), /Bugle_0\.2\.0_x64-setup\.exe\|\/S/);

    // --beta channel resolution
    const betaRes = await runAsync(
      psBin,
      [
        "-NoProfile",
        "-File",
        harnessScript,
        "-ScriptPath",
        WINDOWS_SCRIPT,
        "-ApiBase",
        server.baseUrl,
        "-Version",
        "beta",
      ],
      { env: psTestEnv }
    );
    assert.equal(betaRes.status, 0, `Windows PS beta failed:\n${betaRes.stdout}\n${betaRes.stderr}`);
    assert.deepEqual(
      fs.readFileSync(captureFile),
      server.payloads["Bugle_0.2.1-beta.1_x64-setup.exe"]
    );

    // Also verify the exact `irm ... | iex` Invoke-Expression path from README.
    const iexCapture = path.join(tmpRoot, "iex-captured.bin");
    const iexHarness = path.join(tmpRoot, "iex-harness.ps1");
    fs.writeFileSync(
      iexHarness,
      `
param([string]$ScriptPath)
$ErrorActionPreference = "Stop"
function global:Start-Process {
  param([string]$FilePath, [string[]]$ArgumentList, [switch]$Wait, [switch]$PassThru)
  Copy-Item -Path $FilePath -Destination $env:BUGLE_TEST_CAPTURE_FILE -Force
  return [PSCustomObject]@{ ExitCode = 0 }
}
Get-Content -Raw -Path $ScriptPath | Invoke-Expression
`
    );
    const iexRes = await runAsync(
      psBin,
      ["-NoProfile", "-File", iexHarness, "-ScriptPath", WINDOWS_SCRIPT],
      {
        env: {
          ...process.env,
          BUGLE_API_BASE: server.baseUrl,
          BUGLE_DOWNLOAD_BASE: server.baseUrl,
          BUGLE_TEST_CAPTURE_FILE: iexCapture,
        },
      }
    );
    assert.equal(iexRes.status, 0, `Windows PS iex path failed:\n${iexRes.stdout}\n${iexRes.stderr}`);
    assert.ok(
      fs.existsSync(iexCapture),
      `Expected iex Start-Process shim to capture installer:\nstdout:\n${iexRes.stdout}\nstderr:\n${iexRes.stderr}`
    );
    assert.deepEqual(
      fs.readFileSync(iexCapture),
      server.payloads["Bugle_0.2.0_x64-setup.exe"]
    );

    // Negative guard: corrupted SHA-256 fails closed without invoking Start-Process
    const badCapture = path.join(tmpRoot, "bad-capture.bin");
    const badRes = await runAsync(
      psBin,
      [
        "-NoProfile",
        "-File",
        harnessScript,
        "-ScriptPath",
        WINDOWS_SCRIPT,
        "-ApiBase",
        badShaServer.baseUrl,
        "-Version",
        "latest",
      ],
      {
        env: {
          ...psTestEnv,
          BUGLE_TEST_CAPTURE_FILE: badCapture,
        },
      }
    );
    assert.notEqual(badRes.status, 0);
    assert.match(badRes.stderr + badRes.stdout, /SHA-256 checksum mismatch/);
    assert.equal(fs.existsSync(badCapture), false);
  } finally {
    await server.close();
    await badShaServer.close();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
