import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { collectPlatformAssets } from "../collect-release-assets.mjs";
import { assembleReleaseManifest, compareSemver } from "../assemble-release-manifest.mjs";

function mkTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function writeFile(filePath, content) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, content);
}

test("compareSemver follows SemVer 2.0 precedence across stable, rc, and beta", () => {
  assert.ok(compareSemver("0.2.0", "0.2.0-rc.1") > 0);
  assert.ok(compareSemver("0.2.0-rc.2", "0.2.0-rc.1") > 0);
  assert.ok(compareSemver("0.2.0-rc.1", "0.2.0-beta.9") > 0);
  assert.ok(compareSemver("0.3.0-beta.1", "0.2.0") > 0);
  assert.ok(compareSemver("v0.2.0", "0.2.0") === 0);
  assert.ok(compareSemver("0.2.0-beta.10", "0.2.0-beta.2") > 0);
  assert.ok(compareSemver("0.1.9", "0.2.0-alpha.1") < 0);
});

test("collectPlatformAssets + assembleReleaseManifest builds collision-free latest.json and SHA256SUMS.txt across all 4 targets", () => {
  const work = mkTempDir("bugle-release-test-");
  try {
    const outDir = path.join(work, "all-assets");
    const version = "0.2.0";
    const tag = "v0.2.0";

    // 1. macOS ARM64 & Intel (both emit Bugle.app.tar.gz -> must rename without collision)
    for (const [key, archTag] of [
      ["darwin-aarch64", "aarch64"],
      ["darwin-x86_64", "x64"],
    ]) {
      const bdir = path.join(work, `bundle-${key}`);
      writeFile(path.join(bdir, "macos", "Bugle.app", "Contents", "MacOS", "bugle-llm"), "llm-bin");
      writeFile(path.join(bdir, "macos", "Bugle.app", "Contents", "MacOS", "bugle-mcp"), "mcp-bin");
      writeFile(path.join(bdir, "macos", "Bugle.app", "Contents", "Resources", "legal", "LICENSE"), "MIT");
      writeFile(path.join(bdir, "dmg", `Bugle_${version}_${archTag}.dmg`), `dmg-${key}`);
      writeFile(path.join(bdir, "macos", "Bugle.app.tar.gz"), `tar-${key}`);
      writeFile(
        path.join(bdir, "macos", "Bugle.app.tar.gz.sig"),
        `dW50cnVzdGVkIGNvbW1lbnQ6IHNpZ25hdHVyZSAoJHtrZXl9KQ==-${key}`
      );

      collectPlatformAssets({
        platformKey: key,
        bundleDir: bdir,
        version,
        outDir,
        requireUpdaterSig: true,
        // Skip lipo on mock text files.
        skipSidecarVerify: true,
        stagedBinariesDir: work,
      });
    }

    // 2. Linux x64
    {
      const bdir = path.join(work, "bundle-linux");
      writeFile(path.join(bdir, "appimage", `Bugle_${version}_amd64.AppImage`), "appimage-bytes");
      writeFile(
        path.join(bdir, "appimage", `Bugle_${version}_amd64.AppImage.sig`),
        "dW50cnVzdGVkIGNvbW1lbnQ6IGxpbnV4LXNpZw=="
      );
      writeFile(path.join(bdir, "deb", `Bugle_${version}_amd64.deb`), "deb-bytes");
      collectPlatformAssets({
        platformKey: "linux-x86_64",
        bundleDir: bdir,
        version,
        outDir,
        requireUpdaterSig: true,
        skipSidecarVerify: true,
        stagedBinariesDir: work,
      });
    }

    // 3. Windows x64 (both NSIS and MSI signed)
    {
      const bdir = path.join(work, "bundle-windows");
      writeFile(path.join(bdir, "nsis", `Bugle_${version}_x64-setup.exe`), "nsis-bytes");
      writeFile(
        path.join(bdir, "nsis", `Bugle_${version}_x64-setup.exe.sig`),
        "dW50cnVzdGVkIGNvbW1lbnQ6IG5zaXMtc2ln"
      );
      writeFile(path.join(bdir, "msi", `Bugle_${version}_x64_en-US.msi`), "msi-bytes");
      writeFile(
        path.join(bdir, "msi", `Bugle_${version}_x64_en-US.msi.sig`),
        "dW50cnVzdGVkIGNvbW1lbnQ6IG1zaS1zaWc="
      );
      collectPlatformAssets({
        platformKey: "windows-x86_64",
        bundleDir: bdir,
        version,
        outDir,
        requireUpdaterSig: true,
        skipSidecarVerify: true,
        stagedBinariesDir: work,
      });
    }

    const notesFile = path.join(work, "notes.md");
    writeFile(notesFile, "### Features\n- Atomic releases\n");

    const { manifest, checksumLines } = assembleReleaseManifest({
      assetsDir: outDir,
      repo: "H-Huang/bugle",
      tag,
      expectedPlatforms: [
        "darwin-aarch64",
        "darwin-x86_64",
        "linux-x86_64",
        "windows-x86_64",
      ],
      notesFile,
      pubDate: "2026-12-29T00:00:00.000Z",
      cleanFragments: true,
    });

    assert.equal(manifest.version, "0.2.0");
    assert.equal(manifest.notes, "### Features\n- Atomic releases");
    assert.equal(
      manifest.platforms["darwin-aarch64"].url,
      "https://github.com/H-Huang/bugle/releases/download/v0.2.0/Bugle_0.2.0_aarch64.app.tar.gz"
    );
    assert.equal(
      manifest.platforms["darwin-x86_64"].url,
      "https://github.com/H-Huang/bugle/releases/download/v0.2.0/Bugle_0.2.0_x64.app.tar.gz"
    );
    assert.equal(
      manifest.platforms["linux-x86_64"].url,
      "https://github.com/H-Huang/bugle/releases/download/v0.2.0/Bugle_0.2.0_amd64.AppImage"
    );
    assert.equal(
      manifest.platforms["windows-x86_64"].url,
      "https://github.com/H-Huang/bugle/releases/download/v0.2.0/Bugle_0.2.0_x64-setup.exe"
    );
    assert.ok(manifest.platforms["windows-x86_64-nsis"]);
    assert.equal(manifest.platforms["windows-x86_64-msi"], undefined);

    // Verify fragment cleanup, no standalone .sig or .msi clutter, and SHA256SUMS.txt integrity.
    const remaining = fs.readdirSync(outDir);
    assert.ok(!remaining.some((f) => f.endsWith(".fragment.json")));
    assert.ok(!remaining.some((f) => f.endsWith(".sig")), "standalone .sig files should not be uploaded");
    assert.ok(!remaining.some((f) => f.endsWith(".msi")), "duplicate .msi installer should not be uploaded");
    assert.ok(remaining.includes("latest.json"));
    assert.ok(remaining.includes("SHA256SUMS.txt"));
    assert.equal(checksumLines.length, 7);

    const expectedDmgHash = crypto.createHash("sha256").update("dmg-darwin-aarch64").digest("hex");
    assert.ok(
      checksumLines.includes(`${expectedDmgHash}  Bugle_0.2.0_aarch64.dmg`),
      "SHA256SUMS.txt must contain accurate digest for macOS ARM64 DMG"
    );
  } finally {
    fs.rmSync(work, { recursive: true, force: true });
  }
});

test("collectPlatformAssets fails closed when required sidecars or updater signatures are missing", () => {
  const work = mkTempDir("bugle-release-fail-");
  try {
    const bdir = path.join(work, "bundle-missing-sidecar");
    const outDir = path.join(work, "out");
    writeFile(path.join(bdir, "macos", "Bugle.app", "Contents", "MacOS", "bugle-llm"), "llm-only");
    writeFile(path.join(bdir, "macos", "Bugle.app", "Contents", "Resources", "legal", "LICENSE"), "MIT");

    assert.throws(
      () =>
        collectPlatformAssets({
          platformKey: "darwin-aarch64",
          bundleDir: bdir,
          version: "0.2.0",
          outDir,
          requireUpdaterSig: false,
          skipSidecarVerify: false,
          stagedBinariesDir: work,
        }),
      /bugle-mcp/
    );

    writeFile(path.join(bdir, "macos", "Bugle.app", "Contents", "MacOS", "bugle-mcp"), "mcp");
    assert.throws(
      () =>
        collectPlatformAssets({
          platformKey: "darwin-aarch64",
          bundleDir: bdir,
          version: "0.2.0",
          outDir,
          requireUpdaterSig: true,
          skipSidecarVerify: true,
          stagedBinariesDir: work,
        }),
      /Missing signed updater bundle/
    );
  } finally {
    fs.rmSync(work, { recursive: true, force: true });
  }
});

test("assembleReleaseManifest rejects incomplete platform matrices or version mismatches", () => {
  const work = mkTempDir("bugle-manifest-fail-");
  try {
    const assetsDir = path.join(work, "assets");
    writeFile(path.join(assetsDir, "Bugle_0.2.0_aarch64.app.tar.gz"), "tar-data");
    writeFile(
      path.join(assetsDir, "darwin-aarch64.fragment.json"),
      JSON.stringify({
        platformKey: "darwin-aarch64",
        version: "0.2.0",
        platforms: {
          "darwin-aarch64": {
            file: "Bugle_0.2.0_aarch64.app.tar.gz",
            signature: "dW50cnVzdGVkIGNvbW1lbnQ6IHNpZw==",
          },
        },
      })
    );

    assert.throws(
      () =>
        assembleReleaseManifest({
          assetsDir,
          repo: "H-Huang/bugle",
          tag: "v0.2.0",
          expectedPlatforms: ["darwin-aarch64", "windows-x86_64"],
        }),
      /missing required platform\(s\): windows-x86_64/
    );

    assert.throws(
      () =>
        assembleReleaseManifest({
          assetsDir,
          repo: "H-Huang/bugle",
          tag: "v0.2.1",
          expectedPlatforms: ["darwin-aarch64"],
        }),
      /does not match tag/
    );
  } finally {
    fs.rmSync(work, { recursive: true, force: true });
  }
});

test("assemble-release-manifest CLI writes default latest.json and SHA256SUMS.txt when --out-* flags are omitted", () => {
  const work = mkTempDir("bugle-release-cli-");
  try {
    const assetsDir = path.join(work, "assets");
    const notesFile = path.join(work, "notes.md");
    const scriptPath = path.resolve(
      path.dirname(fileURLToPath(import.meta.url)),
      "..",
      "assemble-release-manifest.mjs"
    );
    writeFile(notesFile, "Release notes body\n");
    writeFile(path.join(assetsDir, "Bugle_0.1.0_aarch64.app.tar.gz"), "tarball");
    writeFile(
      path.join(assetsDir, "darwin-aarch64.fragment.json"),
      JSON.stringify({
        version: "0.1.0",
        platforms: {
          "darwin-aarch64": {
            file: "Bugle_0.1.0_aarch64.app.tar.gz",
            signature: "dW50cnVzdGVkIGNvbW1lbnQ6IHNpZw==",
          },
        },
      })
    );

    execFileSync(
      process.execPath,
      [
        scriptPath,
        "--assets-dir",
        assetsDir,
        "--repo",
        "H-Huang/bugle",
        "--tag",
        "v0.1.0",
        "--expected-platforms",
        "darwin-aarch64",
        "--notes-file",
        notesFile,
        "--clean-fragments",
      ],
      { stdio: "pipe" }
    );

    assert.ok(fs.existsSync(path.join(assetsDir, "latest.json")));
    assert.ok(fs.existsSync(path.join(assetsDir, "SHA256SUMS.txt")));
    assert.ok(!fs.existsSync(path.join(assetsDir, "darwin-aarch64.fragment.json")));
    const manifest = JSON.parse(fs.readFileSync(path.join(assetsDir, "latest.json"), "utf8"));
    assert.equal(manifest.version, "0.1.0");
    assert.equal(manifest.notes, "Release notes body");
  } finally {
    fs.rmSync(work, { recursive: true, force: true });
  }
});
