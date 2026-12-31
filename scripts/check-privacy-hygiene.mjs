#!/usr/bin/env node
/**
 * Fast (<50ms), zero-dependency open-source privacy & secret hygiene guard.
 *
 * Used by:
 *   - `.githooks/pre-push` (blocks pushing real secrets/tokens/private keys or local blocklist terms)
 *   - `.github/workflows/ci.yml` (`security` job)
 *   - `pnpm check:privacy`
 *
 * Modes:
 *   node scripts/check-privacy-hygiene.mjs --range <a..b>   Scan commit diffs + metadata against local blocklist
 *   node scripts/check-privacy-hygiene.mjs --staged         Scan staged git diff
 *   node scripts/check-privacy-hygiene.mjs --all            Scan all tracked text files in the repository
 *   node scripts/check-privacy-hygiene.mjs --self-test      Run built-in unit tests for all rules & guards
 *
 * Optional local-only blocklist (never committed to git):
 *   Put one case-insensitive term per line in `.git/pii-blocklist` (lines starting with `#` are comments).
 *   Also checked against commit Author/Committer emails & subjects so you can guard personal/work emails
 *   locally without forcing external OSS contributors to use GitHub noreply addresses.
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const BINARY_OR_LOCK_SKIP_RE =
  /(?:^|\/)(?:Cargo\.lock|pnpm-lock\.yaml|package-lock\.json|yarn\.lock)$|\.(?:png|jpe?g|gif|webp|ico|icns|svg|woff2?|ttf|otf|wav|mp3|m4a|flac|ogg|mp4|mov|webm|pdf|zip|tar|gz|dmg|exe|dll|so|dylib|onnx|bin|gguf|pt|pth|safetensors)$/i;

const SYNTHETIC_SECRET_RE =
  /(?:abcdef|012345|123456|example|dummy|fake|test|placeholder|redacted|xxxxxxx|000000)/i;

const SECRET_PATTERNS = [
  {
    name: "OpenAI/Anthropic API key",
    re: /\b(?:sk-proj-|sk-ant-|sk-live-)[A-Za-z0-9_-]{16,}\b/g,
  },
  {
    name: "GitHub token",
    re: /\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,}|gho_[A-Za-z0-9]{20,})\b/g,
  },
  {
    name: "Slack token",
    re: /\bxox[baprs]-[A-Za-z0-9-]{12,}\b/g,
  },
  {
    name: "AWS access key",
    re: /\bAKIA[0-9A-Z]{16}\b/g,
  },
  {
    name: "Private key block",
    re: /-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----/g,
  },
];

function git(args, opts = {}) {
  return execFileSync("git", args, {
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
    stdio: ["ignore", "pipe", "pipe"],
    ...opts,
  });
}

function loadLocalBlocklist() {
  try {
    const commonDir = git(["rev-parse", "--git-common-dir"]).trim();
    const blocklistPath = path.resolve(commonDir, "pii-blocklist");
    if (!fs.existsSync(blocklistPath)) {
      return [];
    }
    const raw = fs.readFileSync(blocklistPath, "utf8");
    const entries = [];
    raw.split(/\r?\n/).forEach((line, idx) => {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) return;
      entries.push({ index: idx + 1, needle: trimmed.toLowerCase() });
    });
    return entries;
  } catch {
    return [];
  }
}

export function scanLine({ file, lineNumber, text, blocklist = [] }) {
  const findings = [];
  if (!text || text.includes("privacy-hygiene:allow")) {
    return findings;
  }

  let m;

  // 1. Real secrets / tokens / private keys
  for (const { name, re } of SECRET_PATTERNS) {
    re.lastIndex = 0;
    while ((m = re.exec(text)) !== null) {
      const matchVal = m[0];
      if (
        name !== "Private key block" &&
        SYNTHETIC_SECRET_RE.test(matchVal)
      ) {
        continue;
      }
      // Allow PEM header strings inside redaction unit tests or documentation code examples
      if (
        name === "Private key block" &&
        (/(?:redact|scrub|sanitize|pattern|regex|BEGIN.*PRIVATE KEY.*END)/i.test(
          text
        ) ||
          file.endsWith("check-privacy-hygiene.mjs") ||
          file.endsWith("redact.rs"))
      ) {
        continue;
      }
      findings.push({
        file,
        line: lineNumber,
        rule: "secret",
        detail: `Possible ${name} detected (preview: ${matchVal.slice(0, 12)}...)`,
      });
    }
  }

  // 2. Optional local unversioned `.git/pii-blocklist` (never echoes the raw term)
  if (blocklist.length > 0) {
    const lower = text.toLowerCase();
    for (const entry of blocklist) {
      if (lower.includes(entry.needle)) {
        findings.push({
          file,
          line: lineNumber,
          rule: "local-pii-blocklist",
          detail: `Matched local .git/pii-blocklist entry #${entry.index}`,
        });
      }
    }
  }

  return findings;
}

export function scanCommitRecord({
  sha,
  authorEmail,
  committerEmail,
  subject = "",
  blocklist = [],
}) {
  const findings = [];
  if (blocklist.length === 0) {
    return findings;
  }
  const shortSha = (sha || "").slice(0, 8);
  const fields = [
    { label: "Commit author email", value: authorEmail || "" },
    {
      label: "Commit committer email",
      value: committerEmail && committerEmail !== authorEmail ? committerEmail : "",
    },
    { label: "Commit subject", value: subject || "" },
  ];
  for (const field of fields) {
    if (!field.value) continue;
    const lower = field.value.toLowerCase();
    for (const entry of blocklist) {
      if (lower.includes(entry.needle)) {
        findings.push({
          file: `commit ${shortSha}`,
          line: 0,
          rule: "local-pii-blocklist",
          detail: `${field.label} matched local .git/pii-blocklist entry #${entry.index}`,
        });
      }
    }
  }
  return findings;
}

function scanUnifiedDiff(diffText, blocklist) {
  const findings = [];
  let currentFile = "<diff>";
  let currentLine = 0;

  for (const rawLine of diffText.split(/\r?\n/)) {
    if (rawLine.startsWith("+++ b/")) {
      currentFile = rawLine.slice(6);
      continue;
    }
    if (rawLine.startsWith("@@ ")) {
      const hunk = /\+(\d+)/.exec(rawLine);
      currentLine = hunk ? Number(hunk[1]) - 1 : 0;
      continue;
    }
    if (BINARY_OR_LOCK_SKIP_RE.test(currentFile)) {
      continue;
    }
    if (rawLine.startsWith("+") && !rawLine.startsWith("+++")) {
      currentLine += 1;
      const added = rawLine.slice(1);
      findings.push(
        ...scanLine({
          file: currentFile,
          lineNumber: currentLine,
          text: added,
          blocklist,
        })
      );
    } else if (!rawLine.startsWith("-") && !rawLine.startsWith("\\")) {
      currentLine += 1;
    }
  }
  return findings;
}

function scanCommitMetadata(rangeSpec, blocklist) {
  if (blocklist.length === 0) {
    return [];
  }
  const findings = [];
  let logOut = "";
  try {
    logOut = git([
      "log",
      "--format=%H%x1f%ae%x1f%ce%x1f%s%x1e",
      rangeSpec,
    ]);
  } catch {
    return findings;
  }
  for (const record of logOut.split("\x1e")) {
    const trimmed = record.trim();
    if (!trimmed) continue;
    const [sha, authorEmail, committerEmail, subject = ""] =
      trimmed.split("\x1f");
    findings.push(
      ...scanCommitRecord({
        sha,
        authorEmail,
        committerEmail,
        subject,
        blocklist,
      })
    );
  }
  return findings;
}

function scanAllTrackedFiles(blocklist) {
  const findings = [];
  const files = git(["ls-files", "-z"])
    .split("\0")
    .filter((f) => f && !BINARY_OR_LOCK_SKIP_RE.test(f));

  for (const relPath of files) {
    if (!fs.existsSync(relPath)) continue;
    let stat;
    try {
      stat = fs.statSync(relPath);
    } catch {
      continue;
    }
    if (!stat.isFile() || stat.size > 2 * 1024 * 1024) continue;
    const buf = fs.readFileSync(relPath);
    // Skip binary files containing NUL bytes in the first 4 KB
    if (buf.subarray(0, 4096).includes(0)) continue;
    const content = buf.toString("utf8");
    const lines = content.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      findings.push(
        ...scanLine({
          file: relPath,
          lineNumber: i + 1,
          text: lines[i],
          blocklist,
        })
      );
    }
  }
  return findings;
}

function runSelfTest() {
  const assert = (cond, msg) => {
    if (!cond) {
      throw new Error(`Self-test failed: ${msg}`);
    }
  };

  // Positive cases (must catch — constructed dynamically so secret scanners & self-scan stay clean)
  const sampleGhToken = ["ghp", "_Z9x8C7v6B5n4M3k2J1h0Q9w8E7r6T5y4"].join(""); // privacy-hygiene:allow
  assert(
    scanLine({
      file: "a.rs",
      lineNumber: 2,
      text: `const K: &str = "${sampleGhToken}";`,
    }).some((f) => f.rule === "secret"),
    "real GitHub token should be flagged"
  );
  assert(
    scanLine({
      file: "a.rs",
      lineNumber: 4,
      text: "Internal note mentioning AcmeSecretProj",
      blocklist: [{ index: 1, needle: "acmesecretproj" }],
    }).some((f) => f.rule === "local-pii-blocklist"),
    "local blocklist match should be flagged"
  );
  assert(
    scanCommitRecord({
      sha: "abc12345",
      authorEmail: "person@corp-internal.example",
      committerEmail: "person@corp-internal.example",
      subject: "feat: normal change",
      blocklist: [{ index: 2, needle: "corp-internal.example" }],
    }).some((f) => f.rule === "local-pii-blocklist"),
    "blocklisted commit author email should be caught locally"
  );

  // Negative/guard cases (must NOT false-positive)
  assert(
    scanCommitRecord({
      sha: "abc12345",
      authorEmail: "contributor@gmail.com",
      committerEmail: "contributor@gmail.com",
      subject: "fix: community PR",
      blocklist: [],
    }).length === 0,
    "normal external contributor commit email must pass without local blocklist"
  );
  assert(
    scanLine({
      file: "a.rs",
      lineNumber: 10,
      text: 'let p = "/Users/jane.doe/project"; let id = "C08K9M4P2Q7";',
    }).length === 0,
    "home paths and generic alphanumeric IDs should not block contributors unless in local blocklist"
  );
  assert(
    scanLine({
      file: "a.rs",
      lineNumber: 12,
      text: 'let dummy = "sk-proj-abcdefghijklmnopqrstuvwxyz123456";',
    }).length === 0,
    "synthetic redaction fixture key must pass"
  );
  assert(
    scanLine({
      file: "a.rs",
      lineNumber: 13,
      text: `const K: &str = "${sampleGhToken}"; // privacy-hygiene:allow`,
    }).length === 0,
    "inline privacy-hygiene:allow escape hatch must pass"
  );

  console.log("check-privacy-hygiene self-test: all 7 assertions passed.");
}

function main() {
  const args = process.argv.slice(2);
  if (args.includes("--self-test")) {
    runSelfTest();
    return;
  }

  const blocklist = loadLocalBlocklist();
  const findings = [];
  const t0 = performance.now();

  const rangeIdx = args.indexOf("--range");
  if (rangeIdx !== -1 && args[rangeIdx + 1]) {
    const rangeSpec = args[rangeIdx + 1];
    findings.push(...scanCommitMetadata(rangeSpec, blocklist));
    let diffText = "";
    try {
      diffText = git(["diff", "--unified=0", rangeSpec]);
    } catch {
      // Handle single-commit / root-commit ranges via `git log -p`
      diffText = git(["log", "-p", "--unified=0", rangeSpec]);
    }
    findings.push(...scanUnifiedDiff(diffText, blocklist));
  } else if (args.includes("--staged")) {
    const diffText = git(["diff", "--cached", "--unified=0"]);
    findings.push(...scanUnifiedDiff(diffText, blocklist));
  } else if (args.includes("--all")) {
    findings.push(...scanAllTrackedFiles(blocklist));
  } else {
    // Default: check unpushed commits ahead of origin/main + working tree diff
    try {
      const ahead = git(["rev-list", "--count", "origin/main..HEAD"]).trim();
      if (Number(ahead) > 0) {
        findings.push(...scanCommitMetadata("origin/main..HEAD", blocklist));
        findings.push(
          ...scanUnifiedDiff(
            git(["diff", "--unified=0", "origin/main..HEAD"]),
            blocklist
          )
        );
      }
    } catch {
      // No origin/main ref; skip commit range check
    }
    findings.push(
      ...scanUnifiedDiff(git(["diff", "--unified=0", "HEAD"]), blocklist)
    );
  }

  const elapsedMs = Math.round(performance.now() - t0);

  if (findings.length > 0) {
    console.error(
      `\n[privacy-hygiene] Blocked: ${findings.length} potential PII/secret finding(s) (${elapsedMs} ms):\n`
    );
    for (const f of findings.slice(0, 30)) {
      const loc = f.line > 0 ? `${f.file}:${f.line}` : f.file;
      console.error(`  - [${f.rule}] ${loc}: ${f.detail}`);
    }
    if (findings.length > 30) {
      console.error(`  ... and ${findings.length - 30} more.`);
    }
    console.error(
      "\nFix or anonymize these lines before pushing (or add `privacy-hygiene:allow` on intentional synthetic test fixtures).\n"
    );
    process.exit(1);
  }

  if (args.includes("--verbose") || args.includes("--all")) {
    console.log(
      `[privacy-hygiene] Clean (0 findings in ${elapsedMs} ms; local blocklist entries: ${blocklist.length}).`
    );
  }
}

if (
  process.argv[1] &&
  import.meta.url === `file://${path.resolve(process.argv[1])}`
) {
  main();
}
