#!/usr/bin/env node
/**
 * Fast (<50ms), zero-dependency open-source privacy & secret hygiene guard.
 *
 * Used by:
 *   - `.githooks/pre-push` (blocks pushing personal paths, non-noreply emails, secrets, or local blocklist terms)
 *   - `.github/workflows/ci.yml` (`security` job)
 *   - `pnpm check:privacy`
 *
 * Modes:
 *   node scripts/check-privacy-hygiene.mjs --range <a..b>   Scan commit diffs + author/committer emails in range
 *   node scripts/check-privacy-hygiene.mjs --staged         Scan staged git diff
 *   node scripts/check-privacy-hygiene.mjs --all            Scan all tracked text files in the repository
 *   node scripts/check-privacy-hygiene.mjs --self-test      Run built-in unit tests for all rules & guards
 *
 * Optional local-only blocklist (never committed to git):
 *   Put one case-insensitive term per line in `.git/pii-blocklist` (lines starting with `#` are comments).
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const ALLOWED_HOME_USERS = new Set([
  "dev",
  "test",
  "user",
  "alice",
  "bob",
  "sam",
  "alex",
  "jordan",
  "you",
  "your-name",
  "yourname",
  "username",
  "runner",
  "ubuntu",
  "ci",
  "builder",
  "admin",
  "root",
  "shared",
  "public",
  "default",
  "guest",
  "example",
  "me",
  "foo",
  "bar",
  "owner",
  "maintainer",
]);

const ALLOWED_COMMIT_EMAIL_DOMAINS = new Set([
  "users.noreply.github.com",
  "noreply.github.com",
  "github.com",
  "example.com",
]);

const BINARY_OR_LOCK_SKIP_RE =
  /(?:^|\/)(?:Cargo\.lock|pnpm-lock\.yaml|package-lock\.json|yarn\.lock)$|\.(?:png|jpe?g|gif|webp|ico|icns|svg|woff2?|ttf|otf|wav|mp3|m4a|flac|ogg|mp4|mov|webm|pdf|zip|tar|gz|dmg|exe|dll|so|dylib|onnx|bin|gguf|pt|pth|safetensors)$/i;

const SYNTHETIC_SECRET_RE =
  /(?:abcdef|012345|123456|example|dummy|fake|test|placeholder|redacted|xxxxxxx|000000)/i;

const SYNTHETIC_SLACK_ID_RE = /^[CTUW](?:0{4,}|12345|01234|99999|AAAA)/;

const HOME_PATH_RE =
  /(?:\/Users\/|\/home\/|C:\\Users\\)([A-Za-z0-9._-]{2,64})/g;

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

const SLACK_ID_RE = /\b[CTUW][0-9A-Z]{8,11}\b/g;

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

  // 1. Local OS home paths with real usernames
  HOME_PATH_RE.lastIndex = 0;
  let m;
  while ((m = HOME_PATH_RE.exec(text)) !== null) {
    const user = m[1];
    const normalized = user.toLowerCase();
    // Skip glob/template/placeholder usernames (e.g. `<username>`, `...`, `$USER`, `dev`)
    if (
      ALLOWED_HOME_USERS.has(normalized) ||
      normalized.startsWith("test") ||
      normalized.startsWith("example") ||
      normalized.startsWith("mock") ||
      normalized.startsWith("fake") ||
      normalized.startsWith("sample") ||
      normalized.startsWith("demo") ||
      normalized.startsWith("your") ||
      /^\.+/.test(user)
    ) {
      continue;
    }
    findings.push({
      file,
      line: lineNumber,
      rule: "local-home-path",
      detail: `Found local home path '${m[0]}' (use synthetic '/Users/dev' or '/Users/test')`,
    });
  }

  // 2. Real secrets / tokens / private keys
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

  // 3. Real Slack workspace/channel/user IDs (must contain >= 2 digits so English words never match)
  SLACK_ID_RE.lastIndex = 0;
  while ((m = SLACK_ID_RE.exec(text)) !== null) {
    const val = m[0];
    const digitCount = (val.match(/\d/g) || []).length;
    if (digitCount < 2 || SYNTHETIC_SLACK_ID_RE.test(val)) {
      continue;
    }
    // Skip uppercase hex hashes / SHA prefixes (all hex chars, no G-Z after prefix)
    if (/^[CF][0-9A-F]{8,11}$/.test(val)) {
      continue;
    }
    findings.push({
      file,
      line: lineNumber,
      rule: "slack-id",
      detail: `Possible Slack ID '${val}' detected`,
    });
  }

  // 4. Optional local unversioned `.git/pii-blocklist` (never echoes the raw term)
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

export function isAllowedCommitEmail(email) {
  const trimmed = (email || "").trim().toLowerCase();
  const at = trimmed.lastIndexOf("@");
  if (at < 0) return false;
  const domain = trimmed.slice(at + 1);
  return ALLOWED_COMMIT_EMAIL_DOMAINS.has(domain);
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
    const shortSha = (sha || "").slice(0, 8);

    if (authorEmail && !isAllowedCommitEmail(authorEmail)) {
      findings.push({
        file: `commit ${shortSha}`,
        line: 0,
        rule: "commit-email",
        detail: `Non-noreply Author email '${authorEmail}' (set git user.email to your @users.noreply.github.com address)`,
      });
    }
    if (
      committerEmail &&
      committerEmail !== authorEmail &&
      !isAllowedCommitEmail(committerEmail)
    ) {
      findings.push({
        file: `commit ${shortSha}`,
        line: 0,
        rule: "commit-email",
        detail: `Non-noreply Committer email '${committerEmail}' (set git user.email to your @users.noreply.github.com address)`,
      });
    }
    if (blocklist.length > 0) {
      const lowerSubj = subject.toLowerCase();
      for (const entry of blocklist) {
        if (lowerSubj.includes(entry.needle)) {
          findings.push({
            file: `commit ${shortSha}`,
            line: 0,
            rule: "local-pii-blocklist",
            detail: `Commit subject matched local .git/pii-blocklist entry #${entry.index}`,
          });
        }
      }
    }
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
  const sampleHome = ["/", "Users", "/jane.doe/code/app"].join(""); // privacy-hygiene:allow
  const sampleGhToken = ["ghp", "_Z9x8C7v6B5n4M3k2J1h0Q9w8E7r6T5y4"].join(""); // privacy-hygiene:allow
  const sampleSlackId = ["C08", "K9M4P2Q7"].join(""); // privacy-hygiene:allow
  assert(
    scanLine({
      file: "a.rs",
      lineNumber: 1,
      text: `let p = "${sampleHome}";`,
    }).some((f) => f.rule === "local-home-path"),
    "real macOS home path should be flagged"
  );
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
      lineNumber: 3,
      text: `let ch = "${sampleSlackId}";`,
    }).some((f) => f.rule === "slack-id"),
    "real Slack channel ID should be flagged"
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
    !isAllowedCommitEmail("person@gmail.com"),
    "personal Gmail commit email should be rejected"
  );

  // Negative/guard cases (must NOT false-positive)
  assert(
    scanLine({
      file: "a.rs",
      lineNumber: 10,
      text: 'let p = "/Users/dev/project" // and /Users/test/repo and /home/alice/x',
    }).length === 0,
    "synthetic placeholder home paths must pass"
  );
  assert(
    scanLine({
      file: "a.rs",
      lineNumber: 11,
      text: "See CONTRIBUTING.md and C01234567 and F0123456789",
    }).length === 0,
    "CONTRIBUTING, synthetic Slack IDs, and hex hashes must pass"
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
      text: 'let p = "/Users/custom_fixture/ok"; // privacy-hygiene:allow',
    }).length === 0,
    "inline privacy-hygiene:allow escape hatch must pass"
  );
  assert(
    isAllowedCommitEmail("14858254+H-Huang@users.noreply.github.com"),
    "GitHub noreply commit email must pass"
  );

  console.log("check-privacy-hygiene self-test: all 10 assertions passed.");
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
