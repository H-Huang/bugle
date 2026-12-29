import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  normalizeCodeLanguage,
  tokenizeCode,
} from "../lib/codeHighlight";

const mockApi = vi.hoisted(() => ({
  copyToClipboard: vi.fn(),
}));

vi.mock("../lib/ipc", () => ({
  api: mockApi,
}));

import MarkdownContent from "../cards/MarkdownContent";

describe("codeHighlight tokenizer", () => {
  it("normalizes common language aliases cleanly", () => {
    expect(normalizeCodeLanguage("py")).toEqual({ id: "python", label: "Python" });
    expect(normalizeCodeLanguage("language-tsx")).toEqual({
      id: "typescript",
      label: "TSX",
    });
    expect(normalizeCodeLanguage("rs")).toEqual({ id: "rust", label: "Rust" });
    expect(normalizeCodeLanguage("postgresql")).toEqual({ id: "sql", label: "SQL" });
    expect(normalizeCodeLanguage("")).toEqual({ id: "plain", label: "Code" });
  });

  it("tokenizes Python with decorators, keywords, strings, comments, and functions without losing text", () => {
    const src = `@lru_cache(maxsize=128)\ndef two_sum(nums: list[int], target: int) -> list[int]:\n    # O(n) hash map\n    seen = {}\n    return [0, 1]`;
    const tokens = tokenizeCode(src, "python");
    expect(tokens.map((t) => t.text).join("")).toBe(src);
    expect(tokens).toContainEqual({ kind: "decorator", text: "@lru_cache" });
    expect(tokens).toContainEqual({ kind: "keyword", text: "def" });
    expect(tokens).toContainEqual({ kind: "function", text: "two_sum" });
    expect(tokens).toContainEqual({ kind: "type", text: "list" });
    expect(tokens).toContainEqual({ kind: "comment", text: "# O(n) hash map" });
    expect(tokens).toContainEqual({ kind: "number", text: "128" });
  });

  it("tokenizes Rust attributes, lifetimes, macros, and types cleanly", () => {
    const src = `#[derive(Debug)]\nfn first<'a>(items: &'a Vec<usize>) -> Option<usize> {\n    println!("len={}", items.len());\n    items.first().copied()\n}`;
    const tokens = tokenizeCode(src, "rust");
    expect(tokens.map((t) => t.text).join("")).toBe(src);
    expect(tokens).toContainEqual({ kind: "decorator", text: "#[derive(Debug)]" });
    expect(tokens).toContainEqual({ kind: "type", text: "'a" });
    expect(tokens).toContainEqual({ kind: "type", text: "Vec" });
    expect(tokens).toContainEqual({ kind: "function", text: "println!" });
    expect(tokens).toContainEqual({ kind: "string", text: '"len={}"' });
  });

  it("tokenizes SQL case-insensitively and JSON keys as properties", () => {
    const sql = "SELECT user_id, COUNT(*) FROM orders -- active\nWHERE total > 100;";
    const sqlTokens = tokenizeCode(sql, "sql");
    expect(sqlTokens.map((t) => t.text).join("")).toBe(sql);
    expect(sqlTokens).toContainEqual({ kind: "keyword", text: "SELECT" });
    expect(sqlTokens).toContainEqual({ kind: "comment", text: "-- active" });
    expect(sqlTokens).toContainEqual({ kind: "number", text: "100" });

    const json = '{"p99_ms": 42, "ok": true}';
    const jsonTokens = tokenizeCode(json, "json");
    expect(jsonTokens.map((t) => t.text).join("")).toBe(json);
    expect(jsonTokens).toContainEqual({ kind: "property", text: '"p99_ms"' });
    expect(jsonTokens).toContainEqual({ kind: "number", text: "42" });
    expect(jsonTokens).toContainEqual({ kind: "keyword", text: "true" });
  });

  it("handles incomplete streaming code gracefully", () => {
    const partial = 'def solve(x):\n    return "unterminated';
    const tokens = tokenizeCode(partial, "python");
    expect(tokens.map((t) => t.text).join("")).toBe(partial);
    expect(tokens).toContainEqual({ kind: "string", text: '"unterminated' });
  });

  it("ignores brackets inside strings in Rust attributes and handles escaped backticks in TS/JS vs Go raw strings", () => {
    const rust = `#[doc = "array [x] and unmatched ]"]\nfn run() {}`;
    const rustTokens = tokenizeCode(rust, "rust");
    expect(rustTokens.map((t) => t.text).join("")).toBe(rust);
    expect(rustTokens).toContainEqual({
      kind: "decorator",
      text: '#[doc = "array [x] and unmatched ]"]',
    });
    expect(rustTokens).toContainEqual({ kind: "keyword", text: "fn" });

    const ts = "const s = `hello \\`world\\``;\nconst n = 42;";
    const tsTokens = tokenizeCode(ts, "typescript");
    expect(tsTokens.map((t) => t.text).join("")).toBe(ts);
    expect(tsTokens).toContainEqual({ kind: "string", text: "`hello \\`world\\``" });
    expect(tsTokens).toContainEqual({ kind: "number", text: "42" });

    const go = "s := `raw \\`\nn := 42";
    const goTokens = tokenizeCode(go, "go");
    expect(goTokens.map((t) => t.text).join("")).toBe(go);
    expect(goTokens).toContainEqual({ kind: "string", text: "`raw \\`" });
    expect(goTokens).toContainEqual({ kind: "number", text: "42" });

    // Trailing backslash right before newline in a single/double-quoted string must stop at \n
    // rather than swallowing the next line as part of the string token.
    const trailingSlash = 'const p = "C:\\foo\\\nconst next = 99;';
    const slashTokens = tokenizeCode(trailingSlash, "typescript");
    expect(slashTokens.map((t) => t.text).join("")).toBe(trailingSlash);
    expect(slashTokens).toContainEqual({ kind: "string", text: '"C:\\foo\\' });
    expect(slashTokens).toContainEqual({ kind: "number", text: "99" });
  });
});

describe("MarkdownContent rich code blocks", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockApi.copyToClipboard.mockResolvedValue(undefined);
  });

  it("does not show Copied when clipboard write rejects", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.copyToClipboard.mockRejectedValueOnce(new Error("clipboard blocked"));
    const navSpy =
      typeof navigator.clipboard?.writeText === "function"
        ? vi
            .spyOn(navigator.clipboard, "writeText")
            .mockRejectedValueOnce(new Error("nav clipboard blocked"))
        : null;
    try {
      const md = "```ts\nconst x = 1;\n```";
      render(<MarkdownContent markdown={md} />);
      await user.click(screen.getByRole("button", { name: "Copy TypeScript code" }));
      expect(screen.queryByText("Copied")).not.toBeInTheDocument();
    } finally {
      navSpy?.mockRestore();
    }
  });

  it("renders a language header, syntax spans, line count, and working Copy button while keeping inline code inline", async () => {
    const user = userEvent.setup({ delay: null });
    const md = [
      "Use `O(n)` space with a hash map:",
      "",
      "```python",
      "def two_sum(nums, target):",
      "    seen = {}",
      "    for i, n in enumerate(nums):",
      "        if target - n in seen:",
      "            return [seen[target - n], i]",
      "        seen[n] = i",
      "```",
    ].join("\n");

    const { container } = render(<MarkdownContent markdown={md} />);

    // Inline code stays plain inline <code>, NOT wrapped in a code block header
    expect(screen.getByText("O(n)").tagName).toBe("CODE");

    // Rich code block renders normalized language badge + line count + highlighted tokens
    expect(screen.getByText("Python")).toBeInTheDocument();
    expect(screen.getByText("6 lines")).toBeInTheDocument();
    expect(container.querySelector(".hud-tok-kw")?.textContent).toBe("def");
    expect(container.querySelector(".hud-tok-fn")?.textContent).toBe("two_sum");

    // Clicking Copy copies exact raw code without trailing markdown newline
    const copyBtn = screen.getByRole("button", { name: "Copy Python code" });
    await user.click(copyBtn);
    expect(mockApi.copyToClipboard).toHaveBeenCalledWith(
      [
        "def two_sum(nums, target):",
        "    seen = {}",
        "    for i, n in enumerate(nums):",
        "        if target - n in seen:",
        "            return [seen[target - n], i]",
        "        seen[n] = i",
      ].join("\n")
    );
    expect(await screen.findByText("Copied")).toBeInTheDocument();
  });

  it("keeps loose ordered lists in a single <ol> and closes CRLF fenced code blocks cleanly", () => {
    const looseListMd = [
      "1. First item",
      "",
      "1. Second item",
      "",
      "1. Third item",
    ].join("\n");

    const { container, rerender } = render(
      <MarkdownContent markdown={looseListMd} streaming />
    );
    expect(container.querySelectorAll("ol")).toHaveLength(1);
    expect(container.querySelectorAll("li")).toHaveLength(3);

    // Transitioning streaming true -> false must preserve the single <ol> without splitting items.
    rerender(<MarkdownContent markdown={looseListMd} streaming={false} />);
    expect(container.querySelectorAll("ol")).toHaveLength(1);
    expect(container.querySelectorAll("li")).toHaveLength(3);

    // CRLF fenced code blocks must close on "```\r\n" rather than swallowing following text.
    const crlfMd = "```ts\r\nconst x = 1;\r\n```\r\n\r\nAfter paragraph";
    rerender(<MarkdownContent markdown={crlfMd} streaming={false} />);
    expect(screen.getByText("TypeScript")).toBeInTheDocument();
    expect(screen.getByText("After paragraph")).toBeInTheDocument();
    expect(container.querySelector("code")?.textContent).not.toContain("After paragraph");
  });
});
