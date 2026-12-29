import {
  isValidElement,
  memo,
  useMemo,
  type ComponentPropsWithoutRef,
  type ReactNode,
} from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { openUrl } from "@tauri-apps/plugin-opener";
import { Check, Copy } from "lucide-react";
import {
  normalizeCodeLanguage,
  tokenizeCode,
  type CodeTokenKind,
} from "../lib/codeHighlight";
import { useTransientFlag } from "../lib/hooks";
import { api } from "../lib/ipc";

const REMARK_PLUGINS = [remarkGfm];

const SAFE_URL_PROTOCOLS = new Set(["http:", "https:", "mailto:"]);

function isSafeExternalUrl(href?: string): href is string {
  if (!href) return false;
  try {
    const parsed = new URL(href);
    return SAFE_URL_PROTOCOLS.has(parsed.protocol);
  } catch {
    return false;
  }
}

function SafeLink({
  href,
  children,
  ...rest
}: ComponentPropsWithoutRef<"a">) {
  const safe = isSafeExternalUrl(href);
  return (
    <a
      {...rest}
      href={safe ? href : undefined}
      rel="noopener noreferrer"
      onClick={(e) => {
        e.preventDefault();
        if (safe) {
          void openUrl(href).catch(() => {});
        }
      }}
    >
      {children}
    </a>
  );
}

const TOKEN_CLASS_BY_KIND: Record<CodeTokenKind, string | null> = {
  plain: null,
  keyword: "hud-tok-kw",
  string: "hud-tok-str",
  comment: "hud-tok-cmt",
  number: "hud-tok-num",
  type: "hud-tok-type",
  function: "hud-tok-fn",
  property: "hud-tok-prop",
  decorator: "hud-tok-dec",
  operator: "hud-tok-op",
  diffAdd: "hud-tok-add",
  diffDel: "hud-tok-del",
};

function extractTextContent(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") {
    return String(node);
  }
  if (Array.isArray(node)) {
    return node.map(extractTextContent).join("");
  }
  if (isValidElement<{ children?: ReactNode }>(node)) {
    return extractTextContent(node.props.children);
  }
  return "";
}

const CodeBlock = memo(function CodeBlock({
  code,
  language,
}: {
  code: string;
  language?: string | null;
}) {
  const [copied, triggerCopied] = useTransientFlag(1400);
  const normalizedLang = useMemo(
    () => normalizeCodeLanguage(language),
    [language]
  );
  // Trim a single trailing newline added by CommonMark fenced code blocks
  const displayCode = useMemo(
    () => (code.endsWith("\n") ? code.slice(0, -1) : code),
    [code]
  );
  const lineCount = useMemo(
    () => (displayCode ? displayCode.split("\n").length : 0),
    [displayCode]
  );
  const tokens = useMemo(
    () => tokenizeCode(displayCode, normalizedLang.id),
    [displayCode, normalizedLang.id]
  );

  const handleCopy = async () => {
    if (!displayCode) return;
    let ok = false;
    try {
      await api.copyToClipboard(displayCode);
      ok = true;
    } catch {
      try {
        if (navigator.clipboard?.writeText) {
          await navigator.clipboard.writeText(displayCode);
          ok = true;
        }
      } catch {
        // Ignore clipboard failure
      }
    }
    if (ok) {
      triggerCopied();
    }
  };

  return (
    <div className="hud-code-block" data-code-lang={normalizedLang.id}>
      <div className="hud-code-header">
        <div className="flex items-center gap-2 min-w-0">
          <span className="text-[10px] font-semibold tracking-wide text-slate-300">
            {normalizedLang.label}
          </span>
          {lineCount >= 4 && (
            <span className="text-[9.5px] text-slate-500">
              {lineCount} lines
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={handleCopy}
          aria-label={`Copy ${normalizedLang.label} code`}
          title={copied ? "Copied!" : "Copy code"}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium text-slate-300 transition hover:bg-white/10 hover:text-white"
        >
          {copied ? (
            <>
              <Check className="h-3 w-3 text-emerald-400" />
              <span className="text-emerald-300">Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3 w-3" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <pre className="hud-code-pre hud-scroll">
        <code>
          {tokens.map((tok, idx) => {
            const cls = TOKEN_CLASS_BY_KIND[tok.kind];
            return cls ? (
              <span key={idx} className={cls}>
                {tok.text}
              </span>
            ) : (
              tok.text
            );
          })}
        </code>
      </pre>
    </div>
  );
});

function RichPre({ children, ...rest }: ComponentPropsWithoutRef<"pre">) {
  // CommonMark fenced code renders <pre><code className="language-xxx">...</code></pre>.
  const child = Array.isArray(children) ? children[0] : children;
  if (
    isValidElement<{ className?: string; children?: ReactNode }>(child) &&
    child.type === "code"
  ) {
    const langMatch = /language-([^\s]+)/i.exec(child.props.className ?? "");
    const rawCode = extractTextContent(child.props.children);
    return <CodeBlock code={rawCode} language={langMatch?.[1] ?? null} />;
  }
  return <pre {...rest}>{children}</pre>;
}

const MARKDOWN_COMPONENTS: Components = {
  a: SafeLink,
  pre: RichPre,
  // Never emit <img> elements from LLM/tool markdown — prevents zero-click outbound network
  // tracking pixels or prompt-injected data exfiltration via image URLs.
  img: ({ alt }) => (alt ? <span>{alt}</span> : null),
};

/**
 * Splits markdown into top-level paragraph/fence blocks on blank lines outside
 * fenced code blocks (` ``` ` or `~~~`). Only used while actively streaming so
 * completed prefix blocks stay memoized and each token delta re-parses only
 * the active tail block.
 */
const LIST_ITEM_START_RE = /^[ ]{0,3}(?:[-*+]|\d{1,9}[.)])[ \t]/;

function splitMarkdownBlocks(src: string): string[] {
  const blocks: string[] = [];
  const lines = src.split("\n");
  let current: string[] = [];
  let currentHasListItem = false;
  let fenceChar: "`" | "~" | null = null;
  let fenceLen = 0;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trimStart();

    if (fenceChar !== null) {
      current.push(line);
      // CommonMark closing fence: up to 3 leading spaces, at least `fenceLen` of the same
      // char, followed only by optional horizontal whitespace (and optional `\r` for CRLF).
      const closeMatch = /^[ ]{0,3}(`{3,}|~{3,})[ \t]*\r?$/.exec(line);
      if (
        closeMatch &&
        closeMatch[1][0] === fenceChar &&
        closeMatch[1].length >= fenceLen
      ) {
        fenceChar = null;
        fenceLen = 0;
      }
      continue;
    }

    // CommonMark opening fence: at most 3 leading spaces (4+ spaces is an indented code block).
    const fenceMatch = /^[ ]{0,3}(`{3,}|~{3,})/.exec(line);
    if (fenceMatch) {
      const marker = fenceMatch[1];
      // Backtick info strings cannot contain backticks in CommonMark.
      const info = line.slice(fenceMatch[0].length);
      if (marker[0] === "~" || !info.includes("`")) {
        fenceChar = marker[0] as "`" | "~";
        fenceLen = marker.length;
      }
      current.push(line);
      continue;
    }

    if (trimmed === "" && current.length > 0) {
      // Peek ahead: keep indented continuations (multi-paragraph list item / indented code)
      // and consecutive loose list items (`1. ...\n\n1. ...` or `- ...\n\n- ...`) in the
      // same block so auto-numbering and `<ol>`/`<ul>` semantics remain intact.
      let nextIdx = i + 1;
      while (nextIdx < lines.length && lines[nextIdx].trim() === "") {
        nextIdx += 1;
      }
      if (
        nextIdx < lines.length &&
        (/^[ \t]+\S/.test(lines[nextIdx]) ||
          (currentHasListItem && LIST_ITEM_START_RE.test(lines[nextIdx])))
      ) {
        current.push(line);
        continue;
      }
      blocks.push(current.join("\n"));
      current = [];
      currentHasListItem = false;
      continue;
    }

    if (LIST_ITEM_START_RE.test(line)) {
      currentHasListItem = true;
    }
    current.push(line);
  }

  if (current.length > 0) {
    blocks.push(current.join("\n"));
  }

  return blocks.length > 0 ? blocks : [src];
}

const MarkdownBlock = memo(function MarkdownBlock({ text }: { text: string }) {
  return (
    <ReactMarkdown
      remarkPlugins={REMARK_PLUGINS}
      components={MARKDOWN_COMPONENTS}
    >
      {text}
    </ReactMarkdown>
  );
});

interface Props {
  markdown: string;
  streaming?: boolean;
}

// Cross-block CommonMark constructs whose references may live in a different block
// than their usage (reference link definitions `[id]: url` and GFM footnotes `[^id]: ...`).
const CROSS_BLOCK_MARKDOWN_RE = /^ {0,3}\[\^?[^\]]+\]:/m;

export const MarkdownContent = memo(function MarkdownContent({
  markdown,
  streaming = false,
}: Props) {
  const blocks = useMemo(() => {
    // Only collapse back to a single ReactMarkdown pass on completion when the document
    // contains cross-block reference links or footnotes; otherwise keep the split blocks
    // so stream completion doesn't unmount, re-parse, and re-highlight every CodeBlock.
    if (!streaming && CROSS_BLOCK_MARKDOWN_RE.test(markdown)) {
      return [markdown];
    }
    return splitMarkdownBlocks(markdown);
  }, [markdown, streaming]);

  return (
    <>
      {blocks.map((block, idx) => (
        <MarkdownBlock key={idx} text={block} />
      ))}
    </>
  );
});

export default MarkdownContent;
