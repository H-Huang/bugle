export type CodeTokenKind =
  | "plain"
  | "keyword"
  | "string"
  | "comment"
  | "number"
  | "type"
  | "function"
  | "property"
  | "decorator"
  | "operator"
  | "diffAdd"
  | "diffDel";

export interface CodeToken {
  kind: CodeTokenKind;
  text: string;
}

export interface NormalizedLanguage {
  id: string;
  label: string;
}

const LANGUAGE_ALIASES: Record<string, NormalizedLanguage> = {
  py: { id: "python", label: "Python" },
  python: { id: "python", label: "Python" },
  python3: { id: "python", label: "Python" },
  ts: { id: "typescript", label: "TypeScript" },
  typescript: { id: "typescript", label: "TypeScript" },
  tsx: { id: "typescript", label: "TSX" },
  js: { id: "javascript", label: "JavaScript" },
  javascript: { id: "javascript", label: "JavaScript" },
  jsx: { id: "javascript", label: "JSX" },
  mjs: { id: "javascript", label: "JavaScript" },
  cjs: { id: "javascript", label: "JavaScript" },
  rs: { id: "rust", label: "Rust" },
  rust: { id: "rust", label: "Rust" },
  go: { id: "go", label: "Go" },
  golang: { id: "go", label: "Go" },
  java: { id: "java", label: "Java" },
  kt: { id: "java", label: "Kotlin" },
  kotlin: { id: "java", label: "Kotlin" },
  cpp: { id: "cpp", label: "C++" },
  "c++": { id: "cpp", label: "C++" },
  cc: { id: "cpp", label: "C++" },
  cxx: { id: "cpp", label: "C++" },
  hpp: { id: "cpp", label: "C++" },
  c: { id: "c", label: "C" },
  h: { id: "c", label: "C" },
  cs: { id: "csharp", label: "C#" },
  csharp: { id: "csharp", label: "C#" },
  "c#": { id: "csharp", label: "C#" },
  sql: { id: "sql", label: "SQL" },
  postgres: { id: "sql", label: "SQL" },
  postgresql: { id: "sql", label: "SQL" },
  mysql: { id: "sql", label: "SQL" },
  sqlite: { id: "sql", label: "SQL" },
  sh: { id: "bash", label: "Bash" },
  bash: { id: "bash", label: "Bash" },
  zsh: { id: "bash", label: "Zsh" },
  shell: { id: "bash", label: "Shell" },
  console: { id: "bash", label: "Shell" },
  json: { id: "json", label: "JSON" },
  jsonc: { id: "json", label: "JSON" },
  yaml: { id: "yaml", label: "YAML" },
  yml: { id: "yaml", label: "YAML" },
  toml: { id: "yaml", label: "TOML" },
  html: { id: "html", label: "HTML" },
  xml: { id: "html", label: "XML" },
  svg: { id: "html", label: "SVG" },
  css: { id: "css", label: "CSS" },
  scss: { id: "css", label: "SCSS" },
  diff: { id: "diff", label: "Diff" },
  patch: { id: "diff", label: "Diff" },
  text: { id: "plain", label: "Text" },
  txt: { id: "plain", label: "Text" },
  plaintext: { id: "plain", label: "Text" },
};

export function normalizeCodeLanguage(
  rawLang?: string | null
): NormalizedLanguage {
  const cleaned = (rawLang ?? "")
    .replace(/^language-/i, "")
    .trim()
    .split(/\s+/)[0]
    ?.toLowerCase();
  if (!cleaned) {
    return { id: "plain", label: "Code" };
  }
  const matched = LANGUAGE_ALIASES[cleaned];
  if (matched) {
    return matched;
  }
  return {
    id: cleaned,
    label: cleaned.length <= 4 ? cleaned.toUpperCase() : cleaned[0].toUpperCase() + cleaned.slice(1),
  };
}

const KEYWORDS_BY_LANG: Record<string, ReadonlySet<string>> = {
  python: new Set([
    "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "False", "finally", "for", "from",
    "global", "if", "import", "in", "is", "lambda", "match", "case", "None",
    "nonlocal", "not", "or", "pass", "raise", "return", "True", "try", "while",
    "with", "yield", "self",
  ]),
  typescript: new Set([
    "abstract", "as", "async", "await", "break", "case", "catch", "class",
    "const", "continue", "debugger", "declare", "default", "delete", "do",
    "else", "enum", "export", "extends", "false", "finally", "for", "from",
    "function", "get", "if", "implements", "import", "in", "infer", "instanceof",
    "interface", "is", "keyof", "let", "module", "namespace", "new", "null",
    "of", "override", "private", "protected", "public", "readonly", "return",
    "satisfies", "set", "static", "super", "switch", "this", "throw", "true",
    "try", "type", "typeof", "undefined", "var", "void", "while", "yield",
  ]),
  javascript: new Set([
    "async", "await", "break", "case", "catch", "class", "const", "continue",
    "debugger", "default", "delete", "do", "else", "export", "extends", "false",
    "finally", "for", "from", "function", "get", "if", "import", "in",
    "instanceof", "let", "new", "null", "of", "return", "set", "static",
    "super", "switch", "this", "throw", "true", "try", "typeof", "undefined",
    "var", "void", "while", "yield",
  ]),
  rust: new Set([
    "as", "async", "await", "break", "const", "continue", "crate", "dyn",
    "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in", "let",
    "loop", "match", "mod", "move", "mut", "pub", "ref", "return", "self",
    "Self", "static", "struct", "super", "trait", "true", "type", "unsafe",
    "use", "where", "while",
  ]),
  go: new Set([
    "break", "case", "chan", "const", "continue", "default", "defer", "else",
    "fallthrough", "false", "for", "func", "go", "goto", "if", "import",
    "interface", "iota", "map", "nil", "package", "range", "return", "select",
    "struct", "switch", "true", "type", "var",
  ]),
  java: new Set([
    "abstract", "assert", "break", "case", "catch", "class", "const",
    "continue", "default", "do", "else", "enum", "extends", "false", "final",
    "finally", "for", "if", "implements", "import", "instanceof", "interface",
    "native", "new", "null", "package", "private", "protected", "public",
    "record", "return", "sealed", "static", "super", "switch", "synchronized",
    "this", "throw", "throws", "transient", "true", "try", "val", "var",
    "volatile", "when", "while", "fun", "object", "override", "data",
  ]),
  cpp: new Set([
    "alignas", "alignof", "and", "auto", "break", "case", "catch", "class",
    "co_await", "co_return", "co_yield", "concept", "const", "consteval",
    "constexpr", "constinit", "continue", "decltype", "default", "delete",
    "do", "else", "enum", "explicit", "export", "extern", "false", "final",
    "for", "friend", "goto", "if", "inline", "mutable", "namespace", "new",
    "noexcept", "nullptr", "operator", "or", "override", "private", "protected",
    "public", "requires", "return", "sizeof", "static", "static_assert",
    "struct", "switch", "template", "this", "throw", "true", "try", "typedef",
    "typename", "union", "using", "virtual", "volatile", "while",
  ]),
  c: new Set([
    "auto", "break", "case", "const", "continue", "default", "do", "else",
    "enum", "extern", "for", "goto", "if", "inline", "NULL", "register",
    "restrict", "return", "sizeof", "static", "struct", "switch", "typedef",
    "union", "volatile", "while", "true", "false",
  ]),
  csharp: new Set([
    "abstract", "as", "async", "await", "base", "break", "case", "catch",
    "checked", "class", "const", "continue", "default", "delegate", "do",
    "else", "enum", "event", "explicit", "extern", "false", "finally", "fixed",
    "for", "foreach", "goto", "if", "implicit", "in", "interface", "internal",
    "is", "lock", "namespace", "new", "null", "operator", "out", "override",
    "params", "private", "protected", "public", "readonly", "record", "ref",
    "return", "sealed", "sizeof", "stackalloc", "static", "struct", "switch",
    "this", "throw", "true", "try", "typeof", "unchecked", "unsafe", "using",
    "var", "virtual", "void", "volatile", "while", "yield",
  ]),
  sql: new Set([
    "select", "from", "where", "join", "inner", "left", "right", "full",
    "outer", "cross", "on", "as", "and", "or", "not", "in", "is", "null",
    "true", "false", "group", "by", "order", "asc", "desc", "having", "limit",
    "offset", "distinct", "insert", "into", "values", "update", "set",
    "delete", "create", "table", "index", "view", "alter", "drop", "with",
    "union", "all", "case", "when", "then", "else", "end", "exists", "between",
    "like", "ilike", "primary", "key", "foreign", "references", "constraint",
    "default", "returning", "over", "partition", "window", "coalesce", "cast",
  ]),
  bash: new Set([
    "if", "then", "else", "elif", "fi", "for", "in", "do", "done", "while",
    "until", "case", "esac", "function", "return", "local", "export", "unset",
    "readonly", "shift", "exit", "break", "continue", "true", "false", "sudo",
  ]),
  json: new Set(["true", "false", "null"]),
  yaml: new Set(["true", "false", "null", "yes", "no", "on", "off"]),
  css: new Set([
    "important", "from", "to", "and", "not", "only", "screen", "media",
    "keyframes", "import", "supports", "layer",
  ]),
};

const BUILTIN_TYPES_BY_LANG: Record<string, ReadonlySet<string>> = {
  python: new Set([
    "int", "float", "str", "bool", "bytes", "list", "dict", "set", "tuple",
    "frozenset", "object", "type", "Any", "Optional", "Union", "Callable",
    "Iterable", "Sequence", "Mapping", "List", "Dict", "Set", "Tuple",
  ]),
  typescript: new Set([
    "string", "number", "boolean", "bigint", "symbol", "unknown", "never",
    "any", "object", "Array", "Record", "Partial", "Required", "Readonly",
    "Pick", "Omit", "Promise", "Map", "Set", "WeakMap", "WeakSet", "Date",
    "Error", "RegExp", "Uint8Array",
  ]),
  javascript: new Set([
    "Array", "Object", "String", "Number", "Boolean", "Promise", "Map", "Set",
    "Date", "Error", "RegExp", "Math", "JSON", "Console",
  ]),
  rust: new Set([
    "bool", "char", "str", "u8", "u16", "u32", "u64", "u128", "usize",
    "i8", "i16", "i32", "i64", "i128", "isize", "f32", "f64", "String",
    "Vec", "Option", "Result", "Box", "Rc", "Arc", "HashMap", "HashSet",
    "BTreeMap", "BTreeSet", "VecDeque", "Cow", "Some", "None", "Ok", "Err",
  ]),
  go: new Set([
    "bool", "byte", "complex64", "complex128", "error", "float32", "float64",
    "int", "int8", "int16", "int32", "int64", "rune", "string", "uint",
    "uint8", "uint16", "uint32", "uint64", "uintptr", "any", "comparable",
  ]),
  java: new Set([
    "boolean", "byte", "char", "double", "float", "int", "long", "short",
    "void", "String", "Integer", "Long", "Double", "Boolean", "Object",
    "List", "ArrayList", "Map", "HashMap", "Set", "HashSet", "Optional",
    "Stream", "Queue", "Deque",
  ]),
  cpp: new Set([
    "bool", "char", "double", "float", "int", "long", "short", "signed",
    "unsigned", "void", "size_t", "uint8_t", "uint16_t", "uint32_t",
    "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t", "string", "vector",
    "unordered_map", "unordered_set", "map", "set", "pair", "tuple", "queue",
    "stack", "deque", "optional", "unique_ptr", "shared_ptr", "std",
  ]),
  c: new Set([
    "bool", "char", "double", "float", "int", "long", "short", "signed",
    "unsigned", "void", "size_t", "ssize_t", "uint8_t", "uint16_t",
    "uint32_t", "uint64_t", "int32_t", "int64_t", "FILE",
  ]),
  csharp: new Set([
    "bool", "byte", "sbyte", "char", "decimal", "double", "float", "int",
    "uint", "long", "ulong", "short", "ushort", "string", "object", "dynamic",
    "List", "Dictionary", "HashSet", "Task", "IEnumerable", "Span",
  ]),
  sql: new Set([
    "int", "integer", "bigint", "smallint", "serial", "bigserial", "numeric",
    "decimal", "real", "float", "double", "boolean", "bool", "text",
    "varchar", "char", "uuid", "json", "jsonb", "date", "time", "timestamp",
    "timestamptz", "interval", "bytea",
  ]),
};

const HASH_COMMENT_LANGS = new Set(["python", "bash", "yaml"]);
const SLASH_COMMENT_LANGS = new Set([
  "typescript",
  "javascript",
  "rust",
  "go",
  "java",
  "cpp",
  "c",
  "csharp",
  "css",
  "json",
]);

function isIdentStart(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return (
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    code === 95 ||
    code === 36
  );
}

function isIdentPart(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return (
    isIdentStart(ch) ||
    (code >= 48 && code <= 57)
  );
}

function isDigit(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return code >= 48 && code <= 57;
}

function pushToken(tokens: CodeToken[], kind: CodeTokenKind, text: string) {
  if (!text) return;
  const last = tokens[tokens.length - 1];
  if (last && last.kind === kind) {
    last.text += text;
  } else {
    tokens.push({ kind, text });
  }
}

function tokenizeDiff(code: string): CodeToken[] {
  const tokens: CodeToken[] = [];
  const lines = code.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const suffix = i < lines.length - 1 ? "\n" : "";
    if (line.startsWith("@@")) {
      pushToken(tokens, "type", line + suffix);
    } else if (line.startsWith("+++") || line.startsWith("---")) {
      pushToken(tokens, "comment", line + suffix);
    } else if (line.startsWith("+")) {
      pushToken(tokens, "diffAdd", line + suffix);
    } else if (line.startsWith("-")) {
      pushToken(tokens, "diffDel", line + suffix);
    } else {
      pushToken(tokens, "plain", line + suffix);
    }
  }
  return tokens;
}

function tokenizeHtml(code: string): CodeToken[] {
  const tokens: CodeToken[] = [];
  let i = 0;
  const n = code.length;

  while (i < n) {
    if (code.startsWith("<!--", i)) {
      const end = code.indexOf("-->", i + 4);
      const stop = end === -1 ? n : end + 3;
      pushToken(tokens, "comment", code.slice(i, stop));
      i = stop;
      continue;
    }

    if (code[i] === "<") {
      let j = i + 1;
      if (j < n && (code[j] === "/" || code[j] === "!")) {
        j += 1;
      }
      const tagStart = j;
      while (j < n && /[A-Za-z0-9:_-]/.test(code[j])) {
        j += 1;
      }
      if (j > tagStart) {
        pushToken(tokens, "operator", code.slice(i, tagStart));
        pushToken(tokens, "keyword", code.slice(tagStart, j));
        i = j;
        // Scan attributes until '>'
        while (i < n && code[i] !== ">") {
          if (code[i] === '"' || code[i] === "'") {
            const quote = code[i];
            let k = i + 1;
            while (k < n && code[k] !== quote) k += 1;
            const stop = k < n ? k + 1 : n;
            pushToken(tokens, "string", code.slice(i, stop));
            i = stop;
          } else if (/[A-Za-z_:@-]/.test(code[i])) {
            let k = i + 1;
            while (k < n && /[A-Za-z0-9_.:@-]/.test(code[k])) k += 1;
            pushToken(tokens, "property", code.slice(i, k));
            i = k;
          } else if (code[i] === "=" || code[i] === "/") {
            pushToken(tokens, "operator", code[i]);
            i += 1;
          } else {
            pushToken(tokens, "plain", code[i]);
            i += 1;
          }
        }
        if (i < n && code[i] === ">") {
          pushToken(tokens, "operator", ">");
          i += 1;
        }
        continue;
      }
    }

    pushToken(tokens, "plain", code[i]);
    i += 1;
  }

  return tokens;
}

/**
 * Fast single-pass syntax tokenizer for HUD markdown code blocks.
 * Always O(N), gracefully handles incomplete streaming code, and merges
 * consecutive tokens of the same kind to keep DOM nodes minimal.
 */
export function tokenizeCode(
  code: string,
  rawLanguage?: string | null
): CodeToken[] {
  if (!code) return [];
  const { id: lang } = normalizeCodeLanguage(rawLanguage);

  if (lang === "plain") {
    return [{ kind: "plain", text: code }];
  }
  if (lang === "diff") {
    return tokenizeDiff(code);
  }
  if (lang === "html") {
    return tokenizeHtml(code);
  }

  const keywords = KEYWORDS_BY_LANG[lang];
  const types = BUILTIN_TYPES_BY_LANG[lang];
  const supportsHashComments = HASH_COMMENT_LANGS.has(lang);
  const supportsSlashComments = SLASH_COMMENT_LANGS.has(lang);
  const supportsSqlComments = lang === "sql";
  const isSql = lang === "sql";
  const isJson = lang === "json";
  const isYaml = lang === "yaml";
  const isRust = lang === "rust";
  const isPython = lang === "python";
  const isCPreprocessor = lang === "c" || lang === "cpp";

  const tokens: CodeToken[] = [];
  const n = code.length;
  let i = 0;

  while (i < n) {
    const ch = code[i];
    const next = i + 1 < n ? code[i + 1] : "";

    // 1. Line & block comments
    if (supportsSlashComments && ch === "/" && next === "/") {
      const end = code.indexOf("\n", i + 2);
      const stop = end === -1 ? n : end;
      pushToken(tokens, "comment", code.slice(i, stop));
      i = stop;
      continue;
    }
    if ((supportsSlashComments || supportsSqlComments) && ch === "/" && next === "*") {
      const end = code.indexOf("*/", i + 2);
      const stop = end === -1 ? n : end + 2;
      pushToken(tokens, "comment", code.slice(i, stop));
      i = stop;
      continue;
    }
    if (supportsHashComments && ch === "#") {
      const end = code.indexOf("\n", i + 1);
      const stop = end === -1 ? n : end;
      pushToken(tokens, "comment", code.slice(i, stop));
      i = stop;
      continue;
    }
    if (supportsSqlComments && ch === "-" && next === "-") {
      const end = code.indexOf("\n", i + 2);
      const stop = end === -1 ? n : end;
      pushToken(tokens, "comment", code.slice(i, stop));
      i = stop;
      continue;
    }

    // 2. C/C++ preprocessor directives (#include, #define, etc.)
    if (isCPreprocessor && ch === "#") {
      let j = i + 1;
      while (j < n && (code[j] === " " || code[j] === "\t")) j += 1;
      while (j < n && isIdentPart(code[j])) j += 1;
      pushToken(tokens, "decorator", code.slice(i, j));
      i = j;
      continue;
    }

    // 3. Rust attributes (#[...], #![...])
    if (isRust && ch === "#" && (next === "[" || (next === "!" && code[i + 2] === "["))) {
      let j = i + (next === "!" ? 3 : 2);
      let depth = 1;
      while (j < n && depth > 0) {
        const c = code[j];
        if (c === '"') {
          j += 1;
          while (j < n) {
            if (code[j] === "\\") {
              j += 2;
              continue;
            }
            if (code[j] === '"') {
              j += 1;
              break;
            }
            j += 1;
          }
          continue;
        }
        if (c === "'" && j + 2 < n && (code[j + 1] === "\\" || code[j + 2] === "'")) {
          j += code[j + 1] === "\\" ? 3 : 2;
          while (j < n && code[j] !== "'" && code[j] !== "\n") j += 1;
          if (j < n && code[j] === "'") j += 1;
          continue;
        }
        if (c === "[") depth += 1;
        else if (c === "]") depth -= 1;
        j += 1;
      }
      pushToken(tokens, "decorator", code.slice(i, Math.min(j, n)));
      i = Math.min(j, n);
      continue;
    }

    // 4. Decorators (@foo in Python / TS / Java) & CSS @rules
    if (
      ch === "@" &&
      (isPython || lang === "typescript" || lang === "java" || lang === "css") &&
      next &&
      isIdentStart(next)
    ) {
      let j = i + 1;
      while (j < n && (isIdentPart(code[j]) || code[j] === ".")) j += 1;
      pushToken(tokens, "decorator", code.slice(i, j));
      i = j;
      continue;
    }

    // 5. Python triple-quoted strings ("""...""" or '''...''')
    if (
      isPython &&
      (ch === '"' || ch === "'") &&
      code[i + 1] === ch &&
      code[i + 2] === ch
    ) {
      const triple = ch + ch + ch;
      let j = i + 3;
      while (j < n) {
        if (code[j] === "\\") {
          j += 2;
          continue;
        }
        if (code.startsWith(triple, j)) {
          j += 3;
          break;
        }
        j += 1;
      }
      pushToken(tokens, "string", code.slice(i, Math.min(j, n)));
      i = Math.min(j, n);
      continue;
    }

    // 6. Rust lifetimes ('a, 'static) vs char literals ('x')
    if (isRust && ch === "'" && next && isIdentStart(next)) {
      let j = i + 1;
      while (j < n && isIdentPart(code[j])) j += 1;
      // If not closed by a matching single quote right after 1 char, treat as lifetime
      if (code[j] !== "'") {
        pushToken(tokens, "type", code.slice(i, j));
        i = j;
        continue;
      }
    }

    // 7. Strings ("...", '...', `...`)
    if (ch === '"' || ch === "'" || (ch === "`" && (lang === "typescript" || lang === "javascript" || lang === "go" || lang === "bash"))) {
      let j = i + 1;
      const allowBackslashEscape = !(ch === "`" && lang === "go");
      while (j < n) {
        if (allowBackslashEscape && code[j] === "\\") {
          j += 2;
          continue;
        }
        if (code[j] === ch) {
          j += 1;
          break;
        }
        // Single/double quotes don't span newlines except template literals
        if (code[j] === "\n" && ch !== "`") {
          break;
        }
        j += 1;
      }
      const stop = Math.min(j, n);
      const rawStr = code.slice(i, stop);
      // In JSON, quoted keys followed by ':' render as property tokens
      if (isJson && ch === '"') {
        let look = stop;
        while (look < n && (code[look] === " " || code[look] === "\t")) look += 1;
        if (code[look] === ":") {
          pushToken(tokens, "property", rawStr);
          i = stop;
          continue;
        }
      }
      pushToken(tokens, "string", rawStr);
      i = stop;
      continue;
    }

    // 8. Bash variables ($VAR, ${VAR})
    if (lang === "bash" && ch === "$") {
      let j = i + 1;
      if (code[j] === "{") {
        const close = code.indexOf("}", j + 1);
        j = close === -1 ? n : close + 1;
      } else {
        while (j < n && isIdentPart(code[j])) j += 1;
      }
      if (j > i + 1) {
        pushToken(tokens, "property", code.slice(i, j));
        i = j;
        continue;
      }
    }

    // 9. Numbers (hex, binary, floats, underscores)
    if (isDigit(ch) || (ch === "." && next && isDigit(next))) {
      let j = i;
      if (ch === "0" && (next === "x" || next === "X" || next === "b" || next === "B" || next === "o" || next === "O")) {
        j += 2;
        while (j < n && /[0-9a-fA-F_]/.test(code[j])) j += 1;
      } else {
        while (j < n && (isDigit(code[j]) || code[j] === "_")) j += 1;
        if (j < n && code[j] === "." && j + 1 < n && isDigit(code[j + 1])) {
          j += 1;
          while (j < n && (isDigit(code[j]) || code[j] === "_")) j += 1;
        }
        if (j < n && (code[j] === "e" || code[j] === "E")) {
          let exp = j + 1;
          if (exp < n && (code[exp] === "+" || code[exp] === "-")) exp += 1;
          if (exp < n && isDigit(code[exp])) {
            j = exp + 1;
            while (j < n && (isDigit(code[j]) || code[j] === "_")) j += 1;
          }
        }
      }
      // Optional numeric suffix like 42usize, 100ms, 10px
      if (lang === "rust" || lang === "css" || lang === "cpp") {
        while (j < n && /[A-Za-z0-9%]/.test(code[j])) j += 1;
      }
      pushToken(tokens, "number", code.slice(i, j));
      i = j;
      continue;
    }

    // 10. Identifiers: keywords, types, YAML/CSS keys, function calls
    if (isIdentStart(ch)) {
      let j = i + 1;
      while (j < n && (isIdentPart(code[j]) || ((isYaml || lang === "css") && code[j] === "-"))) {
        j += 1;
      }
      const word = code.slice(i, j);
      const lookup = isSql ? word.toLowerCase() : word;

      // Peek next non-space char to detect function calls or YAML/CSS keys
      let look = j;
      while (look < n && (code[look] === " " || code[look] === "\t")) look += 1;

      if (isYaml && code[look] === ":") {
        pushToken(tokens, "property", word);
      } else if (lang === "css" && code[look] === ":") {
        pushToken(tokens, "property", word);
      } else if (keywords?.has(lookup)) {
        pushToken(tokens, "keyword", word);
      } else if (types?.has(lookup)) {
        pushToken(tokens, "type", word);
      } else if (isRust && code[j] === "!") {
        // Rust macro invocation (println!, vec!, format!)
        pushToken(tokens, "function", word + "!");
        i = j + 1;
        continue;
      } else if (code[look] === "(") {
        pushToken(tokens, "function", word);
      } else if (
        !isSql &&
        !isYaml &&
        !isJson &&
        word.length >= 2 &&
        word[0] >= "A" &&
        word[0] <= "Z" &&
        /[a-z]/.test(word)
      ) {
        // PascalCase type/class name (e.g. TreeNode, HttpClient, UserProfile)
        pushToken(tokens, "type", word);
      } else {
        pushToken(tokens, "plain", word);
      }
      i = j;
      continue;
    }

    // 11. Operators
    if ("=+-*/%<>!&|^~?:".includes(ch)) {
      pushToken(tokens, "operator", ch);
      i += 1;
      continue;
    }

    // 12. Everything else (whitespace, punctuation, brackets)
    pushToken(tokens, "plain", ch);
    i += 1;
  }

  return tokens;
}
