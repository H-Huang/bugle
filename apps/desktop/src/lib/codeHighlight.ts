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

function isIdentStartCode(code: number): boolean {
  return (
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    code === 95 || // _
    code === 36 // $
  );
}

function isIdentPartCode(code: number): boolean {
  return isIdentStartCode(code) || (code >= 48 && code <= 57);
}

function isDigitCode(code: number): boolean {
  return code >= 48 && code <= 57;
}

function isHexOrUnderscoreCode(code: number): boolean {
  return (
    (code >= 48 && code <= 57) ||
    (code >= 65 && code <= 70) ||
    (code >= 97 && code <= 102) ||
    code === 95
  );
}

function isAlnumPercentCode(code: number): boolean {
  return (
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    (code >= 48 && code <= 57) ||
    code === 37 // %
  );
}

function isHtmlTagCharCode(code: number): boolean {
  return (
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    (code >= 48 && code <= 57) ||
    code === 58 || // :
    code === 95 || // _
    code === 45 // -
  );
}

function isHtmlAttrStartCode(code: number): boolean {
  return (
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    code === 95 || // _
    code === 58 || // :
    code === 64 || // @
    code === 45 // -
  );
}

function isHtmlAttrPartCode(code: number): boolean {
  return (
    isHtmlAttrStartCode(code) ||
    (code >= 48 && code <= 57) ||
    code === 46 // .
  );
}

function hasLowerAscii(word: string): boolean {
  for (let k = 0; k < word.length; k++) {
    const c = word.charCodeAt(k);
    if (c >= 97 && c <= 122) return true;
  }
  return false;
}

function isOperatorCode(code: number): boolean {
  switch (code) {
    case 61: // =
    case 43: // +
    case 45: // -
    case 42: // *
    case 47: // /
    case 37: // %
    case 60: // <
    case 62: // >
    case 33: // !
    case 38: // &
    case 124: // |
    case 94: // ^
    case 126: // ~
    case 63: // ?
    case 58: // :
      return true;
    default:
      return false;
  }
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
  let plainStart = -1;

  const flushPlain = (end: number) => {
    if (plainStart !== -1 && end > plainStart) {
      pushToken(tokens, "plain", code.slice(plainStart, end));
    }
    plainStart = -1;
  };

  while (i < n) {
    const c = code.charCodeAt(i);
    if (c !== 60 /* < */) {
      if (plainStart === -1) plainStart = i;
      const nextLt = code.indexOf("<", i + 1);
      i = nextLt === -1 ? n : nextLt;
      continue;
    }

    if (code.startsWith("<!--", i)) {
      flushPlain(i);
      const end = code.indexOf("-->", i + 4);
      const stop = end === -1 ? n : end + 3;
      pushToken(tokens, "comment", code.slice(i, stop));
      i = stop;
      continue;
    }

    let j = i + 1;
    if (j < n && (code.charCodeAt(j) === 47 /* / */ || code.charCodeAt(j) === 33 /* ! */)) {
      j += 1;
    }
    const tagStart = j;
    while (j < n && isHtmlTagCharCode(code.charCodeAt(j))) {
      j += 1;
    }
    if (j > tagStart) {
      flushPlain(i);
      pushToken(tokens, "operator", code.slice(i, tagStart));
      pushToken(tokens, "keyword", code.slice(tagStart, j));
      i = j;
      // Scan attributes until '>'
      let attrPlainStart = -1;
      const flushAttrPlain = (end: number) => {
        if (attrPlainStart !== -1 && end > attrPlainStart) {
          pushToken(tokens, "plain", code.slice(attrPlainStart, end));
        }
        attrPlainStart = -1;
      };
      while (i < n) {
        const ac = code.charCodeAt(i);
        if (ac === 62 /* > */) break;
        if (ac === 34 /* " */ || ac === 39 /* ' */) {
          flushAttrPlain(i);
          const endQ = code.indexOf(ac === 34 ? '"' : "'", i + 1);
          const stop = endQ === -1 ? n : endQ + 1;
          pushToken(tokens, "string", code.slice(i, stop));
          i = stop;
        } else if (isHtmlAttrStartCode(ac)) {
          flushAttrPlain(i);
          let k = i + 1;
          while (k < n && isHtmlAttrPartCode(code.charCodeAt(k))) k += 1;
          pushToken(tokens, "property", code.slice(i, k));
          i = k;
        } else if (ac === 61 /* = */ || ac === 47 /* / */) {
          flushAttrPlain(i);
          pushToken(tokens, "operator", ac === 61 ? "=" : "/");
          i += 1;
        } else {
          if (attrPlainStart === -1) attrPlainStart = i;
          i += 1;
        }
      }
      flushAttrPlain(i);
      if (i < n && code.charCodeAt(i) === 62 /* > */) {
        pushToken(tokens, "operator", ">");
        i += 1;
      }
      continue;
    }

    if (plainStart === -1) plainStart = i;
    i += 1;
  }

  flushPlain(n);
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
  const isCss = lang === "css";
  const isBash = lang === "bash";
  const isCPreprocessor = lang === "c" || lang === "cpp";
  const supportsDecorators =
    isPython || lang === "typescript" || lang === "java" || isCss;
  const supportsBackticks =
    lang === "typescript" || lang === "javascript" || lang === "go" || isBash;
  const supportsNumericSuffix = isRust || isCss || lang === "cpp";

  const tokens: CodeToken[] = [];
  const n = code.length;
  let i = 0;
  let plainStart = -1;

  const flushPlain = (end: number) => {
    if (plainStart !== -1 && end > plainStart) {
      pushToken(tokens, "plain", code.slice(plainStart, end));
    }
    plainStart = -1;
  };

  while (i < n) {
    const c = code.charCodeAt(i);
    const next = i + 1 < n ? code.charCodeAt(i + 1) : 0;

    // 1. Line & block comments
    if (c === 47 /* / */) {
      if (supportsSlashComments && next === 47 /* / */) {
        flushPlain(i);
        const end = code.indexOf("\n", i + 2);
        const stop = end === -1 ? n : end;
        pushToken(tokens, "comment", code.slice(i, stop));
        i = stop;
        continue;
      }
      if ((supportsSlashComments || supportsSqlComments) && next === 42 /* * */) {
        flushPlain(i);
        const end = code.indexOf("*/", i + 2);
        const stop = end === -1 ? n : end + 2;
        pushToken(tokens, "comment", code.slice(i, stop));
        i = stop;
        continue;
      }
    }
    if (c === 35 /* # */) {
      if (supportsHashComments) {
        flushPlain(i);
        const end = code.indexOf("\n", i + 1);
        const stop = end === -1 ? n : end;
        pushToken(tokens, "comment", code.slice(i, stop));
        i = stop;
        continue;
      }
      // 2. C/C++ preprocessor directives (#include, #define, etc.)
      if (isCPreprocessor) {
        flushPlain(i);
        let j = i + 1;
        while (j < n && (code.charCodeAt(j) === 32 || code.charCodeAt(j) === 9)) j += 1;
        while (j < n && isIdentPartCode(code.charCodeAt(j))) j += 1;
        pushToken(tokens, "decorator", code.slice(i, j));
        i = j;
        continue;
      }
      // 3. Rust attributes (#[...], #![...])
      if (isRust && (next === 91 /* [ */ || (next === 33 /* ! */ && i + 2 < n && code.charCodeAt(i + 2) === 91))) {
        flushPlain(i);
        let j = i + (next === 33 ? 3 : 2);
        let depth = 1;
        while (j < n && depth > 0) {
          const rc = code.charCodeAt(j);
          if (rc === 34 /* " */) {
            j += 1;
            while (j < n) {
              const sc = code.charCodeAt(j);
              if (sc === 92 /* \ */) {
                j += 2;
                continue;
              }
              if (sc === 34) {
                j += 1;
                break;
              }
              j += 1;
            }
            continue;
          }
          if (
            rc === 39 /* ' */ &&
            j + 2 < n &&
            (code.charCodeAt(j + 1) === 92 || code.charCodeAt(j + 2) === 39)
          ) {
            j += code.charCodeAt(j + 1) === 92 ? 3 : 2;
            while (j < n && code.charCodeAt(j) !== 39 && code.charCodeAt(j) !== 10) j += 1;
            if (j < n && code.charCodeAt(j) === 39) j += 1;
            continue;
          }
          if (rc === 91 /* [ */) depth += 1;
          else if (rc === 93 /* ] */) depth -= 1;
          j += 1;
        }
        const stop = j < n ? j : n;
        pushToken(tokens, "decorator", code.slice(i, stop));
        i = stop;
        continue;
      }
    }
    if (supportsSqlComments && c === 45 /* - */ && next === 45 /* - */) {
      flushPlain(i);
      const end = code.indexOf("\n", i + 2);
      const stop = end === -1 ? n : end;
      pushToken(tokens, "comment", code.slice(i, stop));
      i = stop;
      continue;
    }

    // 4. Decorators (@foo in Python / TS / Java) & CSS @rules
    if (c === 64 /* @ */ && supportsDecorators && next !== 0 && isIdentStartCode(next)) {
      flushPlain(i);
      let j = i + 1;
      while (j < n && (isIdentPartCode(code.charCodeAt(j)) || code.charCodeAt(j) === 46 /* . */)) j += 1;
      pushToken(tokens, "decorator", code.slice(i, j));
      i = j;
      continue;
    }

    // 5. Python triple-quoted strings ("""...""" or '''...''')
    if (
      isPython &&
      (c === 34 || c === 39) &&
      next === c &&
      i + 2 < n &&
      code.charCodeAt(i + 2) === c
    ) {
      flushPlain(i);
      const triple = c === 34 ? '"""' : "'''";
      let j = i + 3;
      while (j < n) {
        if (code.charCodeAt(j) === 92 /* \ */) {
          j += 2;
          continue;
        }
        if (code.startsWith(triple, j)) {
          j += 3;
          break;
        }
        j += 1;
      }
      const stop = j < n ? j : n;
      pushToken(tokens, "string", code.slice(i, stop));
      i = stop;
      continue;
    }

    // 6. Rust lifetimes ('a, 'static) vs char literals ('x')
    if (isRust && c === 39 /* ' */ && next !== 0 && isIdentStartCode(next)) {
      let j = i + 1;
      while (j < n && isIdentPartCode(code.charCodeAt(j))) j += 1;
      // If not closed by a matching single quote right after 1 char, treat as lifetime
      if (j >= n || code.charCodeAt(j) !== 39) {
        flushPlain(i);
        pushToken(tokens, "type", code.slice(i, j));
        i = j;
        continue;
      }
    }

    // 7. Strings ("...", '...', `...`)
    if (c === 34 || c === 39 || (c === 96 /* ` */ && supportsBackticks)) {
      flushPlain(i);
      let j = i + 1;
      const allowBackslashEscape = !(c === 96 && lang === "go");
      while (j < n) {
        const sc = code.charCodeAt(j);
        if (allowBackslashEscape && sc === 92 /* \ */) {
          if (c !== 96 && j + 1 < n && code.charCodeAt(j + 1) === 10 /* \n */) {
            j += 1;
            break;
          }
          j += 2;
          continue;
        }
        if (sc === c) {
          j += 1;
          break;
        }
        // Single/double quotes don't span newlines except template literals
        if (sc === 10 /* \n */ && c !== 96) {
          break;
        }
        j += 1;
      }
      const stop = j < n ? j : n;
      const rawStr = code.slice(i, stop);
      // In JSON, quoted keys followed by ':' render as property tokens
      if (isJson && c === 34) {
        let look = stop;
        while (look < n && (code.charCodeAt(look) === 32 || code.charCodeAt(look) === 9)) look += 1;
        if (look < n && code.charCodeAt(look) === 58 /* : */) {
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
    if (isBash && c === 36 /* $ */) {
      let j = i + 1;
      if (j < n && code.charCodeAt(j) === 123 /* { */) {
        const close = code.indexOf("}", j + 1);
        j = close === -1 ? n : close + 1;
      } else {
        while (j < n && isIdentPartCode(code.charCodeAt(j))) j += 1;
      }
      if (j > i + 1) {
        flushPlain(i);
        pushToken(tokens, "property", code.slice(i, j));
        i = j;
        continue;
      }
    }

    // 9. Numbers (hex, binary, floats, underscores)
    if (isDigitCode(c) || (c === 46 /* . */ && next !== 0 && isDigitCode(next))) {
      flushPlain(i);
      let j = i;
      if (
        c === 48 /* 0 */ &&
        (next === 120 || next === 88 || next === 98 || next === 66 || next === 111 || next === 79)
      ) {
        j += 2;
        while (j < n && isHexOrUnderscoreCode(code.charCodeAt(j))) j += 1;
      } else {
        while (j < n && (isDigitCode(code.charCodeAt(j)) || code.charCodeAt(j) === 95)) j += 1;
        if (j < n && code.charCodeAt(j) === 46 && j + 1 < n && isDigitCode(code.charCodeAt(j + 1))) {
          j += 1;
          while (j < n && (isDigitCode(code.charCodeAt(j)) || code.charCodeAt(j) === 95)) j += 1;
        }
        if (j < n && (code.charCodeAt(j) === 101 /* e */ || code.charCodeAt(j) === 69 /* E */)) {
          let exp = j + 1;
          if (exp < n && (code.charCodeAt(exp) === 43 || code.charCodeAt(exp) === 45)) exp += 1;
          if (exp < n && isDigitCode(code.charCodeAt(exp))) {
            j = exp + 1;
            while (j < n && (isDigitCode(code.charCodeAt(j)) || code.charCodeAt(j) === 95)) j += 1;
          }
        }
      }
      // Optional numeric suffix like 42usize, 100ms, 10px
      if (supportsNumericSuffix) {
        while (j < n && isAlnumPercentCode(code.charCodeAt(j))) j += 1;
      }
      pushToken(tokens, "number", code.slice(i, j));
      i = j;
      continue;
    }

    // 10. Identifiers: keywords, types, YAML/CSS keys, function calls
    if (isIdentStartCode(c)) {
      let j = i + 1;
      const allowDash = isYaml || isCss;
      while (j < n) {
        const ic = code.charCodeAt(j);
        if (isIdentPartCode(ic) || (allowDash && ic === 45 /* - */)) {
          j += 1;
        } else {
          break;
        }
      }
      const word = code.slice(i, j);
      const lookup = isSql ? word.toLowerCase() : word;

      // Peek next non-space char to detect function calls or YAML/CSS keys
      let look = j;
      while (look < n && (code.charCodeAt(look) === 32 || code.charCodeAt(look) === 9)) look += 1;
      const lookCode = look < n ? code.charCodeAt(look) : 0;

      if ((isYaml || isCss) && lookCode === 58 /* : */) {
        flushPlain(i);
        pushToken(tokens, "property", word);
      } else if (keywords?.has(lookup)) {
        flushPlain(i);
        pushToken(tokens, "keyword", word);
      } else if (types?.has(lookup)) {
        flushPlain(i);
        pushToken(tokens, "type", word);
      } else if (isRust && j < n && code.charCodeAt(j) === 33 /* ! */) {
        // Rust macro invocation (println!, vec!, format!)
        flushPlain(i);
        pushToken(tokens, "function", word + "!");
        i = j + 1;
        continue;
      } else if (lookCode === 40 /* ( */) {
        flushPlain(i);
        pushToken(tokens, "function", word);
      } else if (
        !isSql &&
        !isYaml &&
        !isJson &&
        j - i >= 2 &&
        c >= 65 &&
        c <= 90 &&
        hasLowerAscii(word)
      ) {
        // PascalCase type/class name (e.g. TreeNode, HttpClient, UserProfile)
        flushPlain(i);
        pushToken(tokens, "type", word);
      } else {
        if (plainStart === -1) plainStart = i;
      }
      i = j;
      continue;
    }

    // 11. Operators
    if (isOperatorCode(c)) {
      flushPlain(i);
      pushToken(tokens, "operator", code[i]);
      i += 1;
      continue;
    }

    // 12. Everything else (whitespace, punctuation, brackets) — batched into one slice
    if (plainStart === -1) plainStart = i;
    i += 1;
  }

  flushPlain(n);
  return tokens;
}
