import type { TranscriptSegment } from "../types";

export interface TranscriptSection {
  /** Stable ID of the first constituent segment (stays constant as chunks merge in). */
  id: string;
  speaker: "user" | "system";
  speakerId?: string | null;
  speakerLabel?: string | null;
  speakerColor?: number | null;
  text: string;
  timestamp: string;
  lastTimestampMs: number;
  segmentIds: string[];
  /** Synthetic segment representing the full merged paragraph for flagging & deep-dive. */
  mergedSegment: TranscriptSegment;
}

const PAUSE_BREAK_MS = 3_000;
const HARD_GAP_MS = 16_000;
const SOFT_PARAGRAPH_CHARS = 480;
const HARD_PARAGRAPH_CHARS = 720;

function shouldBreakParagraph(text: string): boolean {
  if (text.length >= HARD_PARAGRAPH_CHARS) return true;
  return (
    text.length >= SOFT_PARAGRAPH_CHARS && /[.!?]["'”’)]*$/.test(text)
  );
}

function parseTimestampMs(ts?: string | null): number {
  if (!ts) return Number.NaN;
  return Date.parse(ts);
}

export interface TranscriptSectionsSnapshot {
  transcripts: readonly TranscriptSegment[];
  sections: TranscriptSection[];
}

function estimateSpeechDurationMs(text: string): number {
  let words = 0;
  let inWord = false;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    const isSpace = c === 32 || c === 9 || c === 10 || c === 13 || c === 12 || c === 11;
    if (isSpace) {
      inWord = false;
    } else if (!inWord) {
      inWord = true;
      words += 1;
    }
  }
  if (words === 0) return 0;
  // ~2.6 words/sec (~385ms/word), bounded to the backend chunker's 0.5s..10.5s range
  return Math.min(10_500, Math.max(500, words * 385));
}

function sameSpeakerIdentity(
  prev: TranscriptSegment,
  next: TranscriptSegment
): boolean {
  if (prev.speaker !== next.speaker) return false;
  if (prev.speaker === "system") {
    const prevId = prev.speakerId?.trim() || "";
    const nextId = next.speakerId?.trim() || "";
    if (prevId && nextId) {
      return prevId === nextId;
    }
  }
  return true;
}

function joinTranscriptText(existing: string, addition: string): string {
  const left = existing.trimEnd();
  const right = addition.trimStart();
  if (!left) return right;
  if (!right) return left;
  if (/^[,.;:!?'"’”)\]]/.test(right)) {
    return `${left}${right}`;
  }
  return `${left} ${right}`;
}

function normalizeToken(word: string): string {
  return word.toLowerCase().replace(/^[^a-z0-9]+|[^a-z0-9]+$/gi, "");
}

/**
 * Strips any overlapping prefix from a live interim caption that already appears
 * at the tail of the latest finalized paragraph so 10s rolling chunks transition
 * seamlessly without visually doubling words.
 */
export function dedupInlineInterim(
  finalizedText: string,
  interimText: string
): string {
  const cleanFinal = finalizedText.trim();
  const cleanInterim = interimText.trim();
  if (!cleanFinal || !cleanInterim) return cleanInterim;

  const finalWords = cleanFinal.split(/\s+/);
  const interimWords = cleanInterim.split(/\s+/);
  const maxOverlap = Math.min(finalWords.length, interimWords.length, 10);

  for (let len = maxOverlap; len >= 1; len--) {
    let matched = true;
    for (let i = 0; i < len; i++) {
      const fw = normalizeToken(finalWords[finalWords.length - len + i]);
      const iw = normalizeToken(interimWords[i]);
      if (!fw || fw !== iw) {
        matched = false;
        break;
      }
    }
    if (matched) {
      return interimWords.slice(len).join(" ");
    }
  }
  return cleanInterim;
}

function isAppendPrefix(
  prev: readonly TranscriptSegment[],
  next: readonly TranscriptSegment[]
): boolean {
  const prevLen = prev.length;
  if (prevLen === 0 || next.length < prevLen) return false;
  // Compare from the tail first so mutations to recent segments bail out immediately.
  for (let i = prevLen - 1; i >= 0; i--) {
    if (prev[i] !== next[i]) return false;
  }
  return true;
}

/**
 * Groups raw finalized audio-chunk segments into seamless speaker paragraphs.
 * Starts a new section when:
 * - the speaker changes (You vs Them, or diarized remote speaker change),
 * - there is a real pause (~3s+ of estimated silence between chunks), or
 * - the paragraph exceeds a readable length (~480 chars at sentence end, or 720 chars hard cap).
 *
 * When `prev` is provided and `transcripts` is an append-only extension of
 * `prev.transcripts`, only newly appended tail segments are processed and all
 * unchanged earlier `TranscriptSection` objects preserve referential identity
 * (`Object.is`) so memoized transcript rows skip re-rendering.
 */
export function buildTranscriptSections(
  transcripts: readonly TranscriptSegment[],
  prev?: TranscriptSectionsSnapshot | null
): TranscriptSection[] {
  if (transcripts.length === 0) return [];

  let sections: TranscriptSection[] = [];
  let prevSeg: TranscriptSegment | null = null;
  let prevMs = Number.NaN;
  let startIdx = 0;
  let tailCloned = true;

  if (prev && isAppendPrefix(prev.transcripts, transcripts)) {
    if (transcripts.length === prev.transcripts.length) {
      return prev.sections;
    }
    sections = prev.sections.slice();
    startIdx = prev.transcripts.length;
    tailCloned = sections.length === 0;
    for (let i = prev.transcripts.length - 1; i >= 0; i--) {
      if (prev.transcripts[i].text.trim()) {
        prevSeg = prev.transcripts[i];
        prevMs = parseTimestampMs(prevSeg.timestamp);
        break;
      }
    }
  }

  for (let idx = startIdx; idx < transcripts.length; idx++) {
    const seg = transcripts[idx];
    const cleanText = seg.text.trim();
    if (!cleanText) continue;

    const segMs = parseTimestampMs(seg.timestamp);
    let current = sections[sections.length - 1];

    let shouldMerge = false;
    if (current && prevSeg && sameSpeakerIdentity(prevSeg, seg)) {
      const rawDeltaMs =
        Number.isFinite(segMs) && Number.isFinite(prevMs)
          ? Math.max(0, segMs - prevMs)
          : 0;
      const estSilenceGapMs = Math.max(
        0,
        rawDeltaMs - estimateSpeechDurationMs(cleanText)
      );

      if (
        rawDeltaMs < HARD_GAP_MS &&
        estSilenceGapMs < PAUSE_BREAK_MS &&
        !shouldBreakParagraph(current.text)
      ) {
        shouldMerge = true;
      }
    }

    if (shouldMerge && current) {
      if (!tailCloned) {
        current = {
          ...current,
          segmentIds: current.segmentIds.slice(),
        };
        sections[sections.length - 1] = current;
        tailCloned = true;
      }
      current.text = joinTranscriptText(current.text, cleanText);
      current.segmentIds.push(seg.id);
      if (Number.isFinite(segMs)) {
        current.lastTimestampMs = segMs;
      }
      if (seg.speakerId) {
        current.speakerId = seg.speakerId;
      }
      if (seg.speakerLabel) {
        current.speakerLabel = seg.speakerLabel;
      }
      if (seg.speakerColor !== undefined && seg.speakerColor !== null) {
        current.speakerColor = seg.speakerColor;
      }
      current.mergedSegment = {
        ...current.mergedSegment,
        text: current.text,
        speakerId: current.speakerId,
        speakerLabel: current.speakerLabel,
        speakerColor: current.speakerColor,
      };
    } else {
      const speaker: "user" | "system" =
        seg.speaker === "user" ? "user" : "system";
      sections.push({
        id: seg.id,
        speaker,
        speakerId: seg.speakerId ?? null,
        speakerLabel: seg.speakerLabel ?? null,
        speakerColor: seg.speakerColor ?? null,
        text: cleanText,
        timestamp: seg.timestamp,
        lastTimestampMs: Number.isFinite(segMs) ? segMs : Date.now(),
        segmentIds: [seg.id],
        mergedSegment: {
          ...seg,
          text: cleanText,
        },
      });
      tailCloned = true;
    }

    prevSeg = seg;
    prevMs = segMs;
  }

  return sections;
}

export function canAttachInlineInterim(
  lastSection: TranscriptSection | undefined,
  speaker: "user" | "system",
  interimText: string,
  nowMs: number
): boolean {
  const cleanInterim = interimText.trim();
  if (!lastSection || !cleanInterim) return false;
  if (lastSection.speaker !== speaker) return false;
  if (shouldBreakParagraph(lastSection.text)) return false;
  if (Number.isFinite(lastSection.lastTimestampMs)) {
    const rawDeltaMs = Math.max(0, nowMs - lastSection.lastTimestampMs);
    const estSilenceGapMs = Math.max(
      0,
      rawDeltaMs - estimateSpeechDurationMs(cleanInterim)
    );
    if (rawDeltaMs >= HARD_GAP_MS || estSilenceGapMs >= PAUSE_BREAK_MS) {
      return false;
    }
  }
  return true;
}

export interface DialInToken {
  raw: string;
  /** 0-based index for clickable word tokens; null for whitespace / standalone punctuation. */
  wordIndex: number | null;
  /** Leading non-word punctuation (e.g. opening quote or paren). */
  prefix: string;
  /** Core clickable word text. */
  word: string;
  /** Trailing non-word punctuation (e.g. comma, period). */
  suffix: string;
}

/**
 * Splits a transcript paragraph into display-faithful tokens where every word has a stable
 * `wordIndex` so users can click one word (or two words to span a phrase) inside an expanded box.
 */
export function tokenizeDialInWords(text: string): DialInToken[] {
  const parts = text.split(/(\s+)/);
  const tokens: DialInToken[] = [];
  let wordIndex = 0;

  for (const part of parts) {
    if (!part) continue;
    if (/^\s+$/.test(part)) {
      tokens.push({
        raw: part,
        wordIndex: null,
        prefix: "",
        word: "",
        suffix: "",
      });
      continue;
    }
    const match = part.match(
      /^([^A-Za-z0-9\u00C0-\u024F]*)([A-Za-z0-9\u00C0-\u024F](?:[A-Za-z0-9\u00C0-\u024F'’\-/+.#]*[A-Za-z0-9\u00C0-\u024F+#])?)([^A-Za-z0-9\u00C0-\u024F]*)$/
    );
    if (!match || !match[2]) {
      tokens.push({
        raw: part,
        wordIndex: null,
        prefix: "",
        word: "",
        suffix: "",
      });
      continue;
    }
    tokens.push({
      raw: part,
      wordIndex: wordIndex++,
      prefix: match[1] ?? "",
      word: match[2],
      suffix: match[3] ?? "",
    });
  }

  return tokens;
}

/**
 * Extracts the clean phrase spanning `[startWordIndex, endWordIndex]` (inclusive).
 */
export function sliceDialInPhrase(
  tokens: DialInToken[],
  startWordIndex: number,
  endWordIndex: number
): string {
  const lo = Math.min(startWordIndex, endWordIndex);
  const hi = Math.max(startWordIndex, endWordIndex);
  let started = false;
  let out = "";

  for (const tok of tokens) {
    if (tok.wordIndex !== null) {
      if (tok.wordIndex === lo) {
        started = true;
        out += lo === hi ? tok.word : `${tok.word}${tok.suffix}`;
        if (lo === hi) break;
      } else if (tok.wordIndex === hi) {
        out += `${tok.prefix}${tok.word}`;
        break;
      } else if (tok.wordIndex > lo && tok.wordIndex < hi) {
        out += tok.raw;
      }
    } else if (started) {
      out += tok.raw;
    }
  }

  return out.trim();
}

const DIAL_IN_STOPWORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
  "can", "could", "did", "do", "does", "doing", "done", "for", "from", "get",
  "getting", "got", "had", "has", "have", "having", "he", "her", "here",
  "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
  "kind", "know", "like", "make", "me", "more", "most", "much", "my", "no",
  "not", "now", "of", "off", "on", "one", "only", "or", "other", "our", "out",
  "over", "really", "right", "said", "same", "say", "see", "she", "should",
  "so", "some", "something", "still", "such", "take", "than", "that", "the",
  "their", "them", "then", "there", "these", "they", "thing", "things",
  "think", "this", "those", "through", "to", "too", "up", "us", "use", "very",
  "want", "was", "way", "we", "well", "were", "what", "when", "where",
  "which", "while", "who", "why", "will", "with", "would", "yeah", "yes",
  "you", "your",
]);

/**
 * Extracts up to `maxCount` notable terms or short 2-word phrases from a transcript section
 * so the user can 1-click clarify jargon/concepts directly inside an expanded box.
 */
export function extractClarifiablePhrases(
  text: string,
  maxCount = 5
): string[] {
  const tokens = tokenizeDialInWords(text);
  const words = tokens.filter((t) => t.wordIndex !== null);
  if (words.length === 0) return [];

  const candidates: Array<{ phrase: string; score: number; pos: number }> = [];
  const seen = new Set<string>();

  const isTechOrProper = (w: string, idxInSentence: number) => {
    if (/[A-Z]{2,}/.test(w)) return true; // Acronyms: MCP, API, OAuth, gRPC
    if (/[a-z][A-Z]/.test(w)) return true; // camelCase: CoreML, gRPC, WebRTC
    if (/[0-9]/.test(w) && /[A-Za-z]/.test(w)) return true; // v2, k8s, FTS5
    if (w.includes("-") || w.includes("/") || w.includes(".")) return true;
    if (idxInSentence > 0 && /^[A-Z][a-z]{2,}/.test(w)) return true; // mid-sentence Proper Noun
    return false;
  };

  let sentenceWordPos = 0;
  for (let i = 0; i < words.length; i++) {
    const cur = words[i];
    const lower = cur.word.toLowerCase();
    const curTech = isTechOrProper(cur.word, sentenceWordPos);
    const curStop = DIAL_IN_STOPWORDS.has(lower) || lower.length < 3;

    // Check 2-word phrase (cur + next) when no sentence boundary separates them
    const next = words[i + 1];
    const hasBreak = /[.!?;:]/.test(cur.suffix);
    if (next && !hasBreak) {
      const nextLower = next.word.toLowerCase();
      const nextTech = isTechOrProper(next.word, sentenceWordPos + 1);
      const nextStop = DIAL_IN_STOPWORDS.has(nextLower) || nextLower.length < 3;
      if (!curStop && !nextStop) {
        const phrase = `${cur.word} ${next.word}`;
        const key = phrase.toLowerCase();
        if (!seen.has(key)) {
          const score =
            (curTech ? 5 : 0) +
            (nextTech ? 5 : 0) +
            (cur.word.length >= 6 || next.word.length >= 6 ? 3 : 1) +
            2;
          candidates.push({ phrase, score, pos: i });
          seen.add(key);
        }
      }
    }

    if (!curStop && (curTech || cur.word.length >= 6)) {
      const key = lower;
      if (!seen.has(key)) {
        const score = (curTech ? 6 : 0) + Math.min(4, Math.floor(cur.word.length / 3));
        candidates.push({ phrase: cur.word, score, pos: i });
        seen.add(key);
      }
    }

    sentenceWordPos = hasBreak ? 0 : sentenceWordPos + 1;
  }

  candidates.sort((a, b) => b.score - a.score || a.pos - b.pos);

  // Deduplicate single words that are already covered by a selected 2-word phrase
  const chosen: string[] = [];
  for (const cand of candidates) {
    const lower = cand.phrase.toLowerCase();
    const subsumed = chosen.some(
      (existing) =>
        existing.toLowerCase().includes(lower) ||
        lower.includes(existing.toLowerCase())
    );
    if (subsumed) continue;
    chosen.push(cand.phrase);
    if (chosen.length >= maxCount) break;
  }
  return chosen;
}
