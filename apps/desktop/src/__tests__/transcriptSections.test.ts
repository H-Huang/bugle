// @vitest-environment node
import { describe, expect, it } from "vitest";
import {
  buildTranscriptSections,
  canAttachInlineInterim,
  dedupInlineInterim,
  extractClarifiablePhrases,
  sliceDialInPhrase,
  tokenizeDialInWords,
} from "../lib/transcriptSections";
import type { TranscriptSegment } from "../types";

const BASE_MS = new Date("2026-12-24T15:00:00.000Z").getTime();
const iso = (offsetMs: number) => new Date(BASE_MS + offsetMs).toISOString();

function makeSeg(
  id: string,
  offsetMs: number,
  text: string,
  overrides: Partial<TranscriptSegment> = {}
): TranscriptSegment {
  return {
    id,
    timestamp: iso(offsetMs),
    speaker: "system",
    source: "systemAudio",
    text,
    speakerId: "spk-1",
    speakerLabel: "Speaker 1",
    speakerColor: 0,
    ...overrides,
  };
}

describe("transcriptSections", () => {
  it("merges consecutive same-speaker chunks into one paragraph with stable first ID", () => {
    const segs = [
      makeSeg("s1", 0, "We should optimize the ingestion pipeline"),
      makeSeg("s2", 4_000, "before scaling up the cluster tomorrow."),
      makeSeg("s3", 7_500, "That will cut p99 latency in half."),
    ];

    const sections = buildTranscriptSections(segs);
    expect(sections).toHaveLength(1);
    expect(sections[0].id).toBe("s1");
    expect(sections[0].segmentIds).toEqual(["s1", "s2", "s3"]);
    expect(sections[0].text).toBe(
      "We should optimize the ingestion pipeline before scaling up the cluster tomorrow. That will cut p99 latency in half."
    );
  });

  it("starts a new section after a real pause (~3s+ estimated silence)", () => {
    const segs = [
      makeSeg("s1", 0, "First point is done."),
      // 2 words (~770ms estimated speech) arriving 6s later => ~5.2s real silence
      makeSeg("s2", 6_000, "Next topic."),
    ];

    const sections = buildTranscriptSections(segs);
    expect(sections).toHaveLength(2);
    expect(sections[0].id).toBe("s1");
    expect(sections[1].id).toBe("s2");
  });

  it("keeps continuous 10s rolling chunks merged when speech fills the delta", () => {
    const twentyFiveWords =
      "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twentyone twentytwo twentythree twentyfour twentyfive";
    const segs = [
      makeSeg("s1", 0, twentyFiveWords),
      // 25 words ≈ 9.6s speech arriving 10s later => ~0.4s silence -> merge!
      makeSeg("s2", 10_000, twentyFiveWords),
    ];

    const sections = buildTranscriptSections(segs);
    expect(sections).toHaveLength(1);
    expect(sections[0].segmentIds).toEqual(["s1", "s2"]);
  });

  it("starts a new section when speaker or diarized speakerId changes", () => {
    const segs = [
      makeSeg("s1", 0, "How is the deploy looking?", {
        speakerId: "spk-1",
        speakerLabel: "Alice",
      }),
      makeSeg("s2", 2_000, "Almost green on staging.", {
        speakerId: "spk-2",
        speakerLabel: "Bob",
        speakerColor: 1,
      }),
      makeSeg("s3", 3_500, "Nice, let me check logs.", {
        speaker: "user",
        source: "vad",
        speakerId: null,
        speakerLabel: null,
        speakerColor: null,
      }),
    ];

    const sections = buildTranscriptSections(segs);
    expect(sections).toHaveLength(3);
    expect(sections.map((s) => s.id)).toEqual(["s1", "s2", "s3"]);
  });

  it("breaks long monologues cleanly after a sentence past 480 characters", () => {
    const sentence = `${"word ".repeat(98).trim()}.`; // ~490 chars ending in period
    const segs = [
      makeSeg("s1", 0, sentence),
      makeSeg("s2", 3_000, "Starting a fresh readable paragraph."),
    ];

    const sections = buildTranscriptSections(segs);
    expect(sections).toHaveLength(2);
    expect(sections[0].id).toBe("s1");
    expect(sections[1].id).toBe("s2");
  });

  it("deduplicates rolling overlap prefixes in inline live interim captions", () => {
    expect(
      dedupInlineInterim("We should ship this", "ship this tomorrow morning")
    ).toBe("tomorrow morning");
    expect(dedupInlineInterim("We should ship this.", "ship this")).toBe("");
    expect(dedupInlineInterim("We should ship this", "and monitor p99")).toBe(
      "and monitor p99"
    );
  });

  it("only attaches inline interim when merge rules match buildTranscriptSections", () => {
    const sections = buildTranscriptSections([
      makeSeg("s1", 0, "Talking live right now"),
    ]);
    // Continuous speech within the 3s pause window attaches inline
    expect(
      canAttachInlineInterim(sections[0], "system", "more words", BASE_MS + 3_000)
    ).toBe(true);
    // Different speaker never attaches inline
    expect(
      canAttachInlineInterim(sections[0], "user", "my reply", BASE_MS + 3_000)
    ).toBe(false);
    // After a 3s+ silence pause (5s later, 2 words ≈ 770ms speech -> ~4.2s silence),
    // start a fresh turn immediately so text doesn't jump out of the old box on confirm
    expect(
      canAttachInlineInterim(sections[0], "system", "next topic", BASE_MS + 5_000)
    ).toBe(false);
    expect(
      canAttachInlineInterim(sections[0], "system", "much later", BASE_MS + 30_000)
    ).toBe(false);

    // After hitting the 480-char soft sentence break, start a fresh turn immediately
    const longSentence = buildTranscriptSections([
      makeSeg("s2", 0, `${"word ".repeat(98).trim()}.`),
    ]);
    expect(
      canAttachInlineInterim(
        longSentence[0],
        "system",
        "fresh paragraph",
        BASE_MS + 1_500
      )
    ).toBe(false);
  });

  it("tokenizes words for phrase dial-in and extracts notable clarifiable terms", () => {
    const text =
      "We migrated our gRPC gateway to Streamable HTTP with OAuth permissions.";
    const tokens = tokenizeDialInWords(text);
    expect(sliceDialInPhrase(tokens, 3, 3)).toBe("gRPC");
    expect(sliceDialInPhrase(tokens, 6, 7)).toBe("Streamable HTTP");
    expect(sliceDialInPhrase(tokens, 9, 10)).toBe("OAuth permissions");

    const phrases = extractClarifiablePhrases(text, 4);
    expect(phrases.length).toBeGreaterThan(0);
    expect(
      phrases.some((p) => /Streamable HTTP|gRPC|OAuth/i.test(p))
    ).toBe(true);
  });

  it("reuses unchanged earlier section objects incrementally without mutating previous snapshots", () => {
    const s1 = makeSeg("s1", 0, "First speaker starts the call.");
    const s2 = makeSeg("s2", 1_500, "Second speaker responds right away.", {
      speaker: "user",
      source: "vad",
      speakerId: null,
      speakerLabel: null,
      speakerColor: null,
    });
    const s3 = makeSeg("s3", 3_000, "And continues with a follow-up sentence.", {
      speaker: "user",
      source: "vad",
      speakerId: null,
      speakerLabel: null,
      speakerColor: null,
    });
    const s4 = makeSeg("s4", 5_000, "First speaker jumps back in.", {
      speakerId: "spk-1",
      speakerLabel: "Alice",
    });

    const list1 = [s1, s2];
    const secs1 = buildTranscriptSections(list1);
    const snap1 = { transcripts: list1, sections: secs1 };
    const prevTailText = secs1[1].text;
    const prevTailIds = [...secs1[1].segmentIds];

    // Append s3 (merges into tail section secs1[1])
    const list2 = [s1, s2, s3];
    const secs2 = buildTranscriptSections(list2, snap1);
    expect(secs2).toEqual(buildTranscriptSections(list2));
    // Earlier unchanged section preserves exact Object.is identity for React.memo
    expect(Object.is(secs2[0], secs1[0])).toBe(true);
    // Tail section is cloned, never mutating snap1
    expect(Object.is(secs2[1], secs1[1])).toBe(false);
    expect(secs1[1].text).toBe(prevTailText);
    expect(secs1[1].segmentIds).toEqual(prevTailIds);

    // Append s4 (starts a new section, so both prior sections stay Object.is identical)
    const list3 = [s1, s2, s3, s4];
    const secs3 = buildTranscriptSections(list3, {
      transcripts: list2,
      sections: secs2,
    });
    expect(secs3).toEqual(buildTranscriptSections(list3));
    expect(Object.is(secs3[0], secs2[0])).toBe(true);
    expect(Object.is(secs3[1], secs2[1])).toBe(true);

    // Retroactive speaker rename invalidates prefix and rebuilds cleanly
    const renamed = [
      { ...s1, speakerLabel: "Dr. Alice" },
      s2,
      s3,
      s4,
    ];
    const secsRenamed = buildTranscriptSections(renamed, {
      transcripts: list3,
      sections: secs3,
    });
    expect(secsRenamed).toEqual(buildTranscriptSections(renamed));
    expect(secsRenamed[0].speakerLabel).toBe("Dr. Alice");
  });
});
