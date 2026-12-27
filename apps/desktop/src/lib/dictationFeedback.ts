export const POSITIVE_FEEDBACK_TAG = "good" as const;

export type DictationFeedbackTag =
  | "too_fast"
  | "slow_submit"
  | "wrong_words";

export interface DictationFeedbackOption {
  id: DictationFeedbackTag;
  label: string;
  hint: string;
  postSubmitQuick?: boolean;
}

export const DICTATION_FEEDBACK_OPTIONS: readonly DictationFeedbackOption[] = [
  {
    id: "too_fast",
    label: "Sent too early",
    hint: "Auto-submitted before I finished speaking",
    postSubmitQuick: true,
  },
  {
    id: "slow_submit",
    label: "Slow submit",
    hint: "Auto-submit waited too long or didn't fire",
    postSubmitQuick: true,
  },
  {
    id: "wrong_words",
    label: "Wrong words",
    hint: "Misheard, dropped, or scrambled words",
    postSubmitQuick: true,
  },
] as const;

export const POST_SUBMIT_QUICK_FEEDBACK_OPTIONS: readonly DictationFeedbackOption[] =
  DICTATION_FEEDBACK_OPTIONS.filter((opt) => opt.postSubmitQuick);

const LABEL_BY_ID: Record<string, string> = {
  [POSITIVE_FEEDBACK_TAG]: "Good",
  too_slow: "Slow submit",
  didnt_submit: "Didn't submit",
  slow_typing: "Slow typing",
  ...Object.fromEntries(
    DICTATION_FEEDBACK_OPTIONS.map((opt) => [opt.id, opt.label])
  ),
};

export function formatFeedbackTagLabel(tag: string): string {
  const known = LABEL_BY_ID[tag];
  if (known) return known;
  return tag
    .replace(/[_-]+/g, " ")
    .trim()
    .replace(/^\w/, (ch) => ch.toUpperCase());
}
