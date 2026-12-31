export const POSITIVE_FEEDBACK_TAG = "good" as const;

export type DictationFeedbackTag =
  | "too_fast"
  | "didnt_submit"
  | "wrong_words"
  | "didnt_hear";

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
    id: "didnt_submit",
    label: "Didn't send",
    hint: "Auto-submit didn't fire or failed to send the message",
    postSubmitQuick: true,
  },
  {
    id: "wrong_words",
    label: "Wrong words",
    hint: "Misheard, dropped, or scrambled words",
    postSubmitQuick: true,
  },
  {
    id: "didnt_hear",
    label: "Didn't hear me",
    hint: "Mic or voice detection didn't pick up what I said",
    postSubmitQuick: true,
  },
] as const;

export const POST_SUBMIT_QUICK_FEEDBACK_OPTIONS: readonly DictationFeedbackOption[] =
  DICTATION_FEEDBACK_OPTIONS.filter((opt) => opt.postSubmitQuick);

const LABEL_BY_ID: Record<string, string> = {
  [POSITIVE_FEEDBACK_TAG]: "Good",
  slow_submit: "Slow submit",
  too_slow: "Slow submit",
  didnt_send: "Didn't send",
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
