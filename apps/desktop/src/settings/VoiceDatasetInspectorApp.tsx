import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Copy,
  EyeOff,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  Search,
  ShieldAlert,
  Sparkles,
  Square,
  Trash2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  HelpCircle,
  Volume2,
} from "lucide-react";
import { api } from "../lib/ipc";
import { formatDateTime, formatFullDateTime } from "../lib/hooks";
import {
  analyzeWavWaveform,
  useWavPlayback,
  type WavWaveformAnalysis,
} from "../lib/audioPlayback";
import type {
  VoiceInspectorClip,
  VoiceInspectorClipStatus,
  VoiceInspectorState,
} from "../types";

export type InspectorFilterTab =
  | "needs_review"
  | "quarantined"
  | "all"
  | "gold"
  | "clean"
  | "excluded"
  | "duplicate";

export interface WordDiffToken {
  word: string;
  kind: "same" | "only_ref" | "only_hyp";
}

function normWord(w: string): string {
  return w.toLowerCase().replace(/^[^\p{L}\p{N}']+|[^\p{L}\p{N}']+$/gu, "");
}

/**
 * Lightweight LCS word-level diff between the stored training label and base Parakeet output.
 */
export function computeWordDiff(
  reference: string,
  hypothesis: string
): { refTokens: WordDiffToken[]; hypTokens: WordDiffToken[] } {
  const refWords = reference.trim().split(/\s+/).filter(Boolean);
  const hypWords = hypothesis.trim().split(/\s+/).filter(Boolean);
  const n = refWords.length;
  const m = hypWords.length;

  // Guard pathological very long strings while keeping normal <= 200-word clips exact.
  if (n * m > 60_000) {
    return {
      refTokens: refWords.map((word) => ({ word, kind: "same" })),
      hypTokens: hypWords.map((word) => ({ word, kind: "same" })),
    };
  }

  const dp: number[][] = Array.from({ length: n + 1 }, () =>
    new Array<number>(m + 1).fill(0)
  );
  for (let i = n - 1; i >= 0; i--) {
    const rw = normWord(refWords[i]);
    for (let j = m - 1; j >= 0; j--) {
      if (rw && rw === normWord(hypWords[j])) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
  }

  const refTokens: WordDiffToken[] = [];
  const hypTokens: WordDiffToken[] = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    const rw = normWord(refWords[i]);
    const hw = normWord(hypWords[j]);
    if (rw && rw === hw) {
      refTokens.push({ word: refWords[i], kind: "same" });
      hypTokens.push({ word: hypWords[j], kind: "same" });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      refTokens.push({ word: refWords[i], kind: "only_ref" });
      i++;
    } else {
      hypTokens.push({ word: hypWords[j], kind: "only_hyp" });
      j++;
    }
  }
  while (i < n) {
    refTokens.push({ word: refWords[i], kind: "only_ref" });
    i++;
  }
  while (j < m) {
    hypTokens.push({ word: hypWords[j], kind: "only_hyp" });
    j++;
  }

  return { refTokens, hypTokens };
}

const REASON_DESCRIPTIONS: Record<string, string> = {
  leading_audio_truncated:
    "Audio starts several words after the training transcript begins.",
  trailing_audio_truncated:
    "Audio cuts off before the end of the training transcript.",
  unaligned_ring_buffer:
    "60s dev-recorder ring buffer hit the 30s trim cap and may be misaligned.",
  exact_cap_truncation:
    "Utterance exceeded the 30s capture ceiling and was truncated.",
  silent_or_empty_audio: "Audio file is empty or near-silent.",
  unreadable_audio: "Audio file could not be decoded.",
  empty_asr_decode: "Base Parakeet detected no speech in this clip.",
  extra_audio_in_clip:
    "Audio contains extra speech or multiple spoken takes beyond the label.",
  implausible_speaking_rate_high:
    "Word count is too high for the trimmed audio duration (likely truncated audio).",
  implausible_speaking_rate_low:
    "Word count is too low for the trimmed audio duration (likely extra ring audio).",
  whitespace_typo_suspect:
    "Possible missing-space typo in the label (adjacent words glued together).",
  ellipsis_in_transcript:
    "Label contains '...' — often a partial or incomplete correction.",
  stutter_or_duplicate_fragment:
    "Live-dictation stutter or repeated sentence fragment detected.",
  high_wer_gold_review:
    "Large divergence between edited label and base Parakeet — listen to confirm.",
  high_wer_pseudo_mismatch:
    "Auto-generated label diverges heavily from base Parakeet.",
  cross_source_duplicate_audio:
    "Duplicate of another clip with identical audio waveform.",
  cross_source_duplicate_frames:
    "Duplicate raw/processed pair of the exact same recording.",
  cross_source_duplicate_text:
    "Duplicate of another clip with identical transcript across sources.",
  cross_source_duplicate_text_compact:
    "Duplicate of another clip differing only by whitespace.",
};

const REASON_SHORT_LABELS: Record<string, string> = {
  leading_audio_truncated: "Cut off at start",
  trailing_audio_truncated: "Cut off at end",
  unaligned_ring_buffer: "Long ring clip",
  exact_cap_truncation: "Hit 30s limit",
  silent_or_empty_audio: "Silent audio",
  unreadable_audio: "Unreadable audio",
  empty_asr_decode: "No speech heard",
  extra_audio_in_clip: "Extra speech in clip",
  implausible_speaking_rate_high: "Audio shorter than text",
  implausible_speaking_rate_low: "Audio longer than text",
  whitespace_typo_suspect: "Missing space",
  ellipsis_in_transcript: "Incomplete text",
  stutter_or_duplicate_fragment: "Repeated word",
  high_wer_gold_review: "Large edit — double-check",
  high_wer_pseudo_mismatch: "Text doesn't match audio",
  cross_source_duplicate_audio: "Duplicate audio",
  cross_source_duplicate_frames: "Duplicate recording",
  cross_source_duplicate_text: "Duplicate transcript",
  cross_source_duplicate_text_compact: "Duplicate transcript",
};

function describeReason(tag: string): string {
  return REASON_DESCRIPTIONS[tag] ?? tag.replace(/_/g, " ");
}

function shortReasonLabel(tag: string): string {
  return REASON_SHORT_LABELS[tag] ?? tag.replace(/_/g, " ");
}

function micLevelMeta(rms: number): { label: string; className: string } {
  if (rms < 0.006) return { label: "Quiet", className: "text-amber-300" };
  if (rms > 0.16) return { label: "Loud", className: "text-amber-300" };
  return { label: "Good", className: "text-emerald-300" };
}

const GUIDE_COLLAPSED_STORAGE_KEY = "bugle.voiceInspector.guideCollapsed";

function statusMeta(status: VoiceInspectorClipStatus): {
  label: string;
  dotClass: string;
  badgeClass: string;
} {
  switch (status) {
    case "quarantined":
      return {
        label: "Skipped (Mismatch)",
        dotClass: "bg-red-400",
        badgeClass: "bg-red-500/15 text-red-300 border-red-500/30",
      };
    case "needs_review":
      return {
        label: "Needs Review",
        dotClass: "bg-amber-400",
        badgeClass: "bg-amber-500/15 text-amber-200 border-amber-500/30",
      };
    case "clean":
      return {
        label: "Ready",
        dotClass: "bg-emerald-400",
        badgeClass: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
      };
    case "excluded":
      return {
        label: "Excluded",
        dotClass: "bg-zinc-500",
        badgeClass: "bg-zinc-700/50 text-zinc-300 border-zinc-600/50",
      };
    case "duplicate":
      return {
        label: "Duplicate",
        dotClass: "bg-sky-400",
        badgeClass: "bg-sky-500/15 text-sky-300 border-sky-500/30",
      };
    default:
      return {
        label: "Not Checked",
        dotClass: "bg-zinc-400",
        badgeClass: "bg-zinc-800 text-zinc-300 border-zinc-700",
      };
  }
}

function qualityLabel(quality: string): {
  text: string;
  title: string;
  className: string;
} {
  if (quality === "gold_user_edit") {
    return {
      text: "MARKED ACCURATE",
      title:
        "Fixed or confirmed accurate by you — weighted 2.5× during training to teach Bugle your accent & jargon.",
      className: "bg-amber-500/20 text-amber-200 border-amber-500/30",
    };
  }
  if (quality === "silver_llm_polish") {
    return {
      text: "POLISHED",
      title: "Polished automatically — weighted 1.5× during training.",
      className: "bg-indigo-500/20 text-indigo-200 border-indigo-500/30",
    };
  }
  return {
    text: "AUTO-SAVED",
    title:
      "Saved automatically from everyday dictation — keeps your normal speaking baseline steady during training.",
    className: "bg-zinc-800 text-zinc-400 border-zinc-700",
  };
}

function sourceLabel(source: string): string {
  if (source === "voice_dataset") return "Voice Dataset";
  if (source === "dev_recorder_flag") return "Dev Flag (60s Ring)";
  if (source === "dev_recorder_clip") return "Dev Clip";
  return source;
}

export function filterInspectorClips(
  clips: VoiceInspectorClip[],
  tab: InspectorFilterTab,
  query: string
): VoiceInspectorClip[] {
  const q = query.trim().toLowerCase();
  return clips.filter((clip) => {
    if (tab === "needs_review" && clip.status !== "needs_review") return false;
    if (tab === "quarantined" && clip.status !== "quarantined") return false;
    if (tab === "clean" && clip.status !== "clean" && clip.status !== "unaudited")
      return false;
    if (tab === "excluded" && clip.status !== "excluded") return false;
    if (tab === "duplicate" && clip.status !== "duplicate") return false;
    if (
      tab === "gold" &&
      (clip.quality !== "gold_user_edit" || clip.status === "excluded")
    ) {
      return false;
    }

    if (!q) return true;
    return (
      clip.referenceText.toLowerCase().includes(q) ||
      (clip.baseHypothesis ?? "").toLowerCase().includes(q) ||
      clip.clipId.toLowerCase().includes(q) ||
      (clip.timestamp ?? "").toLowerCase().includes(q) ||
      formatDateTime(clip.timestamp).toLowerCase().includes(q) ||
      clip.reasons.some((r) => r.toLowerCase().includes(q)) ||
      clip.warnings.some((w) => w.toLowerCase().includes(q))
    );
  });
}

function AudioEqualizerBars({ compact = false }: { compact?: boolean }) {
  return (
    <span
      className={`inline-flex items-end gap-[2px] ${compact ? "h-3" : "h-3.5"}`}
      aria-hidden="true"
    >
      <span
        className={`${compact ? "w-[2px]" : "w-[2.5px]"} h-full rounded-full bg-amber-400 audio-eq-bar`}
        style={{ animationDelay: "0ms" }}
      />
      <span
        className={`${compact ? "w-[2px]" : "w-[2.5px]"} h-full rounded-full bg-amber-400 audio-eq-bar`}
        style={{ animationDelay: "180ms" }}
      />
      <span
        className={`${compact ? "w-[2px]" : "w-[2.5px]"} h-full rounded-full bg-amber-400 audio-eq-bar`}
        style={{ animationDelay: "360ms" }}
      />
    </span>
  );
}

export interface VoiceDatasetInspectorAppProps {
  embedded?: boolean;
}

export default function VoiceDatasetInspectorApp({
  embedded = false,
}: VoiceDatasetInspectorAppProps = {}) {
  const [state, setState] = useState<VoiceInspectorState | null>(null);
  const [loading, setLoading] = useState(true);
  const [auditing, setAuditing] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [includeDevRecorder, setIncludeDevRecorder] = useState<boolean>(true);
  const [activeTab, setActiveTab] = useState<InspectorFilterTab>("all");
  const [initializedTab, setInitializedTab] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedClipId, setSelectedClipId] = useState<string | null>(null);
  const [draftText, setDraftText] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [loadingAudioKey, setLoadingAudioKey] = useState<string | null>(null);
  const [skipTrailingSilence, setSkipTrailingSilence] = useState<boolean>(true);
  const [guideOpen, setGuideOpen] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem(GUIDE_COLLAPSED_STORAGE_KEY) !== "1";
    } catch {
      return true;
    }
  });
  const [waveformByPath, setWaveformByPath] = useState<
    Record<string, WavWaveformAnalysis>
  >({});

  const toggleGuide = useCallback(() => {
    setGuideOpen((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(
          GUIDE_COLLAPSED_STORAGE_KEY,
          next ? "0" : "1"
        );
      } catch {
        // Ignore storage errors in restricted contexts.
      }
      return next;
    });
  }, []);

  const wavCacheRef = useRef<Map<string, string>>(new Map());
  const playReqIdRef = useRef(0);
  const editorRef = useRef<HTMLTextAreaElement | null>(null);
  const playback = useWavPlayback();

  const applyLoadedState = useCallback(
    (next: VoiceInspectorState, pickDefaultTab = false) => {
      setState(next);
      setIncludeDevRecorder(next.includeDevRecorder);
      if (pickDefaultTab) {
        if (next.counts.needsReview > 0) {
          setActiveTab("needs_review");
        } else if (next.counts.quarantined > 0) {
          setActiveTab("quarantined");
        } else {
          setActiveTab("all");
        }
        setInitializedTab(true);
      }
    },
    []
  );

  const loadState = useCallback(
    async (incDev?: boolean, pickDefaultTab = false) => {
      setLoading(true);
      setError(null);
      try {
        const res = await api.getVoiceDatasetInspectorState(incDev);
        applyLoadedState(res, pickDefaultTab);
      } catch (err) {
        setError(String(err));
      } finally {
        setLoading(false);
      }
    },
    [applyLoadedState]
  );

  useEffect(() => {
    void loadState(undefined, true);
  }, [loadState]);

  const filteredClips = useMemo(
    () => filterInspectorClips(state?.clips ?? [], activeTab, searchQuery),
    [state?.clips, activeTab, searchQuery]
  );

  const selectedIndex = useMemo(() => {
    if (filteredClips.length === 0) return -1;
    const idx = filteredClips.findIndex((c) => c.clipId === selectedClipId);
    return idx >= 0 ? idx : 0;
  }, [filteredClips, selectedClipId]);

  const selectedClip: VoiceInspectorClip | null =
    selectedIndex >= 0 ? filteredClips[selectedIndex] : null;

  useEffect(() => {
    if (selectedClip && selectedClip.clipId !== selectedClipId) {
      setSelectedClipId(selectedClip.clipId);
    }
  }, [selectedClip, selectedClipId]);

  const selectedClipSyncKey = selectedClip
    ? `${selectedClip.clipId}\0${selectedClip.referenceText}`
    : "";
  const [syncedClipKey, setSyncedClipKey] = useState(selectedClipSyncKey);
  if (syncedClipKey !== selectedClipSyncKey) {
    setSyncedClipKey(selectedClipSyncKey);
    setDraftText(selectedClip?.referenceText ?? "");
    setConfirmDeleteId(null);
  }

  useEffect(() => {
    playReqIdRef.current += 1;
    setLoadingAudioKey(null);
    playback.stop();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedClip?.clipId, selectedClip?.referenceText]);

  const handleTogglePlay = useCallback(
    async (clip: VoiceInspectorClip) => {
      if (playback.playingKey === clip.clipId) {
        playReqIdRef.current += 1;
        setLoadingAudioKey(null);
        playback.stop();
        return;
      }
      const reqId = ++playReqIdRef.current;
      const cached = wavCacheRef.current.get(clip.audioPath);
      if (cached) {
        setLoadingAudioKey(null);
        if (!waveformByPath[clip.audioPath]) {
          const analysis = analyzeWavWaveform(cached, 48);
          if (analysis) {
            setWaveformByPath((prev) => ({ ...prev, [clip.audioPath]: analysis }));
          }
        }
        playback.play(cached, clip.clipId);
        return;
      }
      setLoadingAudioKey(clip.clipId);
      setError(null);
      try {
        const wavB64 = await api.readVoiceInspectorWav(clip.audioPath);
        if (wavCacheRef.current.size > 40) {
          const oldest = wavCacheRef.current.keys().next().value;
          if (oldest) wavCacheRef.current.delete(oldest);
        }
        wavCacheRef.current.set(clip.audioPath, wavB64);
        const analysis = analyzeWavWaveform(wavB64, 48);
        if (analysis) {
          setWaveformByPath((prev) => ({ ...prev, [clip.audioPath]: analysis }));
        }
        if (playReqIdRef.current !== reqId) {
          return;
        }
        playback.play(wavB64, clip.clipId);
      } catch (err) {
        if (playReqIdRef.current === reqId) {
          setError(String(err));
        }
      } finally {
        if (playReqIdRef.current === reqId) {
          setLoadingAudioKey(null);
        }
      }
    },
    [playback, waveformByPath]
  );

  // When "Skip trailing silence" is active and a clip has >= 0.6s of dead trailing air,
  // auto-stop playback cleanly at the end of the detected speech window.
  useEffect(() => {
    if (!skipTrailingSilence || !selectedClip) return;
    if (playback.playingKey !== selectedClip.clipId) return;
    const analysis = waveformByPath[selectedClip.audioPath];
    if (!analysis) return;
    const trailingDeadSecs = analysis.durationSecs - analysis.speechEndSecs;
    if (trailingDeadSecs >= 0.6 && playback.currentTime >= analysis.speechEndSecs + 0.05) {
      playback.stop();
    }
  }, [
    skipTrailingSilence,
    selectedClip,
    playback,
    waveformByPath,
  ]);

  const handleRunAudit = useCallback(async () => {
    setAuditing(true);
    setError(null);
    setNotice(null);
    try {
      const next = await api.runVoiceDatasetAudit(includeDevRecorder);
      applyLoadedState(next, !initializedTab);
      setNotice(
        `Alignment check complete: ${next.counts.ready} ready · ${next.counts.needsReview} need review · ${next.counts.quarantined} auto-skipped · ${next.counts.duplicates} duplicates`
      );
    } catch (err) {
      setError(String(err));
    } finally {
      setAuditing(false);
    }
  }, [includeDevRecorder, applyLoadedState, initializedTab]);

  const handleSaveLabel = useCallback(
    async (clip: VoiceInspectorClip, nextText: string) => {
      const trimmed = nextText.trim();
      if (!trimmed) return;
      setSaving(true);
      setError(null);
      setNotice(null);
      try {
        const wasUnchanged = trimmed === clip.referenceText.trim();
        const next = await api.updateVoiceInspectorClip({
          clipId: clip.clipId,
          source: clip.source,
          audioPath: clip.audioPath,
          correctedText: trimmed,
          excludedFromTraining: false,
          includeDevRecorder,
        });
        applyLoadedState(next, false);
        setNotice(
          wasUnchanged
            ? "Marked clip as accurate."
            : "Saved and marked accurate — weighted 2.5× in your next personal voice training."
        );
      } catch (err) {
        setError(String(err));
      } finally {
        setSaving(false);
      }
    },
    [includeDevRecorder, applyLoadedState]
  );

  const handleToggleExclude = useCallback(
    async (clip: VoiceInspectorClip) => {
      const nextExcluded = clip.status !== "excluded";
      setSaving(true);
      setError(null);
      setNotice(null);
      try {
        const next = await api.updateVoiceInspectorClip({
          clipId: clip.clipId,
          source: clip.source,
          audioPath: clip.audioPath,
          excludedFromTraining: nextExcluded,
          exclusionReason: nextExcluded
            ? clip.reasons[0] ?? "user_excluded"
            : null,
          includeDevRecorder,
        });
        applyLoadedState(next, false);
        setNotice(
          nextExcluded
            ? "Excluded clip from local training."
            : "Restored clip to local training."
        );
      } catch (err) {
        setError(String(err));
      } finally {
        setSaving(false);
      }
    },
    [includeDevRecorder, applyLoadedState]
  );

  const handleDeleteClip = useCallback(
    async (clip: VoiceInspectorClip) => {
      playReqIdRef.current += 1;
      setLoadingAudioKey(null);
      playback.stop();
      setSaving(true);
      setError(null);
      setNotice(null);
      try {
        const next = await api.deleteVoiceInspectorClip({
          clipId: clip.clipId,
          source: clip.source,
          audioPath: clip.audioPath,
          includeDevRecorder,
        });
        wavCacheRef.current.delete(clip.audioPath);
        setConfirmDeleteId(null);
        applyLoadedState(next, false);
        setNotice("Deleted audio clip and metadata.");
      } catch (err) {
        setError(String(err));
      } finally {
        setSaving(false);
      }
    },
    [includeDevRecorder, applyLoadedState, playback]
  );

  const handleBulkExcludeQuarantined = useCallback(async () => {
    setSaving(true);
    setError(null);
    setNotice(null);
    try {
      const next = await api.bulkExcludeQuarantinedClips(includeDevRecorder);
      applyLoadedState(next, false);
      setNotice("Excluded all mismatched clips from local training.");
    } catch (err) {
      setError(String(err));
    } finally {
      setSaving(false);
    }
  }, [includeDevRecorder, applyLoadedState]);

  const stepSelection = useCallback(
    (delta: number) => {
      if (filteredClips.length === 0) return;
      const nextIdx = Math.max(
        0,
        Math.min(filteredClips.length - 1, selectedIndex + delta)
      );
      setSelectedClipId(filteredClips[nextIdx].clipId);
    },
    [filteredClips, selectedIndex]
  );

  // Keyboard shortcuts for rapid sample-by-sample review.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        target &&
        (target.tagName === "TEXTAREA" ||
          target.tagName === "INPUT" ||
          target.isContentEditable);

      if (inInput) {
        if (
          (e.metaKey || e.ctrlKey) &&
          e.key === "Enter" &&
          selectedClip &&
          !saving &&
          draftText.trim().length > 0 &&
          (draftText.trim() !== selectedClip.referenceText.trim() ||
            selectedClip.quality !== "gold_user_edit")
        ) {
          e.preventDefault();
          void handleSaveLabel(selectedClip, draftText);
        }
        return;
      }

      if (e.key === "ArrowDown" || e.key === "j") {
        e.preventDefault();
        stepSelection(1);
      } else if (e.key === "ArrowUp" || e.key === "k") {
        e.preventDefault();
        stepSelection(-1);
      } else if (e.key === " " && selectedClip) {
        e.preventDefault();
        void handleTogglePlay(selectedClip);
      } else if (
        e.key === "g" &&
        selectedClip &&
        !saving &&
        draftText.trim().length > 0 &&
        (draftText.trim() !== selectedClip.referenceText.trim() ||
          selectedClip.quality !== "gold_user_edit")
      ) {
        e.preventDefault();
        void handleSaveLabel(selectedClip, draftText);
      } else if (e.key === "x" && selectedClip && !saving) {
        e.preventDefault();
        void handleToggleExclude(selectedClip);
      } else if (e.key === "e" && editorRef.current) {
        e.preventDefault();
        editorRef.current.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    selectedClip,
    draftText,
    saving,
    stepSelection,
    handleTogglePlay,
    handleToggleExclude,
    handleSaveLabel,
  ]);

  const diff = useMemo(() => {
    if (!selectedClip || selectedClip.baseHypothesis === null || selectedClip.baseHypothesis === undefined) {
      return null;
    }
    return computeWordDiff(selectedClip.referenceText, selectedClip.baseHypothesis);
  }, [selectedClip]);

  const counts = state?.counts;
  const tabDefs: Array<{
    id: InspectorFilterTab;
    label: string;
    title: string;
    count: number;
  }> = [
    {
      id: "needs_review",
      label: "Needs Review",
      title: "Clips with minor typos, stutters, or big edits worth a quick listen",
      count: counts?.needsReview ?? 0,
    },
    {
      id: "quarantined",
      label: "Skipped",
      title: "Auto-skipped during training because audio was cut off, silent, or mismatched",
      count: counts?.quarantined ?? 0,
    },
    {
      id: "gold",
      label: "Marked Accurate",
      title: "Clips you fixed or confirmed accurate (weighted 2.5× during training)",
      count: counts?.gold ?? 0,
    },
    {
      id: "all",
      label: "All",
      title: "All local voice clips",
      count: counts?.total ?? 0,
    },
    {
      id: "clean",
      label: "Ready",
      title: "Accurate auto-saved clips used automatically as baseline voice replay",
      count: Math.max(0, (counts?.ready ?? 0) - (counts?.needsReview ?? 0)),
    },
    {
      id: "excluded",
      label: "Excluded",
      title: "Clips you manually excluded from training",
      count: counts?.excluded ?? 0,
    },
    {
      id: "duplicate",
      label: "Duplicates",
      title: "Duplicate recordings automatically ignored during training",
      count: counts?.duplicates ?? 0,
    },
  ];

  const isDirty =
    selectedClip != null &&
    draftText.trim() !== selectedClip.referenceText.trim();
  const isAlreadyGold = selectedClip?.quality === "gold_user_edit";
  const canSaveAsGold =
    selectedClip != null &&
    draftText.trim().length > 0 &&
    (isDirty || !isAlreadyGold);

  return (
    <div
      className={`${
        embedded ? "h-full w-full" : "h-screen w-screen"
      } flex flex-col bg-zinc-950 text-zinc-100 select-none overflow-hidden font-sans`}
    >
      {/* Top Bar */}
      <header className="shrink-0 border-b border-zinc-800/90 bg-zinc-900/70 px-5 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <div className="h-8 w-8 rounded-lg bg-amber-500/15 border border-amber-500/30 flex items-center justify-center text-amber-300 shrink-0">
            <Volume2 className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <h1 className="text-sm font-semibold text-zinc-100 truncate">
              Voice Training Data Inspector
            </h1>
            <p className="text-[11px] text-zinc-400 truncate">
              {state?.auditedAt
                ? `Last checked ${new Date(state.auditedAt).toLocaleString()} · Fix misheard words to teach Bugle your voice & jargon`
                : "Fix misheard words to teach Bugle your voice & jargon. Accurate auto-saved clips are used automatically."}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2.5 flex-wrap">
          <button
            type="button"
            onClick={toggleGuide}
            aria-expanded={guideOpen}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs text-zinc-300 bg-zinc-900/70 border border-zinc-800 hover:bg-zinc-800/80 transition-colors"
          >
            <HelpCircle className="w-3.5 h-3.5 text-amber-300" />
            <span>How training works</span>
            {guideOpen ? (
              <ChevronUp className="w-3.5 h-3.5 text-zinc-500" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5 text-zinc-500" />
            )}
          </button>

          <label className="flex items-center gap-1.5 text-xs text-zinc-300 cursor-pointer px-2 py-1 rounded-md hover:bg-zinc-800/70">
            <input
              type="checkbox"
              checked={includeDevRecorder}
              onChange={(e) => {
                const nextVal = e.target.checked;
                setIncludeDevRecorder(nextVal);
                void loadState(nextVal, false);
              }}
              className="rounded border-zinc-600 bg-zinc-900 text-amber-400 focus:ring-amber-500/40"
            />
            Include Dev Recorder
          </label>

          {(counts?.quarantined ?? 0) > 0 && (
            <button
              type="button"
              onClick={() => void handleBulkExcludeQuarantined()}
              disabled={saving || auditing}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-red-500/15 text-red-200 border border-red-500/30 hover:bg-red-500/25 disabled:opacity-50 transition-colors"
            >
              <EyeOff className="w-3.5 h-3.5" />
              Exclude All Skipped ({counts?.quarantined})
            </button>
          )}

          <button
            type="button"
            onClick={() => void handleRunAudit()}
            disabled={auditing || !state?.trainerAvailable}
            title={
              state?.trainerAvailable
                ? "Compare every local clip against stock Parakeet to catch cut-off audio and misheard words"
                : "Requires tools/voice-lora + uv (or voice-lora on PATH)"
            }
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-medium bg-amber-500/20 text-amber-200 border border-amber-500/40 hover:bg-amber-500/30 disabled:opacity-50 transition-colors"
          >
            {auditing ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <RefreshCw className="w-3.5 h-3.5" />
            )}
            {auditing ? "Checking Alignment…" : "Check Alignment"}
          </button>
        </div>
      </header>

      {/* Plain-English Guide for Non-ML Users */}
      {guideOpen && (
        <section
          data-testid="voice-inspector-guide"
          className="shrink-0 border-b border-zinc-800/80 bg-zinc-900/45 px-5 py-3"
        >
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-[11.5px] leading-relaxed">
            <div className="rounded-lg border border-amber-500/25 bg-amber-500/[0.06] px-3 py-2">
              <div className="font-semibold text-amber-200 mb-0.5">
                1. Fix wrong words (“Marked Accurate”)
              </div>
              <p className="text-zinc-300">
                Biggest impact. Listen and fix clips where Bugle misheard names,
                jargon, or your accent. Type the exact words spoken —{" "}
                <span className="text-zinc-100 font-medium">25–50 real fixes</span>{" "}
                is what moves accuracy.
              </p>
            </div>
            <div className="rounded-lg border border-zinc-800 bg-zinc-950/50 px-3 py-2">
              <div className="font-semibold text-zinc-200 mb-0.5">
                2. Skip cut-off or messy audio
              </div>
              <p className="text-zinc-400">
                Clips cut off mid-sentence, silent, or with background voices are
                auto-skipped (<span className="text-red-300">Skipped</span>). You
                can also exclude any noisy clip so it never confuses training.
              </p>
            </div>
            <div className="rounded-lg border border-zinc-800 bg-zinc-950/50 px-3 py-2">
              <div className="font-semibold text-zinc-200 mb-0.5">
                3. Leave accurate clips alone
              </div>
              <p className="text-zinc-400">
                <span className="text-zinc-200">Auto-Saved</span> clips keep your
                normal voice steady automatically. No need to verify clips that
                are already right or nitpick “um” / “uh”.
              </p>
            </div>
          </div>
        </section>
      )}

      {/* Banners */}
      {(error || notice) && (
        <div className="shrink-0 px-5 pt-2.5">
          {error && (
            <div className="px-3 py-2 rounded-lg bg-red-500/15 border border-red-500/30 text-xs text-red-200 flex items-center justify-between gap-2">
              <span className="truncate">{error}</span>
              <button
                type="button"
                onClick={() => setError(null)}
                className="text-red-300 hover:text-white shrink-0"
              >
                Dismiss
              </button>
            </div>
          )}
          {notice && !error && (
            <div className="px-3 py-2 rounded-lg bg-emerald-500/10 border border-emerald-500/30 text-xs text-emerald-200 flex items-center justify-between gap-2">
              <span>{notice}</span>
              <button
                type="button"
                onClick={() => setNotice(null)}
                className="text-emerald-300 hover:text-white shrink-0"
              >
                Dismiss
              </button>
            </div>
          )}
        </div>
      )}

      {/* Main Two-Pane Workbench */}
      <div className="flex-1 min-h-0 flex">
        {/* Left Pane: Triage Filter + Sample Queue */}
        <aside className="w-[380px] shrink-0 border-r border-zinc-800/90 flex flex-col bg-zinc-900/30">
          <div className="p-3 border-b border-zinc-800/80 space-y-2.5">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-zinc-500 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search transcript, Parakeet hearing, or tag…"
                aria-label="Search voice samples"
                className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-zinc-950 border border-zinc-800 text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-amber-500/50"
              />
            </div>

            <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Sample status filter">
              {tabDefs.map((t) => {
                const active = activeTab === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    role="tab"
                    title={t.title}
                    aria-selected={active}
                    onClick={() => setActiveTab(t.id)}
                    className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium border transition-colors ${
                      active
                        ? "bg-amber-500/20 text-amber-200 border-amber-500/40"
                        : "bg-zinc-900/70 text-zinc-400 border-zinc-800 hover:text-zinc-200 hover:border-zinc-700"
                    }`}
                  >
                    <span>{t.label}</span>
                    <span className="text-[10px] opacity-80 tabular-nums">
                      {t.count}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex-1 overflow-y-auto divide-y divide-zinc-800/60">
            {loading ? (
              <div className="p-8 flex flex-col items-center justify-center gap-2 text-xs text-zinc-400">
                <Loader2 className="w-5 h-5 animate-spin text-amber-400" />
                Loading local voice clips…
              </div>
            ) : filteredClips.length === 0 ? (
              <div className="p-8 text-center text-xs text-zinc-500">
                No samples match this filter.
              </div>
            ) : (
              filteredClips.map((clip) => {
                const selected = selectedClip?.clipId === clip.clipId;
                const sm = statusMeta(clip.status);
                const ql = qualityLabel(clip.quality);
                const allTags = [...clip.reasons, ...clip.warnings];
                return (
                  <button
                    key={clip.clipId}
                    type="button"
                    onClick={() => setSelectedClipId(clip.clipId)}
                    className={`w-full text-left px-3.5 py-2.5 transition-colors ${
                      selected
                        ? "bg-amber-500/10 border-l-2 border-l-amber-400"
                        : "hover:bg-zinc-800/40 border-l-2 border-l-transparent"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 mb-1">
                      <div className="flex items-center gap-1.5 min-w-0">
                        {playback.playingKey === clip.clipId ? (
                          <AudioEqualizerBars compact />
                        ) : (
                          <span
                            className={`w-2 h-2 rounded-full shrink-0 ${sm.dotClass}`}
                          />
                        )}
                        <span
                          title={ql.title}
                          className={`text-[10px] px-1.5 py-0.5 rounded border font-medium ${ql.className}`}
                        >
                          {ql.text}
                        </span>
                        <span className="text-[11px] text-zinc-400 tabular-nums">
                          {clip.durationSecs.toFixed(1)}s
                        </span>
                        {clip.wer != null && (
                          <span
                            title={`Word mismatch (WER): ${(clip.wer * 100).toFixed(1)}% vs stock speech model`}
                            className={`text-[10px] tabular-nums px-1.5 py-0.5 rounded ${
                              clip.wer >= 0.25
                                ? "bg-red-500/15 text-red-300"
                                : clip.wer >= 0.1
                                  ? "bg-amber-500/15 text-amber-200"
                                  : "bg-emerald-500/15 text-emerald-300"
                            }`}
                          >
                            {(clip.wer * 100).toFixed(0)}% diff
                          </span>
                        )}
                      </div>
                      <span className="text-[10px] text-zinc-500 truncate">
                        {sourceLabel(clip.source)}
                      </span>
                    </div>

                    <p className="text-xs text-zinc-200 line-clamp-2 leading-relaxed">
                      {clip.referenceText}
                    </p>

                    {clip.timestamp && (
                      <div
                        data-testid="voice-clip-row-time"
                        title={formatFullDateTime(clip.timestamp)}
                        className="mt-1 flex items-center gap-1 text-[10px] font-mono text-zinc-500 tabular-nums"
                      >
                        <Clock className="w-2.5 h-2.5 shrink-0" />
                        <span>{formatDateTime(clip.timestamp)}</span>
                      </div>
                    )}

                    {allTags.length > 0 && (
                      <div className="flex flex-wrap gap-1 mt-1.5">
                        {allTags.slice(0, 3).map((tag) => (
                          <span
                            key={tag}
                            title={describeReason(tag)}
                            className="text-[10px] px-1.5 py-0.5 rounded bg-zinc-800/90 text-zinc-400 border border-zinc-700/70"
                          >
                            {shortReasonLabel(tag)}
                          </span>
                        ))}
                      </div>
                    )}
                  </button>
                );
              })
            )}
          </div>
        </aside>

        {/* Right Pane: Detailed Sample Inspector */}
        <main className="flex-1 min-w-0 overflow-y-auto p-6">
          {!selectedClip ? (
            <div className="h-full flex flex-col items-center justify-center text-center text-zinc-500 gap-2">
              <CheckCircle2 className="w-8 h-8 text-emerald-500/60" />
              <p className="text-sm text-zinc-300">No clip selected</p>
              <p className="text-xs max-w-sm">
                Pick a sample on the left or run a Parakeet audit to inspect
                audio alignment, word diffs, and training quality.
              </p>
            </div>
          ) : (
            <div className="max-w-3xl mx-auto space-y-5">
              {/* Sample Header + Stepper */}
              <div className="flex items-start justify-between gap-4">
                <div className="space-y-1 min-w-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span
                      className={`text-xs px-2 py-0.5 rounded-md border font-medium ${
                        statusMeta(selectedClip.status).badgeClass
                      }`}
                    >
                      {statusMeta(selectedClip.status).label}
                    </span>
                    <span
                      title={qualityLabel(selectedClip.quality).title}
                      className={`text-[11px] px-2 py-0.5 rounded-md border font-medium ${
                        qualityLabel(selectedClip.quality).className
                      }`}
                    >
                      {qualityLabel(selectedClip.quality).text}
                    </span>
                    <span className="text-xs text-zinc-400">
                      {sourceLabel(selectedClip.source)}
                    </span>
                    {selectedClip.appCategory && (
                      <span className="text-xs text-zinc-500">
                        · {selectedClip.appCategory}
                      </span>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[11px] text-zinc-500">
                    {selectedClip.timestamp && (
                      <span
                        data-testid="voice-clip-added-at"
                        title={selectedClip.timestamp}
                        className="inline-flex items-center gap-1 text-zinc-400 tabular-nums select-text"
                      >
                        <Clock className="w-3 h-3 text-zinc-500 shrink-0" />
                        Added {formatFullDateTime(selectedClip.timestamp)}
                      </span>
                    )}
                    <p className="font-mono truncate select-text">
                      {selectedClip.clipId}
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-1.5 shrink-0">
                  <span className="text-xs text-zinc-400 tabular-nums mr-1">
                    {selectedIndex + 1} / {filteredClips.length}
                  </span>
                  <button
                    type="button"
                    onClick={() => stepSelection(-1)}
                    disabled={selectedIndex <= 0}
                    aria-label="Previous sample"
                    className="p-1.5 rounded-lg bg-zinc-900 border border-zinc-800 hover:bg-zinc-800 disabled:opacity-40"
                  >
                    <ChevronLeft className="w-4 h-4" />
                  </button>
                  <button
                    type="button"
                    onClick={() => stepSelection(1)}
                    disabled={selectedIndex >= filteredClips.length - 1}
                    aria-label="Next sample"
                    className="p-1.5 rounded-lg bg-zinc-900 border border-zinc-800 hover:bg-zinc-800 disabled:opacity-40"
                  >
                    <ChevronRight className="w-4 h-4" />
                  </button>
                </div>
              </div>

              {/* Audio Playback & Signal Metrics Card */}
              {(() => {
                const isPlaying = playback.playingKey === selectedClip.clipId;
                const totalDur =
                  isPlaying && playback.duration > 0
                    ? playback.duration
                    : selectedClip.hygiene?.rawDurationSecs ??
                      selectedClip.durationSecs;
                const elapsed = isPlaying ? playback.currentTime : 0;
                const progress = isPlaying
                  ? playback.progress > 0
                    ? playback.progress
                    : totalDur > 0
                      ? Math.min(1, elapsed / totalDur)
                      : 0
                  : 0;
                const analysis = waveformByPath[selectedClip.audioPath];
                const peaks = analysis?.peaks ?? [];
                const leadingDeadSecs = analysis ? analysis.speechStartSecs : 0;
                const trailingDeadSecs = analysis
                  ? Math.max(0, analysis.durationSecs - analysis.speechEndSecs)
                  : 0;
                const hasOuterSilence =
                  analysis != null &&
                  (leadingDeadSecs >= 0.5 || trailingDeadSecs >= 0.6);
                return (
                  <section
                    className={`rounded-xl border p-4 space-y-3 transition-colors ${
                      isPlaying
                        ? "border-amber-500/45 bg-amber-500/[0.06]"
                        : "border-zinc-800 bg-zinc-900/50"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-4">
                      <div className="flex items-center gap-3">
                        <button
                          type="button"
                          onClick={() => void handleTogglePlay(selectedClip)}
                          disabled={loadingAudioKey === selectedClip.clipId}
                          className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-medium border transition-colors ${
                            isPlaying
                              ? "bg-amber-500 text-zinc-950 border-amber-400 shadow-sm shadow-amber-500/20"
                              : "bg-zinc-800 text-zinc-100 border-zinc-700 hover:bg-zinc-700"
                          }`}
                        >
                          {loadingAudioKey === selectedClip.clipId ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          ) : isPlaying ? (
                            <Square className="w-3.5 h-3.5 fill-current" />
                          ) : (
                            <Play className="w-3.5 h-3.5 fill-current" />
                          )}
                          {isPlaying ? "Stop Audio" : "Play Clip"}
                        </button>

                        {isPlaying ? (
                          <div
                            data-testid="voice-playing-indicator"
                            className="inline-flex items-center gap-2 px-2.5 py-1 rounded-full bg-amber-500/15 border border-amber-500/35 text-amber-200 text-[11px] font-medium tabular-nums"
                          >
                            <AudioEqualizerBars />
                            <span>Playing</span>
                            <span className="text-amber-300/80">
                              {elapsed.toFixed(1)}s / {totalDur.toFixed(1)}s
                            </span>
                          </div>
                        ) : (
                          <span className="text-[11px] text-zinc-500">
                            Space to play/stop
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-4 text-xs tabular-nums">
                        <div>
                          <div className="text-[10px] uppercase tracking-wider text-zinc-500">
                            Duration
                          </div>
                          <div className="text-zinc-200 font-medium">
                            {selectedClip.hygiene
                              ? `${selectedClip.hygiene.rawDurationSecs.toFixed(1)}s raw · ${selectedClip.hygiene.trimmedDurationSecs.toFixed(1)}s speech`
                              : `${selectedClip.durationSecs.toFixed(1)}s`}
                          </div>
                        </div>
                        {selectedClip.hygiene && (
                          <>
                            <div>
                              <div className="text-[10px] uppercase tracking-wider text-zinc-500">
                                Pace
                              </div>
                              <div className="text-zinc-200 font-medium">
                                {selectedClip.hygiene.wordsPerSec.toFixed(1)} w/s
                              </div>
                            </div>
                            <div
                              title={`Speech RMS: ${selectedClip.hygiene.speechRms.toFixed(4)}`}
                            >
                              <div className="text-[10px] uppercase tracking-wider text-zinc-500">
                                Mic Level
                              </div>
                              <div
                                className={`font-medium ${
                                  micLevelMeta(selectedClip.hygiene.speechRms)
                                    .className
                                }`}
                              >
                                {micLevelMeta(selectedClip.hygiene.speechRms).label}
                              </div>
                            </div>
                          </>
                        )}
                        {selectedClip.wer != null && (
                          <div title="Word Error Rate (WER) between current transcript and stock Parakeet">
                            <div className="text-[10px] uppercase tracking-wider text-zinc-500">
                              Word Mismatch
                            </div>
                            <div className="text-zinc-200 font-medium">
                              {(selectedClip.wer * 100).toFixed(0)}%
                            </div>
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Interactive Waveform / Playback Progress Scrubber */}
                    {(peaks.length > 0 || isPlaying) && (
                      <div className="space-y-1.5">
                        <div
                          role="slider"
                          tabIndex={0}
                          aria-label="Audio playback position"
                          aria-valuemin={0}
                          aria-valuemax={Math.round(totalDur * 10) / 10}
                          aria-valuenow={Math.round(elapsed * 10) / 10}
                          onClick={(e) => {
                            if (!isPlaying) {
                              void handleTogglePlay(selectedClip);
                              return;
                            }
                            const rect = e.currentTarget.getBoundingClientRect();
                            if (rect.width > 0) {
                              playback.seek((e.clientX - rect.left) / rect.width);
                            }
                          }}
                          onKeyDown={(e) => {
                            if (!isPlaying) return;
                            if (e.key === "ArrowRight") {
                              e.preventDefault();
                              playback.seek(Math.min(1, progress + 0.1));
                            } else if (e.key === "ArrowLeft") {
                              e.preventDefault();
                              playback.seek(Math.max(0, progress - 0.1));
                            }
                          }}
                          title={
                            isPlaying
                              ? "Click anywhere on the waveform to seek"
                              : "Click to play clip"
                          }
                          className="cursor-pointer rounded-lg bg-zinc-950/80 border border-zinc-800/90 px-3 py-2 flex items-center gap-3 select-none"
                        >
                          {peaks.length > 0 ? (
                            <div className="relative flex-1 h-8 flex items-center gap-[2px]">
                              {peaks.map((amp, idx) => {
                                const barFrac = (idx + 0.5) / peaks.length;
                                const inSpeechWindow =
                                  !hasOuterSilence ||
                                  (barFrac >= analysis.speechStartFrac &&
                                    barFrac <= analysis.speechEndFrac);
                                const passed = isPlaying && barFrac <= progress;
                                const activeBar =
                                  isPlaying &&
                                  Math.abs(barFrac - progress) < 1 / peaks.length;
                                return (
                                  <span
                                    key={idx}
                                    className={`flex-1 rounded-full transition-colors duration-75 ${
                                      activeBar
                                        ? "bg-amber-300"
                                        : passed
                                          ? inSpeechWindow
                                            ? "bg-amber-400"
                                            : "bg-amber-400/40"
                                          : inSpeechWindow
                                            ? isPlaying
                                              ? "bg-zinc-600"
                                              : "bg-zinc-600/80"
                                            : "bg-zinc-800/75"
                                    }`}
                                    style={{
                                      height: `${Math.max(14, Math.round(amp * 100))}%`,
                                    }}
                                  />
                                );
                              })}
                              {hasOuterSilence && analysis.speechStartFrac > 0.02 && (
                                <span
                                  aria-hidden="true"
                                  className="pointer-events-none absolute top-0 bottom-0 w-px bg-emerald-400/70"
                                  style={{
                                    left: `${analysis.speechStartFrac * 100}%`,
                                  }}
                                />
                              )}
                              {hasOuterSilence && analysis.speechEndFrac < 0.98 && (
                                <span
                                  aria-hidden="true"
                                  className="pointer-events-none absolute top-0 bottom-0 w-px bg-emerald-400/70"
                                  style={{
                                    left: `${analysis.speechEndFrac * 100}%`,
                                  }}
                                />
                              )}
                            </div>
                          ) : (
                            <div className="flex-1 h-1.5 rounded-full bg-zinc-800 overflow-hidden">
                              <div
                                className="h-full bg-amber-400 rounded-full transition-[width] duration-75"
                                style={{ width: `${Math.max(4, progress * 100)}%` }}
                              />
                            </div>
                          )}
                          <span className="text-[10px] font-mono tabular-nums text-zinc-400 shrink-0">
                            {elapsed.toFixed(1)}s / {totalDur.toFixed(1)}s
                          </span>
                        </div>

                        {hasOuterSilence && (
                          <div
                            data-testid="voice-trim-window-caption"
                            className="flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] text-zinc-400"
                          >
                            <span>
                              Training speech window:{" "}
                              <span className="text-emerald-300 font-medium tabular-nums">
                                {analysis.speechStartSecs.toFixed(1)}s–
                                {analysis.speechEndSecs.toFixed(1)}s
                              </span>
                              {trailingDeadSecs >= 0.6 && (
                                <>
                                  {" "}
                                  · {trailingDeadSecs.toFixed(1)}s trailing silence
                                  auto-trimmed in training
                                </>
                              )}
                            </span>
                            {trailingDeadSecs >= 0.6 && (
                              <label className="inline-flex items-center gap-1.5 text-[11px] text-zinc-300 cursor-pointer">
                                <input
                                  type="checkbox"
                                  checked={skipTrailingSilence}
                                  onChange={(e) =>
                                    setSkipTrailingSilence(e.target.checked)
                                  }
                                  className="rounded border-zinc-600 bg-zinc-900 text-emerald-400 focus:ring-emerald-500/40"
                                />
                                Auto-stop at speech end
                              </label>
                            )}
                          </div>
                        )}
                      </div>
                    )}
                  </section>
                );
              })()}

              {/* Health Diagnosis */}
              {(selectedClip.reasons.length > 0 ||
                selectedClip.warnings.length > 0 ||
                selectedClip.duplicateOf ||
                selectedClip.exclusionReason) && (
                <section
                  className={`rounded-xl border p-4 space-y-2 ${
                    selectedClip.reasons.length > 0
                      ? "bg-red-500/10 border-red-500/30"
                      : selectedClip.duplicateOf
                        ? "bg-sky-500/10 border-sky-500/30"
                        : "bg-amber-500/10 border-amber-500/30"
                  }`}
                >
                  <div className="flex items-center gap-2 text-xs font-semibold">
                    {selectedClip.reasons.length > 0 ? (
                      <>
                        <ShieldAlert className="w-4 h-4 text-red-300" />
                        <span className="text-red-200">
                          Auto-Skipped From Training
                        </span>
                      </>
                    ) : selectedClip.duplicateOf ? (
                      <>
                        <Copy className="w-4 h-4 text-sky-300" />
                        <span className="text-sky-200">
                          Duplicate of {selectedClip.duplicateOf} (Auto-Ignored)
                        </span>
                      </>
                    ) : (
                      <>
                        <AlertTriangle className="w-4 h-4 text-amber-300" />
                        <span className="text-amber-200">Worth a Quick Check</span>
                      </>
                    )}
                  </div>
                  {selectedClip.reasons.length > 0 && (
                    <p className="text-[11px] text-red-200/80">
                      Bugle automatically skips this clip during training so mismatched audio won&apos;t hurt accuracy. Exclude/delete it, or fix the text if the audio is actually complete.
                    </p>
                  )}
                  <ul className="space-y-1 text-xs text-zinc-200 list-disc pl-5">
                    {[...selectedClip.reasons, ...selectedClip.warnings].map(
                      (tag) => (
                        <li key={tag} title={tag}>
                          {describeReason(tag)}
                        </li>
                      )
                    )}
                    {selectedClip.exclusionReason && (
                      <li>
                        Excluded reason:{" "}
                        <span className="font-mono text-[11px]">
                          {selectedClip.exclusionReason}
                        </span>
                      </li>
                    )}
                  </ul>
                </section>
              )}

              {/* Word-Level Diff: Training Label vs Base Parakeet */}
              {diff && (
                <section className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4 space-y-3 select-text">
                  <div className="flex items-center justify-between gap-2">
                    <h2 className="text-xs font-semibold text-zinc-300">
                      What Changed vs. Stock Speech Model
                    </h2>
                    <span className="text-[11px] text-zinc-500">
                      Highlighted words are what training will learn from
                    </span>
                  </div>

                  <div className="space-y-2.5">
                    <div className="rounded-lg bg-zinc-950/80 border border-zinc-800/90 p-3">
                      <div className="text-[10px] uppercase tracking-wider text-zinc-500 mb-1.5">
                        Current Transcript
                      </div>
                      <p className="text-xs leading-relaxed flex flex-wrap gap-x-1 gap-y-1">
                        {diff.refTokens.map((tok, idx) => (
                          <span
                            key={`r-${idx}`}
                            className={
                              tok.kind === "only_ref"
                                ? "px-1 rounded bg-amber-500/20 text-amber-200 border border-amber-500/30"
                                : "text-zinc-200"
                            }
                          >
                            {tok.word}
                          </span>
                        ))}
                      </p>
                    </div>

                    <div className="rounded-lg bg-zinc-950/80 border border-zinc-800/90 p-3">
                      <div className="text-[10px] uppercase tracking-wider text-zinc-500 mb-1.5">
                        Stock Model Heard
                      </div>
                      {diff.hypTokens.length === 0 ? (
                        <p className="text-xs italic text-red-300">
                          (Empty decode — Parakeet heard no speech)
                        </p>
                      ) : (
                        <p className="text-xs leading-relaxed flex flex-wrap gap-x-1 gap-y-1">
                          {diff.hypTokens.map((tok, idx) => (
                            <span
                              key={`h-${idx}`}
                              className={
                                tok.kind === "only_hyp"
                                  ? "px-1 rounded bg-sky-500/20 text-sky-200 border border-sky-500/30"
                                  : "text-zinc-300"
                              }
                            >
                              {tok.word}
                            </span>
                          ))}
                        </p>
                      )}
                    </div>
                  </div>
                </section>
              )}

              {/* Inline Label Editor + Actions */}
              <section className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-4 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="voice-inspector-label-editor"
                    className="text-xs font-semibold text-zinc-200"
                  >
                    Spoken Transcript (type the exact words heard in the clip)
                  </label>
                  <span className="text-[11px] text-zinc-500">
                    ⌘Enter to save
                  </span>
                </div>

                <textarea
                  id="voice-inspector-label-editor"
                  ref={editorRef}
                  rows={4}
                  value={draftText}
                  onChange={(e) => setDraftText(e.target.value)}
                  className="w-full rounded-lg bg-zinc-950 border border-zinc-800 p-3 text-xs text-zinc-100 leading-relaxed focus:outline-none focus:border-amber-500/50 select-text"
                />

                {!isDirty && !isAlreadyGold && selectedClip.wer === 0 && (
                  <p className="text-[11px] text-zinc-400">
                    Stock model already matches this clip — no need to verify
                    unless you hear a wrong word.
                  </p>
                )}

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        void handleSaveLabel(selectedClip, draftText)
                      }
                      disabled={saving || !canSaveAsGold}
                      title={
                        isDirty
                          ? "Save your edit and mark this clip accurate (weighted 2.5× during training)"
                          : !isAlreadyGold
                            ? "Confirm this transcript matches the audio (G)"
                            : "Already marked accurate — edit text above to update"
                      }
                      className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-medium border disabled:opacity-40 transition-colors ${
                        !isDirty && !isAlreadyGold && selectedClip.wer === 0
                          ? "bg-zinc-800/80 text-zinc-300 border-zinc-700 hover:bg-zinc-700/80"
                          : "bg-emerald-500/20 text-emerald-200 border-emerald-500/40 hover:bg-emerald-500/30"
                      }`}
                    >
                      <Save className="w-3.5 h-3.5" />
                      {isDirty
                        ? "Save & Mark Accurate"
                        : isAlreadyGold
                          ? "Marked Accurate"
                          : "Mark Accurate"}
                    </button>

                    {selectedClip.baseHypothesis &&
                      selectedClip.baseHypothesis.trim() !==
                        selectedClip.referenceText.trim() && (
                        <button
                          type="button"
                          onClick={() => {
                            const hyp = selectedClip.baseHypothesis!.trim();
                            setDraftText(hyp);
                            void handleSaveLabel(selectedClip, hyp);
                          }}
                          disabled={saving}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-sky-500/15 text-sky-200 border border-sky-500/30 hover:bg-sky-500/25 disabled:opacity-40 transition-colors"
                        >
                          <Sparkles className="w-3.5 h-3.5" />
                          Use Parakeet Text
                        </button>
                      )}

                    <button
                      type="button"
                      onClick={() => void handleToggleExclude(selectedClip)}
                      disabled={saving}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
                        selectedClip.status === "excluded"
                          ? "bg-amber-500/15 text-amber-200 border-amber-500/30 hover:bg-amber-500/25"
                          : "bg-zinc-800 text-zinc-200 border-zinc-700 hover:bg-zinc-700"
                      }`}
                    >
                      {selectedClip.status === "excluded" ? (
                        <>
                          <RotateCcw className="w-3.5 h-3.5" />
                          Restore to Training
                        </>
                      ) : (
                        <>
                          <EyeOff className="w-3.5 h-3.5" />
                          Exclude from Training
                        </>
                      )}
                    </button>
                  </div>

                  <div>
                    {confirmDeleteId === selectedClip.clipId ? (
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => void handleDeleteClip(selectedClip)}
                          disabled={saving}
                          className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-red-600 text-white hover:bg-red-500"
                        >
                          Confirm Delete
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteId(null)}
                          className="px-2 py-1.5 rounded-lg text-xs text-zinc-400 hover:text-zinc-200"
                        >
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(selectedClip.clipId)}
                        disabled={saving}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-red-300 hover:bg-red-500/15 border border-transparent hover:border-red-500/30 transition-colors"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        Delete Clip
                      </button>
                    )}
                  </div>
                </div>
              </section>

              <p className="text-[11px] text-zinc-500 font-mono truncate select-text">
                WAV: {selectedClip.audioPath}
              </p>
            </div>
          )}
        </main>
      </div>

      {/* Footer Shortcut Legend */}
      <footer className="shrink-0 border-t border-zinc-800/80 bg-zinc-900/60 px-5 py-2 flex items-center justify-between text-[11px] text-zinc-500">
        <div className="flex items-center gap-4 flex-wrap">
          <span>
            <kbd className="px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-300 font-mono text-[10px]">
              Space
            </kbd>{" "}
            Play / Stop
          </span>
          <span>
            <kbd className="px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-300 font-mono text-[10px]">
              J / K
            </kbd>{" "}
            Next / Prev
          </span>
          <span>
            <kbd className="px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-300 font-mono text-[10px]">
              E
            </kbd>{" "}
            Edit label
          </span>
          <span>
            <kbd className="px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-300 font-mono text-[10px]">
              G
            </kbd>{" "}
            Mark Accurate
          </span>
          <span>
            <kbd className="px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-300 font-mono text-[10px]">
              X
            </kbd>{" "}
            Exclude / Restore
          </span>
        </div>
        <span className="tabular-nums">
          {counts
            ? `${counts.ready} ready (${counts.gold} marked accurate) · ${counts.quarantined} auto-skipped · ${counts.excluded} excluded`
            : ""}
        </span>
      </footer>
    </div>
  );
}
