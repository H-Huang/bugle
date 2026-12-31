import { memo, useEffect, useRef, useState } from "react";
import { Loader2, Square, Volume2 } from "lucide-react";
import type { WavPlaybackControls } from "../lib/audioPlayback";
import { formatDateTime, formatFullDateTime } from "../lib/hooks";
import { api } from "../lib/ipc";
import type { OwnerVoiceEnrollmentClip } from "../types";

export interface EnrolledVoiceClipsListProps {
  clips: readonly OwnerVoiceEnrollmentClip[];
  playback: WavPlaybackControls;
  /** Optional map of clipId -> base64 WAV already loaded in memory. */
  preloadedWavs?: Readonly<Record<string, string>>;
  compact?: boolean;
  disabled?: boolean;
}

/**
 * Persistent playback list for all archived owner voiceprint enrollment clips.
 * Fetches WAV audio lazily on demand via `getOwnerVoiceEnrollmentClipWav` and
 * caches it in-memory so replaying any enrolled sample is instantaneous.
 */
export const EnrolledVoiceClipsList = memo(function EnrolledVoiceClipsList({
  clips,
  playback,
  preloadedWavs,
  compact = false,
  disabled = false,
}: EnrolledVoiceClipsListProps) {
  const wavCacheRef = useRef<Map<string, string>>(new Map());
  const disabledRef = useRef(disabled);
  disabledRef.current = disabled;
  const mountedRef = useRef(true);
  const playReqIdRef = useRef(0);
  const [loadingClipId, setLoadingClipId] = useState<string | null>(null);
  const [errorText, setErrorText] = useState<string | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      playReqIdRef.current += 1;
    };
  }, []);

  useEffect(() => {
    if (disabled) {
      playReqIdRef.current += 1;
    }
  }, [disabled]);

  if (!clips.length) {
    return null;
  }

  const handleToggleClip = async (clip: OwnerVoiceEnrollmentClip) => {
    if (disabledRef.current) return;
    const key = `clip:${clip.id}`;
    if (playback.playingKey === key) {
      playReqIdRef.current += 1;
      playback.stop();
      return;
    }

    const reqId = ++playReqIdRef.current;
    setErrorText(null);
    const cached =
      preloadedWavs?.[clip.id] ?? wavCacheRef.current.get(clip.id);
    if (cached) {
      playback.play(cached, key);
      return;
    }

    if (typeof api.getOwnerVoiceEnrollmentClipWav !== "function") {
      return;
    }

    setLoadingClipId(clip.id);
    try {
      const wavB64 = await api.getOwnerVoiceEnrollmentClipWav(clip.id);
      wavCacheRef.current.set(clip.id, wavB64);
      if (
        !mountedRef.current ||
        disabledRef.current ||
        reqId !== playReqIdRef.current
      ) {
        return;
      }
      playback.play(wavB64, key);
    } catch (err) {
      if (mountedRef.current && reqId === playReqIdRef.current) {
        setErrorText(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (mountedRef.current) {
        setLoadingClipId((cur) => (cur === clip.id ? null : cur));
      }
    }
  };

  return (
    <div
      data-testid="enrolled-voice-clips-list"
      className={`rounded-lg border border-white/8 bg-white/[0.025] ${
        compact ? "p-2" : "p-2.5"
      }`}
    >
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <span className="text-[10px] font-semibold text-slate-300">
          Enrolled samples ({clips.length})
        </span>
        <span className="text-[9.5px] text-slate-500">
          Click Play to hear what HUD learned
        </span>
      </div>

      <div className="max-h-36 space-y-1 overflow-y-auto pr-0.5">
        {clips.map((clip, idx) => {
          const key = `clip:${clip.id}`;
          const isPlaying = playback.playingKey === key;
          const isLoading = loadingClipId === clip.id;
          return (
            <div
              key={clip.id}
              className={`flex items-center justify-between gap-2 rounded-md border px-2 py-1 text-[10px] transition ${
                isPlaying
                  ? "border-emerald-400/35 bg-emerald-500/10 text-emerald-100"
                  : "border-white/6 bg-black/20 text-slate-300"
              }`}
            >
              <div className="flex min-w-0 items-center gap-1.5">
                <span className="shrink-0 font-mono text-[9.5px] text-slate-400">
                  #{idx + 1}
                </span>
                <span className="truncate" title={clip.promptText}>
                  {clip.promptText}
                </span>
                <span className="shrink-0 font-mono text-[9.5px] text-slate-500">
                  {clip.durationSecs.toFixed(1)}s
                </span>
                {clip.createdAt && (
                  <span
                    data-testid="enrolled-clip-time"
                    title={formatFullDateTime(clip.createdAt)}
                    className="shrink-0 font-mono text-[9px] text-slate-500 tabular-nums"
                  >
                    · {formatDateTime(clip.createdAt)}
                  </span>
                )}
              </div>

              <button
                type="button"
                data-testid={`enrolled-clip-play-${clip.id}`}
                disabled={disabled || isLoading}
                onClick={() => void handleToggleClip(clip)}
                className={`inline-flex shrink-0 items-center gap-1 rounded border px-1.5 py-0.5 text-[9.5px] font-medium transition disabled:opacity-40 ${
                  isPlaying
                    ? "border-emerald-300/45 bg-emerald-500/20 text-emerald-100 hover:bg-emerald-500/30"
                    : "border-white/12 bg-white/[0.06] text-slate-200 hover:bg-white/15"
                }`}
              >
                {isLoading ? (
                  <>
                    <Loader2 className="h-2.5 w-2.5 animate-spin" />
                    <span>Loading</span>
                  </>
                ) : isPlaying ? (
                  <>
                    <Square className="h-2.5 w-2.5 fill-current" />
                    <span>Stop</span>
                  </>
                ) : (
                  <>
                    <Volume2 className="h-2.5 w-2.5" />
                    <span>Play</span>
                  </>
                )}
              </button>
            </div>
          );
        })}
      </div>

      {errorText && (
        <div className="mt-1.5 rounded border border-rose-400/30 bg-rose-500/10 px-2 py-1 text-[9.5px] text-rose-200">
          {errorText}
        </div>
      )}
    </div>
  );
});
