import { useCallback, useEffect, useMemo, useRef, useState } from "react";

export interface WavPlaybackControls {
  /** Key of the clip currently playing, or null when idle. */
  playingKey: string | null;
  /** Elapsed playback position in seconds (0 when idle). */
  currentTime: number;
  /** Total duration of the currently playing audio in seconds (0 until metadata loads). */
  duration: number;
  /** Normalized playback progress in [0, 1] (0 when idle). */
  progress: number;
  /** Play a base64-encoded WAV clip under `key` (stops any previous clip). */
  play: (wavBase64: string, key: string) => void;
  /** Toggle playback for `key` (stops if currently playing `key`, otherwise plays). */
  toggle: (wavBase64: string, key: string) => void;
  /** Seek the currently playing clip to a normalized position in [0, 1]. */
  seek: (fraction: number) => void;
  /** Stop any currently playing clip. */
  stop: () => void;
}

export interface WavWaveformAnalysis {
  peaks: number[];
  durationSecs: number;
  /** Normalized [0, 1] start of the speech window after outer-silence trimming. */
  speechStartFrac: number;
  /** Normalized [0, 1] end of the speech window after outer-silence trimming. */
  speechEndFrac: number;
  /** Speech window start in seconds. */
  speechStartSecs: number;
  /** Speech window end in seconds. */
  speechEndSecs: number;
}

/**
 * Decodes normalized amplitude bars (0.1..1.0) AND outer-silence trim boundaries
 * directly from a base64-encoded PCM WAV, matching `voice_lora.dataset.trim_silence`.
 * Returns null if the payload is not a valid PCM/float WAV.
 */
export function analyzeWavWaveform(
  wavBase64: string,
  barCount = 48
): WavWaveformAnalysis | null {
  if (!wavBase64 || barCount <= 0) return null;
  try {
    const raw = atob(wavBase64);
    const len = raw.length;
    if (len < 44) return null;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
      bytes[i] = raw.charCodeAt(i);
    }
    const view = new DataView(bytes.buffer);
    const tag = (offset: number) =>
      String.fromCharCode(
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3]
      );
    if (tag(0) !== "RIFF" || tag(8) !== "WAVE") return null;

    let audioFormat = 1;
    let numChannels = 1;
    let sampleRate = 16000;
    let bitsPerSample = 16;
    let dataOffset = -1;
    let dataSize = 0;

    let cursor = 12;
    while (cursor + 8 <= len) {
      const id = tag(cursor);
      const size = view.getUint32(cursor + 4, true);
      const body = cursor + 8;
      if (id === "fmt " && body + 16 <= len) {
        audioFormat = view.getUint16(body, true);
        numChannels = Math.max(1, view.getUint16(body + 2, true));
        sampleRate = Math.max(1, view.getUint32(body + 4, true));
        bitsPerSample = view.getUint16(body + 14, true);
      } else if (id === "data") {
        dataOffset = body;
        dataSize = Math.min(size, Math.max(0, len - body));
        break;
      }
      cursor = body + size + (size & 1);
    }

    if (dataOffset < 0 || dataSize <= 0) return null;
    const bytesPerSample = bitsPerSample / 8;
    if (
      (audioFormat !== 1 || bitsPerSample !== 16) &&
      (audioFormat !== 3 || bitsPerSample !== 32)
    ) {
      return null;
    }

    const totalSamples = Math.floor(dataSize / bytesPerSample);
    if (totalSamples < barCount) return null;
    const totalFrames = Math.floor(totalSamples / numChannels);
    const durationSecs = totalFrames / sampleRate;

    const readSampleAbs = (sampleIndex: number) => {
      const off = dataOffset + sampleIndex * bytesPerSample;
      return audioFormat === 3
        ? Math.abs(view.getFloat32(off, true))
        : Math.abs(view.getInt16(off, true) / 32768);
    };

    const bucketSize = totalSamples / barCount;
    const rawEnergies = new Float32Array(barCount);
    const bucketRms = new Float32Array(barCount);
    let maxEnergy = 0;
    let peakRms = 0;

    for (let b = 0; b < barCount; b++) {
      const start = Math.floor(b * bucketSize);
      const end = Math.min(
        totalSamples,
        Math.max(start + 1, Math.floor((b + 1) * bucketSize))
      );
      // Sample at most ~256 points per bucket to keep decoding sub-millisecond even on 60s clips
      const stride = Math.max(1, Math.floor((end - start) / 256));
      let sumSq = 0;
      let peak = 0;
      let count = 0;
      for (let s = start; s < end; s += stride) {
        const v = readSampleAbs(s);
        sumSq += v * v;
        if (v > peak) peak = v;
        count++;
      }
      const rms = count > 0 ? Math.sqrt(sumSq / count) : 0;
      const energy = rms * 0.65 + peak * 0.35;
      bucketRms[b] = rms;
      rawEnergies[b] = energy;
      if (energy > maxEnergy) maxEnergy = energy;
      if (rms > peakRms) peakRms = rms;
    }

    const norm = Math.max(maxEnergy, 0.005);
    const peaks: number[] = new Array(barCount);
    for (let b = 0; b < barCount; b++) {
      const scaled = Math.min(1, rawEnergies[b] / norm);
      peaks[b] = Number(Math.max(0.1, scaled).toFixed(3));
    }

    // Compute speech trim window using the same adaptive RMS gate as voice-lora trim_silence
    // (8% of peak RMS, floor 0.002) + 250ms padding.
    let speechStartSecs = 0;
    let speechEndSecs = durationSecs;
    if (peakRms >= 1e-5 && durationSecs > 0) {
      const threshold = Math.max(peakRms * 0.08, 0.002);
      const isActive = (i: number) => bucketRms[i] >= threshold;
      const isSustained = (i: number) =>
        isActive(i) &&
        ((i > 0 && isActive(i - 1)) || (i + 1 < barCount && isActive(i + 1)));

      let first = -1;
      let last = -1;
      for (let i = 0; i < barCount; i++) {
        if (isSustained(i)) {
          first = i;
          break;
        }
      }
      for (let i = barCount - 1; i >= 0; i--) {
        if (isSustained(i)) {
          last = i;
          break;
        }
      }
      if (first < 0) {
        for (let i = 0; i < barCount; i++) {
          if (isActive(i)) {
            first = i;
            break;
          }
        }
      }
      if (last < 0) {
        for (let i = barCount - 1; i >= 0; i--) {
          if (isActive(i)) {
            last = i;
            break;
          }
        }
      }
      if (first >= 0 && last >= first) {
        const padSecs = 0.25;
        speechStartSecs = Math.max(0, (first / barCount) * durationSecs - padSecs);
        speechEndSecs = Math.min(
          durationSecs,
          ((last + 1) / barCount) * durationSecs + padSecs
        );
      }
    }

    const speechStartFrac =
      durationSecs > 0 ? Math.max(0, Math.min(1, speechStartSecs / durationSecs)) : 0;
    const speechEndFrac =
      durationSecs > 0
        ? Math.max(speechStartFrac, Math.min(1, speechEndSecs / durationSecs))
        : 1;

    return {
      peaks,
      durationSecs,
      speechStartFrac,
      speechEndFrac,
      speechStartSecs,
      speechEndSecs,
    };
  } catch {
    return null;
  }
}

/**
 * Decodes normalized amplitude bars (0.1..1.0) directly from a base64-encoded PCM WAV.
 * Returns an empty array if the payload is not a valid PCM/float WAV.
 */
export function extractWavWaveformPeaks(
  wavBase64: string,
  barCount = 48
): number[] {
  return analyzeWavWaveform(wavBase64, barCount)?.peaks ?? [];
}

/**
 * Lightweight browser/WebView WAV playback hook for Zoom-style mic test loopback,
 * voiceprint sample replay, and Voice Dataset Inspector playback with live progress.
 * Automatically stops playback on unmount or new capture.
 */
export function useWavPlayback(): WavPlaybackControls {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const playingKeyRef = useRef<string | null>(null);
  const rafRef = useRef<number | null>(null);
  const mountedRef = useRef(true);
  const [playingKey, setPlayingKey] = useState<string | null>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  const cancelRaf = useCallback(() => {
    if (rafRef.current !== null && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  }, []);

  const stop = useCallback(() => {
    cancelRaf();
    const cur = audioRef.current;
    if (cur) {
      cur.onended = null;
      cur.onerror = null;
      cur.onloadedmetadata = null;
      cur.ontimeupdate = null;
      try {
        cur.pause();
        cur.currentTime = 0;
        cur.src = "";
      } catch {
        // Ignore teardown errors in headless/test environments
      }
      audioRef.current = null;
    }
    playingKeyRef.current = null;
    if (mountedRef.current) {
      setPlayingKey(null);
      setCurrentTime(0);
      setDuration(0);
    }
  }, [cancelRaf]);

  const play = useCallback(
    (wavBase64: string, key: string) => {
      stop();
      if (!mountedRef.current || !wavBase64 || typeof Audio === "undefined") {
        return;
      }
      try {
        const audio = new Audio(`data:audio/wav;base64,${wavBase64}`);
        audioRef.current = audio;
        playingKeyRef.current = key;
        if (mountedRef.current) {
          setPlayingKey(key);
          setCurrentTime(0);
          setDuration(
            Number.isFinite(audio.duration) && audio.duration > 0
              ? audio.duration
              : 0
          );
        }

        const syncClock = () => {
          if (!mountedRef.current || audioRef.current !== audio) return;
          const dur =
            Number.isFinite(audio.duration) && audio.duration > 0
              ? audio.duration
              : 0;
          const ct = Number.isFinite(audio.currentTime) ? audio.currentTime : 0;
          setDuration(dur);
          setCurrentTime(ct);
        };

        const tick = () => {
          if (!mountedRef.current || audioRef.current !== audio) return;
          syncClock();
          if (!audio.paused && !audio.ended && typeof requestAnimationFrame === "function") {
            rafRef.current = requestAnimationFrame(tick);
          } else {
            rafRef.current = null;
          }
        };

        const clearIfCurrent = () => {
          if (audioRef.current === audio) {
            cancelRaf();
            try {
              audio.src = "";
            } catch {
              // ignore
            }
            audioRef.current = null;
            playingKeyRef.current = null;
            if (mountedRef.current) {
              setPlayingKey(null);
              setCurrentTime(0);
              setDuration(0);
            }
          }
        };

        audio.onloadedmetadata = syncClock;
        audio.ontimeupdate = syncClock;
        audio.onended = clearIfCurrent;
        audio.onerror = clearIfCurrent;

        const playRes = audio.play();
        if (typeof requestAnimationFrame === "function") {
          rafRef.current = requestAnimationFrame(tick);
        }
        if (playRes && typeof playRes.catch === "function") {
          playRes.catch(() => {
            clearIfCurrent();
          });
        }
      } catch {
        stop();
      }
    },
    [stop, cancelRaf]
  );

  const toggle = useCallback(
    (wavBase64: string, key: string) => {
      if (playingKeyRef.current === key) {
        stop();
      } else {
        play(wavBase64, key);
      }
    },
    [play, stop]
  );

  const seek = useCallback((fraction: number) => {
    const cur = audioRef.current;
    if (!cur || !Number.isFinite(cur.duration) || cur.duration <= 0) return;
    const clamped = Math.max(0, Math.min(1, fraction));
    const target = clamped * cur.duration;
    try {
      cur.currentTime = target;
      if (mountedRef.current) {
        setCurrentTime(target);
      }
    } catch {
      // Ignore seek errors on unloaded media
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      stop();
    };
  }, [stop]);

  const progress =
    playingKey !== null && duration > 0
      ? Math.max(0, Math.min(1, currentTime / duration))
      : 0;

  return useMemo(
    () => ({
      playingKey,
      currentTime,
      duration,
      progress,
      play,
      toggle,
      seek,
      stop,
    }),
    [playingKey, currentTime, duration, progress, play, toggle, seek, stop]
  );
}
