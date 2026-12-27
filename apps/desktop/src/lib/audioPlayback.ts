import { useCallback, useEffect, useMemo, useRef, useState } from "react";

export interface WavPlaybackControls {
  /** Key of the clip currently playing, or null when idle. */
  playingKey: string | null;
  /** Play a base64-encoded WAV clip under `key` (stops any previous clip). */
  play: (wavBase64: string, key: string) => void;
  /** Toggle playback for `key` (stops if currently playing `key`, otherwise plays). */
  toggle: (wavBase64: string, key: string) => void;
  /** Stop any currently playing clip. */
  stop: () => void;
}

/**
 * Lightweight browser/WebView WAV playback hook for Zoom-style mic test loopback
 * and voiceprint sample replay. Automatically stops playback on unmount or new capture.
 */
export function useWavPlayback(): WavPlaybackControls {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const playingKeyRef = useRef<string | null>(null);
  const mountedRef = useRef(true);
  const [playingKey, setPlayingKey] = useState<string | null>(null);

  const stop = useCallback(() => {
    const cur = audioRef.current;
    if (cur) {
      cur.onended = null;
      cur.onerror = null;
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
    }
  }, []);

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
        }

        const clearIfCurrent = () => {
          if (audioRef.current === audio) {
            try {
              audio.src = "";
            } catch {
              // ignore
            }
            audioRef.current = null;
            playingKeyRef.current = null;
            if (mountedRef.current) {
              setPlayingKey(null);
            }
          }
        };
        audio.onended = clearIfCurrent;
        audio.onerror = clearIfCurrent;

        const playRes = audio.play();
        if (playRes && typeof playRes.catch === "function") {
          playRes.catch(() => {
            clearIfCurrent();
          });
        }
      } catch {
        stop();
      }
    },
    [stop]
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

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      stop();
    };
  }, [stop]);

  return useMemo(
    () => ({ playingKey, play, toggle, stop }),
    [playingKey, play, toggle, stop]
  );
}
