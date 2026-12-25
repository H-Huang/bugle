export type AudioLevelChannel = "voice" | "call";

type Listener = (level: number) => void;

const levels: Record<AudioLevelChannel, number> = {
  voice: 0,
  call: 0,
};

const listeners: Record<AudioLevelChannel, Set<Listener>> = {
  voice: new Set(),
  call: new Set(),
};

export function setAudioLevel(channel: AudioLevelChannel, level: number): void {
  const clamped = Number.isFinite(level) ? Math.max(0, level) : 0;
  if (Math.abs(levels[channel] - clamped) < 1e-4) return;
  levels[channel] = clamped;
  for (const fn of listeners[channel]) {
    fn(clamped);
  }
}

export function getAudioLevel(channel: AudioLevelChannel): number {
  return levels[channel];
}

export function subscribeAudioLevel(
  channel: AudioLevelChannel,
  fn: Listener
): () => void {
  listeners[channel].add(fn);
  return () => {
    listeners[channel].delete(fn);
  };
}
