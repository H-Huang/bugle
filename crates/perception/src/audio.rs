use anyhow::{anyhow, Context, Result};
pub use call_core::record::{
    effective_mic_vad_threshold, is_record_stt_noise, CallSessionState, CallSessionTracker,
    EchoDeduplicator, RecordAudioChunker, RecoveryAction, SegmentDisposition, StreamRecoveryPolicy,
};
pub use dictation_core::dsp::{
    compute_rms, dedup_overlap_prefix, finish_process_mic_pcm_from_hpf, process_mic_pcm,
    process_mic_pcm_with_tracker, sanitize_pcm_in_place, sanitize_sample, HighPass16k,
    MicLevelTracker, StreamingHpfWindowCache,
};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use parking_lot::Mutex;
use shared_types::{AudioInputDeviceInfo, SttConfig, SttProviderKind};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};

const TARGET_SAMPLE_RATE: u32 = 16_000;
/// 5-minute circular RAM ring capacity at 16 kHz mono (`i16` = ~9.6 MB only when enabled).
pub const DEV_RING_CAPACITY_SAMPLES: usize = (TARGET_SAMPLE_RATE as usize) * 60 * 5;

/// Fixed-capacity circular 16 kHz mono `i16` audio ring for the opt-in Dev Flight Recorder.
/// Allocates zero bytes when disabled and overwrites oldest samples with zero heap allocations
/// once enabled.
struct DevAudioRing {
    buf: Vec<i16>,
    capacity: usize,
    write_pos: usize,
    len: usize,
}

impl DevAudioRing {
    fn new(capacity: usize) -> Self {
        Self {
            buf: Vec::new(),
            capacity: capacity.max(1),
            write_pos: 0,
            len: 0,
        }
    }

    fn set_enabled(&mut self, enabled: bool) {
        if enabled {
            if self.buf.len() != self.capacity {
                self.buf = vec![0i16; self.capacity];
                self.write_pos = 0;
                self.len = 0;
            }
        } else {
            self.buf = Vec::new();
            self.write_pos = 0;
            self.len = 0;
        }
    }

    fn is_enabled(&self) -> bool {
        !self.buf.is_empty()
    }

    fn len(&self) -> usize {
        self.len
    }

    fn clear(&mut self) {
        self.write_pos = 0;
        self.len = 0;
    }

    fn push_f32(&mut self, samples: &[f32]) {
        if self.buf.is_empty() || samples.is_empty() {
            return;
        }
        let cap = self.buf.len();
        // If a single push exceeds capacity, keep only the final `cap` samples.
        let slice = if samples.len() >= cap {
            self.write_pos = 0;
            self.len = 0;
            &samples[samples.len() - cap..]
        } else {
            samples
        };
        for &s in slice {
            let clamped = if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            self.buf[self.write_pos] = (clamped * 32767.0) as i16;
            self.write_pos += 1;
            if self.write_pos == cap {
                self.write_pos = 0;
            }
        }
        self.len = (self.len + slice.len()).min(cap);
    }

    fn snapshot_tail_f32(&self, max_samples: usize) -> Vec<f32> {
        if self.buf.is_empty() || self.len == 0 || max_samples == 0 {
            return Vec::new();
        }
        let take = self.len.min(max_samples);
        let cap = self.buf.len();
        let start = (self.write_pos + cap - take) % cap;
        let mut out = Vec::with_capacity(take);
        let first_len = take.min(cap - start);
        for &s in &self.buf[start..start + first_len] {
            out.push(s as f32 / 32768.0);
        }
        let rem = take - first_len;
        if rem > 0 {
            for &s in &self.buf[..rem] {
                out.push(s as f32 / 32768.0);
            }
        }
        out
    }
}

#[inline]
fn pack_speech_progress(epoch: u64, samples: usize) -> u64 {
    ((epoch & 0xFFFF_FFFF) << 32) | (samples.min(u32::MAX as usize) as u64)
}

#[inline]
fn unpack_speech_progress(packed: u64) -> (u64, usize) {
    (packed >> 32, (packed & 0xFFFF_FFFF) as usize)
}

#[inline]
fn next_epoch(epoch: u64) -> u64 {
    let next = (epoch.wrapping_add(1)) & 0xFFFF_FFFF;
    if next == 0 { 1 } else { next }
}

enum DeferredPcmDsp {
    /// Already processed inline (on 1 Hz `mic_level_tracker` update ticks).
    Ready,
    /// Full stateless DSP fallback (used for tiny `< 1s` watcher tail scans so they never evict
    /// the main live dictation window's incremental HPF cache).
    Full {
        tracker: MicLevelTracker,
        vad_threshold: f32,
    },
    /// Fast incremental path: HPF + per-20ms frame RMS/peak were already computed in O(delta) on
    /// the capture actor; the caller's `spawn_blocking` thread runs only the single fused
    /// noise-gate + speech-AGC pass off the capture thread.
    FromHpf {
        frame_rms: Vec<f32>,
        frame_peak: Vec<f32>,
        tracker: MicLevelTracker,
        vad_threshold: f32,
    },
}

struct DeferredPcmSnapshot {
    pcm: Vec<f32>,
    deferred_dsp: DeferredPcmDsp,
}

impl DeferredPcmSnapshot {
    fn finalize(mut self) -> Vec<f32> {
        match self.deferred_dsp {
            DeferredPcmDsp::Ready => {}
            DeferredPcmDsp::Full {
                mut tracker,
                vad_threshold,
            } => {
                process_mic_pcm_with_tracker(&mut self.pcm, vad_threshold, Some(&mut tracker));
            }
            DeferredPcmDsp::FromHpf {
                frame_rms,
                frame_peak,
                mut tracker,
                vad_threshold,
            } => {
                finish_process_mic_pcm_from_hpf(
                    &mut self.pcm,
                    &frame_rms,
                    &frame_peak,
                    vad_threshold,
                    Some(&mut tracker),
                );
            }
        }
        self.pcm
    }
}

fn slice_ptt_tail_with_total(
    ptt_pcm_16k: &[f32],
    ptt_pcm_base_sample: usize,
    max_samples: usize,
) -> (usize, Vec<f32>) {
    let buf_len = ptt_pcm_16k.len();
    let total_samples = ptt_pcm_base_sample.saturating_add(buf_len);
    if buf_len == 0 || max_samples == 0 {
        return (total_samples, Vec::new());
    }
    let start = buf_len.saturating_sub(max_samples);
    (total_samples, ptt_pcm_16k[start..].to_vec())
}

/// Pre-roll duration (ms) buffered by the standby microphone VAD chunker before `SpeechStart`.
/// 750 ms preserves soft/unvoiced opening syllables on low-gain mics without adding wake latency.
const MIC_STANDBY_PREROLL_MS: usize = 750;

/// Maximum trailing 16 kHz audio window (3.0 s) inspected by `SnapshotVadWake` so wake gate
/// RMS/Silero checks stay O(<=3 s) and aren't polluted by stale clicks/keypresses earlier in an
/// active standby epoch.
const VAD_WAKE_MAX_PROBE_SAMPLES: usize = 16_000 * 3;

#[allow(clippy::too_many_arguments)]
fn prepare_live_pcm_snapshot(
    ptt_pcm_16k: &[f32],
    ptt_pcm_base_sample: usize,
    window_start: usize,
    min_samples: usize,
    base_vad_threshold: f32,
    ptt_hpf_cache: &mut StreamingHpfWindowCache,
    mic_level_tracker: &mut MicLevelTracker,
    last_tracker_update_sample: &mut usize,
) -> DeferredPcmSnapshot {
    let total_len = ptt_pcm_base_sample.saturating_add(ptt_pcm_16k.len());
    let rel_start = window_start
        .saturating_sub(ptt_pcm_base_sample)
        .min(ptt_pcm_16k.len());
    let raw_slice = &ptt_pcm_16k[rel_start..];
    let effective_window_start = ptt_pcm_base_sample.saturating_add(rel_start);
    // Keep the incremental HPF + frame-stats cache bound to the main live dictation
    // window (`min_samples >= 4_000` or `>= 1s` slice) so short tail probes from the
    // 30ms pause-polish watcher never evict the main window's cached prefix.
    let use_hpf_cache = ptt_hpf_cache.window_start() == Some(effective_window_start)
        || ptt_hpf_cache.is_empty()
        || min_samples >= 4_000
        || raw_slice.len() >= TARGET_SAMPLE_RATE as usize;
    // Rate-limit live EMA updates to `mic_level_tracker` to at most once per 1s of
    // genuinely new audio (or first initialization) so 20-40ms overlapping snapshots
    // never bias the tracker with 25x repeated historical frames. On all other ticks,
    // defer gate+AGC DSP to the caller's `spawn_blocking` thread so the capture actor
    // stays immediately free to drain ring buffers and service control commands.
    let should_update_tracker = mic_level_tracker.noise_floor_rms().is_none()
        || total_len >= last_tracker_update_sample.saturating_add(TARGET_SAMPLE_RATE as usize);
    if use_hpf_cache {
        let mut cached = ptt_hpf_cache.prepare_snapshot(effective_window_start, raw_slice);
        if should_update_tracker {
            *last_tracker_update_sample = total_len;
            finish_process_mic_pcm_from_hpf(
                &mut cached.hpf_pcm,
                &cached.frame_rms,
                &cached.frame_peak,
                base_vad_threshold,
                Some(mic_level_tracker),
            );
            DeferredPcmSnapshot {
                pcm: cached.hpf_pcm,
                deferred_dsp: DeferredPcmDsp::Ready,
            }
        } else {
            DeferredPcmSnapshot {
                pcm: cached.hpf_pcm,
                deferred_dsp: DeferredPcmDsp::FromHpf {
                    frame_rms: cached.frame_rms,
                    frame_peak: cached.frame_peak,
                    tracker: mic_level_tracker.clone(),
                    vad_threshold: base_vad_threshold,
                },
            }
        }
    } else {
        let mut boosted = raw_slice.to_vec();
        if should_update_tracker {
            *last_tracker_update_sample = total_len;
            process_mic_pcm_with_tracker(&mut boosted, base_vad_threshold, Some(mic_level_tracker));
            DeferredPcmSnapshot {
                pcm: boosted,
                deferred_dsp: DeferredPcmDsp::Ready,
            }
        } else {
            DeferredPcmSnapshot {
                pcm: boosted,
                deferred_dsp: DeferredPcmDsp::Full {
                    tracker: mic_level_tracker.clone(),
                    vad_threshold: base_vad_threshold,
                },
            }
        }
    }
}

enum AudioCmd {
    Start(mpsc::Sender<Result<()>>),
    /// Promote an in-progress VAD speech capture (including its 0.5s pre-roll buffer) directly
    /// into active PTT streaming with zero clipped first syllables, resetting VAD so no duplicate
    /// batch segment is emitted.
    StartFromVad(mpsc::Sender<Result<usize>>),
    SnapshotPcmTail {
        max_samples: usize,
        reply_tx: mpsc::Sender<Result<(usize, Vec<f32>)>>,
    },
    SnapshotPcmIfReady {
        window_start: usize,
        min_samples: usize,
        prev_samples: usize,
        min_delta: usize,
        max_samples: usize,
        reply_tx: mpsc::Sender<Result<(usize, Option<DeferredPcmSnapshot>)>>,
    },
    SnapshotVadPcm(mpsc::Sender<Result<(u64, Vec<f32>)>>),
    SnapshotVadWake(mpsc::Sender<Result<VadWakeSnapshot>>),
    Stop(mpsc::Sender<Result<Vec<u8>>>),
    StopPcm(mpsc::Sender<Result<Vec<f32>>>),
    StopPcmWithOffset(mpsc::Sender<Result<(usize, Vec<f32>)>>),
    ConfigureVad {
        enabled: bool,
        threshold: f32,
        reply_tx: mpsc::Sender<Result<()>>,
    },
    ConfigureDevRing {
        enabled: bool,
        reply_tx: mpsc::Sender<Result<()>>,
    },
    SnapshotDevRingTail {
        max_samples: usize,
        reply_tx: mpsc::Sender<Result<Vec<f32>>>,
    },
    DrainVad(mpsc::Sender<bool>),
    SetInputDevice(Option<String>),
}

fn normalize_device_name(name: Option<String>) -> Option<String> {
    name.and_then(|s| {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

/// Enumerate available OS microphone input devices, with the system default sorted first.
pub fn list_input_devices() -> Vec<AudioInputDeviceInfo> {
    let host = cpal::default_host();
    let default_name = host
        .default_input_device()
        .and_then(|d| d.name().ok())
        .map(|n| n.trim().to_string());

    let mut seen = HashSet::new();
    let mut devices = Vec::new();
    if let Ok(iter) = host.input_devices() {
        for device in iter {
            if device.default_input_config().is_err() {
                continue;
            }
            if let Ok(name) = device.name() {
                let trimmed = name.trim().to_string();
                if trimmed.is_empty() || !seen.insert(trimmed.clone()) {
                    continue;
                }
                let is_default = default_name.as_deref() == Some(trimmed.as_str());
                devices.push(AudioInputDeviceInfo {
                    name: trimmed,
                    is_default,
                });
            }
        }
    }

    devices.sort_by(|a, b| {
        b.is_default
            .cmp(&a.is_default)
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    devices
}

#[derive(Clone)]
struct DevRingShared {
    enabled: Arc<AtomicBool>,
    privacy_paused: Arc<AtomicBool>,
    len_samples: Arc<AtomicU32>,
}

/// Thread-safe handle to a dedicated OS audio capture thread (`cpal::Stream` is !Send on macOS).
#[derive(Clone)]
pub struct AudioRecorderHandle {
    tx: mpsc::Sender<AudioCmd>,
    recording: Arc<AtomicBool>,
    rms_bits: Arc<AtomicU32>,
    external_sys_rms_bits: Arc<AtomicU32>,
    vad_progress_packed: Arc<AtomicU64>,
    dev_ring: DevRingShared,
    vad_pcm_tx: tokio::sync::broadcast::Sender<(u64, Vec<f32>)>,
}

impl AudioRecorderHandle {
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::channel::<AudioCmd>();
        let recording = Arc::new(AtomicBool::new(false));
        let rms_bits = Arc::new(AtomicU32::new(0.0f32.to_bits()));
        let external_sys_rms_bits = Arc::new(AtomicU32::new(0.0f32.to_bits()));
        let vad_progress_packed = Arc::new(AtomicU64::new(pack_speech_progress(1, 0)));
        let dev_ring = DevRingShared {
            enabled: Arc::new(AtomicBool::new(false)),
            privacy_paused: Arc::new(AtomicBool::new(false)),
            len_samples: Arc::new(AtomicU32::new(0)),
        };
        let (vad_pcm_tx, _) = tokio::sync::broadcast::channel::<(u64, Vec<f32>)>(16);

        let rec_flag = recording.clone();
        let rms_ref = rms_bits.clone();
        let ext_sys_rms_ref = external_sys_rms_bits.clone();
        let vad_progress_ref = vad_progress_packed.clone();
        let dev_ring_ref = dev_ring.clone();
        let vad_pcm_sender = vad_pcm_tx.clone();

        std::thread::Builder::new()
            .name("hud-audio-capture".to_string())
            .spawn(move || {
                crate::qos::promote_current_thread_interactive();
                audio_thread_loop(
                    rx,
                    rec_flag,
                    rms_ref,
                    ext_sys_rms_ref,
                    vad_progress_ref,
                    dev_ring_ref,
                    vad_pcm_sender,
                );
            })
            .expect("failed to spawn audio capture thread");

        Self {
            tx,
            recording,
            rms_bits,
            external_sys_rms_bits,
            vad_progress_packed,
            dev_ring,
            vad_pcm_tx,
        }
    }

    /// Tear-free lock-free read of `(vad_epoch, active_vad_16k_sample_count)` for zero-cost interim polling.
    pub fn vad_progress(&self) -> (u64, usize) {
        unpack_speech_progress(self.vad_progress_packed.load(Ordering::Relaxed))
    }

    /// Subscribe to finalized VAD speech segments as `(epoch, pcm_16k_mono)` (zero WAV overhead).
    pub fn subscribe_vad_pcm_segments(&self) -> tokio::sync::broadcast::Receiver<(u64, Vec<f32>)> {
        self.vad_pcm_tx.subscribe()
    }

    pub fn configure_vad(&self, enabled: bool, threshold: f32) -> Result<()> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(AudioCmd::ConfigureVad {
                enabled,
                threshold,
                reply_tx,
            })
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(|_| anyhow!("timed out configuring microphone VAD stream"))?
    }

    /// Flushes any in-progress mic VAD speech segment onto `vad_pcm_tx` (used when stopping
    /// Record Mode or toggling `You` mic off so the final spoken sentence is never dropped).
    pub fn drain_vad(&self) -> Result<bool> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(AudioCmd::DrainVad(reply_tx))
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .map_err(|_| anyhow!("timed out draining microphone VAD buffer"))
    }

    /// Lock-free hint of simultaneous system-audio RMS for Record Mode acoustic ducking.
    pub fn set_external_sys_rms(&self, sys_rms: f32) {
        let safe = if sys_rms.is_finite() && sys_rms > 0.0 {
            sys_rms
        } else {
            0.0
        };
        self.external_sys_rms_bits
            .store(safe.to_bits(), Ordering::Relaxed);
    }

    /// Enable or disable the 5-minute circular raw-audio RAM ring for the Dev Flight Recorder.
    pub fn configure_dev_ring(&self, enabled: bool) -> Result<()> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(AudioCmd::ConfigureDevRing { enabled, reply_tx })
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(|_| anyhow!("timed out configuring Dev Flight Recorder audio ring"))?
    }

    /// Lock-free privacy gate called when `PrivacyGuard` blocks/unblocks the focused window.
    pub fn set_dev_ring_privacy_paused(&self, paused: bool) {
        self.dev_ring.privacy_paused.store(paused, Ordering::Relaxed);
    }

    pub fn is_dev_ring_enabled(&self) -> bool {
        self.dev_ring.enabled.load(Ordering::Relaxed)
    }

    pub fn is_dev_ring_privacy_paused(&self) -> bool {
        self.dev_ring.privacy_paused.load(Ordering::Relaxed)
    }

    pub fn dev_ring_seconds(&self) -> f32 {
        self.dev_ring.len_samples.load(Ordering::Relaxed) as f32 / TARGET_SAMPLE_RATE as f32
    }

    /// Snapshot up to `max_samples` of raw pre-DSP 16 kHz mono PCM from the rolling RAM ring
    /// (falling back to the active raw PTT buffer if the dev ring is off).
    pub fn snapshot_dev_ring_tail(&self, max_samples: usize) -> Result<Vec<f32>> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(AudioCmd::SnapshotDevRingTail {
                max_samples,
                reply_tx,
            })
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .map_err(|_| anyhow!("timed out snapshotting Dev Flight Recorder audio ring"))?
    }

    pub fn set_input_device(&self, device_name: Option<String>) -> Result<()> {
        self.tx
            .send(AudioCmd::SetInputDevice(normalize_device_name(device_name)))
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        Ok(())
    }

    pub fn is_recording(&self) -> bool {
        self.recording.load(Ordering::Relaxed)
    }

    pub fn current_level(&self) -> f32 {
        f32::from_bits(self.rms_bits.load(Ordering::Relaxed))
    }

    pub fn start(&self) -> Result<()> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(AudioCmd::Start(reply_tx))
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(|_| anyhow!("timed out opening microphone input stream"))?
    }

    /// Seamlessly promotes an active VAD standby speech capture (pre-roll + onset syllables)
    /// into live streaming dictation (`manual_ptt_active = true`) without reopening CoreAudio
    /// or clipping the first word. Returns the number of 16 kHz seed samples carried over.
    pub fn start_from_vad(&self) -> Result<usize> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(AudioCmd::StartFromVad(reply_tx))
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(|_| anyhow!("timed out promoting VAD stream into live dictation"))?
    }

    /// Non-destructive live snapshot of only the most recent `max_samples` of 16kHz mono f32 PCM
    /// along with the monotonic total sample count recorded in the active session so callers can
    /// detect fresh audio arrival even after the tail window saturates at `max_samples`.
    pub fn snapshot_pcm_16khz_tail_with_total(
        &self,
        max_samples: usize,
    ) -> Result<(usize, Vec<f32>)> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(AudioCmd::SnapshotPcmTail {
                max_samples,
                reply_tx,
            })
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .map_err(|_| anyhow!("timed out snapshotting live PCM tail"))?
    }

    /// Non-destructive live snapshot of only the most recent `max_samples` of 16kHz mono f32 PCM
    /// so repro captures stay O(15s) even during hours-long always-on dictation sessions.
    pub fn snapshot_pcm_16khz_tail(&self, max_samples: usize) -> Result<Vec<f32>> {
        self.snapshot_pcm_16khz_tail_with_total(max_samples)
            .map(|(_, pcm)| pcm)
    }

    /// Windowed live PTT PCM snapshot: clones and gain-boosts only `&ptt_pcm_16k[window_start..]`
    /// when enough new audio arrived within `[min_samples, max_samples]`, while reporting the full
    /// recording length so long live dictations stay O(window) instead of O(N²).
    pub fn snapshot_pcm_16khz_window_if_ready(
        &self,
        window_start: usize,
        min_samples: usize,
        prev_samples: usize,
        min_delta: usize,
        max_samples: usize,
    ) -> Result<(usize, Option<Vec<f32>>)> {
        let _qos = crate::qos::InteractiveQosGuard::enter();
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(AudioCmd::SnapshotPcmIfReady {
                window_start,
                min_samples,
                prev_samples,
                min_delta,
                max_samples,
                reply_tx,
            })
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        let (total_len, snap_opt) = reply_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .map_err(|_| anyhow!("timed out snapshotting live PCM"))??;
        let pcm_opt = snap_opt.map(DeferredPcmSnapshot::finalize);
        Ok((total_len, pcm_opt))
    }

    /// Non-destructive live snapshot of in-progress VAD mic speech as `(epoch, pcm_16k_mono)`.
    pub fn snapshot_vad_pcm_16khz(&self) -> Result<(u64, Vec<f32>)> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(AudioCmd::SnapshotVadPcm(reply_tx))
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .map_err(|_| anyhow!("timed out snapshotting live VAD PCM"))?
    }

    pub fn snapshot_vad_wake_16khz(&self) -> Result<VadWakeSnapshot> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(AudioCmd::SnapshotVadWake(reply_tx))
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .map_err(|_| anyhow!("timed out snapshotting live VAD wake PCM"))?
    }

    pub fn stop_and_encode_wav(&self) -> Result<Vec<u8>> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(AudioCmd::Stop(reply_tx))
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(|_| anyhow!("timed out stopping audio capture"))?
    }

    /// Stops PTT recording and returns 16kHz mono f32 PCM directly (zero WAV encode/decode overhead).
    pub fn stop_and_take_pcm_16khz(&self) -> Result<Vec<f32>> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(AudioCmd::StopPcm(reply_tx))
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(|_| anyhow!("timed out stopping audio capture"))?
    }

    /// Stops PTT recording and returns `(base_sample, pcm_16k)` where `base_sample` is the
    /// monotonic sample offset compacted away during long always-on dictation sessions.
    pub fn stop_and_take_pcm_16khz_with_offset(&self) -> Result<(usize, Vec<f32>)> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(AudioCmd::StopPcmWithOffset(reply_tx))
            .map_err(|_| anyhow!("audio capture thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(|_| anyhow!("timed out stopping audio capture"))?
    }

    /// Time-bounded shutdown for app exit (safe on the UI/AppKit main thread): signals PTT stop,
    /// VAD off, and dev-ring off within a single shared `max_wait` budget instead of stacking
    /// multiple 5-second waits if CoreAudio/cpal teardown is slow.
    pub fn shutdown_fast(&self, max_wait: std::time::Duration) {
        let deadline = std::time::Instant::now() + max_wait;
        if self.is_recording() {
            let (reply_tx, _reply_rx) = mpsc::channel();
            let _ = self.tx.send(AudioCmd::StopPcm(reply_tx));
        }
        let (vad_tx, vad_rx) = mpsc::channel();
        let vad_sent = self
            .tx
            .send(AudioCmd::ConfigureVad {
                enabled: false,
                threshold: 0.025,
                reply_tx: vad_tx,
            })
            .is_ok();
        let (ring_tx, ring_rx) = mpsc::channel();
        let ring_sent = self
            .tx
            .send(AudioCmd::ConfigureDevRing {
                enabled: false,
                reply_tx: ring_tx,
            })
            .is_ok();
        if vad_sent {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            if !rem.is_zero() {
                let _ = vad_rx.recv_timeout(rem);
            }
        }
        if ring_sent {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            if !rem.is_zero() {
                let _ = ring_rx.recv_timeout(rem);
            }
        }
    }
}

/// Snapshot of standby VAD audio plus pre-AGC acoustic statistics so the Always-On wake gate
/// can reject distant across-the-room voices or speaker bleed before AGC normalizes loudness.
#[derive(Debug, Clone)]
pub struct VadWakeSnapshot {
    pub epoch: u64,
    pub pcm_16k: Vec<f32>,
    /// Peak 32 ms frame RMS measured on the raw (post-HPF, pre-AGC) standby speech buffer.
    pub raw_peak_rms: f32,
    /// Tracked ambient room noise floor for the current microphone, if observed.
    pub noise_floor_rms: Option<f32>,
    /// Tracked close-mic speech RMS for the current microphone, if observed.
    pub learned_speech_rms: Option<f32>,
}

struct ActiveInputStream {
    _stream: cpal::Stream,
    alive: Arc<AtomicBool>,
    device_name: Option<String>,
}

impl ActiveInputStream {
    fn effective_sample_rate(&self, fallback: u32) -> u32 {
        fallback
    }

    fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }
}

pub(crate) fn should_hot_swap_default_input(
    selected_device: Option<&str>,
    current_device: Option<&str>,
    os_default_device: Option<&str>,
    busy: bool,
) -> bool {
    if selected_device.is_some() || busy {
        return false;
    }
    match (current_device, os_default_device) {
        (Some(cur), Some(def)) => !def.is_empty() && cur != def,
        _ => false,
    }
}

fn peak_32ms_frame_rms(pcm_16k: &[f32]) -> f32 {
    const FRAME: usize = crate::silero_vad::SILERO_VAD_FRAME_SAMPLES;
    if pcm_16k.is_empty() {
        return 0.0;
    }
    if pcm_16k.len() < FRAME {
        return compute_rms(pcm_16k);
    }
    let mut peak = 0.0f32;
    for chunk in pcm_16k.chunks(FRAME) {
        let r = compute_rms(chunk);
        if r > peak {
            peak = r;
        }
    }
    peak
}

/// Structured reason returned when [`evaluate_always_on_wake_gate_with_stats`] rejects a
/// standby wake snapshot before promoting it into Live Dictation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlwaysOnWakeGateRejection {
    RawNearField,
    WakeRms,
    SileroContinuity,
}

impl AlwaysOnWakeGateRejection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RawNearField => "raw_near_field",
            Self::WakeRms => "wake_rms",
            Self::SileroContinuity => "silero_continuity",
        }
    }
}

/// Pre-AGC near-field SNR & distance check for Focus-Armed Always-On wake.
///
/// Because wake snapshots apply up to +20 dB AGC for downstream Silero VAD and neural voiceprint
/// checks, a distant voice or loud laptop speaker can look full-scale post-AGC. Comparing raw
/// pre-AGC peak RMS against the active mic's observed room floor and learned close-mic speech
/// level preserves full sensitivity for quiet USB/XLR mics while rejecting far-field voices and
/// speaker bleed.
pub fn check_always_on_raw_near_field(
    raw_peak_rms: f32,
    noise_floor_rms: Option<f32>,
    learned_speech_rms: Option<f32>,
    system_audio_active: bool,
) -> bool {
    if !raw_peak_rms.is_finite() || raw_peak_rms <= 0.0 {
        return false;
    }
    if let Some(floor) = noise_floor_rms.filter(|f| f.is_finite() && *f > 0.0) {
        let min_raw = if system_audio_active {
            (floor * 3.5).max(0.0025)
        } else {
            (floor * 2.4).max(0.0008)
        };
        if raw_peak_rms < min_raw {
            return false;
        }
    }
    if let Some(speech) = learned_speech_rms.filter(|s| s.is_finite()) {
        if system_audio_active && speech >= 0.005 {
            if raw_peak_rms < speech * 0.28 {
                return false;
            }
        } else if !system_audio_active && speech >= 0.025 && raw_peak_rms < speech * 0.10 {
            return false;
        }
    }
    true
}

/// Fast on-device Silero VAD speech gate (~1 ms CPU, 0% Metal GPU).
/// Returns `true` when Silero confirms human speech (or if the Silero ONNX model isn't loaded yet).
pub fn passes_silero_speech_gate(pcm_16k: &[f32]) -> bool {
    passes_silero_record_gate(pcm_16k)
}

/// Pure near-field RMS & continuity check for Focus-Armed Always-On standby wake.
///
/// Rejects brief clicks/coughs/grunts (`< 4` active 32 ms frames = 128 ms normal; `< 6` during
/// active system audio) and quiet across-the-room or laptop-speaker bleed so only sustained
/// close-mic speech wakes Always-On Live Dictation.
/// When `system_audio_active` is `true` (e.g. YouTube/video playing without Owner Voice Lock),
/// raises the near-field floor so speaker bleed does not trigger accidental wakes.
pub fn check_always_on_wake_rms(
    pcm_16k: &[f32],
    vad_threshold: f32,
    system_audio_active: bool,
) -> bool {
    const FRAME: usize = crate::silero_vad::SILERO_VAD_FRAME_SAMPLES; // 512 samples = 32 ms
    let min_active_frames = if system_audio_active { 6usize } else { 4usize };
    if pcm_16k.len() < FRAME * min_active_frames {
        return false;
    }
    let base_floor = (vad_threshold * 0.35).clamp(0.003, 0.025);
    let peak_floor = if system_audio_active {
        (base_floor * 2.0).clamp(0.015, 0.035)
    } else {
        base_floor
    };
    let sustained_floor = peak_floor * 0.7;

    let mut peak_rms = 0.0f32;
    let mut active_frames = 0usize;
    for chunk in pcm_16k.as_chunks::<FRAME>().0 {
        let rms = compute_rms(chunk);
        if rms > peak_rms {
            peak_rms = rms;
        }
        if rms >= sustained_floor {
            active_frames += 1;
        }
    }
    peak_rms >= peak_floor && active_frames >= min_active_frames
}

/// Evaluates the post-AGC Always-On wake gate combining:
/// 1. Near-field sliding-frame RMS & duration floor (`check_always_on_wake_rms`)
/// 2. Higher-continuity Silero VAD check (`3` consecutive 32 ms frames @ 0.40 normal;
///    `6` frames @ 0.55 when system audio is actively speaking without Owner Voice Lock).
pub fn evaluate_always_on_wake_gate(
    pcm_16k: &[f32],
    vad_threshold: f32,
    system_audio_active: bool,
) -> std::result::Result<(), AlwaysOnWakeGateRejection> {
    if !check_always_on_wake_rms(pcm_16k, vad_threshold, system_audio_active) {
        tracing::debug!(
            samples = pcm_16k.len(),
            vad_threshold,
            system_audio_active,
            "Always-On wake rejected by near-field RMS/duration gate"
        );
        return Err(AlwaysOnWakeGateRejection::WakeRms);
    }
    if !crate::silero_vad::is_silero_vad_available() {
        return Ok(());
    }
    let (prob_threshold, min_frames) = if system_audio_active {
        (0.55_f32, 6usize)
    } else {
        (0.45_f32, 4usize)
    };
    match crate::silero_vad::has_human_speech(pcm_16k, prob_threshold, min_frames) {
        Some(false) => {
            tracing::debug!(
                samples = pcm_16k.len(),
                prob_threshold,
                min_frames,
                system_audio_active,
                "Always-On wake rejected by Silero continuity gate"
            );
            Err(AlwaysOnWakeGateRejection::SileroContinuity)
        }
        _ => Ok(()),
    }
}

/// Full Always-On wake gate returning a structured rejection reason when pre-AGC near-field
/// SNR/distance filtering, post-AGC continuity check, or Silero VAD confirmation fails.
pub fn evaluate_always_on_wake_gate_with_stats(
    snapshot: &VadWakeSnapshot,
    vad_threshold: f32,
    system_audio_active: bool,
) -> std::result::Result<(), AlwaysOnWakeGateRejection> {
    if !check_always_on_raw_near_field(
        snapshot.raw_peak_rms,
        snapshot.noise_floor_rms,
        snapshot.learned_speech_rms,
        system_audio_active,
    ) {
        tracing::debug!(
            raw_peak_rms = snapshot.raw_peak_rms,
            noise_floor_rms = ?snapshot.noise_floor_rms,
            learned_speech_rms = ?snapshot.learned_speech_rms,
            system_audio_active,
            "Always-On wake rejected by pre-AGC near-field SNR/distance gate"
        );
        return Err(AlwaysOnWakeGateRejection::RawNearField);
    }
    evaluate_always_on_wake_gate(&snapshot.pcm_16k, vad_threshold, system_audio_active)
}

/// Returns `true` when `vad_epoch` must advance after a `vad_chunker.push` tick.
///
/// Advancing both when a full chunk is emitted AND when `vad_chunker` drops a short `SpeechEnd`
/// burst below `min_speech_ms` (`was_capturing && !now_capturing`) guarantees a blacklisted epoch
/// can never leak into the next spoken sentence.
pub(crate) fn should_advance_vad_epoch_after_push(
    emitted_chunk: bool,
    was_capturing: bool,
    now_capturing: bool,
) -> bool {
    emitted_chunk || (was_capturing && !now_capturing)
}

fn passes_silero_record_gate(pcm_16k: &[f32]) -> bool {
    if !crate::silero_vad::is_silero_vad_available() {
        return true;
    }
    match crate::silero_vad::has_human_speech(
        pcm_16k,
        crate::silero_vad::DEFAULT_SILERO_SPEECH_THRESHOLD,
        2,
    ) {
        Some(false) => {
            tracing::debug!(
                samples = pcm_16k.len(),
                "Silero VAD rejected non-speech Record audio segment"
            );
            false
        }
        _ => true,
    }
}

fn audio_thread_loop(
    rx: mpsc::Receiver<AudioCmd>,
    recording: Arc<AtomicBool>,
    rms_bits: Arc<AtomicU32>,
    external_sys_rms_bits: Arc<AtomicU32>,
    vad_progress_packed: Arc<AtomicU64>,
    dev_ring_shared: DevRingShared,
    vad_pcm_tx: tokio::sync::broadcast::Sender<(u64, Vec<f32>)>,
) {
    let dev_ring_enabled_flag = dev_ring_shared.enabled;
    let dev_ring_privacy_paused = dev_ring_shared.privacy_paused;
    let dev_ring_len_samples = dev_ring_shared.len_samples;
    let mut active_stream: Option<ActiveInputStream> = None;
    let mut selected_device: Option<String> = None;
    let mut sample_rate: u32 = TARGET_SAMPLE_RATE;
    let mut channels: u16 = 1;
    let mut manual_ptt_active = false;
    let mut vad_enabled = false;
    let mut dev_ring_active = false;
    let mut dev_ring = DevAudioRing::new(DEV_RING_CAPACITY_SAMPLES);
    let mut base_vad_threshold: f32 = 0.025;
    let mut vad_chunker = RecordAudioChunker::with_timing(
        0.025,
        10,
        2,
        11,
        MIC_STANDBY_PREROLL_MS,
        750,
        300,
        1500,
    );
    let mut vad_hpf = HighPass16k::default();
    let mut mic_level_tracker = MicLevelTracker::new();
    let mut last_tracker_update_sample: usize = 0;
    let mut vad_epoch: u64 = 1;
    let mut ptt_pcm_16k: Vec<f32> = Vec::new();
    let mut ptt_pcm_base_sample: usize = 0;
    let mut ptt_hpf_cache = StreamingHpfWindowCache::new();
    let mut vad_chunk_16k: Vec<f32> = Vec::with_capacity(2048);
    let mut vad_hpf_scratch: Vec<f32> = Vec::with_capacity(2048);
    let mut mic_recovery = StreamRecoveryPolicy::default();
    let mut mic_recovery_exhausted = false;
    let mut mic_retry_at: Option<std::time::Instant> = None;
    let mut last_default_device_probe = std::time::Instant::now();
    let boot_instant = std::time::Instant::now();

    // Pre-allocate producer buffer + consumer swap scratch so the real-time CoreAudio/cpal
    // callback never allocates on steady-state drains.
    let buffer: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::with_capacity(16_384)));
    let mut drain_scratch: Vec<f32> = Vec::with_capacity(16_384);
    let vad_tick = std::time::Duration::from_millis(40);
    let mut next_vad_tick = std::time::Instant::now() + vad_tick;

    let flush_ptt_tail = |buffer: &Arc<Mutex<Vec<f32>>>,
                          scratch: &mut Vec<f32>,
                          pcm_16k: &mut Vec<f32>,
                          dev_ring: &mut DevAudioRing,
                          privacy_paused: bool,
                          dev_ring_len_samples: &Arc<AtomicU32>,
                          sample_rate: u32,
                          channels: u16,
                          take_all: bool| {
        let ch = channels.max(1) as usize;
        // Align 48kHz streaming drains to 3 frames (ch * 3) so partial box-filter
        // windows never introduce clicks across chunk boundaries.
        let align = if sample_rate == 48_000 { ch * 3 } else { ch };
        scratch.clear();
        {
            let mut guard = buffer.lock();
            if take_all {
                std::mem::swap(&mut *guard, scratch);
            } else {
                let aligned = (guard.len() / align) * align;
                if aligned > 0 {
                    if aligned == guard.len() {
                        std::mem::swap(&mut *guard, scratch);
                    } else {
                        scratch.extend_from_slice(&guard[..aligned]);
                        guard.drain(0..aligned);
                    }
                }
            }
        }
        if !scratch.is_empty() {
            let prev_len = pcm_16k.len();
            resample_chunk_into_mono_16khz(scratch, sample_rate, channels, pcm_16k);
            if dev_ring.is_enabled() && !privacy_paused && pcm_16k.len() > prev_len {
                dev_ring.push_f32(&pcm_16k[prev_len..]);
                dev_ring_len_samples.store(dev_ring.len() as u32, Ordering::Relaxed);
            }
        }
        // Prevent a long non-streaming recording from permanently pinning tens of MB in
        // `drain_scratch` after `std::mem::swap`.
        if scratch.capacity() > 262_144 {
            scratch.clear();
            scratch.shrink_to(16_384);
        }
    };

    loop {
        let active_samples = if vad_enabled && !manual_ptt_active {
            vad_chunker.active_samples()
        } else {
            0
        };
        vad_progress_packed.store(
            pack_speech_progress(vad_epoch, active_samples),
            Ordering::Relaxed,
        );

        let cmd_res = if vad_enabled
            || dev_ring_active
            || (manual_ptt_active && !mic_recovery_exhausted)
        {
            let wait = next_vad_tick.saturating_duration_since(std::time::Instant::now());
            rx.recv_timeout(wait)
        } else {
            rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
        };

        match cmd_res {
            Ok(AudioCmd::Start(reply_tx)) => {
                if dev_ring_active && active_stream.is_some() {
                    let effective_sr = active_stream
                        .as_ref()
                        .map(|s| s.effective_sample_rate(sample_rate))
                        .unwrap_or(sample_rate);
                    vad_chunk_16k.clear();
                    flush_ptt_tail(
                        &buffer,
                        &mut drain_scratch,
                        &mut vad_chunk_16k,
                        &mut dev_ring,
                        dev_ring_privacy_paused.load(Ordering::Relaxed),
                        &dev_ring_len_samples,
                        effective_sr,
                        channels,
                        true,
                    );
                }
                manual_ptt_active = true;
                vad_chunker.reset();
                vad_hpf.reset();
                vad_epoch = next_epoch(vad_epoch);
                ptt_pcm_16k.clear();
                ptt_pcm_base_sample = 0;
                ptt_hpf_cache.reset();
                last_tracker_update_sample = 0;
                buffer.lock().clear();
                mic_recovery.reset();
                mic_recovery_exhausted = false;
                mic_retry_at = None;
                if active_stream.as_ref().is_some_and(|s| !s.is_alive()) {
                    active_stream = None;
                }
                if active_stream.is_none() {
                    mic_level_tracker.reset();
                    match start_input_stream(
                        selected_device.as_deref(),
                        buffer.clone(),
                        rms_bits.clone(),
                    ) {
                        Ok((stream, sr, ch)) => {
                            sample_rate = sr;
                            channels = ch;
                            active_stream = Some(stream);
                            recording.store(true, Ordering::Relaxed);
                            let _ = reply_tx.send(Ok(()));
                        }
                        Err(err) => {
                            tracing::error!(%err, "failed to start microphone stream");
                            manual_ptt_active = false;
                            recording.store(false, Ordering::Relaxed);
                            let _ = reply_tx.send(Err(err));
                        }
                    }
                } else {
                    recording.store(true, Ordering::Relaxed);
                    let _ = reply_tx.send(Ok(()));
                }
            }
            Ok(AudioCmd::StartFromVad(reply_tx)) => {
                // Capture the active VAD speech buffer (including its 0.5s pre-roll) BEFORE
                // resetting `vad_chunker`, then append any freshly queued CoreAudio samples so
                // focus-armed always-on wake never clips the opening syllable.
                let mut seed = vad_chunker.snapshot_speech();
                if active_stream.is_some() {
                    let effective_sr = active_stream
                        .as_ref()
                        .map(|s| s.effective_sample_rate(sample_rate))
                        .unwrap_or(sample_rate);
                    flush_ptt_tail(
                        &buffer,
                        &mut drain_scratch,
                        &mut seed,
                        &mut dev_ring,
                        dev_ring_privacy_paused.load(Ordering::Relaxed),
                        &dev_ring_len_samples,
                        effective_sr,
                        channels,
                        true,
                    );
                } else {
                    buffer.lock().clear();
                }
                let seed_len = seed.len();
                manual_ptt_active = true;
                vad_chunker.reset();
                vad_hpf.reset();
                vad_epoch = next_epoch(vad_epoch);
                ptt_pcm_16k = seed;
                ptt_pcm_base_sample = 0;
                ptt_hpf_cache.reset();
                last_tracker_update_sample = 0;
                mic_recovery.reset();
                mic_recovery_exhausted = false;
                mic_retry_at = None;
                if active_stream.as_ref().is_some_and(|s| !s.is_alive()) {
                    active_stream = None;
                }
                if active_stream.is_none() {
                    mic_level_tracker.reset();
                    match start_input_stream(
                        selected_device.as_deref(),
                        buffer.clone(),
                        rms_bits.clone(),
                    ) {
                        Ok((stream, sr, ch)) => {
                            sample_rate = sr;
                            channels = ch;
                            active_stream = Some(stream);
                            recording.store(true, Ordering::Relaxed);
                            let _ = reply_tx.send(Ok(seed_len));
                        }
                        Err(err) => {
                            tracing::error!(%err, "failed to open microphone stream during VAD handoff");
                            manual_ptt_active = false;
                            ptt_pcm_16k.clear();
                            ptt_hpf_cache.reset();
                            recording.store(false, Ordering::Relaxed);
                            let _ = reply_tx.send(Err(err));
                        }
                    }
                } else {
                    recording.store(true, Ordering::Relaxed);
                    let _ = reply_tx.send(Ok(seed_len));
                }
            }
            Ok(AudioCmd::SnapshotPcmTail {
                max_samples,
                reply_tx,
            }) => {
                if !manual_ptt_active {
                    let _ = reply_tx.send(Ok((0, Vec::new())));
                    continue;
                }
                let effective_sr = active_stream
                    .as_ref()
                    .map(|s| s.effective_sample_rate(sample_rate))
                    .unwrap_or(sample_rate);
                flush_ptt_tail(
                    &buffer,
                    &mut drain_scratch,
                    &mut ptt_pcm_16k,
                    &mut dev_ring,
                    dev_ring_privacy_paused.load(Ordering::Relaxed),
                    &dev_ring_len_samples,
                    effective_sr,
                    channels,
                    false,
                );
                let (total_samples, mut boosted) =
                    slice_ptt_tail_with_total(&ptt_pcm_16k, ptt_pcm_base_sample, max_samples);
                if boosted.is_empty() {
                    let _ = reply_tx.send(Ok((total_samples, Vec::new())));
                    continue;
                }
                process_mic_pcm_with_tracker(
                    &mut boosted,
                    base_vad_threshold,
                    Some(&mut mic_level_tracker),
                );
                let _ = reply_tx.send(Ok((total_samples, boosted)));
            }
            Ok(AudioCmd::SnapshotPcmIfReady {
                window_start,
                min_samples,
                prev_samples,
                min_delta,
                max_samples,
                reply_tx,
            }) => {
                if !manual_ptt_active {
                    let _ = reply_tx.send(Ok((0, None)));
                    continue;
                }
                let effective_sr = active_stream
                    .as_ref()
                    .map(|s| s.effective_sample_rate(sample_rate))
                    .unwrap_or(sample_rate);
                flush_ptt_tail(
                    &buffer,
                    &mut drain_scratch,
                    &mut ptt_pcm_16k,
                    &mut dev_ring,
                    dev_ring_privacy_paused.load(Ordering::Relaxed),
                    &dev_ring_len_samples,
                    effective_sr,
                    channels,
                    false,
                );
                // Rolling buffer compaction: keep 30s before `window_start` for repros & safe
                // rollovers, and trim older audio once >=60s of excess accumulates so always-on
                // dictation runs indefinitely with bounded RAM (~3 MB) and monotonic sample indices.
                // Clamp `window_start` to the current total sample count so a sentinel value (e.g.
                // `usize::MAX`) can never accidentally drain active unconsumed audio.
                let total_before_trim = ptt_pcm_base_sample.saturating_add(ptt_pcm_16k.len());
                let clamped_window_start = window_start.min(total_before_trim);
                let keep_from =
                    clamped_window_start.saturating_sub(TARGET_SAMPLE_RATE as usize * 30);
                if keep_from > ptt_pcm_base_sample + TARGET_SAMPLE_RATE as usize * 60 {
                    let drop_count = (keep_from - ptt_pcm_base_sample).min(ptt_pcm_16k.len());
                    if drop_count > 0 {
                        ptt_pcm_16k.drain(0..drop_count);
                        ptt_pcm_base_sample = ptt_pcm_base_sample.saturating_add(drop_count);
                    }
                }
                let total_len = ptt_pcm_base_sample.saturating_add(ptt_pcm_16k.len());
                let active_window_len = total_len.saturating_sub(window_start);
                if total_len < min_samples
                    || active_window_len > max_samples
                    || total_len.saturating_sub(prev_samples) < min_delta
                {
                    let _ = reply_tx.send(Ok((total_len, None)));
                    continue;
                }
                let snapshot = prepare_live_pcm_snapshot(
                    &ptt_pcm_16k,
                    ptt_pcm_base_sample,
                    window_start,
                    min_samples,
                    base_vad_threshold,
                    &mut ptt_hpf_cache,
                    &mut mic_level_tracker,
                    &mut last_tracker_update_sample,
                );
                let _ = reply_tx.send(Ok((total_len, Some(snapshot))));
            }
            Ok(AudioCmd::SnapshotVadPcm(reply_tx)) => {
                if !vad_enabled || manual_ptt_active || !vad_chunker.is_capturing() {
                    let _ = reply_tx.send(Ok((vad_epoch, Vec::new())));
                    continue;
                }
                let mut boosted = vad_chunker.snapshot_speech();
                if boosted.is_empty() {
                    let _ = reply_tx.send(Ok((vad_epoch, Vec::new())));
                    continue;
                }
                let mut tracker_probe = mic_level_tracker.clone();
                process_mic_pcm_with_tracker(
                    &mut boosted,
                    base_vad_threshold,
                    Some(&mut tracker_probe),
                );
                let _ = reply_tx.send(Ok((vad_epoch, boosted)));
            }
            Ok(AudioCmd::SnapshotVadWake(reply_tx)) => {
                if !vad_enabled || manual_ptt_active || !vad_chunker.is_capturing() {
                    let _ = reply_tx.send(Ok(VadWakeSnapshot {
                        epoch: vad_epoch,
                        pcm_16k: Vec::new(),
                        raw_peak_rms: 0.0,
                        noise_floor_rms: mic_level_tracker.noise_floor_rms(),
                        learned_speech_rms: mic_level_tracker.speech_rms(),
                    }));
                    continue;
                }
                let mut boosted = vad_chunker.snapshot_speech();
                if boosted.len() > VAD_WAKE_MAX_PROBE_SAMPLES {
                    let drop_n = boosted.len() - VAD_WAKE_MAX_PROBE_SAMPLES;
                    boosted.drain(..drop_n);
                }
                let noise_floor_rms = mic_level_tracker.noise_floor_rms();
                let learned_speech_rms = mic_level_tracker.speech_rms();
                if boosted.is_empty() {
                    let _ = reply_tx.send(Ok(VadWakeSnapshot {
                        epoch: vad_epoch,
                        pcm_16k: Vec::new(),
                        raw_peak_rms: 0.0,
                        noise_floor_rms,
                        learned_speech_rms,
                    }));
                    continue;
                }
                // Measure raw near-field peak after sub-100 Hz HPF so fan/DC hum doesn't inflate
                // `raw_peak_rms`, while keeping `vad_chunker` raw so `process_mic_pcm_with_tracker`
                // and `StartFromVad` never double-apply the high-pass filter.
                let raw_peak_rms = {
                    let mut hpf = HighPass16k::default();
                    let mut hpf_probe = boosted.clone();
                    hpf.process_in_place(&mut hpf_probe);
                    peak_32ms_frame_rms(&hpf_probe)
                };
                // Clone tracker so rejected far-field/speaker-bleed probes never corrupt the
                // microphone's learned close-mic speech RMS.
                let mut tracker_probe = mic_level_tracker.clone();
                process_mic_pcm_with_tracker(
                    &mut boosted,
                    base_vad_threshold,
                    Some(&mut tracker_probe),
                );
                let _ = reply_tx.send(Ok(VadWakeSnapshot {
                    epoch: vad_epoch,
                    pcm_16k: boosted,
                    raw_peak_rms,
                    noise_floor_rms,
                    learned_speech_rms,
                }));
            }
            Ok(AudioCmd::Stop(reply_tx)) => {
                manual_ptt_active = false;
                let effective_sr = active_stream
                    .as_ref()
                    .map(|s| s.effective_sample_rate(sample_rate))
                    .unwrap_or(sample_rate);
                flush_ptt_tail(
                    &buffer,
                    &mut drain_scratch,
                    &mut ptt_pcm_16k,
                    &mut dev_ring,
                    dev_ring_privacy_paused.load(Ordering::Relaxed),
                    &dev_ring_len_samples,
                    effective_sr,
                    channels,
                    true,
                );
                let mut pcm = std::mem::take(&mut ptt_pcm_16k);
                ptt_pcm_base_sample = 0;
                ptt_hpf_cache.reset();
                if !vad_enabled && !dev_ring_active {
                    active_stream = None;
                    mic_recovery.reset();
                    mic_recovery_exhausted = false;
                    mic_retry_at = None;
                    rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                } else {
                    next_vad_tick = std::time::Instant::now() + vad_tick;
                }
                recording.store(false, Ordering::Relaxed);

                if pcm.is_empty() {
                    let _ = reply_tx.send(Err(anyhow!("no audio captured")));
                } else {
                    process_mic_pcm_with_tracker(
                        &mut pcm,
                        base_vad_threshold,
                        Some(&mut mic_level_tracker),
                    );
                    let _ = reply_tx.send(encode_pcm_16khz_to_wav(&pcm));
                }
            }
            Ok(AudioCmd::StopPcm(reply_tx)) => {
                manual_ptt_active = false;
                let effective_sr = active_stream
                    .as_ref()
                    .map(|s| s.effective_sample_rate(sample_rate))
                    .unwrap_or(sample_rate);
                flush_ptt_tail(
                    &buffer,
                    &mut drain_scratch,
                    &mut ptt_pcm_16k,
                    &mut dev_ring,
                    dev_ring_privacy_paused.load(Ordering::Relaxed),
                    &dev_ring_len_samples,
                    effective_sr,
                    channels,
                    true,
                );
                let mut pcm = std::mem::take(&mut ptt_pcm_16k);
                ptt_pcm_base_sample = 0;
                ptt_hpf_cache.reset();
                if !vad_enabled && !dev_ring_active {
                    active_stream = None;
                    mic_recovery.reset();
                    mic_recovery_exhausted = false;
                    mic_retry_at = None;
                    rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                } else {
                    next_vad_tick = std::time::Instant::now() + vad_tick;
                }
                recording.store(false, Ordering::Relaxed);

                if pcm.is_empty() {
                    let _ = reply_tx.send(Err(anyhow!("no audio captured")));
                } else {
                    process_mic_pcm_with_tracker(
                        &mut pcm,
                        base_vad_threshold,
                        Some(&mut mic_level_tracker),
                    );
                    let _ = reply_tx.send(Ok(pcm));
                }
            }
            Ok(AudioCmd::StopPcmWithOffset(reply_tx)) => {
                manual_ptt_active = false;
                let effective_sr = active_stream
                    .as_ref()
                    .map(|s| s.effective_sample_rate(sample_rate))
                    .unwrap_or(sample_rate);
                flush_ptt_tail(
                    &buffer,
                    &mut drain_scratch,
                    &mut ptt_pcm_16k,
                    &mut dev_ring,
                    dev_ring_privacy_paused.load(Ordering::Relaxed),
                    &dev_ring_len_samples,
                    effective_sr,
                    channels,
                    true,
                );
                let base_sample = ptt_pcm_base_sample;
                ptt_pcm_base_sample = 0;
                let mut pcm = std::mem::take(&mut ptt_pcm_16k);
                ptt_hpf_cache.reset();
                if !vad_enabled && !dev_ring_active {
                    active_stream = None;
                    mic_recovery.reset();
                    mic_recovery_exhausted = false;
                    mic_retry_at = None;
                    rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                } else {
                    next_vad_tick = std::time::Instant::now() + vad_tick;
                }
                recording.store(false, Ordering::Relaxed);

                if pcm.is_empty() {
                    let _ = reply_tx.send(Err(anyhow!("no audio captured")));
                } else {
                    process_mic_pcm_with_tracker(
                        &mut pcm,
                        base_vad_threshold,
                        Some(&mut mic_level_tracker),
                    );
                    let _ = reply_tx.send(Ok((base_sample, pcm)));
                }
            }
            Ok(AudioCmd::ConfigureVad {
                enabled,
                threshold,
                reply_tx,
            }) => {
                vad_enabled = enabled;
                base_vad_threshold = if threshold.is_finite() {
                    threshold
                } else {
                    0.025
                }
                .clamp(0.005, 0.4);
                vad_chunker = RecordAudioChunker::with_timing(
                    base_vad_threshold,
                    10,
                    2,
                    11,
                    MIC_STANDBY_PREROLL_MS,
                    750,
                    300,
                    1500,
                );
                vad_hpf.reset();
                vad_epoch = next_epoch(vad_epoch);
                if vad_enabled || !dev_ring_active || active_stream.is_some() {
                    mic_recovery.reset();
                mic_recovery_exhausted = false;
                    mic_retry_at = None;
                }
                next_vad_tick = std::time::Instant::now() + vad_tick;

                if active_stream.as_ref().is_some_and(|s| !s.is_alive()) {
                    active_stream = None;
                }
                let res = if vad_enabled && active_stream.is_none() {
                    mic_level_tracker.reset();
                    buffer.lock().clear();
                    match start_input_stream(
                        selected_device.as_deref(),
                        buffer.clone(),
                        rms_bits.clone(),
                    ) {
                        Ok((stream, sr, ch)) => {
                            sample_rate = sr;
                            channels = ch;
                            active_stream = Some(stream);
                            Ok(())
                        }
                        Err(err) => {
                            tracing::error!(%err, "failed to start microphone stream for VAD");
                            vad_enabled = false;
                            Err(err)
                        }
                    }
                } else {
                    if !vad_enabled && !dev_ring_active && !manual_ptt_active {
                        active_stream = None;
                        recording.store(false, Ordering::Relaxed);
                        rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                    }
                    Ok(())
                };
                let _ = reply_tx.send(res);
            }
            Ok(AudioCmd::DrainVad(reply_tx)) => {
                let mut emitted = false;
                if vad_enabled && !manual_ptt_active {
                    let effective_sr = active_stream
                        .as_ref()
                        .map(|s| s.effective_sample_rate(sample_rate))
                        .unwrap_or(sample_rate);
                    drain_scratch.clear();
                    {
                        let mut guard = buffer.lock();
                        std::mem::swap(&mut *guard, &mut drain_scratch);
                    }
                    if !drain_scratch.is_empty() && vad_chunker.is_capturing() {
                        vad_chunk_16k.clear();
                        resample_chunk_into_mono_16khz(
                            &drain_scratch,
                            effective_sr,
                            channels,
                            &mut vad_chunk_16k,
                        );
                        if !vad_chunk_16k.is_empty() {
                            // Keep raw pre-HPF audio in `dev_ring` and `vad_chunker` (matching the
                            // main VAD tick invariant) because `process_mic_pcm_with_tracker` below
                            // runs a single HPF pass over the full drained utterance.
                            if dev_ring.is_enabled()
                                && !dev_ring_privacy_paused.load(Ordering::Relaxed)
                            {
                                dev_ring.push_f32(&vad_chunk_16k);
                                dev_ring_len_samples
                                    .store(dev_ring.len() as u32, Ordering::Relaxed);
                            }
                            vad_chunker.append_tail_if_capturing(&vad_chunk_16k);
                        }
                    }
                    if let Some(mut pcm_16k) = vad_chunker.drain_remaining(TARGET_SAMPLE_RATE, 1) {
                        let emit_epoch = vad_epoch;
                        vad_epoch = next_epoch(vad_epoch);
                        process_mic_pcm_with_tracker(
                            &mut pcm_16k,
                            base_vad_threshold,
                            Some(&mut mic_level_tracker),
                        );
                        if passes_silero_record_gate(&pcm_16k) {
                            let _ = vad_pcm_tx.send((emit_epoch, pcm_16k));
                            emitted = true;
                        }
                    } else {
                        vad_epoch = next_epoch(vad_epoch);
                    }
                    vad_progress_packed.store(pack_speech_progress(vad_epoch, 0), Ordering::Release);
                }
                let _ = reply_tx.send(emitted);
            }
            Ok(AudioCmd::ConfigureDevRing { enabled, reply_tx }) => {
                dev_ring_active = enabled;
                dev_ring_enabled_flag.store(enabled, Ordering::Relaxed);
                dev_ring.set_enabled(enabled);
                dev_ring_len_samples.store(dev_ring.len() as u32, Ordering::Relaxed);
                next_vad_tick = std::time::Instant::now() + vad_tick;
                if enabled {
                    mic_recovery.reset();
                    mic_recovery_exhausted = false;
                    mic_retry_at = None;
                }

                let stream_missing_or_dead = active_stream
                    .as_ref()
                    .map(|s| !s.is_alive())
                    .unwrap_or(true);
                let res = if dev_ring_active && stream_missing_or_dead {
                    active_stream = None;
                    mic_level_tracker.reset();
                    buffer.lock().clear();
                    match start_input_stream(
                        selected_device.as_deref(),
                        buffer.clone(),
                        rms_bits.clone(),
                    ) {
                        Ok((stream, sr, ch)) => {
                            sample_rate = sr;
                            channels = ch;
                            active_stream = Some(stream);
                            Ok(())
                        }
                        Err(err) => {
                            tracing::error!(
                                %err,
                                "failed to start microphone stream for Dev Flight Recorder ring"
                            );
                            dev_ring_active = false;
                            dev_ring_enabled_flag.store(false, Ordering::Relaxed);
                            dev_ring.set_enabled(false);
                            dev_ring_len_samples.store(0, Ordering::Relaxed);
                            Err(err)
                        }
                    }
                } else {
                    if !dev_ring_active && !vad_enabled && !manual_ptt_active {
                        active_stream = None;
                        mic_recovery.reset();
                        mic_recovery_exhausted = false;
                        mic_retry_at = None;
                        recording.store(false, Ordering::Relaxed);
                        rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                    }
                    Ok(())
                };
                let _ = reply_tx.send(res);
            }
            Ok(AudioCmd::SnapshotDevRingTail {
                max_samples,
                reply_tx,
            }) => {
                let effective_sr = active_stream
                    .as_ref()
                    .map(|s| s.effective_sample_rate(sample_rate))
                    .unwrap_or(sample_rate);
                if manual_ptt_active {
                    flush_ptt_tail(
                        &buffer,
                        &mut drain_scratch,
                        &mut ptt_pcm_16k,
                        &mut dev_ring,
                        dev_ring_privacy_paused.load(Ordering::Relaxed),
                        &dev_ring_len_samples,
                        effective_sr,
                        channels,
                        false,
                    );
                } else if dev_ring_active && active_stream.is_some() {
                    vad_chunk_16k.clear();
                    flush_ptt_tail(
                        &buffer,
                        &mut drain_scratch,
                        &mut vad_chunk_16k,
                        &mut dev_ring,
                        dev_ring_privacy_paused.load(Ordering::Relaxed),
                        &dev_ring_len_samples,
                        effective_sr,
                        channels,
                        false,
                    );
                }

                let privacy_paused = dev_ring_privacy_paused.load(Ordering::Relaxed);
                let raw = if privacy_paused {
                    Vec::new()
                } else if dev_ring.is_enabled() && dev_ring.len() > 0 {
                    dev_ring.snapshot_tail_f32(max_samples)
                } else if manual_ptt_active && !ptt_pcm_16k.is_empty() {
                    let start = ptt_pcm_16k.len().saturating_sub(max_samples);
                    ptt_pcm_16k[start..].to_vec()
                } else {
                    Vec::new()
                };
                let _ = reply_tx.send(Ok(raw));
            }
            Ok(AudioCmd::SetInputDevice(next_device)) => {
                let normalized = normalize_device_name(next_device);
                if normalized != selected_device {
                    selected_device = normalized;
                    mic_level_tracker.reset();
                    mic_recovery.reset();
                    mic_recovery_exhausted = false;
                    mic_retry_at = None;
                    if active_stream.is_some()
                        || manual_ptt_active
                        || vad_enabled
                        || dev_ring_active
                    {
                        // Drop current stream before reopening on the newly selected microphone.
                        active_stream = None;
                        vad_chunker.reset();
                        vad_hpf.reset();
                        vad_epoch = next_epoch(vad_epoch);
                        ptt_pcm_base_sample =
                            ptt_pcm_base_sample.saturating_add(ptt_pcm_16k.len());
                        ptt_pcm_16k.clear();
                        ptt_hpf_cache.reset();
                        buffer.lock().clear();
                        next_vad_tick = std::time::Instant::now() + vad_tick;
                        rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                        match start_input_stream(
                            selected_device.as_deref(),
                            buffer.clone(),
                            rms_bits.clone(),
                        ) {
                            Ok((stream, sr, ch)) => {
                                sample_rate = sr;
                                channels = ch;
                                active_stream = Some(stream);
                            }
                            Err(err) => {
                                tracing::error!(
                                    %err,
                                    "failed to reopen microphone stream after device change"
                                );
                                manual_ptt_active = false;
                                vad_enabled = false;
                                dev_ring_active = false;
                                dev_ring_enabled_flag.store(false, Ordering::Relaxed);
                                dev_ring.set_enabled(false);
                                dev_ring_len_samples.store(0, Ordering::Relaxed);
                                recording.store(false, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                next_vad_tick = std::time::Instant::now() + vad_tick;
                let now_ms = boot_instant.elapsed().as_millis() as u64;

                // Auto-recover microphone stream after OS sleep/wake, USB unplug, or Bluetooth
                // HFP<->A2DP profile switch (e.g. AirPods joining a Zoom/Meet call), including
                // during active `manual_ptt_active` sessions so live dictation never wedges deaf.
                let stream_dead = active_stream.as_ref().map(|s| !s.is_alive()).unwrap_or(true);
                if (vad_enabled || dev_ring_active || manual_ptt_active)
                    && stream_dead
                    && !mic_recovery_exhausted
                {
                    if active_stream.is_some() {
                        tracing::warn!("microphone input stream stopped unexpectedly; scheduling recovery");
                        if manual_ptt_active {
                            let effective_sr = active_stream
                                .as_ref()
                                .map(|s| s.effective_sample_rate(sample_rate))
                                .unwrap_or(sample_rate);
                            flush_ptt_tail(
                                &buffer,
                                &mut drain_scratch,
                                &mut ptt_pcm_16k,
                                &mut dev_ring,
                                dev_ring_privacy_paused.load(Ordering::Relaxed),
                                &dev_ring_len_samples,
                                effective_sr,
                                channels,
                                true,
                            );
                        } else if vad_enabled {
                            let was_capturing = vad_chunker.is_capturing();
                            if let Some(mut pcm_16k) =
                                vad_chunker.drain_remaining(TARGET_SAMPLE_RATE, 1)
                            {
                                let emit_epoch = vad_epoch;
                                vad_epoch = next_epoch(vad_epoch);
                                process_mic_pcm_with_tracker(
                                    &mut pcm_16k,
                                    base_vad_threshold,
                                    Some(&mut mic_level_tracker),
                                );
                                if passes_silero_record_gate(&pcm_16k) {
                                    let _ = vad_pcm_tx.send((emit_epoch, pcm_16k));
                                }
                            } else if was_capturing && !vad_chunker.is_capturing() {
                                vad_epoch = next_epoch(vad_epoch);
                            }
                        }
                        active_stream = None;
                        rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                        match mic_recovery.on_unexpected_drop(now_ms) {
                            RecoveryAction::RetryAfter {
                                delay_ms,
                                attempt,
                                max_attempts,
                            } => {
                                tracing::info!(
                                    attempt,
                                    max_attempts,
                                    delay_ms,
                                    "scheduling microphone stream reconnect"
                                );
                                mic_retry_at = Some(
                                    std::time::Instant::now()
                                        + std::time::Duration::from_millis(delay_ms),
                                );
                            }
                            RecoveryAction::Exhausted { attempts } => {
                                tracing::error!(
                                    attempts,
                                    "microphone stream recovery exhausted; disabling PTT, VAD, and Dev Ring"
                                );
                                manual_ptt_active = false;
                                recording.store(false, Ordering::Release);
                                rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                                vad_enabled = false;
                                dev_ring_active = false;
                                dev_ring_enabled_flag.store(false, Ordering::Relaxed);
                                dev_ring.set_enabled(false);
                                dev_ring_len_samples.store(0, Ordering::Relaxed);
                                mic_retry_at = None;
                                mic_recovery_exhausted = true;
                            }
                        }
                    } else if let Some(retry_at) = mic_retry_at {
                        if std::time::Instant::now() >= retry_at {
                            mic_level_tracker.reset();
                            buffer.lock().clear();
                            match start_input_stream(
                                selected_device.as_deref(),
                                buffer.clone(),
                                rms_bits.clone(),
                            ) {
                                Ok((stream, sr, ch)) => {
                                    tracing::info!("microphone stream recovered cleanly");
                                    sample_rate = sr;
                                    channels = ch;
                                    active_stream = Some(stream);
                                    mic_retry_at = None;
                                    mic_recovery.on_recovered(now_ms);
                                    mic_recovery_exhausted = false;
                                }
                                Err(err) => {
                                    tracing::warn!(%err, "microphone reconnect attempt failed");
                                    match mic_recovery.on_unexpected_drop(now_ms) {
                                        RecoveryAction::RetryAfter { delay_ms, .. } => {
                                            mic_retry_at = Some(
                                                std::time::Instant::now()
                                                    + std::time::Duration::from_millis(delay_ms),
                                            );
                                        }
                                        RecoveryAction::Exhausted { attempts } => {
                                            tracing::error!(
                                                attempts,
                                                "microphone reconnect exhausted; disabling PTT, VAD, and Dev Ring"
                                            );
                                            manual_ptt_active = false;
                                            recording.store(false, Ordering::Release);
                                            rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                                            vad_enabled = false;
                                            dev_ring_active = false;
                                            dev_ring_enabled_flag.store(false, Ordering::Relaxed);
                                            dev_ring.set_enabled(false);
                                            dev_ring_len_samples.store(0, Ordering::Relaxed);
                                            mic_retry_at = None;
                                            mic_recovery_exhausted = true;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // Stream is already `None` with no retry scheduled (e.g. after a failed
                        // `Start` / `StartFromVad` while device switching): schedule reconnect so
                        // continuous VAD / Dev Ring never wedges silently.
                        match mic_recovery.on_unexpected_drop(now_ms) {
                            RecoveryAction::RetryAfter {
                                delay_ms,
                                attempt,
                                max_attempts,
                            } => {
                                tracing::info!(
                                    attempt,
                                    max_attempts,
                                    delay_ms,
                                    "scheduling microphone stream reconnect for missing stream"
                                );
                                mic_retry_at = Some(
                                    std::time::Instant::now()
                                        + std::time::Duration::from_millis(delay_ms),
                                );
                            }
                            RecoveryAction::Exhausted { attempts } => {
                                tracing::error!(
                                    attempts,
                                    "microphone stream recovery exhausted; disabling PTT, VAD, and Dev Ring"
                                );
                                manual_ptt_active = false;
                                recording.store(false, Ordering::Release);
                                rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                                vad_enabled = false;
                                dev_ring_active = false;
                                dev_ring_enabled_flag.store(false, Ordering::Relaxed);
                                dev_ring.set_enabled(false);
                                dev_ring_len_samples.store(0, Ordering::Relaxed);
                                mic_retry_at = None;
                                mic_recovery_exhausted = true;
                            }
                        }
                    }
                    continue;
                }
                mic_recovery.on_healthy_tick(now_ms);

                // While `manual_ptt_active` is running (including non-streaming PTT sessions
                // without periodic `SnapshotPcm*` callers), drain the producer buffer into
                // `ptt_pcm_16k` + `dev_ring` on each tick so `buffer` never hits the 12M drop cap,
                // then skip idle VAD/hot-swap work.
                if manual_ptt_active {
                    let effective_sr = active_stream
                        .as_ref()
                        .map(|s| s.effective_sample_rate(sample_rate))
                        .unwrap_or(sample_rate);
                    flush_ptt_tail(
                        &buffer,
                        &mut drain_scratch,
                        &mut ptt_pcm_16k,
                        &mut dev_ring,
                        dev_ring_privacy_paused.load(Ordering::Relaxed),
                        &dev_ring_len_samples,
                        effective_sr,
                        channels,
                        false,
                    );
                    continue;
                }

                // When following "System Default" (`selected_device.is_none()`) and strictly idle
                // (not recording PTT or mid-speech), probe every 2s so plugging in a USB mic or
                // switching the OS default input automatically hot-swaps the live standby stream.
                if selected_device.is_none()
                    && !manual_ptt_active
                    && !vad_chunker.is_capturing()
                    && last_default_device_probe.elapsed() >= std::time::Duration::from_secs(2)
                {
                    last_default_device_probe = std::time::Instant::now();
                    let current_name = active_stream
                        .as_ref()
                        .and_then(|s| s.device_name.as_deref());
                    let os_default = cpal::default_host()
                        .default_input_device()
                        .and_then(|d| d.name().ok())
                        .and_then(|n| normalize_device_name(Some(n)));
                    if should_hot_swap_default_input(
                        selected_device.as_deref(),
                        current_name,
                        os_default.as_deref(),
                        false,
                    ) {
                        let prev_label = current_name.unwrap_or("unknown").to_string();
                        let next_label = os_default.clone().unwrap_or_default();
                        active_stream = None;
                        buffer.lock().clear();
                        vad_chunker.reset();
                        vad_hpf.reset();
                        mic_level_tracker.reset();
                        match start_input_stream(None, buffer.clone(), rms_bits.clone()) {
                            Ok((stream, sr, ch)) => {
                                active_stream = Some(stream);
                                sample_rate = sr;
                                channels = ch;
                                mic_recovery.reset();
                mic_recovery_exhausted = false;
                                mic_retry_at = None;
                                tracing::info!(
                                    from = %prev_label,
                                    to = %next_label,
                                    sample_rate = sr,
                                    channels = ch,
                                    "hot-swapped standby microphone stream to new OS default input device"
                                );
                            }
                            Err(err) => {
                                tracing::warn!(
                                    %err,
                                    from = %prev_label,
                                    to = %next_label,
                                    "failed to hot-swap standby microphone stream to new OS default input"
                                );
                            }
                        }
                        continue;
                    }
                }

                // Process hands-free / Record Mode mic VAD chunks incrementally in 16kHz mono
                // (10s pause-seeking rolling flush + 0.75s overlap + Silero VAD gate).
                let effective_sr = active_stream
                    .as_ref()
                    .map(|s| s.effective_sample_rate(sample_rate))
                    .unwrap_or(sample_rate);
                let ch = channels.max(1) as usize;
                let align = if effective_sr == 48_000 { ch * 3 } else { ch };
                drain_scratch.clear();
                {
                    let mut guard = buffer.lock();
                    let aligned = (guard.len() / align) * align;
                    if aligned > 0 {
                        if aligned == guard.len() {
                            std::mem::swap(&mut *guard, &mut drain_scratch);
                        } else {
                            drain_scratch.extend_from_slice(&guard[..aligned]);
                            guard.drain(0..aligned);
                        }
                    }
                }
                if drain_scratch.is_empty() {
                    let prev = f32::from_bits(rms_bits.load(Ordering::Relaxed));
                    if prev > 0.0005 {
                        rms_bits.store((prev * 0.6).to_bits(), Ordering::Relaxed);
                    }
                    continue;
                }
                vad_chunk_16k.clear();
                resample_chunk_into_mono_16khz(
                    &drain_scratch,
                    effective_sr,
                    channels,
                    &mut vad_chunk_16k,
                );
                if vad_chunk_16k.is_empty() {
                    continue;
                }
                // Feed raw pre-HPF / pre-DSP 16kHz PCM into the Dev Flight Recorder ring first.
                if dev_ring_active && !dev_ring_privacy_paused.load(Ordering::Relaxed) {
                    dev_ring.push_f32(&vad_chunk_16k);
                    dev_ring_len_samples.store(dev_ring.len() as u32, Ordering::Relaxed);
                }
                if !vad_enabled {
                    continue;
                }
                // Strip sub-100 Hz fan/AC/desk rumble in a scratch buffer for VAD energy detection
                // so background hum doesn't falsely trigger capture, while buffering raw pre-HPF
                // samples in `vad_chunker` so `StartFromVad` and `process_mic_pcm_with_tracker`
                // never double-apply the high-pass filter or splice HPF + raw audio.
                vad_hpf_scratch.clear();
                vad_hpf_scratch.extend_from_slice(&vad_chunk_16k);
                vad_hpf.process_in_place(&mut vad_hpf_scratch);
                // Compute RMS over the full ~40ms resampled chunk so brief syllables aren't missed.
                let rms = compute_rms(&vad_hpf_scratch);
                // Track ambient room noise floor while idle so low-gain USB/XLR mics (e.g. Fifine)
                // adapt their standby wake threshold cleanly instead of requiring raw RMS >= 0.025.
                let was_capturing = vad_chunker.is_capturing();
                if !was_capturing {
                    mic_level_tracker.observe_standby_frame(rms);
                }
                let adaptive_base = mic_level_tracker.adaptive_vad_threshold(base_vad_threshold);
                // Apply speaker-bleed onset ducking ONLY while idle (`!was_capturing`). Once the
                // user is already speaking, keep the unducked `adaptive_base` threshold so remote
                // speech starting mid-sentence never cuts off the user's ongoing turn.
                let active_threshold = if was_capturing {
                    adaptive_base
                } else {
                    let ext_sys_rms = f32::from_bits(external_sys_rms_bits.load(Ordering::Relaxed));
                    effective_mic_vad_threshold(adaptive_base, ext_sys_rms)
                };
                vad_chunker.set_threshold(active_threshold);
                let emitted = vad_chunker.push(&vad_chunk_16k, rms, TARGET_SAMPLE_RATE, 1);
                let now_capturing = vad_chunker.is_capturing();
                if should_advance_vad_epoch_after_push(
                    emitted.is_some(),
                    was_capturing,
                    now_capturing,
                ) {
                    let emit_epoch = vad_epoch;
                    vad_epoch = next_epoch(vad_epoch);
                    if let Some(mut pcm_16k) = emitted {
                        process_mic_pcm_with_tracker(
                            &mut pcm_16k,
                            base_vad_threshold,
                            Some(&mut mic_level_tracker),
                        );
                        if passes_silero_record_gate(&pcm_16k) {
                            let _ = vad_pcm_tx.send((emit_epoch, pcm_16k));
                        }
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
}

fn start_input_stream(
    preferred_device: Option<&str>,
    buffer: Arc<Mutex<Vec<f32>>>,
    rms_bits: Arc<AtomicU32>,
) -> Result<(ActiveInputStream, u32, u16)> {
    // Note: Do NOT use AVAudioEngine VoiceProcessingIO here — on macOS MacBook array/aggregate
    // mics, it switches the bus to a 9-channel aggregate and attenuates mic input by ~44dB.
    // Users can still enable Apple's native OS-level Voice Isolation from the macOS menu bar
    // orange mic indicator while cpal captures full-scale clean PCM.
    let host = cpal::default_host();
    let device = if let Some(wanted) = preferred_device {
        let matched = host.input_devices().ok().and_then(|mut iter| {
            iter.find(|d| {
                d.name()
                    .ok()
                    .map(|n| n.trim() == wanted)
                    .unwrap_or(false)
                    && d.default_input_config().is_ok()
            })
        });
        match matched {
            Some(dev) => {
                tracing::info!(device = %wanted, "opening selected microphone input device");
                dev
            }
            None => {
                tracing::warn!(
                    device = %wanted,
                    "selected microphone not found; falling back to system default input device"
                );
                host.default_input_device()
                    .ok_or_else(|| anyhow!("no default microphone input device found"))?
            }
        }
    } else {
        host.default_input_device()
            .ok_or_else(|| anyhow!("no default microphone input device found"))?
    };
    let resolved_device_name = normalize_device_name(device.name().ok());
    let supported = device
        .default_input_config()
        .context("failed to query microphone input config")?;
    let sr = supported.sample_rate().0;
    let ch = supported.channels();
    let sample_format = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();

    let stream_alive = Arc::new(AtomicBool::new(true));
    let err_alive = stream_alive.clone();
    let err_fn = move |err| {
        tracing::warn!(%err, "microphone input stream error");
        err_alive.store(false, Ordering::Relaxed);
    };

    let stream = match sample_format {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &config,
            move |data: &[f32], _| push_samples(data, &buffer, &rms_bits),
            err_fn,
            None,
        )?,
        cpal::SampleFormat::I16 => device.build_input_stream(
            &config,
            move |data: &[i16], _| push_samples_i16(data, &buffer, &rms_bits),
            err_fn,
            None,
        )?,
        cpal::SampleFormat::U16 => device.build_input_stream(
            &config,
            move |data: &[u16], _| push_samples_u16(data, &buffer, &rms_bits),
            err_fn,
            None,
        )?,
        other => return Err(anyhow!("unsupported audio sample format: {other:?}")),
    };

    stream.play().context("failed to start audio input stream")?;
    Ok((
        ActiveInputStream {
            _stream: stream,
            alive: stream_alive,
            device_name: resolved_device_name,
        },
        sr,
        ch,
    ))
}

fn push_samples(samples: &[f32], buffer: &Arc<Mutex<Vec<f32>>>, rms_bits: &Arc<AtomicU32>) {
    if samples.is_empty() {
        return;
    }
    let mut sum_sq = 0.0f64;
    let mut has_non_finite = false;
    for &s in samples {
        let c = sanitize_sample(s);
        if c != s {
            has_non_finite = true;
        }
        sum_sq += (c as f64) * (c as f64);
    }
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    rms_bits.store(rms.to_bits(), Ordering::Relaxed);

    let mut guard = buffer.lock();
    // Cap recording buffer at ~2 minutes of 48kHz stereo (~11M samples) for safety.
    if guard.len() < 12_000_000 {
        if has_non_finite {
            guard.reserve(samples.len());
            guard.extend(samples.iter().copied().map(sanitize_sample));
        } else {
            guard.extend_from_slice(samples);
        }
    }
}

fn push_samples_i16(samples: &[i16], buffer: &Arc<Mutex<Vec<f32>>>, rms_bits: &Arc<AtomicU32>) {
    if samples.is_empty() {
        return;
    }
    const SCALE: f32 = 1.0 / 32768.0;
    let mut sum_sq = 0.0f32;
    let mut chunk = [0.0f32; 1024];
    for part in samples.chunks(chunk.len()) {
        for (dst, &s) in chunk.iter_mut().zip(part.iter()) {
            let v = s as f32 * SCALE;
            sum_sq += v * v;
            *dst = v;
        }
        let mut guard = buffer.lock();
        if guard.len() < 12_000_000 {
            guard.extend_from_slice(&chunk[..part.len()]);
        }
    }
    let rms = (sum_sq / samples.len() as f32).sqrt().min(1.0);
    rms_bits.store(rms.to_bits(), Ordering::Relaxed);
}

fn push_samples_u16(samples: &[u16], buffer: &Arc<Mutex<Vec<f32>>>, rms_bits: &Arc<AtomicU32>) {
    if samples.is_empty() {
        return;
    }
    const SCALE: f32 = 1.0 / 32768.0;
    let mut sum_sq = 0.0f32;
    let mut chunk = [0.0f32; 1024];
    for part in samples.chunks(chunk.len()) {
        for (dst, &s) in chunk.iter_mut().zip(part.iter()) {
            let v = (s as f32 - 32768.0) * SCALE;
            sum_sq += v * v;
            *dst = v;
        }
        let mut guard = buffer.lock();
        if guard.len() < 12_000_000 {
            guard.extend_from_slice(&chunk[..part.len()]);
        }
    }
    let rms = (sum_sq / samples.len() as f32).sqrt().min(1.0);
    rms_bits.store(rms.to_bits(), Ordering::Relaxed);
}

fn apply_gentle_gain_boost(pcm: &mut [f32]) {
    // Gentle gain boost for quiet call audio so Whisper catches soft speakers clearly.
    let peak = pcm.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
    if peak > 0.002 && peak < 0.12 {
        let gain = (0.45 / peak).min(4.0);
        for s in pcm {
            *s = (*s * gain).clamp(-1.0, 1.0);
        }
    }
}

fn resample_chunk_into_mono_16khz(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    out: &mut Vec<f32>,
) {
    if samples.is_empty() {
        return;
    }

    // 0. Zero-allocation fused fast path for macOS native stereo 48kHz -> mono 16kHz (6 floats -> 1).
    let ch = channels.max(1) as usize;
    if ch == 2 && sample_rate == 48_000 {
        const INV6: f32 = 1.0 / 6.0;
        let (chunks, rem) = samples.as_chunks::<6>();
        out.reserve(chunks.len() + usize::from(!rem.is_empty()));
        for c in chunks {
            out.push((c[0] + c[1] + c[2] + c[3] + c[4] + c[5]) * INV6);
        }
        if !rem.is_empty() {
            let sum: f32 = rem.iter().copied().sum();
            out.push(sum / rem.len() as f32);
        }
        return;
    }

    // 1. Downmix to mono
    let mono_owned: Vec<f32>;
    let mono: &[f32] = if ch == 1 {
        samples
    } else {
        mono_owned = samples
            .chunks(ch)
            .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
            .collect();
        &mono_owned
    };

    // 2. Anti-aliased downsample / resample to 16kHz
    if sample_rate == TARGET_SAMPLE_RATE || sample_rate == 0 {
        out.extend_from_slice(mono);
    } else if sample_rate == 48_000 {
        // Exact 3:1 box-filter fast path (macOS CoreAudio & ScreenCaptureKit native 48kHz).
        // `as_chunks::<3>()` auto-vectorizes cleanly with NEON SIMD on Apple Silicon.
        const INV3: f32 = 1.0 / 3.0;
        let (chunks, rem) = mono.as_chunks::<3>();
        out.reserve(chunks.len() + usize::from(!rem.is_empty()));
        for c in chunks {
            out.push((c[0] + c[1] + c[2]) * INV3);
        }
        if !rem.is_empty() {
            let sum: f32 = rem.iter().copied().sum();
            out.push(sum / rem.len() as f32);
        }
    } else if sample_rate > TARGET_SAMPLE_RATE {
        // Area / box-filter averaging prevents high-frequency consonant aliasing.
        let ratio = sample_rate as f64 / TARGET_SAMPLE_RATE as f64;
        let out_len = ((mono.len() as f64) / ratio).max(1.0) as usize;
        out.reserve(out_len);
        for i in 0..out_len {
            let start = (i as f64 * ratio).floor() as usize;
            let end = (((i + 1) as f64 * ratio).ceil() as usize)
                .min(mono.len())
                .max(start + 1);
            if start >= mono.len() {
                out.push(0.0);
                continue;
            }
            let slice = &mono[start..end.min(mono.len())];
            let sum: f32 = slice.iter().copied().sum();
            out.push(sum / slice.len().max(1) as f32);
        }
    } else {
        let ratio = sample_rate as f64 / TARGET_SAMPLE_RATE as f64;
        let out_len = ((mono.len() as f64) / ratio).max(1.0) as usize;
        out.reserve(out_len);
        for i in 0..out_len {
            let src_pos = i as f64 * ratio;
            let idx = src_pos.floor() as usize;
            let frac = (src_pos - idx as f64) as f32;
            let s0 = mono.get(idx).copied().unwrap_or(0.0);
            let s1 = mono.get(idx + 1).copied().unwrap_or(s0);
            out.push(s0 + (s1 - s0) * frac);
        }
    }
}

pub fn resample_pcm_to_mono_16khz(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Result<Vec<f32>> {
    if samples.is_empty() {
        return Err(anyhow!("no audio captured"));
    }
    let mut resampled = Vec::new();
    resample_chunk_into_mono_16khz(samples, sample_rate, channels, &mut resampled);
    apply_gentle_gain_boost(&mut resampled);
    Ok(resampled)
}

pub fn encode_pcm_16khz_to_wav(pcm_16k: &[f32]) -> Result<Vec<u8>> {
    if pcm_16k.is_empty() {
        return Err(anyhow!("no audio recorded"));
    }
    // Direct single-allocation 44-byte RIFF/WAVE PCM16 mono 16kHz encoder (~15x faster than
    // per-sample hound::WavWriter with zero intermediate Vec reallocations).
    let data_bytes = (pcm_16k.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = TARGET_SAMPLE_RATE * 2;
    let mut buf = Vec::with_capacity(44 + pcm_16k.len() * 2);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    buf.extend_from_slice(&1u16.to_le_bytes()); // AudioFormat = PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // NumChannels = 1
    buf.extend_from_slice(&TARGET_SAMPLE_RATE.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes()); // BlockAlign = 2
    buf.extend_from_slice(&16u16.to_le_bytes()); // BitsPerSample = 16
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm_16k {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        buf.extend_from_slice(&clamped.to_le_bytes());
    }
    Ok(buf)
}

pub fn encode_pcm_to_wav_16khz(samples: &[f32], sample_rate: u32, channels: u16) -> Result<Vec<u8>> {
    let resampled = resample_pcm_to_mono_16khz(samples, sample_rate, channels)?;
    encode_pcm_16khz_to_wav(&resampled)
}

/// Encodes up to `max_secs` of trailing 16 kHz mono PCM into a base64 WAV string
/// for lightweight in-app mic test / voiceprint playback (Zoom-style loopback).
pub fn encode_pcm_16khz_to_wav_base64(samples: &[f32], max_secs: usize) -> Result<String> {
    use base64::Engine as _;
    let max_samples = max_secs.clamp(1, 30).saturating_mul(16_000);
    let tail = if samples.len() > max_samples {
        &samples[samples.len() - max_samples..]
    } else {
        samples
    };
    let wav = encode_pcm_16khz_to_wav(tail)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(wav))
}

/// Dispatches WAV bytes to the configured STT provider, reporting model download progress
/// when `LocalWhisper` auto-downloads its GGML model on first use.
pub async fn transcribe_wav_with_progress<F>(
    config: &SttConfig,
    api_key: Option<&str>,
    wav_bytes: &[u8],
    on_download_progress: F,
) -> Result<String>
where
    F: FnMut(crate::whisper::DownloadProgress) + Send,
{
    transcribe_wav_with_context(config, api_key, wav_bytes, None, on_download_progress).await
}

/// Dispatches WAV bytes to the configured STT provider with optional rolling `initial_prompt`
/// context (used by Call Copilot so local Whisper maintains accuracy across chunks).
pub async fn transcribe_wav_with_context<F>(
    config: &SttConfig,
    api_key: Option<&str>,
    wav_bytes: &[u8],
    initial_prompt: Option<&str>,
    on_download_progress: F,
) -> Result<String>
where
    F: FnMut(crate::whisper::DownloadProgress) + Send,
{
    match config.provider {
        SttProviderKind::LocalWhisper => {
            crate::whisper::transcribe_embedded_whisper_with_prompt(
                config,
                wav_bytes,
                initial_prompt,
                on_download_progress,
            )
            .await
        }
        SttProviderKind::AppleSpeech => transcribe_apple_speech(config, wav_bytes).await,
        SttProviderKind::LocalWhisperCli => {
            transcribe_local_whisper_cli(config, wav_bytes).await
        }
        SttProviderKind::OpenAiCompatible => {
            transcribe_openai_compatible(config, api_key, wav_bytes).await
        }
        SttProviderKind::Deepgram => transcribe_deepgram(config, api_key, wav_bytes).await,
    }
}

struct TempFileGuard(std::path::PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

static STT_HTTP_CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();

fn stt_http_client() -> &'static reqwest::Client {
    STT_HTTP_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .timeout(std::time::Duration::from_secs(60))
            // Prevent cross-host API key leakage and SSRF redirect chains on STT uploads.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

fn is_forbidden_stt_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let octets = v4.octets();
            let is_cgnat = octets[0] == 100 && (octets[1] & 0xc0) == 64;
            v4.is_link_local() || v4.is_unspecified() || v4.is_broadcast() || is_cgnat
        }
        std::net::IpAddr::V6(v6) => {
            let seg0 = v6.segments()[0];
            let is_link_local = (seg0 & 0xffc0) == 0xfe80;
            let is_ula = (seg0 & 0xfe00) == 0xfc00;
            if v6.is_unspecified() || is_link_local || is_ula {
                return true;
            }
            if let Some(v4) = v6.to_ipv4_mapped().or_else(|| v6.to_ipv4()) {
                return is_forbidden_stt_ip(std::net::IpAddr::V4(v4));
            }
            false
        }
    }
}

/// Validates an outbound STT endpoint URL and returns `Ok(is_local)`.
/// Enforces `https://` for remote hosts and blocks unspecified/link-local/metadata IPs.
fn validate_stt_endpoint(url: &str) -> Result<bool> {
    let parsed = reqwest::Url::parse(url.trim())
        .map_err(|e| anyhow!("invalid STT endpoint URL: {e}"))?;
    let scheme = parsed.scheme();
    if !matches!(scheme, "http" | "https") {
        return Err(anyhow!(
            "STT endpoint must use http:// (localhost only) or https://"
        ));
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| anyhow!("STT endpoint URL missing host"))?;
    let host_unwrapped = host.trim_start_matches('[').trim_end_matches(']');
    let host_lower = host_unwrapped.trim_end_matches('.').to_ascii_lowercase();
    if matches!(
        host_lower.as_str(),
        "metadata.google.internal" | "metadata.goog" | "metadata"
    ) {
        return Err(anyhow!("STT endpoint host {host} is not allowed"));
    }
    if let Ok(ip) = host_unwrapped.parse::<std::net::IpAddr>() {
        if is_forbidden_stt_ip(ip) {
            return Err(anyhow!("STT endpoint IP {ip} is not allowed"));
        }
    }
    let is_local = matches!(host_lower.as_str(), "127.0.0.1" | "localhost" | "::1");
    if scheme == "http" && !is_local {
        return Err(anyhow!(
            "remote STT endpoint must use https:// to protect voice audio and API keys"
        ));
    }
    Ok(is_local)
}

async fn write_private_temp_wav(path: &std::path::Path, wav_bytes: &[u8]) -> Result<()> {
    let path_owned = path.to_path_buf();
    let bytes = wav_bytes.to_vec();
    tokio::task::spawn_blocking(move || -> Result<()> {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&path_owned)?;
        file.write_all(&bytes)?;
        Ok(())
    })
    .await
    .map_err(|e| anyhow!("temp wav writer task panicked: {e}"))??;
    Ok(())
}

async fn transcribe_apple_speech(config: &SttConfig, wav_bytes: &[u8]) -> Result<String> {
    #[cfg(target_os = "macos")]
    {
        let tmp_wav = std::env::temp_dir().join(format!("hud-speech-{}.wav", uuid::Uuid::new_v4()));
        write_private_temp_wav(&tmp_wav, wav_bytes).await?;
        let path_str = tmp_wav.to_string_lossy().into_owned();
        let locale = config.language.clone();

        tokio::task::spawn_blocking(move || {
            let _cleanup = TempFileGuard(tmp_wav);
            crate::macos_ffi::macos_speech_transcribe_wav(&path_str, &locale)
        })
        .await
        .map_err(|e| anyhow!("speech recognition task failed: {e}"))?
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = (config, wav_bytes);
        Err(anyhow!(
            "Apple Speech Recognition is only available on macOS. Select OpenAI/Groq or Local Whisper in Settings -> Voice."
        ))
    }
}

async fn transcribe_local_whisper_cli(config: &SttConfig, wav_bytes: &[u8]) -> Result<String> {
    let bin = config
        .whisper_bin_path
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(find_whisper_binary)
        .ok_or_else(|| {
            anyhow!(
                "local whisper-cli not found (install via `brew install whisper-cpp` or configure path in Settings)"
            )
        })?;

    let model_path = config
        .whisper_model_path
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(find_default_whisper_model)
        .ok_or_else(|| {
            anyhow!(
                "local Whisper GGML model not found (place ggml-base.en.bin in ~/.cache/{}/models/ or set path in Settings)",
                shared_types::brand::APP_SLUG
            )
        })?;

    let tmp_wav = std::env::temp_dir().join(format!("hud-voice-{}.wav", uuid::Uuid::new_v4()));
    write_private_temp_wav(&tmp_wav, wav_bytes).await?;
    let _cleanup = TempFileGuard(tmp_wav.clone());

    let lang = if config.language.trim().is_empty() {
        "en".to_string()
    } else {
        config.language.clone()
    };

    let mut cmd = tokio::process::Command::new(&bin);
    // Strip sensitive host API keys before spawning a user-configured external binary.
    for key in [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "DEEPGRAM_API_KEY",
        "GROQ_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
    ] {
        cmd.env_remove(key);
    }
    cmd.args([
        "-m",
        &model_path,
        "-f",
        tmp_wav.to_string_lossy().as_ref(),
        "-l",
        &lang,
        "--no-timestamps",
        "-nt",
    ])
    .kill_on_drop(true);

    let output = tokio::time::timeout(std::time::Duration::from_secs(60), cmd.output())
        .await
        .map_err(|_| anyhow!("local whisper-cli timed out after 60s"))?
        .with_context(|| format!("failed to execute local whisper binary: {bin}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!("whisper-cli failed: {stderr}"));
    }

    let text = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('['))
        .collect::<Vec<_>>()
        .join(" ");

    Ok(text.trim().to_string())
}

async fn transcribe_openai_compatible(
    config: &SttConfig,
    api_key: Option<&str>,
    wav_bytes: &[u8],
) -> Result<String> {
    let base = config
        .base_url
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://api.openai.com/v1".to_string());
    let url = format!("{}/audio/transcriptions", base.trim_end_matches('/'));
    let is_local = validate_stt_endpoint(&url)?;
    if !is_local && api_key.map(str::trim).unwrap_or("").is_empty() {
        return Err(anyhow!(
            "missing API key for STT endpoint (add OpenAI/STT API key in Settings or switch to Local Whisper)"
        ));
    }

    let file_part = reqwest::multipart::Part::bytes(wav_bytes.to_vec())
        .file_name("voice.wav")
        .mime_str("audio/wav")?;

    let mut form = reqwest::multipart::Form::new()
        .part("file", file_part)
        .text("model", config.model.clone());

    if !config.language.trim().is_empty() {
        form = form.text("language", config.language.clone());
    }

    let mut req = stt_http_client().post(&url).multipart(form);
    if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
        req = req.bearer_auth(key);
    }

    let resp = req.send().await.context("STT HTTP request failed")?;
    let status = resp.status();
    let body = resp.text().await?;
    if !status.is_success() {
        return Err(anyhow!("STT API returned {status}: {body}"));
    }

    let json: serde_json::Value = serde_json::from_str(&body)?;
    Ok(json
        .get("text")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string())
}

async fn transcribe_deepgram(
    config: &SttConfig,
    api_key: Option<&str>,
    wav_bytes: &[u8],
) -> Result<String> {
    let key = api_key
        .filter(|k| !k.trim().is_empty())
        .ok_or_else(|| anyhow!("missing Deepgram API key in Settings"))?;

    let model = if config.model.trim().is_empty() {
        "nova-2"
    } else {
        config.model.as_str()
    };
    let lang = if config.language.trim().is_empty() {
        "en"
    } else {
        config.language.as_str()
    };

    let resp = stt_http_client()
        .post("https://api.deepgram.com/v1/listen")
        .query(&[
            ("model", model),
            ("smart_format", "true"),
            ("language", lang),
        ])
        .header("Authorization", format!("Token {key}"))
        .header("Content-Type", "audio/wav")
        .body(wav_bytes.to_vec())
        .send()
        .await
        .context("Deepgram STT request failed")?;

    let status = resp.status();
    let body = resp.text().await?;
    if !status.is_success() {
        return Err(anyhow!("Deepgram returned {status}: {body}"));
    }

    let json: serde_json::Value = serde_json::from_str(&body)?;
    let transcript = json
        .pointer("/results/channels/0/alternatives/0/transcript")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();

    Ok(transcript)
}

fn find_whisper_binary() -> Option<String> {
    #[cfg(target_os = "windows")]
    let names = ["whisper-cli.exe", "whisper-cpp.exe", "main.exe"];
    #[cfg(not(target_os = "windows"))]
    let names = ["whisper-cli", "whisper-cpp"];

    for candidate in [
        "/opt/homebrew/bin/whisper-cli",
        "/usr/local/bin/whisper-cli",
        "/opt/homebrew/bin/whisper-cpp",
        "/usr/bin/whisper-cli",
    ] {
        if PathBuf::from(candidate).is_file() {
            return Some(candidate.to_string());
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate.to_string_lossy().into_owned());
                }
            }
        }
    }

    None
}

fn find_default_whisper_model() -> Option<String> {
    let cache = dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("models");
    for name in [
        "ggml-base.en.bin",
        "ggml-small.en.bin",
        "ggml-tiny.en.bin",
        "ggml-base.bin",
    ] {
        let p = cache.join(name);
        if p.exists() {
            return Some(p.to_string_lossy().into_owned());
        }
    }
    None
}

/// Phase 4 extensibility trait for capturing system loopback audio (e.g. remote interviewers/calls).
pub trait SystemAudioCapturer: Send + Sync {
    fn is_supported(&self) -> bool;
    fn backend_name(&self) -> &'static str;
}

#[derive(Default)]
pub struct DefaultSystemAudioCapturer;

impl SystemAudioCapturer for DefaultSystemAudioCapturer {
    fn is_supported(&self) -> bool {
        cfg!(any(
            target_os = "macos",
            target_os = "windows",
            target_os = "linux"
        ))
    }

    fn backend_name(&self) -> &'static str {
        #[cfg(target_os = "macos")]
        {
            crate::macos_ffi::macos_system_audio_backend_name()
        }
        #[cfg(target_os = "windows")]
        {
            "WASAPI Loopback (Windows)"
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            "PipeWire / PulseAudio Monitor (Linux)"
        }
    }
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
struct SystemAudioSink {
    buffer: Arc<Mutex<(Vec<f32>, u32, u16)>>,
    rms_bits: Arc<AtomicU32>,
}

static SYS_AUDIO_SINK: std::sync::OnceLock<Mutex<Option<SystemAudioSink>>> =
    std::sync::OnceLock::new();

#[cfg_attr(target_os = "macos", allow(dead_code))]
fn push_system_audio_samples(
    buffer: &Arc<Mutex<(Vec<f32>, u32, u16)>>,
    rms_bits: &Arc<AtomicU32>,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) {
    if samples.is_empty() {
        return;
    }
    let mut sum_sq = 0.0f64;
    let mut has_non_finite = false;
    for &s in samples {
        let c = sanitize_sample(s);
        if c != s {
            has_non_finite = true;
        }
        sum_sq += (c as f64) * (c as f64);
    }
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    rms_bits.store(rms.to_bits(), Ordering::Relaxed);
    let mut buf = buffer.lock();
    if buf.0.len() < 1_000_000 {
        if has_non_finite {
            buf.0.reserve(samples.len());
            buf.0.extend(samples.iter().copied().map(sanitize_sample));
        } else {
            buf.0.extend_from_slice(samples);
        }
        buf.1 = sample_rate.max(8_000);
        buf.2 = channels.max(1);
    }
}

/// Decodes raw little-endian IEEE 754 `f32` PCM bytes into `out`, ignoring any trailing partial sample.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn decode_f32le_pcm_bytes(bytes: &[u8], out: &mut Vec<f32>) {
    out.clear();
    let sample_count = bytes.len() / 4;
    out.reserve(sample_count);
    for &chunk in bytes.as_chunks::<4>().0 {
        let s = f32::from_le_bytes(chunk);
        out.push(if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 });
    }
}

#[cfg(target_os = "windows")]
fn start_windows_wasapi_loopback(
    buffer: Arc<Mutex<(Vec<f32>, u32, u16)>>,
    rms_bits: Arc<AtomicU32>,
    alive: Arc<AtomicBool>,
) -> Result<cpal::Stream> {
    let host = cpal::default_host();
    let device = host.default_output_device().ok_or_else(|| {
        anyhow!("No default Windows audio output device found for WASAPI loopback")
    })?;
    let supported = device
        .default_output_config()
        .context("failed to query default Windows output audio format")?;
    let sample_format = supported.sample_format();
    let sample_rate = supported.sample_rate().0;
    let channels = supported.channels();
    let config: cpal::StreamConfig = supported.into();

    let err_alive = alive.clone();
    let err_fn = move |err| {
        tracing::warn!(error = %err, "WASAPI loopback stream error");
        err_alive.store(false, Ordering::Relaxed);
    };

    // On WASAPI, building an input stream on a render (output) device enables AUDCLNT_STREAMFLAGS_LOOPBACK.
    let stream = match sample_format {
        cpal::SampleFormat::F32 => {
            let b = buffer.clone();
            let r = rms_bits.clone();
            device.build_input_stream(
                &config,
                move |data: &[f32], _| push_system_audio_samples(&b, &r, data, sample_rate, channels),
                err_fn,
                None,
            )?
        }
        cpal::SampleFormat::I16 => {
            let b = buffer.clone();
            let r = rms_bits.clone();
            let mut scratch = Vec::<f32>::with_capacity(2048);
            device.build_input_stream(
                &config,
                move |data: &[i16], _| {
                    scratch.clear();
                    scratch.extend(data.iter().map(|&s| s as f32 / i16::MAX as f32));
                    push_system_audio_samples(&b, &r, &scratch, sample_rate, channels);
                },
                err_fn,
                None,
            )?
        }
        cpal::SampleFormat::U16 => {
            let b = buffer.clone();
            let r = rms_bits.clone();
            let mut scratch = Vec::<f32>::with_capacity(2048);
            device.build_input_stream(
                &config,
                move |data: &[u16], _| {
                    scratch.clear();
                    scratch.extend(data.iter().map(|&s| (s as f32 / u16::MAX as f32) * 2.0 - 1.0));
                    push_system_audio_samples(&b, &r, &scratch, sample_rate, channels);
                },
                err_fn,
                None,
            )?
        }
        other => {
            return Err(anyhow!(
                "Unsupported WASAPI loopback sample format: {other:?}"
            ));
        }
    };

    alive.store(true, Ordering::Relaxed);
    stream.play().context("failed to start WASAPI loopback stream")?;
    Ok(stream)
}

#[cfg(target_os = "linux")]
struct LinuxSystemAudioCapture {
    stop: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    child: Option<std::process::Child>,
    reader: Option<std::thread::JoinHandle<()>>,
    cpal_stop_tx: Option<std::sync::mpsc::Sender<()>>,
}

#[cfg(target_os = "linux")]
impl LinuxSystemAudioCapture {
    fn start(
        buffer: Arc<Mutex<(Vec<f32>, u32, u16)>>,
        rms_bits: Arc<AtomicU32>,
    ) -> Result<Self> {
        use std::io::Read;
        use std::process::{Command, Stdio};

        let stop = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(AtomicBool::new(true));

        // 1. Prefer `parec` against `@DEFAULT_MONITOR@` — works natively on both PipeWire
        //    (via pipewire-pulse) and PulseAudio across modern Linux distributions.
        if let Ok(mut child) = Command::new("parec")
            .args([
                "-d",
                "@DEFAULT_MONITOR@",
                "--format=float32le",
                "--rate=48000",
                "--channels=2",
                "--raw",
                "--latency-msec=30",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(mut stdout) = child.stdout.take() {
                let stop_flag = stop.clone();
                let alive_flag = alive.clone();
                let reader = std::thread::Builder::new()
                    .name("hud-linux-loopback".to_string())
                    .spawn(move || {
                        // 30ms of 48kHz stereo f32le = 11520 bytes (multiple of 8 bytes/frame).
                        let mut raw = vec![0u8; 11_520];
                        let mut carry = Vec::<u8>::with_capacity(8);
                        let mut samples = Vec::<f32>::with_capacity(2880);
                        while !stop_flag.load(Ordering::Relaxed) {
                            match stdout.read(&mut raw) {
                                Ok(0) => break,
                                Ok(n) => {
                                    let slice = if carry.is_empty() {
                                        let aligned = (n / 8) * 8;
                                        if aligned < n {
                                            carry.extend_from_slice(&raw[aligned..n]);
                                        }
                                        &raw[..aligned]
                                    } else {
                                        carry.extend_from_slice(&raw[..n]);
                                        let aligned = (carry.len() / 8) * 8;
                                        decode_f32le_pcm_bytes(&carry[..aligned], &mut samples);
                                        push_system_audio_samples(
                                            &buffer, &rms_bits, &samples, 48_000, 2,
                                        );
                                        carry.drain(..aligned);
                                        continue;
                                    };
                                    if !slice.is_empty() {
                                        decode_f32le_pcm_bytes(slice, &mut samples);
                                        push_system_audio_samples(
                                            &buffer, &rms_bits, &samples, 48_000, 2,
                                        );
                                    }
                                }
                                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                                Err(_) => break,
                            }
                        }
                        alive_flag.store(false, Ordering::Relaxed);
                    })
                    .context("failed to spawn Linux loopback reader thread")?;

                return Ok(Self {
                    stop,
                    alive,
                    child: Some(child),
                    reader: Some(reader),
                    cpal_stop_tx: None,
                });
            } else {
                let _ = child.kill();
                let _ = child.wait();
            }
        }

        // 2. Fallback: look for a PipeWire/PulseAudio monitor or ALSA loopback input device via cpal.
        // Keep `cpal::Stream` (which is `!Send` on Linux) owned strictly by its dedicated worker thread.
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<bool>(1);
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let thread_alive = alive.clone();
        let thread_buf = buffer;
        let thread_rms = rms_bits;
        if let Ok(handle) = std::thread::Builder::new()
            .name("hud-linux-cpal-loopback".to_string())
            .spawn(move || {
                let host = cpal::default_host();
                let mut started_stream: Option<cpal::Stream> = None;
                if let Ok(devices) = host.input_devices() {
                    for device in devices {
                        let name = device.name().unwrap_or_default().to_ascii_lowercase();
                        if !(name.contains("monitor") || name.contains("loopback")) {
                            continue;
                        }
                        let Ok(supported) = device.default_input_config() else {
                            continue;
                        };
                        let sample_format = supported.sample_format();
                        let sample_rate = supported.sample_rate().0;
                        let channels = supported.channels();
                        let config: cpal::StreamConfig = supported.into();
                        let err_alive = thread_alive.clone();
                        let err_fn = move |err| {
                            tracing::warn!(error = %err, "Linux monitor cpal stream error");
                            err_alive.store(false, Ordering::Relaxed);
                        };
                        let stream_res = match sample_format {
                            cpal::SampleFormat::F32 => {
                                let b = thread_buf.clone();
                                let r = thread_rms.clone();
                                device.build_input_stream(
                                    &config,
                                    move |data: &[f32], _| {
                                        push_system_audio_samples(&b, &r, data, sample_rate, channels)
                                    },
                                    err_fn,
                                    None,
                                )
                            }
                            cpal::SampleFormat::I16 => {
                                let b = thread_buf.clone();
                                let r = thread_rms.clone();
                                let mut scratch = Vec::<f32>::with_capacity(2048);
                                device.build_input_stream(
                                    &config,
                                    move |data: &[i16], _| {
                                        scratch.clear();
                                        scratch.extend(
                                            data.iter().map(|&s| s as f32 / i16::MAX as f32),
                                        );
                                        push_system_audio_samples(
                                            &b,
                                            &r,
                                            &scratch,
                                            sample_rate,
                                            channels,
                                        );
                                    },
                                    err_fn,
                                    None,
                                )
                            }
                            _ => continue,
                        };
                        if let Ok(stream) = stream_res {
                            if stream.play().is_ok() {
                                started_stream = Some(stream);
                                break;
                            }
                        }
                    }
                }
                if let Some(_stream) = started_stream {
                    let _ = ready_tx.send(true);
                    let _ = stop_rx.recv();
                } else {
                    thread_alive.store(false, Ordering::Relaxed);
                    let _ = ready_tx.send(false);
                }
            })
        {
            if ready_rx.recv().unwrap_or(false) {
                return Ok(Self {
                    stop,
                    alive,
                    child: None,
                    reader: Some(handle),
                    cpal_stop_tx: Some(stop_tx),
                });
            }
            let _ = handle.join();
        }

        Err(anyhow!(
            "Linux system audio capture requires `parec` (pipewire-pulse or pulseaudio-utils) or a monitor input device"
        ))
    }

    fn is_running(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }

    fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(tx) = self.cpal_stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

#[cfg(target_os = "macos")]
extern "C" fn sys_audio_pcm_trampoline(
    samples: *const f32,
    count: usize,
    sample_rate: u32,
    channels: u16,
    _ctx: *mut std::ffi::c_void,
) {
    if samples.is_null() || count == 0 {
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts(samples, count) };
    let mut sum_sq = 0.0f64;
    let mut has_non_finite = false;
    for &s in slice {
        let c = sanitize_sample(s);
        if c != s {
            has_non_finite = true;
        }
        sum_sq += (c as f64) * (c as f64);
    }
    let rms = (sum_sq / count as f64).sqrt() as f32;

    if let Some(cell) = SYS_AUDIO_SINK.get() {
        let guard = cell.lock();
        if let Some(sink) = guard.as_ref() {
            sink.rms_bits.store(rms.to_bits(), Ordering::Relaxed);
            let mut buf = sink.buffer.lock();
            if buf.0.len() < 1_000_000 {
                if has_non_finite {
                    buf.0.reserve(count);
                    buf.0.extend(slice.iter().copied().map(sanitize_sample));
                } else {
                    buf.0.extend_from_slice(slice);
                }
                buf.1 = sample_rate.max(8_000);
                buf.2 = channels.max(1);
            }
        }
    }
}

/// Live health & recovery status of the system-audio capture stream.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SystemAudioStatus {
    pub active: bool,
    pub reconnecting: Option<(u32, u32)>,
    pub last_error: Option<String>,
}

/// Pluggable OS loopback backend so `sys_audio_thread_loop` supports deterministic fault-injection
/// testing (unexpected disconnects, backoff retries, recovery, and permanent failures).
trait SystemAudioLoopbackBackend {
    fn start(
        &mut self,
        buffer: Arc<Mutex<(Vec<f32>, u32, u16)>>,
        rms_bits: Arc<AtomicU32>,
    ) -> Result<()>;
    fn stop(&mut self);
    fn is_running(&self) -> bool;
    fn last_error(&self) -> Option<String>;
}

#[derive(Default)]
struct OsSystemAudioBackend {
    #[cfg(target_os = "windows")]
    win_loopback: Option<(cpal::Stream, Arc<AtomicBool>)>,
    #[cfg(target_os = "linux")]
    linux_loopback: Option<LinuxSystemAudioCapture>,
}

impl SystemAudioLoopbackBackend for OsSystemAudioBackend {
    fn start(
        &mut self,
        buffer: Arc<Mutex<(Vec<f32>, u32, u16)>>,
        rms_bits: Arc<AtomicU32>,
    ) -> Result<()> {
        let sink_cell = SYS_AUDIO_SINK.get_or_init(|| Mutex::new(None));
        *sink_cell.lock() = Some(SystemAudioSink {
            buffer: buffer.clone(),
            rms_bits: rms_bits.clone(),
        });

        #[cfg(target_os = "macos")]
        let res = unsafe {
            crate::macos_ffi::macos_system_audio_start(
                sys_audio_pcm_trampoline,
                std::ptr::null_mut(),
            )
        };
        #[cfg(target_os = "windows")]
        let res: Result<()> = {
            let alive = Arc::new(AtomicBool::new(true));
            match start_windows_wasapi_loopback(buffer, rms_bits, alive.clone()) {
                Ok(stream) => {
                    self.win_loopback = Some((stream, alive));
                    Ok(())
                }
                Err(err) => Err(err),
            }
        };
        #[cfg(target_os = "linux")]
        let res: Result<()> = match LinuxSystemAudioCapture::start(buffer, rms_bits) {
            Ok(cap) => {
                self.linux_loopback = Some(cap);
                Ok(())
            }
            Err(err) => Err(err),
        };
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        let res: Result<()> = Err(anyhow!(
            "System audio capture is supported on macOS, Windows (WASAPI), and Linux (PipeWire/PulseAudio)"
        ));

        if res.is_err() {
            *sink_cell.lock() = None;
        }
        res
    }

    fn stop(&mut self) {
        #[cfg(target_os = "macos")]
        crate::macos_ffi::macos_system_audio_stop();
        #[cfg(target_os = "windows")]
        {
            self.win_loopback.take();
        }
        #[cfg(target_os = "linux")]
        if let Some(mut cap) = self.linux_loopback.take() {
            cap.stop();
        }
        if let Some(cell) = SYS_AUDIO_SINK.get() {
            *cell.lock() = None;
        }
    }

    fn is_running(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            crate::macos_ffi::macos_system_audio_is_running()
        }
        #[cfg(target_os = "windows")]
        {
            self.win_loopback
                .as_ref()
                .map(|(_, alive)| alive.load(Ordering::Relaxed))
                .unwrap_or(false)
        }
        #[cfg(target_os = "linux")]
        {
            self.linux_loopback
                .as_ref()
                .map(|cap| cap.is_running())
                .unwrap_or(false)
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        {
            false
        }
    }

    fn last_error(&self) -> Option<String> {
        #[cfg(target_os = "macos")]
        {
            crate::macos_ffi::macos_system_audio_last_error()
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }
}

const SYS_AUDIO_RING_CAPACITY_SAMPLES: usize = TARGET_SAMPLE_RATE as usize * 60;

enum SysAudioCmd {
    Start(mpsc::Sender<Result<()>>),
    Stop(mpsc::Sender<()>),
    SnapshotSpeechPcm(mpsc::Sender<Result<(u64, Vec<f32>)>>),
    SnapshotRecentPcm(usize, mpsc::Sender<Result<Vec<f32>>>),
}

/// Thread-safe handle to native system/call audio capture (ScreenCaptureKit on macOS 13+).
#[derive(Clone)]
pub struct SystemAudioHandle {
    tx: mpsc::Sender<SysAudioCmd>,
    active: Arc<AtomicBool>,
    rms_bits: Arc<AtomicU32>,
    speech_progress_packed: Arc<AtomicU64>,
    status: Arc<Mutex<SystemAudioStatus>>,
    seg_pcm_tx: tokio::sync::broadcast::Sender<(u64, Vec<f32>)>,
}

impl SystemAudioHandle {
    pub fn spawn() -> Self {
        Self::spawn_with_backend_factory(
            || Box::new(OsSystemAudioBackend::default()),
            StreamRecoveryPolicy::default(),
            true,
            10,
        )
    }

    #[cfg(test)]
    fn spawn_with_backend(
        backend: Box<dyn SystemAudioLoopbackBackend + Send>,
        recovery: StreamRecoveryPolicy,
        silero_gate: bool,
        max_chunk_secs: usize,
    ) -> Self {
        Self::spawn_with_backend_factory(move || backend, recovery, silero_gate, max_chunk_secs)
    }

    fn spawn_with_backend_factory<F>(
        make_backend: F,
        recovery: StreamRecoveryPolicy,
        silero_gate: bool,
        max_chunk_secs: usize,
    ) -> Self
    where
        F: FnOnce() -> Box<dyn SystemAudioLoopbackBackend> + Send + 'static,
    {
        let (tx, rx) = mpsc::channel::<SysAudioCmd>();
        let active = Arc::new(AtomicBool::new(false));
        let rms_bits = Arc::new(AtomicU32::new(0.0f32.to_bits()));
        let speech_progress_packed = Arc::new(AtomicU64::new(pack_speech_progress(1, 0)));
        let status = Arc::new(Mutex::new(SystemAudioStatus::default()));
        let (seg_pcm_tx, _) = tokio::sync::broadcast::channel::<(u64, Vec<f32>)>(48);

        let active_ref = active.clone();
        let rms_ref = rms_bits.clone();
        let speech_progress_ref = speech_progress_packed.clone();
        let status_ref = status.clone();
        let seg_pcm_sender = seg_pcm_tx.clone();

        std::thread::Builder::new()
            .name("hud-sys-audio".to_string())
            .spawn(move || {
                let backend = make_backend();
                sys_audio_thread_loop(
                    rx,
                    active_ref,
                    rms_ref,
                    speech_progress_ref,
                    status_ref,
                    seg_pcm_sender,
                    backend,
                    recovery,
                    silero_gate,
                    max_chunk_secs,
                );
            })
            .expect("failed to spawn system audio thread");

        Self {
            tx,
            active,
            rms_bits,
            speech_progress_packed,
            status,
            seg_pcm_tx,
        }
    }

    /// Tear-free lock-free read of `(speech_epoch, active_16k_sample_count)` for zero-cost interim polling.
    pub fn speech_progress(&self) -> (u64, usize) {
        unpack_speech_progress(self.speech_progress_packed.load(Ordering::Relaxed))
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub fn status(&self) -> SystemAudioStatus {
        self.status.lock().clone()
    }

    pub fn current_level(&self) -> f32 {
        f32::from_bits(self.rms_bits.load(Ordering::Relaxed))
    }

    /// Subscribe to finalized call audio chunks as `(epoch, pcm_16k_mono)` (zero WAV overhead).
    pub fn subscribe_pcm_segments(&self) -> tokio::sync::broadcast::Receiver<(u64, Vec<f32>)> {
        self.seg_pcm_tx.subscribe()
    }

    /// Non-destructive live snapshot of in-progress call speech as `(epoch, pcm_16k_mono)` for
    /// ultra-low-latency streaming captions while the remote speaker is still talking.
    pub fn snapshot_speech_pcm_16khz(&self) -> Result<(u64, Vec<f32>)> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(SysAudioCmd::SnapshotSpeechPcm(reply_tx))
            .map_err(|_| anyhow!("system audio thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .map_err(|_| anyhow!("timed out snapshotting live call audio"))?
    }

    /// Non-destructive snapshot of up to `max_samples` (clamped to 60s @ 16 kHz mono) from the
    /// rolling system-audio ring buffer for Record-mode mishear bug reports.
    pub fn snapshot_recent_pcm_16khz(&self, max_samples: usize) -> Result<Vec<f32>> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(SysAudioCmd::SnapshotRecentPcm(max_samples, reply_tx))
            .map_err(|_| anyhow!("system audio thread stopped"))?;
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .map_err(|_| anyhow!("timed out snapshotting recent system audio"))?
    }

    pub fn start(&self) -> Result<()> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(SysAudioCmd::Start(reply_tx))
            .map_err(|_| anyhow!("system audio thread stopped"))?;
        // Allow up to 30s because the very first CoreAudio Process Tap call on macOS 14.2+
        // synchronously displays the OS "System Audio Recording" permission prompt until clicked.
        reply_rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .map_err(|_| anyhow!("timed out starting system audio capture"))?
    }

    pub fn stop(&self) {
        self.stop_with_timeout(std::time::Duration::from_secs(4));
    }

    pub fn stop_with_timeout(&self, timeout: std::time::Duration) {
        let (reply_tx, reply_rx) = mpsc::channel();
        if self.tx.send(SysAudioCmd::Stop(reply_tx)).is_ok() && !timeout.is_zero() {
            let _ = reply_rx.recv_timeout(timeout);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sys_audio_thread_loop(
    rx: mpsc::Receiver<SysAudioCmd>,
    active: Arc<AtomicBool>,
    rms_bits: Arc<AtomicU32>,
    speech_progress_packed: Arc<AtomicU64>,
    status: Arc<Mutex<SystemAudioStatus>>,
    seg_pcm_tx: tokio::sync::broadcast::Sender<(u64, Vec<f32>)>,
    mut backend: Box<dyn SystemAudioLoopbackBackend>,
    mut recovery: StreamRecoveryPolicy,
    silero_gate: bool,
    max_chunk_secs: usize,
) {
    let buffer: Arc<Mutex<(Vec<f32>, u32, u16)>> = Arc::new(Mutex::new((
        Vec::with_capacity(16_384),
        TARGET_SAMPLE_RATE,
        1,
    )));
    let mut drain_scratch: Vec<f32> = Vec::with_capacity(16_384);
    let mut chunker = RecordAudioChunker::new(0.0035, max_chunk_secs);
    let mut recent_ring = DevAudioRing::new(SYS_AUDIO_RING_CAPACITY_SAMPLES);
    let mut desired_running = false;
    let mut running = false;
    let mut retry_at: Option<std::time::Instant> = None;
    let mut epoch: u64 = 1;
    let mut chunk_16k: Vec<f32> = Vec::with_capacity(2048);
    let sys_tick = std::time::Duration::from_millis(35);
    let mut next_tick = std::time::Instant::now() + sys_tick;
    let boot_instant = std::time::Instant::now();

    let emit_segment = |mut pcm_16k: Vec<f32>,
                        epoch: &mut u64,
                        seg_pcm_tx: &tokio::sync::broadcast::Sender<(u64, Vec<f32>)>| {
        let emit_epoch = *epoch;
        *epoch = next_epoch(*epoch);
        apply_gentle_gain_boost(&mut pcm_16k);
        if silero_gate && !passes_silero_record_gate(&pcm_16k) {
            return;
        }
        let _ = seg_pcm_tx.send((emit_epoch, pcm_16k));
    };

    loop {
        let active_samples = if running {
            chunker.active_samples()
        } else {
            0
        };
        speech_progress_packed.store(
            pack_speech_progress(epoch, active_samples),
            Ordering::Relaxed,
        );

        let cmd_res = if running || retry_at.is_some() {
            let deadline = if let Some(r_at) = retry_at {
                r_at.min(next_tick)
            } else {
                next_tick
            };
            let wait = deadline.saturating_duration_since(std::time::Instant::now());
            rx.recv_timeout(wait)
        } else {
            rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
        };

        match cmd_res {
            Ok(SysAudioCmd::Start(reply_tx)) => {
                if running {
                    let _ = reply_tx.send(Ok(()));
                    continue;
                }
                chunker.reset();
                recent_ring.set_enabled(true);
                recent_ring.clear();
                recovery.reset();
                retry_at = None;
                epoch = next_epoch(epoch);
                buffer.lock().0.clear();
                rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);

                match backend.start(buffer.clone(), rms_bits.clone()) {
                    Ok(()) => {
                        // Publish active/status BEFORE replying so callers immediately observing
                        // `handle.is_active()` or `handle.status()` after `start()` never race.
                        desired_running = true;
                        running = true;
                        next_tick = std::time::Instant::now() + sys_tick;
                        active.store(true, Ordering::Release);
                        *status.lock() = SystemAudioStatus {
                            active: true,
                            reconnecting: None,
                            last_error: None,
                        };
                        if reply_tx.send(Ok(())).is_err() {
                            // Caller timed out waiting for start; stop immediately so stream doesn't leak.
                            backend.stop();
                            desired_running = false;
                            running = false;
                            active.store(false, Ordering::Release);
                            rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                            *status.lock() = SystemAudioStatus::default();
                        }
                    }
                    Err(err) => {
                        desired_running = false;
                        running = false;
                        active.store(false, Ordering::Relaxed);
                        rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                        *status.lock() = SystemAudioStatus {
                            active: false,
                            reconnecting: None,
                            last_error: Some(err.to_string()),
                        };
                        let _ = reply_tx.send(Err(err));
                    }
                }
            }
            Ok(SysAudioCmd::Stop(reply_tx)) => {
                desired_running = false;
                retry_at = None;
                recovery.reset();
                if running {
                    backend.stop();
                    drain_scratch.clear();
                    let (sr, ch) = {
                        let mut guard = buffer.lock();
                        std::mem::swap(&mut guard.0, &mut drain_scratch);
                        (guard.1, guard.2)
                    };
                    if !drain_scratch.is_empty() {
                        chunk_16k.clear();
                        resample_chunk_into_mono_16khz(&drain_scratch, sr, ch, &mut chunk_16k);
                        recent_ring.push_f32(&chunk_16k);
                        if chunker.is_capturing() {
                            chunker.append_tail_if_capturing(&chunk_16k);
                        }
                    }
                    if let Some(pcm_16k) = chunker.drain_remaining(TARGET_SAMPLE_RATE, 1) {
                        emit_segment(pcm_16k, &mut epoch, &seg_pcm_tx);
                    } else {
                        epoch = next_epoch(epoch);
                    }
                    running = false;
                } else {
                    chunker.reset();
                }
                active.store(false, Ordering::Release);
                rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                *status.lock() = SystemAudioStatus::default();
                let _ = reply_tx.send(());
            }
            Ok(SysAudioCmd::SnapshotSpeechPcm(reply_tx)) => {
                if !running || !chunker.is_capturing() {
                    let _ = reply_tx.send(Ok((epoch, Vec::new())));
                    continue;
                }
                let mut boosted = chunker.snapshot_speech();
                if boosted.is_empty() {
                    let _ = reply_tx.send(Ok((epoch, Vec::new())));
                    continue;
                }
                apply_gentle_gain_boost(&mut boosted);
                let _ = reply_tx.send(Ok((epoch, boosted)));
            }
            Ok(SysAudioCmd::SnapshotRecentPcm(max_samples, reply_tx)) => {
                let pcm = if recent_ring.is_enabled() && recent_ring.len() > 0 {
                    recent_ring.snapshot_tail_f32(max_samples)
                } else {
                    Vec::new()
                };
                let _ = reply_tx.send(Ok(pcm));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let now = std::time::Instant::now();
                let now_ms = boot_instant.elapsed().as_millis() as u64;
                next_tick = now + sys_tick;

                // Handle scheduled auto-reconnect attempts when the OS stream dropped mid-recording.
                if !running {
                    if desired_running {
                        if let Some(target) = retry_at {
                            if now >= target {
                                retry_at = None;
                                buffer.lock().0.clear();
                                match backend.start(buffer.clone(), rms_bits.clone()) {
                                    Ok(()) => {
                                        tracing::info!("system audio stream auto-reconnected");
                                        running = true;
                                        active.store(true, Ordering::Relaxed);
                                        recovery.on_recovered(now_ms);
                                        *status.lock() = SystemAudioStatus {
                                            active: true,
                                            reconnecting: None,
                                            last_error: None,
                                        };
                                    }
                                    Err(err) => {
                                        let err_msg = err.to_string();
                                        tracing::warn!(%err, "system audio reconnect attempt failed");
                                        match recovery.on_unexpected_drop(now_ms) {
                                            RecoveryAction::RetryAfter {
                                                delay_ms,
                                                attempt,
                                                max_attempts,
                                            } => {
                                                retry_at = Some(
                                                    now + std::time::Duration::from_millis(delay_ms),
                                                );
                                                *status.lock() = SystemAudioStatus {
                                                    active: false,
                                                    reconnecting: Some((attempt, max_attempts)),
                                                    last_error: Some(err_msg),
                                                };
                                            }
                                            RecoveryAction::Exhausted { attempts } => {
                                                tracing::error!(
                                                    attempts,
                                                    %err_msg,
                                                    "system audio recovery exhausted"
                                                );
                                                desired_running = false;
                                                *status.lock() = SystemAudioStatus {
                                                    active: false,
                                                    reconnecting: None,
                                                    last_error: Some(err_msg),
                                                };
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }

                if !backend.is_running() {
                    let drop_reason = backend
                        .last_error()
                        .unwrap_or_else(|| "system audio stream stopped unexpectedly".to_string());
                    tracing::warn!(reason = %drop_reason, "system audio stream dropped unexpectedly");

                    // Flush any in-progress speech BEFORE tearing down & reconnecting so the
                    // speaker's current sentence is preserved!
                    drain_scratch.clear();
                    let (sr, ch) = {
                        let mut guard = buffer.lock();
                        std::mem::swap(&mut guard.0, &mut drain_scratch);
                        (guard.1, guard.2)
                    };
                    if !drain_scratch.is_empty() {
                        chunk_16k.clear();
                        resample_chunk_into_mono_16khz(&drain_scratch, sr, ch, &mut chunk_16k);
                        recent_ring.push_f32(&chunk_16k);
                        if chunker.is_capturing() {
                            chunker.append_tail_if_capturing(&chunk_16k);
                        }
                    }
                    if let Some(pcm_16k) = chunker.drain_remaining(TARGET_SAMPLE_RATE, 1) {
                        emit_segment(pcm_16k, &mut epoch, &seg_pcm_tx);
                    } else {
                        epoch = next_epoch(epoch);
                    }
                    backend.stop();
                    running = false;
                    active.store(false, Ordering::Relaxed);
                    rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);

                    match recovery.on_unexpected_drop(now_ms) {
                        RecoveryAction::RetryAfter {
                            delay_ms,
                            attempt,
                            max_attempts,
                        } => {
                            tracing::info!(
                                attempt,
                                max_attempts,
                                delay_ms,
                                "scheduling system audio auto-reconnect"
                            );
                            retry_at = Some(now + std::time::Duration::from_millis(delay_ms));
                            *status.lock() = SystemAudioStatus {
                                active: false,
                                reconnecting: Some((attempt, max_attempts)),
                                last_error: Some(drop_reason),
                            };
                        }
                        RecoveryAction::Exhausted { attempts } => {
                            tracing::error!(
                                attempts,
                                reason = %drop_reason,
                                "system audio recovery exhausted"
                            );
                            desired_running = false;
                            *status.lock() = SystemAudioStatus {
                                active: false,
                                reconnecting: None,
                                last_error: Some(drop_reason),
                            };
                        }
                    }
                    continue;
                }

                recovery.on_healthy_tick(now_ms);

                drain_scratch.clear();
                let (sr, ch) = {
                    let mut guard = buffer.lock();
                    let sr = guard.1;
                    let ch = guard.2;
                    let ch_usize = ch.max(1) as usize;
                    let align = if sr == 48_000 { ch_usize * 3 } else { ch_usize };
                    let aligned = (guard.0.len() / align) * align;
                    if aligned > 0 {
                        if aligned == guard.0.len() {
                            std::mem::swap(&mut guard.0, &mut drain_scratch);
                        } else {
                            drain_scratch.extend_from_slice(&guard.0[..aligned]);
                            guard.0.drain(0..aligned);
                        }
                    }
                    (sr, ch)
                };
                if drain_scratch.is_empty() {
                    // Decay meter toward 0 when silent
                    let prev = f32::from_bits(rms_bits.load(Ordering::Relaxed));
                    if prev > 0.0005 {
                        rms_bits.store((prev * 0.6).to_bits(), Ordering::Relaxed);
                    }
                    continue;
                }
                chunk_16k.clear();
                resample_chunk_into_mono_16khz(&drain_scratch, sr, ch, &mut chunk_16k);
                if chunk_16k.is_empty() {
                    continue;
                }
                recent_ring.push_f32(&chunk_16k);
                // Compute RMS over the full ~35ms resampled chunk so brief syllables aren't missed.
                let rms = compute_rms(&chunk_16k);
                let was_capturing = chunker.is_capturing();
                let emitted = chunker.push(&chunk_16k, rms, TARGET_SAMPLE_RATE, 1);
                let now_capturing = chunker.is_capturing();
                if should_advance_vad_epoch_after_push(
                    emitted.is_some(),
                    was_capturing,
                    now_capturing,
                ) {
                    if let Some(pcm_16k) = emitted {
                        emit_segment(pcm_16k, &mut epoch, &seg_pcm_tx);
                    } else {
                        epoch = next_epoch(epoch);
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if running {
                    backend.stop();
                }
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_wav_16khz_from_stereo_48khz() {
        // 4800 stereo frames = 9600 samples = 0.1s -> 1600 mono 16kHz samples
        let samples = vec![0.25f32; 9600];
        let wav = encode_pcm_to_wav_16khz(&samples, 48_000, 2).expect("wav encoding");
        assert!(wav.len() > 44);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");

        // Base64 loopback helper caps trailing audio to `max_secs` and produces valid RIFF/WAVE.
        let long_pcm = vec![0.1f32; 16_000 * 5];
        let b64 = encode_pcm_16khz_to_wav_base64(&long_pcm, 2).expect("base64 wav");
        use base64::Engine as _;
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .expect("valid base64");
        assert_eq!(&decoded[0..4], b"RIFF");
        assert_eq!(&decoded[8..12], b"WAVE");
        assert_eq!(decoded.len(), 44 + 16_000 * 2 * 2);
    }

    #[test]
    fn system_audio_chunker_reset_clears_vad_state() {
        let mut chunker = RecordAudioChunker::new(0.02, 3);
        let half_sec = vec![0.1f32; 8_000];
        // Enter speaking state
        assert!(chunker.push(&half_sec, 0.05, 16_000, 1).is_none());
        assert!(chunker.push(&half_sec, 0.05, 16_000, 1).is_none());
        assert!(chunker.is_capturing());
        // Reset mid-utterance (e.g. Call Mode stop/restart)
        chunker.reset();
        assert!(!chunker.is_capturing());
        // Next speech must cleanly trigger SpeechStart again
        assert!(chunker.push(&half_sec, 0.05, 16_000, 1).is_none());
        assert!(chunker.push(&half_sec, 0.05, 16_000, 1).is_none());
        assert!(chunker.is_capturing());
    }

    #[test]
    fn system_audio_chunker_flushes_continuous_speech() {
        let mut chunker = RecordAudioChunker::new(0.02, 3);
        let one_sec = vec![0.1f32; 16_000];
        // 2 frames to trigger SpeechStart (each 1s)
        assert!(chunker.push(&one_sec, 0.05, 16_000, 1).is_none()); // preroll ~0.7s
        assert!(chunker.push(&one_sec, 0.05, 16_000, 1).is_none()); // SpeechStart (1.7s buffered)
        assert!(chunker.push(&one_sec, 0.05, 16_000, 1).is_none()); // ~2.7s
        let flushed = chunker.push(&one_sec, 0.05, 16_000, 1); // >= 3.0s -> rolling flush + 0.85s overlap retained!
        assert!(flushed.is_some());
        assert!(flushed.unwrap().len() >= 48_000);
        // Verify overlap tail was retained in speech_buf (~0.85s = 13,600 samples)
        assert!(chunker.active_samples() >= 12_000);
    }

    #[test]
    fn dedups_overlapping_words_across_chunks() {
        assert_eq!(
            dedup_overlap_prefix(
                "we should scale the database horizontally",
                "database horizontally using read replicas"
            ),
            "using read replicas"
        );
        assert_eq!(
            dedup_overlap_prefix("Hello, how are you?", "Are you ready to start?"),
            "ready to start?"
        );
        assert_eq!(
            dedup_overlap_prefix("completely different", "next sentence here"),
            "next sentence here"
        );
        // Leading punctuation-only tokens ("...", "—") must not defeat overlap deduplication.
        assert_eq!(
            dedup_overlap_prefix(
                "we should scale the database horizontally",
                "... database horizontally — using read replicas"
            ),
            "— using read replicas"
        );
        assert_eq!(
            dedup_overlap_prefix("Hello, how are you?", "— are you ready to start?"),
            "ready to start?"
        );
    }

    #[test]
    fn packed_speech_progress_roundtrips_without_tearing() {
        let packed = pack_speech_progress(42, 64_000);
        assert_eq!(unpack_speech_progress(packed), (42, 64_000));
        let wrapped = next_epoch(u32::MAX as u64);
        assert_eq!(wrapped, 1);
    }

    #[test]
    fn normalizes_microphone_device_name() {
        assert_eq!(normalize_device_name(None), None);
        assert_eq!(normalize_device_name(Some("   ".to_string())), None);
        assert_eq!(
            normalize_device_name(Some("  AirPods Pro  ".to_string())),
            Some("AirPods Pro".to_string())
        );
    }

    #[test]
    fn system_audio_chunker_clears_preroll_between_utterances() {
        let mut chunker = RecordAudioChunker::new(0.02, 4);
        let first_marker = vec![0.11f32; 4_000];
        let loud = vec![0.5f32; 8_000];
        let quiet = vec![0.001f32; 2_000];

        // Seed preroll with recognizable marker before utterance #1.
        assert!(chunker.push(&first_marker, 0.005, 16_000, 1).is_none());
        // Trigger SpeechStart (2 loud frames)
        assert!(chunker.push(&loud, 0.1, 16_000, 1).is_none());
        assert!(chunker.push(&loud, 0.1, 16_000, 1).is_none());
        assert!(chunker.is_capturing());

        // End utterance #1 (11+ quiet frames)
        let mut ended = None;
        for _ in 0..20 {
            if let Some(seg) = chunker.push(&quiet, 0.001, 16_000, 1) {
                ended = Some(seg);
                break;
            }
        }
        assert!(ended.is_some());
        assert!(!chunker.is_capturing());

        // Immediately start utterance #2: must NOT contain `first_marker` (0.11)!
        let second_loud = vec![0.25f32; 4_000];
        assert!(chunker.push(&second_loud, 0.1, 16_000, 1).is_none());
        assert!(chunker.push(&second_loud, 0.1, 16_000, 1).is_none());
        assert!(chunker.is_capturing());
        assert!(
            chunker
                .snapshot_speech()
                .iter()
                .all(|&s| (s - 0.11).abs() > 0.05),
            "utterance #2 must not splice stale preroll from utterance #1"
        );
    }

    #[test]
    fn fused_stereo_48khz_downsampler_matches_reference() {
        let mut stereo_48k = Vec::with_capacity(6000);
        for i in 0..6000 {
            stereo_48k.push(((i as f32) * 0.013).sin() * 0.8);
        }
        let mut fused = Vec::new();
        resample_chunk_into_mono_16khz(&stereo_48k, 48_000, 2, &mut fused);

        // Reference: downmix pairs to mono, then average every 3 mono samples.
        let mono: Vec<f32> = stereo_48k
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| (p[0] + p[1]) * 0.5)
            .collect();
        let expected: Vec<f32> = mono
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| (c[0] + c[1] + c[2]) / 3.0)
            .collect();

        assert_eq!(fused.len(), expected.len());
        for (a, b) in fused.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "mismatch: {a} vs {b}");
        }
    }

    #[test]
    #[ignore = "requires macOS System Audio Recording (or Screen Recording) permission"]
    fn verifies_macos_system_audio_capture_starts() {
        let handle = SystemAudioHandle::spawn();
        handle
            .start()
            .expect("macOS system audio capture should start");
        assert!(handle.is_active());
        std::thread::sleep(std::time::Duration::from_millis(600));
        assert!(
            handle.is_active(),
            "macOS system audio stream should remain active after 600ms"
        );
        handle.stop();
        assert!(!handle.is_active());
    }

    #[test]
    #[ignore = "release performance benchmark"]
    fn bench_audio_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        // 10s of stereo 48kHz PCM (960,000 f32 samples)
        let stereo_48k: Vec<f32> = (0..960_000)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();

        // 1. Old two-pass downmix+ratio resample vs new fused stereo-48kHz as_chunks::<6>
        let iters = 50u32;
        let t0 = Instant::now();
        let mut sum_old = 0usize;
        for _ in 0..iters {
            let mono: Vec<f32> = stereo_48k
                .chunks(2)
                .map(|f| (f[0] + f[1]) * 0.5)
                .collect();
            let ratio = 48_000.0f64 / 16_000.0f64;
            let out_len = ((mono.len() as f64) / ratio) as usize;
            let mut out = Vec::with_capacity(out_len);
            for i in 0..out_len {
                let start = (i as f64 * ratio).floor() as usize;
                let end = (((i + 1) as f64 * ratio).ceil() as usize).min(mono.len());
                let s: f32 = mono[start..end].iter().copied().sum();
                out.push(s / (end - start).max(1) as f32);
            }
            sum_old += black_box(out.len());
        }
        let old_rs_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        let mut sum_new = 0usize;
        let mut out = Vec::with_capacity(160_000);
        for _ in 0..iters {
            out.clear();
            resample_chunk_into_mono_16khz(&stereo_48k, 48_000, 2, &mut out);
            sum_new += black_box(out.len());
        }
        let new_rs_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "BENCH Resample 10s stereo-48kHz->mono-16kHz: old={old_rs_us:.1}us new={new_rs_us:.1}us speedup={:.1}x (lens={sum_old}/{sum_new})",
            old_rs_us / new_rs_us.max(1e-6)
        );

        // 2. WAV encode 10s 16kHz mono (160,000 samples)
        let pcm_16k = out;
        let t2 = Instant::now();
        let mut wav_bytes = 0usize;
        for _ in 0..iters {
            let wav = encode_pcm_16khz_to_wav(&pcm_16k).unwrap();
            wav_bytes += black_box(wav.len());
        }
        let wav_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("BENCH Direct WAV encode 10s 16kHz mono: {wav_us:.1}us (bytes={wav_bytes})");
    }

    #[test]
    fn decode_f32le_and_push_system_audio_samples_clamps_and_tracks_rms() {
        let mut raw = Vec::new();
        for s in [0.5f32, -0.5f32, 2.5f32, f32::NAN] {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        // Append 2 trailing partial bytes that must be safely ignored.
        raw.extend_from_slice(&[0xAA, 0xBB]);

        let mut decoded = Vec::new();
        decode_f32le_pcm_bytes(&raw, &mut decoded);
        assert_eq!(decoded, vec![0.5, -0.5, 1.0, 0.0]);

        let buffer = Arc::new(Mutex::new((Vec::new(), 48_000, 2)));
        let rms_bits = Arc::new(AtomicU32::new(0));
        push_system_audio_samples(&buffer, &rms_bits, &decoded, 48_000, 2);
        assert_eq!(buffer.lock().0.len(), 4);
        let rms = f32::from_bits(rms_bits.load(Ordering::Relaxed));
        assert!(rms > 0.5 && rms < 0.7, "expected rms ~0.61, got {rms}");
    }

    #[test]
    fn dev_audio_ring_wraps_clamps_and_releases_memory_on_disable() {
        let mut ring = DevAudioRing::new(6);
        assert!(!ring.is_enabled());
        ring.push_f32(&[0.5, -0.5]);
        assert_eq!(ring.len(), 0);
        assert!(ring.snapshot_tail_f32(4).is_empty());

        ring.set_enabled(true);
        assert!(ring.is_enabled());
        ring.push_f32(&[0.1, 0.2, 0.3, 0.4]);
        assert_eq!(ring.len(), 4);
        // Push 4 more samples to wrap past capacity=6 -> keeps [0.3, 0.4, 0.5, -0.5, 1.0, 0.0]
        ring.push_f32(&[0.5, -0.5, 2.5, f32::NAN]);
        assert_eq!(ring.len(), 6);

        let tail = ring.snapshot_tail_f32(4);
        assert_eq!(tail.len(), 4);
        assert!((tail[0] - 0.5).abs() < 0.001);
        assert!((tail[1] + 0.5).abs() < 0.001);
        assert!((tail[2] - 1.0).abs() < 0.001);
        assert!(tail[3].abs() < 0.001);

        let full = ring.snapshot_tail_f32(10);
        assert_eq!(full.len(), 6);
        assert!((full[0] - 0.3).abs() < 0.001);

        ring.set_enabled(false);
        assert!(!ring.is_enabled());
        assert_eq!(ring.len(), 0);
        assert!(ring.snapshot_tail_f32(4).is_empty());
    }

    type SharedSysBuffer = Arc<Mutex<(Vec<f32>, u32, u16)>>;

    struct MockFaultySystemAudioBackend {
        running: Arc<AtomicBool>,
        last_error: Arc<Mutex<Option<String>>>,
        start_calls: Arc<AtomicU32>,
        fail_starts_remaining: Arc<AtomicU32>,
        active_buffer: Arc<Mutex<Option<SharedSysBuffer>>>,
        active_rms: Arc<Mutex<Option<Arc<AtomicU32>>>>,
    }

    impl SystemAudioLoopbackBackend for MockFaultySystemAudioBackend {
        fn start(
            &mut self,
            buffer: Arc<Mutex<(Vec<f32>, u32, u16)>>,
            rms_bits: Arc<AtomicU32>,
        ) -> Result<()> {
            self.start_calls.fetch_add(1, Ordering::SeqCst);
            let rem = self.fail_starts_remaining.load(Ordering::SeqCst);
            if rem > 0 {
                self.fail_starts_remaining.fetch_sub(1, Ordering::SeqCst);
                let msg = self
                    .last_error
                    .lock()
                    .clone()
                    .unwrap_or_else(|| "mock backend temporarily unavailable".to_string());
                return Err(anyhow!("{msg}"));
            }
            *self.active_buffer.lock() = Some(buffer);
            *self.active_rms.lock() = Some(rms_bits);
            self.running.store(true, Ordering::SeqCst);
            Ok(())
        }

        fn stop(&mut self) {
            self.running.store(false, Ordering::SeqCst);
            *self.active_buffer.lock() = None;
            *self.active_rms.lock() = None;
        }

        fn is_running(&self) -> bool {
            self.running.load(Ordering::SeqCst)
        }

        fn last_error(&self) -> Option<String> {
            self.last_error.lock().clone()
        }
    }

    #[test]
    fn system_audio_flushes_in_flight_speech_and_auto_reconnects_after_stream_drop() {
        let running = Arc::new(AtomicBool::new(false));
        let last_error = Arc::new(Mutex::new(None));
        let start_calls = Arc::new(AtomicU32::new(0));
        let fail_starts_remaining = Arc::new(AtomicU32::new(0));
        let active_buffer = Arc::new(Mutex::new(None));
        let active_rms = Arc::new(Mutex::new(None));

        let backend = MockFaultySystemAudioBackend {
            running: running.clone(),
            last_error: last_error.clone(),
            start_calls: start_calls.clone(),
            fail_starts_remaining: fail_starts_remaining.clone(),
            active_buffer: active_buffer.clone(),
            active_rms: active_rms.clone(),
        };

        // Fast backoff for deterministic <0.2s test; disable Silero gate since we inject pure sine tone.
        let handle = SystemAudioHandle::spawn_with_backend(
            Box::new(backend),
            StreamRecoveryPolicy::new(3, 15, 40, 5_000),
            false,
            10,
        );
        let mut rx = handle.subscribe_pcm_segments();
        handle.start().expect("initial start succeeds");
        assert!(handle.is_active());

        // Inject voiced 16kHz mono speech across chunks so the chunker's multi-tick VAD enters capturing state.
        let tone: Vec<f32> = (0..4_800)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin())
            .collect();
        let capture_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while std::time::Instant::now() < capture_deadline && handle.speech_progress().1 < 5_600 {
            let buf = active_buffer.lock().clone().expect("buffer attached");
            let rms = active_rms.lock().clone().expect("rms attached");
            push_system_audio_samples(&buf, &rms, &tone, 16_000, 1);
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        assert!(
            handle.speech_progress().1 >= 5_600,
            "chunker must be capturing before simulated drop"
        );

        // Simulate unexpected OS disconnect (e.g. display unplug / sleep-wake) + 1 transient
        // reconnect failure before the 2nd attempt succeeds!
        *last_error.lock() = Some("Display disconnected (code -3808)".to_string());
        fail_starts_remaining.store(1, Ordering::SeqCst);
        running.store(false, Ordering::SeqCst);

        // 1. In-flight speech MUST be flushed instead of silently dropped!
        let flushed = {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            let mut got = None;
            while std::time::Instant::now() < deadline {
                if let Ok(seg) = rx.try_recv() {
                    got = Some(seg);
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            got
        };
        let (_, flushed_pcm) = flushed.expect("in-flight speech must flush on unexpected drop");
        assert!(flushed_pcm.len() >= 5_600);

        // 2. Stream MUST automatically recover (start_calls == 3: initial + 1 failed retry + 1 ok retry)
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            if handle.is_active() && start_calls.load(Ordering::SeqCst) >= 3 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let st = handle.status();
        assert!(st.active, "expected stream to auto-reconnect, got {st:?}");
        assert!(st.reconnecting.is_none());
        assert_eq!(start_calls.load(Ordering::SeqCst), 3);

        handle.stop();
        assert!(!handle.is_active());
    }

    #[test]
    fn system_audio_exhausted_recovery_surfaces_real_error_reason() {
        let running = Arc::new(AtomicBool::new(false));
        let last_error = Arc::new(Mutex::new(None));
        let start_calls = Arc::new(AtomicU32::new(0));
        let fail_starts_remaining = Arc::new(AtomicU32::new(0));
        let active_buffer = Arc::new(Mutex::new(None));
        let active_rms = Arc::new(Mutex::new(None));

        let backend = MockFaultySystemAudioBackend {
            running: running.clone(),
            last_error: last_error.clone(),
            start_calls: start_calls.clone(),
            fail_starts_remaining: fail_starts_remaining.clone(),
            active_buffer,
            active_rms,
        };

        let handle = SystemAudioHandle::spawn_with_backend(
            Box::new(backend),
            StreamRecoveryPolicy::new(2, 15, 30, 5_000),
            false,
            10,
        );
        handle.start().expect("initial start succeeds");

        // Permanently fail all reconnect attempts with a specific OS error.
        *last_error.lock() = Some("Permission revoked by user (code -3801)".to_string());
        fail_starts_remaining.store(10, Ordering::SeqCst);
        running.store(false, Ordering::SeqCst);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            let st = handle.status();
            if !st.active && st.reconnecting.is_none() && st.last_error.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        let st = handle.status();
        assert!(!st.active);
        assert!(st.reconnecting.is_none());
        assert!(
            st.last_error
                .as_deref()
                .unwrap_or("")
                .contains("Permission revoked by user (code -3801)"),
            "expected real OS error propagated, got {st:?}"
        );
        assert_eq!(start_calls.load(Ordering::SeqCst), 3); // 1 initial + 2 retries
    }

    #[test]
    fn push_samples_and_resampler_handle_nan_inf_and_unaligned_formats() {
        let mic_buf = Arc::new(Mutex::new(Vec::new()));
        let mic_rms = Arc::new(AtomicU32::new(0));
        let poisoned = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3.0, -4.0, 0.5];
        push_samples(&poisoned, &mic_buf, &mic_rms);
        assert_eq!(*mic_buf.lock(), vec![0.0, 0.0, 0.0, 1.0, -1.0, 0.5]);
        let rms = f32::from_bits(mic_rms.load(Ordering::Relaxed));
        assert!(rms.is_finite() && rms > 0.0 && rms <= 1.0, "bad rms: {rms}");

        let sys_buf = Arc::new(Mutex::new((Vec::new(), 48_000, 2)));
        let sys_rms = Arc::new(AtomicU32::new(0));
        push_system_audio_samples(&sys_buf, &sys_rms, &poisoned, 48_000, 2);
        assert_eq!(sys_buf.lock().0, vec![0.0, 0.0, 0.0, 1.0, -1.0, 0.5]);

        // Test resampling across diverse OS audio formats & odd unaligned frame counts (513 frames)
        let mut out = Vec::new();
        for &(sr, ch) in &[
            (44_100u32, 1u16),
            (44_100, 2),
            (48_000, 1),
            (48_000, 2),
            (48_000, 8),
            (96_000, 2),
        ] {
            let frames = 513usize;
            let input: Vec<f32> = (0..frames * ch as usize)
                .map(|i| ((i as f32) * 0.05).sin() * 0.6)
                .collect();
            out.clear();
            resample_chunk_into_mono_16khz(&input, sr, ch, &mut out);
            assert!(!out.is_empty(), "empty resample output for {sr}Hz/{ch}ch");
            assert!(
                out.iter().all(|s| s.is_finite() && *s >= -1.0 && *s <= 1.0),
                "non-finite or out-of-range sample for {sr}Hz/{ch}ch"
            );
        }
    }

    #[test]
    fn system_audio_recent_ring_captures_and_clamps_rolling_pcm() {
        type SharedPcmBuf = Arc<Mutex<(Vec<f32>, u32, u16)>>;
        struct ToneBackend {
            buf: Arc<Mutex<Option<SharedPcmBuf>>>,
            running: Arc<AtomicBool>,
        }
        impl SystemAudioLoopbackBackend for ToneBackend {
            fn start(
                &mut self,
                buffer: Arc<Mutex<(Vec<f32>, u32, u16)>>,
                rms_bits: Arc<AtomicU32>,
            ) -> Result<()> {
                // Push 0.5s of 16kHz mono tone right on start.
                let tone: Vec<f32> = (0..8_000)
                    .map(|i| (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin() * 0.25)
                    .collect();
                push_system_audio_samples(&buffer, &rms_bits, &tone, TARGET_SAMPLE_RATE, 1);
                *self.buf.lock() = Some(buffer);
                self.running.store(true, Ordering::SeqCst);
                Ok(())
            }
            fn stop(&mut self) {
                self.running.store(false, Ordering::SeqCst);
            }
            fn is_running(&self) -> bool {
                self.running.load(Ordering::SeqCst)
            }
            fn last_error(&self) -> Option<String> {
                None
            }
        }

        let handle = SystemAudioHandle::spawn_with_backend(
            Box::new(ToneBackend {
                buf: Arc::new(Mutex::new(None)),
                running: Arc::new(AtomicBool::new(false)),
            }),
            StreamRecoveryPolicy::default(),
            false,
            10,
        );
        handle.start().expect("start backend");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let full = loop {
            let snap = handle
                .snapshot_recent_pcm_16khz(16_000 * 60)
                .expect("snapshot recent pcm");
            if snap.len() == 8_000 || std::time::Instant::now() >= deadline {
                break snap;
            }
            std::thread::sleep(std::time::Duration::from_millis(15));
        };
        assert_eq!(full.len(), 8_000, "expected 0.5s of captured system PCM");

        let clamped = handle
            .snapshot_recent_pcm_16khz(1_600)
            .expect("snapshot clamped pcm");
        assert_eq!(clamped.len(), 1_600, "must clamp to requested max_samples");

        // Audio remains available immediately after stop so post-stop flagging still works.
        handle.stop();
        let post_stop = handle
            .snapshot_recent_pcm_16khz(16_000 * 60)
            .expect("snapshot after stop");
        assert_eq!(post_stop.len(), 8_000);
    }

    #[test]
    fn always_on_wake_rms_gate_rejects_room_chatter_clicks_and_speaker_bleed_but_passes_close_speech()
    {
        // 1. Quiet across-the-room / ambient chatter (~0.005 RMS) is rejected at default 0.025 VAD.
        let room_noise = vec![0.005_f32; 8_000];
        assert!(!check_always_on_wake_rms(&room_noise, 0.025, false));

        // 2. Short 3-frame (~96 ms) grunt/cough/click spike is rejected (needs >= 4 active 32 ms frames).
        let mut click = vec![0.0_f32; 8_000];
        for s in &mut click[1_024..2_560] {
            *s = 0.08;
        }
        assert!(!check_always_on_wake_rms(&click, 0.025, false));

        // 3. Sustained close-mic speech (~0.03 RMS across 6 frames = 192 ms) passes cleanly.
        let mut close_speech = vec![0.0_f32; 8_000];
        for s in &mut close_speech[1_024..4_096] {
            *s = 0.03;
        }
        assert!(check_always_on_wake_rms(&close_speech, 0.025, false));

        // 4. Laptop speaker bleed (~0.013 RMS) passes normal floor marginally, but is rejected
        // when system audio is actively speaking (`system_audio_active = true`).
        let speaker_bleed = vec![0.013_f32; 8_000];
        assert!(check_always_on_wake_rms(&speaker_bleed, 0.025, false));
        assert!(!check_always_on_wake_rms(&speaker_bleed, 0.025, true));
        // Close-mic speech (~0.035 RMS across >= 6 frames) still passes even with video playing.
        let loud_close = vec![0.035_f32; 8_000];
        assert!(check_always_on_wake_rms(&loud_close, 0.025, true));
    }

    #[test]
    fn pre_agc_near_field_gate_blocks_distant_voices_and_bleed_without_hurting_quiet_usb_mics() {
        // 1. Cold start (no tracked floor or speech level yet) passes cleanly.
        assert!(check_always_on_raw_near_field(0.004, None, None, false));

        // 2. Quiet USB/XLR mic (0.0011 room floor, 0.0058 close-mic speech = 5.3x SNR) passes.
        assert!(check_always_on_raw_near_field(
            0.0058,
            Some(0.0011),
            Some(0.0085),
            false
        ));

        // 3. Hot MacBook mic (0.002 floor, 0.055 learned close speech): distant coworker at 0.005
        //    would be AGC-boosted to 0.065, but raw pre-AGC check rejects it (< 0.16 * 0.055).
        assert!(!check_always_on_raw_near_field(
            0.005,
            Some(0.002),
            Some(0.055),
            false
        ));
        // Soft close-mic voice on the same MacBook mic (0.014 = 25% of learned speech) still passes.
        assert!(check_always_on_raw_near_field(
            0.014,
            Some(0.002),
            Some(0.055),
            false
        ));

        // 4. Laptop speaker bleed during YouTube (`system_audio_active = true`, 0.0015 floor,
        //    0.040 learned close speech): 0.008 bleed is rejected (< 0.28 * 0.040), while
        //    close-mic speech (0.025) passes.
        assert!(!check_always_on_raw_near_field(
            0.008,
            Some(0.0015),
            Some(0.040),
            true
        ));
        assert!(check_always_on_raw_near_field(
            0.025,
            Some(0.0015),
            Some(0.040),
            true
        ));

        // 5. Ultra-quiet USB mic (0.00015 floor, 0.020 learned close speech): soft leaned-back
        //    opening syllable (0.0010 raw peak = 6.7x room floor) passes cleanly without being
        //    crushed by either the absolute floor or the hot-mic distance ratio.
        assert!(check_always_on_raw_near_field(
            0.0010,
            Some(0.00015),
            Some(0.020),
            false
        ));
    }

    #[test]
    fn vad_epoch_advances_on_dropped_short_speech_end_as_well_as_emitted_chunks() {
        // Normal speech continuing or pure idle silence does NOT advance the epoch.
        assert!(!should_advance_vad_epoch_after_push(false, false, false));
        assert!(!should_advance_vad_epoch_after_push(false, false, true));
        assert!(!should_advance_vad_epoch_after_push(false, true, true));
        // Emitted full chunk (SpeechEnd or rolling max_chunk split) advances the epoch.
        assert!(should_advance_vad_epoch_after_push(true, true, false));
        assert!(should_advance_vad_epoch_after_push(true, true, true));
        // Short SpeechEnd burst dropped below min_speech_ms (was_capturing -> !now_capturing)
        // MUST also advance the epoch so a blacklisted burst never blocks the next utterance!
        assert!(should_advance_vad_epoch_after_push(false, true, false));
    }

    #[test]
    fn default_input_hot_swap_triggers_only_when_following_system_default_and_idle() {
        assert!(should_hot_swap_default_input(
            None,
            Some("MacBook Pro Microphone"),
            Some("FIFINE Microphone"),
            false
        ));
        // Never hot-swap while busy (recording or mid-speech).
        assert!(!should_hot_swap_default_input(
            None,
            Some("MacBook Pro Microphone"),
            Some("FIFINE Microphone"),
            true
        ));
        // Never hot-swap when user explicitly pinned a microphone in Settings.
        assert!(!should_hot_swap_default_input(
            Some("MacBook Pro Microphone"),
            Some("MacBook Pro Microphone"),
            Some("FIFINE Microphone"),
            false
        ));
        // Same device -> no-op.
        assert!(!should_hot_swap_default_input(
            None,
            Some("MacBook Pro Microphone"),
            Some("MacBook Pro Microphone"),
            false
        ));
    }

    #[test]
    fn live_pcm_snapshot_hpf_cache_survives_watcher_probes_compaction_and_rollover() {
        // Synthesize 3.5s of 16 kHz mic audio (room hum + speech + pause + speech).
        let make_samples = |start: usize, len: usize| -> Vec<f32> {
            (start..start + len)
                .map(|i| {
                    let t = i as f32 / 16_000.0;
                    let hum = (2.0 * std::f32::consts::PI * 60.0 * t).sin() * 0.002 + 0.001;
                    let voice = if (0.5..1.8).contains(&t) || (2.3..3.5).contains(&t) {
                        (2.0 * std::f32::consts::PI * 340.0 * t).sin() * 0.035
                    } else {
                        0.0
                    };
                    (hum + voice).clamp(-1.0, 1.0)
                })
                .collect()
        };

        let full_raw = make_samples(0, 56_000);
        let mut ptt_pcm = full_raw[..24_000].to_vec(); // 1.5s
        let mut base_sample = 0usize;
        let mut cache = StreamingHpfWindowCache::new();
        let mut tracker = MicLevelTracker::new();
        tracker.observe_standby_frame(0.0012);
        let mut last_tracker_update = 0usize;

        // 1. First main-window snapshot (`min_samples = 4_000`): populates cache and updates
        //    tracker inline (`Ready`) because `total_len (24_000) >= 0 + 16_000`.
        let tracker_before_1 = tracker.clone();
        let snap1 = prepare_live_pcm_snapshot(
            &ptt_pcm,
            base_sample,
            0,
            4_000,
            0.025,
            &mut cache,
            &mut tracker,
            &mut last_tracker_update,
        );
        assert!(matches!(snap1.deferred_dsp, DeferredPcmDsp::Ready));
        assert_eq!(cache.window_start(), Some(0));
        assert_eq!(cache.len(), 24_000);
        assert_eq!(last_tracker_update, 24_000);
        let out1 = snap1.finalize();
        let mut ref1 = ptt_pcm.clone();
        let mut ref_t1 = tracker_before_1;
        process_mic_pcm_with_tracker(&mut ref1, 0.025, Some(&mut ref_t1));
        assert!(out1
            .iter()
            .zip(ref1.iter())
            .all(|(a, b)| (a - b).abs() < 1e-5));

        // 2. Append 200ms (`3_200` samples): hits cache incrementally and defers gate+AGC off the
        //    capture actor (`FromHpf`) because `< 1s` elapsed since `last_tracker_update`.
        ptt_pcm.extend_from_slice(&full_raw[24_000..27_200]);
        let tracker_before_2 = tracker.clone();
        let snap2 = prepare_live_pcm_snapshot(
            &ptt_pcm,
            base_sample,
            0,
            4_000,
            0.025,
            &mut cache,
            &mut tracker,
            &mut last_tracker_update,
        );
        assert!(matches!(snap2.deferred_dsp, DeferredPcmDsp::FromHpf { .. }));
        assert_eq!(cache.window_start(), Some(0));
        assert_eq!(cache.len(), 27_200);
        let out2 = snap2.finalize();
        let mut ref2 = ptt_pcm.clone();
        let mut ref_t2 = tracker_before_2;
        process_mic_pcm_with_tracker(&mut ref2, 0.025, Some(&mut ref_t2));
        assert!(out2
            .iter()
            .zip(ref2.iter())
            .all(|(a, b)| (a - b).abs() < 1e-5));

        // 3. Interleaved 30ms pause-polish watcher probe (`min_samples = 480`, 300ms tail slice
        //    at moving `scan_from`): must take stateless `Full` path and NEVER evict the main
        //    window's cached HPF prefix at `window_start = 0`!
        let watcher_start = 22_400usize; // 300ms tail (< 1s)
        let watcher_snap = prepare_live_pcm_snapshot(
            &ptt_pcm,
            base_sample,
            watcher_start,
            480,
            0.025,
            &mut cache,
            &mut tracker,
            &mut last_tracker_update,
        );
        assert!(matches!(watcher_snap.deferred_dsp, DeferredPcmDsp::Full { .. }));
        assert_eq!(cache.window_start(), Some(0));
        assert_eq!(cache.len(), 27_200);
        let watcher_out = watcher_snap.finalize();
        let mut watcher_ref = ptt_pcm[watcher_start..].to_vec();
        let mut watcher_t = tracker.clone();
        process_mic_pcm_with_tracker(&mut watcher_ref, 0.025, Some(&mut watcher_t));
        assert!(watcher_out
            .iter()
            .zip(watcher_ref.iter())
            .all(|(a, b)| (a - b).abs() < 1e-5));

        // 4. Window rollover to `window_start = 16_000` (`min_samples = 4_000`), followed by
        //    rolling buffer compaction (`drain(0..8_000)`, `base_sample = 8_000`) and more audio:
        //    monotonic `effective_window_start` stays `16_000` so the cache survives compaction!
        ptt_pcm.extend_from_slice(&full_raw[27_200..36_000]);
        let roll_snap = prepare_live_pcm_snapshot(
            &ptt_pcm,
            base_sample,
            16_000,
            4_000,
            0.025,
            &mut cache,
            &mut tracker,
            &mut last_tracker_update,
        );
        assert_eq!(cache.window_start(), Some(16_000));
        assert_eq!(cache.len(), 20_000);
        let _ = roll_snap.finalize();

        // Simulate rolling compaction draining the oldest 0.5s before `window_start`.
        ptt_pcm.drain(0..8_000);
        base_sample = 8_000;
        ptt_pcm.extend_from_slice(&full_raw[36_000..44_000]);
        let tracker_before_compact = tracker.clone();
        let compact_snap = prepare_live_pcm_snapshot(
            &ptt_pcm,
            base_sample,
            16_000,
            4_000,
            0.025,
            &mut cache,
            &mut tracker,
            &mut last_tracker_update,
        );
        assert_eq!(cache.window_start(), Some(16_000));
        assert_eq!(cache.len(), 28_000);
        let compact_out = compact_snap.finalize();
        let mut compact_ref = full_raw[16_000..44_000].to_vec();
        let mut compact_t = tracker_before_compact;
        process_mic_pcm_with_tracker(&mut compact_ref, 0.025, Some(&mut compact_t));
        assert!(compact_out
            .iter()
            .zip(compact_ref.iter())
            .all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn validate_stt_endpoint_requires_https_for_remote_and_blocks_metadata() {
        assert!(
            !validate_stt_endpoint("https://api.openai.com/v1/audio/transcriptions").unwrap()
        );
        assert!(
            validate_stt_endpoint("http://127.0.0.1:8080/v1/audio/transcriptions").unwrap()
        );
        assert!(
            validate_stt_endpoint("http://localhost:8080/v1/audio/transcriptions").unwrap()
        );
        assert!(validate_stt_endpoint("http://api.openai.com/v1/audio/transcriptions").is_err());
        assert!(validate_stt_endpoint("http://0.0.0.0:8080/v1/audio/transcriptions").is_err());
        assert!(validate_stt_endpoint("https://169.254.169.254/latest/meta-data").is_err());
        assert!(validate_stt_endpoint("https://metadata.google.internal/v1").is_err());
        assert!(validate_stt_endpoint("file:///etc/passwd").is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn write_private_temp_wav_creates_file_with_0600_mode_atomically() {
        use std::os::unix::fs::PermissionsExt;
        let path = std::env::temp_dir().join(format!("hud-priv-wav-{}.wav", uuid::Uuid::new_v4()));
        write_private_temp_wav(&path, b"RIFFtest").await.unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        let _ = std::fs::remove_file(&path);
        assert_eq!(mode, 0o600, "temp WAV must be created with 0o600 permissions");
    }

    #[test]
    fn slice_ptt_tail_with_total_preserves_monotonic_base_across_compaction_and_clear() {
        let buf: Vec<f32> = (0..10).map(|i| i as f32).collect();
        let (total, tail) = slice_ptt_tail_with_total(&buf, 32_000, 4);
        assert_eq!(total, 32_010);
        assert_eq!(tail, vec![6.0, 7.0, 8.0, 9.0]);

        // After SetInputDevice clears `ptt_pcm_16k` and advances `ptt_pcm_base_sample`,
        // `total_samples` must stay monotonic even when the buffer is empty.
        let (total_empty, tail_empty) = slice_ptt_tail_with_total(&[], 32_010, 4);
        assert_eq!(total_empty, 32_010);
        assert!(tail_empty.is_empty());
    }

    #[test]
    fn sys_audio_dropped_short_burst_advances_vad_epoch_without_emitting() {
        let mut chunker = RecordAudioChunker::new(0.0035, 20);
        let loud = vec![0.08_f32; 560]; // ~35 ms at 16 kHz (below min utterance length)
        let silent = vec![0.0_f32; 560];
        let mut epoch: u64 = 1;
        let mut emitted_count = 0usize;

        // 1. Trigger capture briefly (too short to emit as a real speech segment).
        for _ in 0..2 {
            let was = chunker.is_capturing();
            let emitted = chunker.push(&loud, 0.08, TARGET_SAMPLE_RATE, 1);
            let now = chunker.is_capturing();
            if should_advance_vad_epoch_after_push(emitted.is_some(), was, now) {
                epoch = next_epoch(epoch);
            }
            if emitted.is_some() {
                emitted_count += 1;
            }
        }
        assert!(chunker.is_capturing());
        assert_eq!(epoch, 1);

        // 2. Feed silence until the sub-minimum burst drops: epoch MUST advance even though
        //    `chunker.push` returns `None`, so downstream speaker attribution doesn't conflate
        //    the next real utterance with the dropped burst.
        for _ in 0..60 {
            let was = chunker.is_capturing();
            let emitted = chunker.push(&silent, 0.0, TARGET_SAMPLE_RATE, 1);
            let now = chunker.is_capturing();
            if should_advance_vad_epoch_after_push(emitted.is_some(), was, now) {
                epoch = next_epoch(epoch);
            }
            if emitted.is_some() {
                emitted_count += 1;
            }
        }
        assert!(!chunker.is_capturing());
        assert_eq!(emitted_count, 0);
        assert_eq!(epoch, 2);

        // 3. Continued silence while not capturing must NOT advance epoch again.
        for _ in 0..10 {
            let was = chunker.is_capturing();
            let emitted = chunker.push(&silent, 0.0, TARGET_SAMPLE_RATE, 1);
            let now = chunker.is_capturing();
            if should_advance_vad_epoch_after_push(emitted.is_some(), was, now) {
                epoch = next_epoch(epoch);
            }
        }
        assert_eq!(epoch, 2);
    }

    #[test]
    fn sys_audio_stop_with_timeout_is_strictly_bounded_when_backend_stalls() {
        struct SlowStopBackend {
            running: Arc<AtomicBool>,
        }
        impl SystemAudioLoopbackBackend for SlowStopBackend {
            fn start(
                &mut self,
                _buffer: Arc<Mutex<(Vec<f32>, u32, u16)>>,
                _rms_bits: Arc<AtomicU32>,
            ) -> Result<()> {
                self.running.store(true, Ordering::SeqCst);
                Ok(())
            }
            fn stop(&mut self) {
                std::thread::sleep(std::time::Duration::from_millis(600));
                self.running.store(false, Ordering::SeqCst);
            }
            fn is_running(&self) -> bool {
                self.running.load(Ordering::SeqCst)
            }
            fn last_error(&self) -> Option<String> {
                None
            }
        }

        let running = Arc::new(AtomicBool::new(false));
        let rec = SystemAudioHandle::spawn_with_backend(
            Box::new(SlowStopBackend {
                running: running.clone(),
            }),
            StreamRecoveryPolicy::default(),
            false,
            10,
        );
        rec.start().expect("fake sys audio starts");
        assert!(rec.is_active());

        let t0 = std::time::Instant::now();
        rec.stop_with_timeout(std::time::Duration::from_millis(50));
        let elapsed = t0.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(250),
            "stop_with_timeout must return within budget even when CoreAudio stop stalls (elapsed={elapsed:?})"
        );
    }

    #[test]
    fn audio_recorder_shutdown_fast_is_bounded_when_worker_does_not_reply() {
        let (tx, _rx_held_without_reading) = mpsc::channel::<AudioCmd>();
        let (vad_pcm_tx, _) = tokio::sync::broadcast::channel::<(u64, Vec<f32>)>(4);
        let rec = AudioRecorderHandle {
            tx,
            recording: Arc::new(AtomicBool::new(true)),
            rms_bits: Arc::new(AtomicU32::new(0)),
            external_sys_rms_bits: Arc::new(AtomicU32::new(0)),
            vad_progress_packed: Arc::new(AtomicU64::new(0)),
            dev_ring: DevRingShared {
                enabled: Arc::new(AtomicBool::new(false)),
                privacy_paused: Arc::new(AtomicBool::new(false)),
                len_samples: Arc::new(AtomicU32::new(0)),
            },
            vad_pcm_tx,
        };

        let t0 = std::time::Instant::now();
        rec.shutdown_fast(std::time::Duration::from_millis(60));
        let elapsed = t0.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(250),
            "shutdown_fast must share a single bounded deadline instead of stacking 5s waits (elapsed={elapsed:?})"
        );
    }
}
