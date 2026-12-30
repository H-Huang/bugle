//! Low-latency Text-to-Speech (TTS) engine with:
//! 1. **Streaming neural voice** (`gpt-4o-mini-tts` / `tts-1`, 24 kHz raw PCM over HTTP/2 -> `cpal`),
//!    giving natural, human conversational speech in ~250–350 ms with gapless sentence streaming
//!    whenever an OpenAI API key is configured.
//! 2. **Zero-download macOS `AVSpeechSynthesizer` fallback** when offline or without an API key.
//! 3. **Reusable 24 kHz `cpal` PCM playback queue** that also serves future on-device ONNX engines
//!    (e.g. Kokoro-82M) with `<10 ms` atomic barge-in/stop and accurate echo-guard timing.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use futures_util::StreamExt;
use parking_lot::Mutex;

/// Fallback `AVSpeechUtterance` rate multiplier (0.98 sounds calmer and less clipped on compact macOS voices).
pub const DEFAULT_TTS_RATE: f32 = 0.98;
/// Source sample rate for OpenAI `response_format: "pcm"` (and Kokoro-82M ONNX).
const PCM_SOURCE_SAMPLE_RATE: f64 = 24_000.0;
/// Idle timeout before releasing the `cpal` output stream back to CoreAudio.
const OUTPUT_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(3);

/// Configuration passed when speaking a reply.
#[derive(Debug, Clone, Default)]
pub struct TtsSpeakConfig {
    /// Optional OpenAI API key enabling natural streaming neural TTS (`gpt-4o-mini-tts` -> `cpal`).
    /// When `None` or offline, transparently falls back to native macOS `AVSpeechSynthesizer`.
    pub openai_api_key: Option<String>,
    /// Preferred OpenAI neural voice (`"coral"`, `"nova"`, `"alloy"`, `"sage"`, etc.).
    pub voice: Option<String>,
    /// Speaking speed multiplier for neural TTS (default `1.06` — brisk & conversational).
    pub speed: Option<f32>,
}

impl TtsSpeakConfig {
    pub fn with_openai_key(api_key: Option<String>) -> Self {
        Self {
            openai_api_key: api_key.map(|k| k.trim().to_string()).filter(|k| !k.is_empty()),
            voice: None,
            speed: None,
        }
    }
}

struct PcmAudioState {
    /// Mono 24 kHz float samples queued for playback.
    samples: VecDeque<f32>,
    /// Fractional sample position for linear resampling to device sample rate.
    resample_pos: f64,
    /// Last output sample for click-free fade-out on stop / underrun.
    last_sample: f32,
    /// Monotonic instant when audio last actually played (for echo-guard tail).
    last_audio_at: Option<Instant>,
    /// Whether the stream is currently producing non-silent samples.
    actively_playing: bool,
    /// Monotonic ID of the currently-active `hud-tts-audio-out` thread, coordinated under this
    /// mutex so idle teardown and new sample enqueueing can never race and strand `samples`.
    active_output_thread: Option<u64>,
    /// Next output thread generation ID.
    next_output_thread_id: u64,
}

impl PcmAudioState {
    fn new() -> Self {
        Self {
            samples: VecDeque::with_capacity(48_000),
            resample_pos: 0.0,
            last_sample: 0.0,
            last_audio_at: None,
            actively_playing: false,
            active_output_thread: None,
            next_output_thread_id: 0,
        }
    }

    fn claim_output_thread(&mut self) -> Option<u64> {
        if self.active_output_thread.is_some() {
            return None;
        }
        self.next_output_thread_id = self.next_output_thread_id.wrapping_add(1).max(1);
        let id = self.next_output_thread_id;
        self.active_output_thread = Some(id);
        Some(id)
    }

    /// Atomically transitions out of active-output state only if no audio or jobs arrived while
    /// deciding to exit idle standby.
    fn try_finish_idle_output_thread(&mut self, thread_id: u64, has_jobs: bool) -> bool {
        if !self.samples.is_empty() || self.actively_playing || has_jobs {
            return false;
        }
        if self.active_output_thread == Some(thread_id) {
            self.active_output_thread = None;
        }
        true
    }
}

struct NeuralTtsJob {
    gen: u64,
    text: String,
    api_key: String,
    voice: String,
    speed: f32,
}

struct TtsRuntime {
    gen: AtomicU64,
    in_flight_jobs: AtomicU64,
    pcm: Arc<Mutex<PcmAudioState>>,
    job_tx: tokio::sync::mpsc::UnboundedSender<NeuralTtsJob>,
}

static TTS_RUNTIME: OnceLock<TtsRuntime> = OnceLock::new();

fn runtime() -> &'static TtsRuntime {
    TTS_RUNTIME.get_or_init(|| {
        let pcm = Arc::new(Mutex::new(PcmAudioState::new()));
        let (job_tx, mut job_rx) = tokio::sync::mpsc::unbounded_channel::<NeuralTtsJob>();

        // Dedicated background Tokio worker thread so `speak_chunk` works from both sync and async
        // callers without depending on an outer Tokio runtime handle.
        let pcm_worker = pcm.clone();
        std::thread::Builder::new()
            .name("hud-tts-worker".to_string())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(err) => {
                        tracing::error!(%err, "failed to start TTS worker runtime");
                        return;
                    }
                };
                let client = reqwest::Client::builder()
                    .connect_timeout(Duration::from_secs(6))
                    .timeout(Duration::from_secs(30))
                    .build()
                    .unwrap_or_else(|_| reqwest::Client::new());

                rt.block_on(async move {
                    while let Some(job) = job_rx.recv().await {
                        let current_gen = TTS_RUNTIME
                            .get()
                            .map(|r| r.gen.load(Ordering::SeqCst))
                            .unwrap_or(0);
                        if job.gen != current_gen {
                            if let Some(r) = TTS_RUNTIME.get() {
                                r.in_flight_jobs.fetch_sub(1, Ordering::SeqCst);
                            }
                            continue;
                        }

                        let ok = stream_openai_tts_to_pcm(&client, &job, &pcm_worker).await;

                        if !ok {
                            // Still current generation? Fall back cleanly to local macOS voice
                            // so offline / transient HTTP failures never leave the user in silence.
                            let still_current = TTS_RUNTIME
                                .get()
                                .is_some_and(|r| r.gen.load(Ordering::SeqCst) == job.gen);
                            if still_current {
                                speak_native_fallback(&job.text, DEFAULT_TTS_RATE);
                            }
                        }

                        if let Some(r) = TTS_RUNTIME.get() {
                            r.in_flight_jobs.fetch_sub(1, Ordering::SeqCst);
                        }
                    }
                });
            })
            .expect("spawn hud-tts-worker thread");

        TtsRuntime {
            gen: AtomicU64::new(1),
            in_flight_jobs: AtomicU64::new(0),
            pcm,
            job_tx,
        }
    })
}

fn ensure_pcm_output_thread(pcm: &Arc<Mutex<PcmAudioState>>) -> bool {
    ensure_pcm_output_thread_with(pcm, |pcm_clone, thread_id| {
        std::thread::Builder::new()
            .name("hud-tts-audio-out".to_string())
            .spawn(move || {
                run_cpal_output_loop(pcm_clone, thread_id);
            })
            .map(|_| ())
    })
}

fn ensure_pcm_output_thread_with<F>(pcm: &Arc<Mutex<PcmAudioState>>, spawn: F) -> bool
where
    F: FnOnce(Arc<Mutex<PcmAudioState>>, u64) -> std::io::Result<()>,
{
    let Some(thread_id) = pcm.lock().claim_output_thread() else {
        return true;
    };
    spawn_claimed_pcm_output_thread(pcm, thread_id, spawn)
}

fn push_pcm_samples_and_ensure_output_with<F>(
    pcm: &Arc<Mutex<PcmAudioState>>,
    samples: &[f32],
    spawn: F,
) -> bool
where
    F: FnOnce(Arc<Mutex<PcmAudioState>>, u64) -> std::io::Result<()>,
{
    let maybe_thread_id = {
        let mut g = pcm.lock();
        g.samples.extend(samples.iter().copied());
        g.claim_output_thread()
    };
    match maybe_thread_id {
        None => true,
        Some(thread_id) => spawn_claimed_pcm_output_thread(pcm, thread_id, spawn),
    }
}

fn push_pcm_samples_and_ensure_output(pcm: &Arc<Mutex<PcmAudioState>>, samples: &[f32]) -> bool {
    push_pcm_samples_and_ensure_output_with(pcm, samples, |pcm_clone, thread_id| {
        std::thread::Builder::new()
            .name("hud-tts-audio-out".to_string())
            .spawn(move || {
                run_cpal_output_loop(pcm_clone, thread_id);
            })
            .map(|_| ())
    })
}

fn spawn_claimed_pcm_output_thread<F>(
    pcm: &Arc<Mutex<PcmAudioState>>,
    thread_id: u64,
    spawn: F,
) -> bool
where
    F: FnOnce(Arc<Mutex<PcmAudioState>>, u64) -> std::io::Result<()>,
{
    if let Err(err) = spawn(pcm.clone(), thread_id) {
        tracing::warn!(%err, "failed to spawn TTS audio output thread");
        let mut g = pcm.lock();
        if g.active_output_thread == Some(thread_id) {
            g.active_output_thread = None;
        }
        g.samples.clear();
        g.resample_pos = 0.0;
        g.actively_playing = false;
        return false;
    }
    true
}

struct OutputThreadReset {
    pcm: Arc<Mutex<PcmAudioState>>,
    thread_id: u64,
}

impl Drop for OutputThreadReset {
    fn drop(&mut self) {
        let mut g = self.pcm.lock();
        if g.active_output_thread == Some(self.thread_id) {
            // Only reached on abnormal/early exit or unwind (normal idle teardown already cleared
            // `active_output_thread` via `try_finish_idle_output_thread`), so atomically clear any
            // queued samples under the same lock to prevent stranding `is_speaking() == true`.
            g.active_output_thread = None;
            g.samples.clear();
            g.resample_pos = 0.0;
            g.actively_playing = false;
        }
    }
}

fn run_cpal_output_loop(pcm: Arc<Mutex<PcmAudioState>>, thread_id: u64) {
    let _guard = OutputThreadReset {
        pcm: pcm.clone(),
        thread_id,
    };

    let host = cpal::default_host();
    let Some(device) = host.default_output_device() else {
        tracing::warn!("no default audio output device for TTS playback");
        return;
    };
    let Ok(default_cfg) = device.default_output_config() else {
        tracing::warn!("failed to query default output config for TTS playback");
        return;
    };

    let channels = default_cfg.channels() as usize;
    let device_rate = default_cfg.sample_rate().0 as f64;
    let step = PCM_SOURCE_SAMPLE_RATE / device_rate.max(8_000.0);
    let stream_cfg: cpal::StreamConfig = default_cfg.clone().into();
    let pcm_cb = pcm.clone();

    let err_fn = |err| {
        tracing::warn!(%err, "TTS cpal output stream error");
    };

    let stream_res = match default_cfg.sample_format() {
        cpal::SampleFormat::F32 => device.build_output_stream(
            &stream_cfg,
            move |data: &mut [f32], _| {
                fill_resampled_output(&pcm_cb, data, channels, step, |s| s);
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::I16 => device.build_output_stream(
            &stream_cfg,
            move |data: &mut [i16], _| {
                fill_resampled_output(&pcm_cb, data, channels, step, |s| {
                    (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16
                });
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::U16 => device.build_output_stream(
            &stream_cfg,
            move |data: &mut [u16], _| {
                fill_resampled_output(&pcm_cb, data, channels, step, |s| {
                    ((s.clamp(-1.0, 1.0) * 0.5 + 0.5) * u16::MAX as f32) as u16
                });
            },
            err_fn,
            None,
        ),
        other => {
            tracing::warn!(?other, "unsupported cpal output sample format for TTS");
            return;
        }
    };

    let Ok(stream) = stream_res else {
        tracing::warn!("failed to build cpal output stream for TTS");
        return;
    };
    if let Err(err) = stream.play() {
        tracing::warn!(%err, "failed to start cpal TTS output stream");
        return;
    }

    // Keep the output stream alive while speech is playing or queued; auto-release after brief idle
    // so CoreAudio holds 0 idle streams when the user isn't listening to replies.
    let mut idle_since: Option<Instant> = None;
    loop {
        std::thread::sleep(Duration::from_millis(80));
        let has_jobs = TTS_RUNTIME
            .get()
            .is_some_and(|r| r.in_flight_jobs.load(Ordering::SeqCst) > 0);
        let mut g = pcm.lock();
        let has_pending_audio = !g.samples.is_empty() || g.actively_playing;
        if has_pending_audio || has_jobs {
            idle_since = None;
        } else {
            let since = *idle_since.get_or_insert_with(Instant::now);
            if since.elapsed() >= OUTPUT_STREAM_IDLE_TIMEOUT
                && g.try_finish_idle_output_thread(thread_id, has_jobs)
            {
                // `active_output_thread` is now cleared under `pcm.lock()`, so any subsequent
                // producer immediately knows to spawn a fresh output thread instead of stranding
                // samples during `drop(stream)`.
                drop(g);
                break;
            }
        }
    }
    drop(stream);
}

fn fill_resampled_output<T, F>(
    pcm: &Arc<Mutex<PcmAudioState>>,
    out: &mut [T],
    channels: usize,
    step: f64,
    convert: F,
) where
    T: Copy,
    F: Fn(f32) -> T,
{
    let mut state = pcm.lock();
    let ch = channels.max(1);
    let mut produced_audio = false;

    for frame in out.chunks_mut(ch) {
        let sample = if state.samples.len() >= 2 {
            produced_audio = true;
            let idx = state.resample_pos as usize;
            let frac = (state.resample_pos - idx as f64) as f32;
            let s0 = state.samples[0];
            let s1 = state.samples[1];
            let val = s0 + (s1 - s0) * frac;
            state.resample_pos += step;
            let advance = state.resample_pos.floor() as usize;
            if advance > 0 {
                let to_drain = advance.min(state.samples.len().saturating_sub(1));
                state.samples.drain(..to_drain);
                state.resample_pos -= advance as f64;
                if state.resample_pos < 0.0 {
                    state.resample_pos = 0.0;
                }
            }
            state.last_sample = val;
            val
        } else if let Some(last) = state.samples.pop_front() {
            produced_audio = true;
            state.resample_pos = 0.0;
            state.last_sample = last;
            last
        } else {
            // Smooth exponential decay to zero on stop/underrun so there's never an audible pop.
            state.last_sample *= 0.85;
            if state.last_sample.abs() < 1e-4 {
                state.last_sample = 0.0;
            }
            state.last_sample
        };

        let converted = convert(sample);
        for slot in frame.iter_mut() {
            *slot = converted;
        }
    }

    state.actively_playing = produced_audio;
    if produced_audio {
        state.last_audio_at = Some(Instant::now());
    }
}

/// Converts raw 16-bit little-endian PCM chunks (preserving any trailing odd byte across packets)
/// into normalized `[-1.0, 1.0]` f32 mono samples.
fn decode_i16_le_chunk(bytes: &[u8], carry: &mut Option<u8>, out: &mut Vec<f32>) {
    out.clear();
    let mut iter = bytes.iter().copied();
    if let Some(prev) = carry.take() {
        if let Some(hi) = iter.next() {
            let s = i16::from_le_bytes([prev, hi]);
            out.push(f32::from(s) / 32768.0);
        } else {
            *carry = Some(prev);
            return;
        }
    }
    while let Some(lo) = iter.next() {
        if let Some(hi) = iter.next() {
            let s = i16::from_le_bytes([lo, hi]);
            out.push(f32::from(s) / 32768.0);
        } else {
            *carry = Some(lo);
            break;
        }
    }
}

async fn stream_openai_tts_to_pcm(
    client: &reqwest::Client,
    job: &NeuralTtsJob,
    pcm: &Arc<Mutex<PcmAudioState>>,
) -> bool {
    let attempts = [
        ("gpt-4o-mini-tts", job.voice.as_str(), true),
        ("tts-1", "nova", false),
    ];

    for (model, voice, with_instructions) in attempts {
        if TTS_RUNTIME
            .get()
            .is_some_and(|r| r.gen.load(Ordering::SeqCst) != job.gen)
        {
            return true; // cancelled cleanly, do not fall back
        }

        let mut payload = serde_json::json!({
            "model": model,
            "input": job.text,
            "voice": voice,
            "response_format": "pcm",
            "speed": job.speed,
        });
        if with_instructions {
            payload["instructions"] = serde_json::json!(
                "Speak naturally, warmly, and clearly at a conversational pace like a helpful colleague explaining something concisely."
            );
        }

        let resp = match client
            .post("https://api.openai.com/v1/audio/speech")
            .bearer_auth(&job.api_key)
            .json(&payload)
            .send()
            .await
        {
            Ok(r) => r,
            Err(err) => {
                tracing::warn!(%err, model, "OpenAI streaming TTS request failed");
                continue;
            }
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            tracing::warn!(
                %status,
                model,
                body = %body.chars().take(180).collect::<String>(),
                "OpenAI streaming TTS returned error"
            );
            continue;
        }

        if !ensure_pcm_output_thread(pcm) {
            return false;
        }

        let mut byte_stream = resp.bytes_stream();
        let mut carry: Option<u8> = None;
        let mut decoded: Vec<f32> = Vec::with_capacity(4096);
        let mut pushed_any = false;

        while let Some(chunk_res) = byte_stream.next().await {
            if TTS_RUNTIME
                .get()
                .is_some_and(|r| r.gen.load(Ordering::SeqCst) != job.gen)
            {
                return true;
            }
            let Ok(bytes) = chunk_res else {
                break;
            };
            decode_i16_le_chunk(&bytes, &mut carry, &mut decoded);
            if !decoded.is_empty() {
                if !push_pcm_samples_and_ensure_output(pcm, &decoded) {
                    return false;
                }
                pushed_any = true;
            }
        }

        if pushed_any {
            // Brief 60 ms natural breath pause between streamed sentence chunks.
            let silence_samples = (PCM_SOURCE_SAMPLE_RATE * 0.06) as usize;
            let silence = vec![0.0f32; silence_samples];
            let _ = push_pcm_samples_and_ensure_output(pcm, &silence);
            return true;
        }
    }

    false
}

fn speak_native_fallback(cleaned_text: &str, rate_multiplier: f32) -> bool {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::tts_speak_chunk(cleaned_text, rate_multiplier)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (cleaned_text, rate_multiplier);
        false
    }
}

/// Enqueues a single speakable sentence/clause chunk using the best available voice:
/// - **OpenAI streaming neural TTS** (`gpt-4o-mini-tts` -> 24 kHz `cpal`) when `cfg.openai_api_key` is set.
/// - **Native macOS `AVSpeechSynthesizer`** fallback when no API key is configured.
pub fn speak_chunk_with_config(text: &str, cfg: &TtsSpeakConfig) -> bool {
    let cleaned = clean_text_for_speech(text);
    if cleaned.is_empty() {
        return false;
    }
    if let Some(ref api_key) = cfg.openai_api_key {
        if !api_key.trim().is_empty() {
            let rt = runtime();
            let gen = rt.gen.load(Ordering::SeqCst);
            rt.in_flight_jobs.fetch_add(1, Ordering::SeqCst);
            let job = NeuralTtsJob {
                gen,
                text: cleaned.clone(),
                api_key: api_key.trim().to_string(),
                voice: cfg.voice.clone().unwrap_or_else(|| "coral".to_string()),
                speed: cfg.speed.unwrap_or(1.06).clamp(0.75, 1.5),
            };
            if rt.job_tx.send(job).is_ok() {
                return true;
            }
            rt.in_flight_jobs.fetch_sub(1, Ordering::SeqCst);
        }
    }
    speak_native_fallback(&cleaned, DEFAULT_TTS_RATE)
}

/// Immediately stops any in-flight or queued speech synthesis (<10 ms) across both PCM and native TTS.
pub fn stop() {
    if let Some(rt) = TTS_RUNTIME.get() {
        rt.gen.fetch_add(1, Ordering::SeqCst);
        let mut pcm = rt.pcm.lock();
        pcm.samples.clear();
        pcm.resample_pos = 0.0;
        if pcm.actively_playing {
            pcm.last_audio_at = Some(Instant::now());
        }
        pcm.actively_playing = false;
    }
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::tts_stop();
    }
}

/// Returns `true` while TTS (neural PCM or native macOS) is actively synthesizing or playing audio.
pub fn is_speaking() -> bool {
    if let Some(rt) = TTS_RUNTIME.get() {
        if rt.in_flight_jobs.load(Ordering::SeqCst) > 0 {
            return true;
        }
        let pcm = rt.pcm.lock();
        if !pcm.samples.is_empty() || pcm.actively_playing {
            return true;
        }
    }
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::tts_is_speaking()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Returns `true` if TTS is currently speaking OR finished within the last `tail_ms` milliseconds.
/// Used to guard always-on mic VAD against transcribing the HUD's own spoken output from speakers.
pub fn is_speaking_or_recent(tail_ms: u64) -> bool {
    if is_speaking() {
        return true;
    }
    if let Some(rt) = TTS_RUNTIME.get() {
        if let Some(last) = rt.pcm.lock().last_audio_at {
            if last.elapsed().as_millis() as u64 <= tail_ms {
                return true;
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        let elapsed = crate::macos_ffi::tts_ms_since_last_speech();
        elapsed >= 0 && (elapsed as u64) <= tail_ms
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = tail_ms;
        false
    }
}

/// Speaks an entire completed markdown reply (e.g. Replay / Listen button on a HUD card or Anchor Pill),
/// splitting into natural sentence chunks so time-to-first-audio and interruption remain instant.
pub fn speak_markdown_reply_with_config(markdown: &str, cfg: &TtsSpeakConfig) -> usize {
    stop();
    let mut chunker = SpeechStreamChunker::new();
    let mut chunks = chunker.push_delta(markdown);
    chunks.extend(chunker.finish());
    let mut spoken = 0usize;
    for chunk in chunks {
        if speak_chunk_with_config(&chunk, cfg) {
            spoken += 1;
        }
    }
    spoken
}

/// Strips markdown formatting, code fences, URLs, and symbols that sound awkward when read aloud.
pub fn clean_text_for_speech(input: &str) -> String {
    // 1. Strip complete fenced code blocks (` ```...``` `).
    let mut no_fences = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("```") {
        no_fences.push_str(&rest[..start]);
        no_fences.push(' ');
        let after_open = &rest[start + 3..];
        if let Some(end) = after_open.find("```") {
            rest = &after_open[end + 3..];
        } else {
            rest = "";
            break;
        }
    }
    no_fences.push_str(rest);

    // 2. Replace markdown links `[label](url)` with `label`.
    let mut no_links = String::with_capacity(no_fences.len());
    let mut cursor = no_fences.as_str();
    while let Some(lb) = cursor.find('[') {
        no_links.push_str(&cursor[..lb]);
        let after_lb = &cursor[lb + 1..];
        if let Some(rb) = after_lb.find("](") {
            let after_mid = &after_lb[rb + 2..];
            if let Some(rp) = after_mid.find(')') {
                no_links.push_str(&after_lb[..rb]);
                cursor = &after_mid[rp + 1..];
                continue;
            }
        }
        no_links.push('[');
        cursor = after_lb;
    }
    no_links.push_str(cursor);

    // 3. Strip line-level headings (`# `) and bullets (`- `, `* `, `• `, `1. `), and raw URLs.
    let mut cleaned_lines = String::with_capacity(no_links.len());
    for raw_line in no_links.lines() {
        let mut line = raw_line.trim_start();
        // Skip quoted selected-text echoes (e.g. `> “Cross-Site Request Forgery...”`) so Replay
        // starts directly with the actual explanation instead of reading back what you highlighted.
        if line.starts_with('>') {
            continue;
        }
        // Strip markdown headings
        if line.starts_with('#') {
            let hashes = line.bytes().take_while(|&b| b == b'#').count();
            if hashes <= 6 && line[hashes..].starts_with(' ') {
                line = line[hashes..].trim_start();
            }
        }
        // Strip bullet prefixes
        if let Some(stripped) = line
            .strip_prefix("- ")
            .or_else(|| line.strip_prefix("* "))
            .or_else(|| line.strip_prefix("• "))
        {
            line = stripped.trim_start();
        } else {
            let digits = line.bytes().take_while(u8::is_ascii_digit).count();
            if digits > 0 && line[digits..].starts_with(". ") {
                line = line[digits + 2..].trim_start();
            }
        }

        // Strip bare `http://` / `https://` tokens and inline markdown punctuation.
        for word in line.split_whitespace() {
            if word.starts_with("http://") || word.starts_with("https://") {
                continue;
            }
            for ch in word.chars() {
                match ch {
                    '*' | '`' | '~' | '#' | '>' => {}
                    '_' => cleaned_lines.push(' '),
                    '—' | '–' => cleaned_lines.push_str(", "),
                    _ => cleaned_lines.push(ch),
                }
            }
            cleaned_lines.push(' ');
        }
    }

    // 4. Collapse whitespace cleanly.
    let mut collapsed = String::with_capacity(cleaned_lines.len());
    let mut prev_space = true;
    for ch in cleaned_lines.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                collapsed.push(' ');
                prev_space = true;
            }
        } else {
            collapsed.push(ch);
            prev_space = false;
        }
    }
    let trimmed = collapsed
        .trim()
        .trim_matches(|c| matches!(c, '-' | '|' | ':'))
        .trim();
    if !trimmed.chars().any(|c| c.is_alphanumeric()) {
        return String::new();
    }
    trimmed.to_string()
}

/// Incremental sentence/clause chunker for streaming LLM token deltas into TTS.
#[derive(Debug, Default)]
pub struct SpeechStreamChunker {
    pending: String,
    in_code_fence: bool,
    saw_code_block: bool,
    emitted_chunks: usize,
    emitted_chars: usize,
    max_spoken_chars: usize,
}

impl SpeechStreamChunker {
    pub const DEFAULT_MAX_SPOKEN_CHARS: usize = 1200;

    pub fn new() -> Self {
        Self {
            pending: String::new(),
            in_code_fence: false,
            saw_code_block: false,
            emitted_chunks: 0,
            emitted_chars: 0,
            max_spoken_chars: Self::DEFAULT_MAX_SPOKEN_CHARS,
        }
    }

    /// Feeds the next streaming LLM text delta and returns zero or more ready-to-speak chunks.
    pub fn push_delta(&mut self, delta: &str) -> Vec<String> {
        if delta.is_empty() || self.emitted_chars >= self.max_spoken_chars {
            return Vec::new();
        }
        self.pending.push_str(delta);
        self.drain_ready(false)
    }

    /// Flushes any remaining buffered text when the LLM stream completes.
    pub fn finish(&mut self) -> Vec<String> {
        if self.emitted_chars >= self.max_spoken_chars {
            self.pending.clear();
            return Vec::new();
        }
        let mut chunks = self.drain_ready(true);
        if self.emitted_chunks == 0 && self.saw_code_block {
            chunks.push("I put the code on your screen.".to_string());
            self.emitted_chunks += 1;
        }
        chunks
    }

    fn drain_ready(&mut self, flush_all: bool) -> Vec<String> {
        let mut out = Vec::new();

        loop {
            if self.emitted_chars >= self.max_spoken_chars {
                self.pending.clear();
                break;
            }

            // Handle fenced code block toggles (` ``` `) cleanly across streaming deltas.
            if self.in_code_fence {
                if let Some(close_idx) = self.pending.find("```") {
                    self.pending.drain(..close_idx + 3);
                    self.in_code_fence = false;
                    continue;
                } else {
                    if self.pending.len() > 2 {
                        let keep_from = self.pending.len() - 2;
                        let mut cut = keep_from;
                        while cut < self.pending.len() && !self.pending.is_char_boundary(cut) {
                            cut += 1;
                        }
                        self.pending.drain(..cut);
                    }
                    break;
                }
            }

            if let Some(fence_idx) = self.pending.find("```") {
                let before = self.pending[..fence_idx].to_string();
                self.pending.drain(..fence_idx + 3);
                self.in_code_fence = true;
                self.saw_code_block = true;
                if let Some(nl) = self.pending.find('\n') {
                    self.pending.drain(..=nl);
                }
                if let Some(cleaned) = self.prepare_emit(&before) {
                    out.push(cleaned);
                }
                continue;
            }

            if !flush_all && self.pending.ends_with('`') {
                let trailing_ticks = self.pending.chars().rev().take_while(|&c| c == '`').count();
                if trailing_ticks < 3 && self.pending.len() <= trailing_ticks + 16 {
                    break;
                }
            }

            if let Some(cut_idx) = self.find_split_point(flush_all) {
                let piece = self.pending[..cut_idx].to_string();
                self.pending.drain(..cut_idx);
                if let Some(cleaned) = self.prepare_emit(&piece) {
                    out.push(cleaned);
                }
                if self.pending.is_empty() {
                    break;
                }
            } else {
                break;
            }
        }

        out
    }

    fn prepare_emit(&mut self, raw: &str) -> Option<String> {
        let cleaned = clean_text_for_speech(raw);
        if cleaned.len() < 2 {
            return None;
        }
        self.emitted_chunks += 1;
        self.emitted_chars += cleaned.len();
        Some(cleaned)
    }

    fn find_split_point(&self, flush_all: bool) -> Option<usize> {
        let s = self.pending.as_str();
        if s.trim().is_empty() {
            return if flush_all { Some(s.len()) } else { None };
        }

        // First chunk aims for minimal latency (~5+ words on sentence end); subsequent chunks
        // prefer complete sentences so neural TTS prosody sounds natural and expressive.
        let is_first = self.emitted_chunks == 0;
        let bytes = s.as_bytes();
        let mut word_count = 0usize;
        let mut in_word = false;

        for (i, ch) in s.char_indices() {
            if ch.is_whitespace() {
                in_word = false;
            } else if !in_word {
                in_word = true;
                word_count += 1;
            }

            let next_idx = i + ch.len_utf8();
            let next_is_boundary = next_idx >= bytes.len()
                || matches!(
                    bytes[next_idx],
                    b' ' | b'\n' | b'\r' | b'\t' | b'"' | b'\'' | b')'
                );

            if matches!(ch, '.' | '?' | '!') && next_idx < bytes.len() && next_is_boundary {
                let is_decimal = ch == '.'
                    && i > 0
                    && bytes[i - 1].is_ascii_digit()
                    && bytes.get(next_idx).is_some_and(u8::is_ascii_digit);
                let is_ellipsis = ch == '.' && bytes.get(next_idx) == Some(&b'.');
                if !is_decimal && !is_ellipsis && word_count >= if is_first { 4 } else { 6 } {
                    return Some(next_idx);
                }
            }

            if ch == '\n' && word_count >= if is_first { 5 } else { 8 } {
                return Some(next_idx);
            }

            if matches!(ch, ',' | ';' | ':')
                && next_idx < bytes.len()
                && bytes[next_idx] == b' '
                && ((is_first && word_count >= 12) || word_count >= 26)
            {
                return Some(next_idx);
            }
        }

        if flush_all {
            Some(s.len())
        } else if s.len() >= 260 {
            s.char_indices()
                .rev()
                .find(|(_, ch)| ch.is_whitespace())
                .map(|(idx, ch)| idx + ch.len_utf8())
                .or_else(|| {
                    let mut cut = 260.min(s.len());
                    while cut > 0 && !s.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    (cut > 0).then_some(cut)
                })
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_text_strips_markdown_urls_quotes_and_code_blocks() {
        let md = "> “Quoted highlight that should not be repeated”\n## Summary\n- This **page** explains [Rust lifetimes](https://doc.rust-lang.org/book) in `lib.rs`.\n```rust\nfn main() { println!(\"hi\"); }\n```\nCheck https://example.com/foo for more.";
        let cleaned = clean_text_for_speech(md);
        assert!(!cleaned.contains("Quoted highlight"));
        assert!(cleaned.contains("Summary"));
        assert!(cleaned.contains("This page explains Rust lifetimes in lib.rs."));
        assert!(!cleaned.contains("https://"));
        assert!(!cleaned.contains("println"));
        assert!(!cleaned.contains("**"));
        assert!(!cleaned.contains("```"));
    }

    #[test]
    fn stream_chunker_emits_first_sentence_early_and_skips_split_code_fences() {
        let mut chunker = SpeechStreamChunker::new();
        assert!(chunker.push_delta("This page shows ").is_empty());
        let first = chunker.push_delta("a TypeScript build error. Here is ");
        assert_eq!(first, vec!["This page shows a TypeScript build error."]);

        let before_code = chunker.push_delta("the fix:\n``");
        assert!(before_code.is_empty() || before_code == vec!["Here is the fix"]);
        let mid_code = chunker.push_delta("`ts\nconst x: number = 42;\n``");
        assert!(mid_code.iter().all(|c| !c.contains("const x")));
        let after_code = chunker.push_delta("`\nReload the page after saving.");
        let tail = chunker.finish();
        let all_rest: Vec<String> = before_code
            .into_iter()
            .chain(mid_code)
            .chain(after_code)
            .chain(tail)
            .collect();
        let joined = all_rest.join(" ");
        assert!(
            !joined.contains("const x"),
            "code block leaked into speech: {joined}"
        );
        assert!(joined.contains("Reload the page after saving."));
    }

    #[test]
    fn stream_chunker_emits_code_cue_when_entire_reply_is_code() {
        let mut chunker = SpeechStreamChunker::new();
        assert!(chunker.push_delta("```bash\ncargo test\n```").is_empty());
        let fin = chunker.finish();
        assert_eq!(fin, vec!["I put the code on your screen."]);
    }

    #[test]
    fn decode_i16_le_chunk_handles_odd_byte_boundaries_across_packets() {
        let s1: i16 = 16_384; // +0.5
        let s2: i16 = -16_384; // -0.5
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&s1.to_le_bytes());
        bytes.extend_from_slice(&s2.to_le_bytes());

        let mut carry = None;
        let mut out = Vec::new();
        // Split right in the middle of the first sample (1 byte, then 3 bytes).
        decode_i16_le_chunk(&bytes[..1], &mut carry, &mut out);
        assert!(out.is_empty());
        assert_eq!(carry, Some(bytes[0]));

        decode_i16_le_chunk(&bytes[1..], &mut carry, &mut out);
        assert_eq!(carry, None);
        assert_eq!(out.len(), 2);
        assert!((out[0] - 0.5).abs() < 1e-4);
        assert!((out[1] + 0.5).abs() < 1e-4);
    }

    #[test]
    fn stream_chunker_handles_multibyte_whitespace_and_unspaced_long_text_without_panicking() {
        let mut chunker = SpeechStreamChunker::new();
        // Multi-byte NBSP (\u{00A0}) and ideographic space (\u{3000}) past the 260-byte threshold.
        let nbsp_text = format!("{}\u{00A0}tail\u{3000}end", "a".repeat(262));
        let chunks = chunker.push_delta(&nbsp_text);
        assert!(
            !chunks.is_empty(),
            "should split cleanly on multi-byte whitespace without panicking"
        );
        let mut rest = chunker.finish();
        assert!(!rest.is_empty());

        // Unspaced multi-byte CJK text past 260 bytes should split on a valid UTF-8 char boundary.
        let mut cjk_chunker = SpeechStreamChunker::new();
        let long_cjk = "漢".repeat(100); // 300 bytes, zero whitespace
        let cjk_chunks = cjk_chunker.push_delta(&long_cjk);
        assert!(!cjk_chunks.is_empty());
        rest = cjk_chunker.finish();
        assert!(!rest.is_empty());
    }

    #[test]
    fn pcm_output_thread_idle_exit_and_spawn_failure_never_strand_samples() {
        let pcm = Arc::new(Mutex::new(PcmAudioState::new()));

        // 1. Spawn failure resets active_output_thread and clears queued samples so `is_speaking()`
        //    never wedges permanently true.
        let spawned = push_pcm_samples_and_ensure_output_with(&pcm, &[0.25, -0.25], |_, _| {
            Err(std::io::Error::other("simulated thread spawn failure"))
        });
        assert!(!spawned);
        {
            let g = pcm.lock();
            assert!(g.active_output_thread.is_none());
            assert!(g.samples.is_empty());
            assert!(!g.actively_playing);
        }

        // 2. Claiming a thread and pushing samples while active does not spawn a duplicate thread.
        let mut spawn_ids = Vec::new();
        assert!(ensure_pcm_output_thread_with(&pcm, |_, id| {
            spawn_ids.push(id);
            Ok(())
        }));
        assert_eq!(spawn_ids.len(), 1);
        let first_id = spawn_ids[0];

        assert!(push_pcm_samples_and_ensure_output_with(
            &pcm,
            &[0.1, 0.2],
            |_, id| {
                spawn_ids.push(id);
                Ok(())
            }
        ));
        assert_eq!(spawn_ids.len(), 1, "active thread must be reused");

        // 3. Idle exit refuses to tear down while samples remain queued.
        assert!(!pcm.lock().try_finish_idle_output_thread(first_id, false));
        assert_eq!(pcm.lock().active_output_thread, Some(first_id));

        // 4. Once drained and idle, idle exit atomically clears `active_output_thread` so the next
        //    pushed chunk spawns a fresh thread rather than stranding samples during stream drop.
        pcm.lock().samples.clear();
        assert!(pcm.lock().try_finish_idle_output_thread(first_id, false));
        assert!(pcm.lock().active_output_thread.is_none());

        assert!(push_pcm_samples_and_ensure_output_with(
            &pcm,
            &[0.3, 0.4],
            |_, id| {
                spawn_ids.push(id);
                Ok(())
            }
        ));
        assert_eq!(spawn_ids.len(), 2);
        let second_id = spawn_ids[1];
        assert_ne!(first_id, second_id);
        assert_eq!(pcm.lock().active_output_thread, Some(second_id));

        // 5. Abnormal/early exit via `OutputThreadReset::drop` atomically clears any samples
        //    pushed while the output thread was failing to initialize, preventing wedged speech.
        {
            let _reset_guard = OutputThreadReset {
                pcm: pcm.clone(),
                thread_id: second_id,
            };
        }
        {
            let g = pcm.lock();
            assert!(g.active_output_thread.is_none());
            assert!(g.samples.is_empty());
            assert!(!g.actively_playing);
        }
    }
}
